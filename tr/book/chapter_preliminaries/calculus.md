<!--en:5ed86b2f-->
# Kalkülüs

<!--en:4220625a-->
Antik Yunan'da Arşimet bir dairenin alanını, kenar sayısı giderek artan ($n \to \infty$) düzgün çokgenleri dairenin içine çizerek hesapladı (:numref:`fig_circle_area`): üçgenler inceldikçe yükseklikleri $r$ değerine, tabanlarının toplamı ise $2\pi r$ çevresine yaklaşır ve böylece $\frac{1}{2} r (2\pi r) = \pi r^2$ alanı elde edilir. Küçük adımlar limitinde eğrisel niceliklere basit doğrusal parçalarla yaklaşmak hem integral kalkülüsün hem de *diferansiyel kalkülüsün* kökeninde yatar.

<!--en:6972b253-->
![Bir dairenin içine çizilmiş 4, 5, 6 ve 8 kenarlı düzgün çokgenler. Kenar sayısı arttıkça çokgenin alanı dairenin alanına yaklaşır.](../img/polygon-circle.svg)

<!--en:4737c3fd-->
Derin öğrenmede diferansiyel kalkülüs *optimizasyonun* itici gücüdür. Bir modeli eğitmek, modelin eğitim örneklerine ne kadar kötü uyduğunu ölçen skaler bir kayıp fonksiyonunu en aza indirmek üzere parametrelerini ayarlamak demektir. Milyonlarca veya milyarlarca parametre varken her parametreyi deneme yanılma yoluyla yoklamak, güncelleme başına milyonlarca ileri geçiş gerektirirdi. Bunun yerine *türev*, kaybın her parametreye göre anlık değişim hızını verir; tüm kısmi türevleri *gradyan* vektöründe toplamak en dik çıkış yönünü belirler ve *zincir kuralı* iç içe geçmiş katmanlar boyunca gradyanları tek bir geri geçişte birleştirir.

<!--en:5fdcc53c-->
Bu bölümde türevleri, gradyanları ve zincir kuralını her sayının elle doğrulanabileceği kadar küçük bir doğrusal regresyon örneği üzerinde geliştiriyoruz. :numref:`sec_autograd` içinde derin öğrenme çerçevelerinin bu hesaplamaları keyfi programlar için nasıl otomatikleştirdiğini göreceğiz.

<!--en:da5733be-->
## Türevler

<!--en:410f022f-->
### Limit Olarak Türev

<!--en:c07f7586-->
Tek parametreli bir modelin her örnek için sabit $w$ değerini tahmin ettiğini ve onu etiketleri $1$, $1$ ve $0$ olan üç eğitim örneği üzerinde değerlendirdiğimizi varsayalım. Karesel hataların toplanması şunu verir:

<!--en:1f3f0fd4-->
$w = 1$ noktasında kayıp $L(1) = 1$ olur:

<!--en:49143084-->
$L(w)$ fonksiyonunun küçük bir $h \neq 0$ sarsımına nasıl tepki verdiğini görmek için $h$ değeri $10^{-1}$ seviyesinden $10^{-5}$ seviyesine küçülürken $\frac{L(1+h) - L(1)}{h}$ fark bölümünü değerlendiriyoruz:

<!--en:4dbac01b-->
$L(1+h) = 1 + 2h + 3h^2$ açılımı, $h \to 0$ iken $\frac{L(1+h) - L(1)}{h} = 2 + 3h \to 2$ olduğunu gösterir. Biçimsel olarak $f: \mathbb{R} \rightarrow \mathbb{R}$ için $f$ fonksiyonunun $x$ noktasındaki *türevi* şu limittir:

<!--en:8965ea4d-->
Geometrik olarak fark bölümü, $P = (x, f(x))$ ve $Q = (x+h, f(x+h))$ noktalarından geçen *kesen doğrunun* eğimidir; $h \to 0$ iken kesen doğru dönerek $P$ noktasında $f'(x)$ eğimli *teğet doğruya* dönüşür (:numref:`fig_calc_secant_tangent`).

<!--en:fc6c518d-->
![$(f(x+h)-f(x))/h$ fark bölümü, $P$ ve $Q$ noktalarından geçen kesenin eğimidir. $h \to 0$ iken $Q$ noktası $P$ noktasına doğru kayar ve kesen, eğimi $f'(x)$ olan $P$ noktasındaki teğete dönüşür.](../img/calculus-secant-tangent.svg)

<!--en:440f161e-->
Her fonksiyon her yerde türevlenebilir değildir: $|x|$ fonksiyonunun $x = 0$ noktasında bir köşesi vardır (soldan eğim $-1$, sağdan eğim $+1$). Daha da kötüsü, ayrık sınıflandırma doğruluğu hemen her yerde düzdür ($f'(x) = 0$) ve tahminin yön değiştirdiği yerlerde süreksiz biçimde sıçrayarak hiçbir gradyan sinyali sağlamaz. Bu nedenle sınıflandırıcılar çapraz entropi gibi pürüzsüz vekil kayıplar en aza indirilerek eğitilir (:numref:`fig_calc_surrogate`).

<!--en:0c1ae89c-->
![Sınıflandırıcı doğru olduğunda pozitif değer alan bir $z$ puanına karşı çizdirilen 0--1 hatası (yanlış tahmin için $1$, doğru tahmin için $0$) ve pürüzsüz bir vekil kayıp. 0--1 hatası sıçramasının her iki yanında da düzdür, bu nedenle eğimi hiçbir bilgi vermez. Vekil kayıp ise her yerde aşağı doğru eğimlidir ve parametrelere hangi yöne hareket edeceklerini söyler.](../img/calculus-surrogate-loss.svg)

<!--en:f6f622c0-->
### Türev Alma Kuralları

<!--en:7edc5a78-->
$y = f(x)$ verildiğinde $f'(x) = y' = \frac{dy}{dx} = \frac{df}{dx} = \frac{d}{dx} f(x) = Df(x)$ yazarız. Yaygın temel türevler şunlardır:

<!--en:d202ca95-->
ve türevlenebilir $f, g$ fonksiyonlarının birleşimleri şu kurallara uyar:

<!--en:91fc6fb9-->
:numref:`fig_calc_product_rule`, çarpım kuralını $f(x) \times g(x)$ boyutlu bir dikdörtgenin alanı üzerinden geometrik olarak gösterir (tam ispatlar :numref:`sec_mdl-single_variable_calculus` içinde yer alır). Bu kuralları $L(w) = 3w^2 - 4w + 2$ fonksiyonuna uygulamak doğrudan $L'(w) = 6w - 4$ ve dolayısıyla $L'(1) = 2$ sonucunu verir.

<!--en:05e15158-->
![Bir dikdörtgenin alanı olarak çarpım kuralı. $x$ değeri $h$ kadar büyüdüğünde $f(x)$ ve $g(x)$ kenarları yaklaşık olarak $f'(x) h$ ve $g'(x) h$ kadar büyür; alan ise iki ince şerit ve küçük $h$ değerleri için ihmal edilebilir düzeyde kalan $f'(x) g'(x) h^2$ alanlı bir köşe kadar artar.](../img/calculus-product-rule.svg)

<!--en:aa98099f-->
### Birinci Mertebe Doğrusal Yaklaşıklık ve Minimumlar

<!--en:ecac162d-->
$\frac{f(x+h) - f(x)}{h} \approx f'(x)$ bağıntısını $h$ ile çarpmak *birinci mertebe doğrusal yaklaşıklığı* verir:

<!--en:973eeb45-->
$L'(1) = 2 > 0$ olduğundan $w$ parametresini azaltmak kaybı düşürür. $\eta = 0.1$ adım büyüklüğüyle $w \leftarrow w - \eta L'(w)$ üzerinden türevin tersi yönünde adım atmak, $w$ değerini $1$ noktasından $1 - 0.1(2) = 0.8$ noktasına taşır ve $L$ kaybını $1$ değerinden teğet tahmini olan $1 + 2(-0.2) = 0.60$ değerine yakın $L(0.8) = 0.72$ düzeyine indirir ($0.12$ büyüklüğündeki fark ihmal edilen $3h^2$ karesel eğriliğidir). Herhangi bir pürüzsüz yerel minimumda teğet yatay olmalıdır ($f'(x) = 0$); $L'(w) = 6w - 4 = 0$ eşitlemesi $1, 1, 0$ şeklindeki üç etiketin örneklem ortalaması olan tek küresel en küçükleyici $w^* = 2/3$ değerini verir.

<!--en:4658ee63-->
## Kısmi Türevler ve Gradyanlar

<!--en:7133f178-->
### Kısmi Türevler

<!--en:74b944d0-->
Şimdi üç örnekli problemimize $1$, $1$ ve $0$ etiketleriyle eşleştirilmiş $0$, $1$ ve $2$ skaler girdilerini verelim ve $w_1 + w_2 \cdot \textrm{input}$ afin doğrusunu uyduralım:

<!--en:7dbf47ff-->
Çok değişkenli bir $y = f(x_1, \ldots, x_n)$ fonksiyonu için $x_i$ değişkenine göre *kısmi türev*, diğer tüm değişkenleri sabit tutarken yalnızca $i$. koordinatı sarsar:

<!--en:279daf91-->
$(w_1, w_2) = (1, 0)$ noktasında $w_2 = 0$ sabit tutulduğunda $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$ elde edilir ve buradan $\frac{\partial L}{\partial w_1}(1, 0) = 2$ bulunur; $w_1 = 1$ sabit tutulduğunda ise türevi $10w_2 + 4$ olan $L(1, w_2) = 5w_2^2 + 4w_2 + 1$ elde edilir ve böylece $\frac{\partial L}{\partial w_2}(1, 0) = 4$ olur (:numref:`fig_calc_partial_slices`).

<!--en:991c3fdd-->
![$\mathbf{w} = (1, 0)$ yakınında (siyah işaretli nokta) doğru modelinin $L(w_1, w_2)$ kaybı. $w_2 = 0$ değerini sabit tutmak sabit modelin kaybı olan turuncu eğriyi, $w_1 = 1$ değerini sabit tutmak ise yeşil eğriyi kesip çıkarır. Noktadaki teğetlerinin (kesikli çizgiler) eğimleri $\partial L / \partial w_1 = 2$ ve $\partial L / \partial w_2 = 4$ değerindedir.](../img/calculus-partial-slices.svg)

<!--en:4716713d-->
Matris-vektör biçiminde (:numref:`sec_linear-algebra`), her örneği $\mathbf{X}$ matrisinin bir $(1, \textrm{input}_i)$ satırı olarak yazmak şunu verir:

<!--en:29578a16-->
Bu kısmi türevleri, `line_loss(w)` fonksiyonunu ve `float64` hassasiyetinde `w` vektörünün her seferinde bir koordinatını $h = 10^{-6}$ kadar sarsan `numerical_gradient(f, w, h=1e-6)` sonlu farklar yardımcısını tanımlayarak sayısal olarak doğrulayabiliriz:

<!--en:c3351956-->
$\mathbf{w} = (1, 0)$ noktasında `numerical_gradient(line_loss, w)` çağrısını değerlendirmek, analitik kısmi türevlerimiz olan $(2, 4)$ değerlerini $O(h) \approx 10^{-6}$ kesme hatası sınırları içinde yeniden üretir:

<!--en:f69ccbce-->
`numerical_gradient` fonksiyonunun $n$ parametre için $n$ ek $f$ değerlendirmesi gerektirdiğine dikkat edin; bu maliyet $n = 10^8$ olduğunda altından kalkılamaz hale gelir.

<!--en:72af8e7f-->
### Sonlu Farkların Sayısal Hassasiyet Sınırları

<!--en:94c23282-->
Sonlu farklar ayrıca $h$ çok küçük olduğunda kayan nokta sadeleşmesinden olumsuz etkilenir. Sonlu hassasiyette (`float64` için makine epsilonu $\epsilon \approx 2.2 \times 10^{-16}$, `float32` için $\epsilon \approx 1.2 \times 10^{-7}$), birbirine çok yakın $f(x+h) - f(x)$ sayılarını çıkarmak baştaki anlamlı basamakları yok eder (*yıkıcı sadeleşme*) ve kalan $\sim \epsilon$ yuvarlama artığını $h$ değerine böler. Böylece *kesme hatası* ($\propto h$) ile *yuvarlama hatası* ($\propto \epsilon / h$) birbiriyle yarışır:

<!--en:950c97dc-->
64 bitlik NumPy aritmetiğini derin öğrenmede varsayılan olarak kullanılan 32 bitlik kayan nokta biçimiyle karşılaştırmak için `h` adım ızgarasını `float32` türünde bir çerçeve tensörü olan `h32` nesnesine dönüştürüyoruz:

<!--en:17a8b425-->
Şimdi $w = 1$ noktasında (tam türevin $L'(1) = 2$ olduğu yerde) hem `float64` (`h`) hem de `float32` (`h32`) biçimlerinde tüm $61$ adım büyüklüğü boyunca `quotient_error(loss, 1, 2, ...)` fonksiyonunu değerlendiriyor, üzerine $3h$ kesme hatası doğrusunu ve $\epsilon / h$ `float32` yuvarlama asimptotunu yerleştiriyoruz:

<!--en:0937cbaa-->
$3h \approx \epsilon / h$ dengesini kurmak en uygun adımı $h^* \approx \sqrt{\epsilon / 3}$ noktasına yerleştirir ve biçimin basamaklarının yarısını kaybettirir (`float64` içinde $h \approx 10^{-8}$ noktasında en iyi hata $\sim 10^{-8}$, `float32` içinde $h \approx 10^{-4}$ noktasında $\sim 10^{-4}$). Zincir kuralı yoluyla analitik türev alma hem $O(n)$ maliyetinden hem de $\sqrt{\epsilon}$ hassasiyet kaybından kaçınarak `float64` sonlu farklarını birim testi gradyan denetimlerine bırakır.

<!--en:4f6e3e89-->
### Gradyan ve En Dik İniş

<!--en:14b6cb3a-->
$f: \mathbb{R}^n \to \mathbb{R}$ fonksiyonunun tüm $n$ kısmi türevini bitiştirmek, :eqref:`eq_calculus-linear-1d` ile verilen ifadeyi eşzamanlı $\mathbf{h} \in \mathbb{R}^n$ sarsımlarına genelleyen ($\mathbf{x}$ ile aynı şekle sahip) $\nabla_{\mathbf{x}} f(\mathbf{x}) = (\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n})^\top$ *gradyan* vektörünü oluşturur:

<!--en:5c5f70c8-->
Birim $\mathbf{d}$ vektörü ($\|\mathbf{d}\|_2 = 1$) boyunca $t > 0$ uzunluğundaki bir $\mathbf{h} = t\mathbf{d}$ adımı için :eqref:`eq_dot_cos` bağıntısı $f(\mathbf{x} + t\mathbf{d}) - f(\mathbf{x}) \approx t\,\|\nabla f(\mathbf{x})\|\cos\theta$ sonucunu verir. Dolayısıyla $\nabla f(\mathbf{x})$ *en dik çıkış* yönünü ($\theta = 0^\circ$), $-\nabla f(\mathbf{x})$ *en dik iniş* yönünü ($\theta = 180^\circ$) gösterir ve $\nabla f(\mathbf{x})$, $\mathbf{x}$ noktasından geçen seviye kümesine diktir ($\theta = 90^\circ$) (:numref:`fig_calc_gradient_field`).

<!--en:b4eb400a-->
![Doğru modelinin $L(w_1, w_2)$ kaybına ait seviye kümeleri. Gradyanlar (kırmızı) taban noktalarından geçen seviye kümesine diktir ve yokuş yukarı yönelir. $\mathbf{w} = (1, 0)$ noktasından (siyah işaretli nokta) $\eta = 0.1$ ile başlayan gradyan inişi (turuncu eğri), doğrudan minimuma yönelmeyen $-\nabla L$ boyunca harekete geçer ve zikzak çizerek minimuma yaklaşır.](../img/calculus-gradient-field.svg)

<!--en:5b0e695d-->
Bu özellik $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$ biçimindeki *gradyan inişi* kuralını motive eder: $\mathbf{w} = (1, 0)$ noktasından $\eta = 0.1$ öğrenme oranıyla atılan tek bir adım $(1, 0) - 0.1(2, 4) = (0.8, -0.4)$ noktasına geçerek kaybı $1.0$ değerinden $0.4$ değerine indirir. Peki :numref:`fig_calc_gradient_field` içinde en dik iniş neden doğrudan $\mathbf{w}^* = (7/6, -1/2)$ küresel minimumuna yönelmek yerine vadi boyunca zikzak çizer? Çünkü "en dik" kavramı, her koordinatın birimine bağlı olan $\|\mathbf{h}\|_2$ Öklid adım uzunluğu birimi başına ölçülür: bir öznitelik eksenini germek onun eşyükselti eğrilerini yassılaştırır ve $-\nabla L$ yönünü minimumdan uzağa eğer; pratikte öznitelikleri standartlaştırmanın (:numref:`sec_pandas`) ve eğriliği ön koşullandırmanın (:numref:`chap_optimization`) bu kadar önemli olmasının nedeni budur.

<!--en:dba3e234-->
### Matris Kalkülüsü Özdeşlikleri

<!--en:48b96484-->
Üç vektör gradyanı özdeşliği (:numref:`sec_mdl-matrix-calculus`), koordinatları tek tek açmadan vektör ifadelerinin türevini almamıza olanak tanır:

<!--en:43c872a0-->
$L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2 = \mathbf{w}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{w} - 2(\mathbf{X}^\top\mathbf{y})^\top\mathbf{w} + \mathbf{y}^\top\mathbf{y}$ açılımını yapıp bu kuralları uygulamak şunu verir:

<!--en:67a5b0f2-->
Sözel olarak ifade edersek, gradyanın her bileşeni $\mathbf{X}$ matrisinin ilgili öznitelik sütunu ile $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ artık vektörünün nokta çarpımının iki katıdır; $\nabla L(\mathbf{w}^*) = \mathbf{0}$ optimum noktasında tahmin hataları her özniteliğe diktir.

<!--en:ce6ecec8-->
## Zincir Kuralı

<!--en:6f8e0b0d-->
Derin ağlar iç içe geçmiş pek çok katmanı $y = f_L(f_{L-1}(\cdots f_1(\mathbf{x})\cdots))$ biçiminde birleştirir; bu bileşkeleri açıkça yazmadan türevlerini almak *zincir kuralına* dayanır.

<!--en:ec5a11eb-->
Skaler $z = f(u)$ ve $u = g(x)$ fonksiyonları için değişim hızları çarpılır: $\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$. Daha genel olarak her biri $u_j = g_j(x_1, \ldots, x_n)$ olan değişkenler için $z = f(u_1, \ldots, u_m)$ ise değişim hızları her $x_i \to u_j \to z$ yolu boyunca çarpılır ve tüm paralel yollar üzerinden toplanır:

<!--en:04b6fd58-->
burada $\mathbf{J} \in \mathbb{R}^{m \times n}$, elemanları $J_{ji} = \frac{\partial u_j}{\partial x_i}$ olan, $\mathbf{u}$ vektörünün $\mathbf{x}$ vektörüne göre *Jacobi matrisidir*. Bir $\mathbf{u} = \mathbf{A}\mathbf{x} - \mathbf{y}$ afin dönüşümü için Jacobi matrisi yalnızca $\mathbf{J} = \mathbf{A}$ olur.

<!--en:c0949c8c-->
Küçük bir örneği elle çözmeye değer. $(x_1, x_2) = (1, 2)$ noktasında değerlendirilen, $u = x_1 x_2$ ve $v = x_2^2$ olmak üzere $z = u^2 + v$ fonksiyonunu ele alalım. $x_2$ girdisi $z$ çıktısına biri $u$ üzerinden, diğeri $v$ üzerinden olmak üzere iki yoldan ulaşır (:numref:`fig_calc_chain_paths`). Her yol kendi yerel türevlerinin çarpımı kadar katkıda bulunur ve iki katkı toplanır: $\partial z / \partial x_2 = 4 \cdot 1 + 1 \cdot 4 = 8$.

<!--en:02554915-->
![$(x_1, x_2) = (1, 2)$ noktasında $u = x_1 x_2$ ve $v = x_2^2$ ile $z = u^2 + v$ için zincir kuralı. Her kutu bir değişkenin değerini (siyah değer) ve $z$ çıktısının ona göre türevini (kırmızı türev) gösterir; her kırmızı ok ise yerel bir türev taşır. Türevler bir yol boyunca çarpılır ve $x_2$ düğümünde olduğu gibi iki yolun buluştuğu yerde toplanır.](../img/calculus-parallel-dag.svg)

<!--en:f63a3677-->
Doğru kaybımız $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ ifadesini iki aşamaya, yani (1) Jacobi matrisi $\mathbf{J} = \mathbf{X}$ olan iç artıklar $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ ve (2) gradyanı $\nabla_{\mathbf{r}} L = 2\mathbf{r}$ olan dış karesel norm $L = \|\mathbf{r}\|^2$ aşamalarına ayırdığımızda, çok değişkenli zincir kuralı iki geçişte $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r})$ sonucunu elde eder:

<!--en:6936402f-->
*İleri geçiş* $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ ve $L = \mathbf{r}^\top\mathbf{r}$ değerlerini hesaplar; *geri geçiş* (*geri yayılım*) ise $2\mathbf{r}$ vektörünü $\mathbf{X}^\top$ ile çarparak tüm parametrelere göre tam gradyanı yaklaşık bir ileri değerlendirme maliyetiyle hesaplar. :numref:`sec_autograd` içinde bu mekanik geri geçişi çerçevenin otomatik türev alma motoruna devrediyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:825f904e-->
$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$ türevi teğet doğrunun eğimini ve $f(x+h) \approx f(x) + f'(x)h$ yerel doğrusal yaklaşıklığını verir. $f: \mathbb{R}^n \to \mathbb{R}$ için $\nabla_{\mathbf{x}} f(\mathbf{x})$ gradyanı tüm kısmi türevleri bir araya getirir, $f(\mathbf{x}+\mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h}$ yaklaşıklığını sağlar ve (seviye kümelerine dik olarak) en dik çıkış yönünü göstererek $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$ gradyan inişini motive eder. $O(n)$ değerlendirmeye mal olan ve yıkıcı sadeleşme yüzünden hassasiyet kaybeden ($\sim \sqrt{\epsilon}$) sonlu farkların aksine, $\nabla_{\mathbf{x}} z = \mathbf{J}^\top \nabla_{\mathbf{u}} z$ çok değişkenli zincir kuralı tam gradyanları kayıptan tüm parametrelere tek bir geri geçişte (*geri yayılım*) yayar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:11ffcb1a-->
1. **Hem taban hem üs değişirken $x^x$ fonksiyonunun türevini alma.** $x > 0$ için $x$ değişkeninin hem tabanda hem de üste yer aldığı $f(x) = x^x$ fonksiyonunu ele alın.
    1. Yalnızca kuvvet kuralını uygulamanın (üssü sabit kabul edip $x \cdot x^{x-1} = x^x$ bulmanın) ve yalnızca üstel kuralı uygulamanın (tabanı sabit kabul edip $x^x \log x$ bulmanın) neden yanlış olduğunu açıklayın.
    1. $x^x = e^{x \log x}$ biçiminde yeniden yazın ve $f'(x)$ türevini bulmak için zincir kuralı ile çarpım kuralını uygulayın. Gerçek türevin 1. şıktaki iki naif yanıtın *toplamı* olduğuna dikkat edin; $u = x, v = x$ boyunca $g(u, v) = u^v$ fonksiyonuna uygulanan iki değişkenli zincir kuralını kullanarak bunun neden gerçekleştiğini açıklayın.

<!--en:e70f34e9-->
1. **Karesel hata neden ortalamayı ve mutlak hata neden ortancayı verir?** Tek parametreli bir modelin skaler etiketleri $y_1, \ldots, y_n$ olan $n$ eğitim örneği için sabit $w \in \mathbb{R}$ değerini tahmin ettiğini varsayın.
    1. Karesel hatalar toplamı $L_2(w) = \sum_{i=1}^n (w - y_i)^2$ ifadesinin $w$ parametresine göre türevini alın, türevi sıfıra eşitleyin ve tek en küçükleyicinin örneklem *ortalaması* $w^* = \frac{1}{n}\sum_{i=1}^n y_i$ olduğunu kanıtlayın.
    1. Şimdi mutlak hatalar toplamı $L_1(w) = \sum_{i=1}^n |w - y_i|$ ifadesini ele alın. Etiketlerden herhangi birine ($y_i$) eşit olmayan her $w$ noktasında $L_1'(w)$ türevinin, $w$ değerinden kesin küçük etiketlerin sayısından $w$ değerinden kesin büyük etiketlerin sayısının çıkarılmasına eşit olduğunu gösterin. Hangi $w$ değerlerinde $L_1'(w)$ mevcut değildir? Buradan $L_1(w)$ fonksiyonunun $\{y_1, \ldots, y_n\}$ kümesinin herhangi bir örneklem *ortancasının* en aza indirdiği sonucuna varın.
    1. Dört etiket $\{1, 1, 0, 10\}$ için $L_2$ en küçükleyicisini (örneklem ortalaması) ve $L_1$ en küçükleyicisini (örneklem ortancası) hesaplayın. Aykırı etiket $10$ bozulup $100$ olursa her iki en küçükleyiciye ne olur?

<!--en:8d227e94-->
1. **Öklid normunun gradyanı.** Sıfırdan farklı herhangi bir $\mathbf{x} \neq \mathbf{0}$ vektörü için karesi alınmamış Öklid normu $f(\mathbf{x}) = \|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^n x_i^2}$ fonksiyonunun $\nabla_{\mathbf{x}} f(\mathbf{x})$ gradyanını hesaplayın ve tanımlı olduğu her yerde $\|\nabla_{\mathbf{x}} f(\mathbf{x})\|_2 = 1$ olduğunu doğrulayın. Başlangıç noktası $\mathbf{x} = \mathbf{0}$ üzerinde gradyana ne olur ve neden?

<!--en:5253e0cf-->
1. **Gradyan inişinin adım büyüklüğü kararlılığı.** $\eta > 0$ öğrenme oranıyla $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$ gradyan inişi güncellemesi yoluyla eşyönlü karesel çanak $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$ fonksiyonunun en aza indirildiğini düşünün.
    1. $\mathbf{x}_0 = (1, 1)^\top$ noktasından başlayarak üç öğrenme oranı seçimi ($\eta = 0.1$, $\eta = 1.0$ ve $\eta = 2.0$) için tek bir adımdan sonraki $\mathbf{x}_1$ vektörünü ve yeni amaç değeri $f(\mathbf{x}_1)$ büyüklüğünü hesaplayın.
    1. $\mathbf{x}_{k+1}$ vektörünü $\mathbf{x}_k$ ve $\eta$ cinsinden kapalı formda yazın. Hangi $\eta > 0$ öğrenme oranı aralığında bir gradyan inişi adımı sıfırdan farklı herhangi bir $\mathbf{x}_k \neq \mathbf{0}$ başlangıç noktasından $f(\mathbf{x})$ değerini kesin olarak azaltır? Hangi özel $\eta$ değeri tek adımda doğrudan $\mathbf{x}^* = \mathbf{0}$ küresel minimumuna sıçrar ve $\eta > 1$ olduğunda ne olur?
    1. Hem $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$ hem de genel bir türevlenebilir $f$ amaç fonksiyonu için bir gradyan inişi adımının parametre vektörünü değiştirmeden bıraktığı ($\mathbf{x}_{k+1} = \mathbf{x}_k$) durağan $\mathbf{x}$ noktalarını nitelendirin.

<!--en:2aa487b4-->
1. [code] **Merkezi farklar ile ileri farkların karşılaştırılması.** ● Bu bölümde incelenen tek taraflı *ileri fark* $\frac{f(x+h) - f(x)}{h}$ ifadesinin kesme hatası $O(h)$ mertebesindedir. Simetrik *merkezi fark*

   $$\frac{f(x+h) - f(x-h)}{2h}$$

   ise $O(h)$ mertebesindeki karesel terimlerin birbirini götürmesi için $f$ fonksiyonunu $x+h$ ve $x-h$ noktalarında değerlendirir. `quotient_error` fonksiyonunun merkezi fark sürümünü yazın ve `float64` hassasiyetinde logaritmik $h$ değerleri ızgaramız boyunca değerlendirin:
    1. $w = 1$ noktasında karesel kayıp $L(w) = 3w^2 - 4w + 2$ için ileri fark ve merkezi fark hata eğrilerini aynı log-log eksenlerinde çizdirin. Karesel bir fonksiyonda büyük $h = 10^{-1}$ değerinde bile merkezi fark hatası neden doğrudan makine epsilonuna ($\sim 10^{-16}$) düşer?
    1. Şimdi karşılaştırmayı karesel olmayan bir fonksiyonda, $x = 0$ noktasında ($f'(0) = 1$ olduğu yerde) $f(x) = e^x$ üzerinde tekrarlayın. Merkezi fark eğrisinin büyük $h$ kesme kolunun eğimini $1$ eğimli ileri fark koluyla karşılaştırın, her yöntem için en uygun adım büyüklüğü $h^*$ değerini ve ulaşılabilir en küçük hatayı belirleyin ve $e^{\pm h} = 1 \pm h + \frac{h^2}{2} \pm \frac{h^3}{6} + \cdots$ Taylor açılımını kullanarak her ikisini de açıklayın.

<!--en:d457ddb3-->
1. [code] **`float64` ve `float32` biçimlerinde gradyan denetimi.** ● Sonlu farklar eğitim için çok yavaş olsa da merkezi sonlu farklar elle türetilmiş veya özel çekirdekli gradyanların birim testleri için altın standarttır.
    1. $f: \mathbb{R}^n \to \mathbb{R}$ için merkezi farklar yoluyla $\nabla f(\mathbf{x})$ tahminini hesaplayan bir `central_gradient(f, x, h=1e-5)` fonksiyonu yazın. Rastgele bir $\mathbf{x} \in \mathbb{R}^5$ vektöründe *simetrik olmayan* rastgele bir $5 \times 5$ boyutlu $\mathbf{A}$ matrisi üzerinde $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ karesel form gradyan özdeşliğini sınamak için bu fonksiyonu `float64` hassasiyetinde kullanın ve beş koordinat boyunca en büyük bağıl hatayı raporlayın.
    1. Şimdi aynı denetimi ($\mathbf{A}$ matrisinin simetrik olmadığı unutulduğunda sık yapılan bir hata olan) *hatalı* $2\mathbf{A}\mathbf{x}$ formülüne karşı çalıştırın. Bağıl hata şimdi ne kadar büyüktür?
    1. Son olarak, çerçeve tensörlerini kullanarak 32 bitlik `float32` biçiminde $h \in \{10^{-1}, 10^{-2}, \ldots, 10^{-6}\}$ boyunca doğru $(\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ formülünün denetimini tekrarlayın. `float32` içinde hangi $h$ en küçük bağıl hataya ulaşır, bu değer ileri fark optimumu $h^* \approx 10^{-4}$ değerinden neden farklıdır ve `float32` içinde doğru bir gradyan gerçekleştirimini hatalı olandan hangi bağıl hata eşiği temiz biçimde ayırır?

<!--en:f162ccbe-->
[Tartışmalar](https://d2l.discourse.group/t/32)

<!--en:c02ea5db-->
[Tartışmalar](https://d2l.discourse.group/t/33)

<!--en:6e9d2b15-->
[Tartışmalar](https://d2l.discourse.group/t/197)

<!--en:1575f8ea-->
[Tartışmalar](https://d2l.discourse.group/t/17969)

<!--en:0cc0fd39-->
Diferansiyel Kalkülüs: Türevler, Gradyanlar, Jacobi Matrisleri ve Zincir Kuralı<br>**yerel doğrusal yaklaşıklıklar · teğet eğimleri · en dik iniş · hesaplama DAG'leri · sonlu fark sınırları**

<!--en:9b0361c4-->
::: {.slide title="Kalkülüs Öğrenmeyi Neden Yönlendirir: Optimizasyonun Pusulası"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:b0b2ea51-->
- **Pürüzsüz vekiller düz 0–1 doğruluğunun yerini alır:** Basamak fonksiyonu hatasının hemen her yerde eğimi sıfırdır; pürüzsüz kayıplar (çapraz entropi, MSE) ise $f(x+h) \approx f(x) + f'(x)h$ yerel teğetini sağlar.

<!--en:7233b752-->
- **$d+1$ kör yoklamaya karşı tek gradyan:** $d = 10^9$ ağırlığı tek tek sarsmak $10^9$ ileri geçiş gerektirirken, $\nabla_{\mathbf{w}}\mathcal{L}$ tek bir geri geçişte tüm $d$ koordinat boyunca yokuş yukarı yönü gösterir.

<!--en:83777c05-->
::: {.slide title="Kesen Eğimlerinden Türeve"}

<!--en:bd012d73-->
[Tek Değişkenli Kalkülüs]{.kicker}

<!--en:fbf2101b-->
- **Türev** $f'(x)$ anlık değişim hızıdır, yani $h \to 0$ iken $(x, f(x))$ ile $(x+h, f(x+h))$ arasındaki **kesen eğiminin** limitidir:
  $$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

<!--en:fd6e97a0-->
- $w = 1$ noktasında $L(w) = 3w^2 - 4w + 2$ üzerinde $L(1+h) = 1 + 2h + 3h^2$ açılımı $\frac{L(1+h)-L(1)}{h} = 2 + 3h \to 2$ sonucunu verir:

<!--en:2de1039e-->
::: {.slide title="Yerel Doğrusal Yaklaşıklık Olarak Teğet Doğrunun Görselleştirilmesi"}

<!--en:2e4fe053-->
[Yerel Doğrusallık]{.kicker}

<!--en:9b1d2771-->
- **$a$ noktası çevresinde birinci mertebe Taylor açılımı:**
  $$f(x) \approx f(a) + f'(a)(x - a)$$
  $w = 1$ noktasında ($L(1) = 1$, $L'(1) = 2$) teğet doğrusu $T(w) = 1 + 2(w - 1) = 2w - 1$ olur.

<!--en:53adeff8-->
- **Yerel doğrusallık gradyan inişini neden doğrular:** $\eta > 0$ öğrenme oranıyla küçük bir $\Delta w = -\eta L'(w)$ adımı için:
  $$L\big(w - \eta L'(w)\big) \approx L(w) - \eta \big[L'(w)\big]^2 < L(w)$$

<!--en:c87398d1-->
- $w = 1$ noktasından $\eta = 0.1$ ile adım atmak $w = 1 - 0.1(2) = 0.8$ verir ve $L$ kaybını $1.0$ değerinden $0.72$ değerine düşürür (teğet tahmini: $0.60$). $L'(w^*) = 6w^* - 4 = 0$ eşitlemesi $w^* = 2/3$ küresel minimumunu bulur.

<!--en:d422adfc-->
::: {.slide title="Temel Türev Alma Kuralları ve Çarpım Kuralı"}

<!--en:8761149c-->
[Analitik Türev Alma]{.kicker}

<!--en:65cfcb23-->
| Fonksiyon | Türev $\frac{d}{dx}$ | Kural | Formül |

<!--en:3ae81821-->
| Sabit $C$ | $0$ | **Doğrusallık** | $(\alpha u + \beta v)' = \alpha u' + \beta v'$ |

<!--en:48112488-->
| Kuvvet $x^n$ | $n x^{n-1}$ | **Çarpım** | $(u\,v)' = u'v + u\,v'$ |

<!--en:3def97e7-->
| Üstel $e^x$ | $e^x$ | **Bölüm** | $(u/v)' = (u'v - u\,v')/v^2$ |

<!--en:df4c84c5-->
| Logaritma $\ln x$ | $1/x$ | **$3w^2 - 4w + 2$** | $3(2w) - 4(1) = 6w - 4$ |

<!--en:f94a93c3-->
- **Çarpım kuralı geometrisi:** $f(x)g(x)$ dikdörtgenini $h$ kadar genişletmek $g(x)f'(x)h + f(x)g'(x)h$ toplamında iki şerit ve $h \to 0$ iken kaybolan $O(h^2)$ mertebesinde bir köşe ekler.

<!--en:ef667715-->
::: {.slide title="Kısmi Türevler: Çok Değişkenli Bir Yüzeyi Dilimleme"}

<!--en:a36b8745-->
[Çok Değişkenli Kalkülüs]{.kicker}

<!--en:f0c122a0-->
- $f: \mathbb{R}^n \to \mathbb{R}$ için $\frac{\partial f}{\partial x_i}$ **kısmi türevi**, $x_i$ dışındaki tüm koordinatları sabit tutarak 1B bir kesitin eğimini ölçer:
  $$\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_n)}{h}$$

<!--en:9747374f-->
- $\mathbf{w} = (1, 0)$ noktasında $L(w_1, w_2) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ doğru kaybımızı dilimlemek $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$ ve $L(1, w_2) = 5w_2^2 + 4w_2 + 1$ verir; buradan $\frac{\partial L}{\partial w_1} = 2$ ve $\frac{\partial L}{\partial w_2} = 4$ bulunur:

<!--en:4ea1b61f-->
::: {.slide title="Gradyan Vektörü: En Dik Çıkış, İniş ve Seviye Eğrileri"}

<!--en:3353e0e3-->
[Gradyan Geometrisi]{.kicker}

<!--en:74437d8b-->
- Tüm $n$ kısmi türevi üst üste dizmek $\nabla_{\mathbf{x}} f(\mathbf{x}) = \big[\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n}\big]^\top \in \mathbb{R}^n$ **gradyanını** oluşturur.

<!--en:0f24fd93-->
- Cauchy-Schwarz eşitsizliği uyarınca, $\nabla f(\mathbf{x})$ ile $\theta$ açısı yapan birim $\mathbf{u}$ vektörü boyunca yönlü değişim hızı $D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^\top \mathbf{u} = \|\nabla f(\mathbf{x})\|_2 \cos\theta$ değeridir:
  - **En dik çıkış ($\theta = 0^\circ$):** $\nabla f(\mathbf{x})$ doğrudan yokuş yukarı yönelir.
  - **En dik iniş ($\theta = 180^\circ$):** $-\nabla f(\mathbf{x})$ doğrudan yokuş aşağı yönelir.
  - **Seviye eğrilerine diklik ($\theta = 90^\circ$):** $f(\mathbf{x}) = c$ eşyükselti eğrileri boyunca $D_{\mathbf{u}} f = 0$ olur.

<!--en:17539517-->
::: {.slide title="Çok Değişkenli Doğrusal Yaklaşıklık ve Gradyan İnişi Adımı"}

<!--en:106df48d-->
[Birinci Mertebe Optimizasyon]{.kicker}

<!--en:8cf03165-->
Tüm $n$ koordinatı aynı anda $\boldsymbol{\epsilon} \in \mathbb{R}^n$ kadar sarsmak her eksendeki doğrusal değişimleri toplar:

<!--en:8a82567b-->
- **Garantili yerel azalma:** Küçük bir $\eta > 0$ öğrenme oranıyla $\boldsymbol{\epsilon} = -\eta \nabla_{\mathbf{x}} f(\mathbf{x})$ gradyan inişi adımını seçmek şunu verir:
  $$f\big(\mathbf{x} - \eta \nabla_{\mathbf{x}} f(\mathbf{x})\big) \approx f(\mathbf{x}) - \eta \big\|\nabla_{\mathbf{x}} f(\mathbf{x})\big\|_2^2 \le f(\mathbf{x})$$

<!--en:2421b398-->
- $\nabla_{\mathbf{x}} f(\mathbf{x}) \neq \mathbf{0}$ olduğu ve $\eta$ doğrusal yaklaşıklığın geçerli kalacağı kadar küçük seçildiği sürece her adım $f$ değerini kesin olarak azaltır.

<!--en:623ff18a-->
- **Gradyan inişi neden zikzak çizer:** Doğru modelimizde $\mathbf{w}_0 = [1, 0]^\top$ noktasında $\nabla L(\mathbf{w}_0) = [2, 4]^\top$ olur. $\eta = 0.1$ ile tek bir adım şu güncellemeyi yapar:
  $$\mathbf{w}_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix} - 0.1 \begin{bmatrix} 2 \\ 4 \end{bmatrix} = \begin{bmatrix} 0.8 \\ -0.4 \end{bmatrix}, \quad L(\mathbf{w}_1) = 0.40 < 1.0$$

<!--en:37669c17-->
- $-\nabla L$ yönü $\mathbf{w}^* = [7/6, -1/2]^\top$ merkezine yönelmek yerine *eliptik* eşyükselti eğrilerine dik olduğundan yörünge vadi boyunca zikzak çizerek iner.

<!--en:a3bdabb4-->
::: {.slide title="Çok Değişkenli Zincir Kuralı ve Hesaplama DAG'leri"}

<!--en:f5f26c40-->
[Bileşkeler ve DAG'ler]{.kicker}

<!--en:073f9d6b-->
- **Tek yollu zincir kuralı:** $z = f(u)$ ve $u = g(x)$ olduğunda yerel duyarlılıklar $x \to u \to z$ kenar dizisi boyunca çarpılır:
  $$\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$$

<!--en:c1ea5a0b-->
- **Bir DAG üzerinde çok değişkenli zincir kuralı:** $y = f(\mathbf{u})$ ara düğümler $u_1, \ldots, u_m$ üzerine ve her $u_i = g_i(\mathbf{x})$ ise girdiler $x_1, \ldots, x_n$ üzerine bağlı olduğunda:
  $$\frac{\partial y}{\partial x_j} = \sum_{i=1}^m \frac{\partial y}{\partial u_i} \frac{\partial u_i}{\partial x_j} \quad \Longleftrightarrow \quad \nabla_{\mathbf{x}} y = \mathbf{J}^\top \nabla_{\mathbf{u}} y$$

<!--en:3f877869-->
- **Çizge kuralı:** $x_j$ noktasından $y$ noktasına giden her yönlü yol boyunca kenar ağırlıklarını (yerel türevleri) çarpın, ardından **tüm paralel yollar üzerinden toplayın**.

<!--en:ef967a43-->
::: {.slide title="Çözümlü Örnek: Bir Hesaplama DAG'si Üzerinde Paralel Yolları Toplama"}

<!--en:554e0ed7-->
[Uygulamada Çok Değişkenli Zincir Kuralı]{.kicker}

<!--en:f5ceab83-->
$(x_1, x_2) = (1, 2)$ noktasında $u = x_1 x_2$ ve $v = x_2^2$ ile $z = u^2 + v$ için:

<!--en:701e3104-->
- **İleri geçiş (mavi yön):** $u = 2,\; v = 4 \implies z = 2^2 + 4 = 8$.

<!--en:0f568de6-->
- **Geri geçiş (kırmızı yön):** Üst akış eşlenikleri $\frac{\partial z}{\partial u} = 2u = 4$ ve $\frac{\partial z}{\partial v} = 1$ değerindedir:
  $$\frac{\partial z}{\partial x_1} = 4 \cdot 2 = 8, \quad \frac{\partial z}{\partial x_2} = 4(1) + 1(4) = 8$$

<!--en:6098f9b6-->
- $\frac{\partial z}{\partial u} = 4$ değerini yeniden kullanmak $z(x_1, x_2)$ ifadesinin sembolik açılımını önler.

<!--en:710b680e-->
::: {.slide title="Matris Kalkülüsü Özdeşlikleri ve Vektör Değerli Jacobi Matrisleri"}

<!--en:08e5232d-->
[Vektör ve Matris Kalkülüsü]{.kicker}

<!--en:ed87852b-->
| İfade | Fonksiyon $f(\mathbf{x})$ | Gradyan / Jacobi matrisi | Derin öğrenme uygulaması |

<!--en:f7baacb3-->
| **Doğrusal form** | $\mathbf{a}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}$ | Doğrusal nöron $\mathbf{w}^\top \mathbf{x} + b$ |

<!--en:0569b947-->
| **Karesel form** | $\mathbf{x}^\top \mathbf{A} \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ | Hesse terimleri ($\mathbf{A} = \mathbf{A}^\top$ ise $2\mathbf{A}\mathbf{x}$) |

<!--en:1cd38ae2-->
| **Karesel $L_2$ normu** | $\|\mathbf{x}\|_2^2 = \mathbf{x}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}\|\mathbf{x}\|_2^2 = 2\mathbf{x}$ | Ağırlık sönümü ve MSE artıkları |

<!--en:ad10c17c-->
| **En küçük kareler** | $\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$ | $\nabla_{\mathbf{w}} L = 2\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ | Doğrusal regresyon yığın gradyanı |

<!--en:441ef7f1-->
| **Vektör dönüşümü** | $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{m \times n},\; (\mathbf{J}_{\mathbf{f}})_{ij} = \frac{\partial f_i}{\partial x_j}$ | Katmanları zincirleme: $\mathbf{J}_{\mathbf{f} \circ \mathbf{g}} = \mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}$ |

<!--en:4c9b0701-->
Herhangi bir $\mathbf{u} = \mathbf{A}\mathbf{x} + \mathbf{b}$ afin dönüşümü için $\mathbf{J}_{\mathbf{u}}(\mathbf{x}) = \mathbf{A}$ olduğundan, $\nabla_{\mathbf{u}} y$ gradyanını geriye yaymak $\mathbf{A}^\top$ ile çarpmaya karşılık gelir: $\nabla_{\mathbf{x}} y = \mathbf{A}^\top \nabla_{\mathbf{u}} y$.

<!--en:dc5877d2-->
::: {.slide title="Zincir Kuralından Geri Yayılıma: Vektör-Jacobi Çarpımları"}

<!--en:37c3ee3d-->
[İleri ve Geri Geçişler]{.kicker}

<!--en:abcf1fe8-->
- **İki aşamalı çizge ($\mathbf{w} \to \mathbf{r} \to L$):** İleri geçiş $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ ve $L = \|\mathbf{r}\|_2^2$ değerlerini hesaplar.

<!--en:2c7c60c4-->
- **Geri VJP:** $\nabla_{\mathbf{r}} L = 2\mathbf{r}$ gradyanını $O(mn)$ FLOP maliyetle $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r})$ biçiminde geriye yayar:

<!--en:67634904-->
::: {.slide title="Neden Yalnızca Sayısal Sonlu Farklar Kullanmıyoruz?"}

<!--en:01e101ba-->
[Sayısal ve Analitik Türev Alma]{.kicker}

<!--en:2a67ea66-->
$f'(x) \approx \frac{f(x+h) - f(x)}{h}$ yaklaşıklığının derin öğrenmede **iki ölümcül kusuru** vardır:

<!--en:45c0f3f8-->
1. **Sayısal V eğrisi:**
   - **Çok büyük $h$:** Taylor kesme hatası $O(h)$ hızında büyür (merkezi farklar için $O(h^2)$).
   - **Çok küçük $h$:** Birbirine çok yakın $f(x+h) - f(x)$ kayan nokta sayılarını çıkarmak mantis bitlerini siler (**yıkıcı sadeleşme**, hata $\sim \epsilon / h$, `float32` hassasiyetini $\sim 4$ geçerli basamakla sınırlar).

<!--en:b6cf0bff-->
2. **Hesaplamalı $O(d)$ patlaması:** $d = 10^9$ ağırlığı sarsmak adım başına **$10^9 + 1$ ileri geçiş** gerektirirken, ters kip otomatik türev alma (§{sec_autograd}) **tek bir geri geçiş** alır.

<!--en:8e717126-->
::: {.slide title="Kavram Kontrolü: Gradyanlar, Seviye Eğrileri ve Zincir Kuralı"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:fc0740c9-->
1. **Gradyan geometrisi:** $\mathbf{x} = (1, 2)$ noktasında $\nabla f(\mathbf{x}) = [3, -4]^\top$ veriliyor. **En dik iniş** birim vektörü $\mathbf{u}^*$, değişim hızı $D_{\mathbf{u}^*} f(\mathbf{x})$ ve seviye eğrisine teğet bir vektör nedir?

<!--en:db4a526f-->
2. **Matris kalkülüsü tuzağı:** Simetrik olmayan $\mathbf{A} = [[1, 2], [0, 1]]$ ve $\mathbf{x} = [1, 1]^\top$ için $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x})$ nedir? $2\mathbf{A}\mathbf{x}$ neden yanlıştır?

<!--en:f068524e-->
3. **Derin ağlara ölçekleme:** $d = 10^8$ parametre için merkezi farklar geri yayılıma kıyasla adım başına kaç ileri geçiş gerektirir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:13e7aad7-->
1. $\|\nabla f\|_2 = 5 \implies \mathbf{u}^* = \mathbf{[-3/5,\, 4/5]^\top}$ ve değişim hızı $-\|\nabla f\|_2 = \mathbf{-5}$ olur. Teğet vektör: $\mathbf{[4, 3]^\top}$ ($3(4) - 4(3) = 0$).

<!--en:c9c83500-->
2. $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x} = \mathbf{[4, 4]^\top}$ ($\mathbf{A} \neq \mathbf{A}^\top$ olduğundan $2\mathbf{A}\mathbf{x} = [6, 2]^\top$ devrik çarpım kuralı terimini kaçırır).

<!--en:06c13fb1-->
3. Merkezi farklar **$2d = 2 \times 10^8$ ileri geçiş** gerektirir; geri yayılım ise **1 ileri + 1 geri geçiş** ($\approx 2\text{--}3\times$ tek bir ileri geçiş) alır.

<!--en:0ce49791-->
::: {.slide title="Özet: Kalkülüs Nesneleri, Şekiller, Geometri ve Optimizasyon Rolleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:4db68606-->
| Kalkülüs nesnesi | Formül | Şekil | Geometrik anlam | Derin öğrenmedeki rolü |

<!--en:3d998d7e-->
| **Türev** $f'(x)$ | $\lim_{h \to 0} \frac{f(x+h)-f(x)}{h}$ | `()` | $x$ noktasındaki teğet eğimi | 1B doğrusal yaklaşıklık $f(x+h) \approx f(x) + f'(x)h$ |

<!--en:66674809-->
| **Kısmi türev** $\frac{\partial f}{\partial x_i}$ | $x_{j \neq i}$ sabitken türev | `()` | $i$ ekseni kesit eğimi | Kaybın tek bir $w_i$ ağırlığına duyarlılığı |

<!--en:4d8c76bd-->
| **Gradyan** $\nabla_{\mathbf{x}} f(\mathbf{x})$ | $[\partial f/\partial x_1, \ldots, \partial f/\partial x_n]^\top$ | **`(n,)`** | Eşyükselti eğrilerine $\perp$ yokuş yukarı yönelir | İniş adımı $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla_{\mathbf{w}}\mathcal{L}$ |

<!--en:2d9a0cbf-->
| **Jacobi matrisi** $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ | $(\mathbf{J}_{\mathbf{f}})_{ij} = \partial f_i / \partial x_j$ | **`(m, n)`** | Yerel doğrusal dönüşüm $\mathbf{J}\mathbf{h}$ | Katmandan katmana duyarlılık matrisi |

<!--en:8b4f33b9-->
| **Zincir kuralı (VJP)** | $\nabla_{\mathbf{x}} y = \mathbf{J}_{\mathbf{u}}(\mathbf{x})^\top \nabla_{\mathbf{u}} y$ | `(n,)` | Tüm DAG yolları üzerinden toplam | Ters kip geri yayılım (§{sec_autograd}) |

<!--en:bde749dc-->
| **Sonlu fark** | $\frac{f(x+h)-f(x-h)}{2h}$ | $2d$ değerlendirme | $[x-h, x+h]$ üzerinde kesen eğimi | `float64` içinde birim testi gradyan denetimleri |
