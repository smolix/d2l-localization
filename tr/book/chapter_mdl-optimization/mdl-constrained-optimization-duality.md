<!--en:2867bcfd-->
# Kısıtlı Optimizasyon

<!--en:0e94fa30-->
Bu noktaya kadar optimize ettiğimiz her parametre herhangi bir gerçel değeri almakta serbestti; bu nedenle bir minimum bulmak, gradyanın sıfırlandığı bir noktayı aramak anlamına geliyordu. Derin öğrenmedeki pek çok büyüklük bu serbestliğe sahip değildir. Dikkat ağırlıkları negatif olmamalı ve toplamları bire eşit olmalıdır; gradyan kırpma bir güncellemenin normunu belirli bir eşikte sınırlar; bir norm bütçesi ağırlık vektörünün büyüklüğünü kısıtlar ve bir destek vektör makinesi her eğitim marjının en az bir olmasını şart koşar. Değişkenler olurlu bir küme içinde kalmak zorunda olduğunda gradyan optimumda nadiren sıfırlanır ve önceki bölümlerin sıfır gradyan testi geçerliliğini yitirir. Kısıtlar altında en uygun noktayı nasıl tanır ve nasıl hesaplarız?

<!--en:40c9fac7-->
Gradyan kırpma en yalın somut örneği sunar. $\mathbf{y} = (3, 4)$ vektörünü normu en fazla $1$ olacak biçimde kırpmak istediğimizi varsayalım. Vektörü birim uzunluğa yeniden ölçeklemek, birim disk üzerinde $\mathbf{y}$ noktasına en yakın nokta olan $(0.6, 0.8)$ vektörünü döndürür. Başka bir deyişle $(0.6, 0.8)$, $\|\mathbf{x}\| \le 1$ diski üzerinde $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ karesel uzaklığını minimize ederek $f = 8$ optimal değerine ulaşır. Ne var ki bu noktadaki gradyan $(-2.4, -3.2)$ olup sıfırın yakınında bile değildir. $(0.6, 0.8)$ noktasını optimal kılan şey, *izin verilen* hiçbir yönün $f$ değerini düşürmemesidir: $\|\mathbf{x}\| \le 1$ koşulunu koruyan her hareket birinci mertebeden $f$ değerini ya artırır ya da değiştirmez. Bu tür problemleri ele almak için hem sıfır gradyan koşulunun hem de tek başına bırakıldığında olurlu kümenin dışına adım atacak olan yalın gradyan inişinin yerine geçecek araçlara ihtiyacımız vardır.

<!--en:e2aca00f-->
"Gradyan sıfırdır" koşulunun yerini alan yaklaşım, her kısıt için onun *çarpanı* olarak adlandırılan ve optimumun söz konusu kısıta ne kadar güçlü dayandığını ölçen bir skaler tanımlar. $(0.6, 0.8)$ noktasında sınır, dışa dönük normal boyunca $4$ şiddetiyle geri iter; böylece $(-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$ olur. Çarpanlar bize birinci mertebe optimallik koşullarını verir: eşitlik kısıtları için Lagrange koşulu ve eşitsizlikler için Karush–Kuhn–Tucker (KKT) koşulları. Öte yandan $(3, 4)$ noktasını $(0.6, 0.8)$ noktasına eşleyen izdüşüm doğrudan bir algoritma önerir: sıradan bir gradyan adımı at, ardından en yakın olurlu noktaya geri izdüşür. Keskin bir sınır, lasso yönteminin her ağırlığa uyguladığı mutlak değer cezası gibi köşeli bir cezayla değiştirildiğinde ise izdüşüm, küçük ağırlıkları tam sıfıra çeken bir *proksimal adıma* genelleşir. Bölüm boyunca dışbükeylik (:numref:`sec_mdl-convexity`), bu koşulları küresel optimallik garantilerine dönüştüren ve algoritmalarımızın yakınsamasını güvence altına alan temel özelliktir.

<!--en:c13c2743-->
Bölümü üç ana fikir taşır: KKT koşulları ve bunların dışbükey problemler için yeterliliği, bir izdüşümü karakterize eden geniş açı eşitsizliği ve yumuşak eşikleme.

<!--en:44420906-->
## Eşitlik Kısıtları ve Lagrange Çarpanları

<!--en:4d911d1c-->
### Teğetlik ve Lagrange Koşulu

<!--en:22daf9e8-->
Eşitlik kısıtları eşitsizliklerden daha yalındır; bu nedenle kırpma örneğindeki dolu diski sınırıyla değiştirerek başlayalım: $\mathbf{y} = (3, 4)$ için $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ fonksiyonunu, $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$ biçiminde yazılan birim çember üzerinde minimize edelim. Daha genel olarak, türevlenebilir bir $f : \mathbb{R}^n \to \mathbb{R}$ amaç fonksiyonunu tek bir eşitlik kısıtı altında minimize etmek istiyoruz:

<!--en:e4132a97-->
Olurlu küme tam boyutlu bir bölge yerine bir yüzey (iki boyutta bir eğri) olduğundan, her olurlu hareket bu yüzey üzerinde kalmalıdır.

<!--en:2cdfffbb-->
:numref:`fig_mdl-opt-lagrange-tangency` bir optimumun geometrik imzasını gösterir. $f$ fonksiyonunun bir seviye kümesinin çemberi *kestiği* olurlu bir noktada durduğumuzu varsayalım. Bu durumda $\nabla f$ çember boyunca sıfırdan farklı bir bileşene sahiptir; dolayısıyla çember üzerinde bu bileşenin tersi yönde kaymak, olurlu kümeden çıkmadan $f$ değerini azaltır. Böyle bir nokta optimal olamaz. Bir optimum yalnızca seviye kümesinin çembere *teğet* olduğu, yani çember boyunca yapılan her hareketin birinci mertebeden $f$ değerini değiştirmediği yerde ortaya çıkabilir. Teğet eğriler paralel normal vektörleri paylaştığından, optimumda $\nabla f$ vektörü $\nabla h$ vektörünün bir skaler katı olmalıdır.

<!--en:c119099e-->
![$h(\mathbf{x})=0$ birim çemberi üzerinde $\mathbf{y}=(3,4)$ ile $f=\tfrac12\|\mathbf{x}-\mathbf{y}\|^2$ fonksiyonunun minimize edilmesi. Bir seviye kümesinin çemberi kestiği yerde $\nabla f$ kısıt boyunca bir bileşene sahiptir ve olurlu bir iniş yönü verir. $\mathbf{x}^\star=(0.6,0.8)$ noktasında seviye kümesi çembere teğettir ve $\nabla f=-4\,\nabla h$ olur. Karşı uçtaki $(-0.6,-0.8)$ noktası da $\nu=-6$ ile teğetlik koşulunu sağlar ve maksimumdur.](../img/mdl-opt-lagrange-tangency.svg)

<!--en:00542f2e-->
**Önerme (Lagrange koşulu).** *$\mathbf{x}^\star$, $\{\mathbf{x} : h(\mathbf{x}) = 0\}$ kümesi üzerinde $f$ fonksiyonunun bir yerel minimumu olsun. $f$ fonksiyonunun $\mathbf{x}^\star$ noktasında türevlenebilir, $h$ fonksiyonunun $\mathbf{x}^\star$ yakınında sürekli türevlenebilir ve $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ olduğunu varsayalım. Bu durumda aşağıdakini sağlayan bir tek $\nu^\star$ skaleri, yani **Lagrange çarpanı** vardır:*

<!--en:a8e53cd0-->
Sözlü olarak ifade edersek, amaç fonksiyonunun gradyanı kısıtın normal vektörünün bir katıyla dengelenir. Bu, kısıtın $g(\mathbf{x}) = c$ ve koşulun $\nabla f = \mu\,\nabla g$ biçiminde yazıldığı :numref:`subsec_mdl-lagrange` içinde ispatlanan Lagrange koşulunun aynısıdır. $h = g - c$ ve $\nu = -\mu$ seçimi iki biçimi uzlaştırır; burada artı işaretini kullanmamızın nedeni birazdan tanıtılacak Lagrange fonksiyonunun işaretiyle örtüşmesidir.

<!--en:8c81616a-->
:numref:`fig_mdl-opt-lagrange-tangency` içindeki $(0.6, 0.8)$ teğet noktasını kontrol ettiğimizde $\nabla f = \mathbf{x} - \mathbf{y} = (-2.4, -3.2)$ ve $\nabla h = \mathbf{x} = (0.6, 0.8)$ elde ederiz. İki vektör gerçekten de paraleldir ve $\nabla f = -4\,\nabla h$ bağıntısı $\nu^\star = 4$ değerini verir.

<!--en:45f64196-->
$\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ varsayımı bir **kısıt nitelendirmesi** için ilk örneğimizdir ve salt teknik bir ayrıntı olmaktan ziyade esastır. $h(\mathbf{x}) = x_1^2 + x_2^2 = 0$ kısıtı altında $f(\mathbf{x}) = x_1$ fonksiyonunu minimize etmeyi ele alalım. Olurlu küme yalnızca tek bir $\mathbf{0}$ noktasından oluşur ve bu nokta kendiliğinden minimumdur. Ne var ki $\nabla f(\mathbf{0}) = (1, 0)$ iken $\nabla h(\mathbf{0}) = \mathbf{0}$ olduğundan hiçbir $\nu^\star$ çarpanı :eqref:`eq_mdl-opt-lagrange-condition` koşulunu sağlayamaz. Olurlu küme hiçbir teğet yönü olmayan tek bir noktaya çöktüğünden, teğetlik argümanının tutunabileceği bir zemin kalmaz.

<!--en:9cb507a0-->
### Lagrange Fonksiyonu

<!--en:075d0b3e-->
$\mathbf{x}$ ve $\nu$ olmak üzere iki bilinmeyenimiz ve paralel gradyanlar ile olurluluk olmak üzere iki gerekliliğimiz olduğuna dikkat edin. Her iki gereklilik de kısıtı kendi çarpanıyla ağırlıklandırarak amaç fonksiyonuna ekleyen ve **Lagrange fonksiyonu** olarak adlandırılan tek bir $(\mathbf{x}, \nu)$ fonksiyonunun durağanlığında birleştirilebilir:

<!--en:d2e34577-->
$\mathcal{L}$ fonksiyonunun tüm kısmi türevlerini sıfıra eşitlemek şunu verir:

<!--en:0e95aa19-->
böylece :eqref:`eq_mdl-opt-lagrange-condition` bağıntısı ve eşitlik kısıtı birlikte geri kazanılır. Bu yolla $\mathbf{x}$ değişkenindeki kısıtlı bir optimizasyon problemi, $(\mathbf{x}, \nu)$ değişkenlerinde kısıtsız bir durağanlık problemine dönüşür.

<!--en:150fe69f-->
Birim çember problemini Lagrange fonksiyonunu kullanarak çözelim. $\mathbf{x}$ değişkenine göre durağanlık $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$ verir; dolayısıyla $\mathbf{x} = \mathbf{y}/(1 + \nu)$ orijinden ve $\mathbf{y}$ noktasından geçen doğru üzerinde yer almalıdır. $\|\mathbf{x}\| = 1$ olurluluk koşulunu dayatmak $|1 + \nu| = \|\mathbf{y}\| = 5$ gerektirir ve bu da iki çözüm üretir:

<!--en:ee3fa255-->
* $\nu = 4$: $\mathbf{x} = (0.6, 0.8)$, $\mathbf{y}$ noktasından $4$ uzaklıkta ve $f = 8$;

<!--en:8446d07f-->
* $\nu = -6$: $\mathbf{x} = (-0.6, -0.8)$, $\mathbf{y}$ noktasından $6$ uzaklıkta ve $f = 18$.

<!--en:d9631d07-->
İkinci çözüm, çember üzerinde $\mathbf{y}$ noktasına *en uzak* noktadır. Bu durum önemli bir uyarıyı öne çıkarır: Lagrange koşulu yeter değil gerek koşuldur, çünkü maksimumlar ve eyer noktaları dahil yüzey boyunca $f$ fonksiyonunun her durağan noktasında sağlanır. Burada çarpanın işareti minimumu maksimumdan ayırır. Bir sonraki alt bölümde eşitsizlik kısıtlarına geçtiğimizde KKT koşulları bu işareti genel bir kurala dönüştürecektir.

<!--en:6b4aea98-->
$j = 1, \ldots, p$ için birden fazla $h_j(\mathbf{x}) = 0$ eşitlik kısıtı bulunduğunda her kısıt kendi çarpanını alır ve Lagrange fonksiyonu $\mathcal{L} = f + \sum_j \nu_j h_j$ biçimini alır. $\nabla h_j(\mathbf{x}^\star)$ kısıt gradyanları doğrusal bağımsız olduğu sürece aynı akıl yürütme, $\nabla f(\mathbf{x}^\star)$ vektörünün kısıt normallerinin *germesinde* yer aldığını gösterir; yani kısıt gradyanlarının bir doğrusal kombinasyonu amaç fonksiyonunun gradyanını dengeler.

<!--en:290942e6-->
### Hiperdüzlem Üzerindeki En Yakın Nokta

<!--en:a7816eb9-->
Doğrusal kısıtlı en yalın kısıtlı problem, bir hiperdüzlem üzerinde orijine en yakın noktayı sorar: $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$ kısıtı altında $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|^2$ fonksiyonunu minimize edin. $\mathcal{L} = \tfrac12\|\mathbf{x}\|^2 + \nu(\mathbf{a}^\top\mathbf{x} - b)$ fonksiyonunun gradyanını sıfıra eşitlemek $\mathbf{x} + \nu\mathbf{a} = \mathbf{0}$ verir; dolayısıyla en yakın nokta $\mathbf{a}$ normal vektörü doğrultusunda yer almalıdır. $\mathbf{x} = -\nu\mathbf{a}$ ifadesini kısıtta yerine koymak $-\nu\|\mathbf{a}\|^2 = b$ sonucunu verir ve bu da $\nu^\star = -b/\|\mathbf{a}\|^2$ değerini sabitler. Böylece çözüm ve optimal değer şöyledir:

<!--en:904be79b-->
Geometrik olarak en yakın nokta, $\mathbf{a}/\|\mathbf{a}\|$ birim normali boyunca $b/\|\mathbf{a}\|$ uzaklığında oturur ve :numref:`sec_mdl-geometry-linear-algebraic-ops` içindeki izdüşüm formülüyle örtüşür.

<!--en:d86f540d-->
$\mathbf{a} = (3, 4)$ ve $b = 5$ için bu kez $\nu^\star = -0.2$ ve $p^\star = \tfrac12$ ile yeniden $(0.6, 0.8)$ noktasına varırız: $3x_1 + 4x_2 = 5$ doğrusu $(0.6, 0.8)$ noktasında birim çembere teğettir. Çarpanın cebirsel bir yardımcıdan fazlası olduğuna dikkat edin. $b$ değerini $5$ düzeyinden $5.1$ düzeyine hafifçe kaydırıp doğruyu orijinden biraz uzaklaştırırsak optimal değer yaklaşık $0.02 = -\nu^\star \cdot 0.1$ kadar artar. :numref:`subsec_mdl-shadow-prices` içinde tam genelliğiyle gösterileceği üzere bir çarpanın her zaman ölçtüğü şey budur: optimal değerin kendi kısıtındaki kaymaya olan duyarlılığı.

<!--en:845d66e9-->
## Eşitsizlik Kısıtları ve KKT Koşulları

<!--en:6d439bac-->
### Etkin ve Etkin Olmayan Kısıtlar

<!--en:a58f414a-->
Makine öğrenmesindeki kısıtların çoğu tek taraflıdır: bir norm en fazla $r$, bir olasılık en az $0$ olmalı ya da bir kaynak bütçesi aşılmamalıdır. Eşitsizlik kısıtlarını standart biçimde şöyle yazarız:

<!--en:a2168a9b-->
böylece her $g_i$ kendi bölgesinin katı iç kısmında negatif, sınırı boyunca ise sıfır olur. Bir $\mathbf{x}^\star$ çözümünde her eşitsizlik iki rejimden birine girer. $g_i(\mathbf{x}^\star) < 0$ ise kısıt **etkin değildir**: çözüm bölgenin katı iç kısmında yer alır, dolayısıyla kısıtın yerel olarak hiçbir etkisi yoktur. $g_i(\mathbf{x}^\star) = 0$ ise kısıt **etkindir**: çözüm tam sınırın üzerinde oturur ve burada eşitsizlik bir eşitlik gibi davranır.

<!--en:a34f5462-->
Gradyan kırpma her iki rejimi de temiz bir biçimde örnekler. $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - r^2) \le 0$ kısıtı altında $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ fonksiyonunu minimize ederek bir $\mathbf{y}$ vektörünü $r$ yarıçaplı Öklid yuvarı üzerine izdüşürdüğümüzü varsayalım. Bir $\lambda$ çarpanı tanımlandığında $f + \lambda g$ fonksiyonunun durağanlığı $(\mathbf{x} - \mathbf{y}) + \lambda\mathbf{x} = \mathbf{0}$ verir; dolayısıyla $\mathbf{x} = \mathbf{y}/(1 + \lambda)$ her zaman $\mathbf{y}$ vektörünün radyal bir yeniden ölçeklemesidir. Hangi rejimin geçerli olacağı $\|\mathbf{y}\|$ değerine bağlıdır:

<!--en:9c6e1853-->
* $\|\mathbf{y}\| \le r$ ise $\mathbf{y}$ zaten olurludur ve $f$ fonksiyonunu doğrudan minimize eder. Kısıt etkin değildir, $\lambda^\star = 0$ ve $\mathbf{x}^\star = \mathbf{y}$ olur; örneğin $r = 1$ iken $\mathbf{y} = (0.3, 0.4)$ olduğu gibi kalır.

<!--en:4e5d4527-->
* $\|\mathbf{y}\| > r$ ise hiçbir iç nokta optimal olamaz; çünkü herhangi bir iç minimumun $f$ fonksiyonunun kısıtsız bir minimumu olması gerekirdi ve tek kısıtsız minimum olurlu olmayan $\mathbf{y}$ noktasıdır. Bu nedenle kısıt etkin olmak zorundadır ve $\|\mathbf{x}^\star\| = r$ koşulu $\lambda^\star = \|\mathbf{y}\|/r - 1 > 0$ değerini zorunlu kılar. $\mathbf{y} = (3, 4)$ ve $r = 1$ için $\lambda^\star = 4$, $\mathbf{x}^\star = (0.6, 0.8)$ ve $p^\star = \tfrac12 \cdot 4^2 = 8$ elde ederiz.

<!--en:85e5d559-->
Her iki durum tek bir formülde birleşir:

<!--en:7b0983c6-->
bu formül kısa vektörlere dokunmazken uzun olanları $r$ normuna yeniden ölçekler. Bir gradyan vektörüne uygulandığında bu işlem *gradyan kırpma* adını alır :cite:`Pascanu.Mikolov.Bengio.2013`. Kodda bu durum ayrımı tek bir `max` işlemine dönüşür ve kırpılmış noktada $\nabla g(\mathbf{x}) = \mathbf{x}$ kısıt gradyanının $\lambda^\star$ katının $f$ gradyanını sıfırladığını doğrudan doğrulayabiliriz.

<!--en:84fda57e-->
$\nabla f$ sıfırdan çok uzak olsa bile durağanlık sağlanır: $(-2.4, -3.2)$ amaç gradyanı ile sınırın $(2.4, 3.2)$ itmesi toplanarak sıfır verir ve $\lambda^\star = 4$ çarpanı bu iki vektörün uzunluk oranını verir.

<!--en:c8995615-->
Çarpanın işaretinin geometrik anlamına dikkat edin. Yuvardan dışarı çıkıldıkça $g(\mathbf{x})$ büyüdüğü için $\nabla g = \mathbf{x}$ gradyanı dışa doğru bakar. $\lambda > 0$ ile $-\nabla f = \lambda\nabla g$ biçiminde yazılan durağanlık, $-\nabla f$ iniş yönünün dışa doğru çektiğini, sınır duvarının ise geri ittiğini söyler. $-\nabla f$ bunun yerine içe doğru baksaydı, $f$ değerini düşürmek için yuvarın iç kısmına adım atabilirdik ve bu durumda nokta optimal olamazdı. Dolayısıyla negatif bir çarpan elenir: $\lambda = -6$ çember üzerindeki uzak $(-0.6, -0.8)$ noktasını seçerdi; bu nokta ise disk üzerinde minimum değil maksimumdur. Eşitlik kısıtının aksine, bir eşitsizlik duvarı yalnızca tek bir yönde iter.

<!--en:1430fa5b-->
### Karush–Kuhn–Tucker Koşulları

<!--en:3d991241-->
Eşitsizlik ve eşitlik kısıtlarını birleştirmek genel optimizasyon problemini verir:

<!--en:cd35ba8a-->
Bu problemin **Lagrange fonksiyonu**, eşitsizlik çarpanlarının negatif olmaması koşuluyla her kısıta bir çarpan atar:

<!--en:06da237d-->
Bir kısıt nitelendirmesinin sağlandığı herhangi bir $\mathbf{x}^\star$ yerel minimumunda (hangileri olduğunu bir sonraki alt bölümde belirteceğiz), dört **Karush–Kuhn–Tucker (KKT) koşulunu** :cite:`Karush.1939,Kuhn.Tucker.1951` sağlayan çarpanlar vardır:

<!--en:abfae1b8-->
İlk üç koşulu örneklerimizde zaten görmüştük: gradyanların dengesi, kısıtların bizzat sağlanması ve eşitsizlik çarpanları üzerindeki tek yönlü işaret kısıtlaması. Dördüncü koşul olan **tamamlayıcı gevşeklik**, her $i$ için $\lambda_i^\star$ ve $g_i(\mathbf{x}^\star)$ büyüklüklerinden en az birinin sıfır olması gerektiğini ifade eder. Sonuç olarak etkin olmayan her kısıt ($g_i(\mathbf{x}^\star) < 0$) kendiliğinden $\lambda_i^\star = 0$ değerini alır ve durağanlık denkleminden düşer. İnce bir bakışımsızlığı aklınızda tutun: pozitif bir çarpan ilgili kısıtın etkin olduğunu garanti eder, ancak etkin bir kısıt hiçbir kuvvet uygulamadan yalnızca $\mathbf{x}^\star$ noktasına değiyorsa yine de $\lambda_i^\star = 0$ değerine sahip olabilir. Yuvar üzerine izdüşüm örneğinde tamamlayıcı gevşeklik, elle yaptığımız durum ayrımının tam karşılığını kodlar ve $(0.6, 0.8)$ noktasında $\lambda^\star g(\mathbf{x}^\star) = 4 \cdot 0 = 0$ eşitliği sağlanır.

<!--en:bbd23a40-->
:numref:`fig_mdl-opt-kkt-active-set`, durağanlık ve dual olurluluğun ortak geometrisini gösterir. Optimumda $-\nabla f$ iniş yönü, etkin kısıtların dışa dönük normallerinin negatif olmayan bir doğrusal kombinasyonu olmalıdır. Eşdeğer biçimde $-\nabla f$, bu dışa dönük normallerin gerdiği koninin (normal koni) içinde yer alırken etkin olmayan kısıtlar hiçbir katkıda bulunmaz.

<!--en:426e7ac3-->
![İki eşitsizlik kısıtıyla tanımlanan olurlu bir bölge üzerinde KKT koşullarının geometrisi. (a) panelinde $\mathbf{x}^\star$ noktasında bir kısıt etkin, diğeri etkin değildir: $-\nabla f$, $\lambda_1 > 0$ ile etkin dışa dönük normalle hizalanırken $\lambda_2 = 0$ olur. (b) panelinde bir köşede her iki kısıt da etkindir; bu nedenle $-\nabla f$, iki dışa dönük normalin gerdiği taralı normal koninin içinde kalmalıdır. Turuncu yaylar, kısıtsız minimize edicisi (+) çevresinde $f$ fonksiyonunun seviye kümelerini gösterir.](../img/mdl-opt-kkt-active-set.svg)

<!--en:98f28c69-->
Lagrange koşulu gibi KKT koşulları da birinci mertebe koşullardır ve tek başlarına yeterli değildir. $x - 1 \le 0$ ve $-1 - x \le 0$ biçiminde yazılan $[-1, 1]$ aralığı üzerinde $f(x) = -x^2$ fonksiyonunu minimize etmeyi düşünelim. $x = 0$ noktasında gradyan sıfırlanır, her iki kısıt da etkin değildir ve her iki çarpanı sıfıra eşitlemek dört KKT koşulunun tamamını sağlar; oysa $x = 0$ noktası *maksimumdur*. Gerçek minimumlar olan $x = \pm 1$ noktaları da kendi etkin sınır kısıtlarında $2$ çarpanıyla birer KKT noktasıdır.

<!--en:3ee3f851-->
### Kısıt Nitelendirmeleri ve Yeterlilik

<!--en:7a5416b2-->
Bu durum birbirini tamamlayan iki soru bırakır. Birincisi, bir yerel minimumun KKT koşullarını sağlaması ne zaman *garanti* altındadır? İkincisi, bir KKT noktasının minimum olması ne zaman *garanti* altındadır?

<!--en:166c0f5e-->
İlk sorunun yanıtı eşitlik durumuna paraleldir: bir kısıt nitelendirmesi sağlandığı sürece her minimum KKT koşullarını sağlamak zorundadır. En yaygın genel koşul *doğrusal bağımsızlık kısıt nitelendirmesidir* (LICQ). $f$, $g_i$ ve $h_j$ fonksiyonları sürekli türevlenebilir olmak üzere $\mathbf{x}^\star$ noktasının :eqref:`eq_mdl-opt-standard-problem` ile verilen problemin bir yerel minimumu olduğunu varsayalım. Tüm etkin eşitsizlik kısıtlarının gradyanları ile tüm eşitlik kısıtlarının gradyanlarından oluşan $\{\nabla g_i(\mathbf{x}^\star) : g_i(\mathbf{x}^\star) = 0\} \cup \{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\}$ kümesi doğrusal bağımsızsa, :eqref:`eq_mdl-opt-kkt` koşullarını sağlayan çarpanların varlığı garantidir (:citet:`Nocedal.Wright.2006`, Bölüm 12). LICQ doğrudan $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ koşulunu genelleştirir ve Alıştırma :exref:`ex_mdl-constrained-degenerate-constraints` bu koşul bozulduğunda nelerin ters gidebileceğini örnekler.

<!--en:98df1be5-->
Dışbükey problemler için, bilinmeyen çözümdeki gradyanları incelemek yerine yalnızca tek bir olurlu nokta bulmayı gerektiren çok daha yalın bir sınama vardır. $f$ ve her $g_i$ dışbükey, her $h_j$ afin olduğunda :eqref:`eq_mdl-opt-standard-problem` ile verilen probleme *dışbükey* diyelim. Dışbükey bir problem, aşağıdaki koşulları sağlayan bir $\bar{\mathbf{x}}$ noktası varsa **Slater koşulunu** :cite:`Slater.1950` sağlar:

<!--en:4aad0c89-->
Yalın bir ifadeyle $\bar{\mathbf{x}}$ olurlu olmalı ve eğrisel olan her eşitsizlik kısıtının katı iç kısmında yer almalıdır; tüm kısıtlar afin ise salt olurluluk Slater koşulunu zaten sağlar. ($f$ veya bazı $g_i$ fonksiyonları $\mathbb{R}^n$ uzayının yalnızca bir alt kümesinde tanımlıysa, ki burada bu durumla karşılaşmayacağız, $\bar{\mathbf{x}}$ aynı zamanda bu tanım kümesinin göreli iç kısmında yer almalıdır.) Öklid yuvarı için $g(\mathbf{0}) = -r^2/2 < 0$ olduğundan $\bar{\mathbf{x}} = \mathbf{0}$ seçimi hemen işe yarar. Türevlenebilir $f$ ve $g_i$ fonksiyonlarına sahip dışbükey bir problemde Slater koşulu sağlandığında her minimum bir KKT noktasıdır :cite:`Boyd.Vandenberghe.2004`. Bunun ardındaki daha derin neden, :numref:`subsec_mdl-strong-duality` kapsamında tam da aynı koşuldan türetilen güçlü dualitedir.

<!--en:aa6929d5-->
Dışbükeylik ikinci soruyu da çözüme kavuşturarak bu bölümün en kullanışlı tek sonucunu verir.

<!--en:e34b34f1-->
**Önerme (dışbükeylik altında KKT yeterliliği).** *:eqref:`eq_mdl-opt-standard-problem` ile verilen problemde $f$ ve her $g_i$ dışbükey ve türevlenebilir, her $h_j$ ise afin olsun. $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ üçlüsü :eqref:`eq_mdl-opt-kkt` KKT koşullarını sağlıyorsa, $\mathbf{x}^\star$ bir küresel minimumdur.*

<!--en:5342166d-->
**İspat.** $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ tanımlayalım. $\lambda_i^\star \ge 0$ olduğundan $\varphi$, dışbükey fonksiyonların negatif olmayan bir kombinasyonu artı afin terimlerden oluşur; dolayısıyla $\varphi$ dışbükeydir. Durağanlık $\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$ der; bu da $\mathbf{x}^\star$ noktasının tüm $\mathbb{R}^n$ üzerinde $\varphi$ fonksiyonunun bir *küresel* minimize edicisi olduğu anlamına gelir. Şimdi herhangi bir olurlu $\mathbf{x}$ noktası seçelim. $\lambda_i^\star \ge 0$, $g_i(\mathbf{x}) \le 0$ ve $h_j(\mathbf{x}) = 0$ olduğundan şunu elde ederiz:

<!--en:9c7ce807-->
burada son eşitlik tamamlayıcı gevşeklikten ($\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$) ve primal olurluluktan ($h_j(\mathbf{x}^\star) = 0$) gelir. $\blacksquare$

<!--en:5fe45b2c-->
Bu kısa ispatın içine gizlenmiş daha geniş bir ilkeye dikkat edin. $\boldsymbol{\lambda} \ge 0$ koşulunu sağlayan *herhangi* sabit çarpanlar için ilk eşitsizlik her olurlu $\mathbf{x}$ noktasında geçerlidir; dolayısıyla Lagrange fonksiyonunu $\mathbf{x}$ üzerinden minimize etmek her zaman kısıtlı optimum için bir alt sınır verir ve KKT çarpanlarında bu alt sınır tamdır. :numref:`sec_mdl-lagrangian-duality`, tüm dualite kuramını bu gözlem üzerine inşa eder. Öyleyse dışbükey problemler için KKT koşulları her zaman yeterlidir; Slater koşulu altında ise aynı zamanda gereklidir ve küresel minimumları eksiksiz biçimde karakterize eder.

<!--en:1763ee2b-->
## İzdüşümler ve İzdüşümlü Gradyan İnişi

<!--en:bf130831-->
KKT koşulları bir optimumu nasıl *tanıyacağımızı* söyler ve yalın kısıtlar için elle çözmemize olanak tanır. Çözümleri daha genel biçimde *hesaplamak* için gradyan inişini en yakın olurlu nokta işlemiyle eşleştiririz: standart bir gradyan adımı atar ve adım olurlu kümenin dışına çıktığında onu hemen içeri geri izdüşürürüz.

<!--en:84098937-->
### Dışbükey Küme Üzerine İzdüşüm

<!--en:8c34800f-->
Boş olmayan kapalı dışbükey bir $C \subseteq \mathbb{R}^n$ kümesi için bir $\mathbf{y}$ noktasının $C$ üzerine **izdüşümü**, $C$ içinde $\mathbf{y}$ noktasına en yakın olan tek noktadır:

<!--en:a4eeda9a-->
Neden her zaman bir tek minimize edici vardır? Çünkü optimumu dışarıda bırakmaksızın $C$ kümesini $\mathbf{y}$ merkezli geniş bir kapalı yuvarla kesiştirebiliriz; bu kesişim kapalı ve sınırlıdır (dolayısıyla tıkızdır), bu yüzden sürekli amaç fonksiyonu minimumuna orada ulaşır. Karesel uzaklığın katı dışbükeyliği ise eşitlikleri eleyerek $\Pi_C$ dönüşümünü iyi tanımlı kılar.

<!--en:78c5d641-->
İki izdüşümü kapalı biçimde zaten hesaplamıştık: bir hiperdüzlem üzerine (en yakın nokta problemi) ve bir yuvar üzerine (kırpma formülü). Bir $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \ge b\}$ yarı uzayı üzerine izdüşüm doğrudan hiperdüzlem formülünden çıkar. $\mathbf{y}$ eşitsizliği zaten sağlıyorsa ona dokunmayız; ihlal ediyorsa $\mathbf{a}$ doğrultusunda doğrudan sınır hiperdüzlemi üzerine ilerleriz:

<!--en:a472c276-->
Kapalı dışbükey kümeler üzerine izdüşümler son derece duru bir geometrik karakterizasyona uyar. $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$, $C$ üzerinde $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ fonksiyonunun minimize edicisi olsun. Diğer herhangi bir $\mathbf{x} \in C$ noktası için dışbükeylik, $\hat{\mathbf{x}}$ ile $\mathbf{x}$ arasındaki doğru parçasının tamamının $C$ içinde kalmasını garanti eder. Bu nedenle $\hat{\mathbf{x}}$ noktasından $\mathbf{x}$ noktasına doğru ilerlemek amaç fonksiyonunu birinci mertebeden azaltamaz; dolayısıyla yönlü türev negatif değildir: $(\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$. İşareti ters çevirmek **geniş açı eşitsizliğini** (veya varyasyonel eşitsizliği) verir:

<!--en:d655ce84-->
Geometrik olarak $\mathbf{y} - \Pi_C(\mathbf{y})$ *artık* vektörü, $\Pi_C(\mathbf{y})$ noktasından her $\mathbf{x} \in C$ noktasına uzanan vektörle en az $90^\circ$ büyüklüğünde bir açı yapar (:numref:`fig_mdl-opt-projection-inequality`, (a) paneli). Başka bir deyişle, $\Pi_C(\mathbf{y})$ noktasından geçen ve normali $\mathbf{y} - \Pi_C(\mathbf{y})$ olan hiperdüzlem $C$ kümesinin bir *destek hiperdüzlemidir* ve tüm $C$ kümesini kendi arka tarafında tutar.

<!--en:d2333d33-->
![(a) $\mathbf{y}-\Pi_C(\mathbf{y})$ artığı $C$ içine uzanan her yönle en az $90^\circ$ açı yapar; bu nedenle $C$ tümüyle $\Pi_C(\mathbf{y})$ noktasından geçen destek doğrusunun uzak tarafında kalır. (b) Kapalı dışbükey bir küme üzerine izdüşüm uzaklıkları asla artırmaz: $\|\mathbf{u}-\mathbf{v}\|\le\|\mathbf{x}-\mathbf{x}'\|$.](../img/mdl-opt-projection-inequality.svg)

<!--en:b44cc86a-->
Bu eşitsizliği süregelen örneğimiz üzerinde sınayalım. Birim disk üzerine izdüşürülen $\mathbf{y} = (3, 4)$ noktası için artık vektörü $(2.4, 3.2) = 4\,(0.6, 0.8)$ olur; yani bir kez daha çarpan ile dışa dönük normalin çarpımıdır. $\|\mathbf{x}\| \le 1$ koşulunu sağlayan herhangi bir $\mathbf{x}$ için,

<!--en:9d0550fe-->
burada ilk eşitsizlik $\mathbf{u}^\top\mathbf{v} \le \|\mathbf{u}\|\,\|\mathbf{v}\|$ Cauchy–Schwarz eşitsizliğini kullanır. Buradaki destek doğrusu, en yakın nokta örneğimizdeki hiperdüzlemin ta kendisi olan $3x_1 + 4x_2 = 5$ doğrusudur.

<!--en:e201122f-->
En az bunun kadar önemli bir nokta da geniş açı eşitsizliğinin aynı zamanda *yeterli* olmasıdır. Bir $\hat{\mathbf{x}} \in C$ noktasının :eqref:`eq_mdl-opt-proj-variational` koşulunu sağladığını varsayalım ve $\hat{\mathbf{x}}$ noktasındaki gradyanı $\hat{\mathbf{x}} - \mathbf{y}$ olan $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ fonksiyonunu yazalım. Türevlenebilir dışbükey bir fonksiyon her zaman teğet düzlemlerinin üzerinde yer aldığından (:numref:`sec_mdl-convexity`), $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}})$ eşitsizliği sağlanır. Son terim varsayım gereği her $\mathbf{x} \in C$ için negatif değildir; dolayısıyla tüm $C$ üzerinde $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}})$ olur ve bu da $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$ olduğunu ispatlar. Böylece :eqref:`eq_mdl-opt-proj-variational` bağıntısı izdüşümü *eksiksiz biçimde karakterize eder*. İzdüşümlü algoritmalar için ihtiyaç duyduğumuz her özellik, izdüşümlerin uzaklıkları asla esnetmediği gerçeğinden başlayarak doğrudan bu bağıntıdan akar.

<!--en:642a6c04-->
**Önerme (izdüşümler genişletmezdir).** *Boş olmayan kapalı dışbükey bir $C$ kümesi ve tüm $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$ için,*

<!--en:2d947fd4-->
**İspat.** $\mathbf{u} = \Pi_C(\mathbf{x})$ ve $\mathbf{v} = \Pi_C(\mathbf{y})$ koyalım. :eqref:`eq_mdl-opt-proj-variational` eşitsizliğini iki kez, önce $\mathbf{v} \in C$ ile $\mathbf{x}$ noktasında, ardından $\mathbf{u} \in C$ ile $\mathbf{y}$ noktasında uygulamak şunları verir:

<!--en:f0a903c8-->
Bu iki eşitsizliği toplamak $(\mathbf{x} - \mathbf{y} - (\mathbf{u} - \mathbf{v}))^\top(\mathbf{v} - \mathbf{u}) \le 0$ verir; bu ifade yeniden düzenlendiğinde

<!--en:13a2457c-->
Cauchy–Schwarz eşitsizliği gereği elde edilir. $\|\mathbf{u} - \mathbf{v}\|$ değerine bölmek ispatı tamamlar ($\|\mathbf{u} - \mathbf{v}\| = 0$ olduğunda ise iddia aşikârdır). $\blacksquare$

<!--en:002a81d0-->
:numref:`fig_mdl-opt-projection-inequality` içindeki (b) paneli bunu görsel olarak betimler: diskin dışındaki iki nokta birbirinden her zaman en az izdüşümleri kadar uzaktır. Burada $C$ kümesinin dışbükeyliği esastır. Dışbükey olmayan iki noktalı $C = \{-1, 1\}$ kümesini ele alın: $y = 0.01$ noktası $1$ değerine, $y = -0.01$ ise $-1$ değerine izdüşer; böylece $0.02$ büyüklüğündeki bir girdi farkı $2$ büyüklüğünde bir çıktı farkına dönüşür ve $y = 0$ noktasında izdüşüm tek bile değildir. Dışbükey olmayan bir küme üzerine izdüşüm hem süreksiz hem de çok değerli olabilir.

<!--en:a93e0f23-->
### İzdüşümlü Gradyan İnişi

<!--en:6b02b539-->
**İzdüşümlü gradyan inişi** (PGD), her gradyan adımından sonra izdüşüm alarak izdüşüm işlemini yinelemeli bir çözücüye dönüştürür:

<!--en:5fab0a77-->
Her iterasyon noktası kuruluşu gereği olurlu kalır. Daha da iyisi, PGD'nin sabit noktaları tam olarak kısıtlı durağan noktalardır. Türevlenebilir herhangi bir $f$, kapalı dışbükey $C$ ve $\eta > 0$ adım büyüklüğü için $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta \nabla f(\mathbf{x}^\star))$ sabit nokta denkleminin sağlanması için gerek ve yeter koşul, $\mathbf{x}^\star \in C$ noktasının $\mathbf{y} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$ seçimiyle :eqref:`eq_mdl-opt-proj-variational` geniş açı eşitsizliğini sağlamasıdır. $\mathbf{x}^\star$ terimlerini sadeleştirip $\eta > 0$ değerine bölmek bu eşitsizliği şuna dönüştürür:

<!--en:e01cc0fe-->
Yalın bir ifadeyle hiçbir olurlu yön bir iniş yönü değildir. Bu, genel kısıtlı birinci mertebe koşuldur ve $C = \mathbb{R}^n$ olduğunda $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ koşuluna indirgenir. $f$ dışbükey olduğunda teğet düzlem eşitsizliği bu koşulu küresel minimum için doğrudan yeterli kılar; $f$ dışbükey olmadığında ise durağanlığı belgeler. Ayrıca Slater koşulunu sağlayan türevlenebilir dışbükey $g_i$ fonksiyonları için $C = \{\mathbf{x} : g_i(\mathbf{x}) \le 0\}$ olduğunda KKT koşullarına eşdeğerdir.

<!--en:8764d31a-->
Fazladan izdüşüm adımı gradyan inişini yavaşlatır mı? Şaşırtıcı biçimde hayır; üstelik genişletmezlik üç satırlık bir ispat sunar.

<!--en:7a541b5f-->
**Önerme (PGD en az GD kadar hızlı büzülür).** *$C$ boş olmayan, kapalı ve dışbükey bir küme; $f$, bazı $0 < \mu \le L$ değerleri için $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ koşulunu sağlayan iki kez sürekli türevlenebilir bir fonksiyon; $\mathbf{x}^\star$, $C$ üzerinde $f$ fonksiyonunun minimize edicisi ve $\eta > 0$ olsun. Bu durumda :eqref:`eq_mdl-opt-pgd` iterasyonları şunu sağlar:*

<!--en:203438c2-->
**İspat.** (i) $\mathbf{x}^\star$, PGD'nin bir sabit noktası olduğundan $\mathbf{b} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$ ile $\mathbf{x}^\star = \Pi_C(\mathbf{b})$ yazabiliriz. (ii) Bu $\mathbf{b}$ seçimi kilit adımdır: genişletmezliği $\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)$ ve $\mathbf{b}$ noktalarına uygulamak izdüşümü tamamen ortadan kaldırır:

<!--en:ad13a624-->
(iii) $\mathbf{x}^\star$ ile $\mathbf{x}_k$ noktalarını birleştiren doğru parçası boyunca kalkülüsün temel teoremi gereği, $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$ olmak üzere $\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \bar{\mathbf{H}}(\mathbf{x}_k - \mathbf{x}^\star)$ elde ederiz. Bu ortalaması alınmış Hesse matrisi simetriktir ve tüm özdeğerleri $[\mu, L]$ aralığındadır; dolayısıyla $\mathbf{I} - \eta\bar{\mathbf{H}}$ matrisinin her özdeğeri $h \in [\mu, L]$ için $1 - \eta h$ biçimindedir ve büyüklüğü en fazla $\rho$ kadardır. Bu nedenle sağ taraf en fazla $\rho\,\|\mathbf{x}_k - \mathbf{x}^\star\|$ olur. $\blacksquare$

<!--en:79b0690d-->
(ii) adımı izdüşümü ortadan kaldırdıktan sonra geriye yalnızca kısıtsız gradyan inişinin büzülmesi kalır. İkinci dereceden bir $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ fonksiyonu için $\bar{\mathbf{H}} = \mathbf{A}$ olur ve (iii) adımı, :numref:`sec_mdl-gradient-based-optimization` içindeki mod başına tam $|1 - \eta\lambda_i(\mathbf{A})|$ çarpanını geri kazanır; bu çarpan $0 < \eta < 2/L$ olduğu sürece kesin olarak $1$'den küçüktür. Güçlü dışbükey olmayan dışbükey ve $L$-düzgün bir $f$ için de $\eta = 1/L$ adımlı PGD benzer biçimde gradyan inişinin $O(1/k)$ amaç değeri hızını korur :cite:`Nesterov.2018`.

<!--en:732dfb84-->
$\rho$ büzülme çarpanının uygulamada ne kadar sıkı olduğunu sınayalım. Koşul sayısı $\kappa = 10^3$ olan kötü koşullu $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ ikinci dereceden fonksiyonunu, $x_1 + x_2 \ge 1$ yarı uzayı ($g(\mathbf{x}) = 1 - x_1 - x_2 \le 0$ biçiminde yazılır) üzerinde minimize etmeyi ele alalım. KKT koşullarını elle çözebiliriz: kısıtsız minimize edici olan $\mathbf{0}$ olurlu değildir, bu yüzden kısıt etkin olmalıdır. $(x_1, 1000\,x_2) - \lambda(1, 1) = \mathbf{0}$ durağanlığı $x_1 = \lambda$ ve $x_2 = \lambda/1000$ verir; bunları $x_1 + x_2 = 1$ eşitliğinde yerine koymak $\lambda^\star = 1000/1001 \approx 0.999$, $\mathbf{x}^\star = (1000/1001,\; 1/1001) \approx (0.999, 0.001)$ ve $p^\star = 500/1001 \approx 0.4995$ sonuçlarını verir.

<!--en:91a77350-->
Şimdi $2/L = 0.002$ kararlılık sınırının güvenli biçimde altında kalan $\eta = 0.0015$ adım büyüklüğüyle PGD çalıştıralım. Önerme adım başına $\rho = \max(1 - \eta,\ |1 - 1000\,\eta|) = 0.9985$ çarpanını garanti eder. $\mathbf{x}^\star$ noktasından $4.47$ uzaklıktaki $(3, 4)$ noktasından başlandığında bu sınır, $10^{-6}$ uzaklığına ulaşmak için $\log(4.47 \times 10^6)/\log(1/\rho) \approx 10{,}200$ adıma kadar bir üst sınır öngörür. Aşağıdaki kod PGD'yi çalıştırır ve en kötü tek adım oranını, gerçek adım sayısını, her adımın sınıra çarpmaya başladığı anı, sınır boyunca büzülme oranını ve son gradyanı inceler.

<!--en:c50285cf-->
En büyük tek adım oranı olan $0.9977$, $\rho = 0.9985$ değerine oldukça yaklaşır; dolayısıyla adım başına en kötü durum sınırı neredeyse sıkıdır. Toplam adım sayısı ise hoş bir sürprizdir: $10{,}200$ yerine yalnızca $738$ adım. Yazdırılan tanılama değerleri nedenini açıklar: yörünge iki belirgin aşamada ilerler. İlk aşama boyunca kısıt ilk adımdan sonra etkin değildir: dik olan $x_2$ koordinatı birkaç düzine iterasyon içinde çökerken, yatay olan $x_1$ koordinatı tıpkı kısıtsız gradyan inişinde olduğu gibi her adımda $1 - \eta$ çarpanıyla içeri doğru ağır ağır süzülür. $x_1 = 3$ konumundan sınır doğrusuna ulaşmak kabaca $\log 3 / \eta \approx 730$ adım sürer. $733$. adımdan itibaren her güncelleme sınıra çarpar ve $x_1 + x_2 = 1$ doğrusu üzerine izdüşürülür. Bu doğru boyunca ikinci dereceden fonksiyon $(1 + 1000)/2 = 500.5$ eğriliğine sahiptir; bu nedenle $\mathbf{x}^\star$ noktasına olan uzaklık her adımda doğru üzerindeki tek boyutlu gradyan inişinin tam hızı olan $1 - 500.5\,\eta = 0.249$ çarpanıyla küçülür ve yalnızca birkaç ek adım çalışmayı tamamlar. $\rho$ düzlemin herhangi bir yerindeki en kötü eğriliğe karşı koruma sağlamak zorundayken, kısıt bir kez etkin hale geldiğinde yalnızca *sınır boyunca* eğrilik önem taşır. Son olarak sonlanmadaki gradyana dikkat edin: $(0.999, 0.999) = \lambda^\star(1, 1) = -\lambda^\star\nabla g$. Sıfırlanmak şöyle dursun, elle türettiğimiz $\lambda^\star = 1000/1001$ çarpanını bize doğrudan geri verir.

<!--en:1be411be-->
PGD, $\Pi_C$ izdüşümünün ucuz hesaplanabildiği her durumda temel bir işgücüdür. Negatif olmama kısıtları negatif elemanları sıfırlayarak negatif olmayan ortant üzerine izdüşüm yaparken, bir ağırlık matrisinin satırları üzerindeki maksimum norm kısıtları her güncellemeden sonra her satırı bir yuvar üzerine yeniden ölçekler. Belki de en ünlü derin öğrenme uygulaması, $\|\boldsymbol{\delta}\|_\infty \le \epsilon$ koşulunu sağlayan bir $\boldsymbol{\delta}$ girdi bozulması üzerinde izdüşümlü gradyan yükselişi yoluyla çekişmeli örnekler üretmektir; burada izdüşüm yalnızca her elemanı $[-\epsilon, \epsilon]$ aralığına kırpar :cite:`Madry.Makelov.Schmidt.ea.2018`. Gradyan kırpmanın da yuvar üzerine izdüşüm kullandığını, ancak parametreleri değil *gradyan vektörünü* izdüşürdüğünü unutmayın; bu nedenle ağırlıklar üzerindeki herhangi bir kısıt için PGD değildir (Alıştırma :exref:`ex_mdl-constrained-projected-fixed-points` bu farkı öne çıkarır). Kırpmanın asıl başardığı şey, eğriliğin gradyanla birlikte büyüdüğü bölgelerde güvenli kalan bir adım sağlamaktır (:numref:`subsec_mdl-relaxed-smoothness`).

<!--en:09ad72b6-->
### Simpleks Üzerine İzdüşüm

<!--en:80593b7c-->
Dikkat ağırlıkları ve sınıf olasılıkları $\Delta = \{\mathbf{x} : \mathbf{x} \ge 0,\; \sum_i x_i = 1\}$ **olasılık simpleksi** üzerinde yaşar. Gerçel puanlardan oluşan bir $\mathbf{y}$ vektörü verildiğinde $\Delta$ üzerindeki en yakın noktayı nasıl buluruz? Şu problem,

<!--en:e2a099d1-->
küçük bir **ikinci dereceden programdır** (QP), yani afin kısıtlar altında dışbükey ikinci dereceden bir amaç fonksiyonudur ve KKT koşulları onu tek bir skaler bulmaya indirger. Toplam kısıtı için bir $\tau$ çarpanı ve $-x_i \le 0$ negatif olmama kısıtları için $\lambda_i \ge 0$ çarpanları tanımlayalım. Durağanlık $x_i - y_i + \tau - \lambda_i = 0$ verir ve tamamlayıcı gevşeklik koordinatları iki gruba ayırır. $x_i > 0$ olan her yerde $\lambda_i = 0$ ve dolayısıyla $x_i = y_i - \tau$ olmalıdır. $x_i = 0$ olan her yerde ise durağanlık $\lambda_i = \tau - y_i$ verir ve $\lambda_i \ge 0$ dual olurluluğu $y_i \le \tau$ koşulunu zorlar. İki durumu bir araya getirmek şunu verir:

<!--en:a7567159-->
Başka bir deyişle, simpleks üzerine izdüşürmek her puanı aynı $\tau$ eşiği kadar aşağı kaydırır ve negatif sonuçları sıfıra kırpar. Dikkat çekici biçimde bu eşik formülü *herhangi* bir $\tau$ için durağanlığı, tamamlayıcı gevşekliği, dual olurluluğu ve negatif olmamayı kendiliğinden sağlar; $\tau$ değerini tek başına $\sum_i x_i = 1$ birim toplam bütçesi sabitler. Sol taraftaki $\varphi(\tau) = \sum_i \max(y_i - \tau, 0)$ fonksiyonu sürekli, parçalı doğrusal ve pozitif olduğu her yerde kesin azalan olduğundan, $\varphi(\tau) = 1$ denklemini çözen bir tek $\tau$ vardır.

<!--en:511c9c0a-->
Hızlı bir el hesabı $\tau$ değerinin nasıl bulunacağını gösterir. Önceden sıralanmış $\mathbf{y} = (0.9, 0.5, -0.2)$ vektörünü alın ve en büyük $k$ puanın sıfırın üzerinde kaldığını tahmin edin. Bu durumda $\sum_{j \le k}(y_j - \tau) = 1$ bütçesi $\tau_k = (\sum_{j \le k} y_j - 1)/k$ aday eşiğini öngörür; bu tahmin yalnızca $k$. puan kesin olarak $\tau_k$ değerinin üzerinde kaldığında kendi içinde tutarlıdır:

<!--en:4174c0d5-->
* $k = 1$: $\tau_1 = -0.1$ ve $y_1 = 0.9 > \tau_1$;

<!--en:458a2c11-->
* $k = 2$: $\tau_2 = 0.2$ ve $y_2 = 0.5 > \tau_2$;

<!--en:ab7ce4bb-->
* $k = 3$: $\tau_3 \approx 0.067$, ancak $y_3 = -0.2 < \tau_3$.

<!--en:caabe2a3-->
Geçerli en büyük seçim $k = 2$ olup $\tau = 0.2$ ve $\mathbf{x}^\star = (0.7, 0.3, 0)$ verir (:numref:`fig_mdl-opt-simplex-threshold`). Karşılaştırma amacıyla, aynı puanlara uygulanan softmax her elemanı kesin pozitif tutarak $(0.50, 0.33, 0.17)$ sonucunu üretir.

<!--en:88237bd5-->
![(a) panelinde $\mathbf{y}=(0.9,0.5,-0.2)$ vektörünün olasılık simpleksi üzerine izdüşümü: her puan $\tau=0.2$ eşiği kadar aşağı kaydırılır ve sıfırda kırpılır; $\tau$ değeri $\sum_i x_i=1$ ile tek olarak belirlenir. (b) panelinde aynı puanlar üzerindeki softmax her koordinatı kesin pozitif tutar.](../img/mdl-opt-simplex-threshold.svg)

<!--en:4054936f-->
İki yalın gözlem bu el hesabını genel bir algoritmaya dönüştürür. Birincisi, $\{i : x_i^\star > 0\}$ *desteği* her zaman en büyük puanlardan oluşur: $y_i > y_j$ ve $x_j^\star > 0$ ise $x_i^\star \ge y_i - \tau > y_j - \tau = x_j^\star > 0$ olur. (*Etkin* işaret kısıtları ise geriye kalan sıfır koordinatlarıdır.) İkincisi, puanlar $u_1 \ge \cdots \ge u_n$ biçiminde sıralandıktan sonra $u_k > \tau_k$ sınaması gerçek destek büyüklüğüne kadar her $k$ için sağlanır ve onun ötesinde bozulur. Gerçekten de $u_k > \tau_k$ eşitsizliğini yeniden düzenlemek $\sum_{j < k}(u_j - u_k) < 1$ verir; bu da yalnızca $\varphi(u_k) < 1 = \varphi(\tau)$ demektir ve $\varphi$ kesin azalan olduğundan bu koşul $u_k > \tau$ eşitsizliğine eşdeğerdir. Dolayısıyla $\mathbf{y}$ vektörünü sıralar, $u_k > \tau_k$ koşulunu sağlayan en büyük $k$ indisini seçer ve $\tau = \tau_k$ koyarız; bu işlem $O(n \log n)$ zaman alır :cite:`Held.Wolfe.Crowder.1974,Duchi.Shalev-Shwartz.Singer.ea.2008`.

<!--en:460011a7-->
Dikkat puanlarına uygulandığında bu simpleks izdüşümü, düşük puanlı konumlara tam sıfır ağırlık atadığı için *sparsemax* olarak bilinir :cite:`Martins.Astudillo.2016`. Softmax ve sparsemax yalnızca tek bir düzenlileştirme terimiyle ayrılır: karesel uzaklığı açmak, sparsemax dönüşümünün $\Delta$ üzerinde $\mathbf{y}^\top\mathbf{x} - \tfrac12\|\mathbf{x}\|^2$ ifadesini maksimize ettiğini, softmax dönüşümünün ise ikinci dereceden cezayı Shannon entropisiyle değiştirerek $\mathbf{y}^\top\mathbf{x} + H(\mathbf{x})$ ifadesini maksimize ettiğini gösterir (:numref:`sec_mdl-lagrangian-duality`).

<!--en:8734eafe-->
Bir izdüşümü gerçekleştirdiğimiz her seferde çıktısını doğrulamak iyi bir alışkanlıktır. KKT artıkları doğal ilk sınamadır, ancak hangilerinin gerçekten ayırt edici olduğuna dikkat etmemiz gerekir. Aşağıdaki hücre altı rastgele puanı hem hesaplanan $\tau$ değerinde hem de bozulmuş $\tau + 0.3$ değerinde sınar ve ardından :eqref:`eq_mdl-opt-proj-variational` geniş açı eşitsizliğinden gelen optimallik sertifikasını kontrol eder. :eqref:`eq_mdl-opt-proj-variational` bağıntısının sol tarafı $\mathbf{x}$ değişkeninde afin olduğundan $\Delta$ üzerindeki maksimumuna bir köşede ulaşır; dolayısıyla $n$ standart taban vektörü olan $\mathbf{e}_i$ noktalarını sınamak tüm simpleksi belgelemek için yeterlidir.

<!--en:b2effafc-->
Tipik olarak altı koordinattan üç ila beşi tam sıfıra eşitlenir; bunlar her biri pozitif $\tau - y_i$ çarpanını taşıyan etkin negatif olmama kısıtlarıdır. Tanılama tuzağına dikkat edin: durağanlık, tamamlayıcı gevşeklik ve dual olurluluk *hem* doğru $\tau$ *hem de* yanlış değer için yuvarlama hatasına kadar geçer. Hatayı yalnızca toplam kısıtı yakalar; bu yüzden söz konusu üç artığı tek başına kontrol etmek çözümü doğrulayamaz. Köşe sertifikası ise doğrular: yuvarlama hatasına kadar $\max_i (\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$ olduğunu görmek, simpleks üzerindeki hiçbir noktanın $\mathbf{y}$ noktasına daha yakın olmadığını ispatlar.

<!--en:1529c3d8-->
## Proksimal Operatörler ve Koordinat İnişi

<!--en:3f65a794-->
### Yumuşak Eşikleme ve Proksimal Operatör

<!--en:c18103f7-->
Ağırlıkları denetim altında tutmanın tek yolu katı bir sınır değildir. **Lasso** :cite:`Tibshirani.1996`, katı bir duvarı en küçük kareler kaybına eklenen köşeli bir $\ell_1$ cezasıyla değiştirir:

<!--en:3f97adc0-->
ve bu amacın minimize edicisi tipik olarak pek çok koordinatı tam sıfıra eşitler. Ceza ağırlığını özellikle $\lambda$ olarak yazıyoruz, çünkü bu büyüklük bir $\|\mathbf{w}\|_1 \le c$ norm kısıtının Lagrange çarpanı gibi davranır: $F$ fonksiyonunun her minimize edicisi kullandığı $c$ büyüklüğündeki $\ell_1$ bütçesi altında en küçük kareler kaybını da minimize eder ve tersine her $c > 0$ bütçesi bir $\lambda$ cezasına karşılık gelir. :numref:`subsec_mdl-weight-decay-duality` her iki yönü de hem lasso hem de $\ell_2$ ağırlık sönümü için ispatlar.

<!--en:97537f1d-->
Sayısal olarak ne olup bittiğini görmek için $\mathbb{R}^8$ uzayında beş sıfır koordinatına sahip seyrek bir $\mathbf{w}$ vektörü yerleştirelim, $n = 100$ gürültülü doğrusal gözlem üretelim ve $\lambda = 3$ seçelim. Adım büyüklüğünü $\eta = 1/L$ olarak seçiyoruz; burada $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A})$, $\mathbf{A}^\top\mathbf{A}$ matrisinin en büyük özdeğeri ve en küçük kareler teriminin düzgünlük sabitidir.

<!--en:06eb0212-->
Burada $L$ tipik olarak $130$ ile $190$ arasına düşerken, $\mathbf{A}$ matrisinin $\|\mathbf{a}_j\|^2$ karesel sütun normları $100$ civarında yer alır.

<!--en:d8237e1b-->
Denenebilecek en yalınkat algoritma alt gradyan inişidir. :numref:`sec_mdl-convexity` içinden $|w|$ fonksiyonunun alt gradyanlarının $w \neq 0$ için $\mathrm{sign}(w)$, $w = 0$ köşesinde ise tüm $[-1, 1]$ aralığı olduğunu hatırlayın. Her adımda $\mathrm{sign}(\mathbf{w})$ seçmek $\mathbf{w} \leftarrow \mathbf{w} - \eta\left(\mathbf{A}^\top(\mathbf{A}\mathbf{w} - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w})\right)$ güncellemesini verir. Bu güncelleme beş sıfırı geri kazanabilir mi?

<!--en:bd403d4e-->
Tam sıfırlar üretmekte bütünüyle başarısız olur. Koordinatlardan hiçbiri sıfıra oturmaz ve beş *boş* koordinat (sıfıra yerleştirilenler) neredeyse her iterasyonda işaret değiştirerek yaklaşık $\eta\lambda$ genliğiyle ileri geri sıçrar. Suçlu sıfırdaki köşedir. Gerçek lasso çözümünde boş bir koordinat üzerindeki düzgün gradyanın büyüklüğü kesin olarak $\lambda$ değerinden küçüktür. Bu nedenle sıfır yakınında $-\eta\lambda\,\mathrm{sign}(w_j)$ ceza terimi adıma baskın çıkar ve koordinatı her seferinde yaklaşık $\eta\lambda$ kadar sıfırın öbür tarafına fırlatır. Alt gradyan inişi her adımda $[-\lambda, \lambda]$ aralığından tek bir eğime bağlandığı için, sabit bir adım büyüklüğü düzgün gradyanı sadeleştiren tam eğimde asla durulamaz.

<!--en:2a6d8839-->
Çözüm yalındır: köşeli cezayı doğrusallaştırmak yerine onu *tam olarak* ele alın. Tek boyutta $x \in \mathbb{R}$ üzerinden $\lambda|x| + \tfrac12(x - z)^2$ ifadesini minimize ederek başlayalım. Amaç fonksiyonu dışbükey olduğundan $x$ noktasının optimal olması için gerek ve yeter koşul, $0$ değerinin alt gradyanlar kümesine ait olmasıdır:

<!--en:2b775dc5-->
* $x \neq 0$ ise amaç fonksiyonu $x$ noktasında türevlenebilirdir; dolayısıyla $\lambda\,\mathrm{sign}(x) + x - z = 0$ olur. $x > 0$ olduğunda bu eşitlik $x = z - \lambda$ verir ve $z > \lambda$ gerektirir; $x < 0$ olduğunda ise $x = z + \lambda$ verir ve $z < -\lambda$ gerektirir.

<!--en:1e8a04c0-->
* $x = 0$ ise alt gradyanlar $[-\lambda, \lambda] - z$ aralığını oluşturur; bu aralığın $0$ değerini içermesi için gerek ve yeter koşul $|z| \le \lambda$ olmasıdır.

<!--en:88aca6e5-->
Bu iki durum gerçel doğruyu parçalar ve birleşerek **yumuşak eşikleme** işlemini verir:

<!--en:4cb4e898-->
Büyüklüğü en fazla $\lambda$ olan her girdi tam sıfıra çekilirken daha büyük girdiler $\lambda$ kadar sıfıra doğru büzülür. Örneğin $\lambda = 0.7$ iken $z = 0.5$ değeri $0$ noktasına, $z = 2$ değeri $1.3$ noktasına ve $z = -2$ değeri $-1.3$ noktasına eşlenir (:numref:`fig_mdl-opt-soft-threshold`). Bu $[-\lambda, \lambda]$ ölü bölgesi, $\ell_1$ düzenlileştirmesinin tam seyreklik yaratma mekanizmasıdır; buna karşılık $\ell_2$ düzenlileştirmesi ağırlıkları hiçbir zaman tam sıfırlamadan yalnızca sıfıra doğru küçültür.

<!--en:124f61ce-->
![$\lambda = 0.7$ için $\mathrm{prox}_{\lambda|\cdot|}(z)$ yumuşak eşiklemesi (düz çizgi). $[-\lambda, \lambda]$ ölü bölgesindeki girdiler $z = 0.5$ örneğinde olduğu gibi $0$ değerine eşlenir; diğer her girdi ise $z = 2$ örneğinde olduğu gibi $\lambda$ kadar $0$ yönünde kayar. Kesikli çizgi birim dönüşümdür. Noktalı çizgi ise her girdiyi yarıya indiren ve $z = 0$ dışında hiçbir noktayı sıfıra göndermeyen $\tfrac12 x^2$ karesel cezasının karşılık gelen dönüşümüdür.](../img/mdl-opt-soft-threshold.svg)

<!--en:ba42acd8-->
Yumuşak eşikleme çok daha genel bir işlemin özel bir örneğidir. Bir $\psi$ fonksiyonunun **proksimal operatörü**, $\psi(\mathbf{x})$ değerini düşürmek ile bir $\mathbf{z}$ referans noktasına yakın kalmak arasındaki ödünleşimi kurar:

<!--en:6ceb6e5b-->
Bu dönüşüm her *öz kapalı dışbükey* $\psi$ fonksiyonu için, yani dışbükey, $\mathbb{R} \cup \{+\infty\}$ kümesinde değer alan, en az bir yerde sonlu olan ve kapalı bir üstgrafiğe sahip olan her fonksiyon için iyi tanımlıdır. Bu koşullar altında :eqref:`eq_mdl-opt-prox` içindeki amaç fonksiyonu $1$-güçlü dışbükeydir ve dolayısıyla tek bir minimize edicisi vardır :cite:`Parikh.Boyd.2014`.

<!--en:93a4d220-->
Üç özel durum, proksimal operatörün halihazırda bildiğimiz kavramları nasıl birleştirdiğini ortaya koyar:

<!--en:88cc9f1d-->
* $\psi = 0$ olduğunda proksimal operatör yalnızca birim dönüşümdür.

<!--en:3c483480-->
* $\psi$ kapalı dışbükey bir $C$ kümesinin *göstergesi* olduğunda ($C$ üzerinde $0$, dışında $+\infty$), her minimize edici $C$ içinde yer almak zorundadır; bu nedenle proksimal operatör $\mathrm{prox}_\psi = \Pi_C$ Öklid izdüşümüne indirgenir. Proksimal operatörler, kümelerden fonksiyonlara genelleştirilmiş izdüşümlerdir.

<!--en:d11e8a0c-->
* $\psi = \lambda\|\cdot\|_1$ olduğunda amaç fonksiyonu koordinatlar boyunca tamamen ayrışır; dolayısıyla proksimal operatör her koordinata ayrı ayrı :eqref:`eq_mdl-opt-soft-threshold` yumuşak eşiklemesini uygular.

<!--en:a61c63d7-->
Alıştırma :exref:`ex_mdl-constrained-group-lasso-prox`, bir ağırlık bloğunun tamamını tek seferde sıfırlayan Öklid normunun proksimal operatörünü türetir; Alıştırma :exref:`ex_mdl-convexity-moreau-decomposition` ise bir normun proksimal operatörü ile dual yuvarı üzerine izdüşümünün toplamının birim dönüşümü verdiğini gösterir.

<!--en:62e1f35c-->
### Proksimal Gradyan İnişi

<!--en:bdb3a728-->
Lasso amaç fonksiyonu, düzgün bir $s$ kaybı ile proksimal operatörü ucuz hesaplanan düzgün olmayan bir $\psi$ cezasını birleştiren $F = s + \psi$ bileşik biçimine sahiptir. $s$ fonksiyonunun $L$-Lipschitz gradyanlı dışbükey, $\psi$ fonksiyonunun öz kapalı dışbükey ve $0 < \eta \le 1/L$ olduğunu varsayalım. İniş lemması gereği (:numref:`sec_mdl-gradient-based-optimization`, $1/\eta \ge L$ ile), $s$ fonksiyonu üstten $s(\mathbf{x}_k) + \nabla s(\mathbf{x}_k)^\top(\mathbf{x} - \mathbf{x}_k) + \tfrac{1}{2\eta}\|\mathbf{x} - \mathbf{x}_k\|^2$ ikinci dereceden modeliyle sınırlıdır. $\psi$ terimini de doğrusallaştırmak yerine, $s$ üzerindeki bu ikinci dereceden üst sınırı *tam* $\psi$ ile birlikte minimize ederiz. Tam kareye tamamlamak minimize edicinin şu olduğunu gösterir:

<!--en:35f13d69-->
bu ifade düzgün kısım üzerinde sıradan bir gradyan adımını izleyen köşeli kısım üzerindeki bir proksimal adımdır. Bu güncellemeyi yinelemek,

<!--en:e22965fb-->
**proksimal gradyan inişini** verir ve $\psi = \lambda\|\cdot\|_1$ olduğunda **ISTA** (yinelemeli büzme-eşikleme algoritması) olarak bilinir. Bu yöntem hem izdüşümlü gradyan inişini ($\psi$ olarak $C$ göstergesini alın) hem de yalın gradyan inişini ($\psi = 0$ alın) kapsar.

<!--en:ede157e7-->
$F$ türevlenebilir olmasa bile $\eta = 1/L$ adımlı proksimal gradyan inişi düzgün gradyan inişiyle aynı $O(1/k)$ hızına ulaşır: $F(\mathbf{x}_k) - F^\star \le L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$ (:citet:`Beck.Teboulle.2009`, Teorem 3.1). Üstelik $s$ iki kez sürekli türevlenebilir ve $\mu$-güçlü dışbükeyse ($\mu\mathbf{I} \preceq \nabla^2 s$), PGD büzülme ispatımız harfi harfine buraya da taşınır; çünkü ihtiyaç duyduğu tek şey $\mathbf{x}^\star$ noktasının bir sabit nokta olması ve $\mathrm{prox}_{\eta\psi}$ operatörünün tıpkı $\Pi_C$ gibi genişletmez olmasıdır (Alıştırma :exref:`ex_mdl-convexity-accelerated-proximal-gradient` bunu ispatlar).

<!--en:d427314f-->
Lasso için proksimal adım, $\eta\lambda$ eşikli yumuşak eşiklemedir ve sıfıra $\eta\lambda$ mesafesindeki her koordinatı doğrudan sıfıra çeker. Bu eşik, alt gradyan inişinin titreştiği tam genlikle örtüşür; dolayısıyla ISTA boş koordinatları temiz biçimde sıfırda tutmalıdır. Kontrol edelim.

<!--en:fce9cfda-->
Aynı elli iterasyonun sonunda ve adım başına alt gradyan inişiyle aynı maliyetle ISTA, beş boş koordinatın tümünü sıfıra eşitleyip üç etkin koordinatı sıfırdan farklı bırakarak tam desteği geri kazanır. Bu üç eleman yerleştirilen değerlerin yaklaşık $0.05$ yakınında oturur; daha fazla yaklaşamazlar, çünkü $\ell_1$ cezası gerçek lasso çözümünü bile sıfıra doğru kabaca $\lambda/\|\mathbf{a}_j\|^2 \approx 0.03$ kadar büzer.

<!--en:4d9571de-->
### Koordinat İnişi

<!--en:d78978af-->
İlk okumada bu alt bölümü atlayabilirsiniz: koordinat inişi lasso için standart çözücüdür, ancak sinir ağları bu yolla eğitilmez.

<!--en:d357e652-->
Lasso üzerinde diğer tüm koordinatları sabit tutarak tek bir $w_j$ koordinatı boyunca minimize etmek, az önce çözdüğümüz tek boyutlu probleme bire bir indirgenir. $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$, $j$ koordinatı olmadan hesaplanan artık olsun. $j$. alt problem olan $\tfrac12\|\mathbf{a}_j w_j - \mathbf{r}_{-j}\|^2 + \lambda|w_j|$, toplamsal bir sabite kadar $\|\mathbf{a}_j\|^2\left(\tfrac12(w_j - c_j/\|\mathbf{a}_j\|^2)^2 + (\lambda/\|\mathbf{a}_j\|^2)|w_j|\right)$ ifadesine eşittir; burada $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$ olarak tanımlanır. $\lambda/\|\mathbf{a}_j\|^2$ eşikli yumuşak eşikleme bu alt problemi kapalı biçimde çözer:

<!--en:c804bd73-->
Bir özniteliğin mevcut artıkla olan $c_j$ korelasyonunun büyüklüğü en fazla $\lambda$ olduğunda ağırlığı derhal sıfıra eşitlenir. Koordinatlar üzerinden bu güncellemeyle döngüsel olarak geçmek, yaygın biçimde kullanılan `glmnet` paketinin ardındaki algoritmadır :cite:`Friedman.Hastie.Tibshirani.2010`. Her koordinat değişikliğinden sonra artığı artımlı olarak güncelleyerek tüm $d$ koordinat üzerinden yapılan tek bir tam tarama, tek bir gradyan hesaplamasıyla aynı maliyete gelir.

<!--en:e2cf5614-->
Aynı ilke, koordinat bazında $L_j$ düzgünlük sabitlerine sahip türevlenebilir herhangi bir $f$ amaç fonksiyonuna uygulanır:

<!--en:a3a5856d-->
burada ikinci dereceden üst sınırı $t$ üzerinden minimize etmek **koordinat inişi** güncellemesini üretir:

<!--en:fef6bcd5-->
$L_j$ tek bir eksen boyunca eğriliği ölçtüğü için küresel $L$ düzgünlük sabitinden önemli ölçüde küçük olabilir ve daha büyük adımlara izin verir: bizim lasso problemimizde $L \in [130, 190]$ iken $L_j = \|\mathbf{a}_j\|^2 \approx 100$ düzeyindedir. Pozitif tanımlı ikinci dereceden bir $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf{A}\mathbf x-\mathbf b^\top\mathbf x$ fonksiyonu için üst sınır $L_j = A_{jj}$ ile tamdır ve şu güncelleme,

<!--en:af85d9c1-->
$f$ fonksiyonunu $j$ koordinatı boyunca tam olarak minimize eder. Tüm koordinatlar üzerinden döngüsel olarak tarama yapmak, $\mathbf{A}\mathbf x = \mathbf b$ sistemi için klasik Gauss–Seidel iterasyonunu geri kazanır.

<!--en:3ac6ec87-->
Bir koordinat taraması aynı maliyetli bir ISTA adımından ne kadar daha hızlıdır? Lasso problemimizde $F(\mathbf{w}) - F^\star$ amaç farkını $10^{-8}$ altına indirmek için her yöntemin veri üzerinden kaç geçiş yaptığına bakalım.

<!--en:a811257b-->
Logaritmik grafikte her iki yöntem de doğrusal yakınsamayı gösteren düz doğrular çizer; ancak koordinat inişi çok daha dik düşerek ISTA'nın on iki ila yirmi beş adımına karşılık dört ila altı taramada tipik olarak $10^{-8}$ farkına ulaşır. Bu bölümde ispatladığımız hiçbir sonuç bu tam hızlanmayı öngörmez. Koordinat inişi için en keskin hızlar rastgele seçilen koordinatlar için ispatlanır :cite:`Nesterov.2012`; bizimki gibi döngüsel taramalar da garantili bir hızda yakınsar, ancak sabitleri daha zayıftır :cite:`Beck.Tetruashvili.2013`.

<!--en:4bd45453-->
Koordinat inişinin önemli bir kısıtlaması vardır. Düzgün olmayan bir köşe koordinatlar boyunca ayrışmıyorsa, koordinat inişi optimumdan çok uzakta takılıp kalabilir: $(1, 1)$ noktasında $f(x, y) = \max(|x|, |y|)$ için küresel minimum olan $0$ orijinde oturduğu halde, yalnızca $x$ boyunca veya yalnızca $y$ boyunca hareket etmek $f$ değerini azaltamaz. Koordinat inişinin lasso üzerinde başarılı olmasının özel nedeni, düzgün olmayan $\lambda\sum_j |w_j|$ cezasının koordinatlar boyunca ayrışabilir olmasıdır :cite:`Tseng.2001`. Seyrek doğrusal modeller ve blok-almaşıklı minimizasyon için tercih edilen yöntem olmayı sürdürür. Yoğun sinir ağlarının eğitiminde ise hiçbir rol oynamaz; çünkü modern hızlandırıcılar ardışık skaler güncellemeler yerine paralel matris çarpımları için tasarlanır.

<!--en:7d63bb3a-->
Bu bölümde yaptığımız her şeyin içinden geçen ortak bir örüntüye dikkat edin: bir çarpan istediğimiz her seferde önce $\mathbf{x}$ değişkenini çözdük. :numref:`sec_mdl-lagrangian-duality` kapsamında soruyu tersine çevirip çarpanları *doğrudan* nasıl çözeceğimizi ve herhangi bir çarpan seçiminin hiçbir olurlu noktanın verilen bir alt sınırı geçemeyeceğini ispatlayan bir sertifikayı nasıl sunduğunu soracağız. $\lambda^\star = 4$ ve $p^\star = 8$ değerleriyle kırpma örneğimiz o bölümün açılış vakası olacaktır.

<!--en:30ac03ff-->
## Özet

<!--en:b098ac35-->
Kısıtlı bir optimumda gradyanın sıfırlanması gerekmez; bunun yerine hiçbir olurlu yön amaç fonksiyonunu azaltamaz. $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ koşulunu sağlayan tek bir eşitlik kısıtı için bu, çözümün kısıta ne kadar güçlü dayandığını ölçen bir $\nu$ Lagrange çarpanıyla $\nabla f + \nu\nabla h = \mathbf{0}$ olması demektir. Eşitsizlik kısıtlarını eklemek dört KKT koşuluna götürür; burada dual olurluluk ($\lambda_i \ge 0$) tek yönlü duvarları dayatır, tamamlayıcı gevşeklik ($\lambda_i g_i = 0$) ise etkin olmayan her kısıtın çarpanını sıfırlar. Dışbükey problemlerde her KKT noktası bir küresel minimumdur ve bir kısıt nitelendirmesi (LICQ veya Slater koşulu gibi) altında her minimum bir KKT noktasıdır.

<!--en:6f2ced4d-->
Kısıtlı çözümleri yinelemeli olarak hesaplamak için izdüşümlü gradyan inişi her gradyan adımını bir $\Pi_C$ Öklid izdüşümüyle izler. Kapalı dışbükey bir küme üzerine izdüşüm tek olduğu, geniş açı eşitsizliğiyle karakterize edildiği ve genişletmez olduğu için, izdüşümlü gradyan inişi kısıtsız gradyan inişinin yakınsama hızını korur. Bir yuvar, bir yarı uzay ve olasılık simpleksi üzerine izdüşümlerin her biri tek bir skaler çarpanı çözmeye indirgenir. Son olarak proksimal operatör izdüşümü kümelerden düzgün olmayan fonksiyonlara genelleştirir: yumuşak eşikleme $\lambda|\cdot|$ fonksiyonunun proksimal operatörüdür ve hem ISTA hem de koordinat inişi, alt gradyan inişinin ulaşamadığı tam sıfırlarla lasso problemini çözmek için bu operatörü kullanır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:f75c9832-->
1. **Dejenere kısıtlar.** :eqref:`eq_mdl-opt-lagrange-condition` Lagrange koşulu ve :eqref:`eq_mdl-opt-kkt` KKT koşulları bir minimumda yalnızca bir kısıt nitelendirmesi altında sağlanır. Aşağıdaki problemlerin her biri böyle bir koşulu ihlal eder.
    1. $\mathbb{R}^3$ üzerinde $h_1(\mathbf{x}) = x_3 = 0$ ve $h_2(\mathbf{x}) = x_3 - x_1^2 = 0$ kısıtları altında $f(\mathbf{x}) = x_1 + x_2^2$ fonksiyonunu minimize edin. Olurlu kümenin bir doğru olduğunu gösterin, minimize ediciyi bulun ve her iki kısıt gradyanının da her yerde sıfırdan farklı olduğunu gösterin. Minimize edicide hiçbir $\nu_1, \nu_2$ çarpan çiftinin $\nabla f + \nu_1 \nabla h_1 + \nu_2 \nabla h_2 = \mathbf{0}$ eşitliğini sağlamadığını gösterin. Aynı doğruyu, çarpanların var olduğu başka iki eşitlik kısıtıyla tanımlayın. Bir kısıt nitelendirmesi olurlu kümenin mi yoksa onu betimleyen fonksiyonların mı bir özelliğidir?
    1. $\mathbb{R}$ üzerinde $x^2 \le 0$ kısıtı altında $f(x) = x$ fonksiyonunu minimize edin. $p^\star$ değerini bulun ve minimize edicide hiçbir $\lambda \ge 0$ değerinin KKT durağanlık koşulunu sağlamadığını gösterin. LICQ ve Slater koşulundan hangisi bozulur? Her biri için nedenini açıklayın.
    1. $\mathbb{R}$ üzerinde $g_1(x) = g_2(x) = -x$ biçiminde iki kez yazılmış $-x \le 0$ kısıtı altında $f(x) = x$ fonksiyonunu minimize edin. LICQ koşulunun bozulduğunu ve Slater koşulunun sağlandığını gösterin. Minimize edicide KKT koşullarını sağlayan tüm $(\lambda_1^\star, \lambda_2^\star)$ çiftlerini bulun. Gevşetilmiş $-x \le u_1$ ve $-x \le u_2$ kısıtları altında $p^\star(u_1, u_2)$ optimal değerini hesaplayın ve her KKT çiftinin tüm $\mathbf{u}$ vektörleri için $p^\star(\mathbf{u}) \ge p^\star(\mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u}$ eşitsizliğini sağladığını doğrulayın. $p^\star$ fonksiyonu $\mathbf{0}$ noktasında türevlenebilir midir ve $\boldsymbol{\lambda}^\star = -\nabla p^\star(\mathbf{0})$ bağıntısının yerini ne alır?
   :exlabel:`ex_mdl-constrained-degenerate-constraints`

<!--en:ad250440-->
1. **İzdüşümlü sabit noktalar.** Kapalı dışbükey bir $C$ kümesi için :eqref:`eq_mdl-opt-pgd` izdüşümlü gradyan inişinin sabit noktaları, $\eta > 0$ adım büyüklüğü ne olursa olsun kısıtlı durağan noktalardır.
    1. $C = \{\mathbf{x} : \mathbf{x} \ge 0\}$ olsun. $\mathbf{x}^\star$ noktasının bir sabit nokta olması için gerek ve yeter koşulun, her $i$ koordinatı için ya $\partial f / \partial x_i (\mathbf{x}^\star) = 0$ ve $x_i^\star \ge 0$ ya da $\partial f / \partial x_i (\mathbf{x}^\star) > 0$ ve $x_i^\star = 0$ olması olduğunu gösterin. Bu koşulların $-x_i \le 0$ kısıtlarına ait KKT koşulları olduğunu gösterin ve çarpanları $\nabla f(\mathbf{x}^\star)$ cinsinden ifade edin.
    1. Gradyan kırpma, $B_c = \{\mathbf{z} : \|\mathbf{z}\| \le c\}$ olmak üzere $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\Pi_{B_c}(\nabla f(\mathbf{x}_k))$ güncellemesini uygular. Bu güncellemenin sabit noktalarını bulun ve bunları $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ parametre yuvarı üzerindeki izdüşümlü gradyan inişinin sabit noktalarıyla karşılaştırın. İki güncellemeden hangisi kısıtlı bir problemi çözer?
    1. İkili ağırlıklar bir parametreyi dışbükey olmayan $C = \{-1, 1\}$ kümesine kısıtlar ve $C$ üzerine izdüşüm daha yakın elemana yuvarlar (eşitlik durumunda $1$ değerine). $0 < a < 1$ olmak üzere $f(x) = \tfrac12 (x - a)^2$ olsun. Hangi adım büyüklükleri için $x = 1$, hangileri için $x = -1$ noktası :eqref:`eq_mdl-opt-pgd` güncellemesinin bir sabit noktasıdır? $\eta$ her iki aralığı da aştığında iterasyonlar ne yapar? $C$ üzerinde $f$ fonksiyonunu hangi nokta minimize eder? Bu noktalardan herhangi biri tüm $x \in C$ için $f'(x^\star)(x - x^\star) \ge 0$ koşulunu sağlar mı? Sabit nokta argümanının hangi adımı bu küme için bozulur?
    1. Yarı uzay üzerindeki PGD hücresini $0.0015$ yerine $\eta = 2.2/1000$ değeriyle çalıştırın. İzdüşüm genişletmezdir; buna rağmen çalışma neden ıraksar? Büzülme önermesindeki hangi çarpan $1$ değerini aşar?
   :exlabel:`ex_mdl-constrained-projected-fixed-points`

<!--en:96f784cf-->
1. [code] **Sparsemax ve $\ell_1$ yuvarı.** `project_simplex` fonksiyonu, sparsemax olan :eqref:`eq_mdl-opt-simplex` simpleks izdüşümünü hesaplar; ilk çıktısı izdüşürülmüş vektördür.
    1. Her puana aynı sabiti eklemenin izdüşümü değiştirmediğini gösterin. Puanları bir $T > 0$ sıcaklığına bölün ve $\mathbf{y}$ vektörünün en büyük iki elemanı $u_1 > u_2$ olsun. $\mathbf{y} / T$ izdüşümünün tam olarak $T \le u_1 - u_2$ olduğunda one-hot olduğunu gösterin ve $T \to \infty$ iken limitini bulun. On standart normal puan için $\mathbf{y} / T$ izdüşümünün sıfırdan farklı eleman sayısını $T$ değerine karşı çizdirin.
    1. $S$, $\mathbf{x}^\star$ vektörünün desteği olsun ve hiçbir $y_i$ değerinin $\tau$ eşiğine eşit olmadığını varsayın. :eqref:`eq_mdl-opt-simplex` bağıntısından $\partial \mathbf{x}^\star / \partial \mathbf{y}$ Jacobi matrisini türetin :cite:`Martins.Astudillo.2016` ve merkezi sonlu farklara karşı doğrulayın. $n$ uzunluğundaki bir girdi için sparsemax üzerinden geri yayılım kaç aritmetik işlem gerektirir?
    1. $\{\mathbf{x} : \|\mathbf{x}\|_1 \le z\}$ biçimindeki $\ell_1$ yuvarı üzerine izdüşümün $\mathbf{y}$ işaretlerini koruduğunu ve $\|\mathbf{y}\|_1 > z$ olduğunda $\mathrm{sign}(\mathbf{y}) \odot z\,\Pi_\Delta(|\mathbf{y}| / z)$ ifadesine eşit olduğunu gösterin :cite:`Duchi.Shalev-Shwartz.Singer.ea.2008`. Bunu `project_simplex` kullanarak gerçekleştirin. Sonucu, $2n$ adet $\pm z\,\mathbf{e}_i$ noktasında kontrol edilen $(\mathbf{y} - \hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) \le 0$ varyasyonel eşitsizliğiyle belgeleyin. Neden yalnızca bu noktalar yeterlidir?

<!--en:4f2ce876-->
1. **Küre üzerinde ikinci mertebe koşullar.** ● Lagrange koşulu birinci mertebe bir koşuldur ve minimumları eyer noktalarından ayıramaz. İkinci mertebe bir sınama kısıtın eğriliğini hesaba katmalıdır.
    1. $f$ ve $h$ iki kez sürekli türevlenebilir olsun ve $\mathbf{x}^\star$ noktası $\nu^\star$ çarpanıyla :eqref:`eq_mdl-opt-lagrange-condition` koşulunu sağlasın. $\{h = 0\}$ üzerinde $\mathbf{x}(0) = \mathbf{x}^\star$ ve $\dot{\mathbf{x}}(0) = \mathbf{v}$ koşullarını sağlayan her $\mathbf{x}(t)$ eğrisi için, :eqref:`eq_mdl-opt-lagrangian-eq` Lagrange fonksiyonuyla birlikte şu eşitliği gösterin:

       $$\left.\frac{d^2}{dt^2} f(\mathbf{x}(t))\right|_{t=0} = \mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}(\mathbf{x}^\star, \nu^\star)\, \mathbf{v},$$

       Bir yerel minimumda her $\mathbf{v}$ teğet yönü için $\mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}\, \mathbf{v} \ge 0$ olması gerektiği sonucuna varın. Tek başına $f$ fonksiyonunun Hesse matrisi bu sınama için neden yanlış matristir? Tersine, teğet uzayı üzerinde pozitif tanımlılık katı bir yerel minimumu gerektirir (:citet:`Nocedal.Wright.2006`, Bölüm 12).
    1. $\mathbf{A}$, birbirinden farklı $a_1 < a_2 < \cdots < a_n$ özdeğerlerine ve $\mathbf{q}_1, \ldots, \mathbf{q}_n$ birim özvektörlerine sahip simetrik bir matris olsun ve $\mathbf{x}^\top \mathbf{x} = 1$ kısıtı altında $f(\mathbf{x}) = \mathbf{x}^\top \mathbf{A} \mathbf{x}$ fonksiyonunu minimize edin. Lagrange noktalarının $\nu^\star = -a_i$ ile $\pm \mathbf{q}_i$ olduğunu gösterin ve $\mathbf{q}_i$ noktasındaki teğet uzayı üzerinde $\nabla^2_{\mathbf{x}} \mathcal{L}$ matrisinin özdeğerlerini bulun. Hangi Lagrange noktaları yerel minimum, hangileri yerel maksimum ve hangileri eyer noktasıdır? $\mathbf{q}_i$ noktasının kaç bağımsız iniş yönü vardır?
    1. Küre üzerindeki izdüşümlü gradyan inişi, yani $\mathbf{x} \leftarrow (\mathbf{x} - \eta \nabla f(\mathbf{x})) / \|\mathbf{x} - \eta \nabla f(\mathbf{x})\|$, dışbükey olmayan bir küme üzerine izdüşüm yapar. Bu $f$ için güncellemenin $\mathbf{I} - 2\eta \mathbf{A}$ matrisine ait kuvvet iterasyonu olduğunu gösterin. $a_1 + a_n > 0$ olduğunu varsayın. Rastgele bir başlangıçtan itibaren $\mathbf{x}_k$ iterasyonları ve $f(\mathbf{x}_k)$ değerleri nasıl davranır? Yanıt $\eta > 0$ değerine nasıl bağlıdır?

<!--en:d77d2b57-->
1. **Blok yumuşak eşikleme (grup lasso cezası).** Bir vektörün tamamı üzerindeki $\lambda\|\mathbf{w}\|_2$ cezası yalnızca $\mathbf{w} = \mathbf{0}$ noktasında köşelidir. Alt gradyanları ($\lambda$ ile çarpılmış olarak) $\mathbf{w} \neq \mathbf{0}$ için $\mathbf{w}/\|\mathbf{w}\|$, $\mathbf{0}$ noktasında ise birim yuvardaki her vektördür.
    1. $\mathrm{prox}_{\lambda\|\cdot\|_2}(\mathbf{z}) = \max\left(0,\; 1 - \lambda/\|\mathbf{z}\|\right)\mathbf{z}$ olduğunu gösterin.
    1. Sıfır örüntüsünü koordinat bazında :eqref:`eq_mdl-opt-soft-threshold` yumuşak eşiklemesiyle karşılaştırın. Blok proksimal operatör ne zaman tam olarak $\mathbf{0}$ döndürür ve bir bloğun tek bir koordinatını sıfırlayabilir mi?
    1. Bir ağın $u$ gizli birimlerinin dışa giden ağırlık vektörleri $\mathbf{w}_u$ üzerinden toplanan $\lambda\sum_u\|\mathbf{w}_u\|_2$ cezası ağa ne yapar?
    1. [code] $\lambda = 1$ ile $\mathbf{z} = (0.3, 0.4)$ ve $\mathbf{z} = (3, 4)$ için (a) şıkkını 2 boyutlu bir ızgara üzerinde kaba kuvvet minimizasyonuna karşı doğrulayın. Yanıtlar $\mathbf{0}$ ve $(2.4, 3.2)$ vektörleridir; $(2.4, 3.2)$ bu bölümde daha önce nerede karşımıza çıkmıştı?
   :exlabel:`ex_mdl-constrained-group-lasso-prox`

<!--en:48a48c5d-->
1. **Moreau ayrışımı.** ● $\psi$ fonksiyonunun *dışbükey eşleniği* $\psi^*(\mathbf{y}) = \sup_{\mathbf{x}}\left(\mathbf{y}^\top\mathbf{x} - \psi(\mathbf{x})\right)$ olarak tanımlanır. Öz kapalı dışbükey bir $\psi$ için iki olgu bu eşleniği :eqref:`eq_mdl-opt-prox` proksimal operatörüyle bağlar: $\mathbf{x} = \mathrm{prox}_\psi(\mathbf{z})$ olması tam olarak $\mathbf{z} - \mathbf{x} \in \partial \psi(\mathbf{x})$ (alt gradyanlar kümesi) olduğunda, $\mathbf{y} \in \partial \psi(\mathbf{x})$ olması ise tam olarak $\mathbf{x} \in \partial \psi^*(\mathbf{y})$ olduğunda gerçekleşir :cite:`Parikh.Boyd.2014`.
    1. $\mathbf{z} = \mathrm{prox}_\psi(\mathbf{z}) + \mathrm{prox}_{\psi^*}(\mathbf{z})$ Moreau ayrışımını türetin.
    1. $\psi = \lambda\|\cdot\|_1$ fonksiyonunun eşleniği $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$ kutusunun göstergesidir. Bu ayrışımın :eqref:`eq_mdl-opt-soft-threshold` yumuşak eşiklemesini, $\mathbf{z}$ eksi $\mathbf{z}$ vektörünün kırpılmış bir kopyası olarak yazdığını gösterin.
    1. $\psi = \lambda\|\cdot\|_2$ fonksiyonunun eşleniği $\lambda$ yarıçaplı $\ell_2$ yuvarının göstergesidir ve bunun proksimal operatörü yuvar üzerine izdüşüm, yani gradyan kırpmanın norma göre kırpma dönüşümüdür. Grup lasso alıştırmasındaki blok yumuşak eşikleme formülünü kırpma formülünden geri kazanmak için bu ayrışımı kullanın. $\mathbf{z} = (3, 4)$ ve $\lambda = 1$ için bu bölümdeki hangi iki vektörün toplamı $\mathbf{z}$ vektörünü verir?
   :exlabel:`ex_mdl-convexity-moreau-decomposition`

<!--en:78145982-->
1. [code] **Hızlandırılmış proksimal gradyan.** ● FISTA :cite:`Beck.Teboulle.2009`, $F = s + \psi$ için :eqref:`eq_mdl-opt-ista` ISTA güncellemesine momentum ekler. $\mathbf{v}_1 = \mathbf{x}_0$ ve $t_1 = 1$ ile $k \ge 1$ için şu adımları yineler:

   $$\begin{aligned}\mathbf{x}_k &= \mathrm{prox}_{\eta \psi}\bigl(\mathbf{v}_k - \eta \nabla s(\mathbf{v}_k)\bigr), \\ t_{k+1} &= \tfrac12\Bigl(1 + \sqrt{1 + 4t_k^2}\Bigr), \\ \mathbf{v}_{k+1} &= \mathbf{x}_k + \frac{t_k - 1}{t_{k+1}}\,(\mathbf{x}_k - \mathbf{x}_{k-1}).\end{aligned}$$

   $\eta = 1/L$ seçildiğinde amaç farkı, ISTA'nın $O(1/k)$ hızına karşılık $F(\mathbf{x}_k) - F^\star \le 2L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(k+1)^2$ sınırını sağlar.
    1. İzdüşümler için yapılan ispatta olduğu gibi $\mathrm{prox}_{\eta\psi}(\mathbf{u})$ ve $\mathrm{prox}_{\eta\psi}(\mathbf{v})$ noktalarını karakterize eden iki alt gradyan eşitsizliğini toplayarak proksimal operatörün genişletmez olduğunu, yani $\|\mathrm{prox}_{\eta\psi}(\mathbf{u}) - \mathrm{prox}_{\eta\psi}(\mathbf{v})\| \le \|\mathbf{u} - \mathbf{v}\|$ eşitsizliğini gösterin.
    1. Aynı lasso problemi üzerinde ISTA hücresine FISTA'yı ekleyin ve $F^\star$ değerini $10^4$ ISTA adımından alarak her iki yöntemin $F(\mathbf{x}_k) - F^\star$ farkını 100 adım boyunca logaritmik eksende çizdirin. 10 adımdan sonra hangi yöntem öndedir, 30 adımdan sonra hangisi öndedir? ISTA'nın düz doğrusunu PGD büzülme önermesi ve (a) şıkkıyla açıklayın.
    1. FISTA iterasyonları boyunca $F(\mathbf{x}_k)$ monoton mudur?
    1. $\mathbf{A}$ matrisini $30 \times 100$ boyutlu bir Gauss matrisiyle değiştirin, aynı üç sıfırdan farklı katsayıyı yerleştirin ve her iki yöntemi 1000 adım çalıştırın. Şimdi hangi $k$ aralığında FISTA öndedir? $\mathbf{A}^\top\mathbf{A}$ tekil olduğu halde ISTA neden yine de hızlı bir doğrusal aşamayla sonlanır?
   :exlabel:`ex_mdl-convexity-accelerated-proximal-gradient`

<!--en:6b68d4f6-->
[Tartışmalar](https://d2l.discourse.group/t/36831)

<!--en:27bad0b5-->
Kısıtlı Optimizasyon<br>**Lagrange çarpanları · KKT koşulları · Öklid ve simpleks izdüşümleri · proksimal operatörler ve ISTA · koordinat inişi**

<!--en:3fc41ac8-->
::: {.slide title="Optimumda Gradyan Sıfırdan Farklı Olduğunda"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:97a948a1-->
$\mathbf{y} = (3, 4)$ vektörünü $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$ birim diski üzerine izdüşürmek $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$ fonksiyonunu minimize eder:

<!--en:a15989bd-->
- **$\mathbf{x}^\star = (0.6, 0.8)$ noktasında sıfırdan farklı gradyan:** $\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$.

<!--en:672eed55-->
- **Kuvvet dengesi:** Hiçbir olurlu hareket $f$ değerini düşürmez, çünkü dışa dönük sınır normali $\nabla g(\mathbf{x}^\star)$, $\lambda^\star = 4$ çarpanıyla geri iter.

<!--en:e9075685-->
::: {.slide title="Eşitlik Kısıtları ve Seviye Kümelerinin Teğetliği"}

<!--en:b87e66e5-->
[Lagrange Çarpanları]{.kicker}

<!--en:e1612161-->
Türevlenebilir bir $f(\mathbf{x})$ amaç fonksiyonunu bir $h(\mathbf{x}) = 0$ eşitlik yüzeyi ($h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$ birim çemberi gibi) üzerinde minimize etme problemi ele alınır:

<!--en:63c21f14-->
- **Kesişen seviye kümeleri optimal olamaz:** $f$ fonksiyonunun bir seviye kümesi $\{h = 0\}$ yüzeyini keserse, $\nabla f$ yüzeye teğet sıfırdan farklı bir bileşene sahip olur ve olurlu bir iniş yönü sağlar.

<!--en:76fdca57-->
- **Teğetlik koşulu:** $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ olan herhangi bir $\mathbf{x}^\star$ yerel ekstremumunda $f$ seviye kümesi $\{h = 0\}$ yüzeyine teğettir; dolayısıyla normal vektörleri paraleldir:
  $$\nabla f(\mathbf{x}^\star) + \nu^\star\,\nabla h(\mathbf{x}^\star) = \mathbf{0}$$

<!--en:75a136d9-->
::: {.slide title="Lagrange Fonksiyonu ve Çember Üzerinde Durağanlık"}

<!--en:b87e66e5-2-->
[Lagrange Çarpanları]{.kicker}

<!--en:6e363a63-->
Paralel normaller ve $h(\mathbf{x}) = 0$ olurluluğu şeklindeki her iki gerekliliği tek bir $(\mathbf{x}, \nu)$ fonksiyonunda, yani **Lagrange fonksiyonunda** birleştiririz:

<!--en:942b48ff-->
- **Birim çember problemini çözme ($\mathbf{y} = (3, 4)$):**
  1. $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$ durağanlığı, $\mathbf{x} = \frac{\mathbf{y}}{1 + \nu}$ noktasını $\mathbf{y}$ üzerinden geçen doğruya yerleştirir.
  2. $\|\mathbf{x}\|_2 = 1$ olurluluğu $|1 + \nu| = \|\mathbf{y}\|_2 = 5$ gerektirir ve iki çözüm üretir:
     - **$\nu^\star = +4$:** $\mathbf{y}$ noktasından $4$ uzaklıkta $\mathbf{x}^\star = (0.6, 0.8)$ ($f = 8$, **küresel minimum**).
     - **$\nu = -6$:** $\mathbf{y}$ noktasından $6$ uzaklıkta $\mathbf{x} = (-0.6, -0.8)$ ($f = 18$, **küresel maksimum**).

<!--en:5c616901-->
- **$\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ koşulu neden önemlidir?** $h(x_1, x_2) = x_1^2 + x_2^2 = 0$ kısıtı altında $\min x_1$ probleminde tek olurlu nokta olan $\mathbf{0}$ için $\nabla f(\mathbf{0}) = (1, 0)$ ama $\nabla h(\mathbf{0}) = \mathbf{0}$ olur; bu yüzden hiçbir $\nu$ çarpanı yoktur.

<!--en:71a31778-->
::: {.slide title="Hiperdüzlem Üzerindeki En Yakın Nokta ve Gölge Fiyatlar"}

<!--en:b87e66e5-3-->
[Lagrange Çarpanları]{.kicker}

<!--en:f3911b8f-->
$h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$ hiperdüzlemi üzerinde $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$ fonksiyonunu minimize etmek $\mathbf{x} = -\nu\mathbf{a}$ bağıntısını ve şunları verir:

<!--en:235ccc85-->
- **Gölge fiyat:** $p^\star(b)$ değerinin $b$ eşiğine göre türevini almak $\frac{\partial p^\star(b)}{\partial b} = -\nu^\star$ eşitliğini ortaya koyar.

<!--en:0b83bc9f-->
::: {.slide title="Eşitsizlik Kısıtları: Etkin ve Etkin Olmayan Duvarlar"}

<!--en:337be85b-->
[Eşitsizlik Kısıtları]{.kicker}

<!--en:1a5c79be-->
$g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - r^2) \le 0$ dolu yuvarı üzerinde $\tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$ fonksiyonunu minimize etmek iki rejime ayrılır:

<!--en:2b5a606c-->
- **Etkin olmayan ($g(\mathbf{x}^\star) < 0$, $\|\mathbf{y}\| < r$):** $\mathbf{x}^\star = \mathbf{y}$ yuvarın içinde kalır ve $\lambda^\star = 0$ olur.

<!--en:46fd58d2-->
- **Etkin ($g(\mathbf{x}^\star) = 0$, $\|\mathbf{y}\| \ge r$):** $\mathbf{x}^\star = r\mathbf{y}/\|\mathbf{y}\|$ sınır küresi üzerinde oturur ve $\lambda^\star \ge 0$ olur.

<!--en:2ba6b73b-->
::: {.slide title="Gradyan Kırpmada Kuvvet Dengesini Doğrulama"}

<!--en:337be85b-2-->
[Eşitsizlik Kısıtları]{.kicker}

<!--en:4f206d35-->
$\mathbf{y} = (3, 4)$ ve $r = 1$ yarıçapı için etkin kısıt formülü $\lambda^\star = 5/1 - 1 = 4$ ve $\mathbf{x}^\star = (0.6, 0.8)$ değerlerini verir:

<!--en:a3f667c5-->
**Eşitsizlik çarpanları neden negatif olmamalıdır ($\lambda^\star \ge 0$)?** $\nabla g(\mathbf{x}^\star)$ vektörü $\{g \le 0\}$ olurlu kümesinden *dışa doğru* baktığından, $\lambda^\star \ge 0$ ile $-\nabla f(\mathbf{x}^\star) = \lambda^\star \nabla g(\mathbf{x}^\star)$ durağanlığı $-\nabla f$ iniş yönünün duvara doğru dışa çekmesini güvence altına alır. $\lambda^\star < 0$ olsaydı $-\nabla f$ *içe doğru* bakardı ve iç kısma adım atmak $f$ değerini düşürürdü.

<!--en:e2295582-->
::: {.slide title="Dört Karush–Kuhn–Tucker (KKT) Koşulu"}

<!--en:03246263-->
[KKT Koşulları]{.kicker}

<!--en:5e79d6f2-->
$g_i(\mathbf{x}) \le 0$ ve $h_j(\mathbf{x}) = 0$ kısıtları altında $\min_{\mathbf{x}} f(\mathbf{x})$ problemi için $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})$ fonksiyonu kurulur:

<!--en:b2d6f59f-->
- **Olurluluk:** Primal ($g_i(\mathbf{x}^\star) \le 0, h_j(\mathbf{x}^\star) = 0$) ve dual ($\lambda_i^\star \ge 0$).

<!--en:93edc294-->
- **Tamamlayıcı gevşeklik:** Her $i$ için $\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ (etkin olmayan duvarlar sıfır kuvvet uygular).

<!--en:88c8e0a1-->
::: {.slide title="Etkin Kısıtların Normal Koni Geometrisi"}

<!--en:03246263-2-->
[KKT Koşulları]{.kicker}

<!--en:6148fd1d-->
Tamamlayıcı gevşeklik gereği etkin olmayan kısıtlar ($g_i(\mathbf{x}^\star) < 0$), $\lambda_i^\star = 0$ değerini alır ve durağanlık toplamından düşer. $\lambda_i^\star \ge 0$ olmak üzere etkin küme $\mathcal{A}(\mathbf{x}^\star) = \{i : g_i(\mathbf{x}^\star) = 0\}$ ile gösterilir:

<!--en:de7c92a7-->
- **Normal koni:** Bir optimumda $-\nabla f(\mathbf{x}^\star)$ en dik iniş yönü, etkin duvarların $\nabla g_i(\mathbf{x}^\star)$ dışa dönük normallerinin gerdiği dışbükey koninin içinde yer almalıdır.

<!--en:0f8b3ad5-->
- **Dışbükey olmayan durum uyarısı:** $\min_{x \in [-1, 1]} -x^2$ probleminde $x = 0$ iç noktası $\lambda_1 = \lambda_2 = 0$ ile dört KKT koşulunun tümünü sağlar; oysa $x = 0$ küresel *maksimumdur*.

<!--en:00a52566-->
::: {.slide title="Kısıt Nitelendirmeleri: LICQ ve Slater Kuralı"}

<!--en:449fc0b5-->
[KKT Gerekliliği ve Yeterliliği]{.kicker}

<!--en:561d1d6d-->
İki düzenlilik koşulu, her yerel minimumun bir KKT noktası olmasını garanti eder (kısıt gradyanlarının çöktüğü dejenere sınır sivriliklerini önleyerek):

<!--en:5ab442db-->
- **1. Doğrusal bağımsızlık kısıt nitelendirmesi (LICQ, genel düzgün problemler):**
  $\mathbf{x}^\star$ noktasındaki tüm etkin eşitsizliklerin ve tüm eşitliklerin gradyanları,
  $$\big\{\nabla g_i(\mathbf{x}^\star) : i \in \mathcal{A}(\mathbf{x}^\star)\big\} \cup \big\{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\big\},$$
  doğrusal bağımsızdır.

<!--en:3174f87d-->
- **2. Slater koşulu (dışbükey problemler: $f, g_i$ dışbükey, $h_j$ afin):**
  Aşağıdakileri sağlayan tek bir katı olurlu $\bar{\mathbf{x}}$ noktası vardır:
  $$g_i(\bar{\mathbf{x}}) < 0 \;\text{ (for all non-affine } g_i\text{)}, \qquad g_i(\bar{\mathbf{x}}) \le 0 \;\text{ (for affine } g_i\text{)}, \qquad h_j(\bar{\mathbf{x}}) = 0 \;\forall\,j$$
  Slater koşulunu sınamak, $\mathbf{x}^\star$ çözümünü önceden bilmeden yalnızca tek bir iç nokta bulmayı gerektirir (örneğin $r > 0$ yarıçaplı herhangi bir norm yuvarı için $\bar{\mathbf{x}} = \mathbf{0}$).

<!--en:6d26d651-->
::: {.slide title="Dışbükeylik Altında KKT Yeterliliğini İspatlama"}

<!--en:449fc0b5-2-->
[KKT Gerekliliği ve Yeterliliği]{.kicker}

<!--en:71287f67-->
Dışbükey problemler ($f$ ve $g_i$ dışbükey ve türevlenebilir, $h_j$ afin) için KKT koşulları hiçbir kısıt nitelendirmesine gerek kalmaksızın küresel optimallik için **her zaman yeterlidir**:

<!--en:048fea72-->
- **Önerme:** Dışbükey bir problemde $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ üçlüsü KKT koşullarını sağlıyorsa, her olurlu $\mathbf{x}$ için $f(\mathbf{x}^\star) \le f(\mathbf{x})$ olur.

<!--en:ea213e18-->
- **Üç satırlık ispat:**
  1. KKT çarpanlarını sabitleyin ve $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) = f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x})$ fonksiyonunu ele alın. $\lambda_i^\star \ge 0$ olduğundan $\varphi(\mathbf{x})$, dışbükey fonksiyonların negatif olmayan ağırlıklı toplamı artı afin fonksiyonlardır; dolayısıyla $\varphi$, $\mathbb{R}^n$ üzerinde dışbükeydir.
  2. KKT durağanlığı gereği $\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$ olur; yani $\mathbf{x}^\star$, $\varphi$ fonksiyonunun kısıtsız bir küresel minimize edicisidir: tüm $\mathbf{x} \in \mathbb{R}^n$ için $\varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star)$.
  3. Herhangi bir olurlu $\mathbf{x}$ ($g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$) için tamamlayıcı gevşeklik ($\lambda_i^\star g_i(\mathbf{x}^\star) = 0$) şunu verir:
     $$f(\mathbf{x}) \ge f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) = \varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star) = f(\mathbf{x}^\star)$$

<!--en:c81b9aec-->
::: {.slide title="Kapalı Dışbükey Küme Üzerine Öklid İzdüşümü"}

<!--en:ffb1cc92-->
[İzdüşümler]{.kicker}

<!--en:db2b6ee0-->
Boş olmayan herhangi bir kapalı dışbükey $C \subseteq \mathbb{R}^n$ kümesi için $\Pi_C(\mathbf{y})$ **Öklid izdüşümü**, $\mathbf{y} \in \mathbb{R}^n$ noktasını $C$ içindeki en yakın tek noktaya eşler:

<!--en:874ec675-->
- **Varlık ve teklik:** $C$ kümesini $\mathbf{y}$ çevresindeki kapalı bir yuvarla kesiştirmek tıkız bir küme oluşturur (süreklilik gereği varlığı güvence altına alır) ve $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ fonksiyonunun $1$-güçlü dışbükeyliği tekliği garanti eder.

<!--en:f497f485-->
- **Temel izdüşümlerin kapalı biçimli sözlüğü:**
  - *Öklid yuvarı $\{ \|\mathbf{x}\|_2 \le r \}$:* $\Pi_C(\mathbf{y}) = \frac{\mathbf{y}}{\max(1,\, \|\mathbf{y}\|_2 / r)}$.
  - *Eksenlerle hizalı kutu $[a_i, b_i]$:* $\Pi_C(\mathbf{y})_i = \min\big(b_i, \max(a_i, y_i)\big)$ (koordinat bazında kırpma).
  - *Yarı uzay $\{ \mathbf{a}^\top\mathbf{x} \ge b \}$:* $\Pi_C(\mathbf{y}) = \mathbf{y} + \frac{\max(0,\, b - \mathbf{a}^\top\mathbf{y})}{\|\mathbf{a}\|_2^2}\,\mathbf{a}$.

<!--en:ba489448-->
::: {.slide title="Geniş Açılı Varyasyonel Eşitsizlik"}

<!--en:ffb1cc92-2-->
[İzdüşümler]{.kicker}

<!--en:9c649b53-->
Bir $\hat{\mathbf{x}} \in C$ noktasının $\Pi_C(\mathbf{y})$ izdüşümü olması için gerek ve yeter koşul, $\mathbf{y} - \hat{\mathbf{x}}$ artık vektörünün $C$ içine uzanan her olurlu $\mathbf{x} - \hat{\mathbf{x}}$ kirişiyle ($\forall\,\mathbf{x} \in C$) geniş ya da dik, yani $\ge 90^\circ$ bir açı oluşturmasıdır:

<!--en:48925e4e-->
- **Gereklilik:** $(1-\theta)\hat{\mathbf{x}} + \theta\mathbf{x} \in C$ boyunca hareket etmek $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ değerini düşüremez; dolayısıyla $\nabla\varphi(\hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) = (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$ olur.

<!--en:5a320c57-->
- **Yeterlilik:** Dışbükey $\varphi$ için teğet alt sınırı gereği $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge \varphi(\hat{\mathbf{x}})$ sağlanır.

<!--en:19d25f80-->
::: {.slide title="İzdüşümlerin Genişletmez Olduğunu İspatlama"}

<!--en:ffb1cc92-3-->
[İzdüşümler]{.kicker}

<!--en:eafd7bae-->
İki noktayı kapalı dışbükey bir $C$ kümesi üzerine izdüşürmek aralarındaki Öklid uzaklığını asla artırmaz:

<!--en:ba347460-->
- **Üç satırlık ispat:** $(\mathbf{x} - \mathbf{u})^\top(\mathbf{v} - \mathbf{u}) \le 0$ ve $(\mathbf{y} - \mathbf{v})^\top(\mathbf{u} - \mathbf{v}) \le 0$ geniş açı eşitsizliklerini (burada $\mathbf{u} = \Pi_C(\mathbf{x}), \mathbf{v} = \Pi_C(\mathbf{y})$) toplayarak $\|\mathbf{u} - \mathbf{v}\|_2^2 \le (\mathbf{x} - \mathbf{y})^\top(\mathbf{u} - \mathbf{v})$ elde edin ve Cauchy–Schwarz eşitsizliğini uygulayın.

<!--en:f7328b02-->
::: {.slide title="İzdüşümlü Gradyan İnişi ve Sabit Noktalar"}

<!--en:a5da397f-->
[İzdüşümlü Gradyan İnişi]{.kicker}

<!--en:9457b46a-->
**İzdüşümlü gradyan inişi (PGD)**, bir gradyan adımıyla $C$ üzerine Öklid izdüşümünü ardışık olarak uygular:

<!--en:aadb6a96-->
- **Sabit nokta sertifikası:** $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))$ olması için gerek ve yeter koşul tüm $\mathbf{x} \in C$ için $\nabla f(\mathbf{x}^\star)^\top(\mathbf{x} - \mathbf{x}^\star) \ge 0$ olmasıdır (olurlu iniş yönü yoktur; $f$ dışbükey olduğunda küresel optimumdur).

<!--en:618d29f5-->
::: {.slide title="PGD Neden Kısıtsız Gradyan İnişi Kadar Hızlı Büzülür?"}

<!--en:a5da397f-2-->
[İzdüşümlü Gradyan İnişi]{.kicker}

<!--en:407b2fae-->
Her gradyan güncellemesinden sonra bir izdüşüm adımı eklemek yakınsamayı yavaşlatır mı? $\mu$-güçlü dışbükey ve $L$-düzgün bir fonksiyonda ($\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$), genişletmezlik kısıtsız gradyan inişiyle *bire bir aynı* en kötü durum büzülme çarpanını ($\rho = \max(|1 - \eta\mu|, |1 - \eta L|)$) garanti eder:

<!--en:8502c261-->
- **Adım 1: $\mathbf{x}^\star$ çözümünü sabit nokta olarak yazın:** $\mathbf{x}^\star = \Pi_C\big(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)\big)$.

<!--en:4e5e3f43-->
- **Adım 2: Genişletmezlik yoluyla $\Pi_C$ operatörünü kaldırın:**
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| = \big\|\Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)) - \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))\big\| \le \big\|(\mathbf{x}_k - \mathbf{x}^\star) - \eta\big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\big\|$$

<!--en:52b8d0d8-->
- **Adım 3: Kalkülüsün temel teoremini uygulayın:** $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$ ($\mu\mathbf{I} \preceq \bar{\mathbf{H}} \preceq L\mathbf{I}$) ile,
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \big\|(\mathbf{I} - \eta\bar{\mathbf{H}})(\mathbf{x}_k - \mathbf{x}^\star)\big\| \le \max\big(|1 - \eta\mu|,\, |1 - \eta L|\big)\,\|\mathbf{x}_k - \mathbf{x}^\star\|$$

<!--en:09fb2a26-->
::: {.slide title="κ = 1000 Vadisinde İki Aşamalı PGD Dinamikleri"}

<!--en:a5da397f-3-->
[İzdüşümlü Gradyan İnişi]{.kicker}

<!--en:f3d08a2a-->
$(3, 4)$ noktasından başlayıp $\eta = 1.5 \times 10^{-3}$ adımlı PGD kullanarak $x_1 + x_2 \ge 1$ yarı uzayı üzerinde $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ fonksiyonunu ($\mathbf{x}^\star = (\frac{1000}{1001}, \frac{1}{1001})$, $\lambda^\star = \frac{1000}{1001}$) minimize edin:

<!--en:b2b5a5ad-->
- **Neden $10{,}200$ yerine $738$ adım?** İzdüşümlü ilk adımdan sonra iterasyon $732$. adıma dek iç bölgede yavaş $1 - \eta = 0.9985$ hızıyla süzülür. $733$. adımda $x_1 + x_2 = 1$ sınır doğrusuna çarptığında, doğru boyunca kısıtlanmış ikinci dereceden fonksiyon $500.5$ eğriliğine sahip olur ve adım başına $1 - 500.5\eta = 0.249$ çarpanıyla büzülür.

<!--en:8745beec-->
::: {.slide title="Olasılık Simpleksi Üzerine İzdüşüm (Sparsemax)"}

<!--en:8ffaa442-->
[Simpleks İzdüşümü]{.kicker}

<!--en:80f6d60d-->
Bir $\mathbf{y} \in \mathbb{R}^n$ puan vektörünü $\Delta = \{\mathbf{x} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{x} = 1\}$ olasılık simpleksi üzerine izdüşürmek için $\min_{\mathbf{x} \in \Delta}\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ problemini çözün:

<!--en:538d112d-->
- **KKT durağanlığı ve gevşekliği:** $\sum_i x_i = 1$ üzerinde $\tau$ çarpanı ve $-x_i \le 0$ üzerinde $\lambda_i \ge 0$ çarpanları kullanıldığında, $x_i - y_i + \tau - \lambda_i = 0$ durağanlığı ve $\lambda_i x_i = 0$ koşulu $x_i^\star = \max(y_i - \tau,\, 0)$ biçimine çöker; burada $\tau$ birim toplam bütçesiyle tek olarak belirlenir:
  $$\sum_{i=1}^n \max(y_i - \tau,\, 0) = 1$$

<!--en:b39abe67-->
- **Tam $O(n\log n)$ sırala-ve-eşikle algoritması:** $u_1 \ge \cdots \ge u_n$ biçiminde sıralayın, $\tau_k = \frac{1}{k}\big(\sum_{j=1}^k u_j - 1\big)$ değerlerini oluşturun ve $u_k > \tau_k$ koşulunu sağlayan en büyük $k$ indisini seçin.

<!--en:b3b793df-->
::: {.slide title="Köşe Sınamalarıyla Simpleks İzdüşümlerini Belgeleme"}

<!--en:8ffaa442-2-->
[Simpleks İzdüşümü]{.kicker}

<!--en:9338f552-->
$x_i(\tau) = \max(y_i - \tau, 0)$ ve $\lambda_i(\tau) = \max(0, \tau - y_i)$ ifadeleri *her* $\tau$ skaleri için durağanlığı, dual olurluluğu ve tamamlayıcı gevşekliği sağladığından, hatalı bir $\tau$ değeri yalnızca bu üç KKT artığına bakan bir denetimi yanıltabilir:

<!--en:a3bd6bd8-->
- $\mathbf{x}^\star = \Pi_\Delta(\mathbf{y})$ olduğunu yalnızca $\sum_i x_i = 1$ birim toplam bütçesi ve $n$ adet $\mathbf{e}_i$ simpleks köşesinde sınanan $\max_{1 \le i \le n}(\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$ geniş açı sertifikası belgeler.

<!--en:a7174e79-->
::: {.slide title="Alt Gradyan İnişi Neden Seyreklik Üretemez?"}

<!--en:f48e9910-->
[Proksimal Operatörler]{.kicker}

<!--en:b9c976c0-->
**Lasso**, $F(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2 + \lambda\|\mathbf{w}\|_1$ fonksiyonunu minimize eder ($\mathbf{A} \in \mathbb{R}^{100 \times 8}$, yerleştirilmiş $5$ sıfır ağırlık, $\lambda = 3$). $\eta = 1/L$ adımında $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\big(\mathbf{A}^\top(\mathbf{A}\mathbf{w}_k - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w}_k)\big)$ alt gradyan inişini çalıştırırsak ne olur?

<!--en:a33a045c-->
**Alt gradyan adımları neden sıfır etrafında titreşir?** Yerleştirilmiş bir sıfır koordinatında düzgün gradyanın büyüklüğü $< \lambda$ olduğundan $\pm\eta\lambda$ alt gradyan darbesi ona baskın çıkar ve neredeyse her adımda koordinatın işaretini ters çevirerek geriye $0$ adet tam sıfır bırakır.

<!--en:f53f0da1-->
::: {.slide title="Yumuşak Eşikleme ve Proksimal Operatör"}

<!--en:f48e9910-2-->
[Proksimal Operatörler]{.kicker}

<!--en:d30e774d-->
**Proksimal operatör**, düzgün olmayan dışbükey bir $\psi(\mathbf{x})$ cezasını $\mathbf{z}$ noktasına bağlayan ikinci dereceden bir bağ terimine karşı minimize eder:

<!--en:ea1bbf69-->
- **1B yumuşak eşikleme ($\psi(x) = \lambda|x|$):** $0 \in \lambda\partial|x| + (x - z)$ Fermat kuralı gereği $\mathrm{prox}_{\lambda|\cdot|}(z) = \mathrm{sign}(z)\max(|z| - \lambda, 0)$ olur ve $|z| \le \lambda$ için tam sıfır veren bir **ölü bölge** içerir.

<!--en:e65d17ab-->
::: {.slide title="Proksimal Gradyan İnişi (ISTA) Tam Sıfırları Geri Kazanır"}

<!--en:f48e9910-3-->
[Proksimal Operatörler]{.kicker}

<!--en:e94d170e-->
$s$ dışbükey ve $L$-düzgün, $\psi$ ise öz kapalı dışbükey olmak üzere $F(\mathbf{w}) = s(\mathbf{w}) + \psi(\mathbf{w})$ bileşik amaçları için **proksimal gradyan inişi**, $s$ fonksiyonunun $L$-düzgünlük ikinci dereceden üst sınırını *tam* $\psi$ cezasıyla birlikte minimize eder:

<!--en:1e49517a-->
- $\psi(\mathbf{w}) = \lambda\|\mathbf{w}\|_1$ olduğunda bu güncelleme **ISTA** (yinelemeli büzme-eşikleme algoritması) adını alır: $[-\eta\lambda, \eta\lambda]$ ölü bölgesi alt gradyan inişinin tam titreşim genliğini sönümleyerek yerleştirilmiş $5$ sıfırın tümünü temiz biçimde geri kazanır.

<!--en:32fc2098-->
::: {.slide title="Lasso Üzerinde Döngüsel Koordinat İnişi"}

<!--en:07d2c9a4-->
[Koordinat İnişi]{.kicker}

<!--en:81f2c977-->
$\|\mathbf{w}\|_1 = \sum_{j=1}^d |w_j|$ koordinatlar boyunca ayrıştığından, lasso amacını tek bir $w_j$ ağırlığı boyunca ($\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ kısmi artığı ve $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$ korelasyonuyla) minimize etmenin tam kapalı biçimi vardır:

<!--en:a4b62c49-->
- **Koordinat taramaları neden ISTA'yı geçer?** Her koordinat adımı, küresel $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) \approx 160$ özdeğer tavanı yerine kendi tek sütun eğriliğini ($L_j = \|\mathbf{a}_j\|_2^2 \approx 100$) kullanır ve ISTA'nın $12$–$25$ geçişine karşılık $4$–$6$ geçişte $10^{-8}$ düzeyine ulaşır.

<!--en:6e44ef82-->
::: {.slide title="Kavram Kontrolü: KKT, Simpleks İzdüşümü ve Proksimal Adım"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:e713842f-->
KKT ve proksimal kurallarını kullanarak şu üç hesabı yapın:

<!--en:1b806048-->
1. $\mathbf{y}_1 = (1.5, 2.0)$ ve $\mathbf{y}_2 = (0.3, 0.4)$ vektörleri $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$ birim diski üzerine izdüşürülür. Her biri için optimal $\mathbf{x}^\star$ noktası ve $\lambda^\star$ KKT çarpanı nedir?

<!--en:9426e669-->
2. $\mathbf{y} = (0.9, 0.5, -0.2)$ puan vektörünü $\Delta$ olasılık simpleksi üzerine izdüşürün: kaç koordinat sıfırın üzerinde kalır ($k$), $\tau$ eşiği nedir ve $\Pi_\Delta(\mathbf{y})$ nedir?

<!--en:66611403-->
3. $\lambda = 0.7$ ile $\mathrm{prox}_{\lambda|\cdot|}(z)$ yumuşak eşikleme operatörünü $z = 0.5$ ve $z = -2.0$ noktalarında hesaplayın.

<!--en:59d4060d-->
**Yanıtlar:** **(1)** $\|\mathbf{y}_1\|_2 = 2.5 > 1$ (etkin kısıt): $\lambda^\star = 2.5 - 1 = \mathbf{1.5}$ ve $\mathbf{x}^\star = \mathbf{y}_1 / 2.5 = \mathbf{(0.6, 0.8)}$. $\|\mathbf{y}_2\|_2 = 0.5 < 1$ (etkin olmayan kısıt): $\lambda^\star = \mathbf{0}$ ve $\mathbf{x}^\star = \mathbf{(0.3, 0.4)}$. **(2)** $\tau_k = (\sum_{j \le k} y_j - 1)/k$ aday eşikleri: $\tau_1 = -0.1 < 0.9$ (geçerli), $\tau_2 = (1.4 - 1)/2 = 0.2 < 0.5$ (geçerli), $\tau_3 = 0.2/3 \approx 0.067 \not< -0.2$ (geçersiz). Böylece $k = 2$, $\tau = \mathbf{0.2}$ ve $\Pi_\Delta(\mathbf{y}) = \mathbf{(0.7, 0.3, 0.0)}$ olur. **(3)** $z = 0.5$ noktasında $|0.5| \le 0.7$ ölü bölgeye düştüğünden $\mathrm{prox}_{0.7|\cdot|}(0.5) = \mathbf{0}$ olur. $z = -2.0$ noktasında $\mathrm{prox}_{0.7|\cdot|}(-2.0) = -(2.0 - 0.7) = \mathbf{-1.3}$ bulunur.

<!--en:c6788622-->
::: {.slide title="Özet: Kısıtlı Optimizasyon ve Operatörler"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:fc612d2e-->
| Problem / yöntem | Matematiksel koşul / güncelleme | Optimallik / hız garantisi | Derin öğrenme ve MÖ rolü |

<!--en:f2b24e1f-->
| **Eşitlik Lagrange** | $\nabla f(\mathbf{x}^\star) + \sum_j \nu_j^\star \nabla h_j(\mathbf{x}^\star) = \mathbf{0}$, $h_j = 0$ | LICQ altında gerekli; $\nu_j^\star = -\partial p^\star/\partial b_j$ | Hiperdüzlem izdüşümleri, normalleştirme kısıtları |

<!--en:5747d380-->
| **Eşitsizlik KKT** | Durağanlık, primal/dual olurluluk ($\lambda_i^\star \ge 0$), $\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ | Dışbükey problemlerde yeterli; Slater altında gerekli | Gradyan kırpma, SVM'ler, norm bütçeli düzenlileştirme |

<!--en:82ba748b-->
| **Öklid izdüşümü $\Pi_C$** | $(\mathbf{y} - \Pi_C(\mathbf{y}))^\top(\mathbf{x} - \Pi_C(\mathbf{y})) \le 0\;\forall\mathbf{x}\in C$ | Tek ve genişletmez ($\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\| \le \|\mathbf{x}-\mathbf{y}\|$) | PGD $\mathbf{x}_{k+1} = \Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k))$ en az GD kadar hızlı büzülür (aynı $\rho$) |

<!--en:950ef665-->
| **Simpleks izdüşümü** | $\sum_i x_i^\star = 1$ ile $x_i^\star = \max(y_i - \tau, 0)$ | Tam $O(n\log n)$ sırala-ve-eşikle | Tam sıfır elemanlı `sparsemax` dikkat ağırlıkları |

<!--en:4db68f42-->
| **Proksimal gradyan (ISTA)** | $\mathbf{w}_{k+1} = \mathrm{prox}_{\eta\psi}(\mathbf{w}_k - \eta\nabla s(\mathbf{w}_k))$ | Dışbükeyde $O(1/k)$, güçlü dışbükeyde doğrusal $(1-\mu/L)^k$ | $\mathrm{prox}_{\lambda\|\cdot\|_1}$ yumuşak eşiklemesi tam ağırlık seyrekliği yaratır |
