<!--en:9c9d630d-->
# Vektörler, Açılar ve İzdüşümler

<!--en:5bc50d68-->
Temel konular kısımları boyunca her girdiyi bir vektör olarak temsil ettik: bir görüntü piksel değerlerinden oluşan bir listeye, bir sözcük ise bir gömmeye dönüştü. Özünde makine öğrenmesi modelleri bu vektörler üzerinde üç geometrik işlem yürütür. İki gömmenin benzer olup olmadığını ölçtüğümüzde olduğu gibi onları *karşılaştırır*; bir hedef kümesine en iyi uyan öznitelik bileşimini aradığımızda olduğu gibi onlara *uyum sağlar*; bir sınıflandırıcı girdinin bir sınırın hangi tarafına düştüğüne karar verdiğinde olduğu gibi onları *ayırır*. İki boyutlu düzlemde bu işlemlerin her biri uzunluklar, açılar ve gölgelerden oluşan tanıdık bir resimdir. Oysa gerçek girdiler kimsenin çizemeyeceği yüzlerce veya binlerce boyutlu uzaylarda yaşar. Peki bu geometrik resimler orada da bir anlam taşır mı?

<!--en:7ee4d288-->
Tişörtleri pantolonlardan ayırt etmek somut bir test sunar. $28 \times 28$ boyutlu her bir Fashion-MNIST görüntüsü (:numref:`sec_fashion_mnist`), $784$ piksel yoğunluğundan oluşan bir listedir; dolayısıyla $\mathbb{R}^{784}$ uzayında bir noktadır. Düşünülebilecek en basit kuralı ele alalım: ortalama tişörtü ve ortalama pantolonu hesaplayın, ardından her yeni görüntüyü hangi ortalamaya daha yakınsa o sınıfa atayın. Düzlemde "daha yakın" olmak gözle kontrol edebileceğimiz bir şeydir; $\mathbb{R}^{784}$ uzayında ise görüntü başına tek bir nokta çarpımı gerektiren bir hesaba dönüşür. Bu iki sınıfa ait $2{,}000$ test görüntüsü üzerinde bu kural yaklaşık $92\%$ oranında doğru sonuç verir. Bu denli basit bir kuralın bu kadar iyi çalışması, iki nokta bulutunun birbirinden iyice ayrı durduğunu ve uzaklık gibi geometrik kavramların göremediğimiz uzaylarda bile anlamını koruduğunu gösterir.

<!--en:cbcdeee9-->
Düzlem geometrisini keyfi boyutlara taşıyan araç nokta çarpımıdır. Uzunluklar nokta çarpımlarının karekökleridir, bir vektörün bir diğeri üzerindeki gölgesi nokta çarpımlarının oranıdır ve iki vektör arasındaki açı doğrudan nokta çarpımları üzerinden tanımlanır. Bu geometriyi üç aşamada geliştireceğiz. İlk olarak bir vektör çiftini inceleyeceğiz: bir doğru üzerine izdüşümü, aralarındaki açıyı ve :numref:`sec_linear-algebra` içinde cebirsel olarak ispatlanan, burada ise bir dik üçgenden yeniden ispatlayacağımız Cauchy–Schwarz eşitsizliğini ele alacağız. İkinci olarak, bölümün geri kalanının dayandığı alt uzay dilini (germe, bağımsızlık, baz ve boyut) tanıtacak ve hesaplama aracımız olarak QR ayrışımını kullanarak en küçük kareler problemini bir izdüşüm olarak çözeceğiz. Üçüncü olarak bu fikirleri yüksek boyutlu görüntülere taşıyacak, $\mathbb{R}^d$ uzayında birbiriyle ilişkisiz vektörlerin ne kadar benzer olduğunu soracak ve doğrusal bir sınıflandırıcıyı bir hiperdüzlem olarak okuyacağız.

<!--en:0182e39c-->
Üç sonuç diğerlerinin arasından öne çıkar: bir izdüşümün artığının üzerine izdüşüm yaptığımız doğruya veya alt uzaya dik olması (izdüşümü en yakın nokta yapan tam olarak budur); açıların her boyutta iyi tanımlı kalmasını sağlayan Cauchy–Schwarz eşitsizliği; ve $\mathbb{R}^d$ içindeki rastgele doğrultular arasındaki kosinüsün tipik $1/\sqrt{d}$ ölçeği. Veri kümesini yüklemek dışında bu bölümdeki tüm kodlar saf NumPy kodudur ve tüm çerçevelerde birebir aynı şekilde çalışır.

<!--en:43823348-->
## Vektörler ve Geometrileri

<!--en:d7802703-->
### Noktalar ve Doğrultular

<!--en:cb61033d-->
Bir vektörü birbirini tamamlayan iki şekilde canlandırabiliriz. Bir *nokta* olarak bakıldığında $\mathbf{v} = (3, 2)$, *orijinin* $3$ birim sağındaki ve $2$ birim yukarısındaki konumu işaretler. Bu bakış açısı tüm bir veri kümesini noktalardan oluşan bir buluta çevirir; böylece tişörtleri pantolonlardan ayırmak gibi bir sınıflandırma görevini iki bulutu ayırmaya yönelik geometrik bir probleme dönüştürür. Bir *doğrultu* (veya yerdeğiştirme) olarak bakıldığında ise aynı vektör bize $3$ adım sağa ve $2$ adım yukarı gitmemizi söyler. Bir yerdeğiştirme herhangi bir yerden başlayabildiği için :numref:`fig_mdl-la-vectors` içindeki tüm paralel oklar aynı vektörü temsil eder.

<!--en:95cb6fca-->
![Bir vektörü okumanın iki yolu: $(x, y)$ koordinatlarına sahip bir *nokta* olarak (sol) veya herhangi bir yerden başlayabilen bir ok, yani bir *doğrultu* olarak; dolayısıyla gösterilen her ok aynı $(3, 2)$ vektörünü temsil eder (sağ).](../img/mdl-la-vectors.svg)

<!--en:6427ec43-->
Doğrultu bakış açısı vektör toplamasını anında anlaşılır kılar: :numref:`fig_mdl-la-vector-add` üzerinde gösterildiği gibi önce ilk oku, ardından onun ucundan başlayarak ikinci oku izleyin.

<!--en:32984767-->
![Uç uca eklemeyle görselleştirilen vektör toplama: ilk oku izleyin, ardından ilk okun bittiği yerden ikinci oku izleyin.](../img/mdl-la-vector-add.svg)

<!--en:5e069ed1-->
Çıkarma işlemi de aynı şekilde çalışır. $\mathbf{u} = \mathbf{v} + (\mathbf{u}-\mathbf{v})$ olduğundan, $\mathbf{u}-\mathbf{v}$ farkı bizi $\mathbf{v}$ noktasından $\mathbf{u}$ noktasına taşıyan yerdeğiştirme okundan ibarettir.

<!--en:63536ed4-->
Bu bölümdeki diğer her şey tek bir işlemden, :numref:`sec_linear-algebra` içinde tanıtılan *nokta çarpımından* filizlenir. $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ gibi iki vektör verildiğinde nokta çarpımı, karşılıklı elemanları çarpar ve sonuçları toplar:

<!--en:d4c9e49e-->
Nokta çarpımı simetrik ($\mathbf{u}^\top\mathbf{v} = \mathbf{v}^\top\mathbf{u}$) olduğundan, çoğu zaman onu $\mathbf{u}\cdot\mathbf{v}$ biçiminde yazarız: iki ok canlandırdığımızda noktayı, çarpım bir matris ifadesinin içinde yer aldığında ise devrik gösterimini kullanırız. $\mathbf{u} = (1, 3)$ ve $\mathbf{v} = (2, 1)$ için $\mathbf{u}\cdot\mathbf{v} = 2 + 3 = 5$ olur ve $\mathbf{u}$ vektörünün uzunluğunun karesi $\mathbf{u}\cdot\mathbf{u} = 1 + 9 = 10$ değerine eşittir.

<!--en:4f07e707-->
### Doğru Üzerine İzdüşüm

<!--en:fb98743b-->
Bir $\mathbf{v}$ vektörünün ne kadarı başka bir $\mathbf{w}$ vektörü doğrultusunu gösterir? Eşdeğer olarak, hangi $t\mathbf{w}$ skaler katı $\mathbf{v}$ vektörüne en yakın düşer? Bu, doğrusal cebirdeki en basit uyum sağlama problemidir: $\mathbf{v}$ vektörünü tek bir doğrultu kullanarak yaklaşıklar ve en iyi $t$ katsayısını ararız.

<!--en:7fb2c9c3-->
Bunu birkaç $t$ değeri deneyerek $\mathbf{v} = (1, 3)$ ve $\mathbf{w} = (2, 1)$ çiftimiz üzerinde sınayalım. $t = 1$ değerinde $\mathbf{v} - t\mathbf{w} = (-1, 2)$ hatasının uzunluk karesi $5$ olur. $t = 0.5$ değerinde hata $(0, 2.5)$ ve uzunluk karesi $6.25$ olur; $t = 1.5$ değerinde ise hata $(-2, 1.5)$ ve uzunluk karesi yine $6.25$ çıkar. Minimuma $t = 1$ noktasında ulaşılır ve bu değer en yakın nokta olarak $(2, 1)$ vektörünü verir. Geriye kalan hataya *artık* adını veririz. Burada artık $\mathbf{r} = (-1, 2)$ vektörüdür; $\mathbf{w}$ ile nokta çarpımına dikkat edin: $\mathbf{r}\cdot\mathbf{w} = -2 + 2 = 0$. En kısa hata doğruyla dik açı yaparak buluşur. Daha da iyisi, uzunluk kareleri bir dik üçgen bağıntısını sağlar: $\|\mathbf{v}\|^2 = 10$, en yakın noktanın uzunluk karesi $5$, artığın uzunluk karesi $5$ ve $10 = 5 + 5$.

<!--en:78ef8837-->
Bu örüntü her boyutta geçerlidir.

<!--en:f11f6e46-->
**Önerme (dik izdüşüm).** *$\mathbf{w} \neq \mathbf{0}$ olsun. $\mathbf{w}$ vektörünün $\mathbf{v}$ vektörüne en yakın skaler katı*

<!--en:b4cb8a0e-->
*vektörüdür ve $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v}$ artığı $\mathbf{r}\cdot\mathbf{w} = 0$ eşitliğini sağlar.*

<!--en:7392742b-->
**İspat.** Karesel hatayı $t$ değişkeninin bir fonksiyonu olarak minimize ederiz. $\mathbf{v} - t\mathbf{w}$ vektörünün kendisiyle nokta çarpımını açtığımızda $t$ cinsinden karesel bir ifade elde ederiz:

<!--en:ad464355-->
Baş katsayısı $\|\mathbf{w}\|^2$ pozitif olduğundan, $q(t)$ fonksiyonunun türevi $q'(t) = 2\|\mathbf{w}\|^2 t - 2\,\mathbf{v}\cdot\mathbf{w}$ sıfırlandığında, yani $t^\star = (\mathbf{v}\cdot\mathbf{w}) / (\mathbf{w}\cdot\mathbf{w})$ noktasında tek bir minimumu vardır. $t^\star$ değerini yerine koymak :eqref:`eq_mdl-projection` ifadesini verir. Artığı kontrol ettiğimizde $\mathbf{r}\cdot\mathbf{w} = \mathbf{v}\cdot\mathbf{w} - t^\star\,\mathbf{w}\cdot\mathbf{w} = 0$ buluruz. $\blacksquare$

<!--en:64f6be81-->
Örneğimizde $q(t) = 5t^2 - 10t + 10$ fonksiyonu minimum değeri olan $5$ sayısına $t^\star = 5/5 = 1$ noktasında ulaşarak deneme değerlerimizi doğrular. $\operatorname{proj}_{\mathbf{w}}\mathbf{v}$ vektörüne $\mathbf{v}$ vektörünün $\mathbf{w}$ üzerine *izdüşümü* veya *gölgesi* deriz. İzdüşüm $\mathbf{v}$ vektörünün $\mathbf{w}$ ile hizalı kısmını yakalarken, artık ona dik açılı kısmı yakalar. Neden $\mathbf{w} \neq \mathbf{0}$ koşulunu koyduğumuza dikkat edin: sıfır vektörü bir doğrultu tanımlamaz ve $\mathbf{w} = \mathbf{0}$ almak sıfıra bölmeye yol açar.

<!--en:3c8c7e7e-->
Uzunluk karelerinin temiz biçimde toplanmasının nedeni tam olarak bu dik açıdır. İki $\mathbf{a}$ ve $\mathbf{b}$ vektörü $\mathbf{a}\cdot\mathbf{b} = 0$ olduğunda birbirine *diktir*. Toplamlarının uzunluk karesini açtığımızda *Pisagor teoremini* elde ederiz:

<!--en:17fcc80b-->
Her boyutta dik bileşenlerin uzunluk kareleri çapraz terim olmaksızın toplanır. Bunu $\mathbf{v} = \operatorname{proj}_{\mathbf{w}}\mathbf{v} + \mathbf{r}$ ayrışımına uyguladığımızda $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$ elde edilir; bu da örneğimizdeki $10 = 5 + 5$ eşitliğidir.

<!--en:6bd8ab0a-->
Gölgenin $\mathbf{w}$ ile aynı yönü mü yoksa zıt yönü mü gösterdiğini belirten bir işaretle birlikte gölge uzunluğuna da ihtiyacımız olacak. $t^\star$ katsayısını $\|\mathbf{w}\|$ ile çarpmak bu *işaretli uzunluğu* verir:

<!--en:e2b6348d-->
Örneğimizde bu değer $(2, 1)$ vektörünün uzunluğu olan $5/\sqrt{5} = \sqrt{5}$ sayısına eşittir. Bu işaretli uzunluk, bölümün sonunda bir noktadan bir hiperdüzleme olan işaretli uzaklık olarak yeniden karşımıza çıkacaktır. :numref:`fig_mdl-la-projection` bu geometrinin tamamını görselleştirir.

<!--en:68c6ab69-->
![(a) $\mathbf{v}=(1, 3)$ vektörünün $\mathbf{w}=(2, 1)$ üzerine izdüşümü (gölgesi) $(2, 1)$ vektörüdür; $(-1, 2)$ artığı $\mathbf{w}$ ile dik açıyla buluşur, dolayısıyla $\|\mathbf{v}\|^2 = 10 = 5 + 5$ olur. (b) Cauchy–Schwarz eşitlik durumu: $\mathbf{v}$ ile $\mathbf{w}$ eşdoğrultuludur ve artık sıfırlanır.](../img/mdl-la-projection.svg)

<!--en:5157fe18-->
### Cauchy–Schwarz ve Açı

<!--en:5034ed7d-->
$784$ boyutta açıölçer yoktur. Yine de "iki görüntü arasındaki açı" bir anlam taşıyabilir mi? Şaşırtıcı biçimde yanıt çok daha basit bir sorudan gelir: bir vektörün gölgesi kendisinden daha uzun olabilir mi? :numref:`fig_mdl-la-projection` içindeki (a) paneli hayır der; çünkü gölge, hipotenüsü $\mathbf{v}$ olan bir dik üçgenin dik kenarıdır. Pisagor teoremi bu resmi her boyutta işleyen bir ispata dönüştürür.

<!--en:20fd32c9-->
**Önerme (Cauchy–Schwarz).** *Tüm $\mathbf{v}, \mathbf{w}$ vektörleri için,*

<!--en:c2873e0f-->
*eşitsizliği sağlanır ve eşitlik ancak ve ancak $\mathbf{v}$ ile $\mathbf{w}$ eşdoğrultuluysa (biri diğerinin skaler katıysa) geçerlidir.*

<!--en:9c1f295e-->
**İspat.** $\mathbf{w} = \mathbf{0}$ ise her iki taraf da sıfırlanır ve vektörler eşdoğrultuludur. Aksi durumda $\mathbf{v}$ vektörünü $\mathbf{w}$ üzerindeki izdüşümüne ve ona dik olan $\mathbf{r}$ artığına ayıralım. :eqref:`eq_mdl-pythagoras` ile verilen Pisagor teoremi uyarınca,

<!--en:cd096625-->
Her iki tarafı $\|\mathbf{w}\|^2$ ile çarpıp karekök almak eşitsizliği verir. Eşitlik tam olarak $\mathbf{r} = \mathbf{0}$ olduğunda, yani $\mathbf{v} = t^\star\mathbf{w}$ iken sağlanır. Tersine, $\mathbf{v} = t\mathbf{w}$ ise $|\mathbf{v}\cdot\mathbf{w}| = |t|\,\|\mathbf{w}\|^2 = \|\mathbf{v}\|\,\|\mathbf{w}\|$ olur. $\blacksquare$

<!--en:fa7a1120-->
Yalın bir ifadeyle, bir vektörün gölgesi hiçbir zaman kendisinden uzun olamaz ve vektörün uzunluğuna ancak artıkta hiçbir şey kalmadığında eşit olur. :numref:`sec_linear-algebra` Cauchy–Schwarz eşitsizliğini cebirsel olarak ispatlamıştı; burada ise eşitsizlik doğrudan :numref:`fig_mdl-la-projection` içindeki (a) panelinden çıkar, (b) paneli de eşitlik durumunu gösterir.

<!--en:ad1703e5-->
Artık her boyutta açıyı tanımlayabiliriz. Düzlemde kosinüs teoremi $\mathbf{v}\cdot\mathbf{w} = \|\mathbf{v}\|\|\mathbf{w}\|\cos\theta$ eşitliğini verir (:numref:`sec_linear-algebra`). $\mathbb{R}^d$ uzayında ölçebileceğimiz fiziksel bir üçgen olmadığından bu özdeşliği bir tanıma dönüştürürüz. Sıfırdan farklı $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$ vektörleri arasındaki *açı*,

<!--en:6d39c8db-->
$\arccos$ yalnızca $[-1, 1]$ aralığında tanımlı olduğundan, bu formül ancak oranın bu aralığa düşmesi hâlinde anlamlıdır; Cauchy–Schwarz eşitsizliği de bunun her zaman sağlandığını garanti eder. Böylece açı her boyutta iyi tanımlıdır ve düzlemsel nokta çarpımı formülü doğrudan bir sonuç olarak her yerde geçerli kalır:

<!--en:e027dd9b-->
Cauchy–Schwarz eşitsizliğinin iki eşitlik durumu $\theta = 0$ (aynı yönü gösteren vektörler) ve $\theta = \pi$ (zıt yönleri gösteren vektörler) değerlerine karşılık gelir.

<!--en:fd46839c-->
Doğal bir itiraz akla gelir: bu cebirsel tanım, bir açıölçerin fiilen ölçeceği açıyla uyuşur mu? Evet, uyuşur. Herhangi iki vektör tek bir düzlemin (veya eşdoğrultuluysalar bir doğrunun) içinde yer alır ve o düzlemin içinde sıradan geometri geçerlidir. İzdüşüm bize o düzlem için dik koordinatlar verir: $\mathbf{q}_1 = \mathbf{w}/\|\mathbf{w}\|$ ve $\mathbf{r} \neq \mathbf{0}$ olmak koşuluyla $\mathbf{q}_2 = \mathbf{r}/\|\mathbf{r}\|$ tanımlayalım. Bu iki vektör birim uzunluktadır ve birbirine diktir; dolayısıyla doğrusal birleşimlerinin nokta çarpımları tıpkı $\mathbb{R}^2$ içindeki nokta çarpımları gibi davranır. Bu koordinat sisteminde $\mathbf{w} = (\|\mathbf{w}\|, 0)$ ve $\mathbf{v} = (\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|,\ \|\mathbf{r}\|)$ olur. Bir açıölçerin bu iki düzlemsel ok arasında ölçtüğü açının kosinüsü $(\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|)/\|\mathbf{v}\|$ değeridir ve :eqref:`eq_mdl-angle_formula` ile birebir örtüşür. Üzerinde çalıştığımız $\mathbf{v} = (1, 3)$ ve $\mathbf{w} = (2, 1)$ çifti için $\cos\theta = 5/(\sqrt{10}\sqrt{5}) = 1/\sqrt{2}$, dolayısıyla $\theta = 45^\circ$ buluruz.

<!--en:c37d00ee-->
Sıfırdan farklı vektörler için diklik $\theta = \pi/2$ anlamına gelir. Dikliği $\mathbf{v}\cdot\mathbf{w} = 0$ üzerinden tanımlamanın sıfır vektörünü de kapsamak gibi küçük bir kolaylığı vardır: kendisi için bir açı tanımlanmamış olsa bile sıfır vektörü her vektöre diktir.

<!--en:5ee71a04-->
:eqref:`eq_mdl-angle_formula` bağıntısını koda dökmek yalnızca iki satır alır, ancak dikkat etmeye değer pratik bir güvenlik önlemi içerir. Bunu hem çalıştığımız çift üzerinde hem de gerçek kosinüsü $1$ ve gerçek açısı $0$ olan, özellikle tuzaklı seçilmiş eşdoğrultulu $\mathbf{v} = (10^8 + 1, 3, 7)$ ve $3\mathbf{v}$ çifti üzerinde sınayalım. Eşdoğrultulu çift için ham kosinüs eksi $1$ değerini ve kırpılmamış `arccos` çıktısını da yazdırıyoruz.

<!--en:3f9251d9-->
İlk sayı $0.785 = \pi/4$ değeridir ve çalıştığımız çiftin $45^\circ$ açısıyla örtüşür. Kalan üç değer `np.clip` kullanımının neden vazgeçilmez olduğunu gösterir. Tam aritmetikte Cauchy–Schwarz oranı $[-1, 1]$ içinde tutar. Kayan nokta aritmetiğinde ise yuvarlama hatası oranı son basamakta bir birim kadar sınırın dışına itebilir: burada eşdoğrultulu çift $1 + 2.2 \times 10^{-16}$ üreterek `np.arccos` fonksiyonunun `nan` döndürmesine yol açar. Değeri $[-1, 1]$ aralığına kırpmak doğru yanıt olan $0$ sonucunu geri kazandırır.

<!--en:7e89e81d-->
Cauchy–Schwarz eşitsizliği aynı zamanda bir toplamın uzunluğunun hiçbir zaman uzunlukların toplamını aşmadığını da gösterir. $\|\mathbf{v} + \mathbf{w}\|^2$ ifadesini açıp $2\,\mathbf{v}\cdot\mathbf{w}$ çapraz terimini :eqref:`eq_mdl-cauchy-schwarz` yardımıyla $2\,\|\mathbf{v}\|\|\mathbf{w}\|$ ile sınırlamak, tıpkı :numref:`sec_linear-algebra` içinde olduğu gibi $\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$ *üçgen eşitsizliğini* verir.

<!--en:1b1046c8-->
## Alt Uzaylar ve En Küçük Kareler

<!--en:d3495f0e-->
### Germe, Bazlar ve Alt Uzaylar

<!--en:419d5f9e-->
Bir büyüklüğü $t = 0, 1, 2$ anlarında üç kez ölçtüğümüzü ve verilerimize en iyi $C + Dt$ doğrusunu uydurmak istediğimizi varsayalım. Ölçümleri bir $\mathbf{y} \in \mathbb{R}^3$ vektöründe üst üste dizelim, zamanları $\mathbf{t} = (0, 1, 2)$ içinde toplayalım ve $\mathbf{1} = (1, 1, 1)$ olsun. Doğruyu bu üç zaman noktasında değerlendirmek $C\mathbf{1} + D\mathbf{t}$ vektörünü üretir. En iyi doğruyu bulmak, bu nedenle $\mathbf{y}$ vektörüne en yakın düşen $C\mathbf{1} + D\mathbf{t}$ biçimindeki vektörü bulmak demektir. $C$ ve $D$ tüm gerçel sayılar üzerinde değiştikçe bu aday vektörler $\mathbb{R}^3$ içinde orijinden geçen bir düzlem tarar. Bir doğru üzerine izdüşüm tek bir doğrultuyu ele almıştı; düzlemleri ve onların yüksek boyutlu karşılıklarını ele alabilmek için küçük bir standart terimler kümesine ihtiyacımız vardır. Germe, bazlar ve alt uzaylara aşina olan okurlar, doğru uydurma işlemini tamamladığımız bir sonraki alt bölüme doğrudan geçebilirler.

<!--en:bef40482-->
$a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ biçimindeki ağırlıklı bir toplama $\mathbf{v}_1, \ldots, \mathbf{v}_k$ vektörlerinin *doğrusal birleşimi* denir. Bu tür tüm birleşimlerin oluşturduğu kümeye ise onların *germesi* (span) adı verilir:

<!--en:a9e21417-->
$\mathbb{R}^2$ uzayında (:numref:`fig_mdl-la-span`), sıfırdan farklı tek bir vektörün germesi kendi doğrultusu boyunca orijinden geçen doğrudur; orijinden geçen ortak bir doğru üzerinde bulunmayan iki vektörün germesi ise tüm düzlemdir. Doğru uydurma problemimizde tüm aday uyumların kümesi $\operatorname{span}(\mathbf{1}, \mathbf{t})$ germesidir.

<!--en:e12cb16d-->
![Sol: sıfırdan farklı tek bir $\mathbf{v}$ vektörünün germesi, tüm skaler katlarının kümesidir; orijinden geçen bir doğru ve dolayısıyla tek boyutlu bir alt uzay oluşturur. Sağ: orijinden geçen ortak bir doğru üzerinde bulunmayan iki vektör tüm düzlemi gerer; kesikli paralelkenar $\mathbf{x}$ vektörünü $2\mathbf{u} + \mathbf{w}$ olarak ayrıştırır ve $\mathbf{u}$ ile $\mathbf{w}$ doğrusal bağımsız olduğundan koordinatlar tektir.](../img/mdl-la-span.svg)

<!--en:b5eefee7-->
Bir germenin toplama ve skalerle çarpma altında her zaman kapalı olduğuna dikkat edin: iki doğrusal birleşimi toplamak veya birini gerçel bir sayıyla ölçeklemek yine bir doğrusal birleşim üretir. Bu iki kapalılık özelliğini sağlayan boş olmayan her vektör kümesine *alt uzay* denir. Her alt uzay $\mathbf{0}$ sıfır vektörünü içermek zorundadır (herhangi bir elemanı $0$ ile çarpmak yeterlidir); bu da orijinden geçmeyen bir doğrunun veya düzlemin alt uzay olmadığı anlamına gelir. $\mathbb{R}^2$ içindeki tek alt uzaylar yalnızca orijinin kendisi, orijinden geçen doğrular ve $\mathbb{R}^2$ uzayının tamamıdır; $\mathbb{R}^3$ uzayında listeye orijinden geçen düzlemler de eklenir.

<!--en:db1a9cbc-->
Bir alt uzayı geren bir vektör listesi fazlalık içerebilir. Vektörlerden biri zaten diğerlerinin germesinde yer alıyorsa, germeyi daraltmadan onu listeden çıkarabiliriz. Böyle bir fazlalık bulunmadığında, yani $\mathbf{0}$ vektörüne eşit olan tek $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ doğrusal birleşimi her $a_i = 0$ seçimini gerektiren aşikâr birleşim olduğunda, vektör listesi *doğrusal bağımsızdır*. $\mathbf{1}$ ve $\mathbf{t}$ vektörlerimiz doğrusal bağımsızdır: $a_1\mathbf{1} + a_2\mathbf{t} = (a_1,\, a_1 + a_2,\, a_1 + 2a_2)$ yalnızca $a_1 = a_2 = 0$ olduğunda sıfırlanır.

<!--en:67c38f91-->
Bir alt uzayın *bazı*, o alt uzayı geren doğrusal bağımsız bir vektör listesidir. Tanıdık $\mathbf{e}_1 = (1, 0)$ ve $\mathbf{e}_2 = (0, 1)$ vektörleri $\mathbb{R}^2$ uzayının *standart bazını* oluşturur; bununla birlikte :numref:`fig_mdl-la-span` içindeki eğik çift de aynı ölçüde geçerli bir bazdır. Doğrusal cebirin temel bir teoremi (burada ispatsız kullanıyoruz), belirli bir alt uzayın her bazının aynı sayıda vektör içerdiğini söyler; bu ortak sayıya alt uzayın *boyutu* denir. Bu sonuç, "$d$ boyutlu uzay" ifadesindeki $d$ harfine net bir anlam kazandırır: $\mathbf{e}_1, \ldots, \mathbf{e}_d$ bir baz olduğundan $\mathbb{R}^d$ uzayının boyutu $d$ olur. Benzer şekilde, aday doğru uyumlarımız $\mathbb{R}^3$ içinde iki boyutlu bir alt uzay oluşturur.

<!--en:317ca8f8-->
Bir alt uzaydaki her noktaya biricik koordinatlar kazandıran şey doğrusal bağımsızlıktır. $\mathbf{v}_1, \ldots, \mathbf{v}_k$ bir $S$ alt uzayının bazıysa, her $\mathbf{x} \in S$ vektörü $\mathbf{x} = a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ biçiminde yalnızca tek bir yolla yazılabilir. Baz $S$ alt uzayını gerdiği için en az bir gösterim vardır. $a_i$ ve $b_i$ katsayılarıyla iki farklı gösterim olsaydı, bunları birbirinden çıkarmak $\sum_i (a_i - b_i)\,\mathbf{v}_i = \mathbf{0}$ eşitliğini verirdi ve doğrusal bağımsızlık her $i$ için $a_i = b_i$ olmasını zorunlu kılardı.

<!--en:ad2b1e90-->
Bir bazı sabitlediğimizde $k$ boyutlu bir alt uzay tıpkı $\mathbb{R}^k$ gibi davranır: her nokta $(a_1, \ldots, a_k)$ katsayı demetiyle biricik biçimde adlandırılır. Doğru uydurma problemimizde bu koordinatlar yalnızca $C$ kesim noktası ve $D$ eğimidir.

<!--en:629b53ef-->
### Alt Uzay Üzerine İzdüşüm

<!--en:381ab7b6-->
Somut $\mathbf{y} = (6, 0, 0)$ ölçümleriyle doğru uydurma problemine geri dönelim. $\operatorname{span}(\mathbf{1}, \mathbf{t})$ düzleminde $\mathbf{y}$ vektörüne en yakın olan $C\mathbf{1} + D\mathbf{t}$ noktasını arıyoruz. Tek bir doğru üzerine izdüşüm yaptığımızda en yakın nokta o doğruya dik bir artık bırakmıştı. Bir düzlem üzerine izdüşüm yapmak da tüm düzleme, dolayısıyla hem $\mathbf{1}$ hem de $\mathbf{t}$ vektörüne dik bir artık bırakmalıdır (bunu birazdan ispatlayacağız). Her iki nokta çarpımını sıfıra eşitlemek iki bilinmeyenli iki doğrusal denklem verir:

<!--en:223d0bdd-->
Birinci denklemi ikinciden çıkardığımızda $2D = -6$, buradan da $D = -3$ ve $C = 5$ elde edilir. En iyi uyum sağlayan doğru $5 - 3t$ olur. $t = 0, 1, 2$ anlarındaki tahmin değerleri $(5, 2, -1)$ vektörüdür ve geriye $\mathbf{r} = \mathbf{y} - (5, 2, -1) = (1, -2, 1)$ artığını bırakır. Her iki diklik kontrolü de sağlanır: $\mathbf{r}\cdot\mathbf{1} = 1 - 2 + 1 = 0$ ve $\mathbf{r}\cdot\mathbf{t} = 0 - 2 + 2 = 0$. Pisagor teoremi yine $\mathbf{y}$ vektörünün uzunluk karesini temiz biçimde ikiye ayırır: $36 = 30 + 6$. Karşılaştırmak gerekirse, $\mathbf{y}$ vektörünü yalnızca $\mathbf{1}$ üzerine izdüşürmek $\mathbf{y}\cdot\mathbf{1}/\mathbf{1}\cdot\mathbf{1} = 2$ sabit uyumunu (örneklem ortalamasını) verir ve bunun $(4, -2, -2)$ artığının uzunluk karesi $24$ olur. $\mathbf{t}$ boyunca bir eğime izin vermek karesel hatayı $24$ değerinden $6$ değerine indirir. :numref:`fig_mdl-la-least-squares` bu izdüşümü $\mathbb{R}^3$ içinde gösterir.

<!--en:5881c1fd-->
![İzdüşüm olarak en küçük kareler: $\mathbf{y}=(6, 0, 0)$ ölçümleri $C\mathbf{1}+D\mathbf{t}$ aday doğrular düzleminin dışında yer alır; düzlemdeki en yakın nokta $(5, 2, -1)$ ($5-3t$ doğrusu) olup $(1, -2, 1)$ artığı hem $\mathbf{1}$ hem de $\mathbf{t}$ vektörüne diktir.](../img/mdl-la-least-squares.svg)

<!--en:806b6db2-->
Genel sonucu temiz biçimde ifade edip ispatlamak için vektörleri birbirine dik ve birim uzunlukta olan bir baz seçmek işimizi kolaylaştırır. Bir $S \subseteq \mathbb{R}^n$ alt uzayının $\mathbf{q}_1, \ldots, \mathbf{q}_k$ bazı, her vektör $\|\mathbf{q}_i\| = 1$ koşulunu ve farklı vektörler $\mathbf{q}_i\cdot\mathbf{q}_j = 0$ koşulunu sağladığında *ortonormaldir*. Sonlu her geren listenin böyle bir bazı vardır: :numref:`subsec_mdl-gram-schmidt` bir doğru üzerine izdüşümden başka hiçbir araç kullanmadan böyle bir baz inşa eder. Bu baz vektörlerini $n \times k$ boyutlu bir $\mathbf{Q}$ matrisinin sütunları olarak yerleştirirsek, $\mathbf{Q}^\top\mathbf{Q}$ çarpımının $(i, j)$ elemanı $\mathbf{q}_i\cdot\mathbf{q}_j$ olduğundan ortonormallik $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$ gibi derli toplu bir biçim alır. Bu bölüm boyunca $\mathbf{Q}$ harfini sütunları ortonormal olan matrislere ayırıyoruz. Aşağıdaki önerme, bölümün geri kalanının en çok başvurduğu temel sonuçtur.

<!--en:1065ae07-->
**Önerme (bir alt uzay üzerine izdüşüm).** *$\mathbf{Q}$ matrisinin $S$ alt uzayını geren ortonormal sütunları olsun ve $\mathbf{P} =
\mathbf{Q}\mathbf{Q}^\top$ tanımlansın. Bu durumda her $\mathbf{x} \in \mathbb{R}^n$ için:*
(i) *$\mathbf{P}\mathbf{x} \in S$ sağlanır ve $\mathbf{x} -
\mathbf{P}\mathbf{x}$ artığı $S$ içindeki her vektöre diktir;*
(ii) *$\mathbf{P}\mathbf{x}$, $S$ alt uzayının $\mathbf{x}$ vektörüne en yakın biricik noktasıdır;*
(iii) *$\mathbf{P}^2 = \mathbf{P}$ ve $\mathbf{P}^\top = \mathbf{P}$ eşitlikleri geçerlidir.*

<!--en:ac543032-->
**İspat.** (i) için, $\mathbf{P}\mathbf{x} = \mathbf{Q}(\mathbf{Q}^\top\mathbf{x})$ ifadesi $\mathbf{Q}$ sütunlarının bir doğrusal birleşimi olduğundan $S$ içinde yer alır. Artığı soldan $\mathbf{Q}^\top$ ile çarpmak şu sonucu verir:

<!--en:0d321c20-->
Dolayısıyla artık her bir $\mathbf{q}_i$ sütununa ve böylece bunların her doğrusal birleşimine diktir. (ii) için herhangi bir $\mathbf{s} \in S$ alalım ve $\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{P}\mathbf{x}) + (\mathbf{P}\mathbf{x} - \mathbf{s})$ yazalım. $\mathbf{P}\mathbf{x} - \mathbf{s}$ farkı $S$ içinde yer alırken $\mathbf{x} - \mathbf{P}\mathbf{x}$ artığı $S$ alt uzayına dik olduğundan, :eqref:`eq_mdl-pythagoras` ile verilen Pisagor teoremi şu bağıntıyı verir:

<!--en:70de726d-->
Burada eşitlik yalnızca $\mathbf{s} = \mathbf{P}\mathbf{x}$ olduğunda sağlanır. (iii) için, $\mathbf{P}^2 = \mathbf{Q}(\mathbf{Q}^\top\mathbf{Q})\mathbf{Q}^\top =
\mathbf{Q}\mathbf{Q}^\top = \mathbf{P}$ ve $\mathbf{P}^\top = (\mathbf{Q}^\top)^\top\mathbf{Q}^\top = \mathbf{P}$ olur. $\blacksquare$

<!--en:bbf24b27-->
Tersine, (i) şıkkındaki diklik koşulu en yakın noktayı biricik biçimde belirler. Bir $\mathbf{s} \in S$ noktası $S$ alt uzayına dik bir $\mathbf{x} - \mathbf{s}$ artığı bırakıyorsa, $\mathbf{P}\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{s}) - (\mathbf{x} - \mathbf{P}\mathbf{x})$ farkı hem $S$ içindedir hem de $S$ alt uzayına diktir; dolayısıyla kendisine diktir ve bu da $\mathbf{s} = \mathbf{P}\mathbf{x}$ olmasını zorunlu kılar. Doğru uydurma problemimizdeki iki diklik denklemini çözmenin en yakın noktayı üretmesinin garanti olması tam olarak bu yüzdendir.

<!--en:6b0a66d2-->
(iii) özelliğinin her iki yarısının da açık bir geometrik anlamı vardır. $\mathbf{P}^2 = \mathbf{P}$ özdeşliği, ilk izdüşüm zaten $S$ içine düştüğü için ikinci kez izdüşüm yapmanın hiçbir şeyi değiştirmediğini söyler. $\mathbf{P}^\top = \mathbf{P}$ simetrisi ise izdüşümü *dik* kılan özelliktir. Simetrik olmadan $\mathbf{P}^2 = \mathbf{P}$ koşulunu sağlayan bir matris *eğik* bir izdüşüm operatörüdür: vektörleri eğik bir doğrultu boyunca kendi sütun uzayına gönderir ve genellikle en yakın noktayı ıskalar (:exref:`ex_mdl-geometry-linear-algebraic-ops-projectors`). Tek boyutlu $k = 1$ durumunda tek birim sütunu $\mathbf{q} = \mathbf{w}/\|\mathbf{w}\|$ seçmek, $\mathbf{P} = \mathbf{q}\mathbf{q}^\top$ matrisini doğrudan daha önceki :eqref:`eq_mdl-projection` doğru izdüşümümüze indirger.

<!--en:b116e9c4-->
Doğru uydurma hesabımız, doğrusal regresyonun kalbindeki optimizasyon problemi olan *en küçük karelerin* bir örneğidir. Satırları örnekler, sütunları öznitelikler olan bir $\mathbf{A}$ veri matrisi ve hedeflerden oluşan bir $\mathbf{y}$ vektörü verilsin. En küçük kareler, karesel hatayı minimize eden $\mathbf{x}$ katsayı vektörünü arar:

<!--en:2ea316d1-->
$\mathbf{x}$ tüm katsayı vektörleri üzerinde değiştikçe $\mathbf{A}\mathbf{x}$ çarpımı, $\mathbf{A}$ sütunlarının germesini, yani $\operatorname{col}(\mathbf{A})$ *sütun uzayını* tarar. Dolayısıyla en küçük kareler, $\operatorname{col}(\mathbf{A})$ içinde $\mathbf{y}$ vektörüne en yakın noktayı sorar. İzdüşüm önermemiz uyarınca bu nokta, $\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}$ artığı $\mathbf{A}$ matrisinin her sütununa dik olan noktadır. Bu diklik koşulunu $\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0}$ biçiminde yazmak *normal denklemleri* üretir:

<!--en:24a0a268-->
Bunlar elle çözdüğümüz $2 \times 2$ sistemin matris biçimidir: doğru uydurma probleminde $\mathbf{A} = [\mathbf{1}\ \mathbf{t}]$ seçimi $\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}3&3\\3&5\end{smallmatrix}\right)$ ve $\mathbf{A}^\top\mathbf{y} = (6, 0)$ verir. $\mathbf{A}$ sütunları doğrusal bağımsız olduğunda $\mathbf{A}^\top\mathbf{A}$ tersinirdir ve en uygun $\hat{\mathbf{x}}$ katsayıları tektir. Sütunlar doğrusal bağımlı olduğunda bile uyum sağlanan $\mathbf{A}\hat{\mathbf{x}}$ vektörü $\operatorname{col}(\mathbf{A})$ içindeki en yakın nokta olmayı sürdürdüğü için biricik kalır; ancak birden fazla $\hat{\mathbf{x}}$ katsayı vektörü onu üretebilir.

<!--en:e863250c-->
Kodda $5 - 3t$ uyumunu hesaplamak için bu nedenle iki yolumuz vardır: doğrudan normal denklemleri çözmek veya $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ kullanarak izdüşüm yapmak. $\mathbf{Q}$ matrisini elde etmek için bağımsız sütunlu bir matrisin sütun uzayına ortonormal bir baz kuran `np.linalg.qr` fonksiyonunu çağırırız (bir sonraki alt bölümde bunu elle de inşa edeceğiz).

<!--en:9b7ccddf-->
Her iki yol da elle yaptığımız hesabı geri verir: $C = 5$ ve $D = -3$ katsayıları, $(5, 2, -1)$ izdüşüm değerleri ve $(1, -2, 1)$ artığı. İkinci satırdaki iki kontrol normu kayan nokta yuvarlama hatasına kadar sıfırlanarak $\mathbf{P}^2 = \mathbf{P}$ ve $\mathbf{Q}^\top\mathbf{r} = \mathbf{0}$ eşitliklerini doğrular.

<!--en:f30c7218-->
Bunun gibi küçük ve iyi huylu bir problemde iki yöntem tamamen uyuşur. Ancak $\mathbf{A}$ sütunları neredeyse bağımlı olduğunda $\mathbf{A}^\top\mathbf{A}$ çarpımını oluşturmak problemin yuvarlama hatalarına duyarlılığını ölçen koşul sayısının karesini alır (bunu :numref:`subsec_mdl-condition-number` içinde göstereceğiz). Bu nedenle üretim ortamındaki en küçük kareler çözücüleri normal denklemlerden kaçınır ve bunun yerine sütun uzayının ortonormal bir bazıyla çalışır.

<!--en:1e921c1c-->
### Gram–Schmidt ve QR

<!--en:96f1ccae-->
Ortonormal bir bazı fiilen nasıl inşa ederiz? Tekrarlı izdüşümle. Doğrusal bağımsız iki vektör verildiğinde birincinin doğrultusunu koruyun ve ikinciden birincinin doğrultusu üzerindeki gölgesini çıkarın. İzdüşüm önermemiz gereğince geriye kalan kısım ilk vektöre diktir.

<!--en:792335e2-->
Bunu $\mathbf{a}_1 = (3, 4)$ ve $\mathbf{a}_2 = (1, 0)$ üzerinde uygulayalım. $\mathbf{a}_1$ vektörünü normalleştirmek $\mathbf{q}_1 = \mathbf{a}_1/5 = (0.6, 0.8)$ verir. $\mathbf{a}_2$ vektörünün $\mathbf{q}_1$ üzerindeki gölgesi $(\mathbf{q}_1\cdot\mathbf{a}_2)\,\mathbf{q}_1 = 0.6\,(0.6, 0.8) = (0.36, 0.48)$ olur. Bunu çıkardığımızda geriye $(1, 0) - (0.36, 0.48) = (0.64, -0.48)$ kalır; bu, uzunluğu $0.8$ olan ve gerçekten de $\mathbf{q}_1$ vektörüne dik ($0.384 - 0.384 = 0$) bir vektördür. Bu kalanı normalleştirmek $\mathbf{q}_2 = (0.8, -0.6)$ vektörünü verir. Adımları tersten okumak başlangıçtaki her vektörü yeni ortonormal baz cinsinden yazar:

<!--en:c1400eeb-->
Matris gösteriminde bu ifade $\mathbf{A} = \mathbf{Q}\mathbf{R}$ biçimindedir; burada $\mathbf{A} = [\mathbf{a}_1\ \mathbf{a}_2]$, $\mathbf{Q} = [\mathbf{q}_1\ \mathbf{q}_2]$ ve $\mathbf{q}_i\cdot\mathbf{a}_j$ nokta çarpımlarını toplayan $\mathbf{R} = \left(\begin{smallmatrix}5&0.6\\0&0.8\end{smallmatrix}\right)$ matrisidir. $\mathbf{R}$ matrisinin neden üst üçgensel olduğuna dikkat edin: kuruluşu gereği her $\mathbf{a}_j$ yalnızca $\mathbf{q}_1, \ldots, \mathbf{q}_j$ vektörlerine bağlıdır.

<!--en:bf691021-->
Bu fikri doğrusal bağımsız herhangi bir $\mathbf{a}_1, \ldots, \mathbf{a}_k$ listesine genişletmek *Gram–Schmidt sürecini* verir. Vektörleri sırayla işleriz: her $\mathbf{a}_j$ için daha önce inşa edilmiş $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ birim vektörleri üzerindeki :eqref:`eq_mdl-projection` izdüşümlerini çıkarır ve kalanı normalleştirerek $\mathbf{q}_j$ vektörünü elde ederiz. Sonuç, hem $\operatorname{span}(\mathbf{a}_1, \ldots, \mathbf{a}_k)$ için ortonormal bir baz hem de $\mathbf{Q}$ matrisinin ortonormal sütunlara, $\mathbf{R}$ matrisinin ise pozitif köşegen elemanlı üst üçgensel yapıya sahip olduğu $\mathbf{A} = \mathbf{Q}\mathbf{R}$ *QR ayrışımıdır*. Ayrışım için doğrusal bağımsızlık şarttır; çünkü kendisinden önceki vektörlerin germesinde zaten yer alan bir vektör, normalleştirilemeyen bir sıfır kalanı bırakır. Yalnızca germenin ortonormal bir bazını istiyorsak sıfır kalanı bırakan herhangi bir vektörü atlayıp devam edebiliriz. Böylece sonlu her geren liste ortonormal bir baz verir ve bu da daha önce dayandığımız varlık iddiasını doğrular.

<!--en:9979f561-->
Sayısal kütüphaneler QR ayrışımını kayan nokta aritmetiğinde çok daha iyi davranan, yansımalara dayalı farklı bir algoritmayla hesaplar. Çıktısı Gram–Schmidt ile yalnızca işaret farkına kadar örtüşür: $\mathbf{Q}$ matrisinin bir sütununu $\mathbf{R}$ matrisinin karşılık gelen satırıyla birlikte eksiyle çarpmak $\mathbf{Q}\mathbf{R}$ çarpımını değiştirmez. $\mathbf{A}$ bağımsız sütunlara sahip olduğunda tek belirsizlik bu işaret değişimleridir. İki adımlı Gram–Schmidt hesabımızı `np.linalg.qr` ile karşılaştıralım ve işaret farkına kadar aynı sütunları ürettiklerini doğrulayalım.

<!--en:78f737a8-->
Gram–Schmidt $(0.6, 0.8)$ ve $(0.8, -0.6)$ üretirken, `np.linalg.qr` her iki sütunun eksilisini ve $\mathbf{R}$ köşegeninde $-5$ ile $-0.8$ elemanlarını döndürür: yani aynı baz ve işaret farkına kadar elle bulduğumuz aynı $5$, $0.6$ ve $0.8$ nokta çarpımları elde edilir. Kayan nokta aritmetiğinde çıkarma işlemlerini hangi sırayla yaptığımız da önemlidir. Neredeyse bağımlı sütunlarda, *klasik* Gram–Schmidt olarak bilinen yukarıdaki formülasyon dikliği kademeli olarak yitirir (:exref:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`).

<!--en:fb799edf-->
## Yüksek Boyutlarda Benzerlik

<!--en:3e11721f-->
Bu noktaya kadar her sonuç $\mathbb{R}^2$ veya $\mathbb{R}^3$ içinde bir resimle birlikte geldi. Şimdi hiçbir resmin çizilemediği uzaylara geçiyor, iki gerçek görüntünün ne kadar benzer olduğunu ve birbiriyle ilişkisiz vektörler arasında salt şans eseri ne düzeyde bir benzerlik beklememiz gerektiğini soruyoruz. Fashion-MNIST veri kümesini (:numref:`sec_fashion_mnist`) `d2l.FashionMNIST` üzerinden NumPy dizileri olarak yüklüyor ve her görüntüyü $[0, 1]$ aralığına ölçeklenmiş $784$ piksellik bir satıra düzleştiriyoruz.

<!--en:9a18cdc3-->
Bu $70{,}000$ görüntünün her biri artık $\mathbb{R}^{784}$ uzayında bir noktadır.

<!--en:cdacda60-->
### Kosinüs Benzerliği

<!--en:baaf30d4-->
:eqref:`eq_mdl-angle_formula` içindeki oran *kosinüs benzerliğidir* (:numref:`sec_linear-algebra`):

<!--en:dd159002-->
Kosinüs benzerliği uzunlukları göz ardı ederek doğrultuları karşılaştırır: bir görüntü ile parlaklığı $10\%$ düzeyine kısılmış kopyası Öklid uzaklığı bakımından birbirinden çok uzakta dursa da kosinüs benzerlikleri hâlâ $1$ değerindedir.

<!--en:f92b2d05-->
Bu ölçek değişmezliği, kosinüs benzerliğini gömmeler üzerinde en yakın komşu erişimi ve aynı görüntünün iki görünümünden üretilen gömmelerin doğrultularını hizalayan SimCLR :cite:`Chen.Kornblith.Norouzi.ea.2020` gibi karşılaştırmalı öğrenme amaç fonksiyonları için standart ölçüt hâline getirir. Özgün Transformer mimarisinin dikkat katmanı ise farklı bir tercih yapar: $1/\sqrt{d}$ ile ölçeklenmiş *normalleştirilmemiş* nokta çarpımını kullanır (nedenini birazdan türeteceğiz), böylece vektör uzunlukları orada bilgi taşımayı sürdürür. Daha sonraki pek çok model önce sorguları ve anahtarları normalleştirir (:numref:`subsec_qk-norm`); bu da puanı yeniden ölçeklenmiş bir kosinüse dönüştürür.

<!--en:1aa17ceb-->
### Rastgele Doğrultuların Neredeyse Dikliği

<!--en:301e8003-->
Birbiriyle ilişkisiz iki görüntü veya ilişkisiz iki gömme seçtiğimizi varsayalım. Salt şans eseri aralarında ne kadar kosinüs benzerliği beklemeliyiz? Bir referans değeri olmadan gözlenen bir kosinüsün anlamlı ölçüde büyük olup olmadığına karar veremeyiz. En temiz referans, uzayın hiçbir bölgesine ayrıcalık tanımadan birim küre üzerinde düzgün rastgele seçilmiş bir doğrultudur.

<!--en:3b1a9ff9-->
**Önerme (neredeyse diklik).** *Bir $\mathbf{u} \in
\mathbb{R}^d$ birim vektörünü sabitleyin ve $\mathbf{v}$, $\mathbb{R}^d$ içindeki birim küreden düzgün dağılımla çekilsin. Bu durumda $\cos\theta = \mathbf{u}\cdot\mathbf{v}$ için şu bağıntılar sağlanır:*

<!--en:fe1ec783-->
**İspat.** Küre üzerindeki tekdüze dağılım döndürmeler altında değişmez olduğundan koordinatları $\mathbf{u} = \mathbf{e}_1$ olacak şekilde döndürebiliriz; o zaman $\cos\theta = v_1$ olur. Dağılım $\mathbf{v} \mapsto -\mathbf{v}$ işaret ters çevirmesi altında da değişmediğinden $\mathbb{E}[v_1] = 0$ bulunur. Simetri gereği her koordinat aynı $\mathbb{E}[v_i^2]$ ikinci momentine sahiptir. $\sum_{i=1}^d v_i^2 = \|\mathbf{v}\|^2 = 1$ olduğundan beklenti almak $d\,\mathbb{E}[v_1^2] = \mathbb{E}\bigl[\sum_{i=1}^d v_i^2\bigr] = 1$ eşitliğini ve dolayısıyla $\textrm{Var}(\cos\theta) = \mathbb{E}[v_1^2] = 1/d$ sonucunu verir. Kuyruk sınırı ise doğrudan Chebyshev eşitsizliğinden, yani $\Pr(|X - \mathbb{E}[X]| \ge \varepsilon) \le \textrm{Var}(X)/\varepsilon^2$ bağıntısından çıkar (:numref:`sec_prob`). $\blacksquare$

<!--en:caf824ff-->
Dolayısıyla iki rastgele doğrultu arasındaki tipik kosinüs $1/\sqrt{d}$ mertebesindedir. $d = 784$ boyutunda standart sapma $1/28 \approx 0.036$ olur; yani görüntü uzayındaki iki rastgele doğrultu neredeyse her zaman diklikten yalnızca birkaç derece sapar. Chebyshev eşitsizliği $|\cos\theta| \ge 0.1$ görme olasılığını üstten $1/(784 \cdot 0.01) \approx 0.13$ ile sınırlar, oysa gerçek olasılık $0.01$ değerinin altındadır. Chebyshev yalnızca varyansı kullandığı için gevşektir; daha keskin üstel sınırlar :numref:`sec_mdl-concentration-generalization` içinde yer alır.

<!--en:9f0ccbbb-->
Düşük boyutlar tamamen farklı görünür (:numref:`fig_mdl-la-cosine-highd`). Düzlemde ($d = 2$), sabit bir doğrultu ile rastgele bir doğrultu arasındaki açı $[0, \pi]$ üzerinde düzgün dağılır; dolayısıyla dikliğe $0.1$ radyan yakınlığa düşmekle eşdoğrultululuğa $0.1$ radyan yakınlığa düşmek aynı olasılığa sahiptir (her biri yaklaşık $6\%$). Buna rağmen $\cos\theta$ fonksiyonu $\theta = 0$ ve $\theta = \pi$ yakınında düzleştiği için *kosinüs* $\pm 1$ yakınında yığılır: $|\cos\theta| > 0.9$ olasılığı yaklaşık $0.29$ iken $|\cos\theta| < 0.1$ olasılığı yalnızca $0.06$ düzeyindedir. $d = 3$ boyutunda kosinüs $[-1, 1]$ üzerinde düzgün dağılır; bu, Arşimet döneminden beri bilinen klasik bir sonuçtur. $d = 4$ boyutundan itibaren yoğunluk $0$ noktasında tepe yapar; $d = 10$ olduğunda genişliği $1/\sqrt{10} \approx 0.32$ olan bir çan eğrisi oluşturur ve $d = 1000$ boyutunda genişliği yaklaşık $0.03$ olan keskin bir iğneye daralır.

<!--en:bacff0e4-->
![$d = 2$, $10$ ve $1000$ boyutlarında bağımsız rastgele birim vektörler arasındaki kosinüsün histogramları. $d = 2$ boyutunda açı düzgün dağılsa bile kosinüs $\pm 1$ yakınında yığılır. $d = 10$ boyutunda $0$ etrafında bir çan oluşturur ve $d = 1000$ boyutunda önermeyle uyumlu biçimde genişliği $\approx 1/\sqrt{d}$ olan dar bir sivri uca yoğunlaşır.](../img/mdl-la-cosine-highd.svg)

<!--en:3d0eff3b-->
$d = 784$ boyutundaki bu izotropik referansı benzetimle doğrulayalım. Standart bir Gauss vektörünün dağılımı döndürme altında değişmez olduğundan, onu normalleştirmek düzgün rastgele bir birim vektör üretir. Aynı hücrede birazdan dikkat mekanizması için ihtiyaç duyacağımız bir varyansı da tahmin ediyoruz: $64$ boyutta bağımsız standart normal vektörler için $\mathbf{q}\cdot\mathbf{k}$ çarpımının varyansı.

<!--en:d5b6876d-->
Deneysel standart sapma $1/\sqrt{784} \approx 0.036$ değeriyle örtüşür ve normalleştirilmemiş nokta çarpımının varyansı boyut olan $64$ sayısına yakındır.

<!--en:a55c9d3d-->
Ne var ki gerçek veriler nadiren izotropik görünür. Birbiriyle ilişkisiz iki Fashion-MNIST görüntüsü neredeyse dik vektörler gibi davranır mı? Rastgele $5{,}000$ test görüntüsü çifti örnekleyelim ve önce ham pikseller üzerinde, ardından ortalama eğitim görüntüsünü çıkardıktan sonra kosinüslerini ölçelim.

<!--en:bdc7c618-->
Uzaktan yakından ilgisi yoktur. Ham görüntülerin ortalama kosinüsü yaklaşık $0.6$, standart sapması ise yaklaşık $0.18$ çıkar; bu değerler $0 \pm 0.036$ bandının yakınından bile geçmez. Nedeni basittir: piksel yoğunlukları negatif olmadığından her görüntü $\mathbb{R}^{784}$ uzayının aynı pozitif ortantında yaşar ve bu da negatif nokta çarpımlarını imkânsız kılar. Ortalama görüntüyü çıkarmak kosinüsleri $0$ etrafında merkezler, ancak yaklaşık $0.34$ olan standart sapmaları hâlâ izotropik değerin neredeyse on katıdır. Önermemize göre $0.34$ büyüklüğünde bir yayılım yalnızca sekiz veya dokuz boyuttaki rastgele doğrultulara karşılık gelir ($1/0.34^2$ değeri $8$ ile $9$ arasındadır). Kosinüslerine bakılırsa merkezlenmiş görüntüler $784$ boyuttan ziyade ondan az boyutta yaşayan bir bulut gibi davranır; bu, :numref:`sec_mdl-svd-low-rank` içinde inceleyeceğimiz düşük kerteli yapının erken bir habercisidir. Uygulamada bu, bir kosinüsün ancak *aynı* veri kümesinden gelen ilişkisiz çiftlerin yayılımının üzerine çıktığında büyük sayılabileceği anlamına gelir; bir gömme modelini eğitmek ilişkili çiftleri bu arka planın üzerine taşır.

<!--en:c078f0e2-->
### Dikkat Puanlarının Ölçeği

<!--en:aa1c0d22-->
Nokta çarpımı dikkati (:numref:`sec_attention-scoring-functions`), bir $\mathbf{q} \in \mathbb{R}^d$ sorgusunu $\mathbf{k}_1, \mathbf{k}_2, \ldots$ anahtarlarına karşı $\mathbf{q}\cdot\mathbf{k}_j/\sqrt{d}$ ile puanlar ve bu puanları bir softmax katmanından geçirir :cite:`Vaswani.Shazeer.Parmar.ea.2017`. Kısa bir varyans hesabı $\sqrt{d}$ böleninin nereden geldiğini açıklar. $\mathbf{q}$ ve $\mathbf{k}$ vektörlerinin tüm $2d$ elemanının ortalaması $0$ ve varyansı $1$ olacak şekilde karşılıklı bağımsız olduğunu varsayalım. Bu durumda her bir $q_i k_i$ çarpımının ortalaması $0$, varyansı $\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1$ olur ve $i \neq j$ için $\mathbb{E}[(q_i k_i)(q_j k_j)] = \mathbb{E}[q_i]\,\mathbb{E}[k_i]\,\mathbb{E}[q_j]\,\mathbb{E}[k_j] = 0$ olduğundan farklı terimler ilişkisizdir. Dolayısıyla $d$ terimin varyansları doğrudan toplanır:

<!--en:b15a3f27-->
Böylece ham nokta çarpımlarının standart sapması başlık boyutuyla birlikte büyüyen $\sqrt{d}$ olur; $\sqrt{d}$ değerine bölmek birim varyansı geri kazandırır. Bu ölçekleme olmadan softmax fonksiyonu neredeyse one-hot ağırlıklara doygunlaşır. $d = 64$ için ham puanların standart sapması $8$ olur ve aralarında $8$ fark bulunan iki puan $0.9997$ ile $0.0003$ softmax ağırlıklarını alır; $\sqrt{d} = 8$ değerine bölmek ağırlıkları sağlıklı $0.73$ ve $0.27$ düzeyine geri getirir. Geometri de birebir aynı ölçeklemeyi verir: her bir vektörün uzunluğu yaklaşık $\sqrt{d}$ iken ilişkisiz doğrultular arasındaki kosinüs yaklaşık $1/\sqrt{d}$ mertebesindedir; dolayısıyla nokta çarpımlarının tipik büyüklüğü $\sqrt{d}\cdot\sqrt{d}\cdot (1/\sqrt{d}) = \sqrt{d}$ olur.

<!--en:4e03ff86-->
Bununla birlikte neredeyse diklik, çok sayıda ilişkisiz anahtar bulunduğunda onları zararsız kılmaz. Tek bir ilişkisiz kosinüsün ölçeği $1/\sqrt{d}$ olsa da, $n$ bağımsız anahtar arasındaki *en büyük* kosinüs başat mertebede $\sqrt{2\ln n / d}$ gibi büyür. Büyük bir erişim dizininde bu en kötü durum arka plan eşleşmesi $1/\sqrt{d}$ değerinden birkaç kat daha büyüktür; dolayısıyla ilgili bir anahtarın çok daha yüksek bir çıtayı aşması gerekir ve eğitimin sağladığı şey tam olarak budur (:exref:`ex_mdl-geometry-linear-algebraic-ops-random-cosines` bu etkiyi somut sayılarla ortaya koyar).

<!--en:f9f996c7-->
## Hiperdüzlemler ve Karar Sınırları

<!--en:09326fa0-->
Doğrusal bir sınıflandırıcı bir $\mathbf{x}$ girdisi hakkında iki geometrik soru sorar: karar sınırının hangi tarafına düşer ve bu sınırdan ne kadar uzaktadır? Bu bölüm boyunca sınırı $\mathbf{w}\cdot\mathbf{x} + b = 0$ biçiminde yazacağız.

<!--en:267a7007-->
### Hiperdüzlemler ve İşaretli Uzaklık

<!--en:ded15950-->
Düzlemde bu denklem bir doğru tanımlar; kısa bir örnek $\mathbf{w}$ ve $b$ büyüklüklerinin rollerini açıkça gösterir. $\mathbf{w} = (2, 1)$ ve $b = -1$ alalım. $2x + y - 1 = 0$ denklemini sağlayan noktalar $y = 1 - 2x$ doğrusunu oluşturur. Bu doğru üzerindeki her $\mathbf{x}$ noktası $\mathbf{w}\cdot\mathbf{x} = -b$ eşitliğini sağlar; dolayısıyla $\mathbf{w}$ üzerindeki gölgesi aynı :eqref:`eq_mdl-signed-length` işaretli uzunluğuna sahiptir:

<!--en:de579ee2-->
Geometrik olarak doğru, $\mathbf{w}$ vektörüne dik uzanır ve onu orijinden $|b|/\|\mathbf{w}\| = 1/\sqrt{5} \approx 0.45$ uzaklıktaki $-b/\|\mathbf{w}\|$ işaretli konumunda keser.

<!--en:5b710d5e-->
Daha yüksek boyutlarda hiçbir şey değişmez. $\mathbb{R}^d$ içindeki bir *hiperdüzlem*, $\mathbf{w} \neq \mathbf{0}$ olmak üzere $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$ kümesidir; $\mathbf{w}$ vektörüne *normal* vektörü, $b$ sayısına ise *kayma* terimi deriz. Hiperdüzlem, boyutu $d - 1$ olan (:numref:`subsec_mdl-rank`) $\mathbf{w}\cdot\mathbf{x} = 0$ alt uzayının ötelenmiş bir kopyasından ibarettir: $\mathbb{R}^2$ içinde bir doğru, $\mathbb{R}^3$ içinde bir düzlem ve görüntü uzayının içinde $783$ boyutlu düz bir tabakadır. Hiperdüzlem $\mathbb{R}^d$ uzayını $\mathbf{w}\cdot\mathbf{x} + b > 0$ ve $\mathbf{w}\cdot\mathbf{x} + b < 0$ olmak üzere iki *yarı uzaya* böler. $b$ değerini ayarlamak hiperdüzlemi eğmeden $\mathbf{w}$ boyunca kendisine paralel olarak öteler.

<!--en:b183d8d7-->
Keyfi bir $\mathbf{x}$ noktası hiperdüzlemden ne kadar uzaktadır? Hiperdüzlem üzerinde yer alan herhangi bir $\mathbf{x}_0$ noktası seçelim; böylece $\mathbf{w}\cdot\mathbf{x}_0 = -b$ olur. $\mathbf{x}$ noktasından hiperdüzleme olan uzaklık, $\mathbf{x} - \mathbf{x}_0$ yerdeğiştirmesinin $\mathbf{w}$ normali üzerindeki gölgesinin işaretli uzunluğudur ve şu *işaretli uzaklığı* verir:

<!--en:6df46c96-->
$\mathbf{x}_0$ noktasının tamamen sadeleştiğine dikkat edin: işaretli uzaklık yalnızca $\mathbf{x}$, $\mathbf{w}$ ve $b$ büyüklüklerine bağlıdır. $\mathbf{w}$ vektörünün gösterdiği tarafta pozitif, karşı tarafta negatif ve bizzat hiperdüzlemin üzerinde sıfırdır. Düzlemsel örneğimizde orijin $-1/\sqrt{5}$ işaretli uzaklığında dururken, $(1, 1)$ noktası $\mathbf{w}\cdot\mathbf{x} + b = 2$ puanını alarak pozitif tarafta $+2/\sqrt{5} \approx 0.89$ işaretli uzaklığına yerleşir; doğru üzerindeki en yakın noktası $(1, 1) - (2/5)(2, 1) = (0.2, 0.6)$ olur. $(0, 1)$ noktası ise $0$ puanını alır ve doğrudan doğrunun üzerinde yer alır (:numref:`fig_mdl-la-hyperplane`).

<!--en:9318899b-->
![Normali $\mathbf{w}$ olan $\mathbf{w}\cdot\mathbf{x}+b=0$ hiperdüzlemi. Sol: $\mathbf{w}=(2, 1)$ ve $b=-1$ için hiperdüzlem, orijinden $1/\sqrt{5}$ uzaklıktaki $2x+y=1$ doğrusudur; $(1, 1)$ noktası $\mathbf{w}$ vektörünün gösterdiği tarafta $2/\sqrt{5}$ işaretli uzaklığında bulunur ve taralı yarı düzlem $\mathbf{w}\cdot\mathbf{x}+b>0$ bölgesidir. Sağ: üç boyutta aynı denklem bir düzlem tanımlar.](../img/mdl-la-hyperplane.svg)

<!--en:07751cce-->
$y \in \{-1, +1\}$ etiketli bir $(\mathbf{x}, y)$ örneği için noktanın *doğru* tarafa düşüp düşmediğini de bilmek isteriz. İşaretli uzaklığı etiketle çarpmak $y\,(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$ *marjını* tanımlar; bu değer sınıflandırma doğru olduğunda pozitiftir ve nokta kendi yarı uzayının ne kadar derininde yer alıyorsa o kadar büyür. Herhangi bir $c > 0$ için $(\mathbf{w}, b) \to (c\mathbf{w}, cb)$ yeniden ölçeklemesi hem hiperdüzlemi hem de marjı değiştirmezken $\mathbf{w}\cdot\mathbf{x} + b$ ham puanını $c$ ile çarpar. Bu nedenle ham puanı maksimize eden herhangi bir öğrenme amacı $\mathbf{w}$ ölçeğini kısıtlamak zorundadır.

<!--en:18cd2177-->
### En Yakın Ortalama Sınıflandırıcısı

<!--en:894b69eb-->
İki sınıfı ayırmak için hangi hiperdüzlemi seçmeliyiz? En basit kural hiçbir yinelemeli eğitim gerektirmez: $\mathbf{x}$ girdisini ortalaması daha yakın olan sınıfa atayın. Dikkat çekici biçimde bu kuralın kendisi tek bir hiperdüzlemdir. İki sınıf ortalamasını $\bar{\mathbf{x}}_0$ ve $\bar{\mathbf{x}}_1$ ile gösterelim. İki uzaklık karesini de açtığımızda karesel $\|\mathbf{x}\|^2$ terimi her iki taraftan sadeleşir:

<!--en:9317fa38-->
$\|\mathbf{a}\|^2 - \|\mathbf{c}\|^2 = (\mathbf{a} - \mathbf{c})\cdot(\mathbf{a} + \mathbf{c})$ özdeşliğini kullandığımızda son eşitsizlik şu değerlerle $\mathbf{w}\cdot\mathbf{x} + b > 0$ biçimini alır:

<!--en:3f565447-->
Demek ki "en yakın ortalama" kuralı, orta dikme hiperdüzleminden başka bir şey değildir: normali bir ortalamadan diğerine doğru bakar ve doğrudan ikisinin orta noktasından geçer. Elle ayarlanacak bir eşik yoktur ve kural düzgün piksel ölçeklemesine karşı değişmezdir: her pikseli $c > 0$ ile çarpmak $\mathbf{w} \to c\mathbf{w}$ ve $b \to c^2 b$ dönüşümüne yol açarak tek bir tahmini bile değiştirmeden her puanı $c^2$ ile ölçekler (:exref:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid` bu değişmezliği döndürme ve ötelemelere genişletir ve tahminleri *değiştiren* piksel bazlı bir ölçekleme inşa eder).

<!--en:bed05b0b-->
Bu sınıflandırıcıyı tişörtler ve pantolonlar üzerinde sınamadan önce iki sınıf ortalamasını inceleyelim ve aralarındaki açıyı hesaplayalım.

<!--en:caaa38a9-->
Her iki ortalama görüntü de bulanık olmakla birlikte ilk bakışta tanınır. İki giysi de çerçevenin parlak merkezini kapladığı için ortalamalar dik olmaktan çok uzaktır ve aralarında yalnızca yaklaşık $33^\circ$ açı vardır ($0.84$ kosinüs). İki ortalamayı açı bakımından bu kadar yakın görmek bizi karamsarlığa düşürebilir; ancak en yakın ortalama sınıflandırıcısı dik ortalamalara ihtiyaç duymaz, yalnızca onların *farkına* dayanır. Şimdi bunu tişört ve pantolonlara ait $2{,}000$ test görüntüsünün tamamı üzerinde değerlendirelim.

<!--en:25abcf77-->
Kural, test görüntülerinin yaklaşık $92\%$ kadarını doğru sınıflandırır ve $2{,}000$ görüntüden yalnızca $169$ tanesini yanlış tarafa koyar. Yaptığımız tek şey her sınıfın ortalamasını almak ve her test görüntüsünün tek bir hiperdüzlemin hangi tarafına düştüğünü kontrol etmek oldu.

<!--en:302a4735-->
Geriye kalan hataların nereden kaynaklandığını anlamak için her test görüntüsünü tek bir sayıya, sınıra olan :eqref:`eq_mdl-signed-distance` işaretli uzaklığına sıkıştırıyor ve her sınıf için histogramını çiziyoruz.

<!--en:ede3ffaa-->
İki sınıf, kuyrukları sınırı aşan belirgin tepe noktaları oluşturur. Tişörtler $-4$ civarında merkezlenen geniş bir tümsek oluştururken, pantolonlar $+4$ yakınında sıfıra doğru uzanan uzun kuyruklu daha keskin bir tepe sergiler. Ortalama olarak her sınıf, kendi eğitim ortalamasının $\mp\|\mathbf{w}\|/2 \approx \mp 3.2$ işaretli uzaklığı yakınında oturur. Her sınıfın $\mathbf{w}$ doğrultusundaki standart sapmasını hesaplayıp yanlış tarafa düşen örnekleri sayarak bu tabloyu nicelleştirelim.

<!--en:f7018da8-->
$\mathbf{w}$ doğrultusu boyunca tişörtlerin standart sapması yaklaşık $2.4$, pantolonlarınki ise yaklaşık $1.7$ olup $101$ tişört ve $68$ pantolon yanlış sınıflandırılır. Her sınıf merkezi sınırdan iki standart sapmadan daha az uzakta yer aldığından yüzde birkaçlık bir hata oranı bütünüyle beklenen bir sonuçtur. Orta nokta kuralının yerleşik kısıtına dikkat edin: yalnızca iki sınıf ortalamasına bakar ve iki buluttan hiçbirinin büyüklüğünü ya da biçimini hesaba katamaz. Peki bunu tişört ile gömlek veya kazak ile palto gibi birbirine çok daha fazla benzeyen zorlu çiftlere uyguladığımızda ne olur?

<!--en:12d45569-->
Doğruluk keskin biçimde düşer: tişört ile gömlek çiftinde yaklaşık $79\%$, kazak ile palto çiftinde ise yaklaşık $72\%$ düzeyine geriler. Kalan sütunlar bunun nedenini açıklar. Her eğitim ortalaması sınırdan $\|\mathbf{w}\|/2$ uzaklıkta durur ve örtüşmeyi belirleyen şey, bu uzaklığın her sınıfın $\mathbf{w}$ boyunca sahip olduğu standart sapma cinsinden ölçüsüdür. Tişört ve pantolonlarda aralık $1.4$ ile $1.9$ standart sapma düzeyindedir. Daha zor iki çiftte ise bu aralık yalnızca $0.6$ ile $1.0$ standart sapmaya daralır; dolayısıyla orta noktaya yerleştirilen bir sınır her iki sınıfın ana gövdesini boydan boya keser. Çözüm, $\mathbf{w}$ normalini sınıfların geniş ölçüde değiştiği doğrultulardan uzağa eğmektir; Fisher doğrusal ayıracının arkasındaki fikir tam olarak budur (:exref:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`). Softmax regresyonu hem eğimi hem de kaymayı doğrudan veriden öğrenerek bir adım daha ileri gider; derin bir ağ ise girdilerin kendisini, sınıfların tek bir hiperdüzlemle neredeyse ayrılabilir hâle geldiği bir gösterime dönüştürür.

<!--en:9e773092-->
### Üst Üste Dizilmiş Hiperdüzlemler Olarak Katmanlar

<!--en:dba2c88b-->
Doğrusal bir sinir ağı katmanı paralel olarak pek çok hiperdüzlem testi çalıştırır. $\mathbf{A}\mathbf{x}$ matris-vektör çarpımının $i$. elemanı, $\mathbf{A}$ matrisinin $i$. satırının $\mathbf{x}$ ile nokta çarpımıdır, yani $\mathbf{a}_i$ normaline karşı bir $\mathbf{a}_i\cdot\mathbf{x}$ puanıdır; bir *ek girdi* (bias) vektörü eklemek de her elemanı bir hiperdüzlem puanına dönüştürür. Örneğin Fashion-MNIST üzerindeki :numref:`sec_softmax` on sınıflı softmax katmanı, on adet $\mathbf{w}_1, \ldots, \mathbf{w}_{10}$ normali ve on adet kayma saklar. En yüksek puanlı sınıfı tahmin ettiği için $i$ ve $j$ sınıflarını ayıran karar sınırı, iki puanın eşitlendiği $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$ hiperdüzlemidir.

<!--en:f52205a0-->
Bunu somut olarak görmek için bölüm boyunca kullandığımız $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ matrisini ve $\mathbf{x} = (2, -1)$ girdisini alalım. Birinci satır $1\cdot 2 + 2\cdot(-1) = 0$ verir; yani $\mathbf{x}$, normali $(1, 2)$ olan ve orijinden geçen hiperdüzlemin tam üzerinde yer alır. İkinci satır $-2 - 3 = -5$ vererek $\mathbf{x}$ noktasını normali $(-1, 3)$ olan hiperdüzlemin negatif tarafına, $-5/\sqrt{10} \approx -1.58$ işaretli uzaklığına yerleştirir. İki sonucu üst üste dizmek $\mathbf{A}\mathbf{x} = (0, -5)$ çıktısını verir.

<!--en:18123cee-->
$\mathbf{A}\mathbf{x}$ çarpımına satır satır bakmak doğrusal bir katmanı üst üste dizilmiş hiperdüzlem testleri olarak ortaya koyar, ancak iki temel soruyu yanıtsız bırakır: dönüşüm hangi girdileri sıfıra çökertir ve etkisi ne zaman tersine çevrilebilir? Aynı çarpımı sütun sütun okumak :numref:`sec_mdl-linear-maps` içinde her iki soruyu da yanıtlar.

<!--en:30ac03ff-->
## Özet

<!--en:95f216a3-->
Nokta çarpımı uzunlukları, açıları ve izdüşümleri birebir aynı formülleri kullanarak düzlemden her boyuta taşır. Bir doğru veya alt uzay üzerine izdüşüm yapmak, hedef uzaya dik bir artıkla karakterize edilen biricik en yakın noktayı üretir; yüksek boyutlu açıları iyi tanımlı kılan Cauchy–Schwarz eşitsizliği ve en küçük karelerin normal denklemleri bu tek geometrik olgudan çıkar. Gram–Schmidt süreci herhangi bir geren listeyi ortonormal bir baza dönüştürerek QR ayrışımının $\mathbf{Q}$ çarpanını verir. $\mathbb{R}^d$ içindeki rastgele doğrultular tipik olarak $1/\sqrt{d}$ mertebesinde kosinüslerle neredeyse dik olsa da gerçek görüntü veri kümeleri izotropikten çok uzaktır; bu nedenle gözlenen bir kosinüs ancak aynı dağılımdan gelen ilişkisiz çiftlere kıyasla anlamlıdır. Son olarak en yakın ortalama sınıflandırıcısı iki sınıf ortalamasını ikiye bölen tek bir hiperdüzlem tanımlar: tişört ile pantolon ayrımında yaklaşık $92\%$ doğruluğa ulaşır, ancak sınır normali boyunca sınıf yayılımının önem kazandığı görsel olarak benzer çiftlerde $72\%$–$79\%$ aralığına geriler.

<!--en:2294243a-->
## Alıştırmalar

<!--en:2f3f25a5-->
1. [code] **Rastgele vektörler arasındaki kosinüsler.**
    1. Standart Gauss vektörlerini normalleştirerek $d = 10{,}000$ boyutta $1{,}000$ bağımsız rastgele birim vektör çifti örnekleyin ve her çiftin kosinüsünü hesaplayın. Deneysel standart sapmayı neredeyse diklik önermesindeki $1/\sqrt{d} = 0.01$ öngörüsüyle karşılaştırın ve gözlenen en büyük $|\cos\theta|$ değerini raporlayın.
    1. Bir erişim sistemi tek bir sorguyu $n$ anahtarla karşılaştırıyor ve en büyük kosinüse sahip anahtarı döndürüyor. Sorguyu ve anahtarları $d = 256$ boyutta bağımsız rastgele birim vektörler olarak modelleyin. $n = 10$, $10^3$ ve $10^5$ için $n$ kosinüsün maksimumunu hesaplayın ve sonucu $1/d$ varyanslı $n$ bağımsız Gauss çekilişinin maksimumuna ilişkin başat mertebe tahmini olan $\sqrt{2\ln n / d}$ ile karşılaştırın. İlişkisiz bir anahtar $10^5$ anahtar arasındaki en iyi eşleşme olarak ne kadar büyük bir kosinüse ulaşır? İki gömmenin ilişkili olduğunu ilan etmek için kullanılacak bir eşik $n$ ve $d$ ile nasıl ölçeklenmelidir?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-random-cosines`

<!--en:ea01aada-->
1. **En yakın ortalamalar ve değişmezlik.** En yakın ortalama kuralı, $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ ve $b = -\mathbf{w}\cdot\tfrac12(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$ olmak üzere $\mathbf{w}\cdot\mathbf{x} + b > 0$ olduğunda $\mathbf{x}$ noktasını sınıf $1$ olarak atar.
    1. Her eğitim ve test görüntüsünün $c > 0$, $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ koşulunu sağlayan kare bir $\mathbf{Q}$ matrisi ve sabit bir $\mathbf{z}$ vektörü için aynı $\mathbf{x} \mapsto c\mathbf{Q}\mathbf{x} + \mathbf{z}$ dönüşümünden geçtiğini, ardından sınıf ortalamalarını ve $b$ değerini yeniden hesapladığımızı varsayalım. Hiçbir tahminin değişmediğini gösterin ve bunu metinde tartışılan $\mathbf{w} \to c\mathbf{w}$, $b \to c^2 b$ yeniden ölçeklemesiyle ilişkilendirin.
    1. Her pikseli birim varyansa standartlaştırmak, pozitif köşegen bir $\mathbf{D}$ matrisi için $\mathbf{x}$ vektörünü $\mathbf{D}\mathbf{x}$ ile değiştirir. $\mathbb{R}^2$ içinde böyle bir $\mathbf{D}$ altında tahmin edilen sınıfı tersine dönen iki sınıf ortalaması ve bir test noktası inşa edin.
    1. En yakın ortalama kuralı altında $q$ sınıf varken, sınıf $i$ olarak atanan bölgenin $j \neq i$ için $(\bar{\mathbf{x}}_i - \bar{\mathbf{x}}_j)\cdot\mathbf{x} + b_{ij} > 0$ biçimindeki $q - 1$ yarı uzayın kesişimi olduğunu gösterin ve $b_{ij}$ değerini bulun. Bunu bir softmax katmanının ikişerli $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$ sınırlarıyla karşılaştırın: hangi ağırlık ve ek girdi seçimi bir softmax katmanının en yakın ortalama sınıflandırıcısını birebir yeniden üretmesini sağlar?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid`

<!--en:21bae1e5-->
1. **Dik ve eğik izdüşüm operatörleri.**
    1. $\mathbf{P}$ matrisi $\mathbf{P}^2 = \mathbf{P}$ ve $\mathbf{P}^\top = \mathbf{P}$ koşullarını sağlasın. Her $\mathbf{x}$ için $\mathbf{P}\mathbf{x}$ çarpımının $\mathbf{P}$ sütun uzayında yer aldığını ve $\mathbf{x} - \mathbf{P}\mathbf{x}$ farkının bu sütun uzayına dik olduğunu gösterin. Ortonormal bir baza başvurmadan, Pisagor teoremi aracılığıyla $\mathbf{P}\mathbf{x}$ noktasının sütun uzayındaki en yakın nokta olduğu sonucunu çıkarın.
    1. $\mathbf{P}_{\mathrm{o}} = \left(\begin{smallmatrix}1&1\\0&0\end{smallmatrix}\right)$ matrisi $\mathbf{P}_{\mathrm{o}}^2 = \mathbf{P}_{\mathrm{o}}$ eşitliğini sağlar ancak simetrik değildir. $\mathbf{x} = (1, 1)$ için $\mathbf{P}_{\mathrm{o}}\mathbf{x}$ çarpımını ve $\mathbf{x}$ noktasının aynı sütun uzayı (ilk koordinat ekseni) üzerindeki dik izdüşümünü, her birinin $\mathbf{x}$ noktasına olan uzaklığıyla birlikte hesaplayın. $\mathbf{P}_{\mathrm{o}}$ noktaları hangi doğrultu boyunca izdüşürür?
    1. $\mathbf{P}^2 = \mathbf{P}$ koşulunu sağlayan herhangi bir $\mathbf{P}$ matrisinin her $\mathbf{x}$ vektörünü, ilk terimi $\mathbf{P}$ sütun uzayında ve ikinci terimi $\{\mathbf{z} : \mathbf{P}\mathbf{z} = \mathbf{0}\}$ sıfır uzayında olmak üzere $\mathbf{P}\mathbf{x} + (\mathbf{x} - \mathbf{P}\mathbf{x})$ biçiminde ayrıştırdığını gösterin. Bu iki alt uzayın ancak ve ancak $\mathbf{P}^\top = \mathbf{P}$ ise birbirine dik olduğunu gösterin.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-projectors`

<!--en:eef7d563-->
1. [code] **Sınırı eğmek.** ● Ortalama farkı normali $\boldsymbol{\Delta} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$, her sınıftaki görüntülerin kendi ortalamaları etrafında nasıl yayıldığını göz ardı eder. Eğitim kümesindeki iki sınıf içi kovaryans matrisinin ortalaması $\mathbf{C}$ olsun. Fisher doğrusal ayıracı :cite:`Fisher.1936`,

   $$
   J(\mathbf{w}) = \frac{(\mathbf{w}\cdot\boldsymbol{\Delta})^2}{\mathbf{w}^\top\mathbf{C}\mathbf{w}},
   $$

   yani izdüşürülmüş sınıf ortalamaları arasındaki ayrımın karesinin izdüşümlerin sınıf içi varyansına oranını maksimize eden $\mathbf{w}$ normalini seçer.

   $\mathbf{C}$ pozitif tanımlı olduğunda (her $\mathbf{v} \neq \mathbf{0}$ için $\mathbf{v}^\top\mathbf{C}\mathbf{v} > 0$), $\mathbf{C}^{-1}$ tersi mevcuttur ve maksimize edici doğrultu $\mathbf{w} \propto \mathbf{C}^{-1}\boldsymbol{\Delta}$ olur. (Bu problem :numref:`subsec_mdl-inverses` içindeki matris tersini, :numref:`subsec_mdl-psd` içindeki pozitif tanımlılığı ve :numref:`subsec_mdl-condition-number` içindeki koşul sayısını kullanır.)
    1. Her $c \neq 0$ için $J(c\mathbf{w}) = J(\mathbf{w})$ olduğunu gösterin. $\mathbf{C} = s^2\mathbf{I}$ olduğunda Cauchy–Schwarz eşitsizliğini uygulayarak $\boldsymbol{\Delta}$ vektörünün $J$ fonksiyonunu maksimize ettiğini gösterin.
    1. Metindeki tişört ve pantolonlara ait `X0` ve `X1` dizilerini kullanarak $\mathbf{C}$ matrisini hesaplayın ve ortalama piksel varyansı $\bar s^2 = \operatorname{tr}(\mathbf{C})/784$ olsun. Bu görüntülerde bazı sınır pikselleri neredeyse sabit olduğu için $\mathbf{C}$ yaklaşık $10^9$ büyüklüğünde bir koşul sayısına sahiptir. $\gamma \in \{10^{-4}, 10^{-2}, 1, 10^{2}, 10^{4}\}$ için düzenlileştirilmiş $\mathbf{w}_\gamma = (\mathbf{C} + \gamma\bar s^2\mathbf{I})^{-1}\boldsymbol{\Delta}$ normalini oluşturun, sınırı iki ortalamanın orta noktasına yerleştirin ve hem eğitim hem de test doğruluğunu değerlendirin. Ardından sınıf başına $1{,}000$ eğitim görüntüsü ayırın, kalan görüntüler üzerinde $\mathbf{C}$ matrisini ve sınıf ortalamalarını yeniden hesaplayın, ayrılan küme üzerindeki doğrulama doğruluğuna göre $\gamma$ değerini seçin ve seçilen $\mathbf{w}_\gamma$ ile işaretli uzaklık histogramını yeniden çizin.
    1. $\gamma \to \infty$ iken $\mathbf{w}_\gamma$ neden $\boldsymbol{\Delta}$ ile hizalanır? Düzenlileştiriciyi neden $\mathbf{I}$ matrisinin sabit bir katını eklemek yerine $\bar s^2$ ile ölçekliyoruz?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`

<!--en:a770551a-->
1. [code] **Kayan noktada Gram–Schmidt.** ● Gram–Schmidt süreci cebirsel olarak eşdeğer iki farklı sırayla yürütülebilir. Klasik Gram–Schmidt (CGS), iki vektörlü örneğimizde olduğu gibi $\mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\,\mathbf{q}_i$ farkını normalleştirerek $\mathbf{q}_j$ vektörünü hesaplar. Değiştirilmiş Gram–Schmidt (MGS) ise $\mathbf{v} = \mathbf{a}_j$ olarak ilkler, $i = 1, \ldots, j-1$ için sırayla $\mathbf{v} \leftarrow \mathbf{v} - (\mathbf{q}_i\cdot\mathbf{v})\,\mathbf{q}_i$ güncellemesini yapar ve ardından $\mathbf{v}$ vektörünü normalleştirir.
    1. Tam aritmetikte CGS ve MGS algoritmalarının birebir aynı vektörleri ürettiğini gösterin.
    1. Her iki algoritmayı da gerçekleştirin ve sütunları neredeyse doğrusal bağımlı olan, elemanları $1/(i + j - 1)$ biçimindeki $\mathbf{H}_n$ Hilbert matrisleri üzerinde $n = 4, 6, 8, 10, 12$ için çalıştırın. CGS, MGS ve `np.linalg.qr` için $\|\mathbf{Q}^\top\mathbf{Q} - \mathbf{I}\|_F$ Frobenius normunu $n$ değerine karşı çizin. $\|\mathbf{P}^2 - \mathbf{P}\|_F$ ile ölçüldüğünde her bir yöntem için $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ hangi $n$ değerinde bir izdüşüm operatörü gibi davranmayı bırakır?
    1. İkinci geçişi birinci geçişten kalan vektör üzerinde çalıştıracak şekilde CGS çıkarma adımını her sütuna iki kez uygulayın. Elde edilen sütunlar tek geçişli CGS ve MGS ile karşılaştırıldığında ortonormalliğe ne kadar yakındır? Birinci geçişe giren ve ikinci geçişe giren $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ doğrultusundaki bileşenlerin büyüklüklerini karşılaştırarak bu iyileşmeyi açıklayın.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`

<!--en:582ab067-->
1. [extended] **Neredeyse dik doğrultuları sıkıştırmak.** ●● $\mathbb{R}^d$ uzayı birbirine tam dik en fazla $d$ doğrultu barındırabilse de ikişerli kosinüsleri küçük kalan çok daha fazla doğrultuyu içine sığdırabilir. :citet:`Elhage.Hume.Olsson.ea.2022`, genişliği $d$ olan bir katmanın $d$ adetten fazla özniteliği neredeyse dik doğrultular halinde *süperpozisyon* içinde nasıl temsil edebildiğini açıklamak için bu geometriyi kullanır. Söz konusu öznitelikler *seyrektir*: her biri girdilerin yalnızca küçük bir kesrinde etkinleşir, dolayısıyla aynı anda yalnızca birkaçının okunması gerekir. $\mathbb{R}^d$ içindeki $\mathbf{u}_1, \ldots, \mathbf{u}_n$ birim vektörleri $\mathbf{U} \in \mathbb{R}^{n \times d}$ matrisinin satırları olarak üst üste dizilsin ve en kötü ikişerli girişimleri $\mu = \max_{i \neq j}|\mathbf{u}_i\cdot\mathbf{u}_j|$ ile gösterilsin.
    1. $\sum_{i,j}(\mathbf{u}_i\cdot\mathbf{u}_j)^2$ toplamını koordinatlarda açın ve bunun $d \times d$ boyutlu $\mathbf{U}^\top\mathbf{U}$ matrisinin elemanlarının kareleri toplamı olan $\sum_{k,l}\bigl(\sum_i u_{ik}u_{il}\bigr)^2$ ifadesine eşit olduğunu gösterin. $\sum_k (\mathbf{U}^\top\mathbf{U})_{kk} = n$ olduğuna dikkat ederek bu toplamı $d$ köşegen terimi ve $\sum_{k=1}^d a_k^2 \ge \bigl(\sum_k a_k\bigr)^2/d$ biçimindeki Cauchy–Schwarz eşitsizliği yardımıyla alttan sınırlayın. Özgün toplamı da üstten $n + n(n-1)\mu^2$ ile sınırlayarak *Welch sınırını* türetin :cite:`Welch.1974`:

       $$
       \mu^2 \ge \frac{n - d}{d\,(n - 1)}.
       $$

       Bu sınırı $d = 32$ için $n = 64$ ve $n = 512$ değerlerinde hesaplayın.
    1. Tüm çiftler üzerinden alınan bir birleşim sınırı, bağımsız rastgele doğrultuların $e^{d\varepsilon^2/4}$ mertebesindeki $n$ değerlerine kadar $\mu \le \varepsilon$ koşulunu koruduğunu gösterir (:numref:`sec_mdl-concentration-generalization`). $d = 32$ ve $n \in \{64, 128, 256, 512\}$ için rastgele birim vektörlerde $\mu$ değerini hesaplayın ve Welch sınırıyla karşılaştırın.
    1. Optimizasyonla $\mu$ değerini doğrudan küçültün: her adımdan sonra tüm satırları yeniden normalleştirerek $\mathbf{U}$ üzerindeki gradyan adımlarıyla $p = 10$ gibi bir çift kuvvet için $\sum_{i \neq j}(\mathbf{u}_i\cdot\mathbf{u}_j)^{p}$ toplamını minimize edin. $d \in \{16, 32, 48, 64\}$ ve $n \in \{d, 2d, 4d, 8d, 16d\}$ için rastgele vektörler, optimize edilmiş vektörler ve Welch sınırı için $\mu$ değerini $n$ sayısına karşı çizin.
    1. Her bir $d$ için optimize edilmiş doğrultuların $\mu \le 0.2$ koşulunu koruduğu en büyük $n$ değerini tahmin etmek üzere bu eğrileri kullanın. Rastgele doğrultu oranı $e^{d\varepsilon^2/4}$ ile karşılaştırıldığında bu kapasite $d$ ile nasıl büyür? Bazı öznitelikler diğerlerinden daha önemli olsaydı veya pek çok öznitelik aynı anda etkinleşseydi sonuçlarınız nasıl değişirdi?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-packing-directions`

<!--en:95b92a21-->
[Tartışmalar](https://d2l.discourse.group/t/410)

<!--en:c42dea04-->
[Tartışmalar](https://d2l.discourse.group/t/1084)

<!--en:b4721c01-->
[Tartışmalar](https://d2l.discourse.group/t/1085)

<!--en:b4721c01-2-->
[Tartışmalar](https://d2l.discourse.group/t/1085)

<!--en:15467fc6-->
Vektörler, Açılar ve İzdüşümler<br>**nokta çarpımları · dik gölgeler · Cauchy–Schwarz · alt uzaylar ve QR · yüksek boyutlu kosinüsler · hiperdüzlemler**

<!--en:a9c1ec6a-->
::: {.slide title="Tek Bir Nokta Çarpımı Test Görüntülerinin %92'sini Sınıflandırır"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:47056570-->
- **Makine öğrenmesinde üç geometrik işlem:** Modeller gösterimleri *karşılaştırır* (benzerlik ölçümü), hedeflere *uyum sağlar* (en küçük kareler izdüşümü) ve sınıfları *ayırır* (hiperdüzlem sınırları).

<!--en:fa0bc20e-->
- **$\mathbb{R}^{784}$ uzayında somut bir test:** $28 \times 28$ boyutlu her Fashion-MNIST görüntüsü, hiçbir resmin çizilemediği $784$ boyutlu uzayda bir noktadır.

<!--en:415ac22a-->
- **En basit sınıflandırıcı:** Eğitimdeki tüm tişörtlerin ve tüm pantolonların ortalamasını alın, ardından her test görüntüsünü hangi sınıf ortalamasına daha yakınsa ona atayın; bu kural tek bir nokta çarpımına indirgenir ve **$92\%$ test doğruluğuna** ulaşır.

<!--en:cd796efe-->
::: {.slide title="Noktalar ve Yerdeğiştirmeler Olarak Vektörler"}

<!--en:bbf06bea-->
[Vektör Geometrisi]{.kicker}

<!--en:4b544592-->
- **Nokta bakış açısı:** Bir $\mathbf{v} = (3, 2)$ vektörü $\mathbf{0}$ orijinine göre sabit bir koordinat konumunu adlandırır ve $n$ örnekten oluşan bir veri kümesini $\mathbb{R}^d$ içinde $n$ noktalık bir buluta dönüştürür.

<!--en:c0b51f40-->
- **Doğrultu bakış açısı:** Aynı vektör herhangi bir yerden başlayabilen bir yerdeğiştirmeyi ($3$ adım sağa, $2$ adım yukarı) temsil eder; eşit uzunluktaki tüm paralel oklar aynı vektörü gösterir.

<!--en:ec195854-->
- **Nokta çarpımı motoru:** $\mathbb{R}^d$ içindeki her geometrik büyüklük tek bir simetrik işlemden doğar ($|\mathbf{u}| = \sqrt{\mathbf{u}\cdot\mathbf{u}}$):
  $$\mathbf{u}^\top\mathbf{v} = \mathbf{u}\cdot\mathbf{v} = \sum_{i=1}^d u_i v_i$$

<!--en:6a5e329f-->
::: {.slide title="Uç Uca Toplama ve Bağıl Yerdeğiştirme"}

<!--en:bbf06bea-2-->
[Vektör Geometrisi]{.kicker}

<!--en:721efa3d-->
- **Vektör toplama ($\mathbf{u} + \mathbf{v}$):** Yerdeğiştirme bakış açısında iki vektörü toplamak, önce $\mathbf{u}$ okunu, ardından onun ucundan başlayarak $\mathbf{v}$ okunu izlemek demektir.

<!--en:8ee882f2-->
- **Vektör çıkarma ($\mathbf{u} - \mathbf{v}$):** $\mathbf{u} = \mathbf{v} + (\mathbf{u} - \mathbf{v})$ olduğundan, $\mathbf{u} - \mathbf{v}$ farkı $\mathbf{v}$ noktasını $\mathbf{u}$ noktasına taşıyan tam yerdeğiştirme okudur.

<!--en:be628cf2-->
- **Öklid uzaklığı:** İki $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ veri noktası arasındaki uzaklık, fark oklarının uzunluğundan ibarettir: $\|\mathbf{u} - \mathbf{v}\| = \sqrt{(\mathbf{u} - \mathbf{v})\cdot(\mathbf{u} - \mathbf{v})}$.

<!--en:99d89c25-->
::: {.slide title="Doğru Üzerine İzdüşüm: En Yakın Skaler Kat"}

<!--en:0b4c6a7e-->
[Dik İzdüşüm]{.kicker}

<!--en:51eb74eb-->
- **1B uyum sağlama problemi:** $\mathbf{v} = (1, 3)$ ve bir $\mathbf{w} = (2, 1)$ doğrultusu verildiğinde, hangi $t\mathbf{w}$ skaler katı $\mathbf{v}$ vektörüne en yakın düşer?

<!--en:7481d346-->
- **Karesel hata eğrisi:** Karesel hatayı açmak $t$ cinsinden dışbükey bir parabol verir:
  $$q(t) = \|\mathbf{v} - t\mathbf{w}\|^2 = \|\mathbf{w}\|^2 t^2 - 2(\mathbf{v}\cdot\mathbf{w})t + \|\mathbf{v}\|^2$$

<!--en:eb149cb2-->
- **Tek minimum ($q'(t^\star) = 0$):** $2\|\mathbf{w}\|^2 t - 2(\mathbf{v}\cdot\mathbf{w}) = 0$ eşitlemesi $t^\star = (\mathbf{v}\cdot\mathbf{w})/(\mathbf{w}\cdot\mathbf{w})$ verir. Çiftimiz için $t^\star = 5/5 = 1$ olup gölge $(2, 1)$ ve artık $\mathbf{r} = (-1, 2)$ bulunur.

<!--en:aa1da602-->
::: {.slide title="Her Boyutta Diklik ve Pisagor"}

<!--en:0b4c6a7e-2-->
[Dik İzdüşüm]{.kicker}

<!--en:32adf452-->
- **Dik izdüşüm formülü:** $\mathbf{w} \neq \mathbf{0}$ vektörünün $\mathbf{v}$ vektörüne en yakın skaler katı $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$ olup geriye $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$ artığını bırakır.

<!--en:75c44c55-->
- **Pisagor teoremi ($\mathbf{a}\cdot\mathbf{b} = 0$):** Çapraz terimler sıfırlanır; dolayısıyla $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$ ($10 = 5 + 5$) sağlanır.

<!--en:dd179828-->
- **İşaretli gölge uzunluğu:** $t^\star$ katsayısını $\|\mathbf{w}\|$ ile çarpmak $(\mathbf{v}\cdot\mathbf{w})/\|\mathbf{w}\|$ değerini verir.

<!--en:e74383dd-->
::: {.slide title="Dik Üçgenden Cauchy–Schwarz Eşitsizliği"}

<!--en:3dda3eba-->
[Yüksek Boyutlarda Açılar]{.kicker}

<!--en:735768a9-->
- **Cauchy–Schwarz eşitsizliği:** Tüm $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$ için $|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\,\|\mathbf{w}\|$ sağlanır; eşitlik ancak ve ancak $\mathbf{v}$ ile $\mathbf{w}$ eşdoğrultuluysa geçerlidir.

<!--en:c9875454-->
- **Tek satırlık ispat:** Pisagor teoreminden $\|\mathbf{r}\|^2 \ge 0$ terimini düşürmek $\|\mathbf{v}\|^2 \ge \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 = (\mathbf{v}\cdot\mathbf{w})^2/\|\mathbf{w}\|^2$ verir.

<!--en:56b84b5e-->
- **Üçgen eşitsizliği:** $2\mathbf{v}\cdot\mathbf{w} \le 2\|\mathbf{v}\|\|\mathbf{w}\|$ sınırını kullanmak $\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$ bağıntısını ispatlar.

<!--en:0ad26fec-->
::: {.slide title="Açıların Tanımlanması ve Yuvarlama Hatasına Karşı Koruma"}

<!--en:3dda3eba-2-->
[Yüksek Boyutlarda Açılar]{.kicker}

<!--en:b9cf4381-->
- **Yüksek boyutlu açı:** Cauchy–Schwarz kosinüs oranını $[-1, 1]$ aralığında tutarak $\theta = \arccos\!\left(\frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}\right) \in [0, \pi]$ açısını tanımlar.

<!--en:468639e4-->
- **Kayan nokta koruması:** Eşdoğrultulu vektörler $1 + 2.2\times 10^{-16}$ değerine yuvarlanabilir; oranları her zaman `np.clip(cos, -1, 1)` içine alın.

<!--en:964e9d13-->
::: {.slide title="Germe, Doğrusal Bağımsızlık, Baz ve Boyut"}

<!--en:7ad73785-->
[Alt Uzaylar]{.kicker}

<!--en:9fdf5347-->
- **Germe ve alt uzaylar:** Tüm doğrusal birleşimlerin kümesi olan $\operatorname{span}(\mathbf{v}_1, \ldots, \mathbf{v}_k) = \{\sum_{i=1}^k a_i \mathbf{v}_i\}$, toplama ve ölçekleme altında kapalıdır ve $\mathbf{0}$ orijininden geçen bir *alt uzay* oluşturur.

<!--en:0d82d0cf-->
- **Doğrusal bağımsızlık:** Hiçbir vektör fazlalık oluşturmadığında, yani $\sum_i a_i \mathbf{v}_i = \mathbf{0}$ veren tek birleşim $a_1 = \cdots = a_k = 0$ olduğunda $\mathbf{v}_1, \ldots, \mathbf{v}_k$ vektörleri doğrusal bağımsızdır.

<!--en:72814f4c-->
- **Baz ve biricik koordinatlar:** Bir $S$ alt uzayının bazı, onu geren doğrusal bağımsız bir kümedir; vektör sayısı $\dim S$ *boyutunu* verir ve her $\mathbf{x} \in S$ biricik $(a_1, \ldots, a_k)$ koordinatlarına sahiptir.

<!--en:6a09de9d-->
::: {.slide title="Doğru Uydurmak Bir Düzlem Üzerine İzdüşüm Yapmaktır"}

<!--en:9d5ad7d6-->
[En Küçük Kareler]{.kicker}

<!--en:acc27e82-->
- **$\mathbb{R}^3$ içindeki aday alt uzay:** $\mathbf{t} = (0, 1, 2)$ zamanlarında $\mathbf{y} = (6, 0, 0)$ verisine $C + Dt$ uydurmak, 2B $S = \operatorname{span}(\mathbf{1}, \mathbf{t})$ düzlemindeki en yakın $C\mathbf{1} + D\mathbf{t}$ vektörünü arar.

<!--en:a3266051-->
- **Diklik denklemleri:** $\mathbf{r} = \mathbf{y} - C\mathbf{1} - D\mathbf{t}$ artığı tüm $S$ düzlemine, dolayısıyla her iki baz vektörüne de dik olmalıdır ($\mathbf{1}\cdot\mathbf{r} = 6 - 3C - 3D = 0$ ve $\mathbf{t}\cdot\mathbf{r} = -3C - 5D = 0$):
  $$3C + 3D = 6 \implies C = 5, \; D = -3$$

<!--en:331334c2-->
- **Çözüm ve hata ayrışımı:** En iyi $5 - 3t$ doğrusu $(5, 2, -1)$ tahmin vektörünü ve $\|\mathbf{y}\|^2 = 36 = 30 + 6$ eşitliğiyle $\mathbf{r} = (1, -2, 1)$ artığını verir.

<!--en:a60abbaa-->
::: {.slide title="Alt Uzay İzdüşüm Matrisi P = QQᵀ"}

<!--en:9d5ad7d6-2-->
[En Küçük Kareler]{.kicker}

<!--en:37ced6b3-->
- **Ortonormal baz matrisi $\mathbf{Q} \in \mathbb{R}^{n \times k}$:** $\mathbf{q}_1, \ldots, \mathbf{q}_k$ sütunları $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$ koşuluyla $S$ alt uzayını gerer.

<!--en:642e838f-->
- **Biricik en yakın nokta:** $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ matrisi $\mathbf{x} - \mathbf{P}\mathbf{x} \perp S$ olacak biçimde $S$ üzerine izdüşüm yapar ve $\|\mathbf{x} - \mathbf{s}\|^2 = \|\mathbf{x} - \mathbf{P}\mathbf{x}\|^2 + \|\mathbf{P}\mathbf{x} - \mathbf{s}\|^2$ ifadesini minimize eder.

<!--en:cac1d6b3-->
- **İzdüşüm operatörü cebiri:** Eşkuvvetli ($\mathbf{P}^2 = \mathbf{P}$) ve simetriktir ($\mathbf{P}^\top = \mathbf{P}$).

<!--en:e0ac8e4d-->
::: {.slide title="Normal Denklemler ve Ortonormal İzdüşüm Karşılaştırması"}

<!--en:9d5ad7d6-3-->
[En Küçük Kareler]{.kicker}

<!--en:7568ce8f-->
- **Normal denklemler:** $\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0} \implies \mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}$.

<!--en:8bc4ca03-->
- **Çözücüler neden QR ayrışımını tercih eder:** $\mathbf{A}^\top\mathbf{A}$ çarpımını kurmak $\kappa(\mathbf{A})$ koşul sayısının karesini alırken, $\mathbf{A} = \mathbf{Q}\mathbf{R}$ ayrışımı koşulluluğu korur.

<!--en:ff4ca9b1-->
::: {.slide title="Gram–Schmidt ve QR Ayrışımı"}

<!--en:3c63ed48-->
[Ortonormalleştirme]{.kicker}

<!--en:7a6282f0-->
- **Ardışık izdüşüm:** $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ üzerindeki izdüşümleri çıkarın ve normalleştirin: $\mathbf{v}_j = \mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\mathbf{q}_i$, $\mathbf{q}_j = \mathbf{v}_j/\|\mathbf{v}_j\|$.

<!--en:daa4d4fb-->
- **Çözümlü $2 \times 2$ çifti:** $\mathbf{a}_1 = (3, 4) \implies \mathbf{q}_1 = (0.6, 0.8)$; $\mathbf{a}_2 = (1, 0) \implies \mathbf{v}_2 = (0.64, -0.48) \implies \mathbf{q}_2 = (0.8, -0.6)$.

<!--en:6da00f6f-->
- **Üst üçgensel $\mathbf{A} = \mathbf{Q}\mathbf{R}$:** Adımları tersine çevirmek $r_{ij} = \mathbf{q}_i\cdot\mathbf{a}_j$ ($i \le j$) elemanlarını verir.

<!--en:286e457d-->
::: {.slide title="Elle Gram–Schmidt ve Householder QR Karşılaştırması"}

<!--en:3c63ed48-2-->
[Ortonormalleştirme]{.kicker}

<!--en:7b10f373-->
İki adımlı Gram–Schmidt dikleştirme hesabımızı `np.linalg.qr` ile karşılaştırmak, her ikisinin de sütun işaret değişimlerine kadar aynı ortonormal bazı kurduğunu doğrular:

<!--en:b997392c-->
**Kayan noktada yansımalar:** Sayısal kütüphaneler $\mathbf{A} = \mathbf{Q}\mathbf{R}$ ayrışımını klasik Gram–Schmidt çıkarmaları yerine Householder yansımalarıyla hesaplayarak sütunlar neredeyse eşdoğrultulu olduğunda bile makine hassasiyetinde dikliği korur.

<!--en:dad93edf-->
::: {.slide title="Yüksek Boyutlu Uzayda Kosinüs Benzerliği"}

<!--en:2c8c006e-->
[Yüksek Boyutlu Geometri]{.kicker}

<!--en:fcad341a-->
- **Ölçekten bağımsız doğrultu ölçütü:** $\cos\theta = (\mathbf{v}\cdot\mathbf{w})/(\|\mathbf{v}\|\|\mathbf{w}\|) \in [-1, 1]$ kosinüs benzerliği salt doğrultu hizalanmasını ölçer.

<!--en:58e0fc94-->
- **Parlaklık değişmezliği:** Bir görüntüyü $10\%$ düzeyine kısmak Öklid uzaklığını değiştirir ancak $\cos\theta = 1$ değerini korur.

<!--en:bbc6f58c-->
- **Erişim ve dikkat karşılaştırması:** Karşılaştırmalı öğrenme (SimCLR, CLIP) vektörleri normalleştirirken, dikkat mekanizması $\mathbf{q}\cdot\mathbf{k}/\sqrt{d}$ kullanır.

<!--en:f448c7b3-->
::: {.slide title="ℝᵈ İçindeki Rastgele Doğrultular Neredeyse Diktir"}

<!--en:b61e1bca-->
[Ölçü Yoğunlaşması]{.kicker}

<!--en:4ad33aaa-->
- **İzotropik referans:** Bir $\mathbf{u} \in \mathbb{R}^d$ birim vektörünü sabitleyin ve $\mathbf{v}$ vektörünü birim küreden düzgün dağılımla çekin. Döndürme değişmezliği uyarınca $\mathbf{u} = \mathbf{e}_1$ alınırsa $\cos\theta = v_1$ olur.

<!--en:6c0b2989-->
- **Ortalama ve varyans:** İşaret simetrisi $\mathbb{E}[\cos\theta] = \mathbb{E}[v_1] = 0$ verir ve $\sum_{i=1}^d v_i^2 = 1$ üzerindeki koordinat simetrisi $d\,\mathbb{E}[v_1^2] = 1$ eşitliğini zorunlu kılar:
  $$\operatorname{Var}(\cos\theta) = \mathbb{E}[v_1^2] = \frac{1}{d}$$

<!--en:f6f01709-->
- **Yoğunlaşma iğnesi:** Tipik rastgele kosinüsler $1/\sqrt{d}$ gibi ölçeklenir ($\mathbb{R}^{784}$ içinde $\approx 0.036$) ve $0$ ($90^\circ$) etrafında dar bir sivri uca çöker.

<!--en:da8845d5-->
::: {.slide title="Rastgele ve Gerçek Görüntü Kosinüslerinin Benzetimi"}

<!--en:b61e1bca-2-->
[Ölçü Yoğunlaşması]{.kicker}

<!--en:9e0232b9-->
Standart Gauss vektörlerini normalleştirmek $1/\sqrt{784} \approx 0.036$ yayılımını doğrularken, gerçek Fashion-MNIST test görüntüleri çok farklı davranır:

<!--en:0b9f0e27-->
::: {.slide title="Rastgele ve Gerçek Görüntü Kosinüslerinin Benzetimi (Devamı)"}

<!--en:b61e1bca-3-->
[Ölçü Yoğunlaşması]{.kicker}

<!--en:afc91a62-->
::: {.slide title="Gerçek Veriler İzotropik Referanstan Neden Sapar?"}

<!--en:dd90cc28-->
[Veri Geometrisi]{.kicker}

<!--en:e90f7b36-->
- **Pozitif ortant kayması ($\approx 0.60 \pm 0.18$):** $[0, 1]^{784}$ içindeki ham pikseller, nokta çarpımlarının hiçbir zaman negatif olmadığı negatif olmayan ortantta yer alır.

<!--en:ec842e69-->
- **Merkezleme sonrası düşük etkin boyut ($\approx 0.00 \pm 0.34$):** Ortalama görüntüyü çıkarmak kosinüsleri $0$ etrafında merkezler, ancak $0.34$ yayılımı $d_{\text{eff}} = 1/0.34^2 \approx 8.6$ boyuta karşılık gelir.

<!--en:d4d1d8aa-->
- **Erişim kıyaslama kuralı:** Kosinüsleri her zaman *aynı* veri dağılımından seçilen rastgele çiftlerle karşılaştırın.

<!--en:7afc305b-->
::: {.slide title="Nokta Çarpımı Dikkati Neden √d Değerine Böler?"}

<!--en:ab6d2e14-->
[Transformer Geometrisi]{.kicker}

<!--en:eab1533c-->
- **Varyans büyümesi ($\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = d$):** Birim varyanslı bağımsız elemanlar için ilişkisiz $d$ adet $q_i k_i$ çarpımı toplanarak $\sqrt{d}$ standart sapmasını verir.

<!--en:1120da0b-->
- **Softmax doygunluğunu önleme:** $d = 64$ için ham puanların standart sapması $\sigma = 8$ olup $1\sigma$ farkı ağırlıkları $(0.9997, 0.0003)$ noktasına iter; $\sqrt{d} = 8$ değerine bölmek $(0.73, 0.27)$ dengesini geri kazandırır.

<!--en:6e319573-->
- **$n$ anahtar üzerinde erişim eşiği:** Rastgele $n$ anahtar arasındaki maksimum arka plan kosinüsü $\sqrt{2\ln n / d}$ gibi ölçeklenir.

<!--en:eb0e7757-->
::: {.slide title="Hiperdüzlemler ve Sınıra Olan İşaretli Uzaklık"}

<!--en:a376ac07-->
[Doğrusal Karar Sınırları]{.kicker}

<!--en:2e7febb2-->
- **Hiperdüzlem denklemi:** $\mathbb{R}^d$ içinde $\mathbf{w} \neq \mathbf{0}$ normali ve $b$ kaymasıyla $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$, uzayı iki yarı uzaya ($\gtrless 0$) bölen $(d-1)$ boyutlu düz bir tabakadır.

<!--en:c2267dda-->
- **İşaretli uzaklık formülü:** Hiperdüzlem üzerinde herhangi bir $\mathbf{x}_0$ noktası ($\mathbf{w}\cdot\mathbf{x}_0 = -b$) seçip $\mathbf{x} - \mathbf{x}_0$ farkını $\mathbf{w}$ üzerine izdüşürmek şu sonucu verir:
  $$\text{dist}(\mathbf{x}) = \frac{\mathbf{w}\cdot(\mathbf{x} - \mathbf{x}_0)}{\|\mathbf{w}\|} = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$$

<!--en:09a59ef3-->
- **Geometrik marj:** $y \in \{-1, +1\}$ etiketi için $y(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$ marjı doğru sınıflandırmada pozitiftir ve $(\mathbf{w}, b) \mapsto (c\mathbf{w}, cb)$ altında ölçekten bağımsızdır.

<!--en:82739b85-->
::: {.slide title="En Yakın Ortalama Sınıflandırması Tek Bir Hiperdüzlemdir"}

<!--en:61e48d66-->
[Doğrusal Sınıflandırıcılar]{.kicker}

<!--en:8dbf045f-->
- **Karesel terimin sadeleşmesi:** $\|\mathbf{x} - \bar{\mathbf{x}}_1\|^2 < \|\mathbf{x} - \bar{\mathbf{x}}_0\|^2$ eşitsizliğinde $\|\mathbf{x}\|^2$ her iki taraftan sadeleşir.

<!--en:5eb1a43a-->
- **Orta dikme:** $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ normali ve $b = -\mathbf{w}\cdot\tfrac{1}{2}(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$ orta nokta kayması, tişört ve pantolon ayrımında $92\%$ doğruluğa ulaşır.

<!--en:5470f574-->
::: {.slide title="İşaretli Uzaklık Histogramı ve Sınıf Örtüşmesi"}

<!--en:445e312d-->
[Hata Analizi]{.kicker}

<!--en:c26972f0-->
- **$\mathbf{w}$ boyunca 1B izdüşüm:** Tüm $2{,}000$ test görüntüsünü $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ normali üzerine izdüşürmek, $784$ piksellik her görüntüyü sınırdan olan $(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$ işaretli uzaklığına sıkıştırır.

<!--en:981006e8-->
- **$\mp\|\mathbf{w}\|/2 \approx \mp 3.2$ noktasındaki sınıf ortalamaları ($\mp 4$ yakınında tepeler):** Tişörtler negatif tarafta geniş bir tümsek ($\sigma \approx 2.4$), pantolonlar ise pozitif tarafta daha keskin bir tepe ($\sigma \approx 1.7$) oluşturur.

<!--en:5ac9a725-->
- **Kuyruk örtüşmesi ($169$ hata):** Sınır her sınıf merkezinden $1.4\sigma$ ile $1.9\sigma$ uzakta durduğu için kuyruklar sıfırı aşar ($101$ tişört ve $68$ pantolon yanlış sınıflandırılır).

<!--en:2e2673f0-->
::: {.slide title="En Yakın Ortalama Yüksek Varyanslı Çiftlerde Neden Başarısız Olur?"}

<!--en:fecb6f23-->
[Sınıflandırıcı Sınırları]{.kicker}

<!--en:6621ae01-->
- **Sinyal-yayılım oranı:** Orta nokta kuralı yalnızca $\bar{\mathbf{x}}_0, \bar{\mathbf{x}}_1$ sınıf merkezlerine bakar ve her bir bulutun $\mathbf{w}$ boyunca ne kadar geniş yayıldığını göz ardı eder:

<!--en:36b1ca05-->
- **$92\%$ düzeyinden $72\%$ düzeyine düşüş:** Görsel olarak benzer giysilerde (tişört ile gömlek, kazak ile palto) $\|\mathbf{w}\|/2$ yarı uzaklığı $0.6\sigma$–$1.0\sigma$ aralığına daralarak her iki bulutu da ortadan keser.

<!--en:f189fd46-->
- **Üst üste dizilmiş hiperdüzlemler olarak katmanlar:** Doğrusal bir $\mathbf{A}\mathbf{x} + \mathbf{b}$ katmanı paralel olarak $m$ hiperdüzlem puanı hesaplar (her satır için bir tane); Fisher ayıracı, softmax regresyonu veya derin gösterimler yoluyla öğrenme ise normalleri yüksek varyanslı doğrultulardan uzağa eğer.

<!--en:7ed1e7fb-->
::: {.slide title="Kavram Kontrolü: İzdüşümler, Kosinüsler ve Hiperdüzlemler"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:6bb59b70-->
1. **İzdüşüm ve Pisagor:** $\mathbf{v} = (3, 2)$ vektörünü $\mathbf{w} = (2, 1)$ üzerine izdüşürün, $\mathbf{r}$ artığını bulun ve $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$ eşitliğini doğrulayın.

<!--en:327acaa2-->
2. **Dikkat ölçeklemesi:** Boyutu $d = 100$ ve sorgu/anahtar elemanları birim varyanslı olan bir Transformer başlığında, ölçekleme öncesinde ham $\mathbf{q}\cdot\mathbf{k}$ nokta çarpımlarının standart sapması nedir?

<!--en:fc0cdb87-->
3. **Hiperdüzlem satır görünümü:** $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ ve $\mathbf{x} = (2, -1)$ için $\mathbf{x}$ noktasının $\mathbf{A}$ satırları tarafından tanımlanan orijin hiperdüzlemlerine olan işaretli uzaklıkları nelerdir?

<!--en:c334d885-->
**Yanıtlar:**
**1.** $t^\star = \frac{8}{5} = 1.6$, dolayısıyla $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = (3.2, 1.6)$ ve $\mathbf{r} = (-0.2, 0.4)$ olup $\mathbf{r}\cdot\mathbf{w} = 0$ ve $13 = 12.8 + 0.2$ sağlanır.
**2.** $\operatorname{Std}(\mathbf{q}\cdot\mathbf{k}) = \sqrt{d} = 10$ olur; dikkat mekanizmasının puanları $\sqrt{100} = 10$ değerine bölmesinin nedeni budur.
**3.** Satır 1, $\mathbf{a}_1\cdot\mathbf{x} = 0$ verir (doğrudan 1. hiperdüzlemin üzerindedir); Satır 2, $\mathbf{a}_2\cdot\mathbf{x} = -5$ verir, dolayısıyla işaretli uzaklık $-5/\sqrt{10} \approx -1.58$ olur.

<!--en:a1a0ae70-->
::: {.slide title="Özet: Vektörler, Açılar ve İzdüşümler"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:f51ab8b6-->
| Kavram | Matematiksel formül | Temel özellik / derin öğrenmedeki rolü |

<!--en:c3d67178-->
| **Doğru izdüşümü** | $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$ | Artık $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$; Pisagor $\|\mathbf{v}\|^2 = \|\operatorname{proj}\|^2 + \|\mathbf{r}\|^2$ |

<!--en:f162a735-->
| **Cauchy–Schwarz ve açı** | $|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\|\mathbf{w}\|$, $\cos\theta = \frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}$ | Her boyutta kosinüsü $[-1, 1]$ içinde tutar; kayan nokta aritmetiğinde $[-1, 1]$ aralığına kırpın |

<!--en:8937a78b-->
| **Alt uzay izdüşüm operatörü** | $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ ($\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$) | $S$ içindeki biricik en yakın nokta; eşkuvvetli ($\mathbf{P}^2 = \mathbf{P}$) ve simetrik ($\mathbf{P}^\top = \mathbf{P}$) |

<!--en:e358e2c3-->
| **En küçük kareler ve QR** | $\mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}$, $\mathbf{A} = \mathbf{Q}\mathbf{R}$ | Gram–Schmidt / Householder QR, normal denklemlerde $\kappa(\mathbf{A})$ karesinin alınmasını önler |

<!--en:70268dc5-->
| **$\mathbb{R}^d$ içinde rastgele kosinüsler** | $\mathbb{E}[\cos\theta] = 0$, $\operatorname{Var}(\cos\theta) = 1/d$ | Rastgele doğrultular diklikten $\pm 1/\sqrt{d}$ kadar sapar; dikkat mekanizması $1/\sqrt{d}$ ile ölçekler |

<!--en:fc4fcee6-->
| **Hiperdüzlem ve en yakın ortalama** | $\text{dist}(\mathbf{x}) = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$, $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ | Orta dikme tişört ve pantolonlarda $92\%$ başarı sağlar; doğrusal katmanlar $m$ hiperdüzlemi üst üste dizer |
