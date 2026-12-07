<!--en:a44c40a3-->
# Doğrusal Regresyon

<!--en:1fb08372-->
Bir evin satış fiyatını taban alanı ve yaşından tahmin etmek istediğinizi varsayın. Bir girdiyi ayrık bir kategoriye atayan sınıflandırmanın aksine *regresyon* sürekli bir sayısal büyüklüğü tahmin eder. Nicel girdileri sayısal bir çıktıya eşleyen bir kural bulmanın iki yüzyıllık seçkin bir geçmişi vardır. 1805'te Adrien-Marie Legendre gürültülü gökbilim gözlemlerinden kuyrukluyıldız yörüngelerini belirlemek üzere *en küçük kareler yöntemini* yayımladı :cite:`Legendre.1805`; dört yıl sonra Carl Friedrich Gauss hangi ölçüm hatası dağılımının en küçük kareler uyumunu en olası kılacağını sorarak en küçük kareleri olasılık kuramına oturttu ve Gauss dağılımına ulaştı :cite:`Gauss.1809` (yöntemi daha 1801'de yeni keşfedilen cüce gezegen Ceres güneş parıltısının ardında kaybolduktan sonra yerini yeniden saptamak için zaten kullanmıştı).

<!--en:efe96852-->
Günümüzde regresyon klinik risk puanlamasından talep öngörüsüne ve nesne algılayıcılarının sınırlayıcı kutu başlıklarına kadar her şeye güç verir. Daha da iyisi, tahminin girdilerin bir afin bileşimi olduğu *doğrusal regresyon*, derin öğrenmenin hemen her temel kavramını tamamen elle çözümlenebilecek kadar yalın bir ortamda tanıtır. Bir hesaplama çizgesi olarak bakıldığında doğrusal regresyon tek bir yapay nörondur: tek çıktı birimli bir *tam bağlı katmandır*. Bu bölümde modeli ve karesel kaybı formüle ediyor, problemi hem normal denklemler yoluyla analitik olarak hem de derin öğrenmenin temel taşı olan *mini yığınlı stokastik gradyan inişi* yoluyla yinelemeli olarak çözüyor, vektörleştirilmiş dizi işlemlerini Python döngülerine karşı kıyaslıyor ve kayıp fonksiyonunu farklı gürültü dağılımları altındaki maksimum olabilirlik tahminiyle ilişkilendiriyoruz.

<!--en:12b218dc-->
## Model ve Kayıp

<!--en:2d4aff8a-->
### Öznitelikler ve Etiketler

<!--en:aa614115-->
Bir evin satış fiyatını alanından (metrekare cinsinden) ve yaşından (yıl cinsinden) tahmin etmek için geçmiş satışlardan oluşan bir *eğitim veri kümesi* toplarız. Bu kayıttaki her ev bir *örnektir* (*veri noktası* veya *gözlem* olarak da adlandırılır). Tahmin etmeyi amaçladığımız büyüklük, yani burada fiyat *etikettir* (veya *hedef*), tahmini dayandırdığımız ölçülebilir nitelikler (alan ve yaş) ise *özniteliklerdir* (veya *ortak değişkenler*).

<!--en:09a4dd4d-->
Veri kümemizin $n$ örnek içerdiğini varsayalım. Bunları $i \in \{1, \ldots, n\}$ ile indeksleyerek $i^{\textrm{th}}$ evin öznitelik vektörünü $\mathbf{x}^{(i)} = (x_1^{(i)}, x_2^{(i)})^\top \in \mathbb{R}^2$ ve gözlenen satış fiyatını $y^{(i)} \in \mathbb{R}$ ile yazarız. Daha genel olarak her örnek $d$ öznitelikle betimlendiğinde $\mathbf{x}^{(i)} \in \mathbb{R}^d$ olur ve tam veri kümesi $\{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$ çiftlerinden oluşur.

<!--en:80932ea8-->
### Doğrusal Model

<!--en:c7eea090-->
Her gözetimli öğrenme yöntemi bir *model sınıfıyla*, yani öznitelikleri tahminlere eşleyen parametreli bir fonksiyon ailesiyle başlar. Doğrusallık varsayımı hedefin özniteliklerin ağırlıklı bir toplamı artı bir kayma terimiyle yaklaşıklanabileceğini öne sürer:

<!--en:868111f1-->
Burada $w_{\textrm{area}}$ ve $w_{\textrm{age}}$ *ağırlıklar*, $b$ ise *ek girdidir* (*kayma* veya *kesim noktası* olarak da adlandırılır). Her ağırlık kendi özniteliğinin marjinal etkisini (yaş sabit tutulurken fazladan her metrekare taban alanı başına tahmini fiyatın ne kadar değiştiğini) belirlerken, $b$ ek girdisi tüm öznitelikler sıfır olduğunda tahmini sabitler. Gerçek hiçbir evin alanı sıfır olmasa bile $b$ terimini tutmak zorunludur: onsuz uydurulan düzlem başlangıç noktasından geçmeye zorlanır ve bu da modelimizin ifade edebileceği fonksiyonları ağır biçimde kısıtlar. Kesin konuşmak gerekirse :eqref:`eq_price-area` ifadesi özniteliklerin bir *afin* fonksiyonudur (doğrusal bir dönüşüm artı sabit bir öteleme), ancak makine öğrenmesi yazını bunu evrensel olarak doğrusal model diye adlandırır.

<!--en:a2a0b3c9-->
$d$ öznitelikle modelin $\hat{y}$ tahmini (şapka işareti tahmini gözlenen $y$ etiketinden ayırır) şu biçimi alır:

<!--en:0c9479d2-->
burada $\mathbf{w} = (w_1, \ldots, w_d)^\top \in \mathbb{R}^d$ ağırlıkları tek bir sütun vektöründe toplar. Modeli tüm $n$ örnek üzerinde aynı anda değerlendirdiğimizde $\mathbf{x}^{(i)}$ öznitelik vektörlerini $\mathbf{X} \in \mathbb{R}^{n \times d}$ *tasarım matrisinin* satırları olarak, $\hat{y}^{(i)}$ tahminlerini ise $\hat{\mathbf{y}} \in \mathbb{R}^n$ sütun vektöründe üst üste dizeriz:

<!--en:4a372166-->
burada skaler ek girdi $b$, yayınlama yoluyla (:numref:`subsec_broadcasting`) $\mathbf{X}\mathbf{w}$ çarpımının her bileşenine eklenir. :numref:`fig_linreg_design_matrix` ilgili şekilleri gösterir. En iyi doğrusal tahminciyi aramak artık $\hat{\mathbf{y}}$ vektörünü gözlenen $\mathbf{y} = (y^{(1)}, \ldots, y^{(n)})^\top$ etiketlerine olabildiğince yaklaştıran $(\mathbf{w}, b) \in \mathbb{R}^d \times \mathbb{R}$ parametrelerini bulmaya indirgenir. Öznitelikler ile etiketler arasındaki gerçek ilişki yalnızca yaklaşık olarak doğrusal olduğunda ve ölçülmeyen etmenler ve ölçüm gürültüsüyle kirlendiğinde bile doğrusal bir model çoğu zaman hızlı, yorumlanabilir ve şaşırtıcı derecede rekabetçi bir temel oluşturur.

<!--en:e6dfb56a-->
![$n = 6$ örnek ve $d = 3$ öznitelik için çizilen $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ içindeki şekiller. $\mathbf{X}$ matrisinin her satırı bir örnektir ve gölgeli $\hat{\mathbf{y}}$ vektörünün bir elemanını üretir; $\mathbf{w}$ sütun başına bir ağırlık tutar ve skaler $b$ tüm $n$ elemana yayınlanır.](../img/mdl-linreg-design-matrix.svg)

<!--en:99405d98-->
### Karesel Kayıp

<!--en:6bbf30e3-->
En iyi parametreleri aramaya başlamadan önce herhangi bir aday $(\mathbf{w}, b)$ çiftinin gözlenen etiketleri ne kadar kötü ıskaladığını ölçen nicel bir ölçüye ihtiyacımız vardır. Bir *kayıp fonksiyonu*, $\hat{y}$ tahmini ile gerçek $y$ arasındaki farka negatif olmayan bir ceza atar ve ikisi çakıştığında sıfır olur. Regresyon için standart seçim *karesel hatadır*:

<!--en:84734df4-->
$\frac{1}{2}$ çarpanı yalnızca cebirsel bir kolaylıktır: karenin türevini aldığımızda aşağı inen $2$ çarpanını sadeleştirir ve en küçüğün konumunu değiştirmez. $\hat{y}^{(i)} - y^{(i)}$ farkının karesi alındığından eşit büyüklükteki fazla ve eksik tahminler bakışımlı biçimde cezalandırılırken, büyük sapmalar küçük sapmalardan çok daha ağır cezalandırılır: $3$ birim sapan bir tahmin, $1$ birim sapan bir tahminin dokuz katı kayba uğrar. Geometrik olarak (:numref:`fig_fit_linreg`), her $\hat{y}^{(i)} - y^{(i)}$ artığı veri noktası ile regresyon doğrusu arasındaki dikey uzaklıktır ve $2\,l^{(i)}$ bu dikey doğru parçası üzerine kurulan karenin alanıdır.

<!--en:be0f99a5-->
![Dikey artıkların kareleri toplamını en aza indirerek veriye bir doğru uydurma.](../img/fit-linreg.svg)

<!--en:1f3914e9-->
$(\mathbf{w}, b)$ ikilisini $n$ örnekten oluşan tüm eğitim kümesi genelinde puanlamak için örnek bazındaki kayıpların ortalamasını alarak görgül *kaybı* (veya *maliyeti* / *amaç fonksiyonunu*) oluştururuz:

<!--en:972a26e2-->
$n$ sayısına bölmek amaç fonksiyonunu örnek başına ölçeğe oturtur; böylece veri kümesi büyüklüğünü iki katına çıkarmak kaybın veya gradyanlarının sayısal büyüklüğünü iki katına çıkarmaz. Modeli eğitmek şu optimizasyon problemini çözmek demektir:

<!--en:08c6aeae-->
Hataların karesi alındığından $10$ birim sapan bir tahmin $1$ birim sapan bir tahminin yüz katı ceza alır; dolayısıyla tek bir bozulmuş etiket bile uyuma egemen olabilir. Bunun ne denli şiddetli olduğunu görmek için $y = 2x$ doğrusu üzerine yirmi nokta yerleştirelim, (bir veri girişi yazım hatasının yapabileceği gibi) tek bir etiketi $y^{(6)} = 10{,}000$ değerine bozalım ve başlangıç noktasından geçen bir $\hat{y} = wx$ doğrusunu iki yolla uyduralım: önce kapalı biçimli karesel kayıp en küçükleyicisi $w = \sum_i x^{(i)} y^{(i)} / \sum_i (x^{(i)})^2$ ile, ardından ince bir aday eğim ızgarası üzerinde $\frac{1}{n}\sum_i |w x^{(i)} - y^{(i)}|$ *ortalama mutlak hatasını* en aza indirerek:

<!--en:5520ff09-->
Yirmi noktadan bozulmuş tek bir nokta karesel kayıp eğimini $2.00$ değerinden ta $22.88$ değerine savururken, mutlak hata eğimi $2.00$ noktasından hiç kıpırdamaz. Karesel kayıp altında yaklaşık $10{,}000$ büyüklüğündeki tek bir hata on dokuz temiz noktanın birleşik çekimini bastırır; mutlak hata altında ise çekimi yalnızca doğrusal büyür, böylece on dokuz temiz nokta onu kolayca geride bırakır. Hangi davranışın arzu edilir olduğu etiketlerimizde ne tür bir gürültü beklediğimize bağlıdır; bu soruyu :numref:`subsec_normal_distribution_and_squared_loss` içinde ilk ilkelerden hareketle yanıtlıyoruz.

<!--en:c632279b-->
## Kaybı En Aza İndirme

<!--en:d165ae79-->
$d$ öznitelik ve $n$ örnek varken $(\mathbf{w}^*, b^*)$ ikilisini nasıl buluruz? Doğrusal regresyon, makine öğrenmesinde hem tam kapalı biçimli bir formüle hem de ölçeklenebilir yinelemeli bir optimize ediciye izin veren çok az sayıdaki modelden biridir. İkisini karşılaştırmak derin öğrenmenin neden ezici biçimde yinelemeli gradyan yöntemlerini tercih ettiğini ortaya koyar.

<!--en:e0f552db-->
### Normal Denklemler

<!--en:336a4300-->
İlk olarak tasarım matrisine sabit bir $1$'ler sütunu ekleyerek skaler $b$ ek girdisini ağırlık vektörünün içine soğurabiliriz: her girdi $(\mathbf{x}^{(i)}, 1)^\top \in \mathbb{R}^{d+1}$ ve parametre vektörü $(\mathbf{w}, b)^\top \in \mathbb{R}^{d+1}$ haline gelir (ya da eşdeğer biçimde hem $\mathbf{X}$ hem de $\mathbf{y}$ büyüklüklerini örneklem ortalamaları etrafında merkezleyebiliriz; bkz. :exref:`ex_linear-regression-centering` alıştırması). $\mathbf{X}$ ve $\mathbf{w}$ değişkenlerini bu genişletilmiş gösterimde yazdığımızda kayıp doğrudan şöyle olur:

<!--en:767b83e5-->
$\mathbf{X}^\top\mathbf{X}$ tersinir olduğu sürece (bu koşul ancak ve ancak $\mathbf{X}$ sütunları doğrusal bağımsız olduğunda sağlanır ve $n \geq d$ gerektirir) hiç türev almadan tam kareye tamamlayarak salt cebirle bütünsel en küçüğü bulabiliriz. $\mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}} = \mathbf{X}^\top\mathbf{y}$ olacak biçimde $\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$ tanımlayalım. Normun içinde $\mathbf{X}\hat{\mathbf{w}}$ terimini ekleyip çıkararak kareyi açmak şu bağıntıyı verir:

<!--en:3ea1556e-->
Sondaki çapraz terime bakın:

<!--en:9d1e0b82-->
Bu terim *her* $\mathbf{w}$ için özdeş olarak sıfırlanır. Geriye negatif olmayan iki karesel normun toplamı kalır. İlk terim olan $\|\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}\|_2^2$ hiçbir biçimde $\mathbf{w}$ vektörüne bağlı değildir; ikinci terim olan $\|\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2$ ise ($\mathbf{X}$ tam sütun kerteli olduğundan) ancak ve ancak $\mathbf{w} = \hat{\mathbf{w}}$ olduğunda sıfırdır. Dolayısıyla $\hat{\mathbf{w}}$ tekil bütünsel en küçükleyicidir. Aynı bağıntıya kalkülüs yoluyla $\nabla_{\mathbf{w}} L(\mathbf{w}) = -\frac{1}{n}\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w})$ gradyanını sıfıra eşitleyerek de ulaşabilirdik; bu da klasik *normal denklemleri* üretir:

<!--en:c69aa201-->
$\mathbf{X}$ sütunları doğrusal bağımlı olduğunda (örneğin iki öznitelik yedekli olduğunda ya da $d > n$ iken) $\mathbf{X}^\top\mathbf{X}$ tekildir: bir en küçük kareler en küçükleyicisi yine vardır ama sonsuz sayıda ağırlık vektörü aynı en küçük kayba ulaşır (:exref:`ex_linear-regression-singular-design-matrix` alıştırması).

<!--en:9b7f0e80-->
Kodda $(\mathbf{X}^\top\mathbf{X})^{-1}$ tersini neredeyse hiçbir zaman açıkça oluşturmamalısınız; özel en küçük kareler çözücüleri (`lstsq`) benzer bir maliyetle sayısal açıdan çok daha kararlı olan QR veya SVD çarpanlarına ayırmalarını kullanır. Normal denklemleri :numref:`sec_calculus` içindeki üç noktalı doğru modeli üzerinde doğrulayalım: girdiler $0, 1, 2$, etiketler $1, 1, 0$ ve genişletilmiş satırlar $(1, \textrm{input})$ olsun; böylece $\hat{\mathbf{w}} = (w_1, w_2)^\top = (7/6, -1/2)^\top$ önce kesim noktasını, ardından eğimi tutar. Ayrıca $\mathbf{r} = \mathbf{X}\hat{\mathbf{w}} - \mathbf{y} = (1/6, -1/3, 1/6)^\top$ artık vektörünün `float32` hassasiyetine kadar $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$ koşulunu sağladığını da kontrol ediyoruz:

<!--en:0e7c244a-->
### İzdüşüm Olarak En Küçük Kareler

<!--en:73ad7360-->
Bunlara neden *normal* denklemler denir? Sıfırlanan çapraz terimiyle :eqref:`eq_linreg-pythagoras` özdeşliği tam anlamıyla $\mathbb{R}^n$ içindeki Pisagor teoremidir (:numref:`fig_linreg_projection`). $\mathbf{w}$ vektörü $\mathbb{R}^d$ üzerinde değiştikçe olası $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ tahmin vektörleri $\mathbb{R}^n$ içinde $d$ boyutlu bir altuzayı, yani $\mathbf{X}$ matrisinin sütun uzayını (veya gerdiği uzayı) tarar. Gözlenen $\mathbf{y} \in \mathbb{R}^n$ etiket vektörü genellikle bu altuzayda yer almaz; çünkü $d$ öznitelik sütununun hiçbir doğrusal bileşimi gürültülü $n$ gözlemin tamamını yeniden üretemez.

<!--en:86d49cf6-->
![$\mathbb{R}^n$ içinde dik izdüşüm olarak en küçük kareler. $\mathbf{X}$ matrisinin sütun uzayı her $\mathbf{X}\mathbf{w}$ tahmin vektörünü içerir; $\mathbf{y}$ noktasına en yakın nokta, $\mathbf{y} - \hat{\mathbf{y}}$ artığı $\mathbf{X}$ matrisinin her sütununa dik (normal) olan $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$ dik izdüşümüdür.](../img/mdl-linreg-projection.svg)

<!--en:d6457e04-->
$\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2$ normunu en aza indirmek, $\mathbf{X}$ sütun uzayında Öklid uzaklığı bakımından $\mathbf{y}$ noktasına en yakın olan $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$ noktasını bulmak demektir. Temel geometri uyarınca düz bir altuzaydaki en yakın nokta $\mathbf{y}$ vektörünün o altuzay üzerindeki *dik izdüşümüdür*: $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ fark vektörü $\mathbf{X}$ matrisinin her sütununa dik (*normal*) olan tekil noktadır. $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ vektörünün tüm $\mathbf{X}$ sütunlarına dik olması koşulu $\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) = \mathbf{0}$ biçiminde yazılır; bu da normal denklemlerden başkası değildir.

<!--en:f52725f6-->
### Mini Yığınlı Stokastik Gradyan İnişi

<!--en:0732eeac-->
Doğrusal regresyonun tek satırlık analitik bir çözümü varsa neden burada durmayalım? Çağdaş derin öğrenme genelinde kapalı biçimli çözümleri devre dışı bırakan iki engel vardır:

<!--en:dc824a33-->
1. **Hesaplama ölçeklemesi:** $\mathbf{X}^\top\mathbf{X} \in \mathbb{R}^{d \times d}$ matrisini oluşturmak $O(nd^2)$ işlem, $d \times d$ doğrusal sistemi çözmek ise $O(d^3)$ işlem tutar. Bir veri kümesinde milyonlarca örnek ve bir modelde milyonlarca ya da milyarlarca parametre varken $d \times d$ boyutlu bir matrisi saklamak veya tersini almak bütünüyle olanaksızdır.

<!--en:8908cc97-->
2. **Doğrusal olmama:** Karesel kaybı başka bir amaç fonksiyonuyla (:numref:`chap_classification` içindeki çapraz entropi gibi) değiştirdiğimiz ya da doğrusal olmayan gizli katmanları üst üste dizdiğimiz anda (:numref:`chap_perceptrons`) kapalı biçimli hiçbir çözüm kalmaz.

<!--en:e7daf21a-->
Bunun yerine hemen her derin öğrenme modelini *gradyan inişi* ve onun stokastik türevleriyle yinelemeli olarak eğitiriz. :numref:`sec_calculus` içinden $\nabla L(\mathbf{w}, b)$ gradyanının kaybın en dik artış yönünü gösterdiğini hatırlayın. *Ters* yönde adım atmak kaybı azaltır; ancak tam gradyanı $\nabla L(\mathbf{w}, b) = \frac{1}{n}\sum_{i=1}^n \nabla l^{(i)}(\mathbf{w}, b)$ hesaplamak tek bir parametre adımı atmak için bile tüm $n$ eğitim örneği üzerinde bir geçiş gerektirir. $n = 10^7$ olduğunda tam yığınlı gradyan inişi son derece yavaştır ve istatistiksel açıdan savurgandır; çünkü rastgele seçilmiş 100 örnek üzerindeki ortalama gradyan bile 10 milyon örnek üzerindeki ortalamanın zaten işe yarar bir tahminidir. Bu tahminin ne kadar doğru olduğu çekildiği veri kümesinin büyüklüğüne değil, örneklemin büyüklüğüne bağlıdır.

<!--en:78262fff-->
*Mini yığınlı stokastik gradyan inişi* (mini yığınlı SGD) bu istatistiksel yedeklilikten yararlanır. Her $t$ adımında $|\mathcal{B}|$ örnekten oluşan küçük bir rastgele *mini yığın* $\mathcal{B}_t \subset \{1, \ldots, n\}$ çeker, kayıp gradyanlarının yalnızca $\mathcal{B}_t$ üzerinden ortalamasını alır ve parametreleri pozitif bir $\eta > 0$ *öğrenme oranıyla* (adım büyüklüğüyle) güncelleriz:

<!--en:b6a9571e-->
$\mathcal{B}_t$ eğitim kümesinden birörnek örneklendiğinden mini yığın gradyanı, standart hatası $1/\sqrt{|\mathcal{B}|}$ hızıyla azalan gerçek tam yığın gradyanının bir *yansız tahmin edicisidir*. :eqref:`eq_mse` ile verilen karesel kayıp altındaki doğrusal regresyon için $l^{(i)} = \frac{1}{2}(\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)})^2$ ifadesinin açıkça türevini almak şu güncelleme kuralını verir:

<!--en:c4521f1e-->
Her terimin ne yaptığına bakın: $\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)}$ skaleri $i$. örnekteki işaretli tahmin hatasıdır. Model fazla tahminde bulunursa ($\hat{y}^{(i)} > y^{(i)}$), güncelleme $\mathbf{w}$ vektöründen $\mathbf{x}^{(i)}$ girdisinin bir katını çıkarır ve $b$ değerini aşağı iterek bir sonraki tahmini $y^{(i)}$ hedefine yaklaştırır. Kavramsal ayrıma da dikkat edin: $\mathbf{w}$ ve $b$ optimizasyonla öğrenilen *model parametreleridir*, buna karşılık mini yığın büyüklüğü $|\mathcal{B}|$ ile öğrenme oranı $\eta$ eğitim başlamadan önce seçilen (ve :numref:`sec_generalization_basics` içinde tartıştığımız üzere ayrılmış doğrulama verisi üzerinde ayarlanan) *hiperparametrelerdir*.

<!--en:8d67b747-->
### Gradyan Gürültüsü ve Öğrenme Oranı

<!--en:949f19e0-->
Mini yığınlı SGD yörüngesi tam yığınlı gradyan inişiyle nasıl karşılaştırılır? En küçük kareler çözümü $\hat{\mathbf{w}}$ etrafındaki görgül kayıp $L(\mathbf{w})$ eşyükselti eğrilerini ele alın (:numref:`fig_linreg_gd_sgd`). Tam yığınlı gradyan inişi her adımda tüm $n$ örnek üzerinden $L$ gradyanını hesaplar ve ($\eta$ hedefi aşıp ıraksayacak kadar büyük olmadığı sürece) eliptik eşyükselti eğrilerini pürüzsüzce keserek $\hat{\mathbf{w}}$ en küçüğüne yürür.

<!--en:3dcf5ae0-->
Mini yığınlı SGD ise farklı bir yol izler. Tüm $n$ örnek üzerindeki ortalama gradyanın sıfır olduğu $\hat{\mathbf{w}}$ bütünsel en küçüğünde bile tekil gürültülü örneklerin sıfırdan farklı $\hat{y}^{(i)} - y^{(i)} \neq 0$ artıkları vardır. Rastgele bir $\mathcal{B}_t$ mini yığınında örnek başı gradyanlar neredeyse hiçbir zaman birbirini tam sıfırlamaz. Sonuç olarak sabit $\eta$ öğrenme oranında mini yığınlı SGD hızla $\hat{\mathbf{w}}$ noktasının küçük bir komşuluğuna iner ve ardından karesel yarıçapı $\eta / |\mathcal{B}|$ ile ölçeklenen bir *gürültü küresi* içinde $\hat{\mathbf{w}}$ etrafında sürekli dalgalanır.

<!--en:2656cc7a-->
![Tam yığınlı gradyan inişi (siyah çizgi) adım başına tüm $n$ örnek üzerinde bir geçiş yaparak $L$ gradyanı boyunca $\hat{\mathbf{w}}$ en küçüğüne pürüzsüzce yürür. Mini yığınlı SGD (renkli eğriler) gürültülü gradyan tahminlerini kullanarak geçiş başına $n/|\mathcal{B}|$ ucuz adım atar ve hızla $\hat{\mathbf{w}}$ etrafındaki küçük bir gürültü küresine iner; öğrenme oranını dörtte bire indirmek (sağ panel) küreyi küçültür.](../img/mdl-linreg-gd-sgd.svg)

<!--en:d36fbf7d-->
$\eta$ değerini yarıya indirmek ya da $|\mathcal{B}|$ büyüklüğünü iki katına çıkarmak bu son gürültü küresini küçültür; eğitim boyunca $\eta \to 0$ biçiminde azaltmak ise yinelemelerin $\hat{\mathbf{w}}$ üzerine yerleşmesini sağlar (:numref:`chap_optimization`). Ne var ki uygulamada eğitim kaybının dibine on ondalık basamak hassasiyetle inmek nadiren istenir: nihai amacımız *görülmemiş* verilerde düşük hatadır ve bizzat $\hat{\mathbf{w}}$ gerçek anakütle parametrelerinden $1/\sqrt{n}$ mertebesinde istatistiksel tahmin hatasıyla saptığından bu istatistiksel belirsizlik içindeki küçük bir optimizasyon titreşimi genelleme açısından hiçbir kayba yol açmaz.

<!--en:8723eb32-->
### Hız İçin Vektörleştirme

<!--en:98621d3d-->
:eqref:`eq_linreg_batch_update` ile verilen mini yığın güncellemelerini gerçekleştirirken Python'da $i \in \mathcal{B}_t$ örnekleri üzerinde hiçbir zaman tek tek döngü kurmamalısınız. Bunun yerine hesaplamayı *vektörleştirir*, tüm mini yığın ileri geçişini ve gradyan adımını SIMD vektör birimleri ya da GPU çekirdekleri üzerinde paralel çalışan C++/CUDA kütüphanelerine gönderilen dizi ve matris işlemleri olarak ifade ederiz.

<!--en:f02b9c5e-->
Farkı ilk elden görmek için $\mathbf{w} = (2, -3.4)^\top$ ağırlıkları ve $b = 4.2$ ek girdisiyle $n = 1{,}000$ örneğin etiketlerini tahmin etmeyi kıyaslayalım: önce bir Python `for` döngüsünde her seferinde bir örnek, ardından tek bir `X @ w + b` matris çarpımıyla tüm $1{,}000$ örnek tek seferde:

<!--en:8ba88358-->
Süre ölçüm yardımcımız `seconds` önce bir ısınma çağrısı çalıştırır (tek seferlik kurulum ve JIT derleme maliyetlerini soğurmak için) ve saati durdurmadan önce `wait` çağırır; çünkü GPU ve hızlandırıcı çerçeveleri işlemleri eşzamansız gönderir ve donanım hâlâ hesaplama yaparken Python'a geri dönebilir.

<!--en:30075075-->
Her iki yol da aynı aritmetiği yaptığı halde tüm $1{,}000$ tahmini tek bir vektörleştirilmiş çağrıda hesaplamak yüzlerce kat daha hızlıdır. Döngü her bir örnekte Python yorumlayıcı ek yükünü ve çekirdek başlatma gecikmesini öderken, matris çarpımı bu ek yükü tek bir kez öder ve tüm yığını derlenmiş tek bir doğrusal cebir yordamına teslim eder. Bu kitap boyunca mini yığınlar üzerinde vektörleştirme yapmak ($n$ adet $\mathbf{w}^\top\mathbf{x}^{(i)}$ iç çarpımını tek bir $\mathbf{X}\mathbf{w}$ matris-vektör çarpımına dönüştürmek) hızlı derin öğrenme kodu yazmanın açık ara en önemli alışkanlığıdır.

<!--en:928a6b07-->
## Karesel Kayıp ve Gauss Gürültüsü

<!--en:5060e633-->
Şimdiye dek $\frac{1}{2}(\hat{y} - y)^2$ karesel hata kaybını geometrik kolaylık ve temiz türevlerle gerekçelendirdik. Şimdi Gauss'un daha derin sorusunu soralım: *veriye ilişkin hangi olasılıksal varsayım karesel hatayı en aza indirmeyi istatistiksel açıdan en iyi seçim haline getirir?*

<!--en:72bae4b6-->
### Normal Dağılım

<!--en:e56cf8da-->
Ortalaması $\mu$ ve varyansı $\sigma^2$ (standart sapması $\sigma$) olan normal (veya Gauss) dağılımı hatırlayın; olasılık yoğunluğu şöyledir:

<!--en:2630cf8a-->
Bu yoğunluk $\mu$ merkezli bakışımlı çan biçimli bir eğri oluşturur ve genişliği $\sigma$ standart sapmasıyla belirlenir (olasılığın yaklaşık %68'i ortalamanın $\sigma$ komşuluğunda, yaklaşık %95'i ise $2\sigma$ komşuluğunda yer alır). Negatif üstelin içinde $(x - \mu)^2$ *karesel* sapması bulunduğundan aşırı sapmalar neredeyse olanaksızdır: ortalamadan $5\sigma$ uzaktaki bir değerin yoğunluğu tepe noktasındakinin $e^{-12.5} \approx 4 \times 10^{-6}$ katıdır. Normal dağılımlı bir rastgele değişkeni göstermek için $\epsilon \sim \mathcal{N}(\mu, \sigma^2)$ yazarız. Pek çok küçük bağımsız bozulmanın toplamı bir normal dağılıma yakınsadığından (:numref:`subsec_mdl-gaussian-clt`), Gauss dağılımı iyi huylu ölçüm gürültüsü için doğal varsayılan modeldir.

<!--en:0bcbd8c4-->
Biçimsel olarak toplamsal Gauss gürültülü doğrusal regresyon, gözlenen her etiketin doğrusal sinyal artı bağımsız bir normal gürültü terimi olduğunu varsayar:

<!--en:2fefe4bb-->
Bu model altında $\mathbb{E}[y \mid \mathbf{x}]$ koşullu ortalaması gerçekten de $\mathbf{w}^\top \mathbf{x} + b$ olur (:numref:`subsec_linear_model` ile eşleşir) ve etiketler her $\mathbf{x}$ girdisinde aynı $\sigma$ gürültü ölçeğiyle doğru etrafında bakışımlı olarak saçılır (:numref:`fig_linreg_gaussian_noise`).

<!--en:2201da38-->
![Gauss gürültü modeli. Her $x$ girdisi için $y$ etiketi, her yerde aynı genişliğe sahip olan ve $wx + b$ doğrusu üzerine merkezlenmiş bir $p(y \mid x)$ normal yoğunluğundan çekilir.](../img/mdl-linreg-gaussian-noise.svg)

<!--en:73a5f16e-->
### Maksimum Olabilirlik

<!--en:bde000ad-->
Bu toplamsal Gauss gürültü modeli altında $\mathbf{x}$ öznitelikleri verildiğinde gözlenen $y$ etiketinin koşullu dağılımı $\mathbf{w}^\top\mathbf{x} + b$ ortalamalı ve $\sigma^2$ varyanslı normal dağılımdır:

<!--en:9e960224-->
*Maksimum olabilirlik* ilkesi uyarınca $(\mathbf{w}, b)$ ikilisini, $\{\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}\}$ verildiğinde tüm $\{y^{(1)}, \ldots, y^{(n)}\}$ veri kümesini gözlemlemenin koşullu olasılık yoğunluğunu en üst düzeye çıkaracak biçimde seçmeliyiz. Örneklerin bağımsız çekildiği varsayıldığında veri kümesi olabilirliği $\prod_{i=1}^n P(y^{(i)} \mid \mathbf{x}^{(i)})$ çarpımına ayrılır. Pozitif bir çarpımı en üst düzeye çıkarmak onun negatif logaritmasını, yani *negatif log-olabilirliği* en aza indirmeye eşdeğerdir:

<!--en:075e341c-->
Sağdaki iki terime yakından bakın. İlk terim olan $\frac{n}{2}\log(2\pi\sigma^2)$ hiçbir biçimde $\mathbf{w}$ veya $b$ değerine bağlı değildir. İkinci terim ise doğrudan pozitif $n/\sigma^2$ sabitiyle ölçeklenmiş ortalama karesel hata kaybımız olan $\frac{n}{\sigma^2} L(\mathbf{w}, b)$ ifadesidir. Dolayısıyla karesel hata kaybını en aza indirmek, $\sigma^2$ değerinden bağımsız olarak bağımsız eşvaryanslı Gauss gürültüsü altında $(\mathbf{w}, b)$ parametrelerinin *maksimum olabilirlik tahmin edicisini* üretir.

<!--en:994708f3-->
### Gürültü Modelinden Kayıp Seçme

<!--en:d0a5fce2-->
Gürültü Gauss *olmadığında* karesel kayıp ne yapar? Yanıt hiçbir olabilirlik kavramına ihtiyaç duymaz. Bir $\mathbf{x}$ girdisini sabitleyin ve beklenen karesel hatayı $\mathbb{E}[(y - c)^2 \mid \mathbf{x}]$ tek bir $c$ sayısının nasıl en aza indirdiğini sorun. $2(c - \mathbb{E}[y \mid \mathbf{x}])$ türevini sıfıra eşitlemek sonlu varyanslı her gürültü dağılımı için koşullu ortalamayı $c = \mathbb{E}[y \mid \mathbf{x}]$ verir. Beklenen mutlak hatayı $\mathbb{E}[|y - c| \mid \mathbf{x}]$ ise bunun yerine koşullu *ortanca* en aza indirir. Her birim eksik tahmin $q$ ve her birim fazla tahmin $1 - q$ tutacak biçimde eğerseniz en küçükleyici $q$-kantil olur; ortalamadan çok %90 talep düzeyine ihtiyaç duyan öngörücüler buna *langırt kaybı* (pinball loss) adını verir. :numref:`subsec_linear-regression-loss-function` içindeki bozulmuş etiket bu farkı göstermişti: ortalama tek bir devasa değerin peşine takılırken ortanca onu görmezden gelir. Bu nedenle bir kayıp seçmek, gürültü ne çıkarsa çıksın modelin $y$ değişkeninin hangi istatistiğini tahmin edeceğini seçmek demektir.

<!--en:5c0b6ed5-->
Maksimum olabilirlik bağlantısı, Gauss gürültüsü gerçekliğin doğru modeli *olmadığında* kayıp fonksiyonları tasarlamak için ilkeli bir tarif ekler (:numref:`fig_linreg-loss-menu`):

<!--en:0f1fd16e-->
| Çıktı türü | Gürültü modeli | Kayıp, negatif log-olabilirlik | Tahmin edilen istatistik |

<!--en:63c4f684-->
| gerçel değerli, iyi huylu gürültü | Gauss | karesel hata (bu bölüm) | $y$ ortalaması |

<!--en:bb73e177-->
| gerçel değerli, aykırı değerler veya ağır kuyruklar | Laplace | mutlak hata (:exref:`ex_linear-regression-laplace-noise` alıştırması) | $y$ ortancası |

<!--en:58dcb058-->
| pozitif, çarpımsal dalgalanmalar, fiyatlar | $\log y$ üzerinde Gauss | $\log y$ üzerinde karesel hata (:exref:`ex_linear-regression-beyond-gaussian-noise` alıştırması) | $\log y$ ortalaması |

<!--en:8dde0231-->
| sayımlar (satışlar, gelişler) | Poisson | $\nu(\mathbf{x}) - y \log \nu(\mathbf{x})$ (:exref:`ex_linear-regression-counting-apples` alıştırması) | $y$ ortalaması |

<!--en:0c768553-->
- **Ağır kuyruklu aykırı değerler (Laplace gürültüsü $\rightarrow$ $\ell_1$ kaybı):** Ara sıra bozulan ölçümler uç aykırı değerler üretiyorsa $(\hat{y} - y)^2$ ifadesinin ikinci dereceden büyümesi tek bir hatalı veri noktasının uydurulan doğruyu kendine çekmesine izin verir. Gürültüyü $p(\epsilon) = \frac{1}{2\tau}\exp(-|\epsilon|/\tau)$ Laplace dağılımı aracılığıyla daha ağır üstel kuyruklarla modellemek negatif log-olabilirliği $|\hat{y} - y|$ *mutlak hata* ($\ell_1$) kaybına dönüştürür (:exref:`ex_linear-regression-laplace-noise` alıştırması); bu kaybın gradyanı bir aykırı değer ne kadar uzakta durursa dursun sabit $\pm 1$ büyüklüğündedir.

<!--en:e2e5578b-->
- **Pürüzsüz en iyileri aykırı değer dayanıklılığıyla birleştirme (Huber kaybı):** $|\hat{y} - y|$ sıfırda türevinin $-1$ ile $+1$ arasında sıçradığı keskin bir köşeye sahip olduğundan, uygulayıcılar çoğu zaman küçük artıklar ($|\hat{y} - y| \leq \delta$) için ikinci dereceden bir çanağı büyük artıklar ($|\hat{y} - y| > \delta$) için doğrusal eğimlerle birleştiren *Huber kaybını* kullanır.

<!--en:dc8379fd-->
- **Sayım verisi (Poisson gürültüsü):** $y \in \{0, 1, 2, \ldots\}$ hedefi ayrık bir sayım olduğunda (günlük müşteri gelişleri gibi), Poisson olabilirliği kendine özgü dışbükey bir negatif log-olabilirliğe götürür (:exref:`ex_linear-regression-counting-apples` alıştırması).

<!--en:76fe0f6d-->
![Üç regresyon kayıp fonksiyonu (sağ panel) ve ilk ikisinin maksimum olabilirlik altında karşılık geldiği $p(\epsilon) \propto \exp(-l(\epsilon))$ gürültü yoğunlukları (sol panel): Gauss için karesel hata, Laplace için mutlak hata ve aralarındaki Huber kaybı. Logaritmik ölçekli iç grafik daha ağır Laplace kuyruklarını gösterir.](../img/mdl-linreg-loss-menu.svg)

<!--en:f32be0ae-->
## Sinir Ağı Olarak Doğrusal Regresyon

<!--en:795cd6b5-->
Doğrusal regresyonu sonraki bölümlerin derin mimarilerine bağlamak için onu tek katmanlı bir sinir ağı olarak çizebiliriz (:numref:`fig_single_neuron`). Diyagram $x_1, \ldots, x_d$ girdi özniteliklerini *girdi katmanındaki* düğümler olarak gösterir; her biri kendi $w_1, \ldots, w_d$ sinaptik ağırlığıyla *çıktı katmanındaki* tek bir $o_1$ hesaplama birimine bağlanır ve bu birim ağırlıklı girdileri toplar, $b$ ek girdisini ekler ve $\hat{y} = o_1$ çıktısını üretir.

<!--en:886e9ec2-->
![Doğrusal regresyon tek katmanlı bir sinir ağıdır (tek bir yapay nöron).](../img/singleneuron.svg)

<!--en:a61d2166-->
Kural gereği yalnızca ayarlanabilir parametreler tutan katmanları sayarız; dolayısıyla doğrusal regresyon *tek katmanlı* bir ağdır. Her girdi özniteliği çıktı düğümüne bağlandığından bu katmana *tam bağlı katman* (veya *yoğun katman*) denir. Korteksteki tekil nöronlar da benzer biçimde dendritleri üzerindeki binlerce sinapstan gelen ağırlıklı sinyalleri tümleştirir; bu benzetme McCulloch ve Pitts :cite:`McCulloch.Pitts.1943` gibi erken dönem öncülere esin kaynağı olmuştur, ancak bu kitap boyunca odak noktamız bu tür katmanları derin ağlar halinde birleştirmenin matematiği ve mühendisliğidir.

<!--en:30ac03ff-->
## Özet

<!--en:e0306239-->
Doğrusal regresyon özniteliklerin bir afin bileşimi olan $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ aracılığıyla sürekli bir hedefi tahmin eder ve uyumsuzluğu $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ ortalama karesel hatasıyla puanlar. Geometrik olarak kapalı biçimli $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ normal denklemleri $\mathbf{y}$ vektörünü $\mathbf{X}$ matrisinin sütun uzayına dik izdüşürür; ancak bu $d \times d$ sistemi kurup çözmek $O(nd^2 + d^3)$ işlem tutar ve doğrusal olmayan ağlara genelleşmez. Mini yığınlı stokastik gradyan inişi bunun yerine küçük rastgele $\mathcal{B}_t$ yığınları üzerinde vektörleştirilmiş matris işlemleriyle parametreleri günceller ve adım başına $O(|\mathcal{B}|d)$ işle hızla en iyinin etrafındaki küçük bir gürültü küresine iner. İstatistiksel olarak karesel hatayı en aza indirmek toplamsal Gauss gürültüsü altında maksimum olabilirlik tahminidir; Gauss modelini daha ağır kuyruklu veya ayrık dağılımlarla değiştirmek mutlak hata ve Poisson negatif log-olabilirliği gibi alternatif kayıplar verir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:f495c64b-->
1. **Kesim noktası ve merkezleme.** Her girdiye sabit bir $1$ özniteliği eklemek $\mathbf{w}^\top \mathbf{x} + b$ afin modelini $(\mathbf{x}, 1)$ cinsinden doğrusal bir modele dönüştürür. Veriyi merkezlemek ise ek girdiyi farklı bir yoldan ortadan kaldırır. Eğitim kümesi üzerinde özniteliklerin ve etiketlerin ortalamaları sırasıyla $\bar{\mathbf{x}}$ ve $\bar{y}$ olsun.
    1. Karesel kaybın her $(\hat{\mathbf{w}}, \hat{b})$ en küçükleyicisinin $\hat{b} = \bar{y} - \hat{\mathbf{w}}^\top \bar{\mathbf{x}}$ koşulunu sağladığını gösterin ve ek girdili bir en küçük kareler uyumunun $\hat{y}^{(i)} - y^{(i)}$ hatalarının toplamının sıfır olduğu sonucuna varın.
    1. $\hat{\mathbf{w}}$ vektörünün merkezlenmiş $(\mathbf{x}^{(i)} - \bar{\mathbf{x}},\, y^{(i)} - \bar{y})$ verisine yapılan ek girdisiz bir en küçük kareler uyumu olduğunu gösterin.
   :exlabel:`ex_linear-regression-centering`

<!--en:9959b933-->
1. **Laplace gürültüsü.** Toplamsal $\epsilon$ gürültüsünün $1$ ölçekli Laplace dağılımını izlediğini varsayın (bkz. :numref:`sec_mdl-distributions`), yani $p(\epsilon) = \frac{1}{2} \exp(-|\epsilon|)$ olsun.
    1. Model altında verinin negatif log-olabilirliğini $-\log p(\mathbf y \mid \mathbf X)$ açıkça yazın.
    1. Kapalı biçimli bir çözümün bulunup bulunmadığını belirleyin.
    1. Bu kayıp altında $(\mathbf{w}, b)$ için mini yığınlı stokastik gradyan inişi güncellemesini, $|\cdot|$ fonksiyonunun türevinin olmadığı sıfır noktasında $0$ ve diğer her yerde $\operatorname{sign}(\cdot) = \pm 1$ eğimini kullanarak :eqref:`eq_linreg_batch_update` biçiminde yazın. Bu tür bir vekil türeve *altgradyan* denir. Her örneğin katkı büyüklüğünün bu kayıp altında ve karesel kayıp altında kendi hatasına nasıl bağlı olduğunu karşılaştırın.
    1. [code] Bu güncellemeyi başlangıç noktasından geçen bir doğru için her adımda tam veri kümesini, 0.002 öğrenme oranını ve $w = 0$ başlangıcından 2000 adımı kullanarak :numref:`subsec_linear-regression-loss-function` içindeki bozulmuş etiketli veriye uygulayın. Mutlak hatanın en küçükleyicisi tam olarak $w = 2$ değeridir. Yinelemeler nerede sonlanır? Neden en küçükleyiciye yerleşmediklerini açıklayın ve bir çözüm önerin.
   :exlabel:`ex_linear-regression-laplace-noise`

<!--en:d43e1c94-->
1. **Gauss gürültüsünün ötesi.** Evlerin veya hisse senetlerinin fiyatını tahmin etmek için regresyon kullandığınızı varsayın.
    1. Fiyatı doğrudan $\epsilon \sim \mathcal{N}(0, \sigma^2)$ ile $y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$ olarak modelleyin ve $\sigma = 100{,}000$ ABD doları alın. Tahmini fiyatı $50{,}000$ ABD doları olan bir ev için modelin negatif bir fiyata atadığı olasılığı hesaplayın. Neden tek bir $\sigma$ değerinin hem bu eve hem de tahmini fiyatı $5{,}000{,}000$ ABD doları olan bir eve uymadığını açıklayın.
    1. Şimdi fiyatın logaritması üzerinde regresyon yapın: $\epsilon \sim \mathcal{N}(0, \sigma^2)$ artık log ölçeğinde etki etmek üzere $\log \textrm{price} = \mathbf{w}^\top \mathbf{x} + b + \epsilon$ olsun. Fiyatın koşullu ortalamasını ve standart sapmasını hesaplayın ve oranlarının $\mathbf{x}$ vektörüne bağlı olmadığını gösterin. $\exp(\mathbf{w}^\top \mathbf{x} + b)$ ifadesinin fiyatın yansız bir tahmini olup olmadığını belirleyin. Opsiyon fiyatlamasındaki Black-Scholes modelinin temelinde de aynı modelleme tercihi yatar :cite:`Black.Scholes.1973`.
   :exlabel:`ex_linear-regression-beyond-gaussian-noise`

<!--en:dcaedd89-->
1. **Elma sayma.** Bir markette satılan elma *sayısını* tahmin etmek için regresyon kullanmak istediğimizi varsayın.
    1. Böyle bir hedef için Gauss toplamsal gürültü modelinin sorunlarını belirleyin.
    1. [Poisson dağılımı](https://en.wikipedia.org/wiki/Poisson_distribution) sayımları modeller. $\nu > 0$ hız ve $k \in \{0, 1, 2, \ldots\}$ gözlenen sayım olmak üzere $p(k \mid \nu) = \nu^k e^{-\nu}/k!$ ile verilir. $\mathbb{E}[k] = \nu$ olduğunu kanıtlayın.
    1. Özniteliklere bağlı bir $\nu(\mathbf{x})$ hızı altında bir $k$ sayımının negatif log-olabilirliğini parametrelere bağlı olmayan terimleri düşürerek türetin ve :numref:`subsec_linreg-loss-menu` içindeki tabloya karşı kontrol edin.
    1. $\nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ ile $\log \nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ parametrelendirmelerini karşılaştırın. Her biri için tüm girdilerde ve parametrelerde $\nu(\mathbf{x}) > 0$ koşulunun sağlanıp sağlanmadığını belirleyin ve bunun üçüncü şıktaki kayıp açısından sonucunu belirtin. Bu kaybı ikinci parametrelendirme için $(\mathbf{w}, b)$ cinsinden yazın.
   :exlabel:`ex_linear-regression-counting-apples`

<!--en:6eb7459c-->
1. [code] **Gürültü küresinin büyüklüğü.** $\mathcal{N}(0, 1)$ dağılımından çekilen iki özniteliğe ve $\mathbf{w}^* = (2, -3.4)$ ile $\epsilon \sim \mathcal{N}(0, 1)$ olmak üzere $y = \mathbf{x}^\top \mathbf{w}^* + \epsilon$ etiketlerine sahip $n = 1{,}000$ örnek üretin ve `lstsq` ile $\hat{\mathbf{w}}$ en küçük kareler çözümünü hesaplayın.
    1. $\hat{\mathbf{w}}$ noktasından başlayarak 10 örnekli mini yığınlarla ve $\eta = 0.1$ ile 20 000 adım boyunca ek girdisiz mini yığınlı SGD çalıştırın. Yinelemelerin $\hat{\mathbf{w}}$ çözümüne olan ortalama karesel uzaklığını $\mathbb{E}\|\mathbf{w} - \hat{\mathbf{w}}\|^2$ tahmin edin.
    1. İşlemi $\eta \in \{0.05, 0.025\}$ ve 20 ile 40 mini yığın büyüklükleri için yineleyin. Ortalama karesel uzaklığın kabaca $\eta / |\mathcal{B}|$ ile orantılı olduğunu kontrol edin.
    1. Uzaklık neden $\hat{\mathbf{w}}$ çözümünün $\mathbf{w}^*$ değerinden ne kadar uzakta olduğuna bağlı değildir? Etiketlerde hiç gürültü olmasaydı ne değişirdi?

<!--en:fbf14b38-->
1. **Tekil tasarım matrisi.** ● Tam sütun kertesi en küçük kareler en küçükleyicisini tekil yapar. Bunun yerine $\mathbf{X}^\top \mathbf{X}$ matrisinin tekil olduğunu varsayın.
    1. $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2$ fonksiyonunun bir en küçükleyicisinin yine var olduğunu gösterin ve tüm en küçükleyicilerin kümesini nitelendirin.
    1. Tekil değer ayrışımını, dik $\mathbf{U}$ ve $\mathbf{V}$ matrisleri ve negatif olmayan tekil değerlerden oluşan dikdörtgen köşegen $\boldsymbol{\Sigma}$ matrisiyle $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ olarak yazın. Moore-Penrose sözde tersi şöyledir:

       $$\mathbf{X}^{\dagger} = \mathbf{V}\boldsymbol{\Sigma}^{\dagger}\mathbf{U}^\top,$$

       burada $\boldsymbol{\Sigma}^{\dagger}$, $\boldsymbol{\Sigma}$ matrisinin devriğini alır ve sıfırdan farklı elemanlarının tersini alır. $\mathbf{X}^{\dagger}\mathbf{y}$ vektörünün ilk şıktaki küme içinde en küçük normlu en küçükleyici olduğunu gösterin.
    1. $\mathbf{w} = \mathbf{0}$ noktasından başlayan gradyan inişi hangi en küçükleyiciye yakınsar? Yanıtın mini yığınlı stokastik gradyan inişi için değişip değişmediğini belirtin.
   :exlabel:`ex_linear-regression-singular-design-matrix`

<!--en:d3b799d2-->
[Tartışmalar](https://d2l.discourse.group/t/40)

<!--en:d23194e9-->
[Tartışmalar](https://d2l.discourse.group/t/258)

<!--en:6b5d1ed8-->
[Tartışmalar](https://d2l.discourse.group/t/259)

<!--en:6a82bf78-->
[Tartışmalar](https://d2l.discourse.group/t/17973)

<!--en:c362f1f2-->
Doğrusal regresyon: kuram, geometri ve stokastik optimizasyon<br>
**afin model · karesel kayıp · normal denklemler · dik izdüşüm · mini yığınlı SGD · Gauss MLE**

<!--en:a4930c50-->
::: {.slide title="Özniteliklerden Sürekli Nicelikleri Tahmin Etme"}

<!--en:c6ba802c-->
[Motivasyon ve Problem Formülasyonu]{.kicker}

<!--en:6a260407-->
Regresyon gözlenen ortak değişkenlerden sürekli bir sayısal hedefi tahmin eder:

<!--en:9c582b5e-->
- **Somut görev:** Geçmişteki $n$ satıştan oluşan bir $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$ eğitim kaydından bir evin ($150\text{ m}^2$, $20\text{ years}$ önce inşa edilmiş) $y \in \mathbb{R}$ satış fiyatını tahmin edin.

<!--en:1c298496-->
- **Öznitelikler ve etiketler:** Her $i$ örneği bir $\mathbf{x}^{(i)} = (x_1^{(i)}, \ldots, x_d^{(i)})^\top \in \mathbb{R}^d$ öznitelik vektörü ve gözlenen skaler bir $y^{(i)} \in \mathbb{R}$ hedefiyle betimlenir.

<!--en:74986b90-->
- **Temel varsayım:** Ortalamada hedef, özniteliklerin bir afin bileşimi artı modellenmeyen ölçüm gürültüsü olarak değişir.

<!--en:b375a749-->
Geçmiş satışlara bir düzlem uydurmak, görülmemiş herhangi bir $\mathbf{x}$ evine anında genelleşen kapalı biçimli bir fiyatlama kuralı verir.

<!--en:1eb82e9e-->
::: {.slide title="Afin Model: Ağırlıklar ve Ek Girdi"}

<!--en:9a30ca2b-->
[Model Sınıfı]{.kicker}

<!--en:20d43693-->
- **Marjinal eğimler ($\mathbf{w} \in \mathbb{R}^d$):** $w_{\textrm{area}} = 3{,}000\text{ \$/m}^2$ ve $w_{\textrm{age}} = -1{,}000\text{ \$/yr}$ olduğunda fazladan her metrekare $\$3{,}000$ eklerken yaşın her yılı $\$1{,}000$ düşer.

<!--en:b367a0e9-->
- **Kesim noktası / ek girdi ($b \in \mathbb{R}$):** $b = \$50{,}000$ ile $150\text{ m}^2$ büyüklüğünde ve $20$ yaşındaki evimiz $\$480{,}000$ olarak fiyatlanır; $b$ terimini tutmak uydurulan hiperdüzlemi $\mathbf{x} = \mathbf{0}$ başlangıç noktasından kurtarır.

<!--en:3ad7d4ac-->
::: {.slide title="Tasarım Matrisiyle Veri Kümesi Boyunca Vektörleştirme"}

<!--en:a276c29b-->
[Matris Formülasyonu]{.kicker}

<!--en:f6d5945c-->
- **Şekil hizalama:** $\mathbf{X} \in \mathbb{R}^{n \times d}$ tasarım matrisini $\mathbf{w} \in \mathbb{R}^{d \times 1}$ sütun vektörüyle çarpmak $(n, 1)$ şekilli $\mathbf{X}\mathbf{w}$ üretir ve yayınlama tüm $n$ satır boyunca $b$ değerini ekler.

<!--en:835ae5b7-->
- **Ek girdiyi soğurma:** Birlerden oluşan bir sütun ekleyerek $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$ kurmak afin dönüşümü tek bir $\tilde{\mathbf{X}}\tilde{\mathbf{w}}$ matris çarpımına indirger.

<!--en:1f79084f-->
::: {.slide title="Karesel Hata Kayıp Fonksiyonu"}

<!--en:39883335-->
[Uyumsuzluğu Ölçme]{.kicker}

<!--en:6fec90e6-->
$\hat{y}^{(i)}$ tahminlerinin gözlenen $y^{(i)}$ hedefleriyle ne kadar yakından eşleştiğini, eğitim kümesi boyunca dikey artıkların karesinin yarısının ortalamasını alarak niceliyoruz:

<!--en:9373ca6a-->
- **Artık ($r^{(i)} = \hat{y}^{(i)} - y^{(i)}$):** Doğru üzerindeki tahmini nokta ile gözlenen veri noktası arasındaki işaretli dikey farktır.

<!--en:33aba9b8-->
- **Neden $1/2$ çarpanı kullanılır?** Yalnızca cebirsel kolaylık sağlar; türev alındığında aşağı inen $2$ çarpanını sadeleştirerek $\operatorname{argmin}_{\mathbf{w}, b} L(\mathbf{w}, b)$ çözümünü değiştirmez.

<!--en:9c1433cd-->
- **Neden $n$ sayısına bölünür?** Örneklem büyüklüğüyle normalleştirmek veri kümesi büyüklüğü değiştiğinde kaybın ve gradyanlarının sayısal büyüklüğünü değişmez tutar.

<!--en:07265484-->
::: {.slide title="Tuzak: Karesel Kaybın Aykırı Değerlere Duyarlılığı"}

<!--en:d1e48a27-->
[İstatistiksel Başarısızlık Kipi]{.kicker}

<!--en:5d02493e-->
- **İkinci dereceden çekim ve birim oy:** Tek bir etiketi $10{,}000$ değerine bozmak en küçük kareler eğimini $2.00$ noktasından $22.88$ noktasına savururken, ortalama mutlak hata ($\frac{1}{n}\sum_i |\hat{y}^{(i)} - y^{(i)}|$) her aykırı değerin altgradyanını $\pm 1$ ile sınırlar ve $w = 2.00$ değerini korur.

<!--en:426b58f6-->
::: {.slide title="Kapalı Biçimli Çözüm: Normal Denklemler"}

<!--en:22c3b826-->
[Analitik Optimizasyon]{.kicker}

<!--en:dd62b50a-->
Genişletilmiş $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$ gösteriminde görgül kayıp dışbükey ikinci dereceden bir çanaktır: $L(\tilde{\mathbf{w}}) = \frac{1}{2n}\|\tilde{\mathbf{X}}\tilde{\mathbf{w}} - \mathbf{y}\|_2^2$.

<!--en:73692f61-->
- **Pisagor ayrışımı:** Herhangi bir aday $\tilde{\mathbf{w}}$ için $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$ normunu bir $\hat{\tilde{\mathbf{w}}}$ çözümü etrafında açmak, $(\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}})^\top\tilde{\mathbf{X}}$ çapraz terimi özdeş olarak sıfırlandığından $\|\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}\|_2^2 + \|\tilde{\mathbf{X}}(\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}})\|_2^2$ toplamını verir.

<!--en:97280049-->
- **Teklik koşulu:** $\tilde{\mathbf{X}}$ matrisinin $d + 1$ sütunu doğrusal bağımsız olduğunda ($n \geq d + 1$ gerektirir), $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ Gram matrisi kesin pozitif tanımlıdır ve $\hat{\tilde{\mathbf{w}}} = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\mathbf{y}$ çözümü tektir.

<!--en:e1970266-->
- **Eşdoğrusallık ($d > n$ veya yinelenen öznitelikler):** $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ tekil olduğunda sonsuz sayıda ağırlık vektörü bire bir aynı en küçük kayba ulaşır; `lstsq`, QR veya SVD yoluyla en küçük normlu $\tilde{\mathbf{X}}^\dagger \mathbf{y}$ çözümünü döndürür.

<!--en:dd979125-->
::: {.slide title="Çözümlü Örnek ve Matris Tersinin Sayısal Tuzağı"}

<!--en:caa0b322-->
[Kodda Normal Denklemler]{.kicker}

<!--en:1e14db6d-->
- **Neden hiçbir zaman `inv(X.T @ X)` kurulmamalıdır?** $\mathbf{X}^\top\mathbf{X}$ çarpımını almak koşul sayısının karesini alır: $\kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$; özel çözücüler (`lstsq`) $\mathbf{X}$ matrisini $O(nd^2)$ kayan nokta işleminde doğrudan QR veya SVD ile çarpanlarına ayırır.

<!--en:b703ae1b-->
::: {.slide title="Geometrik Bakış: Dik İzdüşüm Olarak En Küçük Kareler"}

<!--en:8117e0d0-->
[Neden "Normal" Denklemler Denir?]{.kicker}

<!--en:edbc804a-->
$\mathbb{R}^n$ gözlem uzayında $\tilde{\mathbf{w}} \in \mathbb{R}^{d+1}$ vektörünü değiştirmek $(d+1)$ boyutlu düz bir altuzayı, yani $\operatorname{col}(\tilde{\mathbf{X}})$ sütun uzayını tarar:

<!--en:2e76abe9-->
- **Altuzaydaki en yakın nokta:** Gürültülü $\mathbf{y} \in \mathbb{R}^n$ neredeyse hiçbir zaman $\operatorname{col}(\tilde{\mathbf{X}})$ içinde yer almaz; $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$ normunu en aza indirmek en yakın $\hat{\mathbf{y}} = \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}$ noktasını bulur.

<!--en:29dceb9a-->
- **Artığın dikliği:** $\mathbf{y}$ noktasından altuzaya inen en kısa doğru parçası ona diktir; bu yüzden $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$ şu koşulu sağlar:
  $$\tilde{\mathbf{X}}^\top \mathbf{r} = \mathbf{0}$$

<!--en:fa193c3d-->
- **Sıfır toplamlı artıklar:** Ek girdi sütunu $\mathbf{1}$, $\operatorname{col}(\tilde{\mathbf{X}})$ içinde yer aldığından kesim noktalı her en küçük kareler uyumunda $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$ sağlanır.

<!--en:1037f102-->
::: {.slide title="Derin Öğrenme Bunun Yerine Neden Mini Yığınlı SGD Kullanır?"}

<!--en:433872aa-->
[Kapalı Biçimden Yinelemeli Optimizasyona]{.kicker}

<!--en:92d06aa5-->
- **Kübik parametre ölçeklemesi ($O(nd^2 + d^3)$):** $d = 10^8$ parametrede $d \times d$ boyutlu bir Gram matrisini saklamak $40\text{ petabytes}$ RAM gerektirirdi.

<!--en:74092151-->
- **Veri kümesi yedekliliği ($n \gg |\mathcal{B}|$):** Tam yığınlı GD tek bir hareketten önce tüm $n = 10^7$ örneği okurken, rastgele $|\mathcal{B}| = 64$ örnek bile neredeyse aynı iniş yönünü gösterir.

<!--en:75bff399-->
- **Analitik olmayan derin modeller:** Çapraz entropi ve doğrusal olmayan gizli katmanlar kapalı biçimli normal denklemlere izin vermez.

<!--en:ec5f0e38-->
::: {.slide title="Mini Yığınlı Stokastik Gradyan İnişi İşleyişi"}

<!--en:f067ead7-->
[Temel Güncelleme Kuralı]{.kicker}

<!--en:e9cb879b-->
- **Hata güdümlü düzeltme:** Her $i \in \mathcal{B}_t$ örneği kendi $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$ artığıyla orantılı olarak $\mathbf{w}$ vektörünü $-\mathbf{x}^{(i)}$ boyunca çeker.

<!--en:92995534-->
- **Yansız tahmin edici:** Birörnek örnekleme $\propto 1/\sqrt{|\mathcal{B}|}$ standart hatayla $\mathbb{E}[\nabla L_{\mathcal{B}_t}] = \nabla L$ verir; $(\mathbf{w}, b)$ öğrenilen *parametreler*, $(\eta, |\mathcal{B}|)$ ise *hiperparametrelerdir*.

<!--en:aca87dd4-->
::: {.slide title="Gradyan Gürültü Küresi ve Öğrenme Oranı Ölçeklemesi"}

<!--en:ae9d4454-->
[Stokastik Dinamikler]{.kicker}

<!--en:a0b4445f-->
Tam yığın gradyanının $\nabla L(\hat{\mathbf{w}}) = \mathbf{0}$ olduğu tam görgül en küçükleyici $\hat{\mathbf{w}}$ noktasında bile tekil gürültülü örneklerin sıfırdan farklı $r^{(i)} \neq 0$ artıkları vardır:

<!--en:36fdc64a-->
- **Tam yığınlı GD (siyah çizgi):** Adım başına tüm $n$ örnek üzerinden tam gradyanı hesaplar ve eliptik eşyükselti eğrilerini pürüzsüzce keserek $\hat{\mathbf{w}}$ noktasına yürür.

<!--en:bb83bc42-->
- **Mini yığınlı SGD (renkli eğriler):** Dönem başına $n / |\mathcal{B}|$ ucuz adımda hızla iner, ardından $\hat{\mathbf{w}}$ etrafındaki bir son **gürültü küresi** içinde sürekli dalgalanır:
  $$\mathbb{E}\bigl[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2\bigr] \propto \frac{\eta\,\sigma^2}{|\mathcal{B}|}$$

<!--en:2f1571a1-->
- **Yarıçapı denetleme:** $\eta$ değerini dörtte bire indirmek (sağ panel) ya da $|\mathcal{B}|$ büyüklüğünü dört katına çıkarmak gürültü küresi yarıçapını yarıya indirir; $\eta_t \to 0$ azaltımı $\hat{\mathbf{w}}$ noktasına yakınsar.

<!--en:93fa4585-->
::: {.slide title="Vektörleştirme: Python Döngüleri ve Matris Çekirdekleri"}

<!--en:4a0103de-->
[Sistem Başarımı]{.kicker}

<!--en:8e9180bf-->
- **Yönlendirme ek yükünü ortadan kaldırma:** Python'da döngü kurmak yorumlayıcı ve çekirdek başlatma gecikmesini 1000 kez öderken `X @ w + b` derlenmiş tek bir BLAS/GPU çekirdeği başlatır; süre ölçerken eşzamansız GPU akışlarını eşzamanlamayı unutmayın.

<!--en:66f50582-->
::: {.slide title="Olasılıksal Temel: Gauss Gürültü Modeli"}

<!--en:e113601a-->
[Neden Karesel Hata?]{.kicker}

<!--en:51d21ae0-->
1809'da Gauss hangi $\epsilon$ ölçüm hatası olasılık dağılımının en küçük kareleri en olası parametre tahmini yaptığını sordu:

<!--en:4d9e2c78-->
- **Toplamsal Gauss gürültüsü ($\epsilon \sim \mathcal{N}(0, \sigma^2)$ ile $y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$):**
  $$p(y \mid \mathbf{x}; \mathbf{w}, b) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Bigl(-\frac{(y - \mathbf{w}^\top \mathbf{x} - b)^2}{2\sigma^2}\Bigr)$$

<!--en:4425bea4-->
- **Eşvaryanslı normal saçılım:** Her $p(y \mid \mathbf{x})$ koşullu yoğunluğu sabit $\sigma$ standart sapmasıyla $\mathbf{w}^\top\mathbf{x} + b$ regresyon doğrusu üzerine merkezlenmiş bir Gauss çan eğrisidir.

<!--en:4f363537-->
- **Hafif ikinci dereceden kuyruklar:** $(y - \hat{y})^2$ terimi $\exp(-\cdot / 2\sigma^2)$ içinde yer aldığından $5\sigma$ büyüklüğündeki bir artığın yoğunluğu tepe değerinin $e^{-12.5} \approx 4 \times 10^{-6}$ katıdır.

<!--en:0c9d61a6-->
::: {.slide title="Gauss Maksimum Olabilirliği En Küçük Kareleri Verir"}

<!--en:7467c2a2-->
[İstatistiksel Türetim]{.kicker}

<!--en:73e52668-->
Bağımsız $n$ gözlem $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$ için koşullu veri kümesi olabilirliği $\prod_{i=1}^n p(y^{(i)} \mid \mathbf{x}^{(i)}; \mathbf{w}, b)$ çarpımına ayrılır. Olabilirliği en üst düzeye çıkarmak negatif log-olabilirliği (NLL) en aza indirmeye eşdeğerdir:

<!--en:707bbd16-->
- **$\sigma^2$ değerine göre değişmezlik:** İlk terim olan $\frac{n}{2}\log(2\pi\sigma^2)$, $(\mathbf{w}, b)$ ikilisinden bağımsız bir sabittir.

<!--en:7b598a7e-->
- **Tam eşdeğerlik:** İkinci terim pozitif $n / \sigma^2$ sabitiyle ölçeklenmiş görgül karesel hata kaybımız $\frac{n}{\sigma^2} L(\mathbf{w}, b)$ olur.

<!--en:6c234556-->
**MLE kayıp tarifi:** Karesel hata kaybını en aza indirmek, $\sigma^2$ gürültü varyansından bağımsız olarak toplamsal eşvaryanslı Gauss gürültüsü altında tam maksimum olabilirlik tahmin edicisini $(\hat{\mathbf{w}}_{\textrm{MLE}}, \hat{b}_{\textrm{MLE}})$ üretir.

<!--en:c5f5b271-->
::: {.slide title="Alternatif Gürültü Dağılımlarından Kayıp Tasarlama"}

<!--en:dc6329d9-->
[Gauss Gürültüsünün Ötesi]{.kicker}

<!--en:efe7a1c2-->
Gauss gürültü yoğunluğunu $p(\epsilon) \propto \exp(-l(\epsilon))$ değiştirmek $-\log p(y \mid \mathbf{x})$ üzerinden dayanıklı ve alana özgü regresyon kayıplarını sistematik olarak türetir:

<!--en:c7196f25-->
- **Laplace gürültüsü $\to$ $\ell_1$ mutlak hata:** Ağır üstel kuyruklar $p(\epsilon) = \frac{1}{2\tau}e^{-|\epsilon|/\tau}$, $\operatorname{sign}(\hat{y} - y) \in \{\pm 1\}$ altgradyanı herhangi bir aykırı değerin çekimini sınırlayan $l(\hat{y}, y) = |\hat{y} - y|$ kaybını verir.

<!--en:33325d51-->
- **Huber kaybı, pürüzsüz ve dayanıklı:** Küçük artıklar ($|r| \leq \delta$) için $\frac{1}{2}r^2$ ikinci dereceden çanağını büyük artıklar ($|r| > \delta$) için $\delta(|r| - \delta/2)$ doğrusal eğimleriyle birleştirir.

<!--en:094347f1-->
- **Poisson sayımları ($y \in \{0, 1, \ldots\}$):** $\log \nu(\mathbf{x}) = \mathbf{w}^\top\mathbf{x} + b$ hızını modellemek dışbükey $l = \nu(\mathbf{x}) - y\log\nu(\mathbf{x})$ negatif log-olabilirliğini verir.

<!--en:b0e2814e-->
::: {.slide title="Tek Katmanlı Sinir Ağı Olarak Doğrusal Regresyon"}

<!--en:5491dcb0-->
[Derin Öğrenmeye Köprü]{.kicker}

<!--en:993159c2-->
Sinir ağları dilinde doğrusal regresyon tek bir yapay nörondur; $d$ girdili ve $1$ doğrusal çıktı birimli bir **tam bağlı (yoğun) katmandır**:

<!--en:503cf8b6-->
- **Girdi katmanı ($x_1, \ldots, x_d$):** $d$ ham öznitelik koordinatını tutar; ayarlanabilir parametre içermediğinden katman derinliğinde sayılmaz.

<!--en:4931dcb8-->
- **Sinaptik ağırlıklar ve çıktı ($o_1$):** Her $x_j$ girdi düğümü $w_j$ ağırlığıyla $o_1$ çıktı düğümüne bağlanarak $o_1 = \sum_{j=1}^d w_j x_j + b$ değerini hesaplar.

<!--en:b263a641-->
- **Neden ileride katmanları üst üste dizeceğiz?** Doğrusal olmayan dönüşümler olmaksızın birden çok afin katmanı bileşkeye sokmak tek bir afin dönüşüme çöker; MLP bölümünde eleman bazında etkinleştirmeler eklemek evrensel yaklaşıklamanın kilidini açar.

<!--en:bae3fa0a-->
::: {.slide title="Kavram Kontrolü: Diklik, Gürültü Küreleri ve Olabilirlik"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:bc0b0d8f-->
Çözümleri açmadan önce şu üç soruyu ilk ilkelerden hareketle çözün:

<!--en:28805c1b-->
1. **Sıfır toplamlı artıklar:** $b$ ek girdili *her* en küçük kareler uyumunun $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$ artıkları neden $\sum_{i=1}^n r^{(i)} = 0$ koşulunu sağlar?

<!--en:bc66f459-->
2. **Yığın büyüklüğü ve gürültü küresi:** Sabit bir $\eta$ öğrenme oranında mini yığın büyüklüğünü $|\mathcal{B}| = 32$ değerinden $|\mathcal{B}| = 128$ değerine çıkarırsanız durağan durum karesel uzaklığı $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2]$ nasıl değişir ve hangi öğrenme oranı özgün gürültü küresini geri getirir?

<!--en:179659b0-->
3. **Aykırı değer olabilirlik oranı:** Birim ölçekli gürültü altında $\epsilon = 10$ artığı, $\epsilon = 1$ artığına göre $\mathcal{N}(0, 1)$ ve Laplace $p(\epsilon) = \frac{1}{2}e^{-|\epsilon|}$ dağılımlarında ne kadar daha az olasıdır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:e4ed34ca-->
1. Genişletilmiş $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$ tasarım matrisi tümü birlerden oluşan $\mathbf{1}$ sütununu içerir; dolayısıyla $\tilde{\mathbf{X}}^\top\mathbf{r} = \mathbf{0}$ normal denklemleri $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$ eşitliğini zorunlu kılar.

<!--en:dbbab666-->
2. $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2] \propto \eta / |\mathcal{B}|$ olduğundan $|\mathcal{B}|$ büyüklüğünü dört katına çıkarmak karesel uzaklığı $4\times$ azaltır ve kürenin yarıçapını yarıya indirir; öğrenme oranını doğrusal olarak $4\eta$ düzeyine ölçeklemek özgün $\eta / |\mathcal{B}|$ oranını geri kazandırır.

<!--en:a007591a-->
3. Gauss oranı: $e^{-(10^2 - 1^2)/2} = e^{-49.5} \approx 3 \times 10^{-22}$ (neredeyse olanaksızdır ve doğruyu eğilmeye zorlar). Laplace oranı: $e^{-(10 - 1)} = e^{-9} \approx 1.2 \times 10^{-4}$ (nadir ama makuldür, bu nedenle eğim aykırı değeri görmezden gelir).

<!--en:ba43a2dd-->
::: {.slide title="Özet ve Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:d8eae15c-->
| Kavram | Matematiksel biçim | Hesaplama maliyeti / ölçekleme | Rol ve uygulamalı çıkarım |

<!--en:be3ea6ce-->
| **Afin model** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b = \tilde{\mathbf{X}}\tilde{\mathbf{w}}$ | Tam veri kümesi geçişi başına $O(nd)$ işlem | Tek tam bağlı katman; ek girdi $b$ hiperdüzlemi başlangıç noktasından kurtarır |

<!--en:efb15270-->
| **Karesel hata kaybı** | $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ | Artıklar üzerinde $O(n)$ indirgeme | $\mathcal{N}(0, \sigma^2)$ gürültüsü altında tam MLE; ağır kuyruklu aykırı değerlere duyarlı |

<!--en:1d045464-->
| **Normal denklemler** | $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}} = \tilde{\mathbf{X}}^\top\mathbf{y}$ | QR/SVD (`lstsq`) yoluyla $O(nd^2 + d^3)$ | $\mathbf{y}$ vektörünün $\operatorname{col}(\tilde{\mathbf{X}})$ üzerine dik izdüşümü; büyük $d$ için uygulanamaz |

<!--en:f3d0a309-->
| **Mini yığınlı SGD** | $\tilde{\mathbf{w}} \leftarrow \tilde{\mathbf{w}} - \frac{\eta}{|\mathcal{B}|}\tilde{\mathbf{X}}_{\mathcal{B}}^\top(\tilde{\mathbf{X}}_{\mathcal{B}}\tilde{\mathbf{w}} - \mathbf{y}_{\mathcal{B}})$ | $n$ değerinden bağımsız, adım başına $O(|\mathcal{B}|d)$ işlem | Varyansı $\propto 1/|\mathcal{B}|$ olan yansız gradyan; $\propto \eta/|\mathcal{B}|$ gürültü küresine yerleşir |

<!--en:8d329c26-->
| **Dayanıklı seçenekler** | $\ell_1$: $\|\hat{\mathbf{y}} - \mathbf{y}\|_1 / n$; Huber $l_\delta$ | Altgradyan adımı başına $O(|\mathcal{B}|d)$ | Laplace MLE'den türetilir; her aykırı değerin gradyan katkısını $\pm 1$ ile sınırlar |
