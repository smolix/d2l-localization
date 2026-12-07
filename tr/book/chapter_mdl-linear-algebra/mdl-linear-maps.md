<!--en:ec9b42f4-->
# Doğrusal Dönüşümler Olarak Matrisler

<!--en:8d05172a-->
:numref:`sec_mdl-geometry-linear-algebraic-ops` kapsamında bir $\mathbf{A}\mathbf{x}$ matris-vektör çarpımını her seferinde tek bir satır üzerinden okuduk: $i$. eleman, $i$. satırın $\mathbf{x}$ ile nokta çarpımı, yani tek bir hiperdüzlem sınamasıdır. Bu satır bakış açısı, bir matrisin tek bir girdi vektörü için ne hesapladığını söyler; ancak matrisin tüm girdi uzayına aynı anda ne yaptığını gizler. Özellikle, dönüşümün bilgiyi koruyup korumadığını ya da atıp atmadığını ve etkisinin geri alınıp alınamayacağını bize söylemez.

<!--en:7ea5b28d-->
Bir sinir ağı katmanı girdisinden daha dar olduğunda bu soru hemen karşımıza çıkar. Bir Fashion-MNIST görüntüsünün 784 pikselini 256 gizli özniteliğe dönüştüren tam bağlı bir katman, $256 \times 784$ boyutunda bir matristir. Çıktısı girdisinden daha az sayı barındırdığı için uzayı çökertmek zorundadır: birazdan kesinleştireceğimiz bir sayıma göre en az $784 - 256 = 528$ bağımsız girdi yönü sıfıra gönderilir; dolayısıyla farklı görüntüler, herhangi bir doğrusalsızlık henüz devreye girmeden özdeş öznitelikler üretebilir.

<!--en:bc99ff47-->
Kare bir matris bile bilgi kaybedebilir. Bu bölüm boyunca kullandığımız $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$ örnek matrisini ele alalım. Bu matris $(2, -1)$ vektörünü $(0, -5)$ vektörüne gönderir ve $(0, -5)$ vektörünü doğrudan $(2, -1)$ vektörüne geri gönderen başka bir matris vardır. Hatta bu ikinci matris her girdi üzerinde $\mathbf{A}$ dönüşümünün etkisini geri alır; dolayısıyla $\mathbf{A}$ hiçbir bilgi kaybetmez. Bunu, hem $(1, 1)$ hem de $(0, 3)$ vektörünü $(3, 6)$ vektörüne gönderen $\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$ matrisiyle karşılaştırın. Yalnızca $(3, 6)$ çıktısı verildiğinde bunu hangi girdinin ürettiğini anlamanın hiçbir yolu yoktur; bu nedenle hiçbir matris $\mathbf{B}$ dönüşümünü tersine çeviremez.

<!--en:bdcd5eb9-->
Doğrusal bir dönüşümün geri alınıp alınamayacağı; bir katmanın bilgiyi atıp atmadığını, doğrusal bir sistemin tek bir çözüme sahip olup olmadığını ve değişken değiştirme altında bir olasılık yoğunluğunun nasıl yeniden ölçeklendiğini (:numref:`subsec_mdl-change-of-variables`) belirler. Bu soruyu temiz biçimde yanıtlamak için satırlardan sütunlara geçiyoruz. Bir matrisin $j$. sütunu, matrisin $j$. koordinat eksenini nereye gönderdiğinden ibarettir ve yalnızca bu görüntüler tüm dönüşümü sabitler. Kaç sütunun doğrusal bağımsız olduğunu saymak kaç girdi boyutunun dönüşümden sağ çıktığını söylerken, dönüştürülmüş birim küpün işaretli hacmini ölçmek herhangi bir boyutun kaybolup kaybolmadığını saptayan tek bir sayı verir. Her iki fikri de önce her ifadenin bir resme karşılık geldiği iki boyutta geliştirecek, ardından $n$ boyuta genişleteceğiz.

<!--en:7ed4149e-->
Bu bölümü üç temel sonuç düzenler: korunan ve çöken boyutlar arasındaki denge, bir kare matrisin tersinin bulunmasının tam koşulları ve iki dönüşüm birleştirildiğinde hacim ölçeklemesinin nasıl davrandığına ilişkin kural. Determinantın genel $n$ boyutlu inşası (:numref:`subsec_mdl-determinant-general`) en teknik kısımdır ve ilk okumada hızlıca gözden geçirilebilir.

<!--en:0aa5f6f0-->
## Doğrusal Dönüşümler

<!--en:d7834f5d-->
### Eksenlerin Görüntüleri Olarak Sütunlar

<!--en:2c4655a8-->
Bir matris sonsuz sayıda girdi vektörü üzerinde etki eder, yine de sonlu bir sayı tablosu olarak saklanır. Yalnızca dört sayı düzlemdeki her vektör için çıktıyı nasıl sabitleyebilir? Elemanları $p, q, r, s$ olan $2 \times 2$ boyutunda bir $\mathbf{A}$ matrisi alın ve bunu $\mathbf{x} = (x, y)$ vektörüne uygulayın. $x$ ile çarpılan terimleri ve $y$ ile çarpılan terimleri bir araya toplamak şu ifadeyi verir:

<!--en:4c9c261d-->
Dolayısıyla $\mathbf{A}\mathbf{x}$, $\mathbf{x}$ vektörünün koordinatlarını ağırlık olarak kullanan, $\mathbf{A}$ matrisinin iki sütununun ağırlıklı bir toplamından ibarettir. $\mathbf{A}\mathbf{e}_1 = (p, r)$ ve $\mathbf{A}\mathbf{e}_2 = (q, s)$ olduğundan, sütunlar $\mathbf{e}_1 = (1, 0)$ ve $\mathbf{e}_2 = (0, 1)$ standart baz vektörlerinin görüntüleridir. Bu iki eksenin nereye düştüğünü bildiğimizde, düzlemdeki diğer her vektörün görüntüsü tamamen belirlenmiş olur.

<!--en:9a5dd830-->
Örnek matrisimiz için ($p = 1$, $q = 2$, $r = -1$, $s = 3$) iki eksen $\mathbf{A}\mathbf{e}_1 = (1, -1)$ ve $\mathbf{A}\mathbf{e}_2 = (2, 3)$ noktalarına gider. $\mathbf{v} = (2, -1)$ girdisi $2\mathbf{e}_1 - \mathbf{e}_2$ olduğundan, görüntüsü sütunların bire bir aynı doğrusal birleşimidir:

<!--en:de1ab8bb-->
Satırlar üzerinden kontrol etmek sonucu doğrular: $(1, 2)\cdot(2, -1) = 0$ ve $(-1, 3)\cdot(2, -1) = -5$. Her iki bakış açısı da aynı çarpımı hesaplar, ancak sütun bakış açısı $\mathbf{A}$ matrisinin tüm düzleme aynı anda ne yaptığını görmemizi sağlar. :numref:`fig_mdl-la-linear-map` bu geometriyi gösterir: $\mathbf{e}_1$ ve $\mathbf{e}_2$ tarafından gerilen birim kare, iki sütun tarafından gerilen paralelkenara taşınır ve $\mathbf{v}$ ızgara noktası dönüştürülmüş ızgaranın karşılık gelen $\mathbf{A}\mathbf{v}$ noktasına düşer.

<!--en:b98fd90b-->
![Düzlem üzerinde etki eden $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$ örnek matrisi. (a) Girdi ızgarası, taralı birim kare, baz vektörleri ve $\mathbf{v} = (2, -1)$ girdisi. (b) Görüntüsü: $\mathbf{e}_1$ vektörü $(1, -1)$ noktasına, $\mathbf{e}_2$ vektörü $(2, 3)$ noktasına ve $\mathbf{v}$ vektörü $(0, -5)$ noktasına gider. Doğrular doğru olarak kalır, başlangıç noktası sabit kalır ve eşit aralıklı noktalar eşit aralıklı kalır. Taralı kare, alanı determinanta götüren taralı paralelkenara dönüşür. (b) paneli, (a) panelinin üçte biri ölçeğinde çizilmiştir.](../img/mdl-la-linear-map.svg)

<!--en:77bad75b-->
Aynı sütun resmi her boyutta geçerlidir. $m \times n$ boyutunda bir matris $\mathbb{R}^n$ içindeki vektörleri $\mathbb{R}^m$ içindeki vektörlere dönüştürür ve *doğrusaldır*:

<!--en:9256b810-->
Sözlü olarak ifade edersek, ağırlıklı bir toplamın görüntüsü görüntülerin aynı ağırlıklı toplamıdır. Herhangi bir girdiyi $\mathbf{x} = \sum_j x_j \mathbf{e}_j$ biçiminde yazmak $\mathbf{A}\mathbf{x} = \sum_j x_j\,\mathbf{A}\mathbf{e}_j$ eşitliğini verir; burada $\mathbf{e}_j$ ile çarpmak $j$. sütunu seçer. Tersine, bu doğrusallık kuralını sağlayan her $f : \mathbb{R}^n \to \mathbb{R}^m$ dönüşümü, $f(\mathbf{x}) = f(\sum_j x_j\mathbf{e}_j) = \sum_j x_j f(\mathbf{e}_j)$ olduğundan $j$. sütunu $f(\mathbf{e}_j)$ olan bir matris olarak yazılabilir. Bu nedenle $\mathbb{R}^n$ uzayından $\mathbb{R}^m$ uzayına doğrusal dönüşümler ile $m \times n$ boyutlu matrisler aynı nesneyi betimlemenin iki yoludur.

<!--en:9027c71d-->
:numref:`fig_mdl-la-linear-map` içindeki ızgaranın bir ızgara gibi görünmeye devam etmesini sağlayan şey de doğrusallıktır. Her $\mathbf{p} + t\mathbf{u}$ doğrusu, yine bir doğru olan ($\mathbf{A}\mathbf{u} = \mathbf{0}$ ise tek bir nokta olan) $\mathbf{A}\mathbf{p} + t\,\mathbf{A}\mathbf{u}$ ifadesine dönüşür ve başlangıç noktası asla hareket etmez: $\mathbf{A}\mathbf{0} = \mathbf{0}$.

<!--en:07b295aa-->
Burada matrisin kare olmasını gerektiren hiçbir şey yoktur. $2 \times 3$ boyutlu bir matris, $\mathbb{R}^3$ uzayını $\mathbb{R}^2$ içindeki üç sütununun germesine dönüştürür ve en az iki sütun doğrusal bağımsız olduğu sürece tüm çıktı düzlemini doldurur. Ters yönde, $3 \times 2$ boyutlu bir matris düzlemi $\mathbb{R}^3$ içine dönüştürür; burada çıktıları iki sütununa bağlı olarak başlangıç noktasından geçen bir düzlem, bir doğru ya da yalnızca başlangıç noktası oluşturur. Bir sinir ağındaki her tam bağlı katman, bu tür dikdörtgen bir dönüşüm ve onu izleyen bir ek girdi (bias) kaydırması ile bir doğrusalsızlıktır.

<!--en:29ed95bc-->
Görsel sezgi oluşturmak amacıyla :numref:`fig_mdl-la-map-gallery`, altı adet $2 \times 2$ matrisi birim kare üzerindeki etkileri aracılığıyla sergiler. Saat yönünün tersine $90^\circ$ döndürme $\mathbf{e}_1$ vektörünü $\mathbf{e}_2$ vektörüne ve $\mathbf{e}_2$ vektörünü $-\mathbf{e}_1$ vektörüne gönderir; dolayısıyla sütunları $(0, 1)$ ve $(-1, 0)$ olur. Yatay bir kesme dönüşümü $\mathbf{e}_1$ vektörüne dokunmaz ve $\mathbf{e}_2$ vektörünü $(1, 1)$ konumuna eğerek her yatay doğruyu yüksekliğiyle orantılı olarak yana kaydırır. Son iki panel niteliksel olarak farklıdır: bir boyut kaybeder ve tüm kareyi, onunla birlikte de tüm düzlemi tek bir doğru üzerine yassılaştırır.

<!--en:670bef09-->
![$2 \times 2$ boyutlu bir matrisin birim kareyi (kesikli çizgi) dönüştürebileceği altı yol. Her panelde oklar $\mathbf{e}_1$ (mavi çizgi) ve $\mathbf{e}_2$ (turuncu çizgi) vektörlerinin görüntüleri olan sütunları, taralı bölge ise karenin görüntüsünü gösterir. (e) ve (f) panelleri düzlemi bir doğru üzerine çökertir; (f) panelinde her iki sütun da $(1, 1)$ vektörüdür.](../img/mdl-la-map-gallery.svg)

<!--en:66696db6-->
Tanıdık bir işlem bu galeride belirgin biçimde eksiktir: $\mathbf{c} \neq \mathbf{0}$ için $\mathbf{x} \mapsto \mathbf{x} + \mathbf{c}$ ötelemesi. Başlangıç noktasını hareket ettirdiği için doğrusal değildir. Bir sinir ağındaki $\mathbf{W}\mathbf{x} + \mathbf{b}$ afin katmanı bu nedenle doğrusal bir dönüşüm ve ardından gelen bir ötelemedir.

<!--en:1ff253c3-->
### Bileşke

<!--en:e33bdbbe-->
Aralarında doğrusalsızlık olmadan arka arkaya yerleştirilen iki doğrusal katman tek bir doğrusal dönüşüme çöker. Bu birleşik dönüşümü hangi matris temsil eder? Bunu :numref:`fig_mdl-la-map-gallery` içindeki iki somut dönüşüm üzerinde sınayalım: $90^\circ$ döndürme matrisi $\mathbf{R}_{90}$ ve dikey ekseni eğme biçiminden dolayı bu adı alan $\mathbf{T}$ kesme matrisi,

<!--en:8c001347-->
Her iki matris de bölüm boyunca yeniden karşımıza çıkacaktır. Her iki sıralama altında standart baz vektörlerinin nereye gittiğini izleyelim. Önce kesme uygularsak $\mathbf{e}_1$ vektörü $(1, 0)$ noktasında kalır ve döndürme onu $(0, 1)$ noktasına gönderir; bu sırada $\mathbf{e}_2$ kesmeyle $(1, 1)$ noktasına kayar ve dönerek $(-1, 1)$ noktasına gider. Böylece "önce kes, sonra döndür" işleminin sütunları $(0, 1)$ ve $(-1, 1)$ olur. Ters sırada, döndürme $\mathbf{e}_1$ vektörünü $(0, 1)$ noktasına gönderir, kesme bunu $(1, 1)$ noktasına taşır; döndürme $\mathbf{e}_2$ vektörünü $(-1, 0)$ noktasına gönderir, kesme ise bunu değiştirmeden bırakır. Dolayısıyla iki bileşke şöyledir:

<!--en:f81e810c-->
:numref:`fig_mdl-la-composition` ile açıkça görüldüğü üzere bunlar aynı dönüşüm değildir.

<!--en:f255d43c-->
![Bileşkenin sırası önemlidir. (a) Önce $\mathbf{T}$ kesmesinin (noktalı dış hat), ardından $\mathbf{R}_{90}$ döndürmesinin uygulanması $\mathbf{R}_{90}\mathbf{T}$ çarpımını üretir. (b) Önce döndürmenin (noktalı dış hat), ardından kesmenin uygulanması $\mathbf{T}\mathbf{R}_{90}$ çarpımını üretir. Etiketler $\mathbf{e}_1$ (mavi çizgi) ve $\mathbf{e}_2$ (turuncu çizgi) vektörlerinin son görüntülerini gösterir. Matris çarpımları her zaman sağdan sola okunur.](../img/mdl-la-composition.svg)

<!--en:55b4de63-->
Matris çarpımı bu tür bileşkeleri hesaplayan cebirsel kuraldır. Boyutları uyuşan herhangi iki $\mathbf{A}$ ve $\mathbf{B}$ matrisi için önce $\mathbf{v}$ vektörüne $\mathbf{B}$ matrisini, ardından sonuca $\mathbf{A}$ matrisini uygulayın ve $i$. elemanı inceleyin:

<!--en:5d2f384c-->
İki dönüşümü sırayla uygulamak, $(i, k)$ elemanı $\mathbf{A}$ matrisinin $i$. satırı ile $\mathbf{B}$ matrisinin $k$. sütununun nokta çarpımı olan tek bir $\mathbf{A}\mathbf{B}$ matrisini uygulamayla özdeştir. Sıraya dikkat edin: $\mathbf{A}\mathbf{B}$ çarpımı, tıpkı $f(g(x))$ fonksiyon bileşkesi gibi sağdan sola okunarak "önce $\mathbf{B}$ dönüşümünü, sonra $\mathbf{A}$ dönüşümünü uygula" anlamına gelir. :eqref:`eq_mdl-composition` içinde $\mathbf{v} = \mathbf{e}_j$ koymak kullanışlı bir sütun kuralı da verir: $\mathbf{A}\mathbf{B}$ çarpımının $j$. sütunu, $\mathbf{B}$ matrisinin $j$. sütununun $\mathbf{A}$ altındaki görüntüsü olan $\mathbf{A}\mathbf{b}_j$ vektörüdür. Determinantı incelerken bu gerçeğe dayanacağız.

<!--en:e63e4e3e-->
Çarpımı bileşke olarak görmek, ilk bakışta tuhaf görünen tanımını açıklar. Satır çarpı sütun formülü keyfi bir uzlaşı değildir; yalnızca iki doğrusal dönüşümü birleştirmenin doğal sonucudur. Aynı zamanda cebirsel özellikleri de dolaysız kılar. Matris çarpımı birleşmelidir, $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$, çünkü fonksiyon bileşkesi birleşmelidir: her iki taraf da önce $\mathbf{C}$, sonra $\mathbf{B}$, sonra $\mathbf{A}$ uygular. Genel olarak değişmeli değildir, çünkü iki geometrik işlemi zıt sıralarda gerçekleştirmek çoğunlukla farklı sonuçlara yol açar. NumPy'da matris çarpımı `@` operatörünü kullanır. Bunun, döndürme ve kesmenin (aşağıda `R90` ve `S` olarak saklanan) her iki bileşkesini de yeniden ürettiğini doğrulayalım.

<!--en:38117d12-->
Elbette bazı matris çiftleri değişmelidir. Düzlemdeki iki döndürme değişmelidir; çünkü önce $\phi$, ardından $\psi$ kadar döndürmek her iki sırada da $\phi + \psi$ kadar bir döndürme verir. İki köşegen matris de değişmelidir; çünkü her biri koordinat eksenlerini bağımsız olarak ölçekler. :exref:`ex_mdl-linear-maps-commute-rotation` alıştırması $\mathbf{R}_{90}$ ile değişmeli olan her $2 \times 2$ matrisi karakterize eder.

<!--en:3972634c-->
### Dik Matrisler

<!--en:de43d63c-->
Bazı doğrusal dönüşümler uzayı katı biçimde hareket ettirerek her uzunluğu ve her açıyı olduğu gibi korur. Hangi matrisler bu özelliğe sahiptir? Düzlemde saat yönünün tersine bir $\phi$ açısıyla döndürmeyi ele alalım. Bu dönüşüm $\mathbf{e}_1$ vektörünü $(\cos\phi, \sin\phi)$ noktasına ve $\mathbf{e}_2$ vektörünü $(-\sin\phi, \cos\phi)$ noktasına gönderir; dolayısıyla matrisi şöyledir:

<!--en:298911c8-->
Sütunları birim uzunluktadır, $\sqrt{\cos^2\phi + \sin^2\phi} = 1$, ve nokta çarpımları sıfırdır, $-\cos\phi\sin\phi + \sin\phi\cos\phi = 0$. Yani sütunlar ortonormaldir; bu koşulu :numref:`sec_mdl-geometry-linear-algebraic-ops` içinde $\mathbf{R}_\phi^\top\mathbf{R}_\phi = \mathbf{I}$ olarak yazmıştık. $\phi = 90^\circ$ seçmek, $(3, 2)$ vektörünü $(-2, 3)$ vektörüne gönderen $\mathbf{R}_{90}$ matrisini geri verir; her iki vektörün uzunluğu da $\sqrt{13}$ değerindedir. $x$ eksenine göre yansıma olan $\operatorname{diag}(1, -1)$ matrisinin sütunları da ortonormaldir.

<!--en:9bea61dc-->
Herhangi bir boyutta, kare bir $\mathbf{Q}$ matrisinin sütunları ortonormal olduğunda bu matrise *dik* (ortogonal) matris denir; yani,

<!--en:479c4f8d-->
Bu tanımdaki iki inceliği vurgulamakta yarar vardır. Birincisi, sütunların yalnızca birbirine dik olması yeterli değildir: $\operatorname{diag}(1, 10)$ matrisi uzunlukları $1$ ve $10$ olan birbirine dik sütunlara sahiptir, ancak $(1, 1)$ ile $(1, -1)$ arasındaki $90^\circ$ açıyı $\arccos(-99/101) \approx 169^\circ$ değerine büker (:exref:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`). İkincisi, "dik matris" adı kare matrislere ayrılmıştır. $k < n$ adet ortonormal sütuna sahip uzun bir $n \times k$ matris yine uzunlukları korur, ancak $\mathbb{R}^k$ uzayını daha büyük bir $\mathbb{R}^n$ uzayına gömer ve bu nedenle iki taraflı bir tersi yoktur (:numref:`subsec_mdl-inverses`).

<!--en:9cf2615b-->
Dik bir dönüşüm her nokta çarpımını korur:

<!--en:cb5fdbe3-->
$\mathbf{y} = \mathbf{x}$ koymak $\|\mathbf{Q}\mathbf{x}\| = \|\mathbf{x}\|$ eşitliğini verir, yani uzunluklar değişmez; açılar yalnızca nokta çarpımlarına ve uzunluklara bağlı olduğundan açılar da değişmez. Bir gömme vektörleri kümesinin tamamını aynı dik matrisle döndürürseniz, her ikili kosinüs benzerliği bire bir aynı kalır.

<!--en:b044b8c2-->
Tanımlayıcı $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ denklemi, $\mathbf{Q}$ matrisinden *sonra* $\mathbf{Q}^\top$ uygulamanın işlemi geri aldığını söyler. Kare bir $\mathbf{Q}$ matrisi için, $\mathbf{Q}^\top$ matrisinin $\mathbf{Q}$ matrisinden *önce* uygulandığında da onu geri aldığı ortaya çıkar: $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$; bu da $\mathbf{Q}$ matrisinin satırlarının da ortonormal olduğu ve $\mathbf{Q}^{-1} =
\mathbf{Q}^\top$ eşitliğinin sağlandığı anlamına gelir. Bu yalnızca tanımdan bakıldığında aşikâr değildir; :numref:`subsec_mdl-inverses` içinde ispatlayacağımız kare matrislerle ilgili genel bir teoremden çıkar.

<!--en:95304685-->
İki boyutta dik matrisler yalnızca döndürmeler ve yansımalardır. İlk sütun bir $(\cos\phi, \sin\phi)$ birim vektörü olmalıdır; bu da ikinci sütun için ona dik yalnızca iki birim vektör bırakır: $\pm(-\sin\phi, \cos\phi)$. Artı işareti $\mathbf{R}_\phi$ döndürmesini verir. Eksi işareti ise önce $x$ eksenine göre bir yansıma ve ardından bir döndürme olan $\mathbf{R}_\phi\operatorname{diag}(1, -1)$ çarpımını verir ki bu da başlangıç noktasından geçen bir doğruya göre yansımadır. İleride determinantın işareti döndürmeleri yansımalardan bir bakışta ayıracaktır (:numref:`subsec_mdl-multiplicativity`).

<!--en:41701e97-->
### Tensörler ve Einstein Toplam Gösterimi

<!--en:e42e6072-->
Bir Transformer modelinde özdikkat, bir yığındaki her dizi ve her dikkat başlığı boyunca her sorguyu her anahtarla karşılaştırır. Yığını $b$, başlığı $h$, sorgu konumunu $i$, anahtar konumunu $t$ ve bir başlık içindeki öznitelik boyutunu $j$ ile etiketlersek dikkat puanları şöyle yazılır:

<!--en:7728644c-->
burada $q_{bhij}$ ve $k_{bhtj}$, dört eksenli sorgu ve anahtar tensörlerinin elemanlarıdır (:numref:`sec_ndarray`). Her puan, diğer dört indisin her birleşimi için hesaplanan, $j$ öznitelik ekseni boyunca bir nokta çarpımıdır. Standart matris gösteriminin bu dört indisli daralmayı temiz biçimde yazacak bir yolu yoktur; buna "son iki eksende devrik alma içeren yığınlanmış bir matris çarpımı" demek, gerçekte hangi eksen üzerinden toplam alındığını gizler.

<!--en:245002e0-->
Bir adım geri çekilin ve şimdiye kadar karşılaştığımız her çarpımın bire bir aynı kalıbı izlediğine dikkat edin. Nokta çarpımı, matris-vektör çarpımı, matris çarpımı ve *iz* $\operatorname{tr}(\mathbf{A})$ (bir kare matrisin köşegen elemanlarının toplamı) ifadelerinin tümü şöyle okunur:

<!--en:6ab0e659-->
İz kavramı burada yenidir ve :numref:`sec_mdl-eigendecompositions` içinde bir matrisin özdeğerlerinin toplamı olarak yeniden karşımıza çıkacaktır. Bu dört formülün her biri elemanları birbiriyle çarpar ve iki kez görünen bir indis üzerinden toplar. *Einstein gösterimi* bu kalıbı bir uzlaşıya dönüştürür: toplam işaretini kaldırın ve tekrarlanan her indis üzerinden otomatik olarak toplam alın. Bu kural altında $\mathbf{v}\cdot\mathbf{w} = v_i w_i$ ve $(\mathbf{A}\mathbf{B})_{ik} = a_{ij}b_{jk}$ yazılır.

<!--en:35c936fa-->
Dikkat puanları klasik uzlaşının nerede yetersiz kaldığını ortaya koyar: $b$ yığın ve $h$ başlık indisleri her iki çarpanda da görünür, ancak bunlar üzerinden toplam almak yerine bunları korumak isteriz. Sayısal kütüphaneler bunu `einsum` içinde, korunan indisleri açıkça adlandırmanızı sağlayarak çözer. Girdi indislerini, bir `->` okunu ve çıktı indislerini listeleyen bir dizgi verirsiniz; sağ tarafta yer almayan her indis üzerinden toplam alınır. Dört temel çarpımımızı bu yolla ifade edelim ve örnek matrislerimiz üzerinde kontrol edelim.

<!--en:5dac6180-->
$\operatorname{tr}\mathbf{A} = 1 + 3 = 4$ dahil olmak üzere her çıktı daha önceki el hesaplarımızla eşleşir. Dikkat puanları aynı gösterimde yalnızca tek bir satır tutar. Aşağıda bunları `einsum` ile hesaplıyor, devrik anahtarlarla yapılan yığınlanmış matris çarpımıyla uyuştuğunu doğruluyor ve toplam çarp-topla sayısını sayıyoruz.

<!--en:7d187bba-->
Çıktı $(2, 3, 4, 5)$ şekline sahiptir ve her dizi ile başlık için bir adet $4 \times 5$ puan tablosu verir. Her iki ifade birbiriyle uyuşur ve daralma işlemi, beş indisin tümünün boyutlarının çarpımından ibaret olan $2 \cdot 3 \cdot 4 \cdot 5 \cdot 8 = 960$ çarp-topla işlemi gerektirir.

<!--en:1e54b0a7-->
Kodun ötesinde, indis gösterimi zahmetsiz tek satırlık ispatlar sağlar. Herhangi bir $\mathbf{A} \in \mathbb{R}^{m \times n}$ ve $\mathbf{B} \in \mathbb{R}^{n \times m}$ için hem $\mathbf{A}\mathbf{B}$ hem de $\mathbf{B}\mathbf{A}$ karedir ve izleri şu eşitliği sağlar:

<!--en:bd2c4877-->
Ortadaki adım indisleri olduğu gibi bırakırken yalnızca iki skaler sayının yerini değiştirir. Şaşırtıcı biçimde, bir çarpımın izi, $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$ olduğunda ve hatta iki çarpım aynı boyutlara sahip olmadığında bile iki çarpanın sırasına bağlı değildir. Bunun dolaysız bir sonucu özdeğerleri incelerken önem kazanacaktır: $\mathbf{V}$ matrisinin bir $\mathbf{V}^{-1}$ tersi varsa (:numref:`subsec_mdl-inverses`), $\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
\operatorname{tr}(\mathbf{A}\mathbf{V}^{-1}\mathbf{V}) =
\operatorname{tr}(\mathbf{A})$ olur. $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ aynı $\mathbf{A}$ doğrusal dönüşümünün farklı bir koordinat sisteminde yazılmış halini temsil ettiğinden, iz seçtiğimiz koordinatların bir yapay sonucu değil dönüşümün içsel bir özelliğidir. Determinantın da bu değişmezliği paylaştığı ortaya çıkacaktır (:numref:`subsec_mdl-multiplicativity`).

<!--en:33c60a7f-->
Uygulamaya dönük bir uyarı: bir `einsum` ifadesi üç veya daha fazla tensörü birleştirdiğinde, dizgi matematiksel sonucu belirtir ancak ikili daralmaların hangi sırayla yürütüleceğini belirtmez ve bu sıra hız açısından çok büyük bir fark yaratabilir. $n \times n$ boyutlu matrisler için $(\mathbf{A}\mathbf{B})\mathbf{v}$ çarpımını hesaplamak yaklaşık $n^3$ çarp-topla gerektirirken, $\mathbf{A}(\mathbf{B}\mathbf{v})$ çarpımını hesaplamak yalnızca $2n^2$ işlem gerektirir.

<!--en:b62cae67-->
## Kerte ve Tersinirlik

<!--en:81442481-->
### Sütun Uzayı ve Sıfır Uzayı

<!--en:6520a88f-->
Bir matris gerçekte hangi çıktıları üretebilir ve hangi girdileri siler? İkisini aynı anda görmek için tekil örneğimizi inceleyelim:

<!--en:8ddfbd47-->
Sütunları $\mathbf{b}_1 = (2, 4)$ ve $\mathbf{b}_2 = (1, 2)$ vektörleridir; dolayısıyla biri diğerinin iki katından ibarettir: $\mathbf{b}_1 = 2\mathbf{b}_2$. $\mathbf{B}$ matrisinin her çıktısı sütunlarının ağırlıklı bir toplamı olduğundan, her çıktı $\mathbf{b}_2$ vektörünün bir skaler katına çöker:

<!--en:dfd3a224-->
Böylece $\mathbf{B}$, iki boyutlu düzlemin tamamını $(1, 2)$ noktasından geçen tek bir $y = 2x$ doğrusu üzerine gönderir. Kaçınılmaz olarak, farklı girdiler bu doğru üzerinde çakışır: hem $(1, 1)$ hem de $(0, 3)$ noktası $(3, 6)$ üzerine düşer. Doğrusallık gereği, bunların farkı olan $(1, -2)$ çıktılarının farkına dönüşmelidir: $\mathbf{B}(1, -2) = \mathbf{0}$. Satır bakış açısı bunun nedenini görmenin ikinci bir yolunu sunar: $\mathbf{B}$ matrisinin her iki satırı da, yani $(2, 1)$ ve $(4, 2)$, $(1, -2)$ vektörüne diktir; dolayısıyla her iki hiperdüzlem sınaması da sıfır döndürür. :numref:`fig_mdl-la-null-collapse` her iki doğruyu yan yana gösterir.

<!--en:cffb5146-->
![Düzlemi çökerten $\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$ matrisi. (a) Girdi düzleminde, $(1, -2)$ noktasından geçen kesikli sıfır uzayı doğrusu $(2, 1)$ satır yönüne diktir; üç girdi işaretlenmiştir: $\mathbf{x}_1 = (1, 1)$, $\mathbf{x}_2 = (0, 3)$ ve sıfır uzayı doğrusu üzerindeki $\mathbf{x}_3 = (1, -2)$. (b) Çıktı düzleminde (aynı ölçekte), her çıktı sütun uzayına, yani $\mathbf{b}_1$ ve $\mathbf{b}_2$ tarafından gerilen $y = 2x$ doğrusuna düşer; hem $\mathbf{x}_1$ hem de $\mathbf{x}_2$ girdisi $(3, 6)$ noktasına giderken $\mathbf{x}_3$ başlangıç noktasına çöker. Farklı girdiler aynı görüntüyü paylaştığından ters dönüşüm var olamaz.](../img/mdl-la-null-collapse.svg)

<!--en:b18cd841-->
Bu örnek, her $m \times n$ boyutlu $\mathbf{A}$ matrisine bağlı iki temel alt uzayı örnekler. $\operatorname{col}\mathbf{A}$ olarak yazılan *sütun uzayı*, $\mathbf{A}$ matrisinin sütunlarının germesidir. $\mathbf{A}\mathbf{x}$, $x_1, \ldots, x_n$ ağırlıklarıyla sütunların ağırlıklı bir birleşimi olduğundan, sütun uzayı tam olarak ulaşılabilir tüm çıktıların kümesidir. *Çekirdek* olarak da adlandırılan ve $\ker\mathbf{A}$ olarak yazılan *sıfır uzayı* ise $\mathbf{A}$ matrisinin sıfıra gönderdiği tüm girdilerin kümesidir:

<!--en:8e1d0ad9-->
Bu küme $\mathbb{R}^n$ uzayının bir alt uzayıdır: $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y} = \mathbf{0}$ ise $\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} +
\beta\mathbf{A}\mathbf{y} = \mathbf{0}$ olur. $\mathbf{B}$ için sütun uzayı çıktı düzlemindeki $y = 2x$ doğrusudur, sıfır uzayı ise girdi düzleminde $(1, -2)$ noktasından geçen doğrudur. (İkisinin de $\mathbb{R}^2$ içinde yaşaması yalnızca $\mathbf{B}$ matrisinin kare olmasının bir rastlantısıdır; genel durumda $\ker\mathbf{A} \subseteq
\mathbb{R}^n$ ve $\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$ olur.)

<!--en:b1f0e692-->
Bu örnekten üç genel özellik doğrudan taşınır:

<!--en:66a70d10-->
1. *Sıfır uzayı, her satıra dik olan tüm girdilerden oluşur.* Satır bakış açısında $(\mathbf{A}\mathbf{x})_i$, $i$. satırın $\mathbf{x}$ ile nokta çarpımıdır; dolayısıyla $\mathbf{A}\mathbf{x}$ vektörünün tüm elemanları ancak ve ancak $\mathbf{x}$ her satıra dik olduğunda sıfır olur.

<!--en:1dd63d5f-->
2. *Sütunlar ancak ve ancak sıfır uzayı sıfırdan farklı bir vektör içeriyorsa doğrusal bağımlıdır.* $\mathbf{a}_j$ sütunları arasındaki önemsiz olmayan bir $\sum_j x_j\mathbf{a}_j = \mathbf{0}$ bağımlılığı, sıfırdan farklı bir $\mathbf{x}$ vektörü için $\mathbf{A}\mathbf{x} = \mathbf{0}$ demekle aynıdır; denklemi tersten okumak karşıt yönü verir. $\mathbf{B}$ için $\mathbf{b}_1 - 2\mathbf{b}_2 = \mathbf{0}$ bağıntısı $(1, -2)$ sıfır uzayı vektörünü verir.

<!--en:26344982-->
3. *İki girdi ancak ve ancak aralarındaki fark bir sıfır uzayı vektörü ise aynı çıktıyı üretir.* Gerçekten de $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y}$ eşitliği $\mathbf{A}(\mathbf{x} - \mathbf{y}) = \mathbf{0}$ koşuluna eşdeğerdir. $\mathbf{B}$ matrisinin $(3, 6)$ noktasına götürdüğü tüm girdilerin kümesi, $t = -1$ için $(0, 3)$ noktasından geçen kaydırılmış $(1, 1) + t(1, -2)$ doğrusudur. $\ker\mathbf{A}$ sıfırdan farklı bir vektör içerdiği her durumda farklı girdiler çakışır ve hiçbir ters dönüşüm var olamaz.

<!--en:95d5b50a-->
### Kerte

<!--en:d2570392-->
Doğrusal bir dönüşümden kaç girdi boyutu sağ çıkar? Bir matrisin *kertesi*, sütun uzayının boyutudur ya da eşdeğer olarak doğrusal bağımsız sütunların en büyük sayısıdır:

<!--en:af8230d1-->
$\mathbf{B}$ matrisimizin kertesi $1$ değerindedir: iki sütunu bağımlıdır ve hiçbiri sıfır değildir. Daha zengin bir örnek için şu $4 \times 5$ matrisi ele alalım:

<!--en:83f02ff8-->
bu matrisin kertesi $2$ değerindedir: ilk iki sütunu doğrusal bağımsızdır, buna karşılık $\binom{5}{3} = 10$ sütun üçlüsünün her biri doğrusal bağımlıdır.

<!--en:6ba10b7a-->
Dikkat çekici biçimde, dönüşümden sağ çıkan boyutların sayısı ile sıfıra ezilen boyutların sayısının toplamı her zaman girdi uzayının boyutuna eşittir.

<!--en:dba456de-->
**Önerme (kerte-sıfırlık).** *$m \times n$ boyutlu bir $\mathbf{A}$ matrisi için,*

<!--en:8a3871ca-->
**İspat.** $\ker\mathbf{A}$ alt uzayının bir $\mathbf{w}_1, \ldots, \mathbf{w}_k$ bazını seçin ve bunu $\mathbb{R}^n$ uzayının bir $\mathbf{w}_1, \ldots,
\mathbf{w}_k, \mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ bazına genişletin. (Doğrusal bağımsız herhangi bir listenin bir baza genişletilebileceği ve bir alt uzayın tüm bazlarının aynı boyutta olduğu, ispatsız kullandığımız standart gerçeklerdir.) $\mathbf{A}\mathbf{u}_1, \ldots,
\mathbf{A}\mathbf{u}_{n-k}$ görüntüleri $\operatorname{col}\mathbf{A}$ uzayını gerer; çünkü herhangi bir $\mathbf{x} \in \mathbb{R}^n$ girdisi tam bazın bir birleşimidir ve $\mathbf{w}_j$ vektörleri $\mathbf{A}$ altında sıfırlanır. Bu görüntüler aynı zamanda doğrusal bağımsızdır: $\sum_i c_i \mathbf{A}\mathbf{u}_i = \mathbf{0}$ ise $\sum_i c_i \mathbf{u}_i$ toplamı $\ker\mathbf{A}$ içinde yer alır ve dolayısıyla $\mathbf{w}_1, \ldots, \mathbf{w}_k$ vektörlerinin bir birleşimi olarak yazılabilir. Bir baz içinde bu, her $c_i = 0$ olmadıkça olanaksızdır. Dolayısıyla $\operatorname{col}\mathbf{A}$ alt uzayının boyutu $n - k$ olur. $\blacksquare$

<!--en:62aaeace-->
:numref:`fig_mdl-la-rank-nullity` ispatın inşa ettiği bazı gösterir. Bu bazın $n$ vektörünün her biri ya $\mathbf{A}$ altında sıfırlanır ya da sütun uzayına bir boyut kazandırır; hiçbir vektör ikisini birden yapmaz.

<!--en:b3dd1291-->
![Kerte-sıfırlık ispatındaki baz. $k$ adet $\mathbf{w}_1, \ldots, \mathbf{w}_k$ vektörü $\ker\mathbf{A}$ uzayını gerer ve $\mathbf{0}$ vektörüne gönderilir. $n-k$ adet $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ vektörü bunları $\mathbb{R}^n$ uzayının bir bazına tamamlar ve görüntüleri $\operatorname{col}\mathbf{A}$ uzayının bir bazını oluşturur.](../img/mdl-la-rank-nullity.svg)

<!--en:dbe21616-->
Boyutların bu korunumunu örneklerimiz üzerinde kontrol edelim. $\mathbf{B}$ için $1 + 1 = 2$ buluruz. Girişteki $256 \times 784$ Fashion-MNIST katmanı için kerte $256$ çıktı koordinatını aşamaz; dolayısıyla sıfır uzayının boyutu en az $784 - 256 = 528$ olmalıdır. $\mathbf{C}$ için sıfır uzayının boyutu $5 - 2 = 3$ olmalıdır; yani doğrusal bağımsız herhangi üç sıfır uzayı vektörü $\ker\mathbf{C}$ için bir baz oluşturur. Aşağıda $(3, -1, 3, 0, 0)$, $(1, 0, 0, 1, 0)$ ve $(0, 0, 1, 0, 1)$ vektörlerinin tümünün $\mathbf{C}$ altında sıfıra gittiğini doğruluyor ve bunları sütun olarak tutan `Z` matrisinin kertesini kontrol ediyoruz.

<!--en:fd672a89-->
$\mathbf{B}$ ve $\mathbf{C}$ matrislerinin kerteleri $1$ ve $2$ çıkar, $|\mathbf{C}\mathbf{Z}|$ matrisinin en büyük elemanı sıfırdır ve `Z` matrisinin üç sütunu kerte $3$ değerine sahiptir; bu da $2 + 3 = 5$ eşitliğini doğrular.

<!--en:f24b82e8-->
Bir matrisi sütunlar yerine satırlara göre okursak ne olur? Doğrusal bağımsız satırların en büyük sayısı olan *satır kertesi*, matrisin kaç bağımsız hiperdüzlem sınaması gerçekleştirdiğini sayar. $\mathbf{C}$ matrisinde 3. satır 1. satır ile 2. satırın toplamı ve 4. satır 1. satır ile 2. satırın farkıdır; dolayısıyla satır kertesi $2$ olup sütun kertesiyle eşleşir. Bu uyum evrenseldir.

<!--en:4459dcaf-->
**Önerme (satır kertesi sütun kertesine eşittir).** *Her $\mathbf{A}$ matrisi için doğrusal bağımsız satırların en büyük sayısı, doğrusal bağımsız sütunların en büyük sayısına eşittir.*

<!--en:bb6e9dc3-->
**İspat.** $r = \operatorname{rank}\mathbf{A}$ olsun ve $\operatorname{col}\mathbf{A}$ uzayının bir bazını $m \times r$ boyutlu bir $\mathbf{G}$ matrisinin sütunlarına yerleştirin. $\mathbf{A}$ matrisinin her sütunu $\mathbf{G}$ matrisinin sütunlarının doğrusal bir birleşimi olduğundan, $\mathbf{A}$ matrisinin $j$. sütununa ait katsayıları $r \times n$ boyutlu bir $\mathbf{H}$ matrisinin $j$. sütununda saklamak şu çarpanlara ayırmayı verir:

<!--en:06c0e30f-->
Şimdi aynı çarpımı satırlara göre okuyun. $\mathbf{A}$ matrisinin $i$. satırı $\sum_k g_{ik}\,(\textrm{row } k \textrm{ of } \mathbf{H})$ biçimindedir; dolayısıyla $\mathbf{A}$ matrisinin her satırı $\mathbf{H}$ matrisinin $r$ satırının germesinde yer alır. Böylece $\mathbf{A}$ matrisinin satır kertesi en fazla $r$ olur. Sütunları $\mathbf{A}$ matrisinin satırları olan $\mathbf{A}^\top$ için aynı savı tekrarlamak sütun kertesinin de en fazla satır kertesi kadar olduğunu gösterir; dolayısıyla ikisi birbirine eşit olmalıdır. $\blacksquare$

<!--en:a38c1a44-->
$\mathbf{A} = \mathbf{G}\mathbf{H}$ çarpanlara ayırması bir ispat aracından daha fazlasıdır. Kerte-$r$ olan her matrisin girdisini $r$ genişliğinde bir darboğazdan geçirdiğini ortaya koyar: $\mathbf{H}$, $\mathbf{x} \in \mathbb{R}^n$ vektörünü $r$ sayıya sıkıştırır ve $\mathbf{G}$ bu $r$ sayıyı tekrar $\mathbb{R}^m$ uzayına genişletir. $r$ değeri $m$ ve $n$ değerlerinden çok daha küçük olduğunda, $\mathbf{G}$ ve $\mathbf{H}$ matrislerini saklamak $mn$ yerine yalnızca $r(m + n)$ parametre gerektirir; bu da :numref:`subsec_mdl-low-rank-updates` kapsamındaki düşük kerteli güncellemelerin arkasındaki temel fikirdir.

<!--en:1e9b5d6d-->
Uygulamada sütun alt kümelerini sınayarak kerte bulmak üstel sürede çalışırdı. Elle hesap yaparken Gauss yok etme yöntemi kullanılır (bu bölümde ele alınmaz). `np.linalg.matrix_rank` gibi sayısal kütüphaneler bunun yerine kaç tane *tekil değerin* (:numref:`sec_mdl-svd-low-rank`) küçük bir toleransı aştığını sayar. Tolerans kaçınılmazdır; çünkü kerte matris elemanlarının sürekli bir fonksiyonu değildir: çok küçük bir bozulma kerteyi eksik kerteden tam kerteye sıçratabilir (:numref:`subsec_mdl-det-limits`).

<!--en:ac9be38f-->
### Matris Tersleri

<!--en:4a94a451-->
Bir $\mathbf{A}\mathbf{x}$ çıktısı verildiğinde $\mathbf{x}$ girdisini ne zaman güvenilir biçimde geri elde edebiliriz? Kare bir $\mathbf{A}$ matrisinin *tersi*, $\mathbf{A}$ dönüşümünü her iki taraftan da geri alan bir $\mathbf{A}^{-1}$ matrisidir:

<!--en:15deea9f-->
böylece her $\mathbf{x}$ girdisi için $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$ sağlanır. $ps - qr \neq 0$ koşulunu sağlayan $p, q, r, s$ elemanlarına sahip $2 \times 2$ boyutlu bir matris için açık bir formül vardır:

<!--en:cd540cf2-->
Hızlı bir çarpma işlemi bunu doğrular: $\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right)$ matrisini $\mathbf{A}$ ile herhangi bir sırada çarpmak $(ps - qr)\,\mathbf{I}$ verir ve $ps - qr$ değerine bölmek geriye $\mathbf{I}$ bırakır. $ps - qr \neq 0$ koşulu kaldırılamaz. $ps - qr = 0$ ise bu çarpım sıfır matrisidir; her iki tarafı varsayımsal bir $\mathbf{A}^{-1}$ tersiyle çarpmak $\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right) =
\mathbf{0}$ olmasını ve dolayısıyla açıkça hiçbir tersi olmayan $\mathbf{A} = \mathbf{0}$ sonucunu zorunlu kılardı. $ps - qr$ büyüklüğüyle :numref:`subsec_mdl-parallelogram-area` içinde işaretli bir alan olarak yeniden karşılaşacağız. Örnek matrisimiz için $ps - qr = 3 + 2 = 5$ olduğundan,

<!--en:dae5ae27-->
Beklendiği gibi, $\mathbf{A}^{-1}$ matrisi :numref:`subsec_mdl-column-view` içindeki çözümlü örneği tersine çevirir.

<!--en:6affe084-->
Bir ters matris ne zaman var olursa tektir. Daha da iyisi, aynı matrisin herhangi bir sol tersi ile herhangi bir sağ tersi çakışmak zorundadır: $\mathbf{L}\mathbf{A} = \mathbf{I}$ ve $\mathbf{A}\mathbf{X} = \mathbf{I}$ ise birleşme özelliği gereği,

<!--en:5f4903b1-->
Genel durumda bir ters ne zaman vardır? Kare bir matris için yanıt yalnızca sıfır uzayını ve kerte-sıfırlık teoremini gerektirir ve bu bölümün geri kalanı bu kısımdaki diğer tüm sonuçlardan çok buna dayanır.

<!--en:4dbfadfc-->
**Önerme (tersinir matrisler).** *$n \times n$ boyutlu bir $\mathbf{A}$ matrisi için aşağıdakiler eşdeğerdir:*
(i) *$\mathbf{A}$ tersinirdir;*
(ii) *$\mathbf{A}$ matrisinin sütunları doğrusal bağımsızdır;*
(iii) *$\ker\mathbf{A} = \{\mathbf{0}\}$;*
(iv) *$\operatorname{rank}\mathbf{A} = n$.*

<!--en:080621ee-->
**İspat.** (ii) ve (iii) ifadeleri :numref:`subsec_mdl-column-null-space` içindeki 2. özellik uyarınca eşdeğerdir; (iii) ve (iv) ise kerte-sıfırlık uyarınca eşdeğerdir. $\mathbf{A}$ tersinir ve $\mathbf{A}\mathbf{x} =
\mathbf{0}$ ise soldan $\mathbf{A}^{-1}$ ile çarpmak $\mathbf{x} = \mathbf{A}^{-1}\mathbf{A}\mathbf{x} = \mathbf{0}$ verir; dolayısıyla (i) ifadesi (iii) ifadesini gerektirir.

<!--en:57fd92da-->
Ters yön daha fazla iş gerektirir çünkü ters matrisi fiilen inşa etmemiz gerekir. (iv) uyarınca sütun uzayı, $\mathbb{R}^n$ uzayının $n$ boyutlu bir alt uzayıdır ve bu da $\mathbb{R}^n$ uzayının tamamı olmak zorundadır: dışındaki herhangi bir vektörü $\operatorname{col}\mathbf{A}$ bazına eklemek $\mathbb{R}^n$ içinde doğrusal bağımsız $n + 1$ vektör üretirdi ki bu olanaksızdır. Böylece $\mathbb{R}^n$ içindeki her hedef vektöre ulaşılır. (iii) ve 3. özellik uyarınca hiçbir iki girdi aynı çıktıya gitmez. Bu nedenle bir $\mathbf{X}$ matrisinin $j$. sütununu $\mathbf{A}\mathbf{x} =
\mathbf{e}_j$ denkleminin tek çözümü olarak tanımlayabiliriz. İnşa gereği $\mathbf{A}\mathbf{X} = \mathbf{I}$ olur. $\mathbf{X}$ matrisinin soldan da çalıştığını görmek için herhangi bir $\mathbf{x} \in
\mathbb{R}^n$ alın: $\mathbf{A}(\mathbf{X}\mathbf{A}\mathbf{x}) =
(\mathbf{A}\mathbf{X})\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x}$ olduğundan ve hiçbir iki girdi çakışmadığından $\mathbf{X}\mathbf{A}\mathbf{x} = \mathbf{x}$ olmalıdır. Dolayısıyla $\mathbf{X}\mathbf{A} = \mathbf{I}$ eşitliği de sağlanır ve $\mathbf{X} =
\mathbf{A}^{-1}$ elde edilir. $\blacksquare$

<!--en:1a3131cd-->
Bu sonuç :numref:`subsec_mdl-orthogonal-matrices` kapsamında açık bırakılan iddiayı anında çözüme kavuşturur. Kare bir dik $\mathbf{Q}$ matrisi için ($\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ koşulunu sağlayan), $\mathbf{Q}\mathbf{c} = \mathbf{0}$ ise $\mathbf{c} = \mathbf{Q}^\top\mathbf{Q}\mathbf{c} = \mathbf{0}$ olur; yani $\ker\mathbf{Q} = \{\mathbf{0}\}$ bulunur. Önerme gereği $\mathbf{Q}$ tersinirdir, sol tersi olan $\mathbf{Q}^\top$ matrisi $\mathbf{Q}^{-1}$ tersine eşit olmalıdır ve bu nedenle $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$ sağlanır.

<!--en:80f54214-->
Tersi olmayan kare bir matrise *tekil* matris denir; $\mathbf{B}$ bizim standart örneğimizdir. Dikdörtgen matrislerin ise hiçbir zaman iki taraflı tersi yoktur. $m \times n$ boyutlu bir matrisin kertesi en fazla $\min(m, n)$ kadardır. $m > n$ olduğunda sütun uzayının boyutu en fazla $n < m$ olur, dolayısıyla dönüşüm *örten* değildir: $\mathbb{R}^m$ içindeki bazı hedeflere asla ulaşılamaz. $n > m$ olduğunda kerte-sıfırlık en az $n - m > 0$ boyutlu bir sıfır uzayını zorunlu kılar, dolayısıyla dönüşüm *bire bir* değildir: farklı girdiler çakışır. Bir dönüşümü geriye doğru çalıştırmak her iki özelliği de gerektirir ve yukarıdaki önermenin güzelliği, kare bir matris için bunlardan herhangi birinin diğerini garanti etmesidir.

<!--en:80ba2e75-->
### Uygulamada Doğrusal Sistemlerin Çözümü

<!--en:93ac79a0-->
Matris tersi cebir ve ispatlar için vazgeçilmez bir araçtır, buna karşın sayısal hesaplamada onu neredeyse hiçbir zaman açıkça oluşturmayız. $\mathbf{A}\mathbf{x} = \mathbf{b}$ sistemini çözmeniz gerektiğinde `np.linalg.inv(A) @ b` yerine `np.linalg.solve(A, b)` kullanın.

<!--en:afc834f5-->
Bunun iki ana nedeni vardır: hız ve doğruluk. Birincisi, `solve` işlevi $\mathbf{A}$ matrisini bir kez üçgensel matrislere çarpanlarına ayırır (yaklaşık $n^3/3$ çarp-topla maliyetli bir *LU çarpanlara ayırması*) ve iki hızlı üçgensel sistem çözer. $\mathbf{A}^{-1}$ matrisini açıkça oluşturmak, henüz $\mathbf{b}$ ile çarpmadan önce bile yaklaşık $n^3$ çarp-topla, yani üç katı iş gerektirir. İkincisi, `solve` *geriye doğru kararlıdır*: hesapladığı çözüm, elemanları $\mathbf{A}$ ve $\mathbf{b}$ değerlerinden yalnızca kayan nokta yuvarlaması düzeyinde farklılık gösteren hafifçe bozulmuş bir sistemin tam çözümüdür. Sonuç olarak $\|\mathbf{A}\mathbf{x} - \mathbf{b}\|$ artığı, makine duyarlığı çarpı $\|\mathbf{A}\|\,\|\mathbf{x}\|$ mertebesinde kalır (:numref:`subsec_lin-algebra-norms` kapsamındaki spektral norm kullanılarak). `inv(A) @ b` hesabının böyle bir garantisi yoktur; artığı, $\mathbf{A}$ matrisinin tekil olmaya ne kadar yakın olduğunu ölçen $\kappa(\mathbf{A})$ *koşul sayısı* (:numref:`subsec_mdl-condition-number`) çarpanına kadar büyüyebilir.

<!--en:e22b1ab1-->
Bir matrisin tekilliğe ne kadar yakın durduğu algoritmanın değil problemin kendisinin bir özelliğidir. Çift duyarlıkta (yaklaşık on altı ondalık basamak), her iki yöntem de $\mathbf{x}$ çözümünde yaklaşık $\log_{10}\kappa(\mathbf{A})$ basamağa kadar doğruluk kaybedebilir. Bu herhangi bir sağ taraf için tam bir öngörü değil en kötü durum sınırıdır; kötü şöhretli bir örneğin bu sınıra ne kadar yaklaştığını görelim. Elemanları $h_{ij} = 1/(i + j - 1)$ olan *Hilbert matrisi*, neredeyse tekil bir matrisin klasik sınama örneğidir. $\mathbf{x}_{\textrm{true}} = \mathbf{1}$ alıyor, $10 \times 10$ Hilbert matrisi $\mathbf{H}$ için $\mathbf{b} = \mathbf{H}\mathbf{1}$ oluşturuyor ve her iki yolla da $\mathbf{x}$ vektörünü geri elde etmeye çalışıyoruz.

<!--en:38fe2c05-->
Koşul sayısı $\kappa(\mathbf{H}) \approx 1.6 \cdot 10^{13}$ değerindedir ve on üç basamağa kadar kayıp yaşanabileceği konusunda bizi uyarır. Söz verildiği gibi, `solve` artığını makine duyarlığı yakınında tutarken, `inv` tam da $\kappa$ çarpanıyla uyumlu biçimde yaklaşık on bir büyüklük mertebesi daha büyük bir artığa maruz kalır. Ancak çok küçük bir artığın doğru bir çözümü garanti etmediğine dikkat edin. Her iki yol da on altı basamağın on ikisini veya daha fazlasını kaybederek en kötü durum sınırına yaklaşır; yine de `inv` bir büyüklük mertebesinden fazla farkla daha kötüdür.

<!--en:54f467c6-->
Seyrek matrisler asla ters almamak için üçüncü ve belirleyici bir neden ekler. Yalnızca beş milyon sıfırdan farklı elemana sahip bir milyona bir milyonluk bir matris belleğe rahatça sığarken, tersi tipik olarak tamamen yoğundur ve yaklaşık $10^{12}$ eleman gerektirir.

<!--en:9bb07281-->
## Determinant

<!--en:5ebbc395-->
### Paralelkenarın Alanı

<!--en:f15aecbb-->
Bir matris alanları hangi çarpanla ölçekler? :numref:`fig_mdl-la-linear-map` çizimine geri dönüp bakın: $\mathbf{A}$ örnek matrisimiz birim kareyi (kenarları $\mathbf{e}_1$ ve $\mathbf{e}_2$, alanı $1$) kenarları $\mathbf{a}_1 = (1, -1)$ ile $\mathbf{a}_2 = (2, 3)$ ve köşeleri $(0, 0)$, $(1, -1)$, $(3, 2)$ ile $(2, 3)$ olan paralelkenara gönderir. Bu paralelkenar, alanı $12$ olan $[0, 3] \times [-1, 3]$ çevreleyen kutusunun içine tam oturur. Kutunun kullanılmayan kısmı, dik kenarları $1$ ve $1$, $2$ ve $3$, $1$ ve $1$ ile $2$ ve $3$ olan ve alanları toplamı $\tfrac12 + 3 + \tfrac12 + 3 = 7$ eden dört dik üçgenden oluşur. Çıkarma işlemi geriye $12 - 7 = 5$ alanını bırakır (:numref:`fig_mdl-la-parallelogram-area`, (a) paneli). $\mathbf{A}$ matrisi birim karenin alanını $5$ ile çarpar.

<!--en:129271ae-->
![Birim karenin $\mathbf{A}$ altındaki görüntüsünün alanı $5$ değerindedir. (a) Çevreleyen kutu yöntemi: alanı $12$ olan $[0, 3] \times [-1, 3]$ kutusu eksi toplam alanı $7$ olan dört dik üçgen. (b) Taban çarpı yükseklik: $\mathbf{a}_1 = (1, -1)$ tabanının uzunluğu $\sqrt{2}$ olup $\mathbf{n} = (1, 1)/\sqrt{2}$ birim normali ona diktir ve $\mathbf{a}_2 = (2, 3)$ kenarının taban doğrusu üzerindeki yüksekliği $\mathbf{a}_2\cdot\mathbf{n} = 5/\sqrt{2}$ değerindedir.](../img/mdl-la-parallelogram-area.svg)

<!--en:c6b28fb4-->
Üçgenleri oyup çıkarmak tek bir çizim için işe yarar, ancak köşelerin her yeni dizilişi yeni bir diyagram gerektirirdi. Taban çarpı yükseklik ise her durumu tek hamlede çözer. Paralelkenarın kenarları, genel bir $2 \times 2$ matrisin iki sütunu olan $\mathbf{u} = (p, r)$ ve $\mathbf{w} = (q, s)$ olsun. Tabanının uzunluğu $\|\mathbf{u}\|$ kadardır. $\mathbf{u}$ vektörünü saat yönünün tersine $90^\circ$ döndürmek $\mathbf{R}_{90}\mathbf{u} = (-r, p)$ verir; dolayısıyla

<!--en:a641a54d-->
tabana dik bir birim vektördür. :numref:`sec_mdl-geometry-linear-algebraic-ops` kapsamında gördüğümüz üzere, $\mathbf{w}$ vektörünün bir $\mathbf{n}$ birim vektörü boyunca işaretli bileşeni $\mathbf{w}\cdot\mathbf{n}$ nokta çarpımıdır. Geometrik olarak bu, paralelkenarın tabanı üzerindeki işaretli yüksekliğidir: $\mathbf{w}$, $\mathbf{u}$ vektörünün saat yönünün tersi tarafında yer aldığında pozitif, saat yönü tarafında yer aldığında negatiftir. Tabanı işaretli yükseklikle çarpmak şu sonucu verir:

<!--en:1922899e-->
Elverişli biçimde, $\|\mathbf{u}\|$ uzunlukları sadeleşir ve işaret durumlarına ayırmaya gerek kalmaksızın dört matris elemanında temiz bir polinom bırakır. Örnek matrisimiz için $\|\mathbf{u}\| = \sqrt{2}$, $\mathbf{n} = (1, 1)/\sqrt{2}$ ve $\mathbf{w}\cdot\mathbf{n} = 5/\sqrt{2}$ olup işaretli alan $5$ çıkar ((b) paneli); $\mathbf{a}_2$ vektörü $\mathbf{a}_1$ vektörüne göre saat yönünün tersinde kaldığı için pozitiftir.

<!--en:de3a2cca-->
$2 \times 2$ boyutlu bir matrisin *determinantını*, birim karenin görüntüsünün bu işaretli alanı olarak tanımlarız:

<!--en:0d456609-->
Büyüklüğü olan $|\det\mathbf{A}|$, dönüşümün alanı ölçeklediği çarpandır; işareti ise $\mathbf{e}_1$ ve $\mathbf{e}_2$ görüntülerinin saat yönünün tersi yönelimlerini koruyup korumadığını kaydeder. $\mathbf{A}$ için $1 \cdot 3 - 2 \cdot (-1) = 5$ elde ederiz. $\mathbf{A}$ matrisinin iki sütununun yerini değiştirmek, kenarları ters sırada listelenmiş bire bir aynı paralelkenarı geren $\left(\begin{smallmatrix}2 & 1\\ 3 & -1\end{smallmatrix}\right)$ matrisini üretir ve determinantı işaret değiştirerek $-2 - 3 = -5$ olur. Tekil $\mathbf{B}$ matrisi için $2 \cdot 2 - 1 \cdot 4 = 0$ buluruz: birim kare, $\mathbf{0}$ noktasından $(3, 6)$ noktasına uzanan sıfır alanlı doğru parçası üzerine yassılaşır.

<!--en:848ef966-->
:numref:`fig_mdl-la-determinant` her üç rejimi karşılaştırır: pozitif bir determinant yönelimi korur, negatif bir determinant yönelimi tersine çevirir ve sıfır determinant kareyi çökertir.

<!--en:4a9f4d35-->
![Üç adet $2 \times 2$ örneğimiz için işaretli alan olarak determinant. Birim kare (kesikli çizgi), sütunlar tarafından gerilen bölgeye dönüşür. (a) Determinantı $5$ olan $\mathbf{A}$: sütunlar saat yönünün tersi sıralarını korur (eğri ok). (b) Sütunlarının yeri değiştirilmiş $\mathbf{A}$, determinantı $-5$: ters yönelimli aynı paralelkenar. (c) Determinantı $0$ olan $\mathbf{B}$: kare, $y = 2x$ doğrusunun bir parçası üzerine çöker. (c) paneli, (a) ve (b) panellerinin yarısı ölçeğinde çizilmiştir.](../img/mdl-la-determinant.svg)

<!--en:17e36f2d-->
Taban çarpı yükseklik düzlemde işimizi görür. $n$ boyuta geçmek için $n$ boyutlu bir kutunun işaretli hacmine gereksinim duyarız.

<!--en:19deaac8-->
### Genel Durumda Determinant

<!--en:50bf9252-->
$\mathbb{R}^n$ içinde $n$ sütun tarafından gerilen kutunun işaretli hacmini nasıl tanımlarız? Şekilleri parçalara ayırarak yüksek boyutlu hacimleri hesaplamaya çalışmak yerine daha temiz bir yol izleriz: herhangi bir işaretli hacmin sağlaması gereken üç geometrik özelliği yazarız ve formülü bu özelliklerin tek olarak belirlemesini sağlarız. $n \times n$ boyutlu bir matrisin $\mathbf{a}_1, \ldots, \mathbf{a}_n$ sütunlarının bir fonksiyonu olarak görüldüğünde determinant şöyledir:

<!--en:01dbaee4-->
1. **Çoklu doğrusal**: diğer sütunlar sabit tutulurken her bir sütunda ayrı ayrı doğrusaldır. (Bir kutunun tek bir ayrıtını ölçeklemek hacmini aynı çarpanla ölçekler; bir ayrıtı toplam olarak yazmak hacmi buna uygun biçimde böler.)

<!--en:e03a4d28-->
2. **Almaşık**: iki sütun özdeş olduğunda sıfıra eşittir. (İki ayrıt çakıştığında kutu sıfır hacimli daha düşük boyutlu bir levhaya çöker.)

<!--en:956b805b-->
3. **Normalleştirilmiş**: $\det \mathbf{I} = 1$. (Birim küpün hacmi $1$ değerindedir.)

<!--en:b6e0b864-->
$2 \times 2$ durumundaki $ps - qr$ formülümüzün üçünü de sağladığını kontrol edin: $(p, r)$ ve $(q, s)$ değişkenlerinde doğrusaldır, $(p, r) = (q, s)$ olduğunda sıfırlanır ve $\mathbf{I}$ üzerinde $1$ değerini alır. Yalnızca bu üç aksiyomdan iki güçlü sonuç doğrudan çıkar: sütunların yerini değiştirmeye ilişkin bir kural ve üçünü birden en fazla tek bir fonksiyonun sağlayabileceğini ispatlayan açık bir formül.

<!--en:e81896dc-->
Birincisi, **herhangi iki sütunun yerini değiştirmek determinantın işaretini ters çevirir**. Nedenini görmek için iki sütun konumuna $\mathbf{u} + \mathbf{w}$ yerleştirin ve çoklu doğrusallığı kullanarak açın:

<!--en:fb1d0fad-->
Sol taraf, ilk terim ve son terimin tümü iki özdeş sütuna sahiptir; dolayısıyla almaşıklık özelliği gereği sıfırlanır. Geriye şu kalır:

<!--en:1985a9c6-->
Kutunun iki ayrıtının yerini değiştirmek, tıpkı :numref:`fig_mdl-la-determinant` içindeki (b) panelinde gördüğümüz gibi yönelimini tersine çevirir.

<!--en:d0745cfc-->
İkincisi, bu üç özellik bir formülü tamamen belirler. Her sütunu standart bazda $\mathbf{a}_j = \sum_i a_{ij}\,\mathbf{e}_i$ olarak açın ve sütun sütun çoklu doğrusallığı uygulayın. Bu işlem $\det\mathbf{A}$ değerini, her $j$ sütununda bir $i_j$ satır indisi seçimine karşılık bir tane olmak üzere $a_{i_1 1} a_{i_2 2} \cdots a_{i_n n}\, \det(\mathbf{e}_{i_1}, \ldots,
\mathbf{e}_{i_n})$ terimlerinden oluşan büyük bir toplama dönüştürür. Seçilen iki satır indisi eşit olduğunda terim almaşıklık özelliği gereği sıfırlanır. $n$ satır indisinin tümü birbirinden farklı olduğunda ise $\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n}$ listesi yalnızca $\mathbf{I}$ matrisinin sütunlarının yeniden sıralanmış halidir; dolayısıyla tekrarlı sütun değişimleri $\det(\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n})$ değerini $\pm 1$ düzeyine indirger.

<!--en:5410d3d0-->
$\mathbf{a}_1 = p\,\mathbf{e}_1 +
r\,\mathbf{e}_2$ ve $\mathbf{a}_2 = q\,\mathbf{e}_1 + s\,\mathbf{e}_2$ sütunlarına sahip $2 \times 2$ durumunda açılım dört terim içerir. Tekrarlanan baz vektörüne sahip iki terim düşer ve geriye şu kalır:

<!--en:6c7fa41c-->
böylece elle türettiğimiz işaretli alanı yeniden elde ederiz. Genel durumda $\det\mathbf{A}$, her satırdan ve her sütundan birer eleman seçmenin tüm yolları üzerinden alınan işaretli bir toplamdır. $j$. sütunda seçilen satırı $\sigma(j)$ ile yazarsak *permütasyon formülünü* elde ederiz:

<!--en:b9681263-->
burada $\sigma$, $\{1, \ldots, n\}$ kümesinin tüm $n!$ permütasyonu üzerinde değişir ve $\operatorname{sgn}(\sigma) = \det(\mathbf{e}_{\sigma(1)}, \ldots,
\mathbf{e}_{\sigma(n)})$ değeri, $\sigma$ çift sayıda yer değiştirme gerektiriyorsa $+1$, tek sayıda gerektiriyorsa $-1$ olur. Üç aksiyomu sağlayan her fonksiyon bu formüle eşit olmak zorunda olduğundan en fazla bir tane determinant bulunabilir.

<!--en:51ea03c0-->
Varlığı burada tam olarak ispatlamıyoruz. İnce nokta, $\operatorname{sgn}(\sigma)$ işaretinin iyi tanımlı olmasıdır (hiçbir permütasyon hem çift hem de tek sayıda yer değiştirmeyle oluşturulamaz); bu standart gerçeği :cite:`Horn.Johnson.2012` kaynağından alıyoruz. Bu eşlik gerçeği elde edildiğinde formül her üç aksiyomu da sağlar: her terim her sütundan bir eleman içerir (çoklu doğrusallığı verir), $\mathbf{I}$ için yalnızca birim permütasyon sağ kalır (normalleştirmeyi verir) ve almaşıklık özelliği aynı eşlik savından çıkar (bunu atlıyoruz).

<!--en:2a8a6a19-->
Normalleştirmenin türetmenin yalnızca en sonunda devreye girdiğine dikkat edin. Bu gözlem bize bir sonraki alt bölümde kullanacağımız daha keskin bir araç kazandırır: $f$ sütunların çoklu doğrusal ve almaşık *herhangi* bir fonksiyonuysa, aynı yer değiştirme kuralı ve açılım geçerli olur ve her $f(\mathbf{e}_{\sigma(1)}, \ldots, \mathbf{e}_{\sigma(n)})$ çarpanını $\operatorname{sgn}(\sigma)\,f(\mathbf{I})$ biçimine dönüştürür. Sonuç olarak,

<!--en:4377af8b-->
Kısacası, sütunların çoklu doğrusal ve almaşık her fonksiyonu determinantın bir skaler katından ibarettir.

<!--en:17f8019e-->
Küçük el hesapları için :eqref:`eq_mdl-det-permutation` terimlerini $1$. sütunda seçilen satıra göre gruplamak *kofaktör açılımını* üretir: her $a_{i1}$ elemanı, $i$. satır ve $1$. sütunun silinmesiyle oluşan $(n-1) \times (n-1)$ alt matrisin determinantını $(-1)^{i+1}$ almaşık işaretiyle ağırlıklandırılmış olarak çarpar. Şu $3 \times 3$ matris için,

<!--en:651fa5cf-->
birinci sütun boyunca açılım yapmak şunu verir:

<!--en:4d867e72-->
Böylece $\mathbf{M}$, $\mathbb{R}^3$ içindeki birim küpü hacmi $8$ olan bir kutuya dönüştürür.

<!--en:438e7575-->
Üçgensel bir matris için determinant çarpıcı biçimde basitleşir: yalnızca köşegen elemanlarının çarpımıdır. Determinant hesaplama kurallarının tümü içinde akılda tutulması gereken kural budur. $\mathbf{U}$ üst üçgensel olsun; yani $i > j$ olduğunda $u_{ij} = 0$ olsun. Permütasyon formülünde sıfırdan farklı bir terim, tümü farklı satırlarda olmak üzere her sütundan bir eleman seçmelidir. $1$. sütundan sıfırdan farklı tek eleman $1$. satırda oturur. $2$. sütundan $1$. satır zaten alınmıştır ve $3, \ldots, n$ satırları sıfırdır; bu da bizi $2$. satırı seçmeye zorlar. Sütunlar boyunca devam edildiğinde yalnızca köşegen permütasyonu sağ kalır ve sıfır yer değiştirme gerektirir; dolayısıyla

<!--en:bffb2d81-->
Aynı savı $n$. sütundan geriye doğru çalıştırmak alt üçgensel matrisleri kapsar. Daha da iyisi, bu kural bloklara uzanır. Kare $\mathbf{D}_1$ ve $\mathbf{D}_2$ köşegen bloklarının kendilerinin üçgensel olması gerekmeyen bir *blok üst üçgensel* $\left(\begin{smallmatrix}\mathbf{D}_1 & *\\ \mathbf{0} &
\mathbf{D}_2\end{smallmatrix}\right)$ matrisini ele alın. Sıfırdan farklı herhangi bir permütasyon terimi, altındaki her şey sıfır olduğu için $\mathbf{D}_1$ sütunlarındaki elemanlarını $\mathbf{D}_1$ satırlarından seçmek zorundadır. Bu seçim $\mathbf{D}_1$ satırlarının tümünü tüketir ve kalan sütunları $\mathbf{D}_2$ satırlarından seçim yapmaya zorlar; köşegen dışı $*$ bloğu hiçbir katkı yapmaz. Sağ kalan her permütasyon iki blok üzerinde bir çift bağımsız permütasyona ayrılır, işaretleri çarpılır ve toplam temiz biçimde çarpanlarına ayrılır:

<!--en:3f8d92cb-->
:numref:`fig_mdl-la-triangular-det` her iki durumda sağ kalan elemanları işaretler.

<!--en:b0f5f31c-->
![Determinanta giren elemanlar. (a) Üst üçgensel bir matriste köşegenin altındaki sıfırlar köşegen permütasyonu dışındaki her permütasyonu eler; bu nedenle determinant köşegen elemanlarının çarpımıdır. (b) Blok üst üçgensel bir matriste sıfır bloğu sağ kalan her permütasyonu $\mathbf{D}_1$ ve $\mathbf{D}_2$ köşegen bloklarıyla sınırlar. $*$ ile işaretlenen elemanlar hesaba hiç girmez.](../img/mdl-la-triangular-det.svg)

<!--en:fb686b2e-->
Bu iki kural yalnızca el hesaplarında değil modern makine öğrenmesinde de temel önemdedir. Bir normalleştirici akış, basit bir rastgele değişkeni tersinir bir sinir ağı üzerinden dönüştürür ve her adımda ağın Jacobi matrisinin log-determinantını hesaplamak zorundadır; çünkü değişken değiştirme olasılık yoğunluğunu yerel hacim ölçekleme çarpanına böler (:numref:`subsec_mdl-change-of-variables`). Bu nedenle akışlar, her katmanın üçgensel veya blok üçgensel bir Jacobi matrisine sahip olacağı biçimde tasarlanır: böylece log-determinant $n$ skaler logaritmanın toplamına indirgenir ve genel bir matris için gereken yaklaşık $n^3/3$ çarp-topla işleminden kaçınılır.

<!--en:35df33fe-->
Bir diğer kullanışlı simetri, devrik almanın determinantı değiştirmemesidir: $\det\mathbf{A}^\top = \det\mathbf{A}$. $\mathbf{A}^\top$ için permütasyon formülünde her terim $\operatorname{sgn}(\sigma)\prod_j a_{j\sigma(j)}$ biçimindedir. $j = \sigma^{-1}(i)$ koymak çarpımı $\prod_i a_{\sigma^{-1}(i)\, i}$ olarak yeniden yazar ki bu da $\sigma^{-1}$ ters permütasyonuna karşılık gelen $\mathbf{A}$ terimidir. Bir yer değiştirmeler dizisini geri almak bire bir aynı sayıda yer değiştirme gerektirdiğinden $\operatorname{sgn}(\sigma^{-1}) = \operatorname{sgn}(\sigma)$ olur. İki toplam bu nedenle bire bir aynı terimleri içerir; yani bir determinantın sütunları hakkındaki her ifade satırlar için de eşit ölçüde geçerlidir.

<!--en:d9c2034b-->
$n!$ terim içeren permütasyon formülü kesinlikle kuramsal bir araçtır ve çok küçük matrislerin ötesinde sayısal olarak asla kullanılmaz. Kütüphaneler determinantları, matrisi üçgensel çarpanlara ayırarak (`solve` işlevinde olduğu gibi) ve satır değişimleri için işareti ayarlayıp köşegen elemanlarını çarparak yaklaşık $n^3/3$ çarp-topla maliyetiyle hesaplar.

<!--en:7bcbc3b1-->
### Çarpımsallık

<!--en:baa6705a-->
$\mathbf{B}$ alanları $\det\mathbf{B}$ ile ve $\mathbf{A}$ alanları $\det\mathbf{A}$ ile ölçekliyorsa, önce $\mathbf{B}$ ve ardından $\mathbf{A}$ uygulamak alanları bu iki çarpanın çarpımıyla ölçeklemelidir. İki örneği kontrol edelim. Örnek matrisimiz için $\mathbf{A}^2 =
\left(\begin{smallmatrix}-1 & 8\\ -4 & 7\end{smallmatrix}\right)$ olup $\det\mathbf{A}^2 = -7 + 32 = 25 = 5^2$ bulunur. :numref:`subsec_mdl-composition` içindeki bileşke için $\det(\mathbf{R}_{90}\mathbf{T}) = 0 \cdot
1 - (-1) \cdot 1 = 1$ olup $\det\mathbf{R}_{90} \cdot \det\mathbf{T} =
1 \cdot 1$ ile eşleşir.

<!--en:b1af69b0-->
Basit bir döşeme resmi bunun genel durumda neden geçerli olması gerektiğini açıklar. Herhangi bir düzlemsel bölgeyi çok küçük karelerden oluşan ince bir ızgarayla kaplayın. Doğrusal bir dönüşüm uzay boyunca birörnek etki ettiğinden, her kareyi alanı özgün karenin $|\det\mathbf{A}|$ katı olan bir paralelkenara taşır. Sonuç olarak doğrusal bir dönüşüm *her* şeklin alanını $|\det\mathbf{A}|$ çarpanıyla ölçekler. Alanı $V$ olan bir bölgeye $\mathbf{B}$ uygulamak $|\det\mathbf{B}|\,V$ alanını üretir ve ardından $\mathbf{A}$ uygulamak bunu $|\det\mathbf{A}|\,|\det\mathbf{B}|\,V$ değerine ölçekler. $\mathbf{A}\mathbf{B}$ bileşkesi kendi başına tek bir doğrusal dönüşüm olduğundan ölçekleme çarpanı bu çarpım olmalıdır. :numref:`subsec_mdl-determinant-general` kapsamındaki karakterizasyonu kullanarak bu sezgiyi işaretleri de kapsayan üç satırlık bir ispata dönüştürebiliriz.

<!--en:d7840a6a-->
**Önerme (determinantın çarpımsallığı).** *Aynı boyuttaki kare $\mathbf{A}$ ve $\mathbf{B}$ matrisleri için,*

<!--en:4f47ae0f-->
**İspat.** $\mathbf{A}$ matrisini sabitleyin ve $D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ ifadesini $\mathbf{B}$ matrisinin sütunlarının bir fonksiyonu olarak ele alın. :numref:`subsec_mdl-composition` uyarınca $\mathbf{A}\mathbf{B}$ çarpımının $j$. sütunu $\mathbf{A}\mathbf{b}_j$ vektörüdür. $\mathbf{A}$ doğrusal ve $\det$ çoklu doğrusal olduğundan, $D$ fonksiyonu $\mathbf{B}$ sütunlarında çoklu doğrusaldır. $\mathbf{B}$ matrisinin iki sütunu çakışırsa $\mathbf{A}\mathbf{B}$ çarpımının karşılık gelen sütunları da çakışır; dolayısıyla $D(\mathbf{B}) = 0$ olur ve $D$ almaşıktır. Sütunların çoklu doğrusal ve almaşık her fonksiyonu determinantın bir skaler katıdır (:numref:`subsec_mdl-determinant-general`); bu da şunu verir:

<!--en:1260df23-->
:eqref:`eq_mdl-det-multiplicative` bağıntısının dört sonucu bu bölümün geri kalanı boyunca defalarca karşımıza çıkar:

<!--en:7f4c4709-->
1. *Matrisler değişmeli olmadığında bile determinantlar değişmelidir.* Determinantlar sıradan skalerler olduğundan $\det(\mathbf{A}\mathbf{B}) =
   \det\mathbf{A}\,\det\mathbf{B} = \det\mathbf{B}\,\det\mathbf{A} =
   \det(\mathbf{B}\mathbf{A})$ sağlanır. Döndürme ve kesme matrislerimiz için $\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$ olmasına karşın her iki çarpımın determinantı da $1$ değerindedir.

<!--en:9a085680-->
2. *Benzerlik değişmezliği.* Tersinir herhangi bir $\mathbf{V}$ matrisi için 1. sonucu $\mathbf{V}\mathbf{A}$ ve $\mathbf{V}^{-1}$ çarpanlarına uygulamak $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
   \det(\mathbf{V}^{-1}\mathbf{V}\mathbf{A}) = \det\mathbf{A}$ eşitliğini verir. $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ matrisi, eksenleri $\mathbf{V}^{-1}$ sütunları olan koordinat sisteminde yazılmış $\mathbf{A}$ dönüşümünden ibarettir ve koordinat değiştirmek hacim ölçekleme çarpanını değiştiremez.

<!--en:b785ed27-->
3. *Ters matrisler.* $\mathbf{A}$ tersinir ise $\mathbf{B} =
   \mathbf{A}^{-1}$ koymak $\det\mathbf{A}\,\det\mathbf{A}^{-1} =
   \det\mathbf{I} = 1$ verir. Bu nedenle her tersinir matris $\det\mathbf{A} \neq 0$ ve $\det\mathbf{A}^{-1} = 1/\det\mathbf{A}$ koşullarını sağlar (örnek matrisimiz için $1/5 = 0.2$).

<!--en:e90cc334-->
4. *Dik matrisler.* $\mathbf{Q}^\top\mathbf{Q} =
   \mathbf{I}$ üzerinde çarpımsallığı $\det\mathbf{Q}^\top = \det\mathbf{Q}$ ile birleştirmek

   $$
   \det(\mathbf{Q})^2 = \det(\mathbf{Q}^\top)\det(\mathbf{Q})
    = \det(\mathbf{Q}^\top\mathbf{Q}) = \det(\mathbf{I}) = 1,
   $$

   sonucunu, dolayısıyla $\det\mathbf{Q} = \pm 1$ eşitliğini verir. Katı hareketler hacmi asla değiştirmez ve işaret düzlemde yönelim koruyan döndürmeleri ($\det = +1$) yönelim ters çeviren yansımalardan ($\det = -1$) ayırır (:numref:`subsec_mdl-orthogonal-matrices`).

<!--en:12aa97d1-->
### Tersinirlik ve Determinant

<!--en:d5dc1dea-->
Determinant, :numref:`subsec_mdl-inverses` içindeki tersinirlik teoremine beşinci bir eşdeğer koşul ekler ve tek bir sayı olarak ifade edilen tek koşuldur. İki boyutta eşdeğerlik dolaysızdır: $ps - qr$ işaretli alanı ancak ve ancak iki sütun başlangıç noktasından geçen aynı doğru üzerinde yer aldığında (veya bunlardan biri $\mathbf{0}$ olduğunda), yani ancak ve ancak sütunlar doğrusal bağımlı olduğunda sıfırlanır. Aynı durum her boyutta geçerlidir.

<!--en:e980c79b-->
**Önerme (tersinirlik ve determinant).** *$n \times n$ boyutlu bir $\mathbf{A}$ matrisi ancak ve ancak $\det\mathbf{A} \neq 0$ ise tersinirdir. Eşdeğer olarak, $\det\mathbf{A} = 0$ olması ancak ve ancak $\mathbf{A}$ matrisinin sütunlarının doğrusal bağımlı olmasıyla mümkündür.*

<!--en:b77b5779-->
**İspat.** $\mathbf{A}$ tersinir ise çarpımsallığın 3. sonucu uyarınca $\det\mathbf{A}\,\det\mathbf{A}^{-1} = 1$ olur; dolayısıyla $\det\mathbf{A} \neq 0$ bulunur. Tersine, $\mathbf{A}$ matrisinin tersinir olmadığını varsayın. :numref:`subsec_mdl-inverses` içindeki önerme uyarınca sütunları doğrusal bağımlıdır, dolayısıyla bir sütun diğerlerinin bir birleşimidir: $\mathbf{a}_j = \sum_{i \neq j} c_i\mathbf{a}_i$. $j$. sütunu çoklu doğrusallıkla açmak $\det\mathbf{A} = \sum_{i \neq j} c_i\det(\ldots, \mathbf{a}_i, \ldots)$ toplamını verir; burada $\mathbf{a}_i$ artık hem $i$. konumda hem de $j$. konumda görünür. Her terim iki özdeş sütuna sahiptir ve bu nedenle almaşıklık özelliği gereği sıfırlanır. $\blacksquare$

<!--en:b934f937-->
Örnek matrisimiz için $\det\mathbf{A} = 5 \neq 0$ tersinirliği belgeler; $\mathbf{B}$ için $\det\mathbf{B} = 0$ tekilliği doğrular. Bununla birlikte bu teoremin neyi vaat *etmediğini* aklınızda tutun: sıfırdan farklı bir determinant $\mathbf{A}^{-1}$ tersinin matematiksel olarak var olduğunu garanti eder, sayısal olarak hesaplanmasının güvenli olduğunu değil (:numref:`subsec_mdl-det-limits`).

<!--en:66d12e21-->
### Blok Matrisler ve Düşük Kerteli Güncellemeler

<!--en:b05022a0-->
Çoğu zaman bir matrisin bir parçasının tersini zaten biliriz: tek bir bloğun tersini ya da matrisin küçük bir değişiklikten önceki halinin tersini. Bunu yeniden kullanabilir miyiz? Yanıt, sayılar yerine bloklar üzerinde yürütülen tek bir yok etme adımından gelir. Kare bir $\mathbf{M}$ matrisini, $\mathbf{M}_{11}$ kare ve tersinir olmak üzere dört bloğa ($\mathbf{M}_{11}$, $\mathbf{M}_{12}$, $\mathbf{M}_{21}$ ve $\mathbf{M}_{22}$) ayırın. Birinci blok satırın $\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$ katını ikinciden çıkarmak sol alt bloğu sıfırlar; sütunlar üzerindeki aynı adım ise sağ üst bloğu sıfırlar. Bir çarpım olarak yazıldığında bu ifade şöyle okunur:

<!--en:bdd5a9e5-->
üç çarpanı açarak çarpmak bunu doğrular. $\mathbf{S}$ matrisi, $\mathbf{M}_{11}$ bloğunun *Schur tümleyenidir*: ilk blok yok edildikten sonra $\mathbf{M}_{22}$ bloğundan geriye kalandır. $1 \times 1$ bloklara ayrılmış örnek matrisimiz için $\mathbf{S} = 3 - (-1) \cdot 1^{-1} \cdot 2
= 5$ olur.

<!--en:8ef1edc6-->
Her iki dış çarpan da köşegeninde birler bulunan üçgensel matrislerdir; dolayısıyla her birinin determinantı $1$ değerindedir. Çarpımsallık ve blok kuralı buradan $\det\mathbf{M} = \det\mathbf{M}_{11}\,\det\mathbf{S}$ eşitliğini verir (örnekte $1 \cdot 5$) ve $\mathbf{M}$ ancak ve ancak $\mathbf{S}$ tersinir ise tersinirdir. Bir dış çarpanın tersi, köşegen dışı bloğunun işaretini ters çevirerek alınır. Üç çarpanın tersini ters sırada almak bu nedenle şu sonucu verir:

<!--en:a6773a5a-->
$\mathbf{M}^{-1}$ matrisinin sağ alt bloğu yalnızca $\mathbf{S}^{-1}$ tersidir, sol üst bloğu ise $\mathbf{M}_{11}^{-1} +
\mathbf{M}_{11}^{-1}\mathbf{M}_{12}\mathbf{S}^{-1}\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$ biçimindedir. Bununla birlikte hiçbir şey bizi sol üst köşeden başlamaya zorlamaz. Önce $\mathbf{M}_{22}$ bloğunu yok etmek blokların rollerini değiştirir ve $\mathbf{M}^{-1}$ matrisinin sol üst bloğu bu kez diğer Schur tümleyeninin, yani $\mathbf{M}_{11} -
\mathbf{M}_{12}\mathbf{M}_{22}^{-1}\mathbf{M}_{21}$ matrisinin tersi olarak ortaya çıkar. Bu matris :numref:`subsec_mdl-mvn-conditioning` içinde bir Gauss dağılımının koşullu kovaryansı olarak geri döner.

<!--en:6a979864-->
Sol üst bloğa ait bu iki ifade birbiriyle uyuşmak zorundadır ve bu şaşırtıcı derecede kullanışlıdır. $n \times n$ boyutlu bir $\mathbf{A}$ matrisi için $\mathbf{A}^{-1}$ tersini bildiğimizi ve ardından $\mathbf{A}$ matrisinin, $\mathbf{U}, \mathbf{W} \in \mathbb{R}^{n \times k}$ olmak üzere $\mathbf{U}\mathbf{W}^\top$ biçiminde yazdığımız kerte-$k$ bir matris kadar değiştiğini varsayalım. Blokları $\mathbf{M}_{11} = \mathbf{A}$, $\mathbf{M}_{12} = -\mathbf{U}$, $\mathbf{M}_{21} = \mathbf{W}^\top$ ve $\mathbf{M}_{22} = \mathbf{I}_k$ olarak seçin. Bu durumda Schur tümleyenlerinden biri $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$, diğeri ise $k \times k$ boyutlu $\mathbf{I}_k +
\mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U}$ matrisi olur. İki sol üst bloğu birbirine eşitlemek *Woodbury özdeşliğini* verir:

<!--en:adcadb91-->
Bir matristeki kerte-$k$ bir değişiklik, tersini en fazla kerte-$k$ bir matris kadar değiştirir ve bu değişikliği bulmak yalnızca $k \times k$ boyutlu bir ters alma işlemi gerektirir. $\mathbf{A}^{-1}$ eldeyken güncelleme, sıfırdan bir ters almanın $n^3$ maliyeti yerine $n^2k$ mertebesinde çarp-topla gerektirir. $\mathbf{A}$ köşegen olduğunda $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$ ile bir sistem çözmek yalnızca $nk^2$ mertebesinde maliyet taşır. İki yok etme işlemi $\det\mathbf{M}$ için de iki ifade ve dolayısıyla $\det(\mathbf{A} + \mathbf{U}\mathbf{W}^\top)
= \det\mathbf{A}\,\det(\mathbf{I}_k +
\mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U})$ eşitliğini verir. $k = 1$ için içteki ters alma bir bölme işlemidir ve bu özdeşlik *Sherman-Morrison formülü* olarak bilinir:

<!--en:303f7d9e-->
Bir en küçük kareler uyumunun her seferinde tek bir örneği bünyesine katabilmesinin veya çıkarabilmesinin nedeni bu formüldür: her örnek $\mathbf{X}^\top\mathbf{X}$ matrisini kerte-bir bir terim kadar değiştirir. :exref:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update` alıştırması hem determinantı hem de tersi bir normalleştirici akışa uygular.

<!--en:0d8038f6-->
### Determinantın Sınırları

<!--en:2e9891f6-->
$\det\mathbf{A} \neq 0$ olduğunu bilmek bize bir matrisin tersinin alınabileceğini söyler, ancak matrisin uzayı çökertmeye ne kadar *yakın* olduğu ya da hangi yönler boyunca çökerttiği hakkında hiçbir şey söylemez. İki çarpıcı örnek bu noktayı zıt uçlardan ortaya koyar. Birincisi, ölçeklenmiş birim matris $0.1\,\mathbf{I}_{400}$, $10\,\mathbf{I}_{400}$ tersiyle olabilecek en iyi huylu matristir; buna karşın $10^{-400}$ olan determinantı o kadar küçüktür ki çift duyarlıklı en küçük pozitif kayan noktalı sayının altına taşarak sıfıra yuvarlanır (alttan taşma). İkincisi, aşırı kesme matrisi $\left(\begin{smallmatrix}1 & 10^8\\ 0 & 1\end{smallmatrix}\right)$ determinant olarak $1$ değerine sahiptir; ancak sol alt elemanını yalnızca $10^{-8}$ kadar değiştirmek onu tekil yapar (:exref:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`).

<!--en:ee7d19fe-->
Aşağıda, kesme matrisinin tekil değerleriyle birlikte her iki determinantı da (ilkinde işaretini ve log-büyüklüğünü güvenle elde etmek için `slogdet` kullanarak) hesaplıyoruz. Hücreyi çalıştırmadan önce NumPy'ın *değiştirilmemiş* kesme matrisi için hangi kerteyi bildireceğini tahmin edin.

<!--en:7f5e9e4c-->
Beklendiği gibi, $0.1\,\mathbf{I}_{400}$ üzerinde `det` işlevi `0.0` değerine alttan taşarken, `slogdet` işlevi $400 \ln 0.1 \approx -921.03$ değerini zahmetsizce hesaplar. Değiştirilmemiş kesme matrisinin determinantı $1$, bozulmuş kesme matrisinin determinantı ise yuvarlama sınırları içinde $0$ değerindedir; buna karşın `matrix_rank` *her ikisi* için de kerteyi $1$ olarak bildirir. Tam aritmetikte değiştirilmemiş kesme matrisinin kertesi $2$ değerindedir, ancak iki tekil değeri yaklaşık $10^8$ ve $10^{-8}$ düzeyindedir. NumPy, en büyük tekil değer çarpı matris boyutu çarpı makine duyarlığının (burada $10^8 \cdot 2 \cdot 2.2 \cdot 10^{-16} \approx 4 \cdot
10^{-8}$) altına düşen her tekil değeri sıfır kabul eder. Kesme matrisinin elemanları tam olarak saklansa bile $10^8$ büyüklüğündeki sayılarla yapılan kayan nokta aritmetiği $10^{-8}$ civarında yuvarlama hataları doğurur; bu nedenle sayısal olarak kesme matrisi tekil bir matristen ayırt edilemez.

<!--en:9b1a240e-->
Tek bir sayı, bir matrisin uzayı farklı yönler boyunca nasıl gerdiğini ve sıkıştırdığını yakalayamaz. Bu yönleri görmek için özdeğerlere ve tekil değerlere gereksinim duyarız. $\mathbf{A}$ örnek matrisimiz için özdeğerler çarpımı $5 = \det\mathbf{A}$ olan $2 \pm i$ sayılarıdır (:numref:`sec_mdl-eigendecompositions`), tekil değerler ise çarpımı $5 = |\det\mathbf{A}|$ olan yaklaşık $3.618$ ve $1.382$ sayılarıdır (:numref:`sec_mdl-svd-low-rank`). Gerçekten de her kare matris için determinant özdeğerlerinin (karmaşık çiftler dahil katlılıklarıyla sayılan) çarpımıdır ve $|\det\mathbf{A}|$ tekil değerlerinin çarpımıdır. Bir matrisin uzayı çökertmeye ne kadar yakın olduğunu ölçen şey determinant değil, en büyük tekil değerin en küçük tekil değere *oranıdır*; bu yönsel çarpanları bulmak da bir sonraki görevimizdir.

<!--en:30ac03ff-->
## Özet

<!--en:fe527adf-->
Bir matris, standart koordinat eksenlerinin nereye düştüğünü kaydeden sütunlarının tamamen belirlediği doğrusal bir dönüşümdür ve matris çarpımı sağdan sola okunan doğrusal dönüşüm bileşkesinden ibarettir. Einstein gösterimi ve `einsum`, nokta çarpımlarını, matris çarpımlarını, izleri ve dönüştürücü dikkati gibi çok eksenli tensör daralmalarını tek bir indis kuralı altında birleştirir.

<!--en:65a75cea-->
Her $m \times n$ boyutlu matris, $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$ kerte-sıfırlık teoremiyle birbirine bağlanan ulaşılabilir çıktılardan oluşan bir sütun uzayı ve sıfıra gönderilen girdilerden oluşan bir sıfır uzayı tanımlar: $256 \times 784$ boyutlu bir katman zorunlu olarak en az $528$ girdi boyutunu siler. Kare bir matris için bağımsız sütunlara, önemsiz sıfır uzayına, tam kerteye, sıfırdan farklı bir determinanta ve bir terse sahip olmak tamamen eşdeğerdir. Determinant bir dönüşümün hacmi ölçeklediği işaretli çarpanı ölçer; bileşke altında çarpılır ve herhangi bir üçgensel matris için köşegen elemanlarının çarpımına eşittir. Tek bir blok yok etme adımı, blok bir matrisin determinantını ve tersini, Woodbury özdeşliği aracılığıyla da düşük kerteli bir değişiklik sonrasında bir matrisin tersini veren Schur tümleyenini üretir. Yine de sıfırdan farklı bir determinant tersin varlığını garanti etse bile matrisin tekilliğe ne kadar yakın olduğunu söyleyemez; bu soru bizi doğrudan özdeğerlere ve tekil değerlere götürür.

<!--en:2294243a-->
## Alıştırmalar

<!--en:ef3b01db-->
1. **Açıları koruyan dönüşümler.** Her gömme vektörünü aynı dik matrisle döndürmek tüm kosinüs benzerliklerini değiştirmeden bırakır. Bu problem bu özelliğe sahip her doğrusal dönüşümü bulur.
    1. Kare bir $\mathbf{A}$ matrisinin sütunları üzerinde $\mathbf{A}\mathbf{e}_1$ ile $\mathbf{A}\mathbf{e}_2$ vektörlerinin dik olmasını sağlayan koşulu bulun. $\mathbf{A} = \operatorname{diag}(1, 10)$ matrisinin bu koşulu sağladığını ancak $(1, 1)$ ile $(1, -1)$ arasındaki açıyı değiştirdiğini gösterin.
    1. Tersinir bir $\mathbf{A}$ matrisinin sıfırdan farklı her vektör çifti arasındaki açıyı koruduğunu varsayın. Bunu $i \neq j$ için $\mathbf{e}_i, \mathbf{e}_j$ ve $\mathbf{e}_i + \mathbf{e}_j, \mathbf{e}_i - \mathbf{e}_j$ çiftlerine uygulayarak bir $c > 0$ için $\mathbf{A}^\top\mathbf{A} = c^2\mathbf{I}$ olduğunu, dolayısıyla $\mathbf{Q}$ dik olmak üzere $\mathbf{A} = c\mathbf{Q}$ yazıldığını gösterin. Tersine, bu biçimdeki her matrisin tüm kosinüs benzerliklerini koruduğunu gösterin.
    1. Bunun yerine her $\mathbf{x}$ için $\|\mathbf{A}\mathbf{x}\| = \|\mathbf{x}\|$ sağlandığını varsayın. $\|\mathbf{x} + \mathbf{y}\|^2$ ve $\|\mathbf{x} - \mathbf{y}\|^2$ ifadelerini açarak $\mathbf{A}$ matrisinin her nokta çarpımını koruduğunu gösterin ve $\mathbf{A}$ matrisinin dik olduğu sonucuna varın.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`

<!--en:a04e760e-->
1. **Bir çarpımın kertesi.** Doğrusal bir otokodlayıcı, $d$ boyutlu bir girdiyi $\mathbf{W}_1 \in \mathbb{R}^{k \times d}$ ve $\mathbf{W}_2 \in \mathbb{R}^{d \times k}$ olmak üzere $k < d$ genişliğinde bir gizli katmandan $\mathbf{x} \mapsto \mathbf{W}_2\mathbf{W}_1\mathbf{x}$ dönüşümüyle geçirir.
    1. $\mathbf{A}$ matrisi $m \times n$ boyutlu ve $\mathbf{B}$ matrisi $n \times p$ boyutlu olsun. $\mathbf{A}\mathbf{B}$ sütun uzayının $\mathbf{A}$ sütun uzayında yer aldığını ve $\mathbf{B}$ sıfır uzayının $\mathbf{A}\mathbf{B}$ sıfır uzayında yer aldığını gösterin. Birinci özelliği ve ikinci özellikle birlikte kerte-sıfırlık teoremini kullanarak $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le
       \min(\operatorname{rank}\mathbf{A}, \operatorname{rank}\mathbf{B})$ eşitsizliğini ispatlayın.
    1. Buradan $\mathbf{W}_2\mathbf{W}_1$ çarpımının kertesinin en fazla $k$ olduğu sonucuna varın. Sıfır uzayının olası en küçük boyutu nedir? Otokodlayıcının üzerindeki her girdiyi tam olarak yeniden oluşturduğu bir alt uzayın en büyük boyutu nedir?
    1. İkisi de kerte iki olan, ancak $2 \times 2$ çarpımları kerte bir olan $2 \times 3$ boyutlu bir matris ile $3 \times 2$ boyutlu bir matris oluşturun.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-rank-of-product`

<!--en:7cb82b50-->
1. **Bir döndürmeyle değişmeli olan matrisler.** Matris çarpımları genel olarak değişmeli değildir. Bu problem $\mathbf{R}_{90}$ için istisnaları bulur.
    1. $\mathbf{X}\mathbf{R}_{90} = \mathbf{R}_{90}\mathbf{X}$ koşulunu sağlayan tüm $2 \times 2$ boyutlu $\mathbf{X}$ matrislerini bulun ve bunların $\left(\begin{smallmatrix}p & -q\\ q & p\end{smallmatrix}\right)
       = p\mathbf{I} + q\mathbf{R}_{90}$ biçiminde olduğunu gösterin.
    1. $\mathbf{R}_{90}^2 = -\mathbf{I}$ eşitliğini kullanarak $(p\mathbf{I} + q\mathbf{R}_{90})(r\mathbf{I} + s\mathbf{R}_{90}) =
       (pr - qs)\,\mathbf{I} + (ps + qr)\,\mathbf{R}_{90}$ olduğunu, dolayısıyla bu matrislerin $p + qi$ karmaşık sayıları gibi çarpıldığını gösterin.
    1. $(p, q) \neq (0, 0)$ için, $(\cos\phi, \sin\phi) = (p, q)/\sqrt{p^2 + q^2}$ koşulunu sağlayan $\phi$ açısıyla $p\mathbf{I} + q\mathbf{R}_{90} =
       \sqrt{p^2 + q^2}\,\mathbf{R}_\phi$, yani ölçeklenmiş bir döndürme olduğunu gösterin. Determinantını hesaplayın ve $p = q = 0$ olmadıkça tersinir olduğu sonucuna varın.
    1. $\mathbf{A}$ örnek matrisi $\mathbf{R}_{90}$ ile değişmeli midir? Her iki çarpımı da hesaplayın.
   :exlabel:`ex_mdl-linear-maps-commute-rotation`

<!--en:05419465-->
1. **Householder yansımaları.** $\mathbf{u}$, $\mathbb{R}^n$ içinde bir birim vektör ve $\mathbf{H} = \mathbf{I} - 2\mathbf{u}\mathbf{u}^\top$ olsun.
    1. $\mathbf{H}$ matrisinin simetrik ve dik olduğunu, $\mathbf{H}\mathbf{u} = -\mathbf{u}$ eşitliğini ve $\mathbf{u}$ vektörüne dik her $\mathbf{x}$ için $\mathbf{H}\mathbf{x} =
       \mathbf{x}$ sağlandığını, dolayısıyla $\mathbf{H}$ matrisinin normali $\mathbf{u}$ olan hiperdüzleme göre yansıma yaptığını gösterin.
    1. $\mathbf{P} = \mathbf{u}\mathbf{u}^\top$ olmak üzere $\mathbf{H} = \mathbf{I} - 2\mathbf{P}$ yazın ve formülü :numref:`sec_mdl-geometry-linear-algebraic-ops` kapsamındaki $\mathbf{u}$ üzerine izdüşümle açıklayın: $\mathbf{x} - 2\mathbf{P}\mathbf{x}$ ifadesi $\mathbf{x}$ vektörünün $\mathbf{u}$ yönündeki bileşenine ne yapar?
    1. $\det\mathbf{H} = -1$ olduğunu ispatlayın. $\mathbf{u}$ vektörünü dik bir $\mathbf{Q} = [\mathbf{u}\
       \mathbf{q}_2 \cdots \mathbf{q}_n]$ matrisinin sütunları olan bir ortonormal baza genişletin, $\mathbf{Q}^\top\mathbf{H}\mathbf{Q}$ çarpımını hesaplayın ve çarpımsallığı kullanın.
    1. Yansıması $(3, 4)$ vektörünü $(5, 0)$ vektörüne gönderen $\mathbf{u}$ birim vektörünü bulun (ipucu: $\mathbf{u}$ vektörü $(3, 4) - (5, 0)$ farkına paraleldir), $\mathbf{H}$ matrisini yazın ve $\det\mathbf{H} = -1$ olduğunu kontrol edin. Sütun sütun uygulanan bu tür yansımalar, kütüphanelerin bir matrisi dik ve üçgensel birer çarpana ayırma yöntemidir.
   :exlabel:`ex_mdl-linear-maps-householder`

<!--en:c1a671fe-->
1. [code] **Determinant ve tekilliğe yakınlık.** Kare bir matris ancak ve ancak determinantı sıfırdan farklıysa tersinirdir. Determinantın büyüklüğü, bir matrisin tekil olmaya ne kadar yakın olduğunu ne ölçüde iyi ölçer?
    1. $n \times n$ boyutlu bir $\mathbf{A}$ matrisi ve bir $c$ skaleri için çoklu doğrusallığı kullanarak $\det(c\mathbf{A}) = c^n\det\mathbf{A}$ eşitliğini ispatlayın ve bu özdeşliği :eqref:`eq_mdl-det-3x3` içindeki $\mathbf{M}$ matrisi üzerinde $c = 2$ için kodla kontrol edin.
    1. $n = 20$, $100$ ve $1000$ için köşegen üzerinde ve altında bağımsız standart Gauss elemanlarına sahip $n \times n$ boyutlu bir alt üçgensel matris örnekleyin. `np.linalg.slogdet` işlevinin döndürdüğü logaritmayı, üçgensel kuralın yuvarlama sınırına kadar tam kıldığı mutlak köşegen elemanlarının logaritmalarının toplamıyla karşılaştırın. İkisi hangi $n$ değerinden itibaren uyuşmazlığa düşer ve $n = 1000$ değerinde fark ne kadardır? $n = 20$ ve $n = 100$ için `np.linalg.cond` değerini hesaplayın ve bu başarısızlığı açıklayın. (Yordam matrisin üçgensel olduğunu bilmez. Diğer her matris gibi onu da satır değişimleriyle çarpanlarına ayırır.)
    1. Metin, sol alt elemandaki $10^{-8}$ büyüklüğünde bir değişikliğin $\left(\begin{smallmatrix}1 & 10^8\\ 0 &
       1\end{smallmatrix}\right)$ kesme matrisini tekil yaptığını belirtir. Bunu doğrulayın ve tek bir elemandaki daha küçük hiçbir değişikliğin matrisi tekil yapmadığını gösterin.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`

<!--en:054f5081-->
1. **Kerte-bir güncellemenin determinantı.** ● Bir *düzlemsel akış* :cite:`rezende2015variational`, $\mathbf{u}, \mathbf{w}$ vektörleri, bir $b$ skaleri ve bir $h$ skaler doğrusalsızlığı için $\mathbf{z} \in \mathbb{R}^d$ vektörünü $f(\mathbf{z}) = \mathbf{z} + \mathbf{u}\,h(\mathbf{w}\cdot\mathbf{z} + b)$ biçiminde dönüştürür. $f(\mathbf{z})$ yoğunluğunu hesaplamak $\mathbf{I} + h'(\mathbf{w}\cdot\mathbf{z} + b)\,\mathbf{u}\mathbf{w}^\top$ Jacobi matrisinin determinantını gerektirir.
    1. $n \ge 2$ olan $n \times n$ matrisler için çoklu doğrusallığı ve almaşıklık özelliğini kullanarak $\det(\mathbf{u}\mathbf{w}^\top) = 0$ olduğunu gösterin.
    1. İki çarpanlara ayırmayı doğrulayın:
       $$\begin{aligned}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{w}^\top & 1\end{bmatrix} &= \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1 + \mathbf{w}\cdot\mathbf{u}\end{bmatrix} \\ &= \begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} + \mathbf{u}\mathbf{w}^\top & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}.\end{aligned}$$
       :eqref:`eq_mdl-det-permutation` permütasyon formülünü kullanarak son sütunu $\mathbf{e}_{n+1}$ olan bir matrisin determinantının sol üst $n \times n$ bloğunun determinantına eşit olduğunu gösterin. :eqref:`eq_mdl-det-multiplicative` ve üçgensel kuraldan $\det(\mathbf{I} + \mathbf{u}\mathbf{w}^\top) = 1 + \mathbf{w}\cdot\mathbf{u}$ sonucunu çıkarın.
    1. Bir düzlemsel akışın mutlak Jacobi determinantının logaritmasını yazın ve bunu hesaplamanın maliyetini genel bir $d \times d$ determinantın maliyetiyle karşılaştırın. $h = \tanh$ için $\mathbf{u}\cdot\mathbf{w}$ çarpımının hangi değerleri Jacobi matrisini her $\mathbf{z}$ noktasında tersinir tutar?
    1. $c = h'(\mathbf{w}\cdot\mathbf{z} + b)$ olmak üzere $\mathbf{I} + c\,\mathbf{u}\mathbf{w}^\top$ Jacobi matrisinin tersini yazmak için :eqref:`eq_mdl-sherman-morrison` Sherman-Morrison formülünü kullanın. Formülün determinantın sıfırlandığı aynı $c$ değerlerinde çöktüğünü kontrol edin ve ters matrisi bir vektöre uygulamak için gereken çarp-topla sayısını bulun. Ters Jacobi matrisi $f$ fonksiyonunun kendisinin tersini almaz: $f(\mathbf{z})$ değerinden $\mathbf{z}$ vektörünü geri elde etmenin $\mathbf{w}\cdot\mathbf{z}$ için tek bir skaler denklem çözmeye indirgendiğini gösterin.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update`

<!--en:55a1533f-->
1. [code] **Dikkat için Einstein toplam gösterimi.** Sorgu, anahtar ve değer tensörlerinin şekilleri sırasıyla $(n_b, n_h, n_q, d_h)$, $(n_b, n_h, n_k, d_h)$ ve $(n_b, n_h, n_k, d_h)$ olsun.
    1. $p_{bhit}$ dikkat ağırlıkları olmak üzere $s_{bhit} = \sum_j
       q_{bhij}k_{bhtj}$ puanları ve $o_{bhij} =
       \sum_t p_{bhit}\,v_{bhtj}$ ağırlıklı değer toplamı için `einsum` dizgilerini yazın ve her ikisini de `swapaxes` ile birlikte kullanılan `@` işlemine karşı kontrol edin.
    1. Her daralmanın çarp-topla sayısını boyutların bir çarpımı olarak hesaplayın. Bunları her sorguya bir adet $d_h \times d_h$ doğrusal dönüşüm uygulamanın çarp-topla sayısıyla karşılaştırın ve puanların daha maliyetli hale geldiği $n_k$ anahtar sayısını bulun.
    1. Rastgele bir $3 \times 5$ matris için $\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$, $\operatorname{tr}(\mathbf{A}\mathbf{A}^\top)$ ve $\sum_{ij}
       a_{ij}^2$ ifadelerinin her birini tek bir `einsum` olarak yazın ve birbiriyle uyuştuğunu kontrol edin. İki eşitlikten hangisi :eqref:`eq_mdl-trace-cyclic` bağıntısının bir örneğidir ve diğeri neden geçerlidir?
   :exlabel:`ex_mdl-linear-maps-einsum-attention`

<!--en:883f609c-->
[Tartışmalar](https://d2l.discourse.group/t/36855)

<!--en:3a462572-->
Doğrusal dönüşümler olarak matrisler<br>**sütun geometrisi · bileşke ve einsum · kerte-sıfırlık · tersinirlik · determinantlar ve hacim ölçekleme**

<!--en:2ccd0091-->
::: {.slide title="Doğrusal Bir Katman Ne Zaman Bilgiyi Yok Eder?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:a4515305-->
- **Satırlardan sütunlara:** $\mathbf{A}\mathbf{x}$ çarpımını satırlara göre okumak $m$ hiperdüzlem sınamasını gösterirken, sütunlara göre okumak girdi koordinat eksenlerinin nereye düştüğünü gösterir.

<!--en:7dd06f83-->
- **Boyut darboğazları:** $256 \times 784$ boyutlu bir Fashion-MNIST katmanı aldığından daha az sayı üretir ve en az $784 - 256 = 528$ yönü sıfıra çökertir.

<!--en:f88f65a6-->
- **Tersinir ve tekil durumlar:** $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ örnek matrisi tersine çevrilebilirken, $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ matrisi $(1, 1)$ ve $(0, 3)$ girdilerini $(3, 6)$ üzerinde birleştirir.

<!--en:7a50eed7-->
::: {.slide title="Sütunlar Koordinat Eksenlerinin Görüntüleridir"}

<!--en:7378b465-->
[Sütun Geometrisi]{.kicker}

<!--en:c95d81c5-->
- **Baz vektörleri üzerindeki etki:** $\mathbf{x} = x\mathbf{e}_1 + y\mathbf{e}_2$ yazmak, $\mathbf{A}\mathbf{x}$ çarpımının $\mathbf{A}$ matrisinin sütunlarının ağırlıklı bir birleşimi olduğunu gösterir:
  $$\mathbf{A}\mathbf{x} = x\,\mathbf{A}\mathbf{e}_1 + y\,\mathbf{A}\mathbf{e}_2$$

<!--en:5c606fcd-->
- **$\mathbf{A}$ örnek matrisi:** 1. sütun $\mathbf{A}\mathbf{e}_1 = (1, -1)$ ve 2. sütun $\mathbf{A}\mathbf{e}_2 = (2, 3)$ olduğundan, $\mathbf{v} = (2, -1)$ vektörü $2(1, -1) - (2, 3) = (0, -5)$ noktasına gider.

<!--en:f7483625-->
- **Izgaranın korunması:** $\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} + \beta\mathbf{A}\mathbf{y}$ olduğundan doğrular doğru olarak kalır, başlangıç noktası sabit kalır ($\mathbf{A}\mathbf{0} = \mathbf{0}$) ve birim kare bir paralelkenara dönüşür.

<!--en:6856f3c0-->
::: {.slide title="Birim Kare Üzerinde Altı Geometrik İşlem"}

<!--en:0dc7da6f-->
[Doğrusal Dönüşüm Galerisi]{.kicker}

<!--en:0e50d297-->
- **Tam kerteli ve eksik kerteli dönüşümler:** Ölçekleme, $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ döndürmesi, $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ kesmesi ve yansıma birim kareyi 2B bir paralelkenara dönüştürürken, izdüşüm (e) ve bağımlı sütunlar (f) tüm düzlemi 1B bir doğru üzerine ezer.

<!--en:cde0f5df-->
- **Afin katmanlar ($\mathbf{W}\mathbf{x} + \mathbf{b}$):** Sıfırdan farklı bir ek girdi ötelemesi başlangıç noktasını hareket ettirir ($\mathbf{0} \mapsto \mathbf{b}$); bu da afin katmanı doğrusal bir dönüşüm ve ardından gelen bir kaydırma haline getirir.

<!--en:92d5d6a9-->
::: {.slide title="Matris Çarpımı Dönüşüm Bileşkesidir"}

<!--en:bfe139b3-->
[Bileşke]{.kicker}

<!--en:997c5c2b-->
- **Sağdan sola bileşke:** $\mathbf{v}$ vektörüne önce $\mathbf{B}$, ikinci olarak $\mathbf{A}$ uygulamak, $j$. sütunu $\mathbf{A}\mathbf{b}_j$ olan $\mathbf{A}\mathbf{B}$ çarpımını uygulamaya eşittir:
  $$\bigl(\mathbf{A}(\mathbf{B}\mathbf{v})\bigr)_i = \sum_k \Bigl(\sum_j a_{ij} b_{jk}\Bigr) v_k = \bigl((\mathbf{A}\mathbf{B})\mathbf{v}\bigr)_i$$

<!--en:1c505a47-->
- **Sıra önemlidir ($\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$):** Önce kesip sonra döndürmek $\mathbf{e}_1 \mapsto (0, 1)$ verirken, önce döndürüp sonra kesmek $\mathbf{e}_1 \mapsto (1, 1)$ verir.

<!--en:3dc4cd27-->
- **Birleşme özelliği:** Fonksiyon bileşkesi birleşmeli olduğundan $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ eşitliği kendiliğinden sağlanır.

<!--en:de1a609b-->
::: {.slide title="Dik Matrisler Uzunlukları ve Açıları Korur"}

<!--en:06b2e4b5-->
[Katı Hareketler]{.kicker}

<!--en:a4cbebd2-->
- **Ortonormal sütunlar ($\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$):** Kare $\mathbf{Q}$ matrisi $(\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y}) = \mathbf{x}^\top\mathbf{Q}^\top\mathbf{Q}\mathbf{y} = \mathbf{x}\cdot\mathbf{y}$ nokta çarpımlarını, uzunlukları ve açıları korur.

<!--en:a02cd1ee-->
- **İki taraflı ters ($\mathbf{Q}^{-1} = \mathbf{Q}^\top$):** $\mathbb{R}^2$ uzayında yalnızca $\mathbf{R}_\phi$ döndürmeleri ve yansımalar diktir.

<!--en:d8d9bdc3-->
- **Eşit uzunluklar şarttır:** $\operatorname{diag}(1, 10)$ birbirine dik sütunlara sahiptir ancak $90^\circ$ açıyı $169^\circ$ değerine büker.

<!--en:ce3a1bc9-->
::: {.slide title="Einstein Toplam Gösterimi Tensör Daralmalarını Birleştirir"}

<!--en:a85bae55-->
[İndis Gösterimi]{.kicker}

<!--en:c58ab825-->
- **Her çarpım için tek kural:** Elemanları çarpın ve `->` sonrasında yer almayan indisler üzerinden toplayın.

<!--en:ceabed54-->
- **Döngüsel iz değişmezliği:** $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \sum_{i,j} a_{ij}b_{ji} = \operatorname{tr}(\mathbf{B}\mathbf{A})$ olduğundan $\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \operatorname{tr}(\mathbf{A})$ sağlanır.

<!--en:303d5503-->
::: {.slide title="einsum ile Çok Başlıklı Dikkat Daralmaları"}

<!--en:1a9930ea-->
[Uygulamada İndis Gösterimi]{.kicker}

<!--en:5bfc4938-->
- **Adlandırılmış korunan ve toplanan eksenler:** `'bhij,bhtj->bhit'` ifadesi $b$ yığınını, $h$ başlığını, $i$ sorgusunu ve $t$ anahtarını korurken $j$ öznitelik genişliği üzerinden toplar.

<!--en:a865184c-->
- **Daralma sırası tuzağı:** $\mathbf{A}(\mathbf{B}\mathbf{v})$ hesabı $2n^2$ işlem gerektirirken $(\mathbf{A}\mathbf{B})\mathbf{v}$ hesabı $n^3$ işlem gerektirir.

<!--en:9fa0b371-->
::: {.slide title="Bir Matrisin Sütun Uzayı ve Sıfır Uzayı"}

<!--en:43a8f470-->
[Temel Alt Uzaylar]{.kicker}

<!--en:5dac562f-->
- **Sütun uzayı ($\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$):** $\mathbf{A}$ matrisinin sütunlarının germesi, yani ulaşılabilir çıktıların tam kümesi $\{\mathbf{A}\mathbf{x} : \mathbf{x} \in \mathbb{R}^n\}$.

<!--en:fffa38c6-->
- **Sıfır uzayı / çekirdek ($\ker\mathbf{A} \subseteq \mathbb{R}^n$):** Sıfıra ezilen girdilerin alt uzayı, $\{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\}$; $\mathbf{A}$ matrisinin her satırına dik olan tüm vektörlerden oluşur.

<!--en:9562901d-->
- **Tekil örnek $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$:** $\mathbf{b}_1 = 2\mathbf{b}_2$ olduğundan $\operatorname{col}\mathbf{B}$ alt uzayı $y = 2x$ doğrusudur ve $\ker\mathbf{B}$ alt uzayı $(1, -2)$ noktasından geçen doğrudur: $(1, 1)$ ve $(0, 3)$ girdileri $(1, -2)$ kadar farklıdır ve $(3, 6)$ noktasında çakışır.

<!--en:4f686ff0-->
::: {.slide title="Kerte-Sıfırlık Teoremi: Boyut Korunumu"}

<!--en:dcd9166e-->
[Kerte ve Boyut]{.kicker}

<!--en:510fc8af-->
- **Boyut korunumu:** Her $\mathbf{A} \in \mathbb{R}^{m \times n}$ için $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$ eşitliği geçerlidir.

<!--en:0daece81-->
- **Baz genişletmeyle ispat:** $\ker\mathbf{A}$ alt uzayının $\mathbf{w}_1, \ldots, \mathbf{w}_k$ bazını $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ ile genişletmek, $\operatorname{col}\mathbf{A}$ uzayını geren bağımsız $\mathbf{A}\mathbf{u}_i$ görüntülerini verir.

<!--en:0fe5068b-->
- **Darboğaz katmanları:** $256 \times 784$ boyutlu bir katmanda $\operatorname{rank}\mathbf{A} \le 256$ olduğundan $\dim\ker\mathbf{A} \ge 528$ olmak zorundadır.

<!--en:feed87e7-->
::: {.slide title="Satır Kertesi Sütun Kertesine Eşittir ve Darboğaz Çarpanları"}

<!--en:68730bc0-->
[Kerte ve Darboğazlar]{.kicker}

<!--en:666c3ae6-->
- **Kerte-$r$ çarpanlara ayırma ($\mathbf{A} = \mathbf{G}\mathbf{H}$):** $\mathbf{G} \in \mathbb{R}^{m \times r}$ bir sütun uzayı bazını ve $\mathbf{H} \in \mathbb{R}^{r \times n}$ satır uzayı baz katsayılarını tutarak satır kertesinin sütun kertesine eşit olduğunu ispatlar.

<!--en:da617ab1-->
- **Düşük kerteli depolama:** $\mathbf{G}\mathbf{H}$ çarpımı $mn$ yerine $r(m+n)$ sayı saklar.

<!--en:a677fb01-->
::: {.slide title="Matris Tersleri ve 2×2 Açık Formülü"}

<!--en:f61c5022-->
[Tersinirlik]{.kicker}

<!--en:2a2425ac-->
- **İki taraflı ters ($\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$):** Girdileri $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$ aracılığıyla tek olarak geri elde eder.

<!--en:3803a2fc-->
- **Açık $2 \times 2$ kuralı:** $ps - qr \neq 0$ olduğunda $\mathbf{A}^{-1} = \frac{1}{ps - qr}\left(\begin{smallmatrix}s & -q \\ -r & p\end{smallmatrix}\right)$.

<!--en:2273acbd-->
- **$\mathbf{A}$ örnek matrisi:** $ps - qr = 5$ değeri, $(0, -5) \mapsto (2, -1)$ dönüşümünü yapan $\mathbf{A}^{-1} = \frac{1}{5}\left(\begin{smallmatrix}3&-2\\1&1\end{smallmatrix}\right)$ matrisini verir.

<!--en:c0c943b4-->
::: {.slide title="Kare Dönüşümler İçin Tersinir Matris Teoremi"}

<!--en:f61c5022-2-->
[Tersinirlik]{.kicker}

<!--en:67096cfd-->
$n \times n$ boyutlu kare bir $\mathbf{A}$ matrisi için bire bir olmak ile $\mathbb{R}^n$ üzerine örten olmak eşdeğerdir ve alt uzay koşullarımızı birbirine bağlar:

<!--en:41657c37-->
**Önerme.** $n \times n$ boyutlu bir $\mathbf{A}$ matrisi için aşağıdakiler eşdeğerdir:
(i) $\mathbf{A}$ tersinirdir; (ii) $\mathbf{A}$ matrisinin sütunları doğrusal bağımsızdır; (iii) $\ker\mathbf{A} = \{\mathbf{0}\}$; (iv) $\operatorname{rank}\mathbf{A} = n$.

<!--en:b4af9dcc-->
- **$\mathbf{A}^{-1}$ matrisini sütun sütun inşa etmek:** $\operatorname{rank}\mathbf{A} = n$ olduğunda $\operatorname{col}\mathbf{A} = \mathbb{R}^n$ ve $\ker\mathbf{A} = \{\mathbf{0}\}$ olur; böylece her eksen için $\mathbf{A}\mathbf{x} = \mathbf{e}_j$ denkleminin tek bir $\mathbf{x}_j$ çözümü vardır ve $\mathbf{X} = [\mathbf{x}_1 \cdots \mathbf{x}_n]$ matrisini birleştirmek $\mathbf{A}\mathbf{X} = \mathbf{I}$ ile $\mathbf{X}\mathbf{A} = \mathbf{I}$ eşitliklerini verir.

<!--en:75e16ae6-->
- **Dikdörtgen matrislerin neden iki taraflı tersi yoktur:** $m > n$ (uzun biçimli) ise $\operatorname{rank}\mathbf{A} \le n < m$ olduğundan dönüşüm asla örten değildir; $n > m$ (geniş biçimli) ise $\dim\ker\mathbf{A} \ge n - m > 0$ olduğundan farklı girdiler her zaman çakışır.

<!--en:f6ba87ed-->
::: {.slide title="Sayısal Kural: Doğrusal Sistemleri Çözün, Ters Almayın"}

<!--en:23e7d6f0-->
[Sayısal Doğrusal Cebir]{.kicker}

<!--en:6014bc63-->
- **Hız ve geriye doğru kararlılık:** `np.linalg.solve(A, b)` işlevi $\mathbf{A}$ matrisini $\sim n^3/3$ işlemde LU ile çarpanlarına ayırır ve makine duyarlığında bir $\|\mathbf{A}\hat{\mathbf{x}} - \mathbf{b}\|$ artığını garanti ederken, `np.linalg.inv(A) @ b` hesabı $\sim n^3$ işlem gerektirir ve artığı $\kappa(\mathbf{A})$ çarpanına kadar şişirir:

<!--en:bf2bbb4a-->
**Koşullanma ve kararlılık:** Kötü koşullu $10 \times 10$ Hilbert matrisi ($\kappa \approx 1.6 \times 10^{13}$) üzerinde `solve` $10^{-16}$ düzeyinde bir artık sağlarken `inv` $10^{-5}$ düzeyinde bir artık bırakır; üstelik seyrek matrislerde `inv` belleği yoğun elemanlarla doldurarak seyrekliği yok eder.

<!--en:ba3adce1-->
::: {.slide title="İşaretli Paralelkenar Alanı Olarak 2×2 Determinant"}

<!--en:a2f35155-->
[Determinant]{.kicker}

<!--en:f86ef4d2-->
- **Taban çarpı işaretli yükseklik:** $\mathbf{u} = (p, r)$ ve $\mathbf{w} = (q, s)$ sütunları için $\mathbf{u}$ vektörünü $+90^\circ$ döndürmek $\mathbf{n} = (-r, p)/\|\mathbf{u}\|$ birim normalini verir.

<!--en:4928f5e1-->
- **Uzunluklar temizce sadeleşir:** $\mathbf{w}$ vektörünü $\mathbf{n}$ üzerine izdüşürmek işaretli yüksekliği verir; dolayısıyla alan şöyledir:
  $$\det\begin{bmatrix}p & q \\ r & s\end{bmatrix} = \|\mathbf{u}\|(\mathbf{w}\cdot\mathbf{n}) = ps - qr$$

<!--en:1410ea70-->
- **Örnek matris ($\det\mathbf{A} = 5$):** Çevreleyen kutu $12$ eksi dış dik üçgenler $7$ eşittir $5$ olup $1(3) - 2(-1) = 5$ ile eşleşir.

<!--en:d63303c8-->
::: {.slide title="Yönelim İşareti ve Hacim Çökmesi"}

<!--en:fd5c72fe-->
[Geometrik Rejimler]{.kicker}

<!--en:5e7fd4a8-->
- **Üç geometrik rejim:** $|\det\mathbf{A}|$ alan ölçekleme çarpanıdır: $\det > 0$ saat yönünün tersi yönelimi korur (a), $\det < 0$ sütunlar yer değiştirdiğinde yönelimi tersine çevirir (b) ve $\det = 0$ kareyi sıfır alanlı bir doğru parçası üzerine çökertir (c).

<!--en:fd5eae36-->
::: {.slide title="Üç Aksiyom n Boyutlu Determinantı Tanımlar"}

<!--en:ca855df1-->
[Genel Determinant]{.kicker}

<!--en:db49ba99-->
- **1. Her sütunda çoklu doğrusal:** $j$. sütunda ölçekleme veya toplama yapmak işaretli hacmi ölçekler veya toplar.

<!--en:8598049d-->
- **2. Almaşık (eşit sütunlarda $\det = 0$):** Çakışan sütunlar kutuyu yassılaştırır; herhangi iki sütunun yerini değiştirmek işareti ters çevirir.

<!--en:b22da505-->
- **3. Normalleştirilmiş ($\det\mathbf{I} = 1$):** $n!$ terimli $\det\mathbf{A} = \sum_\sigma \operatorname{sgn}(\sigma)\prod_j a_{\sigma(j)j}$ permütasyon toplamını tek olarak zorunlu kılar.

<!--en:da3abd08-->
::: {.slide title="Üçgensel Matrisler, Blok Kuralları ve Kofaktörler"}

<!--en:7b3213d5-->
[Determinant Hesabı]{.kicker}

<!--en:21a305e5-->
- **Üçgensel kısa yol:** Yalnızca $\sigma(j) = j$ sıfırlardan kaçınır; dolayısıyla $\det\mathbf{U} = \prod_i u_{ii}$ ve $\det\left(\begin{smallmatrix}\mathbf{D}_1 & * \\ \mathbf{0} & \mathbf{D}_2\end{smallmatrix}\right) = \det\mathbf{D}_1\det\mathbf{D}_2$ olur.

<!--en:41328772-->
- **Devrik simetrisi:** $\det\mathbf{A}^\top = \det\mathbf{A}$.

<!--en:70de0145-->
- **Normalleştirici akışlar:** Üçgensel Jacobi matrisleri $\log|\det\mathbf{J}| = \sum_i \log|J_{ii}|$ hesabını $O(d^3)$ yerine $O(d)$ mertebesinde bir toplama dönüştürür.

<!--en:3f46eb86-->
::: {.slide title="Çarpımsallık: Bileşke Altında Hacim Ölçekleme"}

<!--en:17bc2979-->
[Çarpımsallık]{.kicker}

<!--en:b86c4527-->
- **Çarpımsallık ($\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$):** $D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ fonksiyonu $\mathbf{B}$ matrisinin sütunlarında çoklu doğrusal ve almaşıktır; dolayısıyla $D(\mathbf{B}) = D(\mathbf{I})\det\mathbf{B}$ olur.

<!--en:453372a8-->
- **Temel sonuçlar:** Skaler değişmelilik $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{B}\mathbf{A})$, benzerlik değişmezliği $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \det\mathbf{A}$, $\det(\mathbf{A}^{-1}) = 1/\det\mathbf{A}$ ve $\det\mathbf{Q} = \pm 1$.

<!--en:c27bee65-->
::: {.slide title="Tersinirlik Ölçütü: det A ≠ 0"}

<!--en:49dee9dc-->
[Tersinirlik ve Hacim]{.kicker}

<!--en:2639c398-->
**Önerme (Determinant ile tersinirlik).** $n \times n$ boyutlu bir $\mathbf{A}$ matrisi ancak ve ancak $\det\mathbf{A} \neq 0$ ise tersinirdir. Eşdeğer olarak, $\det\mathbf{A} = 0$ olması ancak ve ancak $\mathbf{A}$ matrisinin sütunlarının doğrusal bağımlı olmasıyla mümkündür.

<!--en:70050730-->
- **İspat (her iki yön):**
  - Eğer $\mathbf{A}$ tersinir ise $\det(\mathbf{A})\det(\mathbf{A}^{-1}) = \det\mathbf{I} = 1$ olur ve bu da $\det\mathbf{A} = 0$ olmasını olanaksız kılar.
  - Eğer $\mathbf{A}$ tersinir değilse bir sütun diğerlerinin doğrusal bir birleşimidir, $\mathbf{a}_j = \sum_{i \neq j} c_i \mathbf{a}_i$; $j$. sütunu çoklu doğrusallıkla açmak her biri iki özdeş $\mathbf{a}_i$ sütununa sahip olan ve bu nedenle sıfırlanan determinantların bir toplamını üretir.

<!--en:74baa303-->
- **$n \times n$ matrisler için birleştirilmiş beş eşdeğerlik:** Tersinir $\iff$ bağımsız sütunlar $\iff$ $\ker\mathbf{A} = \{\mathbf{0}\}$ $\iff$ $\operatorname{rank}\mathbf{A} = n$ $\iff$ $\det\mathbf{A} \neq 0$.

<!--en:3db4b4b5-->
::: {.slide title="Determinant Büyüklüğü Neden Koşullanmayı Ölçmez?"}

<!--en:a6dc8563-->
[Sayısal Tuzaklar]{.kicker}

<!--en:4503e8cf-->
- **İki zıt hata kipi:** Çok küçük bir determinant matrisin neredeyse tekil olduğu anlamına gelmek zorunda değildir; $\det = 1$ olması da iyi koşullu bir matris anlamına gelmek zorunda değildir:

<!--en:53e7fd3c-->
- **Alttan taşma ve kötü koşullanma:** $0.1\,\mathbf{I}_{400}$ kusursuz koşulludur ($\kappa = 1$, tersi $10\,\mathbf{I}_{400}$), ancak `det` işlevi `0.0` değerine alttan taşar ($10^{-400}$, `slogdet` gerektirir); buna karşılık aşırı kesme matrisi $\left(\begin{smallmatrix}1&10^8\\0&1\end{smallmatrix}\right)$ için $\det = 1$ olmasına rağmen tekil değerler $10^8$ ve $10^{-8}$ olup tekillikten yalnızca $10^{-8}$ uzaktadır.

<!--en:281d13cb-->
::: {.slide title="Önizleme: Özdeğerler ve Tekil Değerler"}

<!--en:84a4f31e-->
[İleriye Bakış]{.kicker}

<!--en:bd5b86d1-->
- **Tek bir skaler neden yetmez:** Determinant, tüm $n$ boyut boyunca yönsel germeleri tek bir çarpımda birleştirir; böylece bir matrisin her ekseni eşit biçimde mi gerdiğini yoksa bir ekseni ezerken diğerini mi şişirdiğini gizler.

<!--en:6919740e-->
- **$\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ örnek matrisi:**
  - Özdeğerleri $\lambda_{1,2} = 2 \pm i$ olup çarpımları $(2+i)(2-i) = 5 = \det\mathbf{A}$ değerindedir (§{sec_mdl-eigendecompositions}).
  - Tekil değerleri $\sigma_1 \approx 3.618$ ve $\sigma_2 \approx 1.382$ olup çarpımları $3.618 \times 1.382 = 5 = |\det\mathbf{A}|$ değerindedir (§{sec_mdl-svd-low-rank}).

<!--en:d5ad3b48-->
- **Tekilliğe gerçek yakınlık:** Bir matrisin uzayı çökertmeye ne kadar yakın olduğunu $\det\mathbf{A}$ değil, $\kappa(\mathbf{A}) = \sigma_1/\sigma_n$ oranı ölçer.

<!--en:bb2516b3-->
::: {.slide title="Kavram Kontrolü: Doğrusal Dönüşümler, Kerte ve Determinantlar"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:104562fe-->
1. **Değişmelilik kontrolü:** $\mathbf{D} = \operatorname{diag}(2, 1)$ ile $90^\circ$ döndürme matrisi $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ değişmeli midir? Her iki çarpımı $\mathbf{e}_1 = (1, 0)$ üzerinde sınayın.

<!--en:1dff751f-->
2. **Uygulamada kerte-sıfırlık:** $\mathbf{M} = \left(\begin{smallmatrix}1&1\\2&2\end{smallmatrix}\right)$ için sütun uzayı, sıfır uzayının bir baz vektörü, kertesi ve determinantı nedir?

<!--en:099cff9e-->
3. **Otokodlayıcı darboğazı:** Doğrusal bir $\mathbf{W}_2\mathbf{W}_1$ otokodlayıcısı $\mathbb{R}^{100} \to \mathbb{R}^{16} \to \mathbb{R}^{100}$ dönüşümü yapar. $\ker(\mathbf{W}_2\mathbf{W}_1)$ alt uzayının olası en küçük boyutu nedir?

<!--en:7cbf5152-->
**Yanıtlar:**
**1.** Hayır: $\mathbf{R}_{90}\mathbf{D}\mathbf{e}_1 = \mathbf{R}_{90}(2, 0) = (0, 2)$ iken $\mathbf{D}\mathbf{R}_{90}\mathbf{e}_1 = \mathbf{D}(0, 1) = (0, 1)$ olur.
**2.** Her iki sütun da $(1, 2)$ olduğundan $\operatorname{col}\mathbf{M}$ alt uzayı $y = 2x$ doğrusudur, $\ker\mathbf{M} = \operatorname{span}\{(1, -1)\}$, $\operatorname{rank}\mathbf{M} = 1$ ve $\det\mathbf{M} = 2 - 2 = 0$ bulunur.
**3.** Ara uzayın boyutu $16$ olduğundan $\operatorname{rank}(\mathbf{W}_2\mathbf{W}_1) \le 16$ ve $\dim\ker(\mathbf{W}_2\mathbf{W}_1) \ge 100 - 16 = 84$ olur.

<!--en:1d9ec1c6-->
::: {.slide title="Özet: Doğrusal Dönüşümler Olarak Matrisler"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:af6f9890-->
| Kavram | Matematiksel kural | Geometrik anlamı ve derin öğrenmedeki rolü |

<!--en:629cc03b-->
| **Sütun görünümü** | $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_j$, $\mathbf{a}_j = \mathbf{A}\mathbf{e}_j$ | Sütunlar koordinat eksenlerinin görüntüleridir; tüm girdi ızgarası üzerindeki etkiyi sabitler |

<!--en:8bfd1242-->
| **Bileşke ve `einsum`** | $(\mathbf{A}\mathbf{B})_{ik} = \sum_j a_{ij}b_{jk}$ | Önce $\mathbf{B}$ sonra $\mathbf{A}$ uygular; `einsum` daralmaları 4B dikkat tensörlerine genelleştirir |

<!--en:2e0f8046-->
| **Dik matris** | $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I} \iff \mathbf{Q}^{-1} = \mathbf{Q}^\top$ | Nokta çarpımlarını, Öklid normlarını ve açıları koruyan katı döndürme/yansıma |

<!--en:b3423e44-->
| **Kerte-sıfırlık teoremi** | $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$ | Sağ çıkan boyutlar ($\operatorname{col}\mathbf{A}$) ile silinen boyutların ($\ker\mathbf{A}$) toplamı $n$ girdi genişliğine eşittir |

<!--en:43c9ccb4-->
| **Tersinirlik ve `solve`** | $\ker\mathbf{A} = \{\mathbf{0}\} \iff \operatorname{rank}\mathbf{A} = n \iff \det\mathbf{A} \neq 0$ | Kare dönüşüm bire bir ve örtendir; asla `inv(A)` kullanmayın, her zaman `solve(A, b)` ($n^3/3$) kullanın |

<!--en:291b4b39-->
| **Determinant hacmi** | $\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$, $\det\mathbf{U} = \prod_i u_{ii}$ | İşaretli hacim ölçekleme çarpanı; üçgensel Jacobi matrisleri akışlarda $O(n)$ maliyetli `slogdet` sağlar |
