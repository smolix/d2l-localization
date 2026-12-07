<!--en:7902ddfd-->
# İleri Okuma

<!--en:45df84d7-->
Bu konu, bölümde geliştirilen doğrusal cebiri sayısal analize, rastgele matris teorisine ve derin öğrenme uygulamalarına bağlar; ardından bölümün temel malzemesini kapsayan seçilmiş ders kitapları ve derslerin bir listesini sunar. Ana ilgi alanınız derin öğrenme ise rastgele izdüşümler, yinelemeli çözücüler, rastgele matrisler ve eğitilebilir derinlik ile eskizleme başlıklarıyla başlayın, ardından düşük kerteli dikkat ve spektral norm optimize edicileri üzerine olan son iki maddeye geçin. Kitabın başka hiçbir yeri bu konuya bağımlı değildir.

<!--en:699aefbb-->
## Geometri ve Doğrusal Dönüşümler

<!--en:73d04265-->
### Diğer İç Çarpımlar: Çekirdek Yöntemleri

<!--en:82d3bfd8-->
:numref:`subsec_mdl-nearest-mean` içindeki en yakın ortalama kuralı bir test görüntüsünü tek bir nokta çarpımı aracılığıyla iki sınıf ortalamasıyla karşılaştırarak sınıflandırır; bu da karar sınırını düz bir hiperdüzlem olmaya zorlar. Bir sınıf tişörtleri gömleklerden ayırırken olduğu gibi eğrisel olduğunda ya da kümelere bölündüğünde bu yalınlık bozulur. Çekirdek yöntemleri bire bir aynı geometrik kuralı korur ve yalnızca iç çarpımı değiştirir: $\mathbf{x}\cdot\mathbf{x}_i$ yerine başka bir, belki de sonsuz boyutlu öznitelik uzayında gerçek bir iç çarpıma karşılık gelen bir $k(\mathbf{x},\mathbf{x}_i)$ benzerlik fonksiyonu koyarız. Sınıf ortalaması o gizli uzayda bir ortalamaya dönüşür, her eğitim örneği $k(\mathbf{x},\mathbf{x}_i)$ ağırlığıyla oy kullanır ve ortaya çıkan sınır özgün girdi uzayında serbestçe bükülebilir. Gerçekte hangi eğitim noktalarının sıfırdan farklı ağırlıklara ihtiyaç duyduğunu sormak doğrudan destek vektör makinesine götürür. :citet:`Scholkopf.Smola.2002` kitaplarını tam bu sınıflandırıcıyla açar ve çekirdek yöntemlerinin tüm kuramını onun üzerine inşa eder.

<!--en:d94e6320-->
### Rastgele İzdüşümler

<!--en:ce2bf907-->
:numref:`sec_mdl-geometry-linear-algebraic-ops` içinde yüksek boyutlu $\mathbb{R}^d$ uzayındaki rastgele yönlerin birbirine neredeyse dik olduğunu görmüştük. Şaşırtıcı biçimde bu geometrik özellik, veriye hiç bakmadan bir veri kümesinin boyutunu küçültmemize olanak tanır. Johnson-Lindenstrauss lemması :cite:`Johnson.Lindenstrauss.1984`, herhangi bir $n$ nokta topluluğu için uygun biçimde ölçeklenmiş rastgele bir Gauss matrisiyle $\varepsilon^{-2}\log n$ mertebesindeki $k$ boyuta çarpmanın tüm $\binom{n}{2}$ ikili uzaklığı yüksek olasılıkla $1\pm\varepsilon$ çarpanı içinde koruduğunu garanti eder. Temel bileşen analizinin (:numref:`subsec_mdl-pca`) aksine rastgele bir izdüşüm tamamen veriden bağımsızdır ve hedef $k$ boyutu çevreleyen $d$ boyutuna bile bağlı değildir. Bu nedenle bu yöntem en büyük getiriyi $d$ boyutu $\varepsilon^{-2}\log n$ değerinden çok daha büyük olduğunda sağlar. :citet:`Dasgupta.Gupta.2003` açık sabitlerle son derece kısa bir ispat sunarken :citet:`Vershynin.2018` bu lemmayı rastgele vektörler için yoğunlaşma kuramının daha geniş çerçevesine yerleştirir.

<!--en:ae60100d-->
### Büyük Ölçekte Doğrusal Sistemlerin Çözümü

<!--en:2b99d2ca-->
:numref:`subsec_mdl-numerical-issues` içinde doğrusal sistemleri LU çarpanlara ayırmasıyla çözmüş ve büyük bir seyrek matrisin tersinin tipik olarak yoğun olduğunu belirtmiştik. Patolojik en kötü durum matrisleri var olduğu halde kısmi pivotlamalı Gauss elemesi kayan nokta aritmetiğinde neden bu denli güvenilir çalışır? :citet:`Trefethen.Bau.1997` en kötü durum ile pratik kararlılık arasındaki bu farkın aydınlatıcı bir açıklamasını sunar; :citet:`Higham.2002` ise alanında referans kabul edilen yuvarlama hatası analizini verir.

<!--en:aaacf8de-->
Büyük ölçekte seyrek çözücüler hiçbir zaman $\mathbf{A}^{-1}$ matrisini oluşturmaz ve çoğu zaman yoğun LU çarpanlarını kurmaktan da tamamen kaçınır. Seyrek doğrudan yöntemler eleme adımının olabildiğince az yeni sıfır dışı eleman üretmesi için bilinmeyenleri özenle yeniden sıralar. Yinelemeli yöntemler bir adım daha ileri giderek tıpkı kuvvet yinelemesinde olduğu gibi (:numref:`subsec_mdl-power-iteration`) matrise yalnızca $\mathbf{A}\mathbf{x}$ matris-vektör çarpımları aracılığıyla erişir. $\mathbf{A}$ simetrik pozitif tanımlı olduğunda :citet:`Hestenes.Stiefel.1952` tarafından geliştirilen eşlenik gradyan yöntemi, $\kappa$ sayısı :numref:`subsec_mdl-condition-number` içindeki koşul sayısı olmak üzere $k$ adımdan sonra hatayı $\mathbf{A}$ matrisinin doğurduğu normda en az $2\bigl((\sqrt\kappa-1)/(\sqrt\kappa+1)\bigr)^k$ çarpanı kadar küçültür. :citet:`Golub.Van-Loan.1996` eşlenik gradyanı ve akrabalarını tüm ayrıntılarıyla ele alır.

<!--en:e7fb8fcf-->
### Daraltma Sırası ve Tensör Ayrışımları

<!--en:f7838f1a-->
:numref:`subsec_mdl-einsum` içindeki `einsum` gösterimi birkaç tensörü daraltmanın matematiksel sonucunu belirtir, ancak ikili daraltmaların hangi sırayla yürütüleceğini açık bırakır. Bu seçim çarpıcı bir fark yaratabilir: $n\times n$ matrisler için $(\mathbf{A}\mathbf{B})\mathbf{x}$ çarpımını hesaplamak kabaca $n^3$ çarpma gerektirirken $\mathbf{A}(\mathbf{B}\mathbf{x})$ yalnızca $2n^2$ çarpma gerektirir. Çok sayıda çarpan söz konusu olduğunda en ucuz sırayı seçmek parantezlemeler üzerinde bir arama problemine dönüşür; `np.einsum(..., optimize=True)` ve `opt_einsum` paketi :cite:`Smith.Gray.2018` bu aramayı otomatikleştirir.

<!--en:efaab0e0-->
Düşük kerteli yaklaşıklama fikri matrislerin ötesinde daha yüksek mertebeli tensörlere de uzanır, ancak düşündürücü bir güçlükle birlikte gelir. Üç yönlü bir tensör, kerte-bir dış çarpımların $\mathbf{a}_i\otimes\mathbf{b}_i\otimes\mathbf{c}_i$ toplamı olarak (CP ayrışımı), her mod boyunca bir çarpan matrisiyle çarpılan küçük bir çekirdek tensör olarak (Tucker ayrışımı) ya da üç yönlü çekirdeklerden oluşan bir zincir olarak (:citet:`Oseledets.2011` tensör treni) yazılabilir. Ne yazık ki genel olarak tensörlerde Eckart-Young teoremi kadar temiz hiçbir sonuç geçerli değildir: CP kertesini belirlemek NP-zordur ve verilen bir CP kertesinde en iyi yaklaşıklama var olmayabilir bile. :citet:`Kolda.Bader.2009` derlemesi CP ve Tucker ayrışımları ile algoritmaları için standart başvuru kaynağıdır.

<!--en:058d0ee7-->
## Özdeğerler ve Spektrumlar

<!--en:e07275d5-->
### Uygulamada Özdeğerlerin Hesaplanması

<!--en:192071c2-->
Beşinci veya daha yüksek dereceden genel bir polinomun kökleri için kök işaretleriyle yazılan bir formül bulunmadığından pratik her özdeğer çözücüsü yineleme yapmak zorundadır. Daha da kötüsü, bir polinomun kökleri katsayılarındaki küçücük yuvarlama hatalarına bile olağanüstü duyarlı olabildiğinden hiçbir üretim kütüphanesi :numref:`subsec_mdl-finding-eigenvalues` içindeki karakteristik polinomu oluşturmaz. Bunun yerine `eig` önce matrisi $O(n^3)$ işlem gerektiren Hessenberg biçimine (ilk alt köşegenin altındaki her yerin sıfır olduğu biçim) indirgemek üzere ortogonal benzerlik dönüşümleri uygular. Ardından kaydırılmış QR algoritmasını çalıştırır: $\mathbf{H}-\mu\mathbf{I}=\mathbf{Q}\mathbf{R}$ çarpanlarına ayır, $\mathbf{R}\mathbf{Q}+\mu\mathbf{I}$ oluştur ve tekrarla. Her adım bir benzerlik dönüşümü olduğundan özdeğerler hiç değişmezken alt köşegen elemanları sıfıra doğru küçülür ve köşegen spektrumu açığa çıkarır (gerçel bir matrisin karmaşık eşlenik çiftleri $2\times 2$ köşegen bloklara yerleşir). Simetrik matrislerde Hessenberg biçimi üç köşegenlidir ve `eigh` bu yapıdan yararlanarak büyük hız kazançları sağlar. :citet:`Trefethen.Bau.1997` QR algoritmasını alt uzaylar üzerindeki kuvvet yinelemesinden temiz biçimde türetir; :citet:`Golub.Van-Loan.1996` ise üretim mühendisliği ayrıntılarını sunar.

<!--en:60662639-->
### Sözde Spektrumlar ve Kreiss Matris Teoremi

<!--en:4f407776-->
:numref:`subsec_mdl-pseudospectra` içinde normal olmayan bir matriste birim diskin içindeki özdeğerlerin $\|\mathbf{A}^k\|_2$ normunda büyük geçici büyümeleri engellemediğini görmüştük. Kreiss matris teoremi sözde spektrumların görsel sezgisini nicel bir sınıra dönüştürür. Kreiss sabiti $K(\mathbf{A})=\sup_{|z|>1}(|z|-1)\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2$ olarak tanımlandığında teorem herhangi bir $n\times n$ matris için en kötü durum kuvvet normunu iki yandan kıstırır: $K(\mathbf{A})\le\sup_k\|\mathbf{A}^k\|_2\le e\,n\,K(\mathbf{A})$. Alt sınırı :numref:`sec_mdl-spectra-in-practice` içindeki bir alıştırmada ispatlayabilirsiniz; üst sınır ise sözde spektrumları birim diski yakından saran bir matrisin sınırsız geçici büyüme yaşayamayacağını garanti eder. :citet:`Trefethen.Embree.2005` doğrusallaştırılmış her özdeğer kesin kararlı olduğu halde türbülansa geçen akışkan akımlarına ilişkin klasik uygulaması da dahil olmak üzere bu kuramı derinlemesine geliştirir.

<!--en:9172f9f3-->
### Karışma Süreleri ve Spektral Açıklık

<!--en:5fbf65b9-->
:numref:`sec_mdl-eigendecompositions` içindeki iki sayfalı Markov zincirinde ikinci özdeğer $1/4$ olduğundan durağan dağılıma olan uzaklık her tıklamada 4 kat küçülür. Genel bir Markov zincirinin karışması için kaç adım gerekir? Tersinir bir zincirde $1$ dışındaki tüm özdeğerler arasında en büyük modül $\lambda_\star$ olsun. Durağan dağılıma toplam değişim uzaklığında $\varepsilon$ kadar yaklaşmak için gereken adım sayısı, sabitler $\varepsilon$ değerine ve en küçük durağan olasılığa bağlı olmak üzere hem üstten hem de alttan $1/(1-\lambda_\star)$ katlarıyla sınırlanır. Tembel bir zincirde, yani mevcut durumunda en az $1/2$ olasılıkla kalan bir zincirde tüm özdeğerler negatif değildir; dolayısıyla $\lambda_\star$ doğrudan ikinci özdeğer olan $\lambda_2$ olur. Cheeger eşitsizliği bu durumda $1-\lambda_2$ spektral açıklığını her iki yönden zincirin *iletkenliğine*, yani herhangi bir altkümeden ayrılan en küçük olasılık akışının o altkümenin durağan kütlesine oranına bağlar. Başka bir deyişle yakınsama hızını doğrudan çizgenin darboğazlarından okuyabilirsiniz. :citet:`Levin.Peres.2017`, :numref:`subsec_mdl-pagerank` içinde :citet:`Horn.Johnson.2012` kaynağından aktarılan yakınsama sonuçlarıyla birlikte bu kuramı büyük bir berraklıkla sunar.

<!--en:5b7bc8fd-->
### Rastgele Matrisler ve Eğitilebilir Derinlik

<!--en:8132756a-->
:numref:`subsec_mdl-jacobian-products` içinde tekil katman Jacobi matrislerinin spektral yarıçaplarının uzun bir Jacobi çarpımının davranışını denetlemediğini gözlemlemiştik. Öyleyse çok derin bir ağın ilklemeden itibaren eğitilebilir olup olmadığını ne belirler? :citet:`Saxe.McClelland.Ganguli.2014` derin doğrusal ağların öğrenme dinamiğini tam olarak çözer ve ortogonal başlangıç ağırlıklarının eğitim süresini derinlikten bağımsız tuttuğunu, buna karşılık ölçeklenmiş Gauss ağırlıklarının derinlik büyüdükçe öğrenmeyi yavaşlattığını gösterir. Analizi doğrusal olmayan ağlara genişleten :citet:`Pennington.Schoenholz.Ganguli.2017`, girdi-çıktı Jacobi matrisinin tam tekil değer dağılımını hesaplamak üzere serbest olasılık kuramını kullanır. Tüm tekil değerlerin $1$ yakınında sıkıca kümelendiği rejim olan *dinamik izometrinin* ortogonal ağırlıklar ve $\tanh$ etkinleştirmeleriyle elde edilebildiğini, ancak ReLU ile elde edilemediğini ve bu rejimde ilklenen ağların büyük derinliklerde önemli ölçüde daha hızlı eğitildiğini gösterirler.

<!--en:71964f0e-->
### Eğitilmiş Ağırlıkların Spektrumları

<!--en:529080ae-->
:numref:`subsec_mdl-sample-covariance-mp` içindeki Marchenko-Pastur yasası, yeni ilklenmiş bir ağın ağırlık matrislerinin göründüğü biçim olan saf bağımsız gürültü matrisinin tekil değer spektrumunu betimler. :citet:`Martin.Mahoney.2021` eğitilmiş sinir ağı ağırlıklarının spektrumlarını bu rastgele matris referans çizgisiyle karşılaştırır ve eğitimin hem keskin aykırı değerler hem de kuvvet yasasına uyan ağır bir kuyruk ürettiğini gözlemler. Kuyruk üssünü örtük öz-düzenlileştirmenin bir imzası olarak yorumlarlar. Marchenko-Pastur yasasından bu sapma birçok mimaride tutarlı biçimde görülse de test verisi üzerinde değerlendirme yapmadan model kalitesini sıralamak için kuyruk üssünü kullanmak kanıtlanmış bir teoremden ziyade deneysel bir korelasyon niteliğindedir.

<!--en:ca1c595c-->
## Budanmış SVD Ötesinde Düşük Kerte

<!--en:74a64460-->
### Matris Tamamlama ve Nükleer Norm

<!--en:89c3f7a7-->
Bir film puanları matrisinin elemanlarının yalnızca yüzde birkaçı gözlenmiş olabilirken Eckart-Young teoremi (:numref:`subsec_mdl-eckart-young`) matrisin tamamının baştan bilinmesini gerektirir. Matris tamamlama, gözlenen tüm elemanlarla eşleşme kısıtı altında tıpkı $\ell_1$ normunun vektör seyrekliğinin yerini tutması gibi matris kertesinin dışbükey bir vekili olarak işlev gören $\|\mathbf{Z}\|_*=\sum_i\sigma_i$ *nükleer normu* en küçükleyerek bu boşluğu doldurur. :citet:`Candes.Recht.2009`, tekil vektörlerinin birkaç sivri bileşende toplanmak yerine koordinatlara yayılmış olması koşuluyla bu dışbükey optimizasyon probleminin altta yatan düşük kerteli bir matrisi $n^2$ adetten çok daha az sayıda rastgele gözlenmiş elemandan yüksek olasılıkla tam olarak geri kazandığını ispatlar. Soft-Impute :cite:`Mazumder.Hastie.Tibshirani.2010`, bir doldurma adımı ile tekil değerlerin yumuşak eşiklenmesini ardışık uygulayarak bu problemin cezalı sürümünü çözer.

<!--en:b8f801e1-->
### CUR Ayrışımları ve Eskizleme

<!--en:a57c7e9f-->
Budanmış SVD yaklaşıklama hatası bakımından optimal olsa da tekil vektörleri tüm satırları ve sütunları birbirine karıştırdığından yorumlanmaları güçtür ve $m\times n$ boyutlu bir matrisin tam SVD hesabını yapmak $O(mn\min(m,n))$ işlem gerektirir. Bir CUR ayrışımı ise bunun yerine veri matrisinin küçük bir $\mathbf{U}$ çekirdek matrisiyle birbirine bağlanan gerçek $\mathbf{C}$ sütunlarından ve gerçek $\mathbf{R}$ satırlarından bir yaklaşıklama kurar. :numref:`subsec_mdl-eckart-young` içinde en büyük normlu sütunları seçmeye dayalı yalın stratejinin budanmış SVD karşısında ağır biçimde kaybettiğini görmüştük. :citet:`Mahoney.Drineas.2009` bunun nasıl düzeltileceğini gösterir: sütunları ve satırları başat tekil vektörler üzerindeki izdüşümlerinin karesel uzunlukları olan *kaldıraç puanlarına* göre örneklemek, yüksek olasılıkla Eckart-Young hatasının küçük bir sabit çarpan yakınına ulaşır.

<!--en:b110febd-->
Daha geniş bir çerçevede :numref:`subsec_mdl-spectrum-control` içindeki rastgeleleştirilmiş görüntü kümesi bulucu :cite:`Halko.Martinsson.Tropp.2011` bir *eskizleme* örneğidir: büyük bir matrisi ince bir rastgele matrisle çarpın ve problemi çok daha küçük olan eskiz üzerinde çözün. :citet:`Woodruff.2014` aynı fikrin en küçük kareleri ve regresyonu nasıl hızlandırdığını, özgün veri kümesinden çok daha az satıra sahip bir eskizden optimal çözümün $1+\varepsilon$ çarpanı yakınında bir çözüm döndürdüğünü inceler.

<!--en:660c6dd9-->
### Uyarlayıcı Türevleri

<!--en:7c0a009a-->
LoRA (:numref:`subsec_mdl-low-rank-updates`), düşük kerteli $\mathbf{B}\mathbf{A}$ güncellemesini $\mathbf{B}=\mathbf{0}$ ve rastgele bir $\mathbf{A}$ ile ilkler; bu da en erken gradyan adımlarının girdiyi önceden eğitilmiş ağırlıkla ilgisiz rastgele bir $k$ boyutlu alt uzay üzerinden gördüğü anlamına gelir. Çeşitli türevler bu ilklemeyi veya parametrelemeyi yalın biçimlerde değiştirir. PiSSA :cite:`Meng.Wang.Zhang.2024`, $\mathbf{B}\mathbf{A}$ çarpımını önceden eğitilmiş ağırlığın kerte-$k$ budanmış SVD'siyle ilkler ve artığı dondurur; böylece ince ayar hemen özgün matrisin temel yönlerini uyarlamaya başlar. DoRA :cite:`Liu.Wang.Yin.ea.2024` her ağırlık sütununu skaler bir büyüklüğe ve birim bir yöne ayrıştırır, büyüklükleri doğrudan eğitir ve düşük kerteli güncellemeyi yalnızca yönlere uygular.

<!--en:c20051e6-->
### Dikkat Mekanizmasında Düşük Kerte

<!--en:b677cf9a-->
$n$ belirteçlik bir dizi üzerindeki özdikkat $n\times n$ boyutlu bir puan matrisi oluşturur ve dikkat bölümlerindeki birçok verimli mimari ya bu matrisi ya da anahtar-değer önbelleğini düşük kerteli bir çarpanlara ayırmayla değiştirir. Doğrusal dikkat (:numref:`sec_windowed-linear-attention`) dikkat puanlarını $\phi(\mathbf{q})\cdot\phi(\mathbf{k})$ öznitelik nokta çarpımları olarak ifade ederek puan matrisinin kertesini öznitelik boyutuyla sınırlar. Çok başlı gizil dikkat (:numref:`subsec_kv-cache-low-rank`) :cite:`DeepSeek-AI.2024`, her baş için ayrı anahtarlar ve değerler yerine belirteç başına tek bir düşük boyutlu gizil vektör saklayarak önbelleği sıkıştırır. Linformer :cite:`Wang.Li.Khabsa.ea.2020`, eğitilmiş dikkat matrislerinin hızla azalan tekil değerlere sahip olduğu yönündeki deneysel gözlemden yola çıkar ve anahtarlar ile değerleri dizi boyutu boyunca sabit bir uzunluğa izdüşürür.

<!--en:89b36b62-->
### Diğer Normlar Altında En Dik İniş

<!--en:48a7c0f1-->
:numref:`subsec_mdl-orthogonalized-updates` içinde bir gradyan matrisinin $\mathbf{U}\mathbf{V}^\top$ kutupsal çarpanını hesaplamıştık. Geometrik olarak bu matris, adım büyüklükleri Öklid normu yerine spektral normda ölçüldüğünde en dik iniş yönüdür. :citet:`Bernstein.Newhouse.2024` bu gözlemi derin öğrenme optimize edicileri için birleştirici bir bakış açısına dönüştürür: hareketli ortalamaları kapatıldığında Adam işaret inişine ($\ell_\infty$ normu altında en dik iniş), Shampoo ise spektral norm altında en dik inişe indirgenir. Bu açıdan bakıldığında her katman için doğru normu seçmek temel tasarım kararıdır ve güncelleme kuralı kendiliğinden ortaya çıkar. Bu fikir üzerine kurulan spektral norm optimize edicisi :numref:`sec_muon` içinde geliştirilir.

<!--en:4bf0c8ae-->
## Kitaplar, Dersler ve Notlar

<!--en:f3e47eb0-->
**Kitaplar**

<!--en:da56012a-->
- Deisenroth, Faisal ve Ong, [Mathematics for Machine Learning](https://mml-book.github.io/): Bölüm 2 (Linear Algebra), Bölüm 3 (Analytic Geometry) ve Bölüm 4 (Matrix Decompositions) kısımları bu bölümün konularını makine öğrenmesi bakış açısıyla ele alan ücretsiz bir ders kitabı.

<!--en:b9fd7f74-->
- Boyd ve Vandenberghe, [Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares](https://web.stanford.edu/~boyd/vmls/): en küçük kareler ve veri etrafında düzenlenmiş slaytlar ile kod içeren, :numref:`sec_mdl-geometry-linear-algebraic-ops` ve :numref:`sec_mdl-svd-low-rank` ile çok iyi eşleşen ücretsiz bir kitap.

<!--en:8a9663f0-->
- Gilbert Strang, [Introduction to Linear Algebra, 6th ed.](https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html) ve [Linear Algebra and Learning from Data](https://math.mit.edu/~gs/learningfromdata/): sütun resmi ve dört temel alt uzay etrafında kurulan klasik giriş kitabı ile veri analizi ve optimizasyon için SVD merkezli tamamlayıcı eseri.

<!--en:1bdf237e-->
- Sheldon Axler, [Linear Algebra Done Right, 4th ed.](https://linear.axler.net/): özdeğerler, operatörler ve spektral teoremin (:numref:`sec_mdl-eigendecompositions`) determinantsız ve ücretsiz bir incelemesi.

<!--en:0fc9888a-->
- Trefethen ve Bau, [Numerical Linear Algebra](https://people.maths.ox.ac.uk/trefethen/text.html): koşullanma, kararlılık, QR ve `solve`, `eig` ile `svd` arkasındaki kayan nokta algoritmalarının anlaşılır bir sunumu.

<!--en:6eeb657c-->
**Dersler ve Eğitim Kaynakları**

<!--en:ab5ecc55-->
- Gilbert Strang, [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) ve [MIT 18.065 Matrix Methods in Data Analysis, Signal Processing, and Machine Learning](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/): ders notları ve problem setleriyle eksiksiz video dersler.

<!--en:72749a6f-->
- 3Blue1Brown, [Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) ve Steve Brunton, [Singular Value Decomposition](https://www.youtube.com/playlist?list=PLMrJAkhIeNNSVjnsviglFoY2nXildDCcv): doğrusal dönüşümler, determinantlar, özvektörler ve SVD üzerine görsel dersler.

<!--en:f2a84ae3-->
- Kolter ve Do (Stanford CS229), [Linear Algebra Review and Reference](https://cs229.stanford.edu/section/cs229-linalg.pdf) ve Ström, Åström ve Akenine-Möller, [Immersive Linear Algebra](http://immersivemath.com/ila/index.html).

<!--en:161de105-->
[Tartışmalar](https://d2l.discourse.group/t/36856)
