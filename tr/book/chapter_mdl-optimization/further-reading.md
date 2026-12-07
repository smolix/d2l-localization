<!--en:7902ddfd-->
# İleri Okuma

<!--en:02430e52-->
Bu bölüm mevcut bölümün ötesine işaret eder ve içerdiği konuların tümü aynı derecede acil değildir. Bunlardan beşi sinir ağlarının eğitimiyle doğrudan ilgilidir; bu nedenle ilgili başlıklar altında önce onlara yer veriyoruz: kararlılığın eşiği, iterasyon ortalaması alma, aradeğerleme, Fisher matrisi ve eyer noktası yöntemleri. Kalan konular klasik optimizasyon ve sayısal analizden gelir; ardından genel ders kitapları, dersler ve tarama makaleleri sıralanır. :numref:`sec_optimization-further-reading` ise eğitimin uygulamalı tarafını tarar. Kitaptaki başka hiçbir bölüm bu bölüme dayanmadığından seçerek göz atabilirsiniz.

<!--en:7edc1d9b-->
## Gradyan Yöntemleri

<!--en:192ccab0-->
### Kararlılığın Eşiğinde Öz-Kararlılaşma

<!--en:15ea91fa-->
Bir sinir ağını tam yığın gradyan inişiyle eğittiğinizde şaşırtıcı bir durum ortaya çıkar: kaybın keskinliği (en büyük Hesse matrisi özdeğeri) $2/\eta$ kararlılık sınırına kadar tırmanır ve ardından ıraksamak yerine tam bu sınırın çevresinde salınır :cite:`Cohen.Kaur.Li.ea.2021`. :numref:`subsec_mdl-edge-of-stability` içindeki ikinci dereceden model bu davranışın ilk yarısını açıklar ve keskinlik $2/\eta$ sınırını aşar aşmaz en büyük özmodun neden büyüdüğünü gösterir; ne var ki salt ikinci dereceden bir model sınırsız ıraksama öngörür ve keskinliği neyin yeniden aşağı çektiğini açıklayamaz. :citet:`Damian.Nichani.Lee.2023`, Taylor açılımında tek bir terimi daha tutarak bu bilmeceyi çözer: en büyük özvektör yönündeki üçüncü dereceden terim. Bu yön boyunca salınımlar büyüdüğünde, söz konusu kübik eşleşme iterasyonu bizzat keskinliğin gradyanının tersi yönüne iter. Böylece keskinlik yeniden $2/\eta$ altına düşer, salınım sönümlenir ve döngü kendini tekrarlar. Üçüncü dereceden terim olmasaydı salınım denetimsiz biçimde büyürdü.

<!--en:949ee687-->
### Optimal Polinomlar ve Eşlenik Gradyanlar

<!--en:17086891-->
Özdeğerleri $[\mu, L]$ aralığında yer alan ve minimize edicisi $\mathbf{0}$ olan ikinci dereceden bir $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ fonksiyonunu minimize etmeyi ele alalım. $k$. adımı o ana dek görülen gradyanların gerdiği uzay içinde kalan her birinci mertebe yöntem, $p_k(0) = 1$ koşulunu sağlayan en fazla $k$ dereceli bir $p_k$ polinomu için $\mathbf{x}_k = p_k(\mathbf{A})\mathbf{x}_0$ biçiminde bir iterasyon üretir. Bu açıdan bakıldığında, ikinci dereceden fonksiyonlar üzerinde hızlı bir gradyan yöntemi tasarlamak, $[\mu, L]$ aralığı boyunca mümkün olduğunca küçük kalan bir polinom seçmeye eşdeğerdir. Tüm aralık üzerindeki maksimumu en küçük yapan polinom, tepe değeri ağır top momentumunda (:numref:`subsec_mdl-momentum-acceleration`) karşımıza çıkan $\rho = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ daralma çarpanının bire bir aynısıyla $2\rho^k/(1 + \rho^{2k}) \approx 2\rho^k$ olan ölçeklenmiş bir Chebyshev polinomudur. Boyut $d$, $k$'ye kıyasla büyük olduğunda özdeğerler aralığın tamamına yayılabilir; bu nedenle bu ailedeki hiçbir yöntem söz konusu en kötü durum hızını geçemez. Eşlenik gradyan yöntemi ise uygulamada daha da iyisini yapar: $\mu$ veya $L$ değerlerini bilmeye hiç ihtiyaç duymadan her adımda *gerçek* $\mathbf{A}$ matrisi ve $\mathbf{x}_0$ başlangıç noktası için $f$ fonksiyonunu minimize eden polinomu otomatik olarak bulur ve tam aritmetikte en fazla $d$ adımda sonlanır. :citet:`Nocedal.Wright.2006` (Bölüm 5) hem standart yöntemi hem de önkoşullu türevini türetir.

<!--en:35b51398-->
### Yarı Tanımlı Programlarla Doğrulanan Hızlar

<!--en:085b6ec1-->
Sıkı yakınsama hızlarını elle ispatlamak incelik gerektirmesiyle ünlüdür. :numref:`subsec_mdl-convergence-rates` içindeki elle yaptığımız ispat adım başına $1 - \mu/L$ daralma çarpanı verirken, bölümde gerekli adım sayısını yarıya indiren kesin $(1 - \mu/L)^2$ çarpanı aktarılmıştı. Bu daha sıkı sınır, *başarım kestirimi* adlı bir teknikten gelir. Elle zekice bir cebirsel hile aramak yerine :citet:`Drori.Teboulle.2014`, bir algoritmanın tüm $L$-düzgün dışbükey fonksiyonlar üzerindeki en kötü durum başarımını, iterasyonlarının ve gradyanlarının Gram matrisi (tüm ikili iç çarpımların tablosu) üzerinde bir optimizasyon problemi olarak yazar. Bu problemi üstten sınırlamak, dual çözümü doğrudan insanların denetleyebileceği bir ispat üreten küçük bir yarı tanımlı programa yol açar. :citet:`Taylor.Hendrickx.Glineur.2018` karesel çarpanı tam olarak bu yolla elde eder. Kontrol kuramı perspektifinden yaklaşan :citet:`Lessard.Recht.Packard.2016` ise gradyanı, yalnızca $\mu$ ve $L$ ile kısıtlanmış doğrusal bir dinamik sistem içindeki bilinmeyen bir doğrusal olmayan dönüşüm olarak ele alır ve boyutu adım sayısından bağımsız biçimde sabit kalan bir yarı tanımlı programla yakınsama hızlarını doğrular. Dikkat çekici biçimde aynı düzenek karşı örnekleri de ortaya çıkarır: ağır top yönteminin yakınsamadığı fonksiyonu (:numref:`subsec_mdl-momentum-acceleration`) tam bu yolla keşfetmişlerdir.

<!--en:eaaf3ff2-->
## Stokastik ve Uyarlamalı Yöntemler

<!--en:3b625f59-->
### Sabit Adımla Ortalama Alma

<!--en:34a54772-->
:numref:`subsec_mdl-stochastic-gradients` içinde gördüğümüz üzere, sabit adımlı SGD $\eta$ adım büyüklüğüyle orantılı bir gürültü tabanına yerleşir. $\eta$ değerini zamanla küçültmek bu tabanı ortadan kaldırır, ancak geç aşamadaki ilerlemeyi yavaşlatır ve çizelgeyi ayara duyarlı hale getirir. İterasyonların ortalamasını almak çok daha temiz bir çıkış yolu sunar: tekil iterasyonlar minimum çevresinde sıçramayı sürdürürken, hareketli ortalamaları sıfır ortalamalı gürültüyü birbirine götürür. :citet:`Polyak.Juditsky.1992`, $1/k$ hızından daha yavaş azalan adım büyüklükleriyle elde edilen iterasyonların ortalamasını almanın asimptotik olarak en uygun kovaryansa ulaştığını gösterir. En küçük kareler problemi için :citet:`Bach.Moulines.2013` bir adım daha ileri giderek *sabit* bir adım büyüklüğünün bile yeterli olduğunu kanıtlar: ortalaması alınmış iterasyon, güçlü dışbükeylik olmaksızın bile $n$ örnek sonunda $1/n$ mertebesinde bir hataya ulaşır.

<!--en:d7549745-->
### Aradeğerleme

<!--en:1535d3a4-->
Klasik stokastik optimizasyon, optimum noktasında tekil eğitim örneklerinin parametreleri birbiriyle çelişen yönlere çektiğini ve kaçınılmaz bir gürültü tabanı yarattığını varsayar. Modern aşırı parametreli sinir ağları ise çoğu zaman çok farklı bir rejimde çalışır: bir model her eğitim örneğine tam uyum sağladığında, örnek başına düşen her gradyan minimize edicide sıfır olur. Böylece gürültü tabanı ortadan kalkar ve güçlü dışbükey bir kayıp üzerinde sabit adımlı SGD, herhangi bir varyans azaltmaya (:numref:`sec_mdl-variance-reduction`) gerek kalmadan doğrusal hızda yakınsar. :citet:`Ma.Bassily.Belkin.2018` en küçük kareler için bu aradeğerleme rejimini çözümleyerek daha büyük mini yığınların eğitimi hızlandırmayı bıraktığı kritik yığın büyüklüğünü belirler; ilginç biçimde bu eşik, gradyan gürültüsünden ziyade örnek başına eğriliğin tam yığın eğriliğine oranıyla belirlenir. Gradyan varyansının tam gradyanın karesel normuyla orantılı olarak küçüldüğü ilişkili bir *güçlü büyüme koşulu* altında SGD, momentum hızlarını yakalayacak biçimde hızlandırılabilir bile :cite:`Vaswani.Bach.Schmidt.2019`.

<!--en:dda69add-->
### Fisher ve Gauss–Newton Matrisleri

<!--en:a1e581a9-->
K-FAC (:numref:`subsec_mdl-preconditioning-ladder`) gibi ikinci mertebe yaklaşıklamalar, beklentinin etiketleri modelin kendi kestirim dağılımından çektiği $\mathbf{F} = \mathbb{E}[\nabla\log p\,\nabla\log p^\top]$ Fisher bilgi matrisini yaklaşıklamayı hedefler :cite:`Amari.1998,Martens.Grosse.2015`. Softmax çapraz entropi ve karesel hata gibi standart kayıplar için $\mathbf{F}$, $\mathbf{H}_{\mathrm{out}}$ kaybın ağ çıktısına göre Hesse matrisi olmak üzere $\mathbf{J}^\top\mathbf{H}_{\mathrm{out}}\mathbf{J}$ Gauss-Newton matrisiyle çakışır. Daha genel olarak bu özdeşlik, ağ çıktısı bir üstel aile olabilirliğinin (:numref:`sec_mdl-exponential-family`) doğal parametresini parametrelendirdiği her durumda geçerlidir. Uygulamada sık düşülen bir tuzak, modelden örnekleme yapmak yerine aynı dış çarpımın gerçek veri kümesi etiketleri üzerinden ortalamasını alan *deneysel* Fisher matrisini bunun yerine kullanmaktır. Hesaplanması daha ucuzdur ve kod tabanlarında çoğu zaman "Fisher" adıyla etiketlenir; oysa genel durumda ne gerçek Fisher matrisine ne de Gauss-Newton matrisine eşittir :cite:`Martens.2020`.

<!--en:afea960d-->
### Ayna İnişi

<!--en:e4c6580f-->
AdaGrad'ın metrik yorumunda (:numref:`subsec_mdl-per-coordinate`) adım uzunlukları karesel bir Öklid normuyla ölçülür. Bu geometri tüm yönlerin birbirine benzediği $\mathbb{R}^d$ gibi kısıtsız uzaylara iyi uyar; ancak koordinatların negatif olmaması ve toplamlarının bire eşit kalması gereken, çarpımsal güncellemelerin çok daha doğal olduğu olasılık simpleksi üzerinde hantaldır. Ayna inişi, gradyan adımının proksimal biçimindeki $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ karesel uzaklığını bir Bregman ıraksaması $D_\phi(\mathbf{x}, \mathbf{y}) = \phi(\mathbf{x}) - \phi(\mathbf{y}) - \nabla\phi(\mathbf{y})^\top(\mathbf{x} - \mathbf{y})$ ile değiştirerek gradyan inişinin geometrisini uyarlar :cite:`Nemirovski.Yudin.1983,Beck.Teboulle.2003`. $\phi$ olarak negatif entropi seçildiğinde güncelleme $x_i \leftarrow x_i e^{-\eta g_i} / \sum_j x_j e^{-\eta g_j}$ üstel gradyan kuralına dönüşür. Gradyanlar koordinat bazında sınırlı olduğunda bu seçim, $d$ boyutlu simpleks üzerinde :numref:`subsec_mdl-per-coordinate` içinde tanımlanan pişmanlığı izdüşümlü gradyan inişinin $\sqrt{d}$ ölçeklenmesinden çok daha ılımlı olan $\sqrt{\log d}$ düzeyine iyileştirir.

<!--en:6cf784ca-->
## Kısıtlar ve Dualite

<!--en:ee84a291-->
### Eyer Noktası Yöntemleri

<!--en:4952e533-->
Lagrange dualitesinde (:numref:`subsec_mdl-strong-duality`) karşılaştığımız eyer noktaları, GAN eğitimi (:numref:`sec_basic_gan`) dahil olmak üzere iki oyunculu oyunların dengeleri olarak da doğrudan ortaya çıkar. Ne yazık ki bir oyuncuda gradyan inişi, diğerinde gradyan çıkışı eşzamanlı uygulayan saf strateji kötü davranır: basit iki doğrusal $xy$ oyununda pozitif her adım büyüklüğü için eyer noktasından dışarıya doğru sarmal çizerek uzaklaşır (Alıştırma :exref:`ex_mdl-lagrangian-duality-descent-ascent`). Ekstragradyan yöntemi ileriye bakarak bu sarmalı kırar: bir deneme adımı atar, gradyanı bu ileri bakış noktasında hesaplar ve söz konusu gradyanı asıl iterasyon noktasından uygular. Lipschitz gradyanlı dışbükey-içbükey problemlerde ortalaması alınmış iterasyonları $O(1/k)$ hızında yakınsar :cite:`Nemirovski.2004`. İyimser yöntemler (optimistic methods) ise bir önceki adımın gradyanını deneme gradyanının ucuz bir vekili olarak yeniden kullanarak yarı gradyan maliyetine benzer bir kararlılaştırıcı etki sağlar; :citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018` bu fikri GAN eğitimini kararlı hale getirmek için başarıyla uygular.

<!--en:abb5d03e-->
### Problem Sınıfları ve İç Nokta Yöntemleri

<!--en:f31a59a4-->
:numref:`subsec_mdl-worked-duals` içinde elle çözdüğümüz dual problemler, dışbükey optimizasyon sınıflarının iç içe geçmiş standart bir hiyerarşisi içinde yer alan ikinci dereceden programlardır: doğrusal programlar, ikinci dereceden programlar, ikinci mertebe koni programları ve yarı tanımlı programlar. Modern iç nokta yöntemleri bu sınıfların tamamını polinom zamanda yüksek doğrulukla çözer. $g_i(\mathbf{x}) \le 0$ eşitsizliklerini doğrudan ele almak yerine amaca düzgün bir $-\tfrac1s\sum_i \log(-g_i(\mathbf{x}))$ logaritmik engel terimi ekler ve $s$ büyüdükçe kısıtsız minimize edicileri izleyerek sınıra doğru uzanan *merkezi yolu* çizer. Bu yol üzerindeki her noktada $-1/(s\,g_i(\mathbf{x}))$ büyüklükleri otomatik olarak dual olurlu çarpanlar oluşturur ve $m$ kısıt için $m/s$ büyüklüğünde bir dualite aralığını belgeler. Bu da :numref:`sec_mdl-lagrangian-duality` içinde elle kurduğumuz optimalite sertifikalarının otomatikleştirilmiş bir karşılığını sunar :cite:`Boyd.Vandenberghe.2004,Nesterov.2018`.

<!--en:26a2b22f-->
### Operatör Bölme ve ADMM

<!--en:e35817f6-->
:numref:`subsec_mdl-proximal-operators` içindeki proksimal gradyan adımları, düzgün bir kayıp ile düzgün olmayan tek bir basit cezayı ele alır. Pek çok yapılandırılmış problem ise her iki terimin de dışbükey ve olası olarak düzgün olmadığı $\min_{\mathbf{x}} f(\mathbf{x}) + h(\mathbf{A}\mathbf{x})$ bileşik biçimine sahiptir; bunun Fenchel duali $\max_{\mathbf{y}} -f^*(-\mathbf{A}^\top\mathbf{y}) - h^*(\mathbf{y})$ şeklindedir :cite:`Rockafellar.1970`. Her birinin ayrı ayrı işlenebilmesi için iki terimi ayrıştırmak amacıyla $\mathbf{z} = \mathbf{A}\mathbf{x}$ yardımcı değişkenini tanımlar ve Lagrange fonksiyonuna $\tfrac{\tau}{2}\|\mathbf{A}\mathbf{x} - \mathbf{z}\|^2$ karesel cezasını ekleriz. Sırasıyla önce $\mathbf{x}$ üzerinde, ardından ($h$ üzerinde bir proksimal adıma indirgenen) $\mathbf{z}$ üzerinde dönüşümlü minimizasyon yapmak ve son olarak $\mathbf{y}$ üzerinde bir dual çıkış adımı atmak, her $\tau > 0$ için yakınsayan dönüşümlü yön çarpanlar yöntemini (ADMM) verir. :citet:`Boyd.Parikh.Chu.ea.2011` bu bölme işleminin büyük optimizasyon problemlerini makineler arasında doğal biçimde nasıl dağıttığını gösterir; :citet:`Parikh.Boyd.2014` ise yaygın düzenlileştiriciler ve kısıtlar için kapalı biçimli proksimal operatörlerin kullanışlı bir kataloğunu sunar.

<!--en:a5d96aa1-->
### Frank–Wolfe Yöntemi

<!--en:023bffd4-->
İzdüşümlü gradyan inişi her iterasyonda kısıt kümesi üzerine izdüşüm yapmayı gerektirir. Bir kutu veya $\ell_2$ yuvarı için bu zahmetsizdir; ancak çekirdek normu yuvarı (tekil değerlerinin toplamı verilen bir sınırı aşmayan matrisler) üzerinde tek bir izdüşüm tam bir SVD maliyeti doğurur. Frank-Wolfe yöntemi :cite:`Frank.Wolfe.1956`, bunun yerine kısıt kümesi üzerinde amacın doğrusal bir yaklaşıklamasını minimize ederek izdüşümden tamamen kaçınır: $\mathbf{s}_k = \operatorname{argmin}_{\mathbf{s} \in C} \nabla f(\mathbf{x}_k)^\top\mathbf{s}$ noktasını bulur ve $\gamma_k = 2/(k + 2)$ adım büyüklüğüyle $\mathbf{x}_{k+1} = (1 - \gamma_k)\mathbf{x}_k + \gamma_k\mathbf{s}_k$ dışbükey kombinasyonunu alır. Çekirdek normu yuvarı üzerinde bu doğrusal alt problem gradyanın yalnızca en büyük tekil vektör çiftine ihtiyaç duyar; olasılık simpleksi üzerinde ise tek bir en küçük koordinatı bulmaya indirgenir. Yöntem çapı $D$ olan bir küme üzerinde $O(LD^2/k)$ hızında yakınsar ve ek hiçbir hesaplama gerektirmeden her adımda $\nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{s}_k)$ büyüklüğü $f(\mathbf{x}_k) - f^\star$ farkı için bir üst sınır sağlar :cite:`Jaggi.2013`.

<!--en:a567f2b2-->
## Kayan Nokta Aritmetiği

<!--en:ae19a077-->
### Olasılıksal Yuvarlama Hatası Çözümlemesi

<!--en:0c9c491c-->
:numref:`subsec_mdl-catastrophic-cancellation` içindeki en kötü durum toplama sınırları, $n$ terim sırayla toplandığında $nu$ olarak doğrusal büyür; oysa uygulamada ölçülen yuvarlama hataları genellikle çok daha küçüktür. Bunun nedeni, en kötü durum çözümlemesinin her bir yuvarlama hatasının aynı olumsuz yönde ittiğini varsaymasıdır. :citet:`Higham.Mary.2019` bunun yerine tekil yuvarlama hatalarını bağımsız, sıfır ortalamalı rastgele değişkenler olarak modeller ve deneylerde tipik olarak görülen rastgele yürüyüş sönümlenmesiyle uyumlu biçimde yüksek olasılıkla geçerli $\sqrt{n}\,u$ mertebesinde sınırlar ispatlar. Aynı derecede önemli olarak, çözümlemeleri iyimser $\sqrt{n}\,u$ davranışının ne zaman bozulduğunu da netleştirir: o alt bölümdeki $10^7$ adet $0.1$ kopyasının toplamında uzun toplama dizilerinin hep aynı yönde yuvarlanması örneğinde olduğu gibi, yuvarlama hataları güçlü biçimde ilintili olduğunda.

<!--en:8f03209a-->
### Büyüme Çarpanları ve İteratif İyileştirme

<!--en:9bbef36c-->
:numref:`subsec_mdl-conditioning-revisited` içinde kısmi pivotlamalı LU ayrıştırmasının uygulamada geriye doğru kararlı olduğunu belirtmiştik. Tam anlamıyla geriye doğru hatası, *büyüme çarpanı* $\rho_n$ yok etme sırasında oluşan en büyük ara elemanın $\mathbf{A}$ matrisinin en büyük elemanına oranını ölçmek üzere, $n$'nin düşük dereceli bir polinomu çarpı $\rho_n u$ ile sınırlıdır. En kötü durumda Wilkinson'ın ünlü patolojik matrisi $\rho_n$ değerini $2^{n-1}$ düzeyine kadar çıkarır. Yine de gerçek hesaplamalarda karşılaşılan hemen her matris için $\rho_n$ ılımlı kalır ve sarsılmaz bir garantiye ihtiyaç duyarsanız QR ayrıştırması yaklaşık iki kat aritmetik maliyet karşılığında üstel büyümeyi tamamen ortadan kaldırır :cite:`Higham.2002,Trefethen.Bau.1997`. Her yerde çift hassasiyet bedeli ödemeden yüksek doğruluğu geri kazanmak amacıyla karma hassasiyetli iteratif iyileştirme, $\mathbf{A}$ matrisini fp32 biçiminde ucuza çarpanlarına ayırır, artığı fp64 biçiminde hesaplar ve düşük hassasiyetli çarpanları kullanarak bir düzeltme için çözüm yapar; :numref:`sec_mdl-numerical-stability-conditioning` sonundaki son alıştırma bu temel döngü tıkanmadan önce $\mathbf{A}$ matrisinin ne kadar kötü koşullu olabileceğini belirler. Düşük hassasiyetli çarpanları bunun yerine genel doğrusal sistemler için iteratif bir çözücü olan GMRES içinde bir önkoşullayıcı olarak kullanmak, karma hassasiyetli iyileştirmeyi çok daha ağır kötü koşullu matrislere taşır :cite:`Carson.Higham.2018`.

<!--en:06ac78b6-->
## Genel Optimizasyon Kaynakları

<!--en:f3e47eb0-->
**Kitaplar**

<!--en:416818bc-->
- [Convex Optimization – Boyd ve Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/): dışbükey kümeler ve fonksiyonlar, dualite ve iç nokta yöntemleri; ücretsiz [PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf) sürümüyle :numref:`sec_mdl-convexity`, :numref:`sec_mdl-constrained-optimization-duality` ve :numref:`sec_mdl-lagrangian-duality` için temel başvuru kaynağıdır.

<!--en:3bf8eea1-->
- [Numerical Optimization – Nocedal ve Wright (2nd ed., Springer)](https://doi.org/10.1007/978-0-387-40065-5): çizgi araması, güven bölgeleri, Newton benzeri ve eşlenik gradyan yöntemleri ile kısıtlı optimizasyonu :numref:`sec_mdl-gradient-based-optimization`, :numref:`sec_mdl-curvature-methods` ve :numref:`sec_mdl-constrained-optimization-duality` kapsamından daha derinlemesine ele alır.

<!--en:520d06d2-->
- [Lectures on Convex Optimization – Nesterov (2nd ed., Springer)](https://doi.org/10.1007/978-3-319-91578-4): karmaşıklık sınırları ve hızlandırılmış birinci mertebe yöntemler; :numref:`sec_mdl-gradient-based-optimization` ve :numref:`sec_mdl-convexity` içinde atıf yapılan genel ispatları içerir.

<!--en:27dd5000-->
- [Optimization for Data Analysis – Wright ve Recht (Cambridge, 2022)](https://www.cambridge.org/core/books/optimization-for-data-analysis/C02C3708905D236AA354D1CE1739A6A2): veri analizi için gradyan, hızlandırılmış, stokastik ve koordinat yöntemleri; :numref:`sec_mdl-gradient-based-optimization` ile :numref:`sec_mdl-adaptive-stochastic-methods` arasındaki konulara eşlik eden bir kaynaktır.

<!--en:59b32a2b-->
- [Accuracy and Stability of Numerical Algorithms – Higham (2nd ed., SIAM)](https://doi.org/10.1137/1.9780898718027): yuvarlama hatası çözümlemesi, toplama ve doğrusal sistemler ile en küçük karelerin koşulluluğu (:numref:`sec_mdl-numerical-stability-conditioning`).

<!--en:83560036-->
- [Mathematics for Machine Learning – Deisenroth, Faisal ve Ong](https://mml-book.github.io/): gradyan inişi, kısıtlı optimizasyon ve dışbükeylik üzerine ücretsiz, kendi içinde bütünlüklü bir bölüm.

<!--en:b3edb95b-->
**Dersler ve Video Dersler**

<!--en:f47090d9-->
- [Stanford EE364a: Convex Optimization I – Boyd](https://web.stanford.edu/class/ee364a/): Boyd ve Vandenberghe kitabı için slaytlar, ödevler ve yazılım; [2023 ders videoları](https://www.youtube.com/playlist?list=PLoROMvodv4rMJqxxviPa4AmDClvcbHi6h) ile birlikte (:numref:`sec_mdl-convexity`, :numref:`sec_mdl-lagrangian-duality`).

<!--en:f78d1b4d-->
- [CMU 10-725: Convex Optimization – Tibshirani](https://www.stat.cmu.edu/~ryantibs/convexopt/): alt gradyanlar, proksimal ve stokastik yöntemler, dualite ve ADMM üzerine makine öğrenmesi odaklı slaytlar ve ders notları; [Güz 2016 ders videoları](https://www.youtube.com/playlist?list=PLjbUi5mgii6AVdvImLB9-Hako68p9MpIC) ile birlikte (:numref:`sec_mdl-stochastic-gradient-methods`, :numref:`sec_mdl-constrained-optimization-duality`, :numref:`sec_mdl-lagrangian-duality`).

<!--en:ec1d8b8a-->
**Öğreticiler, Notlar ve Taramalar**

<!--en:acdfd421-->
- [Why Momentum Really Works – Goh (Distill)](https://distill.pub/2017/momentum/): dışbükey ikinci dereceden fonksiyonlar üzerinde momentumun etkileşimli şekilleri (:numref:`subsec_mdl-momentum-acceleration`).

<!--en:698eab79-->
- [Optimization Methods for Large-Scale Machine Learning – Bottou, Curtis ve Nocedal](https://arxiv.org/abs/1606.04838): büyük ölçekli öğrenme için stokastik gradyan yöntemlerinin kuramı (:numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:444c6f03-->
- [An overview of gradient descent optimization algorithms – Ruder](https://www.ruder.io/optimizing-gradient-descent/): momentum, Nesterov hızlandırması, AdaGrad, RMSProp ve Adam'ın yan yana karşılaştırması (:numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:8f9c5162-->
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic – Goldberg](https://doi.org/10.1145/103162.103163): IEEE biçimi, yuvarlama ve yıkıcı sadeleşme (:numref:`sec_mdl-numerical-stability-conditioning`).

<!--en:1370a5e9-->
- [Optimization (Chapter 5), Patterns, Predictions, and Actions – Hardt ve Recht](https://mlstory.org/optimization.html): gözetimli öğrenmede optimizasyonun özlü bir sunumu (:numref:`sec_mdl-gradient-based-optimization`, :numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:cce82a9e-->
[Tartışmalar](https://d2l.discourse.group/t/36861)
