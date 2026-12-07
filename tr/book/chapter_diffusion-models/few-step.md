<!--en:5b1cad36-->
# Az Adımlı Üretim

<!--en:1c229abd-->
Bir difüzyon modeli ağını tekrar tekrar çağırarak örnek çeker. :numref:`sec_diffusion-samplers` içindeki örnekleyiciler atasal zincirin bin çağrısını yaklaşık elliye indirdi ve :numref:`sec_diffusion-latent` içindeki gizil modeller her çağrıyı ucuzlattı; ancak elli yine de ellidir, oysa bir GAN üreticisinin (:numref:`chap_gans`) tek bir çağrıya ihtiyacı vardı. Neden tek bir uzun adım atmayalım? Bu başarısız olur ve nedeni iyi bir ağın eksikliği değildir: tam hız alanıyla bile olasılık akışı ODE'sinin tek bir Euler adımı her başlangıç noktasını verinin ortalamasına gönderir (:numref:`sec_diffusion-integration`). Üç öbekli bir karışım için bu nokta öbeklerin arasında, hiçbir verinin bulunmadığı yerde yatar.

<!--en:850f78ed-->
Bir hız örnekleyiciye hangi yöne hareket edeceğini söyler; tek bir adımın ise nereye varacağını bilmesi gerekir. Bu yüzden ağın diferansiyel denklemin sağ tarafı yerine çözümünü, yani bir andaki noktayı yörüngesinin daha erken bir anda bulunduğu yere götüren gönderimi öğrenmesini sağlarız. :citet:`Song.Dhariwal.Chen.ea.2023`, eğitilmiş bir difüzyon modelini, yani *öğretmeni*, yeni bir ağa, yani *öğrenciye* damıtarak veriye yapılan sıçramayı öğrendi ve öğrenciyi *tutarlılık modeli* olarak adlandırdı. :citet:`Geng.Deng.Bai.ea.2025` ise herhangi bir aralık üzerindeki sıçramaları doğrudan yalnızca veriden öğrendi ve yönteme *MeanFlow* adını verdi. Eğitim tek bir ağla yapılan bir regresyon olarak kalır ve aynı gürültü her zaman aynı örneği verir; böylece bir öğrenci öğretmeniyle görüntü görüntü karşılaştırılabilir. :numref:`sec_gan_beyond` bunun yerine tek adımlı üreticileri bir eleştirmene karşı eğitmişti; bu yola sonda geri döneceğiz. Önce bir ve birkaç Euler adımının neyi yanlış yaptığını görüyor, ardından her iki yöntem için ortak bir kayıp türetip ortak örnek ve Fashion-MNIST üzerinde öğrenciler eğitiyoruz.

<!--en:521b2d3b-->
## Uzun Euler Adımları

<!--en:a9700a6f-->
Tam bir alan üzerinde uzun bir Euler adımı tek bir hata yapar: yörünge bükülürken o teğeti izler. $t = 1$ noktasında bu hata olabileceği kadar büyüktür: her başlangıçtan hız veri ortalamasına işaret eder ve bir birim uzunluğundaki adım tam oraya iner (:numref:`sec_diffusion-integration`). Sonraki adımlar bir moda bağlanmaya başlamış noktalardan yola çıkar ve daha iyi nişan alır, ancak her biri yine de eğriyi kestirmeden keser.

<!--en:4d26998e-->
### Tam Alan Üzerinde Euler Adımları

<!--en:54548251-->
:numref:`sec_diffusion-integration` bir, on ve yüz adımı göstermişti; peki iki ve dört adım geriye ne bırakır? `mix.velocity` karışımın tam alanını hesaplar, `d2l.make_pred` bunu `d2l.ode_sample` fonksiyonunun integre ettiği öngörücüye dönüştürür ve aynı 20 000 Gauss başlangıcından 1, 2, 4 ve 10 adımla Euler yöntemini çalıştırırız. İki ve dört adım satırları bu bölümdeki öğrencilerin geçmesi gereken taban çizgisidir.

<!--en:1fe83372-->
Tek bir adım her örneği $(-0.5, -0.7)$ ortalamasına koyar; `summary` bunu sapan olarak sayar ve en yakın moda, yani en ağır olana atar: 1/0/0 ağırlıkları buradan gelir. İki adım modlara ulaşır ama örneklerin yaklaşık dörtte birini aralarında bırakır ve 0.5/0.3/0.2 yerine yaklaşık 0.64/0.22/0.14 ağırlıklarını verir. İlk yarım adım hâlâ en ağır moda en yakın olan ortalamaya nişan alır ve o mod kazançlı çıkar. Verinin kendisindeki yaklaşık %1 değerine karşılık dört adım örneklerin yaklaşık %6.5 kadarını, on adım ise yaklaşık %2 kadarını hâlâ sapan olarak bırakır. Tam bir alanda bu fazlalık doğrudan adımın hatasıdır.

<!--en:e53c3e6a-->
### Reflow

<!--en:f9300b8c-->
Yörüngeler neden hiç bükülür? Her eğitim örneği bir veri noktasını bağımsız çekilmiş bir gürültü vektörüne düz bir doğru parçasıyla birleştirir, ancak farklı örneklerin doğru parçaları kesişir. Kesiştikleri yerde alan bunların yönlerinin ortalamasını alır ve kesişemeyen yörüngeler birbirinin etrafından bükülür (:numref:`sec_mdl-rectified-flow`). Eğrilik kayıptan değil gürültü ile verinin eşleştirilmesinden kaynaklanır.

<!--en:2dce239f-->
*Reflow* :cite:`Liu.Gong.Liu.2022` bu eşleştirmeyi değiştirir. Her gürültü vektörünü eğitilmiş bir modelin ondan ulaştığı örnekle eşleştirir ve ağı bu çiftler üzerinde yeniden eğitir. Her yeni doğru parçası eski modelin bir yörüngesinin kirişidir ve bu yörüngeler hiçbir zaman kesişmediğinden kirişleri de nadiren kesişir. :numref:`subsec_mdl-reflow`, tam alanla yapılan Reflow işleminin veri dağılımını koruduğunu ve taşıma maliyetini hiçbir zaman artırmadığını ispatlar; iki ay verisi üzerinde Reflow uygulanmış modelin tek bir Euler adımı özgün modelin çok sayıda adımı kadar iyi puan alır.

<!--en:b6af0b58-->
Eğitilmiş bir alan bu güvenceyi zayıflatır. Yeni çiftler veride değil modelin örneklerinde sonlanır; bu yüzden Reflow uygulanmış model özgün modelin hatalarını miras alır: iki ay verisi üzerinde özgün modelin örneklerini kusurlarıyla birlikte yeniden üretir (:numref:`subsec_mdl-reflow`) ve bir görüntü modeli de örneklerinin her kusurunu aynı biçimde aktarır. Üstelik her tur tam bir eğitim çalıştırmasına mal olur ve :citet:`Liu.Gong.Liu.2022` çalışmasındaki en iyi tek adımlı sonuçlar yine Reflow uygulanmış modelin damıtılmasından elde edildi. Bu bölümün geri kalanı verinin nasıl eşleştirildiğini değil ağın ne ürettiğini değiştirir.

<!--en:a37a065d-->
## Akış Haritaları

<!--en:40ace210-->
Bir hız modeli bir yörüngenin hangi yöne baktığını söyler; bir akış haritası ise nereye vardığını söyler.

<!--en:269eef68-->
### Hızın İntegrali

<!--en:1c48246f-->
$d\mathbf{x}_\tau / d\tau =
\mathbf{u}_\tau(\mathbf{x}_\tau)$ olasılık akışı ODE'sini $t$ anındaki bir $\mathbf{x}$ noktasından daha erken bir $s \leq t$ anına doğru geriye çalıştıralım. Vardığı nokta $\Phi_{t \to s}(\mathbf{x})$ *akış haritasıdır*. $\mathbf{x}$ değişkeninde Lipschitz sürekli olan bir alan için tam akış haritası bire bir ve örtendir (:numref:`sec_mdl-vector-fields-trajectories`) ve istediğimiz örnekleyici $\Phi_{1 \to 0}$ gönderimidir.

<!--en:55ce71ad-->
Diferansiyel denklemin $\mathbf{x}_t$ noktasından geçen $\mathbf{x}_\tau$ yörüngesi boyunca integralini almak akış haritasını bir yerdeğiştirme olarak yazar:

<!--en:3c363139-->
Burada $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$, iki zaman arasında yörünge boyunca alınan *ortalama hızdır*. Euler yöntemi bunu adıma bağlı olarak büyüyen bir hatayla başlangıçtaki $\mathbf{u}_t(\mathbf{x}_t)$ hızıyla değiştirir (:numref:`sec_mdl-euler-runge-kutta`). Sıfır uzunluklu bir aralıkta bu ikisi uyuşur, yani $\bar{\mathbf{u}}(\mathbf{x}, t, t) =
\mathbf{u}_t(\mathbf{x})$ olur; dolayısıyla $\bar{\mathbf{u}}$ için kurulan bir ağ, bitiş zamanı olarak fazladan bir girdiye sahip bir hız modelidir.

<!--en:332f2d8a-->
En küçük örnek, ortalama hızın anlık hızın bilmediği neyi bildiğini gösterir. Verinin $m$ ortalamalı ve $\varsigma$ standart sapmalı tek boyutlu bir Gauss dağılımı olduğunu varsayalım. Bu durumda $x_t$, $(1 - t)\,
m$ ortalamalı ve $k_t = \sqrt{(1 - t)^2 \varsigma^2 + t^2}$ standart sapmalı bir Gauss dağılımıdır. Tek boyutta yörüngeler birbirini geçemez; bu nedenle akış her noktanın kantilini korur ve bir Gauss için kantil standartlaştırılmış $(x - (1 - t) m) / k_t$ konumuyla sabitlenir. Dolayısıyla akış haritası afindir:

<!--en:230810bd-->
$m = 2$ ve $\varsigma = 0.5$ seçildiğinde $\Phi_{1 \to 0}(x) = 2 +
0.5\, x$ tam sıçraması, $\bar{u}(x, 0, 1) = 0.5\, x - 2$ ortalama hızıyla standart Gauss gürültüsünü $\mathcal{N}(2, 0.5^2)$ verisine gönderir. Başlangıçtaki hız $u_1(x) = x - 2$ olup bunun Euler adımı her $x$ için 2 döndürür. Ortalama hız ise gürültünün yalnızca yarısını giderir; çünkü gürültü yayılımının yarısı verinin yayılımı olarak sağ kalmalıdır.

<!--en:2feb08c7-->
Kimse değerlerini söyleyemezken bir ağ $\Phi$ gönderimini nasıl öğrenebilir? Yalnızca gerçek akış haritasının sağladığı bir özdeşliği kayba dönüştürerek. İki zamanı bir yörünge boyunca hareket ettirmenin her yolu için bir özdeşlik vardır (:numref:`fig_diffusion-flow-map`). $\mathbf{x}_\tau$, $t$ anında $\mathbf{x}$ noktasından geçen yörünge ve $s \leq r \leq t$ olsun.

<!--en:30435d4c-->
*Bileşimsel* özdeşlik iki sıçramanın bir sıçrama ettiğini söyler: $\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x})) = \Phi_{t \to s}(\mathbf{x})$. Bunun üzerine kurulan bir kayıp türeve ihtiyaç duymaz, yalnızca bir ara zamandaki modeli kullanır ve hedefi kendisini oluşturan daha kısa sıçramalar kadar doğrudur. Aşamalı damıtma :cite:`Salimans.Ho.2022` ve kestirme modelleri :cite:`Frans.Hafner.Levine.ea.2025` bunu kullanır.

<!--en:c9cf5b9f-->
*Lagrange* özdeşliği başlangıcı sabitler ve bitişi hareket ettirir. Gönderilen nokta o zaman bir parçacık gibi alanla birlikte hareket eder: $\partial_s \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$. Bunun üzerine kurulan bir kayıp sıçramanın indiği noktadaki hıza ihtiyaç duyar. Bir eğitim örneği koşullu hızını yalnızca kendi $\mathbf{x}_t$ noktasında verir; bu yüzden oradaki hızı bir öğretmenin ya da akış haritasının kendisinin sağlaması gerekir (Alıştırma :exref:`ex_few-step-lagrangian`).

<!--en:843e9b63-->
*Euler* özdeşliği ise bitişi sabitler ve başlangıcı yörünge boyunca kaydırır: tek bir yörüngenin her noktası aynı yere eşlenir,

<!--en:f41aab77-->
Bunun üzerine kurulan bir kayıp bir Jacobi matrisi-vektör çarpımına ve eğitim örneğinin hız sahibi olduğu başlangıç noktasındaki hıza ihtiyaç duyar; hedefi ise ara zaman ve adım büyüklüğü olmadan yalnızca tek bir zaman çiftini içerir.

<!--en:e4d43372-->
Gauss örneğinde üçü de elle denetlenebilir: $k_s / k_t$ oranları bileşke oluşturur; $s$ değişirken izlenen $\Phi_{t \to s}(x)$ noktası standartlaştırılmış konumunu korur ve böylece akışın bir noktası gibi hareket eder; standartlaştırılmış konum da bir yörünge boyunca sabittir.

<!--en:e2ccd38d-->
![Akış haritası. Sol: iki Gauss bileşenli tek boyutlu bir karışım için olasılık akışı ODE'sinin üstteki $t = 1$ gürültüsünden alttaki $t = 0$ verisine uzanan yörüngeleri; $(\mathbf{x}_t, t)$ noktasından $(\mathbf{x}_s, s)$ noktasına çizilen kiriş akış haritasının bir sıçramasıdır. Sağ, tek bir yörünge üzerinde: $r$ üzerinden iki sıçrama bir sıçrama eder, bileşimsel özellik; başlangıç $t$ anında sabit ve bitiş hareketli, Lagrange özelliği; bitiş $s$ anında sabit ve başlangıç hareketli, Euler özelliği.](../img/mdl-diffusion-flow-map.svg)

<!--en:2324de23-->
Gönderimin birim gönderim ve $s$ yönündeki eğiminin hız olduğu $s = t$ koşuluyla birlikte bu özdeşliklerin her biri akış haritasını belirler. Yalnızca bir kaybın neyi hesaplaması gerektiğinde ayrılırlar. En yalın olanı bileşkedir; Euler özdeşliği ise ne bir ara zamana ne de sıçramanın indiği yerdeki hıza ihtiyaç duyan tek özdeşliktir; bunun yerine bir Jacobi matrisi-vektör çarpımına ihtiyaç duyar. Hem tutarlılık modelleri hem de MeanFlow Euler özdeşliğini kullanır; :citet:`Boffi.Albergo.VandenEijnden.2025` az adımlı yöntemleri dayattıkları özdeşliğe göre sınıflandırır.

<!--en:b6303e1c-->
### Tutarlılık Modelleri

<!--en:0dd99107-->
İlk akış haritası yöntemi yalnızca veriye yapılan sıçramayı tuttu. Bir *tutarlılık modeli* :cite:`Song.Dhariwal.Chen.ea.2023`, her anda $\Phi_{t \to 0}(\mathbf{x})$ değerini üretmek üzere eğitilen bir $f(\mathbf{x}, t)$ ağıdır. Eğitim koşulu, girdi bir yörünge boyunca hareket ederken çıktının değişmemesidir; yani $f(\mathbf{x}, 0) = \mathbf{x}$ sınır koşuluyla $\frac{d}{dt} f(\mathbf{x}_t, t) = \mathbf{0}$ eşitliğidir; bu da $s = 0$ noktasındaki :eqref:`eq_diffusion-eulerian` Euler özdeşliğidir.

<!--en:3eae2600-->
*Tutarlılık damıtmasında* Song vd. öğretmenin bir ızgaranın komşu zamanları arasında tek bir ODE adımı atmasını sağlar ve öğrencinin iki noktadaki çıktılarının uyuşmasını şart koşar. Daha erken noktadaki çıktı hedef görevi görür; sabit tutulur ve öğrenci ağırlıklarının bir hareketli ortalamasıyla hesaplanır. Izgara inceltildikçe adıma bölünen fark yukarıdaki türeve dönüşür ve :citet:`Lu.Song.2025` bunu doğrudan kullanır. *Tutarlılık eğitimi* ise öğretmene ihtiyaç duymaz: öğretmenin hızını her eğitim örneğinin düz doğru parçasının $\boldsymbol\epsilon - \mathbf{x}_0$ hızıyla, yani akış eşleştirmenin koşullu hızıyla değiştirir.

<!--en:72593339-->
Bir tutarlılık modelinin tek bir değerlendirmesi bir örnek verir. İkinci bir değerlendirme $t = 1$ noktasından $t = 0.5$ noktasına sıçrayamaz, çünkü model yalnızca yörüngelerin nerede bittiğini bilir. Bunun yerine *yeniden gürültü ekler*: örnek taze gürültüyle $\mathbf{x}_{0.5} = 0.5\, \mathbf{x}_0 + 0.5\,
\boldsymbol\epsilon'$ biçiminde $t = 0.5$ anına geri taşınır ve yörüngelerin daha az büküldüğü bu noktadan yeniden veriye eşlenir. Her iki zamanı da alan bir akış haritası yeniden gürültü eklemeye ihtiyaç duymaz: iki değerlendirme tek bir yörünge boyunca iki sıçramadır ve örnek yalnızca başlangıç gürültüsüne bağlı kalır.

<!--en:5ed1008e-->
### Ortalama Hız ve MeanFlow Özdeşliği

<!--en:234bb6b8-->
Akış haritasını :eqref:`eq_diffusion-flow-map` ortalama hızı üzerinden yazmak Euler özdeşliğini bir regresyon hedefine dönüştürür. Hızın integralini elde etmek üzere ortalama hızı aralığının uzunluğuyla çarpıp, $s$ sabit tutulurken yörünge boyunca $t$ değişkenine göre türev alalım:

<!--en:e534d2e7-->
Sol tarafta çarpım kuralı :citet:`Geng.Deng.Bai.ea.2025` çalışmasının *MeanFlow özdeşliğini* verir:

<!--en:6b4c4de3-->
Ortalama hız, başlangıç noktası yörünge boyunca kayarken ortalamanın ne kadar hızlı değiştiğine göre düzeltilmiş başlangıç hızıdır. :eqref:`eq_diffusion-flow-map` ifadesini :eqref:`eq_diffusion-eulerian` içine koymak iki özdeşliğin aynı olduğunu gösterir. Tam türev, $(\mathbf{x}, t)
\mapsto \bar{\mathbf{u}}(\mathbf{x}, s, t)$ ağının $(\mathbf{u}_t, 1)$ teğetiyle yapılan Jacobi matrisi-vektör çarpımı olan $\partial_t \bar{\mathbf{u}} + (\nabla_{\mathbf{x}} \bar{\mathbf{u}})\,
\mathbf{u}_t$ ifadesidir; ileri kip türev bunu çıktıyla birlikte yaklaşık bir geri geçiş maliyetine hesaplar. Böylece bir eğitim adımı, bir hız modeli adımından yaklaşık bir geri geçiş kadar, ayrıca öğretmen varsa bir öğretmen değerlendirmesi kadar daha maliyetlidir.

<!--en:1d0eabaf-->
Özdeşlik, ağı bizzat kendisinden hesaplanıp sabit tutulan sağ taraf üzerine regresyona sokarak bir kayba dönüşür. Marjinal $\mathbf{u}_t$ hızı elimizde yoktur, ancak onun yerine geçebilecek iki seçenek vardır. Bir öğretmen, $\mathbf{u}_t(\mathbf{x}_t)$ için kendi $\hat{\mathbf{u}}$ tahminini sağlar. Öğretmen olmadığında ise akış eşleştirmeyi çalıştıran aynı nedenle eğitim örneğinin $\boldsymbol\epsilon - \mathbf{x}_0$ koşullu hızı iş görür. Hedef hem doğrudan hem de Jacobi matrisi-vektör çarpımının teğeti aracılığıyla hızda afindir. $\mathbf{x}_t$ noktasını üretmiş olabilecek örnekler üzerinden ortalaması alındığında bu nedenle koşullu hız yerine $\mathbf{u}_t(\mathbf{x}_t)$ konulmuş hedefe eşittir ve karesel hatayı bu ortalama minimize eder. Kullandığımız hıza *referans hız* diyerek $\mathbf{u}_{\textrm{ref}}$ yazdığımızda bir eğitim noktasındaki kayıp şöyle olur:

<!--en:7879cfa7-->
Burada *gradyan durdurma* işleci olan $\mathrm{sg}$, kaybın türevi alınırken sabit kabul edilen büyüklüğü işaretler. Az önce kurulan ve yalnızca ağ kayba tek başına öngörü üzerinden girdiğinde geçerli olan ortalama alma argümanı bunu zorunlu kılar. Hedef üzerinden türev alınırsa ağ, özdeşliği sağlamak yerine hedefin örnekler arasında ne kadar değiştiğini belirleyen hedef içi Jacobi matrisini yeniden biçimlendirerek kaybı düşürebilir (Alıştırma :exref:`ex_few-step-stop-gradient`). Türetmenin tüm adımları arasında yeniden gerçekleştirimlerin en kolay hata yaptığı yer burasıdır; çünkü onun bulunduğu ve bulunmadığı kod yalnızca tek bir gradyan durdurma çağrısıyla ayrılır.

<!--en:80bf9430-->
Bu çağrı `.detach()` metodudur.

<!--en:d31efb89-->
Bu çağrı `jax.lax.stop_gradient` fonksiyonudur.

<!--en:15b4f873-->
Kayıp iki seçim bırakır: $\mathbf{u}_{\textrm{ref}}$ hızının nereden geldiği ve $s$ bitiş zamanının serbest mi yoksa sıfırda sabit mi olduğu. Başlıca yöntemler bu dört bileşime ayrılır; bununla birlikte bazıları özdeşliği bu kayıptan başka yollarla dayatır ve her biri :numref:`sec_diffusion-further-reading` içinde anlatılan kendi ayrıntılarını ekler.

<!--en:ea0749c3-->
| $\mathbf{u}_{\textrm{ref}}$ hızı | tek zaman, $s = 0$ | iki zaman, $s \leq t$ |

<!--en:f75485aa-->
| öğretmenin $\hat{\mathbf{u}}$ tahmini | tutarlılık damıtması | akış haritası damıtması :cite:`Kim.Lai.Liao.ea.2024` |

<!--en:5773ffa6-->
| örneğin $\boldsymbol\epsilon - \mathbf{x}_0$ hızı | tutarlılık eğitimi | MeanFlow |

<!--en:438ccfea-->
$s = 0$ noktasında :eqref:`eq_diffusion-flow-map` ifadesi $f(\mathbf{x}, t) =
\mathbf{x} - t\, \bar{\mathbf{u}}(\mathbf{x}, 0, t)$ biçiminde okunur; dolayısıyla sol üst hücre :citet:`Lu.Song.2025` sürekli zaman biçimindeki tutarlılık damıtmasıdır. `flow_map_error`, dört yöntemin tamamı için doğrusal yol üzerinde örnek bazında :eqref:`eq_diffusion-flow-map-loss` kaybını gerçekleştirir: `u` ağı $\bar{\mathbf{u}}$ değerini hesaplar, `teacher=None` koşullu hızı seçer ve çağıran taraf zamanları seçip ortalamayı alır.

<!--en:e9216092-->
$t$ değişkenine göre türev ağın zaman özniteliklerinden geçer; akış haritalarının bölümün geri kalanından daha yavaş zaman öznitelikleri kullanmasının nedeni budur. Bir $\sin(\omega t)$ özniteliğinin türevi $\omega \cos(\omega t)$ olduğundan her öznitelik hedefe kendi frekansıyla çarpılarak girer. Diğer ağlar $t$ değişkenini 64'e varan frekanslarda görür (:numref:`sec_diffusion-denoising`); akış haritaları ise aşağıdaki kodun `slow` olarak tanımladığı $10^{-4}$ ile bir arasındaki frekansları `time_freqs=slow` ile iletir. Büyük frekanslar türeve büyük çarpanlar sokar ($1000\, t$ gömen bir kod türevi bine kadar çarpar); bu da :citet:`Lu.Song.2025` çalışmasının tutarlılık modelleri için bildirdiği bir kararsızlık kaynağıdır.

<!--en:e394de6f-->
Bir akış haritası tek bir sıçramada $\mathbf{x}_t$ noktasını $\mathbf{x}_s = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s,
t)$ ile $\mathbf{x}_s$ noktasına götürür; böylece az adımlı bir örnekleyici $[0, 1]$ aralığını eşit alt aralıklara böler ve her birinin üzerinden sıçrar.

<!--en:4436e780-->
$\bar{\mathbf{u}}$ yerine $\mathbf{u}_t$ hızı konulduğunda aynı fonksiyon Euler yöntemidir; dolayısıyla tek bir örnekleyici hem öğretmene hem de öğrenciye hizmet eder. Sıçramalar yalnızca tek yönlüdür: bu bölümdeki her kayıp $s \leq t$ çeker; bu nedenle :numref:`sec_diffusion-samplers` içinde diferansiyel denklemin tersine çevrildiği gibi bir örneği tersine çevirmek gönderimin ters yönde de eğitilmesini gerektirirdi.

<!--en:3bac0a19-->
Bir sonraki alt bölümün sonundaki görüntü deneyi için öğrenci, öğretmenin U-Net ağının bir kopyası olarak başlar. $t - s$ farkı kendi zaman gömmesi ve sıfırda ilklenmiş doğrusal bir gönderim üzerinden girip U-Net gömmesine eklenir; böylece başlangıçta $\bar{\mathbf{u}}(\mathbf{x}, s, t)
= \hat{\mathbf{u}}(\mathbf{x}, t)$, yani öğretmenin hızı olur.

<!--en:21765bae-->
## Akış Haritalarının Eğitimi

<!--en:6dd0082b-->
### Üç Modlu Karışım

<!--en:a5a2604c-->
Bu kayıp işe yarar mı ve referans hızın nereden geldiği önemli midir? Karışım her iki soruyu da yanıtlayabilir, çünkü tam alanı kusursuz bir örnekleyicinin ne yazdıracağını bize söyler. Öğretmen, :numref:`sec_diffusion-gaussian-paths` içindeki gibi eğitilen bir hız modelidir: noktayı ve $t$ değişkeninin sinüs özniteliklerini 256 genişlikli katmanlardan geçiren ve burada 20 000 adım boyunca eğitilen bir `TimeMLP` ağı.

<!--en:f26a1270-->
Üç öğrenci :numref:`tab_diffusion-flow-map-methods` içindeki üç hücreyi doldurur. Üçü de $t$ başlangıcını ve $t - s$ aralığını gören `TimeMLP` ağlarıdır; bir yöntemin kendi özelliğini tek bir çalıştırmanın rastlantısından ayırabilmemiz için öğretmen gibi her biri altışar kez (2'den 7'ye kadar tohumlarla) eğitilir. Tutarlılık öğrencisi $t$ zamanını birörnek çeker, $s = 0$ sabitler ve öğretmenin hızını kullanır. Akış haritası damıtması öğrencisi iki birörnek zaman çeker, küçüğünü $s$ olarak alır ve o da öğretmenin hızını kullanır; MeanFlow öğrencisi ise zamanlarını aynı yolla çeker ve öğretmen kullanmaz. Dördüncü hücre olan tutarlılık eğitiminin kendine ait bir öğrenciye ihtiyacı yoktur: tek zaman ve örneğin kendi hızı biçimindeki iki seçimi diğer öğrencilerde ayrı ayrı sınanır.

<!--en:b55f9ce4-->
Hangi kayıpları beklemeliyiz? Damıtılmış bir öğrencinin hedefi noktanın ve zamanların bir fonksiyonudur; dolayısıyla kaybı sıfıra yaklaşabilir. MeanFlow hedefi ise her örneğin kendi hızını biri $\mathbf{u}_{\textrm{ref}}$ olarak, diğeri teğetin yönü olarak iki kez içerir ve kaybı aynı nokta ile zamanlarda örnekler arasında hedefin gösterdiği değişimin altına inemez.

<!--en:02d839cd-->
Damıtılmış öğrenciler sıfıra yakın sonlanır: iki zamanlı öğrenci için yaklaşık 0.03 ve tutarlılık öğrencisi için 0.06 ila 0.08. MeanFlow ise altı çalıştırması boyunca tutarlılık öğrencisinin kaybının yaklaşık bin katı olan 76 ila 85 aralığında sonlanır. Bunun büyük kısmı hiçbir ağın kaldıramayacağı örnekler arası uyuşmazlık, yani taban olabilir; hücre tabanı ölçmediği için bu sayı öğrenci hakkında pek bir şey söylemez. MeanFlow çalıştırmaları kayıplarıyla değil örnekleriyle değerlendirilir.

<!--en:7e0e784e-->
Şimdi tüm modeller Euler deneyindeki 20 000 noktadan başlar: elli Euler adımıyla öğretmen, bir sıçramayla ya da $t = 0.5$ noktasında yeniden gürültü eklemeli iki sıçramayla tutarlılık öğrencisi ve bir, iki ya da dört sıçramayla iki zamanlı öğrenciler. Karışımdan yapılan taze bir çekiliş kusursuz bir örnekleyicinin ne yazdıracağını gösterir. Tablonun bir satırı her çalıştırma için üç ağırlıktaki en büyük hatayı verir; bir öğrenci için tohum sırasına göre altı değer, veri ve öğretmen için ise birer değer yer alır. Ardından çalıştırmalar üzerindeki aralık olarak her mod merkezinden üç standart sapmadan daha uzakta kalan örnekler olan sapanları ve sapmayan örneklerin kendi mod merkezlerine olan ortalama karesel uzaklığı olan yayılımı verir (:numref:`sec_diffusion-denoising`).

<!--en:14aa570c-->
Tek bir değerlendirmeden sonra her öğrencinin her çalıştırması örneklerini 0.5/0.3/0.2 değerlerinin 0.007 yakınındaki ağırlıklarla üç modun üzerine yerleştirir. 20 000 noktalık taze bir çekiliş 0.004 ila 0.005 sapar; dolayısıyla tek bir sıçrama ağırlıkları yaklaşık örnekleme gürültüsü dahilinde doğru bulur ve damıtılmış iki zamanlı öğrenci bunları iki ve dört sıçramada da aynı yakınlıkta tutar. Taze çekiliş, her Gauss bileşeninin üç standart sapma ötesindeki kuyruğuna karşılık gelecek biçimde zamanın yaklaşık %1 kadarında sapar; elli adımlı öğretmen ise yaklaşık %1.5 sapar. Damıtılmış her iki öğrenci tek bir değerlendirmeden sonra yaklaşık %2 sapar ve verinin 0.47 olan yayılımına karşı 0.45 ila 0.46 ile yayılımı korur. İkinci bir değerlendirme ister yeniden gürültü eklesin (%1.2 ila %1.5) ister yeniden sıçrasın (%1.0 ila %1.1), sapanlarını öğretmenin düzeyine veya altına indirir. Karışım üzerinde yeniden gürültü eklemenin bu sayıların görebildiği hiçbir maliyeti yoktur; ikinci sıçramanın koruduğu şey her örneğin kendi gürültüsüyle olan eşleşmesidir. MeanFlow tek bir sıçramadan sonra yaklaşık %4 sapar ve paneli ikinci bir kusur gösterir: tek bir sıçramadan sonra 0.31 ila 0.34, iki ve dört sıçramadan sonra ise 0.35 ila 0.40 yayılımla modlar fazla sıkıdır. Dört sıçramasının verinin kendisinden daha sık sapmamasının nedeni de budur.

<!--en:74d1d19f-->
Altı çalıştırma tek bir çalıştırmanın nerede yanıltacağını da gösterir. Damıtılmış öğrencinin ağırlıkları her çalıştırmada iki ve dört sıçramada 0.006 içinde kalır. MeanFlow ağırlıkları ise kalmaz: dört sıçramadan sonra altı çalıştırmadan biri veya ikisi taze bir çekilişin hatasının iki ila altı katı olan 0.013 ila 0.023 sapmayla biterken diğerleri 0.010 içinde kalır. Böylece birkaç sıçramadan sonra MeanFlow ağırlıkları eğitim çalıştırmasına bağlıdır ve tek bir çalıştırma onlar için yol gösterici değildir; damıtılmış öğrencinin ağırlıkları ise çalıştırmaya bağlı değildir.

<!--en:46f9bd89-->
Bu sekmede kayan çalıştırma, tablonun beşinci sütunu olan 6 numaralı tohuma sahip çalıştırmadır: dört sıçramadan sonra 0.023 sapar.

<!--en:3d45b42b-->
Bu sekmede kayan çalıştırmalar, tablonun ikinci ve beşinci sütunları olan 3 ve 6 numaralı tohumlara sahip çalıştırmalardır: dört sıçramadan sonra sırasıyla 0.020 ve 0.013 saparlar. 3 numaralı tohumlu çalıştırma daha iki sıçramadan sonra bile 0.012 sapmıştır.

<!--en:5873a2dc-->
Bu karşılaştırma kusurun yerini tam olarak belirler. İki zamanlı öğrenciler ağı, zaman çiftlerini ve güncellemeleri paylaşır; yalnızca hedefin içindeki hız bakımından ayrılırlar. Yayılımları hiçbir zaman örtüşmez: damıtılmış her çalıştırma tek bir sıçramadan sonra her MeanFlow çalıştırmasının 0.1'den fazla üzerinde, iki ve dört sıçramadan sonra ise en az 0.06 üzerinde yer alırken tek bir öğrencinin altı çalıştırması en fazla 0.013 (damıtılmış) ve yaklaşık 0.04 (MeanFlow) aralığa yayılır. O halde bu deneyde büzülme örneklerin kendi hızları üzerinde eğitim yapmaktan kaynaklanır. Gürültülü bir hedefin neden gürültülü bir gönderim yerine aşırı sıkı bir gönderimle sonuçlandığını çalıştırmalar söylemez. :eqref:`eq_diffusion-meanflow` düzeltme teriminin yalnızca bir kısmını öğrenmiş bir öğrenci kısmen bir Euler adımıdır ve Euler adımları modları tam olarak bu biçimde büzer (:numref:`sec_diffusion-samplers`); ancak bu bir sonuç değil makul bir yorumdur. Karışım üzerinde bir öğretmene sahip olmaya değer: yalnızca veriden eğitim yapmak öğretmenin çalıştırmasından tasarruf ettirir ama öğrenciye ortalamasını alacağı çok daha gürültülü bir hedef bırakır.

<!--en:e44c6205-->
### Fashion-MNIST

<!--en:5a8b5886-->
Görüntü öğretmeni yaklaşık 1.2 milyon parametreli koşulsuz bir `UNet(ch=64)` hız ağıdır; öğrenci onun bir kopyası olarak başladığı için yavaş zaman öznitelikleriyle 10 000 güncelleme boyunca eğitilir. `train_regression`, eğitilmiş ağla birlikte ağırlıkların bir hareketli ortalamasını döndürür ve öğretmen o ortalaması alınmış ağdır.

<!--en:fd0aba3f-->
1000 örneği, 1000 test görüntüsüne karşı :numref:`sec_diffusion-images` içindeki Fréchet uzaklığı (FD) ile puanlıyoruz: bu, bir Fashion-MNIST sınıflandırıcısının iki kümeden çıkardığı özniteliklere uydurulan Gauss dağılımları arasındaki uzaklıktır. Değer, 1000 test görüntüsünden oluşan ayrık iki kümenin tabanına karşı okunur.

<!--en:caed21cb-->
Öğrenci, öğretmenin bir kopyası üzerinde öğretmenin hızıyla ve her iki zaman serbest olarak eğitilen, yukarıda tanımlanmış `UNetFlowMap` ağıdır. Çiftlerin yarısında $s = t$ seçilir ve burada hedef doğrudan öğretmenin kendi hızıdır: öğrenci öğretmen olarak başlar ve bu çiftler sıçramayı öğrenirken hızı unutmasını önlemek içindir. Diğer yarı karışımda olduğu gibi $s < t$ çeker. Eğitilmiş ağırlıklardan başlayan öğrenci, öğretmenin 10 000 güncellemesinin yarısı olan 128 görüntülük 5000 güncelleme boyunca $2 \cdot 10^{-4}$ öğrenme oranıyla öğrenir. Sonucun ne kadarının çalıştırmaya ait olduğunu görmek için aynı öğretmenden 2 ve 3 numaralı tohumlarla iki öğrenci eğitiyoruz.

<!--en:07c8f955-->
Aynı 1000 gürültü görüntüsünden öğretmen 1 ila 50 Euler adımı, her öğrenci ise 1, 2 veya 4 sıçrama atar ve FD değerini ağ değerlendirmesi sayısına karşı çizeriz. Öğretmenin tek adımı karışımın başarısızlığının piksel karşılığı olan ortalama görüntüye inmelidir; dolayısıyla oradaki FD değeri diğer tüm noktaları gölgede bırakmalıdır.

<!--en:f9f09d61-->
Yaklaşık 0.8 olan tabana karşılık öğretmenin FD puanı tek Euler adımındaki yaklaşık 145 ila 170 ve iki adımdaki yaklaşık 80 düzeyinden on adımda yaklaşık 7 ve elli adımda yaklaşık 2.6 düzeyine düşer. Öğrenciler küçük bütçelerde bu eğrinin çok altında yer alır: tek sıçrama öğretmenin elli adımlı FD değerinin dört ila beş katı olan 11 ila 12 puan alır, iki sıçrama yaklaşık iki katını ve dört sıçrama öğretmenin yirmi adımda ulaştığı değere yakın olan 1.4 ila 1.5 katını alır. Grafik yatay okunduğunda öğrencinin iki sıçraması öğretmenin on ile yirmi Euler adımı arasına, tek sıçraması ise dört ile on adımı arasına düşer. İki öğrenci her bütçede kendi FD değerlerinin onda biri içinde uyuşur; bu nedenle bu okumalar her ikisi için de geçerlidir.

<!--en:265c9156-->
Damıtılmış bir öğrenci en iyi olasılıkla öğretmeninin diferansiyel denklemini yeniden üretebilir; bu yüzden hedefi taban değil, elli Euler adımının üstten yaklaştığı öğretmenin tam diferansiyel denkleminin FD değeridir. Kalan farkın ne kadarının eğitim miktarıyla ilgili olduğunu çalıştırmalarımız söylemez. Her öğrenci 640 000 görüntü gördü; yayımlanmış öğrenciler çok daha fazlası üzerinde eğitilir ve tek bir adımda öğretmenlerine çok daha fazla yaklaşır :cite:`Song.Dhariwal.Chen.ea.2023,Lu.Song.2025`.

<!--en:448f60f6-->
Aşağıdaki satırlar aynı sekiz gürültü görüntüsünden çekilmiştir: elli ve iki Euler adımıyla öğretmen ile bir ve iki sıçramayla 2 numaralı tohumlu öğrenci.

<!--en:cef5a803-->
Satırlar sütun sütun eşleşir. Öğretmenin iki Euler adımı karışım başarısızlığının piksellerdeki hali olan gri giysi ortalamaları çizer ve bazı sütunlarda elli adımın çizdiği giysi türünü bile tutturamaz. Öğrenci ise aynı gürültüden tek bir değerlendirme sonrasında hemen her sütunda öğretmenin giysisini çizer. Tek bir sıçramanın kaybettiği şey ayrıntıdır: baskılar ve çizgiler lekelenir, dış hat yer yer pürüzlenir ve birkaç benek belirir. İkinci bir sıçrama çoğu sütunu öğretmenin elli adımına yaklaştırır.

<!--en:b01123f9-->
## Dağılım Eşleştirme

<!--en:b53f5081-->
Bir akış haritası kendisinden öğrendiği yörüngelerle sınırlıdır: damıtılmış bir öğrenci öğretmeninin diferansiyel denklemiyle, yalnızca veriden eğitilen bir öğrenci ise karışım üzerinde yayılımda eksik kalan tam alanı ne kadar iyi öğrendiğiyle sınırlanır.

<!--en:744ba2b7-->
Diğer yol, tek adımlı bir $g_{\boldsymbol\theta}(\mathbf{z})$ üreticisini bir yörünge yerine bir dağılımı eşleştirmek üzere eğitir. Bir öğretmenin örneklerine karesel hatayla uydurulan böyle bir üretici ortalamalar çizer: öğretmenin uzun hesaplamasını tek geçişte yeniden üretemeyen bir ağ birkaç gürültü vektörünü birbirine benzer görür ve karesel hata bunların görüntülerinin ortalamasını ödüllendirir (:numref:`sec_gan_beyond`). Söz konusu bölüm iki çözüm de sunmuştu: gerçek görüntülere karşı çalışan bir eleştirmen :cite:`Sauer.Lorenz.Blattmann.ea.2023` ve hiçbir eleştirmene ihtiyaç duymayan dağılım eşleştirmeli damıtma :cite:`Yin.Gharbi.Zhang.ea.2024`. İkincisi üreticinin örneklerine $\mathbf{x}_t = (1 - t)\,
g_{\boldsymbol\theta}(\mathbf{z}) + t\, \boldsymbol\epsilon$ ile gürültü ekler ve bunların $q_{\boldsymbol\theta, t}$ dağılımının gürültülü veri $p_t$ dağılımından olan Kullback-Leibler ıraksamasını düşürür. Bunun gradyanı şöyledir:

<!--en:75b29f79-->
Gradyan öğrencinin skoru eksi öğretmenin skorudur; dolayısıyla bir iniş adımı her gürültülü örneği, verinin öğrencinin koyduğundan daha fazla kütleye sahip olduğu yere doğru taşır. Doğrusal yol üzerinde skor hızın afin bir fonksiyonu olduğundan (:numref:`sec_diffusion-gaussian-paths`) öğretmen $\nabla \log p_t$ skorunu sağlar; öğrencinin kendi örnekleri üzerinde eşzamanlı eğitilen ikinci bir difüzyon modeli ise $\nabla \log q_{\boldsymbol\theta, t}$ skorunu sağlar (:numref:`fig_diffusion-dmd`). Böyle bir öğrenci öğretmeninin yörüngeleriyle değil dağılımıyla sınırlıdır; bir öğrencinin öğretmenini aşmasına yalnızca içinde gerçek görüntüler bulunan bir kayıp, yani çekişmeli damıtmadaki gibi veya dağılım eşleştirmeye eklenen bir eleştirmen :cite:`Yin.Gharbi.Park.ea.2024` izin verir (:numref:`sec_gan-further-reading`). İki türev de diferansiyel denklemin yörüngeleri boyunca eğitilmez; bu nedenle belirli bir gürültü vektörü için üreticinin örneği öğretmenin örneği olmak zorunda değildir ve diferansiyel denklem üzerinden tersine çevirme ile düzenleme artık uygulanamaz.

<!--en:7248aa96-->
![Dağılım eşleştirmeli damıtma. Öğrenci $\mathbf{z}$ gürültüsünü tek adımda bir örneğe eşler ve örneğe bir $t$ zamanına kadar gürültü eklenir. Dondurulmuş öğretmen $\mathbf{x}_t$ noktasında gürültülü verinin $\nabla \log p_t$ skorunu sağlar. Öğrencinin örnekleri üzerinde eşzamanlı eğitilen ikinci bir difüzyon modeli ise, turuncu renkte gösterildiği gibi, gürültülü örneklerin $\nabla \log q_{\boldsymbol\theta, t}$ skorunu sağlar. İki skorun farkı kırmızı okla gösterilen ve öğrenciye ulaşan gradyandır.](../img/mdl-diffusion-dmd.svg)

<!--en:8995d7f6-->
Neyin seçileceği bütçeden çıkar. Elli değerlendirmede iyi bir çözücüye sahip bir öğretmenin ikinci bir eğitim çalıştırmasına ihtiyacı yoktur. Gecikme önemli olduğunda öğretmenden iki zamanlı bir akış haritası damıtın: Fashion-MNIST üzerinde bunun iki sıçraması öğretmenin on ile yirmi Euler adımı arasına düştü. Öğretmen olmadığında MeanFlow yalnızca veriden bir akış haritası eğitir, ancak karışım üzerinde kullandığımız yalın karesel hatayla fazla sıkı modlar çizdi; yayımlanmış tarif kaybı yeniden ağırlıklandırır (Alıştırma :exref:`ex_few-step-stop-gradient`). Eleştirmenli veya eleştirmensiz dağılım eşleştirme de tek adıma ulaşır, ancak tersine çevirme ve düzenlemenin ihtiyaç duyduğu gürültüden örneğe giden gönderimden vazgeçer.

<!--en:467d7b29-->
Her iki yol da aynı nesneden başlar: üzerinde bir hızın veya skorun tanımlandığı sürekli bir yol. $\mathbf{x}$ bir belirteç dizisi olduğunda ise ikisi de mevcut değildir; bu durum :numref:`sec_diffusion-discrete` konusudur.

<!--en:30ac03ff-->
## Özet

<!--en:da278d8b-->
Olasılık akışı ODE'sinin $t = 1$ anından $t = 0$ anına atılan tek bir Euler adımı, eğrisel bir yörüngenin başlangıç teğetini izlediği için her başlangıç noktasını $\mathbb{E}[\mathbf{x}_0]$ veri ortalaması üzerine çökertir. Buna karşılık bir $\Phi_{t \to s}(\mathbf{x}_t) = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ akış haritası, $\bar{\mathbf{u}}$ ortalama hızı aracılığıyla ODE yörüngesi boyunca integre edilmiş yerdeğiştirmeyi öngörür ve $t$ değişkenine göre türev almak, tek bir ileri kip Jacobi matrisi-vektör çarpımı ve gradyan durdurmalı bir hedefle eğitilebilen $\bar{\mathbf{u}} = \mathbf{u}_t - (t - s)\, \frac{d}{dt}\bar{\mathbf{u}}$ Euler veya MeanFlow özdeşliğini verir. $\mathbf{u}_{\textrm{ref}}$ referans hızı seçimini (önceden eğitilmiş bir $\hat{\mathbf{u}}$ öğretmenine karşı $\boldsymbol\epsilon - \mathbf{x}_0$ koşullu hızı) zaman tanım kümesiyle ($s = 0$ seçimine karşı $s \le t$) eşleştirmek; tutarlılık damıtmasını, tutarlılık eğitimini, akış haritası damıtmasını ve MeanFlow yöntemini birleştirir. Üç modlu karışım ve Fashion-MNIST üzerinde bir öğretmenden yapılan akış haritası damıtması mod içi yayılımı korur ve 2–4 öğrenci sıçramasında 10–20 öğretmen Euler adımıyla eşleşirken; örnek bazlı gürültülü hızlar üzerinde yalın karesel hatayla eğitilen öğretmensiz MeanFlow karışımın modlarını büzer.

<!--en:2294243a-->
## Alıştırmalar

<!--en:3e4abab7-->
1. **Bir ve iki Euler adımı.**
    1. Belirlenimci örnekleyicinin saf gürültüden $t = 0$ noktasına attığı tek bir adım, yol ne olursa olsun her başlangıçtan $\mathbb{E}[\mathbf{x}_0]$ döndürür (:numref:`sec_diffusion-integration`). Aynı sonuç $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$ kosinüs yolu üzerinde $t$ cinsinden atılan tek bir Euler adımı, yani $\mathbf{x} - \mathbf{u}_1(\mathbf{x})$ için de geçerli midir? Bu adım ne döndürür ve $\bar\sigma$ cinsinden bir adım yola bağlı değilken $t$ cinsinden bir Euler adımı neden yola bağlıdır?
    1. Doğrusal yol üzerinde verinin tek boyutta eşit olasılıklı $\pm a$ iki noktası olduğunu varsayın. $\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big(a (1 - t) x / t^2\big)$ olduğunu ve $\tfrac12$ uzunluğunda iki Euler adımının bir $x$ başlangıcını $a \tanh(a x)$ noktasına eşlediğini gösterin. :numref:`subsec_mdl-fm-two-point` bu örneğin tam akışını içerir.
    1. $a = 2$ için iki adımlı örneklerin hangi kesri bir veri noktasının $0.1$ yakınında yer alır? Tam $\Phi_{1 \to 0}$ akış haritası $x$ noktasını nereye gönderir?
   :exlabel:`ex_few-step-one-step-mean`

<!--en:e8965bb6-->
1. [code] **Karışım üzerinde Reflow.** ● Reflow :cite:`Liu.Gong.Liu.2022`, bir hız modelini bir gürültü vektörü ile mevcut modelin ondan ürettiği örnekten oluşan çiftler üzerinde yeniden eğitir.
    1. 20 000 gürültü vektörü çekin, bu bölümün öğretmenini elli Euler adımıyla integre edin ve hız kaybı ile öğretmenin ayarlarını kullanarak bu çiftler üzerinde yeni bir `TimeMLP` eğitin.
    1. Yeni modelin 1, 2, 4 ve 10 Euler adımındaki ağırlıklarını ve sapanlarını, ayrıca elli adımlı yörüngelerinin kendi kirişlerinden ortalama uzaklığını öğretmen için hesaplanan aynı büyüklüklerin yanında raporlayın.
    1. Reflow öğretmenin hatalarından hangisini ortadan kaldırır, hangisini miras alır ve hangisini ekler? İkinci bir tur bunların her birine ne yapardı?
   :exlabel:`ex_few-step-reflow`

<!--en:c31bae40-->
1. **Lagrange kaybı.** ● :citet:`Boffi.Albergo.VandenEijnden.2025` akış haritalarını Lagrange özdeşliğiyle eğitir.
    1. :eqref:`eq_diffusion-flow-map` ifadesini $\partial_s
       \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$ içine koyun ve $\bar{\mathbf{u}}$ için sıçrama çıktısındaki hızı içeren bir özdeşlik türetin.
    1. $\boldsymbol\epsilon - \mathbf{x}_0$ koşullu hızı bu özdeşlikte neden iş göremez ve neden bir hız modeline ihtiyaç duyulur? Akış haritasının kendi $\bar{\mathbf{u}}(\cdot, s, s)$ hızının iş görebileceğini, böylece tek bir ağın kendi kendini eğitebildiğini gösterin.
    1. [code] Karışım üzerinde böyle bir öğrenci eğitin ve sapanlar ile adım başına eğitim maliyeti bakımından MeanFlow öğrencisiyle karşılaştırın.
   :exlabel:`ex_few-step-lagrangian`

<!--en:48baa9c3-->
1. [code] **Gradyan durdurma ve ağırlıklandırma.** :eqref:`eq_diffusion-flow-map-loss` içindeki iki ayrıntı minimize edicisinin ne olacağını belirler.
    1. `flow_map_error` fonksiyonunu bir hücreye kopyalayın ve hedef üzerindeki gradyan durdurmayı kaldırın. Bu kayıpla karışım üzerinde MeanFlow öğrencisini eğitin ve tek adımlı ağırlıklarını, sapanlarını ve yayılımını raporlayın. Hedef üzerinden türev alınmış halde kaybın gradyanını açıkça yazın ve gradyan durdurmanın ortadan kaldırdığı terimi belirleyin. Ağ :eqref:`eq_diffusion-meanflow` özdeşliğini sağlamadan bu kaybı düşürmek için neyi değiştirebilir?
    1. Song vd. hedefi bunun yerine öğrenci ağırlıklarının bir hareketli ortalamasıyla hesaplar. Bunu `d2l.EMA` ile gerçekleştirin ve karşılaştırın.
    1. MeanFlow yönteminin ImageNet tarifi :cite:`Geng.Deng.Bai.ea.2025`, gradyan $\log(e + c)$ gradyanı olsun diye her örneğin $e$ karesel hatasını küçük bir $c$ ile sabit tutulan $e + c$ değerine böler. Karesel hatayı hedefin koşullu ortalaması minimize eder; ağırlıklı kayıp kendi minimize edicisini hangi değerin yakınına koyar? Öğretmen olmadan karışımın gürültülü bir noktasındaki hedefler üç mod üzerine yayılır: tek sıçramalı örneklerin mod ağırlıklarını öngörün, ardından bu ağırlıkla ve $c = 10^{-3}$ ile MeanFlow öğrencisini eğitip kontrol edin.
    1. $28 \times 28$ boyutlu bir görüntüde $e$, 784 karesel hatayı toplar. Aynı $(s, t)$ değerinde örnekler arasında iki boyuttakine kıyasla çok daha az değiştiğini, dolayısıyla ağırlığın çoğunlukla zamanlar boyunca bir ağırlıklandırma gibi davrandığını gerekçelendirin. Karışım üzerindeki deney size görüntüler üzerindeki tarif hakkında ne söyler ve ne söylemez?
   :exlabel:`ex_few-step-stop-gradient`

<!--en:57410adb-->
1. [code] **Kılavuzlamalı bir öğrenci.** ● :numref:`subsec_diffusion-images-guided` içindeki sınıflandırıcısız kılavuzlama ağı adım başına iki kez değerlendirir. :citet:`Meng.Rombach.Gao.ea.2023`, kılavuzlamalı hızı tek bir ağa damıtarak daha adım sayısı azaltılmadan önce her adımın maliyetini yarıya indirir. :numref:`sec_diffusion-images` içindeki sınıf koşullu U-Net ağını bu bölümün görüntü öğretmeninin eğitildiği gibi `time_freqs=slow` ile eğitin ve etiket öğrencinin bir girdisi olmak üzere rastgele $c$ etiketleri için referans hızı $\mathbf{u}_{\textrm{ref}}$ olarak `d2l.cfg(teacher, c, 2.0)` kılavuzlamalı hızını ($\tilde{\mathbf{u}}$) kullanan iki zamanlı bir öğrenciye damıtın.
    1. Elli kılavuzlamalı Euler adımlı öğretmen ile bir, iki ve dört sıçramalı öğrenci için FD puanını ve öngörülen sınıfın istenen sınıfla uyumunu karşılaştırın.
    1. Her durumda bir örnek kaç ağ değerlendirmesine mal olur?
    1. Meng vd. öğrenciye kılavuzlama gücünü de girdi olarak verir. Eğitim sırasında kılavuzlama güçlerini nasıl çekerdiniz ve böyle bir öğrenci $\gamma = 2$ düzeyinde damıtılmış bir öğrencinin sunmadığı neyi sunar?
   :exlabel:`ex_few-step-guided-student`

<!--en:8b826e5b-->
1. **Gürültülü dağılımları eşleştirme.** ● Dağılım eşleştirmeli damıtma :cite:`Yin.Gharbi.Zhang.ea.2024`, $q_{\boldsymbol\theta, t}$ gürültülü $\mathbf{x}_t$ örneklerinin dağılımı olmak üzere tek adımlı bir $\mathbf{x} = g_{\boldsymbol\theta}(\mathbf{z})$ üreticisini :eqref:`eq_diffusion-dmd-gradient` gradyanı boyunca eğitir.
    1. :eqref:`eq_diffusion-dmd-gradient` ifadesini türetin. Bizzat $q_{\boldsymbol\theta, t}$ yoğunluğunun $\boldsymbol\theta$ parametresine bağımlılığından gelen terim neden yok olur?
    1. Tek boyutta $b > 0$ ile üretici $m + b z$ ve veri $\mathcal{N}(\mu, v)$ olsun. Doğrusal yol üzerinde $D_{\textrm{KL}}(q_t \,\|\, p_t)$ ıraksamasını kapalı biçimde yazın ve her $t < 1$ değerinde tek minimize edicisinin $m = \mu$, $b^2 = v$ olduğunu gösterin.
    1. Verinin $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$ olduğunu varsayın. $t \in \{0.1, 0.3, 0.5, 0.9\}$ noktalarında bir $(m, b)$ ızgarası üzerinde sayısal integralle $D_{\textrm{KL}}(q_t \,\|\, p_t)$ değerini hesaplayın ve her $t$ için minimize ediciyi bulun. Küçük $t$ değerlerinde minimum neden $\log 2$ yakınındadır? Sonucu GAN modellerindeki mod düşmesi (:numref:`subsec_gan_mode_dropping`) ve gürültü altında modların birleşmesi (:numref:`sec_mdl-fokker-planck-probability-flow` kapsamındaki Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`) ile ilişkilendirin. Düzeylerin büyük $t$ yönünde ağırlıklandırılması bir Gauss üreticisine ne kazandırır ve hiçbir ağırlıklandırmanın ona kazandıramayacağı şey nedir?
   :exlabel:`ex_few-step-matching-noised`

<!--en:5903b8ca-->
[Tartışmalar](https://d2l.discourse.group/t/36893)

<!--en:27c0d252-->
Az adımlı üretim: akış haritaları, tutarlılık ve damıtma<br>**eğrisel ODE yörüngeleri · Rectified Flow ve Reflow · akış haritaları ve ortalama hız · MeanFlow özdeşliği · tutarlılık modelleri · DMD**

<!--en:e9910006-->
::: {.slide title="Standart Bir Difüzyon Modeli Neden Tek Adım Atamaz?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:2feb9d48-->
- **Hız $\neq$ yerdeğiştirme:** Bir $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t)$ hız ağı $t = 0$ noktasına giden kirişi değil, $t$ anındaki anlık $d\mathbf{x}_t/dt$ teğetini öngörür.

<!--en:37249119-->
- **Eğrisel yörüngeler teğet aşımına yol açar:** Tam $\mathbf{u}_t$ alanıyla bile $t = 1$ noktasından atılan 1 adımlı bir Euler sıçraması $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$ yönünü izler ve tüm örnekleri küresel $\mathbb{E}[\mathbf{x}_0]$ ortalaması üzerine çökertir.

<!--en:831c010a-->
- **1–4 adıma giden iki yol:** **Reflow / akış haritaları** aracılığıyla yörüngeleri düzleştirin ya da integre edin veya **DMD / ADD** ile yoğunlukları doğrudan eşleştirin.

<!--en:974c824b-->
::: {.slide title="Tam Alan Üzerinde Az Adımlı Euler Başarısızlığının Ölçülmesi"}

<!--en:9da8fb83-->
[2B Karışım Üzerinde 1, 2, 4 ve 10 Euler Adımı]{.kicker}

<!--en:89bd23a5-->
$20{,}000$ Gauss başlangıcından tam karışım hızı `mix.velocity` üzerinde Euler yöntemini çalıştırmak az adımlı üreticilerin geçmesi gereken taban çizgisini belirler:

<!--en:bf5a1771-->
- **1 Euler adımı:** Başlangıçların $100\%$ kadarını modlar arasındaki boş vadide yer alan $(-0.5, -0.7)$ noktasına çökertir (`weights` $[1, 0, 0]$, $100\%$ sapan).

<!--en:ebe49c62-->
- **2 Euler adımı:** Üç kümeye ayrılır, ancak **$\approx 25\%$ sapan** bırakır ve ilk yarım adım tüm noktaları 1. moda en yakın olan $(-0.5, -0.7)$ noktasına çektiği için mod ağırlıklarını **$[0.64, 0.22, 0.14]$** biçiminde ciddi ölçüde bozar (gerçek $[0.50, 0.30, 0.20]$ yerine).

<!--en:d60f8ae8-->
- **4 ve 10 Euler adımı karşılaştırması:** Sapanlar $4$ adımda $\approx 6.5\%$ düzeyinde kalır ve ancak $10$ adımda $\approx 2\%$ düzeyine düşer (gerçek veride $\approx 1\%$).

<!--en:44fb27e0-->
::: {.slide title="Rectified Flow ve Reflow: Yörüngeleri Düzleştirme"}

<!--en:76f3c8c6-->
[ODE Kirişleri Boyunca Gürültü ve Veriyi Yeniden Eşleştirme]{.kicker}

<!--en:628e3c59-->
- **Bağımsız kirişler ODE yörüngelerini neden büker:** Bağımsız çekilen $(1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ doğru parçaları her yerde kesişir ve kesişmeyen marjinal ODE yörüngelerini kesişimlerin etrafından bükülmeye zorlar.

<!--en:0efdcd20-->
- **Reflow (Liu, Gong ve Liu, 2022):** Neredeyse hiç kesişmeyen kirişler elde etmek için $\mathbf{z}$ gürültüsünü öğretmen ODE uç noktaları $\hat{\mathbf{x}}_0 = \Phi_{1 \to 0}(\mathbf{z})$ ile eşleştirir; ancak tam bir yapay veri kümesi üretimi gerektirir ve öğretmen hatalarını miras alır.

<!--en:085dfa47-->
::: {.slide title="Akış Haritaları ve Ortalama Hız Alanı"}

<!--en:46254f66-->
[ODE Türevi Yerine Çözümünü Öğrenme]{.kicker}

<!--en:dbfea6e7-->
Veriyi yeniden eşleştirerek yörüngeleri düzleştirmek yerine, $(\mathbf{x}_t, t)$ noktasından geçen ODE yörüngesinin $s \le t$ anında vardığı tam nokta olan $\Phi_{t \to s}(\mathbf{x}_t)$ **akış haritasını** üretecek bir ağ eğitebiliriz:

<!--en:ac2a95af-->
- **Ortalama hız $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$:** $[s, t]$ aralığı üzerinde eğrisel yörünge boyunca alınan zamansal ortalama hızdır.

<!--en:9f8c486b-->
- **Sıfır adımda sınır koşulu ($s \to t$):** $s \to t$ iken ortalama hız anlık hıza indirgenir:
  $$\bar{\mathbf{u}}(\mathbf{x}_t, t, t) = \mathbf{u}_t(\mathbf{x}_t)$$

<!--en:c4cd88ab-->
- **Tek adımlı ve çok adımlı örnekleme:** Tek bir $\mathbf{x}_1 - \bar{\mathbf{u}}(\mathbf{x}_1, 0, 1)$ değerlendirmesi doğrudan gürültüden veriye sıçrar.

<!--en:887b2032-->
::: {.slide title="Çözümlü Örnek: 1B Gauss Verisi Üzerinde Tam Akış Haritası"}

<!--en:1a2b1e35-->
[Euler Çökerken Ortalama Hız Yayılımı Neden Korur?]{.kicker}

<!--en:dd4c9df7-->
- **Tam kantil korunumu:** $k_t = \sqrt{0.25(1-t)^2 + t^2}$ ile $x_0 \sim \mathcal{N}(2, 0.5^2)$ için tek boyutlu ODE, $t=1$ ($k_1 = 1$) anından $s=0$ ($k_0 = 0.5$) anına kadar standartlaştırılmış z-puanını korur.

<!--en:0d139b3f-->
- **1 adımlı Euler sıçraması ($u_1(x) = x - 2$):** $x - (x - 2) = \mathbf{2}$ noktasına inerek varyansı sıfıra çökertir.

<!--en:2ed7c331-->
- **1 adımlı akış haritası sıçraması ($\bar{u}(x, 0, 1) = 0.5x - 2$):** $x - (0.5x - 2) = \mathbf{2 + 0.5x} \sim \mathcal{N}(2, 0.5^2)$ dağılımına iner.

<!--en:68a9a2e7-->
::: {.slide title="Akış Haritalarını Karakterize Eden Üç Diferansiyel Özdeşlik"}

<!--en:66b729a6-->
[Bileşimsel, Lagrange ve Euler Formülasyonları]{.kicker}

<!--en:84e2afd4-->
- **1. Bileşimsel özellik, yarıgrup:** $\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x}_t)) = \Phi_{t \to s}(\mathbf{x}_t)$; $r$ ara noktasında iki öğrenci geçişi kullanır ve türev içermez (aşamalı damıtma, kestirme modelleri).

<!--en:89007d56-->
- **2. Lagrange özelliği ($s$ hareketli uç noktası):** $\partial_s \Phi_{t \to s}(\mathbf{x}_t) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}_t))$; $\mathbf{u}_s$ hızını $\Phi_{t \to s}(\mathbf{x}_t)$ varış noktasında değerlendirir.

<!--en:81563c96-->
- **3. Euler özelliği ($t$ hareketli başlangıcı):** $\partial_t \Phi_{t \to s} + (\nabla_{\mathbf{x}}\Phi_{t \to s})\mathbf{u}_t = \mathbf{0}$; 1 ileri kip JVP aracılığıyla $\mathbf{u}_t$ hızını $\mathbf{x}_t$ başlangıç noktasında değerlendirir (tutarlılık modelleri, MeanFlow).

<!--en:766b5296-->
::: {.slide title="Tutarlılık Modelleri: t = 0 Noktasına Sıçramayı Öğrenme"}

<!--en:91947990-->
[Yörüngeler Boyunca Değişmezliği Dayatma]{.kicker}

<!--en:65d67025-->
- **Sabit $s = 0$ uç noktası (Song vd., 2023):** $f_{\boldsymbol\theta}(\mathbf{x}_0, 0) = \mathbf{x}_0$ sınır koşuluyla her yörünge boyunca $f_{\boldsymbol\theta}(\mathbf{x}_t, t) = \Phi_{t \to 0}(\mathbf{x}_t)$ eşitliğini dayatır.

<!--en:ea2fc585-->
- **Çok adımlı örnekleme neden stokastik yeniden gürültü ekleme gerektirir:** $f_{\boldsymbol\theta}$ yalnızca $s = 0$ noktasına sıçradığından ikinci bir adım $\hat{\mathbf{x}}_0$ tahminini taze $\boldsymbol\epsilon'$ gürültüsüyle $t = 0.5$ düzeyine yeniden bozmalıdır ve belirlenimci ODE bire bir eşlemesini kaybeder.

<!--en:58d1ab89-->
::: {.slide title="İki Zamanlı MeanFlow Özdeşliğinin Türetilmesi"}

<!--en:90b806c5-->
[Ortalama Hız İçin Tam Regresyon Hedefi]{.kicker}

<!--en:e176a08d-->
- **Çarpım kuralıyla türetme (Geng vd., 2025):** Sabit $s$ değerinde $(t - s)\,\bar{\mathbf{u}}(\mathbf{x}_t, s, t) = \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\,d\tau$ ifadesinin $t$ değişkenine göre türevini almak $\bar{\mathbf{u}}$ için açık bir sabit nokta hedefi verir.

<!--en:51f93131-->
- **Tek ileri kip JVP:** $d\mathbf{x}_t/dt = \mathbf{u}_t$ boyunca $\frac{d}{dt}\bar{\mathbf{u}} = \partial_t\bar{\mathbf{u}} + (\nabla_{\mathbf{x}}\bar{\mathbf{u}})\mathbf{u}_t$ tam türevi, $(\mathbf{u}_t, 1)$ teğeti yönünde tek bir Jacobi matrisi-vektör çarpımıdır.

<!--en:117e3ad0-->
::: {.slide title="Birleşik Akış Haritası Kaybı ve Gradyan Durdurma Kuralı"}

<!--en:a43f5721-->
[Tek Denklemde Dört Az Adımlı Yöntem]{.kicker}

<!--en:d243c163-->
- **2×2 birleştirme:** Öğretmen $\hat{\mathbf{u}}_{\boldsymbol\phi}$ hızına karşı koşullu $\boldsymbol\epsilon - \mathbf{x}_0$ hızını ve $s = 0$ seçimine karşı $s \le t$ seçimini yapmak **tutarlılık damıtmasını**, **akış haritası damıtmasını**, **tutarlılık eğitimini** ve **MeanFlow** yöntemini geri verir.

<!--en:c81eeecb-->
- **Zorunlu gradyan durdurma $\mathrm{sg}[\cdot]$:** Hedef içinde $\boldsymbol\theta$ parametrelerini dondurmak, öğrencinin $\nabla_{\mathbf{x}}\bar{\mathbf{u}}_{\boldsymbol\theta}$ türevini çökerterek varyansı minimize etmesini engeller.

<!--en:266e9593-->
::: {.slide title="Akış Haritası Hatası ve Yavaş Zaman Gömmelerinin Gerçekleştirimi" layout="tight"}

<!--en:63942fb9-->
[Zaman Özniteliklerinde JVP Kararsızlığından Kaçınma]{.kicker}

<!--en:ff3ca392-->
Kodda `flow_map_error`, tek bir `jvp` çağrısında $\bar{\mathbf{u}}_{\boldsymbol\theta}$ değerini ve onun $d\bar{\mathbf{u}}_{\boldsymbol\theta}/dt$ yönlü türevini eşzamanlı olarak hesaplar:

<!--en:94fc7b67-->
::: {.slide title="Akış Haritası Hatası ve Yavaş Zaman Gömmelerinin Gerçekleştirimi (Devamı)" layout="tight"}

<!--en:63942fb9-2-->
[Zaman Özniteliklerinde JVP Kararsızlığından Kaçınma]{.kicker}

<!--en:9a939d0b-->
- **Akış haritaları neden yavaş sinüzoidal zaman frekansları (`slow = (1e-4, 1.0)`) kullanır:**
  * $\sin(\omega t)$ özniteliğinin $t$ değişkenine göre türevini almak özniteliği kendi açısal frekansıyla çarpar: $\frac{d}{dt}\sin(\omega t) = \omega\cos(\omega t)$.
  * Standart difüzyon gömmeleri $64$ veya $1{,}000$ değerine varan $\omega$ kullanır; bu da hedef içindeki JVP gradyanlarını $64\times$ ila $1{,}000\times$ büyüterek tutarlılık eğitimini kararsızlaştırır (Lu ve Song, 2025). $\omega \le 1.0$ kısıtlaması zaman türevlerini $O(1)$ mertebesinde tutar.

<!--en:886854c4-->
::: {.slide title="2B Karışım Üzerinde Üç Az Adımlı Öğrencinin Eğitimi"}

<!--en:90d5136c-->
[Damıtma ve Öğretmensiz MeanFlow Karşılaştırması]{.kicker}

<!--en:eb5ae780-->
20 000 adımlı bir öğretmen `TimeMLP` kullanarak üç öğrenci türünün, yani `consistency` ($s = 0$, öğretmenli), `distillation` ($s \le t$, öğretmenli) ve `MeanFlow` ($s \le t$, öğretmensiz) modelleri altı rastgele tohumla (`seeds 2..7`) eğitilir:

<!--en:e51530de-->
- **MeanFlow $\approx 80$ civarında düzleşirken damıtılmış kayıplar neden $0$ değerine yaklaşır:**
  * Damıtılmış öğrenciler öğretmenin sağladığı deterministik bir $(\mathbf{x}_t, s, t)$ fonksiyonu üzerine regresyon yaparak $\approx 0.03$–$0.08$ düzeyine ulaşır.
  * MeanFlow ise hem $\mathbf{u}_{\textrm{ref}}$ içine hem de $(\mathbf{u}_{\textrm{ref}}, 1)$ JVP teğetine örnek bazlı gürültülü koşullu hız $\boldsymbol\epsilon - \mathbf{x}_0$ koyar ve indirgenemez büyük bir koşullu varyans tabanı ($\approx 76$–$85$) oluşturur.

<!--en:bd038e9f-->
::: {.slide title="2B Karışım Üzerinde Az Adımlı Öğrencilerin Kıyaslanması"}

<!--en:c785151a-->
[Altı Eğitim Tohumu Boyunca 1, 2 ve 4 Değerlendirme]{.kicker}

<!--en:e042bd6e-->
Eğitilmiş 18 öğrenci ağının tamamı $20{,}000$ Gauss başlangıcı üzerinde 50 adımlı öğretmen Euler çözümü ve gerçek veriye karşı değerlendirilir:

<!--en:8c984381-->
::: {.slide title="2B Karışım Üzerinde Az Adımlı Öğrencilerin Kıyaslanması (Sonuçlar)" layout="tall-output"}

<!--en:c785151a-2-->
[Altı Eğitim Tohumu Boyunca 1, 2 ve 4 Değerlendirme]{.kicker}

<!--en:250b2c66-->
Altı tohumun her biri için mod ağırlığı hatası, modlar arasındaki sapan örneklerin kesri ve mod içi yayılım:

<!--en:08c5edb8-->
::: {.slide title="Öğretmensiz Mod Büzülmesi Kusurunun Analizi"}

<!--en:e3258ce8-->
[Önceden Eğitilmiş Öğretmen Hızına Neden Değer?]{.kicker}

<!--en:5dc9d79a-->
İki zamanlı `distillation` modelinin altı bağımsız tohumunu öğretmensiz `MeanFlow` ile karşılaştırmak, öğretmenin marjinal hızı $\hat{\mathbf{u}}_t(\mathbf{x}_t)$ yerine $\boldsymbol\epsilon - \mathbf{x}_0$ koymanın tam etkisini yalıtır:

<!--en:e65bc74c-->
| Yöntem ve adım bütçesi | Maksimum mod ağırlığı hatası (6 tohum) | Sapan kesri ($>3s$) | Mod içi yayılım | Temel bulgu |

<!--en:e607fb1d-->
| **Gerçek karışım verisi** | $0.005$ (örnekleme gürültüsü) | $1.1\%$ | **$0.474$** | *Gerçek referans hedef* |

<!--en:f3d8be69-->
| **Öğretmen (50 Euler adımı)** | $0.003$ | $1.5\%$ | **$0.46$** | Veri dağılımıyla yakından eşleşir |

<!--en:764444a3-->
| **Tutarlılık ($s=0$), 1 sıçrama** | $0.002$–$0.006$ | $1.9\%$–$2.1\%$ | **$0.453$–$0.463$** | Doğru 1 adımlı ağırlıklar ve yayılım |

<!--en:e482c9f9-->
| **Damıtma ($s \le t$), 1 / 2 / 4 sıçrama** | $0.001$–$0.006$, tüm tohumlar | $2.0\% \to \mathbf{1.0\%}$ | **$0.45$–$0.47$** | Yayılımı ve belirlenimci gönderimi korur |

<!--en:cf5191fe-->
| **MeanFlow (öğretmensiz), 1 / 4 sıçrama** | $\le 0.007 \to$ en çok $\mathbf{0.02}$ | $\approx 4\% \to \approx 1\%$ | **$0.31$–$0.34 \to 0.35$–$0.39$** | **Mod yayılımını $\approx 30\%$ (1 sıçrama) ve $15$–$25\%$ (4 sıçrama) büzer** |

<!--en:36470879-->
**Gürültülü JVP teğetleri yayılımı neden büzer:** JVP teğetini $\boldsymbol\epsilon - \mathbf{x}_0$ sürdüğünde $(t - s)\,d\bar{\mathbf{u}}/dt$ düzeltme terimindeki yüksek varyans öğrencinin eğrilik düzeltmesine eksik uyum sağlamasına yol açar; böylece öğrenci kısmen mod varyansını küçülten kaba bir Euler adımına geri döner.

<!--en:182acf08-->
::: {.slide title="Fashion-MNIST Üzerinde Az Adımlı Bir U-Net Öğrencisinin Damıtılması" layout="tight"}

<!--en:d93768c7-->
[Sıfırda İlklenmiş Aralık Koşullandırması]{.kicker}

<!--en:97f31606-->
$1.2\text{M}$ parametreli Fashion-MNIST hız U-Net ağımızı iki zamanlı bir `UNetFlowMap` akış haritasına damıtmak için öğrenci öğretmenin bire bir kopyası olarak ilklenir ve $t - s$ adım aralığı **sıfırda ilklenmiş doğrusal bir katman** üzerinden enjekte edilir:

<!--en:b94f7df2-->
::: {.slide title="Fashion-MNIST Üzerinde Az Adımlı Bir U-Net Öğrencisinin Damıtılması (Devamı)" layout="tight"}

<!--en:d93768c7-2-->
[Sıfırda İlklenmiş Aralık Koşullandırması]{.kicker}

<!--en:52a70e40-->
- **Öğretmenin hızından sıcak başlangıç:** `self.gap` sıfırda ilklendiğinden $0$. adımda $\bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t) = \hat{\mathbf{u}}_{\textrm{teacher}}(\mathbf{x}_t, t)$ olur.

<!--en:69df9fb3-->
- **%50 köşegen çapası ($s = t$):** Her mini yığının yarısı $s = t$ ayarlar (burada hedef doğrudan öğretmenin anlık $\hat{\mathbf{u}}_{\textrm{teacher}}$ hızıdır); böylece öğrenci $5{,}000$ güncelleme boyunca uzun $s < t$ sıçramalarını öğrenirken teğet alanını hiçbir zaman unutmaz.

<!--en:9e3f80c5-->
::: {.slide title="Fashion-MNIST Üzerinde Öğretmen Euler Adımları ve Öğrenci Sıçramaları" layout="tight"}

<!--en:b5aa76d0-->
[1 Değerlendirmeden 50 Değerlendirmeye FD Ölçeklemesi]{.kicker}

<!--en:3962846e-->
Paylaşılan $1{,}000$ gürültü görüntüsü üzerinde öğretmeni ($1$ ila $50$ Euler adımı) ve iki damıtılmış öğrenciyi ($1, 2, 4$ sıçramada `seed 2, 3`) değerlendirmek muazzam bir az adımlı kazanç gösterir:

<!--en:64785e68-->
- **1 değerlendirme:** Öğretmen Euler adımı gri veri kümesi ortalaması üzerine çökerken ($\mathrm{FD} \approx 160$), 1 öğrenci sıçraması **$\mathrm{FD} \approx 11.5$** puanı alır ($14\times$ daha düşük).

<!--en:e149c5d1-->
- **2 değerlendirme:** Öğretmen Euler adımı $\mathrm{FD} \approx 80$ puanı alırken 2 öğrenci sıçraması **$\mathrm{FD} \approx 4.5$ ila $5$** düzeyine ulaşır (yaklaşık $7$ puanlık 10 öğretmen adımını geride bırakır).

<!--en:ab9f30bf-->
- **4 değerlendirme:** Öğrenci **$\mathrm{FD} \approx 3.7$** düzeyine ulaşarak 20 öğretmen Euler adımıyla ($3.5$ ila $4$) eşleşir ve 50 adımlı öğretmenin ($2.6$) $1.4\times$ yakınına gelir.

<!--en:14e677c8-->
::: {.slide title="Yörünge Korunumu: Öğretmen Euler Adımları ve Öğrenci"}

<!--en:3a98bc9d-->
[50 Adımlı Öğretmen, 2 Adımlı Öğretmen ve 1–2 Öğrenci Sıçramasının Karşılaştırılması]{.kicker}

<!--en:c15b83d0-->
`UNetFlowMap` öğretmenin belirlenimci diferansiyel denklemini izler; bu nedenle her sütun aynı $\mathbf{z}_i$ gürültüsünden başlar ve **aynı giysiyi** üretir:

<!--en:7cc92fc9-->
- **1. satır ve 2. satır (öğretmen 50 ve 2 Euler adımı):** İki Euler adımı bulanık, düşük karşıtlıklı hayalet görüntüler üretir ve çoğu zaman doğru giysi kategorisine bağlanamaz.

<!--en:959aea82-->
- **3. satır ve 4. satır (öğrenci 1 ve 2 sıçrama):** **Tek bir sıçrama** bile (3. satır) hemen her sütunda 50 adımlı öğretmenin giysi silüetini ve tonunu geri kazanır; **iki sıçrama** (4. satır) kenarları ve dokuları öğretmene yakın kaliteye keskinleştirir.

<!--en:a8767445-->
::: {.slide title="Dağılım Eşleştirmeli Damıtma (DMD) ve Eleştirmenler"}

<!--en:dca14e55-->
[ODE Yörüngeleri Yerine Marjinal Yoğunlukları Eşleştirme]{.kicker}

<!--en:bc57c726-->
- **Dağılım eşleştirmeli damıtma (DMD; Yin vd., 2024):** 1 adımlı yapay örneklere $\mathbf{x}_t = (1-t)g_{\boldsymbol\theta}(\mathbf{z}) + t\boldsymbol\epsilon$ ile yeniden gürültü ekler ve $t$ gürültü düzeyleri boyunca ters-KL skor farkı yönünde iniş yapar.

<!--en:77e23247-->
- **Akış haritalarıyla ödünleşim:** Gerçek görüntülere karşı çekişmeli bir eleştirmen eklemek (ADD / DMD2) 1 adımda öğretmen FD puanını geçebilir, ancak belirlenimci $\mathbf{z} \leftrightarrow \mathbf{x}_0$ ODE yörünge eşlemesinden vazgeçer.

<!--en:a5c4b78c-->
::: {.slide title="Kavram Kontrolü: Akış Haritaları, MeanFlow ve Gradyan Durdurma"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:1a4350d9-->
Akış haritası özdeşliklerine ve az adımlı damıtmaya ilişkin anlayışınızı sınayın:

<!--en:6177c482-->
1. **Tek boyutlu Gauss dağılımlarında MeanFlow özdeşliğini doğrulama:** $s = 0, t = 1$ noktasında $x_0 \sim \mathcal{N}(2, 0.5^2)$ için $\bar{u}(x, 0, 1) = 0.5x - 2$ ve anlık hızı $u_1(x) = x - 2$ bulmuştuk. $\bar{u} = u_1 - (1 - 0)\frac{d}{dt}\bar{u}$ MeanFlow özdeşliğine göre $t = 1$ anında $\frac{d}{dt}\bar{u}(x_t, 0, t)$ tam türevi neye eşit olmalıdır?

<!--en:d0546e71-->
2. **İki adımlı mod ağırlıkları neden en ağır moda doğru çarpılır:** $(0.5, 0.3, 0.2)$ ağırlıklı iki boyutlu karışımımız üzerinde tam hız alanındaki 2 Euler adımı neden 1. moda $0.50$ yerine $0.64$ ağırlık atar?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:ffb1ef36-->
1. MeanFlow özdeşliği uyarınca $\frac{d}{dt}\bar{u} = u_1(x) - \bar{u}(x, 0, 1) = (x - 2) - (0.5x - 2) = \mathbf{0.5\,x}$ olur. (Doğrudan hesapla: bir yörünge boyunca $\bar{u}(x_t, 0, t) = (x_t - x_0)/t$ olduğundan $t = 1$ noktasında $\frac{d}{dt}\bar{u} = (u_t - \bar{u})/t = 0.5x$ bulunur.)

<!--en:c15c69e6-->
2. $t = 1$ anında ilk yarım adım her noktayı küresel veri ortalaması olan $\mathbb{E}[\mathbf{x}_0] = (-0.5, -0.7)$ yönüne hedefler; bu nokta uzamsal olarak en ağır mod olan $(-2.5, -1.5)$ merkezine en yakın yerdedir ve $t = 0.5$ adımında 1. modun çekim havzasına fazladan kütle iter.

<!--en:951704c8-->
::: {.slide title="Kavram Kontrolü: Akış Haritaları, MeanFlow ve Gradyan Durdurma (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:96b8286c-->
3. **2 ağ değerlendirmesinde gürültü-görüntü eşleşmesini koruma:** Bir tutarlılık modeli ($s = 0$), iki zamanlı bir akış haritası ($s \le t$) ve çekişmeli olarak damıtılmış 1 adımlı bir üretici arasından hangisi hâlâ başlangıç $\mathbf{z}$ gürültüsünün tamamen belirlenimci bir fonksiyonu olan 2 değerlendirmeli bir örnek üretir?

<!--en:23db34b8-->
**Yanıt:**

<!--en:8f6ac6ae-->
3. **Yalnızca iki zamanlı akış haritası ($\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$):** Aynı ODE yörüngesi boyunca belirlenimci iki sıçramanın $\Phi_{0.5 \to 0}(\Phi_{1 \to 0.5}(\mathbf{z}))$ bileşkesini alır; buna karşılık tutarlılık modelleri ve 1 adımlı üreticiler $t = 0.5$ noktasında taze rastgele $\boldsymbol\epsilon'$ gürültüsü enjekte etmek zorundadır.

<!--en:2bd73df3-->
::: {.slide title="Özet: Az Adımlı Üretim Yaklaşımları"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:48593f33-->
| Yöntem | Ağ çıktısı ve tanım kümesi | Eğitim gereksinimi | Çok adımlı işleyiş | Temel güçlü yön ve sınırlama |

<!--en:e0c8e903-->
| **Euler ODE çözücüsü** | Anlık $\mathbf{u}_t(\mathbf{x}_t)$ | Standart CFM regresyonu | $K$ teğet adımı | $K = 1$ iken $\mathbb{E}[\mathbf{x}_0]$ ortalamasına çöker; $20$–$50$ değerlendirme gerekir |

<!--en:3864e296-->
| **Reflow (Rectified Flow)** | Anlık $\mathbf{u}_t(\mathbf{x}_t)$ | $(\hat{\mathbf{x}}_0, \mathbf{z})$ öğretmen çiftlerinde yeniden eğitim | Düzleştirilmiş Euler adımları | Kirişleri düzleştirir ancak öğretmen örnek hatalarını miras alır |

<!--en:572a9391-->
| **Tutarlılık damıtması** | $\Phi_{t \to 0}(\mathbf{x}_t)$ uç noktası ($s = 0$) | Önceden eğitilmiş öğretmen + 1 JVP | $t'$ noktasında stokastik yeniden gürültü | Güçlü 1 adımlı sıçrama; 2. adım taze $\boldsymbol\epsilon'$ gürültüsü gerektirir |

<!--en:25529e5c-->
| **Akış haritası damıtması** | Ortalama hız $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | Önceden eğitilmiş öğretmen + 1 JVP | Belirlenimci $t \to r \to s$ sıçramaları | Mod yayılımını ve gürültü-örnek eşlemesini korur ($2$ sıçrama $\approx 15$ Euler adımı) |

<!--en:bdb0ff6f-->
| **MeanFlow** | Ortalama hız $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | Öğretmensiz ($\boldsymbol\epsilon - \mathbf{x}_0$) + 1 JVP | Belirlenimci $t \to r \to s$ sıçramaları | Öğretmen eğitimi gerektirmez ama gürültülü teğet yayılımı büzer |

<!--en:c5c2f7a5-->
| **DMD / çekişmeli (ADD)** | 1 adımlı $g_{\boldsymbol\theta}(\mathbf{z})$ üreticisi | Öğretmen + yapay skor / eleştirmen | $>1$ adımda yeniden gürültü ekleme | 1 adımda öğretmen FD puanını yakalayabilir veya geçebilir; ODE tersinirliğini kaybeder |
