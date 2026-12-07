<!--en:949c2ad4-->
# f-Iraksamaları

<!--en:5590f6c1-->
Bu kitap boyunca bir modeli maksimum olabilirlikle uydurduğumuz her yerde veriye ne kadar iyi uyduğunu tek bir sayıyla ölçeriz: KL ıraksaması. Ancak :numref:`sec_mdl-information_theory` sonunda gördüğümüz üzere KL ıraksamasının göze çarpan bir kör noktası vardır: model gerçekte meydana gelen bir olaya sıfır olasılık atadığı anda sonsuza sıçrar. Bir sınıflandırıcı bu sorunla nadiren karşılaşır, çünkü bir softmax katmanı hiçbir zaman tam sıfır çıktısı üretmez. Düşük boyutlu bir gürültü vektörünü görüntü uzayına eşleyen üretici bir ağ ise bu engele anında takılır; çünkü ürettiği örnekler görüntü uzayında gerçek veriyi bütünüyle ıskalayabilen ince bir yüzey üzerinde yatar. İki dağılımı başka hangi yollarla karşılaştırabiliriz ve hangi karşılaştırmalar neredeyse doğru olan bir modeli hedeften çok uzak bir modelden ayırt etmeye devam edebilir?

<!--en:680cfe59-->
Mümkün olan en basit örnek neyin ters gidebileceğini şimdiden açıkça gösterir. Verinin tek bir noktada, $P = \delta_0$ konumunda oturduğunu, modelin ise tüm kütlesini $d$ kadar uzaktaki tek bir noktaya, $Q = \delta_d$ konumuna yerleştirdiğini varsayalım. Sezgisel olarak $d = 0.01$ noktasındaki bir model neredeyse doğruyken $d = 100$ noktasındaki bir model hedeften çok uzaktır; dolayısıyla işe yarar bir kayıp fonksiyonunun ikisini birbirinden ayırması gerekir. :numref:`tab_mdl-point-mass-table` beş standart karşılaştırmanın ne raporladığını gösterir.

<!--en:bc775f45-->
:$\delta_0$ ve $\delta_d$ nokta kütlelerinin beş karşılaştırması. MMD satırı uzunluk ölçeği $1$ olan RBF çekirdeğini kullanır.

<!--en:6e8a594e-->
| karşılaştırma | $d = 0.01$ | $d = 1$ | $d = 100$ |

<!--en:aa88dc72-->
| KL ıraksaması $D_{\textrm{KL}}(P\|Q)$ | $\infty$ | $\infty$ | $\infty$ |

<!--en:ba9a6195-->
| Jensen-Shannon ıraksaması | $\log 2$ | $\log 2$ | $\log 2$ |

<!--en:f1c9f3e1-->
| toplam değişim uzaklığı | $1$ | $1$ | $1$ |

<!--en:0e7c00fd-->
| maksimum ortalama uyuşmazlık $\textrm{MMD}^2$ | $0.0001$ | $0.79$ | $2.00$ |

<!--en:0c7949ed-->
| Wasserstein uzaklığı $W_1$ | $0.01$ | $1$ | $100$ |

<!--en:b20f00b9-->
Tabloya yakından bakın: beş satırdan üçü $d$ değiştikçe yerinden bile oynamaz. Bu üçünden herhangi biriyle eğitilen bir model $d = 0.01$ değerinde de $d = 100$ değerinde de aynı kaybı alır ve bu yüzden $d$ değişkenine göre sıfır gradyan elde eder. :numref:`chap_gans` içindeki özgün çekişmeli üretici ağ (GAN), amaç fonksiyonu sabitler farkıyla Jensen-Shannon satırına indirgendiği için tam olarak bu çıkmazın içindeydi.

<!--en:8668418c-->
Donup kalan bu üç satır tek bir aileye aittir. KL ıraksaması $P$ ile $Q$ dağılımlarını yoğunluklarının oranı olan $p/q$ üzerinden karşılaştırır. Bu yoğunluk oranını koruyup üzerine uygulanan dışbükey fonksiyonu değiştirirsek *f-ıraksamaları* adı verilen geniş bir aile elde ederiz. Bu ailenin tüm üyeleri negatif olmamanın tek bir ispatını, örneklemlerden tahmin etmenin tek bir yöntemini ve $d$ uzaklığına karşı kör kalmanın tek bir yapısal nedenini paylaşır. $d$ ile birlikte hareket eden kalan iki satır ise yoğunluk oranından bütünüyle kaçınır; bunları :numref:`sec_mdl-test-functions-transport` içinde inceleyeceğiz.

<!--en:7462d368-->
Aileyi kurduktan sonra derin öğrenme boyunca tekrar tekrar karşımıza çıkan üç soruyu ele alacağız. Birincisi, KL içinde hangi dağılımın önce yazıldığı, yani maksimum olabilirlikteki gibi verinin mi yoksa değişimsel çıkarımdaki gibi modelin mi önce geldiği fark yaratır mı (:numref:`sec_mdl-fwd-vs-rev-kl`)? İkincisi, küçük bir ıraksama $P$ ile $Q$ dağılımlarını birbirinden ayırt etmeye çalışan birine gerçekte neyi garanti eder (:numref:`sec_mdl-tv-pinsker`)? Üçüncüsü, her iki dağılım da yalnızca örneklemler aracılığıyla bilindiğinde hala ne hesaplayabiliriz (:numref:`sec_mdl-f-gan-dual`)? :numref:`sec_mdl-coding-compression` bu son soruyla kapanmıştı ve çekişmeli eğitim onun yanıtı üzerinde yükselir.

<!--en:eb807b32-->
Bu bölüm boyunca tüm logaritmalar doğal logaritmadır; bu nedenle KL ve Jensen-Shannon ıraksamaları nat cinsinden ölçülür. Veri ya da hedef dağılım için $P$, model için $Q$, olasılık kütle fonksiyonları veya yoğunlukları için $p$ ve $q$, *yoğunluk oranları* için ise $u = p/q$ yazarız.

<!--en:d91be9ae-->
:numref:`tab_mdl-point-mass-table` içindeki her elemanı doğrudan kodla doğrulayabiliriz. Bir sonraki hücre $\{0, d\}$ iki noktalı desteği üzerinde $\delta_0$ ve $\delta_d$ kütlelerini $(1, 0)$ ve $(0, 1)$ olasılık vektörleri olarak temsil eder ve her karşılaştırmayı kendi tanımından hesaplar. Bu tanımlardan üçü bu bölümde, diğer ikisi ise bir sonraki bölümde yer alır.

<!--en:ff87e4b2-->
## f-Iraksaması Ailesi

<!--en:26ce30b4-->
KL ıraksamasını genelleştirmeden önce iki dağılım arasındaki herhangi bir karşılaştırmanın sağlaması gereken asgari özellikleri netleştirelim. KL'nin negatif olmama ispatının gerçekte hangi bileşenleri kullandığını sorduğumuzda f-ıraksaması ailesi kendiliğinden ortaya çıkar.

<!--en:82996d4e-->
### Iraksamalar ve Metrikler

<!--en:99ce8e45-->
Asgari olarak, "dağılımlar arasındaki bir uzaklık" iki dağılım çakıştığında sıfır olmalı ve farklılaştıklarında kesin pozitif kalmalıdır. Bir **ıraksama**, iki dağılımın bu özelliğe sahip herhangi bir fonksiyonudur:

<!--en:9ecde5d7-->
Başka hiçbir koşul aranmaz. İki vektör arasındaki $\|\mathbf{x} - \mathbf{y}\|$ Öklid uzaklığı (:numref:`sec_linear-algebra`) gibi bir **metrik** ise buna ek olarak simetrik olmalı, yani $D(P, Q) = D(Q, P)$ sağlamalı ve $D(P, R) \leq D(P, Q) + D(Q, R)$ üçgen eşitsizliğine uymalıdır. KL ıraksaması bir ıraksamadır: Gibbs eşitsizliği (:numref:`sec_mdl-information_theory`), yalnızca $P = Q$ olduğunda eşitlik sağlanmak üzere $D_{\textrm{KL}}(P\|Q) \geq 0$ olmasını garanti eder. Ancak her iki metrik aksiyomunu da ihlal eder ve tek değişkenli bir Gauss çifti her iki ihlali de anında gösterir. Söz konusu bölümde hesapladığımız üzere iki Gauss dağılımı arasındaki KL ıraksaması şöyledir:

<!--en:f9bd0b20-->
$P = \mathcal{N}(0, 1)$ ve $Q = \mathcal{N}(0, 4)$ için bu formül bir yönde $D_{\textrm{KL}}(P\|Q) \approx 0.318$ nat, diğer yönde ise $D_{\textrm{KL}}(Q\|P) \approx 0.807$ nat verir; dolayısıyla KL simetrik değildir. Üçgen eşitsizliği ise farklı bir nedenle bozulur. Merkezleri $0$, $1$ ve $2$ olan birim varyanslı üç Gauss dağılımı alın: formül komşu her çift için $D_{\textrm{KL}} = \tfrac{1}{2}$, dış çift için ise $2$ verir ve $2 > \tfrac{1}{2} + \tfrac{1}{2}$ olur. KL ortalamalar arasındaki uzaklığın *karesi* gibi büyüdüğünden gerçek bir uzunluk gibi değil, karesel Öklid uzaklığı gibi davranır.

<!--en:bc19e042-->
Bu iki ihlalin de onarılmasına gerek yoktur. Bir ıraksamayı en küçüklemek ne simetriyi ne de üçgen eşitsizliğini kullanır ve KL'nin asimetrisi gerçek bir modelleme tercihi olarak karşımıza çıkar (:numref:`sec_mdl-fwd-vs-rev-kl`). Yine de bir ispatın $P$'den $Q$ dağılımına ve $Q$ dağılımından $R$'ye doğru karşılaştırmaları zincirlemesi gerektiğinde üçgen eşitsizliği vazgeçilmez hale gelir. Neyse ki birazdan kuracağımız aile gerçek metrikleri de içerir.

<!--en:77fa242b-->
### f-Iraksaması Şablonu

<!--en:649f569c-->
KL'yi geçerli bir ıraksama yapan şey Gibbs eşitsizliğidir. Şimdi onun ispatını yakından inceleyelim, çünkü aynı iki özelliği paylaşan başka her fonksiyon da bir ıraksama üretecektir.

<!--en:f0c1afb4-->
İlk olarak KL ıraksamasını $u(x) = p(x)/q(x)$ yoğunluk oranının bir fonksiyonunun $Q$ altındaki beklentisi olarak yeniden yazalım:

<!--en:721b18fb-->
Bu gözle bakıldığında KL her sonucu $Q$ dağılımıyla ağırlıklandırır ve yoğunluk oranını $u \log u$ fonksiyonu üzerinden cezalandırır. Bu formülü :numref:`sec_mdl-information_theory` içindeki sürekli örneğimiz olan $P = (0.6, 0.3, 0.1)$ ve $Q = (0.2, 0.5, 0.3)$ ayrık çifti üzerinde sınayalım. Burada oranlar $0.2$, $0.5$ ve $0.3$ ile ağırlıklandırılmış olarak $u = 3$, $0.6$ ve $\tfrac13$ değerleridir:

<!--en:3220e14c-->
bu da daha önce bulduğumuz KL ıraksamasıyla eşleşir.

<!--en:e72e2b7f-->
İkinci olarak negatif olmama ispatına bakalım. :numref:`sec_mdl-information_theory` içinde $P$ altında $-\log(q/p)$ ifadesine bir kez Jensen eşitsizliği uygulamıştık. Aynı tek adımlık argüman $Q$ altında $u \log u$ fonksiyonu üzerinde çalıştırıldığında yalnızca iki olguyu kullanır: fonksiyon dışbükeydir ve $u = 1$ noktasında sıfıra eşittir. $u \log u$ yerine bu iki özelliğe sahip herhangi bir fonksiyon koymamızın önünde hiçbir engel yoktur. $f : (0, \infty) \to \mathbb{R}$ fonksiyonu $f(1) = 0$ koşulunu sağlayan dışbükey bir fonksiyon olsun ve $+\infty$ değerini de alabilen $f(0) = \lim_{u \downarrow 0} f(u)$ limitini tanımlayalım. Şimdilik $q(x) = 0$ olan her yerde $p(x) = 0$ olduğunu, yani $Q$ altındaki beklentinin $P$'nin tamamını görmesini sağlayan $P \ll Q$ koşulunun geçerli olduğunu varsayalım. $P$ dağılımının $Q$ dağılımına göre **f-ıraksaması** :cite:`Csiszar.1967` şöyledir:

<!--en:fb3f5742-->
Nokta nokta bakıldığında $u = p/q$ oranı $P$'nin $x$ noktasını $Q$ dağılımına kıyasla ne kadar fazla ya da eksik temsil ettiğini ölçer, $f$ ise $u = 1$ olduğunda sıfırlanan bir ceza atar. $f$ fonksiyonuna *ıraksama fonksiyonu* adını veriyoruz. Literatürün büyük bölümü buna ıraksamanın üreteci der ve aşağıdaki kodumuz da bu fonksiyonları `generators` adlı bir sözlükte saklar. Ancak düz metinde *üreteç* sözcüğünü :numref:`sec_gan_objectives` içinde olduğu gibi örnek üreten ağlar için ayırıyoruz.

<!--en:4541be03-->
Iraksamanın ne zaman sıfıra eşit olduğunu kesinleştirmek için dışbükeyliğin hafif bir güçlendirmesine ihtiyacımız vardır: $(1, 0)$ noktasından geçen bir doğru diğer her yerde $f$ fonksiyonunun kesin altında kalıyorsa, yani bir $c$ eğimi ve tüm $u \neq 1$ değerleri için $f(u) > c\,(u - 1)$ sağlanıyorsa $f$ fonksiyonuna *$1$ noktasında kesin dışbükey* deriz.

<!--en:8e09e209-->
**Önerme (negatif olmama).** *$f(1) = 0$ sağlayan her dışbükey $f$ ve $P \ll Q$ için,*

<!--en:1020c70b-->
*ve $f$ fonksiyonu $1$ noktasında kesin dışbükeyse $D_f(P\|Q) = 0$ olması ancak ve ancak $P = Q$ olduğunda gerçekleşir.*

<!--en:cf32a969-->
**İspat.** Jensen eşitsizliği (:numref:`subsec_mdl-jensen`) her dışbükey $f$ ve $U$ rastgele değişkeni için $\mathbb{E}[f(U)] \geq f(\mathbb{E}[U])$ olduğunu söyler. Bunu $x \sim Q$ ile $U = u(x)$ değişkenine uygulayalım. Her şey tek bir özdeşliğe dayanır: $\mathbb{E}_Q[u] = \sum_x q(x)\, p(x)/q(x) = \sum_x p(x) = 1$ olduğundan yoğunluk oranının $Q$ altındaki ortalaması birdir. Dolayısıyla:

<!--en:b1486db0-->
Eşitlik durumu için $1$ dışında $f$ eğrisinin kesin altında kalan $c\,(u - 1)$ destek doğrusunu alalım. Bu durumda $D_f(P\|Q) \geq \mathbb{E}_Q[c\,(u - 1)] = 0$ olur ve aradaki fark, $u \neq 1$ olan her yerde kesin pozitif olan $f(u) - c\,(u - 1)$ ifadesinin beklentisidir. Bu nedenle $D_f(P\|Q) = 0$ eşitliği $q(x) > 0$ olan her $x$ noktasında $u(x) = 1$ olmasını, yani $P = Q$ eşitliğini zorunlu kılar. $\blacksquare$

<!--en:1950d86f-->
Bu ispata güç veren $\mathbb{E}_Q[u] = 1$ özdeşliğinin tekrar tekrar kullanacağımız ikinci bir pratik sonucu daha vardır: $f$ fonksiyonuna herhangi bir $c\,(u - 1)$ katı eklemek $\mathbb{E}_Q[c\,(u - 1)] = 0$ olduğundan hiçbir ıraksamayı değiştirmez. Örneğin $u \log u$ ve $u \log u - u + 1$ fonksiyonları aynı KL ıraksamasını tanımlar.

<!--en:1c818a77-->
Şimdiye kadar $P \ll Q$ varsaydık, oysa girişteki nokta kütlesi örneğimiz bu koşulu ihlal eder. Bir üretici model de eğitime aynı rejimde, örnekleri ile verinin ayrık bölgeleri işgal ettiği bir durumda başlar; bu yüzden $D_f$ tanımını $q$ içindeki sıfırları ele alacak biçimde genişletmeliyiz. $p(x) = q(x) = 0$ olan sonuçlar hiçbir katkı yapmaz. $p(x) = 0 < q(x)$ olan yerlerde katkı, tanımın halihazırda söylediği gibi doğrudan $q(x)\, f(0)$ değeridir. $q(x) = 0 < p(x)$ olan yerlerde ise oran patlar; bu nedenle katkıyı $q \downarrow 0$ iken $q\, f(p/q)$ ifadesinin limiti olarak tanımlarız. $t = p/q$ dönüşümü bu ifadeyi $p\, f(t)/t$ biçimine sokar ve limiti $f'(\infty) := \lim_{t \to \infty} f(t)/t$ olmak üzere $p(x)\, f'(\infty)$ olur. Dışbükey bir $f$ fonksiyonu için $f(t)/t$ kiriş eğimi ile $f'(t)$ türevi sonsuzda aynı limiti paylaşır; bu da gösterimi açıklar. Gerek $f(0)$ gerekse $f'(\infty)$ değeri $+\infty$ olabilir.

<!--en:9704bf33-->
Şimdi bu kuralı herhangi bir $d \neq 0$ için $\delta_0$ ve $\delta_d$ nokta kütlelerine uygulayalım. $x = 0$ noktasında $q = 0 < p = 1$ ve $x = d$ noktasında $p = 0 < q = 1$ olduğundan şunu elde ederiz:

<!--en:f2fb3d0b-->
Sağ taraftan $d$ değişkeninin yok olduğuna dikkat edin. Bu bize :numref:`tab_mdl-point-mass-table` içeriğinin tek başına gösterdiğinden çok daha güçlü bir gerçeği söyler: *her* f-ıraksaması ayrık destekler üzerinde sabittir. Az farkla kaçıran bir modeli çok uzaktaki bir modelden ayırt edemez; bu nedenle onunla eğitilen bir model destekleri ayıran uzaklıktan sıfır gradyan alır. KL için $f(u) = u \log u$ seçimi $f(0) = 0$ ve $f'(\infty) = \lim_{t \to \infty} \log t = \infty$ vererek :numref:`tab_mdl-point-mass-table` içindeki ilk satırı yeniden üretir. Donup kalan diğer iki satır da ıraksama fonksiyonlarını yazdığımız anda ortaya çıkar.

<!--en:8092dc62-->
### Yaygın Iraksama Fonksiyonları

<!--en:f622d520-->
:numref:`tab_mdl-f-div-generators` içindeki her satır bir $f$ seçimine karşılık gelir ve :numref:`fig_mdl-f-div-generators` bu eğrilerden altısını yan yana çizer. $u = 1$ noktasındaki eğriliği kaydeden $f''(1)$ sütunu bir sonraki alt bölümde merkezi bir rol oynayacaktır.

<!--en:707a8742-->
:Yaygın ıraksama fonksiyonları. Her satır bir ıraksamanın $f$ fonksiyonunu, $u = 1$ noktasındaki eğriliğini, ıraksamanın simetrik olup olmadığını ve kendisinin (veya karekökünün) bir metrik olup olmadığını verir.

<!--en:8c37f10f-->
| Iraksama | $f(u)$ | $f''(1)$ | Simetrik mi? | Metrik mi? |

<!--en:efbacb76-->
| ileri Kullback-Leibler | $u \log u$ | $1$ | hayır | hayır |

<!--en:e6d7146a-->
| ters KL | $-\log u$ | $1$ | hayır | hayır |

<!--en:e24bc821-->
| Pearson $\chi^2$ | $(u - 1)^2$ | $2$ | hayır | hayır |

<!--en:7ec89116-->
| karesel Hellinger $d_{\mathrm{H}}^2$ | $(\sqrt{u} - 1)^2$ | $\tfrac12$ | evet | $d_{\mathrm{H}}$ bir metriktir |

<!--en:359cffef-->
| toplam değişim | $\tfrac{1}{2}\lvert u - 1 \rvert$ | yok (köşe) | evet | evet |

<!--en:10b5f4f5-->
| Jensen-Shannon | $\tfrac{u}{2} \log u - \tfrac{u+1}{2} \log \tfrac{u+1}{2}$ | $\tfrac14$ | evet | $\sqrt{\textrm{JS}}$ bir metriktir |

<!--en:d71b73d7-->
| $\alpha$-ıraksaması ($\alpha \neq 0, 1$) | $\dfrac{u^\alpha-\alpha u+\alpha-1}{\alpha(\alpha-1)}$ | $1$ | yalnızca $\alpha = \tfrac{1}{2}$ için | $\alpha = \tfrac{1}{2}$ için karekökü |

<!--en:a5fe3676-->
![Altı ıraksama fonksiyonu; düzgün eğriler kendi ıraksamalarını değiştirmeden $u=1$ noktasında sıfıra teğet değecek biçimde $f'(1)(u-1)$ kadar kaydırılmıştır. $u=1$ yakınında düzgün eğriler tabloda listelenen $1, 1, 2, \tfrac12, \tfrac14$ eğriliklerine sahip parabollerken, toplam değişim keskin bir köşeye sahiptir. $u=1$ noktasından uzaklaştıkça uyuşmazlığı çok farklı biçimlerde cezalandırırlar: ters KL $u \to 0$ iken patlar, KL ve $\chi^2$ süper doğrusal büyür, toplam değişim ise doğrusal büyür.](../img/mdl-it-f-div-generators.svg)

<!--en:46af4513-->
**Ters KL**, $\mathbb{E}_Q[-\log(p/q)] = \mathbb{E}_Q[\log(q/p)] = D_{\textrm{KL}}(Q\|P)$ olduğundan $f(u) = -\log u$ fonksiyonunu kullanır. Dolayısıyla KL argümanlarının yerini değiştirmek yalnızca başka bir $f$ seçimidir ve her iki yön aynı tabloda yan yana yer alır. Alıştırma :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl` (a) şıkkı herhangi bir f-ıraksamasının argümanlarını yer değiştirmenin genel tarifini verir.

<!--en:9dedb414-->
**Toplam değişim**, $\sum_x q(x)\, \tfrac12 |p(x)/q(x) - 1| = \tfrac{1}{2}\sum_x |p(x) - q(x)|$ biçimine sadeleşen $f(u) = \tfrac{1}{2}|u - 1|$ fonksiyonunu kullanır. Bunu $\textrm{TV}(P, Q)$ olarak yazarız. Olasılık vektörleri arasındaki $\ell_1$ uzaklığının yarısıdır; örnek çiftimiz üzerinde $\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.4$ değerini alır. Bu sayının $P$ ile $Q$ dağılımlarını ayırt etmek açısından ne anlama geldiğini :numref:`sec_mdl-tv-pinsker` içinde açacağız. Nokta kütleleri üzerinde ıraksama fonksiyonu $f(0) + f'(\infty) = \tfrac12 + \tfrac12 = 1$ vererek :numref:`tab_mdl-point-mass-table` içindeki üçüncü satırı açıklar.

<!--en:223f7b9d-->
**Pearson $\chi^2$ ıraksaması**, $f(u) = (u - 1)^2$ parabolünü kullanarak $\chi^2(P\|Q) = \sum_x q(x)\,\big(p(x)/q(x) - 1\big)^2
= \sum_x (p(x) - q(x))^2 / q(x)$ ifadesini verir. Örnek çift üzerinde $0.16/0.2 + 0.04/0.5 + 0.04/0.3 = 1.0133$ değerini alır. $Q$ olasılığının küçük olduğu yerlerde uyuşmazlığın ne kadar ağır cezalandırıldığına dikkat edin: $q = 0.2$ olan ilk sonuç tek başına toplamın $0.8$ kadarını oluşturur.

<!--en:1f5b448a-->
**Jensen-Shannon ıraksaması** :cite:`Lin.1991`, her iki dağılımı kendi eşit karışımları olan $M = \tfrac{1}{2}(P + Q)$ (kütle fonksiyonu $m$) ile karşılaştırarak KL'yi simetrikleştirir:

<!--en:29f6f94c-->
$M$ karışımı $P$ veya $Q$ dağılımlarından herhangi birinin kütle koyduğu her yere kütle koyduğundan $p/m$ ve $q/m$ oranları asla patlayamaz: $p/m = 2p/(p + q) \leq 2$ olduğundan her KL terimi en fazla $\log 2$ değerini alır. Dolayısıyla JS simetrik ve sınırlıdır, $0 \leq \textrm{JS}(P, Q) \leq \log 2$ sağlar ve $\log 2$ tavanına yalnızca $P$ ile $Q$ ayrık desteklere sahip olduğunda ($p > 0$ olan her yerde $p/m = 2$ iken) ulaşır. Dikkat çekici biçimde karekökü gerçek bir metriktir :cite:`Endres.Schindelin.2003`. :eqref:`eq_mdl-js-def` ifadesini $u$ oranı cinsinden yazmak tablodaki ıraksama fonksiyonunu verir (Alıştırma :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl` (c) şıkkı) ve bu fonksiyon $f(0) = f'(\infty) = \tfrac12 \log 2$ sağlar. Toplamları :numref:`tab_mdl-point-mass-table` içindeki ikinci satır olan $\log 2$ değeridir. Tek bir $D_f(\delta_0\|\delta_d) = f(0) + f'(\infty)$ özdeşliğimiz böylece donup kalan üç satırın tamamını açıklamış oldu.

<!--en:c956e313-->
**Karesel Hellinger ıraksaması** $d_{\mathrm{H}}^2(P, Q) = \sum_x \big(\sqrt{p(x)} - \sqrt{q(x)}\big)^2$ ile tanımlanır. Karekökü olan $d_{\mathrm{H}}$ yalnızca $\sqrt{p}$ ve $\sqrt{q}$ vektörleri arasındaki Öklid uzaklığıdır; bu da $d_{\mathrm{H}}$ büyüklüğünü doğrudan bir metrik yapar (Alıştırma :exref:`ex_mdl-divergences-distances-prove-that-total-variation` (b) şıkkı).

<!--en:b34e944d-->
Tablonun son satırı, ailenin içindeki sürekli bir alt aile olan ve aşağıdaki fonksiyonla üretilen **$\alpha$-ıraksamalarıdır** :cite:`Amari.2016`:

<!--en:f2e99370-->
Her $\alpha \neq 0, 1$ için bu fonksiyon $f_\alpha(1) = 0$ ve $f_\alpha''(1) = 1$ eğriliğiyle dışbükeydir. $\alpha \to 1$ iken $u\log u - u + 1$ fonksiyonuna, $\alpha \to 0$ iken ise $-\log u + u - 1$ fonksiyonuna yaklaşır. $u - 1$ teriminin bir katını eklemek hiçbir ıraksamayı değiştirmediğinden bu iki limit ileri ve ters KL ıraksamalarını geri kazandırır. Tam ortalarında, $\alpha = \tfrac12$ değerinde $2(\sqrt{u} - 1)^2$ (karesel Hellinger'in iki katı), $\alpha = 2$ değerinde ise $\chi^2$ ıraksamasının yarısı elde edilir. Böylece tek bir $\alpha$ parametresi ters KL'den başlayıp Hellinger ve ileri KL üzerinden $\chi^2$ ıraksamasına kadar düzgün biçimde aradeğerleme yapar (Alıştırma :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl` (d) şıkkı bu aileyi Rényi ıraksamasına bağlar).

<!--en:1a4a0959-->
İlk altı satırı örnek çiftimiz üzerinde her iki argüman sırasıyla değerlendirelim. KL satırı :numref:`sec_mdl-information_theory` ile eşleşecek biçimde $0.396$ ve $0.365$ nat yazdırmalı, TV ve $\chi^2(P\|Q)$ ise yukarıdaki el hesaplarıyla örtüşmelidir.

<!--en:c4634e5f-->
Beklendiği gibi KL satırı asimetriktir ve ters KL satırı yalnızca sütunları yer değiştirmiş KL satırıdır. $\chi^2$ satırı da asimetriktir ($0.8000$ karşısında $1.0133$). Buna karşılık karesel Hellinger ($0.1862$), TV ($0.4$) ve JS simetriktir; JS $0.0911$ nat değeriyle $\log 2 \approx 0.693$ tavanının oldukça altında oturur. Altı ıraksama aynı dağılım çiftine bakmış ve $0.09$ ile $1.01$ arasında bir mertebe genişliğine yayılan değerler döndürmüştür. Yine de KL'yi $2$ ile, karesel Hellinger'i $4$ ile ve JS'yi $8$ ile çarparsak yeniden ölçeklenen bu üç değer $0.79$, $0.74$ ve $0.73$ olur. Yoğunluk oranının birbirinden epey farklı üç fonksiyonu neden neredeyse uzlaşır ve $2$, $4$, $8$ çarpanları nereden gelmiştir?

<!--en:148febe2-->
### Yerel Karesel Yaklaşıklık

<!--en:8e6b00c9-->
:numref:`fig_mdl-f-div-generators` içindeki eğriler $u = 1$ noktasından uzakta çok farklı davranır. Ancak $u = 1$ yakınında sabit bir çarpan farkıyla tek bir fonksiyona çökerler ki bu belki de tüm ailenin en şaşırtıcı özelliğidir. Bu bölümün ilerleyen hiçbir kısmı bu alt bölüme dayanmadığından ilk okumada atlayabilirsiniz.

<!--en:fe3da86a-->
Doğrusal bir $c\,(u - 1)$ terimi eklemek hiçbir ıraksamayı değiştirmediğinden ne $f(1) = 0$ değeri ne de $f'(1)$ eğimi $D_f$ büyüklüğünü etkiler. Bir düzgün ıraksama fonksiyonunu diğerinden ayıran ilk özellik onun $f''(1)$ eğriliğidir. $u = 1$ yakınında her düzgün $f$ eğrisi $\tfrac12 f''(1)(u - 1)^2$ parabolüne benzer ve $(u - 1)^2$ ifadesinin $Q$ altındaki beklentisi $\mathbb{E}_Q[(u - 1)^2] = \sum_x (p(x) - q(x))^2/q(x)$ olan $\chi^2$ ıraksamasından başkası değildir. Yoğunluk oranının $1$ değerinden ne kadar saptığını $r = \max_x |u(x) - 1|$ ile ölçelim.

<!--en:ac01e00d-->
**Önerme (yerel karesel yaklaşıklık).** *$P \ll Q$ ve $0 < r < 1$ olsun; $f$ fonksiyonu $[1 - r, 1 + r]$ üzerinde üç kez türevlenebilir olup orada $|f'''| \leq B$ sağlasın ve $q(x) > 0$ olan her $x$ için $|u(x) - 1| \leq r$ geçerli olsun. Bu durumda:*

<!--en:232b9793-->
**İspat.** $f(1) = 0$ olduğundan kalan terimli Taylor teoremi $|R(u)| \leq B |u - 1|^3 / 6$ olmak üzere $f(u) = f'(1)(u - 1) + \tfrac12 f''(1)(u - 1)^2 + R(u)$ açılımını verir. Terim terim $\mathbb{E}_Q$ beklentisini alalım. $\mathbb{E}_Q[u - 1] = 0$ olduğu için doğrusal terim yok olur ve bir $f$ ile diğeri arasındaki tek birinci mertebe farkı ortadan kaldırır. Karesel terim $\tfrac12 f''(1)\, \chi^2(P\|Q)$ biçimini alır, kalan terim ise $\mathbb{E}_Q|R| \leq \tfrac{B}{6}\,\mathbb{E}_Q|u - 1|^3 \leq \tfrac{B r}{6}\, \mathbb{E}_Q(u - 1)^2 = \tfrac{B r}{6}\,\chi^2$ eşitsizliğini sağlar. $\blacksquare$

<!--en:a96be2ff-->
Kısacası $r$ ile orantılı bir bağıl hatayla $D_f \approx \tfrac12 f''(1)\, \chi^2$ geçerlidir: $P$ dağılımı $Q$ dağılımına yakın olduğu her durumda tüm düzgün f-ıraksamaları birbirinin skaler katlarıdır. KL, karesel Hellinger ve JS için uyguladığımız $2$, $4$ ve $8$ çarpanları yalnızca $2/f''(1)$ değeridir ve her üç çarpımın yaklaşıkladığı hedef $\chi^2(P\|Q) = 1.013$ büyüklüğüdür. Örnek çiftimiz üzerinde hala yaklaşık dörtte bir oranında kısa düşmeleri hiç şaşırtıcı değildir: en büyük oran $3$ olduğundan $r = 2$ çıkar ve önermenin $r < 1$ hipotezinin dışında kalır. Karesel yaklaşıklığın nasıl sıkılaştığını izlemek için $P$ dağılımını $P_t = Q + t\,(P - Q)$ doğru parçası boyunca $Q$ dağılımına doğru kaydıralım. Bu işlem her $u - 1$ farkını $t$ ile ölçekleyerek $r = 2t$ verir. Dört düzgün ıraksama için $t$ ile orantılı bir hızla $1$ değerine yakınsaması gereken $D_f(P_t\|Q) / \big(\tfrac12 f''(1)\, \chi^2(P_t\|Q)\big)$ oranını yazdırıyoruz.

<!--en:01412936-->
$t = 0.5$ değerinde dört ıraksama kendi karesel yaklaşıklıklarının kabaca $75\%$ ile $85\%$ aralığında oturur; $t = 0.1$ olduğunda $91\%$ sınırını, $t = 0.01$ olduğunda ise $99\%$ sınırını aşarlar. Son iki satır arasında $t$ on kat düşerken her bir açık da neredeyse on kat küçülerek önermedeki doğrusal $r$ çarpanıyla eşleşir. Sınırın kendisi ihtiyatlıdır: $t = 0.1$ noktasında KL için $r = 0.2$ ve $|f'''(u)| = 1/u^2 \leq 1/0.8^2$ olur; bu da yaklaşık $10\%$ bağıl hataya izin verirken gerçek fark yalnızca $4\%$ düzeyindedir. Optimizasyon açısından çıkarılacak ders pratiktir: düzgün f-ıraksamaları yalnızca birbirinden uzak dağılımlarda, yani eğitimin başlarında model veriden hala uzakken anlamlı biçimde ayrışır.

<!--en:76c088bc-->
Parametrik bir ailenin içinde bu ortak yerel karesel yapıyı :numref:`sec_mdl-maximum_likelihood` içindeki $\mathbf{I}(\boldsymbol{\theta}) = \mathbb{E}\big[\nabla_{\boldsymbol{\theta}}
\log q_{\boldsymbol{\theta}}\, \nabla_{\boldsymbol{\theta}} \log
q_{\boldsymbol{\theta}}^\top\big]$ Fisher bilgi matrisi yönetir. Küçük bir $\mathbf{h}$ parametre adımı için $q_{\boldsymbol{\theta} + \mathbf{h}}$ yoğunluğunun $q_{\boldsymbol{\theta}}$ yoğunluğuna oranı $u \approx 1 + \mathbf{h}^\top \nabla_{\boldsymbol{\theta}} \log q_{\boldsymbol{\theta}}$ biçiminde açılır. Dolayısıyla $\chi^2(q_{\boldsymbol{\theta} + \mathbf{h}}\| q_{\boldsymbol{\theta}}) =
\mathbb{E}[(u - 1)^2] \approx \mathbf{h}^\top \mathbf{I}(\boldsymbol{\theta})\,
\mathbf{h}$ olur ve her düzgün $D_f$ ıraksaması $\mathbf{h} = \mathbf{0}$ noktasında $f''(1)\, \mathbf{I}(\boldsymbol{\theta})$ Hesse matrisine sahiptir. :numref:`sec_mdl-adaptive-stochastic-methods` içindeki doğal gradyan çoğunlukla KL ıraksamasıyla motive edilse de herhangi bir düzgün f-ıraksaması altında aynı güncellemeyi verir. Tablomuzdaki tek istisna toplam değişimdir: ıraksama fonksiyonu $u = 1$ noktasında bir köşeye sahiptir ve orada ikinci türevi yoktur; Alıştırma :exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases` (b) şıkkı bunun $P$ dağılımı $Q$ dağılımına yaklaşırken davranışı nasıl değiştirdiğini inceler.

<!--en:6e2603a2-->
## İleri ve Ters KL

<!--en:51e4536b-->
Bu kitaptaki modellerin çoğunun arkasındaki eğitim ölçütü olan maksimum olabilirlik, ilk argümanda verinin yer aldığı KL ıraksamasını en küçükler. Değişimsel çıkarım ise ilk argümanda modelin yer aldığı KL ıraksamasını en küçükler. Her iki sıralama da :numref:`tab_mdl-f-div-generators` içinde ayrı satırlar olarak yer alır ve (yoğunluğu $q_{\boldsymbol{\theta}}$ olan) bir $Q_{\boldsymbol{\theta}}$ modelini model ailesinin dışında kalan bir $P$ hedefine uydurduğumuzda modeli birbirine zıt yönlere iterler:

<!--en:08c69487-->
* **İleri KL**, $D_{\textrm{KL}}(P \,\|\, Q_{\boldsymbol{\theta}}) = \mathbb{E}_P[\log(p/q_{\boldsymbol{\theta}})]$, beklentisini *gerçek dağılım* üzerinden alır. $p(x) > 0$ olan bir noktada $q_{\boldsymbol{\theta}}(x) \to 0$ olduğunda ıraksama sonsuza patlar. Bu nedenle ileri KL *sıfırdan kaçınandır* ya da *mod kapsayıcıdır*: model, $P$'nin hiç uğramadığı boş bölgelere kütle taşırmak zorunda kalsa bile verinin her modunu, yani $p$ yoğunluğunun yoğunlaştığı her bölgeyi kapsayacak biçimde yayılmak zorundadır.

<!--en:00b76e57-->
* **Ters KL**, $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \,\|\, P) = \mathbb{E}_{Q_{\boldsymbol{\theta}}}[\log(q_{\boldsymbol{\theta}}/p)]$, beklentisini *model* üzerinden alır. Burada model gerçek dağılımın hiç kütlesi olmadığı yerlere kütle koyduğunda ağır biçimde cezalandırılırken, modelin görmezden geldiği herhangi bir mod amaç fonksiyonuna hiçbir katkı yapmaz. Bu nedenle ters KL *sıfıra zorlayandır* ya da *mod arayıcıdır*: model, hedefin iyi açıklayabildiği kısmına kilitlenir.

<!--en:32b740e5-->
Uygulamada yön seçimi çoğunlukla fiilen neyi hesaplayabildiğimizle belirlenir. İleri KL, $P$'den örneklemler ve modelin yoğunluğunu gerektirir; onu en küçüklemek doğrudan maksimum olabilirliktir: :numref:`subsec_mdl-nll-crossentropy` ortalama negatif log-olabilirliğin deneysel dağılımdan modele doğru çapraz entropiye eşit olduğunu ve bunun da ileri KL'den yalnızca $\boldsymbol{\theta}$ parametresinden bağımsız bir sabit kadar ayrıldığını gösterir. Ters KL ise modelden örneklemler ve hedefin yoğunluğunu gerektirir ve hedef yoğunluk yalnızca bir normalleştirme sabitine kadar bilindiğinde bile çalışır. Değişimsel çıkarım (:numref:`sec_mdl-latent-em-elbo`) tam bu çerçevede yer alır: $P$ hedefi hesaplanması zor bir normalleştirme sabitine sahip bir sonsal dağılımdır, bu yüzden hesaplanabilir $Q_{\boldsymbol{\theta}}$ yaklaşıklıkları üzerinde $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}}\|P)$ değerini en küçükler.

<!--en:386d2ddd-->
Buna karşılık her iki tarafta da hem örneklemler hem yoğunluklar mevcut olduğunda yön seçimi gerçek bir tasarım kararına dönüşür. Bir öğretmenden damıtılan bir öğrenci ağı [(:numref:`sec_lm_distillation`)]{.content-visible when-profile="staging"}, öğretmen ilk argümanda olduğunda öğretmenin söyleyebileceği her şeyi kapsayacak biçimde genişlerken, öğrenci ilk argümanda olduğunda öğretmenin en olası çıktılarına yoğunlaşır. Benzer biçimde :numref:`sec_regularized` içindeki KL cezası öğrenilen politikayı ilk sıraya koyarak onu referans politikanın hiç seçmediği eylemlerden uzak tutar.

<!--en:96ffbb83-->
Model ailesi $P$ dağılımını içeriyorsa her iki yön de $P$'yi geri kazandırır. Yolları model *yanlış belirtilmiş* olduğunda ayrılır ve bunun en berrak örneği iki modlu bir karışıma tek bir Gauss dağılımı uydurmaktır. İleri KL için optimizasyon çalıştırmaya bile gerek yoktur. İleri KL bir sabit eksi $\mathbb{E}_P[\log q(X)]$ değerine eşit olduğundan, en küçükleyicisi deneysel dağılımın yerini $P$'nin aldığı maksimum olabilirlik Gauss dağılımıdır ve üstel bir ailede maksimum olabilirlik beklenen yeterli istatistikleri eşleştirir (:numref:`subsec_mdl-moment-matching`): varyans sonlu olmak kaydıyla $\mu^* = \mathbb{E}_P[X]$ ve $(\sigma^*)^2 = \textrm{Var}_P(X)$ elde edilir. Ters KL'nin böyle kapalı formlu bir çözümü yoktur ve her modun yakınında ayrı bir yerel minimumu bulunabilir.

<!--en:1fdc9c50-->
İki modlu $P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$ karışımı için ileri KL uyumunu önceden öngörebiliriz. Ortalaması $0.7(-2) + 0.3(2) = -0.8$ değeridir. Varyansı ise bileşen içi varyans ile bileşenler arası varyansın toplamıdır; $w_1$, $w_2$ ağırlıkları ve aralarında $\Delta$ farkı bulunan ortalamalar için bileşenler arası terim $w_1 w_2 \Delta^2$ olduğundan $0.36 + 0.7 \cdot 0.3 \cdot 4^2 = 3.72$ bulunur. Ters KL uyumu için bir ızgara üzerinde sayısal integrasyonla her KL değerini hesaplayarak iki farklı başlangıç noktasından, bir kez orijinden ve bir kez küçük modun yakınından $\boldsymbol{\theta} = (\mu, \log\sigma)$ üzerinde türevsiz bir optimize edici çalıştırıyoruz. Bir sonraki hücre her uyum için ortalamayı, standart sapmayı ve her iki ıraksamayı raporlar.

<!--en:29f0588e-->
İleri KL uyumu hesabımızla eşleşir: $\mu = -0.800$ ve $\sigma = 1.929 \approx \sqrt{3.72}$. Her iki modun üzerine örtülmüş geniş bir çan eğrisidir ve aralarındaki $P$'nin neredeyse hiç kütlesi olmayan vadiye kayda değer miktarda kütle yerleştirir. İlk ters KL uyumu $\mu = -1.998$, $\sigma = 0.603$ noktasına yerleşir: baskın bileşeni sıkıca sarar ve küçük bileşen üzerinde neredeyse hiç kütle bırakmaz. $0.356$ nat olan ters KL değeri, $70\%$ ağırlıklı bileşeni sanki tüm dağılımmış gibi ele almanın maliyeti olan $\log(1/0.7) \approx 0.357$ sayısına çok yakındır. Küçük modun yakınından başlatıldığında ise optimize edici $\log(1/0.3) \approx 1.204$ değerine yakın olan $1.202$ nat ters KL ile $\mu = +1.995$ noktasına oturur. Dolayısıyla bir değişimsel yaklaşıklığın hangi modu yakalayacağı ilklemesine bağlıdır.

<!--en:25fee1af-->
Ters KL model altında ortalama aldığından modelin uğramadığı hiçbir mod denetlenmez. Amaç fonksiyonu yalnızca seçilen modun $1$ yerine $0.7$ (veya $0.3$) ağırlık taşıdığını fark eder. Değişimsel sonsal dağılımların belirsizliği olduğundan düşük tahmin etmesinin ünlü nedeni budur: burada hedef dağılımın standart sapması $1.93$ iken ters KL uyumunun standart sapması $0.60$ düzeyindedir.

<!--en:9a119b4c-->
Son iki sütun iki ölçütün aynı model üzerinde ne kadar keskin biçimde ters düştüğünü vurgular. Maksimum olabilirlik ölçütü olan ileri KL, baskın mod uyumunu $5.98$ natla (geniş uyumun $0.558$ nat değerinin on katından fazlasıyla), küçük mod uyumunu ise $14.5$ natla cezalandırır. Her iki durumda da dışarıda bırakılan mod model ortalamasından altı standart sapmadan daha uzakta, $\log q$ değerinin son derece negatif olduğu bölgede kalır (Alıştırma :exref:`ex_mdl-divergences-distances-mode-dropping` (c) şıkkı). Ters KL ise ilk iki uyumu tam ters sırada, $1.27$ karşısında $0.356$ nat ile sıralar: onun affedemediği şey geniş uyumun modlar arasındaki boş vadiye bıraktığı kütledir.

<!--en:c75a036a-->
Sıfıra giden yoğunluklara ilişkin sınır kurallarımız bu karşıtlığı limit durumunda yakalar. İleri KL için $f(u) = u \log u$ fonksiyonu $f'(\infty) = \infty$ sağlar; yani $P$'nin pozitif kütlesi olan yere sıfır model kütlesi koymanın maliyeti sonsuzdur, buna karşılık $f(0) = 0$ olması $P$'nin hiç kütlesi olmayan yere model kütlesi koymanın hiçbir sınır terimi eklemediği anlamına gelir. Ters KL olan $f(u) = -\log u$ için bu iki değer yer değiştirir.

<!--en:e09bb560-->
## Toplam Değişim, Pinsker Eşitsizliği ve Veri İşleme

<!--en:0dfac395-->
Bir ıraksamanın $0.4$ değerine eşit olduğunu bilmek, bu sayının gerçekte neyi garanti ettiğini öğrenene kadar tek başına çok az şey söyler. Toplam değişim için işlemsel anlam bütünüyle şeffaftır ve Pinsker eşitsizliği bu anlamın büyük bölümünü KL ıraksamasına aktarır.

<!--en:30ace03e-->
### Toplam Değişim

<!--en:5a0b84ce-->
$\tfrac12|u - 1|$ ıraksama fonksiyonu :numref:`tab_mdl-f-div-generators` içindeki en yalın elemandır: yalnızca oranın $1$ sayısına olan mutlak uzaklığını cezalandırır. Ürettiği ıraksama, yani $p$ ile $q$ arasındaki $\ell_1$ uzaklığının yarısı, sayıyı anında yorumlanabilir kılan eşdeğer ikinci bir yazılışa sahiptir. Toplam değişim, herhangi bir $A$ olayına $P$ ve $Q$ dağılımlarının atadığı olasılıklar arasındaki en büyük farktır:

<!--en:b10f82d3-->
$\textrm{TV}(P, Q) = 0.03$ ise hiçbir olay iki dağılımı birbirinden üç yüzde puandan fazla ayıramaz. Supremuma, $P$'nin $Q$ karşısında tercih ettiği sonuçlardan oluşan $A^\star = \{x : p(x) > q(x)\}$ olayında ulaşılır. Bunu doğrulamak için herhangi bir $A$ olayı seçelim. $A$ kümesinden $A^\star$ kümesine geçmek yalnızca negatif olmayan terimler ekleyip pozitif olmayanları çıkardığından $P(A) - Q(A) = \sum_{x \in A} (p(x) - q(x)) \leq \sum_{x \in A^\star} (p(x) - q(x))$ olur. $\sum_x (p(x) - q(x)) = 0$ olduğundan $p - q$ farkının pozitif ve negatif kısımları eşit toplam büyüklüğe sahiptir; böylece sağ taraf $\tfrac12 \sum_x |p(x) - q(x)|$ değerine eşit çıkar ve aynı sınır $Q(A) - P(A)$ için de geçerlidir.

<!--en:acf01501-->
Örnek çiftimiz üzerinde $A^\star$ yalnızca ilk sonuçtan oluşur ve daha önce bulduğumuz gibi $\textrm{TV} = 0.6 - 0.2 = 0.4$ verir. :numref:`fig_mdl-tv-area` iki sürekli yoğunluk için aynı geometriyi gösterir. Toplam değişim aynı zamanda gerçek bir metriktir: her iki biçim de açıkça simetriktir ve üçgen eşitsizliği doğrudan $\ell_1$ formülünden çıkar (Alıştırma :exref:`ex_mdl-divergences-distances-prove-that-total-variation` (a) şıkkı).

<!--en:69f00d14-->
![Eşit varyanslı iki yoğunluk ve uzlaşmadıkları bölgeler. $p > q$ lobu ile $q > p$ lobu eşit alana sahiptir ve bu ortak alan toplam değişim uzaklığıdır. Supremuma ulaşan olay $A^\star = \{p > q\}$, burada kesişim noktasının solundaki yarı doğrudur: orada $P$, diğer yerlerde $Q$ tahmininde bulunmak optimal tek örneklemli testtir.](../img/mdl-it-tv-area.svg)

<!--en:1bf64935-->
Supremum biçimi toplam değişime somut bir istatistiksel anlam kazandırır. Bir sınayıcıya eşit $\tfrac12$ olasılıkla $P$'den ya da $Q$ dağılımından çekilmiş tek bir örnek verdiğimizi ve onu hangi dağılımın ürettiğini sorduğumuzu düşünün. Herhangi bir deterministik test, örnek bir $A$ bölgesine düştüğünde "$P$", aksi halde "$Q$" yanıtını verir ve şu olasılıkla başarılı olur:

<!--en:64ad1ff1-->
eşitlik $A = A^\star$ seçiminde sağlanır. Her test bir $A$ bölgesi için bu biçimi alır (rastgeleleştirilmiş bir test yalnızca deterministik testlerin ortalamasını alır ve daha iyisini yapamaz), dolayısıyla optimal sınayıcı bile adil bir yazı-tura atışını en fazla $\textrm{TV}/2$ kadar geçebilir. Örnek çiftimiz üzerinde optimal test ilk sonuçta "$P$" yanıtını verir ve zamanın $70\%$ kadarında haklı çıkar. Gerek bir GAN modelinin (gerçek veriyi üretilmiş örneklerden ayırmaya çalışan) ayırt edicisi gerekse makine üretimi metin algılayıcısı bu türden sınayıcılardır ve toplam değişim, tek bir örnekten her ikisinin de ne kadar doğru olabileceğine kesin bir tavan koyar.

<!--en:59b67f66-->
### Pinsker Eşitsizliği

<!--en:ea79c1e6-->
Toplam değişim her istatistiksel testi sınırlarken, sinir ağı kayıpları log-olasılıklardan kurulduğu için pratikte genellikle hesaplayabildiğimiz veya denetleyebildiğimiz büyüklük KL ıraksamasıdır. Pinsker eşitsizliği ikisi arasında köprü kurar: küçük bir KL ıraksaması hiçbir testin $P$ ile $Q$ dağılımlarını güvenilir biçimde ayırt edemeyeceğini belgeler. :numref:`sec_ppo` içindeki politika güven bölgeleri bunun klasik bir örneğidir: monoton iyileşme güvencesi toplam değişim cinsinden ispatlanır, ama KL üzerindeki bir sınır aracılığıyla uygulanır.

<!--en:dd4919eb-->
**Önerme (Pinsker eşitsizliği).** :cite:`Pinsker.1964,Csiszar.1967` *Sonlu veya sayılabilir bir küme üzerindeki $P$ ve $Q$ dağılımları için,*

<!--en:660dbf0f-->
**İspat.** *Adım 1: iki sonuç.* Tura olasılığı $a$ olan bir parayı $\textrm{Ber}(a)$ ile yazalım. $a \in [0, 1]$ ve $b \in (0, 1)$ için $D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = a \log\frac{a}{b} + (1-a) \log\frac{1-a}{1-b}$ ve $\textrm{TV}(\textrm{Ber}(a), \textrm{Ber}(b)) = |a - b|$ eşitliklerine sahibiz. Dolayısıyla $\rho(a) = D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) - 2(a - b)^2$ fonksiyonunun negatif olmadığını göstermemiz gerekir. $b$ değerini sabitleyelim. Açıkça $\rho(b) = 0$ olur, birinci türev olan $\rho'(a) = \log\frac{a}{b} - \log\frac{1-a}{1-b} - 4(a - b)$ de $a = b$ noktasında sıfırlanır ve $0 < a < 1$ için ikinci türev şöyledir:

<!--en:b1a61d77-->
çünkü $a(1-a) \leq \tfrac{1}{4}$ sağlanır. $a = b$ noktasında hem değeri hem eğimi sıfır olan dışbükey bir fonksiyon $(0, 1)$ üzerinde her yerde ve ($0 \log 0 = 0$ uzlaşımıyla) süreklilik gereği $a = 0$ ile $a = 1$ uç noktalarında da negatif değildir. $b$ değeri $0$ veya $1$ ise $a = b$ olmadıkça KL ıraksaması sonsuzdur, dolayısıyla eşitsizlik kendiliğinden sağlanır.

<!--en:c929925d-->
*Adım 2: iki sonuca indirgeme.* $A^\star = \{p > q\}$ olsun ve $\textrm{TV}(P, Q) = a - b$ olacak biçimde $a = P(A^\star)$ ile $b = Q(A^\star)$ tanımlayalım. $A^\star$ içindeki tüm sonuçları tek bir kutuda ve $A^\star$ dışındaki tüm sonuçları ikinci bir kutuda birleştirerek uzayı kabalaştırmak KL ıraksamasını yalnızca *azaltabilir*. Bu sonuç log-toplam eşitsizliğinden çıkar: negatif olmayan $v_i$ ve $w_i$ sayıları için,

<!--en:08b6b7ed-->
ki bu da $t \mapsto t\log t$ fonksiyonuna bir kez Jensen eşitsizliği uygulamaktan ibarettir. Eşitsizliği $A^\star$ kümesine ve tümleyenine ayrı ayrı uygulamak şu bağıntıyı verir:

<!--en:a186e1e1-->
bu ifade düzenlendiğinde :eqref:`eq_mdl-pinsker` elde edilir. $\blacksquare$

<!--en:2e33030b-->
Örnek çiftimiz üzerinde Pinsker eşitsizliği $0.4 \leq \sqrt{0.396/2} = 0.445$ biçimini alır ve Adım 2'yi elle izleyebiliriz. İkinci ve üçüncü sonuçları birleştirmek çifti $(0.6, 0.4)$ ve $(0.2, 0.8)$ gibi iki paraya indirger. TV uzaklıkları $0.4$ olarak kalır, KL ıraksamaları $0.396$ değerinden $0.6 \log 3 + 0.4 \log \tfrac12 = 0.382$ nata düşer ve Adım 1 bunu alttan $2\,(0.4)^2 = 0.32$ ile sınırlar.

<!--en:9306d0fc-->
Tura olasılığı $0.6$ olan bir para adil bir parayla karşılaştırıldığında KL değeri $0.6 \log 1.2 + 0.4 \log 0.8 = 0.0201$ nat iken $2\,(0.1)^2 = 0.02$ olur: birbirine neredeyse eşit paralar için Pinsker eşitsizliği neredeyse sıkıdır. Ancak kritik bir nokta olarak işe yarar bir ters yönlü eşitsizlik yoktur. Tek bir nadir sonuca $q = 0$ atayan bir modelin TV uzaklığı çok küçük olsa bile KL ıraksaması sonsuzdur. İyi ayrılmış dağılımlarda ise TV hiçbir zaman $1$ değerini aşamadığı için sınır bilgi vermez hale gelir: aralarında $50$ fark bulunan birim varyanslı iki Gauss dağılımı için $\textrm{TV} \approx 1$ iken :eqref:`eq_mdl-dd-gaussian-kl` formülü KL $= 50^2/2 = 1250$ nat verir.

<!--en:01d859ab-->
Tipik dağılımlar üzerinde Pinsker sınırı ne kadar sıkıdır ve $\tfrac12$ sabiti iyileştirilebilir mi? İlk soruyu sınamak için beş sonuçlu simpleksten tekdüze biçimde $10{,}000$ rastgele dağılım çifti örnekliyoruz. İkinci soruyu sınamak için iki parayı $a = b = \tfrac12$ noktasında birbirine yaklaştırıyoruz: Adım 1 orada ikinci mertebeye kadar hiçbir şey kaybetmediğinden $\textrm{TV}/\sqrt{\textrm{KL}/2}$ oranı $1$ değerine kadar tırmanmalıdır.

<!--en:22062bea-->
Saçılım grafiğindeki her nokta $\sqrt{\textrm{KL}/2}$ eğrisinin altında kalır. Ortanca çift sınırın $0.8$ katı yakınında oturur ve $10{,}000$ rastgele çiftten en sıkı olanı $1$ değerine yüzde birkaç mesafeye kadar yaklaşır. $\textrm{KL} > 2$ olduğunda eğri $1$ üzerine çıkar ve sınır bilgi vermez olur. Neredeyse adil paralarda oran sırasıyla $0.9899$, $0.9999$ ve $0.999999$ değerlerinden geçerek tırmanır ve $\tfrac{1}{2}$ sabitinin daha fazla sıkılaştırılamayacağını doğrular (Alıştırma :exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases` (c) şıkkı). Pinsker'in özgün ispatında daha zayıf bir sabit vardı; keskin $\tfrac{1}{2}$ çarpanı :citet:`Csiszar.1967` çalışmasına ve bağımsız olarak Kullback ile Kemperman'a aittir.

<!--en:092dab87-->
### Veri İşleme

<!--en:b40cdb54-->
Bir öznitelik çıkarıcı, bir nicemleyici ya da başka herhangi bir son işleme adımı iki dağılımı birbirinden ayırt etmeyi kolaylaştırabilir mi? Pinsker ispatında sonuçları birleştirmek KL değerini yalnızca azaltabiliyordu ve :numref:`subsec_mdl-kl-chain-rule` içindeki zincir kuralı bir çiftin değişkenlerinden birini atmak için de aynısını göstermişti. Aynı ilke her f-ıraksaması ve her türlü işleme biçimi için geçerlidir. Bir $\kappa(y \mid x)$ *kanalı*, bir $x$ girdisini bir $y$ çıktısına dönüştüren deterministik ya da rastgeleleştirilmiş herhangi bir kuraldır. $P$ dağılımını kanaldan geçirmek $(P\kappa)(y) = \sum_x \kappa(y \mid x)\, p(x)$ çıktı dağılımını, $Q$ dağılımını geçirmek ise benzer biçimde $Q\kappa$ dağılımını üretir.

<!--en:34c174eb-->
**Önerme (f-ıraksamaları için veri işleme).** *Herhangi bir $\kappa$ kanalı, $f(1) = 0$ sağlayan dışbükey $f$ ve sonlu veya sayılabilir bir küme üzerinde $P \ll Q$ için,*

<!--en:d748665a-->
**İspat.** $\sum_y \kappa(y \mid x) = 1$ olduğundan $D_f(P\|Q) = \sum_y \sum_x \kappa(y \mid x)\, q(x)\, f\big(p(x)/q(x)\big)$ açılımını yazabiliriz. $(Q\kappa)(y) > 0$ sağlayan bir $y$ çıktısını sabitleyelim. Normalleştirilmiş $\kappa(y \mid x)\, q(x) / (Q\kappa)(y)$ ağırlıklarının $x$ üzerinden toplamı birdir ve $p(x)/q(x)$ yoğunluk oranlarının bu ağırlıklar altındaki ortalaması $(P\kappa)(y)/(Q\kappa)(y)$ değerini verir. İç toplama Jensen eşitsizliği uygulamak onu alttan $D_f(P\kappa\|Q\kappa)$ toplamının $y$ terimi olan $(Q\kappa)(y)\, f\big((P\kappa)(y)/(Q\kappa)(y)\big)$ ile sınırlar. $(Q\kappa)(y) = 0$ olan her $y$ çıktısı $q(x) > 0$ olan her yerde $\kappa(y \mid x) = 0$ sağlamak zorundadır; dolayısıyla $(P\kappa)(y) = 0$ olur ve her iki tarafa da sıfır katkı yapar. $y$ üzerinden toplamak ispatı tamamlar. $\blacksquare$

<!--en:05a11642-->
Hangi ıraksama fonksiyonunu seçersek seçelim veriyi işlemek iki dağılımı asla daha ayırt edilebilir kılamaz. Derin öğrenmede bu eşitsizlik çoğunlukla tersten okunur: öğrenilmiş öznitelikler, nicemlenmiş çıktılar veya verinin başka herhangi bir özeti üzerinde ölçülen ıraksama her zaman ham girdiler arasındaki ıraksama için bir alt sınırdır. Pinsker ispatında sonuçları birleştirmek yalnızca $x \mapsto \mathbf{1}(x \in A^\star)$ deterministik kanalıdır. Örnek çiftimiz üzerinde bu işlem KL değerini $0.396$ düzeyinden $0.382$ düzeyine düşürmüştü, $\chi^2$ değerini ise $1.013$ düzeyinden $0.16/0.2 + 0.16/0.8 = 1$ değerine indirir. KL özel durumu aynı zamanda :numref:`subsec_mdl-dpi` içindeki karşılıklı bilgiye yönelik veri işleme eşitsizliğinin arkasındaki motordur.

<!--en:32d6d2da-->
Tersinir bir dönüşüm her iki yönde de bir kanal gibi davranarak :eqref:`eq_mdl-f-div-dpi` içinde eşitliği zorunlu kılar: her f-ıraksaması sonuçları yeniden etiketlemeye veya eksenleri yeniden ölçeklemeye karşı değişmezdir. Buna karşılık :numref:`tab_mdl-point-mass-table` içindeki son iki satır ekseni yeniden ölçeklediğinizde değişir. Söz konusu uzaklıklar $d$ parametresine karşı geometrik duyarlılıkta kazandıklarını ölçek değişmezliğinde geri verirler.

<!--en:a8ffb947-->
## Fenchel Eşleniği ve Eleştirmen Sınırı

<!--en:5fc56f42-->
Gerçek $P$ dağılımından gelen örneklerden oluşan bir veri kümesinin yanında bir $Q$ dağılımından örnekler üreten üretici bir ağımız olduğunu varsayalım. Bu iki örnek topluluğunun hiçbiri bize :eqref:`eq_mdl-f-div-def` için gereken $p(x)/q(x)$ yoğunluk oranına erişim sağlamaz. Yalnızca örneklemlerden yola çıkarak $D_f$ büyüklüğünü yine de tahmin edebilir miyiz? Görüleceği üzere yalnızca $P$ ve $Q$ altındaki beklentileri kullanarak herhangi bir f-ıraksamasını alttan sınırlayabiliriz ve bu alt sınır her ıraksamayı çekişmeli bir eğitim amacına dönüştürür.

<!--en:2be8bfb9-->
### Sınırın Türetimi

<!--en:a3980efa-->
Temel araç :numref:`subsec_mdl-convex-conjugate` içindeki dışbükey eşleniktir. Dışbükey bir $f$ fonksiyonunun eşleniği şöyle tanımlanır:

<!--en:fbcd0ec7-->
böylece $-f^*(t)$, $f$ eğrisine çizilen $t$ eğimli teğet doğrusunun düşey eksen kesim noktası olur (:numref:`fig_mdl-f-gan-tangent-bound`). $f(u) = u \log u$ için supremum $\log u + 1 = t$ noktasında gerçekleşir ve $f^*(t) = e^{t-1}$ verir. Dışbükey bir fonksiyon her zaman kendi teğet doğrularının tümünün üzerinde kaldığından Fenchel-Young eşitsizliğini elde ederiz:

<!--en:feb71d18-->
eşitlik $t$ değeri $f$ fonksiyonunun $u$ noktasındaki eğimiyle eşleştiğinde, yani $t = f'(u)$ olduğunda sağlanır.

<!--en:44641f2d-->
![Dışbükey bir ıraksama fonksiyonu, burada $f(u)=u\log u$, kendi teğet doğrularının üst zarfıdır. $t$ eğimli teğetin düşey kesim noktası $-f^*(t)$, burada $-e^{t-1}$ değeridir. Tek bir teğeti tutmak Fenchel-Young alt sınırını verir, eğimler üzerinden supremum almak ise $f(u)$ değerini geri kazandırır. Bu eşitsizliği yoğunluk oranına noktasal olarak uygulamak eleştirmen sınırını üretir.](../img/mdl-it-f-gan-tangent-bound.svg)

<!--en:12dea593-->
Şimdi eğimin $x$ ile değişmesine izin vererek :eqref:`eq_mdl-fenchel-young` eşitsizliğini *ıraksamanın içinde noktasal olarak* uygulayalım. Açıkçası **eleştirmen** adı verilen herhangi bir $T(x)$ fonksiyonu seçelim ve $u = p(x)/q(x)$ ile $t = T(x)$ koyalım.

<!--en:432775c7-->
**Önerme (eleştirmen sınırı).** *$f$, $f(1) = 0$ koşulunu sağlayan dışbükey ve türevlenebilir bir fonksiyon, $P \ll Q$ ve $T$ ise $\mathbb{E}_P|T| < \infty$ ile $\mathbb{E}_Q|f^*(T)| < \infty$ koşullarını sağlayan herhangi bir eleştirmen olsun. Bu durumda:*

<!--en:f2057d1b-->
*Üstelik sağ tarafın tüm eleştirmenler üzerindeki supremumu $D_f(P\|Q)$ değerine eşittir ve bu değere $T^\star$ sonlu olduğu her yerde $T^\star(x) = f'\big(p(x)/q(x)\big)$ ile ulaşılır* :cite:`Nguyen.Wainwright.Jordan.2010,Nowozin.Cseke.Tomioka.2016`.

<!--en:95e83cc5-->
**İspat.** $u = p(x)/q(x)$ ve $t = T(x)$ seçimiyle :eqref:`eq_mdl-fenchel-young` eşitsizliğini $q(x) \geq 0$ ile çarpalım:

<!--en:275c6a9f-->
$x$ üzerinden toplamak (veya integral almak) :eqref:`eq_mdl-f-gan-bound` sınırını verir. Fenchel-Young eşitsizliği $t = f'(u)$ noktasında eşitlikle sağlandığından $T^\star(x) = f'(p(x)/q(x))$ seçimi eşitsizliği her $x$ noktasında, dolayısıyla beklentide de bir eşitliğe dönüştürür. $\blacksquare$

<!--en:7684a090-->
:eqref:`eq_mdl-f-gan-bound` sağ tarafındaki her iki terim de hiçbir açık yoğunluk gerektirmeyen yalın beklentilerdir: gerçek veri üzerinde $T$ beklentisi ve üretilmiş örnekler üzerinde $f^*(T)$ beklentisi. Dolayısıyla $T$ fonksiyonunu bir sinir ağı olarak parametrelendirebilir ve sınırı en büyüklemek üzere mini yığınlar üzerinde eğitebiliriz. KL ıraksaması için bu sınır her $T$ eleştirmeni için $D_{\textrm{KL}}(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T - 1}]$ biçimini alır. (:eqref:`eq_mdl-f-gan-bound` ifadesine f-GAN sınırı adını da veren) :citet:`Nowozin.Cseke.Tomioka.2016` çalışmasının **f-GAN** modeli bu değişimsel biçimi iki oyunculu bir oyuna dönüştürür: eleştirmen ıraksamayı izlemek için sınırı en büyüklerken, $Q$ dağılımını üreten üreteç onu en küçükler. :numref:`sec_gan_objectives` bu tür çiftleri gerçekleştirir ve eğitir.

<!--en:0bcb2e8f-->
### Özgün GAN

<!--en:b0362136-->
:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` tarafından sunulan özgün GAN, $f(u) = u\log u - (u+1)\log(u+1)$ seçtiğimizde doğrudan bu çerçeveden çıkar. Dışbükey eşleniği $t < 0$ için $f^*(t) = -\log(1 - e^t)$ fonksiyonudur. Eleştirmeni $D(x) \in (0, 1)$ değerlerini alan bir ayırt edicinin logaritması olarak yazıp $T = \log D$ koyarsak eleştirmen sınırı tanıdık ikili çapraz entropi oyununa dönüşür:

<!--en:1812c35f-->
Optimal eleştirmen $T^\star = f'(p/q) = \log\big(p/(p+q)\big)$, Bayes optimal ayırt edicisi $D^\star = p/(p + q)$ çözümüne karşılık gelir. :numref:`tab_mdl-f-div-generators` içindeki $f_{\textrm{JS}}$ Jensen-Shannon ıraksama fonksiyonuyla karşılaştırdığımızda $f(u) = 2 f_{\textrm{JS}}(u) - (u - 1)\log 2 - \log 4$ bağıntısını buluruz: Jensen-Shannon fonksiyonunun iki katı, artı $u - 1$ cinsinden doğrusal bir terim (hiçbir ıraksamayı değiştirmez) ve $f(1) = -\log 4$ sabiti (yalnızca değeri kaydırır). Dolayısıyla $D^\star$ noktasında minimaks oyunu $2\,\textrm{JS}(P, Q) - \log 4$ değerine ulaşır; bu da örnek çiftimiz üzerinde $2(0.0911) - 1.386 = -1.204$ eder.

<!--en:a7be20cc-->
### Sınırın Kısıtları

<!--en:70bec6aa-->
Uygulamada eleştirmen sınırı iki kısıtla karşılaşır ve ilkini doğrudan ölçebiliriz. Sınır yalnızca $T^\star$ noktasında sıkı olduğundan yeterince eğitilmemiş bir eleştirmen gerçek ıraksamadan daha düşük bir değer raporlar. Bir eleştirmenin eğitildikçe bu açığı nasıl kapattığını izleyelim.

<!--en:5211c233-->
Ayrık örnek çiftimiz üzerinde beklentiler basit toplamlardır ve bir eleştirmen her sonuca bir sayı düşen üç elemanlı bir vektörden ibarettir. $f(u) = (u-1)^2$ fonksiyonuna, $f^*(t) = t + t^2/4$ eşleniğine ve $T^\star = 2(p/q - 1)$ optimal eleştirmenine sahip $\chi^2$ ıraksamasını ele alalım. (Burada eşlenik tüm gerçel $u$ değerleri üzerinden supremum alır; Alıştırma :exref:`ex_mdl-divergences-distances-derive-convex-conjugate` (a) şıkkı bunu türetir ve $T^\star$ noktasında hiçbir kayıp yaratmadığını doğrular.) Sınırın $0$ olduğu $T = 0$ noktasından başlayarak, $T(x)$ değişkenine göre türevi $p(x) - q(x)\,\big(1 + T(x)/2\big)$ olan sınır üzerinde $1$ adım büyüklüğüyle gradyan çıkışı çalıştırıyoruz. Önerme gereği çıkış alttan $\chi^2(P\|Q) = 1.0133$ değerine doğru tırmanmalıdır. Sağlama olarak son satır doğru yöne işaret eden ama iki kat ileri savrulan aşırı özgüvenli $2T^\star$ eleştirmenini de değerlendirir.

<!--en:c1300424-->
Beş adım sonunda eleştirmen $1.01$ içinden $0.70$ değerini (gerçek ıraksamanın yaklaşık $70\%$ kadarını) belgeler; on adım sonunda $90\%$, yirmi adım sonunda ise $99\%$ düzeyine ulaşır. Sınır hiçbir noktada gerçek değeri aşmaz. Aşırı özgüvenli $2T^\star$ eleştirmeni bile sıfır raporlayarak eğitilmemiş bir eleştirmenden daha iyi sonuç vermez. Tam beklentilerle her çekişmeli ıraksama tahmini gerçek değerin altında kalır ve sayının kendisi ne kadarının eksik olduğunu asla söylemez. Beklentiler sonlu örneklem ortalamalarıyla değiştirildiğinde ise yalnızca eleştirmeni eğitmekte kullanılmamış taze örneklemler üzerinde (beklentide) geçerli bir alt sınır olmayı sürdürür.

<!--en:1edf7ce9-->
Gradyan güncellemesi eksik ıraksamanın nerede saklandığını da açığa çıkarır. $T(x)$ değeri $q(x)$ ile orantılı bir hızla hareket ettiğinden eleştirmen en yavaş, model örneklerinin en nadir olduğu yerde öğrenir. Örnek çiftimiz üzerinde burası yoğunluk oranının en büyük olduğu ve ıraksamanın büyük bölümünün yaşadığı ilk sonuçtur (Alıştırma :exref:`ex_mdl-divergences-distances-derive-convex-conjugate` (b) şıkkı).

<!--en:bf99148e-->
İkinci kısıt bizi bu kez eleştirmenin bakış açısından yeniden ayrık desteklere geri götürür. $T^\star = f'(p/q)$ ifadesini biçimsel olarak $P \ll Q$ hipotezinin ötesine uzattığımızda oran veri desteğinde $\infty$, model desteğinde ise $0$ olur; dolayısıyla $T^\star$ birinde sabit $f'(\infty)$, diğerinde sabit $f'(0)$ değerini alır. Üreteç kendi parametrelerini bizzat kendi örneklerinde değerlendirilen eleştirmen gradyanıyla güncellediğinden, o bölgede yerel olarak sabit kalan bir eleştirmen sıfır gradyan sağlar. Üreteç hangi yöne hareket edeceğini söyleyen hiçbir sinyal alamaz.

<!--en:9880b201-->
Her iki kısıt da aynı kökten, $p/q$ yoğunluk oranından doğar. Sonlu örneklemler bize $p/q$ oranını hiçbir zaman doğrudan vermez ve destekler birbirinden ayrıldığı anda oran $0$ veya $\infty$ değerine çökerek dağılımların birbirinden ne kadar uzakta durduğuna dair tüm izi siler. :numref:`sec_mdl-test-functions-transport` içinde yoğunluk oranlarına hiç dayanmayan karşılaştırmalara yöneliyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:84115fb8-->
KL ıraksaması geniş bir ailenin tek bir üyesidir: bir f-ıraksaması $p/q$ yoğunluk oranının dışbükey bir fonksiyonunun $Q$ altında ortalamasını alır. Jensen eşitsizliği her üye için negatif olmamayı garanti eder, $P$ ve $Q$ birbirine yakınken tüm düzgün üyeler $f''(1)$ eğriliklerine kadar uzlaşır ve verinin hiçbir son işleme adımı herhangi bir f-ıraksamasını artıramaz. KL'nin yönünü seçmek bir modelleme kararıdır: maksimum olabilirliğe karşılık gelen ileri KL her modu kapsayacak biçimde yayılırken, değişimsel çıkarıma karşılık gelen ters KL tek bir moda kilitlenebilir. İşlemsel açıdan $P$'yi $Q$ dağılımından ayıran en iyi tek örneklemli test $\tfrac12(1 + \textrm{TV})$ olasılıkla başarılı olur ve Pinsker eşitsizliği TV'yi $\sqrt{D_{\textrm{KL}}/2}$ ile sınırlar. Dışbükey eşlenik kullanılarak herhangi bir eleştirmen yalnızca $P$ ve $Q$ üzerindeki beklentiler aracılığıyla $D_f$ için alt sınır kurar; çekişmeli eğitim örneklemlerden ıraksamaları bu yolla tahmin eder. Yine de her üye yoğunluk oranının aynı kör noktasını paylaşır: ayrık destekler üzerinde destekler birbirine ne kadar yakın veya uzak olursa olsun $D_f$ değeri $f(0) + f'(\infty)$ sabitinde donup kalır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:27ef4aef-->
1. **Iraksama fonksiyonları ve argüman sırası.** :numref:`tab_mdl-f-div-generators` içindeki her satır :eqref:`eq_mdl-f-div-def` şablonunda bir $f$ seçimidir.
    1. Bir $f$ ıraksama fonksiyonu için $f^\diamond(u) = u\, f(1/u)$ tanımlayın. $f^\diamond$ fonksiyonunun $f^\diamond(1) = 0$ ile dışbükey olduğunu ve $D_f(Q\|P) = D_{f^\diamond}(P\|Q)$ sağlandığını gösterin. KL fonksiyonu $u \log u$ ve $\chi^2$ fonksiyonu $(u - 1)^2$ için $f^\diamond$ ifadesini hesaplayın ve ikincisinin tanımladığı ıraksamayı $x$ üzerinden bir toplam olarak yazın.
    1. $f$ fonksiyonuna $c\,(u - 1)$ eklemek ıraksamayı değiştirmez. Bir $c$ sabiti için $f^\diamond(u) = f(u) + c\,(u - 1)$ sağlandığı her durumda $D_f$ ıraksamasının simetrik olduğunu gösterin. :numref:`tab_mdl-f-div-generators` içinde simetrik olarak işaretlenen satırlar için bu koşulu doğrulayın ve :eqref:`eq_mdl-alpha-generator` fonksiyonu için $D_{f_\alpha}(Q\|P) = D_{f_{1-\alpha}}(P\|Q)$ olduğunu gösterin. Bu özdeşliği kullanarak "Simetrik mi?" sütunundaki $\alpha$-ıraksaması satırının kaydını teyit edin.
    1. :eqref:`eq_mdl-js-def` ifadesini $u = p/q$ oranı cinsinden açın ve :numref:`tab_mdl-f-div-generators` içindeki Jensen-Shannon fonksiyonunu elde edin.
    1. *Rényi ıraksaması.* $\alpha > 0$, $\alpha \neq 1$ için $D_\alpha(P\|Q) = \frac{1}{\alpha - 1} \log \sum_x p(x)^\alpha\,
       q(x)^{1-\alpha}$ tanımlayın :cite:`Renyi.1961`. $\sum_x p^\alpha q^{1-\alpha} = 1 + \alpha(\alpha - 1)\,
       D_{f_\alpha}(P\|Q)$ olduğunu ve $D_\alpha$ büyüklüğünün $D_{f_\alpha}$ cinsinden artan bir fonksiyon olduğunu gösterin. Buradan $D_\alpha \geq 0$ olduğunu ve $D_\alpha$ büyüklüğünün :eqref:`eq_mdl-f-div-dpi` veri işleme eşitsizliğini sağladığını çıkarın. $\lim_{\alpha \to 0} D_\alpha(P\|Q)$ limitini bulun ve $p$ ile $q$ aynı sonuçlar üzerinde pozitif olduğunda bu limitin neden $0$ çıktığını açıklayın. Dolayısıyla $\alpha \to 0$ iken $D_{f_\alpha}$ ters KL'ye ulaşırken Rényi ailesi neden ters KL'ye *ulaşmaz*?
   :exlabel:`ex_mdl-divergences-distances-recover-kl-reverse-kl`

<!--en:92bd821f-->
1. **Iraksamalar arasındaki metrikler.** :numref:`tab_mdl-f-div-generators` içindeki son sütun hangi ıraksamaların metrik olduğunu kaydeder.
    1. Yarı-$\ell_1$ biçiminden yola çıkarak TV için üçgen eşitsizliğini ispatlayın.
    1. $d_{\mathrm{H}} = \sqrt{d_{\mathrm{H}}^2}$ Hellinger uzaklığının $\big(\sqrt{p(x)}\big)_x$ ve $\big(\sqrt{q(x)}\big)_x$ vektörleri arasındaki Öklid uzaklığı olduğunu, dolayısıyla $d_{\mathrm{H}}$ büyüklüğünün bir metrik oluşturduğunu gösterin. İki sonuç üzerinde hem $d_{\mathrm{H}}^2$ hem de JS'nin üçgen eşitsizliğini ihlal ettiği üç dağılım bulun.
   :exlabel:`ex_mdl-divergences-distances-prove-that-total-variation`

<!--en:495d33d7-->
1. **Mod düşürmenin maliyeti.** Bir $Q$ modeli bir $P$ veri dağılımının bir parçasını kaçırıyor.
    1. $0 < w < 1$ ve $R$, $Q$ modelinin sıfır olasılık atadığı bir küme üzerindeki bir dağılım olmak üzere $P = (1 - w)\, Q + w R$ olsun. $w$ değişkeninin fonksiyonları olarak $D_{\textrm{KL}}(P\|Q)$, $D_{\textrm{KL}}(Q\|P)$, $\textrm{TV}(P, Q)$ ve $d_{\mathrm{H}}^2(P, Q)$ değerlerini hesaplayın. KL'nin hangi yönü eksik kütleyi cezalandırır? $w \to 0$ iken sonlu ıraksamalar nasıl davranır?
    1. Şimdi $\Delta = |m_2 - m_1|$ ayrımıyla $P = w_1 \mathcal{N}(m_1, s^2) + w_2 \mathcal{N}(m_2, s^2)$ olsun ve $Q = \mathcal{N}(m_1, s^2)$ modeli yalnızca ilk bileşeni tutsun. Her $\Delta$ için $D_{\textrm{KL}}(Q\|P) \leq \log(1/w_1)$ sağlandığını, eşitliğe $\Delta \to \infty$ limitinde ulaşıldığını gösterin ve bu limiti (a) şıkkıyla ilişkilendirin. Karışıma bir Gauss dağılımı uydurma deneyinin yazdırdığı $0.356$ ve $1.202$ nat olan iki ters KL değerini açıklamak için bu sınırı kullanın.
    1. Bileşenlerin hemen her $x$ noktasında en fazla bir bileşen altında ihmal edilemez yoğunluk bırakacak kadar iyi ayrıldığını varsayın. $D_{\textrm{KL}}(P\|Q) \approx w_2 \Delta^2 / (2 s^2)
       + w_1 \log w_1 + w_2 \log w_2$ yaklaşıklığını gösterin. Söz konusu deneydeki karışım için bu yaklaşıklığı hesaplayın ve `kl(log_p(x), log_q(x, [-2.0, np.log(0.6)]), x)` ile denetleyin. Deney karşılaştırma için ileri KL sütununda iki değer yazdırır: parametreleri $(-2, 0.6)$ değerine tam eşit olmayan $(-1.998, 0.603)$ ters KL uyumundaki $5.981$ nat ve ileri KL uyumundaki $0.558$ nat.
   :exlabel:`ex_mdl-divergences-distances-mode-dropping`

<!--en:32ff2231-->
1. **Yerel karesel rejim.** :eqref:`eq_mdl-f-div-local` önermesi $D_f$ ile $\tfrac12 f''(1)\, \chi^2$ arasındaki farkı sınırlar.
    1. :numref:`sec_mdl-information_theory` içindeki Alıştırma :exref:`ex_mdl-information-theory-gaussian-kl` (b) şıkkı Gauss KL ıraksamasının iki yönünün ilk kez hangi mertebede ayrıştığını bulur. KL ve ters KL fonksiyonlarının hangi özelliği bu mertebeyi açıklar? İspattaki Taylor açılımını bir terim daha ileri taşıyın ve yerel karesel deneyin yazdırdığı oranın, örnek çift için yaklaşık $0.49$ olan $c = \mathbb{E}_Q[(u - 1)^3] / \big(3 \chi^2(P\|Q)\big)$ ile $1 + c\, t\, f'''(1)/f''(1) + O(t^2)$ olduğunu gösterin. Dört fonksiyon için $f'''(1)/f''(1)$ oranını hesaplayın. $t = 0.01$ noktasında ters KL'nin açığı neden KL'nin iki katıdır ve karesel Hellinger ile JS orada neden aynı değeri yazdırır?
    1. $\tfrac{1}{2}|u - 1|$ toplam değişim fonksiyonunun $1$ noktasında ikinci türevi yoktur. $t \in (0, 1]$ için $P_t = Q + t\,(P - Q)$ olsun. $\textrm{TV}(P_t, Q)$ ve $\chi^2(P_t\|Q)$ büyüklükleri $t$ ile nasıl ölçeklenir? Buradan yola çıkarak :eqref:`eq_mdl-pinsker` ile verilen Pinsker eşitsizliğinin TV'yi neden KL'nin bir katıyla değil de kareköküyle sınırladığını açıklayın.
    1. $P$ ve $Q$, tura olasılıkları $b$ ve $b + \delta$ olan iki para olsun. Önermeyi kullanarak $D_{\textrm{KL}}(P\|Q) = \delta^2 / \big(2 b (1 - b)\big) + O(\delta^3)$ olduğunu gösterin. :numref:`sec_mdl-coding-compression` içindeki Alıştırma :exref:`ex_mdl-information-theory-two-part-coin` (a) şıkkı aynı açılımı doğrudan Bernoulli KL ıraksamasından elde eder. $1/\big(b(1-b)\big)$ çarpanı paranın Fisher bilgisidir (:numref:`sec_mdl-maximum_likelihood`). $\delta \to 0$ iken $\textrm{TV}/\sqrt{D_{\textrm{KL}}/2}$ oranının limitini ve bu limitte Pinsker eşitsizliğinin hangi $b$ değerleri için sıkı olduğunu bulun. Pinsker eşitsizliğini izleyen para deneyi $b = \tfrac{1}{2}$ alır ve $\delta = 10^{-3}$ değerinde $0.999999$ oranını yazdırır. Oran $1$ değerine neden $\delta$ değil de $\delta^2$ hızıyla yaklaşır?
   :exlabel:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`

<!--en:16f7f244-->
1. **Hellinger sınırları ve hipotez testi.** ● $D_{\textrm{KL}} > 2$ olduğunda Pinsker eşitsizliği bilgi vermez hale gelir. Bhattacharyya katsayısı $\textrm{BC}(P, Q) = \sum_x \sqrt{p(x) q(x)} = 1 - \tfrac{1}{2} d_{\mathrm{H}}^2(P, Q)$ olsun.
    1. $|p - q| = |\sqrt{p} - \sqrt{q}|\,(\sqrt{p} + \sqrt{q})$ özdeşliğini kullanarak $\tfrac{1}{2} d_{\mathrm{H}}^2(P, Q) \leq \textrm{TV}(P, Q)$ olduğunu ispatlayın.
    1. :numref:`sec_mdl-geometry-linear-algebraic-ops` içindeki Cauchy-Schwarz eşitsizliğiyle $\textrm{TV}(P, Q) \leq d_{\mathrm{H}}(P, Q) \sqrt{1 - \tfrac{1}{4} d_{\mathrm{H}}^2(P, Q)}$ olduğunu ispatlayın ve sınırı $\textrm{TV}^2 \leq 1 - \textrm{BC}^2$ biçiminde yeniden yazın.
    1. Jensen eşitsizliğini kullanarak $\textrm{BC}(P, Q) \geq e^{-D_{\textrm{KL}}(P\|Q)/2}$ olduğunu gösterin ve buradan $\textrm{TV}(P, Q) \leq \sqrt{1 - e^{-D_{\textrm{KL}}(P\|Q)}}$ Bretagnolle-Huber eşitsizliğine ulaşın :cite:`Bretagnolle.Huber.1978,Canonne.2022`. Hangi $D_{\textrm{KL}}$ değerleri için bu sınır :eqref:`eq_mdl-pinsker` sınırından daha sıkıdır?
    1. Bir test, her iki durum da $\tfrac{1}{2}$ olasılıklı olmak üzere tümü $P$'den veya tümü $Q$ dağılımından gelen $n$ bağımsız örnek görüyor. (c) şıkkını ve :numref:`subsec_mdl-kl-chain-rule` içindeki KL'nin bağımsız örneklemler üzerindeki toplamsallığını kullanarak her testin en az $\tfrac{1}{4} e^{-n D_{\textrm{KL}}(P\|Q)}$ olasılıkla hata yaptığını gösterin. En fazla $\eta$ hata olasılığı kaç örnek gerektirir? Pinsker eşitsizliği neden bu türden bir sınır veremez?
   :exlabel:`ex_mdl-divergences-distances-hellinger-bretagnolle-huber`

<!--en:984b47c7-->
1. **Eşlenikler ve eleştirmenler.** :eqref:`eq_mdl-f-gan-bound` eleştirmen sınırı ıraksama fonksiyonunun $f^*$ eşleniğine ihtiyaç duyar.
    1. $u \in \mathbb{R}$ üzerinden supremum alarak $f(u) = (u - 1)^2$ biçimindeki $\chi^2$ fonksiyonunun $f^*(t) = t + t^2/4$ eşleniğini ve $T^\star = 2(p/q - 1)$ optimal eleştirmenini türetin. Hesabı fonksiyonun tanım kümesi olan $u \in (0, \infty)$ üzerinde yeniden yapın ve supremumun $t \geq -2$ için $t + t^2/4$, $t \leq -2$ için ise $-1$ olduğunu gösterin.
    1. $\mathbb{R}$ üzerindeki eşleniği kullanın. Her $T$ eleştirmeni için $\chi^2(P\|Q)$ ile sınır arasındaki farkın $\tfrac{1}{4} \mathbb{E}_Q\big[(T - T^\star)^2\big]$ değerine eşit olduğunu gösterin. Buradan ölçeklenmiş bir $T = c\,T^\star$ eleştirmeninin $\chi^2(P\|Q)\,(2c - c^2)$ değerini belgelediğini çıkarın; bu sonuç deneyin $2T^\star$ için yazdırdığı değeri açıklar. Deneydeki bir çıkış adımının $T(x) - T^\star(x)$ farkını $1 - q(x)/2$ ile çarptığını gösterin. On adım sonra farkın büyük bölümünden örnek çiftin hangi sonucu sorumludur ve neden? Hangi adım büyüklükleri için çıkış yakınsar?
    1. $u \in (0, \infty)$ üzerinde $f(u) = \tfrac{1}{2}|u - 1|$ toplam değişim fonksiyonunun eşleniğini hesaplayın. Değerleri $[-\tfrac{1}{2}, \tfrac{1}{2}]$ aralığında kalan eleştirmenlerin sınırı en büyüklemek için yeterli olduğunu gösterin ve $|g| \leq \tfrac{1}{2}$ sağlayan tüm $g$ fonksiyonları üzerinde :numref:`sec_mdl-ipm-mmd` konusunun incelediği türden bir supremum olarak $\textrm{TV}(P, Q) = \sup_g \big(\mathbb{E}_P[g] - \mathbb{E}_Q[g]\big)$ sonucuna varın. Bu supremuma hangi $g$ ulaşır?
   :exlabel:`ex_mdl-divergences-distances-derive-convex-conjugate`

<!--en:4d617747-->
[Tartışmalar](https://d2l.discourse.group/t/36835)

<!--en:6ca3bb72-->
f-Iraksamaları ve Değişimsel Dual Gösterimler<br>**yoğunluk oranları · ileri ve ters KL · toplam değişim · Pinsker eşitsizliği · Fenchel dualitesi · f-GAN**

<!--en:de78093a-->
::: {.slide title="Ayrık Destekler Yoğunluk Oranı Kayıplarını Neden Bozar?"}

<!--en:874e7af4-->
[Motivasyon: Nokta Kütlesi Tanısı]{.kicker}

<!--en:66714233-->
Aralarında $d > 0$ uzaklığı bulunan iki nokta kütlesini, $P = \delta_0$ ve $Q = \delta_d$ dağılımlarını karşılaştırın:

<!--en:1ff9c940-->
- **Donmuş $f$-ıraksamaları ($u = p/q$):** Her $d > 0$ için $D_{\textrm{KL}} = \infty$, $\textrm{JS} = \log 2 \approx 0.693$ ve $\textrm{TV} = 1.000$ sabit kalır; $Q$ dağılımını $P$'ye çekecek **sıfır gradyan** üretir.

<!--en:156175fd-->
- **Geometriye duyarlı metrikler:** RBF $\textrm{MMD}^2 = 2(1 - e^{-d^2/(2\ell^2)})$ yerel gradyanlar sağlarken Wasserstein $W_1(\delta_0, \delta_d) = |d|$ tüm uzaklıklarda $\pm 1$ birim gradyan sağlar.

<!--en:1afc5b3a-->
::: {.slide title="Nokta Kütlesi Tanısının Kodda Doğrulanması"}

<!--en:def310aa-->
[Ayrık Atomlar Üzerinde Beş Karşılaştırma]{.kicker}

<!--en:674cc3ca-->
$\{0, d\}$ atomları üzerinde $\delta_0$ ve $\delta_d$ kütlelerini $(1, 0)$ ve $(0, 1)$ olasılık vektörleri olarak temsil etmek tabloyu doğrudan yeniden üretir:

<!--en:11386146-->
- Bu bölüm üç soruyu yanıtlamak üzere yoğunluk oranı ailesini (**$f$-ıraksamalarını**) inceler: (1) yanlış belirtilmiş modellerde ileri ve ters KL nasıl ayrışır, (2) toplam değişim ve Pinsker eşitsizliği istatistiksel algılayıcılar için neyi garanti eder ve (3) dışbükey dualite bir eleştirmen ağı aracılığıyla herhangi bir $D_f$ değerini örneklemlerden nasıl tahmin eder.

<!--en:c537fa59-->
::: {.slide title="Iraksamalar ve Gerçek Olasılık Metrikleri"}

<!--en:ae07c4b9-->
[Matematiksel Temeller]{.kicker}

<!--en:5a717e83-->
- **Iraksama aksiyomları:** $D(P, Q) \ge 0$ ve $D(P, Q) = 0 \iff P = Q$.

<!--en:63dc5846-->
- **Gerçek metrik aksiyomları:** Ek olarak $D(P, Q) = D(Q, P)$ simetrisini ve $D(P, R) \le D(P, Q) + D(Q, R)$ üçgen eşitsizliğini gerektirir (TV, $d_{\mathrm{H}}$, $\sqrt{\textrm{JS}}$, MMD, $W_1, W_2$ bunu sağlar).

<!--en:6b2741b1-->
- **KL neden bir metrik değildir:** Asimetriktir ($\mathcal{N}(0,1)$ ile $\mathcal{N}(0,4)$ üzerinde $0.318 \neq 0.807$) ve $\tfrac12(\mu_1 - \mu_2)^2$ *karesel* uzaklığı gibi davranarak üçgen eşitsizliğini ihlal eder ($2 > \tfrac12 + \tfrac12$).

<!--en:52cdf097-->
::: {.slide title="f-Iraksaması Şablonu ve Negatif Olmama"}

<!--en:ff368488-->
[Yoğunluk Oranı Iraksamalarının Birleştirilmesi]{.kicker}

<!--en:de2eafc9-->
$u(x) = p(x)/q(x)$ yoğunluk oranı olmak üzere KL ıraksamasını $\mathbb{E}_{x \sim Q}[u(x)\log u(x)]$ biçiminde yeniden yazmak genel bir şablon ortaya koyar: ($P \ll Q$ varsayımıyla) $u \log u$ yerine $f(1) = 0$ sağlayan herhangi bir dışbükey $f : (0, \infty) \to \mathbb{R}$ fonksiyonu koyun:

<!--en:64cc3cae-->
- **Tek satırlık negatif olmama ispatı (Jensen eşitsizliği):** Yoğunluk oranının $Q$ altındaki ortalaması $1$ olduğundan ($\mathbb{E}_Q[u] = \sum_x q(x)\frac{p(x)}{q(x)} = \sum_x p(x) = 1$), $f$ fonksiyonunun dışbükeyliği doğrudan şu sonucu verir:
  $$D_f(P \| Q) = \mathbb{E}_Q[f(u)] \ge f(\mathbb{E}_Q[u]) = f(1) = 0$$

<!--en:85d021bd-->
- **Kesin pozitiflik ve afin değişmezlik:** $f$ fonksiyonu $u = 1$ noktasında kesin dışbükeyse (tüm $u \neq 1$ için $f(u) > c(u-1)$), her yerde $D_f(P \| Q) = 0 \iff u(x) = 1$ ($P = Q$) olur. Üstelik $\mathbb{E}_Q[c(u - 1)] = 0$ olduğundan $f(u)$ fonksiyonuna $c(u - 1)$ eklemek hiçbir ıraksamayı değiştirmez.

<!--en:21402485-->
::: {.slide title="Yaygın Iraksama Fonksiyonları ve Özellikleri"}

<!--en:27cec8d8-->
[f-Iraksaması Kataloğu]{.kicker}

<!--en:83882999-->
- **Asimetrik fonksiyonlar:** İleri KL ($u\log u$, $f''(1)=1$), ters KL ($-\log u$, $f''(1)=1$) ve Pearson $\chi^2$ ($(u-1)^2$, $f''(1)=2$).

<!--en:359a5925-->
- **Simetrik ve metrik fonksiyonlar:** Karesel Hellinger ($(\sqrt{u}-1)^2$, $f''(1)=1/2$), Jensen-Shannon ($f''(1)=1/4$, $\sqrt{\textrm{JS}} \le \sqrt{\log 2}$) ve toplam değişim ($\tfrac12|u-1|$, $u=1$ noktasında V köşesi).

<!--en:3f9b0b7f-->
::: {.slide title="u = 1 Yakınında Iraksama Fonksiyonlarının Geometrisi"}

<!--en:5bbf20c8-->
[Ceza Biçimlerinin Karşılaştırılması]{.kicker}

<!--en:a6633afd-->
Her düzgün fonksiyonu $f'(1)(u - 1)$ kadar kaydırarak tüm eğrilerin $u = 1$ noktasında sıfıra teğet değmesini sağlamak, yerel olarak nasıl uzlaştıklarını ama kuyruklarda nasıl ayrıştıklarını gösterir:

<!--en:e991c21f-->
- **$u = 1$ yakınında (yerel uzlaşma):** Her düzgün eğri bir $\tfrac12 f''(1)(u - 1)^2$ parabolüdür, toplam değişim ise V biçimli bir köşeye sahiptir.

<!--en:b0be3128-->
- **$u \to 0$ iken ($p \ll q$, model boş bölgelere kütle koyar):** Ters KL ($-\log u$) $+\infty$ değerine patlayarak sahte model modlarını ağır cezalandırır.

<!--en:e81cf494-->
- **$u \to \infty$ iken ($p \gg q$, model veriyi kaçırır):** İleri KL ($u \log u$) ve $\chi^2$ ($(u-1)^2$) süper doğrusal büyürken TV ve JS yalnızca doğrusal büyür.

<!--en:6c3c1492-->
::: {.slide title="Sınır Kuralları: Ayrık Destekler D_f Değerini Neden Dondurur?"}

<!--en:4b3708f9-->
[Tekil Ölçüler ve Ayrık Destekler]{.kicker}

<!--en:42e35a08-->
$P$ ve $Q$ diğerinin sıfır olduğu bölgelere kütle koyduğunda $D_f(P \| Q)$ değerine ne olur?

<!--en:a121db39-->
- **$p = 0$ ve $q = 0$ sınır limitleri:**
  * $p(x) = 0 < q(x)$ ($u = 0$) olan yerlerde katkı, $f(0) = \lim_{u \downarrow 0} f(u)$ olmak üzere $q(x)\,f(0)$ değeridir.
  * $q(x) = 0 < p(x)$ ($u \to \infty$) olan yerlerde $\lim_{q \downarrow 0} q\,f(p/q) = p \lim_{t \to \infty} f(t)/t$ limitini almak, $f'(\infty) = \lim_{t \to \infty} f(t)/t$ olmak üzere $p(x)\,f'(\infty)$ verir.

<!--en:c13c8c08-->
- **Ayrık nokta kütleleri üzerinde evrensel sabit ($d \neq 0$):** $x = 0$ ($p=1, q=0$) ve $x = d$ ($p=0, q=1$) noktalarında:
  $$D_f(\delta_0 \| \delta_d) = f(0) + f'(\infty) \quad \text{for every } d \neq 0$$
  * **İleri KL ($u\log u$):** $f(0) = 0$, $f'(\infty) = \infty$ $\implies$ $D_{\textrm{KL}}(\delta_0 \| \delta_d) = \infty$.
  * **Jensen-Shannon:** $f(0) = \tfrac12\log 2$, $f'(\infty) = \tfrac12\log 2$ $\implies$ $\textrm{JS}(\delta_0, \delta_d) = \log 2$.
  * **Toplam değişim ($\tfrac12|u-1|$):** $f(0) = \tfrac12$, $f'(\infty) = \tfrac12$ $\implies$ $\textrm{TV}(\delta_0, \delta_d) = 1$.

<!--en:8bc73778-->
::: {.slide title="Örnek Çift Üzerinde Altı f-Iraksamasının Hesaplanması"}

<!--en:5dba7865-->
[Sayısal Karşılaştırma]{.kicker}

<!--en:6d2b2ecb-->
$P = (0.6, 0.3, 0.1)$ ve $Q = (0.2, 0.5, 0.3)$ üzerinde altı ıraksama bir mertebe genişliğine ($0.091$ ile $1.013$ arasına) yayılır, ancak $2/f''(1)$ ile yeniden ölçekleme yapıldığında $2\,\textrm{KL} = 0.79$, $4\,d_{\mathrm{H}}^2 = 0.74$ ve $8\,\textrm{JS} = 0.73$ neredeyse çakışır:

<!--en:de0b39ff-->
::: {.slide title="Yerel Karesel Teorem: Tüm Düzgün D_f Üyeleri Uzlaşır"}

<!--en:4e7b57e6-->
[İkinci Mertebe Taylor Açılımı]{.kicker}

<!--en:75673fae-->
$f(u)$ fonksiyonunu $u = 1$ etrafında açıp $\mathbb{E}_Q$ beklentisini almak birinci mertebe $f'(1)\mathbb{E}_Q[u - 1] = 0$ terimini yok eder:

<!--en:6eab6dd2-->
- **Evrensel yerel geometri:** $P = Q$ yakınında $2\,\textrm{KL} \approx 4\,d_{\mathrm{H}}^2 \approx 8\,\textrm{JS} \approx \chi^2$.

<!--en:ced83017-->
- **Fisher bilgi metriği:** $q_{\boldsymbol{\theta}+\mathbf{h}}$ ile $q_{\boldsymbol{\theta}}$ karşılaştırmasında $D_f(q_{\boldsymbol{\theta}+\mathbf{h}} \| q_{\boldsymbol{\theta}}) \approx \tfrac12 f''(1)\mathbf{h}^\top\mathbf{I}(\boldsymbol{\theta})\mathbf{h}$.

<!--en:e1a13ee1-->
::: {.slide title="Yerel Karesel Yakınsamanın Kodda Doğrulanması"}

<!--en:85e7b08c-->
[Asimptotik Uzlaşma]{.kicker}

<!--en:ed728bed-->
$P_t = Q + t(P - Q)$ karışımını $Q$ dağılımına doğru kaydırmak $r = 2t$ oranını ölçekler; $t$ değeri $0.1$ düzeyinden $0.01$ düzeyine on kat düştüğünde $D_f(P_t \| Q)$ ile $\tfrac12 f''(1)\chi^2(P_t \| Q)$ arasındaki bağıl fark da on kat düşerek $< 1\%$ altına iner:

<!--en:bfded807-->
::: {.slide title="İleri ve Ters KL: Mod Kapsama ve Mod Arama"}

<!--en:82c756dd-->
[Modelleme Tercihi Olarak Asimetri]{.kicker}

<!--en:b2b9ebe5-->
- **İleri KL $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$ (sıfırdan kaçınan / mod kapsayıcı):** Veri üzerinde $q_{\boldsymbol{\theta}}(x) \to 0$ olduğunda patlar ($f'(\infty) = \infty$) ve $P$'nin tüm modlarına yayılır, yani maksimum olabilirlik.

<!--en:3e98d833-->
- **Ters KL $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$ (sıfıra zorlayan / mod arayıcı):** Model örnekleri üzerinde $p(x) \to 0$ olduğunda patlar ($f(0) = \infty$) ve $-\log w_k$ maliyetle $P$'nin tek bir moduna kilitlenir (değişimsel çıkarım, RLHF).

<!--en:09a0577a-->
::: {.slide title="İki Modlu Karışıma Tek Gauss Uydurma"}

<!--en:c42c4b1c-->
[Yanlış Belirtilmiş Model Davranışı]{.kicker}

<!--en:30d8b99c-->
Asimetrik iki modlu $P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$ karışımına $Q_{\boldsymbol{\theta}} = \mathcal{N}(\mu, \sigma^2)$ uydurmayı ele alın:

<!--en:3132f1ec-->
- **Tam ileri KL uyumu (moment eşleştirme):** $D_{\textrm{KL}}(P \| \mathcal{N}(\mu, \sigma^2))$ değerini en küçüklemek $P$'nin ortalamasını ve varyansını eşleştirir:
  $$\mu^* = 0.7(-2) + 0.3(2) = -0.800, \qquad (\sigma^*)^2 = 0.6^2 + 0.7(0.3)(-2 - 2)^2 = 3.72 \implies \sigma^* = 1.929$$

<!--en:dd8619d7-->
- **Ters KL yerel minimumları (mod düşmesi):** $Q_{\boldsymbol{\theta}}$ modeli $w_k$ karışım ağırlığını taşıyan tek bir $\mathcal{N}(\mu_k, 0.6^2)$ bileşenine eşleşirse o mod boyunca $p(x) \approx w_k q_{\boldsymbol{\theta}}(x)$ olur, dolayısıyla:
  $$D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P) \approx \mathbb{E}_{Q_{\boldsymbol{\theta}}}\!\left[\log\frac{q_{\boldsymbol{\theta}}(x)}{w_k q_{\boldsymbol{\theta}}(x)}\right] = \log\frac{1}{w_k}$$
  * $70\%$ moduna ($\mu \approx -2, \sigma \approx 0.6$) kilitlenmek $\ln(1/0.7) \approx 0.357\text{ nats}$, $30\%$ moduna ($\mu \approx +2$) kilitlenmek ise $\ln(1/0.3) \approx 1.204\text{ nats}$ maliyet üretir.

<!--en:72e32557-->
::: {.slide title="Mod Kapsayıcı ve Mod Arayıcı Uyumların Görselleştirilmesi"}

<!--en:d03a91fc-->
[Sayısal Optimizasyon Gösterimi]{.kicker}

<!--en:cddb9623-->
Ters KL'nin hedef standart sapmayı $>3\times$ oranında düşük tahmin ettiğine ($1.929$ karşısında $\sigma = 0.603$) ve ilkleme noktasına hangi mod daha yakınsa ona yakınsadığına dikkat edin:

<!--en:f562d955-->
::: {.slide title="Toplam Değişim ve Optimal Tek Örneklemli Testler"}

<!--en:5ea1228d-->
[Toplam Değişimin İşlemsel Anlamı]{.kicker}

<!--en:4a226d0e-->
$\textrm{TV}(P, Q) = 0.4$ değerindeki bir toplam değişim uzaklığı fiziksel olarak neyi garanti eder?

<!--en:35fe36e8-->
- **En kötü durum olay uyuşmazlığı:**
  $$\textrm{TV}(P, Q) = \frac{1}{2}\sum_x |p(x) - q(x)| = \sup_{A} |P(A) - Q(A)|$$

<!--en:affdb15d-->
- **Optimal ayırıcı olay:** $p - q$ farkının pozitif ve negatif lobları eşit alana sahip olduğundan supremuma $A^\star = \{x : p(x) > q(x)\}$ kümesinde ulaşılır.

<!--en:83297bbe-->
- **Hipotez testi tavanı:** Eşit olasılıkla $P$ veya $Q$ dağılımından çekilen tek bir örnek verildiğinde *herhangi* bir algılayıcı (GAN ayırt edicisi veya yapay zekâ metin algılayıcısı) en fazla $\tfrac12(1 + \textrm{TV}(P, Q))$ olasılıkla başarılı olur.

<!--en:b5378fe9-->
::: {.slide title="Pinsker Eşitsizliği: KL Üzerinden TV Sınırlaması"}

<!--en:996426ba-->
[Log-Toplam ile İki Adımlı İspat]{.kicker}

<!--en:7c094f5d-->
**Pinsker eşitsizliği** en kötü durum olay kaymasını log-olasılık ıraksaması aracılığıyla sınırlar:

<!--en:c70cf2da-->
- **Adım 1 ($A^\star = \{p > q\}$ kümesine kabalaştırma):** $a = P(A^\star), b = Q(A^\star)$ ($a - b = \textrm{TV}$) ile veri işleme eşitsizliği $D_{\textrm{KL}}(P \| Q) \ge D_{\textrm{KL}}(\textrm{Ber}(a) \| \textrm{Ber}(b))$ verir.

<!--en:a5d8f31b-->
- **Adım 2 (Bernoulli eğriliği $\ge 4$):** $\frac{d^2}{da^2}D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = \frac{1}{a(1-a)} \ge 4 \implies D_{\textrm{KL}} \ge 2(a - b)^2$.

<!--en:398ee9f9-->
::: {.slide title="Pinsker Eşitsizliğinin Keskinliği ve Sınırları"}

<!--en:7213e337-->
[Monte Carlo Doğrulaması]{.kicker}

<!--en:45cf88e7-->
Rastgele $10{,}000$ adet 5 sonuçlu dağılım çiftinde $\textrm{TV}/\sqrt{\textrm{KL}/2}$ ortancası yaklaşık $0.78$ çıkar ve hiçbir zaman $1$ değerini aşmaz; neredeyse adil paralar ($\delta \to 0$) ise $\tfrac12$ sabitinin iyileştirilemeyeceğini kanıtlar:

<!--en:9f3e4b59-->
::: {.slide title="f-Iraksamaları İçin Veri İşleme Eşitsizliği"}

<!--en:92e120a0-->
[Kanallar Altında Monotonluk]{.kicker}

<!--en:87468d20-->
Bir öznitelik çıkarıcı, nicemleyici veya rastgeleleştirilmiş dönüşüm iki $P$ ve $Q$ dağılımını ayırt etmeyi herhangi bir durumda kolaylaştırabilir mi?

<!--en:f6bf90dc-->
- **Markov kanalı dönüşümü:** $\kappa(y \mid x)$, $(P\kappa)(y) = \sum_x \kappa(y \mid x)p(x)$ ve $(Q\kappa)(y) = \sum_x \kappa(y \mid x)q(x)$ çıktı dağılımlarını üreten, $x \mapsto y$ eşlemesini yapan herhangi bir geçiş çekirdeği olsun.

<!--en:78178fc3-->
- **Evrensel daralma teoremi:** Her $y$ çıktısı için $\frac{\kappa(y \mid x)q(x)}{(Q\kappa)(y)}$ sonsal ağırlıkları altında Jensen eşitsizliği uygulamak *her* $f$-ıraksaması için şunu kanıtlar:
  $$D_f(P\kappa \,\|\, Q\kappa) \le D_f(P \| Q)$$

<!--en:17a147dd-->
- **Derin öğrenme için iki temel sonuç:**
  1. Çıkarılan $\phi(x)$ öznitelikleri üzerinde ölçülen her ıraksama, ham uzaydaki $D_f(P \| Q)$ ıraksaması için bir *alt sınırdır*.
  2. Herhangi bir tersinir $\phi$ dönüşümü her iki yönde de kanal işlevi görerek $D_f(\phi_\# P \| \phi_\# Q) = D_f(P \| Q)$ eşitliğini zorunlu kılar (**koordinat ölçek değişmezliği**).

<!--en:0f3c0d69-->
::: {.slide title="Legendre-Fenchel Eşleniği ve Teğet Sınırları"}

<!--en:dd532c1c-->
[Dışbükey Dualite Temelleri]{.kicker}

<!--en:9bb70ea3-->
Elimizde yalnızca $P$ ve $Q$ dağılımlarından gelen örneklemler varken ve $p(x)/q(x)$ oranını hesaplayamazken $D_f(P \| Q)$ değerini nasıl tahmin edebiliriz?

<!--en:6e12250f-->
- **Dışbükey eşlenik:** Her dışbükey $f(u)$ fonksiyonu, eğimi $t$ ve düşey kesim noktası $-f^*(t)$ olan teğet doğrularının üst zarfıdır:
  $$f^*(t) = \sup_{u}\big(ut - f(u)\big)$$

<!--en:0c78ae36-->
- **Fenchel-Young eşitsizliği:** Her $u$ ve her $t$ eğimi için:
  $$f(u) \ge ut - f^*(t)$$
  ve eşitlik $t = f'(u)$ noktasında sağlanır.

<!--en:fc7e0846-->
- **Örnekler:** $f(u) = u\log u$ $\implies$ $f^*(t) = e^{t-1}$; $f(u) = (u-1)^2$ $\implies$ $f^*(t) = t + t^2/4$.

<!--en:c82e92cb-->
::: {.slide title="Değişimsel Eleştirmen Sınırı ve f-GAN Eğitimi"}

<!--en:5f4a78ae-->
[Örneklemlerden Iraksama Tahmini]{.kicker}

<!--en:550d7b1b-->
$f(p/q) \ge (p/q)T(x) - f^*(T(x))$ eşitsizliğini uygulayıp $Q$ altında ortalama almak bilinmeyen yoğunluk oranını eler:

<!--en:0bec12ef-->
- **Optimal eleştirmen:** Eşitliğe $T^\star(x) = f'(p(x)/q(x))$ seçiminde ulaşır (KL için $1 + \log(p/q)$; $\chi^2$ için $2(p/q - 1)$).

<!--en:3a60eb48-->
- **Özgün GAN:** $T(x) = \log D(x)$ ve $-f^*(T) = \log(1 - D(x))$ seçimi $2\,\textrm{JS}(P, Q) - \log 4$ değerini geri kazandırır.

<!--en:4ed23151-->
::: {.slide title="JS İkilisi Olarak Özgün GAN Amaç Fonksiyonu"}

<!--en:ff411223-->
[İkili Çapraz Entropi Ayırt Edicisi]{.kicker}

<!--en:b4518337-->
Goodfellow vd. (2014) tarafından önerilen özgün GAN amacı, $f$-GAN eleştirmen sınırının özel bir durumudur:

<!--en:5022494d-->
- **1. Iraksama fonksiyonunu ve eşleniğini seçin:** $t < 0$ üzerindeki eşleniği $f^*(t) = -\log(1 - e^t)$ olan $f(u) = u\log u - (u+1)\log(u+1)$ fonksiyonunu alın.

<!--en:5bcd9439-->
- **2. Eleştirmeni bir sigmoid ayırt edici $D(x) \in (0, 1)$ üzerinden parametrelendirin:** $T(x) = \log D(x)$ koymak $-f^*(T(x))$ terimini $\log(1 - D(x))$ ifadesine dönüştürerek ikili çapraz entropi oyununu verir:
  $$\mathbb{E}_{x \sim P}[T(x)] - \mathbb{E}_{x \sim Q}[f^*(T(x))] = \mathbb{E}_{x \sim P}[\log D(x)] + \mathbb{E}_{x \sim Q}[\log(1 - D(x))]$$

<!--en:f5f91702-->
- **3. Optimal ayırt edici ve JS değeri:** $T^\star(x) = f'(p/q) = \log\frac{p(x)}{p(x)+q(x)}$ seçimi Bayes optimal ayırt edicisi $D^\star(x) = \frac{p(x)}{p(x)+q(x)}$ çözümünü verir. $f(u) = 2f_{\textrm{JS}}(u) - (u-1)\log 2 - \log 4$ olduğundan $D^\star$ noktasındaki değer tam olarak $2\,\textrm{JS}(P, Q) - \log 4$ olur.

<!--en:7a208edc-->
::: {.slide title="Çekişmeli Eleştirmen Sınırlarının Pratik Tuzakları"}

<!--en:db4d022c-->
[Eksik Tahmin ve Kaybolan Gradyanlar]{.kicker}

<!--en:451e39b2-->
$P = (0.6, 0.3, 0.1)$ ile $Q = (0.2, 0.5, 0.3)$ ($\chi^2 = 1.0133$) üzerinde gradyan çıkışıyla bir $\chi^2$ eleştirmeni eğitmek değişimsel sınırın iki yapısal kısıtını açığa çıkarır:

<!--en:56b2d661-->
::: {.slide title="Çekişmeli Eleştirmen Sınırlarının Pratik Tuzakları (Devamı)"}

<!--en:db4d022c-2-->
[Eksik Tahmin ve Kaybolan Gradyanlar]{.kicker}

<!--en:a8ecc767-->
- **Aşağı yönlü yanlılık ve ayrık destekte doygunluk:** Optimal olmayan her eleştirmen ($2T^\star$ dahil $T \neq T^\star$) $D_f$ değerini $\tfrac14\mathbb{E}_Q[(T - T^\star)^2]$ kadar düşük tahmin eder; ayrık desteklerde $T^\star$ sabittir (veride $f'(\infty)$, model örneklerinde $f'(0)$) ve üretece sıfır gradyan verir.

<!--en:8a0fca79-->
::: {.slide title="Kavram Kontrolü: f-Iraksamaları, Pinsker ve Eleştirmenler"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:46195ee5-->
Aşağıdaki üç hesaplamayı adım adım yapın:

<!--en:8607d451-->
1. **Elle hesaplama:** $P = (0.6, 0.3, 0.1)$ ve $Q = (0.2, 0.5, 0.3)$ için $\textrm{TV}(P, Q)$ ve Pearson $\chi^2(P \| Q)$ değerlerini hesaplayın. $\chi^2(P \| Q)$ toplamına hangi sonuç baskın çıkar ve neden?

<!--en:36c84f7d-->
2. **Yapay zekâ metin algılayıcısı tavanı:** İnsan metni $P$ ile LLM metni $Q$ dağılımlarının $D_{\textrm{KL}}(P \| Q) = 0.02\text{ nats}$ koşulunu sağladığını varsayın. $50/50$ oranlı bir karışımda tek örneklemli herhangi bir algılayıcının ulaşabileceği en yüksek doğruluk nedir? Metni bir öznitelik çıkarıcıdan geçirmek işe yarar mı?

<!--en:1e76f097-->
3. **Bir eleştirmen puanını yorumlamak:** $f^*(t) = t + t^2/4$ biçimindeki $\chi^2$ eşleniğiyle eğitilen bir eleştirmen, taze bir ayrılmış test kümesi üzerinde $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)] = 0.70$ raporluyor. Gerçek $\chi^2(P \| Q)$ hakkında ne sonuca varabilirsiniz?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:74040711-->
1. **TV ve $\chi^2$:** $\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.40$ ($A^\star = \{1\}$ kümesinde ulaşılır). $\chi^2 = \frac{0.4^2}{0.2} + \frac{0.2^2}{0.5} + \frac{0.2^2}{0.3} = 0.80 + 0.08 + 0.133 = 1.0133$; $\chi^2$ hesabı $q_1 = 0.2$ değerine böldüğü için sonuç $1$ tek başına $0.80$ katkı sağlar.

<!--en:28134c63-->
2. **Algılayıcı tavanı:** Pinsker eşitsizliği gereği $\textrm{TV}(P, Q) \le \sqrt{0.02/2} = 0.10$ olur, dolayısıyla en yüksek doğruluk $\tfrac12(1 + \textrm{TV}) \le 55\%$ düzeyindedir. Veri işleme eşitsizliği uyarınca hiçbir öznitelik çıkarıcı $D_{\textrm{KL}}$ veya $\textrm{TV}$ değerini artıramaz.

<!--en:6b89d838-->
3. **Eleştirmen sınırı:** Taze örneklemler üzerinde beklentide $\chi^2(P \| Q) \ge 0.70$ geçerlidir: bu belgelenmiş bir alt sınırdır, ancak $T \neq T^\star$ ise gerçek değer çok daha büyük olabilir (gerçek değerin $1.0133$ olduğu gradyan çıkışımızın 5. adımında olduğu gibi).

<!--en:9bc079c4-->
::: {.slide title="Özet: f-Iraksaması Ailesi ve Dual Gösterimler"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:ed3ddf33-->
| Kavram / araç | Matematiksel biçim | Temel özellik / teorem | Derin öğrenmedeki rolü ve uyarı |

<!--en:55389cd3-->
| **$f$-ıraksaması** | $D_f(P \| Q) = \mathbb{E}_Q[f(p/q)]$ | Jensen ile $D_f \ge 0$; yerel olarak $D_f \approx \tfrac12 f''(1)\chi^2$ | KL, ters KL, $\chi^2$, Hellinger, TV ve JS'yi birleştirir; ayrık desteklerde $f(0)+f'(\infty)$ değerinde donar |

<!--en:270c333f-->
| **İleri ve ters KL** | $\mathbb{E}_P[\log(p/q)]$ karşısında $\mathbb{E}_Q[\log(q/p)]$ | İleri yönde $f'(\infty) = \infty$, ters yönde $f(0) = \infty$ | İleri KL (MLE) tüm modları kapsar; ters KL (VI) tek bir moda kilitlenir ve varyansı düşük tahmin eder |

<!--en:ebb109ef-->
| **Toplam değişim (TV)** | $\tfrac12\|p-q\|_1 = \sup_A |P(A)-Q(A)|$ | Optimal 1 örneklemli test doğruluğu $\tfrac12(1 + \textrm{TV})$ | $[0, 1]$ aralığında gerçek metrik; ayrık desteklerde $1$ değerinde doyuma ulaşır |

<!--en:0cdbbbb2-->
| **Pinsker eşitsizliği** | $\textrm{TV}(P, Q) \le \sqrt{\tfrac12 D_{\textrm{KL}}(P \| Q)}$ | $P \to Q$ iken keskin $1/2$ sabiti; tersi geçerli değildir | PPO'daki KL güven bölgelerini en kötü durum olay sınırlarına dönüştürür |

<!--en:ab02c584-->
| **Veri işleme** | $D_f(P\kappa \| Q\kappa) \le D_f(P \| Q)$ | Her $\kappa(y \mid x)$ kanalı altında daralma | Öznitelik ıraksamaları girdi ıraksamalarını alttan sınırlar; ölçek değişmezliği sağlar |

<!--en:f32d6c05-->
| **Fenchel eleştirmen sınırı** | $D_f(P \| Q) \ge \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ | $T^\star = f'(p/q)$ için sıkı; GAN için $2\,\textrm{JS} - \log 4$ | Yalnızca örneklemlerle çekişmeli eğitimi ($f$-GAN) mümkün kılar ama kusurlu $T$ için aşağı yanlıdır |
