<!--en:8bc79012-->
# Üstel Aile

<!--en:2b826c43-->
Doğrusal regresyon, lojistik regresyon ve softmax regresyonunun her biri farklı bir kayıp fonksiyonunu en aza indirir. Yine de bu kayıpların model ağırlıklarına göre türevini aldığımızda üçü de bire bir aynı eğitim kuralını verir: tahmin ile gözlem arasındaki farkla çarpılmış girdi. Görünüşte birbirinden ayrı üç türetim tek bir formülde birleştiğinde altta genellikle tek bir ortak yapı yatar. Her dağılımın ortalaması ve varyansının kendine özgü zekice bir cebirsel numara gerektirdiği :numref:`sec_mdl-distributions` kataloğu da aynı kuşkuya işaret eder.

<!--en:87ff74cf-->
Bu bölüm boyunca ele aldığımız ve 13 atışta 9 kez tura gelen madeni parayı düşünelim. Tura olasılığının doğal tahmini $9/13\approx0.69$ değeridir. Aynı 13 atışa yalnızca bir *ek girdi* (bias) terimi içeren bir lojistik regresyon modeli uydurursak model $9/13$ değerine dolaylı bir yoldan ulaşır: son katmanı $\log(9/4)\approx0.81$ log-bahis oranını hesaplar ve bir sigmoid fonksiyonu bu sayıyı geri $9/13$ değerine eşler. Doğrudan olasılıkla çalışmak yerine neden log-bahis oranı üzerinden bu dolambaçlı yola giriyoruz?

<!--en:eabb1d2a-->
Tek bir fikir her iki bilmeceyi de açıklar. Kataloğumuzdaki neredeyse her dağılım, parametrelerin yalnızca birkaç veri istatistiğinin doğrusal birleşiminin üsteli aracılığıyla girdiği tek bir kanonik formda yazılabilir. Bu yapıya sahip dağılımlar *üstel aileyi* oluşturur ve bir madeni para için üste oturan parametre tam olarak log-bahis oranıdır. Dikkat çekici biçimde dört merkezi özellik yalnızca bu formdan doğar: ortalama ve varyans tek bir fonksiyonun ilk iki türevinden ibarettir; maksimum olabilirlik, gradyanı her zaman tahmin eksi gözlem olan dışbükey bir optimizasyon problemine dönüşür; sınıf etiketlerini modellediğimizde softmax kendiliğinden ortaya çıkar ve aynı formdaki bir önsel yalnızca sayımları toplayarak güncellenir.

<!--en:07fb0f7f-->
Derin öğrenme açısından ikinci özellik temel sonuçtur, birincisi ise onu kanıtlayan araçtır (:numref:`subsec_mdl-moment-matching` ve :numref:`subsec_mdl-glm`). İkisi birlikte bize sayım gibi yeni bir etiket türüyle hangi kayıp fonksiyonunu eşleştireceğimizi ve bir paranın her atışta tura gelmesinde olduğu gibi maksimum olabilirlik uyumunun ne zaman hiçbir sonlu çözüme sahip olmadığını söyler. Bu bölümün iki kısmı ilk okumada atlanabilir: üstel formun nereden geldiğini açıklayan maksimum entropi türetimi (:numref:`subsec_mdl-max-entropy-derivation`) ile softmax fonksiyonunun gürültülü seçimler ve istatistiksel fizikten gelen alternatif türetimleri.

<!--en:c1b046d8-->
## Pek Çok Dağılım İçin Tek Bir Form

<!--en:2db131ca-->
Kataloğumuzdaki en basit dağılımla, yani tek bir para atışıyla başlayalım ve log-bahis oranı tek başına ortaya çıkana dek onu yeniden yazalım. Bu küçük cebirsel adım genel formun neye benzemesi gerektiğini bize gösterecektir.

<!--en:3b52c6d0-->
### Üstel Formda Bernoulli

<!--en:b576acb9-->
Tura olasılığı $p$ olan bir para $p$ olasılıkla tura ($x=1$) ve $1-p$ olasılıkla yazı ($x=0$) gelir. Önceki bölümde her iki durumu tek bir $p^x(1-p)^{1-x}$ ifadesinde yazmıştık. $x$ sonucu ile $p$ parametresinin nasıl etkileştiğini görmek için logaritma alın ve $x$ içeren terimleri gruplayın:

<!--en:b91082d3-->
İki rolün ne kadar temiz ayrıldığına dikkat edin: sonuç yalnızca $\log\frac{p}{1-p}$ log-bahis oranıyla çarpılan $x$ üzerinden girerken ikinci terim yalnızca $p$ değerine bağlıdır. Log-bahis oranına bir ad verelim, $\eta=\log\frac{p}{1-p}$ diyelim ve ikinci terimi $\eta$ cinsinden yeniden yazalım. $p$ için çözmek $p=e^\eta/(1+e^\eta)$, dolayısıyla $1-p=1/(1+e^\eta)$ ve $\log(1-p)=-\log(1+e^\eta)$ verir. Her iki tarafın üssünü almak şunu verir:

<!--en:1ef41930-->
Paranın olasılığı artık $x$ değişkeninin doğrusal bir fonksiyonunun eksi $x$ değerine hiç bağlı olmayan bir terimle farkının üstelidir. Bu ikinci terim normalleştirme sabitinden ibarettir: normalleştirilmemiş iki ağırlık $e^{0}=1$ ile $e^\eta$ olup toplamları $1+e^\eta$ eder.

<!--en:f9561e8e-->
Bu ifadedeki üç bileşen bölüm boyunca tekrar karşımıza çıkacaktır. $T(x)=x$ *istatistiği*, sonucun önem taşıyan kısmıdır. $\eta$ *doğal parametresi* onu çarpar; Bernoulli dağılımı için bu, *logit* olarak da bilinen log-bahis oranıdır. Son olarak $A(\eta)=\log(1+e^\eta)$ *log-bölüşüm fonksiyonu*, normalleştirme sabitinin logaritmasıdır; bu fonksiyonu *softplus* olarak tanıyabilirsiniz. Daha önceki değişken değiştirmemizi tersten okursak,

<!--en:0cc4b161-->
Dolayısıyla lojistik regresyonun sigmoid fonksiyonu, paranın doğal parametresinden ortalamasına giden dönüşümden başka bir şey değildir. Onu kimsenin icat etmesi gerekmemiştir.

<!--en:4e89b38b-->
Ortak para örneğimizde $9/13$ ampirik olasılığı şu doğal parametreye karşılık gelir:

<!--en:42a0731c-->
ve sigmoid onu doğrudan geri götürür: $\operatorname{sigmoid}(\log\frac94)=\frac{9/4}{1+9/4}=\frac{9}{13}$. Az sonra $\hat\eta$ değerinin neden log-bahis oranının maksimum olabilirlik tahmini olduğunu ve kaybın $\hat\eta$ çevresindeki eğriliğinin bu tahminin ne kadar belirsiz olduğu hakkında bize ne söylediğini göreceğiz.

<!--en:536cf90c-->
### Tanım ve Üyeler

<!--en:86e7a195-->
Bernoulli dağılımını yeniden yazışımızın üç hareketli parçası vardı: verinin bir istatistiği, onu çarpan bir parametre ve bir normalleştirici. Her sonuca parametreden bağımsız sabit bir ağırlık tanıyarak aynı anda birkaç istatistiğe genelleştirme yapmak, kataloğumuzun büyük bölümünü yakalayan tek bir şablon verir.

<!--en:18de9a23-->
Bir dağılım ailesinin olasılık kütle veya yoğunluk fonksiyonu aşağıdaki biçimde yazılabiliyorsa bu aile bir *üstel ailedir*:

<!--en:df4eb014-->
Bu formda veri ile parametreler yalnızca $\boldsymbol\eta^\top T(\mathbf x)$ iç çarpımı aracılığıyla etkileşir. $h(\mathbf x)\ge0$ *taban ölçüsü*, parametrelerden bağımsız olarak her sonuca sabit bir ağırlık atar ve $h>0$ bölgesi dağılımın desteğini tanımlar. $\boldsymbol\eta\in\mathbb R^d$ *doğal parametreleri* ayarlanabilir parametrelerdir; $T(\mathbf x)\in\mathbb R^d$ *yeterli istatistikleri* ise bunların çarptığı veri öznitelikleridir. *Log-bölüşüm fonksiyonu*, normalleştirme sabitinin logaritmasıdır:

<!--en:f677e5c1-->
sürekli yoğunluklar için integral, ayrık $\mathbf x$ için toplam kullanılır. Yalın bir ifadeyle $A$, :eqref:`eq_mdl-exp_family` ifadesinin integralini veya toplamını bire eşitleyen sabittir ve geçerli doğal parametreler $A(\boldsymbol\eta)$ değerinin sonlu kaldığı parametrelerdir. Bernoulli dağılımı $h(x)=1$, $T(x)=x$ ve $A(\eta)=\log(1+e^\eta)$ özel durumudur.

<!--en:47709c82-->
$T(\mathbf x)$ özniteliklerine neden *yeterli* denir? Çünkü verinin bize $\boldsymbol\eta$ hakkında söyleyebileceği her şeyi barındırırlar. $n$ bağımsız gözlem için bileşik olabilirlik şöyle çarpanlarına ayrılır:

<!--en:9bd2ca60-->
Parametreler veriye yalnızca $\sum_i T(\mathbf x_i)$ toplamı üzerinden temas eder. Aynı toplamı paylaşan herhangi iki veri kümesi, birbirinden yalnızca $\boldsymbol\eta$ parametresinden bağımsız sabit bir çarpan kadar ayrılan olabilirlikler üretir; dolayısıyla aynı parametre tahminlerini verir. Bir madeni para için bu toplam toplam tura sayısından ibarettir. 13 atışın herhangi bir permütasyonu her olasılık değeri altında aynı olasılığa sahiptir; bu yüzden 9 atışın tura geldiğini öğrendiğimizde bunların hangi sırayla göründüğü para hakkında hiçbir ek bilgi katmaz.

<!--en:146d02a0-->
Parçaları :eqref:`eq_mdl-exp_family` ile eşleştirmek ailenin diğer üyelerini hızla ortaya çıkarır. $\lambda$ hızlı bir Poisson dağılımında $k$ olayın olasılığı $\frac{\lambda^k e^{-\lambda}}{k!}=\frac{1}{k!}\exp(k\log\lambda-\lambda)$ olduğundan doğrudan $h(k)=1/k!$, $T(k)=k$, $\eta=\log\lambda$ ve $A(\eta)=e^\eta=\lambda$ okunur. Ortalaması ve varyansı bilinmeyen bir Gauss dağılımı iki istatistiğe ihtiyaç duyar. Üssündeki kareyi açıp $x$ ve $x^2$ terimlerini toplamak şunu verir:

<!--en:ff94da24-->
dolayısıyla $T(x)=(x,x^2)^\top$ ve $h(x)=1/\sqrt{2\pi}$ olur. İkinci doğal parametrenin kesinlikle negatif olması gerektiğine dikkat edin: $\eta_2<0$ iken $e^{\eta_2 x^2}$ çarpanı Gauss dağılımının hızlı kuyruk azalmasını sağlarken, $\eta_2\ge0$ için $A$ normalleştirme integrali ıraksar. :numref:`tab_mdl-exp-family-members` bu dağılımları ve diğer birkaç yaygın üyeyi bir araya getirir.

<!--en:cfaffde1-->
:Üstel ailenin üyeleri. Her satırda olasılık veya yoğunluk $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$ biçimindedir; binom dağılımı sabit bir $n$ deneme sayısı, Laplace dağılımı ise sabit bir $\mu$ konumu gerektirir.

<!--en:a55d4b51-->
| dağılım | $h(\mathbf x)$ | $T(\mathbf x)$ | $\boldsymbol\eta$ | $A(\boldsymbol\eta)$ |

<!--en:8db143d3-->
| Bernoulli($p$) | $1$ | $x$ | $\log\frac{p}{1-p}$ | $\log(1+e^\eta)$ |

<!--en:dc56212e-->
| Binom($n,p$) | $\binom nx$ | $x$ | $\log\frac{p}{1-p}$ | $n\log(1+e^\eta)$ |

<!--en:21b7fc9d-->
| Poisson($\lambda$) | $1/k!$ | $k$ | $\log\lambda$ | $e^\eta$ |

<!--en:8c9ad817-->
| Kategorik, one-hot $\mathbf y$ | $1$ | $\mathbf y$ | logitler $\mathbf z$ | $\log\sum_k e^{z_k}$ |

<!--en:bbbfc8e0-->
| Üstel($\lambda$) | $x\ge0$ için $1$ | $x$ | $-\lambda$ | $-\log(-\eta)$ |

<!--en:0ee9af8a-->
| Laplace($\mu,b$) | $1$ | $\lvert x-\mu\rvert$ | $-1/b$ | $\log(-2/\eta)$ |

<!--en:9ec2eb22-->
Kategorik satırı sınıf olasılıklarını logitler üzerinden ifade ederek kökenlerini :numref:`subsec_mdl-softmax-origins` içinde inceleyeceğimiz softmax fonksiyonunu doğurur. İki üye daha yüksek boyutlarda yaşar: yeterli istatistikleri $\mathbf x$ ile $\mathbf x\mathbf x^\top$ ve doğal parametreleri $\boldsymbol\Sigma^{-1}\boldsymbol\mu$ ile $-\frac12\boldsymbol\Sigma^{-1}$ olan çok değişkenli Gauss dağılımı ve sabit çekiliş sayılı multinom dağılımı. $h$, $\boldsymbol\eta$ ve $T$ arasındaki paylaşımın biricik olmadığını aklınızda tutun. İleride önem taşıyacak tek fazlalık kategorik satırında yatar: bir one-hot vektörünün $K$ elemanının toplamı her zaman bire eşit olduğundan $K$ logitten biri fazlalıktır (:numref:`subsec_mdl-moment-matching`).

<!--en:28675ccd-->
### Ailenin Dışındaki Dağılımlar

<!--en:a3f2c92c-->
Her dağılım :eqref:`eq_mdl-exp_family` kalıbına sığmaz ve iki klasik istisna aydınlatıcı biçimde farklı nedenlerle dışarıda kalır.

<!--en:3051d62e-->
İlk olarak yoğunluğu $[0,\theta]$ üzerinde $1/\theta$ ve dışarıda sıfır olan $U(0,\theta)$ tekdüze dağılımını ele alalım. Burada desteğin kendisi $\theta$ parametresiyle birlikte hareket eder. Buna karşılık her üstel ailede üstel çarpan hiçbir zaman sıfırlanmadığı için destek, yani $h>0$ kümesi sabittir. Hareketli destek tahmin işini kökten değiştirir. Üç çekiliş gözlemlediğimizi varsayalım: $0.1$, $0.2$ ve $0.9$. Olabilirlik $\theta\ge0.9$ iken $\theta^{-3}$ ve $\theta<0.9$ iken $0$ olur (daha küçük bir $\theta$ değeri $0.9$ gözlemini asla üretemezdi); dolayısıyla maksimum olabilirlik tahmini örneklem maksimumu olan $\hat\theta=\max_i x_i=0.9$ değeridir.

<!--en:01d0b203-->
Az sonra kanıtlayacağımız üzere bir üstel ailenin içinde maksimum olabilirlik her zaman yeterli istatistiğin model ortalamasını örneklem ortalamasına eşitler. Bu tarifi burada uygulamak $\theta/2$ ortalamasını $\bar x=0.4$ değerine eşitleyerek $\theta=0.8$ verir; oysa bu değer altında gözlenen $0.9$ çekilişi olanaksızdır. Tekdüze olabilirlik veriye bir toplam yerine maksimumları üzerinden bağlı olduğu için bu bölümün düzeneği burada işlemez. :numref:`sec_mdl-maximum_likelihood` içindeki Alıştırma :exref:`ex_mdl-maximum-likelihood-moving-support`, örneklem büyüklüğü arttıkça bu iki tahmin edicinin nasıl davrandığını karşılaştırır.

<!--en:5d7dce8a-->
Ağır kuyruklu dağılımlar ikinci bir nedenle ailenin dışında kalır. *Student $t$* dağılımı, kesinliği $1/\sigma^2$ rastgele olan bir Gauss dağılımı alınarak doğar; bu kesinlik üzerinden ortalama almak hızla azalan $e^{-x^2}$ kuyruklarının yerine polinom kuyruklar koyar (yoğunluğunu Alıştırma :exref:`ex_mdl-distributions-student-t` türetir). Birim ölçek ve $\nu$ serbestlik derecesiyle $n$ gözlemin olabilirliği, verinin sabit sayıda hiçbir toplamına sıkıştırılamayan $\bigl(1+(x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$ çarpanlarının bir çarpımıdır. Nitekim Pitman, Koopman ve Darmois'nın klasik bir teoremi, sabit destekli düzenli aileler arasında yalnızca üstel ailelerin sabit boyutlu bir yeterli istatistiğe sahip olduğunu söyler :cite:`Darmois.1935,Koopman.1936,Pitman.1936`.

<!--en:4faaf7be-->
Uygulamadaki bir sonuç olarak, her üstel aile için geçerli olduğunu kanıtlayacağımız negatif log-olabilirliğin dışbükeyliği ailenin dışında bozulabilir. Bir Student $t$ dağılımında veri birbirinden iyi ayrılmış iki kümeye düştüğünde $\mu$ konumu için negatif log-olabilirlik her kümenin yakınında ayrı bir yerel minimum geliştirir.

<!--en:d5404ca4-->
## Maksimum Entropi

<!--en:af6bb889-->
Şimdiye dek üstel form yalnızca tanıdık dağılımları yeniden yazmamızla ortaya çıktı. Daha derin bir soru bu formun en başta nereden geldiğini sorar. Rastgele bir büyüklük hakkında bildiğimiz tek şeyin birkaç istatistiğinin ortalama değeri olduğunu varsayalım. Hangi dağılımı seçmeliyiz? Dikkat çekici biçimde bu ortalamaların ötesinde hiçbir şey varsaymayan dağılım her zaman üstel ailenin bir üyesidir.

<!--en:7663b62d-->
### Entropi ve Hileli Bir Zar

<!--en:a73fb297-->
"Ortalamaların ötesinde hiçbir şey varsaymaz" ifadesini kesinleştirmek için bir dağılımın ne kadar yayılmış, yani ne kadar az bağlayıcı olduğunu ölçmenin bir yoluna ihtiyacımız vardır. Sonlu bir küme üzerindeki $p=(p_1,\dots,p_K)$ dağılımı için *entropi*,

<!--en:1e129d82-->
olup $0\log0=0$ uzlaşımıyla nat cinsinden ölçülür. Her terim $k$ sonucunun $-\log p_k$ şaşkınlığını kendi olasılığıyla ağırlıklandırır; dolayısıyla entropi doğrudan ortalama şaşkınlıktır. Adil altı yüzlü bir zar her yüze $\log6$ şaşkınlık atar ve $\log6\approx1.79$ nat entropi verir. Her zaman altı gelen bir zar ise hiçbir şaşkınlık barındırmaz ve entropisi $0$ olur. $K$ sonuç üzerindeki tüm dağılımlar arasında en büyük olası entropiye ($\log K$) tekdüze dağılım ulaşır; bu gerçeği birazdan kanıtlayacağız.

<!--en:e3ee0141-->
E. T. Jaynes problemi somut bir bulmacayla çerçeveledi :cite:`Jaynes.1957`. Birinin size altı yüzlü bir zarın ortalamasının $3.5$ yerine $4.5$ olduğunu söylediğini ve başka hiçbir bilgi vermediğini varsayalım. $\{1,\dots,6\}$ üzerinde ortalaması $4.5$ olan pek çok dağılım vardır. $3$ üzerine $1/2$ ve $6$ üzerine $1/2$ olasılık koymak bunlardan biridir; ne var ki bu seçim bize söylenenlerde hiçbir dayanağı olmayan biçimde $1$, $2$, $4$ ve $5$ yüzlerinin asla gelemeyeceğini iddia eder. Entropisi yalnızca $\log2\approx0.69$ düzeyindedir.

<!--en:5f173b7d-->
Jaynes'in *maksimum entropi ilkesi*, bilinen ortalamalarla eşleşen tüm dağılımlar arasından en büyük entropiye sahip olanı, yani bilgimizle tutarlı en az bağlayıcı seçimi alır. Kanıtlamadan önce yanıtı ifade edelim. Biricik maksimize edici, tekdüze dağılımın bir *üstel eğimidir*:

<!--en:115b6a04-->
burada $\eta$, ortalama $4.5$ değerine eşit olacak biçimde ayarlanır. Üçler ve altılar üzerinde yoğunlaşan dağılım bu ortalamayı tutturmak için adil zarın $1.79$ natlık entropisinin $\log6-\log2\approx1.10$ kadarından vazgeçmişti. Aşağıdaki kodu çalıştırmadan önce durup üstel eğimin ne kadar entropiden feragat etmesi gerektiğini tahmin edin. Eğimin ortalaması $\eta$ ile monoton olarak arttığından basit bir ikiye bölme araması $\eta$ değerini tam olarak bulur.

<!--en:9396c2f1-->
Ortaya çıkan dağılım yüzler boyunca geometriktir: her yüz, bir altındaki yüzden $e^{0.371}\approx1.45$ kat daha olasıdır. Entropisi $1.61$ nat olup adil zara kıyasla yalnızca $0.18$ nat kaybeder ve $\eta=0$ koymak adil zarı geri verir. :numref:`fig_mdl-prob-maxent-die`, üç farklı hedef ortalama için üstel eğimleri karşılaştırır.

<!--en:729f115b-->
![Ortalama atışı $3.5$, $4.5$ ve $5.5$ değerlerinde sabitlenmiş (siyah üçgenler) bir zarın maksimum entropili dağılımları. Her biri tekdüze dağılımın $p_k\propto e^{\eta k}$ biçimindeki bir üstel eğimidir; istenen ortalama yükseldikçe $\eta$ eğimi büyür ve $H$ entropisi düşer.](../img/mdl-prob-maxent-die.svg)

<!--en:6460058c-->
Bu eğimin şimdiden altı yüz üzerinde $h\equiv1$, $T(k)=k$ istatistiği ve $\eta$ doğal parametresiyle :eqref:`eq_mdl-exp_family` üstel aile formuna sahip olduğuna dikkat edin. Bir istatistiğin ortalamasını sabitleyip entropiyi maksimize etmek bizi doğrudan o istatistiğin bir katının üsteline götürdü. Bu, zara özgü bir rastlantı değildir.

<!--en:b412bcee-->
### Maksimum Entropi Önermesi

<!--en:3b915aec-->
Genel teoremi ifade etmek için entropinin küçük bir genişletmesine ihtiyacımız vardır; çünkü bazı sonuç uzayları doğal başlangıç ağırlıkları taşır. Bir $q$ dağılımı ve bir $h$ taban ölçüsü için $h$ ölçüsüne göre *göreli entropi*,

<!--en:8b1b8fd5-->
biçiminde ayrık sonuçlar için tanımlanır; sürekli yoğunluklarda toplamın yerini integral alır. $h\equiv1$ seçmek yukarıda tanımlanan olağan entropiyi geri verir.

<!--en:cd9c22a7-->
İspat, herhangi bir aday $q$ dağılımını doğrudan üstel ailenin bir $p$ üyesiyle karşılaştırır. Aynı uzay üzerinde $q(\mathbf x)>0$ olan her yerde $p(\mathbf x)>0$ koşulunu sağlayan iki $p$ ve $q$ dağılımı verildiğinde, $q$ dağılımının $p$ dağılımından *Kullback-Leibler ıraksaması*, $q>0$ olan sonuçlar üzerinden toplanan $D_{\textrm{KL}}(q\|p)=\sum q\log(q/p)$ veya yoğunluklar için karşılık gelen integraldir :cite:`Cover.Thomas.1999`. :numref:`sec_mdl-information_theory` entropiyi ve bu ıraksamayı derinlemesine inceler. Burada ihtiyacımız olan tek şey tek bir teğet doğrusuyla kanıtlanan temel bir eşitsizliktir: logaritma içbükey olduğundan her $u>0$ için $\log u\le u-1$ sağlanır ve eşitlik yalnızca $u=1$ noktasında gerçekleşir (:numref:`fig_mdl-prob-gibbs-tangent`).

<!--en:5256800a-->
![$\log u\le u-1$ teğet doğrusu sınırı. İçbükey logaritma (mavi eğri), her $u>0$ için $u=1$ noktasındaki teğetinin (turuncu doğru) altında kalır ve ona yalnızca bu noktada değer.](../img/mdl-prob-gibbs-tangent.svg)

<!--en:d3831096-->
**Lemma (Gibbs eşitsizliği).** *Kullback-Leibler ıraksaması hiçbir zaman negatif değildir,*

<!--en:3ad9ecc7-->
*ve eşitlik ancak ve ancak $q=p$ olduğunda sağlanır.*

<!--en:006d5240-->
**İspat.** $u=p(\mathbf x)/q(\mathbf x)$ seçimiyle $\log u \le u-1$ teğet doğrusu sınırını uygulayın ve $q(\mathbf x)>0$ olan tüm sonuçlar üzerinden toplayın:

<!--en:1831a734-->
İlk eşitsizlikte eşitlik sağlanması, $q>0$ olan her yerde $p=q$ olmasını gerektirir. Bu da $\sum_{q>0}p=1$ sonucunu zorunlu kılarak $q$ desteğinin dışında $p$ için hiçbir olasılık kütlesi bırakmaz; dolayısıyla her yerde $p=q$ olur. $\blacksquare$

<!--en:3094e2ff-->
**Önerme (maksimum entropi).** *$p(\mathbf x)=h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$ bir üstel ailenin üyesi, $q$ ise $h$ fonksiyonunun sıfırlandığı her yerde sıfırlanan, sonlu bir $\mathbb{E}_q[T(\mathbf x)]$ ortalama istatistiğine sahip olan ve bu ortalamada $p$ ile eşleşen ($\mathbb{E}_q[T(\mathbf x)]=\mathbb{E}_p[T(\mathbf x)]$) herhangi bir dağılım (sürekli durumda yoğunluğa sahip) olsun. O halde $H_h[q]\le H_h[p]$ olur ve eşitlik ancak ve ancak $q=p$ olduğunda sağlanır.*

<!--en:34e90e8d-->
**İspat.** $H_h[q]$ içindeki logaritmayı araya $p$ yerleştirerek ayırın: $\log\frac qh=\log\frac qp+\log\frac ph$. İlk terim, $h>0$ olan her yerde $p>0$ sağlandığından uygulanabilen Gibbs eşitsizliği uyarınca $-D_{\textrm{KL}}(q\|p)\le0$ verir. İkinci terim yeterli istatistikte doğrusaldır ($\log\frac ph=\boldsymbol\eta^\top T-A(\boldsymbol\eta)$); dolayısıyla $q$ yalnızca $T$ ortalaması üzerinden girer:

<!--en:f1011b40-->
Ortadaki eşitlik ortalama kısıtını kullanır, sonuncusu ise aynı hesabı $q$ yerine $p$ koyarak tekrarlar. İki terimi birleştirmek $H_h[q]=H_h[p]-D_{\textrm{KL}}(q\|p)\le H_h[p]$ sonucunu verir ve eşitlik yalnızca $q=p$ iken sağlanır. $\blacksquare$

<!--en:998eab3a-->
Kilit adım ikincisidir: $\log(p/h)$, $T$ cinsinden doğrusal olduğundan çapraz terim $q$ dağılımına yalnızca kısıtın sabit tuttuğu $\mathbb{E}_q[T]$ üzerinden bağlıdır. Yalın bir ifadeyle, *üstel ailenin bir üyesi ortalama kısıtlarını ne zaman sağlarsa, bu kısıtları sağlayan tüm dağılımlar arasında en büyük entropiye sahip biricik dağılımdır*. Dikkat çekici biçimde hiçbir Lagrange çarpanına gerek duyulmaz ve ispat salt bir durağan noktayı değil, küresel bir maksimumu belgeler.

<!--en:f0f1a02a-->
Hileli zar için $\eta\approx0.371$ parametreli eğim, $h\equiv1$ ve $T(k)=k$ olan aileye aittir ve ortalaması $4.5$ olduğundan biricik maksimize edicidir. Tanıdık üç dağılım doğrudan sonuç olarak çıkar:

<!--en:3798277c-->
* *Kısıtsız durum* ($T\equiv0$): her $q$ kabul edilebilirdir ve $h$ sonlu bir toplama sahip olduğu sürece maksimize edici $p\propto h$ olur. Sonlu bir küme üzerinde $h\equiv1$ iken bu, $\log K$ entropili tekdüze dağılımdır; adil zar $K=6$ durumudur.

<!--en:374039aa-->
* *$\mathbb R$ üzerinde ortalama ve varyans*: $T(x)=(x,x^2)$ ve sabit $h$ ile maksimize edici Gauss dağılımıdır. Sabit bir $h$, $H_h$ değerini sabit bir sayı kadar kaydırdığından, belirlenmiş bir ortalama ve varyansa sahip tüm yoğunluklar arasında en büyük entropiye Gauss dağılımı sahiptir.

<!--en:cedb4cf7-->
* *$\{0,1,2,\dots\}$ sayımları üzerinde $T(k)=k$ ile ortalama*: $h(k)=1/k!$ almak, $m$ ortalamalı $H_h$ maksimize edicisini $\lambda=m$ hızlı Poisson dağılımı yaparken, $h\equiv1$ almak $r=m/(1+m)$ ile $p_k=(1-r)r^k$ geometrik dağılımını verir. Alıştırma :exref:`ex_mdl-distributions-max-entropy-integers` içinde incelendiği üzere hangi dağılımın ortaya çıkacağına taban ölçüsü karar verir.

<!--en:4477359b-->
Ailenin bir üyesinin kısıtları sağladığı hipotezini göz ardı etmemeye dikkat edin. Tüm $\mathbb R$ üzerinde $h\equiv1$ ile yalnızca $m$ ortalamasını sabitlediğimizi varsayalım. $e^{\eta x}$ aday yoğunluğu hiçbir $\eta$ için $\mathbb R$ üzerinde integrallenebilir değildir; dolayısıyla aileden hiçbir üye mevcut değildir. Zaten hiçbir maksimize edici de yoktur: $\mathcal N(m,s^2)$ Gauss dağılımı $m$ ortalamasına ve $s\to\infty$ iken sınırsız büyüyen $\frac12\log(2\pi e s^2)$ entropisine sahiptir.

<!--en:a2e4d3cd-->
## Log-Bölüşüm Fonksiyonu

<!--en:6a878855-->
:numref:`sec_mdl-distributions` kataloğunda her ortalama ve varyans kendine özgü bir numara gerektiriyor gibi görünüyordu: Bernoulli için $X^2=X$, binom için bağımsız atışların toplamı, Poisson için seride indis kaydırma ve Gauss için kısmi integrasyon. Üstel ailenin içinde tüm bu hesaplar tek bir işleme çöker: $A$ log-bölüşüm fonksiyonunun türevini almak. Birinci türev ortalamayı, ikinci türev varyansı verir ve bire bir aynı fonksiyon maksimum olabilirliği yönetir.

<!--en:b49a1e74-->
### Moment Özelliği

<!--en:2e519c27-->
$A(\boldsymbol\eta)$ değerinin, $\exp(\boldsymbol\eta^\top T(\mathbf x))$ üstellerinin bir integralinin veya toplamının logaritması olduğunu hatırlayın. Böyle bir logaritmanın türevini almak, $\mathbf x$ olasılığıyla ağırlıklandırılmış bir $T(\mathbf x)$ çarpanını aşağı indirir; bu ifade doğrudan $T$ beklentisidir.

<!--en:7bd98881-->
**Önerme (yeterli istatistiklerin ortalaması).** *:eqref:`eq_mdl-exp_family` biçimindeki bir üstel aile dağılımı için,*

<!--en:d509ff8f-->
**İspat.** :eqref:`eq_mdl-log_partition` ifadesinin integral işareti altında türevini alın. Türev ile integralin bu yer değiştirmesi, $A(\boldsymbol\eta)<\infty$ koşulunu sağlayan doğal parametreler kümesinin iç bölgesinde geçerlidir :cite:`Folland.1999`; bu küme dışbükeydir (Hölder eşitsizliği gereği) ve buradan itibaren $\boldsymbol\eta$ parametresini bu iç bölgede alıyoruz. $Z(\boldsymbol\eta)=e^{A(\boldsymbol\eta)}=\int h(\mathbf x)e^{\boldsymbol\eta^\top T(\mathbf x)}d\mathbf x$ yazarsak zincir kuralı $\nabla A = (\nabla Z)/Z$ verir; burada

<!--en:88381bad-->
$Z=e^{A}$ değerine bölmek $e^{-A}$ çarpanını integralin içine taşır ve :eqref:`eq_mdl-exp_family` yoğunluğunu tamamlar:

<!--en:86caf876-->
Aynı yer değiştirme altında $\nabla A=(\nabla Z)/Z$ ifadesinin ikinci kez türevini almak yeterli istatistiklerin kovaryans matrisini üretir:

<!--en:7d832733-->
Kısacası $A$ fonksiyonunun eğimi $T$ ortalaması, eğriliği ise $T$ kovaryansıdır. Her kovaryans matrisi pozitif yarı tanımlı olduğundan (tüm $\mathbf v$ vektörleri için $\mathbf v^\top\textrm{Cov}(T)\mathbf v=\textrm{Var}(\mathbf v^\top T)\ge0$; bkz. :numref:`subsec_mdl-psd`), $A$ log-bölüşüm fonksiyonu her zaman dışbükeydir.

<!--en:81ac625a-->
Bunu tanıdık iki örnek üzerinde kontrol edelim. Madeni para için $A(\eta)=\log(1+e^\eta)$, Bernoulli ortalaması olan $A'(\eta)=\operatorname{sigmoid}(\eta)=p$ değerini ve varyansı olan $A''(\eta)=\operatorname{sigmoid}(\eta)\bigl(1-\operatorname{sigmoid}(\eta)\bigr)=p(1-p)$ değerini verir. $\hat\eta=\log\frac94$ noktasında bunlar $9/13\approx0.692$ ve $\frac{9}{13}\cdot\frac{4}{13}=\frac{36}{169}\approx0.213$ değerlerini alır. Poisson dağılımı için $A(\eta)=e^\eta$ kendi türevine eşittir; dolayısıyla $\lambda=4$ ($\eta=\log4$) noktasında hem $A'$ hem de $A''$ değeri $4$ olur. Momentler yalnızca türevlerden ibaret olduğundan kodda yazabildiğimiz her $A$ için otomatik türev alma bunları doğrudan hesaplar. Her iki durumu da doğrulayalım.

<!--en:1682f1da-->
Her iki türev de yazdırılan dört basamağın tamamında analitik ortalama ve varyansla eşleşir. Katalogda kuvvet serisi hesabı gerektiren ünlü Poisson ortalama-varyans eşitliğinin şimdi nasıl tek bir satıra indirgendiğine dikkat edin: $A(\eta)=e^\eta$ için $A=A'=A''$.

<!--en:3d6bc368-->
### Moment Eşleştirme Olarak Maksimum Olabilirlik

<!--en:ef636d4f-->
Moment özelliği maksimum olabilirliği beklentiler üzerinde çarpıcı biçimde yalın bir koşula dönüştürür: uydurulan model, yeterli istatistiklerin örneklem ortalamasını yeniden üretmelidir. Bağımsız $\mathbf x_1,\dots,\mathbf x_n$ gözlemleri verildiğinde :eqref:`eq_mdl-exp_family` çarpım olabilirliğinin negatif logaritmasını almak şunu verir:

<!--en:bc1d398e-->
Burada veri yalnızca $\sum_{i=1}^n T(\mathbf x_i)$ toplamı üzerinden girer. $A$ dışbükey olduğu ve ikinci terim $\boldsymbol\eta$ cinsinden doğrusal bulunduğu için negatif log-olabilirlik $\boldsymbol\eta$ cinsinden dışbükeydir. Gradyanını sıfıra eşitleyip :eqref:`eq_mdl-exp_family_moment` moment özelliğini uygulamak şunu verir:

<!--en:a9492f94-->
Böylece maksimum olabilirlik, modelin beklenen yeterli istatistiğini gözlenen örneklem ortalamasına eşitler; bu ilkeye *moment eşleştirme* adı verilir. Üstelik amaç fonksiyonu dışbükey olduğundan bu denklemin herhangi bir çözümü kendiliğinden küresel bir minimize edicidir.

<!--en:e8072e76-->
13 atışta 9 tura gelen paramız için bunun ne verdiğine bakalım. Negatif log-olabilirliği $13A(\eta)-9\eta=13\log(1+e^\eta)-9\eta$ biçimindedir. $13\operatorname{sigmoid}(\eta)-9$ türevi tam olarak $\operatorname{sigmoid}(\hat\eta)=9/13$ olduğunda sıfırlanır ve bu da $\hat\eta=\log\frac94\approx0.811$ verir. Bu minimumda kayıp şuna eşittir:

<!--en:80f9bd29-->
bu değer, tura olasılığı $9/13$ olan bir paranın $-\frac9{13}\log\frac9{13}-\frac4{13}\log\frac4{13}\approx0.617$ entropisinin 13 katıdır. Optimum noktada atış başına ortalama kayıp, uydurulan paranın entropisine eşittir.

<!--en:87945294-->
Bu özdeşlik $h\equiv1$ olan her üstel aile için geçerlidir: $\hat{\boldsymbol\eta}$ noktasındaki ortalama negatif log-olabilirlik $A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\bar T$ iken, uydurulan dağılımın entropisi $A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\nabla A(\hat{\boldsymbol\eta})$ değeridir. $\nabla A(\hat{\boldsymbol\eta})=\bar T$ olduğundan bu iki sayı çakışır.

<!--en:f459688d-->
Minimumda kaybın ikinci türevi $13A''(\hat\eta)=13\cdot\frac{36}{169}=\frac{36}{13}\approx2.77$ olur. Yüksek eğrilik, kaybın $\hat\eta$ noktasından uzaklaştıkça dik biçimde tırmandığı ve log-bahis oranını sıkıca sabitlediği anlamına gelir. On üç atış ise geniş bir esneme payı bırakır: $\hat\eta\approx0.81$ değerinden $1/\sqrt{2.77}\approx0.60$ kadar uzaklaşmak kaybı yalnızca yaklaşık yarım nat artırır. :numref:`sec_mdl-maximum_likelihood` bu eğriliği Fisher bilgisi olarak tanımlar ve onu bir hata çubuğuna dönüştürür. :numref:`fig_mdl-prob-log-partition`, hem $A$ fonksiyonunun $\hat\eta$ noktasındaki teğetini hem de negatif log-olabilirliğin biçimini gösterir.

<!--en:1b322e5c-->
![Sol: asimptotları ve eğimi $9/13$ ortalamasına eşit olan $\hat\eta=\log(9/4)$ noktasındaki teğetiyle birlikte Bernoulli log-bölüşüm fonksiyonu $A(\eta)=\log(1+e^\eta)$. Sağ: 13 atışta $x=9$ tura için minimumu $\hat\eta$ noktasında yer alan ve $x=13$ tura için her $\eta$ ile azalarak hiçbir sonlu minimize ediciye sahip olmayan $13A(\eta)-x\eta$ negatif log-olabilirliği.](../img/mdl-prob-log-partition.svg)

<!--en:d41a3653-->
Önemli bir çekince vardır: $\nabla A(\hat{\boldsymbol\eta})=\bar T$ moment eşleştirme denkleminin bir çözüme sahip olması, ancak $\bar T$ değerinin ailenin bir üyesinin gerçekten ulaşabildiği bir ortalama olmasına bağlıdır. Bir Bernoulli parası için erişilebilir ortalamalar gerçel $\eta$ değerlerine karşılık gelen $\operatorname{sigmoid}(\eta)$ değerleri, yani $(0,1)$ açık aralığıdır. 13 atışın tamamı tura gelirse $\bar T=1$ sınırda yer alır ve erişilebilir değildir. Negatif log-olabilirlik $13A(\eta)-13\eta=13\log(1+e^{-\eta})$ biçimini alır ve her $\eta$ için monoton olarak düşer: $\eta=0$ için $9.01$, $\eta=5$ için $0.087$ ve $\eta=10$ için $0.0006$ olur. $0$'a hiç ulaşmadan yaklaşır; dolayısıyla hiçbir sonlu minimize edici yoktur ve $\hat\eta\to\infty$ iken uydurulan olasılık $1$'e yaklaşır.

<!--en:109e606c-->
Eğitim kümesindeki iki sınıfı bir hiperdüzlem ne zaman tam ayırırsa lojistik regresyon da bire bir aynı duvara çarpar: ağırlıklar büyüdükçe kayıp düşmeyi sürdürür ve ağırlıkları sonsuza sürükler. Parametreler üzerine bir önsel eklemek (bu bölümün sonunda tanıtacağız) veya ağırlık sönümü kullanmak sonlu bir optimumu geri kazandırır; ayrıntıları :numref:`sec_mdl-maximum_likelihood` içindeki Alıştırma :exref:`ex_mdl-maximum-likelihood-small-samples-boundary` işler.

<!--en:73696a36-->
Bir minimize edici mevcut olduğunda, negatif log-olabilirlik kesin dışbükey olduğu sürece bu çözüm biriciktir. Bu koşul $\textrm{Cov}(T)$ matrisinin pozitif tanımlı olması, yani yeterli istatistiklerin sıradan olmayan hiçbir doğrusal birleşiminin destek boyunca sabit kalmaması durumunda sağlanır. Böyle bir parametrelendirmeye *minimal* denir. Tüm $K$ logitle parametrelendirilen kategorik dağılım minimal değildir: $K$ adet one-hot koordinatının toplamı her zaman bire eşit olduğundan her logite aynı sabiti eklemek tüm olasılıkları değiştirmeden bırakır. Sonuç olarak negatif log-olabilirliği $\mathbf 1$ doğrultusu boyunca düzdür ve minimize edicileri bir nokta yerine bir doğru oluşturur. Derin öğrenme kütüphaneleri yine de $K$ logitin tamamını tutar ve sayısal kararlılık için üs almadan önce en büyük logiti çıkarmak amacıyla bu öteleme değişmezliğinden yararlanır (:numref:`sec_softmax_concise`).

<!--en:88369871-->
### Genelleştirilmiş Doğrusal Modeller

<!--en:ea490941-->
Gözetimli öğrenme modelleri, bir $\mathbf x$ girdisi verildiğinde bir $y$ etiketi üzerinde koşullu bir dağılım tahmin eder. Bir *genelleştirilmiş doğrusal model* bu dağılımı :eqref:`eq_mdl-exp_family` üstel ailesinden seçer ve girdinin bir $\mathbf W^\top\mathbf x$ doğrusal dönüşümü aracılığıyla girmesini sağlar (her türlü ek girdi terimini sabit bir özniteliğe katlayarak). En temiz seçim bu doğrusal dönüşümü doğrudan doğal parametreye eşitler ($\boldsymbol\eta = \mathbf W^\top\mathbf x$); bu eşleşmeye *kanonik bağlantı* denir. Modelin yeterli istatistik için tahmin ettiği ortalama için $\boldsymbol\mu(\mathbf x) = \nabla A(\boldsymbol\eta) = \mathbb{E}[T(y)\mid\mathbf x]$ yazarsak, tek bir örneğin negatif log-olabilirliği $A(\boldsymbol\eta) - \boldsymbol\eta^\top T(y) - \log h(y)$ olur. :eqref:`eq_mdl-exp_family_moment` moment özelliği uyarınca bunun $\boldsymbol\eta$ parametresine göre gradyanı doğrudan $\boldsymbol\mu(\mathbf x) - T(y)$ farkıdır. $\boldsymbol\eta = \mathbf W^\top\mathbf x$ üzerinden zincir kuralını uygulamak anında şunu verir:

<!--en:e085ef9d-->
Üstel aile hangisi olursa olsun gradyan her zaman tahmin hatasıyla, yani tahmin edilen ortalama eksi gözlenen istatistikle çarpılmış girdidir. Moment özelliği elimizdeyken bu bölümün açılışındaki gizem iki satırda çözülür. Üstelik kayıp, dışbükey $A$ fonksiyonunu $\mathbf W$ cinsinden doğrusal bir fonksiyonla birleştirip doğrusal bir terim eklediği için $\mathbf W$ cinsinden dışbükeydir. Bu düzenli gradyanın özellikle kanonik bağlantıya özgü olduğuna dikkat edin: :numref:`subsec_mdl-softmax-origins` içindeki probit modeli aynı doğrusal puanı bunun yerine bir Gauss birikimli dağılım fonksiyonuna besler ve gradyanı tahminle birlikte değişen fazladan bir çarpan kazanır. Tanıdık dört model yalnızca üstel aileyi değiştirmekle ortaya çıkar:

<!--en:8675ed42-->
| etiket $y$ | aile | $T(y)$ | ortalama $\boldsymbol\mu(\mathbf x)$ | model |

<!--en:7c7f0de8-->
| gerçel sayı | Gauss, varyans 1 | $y$ | $\eta$ | doğrusal regresyon |

<!--en:01e50342-->
| evet veya hayır | Bernoulli | $y \in \{0, 1\}$ | $\operatorname{sigmoid}(\eta)$ | lojistik regresyon |

<!--en:a24cb1ac-->
| $K$ sınıftan biri | kategorik | one-hot $\mathbf y$ | $\mathrm{softmax}(\boldsymbol\eta)$ | softmax regresyonu |

<!--en:a99e5965-->
| sayım | Poisson | $y$ | $e^{\eta}$ | Poisson regresyonu |

<!--en:6e359d6e-->
Kuralı daha az tanıdık bir etiket üzerinde görmek için sayım verilerine yönelik bir Poisson modelini düşünün. Model bir girdi için $e^\eta=3$ ortalaması tahmin ediyorsa ve gözlenen sayım $y=5$ ise kaybın $\eta$ parametresine göre türevi $3-5=-2$ olur. Dolayısıyla bir gradyan inişi adımı $\eta$ değerini artırır ve tahmin edilen ortalamayı yukarıya, $5$ değerine doğru iter.

<!--en:03db5103-->
İlk satırda Gauss varyansını $1$ değerinde sabitlemek $e^{-y^2/2}$ karesel terimini $h(y)$ taban ölçüsüne yerleştirir; böylece negatif log-olabilirlik toplamsal bir sabit farkla :numref:`sec_linear_regression` içindeki karesel kayba indirgenir. Derin bir sinir ağı bu son katmanı olduğu gibi korurken (doğal parametrelere giden doğrusal bir dönüşüm ve ardından ailenin negatif log-olabilirliği), ham $\mathbf x$ girdisinin yerine öğrenilmiş gösterimleri koyar. Toplam kayıp artık ağ ağırlıkları cinsinden dışbükey olmasa da çıktı katmanındaki doğal parametrelere göre gradyanı tahmin eksi gözlem olarak kalır :cite:`Bishop.2006`.

<!--en:33ee911f-->
## Softmax Fonksiyonunun Kökenleri

<!--en:5b50a897-->
Ana metin boyunca sınıflandırıcılar $K$ logitten oluşan bir $\mathbf z$ vektörünü *softmax* kullanarak sınıf olasılıklarına dönüştürür:

<!--en:5393518e-->
Bu dönüşümün üstel aile tablolarımızın kategorik satırından nasıl doğduğunu az önce gördük. Açıkça arzu edilen özelliklere sahiptir: her olasılık kendi logitiyle artar ve tüm olasılıklar pozitif olup toplamları bire eşittir. Ne var ki pek çok başka dönüşüm de bu özellikleri paylaşır; örneğin $e^{z_k}$ yerine $\log(1+e^{z_k})$ ifadesini normalleştirmek de logitlerin sıralamasını koruyan pozitif olasılıklar üretir. Softmax fonksiyonunu ayrı kılan özellik, logit farklarının log-bahis oranı olmasıdır: $z_i-z_j=\log(p_i/p_j)$. Dikkat çekici biçimde üç farklı alandan gelen üç bağımsız argüman bire bir aynı formülde birleşir: gürültülü insan seçimleri modeli, istatistiksel fiziğin Boltzmann dağılımı ve üstel aile. Üçüncüsü en kısa olanıdır ve bu bölümün geri kalanının dayandığı tek argümandır.

<!--en:a1f7832c-->
### Gürültülü Seçimler ve Gumbel Gürültüsü

<!--en:a7bad269-->
İlk argüman ayrık etiketlerin en başta nasıl üretildiğini modeller. Ürün seçen bir müşteri ya da bir görüntüyü etiketleyen bir işaretlemeci gibi her $k$ seçeneğine altta yatan bir $z_k$ puanı veren ama zaman zaman hata yapan bir karar verici düşünün. Gürültülü seçimi modellemenin doğal bir yolu her puana bağımsız bir $\epsilon_k$ rastgele gürültüsü ekleyip bozulmuş puanı en yüksek seçeneği seçmektir:

<!--en:2e74d1c1-->
Bu model altında $k$ sınıfının olasılığı, $k$ seçeneğinin bu gürültülü yarışı kazanma şansıdır; dolayısıyla formülünü gürültünün dağılımı belirler. Çoğu kişinin ilk denediği şey Gauss gürültüsüdür. İki seçenek ve $\epsilon_k\sim\mathcal N(0,s^2)$ olduğunda $\epsilon_2-\epsilon_1<z_1-z_2$ sağlandığı her durumda 1. seçenek kazanır. $\epsilon_2-\epsilon_1$ farkının kendisi de $2s^2$ varyanslı bir Gauss değişkeni olduğundan kazanma olasılığı şöyledir:

<!--en:adcf4f10-->
burada $\Phi$ standart Gauss birikimli dağılım fonksiyonunu (ve $\phi$ yoğunluğunu) gösterir. Bu *probit* modelidir: seçim olasılığı yalnızca gürültü ölçeği birimlerinde ölçülen puan farkına bağlıdır.

<!--en:27834be4-->
Ne yazık ki seçenek sayısı ikiden fazla olur olmaz probit modeli kapalı formunu yitirir. $k$ seçeneğinin tüm $K-1$ rakibini geçme olasılığı, $K-1$ adet Gauss birikimli dağılım fonksiyonunun çarpımının bir integraline dönüşür; bu integralin temel fonksiyonlar cinsinden bir formülü yoktur ve her adımda her eğitim örneği için gradyanıyla birlikte sayısal olarak hesaplanması gerekir.

<!--en:55934ac7-->
Gauss gürültüsünden Gumbel gürültüsüne geçmek bu integrali bütünüyle ortadan kaldırır. Standart *Gumbel* dağılımının birikimli dağılım fonksiyonu $G(x)=\exp(-e^{-x})$ biçimindedir. Uç değer kuramında Gauss veya üstel dağılım gibi üstel azalan kuyruklu bir dağılımdan yapılan çok sayıda bağımsız çekilişin uygun biçimde kaydırılıp ölçeklenmiş maksimumunun limit dağılımı olarak doğal biçimde ortaya çıkar :cite:`Gumbel.1954`; :citet:`McFadden.1974` ekonomik seçimleri modellemek üzere onu tanıtmıştır.

<!--en:cabb008d-->
**Önerme (Gumbel gürültüsü softmax verir).** *$\epsilon_1,\dots,\epsilon_K$ bağımsız standart Gumbel rastgele değişkenleriyse gürültülü argmax softmax dağılımını izler:*

<!--en:a2153339-->
**İspat.** $S=\sum_j e^{z_j}$ olsun. Bozulmuş her $z_j+\epsilon_j$ puanı $G(t-z_j)=\exp(-e^{z_j}e^{-t})$ birikimli dağılım fonksiyonuna sahiptir. $k$ seçeneğinin $t=z_k+\epsilon_k$ puanına ulaşması koşulu altında bağımsızlık, diğer tüm $K-1$ seçeneğin $\prod_{j\ne k}\exp(-e^{z_j}e^{-t})=\exp\bigl(-(S-e^{z_k})e^{-t}\bigr)$ olasılığıyla $t$ değerinin altında kalmasını gerektirir. Bunu $t=z_k+\epsilon_k$ değişkeninin $e^{z_k}e^{-t}\exp(-e^{z_k}e^{-t})$ yoğunluğuyla çarpıp $t$ üzerinden integral almak ve $v=e^{-t}$ değişken değiştirmesini uygulamak şunu verir:

<!--en:b1ca4a39-->
Gumbel birikimli dağılım fonksiyonlarının çarpımı yine bir Gumbel birikimli dağılım fonksiyonu olduğu için bu hesap başarıya ulaşır. Tüm $K$ seçenek boyunca en yüksek puan $P\bigl(\max_j(z_j+\epsilon_j)\le t\bigr)=\exp(-Se^{-t})=G(t-\log S)$ bağıntısını sağlar; yani kazanan puan, $\log\sum_j e^{z_j}$ log-sum-exp değeri kadar kaydırılmış standart bir Gumbel değişkeninden ibarettir. Bu gözle bakıldığında log-sum-exp, logitlerin düzgün bir maksimumu gibi davranır ve onun gradyanı olan softmax her seçeneğin bu maksimuma ulaşma olasılığını verir. Alıştırma :exref:`ex_mdl-distributions-exponential-races`, yarışan üstel bekleme sürelerini kullanarak aynı özdeşliğin ikinci bir ispatını sunar.

<!--en:892b68b7-->
Tersten okunduğunda önerme aynı zamanda bir örnekleme algoritması işlevi görür: $\mathrm{softmax}(\mathbf z)$ dağılımından bir kategori çekmek için her logite bağımsız standart Gumbel gürültüsü ekleyin ve argmax alın. Bu, yaygın olarak kullanılan *Gumbel-max hilesidir*.

<!--en:9a99b6f2-->
:numref:`subsec_mdl-softmax-origins` geri kalanında ana metni izleyerek $T$ harfini yeterli istatistik yerine sıcaklığı göstermek için kullanıyoruz. Her $T>0$ için $\operatorname{argmax}_k(z_k+T\epsilon_k)=\operatorname{argmax}_k(z_k/T+\epsilon_k)$ sağlandığından Gumbel gürültüsünü $T$ ile ölçeklemek $\mathrm{softmax}(\mathbf z/T)$ dağılımından örnek çeker: daha gürültülü kararlar daha yüksek sıcaklıklara karşılık gelir. $T=1$ ve $T=2$ değerlerinde dört logit üzerinden $10^5$ seçim çekip ampirik kazanma oranlarını tam softmax olasılıklarıyla karşılaştırarak Gumbel-max hilesini doğrudan sınayalım.

<!--en:25c0fed9-->
Ampirik frekanslar $10^5$ çekilişlik Monte Carlo gürültü tabanında, binde birkaç hata payı içinde $\mathrm{softmax}(\mathbf z/T)$ ile uyuşur. Gürültü ölçeğini iki katına çıkarmak, kazanma oranlarını logitleri yarıya indirmekle bire bir aynı biçimde düzleştirir.

<!--en:2962e934-->
İki seçenek durumunda bağımsız iki standart Gumbel rastgele değişkeninin farkı, birikimli dağılım fonksiyonu $\operatorname{sigmoid}(x)=1/(1+e^{-x})$ olan lojistik dağılımı izler; dolayısıyla bu *logit* modeli $P(y=1)=\operatorname{sigmoid}(z_1-z_2)$ verir. Sigmoid yeniden ölçeklenmiş bir Gauss birikimli dağılım fonksiyonunu yakından izlediği için (tüm $x$ değerleri için $|\operatorname{sigmoid}(1.7x)-\Phi(x)|<0.01$), uydurulan probit ve logit modelleri sıradan örneklerde neredeyse ayırt edilemez olasılıklar üretir. Ayrıldıkları yer kuyruklardır: yüksek güvenle yanlış etiketlenmiş bir aykırı değer üzerinde logit kaybı puan farkında yalnızca doğrusal büyürken probit kaybı karesel büyür ve aykırı değerlerin probit uyumunu çok daha sert çekmesine izin verir (Alıştırma :exref:`ex_mdl-distributions-probit-logit`).

<!--en:73c2844b-->
### Sıcaklık ve Boltzmann Dağılımı

<!--en:59ec1010-->
İkinci argüman, bire bir aynı üstel yasanın enerji durumlarını yönettiği istatistiksel fizikten gelir. Bir gaz içindeki molekül gibi $T$ sıcaklığında ısıl dengede bulunan fiziksel bir sistem, $E_k$ enerjili bir $k$ durumunu şu olasılıkla işgal eder:

<!--en:5852bb1f-->
burada $k_{\mathrm B}$, Boltzmann sabitidir. Daha düşük enerjili durumlar daha olasıdır ve $T$ sıcaklığı olasılığın bunlar üzerinde ne kadar keskin yoğunlaşacağını belirler. Boltzmann bu dağılımı gaz molekülleri için keşfetti ve :citet:`Gibbs.1902` istatistiksel mekaniği bunun üzerine kurdu. Sıcaklığı enerji birimlerinde ölçer ($k_{\mathrm B}=1$ koyarak) ve enerjileri negatif logitlerle özdeşleştirirsek ($E_k=-z_k$), Boltzmann yasası $\mathrm{softmax}(\mathbf z/T)$ biçimini alır. Bu dilde bir logit negatif bir enerjidir ve en olası sınıf en düşük enerjili durumdan ibarettir.

<!--en:e52f6dd0-->
Maksimum entropi önermemiz aynı formülü fiziğe hiç başvurmadan türetir. Bir fizikçi ortalama enerjiyi sabitler ve başka hiçbir şey varsaymaz; sınıflandırmada buna karşılık gelen kısıt $\sum_k p_k z_k$ ortalama logitini sabitler. $h\equiv1$ ile $K$ sınıfı sonuçlar olarak alın ve $z_k$ logitini istatistik sayın. Belirlenmiş bir ortalama logite ($\mathbf z$ vektörünün en küçük ve en büyük elemanları arasında kesin olarak yer alan) ulaşan $K$ sınıf üzerindeki tüm dağılımlar arasında maksimum entropili dağılım $p_k\propto e^{\eta z_k}$ olur. Hedef ortalama, logitlerin ağırlıksız ortalamasını aştığı sürece $\eta>0$ olur ve $T=1/\eta$ koymak $\mathrm{softmax}(\mathbf z/T)$ ifadesini geri kazandırır. $T$, $\infty$ değerinden $0$ değerine soğudukça ortalama logit, logitlerin ortalamasından maksimumlarına doğru düzgün biçimde yükselir. Benzetimimizdeki $\mathbf z=(2,1,0.1,-1)$ logitleri için standart softmax ($T=1$), $0.525$ ağırlıksız ortalaması ile $2$ maksimumu arasında yer alan $1.49$ düzeyinde bir ortalama logite ulaşır.

<!--en:2eb0108f-->
### Bir Üstel Aile Olarak Kategorik Dağılım

<!--en:8b88ca6f-->
Üçüncü argüman bu bölümün başlarında zaten açığa çıkardığımız argümandır. Bir sınıf etiketini bir $\mathbf y$ one-hot vektörü olarak kodladığımızda kategorik dağılım, $A(\mathbf z)=\log\sum_k e^{z_k}$ log-bölüşüm fonksiyonuyla $P(\mathbf y)=\exp\bigl(\mathbf z^\top\mathbf y-A(\mathbf z)\bigr)$ biçimini alır; yani doğal parametreleri logitler olan bir üstel ailedir. Moment özelliği uyarınca ortalaması $\nabla A(\mathbf z)=\mathrm{softmax}(\mathbf z)=\mathbb{E}[\mathbf y]$ olur. Negatif log-olabilirliği $\mathbf z$ cinsinden kendiliğinden dışbükeydir ve :eqref:`eq_mdl-glm-gradient` uyarınca gradyanı doğrudan $\mathrm{softmax}(\mathbf z)-\mathbf y$ farkıdır.

<!--en:85ae35e7-->
Her üç argüman da aynı fonksiyona ulaşır ama her biri onun farklı bir yönünü aydınlatır: gürültülü seçimler bize tam bir örnekleyici verir, Boltzmann dağılımı sıcaklık ölçeklemesini açıklar, üstel aile ise dışbükey bir kayıp ile zahmetsiz gradyanını sunar.

<!--en:878705db-->
## Eşlenik Önseller

<!--en:7099f5dc-->
Maksimum olabilirlik 13 atıştaki 9 turayı tek bir sayıya, yani $9/13$ değerine sıkıştırır. Tek başına bir nokta tahmini ona ne kadar güvenmemiz gerektiğini söyleyemez: 13 atışta 9 tura ile 1300 atışta 900 tura bire bir aynı oranı üretir. Bilgimimizi paranın tura olasılığı üzerinde bir olasılık dağılımı olarak temsil etmek bu belirsizliği doğrudan yakalar ve ideal olarak her yeni atışı sıfırdan başlamak yerine basit bir güncellemeyle özümsemelidir.

<!--en:2451d40c-->
Buradan itibaren paranın tura olasılığının kendisini bilinmeyen rastgele bir büyüklük olarak ele alıyor ve izleyen bölümlerin gösterimiyle uyumlu biçimde $\theta$ ile gösteriyoruz. Veriyi görmeden önce $\theta$ üzerindeki bir dağılım *önsel* dağılımdır. Bayes kuralı önseli olabilirlikle çarpıp sonucu normalleştirerek ($p(\theta\mid x)\propto p(\theta)\,P(x\mid\theta)$) *sonsal* dağılımı üretir. Sonsal dağılım önsel ile bire bir aynı dağılım ailesine ait olduğunda, yani veri gözlemlemek yalnızca parametrelerini güncellediğinde bu önsel olabilirliğe *eşleniktir*.

<!--en:f8b6497e-->
### Bir Para Üzerinde Beta Önseli

<!--en:9fe2b8c2-->
Bir paranın olasılığı üzerindeki önsel, $[0,1]$ üzerinde desteklenen bir yoğunluk olmalıdır. $\theta$ fonksiyonu olarak bakıldığında $n$ atışta $x$ turanın olabilirliği $\theta^x(1-\theta)^{n-x}$ olduğundan, aynı cebirsel forma sahip bir önsel onunla yalnızca üsleri toplayarak birleşir. Normalleştirme sabiti, :numref:`sec_mdl-distributions` içindeki faktöriyeli $\Gamma(z+1)=z\,\Gamma(z)$ ve $\Gamma(n+1)=n!$ bağıntılarıyla genelleştiren $\Gamma(z)=\int_0^\infty t^{z-1}e^{-t}\,dt$ Gama fonksiyonunu kullanır. $a,b>0$ parametreli *Beta* dağılımının yoğunluğu şöyledir:

<!--en:633edf0f-->
burada $B(a,b)=\int_0^1\theta^{a-1}(1-\theta)^{b-1}d\theta$ normalleştiricisi $\Gamma(a)\Gamma(b)/\Gamma(a+b)$ değerine eşittir. Yoğunluğu $\theta$ ile çarpmak yalnızca $a$ parametresini bir artırdığı için ortalama bu normalleştiriciden zahmetsizce çıkar:

<!--en:0c227b31-->
burada Gama çarpanlarını sadeleştirmek için $\Gamma(a+1)=a\,\Gamma(a)$ ve $\Gamma(a+b+1)=(a+b)\Gamma(a+b)$ bağıntılarını kullandık. Aynı tekniği iki kez uygulamak varyansı verir; ortalama için $m=a/(a+b)$ yazarsak,

<!--en:73a35dad-->
Daha büyük $a+b$ değerleri yoğunluğu ortalamasının etrafında daha sıkı yoğunlaştırırken, $a=b=1$ seçimi $[0,1]$ üzerindeki düz tekdüze yoğunluğu verir.

<!--en:828727da-->
Şimdi $n$ atışta $x$ tura gözlemlediğimizi varsayalım. Önseli olabilirlikle çarpmak üsleri doğrudan toplar:

<!--en:9d60fd08-->
bu çarpım normalleştirildiğinde parametreleri gözlenen sayımlar kadar kaydırılmış yeni bir Beta yoğunluğudur:

<!--en:800066a4-->
Bu güncellemenin berrak bir *sözde sayım* yorumu vardır: $a$ ve $b$, tura ve yazıların önsel sayımları gibi davranır ve $x$ tura ile $n-x$ yazı görmek bunları çeteleye eklemekten ibarettir. Sonsal ortalama,

<!--en:c43bdeb0-->
bu sözde sayımlar dahil edildikten sonraki tura oranıdır. $a/(a+b)$ önsel ortalaması ile $x/n$ maksimum olabilirlik tahmini arasında yer alır ve $n$ büyüdükçe $x/n$ değerine yakınsar.

<!--en:6718f61f-->
İnce bir ayrıma dikkat edin: önselin kaç atış değerinde olduğu hangi özeti hesapladığınıza bağlıdır. Her iki sonsal parametre de $1$'i aştığında sonsal mod $(a+x-1)/(a+b+n-2)$ olur; dolayısıyla önsel moda $a-1$ tura ve $b-1$ yazı katkısı yapar. Uzlaşımı kesin biçimde netleştirmek için: *$a$ ve $b$ sonsal ortalamanın sözde sayımlarıyken, $a-1$ ve $b-1$ sonsal modun sözde sayımlarıdır*. $\mathrm{Beta}(1,1)$ tekdüze önseli altında ortalama bir hayali tura ve bir hayali yazı içerirken mod hiçbir hayali atış içermez.

<!--en:0e08e91e-->
Tekdüze önsel altında bölümümüzün parasına dönersek, 13 atıştaki 9 tura $\mathrm{Beta}(1,1)$ önselini $\mathrm{Beta}(10,5)$ dağılımına günceller. Sonsal ortalaması $10/15=2/3$ olup *Laplace ardıllık kuralı* olarak bilinen klasik $(x+1)/(n+2)$ formülüdür :cite:`Laplace.1814`. $9/13$ modu maksimum olabilirlik tahminiyle çakışır ve standart sapması $\sqrt{(2/3)(1/3)/16}\approx0.118$ olur.

<!--en:4eab466e-->
Bunun yerine 130 atışta 90 tura görürsek sonsal dağılım $0.689$ ortalamalı ve $0.040$ standart sapmalı $\mathrm{Beta}(91,41)$ dağılımına keskinleşir. On kat fazla atış toplamak standart sapmayı $2.9\approx\sqrt{133/16}$ çarpanıyla küçültür: sonsal belirsizlik $1/\sqrt n$ hızıyla daralır; bu oran :numref:`sec_mdl-statistics` içinde standart hatalar için göreceğimiz ölçeklemenin aynısıdır.

<!--en:d17a6c8c-->
Bir sonraki atışın tura gelmesine hangi olasılığı atamalıyız? $\theta$ verildiğinde bu olasılık $\theta$ değeridir; sonsal inançlarımız üzerinden ortalama almak $P(\text{heads}\mid x)=\int_0^1\theta\,p(\theta\mid x)\,d\theta=\mathbb{E}[\theta\mid x]$ verir. Paramız için bu öngörü olasılığı $2/3$ olur: Laplace kuralı doğrudan bir sonraki turanın olasılığını verir.

<!--en:9b62746d-->
Eşleniklik bizi Bayes kuralındaki normalleştirme integralini hesaplamaktan kurtardı. Peki ya önselimiz eşlenik değilse? Tek boyutta önsel ile olabilirliğin çarpımını ince bir $\theta$ değerleri ızgarası üzerinde hesaplayıp toplamı normalleştirebiliriz. Doğal parametre üzerinde, :numref:`sec_mdl-bayesian-computation` içinde lojistik regresyon ağırlıklarına konulanla aynı türden bir $\eta\sim\mathcal N(0,1)$ Gauss önselini ele alalım. Bu seçim paranın büyük olasılıkla adile yakın olduğu inancını dile getirir ve Bernoulli olabilirliğine eşlenik değildir: değişken değiştirmeyle $\theta$ cinsinden yoğunluğu, $\phi$ standart Gauss yoğunluğu olmak üzere $\phi(\eta)/\bigl(\theta(1-\theta)\bigr)$ biçimindedir ve bu bir Beta yoğunluğu değildir. Aynı ızgara üzerinde her iki önsel altında sonsal dağılımı hesaplayıp özetlerini karşılaştıralım.

<!--en:4c3d0be0-->
Tekdüze önsel altında ızgara hesabı $\mathrm{Beta}(10,5)$ dağılımının tam momentlerini geri kazanır: ortalama $0.667$, standart sapma $0.118$ ve mod $9/13\approx0.692$. Log-bahis oranı üzerine bir Gauss önseli koymak sonsalı adil bir paraya yaklaştırarak ortalamayı $0.644$, modu $0.665$ ve standart sapmayı hafifçe $0.111$ düzeyine indirir. Izgara yöntemi eşlenik olmayan önseli de eşlenik olan kadar kolayca işler, ancak bunun tek nedeni $\theta$ parametresinin skaler olmasıdır; :numref:`sec_mdl-bayesian-computation` yüksek boyutlu parametre vektörlerine ölçeklenen yöntemler geliştirir. :numref:`fig_mdl-prob-beta-posterior`, atışlar biriktikçe Beta sonsalının nasıl keskinleştiğini görselleştirir.

<!--en:cddbce70-->
![Bir paranın $\theta$ olasılığının Bayesçi güncellenmesi. Sol: düz $\mathrm{Beta}(1,1)$ önseli. Orta: gerçek olasılığı $\theta^\ast=0.7$ (kesikli çizgi) olan bir paranın 13 atışında 9 tura geldikten sonra oluşan $2/3$ ortalamalı ve $0.12$ standart sapmalı $\mathrm{Beta}(10,5)$ sonsalı. Sağ: 130 atıştan sonra $0.04$ standart sapmalı $\mathrm{Beta}(91,41)$ sonsalı. Her güncelleme gözlenen tura ve yazıları sözde sayımlara ekler ve sonsal genişlik $1/\sqrt{n}$ gibi daralır.](../img/mdl-prob-beta-posterior.svg)

<!--en:3809838a-->
### Her Üstel Aile İçin Eşleniklik

<!--en:82c4ff89-->
İlk bakışta Beta güncellemesi şanslı bir cebirsel rastlantı gibi görünür. Gerçekte bu, üstel ailelerin evrensel bir özelliğidir: her üstel aile bir eşlenik önsel kabul eder ve onu güncellemek her zaman yeterli istatistikleri toplamaktan ibarettir.

<!--en:5e3c2112-->
**Önerme (eşlenik önsel).** *:eqref:`eq_mdl-exp_family` olabilirliğini ve doğal parametreleri üzerindeki şu önseli ele alın:*

<!--en:1dd6cab9-->
*burada $\boldsymbol\nu\in\mathbb R^d$ ve $\kappa\in\mathbb R$ yoğunluk normalleştirilebilir olacak biçimde seçilir. Bağımsız $n$ gözlem $\mathbf x_1,\dots,\mathbf x_n$ sonrasında sonsal dağılım bire bir aynı formu korur; $\boldsymbol\nu$ parametresi $\boldsymbol\nu+\sum_i T(\mathbf x_i)$ değerine ve $\kappa$ parametresi $\kappa+n$ değerine güncellenir.*

<!--en:8873285a-->
**İspat.** $\boldsymbol\eta$ parametresine bağlı olmayan çarpanlar atıldığında olabilirlik $\exp\bigl(\boldsymbol\eta^\top\sum_i T(\mathbf x_i)-nA(\boldsymbol\eta)\bigr)$ katkısı yapar. Bunu önsel ile çarpmak üsleri tek bir satırda birleştirir:

<!--en:0c68e38d-->
Bu çarpımı normalleştirmek sonsal dağılımı verir; dolayısıyla sonsal, güncellenmiş $\boldsymbol\nu+\sum_i T(\mathbf x_i)$ ve $\kappa+n$ parametreleriyle aynı aileye aittir. $\blacksquare$

<!--en:7092ed76-->
Önselin *hiperparametreler* olarak adlandırılan $\boldsymbol\nu$ ve $\kappa$ parametreleri *sözde veri* gibi davranır: $\boldsymbol\nu$ yeterli istatistiklerin önsel toplamı, $\kappa$ ise önsel örneklem büyüklüğü rolünü üstlenir :cite:`Bishop.2006`. Bernoulli parası için bu önsel $\eta=\log\frac{\theta}{1-\theta}$ logiti cinsinden yazılır; $\eta$ değişkeninden $\theta$ değişkenine geçmek onu $\mathrm{Beta}(\nu,\kappa-\nu)$ dağılımına dönüştürür ve genel $\nu\to\nu+x$, $\kappa\to\kappa+n$ güncellemesi $a\to a+x$, $b\to b+n-x$ Beta güncellemesini yeniden üretir. Alıştırma :exref:`ex_mdl-distributions-conjugate-recipe`, Jacobi çarpanı dahil olmak üzere bu değişken değiştirmeyi adım adım işler.

<!--en:043d51e3-->
### Gama–Poisson ve Dirichlet–Multinom

<!--en:7b679fb7-->
Yaygın kullanılan iki eşlenik çift daha aynı kalıbı izler: biri olay hızları, diğeri ise sözcükler veya sınıflar üzerindeki kategorik olasılıklar içindir. $\lambda$ hızının bir fonksiyonu olarak bakıldığında $x_1,\dots,x_n$ biçimindeki $n$ Poisson sayımının olabilirliği $\lambda^{\sum_i x_i}e^{-n\lambda}$ ile orantılıdır. Eşleşen eşlenik önsel, yoğunluğu $\lambda>0$ için $\mathrm{Gamma}(\lambda\mid a,b)=\frac{b^a}{\Gamma(a)}\lambda^{a-1}e^{-b\lambda}$ (ortalaması $a/b$) olan $a>0$ biçim ve $b>0$ hız parametreli *Gama* dağılımıdır. Önsel ile olabilirliği çarpmak $\mathrm{Gamma}\bigl(a+\sum_i x_i,\ b+n\bigr)$ sonsalını verir; dolayısıyla önsel, $b$ hayali zaman dilimine yayılmış $a$ hayali olayı kodlar. Alıştırma :exref:`ex_mdl-distributions-conjugate-recipe`, bu çifti doğrudan genel önermeden türetir.

<!--en:ef9a8d64-->
Beta önselini iki sonuçtan $K$ kategoriye genelleştirmek için $p_k\ge0$ ve $\sum_k p_k=1$ koşullu $\mathbf p$ olasılık vektörleri üzerinde bir yoğunluk olan *Dirichlet* dağılımını kullanırız. $a_k>0$ yoğunlaşma parametreleriyle yoğunluğu şöyledir:

<!--en:fa121c8f-->
bu dağılım $\mathbb{E}[p_k]=a_k/\sum_j a_j$ ortalamasına sahiptir ve $K=2$ olduğunda Beta dağılımına indirgenir. $x_1,\dots,x_K$ kategori sayımlarını gözlemlemek $\prod_k p_k^{x_k}$ ile orantılı bir olabilirlik verir; böylece sonsal $\mathrm{Dir}(\mathbf a+\mathbf x)$ olur: her kategorinin gözlenen sayımı kendi sözde sayımına eklenir.

<!--en:6281e28b-->
Bunun uygulamada neden önemli olduğunu görmek için üç sözcüklü bir dağarcığın $(3,0,1)$ sayımlarını ürettiğini varsayalım. $(0.75,0,0.25)$ maksimum olabilirlik tahmini, hiç görülmemiş ikinci sözcüğe sıfır olasılık atar ve o sözcüğü içeren gelecekteki herhangi bir belgeyi olanaksız gibi gösterir. $\mathbf p$ üzerine tekdüze bir $\mathrm{Dir}(1,1,1)$ önseli koymak, ortalaması $(4/7,1/7,2/7)\approx(0.571,0.143,0.286)$ olan $\mathrm{Dir}(4,1,2)$ sonsalını verir. Normalleştirmeden önce her sayıma bir eklemek (*bir eklemeli yumuşatma* olarak bilinir), bu Dirichlet önseli altındaki sonsal ortalamadan ibarettir; :numref:`sec_mdl-naive_bayes` içindeki Naif Bayes sınıflandırıcısı iki sınıflı durumu kullanır.

<!--en:a3d30cc9-->
Kapalı formda sonsallar kuraldan ziyade istisnadır: eşlenik çiftlerin dışında Bayesçi çıkarım sayısal yaklaşıklama gerektirir (:numref:`sec_mdl-bayesian-computation`). Ancak buna girişmeden önce nokta tahminleri hakkında daha temel bir soruya yanıt vermemiz gerekir. 13 atıştan hata çubuğu olmayan tek bir sayı olarak $9/13$ elde ettik: $9/13$ gerçek olasılıktan ne kadar uzak olabilir ve 13 atışta 11 tura gelen bir para 9 tura gelenden gerçekten farklı mıdır? :numref:`sec_mdl-statistics` bu soruları ele alır.

<!--en:30ac03ff-->
## Özet

<!--en:9552448f-->
Kataloğumuzdaki neredeyse her dağılım, veri ile parametrelerin yalnızca $\boldsymbol\eta^\top T(\mathbf x)$ iç çarpımı üzerinden etkileştiği $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$ üstel aile formunu paylaşır ve sabit ortalama istatistikler altında entropiyi maksimize etmek tam olarak bu formu üretir. $A$ log-bölüşüm fonksiyonunun türevini almak momentleri üretir: $\nabla A$, $T$ ortalaması ve $\nabla^2 A$ kovaryansıdır; bu da $A$ fonksiyonunun dışbükey olduğunu anında kanıtlar. Sonuç olarak maksimum olabilirlik, modelin beklenen yeterli istatistiklerini örneklem ortalamalarıyla eşleştiren ve bu örneklem ortalaması erişilebilir olduğu sürece sonlu bir çözüm kabul eden dışbükey bir optimizasyon problemidir. Bir üstel aileyi kanonik bağlantısıyla eşleştirmek, gradyanı her zaman girdi çarpı tahmin eksi gözlem olan genelleştirilmiş bir doğrusal model verir; bu yapı doğrusal, lojistik, softmax ve Poisson regresyonlarını birleştirirken probit gibi kanonik olmayan bağlantıların neden farklı davrandığını da açıklar. Softmax, kategorik ailenin ortalama dönüşümü olarak (ayrıca Gumbel gürültüsünden ve Boltzmann dağılımından) ortaya çıkar. Son olarak her üstel aile, yalnızca yeterli istatistikleri toplayarak güncellenen bir eşlenik önsel kabul eder; bir madeni para için $\mathrm{Beta}(a,b)$ sonsal ortalamaya $a$ ve $b$, sonsal moda ise $a-1$ ve $b-1$ sözde sayım katkısı yapar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:a1640575-->
1. **Üstel yarışlar.** $X_1,\dots,X_m$, örneğin $m$ bağımsız olay akışında bir sonraki olaya kadar geçen bekleme süreleri olmak üzere $X_i\sim\mathrm{Exp}(\lambda_i)$ dağılımlı bağımsız değişkenler olsun.
    1. $\min_i X_i\sim\mathrm{Exp}\bigl(\sum_i\lambda_i\bigr)$ olduğunu gösterin.
    1. $j$. akışın ilk tetiklenme olasılığının $P\bigl(X_j=\min_i X_i\bigr)=\lambda_j/\sum_i\lambda_i$ olduğunu gösterin.
    1. $V_1,\dots,V_K$ bağımsız $\mathrm{Exp}(1)$ değişkenleri ve $\mathbf z\in\mathbb R^K$ bir logit vektörü olsun. (b) şıkkını kullanarak $\operatorname{argmax}_k\,(z_k-\log V_k)$ değişkeninin :eqref:`eq_mdl-exp_family_softmax` ile verilen softmax olasılıklarına göre dağıldığını gösterin. $-\log V_k$ standart Gumbel dağılımına sahip olduğundan bu, Gumbel gürültüsünün softmax verdiği sonucunun ikinci bir ispatıdır.
   :exlabel:`ex_mdl-distributions-exponential-races`

<!--en:7dcf7bc5-->
1. **Tam sayılar üzerinde maksimum entropi.** Sabit $m>0$ ortalamasına sahip $\{0,1,2,\dots\}$ üzerindeki $(p_0,p_1,p_2,\dots)$ dağılımlarını ele alın.
    1. Lagrange çarpanlarını (:numref:`subsec_mdl-lagrange-multipliers`) kullanarak $\sum_k p_k=1$ ve $\sum_k k\,p_k=m$ kısıtları altında $H[p]=-\sum_k p_k\log p_k$ Shannon entropisini maksimize edin. Durağan noktanın $p_k=(1-r)\,r^k$ geometrik dağılımı olduğunu gösterin ve $r$ parametresini $m$ cinsinden ifade edin.
    1. Türetimi $h(k)=1/k!$ taban ölçüsüne göre göreli entropi olan $H_h[p]=-\sum_k p_k\log\bigl(p_k/h(k)\bigr)$ için tekrarlayın ve durağan noktanın $\mathrm{Poisson}(m)$ olduğunu gösterin.
    1. $m=4$ değerinde her iki dağılımın Shannon entropisini sayısal olarak hesaplayın. Hangisi daha büyüktür ve neden öyle olmak zorundadır? İki dağılım altında $P(X\ge15)$ olasılıklarını karşılaştırın. Taban ölçüsü seçimi büyük sayımlar hakkında hangi varsayımı kodlar?
    1. Bir Lagrange fonksiyonunun durağan noktası her zaman bir maksimum olmak zorunda değildir. Her birini ortalaması $m$ değerine eşit bir üstel ailenin üyesi olarak sergileyip maksimum entropi önermesini kullanarak (a) ve (b) şıklarındaki iki dağılımın küresel maksimize ediciler olduğunu kanıtlayın.
   :exlabel:`ex_mdl-distributions-max-entropy-integers`

<!--en:e793a596-->
1. **Log-bölüşümden momentler.** :eqref:`eq_mdl-exp_family_moment` moment özelliği ve ikinci mertebe biçimi $\nabla^2A=\textrm{Cov}(T)$, moment hesaplarını türev alma işlemine dönüştürür.
    1. Poisson dağılımı için $A(\eta)=e^\eta$ olur. $A$ üzerinden ortalamayı ve varyansı türetin. $A$ fonksiyonunun hangi özelliği bunların eşit olmasını sağlar?
    1. Gauss dağılımı için doğal parametreler $\eta_1=\mu/\sigma^2$ ve $\eta_2=-1/(2\sigma^2)$ olarak verilir. $A=-\eta_1^2/(4\eta_2)-\frac12\log(-2\eta_2)$ olduğunu gösterin ve türev alarak $\mathbb{E}[x]$, $\mathbb{E}[x^2]$, $\textrm{Var}(x)$ ile $\textrm{Cov}(x,x^2)$ ifadelerini geri elde edin.
    1. Sabit $\mu$ konumlu ve $b$ ölçekli Laplace dağılımının yeterli istatistiği $T(x)=|x-\mu|$ biçimindedir. Bunu :eqref:`eq_mdl-exp_family` formunda yazın ve $A$ üzerinden $\mathbb{E}\,|x-\mu|$ ile $\textrm{Var}|x-\mu|$ büyüklüklerini hesaplayın. Sonucu $2b^2$ Laplace varyansına karşı kontrol edin.
    1. $n$ Gauss gözlemi için iki $\nabla A(\hat{\boldsymbol\eta})=\bar T$ moment eşleştirme denklemini yazın ve bunları $\hat\mu$ ile $\hat\sigma^2$ için çözün. $n=1$ olduğunda ne olur? Yanıtınızı $\bar T$ değerinin erişilebilir bir ortalama olması koşuluyla ilişkilendirin.
   :exlabel:`ex_mdl-distributions-log-partition-moments`

<!--en:b67b2ede-->
1. [code] **Probit ve logit.** Puan farkı $m=z_1-z_2$ olan iki sınıf için logit modeli $P(y=1)=\operatorname{sigmoid}(m)$ verirken, $s$ gürültü ölçekli probit modeli $P(y=1)=\Phi\bigl(m/(\sqrt2\,s)\bigr)$ verir.
    1. Bağımsız iki standart Gumbel değişkeninin farkının $\operatorname{sigmoid}(x)$ birikimli dağılım fonksiyonuna sahip olduğunu gösterin. Standart Gumbel dağılımının varyansı $\pi^2/6$ değerindedir. Birikimli dağılım fonksiyonu $\operatorname{sigmoid}(cx)$ olan dağılımın tıpkı standart Gauss gibi 1 varyansına sahip olmasını sağlayan $c$ ölçeğini bulun.
    1. $\max_x|\operatorname{sigmoid}(cx)-\Phi(x)|$ farkını en aza indiren $c$ ölçeğini ve bu maksimumun değerini sayısal olarak bulun. Bu ölçek neden (a) şıkkındakinden daha küçüktür?
    1. Sınıf 2'ye ait bir örnek $m>0$ ile karar sınırının yanlış tarafında yer alıyor. Logit modeli altındaki $-\log\operatorname{sigmoid}(-m)$ negatif log-olabilirliğinin $m$ ile $m+e^{-m}$ arasında kaldığını ve $m$'ye göre türevinin 1'den küçük olduğunu gösterin. $x>0$ için $\frac{x}{1+x^2}\,\phi(x)\le1-\Phi(x)\le\frac{\phi(x)}{x}$ sınırlarını kullanarak probit modeli altındaki $-\log\Phi\bigl(-m/(\sqrt2\,s)\bigr)$ negatif log-olabilirliğinin $m^2/(4s^2)$ gibi büyüdüğünü ve türevinin $m$ cinsinden doğrusal büyüdüğünü gösterin.
    1. Sınıf 1'den $x\sim\mathcal N(1,1)$ dağılımlı 100 girdi ve sınıf 2'den $x\sim\mathcal N(-1,1)$ dağılımlı 100 girdi çekin ve $m=wx+b$ tanımlayın. Her iki model altında maksimum olabilirlik ile $(w,b)$ parametrelerini uydurun. Ardından $x=6$ noktasında sınıf 2 olarak etiketlenmiş üç örnek ekleyin ve yeniden uydurun. Her model için bu yanlış etiketlenmiş örnekler varken elde edilen $w$ eğiminin onlar yokken elde edilen eğime oranını hesaplayın ve modeller arasındaki farkı (c) şıkkıyla açıklayın. $\log\Phi$ değerini `scipy.special.log_ndtr` gibi sayısal olarak kararlı bir yordamla hesaplayın.
   :exlabel:`ex_mdl-distributions-probit-logit`

<!--en:51ae1622-->
1. **Minimal kategorik aile.** ● Kategorik bir sonucu, $T(\mathbf x)=\mathbf x$, doğal parametreleri $\mathbf z$ ve $A(\mathbf z)=\log\sum_ke^{z_k}$ olan bir üstel aile biçiminde yazılmış $\mathbf p=\mathrm{softmax}(\mathbf z)$ sınıf olasılıklı bir $\mathbf x\in\{0,1\}^K$ one-hot vektörü olarak kodlayın.
    1. $\nabla^2 A(\mathbf z)$ matrisini hesaplayın ve bunun $\mathbf x$ one-hot vektörünün $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ kovaryansına eşit olduğunu gösterin. Her one-hot vektörü $\mathbf x\mathbf x^\top=\operatorname{diag}(\mathbf x)$ eşitliğini sağlar. $\nabla^2A(\mathbf z)\,\mathbf 1=\mathbf 0$ olduğunu ve bir veri kümesinin negatif log-olabilirliğinin gradyanının her $\mathbf z$ noktasında $\mathbf 1$ vektörüne dik olduğunu gösterin. Küçük adım büyüklüğüne sahip gradyan inişi bir $\mathbf z_0$ başlangıç noktasından logitler üzerinde çalışıyor ve veride her sınıf görülüyor. Gradyan inişi $\mathbf z$ vektörünün hangi fonksiyonunu hiçbir zaman değiştirmez? Dolayısıyla minimize edicilerden hangisine yaklaşır?
    1. $z_K=0$ sabitleyin. Bu seçim $\boldsymbol\eta=(z_1,\dots,z_{K-1})$ ve $T(\mathbf x)=(x_1,\dots,x_{K-1})$ ile minimal bir gösterim verir. Her $p_k>0$ olduğunda $\nabla^2A(\boldsymbol\eta)$ matrisinin pozitif tanımlı olduğunu gösterin. $n_1,\dots,n_K$ sınıf sayımları verildiğinde maksimum olabilirlik $\hat{\boldsymbol\eta}$ çözümü için $\nabla A(\hat{\boldsymbol\eta})=\bar T$ moment eşleştirme koşulunu çözün. Bir sınıf için $n_k=0$ olduğunda ne olur?
   :exlabel:`ex_mdl-distributions-minimal-categorical`

<!--en:194c095c-->
1. [code] **Poisson regresyonu.** ● Sayımlar için genelleştirilmiş bir doğrusal model, bir Poisson dağılımının doğal parametresini özniteliklerin afin bir fonksiyonu yapar: $\eta_i=\mathbf w^\top\mathbf x_i+b$ ile $y_i\mid\mathbf x_i\sim\mathrm{Poisson}(e^{\eta_i})$.
    1. Kaybı $(\mathbf w,b)$ cinsinden bir fonksiyon olarak yazmak için :eqref:`eq_mdl-exp_family_nll` negatif log-olabilirliğini kullanın ve gradyanı ile Hesse matrisini hesaplayın. Kaybın dışbükey olduğunu gösterin. Sıfır gradyan koşulu uydurulan $\hat m_i=e^{\hat\eta_i}$ ortalamaları üzerinde hangi denklemleri dayatır?
    1. $\mathbf x_i\sim\mathcal N(\mathbf 0,\mathbf I_2)$, $\mathbf w=(-0.3,1.0)$ ve $b=0.5$ ile $n=1000$ örnek üretin. Sıfırdan başlayarak $L$ kaybı için $\mathbf u\leftarrow\mathbf u-\bigl(\nabla^2L(\mathbf u)\bigr)^{-1}\nabla L(\mathbf u)$ adımını tekrarlayan Newton yöntemiyle $\mathbf u=(\mathbf w,b)$ parametrelerini uydurun ve çözümde (a) şıkkının denklemlerini kontrol edin.
    1. Koşullu ortalamalar $e^{\eta_i}$ kalırken sayımların aşırı yayılımlı hale gelmesi için her hızı ortalaması $1$ olan bağımsız bir $g_i\sim\mathrm{Gamma}(1,1)$ değişkeniyle çarpın. Poisson modelini bu şekilde üretilmiş $200$ veri kümesine ve çarpansız $200$ veri kümesine uydurun. Veri kümeleri boyunca tahminlerin ortalamasını ve standart sapmasını karşılaştırın. Ortalamanın davranışını (a) şıkkındaki denklemlerle açıklayın.
   :exlabel:`ex_mdl-distributions-poisson-regression`

<!--en:a682c82f-->
1. **Doğal parametrelerden eşlenik önseller.** ● Skaler bir $\eta$ doğal parametresi için :eqref:`eq_mdl-exp_family_conjugate` eşlenik önseli $p(\eta)\propto\exp\bigl(\nu\,\eta-\kappa\,A(\eta)\bigr)$ biçiminde yazılır ve $n$ gözlem onu $\nu\to\nu+\sum_i T(x_i)$ ve $\kappa\to\kappa+n$ kuralıyla günceller.
    1. Poisson dağılımı için $\eta=\log\lambda$ ve $A(\eta)=e^\eta$ olur. Jacobi çarpanını da ekleyerek $\eta$ değişkeninden $\lambda$ değişkenine geçin ve $\lambda$ üzerindeki önselin bir Gama dağılımı olduğunu gösterin. Biçim ve hız parametrelerini belirleyin ve güncellemenin :numref:`subsec_mdl-other-conjugate-pairs` içindeki Gama sonsalını yeniden ürettiğini doğrulayın.
    1. Bernoulli dağılımı için $\eta=\log\frac{\theta}{1-\theta}$ ve $A(\eta)=\log(1+e^\eta)$ olur. $\theta$ üzerindeki önselin $\mathrm{Beta}(\nu,\kappa-\nu)$ olduğunu gösterin ve normalleştirilebilir olduğu $(\nu,\kappa)$ değerlerini bulun.
    1. Logit üzerinde $\nu=\kappa=0$ düz önselini alın. Bu seçim $\theta$ üzerinde hangi yoğunluğu doğurur ve bu yoğunluk normalleştirilebilir midir? $n$ atışta $x$ tura geldikten sonra sonsal ne zaman normalleştirilebilirdir ve ortalaması nedir? Bunu $\theta$ üzerindeki $\mathrm{Beta}(1,1)$ tekdüze önseli altındaki :eqref:`eq_mdl-beta_posterior` sonsalının ortalamasıyla karşılaştırın. Bu karşılaştırma "düz bir önsel" ifadesi hakkında ne söyler?
   :exlabel:`ex_mdl-distributions-conjugate-recipe`

<!--en:2a77e68d-->
[Tartışmalar](https://d2l.discourse.group/t/36862)

<!--en:c3ce7f3d-->
Üstel Aile: Yeterli İstatistikler, Kümülantlar, Maksimum Entropi ve Eşleniklik<br>**kanonik form $h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ · maksimum entropi · $\nabla A = \mathbb{E}[T]$ ve $\nabla^2 A = \mathrm{Cov}(T)$ · GLM'ler · softmax kökenleri · eşlenik önseller**

<!--en:75ed21f2-->
::: {.slide title="Dört Regresyon, Dört Kayıp, Tek Gradyan"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:07628c5b-->
- **Tek bir evrensel eğitim kuralı:** Doğrusal, lojistik, softmax ve Poisson regresyonlarının tümü bire bir aynı gradyan formülünü paylaşır; çünkü hedef dağılımları **üstel aileye** aittir.

<!--en:0a86fbf5-->
- **Kanonik formun dört getirisi:** Kümülant türevleri ($\nabla A = \mathbb{E}[T]$, $\nabla^2 A = \mathrm{Cov}(T)$), dışbükey moment eşleştirmeli maksimum olabilirlik tahmini, maksimum entropi ve toplamsal eşlenik önseller.

<!--en:e5f2fc89-->
::: {.slide title="Bernoulli Dağılımını Üstel Forma Yeniden Yazmak"}

<!--en:734253f8-->
[Log-Bahis Oranı ve Softplus Nasıl Ortaya Çıkar?]{.kicker}

<!--en:803e3459-->
- **Doğal parametre (logit):** $\eta = \log\frac{p}{1-p} \in \mathbb{R}$; tersi $p = \mathrm{sigmoid}(\eta) = (1 + e^{-\eta})^{-1}$ lojistik sigmoid fonksiyonudur.

<!--en:4d7d6788-->
- **Log-bölüşüm (softplus):** $A(\eta) = -\log(1-p) = \log(1 + e^\eta)$, $P(X = x) = \exp(\eta x - A(\eta))$ dağılımını normalleştirir.

<!--en:c7a6e133-->
::: {.slide title="Kanonik Üstel Aile"}

<!--en:a89b98d4-->
[Genel Tanım ve Yeterli İstatistikler]{.kicker}

<!--en:63a52229-->
- **Dört yapı taşı:** Parametresiz $h(\mathbf{x}) \ge 0$ taban ölçüsü, $T(\mathbf{x}) \in \mathbb{R}^d$ yeterli istatistiği, $\boldsymbol{\eta} \in \mathbb{R}^d$ doğal parametresi ve $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$ log-bölüşüm normalleştiricisi.

<!--en:36fd2bb8-->
- **$T(\mathbf{x})$ neden yeterlidir:** Bağımsız ve özdeş dağılımlı $n$ çekiliş boyunca $\boldsymbol{\eta}$, veri kümesiyle yalnızca sabit boyutlu $\sum_{i=1}^n T(\mathbf{x}_i)$ toplamı üzerinden etkileşir.

<!--en:b9c0432b-->
::: {.slide title="Üstel Aile Üyeleri Kataloğu"}

<!--en:fed34223-->
[Ayrık ve Sürekli Dağılımları Birleştirmek]{.kicker}

<!--en:cf9c1f3a-->
Aşağıdaki her satır $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ biçiminde yazılır:

<!--en:44cc99cc-->
| Dağılım | Taban ölçüsü $h(\mathbf{x})$ | Yeterli istatistik $T(\mathbf{x})$ | Doğal parametre $\boldsymbol{\eta}$ | Log-bölüşüm $A(\boldsymbol{\eta})$ |

<!--en:6e12c38f-->
| **$\mathrm{Binomial}(n, p)$** ($n$ sabit) | $\binom{n}{x}$ | $x \in \{0, \dots, n\}$ | $\log\frac{p}{1-p}$ | $n\log(1 + e^\eta)$ |

<!--en:d6b14db7-->
| **$\mathrm{Categorical}(\mathbf{p})$** | $1$ | One-hot $\mathbf{y} \in \{0, 1\}^K$ | Logitler $\mathbf{z} \in \mathbb{R}^K$ | $\log \sum_{k=1}^K e^{z_k}$ |

<!--en:2ae19f18-->
| **$\mathrm{Laplace}(\mu, b)$** ($\mu$ sabit) | $1$ | $\|x - \mu\|$ | $-1/b < 0$ | $\log(-2/\eta)$ |

<!--en:5bf456a9-->
::: {.slide title="Üstel Ailenin Dışında Ne Kalır?"}

<!--en:dbc1f862-->
[Hareketli Destek ve Ağır Kuyruklu Dışbükey Olmama]{.kicker}

<!--en:de238aa4-->
- **Hareketli destek ($\mathrm{Unif}(0, \theta)$):** $[0, \theta]$ desteği $\theta$ parametresine bağlı olduğundan maksimum olabilirlik tahmini, moment eşleştiren bir ortalama yerine $\hat{\theta}_{\mathrm{MLE}} = \max_i x_i$ örneklem uç değeridir.

<!--en:bdb460e7-->
- **Cebirsel ağır kuyruklar (Student $t_\nu(\mu)$):** $\prod_{i=1}^n \bigl(1 + (x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$ çarpımının sabit boyutlu bir yeterli istatistiği yoktur (Pitman–Koopman–Darmois teoremi); bu da negatif log-olabilirliğini çok sayıda yerel minimuma sahip **dışbükey olmayan** bir fonksiyona dönüştürür.

<!--en:aaa0ffca-->
::: {.slide title="Jaynes'in Hileli Zarı ve Maksimum Entropi"}

<!--en:656a1723-->
[Üstel Form Nereden Gelir]{.kicker}

<!--en:8c2e5588-->
- **Shannon entropisi** nat cinsinden ortalama şaşkınlığı ölçer:
  $$H[p] = -\sum_{k=1}^K p_k \log p_k \quad (\text{fair die: } H = \log 6 \approx 1.792)$$

<!--en:aab796fa-->
- **Jaynes'in bulmacası:** 6 yüzlü bir zarın ortalama atışı $3.5$ yerine $\mathbb{E}[k] = 4.5$ geliyor. $\{3, 6\}$ üzerine $1/2$ kütle koymak $4.5$ ortalamasını tutturur ama $\{1, 2, 4, 5\}$ yüzlerinin olanaksız olduğunu varsayar ($H = \log 2 \approx 0.693$).

<!--en:eb855354-->
- **Maksimum entropi ilkesi:** $\mathbb{E}[k] = 4.5$ kısıtını sağlayan en az bağlayıcı dağılım **üstel eğimdir**:
  $$p_k = \frac{e^{\eta k}}{\sum_{j=1}^6 e^{\eta j}}, \quad \eta \approx 0.371 \quad (H \approx 1.614)$$

<!--en:97aff252-->
::: {.slide title="İkiye Bölme ile Maksimum Entropili Eğimi Bulmak"}

<!--en:5edd62b5-->
[Ortalama İstatistiğin Monotonluğu]{.kicker}

<!--en:bbd439f7-->
$\sum_k k\,p_k(\eta)$ ortalama zar değeri $\eta$ ile kesin artandır (türevi $\mathrm{Var}_\eta(k) > 0$); dolayısıyla 50 ikiye bölme adımı $\eta \approx 0.371$ değerini bulur:

<!--en:a21bdc60-->
**En az entropi kaybı:** Üstel eğim ortalamayı $3.5$ değerinden $4.5$ değerine taşımak için yalnızca $\log 6 - 1.614 \approx 0.18\text{ nats}$ entropiden vazgeçerken, $\{3, 6\}$ üzerindeki iki noktalı dağılım $1.10\text{ nats}$ kaybeder.

<!--en:ff20300f-->
::: {.slide title="Gibbs Eşitsizliği: KL Iraksaması Negatif Değildir"}

<!--en:95148b1d-->
[Tek Bir Teğet Doğrusu Küresel Optimalliği Kanıtlar]{.kicker}

<!--en:ad550695-->
- **Teğet doğrusu ispatı ($\log u \le u - 1$):** $u = p(\mathbf{x})/q(\mathbf{x})$ koymak $-D_{\mathrm{KL}}(q \| p) \le \sum_{q>0} q(\mathbf{x})\bigl(\frac{p(\mathbf{x})}{q(\mathbf{x})} - 1\bigr) = \sum_{q>0} p(\mathbf{x}) - 1 \le 0$ verir.

<!--en:fe5c60d1-->
- **Biriciklik:** $\log u = u - 1$ eşitliği yalnızca $u = 1$ noktasında sağlanır ve her yerde $p(\mathbf{x}) = q(\mathbf{x})$ olmasını zorunlu kılar.

<!--en:1d938266-->
::: {.slide title="Maksimum Entropi Teoremi ve Sonuçları"}

<!--en:0a73a7e9-->
[Moment Kısıtlı Her Maksimum Entropi Dağılımı Neden Üstel Ailedendir?]{.kicker}

<!--en:b1997ea0-->
$h(\mathbf{x})$ taban ölçüsüne göre göreli entropiyi $H_h[q] = -\sum_{\mathbf{x}} q(\mathbf{x})\log\frac{q(\mathbf{x})}{h(\mathbf{x})}$ olarak tanımlayın.

<!--en:12a9ed25-->
**Önerme:** $p(\mathbf{x}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ olsun ve $q$, ortalama istatistikleriyle eşleşen ($\mathbb{E}_q[T(\mathbf{x})] = \mathbb{E}_p[T(\mathbf{x})]$) *herhangi* bir dağılım olsun. O halde:

<!--en:fda14fd8-->
- **İki satırlık ispat:** $\log\frac{q}{h} = \log\frac{q}{p} + \log\frac{p}{h}$ ayrımını yapın. İlk toplam $-D_{\mathrm{KL}}(q \| p) \le 0$ olur. $\log\frac{p}{h} = \boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})$ ifadesi $T$ cinsinden doğrusal olduğundan ikinci toplam $q$ dağılımına yalnızca kısıtlanmış ortalaması üzerinden bağlıdır: $-\boldsymbol{\eta}^\top\mathbb{E}_q[T] + A(\boldsymbol{\eta}) = -\boldsymbol{\eta}^\top\mathbb{E}_p[T] + A(\boldsymbol{\eta}) = H_h[p]$. $\blacksquare$

<!--en:c635a798-->
- **Ünlü sonuçlar:**
  - **Kısıt yok ($K$ sonuç üzerinde $T \equiv 0$, $h \equiv 1$):** Tekdüze dağılım ($H = \log K$).
  - **$\mathbb{R}$ üzerinde sabit $\mu$ ortalaması ve $\sigma^2$ varyansı ($T(x) = (x, x^2)$, $h \equiv 1$):** $\mathcal{N}(\mu, \sigma^2)$ Gauss dağılımı.
  - **$\{0, 1, 2, \dots\}$ üzerinde sabit $m$ ortalaması ($T(k) = k$):** $h(k) = 1/k!$ iken $\mathrm{Poisson}(m)$, $h(k) = 1$ iken $\mathrm{Geometric}$.

<!--en:4e96a6de-->
::: {.slide title="Moment Özelliği: A(η) Türevleri"}

<!--en:41fb24d5-->
[Kümülant Üretimi ve Dışbükeylik]{.kicker}

<!--en:c1912d00-->
- **Türev alarak moment üretimi:** $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$ fonksiyonunun bir kez türevini almak $T(\mathbf{x})$ ortalamasını, iki kez türevini almak ise kovaryans matrisini verir.

<!--en:c930c4ce-->
- **Evrensel dışbükeylik:** Her kovaryans matrisi pozitif yarı tanımlı olduğundan $A(\boldsymbol{\eta})$ ve negatif log-olabilirlik $\boldsymbol{\eta}$ cinsinden **her zaman dışbükeydir**.

<!--en:3b5cd594-->
::: {.slide title="Otomatik Türev Alma ile Momentlerin Hesaplanması"}

<!--en:53c763aa-->
[Analitik ve Autograd Doğrulaması]{.kicker}

<!--en:cd4e1500-->
- **Bernoulli ($A(\eta) = \log(1 + e^\eta)$):** $A'(\eta) = \mathrm{sigmoid}(\eta) = p$ ve $A''(\eta) = \mathrm{sigmoid}(\eta)(1 - \mathrm{sigmoid}(\eta)) = p(1 - p)$.

<!--en:77a2b94a-->
- **Poisson ($\eta = \log\lambda$ ile $A(\eta) = e^\eta$):** $e^\eta$ kendi türevine eşit olduğundan $A'(\eta) = A''(\eta) = e^\eta = \lambda$ olur ve Poisson ortalamasının neden varyansına eşit olduğunu tek satırda açıklar.

<!--en:1e4d1412-->
::: {.slide title="Otomatik Türev Alma ile Momentlerin Hesaplanması"}

<!--en:53c763aa-2-->
[Analitik ve Autograd Doğrulaması]{.kicker}

<!--en:61ce9ed5-->
::: {.slide title="Dışbükey Moment Eşleştirme Olarak Maksimum Olabilirlik"}

<!--en:27e361ad-->
[Log-Olabilirliğin Küresel Optimizasyonu]{.kicker}

<!--en:db81be44-->
- Bağımsız ve özdeş dağılımlı $n$ gözlem $\mathbf{x}_1, \dots, \mathbf{x}_n$ için negatif log-olabilirlik $\boldsymbol{\eta}$ cinsinden dışbükeydir:
  $$\mathcal{L}(\boldsymbol{\eta}) = n\,A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top \sum_{i=1}^n T(\mathbf{x}_i) - \sum_{i=1}^n \log h(\mathbf{x}_i)$$

<!--en:c7596c75-->
- **Moment eşleştirme optimallik koşulu ($\nabla_{\boldsymbol{\eta}} \mathcal{L} = \mathbf{0}$):**
  $$\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T} = \frac{1}{n}\sum_{i=1}^n T(\mathbf{x}_i)$$

<!--en:05776037-->
- **Madeni para ($9/13$ tura):** $\mathrm{sigmoid}(\hat{\eta}) = \frac{9}{13} \implies \hat{\eta} = \log\frac{9}{4} \approx 0.811$. $\hat{\eta}$ noktasında ortalama negatif log-olabilirlik, uydurulan paranın entropisine eşittir ($0.617\text{ nats/flip}$).

<!--en:01bf27d6-->
::: {.slide title="Sınır Iraksaması ve Fazlalıklı Logitler"}

<!--en:51edc476-->
[Moment Eşleştirmenin Sonlu veya Biricik Çözümü Olmadığında]{.kicker}

<!--en:9b86decc-->
- **Erişilemeyen sınır ortalamaları ($13/13$ tura):** $\mathrm{sigmoid}(\eta) \in (0, 1)$ açık bir aralık olduğundan $\bar{T} = 1$ için sonlu çözüm yoktur (ağırlık sönümü olmayan doğrusal ayrılabilir lojistik regresyonda olduğu gibi $\hat{\eta} \to +\infty$).

<!--en:cd60726f-->
- **Minimal olmayan softmax logitleri:** One-hot koordinatlarının toplamı $\mathbf{1}^\top \mathbf{y} = 1$ olduğundan $\mathbf{z} \to \mathbf{z} + c\mathbf{1}$ kaydırması olasılıkları değiştirmez; `logsumexp` ($c = \max_k z_k$) taşmayı önlemek için bu özellikten yararlanır.

<!--en:a9728f43-->
::: {.slide title="Genelleştirilmiş Doğrusal Modeller ve Kanonik Bağlantılar"}

<!--en:62f2d42e-->
[Her Standart Kaybın Gradyanı Neden Girdi × (Tahmin − Hedef) Biçimindedir?]{.kicker}

<!--en:f87ef7f3-->
- **Kanonik bağlantı ($\boldsymbol{\eta} = \mathbf{W}^\top\mathbf{x}$):** $\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \boldsymbol{\mu}(\mathbf{x})$ üzerinden zincir kuralı, her üstel aile kaybı için girdi çarpı tahmin hatasını verir.

<!--en:7c5982ff-->
- **Dört GLM çıkışı:** Doğrusal regresyonda birim fonksiyon $\eta$, lojistik regresyonda $\mathrm{sigmoid}(\eta)$, çok sınıflı sınıflandırmada $\mathrm{softmax}(\boldsymbol{\eta})$ ve Poisson sayım regresyonunda $e^\eta$.

<!--en:a589a4e3-->
::: {.slide title="Softmax Kökenleri: Gürültülü Fayda ve Gumbel-Max"}

<!--en:5ecb751d-->
[Ayrık Seçim Kuramı ve Tam Kategorik Örnekleme]{.kicker}

<!--en:c0eb245f-->
Bir karar vericinin gürültüyle bozulmuş en yüksek puanlı sınıfı $y = \operatorname{argmax}_{k \in \{1,\dots,K\}}(z_k + \epsilon_k)$ kuralıyla seçtiğini varsayalım:

<!--en:6ea75f09-->
- **Gauss gürültüsü ($\epsilon_k \sim \mathcal{N}(0, s^2)$) neden $K > 2$ için tıkanır:** $P(y=1) = \Phi\!\left(\frac{z_1 - z_2}{\sqrt{2}s}\right)$ **probit** modeli, daha $K \ge 3$ olduğunda kapalı formu olmayan $(K-1)$ boyutlu sayısal bir integral gerektirir.

<!--en:76138d81-->
- **Önerme (Gumbel gürültüsü softmax verir):** $\epsilon_1, \dots, \epsilon_K$, birikimli dağılım fonksiyonu $G(t) = \exp(-e^{-t})$ olan bağımsız ve özdeş dağılımlı standart **Gumbel** değişkenleri ise $z_j + \epsilon_j$ değişkeninin birikimli dağılım fonksiyonu $\exp(-e^{z_j}e^{-t})$ olur. $S = \sum_{j=1}^K e^{z_j}$ ve $v = e^{-t}$ ile kazanan $t = z_k + \epsilon_k$ puanı üzerinden integral almak analitik olarak kapanır:
  $$P\Bigl(\operatorname*{argmax}_j (z_j + \epsilon_j) = k\Bigr) = \int_{-\infty}^{\infty} e^{z_k}e^{-t}\exp(-Se^{-t})\,dt = e^{z_k}\int_0^{\infty} e^{-Sv}\,dv = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}$$

<!--en:1c51e145-->
- **Düzgün maksimum olarak log-sum-exp:** Kazanan puanın kendisi $\max_j(z_j + \epsilon_j) \sim \mathrm{Gumbel}(\log \sum_j e^{z_j})$ dağılımını sağlar ve $\mathbf{z}$ vektörüne göre gradyanı softmax vektörüdür.

<!--en:8e1ea261-->
::: {.slide title="Gumbel-Max Hilesi ve Sıcaklık Ölçeklemesi"}

<!--en:57e1ad1c-->
[Softmax İçin Birleşen Üç Bakış Açısı]{.kicker}

<!--en:269a405a-->
- **1. Gumbel-Max örnekleyicisi:** $\operatorname{argmax}_k(z_k + T\epsilon_k) = \operatorname{argmax}_k(z_k/T + \epsilon_k)$ olduğundan $T > 0$ ölçekli Gumbel gürültüsü ekleyip argmax almak doğrudan $\mathrm{softmax}(\mathbf{z}/T)$ dağılımından tam örnekler çeker.

<!--en:7e204b39-->
- **2. İstatistiksel fizik (Boltzmann yasası):** $E_k = -z_k$ durum enerjisiyle $T$ sıcaklığında ısıl denge $p_k \propto e^{-E_k/T} = e^{z_k/T}$ olasılığını atar (aynı zamanda sabit $\sum_k p_k z_k$ beklenen logitinde maksimum entropi dağılımıdır).

<!--en:9a5c56e1-->
- **3. Probit ve logit kuyrukları:** $|\mathrm{sigmoid}(1.7x) - \Phi(x)| < 0.01$ olsa da yanlış etiketlenmiş bir aykırı değerde ($m \gg 0$) logit kaybı doğrusal ($\sim m$) büyürken probit kaybı karesel ($\sim m^2/4s^2$) büyür.

<!--en:12909654-->
::: {.slide title="Gumbel-Max Hilesi ve Sıcaklık Ölçeklemesi"}

<!--en:57e1ad1c-2-->
[Softmax İçin Birleşen Üç Bakış Açısı]{.kicker}

<!--en:8d5ec2cc-->
$T = 1$ ve $T = 2$ sıcaklıklarında $10^5$ deneme boyunca $\mathbf{z} = (2, 1, 0.1, -1)$ üzerinde Gumbel-max örnekleyicisinin doğrulanması:

<!--en:2e0f165e-->
::: {.slide title="Bayesçi Güncelleme ve Beta Eşlenik Önseli"}

<!--en:b1539098-->
[Nokta Tahminlerinden Sonsal Dağılımlara]{.kicker}

<!--en:17bd9033-->
- **Toplamsal sözde sayımlar:** $(a, b)$ önsel parametreleri, gözlenen $(x, n-x)$ sayımlarına doğrudan eklenen sanal tura ve yazılar gibi davranır.

<!--en:8399a6e0-->
- **Ortalama ve mod:** $\frac{a+x}{a+b+n}$ sonsal ortalaması $(a, b)$ sözde sayımlarını kullanırken ($\mathrm{Beta}(1,1)$ altında $\frac{x+1}{n+2} = \frac{2}{3}$ Laplace kuralını verir), $\frac{a+x-1}{a+b+n-2}$ modu $(a-1, b-1)$ değerlerini kullanır.

<!--en:c0f2cdd9-->
::: {.slide title="Sonsal Daralma ve Eşlenik Olmayan Izgara Önselleri"}

<!--en:fdd53a3b-->
[Analitik Beta Güncellemesi ve 1B Sayısal İntegrasyon]{.kicker}

<!--en:d506b15b-->
- **$1/\sqrt{n}$ hızında daralma:** $\mathrm{Beta}(1, 1)$ önselinden başlayarak $9/13$ tura $\mathrm{Beta}(10, 5)$ ($\mathrm{sd} \approx 0.118$) verirken, $90/130$ tura $\mathrm{Beta}(91, 41)$ ($\mathrm{sd} \approx 0.040$, yani $\sqrt{133/16} \approx 2.9\times$ daha küçük) verir.

<!--en:4d084765-->
- **Eşlenik olmayan önsel (log-bahis üzerinde $\eta \sim \mathcal{N}(0, 1)$):** Değişken değiştirmeyle $p(\theta) = \frac{\phi(\eta)}{\theta(1-\theta)}$ bir Beta yoğunluğu değildir, ancak 1B uzayda ince bir ızgara $p(\theta)P(x\mid\theta)$ çarpımını doğrudan normalleştirir:

<!--en:7801c83b-->
::: {.slide title="Evrensel Eşleniklik ve Dirichlet Düzgünleştirmesi"}

<!--en:2fbb70db-->
[Genel Üstel Aile Önselleri]{.kicker}

<!--en:988f871a-->
**Önerme (evrensel eşlenik önsel):** Her $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ üstel aile olabilirliği, $\boldsymbol{\nu} \in \mathbb{R}^d$ sözde istatistik toplamı ve $\kappa > 0$ sözde örneklem büyüklüğüyle parametrelendirilen bir eşlenik önsel kabul eder:

<!--en:8906cc36-->
| Eşlenik çift | Önsel yoğunluğu | Gözlenen veri ($n$ çekiliş) | Sonsal güncelleme | Uygulamalı makine öğrenmesi kullanımı |

<!--en:7f97e97a-->
| **Beta–Binom** | $\mathrm{Beta}(\theta \mid a, b)$ | $x$ tura, $n - x$ yazı | $\mathrm{Beta}(a + x,\ b + n - x)$ | İkili doğruluk ve A/B tıklama oranları |

<!--en:fcf0ad5f-->
| **Gama–Poisson** | $\mathrm{Gamma}(\lambda \mid a, b)$ | Toplam sayım $\sum_{i=1}^n x_i$ | $\mathrm{Gamma}(a + \sum_i x_i,\ b + n)$ | Geliş hızı tahmini ($b$ pencerede $a$ olay) |

<!--en:3aae0783-->
| **Dirichlet–Multinom** | $\mathrm{Dir}(\mathbf{p} \mid \mathbf{a}) \propto \prod_{k=1}^K p_k^{a_k - 1}$ | Sınıf sayım vektörü $\mathbf{x}$ | $\mathrm{Dir}(\mathbf{a} + \mathbf{x})$ | **Bir ekleme düzgünleştirmesi:** $(3,0,1)$ sayımları ve $\mathrm{Dir}(\mathbf{1}) \to$ ortalama $(4/7, 1/7, 2/7) \ne 0$ |

<!--en:19d0e625-->
::: {.slide title="Kavram Kontrolü: Kümülantlar, GLM'ler ve Eşleniklik"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:cad67d0d-->
Üç problem üzerinde üstel aile bilginizi sınayın:

<!--en:f7aba96d-->
1. **Log-bölüşümden momentler:** $\mathrm{Exp}(\lambda)$ üstel dağılımı $T(x) = x$, $\eta = -\lambda < 0$ doğal parametresi ve $A(\eta) = -\log(-\eta)$ fonksiyonuna sahiptir. $\mathbb{E}[X]$ ve $\mathrm{Var}(X)$ ifadelerini geri elde etmek için $A'(\eta)$ ve $A''(\eta)$ türevlerini hesaplayın.

<!--en:dc5fd1c0-->
2. **Poisson GLM gradyan adımı:** Kanonik bağlantılı bir Poisson regresyon modeli ($\eta = \mathbf{w}^\top\mathbf{x}$ ile $\hat{\lambda} = e^\eta$), $\mathbf{x}$ girdisi için $\hat{\lambda} = 3$ tahmin ediyor ve $y = 5$ sayımını gözlemliyor. Negatif log-olabilirliğin $\eta$ ve $\mathbf{w}$ göre gradyanı nedir?

<!--en:834924b9-->
3. **Dirichlet bir eklemeli yumuşatması:** 4 sözcüklü bir dağarcıkta gözlenen sayımlar $\mathbf{x} = (5, 0, 1, 0)$ ($n = 6$) olarak veriliyor. Tekdüze $\mathrm{Dir}(1, 1, 1, 1)$ önseli altındaki sonsal ortalama ile maksimum olabilirlik olasılık vektörü nedir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:a54dffd4-->
1. $A'(\eta) = -\frac{1}{\eta} = \mathbf{\frac{1}{\lambda} = \mathbb{E}[X]}$ ve $A''(\eta) = \frac{1}{\eta^2} = \mathbf{\frac{1}{\lambda^2} = \mathrm{Var}(X)}$.

<!--en:3dcfc7a4-->
2. $\nabla_\eta \mathcal{L} = \mu - T(y)$ uyarınca $\eta$ göre türev **$3 - 5 = -2$** ve $\mathbf{w}$ göre gradyan **$-2\mathbf{x}$** olur (böylece gradyan inişi $\eta$ değerini artırır ve $\hat{\lambda}$ tahminini $5$'e doğru iter).

<!--en:a3bdbeb2-->
3. $\hat{\mathbf{p}}_{\mathrm{MLE}} = (5/6, 0, 1/6, 0)$ görülmeyen sözcüklere sıfır olasılık atar. $\mathrm{Dir}(1,1,1,1)$ sonsalı ise sonsal ortalaması **$(0.6, 0.1, 0.2, 0.1)$** olan $\mathrm{Dir}(6, 1, 2, 1)$ dağılımıdır.

<!--en:4f655948-->
::: {.slide title="Özet: Üstel Aile"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:0b8311d5-->
| Temel özellik | Matematiksel ifade | Madeni para / örnek sonucu | Derin öğrenmedeki önemi |

<!--en:8b294cd7-->
| **Kanonik form** | $p(\mathbf{x}\mid\boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ | Bernoulli: $\eta = \log\frac{p}{1-p}$, $A(\eta) = \log(1+e^\eta)$ | Bernoulli, kategorik, Gauss ve Poisson dağılımlarını birleştirir |

<!--en:316cb7d6-->
| **Yeterli istatistikler** | $\prod_{i=1}^n p(\mathbf{x}_i\mid\boldsymbol{\eta}) \propto \exp(\boldsymbol{\eta}^\top \sum_i T(\mathbf{x}_i) - nA(\boldsymbol{\eta}))$ | Toplam tura sayısı $\sum_i x_i = 9$ tüm bilgiyi taşır | Keyfi büyüklükteki veri kümelerini sabit boyutlu toplamlara sıkıştırır |

<!--en:695d4855-->
| **Maksimum entropi** | $\mathbb{E}_q[T]=\mathbb{E}_p[T]$ iken $H_h[q] = H_h[p] - D_{\mathrm{KL}}(q \| p) \le H_h[p]$ | Hileli zar ($\mathbb{E}=4.5$): $p_k \propto e^{0.371k}$ eğimi | Gauss, Poisson ve Boltzmann dağılımlarının neden doğduğunu açıklar |

<!--en:388932f6-->
| **Kümülant türevleri** | $\nabla A(\boldsymbol{\eta}) = \mathbb{E}[T(\mathbf{x})]$; $\nabla^2 A(\boldsymbol{\eta}) = \mathrm{Cov}(T(\mathbf{x})) \succeq \mathbf{0}$ | Poisson $A(\eta) = e^\eta \implies \text{mean} = \text{var} = \lambda$ | $A(\boldsymbol{\eta})$ ve negatif log-olabilirliğin küresel dışbükeyliğini kanıtlar |

<!--en:ad1b747e-->
| **Moment eşleştirme ve GLM'ler** | $\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T}$; $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{x}(\boldsymbol{\mu}(\mathbf{x}) - T(y))^\top$ | $\mathrm{sigmoid}(\hat{\eta}) = 9/13$; $\bar{T} \in \{0, 1\}$ ise ıraksar | Farklı kayıplar boyunca evrensel çıktı katmanı gradyanı |

<!--en:6e7283ad-->
| **Softmax ve eşleniklik** | $\operatorname{argmax}_k(z_k + T\epsilon_k) \sim \mathrm{softmax}(\mathbf{z}/T)$; $\boldsymbol{\nu} \to \boldsymbol{\nu}+\sum_i T_i$ | $\mathrm{Beta}(1,1) \to \mathrm{Beta}(10,5)$, ortalama $2/3$ | Gumbel-max örneklemesi, sıcaklık ve Laplace düzgünleştirmesi |
