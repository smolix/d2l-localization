<!--en:3644fdb1-->
# Maksimum Olabilirlik

<!--en:e92cc6a3-->
Bir madeni parayı on üç kez attığımızı ve dokuz tura ile dört yazı gördüğümüzü varsayalım. Herkes tura gelme olasılığını $9/13\approx 0.69$ olarak tahmin eder. Ne var ki iki doğal soru hemen peşinden gelir: neden özellikle bu sayı ve ona ne kadar güvenmeliyiz? Para yine de adil olabilir mi?

<!--en:c68c9c18-->
Tek bir ilke her iki soruyu da yanıtlar: gözlemlenen verinin altında en olası olduğu parametreleri seçin. Bu, *maksimum olabilirlik* ilkesidir ve bu kitaptaki hemen her eğitim kaybının temelinde yer alır. Madeni para için $9/13$ değerini döndürür. Bir sinir ağı içinse hedeflerdeki gürültüye ilişkin bir varsayımı minimize ettiğimiz kayba dönüştürür: önceki bölümlerin iyi çalıştıkları için benimsediği karesel hata ve çapraz entropinin her ikisi de bu yolla ortaya çıkar. Dikkat çekici biçimde, aynı kayıp verinin parametreleri ne kadar sıkı sabitlediğini de söyler. Kayıp minimumu etrafında ne kadar keskin bükülürse hata çubuğu o kadar küçülür ve madeni paramız için bu eğrilik, on üç atışın adil bir parayı elemeye yetip yetmediğini bize söyleyecektir.

<!--en:cc540d0a-->
Daha önce :numref:`sec_mdl-statistics`, örneklem ortalaması veya örneklem oranı gibi kapalı biçimde verilen tahmin edicilerin hatasını ölçmüştü. Burada tahmin edici bir optimizasyon problemiyle tanımlanır ve hata çubuğu doğrudan kaybın kendisinden çıkar. Önce önceki bölümlerdeki standart kayıpların maksimum olabilirlikten nasıl türediğini göstereceğiz. Ardından bölümün kalbine döneceğiz: maksimum olabilirlik tahmini ne kadar doğrudur? Örneklem büyüdükçe tahmin hatasının varyansı kaybın eğriliğiyle belirlenen Gauss dağılımlı hale geldiğini söyleyen temel sonuç, akılda tutulması gereken sonuçtur. Son olarak, üst üste üç tura görmek veri kıt olduğunda nelerin ters gittiğini ve veriyi görmeden önceki bir önsel inancın nasıl bir düzenlileştiriciye dönüştüğünü gösterir. Her gözlemin bir kısmının gizli kaldığı modeller ise :numref:`sec_mdl-latent-em-elbo` içinde ele alınır.

<!--en:41bbec26-->
## Maksimum Olabilirlik İlkesi

<!--en:00296956-->
Olasılıksal bir model, üretmiş olabileceği her veri kümesine bir olasılık atar. Veri elimize geçtiğinde bu bakış açısını tersine çeviririz: gözlemlenen veriyi sabit tutar ve parametrelerin her aday değerinde bu verinin ne kadar olası olduğunu sorarız.

<!--en:08a25fd0-->
Bir modelin parametrelerini $\boldsymbol{\theta}$, gözlemlenen veri kümesini ise $X$ ile gösterelim. **Olabilirlik** (likelihood), gözlemlenen verinin olasılığının (veya sürekli veri için yoğunluğunun) parametrelerin bir fonksiyonu olarak görülmesidir: $P(X\mid\boldsymbol{\theta})$. **Maksimum olabilirlik tahmini** (MLE) ise bu fonksiyonu maksimize eden parametre değeridir:

<!--en:87107ceb-->
Tüm aday parametreler arasında MLE, gerçekte gözlemlediğimiz veriyi en olası kılan parametredir. Bu kuralın $\boldsymbol{\theta}$ parametresini rastgele bir değişken olarak değil, bilinmeyen bir sabit olarak ele aldığına dikkat edin: olasılıkları parametre değerlerine değil veri kümelerine atar. Bu ayrım :numref:`subsec_mdl-map` içinde önselleri tanıttığımızda önem kazanacaktır.

<!--en:9de53f69-->
### Madeni Para

<!--en:72271f94-->
Yanlı bir madeni para, ilkeyi baştan sona işletebileceğimiz en basit modeldir. Tek parametresi tura gelme olasılığı olan $\theta$ değeridir. :numref:`sec_mdl-distributions` içinde bu sayıya $p$ demiştik; artık tahmin edilecek bir bilinmeyen olduğundan $\theta$ yazıyoruz. Atışlar bağımsız olduğundan olasılıkları çarpılır; dolayısıyla $n_H$ tura ve $n_T$ yazı içeren belirli bir dizinin olasılığı

<!--en:b9162c58-->
olur. $\theta$ parametresinin bir fonksiyonu olarak bakıldığında bu ifade olabilirliktir. $n_H=9$ tura ve $n_T=4$ yazı içeren on üç atışlık HHHTHTTHHHHHT dizimiz için olabilirlik $\theta^9(1-\theta)^4$ biçimindedir. Adil bir para bu diziye $2^{-13}\approx 1.2\times10^{-4}$ olasılığını atarken, $\theta=9/13$ parametreli bir para yaklaşık $2.7$ kat daha büyük olan $3.3\times10^{-4}$ olasılığını atar.

<!--en:e8a8035e-->
Maksimumun yerini bulmak için önce logaritma alırız. Logaritma kesin artan olduğundan maksimumun yerini değiştirmez, üstelik çarpımı kolayca türevi alınan bir toplama dönüştürür. Türevi sıfıra eşitlemek

<!--en:f845be7a-->
sonucunu verir. $\theta=0$ ve $\theta=1$ uç noktaları hem tura hem yazı içeren herhangi bir diziye sıfır olasılık atadığından maksimum $(0,1)$ iç bölgesinde yer almalıdır ve bu durağan nokta gerçekten de küresel maksimize edicidir. Aynı hesabı :eqref:`eq_mdl-coin-like` ile verilen genel olabilirlik için tekrarlamak

<!--en:99261961-->
bağıntısını verir. Bir madeni paranın yanlılığının MLE değeri, sezgilerin gerektirdiği gibi gözlemlenen tura frekansından ibarettir. Ancak türeve yakından bakın: her atışı $x\in\{0,1\}$ olarak kodladığımızda (tura için $x=1$, yazı için $x=0$), türev her atış için bir terim içeren $x/\theta-(1-x)/(1-\theta)$ toplamıdır. Her terim tek bir gözlemin log-olasılığının gradyanıdır ve $\hat\theta$ tahmininin doğruluğunu ölçtüğümüzde başrolü üstlenecektir.

<!--en:cc6aa2b7-->
Şimdi aynı frekansın on kat fazla atıştan, yani $130$ atışta $90$ turadan geldiğini varsayalım. Nokta tahmini yalnızca orana bağlı olduğundan değişemez. Değişen şey, verinin bu tahmini ne kadar keskin biçimde öne çıkardığıdır. Aşağıda her iki olabilirliği de kendi maksimumuna bölerek iki eğrinin tek bir dikey ekseni paylaşacağı şekilde çiziyoruz.

<!--en:725f24b2-->
Her iki eğri de $9/13\approx 0.69$ noktasında tepe yapar, ancak ikincisi yaklaşık üç kat daha dardır. Bu bölümün ilerleyen kısımlarında bu tepenin genişliğini kesin bir hata çubuğuna dönüştüreceğiz.

<!--en:621112da-->
### Negatif Log-Olabilirlik

<!--en:90c51331-->
Madeni para bize kapalı biçimli bir yanıt verdi. Milyonlarca parametreli bir modelde kapalı biçim yoktur; bu yüzden sayısal olarak optimize etmemiz gerekir ve kayan nokta aritmetiğinde ham olabilirlik kullanılamaz. $n$ bağımsız veri noktasıyla ham olabilirlik $n$ olasılığın çarpımıdır:

<!--en:c899d086-->
ve bu çarpanların her biri $[0,1]$ aralığında yer alır. $1/2$ civarındaki bir milyar çarpanın çarpımı yaklaşık $(1/2)^{10^9}$ eder; bu değer biz daha gradyan hesaplayamadan her kayan nokta biçiminde alt taşmayla sıfıra düşer.

<!--en:2f3b9197-->
Logaritma almak bu çarpımı sayısal aralık içinde rahatça kalan bir toplama dönüştürür:

<!--en:422baa99-->
Dolayısıyla olabilirliği maksimize etmek, $\log P(X\mid\boldsymbol{\theta})$ *log-olabilirliğini* maksimize etmeye eşdeğerdir. Optimizasyon yordamları amaç fonksiyonlarını maksimize etmek yerine kayıpları minimize edecek biçimde yazıldığından, işareti ters çevirir ve **negatif log-olabilirliği** (NLL) tanımlarız:

<!--en:bd443aad-->
NLL, modelin her veri noktasındaki şaşkınlığını ölçen, gözlem başına bir terimli bir toplamdır. Madeni para için $\ell(\theta) = -\big(n_H\log\theta + n_T\log(1-\theta)\big)$ biçimindedir ve sanki kapalı biçimli çözüm yokmuş gibi onu gradyan inişiyle minimize etmemize hiçbir engel yoktur. Aşağıda yaklaşık dokuz milyon atış üzerinde gradyan inişi çalıştırıyor ve sonucu $n_H/(n_H+n_T)$ ile karşılaştırıyoruz.

<!--en:f3aa628c-->
Gradyan inişi $0.9713$ değerine ulaşarak gözlemlenen frekansla yazdırılan tüm basamaklarda eşleşir. $10^{-9}$ öğrenme oranı çok küçük görünür ve kaybı toplamak bizi buna mecbur bırakır: yaklaşık dokuz milyon atış üzerinden toplanan bir kaybın gradyanı $n$ çarpanı taşır, dolayısıyla en büyük kararlı adım büyüklüğü bununla orantılı olarak küçülür (:numref:`subsec_mdl-quadratic-model`). Kitap boyunca mini yığın kayıplarının örnekler üzerinden toplam yerine ortalama almasının nedeni budur.

<!--en:12d31a22-->
Logaritma almak gradyana da temiz bir toplamsal biçim kazandırır:

<!--en:1514f5ea-->
burada her örnek için bağımsız bir terim yer alır; oysa çarpım kuralını doğrudan olabilirliğe uygulamak $n-1$ çarpanlı $n$ adet çarpım üretirdi. Sonuç olarak, rastgele bir örnek mini yığını $\nabla\ell$ gradyanının yansız bir tahminini verir ve stokastik gradyan inişini mümkün kılan da budur.

<!--en:9dab9615-->
## Negatif Log-Olabilirlik Olarak Kayıplar

<!--en:c6d5823b-->
Madeni para için NLL fonksiyonunu doğrudan olasılıksal bir modelden türettik. Önceki bölümlerde ise karesel hata ve çapraz entropi gibi eğitim kayıplarını doğrudan yazdık ve işe yaradıkları için kullandık. Bu standart kayıpların çoğunun kılık değiştirmiş negatif log-olabilirlikler olduğu ortaya çıkar; bu da bir kayıp fonksiyonu seçmenin verinin olasılıksal bir modelini seçmek anlamına geldiğini gösterir.

<!--en:c902b856-->
### Çapraz Entropi ve Entropi Tabanı

<!--en:0b93d8d9-->
Bir sınıflandırıcının eğitim kaybı bir ortalama NLL değeridir ve eğitim eğrisi çoğu zaman sıfıra ulaşmak yerine pozitif bir değerde düzleşir. Bu değerin neyi temsil ettiğini ve en fazla ne kadar düşebileceğini anlamak için ortalama NLL'yi tekil örnekler yerine ayrık sonuçlar üzerinden alınan bir toplam olarak yeniden yazalım. Örneklemin *ampirik dağılımını* $\hat p_{\textrm{data}}$ ile gösterelim: $n$ gözlem arasında $n_x$ kez görünen bir $x$ sonucu, gözlemlenen frekansı olan $\hat p_{\textrm{data}}(x) = n_x/n$ olasılığını alır. Madeni para dizimiz için $\hat p_{\textrm{data}}(\textrm{H}) = 9/13$ ve $\hat p_{\textrm{data}}(\textrm{T}) = 4/13$ olur.

<!--en:aae716fc-->
Şimdi veri noktaları üzerinden alınan toplamı, $x_i = x$ olan tüm gözlemleri bir araya toplayarak *farklı sonuçlar* üzerinden alınan bir toplam halinde yeniden gruplayalım. Madeni parada dokuz tura bir araya gelerek dokuz adet $\log p_{\boldsymbol{\theta}}(\textrm{H})$ kopyası oluşturur; böylece tura ortalamaya $9/13$, yazı ise $4/13$ ağırlığıyla girer. Genel durumda,

<!--en:5b13c9f0-->
Sağ taraf ampirik dağılımdan modele olan $\textrm{CE}(p,q)=-\sum_x p(x)\log q(x)$ *çapraz entropisidir*. Pozitif $1/n$ sabitiyle ölçeklemek minimize edicinin yerini değiştirmediğinden, ayrık sonuçlar için maksimum olabilirlik çapraz entropiyi minimize etmeye eşdeğerdir. Tek satırlık bir yeniden gruplama, bir sınıflandırma kaybının neden bu adı taşıdığını açıklar.

<!--en:c1ecf05e-->
Bu çapraz entropi ne kadar düşebilir? Verinin sabitlediği bir parçaya ve modelin belirlediği bir parçaya temiz biçimde ayrılır. :numref:`subsec_mdl-max-entropy-derivation` içinden hatırlayacağımız üzere sonlu bir küme üzerindeki bir $p$ dağılımının entropisi, ortalama şaşkınlığı olan $H(p) = -\sum_x p(x)\log p(x)$ değeridir. Kullback-Leibler (KL) ıraksaması $D_{\textrm{KL}}(p\,\|\,q) = \sum_x p(x)\log\frac{p(x)}{q(x)}$ ise gerçekte $p$ geçerliyken $q$ dağılımını kullanmanın getirdiği ortalama ek şaşkınlığı ölçer (:numref:`sec_mdl-information_theory` her ikisini de ayrıntılı olarak geliştirir). Bölüm boyunca doğal logaritma kullanıyoruz; dolayısıyla üç niceliğin tamamı *nat* birimiyle ölçülür. $\sum_x p(x)\log p(x)$ eklenip çıkarıldığında

<!--en:cb90934e-->
elde edilir. Entropinin yalnızca $p$'ye bağlı olduğuna, yalnızca KL ıraksamasının $q$ modeline bağlı olduğuna dikkat edin. Gibbs eşitsizliği uyarınca (:numref:`subsec_mdl-max-entropy-derivation`), KL ıraksaması hiçbir zaman negatif olmaz ve yalnızca $q=p$ olduğunda sıfırlanır.

<!--en:1f720c5e-->
$p=\hat p_{\textrm{data}}$ ve $q=p_{\boldsymbol{\theta}}$ koyduğumuzda, eğitim kaybının hiçbir zaman gözlemlenen frekansların entropisinin altına düşemeyeceğini ve bu tabana ancak model ailesi bu frekansları bire bir yeniden üretebildiğinde değeceğini görürüz. Eğitimin azaltabileceği tek şey ampirik frekanslardan modele olan KL ıraksamasıdır. Madeni paramız için taban $H(9/13) = -\tfrac{9}{13}\log\tfrac{9}{13}-\tfrac{4}{13}\log\tfrac{4}{13} =
0.617$ nattır. Adil para modelinin çapraz entropisi $\log 2 = 0.693$ nattır ve $0.076$ natlık bir KL farkı bırakır; $\theta=0.9$ parametreli bir model ise $0.164$ natlık bir fark bırakır. :numref:`fig_mdl-mle-kl` tüm eğriyi çizer.

<!--en:6969a66f-->
![Model yanlılığı $\theta$ parametresinin bir fonksiyonu olarak madeni para verisi ($9$ tura ve $4$ yazı) için atış başına çapraz entropi. Kayıp hiçbir zaman gözlemlenen frekansların entropisi olan $0.617$ nat değerinin (kesikli çizgi) altına düşmez, bu tabana $9/13$ MLE noktasında değer ve diğer her $\theta$ değerinde tabanı veri frekanslarından modele olan KL ıraksaması (turuncu eğri) kadar aşar: $\theta=1/2$ noktasında $0.076$ nat ve $\theta=0.9$ noktasında $0.164$ nat.](../img/mdl-prob-mle-kl.svg)

<!--en:1fcb2650-->
Aynı özdeşlik bir sınıflandırıcı için de geçerlidir. Bir sınıflandırıcı $p_{\boldsymbol{\theta}}(y\mid\mathbf x)$ dağılımını modeller ve ortalama NLL değeri eğitim kümesi üzerinde $-\log p_{\boldsymbol{\theta}}(y_i\mid\mathbf x_i)$ değerlerinin ortalamasını alır. Örnekleri girdilerine göre gruplamak, o girdideki ampirik etiket frekanslarının $\hat p_{\textrm{data}}$ rolünü üstlendiği çapraz entropi ayrışımını her farklı girdi için geri kazandırır (Alıştırma :exref:`ex_mdl-maximum-likelihood-cross-entropy-floor`). One-hot etiketler ve bir softmax çıktısı için bu ortalama NLL, tam olarak :numref:`sec_softmax` içindeki softmax çapraz entropi kaybıdır. Tipik bir veri kümesinde her eğitim girdisi yalnızca bir kez görünür; bu nedenle her girdideki ampirik etiket dağılımı one-hot biçimindedir ve etiketler ne kadar gürültülü olursa olsun eğitim kaybı tabanı sıfırdır. Uygulayıcıların karşılaştığı indirgenemez taban ise ayrılmış veri üzerinde ortaya çıkar; burada beklenen kayıp, girdiler verildiğinde etiketlerin koşullu entropisinin altına düşemez (:numref:`subsec_mdl-irreducible-loss`).

<!--en:60cc2b99-->
Bir dil modeli, çok geniş bir etiket kümesine sahip aynı sınıflandırıcıdır: girdi o ana kadarki metin, etiket bir sonraki belirteçtir ve eğitim belirteç başına ortalama NLL'yi minimize eder. Bu değer genellikle üsteli olan *şaşkınlık* (perplexity) üzerinden raporlanır (:numref:`subsec_perplexity`); şaşkınlık, aynı ortalama sürprize yol açacak eşit olasılıklı belirteç sayısıdır. Burada ayrılmış veri üzerindeki taban sıfırdan çok uzaktır. Çoğu cümle pek çok makul biçimde devam edebilir; bu yüzden bir sonraki belirtecin koşullu entropisi büyüktür ve ne kadar büyük olursa olsun hiçbir model ayrılmış veri kaybını bunun altına indiremez.

<!--en:b83d2ebc-->
### Yoğunluklar

<!--en:238fc373-->
Sürekli veri için olabilirliği tanımlamak fazladan bir adım gerektirir. Tek bir tam gerçel sayıyı gözlemleme olasılığı sıfırdır; dolayısıyla kelimesi kelimesine alındığında olabilirlik her $\boldsymbol{\theta}$ için $0$ olur ve bir parametre seçimini diğerinden ayırt edemezdi. Bunun yerine her gözlemin yalnızca küçük bir $\epsilon$ toleransı içinde eşleşmesini ister, ardından $\epsilon$ teriminin optimizasyondan düştüğünü görürüz.

<!--en:d5142451-->
$p(x\mid\boldsymbol{\theta})$ yoğunluklu bağımsız ve özdeş dağılımlı $x_1,\ldots,x_n$ gözlemleri için, her $X_i$ değişkeninin $x_i$ etrafında $\epsilon$ genişlikli bir aralığa düşme olasılığı $\epsilon$ cinsinden birinci mertebede şöyledir:

<!--en:674e2ec1-->
Negatif logaritma alındığında şu ifade elde edilir:

<!--en:7ccc9105-->
$\epsilon$ toleransı ifadeye yalnızca $\boldsymbol{\theta}$ parametresine bağlı olmayan toplamsal $-n\log\epsilon$ sabiti üzerinden girer. Dört basamak veya dört yüz basamak hassasiyet istemek minimize edicinin yerini değiştirmeden yalnızca bu sabiti kaydırır; bu nedenle onu atar ve tıpkı ayrık durumda olduğu gibi $-\sum_i \log p(x_i\mid\boldsymbol{\theta})$ toplamını minimize ederiz. Bir yoğunluk değerinin tek başına bir olasılık olmadığını unutmayın: yalnızca $\epsilon\, p(x_i\mid\boldsymbol{\theta})$ çarpımı bir olasılığa yaklaşır; dolayısıyla $p$, $x$'in ters birimini taşır ve $1$'i aşabilir.

<!--en:f9e9c160-->
Çapraz entropi özdeşliğinin anakütle biçimi sürekli veriye doğrudan taşınır. Örneklem üzerindeki ortalama negatif log-yoğunluk amaç fonksiyonumuz olmaya devam eder ve gerçek veri üretici yoğunluk $p_\star$ altındaki beklentisi,

<!--en:dd145cb3-->
toplamların yerini integrallerin aldığı aynı ekleme-çıkarma argümanıyla elde edilir. *Diferansiyel entropi* $h(p_\star)$, $\boldsymbol{\theta}$ parametresine bağlı olmadığından anakütle düzeyinde maksimum olabilirlik yine bir KL ıraksamasını minimize eder. Birbirinden farklı $n$ gerçel sayının ampirik dağılımı bir yoğunluk olmadığından, ayrık durumdaki sonlu örneklem özdeşliğinin sürekli bir karşılığı yoktur.

<!--en:665fce96-->
### Gauss Gürültüsü ve Karesel Hata

<!--en:8e29cb4f-->
Hedeflerdeki gürültü için bir model belirttiğimiz anda standart regresyon kaybı da aynı ilkeden doğar. :numref:`subsec_normal_distribution_and_squared_loss` bu bağlantıyı doğrusal regresyon için türetmişti ve o türetimdeki hiçbir şey modelin doğrusal olmasına dayanmaz. Her hedefin modelin öngörüsü artı *sabit* varyanslı Gauss gürültüsüne eşit olduğunu, yani $\hat y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i)$ olmak üzere $y_i \sim \mathcal{N}(\hat y_i, \sigma^2)$ sağlandığını varsayalım. $(2\pi\sigma^2)^{-1/2}\exp\!\big(-(y-\hat y)^2/(2\sigma^2)\big)$ Gauss yoğunluğunun negatif logaritmasını $n$ bağımsız örnek üzerinden toplamak

<!--en:e23d34d0-->
sonucunu verir. $\sigma^2$ varyansı sabit olduğundan ikinci terim $\boldsymbol{\theta}$ bakımından sabittir ve baştaki $1/(2\sigma^2)$ çarpanı pozitif bir sabittir. Dolayısıyla bu NLL'yi minimize etmek $\sum_i (y_i-\hat y_i)^2$ toplamını minimize etmeye eşdeğerdir: karesel hatalı regresyon, Gauss artıkları varsayımı altında maksimum olabilirliktir. Aynı reçete, aşağıda listelenen dördü de dahil olmak üzere pek çok tanıdık kaybı bir koşullu $p(y\mid\mathbf x)$ dağılımının NLL fonksiyonuna bağlar. Her satır, dağılımın negatif logaritmasını alıp $\boldsymbol{\theta}$ parametresine bağlı olmayan sabitleri atarak elde edilir.

<!--en:6c9dfe37-->
| Gürültü modeli $p(y\mid\mathbf x)$ | Negatif log-olabilirlik $-\log p(y\mid\mathbf x)$ | Derin öğrenme kaybı |

<!--en:e8053d92-->
| Gauss, sabit varyans $\sigma^2$ | $\tfrac{1}{2\sigma^2}(y-\hat y)^2 + \textrm{const}$ | ortalama karesel hata (MSE) |

<!--en:7165db82-->
| Bernoulli | $-\,y\log\hat p - (1-y)\log(1-\hat p)$ | ikili çapraz entropi (BCE) |

<!--en:3b1b3acf-->
| Kategorik (one-hot $y$) | $-\sum_k y_k \log \hat p_k$ | softmax çapraz entropi |

<!--en:a5eb476b-->
| Laplace, sabit ölçek $s$ | $\tfrac{1}{s}\lvert y-\hat y\rvert + \textrm{const}$ | ortalama mutlak hata (MAE) |

<!--en:1f419ee2-->
Bu kayıpların tümü için bir kayıp fonksiyonu seçmek bir gürültü modeli seçmektir. Ancak her yararlı kayıp bu yolla ortaya çıkmaz: destek vektör makinelerinin menteşe kaybı, modelin çıktısından bağımsız bir normalleştirme sabitine sahip değildir; bu nedenle toplamsal bir sabite kadar bile herhangi bir koşullu dağılımın NLL fonksiyonu değildir (Alıştırma :exref:`ex_mdl-maximum-likelihood-losses-not-likelihoods`).

<!--en:94c9ee22-->
Gürültü modeli seçimi, veriye bir aykırı değer girdiği anda önem kazanır. Son okumanın arızalı bir sensörden geldiği beş sensör okuması $\{1,2,3,4,100\}$ üzerine tek bir $c$ sabiti uydurduğumuzu varsayalım. Gauss gürültüsü altında türevi $-\sum_i(y_i-c)$ olan ve örneklem ortalaması $c=22$ noktasında sıfırlanan $\tfrac12\sum_i(y_i-c)^2$ ifadesini minimize ederiz. Laplace gürültüsü altında ise $c$ noktasındaki eğimi $c$'nin altındaki okuma sayısından üstündeki okuma sayısının çıkarılmasına eşit olan V biçimli eğrilerin toplamını, yani $\sum_i\lvert y_i-c\rvert$ ifadesini minimize ederiz. Bu eğim medyanın solunda negatif, sağında pozitiftir; dolayısıyla minimum medyan olan $c=3$ noktasında oturur. Beşinci okuma $5$ olsaydı her iki gürültü modeli de $3$ döndürürdü. :numref:`fig_mdl-mle-gauss-laplace` ile gösterildiği üzere arızalı okuma Gauss uyumunu $22$'ye kadar sürüklerken Laplace uyumuna hiç dokunmaz.

<!--en:e811a738-->
![$1, 2, 3, 4, 100$ okumalarına tek bir $c$ sabiti uydurma. (a) Artığın bir fonksiyonu olarak örnek başına negatif log-olabilirlik: Gauss gürültüsü için ikinci dereceden, Laplace gürültüsü için V biçimli. (b) Toplanmış karesel kayıp, minimumu olan ortalama $22$'nin aykırı değere doğru uzağa çekildiği bir parabol oluşturur. (c) Toplanmış mutlak kayıp her okumada (siyah çizgiler) bir kırılma yapar ve minimumuna medyan olan $3$ noktasında ulaşır; ne kadar uzakta olursa olsun her nokta $c$'yi bir birim eğimle çeker.](../img/mdl-prob-mle-gauss-laplace.svg)

<!--en:1d135791-->
## Maksimum Olabilirlik Tahmininin Doğruluğu

<!--en:85d0ff97-->
Artık açılış sorumuza dönebiliriz: $9/13$ değerinden ne kadar emin olmalıyız? Bir örneklem oranı için :numref:`sec_mdl-statistics`, tekrarlanan örneklemler boyunca $\hat\theta$ tahmininin standart sapmasını tahmin eden $\sqrt{\hat\theta(1-\hat\theta)/n}$ standart hatasını vermişti. Ancak genel bir modelde MLE basit bir örneklem ortalaması değildir; bu yüzden hata çubuğunu doğrudan kayıptan okumanın genel bir yoluna ihtiyacımız vardır. İki bileşen bu işi görür: madeni para için karşılaştığımız örnek başına gradyan ve NLL'nin eğriliği.

<!--en:c3704833-->
### Skor ve Fisher Bilgisi

<!--en:17c5aa23-->
Tek bir gözlemin **skoru**, log-olasılığının parametrelere göre gradyanıdır:

<!--en:8a3dd1d6-->
Bu tanım madeni paranın atış başına gradyanını herhangi bir olasılıksal modele genelleştirir ve $\sum_i s(x_i;\hat{\boldsymbol{\theta}}) = \mathbf 0$ denklemi MLE'nin yerini belirleyen birinci mertebe en uygunluk koşuludur.

<!--en:007dc6c1-->
Skorun dikkat çekici bir özelliği, gerçek parametrede beklentisinin sıfır olmasıdır. Nedenini görmek için $\int p(x\mid\boldsymbol{\theta})\,dx = 1$ normalleştirme koşulunun integral işareti altında türevini alalım:

<!--en:2943a4e2-->
burada üçüncü eşitlik $\nabla_{\boldsymbol{\theta}}\, p = p\,\nabla_{\boldsymbol{\theta}} \log p = p\,s$ log-türev özdeşliğini kullanır. Sözlü olarak ifade edersek, modelden çekilen veri üzerinden ortalaması alındığında log-olabilirliğin gradyanı veriyi üreten parametrede sıfırlanır. Skorun ortalaması sıfır olduğundan kovaryans matrisi ikinci momentine eşittir. Bu kovaryans **Fisher bilgisidir** :cite:`Fisher.1925`:

<!--en:9e397d6f-->
Ortadaki eşitlik ortalamanın sıfır olması özelliğini yansıtır. Son eşitlik ise *bilgi özdeşliğidir*: skorun varyansı NLL'nin beklenen eğriliğine eşittir. Bu sonuç, türevi yine integralin içine taşıyarak $\mathbb{E}_{\boldsymbol{\theta}}[s]=\mathbf 0$ eşitliğinin bir kez daha türevini almakla elde edilir. Çarpım kuralı türevi iki terime ayırır:

<!--en:f4f453b5-->
İkinci integralde $\nabla_{\boldsymbol{\theta}}\, p = p\,s$ yerine konulduğunda integral $\mathbb{E}_{\boldsymbol{\theta}}[\,s\,s^\top]$ ifadesine dönüşür ve geriye

<!--en:fe6e04fd-->
kalır; bu da doğrudan :eqref:`eq_mdl-fisher` içindeki son eşitliğe düzenlenir. Sezgisel olarak, keskin biçimde bükülen bir NLL parametreyi sıkıca sabitlerken düz bir NLL onu gevşek bırakır. Fisher bilgisi, modelden çekilen veri üzerinden ortalaması alınmış olarak tek bir gözlemin NLL eğriliğini ölçer.

<!--en:f0f4b148-->
Her iki türetim de yorum yapmadan türevi integralin içine taşıdı. İzleyen sonuçlar, burada tek seferde topladığımız kısa bir *düzenlilik koşulları* listesine dayanır:

<!--en:8a183e75-->
- yoğunluk $\boldsymbol{\theta}$ cinsinden iki kez sürekli türevlenebilirdir;

<!--en:83e9392f-->
- desteği, yani $p(x\mid\boldsymbol{\theta})>0$ koşulunu sağlayan $x$ değerlerinin kümesi $\boldsymbol{\theta}$ parametresine bağlı değildir;

<!--en:969da502-->
- türev alma ile integral alma yer değiştirebilir (:numref:`sec_mdl-expectation-gradients` içindeki araç); bu koşul yukarıdaki her iki türetimde ikinci eşitliği gerekçelendirir ve hareketli bir desteğin bozacağı adım tam olarak budur;

<!--en:92987ba2-->
- gerçek parametre, parametre uzayının iç bölgesinde yer alır;

<!--en:2aede1c9-->
- Fisher bilgisi sonlu ve tekil olmayandır.

<!--en:a26379ff-->
Alıştırma :exref:`ex_mdl-maximum-likelihood-relu-symmetries` ve Alıştırma :exref:`ex_mdl-maximum-likelihood-moving-support`, Fisher bilgisi tekil olduğunda veya destek parametreyle birlikte hareket ettiğinde nelerin bozulduğunu somut olarak gösterir.

<!--en:c9a42c40-->
Giderek zenginleşen üç model üzerinde $I(\theta)$ değerini hesaplayalım. İlk olarak madeni para için tek bir $x\in\{0,1\}$ atışının log-olabilirliği $\log p(x\mid\theta) = x\log\theta + (1-x)\log(1-\theta)$ olduğundan skoru ve ikinci türevi şöyledir:

<!--en:f2ddbe7f-->
$\mathbb{E}[x]=\theta$ ile $-\mathbb{E}[\,\cdot\,]$ almak atış başına Fisher bilgisini ve tersinin $n$'ye bölümünü verir:

<!--en:09263b4b-->
Atış başına bilginin $\theta = 1/2$ noktasında en küçük olduğuna dikkat edin: sabitlemesi en zor para adil paradır, çünkü her atış yanlılık hakkında en az bilgiyi bu noktada taşır.

<!--en:672e7d8f-->
Ardından iki parametreli bir model matris biçimini örnekler. Ortalaması $\mu$ ve standart sapması $\sigma$ olan bir Gauss dağılımında tek bir gözlemin NLL değeri bir sabite kadar $\log\sigma + (x-\mu)^2/(2\sigma^2)$ olur. Bunun $\mu$ parametresine göre ikinci türevi $1/\sigma^2$, $\sigma$ parametresine göre ikinci türevi ise beklentisi $2/\sigma^2$ olan $-1/\sigma^2+3(x-\mu)^2/\sigma^4$ ifadesidir. Karışık türev $2(x-\mu)/\sigma^3$ sıfır beklentiye sahip olduğundan köşegen dışı elemanlar sıfırlanır ve $I(\mu,\sigma)=\operatorname{diag}(1/\sigma^2,\,2/\sigma^2)$ bulunur. NLL, $\sigma$ doğrultusunda $\mu$ doğrultusuna göre iki kat daha keskin bükülür; yani veri ölçeği ortalamadan daha sıkı sabitler. :numref:`fig_mdl-prob-mle-fisher` bu çanağı $30$ çekiliş için gösterir.

<!--en:e968da41-->
![$\mathcal{N}(1, 1.5^2)$ dağılımından yapılan $n=30$ çekiliş için bir Gauss dağılımının $(\mu,\sigma)$ parametrelerinin negatif log-olabilirliği; MLE noktayla işaretlenmiştir. Kesikli elips $I(\hat\mu,\hat\sigma)^{-1}/n$ matrisini gösterir: NLL'nin minimumunun yarım birim üzerinde durduğu en içteki eşyükselti eğrisini yakından izler ve $\mu$ boyunca $\sigma$ boyunca olduğundan daha geniştir.](../img/mdl-prob-mle-fisher.svg)

<!--en:0d3907fc-->
Hem madeni para hem de Gauss dağılımı için MLE bir örneklem ortalamasıdır; dolayısıyla yayılımını Fisher bilgisi olmadan da bulabilirdik. MLE değeri bir ortalama olmayan bir model kuramın ne kattığını gösterir. *Cauchy konum modeli* şu yoğunluğa sahiptir:

<!--en:941293b1-->
bu yoğunluk $\theta$ merkezli simetrik bir çandır ve kuyrukları o kadar ağırdır ki :numref:`sec_mdl-random_variables` içinde gösterildiği gibi ortalaması mevcut değildir. $u = x-\theta$ yazarsak skor $s = 2u/(1+u^2)$ ve türevi $\partial_\theta s = -2(1-u^2)/(1+u^2)^2$ olur. Trigonometrik bir dönüşümle Fisher bilgisini bir bakışta bulabiliriz: $u=\tan\varphi$ diyelim. $d\varphi = du/(1+u^2)$ olduğundan standart bir Cauchy değişkeninin $\varphi$ açısı $(-\pi/2,\pi/2)$ üzerinde tekdüzedir ve

<!--en:740bd074-->
elde edilir. Dolayısıyla her Cauchy gözlemi merkezi hakkında yarım birim bilgi taşır; bu da $\sigma^2=2$ varyanslı bir Gauss gözlemiyle aynıdır. Ayrıca skorun büyüklükçe hiçbir zaman $1$'i aşmadığına ve uzaktaki noktalar için sıfıra sönümlendiğine dikkat edin; aşırı aykırı değerlerin MLE'yi neredeyse hiç yerinden oynatamamasının nedeni budur.

<!--en:a4df8732-->
Kapalı biçimli hiçbir hile bulunmadığında bile otomatik türev alma $I$'nın her iki biçimini doğrudan hesaplar. Aşağıdaki hücre $\theta^\star=0$ noktasında $10{,}000$ Cauchy gözlemi çeker ve ortalama skoru, skorun varyansını ve eksi ortalama eğriliği yazdırır. Tekdüze açı gösterimi kullanıldığında bu üç tahminin Monte Carlo standart hataları yaklaşık $0.007$, $0.004$ ve $0.008$ düzeyindedir.

<!--en:7aad83b8-->
MXNet'in otomatik türev mekanizması bu skorun ikinci kez türevini alamaz; bu nedenle hücre eğriliği $\theta\pm10^{-3}$ noktalarında otomatik türevi alınmış iki skorun merkezi farkı olarak hesaplar.

<!--en:e8ddb529-->
`torch.func.grad` tek bir gözlemin log-yoğunluğunun türevini alır ve `vmap` bunu tüm $10{,}000$ gözleme uygular; `grad` fonksiyonunu iki kez uygulamak eğriliği verir.

<!--en:da2443cf-->
Her gözlem kendi $\theta$ kopyasını alır; böylece toplanmış log-yoğunluğun bu vektöre göre gradyanı örnek başına skorların vektörü olur; ikinci bir kayıt şeridi skorların bir kez daha türevini alır.

<!--en:732cb94b-->
`jax.grad` tek bir gözlemin log-yoğunluğunun türevini alır ve `vmap` bunu tüm $10{,}000$ gözleme uygular; `grad` fonksiyonunu iki kez uygulamak eğriliği verir.

<!--en:c431135e-->
Üç örneklem tahmini, kuramsal değerleri olan $0$, $0.5$ ve $0.5$ sayılarının iki veya üç standart hata yakınına düşer.

<!--en:e527287c-->
### Madeni Paranın Hata Çubuğu

<!--en:05279c70-->
Fisher bilgisi bize bölümün başında sorduğumuz $9/13$ için hata çubuğunu verir. Bir sonraki alt bölümde büyük $n$ için MLE'nin yaklaşık $1/\big(nI(\theta)\big)$ varyansına sahip olduğunu göstereceğiz. Bu sonucu şimdilik doğru kabul edersek hemen uygulayabiliriz. Madeni para için :eqref:`eq_mdl-coin-fisher` uyarınca $1/(nI)=\theta(1-\theta)/n$ olur ve bilinmeyen $\theta$ yerine $\hat\theta$ koymak tahmin edilen standart hatayı verir:

<!--en:549ebac3-->
Böylece $\hat\theta = 0.69 \pm 0.13$ bulunur. Yaklaşık $95\%$ güven aralığı $\hat\theta\pm1.96\,\widehat{\textrm{se}}=[0.44,\,0.94]$ olup $1/2$ değerini rahatça içerir; dolayısıyla on üç atış bu parayı adil bir paradan ayırt edemez. $\theta$ değerini $95\%$ güven düzeyinde $\pm0.05$ aralığına sabitlemek yaklaşık $1.96^2\,\hat\theta(1-\hat\theta)/0.05^2 = 1.96^2\cdot 0.213/0.05^2\approx 330$ atış gerektirir.

<!--en:d1204c35-->
Kritik olan nokta, bire bir aynı sayının doğrudan kaybın kendisinden çıkmasıdır. Madeni paranın NLL fonksiyonunun $\hat\theta$ noktasında hesaplanan ikinci türevi şöyledir:

<!--en:b1166d15-->
ve $1/\sqrt{61.0} = 0.128$ olur. Madeni para için bu uyum tamdır: $n_H=n\hat\theta$ ve $n_T=n(1-\hat\theta)$ olduğundan gözlemlenen eğrilik $n/\big(\hat\theta(1-\hat\theta)\big) = nI(\hat\theta)$ değerine eşittir. Düzenlilik koşullarımızı sağlayan herhangi bir modelde büyük $n$ için aynı ilişki yaklaşık olarak geçerlidir. Bir modeli uydurduktan sonra NLL'nin minimumundaki eğriliğini (Hesse matrisini) hesaplayabilir ve karekökünün tersini hata çubuğu olarak alabiliriz. Bir parametre vektörü için tekil hata çubukları, ters Hesse matrisinin köşegen elemanlarının karekökleridir. Derin bir sinir ağı bu düzenlilik koşullarını ihlal eder ve :numref:`subsec_mdl-mle-limits` bu reçeteden orada geriye neyin kaldığını açıklar. Eğrilik, bölümün başındaki olabilirlik grafiğini de açıklar: on kat fazla veri eğriliği onla çarpar ve tepeyi $\sqrt{10}\approx 3.2$ oranında daraltır.

<!--en:2e0c278a-->
### Tutarlılık ve Asimptotik Normallik

<!--en:4c58fd2b-->
MLE'nin varyansı neden yaklaşık $1/(nI)$ değerindedir? Bunu yanıtlamak için önce MLE'nin doğru değere yöneldiğine dair bir güvenceye, ardından da bu hedef etrafında nasıl dalgalandığının bir betimlemesine ihtiyacımız vardır. Önceki bölümlerden üç araç bu işi görür. :numref:`sec_mdl-statistics` içinden tutarlılığı ($\hat{\boldsymbol{\theta}}\xrightarrow{P}\boldsymbol{\theta}^\star$) ve zayıf büyük sayılar yasasını kullanırız. :numref:`sec_mdl-distributions` içinden ise ortalaması sıfır ve varyansı $v$ olan bağımsız ve özdeş dağılımlı $n$ terimin toplamının $\sqrt n$ değerine bölümünün dağılımda ($\xrightarrow{d}$) $\mathcal N(0,v)$ dağılımına yakınsadığını söyleyen merkezi limit teoremini kullanırız.

<!--en:98d30528-->
:numref:`subsec_mdl-nll-crossentropy` içindeki çapraz entropi özdeşliği MLE'nin neden gerçek parametreye yaklaştığını açıklar. Verinin gerçek parametresi $\boldsymbol{\theta}^\star$ olan modelden çekildiğini varsayalım. Ortalama NLL bağımsız ve özdeş dağılımlı terimlerin bir ortalaması olduğundan, büyük sayılar yasası onun anakütle NLL fonksiyonuna yakınsamasını gerektirir:

<!--en:cdb956b6-->
sürekli yoğunluklarda $H$'nin yerini diferansiyel entropi $h$ alır (:numref:`subsec_mdl-mle-densities`). Gibbs eşitsizliği uyarınca (:numref:`subsec_mdl-max-entropy-derivation`), bu amaç fonksiyonu minimumuna KL ıraksamasının sıfırlandığı yerde, yani $\boldsymbol{\theta}=\boldsymbol{\theta}^\star$ noktasında ulaşır. Model **tanımlanabilir** (identifiable) ise, yani farklı parametre vektörleri her zaman farklı dağılımlar tanımlıyorsa bu minimize edici tektir. Sinir ağları tanımlanabilir değildir: bir katmanın gizli birimlerinin yerini gelen ve giden ağırlıklarıyla birlikte değiştirmek hesaplanan fonksiyonu değiştirmeden parametre vektörünü değiştirir. Bu tür modellerde tutarlılık, tek bir parametre vektörü hakkında değil, uydurulan dağılım veya onu üreten parametrelerin denklik sınıfı hakkında bir ifadedir.

<!--en:e038f6fc-->
Tutarlılık güvencesini ispatsız ifade ediyoruz :cite:`Wasserman.2013`. Dört koşul sağlandığında MLE tutarlıdır: veri $p_{\boldsymbol{\theta}^\star}$ dağılımından bağımsız ve özdeş dağılımlı çekilmiştir; model tanımlanabilirdir; anakütle optimumu iyi ayrılmıştır, yani $\boldsymbol{\theta}^\star$ noktasından uzak hiçbir $\boldsymbol{\theta}$ en uygun değere keyfi ölçüde yaklaşamaz (sürekli amaç fonksiyonlu tıkız bir parametre kümesinde teklik yeterlidir); ortalama NLL, $\boldsymbol{\theta}$ bakımından düzgün biçimde anakütle NLL değerine yakınsar. Düzgünlük gözden kaçması kolay ince bir koşuldur: büyük sayılar yasası her sabit $\boldsymbol{\theta}$ noktasında yakınsamayı garanti eder, ancak noktasal yakınsama tek başına minimize edicilerin yakınsamasını zorunlu kılmaz. Madeni para için elbette hiçbir teoreme gerek yoktur: büyük sayılar yasasıyla doğrudan $\hat\theta = n_H/n\to\theta^\star$ sağlanır.

<!--en:1c4a0656-->
Tutarlılık bize $\hat{\boldsymbol{\theta}}$ tahmininin nereye vardığını söyler. Hata çubuğu elde etmek içinse $\boldsymbol{\theta}^\star$ etrafındaki dalgalanmalarının büyüklüğüne ve şekline ihtiyacımız vardır. Skaler bir $\theta$ parametresi için türetim üç kısa adım sürer ve tek zekice fikri NLL'nin kendisi yerine birinci mertebe en uygunluk koşulunu Taylor serisine açmaktır. Toplam skoru $S_n(\theta)=\sum_i s(x_i;\theta)$ ile gösterelim.

<!--en:e173c53d-->
**I.** Tanım gereği MLE, $S_n(\hat\theta)=0$ denklemini çözer. $S_n(\hat\theta)$ fonksiyonunu $\theta^\star$ etrafında birinci mertebeye açmak

<!--en:02743cae-->
verir. **II.** Tahmin hatasını çekip $\sqrt n$ ile çarpmak onu iki ortalamanın oranı olarak yazar:

<!--en:74f6a75c-->
**III.** Pay, her birinin ortalaması sıfır ve varyansı $I(\theta^\star)$ olan bağımsız ve özdeş dağılımlı $n$ skorun toplamının $\sqrt n$ değerine bölümüdür; merkezi limit teoremiyle dağılımda $\mathcal N\big(0, I(\theta^\star)\big)$ dağılımına yakınsar. Payda ise bilgi özdeşliği uyarınca beklentisi $I(\theta^\star)$ olan bağımsız ve özdeş dağılımlı $n$ adet $-\partial_\theta s(x_i;\theta^\star)$ teriminin ortalamasıdır; büyük sayılar yasasıyla $I(\theta^\star)$ değerine yakınsar. Varyansı $I$ olan bir Gauss değişkenini sabit $I$ sayısına bölmek, varyansı $I/I^2=1/I$ olan bir Gauss değişkeni üretir.

<!--en:194d1a4d-->
Fisher bilgisinin iki biçiminin burada ne kadar temiz buluştuğuna dikkat edin: pay skorun varyansını kullanırken payda beklenen eğriliği kullanır. Bilgi özdeşliği her ikisini de aynı $I$ sayısına eşitler; nihai formülün bu kadar yalın olmasının nedeni budur. Vektör durumu matrislerle bire bir aynı cebiri izleyerek $I^{-1}II^{-1}=I^{-1}$ kovaryansını verir. Titiz bir ispat Taylor kalan terimini de sınırlar; aşağıdaki önermede yer alan integre edilebilir eğrilik sınırının rolü budur.

<!--en:89a847ed-->
**Önerme (asimptotik normallik).** *Düzenlilik koşulları, yukarıdaki tutarlılık koşulları ve $\boldsymbol{\theta}^\star$ yakınındaki tüm $\boldsymbol{\theta}$ değerleri için $\mathbb{E}_{\boldsymbol{\theta}^\star}[M(x)]<\infty$ olmak üzere $\lVert\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta})\rVert\le M(x)$ sınırı altında,*

<!--en:29e86e25-->
:cite:`Wasserman.2013`. Bunu yukarıdaki üç adımın ötesinde ispatlamayacağız, ancak bölümün merkezi sonucu budur: hata çubuğu, MLE'nin etkinliği ve kuramın sınırlarının tümü bu sonuca dayanır. Yalın bir ifadeyle, MLE'nin tahmin hatası yaklaşık olarak Gauss dağılımlıdır, $1/\sqrt n$ hızında küçülür ve kovaryansı ters Fisher bilgisiyle verilir. Sonlu $n$'de madeni paraya uyguladığımız hata çubuğu olan $\textrm{Cov}(\hat{\boldsymbol{\theta}})\approx I(\boldsymbol{\theta}^\star)^{-1}/n$ yaklaşıklığını kullanırız. Özellikle hata çubuğunu yarıya indirmek dört kat fazla veri gerektirir. Model yanlış belirlendiğinde $I$'nın varyans ve eğrilik biçimleri artık çakışmaz ve kovaryans :numref:`subsec_mdl-mle-limits` içindeki "sandviç" formülüne dönüşür.

<!--en:dea29a37-->
Asimptotik normalliği sıradan olmayan bir ortamda sınamak için MLE'si örneklem ortalaması olmayan bir modele ihtiyacımız vardır ve Cauchy konum modeli buna tam uyar. $\sum_i 2u_i/(1+u_i^2)=0$ olabilirlik denkleminin kapalı biçimli çözümü yoktur; bu yüzden onu gözlemlenen eğrilik yerine beklenen $nI=n/2$ eğriliğinin konulduğu Newton yöntemi olan **Fisher skorlaması** ile sayısal olarak çözeriz:

<!--en:114265e4-->
Gözlemlenen eğriliği $nI$ ile değiştirmek bir kolaylıktan fazlasıdır: beklenen eğrilik her zaman pozitiftir, oysa bir Cauchy NLL fonksiyonunun gözlemlenen eğriliği minimumdan uzakta negatife dönebilir ve yalın bir Newton adımının yokuş yukarı gitmesine yol açabilir. Her çalıştırmayı çözüme zaten yakın olan örneklem medyanından ilkliyor ve $\theta^\star=0$ noktasında her biri $n=100$ gözlemli $4{,}000$ veri kümesini onar skorlama adımıyla uyduruyoruz. Asimptotik yaklaşıklık $n=100$ düzeyinde bile doğruysa, $\sqrt n\,\hat\theta$ histogramının $\mathcal N(0, 1/I)=\mathcal N(0,2)$ eğrisiyle eşleşmesi gerekir.

<!--en:d9e232f8-->
Histogram merkez, genişlik ve yükseklik bakımından öngörülen eğriyi izler. Çalıştırmalar boyunca $\sqrt n\,\hat\theta$ standart sapması yaklaşık $1.40$ ile $1.47$ arasına, $\sqrt2\approx 1.41$ asimptotik limitinin yakınına düşer; $n=100$ değerinde varyans hâlâ limit değerinin birkaç yüzde puanı üzerinde durur.

<!--en:b312e6ed-->
### Cramér-Rao Sınırı

<!--en:97cd0695-->
$1/(nI)$ varyansı iyi midir, yoksa daha akıllıca bir tahmin edici onu geçebilir mi? Görünüşe göre Fisher bilgisi, ortalamada doğru olan hiçbir tahmin edicinin delip geçemeyeceği kesin bir taban da koyar. :numref:`sec_mdl-statistics` içinden hatırlayacağımız üzere bir $\tilde\theta$ tahmin edicisi, her $\theta$ için $\mathbb{E}_\theta[\tilde\theta]=\theta$ sağlıyorsa *yansızdır*.

<!--en:c89ef2c6-->
**Önerme (Cramér-Rao sınırı).** *Düzenlilik koşulları altında, bağımsız ve özdeş dağılımlı $n$ gözlemden skaler bir parametreyi tahmin eden herhangi bir yansız $\tilde\theta$ tahmin edicisi*

<!--en:ba5ad86f-->
*eşitsizliğini sağlar* :cite:`Cramer.1946,Radhakrishna-Rao.1945`. Başka bir deyişle, hiçbir yansız tahmin edici olabilirliğin eğriliğinin izin verdiğinden daha hassas olamaz. İspat yalnızca üç satır sürer ve tek fikri tahmin ediciyi skorla ilişkilendirmektir.

<!--en:80c84bc8-->
**İspat.** Tüm veri kümesinin skorunu, yani bağımsız $n$ adet örnek başına skorun toplamını $S_n=\partial_\theta\log P(X\mid\theta)$ ile gösterelim; ortalaması sıfır ve varyansı $nI(\theta)$ değerindedir. Yansızlık $\int\tilde\theta(X)\,P(X\mid\theta)\,dX=\theta$ demektir. Her iki tarafın integral işareti altında türevini alıp $\partial_\theta P = P\,S_n$ yerine koymak

<!--en:ae413624-->
sonucunu verir; burada son eşitlik $\mathbb{E}[S_n]=0$ özdeşliğini kullanır. Kovaryanslar için Cauchy-Schwarz eşitsizliğini uygulamak $1\le\textrm{Var}(\tilde\theta)\textrm{Var}(S_n)=\textrm{Var}(\tilde\theta)\,nI(\theta)$ eşitsizliğini verir. $\blacksquare$

<!--en:ea09bd10-->
Yansızlık sol taraftaki "$1$" üzerinden, sabit destek ise integral işareti altında türev aldığımız adımda devreye girer; Alıştırma :exref:`ex_mdl-maximum-likelihood-moving-support`, destek $\theta$ ile hareket ettiğinde bu sınırı aşan yansız bir tahmin edici sergiler. Vektör değerli bir parametre için sınır, pozitif yarı tanımlı sıralamada $\textrm{Cov}(\tilde{\boldsymbol{\theta}}) \succeq I(\boldsymbol{\theta})^{-1}/n$ biçimine genelleşir.

<!--en:f529d604-->
MLE'nin :eqref:`eq_mdl-asymptotic-normality` ile verilen limit varyansı bu tabanla bire bir eşleşir ve MLE'yi *asimptotik olarak etkin* kılar: büyük örneklem limitinde hiçbir yansız tahmin edici daha küçük varyansa ulaşamaz. Madeni para için $n_H/n$ varyansı $\theta(1-\theta)/n = 1/(nI)$ olan yansız bir örneklem ortalaması olduğundan, bu tabana yalnızca limitte değil her sonlu $n$'de ulaşılır. Ancak genel durumda MLE tabana yalnızca $n\to\infty$ iken ulaşır. Sonlu $n$'de yanlı olabilir; birazdan Gauss varyansı için göreceğimiz üzere bu durumda sınır ona uygulanmaz.

<!--en:aaf76e30-->
Asimptotik etkinlik uygulamada ne kadar fark yaratır? Cauchy konum modelinde örneklem medyanı doğal bir rakip, örneklem ortalaması ise naif rakiptir; simetri gereği hem MLE hem de medyan yansızdır. Varyansın $n$ katı için Cramér-Rao tabanı $1/I=2$ iken, medyanın asimptotik kuramı $\pi^2/4\approx 2.47$ öngörür. Aşağıdaki çıktıyı okumadan önce örneklem ortalamasının ne yapacağını tahmin etmek için bir an durun. Hücre $4{,}000$ veri kümemizi yeniden kullanır.

<!--en:ae7d8aa4-->
MLE kabaca $1.9$ ile $2.2$ arasına, $2$ tabanının hemen yakınına düşerken medyan $2.5$ civarında durur; MLE aynı hata çubuğuna yaklaşık $20\%$ daha az gözlemle ulaşır. Örneklem ortalaması ise çalıştırmadan çalıştırmaya çılgınca dalgalanan devasa bir varyans sergiler: $n$ bağımsız Cauchy değişkeninin ortalaması yine Cauchy dağılımlıdır, dolayısıyla ortalama almak hiçbir işe yaramaz.

<!--en:865e4dff-->
### Kuramın Sınırları

<!--en:5fa48a4b-->
Yukarıdaki güvenceler belirtilen düzenlilik koşulları altında ve $n\to\infty$ limitinde geçerlidir. Aşağıdaki ilk dört durumun her biri bu koşullardan birini bozar ve alıştırmalarda ayrıntılı olarak incelenir. Beşinci durum olan yanlış belirlenmiş model ise her derin öğrenme uygulayıcısının içinde yaşadığı rejimdir; bu yüzden onu burada inceliyoruz.

<!--en:bf3ab6c1-->
- *Sonlu örneklem yanlılığı.* Bir Gauss dağılımının varyansının MLE değeri artıkların kareleri toplamını $n$'ye böler ve $\sigma^2$ değerini ortalamada $(n-1)/n$ çarpanıyla olduğundan küçük tahmin eder (:numref:`sec_mdl-statistics`). MLE her $n$'de yansız değil, limitte en uygundur.

<!--en:484090d7-->
- *Sınır.* Gerçek parametre aralığının kenarına yakın oturduğunda, örneğin yanlılığı $0.95$ olan bir madeni parada, Gauss yaklaşıklığının doğru hale gelmesi için çok daha fazla veri gerekir: bunu belirleyen şey tek başına $n$ değil, nadir sonucun beklenen sayısıdır. Tam sınırın üzerinde ise MLE hiç var olmayabilir (Alıştırma :exref:`ex_mdl-maximum-likelihood-small-samples-boundary`).

<!--en:5f8cb019-->
- *Parametreyle birlikte hareket eden destek.* $[0,\theta]$ üzerindeki tekdüze dağılım için MLE $\max_i x_i$ değeridir. Hatası $1/\sqrt n$ yerine $1/n$ hızında küçülür ve yansız bir yeniden ölçekleme Cramér-Rao tabanını geçer (Alıştırma :exref:`ex_mdl-maximum-likelihood-moving-support`).

<!--en:40f2c419-->
- *Tekil bilgi.* Bir ReLU ağının yeniden ölçekleme simetrisi $I$ Fisher matrisine bir sıfır uzayı vektörü kazandırır; dolayısıyla $I^{-1}$ mevcut değildir (Alıştırma :exref:`ex_mdl-maximum-likelihood-relu-symmetries`).

<!--en:f8a74e93-->
*Yanlış belirleme.* Model ailesinin hiçbir $p_{\boldsymbol{\theta}}$ üyesi gerçek veri üretici dağılımla eşleşmediğinde, MLE gerçeğe olan KL ıraksamasını minimize eden parametreye yakınsar :cite:`White.1982`. Beklenen skor bu limitte yine sıfırlanır, ancak skorun varyansı $B$ ile NLL'nin beklenen eğriliği $A$ artık birbirine eşit değildir. Türetimimizin III. adımı bu durumda $1/I$ yerine $B/A^2$ varyansını, matris biçiminde ise $\mathbf A^{-1}\mathbf B\mathbf A^{-1}$ *sandviç* kovaryansını verir (Alıştırma :exref:`ex_mdl-maximum-likelihood-sandwich`). Örneğin ortalaması $m$ ve varyansı $m+m^2/\alpha$ olan aşırı yayılımlı sayımlara $\lambda$ hızlı bir Poisson modeli uydurduğumuzu düşünün. Poisson MLE değeri örneklem ortalaması olduğundan, $(m+m^2/\alpha)/n$ gerçek varyansıyla $m$'yi yine geri kazanır. Ne var ki Poisson modelinin $I=1/\lambda$ Fisher bilgisi $m/n$ varyansını öngörür; bu değer $1+m/\alpha$ çarpanı kadar (örneğin $m=4$ ve $\alpha=2$ iken $3$ kat) fazla küçüktür.

<!--en:c9fa697c-->
Derin bir sinir ağı hem yanlış belirlenmiş hem de tanımlanamazdır; bu nedenle tekil ağırlıklara klasik hata çubukları iliştiremeyiz. Kuramın hâlâ desteklediği şey, parametre simetrilerinin değiştirmediği uydurulmuş öngörü dağılımı hakkındaki ifadelerdir. Fisher matrisinin kendisi bu kitabın ilerleyen bölümlerinde iki kez daha karşımıza çıkacaktır: parametrik bir ailedeki komşu dağılımlar arasındaki KL ıraksamasının yerel eğriliği (Hesse matrisi) olarak (:numref:`sec_mdl-divergences-distances`) ve doğal gradyan optimizasyonunun kullandığı önkoşullandırıcı olarak (:numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:faa31af0-->
## MAP Tahmini ve Düzenlileştirme

<!--en:5097e874-->
On üç atış bize makul bir tahmin verdi; üç atış ise maksimum olabilirliği tamamen bozabilir. Üç atışın HHH geldiğini varsayalım. MLE değeri $\hat\theta=3/3=1$ olur ve yazıya sıfır olasılık atar; böylece daha sonra gözlemleyeceğimiz ilk yazı sonsuz bir NLL'ye yol açar. Eğitim sırasında hiç görmediği bir öznitelik-sınıf bileşimiyle karşılaşan sayım tabanlı her sınıflandırıcı bire bir aynı patolojiyle yüzleşir. Eline madeni para almış hiç kimse üç turanın yazıyı imkânsız kıldığına inanmaz. Henüz hiçbir veri görmeden önce madeni paraların nadiren tamamen tek yüzlü olduğunu ifade etmenin ilkeli bir yoluna ihtiyacımız vardır.

<!--en:6115d930-->
Parametreler üzerindeki bir olasılık dağılımı bu tür önsel bilgiyi yakalar. Maksimum olabilirlik olasılıkları yalnızca veri kümelerine koyduğu için buna yer bırakmamıştı. Bir $p(\boldsymbol{\theta})$ **önseli** (prior) tanımladığımızda Bayes kuralı, gözlemlenen veri verildiğinde parametreler üzerinde bir dağılım üretmek üzere önseli olabilirlikle birleştirir:

<!--en:3699ef1e-->
Sol taraf, veriyi gördükten sonraki güncellenmiş inancımızı temsil eden **sonsal dağılımdır** (posterior). Payda ise tüm parametre değerleri üzerinden ortalaması alınmış verinin marjinal olasılığı olan **kanıttır** (evidence); kritik olarak $\boldsymbol{\theta}$ parametresine bağlı değildir. **Maksimum sonsal** (MAP) tahmin, sonsal dağılımın modudur (tepe noktasıdır). Kanıt $\boldsymbol{\theta}$ bakımından sabit olduğundan sonsal dağılımı maksimize edip negatif logaritma almak

<!--en:9ad20b90-->
sonucunu verir. Dolayısıyla MAP tahmini, tanıdık NLL artı toplamsal bir ceza olan negatif log-önseli minimize eder. Aşırı parametre değerlerine düşük olasılık atayan bir önsel onları cezalandırarak bir düzenlileştiricinin rolünü bire bir üstlenir. HHH dizisi için bir sanal tura ve bir sanal yazı eklemeye eşdeğer bir önsel (aşağıdaki $\mathrm{Beta}(2,2)$ önseli) $\hat\theta_{\textrm{MAP}}=(3+1)/(3+2)=4/5$ sonucunu verir. Ardından gelecek bir yazı sonsuz değil, $-\log(1/5)=1.6$ nat tutarında sonlu bir şaşkınlığa mal olur.

<!--en:2f0247a8-->
### Gauss Önseli ve Ağırlık Sönümü

<!--en:6cc7c691-->
Derin öğrenmedeki standart düzenlileştirici olan ağırlık sönümü, bir Gauss önselinin MAP cezasıdır. Bu durum $L_2$-cezası biçimindeki ağırlık sönümü için geçerlidir; Adam ile kullanılan ayrıştırılmış türev (:numref:`sec_adamw`) artık tam bir MAP cezası değildir. :numref:`sec_weight_decay` bu karşılığı doğrusal regresyon için türetmişti; burada onu Gauss hedef gürültülü herhangi bir model için bu bölümün gösterimiyle ifade ediyoruz. Her parametrenin önsel olarak küçük ve bağımsız olduğunu, beklediğimiz tipik büyüklüğü $\tau$ yansıtmak üzere $\theta_j \sim \mathcal{N}(0,\tau^2)$ dağıldığını varsayalım. Önsel yoğunluk $\exp\!\big(-\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)\big)$ ile orantılıdır; dolayısıyla negatif logaritması bir sabite kadar $\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)$ olur. Bunu :eqref:`eq_mdl-gaussian-nll` ile verilen Gauss NLL fonksiyonuyla birleştirdiğimizde :eqref:`eq_mdl-map` ile verilen MAP amacı şu biçimi alır:

<!--en:b9013ff1-->
Pozitif $\sigma^2/n$ sabitiyle çarpmak minimize ediciyi değiştirmez ve :numref:`sec_weight_decay` içindeki ağırlık sönümü amacını geri kazandırır:

<!--en:7828932e-->
Bu kitabın genellikle yaptığı gibi $b$ ek girdisini cezasız bırakmak, $b$ üzerinde düz bir önsele karşılık gelir. Ortalaması alınmış kayıptaki $\lambda$ ceza ağırlığının $1/n$ hızında küçüldüğüne dikkat edin: önsel en çok veri kıt olduğunda önem taşır ve örneklem büyüdükçe silinip gider. :numref:`subsec_mdl-weight-decay-duality` aynı cezayı ağırlıkların normu üzerinde eşdeğer bir kısıt olarak yorumlar.

<!--en:08ed1622-->
Gauss önselini $s$ ölçekli bir *Laplace* önseli $p(\boldsymbol{\theta})\propto e^{-\lVert\boldsymbol{\theta}\rVert_1/s}$ ile değiştirmek $\lVert\boldsymbol{\theta}\rVert_1/s$ biçimindeki $L_1$ cezasını üretir; bu cezanın sıfırdaki keskin kırılması tam sıfır değerlerini ve böylece seyrek parametre vektörlerini teşvik eder. :numref:`fig_mdl-prob-map-prior` bu halat çekme yarışını tek boyutta gösterir: NLL tahmini MLE'ye doğru çeker, negatif log-önsel önsel ortalamasına doğru çeker ve MAP tahmini ikisinin arasına yerleşir.

<!--en:0a294a35-->
![Maksimum sonsal tahmin veriyi önsele karşı dengeler. Negatif log-olabilirlik (mavi eğri) minimumuna MLE noktasında ulaşır; önsel ortalaması merkezli bir Gauss önselinin negatif logaritmasını (turuncu, kesikli çizgi) eklemek MAP amacını (yeşil eğri) üreterek minimumu MLE'den önsel ortalamasına doğru çeker. Daha sıkı bir önsel (daha küçük $\tau$) daha güçlü çekerken, $\tau\to\infty$ iken önsel düzleşir ve MAP yeniden MLE'ye indirgenir.](../img/mdl-prob-map-prior.svg)

<!--en:11276f71-->
Aynı diyagram her iki limit durumunu da hemen görünür kılar. Önsel düzleştikçe ($\tau\to\infty$ veya $s\to\infty$) ceza ortadan kalkar; $n$ örneklem büyüklüğü arttıkça da önsel sabit kalırken NLL $n$ ile orantılı olarak derinleşir. Her iki limitte de MAP yeniden MLE'ye yakınsar.

<!--en:4deca5c6-->
### Beta Önseli ve Sözde Sayımlar

<!--en:9dfaa1a8-->
Madeni para için $\theta$ parametresi $[0,1]$ aralığında yaşar; bu da Beta ailesini doğal önsel yapar. $a,b>0$ parametreli bir $\mathrm{Beta}(a,b)$ önseli $\theta^{a-1}(1-\theta)^{b-1}$ ile orantılı bir yoğunluğa sahiptir. :eqref:`eq_mdl-coin-like` ile verilen madeni para olabilirliğiyle çarpmak yalnızca gözlemlenen sayımları üslere ekler; böylece sonsal dağılım :numref:`sec_mdl-exponential-family` içindeki eşlenik güncellemeyle Beta ailesinde kalır:

<!--en:c4ec064a-->
Bu sonsal dağılım, $n_H+a-1$ tura ve $n_T+b-1$ yazı içeren bir madeni para olabilirliğiyle bire bir aynı fonksiyonel biçime sahiptir. Her iki üs de pozitif olduğu sürece onu maksimize etmek madeni paranın MLE değerini bulmakla aynıdır, yani "tura üssü bölü toplam üs" oranını verir:

<!--en:652cccfe-->
Öyleyse sonsal mod açısından önsel, ampirik frekansı almadan önce örnekleme eklenmiş $a-1$ sanal tura ve $b-1$ sanal yazı gibi davranır. Bu durum :numref:`sec_mdl-exponential-family` içindeki uzlaşımla uyumludur: $a$ ve $b$ sonsal ortalamanın *sözde sayımları* (pseudo-counts) iken $a-1$ ve $b-1$ sonsal modun sözde sayımlarıdır. Bir $\mathrm{Beta}(2,2)$ önseli moda her sonuçtan birer sanal atış ekleyerek $9/13\approx 0.692$ değerimizi $(9+1)/(13+2) = 2/3$ düzeyine, HHH dizisini ise $4/5$ düzeyine kaydırır. Güçlü bir $\mathrm{Beta}(30,30)$ önseli ise gözlemlenen atışlar onun $58$ sanal atışına ağır basana kadar MAP tahminini $1/2$ yakınında demirler.

<!--en:371e2b3f-->
Bu iki özet klasik bir formülde buluşur. Düz $\mathrm{Beta}(1,1)$ önseli altında sonsal ortalama, sayım tabanlı sınıflandırıcılarda bir eklemeli yumuşatma olarak yaygın biçimde bilinen $(n_H+1)/(n+2)$ Laplace ardıllık kuralıdır :cite:`Laplace.1814`. Aynı oran $\mathrm{Beta}(2,2)$ altındaki MAP tahminidir; oysa düz $\mathrm{Beta}(1,1)$ önseli altındaki MAP yalnızca yalın MLE değerini döndürür. Dolayısıyla bir eklemeli yumuşatma düz önselli bir MAP tahmini değil, düz önsel altında bir sonsal ortalamadır.

<!--en:02094966-->
### Sonsal Mod ve Sonsal Dağılım

<!--en:78e21cf6-->
Sonsal modun ince bir zayıflığı vardır: modeli nasıl parametrelendirdiğimize bağlıdır. Doğrusal olmayan bir değişken değiştirmesi altında bir olasılık yoğunluğu Jacobi çarpanıyla çarpılır ve tüm bölgelerin olasılıkları aynı kalsa bile tepe noktası kayar. Bir $\mathrm{Beta}(1,1)$ önseli $\theta$ cinsinden düzdür; ancak bire bir aynı inanç $\eta=\log\frac{\theta}{1-\theta}$ log-bahis oranı cinsinden ifade edildiğinde düz değildir ve $\eta$ üzerinden MAP tahmini almak $9/13$ yerine $10/15$ üretir (Alıştırma :exref:`ex_mdl-maximum-likelihood-map-log-odds`). Olabilirliğin Jacobi çarpanı yoktur, çünkü değerleri doğrudan parametre uzayındaki noktalara bağlanmış veri olasılıklarıdır. Sonuç olarak MLE **eşdeğişimlidir** (equivariant): $\hat\theta$, $\theta$ parametresinin MLE değeriyse, herhangi bir bire bir $g$ dönüşümü için $g(\hat\theta)$ da $g(\theta)$ parametresinin MLE değeridir :cite:`Wasserman.2013`. Örneğin madeni paranın log-bahis oranının MLE değeri doğrudan $\log\frac{9/13}{4/13}=\log\frac94$ olur. Maksimum olabilirliğin, parametreyi her yeniden yazdığımızda yanıtı kayacak olan "düz önselli MAP" olarak değil de önselsiz tanımlanmasının nedeni budur. Eşdeğişimin kendine özgü bir ödünleşimi vardır: aynı alıştırmanın gösterdiği üzere hiçbir tahmin edici her yeniden parametrelendirme altında hem eşdeğişimli hem de yansız olamaz.

<!--en:271a8c86-->
Daha da derin bir sınırlama, MAP tahmininin de tıpkı MLE gibi bilgimizi tek bir parametre vektörüne çökertmesidir. Tam $p(\boldsymbol{\theta}\mid X)$ sonsal dağılımı, veriyi gördükten sonra parametrelerin ne kadar belirsiz kaldığını yakalar. Bu belirsizlik üzerinden ortalama alarak, yani $\int p(x\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}\mid X)\,d\boldsymbol{\theta}$ ile öngörü yapmak parametre belirsizliğini hesaba katarken, yalnızca modu yerine koymak onu çöpe atar. Bu tür integrallerin kapalı biçimi nadiren bulunduğundan, onları yaklaşık hesaplamak :numref:`sec_mdl-bayesian-computation` konusudur.

<!--en:039d9c59-->
Daha acil bir engel ise bundan önce gelir. Bu bölümdeki her şey, her gözlemin olasılığını doğrudan parametrelerin bir fonksiyonu olarak yazabildiğimizi varsaydı. Her veri noktası birkaç gizli kaynaktan birinden geldiğinde ve hangisinden geldiğini gözlemleyemediğimizde, bu olasılık gizli olasılıklar üzerinden bir toplama dönüşür ve toplamın logaritması artık basit terimlere temizce ayrılmaz. Bunun yerine neyin optimize edileceğini :numref:`sec_mdl-latent-em-elbo` gösterir.

<!--en:30ac03ff-->
## Özet

<!--en:72ca6440-->
Maksimum olabilirlik, gözlenen verilerin altında en olası olduğu parametreleri seçer; uygulamada bu, örnek başına şaşkınlıkların toplamı olan negatif log-olabilirliği en aza indirmek anlamına gelir. Standart eğitim kayıplarının çoğu bir gürültü modeli seçiminden bu yolla doğar: Gauss gürültüsünden karesel hata, Laplace gürültüsünden mutlak hata ve ortalama kaybın hiçbir zaman deneysel frekansların entropisinin altına düşemediği ayrık sonuçlardan çapraz entropi elde edilir. Aynı kaybın eğriliği kesinliği niceler: düzenlilik koşulları altında MLE hatası yaklaşık olarak $1/(nI)$ varyanslı Gauss dağılımlıdır; burada $I$ Fisher bilgisi hem skorun varyansı hem de NLL'nin beklenen eğriliğidir ve yansız tahmin ediciler için Cramér-Rao alt sınırıyla örtüşür. Model yanlış belirtildiğinde veya tanımlanamaz olduğunda bu klasik güvenceler bozulur; derin sinir ağları ise her iki özelliği birden taşır. Son olarak bir önsel eklemek MAP tahminini NLL artı bir düzenlileştiriciye dönüştürür: Gauss önseli ağırlık sönümü verir, Beta önseli ise sözde sayımlar ekler; bununla birlikte MAP tahmini sonsal dağılımı yine de tek bir noktaya indirger.

<!--en:2294243a-->
## Alıştırmalar

<!--en:7607c3bb-->
1. **Çapraz entropi tabanı.** Ayrık sonuçlar için ortalama NLL, :numref:`subsec_mdl-nll-crossentropy` uyarınca $H(\hat p_{\textrm{data}})+D_{\textrm{KL}}(\hat p_{\textrm{data}}\,\|\,p_{\boldsymbol{\theta}})$ değerine eşittir; dolayısıyla deneysel entropinin altına düşemez.
    1. $9$ tura ve $4$ yazı içeren madeni para dizisi için bu tabanı nat cinsinden ve $\theta=1/2$ adil para modelinin KL farkını hesaplayın.
    1. Bir sınıflandırıcı $p(y\mid\mathbf x)$ olasılığını modeller ve her farklı girdi için etiketler üzerindeki herhangi bir dağılımı ayrı ayrı temsil edebilir. Bir eğitim kümesi üzerinde ulaşabileceği en küçük ortalama NLL değerinin $\sum_{\mathbf x}\hat p_{\textrm{data}}(\mathbf x)\,H\big(\hat p_{\textrm{data}}(\cdot\mid\mathbf x)\big)$ deneysel koşullu entropisi olduğunu gösterin. $100$ farklı girdinin her birinin $10$ kez göründüğü ve görünümlerinin tam birinde yanlış etiket taşıdığı ikili bir görev için bu değeri hesaplayın.
    1. Şimdi tipik bir görüntü veri kümesinde olduğu gibi her eğitim girdisi bir kez görünsün. (b) şıkkındaki taban nedir? Sıfıra yakın bir eğitim kaybı bu durumda etiketlerin ne kadar gürültülü olduğu hakkında neden hiçbir şey söylemez? Ölçebildiğimiz hangi büyüklüğün tabanı $H(Y\mid X)$ anakütle koşullu entropisidir?
   :exlabel:`ex_mdl-maximum-likelihood-cross-entropy-floor`

<!--en:d1599121-->
1. **Öğrenilen gürültü varyansı.** :eqref:`eq_mdl-gaussian-nll` Gauss NLL ifadesi $\sigma^2$ varyansını sabit tutar. Burada varyans da öğrenilir.
    1. Paylaşılan tek bir $\sigma^2$, $\boldsymbol{\theta}$ ile birlikte bir parametre olsun. Sabit $\boldsymbol{\theta}$ için NLL'yi $\sigma^2$ üzerinden en aza indirin ve geriye kalan amaç fonksiyonunun bir sabit farkla $\tfrac n2\log\big(\tfrac1n\sum_i(y_i-\hat y_i)^2\big)$ olduğunu gösterin. $\boldsymbol{\theta}$ üzerindeki en küçükleyici hâlâ en küçük kareler uyumu mudur?
    1. Bir ağ her girdi için bir $\hat y(\mathbf x)$ ortalaması ve $\hat\sigma^2(\mathbf x)>0$ varyansı üretir. Toplamsal bir sabite kadar eğitim kümesi üzerindeki NLL değeri şöyledir:

       $$\sum_{i=1}^n\Big[\frac{(y_i-\hat y(\mathbf x_i))^2}{2\hat\sigma^2(\mathbf x_i)}+\frac12\log\hat\sigma^2(\mathbf x_i)\Big].$$

       Ağ bir eğitim noktasına tam uyum sağlarken varyansını küçültebiliyorsa bu amaç fonksiyonunun alttan sınırsız olduğunu gösterin. :numref:`sec_mdl-latent-em-elbo` içindeki Gauss karışım olabilirliğinin hangi özelliği aynı nedenden kaynaklanır?
    1. $i$. örneğin teriminin $\hat y(\mathbf x_i)$ çıktısına göre gradyanını hesaplayın. Tahmin edilen varyansın $r_i=y_i-\hat y(\mathbf x_i)$ olmak üzere karesel artığı izlediğini, yani $\hat\sigma^2(\mathbf x_i)\approx r_i^2$ olduğunu varsayın. Bu durumda gradyanın büyüklüğü $|r_i|$ değerine nasıl bağlıdır ve karesel hatayla karşılaştırıldığında nasıl davranır? Bu ağırlıklandırma, uyumun hâlihazırda zayıf olduğu bölgelerde ortalamanın uyumuna ne yapar :cite:`Seitzer.Tavakoli.Antic.ea.2022`?
   :exlabel:`ex_mdl-maximum-likelihood-learned-noise-variance`

<!--en:d5526387-->
1. **Olabilirlik olmayan kayıplar.** $\phi(y,o)$, bir $y$ etiketi ile bir $o$ model çıktısının kaybı ve $Z(o)=\sum_y e^{-\phi(y,o)}$ olsun. $Z(o)$ değeri $o$'ya bağlı değilse $e^{-\phi(y,o)}/Z$, $o$ verildiğinde $y$'nin NLL değeri $\phi$ artı bir sabit olan bir koşullu dağılımıdır; dolayısıyla $\phi$ kaybını en aza indirmek maksimum olabilirliktir.
    1. $y\in\{-1,+1\}$ etiketleri için $\phi(y,o)=\log(1+e^{-yo})$ lojistik kaybının $Z(o)=1$ sağladığını gösterin ve modelin $y=+1$ etiketine atadığı olasılığı belirleyin.
    1. Destek vektör makinelerinin $\phi(y,o)=\max(0,1-yo)$ menteşe kaybı için $Z(o)$ değerini $|o|\le1$ ve $|o|>1$ durumlarında ayrı ayrı hesaplayın. Menteşe kaybının, bir sabite kadar, $o$ verildiğinde $y$'nin hiçbir koşullu dağılımının NLL değeri olmadığı sonucuna varın. $e^{-\phi(y,o)}/Z(o)$ dağılımının NLL değerini elde etmek için menteşe kaybına hangi terim eklenmelidir ve $|o|$ büyüdükçe bu terim nasıl davranır?
    1. Gerçel bir $y$ hedefi ve $\hat y$ tahmini için Huber kaybı gibi $\int e^{-\rho(r)}\,dr<\infty$ koşulunu sağlayan, artığa bağlı herhangi bir $\phi(y,\hat y)=\rho(y-\hat y)$ kaybını ele alın. $Z(\hat y)=\int e^{-\rho(y-\hat y)}\,dy$ integralinin $\hat y$ tahminine bağlı olmadığını gösterin. Bu problemin koşulu bu tür regresyon kayıpları için neden kendiliğinden sağlanırken sınıflandırma kayıpları için kısıtlayıcıdır?
   :exlabel:`ex_mdl-maximum-likelihood-losses-not-likelihoods`

<!--en:d6d0aec3-->
1. [code] **Sınırlar: ayrılabilir veriler ve nadir sonuçlar.** En iyi parametre tanım aralığının kenarında yer aldığında maksimum olabilirlik sorunlu davranır.
    1. $y=0$ etiketli $x=-1$ ve $y=1$ etiketli $x=+1$ olmak üzere iki etiketli noktaya, ek girdisiz $P(y=1\mid x)=\operatorname{sigmoid}(wx)$ lojistik regresyonu uygulanıyor. NLL değerinin $2\log(1+e^{-w})$ olduğunu, her $w$ için azaldığını ve $0$'a yakınsadığını ve hiçbir sonlu $w$ değerinin bu alt sınıra ulaşamadığını gösterin. Metindeki hangi madeni para dizisi aynı sorunu yaşar ve $w\to\infty$ limiti $x=0.1$ noktasındaki yeni bir örnek için ne tahmin eder?
    1. $w\sim\mathcal N(0,\tau^2)$ önselini ekleyin. MAP tahmininin $2\operatorname{sigmoid}(-w)=w/\tau^2$ denklemini çözdüğünü gösterin ve $\tau=1$ için sayısal olarak çözün. Genelleştirin: doğrusal olarak ayrılabilir herhangi bir veri kümesi için lojistik NLL'nin infimumu $0$'dır ve en küçükleyicisi yoktur; bir Gauss önseli ise sonlu bir MAP tahminini geri kazandırır.
    1. Madeni para için $\hat\theta=n_H/n$ tahmin edicisinin çarpıklığı $(1-2\theta)/\sqrt{n\theta(1-\theta)}$ ile verilir. Bunu $n=400$ için $\theta=0.7$ ve $\theta=0.95$ değerlerinde hesaplayın ve $\theta=0.95$ durumunun, $\theta=0.7$ durumunun $n=400$ değerindeki çarpıklığına ulaştığı $n$ örneklem büyüklüğünü bulun. $1$'e yakın $\theta$ için çarpıklığı beklenen yazı sayısı $n(1-\theta)$ cinsinden ifade edin. Gauss limitinin doğru olup olmadığını belirleyen neden $n$ değil de bu sayımdır?
    1. $n=400$ atışlık $20{,}000$ veri kümesini benzetimle üretin (`rng.binomial(n, theta, 20000) / n`) ve $\theta=0.7$ ile $\theta=0.95$ için $\sqrt n(\hat\theta-\theta)$ histogramını $\mathcal N\big(0,\theta(1-\theta)\big)$ eğrisine karşı çizin. $\theta=0.95$ histogramının eğriden nasıl saptığını açıklayın.
   :exlabel:`ex_mdl-maximum-likelihood-small-samples-boundary`

<!--en:01364979-->
1. **Log-bahis oranında MAP.** Madeni parayı $\eta=\log\frac{\theta}{1-\theta}$ log-bahis oranıyla parametrelendirin; böylece $\theta=\operatorname{sigmoid}(\eta)$ ve $\frac{d\theta}{d\eta}=\theta(1-\theta)$ olur. $\theta$ üzerindeki $\mathrm{Beta}(1,1)$ tekdüze önselini ve $9$ tura ile $4$ yazı içeren diziyi koruyun.
    1. Bu inancın $\eta$ için ima ettiği önsel yoğunluğu bulmak üzere :numref:`sec_mdl-joint-distributions` içindeki yoğunluklar için değişken değiştirme formülünü, yani $p_\eta(\eta)=p_\theta(\theta)\,\lvert d\theta/d\eta\rvert$ bağıntısını kullanın. Bunun tekdüze bir $U$ için $\log\frac{U}{1-U}$ dağılımı olan $e^{-\eta}/(1+e^{-\eta})^2$ lojistik yoğunluğu olduğunu gösterin ve sonucu hesap yapmadan ters dönüşüm örneklemesiyle açıklayın.
    1. $\eta$ parametresinin MAP tahminini bulun ve yeniden $\theta$ uzayına dönüştürün. Bunu $\theta$ parametrelendirmesindeki MAP tahminiyle, :numref:`subsec_mdl-map-vs-posterior` içindeki $\log\frac94$ MLE değeriyle ve Laplace ardıllık kuralıyla karşılaştırın.
    1. (b) şıkkını genel bir $\mathrm{Beta}(a,b)$ önseli ve $n_H,n_T$ sayımları için yineleyin. Log-bahis MAP tahmini, $\theta$ üzerindeki sonsal dağılımın hangi özetini yeniden üretir?
    1. MLE eşdeğişimlidir; dolayısıyla $\theta^2$ için MLE $\hat\theta^2$ olur. Bunun yanlılığının $\mathbb{E}[\hat\theta^2]-\theta^2=\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$ olduğunu gösterin ve $\theta=9/13$, $n=13$ değerlerinde hesaplayın. Hiçbir tahmin edicinin tüm düzgün bire bir yeniden parametrelendirmeler altında hem eşdeğişimli hem de bunların tümü için yansız olamayacağı sonucuna varın.
   :exlabel:`ex_mdl-maximum-likelihood-map-log-odds`

<!--en:444bc986-->
1. **Bir ReLU ağının simetrileri.** ● Skaler bir $x$ girdisi ve $\boldsymbol{\theta}=(a_1,w_1,\ldots,a_h,w_h)$ parametreleriyle $f_{\boldsymbol{\theta}}(x)=\sum_{j=1}^h a_j\,\mathrm{ReLU}(w_jx)$ ağını ve sabit $\sigma^2$ ile $y\sim\mathcal N(f_{\boldsymbol{\theta}}(x),\sigma^2)$ regresyon modelini ele alın. Tanımlanabilirlik :numref:`subsec_mdl-mle-estimator-theory` içinde tanımlanmıştır.
    1. Herhangi bir $c>0$ için $(a_j,w_j)$ ikilisini $(c\,a_j,\,w_j/c)$ ile değiştirmenin $f_{\boldsymbol{\theta}}$ fonksiyonunu değiştirmediğini gösterin. Hiçbir iki birim çakışmadığında gizli birimlerin yerini değiştirmek aynı fonksiyona sahip kaç farklı parametre vektörü üretir?
    1. :eqref:`eq_mdl-fisher` bağıntısından bu modelin Fisher bilgisinin $I(\boldsymbol{\theta})=\mathbb{E}_x\big[\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)\,\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)^\top\big]/\sigma^2$ olduğunu gösterin. $I(\boldsymbol{\theta})\mathbf v=\mathbf 0$ koşulunu sağlayan sıfırdan farklı bir $\mathbf v$ vektörü bulmak için (a) şıkkındaki yeniden ölçeklemeyi $c=1$ noktasında $c$'ye göre türevleyin. :eqref:`eq_mdl-asymptotic-normality` arkasındaki hangi hipotez bozulur?
    1. $\tfrac1n\sum_i(y_i-f_{\boldsymbol{\theta}}(x_i))^2$ ortalama karesel hatasının $a_j$ parametresine göre Hessian elemanı $\tfrac2n\sum_i\mathrm{ReLU}(w_jx_i)^2$ değeridir. Bu eleman (a) şıkkındaki yeniden ölçekleme altında nasıl değişir? $w_j$ için ilgili elemanı hesaplayın ve bir ReLU birimi için ($w_jx_i=0$ kırılma noktalarından uzakta) neden hiçbir artık terimi içermediğini açıklayın. Yeniden ölçekleme altında nasıl değişir? Bu durum, bir minimumun düzlüğünü Hessian özdeğerlerine dayalı olarak ölçen ölçütler için ne anlama gelir :cite:`Dinh.Pascanu.Bengio.ea.2017`?
   :exlabel:`ex_mdl-maximum-likelihood-relu-symmetries`

<!--en:4923ca9c-->
1. **Hareket eden bir destek kümesi.** ● $x_1,\ldots,x_n$ bağımsız ve bilinmeyen $\theta>0$ ile $[0,\theta]$ üzerinde tekdüze dağılımlı olsun. Bu model :numref:`subsec_mdl-mle-estimator-theory` içindeki düzenlilik koşullarından birini ihlal eder.
    1. Olabilirliği $\theta$ parametresinin bir fonksiyonu olarak yazın ve MLE'nin $\hat\theta=\max_i x_i$ olduğunu gösterin. Türevi sıfıra eşitlemek onu neden bulamaz?
    1. $0\le t\le n\theta$ için $P\big(n(\theta-\hat\theta)>t\big)=\big(1-\tfrac{t}{n\theta}\big)^n$ olduğunu gösterin ve $n\to\infty$ iken limitini bulun. Hata $n$ cinsinden hangi hızda küçülür ve limit Gauss dağılımlı mıdır?
    1. Destek kümesi üzerinde skor $s(x;\theta)=-1/\theta$ biçimindedir. $\mathbb{E}_\theta[s]$ beklentisini hesaplayın. Sıfır ortalamalı skor türetimindeki hangi adım burada bozulur (:numref:`sec_mdl-expectation-gradients` içindeki Alıştırma :exref:`ex_mdl-integral-calculus-moving-support` ile karşılaştırın)?
    1. Yansız $\tfrac{n+1}{n}\hat\theta$ tahmin edicisinin varyansı $\theta^2/(n(n+2))$ değeridir. Bunu :eqref:`eq_mdl-cramer-rao` eşitsizliğinin alt sınır olarak vereceği $1/(n\,\mathbb{E}_\theta[s^2])$ değeriyle karşılaştırın. Sınırın ispatındaki hangi adım burada bozulur?
   :exlabel:`ex_mdl-maximum-likelihood-moving-support`

<!--en:f136f1ae-->
1. [extended] **Yanlış belirtim ve sandviç tahmin edicisi.** ●● Bu problem, Fisher bilgisinin iki biçimi birbirinden farklılaştığında asimptotik normalliğin sezgisel türetimini gerçekleştirir. Model ailesinin hiçbir üyesi veri üreten yasa olmadığında MLE, anakütle KL ıraksamasını en aza indiren $\boldsymbol{\theta}^\dagger$ sözde gerçek parametresine yakınsar (:numref:`subsec_mdl-mle-limits`) ve yayılımı artık $I^{-1}/n$ değildir :cite:`White.1982`. Beklentiler veri üreten yasa altında alınmak üzere $\mathbf A=-\mathbb{E}\big[\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta}^\dagger)\big]$ ve $\mathbf B=\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\,s(x;\boldsymbol{\theta}^\dagger)^\top\big]$ yazalım.
    1. $\sum_i s(x_i;\hat{\boldsymbol{\theta}})=\mathbf 0$ birinci mertebe koşulunu $\boldsymbol{\theta}^\dagger$ etrafında birinci mertebeye açın ve $\tfrac{1}{\sqrt n}\sum_i s(x_i;\boldsymbol{\theta}^\dagger)$ toplamına merkezi limit teoremini uygulayarak şu yakınsamayı savunun:

       $$\sqrt n\,\big(\hat{\boldsymbol{\theta}}-\boldsymbol{\theta}^\dagger\big)\xrightarrow{d}\mathcal N\big(\mathbf 0,\ \mathbf A^{-1}\mathbf B\mathbf A^{-1}\big).$$

       Model yanlış olduğu hâlde $\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\big]=\mathbf 0$ eşitliği neden sağlanır? Model doğru olduğunda kovaryansın :eqref:`eq_mdl-asymptotic-normality` içindeki ifadeye indirgendiğini gösterin.
    1. Ortalaması $m$, şekil parametresi $\alpha$ ve varyansı $m+m^2/\alpha$ olan bir negatif binom dağılımından gelen sayımlara $\lambda$ hızlı bir Poisson modeli uydurun. $\hat\lambda$, $\lambda^\dagger$, $\mathbf A$ ve $\mathbf B$ büyüklüklerini bulun. Ters Fisher bilgisi $\hat\lambda$ varyansını hangi çarpan kadar düşük tahmin eder?
    1. Tek öznitelikli $\log\lambda(x)=w_0+w_1x$ Poisson regresyonunu Newton yöntemiyle uydurun; bu model için güncelleme, $\mathbf Z$ matrisinin satırları $(1, x_i)$ ve $\lambda_i=\lambda(x_i)$ olmak üzere $\mathbf w\leftarrow\mathbf w+(\mathbf Z^\top\operatorname{diag}(\lambda_i)\mathbf Z)^{-1}\mathbf Z^\top(\mathbf y-\boldsymbol\lambda)$ biçimindedir. Artık bir gözlem $(x_i,y_i)$ ikilisidir ve $\mathbf A$ ile $\mathbf B$ içinde $\log p(x\mid\boldsymbol{\theta})$ yerini $\log p(y_i\mid x_i,\mathbf w)$ alır; her ikisini de uydurulan $\hat{\mathbf w}$ noktasındaki örneklem ortalamalarıyla tahmin edin. $x\sim\mathcal N(0,1)$, $\mathbf w=(1,0.5)$ ve $\alpha=2$ parametreli negatif binom sayımlarıyla $n=500$ ikiliden oluşan $2{,}000$ veri kümesi üretin: şekil parametresi $\alpha$ ve ortalaması $\lambda(x)$ olan Gamma dağılımından bir hız çekin, ardından bu hızla bir Poisson sayımı çekin. $\hat w_1$ için üç standart hatayı karşılaştırın: ters Fisher bilgisinden, sandviç formülünden ve veri kümeleri boyunca $\hat w_1$ yayılımından elde edilenler. İlk ikisinin nominal $95\%$ aralıklarının yüzde kaçı $w_1=0.5$ değerini kapsar? Deneyi $\alpha=10^6$ ile yineleyin.
    1. :numref:`sec_mdl-exponential-family` içindeki Alıştırma :exref:`ex_mdl-distributions-poisson-regression` (c) şıkkı, sayımlar aşırı yayılımlı olduğunda bile Poisson uyumunun $\mathbf w$ vektörünü yine de geri kazandığını gösterir. $\mathbf w^\dagger$ değerinin $\mathbf w$ değerinden farklı olması için modelin hangi kısmının yanlış olması gerekirdi? Bu durumda (c) şıkkındaki sandviç aralığı hangi parametreyi kapsar?
   :exlabel:`ex_mdl-maximum-likelihood-sandwich`

<!--en:229f8652-->
[Tartışmalar](https://d2l.discourse.group/t/416)

<!--en:2b46c1c0-->
[Tartışmalar](https://d2l.discourse.group/t/1096)

<!--en:8f59a3a0-->
[Tartışmalar](https://d2l.discourse.group/t/1097)

<!--en:8f59a3a0-2-->
[Tartışmalar](https://d2l.discourse.group/t/1097)

<!--en:3d2f153d-->
Maksimum Olabilirlik, Fisher Bilgisi ve MAP Tahmini<br>**olabilirlik ve NLL · KL tabanı · gürültü modelleri · skor ve Fisher bilgisi · Cramér–Rao sınırı · MAP ve önseller**

<!--en:819eec5a-->
::: {.slide title="On Üç Atışta Dokuz Tura: Neden 9/13?"}

<!--en:25d9aa8a-->
[Motivasyon ve Temel Problem]{.kicker}

<!--en:dd32f200-->
- **Hangi ilke $\hat{\theta} = 9/13 \approx 0.692$ değerini seçer?** Ampirik frekans neden doğru tahmin edicidir ve aynı ilke $10^9$ parametreli ağlar için kayıpları nasıl tanımlar?

<!--en:d46913ac-->
- **$13$ atış $\theta$ değerini ne kadar sıkı sabitler?** $1/\sqrt{nI(\hat{\theta})} \approx 0.128$ eğriliği, adil parayı ($\theta = 0.5$) hâlâ kapsayan $[0.44, 0.94]$ biçiminde bir $95\%$ aralığı verir.

<!--en:a4f1dd57-->
- **$3$ atış $\mathrm{HHH}$ gelirse ne olur?** Önseller (MAP) küçük örneklemleri düzenlileştirerek yazının hiçbir zaman imkânsız ($\hat{\theta} = 1$) ilan edilmemesini sağlar.

<!--en:76db6728-->
::: {.slide title="Maksimum Olabilirlik İlkesi"}

<!--en:08cb5ebf-->
[Olabilirlik Fonksiyonu]{.kicker}

<!--en:6a2951d3-->
- **Olasılık ve olabilirlik:** $\boldsymbol{\theta}$ sabitlenip $X$ değiştirildiğinde veri kümeleri üzerinde normalleştirilmiş bir dağılım elde edilir; gözlemlenen $X$ sabitlenip $\boldsymbol{\theta}$ değiştirildiğinde ise ($\boldsymbol{\theta}$ üzerinden integrali $1$ olmayan) **olabilirlik** elde edilir.

<!--en:514f665e-->
- **Frekansçı bakış:** $\boldsymbol{\theta}$ sabit ama bilinmeyen bir değerdir; MLE, gözlemlenen $X$ veri kümesini en olası kılan parametre vektörünü seçer.

<!--en:62572eb6-->
::: {.slide title="Çözümlü Örnek: Madeni Para Olabilirliği"}

<!--en:b7088e6c-->
[Bernoulli Maksimum Olabilirliği]{.kicker}

<!--en:8ba05e61-->
- **Bağımsız atışlar çarpılır:** $n_H$ tura ve $n_T$ yazı için olabilirlik $P(X \mid \theta) = \theta^{n_H}(1-\theta)^{n_T}$ biçimindedir.

<!--en:26625088-->
- **Logaritma tepeyi korur:** $\log P(X \mid \theta) = n_H \log \theta + n_T \log(1-\theta)$ ifadesinin türevini almak şu sonucu verir:
  $$\frac{n_H}{\theta} - \frac{n_T}{1-\theta} = 0 \implies \hat{\theta} = \frac{n_H}{n_H + n_T}$$

<!--en:2ea82a51-->
- **Örneklem büyüklüğü eğriliği keskinleştirir:** $9/13$ oranından $90/130$ oranına ölçeklemek tepeyi $\hat{\theta} = 9/13 \approx 0.69$ noktasında bırakır, ancak olabilirlik eğrisini $\sqrt{10} \approx 3.2\times$ daraltır.

<!--en:c0ee66eb-->
::: {.slide title="Kayan Nokta Alt Taşması ve NLL"}

<!--en:78345ec6-->
[Sayısal Kararlılık]{.kicker}

<!--en:73d58e61-->
- **Çarpımlarda alt taşma:** $1/2$ civarındaki $10^9$ çarpanı çarpmak `float32` ve `float64` içinde $(1/2)^{10^9} = \texttt{0.0}$ vererek tüm gradyan sinyalini yok eder.

<!--en:e3b71d02-->
- **Toplamsal NLL ve SGD:** $-\log$ almak çarpımları, gradyanı yansız mini yığın ortalamalarına ayrılan iyi koşullu bir toplama dönüştürür.

<!--en:1593669b-->
::: {.slide title="Gradyan İnişiyle NLL Minimizasyonu"}

<!--en:7233da4b-->
[Sayısal Optimizasyon]{.kicker}

<!--en:adf19569-->
Kapalı biçimli bir çözüm bulunsa bile $\ell(\theta) = -\bigl(n_H \log \theta + n_T \log(1-\theta)\bigr)$ madeni para NLL fonksiyonunu $n_H = 8{,}675{,}309$ tura ve $n_T = 256{,}245$ yazı üzerinde sayısal olarak minimize edebiliriz:

<!--en:d9b90987-->
**Sistem tuzağı (toplanmış ve ortalaması alınmış kayıp):** $\ell(\theta)$ fonksiyonu $n \approx 8.9 \times 10^6$ atış üzerinden *toplandığından*, gradyanı $n$ çarpanı taşır ve çok küçük bir `lr = 1e-9` öğrenme oranını zorunlu kılar. *Ortalama* NLL olan $\frac{1}{n}\ell(\boldsymbol{\theta})$ değerini minimize etmek üzere $n$'ye bölmek, kararlı adım büyüklüğünü yığın veya veri kümesi boyutundan bağımsız tutar.

<!--en:27157b8f-->
::: {.slide title="Çapraz Entropi ve Ampirik Entropi Tabanı"}

<!--en:aeb9f79b-->
[Bilgi Kuramsal Bakış]{.kicker}

<!--en:062b578f-->
- **Eğitim eğrileri neden sıfırın üzerinde düzleşir:** $H(\hat{p}_{\mathrm{data}})$ ampirik entropisi veriyle sabitlenir ($9/13$ tura için $0.617$ nat).

<!--en:410a2cc3-->
- **İleri KL izdüşümü olarak MLE:** Ortalama NLL'yi minimize etmek, $D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}}) \ge 0$ değerini model ailesinin izin verdiği ölçüde sıfıra yaklaştırmaya eşdeğerdir.

<!--en:07c976a5-->
::: {.slide title="İleri KL Iraksaması Minimizasyonu Olarak MLE"}

<!--en:3f7996e5-->
[Çapraz Entropinin Geometrisi]{.kicker}

<!--en:a63971ae-->
- **İndirgenemez veri tabanı:** $9$ tura ve $4$ yazı için ampirik entropi tabanı $H(9/13) = 0.617$ nattır ve bu tabana yalnızca $\hat{\theta} = 9/13$ noktasında değilir.

<!--en:6b2fa11d-->
- **Yanlış belirlenmiş parametrelerin KL cezası:** Adil bir para ($\theta = 0.5$) $\log 2 = 0.693$ nat kayba ($0.076$ nat KL ıraksaması) yol açar; $\theta = 0.9$ ise $0.164$ nat KL farkı doğurur.

<!--en:61b705b3-->
- **Sınıflandırmada eğitim ve test tabanı:** Her $\mathbf{x}_i$ eğitim girdisi benzersiz olduğunda ampirik etiket dağılımı one-hot biçimindedir ($H = 0$); bu nedenle aşırı parametreli ağlar eğitim NLL değerini $0$'a indirebilirken ayrılmış test NLL değeri alttan $H(Y \mid X)$ ile sınırlı kalır.

<!--en:3992e64f-->
::: {.slide title="Sürekli Veri ve Diferansiyel Entropi"}

<!--en:c401684a-->
[Sürekli Olabilirlikler]{.kicker}

<!--en:6d4e4879-->
Bir $p(x \mid \boldsymbol{\theta})$ yoğunluğundan çekilen sürekli $x_1, \dots, x_n$ gözlemleri için tam bir gerçel sayıya isabet etme olasılığı sıfırdır. Bunun yerine her gözlemin küçük bir $\epsilon > 0$ toleransı içinde eşleşmesini isteriz:

<!--en:7808da11-->
- **Hassasiyet toleransı sadeleşir:** Toplamsal $-n\log\epsilon$ sabiti $\boldsymbol{\theta}$ parametresine bağlı olmadığından, $-\sum_i \log p(x_i \mid \boldsymbol{\theta})$ negatif log-yoğunluğunu minimize etmek $\epsilon$ değerinden bağımsızdır.

<!--en:7096be43-->
- **Yoğunluklar $1$'i aşabilir (ve NLL negatif olabilir):** Yalnızca $\epsilon\,p(x \mid \boldsymbol{\theta})$ boyutsuz bir olasılık olduğundan, küçük $\sigma^2 \ll 1$ varyanslı dar bir yoğunlukta $p(x \mid \boldsymbol{\theta}) > 1$ ve $\log p > 0$ olur.

<!--en:f6a9b791-->
- **Anakütle KL amacı:** Gerçek $p_\star$ yoğunluğu altında anakütle düzeyinde $\mathbb{E}_{x \sim p_\star}[-\log p(x \mid \boldsymbol{\theta})] = h(p_\star) + D_{\mathrm{KL}}(p_\star \,\|\, p_{\boldsymbol{\theta}})$ sağlanır; burada $h(p_\star) = -\int p_\star(x)\log p_\star(x)\,dx$ diferansiyel entropidir.

<!--en:4f0f1566-->
::: {.slide title="Gürültü Modelleri Eğitim Kayıplarını Belirler"}

<!--en:584eb32f-->
[Olasılıksal Kayıp Fonksiyonları]{.kicker}

<!--en:7b9f58ee-->
Hedeflerin $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ Gauss gürültüsüyle $y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i) + \varepsilon_i$ biçiminde olduğunu varsaymak $-\log \prod_i \mathcal{N}(y_i; \hat{y}_i, \sigma^2) = \frac{1}{2\sigma^2}\sum_i (y_i - \hat{y}_i)^2 + \frac{n}{2}\log(2\pi\sigma^2)$ ifadesini verir. Her standart eğitim kaybı bir koşullu $p(y \mid \mathbf{x})$ gürültü dağılımına karşılık gelir:

<!--en:c3c72eab-->
| Gürültü Modeli $p(y \mid \mathbf{x})$ | Örnek Başına NLL $-\log p(y \mid \mathbf{x})$ | Derin Öğrenme Kaybı |

<!--en:2ba27c3f-->
| **Gauss** (sabit $\sigma^2$) | $\tfrac{1}{2\sigma^2}(y - \hat{y})^2 + \tfrac{1}{2}\log(2\pi\sigma^2)$ | Ortalama karesel hata (MSE) |

<!--en:c77be15a-->
| **Bernoulli** ($y \in \{0, 1\}$) | $-y\log \hat{p} - (1-y)\log(1-\hat{p})$ | İkili çapraz entropi (BCE) |

<!--en:530135ec-->
| **Kategorik** (one-hot $\mathbf{y}$) | $-\sum_{k=1}^K y_k \log \hat{p}_k$ | Softmax çapraz entropi |

<!--en:3c9cda8a-->
| **Laplace** (sabit ölçek $s$) | $\tfrac{1}{s}\lvert y - \hat{y}\rvert + \log(2s)$ | Ortalama mutlak hata (MAE / $L_1$) |

<!--en:fdd22e54-->
Her kayıp bir negatif log-olabilirlik değildir: SVM menteşe kaybı $\max(0, 1 - y\hat{y})$, model çıktısı $\hat{y}$ değerinden bağımsız sonlu bir $Z(\hat{y}) = \sum_{y \in \{\pm 1\}} e^{-\phi(y,\hat{y})}$ normalleştirme sabitine sahip değildir.

<!--en:01416f6e-->
::: {.slide title="Aykırı Değerler Altında Gauss ve Laplace Gürültüsü"}

<!--en:8e715395-->
[Dayanıklılık ve Kuyruk Davranışı]{.kicker}

<!--en:a63edbfa-->
- **$\{1, 2, 3, 4, 100\}$ sensör okumaları:** Beşinci okumanın bozulmuş bir aykırı değer olduğu durumda tek bir $c$ sabiti uydurduğumuzu varsayalım.

<!--en:fa00789e-->
- **Gauss NLL (karesel kayıp):** $\frac{1}{2}\sum_i (y_i - c)^2$ toplamını minimize etmek $\sum_i (c - y_i) = 0$ koşulunu koyar ve gradyan artıkla doğrusal büyüdüğü için tahmini $c = 22$ **örneklem ortalamasına** çeker.

<!--en:dbc12220-->
- **Laplace NLL (parçalı doğrusal):** $\sum_i \lvert y_i - c\rvert$ toplamını minimize etmek uzaklıktan bağımsız olarak her noktaya $\pm 1$ birim eğim verir ve tahmini $c = 3$ **örneklem medyanına** sabitler.

<!--en:95f926bf-->
::: {.slide title="Skor Fonksiyonunun Beklentisi Sıfırdır"}

<!--en:1bcd4dc3-->
[Birinci Mertebe En Uygunluk]{.kicker}

<!--en:95b15fd5-->
- **Birinci mertebe en uygunluk:** $\hat{\boldsymbol{\theta}}$ MLE değeri $\sum_{i=1}^n s(x_i; \hat{\boldsymbol{\theta}}) = \mathbf{0}$ denklemini çözer.

<!--en:764abaa9-->
- **Ortalama skor $\boldsymbol{\theta}^\star$ noktasında neden sıfırlanır:** $\nabla_{\boldsymbol{\theta}} p = p\,\nabla_{\boldsymbol{\theta}} \log p$ özdeşliğini kullanarak $\int p(x \mid \boldsymbol{\theta})\,dx = 1$ eşitliğinin integral işareti altında türevini almak $\mathbb{E}_{\boldsymbol{\theta}}[s(x; \boldsymbol{\theta})] = \nabla_{\boldsymbol{\theta}} 1 = \mathbf{0}$ sonucunu verir.

<!--en:7cbc2e5d-->
::: {.slide title="Fisher Bilgisi ve Eğrilik Özdeşliği"}

<!--en:5dac73e9-->
[İkinci Mertebe Geometri]{.kicker}

<!--en:e49f0bf3-->
- **Bilgi özdeşliği:** $\int s(x;\boldsymbol{\theta})p(x\mid\boldsymbol{\theta})\,dx = \mathbf{0}$ eşitliğinin çarpım kuralıyla bir kez daha türevini almak $\mathbb{E}[\nabla^2 \log p] + \mathbb{E}[s\,s^\top] = \mathbf{0}$ özdeşliğini kanıtlar.

<!--en:35dbd72d-->
- **İkilik:** Fisher bilgisi aynı anda hem **örnek başına gradyanın varyansına** hem de **NLL'nin beklenen eğriliğine** eşittir.

<!--en:ec050c55-->
::: {.slide title="Üç Modelde Fisher Bilgisi"}

<!--en:2988cf19-->
[Somut Fisher Matrisleri]{.kicker}

<!--en:493ea609-->
- **Bernoulli madeni parası:** $s(x;\theta) = \frac{x}{\theta} - \frac{1-x}{1-\theta}$ ve $-s'(x;\theta) = \frac{x}{\theta^2} + \frac{1-x}{(1-\theta)^2}$ olduğundan, $\mathbb{E}[x] = \theta$ ile beklenti almak şu sonucu verir:
  $$I(\theta) = \frac{1}{\theta(1-\theta)}$$

<!--en:22f3b576-->
- **Gauss $\mathcal{N}(\mu, \sigma^2)$:** $I(\mu, \sigma) = \operatorname{diag}\bigl(\frac{1}{\sigma^2},\, \frac{2}{\sigma^2}\bigr)$ olduğundan, NLL $\sigma$ doğrultusunda $\mu$ doğrultusuna göre iki kat daha keskin bükülür.

<!--en:5bef0488-->
- **Cauchy konumu:** $p(x\mid\theta) = \frac{1}{\pi(1+(x-\theta)^2)}$ için $x-\theta = \tan\varphi$ koymak $s = \sin 2\varphi$ ve $I(\theta) = \mathbb{E}[\sin^2 2\varphi] = \frac{1}{2}$ verir.

<!--en:e7a80930-->
::: {.slide title="Otomatik Türevle Bilgi Özdeşliğini Doğrulama"}

<!--en:641f1d8b-->
[Otomatik Türev Alma]{.kicker}

<!--en:fa75d2ec-->
Kapalı biçimli integral alma zahmetli olduğunda, skorun ve türevinin örnek başına otomatik türevi $\theta^\star = 0$ noktasındaki $10{,}000$ Cauchy çekilişi üzerinde Fisher bilgisinin her iki biçimini doğrudan hesaplar:

<!--en:baef6490-->
Cauchy dağılımının ortalaması ve varyansı var olmayacak kadar ağır kuyrukları bulunsa da $s(x;\theta) = \frac{2(x-\theta)}{1+(x-\theta)^2}$ skoru $[-1, 1]$ aralığında sınırlıdır; bu sayede sonlu $I = 0.5$ Fisher bilgisi verir ve aşırı aykırı değerlerin ağırlığını otomatik olarak düşürür.

<!--en:f1768641-->
::: {.slide title="NLL Eğriliğinden Hata Çubuklarını Okuma"}

<!--en:1b605a05-->
[Pratik Belirsizlik]{.kicker}

<!--en:7d5641f9-->
- **Gözlemlenen eğrilik kuralı:** $\hat{\theta} = 9/13$ noktasında $\ell''(\hat{\theta}) = 61.0 \implies \widehat{\mathrm{se}} = 1/\sqrt{61.0} = 0.128$ olur.

<!--en:c9bd95c6-->
- **Adil para elenmez:** $95\%$ güven aralığı olan $[0.44, 0.94]$, $\theta = 0.5$ değerini içerir; yarı genişliği $\pm 0.05$ düzeyine küçültmek $n \approx 330$ atış gerektirir.

<!--en:0de79a1e-->
::: {.slide title="Maksimum Olabilirlik Tahmin Edicisinin Tutarlılığı"}

<!--en:82b1d939-->
[Büyük Örneklem Yakınsaması]{.kicker}

<!--en:50bedfea-->
$\boldsymbol{\theta}^\star$ etrafındaki dalgalanmaları incelemeden önce $n \to \infty$ iken $\hat{\boldsymbol{\theta}}_n \xrightarrow{P} \boldsymbol{\theta}^\star$ sağlandığından emin olmalıyız. Büyük sayılar yasası uyarınca ampirik ortalama NLL, anakütle çapraz entropisine yakınsar:

<!--en:5c798d68-->
- **Tutarlılık için dört koşul:** (1) $p_{\boldsymbol{\theta}^\star}$ dağılımından bağımsız ve özdeş dağılımlı veri, (2) **tanımlanabilirlik** ($p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}^\star} \implies \boldsymbol{\theta} = \boldsymbol{\theta}^\star$), (3) iyi ayrılmış bir anakütle minimumu ve (4) $\frac{1}{n}\ell(\boldsymbol{\theta})$ fonksiyonunun $\boldsymbol{\theta}$ üzerinde **düzgün yakınsaması**.

<!--en:c2688de7-->
- **Noktasal yakınsama neden yetmez:** Büyük sayılar yasası her sabit $\boldsymbol{\theta}$ noktasında geçerlidir, ancak rastgele eğrinin *minimize edicisinin* limit eğrisinin minimize edicisine yakınsamasını garanti etmek düzgün yakınsama gerektirir.

<!--en:5d79dd2f-->
- **Derin ağlarda tanımlanamazlık:** Gizli birimlerin sırasını değiştirmek veya ReLU katmanlarını yeniden ölçeklemek, $p_{\boldsymbol{\theta}}(y \mid \mathbf{x})$ öngörü dağılımını değiştirmeden $\boldsymbol{\theta}$ vektörünü değiştirir.

<!--en:05a3ec98-->
::: {.slide title="MLE'nin Asimptotik Normalliği"}

<!--en:817b730c-->
[Üç Adımlı Türetim]{.kicker}

<!--en:70781d40-->
- **1. Skoru $\boldsymbol{\theta}^\star$ noktasında doğrusallaştırma:** $0 = S_n(\hat{\theta}) \approx S_n(\theta^\star) + S_n'(\theta^\star)(\hat{\theta} - \theta^\star)$.

<!--en:b26529b7-->
- **2. Merkezi limit teoremi bölü büyük sayılar yasası:** Merkezi limit teoremiyle $S_n(\theta^\star)/\sqrt{n} \xrightarrow{d} \mathcal{N}(0, I(\theta^\star))$ ve büyük sayılar yasasıyla $-S_n'(\theta^\star)/n \xrightarrow{P} I(\theta^\star)$ sağlanır; buradan $I / I^2 = 1/I$ varyansı çıkar.

<!--en:e22043fe-->
::: {.slide title="Cauchy Konum Modelinde Fisher Skorlaması"}

<!--en:63718f6d-->
[Ampirik Doğrulama]{.kicker}

<!--en:031c5195-->
- **Yalın Newton yöntemi Cauchy'de neden başarısız olur:** Minimumdan uzakta gözlemlenen Cauchy ikinci türevi $\frac{2(1-u^2)}{(1+u^2)^2}$, $\lvert u\rvert > 1$ için negatife döner ve Newton adımlarını yokuş yukarı gönderir.

<!--en:ad5f0517-->
- **Fisher skorlaması:** Gözlemlenen eğriliği beklenen $nI = n/2 > 0$ eğriliğiyle değiştirmek kararlı $\theta \leftarrow \theta + \frac{2}{n}S_n(\theta)$ güncellemesini verir.

<!--en:42dc726c-->
- **$n = 100$ düzeyinde yakın uyum:** $4{,}000$ veri kümesi boyunca $\sqrt{n}(\hat{\theta} - \theta^\star)$ histogramı $\mathcal{N}(0, 1/I) = \mathcal{N}(0, 2)$ dağılımını izler (limit $\sqrt{2} \approx 1.41$ karşısında çalıştırmalar boyunca $\mathrm{sd} \approx 1.40$–$1.47$).

<!--en:a07ce1bd-->
::: {.slide title="Cramér–Rao Alt Sınırı ve Etkinlik"}

<!--en:f9549d60-->
[MLE'nin En Uygunluğu]{.kicker}

<!--en:f1aa0b99-->
Herhangi bir yansız tahmin edici (tüm $\theta$ değerleri için $\mathbb{E}_\theta[\tilde{\theta}] = \theta$), $\frac{1}{nI(\theta)}$ değerinden daha küçük bir varyansa ulaşabilir mi? $\int \tilde{\theta}(X)\,P(X \mid \theta)\,dX = \theta$ eşitliğinin $\partial_\theta P = P\,S_n$ ile integral işareti altında türevini almak şu bağıntıyı verir:

<!--en:62f80413-->
Her iki tarafın karesini almak $\operatorname{Var}(\tilde{\theta}) \ge \frac{1}{nI(\theta)}$ **Cramér-Rao sınırını** kurar ve MLE'nin **asimptotik olarak etkin** olduğunu kanıtlar. $4{,}000$ veri kümemiz üzerinde üç Cauchy konum tahmin edicisini karşılaştırmak bu farkı doğrular:

<!--en:6cd224c6-->
::: {.slide title="Klasik MLE Kuramı Ne Zaman Çöker?"}

<!--en:9424be2e-->
[İstatistiksel Tuzaklar ve Yanlış Belirleme]{.kicker}

<!--en:f9943472-->
Asimptotik normalliğin ve Cramér-Rao sınırının ardındaki her düzenlilik koşulu gerçek iş akışlarında bozulabilir:

<!--en:4efaa4d9-->
- **Sonlu örneklem yanlılığı ve sınırlar:** Gauss varyansı MLE değeri $n$'ye böler ($\mathbb{E}[\hat{\sigma}^2] = \frac{n-1}{n}\sigma^2$); doğrusal ayrılabilir lojistik regresyon verisinde veya $\mathrm{HHH}$ madeni para atışlarında NLL infimumu $\pm\infty$ değerinde ya da sınır üzerinde yer alır.

<!--en:adc36530-->
- **Parametreye bağlı destek:** $\mathrm{Uniform}(0, \theta)$ için $\hat{\theta} = \max_i x_i$ tahmini $1/\sqrt{n}$ yerine $1/n$ hızında yakınsar ve $\frac{n+1}{n}\hat{\theta}$ tahmini $O(1/n^2)$ varyansına ulaşarak biçimsel Cramér-Rao formülünü geçer; çünkü hareketli $x = \theta$ sınırında integral işareti altında türev alma kuralı bozulur.

<!--en:8a4aa2f4-->
- **ReLU ağlarında tekil Fisher matrisi:** $(a_j, w_j) \mapsto (c a_j, w_j/c)$ yeniden ölçeklemesi $a_j \mathrm{ReLU}(w_j x)$ çıktısını değişmez bırakarak $I(\boldsymbol{\theta})$ içinde sıfır özdeğerler yaratır; dolayısıyla $I(\boldsymbol{\theta})^{-1}$ mevcut değildir.

<!--en:eb28f169-->
- **Yanlış belirleme ve sandviç kovaryansı:** Gerçek veri yasası $p_\star \notin \{p_{\boldsymbol{\theta}}\}$ olduğunda MLE, KL izdüşümü $\boldsymbol{\theta}^\dagger$ değerine yakınsar; ancak skor varyansı $\mathbf{B} = \mathbb{E}[s\,s^\top]$ artık beklenen eğrilik $\mathbf{A} = -\mathbb{E}[\nabla^2 \log p]$ matrisine eşit olmaz ve $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\dagger) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \mathbf{A}^{-1}\mathbf{B}\mathbf{A}^{-1})$ **Huber-White sandviç kovaryansını** verir.

<!--en:411ad2b6-->
::: {.slide title="Küçük Örneklem Patolojisi ve MAP Tahmini"}

<!--en:ce677c5b-->
[Düzenlileştirici Olarak Önseller]{.kicker}

<!--en:25920106-->
- **MLE'nin sıfır sayım çöküşü:** $3$ turada ($\mathrm{HHH}$), $\hat{\theta}_{\mathrm{MLE}} = 3/3 = 1$ olur ve gelecekteki ilk yazıya sonsuz NLL ($-\log 0 = \infty$) atar.

<!--en:772c6878-->
- **MAP düzenlileştirmesi:** Bir $\mathrm{Beta}(2,2)$ önseli $1$ sanal tura ve $1$ sanal yazı ekleyerek $\hat{\theta}_{\mathrm{MAP}}$ tahminini $4/5 = 0.80$ değerine çeker (gelecekteki bir yazıda $1.61$ nat).

<!--en:d94b19cb-->
::: {.slide title="Gauss ve Laplace Önselleri L2 ve L1 Cezalarını Verir"}

<!--en:0be53040-->
[Ağırlık Sönümü ve Seyreklik]{.kicker}

<!--en:083e7f88-->
- **Gauss önseli $\to$ $L_2$ ağırlık sönümü:** İzotropik $\theta_j \sim \mathcal{N}(0, \tau^2)$ önseli $-\log p(\boldsymbol{\theta}) = \frac{1}{2\tau^2}\|\boldsymbol{\theta}\|_2^2 + \mathrm{const}$ terimini ekler. $\mathcal{N}(\hat{y}_i, \sigma^2)$ Gauss hedef gürültüsüyle birleştirilip $\sigma^2 / n$ ile ölçeklendiğinde:
  $$\frac{1}{n}\sum_{i=1}^n \frac{1}{2}(y_i - \hat{y}_i)^2 + \frac{\lambda}{2}\|\boldsymbol{\theta}\|_2^2, \quad \lambda = \frac{\sigma^2}{n\tau^2}$$

<!--en:3fd7ff2f-->
- **Laplace önseli $\to$ $L_1$ seyrekliği:** $p(\boldsymbol{\theta}) \propto e^{-\|\boldsymbol{\theta}\|_1 / s}$ seçimi $\frac{1}{s}\|\boldsymbol{\theta}\|_1$ terimini ekler ve $0$'daki keskin kırılması küçük ağırlıkları tam sıfıra iter.

<!--en:ed0b06e8-->
- **Asimptotik sönümlenme:** $n \to \infty$ veya $\tau \to \infty$ iken $\lambda \to 0$ olur ve MAP yeniden MLE'ye yakınsar.

<!--en:d960c3de-->
::: {.slide title="Beta Önselleri, Sözde Sayımlar ve Yeniden Parametrelendirme"}

<!--en:3f4ee11a-->
[Eşlenik Önseller ve Eşdeğişim]{.kicker}

<!--en:d4ff8d2c-->
$\theta^{n_H}(1-\theta)^{n_T}$ madeni para olabilirliğini $\propto \theta^{a-1}(1-\theta)^{b-1}$ eşlenik $\mathrm{Beta}(a,b)$ önseliyle çarpmak $\propto \theta^{n_H+a-1}(1-\theta)^{n_T+b-1}$ biçimindeki $\mathrm{Beta}(n_H + a,\, n_T + b)$ sonsal dağılımını verir:

<!--en:4ea2cc29-->
- **Bir eklemeli yumuşatma bir sonsal ortalamadır:** Düz $\mathrm{Beta}(1,1)$ önseli altında sonsal ortalama $\frac{n_H+1}{n+2}$ Laplace ardıllık kuralıdır; oysa düz önselli MAP tahmini ham $\frac{n_H}{n}$ MLE değerinden ibarettir ($\frac{n_H+1}{n+2}$ değerine ulaşmak için $\mathrm{Beta}(2,2)$ gerekir).

<!--en:51a8ff31-->
- **MAP yeniden parametrelendirmeye göre değişmez değildir:** Bir $\eta = g(\theta)$ değişken değiştirmesi altında sonsal yoğunluk $\lvert d\theta / d\eta\rvert$ Jacobi çarpanını kazanır. $\theta$ cinsinden düz bir $\mathrm{Beta}(1,1)$ önseli, $\eta = \log\frac{\theta}{1-\theta}$ log-bahis oranında $e^{-\eta}/(1+e^{-\eta})^2$ lojistik yoğunluğuna dönüşerek $9/13$ için MAP tahminini $10/15 = 2/3$ değerine kaydırır.

<!--en:422904c8-->
- **MLE eşdeğişimlidir:** Olabilirlikte Jacobi çarpanı bulunmadığından $g(\theta)$ parametresinin MLE değeri her zaman $g(\hat{\theta}_{\mathrm{MLE}})$ olur.

<!--en:219d94cd-->
::: {.slide title="Kavram Kontrolü: Maksimum Olabilirlik, Fisher ve MAP"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:a02997fc-->
1. **Fisher eğriliğinden örneklem büyüklüğü:** Bir madeni para $13$ atışta $9$ tura gösteriyor ($\hat{\theta} \approx 0.69$). $\hat{\theta} \pm 1.96/\sqrt{nI(\hat{\theta})}$ biçimindeki $95\%$ güven aralığını $\pm 0.05$ yarı genişliğine daraltmak için kaç atış gerekir?

<!--en:4bfd5378-->
2. **$\mathrm{HHH}$ sonrasında üç tahmin edici:** $3$ atışta $3$ tura için MLE, $\mathrm{Beta}(2,2)$ altındaki MAP tahmini ve $\mathrm{Beta}(1,1)$ altındaki sonsal ortalama nedir?

<!--en:8cc4f300-->
3. **Yanlış belirlenmiş Fisher bilgisi:** Gerçek ortalaması $m = 4$ ve varyansı $m + m^2/\alpha = 12$ ($\alpha = 2$) olan aşırı yayılımlı sayımlara bir Poisson modeli ($\operatorname{Var}(X) = \lambda$) uydurduğumuzu varsayalım. $(nI)^{-1}$ ifadesi $\operatorname{Var}(\hat{\lambda}_{\mathrm{MLE}})$ varyansını hangi çarpanla olduğundan küçük tahmin eder?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:a0a2d9b2-->
1. $1.96\sqrt{0.69(0.31)/n} = 0.05$ eşitliğinden $n = \frac{1.96^2 \cdot 0.2139}{0.05^2} \approx 329$ atış bulunur; yani hata çubuğunu $5\times$ daraltmak için yaklaşık $25\times$ daha fazla veri gerekir.

<!--en:e6e2f15a-->
2. $\hat{\theta}_{\mathrm{MLE}} = 1$; $\hat{\theta}_{\mathrm{MAP}} = \frac{3+2-1}{3+2+2-2} = \frac{4}{5}$ ve $\mathbb{E}[\theta \mid X] = \frac{3+1}{3+1+1} = \frac{4}{5}$ (Laplace ardıllık kuralı).

<!--en:d96ad901-->
3. Poisson MLE değeri $\bar{X}$ olup gerçek varyansı $12/n$ değerindedir; oysa $I = 1/\lambda$ Poisson Fisher bilgisi $4/n$ öngörerek gerçek varyansı $1 + m/\alpha = 3$ çarpanıyla küçük tahmin eder ($B/A^2$ sandviç varyansıyla düzeltilir).

<!--en:1d771dd2-->
::: {.slide title="Özet: Maksimum Olabilirlik, Fisher ve MAP"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:f932efc8-->
| Kavram | Matematiksel Biçim | İstatistiksel ve Derin Öğrenmedeki Rolü |

<!--en:a9205731-->
| **Negatif log-olabilirlik** | $\ell(\boldsymbol{\theta}) = -\sum_{i=1}^n \log p(x_i \mid \boldsymbol{\theta})$ | Alt taşmayı önler; çarpımları toplamsal mini yığın kayıplarına dönüştürür |

<!--en:9993fdb3-->
| **Entropi-KL ayrışımı** | $\frac{1}{n}\ell(\boldsymbol{\theta}) = H(\hat{p}_{\mathrm{data}}) + D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}})$ | MLE, veri entropisi tabanının üzerindeki ileri KL ıraksamasını minimize eder |

<!--en:94f674c7-->
| **Gürültü $\to$ eğitim kaybı** | $\mathcal{N}(\hat{y}, \sigma^2) \to \mathrm{MSE}$; $\mathrm{Laplace}(\hat{y}, s) \to \mathrm{MAE}$ | Kayıp fonksiyonu seçimi hedef artıklarının kuyruk davranışına dair bir varsayım kodlar |

<!--en:700ebf4b-->
| **Skor ve Fisher bilgisi** | $I(\boldsymbol{\theta}) = \operatorname{Var}[s] = -\mathbb{E}[\nabla^2 \log p(x \mid \boldsymbol{\theta})]$ | Gradyan dalgalanmalarını kayıp çanağının beklenen eğriliğine bağlar |

<!--en:dc4aaa96-->
| **Asimptotik normallik ve CRLB** | $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\star) \xrightarrow{d} \mathcal{N}\bigl(\mathbf{0}, I(\boldsymbol{\theta}^\star)^{-1}\bigr)$ | MLE, $n \to \infty$ iken Cramér-Rao varyans alt sınırına ulaşır |

<!--en:21953d12-->
| **MAP tahmini** | $\operatorname{argmin}_{\boldsymbol{\theta}} [\ell(\boldsymbol{\theta}) - \log p(\boldsymbol{\theta})]$ | Gauss önseli $L_2$ ağırlık sönümünü ($\lambda = \frac{\sigma^2}{n\tau^2}$) verir; Beta sözde sayımlar ekler |
