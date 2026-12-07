<!--en:347eb5bd-->
# Dağılımlar

<!--en:9c57a222-->
:numref:`sec_mdl-random_variables` ve :numref:`sec_mdl-joint-distributions` içinde rastgele büyüklükler için genel bir dil geliştirdik: olasılık kütle fonksiyonları, yoğunluklar, beklentiler ve varyanslar. Derin öğrenmedeki her kestirimci model, açıkça belirtsin ya da belirtmesin bu dili konuşur. İkili bir sınıflandırıcı, etiketin 1 olma olasılığı olan tek bir sayı üretir. Bir dil modeli, dağarcığındaki her *belirteç* (token) için toplamları bire eşit olacak biçimde kısıtlanmış bir olasılık çıktısı verir. Bir regresyon ağı ise gerçel bir sayı tahmin eder ve karesel hatayı en aza indirerek eğitilir. Her durumda model, etiketleri için örtük olarak bir olasılık dağılımı seçer ve bu seçim en aza indirdiği kayıp fonksiyonunu sabitler. Peki bu dağılımlar hangileridir, nereden gelirler ve ortalamaları ile varyanslarını nasıl hesaplarız?

<!--en:24211856-->
Şaşırtıcı biçimde tek bir yazı tura atışı bizi yanıtın neredeyse tamamına taşıyacaktır. Bir madeni paranın 13 atışta 9 kez tura geldiğini varsayalım. Para adilse bu sonuç ne kadar olağandışıdır? Bu soruyu yanıtlamak, tekrarlanan atışlardaki tura sayısının dağılımını gerektirir; üstelik bu dağılım, bir sınıflandırıcının kaç test örneğini doğru bildiğini yöneten dağılımla bire bir aynıdır. Az sonra göreceğimiz üzere 9 tura görme olasılığı yaklaşık %9'dur.

<!--en:c4e90364-->
Bu bölümün temel fikri, bir avuç temel dağılımın tamamının bu tek para atışından filizlenmesidir. Sabit sayıda atış boyunca turaları saymak binom dağılımını verir. Her birinde tura gelme olasılığı çok düşük olan çok sayıda atışı ele almak Poisson dağılımına götürür; bir sonraki nadir olaya kadar geçen bekleme süresi ise üstel dağılımı verir. Çok sayıda sıradan atışı toplayıp yeniden ölçeklemek Gauss dağılımını üretir. Her dağılım daha basit parçalardan inşa edildiği için ortalaması ve varyansı, her seferinde kısa ve aydınlatıcı bir akıl yürütmeyle doğrudan bu inşadan çıkar.

<!--en:2ce2354e-->
Doğru dağılımı seçmek yalnızca bir gösterim meselesi değildir. Örneğin varyansı fazla küçük olan bir sayım modeli, kendisinden hesaplanan her hata çubuğunu yanıltıcı biçimde dar gösterecektir. Bu bölümdeki üç sonuç, bölümün çok ötesinde de önem taşır: Poisson limiti ve bekleme süreleri, merkezi limit teoremi ve Gauss vektörleri için koşullama formülü. Buna karşılık ayrık tekdüze, Gama ve Laplace dağılımları ilk okumada hızlıca geçilebilir.

<!--en:da4f12a7-->
:numref:`fig_mdl-prob-family-tree` inceleyeceğimiz dağılımların birbirinden nasıl inşa edildiğini haritalandırır.

<!--en:3f030837-->
![Bu bölümdeki her dağılım tek bir yazı tura atışından doğar. Düz oklar (bir toplam, bekleme süresi, rastgele işaret, koordinat vektörü veya eşit olasılıklar aracılığıyla) yeni bir dağılım inşa ederken, kesikli oklar deneme veya nokta sayısı büyüdükçe limit alır. Poisson ve üstel dağılımlar aynı olay akışını sırasıyla pencereler içinde sayarak ve gelişler arasındaki süreyi ölçerek betimler.](../img/mdl-prob-family-tree.svg)

<!--en:3ff3f687-->
## Ayrık Dağılımlar

<!--en:c3ea68ea-->
Ayrık bir rastgele değişken, $\{0,1\}$ veya $\{0,1,2,\dots\}$ gibi sayılabilir bir kümede değer alır. Dağılımı, $\sum_k P(X=k)=1$ koşulunu sağlayan $P(X=k)\ge0$ olasılık kütle fonksiyonu (probability mass function, PMF) ile belirlenir. Ortalaması $\mathbb{E}[X]=\sum_k k\,P(X=k)$, varyansı ise $\textrm{Var}(X)=\mathbb{E}[X^2]-\mathbb{E}[X]^2$ ile verilir. :numref:`fig_mdl-prob-discrete-pmfs`, bu kısımda karşılaşacağımız ayrık dağılımları ortak örneklerimiz üzerinde değerlendirilmiş olarak önceden gösterir.

<!--en:9b48a888-->
![Ortak örnekler üzerindeki dört olasılık kütle fonksiyonu. Bernoulli$(9/13)$: gözlenen tura frekansıyla eşleşen bir paranın tek atışı. Binom$(13,\frac{1}{2})$: 13 adil atıştaki tura sayısı; turuncu çubuk $P(X=9)=715/8192\approx0.087$ değerini vurgular. Poisson$(4)$: dakikada ortalama dört hızıyla gelen sunucu istekleri. $(2, 1, 0.1, -1)$ logitlerinin ürettiği dört sınıf üzerindeki kategorik dağılım ve karşılaştırma için $1/4$ tekdüze olasılığı. Binom ve Poisson dağılımları kendi ortalamalarının ($6.5$ ve $4$) yakınında tepe yapar ve ortak bir dikey ölçeği paylaşır; daha az sonuçlu iki panel ise başka bir dikey ölçeği paylaşır.](../img/mdl-prob-discrete-pmfs.svg)

<!--en:0c1a3cab-->
### Bernoulli

<!--en:ed5d7b19-->
En basit rastgele büyüklüğün yalnızca iki sonucu vardır: bir para tura ya da yazı gelir, bir kullanıcı bir reklama tıklar ya da onu görmezden gelir, bir sınıflandırıcı bir örneği doğru ya da yanlış sınıflandırır. Tek bir sayı bu deneyi eksiksiz betimler: $1$ olarak etiketlediğimiz sonucun $p$ olasılığı.

<!--en:c658080b-->
$X\sim\mathrm{Bernoulli}(p)$ dağılımlı bir *Bernoulli* rastgele değişkeni, $0\le p\le1$ olmak üzere $p$ olasılıkla $1$ ve $1-p$ olasılıkla $0$ değerini alır. Her iki durum tek bir formülde zarifçe birleşir:

<!--en:7ae0cbce-->
Burada üs bir anahtar görevi görür: $x=1$ olduğunda formül $p$ değerine, $x=0$ olduğunda ise $1-p$ değerine indirgenir.

<!--en:26c8eb14-->
Momentleri hesaplamak kolaydır (:numref:`sec_prob` içinde olduğu gibi). Ortalama doğrudan $\mathbb{E}[X]=1\cdot p + 0\cdot(1-p)=p$ olur. $X$ yalnızca $0$ ve $1$ değerlerini aldığından $X^2=X$ eşitliği sağlanır; dolayısıyla $\mathbb{E}[X^2]=p$ olur. Böylece varyans, iki sonuç olasılığının çarpımı olan $\textrm{Var}(X)=p-p^2=p(1-p)$ değerine eşittir. Sonuç kesin olduğunda ($p=0$ veya $p=1$) varyans sıfırlanır ve adil bir para için ($p=\tfrac12$) en büyük değeri olan $\tfrac14$ seviyesine ulaşır.

<!--en:ea17f015-->
Derin öğrenmede ikili bir sınıflandırıcı, $y$ etiketinin $1$ değerine eşit olma olasılığının bir $\hat p$ tahminini çıktı olarak üretir. :eqref:`eq_mdl-bernoulli_pmf` uyarınca gözlenen etikete atadığı negatif log-olasılık $-\log P(y)=-y\log\hat p-(1-y)\log(1-\hat p)$ olup bu ifade *ikili çapraz entropi* kaybıdır. Dolayısıyla bir sınıflandırıcıyı ikili çapraz entropi ile eğitmek, her etikete bir Bernoulli dağılımı uydurmaya eşdeğerdir.

<!--en:4ae3db6c-->
İlerleyen satırlarda karşımıza iki farklı madeni para çıkacaktır ve bunları birbirinden ayrı tutmakta yarar vardır. Açılış sorumuz $p=\tfrac12$ olan adil bir parayı sorar. Buna karşılık olasılığı gözlenen verimizle eşleşen para için $p=9/13\approx0.69$ olup bu paranın tek bir atışının varyansı $\tfrac{9}{13}\cdot\tfrac{4}{13}\approx0.21$ değerindedir.

<!--en:1a7a39c2-->
### Binom

<!--en:203c61d6-->
Açılış bilmecemize dönersek, 13 adil atıştaki tura sayısının dağılımını ve özellikle 9 tura görmenin ne kadar olası olduğunu bilmek istiyoruz.

<!--en:328d2b8d-->
Sıradan olmayan en küçük durumla, yani iki atışla başlayalım. Yazıyı Y, turayı T ile gösterirsek olası dört sonuç YY, TY, YT ve TT olup şu olasılıkları verir:

<!--en:deeb9016-->
$P(X=1)$ ifadesindeki $2$ çarpanı bir tura ile bir yazıyı dizmenin iki yolunu sayar ve binom açılımı gereği bu üç olasılığın toplamı $(p+1-p)^2=1$ olur.

<!--en:6f945cdb-->
Genel olarak $n$ atıştaki tura sayısı, her atış için bir tane olmak üzere $n$ gösterge değişkeninin toplamıdır. $X_1,\dots,X_n$ atışları bağımsızsa ve her biri aynı $p$ ile $\mathrm{Bernoulli}(p)$ dağılımını izliyorsa toplamları *binom* dağılımını izler:

<!--en:cf7207ee-->
$n$ atıştan hangilerinin tura geleceği $k$ tanesini seçmenin $\binom nk$ yolu vardır ve bağımsızlık gereği her belirli diziliş $p^k(1-p)^{n-k}$ olasılığına sahiptir. Diziliş sayısını herhangi bir dizilişin olasılığıyla çarpmak binom olasılık kütle fonksiyonunu verir:

<!--en:f6b93e74-->
$n=2$ için bu ifade yukarıdaki üç olasılığı yeniden üretir. Adil paramızda 13 atışta 9 tura, her biri $2^{-13}=1/8192$ olasılıklı $\binom{13}{9}=715$ farklı dizilişle gerçekleşebilir; dolayısıyla

<!--en:4b907eb7-->
9 *veya daha fazla* tura görme olasılığı $(715+286+78+13+1)/8192$ olup $1093/8192\approx0.133$ değerine eşittir. $13.3\%$ düzeyindeki bir kuyruk olasılığının paranın adilliğinden kuşku duymaya yetip yetmeyeceği, şimdilik bir kenara bıraktığımız istatistiksel bir sorudur.

<!--en:c6670502-->
**Ortalama ve varyans.** Doğrudan olasılık kütle fonksiyonundan $\sum_k k\,P(X=k)$ toplamını hesaplamak zahmetli olurdu. Bunun yerine :eqref:`eq_mdl-binomial_sum` ile verilen toplam gösterimi her iki momenti tek satırda verir. Beklenti, bağımlı olsun ya da olmasın her rastgele değişken topluluğu için doğrusal olduğundan,

<!--en:fac42b00-->
Varyans için :numref:`sec_mdl-joint-distributions` içinden bağımsız değişkenlerin kovaryansının sıfır olduğunu, dolayısıyla *bağımsız* değişkenlerin toplamının varyansının varyanslarının toplamına eşit olduğunu hatırlayın:

<!--en:13817f08-->
Böylece $n$ bağımsız atış, tek bir atışın ortalamasının $n$ katına ve varyansının $n$ katına sahiptir. 13 adil atış için ortalama $6.5$, varyans $3.25$ ve standart sapma $\sqrt{3.25}\approx1.80$ olur. 9 tura görmek bizi ortalamanın $(9-6.5)/1.80\approx1.4$ standart sapma üzerine yerleştirir.

<!--en:ecfa16d2-->
İki moment formülünün gözden kaçması kolay farklı varsayımlara dayandığına dikkat edin. $np$ ortalaması atışlar bağımlı olsa bile geçerlidir ve $i$. atış kendi $p_i$ olasılığına sahipse ortalama doğrudan $\sum_i p_i$ olur. Varyans formülü ise bağımsızlığa kritik biçimde ihtiyaç duyar. Eğer 13 "atışımız" gerçekte 13 kez kopyalanmış tek bir adil atış olsaydı, $X$ yalnızca $0$ veya $13$ değerlerini alır ve varyansı $13^2\cdot\tfrac14=42.25$, yani $np(1-p)$ değerinin on üç katı olurdu.

<!--en:69f88e04-->
**Ardışık oran.** :eqref:`eq_mdl-binomial_pmf` ifadesini doğrudan hesaplamak, $n$ büyük olduğunda hızla taşan faktöriyeller içerir. Neyse ki ardışık olasılıkların oranına bakarak tüm faktöriyellerin sadeleştiği tek bir faktöriyel bile kullanmayan bir hesap yapabiliriz:

<!--en:c71fa8df-->
Bu oranın doğrudan bir kombinatorik anlamı vardır. $k$ turalık bir kümeden başlayarak kalan $n-k$ yazıdan herhangi birini seçip turaya çevirebiliriz; ortaya çıkan her $k+1$ turalık kümeye $k+1$ farklı yoldan ulaşılır ve $p/(1-p)$ çarpanı bir yazının olasılığını bir turanın olasılığıyla değiştirir. $P(X=0)=(1-p)^n$ değerinden başlayıp bu oranla ardışık olarak çarpmak tüm olasılık kütle fonksiyonunu üretir. Üstelik bu oran $k+1<(n+1)p$ iken $1$'i aşar ve sonrasında $1$'in altına düşer; bu da binom olasılık kütle fonksiyonunun ortalamasının yakınındaki tek bir tepeye düzgünce yükselip ardından düştüğünü kanıtlar.

<!--en:f6012660-->
Bu özyineleme yalnızca üç satır Python kodu tutar. Aşağıda hem Poisson limitini hem de Gauss çan eğrisini onunla karşılaştıracağımız için bunu yeniden kullanılabilir bir fonksiyon olarak paketliyoruz.

<!--en:96648dab-->
Beklendiği üzere oran özyinelemesi $715/8192\approx0.0873$ değerini ve $0.1334$ kuyruk olasılığını yeniden üretir.

<!--en:151ade6a-->
### Poisson

<!--en:86ed125c-->
Gerçek dünyadaki pek çok sayımın doğal bir $n$ üst sınırı yoktur. Bir web sunucusunun dakikada ortalama $\lambda=4$ hızıyla istek aldığını ve kaç istek gelebileceğine dair sabit bir üst sınır bulunmadığını varsayalım. Tamamen sessiz geçen bir dakikanın ya da aniden gelen 10 veya daha fazla isteklik bir patlamanın olasılığı nedir?

<!--en:aea28694-->
Bunu yazı tura düzeneğimize bağlamak için dakikayı $n$ çok küçük alt aralığa böldüğümüzü düşünelim. Modelimiz iki basitleştirici varsayım yapar: her alt aralık aynı dilime hiçbir zaman iki istek düşmeyecek kadar kısadır ve dilimler eşit $4/n$ geliş olasılıklı bağımsız denemeler gibi davranır. Bu varsayımlar altında bir dakikadaki toplam sayım $\mathrm{Binomial}(n,4/n)$ dağılımını izler. Ortalaması her $n$ için $n\cdot\tfrac4n=4$ olup $4(1-\tfrac4n)$ varyansı kararlı biçimde $4$'e yaklaşır. Sessiz bir dakikanın olasılığı $(1-\tfrac4n)^n$ olup $n=20$ için $0.0115$, $n=100$ için $0.0169$ ve $n=1000$ için $0.0182$ değerini alarak $e^{-4}\approx0.0183$ değerine yakınsar. Dilimler inceldikçe olasılıklar kararlı hale gelir ve temiz bir limit dağılımına işaret eder.

<!--en:74adbe0e-->
**Limitin türetimi.** Sabit bir $k$ sayımı için $n\to\infty$ iken $\mathrm{Binomial}(n,\lambda/n)$ dağılımını ele alalım. Binom olasılık kütle fonksiyonunu yeniden yazmak, üçü temel limitlere sahip dört çarpanı açığa çıkarır:

<!--en:2231b7a7-->
İlk çarpan her biri $1$'e yaklaşan $k$ kesrin çarpımıdır; üçüncüsü üstel fonksiyonu tanımlayan klasik $(1-\lambda/n)^n\to e^{-\lambda}$ limitidir; sonuncusu ise $k$ sabit tutulduğu için $1$'e yaklaşır. Aynı argüman, $(1-p_n)^n\to e^{-\lambda}$ geçerliliğini koruduğundan $np_n\to\lambda$ koşulunu sağlayan herhangi bir $p_n$ başarı olasılıkları dizisi için de işler. Bu sonuç *nadir olaylar yasası* olarak bilinir ve geriye kalan çarpanlar $\lambda>0$ hızlı *Poisson* olasılık kütle fonksiyonunu verir:

<!--en:c042841d-->
Bunu $X\sim\mathrm{Poisson}(\lambda)$ biçiminde yazarız. Ne zaman bir sayım, her biri tek başına düşük olasılıklı ama sabit bir $\lambda$ beklenen toplamına sahip çok sayıda bağımsız fırsattan doğarsa Poisson dağılımı ortaya çıkar. Olasılıklarının toplamının bire eşit olduğu, $\sum_{k\ge0}\lambda^k/k!=e^{\lambda}$ Taylor serisinden doğrudan görülür.

<!--en:6e361b0a-->
**Ortalama ve varyans.** Her iki momenti de doğrudan olasılık kütle fonksiyonundan okuyabiliriz. $\mathbb{E}[X]$ toplamında $k=0$ terimi düşer, $k$ çarpanı $k!$ ile sadeleşir ve indisi $j=k-1$ olarak kaydırmak geriye bir Poisson değişkeninin toplam olasılığını bırakır:

<!--en:41a10812-->
Bire bir aynı tekniği $k(k-1)$ terimine uygulamak $\mathbb{E}[X(X-1)]=\lambda^2$ sonucunu verir ve buradan varyans hemen elde edilir:

<!--en:fb21a712-->
Poisson dağılımının ayırt edici bir imzası, ortalaması ile varyansının birbirine eşit olmasıdır. Web sunucumuz için $P(X=0)=e^{-4}\approx0.018$, $P(X=4)=\tfrac{4^4}{4!}e^{-4}\approx0.195$ ve $P(X\ge10)\approx0.008$ bulunur: sessiz bir dakika yaklaşık saatte bir, on veya daha fazla isteklik bir patlama ise yaklaşık iki saatte bir gerçekleşir. Ortalama ile varyansın bu eşitliği aynı zamanda keskin bir tanı aracıdır. Pek çok dakika boyunca gözlenen istek sayımları ortalamalarının birkaç katı büyüklüğünde bir varyans gösteriyorsa modelleme varsayımlarımızdan en az biri çökmüştür (belki trafik saat içinde dalgalanıyordur ya da istekler zincirleme devam isteklerini tetikliyordur) ve bir Poisson modelinden elde edilen hata çubukları tehlikeli ölçüde dar kalacaktır. Poisson hızının kendisinin rastgele olmasına izin veren standart çözüm, Alıştırma :exref:`ex_mdl-distributions-gamma-poisson-mixture` içinde incelenir.

<!--en:4798a581-->
**Poisson süreci.** Dilimleme tablomuzu birim zaman başına $\lambda$ hızıyla tüm zaman eksenine yaymak, sürekli zamanda gelen olaylar için bir model verir. $t$ uzunluğundaki herhangi bir pencere $nt$ dilim içerir; dolayısıyla olay sayısı $\mathrm{Binomial}(nt,\lambda/n)$ olup $\mathrm{Poisson}(\lambda t)$ dağılımına yakınsar. Örtüşmeyen pencereler ayrık dilimlerden beslendiği için sayımları bağımsızdır. Sürekli zamandaki bu olay akışı, $\lambda$ hızlı *Poisson süreci*dir. Bir sonraki kısımda bu sürecin olayları arasındaki bekleme sürelerinin üstel dağılımı izlediğini göreceğiz.

<!--en:c30b6d84-->
Binom dağılımı gibi Poisson olasılık kütle fonksiyonu da basit bir ardışık orana uyar: $P(X=k+1)/P(X=k)=\lambda/(k+1)$. Bunu sunucu olasılıklarımızı hesaplamak ve momentleri $100{,}000$ benzetimli dakikaya karşı sınamak için kullanalım.

<!--en:17082123-->
Benzetimi yapılan sayımların hem ortalaması hem de varyansı tam $4$ civarındadır.

<!--en:a2115e8a-->
**Binomdan Poisson'a geçiş limiti.** $\mathrm{Binomial}(n,4/n)$ dağılımı $\mathrm{Poisson}(4)$ dağılımına ne kadar hızlı yakınsar? Olasılık kütle fonksiyonlarını üst üste çizelim ve iki dağılımın herhangi bir olaya atadığı olasılıklar arasındaki en büyük farka eşit olan *toplam varyasyon uzaklığı* $\tfrac12\sum_k|P_{\mathrm{Bin}}(k)-P_{\mathrm{Poi}}(k)|$ ile aralarındaki uyuşmazlığı ölçelim.

<!--en:05ec967c-->
$n=5$ değerinde binom dağılımı beş isteği aşamaz ve tepesi belirgin biçimde fazla yüksekte kalır. $n=100$ olduğunda ise iki olasılık kütle fonksiyonu görsel olarak ayırt edilemez hale gelir. Toplam varyasyon uzaklığı $n=20$ değerinde $0.056$ iken $n=100$ için $0.010$ ve $n=1000$ için $0.001$ düzeyine düşerek kabaca $1/n$ ile orantılı biçimde küçülür.

<!--en:eac65fb9-->
### Kategorik ve Multinom

<!--en:9d7d123a-->
$K$ sınıflı bir sınıflandırıcı ya da bir sözcük dağarcığından bir sonraki belirteci tahmin eden bir dil modeli, ikiden fazla sonuç arasından seçim yapar. Kategorik dağılım basitçe $K$ yüzlü bir madeni paradır.

<!--en:b7e518eb-->
*Kategorik* bir rastgele değişken, olasılıkları $p_k\ge0$ ve $\sum_k p_k=1$ koşullarını sağlayan bir $\mathbf p=(p_1,\dots,p_K)$ vektörüyle belirlenmek üzere $\{1,\dots,K\}$ kümesinde değer alır:

<!--en:d36501a7-->
$K=2$ olduğunda bu dağılım Bernoulli dağılımına indirgenir. Sinir ağlarında olasılıkları nadiren doğrudan tahmin ederiz; bunun yerine ağ *logit* adı verilen kısıtsız $z_1,\dots,z_K$ gerçel puanlarını üretir ve bunları *softmax* fonksiyonu aracılığıyla bir kategorik dağılıma dönüştürür:

<!--en:4eca3589-->
Üs alma işlemi her elemanın pozitif olmasını, toplama bölmek ise toplamlarının bire eşit olmasını güvence altına alır. Örneğin $\mathbf z=(2,1,0.1,-1)$ logitleri $\mathbf p\approx(0.638,0.235,0.095,0.032)$ olasılıklarını üretir. Gerçek sınıfı bir $\mathbf y$ one-hot vektörü olarak yazdığımızda gözlenen etikete atanan negatif log-olasılık $-\log p_y=-\sum_k y_k\log p_k$ olup :numref:`subsec_softmax-regression-loss-func` içindeki *softmax çapraz entropi* kaybını verir. Tıpkı ikili çapraz entropinin bir Bernoulli dağılımı uydurması gibi, softmax çapraz entropisi de her etikete bir kategorik dağılım uydurur.

<!--en:ce7e4082-->
**Ayrık tekdüze dağılım.** En basit kategorik dağılım her sonuca aynı olasılığı verir. $\{1,\dots,n\}$ üzerinde $p_k=1/n$ seçildiğinde bu, $\mathrm{Unif}\{1,\dots,n\}$ *ayrık tekdüze* dağılımıdır: adil bir zar ya da tekdüze rastgele çekilen bir indis gibi. Ortalaması ve varyansı standart $\sum_{i=1}^n i=\tfrac{n(n+1)}2$ ve $\sum_{i=1}^n i^2=\tfrac{n(n+1)(2n+1)}6$ toplamlarından elde edilir:

<!--en:bbd3a0a9-->
Ortalama tam orta noktada yer alırken, sonuçlar $n-1$ uzunluğunda bir aralığa yayıldığı için varyans $n^2$ gibi büyür. Adil altı yüzlü bir zar için ortalama $3.5$, varyans ise $35/12\approx2.92$ olur.

<!--en:cbd92dc5-->
**Multinom dağılımı.** Tıpkı bir Bernoulli denemesini $n$ kez tekrarlamanın binom dağılımını vermesi gibi, bir kategorik dağılımdan $n$ bağımsız örnek çekip her sınıfın kaç kez göründüğünü saymak da *multinom* (çokterimli) dağılımı verir. $\sum_k x_k=n$ kısıtına tabi $\mathbf x=(x_1,\dots,x_K)$ sayım vektörünün olasılık kütle fonksiyonu şöyledir:

<!--en:c66d664d-->
Binom dağılımında olduğu gibi baştaki multinom katsayısı, $n$ çekilişin $\mathbf x$ sayımlarını veren dizilişlerinin sayısını sayar; çarpım ise tek bir belirli dizilişin olasılığını verir. $K=2$ için katsayı $\binom{n}{x_1}$ ifadesine indirgenir ve binom dağılımını geri kazanırız ($13!/(9!\,4!)=715$). Tek bir $k$ sınıfına ayrı olarak bakıldığında her çekiliş ya $k$ sınıfına düşer ya da düşmez; dolayısıyla $\mathbb{E}[x_k]=np_k$ ve $\textrm{Var}(x_k)=np_k(1-p_k)$ olmak üzere $x_k\sim\mathrm{Binomial}(n,p_k)$ elde edilir. Tüm sınıflar birlikte ele alındığında sayım vektörünün ortalaması $n\mathbf p$, kovaryans matrisi ise Alıştırma :exref:`ex_mdl-distributions-multinomial-covariance` içinde türetilen $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$ matrisidir. Köşegen dışı her elemanın negatif olduğuna dikkat edin: toplam çekiliş sayısı $n$ sabit olduğundan bir sınıftaki fazladan sayımlar diğerlerinin pahasına gerçekleşmek zorundadır. $n=1$ olduğunda sayım vektörü, tek bir kategorik çekilişin one-hot kodlamasından ibarettir.

<!--en:f155a755-->
Örnek logitlerimiz için softmax olasılıklarını hesaplayalım ve ampirik frekansları kontrol etmek üzere elde edilen kategorik dağılımdan $10{,}000$ örnek çekelim.

<!--en:e54bf8b7-->
Ampirik frekanslar yaklaşık bir yüzde puanı hata payı içinde $\mathbf p$ ile eşleşir.

<!--en:3369f693-->
## Sürekli Dağılımlar

<!--en:6b46beb6-->
Sürekli bir rastgele değişken, $\int p(x)\,dx=1$ koşulunu sağlayan $p(x)\ge0$ olasılık yoğunluk fonksiyonu ile betimlenir. :numref:`sec_mdl-random_variables` içinde olduğu gibi olasılıklar yoğunluk eğrisinin altındaki alanlar, beklentiler ve varyanslar ise integrallerdir. Poisson süreci onu bize şimdiden sunduğu için işe üstel dağılımla başlıyoruz.

<!--en:339bd65f-->
### Üstel

<!--en:bddaf459-->
Web sunucumuza geri dönelim. Poisson dağılımı bir dakikada kaç istek geldiğini verir. Zaman aşımı ayarlayan bir mühendis ise aynı trafik akışı hakkında yakından ilişkili bir soru sorar: bir sonraki istek gelene kadar ne kadar bekleyeceğiz?

<!--en:141a480d-->
Dikkat çekici biçimde bu iki soru ortak bir yanıtı paylaşır. Bir sonraki istek için bir dakikadan fazla beklemek, o dakika boyunca sıfır istek gözlemlemekle bire bir aynı olaydır; dolayısıyla $P(\text{wait}>1)=P(N=0)=e^{-4}\approx0.018$, yani daha önce hesapladığımız Poisson olasılığıdır. :numref:`fig_mdl-prob-poisson-timeline` her iki dağılımın tek bir olay akışını nasıl betimlediğini gösterir.

<!--en:d04011d2-->
![Dakikada ortalama dört hızıyla gelen tek bir istek akışına iki farklı bakış. (a) Üç dakika boyunca olay zamanları: birim pencereler $N = 4$, $2$ ve $5$ istek içerirken $T_1$, $T_2$ ve $T_3$ ilk üç bekleme süresidir. (b) Bir dakikadaki istek sayısı Poisson$(4)$ dağılımını izler; dolayısıyla sessiz bir dakikanın olasılığı $e^{-4}\approx0.018$ olur. (c) Bir bekleme süresinin $t$ dakikayı aşma olasılığı $e^{-4t}$ olup logaritmik eksende bir doğrudur; bir dakikadan uzun beklemek ile sessiz bir dakika görmek aynı olaydır.](../img/mdl-prob-poisson-timeline.svg)

<!--en:7944805a-->
Bire bir aynı akıl yürütme her $t\ge0$ süresi için geçerlidir. $\lambda$ hızlı bir Poisson sürecinde $0$ anından ilk olaya kadar geçen $T$ bekleme süresi, ancak ve ancak $[0,t]$ aralığı sıfır olay içeriyorsa $t$ değerini aşar. $[0,t]$ aralığındaki sayım $\mathrm{Poisson}(\lambda t)$ dağılımını izlediğinden şunu elde ederiz:

<!--en:8d6f9c1f-->
Böylece birikimli dağılım fonksiyonu $F(t)=1-e^{-\lambda t}$ olur ve türevini almak $\lambda>0$ hızlı *üstel* dağılımın yoğunluğunu verir:

<!--en:38bd3834-->
Başka bir deyişle yoğunluk, boş bir pencere olasılığının hangi hızla azaldığını ölçer. Bir Poisson sürecinin herhangi bir gelişten sonraki gelecek dilimleri yepyeni bağımsız denemeler olduğundan, her olaydan sonraki bekleme süresi aynı dağılıma sahiptir: ardışık gelişler arasındaki boşluklar bağımsız $\mathrm{Exp}(\lambda)$ rastgele değişkenleridir.

<!--en:7aca24db-->
**Ortalama ve varyans.** İki hızlı kısmi integrasyon momentleri verir. $\int_0^\infty u\,e^{-u}\,du=[-ue^{-u}]_0^\infty+\int_0^\infty e^{-u}\,du=1$ ve $\int_0^\infty u^2e^{-u}\,du=[-u^2e^{-u}]_0^\infty+2\int_0^\infty u\,e^{-u}\,du=2$ eşitliklerini kullanarak $u=\lambda t$ değişken değiştirmesiyle şunları elde ederiz:

<!--en:633c9d9a-->
Sezginin gerektirdiği üzere daha yüksek geliş hızı daha kısa beklemeler demektir. Dakikada dört istek hızında ortalama bekleme $\tfrac14$ dakika, yani 15 saniyedir. Medyan $m$, $F(m)=\tfrac12$ denklemini çözerek $m=\log2/\lambda\approx10.4$ saniye verir: ortalama 15 saniye olsa da tüm beklemelerin yarısı yaklaşık 10 saniyeden kısa sürer. Yoğunluk $t=0$ noktasında tepe yapıp uzun bir sağ kuyrukla sönümlendiği için ortalama, medyanın belirgin biçimde üzerine çekilir.

<!--en:d12c6d2a-->
**Belleksizlik.** Hiçbir istek görmeden şimdiden $s$ dakika beklediğinizi varsayalım. En az $t$ dakika daha beklemek zorunda kalma olasılığınız nedir?

<!--en:aa7da7dc-->
Halihazırda bekleyerek geçirdiğiniz süre, kalan bekleme süresi hakkında size hiçbir bilgi vermez. $(0,\infty)$ üzerindeki tüm sürekli dağılımlar arasında bu *belleksiz* özelliğe sahip tek dağılım üstel dağılımdır; bunu Alıştırma :exref:`ex_mdl-distributions-memoryless-converse` kanıtlar. Belleksizlik aynı zamanda modelin uygulanabileceği sınırları da çizer. Kullanıldıkça filamanı aşınan bir ampul yaşlandıkça bir sonraki saat içinde bozulmaya daha yatkındır; dolayısıyla ömrü üstel dağılımlı değildir.

<!--en:fe468cfb-->
**Gama dağılımı.** Peki ya $k$. istek gelene kadar geçen $T_k$ süresini sorarsak? $T_k$, $k$ bağımsız üstel beklemenin toplamı olduğundan beklentinin doğrusallığı ve bağımsızlık hemen ortalamasını $k/\lambda$, varyansını ise $k/\lambda^2$ olarak verir. Yoğunluğu da doğrudan Poisson sürecinden çıkar: $k$. gelişin $t$ anından sonra gerçekleşmesi, ancak ve ancak $[0,t]$ aralığında en fazla $k-1$ olay gerçekleşmesiyle mümkündür; dolayısıyla

<!--en:f9766818-->
$j$. terimin $t$ değişkenine göre türevini aldığımızda çarpım kuralı $-\lambda e^{-\lambda t}\frac{(\lambda t)^j}{j!}+\lambda e^{-\lambda t}\frac{(\lambda t)^{j-1}}{(j-1)!}$ ifadesini üretir. İkinci parçanın bir önceki terimin ilk parçasını nasıl götürdüğüne dikkat edin. Tüm toplam teleskopik olarak sadeleşir ve geriye yalnızca son ($j=k-1$) terimin ilk parçası kalır:

<!--en:0826f835-->
$k=1$ için üstel yoğunluğu geri kazanırız. Bu aileyi tam sayı $k$ değerlerinin ötesine taşımak için $(k-1)!$ yerine $z>0$ için $\Gamma(z)=\int_0^\infty u^{z-1}e^{-u}\,du$ *Gama fonksiyonunu* koyarız. Kısmi integrasyon $\Gamma(z+1)=z\,\Gamma(z)$ olduğunu gösterir ve $\Gamma(1)=1$ olduğundan negatif olmayan her $n$ tam sayısı için $\Gamma(n+1)=n!$ sağlanır. Bu, $\alpha>0$ biçim ve $\beta>0$ hız parametreli *Gama dağılımını* tanımlar:

<!--en:e67e4696-->
$u=\beta t$ koymak $p(t)$ integralini $\Gamma(\alpha)/\Gamma(\alpha)=1$ değerine indirger ve aynı değişken değiştirmesi $\mathbb{E}[T]=\Gamma(\alpha+1)/(\beta\,\Gamma(\alpha))=\alpha/\beta$ ile $\textrm{Var}(T)=\alpha/\beta^2$ sonuçlarını verir. $\alpha=k$ ve $\beta=\lambda$ olduğunda bunlar $k$. bekleme süresinin momentleriyle eşleşir. Web sunucumuzda 4. istek ortalama $1$ dakika sonra $0.5$ dakikalık standart sapmayla gelir ve $P(T_4>1)=P(N(1)\le3)\approx0.43$ olur: ortalama dört olmasına karşın dakikaların %43'ünde dörtten az istek gelir.

<!--en:03edf881-->
**Örnekleme.** :numref:`sec_mdl-random_variables` içinden, ters dönüşüm yönteminin tersinir bir $F$ birikimli dağılım fonksiyonuna sahip herhangi bir sürekli dağılımdan örnek üretmek için tekdüze bir $U$ çekilişini $X=F^{-1}(U)$ hesabı ile dönüştürdüğünü hatırlayın. Üstel dağılım için $F^{-1}(q)=-\log(1-q)/\lambda$ olduğundan $T=-\log(1-U)/\lambda$ yazılır. $1-U$ ve $U$ aynı dağılıma sahip olsa da uygulamada $1-U$ yazmak önemlidir: rastgele sayı üreteçleri $[0,1)$ aralığında değer döndürür; burada $U=0$ gerçekleşebilir ve $-\log U$ sonsuza taşardı.

<!--en:e6984394-->
Poisson süreci ile üstel dağılım arasındaki bağlantımız su geçirmezse inşayı tersten çalıştırabilmeliyiz: bağımsız üstel boşluklar üretip bunları biriktirerek geliş zamanlarına dönüştürebilmeli ve dakika başına Poisson sayımlarını geri elde edebilmeliyiz. Bunu $4$ hızında $60{,}000$ boşlukla sınayalım ve ilk $10{,}000$ dakikayı inceleyelim.

<!--en:996cf679-->
Benzetimi yapılan sayımların ortalaması ve varyansı gerçekten de $4$'e yakındır. Hem sessiz dakikaların oranı hem de bir dakikadan uzun beklemelerin oranı tam $e^{-4}$ civarında yer alır; en fazla üç istek içeren dakikaların oranı ise $P(T_4>1)\approx0.43$ Gama tahminiyle eşleşir. Üstel boşluklar üretmek Poisson sayımlarını yeniden üretir.

<!--en:e561bed1-->
### Tekdüze

<!--en:6293004f-->
Bu bölümdeki her örnekleyici aynı hammaddeden başlar: $[0,1)$ aralığından tekdüze rastgele çekilen bir sayı. Herhangi bir sonlu aralığa genelleştirilen bu dağılım, sürekli tekdüze dağılımdır.

<!--en:33e14e21-->
$a<b$ olmak üzere bir $[a,b]$ aralığı üzerindeki $U(a,b)$ *tekdüze* dağılımı, integralinin bire eşit olması koşuluyla sabitlenen sabit bir yoğunluğa sahiptir:

<!--en:caa618a5-->
Eşit uzunluktaki her alt aralık aynı olasılığı, yani kendi uzunluğunun $b-a$ değerine bölümünü alır. Her iki moment de doğrudan integrasyonla bulunur. Varyans için aralığı orta noktasında merkezleyip $c=\tfrac{b-a}2$ ile $-c$ ile $c$ arasında uzanacak biçimde yazmak daha temizdir:

<!--en:c84e2989-->
Özel olarak $U(0,1)$ dağılımının ortalaması $\tfrac12$ ve varyansı $\tfrac1{12}$ iken, $U(-\sqrt3,\sqrt3)$ dağılımının varyansı $(2\sqrt3)^2/12=1$ olur. Bu formülün ayrık tekdüze dağılımın sürekli limiti olduğuna dikkat edin: aralarında $h$ mesafe bulunan eşit olasılıklı $n$ noktanın varyansı $h^2(n^2-1)/12$ olup noktalar $nh=b-a$ koşuluyla $[a,b]$ aralığını doldurdukça $(b-a)^2/12$ değerine yakınsar. Ters dönüşüm aracılığıyla $U(0,1)$, az önce üstel dağılım için yaptığımız gibi herhangi bir sürekli dağılıma dönüştürülebilir. Görsel olarak tekdüze dağılım düz bir yoğunluğa, sert kenarlara ve sıfır kuyruğa sahiptir; yani Gauss dağılımına hiç benzemez. Bu özelliği onu, aşağıda merkezi limit teoreminin tekdüze toplamlarını nasıl bir çan eğrisine dönüştürdüğünü izlerken ideal bir test örneği yapar.

<!--en:a7504b76-->
### Gauss

<!--en:3cc7b822-->
Ardışık oranımız herhangi bir binom olasılığını yüksek hassasiyetle hesaplar, ancak dağılımın bir bütün olarak neye benzediğini bize söylemez. Tepe noktasının yakınındaki biçimi için basit bir kapalı form ifadesi var mıdır? Şaşırtıcı biçimde vardır ve içinde yalnızca paranın ortalaması ile varyansı yer alır. Bu bizi olasılık ve makine öğrenmesindeki en önemli dağılıma getirir.

<!--en:9cbe033c-->
**Ortalamanın yakınında log-oran.** $q=1-p$ diyelim ve sayımı ortalamadan olan $x$ uzaklığıyla ölçelim; yani $k=np+x$ olsun. Bunu binomun ardışık oranında yerine koymak şunu verir:

<!--en:ccc7fa91-->
$x$, $\sqrt{npq}$ standart sapması mertebesinde ve $n$ büyük olduğunda hem $x/(nq)$ hem de $(x+1)/(np)$ küçüktür. Logaritma alıp $\log(1+\epsilon)\approx\epsilon$ doğrusal yaklaşıklamasını uygulamak şunu verir:

<!--en:573db108-->
burada kesirleri $\frac1{nq}+\frac1{np}=\frac{p+q}{npq}=\frac{1}{npq}$ eşitliğini kullanarak birleştirdik. Başat mertebede $\log P(X=k)$ değerinden $\log P(X=k+1)$ değerine atılan her adım, ortalamadan olan $x$ uzaklığıyla $-1/(npq)$ eğimiyle doğrusal olarak değişir. Hangi fonksiyonun adımı doğrusal olarak değişir? Bir parabolün. Gerçekten de $-x^2/(2npq)$ parabolü,

<!--en:1dcb8fb5-->
kadar değişir ($x$ değeri $1$ arttığında). Bu ifade, adil bir para için tamamen sıfırlanan ve genel durumda bile tepenin çevresindeki $\sqrt{npq}$ adım boyunca yalnızca $O(1/\sqrt n)$ kadar biriken çok küçük bir $(p-q)/(2npq)$ sabiti farkla $\log P$ adımına eşleşir. Buradan şu sonuca varırız:

<!--en:5c45b19f-->
bir $C$ sabiti için, $np$ tam sayı olsun ya da olmasın (13 atışımız için $np=6.5$), ortalamanın birkaç standart sapma yakınındaki her $k=np+x$ sayımında bu yaklaşıklama geçerlidir. Her iki tarafın üssünü aldığımızda binom dağılımının tepe noktasının yakınında ortalamada merkezlenmiş ve genişliği $\sqrt{npq}$ standart sapmasıyla belirlenen bir $e^{C}e^{-x^2/(2npq)}$ çan eğrisi biçimini aldığını görürüz. Yüksek mertebeli kalan terimleri biçimsel olmayan biçimde attığımız için bu titiz bir ispattan ziyade bir türetim taslağıdır; titiz biçimi, merkezi limit teoreminin en erken hali olan *de Moivre–Laplace teoremi*dir.

<!--en:9ec62950-->
**Normalleştirme sabiti.** $C$ sabitini belirlemek için olasılıkların toplamının bire eşit olması gerektiği gerçeğini kullanırız. Tam sayı sayımlar birbirinden $1$ aralıkla dizildiğinden tüm $k$ değerleri üzerinden çan toplamı, $e^C\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx$ integraliyle yakından yaklaşıklandırılır. Böylece her şey $I=\int_{-\infty}^\infty e^{-x^2/2}\,dx$ integralini hesaplamaya indirgenir. İlk bakışta $e^{-x^2/2}$ fonksiyonunun temel fonksiyonlar cinsinden bir ters türevi olmadığı için bu integral umutsuz görünür. Klasik yöntem bunun yerine $I^2$ değerini hesaplamaktır: düzlem üzerinde bir iki katlı integral olarak $dx\,dy=r\,dr\,d\theta$ alan elemanıyla $x=r\cos\theta$, $y=r\sin\theta$ kutupsal koordinatlarına geçmek integrandı temel bir fonksiyona dönüştürür:

<!--en:2e3a9f10-->
Dolayısıyla $I=\sqrt{2\pi}$ bulunur. Kutupsal Jacobi determinantından gelen fazladan $r$ çarpanı, $e^{-x^2/2}$ fonksiyonunun tek başına sahip olmadığı $-e^{-r^2/2}$ temel ters türevini $r\,e^{-r^2/2}$ çarpımına kazandırır. Ardından $x=\sqrt{npq}\,u$ dönüşümüyle değişken değiştirmek $\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx=\sqrt{2\pi npq}$ sonucunu verir; bu da $e^C=1/\sqrt{2\pi npq}$ değerini sabitleyerek geriye şunu bırakır:

<!--en:54780370-->
Bunu $npq=3.25$ olan ve $k=9$ değerinin $x=2.5$ değerine karşılık geldiği 13 adil atışımız üzerinde sınayalım: çan eğrisi $e^{-2.5^2/6.5}/\sqrt{2\pi\cdot3.25}\approx0.0846$ verir; bu sonuç bu kadar küçük bir $n$ için bile $0.0873$ tam değerine şaşırtıcı ölçüde yakındır. Aşağıda $n$ büyüdükçe çan yaklaşıklamasının ne kadar hızla keskinleştiğini ölçüyoruz.

<!--en:115dce97-->
$n=13$ ve $k=9$ değerlerinde çan yaklaşıklaması yalnızca yaklaşık %3 düşüktür; tepe noktasındaki bağıl hatası ise $n=13$ için $1.7\%$ iken $n=100$ için $0.25\%$ ve $n=1000$ için $0.03\%$ düzeyine gerileyerek kabaca $1/n$ gibi küçülür.

<!--en:495b5557-->
**Standart Gauss dağılımı.** Parabolik üs doğal bir yeniden ölçeklemeyi akla getirir. Standartlaştırılmış $Y^{(n)}=(X-np)/\sqrt{npq}$ sayımı her $n$ için $0$ ortalamaya ve $1$ varyansa sahiptir; olası değerleri ise birbirinden $1/\sqrt{npq}$ aralıklıdır. Bu birimlerde çan yaklaşıklamamız $y=(k-np)/\sqrt{npq}$ noktasında $P(X=k)\approx\phi(y)/\sqrt{npq}$, yani ızgara aralığıyla çarpılmış düzgün bir $\phi(y)$ yoğunluğu biçimini alır; burada

<!--en:bc197bfd-->
Bu ifade, standartlaştırılmış binomun limit dağılımı olan $\mathcal N(0,1)$ *standart Gauss* dağılımının yoğunluğudur. $I=\sqrt{2\pi}$ olduğu için integrali bire eşittir ve orijin etrafındaki simetri gereği ortalaması $0$'dır. Varyans için $u=x$ ve $dv=x\,e^{-x^2/2}\,dx$ seçimiyle kısmi integrasyon yapmak şunu verir:

<!--en:c94327ba-->
Böylece standart Gauss dağılımının varyansı $1$ olur. $Y$ değişkenini $\mu$ kadar kaydırıp $\sigma>0$ ile ölçeklemek $X=\mu+\sigma Y$ değişkenini üretir. :numref:`sec_mdl-joint-distributions` içindeki değişken değiştirme formülü uyarınca yoğunluğu $\phi((x-\mu)/\sigma)/\sigma$ olur ve bu da genel *Gauss* (veya normal) dağılımını tanımlar:

<!--en:0b1941d5-->
$X=\mu+\sigma Y$ olduğundan ortalaması $\mu$, varyansı ise $\sigma^2$ olur: $\sigma$ çanın genişliğini kontrol etmek üzere bu iki parametre doğrudan ilk iki momenttir.

<!--en:d5dab0ec-->
**Merkezi limit teoremi.** Türetimimize dönüp baktığımızda, paraların ortalaması ve varyansı dışında yazı tura atışlarına özgü şaşırtıcı derecede az ayrıntının nihai biçime girdiğini görürüz. Nitekim genel teoremin başka hiçbir şeye ihtiyacı yoktur. $X_1,X_2,\dots$ ortalaması $\mu$ ve sonlu varyansı $0<\sigma^2<\infty$ olan bağımsız ve özdeş dağılımlı rastgele değişkenler ve $S_n=\sum_{i=1}^n X_i$ olsun. O halde her $y$ gerçel sayısı için,

<!--en:38d99fba-->
Sözlü olarak ifade edersek sonlu varyanslı *herhangi* bir dağılımın çok sayıda bağımsız kopyasının standartlaştırılmış toplamı standart Gauss dağılımına yakınsar. Bernoulli toplananları için bu de Moivre–Laplace teoremidir; genel ispat için bkz. :cite:`Wasserman.2013`. Limitte tekil toplananların yalnızca ortalaması ve varyansı ayakta kalır; algılayıcı veya ölçüm gürültüsü gibi pek çok küçük bağımsız etkiden oluşan büyüklüklerin bu kadar güvenilir biçimde Gauss görünmesinin nedeni budur.

<!--en:f342f020-->
**Tekdüze değişkenlerin toplamı.** Merkezi limit teoremi çalışırken izlendiğinde daha da çarpıcıdır. Keskin kenarlı ve sıfır kuyruklu tamamen düz $U(0,1)$ dağılımından başlayalım, $n$ bağımsız çekilişi toplayalım, $n/2$ ortalaması ve $\sqrt{n/12}$ standart sapmasıyla standartlaştıralım ve ortaya çıkan histogramları $\phi$ ile karşılaştıralım.

<!--en:c7f9cecc-->
$n=1$ değerinde tekdüze dağılımın düz platosunu, $n=2$ değerinde ise keskin bir üçgeni görürüz. Daha $n=8$ olduğunda histogram Gauss çanını yakından izler ve $n=32$ değerinde iki eğri çizimin çözünürlüğünde ayırt edilemez hale gelir.

<!--en:90e00c2f-->
Buna karşılık sonlu varyans varsayımından vazgeçilemez. :numref:`sec_mdl-random_variables` içinde gördüğümüz üzere Cauchy çekilişlerinin ortalamaları kaç örneğin ortalamasını alırsak alalım asla durulmazken, $n$ standart Gauss değişkeninin ortalaması $\mathcal N(0,1/n)$ dağılımını izler ve sıfır etrafında sıkıca yoğunlaşır.

<!--en:1d98deb6-->
**Gauss gürültüsü ve karesel hata.** Bir regresyon ağı $\hat y$ tahmini yapıp gözlenen etiketi $y\sim\mathcal N(\hat y,\sigma^2)$ olarak modellediğinde $y$ değerine atadığı negatif log-olasılık $-\log p(y)=(y-\hat y)^2/(2\sigma^2)+\tfrac12\log(2\pi\sigma^2)$ olur. Pozitif bir ölçek çarpanı ve toplamsal bir sabit farkla bu ifade karesel hata kaybıdır (:numref:`subsec_normal_distribution_and_squared_loss`).

<!--en:6c4a1f43-->
### Laplace

<!--en:84a4d796-->
Karesel hata ikinci dereceden büyüdüğü için $10$ büyüklüğündeki bir artık, $1$ büyüklüğündeki bir artığa kıyasla yüz kat daha ağır cezalandırılır ve bir avuç aykırı değerin uyumu rotasından çok uzağa çekmesine yol açar. Yalnızca doğrusal büyüyen bir kayıp olan mutlak hata ise daha ağır kuyruklu bir gürültü dağılımına karşılık gelir (:numref:`subsec_linreg-loss-menu`).

<!--en:ec329098-->
Bunu inşa etmek için $P(S=1)=P(S=-1)=\tfrac12$ olan adil bir rastgele $S$ işareti ile ortalaması $b>0$ (hızı $1/b$) olan bağımsız bir $E$ üstel değişkenini alın ve $X=\mu+SE$ tanımlayın. $S=1$ olduğunda $X-\mu=E$ ile $X$ değeri $\mu$ üzerinde kalır; dolayısıyla $x>\mu$ için yoğunluk $\tfrac12\cdot\tfrac1b e^{-(x-\mu)/b}$ olur. Simetri gereği $x-\mu$ yerine $|x-\mu|$ yazıldığında aynı ifade $\mu$ altında da geçerlidir. Bu bize *Laplace* dağılımını verir:

<!--en:740a4a1a-->
Dağılımın her bir yarısı bir üstel dağılımın kütlesinin yarısını taşır. Yoğunluk $\mu$ etrafında simetriktir, orada keskin bir sivri tepe yapar ve her iki yanda üstel olarak sönümlenir.

<!--en:ccc86d24-->
**Ortalama ve varyans.** Her iki moment de doğrudan $X=\mu+SE$ eşitliğinden çıkar. Bağımsızlık gereği $\mathbb{E}[SE]=\mathbb{E}[S]\,\mathbb{E}[E]=0$ olduğundan $\mathbb{E}[X]=\mu$ bulunur. Ayrıca her zaman $S^2=1$ sağlandığından varyans doğrudan üstel dağılımın $\lambda=1/b$ için ikinci momenti olan $2/\lambda^2$ değerine eşittir:

<!--en:80fc47d2-->
**Laplace gürültüsü ve mutlak hata.** Bir regresyon ağı etiketi $y\sim\mathrm{Laplace}(\hat y,b)$ olarak modellerse negatif log-olasılığı $-\log p(y)=|y-\hat y|/b+\log 2b$ olur; bu da ölçekleme ve bir sabit farkla mutlak hatadır. Model ağırlıkları üzerinde bir önsel olarak kullanıldığında Laplace yoğunluğu, LASSO yönteminin $\|\mathbf w\|_1$ biçimindeki $\ell_1$ cezasını verir :cite:`Tibshirani.1996`. Üstelik $x_1,\dots,x_m$ verisine bir $\mu$ konum parametresi uydururken Laplace olasılığını maksimize etmek $\sum_i|x_i-\mu|$ toplamını en aza indirir; bu minimuma örneklem medyanında ulaşılır. Tek bir bozuk nokta örneklem ortalamasını keyfi ölçüde uzağa sürükleyebilirken medyanı en fazla bir sıra kaydırır.

<!--en:7a17b1b5-->
**Kuyruklar.** :numref:`fig_mdl-prob-continuous-pdfs`, aynı varyansa sahip olacak biçimde ölçeklenmiş tekdüze, Gauss ve Laplace yoğunluklarını karşılaştırır. Eşleştirilmiş $\sigma^2=2b^2$ varyansında bir Laplace değişkeninin merkezinden üç standart sapmadan daha uzağa düşme olasılığı $P(|X-\mu|>3\sigma)=e^{-3\sigma/b}=e^{-3\sqrt2}\approx0.014$ iken Gauss için bu değer $0.0027$ düzeyindedir: yani yaklaşık beş kat daha fazla kuyruk kütlesi taşır.

<!--en:129b7ccf-->
![Birim varyanslı üç yoğunluk: $[-\sqrt{3},\sqrt{3}]$ üzerinde tekdüze dağılım, standart Gauss ve $b=1/\sqrt{2}$ parametreli Laplace. (a) Doğrusal ölçekte yoğunluklar. (b) Logaritmik ölçekte aynı yoğunluklar; burada Gauss bir parabol, Laplace iki doğru parçası ve tekdüze dağılım $\pm\sqrt{3}$ uçlarında sonlanan düz bir platodur. Üç standart sapmanın ötesinde Laplace, Gauss dağılımının yaklaşık beş katı kuyruk olasılığı taşır.](../img/mdl-prob-continuous-pdfs.svg)

<!--en:708bcbc5-->
Laplace dağılımını kendi inşasından (rastgele bir işaret çarpı bir üstel değişken) örnekleyerek ve çekilişlerin üç standart sapmayı ne sıklıkla aştığını sayarak bu kuyruk karşılaştırmasını doğrudan doğrulayalım.

<!--en:09370717-->
Her iki örneklem varyansı da tam $2$ civarına yerleşirken, üç standart sapmanın ötesindeki kuyruk oranları $0.014$ ve $0.003$ yakınında çıkar.

<!--en:bfa39425-->
## Çok Değişkenli Gauss Dağılımı

<!--en:33e12480-->
Derin öğrenmede rastgele büyüklükler nadiren skalerdir: görüntü gürültüsü, üretici bir modeldeki gizil gösterimler ve bir girdi yığını boyunca yapılan tahminlerin tümü koordinatları birbiriyle etkileşen vektörlerdir. Çok değişkenli Gauss dağılımı, önem verdiğimiz hemen her işlem altında analitik olarak izlenebilir kalan korelasyonlu vektörler üzerindeki tek dağılımdır. Ortak örneğimiz olarak her birinin varyansı $2$ ve kovaryansı $1$ olan bir koordinat çiftini ele alalım:

<!--en:b03c987a-->
### Eşyükselti Eğrileri ve Özvektörler

<!--en:8bfba234-->
$\mathbb R^d$ üzerindeki $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ *çok değişkenli Gauss dağılımı*, bir $\boldsymbol\mu$ ortalama vektörü ile simetrik ve pozitif tanımlı bir $\boldsymbol\Sigma$ kovaryans matrisiyle parametrelendirilir. Yoğunluğu şöyledir:

<!--en:407dc20e-->
burada $|\boldsymbol\Sigma|$, $\boldsymbol\Sigma$ matrisinin determinantını gösterir. $d=1$ olduğunda bu ifade :eqref:`eq_mdl-gaussian_pdf` ile verilen yoğunluğa indirgenir. $\mathbf x$ yoğunluğa yalnızca üsteki karesel form aracılığıyla girdiğinden, bu karesel formun sabit olduğu düzey kümeleri üzerinde yoğunluk da sabittir. Peki bu eşyükselti eğrilerinin geometrisi nasıldır?

<!--en:38b5c1ec-->
**Ortak örneğin elle hesabı.** $\boldsymbol\mu=\mathbf 0$ alın ve koordinat eksenlerini $45^\circ$ döndürerek $u=(x_1+x_2)/\sqrt2$ ve $w=(x_1-x_2)/\sqrt2$ toplam ve fark koordinatlarına geçin. Bunların varyansları ve kovaryansı doğrudan $\boldsymbol\Sigma$ matrisinin elemanlarından çıkar:

<!--en:0f5e8c9f-->
Bu döndürülmüş koordinatlarda kovaryans matrisi köşegendir. Yeni eksenler, $\gamma_1=3$ ve $\gamma_2=1$ özdeğerlerine sahip $\boldsymbol\Sigma$ özvektörleri olan $\mathbf v_1=(1,1)/\sqrt2$ ve $\mathbf v_2=(1,-1)/\sqrt2$ vektörlerinden ibarettir (gerçekten de $\boldsymbol\Sigma\mathbf v_1=(3,3)/\sqrt2=3\mathbf v_1$ olur).

<!--en:be61d7e7-->
**Genel durum.** Spektral teorem uyarınca her simetrik matris, $\mathbf V^\top\mathbf V=\mathbf I$ olmak üzere $\boldsymbol\Sigma=\mathbf V\operatorname{diag}(\gamma_1,\dots,\gamma_d)\mathbf V^\top$ biçiminde özvektörlerden oluşan bir ortonormal baz kabul eder; pozitif tanımlılık ise her özdeğerin $\gamma_i>0$ koşulunu sağlamasını güvence altına alır. $\mathbf u=\mathbf V^\top(\mathbf x-\boldsymbol\mu)$ öz-koordinatlarına geçmek karesel formu basit bir ağırlıklı kareler toplamına dönüştürür:

<!--en:1b62ed1d-->
Bu toplamın $r^2$ değerine eşit olduğu düzey kümesi, $\mathbf v_i$ özvektörleriyle hizalanmış ve yarı eksen uzunlukları $r\sqrt{\gamma_i}$ olan bir elipsoiddir. Dolayısıyla herhangi bir çok değişkenli Gauss dağılımının eşyükselti yüzeyleri, asal eksenleri $\boldsymbol\Sigma$ özvektörleri olan ve $\sqrt{\gamma_i}$ standart sapmalarıyla orantılı biçimde gerilmiş elipsoidlerdir. Ortak örneğimizde bunlar, eksen oranı $\sqrt3:1$ olan ve $45^\circ$ eğik duran elipslerdir (:numref:`fig_mdl-prob-mvn-contours`, sol). $|\boldsymbol\Sigma|=\prod_i\gamma_i$ olduğundan yoğunluk da $\mathbf u$ koordinatlarında $d$ adet tek boyutlu Gauss yoğunluğunun çarpımına ayrılır: özvektör doğrultuları boyunca koordinatlar $\gamma_i$ varyanslarıyla birbirinden bağımsızdır. $\boldsymbol\Sigma=\sigma^2\mathbf I$ özel durumunda eşyükselti yüzeyleri kürelerdir ve özgün koordinatlar halihazırda bağımsızdır.

<!--en:a32775dc-->
![Satırları $(2, 1)$ ve $(1, 2)$ olan $\boldsymbol{\Sigma}$ kovaryanslı ortak iki değişkenli Gauss örneği. (a) 400 örnek ve üsteki karesel formun $1$, $4$ ve $9$ değerlerine eşit olduğu üç eşyoğunluk eğrisi. Elips eksenleri, yarı uzunlukları $\sqrt{\gamma_1} = \sqrt{3}$ ve $\sqrt{\gamma_2} = 1$ ile orantılı olarak $\boldsymbol{\Sigma}$ özvektörleri boyunca uzanır; $\mathbf{v}_1$ ve $\mathbf{v}_2$ okları ortadaki eğriye ulaşır. (b) $x_2 = 2$ gözlemi yoğunluğu kesikli doğru boyunca keserek $x_1$ için $\mathcal{N}(1, \frac{3}{2})$ koşullu yoğunluğunu verir. Tüm kesitler boyunca koşullu ortalamalar $x_1 = x_2/2$ doğrusu üzerinde yer alır ve koşullu varyans $3/2$ değerinde sabit kalır.](../img/mdl-prob-mvn-contours.svg)

<!--en:42d5e5ab-->
Önemli bir uyarıyı erkenden vurgulamakta yarar vardır. Yüksek boyutlarda, ortalamanın yakınında yoğunlaşmış çan eğrisine dayalı düşük boyutlu sezgimiz yanıltıcı olabilir: $\mathbb R^d$ içindeki standart bir Gauss vektörünün normu neredeyse her zaman $\sqrt d$ yakınındadır ve bağımsız iki çekiliş neredeyse diktir. Her iki gerçeği de :numref:`sec_mdl-concentration-generalization` içinde kanıtlıyoruz.

<!--en:1913697b-->
### Doğrusal Dönüşümler ve Örnekleme

<!--en:8502b00e-->
Uygulamada koordinatları karıştırarak veya bir alt uzaya izdüşüm alarak mevcut Gauss vektörlerinden düzenli olarak yeni Gauss vektörleri üretiriz. Her iki işlem de doğrusal dönüşümdür ve Gauss dağılımlarının bu kadar kullanışlı olmasının başlıca bir nedeni doğrusal dönüşümlerin Gauss özelliğini korumasıdır. Bunu önce örnekleme için yeterli olan tersinir kare matrisler için kanıtlıyoruz; bir Gauss vektörünün herhangi bir alt vektörünün de yine Gauss olduğunu gösterdikten sonra bir sonraki alt bölümde dikdörtgen izdüşümler kendiliğinden gelecektir.

<!--en:6e87cd8e-->
**Önerme (tersinir doğrusal dönüşümler).** $\mathbb R^d$ içinde $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$, $\mathbf A$ tersinir bir $d\times d$ matris ve $\mathbf b\in\mathbb R^d$ olsun. O halde

<!--en:b647e172-->
**İspat.** Beklentinin doğrusallığı gereği belirtilen ortalama ve kovaryans, sonlu ikinci momentlere sahip her dağılım için geçerlidir: $\mathbb{E}[(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)^\top]$ ifadesi $\mathbf A\,\mathbb{E}[(\mathbf x-\boldsymbol\mu)(\mathbf x-\boldsymbol\mu)^\top]\,\mathbf A^\top
=\mathbf A\boldsymbol\Sigma\mathbf A^\top$ değerine eşittir. Geriye yalnızca dönüştürülmüş yoğunluğun Gauss olduğunu doğrulamak kalır. :numref:`sec_mdl-joint-distributions` içindeki değişken değiştirme formülü uyarınca $\mathbf y=\mathbf A\mathbf x+\mathbf b$ vektörünün yoğunluğu $p_{\mathbf y}(\mathbf y)=p_{\mathbf x}(\mathbf A^{-1}(\mathbf y-\mathbf b))/|\det\mathbf A|$ olur. $\mathbf c=\mathbf y-\mathbf A\boldsymbol\mu-\mathbf b$ tanımıyla üs $-\tfrac12\mathbf c^\top\mathbf A^{-\top}\boldsymbol\Sigma^{-1}\mathbf A^{-1}\mathbf c
=-\tfrac12\mathbf c^\top(\mathbf A\boldsymbol\Sigma\mathbf A^\top)^{-1}\mathbf c$ biçiminde yeniden yazılırken, normalleştirme çarpanı $|\det\mathbf A|\,|\boldsymbol\Sigma|^{1/2}=|\mathbf A\boldsymbol\Sigma\mathbf A^\top|^{1/2}$ eşitliğini sağlar. Böylece $p_{\mathbf y}$, iddia edilen ortalama ve kovaryansa sahip Gauss yoğunluğudur. $\blacksquare$

<!--en:15c0f788-->
Burada tersinirlik zorunludur. Eğer $\mathbf A=\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$ seçilirse iki çıktı koordinatı her zaman birbirinin aynı olur ve $\mathbf A\boldsymbol\Sigma\mathbf A^\top=\left(\begin{smallmatrix}6&6\\6&6\end{smallmatrix}\right)$ matrisi tekil çıkar. Ortaya çıkan rastgele vektör bütünüyle $y_1=y_2$ doğrusu üzerinde yaşar ve düzlemde iki boyutlu bir yoğunluğu yoktur.

<!--en:886ec9f6-->
**Matris çarpanıyla örnekleme.** Rastgele sayı üretecimiz yalnızca bağımsız standart normal değişkenler üretirken $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ dağılımından nasıl örnek çekeriz? $d$ bağımsız çekilişi, bileşik yoğunluğu $\phi$ yoğunluğunun $d$ kopyasının çarpımı olan $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ vektöründe bir araya getirin. $\mathbf L\mathbf L^\top=\boldsymbol\Sigma$ eşitliğini sağlayan herhangi bir $\mathbf L$ kare matrisi için $\mathbf L$ zorunlu olarak tersinirdir ($\boldsymbol\Sigma$ pozitif tanımlı olduğundan) ve önermemiz $\mathbf x=\boldsymbol\mu+\mathbf L\mathbf z$ vektörünün $\boldsymbol\mu$ ortalamalı ve $\mathbf L\,\mathbf I\,\mathbf L^\top=\boldsymbol\Sigma$ kovaryanslı bir Gauss vektörü olmasını güvence altına alır.

<!--en:5a35df12-->
Kısacası bir matris çarpanıyla çarpmak bağımsız gürültüyü korelasyonlu gürültüye dönüştürür. Sabit bir $\mathbf z$ çekilişi için $\mathbf x$, $\boldsymbol\mu$ ve $\mathbf L$ parametrelerinin düzgün ve türevlenebilir bir fonksiyonu olduğundan, aynı inşa varyasyonel otokodlayıcıların stokastik katmanlar üzerinden geri yayılım yapmasını sağlayan *yeniden parametrelendirme hilesidir* (:numref:`subsec_mdl-stochastic-gradient-estimators`). Hesaplanması en hızlı çarpan *Cholesky çarpanıdır*: her simetrik pozitif tanımlı matris, $\mathbf L$ köşegen elemanları pozitif bir alt üçgensel matris olmak üzere biricik bir $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ ayrışımı kabul eder. Ortak örneğimizde $\mathbf L\mathbf L^\top$ elemanlarını $\boldsymbol\Sigma$ ile tek tek eşleştirmek önce $L_{11}=\sqrt2$, ardından $L_{21}=\Sigma_{21}/L_{11}=1/\sqrt2$ ve son olarak $L_{22}=\sqrt{\Sigma_{22}-L_{21}^2}=\sqrt{3/2}$ verir; gerçekten de $L_{21}^2+L_{22}^2=\tfrac12+\tfrac32=2$ sağlanır.

<!--en:dd2f97a5-->
$\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\dots,\sqrt{\gamma_d})$ öz-çarpanı gibi herhangi bir başka karekök çarpan da aynı derecede iyi çalışır. Alıştırma :exref:`ex_mdl-distributions-two-factors` içinde gösterildiği üzere aynı $\boldsymbol\Sigma$ matrisinin herhangi iki çarpanı yalnızca bir dik matris farkıyla ayrılır. Uygulamada kütüphane örnekleyicileri farklılık gösterir: pek çoğu Cholesky çarpanını kullanırken, NumPy kütüphanesindeki `multivariate_normal` fonksiyonu varsayılan olarak tekil değer ayrışımından elde edilen bir çarpanı kullanır.

<!--en:a358c28c-->
Bir kütüphane örnekleyicisini çağırmak yerine düzeneği çalışırken görebilmek için Cholesky tarifini doğrudan gerçekleştirelim ve hem örneklem kovaryansını hem de özdeğerlerini doğrulayalım.

<!--en:d232ac58-->
Cholesky çarpanı elle yaptığımız hesapla eşleşir, ampirik kovaryans yaklaşık $0.01$ hata payı içinde $\boldsymbol\Sigma$ ile uyuşur ve özdeğerleri $1$ ile $3$ yakınında yer alır.

<!--en:7ebbadcc-->
### Koşullama

<!--en:b71a714d-->
Çoğu zaman bir Gauss vektörünün bazı koordinatlarını gözlemler ve geri kalanını çıkarmak isteriz. Ortak örneğimizde $x_2=2$ gözlemlersek $x_1$ değerinin nerede yer almasını beklemeliyiz? Vektörü $\mathbf x=(\mathbf x_1,\mathbf x_2)$ biçiminde iki bloğa bölün ve ortalaması ile kovaryansını da uyumlu biçimde bloklara ayırın:

<!--en:3cb47ec4-->
Gauss koşullamasının ardındaki fikir geometrik ve berraktır: $\mathbf x_1$ vektöründen, $\mathbf x_2$ değerine dayalı doğrusal $\mathbf x_1$ tahminini çıkarın. Geriye $\mathbf x_2$ hakkında sıfır bilgi taşıyan bir artık kalır.

<!--en:3d445012-->
**Önerme (artık ve marjinal dağılım).** $\mathbf B=\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}$ olsun. O halde $\mathbf r=\mathbf x_1-\mathbf B\mathbf x_2$ artığı $\mathbf x_2$ bloğundan bağımsızdır ve ikinci bloğun marjinal dağılımı $\mathbf x_2\sim\mathcal N(\boldsymbol\mu_2,\boldsymbol\Sigma_{22})$ olur.

<!--en:ff0701ca-->
**İspat.** $\boldsymbol\Sigma_{22}$ pozitif tanımlı bir matrisin asal köşegen bloğu olduğundan kendisi de pozitif tanımlıdır ve dolayısıyla tersinirdir. İnşası gereği artık ile $\mathbf x_2$ ilişkisizdir: $\textrm{Cov}(\mathbf r,\mathbf x_2)=\boldsymbol\Sigma_{12}-\mathbf B\boldsymbol\Sigma_{22}=\mathbf 0$. $\mathbf x\mapsto(\mathbf r,\mathbf x_2)$ doğrusal dönüşümü, determinantı $1$ olan $\left(\begin{smallmatrix}\mathbf I&-\mathbf B\\\mathbf 0&\mathbf I\end{smallmatrix}\right)$ kare blok matrisine karşılık gelir; dolayısıyla tersinir doğrusal dönüşümler önermemiz uyarınca $(\mathbf r,\mathbf x_2)$ bileşik olarak Gauss dağılımlıdır. Köşegen dışı kovaryans blokları sıfırlandığından ($\textrm{Cov}(\mathbf r,\mathbf x_2)=\mathbf 0$), kovaryans matrisi blok köşegendir. Sonuç olarak ters kovaryans da blok köşegendir, üsteki karesel form temiz biçimde $\mathbf r$ cinsinden bir fonksiyon ile $\mathbf x_2$ cinsinden bir fonksiyonun toplamına ayrılır ve determinant iki blok determinantının çarpımına çarpanlarına ayrılır. Böylece bileşik yoğunluk, $\mathbf r$ cinsinden bir Gauss yoğunluğu çarpı $\mathbf x_2$ cinsinden bir Gauss yoğunluğu biçiminde çarpanlarına ayrılır: iki blok birbirinden bağımsızdır ve $\mathbf x_2$, $\boldsymbol\mu_2$ ortalaması ile $\boldsymbol\Sigma_{22}$ kovaryansına sahiptir. $\blacksquare$

<!--en:076fa17e-->
Tüm ispat, artığı $\mathbf x_2$ ile ilişkisiz kılacak $\mathbf B$ matrisini seçmeye dayanır. Ek bir kazanç olarak ikinci iddia, bir Gauss vektörünün herhangi bir marjinal alt vektörünün de yine Gauss olduğunu kanıtlar (ilk blok için tersinir bir doğrusal dönüşüm olan blok sırasını değiştirmek yeterlidir). Bu da daha önce ertelediğimiz dikdörtgen doğrusal dönüşümleri anında çözüme kavuşturur.

<!--en:03dcaa03-->
**Sonuç (yatay matrisler).** $\mathbf A$, $m\le d$ tam satır kerteli bir $m\times d$ matris ve $\mathbf b\in\mathbb R^m$ ise $\mathbf A\mathbf x+\mathbf b\sim\mathcal N(\mathbf A\boldsymbol\mu+\mathbf b,\mathbf A\boldsymbol\Sigma\mathbf A^\top)$ olur. Gerçekten de $\mathbf A$ matrisine $d-m$ ek satır ekleyerek tersinir bir $d\times d$ matris oluşturabiliriz; bu matris altındaki $\mathbf x$ görüntüsü Gauss dağılımlıdır ve $\mathbf A\mathbf x+\mathbf b$ o görüntünün ilk bloğundan ibarettir.

<!--en:3707674d-->
Artık $\mathbf x_2$ üzerine koşullama zahmetsizdir. $\mathbf x_1=\mathbf r+\mathbf B\mathbf x_2$ olduğu ve $\mathbf r$, $\mathbf x_2$ bloğundan bağımsız bulunduğu için $\mathbf x_2$ değerini sabitlemek, Gauss dağılımlı $\mathbf r$ değişkenini bilinen $\mathbf B\mathbf x_2$ vektörü kadar kaydırmaktan başka bir şey yapmaz. Artığın ortalaması $\boldsymbol\mu_1-\mathbf B\boldsymbol\mu_2$ ve kovaryansı $\boldsymbol\Sigma_{11}-\mathbf B\boldsymbol\Sigma_{21}-\boldsymbol\Sigma_{12}\mathbf B^\top+\mathbf B\boldsymbol\Sigma_{22}\mathbf B^\top$, yani $\boldsymbol\Sigma_{11}-\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$ olduğundan, $\mathbf x_1\mid\mathbf x_2$ aşağıdaki parametrelere sahip bir Gauss dağılımıdır:

<!--en:d0445f9f-->
:eqref:`eq_mdl-mvn_conditional` ifadesinin iki özelliği öne çıkar: koşullu ortalama gözlenen $\mathbf x_2$ bloğunun afin bir fonksiyonudur, koşullu kovaryans ise gözlenen değere hiç bağlı değildir. Ortak örneğimizde $\mathbf B=\tfrac12$ olduğundan $x_2=2$ gözlemi $\tfrac12\cdot2=1$ koşullu ortalamasını ve $2-1\cdot\tfrac12\cdot1=\tfrac32$ koşullu varyansını verir. Böylece $x_1\mid x_2=2\sim\mathcal N(1,\tfrac32)$ elde edilir ve bu sonuç :numref:`fig_mdl-prob-mvn-contours` (sağ) içinde gösterilen $x_2=2$ yatay kesitiyle eşleşir.

<!--en:9e0349ad-->
$\mathbf B$ matrisinin $\mathbf x_2$ üzerinden $\mathbf x_1$ tahmini yapan doğrusal regresyon matrisi olduğuna, yani çıkarıldığında sıfır korelasyon bırakan $\mathbf x_2$ katına eşit olduğuna dikkat edin. Çok değişkenli bir Gauss dağılımında koşullu beklenti, doğrudan kovaryans matrisinden okunan doğrusal regresyonun *ta kendisidir*. Öte yandan doğrusal cebirde $\boldsymbol\Sigma_{22}$ bloğunun *Schur tümleyeni* olarak bilinen koşullu kovaryans (:numref:`subsec_mdl-block-matrices`), çıkarılan $\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$ terimi pozitif yarı tanımlı olduğu için hiçbir zaman $\boldsymbol\Sigma_{11}$ matrisini aşmaz. $x_2$ değerini gözlemlemek $x_1$ hakkındaki belirsizliğimizi $2$ varyansından $\tfrac32$ değerine daraltır. $\mathbf x_2$ bilinmeyen bir fonksiyonun gözlenen değerlerini, $\mathbf x_1$ ise yeni test girdilerindeki değerlerini temsil ettiğinde bu formül Gauss süreci regresyonuna dönüşür (:numref:`chap_gp`).

<!--en:84a0008c-->
Dikkatli bir okur sıfır kovaryansın genel olarak bağımsızlık gerektirmediğine itiraz edebilir. Bu doğrudur ve ispatımız daha güçlü bir şeye dayandı: $(\mathbf r,\mathbf x_2)$ çiftinin *bileşik olarak* Gauss olmasına. Bileşik Gauss özelliği olmadan bu sonuç çöker. Örneğin $Z\sim\mathcal N(0,1)$ ve $S$ bağımsız adil bir rastgele işaret olsun. Bu durumda $SZ$ de marjinal olarak $\mathcal N(0,1)$ dağılımlıdır ve $\textrm{Cov}(SZ,Z)=\mathbb{E}[S]\,\mathbb{E}[Z^2]=0$ sağlar; buna karşın $|SZ|=|Z|$ olduğundan iki değişken birbirine güçlü biçimde bağımlıdır.

<!--en:11eb9907-->
Gauss koşullamasını hiçbir matris formülü kullanmadan doğrudan Cholesky örneklerimiz üzerinde de kontrol edebiliriz: yalnızca $x_2$ koordinatı $2$ değerinin $0.05$ komşuluğuna düşen örnekleri tutun, bunların $x_1$ değerlerinin dağılımını inceleyin ve $r=x_1-\tfrac12x_2$ artığını sınayın.

<!--en:a57c03c8-->
Öngörüldüğü üzere artığın $x_2$ ile kovaryansı $0$ yakınında, varyansı ise $\tfrac32$ yakınındadır. Kesitin içine kabaca dört bin örnek düşer ve bunların $x_1$ değerleri $\mathcal N(1,\tfrac32)$ ile eşleşecek biçimde $1$'e yakın ortalamaya ve $\tfrac32$ değerine yakın varyansa sahiptir.

<!--en:e7515d36-->
İki doğal soru açık kalır. Birincisi, karşılaştığımız dağılımların neredeyse tamamı tek bir cebirsel şablonu paylaşır; :numref:`sec_mdl-exponential-family` kayıplarını, gradyanlarını ve eşlenik güncellemelerini birleştirmek için bu şablondan yararlanır. İkincisi, açılıştaki $715/8192$ hesabımız paranın adil olduğunu varsaymıştı; 13 atıştan bilinmeyen bir olasılığı çıkarmak ve onun hakkındaki belirsizliğimizi nicellemek ise :numref:`sec_mdl-statistics` konusudur.

<!--en:30ac03ff-->
## Özet

<!--en:ddb20b16-->
Aşağıdaki tablo bu bölümde tanıtılan dağılımları ortaya çıkış sırasıyla bir araya getirir. Kategorik ve multinom satırlarında her çekiliş, çapraz entropi kaybının sınıf etiketlerini kodlama biçimiyle uyumlu olarak bir one-hot vektörüyle temsil edilir.

<!--en:e75a183b-->
| Dağılım | PMF veya yoğunluk | Ortalama | Varyans | Model varsayımı |

<!--en:6fb87587-->
| $\mathrm{Bernoulli}(p)$ | $p^x(1-p)^{1-x}$ | $p$ | $p(1-p)$ | tek bir evet/hayır sonucu |

<!--en:7a7423dc-->
| $\mathrm{Binomial}(n,p)$ | $\binom nk p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | sabit $n$, bağımsız denemeler, tek bir $p$ |

<!--en:c7062a16-->
| $\mathrm{Poisson}(\lambda)$ | $\lambda^k e^{-\lambda}/k!$ | $\lambda$ | $\lambda$ | çok sayıda nadir bağımsız fırsat; ortalama varyansa eşittir |

<!--en:1ab0176b-->
| $\mathrm{Categorical}(\mathbf p)$ | $p_k$ | $\mathbf p$ | $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ | $K$ sonuçtan biri |

<!--en:908eb515-->
| $\mathrm{Multinomial}(n,\mathbf p)$ | :eqref:`eq_mdl-multinomial_pmf` | $n\mathbf p$ | $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$ | sabit $n$, bağımsız çekilişler |

<!--en:32999ceb-->
| $\mathrm{Unif}\{1,\dots,n\}$ | $1/n$ | $(n+1)/2$ | $(n^2-1)/12$ | eşit olasılıklı değerler |

<!--en:75b73820-->
| $\mathrm{Exp}(\lambda)$ | $\lambda e^{-\lambda t}$, $t\ge0$ | $1/\lambda$ | $1/\lambda^2$ | sabit olay hızı (yaşlanma yok) |

<!--en:31131b41-->
| $\mathrm{Gamma}(\alpha,\beta)$ | $\beta^\alpha t^{\alpha-1}e^{-\beta t}/\Gamma(\alpha)$ | $\alpha/\beta$ | $\alpha/\beta^2$ | $\alpha$. olayın zamanı (tam sayı $\alpha$) |

<!--en:0f1b0873-->
| $U(a,b)$ | $[a,b]$ üzerinde $1/(b-a)$ | $(a+b)/2$ | $(b-a)^2/12$ | eşit uzunluklu aralıklar eşit olasılıklı |

<!--en:46d836a1-->
| $\mathcal N(\mu,\sigma^2)$ | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | sonlu varyanslı pek çok küçük bağımsız etkinin toplamı |

<!--en:bb63a554-->
| $\mathrm{Laplace}(\mu,b)$ | $\frac{1}{2b}e^{-\lvert x-\mu\rvert/b}$ | $\mu$ | $2b^2$ | simetrik, üstel kuyruklar |

<!--en:b3814baf-->
| $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ | :eqref:`eq_mdl-mvn_pdf` | $\boldsymbol\mu$ | $\boldsymbol\Sigma$ | bileşik olarak Gauss dağılımlı koordinatlar |

<!--en:02c88fab-->
Diğer bazı önemli dağılımlar bu bölümün başka yerlerinde karşımıza çıkar: :numref:`sec_mdl-random_variables` içinde Cauchy, :numref:`sec_mdl-joint-distributions` içinde log-normal, :numref:`sec_mdl-exponential-family` içinde Beta ve Dirichlet ve Alıştırma :exref:`ex_mdl-distributions-gamma-poisson-mixture`, :exref:`ex_mdl-distributions-memoryless-converse` ile :exref:`ex_mdl-distributions-student-t` içinde negatif binom, geometrik ve Student $t$ dağılımları.

<!--en:a38d50f7-->
Kompakt bir dağılım ailesi çoğu makine öğrenmesi sisteminin etiketlerini ve gürültüsünü modeller ve her dağılımın negatif log-olasılığı standart bir eğitim kaybı verir. Bunların tümü toplamlar, limitler, bekleme süreleri, rastgele işaretler veya korelasyonlu vektörler aracılığıyla tek bir yazı tura atışından doğar. Bu inşalar her dağılımın ortalamasını, varyansını ve örnekleme algoritmasını yalnızca birkaç satırda verir. Merkezi limit teoremi, sonlu varyanslı pek çok küçük bağımsız etki toplandığında neden Gauss dağılımının ortaya çıktığını açıklar. Son olarak çok değişkenli Gauss dağılımları doğrusal dönüşümler ve koşullama altında kapalı kalır; bir bloğu diğerine koşullamak doğrudan doğrusal regresyona indirgenir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:8c32e9de-->
1. **Gama–Poisson karışımı.** Poisson hızının kendisi :eqref:`eq_mdl-gamma_pdf` ile verilen yoğunluğa sahip rastgele bir $\lambda\sim\mathrm{Gamma}(\alpha,\beta)$ değişkeni ve $X\mid\lambda\sim\mathrm{Poisson}(\lambda)$ olsun.
    1. $\mathbb{E}[X]$ ve $\textrm{Var}(X)$ büyüklüklerini hesaplamak için $\mathbb{E}[X]=\mathbb{E}\bigl[\mathbb{E}[X\mid\lambda]\bigr]$ toplam beklenti yasasını ve

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\lambda)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\lambda]\bigr)
       $$

       toplam varyans yasasını kullanın. Varyansı $m=\alpha/\beta$ ortalaması ve $\alpha$ biçim parametresi cinsinden yazın. $\alpha$ ve $\beta$ parametrelerinin hangi limitinde Poisson dağılımı yeniden ortaya çıkar?
    1. Gama normalleştirme sabitinin yardımıyla $\lambda$ üzerinden integral alarak $X$ değişkeninin

       $$P(X=k)=\frac{\Gamma(k+\alpha)}{k!\,\Gamma(\alpha)}\Bigl(\frac{\beta}{1+\beta}\Bigr)^{\alpha}\Bigl(\frac{1}{1+\beta}\Bigr)^{k},\qquad k=0,1,2,\dots,$$

       *negatif binom* olasılık kütle fonksiyonuna sahip olduğunu gösterin.
    1. Bir sayım veri kümesinin örneklem ortalaması $2$ ve örneklem varyansı $6$'dır. Modelin her ikisiyle de eşleşmesi için $\alpha$ ve $\beta$ seçin. Hangi adlandırılmış dağılım ortaya çıkar?
   :exlabel:`ex_mdl-distributions-gamma-poisson-mixture`

<!--en:d754c2e4-->
1. **Belleksizliğin tersi.** ● Üstel dağılım belleksizdir. Bu problem karşıt yönü kanıtlar.
    1. $X>0$, sağkalım fonksiyonu $G(t)=P(X>t)$ tüm $s,t\ge0$ için $G(s+t)=G(s)\,G(t)$ eşitliğini sağlayan sürekli bir rastgele değişken olsun. Bir $\lambda>0$ için $G(t)=e^{-\lambda t}$ olduğunu gösterin. $G(1)$ değerinden başlayın, formülü rasyonel $t$ değerlerine genişletin ve ardından $G$ fonksiyonunun artmayan olmasını kullanın. $G(1)$ neden ne $0$ ne de $1$ olabilir?
    1. $X$, $\{1,2,\dots\}$ kümesinde değer alsın ve tüm $s,t\ge0$ tam sayıları için $P(X>s+t\mid X>s)=P(X>t)$ koşulunu sağlasın. Bir $p\in(0,1]$ için $P(X>t)=(1-p)^t$ olmak üzere $X$ değişkeninin geometrik dağılımlı olduğunu gösterin.
   :exlabel:`ex_mdl-distributions-memoryless-converse`

<!--en:df3f37e2-->
1. [extended] **Sözcük sayımlarının patlamalılığı.** ●● :citet:`Church.Gale.1995`, metinlerdeki sözcük sayımlarının belgeler arasında bir Poisson modelinin izin verdiğinden daha fazla değiştiğini ve negatif binom gibi Poisson karışımlarının bunlara daha iyi uyduğunu buldu. Bu bulguyu küçük ölçekte *The Time Machine* (:numref:`sec_text-sequence`) üzerinde yeniden üretin. Metni `d2l.download(d2l.DATA_URL + 'timemachine.txt')` ile indirin, `d2l.TimeMachine._preprocess` fonksiyonunun yaptığı gibi yalnızca harfleri tutun, sözcüklere ayırın ve sözcük dizisini belge rolü oynayan $L=500$ sözcüklük ardışık parçalara bölün.
    1. "the", "and", "of", "time", "traveller", "weena" ve "morlocks" sözcüklerinin her biri için her parçadaki geçiş sayısını sayın ve sayımların örneklem varyansının örneklem ortalamasına oranını hesaplayın. Bir Poisson modeli hangi oranı öngörür? Ondan en çok hangi sözcükler sapar?
    1. Her sözcüğün sayımlarına maksimum olabilirlik ile bir Poisson ve bir negatif binom modeli (Alıştırma :exref:`ex_mdl-distributions-gamma-poisson-mixture` (b) şıkkı) uydurun ve maksimize edilmiş log-olabilirlikleri karşılaştırın. Negatif binomu $m$ ortalaması ve $\alpha$ biçim parametresiyle parametrelendirin. Maksimum olabilirlik $m$ tahmini örneklem ortalaması olduğundan yalnızca $\alpha$ örneğin logaritmik bir ızgara üzerinde tek boyutlu arama gerektirir.
    1. Her sözcük için sözcüğü içermeyen parçaların ampirik oranını ve $P(X\ge2\mid X\ge1)$ ampirik *uyarlanmasını* uydurulan her iki modelin tahminleriyle karşılaştırın. Uyarlanma neyi ölçer ve bir Poisson modeli "traveller" gibi bir ad için bunu neden olduğundan düşük tahmin eder?
    1. (a) şıkkını $L\in\{100,250,500,2000\}$ parça uzunlukları için tekrarlayın. Bir parçadaki sözcük hızının, sabit biçimli bir Gama dağılımından çekilen sözcük başına hızın $L$ katı olduğunu varsayın. Varyans-ortalama oranının $L$ ile nasıl büyüdüğünü öngörmek için Alıştırma :exref:`ex_mdl-distributions-gamma-poisson-mixture` (a) şıkkını kullanın ve öngörüyü ölçümlerinizle karşılaştırın.
   :exlabel:`ex_mdl-distributions-word-burstiness`

<!--en:b7d74877-->
1. **Gama ölçek karışımı olarak Student $t$ dağılımı.** ● Kesinliği (ters varyansı) rastgele olan bir Gauss dağılımı, herhangi bir Gauss dağılımından daha ağır kuyruklara sahiptir. Sonuç, :numref:`sec_mdl-statistics` içinde küçük bir örneklemin ortalaması için kullanılan Student $t$ dağılımıdır. Bir $\nu>0$ için biçim ve hız parametrelerinin ikisi de $\nu/2$ olmak üzere :eqref:`eq_mdl-gamma_pdf` yoğunluklu $\tau\sim\mathrm{Gamma}(\nu/2,\nu/2)$ ve $X\mid\tau\sim\mathcal N(\mu,1/\tau)$ olsun.
    1. $\tau$ üzerinden integral alarak $X$ değişkeninin $\nu$ serbestlik dereceli *Student $t$ dağılımı* yoğunluğuna sahip olduğunu gösterin:

       $$p(x)=\frac{\Gamma\bigl(\frac{\nu+1}{2}\bigr)}{\sqrt{\pi\nu}\,\Gamma\bigl(\frac{\nu}{2}\bigr)}\Bigl(1+\frac{(x-\mu)^2}{\nu}\Bigr)^{-(\nu+1)/2},$$

       *İpucu:* $a,c>0$ için $\int_0^\infty\tau^{a-1}e^{-c\tau}\,d\tau=\Gamma(a)/c^a$.
    1. $p(x)$ yoğunluğunun $|x|^{-(\nu+1)}$ gibi azaldığını, dolayısıyla $\mathbb{E}|X-\mu|^k$ beklentisinin yalnızca $k<\nu$ için sonlu olduğunu gösterin. $\nu=1$ durumu :numref:`sec_mdl-random_variables` içindeki hangi dağılımdır?
    1. Toplam varyans yasası

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\tau)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\tau]\bigr).
       $$

       yardımıyla $\nu>2$ için $\textrm{Var}(X)=\nu/(\nu-2)$ olduğunu gösterin.
    1. [code] Karışım tarifini (önce $\tau$, sonra $X$) kullanarak $\nu=3$ ve $\mu=0$ için $10^5$ örnek çekin ve $|X|>3$ oranını Gauss dağılımının $0.0027$ değeriyle karşılaştırın. Ardından her biri 20 çekilişten oluşan $10^4$ örneklem ortalaması üretin ve standart sapmalarını $\sqrt{3/20}$ ile karşılaştırın.
   :exlabel:`ex_mdl-distributions-student-t`

<!--en:7be2d800-->
1. **Tek bir kovaryansın iki çarpanı.** ● $\boldsymbol\Sigma=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ olsun.
    1. $\mathbf L$ Cholesky çarpanını ve metinde bulunan özvektörler ile özdeğerlerden $\mathbf M=\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\sqrt{\gamma_2})$ öz-çarpanını elle hesaplayın. $\mathbf L\mathbf L^\top=\mathbf M\mathbf M^\top=\boldsymbol\Sigma$ olduğunu doğrulayın.
    1. $\mathbf M_1\mathbf M_1^\top=\mathbf M_2\mathbf M_2^\top$ eşitliğini sağlayan herhangi iki tersinir çarpanın $\mathbf Q$ dik matris olmak üzere $\mathbf M_2=\mathbf M_1\mathbf Q$ bağıntısını sağladığını gösterin (*ipucu:* $\mathbf Q=\mathbf M_1^{-1}\mathbf M_2$ tanımlayın). $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I)$ için $\mathbf Q\mathbf z$ vektörünün dağılımı nedir? Buradan $\boldsymbol\mu+\mathbf M_1\mathbf z$ ve $\boldsymbol\mu+\mathbf M_2\mathbf z$ vektörlerinin aynı dağılıma sahip olduğu sonucuna varın.
    1. *Beyazlatma.* $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ iken $\mathbf z=\mathbf L^{-1}(\mathbf x-\boldsymbol\mu)$ vektörünün $\mathbf I$ kovaryansına sahip olduğunu gösterin. $\mathbf L$ bilindiğinde tek bir $\mathbf x$ için $\mathbf z$ hesabının neden yaklaşık $d^2$ işlem tuttuğunu, buna karşılık $\mathbf L$ hesabının neden yaklaşık $d^3/3$ işlem gerektirdiğini açıklayın.
    1. [code] Her bir çarpanla $10{,}000$ nokta örnekleyin, her iki ampirik kovaryansı yazdırın, Cholesky örneklerini üçgensel bir sistem çözümüyle beyazlatın ve sonucun kovaryansını yazdırın.
   :exlabel:`ex_mdl-distributions-two-factors`

<!--en:a7502904-->
1. **Üst üste binme, seyreltme ve geliş sıraları.** ● Bir sunucuya hızları $\lambda_1$ ve $\lambda_2$ olan Poisson süreçleri biçimindeki iki bağımsız kaynaktan istekler ulaşıyor.
    1. Birleştirilmiş akışın $\lambda_1+\lambda_2$ hızlı bir Poisson süreci olduğunu gösterin. Dilimleme tablosunu kullanın ya da binom teoremiyle bağımsız $\mathrm{Poisson}(\lambda_1)$ ve $\mathrm{Poisson}(\lambda_2)$ sayımlarının toplamının $\mathrm{Poisson}(\lambda_1+\lambda_2)$ olduğunu gösterin.
    1. $\lambda$ hızlı bir sürecin her isteği $q$ olasılıkla bağımsız olarak günlüğe kaydediliyor. Günlüğe kaydedilen isteklerin $q\lambda$ hızlı bir Poisson süreci oluşturduğunu gösterin: istek sayısına koşullayın ve bir Poisson üzerinden bir binom toplamı alın. Dakikada $\lambda=4$ ve $q=\tfrac14$ olduğunda bir dakikada hiçbir şey kaydedilmeme olasılığı nedir?
    1. $[0,t]$ aralığına tam olarak $n$ olay düştüğü verildiğinde, bu olay zamanlarının sıralanmış $n$ bağımsız $U(0,t)$ çekilişinin dağılımına sahip olduğunu gösterin. Dilimleme tablosunu kullanın: her dilimin olay tutma olasılığı eşittir.
    1. [code] Üstel boşluklarla $1{,}000$ dakika boyunca $4$ hızlı bir sürecin benzetimini yapın, $q=\tfrac14$ ile seyreltin ve dakika başına seyreltilmiş sayımların ortalama ile varyansının $1$'e yakın olduğunu kontrol edin. Tam olarak üç olay içeren dakikalardaki olayların dakika içi konumlarını toplayın ve histogramlarının düz olduğunu doğrulayın.
   :exlabel:`ex_mdl-distributions-poisson-process`

<!--en:d9980e62-->
1. **Multinom dağılımının kovaryansı.** ● Multinom sayım vektörünü $P(Y_i=k)=p_k$ olan $n$ bağımsız one-hot vektörünün toplamı olarak $\mathbf x=\sum_{i=1}^n\mathbf e_{Y_i}$ biçiminde yazın.
    1. $\mathbb{E}[\mathbf e_Y]=\mathbf p$ ve $\textrm{Cov}(\mathbf e_Y)=\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ olduğunu, buradan da $\mathbb{E}[\mathbf x]=n\mathbf p$ ve $\textrm{Cov}(\mathbf x)=n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$ bulunduğunu gösterin. Buradan $\textrm{Var}(x_k)=np_k(1-p_k)$ ve $j\ne k$ için $\textrm{Cov}(x_j,x_k)=-np_jp_k$ ifadelerini okuyun. Neden her kovaryans negatiftir?
    1. $\textrm{Cov}(\mathbf x)\mathbf 1=\mathbf 0$ olduğunu gösterin ve bunu $\sum_kx_k=n$ kısıtıyla açıklayın.
    1. Adil bir zarın 12 atışı için $\textrm{Var}(x_k)$, $\textrm{Cov}(x_j,x_k)$ ve iki sayım arasındaki korelasyonu hesaplayın.
    1. Diğer $K-1$ sınıfı tek bir sınıfta gruplayarak tek başına $x_k$ değişkeninin $\mathrm{Binomial}(n,p_k)$ dağılımlı olduğunu gösterin.
   :exlabel:`ex_mdl-distributions-multinomial-covariance`

<!--en:8086baee-->
[Tartışmalar](https://d2l.discourse.group/t/417)

<!--en:b338af67-->
[Tartışmalar](https://d2l.discourse.group/t/1098)

<!--en:be82cb5b-->
[Tartışmalar](https://d2l.discourse.group/t/1099)

<!--en:be82cb5b-2-->
[Tartışmalar](https://d2l.discourse.group/t/1099)

<!--en:2f695721-->
Yaygın Olasılık Dağılımları: Tek Bir Yazı Tura Atışından Çok Değişkenli Gauss Dağılımına<br>**Bernoulli ve binom · Poisson ve üstel · kategorik ve softmax · Gauss ve CLT · Laplace · çok değişkenli Gauss ve koşullama**

<!--en:9b8b90e5-->
::: {.slide title="Her Eğitim Kaybı Bir Olasılık Dağılımıdır"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:be0e89da-->
- **Kayıp = negatif log-olabilirlik:** Her kestirimci ağ, hedefleri için örtük olarak bir $p(y \mid \hat{y})$ dağılımı seçer ve $-\log p(y \mid \hat{y})$ değerini en aza indirir.

<!--en:a8f5d9d7-->
- **Dört temel eşleşme:** Bernoulli $\to$ ikili çapraz entropi; Kategorik $\to$ çok sınıflı çapraz entropi; Gauss $\to$ karesel hata ($L_2$); Laplace $\to$ mutlak hata ($L_1$).

<!--en:a83a377c-->
- **Nokta tahminlerinin ötesi:** Varyansı yanlış belirlemek (örneğin patlamalı sayımlarda Poisson kullanmak) güven aralıklarını tehlikeli biçimde aşırı güvenli kılar.

<!--en:9ffb2dc0-->
::: {.slide title="Tek Bir Para Atışı Tüm Soy Ağacını Üretir"}

<!--en:fd45406e-->
[Üretici Soy Çizgisi]{.kicker}

<!--en:a7d556f8-->
- Bu bölümdeki her dağılım tek bir $\mathrm{Bernoulli}(p)$ para atışından inşa edilir:
  - **$n$ atışın sonlu toplamı:** $\mathrm{Binomial}(n, p)$.
  - **Nadir olay limiti ($n \to \infty, np \to \lambda$):** $\mathrm{Poisson}(\lambda)$.
  - **Poisson akışında bekleme süresi:** $\mathrm{Exp}(\lambda)$ ($1$. geliş) ve $\mathrm{Gamma}(k, \lambda)$ ($k$. geliş).
  - **Rastgele işaret $\times$ üstel:** $\mathrm{Laplace}(\mu, b)$.
  - **Standartlaştırılmış toplam ($n \to \infty$):** $\mathcal{N}(\mu, \sigma^2)$ (CLT) ve korelasyonlu vektör $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$.

<!--en:cba8f502-->
::: {.slide title="Ortak Örneklerimiz Üzerinde Dört Ayrık Dağılım"}

<!--en:b03fd427-->
[Ayrık Olasılık Kütle Fonksiyonları]{.kicker}

<!--en:1a809f7e-->
- Ayrık bir PMF, sayılabilir sonuçlara $\sum_k P(X = k) = 1$ koşuluyla $P(X = k) \ge 0$ kütlesi atar:
  1. **$\mathrm{Bernoulli}(9/13)$:** Ampirik para frekansıyla eşleşen tek atış ($0.692$ ve $0.308$).
  2. **$\mathrm{Binomial}(13, 1/2)$:** $13$ adil atıştaki tura sayısı; $6$ ve $7$ değerlerinde tepe yapar ($\mu = 6.5$).
  3. **$\mathrm{Poisson}(4)$:** $\lambda = 4$ hızıyla dakikadaki web sunucusu istekleri; $\{0, 1, 2, \dots\}$ üzerinde üstten sınırsızdır.
  4. **$\mathrm{Categorical}(\mathbf{p})$:** $\mathbf{z} = (2, 1, 0.1, -1)$ logitlerinden elde edilen dört sınıflı softmax dağılımı.

<!--en:cae9762b-->
::: {.slide title="Bernoulli Dağılımı: Tek Bir İkili Deneme"}

<!--en:de672da8-->
[Tekil 0/1 Sonucu]{.kicker}

<!--en:8c815701-->
- **$X^2 = X$ üzerinden momentler:** $\mathbb{E}[X] = p$ ve $\mathrm{Var}(X) = \mathbb{E}[X^2] - p^2 = p(1 - p)$.

<!--en:a3f3d9ce-->
- **Varyans parabolü:** $\mathrm{Var}(X) = p(1-p)$, $p \in \{0, 1\}$ uçlarında sıfırlanır ve adil para için ($p = 1/2$) **$1/4 = 0.25$** ile tepe yapar; $p = 9/13$ için bu değer $0.213$ olur.

<!--en:2abed7fc-->
::: {.slide title="Binom Dağılımı: n Atışta Turaları Saymak"}

<!--en:bfc2813e-->
[Bağımsız Bernoulli Denemelerinin Toplamı]{.kicker}

<!--en:6c7af69d-->
- **Kombinatorik yapı:** $k$ tura ve $n-k$ yazının her biri $p^k(1-p)^{n-k}$ olasılıklı $\binom{n}{k}$ farklı dizilişi vardır.

<!--en:10f63352-->
- **$X = \sum_{i=1}^n X_i$ üzerinden momentler:** $\mathbb{E}[X] = np$ ve bağımsızlık gereği $\mathrm{Var}(X) = np(1 - p)$ olur ($13$ atışın tümü tek bir adil atışı kopyalasaydı varyans $13\times$ sıçrayarak $3.25$ yerine $42.25$ olurdu).

<!--en:ea1cb172-->
::: {.slide title="Oranlar Aracılığıyla Faktöriyelsiz Binom Hesabı"}

<!--en:bca767b1-->
[Sayısal Kararlılık ve Tek Modluluk]{.kicker}

<!--en:ff27ced0-->
$n!$ değerini doğrudan hesaplamak $n > 170$ için 64 bit kayan noktalı sayılarda taşmaya yol açar. Ardışık olasılıkların oranını almak tüm faktöriyelleri sadeleştirir:

<!--en:f88bc5b9-->
- **Kombinatorik anlam ve tepe noktası:** $k$ turadan başlayarak $n - k$ yazıdan herhangi biri $k + 1$ eşdeğer yolla turaya dönebilir; oran ancak ve ancak $k + 1 < (n + 1)p$ iken $1$'i aşar ve binom dağılımının $np$ yakınındaki tek bir tepeye yükseldiğini kanıtlar.

<!--en:5b7de97d-->
::: {.slide title="Oranlar Aracılığıyla Faktöriyelsiz Binom Hesabı"}

<!--en:bca767b1-2-->
[Sayısal Kararlılık ve Tek Modluluk]{.kicker}

<!--en:11435805-->
::: {.slide title="Nadir Olaylar Yasası: Binomdan Poisson'a"}

<!--en:3d389bf4-->
[Sürekli Zamanda Üstten Sınırsız Sayımlar]{.kicker}

<!--en:695c476e-->
- **Sürekli zamanı dilimlemek:** Bir dakikayı $p_n = \lambda/n$ geliş olasılıklı $n$ küçük dilime bölün; $n \to \infty$ iken $(1 - \lambda/n)^n \to e^{-\lambda}$ ve $\binom{n}{k}n^{-k} \to 1/k!$ olur.

<!--en:8b94319b-->
- **Ortalama varyansa eşittir:** $X \sim \mathrm{Poisson}(\lambda)$ için $\mathbb{E}[X] = \mathrm{Var}(X) = \lambda$.

<!--en:cb872ee5-->
::: {.slide title="Poisson Limitine Yakınsama ve Aşırı Yayılım"}

<!--en:557274fa-->
[Yaklaşıklama Hızı ve Modelleme Tanıları]{.kicker}

<!--en:c4d45977-->
- **Yakınsama hızı:** $\frac{1}{2}\sum_k |P_{\mathrm{Bin}}(k) - P_{\mathrm{Poi}}(k)|$ toplam varyasyon uzaklığı $O(1/n)$ hızıyla küçülür ($n=20$ için $0.056$ $\to$ $n=100$ için $0.010$ $\to$ $n=1000$ için $0.001$).

<!--en:781a7b13-->
- **$\lambda = 4\text{ req/min}$ hızında sunucu trafiği:**
  - Sessiz dakika: $P(X = 0) = e^{-4} \approx 0.0183$.
  - En olası sayım: $P(X = 4) = \frac{4^4}{4!}e^{-4} \approx 0.195$.
  - Ani patlama ($\ge 10$): $P(X \ge 10) \approx 0.008$.

<!--en:45b7e73b-->
- **Aşırı yayılım tanısı:** Ampirik sayım varyansı ortalamayı aşıyorsa ($\mathrm{Var} \gg \mathbb{E}$), geliş hızları dalgalanıyor veya kümeleniyordur (bunun yerine Gama–Poisson / negatif binom karışımı kullanın).

<!--en:3e8061e0-->
::: {.slide title="Kategorik, Softmax ve Multinom Dağılımları"}

<!--en:3b9f66dc-->
[Çok Sınıflı Etiketler ve Belirteç Sayımları]{.kicker}

<!--en:475605e7-->
$K$ sınıflı bir sınıflandırıcı veya dil modeli, Bernoulli parasını $K$ sonuca genelleştirir:

<!--en:a13991bc-->
- **Kategorik ve softmax ($n = 1$ çekiliş):** Kısıtsız $\mathbf{z} \in \mathbb{R}^K$ logitlerini $P(X = k) = p_k$ olasılıklarına eşler:
  $$p_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \qquad -\log P(\mathbf{y}) = -\sum_{k=1}^K y_k \log p_k$$

<!--en:7b1f2f5f-->
- **Ayrık tekdüze ($\mathrm{Unif}\{1, \dots, n\}$):** $p_k = 1/n$ için ortalama $\frac{n+1}{2}$ ve varyans $\frac{n^2 - 1}{12}$ olur (bir zar için $3.5$ ve $\frac{35}{12}$).

<!--en:9ac16832-->
- **Multinom ($n$ bağımsız çekiliş):** $\sum_k x_k = n$ kısıtlı $\mathbf{x} = (x_1, \dots, x_K)$ sayım vektörünün olasılık kütle fonksiyonu $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$, ortalaması $n\mathbf{p}$ ve kovaryansı $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$ olur (köşegen dışı elemanlar $-np_j p_k < 0$).

<!--en:b6cea9aa-->
$\mathbf{z} = (2, 1, 0.1, -1)$ logitleri üzerinde softmax fonksiyonunu hesaplayıp $10{,}000$ çekiliş boyunca frekansları doğrulama:

<!--en:fa812af6-->
::: {.slide title="Poisson Süreci ve Üstel Bekleme Süreleri"}

<!--en:750d1371-->
[Pencerelerdeki Sayımlar ile Gelişler Arası Boşluklar]{.kicker}

<!--en:a9f0bcf8-->
- $\lambda$ hızlı sürekli zamanlı bir **Poisson sürecinde**, $t$ uzunluğundaki herhangi bir penceredeki sayım $N(t) \sim \mathrm{Poisson}(\lambda t)$ dağılımını izler.

<!--en:5d6b5cb8-->
- **Temel ikilik:** İlk isteğe kadar geçen $T$ bekleme süresinin $t$ değerini aşması, *ancak ve ancak* $[0, t]$ aralığında sıfır istek gelmesiyle gerçekleşir:
  $$P(T > t) = P\bigl(N(t) = 0\bigr) = e^{-\lambda t}, \quad t \ge 0$$

<!--en:bfa4e218-->
- $F(t) = 1 - e^{-\lambda t}$ ifadesinin türevini almak $T \sim \mathrm{Exp}(\lambda)$ **üstel dağılımını** verir:
  $$p(t) = \lambda e^{-\lambda t} \quad (t \ge 0), \qquad \mathbb{E}[T] = \frac{1}{\lambda}, \qquad \mathrm{Var}(T) = \frac{1}{\lambda^2}$$

<!--en:d5e3c356-->
- $\lambda = 4\text{/min}$ hızında: ortalama bekleme $15\text{ s}$ iken medyan bekleme $F^{-1}(0.5) = \frac{\log 2}{\lambda}$ değeri $10.4\text{ s}$ olur.

<!--en:1ac8de18-->
::: {.slide title="Belleksizlik, Gama Beklemeleri ve Örnekleme"}

<!--en:cf2d394f-->
[Sürekli Zamanlı Akış Doğrulaması]{.kicker}

<!--en:456df775-->
- **Belleksizlik özelliği:** Geçmiş $s$ bekleme süresi, kalan $t$ bekleme süresi hakkında sıfır bilgi taşır:
  $$P(T > s + t \mid T > s) = \frac{P(T > s + t)}{P(T > s)} = \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}} = e^{-\lambda t} = P(T > t)$$

<!--en:16ff41d5-->
- **$k$. geliş zamanı ($T_k \sim \mathrm{Gamma}(k, \lambda)$):** $T_k > t \iff N(t) \le k - 1$ olduğundan $\sum_{j=0}^{k-1} e^{-\lambda t}\frac{(\lambda t)^j}{j!}$ toplamının türevi teleskopik olarak sadeleşip $\frac{\alpha}{\beta}$ ortalamalı ve $\frac{\alpha}{\beta^2}$ varyanslı $p(t) = \frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$ **Gama yoğunluğunu** verir.

<!--en:b7421a70-->
- **Ters dönüşüm örneklemesi ($T = -\log(1 - U)/\lambda$):** $U \in [0, 1)$ yerine $1 - U$ yazmak $-\log(0) = \infty$ taşmasını önler:

<!--en:19f004aa-->
::: {.slide title="Sürekli Tekdüze Dağılım"}

<!--en:27d66424-->
[Sabit Yoğunluk ve Momentler]{.kicker}

<!--en:25a1fdc5-->
- **Merkezleme ile varyans:** $[a, b]$ aralığını $c = (b-a)/2$ ile $[-c, c]$ aralığına kaydırmak $\mathrm{Var}(X) = \int_{-c}^c \frac{y^2}{2c}\,dy = \frac{c^2}{3} = \frac{(b-a)^2}{12}$ verir.

<!--en:45814418-->
- **Temel referans değerler:** $U(0, 1)$ varyansı $1/12$ olur; $U(-\sqrt{3}, \sqrt{3})$ ise $0$ ortalamaya ve $1$ birim varyansa sahiptir.

<!--en:29240674-->
::: {.slide title="Binom Oranından Gauss Parabolüne"}

<!--en:6de538bf-->
[De Moivre–Laplace Türetimi]{.kicker}

<!--en:74154de4-->
$\mathrm{Binomial}(n, p)$ ortalaması $np$ yakınında nasıl bir biçim alır? $q = 1 - p$ koyun, $k = np + x$ sayımını ortalamadan olan $x$ sapmasıyla ölçün ve $\log(1 + \epsilon) \approx \epsilon$ yaklaşıklamasıyla ardışık oranın logaritmasını alın:

<!--en:35623e71-->
- **Doğrusal eğim $\implies$ parabolik log-olasılık:** $x$ içindeki her birim adım $\log P$ değerini $-\frac{x}{npq}$ kadar değiştirdiğinden, adımları toplamak $\log P(X = np + x) \approx C - \frac{x^2}{2npq}$ parabolüne, yani $P(X = np + x) \approx \frac{1}{\sqrt{2\pi npq}}e^{-x^2/(2npq)}$ ifadesine entegre olur:

<!--en:a23c295f-->
::: {.slide title="Gauss Normalleştirme Sabiti, Momentler ve Karesel Kayıp"}

<!--en:3f337f25-->
[Kutupsal Koordinat İntegral Yöntemi]{.kicker}

<!--en:8e47c401-->
$\phi(y) = \frac{1}{\sqrt{2\pi}}e^{-y^2/2}$ standart Gauss yoğunluğunu normalleştirmek için $I = \int_{-\infty}^\infty e^{-x^2/2}\,dx$ integralinin karesini alarak 2B bir integrale dönüştürür ve $dx\,dy = r\,dr\,d\theta$ ile $(x, y) = (r\cos\theta, r\sin\theta)$ kutupsal koordinatlarına geçeriz:

<!--en:44758ccc-->
- **Kısmi integrasyonla birim varyans ($u = x, dv = xe^{-x^2/2}dx$):**
  $$\int_{-\infty}^{\infty} x^2 \phi(x)\,dx = \frac{1}{\sqrt{2\pi}}\left(\bigl[-xe^{-x^2/2}\bigr]_{-\infty}^{\infty} + \int_{-\infty}^{\infty} e^{-x^2/2}\,dx\right) = 0 + 1 = 1$$

<!--en:35df7c38-->
- **Genel Gauss $X = \mu + \sigma Y \sim \mathcal{N}(\mu, \sigma^2)$:** Değişken değiştirme $p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$ yoğunluğunu verir; bunun negatif log-olabilirliği $-\log p(y \mid \hat{y}) = \frac{(y - \hat{y})^2}{2\sigma^2} + \frac{1}{2}\log(2\pi\sigma^2)$ olup **karesel hata kaybıdır**.

<!--en:2b65336f-->
::: {.slide title="Merkezi Limit Teoremi İş Başında"}

<!--en:bc50bf4c-->
[Standartlaştırılmış Toplamların Evrensel Yakınsaması]{.kicker}

<!--en:fe29a608-->
- **Merkezi limit teoremi (CLT):** Ortalaması $\mu$ ve sonlu varyansı $0 < \sigma^2 < \infty$ olan bağımsız ve özdeş dağılımlı *herhangi* bir $X_1, X_2, \dots$ dizisi için standartlaştırılmış $S_n = \sum_{i=1}^n X_i$ toplamı dağılımda $\mathcal{N}(0, 1)$ dağılımına yakınsar:
  $$\lim_{n \to \infty} P\!\left(\frac{S_n - n\mu}{\sigma\sqrt{n}} \le y\right) = \Phi(y) = \int_{-\infty}^y \phi(u)\,du$$

<!--en:cd32a8f3-->
- **Tekdüze dağılımların Gauss'a dönüşmesini izlemek:** Tek bir $U(0, 1)$ ($n=1$) düz bir kutudur; $n=2$ bir üçgendir; $n=8$ ve $n=32$ olduğunda standartlaştırılmış toplam $\phi(y)$ eğrisinden görsel olarak ayırt edilemez.

<!--en:5fb95017-->
- **Sonlu varyans neden zorunludur:** Cauchy çekilişleri ($\sigma^2 = \infty$) ortalama alındığında asla yakınsamaz.

<!--en:8d930244-->
::: {.slide title="Laplace Dağılımı, L1 Kaybı ve Ağır Kuyruklar"}

<!--en:c946b0c7-->
[Rastgele Bir İşaret Çarpı Üstel Değişken]{.kicker}

<!--en:4cce817e-->
- **İnşa:** Bağımsız adil bir $S \in \{\pm 1\}$ işaretini $E \sim \mathrm{Exp}(1/b)$ üstel değişkeniyle çarpıp $\mu$ kadar kaydırarak $X = \mu + SE \sim \mathrm{Laplace}(\mu, b)$ elde edin:
  $$p(x) = \frac{1}{2b}\exp\!\left(-\frac{|x - \mu|}{b}\right)$$

<!--en:ec09f75f-->
- **$X = \mu + SE$ üzerinden momentler:** $S^2 = 1$ ve $\mathbb{E}[S] = 0$ olduğundan $\mathbb{E}[X] = \mu$ ve $\mathrm{Var}(X) = \mathbb{E}[E^2] = 2b^2$ olur.

<!--en:f5c419c5-->
- **Derin öğrenmedeki rolü:**
  - Negatif log-yoğunluğu $|y - \hat{y}|/b$ **$L_1$ / MAE kaybıdır** (minimumuna aykırı değerlere dayanıklı örneklem medyanında ulaşır).
  - Ağırlık önseli olarak kullanıldığında $\|\mathbf{w}\|_1$ **LASSO $\ell_1$ düzenlileştirmesini** verir.

<!--en:9c7f896b-->
::: {.slide title="Laplace ve Gauss Kuyruk Kütlesinin Benzetimi"}

<!--en:a7c77eb4-->
[3σ Ötesinde Beş Kat Daha Fazla Olasılık]{.kicker}

<!--en:bfbc0379-->
Eşleştirilmiş $\sigma^2 = 2b^2$ varyansında Laplace kuyruğu $e^{-x^2/(2\sigma^2)}$ yerine $e^{-|x|/\sigma \cdot \sqrt{2}}$ hızıyla sönümlenir ve $3\sigma$ ötesine $P(|X - \mu| > 3\sigma) = e^{-3\sqrt{2}} \approx 1.43\%$ kütle yerleştirir; Gauss için bu değer $0.27\%$ düzeyindedir ($5.3\times$ daha ağır):

<!--en:9164cba8-->
**Karesel kayıp neden aykırı değerlere duyarlıdır:** $10\sigma$ uzaklığındaki bir aykırı değerde Gauss negatif log-olabilirliği $\frac{1}{2}(10)^2 = 50$ ceza keserken, Laplace negatif log-olabilirliği sınırlı sabit $\pm 1/b$ gradyanıyla yalnızca $10\sqrt{2} \approx 14.1$ ceza keser.

<!--en:44c3b3bf-->
::: {.slide title="Çok Değişkenli Gauss ve Öz-Elipsoidler"}

<!--en:ecbd6f93-->
[Korelasyonlu Rastgele Vektörlerin Geometrisi]{.kicker}

<!--en:be38eb99-->
- Simetrik pozitif tanımlı $\boldsymbol{\Sigma} \succ \mathbf{0}$ kovaryansına sahip $\mathbb{R}^d$ içindeki bir $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ vektörünün yoğunluğu şöyledir:
  $$p(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}|\boldsymbol{\Sigma}|^{1/2}}\exp\!\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)$$

<!--en:b106d2f5-->
- **Spektral köşegenleştirme:** $\boldsymbol{\Sigma} = \mathbf{V}\mathrm{diag}(\gamma_1, \dots, \gamma_d)\mathbf{V}^\top$ yazıp $\mathbf{u} = \mathbf{V}^\top(\mathbf{x} - \boldsymbol{\mu})$ koordinatlarına döndürmek üssü bağımsız 1B Gauss bileşenlerine ayırır:
  $$(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu}) = \sum_{i=1}^d \frac{u_i^2}{\gamma_i}$$

<!--en:32141a56-->
- **Ortak örnek $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$:** $\mathbf{v}_{1,2} = \frac{1}{\sqrt{2}}(1, \pm 1)^\top$ özvektörleri $\gamma_1 = 3, \gamma_2 = 1$ özdeğerlerine sahiptir (yarı eksenleri $\propto \sqrt{3} : 1$ olan $45^\circ$ eğimli elips).

<!--en:a6967033-->
::: {.slide title="Doğrusal Dönüşümler ve Cholesky Yeniden Parametrelendirmesi"}

<!--en:35e909a0-->
[Afin Kapalılık ve Korelasyonlu Vektör Örneklemesi]{.kicker}

<!--en:8194fac0-->
**Önerme (afin kapalılık):** $\mathbb{R}^d$ içinde $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ ise ve $\mathbf{A} \in \mathbb{R}^{m \times d}$ matrisi $m \le d$ tam satır kertesine sahipse,

<!--en:b9c84239-->
- **Cholesky çarpanlara ayırması ile örnekleme ($\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$):** $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ standart normal gürültüsü çekin ve $\mathbf{L}$ alt üçgensel ($\mathbf{L}\mathbf{I}\mathbf{L}^\top = \boldsymbol{\Sigma}$) olmak üzere $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$ tanımlayın. $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$ için $\mathbf{L} = \begin{pmatrix}\sqrt{2} & 0 \\ 1/\sqrt{2} & \sqrt{3/2}\end{pmatrix}$ bulunur.

<!--en:b91e9ff2-->
- **VAE yeniden parametrelendirme hilesi:** Sabit $\mathbf{z}$ için $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$ ifadesi $\boldsymbol{\mu}$ ve $\mathbf{L}$ göre türevlenebilir olduğundan, gradyanlar stokastik Gauss katmanları üzerinden temiz biçimde geriye yayılır.

<!--en:5ee5b552-->
::: {.slide title="Gauss Koşullaması Doğrusal Regresyondur"}

<!--en:119817a3-->
[Dik Artık Yöntemi ve Schur Tümleyeni]{.kicker}

<!--en:c90005d8-->
$(\boldsymbol{\mu}_1, \boldsymbol{\mu}_2)$ ortalamalı ve $\boldsymbol{\Sigma} = \begin{pmatrix}\boldsymbol{\Sigma}_{11} & \boldsymbol{\Sigma}_{12} \\ \boldsymbol{\Sigma}_{21} & \boldsymbol{\Sigma}_{22}\end{pmatrix}$ blok kovaryanslı $\mathbf{x} = (\mathbf{x}_1, \mathbf{x}_2)$ bölümlemesini yapın. $\mathbf{r} = \mathbf{x}_1 - \mathbf{B}\mathbf{x}_2$ artığı $\mathbf{x}_2$ ile ilişkisiz olacak biçimde $\mathbf{B} = \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}$ regresyon matrisini seçin:

<!--en:c7847108-->
- $\mathbf{x}_1 = \mathbf{r} + \mathbf{B}\mathbf{x}_2$ ve $\mathbf{r} \perp \mathbf{x}_2$ olduğundan, $\mathbf{x}_2$ üzerine koşullamak $\mathbf{r}$ vektörünü $\mathbf{B}\mathbf{x}_2$ kadar kaydırır ve $\mathbf{x}_1 \mid \mathbf{x}_2 \sim \mathcal{N}(\boldsymbol{\mu}_{1\mid 2}, \boldsymbol{\Sigma}_{1\mid 2})$ verir:
  $$\boldsymbol{\mu}_{1\mid 2} = \boldsymbol{\mu}_1 + \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2), \qquad \boldsymbol{\Sigma}_{1\mid 2} = \boldsymbol{\Sigma}_{11} - \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}\boldsymbol{\Sigma}_{21}$$

<!--en:672eaee2-->
- **Ortak örnek ($x_2 = 2$, $B = 1/2$):** $x_1 \mid x_2 = 2 \sim \mathcal{N}\!\left(0 + \frac{1}{2}(2),\ 2 - \frac{1^2}{2}\right) = \mathcal{N}\!\left(1,\ \frac{3}{2}\right)$:

<!--en:2af70ca3-->
::: {.slide title="Kavram Kontrolü: Poisson Beklemeleri, CLT ve Koşullama"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:10d327ba-->
Dağılım kataloğundaki üç hesaplama üzerinde sezginizi sınayın:

<!--en:7d8a7109-->
1. **Poisson sayımları ve üstel beklemeler:** İstekler dakikada $\lambda = 4$ Poisson hızıyla geliyor. Sessiz bir dakika ($0$ istek) olasılığı nedir ve bir sonraki istek için $30$ saniyeden ($t = 0.5\text{ min}$) fazla bekleme olasılığı nedir?

<!--en:77c42351-->
2. **İki değişkenli Gauss koşullaması:** $(X_1, X_2)$, ortalaması $\mathbf{0}$, birim varyansları $\Sigma_{11} = \Sigma_{22} = 1$ ve korelasyonu $\rho \in (-1, 1)$ olan bileşik Gauss dağılımlı bir çift olsun. $X_1 \mid X_2 = x_2$ koşullu dağılımı nedir?

<!--en:cb72c487-->
3. **Bileşik Gauss özelliği neden önemlidir:** $Z \sim \mathcal{N}(0, 1)$ ve $S \in \{\pm 1\}$ adil bir rastgele işaretse, hem $Z$ hem de $Y = SZ$ marjinal olarak $\mathcal{N}(0, 1)$ dağılımlıdır ve $\mathrm{Cov}(Y, Z) = 0$ olur. Neden $Y \mid Z = 2$ dağılımı $\mathcal{N}(0, 1)$ değildir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:276a51a7-->
1. $P(N(1) = 0) = \mathbf{e^{-4} \approx 0.0183}$. $t = 0.5\text{ min}$ süresinden fazla beklemek $N(0.5) = 0$ olayıdır ve olasılığı $e^{-4(0.5)} = \mathbf{e^{-2} \approx 0.1353}$ olur.

<!--en:396a46e8-->
2. Burada $B = \Sigma_{12}\Sigma_{22}^{-1} = \rho$ olduğundan **$X_1 \mid X_2 = x_2 \sim \mathcal{N}(\rho x_2,\ 1 - \rho^2)$** bulunur. $1 - \rho^2$ koşullu varyansının gözlenen $x_2$ değerine hiç bağlı olmadığına dikkat edin.

<!--en:2ab5d2ab-->
3. $(Y, Z)$ çifti **bileşik olarak Gauss değildir** (tüm kütle $y = \pm z$ doğruları üzerinde toplanır). $Z = 2$ verildiğinde $Y$, her biri $1/2$ olasılıkla yalnızca $+2$ veya $-2$ değerlerini alabilir.

<!--en:67b33aaf-->
::: {.slide title="Özet: Ayrık Olasılık Dağılımları"}

<!--en:ef6e3502-->
[Temel Çıkarımlar (I. Kısım)]{.kicker}

<!--en:943ea4fc-->
| Dağılım | PMF $P(X = k)$ | Ortalama $\mathbb{E}[X]$ | Varyans $\mathrm{Var}(X)$ | Derin öğrenme ve modellemedeki rolü |

<!--en:b9c61cb7-->
| **$\mathrm{Bernoulli}(p)$** | $p^x(1-p)^{1-x}$, $x \in \{0,1\}$ | $p$ | $p(1-p)$ | İkili sınıflandırma ve ikili çapraz entropi |

<!--en:48830141-->
| **$\mathrm{Binomial}(n, p)$** | $\binom{n}{k}p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | $n$ örnekli bir test kümesindeki doğru tahmin sayısı |

<!--en:336d67b6-->
| **$\mathrm{Poisson}(\lambda)$** | $\lambda^k e^{-\lambda}/k!$, $k \ge 0$ | $\lambda$ | $\lambda$ | Nadir olay geliş sayımları ve sayım regresyonu |

<!--en:fd11187a-->
| **$\mathrm{Categorical}(\mathbf{p})$** | $p_k = e^{z_k}/\sum_j e^{z_j}$ | $\mathbf{p}$ (one-hot) | $\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ | Çok sınıflı softmax ve LLM belirteç tahmini |

<!--en:6ef7d960-->
| **$\mathrm{Multinomial}(n, \mathbf{p})$** | $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$ | $n\mathbf{p}$ | $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$ | Sözcük torbası histogramları ve sınıf sayım çeteleleri |

<!--en:6786601f-->
| **$\mathrm{Unif}\{1, \dots, n\}$** | $1/n$ | $\frac{n+1}{2}$ | $\frac{n^2 - 1}{12}$ | Rastgele mini yığın indisleme ve karıştırma |

<!--en:57f100db-->
::: {.slide title="Özet: Sürekli Olasılık Dağılımları"}

<!--en:5327d7c2-->
[Temel Çıkarımlar (II. Kısım)]{.kicker}

<!--en:3025ad6c-->
| Dağılım | Yoğunluk $p(x)$ | Ortalama $\mathbb{E}[X]$ | Varyans $\mathrm{Var}(X)$ | Derin öğrenme ve modellemedeki rolü |

<!--en:2e59a659-->
| **$\mathrm{Exp}(\lambda)$** | $\lambda e^{-\lambda t}$ ($t \ge 0$) | $1/\lambda$ | $1/\lambda^2$ | Gelişler arası belleksiz bekleme süreleri |

<!--en:812c730e-->
| **$\mathrm{Gamma}(\alpha, \beta)$** | $\frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$ ($t > 0$) | $\alpha/\beta$ | $\alpha/\beta^2$ | $\alpha$ beklemenin toplamı; hızlar için eşlenik önsel |

<!--en:3a1d254b-->
| **$\mathrm{Unif}(a, b)$** | $[a, b]$ üzerinde $\frac{1}{b-a}$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ | Ters dönüşüm örneklemesi için temel rastgele sayı kaynağı |

<!--en:64f79db8-->
| **$\mathcal{N}(\mu, \sigma^2)$** | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | CLT limiti, karesel hata kaybı ve ağırlık ilkleme |

<!--en:b5df4e2b-->
| **$\mathrm{Laplace}(\mu, b)$** | $\frac{1}{2b}e^{-\|x-\mu\|/b}$ | $\mu$ | $2b^2$ | Dayanıklı $L_1$ / MAE kaybı ve LASSO $\ell_1$ seyrekliği |

<!--en:b93e8bfa-->
| **$\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$** | $(2\pi)^{-d/2}\|\boldsymbol{\Sigma}\|^{-1/2}e^{-\frac{1}{2}\|\mathbf{x}-\boldsymbol{\mu}\|_{\boldsymbol{\Sigma}^{-1}}^2}$ | $\boldsymbol{\mu}$ | $\boldsymbol{\Sigma}$ | VAE Cholesky yeniden parametrelendirmesi ve GP koşullaması |
