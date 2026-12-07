<!--en:4c69064d-->
# Üretici Çekişmeli Ağlar

<!--en:46798c9f-->
:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014`, tıpkı :numref:`subsec_covariate-shift-correction` içindeki ortak değişken kayması düzeltmesinde kullanılan alan sınıflandırıcısı gibi gerçek veriyi üretilen örneklerden ayırmayı öğrenen ve *ayırt edici* ya da *eleştirmen* olarak adlandırılan ikili bir sınıflandırıcıyı bir üretici ağla eşleştirerek *üretici çekişmeli ağları* (GAN'ları) tanıttı.

<!--en:7c902b45-->
Hemen iki temel soru ortaya çıkar:

<!--en:fcc1f072-->
1. Bir üretici ayırt ediciyi kandırırsa gerçekten veri dağılımı $p$ ile eşleşmeyi öğrenmiş olur mu?

<!--en:7f3a4c87-->
2. Ayırt edici üretilen örnekleri gerçek veriden kolayca ayırabildiğinde, gradyanı yine de üreticiyi $p$ dağılımına doğru yönlendirir mi?

<!--en:e455afc8-->
Sabit bir üretici için en uygun ayırt edici kapalı biçimde türetilebildiğinden her iki soruyu da analitik olarak yanıtlayabiliriz. Ardından analizimizi tam yoğunlukların ve KL ıraksamalarının kapalı biçimde bilindiği iki boyutlu bir Gauss problemi üzerinde doğruluyor, son olarak Fashion-MNIST görüntüleri üzerinde çok katmanlı algılayıcı tabanlı bir üretici eğitiyoruz.

<!--en:6d75088a-->
## Olabilirlikten İki Örneklemli Karşılaştırmaya

<!--en:de1afe1e-->
### Örtük Üreticiler

<!--en:b2409eaa-->
Maksimum olabilirlik tahmini, her gözlemde modelin log-yoğunluğunu $\log p_\theta(x)$ hesaplamayı gerektirir. Buna karşılık bu bölümdeki üreticiler *örtüktür*: $z \sim \mathcal{N}(0, I_{d_z})$ gizil vektörünü örnekler ve belirlenimci bir $x' = G(z)$ ağından geçirirler. Gizil boyut $d_z$ veri boyutu $d_x$ değerinden küçük olduğunda üretilen örnekler düşük boyutlu bir manifold üzerinde yatar ve $\mathbb{R}^{d_x}$ üzerindeki Lebesgue ölçüsüne göre bir yoğunluğa sahip olmaz. $d_z = d_x$ olduğunda bile değişken değiştirme formülüyle indüklenen yoğunluğu hesaplamak, $G$ ağının tersinir olmasını ve hesaplanabilir bir Jacobi determinantına sahip olmasını gerektirir.

<!--en:0b2e14b3-->
Üstelik yüksek test log-olabilirliği gerçekçi örnekleri garanti etmez :cite:`Theis.Oord.Bethge.2016`. Gerçek veri dağılımının tekdüze veya Gauss gürültüsüyle oluşturulan şu karışımını düşünün:

<!--en:f4b7aae5-->
Her yerde $\tilde p(x) \geq 0.01\, p_{\textrm{data}}(x)$ sağlandığından beklenen log-olabilirliği gerçek veri dağılımının en fazla $\log 100 \approx 4.6$ nat gerisinde kalır ki log-olabilirlikleri binlerce nat aralığına yayılan görüntüler için bu ihmal edilebilir bir farktır. Oysa $\tilde p$ dağılımından çekilen örneklerin %99'u saf gürültüdür. Bu nedenle bir örnek üreticisini değerlendirmek doğrudan ürettiği örnekleri incelemeyi gerektirir.

<!--en:26916f90-->
### Gerçek ve Üretilen Örneklerin Ayırt Edilmesi

<!--en:3fda64e0-->
*İki örneklemli test*, iki örnek kümesinin aynı dağılımdan gelip gelmediğini denetler ve bunu gerçekleştirmenin doğal bir yolu onları ayıracak ikili bir sınıflandırıcı eğitmektir. GAN, üreticiye gradyan sağlamak için bu sınıflandırıcıyı kullanır. $y \sim \textrm{Bernoulli}(\tfrac12)$ dengeli bir kaynak etiketi olsun: $y = 1$ ise veri dağılımından $x \sim p$ çekeriz; $y = 0$ ise üretici dağılımından $x \sim q$ çekeriz. $x$ değişkeninin marjinal dağılımı $m = (p + q)/2$ dengeli karışımıdır.

<!--en:42b4cb5e-->
*Eleştirmen* (veya *ayırt edici*), $\sigma(D(x)) = 1/(1 + e^{-D(x)})$ ifadesi sonsal olasılığı $P(y = 1 \mid x)$ tahmin edecek biçimde bir *gerçeklik logiti* üreten $D: \mathcal{X} \to \mathbb{R}$ fonksiyonudur. :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` çalışmasını izleyerek kodumuzda ayırt edici ağı için `net_D` ve `update_D` adlarını kullanırken, metin içinde bölümün ilerleyen kısımlarındaki olasılıksal olmayan puanlama ağlarını da kapsamak üzere *eleştirmen* terimini kullanıyoruz. (Bir GAN eleştirmeninin, aktör–eleştirmen tipi pekiştirmeli öğrenmedeki değer fonksiyonu eleştirmeninden farklı olduğuna dikkat edin; bkz. :numref:`sec_actorcritic`.)

<!--en:ccf16978-->
:numref:`fig_gan` üzerinde gösterildiği gibi eğitim iki ağ arasında dönüşümlü ilerler: ayırt edici gerçek mini yığınları üretilen mini yığınlardan ayıracak biçimde güncellenir, üretici ise örneklerinin sahte olarak sınıflandırılmasını zorlaştırmak amacıyla ayırt edici üzerinden geriye yayılan gradyanlarla güncellenir.

<!--en:42fe6a92-->
![Çekişmeli eğitim. Üretici $G$ gizil $z$ çekilişlerini üretilen örneklere eşler, eleştirmen $D$ ise hem üretilen hem de gerçek örnekleri puanlar. Eleştirmen gerçek veri üzerindeki puanını maksimize edip üretilen örnekler üzerinde minimize ederken, üretici iki dağılımı ayırt edilemez kılmak için $D$ üzerinden geçen gradyanları kullanır.](../img/mdl-gan-architecture.svg)

<!--en:625509f0-->
## Log-Kayıp Amacı

<!--en:67148fec-->
Ayırt ediciyi dengeli gerçek ve üretilen örnekler üzerinde ikili çapraz entropi (log-kayıp) ile eğitmek, :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` çalışmasındaki minimaks değer fonksiyonunu verir:

<!--en:2afd792c-->
Ayırt edici $V(D)$ değerini maksimize ederken, yalnızca ikinci terimi etkileyen üretici $V(D)$ değerini minimize etmeye çalışır ve ortaya $\min_G \max_D V(D)$ minimaks problemi çıkar.

<!--en:dbfd9dad-->
### En Uygun Eleştirmen

<!--en:313ef184-->
Sabit bir üretici dağılımı $q$ için :eqref:`eq_gan_V` ifadesini maksimize etmek her $x$ noktasında birbirinden ayrışır. Her $x$ noktasında integral içi ifade $p(x) \log \sigma(D(x)) + q(x) \log \sigma(-D(x))$ biçimindedir. $u = \sigma(D(x)) \in (0, 1)$ yazıp kesin içbükey $p \log u + q \log(1-u)$ fonksiyonunu $p/u = q/(1-u)$ birinci mertebe koşuluyla maksimize ettiğimizde tekil optimum elde edilir:

<!--en:528a3953-->
Dolayısıyla en uygun ayırt edici Bayes sonsal olasılığını $P(y = 1 \mid x)$ verir ve lojiti olan $D^\star(x)$, $\rho(x) = p(x)/q(x)$ olmak üzere *log yoğunluk oranına* $\lambda(x) = \log \rho(x)$ eşittir. $q(x)$ kapalı biçimli bir yoğunluğa sahip olmasa bile ikili sınıflandırma $\log(p/q)$ oranını doğrudan örneklerden tahmin eder. Üstelik log-kayıp amacı $D^\star$ fonksiyonunun toplamsal sabitini tekil olarak sabitler: $D^\star$ değerini sıfırdan farklı herhangi bir $b$ sabitiyle kaydırmak $V$ değerini kesin olarak düşürür (Alıştırma :exref:`ex_gan-log-loss-game-identifies`); böylece tam olarak $p(x) > q(x)$ olan yerlerde $D^\star(x) > 0$ sağlanır.

<!--en:92e3c159-->
Örneğin birim varyanslı iki Gauss dağılımı $p = \mathcal{N}(0, 1)$ ve $q = \mathcal{N}(\mu, 1)$ için en uygun lojit $x$ cinsinden afindir:

<!--en:607579a0-->
ve orta nokta olan $\mu/2$ üzerinde işaret değiştirir. $p$ ve $q$ farklı kovaryans matrislerine sahip olduğunda ise $\lambda(x)$ değişken $x$ cinsinden ikinci derecedendir ve doğrusal olmayan bir ayırt edici gerektirir.

<!--en:96d3c188-->
### Jensen–Shannon Iraksaması ile Bağlantı

<!--en:26a94c3f-->
En uygun ayırt edici $\sigma(D^\star) = p/(2m)$ ve $\sigma(-D^\star) = q/(2m)$ ifadelerini :eqref:`eq_gan_V` içinde yerine koymak, en uygun bir ayırt edici karşısında üreticinin neyi minimize ettiğini ortaya koyar:

<!--en:0513edb9-->
Jensen–Shannon ıraksamasının $\mathrm{JS}(p, q) = \tfrac12 D_{\textrm{KL}}(p \,\|\, m) + \tfrac12 D_{\textrm{KL}}(q \,\|\, m)$ tanımını kullandığımızda şu bağıntıyı elde ederiz:

<!--en:071e6583-->
$\mathrm{JS}(p, q) \geq 0$ olup eşitlik yalnızca ve yalnızca $q = p$ durumunda sağlandığından, $\max_D V(D)$ değerini minimize etmek $-2\log 2$ küresel minimumunda (burada her yerde $D^\star(x) = 0$ olur ve ayırt edici rastgele tahmine indirgenir) veri dağılımını $q = p$ olarak tekil biçimde geri kazanır.

<!--en:48d04427-->
$D_{\textrm{KL}}(p \,\|\, m)$ ve $D_{\textrm{KL}}(q \,\|\, m)$ terimlerini diferansiyel entropiler cinsinden açmak bilgi teorisi açısından net bir yorum sunar:

<!--en:6ddd18a6-->
Başka bir deyişle $\mathrm{JS}(p, q)$, bir $x \sim m$ örneği ile onun ikili kaynak etiketi $y$ arasındaki karşılıklı bilgi $I(x; y)$ değerine eşittir. İkili bir etiket en fazla $\log 2$ nat bilgi taşıyabildiğinden $0 \leq \mathrm{JS}(p, q) \leq \log 2$ eşitsizliği geçerlidir ve $p$ ile $q$ ayrık desteklere sahip olduğunda $\log 2$ üst sınırına ulaşılır.

<!--en:fde6e151-->
### Ayrık Destekler ve Kaybolan Gradyanlar

<!--en:ba7ee6ef-->
$\mathrm{JS}(p, q)$ değeri $\log 2$ seviyesinde doygunluğa ulaştığından $p$ ve $q$ destekleri örtüşmediği anda minimaks amacı sabitlenir. Örneğin $p = \delta_0$ ve $q_\theta = \delta_\theta$ reel eksen $\mathbb{R}$ üzerinde nokta kütleleri ise $\theta \neq 0$ olan her değer için $\mathrm{JS}(p, q_\theta) = \log 2$ olur ve $\theta$ noktası $0$ değerine ne kadar yaklaşırsa yaklaşsın $\theta$ parametresine göre sıfır gradyan verir. Destekler $p = \mathcal{N}(0, 1)$ ve $q = \mathcal{N}(\mu, 1)$ örneğinde olduğu gibi kuyruklarında örtüşse bile $\mathrm{JS}(p, q)$ değeri $\mu = 1, 2, 4$ noktalarında sırasıyla $0.11$, $0.34$ ve $0.63$ nat olur; $\mu = 8$ noktasında ise $\log 2 \approx 0.6931$ değerine $10^{-4}$ yakınlığa girer. :numref:`fig_gan_js_saturation` tüm eğriyi gösterir: iki Gauss dağılımının biçimsel anlamda örtüşmesi bitmeden çok önce eğri tamamen düzleşir.

<!--en:c7f727a2-->
![$p = \mathcal{N}(0, 1)$ ile $q = \mathcal{N}(\mu, 1)$ arasındaki Jensen–Shannon ıraksamasının $\mu$ kaydırmasına bağlı değişimi. Iraksama birkaç standart sapma içinde $\log 2$ tavanına ulaşır. Bunun ötesinde eğri düzdür ve düz bir eğri üreticiye hiçbir gradyan sağlamaz.](../img/mdl-gan-js-saturation.svg)

<!--en:5a39a98c-->
Yüksek boyutlarda ayrık destekler istisna değil kuraldır: hem doğal görüntüler hem de $d_z \ll d_x$ koşuluna sahip bir $G: \mathbb{R}^{d_z} \to \mathbb{R}^{d_x}$ üreticisinin çıktıları, kesişimleri tipik olarak sıfır ölçüye sahip düşük boyutlu manifoldlar üzerinde yoğunlaşır :cite:`Arjovsky.Bottou.2017`. Ayırt edici bu iki kümeyi kusursuz biçimde ayırdığında minimaks değeri doygunluğa ulaşır.

<!--en:b9cd5f81-->
En doğrudan çözüm desteklerin örtüşmesini sağlamaktır. Ayırt edici görmeden önce her gerçek ve her üretilen örneğe $s$ ölçekli bağımsız Gauss gürültüsü eklediğimizi varsayalım. Bu durumda ayırt edici her yerde pozitif olan yumuşatılmış iki yoğunluğu karşılaştırır. Yukarıdaki nokta kütleleri için bunlar $\mathcal{N}(0, s^2)$ ve $\mathcal{N}(\theta, s^2)$ olur ve aralarındaki ıraksama :numref:`fig_gan_js_saturation` içindeki eğrinin $\mu = \theta/s$ noktasından okunan değeridir: $\theta$ değeri $s$ ölçeğinin birkaç katı içinde kaldığı sürece üretici gradyan alır. Buna *örnek gürültüsü* denir :cite:`Sonderby.Caballero.Theis.ea.2017,Arjovsky.Bottou.2017`. Ne var ki üretici artık gerçek verinin kendisiyle değil bulanıklaştırılmış veriyle eşleşir; dolayısıyla eğitim sırasında $s$ değerinin kademeli olarak sıfıra düşürülmesi gerekir. Bu fikir, örneklerin bir difüzyon modeliyle gürültülendirildiği :numref:`sec_gan_beyond` içinde yeniden karşımıza çıkacaktır.

<!--en:5bc537ed-->
## Üreticinin Gradyanı

<!--en:67d51059-->
Uygulamada üretici, doğrudan $\max_D V(D)$ değerini en aza indirmek yerine sabit bir $D$ ayırt edicisine karşı gradyan adımları atar. Üretici amacının gradyanını inceleyelim.

<!--en:c9766b3d-->
### Doyuma Ulaşan ve Doyuma Ulaşmayan Ağırlıklar

<!--en:685cac51-->
Doğrudan minimaks formülasyonunda üretici, kendi $\theta$ parametrelerine göre $\mathbb{E}_z[\log \sigma(-D(G(z)))]$ ifadesini en aza indirir. $\tfrac{d}{du} \log \sigma(-u) = -\sigma(u)$ ve $x' = G(z)$ bağıntılarını kullandığımızda gradyan şu şekildedir:

<!--en:ba9fe15b-->
Üretilen her bir $x'$ örneği, ayırt edicinin $x'$ örneğinin gerçek olduğuna ilişkin kestirdiği olasılık olan $\sigma(D(x'))$ ile ağırlıklandırılarak $\nabla_\theta D(G(z))$ yönünde yukarı doğru itilir. Ayırt edici bir örneği yüksek güvenle reddettiğinde ($D(x') \ll 0$), $\sigma(D(x')) \approx e^{D(x')}$ ağırlığı üstel olarak küçülür ve tam da üreticinin iyileşmeye en çok ihtiyaç duyduğu anda üretici gradyanının *doyuma ulaşmasına* yol açar.

<!--en:49cba533-->
Bu doyumdan kaçınmak için :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014`, üreticiyi kendi örneklerinin gerçek olarak sınıflandırılma log-olasılığını en üst düzeye çıkaracak, yani $-\mathbb{E}_z[\log \sigma(D(G(z)))]$ ifadesini en aza indirecek biçimde eğitti. $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$ olduğundan bunun gradyanı şöyledir:

<!--en:de8bd813-->
Her iki amaç da her bir örneği aynı $\nabla_\theta D(G(z))$ yönünde iter ve yalnızca örnek başına skaler ağırlık bakımından farklılık gösterir:

<!--en:4baa81b8-->
:numref:`fig_gan_weights` içinde gösterildiği gibi, yüksek güvenle reddedilen örnekler ($D(x') \ll 0$) için *doyuma ulaşmayan* $w_{\textrm{ns}}(x')$ ağırlığı $1$ değerine yaklaşırken, $w_{\textrm{sat}}(x')$ ağırlığı $e^{D(x')}$ hızıyla sönümlenir ($w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$ oranı; $D = -3$ değerinde $20\times$ ve $D = -5$ değerinde $148\times$).

<!--en:15f976fd-->
![Logaritmik ölçekte ayırt edici lojiti $D(x')$ değerinin bir fonksiyonu olarak örnek başına üretici gradyan ağırlıkları. Yüksek güvenle reddedilen örnekler ($D(x') \ll 0$) için doyuma ulaşan $\sigma(D)$ ağırlığı üstel olarak azalırken, doyuma ulaşmayan $\sigma(-D)$ ağırlığı 1 civarında kalır.](../img/mdl-gan-weights.svg)

<!--en:ef626eac-->
### Doyuma Ulaşmayan Kaybın Etkin Iraksaması

<!--en:4ab44761-->
Ayırt edici kendi en uygun tepkisi olan $D = \lambda = \log(p/q)$ düzeyinde tutulduğunda, doyuma ulaşmayan üretici kaybı hangi ıraksamayı azaltır? $\log \sigma(-D) - \log \sigma(D) = -D$ özdeşliğini kullanarak doyuma ulaşmayan amacı şöyle ayrıştırabiliriz:

<!--en:559927d0-->
$D$ değeri $\lambda$ düzeyinde sabitlendiğinde, sağdaki ilk terim $q$ dağılımına göre ters KL ıraksaması $D_{\textrm{KL}}(q \,\|\, p) = \mathbb{E}_q[\log(q/p)]$ ile aynı gradyana sahiptir; ikinci terim ise minimaks kaybının eksisidir ve zarf teoremi uyarınca bunun gradyanı $2\,\mathrm{JS}(p, q) = D_{\textrm{KL}}(p \,\|\, m) + D_{\textrm{KL}}(q \,\|\, m)$ ifadesinin gradyanına eşittir :cite:`Arjovsky.Bottou.2017` (Alıştırma :exref:`ex_gan-generator-weight-divergences`). $\log(q/p) - \log(q/m) = \log(m/p)$ ve $p + q = 2m$ bağıntılarını kullanarak integralleri birleştirdiğimizde şu sonucu elde ederiz:

<!--en:ea30af27-->
Dolayısıyla en uygun bir eleştirmene karşı doyuma ulaşmayan üretici, $q = p$ tekil küresel minimumunu paylaşan *yumuşatılmış ters KL ıraksaması* :cite:`Shannon.Poole.Mariooryad.ea.2020` $2\,D_{\textrm{KL}}(m \,\|\, p)$ büyüklüğünü azaltır.

<!--en:a3b6bde0-->
$2\,D_{\textrm{KL}}(m \,\|\, p)$ ifadesinin incelenmesi, hataların cezalandırılma biçiminde bir bakışımsızlık ortaya koyar:

<!--en:97db6d1f-->
- $q(x) > 0$ ancak $p(x) = 0$ olan yerlerde (veri desteğinin dışındaki sahte örnekler), $m(x) > 0 = p(x)$ ve $D_{\textrm{KL}}(m \,\|\, p) = \infty$ olur; bu da gerçekçi olmayan örnekleri ağır biçimde cezalandırır.

<!--en:e6359f52-->
- $p(x) > 0$ ancak $q(x) = 0$ olan yerlerde (verinin düşürülen modları), $m(x) = p(x)/2$ olur ve integral içi ifade yalnızca küçük, sonlu bir ceza olan $p(x) \log \tfrac12$ katkısında bulunur.

<!--en:949b2087-->
### Mod Düşmesi

<!--en:4f425e59-->
Bir üretici çok modlu bir $p$ dağılımının modlarının yalnızca bir alt kümesini kapsadığında *mod düşmesi* (veya *mod çökmesi*) sergiler. $p$ dağılımının ayrık iki modun eşit bir karışımı olduğunu ve $q$ dağılımının diğerini dışarıda bırakarak bir modu kusursuzca eşleştirdiğini varsayalım. Kapsanan mod üzerinde $p = q/2$ olduğundan $D_{\textrm{KL}}(q \,\|\, p) = \log 2 \approx 0.69$ nat, $\mathrm{JS}(p, q) \approx 0.22$ nat ve $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.26$ nat olur. Veri dağılımının yarısını düşürmenin maliyeti yalnızca çeyrek nat kadardır. Buna karşılık en yüksek olabilirlik, $p$ dağılımının herhangi bir kısmına sıfır yoğunluk atandığında sonsuz değer alan ileri KL ıraksaması $D_{\textrm{KL}}(p \,\|\, q)$ büyüklüğünü en aza indirir.

<!--en:4e5f79e7-->
Daha da kötüsü, kapsanan mod üzerindeki en uygun ayırt edici tepkisi $D^\star(x) = \log(p(x)/q(x)) = -\log 2$ düzeyinde $D^\star$, $q$ dağılımının desteği boyunca sabittir; bu yüzden $\nabla_\theta D^\star(G(z)) = 0$ olur: kapsanan mod üzerindeki yerel gradyan sıfırlanır ve eksik moda işaret eden hiçbir sinyal sağlamaz. Kapsanan moddaki üretilmiş örneklere örneğin $D = 3$ ve kapsanmayan moddaki gerçek örneklere $D = 5$ atayan kusurlu bir ayırt edicide bile, üretilen her örnek yalnızca $\sigma(-3) \approx 0.05$ üzerinden sabit sıfır eşiğine göre ağırlıklandırılır ve kapsanmayan gerçek moddaki daha yüksek puanlar üretici güncellemesine hiç girmez. :numref:`sec_gan_relativistic`, üretilen puanları doğrudan gerçek puanlarla karşılaştırmanın bu sorunu gidermeye yardımcı olup olmadığını inceler.

<!--en:4fcf3ab3-->
## Kuramı 2B Gauss Dağılımı Üzerinde Doğrulama

<!--en:708f0735-->
Kuramsal öngörüleri nicel olarak sınamak için önce $p$, $q$, $\lambda(x) = \log(p(x)/q(x))$ ve $D_{\textrm{KL}}(q \,\|\, p)$ büyüklüklerinin tamamının kapalı biçimde hesaplanabildiği iki boyutlu Gauss verisi üzerinde doğrusal bir üretici eğitiyoruz.

<!--en:757ab12d-->
### Dönüşümlü Güncelleme Kuralları

<!--en:0778f2d6-->
Bölüm boyunca yeniden kullanmak üzere `update_D`, `update_G` ve dönüşümlü eğitim döngüsü `train_gan` fonksiyonlarını bir kez tanımlayıp `d2l` içine kaydediyoruz. İlk olarak `update_D`, :eqref:`eq_gan_V` ifadesini en üst düzeye çıkaran bir ayırt edici adımı gerçekleştirir (gerçek örnekler için $1$ ve gradyan akışı koparılmış üretilmiş örnekler için $0$ etiketiyle ikili çapraz entropiyi en aza indirir). Toplanan kaybın yığın boyutuna bölünmesi, $D = 0$ olduğunda $2\log 2 \approx 1.386$ değerine eşit olan $-V(D)$ büyüklüğünü kestirir.

<!--en:b347e687-->
Ardından `update_G`, yeniden hesaplanan `net_D(net_G(Z))` ayırt edici puanları üzerinde hedef etiket $1$ ile ikili çapraz entropi olarak gerçekleştirilen ve $D = 0$ olduğunda örnek başına $\log 2 \approx 0.693$ değerine eşit olan doyuma ulaşmayan $-\mathbb{E}[\log \sigma(D(G(z)))]$ kaybını en aza indiren bir üretici adımı gerçekleştirir:

<!--en:5ae9e468-->
`train_gan`, momentumun değişen amaca hızla uyum sağlaması için $\beta_1 = 0.5$ parametreli Adam :cite:`Radford.Metz.Chintala.2015` kullanarak mini yığınlar boyunca `update_D` ve `step_G` adımlarını dönüşümlü olarak uygular. Ayrıca isteğe bağlı dönem sonu geri çağırma fonksiyonu `on_epoch` ile üstel hareketli ortalama `ema` seçeneklerini destekler.

<!--en:78d37663-->
### Yoğunlukları Bilinen Doğrusal Üretici

<!--en:a6b25145-->
Gerçek veri dağılımının eğik eliptik Gauss dağılımı $p = \mathcal{N}(b, A^\top A)$ olması için $z \sim \mathcal{N}(0, I_2)$ ile $x = z A + b$ bağıntısından 1000 eğitim noktası üretiyoruz.

<!--en:14dd4b78-->
Üretici, $q = \mathcal{N}(\mu_q, A_q^\top A_q)$ Gauss dağılımını doğuran tek bir doğrusal katman $G(z) = z A_q + \mu_q$ yapısındadır. Farklı kovaryanslara sahip iki Gauss dağılımı arasındaki log yoğunluk oranı ikinci dereceden olduğundan, ayırt edici 16 sızıntılı ReLU birimine (negatif eğim $0.2$; Alıştırma :exref:`ex_gan-dead-critic`, bunun yerine doyuma ulaşan $\tanh$ etkinleştirmeleri kullanıldığında ne olduğunu inceler) sahip iki gizli katmanlı, 3 katmanlı bir MLP kullanır.

<!--en:fa01cc25-->
Üretici hareket ettikçe ayırt edicinin kendi en uygun tepkisini izlemesi için `lr_D=0.05` ve `lr_G=0.005` belirleyerek yığın boyutu 8 ile 20 dönem boyunca eğitim yapıyoruz.

<!--en:de4dea45-->
Şimdi `history` içindeki dönem başına eleştirmen ve üretici kayıplarını kuramsal denge değerlerine ($2\log 2$ ve $\log 2$) karşı, gerçek (`data`) ve üretilmiş (`fake`) örneklerin saçılım grafiğiyle birlikte çiziyoruz:

<!--en:28609d7f-->
10 dönem içinde ayırt edici kaybı $2\log 2$ denge değerine yükselir, üretici kaybı $\log 2$ düzeyine yerleşir ve üretilen nokta bulutu hedef elipsle eşleşir.

<!--en:928e95f5-->
### Uyumu Nat Cinsinden Nicelleştirme

<!--en:246ab2e4-->
$G(z) = z A_q + \mu_q$ ifadesi $\Sigma_q = A_q^\top A_q$ kovaryanslı bir $q = \mathcal{N}(\mu_q, \Sigma_q)$ Gauss dağılımı tanımladığından, $d_x$ boyutta tam KL ıraksaması $D_{\textrm{KL}}(q \,\|\, p)$ değerini hesaplayabiliriz :cite:`Kullback.1959`:

<!--en:8252d890-->
$q$ yoğunluğunu hiçbir zaman doğrudan hesaplamadan, çekişmeli eğitim $D_{\textrm{KL}}(q \,\|\, p)$ değerini ilklemedeki $\sim 8$ nat düzeyinden (başlangıçtaki $\mathcal{N}(0, 0.02^2)$ ağırlıklarının düşük entropisinin baskın olduğu değer) natın birkaç yüzde birine indirir.

<!--en:0cc2fdf4-->
### Öğrenilen Log Yoğunluk Oranını Doğrulama

<!--en:21d3aa49-->
Eğitilmiş bir ayırt edicinin $\lambda(x) = \log(p(x)/q(x))$ (:eqref:`eq_gan_dstar`) oranını doğru biçimde geri kazanıp kazanmadığını sınamak için $A_q = [[1, 2], [-0.5, 0.5]]$ ve $\mu_q = (1.5, 1.5)$ ($D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ nat) ile bir $q$ üreticisini sabitliyor ve bu dondurulmuş $q$ dağılımına karşı yeni bir ayırt ediciyi 2000 adım boyunca eğitiyoruz.

<!--en:245493a6-->
Hem ayırt edici lojiti $D(x)$ hem de tam log yoğunluk oranı $\lambda(x)$ değerlerini 200 gerçek ve 200 üretilmiş nokta üzerinde hesaplayarak aralarındaki korelasyonu ve açıklanan varyans $R^2$ değerini raporluyoruz.

<!--en:7e9cb07c-->
200 gerçek ve 200 üretilmiş örnek boyunca `D_out` eleştirmen lojitlerini tam log yoğunluk oranı `lam` değerlerine karşı çizmek, $D(x)$ çıktısının $D = \lambda$ birim doğrusunu ne kadar yakından izlediğini görselleştirir:

<!--en:d973174d-->
Öğrenilen lojitler gerçek log yoğunluk oranını yakından izler ($\text{correlation} \approx 0.98$, $R^2 > 0.90$). Sapmalar yalnızca $\lambda$ büyüklüğünün aşırı negatif değerlerinde ($p(x) \approx 0$ olan üretilmiş örneklerde) görülür: parçalı doğrusal sızıntılı ReLU ağı kuyruklara doğru ikinci dereceden değil doğrusal olarak dışdeğerleme yapar ve $D \ll 0$ olduğunda $\tfrac{d}{dD}[-\log \sigma(-D)] = \sigma(D) \ll 1$ olduğundan, ayırt edici zaten emin hale geldikten sonra log kaybı onu daha da dikleştirecek neredeyse hiçbir gradyan uygulamaz.

<!--en:80930c98-->
### Doyuma Ulaşan ve Doyuma Ulaşmayan Üretici Kaybı

<!--en:e0e9eefc-->
Üretici veriden uzakta başladığında doyuma ulaşan ve doyuma ulaşmayan ağırlıkları (:eqref:`eq_gan_weights`) karşılaştırmak için başlangıçtaki üretici ek girdisini $(-6, 6)$ kadar kaydırıyor (veri ortalamasından $\sim 8$ birim uzakta, $D_{\textrm{KL}}(q \,\|\, p) \approx 345$ nat) ve `update_G` fonksiyonunu doğrudan $\mathbb{E}_z[\log \sigma(-D(G(z)))]$ ifadesini en aza indiren `update_G_saturating` ile karşılaştırıyoruz.

<!--en:af2089e1-->
Her bir üretici amacı için özdeş ilklemeler ve mini yığınlarla üçer rastgele tohum çalıştırıyoruz (`lr_G=0.01`, `lr_D=0.05`).

<!--en:1a31487c-->
Son KL ıraksamalarının neden bu kadar keskin biçimde ayrıştığını görmek için her bir amaç altında 5. ve 20. dönemlerdeki üretilmiş nokta bulutları `snaps` çıktısını eleştirmen kayıp yörüngeleriyle birlikte çiziyoruz:

<!--en:f7516e01-->
İlk iki dönemde her iki ayırt edici de uzaktaki üretilmiş noktaları veriden kolayca ayırarak ayırt edici kaybını sıfıra yaklaştırır ve $D(x') \ll 0$ durumuna getirir. $w_{\textrm{sat}}(x') = \sigma(D(x')) \approx 0$ olduğundan doyuma ulaşan üretici tamamen tıkanır (20 dönem sonra bile veriden $335\text{--}340$ nat uzaktadır). Buna karşılık doyuma ulaşmayan $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ ağırlığı ayırt edicinin uzamsal gradyanı $\nabla_\theta D(G(z))$ bilgisini koruyarak üreticiyi 20 dönem içinde veri dağılımının üzerine çeker (natın birkaç yüzde biri düzeyinde $D_{\textrm{KL}}(q \,\|\, p)$). $w_{\textrm{ns}}$ ağırlığının yalnızca $\nabla_\theta D$ gradyanını yeniden ölçeklendirdiğine dikkat edin; bu mekanizma sızıntılı ReLU ayırt edicisinin $x'$ noktasında sıfırdan farklı bir uzamsal eğime sahip olmasına dayanır.

<!--en:712bdfff-->
## Fashion-MNIST Üzerinde MLP GAN Eğitimi

<!--en:7979783e-->
Görüntüler üzerinde ne $p(x)$ ne de $q(x)$ kapalı biçimde bilinir; bu yüzden örnek kalitesini ve eğitim kayıplarını izlememiz gerekir. İlk görüntü deneyi olarak, $[-1, 1]$ aralığına ölçeklendirilmiş 60 000 adet $28 \times 28$ gri tonlamalı Fashion-MNIST görüntüsü (:numref:`sec_fashion_mnist`) üzerinde iki sızıntılı ReLU MLP eğitiyoruz. Üretici, 100 boyutlu bir gizil vektörü 256 ve 512 birimlik gizli katmanlardan geçirerek $\tanh$ çıktı etkinleştirmesiyle 784 piksele eşler; ayırt edici ise 784 pikseli 512 ve 256 birim üzerinden tek bir lojite eşler. İlerleyen bölümlerde basit MLP'ler kurmak üzere `make_mlp` yardımcı fonksiyonunu kaydediyoruz.

<!--en:e2039d20-->
`make_mlp` kullanarak 60 000 Fashion-MNIST eğitim görüntüsünü $[-1, 1]$ aralığındaki $784$ boyutlu vektörlere yeniden ölçeklendiriyor, `image_iter` mini yığın yükleyicisini kuruyor ve üretici `net_G_img` (`tanh` ile biten) ile ayırt edici `net_D_img` ağlarını örnekliyoruz:

<!--en:e8df3c9c-->
Her iki ağı da $2 \times 10^{-4}$ öğrenme oranı ve 64 yığın boyutuyla 20 dönem boyunca ($\sim 18{,}750$ adım) eğitiyoruz.

<!--en:72ab68e3-->
Eğitimden sonra $\mathcal{N}(0, I_{100})$ dağılımından 30 gizil vektör çekiyor, bunları `net_G_img` ağından geçiriyor ve üretilen giysileri incelemek üzere çıktıları $28 \times 28$ görüntülere yeniden şekillendiriyoruz:

<!--en:d45ca2da-->
Ayrıca `history_img` içindeki dönem başına eleştirmen ve üretici kayıplarını $2\log 2$ ve $\log 2$ referans düzeylerine karşı çiziyoruz:

<!--en:0132f524-->
Üretilen görüntüler tanınabilir giysi silüetlerini (gömlekler, pantolonlar, ayakkabılar, çantalar) yakalar; ancak bir MLP evrişimlerin uzamsal tümevarımsal yanlılığından yoksun olduğu için taneli piksel gürültüsü içerir. 20 dönem sonunda bile ayırt edici kaybının ($\sim 1.05$) kendi denge değeri olan $2\log 2 \approx 1.39$ düzeyinin altında, üretici kaybının ($\sim 1.4$) ise $\log 2 \approx 0.69$ düzeyinin üzerinde kaldığına dikkat edin. İki boyutlu Gauss ortamından farklı olarak, görüntüler üzerinde tek başına kayıp eğrileri kusurlu üretimi ayırt edicinin aşırı öğrenmesinden ayırt edemez (Alıştırma :exref:`ex_gan-finite-sample-critic`) ya da tüm giysi kategorilerinin eşit biçimde kapsanıp kapsanmadığını ortaya koyamaz (Alıştırma :exref:`ex_gan-class-coverage`).

<!--en:30ac03ff-->
## Özet

<!--en:89a0adac-->
Bir üretici çekişmeli ağ, gerçek $x \sim p$ verisini üretilmiş $x' \sim q$ örneklerinden ayıran bir $D$ ayırt edicisi (veya eleştirmeni) ile eşleştirerek açık bir olabilirlik olmaksızın örtük bir $x' = G(z)$ üreticisini eğitir. İkili log kaybı altında en uygun ayırt edici lojiti $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$ log yoğunluk oranını geri kazanır ve en uygun değer fonksiyonu $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ biçimine indirgenir; burada $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$, $m = (p + q)/2$ karışımından çekilen bir örnek ile onun kaynak etiketi arasındaki karşılıklı bilgidir. Üretilen örnekler yüksek güvenle reddedildiğinde ($D(x') \ll 0$), doğrudan minimaks üretici ağırlığı $w_{\textrm{sat}}(x') = \sigma(D(x'))$ üstel olarak sıfırlanırken, doyuma ulaşmayan üretici kaybı $-\mathbb{E}[\log \sigma(D(G(z)))]$ birim değere yakın $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ ağırlığını korur. En uygun bir ayırt ediciye karşı doyuma ulaşmayan kayıp, destek dışı örnekleri ağır biçimde cezalandırırken düşürülen modlara yalnızca sınırlı bir ceza atayan $2\,D_{\textrm{KL}}(m \,\|\, p)$ ıraksamasını azaltır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:a8f99211-->
1. **Fazladan kayıp ve toplamsal sabit.** $\eta = p / (p + q)$ olsun ve $D_{\textrm{b}}(a \,\|\, u)$, parametreleri $a$ ve $u$ olan Bernoulli dağılımları arasındaki KL ıraksamasını göstersin.
    1. Her eleştirmenin $V(D^\star) - V(D) = 2\, \mathbb{E}_{m}\big[D_{\textrm{b}}(\eta \,\|\, \sigma(D))\big]$ eşitliğini sağladığını, dolayısıyla $D^\star$ çözümünün $m$-sıfır ölçülü kümeler dışında :eqref:`eq_gan_V` amacının tek maksimize edicisi olduğunu gösterin.
    1. Sıfırdan farklı her $b \neq 0$ sabiti için $V(D^\star + b) < V(D^\star)$ olduğu sonucuna varın.
    1. $b$ cinsinden ikinci mertebeye kadar seri açılımı yaparak, katsayısı $[0, \tfrac12]$ aralığında olmak üzere

       $$V(D^\star + b) - V(D^\star) = -\frac{b^2}{2} \int \frac{p q}{p + q}\, dx + O(b^3),$$

       bağıntısını gösterin. $p$ ve $q$ neredeyse ayrık olduğunda, sonlu örneklemler $D$ eleştirmeninin toplamsal sabitini ne kadar sıkı biçimde sabitleyebilir?
   :exlabel:`ex_gan-log-loss-game-identifies`

<!--en:df5e90a9-->
1. **Sıfır ölçülü destekler.**
    1. Tek boyutlu $z \in \mathbb{R}$ gizil değişkenine sahip $G(z) = z v + \mu_q$ üreticisi, örneklerini $\mathbb{R}^2$ içinde bir doğru üzerine yerleştirir. İki boyutlu Gauss veri dağılımı $p = \mathcal{N}(\mu_p, A^\top A)$ karşısında her $v$ ve $\mu_q$ için $\mathrm{JS}(p, q) = \log 2$ olduğunu gösterin.
    1. 1000 eğitim noktasının ampirik dağılımı $\hat p$ ve her sürekli $q$ yoğunluğu ($q = p$ dahil) için $\mathrm{JS}(\hat p, q) = \log 2$ olduğunu gösterin.
    1. $\kappa$-Lipschitz bir $D$ eleştirmeni için Kantorovich–Rubinstein ikiliğini (:numref:`sec_mdl-optimal-transport`) kullanarak :eqref:`eq_gan_V` içinde $p$ yerine $\hat p$ koymanın $V(D)$ değerini en fazla $\kappa\, W_1(\hat p, p)$ kadar değiştirdiğini gösterin. Lipschitz sabitini kısıtlamak neden ampirik örnekler üzerinde eğitimi bilgilendirici kılar?
   :exlabel:`ex_gan-measure-zero-supports`

<!--en:39a88df8-->
1. [code] **Doyuma ulaşan eleştirmen etkinleştirmeleri.** ● `make_nets` içindeki sızıntılı ReLU etkinleştirmelerini $\tanh$ birimleriyle ve 5 ile 3 gizli genişlikleriyle değiştirin.
    1. :numref:`subsec_gan_saturation` içindeki doyuma ulaşmayan kolu beş rastgele tohum için yeniden çalıştırın ve son $D_{\textrm{KL}}(q \,\|\, p)$ ile eleştirmen kaybını kaydedin.
    1. Tıkanan bir çalıştırma için gerçek ve üretilmiş örneklerde gizli etkinleştirmeleri ve $\|\nabla_x D(x)\|$ büyüklüğünü inceleyin. Eleştirmenin gizli birimlerinin doyuma ulaşması, doyuma ulaşmayan üretici kaybının toparlanmasını neden engeller?
    1. Hem yakınsamış bir üretici ($q = p$) hem de sabit bir eleştirmen ($D(x) = 0$), $2\log 2$ değerinde bir eleştirmen kaybı verir. Bu bölümdeki hangi tanı ölçütü ikisini birbirinden ayırır?
   :exlabel:`ex_gan-dead-critic`

<!--en:3a3e1670-->
1. [code] **Fashion-MNIST üreticisinin sınıf kapsamı.** ●
    1. Fashion-MNIST üzerinde LeNet (:numref:`sec_lenet`) ağını eğitin, `net_G_img` üreticisinden 1000 örneği sınıflandırın ve tahmin edilen sınıf histogramını birörnek veri dağılımıyla karşılaştırın.
    1. Aynı işlemi 5 ve 40 dönem boyunca eğitilmiş üreticiler için tekrarlayın. Daha uzun eğitim sınıf dağılımını daha birörnek hale getiriyor mu?
    1. Üretilen bazı görüntüler bulanık veya belirsiz olduğunda 10 sınıfa zorunlu sınıflandırma histogramı nasıl yanlı hale getirir? Bulgularınızı mod düşmesiyle (:numref:`subsec_gan_mode_dropping`) ilişkilendirin.
   :exlabel:`ex_gan-class-coverage`

<!--en:ebbd189e-->
1. **Üretici ağırlıkları ve ıraksamaları.** ●● Sabit $D$ eleştirmenine sahip $\mathbb{E}_z[g(D(G(z)))]$ üretici kaybı, $w = -g'$ olmak üzere $-\mathbb{E}_z[w(D)\, \nabla_\theta D(G(z))]$ gradyanına sahiptir. $D$ eleştirmeninin mevcut $q_{\theta_0}$ üreticisi için en uygun log yoğunluk oranı $\lambda = \log(p / q_{\theta_0})$ değerinde tutulduğunu varsayın ve $\rho = e^D = p / q_{\theta_0}$ yazın.
    1. $\int \nabla_\theta q_\theta = 0$ özdeşliğini kullanarak ağırlıksız $\mathbb{E}_z[-D(G(z))]$ ($w = 1$) kaybının $\theta = \theta_0$ noktasında $\nabla_\theta D_{\textrm{KL}}(q_\theta \,\|\, p)$ gradyanına sahip olduğunu gösterin.
    1. $D_f(p \,\|\, q_\theta) = \mathbb{E}_{q_\theta}[f(p/q_\theta)]$ $f$-ıraksaması (:numref:`sec_mdl-f-divergences`) için $\nabla_\theta D_f\big|_{\theta_0} = -\mathbb{E}_z\big[\rho^2 f''(\rho)\, \nabla_\theta D(G(z))\big]$ olduğunu, dolayısıyla bir $w$ ağırlık fonksiyonunun $\rho^2 f''(\rho) = w(\log \rho)$ koşulunu sağlayan $f$-ıraksamasına karşılık geldiğini gösterin.
    1. $w_{\textrm{sat}}$, $w = 1$, $w(t) = e^t$ :cite:`Goodfellow.2016` ve $w_{\textrm{ns}}$ (:citet:`Arjovsky.Bottou.2017` çalışmasındaki Teorem 2.5) ağırlıklarına karşılık gelen ıraksamaları belirleyin.
    1. $p$ dağılımının $K$ adet eşit ayrık modu olduğunda ve $q$ bunlardan yalnızca birini kapsadığında $2\,D_{\textrm{KL}}(m \,\|\, p)$ değerini hesaplamak için :eqref:`eq_gan_ns_divergence` ifadesini kullanın ve $K$ cinsinden büyümesini $D_{\textrm{KL}}(q \,\|\, p) = \log K$ ile karşılaştırın.

   *Stefano Ermon ve Aditya Grover'ın [CS236: Deep Generative Models](https://cs236.stanford.edu) dersinden uyarlanmıştır.*
   :exlabel:`ex_gan-generator-weight-divergences`

<!--en:cf73283c-->
1. [extended] **Sonlu örneklemler ve eleştirmen kapasitesi.** ●● Örneklem boyutu eleştirmen parametrelerinin sayısını $\tilde O(1/\epsilon^2)$ çarpanı kadar aştığında, ampirik eleştirmen değeri anakütle değerinin $\epsilon$ komşuluğunda yoğunlaşır :cite:`Arora.Ge.Liang.ea.2017`. Üreticiyi gerçek veri dağılımına sabitleyin ($G(z) = z A + \mu_p$, yani $q = p$).
    1. $p$ dağılımından alınan $n \in \{100, 1000, 10000\}$ sabit eğitim noktası üzerinde genişliği 4, 16, 128 ve 1024 olan 2 gizli katmanlı eleştirmenler eğitin ($10^{-3}$ öğrenme oranlı Adam, 256 yığın boyutlu 4000 adım). Eğitim kaybı ile taze çekimler üzerindeki anakütle kaybı arasındaki genelleme açığını parametre sayısına karşı çizin.
    1. :numref:`subsec_gan_fashion_mnist` içindeki Fashion-MNIST eleştirmeni $\sim 530{,}000$ parametreye sahiptir ve 60 000 görüntü üzerinde eğitilir. $2\log 2$ altındaki kaybının eğitim kümesinin ezberlenmesini mi yoksa $p$ ile $q$ arasındaki gerçek bir uyuşmazlığı mı yansıttığını denetlemek için Fashion-MNIST test kümesini kullanan bir test tasarlayıp çalıştırın.
   :exlabel:`ex_gan-finite-sample-critic`

<!--en:e52af3d9-->
[Tartışmalar](https://d2l.discourse.group/t/36808)

<!--en:a05054a7-->
Üretici Çekişmeli Ağlar: İki Oyunculu Minimaks Oyunu<br>**örtük üreticiler · ikili log-kayıplı eleştirmen · en uygun log yoğunluk oranı · Jensen–Shannon doyumu · doyuma ulaşmayan kayıp ve mod düşmesi**

<!--en:56791630-->
::: {.slide title="Örtük Üreticiler ve Olabilirliğin Neden Yanıltıcı Olduğu"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:f664bbb6-->
En yüksek olabilirlik kestirimi her eğitim gözleminde $\log q_\theta(x)$ değerini hesaplamayı gerektirirken, **örtük bir üretici** $z \sim \mathcal{N}(0, I_{d_z})$ ile bir $x' = G_\theta(z)$ örnekleme programı aracılığıyla doğrudan bir dağılım tanımlar:

<!--en:84b5fc0e-->
- **Tekil destek ($d_z \ll d_x$):** $d_z = 100$ Gauss sayısını $d_x = 784$ Fashion-MNIST pikseline eşlemek, $q_\theta$ dağılımını $\mathbb{R}^{784}$ üzerinde yoğunluğu (ve hesaplanabilir bir Jacobi determinantı) bulunmayan $100$ boyutlu bir manifold üzerinde yoğunlaştırır.

<!--en:6a399338-->
- **Yüksek olabilirlik $\neq$ gerçekçi örnekler (Theis vd., 2016):** $\tilde{p}(x) = 0.01\,p_{\textrm{data}}(x) + 0.99\,p_{\textrm{noise}}(x)$ karışımı $\log \tilde{p}(x) \ge \log p_{\textrm{data}}(x) - \log 100$ eşitsizliğini sağlar; yani **$99\%$ gürültü** üretirken gerçek dağılımdan en fazla **$4.6$ nat** geride kalır.

<!--en:33c6ce76-->
::: {.slide title="İkili Sınıflandırıcı Aracılığıyla İki Örneklemli Karşılaştırma"}

<!--en:e6b8ea39-->
[Minimaks Mimarisi]{.kicker}

<!--en:6b3b477e-->
Bir alan sınıflandırıcısının eğitim ve test girdileri arasındaki ortak değişken kaymasını saptaması gibi, bir GAN da gerçek veriyi üretilmiş örneklerden ayırmak için ikili bir **ayırt edici (eleştirmen)** $D: \mathcal{X} \to \mathbb{R}$ eğitir:

<!--en:f8be1a3c-->
- **Dengeli karışım protokolü:** $y \sim \textrm{Bernoulli}(\frac{1}{2})$ kaynak etiketini çekin. $y = 1$ ise $x \sim p$ (gerçek veri) örnekleyin; $y = 0$ ise $x' = G(z) \sim q$ (üretici) örnekleyin. Birleştirilmiş örnekler $m(x) = \frac{1}{2}(p(x) + q(x))$ dağılımını izler.

<!--en:ea56a1c0-->
- **Gerçeklik lojiti $D(x)$:** Lojistik sigmoid $\sigma(t) = 1/(1 + e^{-t})$ uygulamak, kısıtsız eleştirmen puanı $D(x)$ değerini sonsal olasılık $P(y = 1 \mid x)$ kestirimine eşler.

<!--en:ab0ade6a-->
- **Dönüşümlü güncellemeler:** $D$ gerçek ve sahte mini yığınları sınıflandırmak için ağırlıklarını günceller; $G$ ise $D$ üzerinden geriye yayılan gradyanları kullanarak ağırlıklarını günceller.

<!--en:63b372d5-->
::: {.slide title="İkili Log Kayıplı Minimaks Amacı"}

<!--en:9f50dd3b-->
[Formülasyon]{.kicker}

<!--en:38aec3d9-->
- **Ayırt edici ($\max_D V(D)$):** Gerçek veri $x \sim p$ üzerinde $D(x) > 0$ ve üretilmiş örnekler $x' \sim q$ üzerinde $D(x') < 0$ olmaya zorlar.

<!--en:0a9d0b37-->
- **Üretici ($\min_G \max_D V(D)$):** Üretilen çekimlerin gerçek veriden ayırt edilemez hale gelmesi için $x' = G(z)$ örneklerini $D$ boyunca yukarı doğru taşır.

<!--en:d291b823-->
- **Rastgele tahmin taban çizgisi ($D = 0$):** Her yerde $\sigma(0) = \frac{1}{2}$ tahmin ederek $V(0) = -2\log 2 \approx -1.386$ değerini verir.

<!--en:1b547b6c-->
::: {.slide title="En Uygun Eleştirmenin Türetilmesi: Log Yoğunluk Oranı"}

<!--en:aa142bcf-->
[Noktasal En Uygunluk]{.kicker}

<!--en:79a7bbe8-->
- **Noktasal ayrışma:** $u = \sigma(D(x)) \in (0, 1)$ koyulduğunda $p(x)\log u + q(x)\log(1 - u)$ ifadesini en üst düzeye çıkarmak $\frac{p(x)}{u} = \frac{q(x)}{1 - u}$ eşitliğini verir.

<!--en:4108d7a4-->
- **Tam log yoğunluk oranı:** Lojistik sigmoidin tersini almak $D^\star(x) = \log(p(x)/q(x)) = \lambda(x)$ bağıntısını geri kazanır.

<!--en:3b68fbc6-->
- **Sabitlenmiş sıfır eşiği:** $D^\star(x) > 0 \iff p(x) > q(x)$ olur ve $D^\star(x) = 0$ eşitliği her yerde ancak ve ancak $q = p$ olduğunda sağlanır.

<!--en:f4d569e0-->
::: {.slide title="Çözümlü Örnek: İki Gauss Dağılımı İçin En Uygun Eleştirmen"}

<!--en:310792c1-->
[Analitik Sezgi]{.kicker}

<!--en:5ed205f8-->
- **Eşit varyanslı kayma ($p = \mathcal{N}(0, 1)$, $q = \mathcal{N}(\mu, 1)$):** İkinci dereceden $x^2/2$ terimleri birbirini götürür ve geriye $x = \mu/2$ orta noktasında işaret değiştiren **afin** bir eleştirmen kalır.

<!--en:21d18887-->
- **Eşit olmayan kovaryanslar ($\Sigma_p \neq \Sigma_q$):** Log yoğunluk oranı $-\frac{1}{2}x^\top(\Sigma_p^{-1} - \Sigma_q^{-1})x$ ikinci dereceden terimini korur; bu da **doğrusal olmayan** bir sinir ağı (örneğin sızıntılı ReLU MLP) gerektirir.

<!--en:002f7b06-->
::: {.slide title="Minimaks Değeri ve Jensen–Shannon Iraksaması"}

<!--en:dc61838f-->
[Anakütle Amacı]{.kicker}

<!--en:42b3708c-->
- **$\sigma(D^\star) = \frac{p}{2m}$ yerine koyma:** $m = \frac{1}{2}(p + q)$ karışımıyla en uygun değer fonksiyonu **Jensen–Shannon ıraksaması** $\mathrm{JS}(p, q)$ ifadesine indirgenir.

<!--en:d9e766ad-->
- **Tekil küresel denge ($q = p$):** Eşitlik yalnızca $q = p$ durumunda sağlanmak üzere $\mathrm{JS}(p, q) \ge 0$ olduğundan, $\max_D V(D)$ değerini en aza indirmek $-2\log 2$ değerinde $q = p$ çözümünü tekil olarak geri kazanır.

<!--en:4a441158-->
::: {.slide title="Bilgi Kuramsal Bakış ve JS Doyumu"}

<!--en:203f9717-->
[Ayrık Destek Tehlikesi]{.kicker}

<!--en:6151a0e5-->
- **Karşılıklı bilgi özdeşliği:** $\mathrm{JS}(p, q)$, bir $x \sim m$ çekimi ile onun ikili kaynak etiketi $y \in \{0, 1\}$ arasındaki karşılıklı bilgi $I(x; y)$ değerine eşittir.

<!--en:dde14054-->
- **$\mathrm{JS}$ yüksek boyutlarda neden doyuma ulaşır:** $p$ ve $q$ ayrık düşük boyutlu manifoldlar üzerinde yer aldığında her örnek kendi $y$ etiketini kesin olarak açığa çıkarır; bu da $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ nat değerini sıfır eğimle sabitler.

<!--en:9d7abb0f-->
::: {.slide title="Doyuma Ulaşan ve Doyuma Ulaşmayan Üretici Gradyanları"}

<!--en:e20a71f9-->
[Gradyan Yeniden Ölçeklendirme]{.kicker}

<!--en:2a48655e-->
Uygulamada üretici, sabit bir $D$ eleştirmenine karşı gradyan adımı atar. Her iki üretici kaybı da her bir $x' = G_\theta(z)$ örneğini aynı uzamsal $\nabla_\theta D(G_\theta(z))$ yönü boyunca iter ve yalnızca skaler ağırlıkları bakımından ayrışır:

<!--en:35cfc4ae-->
- **Doyuma ulaşan minimaks kaybı** ($\min_\theta \mathbb{E}_z[\log \sigma(-D(x'))]$):
  $$\nabla_\theta \mathcal{L}_{\textrm{sat}} = -\mathbb{E}_z\Big[\underbrace{\sigma(D(x'))}_{w_{\textrm{sat}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  $D$ eleştirmeni $x'$ örneğini reddettiğinde ($D(x') \ll 0$), $w_{\textrm{sat}}(x') \approx e^{D(x')} \to 0$ olur.

<!--en:b99296f0-->
- **Doyuma ulaşmayan kayıp** ($\min_\theta -\mathbb{E}_z[\log \sigma(D(x'))]$):
  $$\nabla_\theta \mathcal{L}_{\textrm{ns}} = -\mathbb{E}_z\Big[\underbrace{\sigma(-D(x'))}_{w_{\textrm{ns}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  Reddedilen örnekler için $w_{\textrm{ns}}(x') \to 1$ olur ($w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$; $D = -3$ değerinde $20\times$ ve $D = -5$ değerinde $148\times$ daha fazla ağırlık verir).

<!--en:daae955c-->
::: {.slide title="Doyuma Ulaşmayan Kaybın Etkin Iraksaması"}

<!--en:e6be057a-->
[Yumuşatılmış Ters KL]{.kicker}

<!--en:76ab0b59-->
- **Zarf teoremi özdeşliği:** $D = \lambda = \log(p/q)$ noktasında $-\log\sigma(D) = -D - \log\sigma(-D)$ bağıntısı kullanıldığında, doyuma ulaşmayan üretici kaybı **yumuşatılmış ters KL** $2\,D_{\textrm{KL}}(m \,\|\, p)$ büyüklüğünü azaltır.

<!--en:552f0a4f-->
- **Bakışımsız ceza:** Sahte örnekler ($p = 0$ iken $q > 0$) **sonsuz** maliyet doğururken ($m\log(m/0) = \infty$), düşürülen veri modları ($p > 0$ iken $q = 0$) yalnızca sonlu bir $\tfrac{p}{2}\log\tfrac{1}{2}$ integral içi terimi üretir; dolayısıyla iki moddan birini düşürmenin maliyeti yalnızca $\approx 0.26$ nat olur.

<!--en:8af4142d-->
::: {.slide title="Mod Düşmesi: Yarı Veri Kaybı Neden Ucuzdur?"}

<!--en:596f0a96-->
[Hata Modu Analizi]{.kicker}

<!--en:9fb666c0-->
- **2 eşit moddan 1 tanesini düşürme (mod 1 üzerinde $q = 2p$, mod 2 üzerinde $q = 0$):**
  - En yüksek olabilirlik $D_{\textrm{KL}}(p \,\|\, q) = \infty$ bir modun düşürülmesini kesin olarak yasaklar.
  - Doyuma ulaşmayan GAN, veri kümesinin yarısını düşürmek için yalnızca $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.262$ nat (ve $\mathrm{JS} \approx 0.216$ nat) ceza keser.

<!--en:597c5f0a-->
- **Sıfır yerel geri çağırıcı gradyan:** Kapsanan mod üzerinde $D^\star(x) = \log(p/2p) = -\log 2$, $\operatorname{supp}(q)$ boyunca sabittir; bu nedenle $\nabla_x D^\star(G(z)) = \mathbf{0}$ eksik moda doğru hiçbir çekim sağlamaz.

<!--en:7144e1dc-->
::: {.slide title="Dönüşümlü Eleştirmen ve Üretici Adımlarının Gerçekleştirimi" layout="tight"}

<!--en:873e9ee9-->
[Çerçeve Gerçekleştirimi]{.kicker}

<!--en:fc334844-->
`update_D`, `net_G` içine gradyan akmaması için üretilen örnekleri ayırırken, `update_G` fonksiyonu `net_D` ağının yarım adımından sonra eleştirmen puanlarını yeniden hesaplar ve hedef etiket $1$ ile doyuma ulaşmayan çapraz entropiyi en aza indirir:

<!--en:5b36c026-->
::: {.slide title="Dönüşümlü Eleştirmen ve Üretici Adımlarının Gerçekleştirimi (Devamı)" layout="tight"}

<!--en:873e9ee9-2-->
[Çerçeve Gerçekleştirimi]{.kicker}

<!--en:2b503990-->
::: {.slide title="Dönüşümlü GAN Eğitim Döngüsü" only="pytorch"}

<!--en:d7e2024d-->
[Eğitim Altyapısı]{.kicker}

<!--en:f84e15b8-->
`train_gan`, birinci moment kestirimlerinin değişen rakibe hızla uyum sağlaması için azaltılmış momentumlu $\beta_1 = 0.5$ Adam (Radford vd., 2015) kullanarak mini yığınlar boyunca `update_D` ve `step_G` adımlarını dönüşümlü olarak çalıştırır:

<!--en:3d9ecd5c-->
::: {.slide title="Dönüşümlü GAN Eğitim Döngüsü (Devamı)" only="pytorch"}

<!--en:d7e2024d-2-->
[Eğitim Altyapısı]{.kicker}

<!--en:c0087243-->
Her mini yığın taze gizil vektörler çeker, bir eleştirmen adımı ve bir üretici adımı atar ve cihaz üzerinde kayıpları toplar:

<!--en:6908984b-->
::: {.slide title="Dönüşümlü GAN Eğitim Döngüsü" only="jax"}

<!--en:d7e2024d-3-->
[Eğitim Altyapısı]{.kicker}

<!--en:f84e15b8-2-->
`train_gan`, birinci moment kestirimlerinin değişen rakibe hızla uyum sağlaması için azaltılmış momentumlu $\beta_1 = 0.5$ Adam (Radford vd., 2015) kullanarak mini yığınlar boyunca `update_D` ve `step_G` adımlarını dönüşümlü olarak çalıştırır:

<!--en:9a58562a-->
::: {.slide title="Dönüşümlü GAN Eğitim Döngüsü (Devamı)" only="jax"}

<!--en:d7e2024d-4-->
[Eğitim Altyapısı]{.kicker}

<!--en:c0087243-2-->
Her mini yığın taze gizil vektörler çeker, bir eleştirmen adımı ve bir üretici adımı atar ve cihaz üzerinde kayıpları toplar:

<!--en:39216bea-->
::: {.slide title="Karşılaştırma Ölçütü 1: 2B Eğik Gauss Üzerinde Doğrusal Üretici"}

<!--en:e3a422f9-->
[Kapalı Biçimli Doğrulama]{.kicker}

<!--en:1baf7ead-->
Kuramsal öngörüleri nicel olarak sınamak için $p = \mathcal{N}(b, A^\top A)$ olacak şekilde $x = zA + b$ ($z \sim \mathcal{N}(0, I_2)$) bağıntısından $1{,}000$ nokta üretilir ve tek katmanlı doğrusal $G(z) = zA_q + \mu_q$ ağı eğitilir:

<!--en:4ab4f9f3-->
- **Tam kapalı biçimli Gauss $q$:** $G$ doğrusal olduğundan, eğitim hiçbir zaman $q(x)$ yoğunluğunu hesaplamasa bile $q = \mathcal{N}(\mu_q, A_q^\top A_q)$ her eğitim adımında tam bir ortalamaya ve kovaryansa sahiptir.

<!--en:7761c022-->
- **Doğrusal olmayan eleştirmen gereksinimi:** $\Sigma_p \neq \Sigma_q$ olduğundan gerçek log yoğunluk oranı $\lambda(x) = \log(p(x)/q(x))$, $x$ cinsinden ikinci derecedendir ve 3 katmanlı sızıntılı ReLU MLP eleştirmeni ($2 \to 16 \to 16 \to 1$, eğim $0.2$) gerektirir.

<!--en:0627d10f-->
::: {.slide title="2B Gauss Dağılımında Dengeye Yakınsama"}

<!--en:63718f6d-->
[Ampirik Doğrulama]{.kicker}

<!--en:0246a421-->
Yığın boyutu $8$ ile $20$ dönem boyunca yapılan eğitim (eleştirmenin kendi en iyi tepkisini izlemesi için `lr_D = 0.05`, `lr_G = 0.005`), her iki kaybı da $10$ dönem içinde kuramsal denge değerlerine ulaştırır:

<!--en:515b310e-->
- **Denge kayıp düzeyleri:** Eleştirmen kaybı $-V(D)$, $2\log 2 \approx 1.386$ rastgele tahmin düzeyine yükselir ve üretici kaybı $\log 2 \approx 0.693$ değerine yerleşir.

<!--en:555f43b4-->
- **Nat cinsinden tam uyum:** Kapalı biçimli çok değişkenli Gauss KL ıraksamasının hesaplanması, $D_{\textrm{KL}}(q \,\|\, p)$ değerinin ilklemedeki $7.5\text{--}7.9$ nat aralığından $0.02\text{--}0.06$ nat düzeyine düştüğünü doğrular:

<!--en:e982d74e-->
::: {.slide title="Eğitilmiş Eleştirmen log(p/q) Oranını Geri Kazanır mı?"}

<!--en:94749d80-->
[Yoğunluk Oranının Denetlenmesi]{.kicker}

<!--en:e9aef6fa-->
Kaydırılmış bir $q$ üreticisini ($D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ nat) dondurup buna karşı taze bir sızıntılı ReLU eleştirmenini $2{,}000$ adım boyunca eğitmek, $D(x)$ çıktısının analitik log yoğunluk oranı $\lambda(x) = \log(p(x)/q(x))$ ifadesini geri kazanıp kazanmadığını sınar:

<!--en:cb51a299-->
- **Örneklerin örtüştüğü bölgede yüksek doğruluk:** $200$ gerçek ve $200$ üretilmiş nokta boyunca $D(x)$, $\lambda(x)$ değerini $\approx 0.98$ korelasyon ve $R^2 > 0.90$ açıklanan varyans ile izler:

<!--en:a05c970d-->
- **Aşırı negatif kuyruklar neden düzleşir ($\lambda \ll 0$):** Parçalı doğrusal sızıntılı ReLU ağı kuyruklara doğru ikinci dereceden değil doğrusal olarak dışdeğerleme yapar ve $D(x') \ll 0$ olduğunda eleştirmenin log kaybı gradyanı $\sigma(D(x')) \approx e^{D(x')}$ sıfırlanır.

<!--en:4a7f9131-->
::: {.slide title="Uzak Başlangıçta Doyuma Ulaşan ve Ulaşmayan Kayıp"}

<!--en:337d8cee-->
[Denetimli Çıkarma Çalışması]{.kicker}

<!--en:4cf9c11d-->
Başlangıçtaki üretici kaydırmasını $(-6, 6)$ kadar değiştirmek, $q$ dağılımını veriden yaklaşık $8$ birim uzağa yerleştirir ($D_{\textrm{KL}}(q \,\|\, p) \approx 345$ nat). Özdeş mini yığınlar altında üçer tohum çalıştırmak üretici ağırlığının etkisini yalıtır:

<!--en:f3f1e1fe-->
- Dönem $2$ itibarıyla her iki eleştirmen de uzaktaki bulutları kolayca ayırır ($D(x') \ll 0$, eleştirmen kaybı $\approx 0$).

<!--en:0bffb05a-->
- **Doyuma ulaşan üretici ($w_{\textrm{sat}} = \sigma(D(x')) \approx 0$):** Başlangıç noktasının yakınında tamamen tıkanır (20 dönem sonra bile $335\text{--}340$ nat).

<!--en:4649e9b3-->
- **Doyuma ulaşmayan üretici ($w_{\textrm{ns}} = \sigma(-D(x')) \approx 1$):** Sızıntılı ReLU eleştirmeninin uzamsal eğimi $\nabla_x D(x')$ bilgisini korur ve natın birkaç yüzde biri yakınlığa yakınsar.

<!--en:7891f162-->
::: {.slide title="Ölçeği Büyütme: Fashion-MNIST Görüntülerinde MLP GAN"}

<!--en:70f46527-->
[Yüksek Boyutlu Bireşim]{.kicker}

<!--en:1ba5b30c-->
$60{,}000$ Fashion-MNIST görüntüsü ($[-1, 1]$ aralığına ölçeklendirilmiş $28 \times 28 = 784$ piksel) üzerinde sızıntılı ReLU MLP ağları ($G$: $\tanh$ ile $100 \to 256 \to 512 \to 784$; $D$: $784 \to 512 \to 256 \to 1$) $20$ dönem boyunca eğitilir (Adam $\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$, yığın boyutu $64$):

<!--en:8f3d8f35-->
- **Görsel kalite:** MLP üreticisi tanınabilir giysi silüetlerini (pantolonlar, gömlekler, ayakkabılar, çantalar) yakalar; ancak yoğun katmanlar 2B uzamsal yerelliği göz ardı ettiği için dokular taneli pikseller içerir.

<!--en:9c52226f-->
- **Dengeden kalıcı fark:** $20$ dönem sonra eleştirmen kaybı ($\sim 1.05$) $2\log 2 \approx 1.39$ değerinin altında, üretici kaybı ($\sim 1.4$) ise $\log 2 \approx 0.69$ değerinin üzerinde kalır.

<!--en:44c64906-->
- **Tanısal belirsizlik:** Kapalı biçimli yoğunluklar olmadan tek başına kayıp eğrileri, kusurlu üretimi eleştirmen ezberlemesinden veya düşürülen giysi sınıflarından ayırt edemez.

<!--en:443611b0-->
::: {.slide title="Kavram Kontrolü: En Uygun Eleştirmenler ve Gradyan Ağırlıkları"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:c0662d79-->
Klasik minimaks GAN analizine ilişkin anlayışınızı sınayın:

<!--en:5b39da61-->
1. **Gradyan ağırlık oranı:** Üretilmiş bir örnek $D(x') = -5$ ayırt edici lojiti alıyor. Doyuma ulaşmayan kayıp altındaki örnek başına gradyan ağırlığı, doyuma ulaşan minimaks kaybı altındakinden kaç kat daha büyüktür?

<!--en:503d8f60-->
2. **Denge eleştirmen kaybını okuma:** Bir eğitim çalıştırmasının sonunda ayırt edici kaybı $2\log 2 \approx 1.386$ okunuyor. Bu durum üretici dağılımı $q$ ile veri dağılımı $p$ arasında tam eşleşme olduğunu kanıtlar mı?

<!--en:bb3f1034-->
3. **Doyuma ulaşan eleştirmen gizli birimleri:** Uzak başlangıçlı Gauss probleminde eleştirmenin sızıntılı ReLU etkinleştirmelerini $\tanh$ birimleriyle değiştirirseniz, doyuma ulaşmayan üretici bile neden tıkanır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:e9aab23e-->
1. Ağırlık oranı $\frac{w_{\textrm{ns}}(x')}{w_{\textrm{sat}}(x')} = \frac{\sigma(-D(x'))}{\sigma(D(x'))}$ $= e^{-D(x')} = e^5 \approx \mathbf{148.4\times}$ olur ($D(x') = -3$ değerinde ise $e^3 \approx 20.1\times$).

<!--en:aa6408b7-->
2. **Hayır.** Sabit sıfır çıktılı herhangi bir $D(x) = 0$ eleştirmeni (örneğin yeterince eğitilmemiş, ölü veya ağır cezalandırılmış bir eleştirmen), $q$ dağılımı $p$ dağılımından ne kadar uzakta olursa olsun $2\log 2$ kaybına ulaşır. Örnekleri veya öznitelik uzaklıklarını doğrudan değerlendirmeniz gerekir.

<!--en:8b4e2c35-->
3. Doyuma ulaşmayan $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ ağırlığı yalnızca uzamsal gradyan $\nabla_\theta D(G_\theta(z))$ değerini yeniden ölçeklendirir. Eleştirmenin iç $\tanh$ gizli birimleri $\pm 1$ değerlerinde doyuma ulaşırsa $\nabla_x D(x') \approx \mathbf{0}$ ve $1 \times \mathbf{0} = \mathbf{0}$ olur.

<!--en:bd595cb9-->
::: {.slide title="Özet: Klasik Minimaks GAN Çerçevesi"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:b2deb230-->
| Kavram / bileşen | Matematiksel ifade | Denge / aralık | Uygulamadaki rolü ve tuzaklar |

<!--en:a5240a60-->
| **Minimaks değer fonksiyonu** | $V(D) = \mathbb{E}_p[\log\sigma(D(x))] + \mathbb{E}_q[\log\sigma(-D(x'))]$ | $V(D^\star) = -2\log 2 \approx -1.386$ | Dengeli gerçek/sahte çekimler üzerinde ikili çapraz entropi |

<!--en:c4d5fb5c-->
| **En uygun eleştirmen lojiti** | $D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$ | $D^\star(x) = 0 \iff q(x) = p(x)$ | Yalnızca örneklerden log yoğunluk oranını kestirir |

<!--en:254f73a9-->
| **Anakütle ıraksaması** | $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ | $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ | Destekler ayrık olduğunda $\log 2$ değerinde doyuma ulaşır |

<!--en:90e38f4d-->
| **Doyuma ulaşan $G$ ağırlığı** | $w_{\textrm{sat}}(x') = \sigma(D(x'))$ | $D = 0$ iken $w_{\textrm{sat}} = \frac{1}{2}$ | $D(x') \ll 0$ iken $e^{D(x')} \to 0$ hızıyla azalır; veriden uzakta tıkanır |

<!--en:28de8998-->
| **Doyuma ulaşmayan $G$ kaybı** | $-\mathbb{E}_z[\log\sigma(D(G(z)))]$, $\;w_{\textrm{ns}}(x') = \sigma(-D(x'))$ | $D^\star$ noktasında $2\,D_{\textrm{KL}}(m \,\|\, p)$ azaltır | $D(x') \ll 0$ iken birim ağırlığı korur; uygulamada standarttır |

<!--en:96f1a3b9-->
| **Mod düşmesi** | $q$, $p$ modlarının bir alt kümesini kapsar | $p$ dağılımının yarısı yalnızca $\approx 0.26$ nat tutar | Kapsanan modlarda $\nabla_x D^\star = \mathbf{0}$ eksik modlara çekim sağlamaz |
