<!--en:99d95690-->
# Gizil Değişkenler, EM ve ELBO

<!--en:de44f430-->
:numref:`sec_mdl-maximum_likelihood` içinde karşılaştığımız her olabilirlik, her gözlem için bir çarpan içeren temiz bir çarpımdı; böylece logaritma almak onu terim terim türevini alabildiğimiz bir toplama dönüştürüyordu. Bu kolaylık sessiz bir varsayıma dayanıyordu: modelin ürettiği her şeyi gözlemleyebildiğimiz varsayımına.

<!--en:86822ac4-->
Uygulamada verinin kritik bir parçasını çoğu zaman gözden kaçırırız. İki ayrı anakütleden, birinden $300$ ve diğerinden $200$ olmak üzere toplam $500$ ölçüm topladığınızı, ancak hangi ölçümü hangi anakütlenin ürettiğini kimsenin kaydetmediğini fark ettiğinizi düşünün. Bu etiketler korunmuş olsaydı modeli uydurmak her anakütle için tek bir satır sürerdi: bir karışım oranı, bir ortalama ve bir varyans. Etiketler olmadığında ise her ölçümün olasılığı, gelmiş olabileceği iki anakütle üzerinden alınan bir toplama dönüşür. Ne yazık ki toplamın logaritması parçalanmaz; her parametre her terimin içinde birbirine dolanır ve gradyanı sıfıra eşitlemek kapalı biçimli çözümü olmayan denklemler bırakır. Aynı engel, bir model gözlemleri gizli bir yapı üzerinden açıkladığında her zaman ortaya çıkar: bir müşterinin kümesi, bir belgenin konusu veya bir üreticinin görüntüye dönüştürdüğü rastgele kod. Gözlemlenmeyen bu tür niceliklere *gizil değişkenler* (latent variables) denir.

<!--en:55750c2b-->
Bu bölümün temel fikri basit ve şaşırtıcı ölçüde etkilidir: göremediğimiz şeyi kesin etiketler yerine olasılıklar kullanarak tahmin etmek, ardından bu yumuşak tahminler gerçek veriymiş gibi modeli uydurmak. Bu fikrin işe yaramasını sağlayan şey, tahminimizin doğru olmak zorunda bile olmamasıdır. *Herhangi* bir olasılıksal tahmin için ortaya çıkan kolay amaç fonksiyonu gerçek log-olabilirliğin altında kalır ve tahmin tam olarak gizli etiketler üzerindeki sonsal dağılıma eşit olduğunda log-olabilirliğe değer. Akılda tutulması gereken temel sonuç bu alt sınırdır. Beklenti-maksimizasyon (EM) bu sınıra doğrudan tırmanırken, varyasyonel çıkarım ve varyasyonel otokodlayıcılar tam sonsal dağılıma ulaşılamadığında ona yaklaşık olarak tırmanır.

<!--en:ba5cfc29-->
Bu tek fikri baştan sona geliştireceğiz: önce karışım modellerini kuracak, ardından alt sınırı türetip aradaki farkı ölçecek ve son olarak ortaya çıkan algoritmayı $500$ noktamız üzerinde, bir kez her iki anakütleyi de geri kazandığı bir başlangıç noktasından, bir kez de takılıp kaldığı simetrik bir başlangıçtan çalıştıracağız.

<!--en:7861a543-->
## Karışım Modelleri

<!--en:430bb585-->
Bu kayıp etiket bulmacasını sembollere dökelim. Bir $z$ gizil değişkenine sahip olasılıksal bir model, gizli ve gözlemlenen nicelikler üzerinde bir bileşik dağılım tanımlar:

<!--en:0ea4afaa-->
bunlardan yalnızca $x$'i gözlemleriz. Gerçekte gördüğümüz verinin olabilirliğini hesaplamak için gizli değişkenin tüm olası değerleri üzerinden toplam almamız (veya $z$ sürekli olduğunda integral almamız) gerekir; bu da *marjinal* olabilirliği verir:

<!--en:5bae3ffe-->
Sözlü olarak ifade edersek, modelin $x$ için verdiği olasılık, gizli değişkenin her bir değeri için bir terim olmak üzere modelin $x$'i üretmiş olabileceği tüm yolları toplar.

<!--en:394f126e-->
Bunun standart örneği **Gauss karışım modelidir** (GMM). Burada $z \in \{1,\ldots,K\}$ gizil değişkeni $\pi_k$ karışım olasılığıyla $k$ bileşenini seçer ve gözlem ardından o bileşenin Gauss dağılımından çekilir: $x \mid z{=}k \sim \mathcal{N}(\mu_k, \sigma_k^2)$. $n$ gözlem bir araya getirildiğinde negatif log-olabilirlik (NLL) şöyledir:

<!--en:53ef384b-->
Tüm güçlük, logaritmanın *içinde* duran toplamdan kaynaklanır. Logaritma karışımda durur ve aksi halde üstel fonksiyonu götürüp basit bir ikinci dereceden ifade bırakacağı tekil Gauss yoğunluklarına hiç ulaşamaz. Bunu *tam verili* problemle karşılaştırın: bir kâhin bize her $z_i$ etiketini verseydi, olabilirlik bileşenlere göre temizce ayrılır ve maksimum olabilirlik zaten bildiğimiz tahmin edicilere indirgenirdi. Her $\pi_k$ karışım ağırlığı, tıpkı :numref:`sec_mdl-maximum_likelihood` içindeki yazı-tura yanlılık tahmin edicisi $\hat\theta = n_H/n$ gibi $k$ bileşenine ait noktaların oranı olur; $\mu_k$ ve $\sigma_k^2$ ise bu noktaların olağan örneklem ortalaması ve varyansı olurdu. Problem yalnızca etiketler eksik olduğunda zorlaştığından doğal bir strateji kendini gösterir: eksik etiketleri olasılıklar olarak tahmin et, ardından kolay tam verili problemi çöz.

<!--en:b828adc4-->
Böyle bir olasılıksal tahmin tek bir nokta için neye benzer? Eşit ağırlıklı $\mathcal{N}(-1, 1)$ ve $\mathcal{N}(1, 1)$ bileşenleri altında $x = 0.5$ noktasındaki tek bir gözlemi ele alalım. Bu bileşenlerin $x = 0.5$ noktasındaki yoğunlukları $e^{-(1.5)^2/2} = e^{-1.125}$ ve $e^{-(0.5)^2/2} = e^{-0.125}$ ile orantılıdır; dolayısıyla Bayes kuralı sol bileşene şu sonsal olasılığı atar:

<!--en:8a5b272b-->
Kesin bir seçimi zorlamak yerine Bayes kuralı noktayı iki bileşen arasında $27\%$ ile $73\%$ oranında paylaştırır. Gözlemi sağa doğru uzağa, sözgelimi $x = 3$ noktasına taşıdığımızda sonsal dağılım noktanın sağ bileşene ait olduğundan $99.8\%$ emin hale gelir; orta nokta olan $x = 0$ değerine koyduğumuzda ise paylaşım $50\%$–$50\%$ eşit olur. Yumuşak tahmin, verinin net olduğu yerde kendinden emin, bileşenlerin örtüştüğü yerde ise yerinde bir kararsızlık içindedir (:numref:`fig_mdl-prob-soft-resp`).

<!--en:2570b233-->
![Eşit ağırlıklı iki bileşen $\mathcal{N}(-1,1)$ ve $\mathcal{N}(1,1)$ için yoğunluk yüksekliklerinin oranı olarak yumuşak atama. (a) $x=0.5$ noktasında yoğunluklar $h_1$ ve $h_2$ yüksekliklerine sahiptir ve sol bileşen $r_1=h_1/(h_1+h_2)=0.27$ payını alır. (b) İki sonsal olasılık $r_1(x)$ ve $r_2(x)$: $x=0$ noktasında eşit bölüşüm, $x=0.5$ noktasında $0.27$ ile $0.73$ ve $x=3$ noktasında sağ bileşen için $0.998$.](../img/mdl-prob-soft-resp.svg)

<!--en:fad3c258-->
## Kanıt Alt Sınırı

<!--en:8d71fdf4-->
Bu sezgisel stratejiyi matematiksel güvenceli bir algoritmaya dönüştürmek için logaritmanın toplamın içine geri girdiği bir log-olabilirlik alt sınırı kurarız. $q(z)$, yumuşak tahminimizi temsil eden, gizil değişken üzerindeki *herhangi* bir olasılık dağılımı olsun. Marjinal olabilirliğin içinde $q(z)$ ile çarpıp böler ve Jensen eşitsizliğini uygularız: logaritma içbükey olduğundan $\log \mathbb{E}[\cdot] \ge \mathbb{E}[\log(\cdot)]$ eşitsizliği sağlanır (:numref:`subsec_mdl-jensen`). Buradan şu sonuç elde edilir:

<!--en:15a82d7d-->
Burada toplamlar $q(z) > 0$ olan tüm $z$ değerleri üzerinden alınır. Eğer $q$ dağılımı bileşik dağılımın pozitif olduğu bazı $z$ değerlerine sıfır olasılık verirse ilk eşitlik yalnızca $\ge$ işaretine dönüşür, dolayısıyla alt sınır geçerliliğini korur. $p(x\mid\boldsymbol{\theta})$ marjinalinin, $z$ gizil değişkeni için :numref:`subsec_mdl-map` içindeki Bayes kuralının paydası olan $P(X)$ kanıtının model parametreleri için oynadığı rolün aynısını oynadığına dikkat edin: gözlemlenmeyen her şey üzerinden toplam alındıktan sonra gözlemlenen verinin olasılığıdır. Bu nedenle buna da *kanıt* (evidence), sağ taraftaki $\mathcal{L}(q, \boldsymbol{\theta})$ ifadesine ise **kanıt alt sınırı** (**ELBO**) denir. Oranın logaritmasını ayırmak ELBO'yu iki şeffaf parçaya böler:

<!--en:b7a8d92b-->
İlk terim, yumuşak $q$ tahmini üzerinden ortalaması alınmış kolay amaç fonksiyonumuz olan beklenen *tam verili* log-olabilirliktir. İkinci terim ise tahminin entropisidir ve $\boldsymbol{\theta}$ parametresine hiç bağlı değildir. Daha da iyisi, ELBO ile gerçek log-olabilirlik arasındaki tam farkı ölçebiliriz: bu fark bir KL ıraksamasıdır ve hem EM hem de varyasyonel çıkarım bu tek özdeşliğe dayanır.

<!--en:6d599390-->
**Önerme (ELBO farkı bir KL ıraksamasıdır).** *Her $\boldsymbol{\theta}$ ve $p(z\mid x,\boldsymbol{\theta})$ sonsal dağılımının desteği dışına kütle koymayan her $q$ dağılımı için,*

<!--en:1b8e7035-->
*Dolayısıyla $\mathcal{L}(q,\boldsymbol{\theta}) \le \log p(x\mid\boldsymbol{\theta})$ eşitsizliği sağlanır ve eşitlik ancak ve ancak $q$ dağılımı $p(z\mid x,\boldsymbol{\theta})$ sonsal dağılımına eşit olduğunda geçerlidir.*

<!--en:d52523c1-->
**İspat.** Bayes kuralını, yani $p(z\mid x,\boldsymbol{\theta}) = p(x,z\mid\boldsymbol{\theta})/p(x\mid\boldsymbol{\theta})$ bağıntısını doğrudan KL ıraksamasının tanımında yerine koyalım:

<!--en:42c05bfb-->
burada $\log p(x\mid\boldsymbol{\theta})$ ifadesi $z$'ye bağlı olmadığından beklentinin dışına doğrudan çıkar. Terimleri yeniden düzenlemek :eqref:`eq_mdl-elbo-gap` ile verilen bağıntıyı verir. Gibbs eşitsizliği uyarınca (:numref:`subsec_mdl-max-entropy-derivation`), KL ıraksaması her zaman negatif değildir ve ancak ve ancak iki argümanı birbirine eşit olduğunda sıfır olur. $\blacksquare$

<!--en:f9d09604-->
Bu özdeşliği bir önceki alt bölümdeki somut $x = 0.5$ örneğimiz üzerinde kontrol edelim. Orada gerçek log-kanıt $\log p(x) = -1.42$ değerindedir. Kararsız $q = (\tfrac{1}{2}, \tfrac{1}{2})$ tahminini kullanırsak ELBO $-1.54$ çıkar ve eksik kalan $0.12$ nat, $(\tfrac{1}{2}, \tfrac{1}{2})$ dağılımından $(0.27, 0.73)$ sonsal dağılımına olan tam KL ıraksamasıdır. Başka bir deyişle, alt sınır log-kanıttan yalnızca tahminimiz ile gerçek sonsal dağılım arasındaki uyumsuzluk kadar geri kalır; başka hiçbir şeyden değil. :numref:`fig_mdl-prob-elbo` bu alt sınırın $\boldsymbol{\theta}$ değiştikçe nasıl davrandığını gösterir.

<!--en:2d31f30c-->
![Kanıt ve alt sınırı. Sabit bir $q$ tahmini için $\mathcal{L}(q,\theta)$ ELBO eğrisi her $\theta$ değerinde $\log p(x\mid\theta)$ kanıtının altında kalır ve eğriler arasındaki dikey fark $q$ dağılımından $p(z\mid x,\theta)$ sonsal dağılımına olan KL ıraksamasıdır. EM algoritmasında E-adımı, mevcut $\theta^{(t)}$ noktasında $q$ dağılımını sonsal dağılıma eşitleyerek aradaki farkı kapatır ve alt sınırın orada kanıta değmesini sağlar; M-adımı ise alt sınırı tepe noktası $\theta^{(t+1)}$ değerine kadar tırmanır. Alt sınır $\theta^{(t)}$ noktasında kanıta değdiği ve hiçbir zaman onun üzerine çıkmadığı için, $\theta^{(t+1)}$ noktasındaki kanıtın en az $\theta^{(t)}$ noktasındaki kadar yüksek olması garanti edilir.](../img/mdl-prob-elbo.svg)

<!--en:c259d428-->
## Beklenti-Maksimizasyon

<!--en:896b4d10-->
ELBO özdeşliği, zor optimizasyon problemimizi $\mathcal{L}(q, \boldsymbol{\theta})$ üzerinde **koordinat çıkışına** (coordinate ascent) dönüştürür: argümanlardan birini sabit tutarken diğerine göre maksimize eder, rolleri değiştirir ve bunu tekrarlarız. Bağımsız gözlemlerden oluşan bir $X = \{x_1,\ldots,x_n\}$ veri kümesi verildiğinde alt sınır her gözleme ayrı ayrı uygulanır ve her veri noktası için bir $q_i$ tahminiyle veri kümesi boyunca toplanır. **Beklenti-maksimizasyon** (EM) algoritması bu iki koordinat arasında dönüşümlü olarak ilerler :cite:`Dempster.Laird.Rubin.1977`:

<!--en:787bd987-->
* **E-adımı.** $\boldsymbol{\theta}^{(t)}$ parametresini sabit tutar ve $q_i$ tahminleri üzerinden maksimize ederiz. :eqref:`eq_mdl-elbo-gap` içindeki eşitlik koşulu uyarınca her nokta için en uygun seçim, o noktanın tam sonsal dağılımı olan $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$ dağılımıdır. Bu seçim her KL farkını sıfıra indirir ve alt sınırı mevcut parametrelerde *sıkı* hale getirir: $\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X\mid\boldsymbol{\theta}^{(t)})$.

<!--en:00938340-->
* **M-adımı.** $q_i^{(t)}$ tahminlerini sabit tutar ve $\boldsymbol{\theta}$ parametreleri üzerinden maksimize ederiz:

  $$
  \boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_i \mathbb{E}_{q_i^{(t)}}\big[\log p(x_i, z\mid\boldsymbol{\theta})\big],
  $$

  burada $H(q_i^{(t)})$ entropi terimleri $\boldsymbol{\theta}$ parametresine bağlı olmadığından düşer. Eksik kâhin etiketlerinin yerini yumuşak olasılıkların aldığı kolay tam verili amaç fonksiyonuna geri dönmüş oluruz.

<!--en:090700c3-->
Bu dönüşümlü yordama neden güvenebiliriz? Çünkü :numref:`fig_mdl-prob-elbo` içindeki geometri, atılan her adımın gerçek log-olabilirliği iyileştirmesini (veya en kötü olasılıkla korumasını) garanti eder.

<!--en:8be9f0e1-->
**Önerme (EM olabilirliği hiçbir zaman azaltmaz).** *Her EM yinelemesi $\log P(X\mid\boldsymbol{\theta}^{(t+1)}) \ge \log P(X\mid\boldsymbol{\theta}^{(t)})$ eşitsizliğini sağlar.*

<!--en:84ab2315-->
**İspat.** Tek satırlık üç gerçeği birbirine zincirleyelim:

<!--en:2c65b5d8-->
İlk eşitsizlik yeni parametrelerde hesaplanan :eqref:`eq_mdl-elbo` ELBO alt sınırıdır; ikincisi M-adımının alt sınırı $\boldsymbol{\theta}$ üzerinden maksimize etmesinden kaynaklanır; son eşitlik ise E-adımının sağladığı sıkılıktır. $\blacksquare$

<!--en:96bcb481-->
Gauss karışım modelimizde her iki adım da kapalı biçimde çıkar. E-adımı, tıpkı $x = 0.5$ için elle yaptığımız gibi, $i$ noktasının $k$ bileşeninden üretilmiş olmasına ilişkin sonsal olasılıkları, yani **sorumlulukları** (responsibilities) hesaplar:

<!--en:b89ce092-->
Ardından M-adımı sorumluluk ağırlıklı sayma ve ortalama alma yoluyla her bileşeni yeniden uydurur. $k$ bileşenine atanan etkin nokta sayısını $n_k = \sum_i r_{ik}$ ile gösterirsek şu güncellemeleri elde ederiz:

<!--en:5823e2ee-->
Bu formüllerin ne kadar tanıdık olduğuna dikkat edin: bunlar olağan tam verili tahmin edicilerin (karışım oranı, örneklem ortalaması ve örneklem varyansı) yumuşatılmış halinden ibarettir. Tek bir bileşen için kesin bir oy kullanmak yerine, her veri noktası oyunu sorumluluklarına göre bileşenler arasında paylaştırır. Nitekim tüm bileşenleri tek bir sabit $\sigma^2$ varyansını paylaşmaya zorlar ve $\sigma^2 \to 0$ limitine gidersek, sorumluluklar en yakın ortalamaya yapılan $0/1$ atamalarına sertleşir ve EM doğrudan K-ortalamalar algoritmasına indirgenir.

<!--en:49ccbd05-->
Algoritmanın tamamı yalnızca bir düzine kod satırı tutar. $\mathcal{N}(-2, 0.8^2)$ dağılımından $300$, $\mathcal{N}(1.5, 0.6^2)$ dağılımından $200$ nokta üretelim ve $K$ Gauss bileşenli tek boyutlu bir karışım için her adımdaki log-olabilirliği son uydurulan parametrelerle birlikte kaydeden kısa bir `em` fonksiyonu yazalım.

<!--en:5829deca-->
Önermemiz log-olabilirliğin hiçbir zaman azalmayacağını garanti eder, ancak EM'nin ne kadar hızlı tırmanacağı hakkında bir şey söylemez. Algoritmayı oldukça zayıf bir başlangıç tahmininden, $\pm 0.5$ merkezli ve büyük ölçüde örtüşen birim varyanslı iki bileşenden başlatarak sınayalım; $30$ yineleme çalıştırıp ilk altı log-olabilirlik değerini son adımla birlikte inceleyelim.

<!--en:65eaf735-->
Log-olabilirlik yaklaşık $-1{,}280$ civarından yaklaşık $-860$ civarına yükselerek kabaca $400$ nat tırmanır (her iki değer de rastgele örnekleme bağlı olarak birkaç on nat değişebilir). Dikkat çekici biçimde, kazancın neredeyse tamamı hemen gerçekleşir: yalnızca altı adım sonra log-olabilirlik nihai değerine yaklaşık bir nat kadar yaklaşır ve geri kazanılan ağırlıklar, ortalamalar ile ölçekler gerçek üretici parametreler olan $(0.6, 0.4)$, $(-2, 1.5)$ ve $(0.8, 0.6)$ değerlerinin yaklaşık $0.2$ yakınına yerleşir.

<!--en:1e99e125-->
Bu temiz yakınsamaya karşın EM, bilinmeye değer dört sınırlamayla birlikte gelir. İlki zararsızdır: $K$ bileşenin etiketlerinin yerlerini değiştirmek her maksimumun $K!$ adet özdeş kopyasını üretir. Bu *etiket değişimi* (label switching), bir sinir ağının gizli birimlerinin sırasını değiştirdiğimizde karşılaştığımız ayırt edilemezliğin aynısıdır ve hiçbir çözümü diğerinden daha kötü yapmaz.

<!--en:6b398a63-->
İkinci sınırlama daha önemli sonuçlar doğurur: EM, küresel bir maksimum olup olmadığına bakmaksızın çarptığı ilk durağan noktada durur. Simetrik bir ilkleme bunu çarpıcı biçimde gösterir. Bir sonraki hücreyi çalıştırmadan önce durup her iki bileşen de bire bir aynı ortalama ve ölçekle başlarsa EM'nin ne yapacağını öngörmeye çalışın.

<!--en:9f455298-->
İki bileşen birbirinden asla ayrılmaz. Özdeş başladıkları için her veri noktasında özdeş sorumluluklar alırlar; dolayısıyla M-adımı onları birbirine kilitli tutar. EM, tüm veri kümesinin genel ortalaması ve standart sapmasından ibaret olan tek Gauss çözümüne, iki kümeli çözümün $100$ nattan fazla altına yerleşir. EM'nin her sabit noktası olabilirliğin bir durağan noktasıdır ama bir maksimum olması gerekmez; uygulayıcıların EM'yi birkaç farklı rastgele ilklemeden yeniden başlatmasının nedeni budur. Rastgele ilkleme, bir sinir ağı katmanındaki gizli birimler arasında da bire bir aynı simetriyi kırar (:numref:`sec_numerical_stability`): eşit başlayan birimler eşit gradyanlar alır ve sonsuza dek eşit kalır.

<!--en:9f7906c0-->
Üçüncü sınırlama sürekli karışımlara özgü bir tuhaflıktır: olabilirliğin kendisi üstten sınırsızdır. İkinci bileşeni $\pi_2 = 1/n$ ağırlığı ve $\epsilon$ standart sapmasıyla doğrudan ilk veri noktasının üzerine, yani $\mu_2 = x_1$ konumuna yerleştirin. Bu bileşenin $x_1$ noktasındaki yoğunluğu $\tfrac{1}{n}(2\pi)^{-1/2}\epsilon^{-1}$ olurken, ilk bileşen kalan $n - 1$ noktayı örtmeye devam eder; buradan

<!--en:a851b98a-->
elde edilir; buradaki sabit terim diğer $n - 1$ noktanın katkısını toplar. $\epsilon \to 0$ iken negatif log-olabilirlik $-\infty$ düzeyine çakılır: küresel maksimum olabilirlik "çözümü", tek bir veri noktasının tepesine tünemiş sonsuz keskinlikte bir dikenden ibarettir (:numref:`fig_mdl-prob-gmm-spikes`). Varyanslara bir alt taban koymak veya üzerlerine bir önsel yerleştirmek bu yozlaşmış dikenleri ortadan kaldırır. Başlangıç noktası kadar iyi olan parametreler kümesi tıkız hale geldiğinde, EM'nin her limit noktasının düzenlileştirilmiş problemin bir durağan noktası olması garanti edilir :cite:`Wu.1983`.

<!--en:3f1be359-->
![Bir Gauss karışımı olabilirliğinin yozlaşmış maksimumu. İlk bileşen (mavi eğri) veri noktalarının (dağılım noktaları) $n-1$ tanesini örter. İkincisi (turuncu eğri) $\sigma_2=\epsilon$ standart sapmasıyla kalan noktanın üzerine, $\mu_2=x_1$ konumuna oturur. $\epsilon$ değeri $0.3$ değerinden $0.1$ ve $0.03$ değerlerine küçüldükçe $x_1$ noktasındaki yoğunluğu $1/\epsilon$ gibi büyür ve olabilirlik de onunla birlikte sınırsızca artar.](../img/mdl-prob-gmm-spikes.svg)

<!--en:ec44357c-->
Dördüncü sınırlama bizi tamamen EM'nin ötesine taşıyan şeydir. Monotonluk ispatımız E-adımına *tam* sonsal dağılımın konulmasına dayanıyordu; yaklaşık bir E-adımıyla yetinmek zorunda kaldığımız anda bu güvence ortadan kalkar. Örneğin bir *varyasyonel otokodlayıcı* :cite:`Kingma.Welling.2014`, derin ve doğrusal olmayan bir üreticinin kapalı biçimli sonsal dağılımı olmadığından aynı ELBO amaç fonksiyonunu korur, ancak nokta bazındaki tam sonsal dağılımı kod çözücüyle birlikte eğitilen bir $q_{\boldsymbol{\phi}}(z\mid x)$ kodlayıcı sinir ağıyla değiştirir. Tam EM adımları yerine stokastik gradyanlar kullanarak ELBO'ya tırmanır.

<!--en:8e333f01-->
Burada alt sınır, kendisini tanıtan algoritmayı aşar. ELBO'daki hiçbir şey gizli $z$ değişkeninin bir küme etiketi olmasını şart koşmaz: $z$ yerine model parametrelerinin kendisini koyarsak, E-adımının istediği sonsal dağılım parametreler üzerindeki sonsal dağılımdır; yani :numref:`sec_mdl-maximum_likelihood` sonunda eksikliğini duyduğumuz nesnenin ta kendisidir. Bu sonsal dağılım da nadiren kapalı biçimde bulunur; bu nedenle :numref:`sec_mdl-bayesian-computation` onu yaklaşık hesaplamak ve ondan örneklem çekmek için kullandığımız pratik yöntemlere yönelir.

<!--en:30ac03ff-->
## Özet

<!--en:eeae3131-->
Bir model gizli değişkenler içerdiğinde marjinal olabilirliği logaritmanın içine bir toplam hapseder; böylece basit bir sayma ve ortalama alma işlemi olacak problemi kapalı biçimi olmayan bir optimizasyon problemine dönüştürür. Gizli değişkenler üzerinde olasılıksal bir $q$ tahmini tanımlamak, kolay tam verili amaç fonksiyonunu bir alt sınır olarak geri kazandırır: ELBO, log-kanıtın tam olarak $q$ dağılımından gerçek gizil sonsal dağılıma olan KL ıraksaması kadar altında kalır. EM bu farkı kapatmak (E-adımı) ile elde edilen alt sınırı parametreler üzerinden maksimize etmek (M-adımı) arasında dönüşümlü olarak ilerler. Her yinelemenin olabilirliği azaltmaması garanti edilse de EM en uygun olmayan durağan noktalarda durabilir, sürekli karışımlarda yozlaşmış dikenleri önlemek için bir varyans tabanına veya önsele ihtiyaç duyar ve monotonluk güvencesini korumak için tam sonsal dağılımı gerektirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:567c5f51-->
1. [code] **EM hızı ve eksik bilgi.** ● Yalnızca $\pi$ karışım ağırlığının bilinmediği, $f_0=\mathcal N(\cdot\,;0,1)$ ve $f_1=\mathcal N(\cdot\,;\Delta,1)$ bileşenleri bilinen $p(x\mid\pi)=\pi f_0(x)+(1-\pi)f_1(x)$ karışımını ele alın.
    1. EM algoritmasının ağırlığı $r_i(\pi)=\pi f_0(x_i)/p(x_i\mid\pi)$ sorumlulukları ve $M(\pi)=\tfrac1n\sum_i r_i(\pi)$ ile $\pi^{(t+1)}=M(\pi^{(t)})$ biçiminde güncellediğini gösterin.
    1. Bir $\hat\pi=M(\hat\pi)$ sabit noktası yakınında her yineleme hatayı yaklaşık $M'(\hat\pi)$ ile çarpar. $\hat\pi$ noktasındaki gözlemlenen bilgiyi $I_{\textrm{obs}}=-\frac{d^2}{d\pi^2}\sum_i\log p(x_i\mid\pi)$ olarak, etiketler gözlemlenseydi taşıyacakları tam veri bilgisini ise $I_{\textrm{com}}=n/(\hat\pi(1-\hat\pi))$ olarak tanımlayın (krş. :numref:`sec_mdl-maximum_likelihood`). Şunu gösterin:

       $$M'(\hat\pi)=1-\frac{I_{\textrm{obs}}}{I_{\textrm{com}}}.$$

       Her iki tarafı sorumluluklar cinsinden ifade edin ve $\sum_i r_i(\hat\pi)=n\hat\pi$ bağıntısını kullanın. :citet:`Dempster.Laird.Rubin.1977` bu sonucun genel biçimini kanıtlar: EM'nin yakınsama hızı, gizil değişkenlerin gizlediği bilgi oranıyla belirlenir.
    1. Her $\Delta\in\{0.5,1,2,4\}$ için $\pi=0.3$ ile $n=10{,}000$ nokta çekin, EM'yi $\pi^{(0)}=0.5$ noktasından başlatarak çalıştırın ve ardışık hataların ölçülen oranını (b) şıkkındaki öngörüyle karşılaştırın. $\hat\pi$ değerini uzun bir çalıştırmadan alarak, her $\Delta$ değerinin hatayı $10^{-6}$ altına indirmek için kaç yinelemeye ihtiyaç duyduğunu bulun.
    1. $I_{\textrm{obs}}/I_{\textrm{com}}$ oranı, etiketleri gözlemlenmiş aynı büyüklükteki bir veri kümesiyle karşılaştırıldığında $\hat\pi$ tahmininin standart hatası hakkında ne ima eder?
   :exlabel:`ex_mdl-maximum-likelihood-em-missing-information`

<!--en:6e7f89ec-->
1. **Elle alt sınır hesabı.** Metindeki tek $x=0.5$ gözlemini ve eşit ağırlıklı $\mathcal N(-1,1)$ ile $\mathcal N(1,1)$ bileşenlerini ele alın.
    1. Tekdüze $q=(\tfrac12,\tfrac12)$ tahmini ve $q=(0.27,0.73)$ sonsal dağılımı için :eqref:`eq_mdl-elbo` ile verilen ELBO değeriyle birlikte $\log p(x)$ değerini hesaplayarak metinde aktarılan sayıları doğrulayın.
    1. KL ıraksamasını doğrudan hesaplayarak tekdüze tahmin için :eqref:`eq_mdl-elbo-gap` ile verilen özdeşliği doğrulayın.
    1. Kesin bir tahmin tüm $q$ kütlesini sağ bileşene koyar. Bunun ELBO değerini ve farkını hesaplayın. Kesin tahminlerle M-adımları arasında dönüşümlü ilerleyen bir algoritma ELBO'yu yine hiçbir zaman azaltmaz; buna rağmen log-olabilirliğinin artması neden artık garanti edilmez?
   :exlabel:`ex_mdl-latent-elbo-by-hand`

<!--en:141dc39e-->
1. **Bir limit olarak K-ortalamalar.** Bir Gauss karışımının tüm $K$ bileşeni eşit ağırlıkları ve tek bir sabit $\sigma^2$ varyansını paylaşsın; böylece yalnızca ortalamalar uydurulsun.
    1. $r_{ik}$ sorumluluklarını $k$ üzerinden $-(x_i-\mu_k)^2/(2\sigma^2)$ değerlerinin softmax fonksiyonu olarak yazın. Hangi nicelik sıcaklık rolünü oynar? En yakın ortalama tek olduğunda $\sigma^2\to0$ iken en yakın ortalamanın sorumluluğunun $1$'e yakınsadığını gösterin.
    1. Ardından :eqref:`eq_mdl-gmm-mstep` ile verilen M-adımının her ortalamayı kendisine atanan noktaların ortalamasına eşitlediğini ve $z_i$, $i$ noktasına atanan bileşen olmak üzere iki adımın birlikte $\sum_i (x_i-\mu_{z_i})^2$ toplamını hiçbir zaman artırmadığını gösterin.
    1. Metindeki simetrik başlangıçta her iki ortalama da aynı noktadan başlar. K-ortalamalar böyle bir başlangıçtan ne yapar ve bu durum bir gerçekleştirimin eşitlikleri nasıl bozması gerektiği hakkında ne ima eder?
   :exlabel:`ex_mdl-latent-kmeans-limit`

<!--en:3bdcae96-->
[Tartışmalar](https://d2l.discourse.group/t/36881)

<!--en:188cac3e-->
Gizil Değişken Modelleri, EM ve ELBO<br>**karışım modelleri · marjinal log-olabilirlik · yumuşak sorumluluklar · kanıt alt sınırı · koordinat çıkışı · tuzaklar**

<!--en:e2108015-->
::: {.slide title="İki Anakütleden 500 Nokta, Kayıp Etiketler"}

<!--en:25d9aa8a-->
[Motivasyon ve Temel Problem]{.kicker}

<!--en:947d039a-->
- **Gözlemlenen etiketlerle (tam veri):** $K$ Gauss anakütlesini uydurmak kapalı biçimli küme oranları, ortalamaları ve varyansları ile yapılır.

<!--en:c2a79c8f-->
- **Etiketler olmadan (gizil değişkenler):** Her gözlemin olasılığı gizli anakütleler üzerinden toplanır ve olabilirliğin logaritmasının içine bir toplam hapseder.

<!--en:3063ee5a-->
- **Birleştirici strateji:** Eksik etiketleri yumuşak $q(z)$ sonsal olasılıklarıyla değiştirip **kanıt alt sınırını (ELBO)** maksimize etmektir.

<!--en:1a8aa33b-->
::: {.slide title="Gizil Değişkenlerle Bileşik ve Marjinal Olabilirlikler"}

<!--en:2eaee2f0-->
[Üretici Yapı]{.kicker}

<!--en:0aea5f6e-->
- **Üretici öykü ($z \to x$):** Önce gizli neden $z \sim p(z \mid \boldsymbol{\theta})$ örneklenir, ardından gözlem $x \sim p(x \mid z, \boldsymbol{\theta})$ üretilir.

<!--en:b1c517f4-->
- **Marjinal olabilirlik (kanıt):** Yalnızca $x$ gözlemlendiğinden, $p(x \mid \boldsymbol{\theta})$ olası her $z$ gizil durumu üzerinden toplam veya integral alır.

<!--en:9a9fb89b-->
::: {.slide title="Tam Verili Kâhin ve Gözlemlenen Karışım NLL Karşılaştırması"}

<!--en:34af3598-->
[Gauss Karışım Modelleri]{.kicker}

<!--en:e7920b93-->
- **Tam verili kâhin ($z_i$ biliniyor):** Logaritma doğrudan $\mathcal{N}(x_i; \mu_{z_i}, \sigma_{z_i}^2)$ üzerine etki ederek problemi $K$ adet kapalı biçimli ikinci dereceden ifadeye ayırır.

<!--en:631cc901-->
- **Gözlemlenen karışım ($z_i$ gizli):** $\sum_{k=1}^K$ toplamı $\log(\cdot)$ *içinde* kalır ve tüm $3K$ parametreyi her veri noktasında birbirine bağlar.

<!--en:3165b219-->
::: {.slide title="Bayes Kuralıyla Yumuşak Olasılıksal Tahminler"}

<!--en:900d509d-->
[Sonsal Sorumluluklar]{.kicker}

<!--en:c9e33f82-->
- **Kesirli sorumluluk:** $0.5\,\mathcal{N}(-1, 1) + 0.5\,\mathcal{N}(1, 1)$ altında Bayes kuralı $x = 0.5$ noktasını yumuşak biçimde atar ($1$. bileşene $27\%$, $2$. bileşene $73\%$).

<!--en:1cb2d43c-->
- **Düzgün belirsizlik:** Sorumluluklar $x = 0$ noktasında $50/50$ bölünür ve $x = 3$ noktasında $0.2\% / 99.8\%$ düzeyine keskinleşir.

<!--en:99d26885-->
::: {.slide title="Kanıt Alt Sınırını (ELBO) Türetme"}

<!--en:19a1ff5f-->
[Jensen Eşitsizliği]{.kicker}

<!--en:2183e6e3-->
- **$\log$ işlemini toplamın içine itme:** Gizil durumlar üzerindeki *herhangi* bir $q(z)$ dağılımı için $\log$ fonksiyonunun içbükeyliği ($\log \mathbb{E}_q[Y] \ge \mathbb{E}_q[\log Y]$) küresel bir alt sınır verir.

<!--en:2c20e460-->
- **Hesaplanabilir bileşik log-yoğunluk:** $\mathcal{L}(q, \boldsymbol{\theta})$ içinde logaritma doğrudan $p(x, z \mid \boldsymbol{\theta})$ tam veri çarpımına etki eder.

<!--en:e76ab7cd-->
::: {.slide title="ELBO'nun Anatomisi: Enerji Artı Entropi"}

<!--en:dd6762a2-->
[Alt Sınırı Ayrıştırma]{.kicker}

<!--en:e2820c9c-->
- **Beklenen tam verili log-olabilirlik ($\mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})]$):** Yumuşak $q(z)$ olasılıklarıyla ağırlıklandırılmış hesaplanabilir kâhin amacıdır.

<!--en:0c723a23-->
- **Shannon entropisi katkısı ($H(q) = -\sum_z q(z)\log q(z)$):** Yayılmış $q(z)$ tahminlerini ödüllendirir ve $\boldsymbol{\theta}$ üzerinden optimizasyon yapılırken düşer.

<!--en:53a4db3c-->
::: {.slide title="Temel ELBO–KL Ayrışımı"}

<!--en:521417a9-->
[Tam Fark Özdeşliği]{.kicker}

<!--en:ffc068f0-->
- **Fark için tam özdeşlik:** $\mathcal{L}(q, \boldsymbol{\theta})$ içinde $p(x, z \mid \boldsymbol{\theta}) = p(z \mid x, \boldsymbol{\theta})\,p(x \mid \boldsymbol{\theta})$ yerine konulduğunda şu eşitlik kanıtlanır:
  $$\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$$

<!--en:341d5d53-->
- **Negatif olmama ve sıkılık:** $D_{\mathrm{KL}} \ge 0$ olduğundan her yerde $\mathcal{L}(q, \boldsymbol{\theta}) \le \log p(x \mid \boldsymbol{\theta})$ sağlanır; eşitlik ($\mathcal{L} = \log p$) ancak ve ancak $q(z) = p(z \mid x, \boldsymbol{\theta})$ olduğunda geçerlidir.

<!--en:2981fb5f-->
- **Geometrik teğetlik:** $q$ dağılımını $\boldsymbol{\theta}^{(t)}$ noktasındaki sonsal dağılıma eşitlemek, alt sınır eğrisinin gerçek log-olabilirlik eğrisine $\boldsymbol{\theta}^{(t)}$ noktasında teğet değmesini sağlar.

<!--en:6076c2e7-->
::: {.slide title="Çözümlü Örnek: ELBO Farkını Elle Ölçme"}

<!--en:32af94d5-->
[x = 0.5 Noktasında Sayısal Doğrulama]{.kicker}

<!--en:056db6a5-->
- **$x = 0.5$ noktasında tam özdeşlik ($\log p(x) = -1.42$):** Her $q(z)$ tahmini için $\mathcal{L}(q) + D_{\mathrm{KL}}(q \,\|\, p(z \mid x)) = -1.42$ nat olur.

<!--en:fb7e4fa2-->
- **Tam sonsal $q = (0.27, 0.73)$:** Sıfır KL farkıyla $\mathcal{L} = -1.42$ değerine ulaşır.

<!--en:9dc1a733-->
- **Kesin $(0, 1)$ ataması neden tekdüze $(0.5, 0.5)$ tahmininin iki katı kayıp verir:** $q = (0, 1)$ seçimi entropi katkısını ($H(q) = 0$) feda eder; $(0.5, 0.5)$ için $0.12$ nat olan KL farkına karşılık $0.31$ nat KL farkına yol açar.

<!--en:47d3322a-->
::: {.slide title="Koordinat Çıkışı Olarak Beklenti–Maksimizasyon"}

<!--en:2c8c2152-->
[EM Algoritması]{.kicker}

<!--en:d3c9beb3-->
- **E-adımı:** $\boldsymbol{\theta}^{(t)}$ sabitlenir ve her $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$ atanarak KL farkı sıfırlanır; böylece ELBO, $\log P(X \mid \boldsymbol{\theta}^{(t)})$ değerine değer.

<!--en:568ce410-->
- **M-adımı:** $q_i^{(t)}$ sorumlulukları sabitlenir ve beklenen tam verili log-olabilirlik $\boldsymbol{\theta}$ üzerinden maksimize edilir:
  $$\boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_{i=1}^n \mathbb{E}_{q_i^{(t)}(z)}\bigl[\log p(x_i, z \mid \boldsymbol{\theta})\bigr]$$

<!--en:e866e8ac-->
::: {.slide title="Teorem: EM Olabilirliği Monoton Biçimde İyileştirir"}

<!--en:bdad95e5-->
[Yakınsama Güvencesi]{.kicker}

<!--en:0e2652b2-->
Bir EM adımı gerçek gözlemlenen veri log-olabilirliğini ($\log P(X \mid \boldsymbol{\theta})$) neden hiçbir zaman azaltamaz? Üç bağıntıyı zincirlemek monotonluğu tek satırda kanıtlar:

<!--en:18313e36-->
1. **Küresel alt sınır ($\ge$):** ELBO, herhangi bir $q_i^{(t)}$ için yeni $\boldsymbol{\theta}^{(t+1)}$ parametrelerinde $\log P(X \mid \boldsymbol{\theta})$ üzerinde geçerli bir alt sınırdır.

<!--en:ffae6963-->
2. **M-adımı optimizasyonu ($\ge$):** $\boldsymbol{\theta}^{(t+1)}$ değerini alt sınırı maksimize edecek biçimde seçmek $\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t+1)}) \ge \sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)})$ eşitsizliğini garanti eder.

<!--en:8c05bab0-->
3. **E-adımı sıkılığı ($=$):** $q_i^{(t)}$, $\boldsymbol{\theta}^{(t)}$ noktasındaki tam sonsal dağılıma eşitlendiğinden $\boldsymbol{\theta}^{(t)}$ noktasındaki KL farkı sıfırdır.

<!--en:d015de11-->
**Tam sonsalların önemi:** Bir algoritma E-adımını kesin $0/1$ atamalarıyla değiştirirse yine ELBO'ya monoton biçimde tırmanır; ancak üçüncü adım artık bir eşitlik olmadığından gerçek $\log P(X \mid \boldsymbol{\theta})$ log-olabilirliğinin artması artık garanti edilmez.

<!--en:b74b414b-->
::: {.slide title="Gauss Karışımları İçin Kapalı Biçimli EM Güncellemeleri"}

<!--en:2def85f6-->
[Yumuşak Sayma ve Ortalama Alma]{.kicker}

<!--en:5df931b0-->
E-adımını ve M-adımını $K$ bileşenli bir Gauss karışım modeline uygulamak, sorumluluk ağırlıklı basit örneklem istatistikleri verir:

<!--en:1bc5666c-->
- **E-adımı (sonsal sorumluluklar $r_{ik} = q_i(z=k)$):**
  $$r_{ik} = \frac{\pi_k\,\mathcal{N}(x_i;\, \mu_k, \sigma_k^2)}{\sum_{j=1}^K \pi_j\,\mathcal{N}(x_i;\, \mu_j, \sigma_j^2)}$$

<!--en:5e80c9b4-->
- **M-adımı ($n_k = \sum_{i=1}^n r_{ik}$ ile ağırlıklı sayımlar, ortalamalar ve varyanslar):**
  $$\pi_k \leftarrow \frac{n_k}{n}, \qquad \mu_k \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}\,x_i, \qquad \sigma_k^2 \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}(x_i - \mu_k)^2$$

<!--en:6cbd0af5-->
- **Sıfır varyans limiti olarak K-ortalamalar:** $\pi_k = 1/K$ olduğunda ve tüm bileşenler $\sigma^2 \to 0$ limitine giden sabit bir varyansı paylaştığında, $r_{ik} \propto \exp\bigl(-(x_i-\mu_k)^2/(2\sigma^2)\bigr)$ softmax sorumlulukları en yakın merkeze ait $0/1$ göstergelerine sertleşir.

<!--en:c412c457-->
::: {.slide title="NumPy'da 1B Gauss Karışımı EM Gerçekleştirimi"}

<!--en:a4fbb6b9-->
[Kod Gerçekleştirimi]{.kicker}

<!--en:d39d141d-->
Vektörleştirilmiş NumPy ile $0.6\,\mathcal{N}(-2.0, 0.8^2) + 0.4\,\mathcal{N}(1.5, 0.6^2)$ karışımından gelen $n = 500$ gözlem için tüm EM döngüsü bir düzine satır sürer:

<!--en:8ec3411d-->
::: {.slide title="NumPy'da 1B Gauss Karışımı EM Gerçekleştirimi"}

<!--en:a4fbb6b9-2-->
[Kod Gerçekleştirimi]{.kicker}

<!--en:045782e9-->
`(n, 1)` şekilli `x[:, None]` dizisini `(K,)` şekilli parametre dizileriyle yayarak işleme sokmak `(n, K)` şekilli `joint` bileşik yoğunluk matrisini tek adımda hesaplar; satırlar boyunca normalleştirmek `r` sorumluluklarını (E-adımı), sütunlar boyunca toplamak ise `n_k` değerlerini (M-adımı) verir.

<!--en:50ac8a6a-->
::: {.slide title="Asimetrik İlklemeden Hızlı Yakınsama"}

<!--en:cebd2814-->
[Ampirik Yörünge]{.kicker}

<!--en:da7d1025-->
Eşit $\pi = (0.5, 0.5)$ ağırlıklı ve $\mu = (-0.5, 0.5)$ merkezli, büyük ölçüde örtüşen birim varyanslı iki bileşenden başlayarak $30$ EM yinelemesi çalıştırırız:

<!--en:7db0e148-->
- **Monoton tırmanış:** Log-olabilirlik yaklaşık $400$ nat tırmanır ($\approx -1{,}280$ düzeyinden $\approx -860$ düzeyine) ve kazancın neredeyse tamamı ilk $6$ adımda elde edilir.

<!--en:2d60c465-->
- **Hızı eksik bilgi belirler:** Bir sabit nokta yakınında EM'nin doğrusal yakınsama hızı, eksik etiketlerin gizlediği Fisher bilgisi oranı olan $1 - I_{\mathrm{obs}}/I_{\mathrm{com}}$ değerine eşittir. İyi ayrılmış kümeler ($I_{\mathrm{obs}} \approx I_{\mathrm{com}}$) birkaç adımda yakınsar.

<!--en:6eea4939-->
::: {.slide title="Tuzak 1: Etiket Değişimi ve Simetri Tuzakları"}

<!--en:be1900bb-->
[Ayırt Edilemezlik ve Eyer Noktaları]{.kicker}

<!--en:0e9c1716-->
$K$ bileşen indisinin yerini değiştirmek $K!$ adet özdeş küresel maksimum üretir (*etiket değişimi*). Çok daha tehlikeli olanı ise iki bileşeni $\mu = (0, 0)$ ve $\sigma = (1, 1)$ ile özdeş biçimde ilklemektir:

<!--en:1037ad2c-->
- **Kilitlenmiş sorumluluklar:** Her iki bileşen özdeş başladığından her $x_i$ gözleminde $r_{i1} = r_{i2} = 0.5$ biçiminde özdeş sorumluluklar alır; böylece M-adımı onları sonsuza dek bire bir aynı genel ortalama ve standart sapmaya günceller.

<!--en:f5a5af4d-->
- **Maksimum değil, durağan nokta:** EM, iki kümeli uyumun $100$ nattan fazla altında kalan tek Gauss eyer noktasında hapsolur; bu durum bir sinir ağı katmanındaki gizli birimler özdeş ağırlıklarla ilklendiğinde ortaya çıkan simetri tuzağının bire bir aynısıdır.

<!--en:7f65d636-->
::: {.slide title="Tuzak 2: Sınırsız Olabilirlik ve Varyans Dikenleri"}

<!--en:31bbd596-->
[Yozlaşmış Küresel Maksimumlar]{.kicker}

<!--en:4726169b-->
- **Varyans dikeninin mekanizması:** $2$. bileşeni tek bir noktaya ($\mu_2 = x_1$) merkezleyip $\sigma_2 = \epsilon \to 0$ limitine küçültmek yoğunluğunu $\frac{1}{\sqrt{2\pi}\epsilon} \to \infty$ düzeyine sürer (tıpkı $\hat{y}_i = y_i$ ve $\hat{\sigma}_i \to 0$ olduğunda değişen varyanslı regresyon NLL değerinde olduğu gibi).

<!--en:759883df-->
- **Pratik çözüm:** $\sigma_k^2 \ge \sigma_{\min}^2 > 0$ varyans tabanı uygulamak veya $\sigma_k^2$ üzerine ters-gama önseli koymaktır.

<!--en:73785b50-->
::: {.slide title="Tam EM'den Varyasyonel Otokodlayıcılara (VAE'ler)"}

<!--en:b96fafd7-->
[Amortize Varyasyonel Çıkarım]{.kicker}

<!--en:5fbc5ccd-->
- **Hesaplanamaz derin sonsal:** Sürekli $z \in \mathbb{R}^d$ gizil kodları derin ve doğrusal olmayan bir $p_{\boldsymbol{\theta}}(x \mid z)$ kod çözücüsünden geçtiğinde, tam $p(z \mid x, \boldsymbol{\theta})$ sonsal dağılımının kapalı biçimi yoktur.

<!--en:194cc345-->
- **Amortize kodlayıcı $q_{\boldsymbol{\phi}}(z \mid x)$:** Bir sinir ağı doğrudan $x$'ten $(\boldsymbol{\mu}_{\boldsymbol{\phi}}(x), \log\boldsymbol{\sigma}_{\boldsymbol{\phi}}(x))$ parametrelerini öngörür.

<!--en:e75730f9-->
- **ELBO üzerinde birleşik SGD:** $z = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$ yeniden parametrelendirmesi, $\sum_i \mathcal{L}(q_{\boldsymbol{\phi}}(\cdot \mid x_i), \boldsymbol{\theta})$ üzerinden geri yayılım yaparak $(\boldsymbol{\theta}, \boldsymbol{\phi})$ çiftini birlikte eğitir.

<!--en:5357bf55-->
::: {.slide title="EM, VAE'ler ve Bayesçi Varyasyonel Çıkarımı Birleştirme"}

<!--en:c7a2ac3a-->
[Tek Sınırın Üç Örneği]{.kicker}

<!--en:39d253d9-->
$\log \text{Evidence} = \mathrm{ELBO}(q) + D_{\mathrm{KL}}(q \,\|\, \text{Posterior})$ ayrışımı, istatistiksel öğrenme ve derin üretici modelleme genelinde üç temel algoritmayı birleştirir:

<!--en:045f7bb5-->
| Yöntem | Gözlemlenmeyen Değişken | Varyasyonel Dağılım $q$ | $\mathrm{ELBO}$ Nasıl Maksimize Edilir | KL Farkı $0$'a Kapanır mı? |

<!--en:6d6f8fe1-->
| **EM algoritması** | Örnek başına ayrık küme $z_i \in \{1,\dots,K\}$ | Nokta başına tam tablosal $q_i(z_i)$ dağılımı | Koordinat çıkışı (kapalı biçimli E ve M adımları) | **Evet** (her E-adımından sonra $q_i = p(z_i \mid x_i, \boldsymbol{\theta}^{(t)})$) |

<!--en:edbf40ca-->
| **Varyasyonel otokodlayıcı** | Örnek başına sürekli kod $\mathbf{z}_i \in \mathbb{R}^d$ | Amortize kodlayıcı ağı $q_{\boldsymbol{\phi}}(\mathbf{z}_i \mid \mathbf{x}_i)$ | Yeniden parametrelendirmeyle $(\boldsymbol{\theta}, \boldsymbol{\phi})$ üzerinde birleşik SGD | **Hayır** (kodlayıcı ailesinin kapasitesiyle sınırlıdır) |

<!--en:b2661f87-->
| **Bayesçi VI (§{sec_mdl-bayesian-computation})** | Küresel model parametreleri $\boldsymbol{\theta} \in \mathbb{R}^p$ | Parametrik aile $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ (örneğin Gauss) | Varyasyonel $\boldsymbol{\psi}$ üzerinde $\mathcal{L}(\boldsymbol{\psi})$ gradyan çıkışı | **Hayır** ($D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\boldsymbol{\theta}\mid\mathcal{D}))$ ters KL ıraksamasını en aza indirir) |

<!--en:8830c36d-->
::: {.slide title="Kavram Kontrolü: Gizil Değişkenler, EM ve ELBO"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:7b469893-->
1. **ELBO'daki entropi katkısı:** Gerçek sonsal dağılımın $(0.27, 0.73)$ olduğu $x = 0.5$ noktasında, kesin $q = (0, 1)$ tahmini neden kararsız $50/50$ tahmininden ($0.12$ nat) daha büyük bir ELBO farkına ($0.31$ nat) sahiptir?

<!--en:e71a0fb5-->
2. **GMM EM algoritmasının sıcaklık limiti:** Tüm $K$ Gauss bileşeni eşit $\pi_k = 1/K$ karışım ağırlıklarına ve paylaşılan sabit bir $\sigma^2$ varyansına sahipse, $\sigma^2 \to 0$ iken E-adımı $r_{ik}$ sorumluluklarına ve M-adımı $\mu_k$ ortalamalarına ne olur?

<!--en:f99b0e5b-->
3. **Kesin EM olabilirliği neden azaltabilir:** Bir algoritma E-adımını $q_i(z) = \mathbf{1}\{z = k^*(x_i)\}$ kesin atamalarıyla değiştirirse ELBO'yu yine monoton biçimde artırır. Buna rağmen gerçek $\log P(X \mid \boldsymbol{\theta})$ log-olabilirliği neden azalabilir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:ea5990ad-->
1. Kesin tahmin $1$. bileşene sıfır kütle verir ($H(q) = 0$) ve $D_{\mathrm{KL}} = 1 \cdot \log\frac{1}{0.73} = 0.31$ nat kayba yol açar; oysa $50/50$ tahmini $H(q) = \log 2 = 0.69$ nat entropiyi korur ve KL ıraksaması bakımından $(0.27, 0.73)$ dağılımına daha yakın durur.

<!--en:68a459a1-->
2. $r_{ik} = \frac{\exp(-(x_i-\mu_k)^2/(2\sigma^2))}{\sum_j \exp(-(x_i-\mu_j)^2/(2\sigma^2))}$ sorumlulukları $2\sigma^2$ sıcaklıklı bir softmax oluşturur; $\sigma^2 \to 0$ iken en yakın $\mu_k$ merkezi için $r_{ik} \to 1$ olur ve EM doğrudan **K-ortalamalar** algoritmasına indirgenir.

<!--en:3b9017a6-->
3. Kesin bir $q_i$ dağılımı hiçbir zaman yumuşak $p(z \mid x_i, \boldsymbol{\theta}^{(t)})$ sonsal dağılımına eşit olmadığından, $D_{\mathrm{KL}}(q_i \,\|\, p) > 0$ KL farkı $\boldsymbol{\theta}^{(t)}$ noktasında sıfırlanmaz ve $\mathcal{L}(q^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X \mid \boldsymbol{\theta}^{(t)})$ teğetlik eşitliği bozulur.

<!--en:082acb9f-->
::: {.slide title="Özet: Gizil Değişkenler, EM ve ELBO"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:f932efc8-->
| Kavram | Matematiksel Biçim | İstatistiksel ve Derin Öğrenmedeki Rolü |

<!--en:be05e650-->
| **Marjinal log-olabilirlik** | $\log p(x \mid \boldsymbol{\theta}) = \log \sum_z p(z \mid \boldsymbol{\theta})\,p(x \mid z, \boldsymbol{\theta})$ | $\log$ içindeki toplam tüm parametreleri birbirine bağlar ve kapalı biçimli MLE'yi engeller |

<!--en:fbed4be2-->
| **Kanıt alt sınırı** | $\mathcal{L}(q, \boldsymbol{\theta}) = \mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})] + H(q)$ | Jensen eşitsizliği aracılığıyla $\log$ işlemini bileşik yoğunluğun üzerine taşır |

<!--en:db6f7504-->
| **Tam KL farkı özdeşliği** | $\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$ | Her yerde $\mathcal{L} \le \log p$ olduğunu, eşitliğin ancak ve ancak $q$ gerçek sonsal olduğunda sağlandığını gösterir |

<!--en:9be3cd47-->
| **EM koordinat çıkışı** | E-adımı: $q_i^{(t)} = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$; M-adımı: $\operatorname{argmax}_{\boldsymbol{\theta}} \sum_i \mathcal{L}$ | Her yinelemede $\log P(X \mid \boldsymbol{\theta})$ değerini monoton biçimde artırır |

<!--en:863db697-->
| **GMM yumuşak sayma** | $r_{ik} \propto \pi_k \mathcal{N}(x_i; \mu_k, \sigma_k^2)$; $\mu_k = \frac{1}{n_k}\sum_i r_{ik}x_i$ | Kâhin tahmin edicilerini yumuşatır; paylaşılan $\sigma^2 \to 0$ iken K-ortalamalara indirgenir |

<!--en:c0ba73e2-->
| **EM tuzakları** | Simetri tuzağı ($\mu_1 = \mu_2$) ve varyans dikenleri ($\sigma_k \to 0$) | Rastgele yeniden başlatmalar ve $\sigma_k^2$ üzerinde varyans tabanları veya önseller gerektirir |
