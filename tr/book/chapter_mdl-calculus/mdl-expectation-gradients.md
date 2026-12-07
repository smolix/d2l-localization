<!--en:3f1a15d6-->
# Beklentiler ve Gradyanları

<!--en:d285a975-->
Şimdiye dek en aza indirdiğimiz hemen her kayıp bir ortalamadır: bir örnek mini yığını üzerinden, rastgele seyreltme maskeleri üzerinden veya girdiye eklenen gürültü üzerinden alınır. Rastgeleliğin kaynağı model parametrelerine bağlı olmadığı sürece böyle bir ortalamanın türevini almak son derece kolaydır. Bir ortalamanın türevi türevlerin ortalamasına eşit olduğundan, mini yığın gradyan inişi ek hiçbir mekanizmaya gerek duymadan bunu doğrudan hesaplar. Güçlük, parametreler bizzat olasılık dağılımının kendisini denetlediğinde ortaya çıkar. Değişimsel bir öz-kodlayıcı gizil kodunu, ortalaması ve varyansı kendi kodlayıcısı tarafından üretilen bir dağılımdan çeker; bir politika gradyanı etmeni (:numref:`sec_policygradient`) ise eylemleri bizzat iyileştirmeye çalıştığı politikadan örnekler. Her iki durumda da amaç fonksiyonu, dağılımı parametrelerle birlikte kayan örnekler üzerinden alınan bir beklentidir; oysa bir örnek çekildikten sonra yalnızca bir sayıdan ibarettir. Kendisini üreten parametreye dair hiçbir bellek taşımaz.

<!--en:0e647f2b-->
Bu türden en yalın problemi ele alalım. $X\sim\mathcal N(\theta,1)$, ortalaması $\theta$ ve varyansı birim olan normal dağılımlı bir rastgele değişken olsun ve beklenen karesel kaybı inceleyelim:

<!--en:70bed0aa-->
$Z$ standart normal değişken olmak üzere $X=\theta+Z$ yazıldığında kapalı biçim hemen elde edilir: $\mathbb{E}[(\theta+Z)^2]=\theta^2+2\theta\,\mathbb{E}[Z]+\mathbb{E}[Z^2]$; burada simetri gereği $\mathbb{E}[Z]=0$ ve $\mathbb{E}[Z^2]=1$ olur (:numref:`subsec_mdl-integration-by-parts`). $\theta=1.5$ noktasında tam türev $\ell'(1.5)=3$ değerindedir. Ne var ki uygulamada bir model $X$ örnekleri çekebilse de $\ell(\theta)$ kaybını kapalı biçimde hesaplayamaz. Öyleyse yalnızca örneklerden yararlanarak $\ell'(\theta)$ türevini nasıl tahmin edebiliriz?

<!--en:b1d3ee51-->
Kalkülüs birbirinden kökten farklı iki yanıt sunar. Her ikisi de beklentiyi bir integral olarak yazar (:numref:`sec_mdl-integral_calculus`) ve türevi integralin içine geçirir. Bu noktadan sonra yolları ayrılır: *skor fonksiyonu* tahmin edicisi örnekleri olduğu gibi bırakıp olasılık yoğunluğunun türevini alırken, *yol boyunca* tahmin edici gürültü yoğunluğunu olduğu gibi bırakıp örneklerin türevini alır. Hiçbir yöntem her ortamda diğerine üstün gelmez ve ikisini karşılaştırmak (:numref:`subsec_mdl-stochastic-gradient-estimators`) bu bölümün temel amacıdır. İlk olarak beklentilerin integral biçiminde nasıl yazıldığını kısaca hatırlayacak ve türevi integralin içine geçirmenin ne zaman geçerli olduğunu ortaya koyacağız; çünkü ince hataların sızabileceği yer tam olarak bu adımdır.

<!--en:9338789b-->
## İntegral Olarak Beklentiler

<!--en:3b603a20-->
Herhangi bir türev almadan önce yoğunluklar ve beklentiler için gösterimimizi sabitleyelim. Olasılık bölümü her iki kavramı da ayrıntılı olarak geliştirir (:numref:`sec_mdl-random_variables`); burada bunları bir önceki bölümün integral diliyle yeniden ifade ediyoruz. Bir $\mathcal X$ tanım kümesi üzerindeki bir olasılık **yoğunluğu**, toplam integrali $1$'e eşit olan negatif olmayan bir fonksiyondur:

<!--en:373ce6f4-->
Yoğunluğu $p$ olan bir $X$ rastgele değişkeninin $[a, b]$ aralığına düşme olasılığı, o aralık üzerinde $p$ eğrisinin altındaki alana, yani $P(a\le X\le b)=\int_a^b p(x)\,dx$ değerine eşittir (:numref:`sec_mdl-random_variables`). Bir yoğunluk olasılığın kendisini değil birim uzunluk başına olasılığı ölçtüğünden değeri $1$'i aşabilir; örneğin $[0,\tfrac12]$ üzerindeki tekdüze yoğunluk kendi desteği üzerinde her yerde $2$ değerini alır. Bölüm boyunca temel örneğimiz, $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ yoğunluğu :numref:`sec_mdl-integral_calculus` içindeki Gauss integraliyle normalleştirilen **standart normal** $\mathcal N(0,1)$ dağılımıdır.

<!--en:d0ccdf79-->
Bir **beklenti**, her sonucu kendi olasılık yoğunluğuyla ağırlıklandırarak $X$ değişkeninin ya da bir $g(X)$ fonksiyonunun ağırlıklı ortalamasını hesaplar:

<!--en:8826562a-->
$\mathbb{E}[g(X)]$ beklentisi, integral mutlak yakınsadığında, yani $\int_{\mathcal X}|g(x)|\,p(x)\,dx<\infty$ olduğunda iyi tanımlıdır. Ağır kuyruklu dağılımlar bu koşulu ihlal edebilir; sözgelimi :exref:`ex_mdl-integral-calculus-heavy-tails` alıştırmasındaki Cauchy yoğunluğunun sonlu bir ortalaması yoktur.

<!--en:8228c5e8-->
Derin öğrenmede beklentilerin kapalı biçimli ifadeleri nadiren bulunur ve çoğunlukla ızgara üzerinde sayısal tümlevlemenin söz konusu bile olamayacağı binlerce boyutta yaşarlar. Bunun yerine $p$ yoğunluğundan bağımsız $x_1,\ldots,x_n$ örnekleri çeker ve *Monte Carlo* tahmini olarak bilinen $\frac1n\sum_{i=1}^n g(x_i)$ örneklem ortalamasını kurarız. Tek bir $g(X)$ örneğinin standart sapması $\sigma$ ise Monte Carlo ortalamasının kök ortalama kare hatası boyuttan bağımsız olarak $\sigma/\sqrt n$ olur (:numref:`subsec_mdl-monte-carlo`). Bu bölümdeki her iki gradyan tahmin edicisi de bu biçimdeki Monte Carlo ortalamalarıdır. İkisi de aynı gerçek gradyan için yansız olduğundan yalnızca tek bir örneğin yayılımında farklılaşırlar; bu da tek örnek standart sapması $\sigma$ değerini onları karşılaştırmak için doğal ölçüt haline getirir.

<!--en:e20f990a-->
## İntegral İşareti Altında Türev Alma

<!--en:1477f52a-->
### Yer Değiştirme

<!--en:b5602bf7-->
Basit kayıp fonksiyonumuz $\ell(\theta)=\mathbb{E}[X^2]$, bir $\theta$ parametresiyle değişen bir integraldir. Genel olarak bir parametre bir integrali iki yerden etkileyebilir: kalkülüsün temel teoreminin (:numref:`sec_mdl-integral_calculus`) ele aldığı integral sınırları üzerinden veya doğrudan integrantın kendisi üzerinden.

<!--en:56d252b2-->
İntegral sınırları sabit olduğunda ve yalnızca integrant $\theta$ parametresine bağlı olduğunda, türevi integralin içine geçirerek türev alırız:

<!--en:fdc5a885-->
Geometrik olarak toplam alanın değişim hızı, yüksekliğin noktasal değişim hızının integraline eşittir. Türev ile integralin bu yer değişimine kısaca *yer değiştirme* diyeceğiz; her iki gradyan tahmin edicisi de buna dayanır. İlk bakışta bu özdeşlik zararsız görünür; ne de olsa türev fark bölümlerinin limiti, integral toplamların limitidir ve sonlu toplamlar ile farklar her zaman yer değiştirebilir. Ne var ki iki limitin sırasını değiştirmek hiçbir zaman kendiliğinden geçerli değildir ve düzenlilik koşulları gerektirir. Sınırlı bir $x$ aralığında $\partial_\theta f$ kısmi türevinin her iki değişkende sürekli olması yeterlidir. Sınırsız bir tanım kümesinde ise $\theta$ yakınındaki tüm $\theta'$ değerleri için $|\partial_\theta f(x,\theta')|$ büyüklüğünü üstten sınırlayan integrallenebilir bir $x$ fonksiyonuna da ihtiyaç duyarız (:cite:`Folland.1999` kaynağından ispatsız aktarılan baskın yakınsama teoreminin doğrudan bir sonucu). Normal yoğunluklu $f(x,\theta)=x^2p_\theta(x)$ örneğimizde böyle baskın bir sınır her zaman vardır; çünkü Gauss kuyruğu herhangi bir polinomun büyümesinden daha hızlı sönümlenir.

<!--en:a40c20bc-->
### Leibniz Kuralı

<!--en:e93e67ef-->
İntegral sınırları da $\theta$ ile birlikte hareket ettiğinde yalın yer değiştirme eksik kalır ve yanlış sonuç verir. Leibniz kuralı eksik kalan sınır terimlerini tamamlar: iç bölgedeki değişim ile süpürülen sınırların katkısı doğrudan toplanır (:numref:`fig_mdl-leibniz-boundary`).

<!--en:fe9a187b-->
**Önerme (Leibniz kuralı).** *Açık bir aralıktaki $\theta$ değerleri için $\{(x,\theta):x\in[a(\theta),b(\theta)]\}$ kümesini kapsayan bir bölgede $f$ ve $\partial_\theta f$ sürekli, $a$ ve $b$ ise türevlenebilir olsun. Bu durumda*

<!--en:169bec48-->
**İspat.** $H(\alpha,\beta,\theta)=\int_\alpha^\beta f(x,\theta)\,dx$ tanımlayalım. Kalkülüsün temel teoremine göre $\partial_\beta H=f(\beta,\theta)$ ve $\partial_\alpha H=-f(\alpha,\theta)$ olur; sınırlı $[\alpha,\beta]$ aralığındaki yer değiştirme ise $\partial_\theta H=\int_\alpha^\beta\partial_\theta f\,dx$ verir. Her üç kısmi türev de sürekli olduğundan, çok değişkenli zincir kuralı (:numref:`sec_mdl-chain-rule-graphs`) $\theta\mapsto H(a(\theta),b(\theta),\theta)$ bileşimine uygulanır ve üç terimi $a'(\theta)$, $b'(\theta)$ ile $1$ ağırlıklarıyla birleştirir. $\blacksquare$

<!--en:c19a50dc-->
![Tekdüze dağılım örneği olan $[0,\theta]$ üzerindeki $f(x,\theta)=x/\theta$ için Leibniz kuralı. $\theta$ değeri $d\theta$ kadar arttığında integrant eğrisi $f(\cdot,\theta+d\theta)$ konumuna kayar (kesikli çizgi; burada aşağı indiğinden taralı bölge kaybedilen alanı gösterir), sağ sınır ise dışarı doğru hareket ederek $f(b,\theta)$ yüksekliğinde ve $b'\,d\theta$ genişliğinde bir şerit süpürür.](../img/mdl-cal-leibniz-boundary.svg)

<!--en:247352ce-->
Sınır terimini göz ardı etmek küçük bir yaklaşıklama hatası değildir; türevin işaretini bile tersine çevirebilir. $X$ değişkeninin $[0,\theta]$ aralığında $1/\theta$ yoğunluğuyla tekdüze dağıldığını varsayalım. Ortalaması $\mathbb{E}[X]=\int_0^\theta\frac x\theta\,dx=\frac\theta2$ ve bunun türevi $+\tfrac12$ olur. Yalnızca integrantın türevini almak $\int_0^\theta-\frac{x}{\theta^2}\,dx=-\tfrac12$ sonucunu, yani ters işareti verir. Üst sınır katkısı olan $f(\theta,\theta)\,b'(\theta)=\frac\theta\theta\cdot1=1$ eklendiğinde $-\tfrac12+1=+\tfrac12$ gerçek türevi geri kazanılır. Bir dağılımın desteği parametreye bağlı olduğu her durumda yalın yer değiştirme tek başına geçersizdir (:exref:`ex_mdl-integral-calculus-moving-support` alıştırması $\mathbb{E}[X^2]$ durumunu çözer).

<!--en:32f61b8d-->
### Log-İntegral-Exp

<!--en:0c269f13-->
Yer değiştirme işlemi, log-sum-exp fonksiyonunun sürekli karşılığını da üretir. Zincir kuralını ve :eqref:`eq_mdl-diff-under-integral` bağıntısını $\log\int e^{\theta x}p(x)\,dx$ ifadesine uyguladığımızda şunu elde ederiz:

<!--en:e600e67b-->
Sağ taraf, $e^{\theta x}p(x)$ ile orantılı üstel *eğilmiş* yoğunluk altında $x$ değişkeninin ortalamasıdır. Standart normal yoğunluk için $\theta z-\tfrac12z^2=\tfrac12\theta^2-\tfrac12(z-\theta)^2$ özdeşliğiyle tam kareye tamamlama yapıldığında eğilmiş yoğunluğun $\mathcal N(\theta,1)$ olduğu ve $\log\mathbb{E}[e^{\theta Z}]=\theta^2/2$ ifadesinin $\theta$ türevinin gerçekten de eğilmiş ortalamayı verdiği görülür. Tıpkı log-sum-exp gradyanının softmax vektörü olması gibi, log-integral-exp türevi de bir beklentidir. Bu özdeşlikle :numref:`sec_mdl-exponential-family` içinde log-bölüşüm fonksiyonunun $A'(\eta)$ türevi olarak yeniden karşılaşacağız.

<!--en:1b3e03ee-->
## Skor Fonksiyonu ve Yol Boyunca Gradyanlar

<!--en:94ff0dca-->
Beklenen bir kayba yer değiştirme kuralını uygulamak $\int g(x)\,\partial_\theta p_\theta(x)\,dx$ integralini verir. Ne yazık ki bu integrali doğrudan Monte Carlo örneklemesiyle tahmin edemeyiz: $\partial_\theta p_\theta$ bir olasılık yoğunluğu değildir (hem pozitif hem negatif değerler alır ve integrali sıfırdır), dolayısıyla ondan örnek çekemeyiz. İki basit özdeşlik bu integrali yeniden örneklerle tahmin edilebilecek bir beklentiye dönüştürür.

<!--en:19b0f589-->
### Skor Fonksiyonu Tahmin Edicisi

<!--en:1dc30004-->
$p_{\boldsymbol\theta}$, $\boldsymbol\theta$ ile parametrelendirilmiş bir yoğunluk olsun. Zincir kuralını $\log p_{\boldsymbol\theta}(x)$ ifadesine uygulamak **log-türev özdeşliğini** verir:

<!--en:56acc4b3-->
Sözlü olarak, bir yoğunluğun gradyanı yoğunluğun kendisi ile logaritmasının gradyanının çarpımına eşittir; $\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}$ biçimindeki bu vektöre **skor** adı verilir. Yer değiştirme geçerli olduğunda ve $p_{\boldsymbol\theta}$ yoğunluğunun desteği $\boldsymbol\theta$ ile hareket etmediğinde skorun beklentisi sıfırdır: $\mathbb{E}[\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\int\nabla_{\boldsymbol\theta}p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}\int p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}1=\mathbf 0$. $[0,\theta]$ üzerindeki tekdüze yoğunluk sabit desteğin neden şart olduğunu gösterir: bu dağılımın skoru $\partial_\theta\log(1/\theta)=-1/\theta$ olup beklentisi $-1/\theta\ne0$ çıkar; çünkü $\int_0^\theta p_\theta(x)\,dx=1$ bağıntısının türevini almak $p_\theta(\theta)=1/\theta$ sınır terimini de katar. Skorun sıfır ortalamalı olma özelliği aynı zamanda Fisher bilgisinin başlangıç noktasıdır (:numref:`sec_mdl-maximum_likelihood`).

<!--en:07bc2d7f-->
:eqref:`eq_mdl-log-derivative` bağıntısını $\boldsymbol\theta$ parametresine bağlı olmayan bir $g(x)$ fonksiyonuyla çarpıp integralini almak **skor fonksiyonu özdeşliğini** verir:

<!--en:4a3fd967-->
Bu özdeşlik, beklenen bir kaybın gradyanını yeniden $p_{\boldsymbol\theta}$ altındaki bir beklentiye çevirir: her örneğin $g(x)$ kaybı, $\boldsymbol\theta$ parametresinin o örneğin log-olasılığını ne ölçüde artırdığıyla ağırlıklandırılır. Bunu Monte Carlo ile tahmin etmek için $x_i\sim p_{\boldsymbol\theta}$ örnekleri çeker ve $g(x_i)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x_i)$ değerlerinin ortalamasını alırız. Pekiştirmeli öğrenmede bu yöntem, politika gradyanı yöntemlerinin (:numref:`sec_policygradient`) REINFORCE tahmin edicisidir :cite:`Williams.1992`. ($g$ fonksiyonu doğrudan $\boldsymbol\theta$ parametresine de bağlıysa çarpım kuralı ifadeye yalnızca $\mathbb{E}[\nabla_{\boldsymbol\theta}g(X,\boldsymbol\theta)]$ terimini ekler.)

<!--en:20003492-->
Skor sıfır ortalamalı olduğundan, tahmin ediciye yanlılık katmaksızın $g(X)$ içinden ($x$ değişkeninden bağımsız) herhangi bir sabit $b$ **taban çizgisini** çıkarabiliriz (:numref:`sec_baselines`): $\mathbb{E}[(g(X)-b)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\mathbb{E}[g(X)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]$. $b$ sabitini iyi seçmek tahminin varyansını önemli ölçüde düşürebilir.

<!--en:973453ba-->
### Yol Boyunca Tahmin Edici

<!--en:bccdef04-->
İkinci özdeşlik, örneğin $\boldsymbol\theta$ parametresine dair belleğini geri kazandırır. Çoğu zaman $p_{\boldsymbol\theta}$ dağılımından gelen bir örnek, dağılımı $\boldsymbol\theta$ parametresine bağlı olmayan yardımcı bir $\mathbf z\sim q$ gürültü değişkenine belirlenimci bir $x=T_{\boldsymbol\theta}(\mathbf z)$ dönüşümü uygulanarak üretilebilir. Örneğin $\mathcal N(\mu,\sigma^2)$ dağılımlı bir normal rastgele değişken, $z\sim\mathcal N(0,1)$ olmak üzere yalnızca $\mu+\sigma z$ biçimindedir. Beklentiyi $\mathbf z$ üzerinden bir integral olarak yeniden yazmak $\boldsymbol\theta$ parametresini yoğunluktan tamamen çıkarır; böylece yer değiştirme **yol boyunca özdeşliği** verir:

<!--en:aeefe2e5-->
Yoğunluğun türevini almak yerine bu tahmin edici doğrudan örneğin içinden türev alır: otomatik türev alma $\boldsymbol\theta$ parametresinden $T_{\boldsymbol\theta}$ üzerinden $g$ fonksiyonuna uzanan yolu izler. *Yeniden parametrelendirme hilesi* olarak bilinen bu yöntem, değişimsel öz-kodlayıcıların Gauss gizil değişkenleri üzerinden geri yayılım yapma biçimidir :cite:`Kingma.Welling.2014,rezende2014stochastic`. Tahmin edicinin kendisi daha eskidir: benzetim literatürü onu uzun süredir yol boyunca türev ve sonsuz küçük pertürbasyon türevi adlarıyla kullanmıştır :cite:`Mohamed.Rosca.Figurnov.ea.2020`. Geçerli kullanımı için $T_{\boldsymbol\theta}$ dönüşümünün $\boldsymbol\theta$ cinsinden türevlenebilir olması, $g$ fonksiyonunun yol boyunca türevlenebilir olması ($X$ sürekli bir yoğunluğa sahip olduğunda Lipschitz bir $g$ yeterlidir) ve yer değiştirme için integrallenebilir bir baskın sınırın bulunması gerekir. İntegral, $q$ yoğunluğu sabit kalan $\mathbf z$ üzerinden alındığından, $X$ desteği $\boldsymbol\theta$ ile hareket etse bile hiçbir sınır teriminin ortaya çıkmadığına dikkat edin.

<!--en:a7c17d2f-->
$g$ üzerindeki türevlenebilirlik koşulu göz ardı edebileceğimiz teknik bir ayrıntı değildir. $X=\theta+z$ olmak üzere pozitif $x$ için $1$, aksi halde $0$ değerini alan $g(x)=\mathbf{1}(x>0)$ basamak fonksiyonunu düşünelim. Gerçek beklenti olan $\mathbb{E}[g(X)]=P(z>-\theta)$ fonksiyonunun türevi $\varphi(\theta)=e^{-\theta^2/2}/\sqrt{2\pi}$ olup $\theta=1.5$ noktasında yaklaşık $0.13$ değerini alır. Oysa yol boyunca örnek olan $\partial_\theta\mathbf{1}(\theta+z>0)$, olasılığı sıfır olan tek $z=-\theta$ noktası dışındaki her $z$ için $0$ değerindedir; dolayısıyla yol boyunca tahmin edici $1$ olasılıkla $0$ döndürür. Buna karşılık $\mathbf{1}(x>0)\,z$ skor fonksiyonu örneğinin beklentisi $\int_{-\theta}^\infty z\,\varphi(z)\,dz=\bigl[-\varphi(z)\bigr]_{-\theta}^\infty=\varphi(\theta)$ olup tam türevi yakalar. Skor fonksiyonu tahmin edicisi ne $g$ üzerinden ne de örnekleme adımı üzerinden türev aldığından, süreksiz kayıplara ve $\boldsymbol\theta$ parametresinden örneğe türevlenebilir bir yolun bulunmadığı Bernoulli ya da kategorik seçimler gibi kesikli dağılımlara eşit ölçüde uygulanabilir.

<!--en:083e36f9-->
### İki Tahmin Edicinin Karşılaştırılması

<!--en:1ad6927b-->
Artık aynı türevin iki yansız tahmin edicisine sahibiz ve $X=\theta+z$ ile kurulan $\ell(\theta)=\mathbb{E}[X^2]$ ortak örneğimiz her ikisinin varyansını elle hesaplayabilecek kadar yalındır. Yol boyunca tahmin edicide tek bir örnek, varyansı $\textrm{Var}(2X)=4$ olan $\partial_\theta(\theta+z)^2 = 2X$ katkısını yapar. Skor fonksiyonu tahmin edicisinde ise normal konum ailesinin skoru $\partial_\theta\log p_\theta(X)=X-\theta=z$ olduğundan tek bir örnek $X^2z$, bir $b$ taban çizgisi kullanıldığında ise $(X^2-b)z$ katkısını sağlar. $X^2z$ çarpımının varyansını bulmak için tamamı $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$ Stein özdeşliğinden (:numref:`subsec_mdl-integration-by-parts`) elde edilen $\mathbb{E}[z^2]=1$, $\mathbb{E}[z^4]=3$ ve $\mathbb{E}[z^6]=15$ standart normal momentlerini kullanırız. Simetri gereği ikinci momentte $z$ değişkeninin tüm tek kuvvetleri sıfırlanır:

<!--en:e07e4c80-->
Ortalamanın karesi $(2\theta)^2$ çıkarıldığında geriye $\theta^4+14\theta^2+15$ varyansı kalır. Varyansı en aza indiren sabit taban çizgisinin $b^\star=\theta^2+3$ olduğu görülür ve bu seçim varyansı $8\theta^2+6$ değerine indirir (:exref:`ex_mdl-integral-calculus-quartic-estimators` alıştırması). $\theta=1.5$ noktasında tek örnek standart sapmaları yol boyunca tahmin edici için $2$, yalın skor fonksiyonu tahmin edicisi için $7.18$ ve en uygun taban çizgili skor fonksiyonu tahmin edicisi için $4.90$ olur. Taban çizgisi belirgin bir iyileşme sağlasa da her $\theta$ için $8\theta^2+6>4$ olduğundan bu kayıp fonksiyonunda aradaki farkı tamamen kapatamaz.

<!--en:ebeef0a1-->
Kapalı biçimli bu üç öngörüyü tek bir Monte Carlo benzetiminde sınayalım. Yol boyunca türev yalnızca $2x_i$ olduğundan burada otomatik türev almaya bile ihtiyacımız yoktur. Cebirimiz doğruysa üç örneklem standart sapması $2$, $7.18$ ve $4.90$ yakınlarına düşmeli ve her örneklem ortalaması gerçek türev olan $3$ değerinin birkaç $\mathrm{sd}/\sqrt n$ standart hata uzağında kalmalıdır.

<!--en:e2d6216f-->
Tipik çalıştırmalarda üç ortalama da $3$ değerinin birkaç standart hata komşuluğunda yer alır ve deneysel standart sapmalar kapalı biçimli öngörülerle yüzde birkaç fark içinde örtüşür. Sabit bir örneklem bütçesinde yol boyunca tahmin, yalın skor fonksiyonu tahmininden yaklaşık $3.6$ kat daha doğrudur; eşdeğer bir ifadeyle, yalın skor fonksiyonu tahmin edicisinin aynı hassasiyete ulaşması için yaklaşık on üç kat daha fazla örneğe ihtiyacı vardır.

<!--en:725435cb-->
Bununla birlikte, yol boyunca tahmin edicinin her zaman daha düşük varyansa sahip olduğu sonucuna varmak hata olur. Beklentisinin gerçek türevi $\omega\cos(\omega\theta)e^{-\omega^2/2}$ olan salınımlı $g(x)=\sin(\omega x)$ kaybını ele alalım. Yol boyunca örnek olan $\omega\cos(\omega X)$, $\omega$ frekansıyla ölçeklenir ve standart sapması $\omega/\sqrt2$ değerine yakındır; buna karşın skor fonksiyonu örneği olan $\sin(\omega X)\,z$, $|\sin|\le1$ olduğundan en fazla $\sqrt{\mathbb{E}[z^2]}=1$ standart sapmaya sahiptir. Bir integrant hızla salındığında kendi değerleri sınırlı kalsa bile türevi çok büyüyebilir. Daha önce çekilen örnekleri yeniden kullanarak iki tahmin ediciyi $\omega=1$ ve $\omega=3$ değerlerinde karşılaştıralım.

<!--en:c418b70d-->
Daha $\omega=1$ değerinde bile skor fonksiyonu tahmin edicisi daha küçük yayılıma sahiptir (yaklaşık $0.7$ karşısında $0.5$); $\omega=3$ değerinde ise üç kat farkla üstün gelir (yaklaşık $2.1$ karşısında $0.7$). Her iki örneklem ortalaması da birkaç standart hata içinde tam türevlerle uyuşur.

<!--en:c9dee437-->
Hiçbir tahmin edici her problemde baskın değildir. Yol boyunca tahmin edici $g$ fonksiyonunun türevini aldığından $g'$ büyük olduğunda varyansı büyür; skor fonksiyonu tahmin edicisi ise $g$ değerini skorla çarptığından bizzat $g$ büyük olduğunda varyansı büyür. Her iki durumda da belirli bir doğruluk için kaç örnek gerektiğini tek örnek standart sapması $\sigma$ belirler. $\sigma$ aynı zamanda örnek çektiğimiz dağılıma da bağlı olduğundan, $\sigma$ değerini küçülten bir öneri dağılımı seçmek doğrudan :numref:`sec_mdl-bayesian-computation` içinde ele alacağımız önem örneklemesine götürür.

<!--en:30ac03ff-->
## Özet

<!--en:d111d520-->
Bir modelin parametreleri kendi örneklerinin dağılımını yönettiğinde, beklenen bir kaybın gradyanı Monte Carlo örneklemesiyle tahmin edilebilmeden önce yeniden bir beklenti biçiminde yazılmalıdır. Bunu yapmanın her iki yolu da türevi integralin içine geçirir; bu adım integrallenebilir bir baskın sınır ve integral sınırları parametreyle hareket ettiği her durumda Leibniz kuralının sınır terimlerini gerektirir. Skor fonksiyonu özdeşliği log-yoğunluğun türevini alır; keyfi $g$ kayıpları ve kesikli rastgele değişkenler için çalışır, ancak örnekleri $g$ büyüklüğüyle ölçeklendiğinden iyi bir taban çizgisi olmadan gürültülü kalabilir. Yol boyunca özdeşlik ise yeniden parametrelendirilmiş bir örneğin içinden türev alır; türevlenebilir bir $g$ gerektirir ve her zaman olmasa da çoğu durumda çok daha düşük varyansa ulaşır. Her iki tahmin edicinin kök ortalama kare hatası $\sigma/\sqrt n$ (:numref:`subsec_mdl-monte-carlo`) olduğundan, belirli bir problemde hangisinin tercih edileceğine tek örnek standart sapması $\sigma$ karar verir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:dff04ff2-->
1. **Hareketli destek.** $\theta>0$ olmak üzere $X$ değişkeni $[0,\theta]$ üzerinde tekdüze dağılsın; böylece $\ell(\theta)=\mathbb{E}[X^2]=\int_0^\theta \tfrac{x^2}{\theta}\,dx=\tfrac{\theta^2}{3}$ ve $\ell'(\theta)=\tfrac{2\theta}{3}$ olur.
    1. :eqref:`eq_mdl-leibniz` Leibniz kuralıyla $\ell$ fonksiyonunun türevini alın. Sonucun hangi kısmını :eqref:`eq_mdl-diff-under-integral` yalın yer değiştirmesi üretir ve hangi kısmını kaçırır?
    1. Destek üzerinde $\log p_\theta(x)=-\log\theta$ geçerlidir. :eqref:`eq_mdl-score-function-gradient` içindeki $X^2\,\partial_\theta\log p_\theta(X)$ skor fonksiyonu tahmin edicisinin beklentisini hesaplayın. Ardından $g$ fonksiyonunun $[0,\infty)$ üzerinde sürekli olduğunu varsayın. $g(X)\,\partial_\theta\log p_\theta(X)$ ortalamasının, $\mathbb{E}[g(X)]=\int_0^\theta g(x)\,p_\theta(x)\,dx$ ifadesine uygulanan :eqref:`eq_mdl-diff-under-integral` yalın yer değiştirmesine eşit olduğunu gösterin. $\frac{d}{d\theta}\mathbb{E}[g(X)]$ türevinin bir tahmini olarak yanlılığı $g(\theta)$ ve $\theta$ cinsinden nedir?
    1. $U$ değişkeni $[0,1]$ üzerinde tekdüze olmak üzere $X=\theta U$ yazın ve :eqref:`eq_mdl-pathwise-gradient` yol boyunca tahmin edicisinin beklentisini hesaplayın. $X$ desteği $\theta$ ile birlikte hareket ettiği halde neden sınır terimine ihtiyaç duymaz?
   :exlabel:`ex_mdl-integral-calculus-moving-support`

<!--en:65cfcb7c-->
1. [code] **Dördüncü dereceden kayıpta tahmin edici varyansı.** ● $X\sim\mathcal N(\theta,1)$ için $X=\theta+z$ yazalım ve $s(X)=\partial_\theta\log p_\theta(X)=z$ skoru göstersin.
    1. $\frac{d}{d\theta}\mathbb{E}[X^4]=4\theta^3+12\theta$ olacak biçimde $g(X)=X^4$ alın. :eqref:`eq_mdl-pathwise-gradient` üzerinden tek örnek yol boyunca tahmin edicisini ve :eqref:`eq_mdl-score-function-gradient` üzerinden tek örnek skor fonksiyonu tahmin edicisini türetin. Her ikisinin de $4\theta^3+12\theta$ ortalamasına sahip olduğunu göstermek için :exref:`ex_mdl-integral-calculus-gaussian-normalizers` (b) alıştırmasındaki özdeşliği kullanın.
    1. Sabit bir $b$ taban çizgisi için $(g(X)-b)\,s(X)$ varyansının $b^\star=\mathbb{E}[g(X)s(X)^2]/\mathbb{E}[s(X)^2]$ seçimiyle en aza indiğini gösterin. $g(X)=X^2$ için $b^\star=\theta^2+3$ olduğunu kanıtlayın ve $\mathbb{E}[z^2]=1$, $\mathbb{E}[z^4]=3$, $\mathbb{E}[z^6]=15$ momentlerini kullanarak metinde aktarılan $4$, $\theta^4+14\theta^2+15$ ve $8\theta^2+6$ varyanslarını türetin.
    1. $g(X)=X^4$ için $b^\star$ değerini bulun. $\theta\in\{0,1,2\}$ noktalarında $10^6$ örnekle yol boyunca tahmin edicinin, skor fonksiyonu tahmin edicisinin ve taban çizgili skor fonksiyonu tahmin edicisinin standart sapmalarını tahmin edin. Taban çizgisinin kazancı hangi $\theta$ değerinde en büyüktür ve yol boyunca tahmin ediciyle arasındaki farkı herhangi bir noktada kapatabilir mi? Sıralamayı $g'$ ve $g$ büyüklüklerinden yola çıkarak açıklayın.
    1. $\theta=1.5$ noktasında $g(x)=\mathbf{1}(x>0)$ alın. Metin, yol boyunca tahmin edicinin hemen her örnek için $0$ çıktığını, $\mathbf{1}(x>0)\,z$ skor fonksiyonu tahmin edicisinin ise doğru ortalama olan $\varphi(\theta)=0.1295$ değerini verdiğini gösterir. Her ikisini de benzetimle doğrulayın.
   :exlabel:`ex_mdl-integral-calculus-quartic-estimators`

<!--en:912fec6b-->
1. [extended] **Yazı tura üzerinden gradyanlar.** ●● $x$ kesikli bir seçim olduğunda $\theta$ parametresinden örneğe türevlenebilir bir yol yoktur; dolayısıyla yol boyunca tahmin edici mevcut değildir. Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` gibi sürekli gevşetmeler türevlenebilir bir vekil oluşturur; doğrudan geçişli tahmin ediciler :cite:`Bengio.Leonard.Courville.2013` ise ileri geçişte sert örneği, geri geçişte vekili kullanır ve her ikisi de özgün amaç için yanlıdır. Bu problem söz konusu yanlılığı ölçer. :citet:`Tucker.Mnih.Maddison.ea.2017` bunu küçük bir örnek problem üzerinde gösterir. Tek bir Bernoulli değişkeni olan $b\in\{0,1\}$, bir $\theta$ logiti için $P(b=1)=\sigma(\theta)$ olasılığına sahiptir ve amaç fonksiyonu $t=0.45$ hedefiyle $\ell(\theta)=\mathbb{E}[(b-t)^2]$ olarak tanımlanır. $U$, $(0,1)$ üzerinde tekdüze olsun; $\zeta=\log U-\log(1-U)$ ve $\tau>0$ sıcaklığı için Gumbel-softmax gevşetmesinin iki sınıflı özel durumu olan $z=\sigma\bigl((\theta+\zeta)/\tau\bigr)$ tanımlansın.
    1. $\ell(\theta)$ ve $\ell'(\theta)$ ifadelerini kapalı biçimde hesaplayın. Hangi $\sigma(\theta)$ olasılığı $\ell$ kaybını en aza indirir ve sonlu bir $\theta$ buna ulaşır mı?
    1. Her $\tau$ için $b=\mathbf{1}(z>\tfrac12)$ seçiminin $P(b=1)=\sigma(\theta)$ koşulunu sağladığını gösterin.
    1. $\ell'(\theta)$ için üç tek örnek tahmin edicisi gerçekleştirin: $\ell(\theta)$ taban çizgili REINFORCE :eqref:`eq_mdl-score-function-gradient`; $\frac{d}{d\theta}(z-t)^2$ gevşetilmiş tahmin edicisi; ve kayıpta sert örneği, türevde gevşetilmiş örneği kullanan $2(b-t)\frac{dz}{d\theta}$ doğrudan geçişli tahmin edicisi. $\theta\in\{-2,0,2\}$ ve $\tau\in\{1,0.5,0.1\}$ değerleri için her tahmin edicinin ortalamasını ve standart sapmasını $\ell'(\theta)$ karşısında tablolaştırın. Her tahmin edicinin yanlılığı $\theta$ ve $\tau$ değerlerine nasıl bağlıdır?
    1. REINFORCE taban çizgisini geçmiş kayıpların üstel hareketli ortalamasıyla değiştirerek, her $\tau$ değerinde REINFORCE, gevşetilmiş tahmin edici ve doğrudan geçişli tahmin edici ile $\theta=0$ noktasından başlayıp $1$ adım büyüklüğüyle $5000$ adım boyunca $\theta$ üzerinde stokastik gradyan inişi çalıştırın. Her çalıştırma boyunca $\ell(\theta)$ değerini çizin. $U$ üzerinde sayısal tümlevlemeyle $R_\tau(\theta)=\mathbb{E}[(z-t)^2]$ gevşetilmiş amacını hesaplayın ve minimum noktasını gevşetilmiş çalıştırmaların yerleştiği $\theta$ değerleriyle karşılaştırın. $\tau$ sıcaklığını düşürmek gevşetilmiş tahmin edicinin yanlılığı ile varyansı arasında nasıl bir ödünleşim kurar?
   :exlabel:`ex_mdl-integral-calculus-coin-flip`

<!--en:bc62d015-->
[Tartışmalar](https://d2l.discourse.group/t/36878)

<!--en:bc41bda6-->
Beklentiler ve Gradyanları<br>**integral işareti altında türev alma · Leibniz kuralı · skor fonksiyonu (REINFORCE) · yol boyunca yeniden parametrelendirme · varyans ödünleşimleri**

<!--en:7bf6c776-->
::: {.slide title="Parametreler Örnekleme Dağılımını Yönettiğinde"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:ddd904f1-->
- **Parametreli örneklemenin ortaya çıktığı yerler:** VAE modelleri $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}_{\boldsymbol{\theta}}, \operatorname{diag}(\boldsymbol{\sigma}_{\boldsymbol{\theta}}^2))$ gizil kodlarını, pekiştirmeli öğrenme politikaları ise $a \sim \pi_{\boldsymbol{\theta}}(a \mid s)$ eylemlerini örnekler.

<!--en:d5c84a15-->
- **Çizgeyi koparan engel:** Ham bir $x_i \sim p_{\boldsymbol{\theta}}$ örneği, kendisini $\boldsymbol{\theta}$ parametresine bağlayan hiçbir hesaplama çizgesi bulunmayan yalın bir sayıdır.

<!--en:c2bd7d0a-->
- **Ortak örnek:** $X \sim \mathcal{N}(\theta, 1)$ ve $\ell(\theta) = \mathbb{E}[X^2] = \theta^2 + 1$ için $\theta = 1.5$ noktasındaki gerçek eğim $\ell'(1.5) = 2\theta = 3$ değeridir.

<!--en:9d932056-->
::: {.slide title="İntegral Olarak Beklentiler ve Monte Carlo Hatası"}

<!--en:c645f0a9-->
[Temeller]{.kicker}

<!--en:57ff7198-->
- **İntegral olarak beklenti:** $\mathbb{E}_{X \sim p}[g(X)] = \int_{\mathcal{X}} g(x)p(x)\,dx$ integrali $\hat{\mu}_n = \frac{1}{n}\sum_{i=1}^n g(x_i)$ ortalamasıyla yaklaşık hesaplanır.

<!--en:e33e26cd-->
- **Boyuttan bağımsız RMSE ($\sigma/\sqrt{n}$):** Kök ortalama kare hata, $d$ boyutundan bağımsız olarak $\sigma/\sqrt{n}$ hızıyla ölçeklenir.

<!--en:b0ca989b-->
- **Karşılaştırma ölçütü:** Herhangi bir yansız gradyan tahmin edicisinin örneklem verimliliğini tek örnek standart sapması $\sigma$ belirler.

<!--en:7ecd8cca-->
::: {.slide title="İntegral İşareti Altında Türev Alma: Yer Değiştirme"}

<!--en:cd018cc7-->
[Limitlerin Sırasını Değiştirme]{.kicker}

<!--en:cf13888c-->
- **İç bölgede yer değiştirme:** Sabit $\mathcal{X}$ desteği üzerinde $\frac{d}{d\theta}\int_{\mathcal{X}} f(x, \theta)\,dx = \int_{\mathcal{X}} \frac{\partial f}{\partial\theta}(x, \theta)\,dx$.

<!--en:2a64fffd-->
- **Düzenlilik koşulları:** Sınırlı $[a, b]$ üzerinde $\partial_\theta f$ türevinin ortak sürekliliği; sınırsız $\mathbb{R}$ üzerinde ise ek olarak integrallenebilir $|\partial_\theta f(x, \theta')| \le M(x)$ baskın sınırı (Gauss kuyrukları bunu sağlar).

<!--en:a816b28d-->
::: {.slide title="Log-İntegral-Exp ve Üstel Aile Eğilmesi"}

<!--en:995312ec-->
[Sürekli Softmax]{.kicker}

<!--en:30a12eb6-->
- **Log-bölüşüm türevi:** $\log\int e^{\theta x}p(x)\,dx$ ifadesinin yer değiştirmeyle türevini almak, $\tilde{p}_\theta(x) \propto e^{\theta x}p(x)$ altında eğilmiş $\mathbb{E}_{X \sim \tilde{p}_\theta}[X]$ beklentisini verir.

<!--en:e84b7451-->
- **Standart normal doğrulaması:** $Z \sim \mathcal{N}(0, 1)$ için $\log\mathbb{E}[e^{\theta Z}] = \tfrac{1}{2}\theta^2$ ifadesinin türevi $\theta$ olup $\tilde{p}_\theta = \mathcal{N}(\theta, 1)$ ortalamasıyla örtüşür.

<!--en:d1c13cdb-->
::: {.slide title="Leibniz Kuralı: Hareketli İntegral Sınırları"}

<!--en:9f17d24d-->
[Hareketli Destek]{.kicker}

<!--en:8e640428-->
- **İç kayma + süpürülen sınırlar:** $a(\theta)$ ve $b(\theta)$ sınırları $\theta$ ile hareket ettiğinde toplam alan hem integrant tavanının düşey kayması ($\int_a^b \partial_\theta f\,dx$) hem de uç noktaların yatay süpürmesi ($f(b,\theta)b' - f(a,\theta)a'$) nedeniyle değişir.

<!--en:1ebebf63-->
- **Çok değişkenli zincir kuralıyla ispat (§{sec_mdl-chain-rule-graphs}):** $H(\alpha, \beta, \theta) = \int_\alpha^\beta f(x, \theta)\,dx$ tanımlayın. Kalkülüsün temel teoremiyle $\partial_\beta H = f(\beta, \theta)$ ve $\partial_\alpha H = -f(\alpha, \theta)$, sınırlı yer değiştirmeyle de $\partial_\theta H = \int_\alpha^\beta \partial_\theta f\,dx$ bulunur. $\frac{d}{d\theta}H(a(\theta), b(\theta), \theta)$ türevi üç yol çarpımını toplar.

<!--en:dc8fa72c-->
::: {.slide title="Sınır Terimlerini Yok Saymak İşareti Neden Ters Çevirir?"}

<!--en:66bdb56c-->
[Hareketli Destek Tuzağı]{.kicker}

<!--en:d003adf3-->
- **Tekdüze$(0, \theta)$ ortalaması:** $\mathbb{E}[X] = \int_0^\theta \frac{x}{\theta}\,dx = \frac{\theta}{2}$ beklentisinin gerçek türevi $+\frac{1}{2}$ değeridir.

<!--en:be336091-->
- **Saf yer değiştirme ters işaret verir:** Yalnızca içeride türev almak $\int_0^\theta -\frac{x}{\theta^2}\,dx = -\frac{1}{2}$ sonucunu üretir.

<!--en:31bec4da-->
- **Leibniz sınır terimi:** Üst duvar süpürmesi $f(\theta, \theta)b'(\theta) = 1 \cdot 1 = +1$ eklendiğinde $-\frac{1}{2} + 1 = +\frac{1}{2}$ geri kazanılır.

<!--en:fd48abe7-->
::: {.slide title="Ham Yoğunluk Türevlerinden Neden Örnekleme Yapılamaz?"}

<!--en:c0dd27ee-->
[Monte Carlo Engeli]{.kicker}

<!--en:ba7c2eb4-->
- **$\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)$ bir yoğunluk değildir:** $\int g(x)\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)\,dx$ integralinde $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}$ negatif değerler alır ve integrali $\mathbf{0}$ olur.

<!--en:053f5925-->
- **Yeniden beklentiye dönen iki çıkış yolu:**
  1. *Skor fonksiyonu:* $p_{\boldsymbol{\theta}}(x)$ ile çarpıp bölün ($\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$).
  2. *Yol boyunca:* $\mathbf{z} \sim q(\mathbf{z})$ ile $X = T_{\boldsymbol{\theta}}(\mathbf{z})$ değişken değiştirmesini uygulayın.

<!--en:7e2b12f1-->
::: {.slide title="Log-Türev Hilesi ve Skor Fonksiyonu"}

<!--en:72fb7940-->
[Skor Fonksiyonu Özdeşliği]{.kicker}

<!--en:7a4b0e9f-->
- **REINFORCE özdeşliği:** $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}}\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$ eşitliği $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)]$ bağıntısını verir.

<!--en:9189fde2-->
- **Sıfır ortalamalı skor:** Sabit destek üzerinde $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ olur ($\mathcal{N}(\theta, 1)$ için $s_\theta(X) = X - \theta = Z$).

<!--en:45f7cbbd-->
- **Genellik:** $g(x)$ fonksiyonunun türevini hiç almadığından kesikli eylemler ve kara kutu ödüller için çalışır.

<!--en:b6c73342-->
::: {.slide title="Kontrol Değişkeni Taban Çizgileriyle Varyans Azaltımı"}

<!--en:f3d2f84c-->
[Taban Çizgisi Çıkarma]{.kicker}

<!--en:18cf286f-->
- **Yansız taban çizgisi çıkarma:** $\mathbb{E}[s_\theta(X)] = 0$ olduğundan $g(X)$ yerine herhangi bir $b$ sabiti için $g(X) - b$ koymak ortalamayı değiştirmez.

<!--en:25e62144-->
- **En uygun sabit taban çizgisi:** $b^\star = \frac{\mathbb{E}[g(X)s_\theta(X)^2]}{\mathbb{E}[s_\theta(X)^2]}$ ($g(X) = X^2$ için $= \theta^2 + 3$), varyansı $O(\theta^4)$ düzeyinden $8\theta^2 + 6 = O(\theta^2)$ düzeyine indirir.

<!--en:137c921f-->
::: {.slide title="Yol Boyunca (Yeniden Parametrelendirme) Tahmin Edici"}

<!--en:73f03067-->
[Örnekler Üzerinden Türev Alma]{.kicker}

<!--en:a38b4a2f-->
- **Yeniden parametrelendirme ($X = T_{\boldsymbol{\theta}}(\mathbf{z})$, $\mathbf{z} \sim q$):** Parametreden bağımsız $\mathbf{z}$ gürültüsüne değişken değiştirmek $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z} \sim q}[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))]$ bağıntısını verir.

<!--en:cb4c414d-->
- **$g$ üzerinden doğrudan zincir kuralı:** $\mathbf{x} = \boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z}$ için geri yayılım $g(\boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z})$ ifadesinin türevini düşük varyansla doğrudan alır.

<!--en:43e28602-->
::: {.slide title="Yol Boyunca Tahmin Edici Ne Zaman Başarısız Olur: Basamak Kayıpları ve Kesikli Seçimler"}

<!--en:ff8d5f64-->
[Türevlenebilirlik Sınırı]{.kicker}

<!--en:acea94ab-->
- **$\theta = 1.5$ noktasında $g(x) = \mathbf{1}(x > 0)$ basamak kaybı:** $\Phi(\theta)$ fonksiyonunun gerçek türevi $\varphi(1.5) \approx 0.1295$ değeridir.

<!--en:be87e9a8-->
- **Yol boyunca tahmin edici hemen hemen kesinlikle $0$ döndürür:** $\theta \mapsto \mathbf{1}(\theta + z > 0)$ basamağı, olasılığı sıfır olan $z = -\theta$ sıçraması dışında her yerde düzdür.

<!--en:9012c708-->
- **Skor fonksiyonu başarılı olur:** $\mathbb{E}[\mathbf{1}(\theta + Z > 0)Z] = \varphi(\theta) \approx 0.1295$.

<!--en:e220ec5d-->
::: {.slide title="E[X²] Üzerinde Analitik Varyans Karşılaştırması"}

<!--en:e8a496ed-->
[Tam Moment Hesabı]{.kicker}

<!--en:4f532f01-->
- **$\theta = 1.5$ noktasında $\ell(\theta) = \mathbb{E}[X^2]$ için tam varyanslar:**
  - *Yol boyunca ($2X$):* $\operatorname{Var} = 4 \implies \sigma = 2.000$.
  - *Skor + taban çizgisi ($b^\star = \theta^2+3$):* $\operatorname{Var} = 8\theta^2+6 \implies \sigma = 4.899$.
  - *Yalın REINFORCE ($X^2 Z$):* $\operatorname{Var} = \theta^4+14\theta^2+15 \implies \sigma = 7.181$ ($12.9\times$ daha yüksek varyans).

<!--en:86fef3fb-->
::: {.slide title="Monte Carlo Doğrulaması: Yol Boyunca Tahmin ve REINFORCE"}

<!--en:a55ebaca-->
[Deneysel Karşılaştırma]{.kicker}

<!--en:026d42ef-->
$\theta = 1.5$ noktasında $n = 200{,}000$ örnek çekmek, üç tahmin edicinin de $\ell'(1.5) = 3.0000$ için yansız olduğunu doğrular ve $2.000$, $7.181$ ile $4.899$ kuramsal standart sapmalarını bire bir yeniden üretir:

<!--en:038e4738-->
::: {.slide title="Skor Fonksiyonunun Üstün Geldiği Durum: Hızla Salınan Kayıplar"}

<!--en:a0923fa5-->
[Yüksek Frekans Rejimi]{.kicker}

<!--en:bdacecc5-->
Yol boyunca tahmin edici her zaman skor fonksiyonu tahmin edicisinden daha düşük varyansa mı sahiptir? **Hayır.** $\frac{d}{d\theta}\mathbb{E}[\sin(\omega X)] = \omega\cos(\omega\theta)e^{-\omega^2/2}$ türevine sahip salınımlı $g(x) = \sin(\omega x)$ kaybını düşünün:

<!--en:164bbae1-->
- **Yol boyunca varyans $|g'|^2 = O(\omega^2)$ ile ölçeklenir:** Tek bir yol boyunca örnek $\omega\cos(\omega X)$ olup standart sapması frekansla doğrusal olarak $\approx \omega/\sqrt{2}$ biçiminde büyür.

<!--en:6e3c9384-->
- **Skor fonksiyonu varyansı $|g|^2 \le 1$ ile sınırlıdır:** Tek bir skor örneği $\sin(\omega X)\,Z$ olup $|\sin(\omega X)| \le 1$ sağlandığından $\omega$ ne kadar büyürse büyüsün ikinci momenti en fazla $\mathbb{E}[Z^2] = 1$ kalır.

<!--en:2376a307-->
::: {.slide title="Karar Rehberi: Gradyan Tahmin Edicisi Seçimi"}

<!--en:5d233c39-->
[Tasarım Ödünleşimleri]{.kicker}

<!--en:0498280d-->
| Özellik / gereksinim | Skor fonksiyonu (REINFORCE) | Yol boyunca / yeniden parametrelendirme | Gevşetilmiş / doğrudan geçişli (ör. Gumbel-softmax) |

<!--en:e17bf90c-->
| **Temel formül** | $g(X)\,\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)$ | $\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))$ $= \mathbf{J}_{T}^\top \nabla_x g$ | Düzgün vekil $z_\tau = \sigma((\theta+\zeta)/\tau)$ türevini alır |

<!--en:f363d4a4-->
| **Türevlenebilir $g$ gerekir mi?** | **Hayır** (basamaklar ve kara kutu ödüllerde çalışır) | **Evet** ($g$ türevlenebilir/Lipschitz olmalıdır) | **Evet** (vekil kayıp türevlenebilir olmalıdır) |

<!--en:7d373e79-->
| **Kesikli $X$ ile çalışır mı?** | **Evet** (Bernoulli, kategorik eylemler) | **Hayır** (sürekli $T_{\boldsymbol{\theta}}(\mathbf{z})$ yolu yoktur) | **Evet** ($\tau$ sıcaklığında kesikli seçime yaklaşır) |

<!--en:3c989dd4-->
| **Yanlılık** | **Yansız** (sabit destek üzerinde) | **Yansız** (düzgün $g$ için) | **Yanlı** ($\tau \to 0$ iken yanlılık azalır, varyans patlar) |

<!--en:30aea8c3-->
| **Tek örnek varyansı** | $\|g(X)\|^2$ ile ölçeklenir ($b$ taban çizgisi ister) | $\|\nabla_x g(X)\|^2$ ile ölçeklenir (düzgün $g$ için düşüktür) | $\tau$ sıcaklığıyla denetlenir (yanlılık–varyans ödünleşimi) |

<!--en:62658bfe-->
::: {.slide title="Kavram Kontrolü: Beklentilerin Türevini Alma"}

<!--en:b6d9a92f-->
[Tekrar ve Uygulama]{.kicker}

<!--en:02d1b095-->
Leibniz kuralı, skor fonksiyonu ve yol boyunca tahmin ediciler üzerine şu üç soruyu çözün:

<!--en:14ca7ad6-->
1. **Hareketli destek yanlılığı:** $[0, \theta]$ üzerinde $p_\theta(x) = 1/\theta$ yoğunluklu $X \sim \mathrm{Uniform}(0, \theta)$ için skor $\partial_\theta \log(1/\theta) = -1/\theta$ değeridir. $\ell(\theta) = \mathbb{E}[X^2] = \theta^2/3$ için $X^2 \partial_\theta \log p_\theta(X)$ skor fonksiyonu tahmin edicisinin beklentisi nedir ve neden $\ell'(\theta) = 2\theta/3$ değerini kaçırır?

<!--en:fae67e1c-->
2. **Uniform$(0, \theta)$ dağılımını yeniden parametrelendirme:** Yol boyunca tahmin edicinin sınır terimine gerek duymadan $\ell'(\theta) = 2\theta/3$ tam yansız türevini vermesi için $U \sim \mathrm{Uniform}(0, 1)$ kullanarak $X \sim \mathrm{Uniform}(0, \theta)$ değişkenini nasıl yeniden parametrelendirirsiniz?

<!--en:5999e77b-->
3. **Yüksek boyutlarda varyans karşılaştırması:** $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\theta}, \mathbf{I}_d)$ için $g(\mathbf{x}) = \|\mathbf{x}\|_2^2$ alındığında REINFORCE hesabına giren $g(\mathbf{X})$ ile yol boyunca hesaba giren $\nabla_{\mathbf{x}} g(\mathbf{X}) = 2\mathbf{X}$ büyüklükleri $d$ boyutuyla nasıl ölçeklenir?

<!--en:b908ffa6-->
::: {.slide title="Kavram Kontrolü: Beklentilerin Türevini Alma (Devamı)"}

<!--en:b6d9a92f-2-->
[Tekrar ve Uygulama]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:9f92ab87-->
1. $\mathbb{E}[X^2(-1/\theta)] = -\frac{1}{\theta}\frac{\theta^2}{3} = -\frac{\theta}{3}$ bulunur; bu değer $\int_0^\theta x^2 \partial_\theta(1/\theta)\,dx$ saf iç yer değiştirmesine eşittir ve $f(\theta, \theta)b'(\theta) = \theta^2(1/\theta)(1) = +\theta$ Leibniz üst sınır terimini kaçırır ($-\frac{\theta}{3} + \theta = +\frac{2\theta}{3}$).

<!--en:06a74c08-->
2. Sabit $U \in [0, 1]$ desteği üzerinde $X = T_\theta(U) = \theta U$ yazın: yol boyunca tahmin edici $\partial_\theta(\theta U)^2 = 2\theta U^2$ olur ve beklentisi $2\theta\mathbb{E}[U^2] = 2\theta(\tfrac{1}{3}) = \frac{2\theta}{3}$ çıkar.

<!--en:0bc27b7f-->
3. Skaler kayıp $g(\mathbf{X}) = \sum_{j=1}^d X_j^2 = O(d)$ skor vektörünün $d$ koordinatının tamamını çarparak REINFORCE varyansını $O(d^2)$ (veya taban çizgisiyle $O(d)$) hızında büyütür; buna karşılık $k$. koordinatın yol boyunca türevi yalnızca $2X_k$ olup $d$ boyutundan bağımsız $O(1)$ varyansa sahiptir.

<!--en:f477f248-->
::: {.slide title="Özet: Beklenti Gradyanları Araç Kutusu"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:b61503d9-->
| Kural / tahmin edici | Matematiksel özdeşlik | Koşullar ve varyans davranışı |

<!--en:ed8ed366-->
| **İç bölgede yer değiştirme** | $\frac{d}{d\theta}\int f(x,\theta)\,dx = \int \frac{\partial f}{\partial \theta}(x,\theta)\,dx$ | Sabit sınırlar; sürekli $\partial_\theta f$ + integrallenebilir baskın sınır |

<!--en:03bb6f7f-->
| **Leibniz sınır kuralı** | $\frac{d}{d\theta}\int_{a(\theta)}^{b(\theta)} f\,dx = \int_a^b \partial_\theta f\,dx + f(b,\theta)b' - f(a,\theta)a'$ | İntegral sınırları / destek $\theta$ ile hareket ettiğinde zorunludur |

<!--en:165e5227-->
| **Log-integral-exp** | $\frac{d}{d\theta}\log\int e^{\theta x}p(x)\,dx = \mathbb{E}_{\tilde{p}_\theta}[X]$ ($\tilde{p}_\theta \propto e^{\theta x}p$) | $\nabla\operatorname{LSE}(\mathbf{z}) = \operatorname{softmax}(\mathbf{z})$ özdeşliğinin sürekli karşılığı |

<!--en:e8962950-->
| **Skor fonksiyonu (REINFORCE)** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}\bigl[(g(X)-b)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)\bigr]$ | Süreksiz $g$ ve kesikli $X$ için çalışır; varyans $\|g-b\|^2$ ile ölçeklenir |

<!--en:0fd2db34-->
| **En uygun taban çizgisi $b^\star$** | $b^\star = \mathbb{E}[g(X)s_\theta(X)^2] / \mathbb{E}[s_\theta(X)^2]$ | Sabit destekte $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ olduğundan yansızdır |

<!--en:763f7804-->
| **Yol boyunca / yeniden parametreli** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z}\sim q}\bigl[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))\bigr]$ | Düzgün $g$ ve sürekli $X = T_{\boldsymbol{\theta}}(\mathbf{z})$ ister; varyans $\|\nabla g\|^2$ ile ölçeklenir |
