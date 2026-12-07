<!--en:56381601-->
# Bileşik Dağılımlar ve Dönüşümler

<!--en:2474da82-->
:numref:`sec_mdl-random_variables` içinde yarıçapı $1$ olan bir hedef tahtasına atılan dartı tek bir sayıya indirgemiştik: yoğunluğu $2r$ olan merkeze uzaklığı $R$. Oysa bir dart gerçekte hem bir $X$ yatay koordinatı hem de bir $Y$ dikey koordinatı bulunan bir noktaya saplanır. Makine öğrenmesinde modellediğimiz büyüklüklerin çoğu bu şekilde gruplar halinde gelir. Bir görüntü değerleri birbirine bağlı binlerce pikselden oluşur ve her gözetimli öğrenme problemi bir girdiyi bir hedefle eşleştirir. Her değişkenin tek başına yoğunluğunu bilmek yeterli değildir; çünkü ayrı yoğunluklar değişkenlerin birlikte nasıl hareket ettiği hakkında hiçbir şey söylemez.

<!--en:15bbcff8-->
Bu bölümde bize iki soru yol gösterir. Birincisi, bir değişkenin diğeri hakkında bize ne söylediğidir. Dart tahtanın üst kısmına yakın bir yere, $Y=0.9$ yüksekliğine saplanırsa $X$ merkez çizgisinin $0.44$ komşuluğunda kalmak zorundadır; dolayısıyla $Y$ değerini gözlemlemek kesinlikle $X$ hakkında bir şey söyler. Yine de şaşırtıcı biçimde $Y$ ne olursa olsun $X$ için en iyi tekil tahminimizin hâlâ $0$ olduğunu ve iki koordinat arasındaki kovaryansın sıfır çıktığını göreceğiz. Bağımlılık, öngörülebilirlik ve korelasyon birbirinden farklı üç fikirdir ve bunları ayırt etmek için çiftin bileşik yoğunluğuna ihtiyacımız vardır. İkinci soru ise bir sinir ağı katmanı girdisi üzerine etki ettiğinde ya da bir örnekleyici tekdüze gürültüyü yeniden şekillendirdiğinde olduğu gibi rastgele bir değişkeni dönüştürdüğümüzde yoğunluğa ne olduğudur. Dartın uzaklığının tekdüze bir $U$ değişkeninden $R=\sqrt U$ olarak çekilebildiğini ve karekök almanın düz bir yoğunluğu $2r$ doğrusal yoğunluğuna dönüştürdüğünü daha önce görmüştük. Açıkça bir dönüşüm, yoğunluğun eksenini yeniden etiketlemekten çok daha fazlasını yapar.

<!--en:b591a8fe-->
Bu bölümdeki üç sonuç kitabın ilerleyen kısımlarında yükün büyük bölümünü taşıyacaktır: :eqref:`eq_mdl-tower` toplam varyans yasası, en iyi karesel hata tahmincisi olarak :eqref:`eq_mdl-best_predictor` koşullu ortalaması ve :eqref:`eq_mdl-cov_density` değişken değiştirme formülü. Kovaryans matrisi ve bir korelasyonun bir kosinüs olduğuna ilişkin geometrik saptama ilk okumada güvenle atlanabilir.

<!--en:e6724ecb-->
## Bileşik ve Koşullu Yoğunluklar

<!--en:a253ea56-->
Sürekli bir rastgele değişken çifti hakkında sormak isteyebileceğimiz her şey iki argümanlı tek bir fonksiyonla yakalanır. Bu fonksiyonu tanımlayalım ve ardından ondan üç temel büyüklüğü nasıl çıkaracağımızı görelim: bir koordinatın tek başına dağılımı, diğeri gözlendikten sonra bir koordinatın dağılımı ve bir regresyon modelinin tahmin ettiği büyüklük olan biri verildiğinde diğerinin ortalaması.

<!--en:1debf484-->
### Bileşik ve Marjinal Yoğunluklar

<!--en:fcbb61a4-->
Tek boyutlu bir yoğunluğun kısa aralıklar üzerinde birim uzunluk başına olasılığı ölçmesi gibi, iki boyutlu karşılığı da küçük kareler üzerinde birim alan başına olasılığı ölçer. Bir $(X,Y)$ çiftinin $p_{X,Y}$ *bileşik yoğunluğu*, $(x,y)$ noktasında kenarı $\epsilon$ olan küçük bir kareye düşme olasılığını kabaca karenin alanı çarpı yoğunluk olarak verir:

<!--en:cd5b1892-->
Tek boyutta olduğu gibi düzlemdeki bir $\mathcal D$ bölgesini bu tür karelerle döşemek, biçimsel tanım olarak aldığımız özelliğe götürür: $p_{X,Y}\ge0$ ve $P((X,Y)\in\mathcal{D})=\iint_{\mathcal{D}} p_{X,Y}(x,y)\,dx\,dy$ olup tüm düzlem üzerinde bileşik yoğunluğun altındaki toplam hacim $1$'e eşittir. $n$ değişken için aynı tanım $n$ boyutlu kutular ve $n$ katlı integrallerle geçerlidir.

<!--en:ef023486-->
Dartımız için birim diskin her bölgesi eşit olasılıklıdır ve tahtanın alanı $\pi$ değerindedir; dolayısıyla bileşik yoğunluk diskin içinde $p_{X,Y}(x,y)=1/\pi$ ve dışında $0$ olur. Bu yoğunluk disk üzerinde düz olsa bile $x$ cinsinden bir fonksiyon çarpı $y$ cinsinden bir fonksiyon olarak yazılamadığına dikkat edin: tahtanın dairesel kenarı iki koordinatı birbirine bağlar.

<!--en:00669453-->
Çoğu zaman bileşik bir yoğunluğu biliriz ama yalnızca tek bir koordinatın kendi başınaki dağılımıyla, yani *marjinal dağılımıyla* ilgileniriz. İnce bir $X\in[x,x+\epsilon]$ dikey şeridinin olasılığı yaklaşık $\epsilon\,p_X(x)$ kadardır. Bu şeridi $y$ boyunca küçük karelere dilimleyip olasılıklarını toplamak şunu verir:

<!--en:7811ed48-->
Bir $\epsilon$ çarpanını sadeleştirip geriye kalan toplamı $y$ üzerinden bir Riemann toplamı olarak tanıdığımızda şunu elde ederiz:

<!--en:07fa231a-->
Sözlü olarak $x$ noktasındaki marjinal yoğunluk, :numref:`fig_mdl-prob-marginal` içinde resmedildiği üzere $x$ konumundaki dikey şerit boyunca yukarı doğru integrallenmiş bileşik yoğunluktur: ihtiyaç duymadığımız değişkeni doğrudan *integralle aradan çıkarırız*. Dart için $x$ konumundaki dikey şerit tahtayı $-\sqrt{1-x^2}$ değerinden $\sqrt{1-x^2}$ değerine kadar keser ve şunu verir:

<!--en:04bde322-->
bu ifade bir yarım çember çizer. Hızlı bir kontrol olarak $\int_{-1}^1\sqrt{1-x^2}\,dx$ integrali yarım birim diskin alanı olan $\pi/2$ değerine eşittir; dolayısıyla $p_X$ integrali gerçekten $1$ eder. Bileşik yoğunluk düz olduğu halde marjinal yoğunluk eğridir: tahtanın ortasından geçen dikey bir şerit kenara yakın bir şeritten daha uzundur.

<!--en:73138f70-->
![Eşyükselti eğrileriyle gösterilen sürekli bir $p_{X,Y}(x,y)$ bileşik yoğunluğu ve $x$ noktasında vurgulanan bir dikey şerit. Bileşik yoğunluğu bu şerit boyunca tüm $y$ değerleri üzerinden entegre etmek, aşağıdaki $\mathit{x}$ ekseni boyunca çizilen $p_X(x)$ marjinal yoğunluğunun yüksekliğini verir. Şeridi $x$ boyunca taramak tüm marjinal yoğunluğu ortaya çıkarır.](../img/mdl-prob-marginal.svg)

<!--en:7a29a033-->
### Koşullu Yoğunluklar ve Bağımsızlık

<!--en:72fa3869-->
$Y=y$ olduğunu gözlemlediğimizde $X$ için yoğunluğumuz nasıl değişmelidir? Ayrık değişkenler için yanıt doğrudan $P(X=x\mid Y=y)=P(X=x,Y=y)/P(Y=y)$ biçimindedir. Ancak sürekli yoğunluklarda $P(Y=y)=0$ olduğundan bu formül sıfırı sıfıra böler. Çıkış yolu, en başta yoğunluğu tanımlayan limit argümanının aynısıdır: pozitif olasılığa sahip ince bir $Y\in[y,y+\epsilon]$ yatay şeridine koşullama yapar ve ardından şeridi daraltırız. Paya kare yaklaşıklamamızı, paydaya ise tek değişken kuralını uygulamak şunu verir:

<!--en:91106c9f-->
Şeridin içinde kısa bir $x$ aralığının olasılığı, uzunluğu olan $\epsilon$ çarpı $p_{X,Y}(x,y)/p_Y(y)$ oranıdır. Bu oran $Y=y$ verildiğinde $X$ değişkeninin birim uzunluk başına olasılığı olduğundan *koşullu yoğunluğu* şöyle tanımlarız:

<!--en:87c8fc54-->
$p_Y(y)>0$ koşulunu sağlayan her sabit $y$ için bu, $x$ cinsinden geçerli bir yoğunluktur: negatif değildir ve :eqref:`eq_mdl-marginal` marjinal kuralı uyarınca integrali $p_Y(y)/p_Y(y)=1$ değerine eşittir. Geometrik olarak bileşik yoğunluğu $Y=y$ yatay doğrusu boyunca keser ve bu kesiti birim alana yeniden ölçekleriz. Dart için $Y=y$ yatay doğrusu tahtayı $[-\sqrt{1-y^2},\sqrt{1-y^2}]$ kirişi üzerinde keser; dolayısıyla

<!--en:2d9b9396-->
$Y=y$ verildiğinde $X$ yatay konumu $y$ yüksekliğindeki kiriş boyunca tekdüzedir. $|y|$ büyüdükçe bu kiriş kısaldığı için $Y$ değerini gözlemlemek $X$ dağılımını değiştirir.

<!--en:edaa42ce-->
:eqref:`eq_mdl-cond_density` ifadesini yeniden düzenlemek $p_{X,Y}(x,y)=p_{X\mid Y}(x\mid y)\,p_Y(y)$ *zincir kuralını* verir. Bileşik yoğunluğu her iki yolla $p_{X\mid Y}\,p_Y=p_{Y\mid X}\,p_X$ biçiminde yazıp $p_{X\mid Y}$ için çözmek *yoğunluklar için Bayes kuralını* verir:

<!--en:123add04-->
Tıpkı :numref:`sec_prob` içinde Bayes teoreminin ayrık değişkenler için yaptığı gibi bu özdeşlik de $Y$ değişkeninin $X$ üzerinden nasıl üretildiğine dair bir modeli, $Y$ gözlendikten sonra $X$ üzerindeki bir dağılıma dönüştürür.

<!--en:ba1fbb35-->
$Y$ değerini gözlemlemenin $X$ hakkında bize yeni hiçbir şey söylemediği, yani $p_Y(y)>0$ olan her yerde $p_{X\mid Y}(x\mid y)=p_X(x)$ sağlandığı özel durumda iki değişkene *bağımsız* der ve bunu $X\perp Y$ biçiminde yazarız. Zincir kuralı gereği bağımsızlık, bileşik yoğunluğun $p_{X,Y}(x,y)=p_X(x)\,p_Y(y)$ biçiminde çarpanlarına ayrılmasına (olasılığı sıfır olan kümeler hariç) eşdeğerdir: bir yöne gitmek için $p_Y(y)$ ile çarpın, ters yöne gitmek için ona bölün.

<!--en:f9d096af-->
Sezgisel olarak bağımsızlık, her $y$ yüksekliğinde $X$ koşullu yoğunluğunun aynı konum ve aynı biçime sahip aynı $x$ fonksiyonu olması demektir. $[0,1]^2$ birim karesi üzerindeki $p_{X,Y}(x,y)=4xy$ bileşik yoğunluğunu ele alalım. Marjinali $p_Y(y)=\int_0^1 4xy\,dx=2y$ olup $y$ ne olursa olsun $p_{X\mid Y}(x\mid y)=4xy/(2y)=2x$ verir; dolayısıyla $X\perp Y$ sağlanır. Dart ise bunun tam tersi durumdur: koşullu yoğunluğu her $y$ değerinde tekdüzedir ama uzunluğu $y$ değerine bağlı bir kiriş üzerinde yaşar.

<!--en:7ed1524b-->
:numref:`fig_mdl-prob-conditional-slice` içinde gösterildiği üzere aynı biçime sahip olmak bağımsızlık için yeterli değildir. Korelasyonlu bir çiftte üç farklı yükseklikteki koşullu yoğunluklar aynı biçimi paylaşır ama merkezleri kaymıştır; dolayısıyla çift bağımlıdır ve her üç kesit yalnızca bileşik yoğunluk çarpanlarına ayrıldığında üst üste çakışır.

<!--en:58117802-->
![Kesit alma olarak koşullama. Sol: $y_0=-1,0,1$ değerlerinde üç yatay kesite sahip bir bileşik yoğunluk. Sağ: birim alana yeniden normalleştirilen her kesit $p(x\mid y_0)$ koşullu yoğunluğudur. Üst: korelasyonlu bir çift; üç koşullu yoğunluk aynı biçime sahiptir ama merkezleri kaymıştır, dolayısıyla koşullu yoğunluk $y_0$ değerine bağlıdır ve çift bağımlıdır. Alt: bileşik yoğunluğu çarpanlarına ayrılan bir çift; üç koşullu yoğunluk üst üste çakışır ve bu bağımsızlıktır.](../img/mdl-prob-conditional-slice.svg)

<!--en:3f2fe5b1-->
Bağımsızlık ayrıca bir toplamın yoğunluğu için de temiz bir formül verir. $X\perp Y$ olduğunda $(X,X+Y)$ çifti $(x,s)$ noktasında $p_X(x)\,p_Y(s-x)$ bileşik yoğunluğuna sahiptir ve :eqref:`eq_mdl-marginal` aracılığıyla $x$ üzerinden integral almak geriye $p_{X+Y}(s)=\int p_X(x)\,p_Y(s-x)\,dx$ *evrişimini* bırakır.

<!--en:10cd18d3-->
### Koşullu Beklenti

<!--en:582e3abf-->
Bir regresyon modeli bir girdiden bir hedefi tahmin eder. Bir önceki alt bölümle tutarlı kalmak adına $X$ değişkenini hedef ve $Y$ değişkenini gözlenen girdi olarak tutuyoruz (ana metin bu çifti ters sırayla yazar). Karesel kayıpla eğitim, $\mathbb{E}[(X-h(Y))^2]$ beklentisini mümkün olduğunca küçük kılan bir $h$ fonksiyonu arar. Hangi fonksiyon en iyisidir? İnce herhangi bir $Y\approx y$ şeridinin içinde model, olası hedeflerin tüm yayılımı için tek bir sayı tahmin etmek zorundadır. Herhangi bir $X$ rastgele değişkenine ortalama karesel uzaklık bakımından en yakın $c$ sabiti kendi $\mu_X$ ortalamasıdır; çünkü kareyi $\mu_X$ etrafında açmak $\mathbb{E}[(X-c)^2]=\textrm{Var}(X)+(\mu_X-c)^2$ verir. Bu da her şeridin içinde $X$ ortalamasını tahmin etmeyi akla getirir. Buna uygun olarak $Y=y$ verildiğinde $X$ değişkeninin *koşullu beklentisi*, koşullu yoğunluğun ortalamasıdır:

<!--en:5a4ecc3d-->
Bu büyüklük doğrudan $Y=y$ olan tüm sonuçlar arasında $X$ ortalamasıdır. $y$ değiştikçe $\mathbb{E}[X\mid Y{=}y]$ bir $y$ fonksiyonu çizer; $Y$ rastgele değişkeninde değerlendirildiğinde ise yalnızca $Y$ değişkenine bağlı bir $\mathbb{E}[X\mid Y]$ rastgele değişkenine dönüşür. Aynı şerit ortalaması herhangi bir $g$ fonksiyonu için $\mathbb{E}[g(X,Y)\mid Y{=}y]=\int g(x,y)\,p_{X\mid Y}(x\mid y)\,dx$ değerini tanımlar. Bir $h(Y)$ çarpanı her şeridin içinde sabit olduğundan koşullu beklentinin dışına doğrudan çıkar:

<!--en:2859c454-->
Benzer biçimde bir şeridin içindeki $X$ yayılımı, :numref:`sec_mdl-random_variables` içindeki hesaplamalı varyans özdeşliğinin her şerit içinde uygulanmasından ibaret olan $\textrm{Var}(X\mid Y)=\mathbb{E}[X^2\mid Y]-(\mathbb{E}[X\mid Y])^2$ *koşullu varyansıdır*.

<!--en:f7bad574-->
Sezgisel olarak şerit ortalamalarının ortalamasını almak genel ortalamayı geri vermeli, genel varyans ise şerit içi yayılım artı şeritler arası yayılım olarak ikiye ayrılmalıdır. Her iki ifade de geçerlidir ve özellikle ikincisi son derece kullanışlı çıkar.

<!--en:9035992c-->
**Önerme (toplam beklenti ve toplam varyans yasaları).** *$X,Y$ bileşik yoğunluğa ve $X$ sonlu varyansa sahip olsun (ayrık çiftler için integrallerin yerini toplamlar aldığında aynı özdeşlikler geçerlidir). O halde*

<!--en:5037c2b1-->
**İspat.** *Kule özelliği* olarak bilinen ilk özdeşlik için içteki beklentiyi açıkça yazın ve şeritleri yeniden bileşik yoğunlukta birleştirmek üzere $p_{X\mid Y}(x\mid y)\,p_Y(y)=p_{X,Y}(x,y)$ zincir kuralını uygulayın:

<!--en:957b0169-->
Koşullu yoğunluğun tanımsız olduğu $p_Y(y)=0$ değerli $y$ noktaları, $Y$ oraya sıfır olasılıkla düştüğü için her iki tarafa da katkı yapmaz. $x$ yerine $g(x,y)$ konularak yapılan aynı hesap $\mathbb{E}\bigl[\mathbb{E}[g(X,Y)\mid Y]\bigr]=\mathbb{E}[g(X,Y)]$ verir. İkinci özdeşlik için sağdaki her iki terimi açın. Kule özelliğini $X^2$ değişkenine uygulamak şunu verir:

<!--en:a167c9e7-->
Kule özelliği gereği ortalaması $\mathbb{E}[X]$ olan $\mathbb{E}[X\mid Y]$ rastgele değişkenine $\textrm{Var}(Z)=\mathbb{E}[Z^2]-(\mathbb{E}[Z])^2$ bağıntısını (:numref:`sec_mdl-random_variables`) uygulamak şunu verir:

<!--en:486712b7-->
İki satırı topladığımızda ortadaki $\mathbb{E}[(\mathbb{E}[X\mid Y])^2]$ terimi sadeleşir ve geriye $\mathbb{E}[X^2]-\mathbb{E}[X]^2=\textrm{Var}(X)$ kalır. $\blacksquare$

<!--en:8c199b27-->
İkinci özdeşlik, sağ tarafındaki E, V, V, E harf dizilişinden ötürü sıklıkla *Eve yasası* olarak adlandırılır. $X$ değişkeninin toplam varyansını iki parçaya ayırır: $Y$ bilgisinin hiçbir zaman ortadan kaldıramayacağı her şerit içindeki ortalama varyans ve şerit ortalamalarının kendi varyansı, yani $Y$ değişkeninin açıkladığı kısım. İstatistikçiler verideki değişimi gruplara atfetmek için bu ayrışımı varyans analizi adıyla kullanır. Şimdi göstereceğimiz üzere aynı ayrışım regresyon sorumuzu da çözüme kavuşturur.

<!--en:1ef63c3b-->
**Önerme (koşullu ortalama en iyi karesel hata tahmincisidir).** *$X$ sonlu varyansa sahip olsun ve $h$, $\mathbb{E}[h(Y)^2]<\infty$ koşulunu sağlayan herhangi bir fonksiyon olsun. O halde*

<!--en:5a6743c0-->
**İspat.** $m(Y)=\mathbb{E}[X\mid Y]$ yazın ve tahmin hatasını $X-h(Y)=(X-m(Y))+(m(Y)-h(Y))$ biçiminde iki parçaya ayırın. Karesini almak iki karesel terim ve bir çapraz terim üretir; yalnızca çapraz terim özen gerektirir. İlk karenin beklentisi kule özelliği gereği $\mathbb{E}[\textrm{Var}(X\mid Y)]$ değeridir. $2(X-m(Y))(m(Y)-h(Y))$ çapraz teriminin koşullu ortalaması ise sıfırdır: $m(Y)-h(Y)$ çarpanı yalnızca $Y$ değişkenine bağlı olduğundan şerit ortalamasının dışına çıkar ve geriye $\mathbb{E}[X-m(Y)\mid Y]=m(Y)-m(Y)=0$ bırakır. Kule özelliği uyarınca genel ortalaması da sıfırdır. $\blacksquare$

<!--en:90709fae-->
Sağdaki iki terime bakın. Birincisi $h$ fonksiyonuna hiç bağlı değilken ikincisi negatif değildir ve $h(Y)=\mathbb{E}[X\mid Y]$ seçildiğinde sıfırlanır. Dolayısıyla koşullu ortalama karesel hata altında en uygun tahmincidir ve hiçbir tahminci ortalama şerit içi varyanstan daha düşük bir beklenen karesel hataya ulaşamaz. Bu nedenle karesel kayıpla eğitilen bir ağ $\mathbb{E}[\textrm{target}\mid\textrm{input}]$ değerini tahmin eder; :numref:`sec_linear_regression` da kendi modelini tam olarak bu biçimde yorumlar (orada $\mathbb{E}[y\mid\mathbf x]$ olarak yazılır).

<!--en:07ca21b7-->
İki örnek bu ayrışımı somutlaştırır. İlk olarak darta dönün ve $Y$ üzerinden $X$ tahmini yapmayı deneyin. $Y=y$ verildiğinde $X$ yatay koordinatı $0$ etrafında simetrik bir kiriş üzerinde tekdüzedir; dolayısıyla $\mathbb{E}[X\mid Y=y]=0$ olur. Yarı genişliği $w$ olan bir aralık üzerindeki tekdüze bir değişkenin varyansı $w^2/3$ olduğundan $\textrm{Var}(X\mid Y=y)=(1-y^2)/3$ bulunur. Simetri gereği $\mathbb{E}[X^2]=\mathbb{E}[Y^2]=\tfrac12\mathbb{E}[R^2]=\tfrac14$ olduğundan Eve yasası şunu verir:

<!--en:13234ce1-->
Varyansın tamamı açıklanamayan terimde kalır. $Y$ değerini bilmek merkezini hiç kaydırmadan $X$ aralığını daraltır; bu yüzden $X$ ve $Y$ bağımlı olduğu halde $Y$ üzerinden $X$ için en iyi karesel hata tahmincisi sabit $0$ değeridir.

<!--en:0dc9e2c4-->
İkinci bir örnek olarak $0.2$ olasılıkla $1$ ve $0.8$ olasılıkla $0$ değerini alan ikili bir $Z$ etiketi çekin. $Z=1$ verildiğinde $X$ değişkenini ortalaması $3$ ve varyansı $1$ olan $\mathcal N(3,1)$ normal dağılımından, $Z=0$ verildiğinde ise $X$ değişkenini $\mathcal N(-1,1)$ dağılımından çekin. Bu karışım :numref:`fig_mdl-prob-pdf-area` içindeki iki tümsekli yoğunluğu üretir. Genel ortalaması $0.2\cdot3+0.8\cdot(-1)=-0.2$ olur. Her bileşenin içinde varyans $1$ olduğundan $\mathbb{E}[\textrm{Var}(X\mid Z)]=1$ bulunur. Bileşenler arasında $\mathbb{E}[X\mid
Z]$ değişkeni $3$ ve $-1$ değerlerini alır ve bunun varyansı $0.2\cdot0.8\cdot(3-(-1))^2=2.56$ eder. Böylece toplam varyans $3.56$ olur ve $Z$ etiketi bunun $2.56/3.56=72\%$ kadarını açıklar. Bir milyon çekilişlik bir örneklemde ampirik bileşen içi ve bileşenler arası terimler $1$ ve $2.56$ yakınında yer alacaktır. Kodu çalıştırmadan önce kendinize sorun: toplamları örneklem varyansıyla yalnızca kabaca mı yoksa tam olarak mı eşleşir?

<!--en:a52a0cbd-->
Tam olarak eşleşir. Her parça üçüncü ondalık basamaktaki örnekleme gürültüsüyle birlikte kendi kuramsal değerinin ($1$ ve $2.56$) yakınına düşer; ancak toplamları her çalıştırmada yazdırılan son basamaktaki yuvarlama payına kadar örneklem varyansına tam eşittir. Eve yasası, olasılık ve koşullu varyans rollerini ampirik grup oranları ile grup varyanslarının üstlendiği örneklemin kendisi için de tam bir özdeşliktir.

<!--en:ff696632-->
## Kovaryans ve Korelasyon

<!--en:2a06d896-->
Koşullu ortalama, $X$ ortalamasının $Y$ ile nasıl hareket ettiğini betimler; bu da onu başlı başına bir fonksiyon yapar. Çoğu zaman tek bir özet sayıyı tercih ederiz: $X$ ve $Y$ birlikte mi büyük olma eğilimindedir, yoksa biri büyükken diğeri küçük mü olma eğilimindedir? Kovaryans işte bu sayıdır. Bu bölümün geri kalanının çözdüğü veya açığa çıkardığı iki kısıtı vardır: her iki değişkenin birimlerini taşır (korelasyon bunu ortadan kaldırır) ve yalnızca doğrusal eğilimleri yakalar (hiçbir yeniden ölçekleme bunu düzeltemez).

<!--en:a98ec867-->
### Kovaryans

<!--en:726f2b3e-->
:numref:`sec_prob` *kovaryansı*, iki değişkenin ortalamalarından sapmalarının çarpımının beklentisi olarak tanımlamıştı. $p_{ij}$ olasılığıyla $(x_i,y_j)$ değerlerini alan ayrık $X,Y$ için kovaryans şöyledir:

<!--en:84c48a11-->
burada ikinci form, tıpkı varyansın hesaplamalı formunda olduğu gibi çarpımı açarak elde edilir. Özel olarak $\textrm{Cov}(X,X)=\textrm{Var}(X)$ sağlanır. Bu bölüm boyunca her iki varyansın da sonlu olduğunu varsayıyoruz; $|xy|\le(x^2+y^2)/2$ olduğundan $XY$ beklentisinin varlığı böylece güvence altına alınır.

<!--en:7c52a5eb-->
Somut bir örnek olarak bileşik olasılıkları aşağıda verilen $X\in\{1,3\}$ ve $Y\in\{-1,3\}$ değişkenlerini ele alalım:

<!--en:2b28a8d8-->
burada $\theta\in[0,1]$ bir parametredir. Buna *dört hücreli örnek* diyeceğiz. Her değişken iki değerini $\tfrac12$ olasılıkla alır; dolayısıyla $\mu_X=2$ ve $\mu_Y=1$ olur. Çarpımın beklentisi şöyledir:

<!--en:bc3285a4-->
buradan $\textrm{Cov}(X,Y)=4\theta-2$ bulunur: $\theta=1$ noktasında $+2$, $\theta=0$ noktasında $-2$ ve $\theta=\tfrac12$ noktasında $0$ değerini alır.

<!--en:eb468ba1-->
Bileşik yoğunluğa sahip sürekli değişkenler için toplam iki katlı bir integrale dönüşür:

<!--en:2c8bb2ea-->
ve sapmaların çarpımının bileşik yoğunluk üzerinden ortalamasını alır. Dartımız için her iki koordinatın ortalaması $0$ olup $\textrm{Cov}(X,Y)=\mathbb{E}[XY]=\frac1\pi\iint_{\textrm{disk}}xy\,dx\,dy=0$ çıkar; çünkü disk simetrikken integrand $x$ cinsinden tek fonksiyondur. Oysa kısalan kirişlerin gösterdiği üzere $X$ ve $Y$ bağımlıdır. Kovaryans yalnızca doğrusal bir eğilim arar ve dartın dairesel bağımlılığında böyle bir eğilim yoktur; dolayısıyla sıfır kovaryans bağımsızlık gerektirmez (:numref:`sec_prob` ayrık bir örnek olarak $Y=X^2$ durumunu verir). :numref:`fig_mdl-prob-dart-three-questions` disk üzerinde her iki gerçeği de gösterir.

<!--en:28d5f140-->
![Dartın koordinatları birbirine bağımlıdır ama ortalamada öngörülemez ve ilişkisizdir. (a) $Y=0.9$ yüksekliğindeki kiriş $X$ değişkenini $|X|\le0.44$ aralığına hapsederken ortaya yakın bir kiriş çok daha uzundur; dolayısıyla $X$, $Y$ değişkenine bağımlıdır. Her kiriş $x=0$ üzerinde merkezlenir (yeşil noktalar), bu nedenle $\mathbb{E}[X\mid Y]=0$ olur. (b) $xy$ çarpımı eşit alanlı dört bölgeden ikisinde pozitif, diğer ikisinde negatif olduğundan $\mathrm{Cov}(X,Y)=0$ çıkar.](../img/mdl-prob-dart-three-questions.svg)

<!--en:e772bdfc-->
Kovaryans aynı zamanda her iki değişkenin birimlerini taşır. :numref:`fig_mdl-prob-covariance` içinde alt satır üst satırla bire bir aynı çekilişleri çizer, ancak $Y$ dolar yerine sent cinsinden ifade edilmiştir. Nokta bulutlarının hiçbiri biçim değiştirmediği halde her örneklem kovaryansı $100$ katına sıçrar. Birimler olmadan kovaryansın yalnızca işareti anlamlıdır; aşağıdaki korelasyon katsayısı birimleri tamamen ortadan kaldırır.

<!--en:816b821d-->
![Üst satır: $Y$ dolar cinsinden olmak üzere kovaryansı soldan sağa negatif, sıfır ve pozitif olacak biçimde ayarlanmış $(X,Y)$ çiftlerinin saçılım bulutları; negatif kovaryans bulutu sağ aşağı eğer, sıfır kovaryans yuvarlak bırakır, pozitif kovaryans sağ yukarı eğer. Alt satır: $Y$ sent cinsinden yeniden ifade edildiğinde bire bir aynı çekilişler. Her panelin üst köşesindeki $\rho$ korelasyonu değişmezken her örneklem kovaryansı $100$ ile çarpılır: kovaryansın büyüklüğü birim taşır, yalnızca işareti ölçekten bağımsızdır.](../img/mdl-prob-covariance.svg)

<!--en:750af7e0-->
Kovaryans her argümanında doğrusaldır. Bir sabit eklemek hem değişkeni hem de ortalamasını aynı miktarda kaydırdığından ötelemeler sapmalardan düşer, çarpımsal katsayılar ise doğrudan dışarı çıkar: $\textrm{Cov}(cX+d,Y)=c\,\textrm{Cov}(X,Y)$. Benzer biçimde bir toplamın sapması sapmaların toplamı olduğundan beklentinin doğrusallığı gereği $\textrm{Cov}(X+Z,Y)=\textrm{Cov}(X,Y)+\textrm{Cov}(Z,Y)$ sağlanır ve aynı kurallar ikinci argümanda da geçerlidir. Üstelik bağımsız değişkenlerin kovaryansı her zaman sıfırdır: bileşik yoğunluk çarpanlarına ayrıldığında $\mathbb{E}[XY]$ için iki katlı integral $\mathbb{E}[X]\,\mathbb{E}[Y]$ çarpımına ayrılır.

<!--en:313a8bc3-->
Kovaryans ayrıca bir toplamın varyansı kuralını da tamamlar. $\tilde X=X-\mu_X$ ve $\tilde Y=Y-\mu_Y$ yazalım. Doğrusallık gereği $X+Y$ toplamının ortalaması $\mu_X+\mu_Y$, dolayısıyla sapması $\tilde X+\tilde Y$ olur. $\mathbb{E}[(\tilde X+\tilde Y)^2]=\mathbb{E}[\tilde X^2]+2\,\mathbb{E}[\tilde X\tilde Y]+\mathbb{E}[\tilde Y^2]$ ifadesini açmak şunu verir:

<!--en:e96298d3-->
$X$ ve $Y$ bağımsız olduğunda kovaryans sıfırlanır ve varyanslar doğrudan toplanır.

<!--en:b629c7a5-->
Bu kuralın en önemli sonucu çok sayıda çekilişin ortalamasını aldığımızda ortaya çıkar. $n$ sapmanın toplamının karesini aynı biçimde açmak $\textrm{Var}(\sum_i X_i)=\sum_i\sum_j\textrm{Cov}(X_i,X_j)$ verir. $X_1,\ldots,X_n$ değişkenlerinin ortak $\sigma^2$ varyansıyla bağımsız olduğunu varsayalım. Her çapraz terim sıfırlanır; dolayısıyla toplamın varyansı $n\sigma^2$ olur ve $c=1/n$ ile ölçeklemek bu varyansı $n^2$ değerine böler. Böylece $\bar X_n=\frac1n\sum_{i=1}^n X_i$ ortalamasının varyansı şöyledir:

<!--en:863fd8b9-->
Bağımsız $n$ çekilişin ortalamasını almak varyansı $n$ sayısına, standart sapmayı ise $\sqrt n$ değerine böler: tipik hatayı yarıya indirmek için dört kat fazla çekilişe ihtiyaç duyarsınız. Bu $\sigma/\sqrt n$ ölçeklemesi, benzetimli örneklerin ortalamasının bir beklentinin yerini tuttuğu her *Monte Carlo* tahmininin temelini oluşturur (:numref:`subsec_mdl-monte-carlo`). Dartımız için bağımsız $n$ atışın ortalama uzaklığının varyansı $1/(18n)$ olduğundan standart sapmasını $0.01$ düzeyine indirmek için $556$ dart yeterlidir. $\sigma/\sqrt n$ hızının sonlu bir varyans gerektirdiğine dikkat edin. $\bar X_n$ değerinin ortalamaya yakınsadığını söyleyen *büyük sayılar yasasının* kendisi ise yalnızca sonlu bir ortalama gerektirir (:numref:`sec_mdl-statistics`). Cauchy dağılımında bunların ikisi de yoktur ve $n$ ne kadar büyürse büyüsün çekilişlerinin ortalaması hiçbir zaman durulmaz.

<!--en:41986c8e-->
### Korelasyon

<!--en:e20db842-->
Dört hücreli örneğimizdeki $4\theta-2$ kovaryansının büyük sayılıp sayılmayacağı $X$ ve $Y$ değişkenlerinin birimlerine bağlıdır. Birimleri soyup atmak için bire bir aynı birimleri taşıyan iki standart sapmaya böleriz. *Korelasyon katsayısı* şöyledir:

<!--en:ede3a592-->
:numref:`sec_prob`, $\rho$ değerinin her zaman $-1$ ile $1$ arasında yer aldığını belirtmişti. Bu sınırı kanıtlayalım ve eşitliğin tam olarak ne zaman sağlandığını görelim.

<!--en:f64523fb-->
**Önerme (korelasyon sınırı).** *Sonlu ve sıfırdan farklı varyanslara sahip herhangi bir $X,Y$ çifti için $-1\le\rho(X,Y)\le 1$ olur. Eşitlik ancak ve ancak $c\ne0$ ve $d$ sabitleri için bir olasılıkla $Y=cX+d$ olduğunda sağlanır; $c>0$ iken $\rho=1$ ve $c<0$ iken $\rho=-1$ olur.*

<!--en:a6e1aa68-->
**İspat.** Varyans hiçbir zaman negatif olmadığından her gerçel $t$ için $\textrm{Var}(tX+Y)\ge 0$ sağlanır. Toplamın varyansı kuralını ve afin ölçekleme kuralını uygulamak bunu $t$ cinsinden ikinci dereceden bir ifadeye dönüştürür:

<!--en:b48674cd-->
Başkatsayısı pozitif olan ve hiçbir zaman sıfırın altına düşmeyen ikinci dereceden bir fonksiyonun en fazla bir gerçel kökü olabilir; dolayısıyla diskriminantı pozitif olmamalıdır:

<!--en:537f55d7-->
Her iki tarafı $\sigma_X^2\sigma_Y^2$ çarpımına bölmek $\rho^2\le 1$ verir. $\rho^2=1$ ise diskriminant sıfırlanır ve ikinci dereceden ifadenin $\textrm{Var}(t^\star X+Y)=0$ sağlayan bir $t^\star$ çift katlı kökü vardır. Varyansı sıfır olan bir rastgele değişken bir olasılıkla sabittir; dolayısıyla bir olasılıkla $Y=-t^\star X+d$ olur ve $\textrm{Var}(Y)>0$ olduğundan $t^\star\ne0$ bulunur. Tersine $c\ne0$ ile $Y=cX+d$ ise $\textrm{Cov}(X,Y)=c\,\textrm{Var}(X)$ ve $\sigma_Y=|c|\sigma_X$ olduğundan $\rho=c/|c|=\pm1$ elde edilir. $\blacksquare$

<!--en:527cc035-->
Korelasyon, doğrunun eğiminin işaretiyle birlikte $X$ ve $Y$ değişkenlerinin bir doğruya ne kadar sıkı sarıldığını ölçer ancak eğimin büyüklüğünü görmezden gelir: $Y=0.5X$ ve $Y=2X$ doğrularının ikisi de $\rho=1$ değerine sahiptir. Dört hücreli örnekte $\sigma_X=1$ ve $\sigma_Y=2$ olduğundan $\rho=(4\theta-2)/2=2\theta-1$ bulunur ve $\theta$, $0$'dan $1$'e giderken $-1$ ile $1$ aralığını tarar. :numref:`fig_mdl-prob-correlation`, $\rho$ ölçütünün iki kör noktasını vurgular: aynı korelasyona ama farklı eğimlere sahip iki nokta bulutu ve bir parabol üzerinde yatan sıfır korelasyonlu bir bulut.

<!--en:e110444f-->
![Korelasyon doğrusal bir ilişkinin eğimini değil, sıkılığını ve işaretini ölçer: (a) ve (b) panelleri $0.5$ ve $2$ eğimlerinde aynı $\rho\approx0.9$ değerine sahiptir. Doğrusal olmayan bir ilişkiyi de kaçırır: (c) panelinde $Y$, $X$ değişkeninin bir fonksiyonudur ama $\rho\approx0$ çıkar.](../img/mdl-prob-correlation.svg)

<!--en:0a865223-->
Yukarıdaki ispatın $|\mathbf u^\top\mathbf v|\le\|\mathbf u\|\,\|\mathbf v\|$ Cauchy–Schwarz eşitsizliğinin klasik ispatı olduğuna dikkat edin; bu bir rastlantı değildir: korelasyon tam anlamıyla bir kosinüstür. Sonlu varyanslı ve sıfır ortalamalı rastgele değişkenler uzayında beklenen çarpım bir iç çarpım gibi davranır (bir olasılıkla uyuşan iki değişkeni özdeş sayarak). Merkezlenmiş $\tilde X$ ve $\tilde Y$ değişkenleri için bu iç çarpım $\langle \tilde X,\tilde Y\rangle=\mathbb{E}[\tilde X\tilde Y]=\textrm{Cov}(X,Y)$, doğurduğu uzunluk $\|\tilde X\|=\sqrt{\mathbb{E}[\tilde X^2]}=\sigma_X$ standart sapması ve korelasyon da $\langle \tilde X,\tilde Y\rangle/(\|\tilde X\|\,\|\tilde Y\|)$ kosinüsüdür. Geometrik olarak ilişkisiz değişkenler birbirine diktir ve $\rho=\pm1$ bunların paralel olduğu anlamına gelir.

<!--en:886db974-->
### Kovaryans Matrisi

<!--en:b0501049-->
Aynı anda $n$ değişkeni izlediğimizde her çift için bir kovaryans vardır ve bunları düzenlemenin doğal yolu bir matristir. Ortalaması $\boldsymbol\mu$ olan bir $\mathbf X=(X_1,\ldots,X_n)^\top$ rastgele vektörü için *kovaryans matrisi*, sapmanın kendisiyle dış çarpımının beklentisidir:

<!--en:36a0bb8b-->
Köşegeni tekil varyansları tutarken köşegen dışı elemanları ikili kovaryansları tutar. $\textrm{Cov}(X_i,X_j)=\textrm{Cov}(X_j,X_i)$ olduğundan matris simetriktir. Aynı zamanda pozitif yarı tanımlıdır: sabit herhangi bir $\mathbf a$ vektörü için $\mathbf a^\top\mathbf X=\sum_i a_iX_i$ skaler izdüşümünün sapması $\mathbf a^\top(\mathbf X-\boldsymbol\mu)$ olduğundan,

<!--en:3eb12e1b-->
Sözlü olarak $\mathbf a^\top\boldsymbol\Sigma\,\mathbf a$ karesel formu doğrudan $\mathbf a$ doğrultusuna izdüşürülen verinin varyansıdır ve bir varyans hiçbir zaman negatif olamaz. Dart için $\boldsymbol\Sigma=\operatorname{diag}(\tfrac14,\tfrac14)$ olur: koordinatları ilişkisizdir ve eşit yayılıma sahiptir. Kitabın ilerleyen bölümlerinde $\boldsymbol\Sigma$ özvektörleri temel bileşen analizinin doğrultuları (:numref:`sec_mdl-svd-low-rank`) ve çok değişkenli Gauss dağılımının eliptik eşyükselti eğrilerinin eksenleri (:numref:`sec_mdl-distributions`) olarak karşımıza çıkar.

<!--en:e6e593f6-->
## Rastgele Değişkenlerin Dönüşümleri

<!--en:9f747979-->
Makine öğrenmesi rastgele değişkenleri sürekli dönüştürür: bir aktivasyon fonksiyonu ön-aktivasyon üzerine etki eder, bir örnekleyici tekdüze gürültüyü yeniden şekillendirir ve bir normalleştirici akış basit bir Gauss dağılımını karmaşık bir veri dağılımına büker. Eğer $X$'in bilinen bir yoğunluğu varsa ve $Y=g(X)$ tanımlarsak, $Y$'nin yoğunluğu nedir?

<!--en:f2fd984e-->
### Tek Boyutlu Kural

<!--en:70961cd6-->
Aklınıza gelebilecek ilk tahmin olan $p_Y(y)=p_X(g^{-1}(y))$ yanlıştır ve dart örneğimiz bunun nedenini zaten gösterir. Dartın merkeze uzaklığı, $[0,1]$ üzerinde tekdüze dağılan $U$ ile $R=\sqrt U$ olarak üretilebilir; ancak bu gönderim $U$'nun düz yoğunluğunu $2r$ eğimli yoğunluğuna dönüştürür. Bunun nedeni, dönüşüm altında yoğunluk yüksekliğinin değil olasılık kütlesinin korunmasıdır. $x$ etrafında $\Delta x$ genişliğindeki dar bir aralık yaklaşık $p_X(x)\,\Delta x$ olasılık taşır ve $g$ bu aralığı $y=g(x)$ etrafında yaklaşık $\Delta y=|g'(x)|\,\Delta x$ genişliğinde, aynı olasılığı taşıması gereken bir aralığa gönderir:

<!--en:2737084e-->
$g$'nin sayı doğrusunu gerdiği her yerde aynı olasılık daha geniş bir aralığa yayılır; dolayısıyla yoğunluk $|g'(x)|$ gerilme çarpanı kadar incelmelidir. $g$'nin sayı doğrusunu sıkıştırdığı yerlerde ise yoğunluk yükselmelidir. :numref:`fig_mdl-prob-change-of-variables` bu eşit alanlı iki şeridi $Y=e^X$ için gösterir.

<!--en:179dff8f-->
![Değişken değiştirme. $p_X$ altındaki $\Delta x$ genişlikli bir aralık (alt panel), $g$ dönüşümüyle $p_Y$ altında $\Delta y=g'(x)\,\Delta x$ genişlikli bir aralığa (sol panel) eşlenir. İki taralı alan aynı olasılığı temsil eder; bu yüzden $g$'nin germe yaptığı yerde ($\Delta y>\Delta x$), $p_Y$ yoğunluğu $|g'(x)|$ çarpanı kadar daha düşük olmalıdır. Burada $X\sim\mathcal N(0,1)$ ve $Y=e^X$ alınmıştır.](../img/mdl-prob-change-of-variables.svg)

<!--en:08601335-->
**Önerme (tek boyutta değişken değiştirme).** *$X$, $P(X\in I)=1$ koşulunu sağlayan açık bir $I$ aralığında sürekli bir $p_X$ yoğunluğuna sahip olsun ve $g:I\to\mathbb{R}$, $I$ üzerinde $g'\ne0$ olacak biçimde sürekli türevlenebilir olsun; böylece $g$ kesin monoton ve bire birdir. Bu durumda $Y=g(X)$ rastgele değişkeni,*

<!--en:c5c32fc8-->
*yoğunluğuna $g(I)$ aralığı üzerinde sahiptir; bu aralığın dışında yoğunluk $0$ olur.*

<!--en:bdb7ea7b-->
**İspat.** Önce $g$'nin artan olduğunu varsayalım. Bu durumda $g(X)\le y$ eşitsizliği tam olarak $X\le g^{-1}(y)$ olduğunda sağlanır; dolayısıyla birikimli dağılım fonksiyonları $y\in g(I)$ için $F_Y(y)=F_X(g^{-1}(y))$ bağıntısını sağlar. Zincir kuralı ve $F_X' = p_X$ (:numref:`sec_mdl-random_variables`) kullanılarak türev alındığında $p_Y(y)=p_X(g^{-1}(y))\,\frac{dg^{-1}}{dy}(y)$ elde edilir. Bunun yerine $g$ azalan ise, $g(X)\le y$ koşulu $X\ge g^{-1}(y)$ olduğunda sağlanır ve $F_Y(y)=1-F_X(g^{-1}(y))$ olur. Türev alındığında ortaya çıkan eksi işareti, $dg^{-1}/dy$ türevinin negatif işaretini götürür; mutlak değer almak her iki durumu tek seferde kapsar. Her iki durumda da $F_Y$, tüm olasılığı taşıyan $g(I)$ üzerinde sürekli türevlenebilirdir; dolayısıyla kalkülüsün temel teoremi uyarınca türevi $Y$'nin bir yoğunluğudur. $\blacksquare$

<!--en:93dc33ff-->
Sözlü olarak ifade edersek, $y$ noktasındaki yeni yoğunluk, eski yoğunluğun $y$'ye gönderilen noktadaki değerinin ters dönüşümün yerel sıkıştırma çarpanıyla çarpımına eşittir. $x=g^{-1}(y)$ noktasında $dg^{-1}/dy=1/g'(x)$ olduğundan, bu çarpan gerilme argümanından elde ettiğimiz $1/|g'(x)|$ çarpanının bire bir aynısıdır.

<!--en:8eecd991-->
Ters dönüşüm örneklemesi bir değişken değiştirmedir ve bu kural dartın uzaklık yoğunluğunu doğrudan örnekleyicisinden geri kazanır. $I=(0,1)$ üzerinde tekdüze $X=U$ ve $g(u)=\sqrt u$ alalım; bu durumda $g^{-1}(r)=r^2$ ve $|dg^{-1}/dr|=2r$ olur. :eqref:`eq_mdl-cov_density_1d` ile verilen bağıntı, dartın uzaklık yoğunluğu olan $p_R(r)=1\cdot 2r$ sonucunu verir.

<!--en:0c493b73-->
$g$ bire bir olmadığında, birden fazla girdi noktası aynı $y$ çıktısına gönderilebilir ve bu noktaların olasılık katkıları doğrudan toplanır:

<!--en:a4578f88-->
bu ifade, her biri $g'(x)\ne0$ koşulunu sağlayan sonlu sayıda ön-görüntüye sahip $y$ değerleri için geçerlidir. $Y=X^2$ ve $y>0$ için $\pm\sqrt y$ biçimindeki iki ön-görüntünün her ikisi de $|g'|=2\sqrt y$ değerine sahiptir; dolayısıyla $p_Y(y)=[p_X(\sqrt y)+p_X(-\sqrt y)]/(2\sqrt y)$ olur. Burada $g'\ne0$ varsayımı gerçekten kritik önem taşır. ReLU aktivasyonu tüm negatif yarı doğru $(-\infty,0)$ üzerinde $g'=0$ türevine sahiptir; bu bölgedeki tüm olasılık kütlesini tek bir $0$ noktasına çökertir ve saf bir yoğunluk yerine bir nokta atomu üretir (Alıştırma :exref:`ex_mdl-random-variables-rectified-gaussian`).

<!--en:de8b3d37-->
Çözümlü bir örnek olarak, $X\sim\mathcal N(0,1)$ standart normal yoğunluk $p_X(x)=e^{-x^2/2}/\sqrt{2\pi}$ ile verilsin ve $Y=e^X$ tanımlayalım. Burada $y>0$ için $g^{-1}(y)=\log y$ ve $|dg^{-1}/dy|=1/y$ olduğundan, değişken değiştirme kuralı *log-normal* yoğunluğu üretir:

<!--en:d034beba-->
Baştaki $1/y$ çarpanı değişken değiştirme düzeltmesidir. $\log p_Y(y)=-\log y-\tfrac12(\log y)^2+\textrm{const}$ ifadesinin türevini sıfıra eşitlemek $\log y=-1$ sonucunu verir; yani gerçek yoğunluk $y=e^{-1}\approx0.368$ noktasında tepe yapar. Buna karşılık, naif $p_X(\log y)$ tahmini $y=1$ noktasında tepe yapar ve geçerli bir yoğunluk bile değildir: $y=e^x$ yerine konulduğunda toplam alanı $\int p_X(x)\,e^x\,dx=\mathbb{E}[e^X]=e^{1/2}\approx1.65$ çıkar (tam kareye tamamlama $x-x^2/2=\tfrac12-\tfrac12(x-1)^2$ eşitliğini verir).

<!--en:c2636c59-->
Aynı hesaplama, tamamı sonlu olan $\mathbb{E}[Y^k]=\mathbb{E}[e^{kX}]=e^{k^2/2}$ momentlerinin hepsini verir. Buna rağmen $P(Y>t)=P(X>\log t)$ üst kuyruğu, $t$'nin herhangi bir üstel fonksiyonundan daha yavaş azalır. Dolayısıyla log-normal dağılım ağır kuyrukludur; ancak Cauchy dağılımının aksine her mertebeden sonlu momente sahiptir.

<!--en:1320db2a-->
$e^X$ değişkeninden çekilen $10^5$ örneğin histogramını iki aday eğriyle birlikte çizelim. Naif eğrinin $0.65$ birim fazla alan kapladığını zaten biliyoruz; şekle bakmadan önce bu fazlalığın nerede toplandığını tahmin etmeye çalışın.

<!--en:329a728b-->
Histogram, örnekleme gürültüsü sınırları içinde log-normal yoğunluğu yakından izler ve tepe noktası $y=1$ değerinin oldukça solunda, $e^{-1}$ civarında yer alır. Naif eğri ise tepe noktasını yanlış yere koyar: gerçek yoğunluğun $y$ ile çarpımına eşit olduğundan, $y<1$ için verinin altında kalır, $y>1$ içinse kuyruğa doğru büyümeye devam eden bir çarpanla verinin üzerine çıkar.

<!--en:79b80949-->
### Çok Değişkenli Kural

<!--en:81674f5d-->
Çok boyutta bir dönüşüm uzunlukları değil alanları ve hacimleri gerer; bu nedenle gerilme çarpanı bir determinanta dönüşür. En basit durumla, $\mathbf A=\operatorname{diag}(2,3)$ matrisli $\mathbf Y=\mathbf A\mathbf X$ doğrusal gönderimiyle başlayalım. Bu gönderim birim kareyi alanı $6=\det\mathbf A$ olan $2\times3$ boyutlu bir dikdörtgene dönüştürür. Dikdörtgenin başlangıçtaki kareyle aynı olasılığı taşıması gerektiğinden, $\mathbf Y$ değişkeninin yoğunluğu karşılık gelen noktadaki $\mathbf X$ yoğunluğunun altıda biri olmalıdır: $p_{\mathbf Y}(\mathbf y)=p_{\mathbf X}(\mathbf A^{-1}\mathbf y)/6$.

<!--en:38bbf485-->
Doğrusal olmayan bir gönderimde yerel gerilme noktadan noktaya değişir ve çok katlı integraller için değişken değiştirme teoremi bunu hesaba katar (:numref:`sec_mdl-integral_calculus`). $g$, $\mathbb{R}^n$ uzayının iki bölgesi arasında tersi de sürekli türevlenebilir olan sürekli türevlenebilir bir bijeksiyon olsun ve ters dönüşümün kısmi türevlerinden oluşan Jacobi matrisini $J_{g^{-1}}$ ile gösterelim. Yerel olarak $g^{-1}$ hacmi $|\det J_{g^{-1}}|$ oranında ölçekler; dolayısıyla bir $\mathcal D$ bölgesinin ön-görüntüsü üzerindeki integralde $\mathbf x=g^{-1}(\mathbf y)$ dönüşümü yapıldığında

<!--en:01b39b8d-->
elde edilir. Şimdi $\mathbf Y=g(\mathbf X)$ olsun. $\mathbf Y\in\mathcal D$ olayı ile $\mathbf X\in g^{-1}(\mathcal D)$ olayı aynı olduğundan, teoremi $f=p_{\mathbf X}$ ile uygulamak

<!--en:922bb96c-->
sonucunu verir. Dolayısıyla sağ taraftaki integrand, $\mathbf Y$ değişkeninin yoğunluğudur:

<!--en:72f6d9cf-->
İkinci satır $J_{g^{-1}}(\mathbf y)=J_g(\mathbf x)^{-1}$ özdeşliğini kullanır. Bir örneği $g$'den geçirmek, yerel hacim gerilmesinin logaritmasını log-yoğunluktan çıkarmaktan ibarettir. $\log|\det(J_2 J_1)| = \log|\det J_1| + \log|\det J_2|$ olduğundan, gönderimlerin bileşkesi log-determinantlarının toplamını çıkarır. *Normalleştirici akışların* (normalizing flows) tam olabilirlikleri hesaplama mekanizması tam olarak budur: log-determinantları ucuza hesaplanabilen tersinir katmanları üst üste dizerler :cite:`rezende2015variational` ve :numref:`sec_mdl-continuous-normalizing-flows` katmanları bir diferansiyel denklemin adımları olan böyle bir modeli kurar. Alıştırma :exref:`ex_mdl-random-variables-affine-coupling` ise bir bağlaşım katmanını sıfırdan gerçekleştirir.

<!--en:7014b062-->
Dart örneğimiz son bir uygulama sunar. Konumunu kutupsal koordinatlarda, yani $R$ uzaklığı ve $\Theta$ açısı cinsinden $(x,y)=(r\cos\theta,r\sin\theta)$ ile ifade edelim. $(r,\theta)$ çiftinden $(x,y)$ çiftine giden bu gönderimin Jacobi determinantı $\cos\theta\cdot r\cos\theta-(-r\sin\theta)\sin\theta=r$ olduğundan, çok değişkenli kural

<!--en:592f35e2-->
sonucunu verir. Bileşik yoğunluk temiz biçimde çarpanlarına ayrılır. $\Theta$ açısı $[0,2\pi)$ üzerinde tekdüzedir, $R$ uzaklığı $2r$ yoğunluğunu bir kez daha (bu kez doğrudan bir Jacobi determinantından) geri kazanır ve bu iki değişken bağımsızdır. Kartezyen koordinatlarda dartın $X$ ve $Y$ koordinatları bağımlıydı; doğru koordinat sisteminde ise aynı dart birbirinden bağımsız iki değişkenle betimlenir.

<!--en:94f299eb-->
Bu bölüm ortalamalarla ilgili merkezi bir soruyu açık bırakır. Artık $n$ bağımsız çekilişin ortalamasının $\sigma^2/n$ varyansına sahip olduğunu biliyoruz :eqref:`eq_mdl-var_mean`, ancak dağılımını henüz bilmiyoruz. Chebyshev eşitsizliği (:numref:`sec_mdl-random_variables`) bu varyansı, ortalamanın $\epsilon$ veya daha fazla hata yapma olasılığı üzerinde $\sigma^2/(n\epsilon^2)$ biçiminde bir üst sınıra dönüştürür; ne var ki sınırlı veya Gauss çekilişleri için bu sınır fazlasıyla kötümserdir: gerçek hata olasılığı $n$ ile üstel hızda düşer. Bir ortalamanın hangi dağılıma yaklaştığını :numref:`subsec_mdl-gaussian-clt` içinde belirleyecek, üstel azalma hızını ise :numref:`sec_mdl-concentration-generalization` içinde kuracağız. Ancak her ikisine de girişmeden önce, tek başına dart örneğinden daha zengin bir dağılım kataloğuna ihtiyacımız var.

<!--en:30ac03ff-->
## Özet

<!--en:7fb01995-->
Marjinal yoğunluklar ihtiyaç duyulmayan değişkenlerin integre edilerek elenmesiyle, koşullu yoğunluklar ise bileşik yoğunluğun ince bir şerit boyunca dilimlenip yeniden normalleştirilmesiyle elde edilir. Koşullu ortalama en uygun karesel hata öngörücüsüdür ve toplam varyans yasası bir değişkenin varyansını koşullama değişkeninin açıkladığı kısım ile açıklayamadığı kısma ayırır. Kovaryans ve korelasyon genel bağımlılığı değil doğrusal ilişkiyi ölçer; sonlu varyanslı $n$ bağımsız çekilişin ortalamasını almak varyansı $\sigma^2/n$ düzeyine düşürür. Düzgün tersinir bir gönderim altında bir yoğunluk, mutlak Jacobi determinantıyla verilen yerel hacim gerilmesine bölünür. Dart örneğimiz tüm bu fikirleri bir araya getirir: Kartezyen koordinatları bağımlı ama korelasyonsuzken, kutupsal koordinatlarda birbirinden bağımsız iki değişkene dönüşür.

<!--en:2294243a-->
## Alıştırmalar

<!--en:6d404002-->
1. **Korelasyonsuz ama bağımlı.** Örneğin :numref:`sec_mdl-svd-low-rank` içindeki temel bileşenlerle yapılan beyazlatma, koordinatları korelasyonsuz hale getirir. Aşağıdaki çift ise Gauss koordinatlarına ve sıfır kovaryansa sahiptir. $X \sim \mathcal{N}(0, 1)$ olsun, $S$ değişkeni $X$'ten bağımsız ve $P(S = 1) = P(S = -1) = \tfrac12$ olasılıklı rastgele bir işaret olsun ve $Y = SX$ tanımlansın.
    1. Birikimli dağılım fonksiyonunu hesaplayarak $Y \sim \mathcal{N}(0, 1)$ olduğunu ve $\textrm{Cov}(X, Y) = 0$ sağlandığını gösterin.
    1. $P(|X| \le 1, |Y| \le 1)$ olasılığını $P(|X| \le 1)\,P(|Y| \le 1)$ çarpımıyla karşılaştırın. $X$ ve $Y$ bağımsız mıdır?
    1. $X + Y$ toplamının $0$'da bir atomu olduğunu, dolayısıyla $X + Y$ değişkeninin Gauss dağılımlı olmadığını gösterin. $(X, Y)$ noktası bir olasılıkla $y = \pm x$ doğrularından birinin üzerinde yer alır ve bir doğru alanı olmadığından doğru üzerindeki çift katlı integral sıfırdır. Buradan, her bir koordinatın yoğunluğu olmasına rağmen $(X, Y)$ çiftinin bileşik yoğunluğu olmadığı sonucuna varın.
   :exlabel:`ex_mdl-random-variables-uncorrelated-dependent`

<!--en:75527cf1-->
1. **Korelasyonlu tahminlerin ortalamasını alma.** Metinde bağımsız çekilişler için $\textrm{Var}(\bar X_n) = \sigma^2/n$ bağıntısı türetilmiştir. Bağımlı tahminlerin ortalamaları ise farklı davranır.
    1. Aynı veri üzerinde eğitilmiş $n$ topluluk üyesinin öngörülerinde olabileceği gibi, $Y_1, \ldots, Y_n$ değişkenlerinin her biri $\sigma^2$ varyansına ve her çift arasında $\rho$ korelasyonuna sahip olsun. Şunu gösterin:

       $$\textrm{Var}\Bigl(\frac1n\sum_{i=1}^n Y_i\Bigr) = \sigma^2\Bigl(\rho + \frac{1-\rho}{n}\Bigr).$$

       $n \to \infty$ iken ortalama almak ne sağlar?
    1. $Y_1, \ldots, Y_n$ değişkenlerinin $\boldsymbol\Sigma$ kovaryans matrisi için $\mathbf{a}^\top \boldsymbol\Sigma\, \mathbf{a} \ge 0$ eşitsizliğini kullanarak $\rho \ge -1/(n-1)$ olduğunu gösterin. Bu sınıra ulaşan değişkenler verin.
   :exlabel:`ex_mdl-random-variables-using-textrmvar-x-y`

<!--en:82ac0693-->
1. [code] **Bir Gauss değişkeninin sigmoidi.** $X \sim \mathcal{N}(0, s^2)$ bir sigmoid biriminin ön aktivasyonu ve tersi $\operatorname{logit}(y) = \log\bigl(y/(1-y)\bigr)$ olan $Y = \operatorname{sigmoid}(X)$ olsun.
    1. $(0, 1)$ üzerinde $p_Y$ yoğunluğunu bulmak için :eqref:`eq_mdl-cov_density_1d` ile verilen kuralı kullanın.
    1. Hangi $s$ değerleri için $y = \tfrac12$ noktası $p_Y$ fonksiyonunun bir yerel minimumudur? $\log p_Y$ ifadesini $z = \operatorname{logit}(y)$ fonksiyonu olarak yazmak hesabı basitleştirir.
    1. $s \in \{1, \sqrt{2}, 3\}$ için $Y$'nin histogramını $p_Y$ ile karşılaştırmak üzere `#random-variables-change-of-variables` hücresini değiştirin. $s = 3$ için elde edilen histogram, geri yayılımın bu birimlerin gradyanını içinden geçirdiği $\operatorname{sigmoid}'(X) = Y(1 - Y)$ türevi hakkında ne ima eder?
   :exlabel:`ex_mdl-random-variables-sigmoid-gaussian`

<!--en:bcd94d31-->
1. **Açıklanan varyans.** ● Bir $h$ regresyon modeli, $Y$ girdisinden bir $X$ hedefini öngörür. Modelin açıkladığı varyans oranı $R^2 = 1 - \mathbb{E}\bigl[(X - h(Y))^2\bigr]/\textrm{Var}(X)$ ile tanımlanır.
    1. :eqref:`eq_mdl-best_predictor` ile verilen ayrışımı ve :eqref:`eq_mdl-tower` ile verilen toplam varyans yasasını kullanarak her öngörücünün $R^2 \le \textrm{Var}\bigl(\mathbb{E}[X \mid Y]\bigr)/\textrm{Var}(X)$ koşulunu sağladığını gösterin. Bu tavanı metindeki iki bileşenli karışım için ($X$'i $Z$ etiketinden öngörerek) ve dart için ($X$'i $Y$'den öngörerek) hesaplayın.
    1. Girdi verildiğinde hedef, her biri $\tfrac12$ olasılıkla $-1$ veya $+1$ değerini alır. Hangi öngörü beklenen karesel hatayı en aza indirir ve hedef bu değeri ne sıklıkla alır? Hangi öngörüler $\mathbb{E}\bigl[|X - h(Y)|\bigr]$ beklenen mutlak hatasını en aza indirir?
   :exlabel:`ex_mdl-random-variables-best-predictor`

<!--en:c4dd321f-->
1. [code] **Afin bağlaşım katmanı ve Box-Muller.** ● Normalleştirici akışlar, :eqref:`eq_mdl-cov_density` içindeki log-determinantları ucuza hesaplanabilen tersinir gönderimleri üst üste dizer. RealNVP modelinin afin bağlaşım katmanı :cite:`dinh2017density`, $\mathbf{x} \in
   \mathbb{R}^2$ vektörünü

   $$y_1 = x_1, \qquad y_2 = x_2\, e^{s(x_1)} + t(x_1),$$

   biçiminde dönüştürür; burada $s$ ve $t$, örneğin küçük sinir ağları gibi keyfi fonksiyonlardır.
    1. Ters gönderimi ve $J_g(\mathbf{x})$ Jacobi matrisini yazın. $s$ ve $t$ ne kadar karmaşık olursa olsun $\log|\det J_g(\mathbf{x})| = s(x_1)$ olduğunu gösterin.
    1. $X_1$ ve $X_2$ bağımsız standart normal değişkenler olsun; $s(x_1) = \tanh(x_1)$ ve $t(x_1) = x_1^2/2$ alın. $\log p_{\mathbf{Y}}(\mathbf{y})$ ifadesini kapalı biçimde yazmak için :eqref:`eq_mdl-cov_density` ile verilen bağıntıyı kullanın. NumPy ile $p_{\mathbf{Y}}$ yoğunluğunu $[-6, 6] \times [-12, 24]$ üzerinde $0.02$ aralıklı bir ızgarada hesaplayın ve Riemann toplamının $1$'e yakın olduğunu doğrulayın. Log-determinantı birkaç rastgele noktada sonlu farklarla hesaplanan Jacobi matrisinin determinantıyla karşılaştırın.
    1. İlk koordinat katmandan değişmeden geçer. $s$ ve $t$ ne olursa olsun $Y_1$ değişkeninin dağılımı nedir? İkinci bir bağlaşım katmanı, bileşkenin her iki marjinali de değiştirebilmesi için nasıl düzenlenmelidir ve bileşkenin log-determinantı nedir?
    1. Akışlar tekdüze gürültüden Gauss dağılımlarına doğru da çalışabilir. $U_1, U_2$ değişkenleri $(0, 1)$ üzerinde bağımsız ve tekdüze olsun; $R = \sqrt{-2\log U_1}$, $\Theta = 2\pi U_2$ ve $(Z_1, Z_2) = (R\cos\Theta, R\sin\Theta)$ tanımlansın. Tek boyutlu kuralla $R$'nin yoğunluğunu, ardından $(R, \Theta)$ çiftinin bileşik yoğunluğunu bulun ve metindeki kutupsal Jacobi determinantıyla Kartezyen koordinatlara geçerek $Z_1$ ile $Z_2$ değişkenlerinin bağımsız standart normal değişkenler olduğunu gösterin. Bu yöntem Box-Muller yöntemidir. $10^5$ örnekle $(Z_1, Z_2)$ çiftinin örneklem kovaryans matrisinin birim matrise yakın olduğunu doğrulayın.
   :exlabel:`ex_mdl-random-variables-affine-coupling`

<!--en:b526d670-->
[Tartışmalar](https://d2l.discourse.group/t/36880)

<!--en:15cc7cd3-->
Bileşik Dağılımlar ve Dönüşümler: Koşullama, Kovaryans ve Jacobi Matrisleri<br>**bileşik ve marjinal yoğunluklar · koşullu kesit alma · Eve yasası · en uygun MSE tahmincisi · kovaryans ve korelasyon · Jacobi değişken değiştirmesi**

<!--en:b0049432-->
::: {.slide title="Bağımlılık, Öngörülebilirlik ve Korelasyon Birbirinden Farklıdır"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:4338afb3-->
- **Bağımlı ($p_{X,Y} \ne p_X p_Y$):** Birim disk üzerinde $Y = 0.9$ gözlemlemek $|X| \le \sqrt{1 - 0.9^2} \approx 0.44$ kısıtını getirir.

<!--en:fcc63a7c-->
- **Ortalamada öngörülemez ($\mathbb{E}[X \mid Y = y] = 0$):** Her yatay kiriş $0$ etrafında simetriktir; dolayısıyla $Y$ bilmek merkezini kaydırmadan $X$ aralığını daraltır.

<!--en:3d6cf199-->
- **İlişkisiz ($\mathrm{Cov}(X, Y) = 0$):** Bağımsızlık $\mathbb{E}[X \mid Y] = \mathbb{E}[X]$ eşitliğini, o da $\mathrm{Cov}(X, Y) = 0$ sonucunu gerektirir; ancak **iki okun hiçbiri tersine dönmez**.

<!--en:4e7f515e-->
::: {.slide title="Bileşik Yoğunluklar: Birim Alan Başına Olasılık"}

<!--en:4bdfe6fd-->
[Çok Değişkenli Yoğunluklar]{.kicker}

<!--en:4e19c66b-->
- **Dart bileşik yoğunluğu:** $x^2 + y^2 \le 1$ birim diskinin (alanı $\pi$) içinde sabit $p_{X,Y}(x, y) = 1/\pi$, dışında ise $0$.

<!--en:6ad82b1b-->
- **Neden düz $\ne$ çarpanlarına ayrılmış:** Diskin içinde $1/\pi$ sabit olsa bile $\mathbf{1}_{x^2 + y^2 \le 1}$ dairesel destek göstergesi $a(x)\,b(y)$ biçiminde çarpanlarına ayrılamaz.

<!--en:ce9d4ca6-->
::: {.slide title="Marjinal Yoğunluklar: Değişkenleri İntegralle Aradan Çıkarmak"}

<!--en:ba44c9fe-->
[Sürekli Yoğunluklar İçin Toplam Kuralı]{.kicker}

<!--en:b927876b-->
- Tek başına $X$ yoğunluğunu geri elde etmek için $x$ noktasındaki dikey şerit boyunca küçük karelerin $\epsilon^2 p_{X,Y}(x, \epsilon i)$ olasılıklarını toplayıp $\epsilon$ çarpanını sadeleştirin:
  $$p_X(x) = \int_{-\infty}^{\infty} p_{X,Y}(x, y)\,dy$$

<!--en:b2ccc0a9-->
- **Dart marjinali bir yarım çemberdir:** $x \in [-1, 1]$ yatay konumunda dikey şerit diski $y = -\sqrt{1-x^2}$ noktasından $+\sqrt{1-x^2}$ noktasına kadar keser:
  $$p_X(x) = \int_{-\sqrt{1-x^2}}^{\sqrt{1-x^2}} \frac{1}{\pi}\,dy = \frac{2}{\pi}\sqrt{1 - x^2}$$

<!--en:e232389e-->
- Merkezden geçen kirişler kenara yakın kirişlerden daha uzun olduğu için düz bir bileşik yoğunluk eğri bir marjinal yoğunluk üretir.

<!--en:dffbbf46-->
::: {.slide title="Koşullu Yoğunluklar: Kesit Alma ve Yeniden Normalleştirme"}

<!--en:fa630499-->
[Sıfır Olasılıklı Olaylara Koşullama]{.kicker}

<!--en:98d4d46c-->
- $P(Y = y) = 0$ olduğundan ayrık $P(X, Y)/P(Y)$ formülü sıfırı sıfıra böler. İnce bir $Y \in [y, y+\epsilon]$ şeridine koşullayıp $\epsilon \downarrow 0$ limitine geçmek **koşullu yoğunluğu** verir:
  $$p_{X \mid Y}(x \mid y) = \frac{p_{X,Y}(x, y)}{p_Y(y)} \quad \text{for } p_Y(y) > 0$$

<!--en:78b7673a-->
- **Geometrik tablo:** $p_{X,Y}$ bileşik yüzeyini $Y = y$ yatay doğrusu boyunca kesin ve kesit profilinin integrali $1$ olacak biçimde $p_Y(y)$ kesit alanına bölün.

<!--en:fe1228dc-->
- **Dart koşullu yoğunluğu:** $Y = y$ verildiğinde $X$, $[-\sqrt{1-y^2}, \sqrt{1-y^2}]$ kirişi boyunca $\frac{1}{2\sqrt{1-y^2}}$ yoğunluğuyla tekdüzedir.

<!--en:4856a900-->
::: {.slide title="Zincir Kuralı, Bayes Kuralı ve Bağımsızlık"}

<!--en:8597ed3e-->
[Çarpanlara Ayrılma ve Bağımsız Değişkenlerin Toplamı]{.kicker}

<!--en:6610dcf4-->
- **Bağımsızlık ($X \perp Y$):** Ancak ve ancak $p_{X,Y}(x, y) = p_X(x)\,p_Y(y)$ olduğunda sağlanır (örneğin disk üzerindeki $1/\pi$ aksine $[0, 1]^2$ üzerinde $4xy = (2x)(2y)$).

<!--en:54e15681-->
- **Bir toplamın evrişimi:** $X \perp Y$ iken $(X, X+Y)$ üzerinden marjinalleştirmek $p_{X+Y}(s) = \int_{-\infty}^\infty p_X(x)\,p_Y(s - x)\,dx$ verir.

<!--en:bbc37509-->
::: {.slide title="Koşullu Beklenti ve Kule Özelliği"}

<!--en:1f4270a2-->
[Şeritler İçinde Ortalama Alma]{.kicker}

<!--en:e491b297-->
$\mathbb{E}[X \mid Y = y]$ **koşullu beklentisi**, $Y = y$ kesiti üzerindeki koşullu yoğunluğun kütle merkezidir:

<!--en:1e05aa85-->
- **Bilinen çarpanları dışarı çekme:** $Y = y$ şeridinin içinde herhangi bir $h(Y)$ fonksiyonu sabit gibi davranır:
  $$\mathbb{E}\bigl[h(Y)\,g(X, Y) \mid Y\bigr] = h(Y)\,\mathbb{E}\bigl[g(X, Y) \mid Y\bigr]$$

<!--en:458ec80f-->
- **Toplam beklenti yasası (kule özelliği):** Şerit ortalamalarının ortalamasını almak genel ortalamayı geri verir:
  $$\mathbb{E}\bigl[\mathbb{E}[X \mid Y]\bigr] = \int \left(\int x\,p_{X \mid Y}(x \mid y)\,dx\right) p_Y(y)\,dy = \iint x\,p_{X,Y}(x, y)\,dx\,dy = \mathbb{E}[X]$$

<!--en:e9c045fd-->
::: {.slide title="Toplam Varyans Yasası (Eve Yasası)"}

<!--en:453d5f49-->
[Varyansı Şerit İçi ve Şeritler Arası Parçalara Ayırmak]{.kicker}

<!--en:0b61eb6a-->
- **Açıklanamayan (şerit içi):** $\mathbb{E}[\mathrm{Var}(X \mid Y)] = \mathbb{E}[X^2] - \mathbb{E}[(\mathbb{E}[X \mid Y])^2]$, her $Y = y$ kesitinin içinde geriye kalan ortalama yayılımı ölçer.

<!--en:08cb816c-->
- **Açıklanan (şeritler arası):** $\mathrm{Var}(\mathbb{E}[X \mid Y]) = \mathbb{E}[(\mathbb{E}[X \mid Y])^2] - (\mathbb{E}[X])^2$, kesit merkezlerinin $Y$ boyunca ne kadar hareket ettiğini ölçer.

<!--en:1c3ad360-->
::: {.slide title="Koşullu Ortalama Karesel Hatayı En İyiler"}

<!--en:4c5f8b1e-->
[Regresyonun Kuramsal Temeli]{.kicker}

<!--en:97614d92-->
- **Dik ayrışım:** $m(Y) = \mathbb{E}[X \mid Y]$ ile $X - h(Y) = (X - m(Y)) + (m(Y) - h(Y))$ yazıldığında her $Y = y$ şeridinde çapraz terim sıfırlanır.

<!--en:93be25d7-->
- **Biricik MSE minimize edicisi ve $R^2$ tavanı:** $h(Y) = \mathbb{E}[X \mid Y]$ seçmek ikinci terimi yok eder ve $\mathrm{Var}(X)$ değerinin en fazla $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$ oranını açıklar.

<!--en:9c4674c5-->
::: {.slide title="Eve Yasası İş Başında: Dart ve Gauss Karışımı"}

<!--en:45d13783-->
[Analitik ve Ampirik Varyans Ayrışımı]{.kicker}

<!--en:5516c273-->
- **Disk üzerindeki dart ($0\%$ açıklanan):** $y$ yüksekliğindeki her kiriş simetriktir ($\mathbb{E}[X \mid Y=y] = 0$) ve $(1 - y^2)/3$ tekdüze varyansına sahiptir. $\mathbb{E}[Y^2] = \frac{1}{2}\mathbb{E}[R^2] = \frac{1}{4}$ olduğundan:
  $$\mathrm{Var}(X) = \frac{1 - 1/4}{3} + \mathrm{Var}(0) = \frac{1}{4} + 0$$

<!--en:c4671428-->
- **İki bileşenli karışım ($72\%$ açıklanan):** $Z \sim \mathrm{Bernoulli}(0.2)$ etiketi $\mathcal{N}(3, 1)$ ile $\mathcal{N}(-1, 1)$ arasında seçim yapar. Grup içi varyans $1$, gruplar arası varyans ise $0.2(0.8)(3 - (-1))^2 = 2.56$ olur (toplamı $3.56$).

<!--en:3ea5825c-->
$10^6$ karışım çekilişinin benzetimi, Eve yasasının ampirik örneklemin kendisi için de *tam olarak* sağlandığını doğrular:

<!--en:ca632152-->
::: {.slide title="Kovaryans: Doğrusal Birlikte Hareketi Ölçmek"}

<!--en:e1f22bb2-->
[İki Değişkenli İkinci Moment]{.kicker}

<!--en:65852c40-->
- **Kovaryans**, iki ortalamadan olan sapmaların çarpımının ortalamasını alır:
  $$\sigma_{XY} = \mathrm{Cov}(X, Y) = \mathbb{E}\bigl[(X - \mu_X)(Y - \mu_Y)\bigr] = \mathbb{E}[XY] - \mu_X\mu_Y$$

<!--en:fa987398-->
- **Çift doğrusallık ve öteleme değişmezliği:**
  * $\mathrm{Cov}(X, X) = \mathrm{Var}(X)$
  * $\mathrm{Cov}(cX + d, Y) = c\,\mathrm{Cov}(X, Y)$
  * $\mathrm{Cov}(X + Z, Y) = \mathrm{Cov}(X, Y) + \mathrm{Cov}(Z, Y)$

<!--en:58f9b227-->
- **Ölçek duyarlılığı:** $Y$ birimini dolardan sente çevirmek nokta bulutunun biçimini değiştirmeden $\mathrm{Cov}(X, Y)$ değerini $100$ ile çarpar.

<!--en:834f2d65-->
::: {.slide title="Bir Toplamın Varyansı ve 1/√n Monte Carlo Hızı"}

<!--en:53d6e699-->
[Ortalama Almak Gürültüyü Neden Azaltır?]{.kicker}

<!--en:75c2caf3-->
- **Bağımsız çekilişler ($\mathrm{Cov} = 0$):** $\mathrm{Var}(\bar{X}_n) = \sigma^2/n \implies \sigma_{\bar{X}_n} = \sigma/\sqrt{n}$ (hatayı yarıya indirmek $4\times$ örnek gerektirir).

<!--en:03b7789d-->
- **Korelasyonlu topluluk ($\mathrm{Corr} = \rho$):** $\mathrm{Var}(\bar{Y}_n) = \sigma^2\bigl(\rho + \frac{1-\rho}{n}\bigr) \to \rho\sigma^2$ olup indirgenemez bir korelasyon tabanı bırakır.

<!--en:ed0e8d0b-->
::: {.slide title="Korelasyon Katsayısı ve Kosinüs Geometrisi"}

<!--en:40a17cbd-->
[Ölçekten Bağımsız Doğrusal İlişki]{.kicker}

<!--en:b755e695-->
- Her iki standart sapmaya bölmek fiziksel birimleri soyup atarak **korelasyon katsayısını** tanımlar:
  $$\rho(X, Y) = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$$

<!--en:1baac071-->
- **$|\rho| \le 1$ ispatı (Cauchy–Schwarz):** Her $t \in \mathbb{R}$ için,
  $$\mathrm{Var}(tX + Y) = \sigma_X^2 t^2 + 2\,\mathrm{Cov}(X, Y)t + \sigma_Y^2 \ge 0$$
  Negatif olmayan bir ikinci derece ifadenin diskriminantı $\Delta \le 0$ olur; bu da $\rho = \pm 1 \iff Y = cX + d$ ile $\mathrm{Cov}(X,Y)^2 \le \sigma_X^2\sigma_Y^2$ verir.

<!--en:00325cd2-->
- **Hilbert uzayı bakışı:** $\langle \tilde{X}, \tilde{Y} \rangle = \mathbb{E}[\tilde{X}\tilde{Y}]$ iç çarpımı altında korelasyon tam anlamıyla $\cos\angle(\tilde{X}, \tilde{Y})$ değeridir.

<!--en:9b59911a-->
::: {.slide title="Tuzak: İlişkisiz Olmak Bağımsız Olmak Demek Değildir"}

<!--en:2ee40c19-->
[Üç Klasik Karşı Örnek]{.kicker}

<!--en:c41a5a9e-->
- **$\mathrm{Cov}(X, Y) = 0$ neden $X \perp Y$ koşulundan zayıftır:** Sıfır kovaryans yalnızca *doğrusal* bir eğimi dışlar; simetrik doğrusal olmayan eşleşme $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$ eşitliğini bozulmadan bırakır.

<!--en:2b5376b4-->
- **Üç karşı örnek:** Dairesel disk ($x^2+y^2 \le 1$), parabol ($Y = X^2$) ve rastgele işaretli Gauss ($|Y| = |X|$ ile $Y = SX$).

<!--en:e3bdfde7-->
- **Gösterim öğrenmesi çıkarımı:** Doğrusal PCA beyazlatması ($\boldsymbol{\Sigma} = \mathbf{I}$) doğrusal korelasyonu giderir ancak öznitelikler *bileşik olarak* Gauss olmadıkça onları bağımsız kılmaz.

<!--en:3f7d28dc-->
::: {.slide title="Kovaryans Matrisi ve Yönlü Varyans"}

<!--en:54563a61-->
[Rastgele Vektörlerin İkinci Momentleri]{.kicker}

<!--en:ce4fdf05-->
Ortalama vektörü $\boldsymbol{\mu} = \mathbb{E}[\mathbf{X}]$ olan bir $\mathbf{X} = (X_1, \dots, X_n)^\top$ rastgele vektörü için $n \times n$ boyutlu **kovaryans matrisi**, köşegeninde tüm varyansları ve köşegen dışında ikili kovaryansları toplar:

<!--en:d68df033-->
- **Simetri:** $\mathrm{Cov}(X_i, X_j) = \mathrm{Cov}(X_j, X_i)$ olduğundan $\boldsymbol{\Sigma}^\top = \boldsymbol{\Sigma}$ sağlanır.

<!--en:4af6ccf7-->
- **Pozitif yarı tanımlılık ($\boldsymbol{\Sigma} \succeq \mathbf{0}$):** $\mathbf{X}$ vektörünü sabit herhangi bir $\mathbf{a} \in \mathbb{R}^n$ yön vektörüne izdüşürmek, varyansı aşağıdaki karesel form olan skaler bir $\mathbf{a}^\top \mathbf{X}$ rastgele değişkeni üretir:
  $$\mathrm{Var}(\mathbf{a}^\top \mathbf{X}) = \mathbb{E}\bigl[\mathbf{a}^\top (\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top \mathbf{a}\bigr] = \mathbf{a}^\top \boldsymbol{\Sigma}\mathbf{a} \ge 0$$

<!--en:e1903941-->
- **Spektral yorum:** $\boldsymbol{\Sigma}$ özvektörleri temel varyans eksenlerini (PCA) gösterirken, birim disk üzerindeki simetrik dartımız için $\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$ olur.

<!--en:db475f56-->
::: {.slide title="1B Değişken Değiştirme: Olasılığın Korunumu"}

<!--en:f55ac4bd-->
[Dönüşümler Bir Yoğunluğu Nasıl Yeniden Şekillendirir?]{.kicker}

<!--en:01f8d489-->
- $X$ değişkeninin yoğunluğu $p_X$ ise ve düzgün, kesin monoton bir $g$ dönüşümü için $Y = g(X)$ tanımlanmışsa neden $p_Y(y) \ne p_X(g^{-1}(y))$ olur?

<!--en:048de1b2-->
- **Yoğunluk yüksekliği değil olasılık kütlesi korunur:** $\Delta x$ genişliğindeki bir aralık $p_X(x)\Delta x$ olasılığını taşır ve $\Delta y \approx |g'(x)|\Delta x$ genişliğine gerilir:
  $$p_Y(y)\,\Delta y \approx p_X(x)\,\Delta x \implies p_Y(y) = \frac{p_X(x)}{|g'(x)|}$$

<!--en:f12fc474-->
- **Biçimsel 1B kuralı:** $g(I)$ görüntü aralığı üzerinde,
  $$p_Y(y) = p_X\bigl(g^{-1}(y)\bigr)\left|\frac{dg^{-1}}{dy}(y)\right|$$

<!--en:999ea26a-->
::: {.slide title="Çözümlü Örnek: Log-Normal ve Naif Yerine Koyma"}

<!--en:98f6229e-->
[Jacobi Çarpanı 1/y Tepe Noktasını Neden Kaydırır?]{.kicker}

<!--en:42b21652-->
- $X \sim \mathcal{N}(0, 1)$ ve $Y = e^X > 0$ olsun. Burada $g^{-1}(y) = \log y$ ve $\left|\frac{dg^{-1}}{dy}\right| = \frac{1}{y}$ olup **log-normal** yoğunluğu verir:
  $$p_Y(y) = \frac{1}{y\sqrt{2\pi}}\exp\!\left(-\frac{(\log y)^2}{2}\right), \quad y > 0$$

<!--en:1cc2b201-->
- **Tepe kayması:** $\log p_Y(y) = -\log y - \frac{1}{2}(\log y)^2 + C$ ifadesinin türevini almak **$y = e^{-1} \approx 0.368$** modunu verir.

<!--en:6c8d3b92-->
- **Naif $p_X(\log y)$ ifadesinin başarısızlığı:** $1/y$ çarpanını atlamak tepeyi $y = 1$ noktasına koyar ve $\int p_X(x)e^x\,dx = \mathbb{E}[e^X] = e^{1/2} \approx 1.65 \ne 1$ toplam alanını çevreler.

<!--en:4921b61c-->
::: {.slide title="Çok Değişkenli Değişken Değiştirme ve Normalleştirici Akışlar"}

<!--en:bf9e1d7d-->
[Derin Üretici Modellerde Jacobi Determinantları]{.kicker}

<!--en:93b71244-->
- **Yerel hacim gerilmesi:** Tersinir bir $\mathbf{y} = g(\mathbf{x})$ gönderimi hacmi $|\det J_g(\mathbf{x})|$ oranında genişletir; dolayısıyla $L$ akış katmanını üst üste dizmek $\sum_{\ell=1}^L \log|\det J_{g_\ell}|$ toplamını çıkarır.

<!--en:6aec98ee-->
- **Üçgensel afin bağlaşım (RealNVP):** $y_1 = x_1$ ve $y_2 = x_2 e^{s(x_1)} + t(x_1)$ seçimi, $J_g$ matrisini alt üçgensel yapar ve $O(1)$ maliyetli $s(x_1)$ log-determinantını verir.

<!--en:33f16e0f-->
::: {.slide title="Koordinat Seçimi: Kutupsal Koordinatlarda Dart"}

<!--en:0ba0afbc-->
[Jacobi Determinantıyla Bağımlılığı Çözme]{.kicker}

<!--en:cbf6bb36-->
Dartın Kartezyen $(x, y)$ konumunu $(x, y) = (r\cos\theta, r\sin\theta)$ aracılığıyla kutupsal $(r, \theta)$ koordinatlarında ifade edelim:

<!--en:7fa24fdb-->
- **Çok değişkenli değişken değiştirme kuralının** $(x, y)$ koordinatlarından ($p_{X,Y} = 1/\pi$ iken) $(r, \theta) \in [0, 1] \times [0, 2\pi)$ koordinatlarına uygulanması:
  $$p_{R,\Theta}(r, \theta) = p_{X,Y}(r\cos\theta, r\sin\theta)\,\bigl|\det J_g(r, \theta)\bigr| = \frac{1}{\pi}\cdot r = \underbrace{2r}_{p_R(r)} \cdot \underbrace{\frac{1}{2\pi}}_{p_\Theta(\theta)}$$

<!--en:41aa91ae-->
- **Bağımsız koordinatlara çarpanlara ayrılma:** Kartezyen koordinatlarda $X$ ve $Y$ dairesel çember nedeniyle birbirine bağlıydı; kutupsal koordinatlarda ise bileşik yoğunluk $p_R(r) = 2r$ ve $\Theta \sim \mathrm{Unif}[0, 2\pi)$ olacak biçimde $R \perp \Theta$ olarak temizce çarpanlarına ayrılır.

<!--en:962322f8-->
::: {.slide title="Kavram Kontrolü: Koşullama, Varyans ve Jacobi Determinantları"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:6486c975-->
Bileşik dağılımlar ve yoğunluk dönüşümleri konusundaki kavrayışınızı üç problem üzerinde sınayın:

<!--en:7fa350b5-->
1. **Açıklanan varyans ($R^2$) tavanı:** Toplam varyans yasasını (Eve yasası) ve en uygun öngörücü ayrışımını kullanarak, dartın $X$ koordinatını $Y$'den öngörürken herhangi bir $h(Y)$ modelinin ulaşabileceği en yüksek $R^2 = 1 - \frac{\mathbb{E}[(X - h(Y))^2]}{\mathrm{Var}(X)}$ değeri nedir?

<!--en:0032e632-->
2. **Değiştirilebilir $n$ değişkenin en küçük korelasyonu:** $Y_1, \dots, Y_n$ değişkenlerinin her biri $\sigma^2$ varyansına ve ikili $\rho$ korelasyonuna sahipse, mümkün olan en küçük negatif $\rho$ korelasyonunu bulmak için $\mathrm{Var}(\sum_{i=1}^n Y_i) \ge 0$ eşitsizliğini kullanın.

<!--en:9256bd60-->
3. **Sınırsız dönüştürülmüş yoğunluk:** $U \sim \mathrm{Unif}(0, 1)$ ise, $(0, 1)$ üzerinde $Y = U^2$ değişkeninin $p_Y(y)$ yoğunluğu nedir? İntegrali hâlâ $1$ olduğu halde neden $y = 0$ yakınında sonsuza gider?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:e7bfca7d-->
1. $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$. Dart için $\mathbb{E}[X \mid Y] = 0$ sabittir; dolayısıyla $\mathrm{Var}(\mathbb{E}[X \mid Y]) = 0$ olur ve *her* $h(Y)$ öngörücüsü için tavan **$R^2 = 0$** değeridir.

<!--en:9713c9b2-->
2. $\mathrm{Var}(\sum_{i=1}^n Y_i) = n\sigma^2(1 + (n-1)\rho) \ge 0 \implies \boldsymbol{\rho \ge -\frac{1}{n-1}}$ ($\sum_{i=1}^n Y_i = 0$ olduğunda ulaşılır; örneğin $n=2$ için $Y_2 = -Y_1$ seçimi $\rho = -1$ verir).

<!--en:4bc2abf6-->
3. $g^{-1}(y) = \sqrt{y}$ fonksiyonunun türevi $\frac{1}{2\sqrt{y}}$ olduğundan $(0, 1)$ üzerinde **$p_Y(y) = \frac{1}{2\sqrt{y}}$** bulunur. Kare alma işlemi $0$ yakınındaki aralıkları güçlü biçimde sıkıştırarak $y \downarrow 0$ iken olasılık yoğunluğunu $\infty$ düzeyine yığar; yine de $\int_0^1 \frac{1}{2\sqrt{y}}\,dy = [\sqrt{y}]_0^1 = 1$ olur.

<!--en:c9d5841f-->
::: {.slide title="Özet: Bileşik Dağılımlar ve Dönüşümler"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:ec071c21-->
| İşlem / Teorem | Matematiksel Formül | Dart / Çözümlü Ölçüt | Derin Öğrenmedeki Rolü |

<!--en:bf9dc3dc-->
| **Marjinalleştirme** | $p_X(x) = \int_{-\infty}^\infty p_{X,Y}(x, y)\,dy$ | Düz disk $1/\pi \to$ yarım daire $\frac{2}{\pi}\sqrt{1-x^2}$ | Gizil değişkenleri integre ederek eleme |

<!--en:b21f57ff-->
| **Koşullama ve bağımsızlık** | $p_{X\mid Y}(x\mid y) = \frac{p_{X,Y}(x,y)}{p_Y(y)}$; $X \perp Y \iff p_{X,Y} = p_X p_Y$ | $\|x\| \le \sqrt{1-y^2}$ kirişi üzerinde tekdüze (bağımlı) | Ayırt edici ve özbağlanımlı modeller |

<!--en:fd457a2f-->
| **En uygun MSE öngörücüsü** | $\mathbb{E}[(X-h(Y))^2] = \mathbb{E}[\mathrm{Var}(X\mid Y)] + \mathbb{E}[(\mathbb{E}[X\mid Y]-h(Y))^2]$ | En iyi öngörücü $h^\star(Y) = \mathbb{E}[X \mid Y]$ | $L_2$ kaybıyla eğitilen sinir ağları |

<!--en:cca8909e-->
::: {.slide title="Özet: Bileşik Dağılımlar ve Dönüşümler (Devamı)"}

<!--en:c5a222f8-2-->
[Temel Çıkarımlar]{.kicker}

<!--en:ec071c21-2-->
| İşlem / Teorem | Matematiksel Formül | Dart / Çözümlü Ölçüt | Derin Öğrenmedeki Rolü |

<!--en:43b91bb6-->
| **Toplam varyans yasası** | $\mathrm{Var}(X) = \mathbb{E}[\mathrm{Var}(X \mid Y)] + \mathrm{Var}(\mathbb{E}[X \mid Y])$ | Karışım: $1.00\text{ (within)} + 2.56\text{ (between)} = 3.56$ | ANOVA, $R^2$ tavanı ve gürültü ayrışımı |

<!--en:67f30abd-->
| **Kovaryans ve toplam varyansı** | $\mathrm{Cov}(X,Y) = \mathbb{E}[XY]-\mu_X\mu_Y$; $\mathrm{Var}(\bar{X}_n) = \sigma^2/n$ | Bağımlılığa rağmen diskte $\mathrm{Cov}(X,Y)=0$ | Monte Carlo $\sigma/\sqrt{n}$ ve topluluk çeşitliliği |

<!--en:d9aba8ea-->
| **Kovaryans matrisi $\boldsymbol{\Sigma}$** | $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{X}-\boldsymbol{\mu})(\mathbf{X}-\boldsymbol{\mu})^\top]$; $\mathrm{Var}(\mathbf{a}^\top\mathbf{X}) = \mathbf{a}^\top\boldsymbol{\Sigma}\mathbf{a} \ge 0$ | Disk $\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$ | PCA, öznitelik beyazlatma ve Mahalanobis metrikleri |

<!--en:2997e9d5-->
| **Jacobi yoğunluk kuralı** | $\log p_{\mathbf{Y}}(\mathbf{y}) = \log p_{\mathbf{X}}(\mathbf{x}) - \log\|\det J_g(\mathbf{x})\|$ | Log-normal tepe $e^{-1}$; kutupsal $p_{R,\Theta} = 2r \cdot \frac{1}{2\pi}$ | Normalleştirici akışlar ve yeniden parametrelendirilmiş yoğunluklar |
