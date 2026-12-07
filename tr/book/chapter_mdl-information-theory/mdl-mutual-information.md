<!--en:101c63b8-->
# Karşılıklı Bilgi

<!--en:e42daee2-->
Önceki bölümler veri dağılımı ile bir model gibi aynı değişken üzerindeki iki dağılımı karşılaştırdı. Derin öğrenmedeki birçok soru ise bunun yerine bir değişken çiftiyle ilgilenir: bir görüntü ile altyazısı, aynı fotoğrafın iki kırpımı ya da bir cümle ile çevirisi. Bir değişken bize diğeri hakkında ne kadar bilgi verir?

<!--en:0443e33a-->
Standart bağımlılık ölçüsü olan korelasyon katsayısı yalnızca doğrusal ilişkileri saptar. $X\sim\mathcal N(0,1)$ olsun ve $\epsilon\sim\mathcal N(0,1)$ bağımsız gürültü olmak üzere $Y=X^2+0.3\,\epsilon$ tanımlayalım. $X^3$ sıfır etrafında simetrik olduğundan $\textrm{Cov}(X,Y)=\mathbb{E}[X^3]=0$ olur; dolayısıyla $X$ ile $Y$ arasındaki korelasyon sıfırdır. Oysa $X$, $Y$ değişkenini neredeyse tamamen belirler: $X$ bilindiğinde $Y$ yalnızca $0.3$ standart sapmalı bir gürültü kadar değişirken kendi başına bırakıldığında $Y$ kabaca $0$ ile $9$ arasına yayılır. Bu bölümde tanımlayacağımız nicelik söz konusu bağımlılığı kolayca yakalar; üstelik bu çifte, korelasyonu $0.9$ olan iki değişkenli bir Gauss çiftinden daha fazla paylaşılan bilgi atfeder.

<!--en:c98899c8-->
İstediğimiz şey, ancak ve ancak iki değişken bağımsız olduğunda sıfıra eşit olan, aralarındaki bağımlılık güçlendikçe büyüyen ve değişkenlerden herhangi biri farklı koordinatlarda yeniden ifade edildiğinde değişmeden kalan bir ölçüdür. Bunu kurmak için gereken araca zaten sahibiz: :numref:`sec_mdl-information_theory` içindeki, Gibbs eşitsizliği gereği her zaman negatif olmayan ve yalnızca $P=Q$ olduğunda sıfırlanan $D_{\textrm{KL}}(P\|Q)$ KL ıraksaması. $P$ olarak çiftin gerçek bileşik dağılımını, $Q$ olarak ise bileşenleri bağımsız olsaydı çiftin izleyeceği çarpım dağılımını almak $I(X;Y)$ *karşılıklı bilgisini* verir.

<!--en:3d10eb95-->
Karşılıklı bilgiyi tanımlamak kolaydır; asıl değeri ondan doğan sonuçlarda yatar. Üç temel sonuç ortaya koyacağız. Birincisi, bir değişkeni işlemek onun başka herhangi bir şeyle olan karşılıklı bilgisini artıramaz; dolayısıyla bir sinir ağının hiçbir katmanı girdi hakkında altındaki katmandan daha fazla bilgi taşımaz. İkincisi, girdisi etiket hakkında belirli bir asgari miktarda bilgi taşımadıkça hiçbir sınıflandırıcı verilen bir hata oranına ulaşamaz. Üçüncüsü, herhangi bir olasılıksal modelin test kaybı bu bilgi üzerinde doğrudan bir alt sınırı belgeler. Ardından Shannon'ın iki kurucu sorusuna (gürültülü bir kanalın ne kadar bilgi taşıyabileceği ve kayıplı bir sıkıştırıcının en az ne kadar bilgi tutması gerektiği) ve sıkıştırmadan filizlenen üçüncü bir soruya döneceğiz: öğrenilmiş bir temsil neyi korumalıdır? Bu bölüm boyunca altta yatan dağılımların bilindiğini varsayıyoruz; karşılıklı bilgiyi yalnızca örneklemlerden tahmin etmek :numref:`sec_mdl-mi-estimation` içinde ele alacağımız daha çetin bir problemdir.

<!--en:b2cdb548-->
Daha önce olduğu gibi $1$ bit $=\ln 2\approx0.693$ nat olacak biçimde nat birimiyle çalışıyoruz. Tüm logaritmalar doğal logaritmadır; genel formüllerde $\log$, sayısal değerleri hesaplarken $\ln$ yazıyoruz. İkili entropiyi $H_b(p)=-p\log p-(1-p)\log(1-p)$ ile gösteriyoruz.

<!--en:fe0861fb-->
## Bağımlılık Ölçüleri

<!--en:5668d440-->
Her tanımı somut tutmak amacıyla her birini önce bölüm boyunca yinelenen örnek olarak döneceğimiz tek bir $2 \times 2$ olasılık tablosu üzerinde hesaplıyoruz.

<!--en:5c4e12c1-->
### Bileşik ve Koşullu Entropi

<!--en:eeb1e15c-->
$X$ yansız bir bit, $Y$ ise $X$'in $\delta=0.1$ olasılıkla çevrilmiş bir kopyası olsun. $X$'i gürültülü bir hat üzerinden gönderilen bit ve $Y$'yi alınan bit olarak okuyabileceğimiz gibi, $Y$'yi ikili bir etiket ve $X$'i onunla zamanın $90\%$ kadarında uyuşan gürültülü bir öznitelik olarak da okuyabiliriz. Tablo simetrik olduğundan aşağıdakilerin hiçbiri hangi yorumu seçtiğimize bağlı değildir. Satırlar $x\in\{0,1\}$ ve sütunlar $y\in\{0,1\}$ değerlerini dizinlemek üzere bileşik dağılım şöyledir:

<!--en:984850c3-->
satırların ve sütunların toplanması $p_X=p_Y=(\tfrac12,\tfrac12)$ marjinallerini verir. Bu çifte *çevrilmiş bit* adını veriyoruz. Metin boyunca alt indisler bir dağılımın değişkenlerini adlandırır; koşullu $p(y\mid x)$ yazımında olduğu gibi argümanlar dağılımı zaten açık kıldığında alt indisleri düşürürüz.

<!--en:09415ac1-->
Tekil $H(X)$ ve $H(Y)$ entropilerinin ötesinde bir rastgele değişken çiftinin, her ikisi de :numref:`subsec_mdl-joint-conditional-entropy` içinde tanıtılan iki doğal entropisi vardır. *Bileşik entropi*, burada dört sonuçlu tek bir rastgele değişken olarak görülen çiftin entropisidir:

<!--en:a08f5161-->
Tablomuz için $H(X,Y)=-2(0.45\ln0.45)-2(0.05\ln0.05)=1.018$ nat bulunur. Bu değer tek bir yansız bitin $0.693$ natlık entropisinden büyük, ancak birbirinden bağımsız iki yansız bitin $1.386$ natlık entropisinden küçüktür.

<!--en:b22fd943-->
*Koşullu entropi*, $X$ bilindiğinde $Y$ içinde kalan şaşırtıcılığı ölçer ve $p(y\mid x)=p_{X,Y}(x,y)/p_X(x)$ koşullu satırlarının ortalama entropisine eşittir:

<!--en:6e1c3fb8-->
Çevrilmiş bit için iki satır $(0.9,0.1)$ ve $(0.1,0.9)$ olup her birinin entropisi $H_b(0.1)=0.325$ nattır; dolayısıyla $H(Y\mid X)=0.325$ nat olur. $X$ gözlendikten sonra bile $Y$, başlangıçtaki $0.693$ natlık şaşırtıcılığının $0.325$ natlık kısmını korur.

<!--en:cd05760f-->
Bu üç sayının $1.018=0.693+0.325$ eşitliğini sağladığına dikkat edin. Bu bağıntı :numref:`subsec_mdl-joint-conditional-entropy` içindeki $H(X,Y)=H(X)+H(Y\mid X)$ zincir kuralıdır: çiftteki şaşırtıcılık, $X$ içindeki şaşırtıcılık ile $X$ bilindiğinde $Y$ içinde kalan ek şaşırtıcılığın toplamına eşittir.

<!--en:7dc55780-->
### Karşılıklı Bilgi

<!--en:6b7f5b0a-->
Koşullu entropi, $Y$ içindeki şaşırtıcılığın $X$'in açıklayamadığı kısmını yakalar. Şimdi istediğimiz ise iki değişkenin paylaştığı kısımdır. $X$ ve $Y$ bağımsız olsaydı bileşik dağılımları her hücreye $p_X(x)\,p_Y(y)$ yerleştiren $P_X \otimes P_Y$ marjinaller çarpımı olurdu. *Karşılıklı bilgi*, gerçek bileşik dağılımdan bu bağımsız çarpım dağılımına olan KL ıraksamasıdır:

<!--en:e68b25e0-->
Çevrilmiş bit için marjinallerin çarpımı her hücreye $0.25$ koyar. Böylece ortak olasılığın bağımsız çarpıma oranı, $X$ ile $Y$'nin uyuştuğu köşegende $0.45/0.25=1.8$, uyuşmadığı köşegen dışında ise $0.05/0.25=0.2$ olur. Log-oranların bileşik dağılım altında ortalamasını almak şunu verir:

<!--en:245c58e4-->
Uyuşmalar bağımsızlığın öngördüğünden $1.8$ kat daha sık, uyuşmazlıklar ise beşte biri sıklıkta gerçekleşir; karşılıklı bilgi bu çarpanın beklenen logaritmasından ibarettir. Bir KL ıraksaması aynı zamanda yanlış modeli kullanmanın yol açtığı fazladan kod uzunluğunu ölçtüğünden (:numref:`sec_mdl-coding-compression`), $I(X;Y)$ niceliği $X$ ile $Y$'yi bağımsız varsayan bir kodun çift başına boşa harcadığı nat sayısıdır. Bir ağın maskelenmiş iki belirteci bağımsız olarak tahmin ettiği :numref:`sec_diffusion-discrete` içinde tam olarak bu cezayla karşılaşırız.

<!--en:98c5546c-->
:eqref:`eq_mdl-mut_ent_def` ifadesini tablonun satırları üzerinden tek tek de okuyabiliriz. Payı ve paydayı $p_X(x)$ değerine bölmek oranı $p(y\mid x)/p_Y(y)$ haline getirir ve çiftler üzerindeki beklentiyi, $Y$'nin koşullu ve marjinal dağılımları arasındaki KL ıraksamasının $x$ üzerinden ortalaması olarak yeniden yazar:

<!--en:e9d68ba3-->
Bu biçimiyle karşılıklı bilgi, $x$ değerini gözlemlemenin $Y$ dağılımını ortalama olarak kendi marjinalinden ne kadar uzağa kaydırdığını ölçer. Çevrilmiş bitte $(0.9,0.1)$ veya $(0.1,0.9)$ koşullu satırlarının her biri $(0.5,0.5)$ marjinalinden $0.9\ln1.8+0.1\ln0.2=0.368$ nat uzakta yer alır. Bu bakışımsız bakış açısı, bir girdi ile gürültülü bir kodlayıcının çıktısı gibi iki değişkenin farklı roller üstlendiği durumlarda özellikle doğaldır; :numref:`sec_mdl-information-bottleneck` içinde bu bakış açısına geri döneceğiz.

<!--en:48512817-->
**Önerme (karşılıklı bilginin özellikleri).** *Herhangi bir $(X,Y)$ çifti için $I(X;Y)=I(Y;X)\ge0$ olup eşitlik ancak ve ancak $X$ ile $Y$ bağımsız olduğunda sağlanır. İlgili entropiler sonlu olduğunda,*

<!--en:b650beb7-->
**İspat.** $X$ ile $Y$'nin yerini değiştirmek :eqref:`eq_mdl-mut_ent_def` içindeki oranı değiştirmez; bu da simetriyi ispatlar. Negatif olmama ve eşitlik koşulu, $P_{X,Y}$ ile $P_X \otimes P_Y$ dağılımlarına uygulanan Gibbs eşitsizliğinden doğrudan çıkar: KL ıraksaması negatif değildir ve ancak ve ancak her yerde $p_{X,Y}(x,y) = p_X(x)\,p_Y(y)$ sağlandığında sıfırlanır ki bu da bağımsızlığın tanımıdır. Entropi özdeşliklerini elde etmek için oranın logaritmasını üç terime ayırıp beklenti alırız:

<!--en:cebdd00f-->
Zincir kuralını iki farklı sırayla, yani $H(X,Y) = H(Y) + H(X \mid Y)=H(X)+H(Y\mid X)$ biçiminde yerine koymak kalan iki ifadeyi verir. $\blacksquare$

<!--en:40bc1030-->
Dolayısıyla $X$, $Y$ hakkında ne kadar şey söylüyorsa $Y$ de $X$ hakkında tam o kadar şey söyler. Son özdeşlik karşılıklı bilgiyi belirsizlikteki azalma olarak yorumlar: $X$'i gözlemlemek $Y$ içindeki şaşırtıcılığı $H(Y)$ düzeyinden $H(Y\mid X)$ düzeyine, çevrilmiş bitte $0.693$'ten $0.325$ nata indirir. Negatif olmama özelliği, eşitliği yalnızca bağımsızlık durumunda sağlanan $H(X,Y)\le H(X)+H(Y)$ alt-toplamsallık sınırını da verir: bir çift hiçbir zaman bileşenlerinin ayrı ayrı taşıdığı toplam şaşırtıcılıktan fazlasını taşımaz. :numref:`fig_mdl-mi-overlap` bu ilişkileri görsel olarak sergiler; önermedeki her özdeşlik kesişim alanını okumanın farklı bir yoludur.

<!--en:23273e6a-->
![$H(X)$ ve $H(Y)$ entropilerinin kesişimi olarak $I(X;Y)$ karşılıklı bilgisi: hilaller $H(X\mid Y)$ ve $H(Y\mid X)$ koşullu entropileri, birleşim $H(X,Y)$ bileşik entropisidir ve $I(X;Y)$ için üç eşdeğer ifade alanların okunmasıyla elde edilir.](../img/mdl-it-mi-overlap.svg)

<!--en:59ef5d84-->
Aşağıdaki `mutual_information` fonksiyonu ayrık herhangi bir ortak tablo için ıraksama biçimini gerçekleştirir; bölüm boyunca bu fonksiyonu yeniden kullanacağız. Kod hücresi ayrıca satır entropilerinin ortalamasını alarak $I(X;Y) = H(Y) - H(Y\mid X)$ özdeşliğini doğrular.

<!--en:28d26b1e-->
Her iki ifade de $0.3681$ nat ya da $0.531$ bit döndürür: onda bir olasılıkla çevrilen bir kopya bile özgün bit hakkında yarım bitten biraz fazla bilgi taşır.

<!--en:1e69c8a0-->
### Gauss Çifti

<!--en:5e9063de-->
Şimdiye dek ayrık tablolarla çalıştık; oysa derin öğrenmedeki değişkenlerin çoğu (aktivasyonlar, gradyanlar ve gömmeler) süreklidir. Sürekli bir özel durum tamamen elle hesaplanabilir: iki değişkenli Gauss dağılımı. Bu dağılım ikinci yinelenen örneğimiz olarak hizmet edecek ve bu bölümün ilerleyen kısımlarında hem hız-bozulma eğrisinin hem de bilgi darboğazının temelini oluşturacaktır. Sürekli yoğunluklarda ayrık entropilerin yerini, negatif değer alabilen ve ölçü birimlerine bağlı olan :numref:`subsec_mdl-differential-entropy` içindeki $h$ diferansiyel entropileri alır. Karşılıklı bilginin KL tanımı bu iki sakıncanın hiçbirini taşımaz. Zincir kuralı cebiri hiçbir aşamada ayrıklığa dayanmadığından bu nicelikler sonlu olduğu sürece $I(X;Y)=h(X)+h(Y)-h(X,Y)=h(Y)-h(Y\mid X)$ geçerlidir; burada $h(Y\mid X)$, $p(y\mid x)$ koşullu yoğunluğunun diferansiyel entropisinin $x$ üzerinden ortalamasını gösterir.

<!--en:e8e3b1c9-->
**Önerme (Gauss karşılıklı bilgisi).** *$(X, Y)$, varyansları $\sigma_X^2,\sigma_Y^2>0$ ve korelasyon katsayısı $\rho^2<1$ olmak üzere $\rho$ olan iki değişkenli bir Gauss çifti ise,*

<!--en:66c57ba9-->
**İspat.** $I(X;Y)=h(Y)-h(Y\mid X)$ bağıntısını kullanıyoruz. Varyansı $\sigma^2$ olan bir Gauss değişkeninin diferansiyel entropisi $\tfrac12\log(2\pi e\sigma^2)$ (:numref:`subsec_mdl-gaussian-max-entropy`) olduğundan $h(Y)=\tfrac12\log(2\pi e\sigma_Y^2)$ elde edilir. $X=x$ koşulu altında $Y$, $x$ değerinden bağımsız olarak $\sigma_Y^2(1-\rho^2)$ varyanslı bir Gauss değişkeni olarak kalır. Bu değer, $Y$'nin $X$ üzerinden yapılan en iyi doğrusal kestirimi çıkarıldıktan sonra kalan artığın varyansıdır ve iki değişkenli bir Gauss çiftinde bu artık $X$'ten bağımsızdır (:numref:`subsec_mdl-mvn-conditioning`). Dolayısıyla $h(Y\mid X)=\tfrac12\log\big(2\pi e\sigma_Y^2(1-\rho^2)\big)$ olur ve fark alındığında $-\tfrac12\log(1-\rho^2)$ bulunur. $\blacksquare$

<!--en:dcab4b28-->
Sonuç yalnızca $Y$ varyansının $X$ ile açıklanamayan oranı olan $1-\rho^2$ değerine bağlıdır. $Y$'nin birimlerinin sadeleştiğine dikkat edin; bu durum :numref:`sec_mdl-mi-nonlinear-correlation` içinde ispatlanan koordinat değişmezliğinin ilk ipucudur.

<!--en:0c118726-->
$\rho = 0$ olduğunda değişkenler bağımsızdır ve $I(X;Y) = 0$ olur. $\rho \to \pm 1$ iken bileşik yoğunluk bir doğru üzerine çöker ve $I(X;Y) \to \infty$ olur. Bu iki uç arasında $\rho = 0.5$ değeri $0.144$ nat, $\rho = 0.9$ değeri $0.830$ nat ve $\rho = 0.99$ değeri $1.959$ nat verir. Standart normal marjinallere ve $\rho=0.9$ korelasyonuna sahip iki değişkenli Gauss dağılımı bu bölüm boyunca yeniden karşımıza çıkacaktır; buna *$\rho=0.9$ düzeyindeki Gauss çifti* diyeceğiz.

<!--en:4b21b2dd-->
$\rho \to \pm 1$ limitinin gösterdiği üzere karşılıklı bilgi gerçekten sonsuz olabilir. Bu olgu ileride iki kez, bir sinir ağının deterministik katmanlarında ve bilgi darboğazının kodlayıcısında yeniden karşımıza çıkacaktır. Sürekli bir $X$ rastgele değişkeni için $Y=X$ ise $X$'i bilmek $Y$'yi sonsuz sayıda ondalık basamağa kadar sabitler; aynı durum $Y$, pozitif olasılıkla tek bir değer almayan deterministik bir $X$ fonksiyonu olduğunda da geçerlidir. Buna karşılık $Y$ sonlu entropili ayrık bir değişken olduğunda sonsuz karşılıklı bilgi olanaksızdır: bu durumda $H(Y\mid X)$, $p(\cdot\mid x)$ entropisinin $x$ üzerinden ortalaması olmak üzere $X$ ne olursa olsun $I(X;Y)=H(Y)-H(Y\mid X)\le H(Y)$ sağlanır. Örneğin standart normal bir $X$ için $X$'in işareti tam olarak $\ln 2$ nat taşır. Aynı tavan :numref:`sec_basic_gan` içindeki Jensen-Shannon ıraksamasını da $\ln 2$ ile sınırlar: orada gösterildiği gibi bu ıraksama, bir örnek ile onun kaynağını belirten ikili etiket arasındaki karşılıklı bilgiye eşittir.

<!--en:b4dc2f6a-->
### Noktasal Karşılıklı Bilgi

<!--en:5f9e5e7b-->
Karşılıklı bilgi tüm sonuç çiftleri üzerinden ortalama aldığından bağımlılığı hangi belirli çiftlerin sürüklediğini gizler. Çoğu zaman asıl ilgilendiğimiz şey tek bir çifttir: *new* sözcüğünü görmek bir sonraki sözcüğün *york* olma olasılığını şansa kıyasla çok daha yüksek kılar mı? :eqref:`eq_mdl-mut_ent_def` içindeki toplam terimi bu soruyu doğrudan yanıtlar ve *noktasal karşılıklı bilgi* olarak adlandırılır:

<!--en:197f55d6-->
bu nicelik belirli bir $(x, y)$ çiftinin ne sıklıkla görüldüğünü, $X$ ile $Y$ bağımsız olsaydı ne sıklıkla görüleceğiyle karşılaştırır. Pozitif bir pmi iki sonucun birbirini çektiğini (şansın öngördüğünden daha sık birlikte görüldüğünü), negatif bir pmi birbirini ittiğini gösterir ve $I(X;Y) = \mathbb{E}_{(x,y) \sim P_{X,Y}}[\textrm{pmi}(x,y)]$ bunların ortalama çekimidir. Çevrilmiş bit için pmi, uyuşan iki hücrede $\ln1.8=+0.588$ ve uyuşmayan iki hücrede $\ln0.2=-1.609$ değerini alır; bunlar daha önce ortalamasını aldığımız logaritmaların ta kendisidir.

<!--en:cf3a3aaf-->
Noktasal karşılıklı bilgi, doğal olarak bir arada bulunan sözcük çiftlerini yani *eşdizimlilikleri*, yalnızca her ikisi de yaygın olduğu için birlikte geçen sözcüklerden ayıran klasik bir doğal dil işleme aracıdır :cite:`Church.Hanks.1990`. Küçük bir derlemde ardışık sözcük çiftlerini (ikilileri) saydığımızı ve *new*, *machine* ile *the* sözcüklerinin her birini *york*, *learning* veya *day* sözcüklerinin ne sıklıkla izlediğini çetelelediğimizi varsayalım:

<!--en:79e8a1bc-->
| sayım | york | learning | day |

<!--en:800fba53-->
| **new** | 38 | 3 | 9 |

<!--en:b25b4118-->
| **machine** | 1 | 46 | 3 |

<!--en:cc61eb68-->
| **the** | 11 | 21 | 168 |

<!--en:6333785b-->
Ham sayımlar burada yanıltıcıdır. Yalnızca hem *the* hem de *day* yüksek sıklıklı sözcükler olduğu için "the day" açık arayla en sık görülen çifttir ("new york" için $38$ geçişe karşılık $168$ geçiş). Aşağıdaki kod her ortak sıklığı iki marjinal sözcük sıklığının çarpımına böler, dört çift için elde edilen pmi değerini yazdırır ve tüm tablonun karşılıklı bilgisini raporlar.

<!--en:caa3d330-->
Marjinallere göre düzeltme yaptığımızda gerçek eşdizimlilikler zirveye çıkar: "new york" $1.52$ nat ve "machine learning" $1.37$ puan alırken sık geçen "the day" çifti yalnızca $0.34$ düzeyine ulaşır. Öte yandan "the york" $-1.11$ nat ile negatiftir ve bağımsızlığın öngördüğünden kabaca üç kat daha seyrek görülür. Tablonun $0.41$ natlık karşılıklı bilgisi, ilk sözcüğün ikinciyi ortalama olarak ne kadar güçlü kısıtladığını özetler. Aynı marjinal düzeltmesi öğrenilmiş sözcük gömmelerinde de yeniden karşımıza çıkar ([:numref:`sec_word2vec`]{.content-hidden when-profile="staging"}[:numref:`sec_lm_word_embeddings`]{.content-visible when-profile="staging"}): gözlenen komşu sözcük çiftlerini $K$ rastgele çiftten ayırt etmek üzere bir skip-gram modeli eğiterek, :numref:`sec_mdl-mi-estimation` içindeki Alıştırma :exref:`ex_mdl-mutual-information-negative-sampling-pmi` kapsamında türetildiği gibi kaydırılmış noktasal karşılıklı bilgiler matrisi $\textrm{pmi}(x,y)-\log K$ :cite:`Levy.Goldberg.2014` örtük olarak çarpanlarına ayrılır.

<!--en:84bb4f3c-->
### Karşılıklı Bilgi ve Korelasyon

<!--en:0e5d3d2c-->
:numref:`sec_mdl-joint-distributions` içindeki $\rho(X,Y)=\textrm{Cov}(X,Y)/(\sigma_X\sigma_Y)$ korelasyon katsayısı yalnızca doğrusal bağımlılığı saptar: $\rho(X,Y)=0$ olması bağımsızlığı gerektirmez. Karşılıklı bilgi ise buna karşılık ancak ve ancak değişkenler bağımsız olduğunda sıfırlanır. Açılış örneğimize dönmek bu farkı somutlaştırır.

<!--en:a3b51e4e-->
Korelasyonu $\rho=0$ olan bir çift oluşturmak üzere bağımsız $\epsilon \sim \mathcal{N}(0,1)$ ile $X \sim \mathcal{N}(0, 1)$ ve $Y = X^2 + 0.3\,\epsilon$ alalım. $I(X;Y)=h(Y)-h(Y\mid X)$ yazmak, karşılıklı bilgiyi tek boyutlu integraller kullanarak hesaplamamızı sağlar. $X=x$ koşulu altında $Y$ içinde kalan tek rastgelelik toplamsal gürültüdür ve bir dağılımı bilinen $x^2$ sabiti kadar kaydırmak diferansiyel entropiyi değiştirmez; dolayısıyla $h(Y\mid X)=h(0.3\,\epsilon)=\tfrac12\ln(2\pi e\cdot0.09)=0.215$ nat olur. $h(Y)$ değerini sayısal olarak hesaplamadan önce analitik olarak sınırlayabiliriz: $Y$'nin varyansı $\textrm{Var}(X^2)+0.09=2.09$ değerindedir ve verilen bir varyansa sahip tüm yoğunluklar arasında diferansiyel entropiyi Gauss dağılımı en büyükler (:numref:`subsec_mdl-gaussian-max-entropy`); bu da $h(Y)\le\tfrac12\ln(2\pi e\cdot2.09)=1.79$ nat ve dolayısıyla $I(X;Y)\le1.79-0.215=1.57$ nat verir. $Y$'nin marjinal yoğunluğu kapalı biçimi bulunmayan, $x$ üzerinden sürekli bir $p_Y(y)=\int\mathcal N(x;0,1)\,\mathcal N(y;x^2,0.09)\,dx$ karışımı olduğundan $h(Y)$ değerini elde etmek üzere sayısal integral alırız.

<!--en:52ac87e2-->
Çift $1.141$ nat bilgi paylaşır. Sıfır yakınında yoğunlaşmış ve sağa doğru uzun bir kuyruğa sahip olan $Y$ yoğunluğu Gauss dağılımından çok uzak olduğundan bu değer $1.57$ natlık Gauss üst sınırımızın epey altında kalır. Aynı zamanda doğrusal korelasyonu sıfır olmasına karşın $\rho=0.9$ düzeyindeki Gauss çiftinin $0.830$ natlık değerini aşar. :numref:`fig_mdl-mi-corr-vs-mi` her üç durumu yan yana karşılaştırır.

<!--en:a69280fc-->
![Korelasyon ve karşılıklı bilgi ile karşılaştırılan üç çift. (a) Korelasyonu $0.9$ olan bir Gauss çifti. (b) $X$ neredeyse $Y$'yi belirlediği halde simetri nedeniyle korelasyonu sıfırlanan $Y=X^2+0.3\epsilon$; (b) panelindeki farklı dikey ölçeğe dikkat edin. (c) Bağımsız bir çift. Korelasyon (b) ile (c)'yi ayırt edemezken karşılıklı bilgi (b)'yi (a)'nın üstüne yerleştirir.](../img/mdl-it-mi-corr-vs-mi.svg)

<!--en:190ed4d7-->
Korelasyon ile karşılıklı bilgi ikinci bir temel açıdan, yani koordinat dönüşümleri altındaki davranışları bakımından da ayrılır. Sıcaklığı Celsius yerine Fahrenheit cinsinden ölçmek ya da bir fiyatı logaritmik ölçekte kaydetmek, o değişkenin başka herhangi bir şey hakkında ne kadar bilgilendirici olduğunu hiç değiştirmez; bu nedenle ilkesel bir bağımlılık ölçüsü değişmez kalmalıdır.

<!--en:c93a9b4c-->
**Önerme (yeniden parametreleme değişmezliği).** *$\phi$ ve $\psi$, sırasıyla $X$ ve $Y$ değerlerinin tersinir gönderimleri olsun. Bu durumda $I(\phi(X);\psi(Y))=I(X;Y)$ sağlanır.*

<!--en:23df772b-->
**İspat.** Ayrık değişkenlerde tersinir gönderimler yalnızca sonuçları yeniden etiketler: $(\phi(X), \psi(Y))$ çiftinin bileşik dağılımı yeniden etiketlenen sonuçlara $(X, Y)$ dağılımıyla aynı olasılıkları atar ve :eqref:`eq_mdl-mut_ent_def` içindeki toplamı değiştirmez. Sürekli değişkenlerde mekanizmayı göstermek için burada düzgün durumu ispatlıyoruz; :numref:`subsec_mdl-dpi` düzgünlük varsayımını kaldırır. $\phi$ ve $\psi$ gönderimlerinin sürekli türevlenebilir terslere sahip sürekli türevlenebilir fonksiyonlar olduğunu varsayalım ve $(x, y) \mapsto (\phi(x), \psi(y))$ değişken dönüşümünü uygulayalım. Dönüştürülmüş çiftin $(\phi(x),\psi(y))$ noktasındaki ortak yoğunluğu $p_{X,Y}(x,y)\,|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$ olurken iki marjinal yoğunluk $|\det D\phi(x)|^{-1}$ ve $|\det D\psi(y)|^{-1}$ çarpanlarını kazanır. Bu Jacobi çarpanları yoğunluk oranında birbirini götürür; böylece :eqref:`eq_mdl-mut_ent_def` içinde integrali alınan ifade karşılık gelen noktalarda aynı değeri alır ve beklentisi değişmez. $x\mapsto x^3$ gönderimi için orijin gibi olasılığı sıfır olan istisnai bir noktalar kümesi integrali etkilemez. $\blacksquare$

<!--en:94da0b0b-->
Diferansiyel entropi, Jacobi çarpanını sadeleştirecek karşı bir terime sahip olmadığından bu değişmezlikten yoksundur; $h$ değerinin birimlere bağlı olmasının nedeni budur. Korelasyon ise (işaret farkına kadar) yalnızca afin dönüşümler altında korunur. Örneğin $\rho=0.9$ düzeyindeki Gauss çiftinin ilk koordinatına tersinir $x\mapsto x^3$ gönderimini uygulamak karşılıklı bilgiyi $0.830$ nat düzeyinde sabit tutarken, korelasyon $0.9$'dan $3\rho/\sqrt{15}=0.697$ değerine düşer (çünkü standart normal $X$ için $\mathbb{E}[X^3Y]=3\rho$ ve $\textrm{Var}(X^3)=15$ olur). Karşılıklı bilgi, iki değişkenin bir doğru boyunca dizilip dizilmediğini değil, *herhangi* bir koordinat sisteminde birbirleri hakkında bilgi taşıyıp taşımadığını sorar.

<!--en:49768418-->
## İşleme ve Kestirim

<!--en:c38ba4fc-->
Şimdi girişte sözünü verdiğimiz üç sonucu ortaya koyuyoruz. İlk ikisi temel sınırlardır: veriyi işlemek yeni bilgi yaratamaz ve doğru kestirim belirli bir asgari miktarda bilgi gerektirir. Her ikisi de tek bir özdeşlikten, karşılıklı bilgi için zincir kuralından çıkar. Üçüncü sonuç, herhangi bir olasılıksal modelin çapraz entropi kaybını girdisinin taşıdığı bilgi üzerinde doğrudan bir alt sınıra dönüştürür.

<!--en:f53934d2-->
### Koşullu Karşılıklı Bilgi ve Zincir Kuralı

<!--en:5397a8eb-->
Çevrilmiş bit örneğini bir adım uzatalım. $Z$'nin, $Y$ değişkeninin bağımsız olarak $0.2$ olasılıkla bir kez daha çevrilmesiyle üretildiğini varsayalım: ardışık iki gürültülü hat üzerinden gönderilen yansız bir bit ya da bir etiketi izleyen gürültülü bir öznitelik ve o özniteliğin gürültülü bir kopyası (:numref:`fig_mdl-it-bsc-chain`). Ardışık iki çevirme tek bir çevirme gibi davranır: bit ancak ve ancak iki hattan tam olarak biri onu çevirdiğinde ters dönmüş olarak ulaşır; bu da $0.1\cdot0.8+0.9\cdot0.2=0.26$ olasılıkla gerçekleşir. Dolayısıyla $(X,Z)$ çifti $\delta=0.26$ parametreli bir çevrilmiş bittir ve $I(X;Z)=\ln2-H_b(0.26)=0.120$ nat verir. İkinci gürültülü hat, $Y$'nin taşıdığı $0.368$ natlık bilginin üçte ikisini silip götürmüştür.

<!--en:22e280fd-->
![Ardışık iki çevirme: yansız bir $X$ biti $Y$'yi vermek üzere $0.1$ olasılıkla, $Y$ ise $Z$'yi vermek üzere $0.2$ olasılıkla çevrilir; iki çevirme bileşerek $0.26$ olasılıklı tek bir çevirmeye dönüşür. İkinci çevirme bilginin üçte ikisini ortadan kaldırır ve $I(X;Z\mid Y)=0$ eşitliği $Z$'nin $X$ hakkında $Y$'nin zaten bilmediği hiçbir şey bilmediğini ifade eder.](../img/mdl-it-bsc-chain.svg)

<!--en:d1a95bb9-->
Üç değişken söz konusu olduğunda yeni bir soru doğar: $Z$ zaten bilindiğinde $X$ ile $Y$ ne kadar bilgi paylaşır? Tıpkı entropinin koşullu bir sürümü olduğu gibi karşılıklı bilginin de koşullu bir sürümü vardır:

<!--en:873d43c4-->
burada $H(X\mid Y,Z)$, $(Y,Z)$ çifti verildiğinde $X$'in koşullu entropisidir. Her koşullu entropiyi bir beklenti olarak yazıp logaritmaları birleştirmek $I(X; Y \mid Z) = \mathbb{E}_{z}\big[D_{\textrm{KL}}(P_{X,Y \mid z}\,\|\, P_{X \mid z} \otimes P_{Y \mid z})\big]$ ıraksama biçimini verir; bu ifade yalnızca her $z$ değeri için koşullu dağılımlar üzerinden ortalaması alınmış olağan karşılıklı bilgidir. KL ıraksamalarının bir beklentisi olduğundan $I(X; Y \mid Z)$ her zaman negatif değildir ve ancak ve ancak $Z$ verildiğinde $X$ ile $Y$ koşullu bağımsız olduğunda sıfıra eşittir.

<!--en:852dd854-->
Bu tanım, $(Y,Z)$ çiftinin $X$ hakkında taşıdığı bilgiyi iki parçaya ayırmamızı sağlar. $I(X;Y,Z)=H(X)-H(X\mid Y,Z)$ ifadesinin içinde $H(X\mid Z)$ terimini çıkarıp eklemek şunu verir:

<!--en:4e9e1e79-->
Bu özdeşlik *karşılıklı bilgi için zincir kuralıdır* ve her terim KL biçiminde yazıldığında tam genellikte geçerlidir. Sözlü olarak $(Y,Z)$ çiftinin bize $X$ hakkında söylediği şey, $Z$'nin söyledikleri ile $Z$ bilindikten sonra $Y$'nin eklediklerinin toplamına eşittir. Aynı biçimde önce $Y$ üzerinde de koşullandırma yapabiliriz. Ardışık iki çevirme örneğimizde bu iki sıralama aynı toplamı iki farklı yolla ayrıştırır. $Z$, $Y$ ve bağımsız gürültüden üretildiğinden $Y$ bilindiğinde $Z$ artık $X$ hakkında ek hiçbir şey katmaz: $I(X;Z\mid Y)=0$ olur; böylece $Y$'yi öne almak $I(X;Y,Z)=I(X;Y)+0=0.368$ nat verir. $Z$'yi öne almak ise aynı $0.368$ natı $I(X;Z)+I(X;Y\mid Z)=0.120+I(X;Y\mid Z)$ biçiminde böler ve geriye $I(X;Y\mid Z)=0.248$ nat bırakır. Burada $Z$ bilginin bir kısmını zaten barındırdığından $Z$ üzerinde koşullandırma yapmak $Y$'nin $X$ hakkında açığa çıkardığı bilgiyi azaltmıştır. Ancak bir sonraki alt bölümde göreceğimiz üzere koşullandırma karşılıklı bilgiyi *artırabilir* de.

<!--en:d2282988-->
### Veri İşleme Eşitsizliği

<!--en:3f8a6e7a-->
Bir sinir ağında her gizli katman altındaki katmandan, o katman da girdiden hesaplanır. Böyle bir işleme süreci, daha önceki katmanın zaten içermediği girdi bilgisini hiç yaratabilir mi? İki gürültülü hat için yanıt hayırdı ve bunun nedeninin özellikle bitlerle hiçbir ilgisi yoktur.

<!--en:c14ceaab-->
$Z$ değişkeni $(X, Y)$ çiftine yalnızca $Y$ üzerinden bağlı olduğunda, yani $p(z \mid x, y) = p(z \mid y)$ sağlandığında, $X, Y, Z$ rastgele değişkenleri $X \to Y \to Z$ biçiminde yazılan bir *Markov zinciri* oluşturur. Bu yapı ardışık işlemenin tam karşılığıdır: $X$'ten $Y$ üretilir (bir ölçüm, öznitelik haritası ya da gizli katman) ve ardından belki yeni bir rastgelelik de eklenerek yalnızca $Y$'den $Z$ hesaplanır. Eşdeğer olarak $Y$ verildiğinde $X$ ile $Z$ koşullu bağımsızdır; dolayısıyla $I(X; Z \mid Y) = 0$ olur.

<!--en:0280bcdf-->
**Önerme (veri işleme eşitsizliği).** *$X \to Y \to Z$ bir Markov zinciri ve ilgili entropiler sonlu ise,*

<!--en:62d792b6-->
*olup eşitlik ancak ve ancak $I(X; Y \mid Z) = 0$ olduğunda, yani ancak ve ancak $X \to Z \to Y$ de bir Markov zinciri olduğunda sağlanır* :cite:`Cover.Thomas.1999`.

<!--en:29c52487-->
**İspat.** $I(X; Y, Z)$ ifadesini zincir kuralıyla her iki sırayla açalım:

<!--en:cbde2c4e-->
Markov özelliği gereği son terim sıfırlanır; koşullu karşılıklı bilgi negatif olmadığından geriye $I(X; Z) = I(X; Y) - I(X; Y \mid Z) \leq I(X; Y)$ kalır. Eşitlik ancak ve ancak $I(X; Y \mid Z) = 0$ olduğunda sağlanır. $\blacksquare$

<!--en:77a85d9d-->
İster deterministik ister rastgeleleştirilmiş olsun, $Y$ üzerinde yapılan hiçbir işlem onun $X$ hakkında taşıdığı bilgiyi artıramaz. Ardışık iki çevirme örneğimizde bu eşitsizlik doğrudan $0.120 \le 0.368$ biçimini alır.

<!--en:16d0730e-->
Bu eşitsizliğin genel olarak koşullandırmaya değil kesin biçimde Markov zinciri yapısına dayandığına dikkat edin: bir Markov zincirinin dışında koşullandırma daha önce hiç var olmayan bir bağımlılık yaratabilir. $X$ ve $Y$'nin bağımsız yansız bitler, $Z = X \oplus Y$ değişkeninin ise bunların dışlayıcı veya (XOR) işlemi olduğunu varsayalım. Marjinal olarak $X$ ile $Y$ sıfır bilgi paylaşır; ne var ki $Z$ açıklandığı anda $Y$, $X$'i tamamen belirler. Aşağıdaki kod hem ardışık iki çevirme hem de bu XOR üçlüsü için karşılıklı bilgileri hesaplar.

<!--en:c543dbf4-->
İki çevirme için $I(X; Z \mid Y) = 0$ çıkması Markov özelliğini sayısal olarak doğrular ve $I(X; Y, Z)$ niceliğinin her iki zincir kuralı ayrışımı da $0.3681$ nat verir. Dışlayıcı veya işleminde ise $Z$ üzerinde koşullandırma yapmak, $X$ ile $Y$ arasındaki karşılıklı bilgiyi $0$ değerinden bir bitin tam $\ln2=0.693$ natlık düzeyine sıçratır.

<!--en:e556ae03-->
Veri işleme ne zaman hiç bilgi kaybetmez? Önermeye göre eşitlik ancak ve ancak $X\to Z\to Y$ de bir Markov zinciri olduğunda, yani $Z$ değişkeni $Y$'nin $X$ hakkında söylediği her şeyi koruduğunda sağlanır. Tersinir bir $Z=g(Y)$ dönüşümü, $Z$'den $Y$ geri kazanılabildiği için bunu kesinlikle sağlar. Bununla birlikte attığı kısım $X$ ile ilişkisiz olduğu sürece bir gönderim $Y$'nin bir bölümünü atıp yine de $X$ hakkında hiç bilgi kaybetmeyebilir. Örneğin bir yazı tura dizisindeki toplam tura sayısı, dizinin madeni paranın yanlılığı hakkında söylediği her şeyi korur; çünkü atışların sırası bu yanlılık hakkında hiçbir bilgi taşımaz. Bu özelliğe sahip herhangi bir $T(Y)$ özetine ($p(x \mid y)$ dağılımı $y$ değerine yalnızca $T(y)$ üzerinden bağlı olacak ve dolayısıyla $I(X;T(Y))=I(X;Y)$ sağlanacak biçimde) *yeterli istatistik* denir. Üstel bir ailenin (:numref:`sec_mdl-exponential-family`) yeterli istatistikleri, $Y$'nin veri ve $X$'in ise ($I(\theta;Y)$ iyi tanımlı olsun diye bir önsel dağılımla donatılmış) $\theta$ parametresi rolünü oynadığı tam bu türden özetlerdir.

<!--en:68b7cba0-->
Veri işleme eşitsizliğinin kendisi ne sonlu entropilere ne de yoğunluklara ihtiyaç duyar. Karşılıklı bilgi bir KL ıraksaması olduğundan ve verinin rastgele ya da deterministik hiçbir gönderimi bir KL ıraksamasını artıramayacağından (:numref:`subsec_mdl-f-div-data-processing` bunu sayılabilir kümeler için ispatlar ve sonuç tam genellikte geçerlidir), Alıştırma :exref:`ex_mdl-mutual-information-dpi-from-f-divergence` bu olguyu eşitsizliğin genel bir ispatına dönüştürür. Eşitsizliği bir kez tersinir bir gönderime ve bir kez de tersine uygulamak, düzgünlük varsayımına gerek kalmaksızın :numref:`sec_mdl-mi-nonlinear-correlation` içindeki yeniden parametreleme değişmezliğini de verir.

<!--en:2e54e127-->
Derin ağlara uygulandığında veri işleme eşitsizliğini yanlış okumak kolaydır. Bir ağın katmanları $X \to Z_1 \to Z_2 \to \cdots$ biçiminde bir Markov zinciri oluşturur; dolayısıyla $I(X; Z_\ell)$ niceliği $\ell$ derinliğiyle artamaz. Buradan bu kısmın sonuna dek $Y$, bir zincirin orta değişkenini değil kestirilecek etiketi göstersin. Bir ağın etiket hakkında bildiği her şey girdiden geçmek zorunda olduğundan $Y \to X \to Z_1 \to Z_2 \to \cdots$ de bir Markov zinciridir ve $I(Y; Z_\ell)$ de $\ell$ ile artamaz. Hiçbir mimari girdide bulunmayan bir etiket bilgisini yoktan var edemez ve daha sonraki hiçbir katman daha önceki bir katmanın attığı bilgiyi geri getiremez.

<!--en:d40c7a80-->
Bu durum derinliğin yararsız olduğu anlamına *gelmez*. Gizli katmanlar etiket hakkında yeni bilgi eklemez; bunun yerine var olan bilgiyi yalın bir son katmanın okuyabileceği biçimde yeniden düzenler. $Y$ etiketinin yansız bir bit olduğunu ve $X \in \mathbb{R}^2$ girdisinin $Y=0$ iken $1$ yarıçaplı çember, $Y=1$ iken $2$ yarıçaplı çember üzerinde tekdüze dağıldığını varsayalım. Girdi etiketi tam olarak belirler, yani $I(Y;X)=\ln2$ olur; ne var ki hiçbir doğru eşmerkezli iki çemberi birbirinden ayıramaz. En iyi doğrusal sınıflandırıcı karar sınırını iç çembere teğet yerleştirir: iç çemberin tamamını ve dış çemberin doğrunun ötesinde kalan üçte birlik kısmını doğru sınıflandırarak $2/3$ doğruluk elde eder. Şimdi yalnızca $1$ ve $4$ değerlerini alan tek bir doğrusal olmayan $Z=\|X\|^2$ özniteliği uygulayalım. İkisi arasındaki yalın bir eşik, $I(Y;Z)=\ln2$ değeri $I(Y;X)$ değerinden daha büyük olmadığı halde her noktayı kusursuz sınıflandırır. Dönüşüm yeni bilgi eklememiş, ancak bilginin tamamını doğrusal olarak okunabilir kılmıştır. Alıştırma :exref:`ex_mdl-mutual-information-usable-information`, yalnızca kısıtlı bir sınıflandırıcı ailesinin çıkarabildiği bilgiyi sayan kullanılabilir bilgi kavramını biçimselleştirir.

<!--en:1ad93300-->
$X \to Z_1 \to Z_2 \to \cdots$ girdi zinciri için son bir uyarı daha geçerlidir. Deterministik bir katmanda $H(Z_\ell\mid X)=0$ olur. Temsil ayrık veya nicemlenmiş ise $I(X;Z_\ell)$ doğrudan $H(Z_\ell)$ entropisine indirgenir; sürekli ise $I(X;Z_\ell)$ tipik olarak sonsuzdur (:numref:`subsec_mdl-mi-gaussian`). Dolayısıyla bir katmanın girdisi hakkında ne kadar bilgi koruduğunun bir ölçüsü olarak $I(X;Z_\ell)$, yalnızca katman gürültü eklediğinde veya ayrık bir çıktı ürettiğinde anlamlıdır.

<!--en:4968dd42-->
### Fano Eşitsizliği

<!--en:91fffbba-->
Doğru kestirim karşılıklı bilgi gerektirir. $1{,}000$ sınıf üzerinde $5\%$ hata oranına ulaşan bir sınıflandırıcı, etiket entropisinin büyük bölümünü taşıyan bir girdi almak zorundadır; Fano eşitsizliği bize tam olarak ne kadar gerektiğini söyler.

<!--en:cefdef4c-->
**Önerme (Fano eşitsizliği).** *$Y$, $k$ elemanlı bir kümede değer alsın; $\hat Y=g(X)$, $X$'ten hesaplanan ve aynı kümede değer alan herhangi bir $Y$ tahmini, $P_e=P(\hat Y\ne Y)$ ise hata olasılığı olsun. Bu durumda,*

<!--en:37450ab4-->
Sol tarafın, $\hat Y$ tahminini onarmanın maliyeti olarak temiz bir kodlama yorumu vardır: $\hat Y$ tahmininin hatalı olup olmadığını belirtmek $H_b(P_e)$ nat ve hatalı olduğu her durumda ($P_e$ olasılıkla) kalan $k-1$ etiketten hangisinin doğru olduğunu belirtmek en fazla $\log(k-1)$ nat gerektirir. Hem tahmine hem de onarıma sahip olan biri $Y$'yi tam olarak bilir; bu nedenle onarım maliyeti, $\hat Y$ tahmininin $Y$ hakkında bıraktığı belirsizlikten daha küçük olamaz; veri işleme eşitsizliği uyarınca bu belirsizlik de en az $X$'in bıraktığı belirsizlik kadardır.

<!--en:2448cdd3-->
İspat, bir hatanın gerçekleşip gerçekleşmediğini gösteren tek bir gösterge değişkeni yardımıyla bu sezgiyi tam bir sınıra dönüştürür. Geri kalanı yalnızca zincir kuralıdır.

<!--en:116d0fb8-->
**İspat.** Hata göstergesi $W = \mathbf{1}\{\hat Y \neq Y\}$ olsun. Tahmin verildiğinde hem hata hem de gerçek etiket hakkında kalan belirsizlik olan $H(W, Y \mid \hat Y)$ ifadesini iki yolla açıyoruz. Birincisi, $W$ değişkeni $(Y,\hat Y)$ çiftiyle tamamen belirlendiğinden ek entropi katmaz; dolayısıyla $H(W, Y \mid \hat Y) = H(Y \mid \hat Y)$ olur. İkincisi, zincir kuralı $H(W, Y \mid \hat Y) = H(W \mid \hat Y) + H(Y \mid W, \hat Y)$ eşitliğini verir ve her terimi ayrı ayrı sınırlarız:

<!--en:a03058b1-->
* $H(W)-H(W\mid\hat Y)=I(W;\hat Y)\ge0$ olduğundan koşullandırma entropiyi artıramaz. Bu nedenle $H(W \mid \hat Y) \leq H(W) = H_b(P_e)$ olur.

<!--en:b4727a8a-->
* $W=0$ iken etiket $\hat Y$ değerine eşittir ve sıfır belirsizlik taşır. $W=1$ iken ($P_e$ olasılıkla gerçekleşir) etiket, $\hat Y$ dışındaki $k-1$ değerden biri olmak zorundadır; dolayısıyla entropisi en fazla $\log(k-1)$ olur. $W$ üzerinden ortalama almak $H(Y \mid W, \hat Y) \leq P_e \log(k-1)$ sınırını verir.

<!--en:87d032b9-->
Her iki sınırı birleştirmek $H(Y\mid\hat Y)\le H_b(P_e)+P_e\log(k-1)$ eşitsizliğini verir. Son olarak $\hat Y$ yalnızca $X$'ten hesaplandığından $Y \to X \to \hat Y$ üçlüsü bir Markov zinciri oluşturur ve veri işleme eşitsizliği $I(Y; \hat Y) \leq I(Y; X)$ ya da eşdeğer olarak $H(Y \mid \hat Y) \geq H(Y \mid X)$ sonucunu verir. $\blacksquare$

<!--en:f278d399-->
İkinci adımdaki kalan $k-1$ etiket sayımının, $\hat Y$ tahmininin aynı etiket kümesi içinde değer almasına dayandığına dikkat edin. Sınıflandırıcının "çekimser" yanıtı vermesine izin verilirse $\log(k-1)$ yerini $\log k$ almalıdır ve verilen eşitsizlik bozulur: $X$'ten bağımsız yansız bir $Y$ biti ve her zaman çekimser kalan bir sınıflandırıcı için $P_e=1$ olur ve sol taraf $H_b(1)+\ln1=0$ değerine düşerek $H(Y\mid X)=\ln2$ değerinin altında kalır.

<!--en:9b230c79-->
En yalın durumda Fano sınırı tamdır. $\hat Y=X$ tahminiyle çevrilmiş bit için $P_e=0.1$ ve $k=2$ olduğundan sol taraf $H_b(0.1)+0.1\ln1=0.325$ değerini alır ve $H(Y\mid X)$ ile bire bir örtüşür.

<!--en:1b828271-->
Mimarisi veya eğitim yordamı ne olursa olsun hiçbir sınıflandırıcı Fano sınırını aşamaz. $1{,}000$ dengeli sınıf için $H(Y)=\ln1000=6.91$ nat olur; :eqref:`eq_mdl-fano` ifadesini $I(X;Y)$ için yeniden düzenlemek her hedef hata oranına ulaşmak için gereken asgari karşılıklı bilgiyi gösterir.

<!--en:a594b16d-->
$5\%$ hata oranına ulaşmak $6.91$ natlık etiket entropisinin en az $6.36$ natını (toplamın $92\%$ kadarını) gerektirir; zamanın yarısında yanılan bir sınıflandırıcı bile toplamın beşte ikisi olan $2.76$ nata ihtiyaç duyar.

<!--en:eee66f95-->
### Kayıp Belgesi

<!--en:44130fe4-->
Fano eşitsizliği bir sınıflandırma hata oranını karşılıklı bilgi üzerinde bir alt sınıra dönüştürür. Bir dil modeli ise kesin hata oranıyla değerlendirilmez; maksimum olabilirlikle eğitilen hemen her model gibi bunun yerine bir çapraz entropi kaybı raporlar. Bu kayıp da karşılıklı bilgi üzerinde bir alt sınır verir ve ispatı yalnızca üç satır sürer.

<!--en:e01c2f93-->
**Önerme (bir kayıp bilgiyi belgeler).** *$q(y\mid x)$, $P_{X,Y}$ altındaki çapraz entropi kaybı $L=\mathbb{E}[-\log q(Y\mid X)]$ olan ve girdi verildiğinde etiketi kestiren herhangi bir model olsun. Bu durumda,*

<!--en:00387ed3-->
*ve $k$ dengeli sınıf için $I(X;Y)\ge\log k-L$ sağlanır.*

<!--en:7d2fe50e-->
**İspat.** Tanım gereği $I(X;Y)=H(Y)-H(Y\mid X)$ olur. Her $x$ için $q(\cdot\mid x)$ dağılımının $p(\cdot\mid x)$ altındaki çapraz entropisi, $p(\cdot\mid x)$ gerçek koşullu entropisini $D_{\textrm{KL}}(p(\cdot\mid x)\,\|\,q(\cdot\mid x))\ge0$ kadar aşar (:numref:`sec_mdl-information_theory`). $x$ üzerinden ortalama almak $H(Y\mid X)\le L$ eşitsizliğini verir ve bunu $H(Y)$ değerinden çıkarmak ispatı tamamlar. $\blacksquare$

<!--en:407f8237-->
Ayrılmış test kaybı $L$'yi tahmin ettiğinden herhangi bir sınıflandırıcının veya dil modelinin test kaybı, girdisinin taşıdığı bilgi üzerinde doğrudan bir alt sınırı belgeler. Örneğin dengeli etiketler üzerinde test kaybı $0.3$ nat olan $10$ sınıflı bir sınıflandırıcı, girdisinin etiketin $2.30$ natlık bilgisinin en az $\ln10-0.3=2.0$ natını taşıdığını belgeler. Sınır, model kötü kalibre edilmiş veya yetersiz eğitilmiş olsa bile geçerlidir; daha zayıf bir model yalnızca daha küçük bir alt sınır belgeler. Bu sonuç, kod çözücü rolünde bir sınıflandırıcının yer aldığı :citet:`Barber.Agakov.2003` değişimsel sınırıdır ve :numref:`sec_mdl-mi-variational-bounds` bunu daha geniş bir karşılıklı bilgi tahmin edicileri ailesine dönüştürür.

<!--en:fddc9ba5-->
Bu belge ancak ve ancak $q(y\mid x)$ modeli gerçek $p(y\mid x)$ koşullu dağılımıyla eşleştiğinde sıkıdır. Çevrilmiş bit üzerinde $c$ güven düzeyiyle $\hat Y=X$ tahmininde bulunan bir modelin beklenen kaybı $L=-0.9\log c-0.1\log(1-c)$ olur; aşağıda bunu dört güven düzeyi boyunca hesaplıyoruz.

<!--en:b5bf877e-->
Yalnızca iyi kalibre edilmiş model ($c=0.9$) tam $0.368$ nat değerini belgeler. Aşırı güvenli bir model ($c=0.99$) hata yaptığı her seferde ağır bir ceza öder ve yalnızca $0.22$ nat belgelerken, düşük güvenli bir model ($c=0.6$) $0.14$ nat belgeler. Oysa dört modelin tamamı bire bir aynı kesin tahminleri yapar ve zamanın $10\%$ kadarında yanılır; bu nedenle yalnızca hata oranını gören Fano eşitsizliği dördü için de tam $0.368$ nat belgeler. Çapraz entropi kaybı tahmin edilen olasılıkları da görür ve kalibrasyon bozukluğunu cezalandırır. Her iki sonuç da aynı $H(Y\mid X)$ koşullu entropisini üstten sınırlar (Fano hata oranı üzerinden, kayıp belgesi ise kayıp üzerinden) ve her üst sınırı $I(X;Y)$ üzerinde bir alt sınıra çevirir. Üstelik bu iki sonuç göründüğünden de yakından ilişkilidir: Alıştırma :exref:`ex_mdl-mutual-information-certificate-and-fano`, Fano sınırının bizzat belirli bir modelin kayıp belgesi olduğunu ve ne zaman belirsiz olduğunu bilen iyi kalibre edilmiş bir sınıflandırıcının kesin olarak daha fazlasını belgeleyebildiğini gösterir.

<!--en:a19060e9-->
## İletişim ve Sıkıştırma

<!--en:dfe25c75-->
Shannon, yanıtları karşılıklı bilginin bir maksimumu ve bir minimumu çıkan iki kurucu mühendislik sorusu ortaya attı: gürültülü bir kanal güvenilir biçimde ne kadar bilgi taşıyabilir ve kayıplı bir sıkıştırıcı en az ne kadar bilgi tutmak zorundadır? Temsil öğrenmesine odaklanan okurlar ilk okumada kanal kapasitesini hızlıca geçebilir; buna karşılık hız-bozulma teorisi temel önemdedir, çünkü bu bölümün son kısmı doğrudan onun üzerine inşa edilir.

<!--en:0efd7e03-->
### Kanal Kapasitesi

<!--en:8a9e12e9-->
Her biti bağımsız olarak $\delta$ olasılıkla çeviren bir iletişim hattından ne kadar bilgi sağ çıkabilir? Belleksiz bir *kanal*, iletilen her sembol kanalın bir kullanımı sayılmak üzere her girdi sembolüne bağımsız olarak uygulanan bir $p(y\mid x)$ koşullu dağılımıyla tanımlanır. Çevrilmiş bit örneğimiz $X$ girdisi ve $Y$ çıktısıyla tam olarak böyle bir kanaldır. Kanal gürültüsü sabit olsa da gönderici $p(x)$ girdi dağılımını seçmekte özgürdür. Kanalın *kapasitesi*, tüm girdi dağılımı seçimleri üzerinden ulaşılabilecek en yüksek karşılıklı bilgidir ve kullanım başına nat cinsinden ölçülür:

<!--en:56bb54e2-->
Çoğunlukla sıfır gönderen bir verici, böyle bir girdi daha başlangıçta çok az entropi taşıdığı için kanalı eksik kullanır. Shannon'ın kanal kodlama teoremi bu niceliğe işlemsel anlamını kazandırır. Bir kodun *hızını* kanal kullanımı başına ilettiği mesaj natı sayısı olarak tanımlayan Shannon, uzun sembol bloklarını kodlayarak $C$'nin altındaki herhangi bir hızda istenildiği kadar küçük hata olasılığıyla güvenilir iletim yapılabileceğini, $C$'nin üzerindeki herhangi bir hızda ise güvenilir iletişimin olanaksız olduğunu gösterdi :cite:`Shannon.1948,Cover.Thomas.1999`. Bu teoremi ispatsız veriyoruz.

<!--en:6cbd7c60-->
*İkili simetrik kanal* olarak bilinen bit çevirme kanalında kapasiteyi hesaplamak tek bir satır sürer. $I(X;Y)=H(Y)-H(Y\mid X)$ yazalım. $p(y\mid x)$ tablosunun her satırı sıralama farkına kadar $(1-\delta,\delta)$ olduğundan girdi dağılımı ne olursa olsun $H(Y\mid X)=H_b(\delta)$ olur. Öte yandan $H(Y)\le\ln2$ olup eşitlik ancak ve ancak $Y$ tekdüze olduğunda sağlanır. $P(Y=1)=\delta+P(X=1)(1-2\delta)$ olduğundan $\delta\ne\tfrac12$ olduğu sürece çıktının tekdüze olması ancak ve ancak girdinin tekdüze olmasıyla mümkündür. Dolayısıyla,

<!--en:1625d486-->
değerine tekdüze girdiyle ulaşılır. $\delta=0.1$ noktasında bu formül (girdisi zaten tekdüze olan) çevrilmiş bitimizin $0.368$ natlık değerini yeniden verir; ardışık iki hat ($\delta=0.26$) için kapasite $0.120$ nata düşer. $\delta=\tfrac12$ olduğunda çıktı girdiden bağımsızdır ve kapasite sıfırlanır. $\delta=1$ noktasında ise her bitin ters çevrildiğini bilen bir alıcı biti yeniden çevirebileceği için kapasite tam $\ln2$ nat düzeyine geri döner: gürültü yalnızca alıcının öngöremediği ölçüde bilgiyi yok eder. Aşağıdaki kod önce $\delta=0.1$ kanalı için girdi dağılımını, ardından tekdüze girdi altında $\delta$ çevirme olasılığını tarar.

<!--en:fd72b7d0-->
Zamanın yalnızca $10\%$ kadarında $1$ gönderen bir girdinin sunabileceği yalnızca $H_b(0.1)=0.325$ nat vardır ve bunun $0.146$ natını, yani tekdüze girdinin başardığının beşte ikisini karşıya geçirebilir. :numref:`fig_mdl-it-capacity-rd` içindeki sol panel kapasiteyi $\delta$ parametresinin bir fonksiyonu olarak çizer. Sinir ağları da kendi kanallarını barındırır: seyreltme (dropout) bir özniteliği $\alpha$ olasılıkla siler ve aksi durumda olduğu gibi geçirir; Alıştırma :exref:`ex_mdl-information-theory-binary-channels` ikili bir özniteliğin bunun içinden en fazla $(1-\alpha)\ln2$ nat geçirebileceğini gösterir.

<!--en:f3270016-->
![Nat cinsinden Shannon'ın iki işlemsel eğrisi. Sol: çevrilmiş bit ($\delta=0.1$) ve ardışık iki çevirme ($\delta=0.26$) işaretlenmiş olarak ikili simetrik kanalın $C=\ln2-H_b(\delta)$ kapasitesi; $1/2$ olasılıkla çeviren bir kanal hiçbir şey taşımazken her zaman çeviren bir kanal tam $\ln2$ taşır. Sağ: varyansı $\sigma_X^2=1$ olan bir kaynak için Gauss hız-bozulma fonksiyonu; hız $D\to0$ iken ıraksar ve $D$ kaynak varyansına ulaştığında sıfıra iner.](../img/mdl-it-capacity-rd.svg)

<!--en:f485ea58-->
### Hız-Bozulma

<!--en:e0a42511-->
Kayıpsız sıkıştırma sembol başına $H(X)$ nat gerektirir (:numref:`sec_mdl-coding-compression`); bu da sürekli bir kaynak için tam kayıpsız bir kodun sonsuz sayıda nat gerektireceği anlamına gelir. Uygulamada genellikle yaklaşık bir yeniden yapılandırma yeterlidir: bir görüntü çözücü pikselleri hafifçe bozabilir ve öğrenilmiş bir temsil ilgisiz ayrıntıları bilerek atabilir. $\hat x$ çıktısının $x$ kaynağını ne kadar iyi yeniden yapılandırdığını puanlayan negatif olmayan bir $d(x,\hat x)\ge0$ *bozulma* ölçüsü seçtiğimizi ve en fazla $D$ ortalama bozulmaya izin verdiğimizi varsayalım. Örnek başına en az kaç nat gerekir? *Hız-bozulma fonksiyonu* bu soruyu, bir $p(\hat x\mid x)$ kodlayıcısının bozulma bütçesi içinde kalmak için koruması gereken en küçük karşılıklı bilgi olarak yanıtlar:

<!--en:7d71cff4-->
Daha sıkı bir bozulma bütçesi daha fazla bilgi gerektirir. Shannon'ın hız-bozulma teoremi, hızın artık bir kodun kaynak örneği başına harcadığı nat sayısını ölçmesiyle kanal kodlama teoreminin bir yansımasıdır: $R(D)$ üzerindeki herhangi bir hızda çalışan blok kodlar $D$ ortalama bozulmasına ulaşabilirken $R(D)$ altındaki hiçbir kod buna ulaşamaz :cite:`Shannon.1959`.

<!--en:ebfc90b1-->
Uygulamada kesin bozulma kısıtını bir ceza terimiyle değiştirerek bir $\lambda>0$ çarpanı için tüm kodlayıcılar üzerinden $I(X;\hat X)+\lambda\,\mathbb{E}[d(X,\hat X)]$ ifadesini en küçüklemek genellikle daha kolaydır. Her kodlayıcı bozulma-hız düzleminde $R(D)$ eğrisinin üzerinde veya üstünde bir noktaya karşılık gelir ve cezalı amaç fonksiyonu $-\lambda$ eğimli doğrular boyunca sabittir. $R(D)$ dışbükey olduğundan minimum, $-\lambda$ eğimli bir doğrunun eğriye alttan teğet olduğu noktada gerçekleşir: daha büyük $\lambda$, daha yüksek hız pahasına daha düşük bozulmayı seçer. :numref:`sec_mdl-information-bottleneck` içindeki bilgi darboğazı tam olarak bu Lagrange biçiminde kurulur.

<!--en:db6dcac7-->
**Önerme (Gauss hız-bozulma).** *Karesel hata $d(x,\hat x)=(x-\hat x)^2$ altında bir $X\sim\mathcal N(0,\sigma_X^2)$ kaynağı için,*

<!--en:32b03cfb-->
Bu formülü bozulma için tersine çevirmek $D=\sigma_X^2 e^{-2R}$ bağıntısını verir: hızdaki her ek bit ($\ln2$ nat) karesel hatayı dörtte birine indirir.

<!--en:babea475-->
**İspat.** Ana adım alt sınırdır ve :numref:`subsec_mdl-gaussian-max-entropy` içindeki tek bir olguya dayanır: varyansı $s^2$ olan tüm yoğunluklar arasında diferansiyel entropiyi, $s^2$ ile artan $\tfrac12\log(2\pi e s^2)$ değeriyle Gauss dağılımı en büyükler. $\mathbb{E}[(X-\hat X)^2]\le D$ koşulunu sağlayan herhangi bir kodlayıcı alalım. Bu durumda,

<!--en:3fa9d5f6-->
İkinci eşitlik, bilinen $\hat X$ değerini çıkarmanın koşullu yoğunluğu entropisini değiştirmeden yalnızca kaydırmasından kaynaklanır. İlk eşitsizlik koşullandırmanın entropiyi artıramayacağı olgusunu kullanır; ikincisi ise $X-\hat X$ yeniden yapılandırma hatasının varyansı en fazla $\mathbb{E}[(X-\hat X)^2]\le D$ olduğundan Gauss maksimum entropi sınırını uygular. $D\ge\sigma_X^2$ olduğunda hiçbir şey iletmeyen ve her zaman $0$ ortalamasını veren sabit bir kodlayıcı bütçeyi zaten karşılar; dolayısıyla $R(D)=0$ olur.

<!--en:54a2851c-->
Geriye $D<\sigma_X^2$ için bu sınıra ulaşan bir kodlayıcı kurmak kalır. $\sigma_X^2=1$ alalım ve bağımsız Gauss gürültüsü ekleyelim: $\epsilon\sim\mathcal N(0,1)$ ve $\sigma>0$ olmak üzere $Z=X+\sigma\epsilon$. Bu durumda $\textrm{Cov}(X,Z)=1$ ve $\textrm{Var}(Z)=1+\sigma^2$ olur; buradan karesel korelasyon $\rho_{XZ}^2=1/(1+\sigma^2)$ bulunur. :eqref:`eq_mdl-gaussian_mi` ifadesini uygulamak bu kodlayıcının koruduğu karşılıklı bilgiyi verir:

<!--en:930c035d-->
Şimdi $X$'i, eğimi $\textrm{Cov}(X,Z)/\textrm{Var}(Z)$ olan ve $X$'in $Z$ üzerindeki optimal doğrusal regresyonuna karşılık gelen koşullu ortalama $\hat X=\mathbb{E}[X\mid Z]=Z/(1+\sigma^2)$ ile yeniden yapılandıralım. Bunun ortalama karesel hatası $D=1-1/(1+\sigma^2)=\sigma^2/(1+\sigma^2)$ koşullu varyansıdır ve $\sigma$ değiştikçe tüm $(0,1)$ aralığını tarar. $\hat X$, $Z$'nin tersinir bir yeniden ölçeklemesi olduğundan $I(X;\hat X)=\tfrac12\log(1+\sigma^{-2})=\tfrac12\log(1/D)$ elde edilir. Genel bir $\sigma_X^2$ varyansı için $X$ ve $\hat X$ değişkenlerini yeniden ölçeklemek yeterlidir. $\blacksquare$

<!--en:b7a7aa6a-->
Bu ispatta kullanılan kodlayıcı, yani bağımsız Gauss gürültüsüyle bozulmuş bir sinyal, sinyal-gürültü oranı $\sigma^{-2}$ olan bir *Gauss kanalı* olarak bilinir ve :eqref:`eq_mdl-gaussian-channel` onun kapasitesidir (Alıştırma :exref:`ex_mdl-mutual-information-gaussian-channel`). Bir difüzyon modelinin (:numref:`chap_diffusion`) ileri gürültü ekleme süreci tam olarak böyle bir kanaldır: veri dağılımı ne olursa olsun $s$ sinyal-gürültü oranına kadar gürültü eklenmiş bir koordinat, temiz değeri hakkında en fazla $\tfrac12\log(1+s)$ nat bilgi taşır. Aşağıdaki kod bu kodlayıcıyı $\sigma^2=1/9$, $1$ ve $3$ ($D=0.1$, $0.5$ ve $0.75$ değerlerine karşılık gelir) düzeylerinde bir milyon örnek üzerinde simüle eder ve karesel hatasını doğrular.

<!--en:e0c725cf-->
Deneysel karesel hatalar binde birkaç fark içinde $D$ ile örtüşür: $D=0.1$ bozulması örnek başına $1.15$ nat, $D=0.5$ bozulması $0.35$ nat (yarım bit) ve $D=0.75$ bozulması $0.14$ nat gerektirir.

<!--en:5defefa6-->
Bu gürültülü kodlayıcının $R(D)$ değerine henüz gerçek bir dosya boyutu olarak değil bir karşılıklı bilgi olarak ulaştığını unutmayın. Pratik bir kod örnekleri ayrık bit dizgilerine göndermelidir ve hız-bozulma eğrisine ancak uzun örnek bloklarını birlikte kodlayarak yaklaşır. Her seferinde tek bir örneği nicemleyen herhangi bir skaler kod kesin olarak eğrinin üzerinde kalır. En yalın örnek yalnızca $X$'in işaretini tutar: $\ln2=0.693$ nat harcar ve $\pm\sqrt{2/\pi}$ ($|X|$ ortalaması) değerini yeniden yapılandırarak $1-2/\pi=0.363$ karesel hatasına yol açar; oysa hız-bozulma eğrisi bu bozulma için yalnızca $0.506$ nat ister.

<!--en:2bc2a9e3-->
:numref:`fig_mdl-it-capacity-rd` içindeki sağ panel eğrinin tamamını gösterir. $D\to0$ iken gereken hız sınırsızca tırmanır (sürekli bir değişkenin tam kopyasındaki sonsuz bilgiyi yansıtır) ve $D$ değeri $\sigma_X^2$ düzeyine ulaştığında $0$'a düşer. $D=0$ yakınındaki bu dik tırmanış, modern görüntü üreticilerinin görüntüleri modellemeden önce neden sıkıştırdığını açıklar: neredeyse algılanamayan en ince piksel ayrıntıları bitlerin büyük çoğunluğunu tüketir; bu yüzden :numref:`sec_diffusion-latent` bunları bir otokodlayıcıya devreder.

<!--en:e756e257-->
## Bilgi Darboğazı

<!--en:2a9ea7e5-->
İyi bir temsil, etiketi kestiren bilgiyi tutmalı ve gerisini atmalıdır. Veri işleme eşitsizliği bize bilgi atmanın Bayes açısından optimal kestiriciyi hiçbir zaman iyileştiremeyeceğini söylediğinden, ilk bakışta herhangi bir şeyi atmak verimsiz görünebilir. Ne var ki uygulamada ilgisiz ayrıntıların gerçek bir maliyeti vardır. Bir köpek fotoğrafı aynı zamanda aydınlatmayı, çimleri ve köpeğin kadrajın neresinde durduğunu da kodlar. Tüm bu incelikleri saklamak fazladan nat harcar ve sonlu sayıda görüntü üzerinde eğitilen bir sınıflandırıcı bunları kolayca etiketin gerçek ipuçları sanabilir. Bilgi darboğazı bu ödünleşimi iki karşılıklı bilgi kullanarak biçimselleştirir: bozulmayı bizzat etiketin tanımladığı bir hız-bozulma problemidir.

<!--en:d301883b-->
### Darboğaz Amacı

<!--en:edcfbabd-->
$Z$, stokastik bir $p(z\mid x)$ kodlayıcısının ürettiği bir $X$ girdisinin temsili ve $Y$ hedef etiket olsun. Deterministik bir gönderim tipik olarak $I(X;Z)=\infty$ vereceğinden (:numref:`subsec_mdl-mi-gaussian`), $Z$ sürekli olduğunda kodlayıcı stokastik olmak zorundadır. *Bilgi darboğazı* :cite:`Tishby.Pereira.Bialek.1999`, $Y$ hakkında olabildiğince çok bilgiyi korurken $X$ hakkında olabildiğince az bilgi tutan bir $Z$ temsili arar:

<!--en:0b1b220c-->
Burada $I(X;Z)$ hızı, yani temsilin girdi hakkında ne kadar bilgi tuttuğunu ölçerken, $\beta>0$ ile ağırlıklandırılan $I(Y;Z)$ ise etiket hakkında tuttuğu bilgidir. Kodlayıcı yalnızca $X$'i gördüğünden değişkenler bir $Y\to X\to Z$ Markov zinciri oluşturur ve veri işleme eşitsizliği $I(Y; Z) \leq \min\{I(X; Y),\, I(X; Z)\}$ kısıtını koyar. Bir temsil etiket hakkında hiçbir zaman girdiden fazlasını bilemez ve girdi bilgisini tutmadan da iyi kestirim yapamaz.

<!--en:634e091e-->
$\beta$ çarpanı bu ödünleşimi yönetir ve iki uç durumu anlamak kolaydır. $\beta\le1$ olduğu her durumda hiçbir şey tutmamak optimaldir: yukarıdaki eşitsizlik uyarınca $I(X;Z)-\beta I(Y;Z)\ge(1-\beta)\,I(X;Z)\ge0$ olur ve $X$'i tamamen yok sayan sabit bir kodlayıcı $I(X;Z)=I(Y;Z)=0$ değerine ulaşır. Sabit kodlayıcı optimal olduğunda darboğazın *çöktüğünü* söyleriz. Tersine $\beta$ büyüdükçe etiket terimi baskın çıkar ve kodlayıcı $Y$'yi kestirmeye yardımcı olan her şeyi korur. Bu limitte $I(Y;Z)$ değeri $I(X;Y)$ tavanına yaklaşır ve temsil bir *minimal yeterli istatistiğe*, yani $Y$'yi hâlâ bizzat $X$ kadar iyi kestirebilen en kaba $X$ özetine yaklaşır. Elbette her sinir ağında olduğu gibi kodlayıcı parametrik bir aileyle kısıtlandığında bu tavanın gerisinde kalabilir.

<!--en:b183f06e-->
**Önerme (bir hız-bozulma problemi olarak darboğaz).** *$Y\to X\to Z$ bir Markov zinciri ise,*

<!--en:7ed4580c-->
**İspat.** $I(Y;X,Z)$ ifadesini zincir kuralıyla her iki sırayla açalım: $I(Y;Z)+I(Y;X\mid Z)=I(Y;X)+I(Y;Z\mid X)$. Markov özelliği $I(Y;Z\mid X)=0$ verir. Kalan koşullu karşılıklı bilgiyi KL biçiminde yazmak $I(Y;X\mid Z)=\mathbb{E}_{(x,z)}\big[D_{\textrm{KL}}(p(y\mid x,z)\,\|\,p(y\mid z))\big]$ ifadesini verir ve Markov özelliği $p(y\mid x,z)$ yoğunluğunu $p(y\mid x)$ biçimine sadeleştirir. $\blacksquare$

<!--en:0870d5ca-->
:eqref:`eq_mdl-ib-as-rd` ifadesini amaç fonksiyonunda yerine koymak, $d(x,z)=D_{\textrm{KL}}(p(y\mid x)\,\|\,p(y\mid z))$ bozulmasıyla :eqref:`eq_mdl-ib_lagrangian` ifadesini $I(X;Z)+\beta\,\mathbb{E}[d(X,Z)]-\beta I(X;Y)$ biçimine dönüştürür. Son $\beta I(X;Y)$ terimi kodlayıcıya bağlı olmadığından bilgi darboğazı tam olarak bir hız-bozulma probleminin Lagrange biçimidir. Bir tasarımcıdan elle bir bozulma metriği kurmasını istemek yerine etiket bu metriği kendiliğinden sağlar: bir $z$ kodu, $Y$'yi tıpkı $x$ kadar doğru kestirdiği sürece $x$'in sadık bir temsilidir. Bununla birlikte olağan hız-bozulmadan farklı olarak bu bozulma $p(y\mid z)$ üzerinden bizzat kodlayıcıya bağlıdır ve optimizasyonu önemli ölçüde zorlaştırır.

<!--en:208ec15c-->
### Gauss Bilgi Darboğazı

<!--en:246ec7e3-->
Özel bir düzenekte bilgi darboğazındaki her nicelik kapalı biçimde çözülebilir :cite:`Chechik.Globerson.Tishby.ea.2005`. $(X, Y)$ olarak $I(X; Y) = 0.830$ nat olan $\rho = 0.9$ düzeyindeki Gauss çiftimizi alalım ve :numref:`subsec_mdl-rate-distortion` içindeki toplamsal gürültülü kodlayıcıyı kullanalım:

<!--en:65f444da-->
bu kodlayıcı yalnızca $\sigma$ gürültü ölçeğiyle parametrelenir. $I(X;Z)$ hızı zaten :eqref:`eq_mdl-gaussian-channel` ile verilmiştir. Etiket için $\textrm{Cov}(Y,Z)=\textrm{Cov}(Y,X)=\rho$ ve $\textrm{Var}(Z)=1+\sigma^2$ olduğundan $\rho_{YZ}^2=\rho^2/(1+\sigma^2)$ bulunur. :eqref:`eq_mdl-gaussian_mi` ifadesini uygulamak her iki karşılıklı bilgiyi de verir:

<!--en:0e917b0d-->
$\sigma$ değeri $\infty$ düzeyinden $0$'a azaldıkça temsil, $X$ hakkında hiçbir şey bilmemekten $X$'i tam olarak bilmeye doğru düzgün biçimde ilerler ve etiket bilgisi $0$'dan $0.830$ natlık veri işleme tavanına yükselir.

<!--en:0e17b955-->
Bu ödünleşimi doğrudan görselleştirmek amacıyla ($R$ harfini $R(D)$ hız-bozulma fonksiyonuna ayırarak) hız için $u=I(X;Z)$ yazalım. :eqref:`eq_mdl-gaussian-ib-info` ifadesinin tersini almak $\sigma^{-2}=e^{2u}-1$ ve buradan $1/(1+\sigma^2)=1-e^{-2u}$ verir; böylece etiket bilgisi doğrudan hızın bir fonksiyonu olarak ifade edilir:

<!--en:dec7cfba-->
Türev, $u=0$ noktasındaki $\rho^2$ değerinden $0$'a doğru monoton olarak azalır; dolayısıyla eğri kesin içbükeydir. Orijinden $\rho^2=0.81$ eğimiyle ayrılan eğride girdi bilgisinin ilk natı en fazla $0.81$ nat etiket bilgisi satın alır ve $I(Y;Z)$ değeri $I(X;Y)$ düzeyine yaklaştıkça sonraki her nat azalan getiri sağlar. :citet:`Chechik.Globerson.Tishby.ea.2005`, bir Gauss çifti için doğrusal veya doğrusal olmayan hiçbir kodlayıcının bu eğriyi aşamayacağını ispatlayarak bunun tam optimal sınır olduğunu gösterdi; bu sonucu ispatsız kullanıyoruz. Seçilen herhangi bir $\beta$ için Lagrange fonksiyonunu en küçükleyen çözüm bu sınır üzerinde tek bir *çalışma noktası* seçer.

<!--en:4390507e-->
**Önerme (çalışma noktası ve çökme).** *$\rho^2<1$ koşulunu sağlayan Gauss darboğazında $u-\beta\,I(Y;Z)$ Lagrange fonksiyonu $u$ cinsinden dışbükeydir ve $u=0$ noktasındaki türevi $1-\beta\rho^2$ değerindedir. $\beta\le1/\rho^2$ için minimumu sabit kodlayıcı olan $u=0$ noktasıdır. $\beta>1/\rho^2$ için en küçükleyici nokta ve onun etiket bilgisi şöyledir:*

<!--en:bb9b312d-->
**İspat.** $I(Y;Z)$, $u$ cinsinden içbükey olduğundan $u-\beta I(Y;Z)$ Lagrange fonksiyonu dışbükeydir ve türevi $1-\beta\rho^2/(\rho^2+(1-\rho^2)e^{2u})$ olur. $u=0$ noktasında bu türev $1-\beta\rho^2$ değerine eşittir. $\beta\rho^2\le1$ olduğu her durumda türev $u=0$ noktasında negatif değildir ve kesin artandır; dolayısıyla $u\ge0$ üzerindeki minimum $u=0$ noktasında gerçekleşir. Aksi durumda türevi sıfıra eşitlemek $\rho^2+(1-\rho^2)e^{2u}=\beta\rho^2$ veya $e^{2u}=\rho^2(\beta-1)/(1-\rho^2)$ verir. $\rho^2e^{-2u}=(1-\rho^2)/(\beta-1)$ bağıntısını $I(Y;Z)=-\tfrac12\log(1-\rho^2+\rho^2e^{-2u})$ içinde yerine koymak ikinci ifadeyi verir. $\blacksquare$

<!--en:1ba7e94f-->
Daha önce genel veri işleme argümanı $\beta\le1$ için çökmeyi garanti etmişti. $\rho=0.9$ düzeyindeki Gauss çiftinde ise çökme gerçekte $\beta\le1/\rho^2=1.235$ değerine kadar uzanır. Sınırın eğimi başlangıçtaki $\rho^2$ değerini hiçbir zaman aşmadığından bu eşiğin altında hızdaki her nat amaç fonksiyonuna $1$ eklerken onu en fazla $\beta\rho^2\le1$ kadar azaltır. Eşiğin üzerinde $\beta$ değerini artırmak çalışma noktasını sınır boyunca tavana doğru yukarı kaydırır: $\beta=2$ seçimi $u^*=\tfrac12\ln(0.81/0.19)=0.725$ nat hız ve $0.484$ nat etiket bilgisi verirken $\beta=16$ seçimi $2.079$ ve $0.798$ nata ulaşır. :numref:`fig_mdl-ib-tradeoff`, yatay eksende $I(X;Z)$ hızı ve dikey eksende $I(Y;Z)$ etiket bilgisi yer almak üzere bu sınırı ve çalışma noktalarını *bilgi düzleminde* çizer.

<!--en:1dd2c63d-->
![$\rho = 0.9$ ile Gauss darboğazının bilgi düzlemi. İçbükey sınır her $I(X;Z)$ hızında ulaşılabilecek en büyük $I(Y;Z)$ değerini izler; üzerindeki taralı bölge erişilemezdir ve kesikli tavan $I(X;Y) = -\tfrac{1}{2}\log(1-\rho^2) \approx 0.830$ natlık veri işleme sınırıdır. Sınır orijinden $\rho^2$ eğimiyle ayrılır ve çarpan eğimin $1/\beta$ değerine eşit olduğu noktayı seçer; $\beta\le1/\rho^2\approx1.23$ için bu nokta orijine çöker.](../img/mdl-it-ib-tradeoff.svg)

<!--en:f205f04a-->
Bu denli keskin bir faz geçişini sayısal olarak doğrulamaya değer: önerme, optimal kodlayıcının $\beta=1.2$ değerinde hiçbir bilgi tutmazken $\beta=1.25$ değerinde bilgi koruduğunu öngörür. Aşağıda kapalı biçimli çözüme başvurmaksızın Lagrange fonksiyonunu $4{,}001$ gürültü ölçeğinden oluşan bir ızgara üzerinde doğrudan en küçüklüyoruz.

<!--en:2d026be7-->
Izgara araması ile kapalı biçimli çözüm bir natın binde biri hassasiyetle uyuşarak çökme eşiğini tam önermenin öngördüğü yerde doğrular: $\beta=1.2$ düzeyinde sabit kodlayıcı optimal iken $\beta=1.25$ düzeyine gelindiğinde kodlayıcı şimdiden $0.032$ nat bilgi tutar. $\sigma$ gürültü ölçekli bire bir aynı kodlayıcının $D=\sigma^2/(1+\sigma^2)$ noktasında karesel hata için $R(D)$ hız-bozulma eğrisine de ulaştığına dikkat edin. Hız-bozulma kodlayıcıyı $X$'i ne kadar iyi yeniden yapılandırdığına göre değerlendirirken bilgi darboğazı $Y$'yi ne kadar iyi kestirdiğine göre değerlendirir.

<!--en:d8c7a5d0-->
### Değişimsel Bilgi Darboğazı

<!--en:0bfdcea0-->
Bir Gauss çifti için darboğaz amacındaki her iki karşılıklı bilgiyi de analitik olarak hesaplayabilmiştik. Gerçek verilerde ise gerçek bileşik dağılım bilinmediğinden ikisini de hesaplayamayız: gözlemlediğimiz tek şey, seçtiğimiz bir $p(z\mid x)$ kodlayıcısıyla eşleştirilmiş $(x,y)$ örnekleridir. *Değişimsel bilgi darboğazı* :cite:`Alemi.Fischer.Dillon.ea.2017`, her karşılıklı bilgiyi örneklemlerden tahmin edilebilen hesaplanabilir bir sınırla değiştirerek amacı eğitilebilir kılar.

<!--en:c3497264-->
Etiket terimi için gerekli sınıra zaten sahibiz. Çapraz entropi kaybı $L_Z=\mathbb{E}[-\log q(Y\mid Z)]$ olan bir $q(y\mid z)$ kod çözücüsü (temsilden etiketi kestiren bir sınıflandırıcı) tanımlayalım. :eqref:`eq_mdl-info-certificate` kayıp belgesini $(Z,Y)$ çiftine uygulamak doğrudan $I(Y;Z)\ge H(Y)-L_Z$ sınırını verir.

<!--en:48219d90-->
$I(X;Z)$ hızını *en küçüklemek* istediğimizden bunun için bir üst sınıra ihtiyaç duyarız. Hızı :eqref:`eq_mdl-mi-conditional-form` içindeki koşullu biçimde, yani $I(X;Z)=\mathbb{E}_x\big[D_{\textrm{KL}}(p(z\mid x)\,\|\,p(z))\big]$ olarak yazalım. $p(z\mid x)$ kodlayıcısı bilinse de bilinmeyen veri dağılımı üzerinden $p(z\mid x)$ ortalamasını alan toplulaştırılmış $p(z)$ marjinali bilinmez. $p(z)$ yerine standart normal dağılım gibi kendi seçtiğimiz sabit herhangi bir $r(z)$ önsel yoğunluğunu koyalım. $\log\frac{p(z\mid x)}{r(z)}=\log\frac{p(z\mid x)}{p(z)}+\log\frac{p(z)}{r(z)}$ özdeşliğini kullanıp $x$ ve $z$ üzerinden beklenti almak şunu verir:

<!--en:3b2c638d-->
Seçtiğimiz $r$ önseli ile gerçek $p(z)$ marjinali arasındaki herhangi bir uyumsuzluk hız sınırını yalnızca şişirebilir; Alıştırma :exref:`ex_mdl-mutual-information-vae-rate` bir Gauss kodlayıcısı için bu farkı açıkça hesaplar. Her iki sınırı birleştirmek, :eqref:`eq_mdl-vib-rate-bound` ifadesinin sol tarafındaki KL terimi ile $\beta L_Z$ toplamının :eqref:`eq_mdl-ib_lagrangian` darboğaz amacını $\beta H(Y)$ sabitine kadar üstten sınırladığını gösterir. Her iki terim de eğitim örnekleri üzerindeki yalın beklentiler olduğundan bir sinir ağı stokastik gradyan inişiyle bu sınırı doğrudan en küçükleyebilir.

<!--en:17f259a8-->
Bir değişimsel otokodlayıcı eğitmiş olan herkes :eqref:`eq_mdl-vib-rate-bound` ifadesinin sol tarafını hemen tanıyacaktır. Değişimsel bir otokodlayıcı (:numref:`sec_diffusion-latent`), girdinin kendi etiketi olarak görev yaptığı bire bir aynı yapıdır: bir $p(z\mid x)$ kodlayıcısı, sabit bir $r(z)$ önseli ve ayrı bir sınıf etiketi kestirmek yerine $z$'den $x$'i yeniden yapılandıran bir kod çözücü. Eğitim kaybı, yeniden yapılandırma hatası artı ağırlıklı bir KL cezasıdır. Bizim merceğimizden bakıldığında bu KL cezası hız üzerinde bir üst sınırdır ve gizil kodun girdi hakkında kaç nat saklayabileceğini sınırlarken yeniden yapılandırma hatası bozulma rolünü üstlenir. Yalnızca ödünleşim ağırlığının konumu farklıdır: :eqref:`eq_mdl-ib_lagrangian` korunan bilgiyi $\beta$ ile çarparken değişimsel otokodlayıcı ağırlığını KL hız terimine koyar; dolayısıyla oradaki büyük bir KL ağırlığı buradaki küçük bir $\beta$ değerine karşılık gelir.

<!--en:951b1d19-->
Kod çözücünün çapraz entropi kaybı ve bir önsele olan KL ıraksaması, bu bölümde yalnızca örneklemlerden hesaplanabilen yegâne niceliklerdir; biri bir karşılıklı bilgi üzerinde alt sınır, diğeri ise başka bir karşılıklı bilgi üzerinde üst sınır verir. Hesapladığımız diğer her sayı, gerçek görüntüler veya metinler için hiçbir zaman elimizde bulunmayan bileşik dağılımın bilinmesine dayanıyordu. :numref:`sec_mdl-mi-estimation` içinde karşılıklı bilgi hakkında yalnızca örneklemlerden ne kadar tahmin yapılabileceğini soruyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:4fd3ebe5-->
Karşılıklı bilgi, bir bileşik dağılım ile marjinallerinin çarpımı arasındaki KL ıraksamasıdır: $I(X;Y)=D_{\textrm{KL}}(P_{X,Y}\,\|\,P_X\otimes P_Y)$; ancak ve ancak $X$ ile $Y$ bağımsız olduğunda sıfırlanır ve değişkenlerden herhangi birinin tersinir yeniden parametrelemesi altında değişmezdir. Doğrusal korelasyonun aksine doğrusal olmayan bağımlılığı yakalar; korelasyonları sıfır olduğu halde $X$ ve $Y=X^2+0.3\epsilon$ çiftine $1.14$ nat atar. Veri işleme eşitsizliği gereği ardışık işleme yeni bilgi yaratamaz; ancak sinir ağı katmanları mevcut bilgiyi bir sınıflandırıcının daha kolay okuyabileceği biçimde yeniden düzenleyebilir. Fano eşitsizliği hedeflenen herhangi bir hata oranını karşılıklı bilgi üzerinde bir asgari gereksinime çevirir ve herhangi bir olasılıksal modelin $L$ çapraz entropi kaybı $I(X;Y)\ge H(Y)-L$ sınırını belgeler. Shannon'ın kanal kapasitesi ve hız-bozulma fonksiyonu, karşılıklı bilginin girdiler üzerindeki maksimumu ve kayıplı kodlayıcılar üzerindeki minimumu olarak ortaya çıkar. Son olarak $\min I(X;Z)-\beta I(Y;Z)$ bilgi darboğazı, temsil öğrenmesini bozulmasını etiketin sağladığı bir hız-bozulma problemi olarak kurgular: bir Gauss çiftinde $\beta$ değeri $1/\rho^2$ eşiğini aşana dek çöker ve değişimsel biçiminde hız cezası, değişimsel bir otokodlayıcının tanıdık KL düzenlileştiricisine dönüşür.

<!--en:2294243a-->
## Alıştırmalar

<!--en:b9514c15-->
1. [code] **Nadir çiftler ve PMI.** Noktasal karşılıklı bilgi :eqref:`eq_mdl-pmi_def`, birlikte görülme sayımlarını iki sözcüğün sıklıklarına göre düzeltir (:numref:`subsec_mdl-pmi`).
    1. $\textrm{pmi}(x, y) \leq \min\{-\log p_X(x), -\log p_Y(y)\}$ olduğunu gösterin. Bu iki sınırdan her birine ne zaman ulaşılır?
    1. `counts` tablosunu yalnızca "sri lanka" ikilisinde $2$ sayımıyla geçen dördüncü bir ilk sözcük *sri* ve dördüncü bir ikinci sözcük *lanka* ile genişletin. "new york", "machine learning", "the day" ve "sri lanka" için pmi değerlerini yeniden hesaplayın ve aynı işlemi $1$ sayımıyla tekrarlayın. Sıfır sayımları $\textrm{pmi} = -\infty$ vererek `(p * pmi).sum()` ifadesinin `nan` döndürmesine yol açar; bu nedenle `mutual_information` fonksiyonunun yaptığı gibi toplamları sıfır olmayan hücrelerle sınırlandırın.
    1. "new york" ve "sri lanka" çiftlerinin $I(X;Y)$ değerine yaptığı $p_{X,Y}(x, y)\,\textrm{pmi}(x, y)$ katkılarını karşılaştırın. Ardından her sayıma $1$ ekleyip her iki pmi değerini yeniden hesaplayın. Eşdizimlilikleri sıralamak için bu puanlardan hangisini kullanırdınız ve neden?
   :exlabel:`ex_mdl-mutual-information-rare-pairs`

<!--en:967370ca-->
1. **Bilgi ve kullanılabilir bilgi.** Bir $Y$ etiketi yansız bir bittir. $Y = 0$ verildiğinde $X \in \mathbb{R}^2$ girdisi $1$ yarıçaplı çember üzerinde, $Y = 1$ verildiğinde ise $2$ yarıçaplı çember üzerinde tekdüze dağılır. Bir temsil $Z = \|X\|^2$ değerini hesaplar.
    1. $x \mapsto \|x\|^2$ gönderimi tersinir olmadığı halde $I(Y;Z) = I(Y;X) = \ln 2$ olduğunu gösterin. :numref:`subsec_mdl-dpi` içindeki veri işleme eşitsizliğinin hangi eşitlik koşulu burada sağlanır?
    1. Hiçbir doğrusal $\hat y = \mathbf{1}(\mathbf{w}^\top \mathbf{x} + b > 0)$ sınıflandırıcısının her girdiyi doğru sınıflandıramadığını, buna karşılık $Z$ üzerindeki bir eşiğin bunu başardığını gösterin.
    1. Bir ağın katmanları $X \to Z_1 \to Z_2 \to \cdots$ biçiminde bir Markov zinciri oluşturur. $Z_\ell$ temsilini okuyan herhangi bir türden en iyi sınıflandırıcının hatasının $\ell$ büyüdükçe düşemeyeceğini gösterin. Yine de $Z_\ell$ üzerine uydurulan doğrusal bir sınıflandırıcının doğruluğu çoğu zaman $\ell$ ile yükselir. Burada neden bir çelişki yoktur?
    1. :citet:`Xu.Zhao.Song.ea.2020`, $q(y \mid x)$ kestiricilerinden oluşan bir $\mathcal{V}$ ailesinin çıkarabildiği bilgiyi ölçer. $H_{\mathcal{V}}(Y \mid X) = \inf_{q \in \mathcal{V}} \mathbb{E}[-\log q(Y \mid X)]$ ve $H_{\mathcal{V}}(Y)$ ise $\mathcal{V}$ içindeki girdisini yok sayan kestiriciler üzerindeki aynı infimum olsun. *Kullanılabilir bilgi* şöyledir:

       $$I_{\mathcal{V}}(X \to Y) = H_{\mathcal{V}}(Y) - H_{\mathcal{V}}(Y \mid X).$$

       $\mathcal{V}$, verilen girdi üzerindeki lojistik regresyon olsun. $I_{\mathcal{V}}(X \to Y) = 0$ ve $I_{\mathcal{V}}(Z \to Y) = \ln 2$ olduğunu gösterin. $X$ için beklenen lojistik kaybın $(\mathbf{w}, b)$ cinsinden dışbükey olmasını ve $\mathbf{w}$ döndürüldüğünde değişmemesini kullanın. :numref:`subsec_mdl-dpi` içindeki hangi eşitsizliği $I_{\mathcal{V}}$ ihlal eder?
   :exlabel:`ex_mdl-mutual-information-usable-information`

<!--en:d6f095fe-->
1. **Sinerji ve Venn şeması.** $X$ ve $Y$ bağımsız yansız bitler ve $Z = X \oplus Y$ bunların dışlayıcı veya işlemi olsun; metin bu üçlü için $I(X;Y) = 0$ ve $I(X;Y \mid Z) = \ln 2$ hesaplamıştı.
    1. $X \to Z \to Y$, $X \to Y \to Z$ ve $Y \to X \to Z$ Markov zincirlerinden hangileri geçerlidir? Dolayısıyla veri işleme eşitsizliği bu üçlü hakkında ne söyler?
    1. :numref:`fig_mdl-mi-overlap` çiziminin üç değişkenli bir sürümünde her üç diske ortak olan alan, $I(X;Y;Z) = I(X;Y) - I(X;Y \mid Z)$ *etkileşim bilgisi* olurdu. $I(X;Y;Z) = H(X) + H(Y) + H(Z) - H(X,Y) - H(X,Z) - H(Y,Z) + H(X,Y,Z)$ olduğunu ispatlayın ve buradan $I(X;Y;Z)$ niceliğinin üç argümanında simetrik olduğu sonucuna varın.
    1. (a) şıkkındaki üçlü ve tek bir yansız bitin $X = Y = Z$ biçimindeki üç kopyası için $I(X;Y;Z)$ değerini hesaplayın. Bu iki değer entropilerin üç diskli şeması açısından ne anlama gelir?

   *Thomas M. Cover ve Joy A. Thomas, [Elements of Information Theory, 2nd ed.](https://www.wiley.com/en-us/Elements+of+Information+Theory%2C+2nd+Edition-p-9780471241959), Alıştırma 2.25 ve David J. C. MacKay, [Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/itprnn/book.pdf), Alıştırma 8.8 kaynaklarından uyarlanmıştır.*
   :exlabel:`ex_mdl-mutual-information-synergy-conditioning-can-create`

<!--en:da4042cd-->
1. [code] **$f$-ıraksamalarından veri işleme.** Bir girdiyi rastgele bir çıktıya gönderen herhangi bir $\kappa$ kanalı ve girdinin herhangi iki $P$ ile $Q$ dağılımı için çıktı dağılımları her $f$-ıraksamasında $D_f(P\kappa\,\|\,Q\kappa)\le D_f(P\,\|\,Q)$ eşitsizliğini sağlar (:numref:`subsec_mdl-f-div-data-processing`). KL ıraksaması ve $\chi^2(P\|Q)=\sum_x p(x)^2/q(x)-1$ bunlardan ikisidir.
    1. $X\to Y\to Z$ bir Markov zinciri olsun. $P=P_{X,Y}$, $Q=P_X\otimes P_Y$ ve $(x,y)$ çiftini $z\sim p(z\mid y)$ ile $(x,z)$ çiftine gönderen $\kappa$ kanalını alın. $P\kappa=P_{X,Z}$ ve $Q\kappa=P_X\otimes P_Z$ olduğunu gösterin ve buradan $I(X;Z)\le I(X;Y)$ sonucuna varın.
    1. Bu yol, bölümdeki veri işleme önermesinin hangi parçasını vermez?
    1. $0.1$ ve $0.2$ olasılıklı ardışık iki çevirme için ikinci çevirmeden önce ve sonra her ortak tablonun kendi marjinallerinin çarpımına olan KL ıraksamasını ve $\chi^2$ ıraksamasını hesaplayın.
    1. $\delta$ olasılıklı çevirme kanalından geçen yansız bir girdi için $\chi^2(P_{X,Y}\,\|\,P_X\otimes P_Y)=(1-2\delta)^2$ olduğunu gösterin ve (c) şıkkındaki sayılarınızı doğrulayın. $\delta'$ olasılıklı ek bir çevirmenin bu ıraksamayı $(1-2\delta')^2$ çarpanıyla, burada $0.36$ ile çarptığı sonucuna varın. (c) şıkkındaki $I(X;Z)/I(X;Y)$ oranı da aynı çarpan mıdır?
   :exlabel:`ex_mdl-mutual-information-dpi-from-f-divergence`

<!--en:6c786c14-->
1. **Fano ve bir karşıt sınır.** ● Fano eşitsizliği :eqref:`eq_mdl-fano`, $k$ değerli bir $Y$ etiketinin herhangi bir $\hat Y = g(X)$ tahmininin hatasını alttan sınırlar.
    1. $\hat Y(x) = \arg\max_y p(y \mid x)$ en olası etiket olsun. Hatasının $P_e \leq 1 - e^{-H(Y \mid X)}$ koşulunu sağladığını gösterin. $\max_y p(y \mid x)$ değerini $\sum_y p(y \mid x)^2=\mathbb{E}[p(Y\mid X)\mid X=x]$ ile alttan sınırlayın, ardından $\mathbb{E}[p(Y\mid X)]=\mathbb{E}\big[e^{\log p(Y\mid X)}\big]$ ifadesine bir kez Jensen eşitsizliğini uygulayın.
    1. Bir $X$ gözlemi dengeli ve $10{,}000$ sınıflı bir $Y$ etiketi hakkında $I(X;Y) = 9$ nat bilgi taşıyor. En iyi sınıflandırıcının hatasını bir aralığa sıkıştırmak için :eqref:`eq_mdl-fano` ifadesini ve (a) şıkkını kullanın. :eqref:`eq_mdl-fano` eşitsizliğinin $P_e$ için kapalı biçimli bir çözümü yoktur; dolayısıyla sayısal olarak çözün. Bu aralığın genişliği, bir karşılıklı bilgiden hedef görev hata oranını öngörmek hakkında ne söyler?
   :exlabel:`ex_mdl-mutual-information-fano-converse`

<!--en:e39471f2-->
1. **Kayıp belgesi ve Fano.** $k=10$ dengeli sınıfı ayıran bir sınıflandırıcının test hatası $P_e=0.08$ ve test kaybı $L=0.30$ nattır.
    1. Fano eşitsizliği :eqref:`eq_mdl-fano` kaç natlık bir $I(X;Y)$ belgeler; :eqref:`eq_mdl-info-certificate` kayıp belgesi kaç nat belgeler?
    1. Hata olasılığı $P_e$ olan herhangi bir $\hat Y=g(X)$ tahmini için $q(y\mid x)$ modeli $y=g(x)$ durumuna $1-P_e$ olasılık koysun ve kalan $P_e$ olasılığını diğer $k-1$ etikete eşit olarak dağıtsın. Bunun çapraz entropi kaybının $H_b(P_e)+P_e\log(k-1)$ olduğunu gösterin ve Fano eşitsizliğinin bu modelin kayıp belgesi olduğu sonucuna varın. Bu model, :numref:`subsec_mdl-loss-certificate` içinde değerlendirilen dört modelden hangisidir?
    1. (a) şıkkındaki sınıflandırıcı, (b) şıkkının onun kararlarından kurduğu modelden daha küçük bir kayıp raporlar. Bunun gerçekleşmesi için güven değerleri nasıl davranmalıdır? İkili etiketli bir $(X,Y)$ çifti ve $P_e$ hata oranına sahip olup Fano eşitsizliğinden daha fazlasını belgeleyen bir model örneği verin.
   :exlabel:`ex_mdl-mutual-information-certificate-and-fano`

<!--en:814ffd62-->
1. **İkili kanallar.** ● $H_b$ ikili entropisiyle nat biriminde çalışın.
    1. Bir *Z-kanalı*, $0$ sembolünü değiştirmeden geçirir ve $1$ sembolünü $\tfrac12$ olasılıkla $0$'a dönüştürür. $I(X;Y)=H(Y)-H(Y\mid X)$ değerini $a=P(X=1)$ cinsinden hesaplayın ve en büyük değerine $\ln\tfrac54$ nat olduğu $a=\tfrac25$ noktasında ulaştığını gösterin. En iyi girdi neden güvenilmez sembolü zamanın yarısından azında gönderir ve neden hiç göndermemezlik etmez?
    1. Bir öznitelik $\pm 1$ değerlerini alıyor ve onu $\alpha$ olasılıkla $0$ ile değiştiren, aksi durumda yeniden ölçekleyen $\alpha$ oranlı seyreltmeden geçiyor. Bu *ikili silme kanalının* kapasitesinin $(1 - \alpha)\ln2$ nat olduğunu gösterin.
    1. İkili simetrik kanalın $\alpha = 0.5$ parametreli seyreltmeyle aynı kapasiteye sahip olduğu $\delta$ çevirme olasılığını bulun. Çevrilmiş bir bit neden silinmiş bir bitten daha fazla kapasite kaybına yol açar?
   :exlabel:`ex_mdl-information-theory-binary-channels`

<!--en:2eb79670-->
1. **Gauss kanalı.** $X$'ten bağımsız $N\sim\mathcal N(0,\sigma_N^2)$ gürültüsüyle $Y=X+N$ olsun ve girdi $\mathbb{E}[X^2]\le P$ güç kısıtına uysun.
    1. Yoğunluğa sahip herhangi bir girdi için $I(X;Y)=h(Y)-h(N)$ olduğunu gösterin.
    1. Varyansı $s^2$ olan yoğunluklar arasında en büyük diferansiyel entropiye $\tfrac12\log(2\pi e s^2)$ ile Gauss dağılımı sahiptir. Bunu kullanarak $h(Y)\le\tfrac12\log\big(2\pi e(P+\sigma_N^2)\big)$ olduğunu gösterin ve kapasitenin Gauss girdisiyle ulaşılan $C=\tfrac12\log(1+P/\sigma_N^2)$ olduğu sonucuna varın.
    1. $P/\sigma_N^2=1,10,100$ sinyal-gürültü oranlarında $C$ kapasitesini nat ve bit cinsinden hesaplayın. Yüksek sinyal-gürültü oranında $P$'nin her ikiye katlanmasının yaklaşık $\tfrac12\ln2$ nat, yani yarım bit eklediğini gösterin.
    1. Bir difüzyon modeli verinin $\mathbb{E}[X^2]=1$ olacak biçimde ölçeklenmiş bir $X$ koordinatını, $0<a<1$ ve bağımsız $\epsilon\sim\mathcal N(0,1)$ olmak üzere $\sqrt{a}\,X+\sqrt{1-a}\,\epsilon$ ile değiştirir. $X$'in dağılımı ne olursa olsun gürültü eklenmiş koordinatın $X$ hakkında en fazla $\tfrac12\log\frac{1}{1-a}$ nat taşıdığını gösterin ve sınırı $a=0.5$ ile $a=0.01$ noktalarında hesaplayın. Hangi veri dağılımında bu sınıra ulaşılır?
   :exlabel:`ex_mdl-mutual-information-gaussian-channel`

<!--en:5157012c-->
1. **Değişimsel bir otokodlayıcının hız sınırı.** $X\sim\mathcal N(0,1)$, kodlayıcı $p(z\mid x)=\mathcal N(z;x,\sigma^2)$ olacak biçimde :numref:`subsec_mdl-gaussian-bottleneck` içindeki gibi $Z=X+\sigma\epsilon$ ve önsel $r=\mathcal N(0,1)$ olsun. $D_{\textrm{KL}}\big(\mathcal N(\mu,s^2)\,\|\,\mathcal N(0,1)\big)=\tfrac12(\mu^2+s^2-1-\log s^2)$ formülünü kullanın.
    1. :eqref:`eq_mdl-vib-rate-bound` içindeki üç terimi hesaplayın ve özdeşliği doğrulayın. $\sigma=1$ noktasında KL cezası hızı kaç nat fazla tahmin eder?
    1. Kodu $Z'=Z/\sqrt{1+\sigma^2}$ biçiminde yeniden ölçekleyin. $I(X;Z')=I(X;Z)$ olduğunu ve sınırın artık bir eşitliğe dönüştüğünü gösterin.
    1. Hız kodun birimlerine bağlı değilken sınır bağlıdır. Verilen bir kodlayıcı için hangi $r$ önseli sınırı eşitlik haline getirir? Dolayısıyla KL cezasını en küçüklemek koda hızını düşürmenin yanı sıra ne yapar?
   :exlabel:`ex_mdl-mutual-information-vae-rate`

<!--en:d2e9212f-->
[Tartışmalar](https://d2l.discourse.group/t/36836)

<!--en:95fa049a-->
Karşılıklı Bilgi ve Bilgi Darboğazı<br>**bağımlılık · PMI · veri işleme · Fano eşitsizliği · kanal kapasitesi · hız-bozulma · bilgi darboğazı**

<!--en:7beee3f5-->
::: {.slide title="Korelasyon Doğrusal Olmayan Bağımlılığı Neden Kaçırır?"}

<!--en:acee9d16-->
[Motivasyon: Sıfır Korelasyon, Yüksek Bilgi]{.kicker}

<!--en:c2c68ba5-->
Doğrusal korelasyon $\rho(X, Y) = \frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$ yalnızca doğru boyunca uzanan ilişkileri saptar. $X \sim \mathcal{N}(0, 1)$ ve $\epsilon \sim \mathcal{N}(0, 1)$ ile gürültülü parabol $Y = X^2 + 0.3\epsilon$ çiftini ele alalım:

<!--en:473fc21f-->
- $X^3$ sıfır etrafında simetrik olduğundan $\textrm{Cov}(X, Y) = \mathbb{E}[X^3] = 0$ $\implies$ $\rho(X, Y) = 0$ olur; buna karşın $X$'i bilmek $Y$'yi $0.3$ standart sapma içine sıkıştırır ve **$1.14\text{ nats}$** bilgi paylaşır, yani $\rho = 0.9$ düzeyindeki iki değişkenli Gauss çiftinden ($0.83\text{ nats}$) daha fazladır.

<!--en:d33e01db-->
::: {.slide title="Çevrilmiş Bit Üzerinde Bileşik ve Koşullu Entropi"}

<!--en:7b67a4e4-->
[Yinelenen Ölçüt: İkili Simetrik Kanal]{.kicker}

<!--en:cd2d76cd-->
$X \in \{0, 1\}$, $Y$'yi üretmek üzere $\delta = 0.1$ olasılıkla çevrilen yansız bir bit ($H(X) = \ln 2 \approx 0.693\text{ nats}$) olsun:

<!--en:502e9476-->
- **Koşullu ve bileşik entropi:** Her satır için $H(Y \mid X = x) = H_b(0.1) = 0.325\text{ nats}$ olduğundan $H(X, Y) = 0.693 + 0.325 = 1.018\text{ nats}$ ve $I(X; Y) = 0.693 - 0.325 = 0.368\text{ nats}$ bulunur.

<!--en:acb783c7-->
::: {.slide title="Karşılıklı Bilgi: Bağımsızlıktan KL Iraksaması"}

<!--en:55623f5d-->
[Temel Tanım]{.kicker}

<!--en:3c47a1ee-->
$X$ ve $Y$ bağımsız olsaydı bileşik dağılımları marjinallerinin çarpımı olan $P_X \otimes P_Y$ olurdu. **Karşılıklı bilgi**, gerçek bileşik dağılımdan bağımsız çarpım dağılımına olan KL ıraksamasıdır:

<!--en:0275e927-->
- **Çevrilmiş bit üzerinde hesaplama ($\delta = 0.1$):** Bağımsız çarpım her hücreye $0.25$ yerleştirir; dolayısıyla $p_{X,Y}/(p_X p_Y)$ oranı uyuşan köşegende ($0.9$ ağırlıklı) $0.45/0.25 = 1.8$, köşegen dışında ($0.1$ ağırlıklı) ise $0.05/0.25 = 0.2$ değerini alır:
  $$I(X; Y) = 0.9\ln 1.8 + 0.1\ln 0.2 = 0.529 - 0.161 = 0.368\text{ nats} \approx 0.531\text{ bits}$$

<!--en:c24932c4-->
- **Koşullu KL görünümü (satır satır):** $\frac{p_{X,Y}(x, y)}{p_X(x)p_Y(y)} = \frac{p(y \mid x)}{p_Y(y)}$ olduğundan $I(X; Y) = \mathbb{E}_{x \sim P_X}\big[D_{\textrm{KL}}(p(y \mid x) \,\|\, p_Y(y))\big]$ ifadesi, $x$ değerini gözlemlemenin $Y$'yi kendi $p_Y$ marjinal önselinden ne kadar uzağa kaydırdığını ölçer.

<!--en:1af8dd7c-->
::: {.slide title="Simetri, Negatif Olmama ve Entropi Kesişimi"}

<!--en:f311954a-->
[Temel Özdeşlikler]{.kicker}

<!--en:874ca09c-->
Karşılıklı bilgi tekil, bileşik ve koşullu entropilere nasıl bağlanır?

<!--en:8b315f4f-->
- **Negatif olmama ve bağımsızlık:** Gibbs eşitsizliği gereği $I(X; Y) = I(Y; X) \ge 0$ olup $I(X; Y) = 0 \iff P_{X,Y} = P_X \otimes P_Y$ ($X$ ve $Y$ bağımsızdır).

<!--en:4e8dc7c7-->
- **Üç eşdeğer entropi ayrışımı:** $\log\frac{p(x,y)}{p(x)p(y)}$ ifadesini açmak şunları verir:
  $$I(X; Y) = H(X) + H(Y) - H(X, Y)$$
  $$I(X; Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X)$$

<!--en:78aafe80-->
- **Belirsizlik azalması:** Çevrilmiş bitte $X$'i gözlemlemek $Y$ belirsizliğini $0.693 - 0.325 = 0.368\text{ nats}$ azaltır.

<!--en:d7544852-->
::: {.slide title="Ayrık Karşılıklı Bilginin Kodla Doğrulanması"}

<!--en:da8d42f3-->
[KL Biçimi ve Entropi Azalması]{.kicker}

<!--en:e344bb1e-->
$2 \times 2$ çevrilmiş bit tablosu üzerinde hem KL ıraksaması formülünü hem de $H(Y) - H(Y \mid X)$ koşullu entropi azalmasını hesaplamak $I(X; Y) = 0.3681\text{ nats}$ ($0.531\text{ bits}$) sonucunu doğrular:

<!--en:25395426-->
::: {.slide title="Ayrık Karşılıklı Bilginin Kodla Doğrulanması (Devamı)"}

<!--en:da8d42f3-2-->
[KL Biçimi ve Entropi Azalması]{.kicker}

<!--en:6c5248e1-->
Ortak tablo ve her iki yardımcı fonksiyon tanımlandığında marjinaller $H(Y \mid X)$ değerini verir ve $I(X; Y)$ hesabına giden iki yol birbiriyle örtüşür:

<!--en:29ba9d06-->
::: {.slide title="İki Değişkenli Gauss Çiftinin Karşılıklı Bilgisi"}

<!--en:4b8bedf4-->
[Sürekli Uzayda Tam Kapalı Biçim]{.kicker}

<!--en:689b667d-->
Korelasyonu $\rho \in (-1, 1)$ olan iki değişkenli bir $(X, Y)$ Gauss çiftinde $X$ üzerinde koşullandırma yapmak, $Y$ varyansını $\sigma_Y^2$ değerinden $\sigma_Y^2(1 - \rho^2)$ değerine indirir:

<!--en:57ef379b-->
- **Açıklanamayan varyans yasası:** Yalnızca $1 - \rho^2$ değerine bağlıdır ($\rho = 0$ için $0$ nat, $\rho = 0.9$ için $0.830$ nat, $\rho = 0.99$ için $1.959$ nat ve $\rho \to \pm 1$ iken $\infty$).

<!--en:198eacca-->
::: {.slide title="Noktasal Karşılıklı Bilgi ve Eşdizimlilikler"}

<!--en:bbafe2a7-->
[Yerel Çekim ve İtim]{.kicker}

<!--en:1a59ea52-->
$I(X; Y)$ tüm sonuç çiftleri üzerinden ortalama alırken tek bir $(x, y)$ çifti için log-oran **noktasal karşılıklı bilgidir**:

<!--en:3affe2db-->
- $p_X(x)p_Y(y)$ marjinal sıklıklarına bölmek, gerçek sözcük eşdizimliliklerini (*new york*, *machine learning*) yalnızca her ikisi de yaygın olduğu için birlikte geçen sözcüklerden (*the day*) ayırır:

<!--en:7d465a73-->
::: {.slide title="Gürültülü Parabol Üzerinde Doğrusal Olmayan Karşılıklı Bilgi Hesabı"}

<!--en:f19f3738-->
[1B Sayısal İntegrasyon ve Gauss Üst Sınırı]{.kicker}

<!--en:f5909264-->
$X \sim \mathcal{N}(0, 1)$ ve $Y = X^2 + 0.3\epsilon$ ($\rho = 0$) için $X = x$ üzerinde koşullandırma yapmak geriye yalnızca $0.3\epsilon$ toplamsal Gauss gürültüsünü bırakır; dolayısıyla $h(Y \mid X) = \tfrac12\ln(2\pi e \cdot 0.09) = 0.215\text{ nats}$ olurken $p_Y(y)$ üzerinde 1B sayısal integrasyon $h(Y) = 1.356\text{ nats}$ ve $I(X; Y) = 1.141\text{ nats}$ verir:

<!--en:dd051826-->
::: {.slide title="Bijeksiyonlar Altında Yeniden Parametreleme Değişmezliği"}

<!--en:d70da6fe-->
[Koordinattan Bağımsızlık]{.kicker}

<!--en:c80c449c-->
Birimlerle birlikte kayan $h(X)$ diferansiyel entropisinin veya doğrusal olmayan gerilmeler altında değişen $\rho(X, Y)$ doğrusal korelasyonunun aksine karşılıklı bilgi, değişkenlerin tersinir herhangi bir dönüşümü altında değişmezdir:

<!--en:f3dc5902-->
- **Jacobi çarpanları neden sadeleşir:** Düzgün $\tilde{x} = \phi(x)$ ve $\tilde{y} = \psi(y)$ bijeksiyonları için bileşik yoğunluk $p_{\tilde{X},\tilde{Y}}(\tilde{x}, \tilde{y}) = p_{X,Y}(x, y)|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$ biçiminde dönüşür ve marjinallerin çarpımı $p_{\tilde{X}}(\tilde{x})p_{\tilde{Y}}(\tilde{y})$ de bire bir aynı iki Jacobi çarpanını kazanarak $\frac{p_{\tilde{X},\tilde{Y}}}{p_{\tilde{X}}p_{\tilde{Y}}}$ oranında birbirini götürür.

<!--en:94cb1038-->
- **$\rho = 0.9$ Gauss çifti üzerinde somut gösterim:** Kübik $X \mapsto X^3$ bijeksiyonunu uygulamak $I(X^3; Y) = I(X; Y) = 0.830\text{ nats}$ değerini hiç değiştirmezken doğrusal korelasyon $\rho = 0.900$ düzeyinden $\frac{\mathbb{E}[X^3 Y]}{\sqrt{\textrm{Var}(X^3)\textrm{Var}(Y)}} = \frac{3\rho}{\sqrt{15}} = 0.697$ değerine düşer.

<!--en:8b20a5b6-->
::: {.slide title="Koşullu Karşılıklı Bilgi ve Zincir Kuralı"}

<!--en:000b53ac-->
[Üç Değişkenli Ayrışımlar]{.kicker}

<!--en:606a4192-->
Üçüncü bir $Z$ değişkeni gözlendiğinde $X$ ile $Y$ ne kadar bilgi paylaşır?

<!--en:a9802757-->
- **Koşullu karşılıklı bilgi:**
  $$I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z) \ge 0$$
  bu ifade $\mathbb{E}_z[D_{\textrm{KL}}(P_{X,Y\mid z} \| P_{X\mid z}\otimes P_{Y\mid z})]$ değerine eşittir ve ancak ve ancak $X \perp Y \mid Z$ olduğunda sıfırlanır.

<!--en:59e2e25b-->
- **Karşılıklı bilgi için zincir kuralı:**
  $$I(X; Y, Z) = I(X; Z) + I(X; Y \mid Z) = I(X; Y) + I(X; Z \mid Y)$$

<!--en:9400d48e-->
- **Ardışık iki çevirme ($\delta_1 = 0.1, \delta_2 = 0.2 \implies \delta = 0.26$):** $I(X; Y, Z) = 0.368 = 0.120 + 0.248\text{ nats}$.

<!--en:8f4cb2a6-->
::: {.slide title="Veri İşleme Eşitsizliği (DPI)"}

<!--en:16ea4e4a-->
[Ardışık İşleme Bilgi Yaratamaz]{.kicker}

<!--en:c11f3f68-->
$Z$ değişkeni $(X, Y)$ çiftine yalnızca $Y$ üzerinden bağlıysa ($p(z \mid x, y) = p(z \mid y)$ veya eşdeğer olarak $I(X; Z \mid Y) = 0$), bu üç değişken bir $X \to Y \to Z$ **Markov zinciri** oluşturur.

<!--en:82a7d2dc-->
**Teorem (Veri İşleme Eşitsizliği):** $X \to Y \to Z$ bir Markov zinciri ise,
$$I(X; Z) \le I(X; Y)$$
olup eşitlik ancak ve ancak $I(X; Y \mid Z) = 0$ olduğunda (yani $X \to Z \to Y$ de bir Markov zinciri olduğunda) sağlanır.

<!--en:d7df146b-->
- **Zincir kuralından iki satırlık ispat:** $I(X; Y, Z)$ ifadesini her iki sırayla açalım:
  $$\begin{aligned} I(X; Z) + I(X; Y \mid Z) &= I(X; Y, Z) = I(X; Y) + \underbrace{I(X; Z \mid Y)}_{= 0 \text{ (Markov)}} \\ \implies I(X; Z) &= I(X; Y) - \underbrace{I(X; Y \mid Z)}_{\ge 0} \le I(X; Y) \quad \blacksquare \end{aligned}$$

<!--en:53c747b4-->
- **Yeterli istatistikler:** $I(X; T(Y)) = I(X; Y)$ eşitliği ancak ve ancak $T(Y)$, $Y$'nin $X$ hakkında ortaya koyduğu her şeyi koruduğunda ($p(x \mid y) = p(x \mid T(y))$, örneğin bir madeni paranın yanlılığı için toplam tura sayısı) sağlanır.

<!--en:1c9ffe2f-->
::: {.slide title="Koşullandırma İşleme Değildir: XOR Sinerjisi"}

<!--en:af0f3f9e-->
[Koşullandırma Karşılıklı Bilgiyi Ne Zaman Artırır?]{.kicker}

<!--en:8905644d-->
$I(X; Y \mid Z) \le I(X; Y)$ eşitsizliği bir $X \to Y \to Z$ Markov zinciri içinde geçerlidir, ancak genel durumda geçerli *değildir*. $X, Y$ bağımsız yansız bitler ve $Z = X \oplus Y$ ise $Z$'yi gözlemlemek paylaştıkları bilgiyi $0$ değerinden $\ln 2 = 0.693\text{ nats}$ düzeyine sıçratır:

<!--en:fefa4e5b-->
::: {.slide title="Derin Ağ Katmanları Ne Yapar: Kullanılabilir Bilgi"}

<!--en:478ba0ba-->
[Derin Öğrenmede Veri İşleme Eşitsizliğinin Yorumlanması]{.kicker}

<!--en:cc3a9c8e-->
İleri beslemeli bir $Y \to X \to Z_1 \to Z_2 \to \cdots$ ağı boyunca Veri İşleme Eşitsizliği şunu garanti eder:

<!--en:7c81ec36-->
- **Derinlik neden işe yarar:** Gizli katmanlar yeni Shannon bilgisi yaratamaz, ancak eşmerkezli manifoldları çözerek (örneğin $Z_1 = \|X\|_2^2 \in \{1, 4\}$) kısıtlı bir doğrusal $\mathcal{V}$ okuyucusunun tüm $\ln 2$ natlık bilgiyi çıkarmasını sağlar (**kullanılabilir bilgi**).

<!--en:40185af0-->
::: {.slide title="Fano Eşitsizliği: Kestirim Bilgi Gerektirir"}

<!--en:bdb5f4d8-->
[Sınıflandırma Hatasını Alttan Sınırlama]{.kicker}

<!--en:a3abf1c7-->
*Herhangi* bir $\hat{Y} = g(X) \in \{1, \ldots, k\}$ sınıflandırıcısının $P_e = \Pr(\hat{Y} \neq Y)$ hata olasılığına ulaşabilmesi için bir $X$ girdisi $k$ sınıflı bir $Y$ etiketi hakkında ne kadar $I(X; Y)$ karşılıklı bilgisi taşımalıdır?

<!--en:d5cf21ad-->
**Teorem (Fano Eşitsizliği):** $k$ sınıflı herhangi bir $Y$ hedefi ve $P_e = \Pr(\hat{Y} \neq Y)$ hata oranına sahip herhangi bir $\hat{Y} = g(X) \in \{1, \ldots, k\}$ tahmin edicisi için,
$$H_b(P_e) + P_e \log(k - 1) \ge H(Y \mid X) = H(Y) - I(X; Y)$$

<!--en:f6fe6a32-->
- **Kodlama sezgisi ($\hat{Y}$ tahminini onarmak):** $\hat{Y}$ üzerinden $Y$'yi yeniden yapılandırmak için $\hat{Y}$ tahmininin hata yapıp yapmadığını belirten $H_b(P_e)$ nat ve hata yaptığı her durumda ($P_e$ olasılıkla) diğer $k-1$ sınıftan hangisinin gerçekleştiğini belirten en fazla $\log(k-1)$ nat göndeririz.

<!--en:8942ac01-->
::: {.slide title="Fano Eşitsizliğinin Üç Adımlı İspatı"}

<!--en:b5050e3a-->
[Hata Göstergesi ve Zincir Kuralı]{.kicker}

<!--en:a5cd4e08-->
$W = \mathbf{1}\{\hat{Y} \neq Y\} \in \{0, 1\}$ ikili hata göstergesi ($P(W = 1) = P_e$) olsun. $H(W, Y \mid \hat{Y})$ koşullu entropisini iki farklı sırayla açalım:

<!--en:72f63103-->
- **Adım 1 ($W$, $Y$ ve $\hat{Y}$ değişkenlerinin deterministik bir fonksiyonudur):**
  $$H(W, Y \mid \hat{Y}) = H(Y \mid \hat{Y}) + \underbrace{H(W \mid Y, \hat{Y})}_{= 0} = H(Y \mid \hat{Y})$$

<!--en:f3a8d82e-->
- **Adım 2 (Önce $W$ ile açıp her iki terimi sınırlayalım):**
  $$H(W, Y \mid \hat{Y}) = \underbrace{H(W \mid \hat{Y})}_{\le H(W) = H_b(P_e)} + \underbrace{H(Y \mid W, \hat{Y})}_{= (1-P_e)\cdot 0 + P_e H(Y \mid W=1, \hat{Y}) \le P_e \log(k-1)}$$

<!--en:1d01ebcc-->
- **Adım 3 ($Y \to X \to \hat{Y}$ zincirine veri işleme uygulayalım):** $I(Y; \hat{Y}) \le I(Y; X)$ olduğundan $H(Y \mid X) \le H(Y \mid \hat{Y}) \le H_b(P_e) + P_e \log(k - 1)$ elde edilir. $\blacksquare$

<!--en:1adb090d-->
::: {.slide title="Test Kaybı Belgesi: I(X; Y) ≥ H(Y) − L"}

<!--en:8ea1d6d6-->
[Barber-Agakov Değişimsel Belgesi]{.kicker}

<!--en:9a1ac2c9-->
Fano eşitsizliği kesin $P_e$ hata oranını kullanırken, ayrılmış çapraz entropi kaybı $L = \mathbb{E}_{(x,y) \sim P_{X,Y}}[-\log q(y \mid x)]$ olan herhangi bir olasılıksal $q(y \mid x)$ kestiricisi $I(X; Y)$ üzerinde doğrudan bir alt sınırı belgeler:

<!--en:2e08dc2e-->
::: {.slide title="Shannon'ın İki Eğrisi: Kapasite ve Hız-Bozulma"}

<!--en:ca5d986f-->
[Karşılıklı Bilginin Uç Değerleri]{.kicker}

<!--en:3200c44b-->
İletişim ve kayıplı sıkıştırmanın Shannon'ın ortaya koyduğu iki temel işlemsel sınır, karşılıklı bilgi üzerindeki dual uç değer problemleridir:

<!--en:dbde9b07-->
- **Kanal kapasitesi (sol):** Gürültülü $p(y \mid x)$ kanalını sabitleyin ve göndericinin girdi dağılımı üzerinden *en büyükleyin*: $C = \max_{p(x)} I(X; Y)$.

<!--en:6371804c-->
- **Hız-bozulma (sağ):** $p(x)$ kaynağını sabitleyin ve $D$ bozulma bütçesi altında kayıplı $p(\hat{x} \mid x)$ kodlayıcısı üzerinden *en küçükleyin*: $R(D) = \inf_{p(\hat{x} \mid x): \mathbb{E}[d(X, \hat{X})] \le D} I(X; \hat{X})$.

<!--en:59c37705-->
::: {.slide title="İkili Simetrik Kanalın Kapasitesi"}

<!--en:bdc88c69-->
[Girdi Dağılımları Üzerinden En Büyükleme]{.kicker}

<!--en:4417ed13-->
İletilen her biti bağımsız olarak $\delta \in [0, 1]$ olasılıkla çeviren ikili simetrik bir kanalda $p(y \mid x)$ tablosunun her satırı $H_b(\delta)$ entropisine sahiptir; dolayısıyla $I(X; Y) = H(Y) - H_b(\delta)$ ifadesi $Y$ (ve dolayısıyla $X$) tekdüze ($\tfrac12, \tfrac12$) olduğunda en büyüklenir:

<!--en:3e0b5023-->
::: {.slide title="Gauss Hız-Bozulma: 1 Bit RMS Hatasını Yarıya İndirir"}

<!--en:ff022d96-->
[Kayıplı Kodlayıcılar Üzerinden En Küçükleme]{.kicker}

<!--en:8a735c16-->
Karesel hata bozulması $\mathbb{E}[(X - \hat{X})^2] \le D < \sigma_X^2$ altında bir $X \sim \mathcal{N}(0, \sigma_X^2)$ Gauss kaynağı için hız-bozulma fonksiyonu şöyledir:

<!--en:a6b4c083-->
- **Alt sınır ispatı:**
  $$\begin{aligned} I(X; \hat{X}) &= h(X) - h(X - \hat{X} \mid \hat{X}) \ge h(X) - h(X - \hat{X}) \\ &\ge \tfrac12\log(2\pi e\sigma_X^2) - \tfrac12\log(2\pi e D) = \tfrac12\log(\sigma_X^2/D). \end{aligned}$$

<!--en:dacee9a1-->
- **Toplamsal Gauss kanalıyla sınıra ulaşma:** $Z = X + \sigma\epsilon$ olarak kodlayın ve sonsal ortalama $\hat{X} = \mathbb{E}[X \mid Z] = \frac{\sigma_X^2}{\sigma_X^2 + \sigma^2}Z$ değerini yeniden yapılandırın:

<!--en:25032209-->
::: {.slide title="Hız-Bozulma Olarak Bilgi Darboğazı"}

<!--en:7785b855-->
[Görevle İlgili Temsil Öğrenmesi]{.kicker}

<!--en:775cbdfe-->
$Y \to X \to Z$ zinciri boyunca **Bilgi Darboğazı** (Tishby vd., 1999), sıkıştırma hızı ile korunan etiket bilgisi arasında ödünleşim kurar:

<!--en:fe9e26ce-->
- **Hız-bozulma özdeşliği:** $I(Y; Z) = I(X; Y) - \mathbb{E}[D_{\textrm{KL}}(p(y \mid x) \| p(y \mid z))]$ olup $\beta \le 1$ olduğunda kodlayıcı her zaman çöker ($I(X; Z) = 0$).

<!--en:18d47a00-->
::: {.slide title="Gauss Darboğazının Kapalı Biçimli Çözümü"}

<!--en:f3999d7e-->
[İçbükey Sınır ve Faz Geçişi]{.kicker}

<!--en:58bd9e8f-->
Korelasyonu $\rho = 0.9$ ($I(X; Y) = 0.830\text{ nats}$) olan iki değişkenli $(X, Y)$ Gauss çifti ve toplamsal $Z = X + \sigma\epsilon$ kodlayıcısı için hızı $u = I(X; Z) = \tfrac12\log(1 + \sigma^{-2})$ olarak yazmak tam optimal sınırı verir:

<!--en:d5cf71e6-->
- **İçbükey bilgi düzlemi eğrisi:**
  $$I(Y; Z) = -\frac{1}{2}\log\Big(1 - \rho^2\big(1 - e^{-2u}\big)\Big)$$

<!--en:eaafdacf-->
- **$\beta_c = 1/\rho^2$ noktasında faz geçişi:** Sınır $(0, 0)$ noktasından $\frac{dI(Y;Z)}{du}\big|_{u=0} = \rho^2 = 0.81$ eğimiyle ayrılır. Tüm $\beta \le 1/\rho^2 \approx 1.235$ değerleri için optimal kodlayıcı **çöker** ($u^* = 0$).

<!--en:da41a32d-->
- **$\beta > 1/\rho^2$ için çalışma noktası:**
  $$u^* = \frac{1}{2}\log\frac{\rho^2(\beta - 1)}{1 - \rho^2}$$

<!--en:a5abeba0-->
::: {.slide title="Darboğaz Faz Geçişinin Doğrulanması ve VIB"}

<!--en:bb361bb0-->
[Izgara Araması ve Değişimsel Otokodlayıcılar]{.kicker}

<!--en:3a09721b-->
$4{,}001$ adet $\sigma$ gürültü ölçeği üzerindeki ızgara araması, $\beta = 1.20$ değerinde çökmeyi ve $\beta = 1.25$ değerinde etkinleşmeyi doğrular:

<!--en:a03ce4b3-->
- **Değişimsel Bilgi Darboğazı (VIB) ve VAE'ler:** $p(z)$ bilinmediğinde yerine bir $r(z) = \mathcal{N}(0, I)$ önseli koymak hızı $\mathbb{E}_x[D_{\textrm{KL}}(p(z \mid x) \| r(z))] = I(X; Z) + D_{\textrm{KL}}(p(z) \| r(z)) \ge I(X; Z)$ ile üstten sınırlar; bu terim Değişimsel Otokodlayıcının tam KL düzenlileştiricisidir.

<!--en:ec8af6e0-->
::: {.slide title="Kavram Kontrolü: Ardışık Kanallar, Kapasite ve Bilgi Darboğazı"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:e140a4fa-->
Aşağıdaki üç problemi çözün:

<!--en:90ca82e6-->
1. **Ardışık iki gürültülü hat:** Yansız bir $X$ biti $Y$'yi üretmek üzere $\delta_1 = 0.1$ parametreli bir çevirme kanalından, $Y$ ise $Z$'yi üretmek üzere bağımsız ve $\delta_2 = 0.2$ parametreli bir çevirme kanalından geçiyor. $I(X; Y)$, $I(X; Z)$, $I(X; Z \mid Y)$ ve $I(X; Y \mid Z)$ değerleri nedir?

<!--en:10a664c4-->
2. **İkili simetrik kanal kapasitesi:** Çevirme olasılığı $\delta = 1.0$ olan bir ikili simetrik kanal neden gürültüsüz bir kanalla ($\delta = 0$) aynı kapasiteye ($\ln 2\text{ nats}$) sahipken $\delta = 0.5$ kanalının kapasitesi $0$ olur?

<!--en:82db2a1b-->
3. **Gauss darboğazı çalışma noktası:** $\rho = 0.9$ ($\rho^2 = 0.81$) düzeyindeki Gauss çifti için $\beta = 2$ ödünleşim çarpanında optimal $u^* = I(X; Z)^*$ hızını ve korunan $I(Y; Z)^*$ etiket bilgisini hesaplayın.

<!--en:29b5f4fc-->
::: {.slide title="Kavram Kontrolü: Ardışık Kanallar, Kapasite ve Bilgi Darboğazı (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:61ccedf4-->
1. **Ardışık çevirmeler:** $I(X; Y) = \ln 2 - H_b(0.1) = 0.368\text{ nats}$. Bileşik çevirme olasılığı $0.1(0.8) + 0.9(0.2) = 0.26$ olduğundan $I(X; Z) = \ln 2 - H_b(0.26) = 0.120\text{ nats}$ bulunur. $X \to Y \to Z$ Markov zinciri gereği $I(X; Z \mid Y) = 0$ olur ve zincir kuralı $I(X; Y \mid Z) = 0.368 - 0.120 = 0.248\text{ nats}$ verir.

<!--en:1c996b23-->
2. **İkili simetrik kanal kapasitesi:** $C(\delta) = \ln 2 - H_b(\delta)$. $\delta = 1$ olduğunda her bit deterministik olarak ters çevrilir ($H_b(1) = 0$) ve alıcı onu yeniden çevirir; $\delta = 0.5$ olduğunda ise çıktı girdiden bağımsız yansız bir yazı turadır ($H_b(0.5) = \ln 2 \implies C = 0$).

<!--en:7fa4c5a5-->
3. **$\beta = 2$ düzeyinde Gauss bilgi darboğazı:** $\beta = 2 > 1/0.81 = 1.235$ olduğundan $u^* = \tfrac12\ln\frac{0.81(1)}{0.19} = 0.725\text{ nats}$ ve $I(Y; Z)^* = \tfrac12\ln\frac{1}{2(0.19)} = 0.484\text{ nats}$ elde edilir.

<!--en:58236a55-->
::: {.slide title="Özet: Karşılıklı Bilgi ve Darboğazlar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:aa4f0aae-->
| Kavram / Teorem | Matematiksel Formül | Temel Değişmezlik / Sınır | Derin Öğrenmedeki Rolü |

<!--en:ee62a718-->
| **Karşılıklı bilgi** | $I(X; Y) = D_{\textrm{KL}}(P_{X,Y} \| P_X \otimes P_Y)$ | Bijeksiyonlar için $I(\phi(X); \psi(Y)) = I(X; Y)$ | Keyfi doğrusal olmayan bağımlılığı nat cinsinden ölçer |

<!--en:b2b0f861-->
| **Gauss karşılıklı bilgisi** | $I(X; Y) = -\tfrac12\log(1 - \rho^2)$ | Yalnızca açıklanamayan $1-\rho^2$ varyansına bağlıdır | Tam karşılaştırma ölçütü; $\rho \to \pm 1$ ($Y = X$) iken ıraksar |

<!--en:a02b1212-->
| **Noktasal karşılıklı bilgi (PMI)** | $\textrm{pmi}(x, y) = \log\frac{p(x,y)}{p(x)p(y)}$ | $\mathbb{E}_{P_{X,Y}}[\textrm{pmi}] = I(X; Y)$; $\mathbb{E}_{P_X\otimes P_Y}[e^{\textrm{pmi}}] = 1$ | Doğal dil işlemede eşdizimlilik sıralaması; Word2Vec ve InfoNCE optimal eleştirmeni |

<!--en:ee010d62-->
| **Veri işleme (DPI)** | $X \to Y \to Z \implies I(X; Z) \le I(X; Y)$ | Fark $I(X; Y \mid Z) \ge 0$ (yalnızca yeterli istatistikte 0) | Katmanlar etiket bilgisi yaratamaz; onu doğrusal okunabilir kılar |

<!--en:25ba3240-->
| **Fano ve kayıp belgesi** | $H_b(P_e) + P_e\log(k-1) \ge H(Y \mid X)$; $I \ge H(Y) - L$ | Her $\hat{Y} = g(X)$ sınıflandırıcısı veya $q(y \mid x)$ modeli için geçerli | Test doğruluğu veya negatif log-olabilirlikten asgari girdi bilgisini belgeler |

<!--en:b457bcb6-->
| **Kapasite ve hız-bozulma** | $C = \max_{p(x)} I(X; Y)$; $R(D) = \min_{\mathbb{E}d \le D} I(X; \hat{X})$ | İkili simetrik kanal: $\ln 2 - H_b(\delta)$; Gauss hız-bozulma: $\tfrac12\log(\sigma_X^2/D)$ | Gürültülü kanalların ve kayıplı otokodlayıcıların temel sınırları |

<!--en:d145d996-->
| **Bilgi darboğazı** | $\min_{p(z\mid x)} I(X; Z) - \beta I(Y; Z)$ | $\beta \le 1/\rho^2$ için Gauss çökmesi; VIB hızı $\le \mathbb{E}[D_{\textrm{KL}}(p \| r)]$ | Göreve özgü sıkıştırma; VAE KL düzenlileştiricisini açıklar |
