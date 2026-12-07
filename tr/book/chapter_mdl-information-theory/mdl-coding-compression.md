<!--en:955d8db8-->
# Kodlar, Sıkıştırma ve Şaşkınlık

<!--en:b529caba-->
:numref:`sec_mdl-information_theory` içinde entropi ve çapraz entropiyi ortalama kod sözcüğü uzunlukları olarak yorumlamış, sembol başına $x$ bit kayba ulaşan bir modelin bir metni yaklaşık sembol başına $x$ bite sıkıştırabilmesi gerektiğini öne sürmüştük. Ne var ki bu iddiayı yalnızca şaşırtıcılık değerleri tam sayı bit çıkan elverişli bir kaynak için doğrulamış, başka hiçbir dağılım için gerçekten bir kod kurmamıştık. Böyle bir kodu fiilen inşa edene kadar log-kayıp ile dosya boyutu arasındaki bağ bir benzetmeden ibaret kalır. Bu bölüm iki soru sorarak bu boşluğu kapatır: uzunluğu bir modelin log-kaybıyla eşleşen bir kod kurabilir miyiz ve pratik sıkıştırıcılar bu sınıra ne kadar yaklaşır?

<!--en:ba75c91c-->
Günlük hayatta kullandığımız sıkıştırıcılar yanıtın ipucunu şimdiden verir. :numref:`sec_text-sequence` içindeki *The Time Machine* romanını, 27 sembollü bir alfabe (26 küçük harf ve boşluk) üzerinde 173 428 karaktere temizlenmiş haliyle ele alalım. Tekrarlanan dizgileri geriye dönük başvurularla değiştirdikten sonra sembolleri tek tek kodlayan genel amaçlı `zlib` sıkıştırıcısı metni karakter başına $2.84$ bit ile saklar. Buna karşılık her karakteri kendisinden önceki üç karakterden tahmin eden ve okudukça sayılarını güncelleyen küçücük bir sayma modeli aynı metni karakter başına $2.55$ bite sıkıştırır. Daha iyi tahmin daha kısa dosya üretir ve bu bölüm bunun nedenini açıklar. Bir kod log-kaybı dosya boyutuna dönüştürdüğünde, bölüm girişindeki karakter başına $1.2$ nat gibi bir kayıp somut bir depolama oranına dönüşür ve iki modeli karşılaştırmak ürettikleri dosyaların uzunluklarını karşılaştırmak kadar doğrudan hale gelir.

<!--en:a6359cbd-->
Bu sonuca dört adımda ulaşacağız. İlk olarak, alıcının semboller arasında hiçbir ayırıcı bulunmayan ikili bir akışı ayrıştırması gerektiğinde kod sözcüklerinin ne kadar kısa olabileceğini soracağız. İkinci olarak, her kod sözcüğünü tam sayı bit kullanmaya zorlamanın cezasını ölçecek ve bu cezayı her sembolde ödemekten kaçınan bir akış kodu kuracağız. Üçüncü olarak, bir dosyanın en fazla ne kadar kısalabileceğini ve bir modeli öğrenme maliyetinin toplam uzunluğa nasıl girdiğini görmek üzere her karakterin geçmişe bağlı olduğu gerçek metinlere döneceğiz. Son olarak, bu kod uzunluklarını dil modellerinin ayrılmış metinler üzerinde raporladığı ölçüt olan şaşkınlığa bağlayacağız. Kod sözcükleri ikili dizgiler olduğu için bölüm boyunca nat yerine bit cinsinden çalışacağız; $x$ bitin $x \ln 2$ nata eşit olduğunu hatırlayın.

<!--en:6ef38913-->
Kitabın standart içe aktarımlarının yanı sıra metin ön işleme için `re` modülüne ve temel sıkıştırıcımız olarak `zlib` kütüphanesine ihtiyacımız var.

<!--en:d5e24735-->
## Sembol Kodları

<!--en:64cdf60f-->
En yalın iletişim problemiyle başlayalım. Bir gönderici, $k$ sonuç üzerindeki bir $P$ dağılımından bağımsız olarak çekilen bir sembol akışı gözlemler ve bunları semboller arasında hiçbir ayırıcı olmadan tek bir ikili dizgi halinde iletmek zorundadır; alıcının ise özgün diziyi hiçbir belirsizliğe yer bırakmadan geri kazanması gerekir.

<!--en:bf141446-->
### Önek Kodları ve Kraft Eşitsizliği

<!--en:4691b3f7-->
Bir sembol kodunda her $i$ sonucuna $\ell_i$ uzunluğunda bir ikili dizgi, yani kendi *kod sözcüğü* atanır. Bir sınırlayıcı olmadan alıcı bir kod sözcüğünün nerede bitip bir sonrakinin nerede başladığını nasıl anlayabilir? En basit güvence, hiçbir kod sözcüğünün başka bir kod sözcüğünün öneki olmamasıdır; böyle bir koda *öneksiz kod* ya da kısaca *önek kodu* denir. Telefon numaraları da aynı kurala uyar: çevirdiğiniz rakamlar geçerli bir numarayla eşleştiği anda daha uzun hiçbir numara aynı diziyle başlamadığı için santral numaranın tamamlandığını derhal anlar. Dört sembol için $0, 10, 110, 111$ kodu öneksizdir ve gelen `110010111` akışı yalnızca tek bir biçimde, `110|0|10|111` olarak ayrıştırılabilir.

<!--en:5f326970-->
![İkili ağaç olarak $0, 10, 110, 111$ öneksiz kodu. Her kod sözcüğü kökten bir yaprağa giden yoldur (sol dal $0$, sağ dal $1$) ve hiçbir kod sözcüğü başka bir kod sözcüğünün içinden geçmez. $\ell$ derinliğindeki bir yaprak ağacın $2^{-\ell}$ oranındaki payını sahiplenir; burada dört yaprak $2^{-1} + 2^{-2} + 2^{-3} + 2^{-3} = 1$ ile tüm bütçeyi tüketir. $a, b, c, d$ sembolleri ve olasılıkları bir önceki bölümdeki ikili kesirli kaynağa aittir.](../img/mdl-it-kraft-tree.svg)

<!--en:e86777f8-->
Bir önek kodunu ikili ağaç olarak görselleştirmek (:numref:`fig_mdl-kraft-tree`) kod sözcüğü uzunlukları üzerindeki kısıtı hemen gözler önüne serer. $\ell$ uzunluğundaki bir kod sözcüğü $\ell$ derinliğindeki bir yaprakta sonlanır ve altındaki tüm alt soy dallarını devre dışı bırakarak tam ağacın $2^{-\ell}$ kadarlık kesrini sahiplenir. Farklı kod sözcükleri örtüşemeyeceğinden, sahiplendikleri kesirlerin toplam bütçesi $1$ olan tek bir ağacın içine sığması gerekir; bu durum kısa kod sözcüklerini maliyetli kılar. Şekildeki $(1, 2, 3, 3)$ uzunlukları $\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$ harcayarak ağacın tamamını kullanır. Buna karşılık $1$ uzunluğunda dört kod sözcüğü $2$ birimlik bir bütçe gerektirir ki $1$ uzunluğunda yalnızca iki ikili dizgi var olduğundan bu imkânsızdır. $(1, 2, 4)$ uzunlukları ise $\tfrac12 + \tfrac14 + \tfrac1{16} = 0.8125$ harcar ve örneğin $0, 10, 1100$ biçiminde geriye boş yer bırakarak rahatça sığar.

<!--en:7f131411-->
Aynı ağaç :numref:`sec_mdl-information_theory` içindeki evet/hayır soruları oyunu için bir stratejiyi de betimler. Her iç düğüm ikili bir soru yöneltir ve her kod sözcüğü bir sembole götüren yanıtlar dizisini kaydeder. Evet için $0$ alındığında $0, 10, 110, 111$ kodu sırasıyla "Birinci sembol mü?", ardından "İkinci mi?", ardından "Üçüncü mü?" diye sorar. Bir önceki bölüm evet için $1$ kullanmış ve bunun ayna görüntüsü olan $1, 01, 001, 000$ kodunu elde etmişti.

<!--en:c86975af-->
**Önerme (Kraft eşitsizliği).** *Kod sözcüğü uzunlukları $\ell_1, \ldots, \ell_k$ olan öneksiz bir ikili kod ancak ve ancak şu koşul sağlandığında mevcuttur:*

<!--en:b2696b2c-->
**İspat.** $\ell$ uzunluğundaki her $c$ ikili kod sözcüğünü, $[0, 1)$ aralığında ikili açılımı $c$ ile başlayan tüm gerçel sayılardan oluşan $[0.c,\, 0.c + 2^{-\ell})$ yarı açık aralığıyla eşleştirelim. Örneğin $10$ kod sözcüğü $2^{-2}$ genişliğindeki $[0.10_2, 0.11_2) = [\tfrac{1}{2},
\tfrac{3}{4})$ aralığına karşılık gelir. :numref:`fig_mdl-kraft-tree` üzerinde bu aralık, altından budanan tüm alt ağaçla birlikte $b$ yaprağını temsil eder. Böyle herhangi iki *ikili kesirli* (dyadic) aralık ya iç içedir ya da ayrıktır: $c$ dizgisi $c'$ dizgisinin bir önekiyse $c'$ ile başlayan her sayı $c$ ile de başlar, dolayısıyla aralıklar iç içedir; aksi halde $c$ ve $c'$ daha kısa olan uzunluk içindeki bir konumda farklılaşır, bu yüzden hiçbir sayı her ikisiyle birden başlayamaz ve aralıklar ayrık olur. Dolayısıyla öneksiz bir kod $[0, 1)$ içindeki ayrık aralıklara karşılık gelir ve bunların toplam genişliği olan $\sum_i 2^{-\ell_i}$ en fazla $1$ olabilir.

<!--en:4f90e716-->
Tersine, uzunlukların :eqref:`eq_mdl-kraft` koşulunu sağladığını varsayalım. Bunları azalmayan sırada $\ell_1 \leq \cdots \leq \ell_k$ olarak dizelim ve $0$ noktasından başlayarak $2^{-\ell_i}$ genişliğindeki aralıkları yan yana yerleştirelim. $i$. aralık $s_i = \sum_{m < i} 2^{-\ell_m}$ noktasında başlar ve $s_i + 2^{-\ell_i} \leq 1$ noktasında biter. Önceki her uzunluk $\ell_m \leq \ell_i$ koşulunu sağladığından, $s_i$ içindeki her $2^{-\ell_m}$ terimi $2^{-\ell_i}$ değerinin bir tam sayı katıdır ve dolayısıyla $s_i$ değerinin kendisi de $2^{-\ell_i}$ büyüklüğünün bir tam sayı katıdır. Bu nedenle $i$. aralık, $s_i$ sayısının ilk $\ell_i$ ikili basamağıyla verilen kod sözcüğünün ikili kesirli aralığıdır. Bu aralıklar ayrık olduğundan ispatın ilk kısmı hiçbir kod sözcüğünün diğerinin öneki olmadığını garanti eder. $\blacksquare$

<!--en:d699db34-->
Dikkat edilirse Kraft bütçesi yalnızca öneksiz kodlarda ısrar etmenin bir yan ürünü değildir. Bazı kod sözcükleri diğerlerinin öneki olsa bile kod sözcüklerinin her uç uca eklenişi yalnızca tek bir biçimde ayrıştırılabiliyorsa o koda *tek türlü çözülebilir* denir. McMillan tek türlü çözülebilir her kodun yine de :eqref:`eq_mdl-kraft` bağıntısını sağlaması gerektiğini ispatlamıştır :cite:`McMillan.1956` (Alıştırma :exref:`ex_mdl-coding-compression-mcmillan`). Böylece tek türlü çözülebilir bir kodla ulaşılabilen her kod sözcüğü uzunluk kümesine zaten bir önek koduyla da ulaşılabilir; dolayısıyla dikkatimizi önek kodlarıyla sınırlamak hiçbir şey kaybettirmez.

<!--en:d56e45b1-->
### Shannon Uzunlukları ve Entropi Sınırı

<!--en:d4dd8c9a-->
Bütçeyi öğrendiğimize göre artık hangi kod sözcüğü uzunluklarının $\mathbb{E}[\ell] = \sum_i p_i \ell_i$ beklenen uzunluğunu en küçüklediğini sorabiliriz. Sık görülen semboller açıkça daha kısa kod sözcüklerini hak eder, ne var ki $1$ uzunluğunda tek bir kod sözcüğü atamak bile tüm Kraft bütçesinin yarısını şimdiden tüketir.

<!--en:dd4cb698-->
İdeal dengeyi bulmak için tam sayı kısıtını geçici olarak gevşetelim ve $\ell_i$ uzunluklarını gerçel sayılar olarak ele alalım. Bütçenin bir kısmını harcamadan bırakmak hiçbir zaman işe yaramaz; çünkü herhangi bir kod sözcüğünü kısaltmak $\mathbb{E}[\ell]$ değerini kesin olarak düşürür, dolayısıyla optimum $\sum_i 2^{-\ell_i} = 1$ eşitliğini sağlamalıdır. Eşitlik kısıtlı optimizasyona yönelik Lagrange yöntemi (:numref:`subsec_mdl-lagrange`) uyarınca minimumda amaç fonksiyonunun gradyanı kısıtın gradyanıyla orantılı olmalıdır. $\mathbb{E}[\ell]$ beklentisinin $\ell_i$ değişkenine göre türevi $p_i$, $\sum_i 2^{-\ell_i}$ toplamının türevi ise $-2^{-\ell_i}\ln 2$ değeridir. Buradan tüm $i$ değerleri için tek bir $c$ sabitiyle $2^{-\ell_i} = c\, p_i$ elde edilir. Her iki tarafın $i$ üzerinden toplanması $c = 1$ olmasını zorunlu kılar ve optimal gerçel uzunluklar ile bunlardan doğan beklenen uzunluğu verir:

<!--en:459e951b-->
Her sembolün ideal uzunluğu yalnızca onun *şaşırtıcılığı* olan $\log_2(1/p_i)$ değeridir; bu, :numref:`sec_mdl-information_theory` içindeki öz-bilginin bit cinsinden ölçülmüş halidir ve ortaya çıkan beklenen uzunluk $H_2(P)$ ikili entropisidir. Elbette gerçek kod sözcüklerinin uzunlukları tam sayı olmalıdır. $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$ ikili kesirli kaynağı için $1, 2, 3, 3$ şaşırtıcılıkları zaten tam sayıdır; dolayısıyla :numref:`fig_mdl-kraft-tree` içindeki kod sıfır kayıpla $\mathbb{E}[\ell] = 1.75$ bit $= H_2(P)$ değerine ulaşır. Bu bölüm boyunca kullandığımız dağılım çiftinin ilki olan $P = (0.6, 0.3, 0.1)$ için şaşırtıcılıklar $0.74$, $1.74$ ve $3.32$ bittir. Her birini bir üst tam sayıya yuvarlamak $1, 2, 4$ *Shannon uzunluklarını* üretir; bu profil ikili ağaca boş yer bırakarak sığan profilin ta kendisidir. Kraft toplamı $0.8125$ ve beklenen uzunluğu $H_2(P) = 1.295$ değerine karşılık $\mathbb{E}[\ell] = 0.6 + 0.6 + 0.4 = 1.6$ bittir.

<!--en:05aed058-->
Özenle seçilmiş tam sayı uzunluklarla bile hiçbir önek kodu entropinin altına inemez ve Shannon uzunlukları entropiyi hiçbir zaman bir bitten fazla aşmaz. Her iki sınır da :numref:`sec_mdl-information_theory` içindeki tek bir özdeşlikten, burada bit cinsinden yeniden ifade edilen (alt simge $2$ ve üst simge $(2)$ taban-$2$ logaritmaları gösterir) çapraz entropi ayrışımından çıkar. Bir $Q$ modelinin $P$ dağılımından çekilen veriler üzerindeki beklenen log-kaybı, $P$ entropisi ile $P$'den $Q$ modeline doğru ölçülen Kullback-Leibler ıraksamasına ayrışır:

<!--en:ede2f048-->
Burada KL ıraksamasının negatif olmaması Gibbs eşitsizliğidir: hiçbir model kaynağın gerçek entropisinden daha düşük bir beklenen log-kayba ulaşamaz ve eşitlik yalnızca $Q = P$ olduğunda sağlanır. Sürekli kullandığımız $P = (0.6, 0.3,
0.1)$ ve $Q = (0.2, 0.5, 0.3)$ çifti için bu üç büyüklük (son ondalık basamaktaki yuvarlama farkıyla) $1.867 = 1.295 + 0.571$ bittir.

<!--en:e8739e72-->
**Önerme (entropi kod uzunluğunu sınırlar).** *Tüm $i$ değerleri için $p_i > 0$ koşulunu sağlayan bir $P$ dağılımı verilsin (sıfır olasılıklı sembollerin kod sözcüğüne ihtiyacı yoktur). Öneksiz her ikili kod $\mathbb{E}[\ell] \geq H_2(P)$ eşitsizliğini sağlar ve eşitlik ancak ve ancak her $i$ için $p_i = 2^{-\ell_i}$ olduğunda gerçekleşir. Tersine, $\ell_i = \lceil \log_2 (1/p_i) \rceil$ uzunluklarına sahip* Shannon kodu *öneksizdir ve $\mathbb{E}[\ell] < H_2(P) + 1$ eşitsizliğini sağlar.*

<!--en:80da588d-->
**İspat.** Alt sınır için kodu örtük olarak tanımladığı olasılık dağılımıyla karşılaştırırız. Kraft eşitsizliği gereği $Z \leq 1$ koşulunu sağlayan $Z = \sum_i 2^{-\ell_i}$ toplamını tanımlayalım ve $q_i = 2^{-\ell_i}/Z$ normalleştirilmiş dağılımını kuralım. $\ell_i$ için çözüm yapıldığında $\ell_i = -\log_2 q_i - \log_2 Z$ bulunur ve $P$ altında beklenti alındığında şu ifade elde edilir:

<!--en:d9cab754-->
Her iki fazlalık terimi de negatif değildir: Gibbs eşitsizliği gereği $D_{\textrm{KL}}^{(2)}(P \| Q) \geq 0$ ve $Z \leq 1$ olduğu için $-\log_2 Z \geq 0$ sağlanır. Eşitlik her ikisinin de sıfırlanmasını, yani $Q = P$ ve $Z = 1$ olmasını ya da eşdeğer biçimde tüm $i$ için $p_i = 2^{-\ell_i}$ sağlanmasını gerektirir. Üst sınır için Shannon uzunlukları $2^{-\ell_i} \leq p_i$ eşitsizliğini sağlar, böylece $\sum_i 2^{-\ell_i} \leq \sum_i p_i = 1$ olur; dolayısıyla Kraft testini geçerler ve geçerli bir önek kodu tanımlarlar. Her yukarı yuvarlama kesin olarak bir bitten az eklediğinden $\ell_i < \log_2(1/p_i) + 1$ olur ve $P$ altında ortalama almak $\mathbb{E}[\ell] < H_2(P) + 1$ sonucunu verir. $\blacksquare$

<!--en:48a72520-->
:eqref:`eq_mdl-code-length-decomp` ile verilen özdeşlik, kurduğu sınırdan bile daha bilgilendiricidir: bir önek kodunun yalnızca iki yolla bit israf edebileceğini gösterir; ya $P$'den farklı bir $Q$ dağılımı ima ederek ya da Kraft bütçesinin bir kısmını harcamadan bırakarak ($Z < 1$). Örnek $P$ dağılımımız için Shannon kodu sembol başına $1.6 - 1.295 = 0.305$ bit israf eder; bunun yalnızca $0.005$ biti dağılım uyuşmazlığından, $0.300$ biti ise harcanmamış bütçeden kaynaklanır.

<!--en:0c4d7300-->
Önermenin iki yarısı birlikte, herhangi bir sembol kodunun optimal beklenen uzunluğunu $H_2(P)$ ile $H_2(P) + 1$ bit arasına sıkıştırır. Bu tam olarak :numref:`sec_mdl-information_theory` içinde sözü verilen beklenen evet/hayır soru sayısına ilişkin sınırdır. Entropi tabanına yalnızca her olasılık $\tfrac12$ değerinin tam bir kuvveti olduğunda ulaşılır.

<!--en:8ff84aed-->
Daha akıllı bir sembol kodu bu bir bitlik ek yükün ne kadarını geri kazanabilir? Huffman algoritması :cite:`Huffman.1952`, en düşük olasılıklı iki sembolü tekrar tekrar tek bir birleşik sembolde birleştirerek optimal bir önek kodu kurar (Alıştırma :exref:`ex_mdl-coding-compression-huffman`) ve `zlib` içinde kullanılan sembol kodlayıcısı da budur. Örnek $P$ dağılımımız üzerinde Huffman algoritması $1, 2, 2$ uzunluklarını seçer ve entropinin yalnızca $0.1$ bit üzerinde $1.4$ bit ortalamaya ulaşarak Shannon kodunun israfının üçte ikisini ortadan kaldırır. Yine de optimal bir sembol kodu bile kaçınılmaz bir duvara çarpar: hiçbir kod sözcüğü $1$ bitten kısa olamaz ve aşırı çarpık bir kaynakta bu tek bitlik taban tasarrufun neredeyse tamamını yutar.

<!--en:2f06cde1-->
$0.9$ olasılıkla `a` ve $0.1$ olasılıkla `b` üreten bir kaynağı düşünün. Entropisi sembol başına $0.47$ bittir ve her `a` yalnızca $\log_2(1/0.9) = 0.15$ bit şaşırtıcılık taşır. Buna rağmen her sembol kodu her `a` için bilgi içeriğinin altı katından fazlasına karşılık gelen en az bir tam bit harcamak zorundadır. `a` sembolü $0.999$ olasılıkla ortaya çıkarsa entropi sembol başına $0.011$ bite düşer, ama herhangi bir sembol kodu yine $1$ bit harcar. Bu "$+1$" cezası sembol başına bir kez yuvarlama yapmanın bedelidir. Sembolleri her seferinde $n$ uzunluğunda bloklar halinde kodlamak bu bedeli paylaştırır: $n$ sembollü bir bloku daha geniş bir alfabeden gelen tek bir sembol gibi ele almak blok başına yalnızca bir kez yukarı yuvarlama yapar ve sembol başına ek yükü $1/n$ altına indirir. Yalnızca `a`/`b` sembol *çiftlerini* Huffman algoritmasıyla kodlamak bile oranı özgün sembol başına $1$ bitten derhal $0.645$ bite düşürür.

<!--en:aca22a85-->
### Uyuşmayan Kodlar ve Çapraz Entropi

<!--en:4b029850-->
Uygulamada gerçek $P$ veri dağılımını nadiren biliriz; bunun yerine kodumuzu bir $Q$ modelinden kurarız. $Q$ için Shannon kodu $\ell_i = \lceil \log_2 (1/q_i) \rceil$ uzunluklarını atar; bu ise $P$'nin üretebileceği her sembol için $q_i > 0$ olmasını gerektirir. Bu kod gerçekte $P$ dağılımının ürettiği veriler üzerinde kullanıldığında beklenen uzunluğu şu eşitsizliği sağlar:

<!--en:9583aa69-->
çünkü her $i$ sembolü için $\log_2(1/q_i) \leq \ell_i < \log_2(1/q_i) + 1$ geçerlidir ve $P$ altında ortalama almak her iki eşitsizliği de korur. Dolayısıyla çapraz entropi, tek bitlik yuvarlama farkına kadar $Q$ modeli için tasarlanmış bir kodun beklenen uzunluğudur ve :eqref:`eq_mdl-ce2-decomp` uyarınca KL ıraksaması da gerçek $P$ dağılımı yerine $Q$ modelini kullanmanın ödenen tam bedelidir.

<!--en:73c6da0b-->
Bu sınırları sayısal olarak doğrulayalım. Aşağıdaki hücre bir `q` modeli için Shannon kodunu kurar, bir `p` veri dağılımı altındaki beklenen uzunluğunu hesaplar ve çapraz entropinin yanında Kraft toplamını raporlar. Bu bölümdeki her iki kaynağı da eşleşen ve uyuşmayan kodlar altında sınıyoruz: tekdüze bir modelle eşleştirilmiş ikili kesirli kaynak ve $Q = (0.2, 0.5, 0.3)$ ile eşleştirilmiş örnek $P$ dağılımımız.

<!--en:cafef30b-->
Eşleşen iki satır elle yaptığımız hesapları yeniden üretir: burada `CE2` entropiye eşittir ve beklenen uzunluklar $1.75$ ile $1.6$ bittir. Uyuşmayan satırlar ise yanlış model kullanmanın maliyetini ortaya koyar. $Q$ modelinden bir Shannon kodu kurmak $3, 1, 2$ uzunluklarını verir ve farkında olmadan en uzun kod sözcüğünü $P$'nin en sık görülen sembolüne atar. $P$'den gelen veriler üzerinde sembol başına ortalama $2.3$ bit harcayarak :eqref:`eq_mdl-wrong-code-length` ile öngörülen $1.867 \leq 2.3 < 2.867$ aralığının tam içine düşer. Tekdüze kod ikili kesirli kaynağın her sembolüne iki bit atar; hiçbir yuvarlama yapılmadığı için alt sınır eşitlikle sağlanır ve $2.0 = 1.75 + 0.25$ bit, entropi ile $0.25$ bitlik KL ıraksamasına temiz biçimde ayrılır. Son olarak Kraft sütunu her kodun ne kadar bütçeyi kullanmadan bıraktığını gösterir: ikili kesirli kaynak için sıfır, $P$'nin Shannon kodu için $0.1875$ ve $Q$ modelinden kurulan kod için $0.125$.

<!--en:9a10ed87-->
İnce bir noktaya dikkat edin: :eqref:`eq_mdl-wrong-code-length` ile verilen sınır $Q$ modelinden kurulabilecek her koda değil, özel olarak $Q$ modelinin Shannon koduna uygulanır. $Q$ için Huffman kodu $2, 1, 2$ uzunluklarına sahiptir, Kraft bütçesinin tamamını harcar ve $P$'den gelen veriler üzerinde ortalama yalnızca $1.2 + 0.3 + 0.2 = 1.7 < 1.867$ bit tüketir. Burada hiçbir çelişki yoktur: bu kodun ima ettiği dağılım $Q$ değil $(\tfrac14, \tfrac12, \tfrac14)$ dağılımıdır ve bu ikili kesirli dağılım tesadüfen $P$'ye daha yakın durur. :eqref:`eq_mdl-code-length-decomp` ile gösterildiği gibi bir kodun fazlalık uzunluğu yalnızca ima ettiği dağılıma ve harcanmamış bütçesine bağlıdır; $Q$ yalnızca ürettiği kod sözcüğü uzunlukları üzerinden etki eder.

<!--en:28b96ce2-->
## Akış Kodları ve Betimleme Uzunluğu

<!--en:7242c1d1-->
Bir sembol kodu her sembolde bir yuvarlama cezası öder. Şimdi mesaj başına yalnızca bir kez yuvarlama yapan bir kod kuracak, onu doğrudan bir dil modeline bağlayacak ve ardından modelin kendisini betimleme maliyetinin nasıl hesaba katılacağını soracağız.

<!--en:12d7fa0c-->
### Aritmetik Kodlama

<!--en:5949bb80-->
Sembolleri bloklar halinde kodlamak sembol başına yuvarlama kaybını ortadan kaldırır, ancak doğrudan kombinatoryal bir duvara çarpar: $100$ ikili sembolden oluşan bloklar için bir kod kitabı depolanamayacak kadar büyük olan $2^{100}$ kayıt gerektirir. Asıl istediğimiz şey, arama tablosu olmadan blok kodunun verimliliğine ulaşmaktır: mesajın kendisinden anlık olarak hesaplanan, tüm mesaj için tek bir kod sözcüğü. Bu tür kodlara *akış kodları* denir ve *aritmetik kodlama* :cite:`Rissanen.1976,Witten.Neal.Cleary.1987` bunun klasik inşasıdır. Bir kod sözcüğünü tablodan aramak yerine aritmetik kodlama mesajı $[0, 1)$ aralığının bir alt aralığı olarak temsil eder. :numref:`fig_mdl-arith-intervals`, $q(\texttt{a}) = 0.9$ çarpık kaynağımızın ürettiği ve gerçek model altında kodlanan on sembollü `aaaaaaaaba` mesajı üzerinde bu fikri gösterir.

<!--en:2c139e91-->
![$q(\texttt{a}) = 0.9$ modeli altında aaaaaaaaba mesajının aritmetik kodlaması. (a) Her sembol mevcut aralığı modelin ona ayırdığı alt aralığa daraltır; on sembol sonunda kalan genişlik mesajın olasılığı olan $w = 0.9^9 \cdot 0.1 = 0.0387$ değeridir. (b) Son aralık, bütünüyle kendi içinde kalan bir ikili kesirli aralıkla kodlanır. Onunla kesişen $2^{-5}$ uzunluğundaki iki ikili kesirli aralıktan hiçbiri tamamen içeri sığmazken, $0.390625$ ile $0.40625$ arasındaki $2^{-6}$ uzunluğundaki aralık tamamen içeri sığar. İkili adresi olan 011001 kod sözcüğüdür: şaşırtıcılığı $4.69$ bit olan bir mesaj için altı bit.](../img/mdl-it-arith-intervals.svg)

<!--en:cd063fac-->
Kodlayıcı başlangıçta $[0, 1)$ olan mevcut bir aralığı takip eder. Bir sonraki $x_i$ sembolünü kodlamak için mevcut aralığı olası her sembole bir dilim düşecek biçimde, genişlikleri modelin $q(\cdot \mid x_{<i})$ koşullu olasılıklarıyla orantılı olacak şekilde parçalar ve yalnızca gerçekten gerçekleşen sembole karşılık gelen dilimi tutar. Her adım aralık genişliğini gözlenen sembolün olasılığıyla çarpar; böylece $x_1, \ldots, x_n$ işlendikten sonra son aralığın genişliği şu olur:

<!--en:b3446d4e-->
bu değer tam olarak modelin mesajın tamamına atadığı olasılıktır. $n$ uzunluğundaki farklı mesajlar ayrık aralıklara düştüğünden, son aralığın içindeki herhangi bir nokta mesajı tek türlü belirler: aynı modeli yeniden çalıştıran bir kod çözücü iletilen sayının hangi dilimde kaldığını denetler, karşılık gelen sembolü çıktı olarak üretir ve kendi aralığını eşzamanlı olarak daraltır. Kod çözücünün ne zaman duracağını da bilmesi gerekir; bu ya $n$ değerini önceden bilerek ya da özel bir mesaj sonu sembolü ekleyerek sağlanır ve biz bu çerçeveleme maliyetini burada bir kenara bırakıyoruz. Geriye yalnızca son aralığın içindeki bir noktayı ikili tabanda belirtmek kalır; Kraft ispatındaki ikili kesirli aralıklar bunu temiz biçimde yapar.

<!--en:883afea4-->
$w$ genişliğindeki her aralık, $\ell = \lceil \log_2(1/w) \rceil + 1$ seçildiğinde $2^{-\ell}$ uzunluğunda bir ikili kesirli aralığı kesin olarak içerir. Neden? Çünkü bu seçim $2^{-\ell} \leq w/2$ koşulunu sağlar; böylece aralığın sol uç noktasında veya onun sağında kalan ilk $2^{-\ell}$ tam katı aralığın sol yarısına düşer ve oradan başlayan $2^{-\ell}$ uzunluğundaki ikili kesirli aralık sağ uç noktayı aşamaz. :numref:`fig_mdl-arith-intervals` içindeki (b) paneli her iki durumu da gösterir: $2^{-5}$ uzunluğundaki ikili kesirli aralıklar son aralığın sınırlarından dışarı taşarken, $2^{-6}$ uzunluğundaki bir aralık bütünüyle içeri sığar. $\ell < \log_2(1/w) + 2$ olduğundan ortaya çıkan kod sözcüğü uzunluğu şu eşitsizliği sağlar:

<!--en:0189a65d-->
yani mesaj, model altındaki toplam şaşırtıcılığı artı en fazla iki ek bitle (bilinen bir $n$ mesaj uzunluğu için) kodlanır. Yuvarlama artık sembol başına bir kez değil, tüm mesaj için yalnızca bir kez yapılır. Üstelik $n$ uzunluğundaki farklı mesajlara ait kod sözcükleri ayrık mesaj aralıklarının içindeki ikili kesirli aralıkları belirlediğinden, Kraft ispatının ilk yarısı uyarınca mesajlar üzerinde bir önek kodu oluştururlar. Dolayısıyla entropi alt sınırı tekil sembollerde olduğu gibi tüm mesajlar için de geçerlidir: hangi modeli seçersek seçelim beklenen kod uzunluğu mesajın entropisinin altına asla inemez.

<!--en:1078c72e-->
Bu aralık daraltma yordamını `aaaaaaaaba` üzerinde çalıştıralım ve uzunluğunu sembol bazlı Shannon koduyla karşılaştıralım. Aşağıdaki hücre aralığı izler, ikili kod sözcüğünü çıkarır, ikili kesirli aralığının son aralığın içine sığdığını doğrular ve her iki bit sayısını yazdırır.

<!--en:ffb39522-->
$0.0387$ son genişliği beklendiği gibi $0.9^9 \cdot 0.1$ çarpımıyla eşleşir. Mesajın şaşırtıcılığı $4.69$ bittir ve aritmetik kodlama onu $6$ bitte (`011001`) saklarken, sembol bazlı Shannon kodu ucuz dokuz `a` sembolünün her birine bir tam bit harcadığı için $13$ bite ihtiyaç duyar. Bu özel dizgi kaynağın ortalama bileşimine (dokuz `a` ve bir `b`) sahip olduğundan şaşırtıcılığı $10\, H_2(0.9, 0.1) = 4.69$ bite eşittir; iki `b` içeren bir mesaj daha fazla bit gerektirirdi.

<!--en:954162c2-->
Yalın kayan noktalı daraltma yalnızca kısa mesajlar için çalışır. Genişlik her adımda bir $q$ çarpanıyla küçüldüğünden, yaklaşık yüz sembolden sonra iki uç nokta çift hassasiyetli bir kayan nokta sayısının $53$ bitlik anlamlı kısmında ayırt edilemez hale gelir (Alıştırma :exref:`ex_mdl-information-theory-exact-arithmetic-coding`). Pratik aritmetik kodlayıcılar bunu sabit genişlikli tam sayı aritmetiği kullanarak ve iki uç nokta baş bitlerde uzlaştığı anda bu bitleri dışarı verip çalışma aralığını tam hassasiyete yeniden ölçekleyerek çözer :cite:`Witten.Neal.Cleary.1987`. Yeniden ölçeklemeyle bir mesaj istendiği kadar uzun olabilir ve iki bitlik ek yük sembol başına sıfırlanır: $n$ sembollü bir metin, modelin bit cinsinden ortalama log-kaybının $n$ katı uzunlukta saklanır.

<!--en:6df165bd-->
### Sıkıştırıcı Olarak Dil Modeli

<!--en:9fd24f67-->
Aritmetik kodlamada hiçbir adım sembollerin bağımsız olduğunu varsaymadı. Kodlayıcı ile kod çözücü sonlu hassasiyette sonraki sembol olasılıklarını bit bit aynı hesapladığı sürece herhangi bir $q(\cdot \mid x_{<i})$ koşullu modeli aralık daraltmayı sürebilir. Otoregresif bir dil modelini bir aritmetik kodlayıcıyla eşleştirdiğinizde kayıpsız bir sıkıştırıcı elde edersiniz: ortak bir belirteçleyici, model ve kodlayıcı verildiğinde her belge model altındaki toplam şaşırtıcılığı artı en fazla iki bite sıkıştırılır. (Pratik bir dosya biçimi küçük bir çerçeveleme ek yükü getirir ve modelin kendisi önceden sabitlenmişse her iki tarafın da modele halihazırda sahip olması gerekir.)

<!--en:4008e618-->
Çalışırken anlık olarak öğrenen en yalın model bir sayma modelidir. *Uyarlamalı $m$. mertebe model*, her karakteri hemen öncesindeki $m$ karakterden, yani kendi $s$ *bağlamından* yararlanarak şu formülle tahmin eder:

<!--en:e394b247-->
burada $c(s, x)$ o ana kadar $x$ karakterinin $s$ bağlamını kaç kez izlediğini sayar, $c(s) = \sum_x c(s, x)$ ise $s$ bağlamının toplam sayısıdır ve $k$ alfabe büyüklüğüdür. Her sayıma $\tfrac12$ eklemek hiçbir karakterin sıfır olasılık almamasını (ki bu sonsuz bit gerektirirdi) garanti eder. Kritik nokta, modelin sayılarını her karakteri kodladıktan *sonra* güncellemesidir. Kod çözücü halihazırda kurtardığı karakterler üzerinde aynı güncellemeleri yaptığından, kodlayıcı ve kod çözücü tam eşzamanlı ilerler ve hiçbir model parametresinin iletilmesi gerekmez.

<!--en:2bab3136-->
Bu sıkıştırıcıyı *The Time Machine* üzerinde sınayalım. İlk hücre metni indirip küçük harfler ve boşluklara temizler, ardından karakter başına bit cinsinden uyarlamalı kod uzunluğunu hesaplayan bir fonksiyon tanımlar.

<!--en:aed24899-->
Ardından sıfırdan dörde kadar olan bağlam uzunluklarını değerlendiriyor ve en yüksek sıkıştırma düzeyindeki `zlib` ile karşılaştırıyoruz. Daha uzun bağlamlar sayımları dolduğunda daha iyi tahmin yapar, ancak öğrenmeleri gereken çok daha fazla sayım vardır; çıktı bu ödünleşimin nerede yön değiştirdiğini gösterir.

<!--en:a03802d4-->
Bağlam eklemek kod uzunluğunu bağlamsız durumdaki karakter başına $4.08$ bitten üç karakterlik bağlamda karakter başına $2.55$ bite düşürerek `zlib` kütüphanesinin $2.84$ değerini geride bırakır. Ne var ki dördüncü bir karakter eklemek kazanımı tersine çevirir: $4$. mertebe model karakter başına $2.78$ bite geri tırmanır. Olası $27^4 \approx 530{,}000$ bağlamının büyük çoğunluğu romanda modelin sonraki karakter olasılıklarını öğrenemeyeceği kadar nadir görülür ve bu sayımlar ısınırken harcanan her fazladan bit doğrudan dosyaya yazılır.

<!--en:3ac9df46-->
Buna karşılık hiç bağlam olmadığında öğrenilecek çok az şey vardır. Çıktının ilk satırı romanın deneysel harf frekanslarının entropisini karakter başına $4.078$ bit olarak raporlar; bu değer bağlamsız bir kodlayıcının söz konusu frekansları önceden bilmesi halinde ulaşacağı orandır. $0$. mertebe model sıfırdan başlar ve son satır bu frekansları öğrenmenin tam maliyetini ölçer: karakter başına yalnızca $0.0011$ bit ya da tüm kitap boyunca $183$ bit. $26$ harf frekansını öğrenmek ucuzdur; yarım milyon bağlamı öğrenmek ise değildir. (Nat ve şaşkınlık sütunlarına :numref:`subsec_mdl-perplexity` içinde geri döneceğiz.)

<!--en:a0cf9fba-->
Uyarlamalı bir model, öğrenirken dosyanın başlarında kötü tahmin yapma pahasına parametre göndermekten kaçınır. Önceden eğitilmiş bir model ise tam tersi ödünleşimi seçer: ağırlıkları bir kez paylaşılmış olmak kaydıyla her dosyayı daha ilk bayttan itibaren iyi sıkıştırır. :citet:`Deletang.Ruoss.Duquenne.ea.2023` bu ödünleşimi 70 milyar parametreli bir dil modeliyle gösterir. Modelin sonraki belirteç olasılıklarıyla bir aritmetik kodlayıcıyı sürmek ImageNet görüntü yamalarını ham boyutlarının $43.4\%$ düzeyine (PNG için $58.5\%$) ve LibriSpeech ses kayıtlarını $16.4\%$ düzeyine (FLAC için $30.3\%$) sıkıştırır. Bu rakamlar modelin kendisini dışarıda bırakır: parametre başına iki baytla ağırlıklar her biri $1$ GB olan veri kümelerine karşılık $140$ GB yer kaplar ve model boyutu hesaba katıldığında standart çözücü-kodlayıcıları artık geçemez.

<!--en:ee707b01-->
### Minimum Betimleme Uzunluğu

<!--en:a2db1bd7-->
*The Time Machine* deneyimizde her uyarlamalı model ilerledikçe sayılarını öğrenmenin bedelini ödedi. Bu maliyeti kaldırdığınızda sıralama tamamen tersine döner: önce tüm romandan sayımları toplar ve ardından aynı romanı bu sayımlarla puanlarsak mertebe $4$ mertebe $3$'ü, mertebe $5$ mertebe $4$'ü geçer ve bu böyle sürer; çünkü daha büyük bir arama tablosu metni kolayca ezberleyebilir (Alıştırma :exref:`ex_mdl-information-theory-adaptive-compression`). Yalnızca geriye dönük bakışla veriye ne kadar iyi uyduğuna göre değerlendirildiğinde daha zengin bir model asla kaybetmez. Oysa modele halihazırda sahip olmayan bir alıcıya önce modelin betimlemesi gönderilmelidir. *Minimum betimleme uzunluğu* (MDL) ilkesi, model ile verinin birlikte toplam kod uzunluğunu en küçükleyen $\mathcal{M}$ modelini seçerek bu ikilemi çözer:

<!--en:024a6e2e-->
burada $L(\mathcal{M})$ modeli belirtmek için gereken bit sayısı, $L(\mathcal{D}\mid\mathcal{M})$ ise $\mathcal{D}$ verisinin o model altındaki log-kaybıdır ve önceki alt bölümler uyarınca bit cinsinden kod uzunluğudur. MDL altında daha karmaşık bir model yalnızca betimleme maliyetinden daha fazla biti veri üzerinde tasarruf ettiriyorsa tercih edilir. Bu anlamda MDL, Occam'ın usturasının bit cinsinden nicelleştirilmiş halidir. Üstelik model betimlemesi $L(\mathcal{M}) = -\log_2 P(\mathcal{M})$ aracılığıyla bir önsel dağılımdan geldiğinde, toplamı en küçüklemek eksi log-önsel ile eksi log-olabilirliğin toplamını en küçüklemek demektir; dolayısıyla MDL maksimum sonsal tahminle (:numref:`subsec_mdl-map`) çakışır.

<!--en:766e626a-->
Basit bir yazı-tura örneği her iki terimi de somutlaştırır. $n = 1{,}000$ atışın $600$ tura ürettiğini varsayalım. Adil para hipotezi $\mathcal{M}_0$ iletilecek hiçbir parametre içermez ve her atışı $1$ bitte kodlayarak $L(\mathcal{D} \mid \mathcal{M}_0) = 1{,}000$ bit verir. Hileli para hipotezi $\mathcal{M}_1$ ise önce kendi $\theta$ tura olasılığını iletmek zorundadır ve bu da sonlu bir hassasiyet seçmeyi gerektirir. $n$ atıştaki örneklem tura oranı $1/\sqrt{n}$ ölçeğinde dalgalandığından, $\theta$ sayısının $1/\sqrt{n}$ düzeyinden daha ince basamaklarını göndermek örnekleme gürültüsünü betimlemek uğruna bit israf eder (Alıştırma :exref:`ex_mdl-information-theory-two-part-coin`). $(0, 1)$ üzerinde $1/\sqrt{n}$ aralıklı bir ızgarada $\sqrt{n}$ nokta bulunur; dolayısıyla en yakın ızgara noktasını belirtmek $L(\mathcal{M}_1) = \log_2 \sqrt{n} = \tfrac12 \log_2 1{,}000 \approx 5$ bit tutar. $\theta$ verildiğinde veri $L(\mathcal{D} \mid \mathcal{M}_1) \approx 1{,}000\, H_2(0.6, 0.4) = 971$ bit alır ve toplamda $976 < 1{,}000$ bit elde edilir. Bu nedenle MDL hileli parayı seçer: parametreye $5$ bit harcamak veri üzerinde $29$ bit kazandırır. Yalnızca $520$ tura gözlemlemiş olsaydık veri tasarrufu yalnızca $1.2$ bit kalır, $5$ bitlik parametre maliyetinin altında düşer ve MDL adil parayı korurdu. Gerçel parametre başına bu biçimde $\tfrac12 \log_2 n$ bit fatura kesmek *Bayes bilgi ölçütü* olarak bilinir.

<!--en:62628466-->
Aslında *The Time Machine* deneyimiz halihazırda MDL uyguluyordu. Uyarlamalı kod uzunluğu, modeli öğrenme maliyeti doğrudan bit akışının içine katlanmış olarak verinin geçerli ve eksiksiz bir betimlemesidir. $0$. mertebe model için bu öğrenme maliyeti çok küçüktür: $26$ serbest harf frekansının her biri için $\tfrac12 \log_2 n \approx 8.7$ bit yazmak yaklaşık $226$ bit öngörür ki bu da gerçekte gözlemlediğimiz $183$ bite oldukça yakındır (ölçüt yalnızca başat asimptotik terimi tutar). $4$. mertebe modelde ise gözlenen her bağlam için ayrı bir dağılım öğrenmek dördüncü bağlam karakterinin sağladığı tasarruftan daha fazla bite mal olmuş, bu yüzden uyarlamalı kod uzunluğu kendiliğinden mertebe $3$'ü tercih etmiştir.

<!--en:df77b7eb-->
Yalın bir parametre sayımının burada hedefi fena halde ıskalayacağına dikkat edin. $4$. mertebe model biçimsel olarak $27^4 \cdot 26 \approx 14$ milyon serbest frekansa sahiptir; her biri $8.7$ bitten hesaplandığında Bayes bilgi ölçütü, karakter başına sekiz bitlik sıkıştırılmamış hali yalnızca $1.4$ milyon bit tutan bir roman için $120$ milyon bitlik ceza keserdi. Parametre saymaya dayalı asimptotikler verinin parametre sayısından katbekat fazla olduğunu varsayar. Gerçekte ise bu dört karakterlik bağlamların büyük çoğunluğu hiç ortaya çıkmaz ve uyarlamalı kod onlar için hiçbir bedel ödemez. Modern sinir ağları da dahil olmak üzere bir modelin veriden daha çok parametresi olduğunda anlamını koruyan betimleme uzunluğu uyarlamalı kod uzunluğudur.

<!--en:10ecbb25-->
## Entropi Hızı ve Tipik Diziler

<!--en:f8fc4d86-->
Şimdiye dek modeli verili kabul edip kodunun uzunluğunu ölçtük. Şimdi soruyu tersine çeviriyoruz: bellekli bir kaynak için *mümkün olan en iyi* modelin kodu ne kadar kısa olabilir?

<!--en:07d8aed1-->
### Entropi Hızı

<!--en:b2290da5-->
Bağımsız semboller için temel sıkıştırma tabanı tek sembol entropisidir. Gerçek metinler ise bağımlılıklarla doludur: İngilizcede `q` ardından `u` gelir ve `th` ardından `z` harfine kıyasla çok daha sık `e` veya `a` gelir. Bellekli kaynakları çözümlemek için $X_1, X_2, \ldots$ dizisinin *durağan* olduğunu, yani herhangi bir sembol blokunun bileşik dağılımının zamanda kaydırıldığında değişmediğini varsayalım.

<!--en:3470695a-->
:numref:`subsec_mdl-joint-conditional-entropy` içinde tanıtılan bileşik ve koşullu entropilerden yararlanıyoruz. Bu bölümün geri kalanında $H$ rastgele değişkenler için bit cinsinden entropiyi gösterirken, $H_2(p_1, \ldots, p_k)$ açık bir olasılık vektörünün ikili entropisini göstermeye devam eder. $H(X_1, \ldots, X_n)$ bileşik entropisi $n$ sembollü bir blokun tamamını tek bir rastgele değişken gibi ele alırken, $H(X_n \mid X_{<n}) = \mathbb{E}\big[-\log_2 p(X_n \mid X_{<n})\big]$ koşullu entropisi mümkün olan en iyi sonraki sembol tahmin edicisinin, yani bizzat gerçek kaynağın beklenen log-kaybını ölçer. $H(X, Y) = H(X) + H(Y \mid X)$ zincir kuralını art arda uygulamak blok entropisini koşullu entropilerin toplamına ayırır: $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$. Kaynağın *entropi hızı*, limit koşullu entropi ya da eşdeğer olarak uzun blokların sembol başına limit entropisidir:

<!--en:26d85e27-->
Blok entropisi $n$ koşullu entropinin toplamı olduğundan, ilk ifade ikincide limiti alınan terimlerin akan ortalamasıdır. Herhangi bir durağan kaynak için her iki limit de mevcuttur, birbiriyle çakışır ve $\tfrac1n H(X_1, \ldots, X_n)$ monoton biçimde $H_{\textrm{rate}}$ değerine azalır :cite:`Cover.Thomas.1999`; bu olguları burada hazır kabul ediyoruz. Sezgisi açıktır: koşullandırma entropiyi asla artırmaz (:numref:`sec_mdl-information_theory`), dolayısıyla bağlama eklenen her sembol sonraki sembol belirsizliğini yalnızca azaltabilir ve artmayan bir dizinin akan ortalaması da artmayandır. Semboller bağımsız ve özdeş dağılımlı olduğunda her iki limit de hemen $H(X_1)$ değerine indirgenir.

<!--en:110a8af0-->
İki durumlu bir Markov zinciri belleğin bu tabanı ne kadar güçlü düşürdüğünü gösterir. Zincirin `a` veya `b` ürettiğini, $0.9$ olasılıkla mevcut sembolünde kaldığını ve $0.1$ olasılıkla diğerine geçtiğini varsayalım. Simetri gereği her iki sembol eşit sıklıkta görülür, bu nedenle tek başına bakıldığında bir sembolün entropisi $H(X_1) = 1$ bittir. Oysa bir önceki sembol verildiğinde sonraki sembol $0.1$ geçiş olasılıklı hileli bir para gibi davranır; dolayısıyla $H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.47$ bit olur ve daha geriye bakmak yeni bir bilgi eklemez. Yalnızca bellek bile temel tabanı sembol başına $1$ bitten $0.47$ düzeyine indirir (Alıştırma :exref:`ex_mdl-coding-compression-markov-entropy-rate` genel asimetrik iki durumlu zinciri çözümler).

<!--en:40b24564-->
Herhangi bir durağan kaynak için tek türlü çözülebilir hiçbir kod sembol başına ortalama $H_{\textrm{rate}}$ bitten daha az harcayamaz. Gerçekten de $n$ sembollü bloklara yönelik her kod, $n$ sembollü bloklar alfabesi üzerinde bir sembol kodudur; (McMillan teoremi aracılığıyla tek türlü çözülebilir kodlara genişletilen) entropi sınırı uyarınca blok başına en az $H(X_1, \ldots, X_n)$ bit harcamalıdır ve monotonluk $H(X_1, \ldots, X_n) \geq n H_{\textrm{rate}}$ eşitsizliğini garanti eder.

<!--en:43464c11-->
En az bunun kadar önemli bir nokta da bu tabana ulaşılabilir olmasıdır. Kaynağın gerçek koşullu olasılıklarıyla sürülen bir aritmetik kodlayıcı :eqref:`eq_mdl-arith-bound` uyarınca mesajın şaşırtıcılığı artı iki bitten kesin olarak daha az bit harcar. $n$ sembollü bir blokun kendi dağılımı altındaki beklenen şaşırtıcılığı $H(X_1, \ldots, X_n)$ olduğundan, kodlayıcı sembol başına ortalama $\tfrac1n H(X_1, \ldots, X_n) + \tfrac2n$ bitten az harcar ve bu değer $n$ büyüdükçe $H_{\textrm{rate}}$ sınırına yakınsar.

<!--en:185fc9ad-->
Klasik bir deneyde Shannon insanlardan basılı İngilizce metinlerdeki bir sonraki harfi tahmin etmelerini istemiş ve İngilizcenin entropi hızının kabaca karakter başına $0.6$ ile $1.3$ bit arasında uzandığı sonucuna varmıştır :cite:`Shannon.1951`; bu aralık tekdüze rastgele harfler ve boşluklar için gereken $\log_2 27 = 4.75$ bitten çok daha düşüktür. Çalışan herhangi bir sıkıştırıcının entropi hızı üzerinde bir *üst* sınır kurduğuna dikkat edin: $3$. mertebe sayma modelimizin karakter başına $2.55$ bit değeri böyle bir üst sınırdır, buna karşılık hiçbir sıkıştırıcı tek başına bir alt sınır kanıtlayamaz. Bölüm girişine dönersek, karakter başına $1.2$ nat kayba sahip bir dil modeli karakter başına $1.73$ bite ulaşır; bu değer sayma modelimizin $2.55$ sonucunun oldukça altında, ama yine de Shannon aralığının üst sınırının üzerindedir.

<!--en:15c6674d-->
Günümüzdeki en iyi üst sınırlar büyük dil modellerinden gelir. Bir aritmetik kodlayıcıyı süren :citet:`Deletang.Ruoss.Duquenne.ea.2023` modeli Wikipedia metinlerini bayt başına bir bitin altına, Shannon aralığının içine sıkıştırır. Bunu İngilizcenin entropi hızı olarak okumadan önce üç çekinceyi akılda tutmak gerekir: modelin boyutu hesaba katılmamıştır, test metninin bir kısmı eğitimde görülmüş olabilir ve Wikipedia işaretlemesinin bir baytı Shannon'ın $27$ harfli alfabesinin bir sembolü değildir. Gerçek hızın bu sınırların ne kadar altında yattığını kimse bilmiyor.

<!--en:58e85772-->
### Tipik Diziler

<!--en:294b934f-->
Şimdiye kadar *ortalama* kod uzunluklarını sınırladık. Peki tek bir uzun mesaj neye benzer ve gerçekte kaç tane olası mesaj vardır? Bu soruyu yanıtlamak entropiyi ikinci bir açıdan, olası mesajlar kümesini sayan bir üs olarak aydınlatır. Bölümün geri kalanındaki hiçbir şey bu alt bölüme dayanmadığından ilk okumada atlayabilirsiniz. Sayıları somut tutmak için $n = 200$ uzunluğundaki mesajlarda $0.3$ olasılıkla $1$ değerini alan bağımsız ikili sembolleri ele alalım.

<!--en:20a6fea0-->
Tek başına en olası mesaj tümü sıfırlardan oluşan mesajdır ve olasılığı $0.7^{200} = 2^{-103}$ değeridir. Beklenen sayı olan $60$ adet bir içeren bir mesajın olasılığı $0.3^{60}\, 0.7^{140} = 2^{-176.3}$ olup $H = H_2(0.3, 0.7) = 0.881$ bit olmak üzere $2^{-nH}$ değerine eşittir; bu türden $\binom{200}{60} = 2^{172.2}$ mesaj vardır. Öte yandan toplam dizgi sayısı $2^{195.9}$ dizgiyle $100$ adet birde zirve yapar, ancak bunların her birinin olasılığı $2^{-225}$ olduğundan hepsi bir arada toplam olasılık kütlesinin yalnızca $2^{-29}$ kadarını taşır. Mesajların çoğu olası değildir ve en olası mesaj da temsil edici değildir.

<!--en:63c5375f-->
$x_1, \ldots, x_n$ dizisini $x_{1:n}$ ile yazalım. Semboller bağımsız olduğundan sembol başına şaşırtıcılık, her birinin beklentisi $H = H_2(P)$ olan bağımsız ve özdeş dağılımlı rastgele değişkenlerin bir örneklem ortalamasıdır. Büyük sayılar yasası gereği bu örneklem ortalaması olasılıkta kendi beklentisine yakınsar:

<!--en:eae91cc4-->
Dolayısıyla herhangi bir sabit $\delta > 0$ toleransı için uzun bir mesajın şaşırtıcılığı bire yaklaşan olasılıkla $nH$ bitin $n\delta$ komşuluğunda yer alır. Bu olgu *asimptotik eşbölüşüm özelliğidir* (AEP) ve yakaladığı mesajlar $\delta$ toleransındaki *tipik kümeyi* oluşturur:

<!--en:0b29f1d0-->
**Önerme (AEP).** *İkili entropisi $H$ olan sonlu bir alfabe üzerindeki $P$ dağılımından bağımsız $X_1, \ldots, X_n$ çekilişleri verilsin ve $\delta > 0$ olsun. Bu durumda: (i) $n \to \infty$ iken $P(A_\delta) \to 1$; (ii) her $x_{1:n} \in A_\delta$ için $2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$ sağlanır; ve (iii) $|A_\delta| \leq 2^{n(H+\delta)}$ iken $P(A_\delta) \geq 1-\eta$ sağlandığı her durumda $|A_\delta| \geq (1-\eta)\,2^{n(H-\delta)}$ geçerlidir.*

<!--en:ab5df52d-->
**İspat.** (i) şıkkı doğrudan :eqref:`eq_mdl-aep` bağıntısından çıkar, (ii) şıkkı ise yalnızca $A_\delta$ kümesini tanımlayan eşitsizliğin üstelini alır. (iii) şıkkı için (ii) içindeki sınırları $A_\delta$ kümesinin tüm elemanları üzerinden toplamak $1 \geq P(A_\delta) > |A_\delta|\, 2^{-n(H+\delta)}$ ve $1 - \eta \leq P(A_\delta) < |A_\delta|\, 2^{-n(H-\delta)}$ eşitsizliklerini verir; her iki büyüklük sınırı da buradan doğrudan çıkar. $\blacksquare$

<!--en:59f217fc-->
Üstel ölçekte bakıldığında olasılık kütlesinin neredeyse tamamı, her biri kabaca $2^{-nH}$ olasılıkla gerçekleşen kabaca $2^{nH}$ tipik dizi üzerinde yoğunlaşır. Buradaki "kabaca" ifadesinin sonlu uzunluklarda oldukça büyük olan bir $2^{\pm n\delta}$ çarpanını gizlediğini unutmayın: $n = 200$ ve $\delta = 0.1$ için bu esneklik payı $2^{20}$ değeridir.

<!--en:76eec4c5-->
AEP doğrudan Shannon'ın kaynak kodlama teoremine götürür :cite:`Shannon.1948,Cover.Thomas.1999`. Sıkıştırmak için $A_\delta$ içindeki her diziye $\lceil n(H+\delta) \rceil$ bitlik sabit uzunluklu bir dizin numarası atayın ve tipik olmayan her mesajda başarısızlık bildirin. Kaynak sembolü başına harcanan bit sayısına kodun *hızı* denir; burada hız (yuvarlama farkına kadar) $H + \delta$ düzeyindedir ve başarısızlık olasılığı $P(A_\delta^c) \to 0$ olur. $\delta > 0$ istendiği kadar küçük seçilebildiğinden $H$ üzerindeki her hıza ulaşılabilir. (Tipik olmayan mesajlar için başa tek bir bayrak biti ekleyip sıkıştırılmamış kopyaya geri dönmek, aynı asimptotik hızda kodu tam kayıpsız yapar.) Tersine, $R < H$ hızlı herhangi bir sabit uzunluklu kodun yalnızca $2^{nR}$ kod sözcüğü vardır, dolayısıyla en fazla $2^{nR}$ mesajdan oluşan bir $B$ kümesini temsil edebilir. $\delta < H - R$ seçtiğimizde şunu buluruz:

<!--en:49e4c855-->
Böylece $H$ altındaki bir hızda çalışan her sabit uzunluklu kod bire giden olasılıkla başarısız olur. Aynı teorem $H$ yerine $H_{\textrm{rate}}$ konulduğunda durağan ergodik kaynaklar için de geçerlidir; bu genellemeyi burada ispatsız kabul ediyoruz :cite:`Cover.Thomas.1999`.

<!--en:e4a77ede-->
Bernoulli kaynağımız için tipik kümeyi *tam olarak* sayabiliriz, çünkü aynı $j$ sayıda bir içeren tüm mesajlar aynı olasılığı paylaşır. Aşağıdaki hücre tüm $2^{200}$ ikili dizgiyi $j$ değerine göre gruplar, $\delta = 0.1$ düzeyinde tipiklik koşulunu sağlayan grupların sayılarını ve olasılıklarını toplar ve ortaya çıkan büyüklüğü $2^{nH} = 2^{176.3}$ ölçütüyle karşılaştırır.

<!--en:09a50fc0-->
$44$ ile $76$ arasında bir içeren $2^{188.8}$ tipik dizgi, tüm ikili dizgilerin yalnızca $2^{11}$ içinde birini oluşturur ama birlikte $0.989$ olasılık taşır. Sayıları $2^{nH}$ değerini birkaç bin kat aşar; çünkü $\delta = 0.1$ toleransı $60$ civarındakilerden çok daha kalabalık olan $76$ adede kadar bir içeren dizgileri de kabul eder; yine de büyüklük önermenin $0.989 \cdot 2^{156.3}$ ile $2^{196.3}$ sınırlarının rahatça içinde kalır. Ne kadar temiz ayrıldıklarını görmek için hem olasılığı hem de dizgi oranını $j$ değişkeninin fonksiyonu olarak çizelim.

<!--en:9416aadf-->
İki eğri birbirinden çok uzakta zirve yapar. Olasılık kütlesi dizgilerin tüm olasılıkların yalnızca $2^{-28}$ oranındaki payını oluşturduğu $j = 60$ noktasında zirve yaparken, dizgi sayısı toplam olasılıklarının yalnızca $2^{-29}$ olduğu $j = 100$ noktasında zirve yapar. Tek başına en olası dizgi ($j = 0$, tümü sıfır) $2^{-103}$ olasılığa sahiptir ve grafiğin tamamen dışına düşer. Tipik diziler ne en olası dizgilerdir ne de sayıca en kalabalık olanlar; sayı ile bireysel olasılığın çarpımının en büyük olduğu dar kuşakta yaşarlar.

<!--en:d41f6833-->
Tipik küme ispatlar için güçlü bir araç olsa da pratik bir kodlayıcı olarak hantaldır. Onu doğrudan dizinlemek her tipik dizgi için $nH = 176.3$ değerinin $13$ bit üzerinde $189$ bit harcar ve yaklaşık yüz mesajdan birinde başarısız olur. Buna karşılık gerçek modelle yapılan aritmetik kodlama tam kayıpsızdır ve :eqref:`eq_mdl-arith-bound` uyarınca ortalama $nH + 2 = 178.3$ bitin altında kalır. Tipik kümenin bize kazandırdığı şey geometrik sezgidir: uzun bir mesaj neredeyse kesin olarak kaynağın gerçek bileşimini yansıtır ve yaklaşık $2^{nH}$ mesaj bu bileşimi paylaşır.

<!--en:3d4f72a2-->
## Şaşkınlık

<!--en:afae362e-->
Uygulamada dil modelleri başarımlarını nadiren bir dosya boyutu olarak raporlar. Bunun yerine ayrılmış metin üzerinde tek bir sayı, *şaşkınlık* (perplexity) raporlarlar; bu büyüklük bu bölümdeki kod uzunluğunun yalnızca farklı bir birimde ifade edilmiş halidir.

<!--en:85ed9a5a-->
### Dallanma Çarpanı Olarak Şaşkınlık

<!--en:a9e52b6f-->
$n$ belirteçten oluşan bir metin ve $q(\cdot \mid x_{<i})$ sonraki belirteç olasılıklarını atayan bir model verildiğinde, nat cinsinden belirteç başına ortalama log-kayıp ve onun üsteli olan *şaşkınlık* :cite:`Jelinek.Mercer.Bahl.ea.1977` şöyle tanımlanır:

<!--en:74789041-->
Dağılım argümanları olmadan yazıldığında $\textrm{CE}$ modelin bu belirli metin üzerindeki deneysel kaybını gösterir; kaynaktan çekilen metinler üzerindeki beklentisi kaynak ile model arasındaki çapraz entropidir. İkinci ifade şaşkınlığın gözlenen belirteçlere atanan olasılıkların geometrik ortalamasının tersi olduğunu gösterir. :numref:`subsec_perplexity` içinde tanıtıldığı üzere şaşkınlık doğrudan *etkin dallanma çarpanı* olarak yorumlanır: her adımda olasılığını $k$ belirteç üzerine eşit dağıtan bir modelin şaşkınlığı $k$, deterministik bir dizi üzerindeki kusursuz bir tahmin edicinin şaşkınlığı ise $1$ olur.

<!--en:360635d7-->
:numref:`subsec_mdl-lm-compressor` içindeki *The Time Machine* sonuçları bunu karakter düzeyindeki metin üzerinde somutlaştırır. Hiçbir bilgisi olmayan bir model tüm $27$ sembol arasından tekdüze tahmin yürüterek $27$ şaşkınlık verirdi. Yalnızca harf frekanslarını öğrenmek şaşkınlığı $16.91$ düzeyine (karakter başına kabaca eşit olasılıklı $17$ seçeneğe) indirir, üç karakterlik bağlam kullanmak ise $5.84$ değerine çeker: ortalama olarak model bir sonraki karakter konusunda sizin altı yüzlü bir zar atışı konusundaki belirsizliğiniz kadar belirsizdir. Kodumuzun şaşkınlığı $2$ üzeri karakter başına bit olarak hesapladığına, :eqref:`eq_mdl-perplexity-def` ifadesinin ise $e$ üzeri karakter başına nat kullandığına dikkat edin; herhangi bir $b$ logaritma tabanı için $\textrm{PPL} = b^{\textrm{CE}_b}$ sağlandığından her ikisi de aynı sayıyı verir (Alıştırma :exref:`ex_mdl-information-theory-show-that-perplexity-does`).

<!--en:fd31f853-->
### Şaşkınlık Tabanı

<!--en:8315cbe8-->
Tıpkı kod uzunluğunun entropi hızının altına düşememesi gibi şaşkınlığın da temel bir tabanı vardır: durağan bir kaynak için beklenen şaşkınlık en az $2^{H_{\textrm{rate}}}$ düzeyindedir. $\textrm{CE}$ nat cinsinden, :eqref:`eq_mdl-entropy_rate` içindeki $H_{\textrm{rate}}$ ise bit cinsinden ölçüldüğünden ikisi arasındaki dönüşümü bir $\ln 2$ çarpanı sağlar.

<!--en:d2952965-->
**Önerme (şaşkınlık tabanı).** *$X_1, \ldots, X_n$ durağan bir kaynaktan çekilsin, $q$ herhangi bir model olsun ve $\textrm{CE}$ ile $\textrm{PPL}$ sırasıyla $q$ altında bu metin üzerindeki deneysel kayıp ve :eqref:`eq_mdl-perplexity-def` ile verilen şaşkınlık olsun. Bu durumda:*

<!--en:66160501-->
**İspat.** Herhangi bir $x_{<i}$ önekini sabitleyelim. $x_{<i}$ verildiğinde modelin beklenen sonraki belirteç kaybı gerçek $p(\cdot \mid x_{<i})$ koşullu dağılımı ile $q(\cdot \mid x_{<i})$ arasındaki çapraz entropidir ve bu büyüklük Gibbs eşitsizliği gereği en az kaynağın koşullu entropisi kadardır. Önekler üzerinden ortalama almak $\mathbb{E}[-\log q(X_i \mid X_{<i})] \geq \mathbb{E}[-\log p(X_i \mid
X_{<i})]$ verir. Bir dizinin log-olasılığı $\log p(x_{1:n}) = \sum_i \log p(x_i \mid x_{<i})$ biçiminde ayrıştığından, $i$ üzerinden toplayıp $n$ sayısına bölmek $\mathbb{E}[\textrm{CE}] \geq \tfrac{\ln 2}{n} H(X_1, \ldots, X_n) \geq
H_{\textrm{rate}} \ln 2$ eşitsizliğini verir; burada ikinci eşitsizlik sembol başına blok entropisinin monoton azalmasından çıkar. Son olarak $e^x$ dışbükey olduğundan Jensen eşitsizliği $\mathbb{E}[e^{\textrm{CE}}] \geq e^{\mathbb{E}[\textrm{CE}]}
\geq 2^{H_{\textrm{rate}}}$ sonucunu verir. $\blacksquare$

<!--en:57618e65-->
Kısacası hiçbir model ortalama anlamda kaynağın içsel rastgeleliğinin izin verdiğinden daha az şaşkın olamaz. Ölçeği kavramak için bir metnin entropi hızının İngilizce için Shannon aralığının içinde kalan bir değer olarak karakter başına bir bit olduğunu varsayalım. Bu durumda karakter düzeyindeki hiçbir model harf başına bir adil yazı-tura atışına karşılık gelen $2$ beklenen şaşkınlığın altına inemezdi ve $3$. mertebe sayma modelimizin $5.84$ sonucu bu tabanın oldukça üzerinde kalırdı. Gerçek metinlerde bu taban, yalnızca üst sınırlar aracılığıyla bildiğimiz entropi hızının kendisi kadar belirsizdir.

<!--en:278754d0-->
Önermenin bir *beklentiyi* sınırladığına özellikle dikkat edin; tek bir kısa metnin şaşkınlığı bu tabanın altına kolayca inebilir. Tabanı $2^H = 1.38$ olan ve $0.9$ olasılıkla `a` üreten kaynağımızı yeniden düşünün. Gerçek model altında bile on sembollü bir dizgi hiç `b` içermediği her durumda $1.38$ altında puan alır ve bu olay $0.9^{10} = 35\%$ olasılıkla gerçekleşir. Bu kaynaktan gelen uzun bir metinde bile şaşkınlık neredeyse yarı yarıya $2^H$ değerinin altına düşer, ancak bu fark metin uzadıkça sıfırlanır. Daha genel olarak gerçek modelle puanlanan ergodik bir kaynakta tek bir uzun metnin şaşkınlığı $n \to \infty$ iken $2^{H_{\textrm{rate}}}$ değerine yakınsar; bu olguyu hazır kabul ediyoruz.

<!--en:9b221863-->
### Belirteçleyiciler Arasında Şaşkınlık

<!--en:d878f4b9-->
Şaşkınlık belirteç başına ortalandığından değeri doğrudan belirteçleyiciye bağlıdır; bu nedenle iki model yalnızca aynı belirteçleyiciyi paylaştıklarında ham şaşkınlık üzerinden karşılaştırılabilir. :numref:`subsec_bits-per-byte` bu tuzağı üç belirteçleyici üzerinde gösterir ve toplam şaşırtıcılığı metindeki bayt sayısına bölerek sorunu çözer. Bu bölümün diliyle bu düzeltme yalnızca şaşkınlığı ham metnin birim uzunluğu başına kod uzunluğuna geri çevirir. $n_{\textrm{tok}}$ belirtece bölünmüş $n_{\textrm{char}}$ karakterlik bir metnin toplam kod uzunluğu $n_{\textrm{tok}} \log_2 \textrm{PPL}$ bittir ve şu bağıntıyı verir:

<!--en:917b7ae8-->
burada payda yalnızca metnin kendisine bağlıdır. 27 sembollü metnimizde olduğu gibi her karakter bir bayt olduğunda karakter başına bit değeri ana metinde kullanılan bayt başına bit değeriyle özdeştir.

<!--en:ff43d975-->
Kod uzunluğundan şaşkınlığa kadar bu bölümdeki her büyüklük tek bir hayati gereksinime dayanır: hem kodlayıcı hem de kod çözücü her sembol için modelin $q(x_i \mid x_{<i})$ olasılığını hesaplayabilmelidir. Bir üretici modelin çıktılarını gerçek veriyle karşılaştırırken olduğu gibi iki dağılıma yalnızca örneklemler üzerinden erişilebildiğinde böyle bir kod mevcut değildir. :numref:`sec_mdl-divergences-distances` ve :numref:`sec_mdl-test-functions-transport`, elimizde yalnızca örneklemler varken dağılımları karşılaştırmanın yollarını geliştirir.

<!--en:30ac03ff-->
## Özet

<!--en:b533a5e5-->
Bir modelin log-kaybı, doğru kodla eşleştirildiği anda bir dosya boyutudur. Sembol bazlı her önek kodu her kod sözcüğünü tam sayı bite yuvarlamak zorundadır ve bu da optimal beklenen uzunluğunu $H_2(P)$ ile $H_2(P) + 1$ bit arasına yerleştirir. Aritmetik kodlama mesaj başına yalnızca bir kez yuvarlama yaparak bu sembol başına cezayı ortadan kaldırır: otoregresif bir dil modeli de dahil olmak üzere herhangi bir sonraki sembol modeliyle sürüldüğünde bir diziyi toplam şaşırtıcılığı artı en fazla iki bite sıkıştırır. Uyuşmayan bir $Q$ modeli altında beklenen kod uzunluğu $\textrm{CE}_2(P, Q)$ çapraz entropisidir ve KL ıraksaması $P$ yerine $Q$ kullanmanın ek yükünü ölçer. *The Time Machine* üzerinde uyarlamalı bir $3$. mertebe sayma modeli metni karakter başına $2.55$ bite sıkıştırarak `zlib` kütüphanesini geçerken, mertebe $4$ daha nadir bağlamlarını öğrenmek için harcadığı bitler ek karakterin sağladığı tasarrufu aştığından daha kötü sonuç verir ve minimum betimleme uzunluğu ilkesini somutlaştırır. Bellekli durağan kaynaklar için tek türlü çözülebilir hiçbir kod sembol başına $H_{\textrm{rate}}$ entropi hızından daha az ortalama bit harcayamaz. Son olarak şaşkınlık bu kod uzunluğunun üstelidir: etkin bir dallanma çarpanı gibi davranır, $2^{H_{\textrm{rate}}}$ beklenen alt sınırına uyar ve farklı belirteçleyiciler arasında ancak karakter başına bit veya bayt başına bit birimine geri dönüştürüldükten sonra karşılaştırılabilir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:20e68d49-->
1. **McMillan teoremi.** Kod sözcüklerinin her uç uca eklenişi yalnızca tek bir biçimde ayrıştırılabiliyorsa bir kod tek türlü çözülebilirdir.
    1. $\{0, 01, 011\}$ kodunun tek türlü çözülebilir olduğunu ama öneksiz olmadığını gösterin ve Kraft eşitsizliğini sağladığını doğrulayın.
    1. Tek türlü çözülebilir her kodun :eqref:`eq_mdl-kraft` ile verilen Kraft eşitsizliğini sağladığını ispatlayın. İpucu: $\big(\sum_i 2^{-\ell_i}\big)^m$ ifadesini $m$ kod sözcüğünden oluşan tüm dizgiler üzerinde $2^{-(\textrm{total length})}$ terimlerinin toplamı olarak açın ve dizgileri $m \leq L \leq m \ell_{\max}$ olmak üzere $L$ toplam uzunluklarına göre gruplayın. Tek türlü çözülebilirlik toplam uzunluğu $L$ olan en fazla $2^L$ dizgiye izin verir, dolayısıyla toplam en fazla $m \ell_{\max}$ olur. $m$. dereceden kök alın ve $m \to \infty$ limitine geçin.
   :exlabel:`ex_mdl-coding-compression-mcmillan`

<!--en:87c2f9b7-->
1. **Huffman kodları.** Huffman algoritması :cite:`Huffman.1952`, en düşük olasılıklı iki sembolü tekrar tekrar olasılıklarının toplamına sahip tek bir sembolde birleştirip ardından her birleştirmenin iki üyesine $0$ ve $1$ atayarak bir önek kodu kurar.
    1. Algoritmayı $P = (0.6, 0.3, 0.1)$ ve $(0.4, 0.3, 0.2, 0.1)$ üzerinde çalıştırın. Her kodun kod sözcüğü uzunluklarını ve beklenen uzunluğunu Shannon kodu ve $H_2$ ile yan yana raporlayın.
    1. Huffman kodunun tüm önek kodları arasında en küçük beklenen uzunluğa sahip olduğunu ispatlayın. Önce optimal bir kodda $p_i > p_j$ koşulunun $\ell_i \leq \ell_j$ gerektirdiğini ve en uzun iki kod sözcüğünün aynı uzunlukta olup ağaçta kardeş yapraklar olarak seçilebileceğini gösterin. Ardından en düşük olasılıklı iki sembol olan $i, j$ ikilisini birleştirmenin, $\ell'$ birleştirilmiş kodun uzunlukları olmak üzere $\mathbb{E}[\ell] = \mathbb{E}[\ell'] + p_i + p_j$ bağıntısıyla problemi bir sembol küçülttüğünü gösterin. Tümevarımla sonucu tamamlayın. İpucu: iki kod sözcüğünün yerini değiştirin ve beklenen uzunlukları karşılaştırın.
    1. $0.9$ olasılıkla `a` üreten kaynak için her sembol kodunun sembol başına en az bir bit harcadığını gösterin. Ardından sembol *çiftlerini* dört sembollü bir kaynak olarak Huffman algoritmasıyla kodlayın ve metindeki özgün sembol başına $0.645$ bit değerini doğrulayın. Aynı işlemi üçlüler için yapın. Her iki durumda da entropi üzerindeki fazlalık $1/n$ sınırıyla nasıl karşılaştırılır?
    1. Uzunlukları $1, 2, \ldots, k-1, k-1$ olan doğrusal tahmin kodunu ele alın. Olasılıkları $p_1 \geq \cdots \geq p_k$ biçiminde sıralayın ve her $i$ için $p_i \geq \sum_{j > i} p_j$ sağlandığında Huffman algoritmasının bu uzunlukları döndürebildiğini, dolayısıyla doğrusal tahminin bu durumda optimal bir önek kodu olduğunu gösterin. $(0.4, 0.3, 0.2, 0.1)$ kaynağı bu koşulu ihlal eder. Doğrusal tahmin bu kaynak için optimal midir?
   :exlabel:`ex_mdl-coding-compression-huffman`

<!--en:8fbfa6d4-->
1. [code] **Tam aritmetik kodlama.** ● :numref:`subsec_mdl-arithmetic-coding` içindeki aralık daraltma yordamı `lo` ve `hi` uçlarını kayan noktalı sayılar olarak saklar. Her biri $0.9$ olasılıkla `a`, aksi halde `b` olan $n = 1000$ sembollü bir mesaj çekin.
    1. Bu mesaj üzerinde $q(\texttt{a}) = 0.9$ modeliyle kayan noktalı daraltmayı çalıştırın. Kaç sembolden sonra `hi - lo` farkı olasılıkların çarpımından ilk kez $0.1\%$ değerinden fazla sapar ve kaç sembolden sonra sıfır olur? Her iki yanıtı da çift hassasiyetli bir sayının $53$ bitlik anlamlı kısmıyla ilişkilendirin.
    1. Daraltmayı tam rasyonel sayılarla (`fractions.Fraction`) tekrarlayın. Metindeki kod hücresinin yaptığı gibi son aralığın içinden bir nokta belirleyin, mesajı geri kazanmak üzere modeli yeniden çalıştıran bir kod çözücü yazın ve kod uzunluğunu mesajın şaşırtıcılığıyla ve $n H_2(0.9, 0.1)$ değeriyle karşılaştırın.
    1. Aynı mesajı uyuşmayan $q(\texttt{a}) = 0.7$ modeliyle kodlayın. Kod uzunluğundaki artışı $n D_{\textrm{KL}}^{(2)}(P \| Q)$ ile karşılaştırın. Tek bir mesaj için bu iki sayı neden farklı çıkar?
   :exlabel:`ex_mdl-information-theory-exact-arithmetic-coding`

<!--en:79ac6bd0-->
1. [extended] **Uyarlamalı bağlam modeliyle sıkıştırma.** ●● Metindeki `adaptive_bits`, modeli öğrenme maliyetini de içinde barındırarak :eqref:`eq_mdl-mdl` anlamında eksiksiz bir betimleme uzunluğu verir. :eqref:`eq_mdl-arith-bound` uyarınca onun tahminleriyle sürülen bir aritmetik kodlayıcı en fazla iki bit daha harcar. :citet:`Blier.Ollivier.2018` derin ağların betimleme uzunluğunu ölçmek için bu tür öngörüsel kodlar kullanır.
    1. Metindeki deneyi $m = 0, 1, \ldots, 8$ aralığına genişletin. Her $m$ için uyarlamalı kod uzunluğunu, sayımları tüm metinden alınan $m$. mertebe modelin karakter başına çapraz entropisiyle ve `zlib` ile karşılaştırın.
    1. Uydurulmuş modelin çapraz entropisi düşmeye devam ederken uyarlamalı kod uzunluğunun $m$ üzerinde neden bir minimumu bulunduğunu açıklayın. MDL hangi mertebeyi seçer? Uydurulmuş modelin çapraz entropisi :eqref:`eq_mdl-mdl` içindeki hangi terimi dışarıda bırakır?
    1. Örneğin uzun bir bağlamın sayımı az olduğunda daha kısa bağlamlara geri dönerek birkaç farklı mertebedeki bağlamı birleştiren uyarlamalı bir model tasarlayın. Denediğiniz her model için `zlib` ile birlikte karakter başına bit tablosunu raporlayın ve en çok fark yaratan tasarım seçimi üzerine bir paragraf yazın.
   :exlabel:`ex_mdl-information-theory-adaptive-compression`

<!--en:47d4aee8-->
1. **Madeni para için iki parçalı kod.** ● $n$ yazı-tura atışından oluşan bir $\mathcal{D}$ dizisi $j$ tura içeriyor ve $\hat\theta = j/n$ tanımlanıyor. $\mathcal{M}_0$ hipotezi adil paradır: betimlenecek hiçbir parametresi yoktur ve $L(\mathcal{D} \mid \mathcal{M}_0) = n$ bittir. $\mathcal{M}_1$ hipotezi ise tura olasılığı $\theta$ olan bir paradır. Kodlayıcısı $(0, 1)$ içinde $\Delta$ aralıklı bir ızgarada $\hat\theta$ değerine en yakın $\theta_q$ noktasını gönderir; bu işlem $L(\mathcal{M}_1) = \log_2(1/\Delta)$ bit tutar ve kod çözücü $n$ ile $\Delta$ değerlerini bilir.
    1. :eqref:`eq_mdl-ce2-decomp` ayrışımını kullanarak $L(\mathcal{D} \mid \mathcal{M}_1) = n H_2(\hat\theta, 1 - \hat\theta)
       + n D_{\textrm{KL}}^{(2)}(\hat\theta \,\|\, \theta_q)$ olduğunu gösterin; burada KL ıraksaması bu parametrelere sahip Bernoulli dağılımlarının ıraksamasıdır. Nat cinsinden bu KL ıraksaması ikinci mertebeye kadar $(\theta_q - \hat\theta)^2 / \big(2\hat\theta(1 - \hat\theta)\big)$ değerine eşittir. Bu açılımı türetin ve $\mathcal{M}_1$ modelinin :eqref:`eq_mdl-mdl` ile verilen toplam uzunluğunun $n H_2(\hat\theta, 1 - \hat\theta)$ değerini en fazla yaklaşık $\log_2(1/\Delta) + n\Delta^2 /
       \big(8\hat\theta(1 - \hat\theta) \ln 2\big)$ bit aştığını gösterin.
    1. Bu sınırı hangi $\Delta$ aralığı en küçükler? Kod çözücünün $\theta_q$ kodunu çözmeden önce $\Delta$ değerini bilmesi gerekir. Bu nedenle kod neden söz konusu en küçükleyiciyi kullanamaz? Yalnızca $n$ sayısına bağlı olan $\Delta = 1/\sqrt{n}$ aralığının, $\hat\theta$ değeri $0$ ve $1$ uçlarından uzak kaldığı sürece $\tfrac{1}{2}\log_2 n + O(1)$ bit fazlalık verdiğini gösterin.
    1. $n = 1000$ değerini ve $L(\mathcal{M}_1) + L(\mathcal{D} \mid \mathcal{M}_1) \approx
       n H_2(\hat\theta, 1 - \hat\theta) + \tfrac{1}{2}\log_2 n$ bit yaklaşıklığını alın. Metin $j = 600$ değerinde $\mathcal{M}_1$ hipotezinin $24$ bit farkla kazandığını göstermişti. $j = 520$ olduğunda hangi hipotez kazanır? $\mathcal{M}_1$ hipotezinin kazanması için $j$ değerinin $n/2$ noktasından yaklaşık ne kadar uzakta olması gerekir ve bu fark adil para altında $j$ değişkeninin $\sqrt{n}/2$ standart sapmasının kaç katıdır?
   :exlabel:`ex_mdl-information-theory-two-part-coin`

<!--en:729de451-->
1. **İki durumlu bir zincirin entropi hızı.** $\{\texttt{a},
   \texttt{b}\}$ üzerindeki bir zincir $0.1$ olasılıkla `a` durumundan `b` durumuna ve $0.3$ olasılıkla `b` durumundan `a` durumuna geçiyor ve durağan dağılımından başlıyor.
    1. Durağan dağılımı ve bit cinsinden $H(X_1)$ değerini bulun.
    1. $\pi$ durağan dağılım ve $r_s$ ise $s$ durumundan çıkış olasılığı olmak üzere $H(X_n \mid X_{n-1}) = \sum_s \pi_s H_2(r_s, 1 - r_s)$ bit olduğunu ve entropi hızının bu değere eşit olduğunu gösterin. Bu değeri hesaplayın.
    1. $\tfrac1n H(X_1, \ldots, X_n) = \tfrac1n\big(H(X_1) +
       (n-1) H_{\textrm{rate}}\big)$ olduğunu ve bu büyüklüğün $H_{\textrm{rate}}$ değerine azaldığını gösterin.
    1. İki limit durumunu ele alın. Her iki çıkış olasılığı $\tfrac12$ değerine eşitken zincir bağımsız ve özdeş dağılımlıdır ve hız $1$ bittir. Her iki çıkış olasılığı $r$ değerine eşitken $r \to 0$ limitinde $H(X_1)$ değeri $1$ bitte sabit kalırken hız $0$ değerine gider. $H(X_1)$ zincirin ne kadar iyi sıkıştırılabileceği hakkında ne söyler?
    1. [code] İlk zincirin $10^5$ adımını simüle edin ve metindeki `adaptive_bits` fonksiyonuyla $0$, $1$ ve $2$ mertebelerinde kodlayın. Hangi mertebeler entropi hızına ulaşır ve $0$. mertebe uzunluk hangi değere yakınsar?
   :exlabel:`ex_mdl-coding-compression-markov-entropy-rate`

<!--en:5273ed94-->
1. [code] **Tipik kümeler ve yüksek olasılıklı kümeler.** ● :numref:`subsec_mdl-aep` içindeki kod, $p = 0.3$ parametreli bir Bernoulli kaynağından gelen $n = 200$ uzunluğundaki bir ikili dizgiyi sembol başına şaşırtıcılığı bit cinsinden $H$ entropisinin $\delta = 0.1$ bit komşuluğunda kaldığında tipik ilan eder. AEP önermesinin $0.989 \cdot 2^{156.3} \leq |A_\delta| \leq 2^{196.3}$ sınırları içinde ve $2^{nH} = 2^{176.3}$ değerinin oldukça üzerinde $2^{188.8}$ tipik dizgi bulur.
    1. En olası dizgi hangisidir? Sembol başına şaşırtıcılığını hesaplayın ve tipik olup olmadığına karar verin. Bu dizgi sıkıştırma açısından neden önem taşımaz?
    1. $A$ tipik küme ve $B$ ise $P(B) \geq 1 - \eta$ koşulunu sağlayan herhangi bir dizgiler kümesi olsun. $P(A \cap B) \geq 1 - \eta - P(A^c)$ olduğunu gösterin ve buradan $|B| \geq \big(1 - \eta - P(A^c)\big)\, 2^{n(H - \delta)}$ sonucuna varın.
    1. Olasılığı en az $0.9$ olan en küçük küme, dizgileri azalan olasılık sırasıyla toplar. Kodun yaptığı gibi dizgileri içerdikleri birlerin sayısı olan $j$'ye göre gruplayın ve $n = 200$, $1000$, $5000$ ve $20000$ için bu kümenin eleman sayısının $\tfrac{1}{n}\log_2$ değerini hesaplayın. Sonucu $H$ ile ve aynı $n$ değerlerindeki $\tfrac{1}{n}\log_2 |A_\delta|$ ile karşılaştırın. İki kümeden hangisi $2^{nH}$ gibi büyür ve sabit $\delta$ değerine sahip tipik küme neden böyle büyümez?

   *David Tse,
   [EE376A/Stats376A: Information Theory, Homework 2](https://web.stanford.edu/~kedart/ee376a_winter1617/hw2.pdf),
   Problem 6 kaynağından uyarlanmıştır.*
   :exlabel:`ex_mdl-information-theory-typical-sets`

<!--en:066c53fb-->
1. **Belirteçleyiciler arasında şaşkınlık.** Şaşkınlık belirteç başına hesaplandığından bir metnin belirteçlere nasıl bölündüğüne bağlıdır.
    1. $\textrm{CE}_b$, taban-$b$ biriminde belirteç başına çapraz entropi olmak üzere her $b$ logaritma tabanı için $b^{\textrm{CE}_b}$ değerinin aynı sayı olduğunu gösterin.
    1. İki dil modeli $10^6$ karakterlik aynı metin üzerinde değerlendiriliyor. A modelinin belirteçleyicisi metni $2.5 \times 10^5$ belirtece bölüyor ve A belirteç başına $20$ şaşkınlığa ulaşıyor. B modelinin belirteçleyicisi metni $6.7 \times 10^5$ belirtece bölüyor ve B belirteç başına $8$ şaşkınlığa ulaşıyor. :eqref:`eq_mdl-bpc` ile her iki sonucu da karakter başına bite dönüştürün. Metni hangi model daha iyi tahmin eder?
    1. Metnin entropi hızını, :citet:`Shannon.1951` çalışmasının İngilizce için tahmin ettiği aralığın içinde yer alan bir değer olarak karakter başına bir bit alın. :eqref:`eq_mdl-ppl-floor` uyarınca beklenen belirteç başına şaşkınlık en az $2^{H}$ olur; burada $H$ bit cinsinden *belirteç* başına entropi hızıdır. Herhangi bir modelin beklentide A'nın belirteçleyicisiyle ve B'nin belirteçleyicisiyle ulaşabileceği en düşük şaşkınlık nedir? Her model kendi tabanından ne kadar uzaktadır?
    1. İki karakter başına bit değeri doğrudan karşılaştırılabilirken iki şaşkınlık değerinin neden doğrudan karşılaştırılamadığını iki cümleyle açıklayın.
   :exlabel:`ex_mdl-information-theory-show-that-perplexity-does`

<!--en:b609883f-->
[Tartışmalar](https://d2l.discourse.group/t/36865)

<!--en:4f6d93c6-->
Kodlar, Sıkıştırma ve Şaşkınlık<br>**önek kodları · Kraft eşitsizliği · aritmetik kodlama · MDL · entropi hızı · AEP · şaşkınlık**

<!--en:df5ebabc-->
::: {.slide title="Daha İyi Tahmin Neden Daha Kısa Dosya Üretir?"}

<!--en:d0ab186a-->
[Motivasyon ve Temel Soru]{.kicker}

<!--en:689f618c-->
- **Romanı sıkıştırmak ($173{,}428$ karakter, $27$ sembol):** Ham ASCII $8.00\text{ bpc}$, sabit 27 sembollü kod $4.75\text{ bpc}$, `zlib -9` $2.84\text{ bpc}$ tutarken küçücük bir uyarlamalı 3. mertebe karakter modeli **$2.55\text{ bpc}$** değerine ulaşır.

<!--en:b174d907-->
- **Tahmin = sıkıştırma:** Bir aritmetik kodlayıcıyla eşleştirilen herhangi bir $q(x_i \mid x_{<i})$ nedensel modeli $n$ sembolü $-\sum_{i=1}^n \log_2 q(x_i \mid x_{<i}) + 2$ bitte saklar.

<!--en:4d3f989f-->
::: {.slide title="Öneksiz Kodlar ve İkili Kodlama Ağaçları"}

<!--en:4082f2e0-->
[Belirsizliksiz Ayrıştırma]{.kicker}

<!--en:762adc7f-->
Bir alıcı semboller arasında sınırlayıcı karakterler bulunmayan uç uca eklenmiş bir bit akışını nasıl ayrıştırabilir?

<!--en:7e11e393-->
- **Öneksizlik güvencesi:** Hiçbir kod sözcüğü başka bir kod sözcüğünün öneki değilse sembol kodu *öneksizdir*. $\{0, 10, 110, 111\}$ altında `110010111` akışı tek türlü ve anında `110|0|10|111` olarak ayrıştırılır.

<!--en:51955d5f-->
- **İkili ağaç geometrisi:** $\ell_i$ uzunluğundaki her kod sözcüğü $\ell_i$ derinliğindeki bir yaprakta oturur ve altındaki tüm alt soy dallarını budayarak tam ikili ağacın $2^{-\ell_i}$ kesrini tüketir.

<!--en:a2687b4e-->
- **Ağacı tüketmek:** $(1, 2, 3, 3)$ uzunlukları $\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$ harcayarak kullanılmamış yaprak bırakmaz.

<!--en:096af2be-->
::: {.slide title="Kraft Eşitsizliği: İkili Kesirli Aralık İspatı"}

<!--en:85a58c15-->
[Önek Kodlarının Varlığı]{.kicker}

<!--en:7c474ad8-->
Tam sayı $\ell_1, \ldots, \ell_k$ uzunluklarına sahip öneksiz bir ikili kod ancak ve ancak şu durumda mevcuttur:

<!--en:efb0a4e8-->
- **Gereklilik ($\Rightarrow$):** $\ell$ uzunluğundaki $c$ kod sözcüğü $[0.c, 0.c + 2^{-\ell}) \subset [0, 1)$ ikili kesirli aralığına eşlenir. Öneksizlik $\iff$ ayrık aralıklar $\implies$ toplam genişlik $\le 1$.

<!--en:ce01114c-->
- **Yeterlilik ($\Leftarrow$):** $\ell_1 \le \cdots \le \ell_k$ olarak sıralayın ve $2^{-\ell_i}$ genişliklerini soldan sağa yerleştirin; her $s_i$ başlangıcı $2^{-\ell_i}$ değerinin bir tam sayı katıdır.

<!--en:47480ced-->
::: {.slide title="Optimal Kod Sözcüğü Uzunlukları Şaşırtıcılıkla Eşleşir"}

<!--en:8f19752f-->
[Lagrange Çarpanı Türetimi]{.kicker}

<!--en:2d4b40a7-->
$P = (p_1, \ldots, p_k)$ sembol olasılıkları verildiğinde, $\sum_{i=1}^k 2^{-\ell_i} = 1$ Kraft bütçesi kısıtı altında $\mathbb{E}[\ell] = \sum_{i=1}^k p_i \ell_i$ beklenen uzunluğunu hangi kod sözcüğü uzunlukları en küçükler?

<!--en:b0b1fca3-->
- **Lagrange çarpanlarıyla sürekli gevşetme:** $\sum_i p_i \ell_i + \lambda(\sum_i 2^{-\ell_i} - 1)$ Lagrange fonksiyonunun $\ell_i$ değişkenine göre türevini sıfıra eşitlemek $p_i - \lambda (\ln 2) 2^{-\ell_i} = 0$, yani $2^{-\ell_i} \propto p_i$ verir. $i$ üzerinden toplamak $2^{-\ell_i} = p_i$ eşitliğini zorunlu kılar:
  $$\ell_i^* = \log_2 \frac{1}{p_i}, \qquad \mathbb{E}[\ell^*] = \sum_{i=1}^k p_i \log_2 \frac{1}{p_i} = H_2(P)$$

<!--en:40fd5b07-->
- **Tam sayıya yuvarlama:** Gerçek kod sözcükleri tam sayı uzunluklar gerektirir. Her ideal uzunluğu yukarı yuvarlamak $\ell_i = \lceil \log_2(1/p_i) \rceil$ **Shannon uzunluklarını** verir; bunlar kendiliğinden $2^{-\ell_i} \le p_i$ koşulunu sağlar ve Kraft testini ($\sum_i 2^{-\ell_i} \le \sum_i p_i = 1$) geçer.

<!--en:c27ed736-->
::: {.slide title="Önek Kodları İçin Temel Entropi Kıskacı"}

<!--en:a472bb1d-->
[Shannon Kaynak Kodlama Sınırları]{.kicker}

<!--en:1d4dbac1-->
Harcanan Kraft bütçesi $Z = \sum_i 2^{-\ell_i} \le 1$ ve ima edilen dağılım $q_i = 2^{-\ell_i}/Z$ ile beklenen uzunluk üç terime ayrılır:

<!--en:62fad30a-->
- **Shannon kıskacı:** $\ell_i = \lceil \log_2(1/p_i) \rceil < \log_2(1/p_i) + 1$ seçimi $H_2(P) \le \mathbb{E}_P[\ell] < H_2(P) + 1$ aralığını garanti eder.

<!--en:a328b4e4-->
::: {.slide title="Shannon ve Huffman Kodları ile 1 Bitlik Taban"}

<!--en:2f633b76-->
[Optimal Sembol Kodları]{.kicker}

<!--en:1d6955b0-->
- **Huffman açgözlü birleştirme:** En nadir iki sembolü tekrar tekrar birleştirerek $Z = 1$ sağlar ve $P = (0.6, 0.3, 0.1)$ üzerindeki beklenen uzunluğu Shannon kodunun $1.60$ bit değerinden $1.40$ bite indirir ($H_2 = 1.295$).

<!--en:a0afcaaa-->
- **1 bitlik sembol duvarı:** Her sembol kod sözcüğü $\ell_i \ge 1$ sağladığından, $P(\texttt{a}) = 0.9$ kaynağının entropisi $H_2(P) = 0.469$ bit olsa bile *hiçbir sembol kodu* $1.00$ bit/sembol sınırının altına inemez.

<!--en:9f056d36-->
::: {.slide title="Uyuşmayan Kodlar: Çapraz Entropi Dosya Uzunluğudur"}

<!--en:21aa5e6d-->
[Q Modeli Altında Kodlama]{.kicker}

<!--en:809fc5c0-->
Bir $Q$ modelinden $\ell_i = \lceil \log_2(1/q_i) \rceil$ Shannon kodunu kurup $P$ dağılımından çekilen verilere uyguladığımızda, beklenen kod uzunluğu $\textrm{CE}_2(P, Q) = H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q)$ çapraz entropisiyle alttan ve üstten sınırlanır:

<!--en:0fe7bec0-->
::: {.slide title="Aritmetik Kodlama: Mesaj Başına Tek Aralık"}

<!--en:76c9b6ec-->
[Akış Kodları]{.kicker}

<!--en:90fe86e4-->
**Aritmetik kodlama**, $n$ sembollü bir $x_{1:n}$ mesajının tamamını anlık olarak $[0, 1)$ içinde $w = \prod_{i=1}^n q(x_i \mid x_{<i})$ genişliğindeki bir alt aralığa eşleyerek arama tablosu kullanmadan blok kodlama verimliliğine ulaşır:

<!--en:398c375a-->
- $i$. adımda kodlayıcı mevcut $[lo, hi)$ aralığını $q(\cdot \mid x_{<i})$ ile orantılı biçimde alt parçalara böler ve gözlenen $x_i$ sembolünün dilimini korur.

<!--en:e07c8192-->
::: {.slide title="Aritmetik Kodlamanın İki Bitlik Ek Yük Sınırı"}

<!--en:ad3980ce-->
[İkili Kesirli Aralık Seçimi]{.kicker}

<!--en:be3a9948-->
$w = \prod_{i=1}^n q(x_i \mid x_{<i})$ genişliğindeki $[lo, hi)$ aralığının bütünüyle içinde kalan bir $[m 2^{-\ell}, (m+1)2^{-\ell})$ ikili kesirli aralığını belirlemek için $\ell = \lceil\log_2(1/w)\rceil + 1$ ($2^{-\ell} \le w/2$) seçilir:

<!--en:5b3e0420-->
- **Paylaştırılmış yuvarlama:** Yuvarlama tüm mesaj için *yalnızca bir kez* yapılır; böylece $n \to \infty$ iken sembol başına ek yük olan $2/n \to 0$ olur.

<!--en:b6ea2d63-->
::: {.slide title="Kodda Aritmetik Kodlama: 6 Bit ve 13 Bit Karşılaştırması"}

<!--en:c8d0d138-->
[Canlı Gösterim]{.kicker}

<!--en:d18a834c-->
10 sembollü `aaaaaaaaba` mesajında ($q(\texttt{a}) = 0.9$ altında $4.69$ bit şaşırtıcılık) aritmetik kodlama 6 bitlik `011001` kod sözcüğünü üretirken, sembol bazlı Shannon kodlaması 13 bit harcar:

<!--en:ee2c364b-->
**Sistem Tuzağı (53 Bitlik Kayan Nokta Alt Taşması):** Yalın IEEE-754 çift hassasiyet (`float64`), $\sim 100$ sembolden sonra `hi - lo` farkını sıfıra düşürür. Üretim kodlayıcıları sabit genişlikli tam sayı yazmaçları kullanır ve `lo` ile `hi` en üst bitte uzlaştığı anda baş bitleri dışarı aktarır.

<!--en:8929d7fa-->
::: {.slide title="Her Otoregresif Dil Modeli Bir Sıkıştırıcıdır"}

<!--en:12794386-->
[Uyarlamalı ve Önceden Eğitilmiş Modeller]{.kicker}

<!--en:0002b5ce-->
Aritmetik kodlama yalnızca $q(\cdot \mid x_{<i})$ sonraki sembol olasılıklarına ihtiyaç duyduğundan, *herhangi* bir nedensel tahmin edici (bir n-gram tablosundan bir Transformer LLM'ye kadar) kayıpsız bir sıkıştırıcıya dönüşür:

<!--en:a8a09d86-->
- **Uyarlamalı $m$. mertebe sayma modeli:** $\tfrac12$ eklemeli yumuşatılmış akan sayımları ($k = 27$) kullanarak $x_i$ karakterini önceki $m$ karakterlik $s = x_{i-m:i}$ bağlamından tahmin eder:
  $$q(x \mid s) = \frac{c(s, x) + 1/2}{c(s) + k/2}$$

<!--en:da253bdd-->
- **Sıfır parametre iletim yükü:** Sayımlar her karakter kodlandıktan *sonra* güncellenir; böylece kod çözücü bir başlık tablosu almadan aynı sayımları eşzamanlı günceller.

<!--en:9243f885-->
::: {.slide title="Her Otoregresif Dil Modeli Bir Sıkıştırıcıdır (Devamı)"}

<!--en:12794386-2-->
[Uyarlamalı ve Önceden Eğitilmiş Modeller]{.kicker}

<!--en:288fbc5c-->
::: {.slide title="The Time Machine Sıkıştırması: Bağlam Ödünleşimi"}

<!--en:34ccdfa8-->
[Deneysel Sıkıştırma Kıyas Testi]{.kicker}

<!--en:1e616775-->
*The Time Machine* ($173{,}428$ karakter) üzerinde $m \in \{0, 1, 2, 3, 4\}$ uyarlamalı bağlam uzunluklarını değerlendirmek bir yanlılık-varyans / ısınma ödünleşimini ortaya koyar:

<!--en:5b055b1d-->
- **Neden 3. mertebe kazanır ($2.55$ bpc karşısında `zlib` $2.84$ bpc):** Üç karakter İngilizce biçimbirimleri yakalarken sayımları hızla dolduracak kadar sık görülür; 4. mertebe ($27^4 \approx 530{,}000$ bağlam) nadir bağlamları ısıtırken 4. karakterin tasarruf ettiğinden daha fazla bit harcar.

<!--en:29e69773-->
::: {.slide title="Evrensel Sıkıştırıcılar Olarak Önceden Eğitilmiş LLM'ler"}

<!--en:991563eb-->
[Parametrik ve Uyarlamalı Ödünleşimi]{.kicker}

<!--en:f3e3782d-->
- **Dondurulmuş 70B LLM + aritmetik kodlayıcı (Delétang vd., 2023):** Ham ImageNet yamalarını PNG'nin $58.5\%$ oranını geçerek **$43.4\%$** düzeyine, LibriSpeech sesini ise FLAC'ın $30.3\%$ oranını geçerek **$16.4\%$** düzeyine sıkıştırır.

<!--en:ae9fa077-->
- **İki parçalı MDL pürüzü:** Alıcı $140\text{ GB}$ ağırlıkları ($2$ bayt/parametre) halihazırda elinde tutmuyorsa, modeli iletmek $1\text{ GB}$ boyutundaki bir veri kümesini $>14{,}000\%$ düzeyine şişirir.

<!--en:9fa1a219-->
::: {.slide title="Minimum Betimleme Uzunluğu (MDL) ve BIC"}

<!--en:b190758a-->
[Bit Cinsinden Occam'ın Usturası]{.kicker}

<!--en:780a8e39-->
**Minimum betimleme uzunluğu (MDL)**, iki parçalı toplam dosya boyutunu en küçükleyen $\mathcal{M}$ modelini seçer:

<!--en:0952e315-->
- **BIC kuralı (parametre başına $\tfrac12\log_2 n$ bit):** Deneysel parametre belirsizliği $1/\sqrt{n}$ olarak ölçeklenir; dolayısıyla $\sqrt{n}$ büyüklüğündeki bir ızgara $n = 1{,}000$ değerinde $\approx 5$ bit tutar.

<!--en:8d8779eb-->
- **Uyarlamalı öngörüsel üstünlük:** Yalnızca metin akışında gerçekten görülen bağlamlar için bedel öder.

<!--en:dbed82b7-->
::: {.slide title="Bellekli Durağan Kaynakların Entropi Hızı"}

<!--en:1b5f9ef6-->
[Diziler İçin Temel Sınır]{.kicker}

<!--en:2858e40b-->
Bellekli durağan bir $X_1, X_2, \ldots$ stokastik süreci için sembol başına temel sıkıştırma tabanı **entropi hızıdır**:

<!--en:daacc86c-->
- **Bağlamla monoton azalma:** $H(X_{1:n}) = \sum_{i=1}^n H(X_i \mid X_{<i})$ zincir kuralı ve koşullandırmanın entropiyi asla artırmaması gereği, $H(X_n \mid X_{<n})$ ve onun Cesàro ortalaması olan $\frac{1}{n}H(X_{1:n})$ monoton biçimde $H_{\textrm{rate}}$ değerine azalır.

<!--en:1072edcf-->
- **Yapışkan Markov zinciri örneği:** $X_n \in \{\texttt{a}, \texttt{b}\}$ sürecinin $0.9$ olasılıkla mevcut durumunda kaldığını ve $0.1$ olasılıkla durum değiştirdiğini varsayalım. Simetri gereği marjinal dağılım tekdüzedir ($H(X_1) = 1\text{ bit}$), ancak $X_{n-1}$ verildiğinde geçiş entropisi $H_{\textrm{rate}} = H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.469\text{ bits/symbol}$ olur.

<!--en:c1efbf3f-->
::: {.slide title="Entropi Hızına Ulaşma ve Onu Sınırlama"}

<!--en:df413568-->
[İngilizce Sıkıştırma Merdiveni]{.kicker}

<!--en:da818ec5-->
- **Temel taban:** Tek türlü çözülebilir hiçbir blok kodu ortalama $H_{\textrm{rate}}$ bit/sembol altına inemezken, gerçek koşullu model altındaki aritmetik kodlama $\frac{1}{n}H(X_{1:n}) + \frac{2}{n} \to H_{\textrm{rate}}$ sınırına ulaşır.

<!--en:5d175a70-->
- **İngilizce ilerleyişi ($\textrm{PPL} = 2^{\textrm{bpc}}$):** Tekdüze dağılımdaki $4.75\text{ bpc}$ ($\textrm{PPL} = 27$) değerinden tekli harf modelinde $4.08\text{ bpc}$, `zlib` ile $2.84\text{ bpc}$, 3. mertebede $2.55\text{ bpc}$ ($\textrm{PPL} = 5.84$), sinirsel dil modelinde $1.73\text{ bpc}$ ve Shannon'ın insan sınırları olan $0.6\text{–}1.3\text{ bpc}$ ($\textrm{PPL} \approx 1.5\text{–}2.5$) düzeyine düşer.

<!--en:2b047ccb-->
::: {.slide title="Asimptotik Eşbölüşüm Özelliği (AEP)"}

<!--en:e40900fb-->
[Tipik Diziler]{.kicker}

<!--en:e5ccdfce-->
İkili entropisi $H = H_2(P)$ olan bağımsız ve özdeş dağılımlı $X_1, \ldots, X_n \sim P$ çekilişleri için zayıf büyük sayılar yasası $-\frac{1}{n}\log_2 P(X_{1:n}) = -\frac{1}{n}\sum_{i=1}^n \log_2 P(X_i) \xrightarrow{P} H$ yakınsamasını verir. $\delta > 0$ toleransındaki **tipik küme** şöyledir:

<!--en:bdf53575-->
- **1. Yoğunlaşma ($P(A_\delta) \to 1$):** $n \to \infty$ iken olasılık kütlesinin neredeyse tamamı $A_\delta$ içinde yoğunlaşır.

<!--en:bb0eafb6-->
- **2. Olasılığın eşbölüşümü:** Her $x_{1:n} \in A_\delta$ tipik dizisi $2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$ olasılığına sahiptir.

<!--en:76f57354-->
- **3. Üstel eleman sayısı ($|A_\delta| \approx 2^{nH}$):** Olasılık sınırlarını $A_\delta$ üzerinde toplamak $(1-\eta)2^{n(H-\delta)} \le |A_\delta| \le 2^{n(H+\delta)}$ verir; bu da $A_\delta$ kümesini dizinlemenin $n(H+\delta)$ bit sürdüğünü, $R < H$ hızlı herhangi bir sabit uzunluklu kodun ise $\to 1$ olasılıkla başarısız olduğunu kanıtlar.

<!--en:4278d2c7-->
::: {.slide title="Tipik Diziler En Olası Diziler Değildir"}

<!--en:8753fe86-->
[Tipik Kümenin Geometrisi]{.kicker}

<!--en:2d164132-->
Bağımsız ve özdeş dağılımlı $n = 200$ adet $\textrm{Bernoulli}(0.3)$ biti için ($H = 0.881\text{ bits}$, $nH = 176.3\text{ bits}$, $\delta = 0.1$) tam binom toplamı tipik kümeyi ($44 \le j \le 76$ adet bir) sayar:

<!--en:1e5a55c1-->
::: {.slide title="Olasılık Kütlesini Dizgi Sayısından Ayırma"}

<!--en:f2c792d9-->
[AEP Yoğunlaşmasının Görselleştirilmesi]{.kicker}

<!--en:2501cbeb-->
Tipik küme neden $j = 0$ veya $j = 100$ yerine $j = np = 60$ adet bir civarında yaşar?

<!--en:69b2c525-->
- **En olası dizgi ($j = 0$, tümü sıfır):** Bireysel olasılığı $0.7^{200} = 2^{-103}$ düzeyindedir, ancak böyle yalnızca $\binom{200}{0} = 1$ dizgi vardır; dolayısıyla bütünüyle atipiktir ($0.515\text{ bits/symbol} \notin H \pm \delta$).

<!--en:8c6494e7-->
- **En kalabalık dizgiler ($j = 100$ adet bir):** $\binom{200}{100} = 2^{195.9}$ dizgi vardır, ancak her biri $2^{-225}$ gibi küçücük bir olasılık taşır ve toplamları $2^{-29}$ eder.

<!--en:8b53fb2f-->
- **Tipik kuşak ($j \approx 60$):** $\binom{n}{j} p^j (1-p)^{n-j}$ çarpımı, $2^{172.2}$ dizginin her birinin $\approx 2^{-176.3}$ olasılık taşıdığı yerde zirve yapar.

<!--en:00b96ff0-->
::: {.slide title="Şaşkınlık Üstelleri Alınmış Kod Uzunluğudur"}

<!--en:577fed3b-->
[Dil Modeli Değerlendirmesi]{.kicker}

<!--en:4828e5e6-->
Dil modelleri ayrılmış küme çapraz entropi kaybı olan $\textrm{CE} = -\frac{1}{n}\sum_{i=1}^n \log q(x_i \mid x_{<i})$ büyüklüğünü onun üsteli olan **şaşkınlık** aracılığıyla raporlar:

<!--en:ac23732f-->
- **Taban değişmezliği:** $e^{\textrm{CE}} = 2^{\textrm{CE}/\ln 2} = b^{\textrm{CE}_b}$ olduğundan kayıp ister nat ister bit cinsinden hesaplansın şaşkınlık bire bir aynıdır.

<!--en:9f63982f-->
- **Etkin dallanma çarpanı:** Her adımda olasılığı makul $k$ sonraki belirteç üzerine eşit dağıtan bir model için $\textrm{CE}_2 = \log_2 k$ bit ve $\textrm{PPL} = k$ olur; kusursuz deterministik bir tahmin edicinin şaşkınlığı ise $\textrm{PPL} = 1$ değeridir.

<!--en:f398a658-->
- **Roman üzerinde yorumlanabilirlik:** 3. mertebe bağlam sonraki karakter belirsizliğini $27$ olasılıktan $5.84$ etkin dallanma çarpanına (karakter başına kabaca altı yüzlü bir zar atışına) indirir.

<!--en:d33fea00-->
::: {.slide title="Beklenen Şaşkınlık Tabanı: 2 Üzeri Entropi Hızı"}

<!--en:40fb7551-->
[Gibbs ve Jensen Türetimi]{.kicker}

<!--en:f9390466-->
Entropi hızı belirteç başına $H_{\textrm{rate}}$ bit olan durağan bir kaynaktan çekilen diziler üzerinde beklenen şaşkınlık en fazla ne kadar düşebilir?

<!--en:0096fb46-->
**Önerme (şaşkınlık tabanı):** Herhangi bir durağan $P$ kaynağı ve herhangi bir otoregresif $q$ modeli için $\mathbb{E}[\textrm{CE}] \ge H_{\textrm{rate}} \ln 2$ ve $\mathbb{E}[\textrm{PPL}] = \mathbb{E}[e^{\textrm{CE}}] \ge 2^{H_{\textrm{rate}}}$ sağlanır.

<!--en:43fbbe6b-->
- **Adım 1 (noktasal Gibbs eşitsizliği):** $x_{<i}$ önekine koşullandırıldığında beklenen model kaybı en az gerçek koşullu entropi kadardır: $\mathbb{E}[-\log q(X_i \mid X_{<i})] \ge \mathbb{E}[-\log p(X_i \mid X_{<i})]$.

<!--en:72cc6028-->
- **Adım 2 (zincir kuralı ve durağanlık):** $i = 1, \ldots, n$ üzerinden ortalama almak $\mathbb{E}[\textrm{CE}] \ge \frac{\ln 2}{n}H(X_{1:n}) \ge H_{\textrm{rate}} \ln 2$ verir.

<!--en:4276a7d9-->
- **Adım 3 (dışbükey $e^x$ için Jensen eşitsizliği):** $\mathbb{E}[\textrm{PPL}] = \mathbb{E}[e^{\textrm{CE}}] \ge e^{\mathbb{E}[\textrm{CE}]} \ge e^{H_{\textrm{rate}}\ln 2} = 2^{H_{\textrm{rate}}}$. $\blacksquare$
  *(Uyarı: Bu sınır $\mathbb{E}[\textrm{PPL}]$ beklentisi için geçerlidir; $P(\texttt{a})=0.9$ altında tümü $\texttt{a}$ olan şanslı bir 10 karakterlik dizgi $0.9^{10} = 35\%$ olasılıkla $2^H = 1.38$ tabanının altında puan alır.)*

<!--en:6fb1241a-->
::: {.slide title="Farklı Belirteçleyiciler Arasında Şaşkınlık Karşılaştırması"}

<!--en:e07cd0b7-->
[Sistem Tuzağı: Belirteç Çözünürlüğü]{.kicker}

<!--en:0f533f6e-->
Şaşkınlık *belirteç başına* tanımlandığından, farklı sözcük dağarcıklarına sahip modeller **karakter başına bit (bpc)** veya **bayt başına bit (bpb)** üzerinden karşılaştırılmalıdır:

<!--en:0c22ecff-->
- **Kaba alt sözcükler ve ince karakterler ($10^6$ karakter):** Model A ($2 \times 10^5$ belirteç, $\textrm{PPL} = 32$) belirteç başına $4\times$ daha yüksek şaşkınlığa rağmen **$1.00\text{ bpc}$** elde ederek Model B'yi ($5 \times 10^5$ belirteç, $\textrm{PPL} = 8$, **$1.50\text{ bpc}$**) $33\%$ farkla geride bırakır.

<!--en:f8bc10e9-->
::: {.slide title="Kavram Kontrolü: Önek Kodları, AEP ve Şaşkınlık"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:2c6482d1-->
Kaynak kodlaması ve dil modeli değerlendirmesi bilginizi sınayın:

<!--en:926f8480-->
1. **Shannon ve Huffman uzunlukları:** $P = (0.6, 0.3, 0.1)$ ($H_2(P) = 1.295$ bit) için Shannon kuralı, Huffman algoritmasına kıyasla hangi kod sözcüğü uzunluklarını ve beklenen kod uzunluğunu üretir?

<!--en:08481864-->
2. **Tipik küme dizinlemesi ve aritmetik kodlama:** $n = 200$ adet $\textrm{Bernoulli}(0.3)$ çekilişi için ($nH = 176.3$ bit), $\delta = 0.1$ tipik kümesini ($2^{188.8}$ dizgi) dizinlemek $189$ bit tutar. Aritmetik kodlama beklenen uzunluk ve başarısızlık oranı bakımından bununla nasıl karşılaştırılır?

<!--en:c24a41ca-->
3. **Tekdüze sözcük dağarcığı taban çizgisi:** Yeni ilklenmiş bir LLM sözcük dağarcığındaki her belirtece $1/50{,}000$ tekdüze olasılık atar. Şaşkınlığı ile belirteç başına bit ve belirteç başına nat cinsinden kaybı nedir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:2ab0d8b7-->
1. **Sembol kodları:** Shannon $(0.74, 1.74, 3.32)$ şaşırtıcılıklarını yukarı yuvarlayarak $\mathbb{E}[\ell] = 1.60\text{ bits}$ ($Z = 0.8125$) için $(1, 2, 4)$ elde eder. Huffman en nadir iki sembolü birleştirerek $\mathbb{E}[\ell] = 1.40\text{ bits}$ ($Z = 1$) için $(1, 2, 2)$ üretir.

<!--en:a976e473-->
2. **AEP ve aritmetik kodlama:** $A_{0.1}$ kümesini dizinlemek $189\text{ bits}$ ($nH$ üzerinde $12.7$ bit) harcar ve $A_{0.1}$ dışındaki $1.1\%$ oranındaki mesajda başarısız olur; aritmetik kodlama *tüm* mesajlarda kesin kayıpsızdır ve ortalama $nH + 2 = 178.3\text{ bits}$ altında kalır.

<!--en:1859996f-->
3. **Tekdüze LLM:** $\textrm{PPL} = 50{,}000$ (dallanma çarpanı); kayıp $\log_2 50{,}000 \approx 15.61\text{ bits/token}$ veya $\ln 50{,}000 \approx 10.82\text{ nats/token}$ değeridir.

<!--en:fa34cf5b-->
::: {.slide title="Özet: Kaynak Kodlaması ve Sıkıştırma Ölçütleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:8dfa436a-->
| Kavram / yöntem | Matematiksel formül / sınır | Sembol başına ek yük | Derin öğrenme / sıkıştırma rolü |

<!--en:afb4b1b8-->
| **Kraft eşitsizliği** | $\sum_{i=1}^k 2^{-\ell_i} \le 1$ | Tam ağaç / ikili kesirli bütçe | Önek kodları / tek türlü çözülebilir kodlar için gerek ve yeter |

<!--en:e49b6b9d-->
| **Shannon sembol kodu** | $\ell_i = \lceil \log_2(1/q_i) \rceil$ | $\textrm{CE}_2(P, Q) \le \mathbb{E}_P[\ell] < \textrm{CE}_2 + 1$ | Çapraz entropiyi ve KL ıraksamasını kod sözcüğü uzunluğuna bağlar |

<!--en:ee889380-->
| **Aritmetik kodlama** | $w = \prod_i q(x_i \mid x_{<i})$ genişlikli alt aralık | $< \frac{2}{n}$ bit/sembol (toplam $\le 2$ bit) | Her otoregresif LLM'yi evrensel bir sıkıştırıcıya dönüştürür |

<!--en:4be452fc-->
| **MDL ilkesi** | $\min_{\mathcal{M}}[L(\mathcal{M}) + L(\mathcal{D} \mid \mathcal{M})]$ | Parametre başına $\approx \frac{1}{2}\log_2 n$ bit (BIC) | Bağlam/parametre aşırı öğrenmesini doğrudan bit cinsinden cezalandırır |

<!--en:3d1e9406-->
| **Entropi hızı** | $H_{\textrm{rate}} = \lim_{n\to\infty} H(X_n \mid X_{<n})$ | Durağan diziler için indirgenemez taban | Dilin temel sıkıştırma sınırı ($\approx 1$ bpc) |

<!--en:d05d501a-->
| **Şaşkınlık ve BPC** | $\textrm{PPL} = e^{\textrm{CE}} = 2^{\textrm{CE}_2}$, $\textrm{bpc} = \frac{n_{\textrm{tok}}}{n_{\textrm{char}}}\log_2 \textrm{PPL}$ | $\mathbb{E}[\textrm{PPL}] \ge 2^{H_{\textrm{rate}}}$ | LLM'leri değerlendirir; $\textrm{bpc}$ farklı belirteçleyicileri ortak ölçeğe getirir |
