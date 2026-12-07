<!--en:135a254d-->
# Softmax Regresyonu

<!--en:b3568888-->
Regresyon, *ne kadar?* ya da *kaç tane?* sorularını yanıtlarken başvurduğumuz araçtır. Ne var ki pek çok gözetimli öğrenme problemi bunun yerine *hangi kategori?* sorusunu sorar: bir istenmeyen e-posta süzgeci iletileri iki sınıfa ayırır, klinik bir araç aday tanılar arasından seçim yapar ve bir dil modeli on binlerce sözcüklük bir sözcük dağarcığından bir sonraki belirteci tahmin eder.

<!--en:d5763599-->
Çevrim içi bir perakendecinin ürün fotoğraflarını on giysi kategorisine ayırmak istediğini varsayalım: tişört, pantolon, kazak, elbise, palto, sandalet, gömlek, spor ayakkabı, çanta ve bot. Bu kategorileri neden $1$ ile $10$ arasında numaralandırıp doğrudan doğrusal regresyon uygulamayalım? Çünkü sırasız kategorilere verilen tam sayı kodları sayısal büyüklükler değil, keyfi adlardır: $5.5$ gibi bir tahmin fotoğrafı palto ile sandaletin tam ortasına yerleştirir ve karesel hata tişörtü ($1$) botla ($10$) karıştırmayı, pantolonla ($2$) karıştırmaktan $81$ kat daha ağır cezalandırır. Üstelik sonunda bir *kesin atamaya* (tek bir kategori seçmeye) ihtiyaç duysak bile, sonraki karar aşamalarının güven düzeyini hata maliyetine karşı tartabilmesi için neredeyse her zaman *yumuşak atamalar* (her aday sınıf için kalibre edilmiş bir olasılık) üreten bir model isteriz.

<!--en:398e0bfc-->
*Softmax regresyonu* (*çok terimli lojistik regresyon* olarak da adlandırılır) her iki sorunu da temiz biçimde çözer: sınıf başına bir afin puan hesaplar ve bu puanları softmax operatörü aracılığıyla geçerli bir olasılık dağılımına dönüştürür. :numref:`sec_linear_regression` içindeki maksimum olabilirlik tarifini izleyerek gözlenen kategorilerin negatif log-olabilirliğini en aza indirmek *çapraz entropi kaybını* verir.

<!--en:91e0cf09-->
## Model

<!--en:6a6c23aa-->
### Sınıf Etiketleri

<!--en:cd94455b-->
Dört skaler piksel özniteliğine $x_1, x_2, x_3, x_4$ ve üç kategoriye sahip somut bir $2 \times 2$ gri tonlamalı görüntü sınıflandırma problemiyle başlayalım: kedi ($1$), tavuk ($2$) ve köpek ($3$). Genel olarak $q$ sınıf varken bir örneğin etiketi $y \in \{1, \ldots, q\}$ kümesinden bir tam sayıdır.

<!--en:5d33f1c5-->
Sırasız kategorileri yapay bir sayısal sıralama dayatmadan temsil etmek için istatistikçiler *one-hot kodlama* kullanır: gerçek sınıfın koordinatında $1$ ($y_y = 1$) ve diğer her yerde $0$ bulunan bir $\mathbf{y} \in \{0, 1\}^q$ vektörü. Üç sınıflı örneğimizde kedi $(1, 0, 0)$, tavuk $(0, 1, 0)$ ve köpek $(0, 0, 1)$ olur. Artık birbirinden farklı her sınıf çifti aynı $\sqrt{2}$ Öklid uzaklığında yer alır ve $\mathbf{y}$ vektörünün kendisi de tüm kütlesini gerçek sınıfa koyan yozlaşmış bir geçerli olasılık dağılımıdır; dolayısıyla onu doğrudan modelimizin tahmin ettiği $\hat{\mathbf{y}}$ dağılımıyla karşılaştırabiliriz. (Bağıntılarda $1$ tabanlı sınıf indeksi $y$ ve one-hot vektör $\mathbf{y}$ kullanıyoruz; Python kodunda ise doğrudan $0$ tabanlı tam sayı indeksini saklıyoruz.)

<!--en:b17f8902-->
### Doğrusal Puanlar

<!--en:9ef9269c-->
Tüm $q$ sınıfı eşzamanlı puanlamak için softmax regresyonu her $j \in \{1, \ldots, q\}$ sınıfına girdi özniteliklerinin kendine ait bir afin fonksiyonunu atar. $k$ özniteliğini $j$ sınıfına bağlayan ağırlığı $w_{kj}$ ve $j$ sınıfının ek girdisini $b_j$ ile yazarsak, $2 \times 2$ görüntü sınıflandırıcımız normalleştirilmemiş üç puan (logit) hesaplar:

<!--en:4f63acd4-->
Bir sinir ağı olarak bakıldığında (:numref:`fig_softmaxreg`), softmax regresyonu $d$ girdili ve $q$ çıktı birimli ($d \cdot q$ ağırlık ve $q$ ek girdi) tek katmanlı tam bağlı bir ağdır.

<!--en:027d9525-->
![Tek katmanlı tam bağlı bir sinir ağı olarak softmax regresyonu. Her $x_k$ girdisi $w_{kj}$ ağırlığı üzerinden her $o_j$ çıktı logitine bağlanır.](../img/softmaxreg.svg)

<!--en:c266ab95-->
Ağırlıkları bir $\mathbf{W} \in \mathbb{R}^{d \times q}$ matrisinde (öznitelik başına bir satır, sınıf başına bir $\mathbf{w}_j \in \mathbb{R}^d$ sütunu) ve ek girdileri $\mathbf{b} \in \mathbb{R}^q$ vektöründe topladığımızda, bir $\mathbf{x} \in \mathbb{R}^d$ girdisi için logit vektörü özlü biçimde şöyle yazılır:

<!--en:15a1670a-->
burada $o_j = \mathbf{w}_j^\top \mathbf{x} + b_j$ biçimindedir. :numref:`sec_fashion_mnist` içinde sınıflandırdığımız $28 \times 28$ boyutlu Fashion-MNIST giysi görüntülerinde $d = 784$ ve $q = 10$ olduğundan $7{,}840$ ağırlık ve $10$ ek girdi elde edilir.

<!--en:d9d9a684-->
### Softmax Fonksiyonu

<!--en:ea21d0bc-->
Doğrusal katmanımızın kedi, tavuk ve köpek için $\mathbf{o} = (1.0, 2.2, 0.3)$ logitlerini ürettiğini varsayalım. En yüksek puan tavuktadır ama ham logitler olasılık değildir: toplamları $1$ yerine $3.5$ eder ve bir afin puanın negatif olmasını veya $1$ değerini aşmasını engelleyen hiçbir şey yoktur. Puanların sıralamasını korurken herhangi bir gerçel $\mathbf{o} \in \mathbb{R}^q$ vektörünü geçerli bir $\hat{\mathbf{y}}$ olasılık dağılımına (toplamı $1$ olan $q$ pozitif sayıya) dönüştürmek için *softmax* fonksiyonu her logitin üstelini alır ve bunları toplamlarına böler:

<!--en:7b347046-->
$\mathbf{o} = (1.0, 2.2, 0.3)$ için üstel değerler $(2.72, 9.03, 1.35)$ ve toplamları $13.09$ olur; bu da $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$ dağılımını, yani tavuk için $69\%$ tahmin olasılığını verir. $\exp$ kesin artan bir fonksiyon olduğundan softmax logitlerin sırasını korur; dolayısıyla en olası sınıf her zaman en büyük logite sahip sınıftır:

<!--en:80340f80-->
Çıkarım anında yalnızca en yüksek tahmin kategorisine ihtiyacımız varsa üstelleri tamamen atlayıp doğrudan $\operatorname{argmax}_j o_j$ değerini alabiliriz.

<!--en:f3bed626-->
Başka bir pozitif artan fonksiyon yerine neden üstel fonksiyon kullanılır? Çünkü üstel fonksiyon toplamayı çarpmaya dönüştürerek softmax işlemine üç temel özellik kazandırır:

<!--en:b6f95ccb-->
1. **Kaydırma değişmezliği (yalnızca logitler arasındaki farklar önemlidir):** $\mathbf{o}$ vektörünün her elemanına herhangi bir $c$ skaler sabiti eklemek :eqref:`eq_softmax_y_and_o` ifadesinin hem payını hem de paydasını $\exp(c)$ ile çarpar ve olasılıkları değiştirmez: $\mathrm{softmax}(\mathbf{o} + c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$. Eşdeğer biçimde, herhangi iki logit arasındaki fark tahmin edilen olasılıklarının log-bahis oranıdır:
   $$o_i - o_j = \log \frac{\hat{y}_i}{\hat{y}_j}.$$
   Örneğimizde $o_2 - o_1 = 1.2$ olduğundan tavuk, kediden $e^{1.2} \approx 3.3$ kat daha olasıdır ($0.69 / 0.21$). Bu kaydırma değişmezliği bize kritik bir sayısal güvence de sağlar (:numref:`sec_softmax_scratch`): üstel almadan önce $o_{\max} = \max_k o_k$ değerini çıkarmak sonucu değiştirmeden kayan nokta taşmasını önler.

<!--en:929d9656-->
2. **$q = 2$ durumunda lojistik regresyona indirgenme:** İki sınıf varken olasılıklar yalnızca $o = o_1 - o_2$ tek farkına bağlıdır:
   $$\hat{y}_1 = \frac{\exp(o_1)}{\exp(o_1) + \exp(o_2)} = \frac{1}{1 + \exp(-o)} = \sigma(o),$$
   :eqlabel:`eq_softmax_to_sigmoid`
   burada $\sigma(o)$ *lojistik sigmoid* fonksiyonudur. Böylece iki sınıflı softmax regresyonu klasik *lojistik regresyon* ile özdeştir ve $o = \log(\hat{y}_1 / \hat{y}_2)$ log-bahis oranıdır; *logit* sözcüğünün tarihsel kökeni de budur.

<!--en:6a5d56b2-->
3. **Maksimum olabilirlik altında temiz gradyanlar:** Aşağıda gösterdiğimiz üzere softmax içindeki üstel fonksiyon, olabilirlikteki logaritmayla eşleşerek kayıp gradyanının $\hat{\mathbf{y}} - \mathbf{y}$ artığına sadeleşmesini sağlar.

<!--en:5573628b-->
### Mini Yığınlar

<!--en:1b95bf4d-->
$d$ öznitelikli $n$ örnekten oluşan bir mini yığın üzerinde vektörleştirmek için girdileri $\mathbf{X} \in \mathbb{R}^{n \times d}$, ağırlıkları $\mathbf{W} \in \mathbb{R}^{d \times q}$ ve ek girdileri $\mathbf{b} \in \mathbb{R}^{1 \times q}$ içinde üst üste diziyoruz:

<!--en:ddba6205-->
burada $\mathbf{b}$ vektörü $\mathbf{O} \in \mathbb{R}^{n \times q}$ matrisinin $n$ satırı boyunca yayılır ve $\mathrm{softmax}$ *satır bazında* uygulanır ($\mathbf{O}$ matrisinin üsteli alınıp her satır kendi satır toplamına bölünür).

<!--en:0b8f65ec-->
### Karar Bölgeleri

<!--en:a53de328-->
Softmax, $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ afin logitlerinin sıralamasını koruduğundan, softmax regresyonu $\mathbb{R}^d$ girdi uzayını düz yüzlü dışbükey çokyüzlülere ayırır (:numref:`fig_mdl-clf-decision-regions`). Her $k \neq j$ için $o_j \geq o_k$ olan bölgelerde $j$ sınıfı kazanır; bu bölge $q - 1$ yarı uzayın $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \geq 0$ arakesitidir ve komşu sınıflar iki logitinin eşitlendiği hiperdüzlem boyunca buluşur. Doğrusal regresyonda olduğu gibi sınıflar arasındaki sınırlar her zaman *düz* hiperdüzlemlerdir; eğrisel ya da dışbükey olmayan karar bölgeleri oymak gizli katmanlar gerektirir (:numref:`chap_perceptrons`).

<!--en:c4d2f670-->
![$\mathbb{R}^2$ içinde softmax regresyonunun karar bölgeleri. Sol: üç sınıf varken düzlem, logit çiftlerinin eşitlendiği doğrular boyunca kesişen üç dışbükey bölgeye ayrılır. Sağ: iki sınıf varken sabit $\hat{y}_1 = \sigma(o)$ olasılıklı eşyükselti eğrileri $\mathbf{w}_1 - \mathbf{w}_2$ vektörüne dik paralel doğrulardır ve karar sınırı $\hat{y}_1 = 1/2$ doğrusu üzerindedir.](../img/mdl-clf-decision-regions.svg)

<!--en:35de5731-->
Temel yapısal varsayımımızı aklınızda tutun: her örnek *sırasız* bir kümeden *tam olarak bir* sınıfa aittir. Aynı girdiye aynı anda birden çok etiket uygulanabildiğinde (*çok etiketli sınıflandırma*), birbiriyle yarışan bir softmax yerine etiket başına bağımsız bir ikili sigmoid kullanılır :cite:`Tsoumakas.Katakis.2007`; sınıflar doğal bir sıra izlediğinde ise (*sıralı regresyon*), özelleşmiş eşik modelleri bu sıralamadan yararlanır :cite:`Moon.Smola.Chang.ea.2010`.

<!--en:f85d63ca-->
## Çapraz Entropi Kaybı

<!--en:73a5f16e-->
### Maksimum Olabilirlik

<!--en:bec5e510-->
Tahmin ettiğimiz $\hat{\mathbf{y}}$ olasılık dağılımı ile gözlenen $y$ etiketi arasındaki uyuşmazlığı nasıl ölçmeliyiz? :numref:`sec_linear_regression` içindeki maksimum olabilirlik ilkesini izleyerek $\hat{y}_j = P(y = j \mid \mathbf{x})$ büyüklüğünü $j$ sınıfının koşullu olasılığı olarak yorumluyoruz. $\mathbf{y} \in \{0, 1\}^q$ one-hot vektörünü kullanarak gözlenen $y$ sınıfına atanan olasılığı şöyle yazabiliriz:

<!--en:b1575305-->
$n$ bağımsız eğitim örneği genelinde negatif log-olabilirlik, örnek bazındaki kayıpların toplamıdır:

<!--en:dc041fe5-->
Bu amaç fonksiyonu *çapraz entropi kaybıdır*. Bu fonksiyonun nasıl davrandığına bakalım:

<!--en:c4f1123c-->
- $\hat{y}_y \in (0, 1)$ olduğundan her zaman $l(\mathbf{y}, \hat{\mathbf{y}}) > 0$ olur. $\hat{y}_y \to 1$ iken $0$ değerine yaklaşır ve $\hat{y}_y \to 0$ iken $+\infty$ değerine ıraksar (yüksek güvenle yapılan hataları ağır biçimde cezalandırır).

<!--en:57d1ba10-->
- Logitleri $(1.0, 2.2, 0.3)$ ve olasılıkları $(0.21, 0.69, 0.10)$ olan görüntümüzde gerçek etiket tavuk ($y = 2$) ise kayıp $-\log 0.69 \approx 0.37$ nat olur; görüntü gerçekte bir köpekse ($y = 3$) kayıp altı kat sıçrayarak $-\log 0.10 \approx 2.30$ nat düzeyine çıkar.

<!--en:699278a4-->
### Gradyan

<!--en:1502b2dc-->
Çapraz entropi kaybının $\mathbf{o}$ logitlerine göre türevini alalım. :eqref:`eq_softmax_y_and_o` bağıntısını :eqref:`eq_l_cross_entropy` içine yerleştirip $\sum_{j=1}^q y_j = 1$ özelliğini kullanmak kaybı doğrudan $\mathbf{o}$ cinsinden ifade eder:

<!--en:7e4d9d6c-->
İlk terim olan $\log \sum_{k=1}^q \exp(o_k)$, $\max_k o_k$ üzerinde $\max_k o_k$ değerini en fazla $\log q$ kadar aşan düzgün bir dışbükey üst sınır olan *log-sum-exp* fonksiyonudur (:exref:`ex_softmax-regression-realsoftmax` alıştırması). $o_j$ değişkenine göre türev almak şu sonucu verir:

<!--en:416e2b45-->
Karesel kayıp altındaki doğrusal regresyonda olduğu gibi, **doğal parametreler $\mathbf{o}$ yönündeki gradyan doğrudan tahmin eksi gözlem, yani $\hat{\mathbf{y}} - \mathbf{y}$ farkıdır** (bu, üstel aile genelleştirilmiş doğrusal modellerinin evrensel bir özelliğidir; bkz. :numref:`subsec_mdl-glm`). Tavuk görüntümüzde ($\mathbf{y} = (0, 1, 0)$) $\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$ olur: tek bir gradyan inişi adımı tavuğun logitini yükseltirken kedi ve köpek logitlerini her rakibin haksız yere sahiplendiği olasılık kütlesiyle tam orantılı biçimde aşağı iter. $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ üzerinden zincir kuralıyla $\mathbf{W}$ yönündeki mini yığın gradyanı $\frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}} - \mathbf{Y})$ olur ve kayıp $(\mathbf{W}, \mathbf{b})$ cinsinden bütünsel olarak *dışbükeydir* ($\mathbf{o}$ yönündeki Hesse matrisi, $\hat{\mathbf{y}}$ dağılımından yapılan kategorik bir çekilişin kovaryans matrisidir; bkz. :exref:`ex_softmax-regression-hessian` alıştırması).

<!--en:b7ba2bb7-->
| | Doğrusal regresyon | Softmax regresyonu |

<!--en:cff595fd-->
| **Hedef** | sürekli $y \in \mathbb{R}$ | sınıf $y \in \{1, \ldots, q\}$, one-hot $\mathbf{y}$ |

<!--en:7393411a-->
| **Tahmin** | $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ | $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{W}^\top \mathbf{x} + \mathbf{b})$ |

<!--en:43f0cefc-->
| **Olasılıksal model** | Gauss $\mathcal{N}(\hat{y}, \sigma^2)$ | kategorik $\mathrm{Cat}(\hat{\mathbf{y}})$ |

<!--en:8b4b51c2-->
| **Kayıp (NLL)** | $\frac{1}{2}(\hat{y} - y)^2$ | $-\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$ |

<!--en:18bf6173-->
| **Gradyan** | $\hat{y} - y$ ($\hat{y}$ yönünde) | $\hat{\mathbf{y}} - \mathbf{y}$ ($\mathbf{o}$ yönünde) |

<!--en:f00586c1-->
### Entropi ve Çapraz Entropi

<!--en:d6790b02-->
*Çapraz entropi* adı Claude Shannon'ın bilgi teorisinden gelir (:numref:`sec_mdl-information_theory`). $p$ olasılıklı bir sonuç gerçekleştiğinde Shannon onun *şaşırtıcılığını* (bilgi içeriğini) $-\log p$ olarak tanımlamıştır (doğal logaritma kullanıldığında *nat*, $\log_2$ kullanıldığında *bit* cinsinden ölçülür ve $1\textrm{ nat} = 1/\log 2 \approx 1.44\textrm{ bits}$ olur). $q$ sınıf üzerindeki gerçek bir $\mathbf{p} = (p_1, \ldots, p_q)$ dağılımı için beklenen şaşırtıcılık onun *entropisidir*:

<!--en:a40ac07f-->
bu büyüklük $0$ (tek bir sonuç kesin olduğunda) ile $\log q$ (tüm $q$ sonuç eşit olasılıklı olduğunda) arasında değişir. Bir gözlemci $\mathbf{p}$ dağılımından çekilen sonuçları bir $\hat{\mathbf{p}}$ model dağılımı için optimize edilmiş bir kodla kodlarsa, ortalama kod uzunluğu (beklenen şaşırtıcılık) *çapraz entropi* olur:

<!--en:b3653eaa-->
*Gibbs eşitsizliği* uyarınca $H(\mathbf{p}, \hat{\mathbf{p}}) \geq H(\mathbf{p})$ sağlanır ve eşitlik ancak ve ancak $\hat{\mathbf{p}} = \mathbf{p}$ olduğunda geçerlidir (aralarındaki fark Kullback-Leibler ıraksamasıdır: $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = H(\mathbf{p}, \hat{\mathbf{p}}) - H(\mathbf{p}) \geq 0$). $H(\mathbf{p}, \hat{\mathbf{p}})$ ile :eqref:`eq_l_cross_entropy` bağıntısı karşılaştırıldığında, örnek başına kaybımız $l(\mathbf{y}, \hat{\mathbf{y}}) = H(\mathbf{y}, \hat{\mathbf{y}})$ tam anlamıyla ampirik etiket dağılımı $\mathbf{y}$ ile tahmin edilen dağılım $\hat{\mathbf{y}}$ arasındaki çapraz entropidir. Daha da iyisi, bir girdi doğası gereği belirsiz olduğunda, örneğin $60\%$ olasılıkla gömlek ve $40\%$ olasılıkla tişört olan bulanık bir fotoğrafta, Gibbs eşitsizliği beklenen çapraz entropi kaybının aşırı güvenli bir tahmin yerine gerçek kalibre edilmiş $(0.6, 0.4)$ olasılıkları bildirildiğinde tekil olarak en aza indiğini güvence altına alır.

<!--en:59a25acf-->
## Doğruluk ve Güven

<!--en:0fc2b5f0-->
### Hata Oranı

<!--en:a41b981a-->
Sınıflandırıcıları *doğruluk* (veya *hata oranı* $= 1 - \textrm{accuracy}$) ile değerlendirsek de sıfır-bir hatasının doğrudan türevini alarak eğitim yapamayız. Bir örneğin *payını* (marjını) gerçek sınıfının logiti eksi en yüksek rakip logit olarak tanımlayalım:

<!--en:4897186e-->
Sınıflandırıcı, türevi var olduğu her yerde sıfır olan ve gradyan inişini her türlü öğrenme sinyalinden yoksun bırakan süreksiz bir $m$ basamak fonksiyonuna göre (:numref:`fig_mdl-clf-margin-losses`) hata yapar ($m < 0$) ya da doğru tahminde bulunur ($m > 0$). Çapraz entropi bu düz basamağın yerine sıfır-bir hatasını üstten sınırlayan ($\log 2$ ile bölünerek bit cinsinden ölçüldüğünde) ve her örnek için sıfırdan farklı bir gradyan sağlayan düzgün, kesin azalan bir dışbükey vekil kayıp ($q = 2$ için $\log(1 + e^{-m})$) koyar.

<!--en:80eca7e9-->
![$m = o_y - \max_{j \neq y} o_j$ payının fonksiyonları olarak sıfır-bir sınıflandırma hatası ve iki sınıflı çapraz entropi kaybı (bit cinsinden, $\log_2(1 + e^{-m})$).](../img/mdl-clf-margin-losses.svg)

<!--en:0ae5391e-->
### Kalibrasyon ve Sıcaklık

<!--en:10acf908-->
:numref:`fig_mdl-clf-margin-losses` içindeki düzgün eğrinin önemli bir sonucu vardır: $m > 0$ olup sınıflandırma kararı çoktan doğru hale geldikten sonra bile çapraz entropi azalmaya devam eder. Bir eğitim veri kümesi *doğrusal ayrılabilir* ise, yani bazı $(\mathbf{W}, \mathbf{b})$ parametreleri her eğitim örneğini doğru sınıflandırıyorsa (her $i$ için $m^{(i)} > 0$), $(\mathbf{W}, \mathbf{b})$ ikilisini herhangi bir $c > 1$ ölçek çarpanıyla çarpmak her payı $c$ ile çarpar ve karar sınırını hiç kıpırdatmadan tüm tahmin olasılıklarını $0$ ile $1$ uçlarına iterek eğitim kaybını sınırsızca sıfıra sürükler (:exref:`ex_softmax-regression-separable` alıştırması).

<!--en:6c19b57a-->
Daha genel olarak softmax uygulamadan önce tüm logitleri pozitif bir $T > 0$ *sıcaklığının* tersiyle ölçeklemek,

<!--en:26c6de6a-->
logitlerin sıralamasını (ve dolayısıyla sınıflandırıcının doğruluğunu) hiç değiştirmeden $T \to 0$ iken dağılımı one-hot argmax yönünde keskinleştirir, $T \to \infty$ iken $(1/q, \ldots, 1/q)$ tekdüze dağılımına doğru düzleştirir (:numref:`fig_mdl-clf-temperature`). Eğitilmiş bir modelin tahmin ettiği olasılıkların gerçek ampirik doğrulukla eşleşip eşleşmediği (kalibrasyon), :numref:`sec_classification` içinde ayrılmış veriler üzerinde sınadığımız deneysel bir sorudur.

<!--en:fca0e31e-->
![Üç farklı sıcaklıkta $\mathbf{o} = (1.0, 2.2, 0.3)$ logitleri için softmax olasılıkları: $T = 0.25$ sivri dağılım, $T = 1$ standart softmax ve $T = 4$ neredeyse düzgün dağılım.](../img/mdl-clf-temperature.svg)

<!--en:30ac03ff-->
## Özet

<!--en:3462b89d-->
Softmax regresyonu sınıf başına bir afin logit hesaplayıp ($\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$) bunları $\hat{y}_j = \exp(o_j)/\sum_k \exp(o_k)$ olasılıklarına normalleştirerek sırasız ayrık kategorileri tahmin eder ve girdi uzayını hiperdüzlemlerle sınırlı dışbükey çokyüzlü karar bölgelerine ayırır. Softmax operatörü yalnızca ikili logit farklarına $o_i - o_j = \log(\hat{y}_i/\hat{y}_j)$ bağlı olduğundan, $\mathbf{o}$ vektörünün sabit kaydırmalarına karşı değişmezdir ve $q = 2$ olduğunda ikili lojistik regresyona indirgenir. One-hot $\mathbf{y}$ hedeflerinin kategorik olabilirliğini en üst düzeye çıkarmak, sıfır-bir sınıflandırma hatası üzerinde düzgün bir üst sınır olan ve logitlere göre gradyanı $\hat{\mathbf{y}} - \mathbf{y}$ artığına sadeleşen dışbükey çapraz entropi kaybını $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$ verir. Logitleri bir $T > 0$ sıcaklığına bölmek, sınıf sıralamalarını veya doğruluğu değiştirmeden tahmin güvenini belirlenimci bir argmax ile tekdüze dağılım arasında ayarlar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:82caaca3-->
1. **Softmax ve sigmoid.** :eqref:`eq_softmax_to_sigmoid` uyarınca lojistik regresyon, yedekli bir logiti çıkarılmış iki sınıflı softmax regresyonudur. Bir meslektaşınız size $\hat\beta_0 = 2$ ve $\hat\beta_1 = -1$ katsayılı, uydurulmuş bir $P(y = 1 \mid x) = \sigma(\hat\beta_0 + \hat\beta_1 x)$ lojistik modeli veriyor.
    1. Her $x$ için tahminleri bu lojistik modelle çakışan tüm iki sınıflı $(w_1, b_1)$ ve $(w_2, b_2)$ softmax katsayılarını nitelendirin ve $o_2 \equiv 0$ koşulunu sağlayan çifti belirleyin.
    1. İki sınıflı softmax modelinin çapraz entropi kaybı üzerindeki gradyan inişinin $w_1 + w_2$ veya $b_1 + b_2$ toplamını hiçbir zaman değiştirmediğini gösterin. Gradyan inişinin meslektaşınızın eğitim verisi üzerinde $w_1 = w_2 = b_1 = b_2 = 0$ noktasından başlayıp lojistik modeli yeniden üreten katsayılara yakınsadığını varsayın. Hangi çifte ulaştığını belirleyin.

    *James, Witten, Hastie ve Tibshirani, [An Introduction to Statistical Learning](https://www.statlearning.com/), Alıştırma 4.12 kaynağından uyarlanmıştır.*

<!--en:727f8afa-->
1. **Softmax Hesse matrisi.** :numref:`subsec_softmax_and_derivatives` içinde olduğu gibi çapraz entropi kaybını $g(\mathbf{o}) = \log \sum_k \exp(o_k)$ olmak üzere logitlerin bir fonksiyonu olarak $l(\mathbf{y}, \mathbf{o}) = g(\mathbf{o}) - \mathbf{y}^\top \mathbf{o}$ biçiminde yazın.
    1. $\partial^2_{\mathbf{o}}\, l(\mathbf{y}, \mathbf{o})$ Hesse matrisini hesaplayın ve $\mathbf{y}$ vektörüne bağlı olmadığını gösterin.
    1. $\mathbf{e}_Y$, $\mathrm{softmax}(\mathbf{o})$ dağılımından çekilen bir $Y$ sınıfının one-hot vektörü olsun. $\mathbf{e}_Y$ vektörünün kovaryans matrisini hesaplayın ve bir önceki adımdaki Hesse matrisine eşit olduğunu gösterin.
    1. Buradan $g$ fonksiyonunun dışbükey olduğu ve çapraz entropi kaybının logitler cinsinden dışbükey olduğu sonucuna varın.
   :exlabel:`ex_softmax-regression-hessian`

<!--en:9bc244ce-->
1. **Bradley-Terry modeli.** [Bradley-Terry modeli](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model) :cite:`Bradley.Terry.1952` tercihleri yakalamak için bir lojistik model kullanır. Elma ile portakal arasında seçim yapan bir kullanıcı her ürünü $o_{\textrm{apple}}$ ve $o_{\textrm{orange}}$ olmak üzere iki puanın softmax değeriyle verilen olasılıkla seçer. Şimdi sabit $o_{\textrm{none}} = 0$ puanlı, ikisini de seçmeme biçiminde varsayılan bir seçenek ekleyin.
    1. $o_{\textrm{apple}}$ ve $o_{\textrm{orange}}$ puanlarına aynı sabiti eklemenin seçim olasılıklarını değiştirip değiştirmediğini önce varsayılan seçenek olmadan, ardından varsayılan seçenekle belirleyin. Her iki modelde gözlenen seçimlerin hangi puanları belirleyebildiği sonucuna varın.
    1. Varsayılan seçenek varken ve yokken $P(\textrm{apple}) / P(\textrm{orange})$ oranını karşılaştırın. Gerçek kullanıcıların bu oranı sabit tutmayacağı bir seçim durumu betimleyin.

<!--en:7e67f4b0-->
1. **Log-sum-exp.** $\mathrm{lse}(a, b) = \log(\exp(a) + \exp(b))$ fonksiyonu :numref:`subsec_softmax_and_derivatives` içindeki iki argümanlı log-sum-exp fonksiyonudur; dolayısıyla gradyanı $(a, b)$ ikilisinin softmax değeridir.
    1. Sağ taraftaki eşitlik tam olarak $a = b$ olduğunda sağlanmak üzere
       $$\max(a, b) < \mathrm{lse}(a, b) \leq \max(a, b) + \log 2,$$
       eşitsizliğini ispatlayın ve $\max(a, b)$ değerine olan farkın istenildiği kadar küçültülebileceğini gösterin. İpucu: genelliği bozmadan $b = 0$ ve $a \geq 0$ alın.
    1. Her $\lambda > 0$ için
       $$\max(a, b) < \lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \leq \max(a, b) + \lambda^{-1} \log 2,$$
       olduğunu ispatlayın ve $\lambda \to \infty$ iken $\lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \to \max(a, b)$ sonucuna varın.
    1. Benzer bir düzgün minimum oluşturun.
    1. Tanımı ve her iki sınırı $q$ sayıya genişleterek $\max_i a_i$ değerine olan farkın en fazla $\log q$ olduğunu gösterin.
   :exlabel:`ex_softmax-regression-realsoftmax`

<!--en:d05ef142-->
1. **Sıcaklık.** $P = \mathrm{softmax}(\mathbf{o})$ ve $T$ sıcaklığındaki dağılım $\mathrm{softmax}(\mathbf{o}/T)$ olsun. $\alpha > 0$ için $Q(i) \propto P(i)^\alpha$ olacak biçimde başka bir $Q$ dağılımı seçtiğimizi varsayın.
    1. Hangi $\alpha$ seçimi sıcaklığı iki katına çıkarmaya karşılık gelir? Hangisi yarıya indirmeye karşılık gelir?
    1. $q$ logitten tam olarak $s$ tanesinin en büyük değere ulaştığını varsayın. $T \to 0$ iken $\mathrm{softmax}(\mathbf{o}/T)$ limitini bulun.
    1. $\bar{o} = \frac{1}{q}\sum_j o_j$ ortalama logit olsun. Büyük $T$ değerleri için
       olduğunu gösterin:
       $$\mathrm{softmax}(\mathbf{o}/T)_i = \frac{1}{q} + \frac{o_i - \bar{o}}{qT} + O(T^{-2}).$$
    1. Sıcaklık ölçekleme, sınıflandırıcının logitleri sabit tutulurken ayrılmış bir küme üzerinde çapraz entropiyi en aza indirerek tek bir $T$ parametresi uydurur. Bu çapraz entropinin $\beta = 1/T$ değişkeninin dışbükey bir fonksiyonu olduğunu ve böylece uydurma işleminin tek boyutlu bir dışbükey problem olduğunu gösterin. İpucu: :exref:`ex_softmax-regression-hessian` alıştırmasındaki $g$ fonksiyonunun dışbükeyliğini kullanın.
   :exlabel:`ex_softmax-regression-temperature`

<!--en:16f1b8ea-->
1. **Ayrılabilir veri.** ● Bazı $(\mathbf{W}, \mathbf{b})$ parametrelerinin her eğitim örneğini eşitlik olmaksızın doğru sınıflandırdığını varsayın: her örnekte gerçek sınıfın logiti diğer tüm logitleri kesin olarak aşar. $c > 0$ için ölçeklenmiş $(c\mathbf{W}, c\mathbf{b})$ parametrelerini ele alın.
    1. Her eğitim örneğinin çapraz entropi kaybının $c$ büyüdükçe kesin olarak azaldığını ve $c \to \infty$ iken $0$ değerine yakınsadığını gösterin.
    1. Eğitim kaybının hiçbir en küçükleyeni olmadığı ve eğitim kaybı $0$ değerine giden her parametre dizisinin normunun sınırsız olduğu sonucuna varın.
    1. Eğitim kaybına hem ağırlıklara hem de ek girdilere uygulanan :numref:`sec_weight_decay` içindeki ağırlık sönümü cezasını, $\lambda > 0$ ile $\frac{\lambda}{2}(\|\mathbf{W}\|^2 + \|\mathbf{b}\|^2)$ terimini ekleyin. Cezalı kaybın bir en küçükleyeni bulunduğunu gösterin.
   :exlabel:`ex_softmax-regression-separable`

<!--en:8b1b1974-->
1. **Olasılıklar üzerinde karesel hata.** Çapraz entropi yerine tahmin edilen olasılıkları one-hot etikete $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|^2$ karesel kaybıyla uydurabilirdik.
    1. Softmax türevlerinin $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}(j = k) - \hat{y}_j)$ olduğunu gösterin ve bunları kullanarak karesel kaybın logitlere göre gradyanını hesaplayın.
    1. İki sınıf için her iki kaybı da $m$ payının fonksiyonları olarak yazın ve $m$ değişkenine göre türevlerini hesaplayın. $m \to -\infty$ iken, yani yüksek güvenli bir hatada, karesel kaybın türevi 0 değerine giderken çapraz entropinin türevinin $-1$ değerine gittiğini gösterin.
    1. Bu farkın eğitime yüksek güvenli yanlış tahminlerle başlayan bir model için ne anlama geldiğini açıklayın.

<!--en:737c4e99-->
1. [code] **Gumbel-maksimum hilesi.** ● Bir etiketin her logiti bağımsız gürültüyle bozup en yüksek bozulmuş puanlı sınıfı bildirerek, yani $y = \operatorname*{argmax}_i \, (o_i + \gamma_i)$ ile üretildiğini varsayın. Gauss gürültüsü, sınıf olasılıklarının kapalı biçimi bulunmayan probit modelini verir; bir başka gürültü dağılımı ise softmax olasılıklarını tam olarak yeniden üretir. $\gamma_1, \ldots, \gamma_q$, birikimli dağılım fonksiyonu $P(\gamma \leq z) = \exp(-\exp(-z))$ olan standart [Gumbel dağılımından](https://en.wikipedia.org/wiki/Gumbel_distribution) bağımsız ve özdeş dağılımlı çekilişler olsun.
    1. $P(o_k + \gamma_k \leq z) = \exp(-\exp(o_k)\exp(-z))$ olduğunu gösterin.
    1. $P\left(\operatorname{argmax}_i \, (o_i + \gamma_i) = k\right) = \mathrm{softmax}(\mathbf{o})_k$ olduğunu gösterin. İpucu: $o_k + \gamma_k$ değerine koşullandırın ve $u = \exp(-z)$ değişken değiştirmesini kullanın.
    1. Gürültüyü $\gamma_i \mapsto T\gamma_i$ biçiminde ölçeklemenin $\mathrm{softmax}(\mathbf{o}/T)$ dağılımından örnekleme yaptığı sonucuna varın.
    1. Sonucunuzu sayısal olarak doğrulayın: $\mathbf{o} = (1.0, 2.2, 0.3)$ ve $T \in \{0.25, 1, 4\}$ için $10^5$ adet $\operatorname{argmax}_i (o_i + T\gamma_i)$ örneği çekin ve etiket sıklıklarının Monte Carlo hatası payı içinde $\mathrm{softmax}(\mathbf{o}/T)$ ile eşleştiğini teyit edin.
   :exlabel:`ex_softmax-regression-gumbel-max-trick`

<!--en:50084103-->
[Tartışmalar](https://d2l.discourse.group/t/46)

<!--en:36f0b13e-->
Softmax regresyonu: kategorik olasılıklar için doğrusal modeller<br>**one-hot kodlama · afin logitler · softmax · kaydırma değişmezliği · çapraz entropi · $\hat{\mathbf{y}} - \mathbf{y}$ gradyanı · sıcaklık**

<!--en:51e06648-->
::: {.slide title="Skaler Regresyon Sırasız Kategorilerde Neden Başarısız Olur?"}

<!--en:d152545d-->
[Motivasyon ve Başarısızlık Kipi]{.kicker}

<!--en:030ddbb0-->
Giysi fotoğraflarını sürekli skaler regresyon yoluyla $q = 10$ sırasız kategoriye ayırmak hemen çöker:

<!--en:1e6a103a-->
- **Keyfi metrik sıralama:** $\hat{y} = 5.5$ tahmini fotoğrafı palto ($5$) ile sandaletin ($6$) ortasına yerleştirerek sahte bir sayısal sıralama dayatır.

<!--en:1f91e0b4-->
- **Çarpık karesel hata cezaları:** $\frac{1}{2}(\hat{y} - y)^2$ altında tişörtü ($1$) botla ($10$) karıştırmak, pantolonla ($2$) karıştırmaktan $(10 - 1)^2 = 81\times$ daha maliyetlidir.

<!--en:f8880c0c-->
- **Kalibre edilmiş dağılım gereksinimi:** Sonraki karar aşamaları tüm $q$ aday sınıf üzerinde eksiksiz bir $\hat{\mathbf{y}} \in \Delta^q$ olasılık vektörü ister.

<!--en:cf1d8eda-->
::: {.slide title="One-Hot Kodlama Kategorileri Dağılım Olarak Temsil Eder"}

<!--en:6aeaf080-->
[Hedef Temsili]{.kicker}

<!--en:7633bef6-->
Dört piksel özniteliğine $(x_1, x_2, x_3, x_4)$ ve kedi ($1$), tavuk ($2$), köpek ($3$) olmak üzere $q = 3$ sınıfa sahip $2 \times 2$ boyutlu gri tonlamalı bir görüntüyü ele alın:

<!--en:8ff99205-->
- **One-hot etiket vektörü:** $y \in \{1, \ldots, q\}$ sınıfını $y_y = 1$ ve diğer konumlarda $0$ olacak biçimde $\mathbf{y} \in \{0, 1\}^q$ olarak kodlayın: kedi $(1, 0, 0)$, tavuk $(0, 1, 0)$, köpek $(0, 0, 1)$.

<!--en:4014c6b7-->
- **Bakışımlı simpleks köşeleri:** Birbirinden farklı her kategori çifti tam $\|\mathbf{e}_i - \mathbf{e}_j\|_2 = \sqrt{2}$ Öklid uzaklığında durur ve her türlü yapay sıralamayı ortadan kaldırır.

<!--en:4dc9e57d-->
- **Bellek kuralı:** Matematik gösterimi one-hot $\mathbf{y} \in \{0, 1\}^q$ kullanır; kod ise $y \in \{0, \ldots, q-1\}$ tam sayı indeksini $O(1)$ alanda saklar.

<!--en:28932788-->
::: {.slide title="Aday Sınıf Başına Bir Afin Puan (Logit)"}

<!--en:21279914-->
[Doğrusal Katman]{.kicker}

<!--en:d750184d-->
Softmax regresyonu her $j \in \{1, \ldots, q\}$ sınıfına kendine ait bir ağırlık vektörü $\mathbf{w}_j \in \mathbb{R}^d$ ve ek girdi $b_j \in \mathbb{R}$ atar:

<!--en:a0a2f725-->
- **Normalleştirilmemiş sınıf puanları, yani logitler:** $\mathbf{x} \in \mathbb{R}^d$ girdisi için $j$ sınıfı $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ afin puanını alır.

<!--en:db0b14f8-->
- **Matris biçimi:** $\mathbf{w}_j$ sütunlarını $\mathbf{W} \in \mathbb{R}^{d \times q}$ içinde ve ek girdileri $\mathbf{b} \in \mathbb{R}^q$ içinde üst üste dizmek şu bağıntıyı verir:
  $$\mathbf{o} = \mathbf{W}^\top \mathbf{x} + \mathbf{b}$$

<!--en:45cff44f-->
- **Parametre sayısı:** $2\times 2$ boyutlu bir görüntü ($d=4, q=3$) $4\times 3 + 3 = 15$ parametre; $28\times 28$ boyutlu bir Fashion-MNIST görüntüsü ($d=784, q=10$) $7{,}840 + 10 = 7{,}850$ parametre kullanır.

<!--en:051da6b3-->
::: {.slide title="Softmax Operatörü Logitleri Olasılıklara Eşler"}

<!--en:2c199c46-->
[Olasılık Normalleştirmesi]{.kicker}

<!--en:3cedb8df-->
**Softmax** operatörü her logitin üstelini alır ve bölüşüm toplamına böler:

<!--en:0b0aa5ec-->
- **Somut izleme:** $\mathbf{o} = (1.0, 2.2, 0.3)$ logitlerinin üsteli $(2.72, 9.03, 1.35)$ olur (toplam $13.09$) ve $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$ verir.

<!--en:16ee7dbc-->
- **Geçerli simpleks ve sıra koruma:** Her $\hat{y}_j \in (0, 1)$, $\sum_j \hat{y}_j = 1$ ve $\operatorname{argmax}_j \hat{y}_j = \operatorname{argmax}_j o_j$ sağlanır.

<!--en:e1392bd8-->
::: {.slide title="Kaydırma Değişmezliği ve Log-Bahis Oranları"}

<!--en:c0b4c506-->
[Softmax İşleminin Yapısal Özellikleri]{.kicker}

<!--en:172408ed-->
Üstel fonksiyonlar toplamsal kaydırmaları sadeleşen ortak bir çarpana dönüştürür:

<!--en:0af42c52-->
- **Logit farkları log-bahis oranlarıdır:** $o_i - o_j = \log(\hat{y}_i / \hat{y}_j)$ olduğundan tavuk ($2.2$) ile kedi ($1.0$) arasındaki oran $e^{1.2} \approx 3.3\times$ olur.

<!--en:830d2ff2-->
- **Taşma güvencesi:** $c = \max_k o_k$ değerini çıkarmak her üssü $\le 0$ düzeyinde tutarak `float32` taşmasını ($o > 88.7$) önler.

<!--en:fc9c5e25-->
::: {.slide title="İki Sınıflı Softmax Lojistik Regresyona İndirgenir"}

<!--en:59cb1be9-->
[İkili Sınıflandırmayla Bağlantı]{.kicker}

<!--en:295d155f-->
$q = 2$ olduğunda kaydırma değişmezliği iki olasılığın yalnızca $o = o_1 - o_2$ skaler farkına bağlı olmasını gerektirir:

<!--en:4cd53c4e-->
- **Lojistik sigmoide eşdeğerlik:** Burada $\sigma(o) = (1 + e^{-o})^{-1}$ ve $\hat{y}_2 = 1 - \hat{y}_1 = \sigma(-o)$ olur.

<!--en:5e011d26-->
- **Yedekli parametrelendirme:** $(\mathbf{w}_1, b_1), (\mathbf{w}_2, b_2)$ parametreleri $o = \log(\hat{y}_1 / \hat{y}_2)$ log-bahis oranlı tek bir $(\mathbf{w}_1 - \mathbf{w}_2, b_1 - b_2)$ fark vektörüne sadeleşir.

<!--en:b9f2713f-->
::: {.slide title="Bir Mini Yığın Boyunca Softmax Vektörleştirmesi"}

<!--en:aea699a2-->
[Yığınlanmış Matris Formülasyonu]{.kicker}

<!--en:05d61d2a-->
Kodda $d$ öznitelikli $n$ örnekten oluşan bir mini yığını tek bir GEMM ve ardından satır bazlı bir softmax işlemiyle işleriz:

<!--en:3db3eec2-->
- **Tensör şekilleri:** $\mathbf{X} \in \mathbb{R}^{n \times d}$ çarpı $\mathbf{W} \in \mathbb{R}^{d \times q}$ artı yayılan $\mathbf{b} \in \mathbb{R}^{1 \times q}$, $\mathbf{O} \in \mathbb{R}^{n \times q}$ matrisini üretir.

<!--en:40a5e5f4-->
- **Satır bazlı normalleştirme:** Her $i$ satırını kendi $\sum_{k=1}^q \exp(O_{ik})$ bölüşüm toplamına bölün (`axis=1, keepdims=True`).

<!--en:eca08435-->
::: {.slide title="Softmax Karar Bölgelerinin Geometrisi"}

<!--en:a376ac07-->
[Doğrusal Karar Sınırları]{.kicker}

<!--en:2387ae60-->
Softmax logit sıralamasını koruduğundan, tüm $k \neq j$ için $o_j \ge o_k$ olan her yerde $j$ sınıfı kazanır:

<!--en:9a9bdfdf-->
- **Yarı uzayların arakesiti:** $o_j \ge o_k$ koşulu $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \ge 0$ biçiminde açılır; dolayısıyla her karar bölgesi $q - 1$ yarı uzayın kesişimiyle oluşan düz yüzlü bir **dışbükey çokyüzlüdür**.

<!--en:fec20a2a-->
- **İkili hiperdüzlem sınırları:** Komşu $j$ ve $k$ sınıfları logitlerinin eşitlendiği düz hiperdüzlem ($o_j = o_k$) boyunca buluşur.

<!--en:cf1fd0c7-->
- **Kapsam varsayımı:** Birbiriyle yarışan softmax çıktıları *ayrık ve sırasız* sınıflar varsayar; çok etiketli görevler etiket başına bağımsız ikili sigmoid kullanır.

<!--en:215f86e4-->
::: {.slide title="Maksimum Olabilirlik Çapraz Entropi Kaybını Verir"}

<!--en:8661b186-->
[Olasılıksal Kayıp Türetimi]{.kicker}

<!--en:979f3d60-->
$\hat{y}_j = P(y = j \mid \mathbf{x})$ altında gerçek $y$ sınıfını (one-hot $\mathbf{y} \in \{0, 1\}^q$) gözlemlemenin negatif log-olabilirliği **çapraz entropi kaybıdır**:

<!--en:f5b7b7f0-->
- **Sınır davranışı:** $\hat{y}_y \to 1$ iken $l \to 0$ olur ve $\hat{y}_y \to 0$ iken $+\infty$ değerine ıraksayarak yüksek güvenli hataları ağır biçimde cezalandırır.

<!--en:e0363296-->
- **$(0.21, 0.69, 0.10)$ üzerinde somut izleme:** Gerçek tavuk ($y = 2$) $-\log 0.69 \approx 0.37\text{ nats}$ tutar; gerçek köpek ($y = 3$) altı kat sıçrayarak $-\log 0.10 \approx 2.30\text{ nats}$ düzeyine çıkar.

<!--en:53e48b49-->
::: {.slide title="Softmax Olasılıklarında Karesel Hata Neden Başarısız Olur?"}

<!--en:cf6aff1d-->
[Optimizasyon Tuzağı: Ağır Hatalarda Kaybolan Gradyanlar]{.kicker}

<!--en:c06df28a-->
Softmax çıktılarında $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ karesel hatasını en aza indirmek yüksek güvenli ağır hatalarda takılıp kalır:

<!--en:430d20bf-->
- **Softmax Jacobi matrisi doygunluğu:** $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}_{j=k} - \hat{y}_j)$ ifadesi $\hat{y}_k$ çarpanı taşıdığından, $\hat{y}_y \to 0$ olan her sınıfın logit türevi kaybolur.

<!--en:0fe7cb75-->
- **Çapraz entropide log ve exp birbirini sadeleştirir:** İki sınıflı $m = o_y - o_{\text{other}} \ll 0$ payı için karesel kayıp gradyanı $-2\sigma(m)(1-\sigma(m))^2 \to 0$ olurken çapraz entropi gradyanı $-(1-\sigma(m)) \to -1$ olarak tam birim geri çağırıcı kuvvet sağlar.

<!--en:80ede376-->
::: {.slide title="Log-Sum-Exp Biçimi ve Artık Gradyan"}

<!--en:b583b4e5-->
[Tam Gradyan Türetimi]{.kicker}

<!--en:e005eb53-->
Çapraz entropiyi **log-sum-exp** fonksiyonu aracılığıyla doğrudan $\mathbf{o}$ logitleri cinsinden yazma:

<!--en:7c84373d-->
$o_j$ değişkenine göre türev almak tam artık vektörünü verir:

<!--en:9da05788-->
- **Tahmin eksi gözlem:** $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$ ve gerçek tavuk $\mathbf{y} = (0, 1, 0)$ için $\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$ tavuğu güçlendirir ve rakipleri orantılı biçimde bastırır.

<!--en:6e109b2e-->
::: {.slide title="Ağırlık Gradyanları ve Bütünsel Dışbükeylik"}

<!--en:65b1925a-->
[Parametrelere Zincir Kuralı]{.kicker}

<!--en:d907fa48-->
$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ üzerinden geri yayılım mini yığın parametre gradyanlarını verir:

<!--en:690f32bf-->
- **Şablon iteleme:** Tek bir $\mathbf{x}$ örneği için $-\nabla_{\mathbf{w}_j} l = (y_j - \hat{y}_j)\mathbf{x}$ gerçek sınıf şablonunu $\mathbf{w}_y$, $\mathbf{x}$ girdisine doğru çeker ve rakip $\mathbf{w}_{j \neq y}$ şablonlarını uzağa iter.

<!--en:6533be40-->
- **Bütünsel dışbükeylik:** Logit Hesse matrisi $\nabla^2_{\mathbf{o}}\, l = \mathrm{diag}(\hat{\mathbf{y}}) - \hat{\mathbf{y}}\hat{\mathbf{y}}^\top \succeq \mathbf{0}$ kategorik bir kovaryans matrisi olduğundan $L(\mathbf{W}, \mathbf{b})$ bütünsel olarak dışbükeydir.

<!--en:07b3daa1-->
::: {.slide title="Bilgi Kuramsal Bakış: Şaşırtıcılık, Entropi ve KL"}

<!--en:aada7e2a-->
[Neden Çapraz Entropi Denir?]{.kicker}

<!--en:88616b71-->
Shannon'ın bilgi teorisinde $p$ olasılıklı bir olay $-\log p$ **şaşırtıcılığı** taşır:

<!--en:fa1a23c8-->
- **Entropi + KL ıraksamasına ayrışma:**
  $$H(\mathbf{p}, \hat{\mathbf{p}}) = -\sum_{j=1}^q p_j \log \hat{p}_j = H(\mathbf{p}) + D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}})$$

<!--en:6f00544a-->
- **Gibbs eşitsizliği ($D_{\mathrm{KL}} \ge 0$):** $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = 0 \iff \hat{\mathbf{p}} = \mathbf{p}$ olduğundan, tahmin edilen olasılıklar gerçek koşullu dağılımla $\hat{\mathbf{p}} = \mathbf{p}$ eşleştiğinde beklenen çapraz entropi tekil olarak en aza iner ve uygun puanlama kuralı oluşturur.

<!--en:6dd172eb-->
::: {.slide title="0–1 Hatası İçin Düzgün Vekil Olarak Çapraz Entropi"}

<!--en:4912f6ba-->
[Doğruluk ve Türevlenebilir Eğitim]{.kicker}

<!--en:72cb2216-->
Bir örneğin sınıflandırma **payını** gerçek sınıf logiti eksi en yüksek rakip logit olarak tanımlayın: $m = o_y - \max_{j \neq y} o_j$.

<!--en:31c11dd5-->
- **Sıfır-bir hatası türevlenemez:** Sınıflandırıcı $m < 0$ olduğunda hata yapar, $m > 0$ olduğunda başarılı olur. Bu basamak fonksiyonunun türevi var olduğu her yerde $0$ olduğundan sıfır gradyan sinyali üretir.

<!--en:011d2bcb-->
- **Dışbükey üst sınır:** Bit cinsinden iki sınıflı çapraz entropi $\log_2(1 + e^{-m})$, $0\text{--}1$ hatası üzerinde düzgün ve kesin azalan dışbükey bir üst sınırdır.

<!--en:950c63bb-->
- **Hata sınırı:** Yanlış sınıflandırılan her örnek ($m \le 0$) en az $\log 2 \approx 0.693\text{ nats}$ ($1\text{ bit}$) çapraz entropi kaybına yol açar.

<!--en:e9b79c77-->
::: {.slide title="Ayrılabilir Veri, Sınırsız Ağırlıklar ve Sıcaklık"}

<!--en:e803cd61-->
[Güven ve Karar Sınırları]{.kicker}

<!--en:00b8df06-->
Çapraz entropi $m > 0$ bölgesinde azalmaya devam ettiğinden, onu en aza indirmek her karar çoktan doğru hale geldikten sonra bile tahmin olasılıklarını $0$ ve $1$ uçlarına iter:

<!--en:48caf8af-->
- **Doğrusal ayrılabilir veride kaçan ağırlıklar:** $(\mathbf{W}, \mathbf{b})$ her eğitim noktasını doğru sınıflandırıyorsa ($m^{(i)} > 0$), $c \to \infty$ ile $(c\mathbf{W}, c\mathbf{b})$ ölçeklemesi karar sınırını değiştirmeden kaybı sınırsızca $0$ değerine sürükler; ağırlık sönümü ($\frac{\lambda}{2}\|\mathbf{W}\|_F^2$) sonlu bir en küçükleyeni geri kazandırır.

<!--en:2ab1d826-->
- **Sıcaklık ölçekleme:** Softmax öncesinde logitleri $T > 0$ değerine bölmek:
  $$\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T)$$
  $\operatorname{argmax}_j o_j$ kararını veya doğruluğu değiştirmeden $T \to 0$ iken dağılımı argmax yönünde keskinleştirir, $T \to \infty$ iken $(1/q, \ldots, 1/q)$ yönünde düzleştirir.

<!--en:a7ef2c68-->
::: {.slide title="Kavram Kontrolü: Softmax Değişmezliği ve Çapraz Entropi"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:289f582b-->
Aşağıdaki üç soruyu softmax ve çapraz entropi özelliklerinden yola çıkarak çözün:

<!--en:f8c9cf28-->
1. **Kaydırma değişmezliği:** $e^2 \approx 7.39$ olduğundan $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$ bilindiğine göre $\mathrm{softmax}(102, 100, 100)$ nedir ve sınıf $1$, sınıf $2$ değerinden kaç kat daha olasıdır?

<!--en:99d4cc00-->
2. **Dürüst kalibrasyon, Gibbs eşitsizliği:** $60\%$ olasılıkla gömlek ve $40\%$ olasılıkla tişört olan belirsiz görüntülerde hangi sabit tahmin daha düşük beklenen çapraz entropi elde eder: $(0.6, 0.4)$ mi yoksa $(0.9, 0.1)$ mi?

<!--en:bd9181db-->
3. **Vekil hata sınırı:** Bir sınıflandırıcı $60{,}000$ eğitim görüntüsü genelinde ortalama $0.10\text{ nats}$ çapraz entropi kaybına ulaşıyorsa en fazla kaç eğitim görüntüsünü yanlış sınıflandırmış olabilir?

<!--en:19bc6c25-->
**Yanıtlar:** **(1)** Her logitten $100$ çıkarmak $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$ verir ve oran $e^{102-100} = e^2 \approx 7.39$ olur. **(2)** $(0.6, 0.4)$ tahmini $H(\mathbf{p}) = -0.6\log 0.6 - 0.4\log 0.4 \approx 0.67\text{ nats}$ vererek $-0.6\log 0.9 - 0.4\log 0.1 \approx 0.98\text{ nats}$ alan $(0.9, 0.1)$ tahminini geçer. **(3)** Toplam kayıp $60{,}000 \times 0.10 = 6{,}000\text{ nats}$ ve her hata ($m \le 0$) en az $\log 2 \approx 0.693\text{ nats}$ tuttuğundan en fazla $6{,}000 / 0.693 \approx 8{,}656$ hata ($14.4\%$) yapılabilir.

<!--en:a25aa511-->
::: {.slide title="Özet: Softmax Regresyonu İçin Temel Çıkarımlar"}

<!--en:27de615d-->
[Temel Çıkarımlar]{.kicker}

<!--en:4a627f54-->
| Kavram | Matematiksel biçim | Temel özellik / uygulamalı rol |

<!--en:3096746b-->
| **One-hot hedef** | $\mathbf{y} \in \{0, 1\}^q,\; y_y = 1,\; \sum_j y_j = 1$ | Tüm sınıf çiftlerini eşit $\sqrt{2}$ uzaklığına yerleştirir; geçerli kategorik dağılımdır |

<!--en:e01156b6-->
| **Yığınlanmış afin logitler** | $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$ | $d \cdot q + q$ parametre (Fashion-MNIST üzerinde $7{,}850$); sınırlar düz hiperdüzlemdir |

<!--en:d4656ee0-->
| **Softmax operatörü** | $\hat{y}_j = \exp(o_j) / \sum_{k=1}^q \exp(o_k)$ | Sıra koruyucu ($\operatorname{argmax} \hat{y}_j = \operatorname{argmax} o_j$); kaydırma değişmez ($\mathrm{softmax}(\mathbf{o}+c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$) |

<!--en:7550af2d-->
| **Log-bahis ve $q=2$ limiti** | $o_i - o_j = \log(\hat{y}_i / \hat{y}_j),\; \hat{y}_1 = \sigma(o_1 - o_2)$ | Logit farkları log-bahis oranıdır; 2 sınıflı softmax ikili lojistik regresyona eşittir |

<!--en:65d6bb54-->
| **Çapraz entropi kaybı** | $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$ | Negatif log-olabilirlik; $(\mathbf{W}, \mathbf{b})$ cinsinden dışbükey; $0\text{--}1$ hatasını üstten sınırlar (hatalarda $\ge \log 2$) |

<!--en:299a326f-->
| **Logit ve ağırlık gradyanları** | $\nabla_{\mathbf{o}} l = \hat{\mathbf{y}} - \mathbf{y},\; \nabla_{\mathbf{W}} L = \frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}}-\mathbf{Y})$ | Tahmin eksi hedef; karesel hatanın aksine yüksek güvenli hatalarda sönümlenmez |

<!--en:76b48bf1-->
| **Sıcaklık ölçekleme** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T),\; T > 0$ | Sınıf tahminlerini değiştirmeden güveni ayarlar ($T \to 0$ argmax, $T \to \infty$ düzgün) |
