<!--en:daab1405-->
# Çok Katmanlı Algılayıcılar

<!--en:b74a442d-->
:numref:`chap_classification` içinde softmax regresyonu, girdi piksellerinin afin ağırlıklı bir toplamını alarak her giysi kategorisine $o_j = \sum_{i=1}^d x_i w_{ij} + b_j$ biçiminde puan verdi. Bu doğrusal biçim iki ağır kısıtı beraberinde getirir:

<!--en:f0655a23-->
1. **Monotonluk:** $x_i$ özniteliğini artırmak $o_j$ değerini her zaman aynı yöne iter ($w_{ij} > 0$ ise yukarı, $w_{ij} < 0$ ise aşağı). Oysa pek çok gerçek ilişki monoton değildir: vücut sıcaklığı $37^\circ\textrm{C}$ değerinden *her iki* yönde de saptığında insan sağlığı riski artar.

<!--en:e544564f-->
2. **Öznitelik etkileşimi olmaması:** $x_i$ özniteliğini bir birim artırmak, diğer her koordinatın değerinden bağımsız olarak $o_j$ değerini $w_{ij}$ kadar değiştirir. Oysa bir görüntüde $(13, 17)$ konumundaki parlak bir piksel; komşu piksellerin bir yaka, bir kol veya bir el çantası askısı oluşturmasına bağlı olarak tamamen farklı şeyler ifade eder.

<!--en:165d6340-->
:numref:`fig_mdl-mlp-temperature-risk` sıcaklık örneğini çizer. En iyi doğrusal puan sıcaklık boyunca yükselir; dolayısıyla hipotermisi olan bir hastayı en güvenli hasta olarak değerlendirir.

<!--en:8b60c68f-->
![Vücut sıcaklığına karşı sağlık riski. Risk $37^\circ\textrm{C}$ yakınında en düşüktür ve her iki tarafta yükselir; buna karşılık doğrusal bir puan yalnızca yükselebilir veya düşebilir. Kesikli çizgi, çizilen aralık üzerindeki en küçük kareler doğrusal uyumudur.](../img/mdl-mlp-temperature-risk.svg)

<!--en:15108105-->
Bir *çok katmanlı algılayıcı* (MLP), doğrusal bir çıktı katmanı son tahmini yapmadan önce bir afin gönderimi doğrusal olmayan bir *aktivasyon fonksiyonuyla* izleyerek ham girdileri öğrenilmiş ara temsillere dönüştüren bir veya daha fazla *gizli katmanı* araya ekleyip her iki kısıtı da aşar. Bu bölümde hiçbir doğrusal modelin dört noktalı XOR problemini çözemeyeceğini ispatlayacak, iki ReLU gizli birimiyle XOR problemini açık biçimde çözecek, sığ ve derin ağların hangi fonksiyonları temsil edebildiğini inceleyecek ve modern derin öğrenme genelinde kullanılan aktivasyon fonksiyonlarını karşılaştıracağız.

<!--en:4ea3043f-->
## Doğrusal Modellerin Sınırları: XOR Problemi

<!--en:bc5dfcbc-->
Öznitelik etkileşiminin olabilecek en çarpıcı gösterimi yalnızca dört veri noktası kullanır: birim karenin $\{0, 1\}^2$ köşeleri *dışlamalı VEYA* (XOR) ile etiketlenir ve burada ancak ve ancak *tam olarak bir* koordinat $1$ değerine eşitse $y = 1$ olur:

<!--en:72e5ed0e-->
Etkileşime dikkat edin: $x_1$ değerini $0$ değerinden $1$ değerine çevirmek $x_2 = 0$ olduğunda $y$ değerini artırır, ancak $x_2 = 1$ olduğunda $y$ değerini azaltır.

<!--en:d2974410-->
**Önerme.** Tüm $w_1, w_2, b \in \mathbb{R}$ için "$w_1 x_1 + w_2 x_2 + b > 0$ ise sınıf 1 tahmin et" doğrusal karar kuralı dört XOR noktasından en az birini yanlış sınıflandırır.

<!--en:da2de205-->
**İspat.** Çelişki elde etmek üzere bazı $w_1, w_2, b$ değerlerinin dört köşenin tamamını doğru sınıflandırdığını varsayalım. Sınıf 1'e ait iki nokta olan $(0, 1)$ ve $(1, 0)$ sırasıyla $w_2 + b > 0$ ve $w_1 + b > 0$ gerektirir; bunların toplamı $w_1 + w_2 + 2b > 0$ verir. Öte yandan sınıf 0'a ait iki nokta olan $(0, 0)$ ve $(1, 1)$ sırasıyla $b \leq 0$ ve $w_1 + w_2 + b \leq 0$ gerektirir; bunların toplamı da $w_1 + w_2 + 2b \leq 0$ verir ve doğrudan bir çelişki doğurur. $\blacksquare$

<!--en:a68fed3e-->
Geometrik olarak birim karenin her iki köşegeni de $(1/2, 1/2)$ orta noktasını paylaşır (:numref:`fig_mdl-mlp-xor-diagonals`); bu noktada herhangi bir afin fonksiyon her iki köşegenin uç noktalarındaki değerlerinin ortalamasına eşittir, dolayısıyla hiçbir doğru bu iki köşegeni birbirinden ayıramaz.

<!--en:615b49f2-->
![Sınıfa göre etiketlenmiş dört XOR noktası. Her köşegen bir sınıfa ait iki noktayı birleştirir ve iki köşegen $(1/2, 1/2)$ noktasında kesişir; bu nedenle hiçbir doğru sınıfları birbirinden ayıramaz.](../img/mdl-mlp-xor-diagonals.svg)

<!--en:042165d3-->
## Gizli Katmanlar

<!--en:61903b5f-->
### Model

<!--en:11de8134-->
Doğrusallıktan kurtulmak için bir MLP, girdi öznitelikleri ile çıktı katmanı arasına bir veya daha fazla *gizli katman* yerleştirir (:numref:`fig_mlp`). Bir $\mathbf{X} \in \mathbb{R}^{n \times d}$ mini yığın tasarım matrisi ($n$ örnek, $d$ girdi özniteliği) için $h$ genişliğindeki tek bir gizli katman $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$ ağırlıklarını ve $\mathbf{b}^{(1)} \in \mathbb{R}^h$ *ek girdilerini* (bias) tutarken, çıktı katmanı $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ ağırlıklarını ve $\mathbf{b}^{(2)} \in \mathbb{R}^q$ ek girdilerini tutar. İki katmanlı (tek gizli katmanlı) MLP şunu hesaplar:

<!--en:10a4ad8a-->
burada ek girdiler satırlar boyunca yayınlanır ve doğrusal olmayan $\phi$ *aktivasyon fonksiyonu*, $\mathbf{H} \in \mathbb{R}^{n \times h}$ gizli *aktivasyonlarını* üretmek üzere $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ *ön aktivasyonları* üzerinde eleman bazında etki eder. Buradaki parametre sayısı $(d + 1)h + (h + 1)q$ olur. Fashion-MNIST ($d = 784, q = 10$) üzerinde $h = 256$ birimli bir gizli katmanda $785 \times 256 + 257 \times 10 = 203{,}530$ parametre vardır; bu, softmax regresyonunun $7{,}850$ parametresinin 26 katıdır.

<!--en:016af59b-->
![4 girdili, 5 gizli birimli 1 gizli katmanlı ve 3 çıktılı bir MLP. Parametreli iki katmanın ikisi de tam bağlıdır.](../img/mlp.svg)

<!--en:b9cb8e41-->
### Doğrusal Olmayan Dönüşümün Rolü

<!--en:92f084c4-->
Doğrusal olmayan $\phi$ aktivasyonu neden zorunludur? $\phi$ fonksiyonunu çıkardığımızı ($\phi(z) = z$ seçtiğimizi), dolayısıyla $\mathbf{H} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ olduğunu varsayalım. $\mathbf{H}$ matrisini çıktı denkleminde yerine koymak iki katmanı yeniden tek bir afin dönüşüme çökertir:

<!--en:3dba74a7-->
Doğrusal olmayan bir dönüşüm olmadan istenildiği kadar tam bağlı katmanı üst üste dizmek fonksiyon ailesini hiçbir zaman tek bir doğrusal katmanın ötesine genişletmez (hatta bir gizli katman $\min(d, q)$ değerinden daha darsa $\mathbf{W}$ matrisini gerçekten düşük kerteyle kısıtlar; bkz. Alıştırma :exref:`ex_mlp-linear-networks`). *Düzeltilmiş doğrusal birim* (ReLU) gibi eleman bazında doğrusal olmayan bir dönüşüm eklemek,

<!--en:627baa15-->
bu cebirsel çökmeyi önler.

<!--en:a8ea99a7-->
### İki ReLU Birimiyle XOR Problemini Çözme

<!--en:4329186c-->
ReLU aktivasyonlarıyla yalnızca $h = 2$ birimli bir gizli katman XOR problemini temiz biçimde çözer :cite:`Goodfellow.Bengio.Courville.2016`. Şöyle seçelim:

<!--en:4ed0c703-->
Her iki gizli birim de $s = x_1 + x_2$ koordinat toplamına bağlıdır: birim 1 $h_1 = \mathrm{ReLU}(s) = s$ hesaplar; birim 2 ise $h_2 = \mathrm{ReLU}(s - 1)$ hesaplayarak *yalnızca* $s = 2$ olduğunda ($(1, 1)$ noktasında) etkinleşir ve böylece $o = h_1 - 2h_2$ ifadesi $2$ çıkarıp çıktıyı yeniden $0$ düzeyine katlar:

<!--en:89b7f5f3-->
:numref:`fig_mdl-mlp-xor` içindeki geometriye bakın: gizli katman sınıf 1'e ait $(0, 1)$ ve $(1, 0)$ köşelerinin *ikisini de* birebir aynı $(1, 0)$ gizli noktasına gönderir; böylece gizli uzaydaki (sağ) $h_1 - 2h_2 = 1/2$ doğrusu, girdi uzayında (sol) yarı uzay olmayan $1/2 < x_1 + x_2 < 3/2$ köşegen şeridini kesip ayırabilir.

<!--en:6615ddbc-->
![İki ReLU gizli birimiyle XOR problemini çözme. Sol: $(x_1, x_2)$ girdi uzayında ağ $1/2 < x_1 + x_2 < 3/2$ köşegen şeridi içinde sınıf 1 tahmin eder. Sağ: $(h_1, h_2)$ gizli uzayında sınıf 1'e ait iki nokta $(1, 0)$ üzerine çöker ve burada tek bir $h_1 - 2h_2 = 1/2$ doğrusu sınıfları ayırır.](../img/mdl-mlp-xor.svg)

<!--en:1495041a-->
### Daha Derin Ağlar

<!--en:f87c329f-->
Daha genel olarak $K$ katmanlı bir MLP, $\mathbf{H}^{(0)} = \mathbf{X}$ üzerine $K - 1$ gizli katmanı üst üste dizer,

<!--en:940dfe47-->
ve ham girdilerden sınıf logitlerine uzanan bileşimsel bir temsil hiyerarşisi kurar.

<!--en:44232d7e-->
## İfade Gücü

<!--en:11613b98-->
### Evrensel Yaklaşıklama

<!--en:5bdd0f99-->
Tek bir gizli katmanın ($K = 2$) hesaplayabildiği fonksiyonlar sınıfı ne kadar zengindir? Gerçek sayı doğrusunda ($d = 1$) her $a_j\,\mathrm{ReLU}(x - t_j)$ ReLU gizli birimi, kendi $t_j$ düğümünün solunda düz kalan ve sağında eğimi $a_j$ kadar değiştiren bir *menteşe* katkısı sağlar (:numref:`fig_mdl-mlp-uat-hinges`). $h$ menteşeyi bir sabitle toplamak $h$ iç düğümlü herhangi bir sürekli parçalı doğrusal çoklu doğru üretir; kapalı ve sınırlı bir $[a, b]$ aralığındaki her sürekli fonksiyon yeterince ince bir çoklu doğruyla herhangi bir $\epsilon > 0$ hata payı içinde düzgün olarak yaklaşıklandığından, yeterince geniş tek bir ReLU gizli katmanı her sürekli tek boyutlu fonksiyonu keyfi hassasiyetle yaklaşıklar.

<!--en:ec348c07-->
![Bir aralık üzerindeki düzgün bir eğrinin, her eğim değişimi başına bir gizli birim düşecek biçimde $a_j\,\mathrm{ReLU}(x - t_j)$ ReLU menteşelerinin toplamıyla yaklaşıklanması.](../img/mdl-mlp-uat-hinges.svg)

<!--en:95678bcc-->
*Evrensel yaklaşıklama teoremi* bu olguyu keyfi $d$ girdi boyutuna genelleştirir: tek gizli katmanlı bir MLP, sürekli ve polinom olmayan *herhangi* bir $\phi$ aktivasyon fonksiyonunu kullanarak $\mathbb{R}^d$ uzayının herhangi bir tıkız alt kümesi üzerindeki *her* sürekli fonksiyonu keyfi düzgün doğrulukla yaklaşıklar :cite:`Cybenko.1989,Leshno.Lin.Pinkus.ea.1993` (sırt fonksiyonları ve Stone-Weierstrass teoremi üzerinden iki boyutlu bir ispat için bkz. Alıştırma :exref:`ex_mlp-one-hidden-layer`).

<!--en:ea3212a1-->
### Derinlik ve Uzay Katlama

<!--en:85c8124e-->
Tek bir gizli katman şimdiden her şeyi yaklaşıkabiliyorsa neden *derin* ağlar kuruyoruz? Çünkü evrensel yaklaşıklama ne tek bir katmanın *kaç birime* gereksinim duyduğu ($d$ ile üstel büyüyebilir) ne de gradyan inişinin sonlu veriden öğrenip genelleme yapabileceği hakkında hiçbir şey söyler.

<!--en:8e740a37-->
Derinlik, uzay katlayan gönderimleri *bileştirerek* üstel parametre verimliliğine ulaşır :cite:`Telgarsky.2016`. İki ReLU birimiyle $[0, 1]$ üzerinde hesaplanan tek boyutlu çadır fonksiyonunu ele alalım:

<!--en:851128a6-->
bu fonksiyon $[0, 1/2]$ üzerinde $0$ değerinden $1$ değerine yükselir ve $[1/2, 1]$ üzerinde yeniden $0$ değerine düşer (:numref:`fig_mdl-mlp-depth-folding`). $g$ fonksiyonunu kendisiyle bileştirmek her katmanda $[0, 1]$ aralığını ikiye katlar: $g \circ g$ fonksiyonunun $4$ doğrusal parçası, $g \circ g \circ g$ fonksiyonunun $8$ doğrusal parçası vardır ve $2$ ReLU birimli $m$ gizli katmanın (toplam $2m$ birim) hesapladığı $m$ katlı $g^{\circ m}$ bileşkesi $2^m$ doğrusal parçalı bir testere dişi dalga üretir. Aynı $2^m$ parçalı testere dişini *tek* bir gizli katmanla temsil etmek en az $2^m - 1$ gizli birim gerektirir ($m = 10$ olduğunda $10$ katmana yayılmış $20$ birim karşısında tek katmanda $1{,}023$ birim).

<!--en:76aa9b96-->
![İki ReLU birimli $g$ çadır fonksiyonunu kendisiyle $m$ kez bileştirmek her katmanda doğrusal parça sayısını iki katına çıkarır ve yalnızca $2m$ gizli birimle $2^m$ parça üretir.](../img/mdl-mlp-depth-folding.svg)

<!--en:675c3560-->
## Aktivasyon Fonksiyonları

<!--en:9cf309ab-->
Evrensel yaklaşıklama için polinom olmayan neredeyse her $\phi$ yeterli olsa da gradyan inişiyle optimizasyon kritik biçimde $\phi'(z)$ türevine bağlıdır. Ön aktivasyonu $z_j = \sum_i x_i w^{(1)}_{ij} + b^{(1)}_j$ ve aktivasyonu $h_j = \phi(z_j)$ olan gizli birim $j$ için zincir kuralı, gelen her ağırlık gradyanını yerel $\phi'(z_j)$ eğimiyle ölçekler:

<!--en:c0464431-->
$\phi'(z_j) \approx 0$ olan her yerde gradyan akışı durma noktasına gelir. :numref:`fig_mdl-mlp-activations` dört temel aktivasyonu ve türevlerini karşılaştırır.

<!--en:9eff52d6-->
![Dört $\phi(z)$ aktivasyon fonksiyonu ve $\phi'(z)$ türevleri (sağ): ReLU ve GELU (üst), sigmoid ve $\tanh$.](../img/mdl-mlp-activations.svg)

<!--en:9ac318dd-->
- **ReLU ve sızıntılı ReLU:** $\mathrm{ReLU}(z) = \max(z, 0)$ fonksiyonunun türevi $z > 0$ için $1$ ve $z < 0$ için $0$ değerindedir (uzlaşım gereği $z = 0$ noktasında $0$ alınır). Pozitif yarı doğrunun tamamında eğimi özdeş olarak $1$ olduğundan etkin ReLU birimleri $z$ büyüdükçe gradyanları asla zayıflatmaz :cite:`Nair.Hinton.2010,Glorot.Bordes.Bengio.2011`. Ancak bir birimin ağırlıkları her eğitim girdisinde $z < 0$ olacak biçimde kayarsa gradyanı kalıcı olarak sıfırlanır (*ölü ReLU*); $\alpha \approx 0.01$ ile *sızıntılı ReLU*, $\max(z, \alpha z)$, ölü birimlerin toparlanabilmesi için $z < 0$ bölgesinde küçük bir pozitif eğim tutar.

<!--en:1a5fba5c-->
- **GELU ve SiLU (Swish):** *Gauss hata doğrusal birimi* (Gaussian error linear unit) $\mathrm{GELU}(z) = z\,\Phi(z)$ (burada $\Phi$ standart normal birikimli dağılım fonksiyonudur) ve yakın akrabası $\mathrm{SiLU}(z) = z\,\sigma(z)$, ReLU'nun orijindeki kırılmasını yumuşatır ($z = 0$ noktasından $1/2$ eğimiyle ve $z \approx -0.75$ yakınında yumuşak bir negatif çukurla geçer) ve modern Transformer modellerinde varsayılan aktivasyonlar olarak görev yapar :cite:`Hendrycks.Gimpel.2016`.

<!--en:841d5af1-->
- **Sigmoid ve tanh:** Lojistik sigmoid $\sigma(z) = 1/(1 + e^{-z}) \in (0, 1)$ fonksiyonunun türevi $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \leq 1/4$ olurken, sıfır merkezli hiperbolik tanjant $\tanh(z) = (1 - e^{-2z})/(1 + e^{-2z}) = 2\sigma(2z) - 1 \in (-1, 1)$ (Alıştırma :exref:`ex_mlp-sigmoid-tanh`) fonksiyonunun türevi $1 - \tanh^2(z) \leq 1$ olur. Her ikisi de $|z|$ değeri $\sim 3$ ötesine büyüdükçe düz yatay asimptotlarda doyuma ulaşır ($\phi'(z) \to 0$) ve $\sigma'(z) \leq 1/4$ çarpanını $K$ katman boyunca çarpmak gradyanları en az $4^{-K}$ oranında küçültür (*kaybolan gradyanlar*, :numref:`sec_numerical_stability` içinde çözümlenir). Günümüzde sigmoid ve $\tanh$, ağırlıklı olarak yinelemeli mimarilerde sınırlı *geçitler* ve durum sıkıştırıcıları olarak kullanılır (:numref:`chap_modern_rnn`).

<!--en:30ac03ff-->
## Özet

<!--en:901c964b-->
Doğrusal modeller her koordinatta monotondur ve XOR gibi öznitelik etkileşimlerini yakalayamaz. Çok katmanlı algılayıcılar, doğrusal çıktı katmanından önce $\mathbf{H}^{(k)} = \phi(\mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)})$ gizli katmanlarını ekleyerek her iki kısıtı da aşar; doğrusal olmayan bir $\phi$ aktivasyonu olmadan üst üste dizilen afin dönüşümler tek bir doğrusal gönderime çöker. Sürekli ve polinom olmayan herhangi bir aktivasyona sahip yeterince geniş tek bir gizli katman tıkız bir küme üzerindeki her sürekli fonksiyonu yaklaşıkabilirken, $m$ gizli katmanı bileştirmek uzayı tekrar tekrar katlayarak $O(m)$ birimle $2^m$ doğrusal bölge oluşturur. Aktivasyon fonksiyonları arasında ReLU ($\max(z, 0)$) ve GELU ($z\Phi(z)$) gibi düzelticiler pozitif girdilerde birim veya birime yakın eğimi koruyarak derin sigmoid ya da $\tanh$ birim dizileri boyunca gradyanları zayıflatan kuyruk doymasından kaçınır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:6d21cc54-->
1. **Doğrusal ağlar.** Aktivasyon fonksiyonları olmadan katmanları üst üste dizmek afin gönderimleri başka bir afin gönderimde birleştirir. Girdi boyutu $d$, çıktı boyutu $q$ ve gizli genişlikleri $h_1, \ldots, h_{K-1}$ olan böyle bir ağı ele alın. Bu ağın tam olarak $\mathbf{W}$ ağırlık matrisinin kertesi en fazla $\min(h_1, \ldots, h_{K-1})$ olan $\mathbf{X}\mathbf{W} + \mathbf{b}$ afin gönderimlerini temsil ettiğini gösterin. Doğrusal bir modele gizli bir katman eklemenin modelin fonksiyon sınıfını kesin olarak daralttığı bir örnek vermek için bu sonucu kullanın.
   :exlabel:`ex_mlp-linear-networks`

<!--en:4e88943e-->
1. **Elle XOR.** :numref:`fig_mdl-mlp-xor`, sınıf 1'e ait iki girdiyi aynı gizli noktaya göndererek XOR hesaplayan iki birimli bir ReLU ağını gösterir.
    1. Yine XOR hesaplayan ancak sınıf 1'e ait iki girdiyi *ayrık* gizli noktalara gönderen iki birimli bir ReLU ağı için ağırlıklar bulun ve bunu dört girdi üzerinde doğrulayın.
    1. Tek bir ReLU gizli birimine ve doğrusal bir çıktıya sahip hiçbir ağın, çıktısına uygulanan hangi eşik seçilirse seçilsin XOR problemini doğru sınıflandıramayacağını gösterin.

<!--en:593b0620-->
1. **Sigmoid ve tanh.** İki sıkıştırıcı fonksiyon yakından ilişkilidir.
    1. $\tanh(z) = 2\sigma(2z) - 1$ olduğunu gösterin.
    1. Tanh gizli aktivasyonlu her MLP için aynı mimariye sahip ve aynı fonksiyonu hesaplayan sigmoid gizli aktivasyonlu bir MLP bulunduğunu ve tersinin de geçerli olduğunu gösterin. Ağırlıkların ve ek girdilerin nasıl değiştiğini belirtin.
   :exlabel:`ex_mlp-sigmoid-tanh`

<!--en:14d854db-->
1. **Derinlik ve doğrusal parçalar.** ● Gerçek sayı doğrusunda $h$ gizli birimli, tek gizli katmanlı bir ReLU ağının en fazla $h + 1$ doğrusal parçası varken, :numref:`fig_mdl-mlp-depth-folding` içindeki iki birimli çadırla yapılan her bileşke parça sayısını iki katına çıkarır. Bu problem, katman başına üç birimli bir ağ için derinlikten elde edilen kazancı tam olarak hesaplar.
    1. Girdi ağırlıkları $w_1 = w_2 = 1$ ile $w_3 = -1$ olan ve $-b_j/w_j$ eklem noktaları $1/6$, $2/6$ ve $4/6$ konumlarında bulunan üç $\mathrm{ReLU}(w_j x + b_j)$ gizli birimini ele alın. Ağın $f$ çıktısının $x = 0, 1/6, 2/6, 4/6, 1$ noktalarında sırasıyla $0, 1, 0, 1, 0$ değerlerini almasını sağlayacak çıktı ağırlıklarını ve çıktı ek girdisini seçin.
    1. $[0, 1]$ üzerinde $f \circ f$ bileşkesinin ve $m$ katlı $f \circ \cdots \circ f$ bileşkesinin doğrusal parçalarını sayın. $f$ ile bileşke almanın grafiği nasıl katladığı cinsinden, her bileşkenin parça sayısına ekleme yapmak yerine neden onu çarptığını açıklayın.
    1. Her biri üç birimli $m$ gizli katman içeren bir ağ $m$ katlı bileşkeyi hesaplar. Tek gizli katmanlı bir ağın aynı fonksiyonu temsil etmesi için kaç gizli birime gereksinimi olurdu? İki ağın parametre sayılarını karşılaştırın.

    *Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Problem 4.8'den uyarlanmıştır.*

<!--en:796303ed-->
1. **Tek gizli katman yeterlidir.** ● Gerçek sayı doğrusunda tek bir gizli katman, sürekli bir fonksiyonu eklem başına bir menteşe düşen bir çoklu doğruyla yaklaşıklar. Düzlemde yerleştirilecek eklem noktaları yoktur ve ispat başka bir fikre gereksinim duyar: yalnızca tek bir doğrultu boyunca değişen fonksiyonlar.
    1. $\psi$, $\mathbb{R}$ üzerinde sürekli olsun ve $\mathbf{w} \in \mathbb{R}^2$ alınsın. Tek bir gizli katmanın, $\mathbf{w}$ vektörüne dik her doğru boyunca sabit kalan $\psi(\mathbf{w}^\top \mathbf{x})$ *sırt fonksiyonunu* düzlemin herhangi bir tıkız alt kümesi üzerinde düzgün olarak yaklaşıkadığını gösterin.
    1. Stone-Weierstrass teoremi şunu ifade eder: Tıkız bir küme üzerindeki sürekli fonksiyonlardan oluşan bir küme toplamlar, çarpımlar ve skaler katlar altında kapalı olsun, sabitleri içersin ve birbirinden farklı her iki nokta için bu noktalarda farklı değerler alan bir fonksiyon barındırsın. O zaman tıkız küme üzerindeki her sürekli fonksiyon bu kümedeki fonksiyonların düzgün bir limitidir. $\boldsymbol{\omega} \in \mathbb{R}^2$ olmak üzere $\cos(\boldsymbol{\omega}^\top \mathbf{x})$ ve $\sin(\boldsymbol{\omega}^\top \mathbf{x})$ fonksiyonlarının sonlu doğrusal kombinasyonlarının böyle bir küme oluşturduğunu gösterin.
    1. Buradan tek bir gizli katmanın düzlemin tıkız bir alt kümesi üzerindeki herhangi bir sürekli fonksiyonu yaklaşıkadığı sonucunu çıkarın.
   :exlabel:`ex_mlp-one-hidden-layer`

    *Michael Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap4.html), Bölüm 4'ten uyarlanmıştır.*

<!--en:5eb13fea-->
[Tartışmalar](https://d2l.discourse.group/t/90)

<!--en:28d2bc2f-->
[Tartışmalar](https://d2l.discourse.group/t/91)

<!--en:efa9eb92-->
[Tartışmalar](https://d2l.discourse.group/t/226)

<!--en:69a8331d-->
[Tartışmalar](https://d2l.discourse.group/t/17984)

<!--en:f744bb21-->
Çok Katmanlı Algılayıcılar: Gizli Katmanlar ve Doğrusal Olmama<br>**XOR ve öznitelik etkileşimleri · gizli temsiller · evrensel yaklaşıklama · derinlikle katlama · aktivasyon türevleri**

<!--en:a72d7daf-->
::: {.slide title="Doğrusal Modellerin İki Yapısal Sınırı"}

<!--en:777ade46-->
[Doğrusallık Neden Başarısız Olur?]{.kicker}

<!--en:5cf723dc-->
- **Her koordinatta monotonluk:** $x_i$ özniteliğini artırmak $o_j = \sum_i x_i w_{ij} + b_j$ çıktısını her zaman aynı yöne iter; oysa vücut sıcaklığı karşısında sağlık riski gibi gerçek nicelikler $37^\circ\textrm{C}$ değerinin *her iki* tarafında da yükselir.

<!--en:1530da0d-->
- **Sıfır öznitelik etkileşimi:** $x_i$ özniteliğini $1$ artırmak diğer her özniteliğin değerinden bağımsız olarak $o_j$ değerini $w_{ij}$ kadar kaydırır; oysa parlak bir pikselin anlamı komşularının bir yaka mı yoksa bir kol mu oluşturduğuna bağlıdır.

<!--en:40147df7-->
- **Öğrenilmiş ara öznitelikler:** $d = 784$ piksel boyunca çok pikselli etkileşimleri elle tek tek saymak olanaksızdır; gizli katmanlar bunları doğrudan veriden öğrenir.

<!--en:6df5945f-->
::: {.slide title="XOR Problemi: Hiçbir Doğrunun Ayıramadığı Dört Nokta"}

<!--en:76b62535-->
[Öznitelik Etkileşimleri]{.kicker}

<!--en:1a53cc02-->
- **$\{0, 1\}^2$ üzerinde yön tersinmesi:** $x_1$ değerini $0$ değerinden $1$ değerine çevirmek $x_2 = 0$ olduğunda $y = x_1 \oplus x_2$ çıktısını *artırır*, ama $x_2 = 1$ olduğunda $y$ çıktısını *azaltır*.

<!--en:55d8e2ec-->
- **Olanaksızlığın cebirsel ispatı:** $(0, 1), (1, 0)$ noktalarında sınıf $1$ olması $w_1 + w_2 + 2b > 0$ gerektirirken $(0, 0), (1, 1)$ noktalarında sınıf $0$ olması $w_1 + w_2 + 2b \le 0$ gerektirir; bu bir çelişkidir. $\blacksquare$

<!--en:17e81d52-->
- **Ortak köşegen orta noktası:** Her iki köşegen de $(1/2, 1/2)$ noktasında kesişir; dolayısıyla her doğrusal sınıflandırıcı en az bir köşeyi yanlış sınıflandırır.

<!--en:45b028ee-->
::: {.slide title="Gizli Katmanlar: Afin Gönderimler ve Doğrusal Olmayan Dönüşüm"}

<!--en:ee7c2c3b-->
[MLP Mimarisi]{.kicker}

<!--en:b55afcd2-->
Bir MLP, çıktı katmanından önce bir $\mathbf{X} \in \mathbb{R}^{n \times d}$ mini yığınını öğrenilmiş $\mathbf{H} \in \mathbb{R}^{n \times h}$ temsillerine dönüştüren bir veya daha fazla *gizli katman* ekleyerek doğrusallığı aşar:

<!--en:f3394ccd-->
- **İlk katman parametreleri:** $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$ ve satırlara yayınlanan $\mathbf{b}^{(1)} \in \mathbb{R}^h$ ek girdisi, $\mathbf{Z} \in \mathbb{R}^{n \times h}$ ön aktivasyonlarını hesaplar.

<!--en:2975f9f5-->
- **Eleman bazında $\phi$ aktivasyonu:** Skaler ve doğrusal olmayan bir dönüşümü (örneğin $\mathrm{ReLU}(z) = \max(z, 0)$) eleman eleman uygular.

<!--en:892ac331-->
- **Çıktı katmanı:** $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ ve $\mathbf{b}^{(2)} \in \mathbb{R}^q$, $\mathbf{H}$ gizli özniteliklerini $\mathbf{O} \in \mathbb{R}^{n \times q}$ sınıf logitlerine gönderir.

<!--en:d4744a44-->
::: {.slide title="φ Olmadan Üst Üste Dizilen Doğrusal Katmanlar Neden Çöker?"}

<!--en:592b0463-->
[Doğrusal Olmamanın Rolü]{.kicker}

<!--en:519ca1dc-->
- **İfade gücünde sıfır kazanç:** $\phi$ olmadan üst üste dizilen doğrusal katmanlar çarpılarak yine XOR üzerinde başarısız olan tek bir $d \times q$ afin gönderime indirgenir.

<!--en:0c358352-->
- **Düşük kerteli darboğaz:** $h_k < \min(d, q)$ ise $\mathrm{rank}(\mathbf{W}) \le h_k$ olur ve doğrusal model sınıfını kesin biçimde *daraltır*.

<!--en:2c1b984d-->
- **Doğrusal olmama birleşme özelliğini engeller:** Eleman bazında $\mathrm{ReLU}(z) = \max(z, 0)$, $\mathrm{ReLU}(\mathbf{X}\mathbf{W}^{(1)})\mathbf{W}^{(2)}$ ifadesinin $\mathbf{X}(\mathbf{W}^{(1)}\mathbf{W}^{(2)})$ biçiminde çarpanlara ayrılmasını önler.

<!--en:37bf730c-->
::: {.slide title="İki ReLU Gizli Birimiyle XOR Problemini Açık Biçimde Çözme"}

<!--en:d9f29e36-->
[Yapıcı Örnek]{.kicker}

<!--en:3ca8bbe7-->
$h = 2$ ReLU gizli birimiyle, her iki birimin $s = x_1 + x_2$ koordinat toplamını $0$ ve $1$ eşikleriyle okumasını sağlayarak XOR problemini kapalı biçimde çözebiliriz:

<!--en:00930b57-->
- **Birim 1 ($h_1 = \mathrm{ReLU}(x_1 + x_2)$):** Dört köşenin tamamında $s \in \{0, 1, 2\}$ toplamını izler.

<!--en:0c635cba-->
- **Birim 2 ($h_2 = \mathrm{ReLU}(x_1 + x_2 - 1)$):** $(0, 0), (0, 1), (1, 0)$ noktalarında $0$ kalır ve *yalnızca* $(1, 1)$ noktasında etkinleşir ($h_2 = 1$); böylece $o = h_1 - 2h_2$ ifadesi $2$ çıkararak $(1, 1)$ noktasını yeniden $0$ değerine katlar.

<!--en:bb3c51a6-->
::: {.slide title="Alternatif XOR Ağırlıkları ve Tek Birim Sınırları"}

<!--en:eab2b661-->
[Yapıcı Örnek · Teklik]{.kicker}

<!--en:32fd6f9a-->
- **Ayrık gizli noktalar:** $h_1 = \mathrm{ReLU}(x_1 - x_2)$ ve $h_2 = \mathrm{ReLU}(x_2 - x_1)$ seçmek $(1, 0) \mapsto (1, 0)$ ve $(0, 1) \mapsto (0, 1)$ dönüşümünü yaparken sınıf 0'a ait $(0, 0)$ ve $(1, 1)$ köşelerinin ikisini de $(0, 0)$ noktasına çökertir; böylece $o = h_1 + h_2$ XOR problemini temiz biçimde çözer.

<!--en:a0d650b2-->
- **1 ReLU gizli birimi XOR problemini neden çözemez:** Tek bir $h_1 = \mathrm{ReLU}(w_1 x_1 + w_2 x_2 + b)$ birimi $(w_1, w_2)$ boyunca monotondur ve yalnızca tek bir yarı uzay ayırabilir; dolayısıyla $h \ge 2$ minimaldir.

<!--en:c1a071b6-->
::: {.slide title="XOR Geometrisi: Ayrılabilir Olana Kadar Uzayı Katlama"}

<!--en:5630e7d3-->
[Temsil Öğrenme]{.kicker}

<!--en:3caa76ff-->
$(x_1, x_2)$ girdi uzayını öğrenilen $(h_1, h_2)$ gizli uzayıyla yan yana görselleştirmek, gizli katmanların doğrusal olarak ayrılamayan kümeleri nasıl sınıflandırdığını ortaya koyar:

<!--en:7691ec0c-->
- **Girdi uzayı:** Ağ iki yarı uzayı kesiştirerek $1/2 < x_1 + x_2 < 3/2$ köşegen şeridini ayırır.

<!--en:b5591653-->
- **Gizli uzay (sağ):** $(x_1, x_2) \mapsto (h_1, h_2)$ gönderimi birim kareyi $x_1 + x_2 = 1$ boyunca katlayarak sınıf 1'e ait $(0, 1)$ ve $(1, 0)$ köşelerinin *ikisini de* tek bir $(1, 0)$ gizli noktasına çökertir.

<!--en:3ece3ca8-->
- **Doğrusal okuma:** Gizli uzayda tek bir $h_1 - 2h_2 = 1/2$ doğrusu sınıf $1$ ile sınıf $0$ kümelerini temiz biçimde ayırır.

<!--en:5838a916-->
::: {.slide title="Parametre Ölçeklenmesi ve Derin Bileşimsel Hiyerarşiler"}

<!--en:fafe39f2-->
[2 Katmandan K Katmana]{.kicker}

<!--en:1558fef5-->
- **Genel 1 gizli katman parametre sayısı:** $(d + 1)h + (h + 1)q = dh + h + hq + q$ parametre ve örnek başına $dh + hq$ çarpma-toplama işlemi.

<!--en:c306c86e-->
- **Fashion-MNIST üzerinde ilk katman baskınlığı ($d = 784, h = 256, q = 10$):** $\mathbf{W}^{(1)}, \mathbf{b}^{(1)}$ matrisleri $203{,}530$ parametrenin $785 \times 256 = 200{,}960$ tanesini, yani modelin neredeyse $99\%$ kadarını barındırır.

<!--en:bfd7bde0-->
- **İkinci bir gizli katman ekleme ($256 \to 256$):** $257 \times 256 = 65{,}792$ parametre ekler (toplam $269{,}322$).

<!--en:75d00da2-->
::: {.slide title="1B Evrensel Yaklaşıklama: ReLU Menteşelerinin Toplamı"}

<!--en:6f77220b-->
[İfade Gücü · Genişlik]{.kicker}

<!--en:6ba146f7-->
Tek bir gizli katman ($K = 2$) hangi fonksiyonları temsil edebilir? Gerçek sayı doğrusunda ($d = 1$) her $a_j\,\mathrm{ReLU}(x - t_j)$ ReLU birimi $t_j$ düğüm noktasında bir *menteşe* görevi görür:

<!--en:7a38b314-->
- **Parçalı doğrusal çoklu doğrular:** Birim $j$, $x \le t_j$ için $0$ değerindedir ve $x > t_j$ için toplam eğimi $a_j$ kadar değiştirir. $h$ menteşeyi bir çıktı ek girdisiyle toplamak $h$ iç düğümlü ($h + 1$ doğrusal parçalı) *herhangi* bir sürekli çoklu doğruyu oluşturur.

<!--en:a63f14d0-->
- **$[a, b]$ üzerinde düzgün yaklaşıklama:** Kapalı ve sınırlı bir aralıktaki her sürekli fonksiyon yeterince ince bir çoklu doğruyla herhangi bir $\epsilon > 0$ hata payı içinde yaklaşıklandığından, yeterince geniş tek bir ReLU katmanı her sürekli 1B fonksiyonu yaklaşıklar.

<!--en:1d80d496-->
::: {.slide title="Evrensel Yaklaşıklama Teoremi ve Sınırları"}

<!--en:f067cafb-->
[İfade Gücü · Garantiler ile Gerçeklik]{.kicker}

<!--en:5d6319af-->
- **Evrensel yaklaşıklama (Cybenko, 1989; Leshno vd., 1993):** Herhangi bir sürekli ve polinom olmayan $\phi$ ile tıkız $K \subset \mathbb{R}^d$ üzerindeki herhangi bir sürekli $f$ için 1 gizli katmanlı bir $g(\mathbf{x}) = \sum_{j=1}^h v_j\phi(\mathbf{w}_j^\top\mathbf{x} + b_j) + b^{(2)}$ MLP'si $\sup_{\mathbf{x} \in K}|f(\mathbf{x}) - g(\mathbf{x})| < \epsilon$ koşulunu sağlar.

<!--en:14428f82-->
- **Üstel genişlik laneti:** $\mathbb{R}^d$ içindeki salınımlı fonksiyonları tek bir gizli katmanla yakalamak $h = \Omega(\epsilon^{-d})$ birim gerektirebilir.

<!--en:ef37f232-->
- **Öğrenilebilirlik garantisi yoktur:** İyi ağırlıkların *var olduğunu* ispatlar; SGD'nin bunları bulacağını veya sonlu örneklemlerden genelleme yapacağını ispatlamaz.

<!--en:99e8375d-->
::: {.slide title="Derinlik Neden Önemlidir? Katlamaları Birleştirmek Parçaları Çarpar"}

<!--en:4cf6aebb-->
[İfade Gücü · Derinlik Verimliliği]{.kicker}

<!--en:4dbd856f-->
*Tek* bir gizli katmana birim eklemek menteşeleri birer birer eklerken ($h + 1$ doğrusal parça), katmanları üst üste dizmek uzay katlayan gönderimleri *bileştirir* ve doğrusal parça sayısını **çarpar** (Telgarsky, 2016):

<!--en:9e3085d6-->
- **2 ReLU birimli çadır gönderimi:** $[0, 1]$ üzerinde iki ReLU birimi simetrik çadır fonksiyonunu hesaplar:
  $$g(z) = 2\,\mathrm{ReLU}(z) - 4\,\mathrm{ReLU}(z - 1/2)$$

<!--en:34bd0548-->
- **Derinlik boyunca üstel katlama:** $g$ ile her bileşke $[0, 1]$ aralığını ikiye katlayarak doğrusal parçaları iki katına çıkarır: $g^{\circ m}$, her biri $2$ birimli yalnızca $m$ gizli katman (toplam $2m$ birim) kullanarak $2^m$ doğrusal parçaya ulaşır.

<!--en:811c3435-->
- **10 katman karşısında 1 katman:** $m = 10$ değerinde $20$ ReLU birimli derin bir ağ $2^{10} = 1{,}024$ parça üretir; bunu tek bir gizli katmanla yakalamak $2^{10} - 1 = 1{,}023$ birim gerektirir.

<!--en:46b23265-->
::: {.slide title="Aktivasyon Fonksiyonları ve Gradyan Akışı"}

<!--en:59a66cec-->
[Aktivasyon Fonksiyonları · Genel Bakış]{.kicker}

<!--en:8c5f46ca-->
Evrensel yaklaşıklama için polinom olmayan herhangi bir $\phi$ yeterli olsa da gradyan inişiyle eğitim, gelen her ağırlık gradyanını zincir kuralıyla kapılayan $\phi'(z)$ türevine bağlıdır:

<!--en:83ad9e2c-->
- **Düzeltici aktivasyonlar (üst):** ReLU pozitif ön aktivasyonlar için $1$ eğimini, GELU ise $z \gtrsim 1$ olduğunda $1$ değerine yakın bir eğimi koruyarak gradyanların derin katman dizileri boyunca azalmadan geçmesini sağlar.

<!--en:0eb4ee53-->
- **Sıkıştırıcı aktivasyonlar (alt):** Sigmoid ve $\tanh$, $\mathbb{R}$ kümesini sınırlı aralıklara sıkıştırır; dolayısıyla $\phi'(z) \to 0$ türevleri her iki kuyrukta da ($|z| \gtrsim 3$) doyuma ulaşır.

<!--en:c948752f-->
::: {.slide title="Düzeltici Aktivasyonlar: ReLU, Sızıntılı ReLU ve GELU"}

<!--en:51bfab6e-->
[Aktivasyon Fonksiyonları · Doymayan]{.kicker}

<!--en:0eb29c6f-->
Modern derin ağlar pozitif girdilerde asla doyuma ulaşmadıkları için gizli katmanlarda varsayılan olarak düzeltici doğrusal olmayan dönüşümleri kullanır:

<!--en:4c46b30a-->
- **ReLU ($\mathrm{ReLU}(z) = \max(z, 0)$):** Türev $z > 0$ için $1$ ve $z < 0$ için $0$ değerindedir (uzlaşım gereği $z = 0$ noktasında $0$ alınır). Tek bir karşılaştırmayla hesaplanır ve etkin birimlerde gradyanları zayıflatmadan geçirir.

<!--en:a3affb0c-->
- **Ölü ReLU tuzağı ve sızıntılı ReLU:** Büyük bir gradyan adımı bir birimin ağırlıklarını *her* eğitim örneğinde $z_j < 0$ olacak biçimde iterse $\phi'(z_j) = 0$ ağırlık gradyanlarını kalıcı olarak sıfırlar. $\alpha \approx 0.01$ ile *sızıntılı ReLU*, $\max(z, \alpha z)$, etkin olmayan birimlerin toparlanabilmesi için negatif yarıda küçük bir eğim korur.

<!--en:f2e3aa81-->
- **GELU ($z\,\Phi(z)$) ve SiLU ($z\,\sigma(z)$):** $z$ değerini standart normal birikimli dağılım fonksiyonu $\Phi(z)$ (veya lojistik sigmoid $\sigma(z)$) ile ağırlıklandırarak ReLU'nun $z = 0$ noktasındaki kırılmasını ($\mathrm{GELU}'(0) = 1/2$ olacak biçimde) $z \approx -0.75$ yakınında hafif bir negatif çukurla yumuşatır. Modern Transformer modellerinde standarttır.

<!--en:78491279-->
::: {.slide title="Sıkıştırıcı Aktivasyonlar: Sigmoid, Tanh ve Doyma"}

<!--en:2555b79b-->
[Aktivasyon Fonksiyonları · Sınırlı Geçitler]{.kicker}

<!--en:00deba3d-->
Klasik sinir ağları $\mathbb{R}$ kümesini $(0, 1)$ veya $(-1, 1)$ aralığına sıkıştıran düzgün S-eğrileri kullanıyordu, ancak derinlik boyunca ciddi gradyan zayıflamasından muzdaripti:

<!--en:b3822f9b-->
- **Lojistik sigmoid:** $\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$ fonksiyonunun türevi $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le 1/4$ olur ($z = 0$ noktasında zirve yapar). $z = 0$ yakınında bile $K = 10$ sigmoid katmanını üst üste dizmek gradyanları en az $4^{-10} \approx 10^{-6}$ oranında küçültür.

<!--en:88fc9e3c-->
- **Hiperbolik tanjant:** $\tanh(z) = \frac{1 - e^{-2z}}{1 + e^{-2z}} = 2\sigma(2z) - 1 \in (-1, 1)$ sıfır merkezlidir ve $z = 0$ noktasında $1 - \tanh^2(z) \le 1$ türeviyle orijin yakınındaki $1/4$ cezasından kaçınır.

<!--en:c1458931-->
- **$|z| = 4$ düzeyinde kuyruk doyumu:** $z = \pm 4$ noktasında $\sigma'(\pm 4) \approx 0.018$ ve $\tanh'(\pm 4) \approx 0.0013$ olur; her ikisi de gradyanları $>98\%$ oranında ezer. Günümüzde $\sigma$ ve $\tanh$, derin gizli aktivasyonlar yerine olasılık çıktıları ya da LSTM'lerde/GRU'larda çarpımsal *geçitler* olarak görev yapar.

<!--en:5f9e5edd-->
::: {.slide title="Aktivasyon Türevlerinin Nicel Karşılaştırması"}

<!--en:3962e33b-->
[Aktivasyon Fonksiyonları · Baş Başa Karşılaştırma]{.kicker}

<!--en:c1c560ad-->
- **Pozitif kuyruk ($z = +4$):** ReLU, Sızıntılı ReLU ve GELU birim eğimi ($\phi'(+4) = 1.000$) korurken sigmoid ($0.018$) ve $\tanh$ ($0.0013$) gradyanları $>98\%$ oranında zayıflatır.

<!--en:0a999595-->
- **Orijin ($z = 0$):** Sigmoid $\sigma'(0) = 0.25$ değerinde zirve yapar (doyma olmasa bile katman başına $4\times$ küçülme); $\tanh'(0) = 1.00$ ve $\mathrm{GELU}'(0) = 0.50$ olur.

<!--en:675eeaad-->
- **Negatif kuyruk ($z = -4$):** ReLU $0$ değerindedir (tüm girdilerde $z < 0$ ise ölü birim olur); Sızıntılı ReLU toparlanma için $0.01$ eğimini korur.

<!--en:a448b9bb-->
::: {.slide title="Kavram Kontrolü: Parametreler, Parçalar ve Gradyan Sağkalımı"}

<!--en:ffcb46a8-->
[Kavram Kontrolü]{.kicker}

<!--en:cb0b984a-->
Üç hızlı hesaplamayla MLP mekaniğine hâkimiyetinizi sınayın:

<!--en:e9dbe500-->
1. **İki gizli katmanlı parametre sayısı:** Fashion-MNIST ($d = 784, q = 10$) üzerinde $256$ genişliğinde iki gizli katmanlı ($784 \to 256 \to 256 \to 10$, ek girdili) bir MLP'nin toplam kaç parametresi vardır? Tüm $\phi$ fonksiyonları kaldırılırsa ne olur?

<!--en:ea5b00c8-->
2. **Derinlik ile genişlik parçaları:** 1B girdi ve çıktı için $12$ ReLU birimi, $12$ birimli $1$ gizli katmanda ve $2$ birimli $6$ gizli katmanda kaçar doğrusal parça oluşturabilir?

<!--en:1a9521bd-->
3. **5 katmanlı eğim çarpımı:** Birim ağırlıklı ($w = 1$) $5$ gizli birimlik bir zincir boyunca her birim sigmoid altında $z = 0$ noktasında veya ReLU altında $z = 4$ noktasında duruyorsa yukarı akış gradyanının ne kadarı hayatta kalır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:a352614e-->
1. **Parametreler:** $785 \times 256 + 257 \times 256 + 257 \times 10 = 200{,}960 + 65{,}792 + 2{,}570 = 269{,}322$. $\phi$ olmadan tüm ağ tek bir $784 \times 10$ afin gönderime çöker ($7{,}850$ etkin parametre).

<!--en:b14b19c9-->
2. **Parçalar:** $12$ birimli tek bir katman en fazla $12 + 1 = 13$ parça üretir; $2$ birimli $6$ katman ($g^{\circ 6}$) ise $2^6 = 64$ parça üretir.

<!--en:3625fc60-->
3. **Gradyan sağkalımı:** $z = 0$ noktasında sigmoid $(1/4)^5 = 1/1024 \approx 0.1\%$ oranını korur; $z = 4$ noktasında ReLU ise $1^5 = 100\%$ oranını korur.

<!--en:c8be603c-->
::: {.slide title="Özet: Çok Katmanlı Algılayıcılar ve Aktivasyon Fonksiyonları"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:e933cf29-->
| Kavram / işlem | Matematiksel biçim | Temel özellik / karmaşıklık | Derin öğrenmedeki rolü |

<!--en:04c2e87e-->
| **1 gizli katmanlı MLP** | $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$, $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$ | $(d + 1)h + (h + 1)q$ parametre | Doğrusal olmayan öznitelik etkileşimlerini öğrenir (örneğin XOR, görüntü parçaları) |

<!--en:34ab9199-->
| **Doğrusal çökme ($\phi = \mathrm{id}$)** | $\mathbf{O} = \mathbf{X}(\mathbf{W}^{(1)}\mathbf{W}^{(2)}) + \mathbf{b}$ | Kerte $\le \min(d, h, q)$ | Her gizli katmanda doğrusal olmayan $\phi$ fonksiyonunun zorunlu olduğunu ispatlar |

<!--en:a6318691-->
| **Evrensel yaklaşıklama** | $\sum_{j=1}^h v_j\,\phi(\mathbf{w}_j^\top\mathbf{x} + b_j) + b^{(2)}$ | Tıkız $K \subset \mathbb{R}^d$ üzerindeki her sürekli $f$ fonksiyonunu yaklaşıklar | $K = 2$ için varlığı garanti eder, ancak $h$ genişliği $\Omega(\epsilon^{-d})$ olarak büyüyebilir |

<!--en:bc7e9144-->
| **Derinlikle uzay katlama** | 2 ReLU birimli $g$ çadırıyla $g^{\circ m}(z)$ | $2m$ birimle $2^m$ parça ($O(m)$ karşısında $O(2^m)$) | Derin bileşkelerin neden üstel parametre verimliliğine ulaştığını açıklar |

<!--en:6e74a524-->
| **ReLU / GELU** | $\max(z, 0)$ / $z\,\Phi(z)$ | $z \gg 0$ için $\phi'(z) = 1$; $z \ll 0$ için $\phi'(z) = 0$ | Varsayılan gizli katman aktivasyonları; kuyrukta gradyan doymasını önler |

<!--en:45b6af7f-->
| **Sigmoid / tanh** | $\frac{1}{1+e^{-z}}$ / $2\sigma(2z) - 1$ | $\sigma'(0) = 1/4$, $\tanh'(0) = 1$; $\phi'(\pm 4) < 0.02$ | Sınırlı geçitler, ikili olasılıklar ve yinelemeli durum sıkıştırıcıları |
