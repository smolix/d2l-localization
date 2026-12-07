<!--en:619d9ce6-->
# Sayısal Kararlılık ve İlkleme

<!--en:6b4ccaff-->
:numref:`sec_mlp-implementation` içinde tek gizli katmanlı MLP'mizi $\mathcal{N}(0, 0.01^2)$ ağırlıklarıyla ilklemek ilk dönemin ağır ilerlemesine yol açmıştı, ancak ağ toparlanıp $87\%$ doğruluğa ulaşmıştı. Aynı $\mathcal{N}(0, 0.01^2)$ ilklemesiyle $256$ genişliğinde *on* gizli katmanı üst üste dizersek ne olur? On dönem sonra kayıp $\log 10 \approx 2.30$ değerinden kıpırdamamıştır ve doğruluk $10\%$ rastgele tahmin düzeyinde kalır. Tersine, ağırlıkları $\mathcal{N}(0, 1)$ ile ilklersek aktivasyonlar ve gradyanlar astronomik ölçüde büyük çıkar ve tek bir SGD güncellemesi ağırlıkları o kadar uzağa fırlatır ki bir sonraki ileri geçiş taşarak `inf` ve `NaN` değerlerine ulaşır.

<!--en:638f0ea2-->
:numref:`sec_backprop` içinde gördüğümüz gibi ileri aktivasyonlar ve geri gradyanlar, $K$ katmanlı bir ağ boyunca $K$ adet ağırlık ve eğim matrisinin çarpımından geçer. Her katman çarpımsal çarpanını $1$ yakınında tutarak sinyal varyansını korumadıkça sinyaller ya üstel olarak sıfıra *kaybolur* ya da üstel olarak sonsuza *patlar*. Bu bölümde katman başına varyans yayılımını nicelleştirecek, *Xavier* ve *He* ilklemesini türetecek, bunları Fashion-MNIST üzerinde 10 katmanlı bir MLP'de doğrulayacak ve gizli birimler arasındaki permütasyon simetrisini kırmak için başlangıç ağırlıklarının neden *rastgele* olması gerektiğini ispatlayacağız.

<!--en:599549e0-->
## Kaybolan ve Patlayan Gradyanlar

<!--en:c29aeb4a-->
### Katmanlar Üzerinden Çarpım

<!--en:8a30052a-->
$h$ genişliğinde $\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}$ ve $\mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$ gizli katmanlarına sahip $K$ katmanlı bir MLP'de, :numref:`sec_backprop` içindeki geri yineleme aktivasyon gradyanlarını bir katman aşağıya şu şekilde yayar:

<!--en:b878e592-->
:eqref:`eq_grad-step` bağıntısını en üstteki $K - 1$ gizli katmanından $k$ katmanına kadar açmak, $k$ katmanındaki gradyanı $K - 1 - k$ adet matris-eğim çarpanının bir çarpımı olarak ifade eder:

<!--en:cdfd896b-->
Ağırlıkları $w_{ij}$, $0$ ortalamalı ve $\tau^2$ varyanslı bağımsız ve özdeş dağılımlı çekilen $h$ genişliğindeki bir katman boyunca yukarı akış gradyan satırı $\mathbf{g}'$ ve aşağı akış gradyan satırı $\mathbf{g}$ olan tek bir örnek için (ilkleme anında ağırlıkları, eğimleri ve yukarı akış gradyanlarını yaklaşık olarak bağımsız ele aldığımızda) her $g_i = \sum_{j=1}^h w_{ij}\,\phi'(z_j)\,g'_j$ koordinatının beklenen karesi şöyledir:

<!--en:d2d46673-->
$t$ katman boyunca gradyanın ortalama karesi $\big(h\,\tau^2\,\mathbb{E}[\phi'(z)^2]\big)^t$ ile çarpılır. Simetrik ön aktivasyonlar ve ReLU için $\phi'(z) \in \{0, 1\}$ değerlerinin yarısında $1$ olur; dolayısıyla $\mathbb{E}[\phi'(z)^2] = 1/2$ ve katman başına çarpan $\frac{1}{2}h\tau^2$ olur. $h = 256$ genişliğinde:

<!--en:f73d5832-->
- $\tau = 0.01$ ile: çarpan $256 \times 10^{-4} / 2 = 0.0128$ olur; bu da $9$ adım sonra gradyan ortalama karesini $0.0128^9 \approx 10^{-17}$ oranında küçültür (**kaybolan gradyanlar**).

<!--en:3e2701a1-->
- $\tau = 1$ ile: çarpan $256 \times 1 / 2 = 128$ olur; bu da $9$ adım sonra gradyan ortalama karesini $128^9 \approx 10^{19}$ oranında şişirir (**patlayan gradyanlar**).

<!--en:e8d8a418-->
- Sigmoid aktivasyonlarıyla ($\sigma'(z) \leq 1/4$, dolayısıyla $\mathbb{E}[\sigma'(z)^2] \leq 1/16$): $h\tau^2 = 1$ olsa bile her katman gradyan ortalama karesini en az $16$ çarpanıyla küçültür (:cite:`bengio1994learning`).

<!--en:ca9168f5-->
Bu üç tahmini `moments` kullanarak ilkleme anında 10 katmanlı, 256 genişliğindeki bir ağ üzerinde doğrudan doğrulayalım:

<!--en:137fee9b-->
Üç kurulumu karşılaştıralım: $\tau = 0.01$ ile ReLU (:numref:`sec_mlp-implementation` içinde olduğu gibi), $\tau = 1$ ile ReLU ve $\tau^2 = 1/256$ ile sigmoid (böylece $h\tau^2 = 1$ seçilerek salt aktivasyon zayıflaması yalıtılır).

<!--en:f8e3de8f-->
Logaritmik düşey eksende üç eğrinin tamamı, eğimleri :eqref:`eq_grad-factor` analitik çarpanımızla eşleşen doğrulardır (katman 1 düzeyinde $10^{-17}$, $10^{19}$ ve $5 \times 10^{-12}$).

<!--en:0e079cbe-->
## Parametre İlkleme

<!--en:5c833bd7-->
### Xavier İlklemesi

<!--en:77cbf842-->
Her katmanın çarpanının $1$ değerine eşit olması için başlangıç ağırlık varyansı $\tau^2$ değerini nasıl seçeriz? katmanın *girdi yelpazesi* (fan-in) $n_{\textrm{in}}$ ve *çıktı yelpazesi* (fan-out) $n_{\textrm{out}}$ olan bir $o_j = \sum_{i=1}^{n_{\textrm{in}}} x_i w_{ij}$ doğrusal katmanını ele alalım; burada $w_{ij}$ ağırlıkları $0$ ortalamalı ve $\tau^2$ varyanslı bağımsız ve özdeş dağılımlı, $x_i$ girdileri ise $0$ ortalamalı ve $\gamma^2$ varyanslı ilişkisiz değişkenlerdir. İleri geçişte $\mathbb{E}[o_j] = 0$ ve

<!--en:e5af2726-->
Katman boyunca ileri varyansı korumak $n_{\textrm{in}}\tau^2 = 1$ gerektirir. Birim eğim altında :eqref:`eq_grad-factor` uyarınca geri gradyan varyansını korumak ise $n_{\textrm{out}}\tau^2 = 1$ gerektirir. $n_{\textrm{in}} \neq n_{\textrm{out}}$ olduğunda *Xavier ilklemesi* (veya *Glorot ilklemesi*, :cite:`Glorot.Bengio.2010`) iki yelpaze sayısının ortalamasını alır:

<!--en:ef2affa7-->
ve ağırlıkları ya $\mathcal{N}\!\left(0, \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}\right)$ dağılımından ya da varyansı eşleştirilmiş $U\!\left(-\sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}},\, \sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}}\right)$ düzgün dağılım aralığından çeker. Xavier ilklemesi, doğrusal katmanlar ile $\tanh$ gibi sıfır merkezli birim eğimli aktivasyonlar için standart seçimdir.

<!--en:f236de38-->
### He İlklemesi

<!--en:14da1bfc-->
ReLU katmanları için simetrik ve sıfır ortalamalı bir $z$ ön aktivasyonunun negatif yarısını sıfırlamak ortalama karesini yarıya indirir: $\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$. Sıfır ortalamalı bağımsız ağırlıklar için $x_i = \mathrm{ReLU}(z_i)$ girdileri ortalaması pozitif olduğunda bile $\mathbb{E}[o_j^2] = n_{\textrm{in}}\tau^2\,\mathbb{E}[x_i^2]$ eşitliği geçerli kaldığından, $v^{(k)} = \mathbb{E}[(h_i^{(k)})^2]$ aktivasyon ortalama karesi bir ReLU katmanı boyunca şu şekilde evrilir:

<!--en:bd4df883-->
Derinlik boyunca $v^{(k)} = v^{(k-1)}$ değerini sabit tutmak bu nedenle varyansın iki katına çıkarılmasını gerektirir:

<!--en:edd302ce-->
Bu, ReLU ağları için varsayılan yöntem olan *He ilklemesidir* (veya *Kaiming ilklemesi*, :cite:`He.Zhang.Ren.ea.2015`; He açıkça istenmedikçe standart çerçeve katmanları çoğunlukla varsayılan olarak $1/(3n_{\textrm{in}})$, $1/n_{\textrm{in}}$ veya Xavier ilklemesini kullanır).

<!--en:982ea333-->
### Derinlik Boyunca Aktivasyonlar, Gradyanlar ve Eğitim

<!--en:9c31edf9-->
Önce 10 katmanlı yapay ReLU sondamız `moments(*relu, ...)` üzerinde $\mathcal{N}(0, 0.01^2)$, Xavier ($\tau^2 = 1/256$) ve He ($\tau^2 = 2/256$) yöntemlerini karşılaştıralım:

<!--en:17810156-->
$\mathcal{N}(0, 0.01^2)$ seçiminin katman 10 aktivasyonlarını $\sim 10^{-19}$ düzeyine ezdiğine ve Xavier ilklemesinin her ReLU katmanında aktivasyon ortalama karesini yarıya indirdiğine (katman 10 düzeyinde $\sim 2^{-10} \approx 10^{-3}$), buna karşılık He ilklemesinin hem aktivasyonları hem de gradyanları $O(1)$ yakınında tuttuğuna dikkat edin. Bu varyans yayılımının gerçek eğitimi nasıl yönettiğini görmek için şimdi katman başına standart sapma kuralı `std(n_in, n_out)` ile parametrelendirilen 10 gizli katmanlı bir `DeepMLP` ReLU sınıflandırıcısı tanımlıyoruz:

<!--en:679f4878-->
Üç çalıştırmanın tamamı birebir aynı mimariyi ve hiperparametreleri paylaşır; yalnızca `std(n_in, n_out)` değişir. Eğitim eğrilerini ve son doğrulama doğruluklarını karşılaştıralım.

<!--en:afdfdcfb-->
10 dönemlik eğitim eğrilerinin varyans analizimizi ne kadar yakından izlediğine bakın:

<!--en:2eb8e19b-->
- $\mathcal{N}(0, 0.01^2)$ altında katman 10 aktivasyonları ($\sim 10^{-19}$) ve katman 1 gradyanları ($\sim 10^{-17}$) tamamen kaybolur; eğitim kaybı $\log 10 \approx 2.30$ değerinde ve doğrulama doğruluğu $10\%$ düzeyinde donmuş kalır.

<!--en:d6e96f7a-->
- Xavier altında her ReLU katmanında $2$ çarpanı kaybetmek sinyalleri $2^{-10} \approx 10^{-3}$ oranında küçülterek eğitim $80\%$ doğruluğun üzerine toparlanmadan önce ilk dönemin daha yavaş geçmesine neden olur.

<!--en:77545992-->
- He ilklemesi altında hem aktivasyonlar hem de gradyanlar 10 katmanın tamamında $1$ mertebesi yakınında kalır ve eğitim daha ilk dönemden itibaren düzgün biçimde düşer.

<!--en:54c68d86-->
Yine de ilkleme derinlik sorununun tüm yanıtı değildir. Varyans argümanı ağı yalnızca adım $0$ anında betimler: SGD ağırlıkları hareket ettirdikten sonra :eqref:`eq_grad-factor` içindeki katman başına çarpanı $1$ yakınında tutan hiçbir şey kalmaz. Bu nedenle onlarca veya yüzlerce katmanlı ağlar eğitim boyunca işleyen mekanizmalara dayanır. Normalleştirme katmanları (:numref:`sec_batch_norm`) her adımda aktivasyonları yeniden ölçekler, artık bağlantılar (:numref:`sec_resnet`) sinyallere ve gradyanlara her katmanın etrafından dolanan bir yol verir ve gradyan kırpma (:numref:`sec_rnn`) ara sıra patlayan gradyanları sınırlar. İyi bir ilkleme eğitimi başlatır. Bu mekanizmalar ise sonrasında sinyallerin ölçeğini korur.

<!--en:e65a6e87-->
## Gizli Birimler Arasında Simetri

<!--en:44ae8e55-->
Başlangıç ağırlıkları, $\mathbf{W}^{(1)}$ matrisinin her elemanını belirlenimci $c = \sqrt{2 / n_{\textrm{in}}}$ sabitine eşitlemek yerine neden *rastgele* olmalıdır? Çünkü bir katman içindeki gizli birimler permütasyon simetriktir: $\mathbf{W}^{(1)}$ matrisinin tüm sütunları özdeş başlarsa (ve $\mathbf{W}^{(2)}$ matrisinin tüm satırları özdeş başlarsa) her gizli birim sonsuza dek aynı ileri aktivasyonu hesaplar, aynı geri gradyanı alır ve aynı SGD güncelleme adımını atarak 256 birimli bir katmanı tek bir etkin nörona çökertir. 16 birimli bir katman üzerinde sabit He ölçekli ağırlıkların özdeş gradyan sütunları verdiğini (birimler arasında `0.00` fark), rastgele He ölçekli ağırlıkların ise her birime farklı bir gradyan doğrultusu verdiğini doğrulayalım:

<!--en:30ac03ff-->
## Özet

<!--en:a3dd97c5-->
$h$ genişliğinde ve $\tau^2$ başlangıç ağırlık varyanslı $K$ katmanlı bir MLP boyunca her katman, aktivasyon ve gradyan ortalama karelerini kabaca $h\tau^2\,\mathbb{E}[\phi'(z)^2]$ ile çarpar; bu çarpan $1$ değerine yakın kalmadıkça sinyaller derinlikle birlikte üstel olarak kaybolur veya patlar. Xavier ilklemesi doğrusal ve $\tanh$ katmanlarında ileri ve geri varyansı dengelemek için $\tau^2 = 2/(n_{\textrm{in}} + n_{\textrm{out}})$ seçerken, He ilklemesi ReLU'nun negatif yarı doğruyu sıfırlamasını telafi etmek için varyansı iki katına çıkararak $\tau^2 = 2/n_{\textrm{in}}$ seçer ve derin ReLU dizilerinin ilk dönemden itibaren temiz biçimde eğitilmesini sağlar. Bir katman içindeki gizli birimler permütasyon simetrik olduğundan ağırlıklar bir sabite eşitlenmek yerine birbirinden bağımsız olarak rastgele çekilmelidir; aksi takdirde her birim eğitim boyunca özdeş gradyanlar ve güncellemeler alır. Adım $0$ sonrasındaysa daha derin mimariler, ağırlıklar evrildikçe sinyallerin iyi ölçeklenmiş kalması için varyansı koruyan ilklemeyi normalleştirme katmanları ve artık bağlantılarla birleştirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:48c5c491-->
1. **Spektral norm sınırları.** Sütun vektörü olarak yazılan tek bir örnek için :eqref:`eq_grad-step` adımı, $k$ katmanının üzerindeki $\mathbf{g}'$ gradyanını $\mathbf{M}^{(k)} = \mathbf{W}^{(k)} \operatorname{diag}\bigl(\phi'(\mathbf{z}^{(k)})\bigr)$ matrisiyle çarpar; burada $\operatorname{diag}(\cdot)$ bir vektörün elemanlarını diğer tüm elemanları sıfır olan bir matrisin köşegenine yerleştirir ve böylece :eqref:`eq_grad-product` içindeki gradyan bu tür $K - 1 - k$ matrisin en üstteki gradyanla çarpımı olur. Spektral norm (en büyük tekil değer) alt çarpımsaldır: $\|\mathbf{A}\mathbf{B}\|_2 \le \|\mathbf{A}\|_2 \|\mathbf{B}\|_2$.
    1. $\|\mathbf{A}\|_2 = \max_{\mathbf{x} \neq 0} \|\mathbf{A}\mathbf{x}\| / \|\mathbf{x}\|$ tanımından alt çarpımsallığı ispatlayın.
    1. Bunu kullanarak gradyanın normunu çarpanların $\|\mathbf{M}^{(k)}\|_2$ normları cinsinden üstten sınırlayın. Bu normlar üzerindeki hangi koşul sınırın derinlikle geometrik olarak büyümesini engeller?
    1. Bu sınır yalnızca bir üst sınırdır. Bir önceki şıktaki koşulun patlayan gradyanları neden dışladığını ama kaybolan gradyanları neden dışlamadığını açıklayın; ayrıca bu koşulu eşitlikle sağlayan ancak çarpımlarının spektral normu kesin olarak birden küçük olan iki adet $2 \times 2$ matris verin.

<!--en:4e3099cf-->
1. **Diğer simetriler.** Gizli birimlerin yerini değiştirmek bir MLP'nin fonksiyonunu değiştirmeden bırakan tek parametre değişimi değildir. Gizli birim $j$ için gelen ağırlıkların $\mathbf{w}_j$, ek girdinin $b_j$ ve giden ağırlıkların $\mathbf{v}_j$ olduğu tek gizli katmanlı bir MLP'yi ele alın.
    1. $\alpha > 0$ için $\textrm{ReLU}(\alpha z) = \alpha\, \textrm{ReLU}(z)$ olduğunu ispatlayın. Bu özdeşliği kullanarak $(\mathbf{w}_j, b_j, \mathbf{v}_j)$ üçlüsünü $(\alpha \mathbf{w}_j, \alpha b_j, \mathbf{v}_j / \alpha)$ ile değiştirmenin bir ReLU ağının fonksiyonunu değiştirmeden bıraktığını gösterin.
    1. Tek bir gizli birimin parametreleri üzerinde bir $\tanh$ ağının fonksiyonunu değiştirmeden bırakan bir dönüşüm bulun.
    1. Özdeş gizli birimler permütasyonun bir sabit noktasıdır ve bu sabit noktadan başlatılan gradyan inişi orada kalır. Bir önceki şıktaki dönüşümün değiştirmeden bıraktığı birim parametrelerini bulun. Ardından bir $\tanh$ ağının tüm ağırlıkları ve ek girdileri sıfırla ilklenirse gradyan inişinin her adımda yalnızca çıktı ek girdisini değiştirdiğini gösterin.

    *Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Problem 3.5, 4.3 ve 7.15'ten uyarlanmıştır.*

<!--en:baee39dd-->
1. **Girdi yelpazesi ile ortalaması alınmış yelpazeler.** :citet:`He.Zhang.Ren.ea.2015` çalışmasını izleyerek katman $k$ düzeyinde $n_{k-1}$ girdiyi $n_k$ çıktıya gönderen ve ağırlıklarını $\tau_k^2$ varyansıyla çeken $K$ katmanlı doğrusal bir ağı ele alın. :numref:`subsec_xavier` içindeki hesaplamaya göre katman $k$, ileri sinyalin varyansını $n_{k-1}\tau_k^2$ ile, geri sinyalin varyansını ise $n_k\tau_k^2$ ile çarpar.
    1. Her katmanda $\tau_k^2 = 1/n_{k-1}$ seçin. Herhangi bir derinlikte ileri varyansın korunduğunu ve geri varyansın toplam $n_K / n_0$ çarpanı kadar değiştiğini gösterin.
    1. Genişlikler $100, 400, 100, 400, \ldots$ biçiminde dönüşümlü olsun ve her katmanda Xavier ilklemesini kullanın. Tek bir $100 \to 400 \to 100$ katman çiftinin ileri varyansı hangi çarpanla çarptığını ve bu tür 50 çiftten sonraki çarpanı hesaplayın.
    1. İki kuraldan hangisi her genişlik dizisi için her iki varyansı da başlangıç değerlerinin derinlikten bağımsız bir çarpanı içinde tutar?

<!--en:6086de9e-->
1. **ReLU altında varyans.** ● :numref:`subsec_he_init` içindeki türetme varyans yerine $\mathbb{E}[\textrm{ReLU}(z)^2]$ ortalama karesini izler; çünkü $x_i = \textrm{ReLU}(z_i)$ girdilerine ve sıfır ortalamalı bağımsız ağırlıklara sahip bir sonraki katmanın $o = \sum_i x_i w_i$ ön aktivasyonu, $x_i$ değişkeninin ortalaması ne olursa olsun $\textrm{Var}[o] = n_\textrm{in}\tau^2 \mathbb{E}[x_i^2]$ özelliğini sağlar.
    1. $z \sim \mathcal{N}(0, \nu^2)$ için $\mathbb{E}[\textrm{ReLU}(z)]$ ve $\textrm{Var}[\textrm{ReLU}(z)]$ değerlerini hesaplayın ve varyansın $\tfrac{1}{2}\nu^2$ yerine $\left(\tfrac{1}{2} - \tfrac{1}{2\pi}\right)\nu^2$ değerine eşit olduğunu gösterin.
    1. Cazip görünen bir kestirme yol Xavier hesaplamasında $\mathbb{E}[x_i^2]$ yerine $\textrm{Var}[x_i]$ koyar. Bu kestirme yolun $2/n_\textrm{in}$ yerine $\tau^2 = 2 / \bigl(n_\textrm{in}(1 - 1/\pi)\bigr)$ önerdiğini gösterin. Bu şekilde ilklenen her bir ReLU katmanının gerçekte ortalama kareyi hangi çarpanla çarptığını ve elli katman sonundaki toplam çarpanı hesaplayın.

<!--en:88cff96b-->
1. [code] **Tanh ağları.** ● :numref:`subsec_variance_propagation` içindeki ölçümü ReLU yerine $\tanh$ ile, Xavier ilklemesi ve elli katman kullanarak tekrarlayın. Bu durumda bir katman, girdisinin $m$ ortalama karesini $m' = \mathbb{E}[\tanh(z)^2]$ değerine gönderir; burada $z$ yaklaşık olarak $\mathcal{N}(0, m)$ dağılımlıdır.
    1. Küçük $z$ için $\tanh(z)^2 \approx z^2 - \tfrac{2}{3}z^4$ yaklaşıklığını kullanarak $m' \approx m - 2m^2$ olduğunu gösterin. Çok sayıda katman boyunca ortalama kare sabit mi kalır, geometrik olarak mı sönümlenir, yoksa daha yavaş mı sönümlenir? Büyük $k$ için katman $k$ düzeyindeki ortalama karenin yaklaşık $1/(2k)$ olduğunu gösterin.
    1. Ölçülen ortalama kareyi katmana karşı logaritmik eksenlerde çizerek bu tahmini kontrol edin. Gradyana ne olur?

<!--en:8491e425-->
[Tartışmalar](https://d2l.discourse.group/t/103)

<!--en:8a1e9085-->
[Tartışmalar](https://d2l.discourse.group/t/104)

<!--en:343f3bc1-->
[Tartışmalar](https://d2l.discourse.group/t/235)

<!--en:cf9d931e-->
[Tartışmalar](https://d2l.discourse.group/t/17986)

<!--en:1e42f171-->
Sayısal Kararlılık ve Varyansı Koruyan İlkleme<br>**kaybolan ve patlayan çarpımlar · katman başına varyans ölçekleme · Xavier ve He ilklemesi · simetri kırılması**

<!--en:36794125-->
::: {.slide title="10 Katmanlı Bir MLP N(0, 0.01²) veya N(0, 1) ile Neden Başarısız Olur?"}

<!--en:c58ff381-->
[Derinlik Darboğazı]{.kicker}

<!--en:34852d63-->
- **Çok küçük ($\mathcal{N}(0, 0.01^2)$):** $h = 256$ genişliğinde $9$ gizli katman geçişi boyunca gradyan ortalama kareleri $10^{-17}$ oranında küçülür ve kaybı $\log 10 \approx 2.30$ değerinde ($10\%$ rastgele tahmin) donmuş bırakır.

<!--en:7f9873eb-->
- **Çok büyük ($\mathcal{N}(0, 1)$):** $9$ geçiş boyunca gradyan ortalama kareleri $10^{19}$ oranında patlar; daha derin katman dizileri adım $1$ anında $3.4 \times 10^{38}$ sınırını aşarak `float32` türünü `inf`/`NaN` değerlerine taşırır.

<!--en:6afdc5ed-->
- **Varyansı koruma ilkesi:** Hem ileri aktivasyonlar hem de geri gradyanlar adım $0$ anından itibaren her katman boyunca $O(1)$ varyansını korumalıdır.

<!--en:63fbf695-->
::: {.slide title="Geri Gradyan Katman Matrislerinin Bir Çarpımıdır"}

<!--en:afa11a40-->
[Kaybolan ve Patlayan Çarpımlar]{.kicker}

<!--en:28b55daf-->
- **Derinlik boyunca matris çarpımı:** Katman $K-1$ düzeyinden katman $k$ düzeyine kadar açmak $t = K - 1 - k$ adet $\odot\,\phi'(\mathbf{Z}^{(l)})\mathbf{W}^{(l)\top}$ matris-eğim operatörünü çarpar.

<!--en:94c763b1-->
- **Üstel duyarlılık:** Katman başına yalnızca $10\%$ sapma bile $50$ katman boyunca birikerek $0.9^{50} \approx 0.005$ (sıfıra kaybolma) veya $1.1^{50} \approx 117$ (aşırı patlama) düzeyine ulaşır.

<!--en:0a6509db-->
::: {.slide title="Katman Başına Gradyan Varyansı Çarpanı: hτ²𝔼[φ′(z)²]"}

<!--en:e56c9270-->
[Analitik Varyans Ölçekleme]{.kicker}

<!--en:7fd2d082-->
- **ReLU ($\mathbb{E}[\phi'(z)^2] = 1/2$):** $h = 256$ iken $\tau = 0.01$ varyansı katman başına $0.0128\times$ ile çarpar ($9$ geçiş sonra $10^{-17}$), $\tau = 1$ ise $128\times$ ile çarpar ($9$ geçiş sonra $10^{19}$).

<!--en:220b0a96-->
- **Sigmoid ($\mathbb{E}[\sigma'(z)^2] \le 1/16$):** $h\tau^2 = 1$ olsa bile varyans katman başına en az $16\times$ küçülür ($9$ geçiş sonra $\le 1.5 \times 10^{-11}$).

<!--en:c5fffff4-->
::: {.slide title="10 Katman Boyunca Ampirik Doğrulama"}

<!--en:94c7300a-->
[Kaybolan ve Patlayan Gradyanları Ölçme]{.kicker}

<!--en:af5e246f-->
- **Kurulum:** Üç rejimimiz için ilkleme anında 10 katmanlı, 256 genişliğindeki bir ağın aktivasyon ve gradyan ortalama kareleri.

<!--en:4a136dca-->
- **Logaritmik eksende tam üstel doğrular:** Her katman ortalama kareyi sabit bir çarpanla çarparak yarı logaritmik grafikte düz doğrular üretir.

<!--en:f3871358-->
- **Katman 1 düzeyinde kuramsal tahmin ile ölçülen:**
  - ReLU, $\tau = 0.01$: $\sim 10^{-17}$ (sıfıra kaybolmuş)
  - ReLU, $\tau = 1$: $\sim 10^{19}$ (aşırı patlamış)
  - Sigmoid, $\tau = 1/16$: $\sim 5 \times 10^{-12}$

<!--en:edaf5129-->
::: {.slide title="Ölçeklenmiş Ağırlıklarla Bile Sigmoid Neden Kaybolur?"}

<!--en:9c46fa1f-->
[Kaybolma ve Patlama Mekanizmaları]{.kicker}

<!--en:81af88af-->
- **Sigmoid çıkmazı (Madde 22):** $\sigma'(z) \le 1/4$ olduğundan $h\tau^2 = 1$ seçmek gradyan varyansını katman başına $\ge 16$ oranında böler; ağırlıkları şişirmek ($h\tau^2 \ge 16$) ise $z$ ön aktivasyonlarını $\sigma'(z) \to 0$ yakınsamasının daha da hızlandığı doymuş kuyruklara ($|z| \gg 3$) iter.

<!--en:5ba738db-->
- **Patlayan gradyanlar adım boyu koşullanmasını bozar:** Katman 1 gradyanları katman 10 gradyanlarından $10^9\times$ daha büyük olduğunda tek bir $\eta$ öğrenme oranı her iki katmanı aynı anda eğitemez.

<!--en:0cc72979-->
::: {.slide title="İleri ve Geri Varyans Dengesi: Xavier İlklemesi"}

<!--en:76c01ec8-->
[Xavier (Glorot) İlklemesi]{.kicker}

<!--en:2aecfc5e-->
- **Çift koruma ölçütü:** İleri varyansın korunması $n_{\textrm{in}}\tau^2 = 1$, geri gradyanın korunması ise $n_{\textrm{out}}\tau^2 = 1$ gerektirir.

<!--en:2cbfd82c-->
- **Xavier uzlaşısı (Glorot ve Bengio, 2010):** İki yelpaze sayısının ortalamasını alır: $\frac{1}{2}(n_{\textrm{in}} + n_{\textrm{out}})\tau^2 = 1 \implies \tau^2 = \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$.

<!--en:ef375c98-->
::: {.slide title="ReLU Ağları İçin He (Kaiming) İlklemesi"}

<!--en:c732d6f8-->
[He İlklemesi]{.kicker}

<!--en:75161159-->
- **ReLU ikinci momenti yarıya indirir:** Simetrik ve sıfır ortalamalı bir $z$ ön aktivasyonunun negatif yarısını sıfırlamak $\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$ verir.

<!--en:c6f37b02-->
- **He / Kaiming kuralı (He vd., 2015):** Keyfi derinlikteki ReLU dizileri boyunca $\frac{1}{2}n_{\textrm{in}}\tau^2 = 1$ eşitliğinin korunması için ağırlık varyansını iki katına çıkararak $\tau^2 = 2 / n_{\textrm{in}}$ seçin.

<!--en:822722b9-->
::: {.slide title="10 ReLU Katmanı Boyunca Ölçülen Aktivasyon Varyansı"}

<!--en:df02c2d8-->
[Derinlikte Xavier ile He Karşılaştırması]{.kicker}

<!--en:607b82f1-->
- **Kurulum:** Üç ilkleme altında $h = 256$ genişliğinde 10 ReLU katmanı; Xavier ve He katman başına 2 çarpanı kadar ayrılır.

<!--en:178ca3f1-->
- **$\mathcal{N}(0, 0.01^2)$:** Katman 10 düzeyinde $\sim 10^{-19}$ değerine çöker.

<!--en:3c42d7f9-->
- **Xavier ($\tau^2 = 1/h$):** Her ReLU katmanında $1/2$ çarpanı kaybederek 10 katman boyunca $2^{-10} \approx 10^{-3}$ oranında sönümlenir.

<!--en:998fed5d-->
- **He ($\tau^2 = 2/h$):** 10 katmanın tamamında hem aktivasyon ortalama karelerini hem de geri gradyan ortalama karelerini yaklaşık $2$ çarpanı içinde $1$ yakınında tutar.

<!--en:b2b0a80f-->
::: {.slide title="10 Katmanlı Parametreli Bir DeepMLP Oluşturma"}

<!--en:58b892f1-->
[Derin Ağ Kurulumu]{.kicker}

<!--en:396523d9-->
Başlangıç ağırlık ölçeğinin eğitilebilirliği nasıl belirlediğini sınamak için `DeepMLP(std, lr, depth=10, width=256)`, $10$ gizli ReLU katmanını ($784 \to 256 \times 10 \to 10$) üst üste dizer ve her katmanın ağırlıklarını `std(n_in, n_out)` standart sapmasıyla ilkler:

<!--en:0c33c1bf-->
::: {.slide title="Fashion-MNIST Üzerinde 10 Katmanlı Bir MLP Eğitme"}

<!--en:e1f62e58-->
[Gerçek Eğitim Üzerindeki Etkisi]{.kicker}

<!--en:ff060616-->
- **Kurulum:** 10 gizli katmanlı bir ReLU `DeepMLP` ($784 \to 256 \times 10 \to 10$), Fashion-MNIST üzerinde $\eta = 0.05$ ile 10 dönem.

<!--en:a37fd9a7-->
- **$\mathcal{N}(0, 0.01^2)$:** Tamamen eğitilemez; kayıp $\log 10 \approx 2.30$ değerinde düz kalır ($10\%$ doğruluk).

<!--en:e075bf74-->
- **Xavier:** Dönem 1'de ($2^{-10}$ sinyal zayıflaması nedeniyle) yavaş başlar, ardından $80\%$ doğruluğun üzerine toparlanır.

<!--en:da1becf4-->
- **He ilklemesi:** Dönem 1'den itibaren eğitim kaybını hızla düşürür ve temiz biçimde $85$–$87\%$ doğrulama doğruluğuna ulaşır.

<!--en:9cec53a9-->
::: {.slide title="Dikkat: Çerçevelerin Varsayılan İlklemesi Nadiren He Olur" only="pytorch"}

<!--en:81d0cf5f-->
[Çerçeve Varsayılanları Tuzağı]{.kicker}

<!--en:0b5ea8d0-->
Standart çerçeve doğrusal katmanları varsayılan olarak He ilklemesini *kullanmaz*; düz ve derin bir ReLU dizisinde varsayılanlara dokunmamak kademeli sinyal sönümüne yol açar:

<!--en:70fe5b9b-->
| Çerçeve katmanı | Yerleşik varsayılan dağılım | Ağırlık varyansı $\tau^2$ | ReLU çarpanı $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:d41ca2ae-->
| **PyTorch** `nn.Linear` | $U(-1/\sqrt{n_{\textrm{in}}}, 1/\sqrt{n_{\textrm{in}}})$ | $\frac{1}{3 n_{\textrm{in}}}$ | Katman başına $\frac{1}{6} \approx 0.167$ |

<!--en:a176ba22-->
| **Açık He normal** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **Katman başına $1.000$** |

<!--en:af974185-->
::: {.slide title="Dikkat: Çerçevelerin Varsayılan İlklemesi Nadiren He Olur" only="tensorflow"}

<!--en:81d0cf5f-2-->
[Çerçeve Varsayılanları Tuzağı]{.kicker}

<!--en:0b5ea8d0-2-->
Standart çerçeve doğrusal katmanları varsayılan olarak He ilklemesini *kullanmaz*; düz ve derin bir ReLU dizisinde varsayılanlara dokunmamak kademeli sinyal sönümüne yol açar:

<!--en:70fe5b9b-2-->
| Çerçeve katmanı | Yerleşik varsayılan dağılım | Ağırlık varyansı $\tau^2$ | ReLU çarpanı $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:99c8d8d8-->
| **TensorFlow** `Dense` | Glorot düzgün ($n_{\textrm{in}} = n_{\textrm{out}} = h$) | $\frac{1}{n_{\textrm{in}}}$ | Katman başına $\frac{1}{2} = 0.500$ |

<!--en:a176ba22-2-->
| **Açık He normal** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **Katman başına $1.000$** |

<!--en:d45ea19f-->
::: {.slide title="Dikkat: Çerçevelerin Varsayılan İlklemesi Nadiren He Olur" only="jax"}

<!--en:81d0cf5f-3-->
[Çerçeve Varsayılanları Tuzağı]{.kicker}

<!--en:0b5ea8d0-3-->
Standart çerçeve doğrusal katmanları varsayılan olarak He ilklemesini *kullanmaz*; düz ve derin bir ReLU dizisinde varsayılanlara dokunmamak kademeli sinyal sönümüne yol açar:

<!--en:70fe5b9b-3-->
| Çerçeve katmanı | Yerleşik varsayılan dağılım | Ağırlık varyansı $\tau^2$ | ReLU çarpanı $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:395606e2-->
| **JAX / Flax** `nnx.Linear` | LeCun normal $\mathcal{N}(0, 1/n_{\textrm{in}})$ | $\frac{1}{n_{\textrm{in}}}$ | Katman başına $\frac{1}{2} = 0.500$ |

<!--en:a176ba22-3-->
| **Açık He normal** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **Katman başına $1.000$** |

<!--en:7188d439-->
::: {.slide title="Dikkat: Çerçevelerin Varsayılan İlklemesi Nadiren He Olur" only="mxnet"}

<!--en:81d0cf5f-4-->
[Çerçeve Varsayılanları Tuzağı]{.kicker}

<!--en:0b5ea8d0-4-->
Standart çerçeve doğrusal katmanları varsayılan olarak He ilklemesini *kullanmaz*; düz ve derin bir ReLU dizisinde varsayılanlara dokunmamak kademeli sinyal sönümüne yol açar:

<!--en:70fe5b9b-4-->
| Çerçeve katmanı | Yerleşik varsayılan dağılım | Ağırlık varyansı $\tau^2$ | ReLU çarpanı $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:5f412ff8-->
| **MXNet** `nn.Dense` | Düzgün $U(-0.07, 0.07)$ | $\frac{0.07^2}{3} \approx 0.00163$ | Katman başına $\approx 0.209$ |

<!--en:a176ba22-4-->
| **Açık He normal** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **Katman başına $1.000$** |

<!--en:51a32fc7-->
::: {.slide title="Simetri Kırılması: Ağırlıklar Neden Sabit Olamaz?"}

<!--en:2eb43f08-->
[Permütasyon Simetrisi]{.kicker}

<!--en:68a045b5-->
$\mathbf{W}^{(1)}$ matrisinin her elemanı neden tam He ortalama karesi $c^2 = 2/n_{\textrm{in}}$ değerini veren belirlenimci $c = \sqrt{2/n_{\textrm{in}}}$ sabitiyle ilklenmez?

<!--en:05f80feb-->
- **Permütasyon değişmezliği:** $\mathbf{W}^{(1)}$ matrisinin sütunlarının ve $\mathbf{W}^{(2)}$ matrisinin karşılık gelen satırlarının yerini değiştirirsek bir MLP'nin çıktısı değişmez.

<!--en:cdd4e784-->
- **SGD'nin belirlenimci sabit noktası:** $\mathbf{W}^{(1)}$ matrisinin tüm sütunları özdeş ($c$) ve $\mathbf{W}^{(2)}$ matrisinin tüm satırları özdeş ($c_{\textrm{out}}$) başlarsa her gizli birim aynı gradyanı alır (yukarıda `0.00` fark) ve sonsuza dek özdeş kalarak $h$ genişliğini $1$ etkin birime indirger.

<!--en:e0e6ac62-->
::: {.slide title="Eğitim Sırasında İlklemenin Tek Başına Çözemedikleri"}

<!--en:62517a61-->
[İlklemenin Sınırları]{.kicker}

<!--en:afea9464-->
- **Adım 1 sonrası korelasyon kayması:** $\mathrm{Var}[o_j] = n_{\textrm{in}}\tau^2\gamma^2$ eşitliği adım $0$ anında ağırlıkların ve girdilerin bağımsız olduğunu varsayar; SGD $\mathbf{W}^{(k)}$ ağırlıklarını güncellediğinde katman kazançları $1$ değerinden uzaklaşabilir.

<!--en:5864a9b8-->
- **ReLU yeniden ölçekleme simetrisi:** $\alpha > 0$ için $\mathrm{ReLU}(\alpha z) = \alpha\,\mathrm{ReLU}(z)$ olduğundan gelen ağırlıkları $\alpha$ ile ve giden ağırlıkları $1/\alpha$ ile çarpmak fonksiyonu korurken gradyan normlarını bozar.

<!--en:720b02ec-->
- **Derin mimari kararlılık sağlayıcıları ($K \ge 50$):** He/Xavier ilklemesini **BatchNorm / LayerNorm** ve **artık atlama bağlantılarıyla** birleştirin.

<!--en:d3f14a32-->
::: {.slide title="Kavram Kontrolü: İlkleme Ölçekleri ve Simetri"}

<!--en:ffcb46a8-->
[Kavram Kontrolü]{.kicker}

<!--en:603c9650-->
Varyans yayılımı ve simetri kırılması anlayışınızı sınayın:

<!--en:8f97d295-->
1. **He ölçeği hesabı:** Fashion-MNIST ReLU MLP'mizin ilk katmanı ($n_{\textrm{in}} = 784 \to n_{\textrm{out}} = 256$) için Xavier ve He hangi $\tau$ ağırlık standart sapmasını önerir?

<!--en:0979bfea-->
2. **Sızıntılı ReLU ilklemesi:** Bir gizli katmanın $\alpha = 0.1$ ile $\phi(z) = \max(z, \alpha z)$ Sızıntılı ReLU kullandığını varsayın. Simetrik ve sıfır ortalamalı $z$ için $\mathbb{E}[\phi'(z)^2]$ nedir ve hangi $\tau^2$ ağırlık varyansı ortalama kareyi korur?

<!--en:b0dab5ba-->
3. **Ek girdiyle simetri kırılması:** Tüm ağırlıklar sıfırdan başlarsa ($\mathbf{W}^{(1)} = \mathbf{0}, \mathbf{W}^{(2)} = \mathbf{0}$), $\mathbf{b}^{(1)}$ vektörünü birbirinden farklı rastgele sayılarla ilklemek adım 1'de gizli birim simetrisini kırar mı?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:9e4a8204-->
1. **İlk katman $\tau$ değeri:** Xavier $\tau = \sqrt{2/(784 + 256)} = \sqrt{2/1040} \approx 0.0439$ verir; He ise $\tau = \sqrt{2/784} = 1/19.8 \approx 0.0505$ verir ($0.01$ değerinden $5\times$ daha büyük).

<!--en:5ea0a7f4-->
2. **Sızıntılı ReLU:** $z > 0$ için ($1/2$ olasılıkla) $\phi'(z)^2 = 1$ ve $z < 0$ için ($1/2$ olasılıkla) $\alpha^2$ olduğundan $\mathbb{E}[\phi'(z)^2] = \frac{1 + \alpha^2}{2}$ ve $\tau^2 = \frac{2}{(1 + \alpha^2)n_{\textrm{in}}}$ elde edilir.

<!--en:3e6d2b8c-->
3. **Sıfır ağırlıklar:** $\mathbf{W}^{(2)} = \mathbf{0}$ ise $\partial L / \partial \mathbf{H} = (\partial L / \partial \mathbf{O})\mathbf{W}^{(2)\top} = \mathbf{0}$ olur; dolayısıyla $\mathbf{b}^{(1)}$ ne olursa olsun adım 1'de *tüm* gizli birimler için $\partial L / \partial \mathbf{W}^{(1)} = \mathbf{0}$ kalır. Rastgele ağırlıklar zorunludur.

<!--en:236a66ff-->
::: {.slide title="Özet: Sayısal Kararlılık ve İlkleme"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:07434fe5-->
| İlkleme / rejim | Ağırlık varyansı $\tau^2$ | Katman başına çarpan ($\text{ReLU}$) | 10 katmanlı sinyal ölçeklenmesi | Derin öğrenmedeki rolü ve davranışı |

<!--en:13dee1ec-->
| **Küçük sabit $\mathcal{N}(0, 0.01^2)$** | $10^{-4}$ | $\frac{1}{2}h(10^{-4}) = 0.0128$ | $\sim 10^{-17}$ (sıfıra kaybolur) | Erken katmanları dondurur; 10 katmanlı MLP $\log 10$ değerinde takılı kalır |

<!--en:ecd409c2-->
| **Büyük sabit $\mathcal{N}(0, 1)$** | $1$ | $\frac{1}{2}h(1) = 128$ | $\sim 10^{19}$ (aşırı büyür) | `float32` türünü `inf`/`NaN` değerlerine taşırır veya SGD'yi kararsızlaştırır |

<!--en:a5df54e8-->
| **Sigmoid ($\sigma(z)$)** | $1/n_{\textrm{in}}$ | $\mathbb{E}[\sigma'(z)^2] \le 1/16$ | $\le 16^{-9} \approx 10^{-11}$ | $\le 1/4$ eğim ve kuyruk doyumu kaybolan gradyanlara yol açar |

<!--en:334271e3-->
| **Xavier / Glorot** | $\frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$ | $\frac{1}{2}$ (ReLU üzerinde); $1$ ($\tanh$ üzerinde) | $2^{-10} \approx 10^{-3}$ (ReLU üzerinde) | Doğrusal, $\tanh$ ve dikkat izdüşüm katmanları için standart |

<!--en:f10688e3-->
| **He / Kaiming** | $\frac{2}{n_{\textrm{in}}}$ | $\frac{1}{2}n_{\textrm{in}}\bigl(\frac{2}{n_{\textrm{in}}}\bigr) = 1$ | Tüm katmanlar boyunca $\approx 1.0$ | ReLU/GELU ağları için standart; derin ağlarda anında eğitilir |

<!--en:9e2c6d60-->
| **Sabit ağırlıklar ($w_{ij} = c$)** | $c^2 = 2/n_{\textrm{in}}$ | Normu korur, kerte $1$ | Tüm sütunlar özdeş | Permütasyon simetrisini kıramaz; $h$ birim $1$ birim gibi davranır |
