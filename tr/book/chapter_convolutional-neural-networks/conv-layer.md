<!--en:33d3b96b-->
# Görüntüler İçin Evrişimler

<!--en:852f5868-->
:numref:`sec_why-conv` içinde evrişim katmanını iki geometrik ilkeden, yani ötelemeye eşdeğişim ve yerellikten kâğıt üzerinde türetmiştik. Şimdi bu formülün bir görüntü üzerinde gerçekte ne hesapladığını ve gradyan inişinin yararlı çekirdekleri veriden otomatik olarak keşfedip keşfedemeyeceğini göreceğiz.

<!--en:55f0a41b-->
Parlak bir bölgenin karanlık bir bölgeyle buluştuğu dikey kenarları bulmayı düşünün. Her pikselden sağ komşusunu çıkarmak ($[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$) tekdüze bölgelerin içinde sıfır, beyazın siyaha geçtiği yerde $+1$ ve siyahın tekrar beyaza döndüğü yerde $-1$ verir. İki ağırlıklı $(1, -1)$ algılayıcısını geçerli her görüntü konumu boyunca kaydırmak bir *kenar haritası* üretir. Bu bölümde iki boyutlu çapraz korelasyonu gerçekleştiriyor, elle tasarladığımız kenar algılayıcıyı sınıyor, gradyan inişinin $(1, -1)$ çekirdeğini doğrudan veriden *öğrenmesini* sağlıyor, bir evrişimin nasıl tek bir matris çarpımına (*im2col*) dönüştüğünü gösteriyor ve katmanları üst üste dizmenin bir birimin alıcı alanını nasıl genişlettiğini türetiyoruz.

<!--en:47958ed8-->
## Çapraz Korelasyon

<!--en:5e4296fe-->
### İşlem

<!--en:ae7e906d-->
Kanalları şimdilik bir kenara bırakarak $\mathbf{X}$ girdisinin $n_\textrm{h} \times n_\textrm{w}$ boyutlu bir matris, $\mathbf{K}$ çekirdeğinin ise $k_\textrm{h} \times k_\textrm{w}$ boyutlu bir matris olduğunu varsayalım. Çekirdek $k_\textrm{h} \times k_\textrm{w}$ şeklinde kayan bir *pencere* tanımlar. Pencerenin sol üst köşesini $(i, j)$ noktasına yerleştirip kapladığı girdi yamasını $\mathbf{K}$ ile eleman bazında çarpar ve çarpımları toplayarak $(i, j)$ konumundaki çıktı elemanını üretiriz:

<!--en:3688b38b-->
Bu işlem $\mathbf{X}$ ile $\mathbf{K}$ arasındaki *iki boyutlu çapraz korelasyondur* ve kodla eşleşen sıfır tabanlı indekslerle $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ biçiminde yazılır. :numref:`sec_why-conv` kaymaları $-\Delta$ ile $\Delta$ arasında simetrik biçimde merkezlemişken, sol üst köşeden sabitlemek yalnızca sabit bir $\Delta$ kayması kadar fark yaratır ve merkez pikseli bulunmayan çift boyutlu çekirdekleri ($2 \times 2$ çekirdek veya $1 \times 2$ kenar algılayıcımız gibi) doğal biçimde ele alır.

<!--en:fa1b7da9-->
![İki boyutlu çapraz korelasyon. Taralı kısımlar ilk çıktı elemanı ile onu hesaplamak için kullanılan girdi ve çekirdek elemanlarıdır: $0\times0+1\times1+3\times2+4\times3=19$.](../img/correlation.svg)

<!--en:2f8e5deb-->
:numref:`fig_correlation` üzerinde bir $2 \times 2$ çekirdeği $3 \times 3$ boyutlu bir girdi boyunca soldan sağa ve yukarıdan aşağıya her seferinde bir piksel kaydırıyoruz. Pencere dört konuma tam oturarak $2 \times 2$ boyutlu şu çıktıyı verir:

<!--en:4741e012-->
Çekirdeğin tamamen girdinin içinde kalması gerektiğinden çıktının her eksen boyunca biraz küçüldüğüne dikkat edin. $k$ genişlikli bir pencereyi $n$ uzunluğuna sığdırmak $n - k + 1$ geçerli konum bırakır; dolayısıyla çıktı şekli şöyledir:

<!--en:12d81c14-->
Böylece $2 \times 2$ çekirdekli bir $3 \times 3$ girdi $2 \times 2$ üretir, $1 \times 2$ çekirdekli bir $6 \times 8$ görüntü $6 \times 7$ üretir ve $5 \times 5$ çekirdekli bir $28 \times 28$ Fashion-MNIST görüntüsü $24 \times 24$ üretir. Uzamsal boyutları korumak istediğimizde girdiyi sıfırlardan oluşan bir sınırla çevreler, yani *dolgu* (padding) uygularız; bunu adım aralığı ve genişletmeyle birlikte :numref:`sec_padding` içinde inceleyeceğiz.

<!--en:869d223f-->
### Gerçekleştirim

<!--en:6a869f7c-->
Her çıktı koordinatı üzerinde dönen iç içe iki döngü kullanarak :eqref:`eq_corr2d` bağıntısını doğrudan `corr2d` içinde gerçekleştiriyoruz.

<!--en:81e1f383-->
`corr2d` fonksiyonunu :numref:`fig_correlation` içindeki el hesabımızla doğrulamak için $3 \times 3$ boyutlu `X` girdi tensörünü ve $2 \times 2$ boyutlu `K` çekirdeğini oluşturup `corr2d(X, K)` ifadesini hesaplıyoruz.

<!--en:f567e1b2-->
Çıktı :numref:`fig_correlation` değerlerini eleman eleman yeniden üretir (ve :numref:`sec_why-conv` içinde gösterildiği üzere ters çevrilmiş $\mathbf{K}'$ çekirdeğiyle yapılan katı matematiksel evrişim bire bir aynı katman ailesini öğrendiğinden, standart derin öğrenme terminolojisini izleyerek çapraz korelasyona "evrişim" diyoruz).

<!--en:bfe11c62-->
## Evrişim Katmanları

<!--en:2cdc020d-->
### Katman Yapısı

<!--en:c6371ece-->
İki boyutlu bir evrişim katmanı girdisini öğrenilmiş bir çekirdekle çapraz korelasyona sokar ve skaler bir ek girdi ekler. Tıpkı :numref:`chap_perceptrons` içindeki MLP ağırlıklarımızda olduğu gibi çekirdeği $\mathcal{N}(0, 0.01^2)$ dağılımından, ek girdiyi ise sıfırla ilkliyoruz. Aşağıda `Conv2D` her iki parametreyi kaydeder ve ileri geçişinde `corr2d` fonksiyonunu çağırır; yüksekliği $h$ ve genişliği $w$ olan bir çekirdeğe sahip katmana $h \times w$ evrişim katmanı denir.

<!--en:29cd9061-->
Yoğun katmanın aksine bir evrişim katmanı sabit bir girdi çözünürlüğüne kilitli değildir; çünkü parametreleri yalnızca çekirdek boyutuna bağlıdır. Bire bir aynı $2 \times 2$ katman (toplam 5 parametre) hem $3 \times 3$ boyutlu `X` tensörümüzü hem de $6 \times 8$ boyutlu bir görüntüyü işleyerek sırasıyla $2 \times 2$ ve $5 \times 7$ şekillerinde çıktılar döndürür:

<!--en:c9e5aa07-->
### Kenar Algılama

<!--en:3d9a357b-->
Şimdi giriş kısmındaki dikey kenar algılayıcıyı, ortadaki dört sütunu siyah (`0`) ve dış sütunları beyaz (`1`) olan $6 \times 8$ boyutlu yapay bir görüntü üzerinde sınıyoruz.

<!--en:68513ff0-->
$1 \times 2$ boyutlu şu çekirdeği tanımlıyoruz:

<!--en:eb45803b-->
Bu çekirdek her $(i, j)$ konumunda parlaklığın yatay türevinin (işaret farkına kadar) ayrık bir yaklaşıklaması olan $[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$ yatay *sonlu farkını* hesaplar; düz bölgeler boyunca sıfırlanır ve piksel şiddetinin sıçradığı her yerde tepe yapar.

<!--en:e810b3a9-->
`corr2d(X, K)` aracılığıyla $6 \times 8$ şerit görüntüsü `X` ile $1 \times 2$ yatay fark çekirdeği `K` arasında çapraz korelasyon almak $6 \times 7$ boyutlu `Y` kenar haritasını üretir:

<!--en:568358e4-->
Beklendiği gibi `Y`, beyazdan siyaha geçiş sınırı boyunca `+1`, siyahtan beyaza geçiş sınırı boyunca `-1` ve diğer her yerde `0` üretir. Bire bir aynı çekirdeği devrik görüntüye (dikey şeridi yatay şeride çevirerek) uygulamak tamamen sıfırlardan oluşan bir çıktı verir:

<!--en:71c591a4-->
Açıkça görüldüğü üzere `[1, -1]` yalnızca dikey kenarlara tepki verir. Yatay kenarları, köşegenleri, köşeleri veya dokuları algılamak bambaşka çekirdekler gerektirir.

<!--en:f0af4887-->
### Çekirdek Öğrenme

<!--en:61cacfaf-->
Tam olarak istediğimiz özniteliği bildiğimizde `[1, -1]` çekirdeğini elle tasarlamak kolaydır; ne var ki hiçbir mühendis derin bir ağ boyunca binlerce ara filtreyi elle belirleyemez. Gradyan inişi yalnızca `(X, Y)` girdi–çıktı çiftinden `[1, -1]` çekirdeğini geri kazanabilir mi? Her çerçevenin yerleşik iki boyutlu evrişim katmanını (ek girdi olmadan ve ağırlıkları $\mathcal{N}(0, 0.01^2)$ dağılımından ilkleyerek) kullanıp $0.03$ öğrenme oranında 10 gradyan adımı boyunca tüm 42 çıktı elemanı üzerinden toplanan karesel hatayı minimize ederek bunu sınıyoruz. Yerleşik katmanlar yığın ve kanal eksenlerini de içeren dört boyutlu tensörler beklediğinden (:numref:`sec_channels`), `X` ve `Y` tensörlerini buna uygun biçimde yeniden şekillendiriyoruz.

<!--en:c29c5d61-->
Başlangıçta kayıp 12 civarındadır (sıfıra yakın rastgele çekirdek 12 adet $\pm 1$ kenar pikselinin tamamını kabaca 1 farkla kaçırır) ve yalnızca dokuz adım içinde 0.01 altına düşer. Öğrenilen çekirdeği incelemek ne bulduğunu doğrular:

<!--en:67d25b0b-->
Her iki eleman da `[1, -1]` değerlerine yaklaşık 0.02 yakınlığa iner. Bu döngüdeki hiçbir şey kenarlar hakkında en ufak bir bilgiye sahip değildi: bir kayıp sinyali verildiğinde gradyan inişi filtreyi kendi başına keşfetti. Burada tek katmanı doğrudan `Y` ile denetledik; derin bir CNN içinde geri yayılım her katmanın çekirdeklerini yalnızca nihai görev kaybından uçtan uca öğrenir.

<!--en:0b85caf9-->
## Matris Çarpımı Olarak Evrişim

<!--en:5bdffcd7-->
`corr2d` içindeki iç içe döngüler matematiği şeffaf kılsa da Python'da her seferinde tek bir çıktı pikselini ziyaret etmek gerçek iş yükleri için çok yavaştır. Klasik bir çözüm ve bugün hâlâ kütüphanelerin seçtiği algoritmalardan biri, çapraz korelasyonu GPU'ların doruk hızda yürüttüğü tek bir büyük matris çarpımı olarak yeniden yazmaktır. :numref:`fig_correlation` içindeki her çıktı elemanının, düzleştirilmiş $k_\textrm{h} k_\textrm{w}$ elemanlı çekirdek ile karşılık gelen düzleştirilmiş girdi penceresinin iç çarpımından ibaret olduğuna dikkat edin. Tüm $(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ pencereyi çıkarıp satırlar halinde üst üste dizmek bir yama matrisi verir; bunu düzleştirilmiş çekirdekle çarpmak tüm çapraz korelasyonu tek seferde hesaplar. Bu standart bellek yerleşimi dönüşümüne *im2col* ("görüntüden sütunlara", burada satırlara) denir. :numref:`fig_conv_im2col` bu dönüşümü :numref:`fig_correlation` örneği üzerinde uygular.

<!--en:107554a5-->
![Tek bir matris çarpımı olarak :numref:`fig_correlation` çapraz korelasyonu. Girdinin dört adet $2 \times 2$ penceresinin her biri yama matrisinin bir satırı olur ve düzleştirilmiş çekirdekle çarpıldığında düzleştirilmiş çıktıyı verir. Taralı hücreler ilk pencereyi kendi satırına ve 19 çıktısına kadar izler. Merkezdeki 4 pikseli dört pencerenin tamamında yer aldığından her satırda görünür.](../img/conv-im2col.svg)

<!--en:76713479-->
Bunun bedeli ek çalışma alanı belleğidir; çünkü her iç piksel $k_\textrm{h} k_\textrm{w}$ adede kadar yamaya kopyalanır. Aşağıda :numref:`fig_correlation` üzerinde bu tek matris çarpımının `corr2d` ile tam olarak eşleştiğini doğruluyoruz:

<!--en:3bcd7d8a-->
Fark tam olarak sıfırdır: tek bir matris çarpımı `corr2d` çıktısını kusursuz biçimde yeniden üretir.

<!--en:c30f2dea-->
Eşdeğer biçimde, girdi yerine *çekirdeği* düzleştirilmiş görüntüyü çarpan seyrek bir $\mathbf{W}$ bant matrisine açabiliriz; bu, her satırın aynı birkaç çekirdek ağırlığını tekrarladığı :numref:`fig_why_conv_weight_sharing` içindeki (c) panelinin iki boyutlu tam karşılığıdır. Bir evrişimi yapılandırılmış bir yoğun katman olarak görmek bizi :numref:`sec_why-conv` türetimine geri götürür (alıştırmalarda $\mathbf{W}$ açık biçimde kurulur).

<!--en:ad4fc956-->
## Öznitelik Haritaları ve Alıcı Alanlar

<!--en:e7983df8-->
Tek bir evrişim katmanı yalnızca çekirdeği büyüklüğünde bir yamayı görürken, nesnelerin bütününü tanımak çok daha geniş alanlar boyunca bağlamı birleştirmeyi gerektirir. :numref:`subsec_why-conv-channels` içinden hatırlayacağımız üzere bir evrişim katmanının çıktısına (dikey kenar haritamız `Y` gibi) *öznitelik haritası* denir. Bir öznitelik haritasındaki herhangi bir $x$ elemanı için *alıcı alanı* (receptive field), ileri yayılım sırasında değerleri $x$ elemanını etkileyebilen girdi görüntüsü (veya daha erken bir katman) bölgesidir; bu terim :numref:`field_visual` içindeki nörofizyoloji kavramından gelir.

<!--en:b36f221e-->
### Üst Üste Dizilmiş Katmanlar

<!--en:24a25ec4-->
:numref:`fig_correlation` üzerinde taralı `19` çıktısı, $\mathbf{X}$ matrisinin sol üstteki dört pikselini kaplayan $2 \times 2$ boyutlu bir alıcı alanı vardır. Şimdi tek bir $z$ skaleri üretmek üzere $2 \times 2$ boyutlu $\mathbf{Y}$ çıktısının üzerine *ikinci* bir $2 \times 2$ evrişim katmanı dizelim: $z$, $\mathbf{Y}$ matrisinin dört elemanının tamamına, onlar da birlikte $\mathbf{X}$ matrisinin dokuz elemanının tamamına bağlıdır. Katmanları üst üste dizmek derinlikle birlikte alıcı alanı pürüzsüz biçimde genişletir.

<!--en:f95c9394-->
Bu alan ne kadar hızlı büyür? Her $k \times k$ evrişim katmanı girdisinin tek bir elemanından $k - 1$ piksel daha uzağa erişir; dolayısıyla $k_1, \ldots, k_L$ çekirdek boyutlarına sahip $L$ katmanı üst üste dizmek kenar uzunluğu şu olan bir alıcı alan verir:

<!--en:b302e3ef-->
Üst üste dizilmiş ardışık $L$ adet $3 \times 3$ katman için her katman 2 piksel ekleyerek $(2L + 1) \times (2L + 1)$ girdiyi kapsar: iki katmandan sonra $5 \times 5$ ve üç katmandan sonra $7 \times 7$ (:numref:`fig_conv_receptive_field`). Bu doğrusal büyüme aslında devasa çekirdeklere yönelmek için bir gerekçe değil, tam tersine bir nimettir: üst üste dizilmiş üç adet $3 \times 3$ katman, çok daha az parametre kullanarak (kanal çifti başına 49 yerine $3 \times 9 = 27$ ağırlık) ve bir yerine üç doğrusal olmayan dönüşümü araya yerleştirerek tek bir $7 \times 7$ katmanla aynı $7 \times 7$ alıcı alana ulaşır.

<!--en:39917513-->
![Çekirdek boyutu 3 olan tek boyutlu üç katmandan sonra bir birimin alıcı alanı. Taralı hücreler en üstteki birimin bağlı olduğu birimlerdir ve çizgiler her birini kendi girdilerine bağlar. Her katman alıcı alanı 2 artırarak 7 girdiye çıkarır.](../img/conv-receptive-field.svg)

<!--en:48e4c9cc-->
### Etkin Alıcı Alanlar

<!--en:77d044db-->
$r$ büyüklüğünün *kuramsal* alıcı alanı (bir çıktı birimine *herhangi bir* yolu bulunan her girdi pikselini) ölçtüğünü, ancak her pikselin gerçekte ne kadar güçlü katkı verdiğini söylemediğini unutmayın. Girdi gradyanlarını doğrudan ölçen :citet:`Luo.Li.Urtasun.ea.2016`, hem eğitilmemiş hem de eğitilmiş ağlarda *etkin* alıcı alanın merkezden uzaklaştıkça kabaca Gauss çan eğrisi biçiminde keskin olarak sönümlendiğini gösterdi. Derin birimler kuramsal olarak görüntünün çok uzak noktalarını görebilir, ancak duyarlılıkları büyük ölçüde merkez yakınında yoğunlaşır.

<!--en:eed4e2a0-->
Yolları saymak çan şeklini açıklar. Alıcı alanın kenarındaki bir girdi çıktı birimine tek bir bağlantı zinciri üzerinden ulaşırken, merkezdeki girdi aradaki katmanlar içinden pek çok farklı rotayı izleyebilir. :numref:`fig_conv_rf_paths`, :numref:`fig_conv_receptive_field` içindeki kule için bu yolları sayar: merkez girdinin en üst birime yedi yolu varken her kenar girdinin yalnızca bir yolu vardır. Tüm ağırlıklar benzer büyüklükteyse bir girdinin etkisi yol sayısıyla birlikte büyür.

<!--en:b92775ee-->
![:numref:`fig_conv_receptive_field` kulesindeki her birimden en üst birime giden yolların sayısı (çekirdek boyutu 3 olan tek boyutlu üç katman). Her sayı, hücrenin beslediği birimlerin sayılarının toplamıdır. Koyu hücreler kendi katmanlarındaki diğer hücrelerden daha fazla yola sahiptir ve çubuklar girdi satırındaki sayıları tekrarlar: 1, 3, 6, 7, 6, 3, 1.](../img/conv-rf-paths.svg)

<!--en:405695e8-->
Temel katmanımızda pratik açıdan iki boşluk kalır: her dolgusuz evrişim sınır piksellerini az örneklerken uzamsal boyutları küçültür ve tek bir çekirdek yalnızca tek bir örüntüyü algılar. Uzamsal boyutlandırma ve sınırları hemen aşağıda :numref:`sec_padding` içinde, çok kanallı öznitelik haritalarını ise :numref:`sec_channels` içinde ele alacağız.

<!--en:30ac03ff-->
## Özet

<!--en:92688a0c-->
Bir evrişim katmanı, çekirdeği girdinin geçerli her penceresi boyunca kaydırarak öğrenilmiş bir çekirdek ve skaler bir ek girdiyle iki boyutlu çapraz korelasyon uygular. Basit bir $1 \times 2$ sonlu fark çekirdeği `[1, -1]` görüntünün her yerindeki dikey kenarları algılar ve derin CNN'lerin tüm filtre hiyerarşilerini uçtan uca öğrenmesi gibi gradyan inişi de yalnızca girdi–çıktı verisinden bu tam ağırlıkları geri kazanır. Matematiksel evrişim çekirdeği ters çevirir; çekirdekler veriden öğrenildiğinde bu durum hiçbir fark yaratmaz. Bir evrişim tek bir matris çarpımı (*im2col*) olarak hesaplanabilir ve $L$ evrişim katmanını üst üste dizmek her birimin alıcı alanını katman başına $k_i - 1$ kadar doğrusal genişletir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:6f4ddec6-->
1. [code] **Elle tasarlanmış çekirdekler.** Bazı çekirdekleri elle tasarlayın.
    1. Bir $\mathbf{v} = (v_1, v_2)$ yön vektörü verildiğinde, $\mathbf{v}$ vektörüne dik olan, yani $(v_2, -v_1)$ yönündeki kenarları algılayan bir kenar algılama çekirdeği türetin.
    1. İkinci türev için bir sonlu fark operatörü türetin. Görüntülerdeki hangi yapılar buna en güçlü tepkiyi verir?
    1. $d$ mertebeli bir türev elde etmek için bir çekirdeğin en küçük boyutu nedir?
    1. Bir bulanıklaştırma çekirdeğinin nasıl tasarlanacağını ve böyle bir çekirdeğin neden kullanılacağını açıklayın.
    1. Bir fotoğraf yükleyin, tek kanala dönüştürün ve yaklaşık $100 \times 100$ piksele alt örnekleyin (`corr2d` Python içinde döngü kurar). Kenar algılayıcıyı, bulanıklaştırma çekirdeğini ve "iki çarpı birim eksi bulanıklaştırma" keskinleştirme çekirdeğini uygulayıp her sonucu özgün görüntünün yanında gösterin. Bir fotoğrafın kenar haritası, siyah şeridin kenar haritasının gösteremediği neyi gösterir?

    *Stanford CS231n,
    [Ödev 2](https://cs231n.github.io/assignments2024/assignment2/),
    ConvolutionalNetworks not defterinden uyarlanmıştır.*

<!--en:ec8621f8-->
2. [code] **Bant matrisi olarak evrişim.** :numref:`subsec_conv_matmul` içindeki yama matrisi girdiyi açar. Karşıt kurulum ise çekirdeği açar. $\mathbf{X}$ bir $4 \times 4$ girdi, $\mathbf{K}$ bir $3 \times 3$ çekirdek ve $\textrm{vec}(\cdot)$ satır satır düzleştirme olsun.
    1. $\mathbf{Y}$, $\mathbf{X}$ ile $\mathbf{K}$ arasındaki çapraz korelasyon olmak üzere $\mathbf{W}\,\textrm{vec}(\mathbf{X}) = \textrm{vec}(\mathbf{Y})$ eşitliğini sağlayan $4 \times 16$ boyutlu $\mathbf{W}$ matrisini kurun. Her satırda sıfırdan farklı kaç eleman vardır ve $\mathbf{W}$ içinde kaç farklı değer görünür?
    1. Kod içinde `K` üzerinden $\mathbf{W}$ matrisini kurun ve çarpımın `corr2d(X, K)` sonucunu yeniden ürettiğini doğrulayın.
    1. $n \times n$ boyutlu bir girdi ve $k \times k$ boyutlu bir çekirdek için yoğun bir dizi olarak saklanan $\mathbf{W}$ matrisinin elemanlarını, $\mathbf{W}$ matrisinin sıfırdan farklı elemanlarını ve yama matrisinin elemanlarını sayın. Her sayı $n$ ile nasıl büyür?
    1. $\mathbf{W}$ matrisinin seyreklik örüntüsünü koruyun ancak her satıra kendine ait $k^2$ değer verin. Sonuç yerel bağlı bir katmandır: ötelemeye eşdeğişim ağırlıkları birbirine bağlamadan önce $k \times k$ boyutlu bir $(a, b)$ kayma penceresiyle sınırlandırılmış, $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$ içindeki :numref:`sec_why-conv` dördüncü dereceden $\mathsf{V}$ tensörü. $n \times n$ boyutlu bir girdi için bu katmanın, aynı girdi ve çıktı şekillerine sahip tam bağlı bir katmanın ve evrişimin parametrelerini sayın.

    *CMU 11-785,
    [Ödev 2 Kısım 1](https://deeplearning.cs.cmu.edu/S21/index.html) kaynağından uyarlanmıştır.*

<!--en:54bcee26-->
3. [code] **Etkin alıcı alan.** ● Bu bölümdeki $r$ kuramsal alıcı alanı bir çıktıyı hangi girdilerin *etkileyebileceğini* sınırlarken, etkin alıcı alan gerçekte ne kadar etkilediklerini ölçer :cite:`Luo.Li.Urtasun.ea.2016`. :numref:`subsec_learning_kernel` içindeki yerleşik katmanı kullanarak $32 \times 32$ boyutlu bir girdi üzerinde dolgusuz, ek girdisiz ve doğrusal olmayan dönüşümsüz, üst üste dizilmiş tek kanallı $L$ adet $3 \times 3$ evrişim katmanı kurun. Her çekirdek elemanını standart normal dağılımdan bağımsız olarak çekin.
    1. $L = 3$ ve çekirdeklerin tek bir çekilişi için son katmanın merkezine yakın bir çıktı biriminden girdiye birim gradyanı geri yayın ve girdi gradyanının büyüklüğünü çizin. Desteğini $7 \times 7$ kuramsal alıcı alanla karşılaştırın ve büyüklüğün nerede en yüksek olduğunu belirtin.
    1. $L = 3$ ve $L = 10$ için karesel girdi gradyanının 500 çekirdek çekilişi üzerinden ortalamasını alın. Ortalaması alınmış her haritayı satırları üzerinden toplayın ve ortaya çıkan sütun profilini toplamı bire eşit olacak biçimde normalleştirin. Profilin standart sapmasının $2L + 1$ kuramsal kenar uzunluğuna oranı derinlikle nasıl değişir?
    1. :numref:`fig_conv_rf_paths` tek boyutta $L = 3$ için yolları sayar. Genel $L$ için satırlar üzerinden toplanan beklenen karesel girdi gradyanının, $(1, 1, 1)$ vektörünün $L$ kopyasının evrişimiyle orantılı olduğunu gösterin. Normalleştirilmiş profilin standart sapmasının $L$ ile nasıl büyüdüğünü türetin.

<!--en:6ab5b67c-->
4. [code] **Bir evrişimin geri geçişi.** ● $\mathbf{Y}$, `corr2d` ile hesaplandığı biçimiyle bir $\mathbf{X}$ girdisinin $\mathbf{K}$ çekirdeğiyle tek kanallı çapraz korelasyonu; $\ell$ ise $\mathbf{X}$ ve $\mathbf{K}$ matrislerine yalnızca $\mathbf{Y}$ üzerinden bağlı skaler bir kayıp olsun.
    1. :numref:`sec_backprop` içindeki geri yayılım denklemleri tarzında $\partial \ell/\partial \mathbf{K}$ ve $\partial \ell/\partial \mathbf{X}$ türevlerini $\partial \ell/\partial \mathbf{Y}$ cinsinden türetin.
    1. $\mathbf{G}$, $\mathbf{Y}$ ile aynı şekilde sabit bir rastgele matris olmak üzere $\ell = \sum_{i,j} G_{ij} Y_{ij}$ kaybı için otomatik türev kullanmadan $\partial \ell/\partial \mathbf{K}$ ifadenizi gerçekleştirin. Küçük rastgele `X` ve `K` üzerinde $10^{-2}$ adım büyüklüklü merkezlenmiş sonlu fark gradyanıyla karşılaştırın ve en büyük bağıl hatayı raporlayın.
    1. $\partial \ell/\partial \mathbf{K}$ ifadenizi :numref:`subsec_learning_kernel` deneyinde otomatik türevin hesapladığı çekirdek gradyanına karşı kontrol edin.

    *Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    Bölüm 6 ve Stanford CS231n,
    [Ödev 2](https://cs231n.github.io/assignments2024/assignment2/),
    ConvolutionalNetworks not defterinden uyarlanmıştır.*

<!--en:657a396a-->
[Tartışmalar](https://d2l.discourse.group/t/65)

<!--en:63c44b48-->
[Tartışmalar](https://d2l.discourse.group/t/66)

<!--en:00b73d0b-->
[Tartışmalar](https://d2l.discourse.group/t/271)

<!--en:b79af65b-->
[Tartışmalar](https://d2l.discourse.group/t/17996)

<!--en:91b0010d-->
Görüntüler İçin Evrişimler<br>**2B çapraz korelasyon · kenar algılama · öğrenilmiş çekirdekler · im2col · alıcı alanlar**

<!--en:1d94295a-->
::: {.slide title="Görüntü Boyunca Yerel Kenarları Algılama"}

<!--en:687ed302-->
[Motivasyon ve Temel Zihinsel Model]{.kicker}

<!--en:05fceed0-->
- **Yapay $6 \times 8$ test görüntüsü:** 4 sütunluk siyah bir dikey şeridi (`0`) çevreleyen beyaz dış sütunlar (`1`).

<!--en:71e700b3-->
- **Yatay sonlu fark:** $\mathbf{K} = [1, -1]$ çekirdeğini kaydırmak $[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$ farkını hesaplayarak beyazdan siyaha geçişte `+1`, siyahtan beyaza geçişte `-1` üretir.

<!--en:957dc033-->
- **Öğrenme ve elle tasarım karşılaştırması:** Derin CNN'ler gradyan inişi yoluyla bu tür binlerce çekirdeği otomatik keşfeder.

<!--en:cb1045e1-->
::: {.slide title="2B Çapraz Korelasyon İşlemi"}

<!--en:17bcece5-->
[Kayan Pencere İç Çarpımları]{.kicker}

<!--en:8d45aae8-->
$n_\textrm{h} \times n_\textrm{w}$ boyutlu bir $\mathbf{X}$ girdi matrisi ve $k_\textrm{h} \times k_\textrm{w}$ boyutlu bir $\mathbf{K}$ çekirdeği verildiğinde, $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ biçimindeki 2B çapraz korelasyon pencerenin sol üst köşesini $(i, j)$ noktasına yerleştirir ve eleman bazlı çarpımları toplar:

<!--en:e484380c-->
- **Sol üst dayanak noktası:** Sıfır tabanlı $a, b \ge 0$ indeksleri koddaki dizi indekslemesiyle örtüşür ve ($2 \times 2$ veya $1 \times 2$ gibi) çift boyutlu çekirdekleri temiz biçimde işler.

<!--en:137c0980-->
- **Taralı sol üst çıktı $(0,0)$:**
  $0\cdot 0 + 1\cdot 1 + 3\cdot 2 + 4\cdot 3 = 19$.

<!--en:575c4aea-->
::: {.slide title="Geçerli Pencere Konumları ve Çıktı Uzamsal Şekli"}

<!--en:7eda4531-->
[Dolgusuz Evrişimler Izgarayı Neden Küçültür?]{.kicker}

<!--en:891243ae-->
- **Geçerli pencere yerleşimleri:** $k_\textrm{h} \times k_\textrm{w}$ boyutlu bir pencere, $n_\textrm{h} \times n_\textrm{w}$ boyutlu bir ızgaranın içine eksen başına $n - k + 1$ konumda sığar.

<!--en:55cc8c32-->
- **Şekil örnekleri:** $3 \times 3 \star 2 \times 2 \to 2 \times 2$ ($19, 25, 37, 43$); $28 \times 28 \star 5 \times 5 \to 24 \times 24$.

<!--en:1e3463da-->
::: {.slide title="2B Çapraz Korelasyonu Kodda Gerçekleştirme"}

<!--en:07566992-->
[Doğrudan İç İçe Döngü Gerçekleştirimi]{.kicker}

<!--en:202aa5d3-->
`corr2d` fonksiyonu $(n_\textrm{h} - k_\textrm{h} + 1) \times (n_\textrm{w} - k_\textrm{w} + 1)$ boyutlu çıktı tensörünü ayırır ve her elemanı `X[i:i+h, j:j+w] * K` toplamı olarak hesaplar:

<!--en:bef130ba-->
Her adımda `X` içinden $k_\textrm{h} \times k_\textrm{w}$ boyutlu bir alt pencere dilimlenir, `K` ile eleman bazında çarpılır ve `sum` ile indirgenir.

<!--en:4ee9f6b1-->
::: {.slide title="corr2d Doğrulaması ve Ters Çevrilmiş Çekirdek Eşdeğerliği"}

<!--en:2b0be423-->
[Çapraz Korelasyon ve Matematiksel Evrişim Karşılaştırması]{.kicker}

<!--en:74b9b745-->
- **180° döndürülmüş $\mathbf{K}'$ çekirdeği:** $\mathbf{K}$ ile çapraz korelasyon almak $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$ ile evrişim almaya eşittir.

<!--en:5c8af7cd-->
- **Özdeş öğrenilen sınıf:** Çerçeveler çapraz korelasyon hesaplar ve buna evrişim adını verir.

<!--en:a69e29b5-->
::: {.slide title="2B Evrişim Katmanı Modülü Kurma"}

<!--en:55763603-->
[Öğrenilebilir Çekirdek Ağırlıkları Artı Skaler Ek Girdi]{.kicker}

<!--en:5b8bad24-->
Bir evrişim katmanı, `corr2d` işlemini öğrenilebilir bir $k_\textrm{h} \times k_\textrm{w}$ ağırlık parametresi ($\mathcal{N}(0, 0.01^2)$ dağılımından ilklenir) ve skaler bir ek girdiyle ($0$ ile ilklenir) sarmalar:

<!--en:c16d97d6-->
::: {.slide title="Evrişim Katmanlarının Çözünürlük Bağımsızlığı"}

<!--en:a7d1e48f-->
[Keyfi Girdi Boyutları Boyunca Sabit Parametreler]{.kicker}

<!--en:53a2bce7-->
- **$H \times W$ boyutundan ayrık:** Bire bir aynı 5 parametre ($2 \times 2$ çekirdek + 1 ek girdi), ağırlıkları yeniden şekillendirmeden $3 \times 3$, $6 \times 8$ veya megapiksel girdileri işler.

<!--en:017fec24-->
::: {.slide title="Yapay Dikey Kenar Görüntüsü Oluşturma"}

<!--en:896e641c-->
[6×8 İkili Test Örüntüsü]{.kicker}

<!--en:0a4b456b-->
Sol ve sağ sınırlarda birler, ortadaki dört sütunda ise sıfırlar (`X[:, 2:6] = 0`) bulunan $6 \times 8$ boyutlu `X` test görüntüsünü oluşturuyoruz:

<!--en:dfc7e3e3-->
- **Parçalı sabit sütunlar:** Yoğunluk $0\text{--}1$, $2\text{--}5$ ve $6\text{--}7$ sütunlarının içinde sabittir (`1` veya `0`); yalnızca $1 \to 2$ ve $5 \to 6$ sütunları arasında sıçrar.

<!--en:3ce31cbe-->
::: {.slide title="Yatay Sonlu Fark Çekirdeğini Uygulama"}

<!--en:b37a1029-->
[K = [1, -1] ile Dikey Kenarları Algılama]{.kicker}

<!--en:9be85019-->
`X` görüntüsünü $1 \times 2$ boyutlu $\mathbf{K} = \begin{bmatrix} 1 & -1 \end{bmatrix}$ çekirdeğiyle çapraz korelasyona sokmak her yatay çiftte $[\mathbf{Y}]_{i,j} = [\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$ farkını hesaplar:

<!--en:f649cfae-->
- **İşaretli kenar haritası:** 1. sütun `+1` (beyazdan siyaha geçiş), 5. sütun `-1` (siyahtan beyaza geçiş) üretir ve tüm sabit iç sütunlar `0` değerini alır.

<!--en:e6d155be-->
::: {.slide title="Kenar Çekirdeklerinin Yönelim Seçiciliği"}

<!--en:b525cde4-->
[Tek Bir Çekirdek Neden Tüm Yönelimleri Algılayamaz?]{.kicker}

<!--en:38159de6-->
- **Yatay kenarlara kör:** `X` matrisinin devriğini almak (`X.T`) yatay komşuları özdeş hale getirir; dolayısıyla $[1, -1]$ tamamen sıfır üretir.

<!--en:f0f30f76-->
- **Filtre bankaları (§{sec_channels}):** Görsel katmanlar yatay, dikey ve köşegen yönelimler için paralel kanallar öğrenir.

<!--en:b755e31b-->
::: {.slide title="Gradyan İnişiyle Kenar Algılayıcı Öğrenme"}

<!--en:86bbeea7-->
[(X, Y) Üzerinde Yerleşik Evrişim Katmanını Denetleme]{.kicker}

<!--en:a569780c-->
- **4B çerçeve tensörleri:** `X` ve `Y` matrislerini 4B tensörlere (bir örnek, bir kanal) yeniden şekillendirin ve $\eta = 0.03$ oranında $\mathcal{L} = \|\hat{\mathbf{Y}} - \mathbf{Y}\|_2^2$ kaybını minimize edin.

<!--en:2489ce6e-->
::: {.slide title="Öğrenilen Çekirdek Ağırlıklarını İnceleme"}

<!--en:e49eaf11-->
[Başlangıç Kaybı Neden 12 Olur ve Çekirdek [1, -1] Değerine Yakınsar?]{.kicker}

<!--en:9cd1c645-->
- **Kayıp neden $12.0$ değerinden başlar:** Sıfıra yakın ağırlıklar $\hat{Y} \approx 0$ kestirimi yaparak `Y` içindeki on iki adet $\pm 1$ kenar pikselini kaçırır ($12 \times 1^2 = 12$).

<!--en:04d69b68-->
- **10 adımda yakınsama:** Gradyan inişi veriden otomatik olarak $[0.99, -0.99]$ ağırlıklarını geri kazanır.

<!--en:3ba929d2-->
::: {.slide title="Hızlı Yürütme: Matris Çarpımı Yoluyla Evrişim"}

<!--en:1711f812-->
[im2col (Görüntüden Sütunlara) Dönüşümü]{.kicker}

<!--en:a040f3d7-->
- **Tek yoğun GEMM:** Her $k_\textrm{h} \times k_\textrm{w}$ pencereyi `patches` $\in \mathbb{R}^{(h_\textrm{o} w_\textrm{o}) \times (k_\textrm{h} k_\textrm{w})}$ matrisinin bir satırına düzleştirin ve $\textrm{vec}(\mathbf{K})$ ile çarpın.

<!--en:1fb18ec4-->
- **Ödünleşim:** $k_\textrm{h} k_\textrm{w}\times$ yama çalışma alanı kopyalaması karşılığında doruk GPU Tensor Core hızı.

<!--en:0d757cf6-->
::: {.slide title="İkili Görünüm: Çekirdeği Bant Matrisine Açma"}

<!--en:7f0defaa-->
[Toeplitz Ağırlık Matrisi Çarpımı]{.kicker}

<!--en:5898ba57-->
Girdi görüntüsünü kopyalanmış yamalara açmak yerine, *çekirdeği* düzleştirilmiş $\textrm{vec}(\mathbf{X})$ girdi vektörünü çarpan seyrek bir $\mathbf{W}$ bant matrisine açabiliriz:

<!--en:dae51741-->
- **Matris–vektör biçimi:** $\textrm{vec}(\mathbf{Y}) = \mathbf{W}\,\textrm{vec}(\mathbf{X})$; burada $\mathbf{W}$ matrisi $(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ satıra ve $n_\textrm{h} n_\textrm{w}$ sütuna sahiptir.

<!--en:f0e86ee3-->
- **§{sec_why-conv} ve geri yayılım bağlantısı:** $\mathbf{W}$ matrisinin her satırı sütunlar boyunca kaydırılmış aynı $k_\textrm{h} k_\textrm{w}$ çekirdek elemanını tutar (panel c); bu da $\mathbf{X}$ girdisine göre geri geçişi doğrudan $\mathbf{W}^\top$ ile çarpıma (devrik evrişim) dönüştürür.

<!--en:af8cf19a-->
::: {.slide title="Derinlik Boyunca Öznitelik Haritaları ve Alıcı Alanlar"}

<!--en:4eb965f3-->
[Üst Üste Dizilmiş Katmanlarda Doğrusal Alıcı Alan Büyümesi]{.kicker}

<!--en:5599a6e9-->
Bir birimin **alıcı alanı**, ileri yayılım sırasında pikselleri o birimin aktivasyonunu etkileyebilen özgün girdi görüntüsü bölgesidir:

<!--en:eba74f75-->
- **Tek katman ($L=1$):** $k_1 \times k_1$ boyutlu bir çekirdek $k_1 \times k_1$ boyutlu bir girdi yamasını görür.

<!--en:01c175bf-->
- **Adım aralığı 1 olan $L$ katmanı üst üste dizmek:** Çekirdek boyutu $k_i$ olan $i$. katman, $i-1$ katmanının tek bir elemanından her eksen boyunca $k_i - 1$ piksel daha uzağa ulaşır:
  $$r = 1 + \sum_{i=1}^{L} (k_i - 1)$$

<!--en:2bde5822-->
- **Üst üste dizilmiş $L$ adet $3 \times 3$ katman:** Her katman $3 - 1 = 2$ piksel ekleyerek $r = 2L + 1$ kenar uzunluğunu verir ($3 \to 5 \to 7$).

<!--en:cbb9e97a-->
::: {.slide title="Üst Üste Dizilmiş Derin 3×3 Çekirdekler Neden Tek Büyük Çekirdeği Yener?"}

<!--en:95e46e70-->
[Parametre Verimliliği ve Doğrusal Olmayan İfade Gücü]{.kicker}

<!--en:bd1d7cc0-->
- **Eşleşen $7 \times 7$ alıcı alan:** Üst üste dizilmiş üç adet $3 \times 3$ katman ($r = 1 + 2 + 2 + 2 = 7$), tek bir $7 \times 7$ katmanla bire bir aynı $7 \times 7$ yamayı görür.

<!--en:755ac11a-->
- **%45 daha az parametre:** $c$ kanal boyunca $49 c^2$ yerine $3 \times 9 c^2 = 27 c^2$ ağırlık.

<!--en:e3aa1086-->
- **Daha zengin ifade gücü:** 1 yerine **3 doğrusal olmayan aktivasyonu** birleştirir (§{sec_blocks} içindeki temel VGG tasarım kuralı).

<!--en:9ec83bf6-->
::: {.slide title="Kuramsal ve Etkin Alıcı Alanlar"}

<!--en:72a52c3b-->
[Merkezden Uzaklaştıkça Duyarlılığın Gauss Sönümlemesi]{.kicker}

<!--en:33bb377d-->
- **Kuramsal alıcı alan ($r = 2L+1$):** Çıktı birimine *en az bir* yolu olan tüm piksellerin sınırlayıcı kutusu.

<!--en:293436eb-->
- **Merkezi limit teoremi:** Merkez pikseller üstel sayıda yolla bağlanırken köşe pikseller yalnızca **1 yolla** bağlanır.

<!--en:f47d181e-->
- **Etkin alıcı alan (Luo vd., 2016):** Girdi gradyanı büyüklüğü $\partial y / \partial \mathbf{X}$, standart sapması $\sigma \propto \sqrt{L}$ olan bir Gauss çan eğrisi biçiminde sönümlenir.

<!--en:fac792d0-->
::: {.slide title="Kavram Kontrolü: Çapraz Korelasyon ve Alıcı Alanlar"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:8fe554e5-->
Çıktı şekilleri, `im2col` ve alıcı alan aritmetiği anlayışınızı sınayın:

<!--en:281c7c78-->
1. **im2col matris boyutları:** `im2col` aracılığıyla $10 \times 10$ boyutlu bir görüntüye dolgusuz tek kanallı bir $3 \times 3$ çekirdek uyguluyorsunuz. Çıktının uzamsal şekli nedir ve `patches` matrisi ile düzleştirilmiş çekirdek vektörünün tam boyutları nelerdir?

<!--en:16976d18-->
2. **Fashion-MNIST görüntüsünü kaplayacak derinlik:** Adım aralığı 1 iken tek bir birimin kuramsal alıcı alanının $28 \times 28$ boyutlu görüntünün tamamını kaplaması için üst üste dizilmiş kaç adet $3 \times 3$ katman gerekir? $5 \times 5$ katmanlarla kaç adet gerekir?

<!--en:ab2e0d6a-->
3. **Kenar kaybı sınır kayması:** $6 \times 8$ dikey kenar öğrenme deneyimizde kayıp neden $\approx 12$ değerinden başlamıştı ve siyah şerit sağ kenara kadar uzansaydı (`X[:, 2:8] = 0`) başlangıç kaybı ne olurdu?

<!--en:250d6877-->
**Yanıtlar:**
(1) Çıktı şekli $(10-3+1) \times (10-3+1) = 8 \times 8$ ($64$ çıktı) olur. `patches` matrisi $(64, 9)$ şeklindedir ve $(9, 1)$ çekirdek vektörüyle çarpılır.
(2) $3 \times 3$ için: $2L + 1 \ge 28 \implies L = 14$ katman. $5 \times 5$ için: $4L + 1 \ge 28 \implies L = 7$ katman.
(3) 6 satırın her birinde ikişer $\pm 1$ kenar vardı ($6 \times 2 \times 1^2 = 12$). Siyah şeridi sağ sınıra kadar uzatmak sağdaki siyahtan beyaza geçiş kenarını ortadan kaldırarak satır başına tek kenar bırakır ve başlangıç kaybını yarıya indirerek $\approx 6$ yapar.

<!--en:ba43a2dd-->
::: {.slide title="Özet ve Temel Çıkarımlar"}

<!--en:ce12e85f-->
[Alt Bölüm Sentezi]{.kicker}

<!--en:ebc1b04f-->
- **2B çapraz korelasyon ve kenar öğrenme:** $\mathbf{K}$ çekirdeğini geçerli pencereler boyunca kaydırır ($(n_\textrm{h}-k_\textrm{h}+1)\times(n_\textrm{w}-k_\textrm{w}+1)$); gradyan inişi 10 adımda $[1, -1]$ filtre ağırlıklarını öğrenir.

<!--en:09efe4f0-->
- **im2col matris çarpımı:** Doruk GPU GEMM iş çıkarma hızı karşılığında $k_\textrm{h} k_\textrm{w}\times$ yama kopyalamasını kabul eder.

<!--en:3af8acd0-->
- **Üst üste dizilmiş alıcı alanlar:** $3 \times 3$ dizileri için Gauss merkez duyarlılığıyla birlikte $r = 1 + \sum (k_i - 1) = 2L+1$.
