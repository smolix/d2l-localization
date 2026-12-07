<!--en:afc72d25-->
# Gerçekleştirim

<!--en:ac1d7b3f-->
:numref:`sec_mlp` içinde XOR problemini çözmek için iki birimli bir ReLU ağının ağırlıklarını elle tasarladık. Şimdi mini yığınlı SGD'nin gizli öznitelikleri doğrudan Fashion-MNIST görüntülerinden öğrenmesine izin verelim. $d = 784$ girdi pikseli ile $q = 10$ sınıf logiti arasına $h = 256$ ReLU biriminden oluşan tek bir gizli katman eklemek, parametre sayımızı ve görüntü başına FLOP miktarımızı 26 katına çıkarır (softmax regresyonundaki $7{,}850$ karşısında $203{,}530$ parametre).

<!--en:880fe95e-->
Bu bölümde bu iki katmanlı MLP'yi hem sıfırdan (`MLPScratch`) hem de çerçevenin `Sequential` kapsayıcılarını kullanarak özlü biçimde (`MLP`) gerçekleştiriyor, eğitilmemiş ağımızı üç hızlı eğitim öncesi tutarlılık denetimiyle doğruluyor, öğrenme eğrisini ve GPU dönem süresini softmax regresyonuyla başa baş karşılaştırıyor ve gizli birimlerin $\mathbf{W}^{(1)}$ içinde öğrendiği ağırlık örüntülerine bakıyoruz.

<!--en:6275dcac-->
## Sıfırdan Gerçekleştirim

<!--en:c720f4d1-->
### Parametreler ve İleri Geçiş

<!--en:71f690af-->
Her $28 \times 28$ görüntüyü $d = 784$ özniteliğe düzleştirdiğimizde $h = 256$ gizli birimli ve $q = 10$ çıktılı tek gizli katmanlı bir MLP (:numref:`fig_mdl-mlp-arch`) dört parametre tensörü ayırır:

<!--en:316e64bc-->
![Fashion-MNIST MLP modelimizin mimarisi: $n$ görüntülük bir mini yığın $n \times 784$ boyutuna düzleştirilir, afin bir katman ve ReLU üzerinden $n \times 256$ boyutlu bir $\mathbf{H}$ gizli temsiline eşlenir ve $n \times 10$ boyutlu $\mathbf{O}$ sınıf logitlerine yansıtılır.](../img/mdl-mlp-arch.svg)

<!--en:6ddb187d-->
Softmax regresyonuyla başa baş karşılaştırmamızı kontrollü tutmak için her iki ağırlık matrisini $\mathcal{N}(0, 0.01^2)$ dağılımından, her iki *ek girdiyi* (bias) ise $0$ olarak ilkliyoruz (:numref:`sec_numerical_stability` içinde gizli birimler arasındaki simetriyi kırmak için rastgele ilklemenin neden zorunlu olduğunu ve He ilklemesinin `std=0.01` seçimini nasıl iyileştirdiğini göreceğiz):

<!--en:bb2849d0-->
Ardından pozitif elemanların değişmeden geçmesi ve negatif elemanların sıfır olması için `X` tensörünü `X > 0` Boole maskesiyle çarparak eleman bazlı `relu(X)` aktivasyonunu sıfırdan gerçekleştiriyoruz:

<!--en:4514ddef-->
TensorFlow kayan noktalı bir tensörü Boole tensörüyle çarpmadığından maskeyi önce `X.dtype` türüne dönüştürürüz.

<!--en:bf8bd2d7-->
Daha sonra gizli katmanı her görüntü mini yığınını `(-1, self.num_inputs)` boyutuna düzleştiren ve $\mathbf{H} = \mathrm{relu}(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$ hesabını yapan `hidden(self, X)` metoduna ayırıyoruz; böylece `forward(self, X)` doğrudan (`Classifier.loss` metodunun doğrudan tükettiği) $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$ ham sınıf logitlerini döndürür:

<!--en:c74c4a87-->
### Eğitim Öncesi Kontroller

<!--en:46264d0b-->
Uzun bir eğitim çalıştırması başlatmadan önce *eğitilmemiş* ağdan 8 görüntülük küçük bir kesit geçirmek milisaniyeler içinde üç değişmezi doğrular:

<!--en:2bb1d429-->
1. **Şekiller:** `H` tensörü `(8, 256)` ve `O` tensörü `(8, 10)` şeklindedir.

<!--en:f11edd71-->
2. **Başlangıç kaybı:** Sıfıra yakın ağırlıklar sıfıra yakın logitler ($\hat{y}_j \approx 1/10$) üretir; dolayısıyla başlangıçtaki çapraz entropi kaybı tam $\log 10 \approx 2.303$ yakınında oturur.

<!--en:90efbaf9-->
3. **Etkin ReLU oranı:** Sıfır ek girdi ve simetrik ağırlıklarla gizli ön aktivasyonların kabaca $50\%$ kadarı pozitiftir.

<!--en:70d292d9-->
### Eğitim

<!--en:b7ccf386-->
Şimdi `MLPScratch` modelini $256$ mini yığın büyüklüğü ve $\eta = 0.1$ öğrenme oranıyla (`Trainer` kullanılabilir olduğunda bir GPU kullansın diye `num_gpus=1` vererek) Fashion-MNIST üzerinde $30$ dönem boyunca eğitiyoruz:

<!--en:d52bb9d8-->
## Özlü Gerçekleştirim

<!--en:d76a6124-->
Her çerçevenin `Sequential` kapsayıcısını ve yerleşik doğrusal ile ReLU katmanlarını kullanarak, elle parametre dizileri tanımlamadan birebir aynı mimariyi birkaç satırda ifade edebiliriz (`MLPScratch` ile eşleşmesi için ağırlıkları $\mathcal{N}(0, 0.01^2)$ dağılımından ve ek girdileri $0$ olarak ilkleyerek):

<!--en:ee350d94-->
## Softmax Regresyonu ile Karşılaştırma

<!--en:04762695-->
### Doğruluk

<!--en:607f56cb-->
Hem özlü `MLP` modelini hem de `d2l.SoftmaxRegression` modelini özdeş ayarlar altında $30$ dönem eğitelim; her modelin dönem başına ortalama gerçek çalışma süresini `seconds` içine ve doğrulama doğruluğu yörüngesini `curves` içine kaydedelim:

<!--en:b53d9f1c-->
1'den 30. döneme kadar `curves` içindeki üç doğrulama doğruluğu geçmişinin tamamını çizmek, sıfırdan ve özlü MLP modellerimizi doğrusal softmax temel modeliyle doğrudan karşılaştırır:

<!--en:1fe7fd7f-->
Tek dönemlik doğrulama dalgalanmalarını yumuşatmak için `MLPScratch` modelinin eğitim kümesi doğruluğuyla birlikte her modelin son beş dönem (`acc[-5:]`) üzerindeki ortalama doğrulama doğruluğunu yazdırıyoruz:

<!--en:60933eae-->
Öğrenme eğrilerindeki öğretici iki örüntüye dikkat edin:

<!--en:396b95c1-->
1. **`std=0.01` nedeniyle yavaş ısınma:** 1. dönemde her iki MLP de aslında softmax regresyonunun gerisinde kalır. Hem $\mathbf{W}^{(1)}$ hem de $\mathbf{W}^{(2)}$ matrisleri $0.01$ civarında elemanlarla başladığından, $\mathbf{W}^{(2)}$ büyüyene dek $\mathbf{H}$ gizli aktivasyonları ve $\mathbf{W}^{(1)}$ içine geri yayılan gradyanlar $0.01$ çarpanıyla bastırılır; bu darboğazı :numref:`sec_numerical_stability` içinde He ilklemesiyle ortadan kaldıracağız.

<!--en:7f86d6f6-->
2. **Sınıflandırma hatalarının beşte birini kesme:** 26–30. dönemlere gelindiğinde softmax regresyonu $84\%$ doğrulama doğruluğu ($16\%$ hata oranı) civarında düzlüğe yerleşirken her iki MLP de $\sim 87\%$ doğrulama doğruluğuna ($\sim 13\%$ hata oranı ve $87$–$90\%$ eğitim doğruluğu) ulaşarak softmax regresyonunun hatalarının kabaca $20\%$ kadarını ortadan kaldırır.

<!--en:4ba51b55-->
Geriye hangi hatalar kalır? :numref:`sec_fashion_mnist` içinde dört üst giysinin (tişört, kazak, palto ve gömlek) birbirine benzediğini görmüştük; dolayısıyla doğal şüpheliler bunlardır. Az önce eğittiğimiz iki modelin her biri için doğrulama hatalarını ve bunların kaç tanesinin bir üst giysiyi diğeriyle karıştırdığını sayıyoruz:

<!--en:0be159e8-->
Her iki modelde de tüm hataların yarısından fazlası iki üst giysiyi birbiriyle karıştırır. MLP bu tür hataları softmax regresyonundan daha az yapar ama üst giysiler Fashion-MNIST'in zor kısmı olmayı sürdürür.

<!--en:3b95e448-->
### Öğrenilen Öznitelikler

<!--en:a55c1deb-->
:numref:`sec_softmax_scratch` içinde softmax regresyonunun $\mathbf{W}$ ağırlık matrisinin 10 sütunu tam giysi şablonları gibi davranmak zorundaydı. MLP modelimizin 256 gizli biriminin bunun yerine ne öğrendiğini incelemek için eğitilmiş $\mathbf{W}^{(1)}$ ve $\mathbf{W}^{(2)}$ ağırlık matrislerini NumPy dizileri olarak çıkarıyoruz:

<!--en:8c834513-->
En büyük Öklid ağırlık normuna sahip 10 gizli birimi $28 \times 28$ görüntüler olarak gösteriyor ve her birimi en büyük pozitif giden ağırlığı atadığı giysi sınıfıyla etiketliyoruz:

<!--en:d5a5f120-->
Bu görüntüler tam giysi şablonlarına benzemez. Yüksek normlu her gizli birim görüntünün bazı bölgelerini pozitif (kırmızı), komşu bölgelerini ise negatif (mavi) ağırlıklandırır; dolayısıyla örneğin omuzlar boyunca veya gövdenin yanlarından aşağıya doğru bir bölgedeki parlak piksellerle hemen yanındaki koyu piksellerin oluşturduğu bir **karşıtlığa** yanıt verir. Örüntülerin çoğu yine de giysinin büyük bir kısmına yayıldığından bunları küçük kenar algılayıcılar olarak okumamalıyız. Çıktı katmanı on puanını bu tür $256$ karşıtlığı birleştirerek oluşturur.

<!--en:e9f803dc-->
### Parametreler, Hesaplama ve Süre

<!--en:a6e3d9a8-->
| Model | Parametreler | Çarp-topla / görüntü | Doğrulama doğruluğu (26–30. dönemler) |

<!--en:389a140e-->
| Softmax regresyonu | $7{,}850$ | $7{,}840$ | $\sim 84\%$ |

<!--en:299ffad7-->
| MLP ($h = 256$ ReLU birimi) | $203{,}530$ | $203{,}264$ | $\sim 87\%$ |

<!--en:8ce67db2-->
MLP modelimiz görüntü başına softmax regresyonunun 26 katı çarp-topla işlemi yapsa da dönem başına gerçek çalışma sürelerini karşılaştıralım:

<!--en:143eead1-->
Modern donanımda (özellikle bir GPU'da) her iki model de dönem başına neredeyse aynı gerçek çalışma süresini alır. $h = 256$ genişliğinde çalışma süresine veri yükleme ile Python veya çekirdek başlatma ek yükü hakimdir; bu nedenle yoğun matris aritmetiğindeki 26 katlık artış neredeyse hiçbir gerçek zaman maliyeti eklemez (:exref:`ex_mlp-implementation-width` numaralı alıştırma, matris aritmetiğinin veri yükleme ek yükünü sonunda hangi genişlikte geçtiğini araştırır).

<!--en:30ac03ff-->
## Özet

<!--en:29b0ad35-->
Eğitimi başlatmadan önce küçük bir yığın üzerindeki tek bir ileri geçiş ara ve çıktı tensör şekillerini doğrular, başlangıçtaki çapraz entropi kaybının $\log q \approx 2.30$ yakınında oturduğunu teyit eder ve ReLU gizli birimlerinin kabaca yarısının etkinleştiğini kontrol eder. Fashion-MNIST üzerinde 256 birimli tek bir ReLU gizli katmanı eklemek, neredeyse özdeş dönem başına GPU gerçek çalışma süresinde hata oranını yaklaşık beşte bir azaltarak doğrulama doğruluğunu $\sim 84\%$ düzeyinden $\sim 87\%$ düzeyine yükseltir. Bulanık tam giysi şablonları oluşturmak yerine gizli birimler komşu bölgeleri zıt işaretlerle ağırlıklandıran ve çıktı katmanı boyunca birleşen karşıtlık örüntüleri öğrenir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:9fee2929-->
1. [code] **Aktivasyonsuz bir gizli katman.** `MLPScratch` içindeki `relu` fonksiyonunu birim dönüşümle değiştirin ve ortaya çıkan modeli bu bölümdeki gibi eğitin.
    1. 30 dönem sonraki doğrulama doğruluğunu MLP ve softmax regresyonunun doğruluğuyla karşılaştırın.
    1. Eğitimden sonra $\mathbf{W} = \mathbf{W}^{(1)}\mathbf{W}^{(2)}$ ve $\mathbf{b} = \mathbf{W}^{(2)\top}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}$ ifadelerini hesaplayın ve bir mini yığın üzerinde $\mathbf{X}\mathbf{W} + \mathbf{b}$ hesabının modelin logitlerini yeniden ürettiğini doğrulayın.
    1. :exref:`ex_mlp-linear-networks` numaralı alıştırma, böyle bir ağın ağırlık matrisinin kertesi en fazla gizli genişlik kadar olan afin dönüşümleri tam olarak hesapladığını gösterdi. Bu kısıtlamanın burada neden hiçbir kayba yol açmadığını açıklayın ve Fashion-MNIST üzerinde hangi gizli genişliğin altında modelin temsil edebileceklerini daraltacağını belirtin.

<!--en:e720c305-->
1. [code] **Tek gizli birim.** Gizli katmanının $\mathbf{w}^{(1)} \in \mathbb{R}^{784 \times 1}$ ağırlıklı ve $b^{(1)} \in \mathbb{R}$ ek girdili tek bir ReLU birimi içermesi için `MLPScratch` içinde `num_hiddens=1` ayarlayın. Bu durumda her $\mathbf{x} \in \mathbb{R}^{1 \times 784}$ girdisi $t = \operatorname{ReLU}(\mathbf{x}\mathbf{w}^{(1)} + b^{(1)}) \geq 0$ skalerine indirgenir ve $\mathbf{w}^{(2)} \in \mathbb{R}^{1 \times 10}$ ile $\mathbf{b}^{(2)} \in \mathbb{R}^{10}$ olmak üzere logitler $\mathbf{o} = t\, \mathbf{w}^{(2)} + \mathbf{b}^{(2)}$ biçimini alır.
    1. Her sınıfın en fazla bir $t$ aralığında tahmin edildiğini ve bu aralıkların $t$ ekseni boyunca sırasını $\mathbf{w}^{(2)}$ elemanlarının sabitlediğini gösterin. Modelin sınıflara atadığı girdi uzayı bölgelerini betimleyin ve bunların on Fashion-MNIST sınıfını ayırmak açısından ne anlama geldiğini belirtin.
    1. Bir güncellemeden sonra her eğitim örneği için $\mathbf{x}\mathbf{w}^{(1)} + b^{(1)} < 0$ olduğunu varsayın. O andan itibaren hangi parametreler sıfırdan farklı gradyan alır ve ağ ne tahmin eder? Aynı olay bu bölümün 256 gizli biriminden birinin başına geldiğinde neden çok az zarar verir?
    1. Modeli beş kez eğitin ve her çalıştırma için doğrulama doğruluğu ile `model.hidden` metodunun verdiği $t > 0$ koşulunun sağlandığı doğrulama örnekleri oranını raporlayın. Bu oranın sıfır çıktığı herhangi bir çalıştırmayı (b) şıkkına verdiğiniz yanıtla karşılaştırın.

<!--en:1d66cb42-->
1. [code] **Genişlik.** `MLP` modelini bu bölümdeki gibi 0.1 öğrenme oranında 30 dönem boyunca $h \in \{16, 64, 256, 1024, 4096\}$ gizli genişlikleriyle eğitin ve son doğrulama doğruluğu ile dönem başına süreyi kaydedin.
    1. Her ikisini de logaritmik eksende $h$ genişliğine karşı çizin. Hangi genişliğin ötesinde doğruluk dönemden döneme değişiminden daha fazla iyileşmeyi bırakır?
    1. Çarp-topla işlemleri $h$ ile orantılı büyür. Hiçbir model olmadan yalnızca mini yığınları okuyan eğitim verisi üzerindeki tek bir geçişin süresini ölçün ve bunu süre eğrisinin $h$ ile büyümeyen kısmını açıklamak için kullanın. Donanımınızda hangi genişlikten itibaren aritmetik baskın hale gelir?
    1. Eğitimi 64 ve 1024 genişliklerinde $\{0.03, 0.1, 0.3\}$ öğrenme oranlarıyla tekrarlayın. En iyi öğrenme oranı genişliğe bağlı mıdır?
   :exlabel:`ex_mlp-implementation-width`

<!--en:0df17ad9-->
[Tartışmalar](https://d2l.discourse.group/t/92)

<!--en:3f951718-->
[Tartışmalar](https://d2l.discourse.group/t/93)

<!--en:40276b30-->
[Tartışmalar](https://d2l.discourse.group/t/227)

<!--en:54f2c178-->
[Tartışmalar](https://d2l.discourse.group/t/17985)

<!--en:2f0e5344-->
Fashion-MNIST Üzerinde Çok Katmanlı Algılayıcıları Gerçekleştirme<br>**parametre kaydı · eğitim öncesi kontroller · çerçeve Sequential yapısı · doğruluk ve öğrenilen öznitelikler**

<!--en:7a7ea72c-->
::: {.slide title="Elle Tasarlanmış XOR'dan Öğrenilen Görüntü Özniteliklerine"}

<!--en:4c8c7a7a-->
[Deneysel Soru]{.kicker}

<!--en:0304f462-->
- **Doğrusal temel model:** Softmax regresyonu $784 \times 10 + 10 = 7{,}850$ parametre kullanır ve benzer silüetli üst giysileri karıştırarak $84\%$ doğrulama doğruluğu civarında düzlüğe yerleşir.

<!--en:1bbec3be-->
- **256 birimli ReLU MLP:** $h = 256$ genişliğinde tek bir gizli katman eklemek kapasiteyi $203{,}530$ parametreye ($26\times$ daha büyük) çıkarır ve sınıflandırma hatalarını $\sim 20\%$ azaltır ($\sim 87\%$ doğruluk).

<!--en:636ba8cb-->
- **Dört mühendislik hedefi:** Sıfırdan ve `Sequential` ile gerçekleştirmek, eğitim öncesi değişmezleri doğrulamak, GPU hızını kıyaslamak ve öğrenilen $\mathbf{W}^{(1)}$ süzgeçlerini görselleştirmek.

<!--en:f012420d-->
::: {.slide title="MLP Modelimizin Mimarisi ve Parametre Bütçesi"}

<!--en:6ff7077b-->
[Mimari]{.kicker}

<!--en:9900729a-->
$n$ büyüklüğündeki bir mini yığındaki her $28 \times 28$ görüntüyü $\mathbf{X} \in \mathbb{R}^{n \times 784}$ matrisinin bir satırına düzleştirdiğimizde iki katmanlı MLP modelimiz dört parametre tensörü ayırır:

<!--en:8dc905f6-->
- **Gizli katman ($d = 784 \to h = 256$):** $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}$ ($200{,}704$ ağırlık) ve $\mathbf{b}^{(1)} \in \mathbb{R}^{256}$; tüm parametrelerin $98.7\%$ kadarını barındırır.

<!--en:1f70d77a-->
- **Çıktı katmanı ($h = 256 \to q = 10$):** $\mathbf{W}^{(2)} \in \mathbb{R}^{256 \times 10}$ ($2{,}560$ ağırlık) ve $\mathbf{b}^{(2)} \in \mathbb{R}^{10}$.

<!--en:853981db-->
- **Toplam sayı:** $785 \times 256 + 257 \times 10 = 203{,}530$ eğitilebilir kayan noktalı sayı (`float32` biçiminde $\approx 0.81\textrm{ MB}$).

<!--en:90b8de83-->
::: {.slide title="Ağırlıklar Neden Küçük ve Rastgele Başlamalıdır?"}

<!--en:0d1326f7-->
[İlkleme Değişmezleri]{.kicker}

<!--en:f94f0700-->
- **Simetri kırılması rastgelelik gerektirir:** $\mathbf{W}^{(1)}$ matrisinin tüm sütunları eşit başlasaydı her gizli birim sonsuza dek birebir aynı aktivasyonu hesaplar ve birebir aynı gradyanı alırdı; böylece $256$ birim $1$ birime çökerdi.

<!--en:7d7c4c4d-->
- **Küçük başlangıç ölçeği ($\sigma = 0.01$):** Başlangıç logitlerini $0$ yakınında tutar; böylece softmax düzgün olasılıklara yakın başlar ($\hat{y}_j \approx 1/10$, kayıp $\approx \log 10 \approx 2.303$).

<!--en:48d04bd7-->
- **Yeni rastgele çekilişler:** Katmanların aynı rastgele değerleri tekrarlamaması için her katmanın ağırlıkları kendi ayrı çekilişine ihtiyaç duyar.

<!--en:c8136373-->
::: {.slide title="Parametreleri Sıfırdan Ayırma ve Kaydetme"}

<!--en:c8bf2621-->
[Sıfırdan Gerçekleştirim]{.kicker}

<!--en:161ca92f-->
Her diziyi çerçevenin parametre sınıfına sarmak onu kaydeder; böylece `Trainer` içindeki SGD optimize edicisi dört tensörün tamamını kendiliğinden bulur ve günceller:

<!--en:7ac04429-->
::: {.slide title="Eleman Bazlı ReLU ve İki Satırlık İleri Geçiş"}

<!--en:beb6cc59-->
[İleri Yayılım]{.kicker}

<!--en:7deedf5f-->
- `relu(X)` fonksiyonu `X * (X > 0)` Boole maskelemesiyle gerçekleştirilir ve $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$ ham sınıf logitleri döndürülür.

<!--en:b8c439bb-->
::: {.slide title="Sekiz Görüntü Üzerinde Üç Eğitim Öncesi Tutarlılık Denetimi"}

<!--en:b4dc3bb5-->
[Eğitim Öncesi Doğrulama]{.kicker}

<!--en:d848e9ca-->
Dakikalar sürecek bir eğitim işini başlatmadan önce *eğitilmemiş* ağdan $8$ görüntülük bir kesit geçirmek milisaniyeler içinde üç değişmezi doğrular:

<!--en:94f91575-->
1. **Tensör şekilleri:** `H` tensörü `(8, 256)` ve `O` tensörü `(8, 10)` şeklindedir; devrik ağırlık matrislerini veya eksik `Flatten` çağrılarını anında yakalar.

<!--en:5b7ca693-->
2. **$\log 10 \approx 2.303$ yakınında başlangıç kaybı:** Logitlerin $0$ yakınında başladığını ve çapraz entropi kaybının olasılıklar yerine normalleştirilmemiş logitler aldığını doğrular.

<!--en:b680454d-->
3. **$0.50$ yakınında etkin ReLU oranı:** Sıfır ek girdi ve simetrik Gauss ağırlıklarıyla $0$. adımda tüm gizli $z_{ij}$ ön aktivasyonlarının kabaca yarısı pozitiftir.

<!--en:4112bdfc-->
::: {.slide title="Fashion-MNIST Üzerinde MLPScratch Modelini 30 Dönem Eğitme"}

<!--en:15f39798-->
[Eğitim Eğrisi]{.kicker}

<!--en:f7604670-->
`MLPScratch` modeli $n = 256$ mini yığın büyüklüğü ve $\eta = 0.1$ öğrenme oranıyla $30$ dönem boyunca eğitilir:

<!--en:a081ee93-->
- **Düzgün yakınsama:** Eğitim kaybı $2.30$ değerinden $0.35$ altına kararlı biçimde düşerken eğitim doğruluğu $87\text{--}90\%$ düzeyine tırmanır.

<!--en:8509005b-->
- **Doğrulama düzlüğü:** Ayrılmış veri doğruluğu $\sim 87\%$ düzeyine ulaşır (softmax regresyonundaki $\sim 84\%$ düzeyinden yükselerek); bununla birlikte tek bir dönem birkaç puan aşağı düşebilir.

<!--en:dfe96a73-->
::: {.slide title="Çerçevenin Sequential Katmanlarıyla Özlü Gerçekleştirim"}

<!--en:05952cca-->
[Üst Düzey API]{.kicker}

<!--en:a648cfa2-->
Her çerçevenin `Sequential` kapsayıcısını ve yerleşik doğrusal ile ReLU katmanlarını kullanmak, elle parametre dizileri tanımlamadan birebir aynı mimariyi birkaç satırda ifade eder:

<!--en:e880be00-->
::: {.slide title="Varsayılan Ağırlık İlklemesini Geçersiz Kılma"}

<!--en:bab693bc-->
[Çerçeve Varsayılanları ile Açık İlkleme]{.kicker}

<!--en:e393d77f-->
- **Yerleşik varsayılanlar:** Çerçevenin yoğun katmanı varsayılan olarak girdi yelpazesine göre ölçeklenmiş düzgün veya normal ağırlıklar çeker; burada $\sigma \approx 0.02$–$0.04$ düzeyindedir.

<!--en:753ad2cb-->
- **Kontrollü karşılaştırma:** Açıkça $\mathcal{N}(0, 0.01^2)$ ve sıfır ek girdi ayarlamak, `MLP` modelinin `MLPScratch` ile yörüngesi yörüngesine eşleşmesini sağlar.

<!--en:f23912b5-->
- **Sayısal kararlılığa ön bakış:** Derin ReLU dizilerinde $\sigma = 0.01$ seçimini varyansı koruyan He ilklemesiyle ($\sigma = \sqrt{2/n_{\textrm{in}}}$) değiştireceğiz.

<!--en:a446d072-->
::: {.slide title="Başa Baş Doğruluk: MLP ile Softmax Regresyonu"}

<!--en:343fa0a9-->
[Deneysel Karşılaştırma]{.kicker}

<!--en:d4082825-->
Her iki MLP'yi ve softmax regresyonunu özdeş ayarlarla $30$ dönem eğitme:

<!--en:1bd743af-->
- **$\sigma = 0.01$ kaynaklı 1. dönem gecikmesi:** 1. dönemde her iki MLP de softmax regresyonunun gerisinde kalır (eğitim kaybı $\sim 0.79$ karşısında $\sim 1.04$); çünkü $\mathbf{W}^{(2)}$ büyüyene dek $\mathbf{W}^{(1)}$ içine geri yayılan gradyanlar $\mathbf{W}^{(2)} \sim 0.01$ ile çarpılır.

<!--en:5898dc8a-->
- **30. döneme kadar hataların $20\%$ kadarını kesme:** Her iki MLP de softmax regresyonunun $\sim 84\%$ değerine karşılık $\sim 87\%$ doğrulama doğruluğuna yakınsayarak tüm sınıflandırma hatalarının neredeyse beşte birini ortadan kaldırır.

<!--en:755fdb8f-->
::: {.slide title="Son Beş Dönem Üzerinden Ortalama Doğrulama Doğruluğu"}

<!--en:f2cb0bac-->
[Nicel Özet]{.kicker}

<!--en:8609efb3-->
26–30. dönemler üzerinden doğrulama doğruluğunun ortalamasını almak tek dönemlik SGD dalgalanmalarını yumuşatır ve sıfırdan gerçekleştirimimizle özlü gerçekleştirimimizin eşleştiğini doğrular:

<!--en:d58a836d-->
$60{,}000$ görüntü üzerinde $87\text{--}90\%$ eğitim doğruluğu ve $\sim 87\%$ doğrulama doğruluğuyla $203{,}530$ parametreli MLP modelimiz $30$ dönem sonunda yalnızca birkaç puanlık ılımlı bir genelleme farkı gösterir.

<!--en:ee96356b-->
::: {.slide title="Neredeyse Sıfır Ek GPU Dönem Süresiyle 26× Daha Fazla FLOP"}

<!--en:4a0103de-->
[Sistem Başarımı]{.kicker}

<!--en:d2f9f247-->
Parametre sayılarını, görüntü başına çarp-topla işlemlerini ve dönem başına ölçülen gerçek saniyeleri karşılaştırmak çok önemli bir donanım dersini ortaya koyar:

<!--en:243d187d-->
| Model | Parametreler | Çarp-topla / görüntü | Doğrulama doğruluğu (26–30. dönemler) |

<!--en:681f2ffb-->
| Softmax regresyonu ($784 \to 10$) | $7{,}850$ | $7{,}840$ | $\sim 84\%$ |

<!--en:eabb8e0e-->
| MLP ($784 \to 256 \to 10$) | $203{,}530$ | $203{,}264$ | $\sim 87\%$ |

<!--en:9487d631-->
$26\times$ daha fazla matris aritmetiği bir GPU üzerinde neden neredeyse sıfır ek gerçek zamana mal olur? $h = 256$ genişliğinde mini yığın veri yükleme, Python yinelemesi ve CUDA çekirdek başlatma gecikmesi yürütmeye hakimdir; GPU'nun tensör çekirdekleri $(256 \times 784) \times (784 \times 256)$ matris çarpımını mikrosaniyeler içinde bitirir.

<!--en:34a3772b-->
::: {.slide title="Öğrenilen Öznitelikler: Karşıtlık Örüntüleri"}

<!--en:58de2e79-->
[Birinci Katman Ağırlıklarını Görselleştirme]{.kicker}

<!--en:3c680729-->
Softmax regresyonunda $10$ ağırlık sütunu bulanık tam giysi şablonları gibi davranmak zorundaydı. $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}$ matrisinin en yüksek normlu $10$ sütununu $28 \times 28$ görüntülere yeniden şekillendirmek gizli birimlerin nasıl işbirliği yaptığını ortaya koyar:

<!--en:a12268b7-->
- **Karşıtlık örüntüleri:** Bitişik kırmızı (pozitif/uyarıcı) ve mavi (negatif/baskılayıcı) bölgeler bir birimin örneğin omuzlar boyunca veya gövdenin yanlarında bir yerdeki parlaklıkla hemen yanındaki karanlığa birlikte yanıt vermesini sağlar.

<!--en:4e16e066-->
- **Çıktı katmanında birleşim:** Yüksek normlu pek çok gizli birim birbirine benzeyen dört üst giysiyi (gömlek, tişört, kazak, palto) besler; çıktı katmanı bu tür $256$ karşıtlığı on puanında birleştirir.

<!--en:6ffe8aba-->
::: {.slide title="Kavram Kontrolü: Eğitim Öncesi Tanılama ve Ölçekleme"}

<!--en:ffcb46a8-->
[Kavram Kontrolü]{.kicker}

<!--en:d13d104a-->
MLP gerçekleştirimi ve tanılamasına ilişkin anlayışınızı sınayın:

<!--en:51a93b64-->
1. **Bozuk ilkleme tanılaması:** $8$ görüntü üzerindeki eğitim öncesi kontrolünüzün $2.30$ yerine $14.8$ başlangıç çapraz entropi kaybı ve $0.50$ etkin ReLU oranı raporladığını varsayın. İlk olarak hangi hatadan şüphelenmelisiniz?

<!--en:e2b4ac5e-->
2. **Ölü katman tanılaması:** Başlangıç kaybı $2.30$ olduğu halde tüm yığın boyunca etkin ReLU oranı $0.00$ çıkarsa ne düşünürsünüz?

<!--en:551ab74c-->
3. **$h = 1{,}024$ genişliğine ölçekleme:** Fashion-MNIST üzerinde gizli katmanı $256$'dan $1{,}024$ birime genişletirseniz MLP'de kaç parametre ve görüntü başına kaç çarp-topla işlemi bulunur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:289757b2-->
1. **Başlangıç ağırlık ölçeği $\sigma$ çok büyüktür** (veya $[0, 1]$ kayan noktalı sayıları yerine $[0, 255]$ aralığında ölçeklenmemiş `uint8` pikseller aktarılmıştır) ve gerçek sınıfa sıfıra yakın olasılık atayan dev başlangıç logitleri üretir.

<!--en:643e8e0f-->
2. **Negatif başlangıç ek girdileri** (örneğin $\mathbf{b}^{(1)}$ vektörünün $0$ yerine $-5$ olarak ilklenmesi) her $z_{ij} < 0$ ön aktivasyonunu negatife iter; böylece tüm ReLU birimleri $0$. adımdan itibaren ölü doğar.

<!--en:db4085ec-->
3. **4× ölçeklenme:** $785 \times 1024 + 1025 \times 10 = 814{,}090$ parametre ve $784 \times 1024 + 1024 \times 10 = 813{,}056$ çarp-topla işlemi (256 birimli MLP'nin $4\times$, softmax regresyonunun $\sim 104\times$ katı).

<!--en:ab75e325-->
::: {.slide title="Özet: Çok Katmanlı Algılayıcıları Gerçekleştirme"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:e69a50c4-->
- **Sıfırdan ve özlü API:** $\mathbf{W}^{(k)} \sim \mathcal{N}(0, 0.01^2)$ ve $\mathbf{b}^{(k)} = \mathbf{0}$ kaydetmek gizli birim simetrisini kırar ve `Sequential(Flatten, Linear(256), ReLU, Linear(10))` yapısıyla eşleşir.

<!--en:dbf6d464-->
- **Eğitim öncesi doğrulama:** $8$ görüntü üzerinde `(8, 256)` ve `(8, 10)` şekillerini, $\text{loss} \approx \log 10 \approx 2.303$ kaybını ve $50\%$ etkin ReLU oranını kontrol etmek hataları $<1\textrm{ ms}$ içinde yakalar.

<!--en:3d3977d0-->
- **Hesaplama başarımı ve öznitelikler:** $26\times$ daha fazla FLOP $\sim 1\times$ GPU dönem süresine mal olurken $\mathbf{W}^{(1)}$ içinde öğrenilen karşıtlık örüntüleri doğruluğu $84\%$ düzeyinden $87\%$ düzeyine taşır.
