<!--en:fed8961a-->
# Sınıflandırmada Genelleme

<!--en:903e50a8-->
Fashion-MNIST sınıflandırıcımız $10{,}000$ doğrulama görüntüsü üzerinde yaklaşık $83\%$ doğruluğa ulaştı. Gelecekteki giysiler üzerindeki başarımın bir güvencesi olarak bu sayıya ne ölçüde güvenebiliriz? Önümüzde iki temel engel durur:

<!--en:1f7578d1-->
1. **Sonlu örneklem belirsizliği ve test kümesinin yeniden kullanımı:** $n = 10{,}000$ görüntülük taze bir test kümesi bile yalnızca sonlu bir rastgele örneklemdir; daha da kötüsü gerçek geliştirme sürecinde modelleri karşılaştırırken ve hiperparametreleri ayarlarken aynı değerlendirme bölmesine tekrar tekrar başvururuz.

<!--en:7875c791-->
2. **Ezberlemeye karşı öğrenme:** Her eğitim görüntüsünün birbirinden farklı olduğu yüksek boyutlarda, bir arama tablosu ezberleyicisi her yeni görüntüde rastgele tahmin yürütürken $100\%$ eğitim doğruluğuna ulaşır. Bir ezberleyicinin sıfır eğitim hatası hiçbir şeyi kanıtlamazken *doğrusal* bir sınıflandırıcının düşük eğitim hatası neden düşük anakütle hatasını güvence altına alır?

<!--en:81b11a8a-->
:numref:`sec_generalization_basics` regresyon için aşırı öğrenmeyi ve doğrulama bölmelerini nitel olarak tanıtmıştı; bu bölüm ise sınıflandırma için genellemeyi nicel hale getirir: $n$ boyutlu bir test kümesi için tam ve asimptotik güven aralıkları türetiyor, test kümesinin yeniden kullanımı altında seçim yanlılığı ile uyarlamalı aşırı öğrenmenin puanları nasıl şişirdiğini nicelleştiriyor ve istatistiksel öğrenme kuramından *Vapnik–Chervonenkis (VC) boyutu* ile *düzgün yakınsama* kavramlarını tanıtıyoruz.

<!--en:a222c2a2-->
## Test Kümesi

<!--en:d30250f2-->
### Ampirik Hata ve Anakütle Hatası

<!--en:9610918a-->
$P(X, Y)$ anakütle dağılımından bağımsız ve özdeş dağılımlı bir $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$ test kümesi çekmeden *önce* tek bir $f$ sınıflandırıcısını sabitleyin. Bunun $\mathcal{D}$ üzerindeki *ampirik hatası* ve gerçek *anakütle hatası* şunlardır:

<!--en:b4bbb134-->
$f$ önceden sabitlendiğinden her $\mathbf{1}(f(\mathbf{x}^{(i)}) \neq y^{(i)})$ hata göstergesi, ortalaması $\epsilon(f)$ ve varyansı $\epsilon(f)(1 - \epsilon(f)) \leq 1/4$ olan bağımsız bir $\mathrm{Bernoulli}(\epsilon(f))$ yazı tura atışıdır. Bu nedenle $\epsilon_{\mathcal{D}}(f)$ test hatası yansız bir tahmin edicidir ($\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$) ve standart hatası şöyledir:

<!--en:7c00662d-->
$n = 10{,}000$ test görüntüsü üzerindeki Fashion-MNIST sınıflandırıcımız ($\epsilon(f) \approx 0.17$) için standart hata $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.0038$ ($0.38$ yüzde puanı) olur. $1/\sqrt{n}$ ölçeklenme yasasına dikkat edin: ölçüm belirsizliğimizi yarıya indirmek *dört kat* daha fazla test örneği gerektirir.

<!--en:160e6ce3-->
### Güven Aralıkları ve Hoeffding Eşitsizliği

<!--en:1e53d7f2-->
Standart hatayı $95\%$ güven aralığı $\epsilon_{\mathcal{D}}(f) \pm r$ biçimine dönüştürmek için iki aracımız vardır:

<!--en:a91d8c3b-->
1. **Asimptotik normal aralık (merkezi limit teoremi):** Büyük $n$ değerleri için $\epsilon_{\mathcal{D}}(f)$ yaklaşık olarak normal dağılır ve $\approx 0.95$ olasılıkla $\epsilon(f)$ değerinin $1.96$ standart hata komşuluğuna düşer:
   $$P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \leq 1.96\sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}}\right) \approx 0.95.$$
   $\epsilon \approx 0.17$ ve $n = 10{,}000$ iken $95\%$ normal yarıçapı $1.96 \times 0.0038 \approx 0.007$ ($\pm 0.7$ yüzde puanı) olur; en kötü durumda ($\epsilon = 1/2$) $\leq 0.01$ düzeyinde bir $95\%$ yarıçapını garanti etmek $n \geq (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ örnek gerektirir. MNIST, Fashion-MNIST ve CIFAR-10 veri kümelerinin $10{,}000$ örneklik test kümelerini okumanın yararlı bir yolu budur: doğruluğu yaklaşık bir puanlık aralığa sabitlerler.

<!--en:2a25c91b-->
2. **Sonlu örneklemli Hoeffding aralığı:** $\epsilon(f)$ değeri $0$ noktasına çok yakın olduğunda normal yaklaşıklama ciddi biçimde eksik kapsama yapabildiğinden (küçük bir test kümesi sıfır hata gözlemleyip doğrudan yerine koymalı normal yarıçapı $0$ değerine çökertebilir), *Hoeffding eşitsizliği* :cite:`Hoeffding.1963` yalnızca her hatanın $[0, 1]$ aralığında yer aldığı gerçeğini kullanarak her $n$ ve her dağılım için geçerli tam bir sınır verir (:numref:`sec_mdl-concentration-generalization`):
   $$
   P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \geq t\right) \leq 2\exp\left(-2nt^2\right).
   $$
   :eqlabel:`eq_generalization-classification-hoeffding`
   Sağ tarafı $\delta = 0.05$ değerine eşitlemek $95\%$ Hoeffding yarıçapı $r = \sqrt{\log(2/\delta)/(2n)}$ değerini verir ($r \leq 0.01$ için normal reçetenin yaklaşık iki katı olan $n \geq \log(40)/(2 \times 0.01^2) \approx 18{,}445$ örnek gerektirir: her ikisi de en kötü durum varyansı $1/4$ değerini varsayar, ancak Hoeffding'in üstel kuyruk sınırı her $n$ için geçerlidir ve tam normal kantilden daha gevşektir).

<!--en:24b3b403-->
İki sınıflandırıcı (biri $\epsilon = 0.17$, diğeri $\epsilon = 0.01$ olan) için $n \in [100, 10{,}000]$ boyutları boyunca $10{,}000$ bağımsız test kümesi benzetimi yapalım ve her iki $95\%$ aralığının ampirik kapsama oranını çizelim:

<!--en:67475f41-->
$\epsilon = 0.17$ değerinde doğrudan yerine koymalı normal aralık her $n$ boyutunda $95\%$ kapsamasına yakın kalır; $\epsilon = 0.01$ ve küçük $n$ değerlerinde ise sıfır hatalı test kümeleri ortaya çıktığında normal aralık $\sim 63\%$ kapsamasına düşerken Hoeffding'in ihtiyatlı aralığı her yerde $95\%$ kapsamasını aşar.

<!--en:1494224d-->
## Test Kümesinin Yeniden Kullanımı

<!--en:dfe8084b-->
### Çok Sayıda Sınıflandırıcı Arasından Seçim

<!--en:ac3fb4b5-->
$k$ adet sabit aday sınıflandırıcı $f_1, \ldots, f_k$ modelini *aynı* $\mathcal{D}$ test kümesi üzerinde değerlendirip kazananı raporladığımızda ne olur? $k$ adayın tamamı $\mathcal{D}$ çekilmeden önce sabitlenmiş olsa bile en iyi puanı seçmek, $\mathcal{D}$ üzerinde en şanslı gelen adayı cımbızla çekip alır. :eqref:`eq_generalization-classification-hoeffding` bağıntısına *birleşim sınırını* ($k$ kötü olaydan en az birinin gerçekleşme olasılığı en fazla tekil olasılıklarının toplamıdır) uygulamak şunu verir:

<!--en:16125953-->
Sağ tarafı $\delta$ değerine eşitlemek, $k$ modelin tamamında eşzamanlı $1 - \delta$ doğruluğunun güven yarıçapını $\sqrt{\log(2k/\delta)/(2n)}$ değerine genişlettiğini gösterir. Buradaki $\sqrt{\log k}$ büyümesi oldukça ılımlıdır: $k = 1{,}000$ sabit modeli karşılaştırmak yarıçapı yalnızca logaritmik bir çarpan kadar artırır; yine de tamamen rastgele yazı tura atan $k = 10{,}000$ tahminci (her birinin gerçek doğruluğu $0.50$ iken) $n = 1{,}000$ yazı tura test etiketini puanladığında, en şanslı tahmincinin test doğruluğu $0.5 + \sqrt{\log(k)/(2n)}$ boyunca düzenli olarak tırmanarak $\sim 0.56$ düzeyine ulaşır:

<!--en:80071a3e-->
### Uyarlamalı Aşırı Öğrenme

<!--en:cd305990-->
Yeni adaylar önceki test puanlarına dayanarak *uyarlamalı biçimde* seçildiğinde seçim yanlılığı çok daha tehlikeli hale gelir :cite:`Dwork.Feldman.Hardt.ea.2015`. Test geri bildirimi model tasarımını yönlendirmeye başladığı anda sınıflandırıcılar artık $\mathcal{D}$ kümesinden bağımsız değildir ve birleşim sınırı :eqref:`eq_generalization-classification-union` tamamen çöker. :citet:`Blum.Hardt.2015` çalışmasını izleyerek yukarıdaki ilk $1{,}000$ rastgele yazı tura tahmincisini alıp yalnızca test kümesinde şans eseri $0.50$ üzerinde puan alanları seçtiğimizde ve her test örneğinde bunların çoğunluk oyunu aldığımızda ne olduğuna bakın:

<!--en:b29a84a8-->
Tekil hiçbir test etiketini görmeden, yalnızca $1{,}000$ skaler doğruluk sorgusu kullanarak saf yazı tura atıcılarının çoğunluk oyu herhangi bir yeni veri üzerinde hâlâ $50\%$ anakütle doğruluğuna sahipken $\sim 70\%$ test doğruluğuna sıçrar. (Hatta $O(n)$ sorgu her test etiketini yeniden oluşturabilir; bkz. Alıştırma :exref:`ex_generalization-classification-leaking-test-set`.) Hiperparametre ayarlaması ve mimari arayışının bir doğrulama bölmesine ait olmasının (Alıştırma :exref:`ex_generalization-classification-validation-split`) ve test kümesinin tek seferlik son değerlendirmeye bırakılmasının nedeni tam olarak budur.

<!--en:a894358c-->
On yıllık yeniden kullanım standart karşılaştırma ölçütlerine ne kadar zarar verdi? :citet:`Recht.Roelofs.Schmidt.ea.2019` CIFAR-10 ve ImageNet için taze test kümeleri topladığında doğruluklar $3$ ile $15$ puan arasında düştü, ancak modellerin sıralaması neredeyse hiç değişmedi. Yukarıdaki en kötü durum mümkündür, ancak olağan model geliştirme süreci bu test kümelerine kuramın izin verdiğinden çok daha az aşırı öğrenme yapmıştı. Düşüşün kendisi ise :numref:`sec_environment-and-distribution-shift` konusu olan veri dağılımındaki küçük bir değişimle daha iyi açıklanır.

<!--en:ac5d0d9e-->
## İstatistiksel Öğrenme Kuramı

<!--en:f8c39c74-->
### Düzgün Yakınsama

<!--en:10f0f195-->
$n$ boyutlu bir $\mathcal{S}$ eğitim kümesi üzerinde eğitim hatası $\epsilon_{\mathcal{S}}(f)$ en aza indirilerek bir $\mathcal{F}$ hipotez sınıfından seçilen $f_{\mathcal{S}}$ sınıflandırıcısının anakütleye genelleyeceğini *önsel olarak* nasıl garanti edebiliriz? Öğrenici $\mathcal{S}$ kümesini inceledikten sonra $f_{\mathcal{S}} \in \mathcal{F}$ seçtiğinden, eğitim hatasının *her $f \in \mathcal{F}$ için eşzamanlı olarak* anakütle hatasına yakın kalmasına ihtiyaç duyarız (*düzgün yakınsama*). $\mathcal{F}$ sonluysa ($|\mathcal{F}| < \infty$), $\mathcal{S}$ üzerindeki tüm $k = |\mathcal{F}|$ hipotez boyunca :eqref:`eq_generalization-classification-union` birleşim sınırını uygulamak en az $1 - \delta$ olasılıkla şunu verir:

<!--en:6fc7ac3c-->
### VC Boyutu ve VC Sınırı

<!--en:c98e15eb-->
$\mathbb{R}^d$ üzerindeki doğrusal yarı uzaylar $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ gibi sürekli parametre aileleri için $|\mathcal{F}| = \infty$ olduğundan :eqref:`eq_generalization-classification-finite` boş hale gelir. Bununla birlikte :citet:`Vapnik.Chervonenkis.1971`, herhangi bir sonlu $n$ nokta kümesi üzerinde birebir aynı ikili $\pm 1$ etiketlemesini üreten iki sınıflandırıcının $\mathcal{S}$ üzerinde ayırt edilemez olduğunu gözlemledi. $\mathcal{F}$ içindeki fonksiyonlar $m$ noktadan oluşan bir kümenin olası $2^m$ ikili etiketlemesinin tamamını üretebiliyorsa $\mathcal{F}$ bu $m$ nokta kümesini *parçalar* deriz. *Vapnik–Chervonenkis (VC) boyutu* $v = \mathrm{VC}(\mathcal{F})$, $\mathcal{F}$ sınıfının parçalayabildiği en büyük nokta kümesinin boyutudur:

<!--en:05281bbc-->
- **Düzlemdeki ($\mathbb{R}^2$) doğruların VC boyutu $3$ değerindedir (:numref:`fig_mdl-clf-shattering`):** Doğrusal olmayan herhangi üç nokta düz bir doğruyla $2^3 = 8$ biçimin tamamında parçalanabilirken, $\mathbb{R}^2$ içindeki hiçbir dört nokta asla parçalanamaz (dışbükey bir dörtgenin karşılıklı köşelerini ayırmak kesişen köşegenler gerektirir ve bir üçgenin üç köşesini içeren bir yarı düzlem onun içindeki her noktayı kendiliğinden içerir).

<!--en:1e20371c-->
- **$\mathbb{R}^d$ içindeki doğrusal yarı uzayların VC boyutu $d + 1$ değerindedir (Alıştırma :exref:`ex_generalization-classification-linear-vc`):** Orijini ve $d$ standart taban vektörünü parçalarlar ve Radon teoremi uyarınca $\mathbb{R}^d$ içindeki hiçbir $d + 2$ nokta parçalanamaz.

<!--en:92f4365d-->
- **Kısıtsız arama tablosu ezberleyicilerinde $v = \infty$ olur:** Birbirinden farklı noktalardan oluşan her sonlu kümeyi parçalarlar.

<!--en:0afc182b-->
![$\mathbb{R}^2$ içindeki doğrular doğrusal olmayan üç noktayı parçalar (sol, $2^3 = 8$ etiketlemenin tamamı), ancak hiçbir dört noktayı parçalayamaz (orta ve sağ panel).](../img/mdl-clf-shattering.svg)

<!--en:28f11a0e-->
*Sauer lemması* uyarınca $n \geq v$ olduğunda, VC boyutu $v$ olan bir sınıfın $n$ nokta üzerinde doğurabileceği farklı etiketlemelerin sayısı $2^n$ yerine yalnızca polinom olarak, en fazla $(en/v)^v$ kadar büyür. Bu etiketlemeler üzerinde bakışımlaştırılmış bir birleşim sınırı çalıştırmak (:numref:`sec_mdl-generalization-bounds`) *VC sınırını* verir: mutlak bir $c$ sabiti için $\mathcal{S}$ eğitim çekimi üzerinden en az $1 - \delta$ olasılıkla,

<!--en:f34cb051-->
Bu teorem kavramsal bulmacamızı yanıtlar: $\mathbb{R}^d$ içindeki doğrusal sınıflandırıcılar VC boyutu $v = d + 1$ olarak sonlu olduğundan, $n \gg d$ iken eğitim hatasını düşürmek *herhangi* bir $P$ dağılımı için düşük anakütle hatasını garanti eder; buna karşılık sonsuz VC boyutlu bir ezberleyici hiçbir sınırdan yararlanamaz. Aynı zamanda en kötü durum düzgün yakınsama sınırları çekişmeli dağılımlar için bile geçerli olmak zorunda olduğundan, :eqref:`eq_generalization-classification-vc` doğal görüntüler üzerinde sayısal olarak gevşektir (tek bir bire-karşı-diğerleri yarı uzayı için $c$ sabitinden önce bile $\sqrt{785 / 60{,}000} \approx 0.11$ olup on sınıfın birlikte kapasitesi daha da büyüktür; oysa Fashion-MNIST üzerindeki ampirik eğitim–test farkımız $0.01$ düzeyindedir) ve rastgele etiketleri ezberleyebilen aşırı parametreli derin sinir ağları için boş ($v \geq n$) hale gelir :cite:`zhang2021understanding`. Keskin ampirik ölçüm için ayrılmış test kümelerine dayanırken bu bulmacaya :numref:`sec_generalization_deep` içinde geri döneceğiz.

<!--en:30ac03ff-->
## Özet

<!--en:21da077a-->
$n$ örnekten oluşan dokunulmamış bir test kümesi üzerinde sabit bir sınıflandırıcının ampirik hatası $\epsilon_{\mathcal{D}}(f)$ için standart hata $\sqrt{\epsilon(1-\epsilon)/n} \leq 0.5/\sqrt{n}$ olur; bu nedenle $95\%$ güven düzeyinde doğruluğu bir yüzde puanı içine sabitlemek normal yaklaşıklama altında yaklaşık $10{,}000$, Hoeffding sonlu örneklem sınırı altında ise $18{,}500$ test örneği gerektirir. $k$ adet sabit model arasından seçim yapmak için aynı test kümesini yeniden kullanmak bu belirsizliği $\sqrt{\log(2k/\delta)/(2n)}$ biçiminde yavaşça genişletirken, geçmiş test puanlarıyla yönlendirilen uyarlamalı tasarım çok daha az sorguda bir test kümesine aşırı öğrenebilir. Yalnızca eğitim hatasından yola çıkarak genellemeyi sınırlamak için istatistiksel öğrenme kuramı, hipotez sınıfı kapasitesini sınıfın parçalayabildiği en büyük nokta kümesi olan VC boyutu $v$ ile ölçer ($\mathbb{R}^d$ içindeki doğrusal yarı uzaylar için $v = d + 1$) ve aşırı parametreli derin ağlar için boş kalırken doğrusal modellerin büyük veri kümelerini neden ezberleyemediğini açıklayan düzgün bir $O(\sqrt{v/n})$ sınırı verir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:81b67333-->
1. **İki model, tek test kümesi.** Bir makale 10 000 görüntülük bir test kümesi üzerinde model A'nın %91.2 ve model B'nin %91.6 doğruluğa ulaştığını raporluyor.
    1. Her bir doğruluğun standart hatasını ve normal yaklaşıklamanın %95 yarıçapını hesaplayın. İki model bu boyutta iki bağımsız test kümesi üzerinde değerlendirilmiş olsaydı 0.4 puanlık fark anlamlı olur muydu?
    1. Gerçekte her iki model de aynı 10 000 görüntü üzerinde değerlendirilmiştir. Sorunun artık neden iki modelin birbiriyle uyuşmadığı görüntülerle ilgili olduğunu açıklayın ve makale her test görüntüsü için hangi modellerin doğru bildiğini raporlasaydı buna nasıl karar vereceğinizi betimleyin.
    1. Bağımsız olarak değerlendirilen iki model arasındaki 0.4 puanlık farkın yarıçapın dışında kalması için ne kadar büyük bir test kümesi gerekirdi?

<!--en:92a83d64-->
1. **Test kümesinde sıfır hata.** Bir sınıflandırıcı $n$ örneklik bir test kümesinde hiç hata yapmıyor.
    1. $\epsilon(f)$ yerine $\epsilon_\mathcal{D}(f)$ kullanan normal yaklaşıklamanın raporladığı aralığı ve Hoeffding aralığını belirtin.
    1. Anakütle hatası $\epsilon$ olan bir sınıflandırıcının $n$ bağımsız test örneğinde hiç hata yapmama olasılığının $(1 - \epsilon)^n \leq e^{-n\epsilon}$ olduğunu gösterin. Buradan $\epsilon \geq 3/n$ ise hatasız bir test kümesinin 0.05 altında bir olasılıkla gerçekleştiği sonucuna varın ("üç kuralı").
    1. $n = 100$ ve $n = 10{,}000$ için $3/n$ değerini Hoeffding yarıçapıyla karşılaştırın ve aradaki farkı açıklayın.

<!--en:004bc261-->
1. **Test kümesini sızdırma.** Başka biri ikili etiketlere sahip $n$ örneklik bir $\mathcal{D}$ test kümesini elinde tutuyor ve yalnızca girdileri paylaşıyor. Model sınıfı üzerinde hiçbir kısıt olmaksızın istediğiniz herhangi bir $f$ modelini gönderebiliyorsunuz ve yalnızca onun $\epsilon_\mathcal{D}(f)$ test hatasını alıyorsunuz.
    1. Her test etiketini ve dolayısıyla anakütle hatası ne olursa olsun $0$ test hatasına sahip bir modeli geri kazanan bir strateji verin ve kullandığı gönderim sayısını bulun.
    1. Her $\epsilon_\mathcal{D}(f)$ yanıtı $n+1$ değerden birini alır. Bunu kullanarak herhangi bir stratejinin $2^n$ etiketlemenin tamamını ayırt etmek için ihtiyaç duyduğu gönderim sayısına bir alt sınır koyun.
   :exlabel:`ex_generalization-classification-leaking-test-set`

<!--en:a64688b0-->
1. [code] **Fashion-MNIST için doğrulama bölmesi.** Bölüm, modelleri 10 000 test görüntüsü üzerinde seçti. Bunun yerine 60 000 eğitim görüntüsünün 10 000 tanesini doğrulama bölmesi olarak ayırın ve kalan 50 000 görüntü üzerinde softmax regresyonu eğitin.
    1. Doğrulama bölmesindeki doğruluğuna göre $\{0.01, 0.03, 0.1, 0.3, 1\}$ kümesinden öğrenme oranını seçin.
    1. Seçilen modeli test görüntüleri üzerinde bir kez değerlendirin ve test doğruluğunu doğrulama doğruluğuyla karşılaştırın. Aradaki fark 10 000 örnek için hesaplanan %95 aralığının yarıçapı içinde mi?
    1. Seçimden sonra bir kez ölçülen test doğruluğunun seçilen model için neden yansız bir tahmin olduğunu, buna karşılık en iyi doğrulama doğruluğunun neden yansız olmadığını açıklayın.
   :exlabel:`ex_generalization-classification-validation-split`

<!--en:e5b9e697-->
1. **Doğrusal sınıflandırıcıların VC boyutu.** ● $\mathbb{R}^d$ üzerindeki doğrusal sınıflandırıcıları $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top \mathbf{x} + b)$ ele alın.
    1. Bunların $\mathbf{0}, \mathbf{e}_1, \ldots, \mathbf{e}_d$ biçimindeki $d+1$ noktayı parçaladığını gösterin. Keyfi $y_0, y_1, \ldots, y_d \in \{\pm 1\}$ etiketleri verildiğinde bunları üreten $b$ ve $\mathbf{w}$ değerlerini kurun. İpucu: $f(\mathbf{0})$ yalnızca $b$ değerine bağlıdır, bu yüzden önce $b$ seçin.
    1. $\mathbf{x}_1, \ldots, \mathbf{x}_{d+2} \in \mathbb{R}^d$ olsun. Her $\mathbf{x}_i$ vektörünün sonuna 1 eklenmesiyle oluşan $d + 2$ adet $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$ vektörünün doğrusal bağımlı olduğunu, dolayısıyla tamamı sıfır olmayan bazı $a_i$ katsayıları için $\sum_i a_i [\mathbf{x}_i, 1] = \mathbf{0}$ sağlandığını gösterin. $I$, $a_i > 0$ olan indisler kümesi ve $J$ ise $a_i < 0$ olan indisler kümesi olsun. İkisinin de boş olmadığını ve hiçbir doğrusal sınıflandırıcının $I$ içindeki noktaları $+1$ ve $J$ içindekileri $-1$ ile etiketleyemeyeceğini gösterin. İpucu: $\sum_i a_i (\mathbf{w}^\top \mathbf{x}_i + b)$ toplamını iki yoldan hesaplayın.
    1. VC boyutunun $d + 1$ olduğu sonucuna varın ve $\{\mathbf{x}_i : i \in I\}$ ile $\{\mathbf{x}_j : j \in J\}$ kümelerinin dışbükey zarflarının kesiştiğini gösterin.
   :exlabel:`ex_generalization-classification-linear-vc`

<!--en:c95a590c-->
1. **Polinomların VC boyutu.** $p$, $x \in \mathbb{R}$ cinsinden derecesi en fazla beş olan bir polinom olmak üzere $f(x) = \operatorname{sign}(p(x))$ sınıflandırıcılar sınıfının VC boyutu nedir? $\mathbf{x} \in \mathbb{R}^d$ için bu boyut nedir? İpucu: böyle bir sınıflandırıcı $\mathbf{x}$ değişkeninin tekterimlileri üzerinde doğrusal bir sınıflandırıcıdır. Ardından VC sınırının Fashion-MNIST üzerinde beşinci dereceden bir polinom sınıflandırıcının eğitim hatası için ne öngördüğünü ve neden kimsenin böyle bir model eğitmediğini belirtin.

<!--en:a5698e8c-->
[Tartışmalar](https://d2l.discourse.group/t/6829)

<!--en:f9b96ebe-->
Sınıflandırmada Genelleme: Hata Çubukları, Test Yeniden Kullanımı ve VC Kuramı<br>**ampirik hata ve anakütle hatası · CLT ve Hoeffding aralıkları · birleşim sınırı · uyarlamalı aşırı öğrenme · parçalama ve VC boyutu**

<!--en:f58e5766-->
::: {.slide title="Ölçülen ve Gerçek Doğruluk Arasındaki İki Engel"}

<!--en:cf19954c-->
[Genelleme Neden Nicel Kurama İhtiyaç Duyar?]{.kicker}

<!--en:855e2278-->
Fashion-MNIST sınıflandırıcımız $10{,}000$ doğrulama görüntüsünde $\sim 83\%$ ve $60{,}000$ eğitim görüntüsünde $\sim 84\%$ puan aldı. Gelecekteki giysiler üzerinde bu iki sayıya ne ölçüde güvenebiliriz?

<!--en:526f9544-->
- **Sonlu örneklem belirsizliği ve testin yeniden kullanımı:** Dokunulmamış $n = 10{,}000$ görüntülük bir test kümesinin bile istatistiksel hata çubukları vardır ve model seçmek üzere bu bölmeyi tekrar tekrar sorgulamak bu güvenceleri aşındırır.

<!--en:c9bc5577-->
- **Ezberlemeye karşı öğrenme:** Bir arama tablosu ezberleyicisi yeni görüntülerde rastgele tahmin yürütürken $100\%$ eğitim doğruluğuna ($0\%$ hata) ulaşır. Bir ezberleyicinin sıfır hatası hiçbir şeyi kanıtlamazken düşük eğitim hatası neden *doğrusal* bir modeli güvence altına alır?

<!--en:139e5e2a-->
::: {.slide title="Sabit Bir Sınıflandırıcının Ampirik Hatası ve Anakütle Hatası"}

<!--en:41523816-->
[Binom Ortalaması Olarak Test Hatası]{.kicker}

<!--en:4b317773-->
Bağımsız ve özdeş dağılımlı bir $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim P(X, Y)$ test kümesi çekmeden **önce** tek bir $f$ sınıflandırıcısını sabitleyin:

<!--en:b8b8637e-->
- **Yansız Bernoulli ortalaması:** Her gösterge $\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$ ortalamasına ve şu standart hataya sahip bağımsız bir $\mathrm{Bernoulli}(\epsilon(f))$ denemesidir:
  $$\mathrm{SE}\big(\epsilon_{\mathcal{D}}(f)\big) = \sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}} \le \frac{0.5}{\sqrt{n}}$$

<!--en:f2557567-->
- **Karşılaştırma ölçütü ($\epsilon \approx 0.17, n = 10\text{k}$):** $\mathrm{SE} \approx 0.38\%$; bunu yarıya indirmek $4\times$ daha fazla test verisi gerektirir.

<!--en:86d1d0d4-->
::: {.slide title="Merkezi Limit Teoremi ile Asimptotik %95 Aralıkları"}

<!--en:63957883-->
[n = 10 000 Test Örneğinin Ölçtüğü Büyüklük]{.kicker}

<!--en:d2ce999e-->
Merkezi Limit Teoremi uyarınca $\epsilon_{\mathcal{D}}(f)$, $\approx 0.95$ olasılıkla $\epsilon(f)$ değerinin $1.96$ standart hata komşuluğunda yer alır:

<!--en:a729746a-->
- **Fashion-MNIST yarıçapı ($\epsilon = 0.17, n = 10\text{k}$):** $r_{\text{normal}} = 1.96 \times 0.0038 \approx \pm 0.7\%$.

<!--en:952fbd7f-->
- **$n = 10{,}000$ değerini okuma:** En kötü durumda ($\epsilon = 1/2$) $\le \pm 1\%$ yarıçapı $n \ge (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ test görüntüsü gerektirir; dolayısıyla MNIST, Fashion-MNIST ve CIFAR-10 veri kümelerinin $10{,}000$ görüntülük test kümeleri doğruluğu yaklaşık bir puanlık aralığa sabitler.

<!--en:6a035b84-->
::: {.slide title="Hoeffding Eşitsizliği ile Sonlu Örneklem Güvenceleri"}

<!--en:65acd850-->
[Dağılımdan Bağımsız Yoğunlaşma]{.kicker}

<!--en:b0400748-->
Küçük bir test kümesinde $\epsilon_{\mathcal{D}}(f) = 0$ olduğunda doğrudan yerine koymalı normal yarıçap $0$ değerine çöker. **Hoeffding eşitsizliği** her $n$ ve $\epsilon(f) \in [0, 1]$ için tam bir sonlu örneklem sınırı verir:

<!--en:18299ba2-->
- **Tam $(1 - \delta)$ güven yarıçapı:**
  $$r_{\text{Hoeffding}} = \sqrt{\frac{\log(2/\delta)}{2n}}$$

<!--en:fe60825b-->
- **Sonlu örneklem güvencesinin maliyeti:** $95\%$ güven düzeyinde ($\delta = 0.05$) ve $r \le 0.01$ için Hoeffding $n \ge 18{,}445$ gerektirir (normal örneklem boyutu $9{,}604$ değerinin $\approx 2\times$ katı; her ikisi de $1/4$ varyansını varsayar, ancak üstel kuyruk sınırı normal kantilden daha gevşektir).

<!--en:0ba3bbef-->
::: {.slide title="Ampirik Kapsama: Normal ve Hoeffding Aralıkları"}

<!--en:85cf3902-->
[Test Kümesi Boyutları Boyunca Monte Carlo Benzetimi]{.kicker}

<!--en:9aa86c3a-->
$\epsilon = 0.17$ ve $\epsilon = 0.01$ için her $n \in [100, 10{,}000]$ boyutunda $10{,}000$ bağımsız test kümesi benzetimi yapmak gerçek $95\%$ aralık kapsamasını karşılaştırır:

<!--en:40aea809-->
- **Orta düzeyde hata ($\epsilon = 0.17$, mavi eğri):** Doğrudan yerine koymalı normal aralık (düz çizgi) her $n$ boyutunda $95\%$ kapsamasına yakın kalırken Hoeffding (kesikli çizgi) ihtiyatlıdır ($99.9\%$ üzerinde kapsama).

<!--en:9af34a50-->
- **Sıfıra yakın hata ($\epsilon = 0.01$, turuncu eğri):** $n \le 200$ için test kümelerinin $\sim 13\%\text{--}37\%$ kadarı sıfır hata gözlemler ($\epsilon_{\mathcal{D}} = 0$) ve doğrudan yerine koymalı normal aralığın $\sim 63\%$ düzeyine kadar eksik kapsama yapmasına yol açar.

<!--en:52ec2579-->
- **Hoeffding her yerde geçerlidir:** Her zaman $0.95$ noktalı çizgisinin üzerinde kalır.

<!--en:8c575b0b-->
::: {.slide title="Sabit k Sınıflandırıcının Karşılaştırılması: Birleşim Sınırı"}

<!--en:0f8b499a-->
[Ortak Test Kümesinde Seçim Yanlılığı]{.kicker}

<!--en:1db6ed10-->
$k$ adet sabit $f_1, \ldots, f_k$ modelini *aynı* $\mathcal{D}$ test kümesi üzerinde değerlendirmek başarısızlık olasılığını en fazla $k$ ile çarpar (Boole **birleşim sınırı**):

<!--en:f3ceab64-->
Sağ tarafı $\delta$ değerine eşitlemek eşzamanlı güven yarıçapını verir:

<!--en:5c827fce-->
- **Ilımlı $\sqrt{\log k}$ büyümesi:** $n = 10{,}000, \delta = 0.05$ düzeyinde yarıçap $1.36\%$ ($k = 1$) değerinden $2.30\%$ ($k = 10^3$) ve $2.96\%$ ($k = 10^6$) değerlerine yumuşak biçimde büyür.

<!--en:22651b46-->
::: {.slide title="Seçim Yanlılığı k Yazı Tura Tahmincisinin En İyisini Nasıl Şişirir?"}

<!--en:ad84eaa1-->
[En Şanslı Modeli Cımbızla Seçme]{.kicker}

<!--en:14cadb7c-->
$k$ modelin tamamı $\mathcal{D}$ incelenmeden önce sabitlenmiş olsa bile $\max_{1 \le j \le k} \text{acc}_{\mathcal{D}}(f_j)$ değerini raporlamak en şanslı çekimi seçer:

<!--en:00596e8b-->
- **Deney ($n = 1{,}000$ etiket, $k = 10{,}000$ rastgele tahminci):** Her bir sınıflandırıcı bağımsız adil bir madeni para atar (gerçek anakütle doğruluğu $= 0.50$).

<!--en:097e731a-->
- **Logaritmik şişme:** İlk $k$ rastgele tahminci arasındaki en iyi test puanı $0.5 + \sqrt{\frac{\log k}{2n}}$ boyunca düzenli biçimde tırmanarak öğrenilen sıfır gerçek sinyalle $k = 10{,}000$ noktasında **$\approx 0.56$** değerine ulaşır.

<!--en:2cfadfe8-->
::: {.slide title="Uyarlamalı Aşırı Öğrenme Birleşim Sınırını Bozar"}

<!--en:d3c98ad0-->
[Geçmiş Test Puanları Yeni Modelleri Yönlendirdiğinde]{.kicker}

<!--en:288dfc5c-->
Mühendisler bir sonraki modeli tasarlamak için test kümesi geri bildirimini kullandığında (*uyarlamalı yeniden kullanım*), aşırı öğrenme $\sqrt{\log k}$ sınırını kırar:

<!--en:5c87aca6-->
- **$1{,}000$ sorguda $50\%$ düzeyinden $\sim 70\%$ düzeyine:** Test kümesinde $> 0.50$ puan alan yazı tura atıcılarının çoğunluk oyu, taze veride $50\%$ düzeyinde kalırken **$\sim 70\%$ test doğruluğuna** ulaşır.

<!--en:e683c45c-->
- **Üçlü bölme disiplini:** `train` üzerinde eğitin, `val` üzerinde seçin ve `test` bölmesine **bir kez** dokunun.

<!--en:31371f15-->
::: {.slide title="Bir Hipotez Sınıfı Üzerinde Düzgün Yakınsama"}

<!--en:4f546895-->
[İstatistiksel Öğrenme Kuramı]{.kicker}

<!--en:d1b8d511-->
Eğitilen $f_{\mathcal{S}} \in \mathcal{F}$ modeli $\mathcal{S}$ eğitim kümesine bağlı olduğundan, $\epsilon(f_{\mathcal{S}})$ değerini güvence altına almak *tüm* $f \in \mathcal{F}$ boyunca en kötü durum farkını eşzamanlı olarak sınırlamayı gerektirir (**düzgün yakınsama**):

<!--en:2534a8c8-->
- **Sonlu hipotez sınıfları ($|\mathcal{F}| < \infty$):** $k = |\mathcal{F}|$ üzerinden birleşim sınırı uyarınca tüm $f \in \mathcal{F}$ için $\ge 1 - \delta$ olasılıkla:
  $$\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + \sqrt{\frac{\log(2|\mathcal{F}|/\delta)}{2n}}$$

<!--en:411af2f0-->
::: {.slide title="Sonsuz Fonksiyon Sınıflarından Sonlu Etiketlemelere"}

<!--en:c0868215-->
[Ezberleyiciler Neden Başarısız Olur ve Doğrusal Modeller Geneller?]{.kicker}

<!--en:f0fc2a88-->
Peki $\mathbb{R}^d$ üzerindeki sürekli doğrusal yarı uzaylar $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ gibi $|\mathcal{F}| = \infty$ olduğunda ne olur?

<!--en:e164f8eb-->
- **$n$ nokta üzerinde sonlu ikiye bölmeler:** Herhangi bir $n$ adet $\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}$ noktası üzerinde en fazla $2^n$ ikili $\pm 1$ etiketlemesi vardır (Vapnik ve Chervonenkis, 1971).

<!--en:769d64d2-->
- **Parçalama ve VC boyutu:** $\mathcal{F}$ bir $m$ nokta kümesi üzerindeki $2^m$ ikili etiketlemenin tamamını üretebiliyorsa bu noktaları **parçalar**; **VC boyutu** $v = \mathrm{VC}(\mathcal{F})$, $\mathcal{F}$ sınıfının parçalayabildiği en büyük $m$ değeridir (kısıtsız ezberleyiciler için $v = \infty$).

<!--en:9d0a6625-->
::: {.slide title="Düzlemde Parçalama: Doğruların VC Boyutu 3'tür"}

<!--en:0899425e-->
[VC Boyutu İçin Geometrik Sezgi]{.kicker}

<!--en:efcd8496-->
$\mathbb{R}^2$ içindeki yönlü doğrusal yarı düzlemleri $f(\mathbf{x}) = \operatorname{sign}(w_1 x_1 + w_2 x_2 + b)$ ele alın:

<!--en:96638d54-->
- **$\mathrm{VC} \ge 3$ (sol):** $\mathbb{R}^2$ içinde doğrusal olmayan herhangi $3$ nokta düz bir doğruyla $2^3 = 8$ biçimin tamamında bölünebilir.

<!--en:96f2fe70-->
- **$\mathrm{VC} < 4$ (orta ve sağ panel):** $\mathbb{R}^2$ içindeki *hiçbir* $4$ nokta kümesi parçalanamaz. $4$ nokta dışbükey bir dörtgen oluşturuyorsa (orta panel) düz bir doğru karşılıklı köşegen köşeleri (`+` ile `-`) ayıramaz; bir nokta diğer üçünün üçgeni içinde kalıyorsa (sağ) üç köşeyi içeren her yarı düzlem iç noktayı da içerir. Dolayısıyla $\mathrm{VC} = 3$ olur.

<!--en:3e944268-->
::: {.slide title="Doğrusal Sınıflandırıcıların d Boyutta VC Boyutu"}

<!--en:0e00b297-->
[Parametreleri Körlemesine Saymadan Kapasite]{.kicker}

<!--en:8dab4b63-->
$\mathbb{R}^d$ içindeki doğrusal yarı uzayların $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ tam VC boyutu şöyledir:

<!--en:27298152-->
- **Alt sınır ($v \ge d + 1$):** Orijin $\mathbf{0}$ ve $d$ standart taban vektörü $\mathbf{e}_1, \ldots, \mathbf{e}_d$ birbirinden bağımsız olarak parçalanır.

<!--en:f6458173-->
- **Üst sınır ($v \le d + 1$, Radon teoremi):** Yükseltilmiş herhangi $d + 2$ adet $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$ noktası doğrusal bağımlıdır ve dışbükey zarfları kesişen, hiçbir hiperdüzlemle ayrılamayan iki alt kümeye bölünür.

<!--en:60dfb2eb-->
- **VC $\neq$ parametre sayısı:** $f_\omega(x) = \operatorname{sign}(\sin(\omega x))$ fonksiyonunun yalnızca $1$ parametresi vardır ancak $v = \infty$ olur.

<!--en:40cd4c21-->
::: {.slide title="Sauer Lemması ve VC Genelleme Sınırı"}

<!--en:5b4a6d22-->
[İkiye Bölmelerin Polinom Büyümesi]{.kicker}

<!--en:88c0594a-->
Sonlu VC boyutu $v < \infty$ neden düzgün yakınsamayı garanti eder?

<!--en:a0bc6be6-->
- **Sauer–Shelah lemması:** $n \ge v$ için $\mathcal{F}$ sınıfının *herhangi* $n$ nokta üzerinde doğurabileceği farklı ikili etiketlemelerin sayısı $2^n$ yerine $\sum_{i=0}^v \binom{n}{i} \le (en/v)^v = O(n^v)$ ile sınırlıdır.

<!--en:e05cb2f2-->
- **VC genelleme sınırı:** $\ge 1 - \delta$ olasılıkla, **her** $f \in \mathcal{F}$ için eşzamanlı olarak:
  $$\epsilon(f) \;\le\; \epsilon_{\mathcal{S}}(f) + c\sqrt{\frac{v + \log(1/\delta)}{n}}$$

<!--en:0123cd33-->
::: {.slide title="Derin Öğrenmede VC Kuramının Güçlü Yönleri ve Sınırları"}

<!--en:0d5e7de8-->
[Dağılımdan Bağımsız Gevşek Sınırlar ve Ayrılmış Değerlendirme]{.kicker}

<!--en:4466992c-->
VC sınırı bize Fashion-MNIST ve derin ağlar hakkında ne söyler?

<!--en:0b9cc0d1-->
- **Doğrusal modeller neden ezberleyemez ($n \gg d$):** $d = 784, v = 785, n = 60{,}000$ olan tek bir yarı uzay için $\sqrt{v/n} \approx 0.114$ değeri, $c$ sabitine kadar *herhangi* bir dağılım altında farkı sınırlar (gözlemlenen fark çok daha sıkıdır, $\sim 0.01$).

<!--en:f1d76ac9-->
- **Derin ağlar için boş çıkması:** Aşırı parametreli ağlar $n$ nokta üzerindeki rastgele etiketlere uyum sağlayabilir ($v \ge n, \sqrt{v/n} \ge 1$); bu nedenle derin öğrenmede keskin güvenceler **eğitim sonrasında** dokunulmamış ayrılmış bir test kümesinden gelir ($n = 10{,}000$ için $\pm 0.7\%$).

<!--en:9b37182e-->
::: {.slide title="Kavram Kontrolü: Örneklem Boyutu, Sıfır Hata ve VC Kuramı"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:b86a3cbe-->
Üç problem üzerinde test kümesi istatistiklerine ve VC kuramına hâkimiyetinizi sınayın:

<!--en:f5a9eb3d-->
1. **Güven yarıçapını yarıya indirme:** En kötü durumda ($\epsilon = 1/2$) en fazla $\pm 0.5$ yüzde puanlık ($t = 0.005$) bir $95\%$ güven yarıçapını garanti etmek için normal yaklaşıklama ile Hoeffding eşitsizliği altında kaç adet $n$ test örneği gerekir?

<!--en:2c94a961-->
2. **Sıfır test hatası için "üç kuralı" (Alıştırma 2):** Bir sınıflandırıcı $n = 100$ örneklik bir test kümesinde **$0$ hata** yaparsa doğrudan yerine koymalı normal aralık $0 \pm 0$ neden yanıltıcıdır ve hangi anakütle hatası $\epsilon$ için $(1 - \epsilon)^n \le e^{-n\epsilon} \le 0.05$ sağlanır?

<!--en:26cba7c6-->
3. **İkinci dereceden karar sınırları:** $\mathbb{R}^2$ düzleminde ikinci dereceden sınıflandırıcıların $f(\mathbf{x}) = \operatorname{sign}(w_0 + w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_1 x_2 + w_5 x_2^2)$ VC boyutu nedir?

<!--en:dedf2694-->
**Yanıtlar:** **(1)** Yarıçapı $0.01$ değerinden $0.005$ değerine yarıya indirmek $n$ sayısını $4$ ile çarpar: normal yaklaşıklama $(1.96 \times 0.5 / 0.005)^2 = 38{,}416$ örnek gerektirirken Hoeffding $\log(40)/(2 \times 0.005^2) \approx 73{,}778$ örnek ister. **(2)** Gözlemlenen hata $0$ olduğunda doğrudan yerine koymalı varyans sıfırlanır; $e^{-n\epsilon} \le 0.05$ $\iff$ $\epsilon \ge \frac{\log 20}{n} \approx \frac{3}{n}$ çözümü **$[0,\; 3/n]$ üç kuralını** verir ($n = 100$ için $[0, 3\%]$; bu aralık Hoeffding'in $\approx 13.6\%$ olan $O(1/\sqrt{n})$ sınırından daha sıkıdır). **(3)** Bu ifade $5$ boyutlu yükseltilmiş öznitelik eşlemesi $\phi(x_1, x_2) = (x_1, x_2, x_1^2, x_1 x_2, x_2^2)$ artı $w_0$ ek girdisi uzayında doğrusal bir yarı uzaydır; dolayısıyla $\mathrm{VC} = 5 + 1 = 6$ olur.

<!--en:f546fe7a-->
::: {.slide title="Özet: Sınıflandırmada Genelleme Güvenceleri"}

<!--en:27de615d-->
[Temel Çıkarımlar]{.kicker}

<!--en:5db3ac71-->
| Rejim / kurulum | Hata sınırı / yarıçap ($95\%$ güven, $\delta = 0.05$) | Ölçeklenme yasası ve uygulama dersi |

<!--en:6139ddee-->
| **Tek sabit model (normal CLT)** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le 1.96\sqrt{\epsilon(1-\epsilon)/n} \le 0.98/\sqrt{n}$ | Fashion-MNIST ($n = 10\text{k}$) üzerinde $\pm 0.7\%$; en kötü durum $\pm 1\%$ için $n \ge 9{,}604$ |

<!--en:fdcdeefb-->
| **Tek sabit model (Hoeffding)** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le \sqrt{\log(2/\delta)/(2n)}$ | Tüm $n, \epsilon \in [0, 1]$ için tamdır; $\pm 1\%$ için $n \ge 18{,}445$ (normal $n$ değerinin $\approx 2\times$ katı) |

<!--en:0df281e3-->
| **$k$ sabit modelin en iyisi (birleşim sınırı)** | $\max_{1\le j\le k}\big|\epsilon_{\mathcal{D}}(f_j) - \epsilon(f_j)\big| \le \sqrt{\log(2k/\delta)/(2n)}$ | $\sqrt{\log k}$ hızıyla yavaş büyür; $10\text{k}$ adil yazı tura tahmincisinin en iyisi $\approx 0.56$ olur |

<!--en:a82b325a-->
| **Uyarlamalı test yeniden kullanımı** | Birleşim sınırını bozar ($O(n)$ sorguda aşırı öğrenebilir) | Süzülmüş $1\text{k}$ tahmincinin çoğunluk oyu $\sim 0.70$ bulur; yalnızca doğrulama bölmesinde ayar yapın |

<!--en:45886bd1-->
| **Sonlu hipotez sınıfı $\mathcal{F}$** | $\sup_{f\in\mathcal{F}}\big|\epsilon_{\mathcal{S}}(f) - \epsilon(f)\big| \le \sqrt{\log(2|\mathcal{F}|/\delta)/(2n)}$ | Eğitilmiş $f_{\mathcal{S}}$ dahil tüm $f \in \mathcal{F}$ boyunca düzgün yakınsama |

<!--en:9308bae3-->
| **VC boyutu $v = \mathrm{VC}(\mathcal{F})$** | $\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + c\sqrt{(v + \log(1/\delta))/n}$ | $\mathbb{R}^d$ içindeki doğrusal sınıflandırıcılar için $v = d + 1$; ezberleyiciler için $v = \infty$; derin ağlarda boş |
