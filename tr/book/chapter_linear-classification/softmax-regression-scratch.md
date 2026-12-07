<!--en:38c9d41c-->
# Softmax Regresyonu Gerçekleştirimi

<!--en:263d3f8d-->
Doğrusal regresyonu :numref:`chap_regression` içinde hem sıfırdan hem de özlü biçimde gerçekleştirdiğimiz gibi, şimdi Fashion-MNIST üzerinde softmax regresyonunu her iki yolla kuruyoruz. Ham tensörlerden başlayarak satır bazlı softmax işlemini, vektörleştirilmiş çapraz entropi kaybını ve yeniden kullanılabilir `Classifier(d2l.Module)` temel sınıfının yanı sıra `SoftmaxRegressionScratch` parametrelerini ($\mathbf{W} \in \mathbb{R}^{784 \times 10}, \mathbf{b} \in \mathbb{R}^{10}$) gerçekleştiriyor, modeli yaklaşık $83\%$ doğrulama doğruluğuna kadar eğitiyor ve doğrusal modelin ne öğrendiğini $10 \times 10$ boyutlu karışıklık matrisi ile $28 \times 28$ boyutlu ağırlık şablonları üzerinden inceliyoruz. Ardından :numref:`sec_softmax_concise` içinde elle yönetilen tensörlerin ve olasılık kırpmanın yerine yerleşik bir doğrusal katman ile doğrudan ham logitlerden hesaplanan kaydırılmış *log-sum-exp* çapraz entropi kaybını koyarak kayan nokta taşmasını ve alt taşmasını tek seferde ortadan kaldırıyoruz.

<!--en:bbc94b68-->
## Softmax İşlemi

<!--en:a55f96a7-->
### Her Satırı Normalleştirme

<!--en:22fbe1e5-->
$n$ örnekten oluşan bir mini yığın için logitler $n \times q$ boyutlu $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ matrisini oluşturur (:numref:`subsec_softmax_vectorization`). Softmax her satırı bağımsız olarak normalleştirir:

<!--en:02183d31-->
Kodda `O` matrisinin üstelini alır, satır toplamlarının `(n, 1)` şeklini koruması için `keepdims=True` ile sütunlar boyunca (`axis=1`) toplar ve yayınlama (broadcasting) yoluyla böleriz:

<!--en:5578b840-->
`softmax` fonksiyonunu iki satır üzerinde hızlıca doğrulayalım: :numref:`sec_softmax` içindeki kedi/tavuk/köpek logitleri $(1.0, 2.2, 0.3)$ ve üç özdeş sıfırdan oluşan bir satır.

<!--en:2156f2af-->
### Taşma

<!--en:eefbb4e0-->
Bu üç satırlık `softmax` formülünü üretim ortamında neden hiçbir zaman kullanmamalısınız? Çünkü 32 bitlik kayan nokta (`float32`) aritmetiğinde sayılar $3.4 \times 10^{38}$ civarında üst sınıra dayanır; dolayısıyla $o > 88.7$ olur olmaz $\exp(o)$ ifadesi `inf` değerine taşar. `softmax` fonksiyonuna $(1000, 0, 0)$ logitlerini verdiğinizde, gerçek olasılık dağılımı makine hassasiyetinde $(1, 0, 0)$ olduğu halde $\infty / \infty$ oranı `NaN` sonucunu üretir.

<!--en:ce8434c9-->
:numref:`sec_softmax` içinde ispatladığımız üzere softmax, bir satırdaki her logitin aynı sabitle kaydırılmasına karşı değişmezdir. Üstel almadan önce satır en büyüğünü $o_{\max} = \max_k o_k$ çıkarmak, her $o_j - o_{\max}$ üssünün $\leq 0$ olmasını (ve en büyüğünün $0$ olmasını) sağlayarak taşmayı olanaksız kılar. Her çerçevenin yerleşik softmax fonksiyonu bu kaydırmayı dahili olarak uygular:

<!--en:6114b4ad-->
Aşağıdaki sıfırdan Fashion-MNIST çalıştırmamızda piksel değerleri $[0, 1]$ aralığında yer alır ve ağırlıklar küçük kalır; bu yüzden eğitim sırasında `softmax` taşmaz. Bununla birlikte tek başına kaydırma işlemi çok negatif logitleri *alt taşmaya* karşı savunmasız bırakır (float32 aritmetiğinde $\exp(-200) = 0.0$ olur ve $\log 0$ ifadesini $-\infty$ değerine çevirir). Aşağıda :numref:`sec_softmax_concise` içinde softmax ile logaritmayı log uzayında birleştirerek her iki tehlikeyi de kalıcı olarak ortadan kaldırıyoruz.

<!--en:0860e30f-->
## Kayıp ve Doğruluk

<!--en:1fa8011d-->
### Logitlerin İki Kullanımı

<!--en:72aa17fc-->
Gradyan inişi düzgün çapraz entropi kaybını optimize ederken, insanlar bir sınıflandırıcıyı en yüksek puanlı sınıfın gerçek $y^{(i)}$ etiketiyle eşleştiği örneklerin oranı olan *doğruluk* ile değerlendirir:

<!--en:c09debcf-->
Her iki ölçüt de bire bir aynı logit vektöründen doğar (:numref:`fig_mdl-clf-loss-accuracy`) ve doğrulama sırasında her ikisini birlikte izlemek şarttır: model birkaç hatada aşırı güvenli hale gelirse doğrulama doğruluğu hâlâ yükselirken doğrulama çapraz entropi kaybı artabilir.

<!--en:0a1e3bf9-->
![Eğitim (üstte) logitleri softmax üzerinden düzgün çapraz entropi kaybına eşler; değerlendirme (aşağıda) ayrık doğruluğu hesaplamak için $\operatorname{argmax}_j o_j$ değerini $y$ etiketiyle karşılaştırır.](../img/mdl-clf-loss-accuracy.svg)

<!--en:396262d2-->
### `Classifier` Sınıfı

<!--en:be52e686-->
Bu çift ölçütlü doğrulama davranışını, kitaptaki tüm sınıflandırma modellerinin temel sınıfı olan `Classifier(d2l.Module)` içine, her doğrulama mini yığınında `validation_step` metodunun hem
`'loss'` hem de
`'acc'` döndürmesiyle başlayarak paketliyoruz:

<!--en:43e91e35-->
Ardından `Classifier` sınıfına `accuracy(self, Y_hat, Y, averaged=True)` metodunu ekliyoruz: bu metot `Y_hat` tensörünü örnek başına bir sınıf puanları satırı olacak biçimde düzleştirir, `axis=1` boyunca `argmax` aracılığıyla tahmin edilen sınıf indeksini bulur, bunu `Y.dtype` veri türüne dönüştürür ve ya ortalamayı ya da örnek bazında float32 eşitlik maskesini `preds == Y` döndürür:

<!--en:a6334316-->
Son olarak her sınıflandırıcının kutudan çıktığı haliyle çalışan bir optimize edici miras alması için `self.lr` öğrenme oranlı yalın mini yığınlı SGD yöntemini `d2l.Module` üzerinde varsayılan `configure_optimizers` metodu olarak kuruyoruz:

<!--en:12b218dc-->
## Model ve Kayıp

<!--en:c720f4d1-->
### Parametreler ve İleri Geçiş

<!--en:d97dc202-->
Her $28 \times 28$ boyutlu Fashion-MNIST görüntüsünü düzleştirmek $q = 10$ sınıf için $d = 784$ girdi özniteliği verir; dolayısıyla `SoftmaxRegressionScratch`, toplam $7{,}850$ parametre olmak üzere $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ ($\mathcal{N}(0, 0.01^2)$ dağılımından ilklenir) ve $\mathbf{b} \in \mathbb{R}^{10}$ ($0$ değerine ilklenir) tensörlerini ayırır. Burada hızlı bir tutarlılık denetimi yapabiliriz: sıfıra yakın başlangıç ağırlıkları sıfıra yakın logitler üretir; bu nedenle eğitilmemiş model düzgün bir tahmine ($\hat{y}_j \approx 0.1$) yakın başlar ve başlangıç çapraz entropi kaybı $-\log(0.1) = \log 10 \approx 2.30$ civarında olur:

<!--en:b15da458-->
`forward(self, X)` içinde mini yığındaki her görüntüyü `d2l.reshape(X, (-1, self.num_inputs))` aracılığıyla `self.num_inputs` ($784$) uzunluklu bir satır vektörüne düzleştiriyor ve $\mathbf{X}\mathbf{W} + \mathbf{b}$ afin logitlerini `softmax` üzerinden geçiriyoruz:

<!--en:1b7fdcec-->
### Çapraz Entropi Kaybı

<!--en:85097c8c-->
:numref:`subsec_softmax-regression-loss-func` içinden hatırlanacağı gibi $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y$ biçimindeydi. One-hot matrisleri bellekte açıkça oluşturup iç çarpım almak yerine, tek bir vektörleştirilmiş indeksleme adımında her $i$ satırı için gerçek sınıf olasılığını $\hat{y}^{(i)}_{y^{(i)}}$ çekip alıyoruz:

<!--en:a7aa456e-->
TensorFlow bu değerleri `tf.gather(y_hat, y, batch_dims=1)` çağrısıyla toplar.

<!--en:04c0a6ba-->
Bu işlem ilk örnek için 0.1, ikinci örnek için 0.5 değerini seçer. Bunu `cross_entropy` içine sararak mini yığın genelinde negatif logaritmaların ortalamasını alıyoruz. Logaritma almadan önce $10^{-12}$ alt sınırına savunmacı bir kırpma uygulanır: bu kırpma alt taşmayla sıfırlanan bir olasılığın $-\infty$ değerine dönüşmesini engelleyip örnek başına kaybı $27.6$ düzeyinde sınırlar; ancak kırpma devreye girdiği her noktada gradyanı da sıfırlar. Bu bölümün ilerleyen kısmında (:numref:`sec_softmax_concise`) bu geçici önlemi doğrudan logitlerden hesaplanan birleşik bir kayıpla değiştiriyoruz.

<!--en:7f00ae20-->
Bu hesaplama $-\log 0.1 \approx 2.30$ ile $-\log 0.5 \approx 0.69$ değerlerinin ortalamasını, yani yaklaşık 1.50 sonucunu verir. Bunu modelin `loss` metodu olarak bağlayalım:

<!--en:e1f67b84-->
## Eğitim ve Değerlendirme

<!--en:cd477beb-->
### Eğitim Çalıştırması

<!--en:d339a89c-->
`SoftmaxRegressionScratch` modelini Fashion-MNIST üzerinde $256$ mini yığın büyüklüğü ve $\eta = 0.1$ öğrenme oranıyla $10$ dönem boyunca eğitelim:

<!--en:a99437e8-->
Eğitilmiş bir modeli istediğimiz her an tüm bir veri kümesi ayrımı üzerinde puanlamak için `d2l.Trainer` sınıfına, `self.val_dataloader` özniteliğini doğrulama veya eğitim yükleyicisine bağlayıp `self.validate()` çalıştıran bir `evaluate(self, model, data, train=False)` yardımcısı ekliyoruz:

<!--en:aa8e4c77-->
10 000 doğrulama görüntüsünün tamamı üzerinden ortalaması alındığında bu ölçütler, `trainer.history['val_loss'][-1]` ve `trainer.history['val_acc'][-1]` içinde kaydedilen son noktalarla eşleşir.

<!--en:8220a90c-->
Sınıflandırıcımız doğrulama görüntülerinin yaklaşık $83\%$ kadarını doğru tahmin eder; `train=True` argümanını geçirmek bire bir aynı ağırlıkları tüm $60{,}000$ eğitim görüntüsü üzerinde değerlendirir:

<!--en:4e93e02e-->
10 dönemin ardından doğrulama doğruluğu $83\%$ civarına yerleşir (rastgele tohumlar arasında $\pm 1\%$ değişir) ve eğitim doğruluğu $84\%$ yakınında durur. Bu küçücük $1\%$ genelleme farkı doğrusal bir sınıflandırıcının kısıtlı kapasitesini yansıtır: $7{,}850$ parametre $60{,}000$ görüntüyü ezberleyemez (:numref:`chap_classification_generalization`).

<!--en:0aa5c03e-->
### Yanlış Sınıflandırılan Görüntüler

<!--en:214bf662-->
Modelin *nasıl* hata yaptığını görmek için $256$ görüntülük ilk doğrulama mini yığınını çekelim ve hataları sayalım:

<!--en:9a1203fc-->
Gerçek etiketi modelin tahmininin üzerinde (`true → pred`) göstererek yanlış sınıflandırılan ilk sekiz görüntüyü çizdirelim:

<!--en:5d960914-->
### Karışıklık Matrisi

<!--en:1db75c21-->
Tüm $10{,}000$ doğrulama görüntüsü genelindeki hata örüntüsünü özetlemek için, satırların tahmin edilen sınıfı $\hat{c}^{(m)} = \operatorname{argmax}_j o^{(m)}_j$ ve sütunların gerçek sınıfı $y^{(m)}$ indekslediği $10 \times 10$ boyutlu *karışıklık matrisini* $\mathbf{N} \in \mathbb{R}^{q \times q}$ çeteleliyoruz:

<!--en:509f2b17-->
(Gerçek sınıfları sütunlara ve tahmin edilen sınıfları satırlara yerleştirmek, :numref:`sec_environment-and-distribution-shift` içinde etiket kaymasını incelerken sütun bazında normalleştirilmiş koşullu olasılıkların $\boldsymbol{\mu} = \mathbf{C}\mathbf{p}$ biçiminde temizce çarpılmasını sağlar.) Bir mini yığının tahmin edilen ve gerçek sınıfları için $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times q}$ one-hot matrisleri kullanıldığında, $\mathbf{P}^\top\mathbf{Y}$ çarpımı mini yığın başına tek bir matris çarpımıyla tüm $100$ sayımı biriktirir:

<!--en:5771443b-->
10 000 doğrulama görüntüsünün tamamı hesaba katılmış olur. Ham sayımlar sınıf sıklığına bağlı olduğundan, koşullu olasılığın $P(\hat{c} = i \mid y = j)$ ampirik bir tahmini olan $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$ değerlerini elde etmek üzere $\mathbf{N}$ matrisinin her sütununu kendi toplamına bölerek normalleştiriyoruz. Her sütun gerçek sınıfı $j$ olan örneklerin nereye düştüğünü gösterirken, köşegen sınıf bazında tanıma oranlarını verir. $\mathbf{C}$ matrisini `d2l.show_heatmaps` aracılığıyla bir ısı haritası olarak görselleştirelim.

<!--en:21aabb93-->
En sık yaşanan karışıklıkları öne çıkarmak için köşegen dışındaki en büyük beş elemanı da yazdıralım:

<!--en:c5b79671-->
Karışıklık matrisi, :numref:`sec_fashion_mnist` içindeki görsel incelememizin öngördüğü tabloyu doğrular: pantolonlar, çantalar ve ayakkabılar $\sim 90\%$ veya daha yüksek oranda tanınırken, köşegen dışındaki en büyük beş karışıklığın tamamı birbirine benzeyen dört üst giysi (tişört, kazak, palto ve gömlek) arasında gerçekleşir; silüetleri diğer üçünün tam ortasında kaldığı için gömlekler yalnızca yaklaşık yarı oranda veya daha düşük bir sıklıkta doğru tanınır.

<!--en:69a4e73d-->
### Öğrenilmiş Şablonlar

<!--en:8aad19ed-->
Her $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ logiti düzleştirilmiş $\mathbf{x}$ görüntüsü ile $\mathbf{W}$ matrisinin $j$. sütunu arasında bir iç çarpım olduğundan, 784 elemanlı her $\mathbf{w}_j$ sütununu yeniden $28 \times 28$ şekline getirmek tüm sınıflandırıcıyı on görsel *şablon* olarak görmemizi sağlar (kırmızı = pozitif ağırlıklar, mavi = negatif ağırlıklar):

<!--en:dc7bfec3-->
Her şablon ilgili giysinin tanınabilir hayaletimsi bir silüetidir: elbiseleri cezalandıran pantolon paçaları arasındaki mavi negatif kanala ve esas olarak yaka ile kol çevresinde farklılaşan dört üst giysinin benzer gövde biçimlerine dikkat edin. Doğrusal bir katman sınıf başına yalnızca sabit bir bütünsel nokta çarpımı alabildiğinden, yaka veya düğme gibi ince yerel öznitelikler genel silüet örtüşmesini aşamaz; $\sim 83\%$ sınırının ötesine geçmek doğrusal olmayan gizli katmanlar (:numref:`chap_perceptrons`) ve uzamsal evrişimler (:numref:`chap_cnn`) gerektirir.

<!--en:d52bb9d8-->
## Özlü Gerçekleştirim

<!--en:7116af25-->
Şimdi derin öğrenme çerçevelerinin yalın `softmax` ve kırpılmış `cross_entropy` fonksiyonlarımızdaki taşma ve alt taşma tehlikelerini kalıcı olarak giderirken softmax regresyonunu nasıl sadeleştirdiğini görelim.

<!--en:bd68577a-->
### Modeli Tanımlama

<!--en:4f999f64-->
`SoftmaxRegression(d2l.Classifier)` içinde bir düzleştirme adımı ile $10$ çıktılı tek bir yerleşik tam bağlı katman $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ logitlerini hesaplar (sıfırdan oluşturduğumuz temel modelle eşleşmesi için $\mathcal{N}(0, 0.01^2)$ ağırlıkları ve sıfır ek girdilerle ilklenir). Kritik nokta şudur: **`forward` metodu softmax uygulamadan doğrudan ham $\mathbf{O}$ logitlerini döndürür**:

<!--en:6e3ed5e8-->
### Kararlı Bir Çapraz Entropi Kaybı

<!--en:cf70f535-->
`SoftmaxRegression.forward` neden olasılık döndürmek yerine logitlerde durur? Hatırlanacağı gibi `float32` aritmetiğinde önce $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$ olasılıklarını, ardından $-\log \hat{y}_y$ kaybını hesaplamak ikiz bir kayan nokta tehlikesi doğurur:

<!--en:3063a6b6-->
1. **Taşma:** $o > 88.7$ için $\exp(o)$ ifadesi `inf` değerine taşar. Her logitten $o_{\max} = \max_k o_k$ değerini çıkarmak, kaydırılmış her $o_k - o_{\max}$ üssü $\leq 0$ olduğundan taşmayı giderir.

<!--en:313d4476-->
2. **Alt taşma:** $o_{\max}$ ile kaydırma sonrasında bile logiti $o_{\max}$ değerinin $104$ birimden fazla altında kalan her sınıfın (örneğin $\mathbf{o} = (0, -200, 0)$ vektöründe kodda 1 etiketiyle gösterilen ikinci sınıfın) $\exp(o_y - o_{\max})$ değeri float32 içinde tam `0.0` değerine alt taşma yapar. Ardından $\log(0.0)$ almak `-inf` üretir (ya da sıfırdan gerçekleştirimimizdeki `1e-12` kırpmasıyla kaybı $27.6$ düzeyinde sınırlayıp **gradyanı sıfırlayarak** modelin aşırı güvenli bir hatadan öğrenmesini engeller).

<!--en:1dbe5d34-->
*Ara olasılıkları hiçbir zaman açıkça hesaplamayarak* hem taşmadan hem de alt taşmadan kaçınırız. Logaritma ile kaydırılmış softmax işlemini *LogSumExp hilesi* aracılığıyla cebirsel olarak birleştirmek bölmeyi çıkarmaya dönüştürür:

<!--en:01c1bb48-->
Kaydırılmış her $o_k - o_{\max}$ üssü $\leq 0$ olduğundan ve en az biri $0$ değerine eşit olduğundan logaritma içindeki toplam $[1, q]$ aralığında, logaritması ise $[0, \log q]$ aralığında yer alır. Ne taşma ne de $\log 0$ oluşabilir ve otomatik türev alma sonlu $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$ gradyanını üretir.

<!--en:30b339cb-->
Her çerçeve bu birleşik log-sum-exp çapraz entropisini sunar. Kitabın geri kalanındaki tüm sınıflandırıcıların miras alması için bunu `d2l.Classifier.loss` üzerine tek seferde kuruyoruz:

<!--en:bb9ae1d6-->
`SoftmaxRegression.loss` metodunu `y = [0, 1]` gerçek etiketleriyle uç `O = [[1000.0, 0.0, 0.0], [1000.0, 0.0, 0.0]]` logitleri üzerinde sınamak, birleşik LogSumExp gerçekleştiriminin taşma veya alt taşma olmadan tam örnek başı `[0., 1000.]` kayıplarını döndürdüğünü doğrular:

<!--en:10ed2efe-->
(Klasik bir tuzak olarak: `Classifier.loss` ham logitler bekleyip dahili olarak log-softmax uyguladığından, `forward` sonuna yanlışlıkla bir softmax koymak softmax işlemini *iki kez* uygular ve eğitim kaybını pozitif bir tabanın üzerinde hapseder; aşağıdaki :exref:`ex_softmax-double-softmax` alıştırmasına bakın.)

<!--en:70d292d9-->
### Eğitim

<!--en:bb20c1d8-->
`SoftmaxRegression` modelini `d2l.Trainer` ile eğitmek dört satır sürer ve sarsılmaz bir sayısal kararlılıkla $\sim 83\%$ doğrulama doğruluğumuzu yeniden üretir:

<!--en:30ac03ff-->
## Özet

<!--en:76b3a150-->
Softmax regresyonunu sıfırdan gerçekleştirmek, eğitim sırasındaki düzgün çapraz entropi optimizasyonunu doğrulama sırasındaki ayrık $\operatorname{argmax}$ doğruluğuyla eşleştirerek Fashion-MNIST üzerinde on dönemde yaklaşık $83\%$ doğrulama doğruluğuna ulaşan yeniden kullanılabilir `Classifier` temel sınıfını tanıtır. $\mathbf{P}^\top\mathbf{Y}$ one-hot çarpımlarını biriktirmek $10 \times 10$ boyutlu karışıklık matrisini kurar ve doğrusal model hatalarının, öğrenilmiş $28 \times 28$ ağırlık şablonları güçlü biçimde örtüşen dört üst giysi arasında yoğunlaştığını ortaya koyar. `softmax` ile `log` işlemlerini ayrı ayrı hesaplamak büyük pozitif logitlerde taşmaya, büyük negatif logitlerde ise $\log 0$ alt taşmasına yol açtığından, özlü gerçekleştirimimiz `forward` metodundan ham logitler döndürür ve kaydırılmış log-sum-exp çapraz entropisini $o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$ üzerinden hesaplayarak tüm logit büyüklüklerinde sonlu değerleri ve bozulmamış gradyanları güvence altına alır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:324d790f-->
1. [code] **One-hot etiketlerden çapraz entropi.** Bu bölümdeki `cross_entropy` fonksiyonu doğru sınıf olasılığını indekslemeyle seçer. `y` vektörünü bir one-hot matrisine dönüştürüp satır bazında iç çarpımlar alarak $-\sum_j y_j \log \hat{y}_j$ tanımını harfiyen izleyen bir seçenek gerçekleştirin.
    1. Bunu `SoftmaxRegressionScratch` modelinin `loss` metodu olarak kullanın ve eğitimin değişmediğini doğrulayın.
    1. Her iki sürümün süresini $256$ satırlı ve $q \in \{10, 10^3, 10^5\}$ sütunlu rastgele olasılık matrisleri üzerinde ölçün ve her bir sürümün ayırdığı belleğin $q$ ile nasıl büyüdüğünü belirtin.
    1. İç çarpım biçiminin uygulanabildiği ama indeksleme biçiminin uygulanamadığı bir senaryo betimleyin.

<!--en:ea83e057-->
1. **Geniş sözcük dağarcıkları.** Softmax regresyonunun $d = 1024$ boyutlu bir öznitelik vektöründen bir sonraki sözcüğü tahmin ettiğini varsayın. Sözcük dağarcığında $V = 10^6$ sözcük vardır ve her mini yığın $n = 256$ örnek tutar. `forward` ve `cross_entropy` içinde maliyeti $V$ ile büyüyen işlemleri listeleyin. Matris çarpımının çarpma-toplama sayısını, `W` matrisinin float32 belleğini ve $n \times V$ boyutlu olasılık matrisinin float32 belleğini hesaplayın; her bir sayıyı bu bölümdeki Fashion-MNIST modeliyle karşılaştırın.

<!--en:58054d8a-->
1. [code] **Şablonlar ve sınıf ortalamaları.** Şablonlar, mini yığınlı SGD'nin gördüğü piksellerden ortaya çıkardığı yapılardır.
    1. Her ağırlığın 0 değerinden ve her sınıfın aynı logitten başlaması için `SoftmaxRegressionScratch` modelini `std=0` ile yeniden eğitin. Eğitimin neden yine de sorunsuz çalıştığını açıklayın; doğruluğu ve şablonları metindekilerle karşılaştırın.
    1. Sıfır ağırlıklardan atılan tek bir SGD adımından sonra $\mathbf{W}$ matrisinin $j$. sütununun ilk mini yığın üzerinde $\sum_i \big(y^{(i)}_j - \tfrac{1}{10}\big)\, \mathbf{x}^{(i)}$ toplamıyla, yani $j$ sınıfına ait görüntülerin toplamı eksi tüm görüntülerin toplamının onda biriyle orantılı olduğunu gösterin.
    1. Eğitim kümesi üzerinde her sınıfın ortalama görüntüsünü hesaplayın ve bunu hem gözle hem de piksellerinin ilintisiyle o sınıfın eğitilmiş şablonuyla karşılaştırın. Nerede uzlaşırlar ve bir şablon ortalamadan nerede ayrılır? Yalnızca sınıf ortalamasını kopyalayan bir şablonun üst giysileri neden daha da çok karıştıracağını açıklayın.

<!--en:ab0c8640-->
1. [code] **Çift softmax.** Bu bölümdeki `loss` metodu logitler bekler. Bir modelin `forward` metodunun yanlışlıkla bir softmax ile sonlandığını varsayın. Bu durumda kayıp fonksiyonu logitler yerine bir $\mathbf{p}$ olasılık vektörü alır ve $-\log \mathrm{softmax}(\mathbf{p})_y$ ifadesini hesaplar.
    1. Tüm $\mathbf{p}$ olasılık vektörleri ve $y$ etiketleri üzerinde bu kaybın alabileceği en küçük değeri sınıf sayısı $q$ değerinin bir fonksiyonu olarak bulun. Bunu $q = 10$ için hesaplayın.
    1. Bu bölümün başlarında tanımlanan ve `d2l` paketinin parçası olmayan sıfırdan `softmax` fonksiyonunu kullanın. `forward` metodu bu `softmax` fonksiyonunu logitlere uygulayacak biçimde `SoftmaxRegression` sınıfından bir alt sınıf türetin. Modeli `lr=0.1`, `d2l.FashionMNIST(batch_size=256)` ve `d2l.Trainer(max_epochs=10)` ile eğitin. Eğitim kaybını ve doğrulama doğruluğunu `SoftmaxRegression` ile karşılaştırın ve son eğitim kaybını bir önceki adımdaki değerle ilişkilendirin.
   :exlabel:`ex_softmax-double-softmax`

<!--en:13ec7d45-->
1. [code] **Kararlı softplus.** Logitleri $(x, 0)$ olan iki sınıf için kaybın ilk terimi $x$'in *softplus* değeri olan $\log(1 + e^x)$ ifadesidir.
    1. $[-5, 5]$ aralığında $\log(1 + e^x)$ ve $\max(x, 0)$ fonksiyonlarını çizin. İlkinin ikincisini en fazla $x = 0$ noktasında $\log 2$ kadar aştığını gösterin ve log-sum-exp fonksiyonuna neden düzgün maksimum dendiğini tek bir cümleyle açıklayın.
    1. $\log(1 + e^x) = \max(x, 0) + \log(1 + e^{-|x|})$ eşitliğini gösterin.
    1. Tek hassasiyette $x \in \{-100, -20, -5, 0, 5, 20, 100\}$ değerleri için yalın `log(1 + exp(x))` ifadesini, yeniden yazılmış ifadeyi ve `log(1 + ...)` yerine `log1p` kullanan yeniden yazılmış ifadeyi hesaplayın. Her değeri çift hassasiyetli bir referansla karşılaştırın; her sürümün nerede taştığını ve nerede tüm bağıl doğruluğunu yitirdiğini bildirin.
    1. Otomatik türev alma yoluyla yalın ifadenin $x = -20$ noktasındaki türevini hesaplayın. İfadenin kendi değeri doğru olmadığı halde türevinin neden doğru olduğunu ve bunun eğitim ile yüksek güvenle sınıflandırılmış örneklerin kaybını raporlama açısından ne anlama geldiğini açıklayın.

<!--en:8da8096a-->
1. [code] **Gradyan hayatta kalır.** Gerçek etiketi 1 olan $(0, -200, 0)$ logitleri için 1. sınıfın kaydırılmış softmax olasılığı float32 içinde $0$ değerine alt taşma yapar; bu yüzden kırpılmış sıfırdan kayıp `cross_entropy(softmax(O - O_max), y)` kendi `1e-12` tabanına çarpar ve logitlere göre gradyanı sıfır olur. Aynı logitleri ve etiketi `SoftmaxRegression` sınıfının birleşik `loss` metoduna aktarın ve otomatik türev almayla logitlere göre gradyanı hesaplayın. Bunu :numref:`sec_softmax` içindeki $\hat{\mathbf{y}} - \mathbf{y}$ ifadesiyle karşılaştırın ve kırpılmış sıfırdan kayıp 1. sınıfın logitini hareket ettiremezken birleşik kaybın neden hareket ettirdiğini açıklayın.

<!--en:9877c042-->
1. **Sayı biçimleri.** Yarı hassasiyetli biçimler bir sayıyı 16 bitte saklar: FP16 biçiminde 5 üs biti ve 10 mantis biti, BFLOAT16 biçiminde 8 ve 7 bit, FP32 biçiminde ise 8 ve 23 bit bulunur. Her biçim için $\exp(o)$ değerinin taşmadığı en büyük $o$ logitini belirleyin. Ardından logitleri 20 düzeyine ulaşan bir ağın, softmax işlemi FP32 içinde hesaplanmadıkça neden FP16 ile eğitilemeyip BFLOAT16 ile eğitilebildiğini açıklayın. Son olarak her terimi en fazla 1 olan $q = 10^5$ sınıf için :eqref:`eq_softmax-concise-lse-loss` ile verilen kaydırılmış toplamın FP16 içinde biriktirildiğini düşünün: ilerleyen toplam 2,048, değerini aştıktan sonra ne ters gider ve 10 bitlik mantisin bununla ne ilgisi vardır?

<!--en:ab8a3a37-->
[Tartışmalar](https://d2l.discourse.group/t/52)

<!--en:f5f4e50e-->
[Tartışmalar](https://d2l.discourse.group/t/53)

<!--en:98b2688b-->
[Tartışmalar](https://d2l.discourse.group/t/260)

<!--en:c431dd80-->
[Tartışmalar](https://d2l.discourse.group/t/17983)

<!--en:cc4cdb12-->
Softmax regresyonu gerçekleştirimi: sıfırdan LogSumExp yöntemine<br>**satır bazlı softmax · float32 taşması ve alt taşması · `Classifier` temel sınıfı · karışıklık matrisi · şablonlar · birleşik LogSumExp kaybı**

<!--en:9dcd72b1-->
::: {.slide title="Yalın Softmax ve Çapraz Entropi Float32 İçinde Neden Bozulur?"}

<!--en:b1a22a93-->
[Sayısal ve Sistemsel Motivasyon]{.kicker}

<!--en:39b1f531-->
Fashion-MNIST üzerinde softmax regresyonu kurmak ($d = 784$, $q = 10$, $7{,}850$ parametre) iki acil sorunun çözülmesini gerektirir:

<!--en:70c80e09-->
- **Float32 taşması ve alt taşması:** `float32`, $\exp(88.7) \approx 3.4 \times 10^{38}$ üzerinde `inf` değerine taşar ($\infty / \infty = \texttt{NaN}$) ve $\exp(-104)$ altında $0.0$ değerine alt taşma yapar ($-\log 0 = +\infty$).

<!--en:359bbba0-->
- **Çift ölçütlü model soyutlaması:** Her sınıflandırıcı geri yayılım sırasında düzgün çapraz entropiyi optimize ederken değişken büyüklüklü doğrulama mini yığınları üzerinde ayrık $\operatorname{argmax}$ doğruluğunu kaydeder.

<!--en:3233af30-->
::: {.slide title="Yayınlama Yoluyla Satır Bazlı Softmax"}

<!--en:c4146cde-->
[Sıfırdan Softmax]{.kicker}

<!--en:482d3673-->
Bir logit mini yığını $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$ verildiğinde softmax her satırı bağımsız olarak normalleştirir:

<!--en:84cf35a8-->
- **İndirgenen ekseni koruma (`keepdims=True`):** Bölme işleminin her satır toplamını tüm $q$ sütuna yayabilmesi için `(n, 1)` şeklini korur.

<!--en:74590981-->
::: {.slide title="Test Logitleri Üzerinde Satır Bazlı Softmax Doğrulaması"}

<!--en:a7f9a231-->
[Hızlı Doğrulama]{.kicker}

<!--en:6b6684c4-->
`softmax` fonksiyonunu §{sec_softmax} içindeki $(1.0, 2.2, 0.3)$ kedi/tavuk/köpek logitleri ve üç özdeş sıfırdan oluşan bir satır üzerinde sınamak satır normalleştirmesini doğrular:

<!--en:d5a1f466-->
- **Beklenen çıktılar:** İlk satır $(0.21, 0.69, 0.10)$ vektörünü yeniden üretir, ikinci satır $(1/3, 1/3, 1/3)$ tekdüze dağılımını verir ve her satır toplamı $1.0$ değerine eşit olur.

<!--en:a3293581-->
::: {.slide title="Satır En Büyüğünü Çıkarmak Taşmayı Önler"}

<!--en:eda64bb1-->
[Taşma Güvencesi]{.kicker}

<!--en:7429e605-->
Satır en büyüğünü $o_{\max} = \max_k o_k$ çıkarmak, kaydırılmış her logitin $o_j - o_{\max} \le 0$ kalmasını (ve en büyüğünün $0$ olmasını) sağlar:

<!--en:f013f89e-->
- **Tek başına kaydırma kayıp için neden yeterli değildir?** $o_{\max}$ değerini çıkarmak `exp` taşmasını giderir; ancak $o_y - o_{\max} < -104$ ise $\exp(o_y - o_{\max})$ yine $0.0$ değerine alt taşma yaparak $-\log \hat{y}_y = +\infty$ sonucuna yol açar.

<!--en:dbc6b1c7-->
::: {.slide title="Tek Bir Logit Vektöründen İki Dal: Kayıp ve Doğruluk"}

<!--en:23393bdc-->
[Eğitim ve Değerlendirme Ölçütleri]{.kicker}

<!--en:5e2cafd2-->
Hem eğitim hem de değerlendirme bire bir aynı $\mathbf{O} \in \mathbb{R}^{n \times q}$ logit matrisini tüketir ama farklı dalları izler:

<!--en:5aec2d08-->
- **Eğitim dalı (üstte):** Düzgün ve türevlenebilir çapraz entropi kaybını $l(\mathbf{y}, \hat{\mathbf{y}})$ hesaplamak için logitleri softmax içinden geçirir.

<!--en:28dc4eb9-->
- **Değerlendirme dalı (aşağıda):** Ayrık **doğruluğu** hesaplamak için doğrudan $\operatorname{argmax}_j o_j$ değerini alır:
  $$\mathrm{accuracy} = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\!\Big(\operatorname*{argmax}_j o^{(i)}_j = y^{(i)}\Big)$$

<!--en:e04b0cb6-->
- **Neden ikisi birden izlenir?** Model birkaç zor doğrulama örneğinde aşırı güvenli hale gelirse doğrulama doğruluğu hâlâ iyileşirken doğrulama kaybı yükselebilir.

<!--en:7787bcde-->
::: {.slide title="Classifier Temel Sınıfı ve Vektörleştirilmiş Doğruluk"}

<!--en:87f9e309-->
[Yeniden Kullanılabilir Nesne Yönelimli Soyutlama]{.kicker}

<!--en:90d6a99f-->
Çift ölçütlü doğrulama, kitaptaki her sınıflandırma ağının temel sınıfı olan `Classifier(d2l.Module)` içinde toplanır:

<!--en:e291e856-->
- **Tür güvenli karşılaştırma:** `accuracy` yığın eksenlerini `(-1, q)` şekline düzleştirir, `argmax(axis=1)` çıktısını `Y.dtype` türüne dönüştürür ve gösterge tensörünün ortalamasını alır.

<!--en:04438baf-->
::: {.slide title="Module Üzerinde Varsayılan Mini Yığınlı SGD Optimize Edicisi"}

<!--en:455c6b5d-->
[Optimize Edici Yapılandırması]{.kicker}

<!--en:f0d3ca40-->
Hemen her temel model `self.lr` öğrenme oranlı mini yığınlı stokastik gradyan inişiyle eğitildiğinden, varsayılan `configure_optimizers` metodu doğrudan `d2l.Module` sınıfına eklenir:

<!--en:ac38f672-->
- **Otomatik parametre keşfi:** Çerçeve optimize edicisi modelin kayıtlı tüm öğrenilebilir parametrelerini otomatik olarak toplar.

<!--en:45abb3b5-->
::: {.slide title="Sıfırdan Parametrelerin Kaydı ve İleri Geçiş"}

<!--en:03e89cbc-->
[7850 Öğrenilebilir Parametre]{.kicker}

<!--en:a4372d3e-->
$28 \times 28$ boyutlu bir Fashion-MNIST görüntüsünü düzleştirmek $q = 10$ giysi sınıfı için $d = 784$ öznitelik verir ($\mathcal{N}(0, 0.01^2)$ dağılımından $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ ve $\mathbf{b} = \mathbf{0} \in \mathbb{R}^{10}$):

<!--en:e7d3b354-->
::: {.slide title="Parametre Şekilleri ve Başlangıç Kaybı Kontrolü"}

<!--en:03e89cbc-2-->
[7850 Öğrenilebilir Parametre]{.kicker}

<!--en:a31b3273-->
- **Parametre sayısı:** $784 \times 10$ ağırlık artı $10$ ek girdi toplamda $7{,}850$ öğrenilebilir parametre verir.

<!--en:e7d97693-->
- **Başlangıç kaybı tutarlılık denetimi:** $\mathbf{W} \approx \mathbf{0}$ iken $\hat{y}_j \approx 0.1$ olur ve başlangıç çapraz entropisi $-\log(0.1) = \log 10 \approx 2.30\text{ nats}$ yakınında bulunur.

<!--en:76e49703-->
::: {.slide title="Tam Sayı İndekslemeyle Vektörleştirilmiş Çapraz Entropi"}

<!--en:2d6dbcc5-->
[O(n) İndeksleme ve O(nq) One-Hot Çarpımları]{.kicker}

<!--en:83076378-->
$n \times q$ boyutlu bir one-hot matrisi yerine tek bir $O(n)$ tam sayı indeksleme seçimi her satırın $\hat{Y}_{i, y_i}$ elemanını çekip alır:

<!--en:e79e8936-->
::: {.slide title="İndeksleme ile One-Hot Karşılaştırması ve Kırpmanın Kör Noktası"}

<!--en:2d6dbcc5-2-->
[O(n) İndeksleme ve O(nq) One-Hot Çarpımları]{.kicker}

<!--en:6b840ec3-->
- **Doğrusal maliyet:** İndeksleme seçimi $n$ elemana dokunurken, one-hot çarpımı neredeyse tamamı sıfır olan tüm $nq$ elemanı çarpar.

<!--en:bc400a05-->
- **`1e-12` kırpması neden yalnızca geçici bir önlemdir?** $\max(\hat{y}_y, 10^{-12})$ devreye girdiği her yerde türev **sıfır** olur ve en ağır hatalarda gradyanı yok eder.

<!--en:9a1a67b2-->
::: {.slide title="Softmax Regresyonunu Sıfırdan Eğitme"}

<!--en:f3f57318-->
[10 Dönemlik Mini Yığınlı SGD]{.kicker}

<!--en:6f53a8f1-->
`SoftmaxRegressionScratch` modeli Fashion-MNIST üzerinde $n = 256$ mini yığın büyüklüğü ve $\eta = 0.1$ öğrenme oranıyla $10$ dönem boyunca eğitilir:

<!--en:c3d95f43-->
- **Hızlı yakınsama:** Doğrulama doğruluğu ilk dönemde $75\%$ değerini aşar ve $10$. dönemde $83\%$ yakınlarına yerleşirken doğrulama çapraz entropi kaybı $\approx 2.30$ değerinden $\approx 0.50$ düzeyine (eğitim kaybı ise $\approx 0.46$ düzeyine) düşer.

<!--en:199f3c27-->
- **Tam ayrımlar üzerinde değerlendirme:** Tüm $10{,}000$ doğrulama görüntüsü ve $60{,}000$ eğitim görüntüsü üzerindeki değerlendirme $\sim 1\%$ mertebesinde küçücük bir genelleme farkı gösterir:

<!--en:d04d36ab-->
::: {.slide title="Yanlış Sınıflandırılan Tekil Giysileri İnceleme"}

<!--en:637372a8-->
[Nitel Hata Çözümlemesi]{.kicker}

<!--en:76a05556-->
$256$ görüntülük ilk doğrulama mini yığınında yaklaşık $35$ ile $40$ arası giysi yanlış sınıflandırılır. İlk sekiz hatayı (`true → predicted`) çizdirmek belirgin bir görsel örüntü ortaya koyar:

<!--en:10c68a4f-->
- **Silüet karışıklığı:** Hataların neredeyse tamamı benzer bütünsel piksel dış hattını paylaşan iki üst giysiyi (gömlek, kazak, palto, tişört) ya da iki ayakkabı türünü birbiriyle değiştirir.

<!--en:060a03f8-->
::: {.slide title="10 × 10 Karışıklık Matrisini Biriktirme"}

<!--en:01e1b510-->
[Nicel Hata Dökümü]{.kicker}

<!--en:856e7760-->
$\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times 10}$ one-hot matrisleri tüm tahminleri $\mathbf{N} \mathrel{+}= \mathbf{P}^\top\mathbf{Y}$ bağıntısıyla çeteleler:

<!--en:97ef660b-->
- **Sütunlar = gerçek sınıf:** Sütunları normalleştirmek $C_{ij} = P(\hat{c} = i \mid y = j)$ koşullu olasılıklarını verir.

<!--en:8aaea7bf-->
::: {.slide title="Sütun Bazında Normalleştirilmiş Karışıklık Matrisini Görselleştirme"}

<!--en:f2094fcd-->
[Doğrusal Modelin Zorlandığı Noktalar]{.kicker}

<!--en:d93253ab-->
$C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$ oranlarını $10 \times 10$ boyutlu bir ısı haritası olarak çizmek her gerçek giysi kategorisinin tam olarak nereye düştüğünü gösterir:

<!--en:6136ada9-->
- **Yüksek doğruluklu sınıflar ($\ge 90\%$):** Pantolon (`1`), çanta (`8`), sandalet (`5`), spor ayakkabı (`7`) ve bot (`9`) belirgin silüetler ve parlak köşegen hücreler sergiler.

<!--en:23041e01-->
- **Üst giysi darboğazı:** Köşegen dışındaki en büyük beş karışıklığın tamamı **tişört (`0`), kazak (`2`), palto (`4`) ve gömlek (`6`)** arasında yaşanır.

<!--en:49eb8999-->
- **Gömlekler yalnızca yaklaşık yarı oranda veya daha az tanınır:** Köşeli gövdesi rakip üç üst giysinin tamamıyla örtüşür.

<!--en:a60ea772-->
::: {.slide title="Öğrenilmiş W Sütunlarını Şablon Olarak Görselleştirme"}

<!--en:221e8fef-->
[Doğrusal Sınıflandırıcı Ne Öğrenir?]{.kicker}

<!--en:4595b023-->
$o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ ifadesi $\mathbf{x}$ görüntüsü ile $\mathbf{W}$ matrisinin $j$. sütunu arasında bir iç çarpım olduğundan, 784 elemanlı her $\mathbf{w}_j$ sütununu $28 \times 28$ boyutuna yeniden şekillendirmek on uzamsal **şablon** ortaya çıkarır (kırmızı $> 0$, mavi $< 0$):

<!--en:57df574b-->
**Bütünsel şablon eşleştirme:** Elbiseleri cezalandıran pantolon paçaları arasındaki negatif mavi kanala ve dört üst giysinin neredeyse özdeş kırmızı gövde lekelerine dikkat edin. Doğrusal bir katman sınıf başına yalnızca *tek bir bütünsel nokta çarpımı* aldığından, yerel yaka veya düğme ayrıntıları genel silüet örtüşmesinin üstesinden gelemez.

<!--en:d92976b8-->
::: {.slide title="Özlü Model: Ham Logitleri Döndürme"}

<!--en:3dfbbc6e-->
[Özlü Çerçeve Gerçekleştirimi]{.kicker}

<!--en:853462e7-->
`SoftmaxRegression(d2l.Classifier)` içinde bir düzleştirme katmanı ile tek bir yerleşik doğrusal katman, elle parametre yönetiminin yerini alır:

<!--en:0e575c7a-->
::: {.slide title="forward Metodu Neden Logitlerde Durur?"}

<!--en:3dfbbc6e-2-->
[Özlü Çerçeve Gerçekleştirimi]{.kicker}

<!--en:0d245fc2-->
- **Kritik değişmez, `forward` ham $\mathbf{O}$ logitlerini döndürür:** Hem `Classifier.accuracy` ($\operatorname{argmax}_j O_{ij}$) hem de birleşik çapraz entropi doğrudan normalleştirilmemiş logitleri tüketir. `forward` içine softmax koymak softmax işlemini **iki kez** uygulardı.

<!--en:6991c6d2-->
::: {.slide title="LogSumExp Hilesi: Softmax ve Logaritmayı Birleştirme"}

<!--en:5060ac47-->
[Taşma ve Alt Taşmayı Birlikte Ortadan Kaldırma]{.kicker}

<!--en:f90b62be-->
$\mathrm{softmax}(\mathbf{o})_y$ ile $-\log(\cdot)$ işlemlerini log uzayında cebirsel olarak birleştirip $o_{\max} = \max_k o_k$ ile kaydırma:

<!--en:d622d255-->
- **Taşma olanaksızdır:** Her $o_k - o_{\max} \le 0$ olduğundan $\exp(o_k - o_{\max}) \in (0, 1]$ aralığında kalır.

<!--en:88730011-->
- **$\log(0)$ alt taşması olanaksızdır:** $k = \operatorname{argmax} o_k$ noktasında $\exp(0) = 1$ olur; toplamı $[1, q]$ içinde, logaritmasını ise tam $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$ gradyanıyla $[0, \log q]$ içinde tutar.

<!--en:5df1dacc-->
::: {.slide title="Classifier Üzerine Birleşik Çapraz Entropi Kurulumu"}

<!--en:ea226035-->
[Çerçeve Logit Kayıpları]{.kicker}

<!--en:720ee151-->
Çerçevenin birleşik LogSumExp çapraz entropisi `d2l.Classifier.loss` üzerine kurulur ve uç $(1000, 0, 0)$ logitleri üzerinde sınanır:

<!--en:d08f62de-->
::: {.slide title="Fashion-MNIST Üzerinde Özlü Eğitim Çalıştırması"}

<!--en:fa641af1-->
[Uçtan Uca Doğrulama]{.kicker}

<!--en:6e151cf8-->
`SoftmaxRegression` modelini `d2l.Trainer` ile eğitmek dört satır kod sürer ve tüm logit büyüklüklerinde eksiksiz sayısal kararlılıkla $\sim 83\%$ doğrulama doğruluğunu yeniden üretir:

<!--en:dd51eff9-->
- **Özdeş matematiksel yörünge:** Ağırlıklar $\mathcal{N}(0, 0.01^2)$ dağılımından ve ek girdiler $0$ noktasından başladığından, özlü model `SoftmaxRegressionScratch` ile birebir aynı optimizasyon dinamiğini izler.

<!--en:86e02b8b-->
- **§{num:chap_perceptrons}–§{num:chap_rnn} için temel:** `self.net` içindeki tek doğrusal katmanı çok katmanlı algılayıcılarla veya evrişimli ağlarla değiştirmek `Classifier`, `loss` ya da `Trainer` üzerinde sıfır değişiklik gerektirir.

<!--en:736e8bb6-->
::: {.slide title="Kavram Kontrolü: Alt Taşma, Çift Softmax ve Ölçekleme"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:b57533e0-->
Sayısal kararlılık ve gerçekleştirim tuzaklarına ilişkin anlayışınızı sınayın:

<!--en:6c7c51ec-->
1. **Aşırı negatif logitler:** Kaydırılmamış sıfırdan `softmax` fonksiyonumuz `float32` içinde $\mathbf{o} = (-1000, -1000, -1000)$ girdisinde ne döndürür, kaydırılmış formül ne döndürür?

<!--en:fd9b1fd9-->
2. **Çift softmax hatası:** Bir geliştiricinin çıktıyı çerçevenin çapraz entropi kaybına aktarmadan önce `forward` sonuna yanlışlıkla `softmax` koyduğunu varsayın. $q = 10$ sınıf için model belirlenimci bir one-hot vektörü $\mathbf{p} = (1, 0, \ldots, 0)$ tahmin etse bile ulaşabileceği en düşük kayıp değeri nedir?

<!--en:bb7ab0bf-->
3. **Sözcük dağarcığı ölçeklemesi:** Gizli boyutu $d = 1024$, yığın büyüklüğü $n = 256$ ve dağarcığı $q = 10^6$ belirteç olan bir dil modelinde $\mathbf{W} \in \mathbb{R}^{d \times q}$ çıktı ağırlık matrisi ile $\mathbf{O} \in \mathbb{R}^{n \times q}$ logit matrisi ne kadar `float32` belleği kaplar?

<!--en:4520b9d0-->
**Yanıtlar:** **(1)** Kaydırılmamış durumda üç konumda da $\exp(-1000) = 0.0$ olur ve $0.0 / 0.0 = \texttt{NaN}$ verir; $o_{\max} = -1000$ ile kaydırıldığında $\mathrm{softmax}(0, 0, 0) = (1/3, 1/3, 1/3)$ elde edilir. **(2)** $\mathbf{p} = (1, 0, \ldots, 0)$ vektörünü $-\log\mathrm{softmax}(\mathbf{p})_1$ içine vermek $-\log(e^1 / (e^1 + 9e^0)) = \log(e + 9) - 1 \approx 1.46\text{ nats}$ üretir ve eğitim kaybını $1.46$ üzerinde kilitler. **(3)** $\mathbf{W}$ matrisi $1024 \times 10^6 \times 4\text{ B} \approx 4.10\text{ GB}$, tek bir $\mathbf{O}$ logit yığını ise $256 \times 10^6 \times 4\text{ B} \approx 1.02\text{ GB}$ yer kaplar.

<!--en:22841c4a-->
::: {.slide title="Özet: Sıfırdan ve Özlü Softmax Regresyonu"}

<!--en:27de615d-->
[Temel Çıkarımlar]{.kicker}

<!--en:2b5426fe-->
| Bileşen | Sıfırdan gerçekleştirim | Özlü çerçeve gerçekleştirimi |

<!--en:9a3d2473-->
| **Parametreler** | Elle tanımlanan $\mathbf{W} \in \mathbb{R}^{784\times 10},\; \mathbf{b} \in \mathbb{R}^{10}$ ($7{,}850$ parametre) | $10$ çıktılı yerleşik doğrusal katman |

<!--en:1539197a-->
| **İleri geçiş çıktısı** | Olasılık matrisi $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{X}\mathbf{W}+\mathbf{b})$ | Softmax uygulanmamış ham logit matrisi $\mathbf{O} = \mathbf{X}\mathbf{W}+\mathbf{b}$ |

<!--en:bcf416da-->
| **Çapraz entropi kaybı** | $-\log \max(\hat{Y}_{i, y_i}, 10^{-12})$ (kırpılmış indeksleme) | Birleşik LogSumExp: $o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$ |

<!--en:6ab12091-->
| **Sayısal kararlılık** | $o > 88.7$ için taşar; alt taşmada kırpma gradyanı sıfırlar | Taşma ve alt taşmaya bağışık; tam $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$ gradyanı |

<!--en:ad434712-->
| **`Classifier` temel sınıfı** | Doğrulama
`'loss'` ve
`'acc'` ölçütlerini kaydeder; varsayılan SGD optimize edicisi | Kitap genelindeki tüm sınıflandırıcılarca değiştirmeden miras alınır |

<!--en:cfa7ed9a-->
| **Tanılamalar ($83\%$ doğrulama)** | $10\times 10$ karışıklık matrisi $\mathbf{N} = \sum \mathbf{P}^\top\mathbf{Y}$ ve $28\times 28$ şablonlar | Karışıklıklar örtüşen $4$ üst giysi arasında yoğunlaşır |
