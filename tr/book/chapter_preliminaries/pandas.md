<!--en:b65ff061-->
# Veri Ön İşleme

<!--en:ac629468-->
Şimdiye kadar istediğimiz şekil ve veri türünde hazır tensörler halinde gelen yapay verilerle çalıştık. Oysa derin öğrenmeyi gerçek dünyada uygulamak için keyfi dosya biçimlerinde saklanan dağınık verileri çıkarmamız ve temiz sayısal tensörlere ön işlememiz gerekir. Ham bir kayıt tablosunu modele hazır tensörlere dönüştürmek, mütevazı *ön işleme* sözcüğünün çağrıştırdığından çok daha fazla istatistiksel muhakeme içerir.

<!--en:ce41a30d-->
Bu bölümdeki çalışma örneğimizi ele alalım: oda sayısını (`NumRooms`), çatı malzemesini (`RoofType`), fit kare cinsinden taban alanını (`Area`) ve dolar cinsinden satış fiyatını (`Price`) kaydeden on konut satışından oluşan küçük bir tablo. Bu tablo küçük olmasına karşın ham tablo verilerinin doğrudan bir sinir ağına beslenmesini engelleyen üç temel güçlüğü sergiler:

<!--en:aff6de83-->
1. **Eksik değerler:** On evden üçünde oda sayısı, dördünde ise çatı türü eksiktir.

<!--en:c8d5ad2d-->
2. **Kategorik metin alanları:** Sinir ağları yalnızca sayılarla hesaplama yaparken çatı türü bir sözcük (`Slate` veya `Tile`) olarak kaydedilmiştir.

<!--en:aee723ce-->
3. **Uyumsuz ölçekler:** Fit kare cinsinden taban alanı sayısal olarak oda sayısından yaklaşık $500$ kat daha büyüktür.

<!--en:466b0b25-->
Her engel istatistiksel bir seçim gerektirir: eksik satırları atmak tablonun çoğunu çöpe atar, sırasız çatı türlerini `0, 1, 2` olarak kodlamak yapay bir sıralama uydurur ve taban alanını ölçeklemeden bırakmak onun uzaklıklara ve gradyanlara baskın çıkmasına yol açar. [pandas](https://pandas.pydata.org/) kütüphanesi :cite:`McKinney.2010`, tablo verileri için Python'un standart aracıdır; aşağıda ham bir CSV dosyasını alıp `float32` öznitelik ve hedef tensörlerine dönüştüren :numref:`fig_pandas_pipeline` içindeki ön işleme iş hattını adım adım izliyoruz.

<!--en:d1256220-->
![Bir dosyadan tensörlere. `read_csv` metin dosyasını boşluklar ve metin sütunları içeren bir DataFrame tablosuna yükler; eksik değer atama, kodlama ve ölçekleme her elemanı bir sayıya dönüştürür; `to_numpy` ise sonucu çerçeveye `X` ve `y` tensörleri olarak teslim eder.](../img/pandas-pipeline.svg)

<!--en:0bec74d9-->
`pandas` kütüphanesini alışılmış `pd` takma adıyla, dosya yolu işlemleri için Python'un `os` modülünü ve (temizlenen tabloyu tensörlere dönüştürdüğümüz son adımda gereken) derin öğrenme çerçevemizi içe aktararak başlıyoruz.

<!--en:40c8182f-->
Önceki bölümde olduğu gibi `np` adının standart NumPy kütüphanesini göstermeye devam etmesi için MXNet dizi modülü `mnp` olarak içe aktarılır.

<!--en:6377cb64-->
## Yükleme ve İnceleme

<!--en:8de79155-->
### CSV Dosyaları

<!--en:85dceda1-->
*Virgülle ayrılmış değerler* (CSV) dosyaları tablo verilerini ilk satırda sütun başlıkları ve izleyen her satırda virgülle ayrılmış bir kayıt olacak biçimde düz metin olarak saklar. On evlik veri kümemizi `../data/house_tiny.csv` dosyasına yazıyoruz; burada ardışık virgüller arasındaki boş alanlar (`,Tile,2100,290000` gibi) kaydedilmemiş değerleri gösterir:

<!--en:ac8cad5e-->
`pd.read_csv` çağrısı dosyayı, sol kenar boyunca bir satır indeksi ($0$ ile $9$ arası) bulunan, adlandırılmış ve türleri belirlenmiş sütunlardan oluşan iki boyutlu bir tablo olan pandas *DataFrame* nesnesine ayrıştırır:

<!--en:1a5030b3-->
`pandas` kütüphanesinin her boş alanı (ve `NA` gibi standart belirteçleri) *eksik değer* için kendi nöbetçi kodu olan `NaN` (*sayı değil*) ile otomatik olarak değiştirdiğine dikkat edin.

<!--en:e795d840-->
### Veri Türleri ve Özetler

<!--en:10599656-->
Yeni yüklenmiş bir veri kümesini değiştirmeden önce satır ve sütun sayılarını, eksik olmayan elemanlarını ve çıkarılan veri türlerini `data.info()` ile inceleyin:

<!--en:a16d9825-->
Toplam $10$ satır içinde `Area` ve `Price` eksiksizdir (`int64`), `NumRooms` sütununun $7$ gözlemlenen elemanı (`float64`) ve `RoofType` sütununun $6$ gözlemlenen elemanı (`str` veya eski pandas sürümlerinde `object`) vardır. `NumRooms` tam odaları saydığı halde `float64` türüne yükseltildiğine dikkat edin: IEEE 754 standardında `NaN` bir kayan nokta bit örüntüsüdür, bu nedenle standart tam sayı dizileri eksik elemanları temsil edemez.

<!--en:d878a275-->
Sayısal sütunlar için `data.describe()`, gözlemlenen elemanlar üzerinden sayımı, ortalamayı, örneklem standart sapmasını (`std`), minimumu, çeyreklikleri ve maksimumu raporlar:

<!--en:4962ecbc-->
`NumRooms` $2$ ile $5$ arasında değişirken (ortalama $3.29$), `Area` $850$ ile $2{,}600$ fit kare arasında (ortalama $1{,}654$) ve `Price` $\$127{,}500$ ile $\$375{,}000$ arasında değişir.

<!--en:d133bad8-->
### Girdileri ve Hedefleri Ayırma

<!--en:23501e3d-->
Gözetimli öğrenmede belirlenmiş bir *hedef* (veya *etiket*) sütununu, burada `Price` sütununu, kalan *girdi* (*öznitelik*) sütunlarından (`NumRooms`, `RoofType`, `Area`) tahmin ederiz. Öznitelikleri hedeften en başta ayırmak sonraki öznitelik dönüşümlerinin hedefe dokunmasını veya hedefi sızdırmasını önler. `.iloc` aracılığıyla $0$ tabanlı konumsal dilimleme kullanıldığında `data.iloc[:, :3]` ilk üç sütunu ve `data.iloc[:, 3]` dördüncü sütunu seçer:

<!--en:f2898d23-->
Konumsal dilimleme özlüdür; ancak üretim iş hatlarında araya eklenen veya sırası değiştirilen bir CSV sütunu `data.iloc[:, 3]` ifadesinin sessizce yanlış hedefi seçmesine neden olur; ada göre seçim yapmak (`targets = data['Price']` ve `inputs = data.drop(columns='Price')`) bu riski ortadan kaldırır (Alıştırma 1).

<!--en:6f99219b-->
## Temizleme ve Kodlama

<!--en:5e41f017-->
### Eksik Değerler

<!--en:bfbfb570-->
Sensörler devre dışı kaldığında, anket katılımcıları soruları atladığında veya geçmiş kayıtlar tutulmadığında eksik değerler olağan biçimde ortaya çıkar. `.isna()` metodunu `.sum()` ile zincirlemek her sütundaki eksik elemanları sayar (`True` değeri $1$ sayılır):

<!--en:46ff9ca1-->
Her biri kendine özgü istatistiksel ödünleşime sahip üç strateji standarttır (:numref:`fig_pandas_missing`):

<!--en:1512aa37-->
* **Silme**, eksik değer içeren her satırı (veya sütunu) atar. Gerçekleştirmesi zahmetsizdir; ancak veriden ödün verir ve değerler tamamen rastgele eksik olmadığında (örneğin stüdyo daireler oda sayısını orantısız biçimde boş bırakıyorsa) geriye kalan örneklemi yanlı hale getirir.

<!--en:b41df4a5-->
* **Eksik değer atama** (imputation), her `NaN` elemanını sütun ortalaması veya ortancası gibi bir tahminle değiştirerek sütunun görünür yayılımını daraltan yaklaşıklıklar koyma pahasına her satırı korur.

<!--en:34d313dd-->
* **Eksiklik göstergeleri**, eksik değer atamayı her elemanın başlangıçta eksik *olup olmadığını* kaydeden ek bir ikili ($0/1$) sütunla eşleştirir; böylece atama yapılan her sütun için bir ek öznitelik bedeliyle modelin bilgi taşıyan eksiklikten yararlanmasına olanak tanır (örneğin bildirilmeyen oda sayıları çoğunlukla lüks malikânelerde görülüyorsa).

<!--en:31a6c28a-->
![`NumRooms` sütununun ilk dört satırında eksik bir oda sayısını ele almanın üç yolu. Silme satırı düşürür. Eksik değer atama gözlemlenen yedi sayımın ortalaması olan $23/7 \approx 3.29$ değerini doldurur. Eksiklik göstergesi ise aynı ortalamayı doldurur ve boşluğun nerede olduğunu kaydeden bir sütun ekler.](../img/pandas-missing.svg)

<!--en:39da6f9d-->
On evlik tablomuzda satır silme (`inputs.dropna()`) geriye çok az veri bırakır:

<!--en:da798ae3-->
Eksik satırları düşürmek $10$ evimizin $6$ tanesini (veri kümesinin $60\%$ kadarını) attığı için bunun yerine eksik değer atama yapıyoruz. `inputs.fillna(inputs.mean(numeric_only=True))` çağrısı, `RoofType` metin sütununu bir sonraki kategorik adıma bırakırken her sayısal `NaN` değerini o sütunun gözlemlenen elemanlarının ortalamasıyla değiştirir (aykırı değerler ortalamayı çarpıttığında ortanca tercih edilir):

<!--en:70c74629-->
Satır $1$, $4$ ve $8$ artık gözlemlenen yedi oda sayısının ortalaması olan $23/7 \approx 3.285714$ değerini tutar. Hiçbir fiziksel evin $3.29$ odası yoktur; atanan ortalama yansız bir istatistiksel yer tutucu işlevi görür.

<!--en:787d4116-->
### Kategorik Öznitelikler

<!--en:8bb77bde-->
Eksik elemanlar ayrı bir durum olarak dahil edildiğinde `RoofType` üç sırasız kategoriye ayrılır: `Slate`, `Tile` veya `NaN`. $\textrm{Slate} = 0$, $\textrm{Tile} = 1$ ve $\textrm{missing} = 2$ gibi tekil tam sayı kodları atamak, özniteliklerin herhangi bir doğrusal birleşimini `Tile` kategorisini `Slate` ile kaydedilmemiş bir çatı arasında tam yarı yolda görmeye zorlayarak yapay bir metrik ve sıralama dayatırdı.

<!--en:8b5673cf-->
*One-hot kodlama* (*kukla değişken kodlaması*), $k$ kategorili bir sütunu $k$ adet ikili ($0/1$) gösterge sütunuyla değiştirip etkin kategorinin elemanını $1.0$ ve diğer $k - 1$ elemanı $0.0$ yaparak bu tuzaktan kaçınır. `pandas` içinde `pd.get_dummies`, sayısal sütunlara dokunmadan tüm dizge/kategorik sütunları kodlar; `dummy_na=True` açık bir `RoofType_nan` eksiklik göstergesi ekler ve `dtype=float` Boole değerleri yerine $0.0/1.0$ kayan nokta sayılarını saklar:

<!--en:cc29cb56-->
Her satırda `RoofType_Slate`, `RoofType_Tile` ve `RoofType_nan` toplamı $1.0$ olur (bu da sabit bir kesişim ek girdisinin yanında bir sütunu fazlalık haline getirir; benzer biçimde eksik değeri olmayan iki durumlu bir sütun yalnızca tek bir $0/1$ göstergesine ihtiyaç duyar). One-hot kodlama mütevazı kategori sayılarına uygundur; buna karşılık on binlerce kategorili sütunlar (posta kodları, kullanıcı kimlikleri veya sözcük dağarcığındaki sözcükler gibi) bunun yerine öğrenilebilir yoğun *gömmelere* eşlenir (:numref:`sec_rnn`).

<!--en:17fe6280-->
## Ölçekleme ve Dönüştürme

<!--en:06d1b556-->
### Standartlaştırma

<!--en:93ec79f7-->
`inputs` içindeki her sütun artık sayısal olsa da `NumRooms` ve `Area` birbiriyle uyumsuz ölçüm ölçeklerinde yaşar: ham birimlerde $2$ odalık bir fark sayısal olarak $3$ fit kareden küçüktür. Ölçeklenmemiş taban alanı Öklid uzaklıklarına ve ağırlık cezalarına baskın çıkar; ayrıca :numref:`sec_linear_scratch` ve :numref:`chap_optimization` içinde göreceğimiz üzere büyüklük mertebelerine yayılan ölçek farkları kayıp yüzeyini gradyan inişini yavaşlatan dar vadilere dönüştürür.

<!--en:bae88d00-->
*Standartlaştırma* (*z-puanı normalleştirmesi*), her $x$ elemanını şu ifadeye eşleyerek sürekli öznitelikleri ortak bir ölçeğe getirir:

<!--en:91bd0bce-->
burada $\mu$ sütunun örneklem ortalaması ve $\sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$ örneklem standart sapmasıdır (Bessel düzeltmesindeki $n - 1$ paydası :numref:`sec_prob` içinde türetilir). Standartlaştırılmış her sütunun ortalaması $0$ ve standart sapması $1$ olur; alan ister fit kare ister metrekare cinsinden kaydedilmiş olsun gözlemleri birimsiz standart sapmalar cinsinden ölçer. One-hot göstergelerimiz zaten $\{0, 1\}$ kümesinde yer aldığından yalnızca `['NumRooms', 'Area']` sütunlarını standartlaştırıyoruz:

<!--en:6aa7ee4b-->
Satır $6$ ($5$ oda, $2{,}600$ fit kare) artık her iki boyutta da ortalamanın yaklaşık $1.7$ ile $1.9$ standart sapma üzerinde $(1.89, 1.70)$ olarak okunurken, satır $1$, $4$ ve $8$ içindeki ortalamayla atanmış üç oda sayısı $0.0$ değerinde durur. :numref:`fig_pandas_imputation_spread` içinde gösterilen yan etkiye dikkat edin: atanan üç satırı $\mu$ değerine yerleştirmek $\sigma$ payına sıfır eklerken $n$ değerini $7$ sayısından $10$ sayısına çıkarır; böylece oda sayısı standart sapmasını $1.11$ değerinden $0.91$ değerine küçültür ve gözlemlenen $z$-puanlarını şişirir (satır $6$ üzerinde $1.54$ değerinden $1.89$ değerine).

<!--en:4b779329-->
![Ortalama atamasından önce ve sonra oda sayıları. Atanan üç sayım da (turuncu sütunlar) gözlemlenen yedi sayımın $\mu$ ortalamasına iner; dolayısıyla sütun geldiği veriye göre daha dar bir yayılım gösterir ve standart sapması $1.11$ değerinden $0.91$ değerine düşer.](../img/pandas-imputation-spread.svg)

<!--en:d1b9fb70-->
Bir veri kümesi *eğitim kümesi* ve *test kümesi* olarak her bölündüğünde tek bir yöntemsel kural hayati önem taşır: **eksik değer atama ortalama veya ortancaları, kategori sözcük dağarcıkları ve standartlaştırma $(\mu, \sigma)$ parametreleri dahil tüm ön işleme istatistikleri yalnızca eğitim kümesi üzerinde hesaplanmalı** ve test kümesine değiştirilmeden uygulanmalıdır (:numref:`fig_pandas_leakage`). İstatistikleri birleşik veri kümesi üzerinde hesaplamak ayrılmış test bölümünden eğitime bilgi sızdırır (*veri sızıntısı*) ve test puanlarını yapay olarak şişirir; bu kuralı :numref:`sec_kaggle_house` içinde tam bir emlak kıyaslamasında uyguluyoruz (ayrıca bkz. Alıştırma 4).

<!--en:ade36895-->
![Uydurma ve bölme sırası. (a) Tüm satırlar üzerinde hesaplanan istatistikler test kümesini önceden görmüştür, bu yüzden test puanı aşırı iyimser çıkar. (b) Yalnızca eğitim ayrımı üzerinde hesaplanan istatistikler her iki ayrıma da değiştirilmeden uygulanır ve test kümesi görülmemiş kalır.](../img/pandas-leakage-split.svg)

<!--en:086d9872-->
### Tensörlere Dönüştürme

<!--en:8ece07d9-->
Son olarak `.to_numpy(dtype='float32')`, temizlenen sütunları (pandas varsayılanı olan `float64` türünden aşağı dönüştürerek) çerçevemizin tensör kurucusuna hazır bitişik 32 bitlik kayan nokta NumPy dizileri olarak çıkarır (:numref:`sec_ndarray`):

<!--en:d59833f0-->
`X` öznitelik matrisinin şekli `(10, 5)` ($10$ ev çarpı standartlaştırılmış $2$ sayısal öznitelik artı $3$ çatı türü göstergesi) ve `y` hedef vektörünün şekli `(10,)` olup ikisi de `float32` türündedir. Üretim iş hatları bu aşamaya ulaşmadan önce genellikle birden çok ilişkisel tabloyu birleştirir ve bozuk kayıtları veya nöbetçi kodları (bilinmeyen bir koordinat için `-9999` gibi) tarar; bir $\mathbf{X}$ tasarım matrisinde birleştirildikten sonra veriler bir sonraki bölümün doğrusal cebir işlemlerine akar.

<!--en:30ac03ff-->
## Özet

<!--en:ce69806d-->
Gerçek dünyadaki tablo veri kümeleri neredeyse her zaman eksik değerler, kategorik metin alanları ve birbirinden çok farklı ölçeklerde ölçülmüş sayısal sütunlarla gelirken sinir ağları temiz `float32` tensörleri gerektirir. `pandas` kullanarak `read_csv` ile CSV dosyalarını bir DataFrame tablosuna yükler, `info()` ve `describe()` ile sütun türlerini, eksik değer sayılarını ve değer dağılımlarını inceler ve daha en başta hedef sütununu girdi özniteliklerinden ayırırız. Eksik değerler silme, eksik değer atama (sayısal boşlukları eğitim kümesi ortalaması veya ortancasıyla doldurma gibi) ya da eksiklik göstergesi sütunları aracılığıyla ele alınabilir. Sırasız kategorik sütunlar yapay bir sayısal sıra uydurmaktan kaçınmak için one-hot kodlama (`get_dummies`) yoluyla ikili ($0/1$) gösterge sütunlarına dönüştürülür; sürekli sayısal sütunlar ise yalnızca eğitim ayrımı üzerinde hesaplanan istatistikler kullanılarak sıfır ortalama ve birim varyansa ($x \mapsto (x - \mu)/\sigma$) standartlaştırılır. Son olarak `.to_numpy(dtype='float32')` temizlenen DataFrame nesnesini doğrudan derin öğrenme çerçevesi tensörlerine bağlar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:9dff5489-->
1. [code] **Sütunları konuma karşı ada göre seçme.** Bu bölümde `data.iloc[:, :3]` ve `data.iloc[:, 3]` kullanarak `data` tablosunu tam sayı konumuna göre özniteliklere ve hedeflere ayırdık. `house_tiny.csv` dosyasının güncellenmiş bir sürümünün `Area` ile `Price` arasına yeni bir `YearBuilt` sütunu eklediğini varsayın.
    1. Güncellenmiş dosyada `data.iloc[:, :3]` ve `data.iloc[:, 3]` konumsal bölmesi `inputs` ve `targets` içine neleri yerleştirir? Bu bölümdeki sonraki kod satırlarından herhangi biri bir istisna fırlatır mı, yoksa iş hattı sessizce yanlış hedefi tahmin etmek üzere bir model mi eğitir?
    1. Sütun sırasından veya yeni eklenen özniteliklerden bağımsız olarak `targets` değişkeninin her zaman `Price` sütununu çıkarması ve `inputs` tablosunun diğer tüm sütunları koruması için öznitelik/hedef ayrımını sütun adlarını kullanarak (örneğin `data['Price']` ve `data.drop(...)` aracılığıyla) yeniden yazın. Ayrıntılar için [veri indeksleme ve seçme](https://pandas.pydata.org/docs/user_guide/indexing.html) hakkındaki pandas kullanıcı kılavuzuna başvurun.

<!--en:cf8fb6ba-->
1. [code] **Eksik değer atama stratejilerini karşılaştırma.** `NumRooms` içindeki eksik elemanları üç farklı şema altında tamamlayın: (i) ortalama ataması, (ii) ortanca ataması ve (iii) ikili bir `NumRooms_isna` gösterge sütunuyla desteklenmiş ortalama ataması.
    1. Hem ortalama ataması hem de ortanca ataması için doldurulmuş `NumRooms` sütununun örneklem ortalamasını ve örneklem standart sapmasını hesaplayın, bunları başlangıçta gözlemlenen $7$ değerin ortalama ve standart sapmasıyla karşılaştırın ve standart sapmanın neden o yönde değiştiğini açıklayın.
    1. Daha büyük bir emlak veri kümesinde `NumRooms` değerinin çoğunlukla lüks malikâneler için bildirilmediğini varsayın. Yalnızca ortalama ataması kullanıldığında model bu malikâneler için hangi oda sayısını görür? Doğrusal bir modelin (fiyatı girdi sütunlarının ağırlıklı toplamı artı bir ek girdi olarak tahmin eden model) bu sistematik düşük tahmini telafi etmek için ek `NumRooms_isna` gösterge sütununu nasıl kullanabileceğini açıklayın.
    1. Üç yöntemin (silme, tek başına ortalama ataması ve göstergeli atama) değerlerin eksik kalmasına yol açan mekanizma hakkında hangi istatistiksel varsayımı yaptığını açıkça belirtin.

    *Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), Alıştırma 2 kaynağından uyarlanmıştır.*

<!--en:ff4bddec-->
1. **Yüksek kardinaliteli kategorik öznitelikler.** One-hot kodlama, $k$ farklı kategorisi olan kategorik bir sütunu $k$ ikili sütuna (`dummy_na=True` ile $k + 1$ sütuna) genişletir.
    1. $n = 10^6$ evden oluşan bir tablonun eksik değer içermeyen ve $k = 10^4$ farklı posta koduna sahip bir `ZipCode` sütunu barındırdığını varsayın. Elde edilen one-hot kodlanmış matris 64 bitlik kayan nokta (`float64`) biçiminde yoğun olarak saklanırsa kaç gigabayt yer kaplayacağını hesaplayın ve elemanlarının kaçta kaçının sıfırdan farklı olduğunu belirtin.
    1. Tablonun ayrıca her bir satır için tekil bir tanımlayıcı dizge içeren `ListingID` sütunu barındırdığını varsayın. `ListingID` sütununu ele almanın olası üç yolunu karşılaştırın: (i) one-hot kodlama, (ii) her kimliği öğrenilebilir bir gömme vektörüne eşleme ve (iii) sütunu tamamen düşürme. Her yöntem altında bir model `ListingID` sütunundan, `ListingID` değeri eğitim kümesinde hiç görünmemiş yeni listelenen bir eve genelleme yapacak ne öğrenebilir? Hangi yöntemi seçmelisiniz?

    *Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), Alıştırma 3 kaynağından uyarlanmıştır.*

<!--en:25e0610d-->
1. [code] **Veri sızıntısını nicelendirme.** Ana metinde tüm $10$ satır üzerinden hesaplanan örneklem ortalamasını ve standart sapmayı kullanarak eksik `NumRooms` elemanlarını tamamladık ve `NumRooms` ile `Area` sütunlarını standartlaştırdık. Şimdi `data` tablosunu ilk $8$ satırdan oluşan bir eğitim kümesine (`data.iloc[:8]`) ve son $2$ satırdan oluşan bir test kümesine (`data.iloc[8:]`) bölün.
    1. Atama ortalaması ve standartlaştırma parametreleri ($\mu$ ve $\sigma$) *yalnızca $8$ eğitim satırı üzerinde* hesaplanacak biçimde ön işleme iş hattını yeniden çalıştırın ve ardından bu eğitim parametrelerini değiştirmeden hem eğitim ayrımını hem de test ayrımını tamamlamak ve standartlaştırmak için kullanın. Elde edilen standartlaştırılmış test satırlarını $\mu$ ve $\sigma$ tüm $10$ satırdan hesaplandığında bulunan değerlerle karşılaştırın.
    1. Tüm tablo tarifinde ayrılmış test evleri hakkındaki hangi bilginin eğitim özniteliklerine sızdığını tam olarak açıklayın.
    1. Kategorik veya sayısal bir özniteliğin tüm eğitim satırlarında sabit bir değer aldığını (dolayısıyla eğitim standart sapmasının $\sigma = 0$ olduğunu), ancak test satırlarında değiştiğini varsayın. Yalnızca eğitime dayalı $(x - \mu)/\sigma$ standartlaştırma formülü eğitim ve test ayrımlarında ne üretir ve dayanıklı bir ön işleme iş hattı sıfır varyanslı öznitelikleri nasıl ele almalıdır?

<!--en:c257ee4f-->
[Tartışmalar](https://d2l.discourse.group/t/28)

<!--en:57ef34d9-->
[Tartışmalar](https://d2l.discourse.group/t/29)

<!--en:0803c89b-->
[Tartışmalar](https://d2l.discourse.group/t/195)

<!--en:f86cdb85-->
[Tartışmalar](https://d2l.discourse.group/t/17967)

<!--en:c5c7fd28-->
Ham Tablo Verilerinden Temiz Tensörlere<br>**şema incelemesi · eksik veri mekanizmaları · one-hot kodlama · z-puanı standartlaştırması · veri sızıntısı**

<!--en:23c7040f-->
::: {.slide title="Ham Tablo Verileri Neden Doğrudan Bir Sinir Ağına Giremez?"}

<!--en:28312297-->
[Ön İşleme İş Hattı]{.kicker}

<!--en:50bae54b-->
- **Türdeş olmayan veri türleri ve boşluklar:** Gerçek dünya CSV kayıtları sayısal sütunları (`int64`, `float64`), serbest metin kategorik dizgelerini (`"Slate"`, `"Tile"`) ve kaydedilmemiş `NaN` elemanlarını bir arada barındırır; oysa tensör çekirdekleri yoğun ve türdeş kayan nokta tamponları gerektirir.

<!--en:c02a3a12-->
- **Uyumsuz ölçekler:** Konut fiyatı veri kümemizde `Area` ($\sim 10^3\text{ sq ft}$), `NumRooms` ($\sim 10^0$) değerinden yaklaşık $500\times$ daha büyüktür ve ölçeklenmeden bırakılırsa uzaklıkları ve gradyanları çarpıtır.

<!--en:914ad08b-->
- **Kalıp kod değil, istatistiksel muhakeme:** Her ön işleme tercihi (`NaN` değerlerini silmek veya atamak, tam sayı veya one-hot kodlama, tüm tablo veya eğitim ayrımı üzerinden ölçekleme), sonraki modelin ne öğrenebileceği üzerine açık bir istatistiksel varsayım koyar.

<!--en:154cefe4-->
::: {.slide title="Ham CSV Kayıtlarını Bir DataFrame İçine Aktarma" layout="tall-output"}

<!--en:3f392d64-->
[Tablo Verisi Yükleme]{.kicker}

<!--en:943e21a3-->
- **Düz metin tablo depolaması:** Virgülle ayrılmış değerler (CSV) dosyaları virgülle ayrılmış alanlarla her satırda bir kayıt saklar; ardışık virgüller arasındaki boş alanlar (örneğin `,Tile,2100,290000`) kaydedilmemiş ölçümleri gösterir.

<!--en:324be320-->
- **Otomatik nöbetçi ayrıştırma:** `pd.read_csv` metin dosyasını adlandırılmış ve türleri belirlenmiş sütunlara sahip 2B bir `DataFrame` nesnesine ayrıştırır ve boş elemanları `NaN` (*sayı değil*) ile değiştirir.

<!--en:c90e1699-->
- **Çalışma veri kümesi (`house_tiny.csv`):** `NumRooms`, `RoofType`, taban alanı `Area` (fit kare ölçümlü) ve satış fiyatı `Price` (ABD doları) kaydeden 10 konut satışı.

<!--en:e8ae1235-->
::: {.slide title="Şema Türlerini ve Özet İstatistikleri Denetleme"}

<!--en:7722b2cd-->
[Keşifsel İnceleme]{.kicker}

<!--en:862ac963-->
- **`data.info()` bir IEEE 754 etkisini ortaya koyar:** Oda sayıları tam sayı olsa da standart tam sayı dizileri kayan noktalı `NaN` bit örüntüsünü temsil edemediği için `NumRooms` sütunu `float64` türüne yükseltilir.

<!--en:7125bf5b-->
| Sütun | Boş olmayan | Veri türü | Ön işleme rolü |

<!--en:39fc4178-->
| `NumRooms` | 7 / 10 | `float64` | Sürekli öznitelik (3 `NaN`) |

<!--en:07564b2a-->
| `RoofType` | 6 / 10 | `str` | Kategorik öznitelik (4 `NaN`) |

<!--en:a7c3cb0d-->
| `Area` | 10 / 10 | `int64` | Sürekli öznitelik (boşluksuz) |

<!--en:ec418802-->
| `Price` | 10 / 10 | `int64` | Gözetimli hedef etiketi $y$ |

<!--en:a9351fa4-->
- **`data.describe()` gözlemlenen elemanlar arasındaki ölçek farklarını ortaya çıkarır** ($\bar{x}_{\text{Area}} = 1{,}654\text{ sq ft}$ ile $\bar{x}_{\text{Rooms}} = 3.29$ karşılaştırması):

<!--en:f2899e05-->
::: {.slide title="Önce Girdi Özniteliklerini (X) Hedef Etiketlerden (y) Ayırma"}

<!--en:16837912-->
[İş Hattı Hijyeni]{.kicker}

<!--en:1be0cf1d-->
- **$X$ dönüşümünden önce $y$ hedefini yalıtın:** Hedef istatistiklerinin hiçbir zaman $\mathbf{X}$ içine sızmaması için eksik değer atama veya ölçekleme *öncesinde* öznitelikleri `Price` hedefinden ayırın.

<!--en:1f4bdf0a-->
- **Konuma göre değil, sütun adına göre seçin:** `data.drop(columns='Price')`, `.iloc[:, :3]` dilimlemesini bozacak üst akış şema değişikliklerine karşı dayanıklıdır.

<!--en:f6a66b75-->
::: {.slide title="Eksik Değerleri Tanılama: Satır Silme Neden Tehlikelidir?"}

<!--en:029aa6b8-->
[Eksik Veri]{.kicker}

<!--en:42124db4-->
- **Boşlukları sayma (`isna().sum()`):** Sütun başına Boole eksiklik maskesini toplar (`NumRooms`: 3 eksik, `RoofType`: 4 eksik).

<!--en:97a15f12-->
- **Pratikte `dropna()` neden başarısız olur:**
  1. **Örneklem kaybı:** Eksik satırları düşürmek (`inputs.dropna()`) **10 evden yalnızca 4 tanesini** tutarak veri kümemizin $60\%$ kadarını atar.
  2. **Seçim yanlılığı:** Değerler tamamen rastgele eksik *olmadığında* (örneğin stüdyo daireler veya lüks malikâneler oda sayılarını orantısız biçimde boş bıraktığında), satır silme geriye kalan örneklemi yanlı hale getirir.

<!--en:1897840c-->
::: {.slide title="Sayısal Eksik Değer Atama ve Eksiklik Göstergesi Öznitelikleri" layout="tall-output"}

<!--en:4346bc26-->
[Eksik Değer Atama Stratejileri]{.kicker}

<!--en:6c7ea474-->
- **Ortalama / ortanca ataması:** Sayısal `NaN` boşluklarını $\mu_{\text{Rooms}} \approx 3.29$ ile doldurur; ancak atanan satırları $\mu$ noktasında yığmak örneklem yayılımı $\sigma$ değerini küçültür ($1.11 \to 0.91$).

<!--en:c4fe4c52-->
- **Eksiklik göstergesi (`is_na`):** İkili bir $0/1$ bayrağı eklemek, kaydedilmemiş değerler sinyal taşıdığında (örneğin lüks malikâneler) doğrusal ağırlıkların tahminleri kaydırmasına olanak tanır.

<!--en:cb211df0-->
::: {.slide title="Kategorik Öznitelikleri Dik One-Hot Vektörler Olarak Kodlama"}

<!--en:5d81bef2-->
[Kategorik Gösterim]{.kicker}

<!--en:66855c8b-->
- **Tam sayı kimlikler sırasız kategorilerde neden başarısız olur:** $\textrm{Slate}=0, \textrm{Tile}=1, \textrm{missing}=2$ atamak her $\mathbf{x}^\top \mathbf{w}$ doğrusal katmanını `Tile` değerini `Slate` ile kaydedilmemiş bir çatının tam ortasında görmeye zorlayarak yapay bir sıralama ve metrik uzaklık uydurur.

<!--en:09097672-->
- **$\mathbb{R}^K$ uzayında one-hot taban vektörleri:** `pd.get_dummies(..., dummy_na=True, dtype=float)`, $K$ kategoriyi (özel bir eksiklik kanalı olarak `RoofType_nan` dahil) $K$ adet dik $0/1$ sütununa açar ve her kategoriyi eşit $\sqrt{2}$ Öklid uzaklığına yerleştirir.

<!--en:82d11788-->
::: {.slide title="Genişletilmiş One-Hot Tablosu ve Yüksek Kardinalite Sınırları"}

<!--en:5d81bef2-2-->
[Kategorik Gösterim]{.kicker}

<!--en:bbab1b72-->
- **Satır toplamı değişmezi:** Her satırda `Slate + Tile + nan = 1.0` eşitliği sağlanır ve kategoriler $\mathbb{R}^K$ uzayının dik köşelerine yerleşir.

<!--en:26c8db4b-->
- **Yüksek kardinalite sınırı:** $K = 50{,}000$ posta kodu veya belirteç için one-hot vektörlerin $99.99\%$ kadarı sıfırdır; bunun yerine öğrenilen $\mathbf{E} \in \mathbb{R}^{K \times d}$ ($d \ll K$) **gömmelerini** kullanın.

<!--en:50b159e5-->
::: {.slide title="Genişletilmiş One-Hot Tablosu (Devamı)"}

<!--en:78544ca5-->
[Kodda One-Hot Kodlama]{.kicker}

<!--en:812643a6-->
`dummy_na=True` seçeneğiyle `pd.get_dummies`, `NaN` dahil her `RoofType` kategorisine kendi $0/1$ sütununu verir:

<!--en:eedb1bec-->
::: {.slide title="Öznitelik Ölçekleme: Ölçeklenmemiş Birimler Optimizasyonu Neden Bozar?"}

<!--en:0cbb6873-->
[Standartlaştırma]{.kicker}

<!--en:d80d0a60-->
- **Birim uyuşmazlığı:** Ham birimlerde $\Delta\text{Area} = 3\text{ sq ft}$ değişimi $\Delta\text{NumRooms} = 2\text{ rooms}$ değişimini gölgede bırakarak Öklid uzaklıklarını, $L_2$ ağırlık sönümünü ve gradyanları çarpıtır.

<!--en:416262fe-->
- **Kötü koşullu vadiler:** $500\times$ büyüklüğündeki bir ölçek farkı $\nabla^2 \mathcal{L}$ kayıp Hesse matrisini uzatarak gradyan inişini çok küçük bir öğrenme oranında zikzak çizmeye zorlar.

<!--en:8bdbd096-->
- **Z-puanı standartlaştırması** her sürekli sütunu **ortalama $0$** ve **birim varyans ($1$)** olacak biçimde merkezler:
  $$z_i = \frac{x_i - \mu}{\sigma}, \qquad \sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$$

<!--en:15459e60-->
::: {.slide title="İkili Göstergeleri Korurken Sürekli Öznitelikleri Standartlaştırma"}

<!--en:bb0c84a3-->
[Kodda Standartlaştırma]{.kicker}

<!--en:fdf2f195-->
- **Yalnızca sürekli öznitelikleri ölçekleyin:** İkili varlık/yokluk anlambiliminin bozulmaması için `RoofType_*` one-hot sütunlarını $\{0.0, 1.0\}$ üzerinde olduğu gibi bırakırken yalnızca `['NumRooms', 'Area']` sütunlarını standartlaştırıyoruz.

<!--en:51435f5d-->
- **$z$-puanlarını yorumlama:** Satır 6 (5 oda, $2{,}600\text{ sq ft}$) $(+1.89, +1.70)$ değerlerine eşlenerek evin her iki boyutta da ortalamanın $\approx 1.7\text{--}1.9\sigma$ üzerinde yer aldığını gösterir.

<!--en:c9a33a59-->
- **Atanan elemanlar $0$ değerine eşlenir:** Satır 1, 4 ve 8 $\mu_{\text{Rooms}}$ ile doldurulduğundan standartlaştırılmış oda sayıları özdeş olarak $0.0$ olur.

<!--en:2fbd5b98-->
::: {.slide title="Sürekli Öznitelikleri Standartlaştırma (Devamı)"}

<!--en:e7dff884-->
[Standartlaştırılmış Tablo]{.kicker}

<!--en:e427e2e3-->
`NumRooms` ve `Area` artık $z$-puanlarını tutarken `RoofType_*` göstergeleri $0/1$ değerlerini korur:

<!--en:74bfef84-->
::: {.slide title="Ön İşlemenin Altın Kuralı: Eğitimde Uydur, Testte Uygula"}

<!--en:f4309661-->
[Yöntemsel Değişmez]{.kicker}

<!--en:f153de7e-->
- **Sızıntı nasıl gerçekleşir:** Bölme işleminden önce tüm tablo üzerinde atama ortalamalarını, kategori şemalarını veya $(\mu, \sigma)$ değerlerini hesaplamak test dağılımı istatistiklerini eğitim özniteliklerine sızdırır.

<!--en:b2a0f2ac-->
- **Yalnızca $\mathcal{D}_{\text{train}}$ üzerinde uydurun:** $(\mu_{\text{train}}, \sigma_{\text{train}})$ parametrelerini dondurun ve $\mathcal{D}_{\text{val}}$ ile $\mathcal{D}_{\text{test}}$ kümelerine değiştirilmeden uygulayın.

<!--en:e553fc66-->
- **Sıfır varyans koruması:** $\sigma_{\text{train}} = 0$ ise sıfıra bölmeyi önlemek için $\sigma \leftarrow \max(\sigma, \epsilon)$ alt sınırını uygulayın.

<!--en:8c492ec8-->
::: {.slide title="Kavram Kontrolü: Veri Sızıntısını ve Kodlama Hatalarını Yakalama"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:ff3db804-->
Her ön işleme kod parçasındaki istatistiksel veya sistemsel hatayı belirleyin:

<!--en:8ae1abc8-->
1. **Kod parçası A:** Önce tüm DataFrame tablosunu `df[num] = (df[num] - df[num].mean()) / df[num].std()` ile standartlaştırın, ardından `train, test = df.iloc[:800], df.iloc[800:]` ile bölün.

<!--en:f41ce3e3-->
2. **Kod parçası B:** `Neighborhood` (`"Downtown"`, `"Suburb"`, `"Rural"`) sütununu $\hat{y} = \mathbf{x}^\top \mathbf{w} + b$ doğrusal regresyon modeline vermeden önce `0, 1, 2` tam sayıları olarak kodlayın.

<!--en:ab960894-->
3. **Kod parçası C:** `"Slate"` değeri `train_df` içinde geçtiği fakat `test_df` içinde hiç geçmediği halde `pd.get_dummies(train_df)` ve `pd.get_dummies(test_df)` çağrılarını birbirinden bağımsız yapın.

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:357fefc8-->
1. **Veri sızıntısı:** $800\ldots N$ aralığındaki test satırları $\mu$ ve $\sigma$ değerlerini etkilemiştir. `mu, sigma` parametrelerini yalnızca `train` üzerinde hesaplayın, ardından hem `train` hem de `test` kümelerini bu eğitim parametreleriyle dönüştürün.

<!--en:449bb554-->
2. **Yapay metrik sıralama:** Tek bir $w_{\text{neigh}}$ ağırlığı $\hat{y}(\text{Suburb}) - \hat{y}(\text{Downtown}) = \hat{y}(\text{Rural}) - \hat{y}(\text{Suburb})$ eşitliğini dayatır. Bunun yerine one-hot kodlama kullanın.

<!--en:c6f50498-->
3. **Öznitelik boyutu uyuşmazlığı:** `test_df` içinde `RoofType_Slate` sütunu eksik kalır ve matris çarpımı sırasında şekil uyuşmazlığına (veya yanlış hizalanmış ağırlıklara) yol açar. `test_df` sütunlarını `train_df` sütunlarına göre hizalayın.

<!--en:ee7b98bb-->
::: {.slide title="Temiz DataFrame Tablolarını Bitişik float32 Tensörlerine Bağlama"}

<!--en:c7e41231-->
[Tensör Dönüşümü]{.kicker}

<!--en:fe14a989-->
- **`float64` $\to$ `float32` aşağı dönüşümü:** Pandas varsayılan olarak 64 bitlik kayan nokta (8 B) veya karma `bool`/`object` sütunları kullanır; `.to_numpy(dtype='float32')` belleği yarıya indirir (4 B) ve GPU katman ağırlıklarıyla eşleşir.

<!--en:09027f43-->
::: {.slide title="Özet: Dağınık Tablolardan Modele Hazır Tasarım Matrislerine"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:54c2f27e-->
| Ön işleme aşaması | pandas / çerçeve aracı | İstatistiksel amaç | Üretim ve sızıntı değişmezi |

<!--en:a8e48da4-->
| **Şema ve ölçek denetimi** | `df.info()`, `df.describe()` | `NaN` kayan nokta yükseltmesini, metin sütunlarını ve ölçek farklarını saptama | Modellemeden önce dağılımları ve nöbetçi kodları inceleyin |

<!--en:29abff42-->
| **Hedef yalıtımı** | `df.drop(columns='Price')`, `df['Price']` | $\mathbf{X}$ tasarım matrisini $\mathbf{y}$ hedef etiketlerinden ayırma | Kırılgan `.iloc` konumları yerine her zaman sütun adına göre seçin |

<!--en:92d5bde1-->
| **Eksik sayısal değerler** | `fillna(train_mean)` + `isna()` bayrağı | Seçim yanlılığı olmadan satırları koruma; eksiklik sinyalini yakalama | Atama ortalama/ortancasını **yalnızca $\mathcal{D}_{\text{train}}$** üzerinde uydurun |

<!--en:31b2cb67-->
| **Sırasız kategoriler** | `pd.get_dummies(..., dummy_na=True)` | $K$ kategoriyi $\mathbb{R}^K$ içindeki dik taban vektörlerine eşleme | Kategori şemasını **$\mathcal{D}_{\text{train}}$** üzerinde kilitleyin; $K \gg 10^2$ ise gömme kullanın |

<!--en:eba388f1-->
| **Sürekli ölçekleme** | $(x - \mu_{\text{train}}) / \sigma_{\text{train}}$ | Öznitelik birimlerini eşitleme ($\mu=0, \sigma=1$); kayıp eğriliğini koşullandırma | $(\mu, \sigma)$ değerlerini **yalnızca $\mathcal{D}_{\text{train}}$** üzerinde uydurun; $0/1$ one-hot sütunları ölçeklemeyin |

<!--en:cdf9598c-->
| **Tensör oluşturma** | `tensor(df.to_numpy(dtype='float32'))` | Türdeş olmayan sütunları bitişik `float32` tamponuna paketleme | `(N, D)` öznitelik ve `(N,)` hedef şekillerini doğrulayın |
