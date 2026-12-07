<!--en:abc623fb-->
# Naif Bayes

<!--en:2528f4d3-->
:numref:`sec_softmax_concise` içinde, görüntü verildiğinde etiketin olasılığı üzerinde doğrudan gradyan inişi çalıştırarak Fashion-MNIST üzerinde softmax regresyonunu eğittik. Bu uyum 7850 parametre üretti (her piksel ve sınıf için bir ağırlık, artı on kayma terimi), yaklaşık %83 doğruluğa ulaştı ve :numref:`sec_classification` içindeki kalibrasyon denetimini geçti. Ancak bir sınıflandırıcı kurmanın tek yolu gradyan inişi değildir. Bunun yerine her sınıfın kendi görüntülerini nasıl ürettiğini, tipik bir palto veya sandaletin neye benzediğini yakalayacak biçimde betimleyebilir ve bu betimlemeyi Bayes kuralının bir tahmine tersine çevirmesine izin verebiliriz. Bu alternatif ne kadar iyi çalışır ve onu seçmekle neden vazgeçeriz?

<!--en:1430b057-->
İlk engel ölçektir. Paltoların nasıl göründüğünü betimlemek, olası her resme bir olasılık atamak demektir. Her pikseli tek bir bite (boyalı veya boş) indirgesek bile, gözlemlenebilir evrendeki atomlardan çok daha fazla olası $28\times28$ resim varken elimizde yalnızca 60 000 eğitim görüntüsü bulunur. *Naif Bayes* sınıflandırıcısı bu engeli tek bir cesur varsayımla aşar: sınıf bilindiğinde öznitelikler birbirleri hakkında bize hiçbir şey söylemez.

<!--en:50359633-->
Bu fikir Maron'un belgeleri içerdikleri sözcüklere göre ayırma üzerine erken dönem çalışmalarına kadar uzanır :cite:`Maron.1961` ve 1990'ların spam filtrelerine güç vermiştir :cite:`Sahami.Dumais.Heckerman.ea.1998`. Bağımsızlık varsayımı altında bir spam filtresinin yalnızca her sözcüğün spam ile sıradan e-postalarda ne sıklıkla göründüğünü, bir giysi sınıflandırıcısının ise yalnızca her pikselin her sınıfta ne sıklıkla boyalı olduğunu bilmesi yeterlidir. Eğitim saymaya, tahmin ise çarpmaya indirgenir.

<!--en:5dfbbf4b-->
Naif Bayes, her sınıfın girdilerini nasıl ürettiğine ilişkin bir modelden kurulan en basit *üretici* sınıflandırıcıdır. Herhangi bir eniyileyici olmadan veri üzerinden tek bir geçişte uyum sağlar ve eksik öznitelikleri çarpanlarını düşürerek temiz biçimde ele alır. Bağımsızlık varsayımı gerçek dünya verilerinin çoğunda olduğu gibi görüntüler için de açıkça yanlıştır ve yanlış bir bağımsızlık varsayımının bir sınıflandırıcının kararlarına ve olasılıklarına ne yaptığını başka hiçbir model bu kadar net göstermez.

<!--en:052c1db3-->
Bu bölüm, ana bölümün örnek olay incelemesi işlevini görür. :numref:`sec_mdl-generalization-bounds` içindeki genelleme sınırlarından sonra buradaki matematik hafiftir; asıl değer, bölümün araçlarını tek bir somut model üzerinde bir araya getirmesinde yatar. Maksimum olabilirlik parametrelerini uydurur, bir Beta sonsalı bunları yumuşatır, bootstrap doğruluğuna bir hata çubuğu koyar ve bir güvenilirlik denetimi olasılıklarını sınar.

<!--en:f2b9cc2a-->
Aşağıdaki gerçekleştirim yalın NumPy kullanır; derin öğrenme çerçevesi yalnızca veri yükleyiciyi sağlar.

<!--en:f509a7a0-->
## Sınıflandırma İçin Bayes Kuralı

<!--en:baf7914a-->
Bir girdi verildiğinde bir etiketin olasılığına ulaşmanın iki yolu vardır. Kitabın önceki bölümlerinde bu olasılığı doğrudan öğrendik. Burada girdilerin bir modeli üzerinden dolaylı yolu izliyor, tam genellikte neden hesaplanamaz olduğunu görüyor ve sınıflandırıcıya adını veren varsayımla onu uygulanabilir kılıyoruz.

<!--en:23886dc9-->
### Üretici Yol

<!--en:55333ae3-->
Bir sınıflandırıcı bir $\mathbf x$ girdisine bir $y\in\{1,\ldots,K\}$ etiketi atar. Gerçek $p(y\mid\mathbf x)$ sonsal dağılımını (girdi verildiğinde her etiketin olasılığını) bilseydik en sık doğru çıkan karar kuralı yalnızca en olası etiketi seçerdi:

<!--en:2adc04ad-->
Fashion-MNIST için $K=10$ sınıf vardır. 784 pikselin her biri boyalı veya boş olarak kaydedilirse $\mathbf x$, $2^{784}$ ikili örüntüden biridir. $784\log_{10}2=236.0$ olduğundan bu yaklaşık $10^{236}$ farklı görüntü anlamına gelir. $p(y\mid\mathbf x)$ için bir arama tablosu her örüntü için bir satıra ihtiyaç duyardı ve 60 000 eğitim görüntüsü bunların neredeyse tamamını boş bırakır.

<!--en:78c00ee4-->
Bayes kuralı (:numref:`sec_mdl-joint-distributions`) sonsal olasılığı $p(y\mid\mathbf x)=p(\mathbf x\mid y)\,p(y)/p(\mathbf x)$ biçiminde yeniden yazar. Paydadaki $p(\mathbf x)$ değeri $y$'ye bağlı olmadığından maksimuma hangi sınıfın ulaştığını değiştiremez:

<!--en:804afcdf-->
Her sınıf için sınıflandırıcı, görüntünün o sınıf altında ne kadar olası olduğunu sınıfın genel olarak ne kadar yaygın olduğuyla çarpar. Bu $p(\mathbf x\mid y)\,p(y)$ çarpımına *Bayes payı* adını veririz. $K$ payı toplamlarına bölmek $p(\mathbf x)$ değerini geri kazandırır ve tam sonsal dağılımı verir.

<!--en:5e9fcc3d-->
Bu durum sınıflandırmayı iki geniş aileye ayırır. Bir *üretici sınıflandırıcı*, her sınıfın girdilerinin nasıl ortaya çıktığını modeller; $p(\mathbf x\mid y)$ sınıf koşullu dağılımını $p(y)$ önseliyle birleştirir ve ardından Bayes kuralını uygular. Bir *ayırt edici sınıflandırıcı* ise $p(y\mid\mathbf x)$ olasılığını doğrudan modeller ve girdilerin kendilerinin nasıl üretildiğini hiçbir zaman betimlemez; softmax regresyonu (:numref:`sec_softmax`) bunun en tipik örneğidir.

<!--en:d1524dfe-->
Bayes kuralının ölçeklenme sorununu çözmediğine haklı olarak itiraz edebilirsiniz: $p(\mathbf x\mid y)$ hâlâ $2^{784}$ örüntü üzerinde bir dağılımdır. Bu itiraz doğrudur ve olasılığın zincir kuralı birleşimsel patlamanın nerede yaşadığını tam olarak gösterir. Her seferinde bir özniteliği açarsak,

<!--en:cd96d3d4-->
Her çarpan önceki özniteliklerin tüm geçmişine koşullandırılır; dolayısıyla yalnızca son çarpan bile $2^{d-1}$ geçmiş üzerinde bir tablo gerektirir. Bir sonraki alt bölüm bu geçmişleri tamamen düşürür.

<!--en:01f7eb83-->
### Naif Varsayım

<!--en:2922b056-->
Gerçekçi bir veri kümesinden $p(\mathbf x\mid y)$ dağılımını tahmin etmek için çok daha az parametreye ihtiyacımız vardır. Naif varsayım yalın bir ifadeyle şunu söyler: giysi sınıfını öğrendiğimizde bir pikselin boyalı olduğunu bilmek diğer herhangi bir piksel hakkında bize ek hiçbir bilgi vermez. Sembollerle ifade edilirse öznitelikler *etiket verildiğinde koşullu bağımsızdır*; böylece zincir kuralındaki her çarpan kendi geçmişini unutur:

<!--en:346e9efb-->
İkili pikseller için her çarpan tek bir sayıyla belirlenir: $y$ sınıfında $i$. pikselin boyalı olma olasılığı. Kısıtsız bir $p(\mathbf x\mid y)$ sınıf başına $2^{784}-1$ serbest olasılık gerektirirken çarpanlarına ayrılmış model yalnızca $784$ olasılık gerektirir. Bu 784 sayının her biri sıradan bir frekanstır ve sınıf başına 6000 eğitim görüntüsü bunları en çok $0.5/\sqrt{6000}\approx0.0065$ standart hatayla tahmin eder (:numref:`sec_mdl-statistics`). Her iki model de sınıf önseli için ayrıca $K-1=9$ sayıya ihtiyaç duyar.

<!--en:56282045-->
Bu varsayımın tüm $d$ öznitelik üzerinde aynı anda geçerli bir bileşik koşul olduğuna dikkat edin; öznitelik çiftlerini denetlemek onu doğrulamak için yeterli değildir. Tek bir sınıf içinde $x_1$ ile $x_2$ özniteliklerinin bağımsız adil bitler olduğunu ve tam olarak biri $1$ olduğunda $1$ değerini alan $x_3=x_1\oplus x_2$ tanımlandığını varsayalım. Her öznitelik çifti bağımsızdır, ancak diğer iki öznitelik üçüncüyü tamamen belirler. Sonuç olarak $(1,1,1)$ örüntüsünün gerçek olasılığı $0$ iken üç marjinalin çarpımı ona $\tfrac18$ olasılık atar (Alıştırma :exref:`ex_mdl-naive-bayes-xor`).

<!--en:32dd066f-->
Her değişkenden doğrudan etkilediği değişkenlere bir ok çizilen yönlü bir çizge olarak gösterildiğinde bu çarpanlara ayırma bir yıldız oluşturur: $y$ etiketi her özniteliğin ebeveynidir ve öznitelikleri birbirine bağlayan hiçbir kenar yoktur (:numref:`fig_mdl-naive-independence`, sol). Öznitelikler arasındaki koşullu bağımlılıkları koruyan daha zengin bir model ise aralarına kenarlar ekler (sağ).

<!--en:a7cfdb0c-->
![Koşullu bağımsızlık yapıları. Sol: naif Bayes modelinde $y$ etiketi her özniteliğin ebeveynidir ve öznitelikleri birbirine bağlayan hiçbir kenar yoktur; bu yapı $p(\mathbf x\mid y)=\prod_i p(x_i\mid y)$ dağılımını temsil eder. Sağ: öznitelikler arasındaki koşullu bağımlılığı koruyan bir model aralarına kenarlar ekler.](../img/mdl-prob-naive-independence.svg)

<!--en:20a644af-->
:eqref:`eq_mdl-naive_assumption` çarpanlara ayırmasını Bayes kuralında yerine koymak *naif Bayes kuralını* verir :cite:`Maron.1961`:

<!--en:9a362235-->
Görüntüler için bu varsayım açıkça yanlıştır. Bir giysinin komşu pikselleri aynı kola veya aynı etek ucuna ait oldukları için birlikte boyalı ya da birlikte boştur. Aşağıda bu varsayımın Fashion-MNIST üzerinde ne kadar ağır biçimde bozulduğunu ve bu bozulmanın sınıflandırıcıya ne yaptığını ölçeceğiz.

<!--en:635cadee-->
### İki Sözcüklü Bir Spam Filtresi

<!--en:808a1cf3-->
784 piksele ölçeklemeden önce olası en küçük örneği elle çözelim. Yalnızca iki ikili özniteliği inceleyen bir e-posta filtresi düşünün: iletinin "free" sözcüğünü içerip içermediği ve "meeting" sözcüğünü içerip içermediği. Eğitim kümemizin aşağıdaki sayımlara sahip on iletiden (4 spam ve 6 sıradan e-posta) oluştuğunu varsayalım:

<!--en:d758ca69-->
| | spam (4 e-posta) | sıradan (6 e-posta) |

<!--en:98230d4c-->
| "free" içeriyor | 3 | 1 |

<!--en:6dc72ec6-->
| "meeting" içeriyor | 0 | 4 |

<!--en:d34c566d-->
Basit sayma işlemi modelin ihtiyaç duyduğu her sayıyı sağlar. Önsel olasılık $\hat p(\text{spam})=4/10=0.4$ değeridir. "free" sözcüğü spam iletilerde $3/4$ oranında ve sıradan e-postalarda $1/6$ oranında görünürken "meeting" sözcüğü spam iletilerde $0/4$ oranında ve sıradan e-postalarda $4/6$ oranında görünür. Şimdi yeni bir iletinin "free" içerdiğini ve "meeting" içermediğini varsayalım. İki Bayes payı şöyledir:

<!--en:df1d6b32-->
bu da $0.30/(0.30+0.033)=0.90$ sonsal spam olasılığını verir. Aynı hesap bahis oranları cinsinden daha da şeffaftır. Gözlenen her öznitelik, önsel bahis oranını kendi olabilirlik oranıyla, yani gördüğümüz kanıtın spam altındaki olasılığının sıradan e-posta altındaki olasılığına bölümüyle çarpar:

<!--en:92aa849d-->
$9$'a $1$ bahis oranı $9/10$ olasılığa karşılık gelir. Aşağıda kuracağımız 784 pikselli sınıflandırıcı, yalnızca iki yerine 784 olabilirlik oranıyla tam olarak aynı hesabı yapar. Bu küçük filtreye üç kez daha döneceğiz: bir sayım sıfıra vurduğunda, logaritmalara geçtiğimizde ve bir öznitelik iki kez sayıldığında.

<!--en:dcc5b874-->
## Sayarak Öğrenme

<!--en:b7a14c19-->
Naif Bayes kuralı sınıf önselini ve her sınıf ile öznitelik ikilisi için bir olasılığı gerektirir. Bu tahminler nereden gelir ve bir bilgisayar 785 olasılığın çarpımını sayısal alt taşmaya kurban vermeden nasıl hesaplayabilir?

<!--en:4b6feeb1-->
### Maksimum Olabilirlik ve Yumuşatma

<!--en:c50f2d7c-->
Spam filtremizde gözlenen frekansları doğrudan yerine koyduk. Maksimum olabilirlik bu seçimi gerekçelendirir ve nerede bozulduğunu da ortaya çıkarır. $y$ sınıfında $i$. özniteliğin etkin olma olasılığını $\theta_{iy}=p(x_i=1\mid y)$ ile yazalım. $n$ eğitim örneği arasında $y$ sınıfının $n_y$ kez göründüğünü ve bu örneklerin $n_{iy}$ tanesinde $i$. özniteliğin etkin olduğunu varsayalım. Naif Bayes çarpanlara ayırması altında tüm eğitim kümesinin log-olabilirliği, sınıf önseli için bir terime ve her sınıf ile öznitelik için bağımsız birer terime ayrışır:

<!--en:ab49bbbb-->
Köşeli parantez içindeki her terim, tura olasılığı $\theta_{iy}$ olan bir paranın $n_y$ atışında $n_{iy}$ tura görmenin log-olabilirliğidir; dolayısıyla her parametre tek başına uydurulabilir. Bir paranın tura olasılığının maksimum olabilirlik tahmini gözlenen frekansı olduğundan (:numref:`sec_mdl-maximum_likelihood`), $\hat\theta_{iy}=n_{iy}/n_y$ ve $\hat p(y)=n_y/n$ elde ederiz.

<!--en:e88fffc2-->
Ne var ki ham frekanslar ciddi bir tehlike barındırır. $i$. öznitelik $y$ sınıfının eğitim örneklerinde hiç görünmezse $\hat\theta_{iy}=0$ olur ve diğer tüm öznitelikleri ne söylerse söylesin $i$. özniteliği etkin olan gelecekteki her örnek $y$ sınıfı için $0$ Bayes payı alır. Tek bir öznitelik sınıfı veto eder. İki sözcüklü spam filtremizde şimdiden böyle bir sıfır vardır: "meeting" sözcüğü dört eğitim spam e-postasında hiç geçmemiştir; bu nedenle hem "free" hem de "meeting" içeren bir ileti $0.4\cdot\frac34\cdot0=0$ spam payı alır ve tam bir kesinlikle sıradan ilan edilir. Bir Fashion-MNIST pikselinin belirli bir sınıfta ne sıklıkla hiç boyanmadığını aşağıda denetleyeceğiz.

<!--en:8a6cb7da-->
Standart çözüm *Laplace yumuşatmasıdır* :cite:`Laplace.1814`: özniteliğin etkin olduğu kurgusal bir örnek ve etkin olmadığı kurgusal bir örnek ekleyerek şu tahmini elde ederiz:

<!--en:042dae21-->
Bu işlem her tahmini hafifçe $\tfrac12$ değerine doğru iter ve tahmin edilen hiçbir olasılığın $0$ veya $1$ olmamasını garanti eder.

<!--en:eb1e1212-->
Laplace yumuşatmasının temiz bir Bayesçi yorumu da vardır. $\theta$ üzerinde tekdüze bir önsel altında $n_y$ denemede $n_{iy}$ başarı gözlemlemek, ortalaması tam olarak $(n_{iy}+1)/(n_y+2)$ olan $\mathrm{Beta}(n_{iy}+1,\,n_y-n_{iy}+1)$ sonsal dağılımını verir (:numref:`sec_mdl-exponential-family`); Laplace buna ardıllık kuralı adını vermiştir.

<!--en:178e0bd3-->
İki sözcüklü spam filtresine dönersek yumuşatma, önseli $0.4$ değerinde bırakırken "free" ve "meeting" için tahmin edilen olasılıkları spam sınıfında $4/6$ ve $1/6$, sıradan e-postada ise $2/8$ ve $5/8$ değerlerine değiştirir. Her iki sözcüğü de içeren iletinin Bayes payları artık $0.4\cdot\frac46\cdot\frac16=0.044$ ve $0.6\cdot\frac28\cdot\frac58=0.094$ olur; bu da $0$ yerine $0.32$ spam olasılığı verir. Bu sırada ilk ileti ("meeting" olmadan "free") $0.90$'dan $0.80$'e düşer; çünkü dört spam e-postası, spam iletilerin bir toplantıdan asla söz etmediğine dair mütevazı bir kanıttır.

<!--en:f8975eb4-->
### Logaritmik Uzayda Skorlar

<!--en:6b883235-->
Yumuşatmayla bile naif Bayes kuralını doğrudan hesaplamak $0$ ile $1$ arasındaki $d+1$ sayıyı çarpar ve bir görüntü için bu çarpım yok denecek kadar küçüktür. Her çarpan $\tfrac12$ olsaydı 784 tanesinin çarpımı $2^{-784}\approx10^{-236}$ olurdu. En küçük pozitif tek hassasiyetli kayan noktalı sayı yaklaşık $1.4\cdot10^{-45}$, en küçük pozitif çift hassasiyetli sayı ise yaklaşık $4.9\cdot10^{-324}$ olduğundan çarpım tek hassasiyette anında alt taşmayla $0$'a düşer. Çift hassasiyet $2^{-784}$ değerine dayanır, ancak aşağıda hesaplayacağımız ve bazıları $10^{-1000}$ civarına inen gerçek görüntü skorlarına dayanamaz.

<!--en:58741644-->
Logaritma almak çarpımı toplama dönüştürür. $\log$ kesin artan olduğundan kazanan sınıfı değiştirmez (:numref:`sec_mdl-numerical-stability-conditioning` bu tekniği genel olarak ele alır). $s_y(\mathbf x)$ *sınıf skorunu* Bayes payının logaritması olarak tanımlarsak karar kuralı şu biçimi alır:

<!--en:71226b70-->
785 olasılığın çarpımının yerini 785 logaritmanın toplamı alır ve yumuşatmanın garanti ettiği üzere hiçbir olasılık $0$ olmadığı sürece her terim sonlu kalır. Yumuşatılmamış spam filtresi için ilk iletinin logaritmik skorları $\log0.30=-1.20$ ve $\log\frac1{30}=-3.40$ değerleridir; aralarındaki $2.20=\log 9$ farkı elle hesapladığımız sonsal bahis oranının logaritmasından ibarettir.

<!--en:2f2c76ae-->
### Doğrusal Karar Sınırları

<!--en:73adb544-->
İkili öznitelikler için sınıf skoru son derece tanıdık bir biçime sadeleşir ve bu biçim naif Bayes'in hangi sınıflandırıcıları temsil edebileceğini ortaya koyar. İkili bir öznitelik etkin olduğunda $\log\theta_{iy}$, etkin olmadığında $\log(1-\theta_{iy})$ katkısı verir; dolayısıyla $\log p(x_i\mid y)=x_i\log\theta_{iy}+(1-x_i)\log(1-\theta_{iy})$ olur. $x_i$ ile çarpılan terimleri ve çarpılmayan terimleri gruplamak şunu verir:

<!--en:2a520fa6-->
Boyalı her piksel, $i$. pikselin $y$ sınıfında boyalı olmasının log-bahis oranı olan $w_{iy}$ değerini ekler; $b_y$ kayma terimi ise tamamen boş bir görüntünün skorudur. Her sınıf skoru $\mathbf x$ cinsinden afin olduğundan herhangi iki sınıf arasındaki, skorlarının eşitlendiği karar sınırı bir hiperdüzlemdir :cite:`Bishop.2006`. Bu bölümde akılda tutulmaya değer iki sonuçtan ilki budur: Bernoulli naif Bayes, tam olarak aynı şekillerde parametre dizilerine ($784\times10$ ağırlık ve $10$ kayma terimi) sahip olan, softmax regresyonuyla bire bir aynı ailede yer alan doğrusal bir sınıflandırıcıdır. İki yöntem yalnızca bu sayıları nasıl seçtikleri bakımından, yani frekansları sayarak veya $p(y\mid\mathbf x)$ üzerinde gradyan inişi çalıştırarak ayrılır. İki sınıf için sonsal olasılık, skor farkının sigmoid fonksiyonuna indirgenir: $p(y=1\mid\mathbf x)=\operatorname{sigmoid}\bigl((\mathbf w_1-\mathbf w_0)^\top\mathbf x+b_1-b_0\bigr)$; bu da biçimce lojistik regresyonla özdeştir (Alıştırma :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`).

<!--en:0ead35cf-->
Sınırın doğrusal kalıp kalmayacağı öznitelik dağılımına bağlıdır. Gauss naif Bayes, $y$ sınıfındaki her sürekli $x_i$ özniteliğini ortalaması $\mu_{iy}$ ve varyansı $\sigma_{iy}^2$ olan bir Gauss dağılımıyla modeller ve sınıf skoruna $-(x_i-\mu_{iy})^2/(2\sigma_{iy}^2)$ katkısı verir. Her öznitelik tüm sınıflar boyunca aynı varyansı paylaşıyorsa $x_i^2$ terimleri her skorda özdeştir, tüm ikili karşılaştırmalarda birbirini götürür ve geriye doğrusal bir sınır bırakır. Sınıfa özgü varyanslarla $x_i^2$ terimleri kalır ve sınır, $x_ix_j$ çapraz terimleri içermese de her $x_i$ cinsinden ikinci dereceden olur (Alıştırma :exref:`ex_mdl-naive-bayes-gaussian-boundaries`).

<!--en:1a697642-->
Gauss durumu, uydurma yönteminin ne kadar fark yarattığını görselleştirmemizi sağlar. :numref:`fig_mdl-naive-genvdisc` içinde iki öznitelik her sınıf içinde güçlü biçimde korelasyonludur ve her iki nokta bulutunu köşegen doğrultuda eğer. Naif Bayes her sınıfa eksenlere hizalı bir Gauss uydurur (her iki sınıfta eşit varyanslarla, dolayısıyla sınırı düz bir doğrudur). Eksenlere hizalı elipsler eğimi yok saydığından ortaya çıkan sınır her iki bulutu da keser ve noktaların %19'unu yanlış sınıflandırır. Sağ panel ise yeterli veriyle doğrudan $p(y\mid\mathbf x)$ dağılımını uydurarak elde edilen doğrusal sınırı gösterir. Bu sınır eğimle hizalanır ve %7 hata oranına ulaşır; bu değer bu problem için en iyidir ve hiçbir türden sınıflandırıcı daha iyisini yapamaz.

<!--en:fb6999d3-->
![İki özniteliğin her sınıf içinde korelasyonlu olduğu aynı veride doğrusal bir sınıflandırıcıya giden iki yol. Sol: naif üretici uyum her sınıfı bağımsız öznitelikli bir Gauss olarak modeller (bir ve iki standart sapma düzeyindeki eşyükselti elipsleri) ve sınırı Bayes kuralıyla türetir. Sağ: doğrudan $p(y\mid\mathbf x)$ olasılığına uydurulan doğrusal sınır. Hata oranları eşit önseller için anakütle değerleridir.](../img/mdl-prob-naive-genvdisc.svg)

<!--en:06059a11-->
Tarihsel olarak naif Bayes'in amiral gemisi uygulaması piksellerden ziyade metinler olmuştur: gerçek bir spam filtresi, iki sözcüklü örneğimizin on binlerce sözcüğe ölçeklenmiş hâlinden ibarettir :cite:`Manning.Raghavan.Schutze.2008`. Bir belge ya hangi sözcüklerin göründüğüyle ya da her sözcüğün kaç kez geçtiğiyle temsil edilebilir ve sınıf skoru her iki durumda da doğrusaldır. Burada piksellerle devam ediyoruz; Alıştırma :exref:`ex_mdl-naive-bayes-two-event-models` her iki metin olay modelini geliştirir ve aynı belge üzerinde nasıl farklı karar verebildiklerini gösterir.

<!--en:6108c417-->
## Sayarak Fashion-MNIST Sınıflandırması

<!--en:8af2e41b-->
İki sözcüklü bir spam filtresini elle denetlemek kolaydır. Aynı basit sayma işleminin gözle görülür biçimde korelasyonlu 784 piksel üzerinde hâlâ çalışıp çalışmadığı yalnızca deneyerek anlaşılabilir ve Fashion-MNIST, sonucu bire bir aynı görüntüler üzerinde softmax regresyonuyla doğrudan karşılaştırmamızı sağlar.

<!--en:392ba6f4-->
### İkili Pikseller

<!--en:7a702270-->
Fashion-MNIST :cite:`Xiao.Rasul.Vollgraf.2017`, her biri $28\times28$ gri tonlamalı bir ızgara olan on giysi sınıfına yayılmış 60 000 eğitim ve 10 000 test görüntüsünden oluşur (:numref:`sec_fashion_mnist`). Arka plan pikselleri tam olarak $0$ olduğundan $i$. pikselin pozitif olduğu (giysinin parçası olduğu) her yerde $x_i=1$ ve arka planda $x_i=0$ atayarak her görüntüyü ikili bir vektöre dönüştürebiliriz. Yükleyici her iki ayrım için de ham görüntüleri sağlar; biz de bunları 784 ikili öznitelikten oluşan vektörlere düzleştiririz.

<!--en:c352e32b-->
Tüm piksellerin kabaca yarısı boyalıdır. Her sınıfın 6000 eğitim ve 1000 test görüntüsü vardır; dolayısıyla tahmin edilen önsel tekdüze $0.1$ değerindedir ve her sınıf skoruna aynı sabiti ekler. Gerçekleştirimin genel kalması için önsel terimini kodda tutuyoruz.

<!--en:83adc49d-->
### Şablonlar ve Örnekler

<!--en:6947299e-->
Eğitim yalnızca iki sayım gerektirir: her sınıftaki görüntü sayısı $n_y$ ve bu görüntülerin kaçında her pikselin boyalı olduğu $n_{iy}$. Aşağıdaki hücre Laplace yumuşatmalı $\hat\theta_{iy}$ tahminlerini her sınıfa bir satır düşecek biçimde `P_xy` içinde saklar. Aynı zamanda yumuşatma hakkında ortaya attığımız pratik soruyu da yanıtlar: bir sınıfın eğitim görüntülerinde kaç piksel hiç boyanmaz ve kaç test görüntüsü bunlardan birini boyar?

<!--en:5a5dd9f8-->
Sıfır sayımlar burada oldukça nadirdir: on sınıftan dördünde hiç yoktur, pantolonlarda 13, spor ayakkabılarda ise 57 tane vardır (spor ayakkabılar alçak olduğundan çerçevenin üst kısmını boş bırakır). Tüm test kümesi boyunca yalnızca 5 görüntü, gerçek sınıfının eğitim sırasında hiç boyamadığı bir pikseli boyar. Yumuşatma olmasaydı bu beş görüntünün her biri kendi gerçek sınıfı için $-\infty$ skoru alır ve diğer 783 piksel onu ne kadar güçlü desteklerse desteklesin yanlış sınıflandırılırdı.

<!--en:2ca4132a-->
`P_xy` dizisinin her satırı eğitim görüntülerinin yüzde kaçında her pikselin boyalı olduğunu kaydettiğinden modelin her giysi sınıfı için ne öğrendiğini görmek üzere bu on satırı yeniden $28\times28$ görüntülere biçimlendirebiliriz.

<!--en:03c0b14b-->
Ortaya çıkan şablonlar on giysinin yumuşak, bulanık dış hatları gibi görünür. Her şablon sınıfının piksel bazında ortalaması olduğundan bu bulanıklık giysilerin şekil ve konumlarındaki gerçek değişkenliği yansıtır. Bağımsızlık varsaysın ya da varsaymasın verinin piksel bazındaki frekanslarıyla eşleşen her model bire bir aynı şablonları üretir; bulanıklık varsayıma değil veriye aittir. Naif varsayımın eklediği şey, önsel ile birlikte bu ortalamaların bilinecek her şey olduğu iddiasıdır. Bu iddianın ne anlama geldiğini görmek için her pikselde $\hat\theta_{iy}$ olasılıklı bağımsız bir yazı-tura atarak modelden yapay görüntüler çekebiliriz.

<!--en:af45edc5-->
Her örnek doğru genel silüeti yakalar, ancak her sınır pikselinin kararı kendi bağımsız yazı-tura atışıyla verildiğinden kenarları pürüzlü ve beneklidir. Bu görsel farkı doğrudan niceleyebiliriz. Gerçek bir görüntünün bir satırı boyunca tarama yapıldığında boyalı alan ile arka plan yalnızca birkaç kez yer değiştirir; bir model örneğinde ise çok daha sık yer değiştirmelidir. Aşağıda hem eğitim kümesi boyunca hem de sınıf başına üretilen 1000 örnek boyunca genel boyalı piksel oranını ve satır başına boyalı alandan arka plana ortalama geçiş sayısını karşılaştırıyoruz.

<!--en:cfb189a6-->
Her piksel doğru marjinal olasılığa sahip olduğundan olması gerektiği gibi, örnekler gerçek veriyle aynı toplam boya miktarını taşır. Buna karşın boyalı alan ile arka plan arasında çok daha sık sıçrarlar: kazaklarda satır başına 3 yerine kabaca 5 geçiş, sandalet ve çantalarda ise 3 yerine yaklaşık 8 geçiş görülür. Gerçek giysiler komşu pikseller uyuşma eğiliminde olduğu için pürüzsüz dış hatları vardır ve bağımsızlık varsayımının bir kenara attığı şey tam olarak bu yerel uyuşmadır.

<!--en:0ab99c4f-->
### Varsayımı Denetleme

<!--en:6bcb9b92-->
Üretilen örnekler bağımsızlık varsayımının görüntünün tamamında bozulduğunu gösterir; tek bir piksel çifti ise bunu somut sayılarla ortaya koyar. Kazakların alt etek ucu boyunca 26. satır, 14. ve 15. sütunlardaki iki komşu pikseli ele alalım. Bu iki piksel sınıf verildiğinde koşullu bağımsız olsaydı her ikisi de boyalı olan kazakların oranı, tekil boyalı olma oranlarının çarpımına eşit olurdu. Bu çarpımı hem eğitim kazaklarındaki hem de örneklenen 1000 kazaktaki gerçek bileşik frekansla karşılaştıralım.

<!--en:f62c59a8-->
Her iki piksel de kazakların kabaca %55'inde boyalıdır. Bağımsızlık altında ikisinin birlikte $0.55\times0.55\approx30\%$ oranında boyalı olması gerekir. Gerçek veride ise ikisi birlikte kazakların %54'ünde, yani neredeyse tek bir piksel kadar sık boyalıdır. Bir kazağın etek ucu ya 26. satıra ulaşır ya da daha yukarıda kalır; bu nedenle bu iki komşu piksel neredeyse iki kez kaydedilmiş tek bir öznitelik gibi davranır. Modelin örnekleri ise kuruluşu gereği çarpımla eşleşir.

<!--en:58e1c0c4-->
### Test Doğruluğu

<!--en:7f16ad43-->
Test kümesini sınıflandırmak için :eqref:`eq_mdl-naive_bayes_affine` afin biçimini kullanırız. `P_xy` ve `P_y` dizilerinden $w_{iy}$ ağırlıklarını ve $b_y$ kayma terimlerini hesaplar, tek bir matris çarpımıyla her test görüntüsünü on sınıfın tümüne karşı puanlar ve izleyen çözümleme için tahminleri kaydederiz. Softmax regresyonu bire bir aynı biçimdeki skorlarla yaklaşık %83 doğruluğa ulaşmıştı; bunun yerine sayma yaparak ne kadardan vazgeçeriz?

<!--en:e53b6e8d-->
Naif Bayes test görüntülerinin yaklaşık %71'ini doğru sınıflandırır; bu değer rastgele tahminin %10 taban çizgisinin çok üzerindedir. Sayma hiçbir rastgelelik içermediğinden bu sayı çalıştırmadan çalıştırmaya tamamen gerekirci kalır; örnekleme belirsizliğine birazdan bir hata çubuğu koyacağız.

<!--en:17c62bb0-->
Eğitim doğruluğu da aynı ölçüde bilgilendiricidir. Modeli uydurmak için kullanılan 60 000 görüntü üzerinde model %72 oranında haklıdır; bu değer görülmemiş test görüntülerindekinden yalnızca bir yüzde puanı yüksektir. Eğitim kümesine aşırı uyum sağlamış bir model ikisi arasında geniş bir fark gösterirdi; burada neredeyse hiç fark yoktur. Dolayısıyla hatalar eğitim verisi kıtlığından kaynaklanmaz. Model kendi eğitim kümesinde de yeni görüntülerdekiyle aynı hataları yapar; çünkü varsayımları fazla kısıtlayıcıdır: :numref:`sec_mdl-statistics` diliyle hataya varyans değil yanlılık baskındır. Daha fazla görüntü toplamak ibreyi neredeyse hiç oynatmaz. İhtiyacımız olan şey daha iyi bir parametre kümesidir ve aşağıdaki softmax regresyonu karşılaştırmamız, bire bir aynı model ailesi içinde çok daha iyi bir doğrusal sınıflandırıcının bulunduğunu doğrulayacaktır.

<!--en:245ffa89-->
Bu logaritmik skorlar, :eqref:`eq_mdl-naive_bayes` ham çarpımını doğrudan hesaplasaydık ne olacağını denetlememizi de sağlar. Her skor bir Bayes payının doğal logaritması olduğundan $\log 10$ değerine bölmek 10 tabanındaki üssünü verir. Payları en küçük pozitif tek hassasiyetli sayıyla ve altında çift hassasiyetin doğruluk kaybetmeye başladığı en küçük *normal* çift hassasiyetli sayıyla karşılaştıralım.

<!--en:e62c2add-->
Bayes payları kabaca $10^{-32}$ ile $10^{-1000}$ arasına yayılır; tipik bir görüntünün kazanan sınıfı $10^{-81}$ civarında yer alır. Test görüntülerinin %96'sında on payın en büyüğü bile en küçük pozitif tek hassasiyetli kayan noktalı sayının altına düşer; dolayısıyla ham tek hassasiyetli çarpımlar on adet sıfır görür ve bunları hiç sınıflandıramazdı. Çift hassasiyette tüm payların %44'ü en küçük normal float64 değerinin altına iner, ancak bunların neredeyse tamamı kaybeden sınıflara aittir. En büyük pay on binde üç görüntü dışında temsil edilebilir kalır; bu yüzden ham float64 çarpımı logaritmik uzay doğruluğuyla on binde bir görüntü farkla eşleşir. Yine de çift hassasiyet 784 piksele yalnızca sınırlı bir payla dayanır: tipik bir kazanan skor için $10^{-81}$ düzeyinde, dört kat daha uzun bir girdi float64 hassasiyetinde de alt taşmaya uğrardı. Logaritmik uzayda çalışmak her skoru sıradan kayan nokta aralığının içinde rahatça tutar.

<!--en:98467770-->
## Sınıflandırıcıyı Değerlendirme

<!--en:38e2726e-->
%71 düzeyindeki manşet doğruluk hemen üç soruyu gündeme getirir. Bu tahmin ne kadar kesindir? Geriye kalan %29'u hangi karışıklıklar açıklar? Ve sınıflandırıcının bildirdiği olasılıklara güvenebilir miyiz?

<!--en:205f914b-->
### Hata Çubukları

<!--en:f2fc7cf4-->
Test doğruluğumuz rastgele 10 000 test görüntüsü üzerinden alınan bir ortalamadır; dolayısıyla farklı bir test örneklemi biraz farklı bir sayı üretirdi. Her test görüntüsü doğru veya yanlış olmak üzere tek bir Bernoulli sonucu verir. Bu, bölümün başında ele aldığımız ve her test görüntüsü için bir kez atılan aynı yazı-tura denemesidir; dolayısıyla gözlenen $\hat p$ doğruluğu $n$ atışın örneklem ortalamasıdır ve standart hatası $\sqrt{\hat p(1-\hat p)/n}$ değeridir (:numref:`sec_mdl-statistics`). $\hat p=0.706$ ve $n=10{,}000$ için,

<!--en:7824612d-->
bu hesap her iki yönde yaklaşık $0.9$ yüzde puanı uzanan %95'lik bir güven aralığı verir. Bootstrap (:numref:`sec_mdl-statistics`) formülsüz ikinci bir denetim sağlar: test görüntülerini yerine koyarak yeniden örnekler, her yeniden örneklem üzerinde doğruluğu baştan hesaplar ve ortaya çıkan dağılımın ortadaki %95'lik dilimini alırız.

<!--en:d0c9c079-->
Bootstrap aralığı yaklaşık 0.70 ile 0.715 arasında uzanır ve $0.009$ binom yarı genişliğiyle örtüşür. Dolayısıyla doğruluğu $71\%\pm0.9$ puan olarak bildirmeliyiz; "%70.59" ifadesindeki ondalık noktadan sonraki basamaklar örnekleme gürültüsüdür. İki sınıflandırıcıyı bire bir aynı test kümesi üzerinde karşılaştırırken hatalarının korelasyonlu olduğuna dikkat edin; bu nedenle görüntü bazındaki farkların eşleştirilmiş çözümlemesi, iki ayrı güven aralığını karşılaştırmaktan çok daha keskindir (Alıştırma :exref:`ex_mdl-naive-bayes-paired-comparison`).

<!--en:1bf52104-->
### Karışıklıklar ve Ağırlıklar

<!--en:b93f8ffb-->
Genel doğruluk sınıflandırıcının ne sıklıkla yanıldığını söyler; :numref:`sec_classification` içindeki karışıklık matrisi ise *nasıl* yanıldığını söyler. :numref:`sec_softmax_scratch` uzlaşımını izleyerek satırlar tahmin edilen sınıflara, sütunlar gerçek sınıflara karşılık gelir; böylece her sütun belirli bir giysinin 1000 test görüntüsünün nereye düştüğünü izler.

<!--en:92025f49-->
$10\times10$ boyutundaki bir sayım tablosunu en büyük hatalarını çekip çıkardığımızda okumak çok daha kolaydır. Aşağıda köşegen dışındaki en büyük altı elemanı, gerçek sınıftan tahmin edilen sınıfa biçiminde ve her sınıfın kendi tekil doğruluğuyla (köşegen elemanının sütun toplamına bölümü) birlikte yazdırıyoruz.

<!--en:dc9bf60b-->
Hatalar yoğun biçimde toplanmıştır. Paltolar 372 kez kazak, kazaklar ise 242 kez palto olarak yanlış sınıflandırılır; gömlekler 200'den fazla kez kazak, palto ve tişörtle karıştırılır; sandaletler ise 232 kez spor ayakkabıyla karıştırılır. Pantolonlar (%91) ve spor ayakkabılar (%89) kolayken paltolar (%48) ve gömlekler (%17) çok daha zordur. Bunlar :numref:`sec_softmax_scratch` içinde softmax regresyonunun da zorlandığı bire bir aynı iki karışıklık grubudur, yani dört üst beden giysisi ile üç ayakkabı türü; ancak saymaya dayalı model üst beden grubunda çok daha kötü başarım gösterir: softmax regresyonu gömlekleri %40 ile %60 arasında tanırken naif Bayes yalnızca yaklaşık altıda birini yakalayabilir.

<!--en:1c9cad54-->
%71 ikili pikseller üzerinde doğrusal bir sınıflandırıcı için yalnızca bir tavan mıdır? Softmax regresyonu bire bir aynı biçimde hiperdüzlemler tanımlar, ancak ağırlıklarını $p(y\mid\mathbf x)$ çapraz entropisini en aza indirerek seçer. Yalnızca uydurma yordamının farklı olması için aynı ikili pikseller üzerinde mini yığın stokastik gradyan inişiyle softmax regresyonunu eğitelim. Güncelleme, :numref:`sec_softmax` içindeki çapraz entropinin logitlere göre gradyanının tahmin edilen olasılık vektörü eksi tek-sıcak etiket vektörü olduğu sonucunu kullanır.

<!--en:e36a88c8-->
Softmax regresyonu yaklaşık %83 doğruluğa, yani naif Bayes'in on iki yüzde puanı önüne ulaşır ve kazaklar ile paltolar arasındaki hataları kabaca yarıya indirir. Dolayısıyla darboğaz doğrusal model ailesinin kendisi değildir; fark tamamen sayma işleminin ağırlıkları nasıl belirlediğinden kaynaklanır. Bir sonraki adımda kalibrasyonu incelediğimizde saymanın bu ağırlıkları neden çarpıttığını tam olarak saptayacağız.

<!--en:3165f0cf-->
Önce naif Bayes ağırlıklarına doğrudan bakmak, sınıflandırıcının iki sınıfı ayırmak için hangi özniteliklere dayandığını gösterir. Kazak ile palto arasındaki skor farkı, $\mathbf w_{\text{pullover}}-\mathbf w_{\text{coat}}$ ağırlık vektörüne sahip afin bir fonksiyondur: $i$. piksel boş yerine boyalı olduğunda skoru bu vektörün $i$. elemanı kadar kazak lehine kaydırır. Kırmızı kazak lehine, mavi palto lehine olacak biçimde bu fark vektörünü $28\times28$ boyutunda bir görüntü olarak çizelim ve en büyük elemanını dayandığı sayımlarla birlikte yazdıralım.

<!--en:5adc5400-->
Kırmızı pikseller, kazakların paltolardan daha sık boyalı olduğu görüntünün her iki yanı ve en üst satırları boyunca uzanır. Mavi pikseller gövdeyi $-1$ civarında ağırlıklarla doldurur; ancak bu mavi pikselleri boyalı olduklarında palto lehine güçlü bir kanıt olarak okumak hata olur. Her ağırlığın boyalı bir pikselin skorunu boş bir piksele *göre* ölçtüğünü unutmayın. Bir gövde pikseli kazakların kabaca %99'unda ve paltoların %99.5'inden fazlasında boyalıdır; dolayısıyla onu boyalı görmek ibreyi neredeyse hiç oynatmaz ve yalnızca yaklaşık $-0.01$ nat kaydırır. $-1$ ağırlığı gerçekte bir gövde pikselinin boş bırakıldığı nadir durumda modelin kazak lehine eklediği değerdir. Uygulamada karar yan kenarlar boyunca verilir. Bu arada yaklaşık 3 nat değerindeki en büyük tekil ağırlık, kabaca yirmi kazakta ve sıfır paltoda boyalı olan bir köşede oturur; yani büyüklüğü bol veriden ziyade büyük ölçüde Laplace sözde sayımıyla belirlenir.

<!--en:df319108-->
Üretici uyumu daha fazla eleştirmeden önce ayırt edici bir modele karşı taşıdığı gerçek bir üstünlüğe dikkat edin. Test anında bazı pikseller eksikse, örneğin bir örtülmenin arkasında gizlenmişse naif Bayes bunların çarpanlarını çarpımdan düşürmekle yetinir. Üretici model altında bu işlem matematiksel olarak tamdır; çünkü $p(x_i\mid y)$ dağılımını gözlenmeyen bir $x_i$ pikselinin her iki değeri üzerinden marjinalleştirmek $1$ toplamını verir. Softmax regresyonunun buna karşılık gelen bir marjinalleştirme kuralı yoktur ve eksik pikseller için değer ataması yapması gerekir (Alıştırma :exref:`ex_mdl-naive-bayes-missing-pixels`).

<!--en:0f5e0631-->
### Kalibrasyon

<!--en:30c7f4fc-->
Sınıf skorları on sınıfı sıralamaktan fazlasını yapar. Üslerini almak Bayes paylarını, normalleştirmek ise daha önce düşürdüğümüz $p(\mathbf x)$ paydasını geri kazandırır; dolayısıyla modelin sonsal olasılıkları skorlarının softmax çıktısından ibarettir:

<!--en:0f451339-->
Bu nedenle her tahmin beyan edilen bir güven değeriyle, yani bu sonsal olasılıkların en büyüğüyle birlikte gelir. :numref:`sec_classification` içinde olduğu gibi, beyan ettiği güven değerleri deneysel frekanslarla eşleştiğinde bir sınıflandırıcı *kalibre edilmiştir*: $c$ güveniyle yapılan tüm tahminler arasında gerçekten $c$ oranında bir kesim doğru olmalıdır. Kalibrasyonu sınamak için test görüntülerini güven aralıklarına böler ve her aralıktaki ortalama beyan edilen güveni gerçek doğrulukla karşılaştırırız.

<!--en:e374e2c6-->
*Beklenen kalibrasyon hatası* (ECE) bu tabloyu tek bir sayıya özetler: her aralıktaki test görüntülerinin oranıyla ağırlıklandırılmış olarak, aralıklar boyunca beyan edilen güven ile ulaşılan doğruluk arasındaki farkın ağırlıklı ortalaması. Aşağıda önce en büyük skoru çıkararak (:numref:`subsec_mdl-stable-softmax`) softmax fonksiyonunu sayısal olarak kararlı biçiminde hesaplıyor, ayrıca en yüksek ve ikinci en yüksek sınıf skorları arasındaki medyan farkı yazdırıyoruz.

<!--en:30976603-->
Sonuç çarpıcıdır: model ortalama olarak %99 güven iddia ederken tahminlerinin yalnızca %71'ini doğru bilir. Tüm test görüntülerinin kabaca %92'si en üst aralığa düşer; burada model virgülden sonra üç basamağa kadar kesinlik iddia eder ama yalnızca yaklaşık %73 oranında haklıdır. Daha alttaki üç aralıkta %73 ile %99.6 arasında güven iddia ederken yalnızca %35 ile %42 arasında doğruluğa ulaşır. Her aralık aşırı güvenli olduğundan beklenen kalibrasyon hatası ortalama güven ile doğruluk arasındaki farka, yani yaklaşık 0.29 değerine eşittir; oysa :numref:`sec_classification` içindeki softmax regresyonu için bu değer 0.03'ün altındaydı. Doğruluk aralıktan aralığa yükseldiği için güvenlerin sıralaması hâlâ yararlı bir sinyal taşır, ancak beyan edilen olasılıklar olduğu gibi kabul edilemez.

<!--en:ce03c085-->
Bunun sorumlusu kazak etek ucunda gördüğümüz olgunun aynısıdır: korelasyonlu pikseller birbirinden bağımsız kanıt parçaları olarak sayılır. Bu bozulmanın en yalın biçimi birkaç kez kopyalanmış tek bir özniteliktir ve aritmetiği üç satır sürer. $\pi_0$ ile $\pi_1$ önsellerine sahip iki sınıf ve olabilirlik oranı $r(x)=p(x\mid y=1)/p(x\mid y=0)$ olan bir $x$ özniteliği düşünün. Veri kümemizin $x$'in $k$ adet özdeş kopyasını içerdiğini varsayalım. $k$ kopyanın tamamı her zaman uyuştuğu için tek bir kopyadan daha fazla bilgi taşımazlar; dolayısıyla gerçek logaritmik sonsal bahis oranı $\log(\pi_1/\pi_0)+\log r(x)$ olur. Naif Bayes ise kopyaları koşullu bağımsız sayar, $k$ adet özdeş $p(x\mid y)$ çarpanını birbiriyle çarpar ve şunu bildirir:

<!--en:0b78aafa-->
Kopyalanmış kanıt log-bahis oranını $k$ ile çarpar. Önseller eşit olduğunda log-bahis oranını pozitif bir sabitle çarpmak işaretini asla değiştirmez; dolayısıyla naif Bayes her $k$ için bire bir aynı sınıfı tahmin eder, ancak $\bar r=\max(r,1/r)$ olmak üzere doğrusunun $\bar r$ olduğu yerde $\bar r^k$ sonsal bahis oranı iddia eder. Bu bölümde akılda tutulmaya değer ikinci sonuç budur: sıralama ayakta kalır, güven ise çöker.

<!--en:31f35936-->
Somut bir sayı bu şişmeyi canlı biçimde gösterir. %80 oranında haklı çıkan, $p(x=1\mid y=1)=0.8$ ve $p(x=1\mid y=0)=0.2$ olan bir ipucu ele alın; böylece ipucu etkin olduğunda $r=4$ olur. Tek bir kopya $0.80$ olan doğru güveni verir. İki, üç, dört ve beş kopya saklamak, tahminleri hâlâ yalnızca %80 oranında doğru olduğu hâlde naif Bayes'in iddia ettiği güveni sırasıyla $0.94$, $0.985$, $0.996$ ve $0.999$ değerlerine taşır. İki sözcüklü spam filtremizde "free" sözcüğünü kopyalamak da aynı şeyi yapar: ilk iletinin bahis oranı $9$'dan $\frac23\cdot4.5^2\cdot3=40.5$ değerine sıçrayarak beyan edilen spam olasılığını $0.976$ düzeyine çıkarır.

<!--en:2a135536-->
Sıralamanın ne kadar güvende olduğunu abartmamaya dikkat edin: yukarıdaki argüman eşit önsellere dayanır ve bu çekince önemlidir. $\pi_1/\pi_0=1/5$ önsel bahis oranı ve $r=4$ ile tek bir kopya $4/5$ sonsal bahis oranı verir ve $0$ sınıfını doğru tahmin eder; iki kopya ise $16/5$ verir ve tahmini $1$ sınıfına çevirir. Yinelenen kanıt, tek bir gözlemin geçersiz kılmaması gereken bir önseli bastırabilir. Sıralama yalnızca kanıt zaten önselle uyuştuğunda veya tek bir kopya tek başına önselden ağır bastığında bozulmadan kalır.

<!--en:efcbca16-->
Fashion-MNIST üzerinde 784 piksel birbirinin bire bir kopyası değildir, ancak geniş piksel yamaları sıkı biçimde korelasyonludur. İki etek ucu pikselimiz neredeyse iki kez sayılmış tek bir öznitelik gibi davranmıştı ve bu türden düzineyle korelasyonlu bölge üst üste binerek en yüksek ve ikinci en yüksek sınıf skorları arasında yaklaşık 60 nat medyan fark yaratır. $e^{-60}\approx10^{-26}$ olduğundan softmax 60 natlık bir farkı $1.000$ olarak bildirilen bir güvene dönüştürür. Aşırı güvene karşın naif Bayes'in sınıfları hâlâ yararlı biçimde sıralaması modelin klasik bir özelliğidir :cite:`Domingos.Pazzani.1997`. Yine de sıralama tamamen yara almadan kurtulmaz: korelasyonlu yamaların boyutları değişir; bu nedenle yedekli piksellerden oluşan geniş bir bölge, bağımsız bilgi taşıyan daha küçük bir bölgeyi oylamada kolayca bastırabilir. Bu dengesizlik, yalnızca komşularını yankılayan piksellerin ağırlığını düşürebilen softmax regresyonuna kaybedilen on iki yüzde puanı için makul bir açıklamadır; gerçi deneyimiz tek başına bu mekanizmayı yalıtmaz.

<!--en:50b9c716-->
Aşırı güvenin burada yalnızca adını anacağımız son derece basit bir eğitim sonrası onarımı vardır. Sıcaklık ölçekleme (:numref:`sec_classification`), sınıf sıralamalarını hiç değiştirmeden her sınıf skorunu ayrılmış doğrulama verisi üzerinde uydurulan tek bir $T$ skalerine böler; $k$ özdeş kopya ve eşit önseller için $T=k$ seçmek tam sonsal dağılımı geri kazandırır. Alıştırma :exref:`ex_mdl-naive-bayes-temperature-scaling`, saymaya dayalı modelimiz için $T$ değerini uydurur. Üstelik aşırı güven yalnızca naif Bayes'e özgü değildir: derin sinir ağları da tipik olarak daha düşük derecede ve mimarileriyle eğitim reçetelerine bağlı olarak aynı yanlılıktan etkilenebilir :cite:`Guo.Pleiss.Sun.Weinberger.2017`; bu nedenle olasılıkları kararları yönlendirecek her sınıflandırıcı için bir güvenilirlik denetimi iyi bir uygulamadır.

<!--en:9d34a5aa-->
Doğal bir soru açık kalır. Sınıf başına 6000 görüntüyle ayırt edici uyum açık farkla kazandı. Çok az eğitim örneği olduğunda ise sıralama çoğu kez tersine döner: :citet:`Ng.Jordan.2002`, naif Bayes parametrelerinin $d$ boyutu cinsinden logaritmik sayıda örnekten sonra yakınsadığını, buna karşılık lojistik regresyonun $d$ cinsinden doğrusal sayıda örnek gerektirebildiğini ispatlamıştır. Alıştırma :exref:`ex_mdl-naive-bayes-generative-vs-discriminative` kazaklar ve paltolar üzerinde bu kesişimi inceler.

<!--en:30ac03ff-->
## Özet

<!--en:3dcb4f74-->
Bayes kuralı, her sınıfın girdilerini nasıl ürettiğine ilişkin üretici bir modeli sınıflandırıcıya dönüştürür; ancak $10^{236}$ ikili görüntü üzerinde kısıtsız bir $p(\mathbf x\mid y)$ tablosunu tahmin etmek olanaksızdır. Sınıf verildiğinde öznitelikler arasında koşullu bağımsızlık varsaymak modeli her sınıf ve öznitelik için bir Laplace sözde sayımıyla yumuşatılan tek bir frekansa indirger; böylece eğitim saymaya dönüşür. Naif Bayes payının logaritması ikili öznitelikler cinsinden afin olduğundan Bernoulli naif Bayes, softmax regresyonuyla bire bir aynı model ailesinde yer alan doğrusal bir sınıflandırıcıdır.

<!--en:697b29bb-->
Fashion-MNIST üzerinde saymaya dayalı bu sınıflandırıcı yaklaşık $71\%\pm0.9$ yüzde puanına, yani aynı ikili pikseller üzerine doğrudan uydurulan softmax regresyonunun on iki puan altına ulaşır. Korelasyonlu pikseller bağımsız kanıtlar olarak ele alındığından ve kopyalanmış kanıt log-bahis oranını çarptığından ortalama %99 güven bildirir. Bu aşırı güven, bir sınıflandırıcının olasılıkları uygulamada kullanılacağı her durumda kalibrasyonun neden denetlenmesi gerektiğini gösterir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:7da238f9-->
1. **XOR ve naif varsayım.** $(0,0)$, $(0,1)$, $(1,0)$ ve $(1,1)$ dört noktası $y=x_1\oplus x_2$, yani sırasıyla $0$, $1$, $1$ ve $0$ etiketlerini taşır. Her nokta eğitim kümesinde bir kez yer alır.
    1. $p(y)$ ve $\theta_{iy}=p(x_i=1\mid y)$ için maksimum olabilirlik tahminlerini ve dört noktanın tümünün sınıf skorlarını hesaplayın. :eqref:`eq_mdl-naive_bayes` naif Bayes kuralı hangi tahminleri yapar?
    1. Skorların :eqref:`eq_mdl-naive_bayes_affine` afin biçimini kullanarak hiçbir Bernoulli naif Bayes parametre seçiminin dört noktanın tümünü doğru sınıflandıramayacağını gösterin. $\theta_{iy}\in\{0,1\}$ yozlaşmış parametreleri neden yardımcı olamaz? (Her sınıf kendi iki noktasına pozitif olasılık vermelidir.)
    1. $p(x_1\mid y)\,p(x_2\mid y)$ iki çarpanını bir $p(x_1,x_2\mid y)$ bileşik tablosuyla değiştirin. Bayes ağları dilinde :cite:`Koller.Friedman.2009` bu işlem, :numref:`fig_mdl-naive-independence` sağ panelinin gösterdiği $x_1$ ile $x_2$ arasındaki kenarı ekler. Bu modeli dört noktadan tahmin edin ve bunları doğru sınıflandırdığını gösterin. Sınıf skoru neden artık $\mathbf x$ cinsinden afin değildir?
    1. Tek bir sınıf içinde $x_1$ ve $x_2$ bağımsız adil bitler, $x_3=x_1\oplus x_2$ olsun. Üç özniteliğin her çiftinin bağımsız olduğunu gösterin. Sekiz örüntünün her birinin olasılığını üç marjinalin çarpımıyla karşılaştırın. Bir sınıf içindeki tüm ikili korelasyonların denetlenmesi :eqref:`eq_mdl-naive_assumption` varsayımını neden doğrulayamaz?
   :exlabel:`ex_mdl-naive-bayes-xor`

<!--en:e80a7c37-->
1. **Lojistik regresyon olarak naif Bayes.** $\pi_1=p(y=1)$ önseli ve $\theta_{iy}=p(x_i=1\mid y)$ Bernoulli parametreleriyle $y\in\{0,1\}$ iki sınıfını ele alın.
    1. $\operatorname{sigmoid}(z)=1/(1+e^{-z})$ ve $w_i=\log\frac{\theta_{i1}(1-\theta_{i0})}{\theta_{i0}(1-\theta_{i1})}$ olmak üzere naif Bayes sonsal olasılığının $p(y=1\mid\mathbf x)=\operatorname{sigmoid}(\mathbf w^\top\mathbf x+b)$ biçiminde olduğunu gösterin. $b$ terimini $\theta_{iy}$ parametreleri ve $\pi_1$ cinsinden ifade edin. $1$ sınıfında $0$ sınıfına göre daha sık boyalı olan bir piksel için $w_i$ ağırlığının işareti nedir?
    1. Tersine, her $(\mathbf w,b)$ ikilisinin uygun bir $\theta_{iy}\in(0,1)$ ve $\pi_1\in(0,1)$ seçiminden doğduğunu gösterin. Dolayısıyla naif Bayes ve lojistik regresyon aynı sonsal dağılım kümesini tanımlar ve yalnızca onu nasıl uydurdukları bakımından ayrılır.
    1. Eğitim kümesindeki iki sınıfın doğrusal olarak ayrılabilir olduğunu varsayın. Ayırıcı bir $(\mathbf w,b)$ ikilisi $t\to\infty$ çarpanıyla ölçeklendiğinde lojistik regresyonun koşullu olabilirliği nasıl değişir? Bu durum $(\mathbf w,b)$ ikilisinin maksimum olabilirlik tahmini için ne anlama gelir? Aynı veri üzerinde Laplace yumuşatmalı naif Bayes hangi $(\mathbf w,b)$ ikilisini döndürür?
   :exlabel:`ex_mdl-naive-bayes-discussion-after-eqref-eq`

<!--en:3f340057-->
1. **Gauss sınıf koşullu dağılımları.** Tek bir öznitelik için $x\mid y=0\sim\mathcal N(0,1)$ ve $x\mid y=1\sim\mathcal N(0,4)$ olsun ve her iki sınıfın önseli $1/2$ değerini taşısın.
    1. Bayes sınıflandırıcısının $1$ sınıfına atadığı $x$ kümesini bulun. Neden $x$ üzerindeki hiçbir eşik bu kümeyi üretemez? Hangi dönüştürülmüş öznitelik sınırı bir eşiğe çevirir?
    1. $d$ boyutta sınıfa özgü varyanslı Gauss naif Bayes'in sınıf skoru şöyledir:
       $$\log p(y)-\sum_{i=1}^d\left[\frac{(x_i-\mu_{iy})^2}{2\sigma_{iy}^2}+\frac12\log\left(2\pi\sigma_{iy}^2\right)\right].$$
       İki sınıf arasındaki sınırın $x_ix_j$ çapraz terimleri içermeyen ikinci dereceden bir yüzey olduğunu gösterin.
    1. İki boyutta eşit önsellere ve $0<\rho<1$ olmak üzere $\boldsymbol\Sigma_\pm=\left(\begin{smallmatrix}1&\pm\rho\\\pm\rho&1\end{smallmatrix}\right)$ kovaryanslarıyla $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$ ile $\mathcal N(\mathbf 0,\boldsymbol\Sigma_-)$ sınıf koşullu dağılımlarına sahip iki sınıf ele alın. İki sınıf skorunun farkının $2\rho x_1x_2/(1-\rho^2)$ olduğunu, dolayısıyla Bayes sınıflandırıcısının tam olarak $x_1x_2>0$ olduğunda $+$ sınıfını atadığını ve tekil her skorun ayrıca $x_1^2+x_2^2$ toplamına bağlı olduğunu gösterin. İki sınıf aynı marjinallere sahip olduğundan Gauss naif Bayes sınırsız veriyle bile rastgele tahmin düzeyinde kalır. $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$ altında $P(x_1x_2>0)=\frac12+\frac1\pi\arcsin\rho$ eşitliği geçerlidir (Sheppard formülü). Bayes hatasını $\rho$ parametresinin bir fonksiyonu olarak bulun ve $\rho=0.1$ ile $\rho=0.9$ için hesaplayın.
   :exlabel:`ex_mdl-naive-bayes-gaussian-boundaries`

<!--en:ae5df3bc-->
1. **Metin için iki olay modeli.** Bir $V$ sözcük dağarcığı *goal*, *match*, *vote* ve *poll* olmak üzere dört sözcükten oluşur. Eğitim kümesi üç spor belgesi ("goal goal match", "goal match match" ve "match vote") ile üç siyaset belgesi ("vote poll poll", "vote vote match" ve "poll vote") içerir. Çokterimli model bir belgeyi $V$ üzerindeki sınıfa özgü bir dağılımdan yapılan bağımsız sözcük çekilişlerinin bir dizisi olarak ele alır. Bernoulli modeli ise $V$ içindeki her sözcük için yalnızca belgede geçip geçmediğini kaydeder.
    1. Her iki modeli de Laplace yumuşatmasıyla tahmin edin. Çokterimli model için bir sınıfın her sözcük sayımına $1$ ve sınıfın toplam sayımına $|V|$ ekleyin. Bernoulli modeli için bir sözcüğün geçme olasılığını, $n_{iy}$ değeri $i$. sözcüğü içeren $y$ sınıfı belgelerini saymak üzere $(n_{iy}+1)/(n_y+2)$ ile tahmin edin.
    1. "goal match poll poll" belgesini her iki modelle sınıflandırın. Her bir kararı hangi sözcükler yönlendirir?
    1. Bir belgeyi kendisiyle $k$ kez uç uca birleştirin. İki modelin logaritmik sonsal bahis oranları nasıl değişir? Gerçek metinlerde bir belgede bir kez geçen bir sözcük yeniden geçme eğilimindedir :cite:`Church.Gale.1995`; :numref:`sec_mdl-distributions` içindeki Alıştırma :exref:`ex_mdl-distributions-word-burstiness` bu bulguyu yeniden üretir. Bu özellik çokterimli modelin hangi varsayımını ihlal eder?
   :exlabel:`ex_mdl-naive-bayes-two-event-models`

<!--en:9dfa4f0e-->
1. [code] **Eşleştirilmiş karşılaştırma.** Metin, naif Bayes ile softmax regresyonunu `pred` ile `pred_sr` doğrulukları üzerinden karşılaştırdı.
    1. Her iki model için aynı yeniden örneklenmiş indisleri kullanarak görüntü bazındaki doğruluk farkına bootstrap uygulayın ve doğrulukların farkı için %95 güven aralığını bildirin.
    1. Bu aralığın genişliğini iki marjinal aralığın genişliğiyle ve eşleştirilmemiş $\sqrt{p_1(1-p_1)/n+p_2(1-p_2)/n}$ standart hatasıyla karşılaştırın. İki doğruluk vektörünün korelasyonunu hesaplayın ve eşleştirmenin neden yardımcı olduğunu açıklamak için kullanın.
    1. Her iki modelin de yanlış bildiği, yalnızca naif Bayes'in doğru bildiği ve yalnızca softmax regresyonunun doğru bildiği test görüntülerini sayın. Doğrulukların farkını bu sayımlardan hangileri belirler? Naif Bayes'ten yalnızca bazı hatalarını düzelterek ayrılan bir model için bu tablo nasıl görünürdü?
   :exlabel:`ex_mdl-naive-bayes-paired-comparison`

<!--en:a0d57b26-->
1. **Kopyalanmış ve korelasyonlu kanıt.** İki sınıf eşit önsellere sahiptir ve ikili bir öznitelik için $p(x=1\mid y=1)=0.8$ ile $p(x=1\mid y=0)=0.2$ geçerlidir.
    1. Bir işlem hattı özniteliği $k$ kez saklıyor. %80 oranında doğru olan tahminler için naif Bayes'in en az %99.9 güven iddia ettiği en küçük $k$ değerini bulun.
    1. Şimdi yalnızca kısmen uyuşan iki kopya saklayın: $y$ verildiğinde ikinci kopya $q$ olasılıkla birinciye eşit olsun, aksi durumda aynı sınıf koşullu dağılımdan taze bir çekiliş olsun. Her iki kopyanın da $x$ ile aynı marjinale sahip olduğunu, dolayısıyla her iki kopya $1$ olduğunda naif Bayes'in yine $16/17\approx0.94$ güven iddia ettiğini gösterin. Doğru sonsal olasılığın $r=4(0.8+0.2q)/(0.2+0.8q)$ olmak üzere $r/(1+r)$ olduğunu gösterin ve $q\in\{1,0.75,0.5,0.25,0\}$ için hesaplayın. Fazladan sayma etkisi kopyaların korelasyonuna nasıl bağlıdır?
    1. Softmax öncesinde her sınıf skorunu $T=k$ değerine bölmenin (a) şıkkındaki doğru sonsal dağılımı geri kazandırdığını gösterin. Bunun için neden eşit önseller gereklidir? (Önsel terimi de $k$ değerine bölünür.)
   :exlabel:`ex_mdl-naive-bayes-duplicated-features`

<!--en:40c7328a-->
1. [code] **Etiket kayması.** Etiket kayması altında (:numref:`sec_environment-and-distribution-shift`), $p(\mathbf x\mid y)$ aynı kalırken hedef önsel $p_T(y)$ kaynak önsel $p_S(y)$ dağılımından farklılaşır.
    1. Hedef önsel altındaki sonsal dağılımın $p_T(y\mid\mathbf x)\propto p_S(y\mid\mathbf x)\,p_T(y)/p_S(y)$ olduğunu gösterin. Naif Bayes bunu kullanmak için neden yeniden eğitime ihtiyaç duymaz?
    1. Kazakların görüntülerin %90'ını oluşturduğu bir test kümesi kurun: 1000 test kazağının tamamı ve diğer sınıflardan rastgele çekilen 111 görüntü. Bunun üzerinde `pred` doğruluğunu, $p_T(\text{pullover})=0.9$ ve diğer her sınıf için $p_T(y)=1/90$ alınarak uygulanan (a) şıkkındaki düzeltilmiş kuralın doğruluğuyla karşılaştırın.
    1. Düzeltme, kazak skoruna $\log 9\approx2.2$ nat ekler ve diğerlerinden $2.2$ çıkarır. Bunu `#mdl-naive-bayes-calibration-3` hücresindeki skor farklarıyla karşılaştırın ve (b) şıkkında ölçtüğünüz değişimin büyüklüğünü açıklayın.
   :exlabel:`ex_mdl-naive-bayes-label-shift`

<!--en:7b102511-->
1. [code] **Sıcaklık ölçekleme.** ● Alıştırma :exref:`ex_mdl-naive-bayes-duplicated-features`, sınıf skorlarını $T=k$ değerine bölmenin özniteliklerin $k$ kat kopyalanmasını geri aldığını gösterir. Fashion-MNIST için etkin kopyalanma çarpanı bilinmez; bu nedenle sıcaklık ölçekleme :cite:`Guo.Pleiss.Sun.Weinberger.2017` bunun yerine $T$ parametresini ayrılmış veri üzerinde uydurur: sonsal dağılım $s_y(\mathbf x)/T$ değerlerinin softmax çıktısı olur.
    1. Modeli ilk $50{,}000$ eğitim görüntüsü üzerinde yeniden uydurun ve kalan $10{,}000$ görüntü üzerinde sonsal dağılımın ortalama negatif log-olabilirliğini en aza indirerek $T$ değerini seçin. $T$ test doğruluğunu neden değiştirmez?
    1. Uydurulan $T$ değerini aynı $50{,}000$ görüntülük modelin test kümesi üzerindeki skorlarına uygulayın ve `#mdl-naive-bayes-calibration-3` hücresindeki güvenilirlik tablosunu $0$, $0.5$, $0.7$, $0.9$, $0.99$ ve $1$ aralık sınırlarıyla yineleyin. Beyan edilen ortalama güveni doğrulukla karşılaştırın.
    1. Alıştırma :exref:`ex_mdl-naive-bayes-duplicated-features` kurulumunda gerçek veri üzerindeki skor farkının standart sapmasının, modelin öngördüğü standart sapmanın $\sqrt k$ katı olduğunu gösterin. Kazak/palto, tişört/gömlek ve kazak/gömlek çiftleri için bu oranın karesini hesaplayın ve uydurulan $T$ değeriyle karşılaştırın.
    1. Alıştırma :exref:`ex_mdl-naive-bayes-label-shift` içindeki önsel düzeltmesini orada kurulan test kümesi üzerinde sıcaklığı ölçeklenmiş sonsal dağılıma uygulayın. Düzeltilmiş önsel, sıcaklık ölçeklemesinden sonra neden çok daha fazla tahmini değiştirir?
   :exlabel:`ex_mdl-naive-bayes-temperature-scaling`

<!--en:4cb400c9-->
1. [code] **Eksik pikseller.** Her test görüntüsünün piksellerinin rastgele yarısını, `X_test` şekline sahip ve görünür pikseller için `True` olan ikili bir `M` maskesiyle gizleyin.
    1. Model altında gizli bir pikseli $p(\mathbf x\mid y)$ içinden marjinalleştirmenin onun çarpanını kaldırdığını, böylece görünür piksellerin skorunun $\log p(y)+\sum_{i\text{ visible}}\log p(x_i\mid y)$ olduğunu gösterin. Bunu `(X_test * M) @ np.log(P_xy).T + ((1 - X_test) * M) @ np.log(1 - P_xy).T` artı logaritmik önsel biçiminde iki matris çarpımıyla gerçekleştirin ve doğruluğu tam görüntülerin %71 doğruluğuyla karşılaştırın.
    1. Bunun yerine gizli pikselleri $0$, $1$ veya eğitim görüntülerinin ortalamasıyla doldurun ve afin biçimle puanlayın. Her doğruluğu :eqref:`eq_mdl-naive_bayes_affine` bağıntısından açıklayın; $0$ ile doldurmak her sınıfın skoruna ne ekler?
    1. Metindeki softmax regresyonunu gizli pikselleri $0$'a ayarlanmış görüntüler üzerinde puanlayın. Ayırt edici bir modelde, üretici modelin (a) şıkkında kullandığı hangi işlem eksiktir?
   :exlabel:`ex_mdl-naive-bayes-missing-pixels`

<!--en:905d616c-->
1. [extended] **Üretici ve ayırt edici öğrenme.** ●● :citet:`Ng.Jordan.2002`, naif Bayes ile Alıştırma :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq` uyarınca aynı sonsal dağılım ailesini koşullu olabilirliği en büyükleyerek uyduran lojistik regresyonu karşılaştırır. Naif Bayes parametrelerinin $d$ cinsinden logaritmik sayıda örnekten sonra anakütle değerlerine yaklaştığını ispatlarlar. Lojistik regresyon için ise asimptotik hatasına yaklaşmak üzere gereken örnek sayısı $d$ cinsinden en çok doğrusaldır ve en kötü durumda $d$ cinsinden en az doğrusaldır. İnceledikleri $15$ veri kümesinin çoğunda küçük eğitim kümeleri için naif Bayes, büyük eğitim kümeleri için lojistik regresyon daha düşük test hatasına sahiptir.
    1. Her sınıfın en az $m$ eğitim örneği olsun. Hoeffding eşitsizliğini (:numref:`sec_mdl-concentration-generalization`) ve birleşim sınırını kullanarak,
       $$m\ge\frac{\log(4d/\delta)}{2\varepsilon^2}.$$
       olduğunda iki sınıflı bir modelin yumuşatılmamış $2d$ adet $\hat\theta_{iy}$ tahmininin tamamının en az $1-\delta$ olasılıkla kendi anakütle değerlerinin $\varepsilon$ komşuluğunda yer aldığını gösterin. Bu sınırı $d=784$, $\varepsilon=0.05$ ve $\delta=0.05$ için hesaplayın.
    1. $|\hat\theta_{iy}-\theta_{iy}|$ üzerinde tekdüze bir sınır tek başına sınıf skorlarının değişimini sınırlamaz. Metindeki en büyük kazak-palto ağırlığını taşıyan köşe pikseli gibi $\theta_{iy}$ değeri $0$'a veya $1$'e yakın pikseller için bu neden böyledir? Skorların parametrelerle aynı hızda yakınsaması için $\theta_{iy}$ değerleri hakkında ne varsayılmalıdır?
    1. Veriyi kazaklar ve paltolarla sınırlayın. $n\in\{10,20,50,100,200,500,1000,2000,5000\}$ toplam eğitim kümesi büyüklükleri ve tüm $12{,}000$ görüntü için her iki sınıfı da içeren rastgele eğitim alt kümeleri çekin: $n=200$ düzeyine kadar her büyüklük için $20$, daha büyük her büyüklük için $5$ alt küme. Laplace yumuşatmalı naif Bayes'i ve ağırlık sönümsüz lojistik regresyonu uydurun. Küçük $n$ için eğitim verisi doğrusal olarak ayrılabilirdir ve Alıştırma :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq` (c) şıkkı uyarınca lojistik kaybın en küçükleyicisi yoktur; bu nedenle sıfır ilklemeden başlayarak sabit sayıda tam yığın gradyan adımı çalıştırın. Her iki sınıflandırıcının ortalama test hatalarını `d2l.plot` ile logaritmik bir eksende $n$'ye karşı çizin. Varsa hangi $n$ aralığında naif Bayes daha düşük hataya sahiptir?
    1. (c) şıkkını naif varsayımın geçerli olduğu yapay veriyle yineleyin: dengeli etiketler çekin ve $\theta_{iy}$ değerleri iki sınıfın tüm eğitim görüntülerinden tahmin edilmek üzere her pikseli bağımsız olarak $\mathrm{Bernoulli}(\theta_{iy})$ dağılımından örnekleyin. İki öğrenme eğrisi ve asimptotik hataları nasıl değişir?
    1. :citet:`Ng.Jordan.2002` içindeki Teorem 4, naif Bayes'in fazladan hatasını anakütle modelinin skor farkının sıfır yakınına düşme olasılığıyla sınırlar. Bu olasılığı gerçek pikseller ile (d) şıkkındaki yapay veri için karşılaştırın ve bu karşılaştırmanın (c) ile (d) şıklarındaki asimptotik hatalarla birlikte iki öğrenme eğrisi çiftini nasıl açıkladığını tartışın.
   :exlabel:`ex_mdl-naive-bayes-generative-vs-discriminative`

<!--en:2fcf4a1f-->
[Tartışmalar](https://d2l.discourse.group/t/418)

<!--en:f8d644e1-->
[Tartışmalar](https://d2l.discourse.group/t/1100)

<!--en:847c7565-->
[Tartışmalar](https://d2l.discourse.group/t/1101)

<!--en:847c7565-2-->
[Tartışmalar](https://d2l.discourse.group/t/1101)

<!--en:ad1a4b34-->
Naif Bayes ve Üretici ile Ayırt Edici Sınıflandırıcılar<br>**üretici ve ayırt edici · koşullu bağımsızlık · Laplace yumuşatması · log-bahis doğrusallığı · kalibrasyon ve aşırı güven**

<!--en:cdbb7a1f-->
::: {.slide title="10^236 İkili Görüntü, Yalnızca 60 000 Eğitim Örneği"}

<!--en:ccb1ec6c-->
[Motivasyon ve Birleşimsel Patlama]{.kicker}

<!--en:06bfbcc7-->
Önceki bölümlerde, doğrudan $p(y \mid \mathbf{x})$ koşullu etiket olasılığı üzerinde gradyan inişi çalıştırarak Fashion-MNIST üzerinde softmax regresyonunu eğittik ($7{,}850$ parametre, $\approx 83\%$ doğruluk). Bunun yerine her giysi sınıfının kendi görüntülerini nasıl ürettiğini $p(\mathbf{x} \mid y)$ ile modeller ve bunu Bayes kuralıyla tersine çevirirsek ne olur?

<!--en:8bcfc1e2-->
- **Birleşimsel duvar:** $d = 28 \times 28 = 784$ pikselin her biri tek bir ikili bite $x_i \in \{0, 1\}$ (boyalı veya boş) basitleştirilse bile $2^{784} \approx 10^{236}$ farklı ikili görüntü vardır.

<!--en:a36d653c-->
- **Kısıtsız arama tabloları olanaksızdır:** Keyfi bir $p(\mathbf{x} \mid y)$ dağılımını belirtmek sınıf başına $2^{784} - 1$ serbest olasılık gerektirirken tüm eğitim kümemiz yalnızca $60{,}000$ görüntüden (sınıf başına $6{,}000$ görüntü) oluşur.

<!--en:a80fe847-->
- **Naif Bayes kestirmesi:** $y$ sınıfı bilindiğinde $d$ özniteliğin koşullu bağımsız olduğunu varsayın; böylece eğitim tek pikselli frekansları saymaya, tahmin ise log-bahis oranlarını toplamaya indirgenir.

<!--en:c2e62719-->
::: {.slide title="Bayes Kuralı: Üretici ve Ayırt Edici Yollar"}

<!--en:140639c5-->
[İki Sınıflandırıcı Ailesi]{.kicker}

<!--en:3c842c97-->
- **Üretici yol:** Her sınıf için $p(\mathbf{x} \mid y)$ ve $p(y)$ dağılımlarını ayrı ayrı uydurun, ardından $p(y)\prod_i p(x_i \mid y)$ Bayes payı üzerinden tersine çevirin.

<!--en:1e793eea-->
- **Ayırt edici yol:** $p(\mathbf{x} \mid y)$ dağılımını modellemeyi atlayın ve $p(y \mid \mathbf{x})$ karar sınırını koşullu NLL ile doğrudan eniyileyin.

<!--en:28e6bee8-->
::: {.slide title="Naif Koşullu Bağımsızlık Varsayımı"}

<!--en:d1d2a0bb-->
[Sınıf Koşullu Yoğunluğu Çarpanlarına Ayırma]{.kicker}

<!--en:fe882cdf-->
- **Öznitelik geçmişlerini unutma:** Naif Bayes, $y$ sınıfı verildiğinde bir $x_i$ özniteliğini bilmenin başka herhangi bir $x_j$ özniteliği hakkında ek bilgi vermediğini varsayar:
  $$p(\mathbf{x} \mid y) = \prod_{i=1}^d p(x_i \mid y)$$

<!--en:313fa164-->
- **Üstel parametre azalması:** $d = 784$ ikili öznitelik ve $K = 10$ sınıf için sınıf başına $2^{784} - 1$ parametre, her biri $\le \frac{0.5}{\sqrt{6000}} \approx 0.0065$ standart hatayla tahmin edilen $784$ adet $\theta_{iy} = p(x_i = 1 \mid y)$ Bernoulli frekansına çöker.

<!--en:5f5bdd82-->
- **Bileşik ve ikili bağımsızlık:** İkili olarak ilişkisiz öznitelikler bileşik koşullu bağımsızlığı gerektirmez; örneğin $x_1, x_2$ adil bitler ve $x_3 = x_1 \oplus x_2$ ise her çift bağımsızdır ama $p(1,1,1) = 0 \neq \frac{1}{8}$ olur.

<!--en:1c9ce51b-->
::: {.slide title="Çözümlü Örnek: Elle İki Sözcüklü Bir Spam Filtresi"}

<!--en:b08ecb18-->
[Çarpımsal Olabilirlik Oranları]{.kicker}

<!--en:e41684d8-->
- **Kanıtları çarpma:** Önsel bahis oranı ($2/3$), `"free"` varlığı ($\times 4.5$) ve `"meeting"` yokluğu ($\times 3.0$) çarpılarak $9:1$ sonsal bahis oranını ($P = 0.90$) verir.

<!--en:70533c54-->
- **Toplamsal log-bahis oranı:** Logaritmik uzayda olabilirlik oranlarını çarpmak, log-bahis oranlarını toplamaya dönüşür ($-0.41 + 1.50 + 1.10 = +2.20$ nat).

<!--en:773dd669-->
::: {.slide title="Maksimum Olabilirlik Sayımı ve Sıfır Sayım Vetoları"}

<!--en:39c3e00f-->
[Laplace Bir Eklemeli Yumuşatma]{.kicker}

<!--en:353bfa84-->
Koşullu bağımsızlık altında eğitim kümesi log-olabilirliği, her $y$ sınıfı ve $i$ özniteliği için bağımsız bir yazı-tura log-olabilirliğine ayrışır ($n_y$ sınıf sayımını, $n_{iy}$ ise $y$ sınıfındaki etkin öznitelik sayımını gösterir):

<!--en:89ffa8ef-->
- **Ham MLE'nin sıfır sayım patolojisi ($\hat{\theta}_{iy} = n_{iy}/n_y$):** $n_{iy} = 0$ olduğunda ($4$ eğitim spam e-postasındaki `"meeting"` sözcüğü gibi) $\hat{\theta}_{iy} = 0$ olur ve $x_i = 1$ içeren gelecekteki her test örneği $y$ sınıfı için $0$ Bayes payı alır; yani tek bir öznitelik tüm sınıfı veto eder.

<!--en:1e8ed807-->
- **Laplace yumuşatması (Beta sonsal ortalaması):** Bir kurgusal pozitif örnek ve bir kurgusal negatif örnek eklemek, tekdüze $\mathrm{Beta}(1,1)$ önseli altındaki sonsal ortalamayı verir:
  $$\hat{\theta}_{iy} = \frac{n_{iy} + 1}{n_y + 2} \in (0, 1)$$
  Yumuşatmayla hem `"free"` hem de `"meeting"` içeren bir e-posta $0$ yerine $0.32$ spam olasılığı alır.

<!--en:134262d9-->
::: {.slide title="Logaritmik Uzayda Kayan Nokta Alt Taşmasını Önleme"}

<!--en:1d7f3c62-->
[Toplamsal Sınıf Skorları]{.kicker}

<!--en:1d1ce785-->
$d = 784$ piksel olasılığını $\prod_{i=1}^{784} p(x_i \mid y)$ kayan nokta aritmetiğinde doğrudan çarpmak yıkıcı biçimde başarısız olur: her çarpan $1/2$ olsa çarpımları $2^{-784} \approx 10^{-236}$ değerine iner ve `float32` en küçük pozitif alt-normal değerinin ($1.4 \times 10^{-45}$) çok altında kalır. Logaritma almak çarpımı toplamsal **sınıf skoruna** dönüştürür:

<!--en:077c822d-->
$10{,}000$ Fashion-MNIST test görüntüsü üzerinde $\log_{10} = s_y(\mathbf{x}) / \log 10$ ondalık üslerini incelemek logaritmik uzayın neden zorunlu olduğunu doğrular:

<!--en:ddd90c3c-->
::: {.slide title="Teorem: Bernoulli Naif Bayes Doğrusal Bir Sınıflandırıcıdır"}

<!--en:2568fb5b-->
[Log-Bahis Ağırlık Matrisi ve Kayma Terimi]{.kicker}

<!--en:9b4be85c-->
$x_i \in \{0, 1\}$ ikili öznitelikleri için $\log p(x_i \mid y) = x_i \log\theta_{iy} + (1 - x_i)\log(1 - \theta_{iy})$ yazabiliriz. $x_i$ ile çarpılan terimleri ve $x_i$ değişkeninden bağımsız terimleri bir araya toplamak her sınıf skorunun **$\mathbf{x}$ cinsinden afin bir fonksiyon** olduğunu ortaya koyar:

<!--en:ad8ebdc8-->
- **Softmax regresyonuyla özdeş mimari:** Bernoulli naif Bayes, $10 \times 784$ boyutunda bir $\mathbf{W}$ ağırlık matrisi ($w_{iy}$, $i$. pikselin $y$ sınıfında boyalı olmasının log-bahis oranıdır) ve $10$ elemanlı bir $\mathbf{b}$ kayma vektörü ($b_y$, tamamen boş bir görüntünün log-skorudur) saklar.

<!--en:00d4aa93-->
- **Lojistik regresyonla ikili eşdeğerlik:** $K = 2$ sınıf için $p(y = 1 \mid \mathbf{x}) = \operatorname{sigmoid}\bigl((\mathbf{w}_1 - \mathbf{w}_0)^\top \mathbf{x} + b_1 - b_0\bigr)$ eşitliği geçerlidir.

<!--en:23497d37-->
- **Gauss naif Bayes sınırları:** Sürekli $x_i \mid y \sim \mathcal{N}(\mu_{iy}, \sigma_{iy}^2)$ için paylaşılan varyanslar ($\sigma_{iy}^2 = \sigma_i^2$) ikinci dereceden $x_i^2$ terimlerini sadeleştirerek **doğrusal** bir sınır üretirken sınıfa özgü varyanslar $x_i x_j$ çapraz terimleri içermeyen **köşegen ikinci dereceden** bir sınır verir.

<!--en:9784bba2-->
::: {.slide title="Üretici ve Ayırt Edici Hiperdüzlemlerin Geometrisi"}

<!--en:d8f3bd2f-->
[Korelasyonlu Öznitelikler Sınırı Neden Eğer?]{.kicker}

<!--en:947782ef-->
- **Aynı doğrusal hipotez sınıfı, farklı uyumlar:** Bire bir aynı model ailesindeki iki doğrusal sınıflandırıcı neden farklı hata oranlarına ulaşır?

<!--en:2a4bc89b-->
- **Naif üretici uyum (sol panel, $19\%$ hata):** $x_1, x_2$ öznitelikleri her sınıf içinde korelasyonlu olduğunda gerçek bulutlar köşegen doğrultuda eğilir. Gauss naif Bayes eksenlere hizalı elipsler uydurur ($\operatorname{Cov} = \operatorname{diag}$) ve yanlış belirtilmiş bu elipsleri Bayes kuralıyla tersine çevirmek hiperdüzlemi yanlış açıya yerleştirir.

<!--en:5acd1b58-->
- **Doğrudan ayırt edici uyum (sağ panel, $7\%$ hata):** $p(y \mid \mathbf{x})$ dağılımını doğrudan uydurmak hiperdüzlemi korelasyon eğimiyle hizalayarak Bayes-en iyi hata oranına ulaşır.

<!--en:47516cf7-->
::: {.slide title="Fashion-MNIST Üzerinde Dört Satırda Naif Bayes Eğitimi"}

<!--en:5b479bd3-->
[Kodda Tek Geçişli Sayım]{.kicker}

<!--en:fab6ee17-->
Fashion-MNIST ikilileştirildikten sonra (gri tonlama yoğunluğunun $> 0$ olduğu her yerde $x_i = 1$ atamak $0.50$ genel boyalı piksel oranı verir), $7{,}850$ parametrenin tamamını uydurmak sıfır gradyan adımıyla tek bir sayım geçişi gerektirir:

<!--en:e79b6bb7-->
- **Laplace yumuşatması neden vazgeçilmezdir:** Spor ayakkabılar eğitim boyunca çerçevenin üst kısmına yakın $57$ pikseli hiç boyamaz ve $5$ test görüntüsü, gerçek sınıfının $6{,}000$ eğitim örneğinde hiç boyamadığı bir pikseli boyar; $+1 / +2$ sözde sayımları olmasaydı bu $5$ görüntünün tümü gerçek sınıfları için $-\infty$ skoru alırdı.

<!--en:b093df2d-->
::: {.slide title="Öğrenilen Sınıf Şablonları ve Üretilen Piksel Örnekleri"}

<!--en:47027d6d-->
[Üretici Modelin Hatırladıkları ve Unuttukları]{.kicker}

<!--en:4f04e8b6-->
**Piksel Bazında Sınıf Şablonları ($\hat{\theta}_{iy}$)**

<!--en:a931097e-->
**Bağımsız piksel yazı-tura örnekleri**

<!--en:18b14184-->
- **Şablonlar veri marjinallerini yansıtır:** Soldaki her şablon $6{,}000$ eğitim görüntüsünün piksel bazındaki tam ortalamasıdır; veri marjinalleriyle eşleşen her model bire bir aynı şablonlara sahiptir.

<!--en:d4b16fde-->
- **Örnekler bağımsızlık yanılgısını açığa çıkarır:** $\hat{\theta}_{iy}$ olasılıklarıyla $784$ bağımsız yazı-tura atmak (sağ panel), komşu sınır pikselleri eşgüdüm kurmadığı için benekli ve pürüzlü kenarlar üretir.

<!--en:bee84fa3-->
::: {.slide title="Gerçek Giysilerde Bağımsızlık Bozulmasını Niceleme"}

<!--en:2d6f9bcd-->
[Satır Geçişleri ve İkili Etek Ucu Korelasyonları]{.kicker}

<!--en:a471f981-->
Koşullu bağımsızlığın bozulmasını hem küresel olarak (her yatay tarama satırı boyunca boyalı alandan arka plana geçişleri sayarak) hem de yerel olarak (kazakların alt etek ucu boyunca $26$. satır, $14$. ve $15$. sütunlardaki iki bitişik piksel üzerinde) ölçebiliriz:

<!--en:19620fc2-->
- **Neredeyse iki kez kaydedilmiş tek bir öznitelik:** Her etek ucu pikseli kazakların $55\%$ kadarında boyalıdır. Bağımsızlık her ikisinin birlikte kazakların $0.55^2 = 30\%$ kadarında boyalı olacağını öngörürken gerçek veride ikisi birlikte kazakların **$54\%$** kadarında boyalıdır.

<!--en:0672c48b-->
::: {.slide title="Vektörleştirilmiş Çıkarım ve Bootstrap Hata Çubukları"}

<!--en:456a1645-->
[%70.6 +/- %0.9 Test Doğruluğu]{.kicker}

<!--en:199ab188-->
$s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$ afin biçimini kullanarak tek bir `X_test @ W.T + b` matris çarpımı tüm $10{,}000$ test görüntüsünü sınıflandırır ve $1{,}000$ bootstrap yeniden örneklemesi binom standart hatasını doğrular:

<!--en:86d95e34-->
- **Yüksek yanlılık, sıfıra yakın aşırı uyum farkı:** Eğitim doğruluğu ($71.7\%$), test doğruluğunun ($70.6\% \pm 0.9\%$) yalnızca yaklaşık $1$ yüzde puanı üzerinde yer alır. Daha fazla eğitim verisi toplamak geriye kalan $29\%$ hatayı düzeltemez; darboğaz bağımsızlık varsayımının **yanlılığıdır**.

<!--en:84f5e5a4-->
::: {.slide title="Baş Başa Karşılaştırma: Naif Bayes ve Softmax Regresyonu"}

<!--en:1474b258-->
[Aynı Doğrusal Aile, Farklı Amaç Fonksiyonu]{.kicker}

<!--en:a12090b4-->
$71\%$ doğruluk, ikilileştirilmiş $28 \times 28$ pikseller üzerinde herhangi bir doğrusal hiperdüzlem sınıflandırıcısının yapabileceği en iyi şey midir? Bire bir aynı ikili $\mathbf{X}$ vektörleri üzerinde $-\sum_i \log p(y_i \mid \mathbf{x}_i)$ çapraz entropisini en aza indirerek softmax regresyonu eğitmek soruyu yanıtlar:

<!--en:3984e686-->
- **Aynı model ailesi içinde $12$ yüzde puanlık sıçrama:** Softmax regresyonu **yaklaşık $83\%$** doğruluğa ulaşır ve kazak$\leftrightarrow$palto karışıklıklarını kabaca yarıya indirir ($614$ yerine yaklaşık $300$); çünkü ayırt edici gradyan inişi korelasyonlu piksel yamalarını çift saymaktan kaçınmak için ağırlıkları ortaklaşa ayarlar.

<!--en:9ec9e2c6-->
::: {.slide title="Giysi Grupları Boyunca Karışıklık Matrisini Çözümleme"}

<!--en:d09f07b7-->
[Saymanın En Çok Zorlandığı Yerler]{.kicker}

<!--en:e0eb0c4b-->
$10 \times 10$ boyutundaki $N_{ij}$ karışıklık matrisinin ($j$ sütunu gerçek sınıf, $i$ satırı tahmin edilen sınıftır) köşegen dışındaki en büyük altı elemanını çekip çıkarmak naif Bayes'in bu $12$ puanı nerede kaybettiğini tam olarak gösterir:

<!--en:b8f9c7af-->
- **İki ana karışıklık kümesi:** Dört uzun kollu veya üst beden giysisi (palto, kazak, gömlek, tişört) ile üç ayakkabı sınıfı (sandalet, spor ayakkabı, yarım bot) hataların büyük çoğunluğunu oluşturur; gömlekler yalnızca **$17\%$** oranında tanınır.

<!--en:b922892b-->
- **Belirgin silüetler kolay kalır:** Pantolon ($91\%$) ve spor ayakkabı ($89\%$) gibi kendine özgü uzamsal izlere sahip sınıflar bağımsız piksel sayımlarıyla bile temiz biçimde ayrılır.

<!--en:6b88886d-->
::: {.slide title="Log-Bahis Ayırt Edici Ağırlıklarını Görselleştirme"}

<!--en:47f35a52-->
[Kazak ve Palto Ağırlık Farkını Yorumlama]{.kicker}

<!--en:fa42270c-->
- **Doğrusal log-bahis farkı ($\mathbf{w}_{\text{pullover}} - \mathbf{w}_{\text{coat}}$):** $i$. piksel boş ($x_i = 0$) yerine boyalı ($x_i = 1$) olduğunda kazak ile palto arasındaki log-bahis oranını $w_{i,\text{pullover}} - w_{i,\text{coat}}$ nat kaydırır.

<!--en:6ea25d8b-->
- **Mavi gövde ($-1$ nat) boyalı olduğunda neden palto lehine oy vermez:** Gövde pikselleri kazakların $\approx 99.0\%$ ve paltoların $\approx 99.6\%$ kadarında boyalıdır; dolayısıyla boyalı bir gövde pikseli görmek log-oranı yalnızca $\log\frac{0.990}{0.996} \approx -0.006$ nat kaydırır. $-1$ nat ağırlığı $-\log\frac{1-0.990}{1-0.996}$ teriminden gelir: bir gövde pikseli *boş* bırakıldığında uygulanan cezadır.

<!--en:e71d0431-->
- **Kararlar kırmızı yan kenarlar boyunca verilir:** Boyalı giysilerde asıl ayrımı dış kol ve omuz pikselleri yönlendirir.

<!--en:11ee39e9-->
::: {.slide title="Kalibrasyon Denetimi: %99.2 Güven ile %70.6 Doğruluk"}

<!--en:149cbf91-->
[Beklenen Kalibrasyon Hatası (ECE)]{.kicker}

<!--en:95c46a29-->
Sınıf skorlarının üssünü alıp normalleştirmek modelin $p(y \mid \mathbf{x}) = \frac{\exp s_y(\mathbf{x})}{\sum_{y'} \exp s_{y'}(\mathbf{x})}$ sonsal olasılıklarını geri kazandırır. $10{,}000$ test tahminini güven aralıklarına gruplamak ağır **aşırı güveni** açığa çıkarır:

<!--en:83580eca-->
**Test görüntülerinin %92'si $\ge 99.9\%$ güven (`1.000`) iddia eder:** Test kümesi boyunca en yüksek iki sınıf skoru arasındaki medyan fark **$60$ nat** ($e^{-60} \approx 10^{-26}$) düzeyindedir ve $\mathrm{ECE} = 0.29$ değerinde bir Beklenen Kalibrasyon Hatası üretir (softmax regresyonunda $< 0.03$ ile karşılaştırıldığında).

<!--en:052d1692-->
::: {.slide title="Korelasyonlu Öznitelikler Neden Aşırı Güvene Yol Açar?"}

<!--en:b4b10ceb-->
[Kopyalanmış Kanıt Teoremi]{.kicker}

<!--en:b25afe35-->
- **Kopyalama log-bahis oranını $k$ ile çarpar:** Olabilirlik oranı $r = 4$ ($80\%$ gerçek doğruluk) olan bir ipucu $k = 5$ kez kopyalandığında naif Bayes $4^5 = 1024$ bahis oranı ($99.9\%$ güven) bildirir.

<!--en:d7df09cb-->
- **Onarım:** $T = k$ ile $s_y(\mathbf{x})/T$ sıcaklık ölçeklemesi, eşit önseller altında sınıf sıralamalarını değiştirmeden kalibre edilmiş log-bahis oranlarını geri kazandırır.

<!--en:95e73be7-->
::: {.slide title="Eğitim Sonrası Onarım: Sıcaklık Ölçekleme ve Etiket Kayması"}

<!--en:bed13cdf-->
[Yeniden Eğitmeden Olasılıkları Düzeltme]{.kicker}

<!--en:12482acf-->
İki işlemsel ayarlama, öğrenilen $7{,}840$ adet $\hat{\theta}_{iy}$ piksel frekansına hiç dokunmadan test anında naif Bayes olasılıklarını onarır:

<!--en:5ccd06b8-->
- **1. Sıcaklık ölçekleme ($p_T(y \mid \mathbf{x}) = \operatorname{softmax}\bigl(s_y(\mathbf{x})/T\bigr)$):** Her sınıf skorunu tek bir skaler $T > 1$ sıcaklığına bölmek (ayrılmış bir doğrulama kümesi üzerinde NLL en aza indirilerek uydurulur), $\operatorname{argmax}_y s_y(\mathbf{x})$ kararını değiştirmeden $60$ natlık skor farklarını kalibre edilmiş log-bahis oranlarına küçültür. Eşit önseller altında kopyalanmış $k$ öznitelik için $T = k$ seçmek tam sonsal dağılımı geri kazandırır.

<!--en:78adc8b5-->
- **2. Yeniden eğitimsiz etiket kayması uyarlaması:** Dağıtım anındaki $p_T(y)$ sınıf önseli eğitimdeki $p_S(y)$ önselinden farklıyken $p(\mathbf{x} \mid y)$ sabit kalıyorsa (*etiket kayması*), üretici bir sınıflandırıcı kayma terimini tek satırda günceller:
  $$s_y^{\mathrm{target}}(\mathbf{x}) = s_y^{\mathrm{source}}(\mathbf{x}) + \log\frac{p_T(y)}{p_S(y)}$$
  ($60$ natlık öznitelik toplamının $2.2$ natlık önsel kaymasını bastırmaması için sıcaklık ölçeklemesinin önsel kayması eklenmeden *önce* uygulanması gerektiğine dikkat edin.)

<!--en:aa24b3d7-->
::: {.slide title="Üretici Sınıflandırıcıların Kazandığı Yer: Eksik Öznitelikler"}

<!--en:327674dd-->
[Tam Analitik Marjinalleştirme]{.kicker}

<!--en:f32707ad-->
- **Tam marjinalleştirme:** Örtülmüş $j \in \mathcal{U}$ pikselleri üzerinden toplama yapmak bunların çarpanlarını doğrudan skordan düşürür: $s_y(\mathbf{x}_{\mathcal{V}}) = \log p(y) + \sum_{i \in \mathcal{V}} \log p(x_i \mid y)$.

<!--en:38fb3677-->
- **Sıfır atama tuzağı:** $\mathbf{w}_y^\top\mathbf{x} + b_y$ içinde $x_j = 0$ atamak, $b_y = \log p(y) + \sum_j \log(1-\theta_{jy})$ üzerinden örtülmüş pikselleri gözlenmiş boş arka plan olarak değerlendirir.

<!--en:9ffe30cf-->
::: {.slide title="Ng ve Jordan (2002) Örneklem Karmaşıklığı Kesişimi"}

<!--en:6ac9ebaf-->
[O(log d) ve O(d) Öğrenme Eğrileri]{.kicker}

<!--en:331b6f07-->
- **Küçük $n$:** $1\text{D}$ piksel frekansları birbirinden ayrık olduğundan $2d$ parametre üzerindeki bir birleşim sınırı, asimptotik tabanına ulaşmak için yalnızca $n = O(\log d)$ örneğe ihtiyaç duyar (düşük varyans, daha yüksek yanlılık).

<!--en:df3f03f7-->
- **Büyük $n$ (ayırt edici kazanır):** Lojistik veya softmax regresyonu birbirine bağlı $d$ ağırlığı uydurur ve $n = O(d)$ örneğe ihtiyaç duyabilir, ancak daha düşük bir asimptotik hataya ulaşır. Tam Fashion-MNIST eğitim kümesinde yaklaşık $83\%$ ile $71\%$ doğruluk görülür.

<!--en:bb42bee3-->
- **Eğriler teoremin şematik bir gösterimidir.** Fashion-MNIST üzerinde kesişip kesişmedikleri ve nerede kesiştikleri alıştırma olarak bırakılmıştır.

<!--en:8df44132-->
::: {.slide title="Üretici ve Ayırt Edici Sınıflandırıcıların Karşılaştırması"}

<!--en:9f41cf81-->
[Baş Başa Sentez]{.kicker}

<!--en:1e4a6c96-->
| Boyut | Bernoulli Naif Bayes (Üretici) | Lojistik / Softmax Regresyonu (Ayırt Edici) |

<!--en:adcf4423-->
| **Olasılıksal amaç** | Bileşik olabilirlik $\prod_i p(\mathbf{x}_i \mid y_i)\,p(y_i)$ | Koşullu olabilirlik $\prod_i p(y_i \mid \mathbf{x}_i)$ |

<!--en:b5cd81d3-->
| **Karar skoru $s_y(\mathbf{x})$** | Afin $\mathbf{w}_y^\top \mathbf{x} + b_y$ ($w_{iy} = \log\frac{\theta_{iy}}{1-\theta_{iy}}$) | Afin $\mathbf{w}_y^\top \mathbf{x} + b_y$ (doğrudan SGD ile uydurulur) |

<!--en:54ab405b-->
| **Eğitim algoritması** | Tek geçişli kapalı biçimli sayım ($O(nd)$) | Dönemler boyunca yinelemeli gradyan eniyilemesi |

<!--en:dc2bcbbd-->
| **Örneklem karmaşıklığı** | Asimptotik tabana ulaşmak için **$O(\log d)$** örnek | Asimptotik tabana ulaşmak için **$O(d)$** örnek |

<!--en:c657efae-->
| **Asimptotik doğruluk ($n \gg d$)** | Daha düşük (Fashion-MNIST üzerinde $70.6\%$; yüksek yanlılık) | Daha yüksek (Fashion-MNIST üzerinde $\approx 83\%$; düşük yanlılık) |

<!--en:0e5a3a14-->
| **Olasılık kalibrasyonu** | Ağır aşırı güvenli ($\mathrm{ECE} = 0.29$; çift sayma) | İyi kalibre edilmiş ($\mathrm{ECE} < 0.03$) |

<!--en:ae32d906-->
| **Test anında eksik öznitelikler** | Tam kapalı biçimli marjinalleştirme (çarpanları düşürür) | Marjinalleştirme kuralı yoktur; değer ataması gerektirir |

<!--en:db472332-->
::: {.slide title="Kavram Kontrolü: Naif Bayes ve Kalibrasyon"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:24a5f3cd-->
1. **Bernoulli naif Bayes XOR öğrenebilir mi?** $(0,0), (0,1), (1,0), (1,1)$ dört ikili noktası üzerinde $y = x_1 \oplus x_2$ olsun. Neden hiçbir $\theta_{iy} \in (0, 1)$ Bernoulli naif Bayes parametre seçimi dört noktanın tümünü doğru sınıflandıramaz?

<!--en:c3fcefad-->
2. **Güçlü bir önsele karşı kopyalanmış ipucu:** İki sınıfın önsel bahis oranı $\frac{\pi_1}{\pi_0} = \frac{1}{5}$ olsun. İkili bir $x=1$ özniteliğinin olabilirlik oranı $r = \frac{p(x=1\mid y=1)}{p(x=1\mid y=0)} = 4$ ve işlem hattı $x$ özniteliğini üç kez kopyalıyor ($k = 3$). Gerçek sonsal dağılım hangi sınıfı tahmin eder ve naif Bayes hangi sınıfı tahmin eder?

<!--en:527ecfca-->
3. **Sıfırla doldurma neden marjinalleştirme değildir:** $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$ afin skorunda örtülmüş bir $x_i = 0$ pikselini sıfıra eşitlemek neden $x_i$ değişkenini $p(\mathbf{x} \mid y)$ içinden marjinalleştiremez?

<!--en:55575ea1-->
::: {.slide title="Kavram Kontrolü: Naif Bayes ve Kalibrasyon (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:549fd1ab-->
1. Bernoulli naif Bayes, karar sınırı tek bir düz hiperdüzlem olan $(\mathbf{w}_1 - \mathbf{w}_0)^\top \mathbf{x} + (b_1 - b_0)$ afin log-bahis skorunu üretir; oysa XOR doğrusal olarak ayrılamaz (hatta her $\hat{\theta}_{iy} = 1/2$ marjinal frekansı her ağırlığı $w_{iy} = \log 1 = 0$ yapar).

<!--en:df2c568e-->
2. Gerçek sonsal bahis oranı $\frac{1}{5} \times 4 = \frac{4}{5} < 1$ olduğundan **$0$ sınıfını** tahmin eder ($p(y=1\mid x=1) = 4/9 \approx 44\%$). Naif Bayes ise $\frac{1}{5} \times 4^3 = \frac{64}{5} = 12.8 > 1$ bahis oranını hesaplar ve $92.8\%$ beyan edilen güvenle tahmini **$1$ sınıfına** çevirir.

<!--en:75647432-->
3. $b_y = \log p(y) + \sum_{j=1}^d \log(1 - \theta_{jy})$ ifadesi her piksel için $\log(1 - \theta_{iy})$ terimini zaten içerdiğinden $x_i = 0$ atamak $i$. pikseli, $i$. pikselin çarpanını düşürmek ($1$) yerine **gözlenmiş boş arka plan** ($p(x_i=0\mid y) = 1-\theta_{iy}$) olarak puanlar.

<!--en:c8912351-->
::: {.slide title="Özet: Naif Bayes ve Üretici Sınıflandırma"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:f932efc8-->
| Kavram | Matematiksel Biçim | İstatistiksel ve Derin Öğrenmedeki Rolü |

<!--en:29f45595-->
| **Üretici Bayes kuralı** | $\hat{y} = \operatorname{argmax}_y p(\mathbf{x} \mid y)\,p(y)$ | Sınıf koşullu bir veri modelini sınıflandırıcıya tersine çevirir |

<!--en:cbfaa886-->
| **Naif çarpanlara ayırma** | $p(\mathbf{x} \mid y) = \prod_{i=1}^d p(x_i \mid y)$ | Sınıf başına $2^d - 1$ tablo girdisini $d$ bağımsız marjinale indirger |

<!--en:039f7267-->
| **Laplace yumuşatması** | $\hat{\theta}_{iy} = \frac{n_{iy} + 1}{n_y + 2}$ ($\mathrm{Beta}(1,1)$ ortalaması) | Görülmemiş öznitelik-sınıf bileşimlerinin ($n_{iy} = 0$) $y$ sınıfını veto etmesini önler |

<!--en:6b9c92a7-->
| **Log-bahis afin skoru** | $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$, $w_{iy} = \log\frac{\theta_{iy}}{1-\theta_{iy}}$ | Bernoulli naif Bayes'in softmax ailesinde doğrusal bir sınıflandırıcı olduğunu ispatlar |

<!--en:7bba0e4b-->
| **Kopyalanmış kanıt yanlılığı** | $\log\text{odds}_{\mathrm{NB}} = \log\frac{\pi_1}{\pi_0} + k\log r(x)$ | Korelasyonlu öznitelikler log-bahis oranını çarparak güveni şişirir ($\mathrm{ECE} = 0.29$) |

<!--en:39894a9b-->
| **Ng-Jordan ödünleşimi** | Naif Bayes: $O(\log d)$ örnek; Lojistik: $O(d)$ | Üretici sayım küçük $n$ değerlerinde daha hızlı yakınsar; büyük $n$ değerlerinde ayırt edici SGD kazanır |
