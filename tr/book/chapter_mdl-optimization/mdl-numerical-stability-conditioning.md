<!--en:19cb6299-->
# Sayısal Kararlılık ve Koşulluluk

<!--en:93276587-->
Bu bölümde şimdiye dek yapılan her hesaplama kayan nokta aritmetiğinde çalıştı ve sonuçları sanki tam gerçel sayılarmış gibi okuduk. Çoğu zaman bu kullanışlı kurgu sorunsuz işler. Ancak kimi zaman bir eğitim kaybı `NaN` değerine dönüşür ya da bir doğrusal çözücü son derece makul görünen ama ağır biçimde yanlış bir yanıt döndürür. Bu bölümde yanıtı optimizasyon algoritması yerine ne zaman sonlu hassasiyetli aritmetiğin belirlediğini ve bu konuda neler yapabileceğimizi soruyoruz.

<!--en:a75f84f1-->
İki küçük örnek sayısal sorunların hangi iki yoldan ortaya çıktığını gösterir. İlk olarak $(1000, 1001, 1002)$ şeklindeki üç logit değeri, olasılıkları $(0.09, 0.24, 0.67)$ olan son derece sıradan bir softmax tanımlar. Ne var ki ders kitabı formülünü yazıldığı gibi hesaplarsak çift hassasiyette (fp64) bile üç kez `NaN` döndürür. İkinci olarak $12\times12$ boyutlu bir doğrusal sisteme uygulanan `np.linalg.solve`, verilen sistemden yalnızca on yedinci ondalık basamakta ayrılan bir sistemin tam çözümü olmasına karşın %30 hatalı bir yanıt döndürür. İlk hata `NaN` kaybıyla eğitimi durdururken ikincisi fark edilmeden gözden kaçar.

<!--en:0a0b2a1b-->
Bu iki başarısızlığın temelden farklı nedenleri vardır. Saf softmax formülü hiçbir standart kayan nokta biçiminin tutamayacağı kadar büyük bir sayı olan $e^{1000}$ üzerinden geçerken, $e^{1000}$ değerini hiç oluşturmayan cebirsel olarak eşdeğer bir yeniden yazım son basamakta birkaç birim hassasiyetle doğru sonuç verir. Buna karşılık $12\times12$ boyutlu doğrusal sistem o kadar duyarlıdır ki verilerinin on altıncı basamağındaki bir yuvarlama hatası çözümü daha ilk basamakta oynatır ve çözücünün hiçbir yeniden yazımı bu duyarlılığı geri alamaz.

<!--en:c6fc45f0-->
Bu iki durumu birbirinden ayırt etmek için bilgisayarların gerçel sayıları nasıl sakladığını ve her yuvarlamanın ne kadar hata kattığını inceleyerek başlıyoruz. Ardından softmax ve çapraz entropiyi biçimin tutamayacağı sayılardan hiç geçmeyecek şekilde, varyansı da birbirine çok yakın büyük sayıları hiç çıkarmayacak şekilde yeniden yazıyoruz. Daha sonra kötü bir algoritmayı doğası gereği zor bir problemden ayıran bir duyarlılık ölçüsü olarak bir fonksiyonun koşul sayısını tanıtıyoruz. Son olarak bir doğrusal sistemin koşul sayısının hem en küçük kareler çözümünün koruyabileceği basamak sayısını hem de :numref:`sec_mdl-gradient-based-optimization` içinde olduğu gibi gradyan inişinin gerektirdiği adım sayısını nasıl yönettiğini görüyoruz. :numref:`sec_numerics` modern eğitimin uygulamada düşük hassasiyetli biçimleri nasıl kullandığını gösterirken, burada bu biçimlerdeki hesaplamaların neden başarılı veya başarısız olduğunu türetiyoruz.

<!--en:f908a5f0-->
Tekil herhangi bir formülden daha önemli olan üç fikir vardır: kayan nokta aritmetiği için bağıl yuvarlama modeli, kararsız bir algoritmanın iyi koşullu bir problemi kötü koşullu bir ara adımdan geçirdiği ilkesi ve çözücünün çözüm hatasını problemin duyarlılığına bağlayan sınır. Toplama sırası ve ridge düzenlileştirmesi alt bölümleri ilk okumada atlanabilir.

<!--en:57f84458-->
## Kayan Nokta Aritmetiği

<!--en:b0a7f44b-->
### Gösterim ve Aralık Yapısı

<!--en:d58287d2-->
Bilgisayardan $1.1$ sayısını saklamasını istediğimizde gerçekte ne saklar? Mekanizmayı en kolay biçimde ikili noktadan sonra yalnızca iki bit tutan oyuncak bir ikili biçimde görebiliriz. $1$ ile $2$ arasında bu biçim yalnızca dört değer tutabilir: $(1.00)_2=1$, $(1.01)_2=1.25$, $(1.10)_2=1.5$ ve $(1.11)_2=1.75$. Bu dört değeri ikinin kuvvetleriyle çarpmak diğer aralıkları doldurur: $2$ ile $4$ arasında $2, 2.5, 3, 3.5$; $0.5$ ile $1$ arasında ise $0.5, 0.625, 0.75, 0.875$. İkinin ardışık kuvvetleri arasındaki bir $[2^e, 2^{e+1})$ aralığı olan her *oktav* tam olarak dört değer barındırır; dolayısıyla komşu sayılar arasındaki mutlak boşluk büyüklük her ikiye katlandığında iki katına çıkar.

<!--en:5990a4c7-->
Izgara noktaları arasına düşen her gerçel sayı en yakın ızgara noktasına yuvarlanır: $1.1\mapsto1$ ($-0.091$ bağıl hata), $1.3\mapsto1.25$ ($-0.038$ hata) ve $3.3\mapsto3.5$ ($+0.061$ hata). Tam orta noktalar eşitlik durumudur ve standart aritmetik eşitliği son biti $0$ olan komşu lehine bozar: bu yüzden $1.125$ orta noktası $-0.111$ hatayla $1$ değerine yuvarlanır. Hiçbir bağıl hatanın $1/8$ değerini aşmadığına dikkat edin. Yuvarlama bir sayıyı en fazla yarım aralık kadar oynatır ve her oktavda yarım aralık, oktavın en küçük değerinin $1/8$ katıdır. :numref:`fig_mdl-opt-fp-number-line` bu ızgarayı gerçel sayı doğrusu üzerinde gösterir.

<!--en:920b2144-->
![İki mantis bitli oyuncak bir biçim için gerçel sayı doğrusu üzerindeki kayan nokta sayıları (oktav başına dört değer, $\varepsilon_{\mathrm{mach}}=1/4$, en küçük normal sayı $0.25$). Komşular arasındaki mutlak boşluk ikinin her kuvvetinde iki katına çıkarken bağıl boşluk $\varepsilon_{\mathrm{mach}}$ yakınında kalır. En küçük normal sayının altında altnormal sayılar sıfıra kadar aynı aralıkla devam eder; eksen kesmesinden sonra gerçek biçimler kendi taşma eşiklerinde sona erer (fp16 $65504$ değerinde, fp32 yaklaşık $3.4\times10^{38}$ değerinde).](../img/mdl-opt-fp-number-line.svg)

<!--en:963c18da-->
Gerçek kayan nokta biçimleri de yalnızca daha fazla bitle aynı biçimde çalışır. Bir kayan nokta sayısı, ikili noktadan sonra sabit bir $p$ ikili basamak bütçesine sahip iki tabanında bilimsel gösterimdir:

<!--en:3312f236-->
Bu gösterim bir $s$ işaret biti, $b_1,\ldots,b_p$ *mantis* (veya anlamlı kısım) bitleri ve sabit bir aralıktan seçilen bir $e$ tam sayı üssüyle belirlenir. Üs biçimin temsil edebileceği büyüklük aralığını, mantis ise bağıl hassasiyetini belirler. $[2^e, 2^{e+1})$ oktavı içinde komşu değerler birbirinden $2^{e-p}$ aralıkla ayrılır. $1$ sayısından temsil edilebilir bir sonraki sayıya olan $\varepsilon_{\mathrm{mach}}=2^{-p}$ boşluğuna *makine epsilonu* denir; oyuncak biçimimizde $p=2$ ve $\varepsilon_{\mathrm{mach}}=1/4$ değerindedir.

<!--en:946ccf0c-->
Gerçel bir $x$ sayısını temsil edilebilir en yakın değere yuvarlamak onu en fazla yarım aralık, yani $2^{e-p-1}$ kadar oynatır. Oktav boyunca $|x|\ge2^e$ olduğundan bağıl hata en fazla $2^{-p-1}$ olur. Aralık içi bir üsle :eqref:`eq_mdl-opt-float-format` biçimine sahip değerlere *normal* dediğimizde, normal bir sayıya yuvarlanan her gerçel $x$ sayısı şu bağıntıyı sağlar:

<!--en:31669e4b-->
Sözlü olarak her yuvarlama bir sayıyı $2^{p+1}$ birimde en fazla bir birim bozar: oyuncak biçimimizde $8$ birimde bir, fp32 ($p=23$) biçiminde yaklaşık 17 milyonda bir ve bf16 ($p=7$) biçiminde $256$ birimde bir. $u$ sınırına *birim yuvarlama hatası* denir. Standart IEEE aritmetiği her temel işlemin sonucunu temsil edilebilir en yakın değere yuvarlar; dolayısıyla hesaplanan $x\oplus y$ toplamı $|\delta|\le u$ olmak üzere $(x+y)(1+\delta)$ değerine eşittir ve aynı garanti $-$, $\times$ ve $/$ işlemleri için de geçerlidir :cite:`IEEE.754.2019,Goldberg.1991`.

<!--en:b6e3c76c-->
Bu temiz bağıl modelin üç istisnası vardır. Biçimin tutabileceğinden büyük sonuçlar *taşarak* $\infty$ olur. En küçük normal sayıdan küçük sonuçlar *alt taşmaya* uğrar ve sıfıra kalan boşluğu dolduran *altnormal* sayılar üzerinden aşağı iner. $0/0$ veya $\infty/\infty$ gibi tanımsız işlemler `NaN` üretir. Üçü de bağıl değil mutlak ölçek etkileridir ve standart biçimleri ortaya koyduktan hemen sonra bunlara döneceğiz.

<!--en:85b851a3-->
### Biçimler

<!--en:b71f496e-->
Derin öğrenme, çift hassasiyetten (fp64) daha dar beş biçime dayanır. Her biçimin $\varepsilon_{\mathrm{mach}}$ makine epsilonunu, en küçük normal sayısını ve en büyük sonlu değerini doğrudan kütüphaneden inceleyelim:

<!--en:012e7947-->
**fp32**, $p=23$ mantis biti (yaklaşık yedi ondalık basamak) tutar ve $3.4\times10^{38}$ düzeyine kadar ulaşır. **fp16**, $p=10$ bit (yaklaşık üç ondalık basamak) tutar ama dar bir üs aralığına sahiptir: $65504$ üzerinde taşar ve $2^{-14}\approx6.1\times10^{-5}$ altında değerleri altnormal hale gelir. **bf16** (kütüphanelerde `bfloat16`) tam tersi ödünleşimi yapar. Yalnızca $p=7$ mantis biti ($\varepsilon_{\mathrm{mach}}=2^{-7}\approx
0.0078$, kabaca iki ila üç ondalık basamak) tutma pahasına fp32 biçiminin sekiz üs bitinin tamamını koruyarak geniş dinamik aralığını muhafaza eder. bf16 için sıkça anılan $2^{-8}$ değerinin $u=\varepsilon_{\mathrm{mach}}/2$ birim yuvarlama hatası olduğuna dikkat edin. İki fp8 biçimi bu ödünleşimi daha da ileri taşır: E4M3 üç mantis biti (yaklaşık bir ondalık basamak) tutup en çok $448$ değerine çıkarken, E5M2 iki mantis bitini fp16 biçiminin üs aralığıyla birleştirir. Bu kadar dar bir dinamik aralıkla fp8 yalnızca tensör veya değer bloğu başına ayrı bir ölçek çarpanıyla eşleştirildiğinde kullanışlıdır.

<!--en:61a367c8-->
bf16 yalnızca bir fp32 sayısının üstteki 16 biti olduğundan (aynı işaret biti, aynı sekiz üs biti ve ilk yedi mantis biti), fp32 sayısını bf16 biçimine dönüştürmek alttaki 16 biti yuvarlayıp atmaya karşılık gelir. Bu yuvarlamayı doğrudan ham bit örüntüsü üzerinde tam sayı aritmetiğiyle gerçekleştirebiliriz. Atılan 16 bitin orta noktası `0x8000` olduğundan `0x7FFF` (orta noktanın bir altı) ve tutulan en düşük bit $1$ ise buna ek olarak bir daha ekler, ardından alttaki 16 biti sıfırlarız. Bu toplam ancak ve ancak atılan kısım kesin olarak orta noktanın üzerindeyse ya da tutulan bit tek iken tam orta noktanın üzerindeyse tutulan bitlere elde aktarır. Bu işlem tek bir bit manipülasyonu satırında en yakına, eşitlikte çifte yuvarlamadır; :exref:`ex_mdl-numerical-stability-conditioning-stochastic-rounding` numaralı alıştırma bunun üzerine stokastik yuvarlamayı kurar. Bunu orta noktanın üzerindeki bir girdi ve iki tam eşitlik durumu üzerinde doğrulayalım:

<!--en:9abf08b0-->
Beklendiği gibi ilk girdi $1$ ile $1+2^{-7}$ arasındaki orta noktanın üzerinde kalır ve yukarı yuvarlanır. İkincisi tam bu orta noktanın üzerinde oturur ve çift komşu olan $1$ değerine aşağı yuvarlanırken, üçüncüsü $1+2^{-7}$ ile $1+2^{-6}$ arasındaki orta noktanın üzerinde oturur ve çift komşu olan $1+2^{-6}$ değerine yukarı yuvarlanır. Şimdi aynı eşitlik kuralını fp32 biçiminde denetleyelim, aralığın büyüklükle nasıl genişlediğini gözlemleyelim ve her biçimin taşma olmadan üssünü alabileceği en büyük logit değerini bulalım:

<!--en:51acfb70-->
Burada $1+\varepsilon_{\mathrm{mach}}/2$, $1$ ile bir üst komşusu arasındaki orta noktadır; dolayısıyla eşitlikte çifte yuvarlama kuralı onu geri $1$ değerine gönderir. Yarım aralığa karşılık gelen en kötü durum yuvarlama hatası gerçekten oluşur ve $|\delta|\le u$ sınırının hemen içinde kalan $u/(1+u)$ bağıl hatasını verir. Bu sırada $2^{20}$ noktasındaki boşluk, $1$ noktasındaki boşluğun $2^{20}$ katıdır (yaklaşık bir milyon katı). Son olarak son üç satır $e^x$ ifadesinin nerede taştığını tam olarak belirler: fp16 biçiminde $11.09$, fp32 biçiminde $88.72$ ve fp64 biçiminde $709.78$ üzerinde.

<!--en:1ee0eae1-->
### Taşma, Alt Taşma ve Küçük Güncellemeler

<!--en:eb8be9e2-->
Üstel fonksiyon toplamsal bir ölçeği çarpımsal bir ölçeğe dönüştürdüğünden mütevazı logit değerleri bile taşabilir. fp16 biçiminde $\log 65504\approx11.09$ tavanı, olağan normalleştirilmemiş sınıflandırıcı puanlarının aralığının tam içinde kalır.

<!--en:5ea23b76-->
Diğer uçta ise $e^{-x}$ alt taşmaya uğrar. En küçük normal sayının altında bir biçim, anlamlı bitleri tek tek kaybederken aynı mutlak aralığı koruyan altnormal sayılar üzerinden ilerler ve sonunda değerler tamamen $0$ noktasına yuvarlanır. Daha sonra $\log 0$ almak $-\infty$ üretir ve geri geçiş `inf` veya `NaN` ile dolar. fp16 biçiminde altnormal sayılar $2^{-14}\approx6.1\times10^{-5}$ altında başlar, en küçük altnormal sayı $2^{-24}\approx6\times10^{-8}$ değerindedir ve $2^{-25}\approx3\times10^{-8}$ altındaki her şey doğrudan sıfıra yuvarlanır.

<!--en:0f82036a-->
Toplama işlemi eğitim açısından doğrudan önem taşıyan ikinci bir mutlak eşik ortaya çıkarır. Bir gradyan adımı $w$ ağırlığını $w-\eta g$ ile değiştirir. $\eta g$ güncellemesi $w$ etrafındaki ızgara aralığına kıyasla küçükse toplam doğrudan geri $w$ değerine yuvarlanır ve adım ardında hiçbir iz bırakmadan kaybolur.

<!--en:3fb63396-->
**Önerme (küçük güncellemeler kaybolur).** *$p$ mantis bitli bir biçimde $2^e\le w<2^{e+1}$ koşulunu sağlayan bir $w>0$ kayan nokta sayısı ve gerçel bir $\Delta$ verilsin. $w=2^e$ ve $\Delta<0$ durumu dışında $|\Delta|<2^{e-p-1}$ ise $\mathrm{fl}(w+\Delta)=w$ olur; istisnai durumda ise aynı sonuç $|\Delta|<2^{e-p-2}$ için geçerlidir.*

<!--en:6aae5b88-->
**İspat.** $[2^e, 2^{e+1}]$ aralığında temsil edilebilir sayılar birbirinden $2^{e-p}$ uzaktadır; dolayısıyla $w$ noktasının komşuları $w\pm2^{e-p}$ sayılarıdır; ancak $w=2^e$ altında $[2^{e-1},2^e)$ alt oktavı başlar ve aralık yarıya inerek $2^{e-p-1}$ olur. En yakın sayıya yuvarlama, $w+\Delta$ değeri kendi tarafındaki komşu ızgara noktasına kıyasla $w$ sayısına daha yakın olduğu her durumda, yani $|\Delta|$ o boşluğun yarısından kesin küçük olduğunda $w$ döndürür. $\blacksquare$

<!--en:3c50f933-->
$2^e<w<2^{e+1}$ koşulunu sağlayan bir ağırlık üzerindeki $\Delta=-\eta g$ güncellemesi için önerme şöyle okunur:

<!--en:6d4aca2a-->
Kısacası yaklaşık $u|w|$ değerinden küçük her güncelleme kaybolur. :eqref:`eq_mdl-opt-rounding-model` bağıl modeli çarpımları ve bölümleri iyi tanımlar; ancak büyüklükleri çok farklı iki sayıyı topladığımızda bu keskin mutlak eşiği gizler.

<!--en:4cb6d3c5-->
$w=1$ gibi tam ikinin bir kuvveti üzerinde oturan bir ağırlık önermenin istisnai durumuna girer: $1$ altında aralık yarıya indiğinden artışlar $u$ altında kaybolurken (:numref:`sec_numerics` bunu sınar), azalışlar şimdiden $u/2$ altında kaybolur. Bu nedenle bf16 biçiminde $1$ değerine eşit bir ağırlık $2^{-9}\approx0.002$ altındaki her azalışı yok sayar; yani $1$ mertebesinde bir gradyanla $10^{-3}$ öğrenme oranı ağırlığı tamamen donmuş bırakır. Karşılık gelen eşik fp16 biçiminde $2^{-12}\approx2.4\times10^{-4}$ ve fp32 biçiminde $2^{-25}\approx3\times10^{-8}$ düzeyindedir; karma hassasiyetli eğitimin ağırlıkların bir ana kopyasını fp32 biçiminde tutmasının nedeni tam olarak budur. Bu eşiklerin iki yanına düşen adımları sınayalım (bf16 güncellemelerini fp32 içinde hesaplayıp `to_bf16` ile yuvarlayarak):

<!--en:5cdce19b-->
Gerçekten de $10^{-3}$ büyüklüğündeki bir adım bf16 ağırlığını $1$ değerinde çakılı bırakırken, $2\times10^{-3}$ adımı $0.00195$ eşiğini aşar ve $1-2^{-8}=0.99609375$ komşusuna sıçrar. Benzer biçimde fp16, $10^{-4}$ adımını yutar ve $3\times10^{-4}$ adımına $1-2^{-11}\approx0.9995$ komşusuna geçerek yanıt verirken fp32 tam güncellemeyi korur.

<!--en:04cbc3df-->
Gradyanlar ise bunun yerine alt taşma eşiğine çarpar. fp16 biçiminde $6.1\times10^{-5}$ altındaki gradyanlar hassasiyet kaybeder ve $3\times10^{-8}$ altındakiler sıfıra düşerek kaybolur. Geri geçişten önce kaybı sabit bir $S$ çarpanıyla çarpmak her gradyanı $S$ oranında büyüterek normal aralığa geri taşır; sonrasında fp32 içinde $S$ ile bölmek gerçek ölçeği geri yükler (:numref:`subsec_loss_scaling` pratik iş akışını ele alır ve :exref:`ex_mdl-numerical-stability-conditioning-loss-scale-window` numaralı alıştırma $S$ için kabul edilebilir pencereyi belirler).

<!--en:71c6493a-->
*Stokastik yuvarlama* :cite:`Gupta.Agrawal.Gopalakrishnan.ea.2015`, kayıp güncelleme eşiğini farklı bir yoldan ortadan kaldırır. Her zaman en yakın ızgara noktasına yuvarlamak yerine, saklanan değerin beklentisi tam sonuca eşit olacak biçimde seçilen olasılıklarla rastgele yukarı veya aşağı yuvarlar. Böylece en yakına yuvarlama için çok küçük kalan güncellemeler bile beklenti anlamında çok sayıda adım boyunca birikir (:exref:`ex_mdl-numerical-stability-conditioning-stochastic-rounding` numaralı alıştırma).

<!--en:3e18a123-->
## Kararlı Softmax ve Çapraz Entropi

<!--en:bfc0b8aa-->
Softmax, log-sum-exp ve çapraz entropinin üçü de logit değerlerinin üssünü alır; bu yüzden üçü de az önce hesapladığımız taşma ve alt taşma eşikleriyle kafa kafaya çarpışır. Her şeyi somut tutmak için bu alt bölüm boyunca tek bir süregelen örnek taşıyacağız: gerçek etiketi düşük olasılıklı $0$ sınıfı olan $\mathbf z=(0,t)$ logitli iki sınıflı bir sınıflandırıcı. Olasılıkları $\mathrm{softmax}(\mathbf z)=\bigl(1/(1+e^t),\, e^t/(1+e^t)\bigr)$, log-sum-exp değeri $\log(1+e^t)$ ve büyük $t$ için $0$ sınıfına ait çapraz entropi kaybı $\log(1+e^t)\approx t$ olur. Bu çıktıların hiçbiri uç değerde değildir: $t=100$ noktasında bile olasılıklar $3.7\times10^{-44}$ ve $1$, kayıp ise yalnızca $100$ değerindedir.

<!--en:63c7097f-->
### Maksimum Kaydırması

<!--en:04c1aa93-->
$\mathbf z\in\mathbb R^n$ logitleri verildiğinde softmax vektörü şöyle tanımlanır:

<!--en:693f8d27-->
$t=100$ değerinde bu formülü doğrudan hesaplamak fp32 biçiminin $88.72$ taşma tavanını aşan $e^{100}$ sayısını oluşturur. İkinci eleman `inf/inf` (`NaN`) değerine dönüşürken ilki $1/\infty=0$ değerine çöker. Gerçek olasılıkların kendisinin fp32 içine rahatlıkla sığdığına dikkat edin; sığmayan yalnızca aradaki üstel değerdir.

<!--en:a67ec9f0-->
Neyse ki pay ve paydayı aynı pozitif $e^{-c}$ sabitiyle çarpmak oranı hiç değiştirmez; dolayısıyla softmax *kaydırma değişmezdir*:

<!--en:9386abc8-->
Bir logaritma içindeki toplamdan $e^c$ çarpanını dışarı almak, softmax paydasının logaritması olan **log-sum-exp** fonksiyonu $\mathrm{lse}(\mathbf{z}) = \log \sum_j e^{z_j}$ için eşlik eden özdeşliği verir:

<!--en:4722c154-->
Her iki özdeşlik de herhangi bir $c\in\mathbb{R}$ için geçerlidir ve $c=\max_j z_j$ seçmek her iki hesaplamayı da güvenli kılar. Bu durumda kaydırılmış her $z_j-c$ üssü en fazla $0$ olduğundan hiçbir üstel ifade taşamaz. Aynı anda en büyük terim $e^0=1$ değerine eşit olduğundan toplamın $[1,n]$ aralığında kalması garanti edilir ve logaritması alt taşmayla $-\infty$ değerine düşemez. Bunu fp32 biçiminde $(0, 100)$ üzerinde, fp64 biçiminde açılıştaki $(1000, 1001, 1002)$ üzerinde ve her iki sürümün de sonlu kaldığı $(0, 10)$ üzerinde sınayalım: orada bire bir aynı bitleri döndürürler mi?

<!--en:c69f462c-->
$t=100$ değerinde kaydırılmış softmax, gerçek $3.7\times10^{-44}$ değerinin beş anlamlı bit korunarak altnormal ızgaraya yuvarlanmış hali olan $(3.8\times10^{-44}, 1)$ çiftini döndürürken doğrudan formül $0$ ve `NaN` döndürür. Daha yüksek hassasiyete geçmek sorunu çözmez: açılıştaki $(1000, 1001, 1002)$ logitleri fp64 biçiminde bile $e^{1000}$ değerini taşırarak doğrudan formülü üç adet `NaN` çıktısına dönüştürürken kaydırılmış sürüm temiz biçimde $(0.09, 0.24, 0.67)$ döndürür. $t=10$ değerinde ise gerçel sayı özdeşlikleri özdeş yuvarlama sıralarını garanti etmediği için iki formül ya son bite kadar uyuşur ya da son basamakta bir iki birim (*ulp*) ayrılır. Geriye tek bir uç durum kalır: maksimum kaydırması sonlu olmayan logitleri kurtaramaz; tüm satır $-\infty$ ise $c=-\infty$ olur ve $z_j-c$ tanımsız kalır.

<!--en:a4fdf6c5-->
### Log-Sum-Exp İçin Sınırlar

<!--en:dc518a84-->
Log-sum-exp her üstel aile modelinin log-normalleştiricisidir (:numref:`sec_mdl-exponential-family`) ve tek bir çıkarma işlemi farkıyla çapraz entropi kaybıdır. :eqref:`eq_mdl-opt-stable-lse` kaydırması bu değerin en büyük logite ne kadar yakın oturduğunu hemen söyler:

<!--en:54859883-->
**Önerme (log-sum-exp sıkıştırması).** *Her $\mathbf{z} \in \mathbb{R}^n$ için,*

<!--en:02a523bb-->
**İspat.** :eqref:`eq_mdl-opt-stable-lse` içinde $c = \max_j z_j$ seçin. Her $e^{z_j - c}$ üstel terimi $(0, 1]$ aralığında yer alır ve maksimumu veren terim $1$ değerine eşittir; dolayısıyla toplam $[1, n]$ aralığında, logaritması ise $[0, \log n]$ aralığında kalır. $c$ eklemek her iki sınırı da verir. $\blacksquare$

<!--en:28d87fc7-->
Bu nedenle log-sum-exp bir *yumuşak maksimumdur*. İki sınıflı örneğimizde $\mathrm{lse}(0,t)=\log(1+e^t)$ ifadesi $\max(0,t)$ değerinin $\log 2\approx0.69$ yakınlığında kalır; tam farka iki logitin eşitlendiği $t=0$ noktasında ulaşır ve $|t|$ büyüdükçe maksimuma iyice yapışır (:numref:`fig_mdl-opt-softplus-max`).

<!--en:5d4fa22b-->
![Bir yumuşak maksimum olarak log-sum-exp: $\mathrm{lse}(0,t)=\log(1+e^t)$, $n=2$ için sıkıştırma sınırıyla eşleşecek biçimde $\max(0,t)$ değerinin $\log 2$ yakınlığında kalır. Fark iki logitin eşitlendiği $t=0$ noktasında zirve yapar ve $|t|$ büyüdükçe kaybolur.](../img/mdl-opt-softplus-max.svg)

<!--en:3a908ff0-->
Üstelik gradyanı doğrudan softmax fonksiyonunun kendisidir: $\partial\,\mathrm{lse}(\mathbf z)/\partial z_i=e^{z_i}/\sum_j e^{z_j}=\mathrm{softmax}(\mathbf z)_i$. $y$ etiketi için çapraz entropinin logitlere göre gradyanının $\mathrm{softmax}(\mathbf z)-\mathbf e_y$ biçimine sadeleşmesinin nedeni budur; ayrıca :numref:`sec_mdl-convexity` log-sum-exp fonksiyonunun dışbükey olduğunu da gösterir.

<!--en:8a0f0472-->
Kaydırılmış logitten kaydırılmış log-sum-exp değerini çıkarmak, olasılıkların kendisini hiç oluşturmadan doğrudan log-olasılıkları hesaplayan **log-softmax** fonksiyonunu verir:

<!--en:6ec1c224-->
Nihai sonucun üssünü hiçbir zaman almadığımız için çok küçük bir olasılık logaritması alınmadan önce alt taşmayla sıfıra düşemez. :eqref:`eq_mdl-opt-log-softmax` içindeki incelikli bir ayrıntıya dikkat edin: cebirsel olarak eşdeğer olan $z_i-\mathrm{lse}(\mathbf z)$ biçimi kayan nokta aritmetiğinde belirgin biçimde daha kötüdür; çünkü önce büyük $\mathrm{lse}=c+\log\sum_j e^{z_j-c}$ sayısını oluşturur ve ardından bunu büyük $z_i$ sayısından çıkarır. Bu parantezleme ne kadar fark yaratır? fp32 biçiminde $(1000, 1001, 1002)$ logitleri üzerinde iki biçimi karşılaştıralım:

<!--en:092b2f36-->
Doğrudan hesaplama taşarak `inf` verir; nitekim $1000>709.78$ olduğundan fp64 biçiminde bile taşardı ve açılışta `inf/inf` oranını üç adet `NaN` çıktısına dönüştüren şey tam olarak buydu. Kaydırılmış $\mathrm{lse}=1002.4076$ değeri $[1002, 1002+\log 3]$ sıkıştırma aralığının içine rahatça oturur. Daha ilginci iki log-softmax biçimi birbiriyle uyuşmaz: $z_i-\mathrm{lse}$ değerlerinin üssünü almak toplamı $1.0000132$ eden olasılıklar verirken :eqref:`eq_mdl-opt-log-softmax` toplamı $1.0000000$ verir.

<!--en:4f332160-->
$z_i-\mathrm{lse}$ neden doğruluk kaybetti? Şaşırtıcı biçimde çıkarma işleminin kendisi hiçbir hata yapmadı. İki kayan nokta sayısı birbirinin iki katı aralığında kaldığı her durumda farkları tam olarak temsil edilebilir; çünkü her ikisi de küçük sayının ızgara aralığının tam katıdır ve farkları ek bit gerektirmez (Sterbenz lemması, :exref:`ex_mdl-numerical-stability-conditioning-exact-subtraction` numaralı alıştırma).

<!--en:08da1cd3-->
Hata daha önce, $\mathrm{lse}$ saklandığı sırada içeri sızdı. $1002$ yakınında fp32 sayıları birbirinden $2^{-14}\approx6.1\times10^{-5}$ uzaktadır; bu yüzden gerçek $1002.4076060$ değeri $1.32\times10^{-5}$ kadar aşağı yuvarlanır. Dolayısıyla $z_i-\mathrm{lse}$ olarak hesaplanan her log-olasılık $1.32\times10^{-5}$ kadar fazla büyük çıkar, elde edilen her olasılık $e^{1.32\times10^{-5}}$ çarpanıyla şişer ve toplamları $1$ değerini $1.32\times10^{-5}$ kadar aşar. Bir üsteki mutlak hata üs alma sonrasında aynı büyüklükte bağıl hataya dönüşür ve çıkarma işlemi yalnızca girdisinde halihazırda bekleyen hatayı açığa çıkarır; bu, :numref:`subsec_mdl-catastrophic-cancellation` alt bölümünün ana temasıdır.

<!--en:e14528f0-->
### Logitlerden Çapraz Entropi

<!--en:e26906d7-->
$y$ etiketi için çapraz entropi kaybı yalnızca negatif log-softmax olduğundan :eqref:`eq_mdl-opt-log-softmax` bunu doğrudan logitlerden verir:

<!--en:8478d5c1-->
Kaybı bu yolla hesaplamak hiç olasılık oluşturmadan bir kararlı log-sum-exp ve bir çıkarma gerektirir. Süregelen örneğimizde $0$ sınıfı için kayıp $\mathrm{lse}(0,t)-0=\log(1+e^t)$ değeridir. Bunun yerine önce olasılıkları hesaplarsak gerçek sınıf olasılığı olan $e^{-t}/(1+e^{-t})\approx e^{-t}$, $t>87.3$ olduğunda fp32 normal aralığının altına düşer ve $t=104$ yakınında tamamen sıfıra alt taşma yaparak negatif logaritmasını $\infty$ değerine gönderir. Bu uçurumun iki yanındaki $t=103$ ve $104$ değerleriyle kütüphanenin yerleşik fonksiyonlarını kullanarak iki yolu karşılaştıralım:

<!--en:9cc2a2e6-->
Doğrudan logitlerden hesaplandığında kayıp her satırda $t$ değerine eşittir ve olasılık yolu $t=20$ ile $60$ değerlerinde bununla eşleşir. Ancak $t=103$ değerinde $e^{-103}$ olasılığı altnormal aralığa düşer ve bundan sonra ne olacağı kütüphanenin altnormal sayıları nasıl işlediğine bağlıdır.

<!--en:c4ef2297-->
MXNet üstel fonksiyonu altnormal sonuçları $0$ değerine çeker; dolayısıyla olasılık $0$ olur ve kayıp $104$ yanında daha $t=103$ değerinde bile `inf` düzeyine sıçrar.

<!--en:9e2a6759-->
PyTorch altnormal sayıları korur: $e^{-103}\approx1.32\times2^{-149}$ değeri en küçük fp32 altnormal sayısı olan $2^{-149}$ değerine yuvarlanır. Yalnızca tek bir anlamlı bit hayatta kaldığından kayıp hiçbir uyarı vermeden ilk ondalık basamakta hatalı biçimde $149\log 2=103.2789$ okunur. $t=104$ noktasında $e^{-104}<2^{-150}$ değeri $0$ noktasına yuvarlanır ve kayıp `inf` olur.

<!--en:4767a835-->
TensorFlow softmax fonksiyonu altnormal değerleri sıfıra çekerek hem $t=103$ hem de $104$ değerlerinde `inf` üretir. En sağdaki sütun ise Keras'ın aynı hatayı bildirmek yerine maskelediğini gösterir: `from_logits=False` seçildiğinde logaritma almadan önce olasılıkları $[10^{-7}, 1-10^{-7}]$ aralığına kırpar ve yaklaşık $16$ üzerindeki her $t$ için $16.1181=-\log 10^{-7}$ döndürür; bu, modelin logitlerini yok sayan düz bir kayıp ve dolayısıyla sıfır gradyan demektir.

<!--en:dccb67c2-->
XLA derlenmiş işlemleri altnormal sayılar sıfıra çekilmiş biçimde çalıştırır; bu yüzden olasılık $0$ olur ve kayıp hem $t=103$ hem de $104$ değerlerinde `inf` düzeyine sıçrar.

<!--en:11607b72-->
Pratik çıkarım basittir: gerçekten bir olasılığa ihtiyaç duyana dek kayıpları, olabilirlikleri ve sonsal dağılımları log uzayında tutun. :numref:`subsec_softmax-implementation-revisited` içindeki birleşik kayıp bu nedenle :eqref:`eq_mdl-opt-ce-from-logits` formülünü gerçekleştirir, :numref:`sec_mdl-information_theory` çapraz entropinin neyi ölçtüğünü yorumlar ve :numref:`sec_mdl-naive_bayes` aynı alt taşmadan kaçınmak için piksel başına yüzlerce log-olasılığı toplar.

<!--en:6ec8ec1c-->
## Yıkıcı Sadeleşme

<!--en:40cd247f-->
### Fonksiyonun Koşul Sayısı

<!--en:773db722-->
fp32 biçiminde $x=10^{-8}$ noktasında $\log(1+x)$ hesaplamak %100 bağıl hatayla $0$ döndürürken `log1p` kütüphane fonksiyonu $10^{-8}$ döndürür. $x=0$ yakınında $\log(1+x)$ doğası gereği hesaplanması zor bir problem midir, yoksa suçlu formül müdür? Bu tür soruları sistematik biçimde yanıtlamak için herhangi bir özel algoritmadan bağımsız olarak bir fonksiyonun girdisindeki hataları ne kadar güçlü büyüttüğünü ölçen bir büyüklüğe ihtiyacımız vardır.

<!--en:64352b8f-->
Türevlenebilir bir $f$ fonksiyonunun $f(x)\ne0$ olan bir $x$ noktasındaki **bağıl koşul sayısı**, $x$ üzerindeki küçük bir bağıl bozulmanın $f(x)$ çıktısında hangi çarpanla bir bağıl bozulmaya dönüştüğüdür. $x$ değerini $x(1+\delta)$ olarak bozmak çıktıyı birinci mertebede $f(x(1+\delta))\approx f(x)+xf'(x)\,\delta$ değerine taşır. Değişimi $f(x)$ ile bölmek büyütme çarpanını verir:

<!--en:51306372-->
Örneğin üstel fonksiyon için $\kappa_f(x)=|x|$ geçerlidir: $x=88$ noktasında bir birim yuvarlama hatası büyüklüğündeki girdi hatası çıktıda $88$ birime çıkar. Az önce log-softmax hücresinde bir üsteki mutlak hatanın olasılıkta aynı büyüklükte bir bağıl hataya dönüştüğünü gördüğümüz tam mekanizma budur. $\kappa_f$ sayısının tam matematiksel fonksiyonun birinci mertebe bir özelliği olduğuna dikkat edin. $f$ değerinin nasıl hesaplandığı hakkında hiçbir şey söylemez ve bağıl hata orada tanımsız olduğu için $f(x)=0$ olan noktalarda geçersiz kalır.

<!--en:eb7dcffa-->
Çıkarma işlemi iki girdi alır ve aynı birinci mertebe akıl yürütme her ikisine de uygulanır. $\hat a=a(1+\delta_a)$ ve $\hat b=b(1+\delta_b)$ sayılarının $|\delta_a|,|\delta_b|\le u$ bağıl hatalarını taşıdığını ve çıkarma işleminin kendisinin tam olduğunu varsayalım. Bu durumda $\hat a-\hat b=(a-b)+(a\delta_a-b\delta_b)$ olur ve üçgen eşitsizliği farkın bağıl hatasını şöyle sınırlar:

<!--en:5a88b0b9-->
$(|a|+|b|)/|a-b|$ çarpanı çıkarma işleminin koşul sayısıdır ve $a\approx b$ olduğunda patlar. Halihazırda yuvarlama hataları taşıyan birbirine çok yakın iki sayıyı çıkarmaya **yıkıcı sadeleşme** denir: doğru olan baştaki basamaklar birbirini götürür ve sondaki basamaklardaki gürültüyü yanıtın en başındaki basamaklara terfi ettirir. Başvuru amacıyla aşağıdaki tablo yaygın birkaç problemin koşul sayılarını bir araya getirir:

<!--en:5f99fd35-->
| Problem | $\kappa_f$ | Rejim |

<!--en:1b0faddd-->
| $a-b$ | $(\lvert a\rvert+\lvert b\rvert)/\lvert a-b\rvert$ | $a\approx b$ iken büyük |

<!--en:59aef46c-->
| $\log(1+x)$ | $x/((1+x)\log(1+x))$ | $x=10^{-8}$ için $1.000$, $x=0.5$ için $0.82$ |

<!--en:450096ac-->
| $e^x$ | $\lvert x\rvert$ | büyük $\lvert x\rvert$ için büyük |

<!--en:5e63c704-->
| $1-\cos x$ | $x\sin x/(1-\cos x)$ | $x\to0$ iken $2$ değerine yakınsar |

<!--en:649d0cbe-->
| $\sqrt x$ | $1/2$ | her zaman |

<!--en:3615bfdb-->
| ortalaması $m$, yayılımı $s$ olan verilerin varyansı | en fazla $2(1+\lvert m\rvert/s)$ | aşağıda türetilir |

<!--en:fca99b2d-->
İkinci satır açılış sorumuzu yanıta kavuşturur: $x=0$ yakınında $\log(1+x)$ tamamen iyi koşulludur ($\kappa_f\approx 1$). Saf `log(1 + x)` algoritması kötü koşullu bir ara adımdan dolandığı için başarısız olur. Önce $y=1+x$ toplamını oluşturur ve ardından logaritmanın $\kappa_{\log}(y)=1/|\log y|\approx 1/x=10^8$ koşul sayısına sahip olduğu $y\approx 1$ noktasında $\log y$ değerini hesaplar. $1+x$ toplamını yuvarlamak $y$ içinde $u$ mertebesinde bir bağıl hata yaratır ve $\log$ fonksiyonu bunu $10^8$ kat büyütür; bu da fp32 biçiminde %100'den fazla hata demektir. Buna karşılık `log1p`, $1+x$ toplamının yuvarlama hatası sonuca hiç girmeyecek biçimde yazılır; çok küçük $x$ değerleri için doğrudan $x$ döndürür.

<!--en:acca7b6a-->
Bu gözlem bize tüm bölümün düzenleyici ilkesini verir: *kararsız bir algoritma, iyi koşullu bir problemi kötü koşullu bir ara adımdan geçirir.* $\kappa_f$ küçük olduğu halde hesaplanan yanıt kötüyse kabahat algoritmadadır ve algoritmayı yeniden yazmamız gerekir. $\kappa_f$ değerinin kendisi büyük olduğunda ise hiçbir algoritma yanıtı kurtaramaz; bunun yerine problemi değiştirmemiz gerekir ve bu da :numref:`subsec_mdl-conditioning-revisited` konusudur.

<!--en:ab05494f-->
### Birbirine Çok Yakın Sayıların Çıkarılması

<!--en:e7a6f330-->
Bunu kod üzerinde sınayalım. Aşağıdaki hücre $\log(1+x)$ deneyini tekrarlar ve ardından ilk yedi ondalık basamağı aynı olan, gerçek farkları $3.0\times10^{-7}$ değerindeki iki fp32 sayısını, yani $1.0002344$ ile $1.0002341$ sayılarını birbirinden çıkarır:

<!--en:726a9abc-->
$1$ ile $2$ arasında her fp32 farkı $\varepsilon_{\mathrm{mach}}=1.19\times10^{-7}$ değerinin bir tam sayı katıdır ve gerçek $3.0\times10^{-7}$ farkı bu ızgara üzerine düşmez. Çıkarma işlemi iki ulp, yani $2.38\times10^{-7}$ (%20 küçük) döndürdü, ancak yine kendisi hiçbir hata yapmadı. Girdiler $1.0002343655$ ve $1.0002341270$ olarak saklanmıştı ve hücrenin yazdırdığı değer bunların tam farkıdır; hata daha baştan saklanan girdilerin içine işlemişti. Burada :eqref:`eq_mdl-opt-cancellation-factor` sadeleşme çarpanı $2.0005/(3\times10^{-7})\approx7\times10^6$ düzeyindedir. $u\approx6\times10^{-8}$ ile çarpıldığında $0.4$ düzeyine kadar bağıl hataya izin verir ve gözlemlenen $0.2$ hatası tam bu sınırın içine düşer.

<!--en:d3db0741-->
Aynı sadeleşme $0$ yakınında $\log(1+x)$ ve $e^x-1$ ifadelerinde (`log1p` ve `expm1` bundan kaçınır), $0$ yakınında $1-\cos x$ ifadesinde ($2\sin^2(x/2)$ olarak yeniden yazılır) ve $b^2\gg 4|ac|$ iken ikinci dereceden denklem kök formülünde (:exref:`ex_mdl-numerical-stability-conditioning-blame` numaralı alıştırma) ortaya çıkar. Bu durumların her birinde cebirsel bir yeniden yazım sorunlu çıkarmayı ortadan kaldırır.

<!--en:6f93aff2-->
Sonlu farklar, çıkarmayı ortadan kaldıramadığımız ve bir uzlaşmaya razı olmak zorunda kaldığımız tek yerdir. Sayısal bir gradyan denetimi otomatik türev almayı $(f(x+h)-f(x))/h$ ileri farkıyla karşılaştırır. $h$ adımını ne kadar küçük seçmeliyiz? Taylor teoremine göre matematiksel kesme hatası yaklaşık $\tfrac h2|f''(x)|$ kadardır ve $h\to 0$ iken küçülür. Bu sırada her fonksiyon hesabı kabaca $u|f(x)|$ büyüklüğünde bir yuvarlama hatası taşır ve farklarını $h$ ile bölmek bu hatayı yaklaşık $2u|f(x)|/h$ düzeyine büyütür; bu terim ise $h\to 0$ iken patlar. Toplam hata iki terimin dengelendiği şu noktada minimize edilir:

<!--en:27c8e225-->
Optimal hata $\sqrt{u}$ ile ölçeklendiğinden mümkün olan en iyi ileri fark, biçimin basamaklarının yalnızca yaklaşık yarısını korur. $x=1$ noktasında $f=\sin$ için bu formül fp64 biçiminde $h^\star\approx2\times10^{-8}$ (hata $1.8\times10^{-8}$) ve fp32 biçiminde $h^\star\approx5\times10^{-4}$ öngörür. Ödünleşimi doğrudan görmek için her iki biçimde $h$ adımını $10^{-2}$ değerinden $10^{-12}$ değerine kadar tarayalım:

<!--en:9c48668a-->
fp64 biçiminde hata, kesme hatasının baskın olduğu $h=10^{-2}$ noktasındaki $4\times10^{-3}$ düzeyinden $h=10^{-8}$ yakınında yaklaşık $10^{-8}$ düzeyine kadar $h$ ile doğrusal düşer (tek bir $h$ değerindeki tam hata yuvarlama gürültüsüyle dalgalanır) ve ardından sadeleşme kontrolü ele aldıkça $h=10^{-12}$ noktasında yeniden $4\times10^{-5}$ düzeyine tırmanır. fp32 biçiminde $h=10^{-3}$ ile $10^{-4}$ arasındaki en uygun bölge yalnızca yaklaşık üç doğru basamak bırakır; $h=10^{-8}$ ve altından itibaren $1+h$ doğrudan $1$ değerine yuvarlanır, fark bölümünü $0$ yapar ve hatayı türevin tamamına, yani $\cos 1=0.54$ değerine eşitler. Sayısal gradyan denetimlerinin her zaman fp64 biçiminde çalıştırılması gerekmesinin nedeni budur.

<!--en:9ba266c6-->
Daha yüksek hassasiyete geçmenin sadeleşmeyi hiçbir zaman iyileştirmediğine, yalnızca başarısızlığı daha küçük girdilere ötelediğine de dikkat edin. Önceki `log1p` hücresinin son satırı, fp32 biçiminin $10^{-8}$ noktasında yaptığı gibi fp64 biçiminde de `log(1 + 1e-20)` çağrısının $0$ döndürdüğünü, buna karşılık `log1p` fonksiyonunun her ikisinde de doğru kaldığını göstermişti. İfadeyi yeniden formüle etmek kötü koşullu adımın kendisini ortadan kaldırır :cite:`Higham.2002`.

<!--en:470e738f-->
### Tek Geçişli Varyans

<!--en:c4da07cc-->
Yıkıcı sadeleşme son derece masum görünen formüllerin içinde de gizlenir. Örneklem varyansı hesaplamak bunun klasik örneğidir ve normalleştirme katmanları ile veri ön işleme hatlarının sürekli varyans hesapladığı derin öğrenmede doğrudan önem taşır.

<!--en:a2ca96f6-->
Ortalaması $m$ ve standart sapması $s$ olan $x_1,\ldots,x_N$ verileri için ders kitaplarındaki

<!--en:fa423436-->
özdeşliği bizi yalnızca $x_i$ ve $x_i^2$ toplamlarını biriktirerek varyansı tek geçişte hesaplamaya özendirir. Tam aritmetikte bu özdeşlik kusursuzdur; kayan nokta aritmetiğinde ise bir tuzaktır. $s\ll|m|$ olduğunda sağdaki iki terim de $m^2$ yakınında otururken farkları $s^2$ olur; dolayısıyla :eqref:`eq_mdl-opt-cancellation-factor` sadeleşme çarpanı yaklaşık $2m^2/s^2$ düzeyindedir. $m=10^9$ ve $s=1$ için bu çarpan $2\times10^{18}$ değerine ulaşır; bu, fp64 biçiminin soğurabileceği $10^{16}$ sınırından iki büyüklük mertebesi daha büyüktür.

<!--en:3813abd9-->
Bu kaybın ne kadarını bizzat problemin kendisi dayatır? Varyansın koşul sayısını denetleyelim. Her $x_i$ girdisini $|\delta_i|\le u$ sağlayan bir $\delta_i$ bağıl hatasıyla bozarak $x_i$ yerine $x_i+x_i\delta_i$ koyalım. $m$ üzerinde tetiklenen değişim $\sum_i(x_i-m)=0$ toplamıyla çarpıldığı için varyansın $x_i$ değişkenine göre türevi $\tfrac2N(x_i-m)$ olur. $x_i=(x_i-m)+m$ yazıldığında varyanstaki birinci mertebe değişim şu biçimi alır:

<!--en:1bdba575-->
İlk toplamın büyüklüğü en fazla $2s^2 u$ kadardır. Cauchy–Schwarz eşitsizliği gereğince ikinci toplamın büyüklüğü en fazla $2|m|u\cdot\frac1N\sum_i|x_i-m|\le 2|m|s\,u$ olur. $s^2$ ile bölmek varyansın bağıl koşul sayısının en fazla $2(1+|m|/s)\approx 2|m|/s$, yani burada yaklaşık $2\times10^9$ olduğunu gösterir ($\delta_i=u\,\mathrm{sign}(x_i-m)$ seçmek Gauss verileri için $1.6\,|m|/s$ verir). Dolayısıyla problemin kendisi yalnızca $2\times10^9 u\approx 2\times10^{-7}$ büyüklüğünde bir hataya izin verir ve yaklaşık yedi doğru basamağı korur. Buna karşılık saf tek geçişli formül $(m/s)^2 u$ mertebesinde bir hataya uğrar: tıpkı :numref:`subsec_mdl-conditioning-revisited` içinde normal denklemlerin bir matrisin koşul sayısının karesini alması gibi bu formül de koşul sayısının *karesini alır*.

<!--en:4b4b5842-->
Kararlı bir tek geçişli algoritma tüm sapmaları $m^2$ yerine $s$ ölçeğinde tutar. :citet:`Welford.1962` akan bir $m_k$ ortalaması ile *merkezlenmiş* karelerin akan toplamı olan $M_k = \sum_{i \le k} (x_i - m_k)^2$ büyüklüğünü tutar ve her yeni örneğin bir önceki ortalamadan olan $d_k=x_k-m_{k-1}$ sapmasını kullanarak ikisini birlikte günceller:

<!--en:5d9cb0a3-->
$M_k$ güncellemesindeki bakışımsızlığa dikkat edin: *eski* ortalamadan olan sapmayı *yeni* ortalamadan olan sapmayla çarpar. Özyinelemeyi tam yapan şey tam olarak bu bakışımsızlıktır:

<!--en:61e61a8c-->
**Önerme (Welford özyinelemesi).** *$m_0 = M_0 = 0$ başlangıcıyla :eqref:`eq_mdl-opt-welford` özyinelemeleri her $k \ge 1$ için tam aritmetikte şu özdeşlikleri sağlar:*

<!--en:1bb85142-->
**İspat.** $k\, m_k = (k-1)\, m_{k-1} + x_k$ ortalama özdeşliği ilk özyinelemeden hemen çıkar. $M_k$ için $k$ üzerinden tümevarım uygulayalım. $m_k - m_{k-1} = d_k/k$ ve $x_k - m_k = d_k\,(k-1)/k$ bağıntılarını kullanarak $k$. terimi ayıralım ve ilk $k-1$ terimi $m_{k-1}$ etrafında yeniden merkezleyelim:

<!--en:8b2bcf95-->
$\sum_{i \le k-1} (x_i - m_{k-1}) = 0$ olduğundan çapraz terim sıfırlanır ve tümevarım hipotezi ilk toplamı $M_{k-1}$ olarak belirler. Kalan iki terimi birleştirmek $\frac{k-1}{k}\,d_k^2 = d_k \cdot d_k\frac{k-1}{k} = d_k(x_k - m_k)$ sonucunu verir; bu da tam olarak özyinelemenin eklediği terimdir. $\blacksquare$

<!--en:d784671e-->
Welford özyinelemesinin kayan nokta aritmetiğinde de doğruluğunu koruduğunu kanıtlamak daha zor olan adımdır ve burada yalnızca sezgisel fikri özetliyoruz (tam analiz için :citet:`Higham.2002` kaynağına bakınız). İlk bakışta $x_k$ ve $m_{k-1}$ değerlerinin ikisi de $10^9$ yakınında oturduğu için Welford güncellemesi yine büyük sayıları çıkarıyor gibi görünür. Ancak Sterbenz lemması gereğince bu çıkarma tamdır ve $x_k$ tam girdi verisi olduğundan $d_k$ içindeki tek hata akan ortalamadan, yani $10^5$ adım boyunca $|m|$ ölçeğinde en fazla birkaç düzine ulp düzeyinden gelir. Bu nedenle $M_k$ içine eklenen her büyüklük $s$ ölçeğinde bir sapmadır ve güncellemelerdeki yuvarlama hataları $m^2$ yerine $s^2$ değerine göre bağıl olarak girer. Ortalamadaki sabit bir $\varepsilon$ kayması bile, birinci mertebe terim $\sum_i(x_i-m)=0$ ile çarpıldığı için merkezlenmiş kareler toplamını yalnızca $N\varepsilon^2$ kadar kaydırır. Uygulamada Welford hatası problemin kendi duyarlılığı olan $u|m|/s\approx 1.1\times10^{-7}$ ile eşleşirken, saf tek geçişli formül $(m/s)^2 u\approx 100$ büyüklüğünde bir hataya uğrar.

<!--en:9e758a61-->
Ortalaması $10^9$ ve varyansı $1$ olan $10^5$ adet fp64 örneği üzerinde üç yöntemin tamamını, yani saf tek geçişli yöntemi, Welford yöntemini ve iki geçişli referansı karşılaştıralım:

<!--en:fbc5c2b1-->
Saf tek geçişli tahmin gerçek $1$ varyansının yakınından bile geçmeyen, $128$ sayısının tam bir katı (tipik olarak $0$, $\pm128$ veya $\pm256$) olarak çıkar ve sık sık negatif değer alır. Neden $128$? Hem $\frac1N\sum x_i^2$ hem de $m^2$ değerleri komşu fp64 sayılarının birbirinden $2^{59-52}=128$ uzakta olduğu $[2^{59}, 2^{60})$ aralığında yer alır; dolayısıyla farkları yalnızca $128$ sayısının bir tam katı olabilir: bu, öngördüğümüz yaklaşık $100$ hatasının ızgaraya nicemlenmiş halidir. Öte yandan Welford özyinelemesi iki geçişli referansla en az yedi basamakta, hatta zıt işaretli yuvarlama hataları toplam boyunca kısmen birbirini götürdüğü için çoğu zaman sekiz ya da dokuz basamakta uyuşur.

<!--en:f6f531f6-->
Bir veri kümesi üzerinde akan istatistikler hesaplamak gibi varyansın tek geçişte biriktirildiği her durumda aynı dikkat geçerlidir. (Yığın normalleştirmesinin çıkarım için tuttuğu akan momentler üstel hareketli ortalamalardır, bkz. :numref:`sec_batch_norm`; bunlar büyük akan toplamları birbirinden çıkarmaz.)

<!--en:3442b58e-->
### Toplama Sırası

<!--en:235baa6a-->
Hem saf varyans hem de iki geçişli referans $10^5$ sayıyı toplar ve kayan nokta aritmetiğinde toplama sırası önem taşır. Her toplama bir $(1+\delta_k)$ çarpanı katar; dolayısıyla yalın soldan sağa toplamada ilk terim $n-1$ yuvarlamanın tamamından geçer. $u$ cinsinden birinci mertebede soldan sağa bir toplam şu sınırı sağlar:

<!--en:0f7b4446-->
Erken terimler sonraki her toplamanın yuvarlama hatasını biriktirdiğinden en kötü durum hatası $n$ ile doğrusal büyür. *İkili* toplama dizinin iki yarısını özyinelemeli biçimde toplayarak bundan kaçınır; böylece her terim yalnızca $\log_2 n$ toplamadan geçer ve sınır $u\log_2 n\sum_i|x_i|$ değerine küçülür; NumPy içindeki `sum` fonksiyonu bu fikrin bloklu bir sürümünü kullanır. Kahan telafili toplaması bir adım daha ileri giderek her toplamanın yuvarlama hatasını akan bir düzeltme değişkeninde taşır ve $n$ sayısından bağımsız bir hata sınırına ulaşır (:exref:`ex_mdl-numerical-stability-conditioning-summation-error-growth` numaralı alıştırma). Saklanan değeri $0.100000001490\ldots$ olan fp32 biçimindeki $0.1$ sayısının $10^7$ kopyasını hem soldan sağa hem de ikili diziyi sıfırlarla $2^{24}$ elemana doldurup komşu çiftleri tekrar tekrar toplayarak ikili biçimde toplayalım:

<!--en:fb42a8b3-->
Soldan sağa toplam $1{,}087{,}937$ değerinde sonlanır; $(n-1)u\sum_i|x_i|\approx6\times10^5$ sınırının içinde kalsa da neredeyse %9 fazla yüksektir. İkili toplama ise tam toplama $0.015$ yakınlıkta ve kendi $u\log_2 n\sum_i|x_i|\approx1.4$ sınırının rahatça içinde kalarak $1{,}000{,}000$ sonucuna iner.

<!--en:5daecbfb-->
Soldan sağa sapmanın arkasındaki suçlu, küçük ağırlık güncellemelerini silen aynı ızgara etkisidir: eklenen her terim o anki akan toplamın ızgara aralığına yuvarlanır. Toplam $2^{19}=524{,}288$ eşiğini aştığında fp32 sayıları birbirinden $1/16$ uzakta oturur; dolayısıyla $0.1$ sayısı $1.6$ boşluğa karşılık gelir ve her toplama iki boşluğa, yani %25 fazla büyük olan $0.125$ değerine yukarı yuvarlanır. $2^{20}$ üzerinde aralık ikiye katlanarak $1/8$ olur ve eklenen her terim yine $0.125$ değerine yuvarlanır; daha önce $2^{17}$ ile $2^{19}$ arasında ise aşağı, $0.09375$ değerine yuvarlanıyordu. Kayan nokta toplaması birleşme özelliğine sahip olmadığından GPU iş parçacıkları üzerindeki paralel bir indirgeme bir aygıttan veya çalıştırmadan diğerine bire bir aynı bitleri üretmek zorunda değildir. Neyse ki Welford özyinelemesi ikili indirgemeyi de destekler: :exref:`ex_mdl-numerical-stability-conditioning-pairwise-merge` numaralı alıştırmadaki birleştirme kuralı iki kısmi toplamın istatistiklerini birleştirir ve dağıtık eğitimde akan momentler aygıtlar arasında tam olarak bu yolla birleştirilir.

<!--en:38d6e966-->
## Koşulluluk

<!--en:032fc82d-->
Bir matrisin koşul sayısı ve ridge regresyonunun süzgeç çarpanları :numref:`sec_mdl-svd-low-rank` içinde geliştirilir. Burada yeni olan kavramlar ileri ve geri hata, geri hatayı ölçen kapalı bir formül ve normal denklemlerin basamak cinsinden ödediği bedeldir.

<!--en:a4111e72-->
### Neredeyse Paralel İki Doğru

<!--en:cd772604-->
Şimdiye kadar bir hesaplamanın yanıtı tek bir sayıydı. Doğrusal bir sistem için yanıt bir vektördür ve :numref:`subsec_mdl-condition-number`, aşağıdaki sistem üzerinde

<!--en:b664cc5e-->
böyle bir yanıtın ne kadar kırılgan olabileceğini göstermişti. Çözüm $(1,1)$ noktasıdır ve ikinci sağ tarafı $10^{-4}$ kadar artırmak (veride $3.5\times10^{-5}$ büyüklüğünde bağıl bir değişim) çözümü $(0,2)$ noktasına taşır. Her denklem düzlemde bir doğrudur ve çözüm bu doğruların kesiştiği yerdir. Bu iki doğrunun eğimleri $-1$ ve $-0.9999$ olup birbirleriyle $0.003^\circ$ açıyla kesişirler; dolayısıyla birini çok az kaydırmak, kesişim noktasını diğer doğru boyunca uzağa sürükler (:numref:`fig_mdl-opt-two-lines`).

<!--en:f1cc3981-->
![Doğruları neredeyse paralel olduğunda doğrusal bir sistem duyarlı hale gelir. (a) Birbirine dik iki doğru $(1,1)$ noktasında kesişir; ikincisini $0.1$ kaydırmak kesişim noktasını %5 hareket ettirir: büyütme çarpanı $1$, $\kappa=1$. (b) $x_1+x_2=2$ ve $x_1+1.1x_2=2.1$ doğruları da $(1,1)$ noktasında kesişir, ancak aynı kaydırma kesişimi $(0,2)$ noktasına taşır; yani $\mathbf{b}$ vektöründeki %3.4'lük bir değişim %100'lük bir değişime yol açar: büyütme çarpanı $29$ olup $\kappa\approx42$ ile üstten sınırlıdır. Metindeki $1.1$ yerine $1.0001$ kullanan sistem, $0.003^\circ$ açıda ve $\kappa\approx4\times10^4$ değerinde aynı geometriye sahiptir.](../img/mdl-opt-two-lines.svg)

<!--en:f1eb4ff3-->
Aynı sayıları bir de ters yönden okuyalım. Bir çözücünün özgün sistem için $\hat{\mathbf x}=(0,2)$ döndürdüğünü varsayalım. Gerçek çözüme olan uzaklığı, yani **ileri hatası** %100'dür. Oysa $(0,2)$, yakın bir problemin ($b_2$ bileşeninin $10^{-4}$ kadar değiştirildiği sistemin) tam çözümüdür. Verideki bu tür en küçük değişime **geri hata** denir. Çok küçük geri hataya sahip bir çözücü yakın bir problemi tam olarak çözer, ama yine de aranan yanıttan çok uzakta kalabilir.

<!--en:80af0f46-->
Ne kadar uzakta kalınabileceği çözücünün değil, problemin bir özelliğidir. Bu, :numref:`subsec_mdl-relative-condition-number` içindeki koşul sayısının bu kez $\mathbf b\mapsto\mathbf A^{-1}\mathbf b$ fonksiyonu için karşılığıdır: tüm sağ taraflar ve tüm değişim yönleri üzerinden alındığında, girdideki bağıl bir değişimin çıktıdaki bağıl değişime dönüşürken çarpılabileceği en büyük katsayıdır. Tekil değerleri $\sigma_1\ge\cdots\ge\sigma_d>0$ olan bir matris için bu katsayı $\kappa(\mathbf A)=\sigma_1/\sigma_d$ değeridir (:numref:`subsec_mdl-condition-number`) ve iki doğru sistemi için yaklaşık $4\times10^4$ düzeyindedir. $(0,10^{-4})$ kaydırması en çok büyütülen yönde olmadığı için bunun $2.8\times10^4$ kadarına ulaşır.

<!--en:87a0dc96-->
### Geri ve İleri Hata

<!--en:eccc0dbf-->
Bir $\mathbf A\mathbf x=\mathbf b$ doğrusal sistemi ve hesaplanan $\hat{\mathbf x}$ çözümü için ileri hata $\|\hat{\mathbf x}-\mathbf x\|/\|\mathbf x\|$ oranıdır; geri hata ise $\hat{\mathbf x}$ vektörünü tam çözüm kılan en küçük veri değişiminin büyüklüğüdür. Bir algoritmanın geri hatası $u$ mertebesindeyse, yani verilen problemden yaklaşık tek bir veri yuvarlaması kadar ayrılan bir problemin tam yanıtını döndürüyorsa bu algoritma **geriye doğru kararlıdır** (backward stable). SVD ve QR ayrışımı geriye doğru kararlıdır; `np.linalg.solve` fonksiyonunun kullandığı pivotlamalı LU ayrışımı da uygulamada geriye doğru kararlıdır. Tek geçişli varyans hesabı ise geriye doğru kararlı değildir: herhangi bir veri kümesinin varyansı negatif olamaz, dolayısıyla negatif bir çıktı hiçbir veri kümesinin tam varyansı değildir.

<!--en:cc361c56-->
Tanım, verideki tüm olası değişimler üzerinden bir minimizasyon gerektirir. Neyse ki matristeki değişimler için doğrudan artıktan hesaplanabilen kapalı bir ifadesi vardır.

<!--en:ff31aac7-->
**Önerme (artıktan geri hata).** *$\hat{\mathbf x}\ne\mathbf 0$ ve $\mathbf r=\mathbf b-\mathbf A\hat{\mathbf x}$ olsun. $(\mathbf A+\Delta\mathbf A)\hat{\mathbf x}=\mathbf b$ koşulunu sağlayan en küçük $\|\Delta\mathbf A\|_2$ değeri $\|\mathbf r\|/\|\hat{\mathbf x}\|$ olup bu değere $\Delta\mathbf A=\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$ ile ulaşılır.*

<!--en:74d7a271-->
**İspat.** Bu koşulu sağlayan her $\Delta\mathbf A$ matrisi $\Delta\mathbf A\hat{\mathbf x}=\mathbf b-\mathbf A\hat{\mathbf x}=\mathbf r$ bağıntısını sağlar; dolayısıyla $\|\mathbf r\|\le\|\Delta\mathbf A\|\,\|\hat{\mathbf x}\|$ olur. Kertesi bir olan $\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$ matrisi $\hat{\mathbf x}$ vektörünü $\mathbf r$ vektörüne götürür ve normu $\|\mathbf r\|\,\|\hat{\mathbf x}\|/\|\hat{\mathbf x}\|^2=\|\mathbf r\|/\|\hat{\mathbf x}\|$ değerine eşittir. $\blacksquare$

<!--en:84c565ec-->
$\mathbf A$ matrisinin büyüklüğüne oranla bağıl geri hata şöyledir:

<!--en:90c920f0-->
Küçük bir artık, problemin koşulluluğu ne olursa olsun küçük bir geri hatayı garanti eder. İki doğrulu sistemde $\hat{\mathbf x}=(0,2)$ için $\mathbf r=(0,-10^{-4})$ ve $\omega=10^{-4}/(2.00005\cdot2)=2.5\times10^{-5}$ bulunur. Hem matrisi hem de $\mathbf b$ vektörünü bozan sürüm Rigal ve Gaches tarafından türetilmiştir (bkz. :citet:`Higham.2002`). Kayan nokta aritmetiğinde artığın kendisi de yuvarlama hatalarıyla hesaplandığından, $\omega$ için $u$ civarının altında yazdırılan değerler gürültüden ibarettir.

<!--en:3101d10e-->
Koşul sayısı geri hatayı ileri hataya dönüştürür. Akılda tutulması gereken temel sonuç budur ve ispatı yalnızca $\|\mathbf A\|=\sigma_1$ ile $\|\mathbf A^{-1}\|=1/\sigma_d$ normlarına ihtiyaç duyar (:numref:`sec_mdl-svd-low-rank`).

<!--en:a36ca097-->
**Önerme (ileri hata $\le$ koşul sayısı $\times$ geri hata).** *$\mathbf{A}$ tersinir bir matris ve $\mathbf{A}\mathbf{x} = \mathbf{b}$ olsun; hesaplanan $\hat{\mathbf{x}}$ vektörünün $\|\Delta\mathbf{A}\| \le \omega \|\mathbf{A}\|$ koşuluyla $(\mathbf{A} + \Delta\mathbf{A})\,\hat{\mathbf{x}} = \mathbf{b}$ yakın sistemini tam olarak çözdüğünü varsayalım. Bu durumda:*

<!--en:a024330e-->
**İspat.** $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ ifadesinden $\mathbf{A}\mathbf{x} = \mathbf{b}$ çıkarıldığında $\mathbf{A}(\hat{\mathbf{x}} - \mathbf{x}) = -\Delta\mathbf{A}\,\hat{\mathbf{x}}$ elde edilir; buradan $\hat{\mathbf{x}} - \mathbf{x} = -\mathbf{A}^{-1}\Delta\mathbf{A}\,\hat{\mathbf{x}}$ ve dolayısıyla şu sınır bulunur:

<!--en:c58a8be2-->
Buradaki hata, elimizdeki vektör olan $\hat{\mathbf x}$ çözümüne göre bağıl olarak ölçülür. Gerçek $\mathbf x$ çözümüne göre ölçmek için $\|\hat{\mathbf x}\|\le\|\mathbf x\|+\|\hat{\mathbf x}-\mathbf x\|$ eşitsizliğini yerine koyup $\|\hat{\mathbf x}-\mathbf x\|$ için çözdüğümüzde, $\kappa\omega<1$ iken birinci mertebeden aynı olan $\kappa\omega/(1-\kappa\omega)$ sınırı elde edilir. İki doğrulu sistemde $\kappa\omega=4\times10^4\cdot
2.5\times10^{-5}=1.0$ olur ve $\hat{\mathbf x}$ vektörüne göre bağıl hata $\|(-1,1)\|/\|(0,2)\|=0.71$ değeriyle bu sınırın içinde kalır. Matris yerine sağ taraftaki bir hata için karşılık gelen sınır :numref:`subsec_mdl-condition-number` içinde yer alır.

<!--en:7df9ad92-->
Geriye doğru kararlı bir çözücüde $\omega\approx u$ olduğundan, bu sınırın $\log_{10}$ tabanında logaritmasını almak şu pratik kuralı verir:

<!--en:e62bc217-->
Bu pratik kural en kötü durumu ifade eder. $\kappa=10^3$ olan bir matris, fp32 biçiminin yedi ondalık basamağından üçünü kaybedebilir. Bölüm boyunca izlediğimiz $\tfrac12(x_1^2+1000x_2^2)$ örneği aynı $\kappa$ değerine sahiptir ama hiç basamak kaybetmez: matrisi köşegendir ve her bilinmeyen tek bir doğru yuvarlanmış bölme işlemiyle bulunur.

<!--en:110825a9-->
### Örnek: Hilbert Matrisi

<!--en:d25a6d9b-->
Elemanları $\mathbf H_{ij}=1/(i+j-1)$ ($i,j=1,\ldots,n$) ile tanımlanan **Hilbert matrisi**, $n$ ile üstel olarak büyüyen bir koşul sayısına sahiptir: satırları tıpkı yukarıdaki iki doğru gibi neredeyse paralel hale gelir. Tam çözümü $\mathbf 1$ olan $\mathbf b=\mathbf H\mathbf 1$ sağ tarafıyla $\mathbf H\mathbf x=\mathbf b$ sistemini çözüyor ve ileri hatayı hem pratik kuralla hem de :eqref:`eq_mdl-opt-residual-backward-error` ile verilen geri hatayla karşılaştırıyoruz. Çözücüyü yargılamadan önce tek bir uyarı yapalım. $\mathbf b=\mathbf H\mathbf 1$ çarpımını fp64 biçiminde hesaplamak, daha çözücü çalışmaya başlamadan $\mathbf b$ vektörünün her elemanını yuvarlayarak veride $u$ bağıl büyüklüğünde bir değişim yaratır. ($1/3$, $1/7$, … elemanlarının yuvarlanması burada sorun çıkarmaz; çünkü $\mathbf b$ bellekte saklanan matristen üretilir.) Yalnızca bu yuvarlamanın bedeli ne kadardır? Her fp64 sayısı bir rasyonel sayı olduğundan, bellekte saklanan sistem `Fraction` elemanları üzerinde Gauss–Jordan yok etme yöntemiyle hiçbir yuvarlama yapılmadan da tam olarak çözülebilir. Aşağıdaki tablo, bu tam çözümün hatasını `np.linalg.solve` hatasının yanında raporlar.

<!--en:4f47b596-->
Şimdi $n \in \{4, 6, 8, 10, 12\}$ boyutları için $n \times n$ boyutlu `H` Hilbert matrisini ve `b = H @ x_true` sağ tarafını oluşturarak `np.linalg.solve(H, b)` kayan nokta çözücüsünü `solve_exact(H, b)` ile koşul sayısı, ileri hata, korunan basamak sayısı ve geri hata açısından karşılaştırıyoruz:

<!--en:256bf733-->
Korunan basamak sayısı $n=4$ için yaklaşık $13$ düzeyindeyken $n=12$ için birin çok altına düşer; buna karşılık geri hata yaklaşık $10^{-16}$ veya altında kalır: hesaplanan her vektör, bellekte saklanan sistemden on altıncı ya da on yedinci basamakta ayrılan bir sistemi tam çözer. Öyleyse kaybedilen basamakların suçlusu çözücü müdür? Son sütun çözücüyü aklar. Hiçbir yuvarlama hatası yapmayan tam çözüm bile bellekte saklanan sistem üzerinde her satırda aynı mertebede hata yaparak $\mathbf 1$ çözümünü $n=8$, $10$ ve $12$ için sırasıyla yaklaşık $10^{-7}$, $10^{-4}$ ve $10^{-1}$ kadar ıskalar. Basamaklar herhangi bir çözücü çalışmadan önce, daha $\mathbf b$ belleğe kaydedilirken kaybedilir. Pratik kural yaklaşık bir basamak (satıra bağlı olarak yarım basamak ile bir buçuk basamak arasında) kötümserdir; çünkü hata en çok büyütülen yönle hizalı değildir. $n=12$ noktasında $\kappa u\approx2$ olur ve bu sınır artık hiçbir şeyi kısıtlamaz. Son ondalık basamaklar LAPACK derlemesine göre değişse de genel eğilim değişmez.

<!--en:15aeb25f-->
### Normal Denklemlerin Koşulluluğu

<!--en:1975569c-->
Tam sütun kerteli $\mathbf A\in\mathbb R^{n\times d}$ matrisi için $\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2$ en küçük kareler problemi, $\mathbf{A}^\top\mathbf{A}\mathbf{w}=\mathbf{A}^\top\mathbf{b}$ normal denklemleriyle çözülür. Bu, cebirsel olarak eşdeğer olsa da çok daha kötü koşullu bir matristen geçen bir yoldur (:numref:`subsec_mdl-condition-number`):

<!--en:01dee8d8-->
Bunu daha önce tek geçişli varyans hesabında da görmüştük: kullanışlı görünen formül, problemin koşul sayısının karesini alır. Pratik kurala göre normal denklemler yaklaşık $2\log_{10}\kappa$ basamak kaybedebilir. QR ($\mathbf Q$ birim dik ve $\mathbf R$ üçgensel olmak üzere $\mathbf A=\mathbf Q\mathbf R$) veya SVD ile yapılan bir çözüm doğrudan $\mathbf A$ üzerinde çalışır ve *$\mathbf b-\mathbf A\mathbf w$ artığı küçük olduğunda* yalnızca yaklaşık $\log_{10}\kappa$ basamak kaybeder. Artık büyük olduğunda en küçük kareler probleminin kendisi daha duyarlıdır: koşul sayısı yaklaşık $\kappa+\kappa^2\tan\theta$ olur; burada $\theta$, $\mathbf b$ vektörü ile $\mathbf A$ matrisinin sütun uzayı arasındaki açıdır. Bu durumda QR ve SVD de $2\log_{10}\kappa$ basamağa yakın kayıp yaşar, ancak hiçbir zaman problemin zorunlu kıldığından fazlasını kaybetmez; normal denklemler ise artık ne olursa olsun bu kadar basamak kaybeder.

<!--en:88ed4838-->
Bölüm boyunca kullandığımız örnek bu farkı göstermek için fazla iyi koşulludur: tasarım matrisi $\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$ sağladığından $\kappa(\mathbf A)=\sqrt{1000}\approx32$ olur. Bu nedenle aşağıdaki kod hücresi, rastgele birim dik çarpanlardan ve sütun uzayında yer alan (sıfır artıklı) bir sağ taraftan $\kappa(\mathbf A)=10^3$ ve $10^6$ olan daha zor tasarımlar üretir. Sırasıyla üç ve altı basamaklık farklar bekleriz:

<!--en:9764538f-->
$\kappa(\mathbf A)=10^3$ değerinde normal denklemler yaklaşık $10$ ila $12$ basamak korurken `lstsq` yaklaşık $14$ basamak korur; $10^6$ değerinde ise normal denklemler yaklaşık $4$ ila $6$ basamak, diğer yöntem ise yaklaşık $11$ ila $13$ basamak korur. Kesin basamak sayıları çalıştırmadan çalıştırmaya bir iki basamak oynasa da aradaki farklar çoğunlukla bir basamak sapmayla $\log_{10}\kappa$ etrafında toplanır. Hem `lstsq` işlevinin hem de :numref:`subsec_mdl-pseudoinverse` içindeki sözde tersin $(\mathbf A^\top\mathbf A)^{-1}\mathbf A^\top$ yerine SVD üzerinden çalışmasının nedeni budur.

<!--en:be001942-->
### Ridge Düzenlileştirmesi ve Koşulluluk

<!--en:0264bb49-->
Öznitelikler neredeyse doğrusal bağımlı olduğu veya tasarım matrisi kerte eksikliği gösterdiği için bizzat $\kappa(\mathbf A)$ büyük olduğunda, hiçbir algoritma seçimi sorunu çözemez: problemin kendisi değişmelidir. Bir değişiklik türü yanıtı korur. **Önkoşullayıcı** (preconditioner), yeni problem daha iyi koşullu olacak ve çözümü özgün çözüme geri eşlenecek biçimde değişken değiştirir. $\mathbf A$ matrisinin her sütununu kendi normuna bölmek buna bir örnektir (:exref:`ex_mdl-numerical-stability-conditioning-feature-scaling` numaralı alıştırma); :numref:`sec_mdl-adaptive-stochastic-methods` içindeki koordinat bazlı adım büyüklükleri de bir optimize edicinin içinde aynı işi yapar.

<!--en:67ffd154-->
Ridge düzenlileştirmesi ise yanıtı da değiştirir. Minimize ettiği amaç fonksiyonu $\tfrac12\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2+\tfrac\lambda2\|\mathbf{w}\|^2$ olup minimize edicisi

<!--en:4da7b455-->
yani :numref:`subsec_mdl-pseudoinverse` içindeki ridge çözümüdür. $\mathbf A\in\mathbb R^{n\times d}$ matrisinin tekil değerleri, kertesinin ötesinde $\sigma_i=0$ olmak üzere $\sigma_1\ge\cdots\ge\sigma_d\ge0$ olsun. $\mathbf A^\top\mathbf A+\lambda\mathbf I$ matrisi, $\mathbf A^\top\mathbf A$ ile aynı özvektörlere ve $\sigma_i^2+\lambda\ge\lambda>0$ özdeğerlerine sahiptir. Dolayısıyla pozitif tanımlıdır; yani $\mathbf A$ kerte eksikliği gösterse bile tersinirdir ve koşul sayısı şöyledir:

<!--en:93033a34-->
$\sigma_1>\sigma_d$ olduğu sürece bu oran $\lambda$ arttıkça kesin olarak azalır (türevi $(\sigma_d^2-\sigma_1^2)/(\sigma_d^2+\lambda)^2<0$ değerindedir) ve $\lambda\to\infty$ iken $1$'e yakınsar. $\lambda$ eklemek spektrumun tabanını yükseltir. $\lambda\ll\sigma_1^2$ iken tavanı neredeyse hiç oynatmaz; bu nedenle $\lambda\gg\sigma_d^2$ bölgesine geçildiğinde $\kappa$ yaklaşık olarak $1/\lambda$ ile orantılı biçimde düşer. İkinci mertebe optimize edicilerdeki sönümleme terimi ile Gauss süreci regresyonunda (:numref:`chap_gp`) çekirdek matrisine eklenen küçük köşegen sarsım (jitter), başka adlar altında tam olarak bu $\lambda\mathbf I$ terimidir.

<!--en:85d189e6-->
Bunun bedeli farklı bir minimize edicidir. Mevcut gösterimde, $\mathbf v_i$ vektörleri $\mathbf A$ matrisinin sağ tekil vektörleri ve $\mathbf w_0=\mathbf A^+\mathbf b$ minimum normlu en küçük kareler çözümü olmak üzere, :numref:`subsec_mdl-pseudoinverse` içindeki süzgeç çarpanları şöyle yazılır:

<!--en:77623d71-->
Ridge düzenlileştirmesi en çok $\sigma_i$ değeri küçük olan yönleri sönümler; bunlar tam da düzenlileştirilmemiş çözümün veri hatalarını $1/\sigma_i$ oranında büyüttüğü yönlerdir. :numref:`fig_mdl-opt-conditioning-ellipse` eşyükselti kümeleri üzerindeki etkiyi gösterir; her panel kendi minimize edicisine ortalandığından minimize edicinin orijine doğru kayışı çizilmez.

<!--en:7782d3d5-->
![$\tfrac\lambda2\|\mathbf{w}\|^2$ ridge terimi eklenmeden önce ve eklendikten sonra en küçük kareler amaç fonksiyonunun eşyükselti kümeleri; her iki panel de okunaklı kalsın diye $\kappa=16$ için çizilir (bölüm örneğindeki $\kappa=1000$ tek bir çizgi gibi görünürdü). Ceza terimi $\mathbf{A}^\top\mathbf{A}$ matrisinin her özdeğerini $\lambda$ kadar yukarı taşır; $1/\sqrt{\sigma_i^2+\lambda}$ ile orantılı yarı eksenler eğriliğin küçük olduğu yönlerde uzundur ve vadi yuvarlanarak bir çanağa dönüşür. Turuncu: aynı başlangıç noktasından her panelin en iyi sabit adımıyla gradyan inişi yinelemeleri; yeşil oklar: eğrilikleriyle etiketlenmiş asal eksenler.](../img/mdl-opt-conditioning-ellipse.svg)

<!--en:d195e7b3-->
Aynı $\kappa$, ridge amaç fonksiyonu üzerindeki gradyan inişi adımlarını da belirler. En iyi sabit adımda, koşul sayısı $\kappa>1$ olan ikinci dereceden bir fonksiyon üzerinde gradyan inişi hatayı her adımda $\rho=(\kappa-1)/(\kappa+1)$ çarpanıyla daraltır (:numref:`sec_mdl-gradient-based-optimization`). Hatanın $-\mathbf w^\star$ olduğu orijinden başlandığında $k$ adım sonraki bağıl hata $\|\mathbf w_k-\mathbf w^\star\|/\|\mathbf w^\star\|\le\rho^k$ olur; dolayısıyla $0<\mathrm{tol}<1$ toleransına şu adım sınırı içinde ulaşılır:

<!--en:29cd6653-->
İkinci eşitsizlik $\log\frac{\kappa+1}{\kappa-1}=2\,\mathrm{artanh}(1/\kappa)\ge2/\kappa$ bağıntısından kaynaklanır. Altı basamak doğruluk için bu sınır $\kappa$ birimi başına $\tfrac12\log10^6=6.9$ adıma karşılık gelir; ikiden fazla boyuttaki bir çalıştırma daha erken tamamlanabilir (:exref:`ex_mdl-numerical-stability-conditioning-feature-scaling` numaralı alıştırma).

<!--en:6070516e-->
Verilen bir $\lambda$ kaç adım kazandırır ve bunun bedeli nedir? Her ikisini de bölüm boyunca izlediğimiz örnek üzerinde ölçüyoruz. $\tfrac12(w_1^2+1000w_2^2)-w_1-1000w_2$ amaç fonksiyonu, $\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$ ve $\mathbf A^\top\mathbf b=(1,1000)$ olan bir en küçük kareler problemidir. Minimize edicisi $(1,1)$ olduğundan, ridge minimize edicisi iki süzgeç çarpanını doğrudan sergiler. `gd_iterations` fonksiyonu en iyi sabit adımda gradyan inişini çalıştırarak adım sayısını ve ridge minimize edicisini döndürür:

<!--en:b01eb3fd-->
$\lambda$ değeri $0$'dan $1000$'e çıkarken koşul sayısı $1000$'den $2$'ye düşer; adım sayısı da onunla birlikte $6{,}908$ değerinden $13$'e iner. Adım sayısının $\kappa$ değerine oranı $6.9$ civarında kalır (küçük $\kappa$ değerlerinde $2/\kappa$ yaklaşıklığı gevşektir ve tam adıma yukarı yuvarlama fark yaratır). Son sütun kazanılan adımların bedelini gösterir. $\lambda=1$ iken $\sigma^2=1$ olan yavaş yön yarıya inerek $0.5$ olurken, $\sigma^2=1000$ olan dik yön $0.1\%$ oranında hareket eder. $\lambda=1000$ değerinde ise dik yön de yarıya iner. $\lambda$ üzerinden yapılan bir tarama $\kappa$ ile adım sayısını bir arada gösterir:

<!--en:b0662800-->
Log–log eksenlerde iki eğri birbirine paraleldir, aralarında $6.9$ çarpanı vardır ve $\lambda$ değeri $1$ ile $1000$ özdeğerlerinin arasına iyice yerleşmişken eğimleri $-1$ değerine yakındır. Böylece ridge düzenlileştirmesi hem doğrusal sistem çözümünü hem de gradyan inişini aynı şekilde iyileştirir ve her ikisinin bedelini çözümü küçülterek öder. :numref:`subsec_mdl-weight-decay-duality`, $\tfrac\lambda2\|\mathbf w\|^2$ ceza teriminin $\|\mathbf w\|$ üzerinde bir kısıta karşılık geldiğini gösterir; dolayısıyla istatistiksel gerekçelerle seçilen bir $\lambda$, hesaplamanın koşulluluğunu da belirler.

<!--en:3ce0d1d9-->
Bu araçların hiçbiri, yüz katman boyunca yayılan bir gradyanda olduğu gibi bir yinelemenin çok sayıda adımı boyunca büyüyen hatayı kapsamaz; bu konuyu :numref:`sec_numerical_stability` ele alır.

<!--en:30ac03ff-->
## Özet

<!--en:0a12b873-->
Bir kayan nokta biçimi, sayıları yaklaşık $p$ bitlik bağıl hassasiyetle ve sonlu bir üs aralığıyla saklar. Her yuvarlama en fazla $u=2^{-p-1}$ kadar bağıl hata eklerken; taşma, alt taşma ve kaybolan küçük güncellemeler bağıl modelin göstermediği mutlak etkilerdir. Softmax ve çapraz entropi biçimin taşıyamayacağı ara değerlerden geçtikleri için, tek geçişli varyans ise neredeyse eşit büyük sayıları birbirinden çıkardığı için başarısız olur; oysa hiçbirinin nihai yanıtı uç bir değer değildir. Maksimum kaydırma, doğrudan logitlerden hesaplanan çapraz entropi ve Welford özyinelemesi bu tehlikeli dolambaçtan kaçınır. Bağıl koşul sayısı $\kappa_f=|xf'/f|$, kötü bir algoritmayı zor bir problemden ayırır: bu sayı küçük olduğu halde hesaplanan yanıt kötüyse suçlu algoritmadır. Doğrusal bir sistemde $\kappa(\mathbf A)$, ileri hatayı artığın belgelediği geri hatanın $\kappa$ katıyla sınırlar; dolayısıyla yaklaşık $\log_{10}\kappa$ basamak, normal denklemler üzerinden gidildiğinde ise bunun iki katı basamak kaybedilir. Ridge düzenlileştirmesi karesi alınmış her tekil değere $\lambda$ ekleyerek hem doğrusal çözüm hem de gradyan inişi için $\kappa$ değerini düşürür; bunun bedeli ise çözümün $\sigma_i^2/(\sigma_i^2+\lambda)$ süzgeç çarpanlarıyla küçülmesidir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:54106c70-->
1. **Kayıp ölçekleme penceresi.** Kayıp ölçekleme, kaybı bir $S$ çarpanıyla çarpar (bu da her gradyanı $S$ ile çarpar) ve gradyanlar fp32 biçimine dönüştürüldükten sonra onları tekrar $S$ değerine böler. fp16 biçiminde en küçük normal sayı $2^{-14} \approx 6.1 \times 10^{-5}$, en küçük alt normal sayı $2^{-24} \approx 6.0 \times 10^{-8}$ ($2^{-25}$ altındaki değerler sıfıra yuvarlanır) ve en büyük sonlu sayı $65504$ değeridir. Bir ağın sıfırdan farklı tam gradyan elemanlarının büyüklüklerinin $10^{-9}$ ile $10^{-1}$ arasında olduğunu ve geri geçişin ölçeklenmiş gradyanları fp16 biçiminde hesapladığını varsayın.
    1. Ölçeklenmiş her gradyanın normal bir fp16 sayısı olmasını sağlayan ikinin kuvveti biçimindeki tüm $S$ değerlerini bulun.
    1. Daha derin bir ağın gradyan büyüklükleri $10^{-12}$ ile $10^{-1}$ arasındadır. Hiçbir ölçeğin bunların tamamını normal tutamayacağını gösterin. Taşmayı önleyen ikinin kuvveti biçimindeki en büyük $S$ değerini alın. Büyüklüğü $10^{-12}$ olan bir gradyan ölçeklendiğinde kaç anlamlı bit korur ve bağıl yuvarlama hatası nedir?
    1. Dinamik kayıp ölçekleme (:numref:`subsec_loss_scaling`), taşmayı önleyen en büyük ölçeği seçer ve böylece en küçük gradyanları feda eder. Neden feda edilmesi gereken daha doğru uç budur?
    1. Gradyanlar bf16 biçiminde hesaplandığında ilk iki alt maddenin yanıtları nasıl değişir?
   :exlabel:`ex_mdl-numerical-stability-conditioning-loss-scale-window`

<!--en:622686bd-->
1. [code] **Suçlu problem mi yoksa algoritma mı?** Aşağıdaki ifadelerin her biri fp32 biçiminde hesaplanıyor. Her biri için belirtilen rejimde *fonksiyonun* :eqref:`eq_mdl-opt-kappa-f` ile verilen bağıl koşul sayısını ve *yazıldığı biçimiyle formülün* :eqref:`eq_mdl-opt-cancellation-factor` ile verilen sadeleşme çarpanını hesaplayın. Suçlunun problem mi yoksa algoritma mı olduğuna karar verin ve hatası problemin kendi duyarlılığıyla eşleşecek şekilde formülü yeniden yazın. Her iki biçimi de fp64 referansına karşı denetleyin.
    1. $b > 0$ ve $b^2 \gg 4|ac|$ iken (örneğin $a = c = 1$ ve $b = 10^4$) $ax^2 + bx + c = 0$ denkleminin mutlak değerce daha küçük olan kökünün $c$ değişkeninin fonksiyonu olarak hesabı. (İpucu: eşleniğiyle çarpın.)
    1. $x > 0$ için $\log q = -x$ değerinden $\log(1 - q)$ değerini hesaplayan $\log(1 - e^{-x})$ fonksiyonunun $x \in \{10^{-6}, 10^{-3}, 1, 20\}$ noktalarındaki hesabı. Küçük $x$ için doğru olan bir yazılış ile büyük $x$ için doğru olan bir yazılış bulun ve bir geçiş noktası seçin.
    1. Etiketi $1$ olan bir $t$ logitinin ikili çapraz entropisi olan $\log(1+e^{-t})$ ifadesinin $t\in\{-800,-50,0,50\}$ noktalarındaki hesabı. Yazıldığı biçimiyle formül bu noktaların hangilerinde taşar ve hangilerinde $0$ döndürür? $\max(-t,0)+\mathrm{log1p}(e^{-|t|})$ ifadesinin buna eşit olduğunu, hiçbir zaman taşmadığını ve hiç basamak kaybetmediğini gösterin. Bu ifade log-sum-exp sandviçinin hangi kısmına karşılık gelir?
    1. $x=10^8$ noktasında $\sqrt{x+1}-\sqrt x$.
   :exlabel:`ex_mdl-numerical-stability-conditioning-blame`

    *2. kısım Martin Mächler, [Accurately Computing log(1 − exp(−|a|))](https://cran.r-project.org/web/packages/Rmpfr/vignettes/log1mexp-note.pdf), Bölüm 2 kaynağından uyarlanmıştır.*

<!--en:47f4de5d-->
1. [code] **Kayan noktada normal denklemler.** Normal denklemler :eqref:`eq_mdl-opt-kappa-squared` uyarınca koşul sayısının karesini alır.
    1. $\tau > 0$ için :citet:`Lauchli.1961` tarafından tanımlanan $(m + 1) \times m$ boyutlu $\mathbf{A}$ matrisinin ilk satırı birlerden, altındaki kısmı ise $\tau\mathbf{I}$ bloğundan oluşur. $\mathbf{A}^\top\mathbf{A}$ çarpımını, $\mathbf{A}$ matrisinin tekil değerlerini ve $\kappa(\mathbf{A})$ değerini hesaplayın. $\tau = 10^{-8}$ için $\mathbf{A}^\top\mathbf{A}$ matrisinin fp64 biçiminde tekil bir matrise yuvarlandığını gösterin. $\mathbf b$ vektörü $\mathbf A$ matrisinin görüntü kümesinde yer aldığında, :numref:`subsec_mdl-conditioning-revisited` içindeki pratik kural bu $\mathbf{A}$ ile yapılan QR tabanlı bir en küçük kareler çözümü için kaç doğru basamak öngörür? Artık büyük olduğunda bu öngörüde ne değişir?
    1. `#numerical-stability-conditioning-normal-equations` hücresini $k = 2, \ldots, 10$ için $\kappa(\mathbf{A}) = 10^k$ değerlerini tarayacak şekilde değiştirin. Normal denklemlerin ve `lstsq` çözümünün doğru basamak sayılarını $16-2k$ ve $16-k$ pratik kural doğrularıyla birlikte $k$'ye karşı çizin. Kural hangi $k$ değerinde normal denklemlerin hiç doğru basamak koruyamayacağını öngörür ve orada ne gözlemlersiniz?

<!--en:8cfb82fe-->
1. [code] **Önkoşullama olarak öznitelik ölçekleme.** Farklı birimlerle ölçülen öznitelikler, bir tasarım matrisinin sütunlarına çok farklı normlar verir. $\mathbf{X}$ elemanları standart normal dağılımlı $200 \times 5$ boyutlu bir matris, $\mathbf{A} = \mathbf{X}\,\mathrm{diag}(1, 3, 10, 30, 100)$ ve rastgele bir $\mathbf{w}^\star$ için $\mathbf{b} = \mathbf{A}\mathbf{w}^\star$ olsun.
    1. $\mathbf A^\top\mathbf A$ ve $\mathbf A^\top\mathbf b$ girdilerini alan `#numerical-stability-conditioning-ridge` hücresindeki `gd_iterations` fonksiyonunu $\lambda = 0$ değerinde bu tasarıma uygulayın. $\kappa(\mathbf{A}^\top\mathbf{A})$ değerini hesaplayın ve adım sayısını :eqref:`eq_mdl-opt-gd-iteration-bound` ile verilen sınırla karşılaştırın. Aradaki farkı, başlangıç hatasının $\mathbf A^\top\mathbf A$ matrisinin iki uç özvektörü doğrultusundaki bileşenleri üzerinden açıklayın.
    1. $\mathbf{A}$ matrisinin her sütununu kendi normuna bölün ve ölçümü tekrarlayın. Yeniden ölçeklenmiş problemin minimize edicisi $\mathbf{w}^\star$ vektörüne nasıl geri eşlenir?
    1. :numref:`sec_mdl-curvature-methods` içindeki :exref:`ex_mdl-gradient-based-optimization-newton-show-that-any` numaralı alıştırmanın 2. kısmı, $\mathbf{w} = \mathbf T\mathbf{u}$ dönüşümüyle tanımlanan yeni $\mathbf{u}$ koordinatlarındaki gradyan inişini, özgün problem üzerinde pozitif tanımlı bir $\mathbf P$ matrisiyle önkoşullanmış ve güncellemesi $\mathbf{w} \leftarrow \mathbf{w} - \eta\,\mathbf{P}^{-1}\nabla f(\mathbf{w})$ olan gradyan inişi olarak yazar. Sütun ölçeklemeye hangi $\mathbf T$ ve hangi $\mathbf P$ karşılık gelir? $\mathbf P$ matrisinin $\mathbf{A}^\top\mathbf{A}$ matrisinin köşegeniyle ilişkisi nedir?
   :exlabel:`ex_mdl-numerical-stability-conditioning-feature-scaling`

<!--en:4f1001d2-->
1. [code] **Stokastik yuvarlama.** ● Stokastik yuvarlama :cite:`Gupta.Agrawal.Gopalakrishnan.ea.2015`, ardışık iki temsil edilebilir değer $x_- < x_+$ arasındaki bir $x$ gerçel sayısını $q = (x - x_-)/(x_+ - x_-)$ olasılıkla $x_+$ değerine, aksi halde $x_-$ değerine yuvarlar.
    1. Yuvarlanmış değerin beklentisinin $x$ ve varyansının $\Delta = x_+ - x_-$ olmak üzere $q(1 - q)\Delta^2 \le \Delta^2/4$ olduğunu gösterin.
    1. Bir bf16 ağırlığı $w = 1$ değerinden başlar ve her birinin ardından stokastik yuvarlama yapılan $-10^{-4}$ büyüklüğünde $K = 1000$ güncelleme alır. Ağırlık, bf16 aralığının $\Delta = 2^{-8}$ olduğu $[0.5, 1]$ aralığında kalır. Farklı adımlardaki yuvarlama hatalarının ilişkisiz olduğunu gösterin ve son ağırlığın ortalaması ile standart sapmasını öngörün. En yakına yuvarlama hangi son ağırlığı üretir?
    1. Pozitif bir fp32 sayısının bit örüntüsüne $\{0, \ldots, 2^{16} - 1\}$ kümesinden düzgün rastgele bir tam sayı ekleyip ardından alt 16 biti sıfırlamak, bu sayıyı stokastik olarak bf16 biçimine yuvarlar. Nedenini açıklayın. Bu yuvarlamayı :numref:`subsec_mdl-floating-point` içindeki `to_bf16` fonksiyonunun yanına gerçekleştirin ve bir önceki alt maddenin öngörülerini 1000 bağımsız çalıştırmayla denetleyin. Aynı güncellemeleri alan bir fp32 ana kopyasıyla karşılaştırın.
   :exlabel:`ex_mdl-numerical-stability-conditioning-stochastic-rounding`

<!--en:a75cd6c3-->
1. **Tam çıkarma.** ● Çıkarma işlemi tam (hatasız) olabilir ve yine de hatalı bir fark döndürebilir.
    1. $|\delta_a|,|\delta_b|\le u$ koşulunu sağlayan uygun $\delta_a$ ve $\delta_b$ değerleri için :eqref:`eq_mdl-opt-cancellation-factor` ile verilen sınıra ulaşıldığını gösterin.
    1. Sterbenz lemmasını :cite:`Sterbenz.1974` ispatlayın: $a$ ve $b$, :eqref:`eq_mdl-opt-float-format` biçiminde tanımlanan ve $b/2 \le a \le 2b$ koşulunu sağlayan kayan nokta sayılarıysa $a - b$ de bir kayan nokta sayısıdır; dolayısıyla hesaplanan fark tamdır. Biçimin alt normal sayıları içerdiğini varsayın.
    1. `#numerical-stability-conditioning-log1p` hücresinde fp32 biçimindeki $a - b$ farkı, gerçek değer olan $3.0 \times 10^{-7}$ sayısını yaklaşık %20 ıskalar. Çıkarma işleminin tam olduğunu doğrulamak için Sterbenz lemmasını ve yazdırılan ulp sayısını kullanın, bellekte saklanan $a$ ve $b$ sayılarının bağıl hatalarını hesaplayın ve ilk alt maddedeki sınırın bu hatayı kapsadığını denetleyin.
   :exlabel:`ex_mdl-numerical-stability-conditioning-exact-subtraction`

<!--en:7565325a-->
1. [code] **Çalışan momentleri birleştirme.** ● Veri paralel eğitim istatistikleri parçalar üzerinde hesaplar ve sonra birleştirir. $A$ parçası ortalaması $m_A$ ve merkezlenmiş kareler toplamı $M_A$ olan $k_A$ değer tutsun; $B$ parçası da $m_B$ ve $M_B$ ile $k_B$ değer tutsun.
    1. İki parçanın birleşiminin $m$ ortalaması ve $M$ merkezlenmiş kareler toplamı için $k_A$, $m_A$, $M_A$, $k_B$, $m_B$ ve $M_B$ cinsinden tam formüller türetin.
    1. $k_B = 1$ özel durumunun :eqref:`eq_mdl-opt-welford` ile verilen Welford özyinelemesi olduğunu gösterin.
    1. `#numerical-stability-conditioning-welford` hücresindeki $10^5$ örneği $j \in \{1, 4, 8\}$ için yaklaşık eşit büyüklükte $2^j$ parçaya bölün (`np.array_split`). Her parçanın istatistiklerini Welford özyinelemesiyle hesaplayın, bunları ikili ağaç yapısında ikili gruplar halinde birleştirin ve varyansı iki geçişli referansla karşılaştırın. Parçaları ikinci kez $\sum_i x_i$ ve $\sum_i x_i^2$ toplamlarını toplayıp tek geçişli formülü uygulayarak birleştirin. Aradaki farkı açıklayın.
   :exlabel:`ex_mdl-numerical-stability-conditioning-pairwise-merge`

<!--en:a1bf28f2-->
1. [code] **Toplama hatasının büyümesi.** ● $S_n = \sum_{i=1}^n x_i$ ve bunun hesaplanan değeri $\hat S_n$ olsun. Sıralı toplamanın en kötü durum sınırı $|\hat S_n - S_n| \le (n - 1)\,u \sum_i |x_i| + O(u^2)$ şeklindedir.
    1. $n = 2^k$ için özyinelemeli ikili toplama terimleri iki yarıya böler, her yarıyı özyinelemeli olarak toplar ve iki sonucu birbirine ekler. Bu yöntemin $|\hat S_n - S_n| \le u \log_2(n) \sum_i |x_i| + O(u^2)$ sınırını sağladığını ispatlayın.
    1. fp32 olarak saklanan $[0, 1)$ aralığındaki $n \in \{2^4, 2^8, 2^{12}, 2^{16}, 2^{20}\}$ adet düzgün rastgele sayı için sıralı toplamanın (`np.cumsum(x)[-1]`), `np.sum` fonksiyonunun (bloklu ikili ağaç toplaması) ve Kahan'ın telafili toplamasının :cite:`Kahan.1965` bağıl hatalarını float64 referansına karşı ölçün. Kahan yöntemi bir $c$ düzeltmesi tutar: her $t = s + y$ toplamasından sonra $c = (t - s) - y$ ataması yapar ve $c$ değerini bir sonraki terimden çıkarır. Üç hatayı iki sınırla birlikte $n$'ye karşı çizin.
    1. Sıralı toplamanın ölçülen hatası en kötü durum sınırına kıyasla $n$ ile nasıl büyür ve neden? Metindeki $10^7$ adet $0.1$ kopyasının toplamı neden en kötü duruma bu kadar daha yakındır?
    1. Büyük $n$ değerlerinde iki doğru yöntemin hatasını sınırlayan nedir?
   :exlabel:`ex_mdl-numerical-stability-conditioning-summation-error-growth`

    *Steven G. Johnson, [MIT 18.335 Introduction to Numerical Methods, Problem Set 1](https://ocw.mit.edu/courses/18-335j-introduction-to-numerical-methods-spring-2019/6e6730885b20bd046cbde805d15a4835_MIT18_335JS19_pset1.pdf), Problem 4 kaynağından uyarlanmıştır.*

<!--en:67278b54-->
1. [code] **Karma hassasiyetli yinelemeli iyileştirme.** ●● Karma hassasiyetli eğitim aritmetiğin büyük kısmını düşük hassasiyette yapar ve küçük düzeltmeleri biriktiren nicelikleri yüksek hassasiyette tutar. Yinelemeli iyileştirme :cite:`Moler.1967,Carson.Higham.2018` aynı ayrımı $\mathbf{A}\mathbf{x} = \mathbf{b}$ sistemine uygular: $O(n^3)$ maliyetli çarpanlara ayırma düşük hassasiyette, yalnızca $O(n^2)$ maliyetli artık hesabı yüksek hassasiyette çalışır. Bir fp32 çözümü olan $\mathbf{x}_0$ noktasından başlayarak
   $$
   \mathbf{r}_k = \mathbf{b} - \mathbf{A}\mathbf{x}_k, \qquad
   (\mathbf{A} + \Delta\mathbf{A}_k)\,\mathbf{d}_k = \mathbf{r}_k, \qquad
   \mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{d}_k,
   $$
   adımlarını tekrarlar; burada artık ve güncelleme fp64 biçiminde hesaplanırken $\mathbf{d}_k$ düzeltmesi bir fp32 çözümünden gelir.
    1. fp32 çözümünü $u_{32} = 2^{-24}$ ve ılımlı bir $c$ sabitiyle $\|\Delta\mathbf{A}_k\| \le c\,u_{32}\,\|\mathbf{A}\|$ olacak şekilde geriye doğru kararlı olarak modelleyin ve fp64 yuvarlama hatalarını ihmal edin. $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}$ hatasının $\mathbf{e}_{k+1} = (\mathbf{A} + \Delta\mathbf{A}_k)^{-1}
       \Delta\mathbf{A}_k\,\mathbf{e}_k$ bağıntısını sağladığını gösterin. $c\,\kappa(\mathbf{A})\,u_{32}$ cinsinden bir daralma çarpanı türetin ve bunun ne zaman $1$'in altında olduğunu belirtin.
    1. Düzeltme adımı için $\mathbf{H}$ ve $\mathbf{r}_k$ nesnelerinin fp32 kopyaları üzerinde `np.linalg.solve` kullanarak `#numerical-stability-conditioning-hilbert` hücresindeki Hilbert matrisleri için $n = 3, \ldots, 10$ aralığında bu yinelemeyi gerçekleştirin. On yineleme boyunca ileri hatayı kaydedin ve son değerini bir fp64 çözümünün hatasıyla karşılaştırın. İyileştirme hangi $n$ değerleri için fp64 çözümünün doğruluğuna ulaşır? Hangi $n$ değerleri için hâlâ yakınsar ama on yinelemede bu doğruluğa ulaşamayacak kadar yavaştır? Hangi $n$ değerleri için hata büyür?
    1. Her $n$ için yineleme başına ölçülen daralmayı tahmin edin ve bunu hem $\kappa(\mathbf{H})\,u_{32}$ ile hem de $\mathbf{I} - \hat{\mathbf{H}}^{-1}\mathbf{H}$ matrisinin spektral yarıçapıyla karşılaştırın (burada $\hat{\mathbf{H}}$, $\mathbf{H}$ matrisinin fp32 kopyasıdır ve ters işlem fp64 biçiminde uygulanır). Bu deneyde $\Delta\mathbf{A}_k$ terimine hangi bozulma baskındır ve ilk alt maddedeki sınır ne kadar kötümserdir?

<!--en:351e4bc4-->
[Tartışmalar](https://d2l.discourse.group/t/36832)

<!--en:c2095750-->
Sayısal Kararlılık ve Koşulluluk<br>**IEEE kayan nokta · maksimum kaydırmalı softmax · yıkıcı sadeleşme · Welford varyansı · matris koşulluluğu ve ridge düzenlileştirmesi**

<!--en:0b96827f-->
::: {.slide title="Sayısal Hatada İki Yüz: NaN ve Sessiz Sapma"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:18fe607c-->
- **Kolay bir problemde kararsız algoritma:** $\mathbf{z} = (1000, 1001, 1002)$ üzerinde saf softmax $e^{1000} = \infty \implies \text{NaN}$ taşmasına uğrar ve $\mathbf{z} - \max(\mathbf{z})$ maksimum kaydırmalı yeniden yazımıyla tamamen düzeltilir.

<!--en:128cf7f9-->
- **Kötü koşullu bir problemde kararlı çözücü:** $12 \times 12$ boyutlu bir Hilbert sisteminde ($\kappa \approx 1.7 \times 10^{16}$) `np.linalg.solve` $\omega \approx 10^{-16}$ geri hatasına sahiptir ama yine de $30\%$ hatalı bir yanıt döndürür; bu durum problemin düzenlileştirilmesini gerektirir.

<!--en:d9df6427-->
::: {.slide title="İkili Kayan Nokta Izgarası ve Bağıl Aralık"}

<!--en:591b2f21-->
[Kayan Nokta Aritmetiği]{.kicker}

<!--en:8d1abec1-->
Normal bir kayan nokta sayısı, ikili noktadan sonra $p$ mantis (anlamlı kısım) biti ve bir $e$ tam sayı üssü içeren 2 tabanında bilimsel gösterimdir:

<!--en:9a59973f-->
- **Sabit bağıl aralık:** Her $[2^e, 2^{e+1})$ oktavı birbirinden $2^{e-p}$ uzaklıkta eşit aralıklı $2^p$ ızgara noktası barındırır.

<!--en:3b6616cf-->
- **Makine epsilonu ve birim yuvarlama hatası:** $1$ üzerindeki boşluk $\varepsilon_{\mathrm{mach}} = 2^{-p}$ değeridir. Herhangi bir gerçel $x$ sayısını en yakın ızgara noktasına yuvarlamak onu en fazla yarım boşluk oynatır; dolayısıyla bağıl hata $u$ birim yuvarlama hatasıyla sınırlanmak üzere $\mathrm{fl}(x) = x(1 + \delta)$ sağlanır:
  $$|\delta| \le u = \tfrac12\varepsilon_{\mathrm{mach}} = 2^{-p-1}$$

<!--en:366c8863-->
::: {.slide title="Derin Öğrenme Biçimleri: Dinamik Aralık ve Hassasiyet"}

<!--en:591b2f21-2-->
[Kayan Nokta Aritmetiği]{.kicker}

<!--en:9b14c73c-->
Modern derin öğrenme `fp64` ($p = 52$, $u \approx 1.1 \times 10^{-16}$) biçiminden daha dar beş biçim boyunca mantis hassasiyeti ($p$) ile üs dinamik aralığını ödünleştirir:

<!--en:6ff83557-->
- **`fp16` ve `bfloat16` karşılaştırması:** `fp16`, $p = 10$ mantis biti ($\sim 3$ ondalık basamak) ama yalnızca $5$ üs biti tutarak $65{,}504$ üzerinde taşar. `bfloat16` ise `fp32` biçiminin $8$ üs bitinin tamamını korurken ($3.4 \times 10^{38}$ düzeyine ulaşır) mantisi $p = 7$ bite budar ($\varepsilon_{\mathrm{mach}} = 2^{-7} \approx 7.8 \times 10^{-3}$, $u = 2^{-8} \approx 3.9 \times 10^{-3}$).

<!--en:2033f2d9-->
::: {.slide title="En Yakına Eşitlikte Çifte Yuvarlama ve Taşma Tavanları"}

<!--en:591b2f21-3-->
[Kayan Nokta Aritmetiği]{.kicker}

<!--en:d335d38b-->
`bfloat16` yalnızca bir `fp32` sözcüğünün üstteki 16 biti olduğundan `fp32` değerini `bfloat16` biçimine dönüştürmek alttaki 16 biti yuvarlayıp atar ve tam orta nokta eşitliklerini (`0x8000`) tutulan en düşük biti çift ($0$) olan komşu lehine bozar:

<!--en:35443918-->
::: {.slide title="Küçük Gradyan Güncellemeleri Ne Zaman Tamamen Kaybolur?"}

<!--en:591b2f21-4-->
[Kayan Nokta Aritmetiği]{.kicker}

<!--en:695c6b71-->
Çarpma ve bölme $\mathrm{fl}(x \odot y) = (x \odot y)(1 + \delta)$ bağıl modeline uyarken, bir $w \in (2^e, 2^{e+1})$ ağırlığına küçük bir $\Delta = -\eta g$ güncellemesi eklemek $|\eta g|$ büyüklüğü $w$ etrafındaki $2^{e-p}$ ızgara aralığının yarısından küçük kaldığı anda keskin bir mutlak eşiğe çarpar:

<!--en:c6d24978-->
`bfloat16` ($p = 7$) biçiminde $w = 1$ noktasındaki bir ağırlık $2^{-9} \approx 0.00195$ altındaki her azalışı yok sayar ve $\eta g = 10^{-3}$ adımında tamamen donar. Bu nedenle karma hassasiyetli eğitim güncellemeleri **ağırlıkların `fp32` ana kopyasında** biriktirir (veya yansız **stokastik yuvarlama** kullanır).

<!--en:b90f940c-->
::: {.slide title="Kaydırma Değişmezliği ve Maksimum Kaydırmalı Softmax"}

<!--en:72b516e2-->
[Kararlı Softmax]{.kicker}

<!--en:76d9a7e6-->
$\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}}$ formülünü doğrudan hesaplamak herhangi bir logit $\log(\text{max float})$ sınırını (`fp16` için $11.09$, `fp32` için $88.72$, `fp64` için $709.78$) aştığında taşar. Pay ve paydayı $e^{-c}$ ile çarpmak her $c \in \mathbb{R}$ için softmax değerini değişmez bırakır:

<!--en:1604dad1-->
- **$c = \max_j z_j$ neden optimaldir:** Kaydırılmış her üs $z_j - c \le 0$ koşulunu sağlar (taşmayı olanaksız kılar); en büyük terim ise $e^0 = 1$ olup payda toplamını $[1, n]$ içinde tutar (paydanın alt taşmayla $0$ olmasını olanaksız kılar).

<!--en:3eac45ac-->
::: {.slide title="Yumuşak Maksimum Sıkıştırması Olarak Log-Sum-Exp"}

<!--en:72b516e2-2-->
[Kararlı Softmax]{.kicker}

<!--en:61daf60d-->
$\mathrm{lse}(\mathbf{z}) = c + \log\sum_{j=1}^n e^{z_j - c}$ içinde $c = \max_j z_j$ seçmek, $\mathrm{lse}(\mathbf{z})$ fonksiyonunun sert maksimumun düzgün bir üst zarfı olduğunu kanıtlar:

<!--en:8266eafe-->
- **İspat:** Her $e^{z_j - c} \in (0, 1]$ olduğundan ve maksimumu veren terim $1$ değerine eşit bulunduğundan toplam $[1, n]$ aralığında, logaritması ise $[0, \log n]$ aralığında yer alır.

<!--en:6b5b663a-->
- **Gradyan ve çapraz entropi:** $\nabla\mathrm{lse}(\mathbf{z}) = \mathrm{softmax}(\mathbf{z})$ geçerlidir ve $\mathbf{z} = (0, t)$ ile $n = 2$ durumunda $\mathrm{lse}(0, t) = \log(1 + e^t)$, ($\mathrm{ReLU}(t) = \max(0, t)$ fonksiyonunun $\log 2 \approx 0.693$ yakınlığında kalan) **softplus** etkinleştirmesidir.

<!--en:c942f1e2-->
::: {.slide title="Yuvarlama Kaybını Önlemek İçin Log-Softmax Parantezlemesi"}

<!--en:72b516e2-3-->
[Kararlı Softmax]{.kicker}

<!--en:53a24fa2-->
Küçük olasılıkları alt taşmaya uğratmadan $\log\mathrm{softmax}(\mathbf{z})_i$ log-olasılıklarını hesaplamak için $c = \max_j z_j$ ve $s = \log\sum_{j=1}^n e^{z_j - c} \in [0, \log n]$ ile cebirsel olarak özdeş iki formülü karşılaştırın:

<!--en:76a28ee6-->
- **$z_i - \mathrm{lse}(\mathbf{z})$ nerede hassasiyet kaybetti?** $c = 1002$ yakınında `fp32` ızgara noktaları birbirinden $2^{-14} \approx 6.1 \times 10^{-5}$ uzaktadır. $c + s = 1002.4076$ toplamını oluşturmak $s$ değerini $1002$ sayısının kaba ızgarasına yuvarlar ve daha $z_i$ çıkarılmadan önce $1.32 \times 10^{-5}$ kaybeder.

<!--en:a5a110bf-->
::: {.slide title="Logitlerden Çapraz Entropi ve Olasılık Alt Taşması" only="pytorch"}

<!--en:72b516e2-4-->
[Kararlı Softmax]{.kicker}

<!--en:9e4dbcaf-->
Gerçek $y$ sınıfı için çapraz entropi kaybı $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$ değeridir. Gerçek etiketi $y = 0$ olan $\mathbf{z} = (0, t)$ üzerinde tam kayıp $\log(1 + e^t) \approx t$ olur. Önce `softmax` olasılıklarını hesaplarsak $p_0 \approx e^{-t}$, $t = 87.3$ üzerinde altnormal sayılara ve $t = 104$ noktasında $0$ değerine alt taşma yapar:

<!--en:a3b4d8de-->
$t = 103$ değerinde PyTorch, $e^{-103} \approx 1.32 \times 2^{-149}$ sayısını en küçük `fp32` altnormal sayısı olan $2^{-149}$ değerine yuvarlar (yalnızca 1 bit koruyarak) ve $149\log 2 = 103.2789$ döndürür. $t = 104$ noktasında $p_0 = 0$ ve $-\log p_0 = \infty$ olurken logitler üzerinde `F.cross_entropy` tam sonuç verir.

<!--en:559bdcd6-->
::: {.slide title="Logitlerden Çapraz Entropi ve Olasılık Alt Taşması" only="mxnet"}

<!--en:72b516e2-5-->
[Kararlı Softmax]{.kicker}

<!--en:26d1b3ac-->
Gerçek $y$ sınıfı için çapraz entropi kaybı $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$ değeridir. Gerçek etiketi $y = 0$ olan $\mathbf{z} = (0, t)$ üzerinde tam kayıp $\log(1 + e^t) \approx t$ olur. Önce `softmax` olasılıklarını hesaplarsak $p_0 \approx e^{-t}$, $t > 87.3$ bölgesinde `fp32` normal sınırının altına düşer:

<!--en:771d0a75-->
MXNet altnormal üstel sonuçları doğrudan $0$ değerine çektiği için daha $t = 103$ noktasında aradaki $p_0$ olasılığı kaybolur ve $-\log p_0$ patlayarak `inf` olur; buna karşılık `-npx.log_softmax(logits)` tam kalır.

<!--en:dae12fc6-->
::: {.slide title="Logitlerden Çapraz Entropi ve Olasılık Alt Taşması" only="tensorflow"}

<!--en:72b516e2-6-->
[Kararlı Softmax]{.kicker}

<!--en:0c523279-->
Gerçek $y$ sınıfı için çapraz entropi kaybı $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$ değeridir. Gerçek etiketi $y = 0$ olan $\mathbf{z} = (0, t)$ üzerinde tam kayıp $\log(1 + e^t) \approx t$ olur. Doğrudan logit çapraz entropisini olasılık çapraz entropisiyle karşılaştırın:

<!--en:3a58adf3-->
TensorFlow altnormal olasılıkları $0$ değerine çeker ($t = 103$ noktasında `inf`). Daha kötüsü `from_logits=False` ile Keras olasılıkları $10^{-7}$ düzeyinde kırparak tüm $t > 16$ değerleri için kaybı **sıfır gradyanla** $-\log 10^{-7} = 16.1181$ noktasında dondurur.

<!--en:31cbe8e9-->
::: {.slide title="Logitlerden Çapraz Entropi ve Olasılık Alt Taşması" only="jax"}

<!--en:72b516e2-7-->
[Kararlı Softmax]{.kicker}

<!--en:04b69c67-->
Gerçek $y$ sınıfı için çapraz entropi kaybı $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$ değeridir. Gerçek etiketi $y = 0$ olan $\mathbf{z} = (0, t)$ üzerinde tam kayıp $\log(1 + e^t) \approx t$ olur. Önce `softmax` olasılıklarını hesaplarsak $p_0 \approx e^{-t}$, $t > 87.3$ bölgesinde `fp32` normal aralığının altına düşer:

<!--en:02fedcd4-->
XLA altnormal kayan nokta değerlerini sıfıra çektiği için daha $t = 103$ noktasında `jax.nn.softmax` $p_0 = 0$ ve $-\log p_0 = \infty$ döndürürken ham logitler üzerinde `optax.softmax_cross_entropy_with_integer_labels` tam sonuç verir.

<!--en:6a8cbd16-->
::: {.slide title="Matematiksel Fonksiyonun Bağıl Koşul Sayısı"}

<!--en:551086e2-->
[Yıkıcı Sadeleşme]{.kicker}

<!--en:75debe66-->
Kötü bir algoritmayı doğası gereği duyarlı bir matematiksel problemden ayırmak üzere **bağıl koşul sayısı** $\kappa_f(x)$, küçük bir $\delta$ bağıl girdi bozulmasının $\frac{f(x(1+\delta)) - f(x)}{f(x)} \approx \frac{x f'(x)}{f(x)}\delta$ bağıl çıktısında hangi çarpanla büyütüldüğünü ölçer:

<!--en:034a9f70-->
| Matematiksel Problem $f$ | Bağıl Koşul Sayısı $\kappa_f$ | Duyarlı Rejim |

<!--en:e87ef20d-->
| **Çıkarma** $a - b$ | $(|a| + |b|) / |a - b|$ | $a \approx b$ iken kötü koşullu (**yıkıcı sadeleşme**) |

<!--en:df57ba83-->
| **Kaydırılmış logaritma** $\log(1 + x)$ | $\left|\frac{x}{(1+x)\log(1+x)}\right|$ | $x = 0$ yakınında iyi koşullu ($x \to 0$ iken $\kappa_f \to 1$) |

<!--en:03deb5c8-->
| **Üstel** $e^x$ | $|x|$ | Büyük $|x|$ için kötü koşullu ($x$ içindeki mutlak hata $\to$ bağıl hata) |

<!--en:a593e7e3-->
| **Örneklem varyansı** (ortalama $m$, std $s$) | $\le 2(1 + |m|/s)$ | $s \ll |m|$ iken $\approx \log_{10}(|m|/s)$ basamak kaybeder |

<!--en:c95c1374-->
::: {.slide title="Kararsız Algoritmayı Zor Problemden Ayırma"}

<!--en:551086e2-2-->
[Yıkıcı Sadeleşme]{.kicker}

<!--en:0dca5efc-->
- **İyi koşullu problem:** $x = 0$ yakınında $f(x) = \log(1 + x)$ için $\kappa_f(x) = \left|\frac{x}{(1+x)\log(1+x)}\right| \to 1$ olur.

<!--en:858d0631-->
- **Kararsız ara yol:** `fp32` içinde $x = 10^{-8}$ noktasında `log(1.0 + x)` hesaplamak $y = \mathrm{fl}(1 + 10^{-8}) = 1.0$ yuvarlamasını yapar ve $y = 1$ yakınında $\log(y)$ fonksiyonu $\kappa_{\log}(y) = 1/|\log y| = 10^8$ değerine sahip olduğundan $10^{-8}$ yuvarlama hatasını $100\%$ hataya büyütür.

<!--en:6505bb90-->
- **Doğrudan seri (`log1p`):** $x - x^2/2 + \cdots$ serisini doğrudan tam makine hassasiyetinde hesaplar.

<!--en:0baf3579-->
::: {.slide title="Sterbenz Lemması ve Saklanan Girdilerde Sadeleşme"}

<!--en:551086e2-3-->
[Yıkıcı Sadeleşme]{.kicker}

<!--en:b0609ddc-->
Birbirine çok yakın iki `fp32` sayısı olan $a = 1.0002344$ ve $b = 1.0002341$ (gerçek fark $3.0 \times 10^{-7}$) çıkarıldığında $20\%$ hatayla $2.384 \times 10^{-7}$ döner:

<!--en:bec4deb2-->
- **Sterbenz lemması (1974):** İki kayan nokta sayısı $b/2 \le a \le 2b$ koşulunu sağladığı her durumda $a - b$ farkı sıfır yuvarlama hatasıyla *tam olarak temsil edilebilir*.

<!--en:a7388e42-->
- **Sonuç neden yine de $20\%$ hatalıdır:** Çıkarma işleminin kendisi sıfır hata yapar; yalnızca ortak baştaki bitleri sadeleştirir ve $a$ ile $b$ ilk kez $2^{-23} \approx 1.19 \times 10^{-7}$ ızgarasında saklandığında yapılan önceki yuvarlama hatalarını açığa çıkarır.

<!--en:90492529-->
::: {.slide title="Sonlu Farklarda Kesme ve Sadeleşme Hatası" layout="tall-output"}

<!--en:551086e2-4-->
[Yıkıcı Sadeleşme]{.kicker}

<!--en:059b19c9-->
$\frac{f(x + h) - f(x)}{h}$ ileri farkıyla yapılan sayısal gradyan denetimlerinde birbirine çok yakın sayıların çıkarılmasını cebirsel olarak ortadan kaldıramayız:

<!--en:5c938723-->
- **Optimal adım $h^\star = 2\sqrt{\frac{u|f(x)|}{|f''(x)|}}$:** Toplamı minimize etmek $\approx 2\sqrt{u|f(x)f''(x)|} \propto \sqrt{u}$ minimum hatasını verir ve biçimin basamaklarının yalnızca **yarısını** korur (`fp64` içinde $h^\star \approx 10^{-8}$ ile $\sim 8$ basamak; `fp32` içinde $h^\star \approx 5 \times 10^{-4}$ ile $\sim 3.5$ basamak).

<!--en:d8b0ba63-->
::: {.slide title="Saf Tek Geçişli Varyans Koşulluluğun Neden Karesini Alır?"}

<!--en:551086e2-5-->
[Yıkıcı Sadeleşme]{.kicker}

<!--en:5d8a02c6-->
Normalleştirme katmanları ve veri hatları sürekli olarak $s^2 = \frac{1}{N}\sum_{i=1}^N (x_i - m)^2$ örneklem varyanslarını hesaplar. $s$ yayılımı $|m|$ ortalamasına kıyasla küçük olduğunda problemin kendi doğal duyarlılığını ders kitabı tek geçişli formülüyle karşılaştırın:

<!--en:7e1f2f73-->
- **Varyans probleminin koşul sayısı:** Her girdiyi $|\delta_i| \le u$ ile $x_i \mapsto x_i(1 + \delta_i)$ biçiminde bozmak varyansı $\frac{2}{N}\sum_i (x_i - m)x_i\delta_i$ kadar değiştirir ve $\kappa_{\mathrm{var}} \le 2(1 + |m|/s) \approx 2|m|/s$ bağıl koşul sayısını verir. `fp64` ($u \approx 1.1 \times 10^{-16}$) içinde $m = 10^9, s = 1$ için problem $\approx 7$ doğru basamağa izin verir ($\kappa_{\mathrm{var}} u \approx 2 \times 10^{-7}$).

<!--en:ec042b93-->
- **$\frac{1}{N}\sum x_i^2 - m^2$ içinde yıkıcı sadeleşme:** İki terimin de büyüklüğü $\approx m^2 = 10^{18}$ iken farkları $s^2 = 1$ olduğundan çıkarmanın koşul sayısı $\frac{2m^2}{s^2} = 2 \times 10^{18} > 1/u$ olur; **koşul sayısının karesini alarak** tüm basamakları yok eder.

<!--en:91d77491-->
::: {.slide title="Welford Kararlı Tek Geçişli Varyans Özyinelemesi"}

<!--en:551086e2-6-->
[Yıkıcı Sadeleşme]{.kicker}

<!--en:125ddb9f-->
**Welford algoritması (1962)** tek bir akış geçişinde akan $m_k$ ortalamasını ve $M_k = \sum_{i=1}^k(x_i - m_k)^2$ merkezlenmiş kareler toplamını günceller:

<!--en:a2c70e62-->
- **Sıfır sadeleşme:** Her $d_k(x_k - m_k)$ artışı $m^2 = 10^{18}$ yerine $s^2 = O(1)$ ölçeğinde merkezlenmiş bir sapmadır ve optimal $O(u|m|/s)$ hatasına ulaşır.

<!--en:7488d29d-->
::: {.slide title="10⁹ Ortalamada Saf Varyans ve Welford Karşılaştırması"}

<!--en:551086e2-7-->
[Yıkıcı Sadeleşme]{.kicker}

<!--en:e8c2d166-->
$\mathcal{N}(10^9, 1)$ dağılımından çekilen $N = 10^5$ adet `fp64` örneği üzerinde saf tek geçişli $\mathbb{E}[x^2] - (\mathbb{E}[x])^2$ formülünü, Welford tek geçişli özyinelemesini ve iki geçişli referansı karşılaştırın:

<!--en:89ba5b2a-->
- $10^{18} \in [2^{59}, 2^{60})$ olduğundan komşu `fp64` sayıları birbirinden $2^{59-52} = 128$ uzaktadır; bu yüzden saf formül yalnızca $128$ sayısının tam katlarını döndürebilir (çoğunlukla $0$ veya negatif), buna karşılık Welford iki geçişli referansla $7+$ basamakta eşleşir.

<!--en:0fc65029-->
::: {.slide title="Toplama Sırası: Soldan Sağa ve İkili Ağaçlar"}

<!--en:c9e670ba-->
[Toplama Kararlılığı]{.kicker}

<!--en:78f4d6b4-->
Kayan nokta aritmetiğinde toplama birleşme özelliğine sahip değildir: $n$ sayıyı toplarken her terimin kaç yuvarlamadan geçeceğini biriktirme ağacı belirler:

<!--en:14671154-->
- **$0.1$ sayısının $10^7$ kopyasında soldan sağa toplam neden $+8.8\%$ sapar:** Akan `fp32` toplamı $2^{19} = 524{,}288$ sınırını aştığında ızgara aralığı $1/16 = 0.0625$ olur ve her $+0.1$ eklemesi iki ızgara adımına ($+0.125$) yukarı yuvarlanır. İkili toplama kısmi toplamları eşit ölçekte tutarak hata sınırını $O(n / \log_2 n)$ oranında keser.

<!--en:1edcf4ae-->
::: {.slide title="Doğrusal Sistemlerin Geometrik Koşulluluğu"}

<!--en:3243a144-->
[Matris Koşulluluğu]{.kicker}

<!--en:c2e6d914-->
$x_1 + x_2 = 2$ ve $x_1 + 1.0001\,x_2 = 2.0001$ denklemlerinin $\mathbf{x} = (1, 1)$ noktasında kesişen birbirine neredeyse paralel iki doğruyu temsil ettiği bir $\mathbf{A}\mathbf{x} = \mathbf{b}$ doğrusal sistemini çözmeyi ele alın:

<!--en:46f1c087-->
- **Aşırı duyarlılık:** $b_2$ değerini $+10^{-4}$ kadar bozmak ($3.5 \times 10^{-5}$ bağıl veri değişimi) kesişimi $\hat{\mathbf{x}} = (0, 2)$ noktasına kaydırarak **$100\%$ ileri hata** üretir.

<!--en:1e8ee805-->
- **İleri hata ve geri hata:** Özgün sistem için $\hat{\mathbf{x}} = (0, 2)$ çözümü $100\%$ **ileri hataya** sahiptir; oysa **geri hatası** ($\hat{\mathbf{x}}$ çözümünün tam olduğu en küçük bağıl veri bozulması) yalnızca $3.5 \times 10^{-5}$ düzeyindedir.

<!--en:8c973a5d-->
::: {.slide title="Geri Hata, Artıklar ve Geriye Doğru Kararlılık"}

<!--en:3243a144-2-->
[Matris Koşulluluğu]{.kicker}

<!--en:0cf9bcf7-->
$\mathbf{A}\mathbf{x} = \mathbf{b}$ için bir algoritmanın hesapladığı $\hat{\mathbf{x}}$ çözümü, $\omega = \|\Delta\mathbf{A}\|_2 / \|\mathbf{A}\|_2 = O(u)$ bağıl geri hatasıyla yakın bir $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ sisteminin tam çözümüyse bu algoritma **geriye doğru kararlıdır**:

<!--en:b0e85cb9-->
- **$\mathbf{r} = \mathbf{b} - \mathbf{A}\hat{\mathbf{x}}$ artığından geri hata için tam formül:**
  * $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ sağlayan her bozulma $\Delta\mathbf{A}\hat{\mathbf{x}} = \mathbf{b} - \mathbf{A}\hat{\mathbf{x}} = \mathbf{r}$ eşlemesini yapmalıdır; dolayısıyla $\|\mathbf{r}\|_2 \le \|\Delta\mathbf{A}\|_2\,\|\hat{\mathbf{x}}\|_2$ olur.
  * Kerte-bir $\Delta\mathbf{A}^\star = \frac{\mathbf{r}\hat{\mathbf{x}}^\top}{\|\hat{\mathbf{x}}\|_2^2}$ bozulması $\|\Delta\mathbf{A}^\star\|_2 = \frac{\|\mathbf{r}\|_2}{\|\hat{\mathbf{x}}\|_2}$ spektral normuyla eşitliğe ulaşır ve tam bağıl geri hatayı verir:
    $$\omega = \min_{(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}} \frac{\|\Delta\mathbf{A}\|_2}{\|\mathbf{A}\|_2} = \frac{\|\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\|_2}{\|\mathbf{A}\|_2\,\|\hat{\mathbf{x}}\|_2}$$

<!--en:95e29308-->
- **Çözücü kalitesi sertifikası:** Küçük bir $\omega \approx u$ bağıl artığı, ileri hata ne kadar büyük çıkarsa çıksın çözücünün işini makine hassasiyetinde yaptığını kanıtlar.

<!--en:5f2e81ea-->
::: {.slide title="İleri Hata Sınırı ve Kayıp Basamaklar Kuralı"}

<!--en:3243a144-3-->
[Matris Koşulluluğu]{.kicker}

<!--en:05b09151-->
$\omega = \frac{\|\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\|_2}{\|\mathbf{A}\|_2\|\hat{\mathbf{x}}\|_2}$ bağıl geri hatası ve $\kappa(\mathbf{A}) = \sigma_1/\sigma_d$ koşul sayısıyla:

<!--en:91de36b3-->
- **Pratik kayıp basamaklar kuralı:** Geriye doğru kararlı herhangi bir çözücü ($\omega \approx u$) için $\hat{\mathbf{x}}$ yaklaşık $\log_{10}(1/u) - \log_{10}\kappa(\mathbf{A})$ doğru ondalık basamak korur.

<!--en:2f446046-->
::: {.slide title="Hilbert Matrisinde Çözücüyü Aklama"}

<!--en:3243a144-4-->
[Matris Koşulluluğu]{.kicker}

<!--en:0c43be50-->
$H_{ij} = \frac{1}{i + j - 1}$ ile tanımlanan Hilbert matrisinde $\kappa(\mathbf{H})$, $O\big((1 + \sqrt{2})^{4n}/\sqrt{n}\big)$ hızıyla büyür. $\mathbf{H}\mathbf{x} = \mathbf{b}$ ($\mathbf{b} = \mathbf{H}\mathbf{1}$, gerçek çözüm $\mathbf{1}$) sistemini `fp64` ile tam rasyonel aritmetikte (`Fraction`) çözüp karşılaştırmak, basamakların gerçekte nerede kaybedildiğini ortaya koyar:

<!--en:2f88cc97-->
- $n = 12$ ($\kappa \approx 1.7 \times 10^{16}$) değerinde `np.linalg.solve` fonksiyonunun geri hatası $\omega \approx 10^{-16}$ düzeyindedir ve bellekte saklanan `fp64` sisteminin *tam* rasyonel çözümü bile $\mathbf{1}$ vektörünü $14\%$ ıskalar; bu da $30\%$ ileri hatayla aynı mertebededir: basamaklar daha $\mathbf{b} = \mathbf{H}\mathbf{1}$ çarpımı `fp64` biçimine yuvarlanırken kaybedilir.

<!--en:a3b5fe35-->
::: {.slide title="Normal Denklemler Neden κ(A) Değerinin Karesini Alır?"}

<!--en:db5e899a-->
[En Küçük Kareler Koşulluluğu]{.kicker}

<!--en:8f0b087a-->
Doğrusal en küçük kareler problemi $\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$ (tam sütun kerteli $\mathbf{A} \in \mathbb{R}^{n \times d}$) çözülürken $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ normal denklemlerini kurmak, tekil değerlerin karesini ($\sigma_i(\mathbf{A}^\top\mathbf{A}) = \sigma_i(\mathbf{A})^2$) ve dolayısıyla **koşul sayısının karesini** alır:

<!--en:294e5b76-->
- `fp64` biçiminde $\kappa(\mathbf{A}) = 10^6$ iken $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ sistemini çözmek $\kappa(\mathbf{A}^\top\mathbf{A}) = 10^{12}$ verir ve yalnızca $\sim 5$ basamak korur; oysa doğrudan $\mathbf{A}$ üzerinde çalışan SVD/QR (`np.linalg.lstsq`) $\sim 11$–$12$ basamak korur.

<!--en:11551a76-->
::: {.slide title="Ridge Düzenlileştirmesi Spektral Tabanı Yükseltir"}

<!--en:55a5d972-->
[Düzenlileştirme ve Koşulluluk]{.kicker}

<!--en:a4d05eeb-->
Bizzat $\kappa(\mathbf{A})$ çok büyük olduğunda hiçbir çözücü algoritması veri gürültüsünün büyütülmesini engelleyemez; problemi düzenlileştirmemiz gerekir. $\tfrac{\lambda}{2}\|\mathbf{w}\|_2^2$ eklemek, $\mathbf{A}^\top\mathbf{A}$ matrisinin her özdeğerini $\lambda > 0$ kadar yukarı kaydırır:

<!--en:254ef1e2-->
- **SVD süzgeç çarpanları:** $\mathbf{w}_0 = \mathbf{A}^+\mathbf{b}$ olmak üzere,
  $$\mathbf{w}_\lambda = \sum_{i=1}^d \frac{\sigma_i^2}{\sigma_i^2 + \lambda}\,(\mathbf{v}_i^\top\mathbf{w}_0)\,\mathbf{v}_i$$
  Ridge düzenlileştirmesi gürültülü yönleri ($\sigma_i^2 \ll \lambda$) sönümlerken güçlü yönleri ($\sigma_i^2 \gg \lambda$) korur.

<!--en:8880a73f-->
::: {.slide title="Ridge Düzenlileştirmesi Gradyan İnişini Aynı Anda Nasıl Hızlandırır?"}

<!--en:55a5d972-2-->
[Düzenlileştirme ve Koşulluluk]{.kicker}

<!--en:52db86eb-->
$\kappa(\lambda) = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$ koşul sayısı, *hem* doğrusal sistem çözümünün sayısal duyarlılığını *hem de* $\eta^\star = \frac{2}{L + \mu}$ adımında gradyan inişinin $k \le \big\lceil\frac{\kappa(\lambda)}{2}\log\frac{1}{\mathrm{tol}}\big\rceil$ yineleme sayısını belirler:

<!--en:74d63f4c-->
- Gerçek düzenlileştirilmemiş minimize edicisi $\mathbf{w}_0 = (1, 1)$ olan $\mathbf{A}^\top\mathbf{A} = \mathrm{diag}(1, 1000)$ bölüm ölçütümüzde $\lambda = 100$ seçmek, $\kappa$ değerini $1000$'den $10.9$'a düşürür ve gradyan inişi adımlarını $6{,}908$ değerinden $76$'ya indirir; bunun yanlılık bedeli ise yatık koordinatın $\frac{1}{1 + 100} \approx 0.0099$ süzgeç çarpanıyla küçülmesidir.

<!--en:3b09d6e8-->
::: {.slide title="Koşul Sayısı ve Gradyan İnişi Adımlarının Log–Log Ölçeklenmesi"}

<!--en:55a5d972-3-->
[Düzenlileştirme ve Koşulluluk]{.kicker}

<!--en:3f15247e-->
$\mathbf{A}^\top\mathbf{A} = \mathrm{diag}(1, 1000)$ üzerinde $\lambda$ değerini $10^{-2}$ ile $10^3$ arasında taramak, $10^{-6}$ bağıl hataya ulaşmak için gereken gradyan inişi yineleme sayısının üç büyüklük mertebesi boyunca $\kappa(\lambda) = \frac{1000 + \lambda}{1 + \lambda}$ değerini izlediğini gösterir:

<!--en:2144e451-->
- İki eğri log–log eksenlerde birbirine paralel kalır ve aralarında $\kappa$ birimi başına $\tfrac12\ln(10^6) \approx 6.9$ adımlık sabit çarpan bulunur.

<!--en:c7bfaa81-->
::: {.slide title="Kavram Kontrolü: Hassasiyet, Sadeleşme ve κ"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:0a026afb-->
Kayan nokta aritmetiği, yıkıcı sadeleşme ve koşulluluk konularındaki kavrayışınızı sınayın:

<!--en:a6d48ecb-->
1. Bir parametre $w = 1.0$ değerindedir ve gradyan inişi $\eta g = 10^{-3}$ büyüklüğünde bir güncelleme uygular. Bellekte saklanan parametre `bfloat16` ($p = 7$) biçiminde değişir mi? Peki ya `fp16` ($p = 10$) biçiminde?

<!--en:7ecff7c9-->
2. `fp64` ($u \approx 1.1 \times 10^{-16}$) biçiminde, ortalaması $m = 10^9$ ve standart sapması $s = 1$ olan veriler için tek geçişli $\frac{1}{N}\sum x_i^2 - m^2$ varyans formülü neden tamamen başarısız olurken Welford'un tek geçişli algoritması $\sim 7$ basamak korur?

<!--en:4fc68537-->
3. Bir $\mathbf{A}$ tasarım matrisinin koşul sayısı $\kappa(\mathbf{A}) = 10^6$ ve artığı sıfırsa, `fp64` ($\sim 16$ basamak) biçiminde $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ normal denklemleri ile QR/SVD yaklaşık kaç doğru ondalık basamak korur?

<!--en:334b7de8-->
**Yanıtlar:** **(1) `bfloat16`: Hayır.** $w = 1$ değerinden aşağı inmek için $|\eta g| > 2^{-p-2} = 2^{-9} \approx 0.00195 > 10^{-3}$ gerekir; dolayısıyla $\mathrm{fl}(1 - 10^{-3}) = 1$ olur. **`fp16`: Evet.** $1$'in altındaki eşiği $2^{-12} \approx 2.44 \times 10^{-4} < 10^{-3}$ olduğundan parametre $0.99902$ değerine adımlar. **(2)** Varyans probleminin koşul sayısı $\kappa_{\mathrm{var}} \approx 2|m|/s = 2 \times 10^9$ olduğundan `fp64` biçiminin $16$ basamağından $9$'u kaybolur (Welford $\sim 7$ basamak korur). Saf formül $m^2 = 10^{18}$ büyüklüğünde iki sayıyı birbirinden çıkararak koşul çarpanının karesini alır ve $2m^2/s^2 = 2 \times 10^{18} > 1/u$ düzeyine çıkarır (ızgara aralığı $128$). **(3) Normal denklemler** $\kappa$ değerinin karesini alarak $\kappa(\mathbf{A}^\top\mathbf{A}) = 10^{12}$ yapar ve kabaca $16 - 12 = \mathbf{4\text{ digits}}$ korur. **QR/SVD** ise doğrudan $\mathbf{A}$ ($\kappa = 10^6$) üzerinde çalışarak kabaca $16 - 6 = \mathbf{10\text{ digits}}$ korur.

<!--en:8090bf9d-->
::: {.slide title="Özet: Sayısal Kararlılık ve Koşulluluk"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:556b738b-->
| Olgu / görev | Saf / kararsız yol | Sayısal başarısızlık kipi | Kararlı algoritma / çözüm |

<!--en:8a100c9b-->
| **Düşük hassasiyetli güncellemeler** | `bf16`/`fp16` içinde doğrudan ağırlık güncellemesi | $|\eta g| < u\,2^e$ iken $\mathrm{fl}(w - \eta g) = w$ | `fp32` ana ağırlıklar + kayıp ölçekleme / stokastik yuvarlama |

<!--en:099e2547-->
| **Softmax ve log-sum-exp** | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ ve $\log\sum_j e^{z_j}$ | $z_i > 88.7$ (`fp32`) için $e^{z_i} \to \infty$ (`NaN`) | Maksimum kaydırma $c = \max_j z_j$: $\mathrm{lse}(\mathbf{z}) = c + \log\sum_j e^{z_j - c}$ |

<!--en:b76a3998-->
| **Çapraz entropi kaybı** | $-\log(\mathrm{softmax}(\mathbf{z})_y)$ | $p_y \to 0 \implies -\log p_y = \infty$ | Birleşik logit kaybı $(c - z_y) + \log\sum_j e^{z_j - c}$ |

<!--en:ef615e2b-->
| **Sıfır yakını ve varyans** | $\log(1 + x)$ ve $\frac{1}{N}\sum x_i^2 - m^2$ | Yıkıcı sadeleşme ($\kappa \to \kappa^2$) | `log1p(x)` ve Welford'un merkezlenmiş özyinelemesi $M_k = M_{k-1} + d_k(x_k - m_k)$ |

<!--en:9b6958c0-->
| **Büyük dizi toplamları** | Soldan sağa döngü $\sum_{i=1}^n x_i$ | Hata doğrusal büyür: $(n-1)u\sum |x_i|$ | İkili ağaç toplamı ($u\log_2 n\sum|x_i|$) veya Kahan telafisi |

<!--en:8e5ede0c-->
| **En küçük kareler ve ridge** | Normal denklemler $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ | Koşul sayısının karesini alır: $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ | QR/SVD (`lstsq`) + ridge sönümlemesi $\kappa = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$ |
