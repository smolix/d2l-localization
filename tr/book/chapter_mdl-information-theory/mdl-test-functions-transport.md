<!--en:cf1ba284-->
# Test Fonksiyonları ve Taşıma

<!--en:ba6476bb-->
Örnekleri veriyi ıskalayan bir model bir f-ıraksamasından hiçbir şey öğrenemez: ayrık destekler üzerinde bu ailenin her üyesi bir sabite indirgenir (:numref:`sec_mdl-f-divergences`) ve bir sabitin gradyanı sıfırdır. Bu tanı uç bir örnekten, iki nokta kütlesinden gelmişti. Gerçek dağılımların ise genellikle bir yayılımı vardır: iki Gauss dağılımı kuyrukları hiçbir zaman sıfıra ulaşmadığından her yerde örtüşür. Küçük bir örtüşme gradyanı geri getirir mi? Üstelik f-ıraksamaları omuzlarımıza pratik bir yük de bırakmıştı: ham örneklemlerin doğrudan vermediği $p/q$ yoğunluk oranına dayandıklarından, yalnızca ıraksamayı tahmin etmek için bile bir eleştirmen ağı eğitmek zorunda kalmıştık (:numref:`sec_mdl-f-gan-dual`). Hiç eleştirmen kullanmadan yalnızca örneklemlerden iki dağılımı karşılaştırabilir miyiz?

<!--en:72dc0f38-->
İlk soruyu sayılarla yanıtlamak için veri dağılımı $P = \mathcal{N}(0, 1)$, model ise $d$ modelin tek parametresi olmak üzere aynı çan eğrisinin $d$ standart sapma kaydırılmış hali olan $Q = \mathcal{N}(d, 1)$ olsun. Aşağıda gerekli kütüphaneleri içe aktardıktan sonra :numref:`tab_mdl-point-mass-table` içindeki beş karşılaştırmayı bu çift üzerinde, eğitim sırasında modelin alacağı gradyanlar olan $d$ değişkenine göre eğimleriyle birlikte hesaplıyoruz. Kodda kullanılan formüller önceki bölümde ve bu bölümde türetilir; şimdilik yalnızca başlangıç tablosu diyeceğimiz yazdırılan sayılara odaklanın.

<!--en:5c8f20c6-->
İki Gauss dağılımı birbirinden yarım standart sapma uzaktayken beş eğimin tamamı $0.1$ ile $1$ arasında yer alır; dolayısıyla bu amaçların her biri modeli etkili biçimde eğitebilir. Ne var ki $d = 8$ düzeyine gelindiğinde Jensen-Shannon ıraksaması $0.693$ değerinde, toplam değişim ise $1.000$ değerinde doyuma ulaşmıştır (ayrık nokta kütlelerinde gördüğümüz aynı $\log 2$ ve $1$ sabitleri) ve her iki eğim de kabaca $10^{-4}$ düzeyine düşmüştür. Örtüşen kuyruklar bunları kurtarmaz. KL ıraksaması hâlâ bizzat $d$ değerine eşit sağlıklı bir eğime sahiptir, ancak bu yalnızca bir Gauss modelinin her veri noktasına pozitif yoğunluk atamasından kaynaklanır; örnekleri düşük boyutlu bir yüzey üzerinde yatan örtük bir üreticinin böyle bir yoğunluğu yoktur. Geriye nokta kütleleri için bilgilendirici kalan iki uzaklık kalır. $\textrm{MMD}^2$ başlangıçta büyür, ancak $d = 8$ düzeyinde duraksayarak $10^{-4}$ altında bir eğimle $1.155$ değerine ulaşır. Yalnızca $W_1$ doğrusal kalır ve her ayrıklıkta $1$ eğimiyle $d$ değerine eşit olur.

<!--en:2ac64249-->
Ne MMD ne de $W_1$, $p/q$ yoğunluk oranına dayanır. Bunun yerine MMD, $P$ ve $Q$ dağılımlarının bir fonksiyonlar sınıfının *ortalamasını* nasıl aldığını karşılaştırır: ortalamalar doğrudan örneklemlerden tahmin edilebilir ve fonksiyon sınıfı seçimi iki dağılımın yararlı bir sinyal üretmeye devam ederken birbirinden ne kadar uzaklaşabileceğini belirler. $W_1$ ise geometrik bir soruyla başlar: bir dağılımı diğerine dönüştürmek için olasılık kütlesi ne kadar yol katetmelidir? Şaşırtıcı biçimde bunun da bir ortalamalar karşılaştırması olduğu ortaya çıkar. Bu bölümün geri kalanını iki sonuç düzenler. Sabit bir öznitelikler kümesi üzerinde ortalamaların karşılaştırılması, eğitilecek yardımcı bir ağ gerektirmeyen kapalı bir biçime sahiptir. Öte yandan kütle taşımanın en küçük maliyeti, eğimi en fazla bir olan fonksiyonlar üzerindeki en büyük ortalama farkına eşittir; bu da Wasserstein GAN'ın (:numref:`sec_gan_objectives`) arkasındaki dualitedir. Bölüm boyunca $P$ veriyi, $Q$ modeli gösterir ve gerçel doğru üzerindeki somut örneklerle çalışırız.

<!--en:acd77795-->
## İntegral Olasılık Metrikleri ve MMD

<!--en:c14a36c7-->
### Test Fonksiyonu Sınıfları

<!--en:58935604-->
Toplam değişim gerçek bir metriktir, ancak başlangıç tablosunda yine de düzleşmişti. Değişimsel biçimi hem bunun neden yaşandığını hem de nasıl düzeltileceğini açıklar: toplam değişim, herhangi bir $A$ olayının olasılığı üzerinde $P$ ile $Q$ arasındaki en büyük uyuşmazlıktır (:numref:`sec_mdl-tv-pinsker`), yani $\textrm{TV}(P, Q) = \sup_A |P(A) - Q(A)|$. Bir olayın olasılığı kendi gösterge fonksiyonunun beklentisinden ibaret olduğundan toplam değişim, iki ortalama arasındaki farkın bir fonksiyonlar sınıfı üzerinden alınan supremumudur. Bizi gösterge fonksiyonlarıyla sınırlı kalmaya zorlayan hiçbir şey yoktur. Herhangi bir $g$ *test fonksiyonları* sınıfı $\mathcal{G}$ verildiğinde **integral olasılık metriği** (IPM) :cite:`Muller.1997` şöyle tanımlanır:

<!--en:9e6ee49b-->
$\mathcal{G}$ sınıfını uzaydaki noktaları puanlayan bir denetçiler kurulu gibi düşünün; IPM, kuruldaki herhangi bir denetçinin açığa çıkarabildiği en büyük ortalama puan farkını raporlar. Ele aldığımız her sınıf simetriktir; yani $g$, $\mathcal{G}$ içinde olduğunda $-g$ de onun içindedir, böylece fark her zaman negatif değildir ve $P$ ile $Q$ açısından simetriktir. IPM'nin "metrik" sözcüğünün vaat ettiği üzere yalnızca $P = Q$ olduğunda sıfırlanıp sıfırlanmayacağı, $\mathcal{G}$ sınıfının birbirinden farklı herhangi iki dağılımı ayırt edecek kadar zengin olup olmamasına bağlıdır. :numref:`sec_mdl-f-gan-dual` içindeki eleştirmen de benzer bir denetim rolü üstlenmişti, ancak kritik bir farkla: $D_f(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ değişimsel sınırında $f^*$ dışbükey eşleniği, kısıtsız bir $T$ eleştirmenini kendiliğinden dizginler. Bir IPM'de ise $g$ fonksiyonunun hem $P$ hem de $Q$ altında doğrudan ortalaması alınır; dolayısıyla $\mathcal{G}$ sınıfına üye olması dışında $g$ üzerinde hiçbir kısıt yoktur. Bu nedenle her şey doğru sınıfı seçmeye bağlıdır.

<!--en:7f5ae241-->
Burada üç fonksiyon sınıfı ön plana çıkar:

<!--en:71e2bcd7-->
- $|g| \leq \tfrac{1}{2}$ koşulunu sağlayan sınırlı fonksiyonlar toplam değişimi yeniden verir. Bir gösterge fonksiyonundan $\tfrac{1}{2}$ çıkarılması bu sınırı sağlar, sabit terim ortalamalar farkında sadeleşir ve $g = \tfrac{1}{2}\,\textrm{sign}(p - q)$ supremuma ulaşır.

<!--en:47ad212c-->
- Sabit bir öznitelikler kümesinde doğrusal olan fonksiyonlar, bir sonraki adımda kuracağımız **maksimum ortalama uyuşmazlığı** (MMD) :cite:`Gretton.Borgwardt.Rasch.ea.2012` verir.

<!--en:7458ca3c-->
- Eğimi en fazla bir olan fonksiyonlar, :numref:`sec_mdl-optimal-transport` içinde ayrıntılı olarak incelenen Wasserstein uzaklığını verir.

<!--en:0a9528e8-->
Neden her seferinde olası en geniş $\mathcal{G}$ sınıfını seçmeyelim? Yararlı bir sınıf birbiriyle yarışan iki gereksinimi karşılamalıdır ve $\mathcal{G}$ sınıfını aşırı büyütmek ilkini bozar. Birincisi, örneklem ortalamaları gerçek beklentileri izlemelidir. Örneklemler yoğunluk oranına gerek kalmadan beklentileri doğrudan tahmin etmemizi sağlasa da aşırı zengin bir denetçiler kurulu sonlu örneklemler arasında her zaman sahte farklar bulacaktır. Örneğin *aynı* sürekli dağılımdan çekilen $1{,}000$ noktalık bağımsız iki örneklem hiçbir ortak nokta paylaşmaz. İlk örneklemin gösterge fonksiyonu ilk örneklemde ortalama $1$, ikincisinde $0$ değerini alır; dolayısıyla $P$ ile $Q$ özdeş olsun ya da olmasın deneysel toplam değişim $1$ çıkar. Bundan kaçınmak için $\mathcal{G}$, bu tür sivri uçlu fonksiyonları dışlayacak kadar küçük veya düzgün olmalıdır.

<!--en:3042f47c-->
İkincisi, $P$ ile $Q$ birbirinden uzaklaştıkça fark büyümeye devam etmelidir; bu da $\mathcal{G}$ sınıfının uzaklıkla büyüyen fonksiyonlar içermesini gerektirir. Toplam değişimde böyle fonksiyonlar yoktur: test fonksiyonları $\tfrac{1}{2}$ ile sınırlı olduğundan fark hiçbir zaman $1$ değerini aşamaz. En büyük uyuşmazlık $\{p > q\}$ olayında gerçekleşir; başlangıç tablosundaki iki Gauss dağılımı için bu olay $x < d/2$ yarı doğrusudur. Bu yarı doğrunun olasılığını her iki Gauss dağılımı altında hesaplamak, $\Phi$ standart normal birikimli dağılım fonksiyonu (CDF) olmak üzere $\textrm{TV} = \Phi(d/2) - \Phi(-d/2) = 2\Phi(d/2) - 1$ verir. Bu değer $d = 4$ noktasında $0.954$ düzeyine ulaşır ve $d = 8$ noktasında $1$'e $10^{-4}$ kadar yaklaşır. Bir basamak fonksiyonu iki çan eğrisini neredeyse tamamen ayırdıktan sonra bunları birbirinden daha da uzaklaştırmak puanı neredeyse hiç değiştirmez. Toplam değişim her iki gereksinimde de başarısız olur; sıradaki iki sınıfımızı da bu iki ölçüte göre değerlendireceğiz.

<!--en:ea07253b-->
### Ortalama Öznitelikler ve Çekirdekler

<!--en:de983e31-->
Olası en küçük denetçiler kurulundan başlayarak ve her adımı aynı ortalamayı paylaşıp varyansları farklılaşan tek bir çift üzerinde, yani $P = \mathcal{N}(0, 1)$ ile $Q = \mathcal{N}(0, 4)$ karşılaştırmasında sınayarak sıfırdan daha iyi bir sınıf inşa edelim.

<!--en:a723c7ac-->
En yalın seçimle, $|w| \leq 1$ koşulunu sağlayan doğrusal $g(x) = w\, x$ test fonksiyonlarıyla başlayalım. Burada $\mathbb{E}_P g - \mathbb{E}_Q g = w\,(\mathbb{E}_P X - \mathbb{E}_Q X)$ olduğundan $|w| \leq 1$ üzerinden supremum almak iki ortalama arasındaki uzaklık olan $|\mathbb{E}_P X - \mathbb{E}_Q X|$ değerini verir. Bu kurul varyansa karşı kördür ve test çiftimiz üzerinde $0$ raporlar.

<!--en:611c687f-->
Konumun yanı sıra yayılımı da görmek için ikinci bir öznitelik ekleyelim. $\boldsymbol{\varphi}(x) = (x, x^2)$ öznitelik gönderimini tanımlayalım ve $\|\mathbf{w}\| \leq 1$ ile $g(x) = \mathbf{w}^\top \boldsymbol{\varphi}(x)$ doğrusal birleşimlerini alalım. $P$'nin *ortalama özniteliği* için $\mathbf{m}_P = \mathbb{E}_P[\boldsymbol{\varphi}(x)]$ (ve benzer biçimde $Q$ için $\mathbf{m}_Q$) yazarsak ortalamalar arasındaki fark $\mathbb{E}_P g - \mathbb{E}_Q g = \mathbf{w}^\top(\mathbf{m}_P - \mathbf{m}_Q)$ olur. Cauchy-Schwarz eşitsizliği gereği doğrusal bir fonksiyonun birim yuvar üzerindeki maksimumu, katsayı vektörünün Öklid normundan ibarettir:

<!--en:d370aecb-->
Dolayısıyla MMD, $P$ ile $Q$ dağılımlarının ortalama öznitelik vektörleri arasındaki uzaklıktır ve supremum tamamen ortadan kalkmıştır. Test çiftimiz üzerinde ortalama öznitelikler $\mathbf{m}_P = (0, 1)$ ve $\mathbf{m}_Q = (0, 4)$ olup $\textrm{MMD}^2 = 0^2 + 3^2 = 9$ verir: karşılaştırma artık hem ortalamalardaki hem de ikinci momentlerdeki farkları yakalar.

<!--en:f7bcd665-->
Şimdi karesel normu açalım. İki beklentinin çarpımı bağımsız çekilişler üzerindeki çarpımın beklentisine eşit olduğundan bağımsız $x, x' \sim P$ için $\|\mathbf{m}_P\|^2 = \mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$ yazabiliriz. Aynı işlemi bağımsız $y, y' \sim Q$ ve çapraz terim için yaptığımızda $\|\mathbf{m}_P - \mathbf{m}_Q\|^2 =
\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle +
\mathbb{E}\langle\boldsymbol{\varphi}(y), \boldsymbol{\varphi}(y')\rangle -
2\,\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(y)\rangle$ elde ederiz. $\boldsymbol{\varphi}(x)$ özniteliklerinin hiçbir yerde tek başına görünmediğine, yalnızca iç çarpımlarının yer aldığına dikkat edin. $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$ **çekirdeğini** tanımladığımızda şunu elde ederiz:

<!--en:e9f8e003-->
Bu ifadenin doğrudan bir geometrik okuması vardır: ilk iki terim $P$ *içindeki* ve $Q$ *içindeki* ortalama benzerliği ölçerken üçüncü terim ikisi *arasındaki* benzerliği ölçer. $P$ ve $Q$ çekilişleri birbirine karıştığında örneklem içi ve örneklemler arası benzerlikler eşleşir ve üç terim birbirini götürür; ayrık kümelere bölündüklerinde ise grup içi terimler baskın çıkar. İlk adımımız $k(x, x') = x x'$ *doğrusal çekirdeğine*, ikinci adımımız ise $k(x, x') = x x' + x^2 x'^2$ *ikinci dereceden çekirdeğine* karşılık gelir.

<!--en:abaae335-->
İkinci dereceden çekirdeğin bile hâlâ bir kör noktası vardır: aynı ortalama ve varyansa sahip herhangi iki dağılımın uzaklığı sıfır çıkar. $x^3$, ardından $x^4$ ve benzerlerini eklemenin sonu gelmezdi. Bu nedenle belirleyici adım, sonlu bir öznitelik listesi yazmaksızın çekirdeği doğrudan bir benzerlik ölçüsü olarak seçmektir. $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ *RBF çekirdeği*, birbirine yaklaşık bir $\ell$ *uzunluk ölçeği* kadar yakın olan iki noktayı benzer kabul eder. Onu doğrudan seçmiş olsak da yine bir öznitelikler iç çarpımıdır: ifadeyi $e^{-x^2/(2\ell^2)}\, e^{-x'^2/(2\ell^2)}\, e^{x x'/\ell^2}$ biçiminde çarpanlarına ayırıp son çarpanı kuvvet serisine açmak, $j = 0, 1, 2, \ldots$ için hızla azalan ağırlıklara sahip her mertebeden sönümlü tekterimliler olan sonsuz sayıdaki $\varphi_j(x) = x^j e^{-x^2/(2\ell^2)} / (\ell^j \sqrt{j!})$ özniteliği üzerinden bir iç çarpımı açığa çıkarır. Kurulumuz artık sonsuz sayıda denetçi içerir; buna karşın kararını hesaplamak hâlâ yalnızca :eqref:`eq_mdl-mmd2` içindeki üç ortalamayı gerektirir. $\mathbb{R}^n$ uzayında $(x - x')^2$ yerine $\|x - x'\|^2$ koymamız yeterlidir ve başka hiçbir şey değişmez.

<!--en:fdf78b6e-->
Bu çekirdekle hiçbir kör nokta kalmaz: ancak ve ancak $P = Q$ olduğunda $\textrm{MMD}(P, Q) = 0$ olur :cite:`Gretton.Borgwardt.Rasch.ea.2012` ve RBF-MMD gerçek bir metriğe dönüşür. Bu özelliğe sahip çekirdeklere *karakteristik* çekirdek denir; doğrusal ve ikinci dereceden çekirdekler karakteristik değildir.

<!--en:97a5dc91-->
Gauss dağılımları için RBF beklentilerini kapalı biçimde hesaplayabiliriz. $Z \sim \mathcal{N}(\mu, s^2)$ ise standart bir Gauss integrali şunu verir:

<!--en:c42c8d9d-->
Bağımsız iki Gauss değişkeninin farkı, varyanslarının toplamına sahip yeni bir Gauss değişkeni olduğundan :eqref:`eq_mdl-mmd2` içindeki her üç terimi de doğrudan okuyabiliriz. $\ell = 1$ düzeyinde $\mathcal{N}(0, 1)$ ile $\mathcal{N}(0, 4)$ test çiftimiz üzerinde $x - x'$, $y - y'$ ve $x - y$ farklarının üçü de sıfır ortalamaya ve sırasıyla $2$, $8$ ve $5$ varyanslarına sahiptir; buradan $\textrm{MMD}^2 = 3^{-1/2} + 9^{-1/2} - 2 \cdot 6^{-1/2} \approx 0.094$ elde edilir. Başlangıç tablosundaki kaydırılmış iki Gauss dağılımı için aynı integral $\tfrac{2}{\sqrt{3}}\big(1 - e^{-d^2/6}\big)$ sonucunu verir (Alıştırma :exref:`ex_mdl-divergences-distances-q-mathcaln-delta`a). :numref:`tab_mdl-point-mass-table` içindeki nokta kütlelerinde ise alınacak hiçbir ortalama yoktur ve :eqref:`eq_mdl-mmd2` doğrudan o tablonun dördüncü satırıyla örtüşen $1 + 1 - 2k(0, d) = 2 - 2e^{-d^2/2}$ değerini verir. Her iki durumda da yalnızca çapraz terim $d$ uzaklığına bağlıdır ve $d$ birkaç uzunluk ölçeğini aştığında hızla sönümlenir. Fark bu nedenle düzleşir ve ikinci gereksinimimizde başarısız olur: bir RBF denetçisi düzgündür ama miyoptur.

<!--en:0ee0f0d4-->
### Örneklemlerden Tahmin

<!--en:4a747d74-->
Bir çekirdeğin parladığı yer ilk gereksinimimizdir: örneklemlerden güvenilir tahmin. $P$ ve $Q$ dağılımlarından sonlu örneklemler verildiğinde :eqref:`eq_mdl-mmd2` içindeki her beklenti nokta çiftleri üzerinde bir ortalamaya dönüşür. Yansız bir tahmin edici elde etmek amacıyla :cite:`Gretton.Borgwardt.Rasch.ea.2012`, bir noktayı kendisiyle eşleştiren ve aksi halde örneklem içi ortalamaları yukarı doğru yanlı kılacak olan köşegen terimlerini dışarıda bırakırız. Aşağıda bu tahmin ediciyi, anakütle değerlerini az önce $0$, $9$ ve $0.094$ olarak hesapladığımız doğrusal, ikinci dereceden ve RBF çekirdekleri altında $\mathcal{N}(0, 1)$ dağılımından $N = 1{,}000$ çekiliş ve $\mathcal{N}(0, 4)$ dağılımından $1{,}000$ çekiliş üzerinde değerlendiriyoruz. RBF çekirdeği için iki ek çifti daha sınıyoruz: $\mathcal{N}(0, 1)$ dağılımından ikinci bir bağımsız örneklem (anakütle değeri $0$) ve $\mathcal{N}(0.5, 1)$ dağılımından kaydırılmış bir örneklem (başlangıç tablosunda anakütle değeri $0.047$). Amacımız örneklem tahminlerinin bu anakütle değerlerini ne kadar sıkı izlediğini görmektir.

<!--en:bcfb3752-->
İki ortalama eşleştiğinden doğrusal çekirdek sıfıra yakın bir sayı döndürür. Açıkçası yansız tahmini, iki örneklem ortalamasının karesel farkından bu farkın varyans tahmininin, yani kabaca $(1 + 4)/1{,}000 = 0.005$ değerinin çıkarılmasına eşittir; sonuç olarak nadiren $-0.005$ değerinin çok altına inerken yaklaşık yirmi çalıştırmadan biri $+0.015$ düzeyini aşar. Dördüncü kuvvetler örnekleme gürültüsünü büyüttüğünden ikinci dereceden çekirdek artı eksi $3$ payla $9$ yakınına düşer. RBF çekirdeği altında tahmin, varyansı kaydırılmış çift için kabaca $0.094 \pm 0.03$ ve ortalaması kaydırılmış çift için $0.047 \pm 0.02$ olur; yani örnekleme hatası sinyalin fark edilir bir kesrini oluşturabilir. Buna karşılık *aynı* $\mathcal{N}(0, 1)$ dağılımından çekilen iki bağımsız örneklem arasında RBF tahmini olağanüstü sıkıdır: üç ortalamadaki birinci mertebe örnekleme hataları birbirini götürdüğünden sıfırın binde birkaçı yakınında kalır (ve zaman zaman hafifçe altına iner). Toplam değişimin aynı dağılımdan gelen iki örneklem arasında $1$ gibi sahte bir fark raporladığı yerde RBF çekirdeği hiçbir fark görmez.

<!--en:ba61cbad-->
Özetle RBF tahmin edicisi, sıfırdan farklı bir açığı ölçerken nispeten büyük bir hataya sahip olsa da $P = Q$ olduğunda olağanüstü bir kesinlik sunar. Bu özellik onu güçlü bir *iki örneklem testi* haline getirir: örneklem başına $1{,}000$ noktayla yüzde birkaç düzeyindeki bir RBF $\textrm{MMD}^2$ değeri bile, tek bir eleştirmen eğitmeden veya tek bir yoğunluk hesaplamadan elde edilen iki dağılımın farklı olduğuna dair güçlü bir kanıttır.

<!--en:f9a67e01-->
### Tanık Fonksiyon

<!--en:df6f7e84-->
Bir IPM supremum olarak tanımlandığından en büyük farka gerçekte hangi test fonksiyonunun ulaştığını sormak doğaldır. MMD için :eqref:`eq_mdl-mmd-features` içindeki supremuma $\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$ ile ulaşılır. **Tanık** olarak bilinen ortaya çıkan test fonksiyonu $g^\star(x) \propto \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}(x)\rangle = \mathbb{E}_P[k(x, X)] - \mathbb{E}_Q[k(x, Y)]$ biçimindedir ve yine yalnızca çekirdek değerlendirmeleri gerektirir. Kaydırılmış $\mathcal{N}(0, 1)$ ve $\mathcal{N}(0.5, 1)$ Gauss dağılımlarımız için iki yoğunluk $x = 0.25$ noktasına göre birbirinin ayna görüntüsüdür; dolayısıyla anakütle tanığı tam $0.25$ noktasında işaret değiştirir. Aşağıda örneklemlerimizden bir ızgara üzerinde tanığı tahmin ediyor ve iki yoğunlukla yan yana çiziyoruz. Ayrıca ölçeklenmemiş $g = \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}\rangle$ tanığı için $\|\mathbf{m}_P - \mathbf{m}_Q\|^2 = \textrm{MMD}^2$ değerine eşit olan ve burada öz-çiftler dahil edilerek tahmin edilen $\mathbb{E}_P g - \mathbb{E}_Q g$ farkını da yazdırıyoruz.

<!--en:fe350ea2-->
Beklendiği üzere tanık, $P$'nin daha yüksek yoğunluğa sahip olduğu yerde pozitif, $Q$ dağılımının daha yüksek yoğunluğa sahip olduğu yerde negatiftir ve $x = 0.25$ yakınında sıfırı keser (örneklem başına $1{,}000$ noktayla kesişim noktası çalıştırmalar arasında onda bir ya da iki oynar). Yazdırılan fark önceki hücredeki yansız tahminle yaklaşık $0.001$ hata payı içinde örtüşür; aradaki küçük uyuşmazlık öz-çiftlerden kaynaklanır.

<!--en:02706763-->
Tanık çiziminin kuyrukları kesişim noktasından bile daha önemli bir gerçeği gözler önüne serer. Bir üretici model $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$ farkını küçültmek için örneklerinin her birini $g$ boyunca yokuş yukarı itmelidir; dolayısıyla bir model örneğinde tanığın eğimi o örneğin aldığı gradyan sinyalidir. İki çan eğrisinin arasında tanık diktir ve veriye doğru güçlü bir çekim sağlar. Ne var ki kuyruklarda birkaç uzunluk ölçeği açıldığında tanık sıfıra düzleşir ve uzaktaki herhangi bir model örneğini neredeyse tamamen gradyansız bırakır. Başlangıç tablosunun $\textrm{MMD}^2$ sütununu tek bir örneğin bakış açısından görüyoruz.

<!--en:62baba5f-->
Bu nedenle sabit çekirdekli MMD uygulamada iki ayrı rol üstlenir: parametrik olmayan bir iki örneklem testi ve üretici modeller için çekişmeli optimizasyondan kaçınan bir eğitim amacı :cite:`Li.Swersky.Zemel.2015`. Örneğin görüntü üreticilerini değerlendirmek üzere kullanılan çekirdek Inception uzaklığı (:numref:`sec_dcgan`), kübik bir çekirdekle derin görüntü özniteliklerine uygulanan yansız MMD tahmin edicisinden ibarettir. $\ell$ uzunluk ölçeğini özenle seçmek yaşamsaldır: $\ell = 1$ değerinde $d = 8$ noktasındaki eğim $7 \times 10^{-5}$ düzeyine çökmüştü (Alıştırma :exref:`ex_mdl-divergences-distances-q-mathcaln-delta`b daha geniş ölçekleri inceler). Uygulamada genellikle $\ell$ değeri örnekler arasındaki ikili uzaklıkların ortancasına ayarlanır veya :numref:`sec_gan_objectives` içinde bir GAN *üreticisini* MMD ile eğitirken kullanılan stratejide olduğu gibi birden çok uzunluk ölçeği boyunca RBF çekirdekleri toplanır.

<!--en:6da0e5db-->
## Optimal Taşıma ve Wasserstein Uzaklığı

<!--en:df8d0bff-->
Başlangıç tablosunun bir sütunu hiçbir zaman düzleşmedi. $W_1$, f-ıraksamalarının yok saydığı ve sabit bir çekirdeğin yalnızca yerel olarak görebildiği altta yatan uzayın geometrisini hesaba kattığı için $1$ değerinde sabit bir eğimi korudu. $W_1$ altında $\delta_{0.01}$ nokta kütlesi $\delta_0$ nokta kütlesine yakındır; çünkü kütlesinin yalnızca $0.01$ kadar yol katetmesi yeterlidir. Bu düşünce 1781 yılına, Gaspard Monge'un bir toprak yığınını eşit hacimli bir çukura en az toplam işle nasıl taşıyacağını sorduğu probleme uzanır. Söz konusu en küçük iş, iki dağılımın birbirinden ne kadar uzak olduğunun doğal bir ölçüsüdür.

<!--en:62e979c0-->
### Taşıma Planları

<!--en:e63a891a-->
Gerçel doğrunun $0, 1, \ldots, 5$ olmak üzere altı noktası üzerinde desteklenen ve :numref:`fig_mdl-ot-transport-plan` içindeki sol üst panelde gösterildiği gibi $P$ dağılımının solda, $Q$ dağılımının ise sağda yoğunlaştığı iki ayrık dağılımı ele alalım. $P$ dağılımını $Q$ biçimine dönüştürmek için her $x$ kaynağından her $y$ hedefine ne kadar kütle taşınacağını belirtmemiz gerekir. Böyle bir *taşıma planı*, marjinalleri $P$ ve $Q$ olan $(x, y)$ çiftleri üzerinde bir $\gamma$ bileşik dağılımıdır: her $x$ noktasından ayrılan toplam kütle $P(x)$ değerine, her $y$ noktasına ulaşan toplam kütle ise $Q(y)$ değerine eşittir. Olasılık teorisinde bir taşıma planına $P$ ile $Q$ dağılımlarının *eşleşmesi* de denir. **Wasserstein-1 uzaklığı** (toprak taşıyıcı uzaklığı olarak da bilinir), geçerli tüm planlar üzerinden katedilen en küçük beklenen uzaklıktır. $\mathbb{R}^n$ üzerinde sonlu birinci momentlere sahip $P$ ve $Q$ dağılımlarının tüm eşleşmelerinin kümesini $\Pi(P, Q)$ ile gösterirsek,

<!--en:7ac359f7-->
Alt indisteki $1$, uzaklığın birinci kuvvetine işaret eder; birazdan karesel uzaklık sürümü olan $W_2$ ile karşılaşacağız. İki nokta kütlesi $\delta_0$ ile $\delta_d$ arasında tüm kütleyi $0$'dan $d$'ye taşıyan tek bir olası plan vardır; bu nedenle $d \neq 0$ için $\pm 1$ gradyanıyla $W_1(\delta_0, \delta_d) = |d|$ olur. Başlangıç tablosundaki kaydırılmış iki Gauss dağılımı için her noktayı $d$ kadar ötelemek $d$ maliyetli geçerli bir plandır ve her $\gamma$ eşleşmesi için $\mathbb{E}_\gamma|x - y| \geq |\mathbb{E}_\gamma[x - y]| = d$ olduğundan hiçbir plan daha iyisini yapamaz. Her iki durumda da $W_1$ bizzat $d$ ayrıklığını geri kazanarak f-ıraksamalarının yoksun olduğu temiz gradyan sinyalini sağlar.

<!--en:ea3eaca1-->
![Doğru üzerinde taşıma. Sol üst: altı nokta üzerindeki iki dağılım arasında bir taşıma planı; her şerit, taşınan kütleyle orantılı bir genişlikle $P$ dağılımının bir noktasından (üst) $Q$ dağılımının bir noktasına (alt) kütle taşır. Sol alt: $P$ ve $Q$ dağılımlarının CDF'leri; aralarındaki taralı alan $1.7$ değerindedir. Sağ: aralarında $d$ uzaklık bulunan iki nokta kütlesi için nat birimindeki Jensen-Shannon ıraksaması $\log 2$ düzeyinde düz kalırken $x$ birimindeki $W_1$ uzaklığı $d$ ile doğrusal büyür.](../img/mdl-it-ot-transport-plan.svg)

<!--en:56cebc27-->
### Kantorovich-Rubinstein Dualitesi

<!--en:b28f6b41-->
Hesaplamalı bir reçete olarak :eqref:`eq_mdl-w1-primal` göz korkutucu görünür: örneklemlerden parametrelemesi bile zahmetli olan $\gamma$ bileşik dağılımları üzerinden en küçükleme yapar. Sonlu nokta kümeleri üzerinde ise bu ifade tanıdık bir optimizasyon problemidir: bir doğrusal program. Bilinmeyenler planın elemanlarıdır ve hem taşıma maliyeti hem de marjinal kısıtlar bu elemanlar cinsinden doğrusaldır. Her doğrusal programın, kendi kısıtlarına ait çarpanlar üzerinden en büyükleme yapan bir *dual* problemi vardır (:numref:`subsec_mdl-dual-problem`). Optimal taşımada dual problem bileşik dağılımlar üzerindeki aramayı tek bir fonksiyon üzerinden en büyüklemeyle değiştirir ve $W_1$ uzaklığını derin öğrenmede uygulanabilir kılan tam olarak bu yeniden formülasyondur.

<!--en:48bd65fc-->
**Önerme (Kantorovich-Rubinstein dualitesi).** *$\mathbb{R}^n$ üzerinde sonlu birinci momentlere sahip $P$ ve $Q$ dağılımları için,*

<!--en:fdaf3b32-->
*burada supremum, her $x, y$ için $|g(x) - g(y)| \leq \|x - y\|$ koşulunu sağlayan tüm 1-Lipschitz $g$ fonksiyonları üzerinden alınır.*

<!--en:55b965d2-->
Eşleşmeler üzerindeki bir infimum tek bir test fonksiyonu üzerinde bir supremuma dönüşmüştür: $W_1$, daha önce sözünü verdiğimiz üçüncü sınıf olan eğimi en fazla $1$ olan fonksiyonlar üzerindeki :eqref:`eq_mdl-ipm-def` IPM tanımının ta kendisidir. Bir 1-Lipschitz denetçi ani sıçramalar yapamaz; bu yüzden bir gösterge fonksiyonunun yaptığı gibi tekil örneklem noktalarını ezberleyemez. Buna karşın sınırlı fonksiyonların veya RBF çekirdeklerinin aksine sınırsızca büyüyebilir ve ikinci gereksinimimizi karşılar. Örneğin başlangıç tablosundaki kaydırılmış iki Gauss dağılımı üzerinde $g(x) = -x$ fonksiyonu 1-Lipschitz özelliğindedir, $P$ altında $0$ ve $Q$ altında $-d$ beklentilerine sahiptir ve $d = W_1(P, Q)$ farkına ulaşır. Daha da iyisi, bir model örneği veriden ne kadar uzakta yatarsa yatsın gradyanı her yerde $1$ büyüklüğüyle veriye doğru yönelir.

<!--en:b4d4c1bf-->
Bir sinir ağı böyle bir test fonksiyonuna yaklaşabildiği için **WGAN** :cite:`Arjovsky.Chintala.Bottou.2017`, $g$ rolünde yaklaşık olarak 1-Lipschitz olmaya kısıtlanmış sinirsel bir eleştirmen kullanarak :eqref:`eq_mdl-kr-dual` dual amacını doğrudan eğitir. :numref:`sec_gan_objectives` bu amacı diğer çekişmeli kayıplarla karşılaştırır ve bir gradyan cezasının eğimini bire doğru çektiği böyle bir eleştirmeni eğitir. :numref:`sec_gan_convergence` ise daha sonraki reçetelerin cezalarını neden bunun yerine sıfır etrafında merkezlediğini gösterir: birim eğimi tercih eden bir ceza veriyi zaten yakalamış bir üreticiyi itmeye devam ederken, sıfır merkezli bir ceza yalnızca örneklerde eleştirmenin gradyanını küçük tutar ve herhangi bir Lipschitz kısıtı dayatmaz. Bir eleştirmen yalnızca yaklaşık olarak Lipschitz olduğunda ve belirli bir sinir ağı mimarisiyle sınırlandığında raporladığı puanın artık tam $W_1$ olmadığını aklınızda tutun.

<!--en:676af8d2-->
### Doğru Üzerinde Taşıma

<!--en:8e8faf6f-->
Kantorovich-Rubinstein dualitesini hiç optimizasyon gerektirmeyen kapalı biçimli bir formül de sunduğu tek boyutta ispatlıyoruz; :citet:`Peyre.Cuturi.2019` daha yüksek boyutlardaki ispatı verir. Sezgisel fikir her $t \in \mathbb{R}$ noktasından ne kadar kütlenin geçtiğini saymaktan ibarettir. $t$ noktasının solunda ($t$ dahil) $P$ dağılımı $F_P(t)$, $Q$ dağılımı ise $F_Q(t)$ kadar kütle barındırır; dolayısıyla geçerli her taşıma planı $t$ üzerinden en az $|F_P(t) - F_Q(t)|$ kadar kütle geçirmek zorundadır. Üstelik $x$ noktasından $y$ noktasına taşınan bir paket $x$ ile $y$ arasındaki her $t$ noktasını keser; yani katedilen $|x - y|$ uzaklığı kestiği noktalar aralığının uzunluğuna eşittir. Tüm paketler üzerinden toplandığında toplam taşıma maliyeti, $t$ noktasını geçen toplam kütlenin $t$ üzerinden integraline eşittir.

<!--en:02e24dd9-->
**Önerme (doğru üzerinde $W_1$).** *$\mathbb{R}$ üzerinde CDF'leri $F_P$, $F_Q$ ve birinci momentleri sonlu olan $P$ ve $Q$ dağılımları için,*

<!--en:fbeadf87-->
*dolayısıyla gerçel doğru üzerinde Kantorovich-Rubinstein dualitesi geçerlidir.*

<!--en:e6036242-->
**İspat.** *Adım 1: Her planın maliyeti en az CDF'ler arasındaki alan kadardır.* $(X, Y) \sim \gamma$ için $|X - Y| = \int \mathbf{1}(t \textrm{ lies between } X \textrm{ and } Y)\, dt$ yazalım. İntegrali alınan ifade negatif olmadığından beklenti ile integrali yer değiştirebiliriz:

<!--en:7addd8a0-->
Kilit adım son integralin içindeki farkı sadeleştirmektir. $\gamma$ eşleşmesinin marjinalleri $P$ ve $Q$ olduğundan $\gamma(X \leq t, Y \leq t)$ terimini ekleyip çıkarmak $\gamma(X \leq t < Y) - \gamma(Y \leq t < X) = \gamma(X \leq t) - \gamma(Y \leq t) = F_P(t) - F_Q(t)$ eşitliğini verir. Böylece her taşıma planının maliyeti en az $\int |F_P - F_Q|$ kadardır.

<!--en:7ed0c138-->
*Adım 2: Tek bir plan bu alt sınıra ulaşır.* Kantilleri doğrudan eşleştirelim: $P$ dağılımının en alt onda birlik dilimini $Q$ dağılımının en alt onda birlik dilimine gönderelim ve doğru boyunca yukarı doğru böyle devam edelim. Biçimsel olarak $U$, $(0, 1)$ üzerinde tekdüze olsun ve $X = F_P^{-1}(U)$ ile $Y = F_Q^{-1}(U)$ tanımlayalım; burada $\lambda \in (0, 1)$ için $F^{-1}(\lambda) = \inf\{x : F(x) \geq \lambda\}$ kantil fonksiyonu ancak ve ancak $\lambda \leq F(t)$ olduğunda $F^{-1}(\lambda) \leq t$ koşulunu sağlar. $\Pr(X \leq t) = \Pr(U \leq F_P(t)) = F_P(t)$ ve benzer biçimde $Y$ için de aynı eşitlik sağlandığından bu tanım geçerli bir eşleşme kurar. $X$ ve $Y$ birlikte arttığı için buna *monoton plan* diyoruz. Bu eşleşme altında $\gamma(X \leq t < Y) = \Pr\big(F_Q(t) < U \leq F_P(t)\big)$ ve $\gamma(Y \leq t < X) = \Pr\big(F_P(t) < U \leq F_Q(t)\big)$ olur. Her $t$ noktasında bu iki olasılıktan en az biri sıfırdır; yani monoton plan hiçbir zaman aynı nokta üzerinden iki zıt yönde kütle geçirmez. Dolayısıyla Adım 1'deki eşitsizlik eşitlik olarak sağlanır ve en küçük taşıma maliyeti CDF'ler arasındaki alana eşit çıkar.

<!--en:3f1db409-->
*Adım 3: Hiçbir 1-Lipschitz test fonksiyonu hiçbir planı aşamaz.* Bu *zayıf dualite* argümanı her boyutta geçerlidir. Herhangi bir 1-Lipschitz $g$ fonksiyonu ve herhangi bir $\gamma$ eşleşmesi için noktasal olarak $g(x) - g(y) \leq \|x - y\|$ sağlanır; $\gamma$ altında beklenti almak doğrudan $\mathbb{E}_P[g] - \mathbb{E}_Q[g] \leq \mathbb{E}_\gamma\|x - y\|$ eşitsizliğini verir (:numref:`subsec_mdl-dual-problem` içindeki zayıf dualiteyle karşılaştırın).

<!--en:6d8fa4e2-->
*Adım 4: Tek bir 1-Lipschitz test fonksiyonu bu alana ulaşır.* $|g'| \leq 1$ koşuluyla $g(x) = g(0) + \int_0^x g'(t)\, dt$ biçimindeki fonksiyonları ele almak yeterlidir: böyle her $g$ fonksiyonu 1-Lipschitz özelliğindedir ve Adım 3 diğer tüm fonksiyonları zaten sınırlar. $g(0)$ sabiti $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$ farkında sadeleşir. $\int_0^X g'(t)\,dt = \int_0^{\infty} g'(t)\, \mathbf{1}(X > t)\, dt - \int_{-\infty}^0 g'(t)\, \mathbf{1}(X \leq t)\, dt$ biçiminde yeniden yazıp (sonlu birinci momentler altında :numref:`sec_mdl-integral_calculus` içindeki Fubini teoremiyle gerekçelendirilen biçimde) beklenti ile integrali yer değiştirmek şunu verir:

<!--en:f843a4f9-->
$g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ seçimi sağ tarafı $\int |F_P(t) - F_Q(t)|\, dt$ integraline dönüştürür. Dört adımın tamamını birleştirdiğimizde 1-Lipschitz fonksiyonlar üzerindeki supremum en az bu alan kadardır (Adım 4) ve en fazla en küçük plan maliyeti kadardır (Adım 3); o maliyet de bu alana eşittir (Adım 1 ve 2). $\blacksquare$

<!--en:482e27b2-->
Öyleyse gerçel doğru üzerinde $W_1$, iki CDF arasındaki alandan ibarettir ve eşit büyüklükteki iki örneklem için sıralanmış değerlerin ortalama mutlak farkına indirgenir (Alıştırma :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`a). Tam bir doğrusal programın bu kadar temiz biçimde çökmesi dikkat çekicidir. Bu çökmeyi :numref:`fig_mdl-ot-transport-plan` içindeki altı noktalı örnek üzerinde doğrulayalım. Komşu atomlar arasındaki beş aralık boyunca CDF farkları $0.25$, $0.35$, $0.5$, $0.35$ ve $0.25$ olup toplamları şekildeki taralı alan olan $1.7$ değerini verir. Aşağıdaki kod $W_1$ uzaklığını üç yolla hesaplar: beş CDF farkını toplayarak, satır toplamları $p$ ve sütun toplamları $q$ olan $6 \times 6$ taşıma matrisleri üzerindeki $36$ değişkenli doğrusal programı çözerek ve Adım 2'deki monoton planı (her rotanın karşılık gelen kantil aralıklarının kesişimini taşıdığı planı) kurup maliyetini hesaplayarak. Son olarak doğrusal programın monoton planı döndürüp döndürmediğini denetler.

<!--en:3c91e9d7-->
Üç yöntemin tamamı $W_1 = 1.7$ değerinde uzlaşır: beş CDF farkını toplamak $36$ değişkenli bir doğrusal programı çözmekle bire bir aynı yanıtı verir. Ne var ki son satır küçük bir sürpriz barındırır: doğrusal program monoton planı döndürmemiştir. Bunun yerine aynı şekilde sola sıfır kütle taşıyan ve bire bir aynı maliyete sahip farklı bir plan bulmuştur.

<!--en:cd005b0d-->
Dolayısıyla optimal $W_1$ planı burada biricik değildir ve nedenini görmek kolaydır. Her yerde $F_P \geq F_Q$ sağlandığından hiçbir kütlenin sola taşınması gerekmez. Kütleyi yalnızca sağa doğru ($y \geq x$) taşıyan *herhangi* bir planda $|x - y| = y - x$ olur; bu nedenle rotalar birbirini nasıl keserse kessin toplam maliyeti iki ortalamanın farkına, yani $3.35 - 1.65 = 1.7$ değerine eşittir. Şekilde çizilen monoton plan eşit derecede iyi birçok plandan yalnızca biridir.

<!--en:8efc7206-->
Kitabın başka yerlerinde karşımıza çıkan iki araç mutlak uzaklığı onun karesiyle değiştirir: görüntü üreticilerini değerlendirmede kullanılan Fréchet Inception uzaklığı (:numref:`sec_dcgan`) ve gürültüyü karesel uzaklığı en küçükleyerek veriyle eşleştiren akış eşleştirmedeki mini yığın optimal taşıması (:numref:`sec_mdl-flow-matching-transport`). **Wasserstein-2 uzaklığı** karesel uzaklığın ortalamasını alır ve ardından karekökünü hesaplar: $W_2(P, Q) = \big(\inf_{\gamma} \mathbb{E}_\gamma \|x - y\|^2\big)^{1/2}$. Karesel maliyet altında kesişen iki taşıma şeridi her zaman kesişmeyen hallerinden kesin olarak daha maliyetlidir; bu nedenle doğru üzerinde monoton plan *biricik* optimum haline gelir (Alıştırma :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d). Ortalamaları $\mu_1, \mu_2$ ve standart sapmaları $\sigma_1, \sigma_2$ olan tek boyutlu iki Gauss dağılımı arasında temiz biçimde $W_2^2 = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$ değerini alır (Alıştırma :exref:`ex_mdl-test-functions-transport-w2-gaussians`a). Fréchet Inception uzaklığı, varyansların yerini kovaryans matrislerinin aldığı bu formülün görüntü özniteliklerine uydurulmuş Gauss dağılımlarına uygulanan çok değişkenli karşılığıdır.

<!--en:9b825899-->
### Entropik Düzenlileştirme ve Sinkhorn Yinelemeleri

<!--en:d4fd933b-->
Bu alt bölüm ilk okumada atlanabilir. Tek boyutun ötesinde genel olarak kapalı biçimli bir CDF formülü yoktur ve her iki tarafta $N$ nokta bulunan doğrusal program $N^2$ değişkene sahiptir. Optimal taşımayı hızlı ve türevlenebilir kılmanın standart yolu **entropik düzenlileştirmedir** :cite:`Cuturi.2013`: bir $\mathbf{C}$ maliyet matrisi ve bir $\varepsilon > 0$ düzenlileştirme şiddeti verildiğinde $\sum_{ij} \gamma_{ij} C_{ij}$ taşıma maliyetine $\varepsilon \sum_{ij} \gamma_{ij} (\log \gamma_{ij} - 1)$ terimini ekleriz. Geçerli her plan $\sum_{ij}\gamma_{ij} = 1$ sağladığından bu ek terim $\gamma$ entropisinin $-\varepsilon$ katı artı bir sabite eşittir; tüm kütlesini birkaç keskin rotada toplayan planları caydırır. Optimal taşımayı derin öğrenme için pratik bir kayıp fonksiyonuna dönüştüren ve üretici modellerin doğrudan düzenlileştirilmiş taşıma maliyetleri üzerinde eğitilmesini sağlayan şey entropik düzenlileştirmedir :cite:`Genevay.Peyre.Cuturi.2018`.

<!--en:f28246a0-->
Şaşırtıcı biçimde düzenlileştirilmiş problem neredeyse kapalı biçimde çözülür. Her $\sum_j \gamma_{ij} = p_i$ satır toplamı kısıtı için bir $\xi_i$ çarpanı ve her $\sum_i \gamma_{ij} = q_j$ sütun toplamı kısıtı için bir $\zeta_j$ çarpanıyla Lagrange fonksiyonunu (:numref:`subsec_mdl-dual-problem`) kurup $\gamma_{ij}$ elemanına göre türevi sıfıra eşitlediğimizde $C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$ veya $\gamma_{ij} = e^{-(C_{ij} - \xi_i - \zeta_j)/\varepsilon}$ elde ederiz. Her rota, $C_{ij}$ maliyetinin $\xi_i + \zeta_j$ toplamını $\varepsilon$ birimi cinsinden ne kadar aştığına bağlı olarak üstel biçimde azalan bir kütle taşır. Matris biçiminde,

<!--en:4fe4f3a8-->
burada $\mathbf{a} = e^{\boldsymbol{\xi}/\varepsilon}$ ve $\mathbf{b} = e^{\boldsymbol{\zeta}/\varepsilon}$ pozitif ölçekleme vektörleridir. Düzenlileştirilmiş plan, satır satır ve sütun sütun yeniden ölçeklenmiş $\mathbf{K}$ *Gibbs çekirdeğinden* (MMD çekirdekleriyle ilgisi olmayan pozitif ağırlıklı bir matris) ibarettir. Geriye bulunacak yalnızca $\mathbf{a}$ ve $\mathbf{b}$ kalır ve marjinal kısıt kümelerinin her biri bunlardan birini belirler: $\mathbf{b}$ sabitken (eleman bazında) $\mathbf{a} = \mathbf{p} / (\mathbf{K}\mathbf{b})$ atamak $\mathbf{p}$ satır toplamlarını, $\mathbf{a}$ sabitken $\mathbf{b} = \mathbf{q} / (\mathbf{K}^\top \mathbf{a})$ atamak ise $\mathbf{q}$ sütun toplamlarını dayatır.

<!--en:9149ad5e-->
**Sinkhorn yinelemeleri** her iki marjinal eşleşene dek önce $\mathbf{b}$, ardından $\mathbf{a}$ vektörünü güncelleyerek bu iki adımı ardışık olarak tekrarlar. $\mathbf{a}$ güncellemesinden sonra satır toplamları tamdır; bu nedenle sütun toplamları $\mathbf{q}$ ile $10^{-9}$ hata payı içinde eşleştiğinde dururuz. Her adım yalnızca iki matris-vektör çarpımı gerektirir; bu da algoritmayı GPU'lar üzerinde hızlı ve üzerinden türev alınması son derece kolay kılar. Aşağıda düzenlileştirilmiş planın (entropi cezası katılmamış) $\sum_{ij} (\gamma_\varepsilon)_{ij} C_{ij}$ taşıma maliyeti anlamında *entropik maliyeti* raporluyoruz. $\varepsilon \to 0$ iken bu maliyet düzenlileştirilmemiş tam optimuma yaklaşır, ancak yakınsama belirgin biçimde yavaşlar :cite:`Peyre.Cuturi.2019` ve $\mathbf{K}$ matrisinin elemanları alt taşmaya uğrayabilir; bu yüzden üretim ortamındaki gerçekleştirimler $\log \mathbf{a}$ ve $\log \mathbf{b}$ üzerinde log uzayında çalışır (Alıştırma :exref:`ex_mdl-divergences-distances-sinkhorn-divergences`b).

<!--en:cbf52298-->
$\varepsilon$ değerinin ne kadar küçük olması gerektiğini ve küçük bir $\varepsilon$ seçiminin ne kadar pahalılaştığını görmek için Sinkhorn algoritmasını, :numref:`fig_mdl-ot-transport-plan` içindeki monoton planın biricik optimum olduğu ve on etkin rotasının $W_2^2 = 3.5$ maliyet verdiği karesel $C_{ij} = (x_i - x_j)^2$ maliyetiyle altı noktalı örneğe uyguluyoruz. Aşağıdaki kod hücresi bu optimumu bir doğrusal programla doğrular ve üç $\varepsilon$ değerinde Sinkhorn çalıştırarak yineleme sayısını, entropik maliyeti ve $10^{-3}$ üzerinde kütle taşıyan rota sayısını raporlar.

<!--en:94d64b0f-->
Doğrusal program $W_2^2 = 3.5$ değerini doğrular. $\varepsilon = 2$ düzeyinde düzenlileştirilmiş plan her kaynağın kütlesini birçok hedefe yayar ($36$ rotanın $25$ tanesi $10^{-3}$ üzerinde kütle taşır) ve maliyeti $4.06$ düzeyine iter. $\varepsilon = 0.5$ değerinde plan $3.57$ maliyetle $14$ etkin rotaya daralır. $\varepsilon = 0.1$ düzeyine gelindiğinde ise yalnızca monoton planın on rotası ayakta kalır ve maliyet tam optimumun $2 \times 10^{-5}$ yakını olan $3.50002$ değerine ulaşır. Isı haritalarında bulanık bir şerit keskinleşerek temiz bir merdivene dönüşür. $\varepsilon$ için doğal ölçek yarışan rotalar arasındaki maliyet farkıdır ve bu ızgarada $1$ mertebesindedir; $\varepsilon$ parametresini bu ölçeğin onda birine ayarlamak optimumu yüksek doğrulukla geri kazanır.

<!--en:5fddf6d5-->
Yineleme sayıları ise işin bedelini açığa çıkarır. Sinkhorn algoritması $\varepsilon = 2$ için yaklaşık $50$ ve $\varepsilon = 0.5$ için yaklaşık $190$ yinelemeye ihtiyaç duyarken $\varepsilon = 0.1$ düzeyinde kabaca $150{,}000$ yineleme gerektirmiştir. $\varepsilon$ değerini beşte birine indirmek iş yükünü $800$ kattan fazla artırmıştır. Sinkhorn yinelemeleri yalnızca bulanık bir taşıma planını göze alabildiğinizde hızlıdır (Alıştırma :exref:`ex_mdl-test-functions-transport-sinkhorn-iterations`b bu artışı nicel olarak izler).

<!--en:29740e0e-->
## Sabit Çekirdekler ve Eğitilmiş Eleştirmenler

<!--en:e1d1b7f4-->
MMD ve $W_1$, iki gereksinimimizi tam ortadan ikiye böler. Sabit bir çekirdek küçük ve düzgün bir fonksiyon sınıfı tanımlar: MMD üç örneklem ortalamasına indirgenir ve $N$ noktadan tahmin hatası *her* boyutta $O(N^{-1/2})$ hızıyla azalır :cite:`Gretton.Borgwardt.Rasch.ea.2012`. Ne yazık ki çekirdekler boyut lanetinden bu yolla kaçamaz. Hata hızı boyuttan bağımsızdır ama sinyalin büyüklüğü bağımsız değildir: sabit bir çekirdekle verilen iki dağılım arasındaki anakütle MMD değeri boyut büyüdükçe tipik olarak küçülür :cite:`Ramdas.Reddi.Poczos.ea.2015`; çekirdek Inception uzaklığının ve MMD kayıplarının ham pikseller yerine öğrenilmiş öznitelikler üzerinde hesaplanmasının nedeni budur. Sabit bir çekirdek ayrıca birkaç uzunluk ölçeğinin ötesinde veriyi gözden kaybeder. Buna karşılık 1-Lipschitz fonksiyonlar her ayrıklıkta kararlı bir gradyan sunar ki verisinden uzakta bulunan bir modelin tam olarak buna ihtiyacı vardır. Ne var ki göstergeler gibi sıçrama yapamasalar da tüm 1-Lipschitz fonksiyonlar sınıfı yüksek boyutlarda hâlâ devasadır: $n > 2$ boyutunda iki örneklem için deneysel $W_1$ hatası yalnızca $O(N^{-1/n})$ hızıyla azalır :cite:`Weed.Bach.2019`. $100$ boyutta bu tahmin hatasını yarıya indirmek $2^{100}$ kat daha fazla veri gerektirirdi. Hiç kimse yüksek boyutlu örneklemlerden $W_1$ uzaklığını doğrudan bu biçimde tahmin etmez. Bunun yerine bir WGAN eleştirmeni çok daha küçük bir sinir ağları sınıfı üzerinde arama yaparken Sinkhorn yinelemeleri daha küçük ayrık eşleştirme problemlerini üstlenir.

<!--en:1ef58726-->
Hem çekirdekler hem de çekişmeli eleştirmenler işe modelden örnek çekerek başlar. Bazı üretici modellerde ise örneklemenin bizzat kendisi darboğazdır ve :numref:`sec_mdl-scores` hiç model örneği çekmeden iki dağılımı nasıl karşılaştırabileceğimizi sorar.

<!--en:30ac03ff-->
## Özet

<!--en:60807c25-->
Örtüşen kuyruklar f-ıraksamalarını kurtarmaz: iki birim Gauss dağılımı birbirinden sekiz standart sapma uzakta durduğunda hem Jensen-Shannon ıraksaması hem de toplam değişim $10^{-4}$ yakınında eğimlere sahiptir. İntegral olasılık metrikleri, $P$ ve $Q$ dağılımlarının bir test fonksiyonları sınıfının ortalamasını nasıl aldığını karşılaştırarak yoğunluk oranlarının etrafından dolaşır; sınıf seçimi ise hem örneklem verimliliğini hem de metriğin ne kadar uzağı görebildiğini belirler. Sabit özniteliklerde doğrusal olan test fonksiyonları, ortalama öznitelik vektörleri arasındaki uzaklık olan MMD'yi verir: eğitilecek bir eleştirmen olmadan üç çekirdek ortalaması halinde kapalı biçimde hesaplanır ve boyuttan bağımsız olarak $O(N^{-1/2})$ hızıyla tahmin edilir; ancak boyut büyüdükçe bizzat MMD küçülme eğilimi gösterir ve bir RBF çekirdeği birkaç uzunluk ölçeğinin ötesinde körleşir. Eğimi en fazla bir olan fonksiyonlar, $P$ dağılımını $Q$ dağılımına taşımanın en küçük kütle çarpı uzaklık maliyeti olan $W_1$ uzaklığını verir; bu uzaklık her ayrıklıkta birim eğimi korur ve Wasserstein GAN eleştirmeninin temelini oluşturur. Tek boyutta $W_1$ iki CDF arasındaki alana indirgenir; daha yüksek boyutlarda ise ya eğitilmiş bir eleştirmen ya da küçük ayrık problemlerde entropik düzenlileştirmeli Sinkhorn yinelemeleri gerektirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:f1169e0a-->
1. [code] **Kapalı biçimde MMD.** $P = \mathcal{N}(0, 1)$ ve $Q = \mathcal{N}(d, 1)$ ile $\ell$ uzunluk ölçekli RBF çekirdeği için :eqref:`eq_mdl-rbf-gaussian-integral` Gauss integralini kullanın.
    1. $\textrm{MMD}^2 = \frac{2\ell}{\sqrt{\ell^2 + 2}}
       \big(1 - e^{-d^2/(2(\ell^2 + 2))}\big)$ olduğunu gösterin ve $\ell = 1$ değerinin başlangıç tablosunun $\textrm{MMD}^2$ sütununu verdiğini doğrulayın. Küçük $d$ kaymaları için hangi uzunluk ölçeği $\textrm{MMD}^2$ değerini en büyükler? $\ell \to 0$ ve $\ell \to \infty$ iken ne olur?
    1. $\ell = 1$, $4$ ve $16$ için $d = 8$ noktasında $d$ değişkenine göre eğimi hesaplayın. Bu üç değer, verisinden uzakta başlayan bir model için uzunluk ölçeği hakkında ne söyler?
   :exlabel:`ex_mdl-divergences-distances-q-mathcaln-delta`

<!--en:4ee24eea-->
1. [code] **Tek boyutlu taşıma.** ● Gerçel doğru üzerinde $W_1$, CDF'ler arasındaki alandır :eqref:`eq_mdl-w1-cdf`.
    1. Eşit büyüklükteki $x_1, \ldots, x_N$ ve $y_1, \ldots, y_N$ örneklemleri üzerindeki iki deneysel dağılım için ispattaki monoton planı kullanarak $W_1 = \tfrac{1}{N} \sum_i |x_{(i)} - y_{(i)}|$, yani sıralanmış değerlerin ortalama mutlak farkı olduğunu gösterin. Bunu $7$ büyüklüğündeki rastgele iki örneklem üzerinde altı noktalı örneğin doğrusal programına karşı doğrulayın.
    1. MMD deneyindeki `x_p` ile `y_shift` ve `x_p` ile `y_same` arasında sıralanmış örneklem $W_1$ değerini hesaplayın. Ardından $N \in \{10^2, 10^3, 10^4\}$ için $\mathcal{N}(0, 1)$ dağılımından çekilen $N$ büyüklüğündeki $20$ bağımsız örneklem çifti üzerinde ortalamasını alın ve azalma hızını bulun. Tahmin hiçbir zaman negatif olmaz. Bu durum $P = Q$ iken yansızlığı neden olanaksız kılar?
    1. İki CDF kesişecek biçimde `q_w` vektörünü $(0.40, 0.05, 0.05, 0.10, 0.10, 0.30)$ olarak değiştirin ve $W_1$ hesaplayan hücreyi yeniden çalıştırın. İspatın Adım 4 kısmındaki gibi $g(0) = 0$ ve komşu atomlar arasındaki eğimi $\textrm{sign}\big(F_Q(t) - F_P(t)\big)$ olan $g$ test fonksiyonunu kurun ve $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$ farkının doğrusal program değerine eşit olduğunu doğrulayın. `plan_lp` doğrusal program çözümünde kütle taşıyan her $(i, j)$ rotası için $g(x_i) - g(x_j)$ farkını $|x_i - x_j|$ ile karşılaştırın. Herhangi bir optimal plan ve herhangi bir optimal test fonksiyonu için bu ikisi böyle her rotada neden uyuşmak zorundadır?
    1. *Karesel maliyet altında biriciklik.* Bir planın iki şerit kesişecek biçimde $x < x'$ ve $y < y'$ ile $x$'ten $y'$ noktasına ve $x'$ noktasından $y$'ye kütle taşıdığını varsayın. Karesel maliyet altında aynı kütleyi $x$'ten $y$'ye ve $x'$ noktasından $y'$ noktasına göndermenin birim kütle başına $2(x' - x)(y' - y)$ tasarruf sağladığını gösterin ve buradan monoton planın tek optimal plan olduğu sonucuna varın. Dört hareketin tamamı sağa doğru gittiğinde aynı değiş tokuş $|x - y|$ maliyeti altında ne kadar tasarruf sağlar? Altı noktalı örnek için doğrusal programın döndürdüğü plan olan `plan_lp` içinde kesişen iki şerit bulun ve yanıtınızı bunlar üzerinde doğrulayın.
   :exlabel:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`

<!--en:fbd0a3ed-->
1. **Doğru üzerinde optimal eleştirmenler.** :eqref:`eq_mdl-w1-cdf` ispatının Adım 4 kısmı, $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ eğimli bir test fonksiyonunun $W_1$ değerine ulaştığını gösterir.
    1. $d > 0$ olmak üzere $P = \mathcal{N}(0, 1)$ ve $Q = \mathcal{N}(d, 1)$ için her yerde $F_P > F_Q$ olduğunu, dolayısıyla Adım 4'ün metnin gözlem yoluyla bulduğu $g(x) = -x$ eleştirmenini döndürdüğünü gösterin.
    1. $P = \mathcal{N}(0, 1)$ ve $Q = \mathcal{N}(0, 4)$ için iki CDF'nin yalnızca $0$ noktasında kesiştiğini, $g(x) = -|x|$ fonksiyonunun optimal olduğunu ve $W_1 = \sqrt{2/\pi} \approx 0.80$ çıktığını gösterin. ($X \sim \mathcal{N}(0, \sigma^2)$ için $\mathbb{E}|X| = \sigma\sqrt{2/\pi}$ olur.) Doğrusal çekirdek bu çift üzerinde $0$ raporlamıştı. Eleştirmen $Q$ dağılımının örneklerini hangi yöne hareket ettirir?
    1. $P = \tfrac12 \delta_0 + \tfrac12 \delta_3$ ve $Q = \tfrac12 \delta_1 + \tfrac12 \delta_3$ olsun. $W_1(P, Q)$ değerini bulun ve Adım 4'te kullanılan biçimdeki her optimal eleştirmeni betimleyin. Ardından genel durumda böyle bir eleştirmenin optimal olmasının, diğer yerlerde eğimi serbest kalmak üzere kütlenin geçmek zorunda olduğu $F_P(t) \neq F_Q(t)$ koşulunu sağlayan hemen her $t$ noktasında ancak ve ancak $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ olmasına bağlı olduğunu gösterin.
    1. Bir WGAN eleştirmeni çoğu zaman veri ile üretilen örnekler arasındaki $x$ noktalarında $(|g'(x)| - 1)^2$ üzerine konan bir cezayla eğitilir :cite:`Gulrajani.Ahmed.Arjovsky.ea.2017`. Bu tercihi (c) şıkkıyla açıklayın. $P = Q$ olduğunda hangi eleştirmenler optimaldir ve ceza bunlardan hangisini tercih eder? :numref:`sec_gan_convergence` eğitim açısından bundan ne doğduğunu gösterir.
   :exlabel:`ex_mdl-test-functions-transport-optimal-critics`

<!--en:c17f05cf-->
1. [code] **Gauss dağılımları arasında $W_2$ ve Fréchet uzaklığı.** Doğru üzerinde $X = F_P^{-1}(U)$, $Y = F_Q^{-1}(U)$ monoton planı karesel maliyet için optimaldir.
    1. $P = \mathcal{N}(\mu_1, \sigma_1^2)$ ve $Q = \mathcal{N}(\mu_2, \sigma_2^2)$ için monoton planın $Y = \mu_2 + (\sigma_2/\sigma_1)(X - \mu_1)$ olduğunu gösterin ve buradan $W_2^2(P, Q) = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$ sonucunu çıkarın. Aynı planla eşit varyanslar için başlangıç tablosunun $W_1$ sütunu olan $W_1 = |\mu_1 - \mu_2|$ değerini yeniden elde edin.
    1. Her iki standart sapma da $\sigma$ ve ortalamalar arasındaki uzaklık $d$ olsun. Bu durumda her $\sigma$ için $W_2^2 = d^2$ iken iki Gauss dağılımı arasındaki KL ıraksaması $d^2/(2\sigma^2)$ olur. Gauss dağılımları :numref:`tab_mdl-point-mass-table` içindeki nokta kütlelerine dönüştüğünde, yani $\sigma \to 0$ iken bu iki ölçü ne raporlar?
    1. $\mathbb{R}^n$ uzayında $\mathcal{N}(\boldsymbol{\mu}_1, \boldsymbol{\Sigma}_1)$ ile $\mathcal{N}(\boldsymbol{\mu}_2, \boldsymbol{\Sigma}_2)$ arasındaki karesel $W_2$, karesel *Fréchet uzaklığı* olan $\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2\|^2 + \textrm{tr}\big(\boldsymbol{\Sigma}_1 + \boldsymbol{\Sigma}_2 - 2\,(\boldsymbol{\Sigma}_1^{1/2} \boldsymbol{\Sigma}_2 \boldsymbol{\Sigma}_1^{1/2})^{1/2}\big)$ ifadesine eşittir :cite:`Dowson.Landau.1982`. Bunun $n = 1$ için (a) şıkkına, köşegen kovaryans matrisleri için ise koordinatlar üzerinden (a) şıkkının toplamına indirgendiğini doğrulayın. Köşegen durumu doğrudan ispatlayın: karesel maliyet koordinatlar üzerinde bir toplamdır; dolayısıyla hiçbir plan koordinat bazlı optimumların toplamından daha az maliyetli olamaz ve koordinatların monoton planları birlikte bu değere ulaşır.
    1. Fréchet Inception uzaklığı iki öznitelik dağılımının her birine bir Gauss dağılımı uydurur ve bu uyumlar arasındaki karesel Fréchet uzaklığını raporlar. $P$, $0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$ karışımı ve $Q = \mathcal{N}(-0.8, 3.72)$ onunla aynı ortalama ve varyansa sahip Gauss dağılımı olsun. İki uyum arasındaki Fréchet uzaklığı nedir? Her birinden çekilen $10^5$ sıralı örneklemden $W_2^2(P, Q)$ değerini tahmin edin (yaklaşık $0.63$ bulmalısınız). Sıfır Fréchet uzaklığı neyi belgeler ve neyi belgeleyemez?
   :exlabel:`ex_mdl-test-functions-transport-w2-gaussians`

<!--en:f58c2eb6-->
1. [code] **Entropik taşıma ve Sinkhorn ıraksamaları.** ●● Altı noktalı örneğin doğrusal taşıma programını bağımsız plandan olan ıraksamayla düzenlileştirin:

   $$
   \textrm{OT}_\varepsilon(P, Q) = \min_{\gamma}\, \sum_{i, j} \gamma_{ij} C_{ij}
   + \varepsilon\, D_{\textrm{KL}}\big(\gamma \,\|\, p\, q^\top\big),
   $$

   burada $\gamma$, satır toplamları $p$ ve sütun toplamları $q$ olan planlar üzerinde değişir.
    1. $H$ entropiyi göstermek üzere böyle her plan için $D_{\textrm{KL}}(\gamma \,\|\, p\, q^\top) = -H(\gamma) + H(P) + H(Q)$ olduğunu, dolayısıyla `sinkhorn` fonksiyonunun en küçükleyiciyi döndürdüğünü gösterin. $\varepsilon \to \infty$ iken $\textrm{OT}_\varepsilon(P, Q) \to \sum_{i, j} p_i q_j C_{ij}$ olduğunu ve $P$ bir nokta kütlesi olmadıkça her $\varepsilon > 0$ için $\textrm{OT}_\varepsilon(P, P) > 0$ sağlandığını gösterin. $C_{ij} = |x_i - x_j|$ maliyetiyle $\sum_{i, j} p_i q_j C_{ij}$ limitini en küçükleyen atomlar üzerindeki $P$ dağılımlarının tüm kütlelerini $Q$ dağılımının ortancalarına (`q_w` için $3$ ve $4$ atomlarına) koyduğunu gösterin. Büyük bir $\varepsilon$ ile $\textrm{OT}_\varepsilon$ üzerinde eğitilen bir model ne öğrenirdi?
    1. $S_\varepsilon(P, Q) = \textrm{OT}_\varepsilon(P, Q)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(P, P)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(Q, Q)$ Sinkhorn ıraksaması bu yanlılığı ortadan kaldırır :cite:`Genevay.Peyre.Cuturi.2018,Feydy.Sejourne.Vialard.ea.2019`. Mutlak maliyet `C` ile $\varepsilon \in \{10^{-3}, 10^{-2}, \ldots, 10^3\}$ değerlerinde `p_w` ve `q_w` için $S_\varepsilon(P, Q)$ hesaplayın. $\varepsilon = 10^{-3}$ noktasında $\mathbf{K}$ elemanları alt taşmaya uğrar; bu nedenle orada `scipy.special.logsumexp` kullanarak Sinkhorn güncellemelerini $\log \mathbf{a}$ ve $\log \mathbf{b}$ üzerinde yürütün. $\varepsilon \to 0$ iken $S_\varepsilon$ değerinin $W_1$ uzaklığına, $\varepsilon \to \infty$ iken ise $\mathcal{E}(P, Q) = 2\mathbb{E}|X - Y| - \mathbb{E}|X - X'| - \mathbb{E}|Y - Y'|$ enerji uzaklığı :cite:`Szekely.Rizzo.2013` (çekirdek yerine $-|x - y|$ konmuş :eqref:`eq_mdl-mmd2` ifadesi) olmak üzere $\tfrac{1}{2} \mathcal{E}(P, Q)$ değerine yaklaştığını doğrulayın. İkinci limiti (a) şıkkından türetin.
   :exlabel:`ex_mdl-divergences-distances-sinkhorn-divergences`

<!--en:5c27582e-->
1. [code] **Küçük $\varepsilon$ değerlerinde Sinkhorn yinelemeleri.** ● Altı noktalı örneğin `sinkhorn`, `p_w` ve `q_w` tanımlamalarını kullanın.
    1. *Erken durdurma.* Döngü sütun toplamları yerleşmeden önce sona erecek biçimde karesel `C2` maliyeti, $\varepsilon = 0.1$ ve `max_iters=5000` ile `sinkhorn` fonksiyonunu çağırın. Döndürdüğü maliyet $3.5$ optimumunun altındadır. Döndürülen matrisin sütun toplamlarından `q_w` çıkarıldığında elde edilen farkı yazdırın. Hangi hedefler eksik kütle alır ve bu durum maliyeti neden düşürür? Satır toplamları `p_w` ve sütun toplamları `q_w` olan hiçbir matrisin maliyeti neden $3.5$ değerinin altına inemez?
    1. *Yineleme sayısı.* $\varepsilon \in \{2, 1, 0.5, 0.3, 0.2, 0.15, 0.1\}$ değerlerinde `C2` ile `sinkhorn` fonksiyonunun ihtiyaç duyduğu yinelemeleri sayın ve sayının logaritmasını $1/\varepsilon$ karşısında çizin. Küçük $\varepsilon$ noktaları ne tür bir büyüme sergiler ve bu büyüme $\varepsilon = 0.05$ için kaç yineleme öngörür?
    1. *Beraberlikler.* Mutlak `C` maliyeti altında kütleyi yalnızca sağa taşıyan her plan `p_w` ve `q_w` için optimaldir. `C` ile $\varepsilon = 0.1$ ve $0.02$ değerlerinde `sinkhorn` çalıştırın. Kaç rota kütle taşır? Limit planının $j \geq i$ için $\gamma_{ij} = a_i b_j$, aksi halde $0$ biçiminde olduğunu gösterin. Planlar üzerinde düzenlileştirici terim entropinin $-\varepsilon$ katı artı bir sabittir. Bunu kullanarak limitin optimal planlar arasında neden en büyük entropili plan olduğunu açıklayın.
   :exlabel:`ex_mdl-test-functions-transport-sinkhorn-iterations`

<!--en:2270e891-->
[Tartışmalar](https://d2l.discourse.group/t/36895)

<!--en:be67b4bd-->
Test Fonksiyonları ve Optimal Taşıma<br>**integral olasılık metrikleri · çekirdek MMD · tanık fonksiyonlar · Wasserstein-1 · Kantorovich-Rubinstein · Sinkhorn**

<!--en:fca0bbb8-->
::: {.slide title="Kuyruk Örtüşmesi Yoğunluk Oranı Kayıplarını Kurtarır mı?"}

<!--en:ca82c91d-->
[Motivasyon: Kaydırılmış Gauss Tanısı]{.kicker}

<!--en:1e24d024-->
Aralarında $d = 8$ standart sapma bulunan örtüşen kaydırılmış $P = \mathcal{N}(0, 1)$ ve $Q = \mathcal{N}(d, 1)$ Gauss dağılımlarını karşılaştıralım:

<!--en:15d54190-->
- **Düzgün kuyruklar JS, TV veya yerel MMD'yi kurtarmaz:** $d = 8$ düzeyine gelindiğinde $\textrm{JS} \approx \log 2$ ve $\textrm{TV} \approx 1$ doyuma ulaşarak $\partial\textrm{JS}/\partial d$, $\partial\textrm{TV}/\partial d$ ve ($\ell = 1$ için) $\partial\textrm{MMD}^2/\partial d$ türevlerini $\sim 10^{-4}$ düzeyine çökertir.

<!--en:f37a2010-->
- **Wasserstein-1 ($W_1$) kararlı kalır:** Açık bir $q(x)$ model yoğunluğuna ihtiyaç duymadan her $d$ uzaklığında $\partial W_1/\partial d = 1.00$ birim eğimini korur.

<!--en:7cc6d33f-->
::: {.slide title="d Ayrıklığında Değerlerin ve Gradyanların Hesaplanması"}

<!--en:decb28dc-->
[Kaydırılmış Gauss Dağılımlarında Beş Karşılaştırma]{.kicker}

<!--en:d095fa0e-->
Beş karşılaştırmanın tamamını ve $d$ değişkenine göre merkezi fark türevlerini hesaplamak, sınırlı oranların ve yerel çekirdeklerin uzaktaki veriyi ne kadar çabuk gözden kaybettiğini ortaya koyar:

<!--en:3fd810ca-->
::: {.slide title="İntegral Olasılık Metrikleri: Denetçiler Kurulu"}

<!--en:f49c1bcf-->
[Test Fonksiyonu Karşılaştırmalarını Birleştirme]{.kicker}

<!--en:54c2f5b1-->
Bir **İntegral Olasılık Metriği (IPM)**, $P$ ve $Q$ dağılımlarını simetrik bir $\mathcal{G}$ test fonksiyonları ("denetçiler") sınıfındaki $g$ fonksiyonları boyunca karşılaştırır:

<!--en:8aa71ed8-->
- **Üç $\mathcal{G}$ seçimi:** Sınırlı $|g| \le \tfrac12$ sınıfı **TV** metriğini; $\|\mathbf{w}\|_2 \le 1$ RKHS birim yuvarı (kapalı biçimli) **MMD** metriğini; 1-Lipschitz $\textrm{Lip}_1$ sınıfı ise **Wasserstein $W_1$** uzaklığını (WGAN) verir.

<!--en:fea7bb8d-->
::: {.slide title="G Test Sınıfı Üzerinde Yarışan İki Gereksinim"}

<!--en:2fb74b4b-->
[Örneklem Verimliliği ve Uzağı Gören Gradyanlar]{.kicker}

<!--en:4800670c-->
- **Başarısızlık 1 ($\mathcal{G}$ aşırı zengin / sivri):** $|g(x)| \le \tfrac12$ için $\mathcal{N}(0, 1)$ dağılımından bağımsız iki $N$-örneklem neredeyse kesin olarak ortak nokta paylaşmaz; dolayısıyla $P = Q$ olduğunda bile $g(x) = \mathbf{1}_{x \in \{X_i\}} - \tfrac12$ seçimi deneysel $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.00$ verir.

<!--en:fc941298-->
- **Başarısızlık 2 ($\mathcal{G}$ yükseklikçe sınırlı):** $|g(x)| \le M$ koşulunu sağlayan her sınıf farkı $2M$ ile sınırlar ve uzak modlarda sıfır gradyanla doyuma ulaşır.

<!--en:e2ae02c7-->
- **1-Lipschitz çözümü:** Sınırlı $|\nabla g| \le 1$ eğimi hem örneklem ezberlemesini önler *hem de* $d$ uzaklığıyla doğrusal büyür.

<!--en:201f6d01-->
::: {.slide title="Doğrusal ve İkinci Dereceden Özniteliklerden Ortalama Gönderimlere"}

<!--en:311653e3-->
[Maksimum Ortalama Uyuşmazlığın Kurulması]{.kicker}

<!--en:688c35cf-->
$\boldsymbol{\varphi}(x)$ öznitelik gönderimi ve $\mathbf{m}_P = \mathbb{E}_{x \sim P}[\boldsymbol{\varphi}(x)]$ ortalama gömmesiyle Cauchy-Schwarz eşitsizliği $\|\mathbf{w}\|_2 \le 1$ üzerindeki supremumu analitik olarak çözer:

<!--en:ad70793a-->
- **Öznitelik zenginliği:** Doğrusal $\varphi(x) = x$, $\mathcal{N}(0,1)$ ile $\mathcal{N}(0,4)$ arasındaki varyans farkına karşı körken $\boldsymbol{\varphi}(x) = (x, x^2)$ bunları ayırır ($\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = 3$); karakteristik RBF çekirdeği ise $j = 0, \ldots, \infty$ tüm momentleri gömer.

<!--en:8764f183-->
::: {.slide title="Çekirdek Hilesi Supremumu Ortadan Kaldırır"}

<!--en:45044519-->
[Kapalı Biçimli İkili Beklentiler]{.kicker}

<!--en:06acf4a4-->
$\|\mathbf{m}_P - \mathbf{m}_Q\|_2^2$ ifadesini $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ üzerinden açmak üç ikili çekirdek beklentisi verir:

<!--en:51730f41-->
- **Eğitilecek eleştirmen yoktur:** Karakteristik çekirdekler için grup içi benzerliklerden gruplar arası benzerliğin iki katının çıkarılması ancak ve ancak $P = Q$ olduğunda sadeleşerek $0$ değerini verir.

<!--en:f9e0cfdc-->
::: {.slide title="Karakteristik Çekirdekler ve Kapalı Biçimli RBF MMD"}

<!--en:f95f4d1b-->
[Sonsuz Boyutlu Öznitelik Uzayları]{.kicker}

<!--en:7fe823e5-->
Sonlu dereceli her polinom çekirdek ($k(x, x') = xx' + x^2 x'^2$ gibi) daha yüksek momentlere karşı kördür. $\ell > 0$ uzunluk ölçekli **RBF çekirdeğini** $k(x, x') = \exp\!\big(-\frac{\|x - x'\|^2}{2\ell^2}\big)$ seçmek tüm momentleri aynı anda karşılaştırır:

<!--en:4e145042-->
- **Sonsuz öznitelik açılımı:** $e^{-(x-x')^2/(2\ell^2)} = e^{-x^2/(2\ell^2)}e^{-x'^2/(2\ell^2)}\sum_{j=0}^\infty \frac{(xx'/\ell^2)^j}{j!}$ çarpanlara ayırması, sonsuz sayıdaki sönümlü tekterimli $\varphi_j(x) = \frac{x^j}{\ell^j\sqrt{j!}}e^{-x^2/(2\ell^2)}$ özniteliği üzerindeki bir iç çarpımı açığa çıkarır.

<!--en:8a11cc3e-->
- **Karakteristik özellik:** Bu öznitelikler tüm dağılımları ayırdığından $\textrm{MMD}(P, Q) = 0 \iff P = Q$ sağlanır ve RBF-MMD olasılık dağılımları üzerinde gerçek bir metrik olur (Gretton vd., 2012).

<!--en:a6da5bbc-->
- **Gauss dağılımlarında kapalı biçim ($\ell = 1$):** $Z \sim \mathcal{N}(\mu, s^2)$ için $\mathbb{E}[e^{-Z^2/(2\ell^2)}] = (1 + s^2/\ell^2)^{-1/2}e^{-\mu^2/(2(\ell^2+s^2))}$ kullanılarak:
  - Varyansı farklı $\mathcal{N}(0, 1)$ ile $\mathcal{N}(0, 4)$ üzerinde $x - x' \sim \mathcal{N}(0, 2)$, $y - y' \sim \mathcal{N}(0, 8)$ ve $x - y \sim \mathcal{N}(0, 5)$ olduğundan $\textrm{MMD}^2 = \frac{1}{\sqrt{3}} + \frac{1}{\sqrt{9}} - \frac{2}{\sqrt{6}} \approx 0.0942$ bulunur.
  - Kaydırılmış $\mathcal{N}(0, 1)$ ile $\mathcal{N}(d, 1)$ Gauss dağılımları üzerinde $\textrm{MMD}^2 = \frac{2}{\sqrt{3}}(1 - e^{-d^2/6})$ olup $d \gg \ell$ iken doyuma ulaşır.

<!--en:82330c4f-->
::: {.slide title="Örneklemlerden Yansız U-İstatistiği Tahmini"}

<!--en:4b32e6e7-->
[Eleştirmen Olmadan İki Örneklem Testi]{.kicker}

<!--en:55ce74ed-->
Sonlu $\{x_i\}_{i=1}^n \sim P$ ve $\{y_j\}_{j=1}^m \sim Q$ örneklemleri verildiğinde köşegen üzerindeki öz-çiftleri ($i = j$, örneklem içi benzerlikleri $k(x_i, x_i)/n = 1/n$ kadar yukarı doğru yanlı kılar) dışarıda bırakmak yansız bir U-istatistiği tahmin edicisi verir:

<!--en:4bf38f5e-->
::: {.slide title="Tanık Fonksiyon ve Kuyruk Gradyanının Sönümlenmesi"}

<!--en:d7eb4770-->
[Sabit Bant Genişlikli MMD Neden Miyoptur?]{.kicker}

<!--en:6ce68d3e-->
$\textrm{MMD}(P, Q)$ içindeki en büyük farka hangi $g^\star \in \mathcal{G}$ test fonksiyonu ulaşır?

<!--en:575e5de5-->
- **Kapalı biçimli tanık fonksiyon:** Cauchy-Schwarz gereği $\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$ olduğundan optimal denetçi (**tanık**) şöyledir:
  $$g^\star(x) \propto \mathbb{E}_{X \sim P}[k(x, X)] - \mathbb{E}_{Y \sim Q}[k(x, Y)]$$

<!--en:2d769f81-->
- **İşaret geçişi:** $P$ baskınken pozitif, $Q$ baskınken negatiftir ($\mathcal{N}(0, 1)$ ile $\mathcal{N}(0.5, 1)$ karşılaştırmasında $x = 0.25$ noktasında $0$ değerini keser).

<!--en:8f0d9442-->
- **Sönümlenen kuyruk gradyanları:** Bir üretici örnekleri $\nabla g^\star(y)$ boyunca yokuş yukarı iter, ancak kuyruklarda birkaç $\ell$ uzunluk ölçeğinin ötesinde $g^\star(x)$ düzleşerek $0$ olur.

<!--en:7edcacb1-->
::: {.slide title="Optimal Taşıma ve Wasserstein-1 Uzaklığı"}

<!--en:c4c11ecd-->
[Olasılık Kütlesini Taşıma]{.kicker}

<!--en:95ddc565-->
*Her* $d$ uzaklığında kararlı bir gradyanı korumak için uzayın $\|x - y\|$ taban uzaklığını hesaba katmalıyız. Bir **taşıma planı** (veya *eşleşme*) $\gamma \in \Pi(P, Q)$, marjinalleri $P$ ve $Q$ olan $(x, y)$ üzerinde bir bileşik dağılımdır:

<!--en:87de636d-->
- **Fiziksel anlamı (Monge, 1781):** $\gamma(x, y)$, $x$ kaynağından $y$ çukuruna ne kadar toprak taşındığını belirtir; $W_1(P, Q)$ ise $P$ dağılımını $Q$ biçimine dönüştürmek için gereken en küçük toplam **kütle $\times$ uzaklık** işidir.

<!--en:ada6153d-->
- **Her $d$ ayrıklığında tam uzaklık geri kazanımı:**
  - **Ayrık nokta kütleleri ($\delta_0$ ve $\delta_d$):** Biricik eşleşme tüm kütleyi $(0, d)$ üzerine koyar ve $\pm 1$ gradyanıyla $W_1(\delta_0, \delta_d) = |d|$ verir.
  - **Kaydırılmış Gauss dağılımları ($\mathcal{N}(0, 1)$ ve $\mathcal{N}(d, 1)$):** $y = x + d$ ötelemesinin maliyeti $d$ değeridir ve Jensen eşitsizliği gereği $\mathbb{E}_\gamma|x - y| \ge |\mathbb{E}_P[X] - \mathbb{E}_Q[Y]| = |d|$ olduğundan tüm $d > 0$ için sabit $1$ eğimiyle $W_1 = |d|$ elde edilir.

<!--en:f7f276e8-->
::: {.slide title="Taşıma Planlarının ve 1B CDF Alanlarının Görselleştirilmesi"}

<!--en:70c5b66c-->
[Monge-Kantorovich Geometrisi]{.kicker}

<!--en:80e7dc69-->
Gerçel doğru üzerinde $\{0, 1, 2, 3, 4, 5\}$ atomlarında sola ağırlıklı bir $P$ dağılımını sağa ağırlıklı bir $Q$ dağılımına dönüştürmek, dikey $|F_P(t) - F_Q(t)|$ farklarının toplamı $W_1 = 1.7$ eden aralıklar boyunca kütle taşır:

<!--en:b1d55e7c-->
::: {.slide title="Kantorovich-Rubinstein Dualitesi: 1-Lipschitz Eleştirmenler"}

<!--en:80bb47a7-->
[Primal Doğrusal Programdan Dual IPM'ye]{.kicker}

<!--en:dec3ead4-->
Doğrusal programlama güçlü dualitesi, $\gamma \in \Pi(P, Q)$ eşleşmeleri üzerindeki primal optimal taşıma infimumunu **1-Lipschitz eleştirmenler** üzerinde dual bir IPM supremumuna dönüştürür:

<!--en:eaabee37-->
- **Tek satırda zayıf dualite:** $\|g\|_{\textrm{Lip}} \le 1$ için noktasal olarak $g(x) - g(y) \le \|x - y\|$ sağlandığından $\mathbb{E}_\gamma$ beklentisi almak $\mathbb{E}_P[g] - \mathbb{E}_Q[g] \le \mathbb{E}_\gamma[\|x - y\|]$ eşitsizliğini verir.

<!--en:1b677f5b-->
::: {.slide title="Tam 1B Optimal Taşıma: CDF'ler Arasındaki Alan"}

<!--en:cf399190-->
[Gerçel Doğru Üzerinde Dört Adımlı İspat]{.kicker}

<!--en:905d3628-->
Tek boyutta Kantorovich-Rubinstein dualitesi ile primal optimal taşımanın her ikisi de $F_P(t) = \Pr(X \le t)$ ve $F_Q(t) = \Pr(Y \le t)$ birikimli dağılım fonksiyonları arasındaki alana indirgenir:

<!--en:097ceeb6-->
- **Adım 1 (Herhangi bir plan üzerinde alt sınır):** $|X - Y| = \int \mathbf{1}(t \text{ between } X \text{ and } Y)\,dt$ yazıp $\mathbb{E}_\gamma$ beklentisi almak, $t$ noktasını geçen net kütlenin en az $|\gamma(X \le t < Y) - \gamma(Y \le t < X)| = |F_P(t) - F_Q(t)|$ olduğunu gösterir.

<!--en:82c6ada4-->
- **Adım 2 (Monoton kantil eşleşmesi bu alana ulaşır):** $U \sim \mathrm{Unif}(0, 1)$ olsun ve $X = F_P^{-1}(U)$, $Y = F_Q^{-1}(U)$ kantillerini eşleştirelim. $X$ ve $Y$ hiçbir $t$ noktasından zıt yönlerde kütle geçirmediğinden maliyeti $\int |F_P(t) - F_Q(t)|\,dt$ integraline eşittir.

<!--en:472e7d9a-->
- **Adım 3 ve 4 (Optimal 1-Lipschitz dual eleştirmen):** Fubini teoremi gereği $\mathbb{E}_P[g] - \mathbb{E}_Q[g] = \int_{-\infty}^\infty g'(t)(F_Q(t) - F_P(t))\,dt$ olup $g'(t) = \textrm{sign}(F_Q(t) - F_P(t)) \in \{\pm 1\}$ eğiminde $\int |F_P(t) - F_Q(t)|\,dt$ değerine ulaşır. $\blacksquare$

<!--en:fd129a4b-->
::: {.slide title="1B Taşımanın Doğrulanması: CDF Alanı ve 36 Değişkenli Doğrusal Program"}

<!--en:e0b5c40b-->
[Altı Noktalı Çözümlü Örnek]{.kicker}

<!--en:63f816d6-->
6 noktalı karşılaştırma ölçütünde beş CDF farkını toplamak ($0.25 + 0.35 + 0.50 + 0.35 + 0.25 = 1.7$), 36 değişkenli doğrusal programı çözmek ve monoton kantil eşleşmesini hesaplamak hep birlikte $W_1 = 1.7000$ sonucunu döndürür:

<!--en:3d182dad-->
::: {.slide title="Karesel Maliyetli W₂ ve Fréchet Inception Uzaklığı"}

<!--en:75397cce-->
[Kesin Dışbükeylik ve Gauss Kapalı Biçimi]{.kicker}

<!--en:3d3fb126-->
$|x - y|$ yerine karesel $\|x - y\|^2$ uzaklığını koymak **Wasserstein-2 ($W_2$)** uzaklığını tanımlar:

<!--en:f60054eb-->
- **1B durumunda kesin kesişmeme:** $x < x'$ ve $y < y'$ için şeritleri çözmek $2(x' - x)(y' - y) > 0$ kazandırır ve monoton kantil eşleşmesini kesin olarak biricik kılar.

<!--en:61f99f2c-->
- **Fréchet Inception Uzaklığı (FID):** Çok değişkenli Gauss $W_2^2$ formülü öznitelik uzayında görüntü üreticilerini değerlendirir.

<!--en:d85e368b-->
::: {.slide title="Entropik Düzenlileştirme ve Gibbs Çekirdeği"}

<!--en:6a6e33c0-->
[Hızlı ve Türevlenebilir Taşıma]{.kicker}

<!--en:e49297bd-->
$n \ge 2$ boyutlarında 1B CDF formülü yoktur ve $N^2$ değişkenli bir doğrusal programı çözmek $\mathcal{O}(N^3 \log N)$ maliyetlidir. **Entropik optimal taşıma** (Cuturi, 2013) düzgün planları teşvik etmek üzere $\varepsilon > 0$ şiddetinde bir entropi cezası ekler:

<!--en:e2711366-->
- **Lagrange köşegen ölçekleme çözümü:** $\sum_j \gamma_{ij} = p_i$ satır toplamları için $\xi_i$ ve $\sum_i \gamma_{ij} = q_j$ sütun toplamları için $\zeta_j$ çarpanlarını tanımlayıp $\frac{\partial \mathcal{L}}{\partial \gamma_{ij}} = C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$ eşitlemek şunu verir:
  $$\gamma_{ij} = e^{\xi_i/\varepsilon} e^{-C_{ij}/\varepsilon} e^{\zeta_j/\varepsilon} \iff \boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\,\mathbf{K}\,\textrm{diag}(\mathbf{b}), \qquad K_{ij} = e^{-C_{ij}/\varepsilon}$$

<!--en:f571ab7c-->
- Optimal düzenlileştirilmiş eşleşme, pozitif $\mathbf{a}, \mathbf{b} > \mathbf{0}$ satır ve sütun vektörleriyle yeniden ölçeklenmiş eleman bazlı **Gibbs çekirdeği** $\mathbf{K} = e^{-\mathbf{C}/\varepsilon}$ matrisinden ibarettir.

<!--en:6c6b1d37-->
::: {.slide title="Sinkhorn Matris Ölçeklemesi ve ε Ödünleşimi"}

<!--en:598903a0-->
[Ardışık Marjinal İzdüşümleri]{.kicker}

<!--en:4e8d1f1f-->
$\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\mathbf{K}\textrm{diag}(\mathbf{b})$ üzerinde $\boldsymbol{\gamma}_\varepsilon^\top\mathbf{1} = \mathbf{q}$ ve $\boldsymbol{\gamma}_\varepsilon\mathbf{1} = \mathbf{p}$ kısıtlarını sağlamak için **Sinkhorn-Knopp**, $\mathcal{O}(N^2)$ maliyetli iki matris-vektör bölmesini ardışık olarak uygular:

<!--en:f6de1946-->
- **GPU'lar üzerinde türevlenebilir:** Gradyanlar açılmış Sinkhorn adımları üzerinden doğrudan geriye yayılır.

<!--en:069fc4fc-->
- **$\varepsilon$ ödünleşimi:** Büyük $\varepsilon$ hızlı yakınsar ama $\boldsymbol{\gamma}_\varepsilon$ planını bulanıklaştırır; küçük $\varepsilon \to 0$ tam doğrusal programı geri kazanır ancak adım sayısı hızla büyür ($\varepsilon = 0.5$ değerinden $0.1$ değerine geçerken $800\times$ üzerinde artış).

<!--en:a74f6faa-->
::: {.slide title="6 Noktalı Izgarada Farklı ε Değerlerinde Sinkhorn Yakınsaması"}

<!--en:45dde93b-->
[Keskinlik ve Yineleme Bütçesi]{.kicker}

<!--en:944cae14-->
Karesel $C_{ij} = (x_i - x_j)^2$ maliyetinde ($10$ monoton rota boyunca $W_2^2 = 3.50000$), $\varepsilon$ değerini $2.0$ düzeyinden $0.1$ düzeyine indirmek yineleme sayısını $50$'den $\sim 150{,}000$ düzeyine çıkarırken ısı haritasını tam merdiven biçimine keskinleştirir:

<!--en:71d18e80-->
::: {.slide title="Sabit Çekirdekler ve Eleştirmenler: Boyut Laneti"}

<!--en:495176f8-->
[İstatistiksel ve Hesaplamalı Ödünleşimler]{.kicker}

<!--en:aa94fd64-->
- **Sabit çekirdekli MMD:** Her $n$ boyutunda **boyuttan bağımsız $\mathcal{O}(N^{-1/2})$ örneklem hatasına** sahip kapalı biçimli $\mathcal{O}(N^2)$ U-istatistiğidir, ancak $d \gg \ell$ olduğunda kuyruk gradyanları sıfırlanır.

<!--en:c345af60-->
- **Wasserstein-1 ($W_1$):** Her $d$ uzaklığında birim gradyan sağlar, ancak $n > 2$ için deneysel örneklemden örnekleme $W_1$ tahmini **$\mathcal{O}(N^{-1/n})$ boyut lanetine** yakalanır (WGAN'da sinirsel eleştirmen kısıtlamasını gerektirir).

<!--en:4d28ff36-->
::: {.slide title="Kavram Kontrolü: Deneysel TV, 1B W₁ ve Eleştirmenler"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:143d94c2-->
IPM'lere ve optimal taşımaya ilişkin anlayışınızı sınayın:

<!--en:3c981388-->
1. **Deneysel Toplam Değişim başarısızlığı:** $\mathcal{N}(0, 1)$ dağılımından her biri $N = 1{,}000$ noktalı bağımsız iki örneklem çekiyorsunuz. İki deneysel $\hat{P}_N$ ve $\hat{Q}_N$ dağılımı arasındaki tam Toplam Değişim uzaklığı nedir ve yansız RBF-$\textrm{MMD}^2$ tahmin edicisi bunun yerine ne raporlar?

<!--en:e65f8acc-->
2. **Yeniden ölçekleme altında 1B Wasserstein ve TV:** $\{0, 1, 2\}$ atomları üzerinde desteklenen $P = (0.6, 0.3, 0.1)$ ve $Q = (0.2, 0.5, 0.3)$ için $\textrm{TV}(P, Q)$ ve $W_1(P, Q)$ değerlerini hesaplayın. Atomlar $\{0, 2, 4\}$ kümesine gerilirse her iki niceliğe ne olur?

<!--en:e0d01c7c-->
3. **Varyans kayması için optimal eleştirmen:** $P = \mathcal{N}(0, 1)$ ve $Q = \mathcal{N}(0, 4)$ için 1B monoton eşleşme $X \mapsto Y = 2X$ dönüşümünü yapar. Bu eşleşmeyi kullanarak $W_1(P, Q)$ uzaklığını hesaplayın ve optimal 1-Lipschitz $g^\star(x)$ eleştirmenini belirleyin.

<!--en:7d39c680-->
::: {.slide title="Kavram Kontrolü: Deneysel TV, 1B W₁ ve Eleştirmenler (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:a4ccc99b-->
1. **Deneysel TV:** Sürekli çekilişler neredeyse kesin olarak sıfır ortak nokta paylaştığından ilk örneklemin göstergesi $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.0$ verir; buna karşılık yansız RBF-$\textrm{MMD}^2$ birinci mertebe gürültüyü sadeleştirir ve $\approx 0.000 \pm 0.002$ raporlar.

<!--en:3b021fee-->
2. **3 atom üzerinde 1B $W_1$:** $\textrm{TV} = 0.4$ bulunur. CDF'ler $F_P = (0.6, 0.9, 1.0)$ ve $F_Q = (0.2, 0.7, 1.0)$ olup birim aralıklar boyunca farklar $|F_P - F_Q| = (0.4, 0.2)$ değerindedir; dolayısıyla $W_1 = 0.4(1) + 0.2(1) = 0.6$ olur. Atomları $\{0, 2, 4\}$ kümesine germek aralık genişliklerini iki katına çıkarır ($\Delta x = 2$) ve $\textrm{TV} = 0.4$ değişmez kalırken $W_1 \to 1.2$ değerini ikiye katlar.

<!--en:5f61d7a1-->
3. **Gauss varyans kayması:** $Y = 2X$ altında $|X - Y| = |X|$ olduğundan $W_1 = \mathbb{E}_{X \sim \mathcal{N}(0,1)}[|X|] = \sqrt{2/\pi} \approx 0.798$ elde edilir. $t < 0$ için $F_P(t) < F_Q(t)$ ve $t > 0$ için $F_P(t) > F_Q(t)$ sağlandığından optimal eleştirmenin eğimi $g'(t) = -\textrm{sign}(t)$ olur ve (geniş örnekleri içe doğru çeken) $g^\star(x) = -|x|$ fonksiyonunu verir.

<!--en:156441ab-->
::: {.slide title="Özet: İntegral Olasılık Metrikleri ve Taşıma"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:94793579-->
| Yöntem / Uzaklık | Matematiksel Tanım | Örneklem Karmaşıklığı / Hesaplama | Geometrik Menzil ve Derin Öğrenmedeki Rolü |

<!--en:aa94c719-->
| **IPM şablonu** | $\sup_{g \in \mathcal{G}}(\mathbb{E}_P[g] - \mathbb{E}_Q[g])$ | $\mathcal{G}$ denetçi sınıfının zenginliğiyle belirlenir | TV ($|g|\le 1/2$), MMD (RKHS yuvarı) ve $W_1$ ($\textrm{Lip}_1$) metriklerini birleştirir |

<!--en:8360916c-->
| **Çekirdek MMD** | $\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = (\mathbb{E}[k_{PP} + k_{QQ} - 2k_{PQ}])^{1/2}$ | Her $n$ boyutunda $\mathcal{O}(N^{-1/2})$; kapalı biçimli U-istatistiği | RBF çekirdeği için karakteristik; iki örneklem testleri için ideal, $d \gg \ell$ için düz |

<!--en:2c5aefee-->
| **Wasserstein-1 ($W_1$)** | $\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\| = \sup_{\|g\|_{\textrm{Lip}}\le 1}(\mathbb{E}_P g - \mathbb{E}_Q g)$ | 1B: $\int |F_P - F_Q|\,dt$; $n$ boyut: $\mathcal{O}(N^{-1/n})$ deneysel hız | Her $d$ uzaklığında sabit birim eğim; WGAN'ın temeli |

<!--en:1defb0bb-->
| **Wasserstein-2 ($W_2$)** | $(\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\|^2)^{1/2}$ | 1B durumunda biricik monoton plan; kapalı biçimli Gauss Fréchet uzaklığı | Kesişen yolları cezalandırır; FID değerlendirmesini ve akış eşleştirme optimal taşımasını güçlendirir |

<!--en:f5f6e816-->
| **Sinkhorn entropik OT** | $\min_{\gamma \in \Pi(\mathbf{p},\mathbf{q})} \langle \boldsymbol{\gamma}, \mathbf{C} \rangle + \varepsilon \langle \boldsymbol{\gamma}, \log \boldsymbol{\gamma} - \mathbf{1} \rangle$ | $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})e^{-\mathbf{C}/\varepsilon}\textrm{diag}(\mathbf{b})$; adım başına $\mathcal{O}(N^2)$ | GPU üzerinde türevlenebilir hızlı taşıma; bulanıklık ($\varepsilon$) ile yineleme sayısını dengeler |
