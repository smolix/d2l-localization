<!--en:49cd66f0-->
# Skor Tabanlı Karşılaştırmalar

<!--en:f73ee0d3-->
Bir softmax katmanı on adet logiti üstellerini alıp toplamlarına bölerek olasılıklara dönüştürür ve kimse o toplam üzerine ikinci kez düşünmez. Şimdi bir sinir ağının on sınıfa değil, olası her girdiye bir puan atamasına izin verdiğimizi hayal edin. Uzlaşı gereği işaret ters çevrilir: ağ, makul girdiler için düşük (bir logitin yüksek olacağı yerde) ve makul olmayanlar için yüksek bir $E(\mathbf{x})$ enerjisi üreterek $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$ ile orantılı bir yoğunluk tanımlar. On sınıf üzerindeki toplam, yüksek boyutlarda tamamen hesaplanamaz hale gelen tüm olası girdiler üzerindeki bir $Z = \int \tilde{q}(\mathbf{x})\, d\mathbf{x}$ integraline dönüşür. Böyle bir *enerji tabanlı model* bir girdinin diğerine kıyasla ne kadar makul olduğunu söyleyebilir, ancak gerçek olasılığını veremez.

<!--en:8b06a213-->
Şimdiye dek geliştirdiğimiz dağılım karşılaştırmalarının hiçbiri bu durumla başa çıkamaz. Maksimum olabilirlik normalleştirilmiş $q = \tilde{q}/Z$ yoğunluğuna ihtiyaç duyar. İster bir eleştirmenden (:numref:`sec_mdl-f-gan-dual`), ister bir çekirdekten, isterse bir taşıma planından (:numref:`sec_mdl-test-functions-transport`) kurulsun örneklem tabanlı yöntemler $Z$'den kaçınır; ancak modelden örnek çekmeyi gerektirir ve bir enerji fonksiyonu kendiliğinden örnek üretmez. Her örnek, her adımı ağ üzerinden bir gradyan gerektiren ve daha düşük enerjiye doğru çok sayıda küçük gürültülü adım atan uzun bir rastgele yürüyüşle üretilmek zorundadır (:numref:`sec_mdl-langevin-sampling`).

<!--en:cd2e061c-->
Buna karşılık tek bir gradyan hesaplamak ucuzdur: yalnızca bir geri geçiş gerektirir ve ihtiyacımız olan tek şeyin bu olduğu ortaya çıkar. Log-yoğunluğun eğimini ölçen $\log \tilde{q}$ fonksiyonunun $\mathbf{x}$ girdisine göre gradyanı, bir sabitin eğimi sıfır olduğundan $Z$ çarpanını tamamen ortadan kaldırır. Bu gradyana *skor* adı verilir ve bu bölümde dağılımları yalnızca skorları kullanarak karşılaştırıyoruz. İki skor arasındaki ortalama karesel fark, difüzyon modellerinin (:numref:`chap_diffusion`) temelini oluşturan skor eşleştirme amacını verir. Yine de eğimleri karşılaştırmak, skor tabanlı bir model eğiten herkesin anlaması gereken önemli bir kör noktayla birlikte gelir: eğim tamamen yerel bir nicelik olduğundan, olasılık kütlesinin birbirinden uzakta yatan modlar arasında nasıl bölüşüldüğünü söyleyemez. Bu körlüğün tam olarak ne boyutta olduğunu ölçeceğiz.

<!--en:41157235-->
Önceki bölümlerde olduğu gibi $P$ yalnızca örneklemler aracılığıyla gözlemlediğimiz veri dağılımını, $Q$ ise artık yalnızca $s_Q$ skoru üzerinden bildiğimiz modeli gösterir. İki temel soru soruyoruz: eğimler arasındaki fark iki dağılım hakkında bize ne söyler (ve neyi kaçırır), ayrıca sonlu bir noktalar kümesinden ibaret olan verinin bir eğimi yokken eğimleri nasıl karşılaştırabiliriz? :numref:`sec_mdl-score-matching` doğrudan bu iki yanıtın üzerine inşa edilir. İlk okumada atlanabilecek üçüncü bir soruyu, örnek çekemediğimiz bir modelden bir örneklemin gelip gelmediğini nasıl sınayacağımızı da inceliyoruz. Son olarak bu bölümdeki tüm karşılaştırmaları bir eğitim amaçları tablosunda ve aralarından seçim yapmaya yönelik pratik ilkelerde bir araya getiriyoruz.

<!--en:3ff466c4-->
Yinelenen örneklerimiz tek boyutlu Gauss dağılımları ve iki bileşenli Gauss karışımlarıdır. Üç küçük yardımcı fonksiyonla başlıyoruz: `log_components` ve `log_mix`, kuyruklarda alt taşma yaşanmaması için en büyük terimi paranteze alarak bir Gauss karışımının log-yoğunluğunu kararlı biçimde hesaplar (:numref:`subsec_mdl-stable-softmax`); `kl` ise bir ızgara üzerinde iki yoğunluk arasındaki KL ıraksamasını nat cinsinden bulur.

<!--en:dce25bcd-->
## Skor ve Fisher Iraksaması

<!--en:c442c349-->
### Skor

<!--en:c7d0ebac-->
Uzaydaki her noktada skor yalın bir geometrik soruyu yanıtlar: yoğunluk hangi yönde ve ne kadar dik yükselir? Biçimsel olarak, türevlenebilir bir $p$ yoğunluğuna sahip bir $P$ dağılımı için **skor**, log-yoğunluğun *veri noktasına göre* gradyanıdır:

<!--en:1d394a27-->
Bunu, "skor" teriminin log-olabilirliğin *parametrelere* göre gradyanını ifade ettiği klasik istatistikle karıştırmamaya dikkat edin (:numref:`sec_mdl-maximum_likelihood`); burada türevi $\mathbf{x}$ değişkenine göre alıyoruz. Tek boyutlu bir $\mathcal{N}(\mu, \sigma^2)$ Gauss dağılımı için skor yalnızca şöyledir:

<!--en:1573d98d-->
bu ifade $x$ noktasını $1/\sigma^2$ sertliğiyle $\mu$ ortalamasına doğru geri çeken bir yay gibi davranır. Bir $p = \sum_k w_k\, p_k$ karışımı için zincir kuralını uygulamak, $r_k(x) = w_k p_k(x) / p(x)$ ifadesi $x$ noktasının $k$ bileşeninden gelmiş olma sonsal olasılığı ya da *sorumluluğu* olmak üzere $s(x) = \sum_k r_k(x)\, s_k(x)$ sonucunu verir. Böylece her nokta, bileşen yaylarının ağırlıklı bir bileşimini hisseder. Herhangi bir modun yakınında o modun sorumluluğu $1$'e yakındır ve nokta yalnızca o modun yayını hisseder; modlar arasındaki vadi boyunca sorumluluklar denetimi :numref:`fig_mdl-score-field` içinde gösterildiği gibi bir çekiciden diğerine düzgün biçimde devreder. Aşağıda sayısal kararlılık için sorumlulukları log uzayında hesaplayarak bu formülü doğrudan gerçekleştiriyoruz.

<!--en:9dfb0f56-->
![İki bileşenli bir Gauss karışımının skor alanı. Oklar log-yoğunluğun gradyanını gösterir: her modun yakınında alan o modun ortalamasına doğru çeken bir yay gibi davranır ve modlar arasındaki vadi boyunca sorumluluklar noktaları bir çekiciden diğerine devreder. Yoğunluk eşyükselti eğrileri başvuru amacıyla alta yerleştirilmiştir.](../img/mdl-it-score-field.svg)

<!--en:dc3df66e-->
Skoru enerji tabanlı modeller için bu denli yararlı kılan özellik, normalleştirme sabitini tamamen yok saymasıdır. $q(\mathbf{x}) = \tilde{q}(\mathbf{x}) / Z$ ise,

<!--en:b6ee908d-->
çünkü $Z$ sabiti $\mathbf{x}$ değişkenine bağlı değildir. Örneğin normalleştirilmemiş dördüncü dereceden $\tilde{q}(x) = e^{-x^4/4}$ yoğunluğunun skoru $-x^3$ biçimindedir ve $Z \approx 2.56$ olduğunu hiç öğrenmeden onu her noktada hesaplayabiliriz.

<!--en:da560fc6-->
### Fisher Iraksaması

<!--en:7986d107-->
Skorlar $Z$ sabitini düşürdüğünden skorlardan kurulan her karşılaştırma normalleştirilmemiş modellere doğrudan uygulanır. En doğal seçim, iki skor alanı arasındaki ortalama karesel farkın veri dağılımı altında ortalamasını alan ve **Fisher ıraksaması** olarak bilinen niceliktir:

<!--en:7fd99530-->
Açıkça $D_{\textrm{F}}(P\|Q) \geq 0$ olup her iki yoğunluk da aynı bağlantılı bölge üzerinde kesin pozitif olduğu sürece ancak ve ancak $P = Q$ olduğunda sıfırlanan gerçek bir ıraksamadır (:numref:`sec_mdl-what-is-a-divergence`). Bağlantılı bir bölge üzerinde skorların eşleşmesi $\log p - \log q$ farkını sabit olmaya zorlar ve her iki yoğunluğun integrali de $1$ olmak zorunda olduğundan bu sabit sıfır çıkar.

<!--en:878951da-->
İki Gauss dağılımını karşılaştırmak, Fisher ıraksaması ile KL ıraksaması arasındaki önemli bir farkı açığa çıkarır. Her iki dağılımın varyansı $\sigma^2$ ve ortalamaları arasındaki uzaklık $\Delta$ olduğunda skorları her $x$ noktasında sabit $\Delta/\sigma^2$ kadar farklılaşır; dolayısıyla,

<!--en:66024ad3-->
burada :numref:`sec_mdl-information_theory` içindeki Gauss KL formülü kullanılmıştır. $\sigma = 1$ olduğunda iki değer birbirine eşittir. Şimdi $x$ koordinatını $2$ çarpanıyla yeniden ölçekleyerek hem $\Delta$ hem de $\sigma$ değerini iki katına çıkaralım: KL ıraksaması değişmeden kalırken Fisher ıraksaması önceki değerinin dörtte birine düşer. Boyutsuz olan (nat cinsinden ölçülen) KL ıraksamasının aksine Fisher ıraksaması, karesi alınmış bir eğimin taşıması gerektiği üzere $1/x^2$ birimini taşır. Sayısal değeri bu nedenle verinin nasıl ölçeklendiğine bağlıdır; dolayısıyla bir veri kümesindeki skor eşleştirme kaybı başka bir veri kümesindeki kayıpla doğrudan karşılaştırılamaz ve nat cinsinden bir kodlama bütçesi olarak yorumlanamaz. Alıştırma :exref:`ex_mdl-divergences-distances-fisher-stein`a eşit olmayan varyanslar durumunu çözer.

<!--en:2ed2c400-->
### Uzak Modların Karışım Ağırlıkları

<!--en:042641f7-->
:eqref:`eq_mdl-fisher-div-def` içindeki beklenti, eğimler arasındaki farkın $P$ veri dağılımı üzerinden ortalamasını alır. Verinin birbirinden iyi ayrılmış birden çok modu bulunduğunda bu iki bileşen kötü bir etkileşime girer. Bire bir aynı Gauss bileşenlerinden kurulan, ancak karışım ağırlıkları birbiriyle değiştirilmiş iki karışımı ele alalım:

<!--en:295c480a-->
Dağılım olarak bu iki karışım birbirinden çok uzaktır. Modlar iyice ayrıldığında aralarındaki KL ıraksaması, $m$ ne kadar büyürse büyüsün ayrık $(0.7, 0.3)$ ve $(0.3, 0.7)$ ağırlık vektörlerinin KL ıraksaması olan $0.7 \log\tfrac{7}{3} + 0.3 \log\tfrac{3}{7} = 0.339$ nat değerine yaklaşır.

<!--en:d273abe4-->
Buna karşılık skorları neredeyse hiç farklılaşmaz. Her iki modun yakınında da o modun sorumluluğu *her iki* karışımda da $1$'e yakındır; dolayısıyla iki skor alanı da o modun yayına indirgenir. Açık biçimde (Alıştırma :exref:`ex_mdl-divergences-distances-score-blindness`b kapsamında türetildiği gibi) $P_w$ karışımının skoru şöyledir:

<!--en:a8f5547d-->
Bu ifade en solda $-(x + m)$ yayı, en sağda $-(x - m)$ yayı gibi davranır ve $x = c_w/m$ yakınında ikisi arasında geçiş yapar. $w$ karışım ağırlığının ifadeye *yalnızca* bu geçişin konumu üzerinden girdiğine dikkat edin. $m = 5$ değerinde geçiş, $w = 0.7$ için $x = 0.085$ ve $w = 0.3$ için $x = -0.085$ noktasında, yani yoğunluğun $e^{-m^2/2}/\sqrt{2\pi} \approx 1.5 \times 10^{-6}$ düzeyine düştüğü iki mod arasındaki boş vadinin tam ortasında yer alır. Veri, iki skorun uyuşmadığı bu tek bölgeye neredeyse hiç uğramaz. $m$ büyüdükçe her iki ıraksamayı da sayısal integrasyonla hesaplayalım; KL ıraksamasının $0.339$ nat civarında kalmasını, Fisher ıraksamasının ise kabaca $e^{-m^2/2}$ hızıyla çökmesini bekliyoruz.

<!--en:affe2025-->
Beklendiği üzere KL ıraksaması $0.339$ nat düzeyine yerleşirken Fisher ıraksaması dört büyüklük mertebesinden fazla düşerek yaklaşık $0.1$ değerinden kabaca $4 \times 10^{-6}$ düzeyine çakılır. $m = 5$ noktasında neredeyse boş olan vadinin öngördüğü gibi $e^{-m^2/2} = e^{-12.5} \approx 4 \times 10^{-6}$ mertebesindedir. Salt skorlardan kurulan bir kayıp, olasılık kütlesinin uzak modlar arasında nasıl bölüşüldüğünü göremez. Daha önce *bağlantılı* bir bölge üzerinde ısrar etmemizin nedeni budur: bağlantısız iki bölge üzerinde özdeş skorlar, $\log p - \log q$ farkının her bölgede farklı bir sabit değer almasına izin verir. Sonuç olarak Fisher ıraksaması en küçüklenerek eğitilen bir model, her modun konumunu ve biçimini doğru yakalasa bile verinin $70\%$ kütle koyduğu yere kütlesinin yalnızca $30\%$ kadarını koyabilir :cite:`Wenliang.Kanagawa.2020`.

<!--en:49f4f657-->
Neyse ki gürültü eklemek vadiyi doldurur. Her iki karışıma da standart sapması $2$ olan bağımsız Gauss gürültüsü eklersek her bileşenin varyansı $1$'den $5$'e yükselir. Daha önce birbirinden on standart sapma uzakta duran modlar artık yalnızca $4.5$ standart sapma uzaktadır ve vadideki yoğunluk $1.5 \times 10^{-6}$ düzeyinden kabaca $0.015$ düzeyine çıkar. Artık veri, iki skorun uyuşmadığı bölgeyi gerçekten ziyaret eder (Alıştırma :exref:`ex_mdl-divergences-distances-score-blindness`c bu kazancı sayısallaştırır). Difüzyon modellerinin skorları eşleştirmeden önce veriyi birçok ölçekte gürültüyle bozmasının başlıca nedenlerinden biri budur; :numref:`sec_diffusion-denoising` eğitilmiş sinir ağları üzerinde tam olarak bu kör noktayı ölçer.

<!--en:bff47777-->
## Stein Özdeşliği

<!--en:368973b1-->
Fisher ıraksaması ikinci ve daha da doğrudan bir engelle karşı karşıyadır: veri dağılımının skoru olan $s_P$ fonksiyonuna bağlıdır, oysa biz veriyi yalnızca örnekler olarak gözlemleriz. Sonlu bir noktalar kümesinin eğimi yoktur. $s_P$ teriminin ifadeye nereden girdiğini görmek üzere tek boyutta kareyi açalım:

<!--en:b9f2fff3-->
Üçüncü terim modelin sağladığı bir fonksiyonun veri üzerindeki beklentisidir; dolayısıyla doğrudan örneklemlerden tahmin edilebilir. İlk terim $Q$ modeline hiç bağlı olmadığından model uydururken veya modelleri sıralarken ilgisiz bir sabittir. Tüm güçlük, bilinmeyen veri skorunun model skoruyla çarpıldığı ortadaki çapraz terimde toplanır. Şaşırtıcı biçimde, her düzgün yoğunluğun sağladığı tek bir özdeşlik bu çapraz terimi tamamen ortadan kaldırır. Özdeşliği tek boyutlu bir yoğunluk için ifade edip ispatlıyor, ardından iki kez işe koşuyoruz: ilkin çapraz terimi kaldırmak üzere veri dağılımı üzerinde, ikincisinde ise bir örneklemin $Q$ modelinden gelip gelmediğini sınamak üzere model dağılımı üzerinde.

<!--en:a09f87b1-->
**Önerme (Stein özdeşliği).** *$p > 0$, skoru $s = (\log p)'$ olan $\mathbb{R}$ üzerinde türevlenebilir bir yoğunluk ve $g$, $x \to \pm\infty$ iken $g(x)\, p(x) \to 0$, $\mathbb{E}_p|g'| < \infty$ ve $\mathbb{E}_p|g\, s| < \infty$ koşullarını sağlayan türevlenebilir bir fonksiyon olsun. Bu durumda,*

<!--en:6c7530d9-->
**İspat.** Tanım gereği $s = p'/p$ olduğundan $p' = s\, p$ yazılır. Kısmi integrasyon (:numref:`subsec_mdl-integration-by-parts`) uygulandığında,

<!--en:dc2395f0-->
elde edilir; burada $g$ üzerindeki varsayımlar gereği sınır terimi sıfırlanır ve her iki integral de yakınsar. $\blacksquare$

<!--en:d294f4e4-->
Standart normal dağılım için $s(x) = -x$ olur ve Stein özdeşliği $\mathbb{E}[g'(X)] = \mathbb{E}[X g(X)]$ biçimini alır. Örneğin $g(x) = x$ seçmek hemen $\mathbb{E}[X^2] = 1$ sonucunu verir. Bu Gauss özel durumu Stein lemmasıdır :cite:`Stein.1981` ve genel biçimi :cite:`Stein.1986` çalışmasına aittir. Özdeşliği bu kadar güçlü kılan şey, bir eğime ilişkin bilgiyi beklentiler hakkında bir denkleme dönüştürmesidir; beklentiler ise tam olarak örneklemlerin tahmin edebildiği niceliklerdir.

<!--en:22b6e53e-->
### Skor Eşleştirme

<!--en:918639eb-->
Yalnızca örneklerini görsek bile $P$ veri dağılımının düzgün bir yoğunluğa sahip olduğunu varsayalım. Stein özdeşliğini ($s = s_P$ ile) $P$ dağılımına uygulamak ve test fonksiyonu olarak modelin skorunu ($g = s_Q$) seçmek $\mathbb{E}_P[s_Q' + s_Q\, s_P] = 0$ eşitliğini verir. Böylece :eqref:`eq_mdl-fisher-expanded` içindeki çapraz terim $-\mathbb{E}_P[s_Q']$ haline gelir ve $s_P$ tamamen elenir:

<!--en:3aa239e1-->
Kısmi integrasyon, türevi hiçbir türevi bulunmayan verinin üzerinden alıp modelin üzerine aktarmıştır. Sondaki $\tfrac{1}{2}\mathbb{E}_P[s_P^2]$ terimi her model için aynı olduğundan Fisher ıraksamasını en küçüklemek ilk beklentiyi, yani modelin bizzat sağladığı niceliklerin veri noktaları üzerindeki ortalamasını en küçüklemeye eşdeğerdir ve ne $Z$ ne de $s_P$ gerektirir. Bu yordama *skor eşleştirme* denir; :citet:`Hyvarinen.2005` bunu özellikle normalleştirilmemiş modelleri uydurmak amacıyla tanıtmış ve doğal görüntü yamaları üzerinde göstermiştir.

<!--en:1617dc64-->
:numref:`sec_mdl-fisher-divergence` içindeki normalleştirilmemiş dördüncü derece modelimiz bunun uygulamada ne kadar temiz çalıştığını gösterir. $s_Q(x) = -\theta x^3$ ve $s_Q'(x) = -3\theta x^2$ veren $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ üzerinden bir $\theta > 0$ ölçek parametresi tanımlayalım. Veri üzerindeki örneklem ortalamasını üst çizgiyle gösterirsek :eqref:`eq_mdl-score-matching-line` ifadesinin modele bağlı kısmı $\theta$ cinsinden yalın bir ikinci derece ifadeyle tahmin edilir:

<!--en:43290b1d-->
$e^{-\theta x^4/4}$ integralini hiç almadan yalnızca iki örneklem momenti parametreyi uydurmaya yeter. Maksimum olabilirlik $Z(\theta)$ gerektirir ve farklı bir tahmin ediciye yol açar (Alıştırma :exref:`ex_mdl-scores-unnormalized-quartic`); buna karşılık bir Gauss modelinde iki tahmin edici çakışır (Alıştırma :exref:`ex_mdl-scores-gaussian-score-matching`).

<!--en:bbe7e83e-->
Tek boyutta $s_Q'$ yalnızca fazladan tek bir türevdir. $\mathbb{R}^n$ uzayında ise Jacobi matrisinin izine, yani (her koordinat için bir tane olmak üzere) $n$ adet ikinci türevin toplamına dönüşür; bu da skoru hesaplayan tek geri geçişi $n$ geri geçişe çıkarır ve görüntüler için aşırı pahalı hale getirir. :numref:`sec_mdl-score-matching` skor eşleştirmeyi $\mathbb{R}^n$ uzayına genişletir, veriye gürültü eklemenin bu ikinci türevleri hesaplamaktan nasıl kaçındığını gösterir ve bu sonuçtan difüzyon modellerinin eğitim kaybını türetir.

<!--en:614d41d7-->
### Örneklemler İçin Uyum Testi

<!--en:ce40aaaa-->
Stein özdeşliği ters yönde, yani verilen bir örneklemin bir $Q$ modelinden gelip gelmediğini sınamak için de çalışır. Bizzat modele uygulandığında özdeşlik, geçerli her $g$ test fonksiyonu için $g' + g\, s_Q$ niceliğinin $Q$ altında sıfır ortalamaya sahip olduğunu söyler. $g$ fonksiyonunu $g' + g\, s_Q$ ifadesine gönderen doğrusal operatöre $Q$ modelinin *Stein operatörü* denir. Bazı $g$ seçimleri için $g' + g\, s_Q$ örneklem ortalaması sıfırdan uzaksa örneklemin $Q$ dağılımından çekilmediğine dair kanıt elde etmiş oluruz. Bu denetimin neye ihtiyaç duyduğuna dikkat edin: hiçbir $Z$ normalleştirme sabiti ve modelden çekilmiş hiçbir örnek olmaksızın yalnızca örneklem noktalarında hesaplanan model skoru.

<!--en:081a9594-->
Tek bir test fonksiyonu ne kadarını yakalayabilir? Model, skoru $-x$ olan $Q = \mathcal{N}(0, 1)$ olsun; böylece Stein operatörü $g$ fonksiyonunu $g'(x) - x\, g(x)$ ifadesine gönderir. $g(x) = 1$ seçimi örneklem ortalamasını sınayan $-x$ terimini, $g(x) = x$ seçimi ise ikinci momenti $1$ ile karşılaştıran $1 - x^2$ terimini verir. Yalın bir moment yorumu bulunmayan üçüncü bir seçenek olarak $g(x) = \sin x$ deneyelim. Aşağıda üç kaynaktan, yani gerçek model $\mathcal{N}(0, 1)$, kaydırılmış dağılım $\mathcal{N}(0.5, 1)$ ve genişletilmiş dağılım $\mathcal{N}(0, 4)$ üzerinden $200{,}000$ nokta çekiyor ve her test ortalamasını standart hatasıyla birlikte yazdırıyoruz. Yalnızca ilk iki momentten yola çıkarak kaydırılmış örneklemde $-0.5$ ve $1 - 1.25 = -0.25$, genişletilmiş örneklemde ise $0$ ve $1 - 4 = -3$ değerlerini görmeyi bekleriz.

<!--en:a620ead4-->
Modelin kendi örnekleminde her ortalama sıfırın birkaç standart hata yakınında kalır. Üç test fonksiyonunun tamamı yaklaşık $-0.50$, $-0.25$ ve $-0.15$ raporlayarak kaydırılmış örneklemi kolayca yakalar. Genişletilmiş örneklem ise farklı bir tablo ortaya koyar: ortalaması hâlâ sıfır olduğundan $g = 1$ sıfıra yakın (yüzde bir civarında) bir değer raporlar ve varyanstaki dört katlık hatayı tamamen kaçırır. Uyuşmazlığı yalnızca $g(x) = x$ ($-3$ civarı) ve $g(x) = \sin x$ ($-0.4$ civarı) yakalar. Tekil herhangi bir test fonksiyonu örneklemin yalnızca bir yönünü yoklar ve yanlış bir dağılım o yönde modelle kolayca uzlaşabilir.

<!--en:ac982d5e-->
$g = 1$ seçiminin kaymayı yakalayıp varyansı neden kaçırdığını görmek için düzgün herhangi bir $P$ veri dağılımının kendi $\mathbb{E}_P[g'] = -\mathbb{E}_P[g\, s_P]$ Stein özdeşliğini sağladığına dikkat edin. Bunu modelin Stein beklentisinde yerine koymak şunu verir:

<!--en:191998b9-->
Dolayısıyla test ortalaması, iki skor arasındaki farkın $g$ ile ağırlıklandırılmış halinden ibarettir. Kaydırılmış örneklemde bu skor farkı $-x + (x - 0.5) = -0.5$ sabitidir ve $g = 1$ bunu eksiksiz yakalar. Genişletilmiş örneklemde ise skor farkı $-x + x/4 = -\tfrac{3}{4}x$ biçiminde tek bir fonksiyondur; simetrik herhangi bir yoğunluğa karşı integrali $g = 1$ ile ağırlıklandırıldığında sıfır çıkar. Hiçbir tekil test fonksiyonu olası her skor farkıyla korelasyonlu olamaz.

<!--en:1e159305-->
## Çekirdek Stein Uyuşmazlığı

<!--en:c89a8cd4-->
Tek bir test fonksiyonu yalnızca tek bir özelliği denetlediğinden :numref:`sec_mdl-ipm-mmd` içinde maksimum ortalama uyuşmazlık (MMD) için yapılanı yaparız: bütün bir fonksiyon ailesi, yani doğurucu çekirdekli bir öznitelik uzayının birim yuvarındaki tüm fonksiyonlar üzerinden aynı anda sınama yapar ve en büyük ihlali alırız. Şaşırtıcı biçimde, sonsuz sayıda test fonksiyonu üzerindeki bu supremum bir kez daha veri noktası çiftleri üzerindeki çekirdek değerlendirmelerinden kurulan kapalı bir biçime indirgenir.

<!--en:a463be8a-->
$\mathcal{A}_Q$, $(\mathcal{A}_Q g)(x) = g'(x) + s_Q(x)\, g(x)$ ile tanımlanan $Q$ modelinin Stein operatörünü göstersin. Stein özdeşliği $\mathbb{E}_Q[\mathcal{A}_Q g] = 0$ olduğunu söyler; bu nedenle $P$ dağılımının model özdeşliğini ne ölçüde ihlal ettiğini $\sup_g \mathbb{E}_P[\mathcal{A}_Q g]$ ile ölçeriz.

<!--en:6511f9b5-->
$\boldsymbol{\varphi}$ öznitelik gönderimi ve $\|\mathbf{w}\| \leq 1$ ile $g(x) = \langle \mathbf{w}, \boldsymbol{\varphi}(x) \rangle$ biçimindeki test fonksiyonlarını ele alalım. Doğrusallık gereği Stein operatörü doğrudan öznitelikler üzerine etki eder: $\boldsymbol{\psi} = \boldsymbol{\varphi}' + s_Q\, \boldsymbol{\varphi}$ olmak üzere $(\mathcal{A}_Q g)(x) = \langle \mathbf{w}, \boldsymbol{\psi}(x) \rangle$ olur. Cauchy-Schwarz eşitsizliği uyarınca $\langle \mathbf{w}, \mathbb{E}_P[\boldsymbol{\psi}] \rangle$ iç çarpımının birim yuvar üzerindeki supremumu doğrudan $\big\| \mathbb{E}_P[\boldsymbol{\psi}] \big\|$ normuna eşittir. Bu normun karesini almak, bağımsız iki $x, x' \sim P$ çekilişi için $\mathbb{E}\langle \boldsymbol{\psi}(x), \boldsymbol{\psi}(x') \rangle$ beklentisini verir. İç çarpımı açmak, her biri $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ çekirdeği ve kısmi türevleri cinsinden yazılan dört terim üretir:

<!--en:ce6796b7-->
Bu dört terimi skor ağırlıklarıyla bir araya toplamak $Q$ modelinin **Stein çekirdeğini** tanımlar:

<!--en:331c1efb-->
Böylece karesel **çekirdek Stein uyuşmazlığı** (KSD), Stein çekirdeğinin veriden yapılan bağımsız iki çekiliş üzerindeki beklentisidir:

<!--en:5ff25df0-->
Bu beklenti yalnızca $P$ dağılımına bağlı olduğundan $P$'den çekilen bir $x_1, \ldots, x_N$ örneklemi şu yansız tahmin ediciyi verir:

<!--en:188f3662-->
bu ifade MMD için kullanılan köşegen dışı ikili ortalamanın aynısıdır. İstatistikte ayrık çoklular üzerindeki bu türden bir ortalamaya U-istatistiği denir; aşağıdaki `ksd2_ustat` fonksiyon adı buradan gelir.

<!--en:c96d0938-->
KSD'nin gerçekte neyi ölçtüğünü anlamak için :eqref:`eq_mdl-stein-score-diff` ifadesini $\boldsymbol{\varphi}$ vektörünün her koordinatına uygulayalım. Bu işlem $\mathbb{E}_P[\boldsymbol{\psi}] = \mathbb{E}_P[(s_Q - s_P)\, \boldsymbol{\varphi}]$ eşitliğini ve normun karesi alındığında şu bağıntıyı verir:

<!--en:3d84ef59-->
Dolayısıyla KSD, $D_{\textrm{F}}(P\|Q)$ Fisher ıraksamasının çekirdekle yumuşatılmış bir akrabasıdır: her noktada skor farkının tek tek karesini almak yerine $k(x, x')$ ile ağırlıklandırılmış veri noktası çiftleri boyunca skor farklarını birbiriyle çarpar. Ne yazık ki bu durum KSD'nin mod ağırlığı kör noktasını devraldığı, hatta daha da ağırlaştırdığı anlamına gelir. :numref:`sec_mdl-fisher-divergence` içindeki ayrık karışımlarda artık bir çiftteki *her iki* noktanın da skorların farklılaştığı boş vadiye düşmesi gerekir; bu nedenle $\mathrm{KSD}^2$, Fisher ıraksaması hızının karesi olan $e^{-m^2}$ mertebesinde sönümlenir (Alıştırma :exref:`ex_mdl-divergences-distances-score-blindness`e).

<!--en:34dee076-->
Her iki skor da bilindiğinde :eqref:`eq_mdl-ksd-score-diff` tam anakütle değerini öngörmemizi sağlar. Veri $P = \mathcal{N}(0, 1)$ olsun ve onu üç aday modele karşı sınayalım. Gerçek $\mathcal{N}(0, 1)$ modeline karşı skor farkı sıfırlanır ve $\mathrm{KSD}^2 = 0$ olur. Kaydırılmış $\mathcal{N}(1, 1)$ modeline karşı skor farkı her yerde $-(x - 1) - (-x) = 1$ değerindedir; dolayısıyla $\mathrm{KSD}^2 = \mathbb{E}[k(X, X')]$ bulunur. $\ell$ uzunluk ölçekli $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ RBF çekirdeği için bu ifade :numref:`sec_mdl-ipm-mmd` içinde karşılaştığımız Gauss integralinin aynısıdır: $X - X' \sim \mathcal{N}(0, 2)$ olduğundan beklenti $(1 + 2/\ell^2)^{-1/2}$ değerine eşit olur ve $\ell = 1$ noktasında $\mathrm{KSD}^2 = 1/\sqrt{3} \approx 0.577$ verir.

<!--en:f2600f95-->
Üçüncü adayımız, normalleştirme sabitine hiçbir zaman ihtiyaç duymadığımız :numref:`sec_mdl-fisher-divergence` içindeki normalleştirilmemiş dördüncü dereceden $\tilde{q}(x) = e^{-x^4/4}$ modelidir. Skoru $-x^3$ olduğundan skor farkı $x - x^3$ olur; :eqref:`eq_mdl-ksd-score-diff` içinde ortaya çıkan iki katlı integralin temel fonksiyonlar cinsinden kapalı bir biçimi yoktur, bu nedenle aşağıdaki `ksd2_population` fonksiyonu onu bir ızgara üzerinde sayısal integrasyonla hesaplar (bunu burada yalnızca yapay karşılaştırma ölçütümüzün gerçek veri yoğunluğunu bildiğimiz için yapabiliyoruz).

<!--en:b5a7cbf1-->
Tek boyutlu RBF çekirdeği için :eqref:`eq_mdl-stein-kernel` içindeki türevler $\partial_{x'} k = \frac{x - x'}{\ell^2}\, k$, $\partial_x k = -\frac{x - x'}{\ell^2}\, k$ ve $\partial_x \partial_{x'} k = \big(\frac{1}{\ell^2} - \frac{(x - x')^2}{\ell^4}\big)\, k$ biçimindedir. Aşağıdaki kodda `dk_dy` ikinci argümana göre türevi gösterir ve `kappa` matrisi $k_Q(x_i, x_j)$ değerlerini saklar. `ksd2_ustat` fonksiyonuna her modelin yalnızca skor fonksiyonunu geçirerek $\mathcal{N}(0, 1)$ dağılımından çekilen $2{,}000$ noktalık tek bir örneklemi üç modelin tamamına karşı sınıyoruz.

<!--en:a1b6bdd1-->
Gerçek modele karşı tahmin sıfırın binde birkaçı yakınında kalır (hatta sıfırın her yansız tahmin edicisinde olabileceği gibi hafifçe negatif bile çıkabilir). Kaydırılmış modele karşı genellikle yaklaşık $0.1$ hata payı içinde öngördüğümüz $1/\sqrt{3} \approx 0.58$ değerinin yakınına düşer. Dördüncü derece modele karşı ise onda birkaç düzeyinde olup sıfırdan açıkça uzaktır. Burada anakütle değeri $0.32$'dir; ancak kübik $-x^3$ skoru kuyruklarda hızla büyüyüp bir avuç uç noktanın ortalamaya baskın çıkmasına yol açtığından tek bir örneklem bu değeri kolayca $0.1$ veya daha fazla ıskalayabilir.

<!--en:2c6f510f-->
Her üç testte de yalnızca skor fonksiyonunun değiştiğine dikkat edin. Veri örneklemi sabitti, hiçbir modelden örnek çekmedik ve dördüncü derece modelin $Z \approx 2.56$ normalleştirme sabiti kodda hiçbir yerde görünmedi.

<!--en:5ecc251f-->
RBF çekirdeği kullanıldığında sıfır anakütle değeri güvenilirdir: skorlar üzerinde ılımlı düzenlilik koşulları altında düzgün veri yoğunlukları için $\mathrm{KSD}^2(P, Q) = 0$ eşitliği ancak ve ancak $P = Q$ olduğunda sağlanır :cite:`Liu.Lee.Jordan.2016,Chwialkowski.Strathmann.Gretton.2016`. Yine de iki karışımlı örneğimiz yararlı bir uyarı niteliğindedir: "kuramsal olarak sıfırdan farklı" olması, birbirinden çok uzak dağılımlarda değerin astronomik ölçüde küçük çıkmasını engellemez.

<!--en:b6703a37-->
KSD'yi $\mathbb{R}^n$ uzayına genişletmek yalnızca gösterimi değiştirir: $g$ bir vektör alanına, Stein operatörü $s_Q^\top g + \nabla \cdot g$ ifadesine, :eqref:`eq_mdl-stein-kernel` içindeki skaler çarpımlar vektör iç çarpımlarına ve son terim $\sum_i \partial_{x_i} \partial_{x'_i} k$ toplamına dönüşür. Uygulamada KSD, normalleştirilmemiş modeller için bir uyum iyiliği testi ve MCMC örnekleyicileri için bir tanı aracı olarak görev yapar. Stein operatörünü bizzat çekirdeğe uygulamak, parçacıkları $Q$ dağılımına doğru iten deterministik bir güncelleme yönü de verir; bu algoritma Stein değişimsel gradyan inişi olarak bilinir :cite:`Liu.Wang.2016`. Bu kitaptaki eğitim amaçlarının hiçbiri KSD'yi doğrudan kullanmaz.

<!--en:5598e5d6-->
## Eğitim Amaçları ve Iraksamaları

<!--en:0e658cf2-->
Önceki iki bölüm boyunca üç ana dağılım karşılaştırması ailesi kurduk; bu bölüm ise bunlara skor tabanlı iki karşılaştırma ekledi. :numref:`fig_mdl-divergence-taxonomy` bu üç aileyi ve ortak ıraksamalarını haritalandırır. Her üç ailenin de dışında kalan Fisher ıraksamasını ve KSD'yi dışarıda bırakır: KSD bir integral olasılık metriği biçimine (test fonksiyonları üzerinde bir supremum) sahip olsa da test sınıfı modelin skoruna bağlıdır ve bu nedenle $Q$ modeliyle birlikte değişir.

<!--en:4a9da3c7-->
![Oran, test fonksiyonu ve taşıma aileleri ile ortak üyeleri. f-ıraksamaları yoğunluk oranının dışbükey bir fonksiyonunun ortalamasını alır, integral olasılık metrikleri bir test fonksiyonları sınıfı üzerinde ortalama farklarını en büyükler ve optimal taşıma uzaklıkları kütle taşımanın en küçük maliyetini ölçer. Toplam değişim ilk iki aileye, Wasserstein-1 ise son iki aileye aittir. (Toplam değişim aynı zamanda kütleyi sıfırdan farklı herhangi bir uzaklığa taşımak için 1 birim ücret kesen bir taşıma maliyetidir; açıklık adına şemada gösterilmemiştir.) Kutucuk içindeki adlar metriktir; JS ve karesel Hellinger ıraksaması $d_{\mathrm{H}}^2$ ise birer metriğin karesidir.](../img/mdl-it-divergence-taxonomy.svg)

<!--en:e829a530-->
:numref:`tab_mdl-divergence-objectives` bu karşılaştırmalar üzerine kurulan eğitim amaçlarını düzenler. Tablo her amaç için modelden ve veriden neye ihtiyaç duyduğunu, ayrıca tam beklentilerden oluşan ideal limitte ve çekişmeli amaçlarda optimal bir eleştirmen (:numref:`sec_mdl-f-gan-dual` içinde gerçek ve üretilmiş örnekleri ayırt etmek üzere eğitilen yardımcı ağ) altında hangi ıraksamayı en küçüklediğini listeler. Dördüncü sütun :numref:`sec_mdl-divergences-distances` başında ele alınan tanısal test durumuna geri döner: tek bir noktada yoğunlaşmış $P = \delta_0$ verisi ve ondan $d$ uzaklıktaki $Q = \delta_d$ model örnekleri. $d$ değiştikçe sabit kalan herhangi bir karşılaştırma, böyle bir modeli veriye doğru yönelen hiçbir gradyan olmadan bırakır.

<!--en:bd444773-->
:Neye ihtiyaç duyduklarına göre sıralanmış eğitim amaçları ve ortalamalar tam, eleştirmen ise optimal olduğunda en küçükledikleri ıraksamalar. Nokta kütleleri sütunu $d \neq 0$ için $\delta_0$ ile $\delta_d$ arasındaki değeri verir; $f(0)$ ve $f'(\infty)$ sırasıyla $f(u)$ fonksiyonunun $0$ noktasındaki ve $f(u)/u$ oranının sonsuzdaki limitidir; MMD satırı ise $\ell$ uzunluk ölçekli RBF çekirdeğini kullanır.

<!--en:c72b02d4-->
| Amacın ihtiyaç duyduğu | Amaç | Iraksama | Aralarında $d$ uzaklık olan iki nokta kütlesi | İncelendiği yer |

<!--en:3ea906a1-->
| veri noktalarında model yoğunluğu | maksimum olabilirlik (otoregresif modeller, akışlar) | ileri KL | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |

<!--en:fd75d82f-->
| bir eleştirmen üzerinden her ikisinden örnekler | özgün GAN | Jensen-Shannon | $\log 2$, sabit | :numref:`sec_mdl-f-gan-dual` |

<!--en:4dfeef84-->
| bir eleştirmen üzerinden her ikisinden örnekler | f-GAN | seçilen $D_f$ | $f(0) + f'(\infty)$, sabit | :numref:`sec_mdl-f-gan-dual` |

<!--en:80bec6d6-->
| sabit çekirdek için eleştirmensiz her ikisinden örnekler | moment eşleştirme, iki örneklem testleri | MMD | $\textrm{MMD}^2 = 2 - 2e^{-d^2/(2\ell^2)}$, birkaç $\ell$ ötesinde düz | :numref:`sec_mdl-ipm-mmd` |

<!--en:0133a7ce-->
| her ikisinden örnekler, 1-Lipschitz eleştirmen | WGAN | $W_1$ | $d$ | :numref:`sec_mdl-optimal-transport` |

<!--en:3fa382fe-->
| model örnekleri, bu örneklerde model yoğunluğu, normalleştirilmemiş hedef | değişimsel çıkarım, VAE sonsalı | ters KL | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |

<!--en:2f9d9a1f-->
| model skoru, veri örnekleri | skor eşleştirme, difüzyon modelleri | Fisher | tanımsız (bir nokta kütlesinin skoru yoktur) | :numref:`sec_mdl-fisher-divergence` |

<!--en:dec8c23b-->
| model skoru, veri örnekleri | uyum iyiliği testleri, örnekleyici kalitesi | KSD | tanımsız (bir nokta kütlesinin skoru yoktur) | :numref:`sec_mdl-ksd` |

<!--en:d8ebabde-->
Yukarıdan aşağıya okunduğunda tablo, satırları bir modelin ne sunabildiğine göre sıralandığı için pratik bir karar rehberi görevi görür. Modelin normalleştirilmiş yoğunluğunu hesaplayabildiğiniz ve verinin görünebileceği her yerde pozitif kaldığı her durumda maksimum olabilirlikle eğitim yapın: ileri KL yalnızca veriye ihtiyaç duyar, yansız bir örneklem tahmini verir ve herhangi bir veri modunu açıkta bırakmayı cezalandırır. Bir model yalnızca örnek üretebildiğinde üç seçeneğiniz vardır. Bir GAN'da olduğu gibi öğrenilmiş bir eleştirmen eğitmek (:numref:`sec_basic_gan`), gerçek örnekleri üretilmiş olanlardan hangi özniteliklerin ayırdığını önceden bilmediğimiz görüntüler gibi karmaşık verilerin yalnızca örnek üreten modellerinde standart tercihtir. Günümüzde bunlar çoğunlukla difüzyon modellerinden damıtılmış tek adımlı üreticiler ve gizil otokodlayıcıların kod çözücüleridir. Öğrenilmiş bir eleştirmenin sakıncaları, tahmin edilen ıraksamanın aşağı yönlü yanlı olması ve model veriden uzaktayken düzleşmesidir (:numref:`sec_mdl-f-gan-dual`). $W_1$ her uzaklıkta sabit bir eğimi koruduğundan optimal 1-Lipschitz eleştirmeninde böyle düz bir bölge yoktur. Bununla birlikte eğitilmiş eleştirmenlerin kendi optimal sürümleri gibi davranması şart değildir: :numref:`subsec_gan_objectives_separated_start` içindeki deneyde eğitilmiş bir lojistik eleştirmen uzaktaki üretilmiş örneklerde hâlâ eğim sergiler ve olağan çift taraflı gradyan cezasıyla birim eğim yakınında tutulan bir $W_1$ eleştirmeni kendi üreticisini veriye taşır, ardından onun ötesine geçirir. Sabit bir çekirdek ikinci bir ağ eğitme gereğini tamamen ortadan kaldırır ve her boyutta $O(N^{-1/2})$ tahmin hatasına ulaşarak (:numref:`sec_mdl-ipm-mmd`) iki örneklem testleri ve örnek değerlendirmesi için ideal hale gelir. Sabit bir çekirdeğin MMD değeri ham verinin boyutu büyüdükçe zayıfladığından ve gradyanı birkaç uzunluk ölçeğinin ötesinde sıfırlandığından genellikle öğrenilmiş özniteliklere uygulanır.

<!--en:e753139e-->
Son üç satır normalleştirme sabitinin bilinmediği düzenekleri kapsar. *Hedef* yoğunluk normalleştirilmemişken *model* hem örnek hem de hesaplanabilir bir yoğunluk sunduğunda (değişimsel çıkarımda olduğu gibi), tek bir moda çökme riskiyle birlikte ters KL uygulanır. Modelin kendisi yalnızca skoru üzerinden bilindiğinde ise tıpkı difüzyon modellerinin yaptığı gibi (:numref:`sec_diffusion-denoising`) uzak mod ağırlıklarını gözden kaçırmaması için farklı ölçeklerde gürültü eklememiz koşuluyla (skor eşleştirme üzerinden) Fisher ıraksaması doğal seçimdir.

<!--en:1b972753-->
Bu tablo bize her amacın *hangi* karşılaştırmayı hedeflediğini söyler, ancak sonlu veriden onu ne kadar güvenilir tahmin edebileceğimizi söylemez. Son üç bölümdeki örneklem tabanlı her tahmin edici (eleştirmen sınırı, $\textrm{MMD}^2$ ve $\mathrm{KSD}^2$) tahmin hatası taşır; üstelik eleştirmen sınırı aşağı yönlü yanlıdır. Sonraki iki bölüm iki dağılımı karşılaştırmaktan iki rastgele değişken arasındaki bağımlılığı ölçmeye geçer: :numref:`sec_mdl-mutual-information` bir değişkenin diğeri hakkında ne kadar bilgi verdiğini tanımlamak için KL ıraksamasını kullanır, :numref:`sec_mdl-mi-estimation` ise $n$ çiftten oluşan bir örneklemin gerçekte ne kadar bağımlılığı belgeleyebileceğini sorar.

<!--en:30ac03ff-->
## Özet

<!--en:87f9b38d-->
Bir modelin normalleştirme sabiti hesaplanamaz olduğunda bile türev alındığında sabit yok olduğundan modeli girdiye göre log-yoğunluk gradyanı olan skoru üzerinden veriyle karşılaştırabiliriz. Fisher ıraksaması veri ve model skorları arasındaki karesel farkın ortalamasını alır; Stein özdeşliği ise tek bir kısmi integrasyonla bilinmeyen veri skorunu eleyerek skor eşleştirmeyi verir. Ne var ki skorlar tamamen yerel olduğundan olasılık kütlesinin uzak modlar arasında nasıl bölüşüldüğünü göremez: birbirinden on standart sapma ayrılmış iki karışımda KL ıraksaması $0.339$ nat kalırken Fisher ıraksaması $4 \times 10^{-6}$ düzeyine düşer. Stein özdeşliğini bunun yerine modele uygulamak, yalnızca modelin skorunu kullanarak örneklemleri sınayan çekirdek Stein uyuşmazlığını verir. Sonuç olarak doğru eğitim amacı modelinizin ne sunabildiğine göre belirlenir: normalleştirilmiş bir yoğunluk, örnekler veya bir skor.

<!--en:2294243a-->
## Alıştırmalar

<!--en:78cbd4ce-->
1. **Fisher ıraksaması ve Stein momentleri.** $\mathcal{N}(\mu, \sigma^2)$ dağılımının skorunun $-(x - \mu)/\sigma^2$ olduğunu hatırlayın.
    1. $\mathcal{N}(\mu_1, \sigma_1^2)$ ile $\mathcal{N}(\mu_2, \sigma_2^2)$ arasındaki :eqref:`eq_mdl-fisher-div-def` Fisher ıraksamasını kapalı biçimde hesaplayın ve varyanslar eşit olduğunda $(\mu_1 - \mu_2)^2 / (2\sigma^4)$ ifadesine indirgendiğini doğrulayın. Fisher ıraksaması simetrik midir?
    1. $\mathbb{E}[X^{k+1}] = k\, \mathbb{E}[X^{k-1}]$ özyinelemesini türetmek üzere $\mathcal{N}(0, 1)$ için :eqref:`eq_mdl-stein-identity` Stein özdeşliğini $g(x) = x^k$ fonksiyonuna uygulayın ve bunu kullanarak $\mathbb{E}[X^4]$ ile $\mathbb{E}[X^6]$ momentlerini hesaplayın. Özdeşliğin koşullarını sağlayan herhangi bir yoğunluk için $g(x) = 1$ ne verir?
    1. $\mathbb{R}$ üzerindeki bir $P$ dağılımının her mertebeden sonlu momentlere sahip olduğunu ve her $g$ polinomu için $\mathbb{E}_P[g'(X) - X g(X)] = 0$ sağladığını varsayın. Normal dağılımın kendi momentleriyle biricik olarak belirlendiği olgusunu kullanarak neden $P = \mathcal{N}(0, 1)$ olduğunu açıklayın. Şimdi $P(X = 1) = P(X = -1) = \tfrac{1}{2}$ olsun; bu dağılımın derecesi en fazla $2$ olan her $g$ polinomu için özdeşliği sağladığını, ancak $g(x) = x^3$ için sağlamadığını gösterin. Bu durum Stein özdeşliğini yalnızca sabit bir dereceye kadarki polinomlar üzerinde denetleyen bir uyum iyiliği testi açısından ne anlama gelir?
   :exlabel:`ex_mdl-divergences-distances-fisher-stein`

<!--en:e45da74f-->
1. [code] **Karışım ağırlıklarına karşı skor körlüğü.** ● $P_w = w\, \mathcal{N}(-m, 1) + (1 - w)\, \mathcal{N}(m, 1)$ olsun.
    1. Metin $m \in \{1, 3, 5\}$ için $D_{\textrm{F}}(P_{0.7}\|P_{0.3})$ ve $D_{\textrm{KL}}(P_{0.7}\|P_{0.3})$ değerlerini hesaplar. Hesabı $m \in \{1, \ldots, 6\}$ kümesine genişletin. KL ıraksamasının $0.4 \log\tfrac{7}{3} \approx 0.339$ değerine yaklaştığını gösterin ve $\log D_{\textrm{F}}$ değerini $m^2$ karşısında uydurarak Fisher ıraksamasının sönümlenme hızını belirleyin.
    1. Bileşen sorumluluklarından $s_w(x) = -x + m \tanh(m x - c_w)$ skor formülünü türetin. $s_{0.7}$ ile $s_{0.3}$ skorlarının en çok $x = 0$ noktasında $0.8\,m$ kadar ayrıştığını gösterin ve Fisher ıraksaması integralinde $u = m x$ dönüşümü yaparak büyük $m$ için ($C$ yalnızca ağırlıklara bağlı olmak üzere) $C\, m\, e^{-m^2/2}$ biçiminde ölçeklendiğini gösterin. Bunu (a) şıkkında uydurduğunuz hızla karşılaştırın. Bu sonuç skor eşleştirme ile öğrenilen karışım ağırlıkları açısından ne anlama gelir :cite:`Wenliang.Kanagawa.2020`?
    1. Her iki karışımın örneklerine bağımsız $\mathcal{N}(0, \sigma^2)$ gürültüsü ekleyerek her bileşeni $\mathcal{N}(\pm m, 1 + \sigma^2)$ dağılımına dönüştürün. $m = 5$ noktasında $\sigma \in \{0, 0.5, 1, 2\}$ için (a) şıkkını tekrarlayın. Gürültü eklemek her bir ıraksamayı nasıl etkiler? Güçlü gürültü karışım ağırlıklarını açığa çıkarır ama her modun biçimini bulanıklaştırırken hafif gürültü tersini yapar. Birden çok gürültü düzeyinde skorları eşleştiren bir model neden her ikisini de geri kazanabilir :cite:`song2019generative`?
    1. $P_t$ ve $Q_t$, her ikisine de bağımsız $\mathcal{N}(0, t)$ gürültüsü eklendikten sonraki iki dağılımı göstersin. Eşit $\sigma^2$ varyanslı (gürültüyle $\sigma^2 + t$ düzeyine çıkan) iki Gauss dağılımı için metindeki kapalı biçimlerden $\frac{d}{dt} D_{\textrm{KL}}(P_t\|Q_t) = -D_{\textrm{F}}(P_t\|Q_t)$ eşitliğini doğrulayın. Bu özdeşlik her düzgün yoğunluk çifti için geçerlidir. $m = 5$ ve $t \in \{1, 4, 9\}$ değerlerinde iki karışım için sonlu fark kullanarak bunu teyit edin ve $D_{\textrm{KL}}(P\|Q) = \int_0^\infty D_{\textrm{F}}(P_t\|Q_t)\, dt$ sonucuna varın. Fisher ıraksaması hangi gürültü düzeyinde en büyüktür? Bu integral tek bir gürültü düzeyinde skor eşleştirmeye kıyasla tüm gürültü düzeyleri boyunca skor eşleştirmek hakkında bize ne söyler :cite:`Song.Durkan.Murray.ea.2021`?
    1. Çekirdek Stein uyuşmazlığı da aynı kör noktayı paylaşır. $\ell = 1$ uzunluk ölçekli RBF çekirdeğini ve $m \in \{1, 3, 5\}$ değerlerini kullanarak bir ızgara üzerinde sayısal integrasyonla iki karışım için :eqref:`eq_mdl-ksd-score-diff` ifadesini hesaplayın ve metindeki Fisher ıraksamalarıyla karşılaştırın ($m = 5$ noktasında kabaca $10^{-11}$ bulmalısınız). Veri dağılımı olarak $\mathcal{N}(0, 1)$ yerine $P_{0.7}$ koyarak metindeki `ksd2_population` fonksiyonunu uyarlayın. Katkı yapabilmesi için bir çiftin her iki noktasının da nereye düşmesi gerekir ve bu bölge $\ell$ ölçeğine göre ne kadar geniştir? Buradan $\mathrm{KSD}^2$ değerinin $e^{-m^2}$ gibi sönümlendiği sonucuna varın. Daha küçük bir uzunluk ölçeği seçmek işe yarar mıydı?
   :exlabel:`ex_mdl-divergences-distances-score-blindness`

<!--en:55369b69-->
1. **Bir Gauss modeli için skor eşleştirme.** $P$ veri dağılımının ortalaması $a$ ve varyansı $v$ olsun; modeli $Q = \mathcal{N}(\mu, \sigma^2)$ olarak alın ve :eqref:`eq_mdl-score-matching-line` ifadesinin modele bağlı kısmı için $J = \mathbb{E}_P\big[\tfrac{1}{2} s_Q^2 + s_Q'\big]$ yazın.
    1. $J = \big(v + (a - \mu)^2\big)/(2\sigma^4) - 1/\sigma^2$ olduğunu gösterin ve $P$ dağılımının geri kalanından bağımsız olarak $\mu = a$ ile $\sigma^2 = v$ noktasında en küçüklendiğini doğrulayın. Bunu ileri KL ıraksamasını en küçükleyen Gauss dağılımıyla karşılaştırın (:numref:`sec_mdl-fwd-vs-rev-kl`).
    1. Minimumda $J = -1/(2v)$ olduğundan $P$ dağılımından en iyi Gauss yaklaşıklığına olan Fisher ıraksaması $\tfrac{1}{2}\big(\mathbb{E}_P[s_P^2] - 1/v\big)$ olur. $P$ için Stein özdeşliğini $g(x) = x - a$ fonksiyonuna ve ardından Cauchy-Schwarz eşitsizliğini uygulayarak eşitliği ancak ve ancak $P$ Gauss olduğunda sağlanan $\mathbb{E}_P[s_P^2] \geq 1/v$ sınırını ispatlayın. Verilen bir varyansa sahip hangi yoğunluğun ortalama karesel skoru en küçüktür?
    1. Modeli $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp(\theta_1 x + \theta_2 x^2)$ biçiminde yeniden parametreleyin. $J$ amacının $\boldsymbol{\theta}$ cinsinden ikinci dereceden bir fonksiyon olduğunu ve dolayısıyla skor eşleştirmenin veri momentlerinde iki doğrusal denklem çözmeye indirgendiğini gösterin. Aynı sonucun herhangi bir üstel aile modeli $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp\big(\boldsymbol{\theta}^\top \boldsymbol{\phi}(x)\big)$ için de geçerli olduğunu gösterin. Maksimum olabilirliğin bunun yerine neyi hesaplaması gerekirdi?
   :exlabel:`ex_mdl-scores-gaussian-score-matching`

<!--en:cee36df1-->
1. [code] **Normalleştirilmemiş dördüncü derece model.** $\theta > 0$ ile $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ olsun.
    1. Skoru hesaplayın. Normalleştirme sabitini hiç hesaplamadan model altında $\mathbb{E}[X^4] = 1/\theta$ ve $\mathbb{E}[X^6] = (3/\theta)\, \mathbb{E}[X^2]$ olduğunu göstermek için Stein özdeşliğini $g(x) = x$ ve $g(x) = x^3$ ile uygulayın. Polinom bir $g$ ile Stein özdeşliği $\mathbb{E}[X^2]$ momentini de belirleyebilir mi?
    1. Metin, üst çizginin örneklem ortalamasını gösterdiği $\hat\theta = 3\, \overline{x^2} / \overline{x^6}$ skor eşleştirme tahmin edicisini türetir. Normalleştirme sabitinin $Z(\theta) = \theta^{-1/4} Z(1)$ biçiminde ölçeklendiğini ve maksimum olabilirliğin $\hat\theta = 1 / \overline{x^4}$ verdiğini gösterin. Verinin farklı fonksiyonları olsalar bile modelden çekilen büyük bir örneklemde her iki tahmin edicinin de gerçek $\theta$ değerine yakınsadığını savunmak için (a) şıkkını kullanın.
    1. $U$, şekil parametresi $\tfrac{1}{4}$ ve ölçek parametresi $1$ olan bir Gama dağılımını izliyorsa rastgele işaretli $(4U/\theta)^{1/4}$ değişkeni $\tilde{q}_\theta / Z(\theta)$ yoğunluğuna sahiptir. $\theta = 1$ noktasında $1{,}000$ nokta çekin, her iki tahmini de hesaplayın ve işlemi $2{,}000$ kez tekrarlayın. Hangi tahmin edicinin standart sapması daha küçüktür ve kaç kat küçüktür? Skor eşleştirme $Z$ sabitinden kaçınmak karşılığında neden ödün verir?
    1. Şimdi verinin (KSD deneyindeki gibi) standart normal olduğunu, dolayısıyla hiçbir dördüncü derece modelin tam olmadığını varsayın. Büyük bir örneklemde (b) şıkkındaki iki tahmin edici $3\, \mathbb{E}[X^2]/\mathbb{E}[X^6] = \tfrac{1}{5}$ ve $1/\mathbb{E}[X^4] = \tfrac{1}{3}$ değerlerine yakınsar. Her iki uyumun skorlarında `ksd2_population` değerini hesaplayın ve onu en küçükleyen $\theta$ parametresini bulun. Üç ölçüt üç farklı dördüncü derece model seçti. Bu durum neden bir çelişki değildir ve hangi koşul altında her üçü de aynı sonucu verir?
   :exlabel:`ex_mdl-scores-unnormalized-quartic`

<!--en:d2666521-->
1. [code] **Stein çekirdeğinin uzunluk ölçeği.** KSD deneyinde olduğu gibi veri $P = \mathcal{N}(0, 1)$ olsun ve $\ell$ uzunluk ölçekli RBF çekirdeğini kullanın.
    1. $\mathcal{N}(\mu, 1)$ modeli için :eqref:`eq_mdl-ksd-score-diff` ifadesini kullanarak $\mathrm{KSD}^2 = \mu^2\, (1 + 2/\ell^2)^{-1/2}$ olduğunu gösterin. $\ell \to \infty$ iken limiti nedir? Hangi tekil $g$ test fonksiyonu $\mathbb{E}_P[g' + g\, s_Q]$ karesi olarak aynı limiti üretir?
    1. Skoru $-x/4$ olan $\mathcal{N}(0, 4)$ modeli için $\mathrm{KSD}^2 = \tfrac{9}{16}\, \ell\, (\ell^2 + 2)^{-3/2}$ olduğunu gösterin. (İpucu: $X X'$ çarpımını bağımsız $X + X'$ ve $X - X'$ değişkenleri cinsinden yeniden yazın.) Bu değerin verinin standart sapması olan $\ell = 1$ noktasında en büyüklendiğini ve $\ell \to \infty$ iken sıfıra yaklaştığını gösterin. Bu limiti (a) şıkkındaki yanıtınızı kullanarak açıklayın.
    1. Her iki formülü de $\ell \in \{0.25, 1, 4, 16\}$ değerlerinde `ksd2_population` ile denetleyin ve skoru $-x^3$ olan dördüncü derece model için karşılık gelen dört değeri hesaplayın. Neden tek bir uzunluk ölçeği her yanlış modele karşı aynı anda optimal olamaz?
   :exlabel:`ex_mdl-scores-ksd-length-scale`

<!--en:4932cba9-->
[Tartışmalar](https://d2l.discourse.group/t/36896)

<!--en:7f904fd4-->
Skor Tabanlı Karşılaştırmalar<br>**Stein skor fonksiyonu · Fisher ıraksaması · mod ağırlığı körlüğü · Stein özdeşliği · skor eşleştirme · KSD**

<!--en:a6c5f840-->
::: {.slide title="Enerji Tabanlı Modellerin Hesaplanamaz Normalleştiricisi"}

<!--en:3fdccfb8-->
[Motivasyon: Normalleştirilmemiş Yoğunluklar]{.kicker}

<!--en:a701fe7c-->
Bir **enerji tabanlı model (EBM)**, $Z(\boldsymbol{\theta}) = \int_{\mathbb{R}^n} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$ normalleştirme integraliyle $q_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})} / Z(\boldsymbol{\theta})$ yoğunluğunu tanımlar:

<!--en:f35d9090-->
- **MLE ve GAN'lar neden zorlanır:** MLE hesaplanamaz $\nabla_{\boldsymbol{\theta}}\log Z(\boldsymbol{\theta})$ gradyanına, GAN'lar/MMD/$W_1$ ise $Q_{\boldsymbol{\theta}}$ dağılımından pahalı Langevin MCMC örneklerine ihtiyaç duyar.

<!--en:dbba3c92-->
- **Skor çıkış kapısı:** $\mathbf{x}$ girdisine göre türev almak tek bir geri geçişte $\log Z(\boldsymbol{\theta})$ terimini yok eder.

<!--en:23e30755-->
::: {.slide title="Skor Fonksiyonu Z Normalleştiricisini Ortadan Kaldırır"}

<!--en:794f76ee-->
[Log-Yoğunluk Gradyanları]{.kicker}

<!--en:e6efab76-->
Her $\mathbf{x} \in \mathbb{R}^n$ noktasında **(Stein) skoru**, log-yoğunluğun en dik yükselme yönünü gösterir:

<!--en:a8626570-->
- **Tanım ve $Z$-değişmezliği:** $\nabla_{\mathbf{x}} \log Z = \mathbf{0}$ olduğundan:
  $$s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$$

<!--en:7c9c5adf-->
- **Gauss geri çağırıcı yayı:** $\mathcal{N}(\mu, \sigma^2)$ için $s(x) = -\frac{x - \mu}{\sigma^2}$ ifadesi $x$ noktasını $1/\sigma^2$ sertliğiyle $\mu$ ortalamasına doğru çeker.

<!--en:7a8125e4-->
- **Karışım devri:** $p(x) = \sum_k w_k p_k(x)$ için zincir kuralı her bileşenin skorunu $r_k(x) = \frac{w_k p_k(x)}{p(x)}$ sonsal sorumluluğuyla ağırlıklandırır:
  $$s(x) = \sum_k r_k(x)\,s_k(x)$$

<!--en:bbcc9bcd-->
::: {.slide title="Kodda Kararlı Karışım Skorları"}

<!--en:46a9f8d2-->
[Log Uzayında Sorumluluk Ağırlıklandırması]{.kicker}

<!--en:1a7ce87f-->
En büyük log-bileşen olan $c_{\max}(x)$ değerini çıkarmak, karışım log-yoğunluklarının ve skorlarının kuyruklarda alt taşmaya uğramasını önler:

<!--en:c996815c-->
::: {.slide title="Fisher Iraksaması Skor Alanlarını Karşılaştırır"}

<!--en:12d20ac4-->
[Ortalama Karesel Skor Uyuşmazlığı]{.kicker}

<!--en:cf26f38e-->
**Fisher ıraksaması**, $s_P(\mathbf{x})$ veri skoru ile $s_Q(\mathbf{x})$ model skoru arasındaki beklenen karesel Öklid uzaklığını $P$ veri dağılımı altında ölçer:

<!--en:a7ebf69b-->
- **Bağlantılı destekler üzerinde ayırt edilemezlerin özdeşliği:** Açıkça $D_{\textrm{F}}(P \| Q) \ge 0$ sağlanır. $p$ ve $q$ **bağlantılı** bir bölge üzerinde kesin pozitif ve düzgünse $s_P = s_Q$ $\implies$ $\nabla(\log p - \log q) = \mathbf{0}$ $\implies$ $p(\mathbf{x}) = c\,q(\mathbf{x})$ olur ve $\int p = \int q = 1$ koşulu $c = 1$ ($P = Q$) sonucunu zorlar.

<!--en:bcc4d779-->
- **Koordinat ölçeğine bağımlılık ($1/x^2$ birimi ve boyutsuz nat karşılaştırması):**
  Aralarında $\Delta = |\mu_1 - \mu_2|$ uzaklığı bulunan $\mathcal{N}(\mu_1, \sigma^2)$ ve $\mathcal{N}(\mu_2, \sigma^2)$ Gauss dağılımları için skor farkı özdeş olarak $\Delta/\sigma^2$ değerindedir ve şunu verir:
  $$D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4} \qquad \text{whereas} \qquad D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$$
  Koordinat ölçeğini iki katına çıkarmak ($x \mapsto 2x$) $D_{\textrm{KL}}$ değerini değiştirmezken $D_{\textrm{F}}$ değerini $4$ sayısına böler.

<!--en:5f8a096b-->
::: {.slide title="Skor Karşılaştırmalarının Mod Ağırlığı Kör Noktası"}

<!--en:834a24eb-->
[Bağlantılı Destek Neden Önemlidir?]{.kicker}

<!--en:64837436-->
$m = 5$ ayrıklığında $P_w = w\,\mathcal{N}(-m, 1) + (1 - w)\,\mathcal{N}(m, 1)$ ailesi için $P_{0.7}$ ile $P_{0.3}$ karışımlarını karşılaştıralım:

<!--en:0fc406f6-->
- **Her iki modun içinde özdeş:** $x \approx \pm m$ yakınında hem $w = 0.7$ hem de $w = 0.3$ için $\tanh(\pm m^2 - c_w) \approx \pm 1$ olduğundan $s_{0.7}(x) \approx s_{0.3}(x) \approx -(x \mp m)$ olur.

<!--en:b42f2d68-->
- **Uyuşmazlık boş vadide gizlenir:** $x \approx 0$ civarında $p(0) \approx 1.5 \times 10^{-6}$ olduğundan $D_{\textrm{F}}(P_{0.7} \| P_{0.3}) \approx 4 \times 10^{-6} \approx 0$ değerine çöker.

<!--en:d18390ab-->
::: {.slide title="Fisher Iraksamasının Üstel Çöküşünün Ölçülmesi"}

<!--en:76c5b72d-->
[Sayısal İntegrasyon Gösterimi]{.kicker}

<!--en:49dbf667-->
Mod ayrıklığı $m$, $1$'den $5$'e büyüdükçe $D_{\textrm{KL}}(P_{0.7} \| P_{0.3})$ ayrık ağırlık ıraksaması olan $0.7\ln\frac{7}{3} + 0.3\ln\frac{3}{7} = 0.339\text{ nats}$ değerine yakınsarken, $D_{\textrm{F}}(P_{0.7} \| P_{0.3})$ dört büyüklük mertebesi çöker ($\sim e^{-m^2/2}$):

<!--en:22456f9d-->
::: {.slide title="Çok Ölçekli Gürültü Mod Ağırlığı Körlüğünü Nasıl Giderir?"}

<!--en:49a58abf-->
[Difüzyon Modelleri Veriyi Neden Bozar?]{.kicker}

<!--en:f3525c67-->
- **Temiz karışım ($\sigma_{\textrm{noise}} = 0$):** $\pm 5$ noktalarındaki modlar birbirinden $10\sigma$ uzaktadır ve vadi yoğunluğu $p(0) = 1.5 \times 10^{-6}$ düzeyindedir; bu durum $D_{\textrm{F}}$ ölçüsünü $w$ karışım ağırlıklarına karşı körleştirir.

<!--en:18bb4b1b-->
- **Gürültülü karışım ($\sigma_{\textrm{noise}} = 2$):** $\mathcal{N}(0, 2^2)$ ile evriştirmek varyansı $\sigma_{\textrm{tot}}^2 = 5$ düzeyine genişletir ($4.47\sigma$ ayrıklık) ve vadi yoğunluğunu $10{,}000\times$ artırarak $1.5 \times 10^{-2}$ değerine çıkarır.

<!--en:13b3a340-->
- **Çok ölçekli difüzyon reçetesi (Song ve Ermon, 2019):** Yüksek gürültü küresel mod ağırlıklarını öğrenmek üzere vadiler arasında köprü kurar; düşük gürültü yerel biçimleri çözer.

<!--en:d6c0ce53-->
::: {.slide title="Fisher Iraksamasının Açılımı: Bilinmeyen Veri Skoru"}

<!--en:0e0821cd-->
[Örneklemden Tahmin Engeli]{.kicker}

<!--en:1a5cf760-->
Tek bir bağlantılı mod üzerinde bile $P$ verisini yalnızca sonlu bir $\{x_i\}_{i=1}^N$ örneklemi olarak gözlemlerken ve $s_P(x)$ veri skoru için hiçbir formülümüz yokken $D_{\textrm{F}}(P \| Q)$ nasıl en küçüklenebilir?

<!--en:82924265-->
- **1B durumunda karesel skor farkını açalım:**
  $$D_{\textrm{F}}(P \| Q) = \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_P(x)^2\big]}_{\text{constant independent of } Q} - \underbrace{\mathbb{E}_{x \sim P}\big[s_P(x)\,s_Q(x)\big]}_{\text{cross term containing unknown } s_P} + \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_Q(x)^2\big]}_{\text{direct data average of model score}}$$

<!--en:5ee889cd-->
- **Engelin yalıtılması:** Yalnızca ortadaki $-\mathbb{E}_P[s_P(x)s_Q(x)]$ çapraz terimi hem bilinmeyen $s_P(x) = p'(x)/p(x)$ veri eğimini hem de $Q$ modelini içerir.

<!--en:551a115c-->
- **Temel içgörü:** $p(x) s_P(x) = p'(x)$ olduğundan çapraz terim $-\int p'(x) s_Q(x)\,dx$ integraline eşittir ve kısmi integrasyona kapı açar.

<!--en:f9825b70-->
::: {.slide title="Stein Özdeşliği: Yoğunluklar Üzerinde Kısmi İntegrasyon"}

<!--en:2219e63c-->
[Bilinmeyen Türevlerin Elenmesi]{.kicker}

<!--en:07b9091b-->
Düzgün herhangi bir $p(x) > 0$ yoğunluğu ve $\pm\infty$ uçlarında $g(x)p(x) \to 0$ koşulunu sağlayan bir $g(x)$ test fonksiyonu için:

<!--en:7d133490-->
- **Tek satırlık kısmi integrasyon ispatı:** $p'(x) = p(x)s_p(x)$ olduğundan $\int g'(x)p(x)\,dx = [gp]_{-\infty}^\infty - \int g(x)p'(x)\,dx = -\mathbb{E}_p[g(x)s_p(x)]$ elde edilir.

<!--en:394d3a32-->
- **Gauss Stein lemması ($s_p(x) = -x$):** $X \sim \mathcal{N}(0, 1)$ için $\mathbb{E}[g'(X)] = \mathbb{E}[Xg(X)]$.

<!--en:61707000-->
::: {.slide title="Stein Özdeşliği Üzerinden Hyvärinen Skor Eşleştirme"}

<!--en:1e1a7ef0-->
[Normalleştirilmemiş Modellerin Eğitimi]{.kicker}

<!--en:eb6f7edd-->
Stein özdeşliğinde $g(x) = s_Q(x)$ seçmek bilinmeyen $-\mathbb{E}_P[s_P s_Q]$ çapraz terimini $+\mathbb{E}_P[s_Q'(x)]$ ile değiştirir:

<!--en:c559df1f-->
- **Ne $Z$ ne de $s_P$ gerekir:** $J(Q) = D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P\|s_P\|^2$ amacını en küçüklemek normalleştirilmemiş modelleri doğrudan veri örnekleri üzerinde eğitir.

<!--en:e80e6cab-->
- **İki terimli geometri:** $\tfrac12\|s_Q\|^2$ terimi veri noktalarında eğimi $\mathbf{0}$ değerine çekerken $\textrm{tr}(\nabla s_Q) < 0$ terimi log-yoğunluğu aşağı bükerek bir tepe oluşturur.

<!--en:9b5709f3-->
::: {.slide title="Çözümlü Örnek: Normalleştirilmemiş Dördüncü Derece Model Uydurma"}

<!--en:95382f59-->
[Kapalı Biçimli Skor Eşleştirme]{.kicker}

<!--en:c8c3ab2e-->
$Z(\theta) = \int_{-\infty}^\infty e^{-\theta x^4/4}\,dx$ integralini hiç hesaplamadan $x_1, \ldots, x_N$ verisine normalleştirilmemiş dördüncü dereceden $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ ($\theta > 0$) yoğunluğunu uydurduğumuzu düşünelim:

<!--en:5e4bb706-->
- **Adım 1 (Model skorunu ve türevini hesaplayın):**
  $$s_Q(x) = \frac{d}{dx}\!\left(-\frac{\theta x^4}{4}\right) = -\theta x^3, \qquad s_Q'(x) = -3\theta x^2$$

<!--en:3e5a4f59-->
- **Adım 2 (Deneysel skor eşleştirme amacını kurun):** $\overline{f(x)} = \frac{1}{N}\sum_{i=1}^N f(x_i)$ yazımıyla:
  $$\hat{J}(\theta) = \overline{\frac{1}{2}s_Q(x)^2 + s_Q'(x)} = \frac{1}{2}\theta^2\,\overline{x^6} - 3\theta\,\overline{x^2}$$

<!--en:abdc70bd-->
- **Adım 3 ($\theta$ cinsinden ikinci dereceden ifadeyi çözün):** $\hat{J}'(\theta) = \theta\,\overline{x^6} - 3\overline{x^2} = 0$ eşitlemesi iki deneysel momentten kapalı biçimli $\hat{\theta}_{\textrm{SM}} = \frac{3\overline{x^2}}{\overline{x^6}}$ tahmin edicisini verir.
  *(Not: $\mathbb{R}^n$ uzayında $\textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x})) = \sum_{i=1}^n \partial_{x_i} s_{Q,i}(\mathbf{x})$ izini hesaplamak $n$ geri geçiş gerektirir; bu durum §{num:chap_diffusion} numaralı bölümde ve §{sec_mdl-score-matching-diffusion-flow} içinde ele alınan dilimlenmiş ve gürültü giderici skor eşleştirme yöntemlerini motive eder.)*

<!--en:9ff97ebe-->
::: {.slide title="Uyum İyiliği Tanısı Olarak Stein Operatörü"}

<!--en:8c16c026-->
[Örneklemlerin Skora Karşı Sınanması]{.kicker}

<!--en:5aa9da10-->
Rolleri tersine çevirip Stein özdeşliğini $P$ verisi yerine $Q$ *modeline* uygularsak ne olur? $Q$ modelinin doğrusal **Stein operatörünü** $\mathcal{A}_Q$ olarak tanımlayalım:

<!--en:a7e7c2ac-->
- **$Z$ veya model örnekleri olmadan uyum iyiliği testi:** $x_1, \ldots, x_N \sim P$ veri örnekleri verildiğinde $\frac{1}{N}\sum_{i=1}^N (\mathcal{A}_Q g)(x_i)$ deneysel ortalaması $0$ değerinden anlamlı biçimde saparsa yalnızca $s_Q(x_i)$ değerlendirmelerini kullanarak $P = Q$ hipotezini reddedebiliriz.

<!--en:88cc5aac-->
- **$\mathbb{E}_P[\mathcal{A}_Q g]$ gerçekte neyi ölçer:** $P$ dağılımı kendi $\mathbb{E}_P[g'(x)] = -\mathbb{E}_P[s_P(x)g(x)]$ Stein özdeşliğini sağladığından bunu $\mathbb{E}_P[g' + s_Q g]$ içinde yerine koymak şunu verir:
  $$\mathbb{E}_{x \sim P}\big[(\mathcal{A}_Q g)(x)\big] = \mathbb{E}_{x \sim P}\Big[\big(s_Q(x) - s_P(x)\big)\,g(x)\Big]$$
  Her $g(x)$ test fonksiyonu, $s_Q - s_P$ skor farkının $g$ üzerindeki izdüşümünü yoklar.

<!--en:19ba9dc6-->
::: {.slide title="Kaydırılmış ve Genişletilmiş Örneklemlerin Kodla Yoklanması"}

<!--en:8f8ff0e8-->
[Tekil Test Fonksiyonlarının Kör Noktaları Vardır]{.kicker}

<!--en:7cfa90f2-->
$Q = \mathcal{N}(0, 1)$ ($s_Q(x) = -x$, dolayısıyla $(\mathcal{A}_Q g)(x) = g'(x) - x g(x)$) modelini $\mathcal{N}(0, 1)$, $\mathcal{N}(0.5, 1)$ ve $\mathcal{N}(0, 4)$ dağılımlarından çekilen $200{,}000$ örnek üzerinde sınamak, neden tek bir $g$ test fonksiyonunun yeterli olmadığını gösterir:

<!--en:e13f39a5-->
- $P = \mathcal{N}(0, 4)$ tek bir $s_Q(x) - s_P(x) = -x - (-x/4) = -\tfrac34 x$ skor farkına sahip olduğundan çift fonksiyon olan $g(x) = 1$ integrali $0$ verir ve $4\times$ varyans hatasını tamamen kaçırır.

<!--en:ecb8b7ed-->
::: {.slide title="Çekirdek Stein Uyuşmazlığı (KSD) ve Stein Çekirdeği"}

<!--en:31727af7-->
[RKHS Yuvarı Üzerinde Supremum]{.kicker}

<!--en:a525b465-->
$\|\mathbf{w}\|_2 \le 1$ RKHS birim yuvarı üzerinde $\mathbb{E}_P[(\mathcal{A}_Q g)(x)]$ beklentisini en büyüklemek **Çekirdek Stein Uyuşmazlığını** verir:

<!--en:33c1e85d-->
- **Stein çekirdeği $k_Q(x, x')$:** Yalnızca $s_Q(x)$ model skorunu ve $k(x, x')$ türevlerini kullanarak ne $Z$ sabitine ne de $Q$ örneklemesine gerek duymadan salt veri örneklerinden uyum iyiliğini sınar.

<!--en:db4ef684-->
::: {.slide title="Yansız KSD U-İstatistiklerinin Kodla Hesaplanması"}

<!--en:b8a28eb3-->
[Q Örneklemesi Olmadan Uyum İyiliği]{.kicker}

<!--en:445d24dd-->
$P = \mathcal{N}(0, 1)$ dağılımından çekilen $N = 2{,}000$ veri noktalık tek bir örneklem kullanıldığında köşegen dışı $\widehat{\mathrm{KSD}}^2 = \frac{1}{N(N-1)}\sum_{i \neq j} k_Q(x_i, x_j)$ U-istatistiği, yalnızca $s_Q$ skorlarını kullanarak gerçek modeli kaydırılmış ve dördüncü dereceden modellerden temiz biçimde ayırır:

<!--en:ecd99da2-->
::: {.slide title="Dağılım Karşılaştırma Ailelerinin Sınıflandırması"}

<!--en:76d0f4d3-->
[Oran, Test Fonksiyonu, Taşıma ve Skor]{.kicker}

<!--en:600f94af-->
§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores} boyunca dört dağılım karşılaştırma ailesi kurduk:

<!--en:d02e6750-->
- **$f$-ıraksamaları ($\mathbb{E}_Q[f(p/q)]$):** KL, ters KL, $\chi^2$, Hellinger, JS, TV. Ölçekten bağımsızdır ama ayrık destekler üzerinde donar.

<!--en:d78fcfd3-->
- **İntegral olasılık metrikleri ($\sup_{g \in \mathcal{G}}(\mathbb{E}_P g - \mathbb{E}_Q g)$):** TV ($|g| \le 1/2$), MMD (RKHS yuvarı), $W_1$ ($\textrm{Lip}_1$). Doğrudan örneklemlerden tahmin edilebilir.

<!--en:fa74d0b8-->
- **Optimal taşıma ($\inf_\gamma \mathbb{E}_\gamma[c(x, y)]$):** $W_1$, $W_2$ (FID), Sinkhorn. Her uzaklıkta geometriye duyarlıdır.

<!--en:d214fa49-->
- **Skor tabanlı ($D_{\textrm{F}}, \mathrm{KSD}$):** $Z$ normalleştiricisi olmadan $\nabla_{\mathbf{x}} \log q$ gradyanını karşılaştırır, ancak uzak mod ağırlıklarına karşı kördür.

<!--en:6b738290-->
::: {.slide title="Ana Karar Rehberi: Eğitim Kaybı Seçimi"}

<!--en:6300d94a-->
[Amaçları Model Yetenekleriyle Eşleştirme]{.kicker}

<!--en:458d902f-->
- **Açık normalleştirilmiş $q_{\boldsymbol{\theta}} > 0$ yoğunluğu:** Maksimum olabilirlik **ileri KL** ıraksamasını en küçükler (mod kapsayıcı).

<!--en:059e8369-->
- **Hesaplanabilir $q_{\boldsymbol{\theta}}$ + normalleştirilmemiş $\tilde{p}$ hedefi:** Değişimsel çıkarım (ELBO) **ters KL** ıraksamasını en küçükler (mod arayıcı).

<!--en:2c1f2751-->
- **Örtük örnek üreticisi veya EBM:** **MMD** (kapalı biçimli iki örneklem testleri), **WGAN / Sinkhorn $W_1$** (sıfırlanmayan kuyruk gradyanları) ya da **skor eşleştirme / KSD** ($Z$ normalleştiricisi gerekmez) kullanın.

<!--en:01cfc43f-->
::: {.slide title="Kavram Kontrolü: Fisher Ölçeklenmesi, KSD ve Normalleştiriciler"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:02ff1e8c-->
Skor tabanlı karşılaştırmalara ilişkin anlayışınızı sınayın:

<!--en:5ce00f2a-->
1. **Koordinat yeniden ölçeklemesi ($D_{\textrm{F}}$ ve $D_{\textrm{KL}}$):** Önce $P = \mathcal{N}(0, 1)$ ile $Q = \mathcal{N}(1, 1)$ için, ardından koordinatları iki katına çıkarılmış $P = \mathcal{N}(0, 4)$ ile $Q = \mathcal{N}(2, 4)$ çifti için $D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4}$ ve $D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$ değerlerini hesaplayın. Neden biri değişirken diğeri değişmez?

<!--en:b2084bd1-->
2. **Kapalı biçimli KSD öngörüsü:** $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}[(s_Q - s_P)(x)k(x, x')(s_Q - s_P)(x')]$ bağıntısını kullanarak $k(x, x') = e^{-(x-x')^2/2}$ ($\ell = 1$) RBF çekirdeği altında $P = \mathcal{N}(0, 1)$ verisi ile kaydırılmış $Q = \mathcal{N}(1, 1)$ modeli arasındaki tam anakütle $\mathrm{KSD}^2$ değerini hesaplayın.

<!--en:3cf6ba6f-->
3. **Enerji tabanlı model denetimi:** Hesaplanamaz $Z$ sabitine sahip ve MCMC örnekleyicisi bulunmayan bir $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$ EBM ile bir $\{\mathbf{x}_i\}_{i=1}^N \sim P$ veri kümesi verildiğinde $D_{\textrm{KL}}(P \| Q)$, $\textrm{JS}$, $\textrm{MMD}$, $W_1$, $D_{\textrm{F}}$ ve $\mathrm{KSD}$ niceliklerinden hangilerini hesaplayabilir veya optimize edebilirsiniz?

<!--en:d36b3183-->
::: {.slide title="Kavram Kontrolü: Fisher Ölçeklenmesi, KSD ve Normalleştiriciler (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:b44fc459-->
1. **Yeniden ölçekleme:** $\mathcal{N}(0,1)\|\mathcal{N}(1,1)$ ($\Delta=1, \sigma^2=1$) üzerinde her ikisi de $1/2$ değerine eşittir. $\mathcal{N}(0,4)\|\mathcal{N}(2,4)$ ($\Delta=2, \sigma^2=4$) üzerinde $D_{\textrm{KL}} = \frac{4}{2(4)} = 1/2$ değişmez kalırken skorlar $1/x$ birimi taşıdığı için $D_{\textrm{F}} = \frac{4}{2(16)} = 1/8$ değeri $4\times$ küçülür.

<!--en:260a7b6c-->
2. **Kaydırılmış KSD:** $s_P(x) = -x$ ve $s_Q(x) = -(x-1)$ olduğundan skor farkı her yerde $s_Q(x) - s_P(x) = 1$ olur. Dolayısıyla ($X - X' \sim \mathcal{N}(0, 2)$ olduğundan) $\mathrm{KSD}^2 = \mathbb{E}_{X, X' \sim \mathcal{N}(0,1)}[e^{-(X-X')^2/2}] = (1 + 2/1)^{-1/2} = 1/\sqrt{3} \approx 0.577$ bulunur.

<!--en:bb3065ee-->
3. **EBM denetimi:** $\mathrm{KSD}^2(P, Q)$ doğrudan hesaplanabilir ve $D_{\textrm{F}}(P \| Q)$, Hyvärinen skor eşleştirme aracılığıyla $\tfrac12\mathbb{E}_P[s_P^2]$ veri sabitine kadar optimize edilebilir. İleri KL $Z$ sabitini gerektirirken JS, MMD ve $W_1$ nicelikleri $Q$ modelinden örnekler gerektirir.

<!--en:00ef99f1-->
::: {.slide title="Özet: Skor Tabanlı Karşılaştırmalar ve Amaçlar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:5ced5987-->
| Kavram / Yöntem | Matematiksel Formül | Temel Özellik / Gereksinim | Derin Öğrenmedeki Rolü ve Sınırı |

<!--en:7e2e701f-->
| **Stein skoru** | $s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$ | $Z = \int e^{-E(\mathbf{x})}\,d\mathbf{x}$ normalleştirme sabitini düşürür | Yüksek yoğunluklu modlara doğru geri çağırıcı kuvvetlerin vektör alanı |

<!--en:e7db5c7b-->
| **Fisher ıraksaması** | $D_{\textrm{F}}(P \| Q) = \tfrac12\mathbb{E}_P[\|s_P(\mathbf{x}) - s_Q(\mathbf{x})\|_2^2]$ | Birimi $1/x^2$; bağlantılı destekte $0 \iff P = Q$ | Ağırlıkları değiştirilmiş yalıtık modlarda $\sim e^{-m^2/2}$ hızıyla sönümlenir |

<!--en:7962e9c8-->
| **Stein özdeşliği** | $\mathbb{E}_{x \sim p}[g'(x) + g(x)s_p(x)] = 0$ | $g(x)p(x) \to 0$ varsayımı altında kısmi integrasyon | Bilinmeyen yoğunluk türevlerini örneklem beklentilerine dönüştürür |

<!--en:d836eaa3-->
| **Skor eşleştirme** | $J(Q) = \mathbb{E}_P[\tfrac12\|s_Q(\mathbf{x})\|_2^2 + \textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x}))]$ | $D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P[\|s_P\|^2]$ değerine eşittir | $Z$ olmadan EBM'leri ve (çok ölçekli gürültüyle) difüzyon modellerini eğitir |

<!--en:37f7cd04-->
| **Çekirdek Stein (KSD)** | $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x,x' \sim P}[k_Q(x, x')]$ | Çekirdekle yumuşatılmış skor farkı $\mathbb{E}_P[\Delta s(x) k(x,x') \Delta s(x')]$ | Yalnızca $s_Q$ ve veri örnekleri gerektiren parametrik olmayan uyum iyiliği testi |
