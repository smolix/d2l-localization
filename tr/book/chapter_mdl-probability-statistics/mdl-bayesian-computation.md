<!--en:c8fb8f93-->
# Bayesçi Hesaplama

<!--en:dd8b4548-->
Bu kitabın Temeller kısmı boyunca her modeli ya maksimum olabilirlikle ya da bir düzenlileştirici eşliğinde sonsalın tepe noktasındaki maksimum sonsal (MAP) tahminiyle tek bir parametre vektörüne eğittik. :numref:`sec_mdl-maximum_likelihood` içinde bir adım ileri giderek bu tahminin yanına bir hata çubuğu koyduk. O zaman bile, başka pek çok parametre vektörünün eğitim verisini neredeyse aynı derecede iyi açıklamasına rağmen öngörülerimiz yine o tek vektörden geliyordu. Bu makul modeller birbirleriyle ne kadar ayrışır ve ayrıştıklarında ne öngörmeliyiz?

<!--en:a5eeb3dc-->
Somut bir örnek düşünelim: girdileri $0$ ile $4$ arasında yer alan yirmi etiketli noktaya uydurulmuş, kesim noktası ve eğimi olan bir lojistik regresyon modeli. Eğitim verisinin oldukça altında kalan $-3$ test girdisinde, uydurulan MAP doğrusu $1$ etiketine binde dört civarında bir olasılık atar. Oysa yirmi noktaya neredeyse aynı derecede iyi uyan diğer parametre vektörleri bu noktada büyüklük mertebeleriyle ayrışır. Her vektörü veri karşısında ne kadar makul olduğuna göre ağırlıklandırarak öngörülerinin ortalamasını alırsak ortaya çıkan olasılık neredeyse beş kat daha büyüktür. Tam eğitim verisinin içindeki $2$ girdisinde ise tek vektörlü ve ortalaması alınmış öngörüler $0.01$ fark içinde uzlaşır. Dolandırıcılık uyarısı veya tıbbi tanı gibi nadir bir olayda öngörülen olasılıktaki beş katlık bir fark, vereceğimiz kararı değiştirebilir.

<!--en:f8a496ba-->
Bu ağırlıklı ortalama Bayesçi öngörüdür ve onu hesaplamak bizzat Bayes kuralının kendisi kadar eski bir problemdir. Sonsal dağılım, tüm parametre vektörleri üzerinden alınan ve nadiren kapalı bir biçime sahip olan bir integrale, yani kanıta böler. 1774'te Laplace bir oranın sonsalını tepe noktasıyla eşleşen Gauss dağılımıyla değiştirerek bu integrali aşmıştır. 1953'te Metropolis ve çalışma arkadaşları, bir rastgele yürüyüşün normalleştirme sabiti bilinmeyen bir dağılımla orantılı sıklıkta durumları nasıl ziyaret edebileceğini göstermiştir :cite:`Metropolis.Rosenbluth.Rosenbluth.ea.1953`. 1990'lara gelindiğinde araştırmacılar integrasyon problemini bir optimizasyon problemine de dönüştürmüştü. Tüm bu yöntemlerin içinden birleştirici tek bir fikir geçer: yalnızca bir normalleştirme sabitine kadar bilinen bir dağılım üzerinden ortalama alabiliriz; çünkü her yöntem yalnızca bilinmeyen sabitin sadeleştiği yoğunluk oranlarına dayanır.

<!--en:dc8db4dd-->
Bu bölümde sırasıyla dört soru sorarak dört yaklaşım geliştiriyoruz. Birincisi, sonsalı tepe noktasıyla eşleşen Gauss dağılımıyla yaklaşık olarak temsil edebilir miyiz? İkincisi, daha basit bir dağılımdan örnek çekip her çekilişi düzeltebilir miyiz? Üçüncüsü, bir rastgele yürüyüş her bölgede o bölgenin sonsal kütlesiyle orantılı süre geçirebilir mi? Dördüncüsü, basit bir dağılımı sonsala mümkün olduğunca yakın olacak biçimde optimize edebilir miyiz? İlk üç yöntemin her biri kendisinden öncekinin bir kısıtını giderirken, dördüncüsü örneklemeyi optimizasyonla değiştirir. Yalnızca bir sabite kadar bilinen bir dağılım için en berrak ortam düşük boyutlu bir sonsaldır; bununla birlikte aynı fikirler kitap boyunca yeniden karşımıza çıkar ve :numref:`sec_mdl-bayes-decision-map` her birinin nerede geri döndüğünü haritalandırır. Dört yöntemin tamamı yeni bir $\mathbf x_\star$ girdisinde bir $y_\star$ etiketinin **sonsal öngörü** dağılımını hesaplamayı amaçlar:

<!--en:56d3a49b-->
bu ifade, her parametre vektörünün öngörüsünü $\mathcal D$ verisi verildiğinde kendi sonsal yoğunluğuyla ağırlıklandırarak ortalar.

<!--en:50b3a1d0-->
## Bayesçi Lojistik Regresyonun Sonsalı

<!--en:3c881b17-->
Yaklaşıklık yöntemlerini adil biçimde karşılaştırmak için kapalı biçimi olmayan ama yine de tam yanıta karşı denetlenebilen bir sonsala ihtiyacımız vardır. Sonsal önsele aynı aile içinde kaldığında bir önselin olabilirliğe *eşlenik* olduğunu hatırlayın; tıpkı bir madeni para üzerindeki Beta önselinin kaç atış yapılırsa yapılsın Beta kalması gibi (:numref:`sec_mdl-exponential-family`). Gauss önseli lojistik olabilirliğe eşlenik değildir: normalleştirilmemiş sonsalı herhangi bir parametre vektöründe hesaplayabiliriz ama analitik olarak integrallenemez. Bununla birlikte bölüm örneğimiz yalnızca iki parametreye sahip olduğundan ince bir iki boyutlu ızgara, her yaklaşıklığın kendisine göre yargılanabileceği tam bir referans sunar.

<!--en:f4e69488-->
### Model ve Normalleştirilmemiş Sonsalı

<!--en:ec26581d-->
Tek boyutlu lojistik regresyonda her ikili $y_i\in\{0,1\}$ etiketinin olasılığı, $x_i$ girdisinin doğrusal bir fonksiyonuyla belirlenir:

<!--en:782f71ac-->
burada $\mathbf z_i=(1,x_i)^\top$ vektörüdür. Öngörülen olasılık, doğrusal fonksiyonun sıfırı kestiği $x=-\theta_0/\theta_1$ noktasında $\tfrac12$ düzeyini keser; $\theta_1$ eğimi ise eğrinin orada ne kadar dik yükseldiğini belirler. Kesim noktası ve eğim üzerine önsel standart sapması $\tau$ olan bağımsız $\theta_j\sim\mathcal N(0,\tau^2)$ Gauss önselleri koyuyoruz. Bayes kuralı uyarınca sonsal, $n$ etiketin olabilirliği ile önselin çarpımıyla orantılıdır:

<!--en:29d185d3-->
Köşeli parantez içindeki çarpım olabilirlik, üstel çarpan ise önseldir. Eksik olan normalleştirme sabiti, tüm parametre vektörleri üzerinden alınan ve kapalı biçimi bulunmayan $p(\mathcal D)=\int p(\mathcal D,\boldsymbol\theta)\,d\boldsymbol\theta$ **kanıt** integralidir. Sağ tarafı *normalleştirilmemiş sonsal* olarak $\widetilde p(\boldsymbol\theta)=p(\mathcal D,\boldsymbol\theta)$ ile gösteriyoruz; böylece normalleştirilmiş sonsal doğrudan $\widetilde p/p(\mathcal D)$ olur.

<!--en:40dd6cec-->
Bölüm boyunca kullanacağımız veri kümesi için $[0,4]$ aralığından tekdüze dağılımla çekilmiş $n=20$ girdi alıyor ve etiketleri gerçek parametre vektörü $\boldsymbol\theta^\star=(-3,1.5)$ ile üretiyoruz; bu vektörün olasılık eğrisi $x=2$ noktasında $\tfrac12$ düzeyini keser ve $x=0$ noktasındaki $\operatorname{sigmoid}(-3)\approx0.05$ değerinden $x=4$ noktasındaki $\operatorname{sigmoid}(3)\approx0.95$ değerine yükselir. Önsel varyansı $\tau^2=4$ olarak belirliyoruz. Yirmi veri noktasıyla sonsal, bu bölümdeki her yaklaşıklık etkisinin açıkça öne çıkacağı kadar geniş kalır. Her çalıştırmada yeni bir veri kümesi çekmek yerine, somut referans sayılar verebilmek için yirmi noktalık temsili tek bir çekilişi (aşağıda ölçülen sonsal özetler bakımından benzetilmiş 1500 veri kümesi arasından en tipik olanı seçilerek) sabitliyoruz. Çalıştırdığımız her örnekleyici yine taze rastgele sayılar kullanır; bu nedenle örnekleyici sonuçları tipik aralıklar olarak raporlanır. Kodda `log_joint`, büyük logitlerde taşmayı önlemek üzere $\log(1+e^z)$ için `logaddexp(0, z)` kullanarak $\log\widetilde p$ değerini hesaplar.

<!--en:2f12e9a6-->
### Gradyan ve Hesse Matrisi

<!--en:6d4ca8a0-->
Aşağıdaki yöntemlerin birçoğu $\log\widetilde p$ fonksiyonunun eğimine ve eğriliğine dayandığından bunları baştan bir kez türetmek yararlıdır. Her bir $y_i\,\mathbf z_i^\top\boldsymbol\theta-\log(1+e^{\mathbf z_i^\top\boldsymbol\theta})$ log-olabilirlik teriminin türevini almak, $p_i=\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)$ olmak üzere $(y_i-p_i)\,\mathbf z_i$ verirken Gauss önseli $-\boldsymbol\theta/\tau^2$ katkısı yapar. $\mathbf z_i^\top$ girdi satırlarını $n\times2$ boyutlu $\mathbf Z$ matrisinde üst üste dizdiğimizde $\nabla\log\widetilde p(\boldsymbol\theta)=\mathbf Z^\top(\mathbf y-\mathbf p)-\boldsymbol\theta/\tau^2$ gradyanını elde ederiz. Geometrisi şeffaftır: her eğitim noktası $\boldsymbol\theta$ vektörünü $y_i-p_i$ öngörü artığıyla orantılı olarak $\mathbf z_i$ yönünde iterken, önsel parametreleri nazikçe orijine doğru geri çeker. İkinci kez türev almak negatif Hesse matrisini verir:

<!--en:cffc8b91-->
Buradaki veri terimi girdilerin ağırlıklı bir Gram matrisidir. Her bir $p_i(1-p_i)\le\tfrac14$ ağırlığı $p_i=\tfrac12$ noktasında tepe yaptığından, eğriliğe en büyük katkıyı modelin hakkında en kararsız olduğu noktalar sağlar. $\tau^{-2}\mathbf I$ önsel terimini eklemek her özdeğeri en az $\tau^{-2}$ kadar yukarı kaldırır; dolayısıyla $\mathbf H(\boldsymbol\theta)$ her yerde kesin pozitif tanımlıdır. Böylece log-sonsal kesin içbükeydir ve biricik bir maksimuma sahiptir. Eğitim verisi doğrusal ayrılabilir olduğunda bile bu maksimum sonlu kalır; çünkü log-olabilirlik hiçbir zaman pozitif olmazken ikinci dereceden önsel cezası her yönde sınırsızca düşer.

<!--en:8c12720e-->
Yalnızca iki parametre varken bu türevleri elle yazmak zahmetsizdir. Daha büyük modellerde yalnızca $\log\widetilde p$ fonksiyonunu gerçekleştirir ve gradyan ile Hesse matrisini otomatik türev almaya bırakırdık.

<!--en:da52d37e-->
Bu bölümdeki her yöntemin sonsala ister değerleri, ister gradyanı, ister Hesse matrisi üzerinden olsun yalnızca $\widetilde p$ aracılığıyla eriştiğine dikkat edin.

<!--en:7d140906-->
### Sonsal Mod ve Laplace Yaklaşıklığı

<!--en:26e0f3c2-->
İlk ve en ucuz yaklaşıklığımız doğrudan nasıl çalıştıracağımızı zaten bildiğimiz bir optimizasyonun üzerine inşa edilir. Sonsalın tepe noktası, :numref:`sec_mdl-maximum_likelihood` içindeki cezalı uyum olan MAP tahminidir ve $\boldsymbol\theta\leftarrow\boldsymbol\theta+\mathbf H(\boldsymbol\theta)^{-1}\nabla\log\widetilde p(\boldsymbol\theta)$ Newton yöntemi yalnızca birkaç yinelemede bu noktaya ulaşır. Fazladan tek bir Hesse matrisi değerlendirmesi bu noktasal tahmini bir Gauss dağılımına dönüştürür.

<!--en:39b55646-->
Açıkça, merkezi $\boldsymbol\theta_{\mathrm{MAP}}$ modunda olan bir Gauss dağılımı uydururuz. $\mathbf H=\mathbf H(\boldsymbol\theta_{\mathrm{MAP}})$ olmak üzere $\log\widetilde p$ fonksiyonunu $\boldsymbol\theta_{\mathrm{MAP}}$ etrafında ikinci mertebeye kadar açmak şu ifadeyi verir:

<!--en:7036c38f-->
Modda gradyan sıfırlandığı için doğrusal terim yoktur. Toplamsal bir sabite kadar sağ taraf, ortalaması $\boldsymbol\theta_{\mathrm{MAP}}$ ve kovaryansı $\mathbf H^{-1}$ olan bir Gauss dağılımının log-yoğunluğundan ibarettir. Üstelini almak bu nedenle **Laplace yaklaşıklığını** verir:

<!--en:3b37f64c-->
Bu yaklaşıklığın iyi tanımlı olması için $\log\widetilde p$ fonksiyonunun bir iç modda iki kez türevlenebilir ve negatif Hesse matrisi $\mathbf H$ matrisinin pozitif tanımlı olması gerekir; burada her ikisi de sağlanır. Sezgisel olarak keskin bir tepe büyük eğriliğe sahiptir ve dolayısıyla küçük varyanslı dar bir Gauss üretir. Gauss dağılımı sonsalın tepe noktasının konumuyla ve yerel eğriliğiyle eşleşir, başka hiçbir şeyle eşleşmez.

<!--en:faa0870f-->
Tek boyutlu bir örnek bu davranışı anında görünür kılar. $\theta>0$ için normalleştirilmemiş yoğunluğu $\theta^3e^{-\theta}$ olan çarpık $\mathrm{Gamma}(4,1)$ sonsalını düşünelim. $3\log\theta-\theta$ log-yoğunluğunun türevi $3/\theta-1$ olup $\theta=3$ modunda sıfırlanır ve oradaki negatif ikinci türevi $3/\theta^2=\tfrac13$ değerindedir. Laplace yaklaşıklığı bu nedenle standart sapması $\sqrt{3}\approx1.73$ olan $\mathcal N(3,3)$ dağılımıdır. Tam sonsalın ortalaması $4$ ve varyansı $4$ olduğundan Gauss dağılımı fazla solda oturur, fazla dardır ve hatta kütlesinin $\Phi(-\sqrt3)\approx4.2\%$ kadarını gerçek yoğunluğun sıfır olduğu $\theta=0$ sınırının altına koyar (:numref:`fig_mdl-prob-bayes-laplace`).

<!--en:a1d53f64-->
Aynı hesabı tekdüze önsel altında 9 tura ve 4 yazı gelen bir madeni paraya uygulamak, :numref:`subsec_mdl-coin-error-bar` içindeki $9/13$ maksimum olabilirlik tahminini ve $0.128$ standart hatasını geri verir. Nitekim düz bir önsel altında Laplace yaklaşıklığı, asimptotik hata çubuğuyla eşleştirilmiş MLE'den ibarettir (Alıştırma :exref:`ex_mdl-bayesian-computation-laplace-parameterization`).

<!--en:414bf299-->
![Modu 3 olan çarpık tek boyutlu Gamma(4,1) sonsalı için Laplace yaklaşıklığı. Sol: log-yoğunluğa uydurulan ikinci dereceden eğri moddaki değerle, eğimle ve eğrilikle eşleşir, başka hiçbir özellikle eşleşmez. Sağ: üsteli alındıktan sonra $\mathcal{N}(3,3)$ Laplace Gauss dağılımı tepe noktasıyla eşleşir ama çarpıklığı kaçırır; kütlesinin %4.2'sini (turuncu taralı) sonsalın sıfır olduğu $\theta=0$ destek sınırının altına yerleştirirken sağ kuyruğu olduğundan küçük tahmin eder; gerçek ortalama 4'tür.](../img/mdl-prob-bayes-laplace.svg)

<!--en:1adf7a25-->
Bilinmeyen kanıtın hesaba hiçbir zaman girmediğine dikkat edin: $\log p(\mathcal D)$, $\log p(\boldsymbol\theta\mid\mathcal D)$ içinde toplamsal bir sabit olduğundan türev alındığında yok olur. Daha da iyisi, :eqref:`eq_mdl-bayes-laplace-taylor` ifadesinin sağ tarafının üstelini integrallemek $d$ boyutta bizzat kanıtın kendisi için de $p(\mathcal D)\approx\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})(2\pi)^{d/2}\det(\mathbf H)^{-1/2}$ tahminini verir (Alıştırma :exref:`ex_mdl-bayesian-computation-evidence`).

<!--en:7f32260d-->
Laplace yaklaşıklığı tek bir tepedeki yerel türevleri kullandığından çarpıklığa, ağır kuyruklara, parametre sınırlarına ve ek modlara karşı kördür; ayrıca dağılımı ortalama yerine modda merkezler. Ölçekleme de ayrı bir sorundur: $d$ parametreli bir sinir ağında $\mathbf H$ matrisinin $d^2$ elemanı vardır, bu yüzden pratik uygulamalar çoğunlukla yalnızca köşegenini tutar ya da yaklaşıklığı son katmanla sınırlar.

<!--en:a706f670-->
Kodda orijinden başlayan on Newton adımı modu bulur ve tek bir matris tersi Laplace kovaryansını verir.

<!--en:0e9551ad-->
Sonsal mod $(-2.14,\,1.12)$ noktasında, yani veriyi üreten $(-3,1.5)$ parametrelerinden daha yatık bir doğruda yer alır. Laplace standart sapmaları kesim noktası için $1.00$ ve eğim için $0.46$ olup gerçek değerleri her iki koordinatta da bir standart sapmadan biraz daha yakına koyar. Ayrıca $-0.86$ değerindeki güçlü negatif korelasyona dikkat edin: daha dik bir doğrunun aynı nokta bulutunun içinden geçebilmesi için daha aşağıdan başlaması gerekir.

<!--en:7dc2464a-->
### Izgara Referansı

<!--en:615237fb-->
Laplace yaklaşıklığının gerçekte ne kadar doğru olduğunu görmek için bir kıyas ölçütü olarak tam sonsala ihtiyacımız vardır. Yalnızca iki parametre varken ince bir $m\times m$ ızgara üzerinde $\log\widetilde p$ değerini hesaplayabilir, sayısal kararlılık için maksimumu çıkarabilir, üstelini alabilir ve ağırlıkları toplamları bir olacak şekilde normalleştirebiliriz. $d$ boyutta böyle bir kafes $m^d$ değerlendirme gerektirir; dolayısıyla ızgara integrasyonu yalnızca düşük boyutlu bir referanstır. İki boyutta bile kutuyu nereye koyacağımızı bilmemiz gerekir: ızgarayı $\boldsymbol\theta_{\mathrm{MAP}}$ noktasında merkezliyor ve her yönde yedi Laplace standart sapması boyunca uzatarak dışarıda yalnızca ihmal edilebilir bir kuyruk bırakıyoruz.

<!--en:55ca50c1-->
Izgara, Laplace yaklaşıklığının kaçırdığı çarpıklığı açığa çıkarır. Eğimin $1.24$ olan sonsal ortalaması $1.12$ MAP tahmininin çeyrek sonsal standart sapma üzerinde otururken, kesim noktasının $-2.35$ olan ortalaması kendi MAP değerinin beşte bir standart sapma altında oturur. Laplace standart sapmaları $4$ ila $5\%$ oranında fazla dardır ve korelasyon iki basamağa kadar uyuşur. Bu genişlik hataları ılımlıdır; daha önemli olan tutarsızlık, sonsalın daha dik doğrulara doğru çarpık olması ve bu yüzden ortalaması ile modunun çakışmamasıdır.

<!--en:30e37a9b-->
### Yerine Koyma ve Sonsal Öngörü

<!--en:b1e61987-->
Artık açılış sorumuza doğrudan yanıt verebiliriz. *Yerine koyma* (plug-in) öngörüsü olan $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$ yalnızca moda dayanırken, :eqref:`eq_mdl-bayes-predictive` ile verilen sonsal öngörü, sonsal ağırlıkları kullanarak ızgara boyunca $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)$ değerlerinin ortalamasını alır. Makul parametre vektörleri boyunca öngörülerin ortadaki %90'lık dilimini içeren aralıkla birlikte, eğitim verisinin altında, içinde ve üstünde yer alan $x_\star\in\{-3,2,7\}$ üç test girdisinde her iki öngörüyü karşılaştıralım.

<!--en:93c6f9b2-->
Eğitim aralığının içindeki $x_\star=2$ noktasında iki öngörü ($0.524$ ve $0.529$) $0.01$ fark içinde uzlaşır ve makul parametre vektörleri $0.32$ ile $0.74$ arasında ılımlı bir aralığa yayılır. Verinin çok dışındaki $x_\star=-3$ noktasında ise makul öngörülerin ortadaki %90'lık kısmı $4\times10^{-5}$ değerinden $0.09$ değerine kadar üç büyüklük mertebesinden geniş bir aralığa uzanır ve sonsal öngörü ($0.019$), yerine koyma değerinin ($0.0041$) tam $4.6$ katıdır. $x_\star=7$ noktasında da $0$ etiketinin olasılığı için aynı büyüme görülür ($0.003$ karşısında $0.017$). $0$'a veya $1$'e bu denli yakın olasılıkları karşılaştırmak en kolay $\log\frac{P}{1-P}$ log-bahis ölçeğinde yapıldığından, eğitim girdilerini alt eksende işaretleyerek her iki eğriyi daha geniş bir aralıkta çiziyoruz.

<!--en:f40090dd-->
Log-bahis ölçeğinde yerine koyma öngörüsü doğrudan $\theta_0+\theta_1x$ doğrusudur. $[0,4]$ aralığının içinde sonsal öngörü bu doğruya sıkıca tutunur; eğitim verisinin dışında ise sıfıra doğru geri bükülür. Bu farkı birbiriyle yarışan iki etki yaratır. Birincisi, sonsal ortalama MAP tahmininden daha dik bir eğime sahiptir ve bu durum uç öngörüleri $\tfrac12$ değerinden *uzağa* iter. İkincisi, bir logit yayılımı üzerinde sigmoid ortalaması almak öngörüleri $\tfrac12$ değerine *doğru* çeker: veriden uzakta, daha yatık eğimli makul parametre vektörleri tipik vektörden çok daha büyük olasılıklar üretir ve ortalamaya bu büyük olasılıklar baskın çıkar.

<!--en:aac97208-->
Hangi etki ne kadar farkla kazanır? Hızlı bir kabaca hesap, ortalama alma etkisinin büyüklüğünü tahmin eder. Olasılığın küçük olduğu bölgede $\operatorname{sigmoid}(a)\approx e^a$ olduğundan öngörü olasılığı, $a=\mathbf z_\star^\top\boldsymbol\theta$ logiti için kabaca $e^a$ ifadesinin sonsal ortalamasıdır. Eğer $a$, ortalaması $\mu$ ve varyansı $s^2$ olan bir Gauss değişkeni olsaydı moment üreten fonksiyonu $\mathbb{E}[e^a]=e^{\mu+s^2/2}$ vererek log-olasılığı ortalama logitteki değerin $s^2/2$ kadar üzerine çıkarırdı. $x_\star=-3$ noktasında ızgara $s^2/2=2.87$ verir; bu da $e^{2.87}\approx18$ katlık bir artış öngörürdü. Oysa gerçek çarpan $4.6$, yani log ölçeğinde yalnızca $1.51$ birimlik bir artıştır. Kayıp $1.36$ nat nereye gitti? Yukarıdaki kodun son iki satırı yerine koyma öngörüsünden sonsal öngörüye adım adım yürür:

<!--en:1d525b78-->
| $x_\star=-3$ noktasındaki adım | log-olasılık | değişim |

<!--en:cf528004-->
| yerine koyma: moddaki logit | $-5.49$ | |

<!--en:5be0ec2c-->
| logitin sonsal ortalaması | $-6.06$ | $-0.57$ |

<!--en:26d899a2-->
| Gauss logiti gibi $s^2/2$ ekleme | $-3.19$ | $+2.87$ |

<!--en:333e3ef5-->
| logitin gerçek dağılımı üzerinden $e^a$ ortalaması | $-3.66$ | $-0.47$ |

<!--en:bbc246f9-->
| $e^a$ yerine $\operatorname{sigmoid}(a)$ ortalaması: sonsal öngörü | $-3.98$ | $-0.32$ |

<!--en:2fcbe33e-->
$2.87$ ile $1.51$ arasındaki farkın tamamını aşağı yönlü üç düzeltme açıklar. Birincisi, $s^2/2$ artışı yerine koyma logitinden değil ortalama logitten başlar ve daha dik olan sonsal ortalama $0.57$ daha aşağıda oturur. İkincisi, logit Gauss değil çarpıktır: çok negatif değerlere doğru uzun bir kuyruğu, $e^a$ ortalamasının kütlesinin neredeyse tamamını aldığı sıfıra doğru ise daha kısa bir kuyruğu vardır ve bu da $0.47$ daha kırpar. Üçüncüsü, ortalamaya baskın çıkan vektörlerin $x_\star=-3$ noktasındaki olasılıkları artık çok küçük olmadığından sigmoid $e^a$ eğrisinin altına bükülür ve son $0.32$ birimi düşer. Toplamda $2.87-0.57-0.47-0.32=1.51$ elde edilir.

<!--en:cb044fdc-->
Dolayısıyla Gauss hesabı kesin bir yasadan ziyade yararlı bir kılavuzdur: yönü, kaba ölçeği ve $x_\star$ değişkenine olan asimptotik bağımlılığı doğru yakalar. Açıkça, $\textrm{Var}(\theta_0)+2x_\star\textrm{Cov}(\theta_0,\theta_1)+x_\star^2\textrm{Var}(\theta_1)$ logit varyansı veriden uzaklaştıkça karesel büyürken ortalama kayması yalnızca doğrusal büyür. Eğitim girdilerinden uzakta varyans terimi kaçınılmaz olarak kazanırken verinin içinde her iki etki de ihmal edilebilir düzeyde kalır (Alıştırma :exref:`ex_mdl-bayesian-computation-moderated-predictions`).

<!--en:1013a8a4-->
Daha büyük öngörü olasılığının veriyi üreten gerçeğe ille de daha yakın olmadığına dikkat edin. Gerçek doğru $x_\star=-3$ noktasında $\operatorname{sigmoid}(-3-1.5\cdot3)=\operatorname{sigmoid}(-7.5)\approx0.0006$ verir; yirmi nokta eğimi sabitleyemediği ve önsel onu sıfıra doğru küçülttüğü için bu değer hem yerine koyma tahmininin hem de sonsal öngörünün altında kalır. Yine de bu gerçek olasılık, tipik bir veri kümesi için beklendiği üzere %90 sonsal aralığının rahatça içine düşer. Sonsal öngörü gerçek parametreyi bildiğini iddia etmez; bunun yerine önsel ve yirmi gözlemle tutarlı tüm parametre vektörleri üzerinden ortalanmış tam $y_\star=1$ olasılığını verir. Bu bölümün geri kalanı, parametre uzayı bir ızgara için fazla büyük olduğunda bu tür ortalamaların nasıl hesaplanacağını inceler.

<!--en:92689905-->
## Ret ve Önem Örneklemesi

<!--en:3279fdef-->
Laplace yaklaşıklığı hızlıdır, ancak modda merkezlenir ve çarpıklığı görmezden gelir. Doğrudan tam sonsaldan örnekler çekebilseydik bunların ampirik ortalaması herhangi bir sonsal beklentiyi temiz biçimde tahmin eder, çarpıklığı ve kuyrukları kendiliğinden yakalardı. Bu alt bölümdeki iki yöntem, yalnızca $\widetilde p/q$ oranına dayanarak kolay işlenebilir bir $q$ *öneri* dağılımından yapılan çekilişleri sonsaldan gelen tam veya ağırlıklı çekilişlere dönüştürür.

<!--en:3095c9b8-->
### Ret Örneklemesi

<!--en:f8945dc5-->
En basit tam örnekleyici adayları $q$ dağılımından çeker, bir kısmını tutar ve kalanını atar. Örneklenmesi ve hesaplanması kolay bir $q$ önerisi ile her $\boldsymbol\theta$ için $Mq(\boldsymbol\theta)\ge\widetilde p(\boldsymbol\theta)$ koşulunu sağlayarak normalleştirilmemiş sonsalın üzerinde bir zarf oluşturan bir $M$ sabiti seçelim. Her $\boldsymbol\theta\sim q$ çekilişini şu olasılıkla tutarız:

<!--en:df2d12f8-->
Geometrik olarak kabul olasılığı, önerilen noktadaki hedef yüksekliğinin zarf yüksekliğine oranıdır. Kabul edilen her çekiliş $p(\boldsymbol\theta\mid\mathcal D)$ dağılımından tam bir örnektir ve genel kabul oranı $p(\mathcal D)/M$ değerindedir. Doğrulaması iki satır sürer: bir öneri $\boldsymbol\theta$ etrafındaki sonsuz küçük $d\boldsymbol\theta$ bölgesine $q(\boldsymbol\theta)\,d\boldsymbol\theta$ olasılıkla düşer ve $a(\boldsymbol\theta)$ olasılıkla kabul edilir; dolayısıyla oraya düşüp tutulmasının bileşik olasılığı $\widetilde p(\boldsymbol\theta)\,d\boldsymbol\theta/M$ olur. Tüm $\boldsymbol\theta$ üzerinden integrallemek $\int\widetilde p/M=p(\mathcal D)/M$ marjinal kabul olasılığını verir ve bileşik yoğunluğu bu marjinale bölmek, tutulan bir çekilişin koşullu yoğunluğu olan $\widetilde p(\boldsymbol\theta)/p(\mathcal D)=p(\boldsymbol\theta\mid\mathcal D)$ ifadesini üretir.

<!--en:267bcbee-->
Kritik nokta, bilinmeyen kanıtın kabul-veya-ret kuralının kendisinde hiç görünmeyip yalnızca kabul oranında yer almasıdır. Öneri $q$ olarak önseli seçersek $\widetilde p/q$ doğrudan olabilirlik ve $M$ onun maksimum değeri olur: parametre vektörlerini önselden çeker ve her birini olabilirliğinin maksimum olabilirliğe oranına eşit olasılıkla tutarız.

<!--en:27b1ee9c-->
Veri biriktikçe ret örneklemesinin ne kadar hızla bozulduğunu görmek için tekdüze önsel altında 9 tura ve 4 yazı gelen madeni parayı ele alalım. $\theta^9(1-\theta)^4$ olabilirliği $\theta=9/13$ noktasında $M=(9/13)^9(4/13)^4\approx3.3\times10^{-4}$ yüksekliğiyle tepe yaparken kanıt $p(\mathcal D)=\int_0^1\theta^9(1-\theta)^4\,d\theta=9!\,4!/14!\approx1.0\times10^{-4}$ olur ve $0.305$ kabul oranı verir. Veriyi onla çarparsanız (90 tura ve 40 yazı) kabul oranı $0.10$ değerine, yüzle çarparsanız $0.03$ değerine düşer. Önsel sabit kalırken sonsal genişliği $1/\sqrt n$ gibi daraldığından kabul oranı tek boyutta $1/\sqrt n$, $d$ boyutta ise $n^{-d/2}$ hızıyla azalır. Düzgün önselden yapılan 100 000 çekilişli hızlı bir benzetim bu hesabı doğrular.

<!--en:fe49fcb2-->
Uygulamada ret örneklemesini iki ciddi engel sınırlar. Birincisi, basit modeller dışında nadiren bilinen geçerli bir $M$ üst sınırını bilmemiz gerekir. İkincisi, parametre başına gözlem sayısı sabit tutulsa bile kabul oranı $d$ boyutuyla en az üstel olarak düşer.

<!--en:2dbf84a4-->
### Önem Ağırlıkları

<!--en:46c8db7a-->
Ret örneklemesi ürettiği çekilişlerin çoğunu çöpe atar. Yazı tura atıp adayları elemek için $w=\widetilde p/q$ oranını kullanmak yerine her çekilişi saklayıp onu $w$ ile ağırlıklandırabiliriz. Bunun neden işe yaradığını görmek için herhangi bir sonsal beklentiyi iki integralin oranı olarak yazalım ve her ikisinin içinde $q$ ile çarpıp bölelim:

<!--en:dd7c4a0b-->
Paydadaki $\mathbb{E}_q[w]$, bilinmeyen $p(\mathcal D)=\int\widetilde p$ kanıtına eşittir ve aynı normalleştirme sabiti hem payı hem de paydayı ölçeklediği için onu hiçbir zaman açıkça hesaplamamız gerekmez. İki beklentiyi $\boldsymbol\theta_1,\ldots,\boldsymbol\theta_N\sim q$ çekilişleri üzerindeki örneklem ortalamalarıyla değiştirmek, $\sum_sw_sh(\boldsymbol\theta_s)/\sum_sw_s$ biçimindeki **öz-normalleştirilmiş önem örneklemesini** verir. Büyük sayılar yasası uyarınca bu oran $N\to\infty$ iken tam sonsal beklentiye yakınsar; ancak iki rastgele ortalamanın oranı olduğu için sonlu $N$ değerlerinde küçük bir yanlılık taşır. Çok sayıda olabilirlik teriminin çarpımı kayan nokta aritmetiğinde hızla alt taşmaya uğradığından, tıpkı log-sum-exp hilesinde olduğu gibi her zaman log-ağırlıkları hesaplar ve üstel almadan önce en büyük log-ağırlığı çıkarırız. $q$ önsel olduğunda önem ağırlığı olabilirliğe indirgenir: her önsel çekiliş gözlenen veriyi ne kadar iyi açıkladığına göre ağırlıklandırılır.

<!--en:cd1210d6-->
### Etkin Örneklem Büyüklüğü

<!--en:b1c35442-->
Her çekilişi saklamak, her çekilişin eşit ölçüde yardımcı olduğu anlamına gelmez. Tek bir çekilişin neredeyse tüm ağırlığı taşıdığı ağırlıklı bir örneklem, $N$ ne kadar büyük olursa olsun fiilen yalnızca tek bir çekiliş değerindedir. Bunu nicelleştirmek için $\bar w_s=w_s/\sum_rw_r$ normalleştirilmiş ağırlıklarından **etkin örneklem büyüklüğünü** (ESS) tanımlarız:

<!--en:fb7dab73-->
Tüm ağırlıklar eşit olduğunda ($\bar w_s=1/N$) $N_{\mathrm{eff}}=N$ olur; tüm ağırlığı tek bir çekiliş aldığında ise $N_{\mathrm{eff}}=1$ olur. Kabaca ifade etmek gerekirse ESS, ağırlıklı örneklemin tam sonsaldan yapılan kaç bağımsız çekilişe eşdeğer olduğunu tahmin eder. Ancak birazdan göreceğimiz gibi iki önemli açıdan yanıltıcı da olabilir.

<!--en:3e1b4251-->
**Önerme.** $N\to\infty$ iken,

<!--en:ac0a96ed-->
burada $p$ normalleştirilmiş sonsaldır. Aynı $q$ önerisi için bu limit verimlilik her zaman en az ret örneklemesinin $p(\mathcal D)/M$ kabul oranı kadardır.

<!--en:0a0c04d1-->
**İspat.** :eqref:`eq_mdl-bayes-is-ess` ifadesinin payını ve paydasını $N^2$ değerine bölmek $N_{\mathrm{eff}}/N=(\frac1N\sum_sw_s)^2/(\frac1N\sum_sw_s^2)$ verir ve her iki ortalamaya da büyük sayılar yasası uygulanır. $w=p(\mathcal D)\,p/q$ yerine konulduğunda $\mathbb{E}_q[w^2]=p(\mathcal D)^2\int p^2/q$ ve $\mathbb{E}_q[w]=p(\mathcal D)$ bulunur; buradan $\chi^2$-ıraksaması ifadesi elde edilir. Son olarak $w\le M$ olduğundan $\mathbb{E}_q[w^2]\le M\,\mathbb{E}_q[w]$ sağlanır; dolayısıyla limit en az $\mathbb{E}_q[w]/M=p(\mathcal D)/M$ kadardır. $\blacksquare$

<!--en:837ca066-->
ESS bu nedenle $q$ dağılımının $p$ dağılımıyla ne kadar yakından eşleştiğinin ampirik bir ölçüsüdür. Büyük $N$ limitinde önem örneklemesi, hiçbir $M$ zarf sınırına ihtiyaç duymadan en az ret örneklemesinin kabul ettiği kadar etkin çekiliş korur. Tekdüze önsel önerili madeni para örneğine dönersek $\mathbb{E}_q[w^2]=\int_0^1\theta^{18}(1-\theta)^8\,d\theta$ olup ret örneklemesinin $0.305$ kabul oranına karşılık $0.42$ limit ESS kesri verir. Ret hücresindeki bire bir aynı çekilişleri üçte ikisini çöpe atmak yerine yeniden ağırlıklandırarak kullanabiliriz.

<!--en:e11f396c-->
Limit formülü, kötü ölçeklenmiş bir önerinin ne kadar sert başarısız olabileceğini de ortaya koyar. Standart sapması $s_p$ olan tek boyutlu bir Gauss hedefi ve standart sapması $s_q=rs_p$ olan aynı merkezli bir Gauss önerisi için limit ESS kesri $\sqrt{2r^2-1}/r^2$ değerindedir (Alıştırma :exref:`ex_mdl-bayesian-computation-weight-ess`). Bu eğri $r=0.8$ noktasında $0.83$ değerini alır, $r=1$ iken $1$ değerinde tepe yapar ve yumuşakça azalarak $r=2$ için $0.66$, $r=3$ için $0.46$ değerine iner. Ne var ki $r\le1/\sqrt2$ bölgesinde $\mathbb{E}_q[w^2]=\infty$ olduğundan aniden sıfıra çöker. Fazla dar bir öneri, fazla geniş bir öneriden çok daha yıkıcı biçimde başarısız olur.

<!--en:8647e334-->
:eqref:`eq_mdl-bayes-importance` önem özdeşliğinin geçerli olmasını iki koşul garanti eder: $\widetilde p(\boldsymbol\theta)>0$ olan her yerde $q(\boldsymbol\theta)>0$ olması ve $\mathbb{E}_q|wh|<\infty$ sağlanması. Merkezi limit teoremi ve dolayısıyla $O(1/\sqrt N)$ hata çubukları için ek olarak $\mathbb{E}_q[w^2]$ ve $\mathbb{E}_q[w^2h^2]$ beklentilerinin sonlu olması gerekir. Bu koşullar sağlandığında bile sonlu örneklem ESS değeri, :numref:`fig_mdl-prob-bayes-importance` ile gösterildiği üzere tehlikeli biçimde iyimser olabilir.

<!--en:351a090f-->
![İki farklı öneri kullanarak iki modlu bir hedefin önem örneklemesi; çubuklar 24 çekilişin normalleştirilmiş ağırlıklarını gösterir. Sol: dar bir öneri sağdaki modu hiçbir zaman ziyaret etmez, bu yüzden tahmini fena halde yanlış olduğu halde ağırlıkları neredeyse tekdüze görünür (24 üzerinden ESS 23). Sağ: daha geniş bir öneri her iki modu da kapsar; ağırlıkları daha az tekdüzedir (24 üzerinden ESS 17), ama tahmini çok daha doğrudur. ESS, önerinin tüm sonsal kütleyi bulup bulmadığını değil, ağırlık eşitsizliğini ölçer.](../img/mdl-prob-bayes-importance.svg)

<!--en:0936512a-->
### Lojistik Sonsal İçin Öneri Dağılımları

<!--en:2fec1000-->
Lojistik regresyon sonsalımız için öneri dağılımını nasıl seçmeliyiz? Çekilişlerin kesri olarak ESS değerini, en büyük normalleştirilmiş ağırlığı ve tahmin edilen sonsal ortalamada ızgara referansına göre sonsal standart sapma cinsinden hatayı kaydederek iki Gauss dağılımını, 20 000 çekilişle önseli ve 5000 çekilişle Laplace yaklaşıklığını karşılaştıralım.

<!--en:44f1d12f-->
Önseli öneri olarak kullanmak çekilişlerin yalnızca yaklaşık %4'ü kadar bir ESS verir; çünkü önsel örneklerinin çoğu olabilirliğin ihmal edilebilir olduğu bölgelere düşer. Öneriyi Laplace Gauss dağılımıyla sonsala yöneltmek ESS değerini çarpıcı biçimde yükseltir: tipik olarak çekilişlerin %80 ila %90'ı etkindir, ancak ara sıra bir çalıştırma çok daha aşağılara düşer. Her iki öneri de sonsal ortalamayı genellikle ızgara referansının yüzde birkaç sonsal standart sapma komşuluğunda tahmin eder ve nadiren $0.15$ birimden fazla hata yapar.

<!--en:0b19c230-->
Bununla birlikte Laplace önerisi, tipik bir ESS çıktısının asla ele vermediği ince bir kusuru gizler. Orijinden uzakta sonsalın kuyruklarını önsel yönetir: herhangi bir $\boldsymbol\theta=t\mathbf v$ ışını boyunca log-olabilirlik $t$ ile en fazla doğrusal azalırken (Alıştırma :exref:`ex_mdl-bayesian-computation-posterior-tails`), log-önsel $-t^2/(2\tau^2)$ biçiminde karesel azalır. Sonuç olarak bir $\mathcal N(\mathbf m,\mathbf S)$ Gauss önerisi için $\mathbf S$ matrisinin herhangi bir özdeğeri $\tau^2/2=2$ sınırının altına düştüğünde $\mathbb{E}_q[w^2]=\int\widetilde p^2/q$ integrali ıraksar. Burada Laplace kovaryansının her iki özdeğeri de (kabaca $1.17$ ve $0.05$) $2$ sınırının oldukça altındadır; dolayısıyla önem ağırlıkları yalnızca tek bir ince eksen boyunca değil, *her* yönde sonsuz varyansa sahiptir.

<!--en:d406ff38-->
Öyleyse 5000 çekilişlik çalıştırmamız neden o kadar sağlıklı göründü? Çünkü ağırlıkların patladığı bölge birçok Laplace standart sapması uzakta oturur ve 5000 çekilişlik çalıştırmaların çoğu oraya hiç rastlamaz. Ne var ki yüz çalıştırmanın birkaçında uzaklara düşen tek bir çekiliş toplam ağırlığın devasa bir payını ele geçirir ve ESS dibe çakılır. Tek bir çalıştırma bu kararsızlığı açığa çıkaramaz; bunu ancak tekrarlanan çalıştırmalar veya bir kuyruk analizi gösterebilir. İki basit çözüm sonlu ağırlık varyansını geri kazandırır: Gauss yerine daha ağır kuyruklu bir Student-$t$ önerisi kullanmak (Alıştırma :exref:`ex_mdl-bayesian-computation-posterior-tails`) ya da $q=0.9\,\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},\mathbf H^{-1})+0.1\,\text{prior}$ gibi *korumalı bir karışım* kullanmak. Karışım yoğunluğu her zaman önsel yoğunluğun en az onda biri olduğundan her ağırlık olabilirliğin on katıyla üstten sınırlanır; olabilirlik ise hiçbir zaman $1$'i aşmaz.

<!--en:5b7007f1-->
Önem örneklemesi bilinmeyen kanıtı kendiliğinden sadeleştirir, ancak yine de sonsalın tamamını örten tek bir küresel $q$ önerisi talep eder. Yüksek boyutlarda hiçbir basit küresel dağılım bunu başaramaz.

<!--en:7b8ebcaf-->
## Markov Zinciri Monte Carlo

<!--en:c12186a0-->
Sonsalın tamamını örten tek bir küresel öneri aramak yerine, her bölgede o bölgenin sonsal kütlesiyle orantılı süre geçiren bir rastgele yürüyüş tasarlayarak parametre uzayını yerel hamlelerle keşfedebiliriz. Böyle bir yürüyüş bir *Markov zinciridir*: bir sonraki durumu, $\boldsymbol\theta$ noktasından $\boldsymbol\theta'$ noktasına geçme olasılığı olan $T(\boldsymbol\theta'\mid\boldsymbol\theta)$ *geçiş kuralı* aracılığıyla yalnızca mevcut durumuna bağlıdır. Mevcut durumu $\pi$ dağılımından çekmek bir sonraki durumu da yine $\pi$ dağılımlı bırakıyorsa $\pi$ bu zincir için *durağan* dağılımdır:

<!--en:dbc86a4f-->
burada sürekli parametreler için toplam bir integrale dönüşür. Amacımız durağan dağılımı sonsal olan basit bir geçiş kuralı kurmaktır.

<!--en:0c305597-->
### Metropolis Kuralı

<!--en:124a16e9-->
Metropolis algoritması böyle bir zinciri, $\boldsymbol\theta'=\boldsymbol\theta+\mathbf L\boldsymbol\epsilon$ yerel Gauss adımı gibi herhangi bir simetrik $g(\boldsymbol\theta'\mid\boldsymbol\theta)=g(\boldsymbol\theta\mid\boldsymbol\theta')$ önerisinden inşa eder. Mevcut $\boldsymbol\theta$ durumundan bir $\boldsymbol\theta'\sim g(\cdot\mid\boldsymbol\theta)$ adayı öneririz. Aday daha yüksek veya eşit sonsal yoğunluğa sahipse, yani $\widetilde p(\boldsymbol\theta')\ge\widetilde p(\boldsymbol\theta)$ ise her zaman $\boldsymbol\theta'$ noktasına geçeriz. Yokuş aşağı iniyorsa $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$ olasılıkla kabul eder, aksi halde $\boldsymbol\theta$ noktasında kalırız. Kritik nokta şudur: reddedilen bir öneri mevcut durumu tekrarlar ve bu tekrar zincirdeki bir sonraki durum olarak sayılır (:numref:`fig_mdl-prob-bayes-metropolis`).

<!--en:2429edc3-->
![Sonsal eşyükselti eğrileri üzerinde bir Metropolis rastgele yürüyüşü. Başlangıç karesinden itibaren her adım yerel bir hamle önerir: yokuş yukarı hamleler her zaman kabul edilir (yol), yokuş aşağı hamleler olasılıksal olarak kabul edilir ve reddedilen öneriler (çarpılar) zinciri bir adım daha yerinde bırakır. Uzun vadede herhangi bir bölgede geçirilen zamanın kesri o bölgenin sonsal kütlesiyle eşleşir.](../img/mdl-prob-bayes-metropolis.svg)

<!--en:13fe41c9-->
Hastings :cite:`Hastings.1970`, önerideki herhangi bir yön yanlılığını telafi eden $g(\boldsymbol\theta\mid\boldsymbol\theta')/g(\boldsymbol\theta'\mid\boldsymbol\theta)$ düzeltme çarpanıyla yoğunluk oranını çarparak kuralı asimetrik önerilere genelleştirmiştir. Böylece bir aday şu olasılıkla kabul edilir:

<!--en:667a55e3-->
Önerinin nadiren ziyaret ettiği durumlara yönelik hamleler daha kolay kabul edilir ve $g$ simetrik olduğunda düzeltme çarpanı $1$ değerini alır. Bilinmeyen kanıt bir kez daha $\widetilde p$ değerlerinin oranında sadeleşir.

<!--en:ccde05db-->
Olabilecek en küçük zincir, retleri saymanın neden zorunlu olduğunu açıkça gösterir. Hedef dağılımı $\pi=(\tfrac14,\tfrac34)$ olan iki durumu ve her zaman *diğer* durumu öneren simetrik bir öneriyi düşünelim. $1$ durumundan hedef oranı $3$ olduğundan zincir her zaman $2$ durumuna atlar. $2$ durumundan oran $\tfrac13$ olduğundan $\tfrac13$ olasılıkla $1$ durumuna atlar ve $\tfrac23$ olasılıkla $2$ durumunda kalır. Satırları mevcut durumu gösterecek biçimde geçiş matrisini yazarak durağanlığı doğrudan denetleyebiliriz:

<!--en:c4b83b45-->
Retleri çöpe atıp yalnızca kabul edilen hamleleri kaydetseydik dizi yalnızca $2, 1, 2, 1$ biçiminde nöbetleşe değişir ve $(\tfrac14,\tfrac34)$ yerine $(\tfrac12,\tfrac12)$ dağılımını verirdi. $2$ durumuna doğru ağırlığını kazandıran şey tam olarak retlerden sonra $2$ durumuna yapılan tekrarlı ziyaretlerdir (:numref:`fig_mdl-prob-bayes-two-state`).

<!--en:bf95b399-->
![$\pi=(1/4,3/4)$ hedefli iki durumlu Metropolis zinciri. 1 durumundan 2 durumuna olasılık akışı $\frac14\cdot1$ ve dönüş akışı $\frac34\cdot\frac13$ olup her ikisi de $1/4$ değerine eşittir; böylece $(1/4,3/4)$ doluluk oranı her adımda korunur. Öz-döngü 2 durumundan reddedilen hamleleri temsil eder; yalnızca kabul edilen hamleleri kaydetmek $(1/2,1/2)$ verirdi.](../img/mdl-prob-bayes-two-state.svg)

<!--en:73c56569-->
### Ayrıntılı Denge ve Durağanlık

<!--en:0b78695d-->
:numref:`fig_mdl-prob-bayes-two-state`, Metropolis–Hastings yönteminin ardındaki temel mekanizmayı yakalar: tek bir adımda $1$ durumundan $2$ durumuna akan olasılık kütlesi geri akan olasılık kütlesine eşittir; dolayısıyla hiçbir durum olasılık kazanmaz ya da kaybetmez. Bu ikili denge her durum çifti için sağlandığında hedef dağılımın durağan olması garanti altına alınır. Bu bölümden tek bir kuramsal sonuç hatırlayacaksanız bu sonuç olsun.

<!--en:973278d7-->
**Önerme.** Bir geçiş kuralı *ayrıntılı denge* koşulunu sağlıyorsa, yani

<!--en:7acaadf4-->
bağıntısı geçerliyse $\pi$ zincir için durağandır. Dahası, Metropolis–Hastings zinciri $\pi\propto\widetilde p$ ile ayrıntılı dengeyi sağlar.

<!--en:961c1997-->
**İspat.** :eqref:`eq_mdl-bayes-detailed-balance` ifadesinin her iki tarafını $\boldsymbol\theta$ üzerinden toplamak :eqref:`eq_mdl-bayes-stationary` bağıntısının sol tarafını verirken, $\boldsymbol\theta'$ durumundan çıkan geçiş olasılıklarının toplamı $1$ olduğu için sağ taraf $\pi(\boldsymbol\theta')\sum_{\boldsymbol\theta}T(\boldsymbol\theta\mid\boldsymbol\theta')=\pi(\boldsymbol\theta')$ biçimine sadeleşir. İkinci iddia için $\boldsymbol\theta'=\boldsymbol\theta$ olduğunda ayrıntılı denge kendiliğinden sağlanır. $\boldsymbol\theta'\ne\boldsymbol\theta$ olduğunda ise geçiş ancak ve ancak $\boldsymbol\theta'$ önerilip kabul edildiğinde gerçekleşir; dolayısıyla

<!--en:46fba1f1-->
elde edilir ve bu ifade açıkça $\boldsymbol\theta$ ile $\boldsymbol\theta'$ bakımından simetriktir. $\pi$ dağılımının normalleştirme sabiti $\alpha$ içinde sadeleştiğinden $\pi$ yerine $\widetilde p$ koyabiliriz. $\blacksquare$

<!--en:efd6d385-->
Temel cebirsel adım $\pi g$ çarpımını minimumun içine çekmektir; bu işlem simetriyi tek bakışta görünür kılar. Sürekli bir durum uzayında reddedilen hamlelerin nokta kütlesi biraz daha özen gerektirir (Alıştırma :exref:`ex_mdl-bayesian-computation-mh-acceptance`).

<!--en:17537c07-->
Durağanlık tek başına bir zincirin keyfi bir başlangıç noktasından $\pi$ dağılımına yakınsamasını garanti etmez. Zincirin pozitif sonsal kütleli her bölgeye ulaşabilmesi ve bölgeler arasında belirlenimci biçimde döngüye girmemesi de gerekir. Bu iki ılımlı koşul altında zincirin herhangi bir bölgede geçirdiği uzun vadeli zaman kesri o bölgenin sonsal olasılığına yakınsar.

<!--en:d23f8352-->
Metropolis algoritmasını gerçekleştirmek yalnızca birkaç satır sürer. Aşağıda Gauss önerisini Laplace kovaryansının $\mathbf L\mathbf L^\top=\mathbf H^{-1}$ Cholesky çarpanını kullanarak şekillendiriyoruz.

<!--en:3f21c814-->
Laplace Gauss dağılımının iki katı genişlikte saçılmış $\boldsymbol\theta_{\mathrm{MAP}}+2\mathbf L\boldsymbol\epsilon$ aşırı dağınık başlangıç noktalarından, $1.1\,\mathbf L\boldsymbol\epsilon$ büyüklüğünde adımlar önererek her biri 12 000 adımlık dört bağımsız zincir başlatıyoruz. Erken durumlar her zincirin nereden başladığını hâlâ hatırladığından, ortalamaları hesaplamadan önce her zincirin *ısınma* dönemi olan ilk 2000 yinelemesini atıyoruz.

<!--en:6caf92ff-->
Her zincirde tüm önerilerin kabaca yarısı kabul edilir. Durağan dağılımı Gauss önerisinin değil Metropolis kabul kuralının belirlediğini unutmayın; dolayısıyla kötü şekillendirilmiş bir öneri yanlılık eklemeden yalnızca zinciri yavaşlatır.

<!--en:b096b003-->
### Markov Zinciri Karışması İçin Tanı Araçları

<!--en:c308e2ac-->
Bağımsız örneklemlerin aksine bir Markov zincirindeki ardışık durumlar birbiriyle ilişkilidir ve her zincir onu ilklediğimiz yerden başlar. Bir zincirden hesaplanan herhangi bir ortalamaya güvenmeden önce üç tanı sorusu sorar ve her birini somut bir ölçütle yanıtlarız.

<!--en:fda0e09e-->
*Zincirler başlangıç noktalarını unutup aynı dağılıma yakınsadı mı?* Görsel olarak her zincirin iz grafiği takılmaları veya sürüklenmeleri açığa çıkarırken, $\widehat R$ zincirler arasındaki uyuşmazlığı nicelleştirir. Her biri $N$ durumlu birden fazla zincir verildiğinde $W$ ortalama zincir içi varyansı ve $B$ zincir ortalamalarının varyansının $N$ katını göstersin. Bu durumda:

<!--en:69baab83-->
Pay toplam sonsal varyansı tahmin eder ve zincirler ayrı kaldığı sürece onu olduğundan büyük tahmin etme eğilimindedir; buna karşılık her zincir sonsalın yalnızca bir parçasını keşfetmişken $W$ onu olduğundan küçük tahmin eder. Böylece $\widehat R$ iki varyans tahminini karşılaştırır ve zincirler birbirine karıştıkça $1$ değerine yaklaşır. Uygulamada önce her zinciri iki yarıya bölerek **bölünmüş $\widehat R$** hesaplarız; böylece sürüklenen tek bir zincir bile birbiriyle uyuşmayan iki zincir olarak kayda geçer. Çıktıya güvenmeden önce $1$ değerinin $0.01$ komşuluğunda kalmak gereklidir, ancak tek başına hiçbir zaman yeterli değildir: aynı uzak modu kaçıran zincirler de birbirleriyle mutlulukla uzlaşacaktır.

<!--en:6f702770-->
*Bu ilişkili durumlar gerçekte kaç bağımsız çekiliş değerindedir?* $\rho_k$, aralarında $k$ adım bulunan durumlar arasındaki özilişki (autocorrelation) olsun. Bütünleşik özilişki süresi $\kappa=1+2\sum_{k\ge1}\rho_k$, kaç zincir adımının tek bir bağımsız çekilişle aynı bilgiyi taşıdığını sayar. Sonuç olarak her biri $N$ durumlu $c$ zincir, önem örneklemesindekiyle aynı anlamı ve simgeyi taşıyan $N_{\mathrm{eff}}=cN/\kappa$ etkin örneklem büyüklüğünü verir.

<!--en:a3055de2-->
Seri ilişkinin en basit modeli, bağımsız $\varepsilon_t$ gürültüsü ve $|\phi|<1$ ile $x_t=\phi x_{t-1}+\varepsilon_t$ biçiminde verilen birinci mertebeden özbağlanımlı AR(1) sürecidir: zincir her adımda önceki değerinin $\phi$ kesrini korur. $k$ gecikmeli özilişkisi $\rho_k=\phi^k$ olup şu sonucu verir:

<!--en:528dfd5e-->
$\phi=0.9$ değerinde $\kappa=19$ elde ederiz, yani 10 000 durum yalnızca yaklaşık 530 bağımsız çekiliş değerindedir; $\phi=0.99$ değerinde ise $\kappa=199$ olur ve geriye zar zor 50 bağımsız çekiliş kalır.

<!--en:e8f26ee2-->
Çok büyük gecikmelerde tahmin edilen özilişkilere gürültü baskın çıktığından, gerçekleştirimimiz bunları ardışık $\rho_{2k}+\rho_{2k+1}$ çiftleri halinde gruplar ve toplamı ilk negatif çiftte keser. Üretim düzeyindeki çıkarım paketleri, sıra normalleştirmeli $\widehat R$ ve dağılımın gövdesi ile kuyrukları için ayrı etkin örneklem büyüklükleri kullanarak her iki tanı aracını daha da inceltir.

<!--en:96064404-->
*Tahmin edilen sonsal ortalamamız ne kadar doğrudur?* Markov zinciri merkezi limit teoremi uyarınca, tahmin edilen bir sonsal ortalamanın **Monte Carlo standart hatası** (MCSE), sonsal standart sapmanın $\sqrt{N_{\mathrm{eff}}}$ değerine bölümüdür.

<!--en:e6ba25a8-->
Şimdi bu tanı araçlarını sınayalım. Hata çubuğumuz iyi kalibre edilmişse dört zincirimizden elde edilen MCMC ortalaması tam ızgara ortalamasının kabaca bir MCSE komşuluğunda oturmalıdır. Ayrıca eğim için ölçülen $\kappa$ özilişki süresinin, 1 gecikmeli $\rho_1$ özilişkisinde değerlendirilen AR(1) formülüyle ne kadar yakından örtüştüğünü de denetliyoruz.

<!--en:caddfb1c-->
Eğim için ısınma sonrası ilk 600 yinelemenin iz grafiği tanı denetimlerimizi tamamlar.

<!--en:f9785364-->
Tanı sonuçları temiz görünür: bölünmüş $\widehat R$, $1$ değerinin $0.01$ komşuluğunda oturur ve dört iz grafiği sıkı biçimde iç içe geçer. ESS, tutulan 40 000 durumun kabaca onda biridir ve $\kappa\approx10$ verir; bu değer 1 gecikmeli $\rho_1\approx0.8$ özilişkisinden gelen AR(1) öngörüsüyle bire bir uyumludur. En güven verici olanı ise MCMC ortalamasının tam ızgara ortalamasından kabaca bir MCSE kadar ayrılması ve belirsizlik tahminimizin gerçek tahmin hatasıyla gerçekten eşleştiğini doğrulamasıdır.

<!--en:6954678e-->
### Öneri Ölçeği ve Karışma Başarısızlıkları

<!--en:9760e788-->
Bir Metropolis çalıştırmasından yazdırılması en kolay sayı kabul oranıdır, ama tek başına çok az bilgi verir. Öneri ölçeğini $1.1$ yerine $0.05$ ve $10$ değerlerine ayarlayarak dört zinciri yeniden çalıştıralım. Sayılara bakmadan önce bir an durun ve bu iki uçtan hangisinin daha az etkin çekiliş ürettiğini tahmin edin.

<!--en:29da28e0-->
Çok küçük adımlarla ($0.05$ ölçeği) önerilerin kabaca %97'si kabul edilir, ancak her adım neredeyse hiç kıpırdamadığı için $\widehat R$ değeri $1.01$ sınırının epey üzerine çıkar ve 40 000 yineleme yalnızca birkaç düzine etkin çekiliş üretir. Çok büyük adımlarla ($10$ ölçeği) önerilerin yalnızca yaklaşık %2'si kabul edilir ve zincir uzun aralıklar boyunca durumları tekrarlayarak takılı kalır; yine de birkaç yüz etkin çekilişe ulaşır. En uygun adım büyüklüğü bu iki ucun rahatça arasında yer alır (Alıştırma :exref:`ex_mdl-bayesian-computation-proposal-scale`). Daha temelde, kör bir rastgele yürüyüş yokuş yukarı yalnızca şans eseri çıkarken, $\log\widetilde p$ gradyanının yönlendirdiği bir öneri tasarım gereği yokuş yukarı sürüklenir. Gradyan bilgili bu tür hamleler Langevin dinamiğinden (:numref:`sec_mdl-langevin-sampling`) doğar ve Metropolis düzeltmeli sürümleri :exref:`ex_mdl-bayesian-computation-mala` numaralı alıştırmada geliştirilir.

<!--en:90c551e8-->
## Varyasyonel Çıkarım

<!--en:c92e716d-->
Örnekleme yöntemleri her sonsal beklentiyi sil baştan tahmin eder ve her zaman Monte Carlo gürültüsü taşır. *Varyasyonel çıkarım* integrasyonu optimizasyona dönüştürerek kökten farklı bir yol izler. Varyasyonel $\psi$ parametreleriyle indislenen kolay işlenebilir bir $q_\psi$ dağılım ailesi seçer, $q_\psi$ sonsala mümkün olduğunca yakınlaşacak biçimde $\psi$ parametresini optimize eder ve ardından $q_\psi$ altındaki beklentileri ya kapalı biçimde ya da hızlı bağımsız örneklemeyle hesaplarız.

<!--en:64feb52c-->
### Kanıt Alt Sınırı

<!--en:daa3fcfc-->
$q_\psi$ dağılımını optimize etmek için bilinmeyen $p(\mathcal D)$ normalleştirme sabitini gerektirmeden sonsala yakınlığı ölçen bir amaç fonksiyonuna ihtiyacımız vardır. Neyse ki :numref:`sec_mdl-latent-em-elbo` içinde böyle bir amacı zaten türetmiştik; orada gizil bir değişken üzerindeki yaklaşık bir $q$ dağılımı, aradaki farkı bir KL ıraksaması olan bir log-kanıt alt sınırı vermişti. $\boldsymbol\theta$ parametre vektörünü gizil değişken ve $\mathcal D$ veri kümesini gözlem olarak ele almak bire bir aynı özdeşliği verir:

<!--en:b34126f5-->
KL ıraksaması her zaman negatif olmadığından $\mathcal L(\psi)$, $q_\psi$ dağılımının **kanıt alt sınırı** (ELBO) olur:

<!--en:0bd810cb-->
:eqref:`eq_mdl-bayes-elbo-gap` ifadesinin sağ tarafındaki iki terimin toplamı sabit $\log p(\mathcal D)$ değerine eşit olduğundan, $\mathcal L(\psi)$ içindeki her bir birimlik artış $D_{\textrm{KL}}(q_\psi\,\|\,p(\cdot\mid\mathcal D))$ ıraksamasını tam bir birim azaltır. ELBO'yu $\psi$ üzerinden maksimize etmek bu nedenle KL ıraksamasını minimize etmeye eşdeğerdir ve bilinmeyen kanıt toplamsal bir sabit olarak düşer. Beklentinin içindeki her terim noktasal olarak hesaplanabilir ve beklentinin kendisi $q_\psi$ çekilişleriyle kolayca tahmin edilebilir.

<!--en:ecfac8d0-->
### KL Iraksamasının Yönü

<!--en:4f863e79-->
:eqref:`eq_mdl-bayes-elbo-gap` içindeki argümanların sırasına dikkat edin: varyasyonel çıkarım, ilk hanede $q$ bulunan *ters* KL ıraksamasını, yani $D_{\textrm{KL}}(q\|p)=\int q\log(q/p)$ büyüklüğünü minimize eder. İntegral alınan ifade $p\approx0$ iken $q>0$ olan her yerde patladığından, ters KL sonsalın kütle koymadığı yerlere kütle koyduğu için $q$ dağılımını ağır biçimde cezalandırır. Sonuç olarak $q$ düşük yoğunluklu bölgelerden çekilerek küçülür ve tek bir moda kilitlenme eğilimi gösterir: ters KL *mod arayıcıdır*. Buna karşılık $D_{\textrm{KL}}(p\|q)=\int p\log(p/q)$ *ileri* ıraksaması $p>0$ ve $q\approx0$ olan bölgeleri cezalandırarak $q$ dağılımını sonsalın tüm kütlesini kaplayacak biçimde gerilmeye zorlar: ileri KL *kütle örtücüdür*. Bir Gauss ailesi için ileri KL'yi minimize etmek doğrudan sonsalın tam ortalamasını ve kovaryansını eşleştirir; ancak bunu hesaplamak hesaplanamaz $p$ sonsalı altında beklentiler gerektirirken ters KL yalnızca $q$ altında beklentilere ihtiyaç duyar. :numref:`fig_mdl-prob-bayes-kl-modes` iki modlu bir hedef üzerinde bu iki davranışı karşılaştırır.

<!--en:c14a657c-->
![KL ıraksamasının yönü, aşırı basit bir yaklaşıklığın nasıl başarısız olacağını belirler. İki modlu bir hedef üzerinde varyasyonel çıkarımın bulduğu ters KL Gauss dağılımı tek bir moda kilitlenir ve belirsizliği olduğundan küçük tahmin eder; ileri KL Gauss dağılımı ise her iki modu da örter ve tepe noktasını aralarındaki düşük yoğunluklu vadiye yerleştirir.](../img/mdl-prob-bayes-kl-modes.svg)

<!--en:7c40c745-->
### Ortalama Alan Gauss Uyumu

<!--en:67e31f22-->
En basit varyasyonel aile, parametreleri bağımsız olarak modelleyen $q=\mathcal N(\mathbf m,\operatorname{diag}(\mathbf s^2))$ *ortalama alan* (mean-field) Gauss ailesidir. ELBO'nun $\mathbf m$ ve $\log\mathbf s$ değişkenlerine göre gradyanlarını hesaplamak için bir çekilişi $\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I)$ olmak üzere $\boldsymbol\theta=\mathbf m+\mathbf s\odot\boldsymbol\epsilon$ biçiminde yeniden parametreleriz. Gürültü dağılımı varyasyonel parametrelere bağlı olmadığından gradyanı beklentinin içine taşıyabiliriz (:numref:`subsec_mdl-stochastic-gradient-estimators`). $-\mathbb{E}_q[\log q]$ entropisi toplamsal bir sabite kadar $\sum_j\log s_j$ değerine eşittir ve şu yansız gradyan formüllerini verir:

<!--en:382bc2fe-->
burada $\mathbf 1$ vektörü, $\sum_j\log s_j$ entropisinin $\log\mathbf s$ değişkenine göre türevinden gelir. İlk gradyan ortalamayı ortalama olarak yokuş yukarı kaydırır; ikincisi ise entropinin dışa doğru itişi sonsalın aşağı yönlü eğriliğini dengeleyene kadar $q$ dağılımını genişletir. Optimize ediciyi lojistik sonsalımız üzerinde çalıştırmadan önce Gauss hedef durumunu tam olarak çözerek ne olacağını öngörebiliriz.

<!--en:14adc6fc-->
**Önerme.** Kesinlik matrisi $\boldsymbol\Lambda$ olan bir $p=\mathcal N(\boldsymbol\mu,\boldsymbol\Lambda^{-1})$ Gauss hedefi için $D_{\textrm{KL}}(q\|p)$ ıraksamasını minimize eden ortalama alan Gauss dağılımının ortalaması $\boldsymbol\mu$ ve varyansları hedefin *koşullu* varyansları olan $s_j^2=1/\Lambda_{jj}$ değerleridir. Korelasyonu $\rho$ olan iki boyutta her $s_j$, gerçek marjinal standart sapmanın $\sqrt{1-\rho^2}$ katıdır.

<!--en:8f33faeb-->
**İspat.** $q$ dağılımından bağımsız sabitler atıldığında $D_{\textrm{KL}}(q\|p)=-\sum_j\log s_j+\tfrac12\mathbb{E}_q[(\boldsymbol\theta-\boldsymbol\mu)^\top\boldsymbol\Lambda(\boldsymbol\theta-\boldsymbol\mu)]$ yazılır. Koordinatlar $q$ altında $m_j$ ortalamaları ve $s_j^2$ varyanslarıyla bağımsız olduğundan dalgalanmalardaki tüm çapraz terimler beklentide sıfırlanır ve geriye $\sum_j\Lambda_{jj}s_j^2+(\mathbf m-\boldsymbol\mu)^\top\boldsymbol\Lambda(\mathbf m-\boldsymbol\mu)$ kalır. $\boldsymbol\Lambda$ pozitif tanımlı olduğundan $\mathbf m$ cinsinden ikinci dereceden form $\mathbf m=\boldsymbol\mu$ noktasında minimize edilir. $s_j$ değişkenine göre türevi sıfıra eşitlemek, yani $-1/s_j+\Lambda_{jj}s_j=0$ denklemi $s_j^2=1/\Lambda_{jj}$ sonucunu verir. $d=2$ için $2\times2$ boyutlu kovaryans matrisinin tersini almak, $\sigma_j$ marjinal standart sapma olmak üzere $1/\Lambda_{jj}=\sigma_j^2(1-\rho^2)$ bağıntısını verir. $\blacksquare$

<!--en:863a0819-->
Köşegen bir Gauss dağılımı eksenlerini ilişkili bir sonsalla hizalamak üzere döndüremez ve ters KL altında düşük yoğunluklu köşelere taştığı için ağır bir ceza öder. Bu nedenle tam marjinal genişlik yerine sonsal içinden geçen koşullu bir kesitin genişliğine büzülür (:numref:`fig_mdl-prob-bayes-mean-field`). Bu büzülmenin özel olarak çarpanlarına ayrılmış bir aileyi ters KL ile birleştirmenin sonucu olduğuna dikkat edin: aynı ELBO amacıyla bir Gauss hedefine uydurulan tam kovaryanslı bir Gauss dağılımı hedefi hatasız geri kazanır. Lojistik regresyon örneğimizde $\rho=-0.86$ olduğundan önerme, ortalama alan standart sapmalarının gerçek marjinal standart sapmaların kabaca $\sqrt{1-0.86^2}=0.51$ katı, yani yaklaşık yarı genişlikte olacağını öngörür.

<!--en:6e36d1c7-->
![Standart sapmaları $(1,0.5)$ ve korelasyonu $\rho=-0.85$ olan ilişkili bir Gauss sonsalına uydurulmuş ve 2 standart sapma elipsleri olarak çizilmiş köşegen Gauss dağılımları. Çarpanlarına ayrılmış bir aile eğilemediği için ters KL (turuncu eğri) koşullu genişliğe, yani marjinal standart sapmanın $\sqrt{1-\rho^2}\approx0.53$ katına büzülürken, ileri KL (yeşil) düşük yoğunluklu bölgelere taşma pahasına marjinal genişliği korur.](../img/mdl-prob-bayes-mean-field.svg)

<!--en:dc890e46-->
Şimdi bu öngörüyü sayısal olarak denetleyelim. Laplace yaklaşıklığından ilkliyor ve :eqref:`eq_mdl-bayes-vi-gradients` bağıntısını kullanarak adım başına 256 yeniden parametrelenmiş çekilişle ve $1/\sqrt t$ hızıyla azalan bir öğrenme oranıyla 3000 stokastik gradyan yükselişi yinelemesi çalıştırıyoruz. Son 1000 yinelemenin ortalamasını almak optimizasyon gürültüsünü yumuşatır ve uydurulan standart sapmaları ızgara korelasyonu $\rho$ üzerinden önermenin öngörüsüyle doğrudan karşılaştırmamıza olanak tanır.

<!--en:d364ff39-->
Ortalama alan ortalaması ızgara ortalamasının kabaca onda bir sonsal standart sapma komşuluğuna yerleşirken, standart sapmaları gerçek genişliklerin yaklaşık yarısına küçülerek analitik öngörülerimizle ($0.54$ ve $0.25$) $2\%$ fark içinde eşleşir. Optimize edici temiz biçimde yakınsamıştır; dolayısıyla kalan tutarsızlık tamamen kısıtlayıcı varyasyonel aileden kaynaklanır. Tam kovaryanslı Gauss dağılımları, karışımlar veya normalleştirici akışlar gibi daha zengin aileler daha yüksek hesaplama maliyetiyle bu açığı kapatır. Yakınsamış bir ELBO değerinin yalnızca *seçilen aile içinde* optimizasyonun tamamlandığını doğruladığını unutmayın; tek başına ailenin sonsala gerçekten uyduğunu hiçbir zaman belgelemez.

<!--en:d6c685d9-->
## Yöntemlerin Karşılaştırılması

<!--en:b6570dc9-->
Artık bire bir aynı sonsal için dört farklı yaklaşıklığa sahibiz. Tek bir grafik bunları $\theta_1$ eğiminin marjinal yoğunluğu üzerinde yan yana getirir: tam ızgara eğrisi, Laplace ve ortalama alan Gauss dağılımları ve Metropolis örneklerinin bir histogramı.

<!--en:9720b015-->
Metropolis histogramı çarpıklığı ve diğer tüm ayrıntılarıyla tam sonsalı sadakatle izler. Laplace eğrisi gerçek ortalamanın solundaki modda merkezlenir ve biraz fazla dardır. Ortalama alan Gauss dağılımı tam marjinalin kabaca yarı genişliğindedir ve yapısı gereği gerçek $\rho=-0.86$ değerine karşılık sıfır korelasyon raporlar.

<!--en:6d216921-->
| Yöntem | Temsil | Başlıca tanı aracı | Tipik başarısızlık kipi |

<!--en:7df88fb5-->
| Izgara | kafes üzerinde ağırlıklı noktalar | ızgara kenarındaki kütle | $d$ boyutta $m^d$ maliyet |

<!--en:0a3449ff-->
| Laplace | modda tek bir Gauss | örneklemlerle karşılaştırma | çarpıklık, kuyruklar, sınırlar, diğer modlar |

<!--en:ae394a3e-->
| Ret örneklemesi | bağımsız tam çekilişler | kabul oranı | oran $n^{-d/2}$ gibi düşer; $M$ üst sınırı ister |

<!--en:608328f8-->
| Önem örneklemesi | bağımsız ağırlıklı çekilişler | ağırlık ESS değeri, en büyük ağırlık, tekrarlar | hafif kuyruklu veya yanlış konumlanmış öneri |

<!--en:4bcf8211-->
| MCMC | ilişkili sonsal çekilişler | iz grafikleri, bölünmüş $\widehat R$, ESS, MCSE | yavaş karışma, ziyaret edilmeyen modlar |

<!--en:d64da247-->
| Varyasyonel çıkarım | bir ailenin optimize edilmiş üyesi | örneklemlerle karşılaştırma | fazla dar aile; çarpanlarına ayrılmış $q$ aşırı emin |

<!--en:9ca29cf6-->
Uygulamada hangi yönteme başvurmalısınız? Yalnızca bir avuç parametre varsa ızgara kullanın. Düzgün ve tek modlu bir sonsal için Laplace yaklaşıklığı hızlı bir ilk yanıt ve güçlü bir başlangıç önerisi sunar. Bir beklenti güvenilir bir hata çubuğu gerektirdiğinde üç tanı aracıyla birlikte MCMC yöntemine yönelin. Varyasyonel çıkarım, çarpanlarına ayrılmış ailelerin belirsizliği olduğundan küçük tahmin ettiğini unutmadığınız sürece sonsal yaklaşıklığın daha büyük bir optimizasyon döngüsünün içinde yer alması gerektiğinde parlar. İki Gauss yaklaşıklığı da kendi kendine yeten bir doğruluk denetimi sunmadığından uygulanabilir olduğu her durumda ikisi de bir örnekleyiciye karşı doğrulanmalıdır.

<!--en:0793fe94-->
Ölçek konusunda açık sözlü olmakta yarar vardır: bu dört yöntemden hiçbiri büyük bir sinir ağının tam parametre sonsalına temiz biçimde ölçeklenmez. Boyut büyüdükçe önem ağırlıkları çöker, rastgele yürüyüşlü MCMC bağımsız çekiliş başına giderek daha fazla adım ister, tam Hesse matrisi $d^2$ eleman tutar ve ortalama alan $q$ dağılımı az önce türettiğimiz korelasyon çarpanı kadar belirsizliği eksik tahmin eder. Daha da kötüsü, bir sinir ağının mimari simetrileri gizli birimlerinin her permütasyonu ve işaret değişimi için her sonsal modu çoğaltır (Alıştırma :exref:`ex_mdl-bayesian-computation-two-modes`).

<!--en:2a594ba3-->
Büyük ağlarda bu bölümü açan soruya verilen en yaygın yanıt dört yöntemin her birinden daha basittir. Aynı ağı farklı rastgele ilklemelerden birkaç kez eğitir ve öngörülen olasılıkların ortalamasını alırız. Böyle bir *derin topluluk* (deep ensemble) :cite:`Lakshminarayanan.Pritzel.Blundell.2017`, bağımsız eğitilmiş bir avuç ağın sonsal çekilişlerin yerini tuttuğu kaba bir :eqref:`eq_mdl-bayes-predictive` sonsal öngörü Monte Carlo tahminidir. Her çalıştırma farklı bir moda yerleşir, böylece ortalama tek bir Laplace veya ortalama alan uyumunun yapamayacağı biçimde birkaç moda yayılır. Üyelerin birbirinden ayrıştığı yerlerde (tipik olarak eğitim verisinden uzakta) ortalaması alınmış öngörü daha az emin hale gelir. Bununla birlikte üyeler gerçek sonsal örnekler değildir ve eşit ağırlıklandırılmaları gerektiğini hiçbir şey garanti etmez. Hataları da birbiriyle ilişkilidir; bu yüzden yeni üyeler eklemek ancak bir noktaya kadar yardımcı olur: ikili korelasyon $\rho$ olduğunda ortalamanın varyansı hiçbir zaman tek bir üyenin varyansının $\rho$ kesrinin altına düşmez (:numref:`sec_mdl-joint-distributions` içindeki Alıştırma :exref:`ex_mdl-random-variables-using-textrmvar-x-y`).

<!--en:b69318d0-->
Yine de bu bölümün temel fikirleri, bir dağılımın yalnızca bir normalleştirme sabitine kadar bilindiği her yerde derin öğrenme boyunca yeniden karşımıza çıkar. Kanıt alt sınırı, bir kodlayıcı ağın $q$ dağılımını ürettiği varyasyonel otokodlayıcıların :cite:`Kingma.Welling.2014` (:numref:`sec_diffusion-latent`) yanı sıra ayrık difüzyon modellerini (:numref:`sec_diffusion-discrete`) eğitir. Önem ağırlıkları ve etkin örneklem büyüklüğü, politika gradyanı yöntemlerinin geçmiş yörüngeleri yeniden kullanmasına olanak tanır (:numref:`sec_ppo`). Kabul–ret adımı soyulmuş gradyan güdümlü öneriler ise skor tabanlı üretici modellere güç veren Langevin örnekleyicilerine dönüşür (:numref:`sec_diffusion-denoising`). Son olarak her örnekleme yöntemi sonlu sayıda çekiliş üzerinden bir ampirik ortalama döndürür; bir sonraki bölüm çekilişler bağımsız olduğunda bu tür sonlu örneklem ortalamalarının kendi beklentileri etrafında ne kadar sıkı yoğunlaştığını sorar.

<!--en:30ac03ff-->
## Özet

<!--en:8a485d4e-->
Bir modeli tek bir parametre vektörüne eğitmek, o noktasal tahmini kesin olarak biliniyormuş gibi ele alır. Eğitim verisinden uzakta makul parametre vektörleri büyüklük mertebeleriyle ayrışabilir ve sonsal öngörüde bunlar üzerinden ortalama almak nadir olay olasılıklarını birkaç kat kaydırabilir. Bu ortalamayı hesaplamak, yalnızca normalleştirme sabitine kadar bilinen bir sonsala göre integrasyon gerektirir. Bu bölümdeki dört yöntemin tamamı bilinmeyen sabitin sadeleştiği oranlarla veya farklarla çalışarak onu devre dışı bırakır: moddaki yerel eğrilik (Laplace), $\widetilde p/q$ yoğunluk oranları (ret ve önem örneklemesi), $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$ kabul oranları (Metropolis–Hastings) ve ters KL ıraksamasından sabit bir farkla ayrılan bir optimizasyon amacı (varyasyonel çıkarım). Örnekleyiciler yerleşik tanı araçlarıyla (önem örneklemesi için ağırlık ESS değeri; MCMC için bölünmüş $\widehat R$, özilişki süresi $\kappa$ ve MCSE) birlikte gelirken, Gauss yaklaşıklıkları örneklemlere karşı denetlenmelidir. Büyük sinir ağlarında tam Bayesçi çıkarım hesaplanamaz kalsa da kanıt alt sınırı, önem ağırlıkları ve Langevin dinamiği normalleştirilmemiş dağılımlarla çalıştığımız her yerde kitap boyunca geri döner.

<!--en:2294243a-->
## Alıştırmalar

<!--en:5840c830-->
1. **Metropolis–Hastings kabulü.** :eqref:`eq_mdl-bayes-mh` ile verilen kabul olasılığı herhangi bir öneriyi sonsalı hedefleyen bir zincire dönüştürür.
    1. Sürekli bir durum uzayında geçiş çekirdeği bir $g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')$ yoğunluk kısmına ve mevcut $\boldsymbol\theta$ durumunda ret olasılığı olan $r(\boldsymbol\theta)=1-\int g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')\,d\boldsymbol\theta'$ kütleli bir atoma sahiptir. Atomu da hesaba katarak sonsalın durağan olduğunu gösterin. *İpucu:* atom bir adım sonra $\boldsymbol\theta'$ noktasındaki yoğunluğa $\pi(\boldsymbol\theta')r(\boldsymbol\theta')$ katkısı yapar.
    1. Bir bağımsızlık örnekleyicisi mevcut durumdan bağımsız olarak $\boldsymbol\theta'\sim q$ önerir. Kabul olasılığının :eqref:`eq_mdl-bayes-importance` içindeki $w$ önem ağırlığıyla $\min(1,w(\boldsymbol\theta')/w(\boldsymbol\theta))$ olduğunu gösterin. Zincir, ağırlığı tipik önerilerin ağırlıklarından çok daha büyük olan bir duruma ulaştıktan sonra ne yapar?
    1. Barker kuralı simetrik bir öneriyi $\widetilde p(\boldsymbol\theta')/(\widetilde
       p(\boldsymbol\theta)+\widetilde p(\boldsymbol\theta'))$ olasılıkla kabul eder. Ayrıntılı dengeyi sağladığını gösterin. Metindeki iki durumlu zincir için geçiş matrisini yazın ve Metropolis zincirinin her iki durumdan da daha sık hareket ettiğini gösterin. İki durumlu bir zincirde durumun herhangi bir fonksiyonunun özilişkisi, $\lambda$ geçiş matrisinin ikinci özdeğeri olmak üzere $\rho_k=\lambda^k$ biçimindedir. Her iki kural için $\lambda$ ve $\kappa=(1+\lambda)/(1-\lambda)$ değerlerini hesaplayın. Aynı adım sayısında hangisi daha küçük Monte Carlo hatası verir? *İpucu:* Metropolis'in $1$ ve $1/3$ köşegen dışı elemanlarına karşılık Barker $3/4$ ve $1/4$ verir.
   :exlabel:`ex_mdl-bayesian-computation-mh-acceptance`

<!--en:dbfc9132-->
1. [code] **Öneri ölçeği.** `run_chains` fonksiyonu `laplace_cov` matrisinin Cholesky çarpanını bir ölçekle (metinde $1.1$) çarpar.
    1. Zincir başına 12 000 adımı ve ısınmayı koruyarak ölçeği $\{0.05,0.2,0.5,1.1,1.7,2.4,3,10\}$ kümesi üzerinde tarayın. Her değer için kabul oranını, bölünmüş $\widehat R$ değerini ve `chain_ess` çıktısındaki en küçük ESS değerinin dört zincirin $48{,}000$ bileşik log-yoğunluk değerlendirmesine bölümünü kaydedin. Değerlendirme başına ESS değerini kabul oranına karşı çizin. Değerlendirme başına ESS hangi kabul oranı aralığında maksimumunun iki katı komşuluğu içinde kalır?
    1. $d$ boyutlu standart bir Gauss hedefi ve $\mathcal N(\boldsymbol\theta,(\ell^2/d)\mathbf I)$ önerisi için :citet:`Roberts.Gelman.Gilks.1997`, $d\to\infty$ iken verimliliğin kabul oranının yaklaşık $0.234$ olduğu $\ell\approx2.38$ noktasında en büyük olduğunu gösterir. Lojistik sonsal kendi Laplace yaklaşıklığına yakındır, dolayısıyla Cholesky çarpanı onu kabaca standart hale getirir. Bu sonuç $d=2$ için hangi ölçeği önerir? Taramanızdaki en iyi ölçek ve onun kabul oranı bununla nasıl karşılaştırılır?
    1. Metindeki tanı araçlarından hangileri $0.05$ ölçekli çalıştırmayı sorunlu olarak işaretler? Kabul oranı bunlardan biri midir? Bu çalıştırmanın sonsal ortalaması kendi MCSE birimi cinsinden ızgara ortalamasından ne kadar uzaktadır?
   :exlabel:`ex_mdl-bayesian-computation-proposal-scale`

<!--en:b3a197bb-->
1. **Laplace ve parametreleme.** Bir madeni para 9 tura ve 4 yazı gösteriyor. Tekdüze bir önsel altında $\theta$ tura olasılığının sonsalı, ortalaması $2/3$, standart sapması $0.118$ ve merkezi $95\%$ aralığı $[0.419,0.872]$ olan $\mathrm{Beta}(10,5)$ dağılımıdır.
    1. Metinde hesaplandığı üzere $\theta$ parametresindeki :eqref:`eq_mdl-bayes-laplace` Laplace yaklaşıklığının ortalaması $9/13$ ve standart sapması $0.128$ değerindedir. Merkezi $95\%$ aralığını ve $[0,1]$ dışına koyduğu olasılığı bulun.
    1. $\eta=\log(\theta/(1-\theta))$ log-bahis parametrelemesinde $d\theta/d\eta=\theta(1-\theta)$ Jacobi çarpanı her iki tarafa birer sayım eklediğinden sonsal yoğunluk $\operatorname{sigmoid}(\eta)^{10}(1-\operatorname{sigmoid}(\eta))^5$ ile orantılıdır. Modunun $\eta=\log2$ olduğunu gösterin, log-yoğunluğun oradaki eğriliğini hesaplayın ve Laplace yaklaşıklığının merkezi $95\%$ aralığını $\theta$ parametresine geri eşleyin.
    1. İki yaklaşıklıktan hangisi tam sonsala daha yakındır? $\theta>1/2$ gibi bir olayın tam sonsal olasılığı parametrelemeden bağımsızken Laplace yaklaşıklığı neden parametrelemeye bağlıdır?
   :exlabel:`ex_mdl-bayesian-computation-laplace-parameterization`

<!--en:66c19aae-->
1. [code] **Ilımlılaştırılmış öngörüler.** ● :eqref:`eq_mdl-bayes-laplace` Laplace yaklaşıklığı altında, $\mathbf z_\star=(1,x_\star)^\top$ olan bir test girdisindeki $a=\mathbf z_\star^\top\boldsymbol\theta$ logiti, ortalaması $\mu_a=\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}}$ ve varyansı $s_a^2=\mathbf z_\star^\top\mathbf H^{-1}\mathbf z_\star$ olan bir Gauss dağılımına uyar. $\Phi$ standart normal birikimli dağılım fonksiyonu olmak üzere $\lambda^2=\pi/8$ ile $\operatorname{sigmoid}(a)\approx\Phi(\lambda a)$ probit yaklaşıklığı, :eqref:`eq_mdl-bayes-predictive` öngörü integralini kapalı bir biçime dönüştürür :cite:`MacKay.1992`.
    1. $a\sim\mathcal N(\mu_a,s_a^2)$ için $\mathbb{E}[\Phi(\lambda a)]=\Phi\bigl(\lambda\mu_a/\sqrt{1+\lambda^2s_a^2}\bigr)$ olduğunu gösterin. *İpucu:* bağımsız bir standart normal $U$ için $\Phi(\lambda a)$ değerini $P(U\le\lambda a)$ olarak yazın. Buradan $\operatorname{sigmoid}\bigl(\mu_a/\sqrt{1+\pi s_a^2/8}\bigr)$ ılımlılaştırılmış öngörüsünün $\operatorname{sigmoid}(\mu_a)$ ile $1/2$ arasında yer aldığı sonucunu çıkarın.
    1. `theta_map` ve `laplace_cov` üzerinden $x_\star\in\{-3,2,7\}$ noktalarında ılımlılaştırılmış öngörüleri hesaplayın ve bunları çalıştırmanızın yazdırdığı yerine koyma ve sonsal öngörü değerleriyle karşılaştırın.
    1. Aynı girdilerde üç niceliği hesaplayın: $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$ yerine koyma tahmini, sonsal ortalamadaki $\operatorname{sigmoid}(\mathbf z_\star^\top\mathbb{E}[\boldsymbol\theta\mid\mathcal D])$ öngörüsü ve $\mathbb{E}[\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)\mid\mathcal D]$ sonsal öngörüsü. Moddan ortalamaya ve ortalamadan fonksiyon ortalamasına giden iki adımdan hangisi öngörüyü $1/2$ değerinden uzağa, hangisi ona doğru taşır? Neden her iki adım da $x_\star=2$ noktasında küçükken $x_\star=-3$ veya $x_\star=7$ noktalarında küçük değildir? Bu durum, aşırı emin öngörüleri ılımlılaştırmak için Laplace yaklaşıklığını kullanma açısından ne anlama gelir?
   :exlabel:`ex_mdl-bayesian-computation-moderated-predictions`

<!--en:c3417d5d-->
1. [code] **Ağırlık ESS değerini öngörmek.** ● Metindeki önerme uyarınca çekiliş sayısı $N$ büyüdükçe $N_{\mathrm{eff}}/N$ oranı $(\mathbb{E}_q[w])^2/\mathbb{E}_q[w^2]$ değerine yaklaşır.
    1. Tek boyutta normalleştirilmiş hedef $\mathcal N(\mu,s_p^2)$, öneri $\mathcal N(\nu,s_q^2)$ ve $r=s_q/s_p$ olsun. $s_q^2>s_p^2/2$ için

       $$\frac{\mathbb{E}_q[w^2]}{(\mathbb{E}_q[w])^2}=\frac{r^2}{\sqrt{2r^2-1}}\exp\!\left(\frac{(\mu-\nu)^2}{2s_q^2-s_p^2}\right),$$

       olduğunu ve $s_q^2\le s_p^2/2$ için oranın sonsuz olduğunu gösterin. $\mu=\nu$ iken bu oranı hangi $r$ değeri minimize eder?
    1. Oranın koordinatlar üzerinden çarpanlarına ayrılması için korelasyonu göz ardı ederek sonsalı ızgara ortalamalarına ve standart sapmalarına sahip bağımsız Gauss dağılımlarıyla yaklaşık olarak temsil edin. Önsel öneriden yapılan 20 000 çekilişin ESS değerini öngörün ve yazdırılan değerle karşılaştırın. Aynı işlemi $\tau=0.5$ ve $\tau=10$ önsel önerileri için tekrarlayın: model hücresinde `prior_var` $=\tau^2$ atayın, önem örneklemesi hücresine kadar hücreleri yeniden çalıştırın ve öngörü ile ölçümü karşılaştırın. Formülün hangi çarpanı dar bir önseli, hangisi geniş bir önseli kötü bir öneri haline getirir?
    1. Aynı yaklaşıklık altında çalıştırmanızın hangi koordinatları için $\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},0.3\,\mathbf I)$ önerisi sonsuz ağırlık varyansına sahiptir? Bu öneriyi 5000 çekilişle on kez çalıştırın ve ESS değerini, en büyük normalleştirilmiş ağırlığı ve tahmin edilen sonsal ortalamayı kaydedin. Tahmini makul görünen tek bir çalıştırma neden önerinin yeterli olduğunu göstermez?
    1. Önselden ret örneklemesi, bir çekilişi $L$ olabilirlik ve $\max L$ onun maksimum olabilirlik tahminindeki değeri (ayrılabilir veride üst sınırı olan 1) olmak üzere $L(\boldsymbol\theta)/\max L$ olasılıkla tutar. Kendi verinizde ve on kat fazla noktalı veride kabul oranını ölçün. $n$ ile azalmayı sonsalın hacmi üzerinden açıklayın ve bu oranı aynı önselden yapılan önem örneklemesinin ESS kesriyle karşılaştırın.
   :exlabel:`ex_mdl-bayesian-computation-weight-ess`

<!--en:36facba3-->
1. [code] **Kanıtı tahmin etmek.** ● $q$ normalleştirilmiş bir öneri, $w=p(\mathcal D,\boldsymbol\theta)/q(\boldsymbol\theta)$ ve bağımsız $\boldsymbol\theta_s\sim q$ çekilişleri için $\hat Z_N=\frac1N\sum_{s=1}^Nw(\boldsymbol\theta_s)$ olsun.
    1. $\hat Z_N$ tahmin edicisinin $p(\mathcal D)$ için yansız bir tahmin olduğunu ve $\mathbb{E}[\log\hat Z_N]\le\log p(\mathcal D)$ eşitsizliğini sağladığını gösterin. $\mathbb{E}[\log\hat Z_1]$ değerinin $q$ dağılımının :eqref:`eq_mdl-bayes-vi-elbo` ile verilen ELBO değeri olduğunu ve $\mathbb{E}[\log\hat Z_N]$ beklentisinin $N$ ile azalmadığını gösterin :cite:`Burda.Grosse.Salakhutdinov.2016`.
    1. `log_joint` fonksiyonu iki boyutlu önselin $-\log(2\pi\tau^2)$ normalleştirme sabitini dışarıda bırakır. Bu sabiti ekleyin ve $\log p(\mathcal D)$ değerini üç yoldan hesaplayın: yoğunluğu ızgara üzerinde toplayıp bir ızgara hücresinin alanıyla çarparak, 5000 Laplace önerisi çekilişiyle $\hat Z_N$ üzerinden ve $\log\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})+\log2\pi-\tfrac12\log\det\mathbf H$ Laplace kanıt yaklaşıklığıyla. Laplace'ın $p(\mathcal D)$ tahmini yüzde birkaç düşük, $\log p(\mathcal D)$ ölçeğinde yaklaşık $0.04$ aşağıda çıkar. Sonsalın ızgara hücresinde görülen hangi özelliği bu işareti açıklar?
    1. Her birinden $10^5$ çekiliş kullanarak Laplace yaklaşıklığının ve ortalama alan uyumunun ELBO değerini tahmin edin ve her tahminin MCSE değerini raporlayın. :eqref:`eq_mdl-bayes-elbo-gap` uyarınca $\log p(\mathcal D)$ ile $q$ dağılımının ELBO değeri arasındaki fark $D_{\textrm{KL}}(q\|p(\cdot\mid\mathcal D))$ ıraksamasıdır. İki Gauss dağılımını bu ıraksama üzerinden karşılaştırın.
   :exlabel:`ex_mdl-bayesian-computation-evidence`

<!--en:7397c8b0-->
1. [code] **İki modlu bir sonsal.** ● Gerçek değer $\theta=1$ olmak üzere elli gözlem $y_i\sim\mathcal N(\theta^2,1)$ dağılımından çekiliyor ve $\theta$ parametresi $\mathcal N(0,4)$ önselini taşıyor. Tıpkı bir sinir ağının kaybının bir $\tanh$ gizli biriminin gelen ağırlıkları, ek girdisi ve giden ağırlıkları birlikte işaret değiştirdiğinde değişmemesi gibi, olabilirlik de $\theta$ parametresine yalnızca $\theta^2$ üzerinden bağlıdır. Sonsal bu nedenle $\theta\mapsto-\theta$ dönüşümü altında simetriktir.
    1. Tek boyutlu bir ızgara üzerinde sonsalı hesaplayın. $\mathbb{E}[\theta\mid\mathcal D]$, $\mathbb{E}[\theta^2\mid\mathcal D]$ değerlerini ve $\theta=0$ noktasındaki sonsal yoğunluğun bir moddaki değerine oranını raporlayın.
    1. $D_{\textrm{KL}}(p\|q)$ ileri ıraksamasını minimize eden Gauss dağılımının $p$ dağılımının ortalamasını ve varyansını eşleştirdiğini gösterin. Bu Gauss dağılımı mevcut sonsal için kendi modunu nereye koyar ve bu nokta $p$ altında ne kadar makuldür?
    1. Üç yerel yaklaşıklık uydurun: pozitif modda Laplace yaklaşıklığı, $m=0.5$ noktasından başlatılan varyasyonel hücrenin ELBO yükselişiyle uydurulan tek boyutlu bir Gauss ve $\theta\in\{0.5,1,1.5,2\}$ noktalarından başlatılan $0.2$ öneri standart sapmalı dört Metropolis zinciri. Ardından zincirleri $\theta\in\{-2,-0.5,0.5,2\}$ başlangıçlarından yeniden çalıştırın. Hangi yöntemler tek bir mod raporlar? Her çalıştırma için tanı araçlarından hangileri (zincirler için bölünmüş $\widehat R$ ve ESS, varyasyonel uyum için ELBO) sorunu açığa çıkarır?
    1. Tek modlu bir yaklaşıklık hangi sonsal beklentileri yine de doğru tahmin eder? $h$ adet gizli $\tanh$ birimli bir ağ her birim için bu problemdeki işaret değişimine ve ek olarak gizli birimlerinin $h!$ permütasyonuna sahiptir (Alıştırma :exref:`ex_mdl-maximum-likelihood-relu-symmetries`). İzotropik bir Gauss önseli altında sonsalının bir modunun kaç eşdeğer kopyası vardır? Bu durum, bir sinir ağının sonsalını bu bölümdeki yöntemlerden biriyle yaklaşık olarak temsil etme konusunda ne düşündürür?
   :exlabel:`ex_mdl-bayesian-computation-two-modes`

<!--en:c17f3a86-->
1. [code] **Lojistik sonsalın kuyrukları.** ●● Önem örneklemesi için bir merkezi limit teoremi ağırlıkların sonlu ikinci momentine ihtiyaç duyar. Önem örneklemesi hücresindeki Laplace önerisi çoğunlukla yüksek bir ESS değerine ulaşır. Alıştırma boyunca $\tau^2=$ `prior_var` $=4$, :eqref:`eq_mdl-bayes-logistic-posterior` ile verilen sonsaldaki önsel varyanstır.
    1. Bir $\mathbf v$ birim vektörü sabitleyin ve $\boldsymbol\theta=t\mathbf v$ koyun. $t\to\infty$ iken :eqref:`eq_mdl-bayes-logistic-posterior` içindeki log-olabilirliğin $-c(\mathbf v)t+O(1)$ değerine eşit olduğunu gösterin; burada $c(\mathbf v)$, $y_i=1$ ve $\mathbf z_i^\top\mathbf v<0$ olan veya $y_i=0$ ve $\mathbf z_i^\top\mathbf v>0$ olan gözlemler üzerinden $|\mathbf z_i^\top\mathbf v|$ toplamıdır. Hangi veri kümeleri için her $\mathbf v$ yönünde $c(\mathbf v)>0$ sağlanır?
    1. Bir $\mathcal N(\mathbf m,\mathbf S)$ Gauss önerisinin, $\mathbf S$ matrisinin bir özdeğeri $\tau^2/2$ değerinden küçük olduğunda $\mathbb{E}_q[w^2]=\infty$, $\mathbf S$ matrisinin her özdeğeri $\tau^2/2$ değerini aştığında ise $\mathbb{E}_q[w^2]<\infty$ sağladığı sonucunu çıkarın. Önem örneklemesi hücresindeki iki öneriden hangisi sonlu varyanslı ağırlıklara sahiptir? Bu yanıtı, sonsal bir Gauss ile yaklaşık temsil edildiğinde :exref:`ex_mdl-bayesian-computation-weight-ess` numaralı alıştırmanın ilk şıkkındaki formülün Laplace önerisi için verdiği yanıtla karşılaştırın.
    1. `laplace_cov` matrisinin her özvektörü boyunca her iki yönde de $\widetilde p^2/q$ oranının $\boldsymbol\theta_{\mathrm{MAP}}$ noktasındaki değerini aştığı $\boldsymbol\theta_{\mathrm{MAP}}$ merkezli Mahalanobis uzaklığını bulun. Tek bir Laplace önerisi çekilişinin bu kadar uzağa düşme olasılığı nedir? Yanıtınızı çalıştırmanızın yazdırdığı ESS değeriyle uzlaştırın.
    1. :citet:`Geweke.1989` sonsal moddaki çok değişkenli Student-$t$ yaklaşıklıklarından önem yoğunlukları inşa eder. $3$ serbestlik dereceli, konumu $\boldsymbol\theta_{\mathrm{MAP}}$ ve ölçek matrisi `laplace_cov` olan bir Student-$t$ önerisi kullanın ve ağırlıklarının sonlu varyansa sahip olduğunu gösterin. $\bar\theta_1$ ve $s_1$ eğimin ızgara ortalaması ve standart sapması olmak üzere, 20 çalıştırma boyunca ESS üzerinde ve $P(\theta_1>\bar\theta_1+3s_1\mid\mathcal D)$ kuyruk olasılığı tahmininde bunu Laplace önerisiyle karşılaştırın; referans değer için sonsalı iki kat geniş bir ızgarada hesaplayın. Metindeki korumalı karışımı da deneyin ve ağırlıklarının neden sınırlı olduğunu açıklayın.
   :exlabel:`ex_mdl-bayesian-computation-posterior-tails`

<!--en:fcb38077-->
1. [code] **Langevin önerileri.** ●● Metropolis düzeltmeli Langevin algoritması, $\boldsymbol\xi\sim\mathcal N(\mathbf
   0,\mathbf I)$ ve bir $\mathbf C$ önkoşullayıcısıyla $\boldsymbol\theta'=\boldsymbol\theta+\tfrac{\epsilon^2}{2}\mathbf
   C\nabla\log\widetilde p(\boldsymbol\theta)+\epsilon\,\mathbf
   C^{1/2}\boldsymbol\xi$ önerir; $\mathbf C$ olarak $\mathbf H^{-1}$ Laplace kovaryansını ve $\mathbf C^{1/2}$ olarak onun Cholesky çarpanını alın.
    1. $g(\boldsymbol\theta'\mid\boldsymbol\theta)$ öneri yoğunluğunu ve :eqref:`eq_mdl-bayes-mh` kabul kuralındaki Hastings çarpanını yazın. Öneri neden simetrik değildir?
    1. `grad_log_joint` ile örnekleyiciyi gerçekleştirin ve $\epsilon\in\{0.5,1,1.5\}$ için dört zincir çalıştırın. Kabul oranını, bölünmüş $\widehat R$ değerini ve gradyan değerlendirmesi başına ESS değerini raporlayın; rastgele yürüyüşün bileşik log-yoğunluk değerlendirmesi başına ESS değeriyle karşılaştırın.
    1. Kabul adımı olmadığında zincir düzeltilmemiş Langevin algoritmasıdır. $\epsilon=1$ değerinde çalıştırın ve ortalaması ile standart sapmalarını ızgarayla karşılaştırın. Metropolis adımı ayrıklaştırma yanlılığı ile Monte Carlo hatasından oluşan iki hatadan hangisini ortadan kaldırır?
   :exlabel:`ex_mdl-bayesian-computation-mala`

<!--en:948b0387-->
[Tartışmalar](https://d2l.discourse.group/t/36833)

<!--en:814a7aa8-->
Bayesçi Hesaplama: Laplace, Önem Örneklemesi, MCMC ve VI<br>**sonsal öngörü · Laplace yaklaşıklığı · önem örneklemesi ve ESS · Metropolis–Hastings · karışma tanıları · varyasyonel çıkarım**

<!--en:97f05614-->
::: {.slide title="Noktasal Tahminler Eğitim Verisinden Uzakta Neden Başarısız Olur?"}

<!--en:25d9aa8a-->
[Motivasyon ve Temel Problem]{.kicker}

<!--en:62ca0561-->
- **$n = 20$ nokta üzerinde 1B lojistik regresyon ($x_i \in [0, 4]$):** Eğitim aralığının içindeki $x_\star = 2$ noktasında MAP yerine koyma tahmini ($0.524$) ile sonsal ortalama ($0.529$) $0.01$ fark içinde uzlaşır.

<!--en:977be4ff-->
- **Veri dışında büyüklük mertebeleriyle ayrışma:** $x_\star = -3$ noktasında makul parametre vektörleri $4 \times 10^{-5}$ ile $0.09$ arasında değişen öngörüler üretir.

<!--en:53f39350-->
- **Nadir olayda beş kat kayma:** Sonsal öngörü ortalaması $0.019$ olup MAP yerine koyma değerinden ($0.0041$) kabaca **$4.6\times$ daha büyüktür** ve log-bahis eğrisini veri dışında sıfıra doğru geri büker.

<!--en:22c18a96-->
::: {.slide title="Sonsal Öngörü ve Normalleştirilmemiş Hedef"}

<!--en:e8756717-->
[İntegrasyon Problemi]{.kicker}

<!--en:251fba46-->
- **Normalleştirilmemiş bileşik yoğunluk:** Bayesçi lojistik regresyonda $\widetilde{p}(\boldsymbol{\theta}) = p(\mathcal{D} \mid \boldsymbol{\theta})p(\boldsymbol{\theta})$ ve türevleri olan $\nabla \log \widetilde{p}, \mathbf{H}(\boldsymbol{\theta})$, $O(n)$ zamanda hesaplanır.

<!--en:bd975028-->
- **$p(\mathcal{D})$ nasıl sadeleşir:** $p(\mathcal{D}) = \int \widetilde{p}(\boldsymbol{\theta})\,d\boldsymbol{\theta}$ kanıtı hesaplanamaz olduğundan Laplace, önem örneklemesi, MCMC ve VI yöntemlerinin tamamı $p(\mathcal{D})$ sabitinin düştüğü oranlar veya farklarla çalışır.

<!--en:cd58bbd6-->
::: {.slide title="Log-Sonsalın Eğimi ve Eğriliği"}

<!--en:5d6bf713-->
[Gradyan ve Negatif Hesse Matrisi]{.kicker}

<!--en:d1c04b43-->
$\log \widetilde{p}(\boldsymbol{\theta})$ fonksiyonunun $\boldsymbol{\theta}$ değişkenine göre türevini almak; optimizasyon, Laplace ve gradyan güdümlü örnekleyicilerin kullandığı gradyanı ve negatif Hesse matrisini verir:

<!--en:7ef297a2-->
- **Artık güdümlü gradyan:** Her $i$ gözlemi $\boldsymbol{\theta}$ vektörünü kendi $y_i - p_i$ öngörü hatasıyla orantılı olarak $\mathbf{z}_i$ yönünde çekerken, önsel $\boldsymbol{\theta}$ vektörünü radyal olarak orijine doğru çeker.

<!--en:9a7d3ff3-->
- **Belirsizlik ağırlıklı eğrilik:** $p_i(1-p_i) \le 1/4$ çarpımı $p_i = 1/2$ noktasında tepe yaptığından $\mathbf{H}(\boldsymbol{\theta})$ matrisine en fazla eğriliği karar sınırına yakın örnekler katar.

<!--en:78511512-->
- **Kesin log-içbükeylik:** Önsel $\tau^{-2}\mathbf{I}$ ekleyerek $\mathbf{H}(\boldsymbol{\theta})$ matrisinin her özdeğerini en az $\tau^{-2} > 0$ düzeyine yükseltir; böylece doğrusal ayrılabilir veride bile sonsalın biricik ve sonlu bir küresel $\boldsymbol{\theta}_{\mathrm{MAP}}$ modu olur.

<!--en:1e3faa7b-->
::: {.slide title="Laplace Yaklaşıklığı: Modda Bir Gauss Dağılımı"}

<!--en:026901f8-->
[1. Yöntem: Yerel İkinci Dereceden Uyum]{.kicker}

<!--en:f7086e65-->
- **$\boldsymbol{\theta}_{\mathrm{MAP}}$ noktasında ikinci mertebe Taylor açılımı:** $\nabla \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) = \mathbf{0}$ olduğundan, $\mathbf{H} = \mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})$ ile mod etrafında açılım yapmak şu ifadeyi verir:
  $$\log \widetilde{p}(\boldsymbol{\theta}) \approx \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) - \frac{1}{2}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})^\top \mathbf{H}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})$$

<!--en:b74c2367-->
- **Üstelini almak bir Gauss verir:** $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx \mathcal{N}\bigl(\boldsymbol{\theta}_{\mathrm{MAP}},\, \mathbf{H}^{-1}\bigr)$.

<!--en:e2f8c750-->
- **Çarpıklığa ve sınırlara körlük:** $\mathrm{Gamma}(4,1) \propto \theta^3 e^{-\theta}$ ($\theta > 0$) üzerinde Laplace, $\theta = 3$ modunda $\mathcal{N}(3, 3)$ uydurarak gerçek ortalama olan $4$ değerini kaçırır ve kütlenin $4.2\%$ kadarını $\theta = 0$ altına sızdırır.

<!--en:3aeb3658-->
::: {.slide title="Newton Yöntemiyle Laplace Yaklaşıklığını Hesaplamak"}

<!--en:e94df919-->
[Kodda Mod ve Eğrilik]{.kicker}

<!--en:7c718fac-->
Orijinden başlayan on adet $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \mathbf{H}(\boldsymbol{\theta})^{-1}\nabla \log \widetilde{p}(\boldsymbol{\theta})$ Newton adımı $\boldsymbol{\theta}_{\mathrm{MAP}}$ noktasını bulur ve tek bir $\mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})^{-1}$ matris tersi kovaryansı sağlar:

<!--en:5b033b47-->
- **Orijine doğru büzülme:** Önsel, uydurulan $\boldsymbol{\theta}_{\mathrm{MAP}} = (-2.14, 1.12)$ modunu veriyi üreten gerçek $\boldsymbol{\theta}^\star = (-3.0, 1.5)$ parametrelerine kıyasla sıfıra doğru çeker.

<!--en:cad30328-->
- **Güçlü negatif korelasyon ($\rho = -0.86$):** Tüm $x_i \in [0, 4]$ eğitim girdileri pozitif olduğundan, $-\theta_0/\theta_1 \approx 2$ karar sınırının veri bulutu içinde kalması için $\theta_1$ eğimini artırmak $\theta_0$ kesim noktasını azaltmayı gerektirir.

<!--en:75d1c848-->
::: {.slide title="Tam Izgara Ölçütü: Çarpıklık Ortalamayı Kaydırır"}

<!--en:42213f8e-->
[Düşük Boyutlu Kesin Referans]{.kicker}

<!--en:c3981d84-->
$d = 2$ parametre varken $\boldsymbol{\theta}_{\mathrm{MAP}} \pm 7$ Laplace standart sapmasına yayılan $241 \times 241$ boyutlu bir kafes üzerinde $\widetilde{p}(\boldsymbol{\theta})$ değerini hesaplamak tam bir kıyas ölçütü sağlar:

<!--en:9cbe6d37-->
- **Çarpıklık ortalamayı moddan ayırır:** Sınırdan uzak tüm noktalar $0$ veya $1$ yakını olasılıkla sınıflandırıldıktan sonra daha dik eğimler makul kalmaya devam ettiğinden sonsal daha büyük eğimlere doğru çarpıktır: gerçek ortalama eğim ($1.24$), MAP eğiminin ($1.12$) $+0.25$ standart sapma üzerinde oturur.

<!--en:a9c6f4d2-->
- **Boyut laneti:** Eksen başına $m$ noktalı bir kafes $m^d$ değerlendirme gerektirir ($2\text{D}$ için $241^2 \approx 5.8 \times 10^4$, ancak $100\text{D}$ için $241^{100} \approx 10^{238}$); bu da ızgara integrasyonunu yalnızca düşük boyutlu bir referans kılar.

<!--en:74ceb86c-->
::: {.slide title="Yerine Koyma ve Sonsal Öngörü Dışdeğerlemesi"}

<!--en:e35d94ad-->
[Öngörü Ilımlılaşması]{.kicker}

<!--en:7a59b12a-->
$x_\star \in \{-3, 2, 7\}$ noktalarında $\operatorname{sigmoid}(\mathbf{z}_\star^\top \boldsymbol{\theta}_{\mathrm{MAP}})$ MAP yerine koyma tahminini tam ızgara sonsal öngörüsüyle karşılaştırmak, parametre belirsizliğinin uç öngörüleri nasıl ılımlılaştırdığını ortaya koyar:

<!--en:a90ce13e-->
- **Belirsizlik öngörüleri neden $1/2$ değerine doğru çeker:** Negatif $a = \mathbf{z}_\star^\top \boldsymbol{\theta} \ll 0$ logitleri için $\operatorname{sigmoid}(a) \approx e^a$ kesin dışbükeydir. Jensen eşitsizliği uyarınca $\mathbb{E}[e^a] > e^{\mathbb{E}[a]}$ sağlanır: daha yatık eğimli modeller $x_\star = -3$ noktasında çok daha büyük olasılıklar üretir ve sonsal ortalamaya baskın çıkar.

<!--en:7ce15002-->
::: {.slide title="x = -3 Noktasındaki 1.51 Nat Öngörü Kaymasının Muhasebesi"}

<!--en:db89576e-->
[Log-Olasılığın Ayrıştırılması]{.kicker}

<!--en:5591c3d6-->
- **İkinci dereceden varyans artışı ($+2.87$ nat):** Gauss dağılımlı bir $a \sim \mathcal{N}(\mu, s^2)$ logiti $\log \mathbb{E}[e^a] = \mu + s^2/2$ sağlar ve log-olasılığı $-6.06$ değerinden $-3.19$ değerine yükseltir.

<!--en:893b8e82-->
- **Üç karşı kayma (toplam $-1.36$ nat):** Moddan ortalamaya çarpıklık ($-0.57$), kısa üst logit kuyruğu ($-0.47$) ve $\operatorname{sigmoid}(a) < e^a$ sigmoid doyumu ($-0.32$) birleşerek net $+1.51$ nat ($4.6\times$) artışı verir.

<!--en:3dd40e9e-->
::: {.slide title="Ret Örneklemesi ve Boyutsal Çöküş"}

<!--en:a3b4dd2b-->
[2A Yöntemi: Zarfla Kabul]{.kicker}

<!--en:8022ba7c-->
Kolay işlenebilir bir $q(\boldsymbol{\theta})$ önerisi ve her yerde $M q(\boldsymbol{\theta}) \ge \widetilde{p}(\boldsymbol{\theta})$ sağlayan bir $M$ üst zarf sabiti verildiğinde, **ret örneklemesi** her $\boldsymbol{\theta} \sim q$ çekilişini $a(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{M q(\boldsymbol{\theta})}$ olasılıkla kabul eder:

<!--en:7b4b33a5-->
- **$p(\mathcal{D})$ bilinmeden tamlık:** Kabul edilen çekilişler tam olarak $\widetilde{p}(\boldsymbol{\theta})/p(\mathcal{D}) = p(\boldsymbol{\theta} \mid \mathcal{D})$ dağılımını izlerken, bilinmeyen kanıt yalnızca $\int \frac{\widetilde{p}(\boldsymbol{\theta})}{M}\,d\boldsymbol{\theta} = \frac{p(\mathcal{D})}{M}$ marjinal kabul oranını belirler.

<!--en:cdd573bd-->
- **$d$ boyutunda üstel çöküş:** Sonsal $d$ koordinatın her biri boyunca $\boldsymbol{\theta}^\star$ etrafında $n^{-1/2}$ hızıyla daraldığından önsele göre hacmi $n^{-d/2}$ hızıyla küçülür ($9\text{H}, 4\text{T}$ için $30.5\%$ $\to$ $90\text{H}, 40\text{T}$ için $10\%$ $\to$ $900\text{H}, 400\text{T}$ için $3\%$).

<!--en:e028ef08-->
::: {.slide title="Öz-Normalleştirilmiş Önem Örneklemesi"}

<!--en:f0912c34-->
[2B Yöntemi: Tüm Çekilişleri Yeniden Ağırlıklandırma]{.kicker}

<!--en:5e6ce204-->
Önerileri çöpe atmak yerine **önem örneklemesi** her $\boldsymbol{\theta}_1, \dots, \boldsymbol{\theta}_N \sim q$ çekilişini saklar ve onu $w(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{q(\boldsymbol{\theta})}$ normalleştirilmemiş oranıyla ağırlıklandırır:

<!--en:3c3fd87d-->
burada $\bar{w}_s = \frac{w_s}{\sum_{r=1}^N w_r}$ öz-normalleştirilmiş ağırlıklardır (log-sum-exp ile kararlı biçimde hesaplanır) ve $\mathbb{E}_q[w] = p(\mathcal{D})$ sabiti oranda sadeleşir:

<!--en:da80690f-->
::: {.slide title="Etkin Örneklem Büyüklüğü ve Ki-Kare Iraksaması"}

<!--en:a19461e1-->
[Ağırlık Yozlaşmasını Tanılamak]{.kicker}

<!--en:af76ffe2-->
- **Etkin örneklem büyüklüğü (ESS):** Tek bir çekiliş neredeyse tüm ağırlığı taşıdığında $N$ ağırlıklı örnek yalnızca tek bir çekiliş değerindedir. ESS bunu $\bar{w}_s$ normalleştirilmiş ağırlıkları üzerinden nicelleştirir:
  $$N_{\mathrm{eff}} = \frac{1}{\sum_{s=1}^N \bar{w}_s^2}$$

<!--en:e9f691e7-->
- **Büyük örneklem limiti:** $N \to \infty$ iken $\frac{N_{\mathrm{eff}}}{N} \to \frac{(\mathbb{E}_q[w])^2}{\mathbb{E}_q[w^2]} = \frac{1}{1 + \chi^2(p \,\|\, q)} \ge \frac{p(\mathcal{D})}{M}$ olup her zaman ret örneklemesini geçer (madeni parada $30.5\%$ karşısında $42.0\%$).

<!--en:cb2c40e0-->
- **Görülmeyen kütle tehlikesi:** Ampirik ESS, $q$ dağılımının $p$ dağılımının tüm modlarını kapsayıp kapsamadığını değil, gözlenen çekilişler arasındaki ağırlık eşitsizliğini ölçer.

<!--en:a37cafea-->
::: {.slide title="Tuzak: Hafif Kuyruklar ve Sonsuz Ağırlık Varyansı"}

<!--en:c609fb25-->
[Lojistik Regresyonda Öneri Kuyrukları]{.kicker}

<!--en:caac2a71-->
Lojistik sonsalımız üzerinde geniş Gauss önselini ($N = 20{,}000$) hedeflenmiş Laplace Gauss önerisiyle ($N = 5{,}000$) karşılaştırmak kritik bir kuyruk tehlikesini ortaya koyar:

<!--en:6175c610-->
- **Laplace önerisinin ağırlık varyansı neden sonsuzdur ($\mathbb{E}_q[w^2] = \infty$):** Herhangi bir $\boldsymbol{\theta} = t\mathbf{v}$ ışını boyunca lojistik log-olabilirlik $t$ ile yalnızca doğrusal azaldığından sonsalın kuyrukları *önselin* $\tau^2 = 4$ varyansına sahip Gauss kuyruklarıdır. Sonuç olarak $\mathbf{S}$ öneri kovaryansının herhangi bir özdeğeri $\lambda_{\min}(\mathbf{S}) \le \tau^2/2 = 2$ koşulunu sağladığında $\int (\widetilde{p}^2 / q)\,d\boldsymbol{\theta} = \infty$ olur.

<!--en:5e3560f9-->
- **Korumalı çözümler:** İki Laplace özdeğeri de ($1.17$ ve $0.05$) $2$ sınırının altındadır ve tekrarlanan çalıştırmalarda nadir ama yıkıcı ESS çöküşlerine yol açar. Daha ağır kuyruklu bir **Student-$t$ önerisi** veya $q = 0.9\,\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1}) + 0.1\,\text{prior}$ **korumalı karışımını** kullanmak $w \le 10$ sınırlı ağırlıklarını garanti eder.

<!--en:0068e53c-->
::: {.slide title="Markov Zinciri Monte Carlo ve Metropolis Kuralı"}

<!--en:c229cc50-->
[3. Yöntem: Yerel Rastgele Yürüyüşler]{.kicker}

<!--en:dcfb7a04-->
- **Durağan Markov zinciri:** Tek bir küresel $q$ önerisi yerine MCMC, sonsalı değişmez bırakan bir $T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})$ geçiş çekirdeği kurar: $\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$.

<!--en:a5f7adb9-->
- **Metropolis–Hastings kabul olasılığı:** $\boldsymbol{\theta}$ durumundan $\boldsymbol{\theta}' \sim g(\cdot \mid \boldsymbol{\theta})$ önerisini çekin ve şu olasılıkla kabul edin:
  $$\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\!\left(1,\, \frac{\widetilde{p}(\boldsymbol{\theta}')\,g(\boldsymbol{\theta} \mid \boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})\,g(\boldsymbol{\theta}' \mid \boldsymbol{\theta})}\right)$$

<!--en:f10761b5-->
- **Kanıt oranda sadeleşir:** Simetrik $g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}) = g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$ önerilerinde yukarı yönlü hamleler ($\widetilde{p}' \ge \widetilde{p}$) her zaman, aşağı yönlü hamleler ise $\widetilde{p}'/\widetilde{p}$ olasılıkla kabul edilir.

<!--en:a8090c4d-->
::: {.slide title="Reddedilen Öneriler Neden Mevcut Durumu Tekrarlamalıdır?"}

<!--en:35279e42-->
[İki Durumlu Çözümlü Metropolis Örneği]{.kicker}

<!--en:a61d3d6e-->
- **Durum değiştirme önerisiyle $\pi = (1/4, 3/4)$ hedefi:** Öneri her zaman *diğer* durumu önerdiğinde $1 \to 2$ geçişi yokuş yukarıdır ($\widetilde{p}_2/\widetilde{p}_1 = 3 \implies \alpha = 1$), $2 \to 1$ geçişi ise yokuş aşağıdır ($\alpha = 1/3$).

<!--en:b3238733-->
- **Durağanlık denetimi:** $\mathbf{T} = \begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix}$ geçiş matrisi $\pi$ dağılımını korur:
  $$\bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)\begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix} = \bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)$$

<!--en:fc257f5c-->
- **Tekrarlar neden önemlidir:** $T_{22} = 2/3$ öz-döngüsü $2$ durumundan reddedilen hamleleri kaydeder. Retleri atmak diziyi $2, 1, 2, 1$ şeklinde değiştirir ve $(1/2, 1/2)$ dağılımına yakınsatırdı.

<!--en:b95ceddc-->
::: {.slide title="Ayrıntılı Denge Sonsal Durağanlığını Garanti Eder"}

<!--en:06ec9fa2-->
[Temel MCMC Teoremi]{.kicker}

<!--en:07795ef0-->
- **Metropolis–Hastings altında simetrik akı:** $\boldsymbol{\theta}' \ne \boldsymbol{\theta}$ için $\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\bigl\{\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}),\, \pi(\boldsymbol{\theta}')g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')\bigr\}$.

<!--en:116f41e8-->
- **Ayrıntılı denge $\implies$ durağanlık:** Her iki tarafı $\boldsymbol{\theta}$ üzerinden integrallemek $\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$ sonucunu verir.

<!--en:46959de6-->
::: {.slide title="NumPy İçinde Önkoşullanmış Metropolis Gerçekleştirimi"}

<!--en:8c47a1bc-->
[Cholesky Ölçekli Rastgele Yürüyüş]{.kicker}

<!--en:cf3d44b6-->
$\boldsymbol{\theta}' = \boldsymbol{\theta} + s\mathbf{L}\boldsymbol{\epsilon}$ yerel Gauss önerilerini Laplace kovaryansının $\mathbf{L}\mathbf{L}^\top = \mathbf{H}^{-1}$ Cholesky çarpanıyla şekillendirmek, rastgele yürüyüşü sonsalın $-0.86$ korelasyonuyla hizalar:

<!--en:38f91ca2-->
Aşırı dağınık $\boldsymbol{\theta}_{\mathrm{MAP}} + 2\mathbf{L}\boldsymbol{\epsilon}$ başlangıçlarından $s = 1.1$ ölçeğiyle $4$ zincir başlatıp $2{,}000$ ısınma adımını atmak kabaca $50\%$ kabul oranı verir:

<!--en:94435a23-->
::: {.slide title="MCMC Karışması ve Doğruluğu İçin Üç Tanı Aracı"}

<!--en:3df29087-->
[Bölünmüş R-Şapka, Özilişki Süresi ve MCSE]{.kicker}

<!--en:7062ad56-->
Markov zinciri durumları seri ilişkili olduğundan ve dengeden uzakta başladığından her MCMC çalıştırması üç nicel denetim gerektirir:

<!--en:da5e69cc-->
- **1. Bölünmüş $\widehat{R}$ (potansiyel ölçek küçülme çarpanı):** $N$ uzunluğundaki $c$ zinciri $N/2$ uzunluğunda $2c$ yarı zincire bölün ve zincirler arası $B$ varyansını ortalama zincir içi $W$ varyansıyla karşılaştırın:
  $$\widehat{R} = \sqrt{\frac{\frac{N-1}{N}W + \frac{1}{N}B}{W}} \qquad (\text{require } \widehat{R} < 1.01)$$

<!--en:ff766be4-->
- **2. Bütünleşik özilişki süresi $\kappa$ ve $N_{\mathrm{eff}}$:** $k$ gecikmeli özilişki $\rho_k$ olmak üzere $\kappa = 1 + 2\sum_{k \ge 1} \rho_k$ kaç ilişkili adımın bir bağımsız çekilişe eşit olduğunu sayar ve $N_{\mathrm{eff}} = \frac{cN}{\kappa}$ verir. Bir $x_t = \phi x_{t-1} + \varepsilon_t$ AR(1) zincirinde $\rho_k = \phi^k \implies \kappa = \frac{1+\phi}{1-\phi}$ olur ($\phi = 0.9 \implies \kappa = 19$; $\phi = 0.99 \implies \kappa = 199$).

<!--en:4cbf736e-->
- **3. Monte Carlo standart hatası (MCSE):** Markov zinciri merkezi limit teoremi uyarınca zincir ortalamasının standart hatası $\mathrm{MCSE} = \frac{\hat{\sigma}_{\mathrm{post}}}{\sqrt{N_{\mathrm{eff}}}}$ değeridir.

<!--en:c9233858-->
::: {.slide title="Lojistik Sonsalda MCMC Yakınsamasının Doğrulanması"}

<!--en:961ad551-->
[Uygulamada Tanı Araçları ve İz Grafikleri]{.kicker}

<!--en:8723366f-->
- **Sağlıklı karışma:** Bölünmüş $\widehat{R} \le 1.002$ düzeyindedir ve $4$ zincir iz grafiğinde sıkıca iç içe geçer.

<!--en:b8e5d5fc-->
- **Kalibre edilmiş belirsizlik:** $\rho_1 \approx 0.80$ ile $\kappa \approx 10$ ($40{,}000$ adımın $N_{\mathrm{eff}} \approx 4{,}000$ kadarı) bulunur ve MCMC ortalaması tam ızgara ortalamasının $\sim 1\ \mathrm{MCSE}$ komşuluğuna düşer.

<!--en:d8b5a917-->
::: {.slide title="Tam Kararında Öneri Ölçeği ve Gradyan Kılavuzluğu"}

<!--en:42d26c77-->
[Adım Büyüklüğü Ödünleşimleri]{.kicker}

<!--en:e1137f85-->
Kabul oranı tek başına yakınsamayı neden hiçbir zaman belgeleyemez? $4$ zincirimizi uç $s = 0.05$ ve $s = 10$ öneri ölçeklerinde yeniden çalıştırmak her iki başarısızlık kipini de açığa çıkarır:

<!--en:048c27f1-->
- **Çok küçük adımlar ($s = 0.05$, kabul $97\%$):** Neredeyse her adım kabul edilir, ancak rastgele yürüyüş o kadar yavaş yayılır ki $\widehat{R} > 1.04$ kalır ve $40{,}000$ adım yalnızca $\sim 40$ etkin çekiliş üretir.

<!--en:0070a280-->
- **Çok büyük adımlar ($s = 10$, kabul $2\%$):** Öneriler neredeyse her zaman düşük yoğunluklu kuyruklara sıçrayıp reddedilir ve zinciri onlarca adım boyunca aynı durumda çakılı bırakır.

<!--en:90fa679c-->
- **Yüksek boyutlu ölçekleme ve Langevin dinamiği:** Rastgele yürüyüş Metropolis yöntemi $O(1/d)$ öneri varyansı ($23.4\%$ kabul hedefiyle) gerektirirken, **Langevin önerileri** $\boldsymbol{\theta}' = \boldsymbol{\theta} + \frac{\epsilon^2}{2}\mathbf{C}\nabla\log\widetilde{p}(\boldsymbol{\theta}) + \epsilon\mathbf{C}^{1/2}\boldsymbol{\xi}$ gradyan sürüklenmesini kullanarak bilinçli biçimde yokuş yukarı çıkar.

<!--en:23b839cc-->
::: {.slide title="Varyasyonel Çıkarım: Optimizasyon Yoluyla İntegrasyon"}

<!--en:166a35ac-->
[4. Yöntem: Parametrik ELBO Maksimizasyonu]{.kicker}

<!--en:540c1792-->
İlişkili örnekler çekmek yerine **varyasyonel çıkarım (VI)**, kolay işlenebilir bir $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ yoğunluk ailesi varsayar ve sonsala olan KL ıraksamasını minimize etmek üzere $\boldsymbol{\psi}$ parametrelerini optimize eder. §{sec_mdl-latent-em-elbo} ELBO özdeşliğimizde $\boldsymbol{\theta}$ vektörünü gizil değişken olarak ele almak şu ayrışımı verir:

<!--en:ff6de8bc-->
- **Bilinmeyen kanıt düşer:** $\log p(\mathcal{D})$ değeri $\boldsymbol{\psi}$ parametresine bağlı olmadığından, hesaplanabilir $\mathcal{L}(\boldsymbol{\psi})$ ELBO değerindeki her $1$ natlık artış $D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\cdot \mid \mathcal{D}))$ ıraksamasını $1$ nat azaltır.

<!--en:6652d74c-->
- **Yeniden parametreleme gradyanları:** $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ ile $\boldsymbol{\theta} = \mathbf{m} + \mathbf{s} \odot \boldsymbol{\epsilon}$ yazmak $\boldsymbol{\psi} = (\mathbf{m}, \log\mathbf{s})$ parametrelerini $\log \widetilde{p}$ içine taşır ve düşük varyanslı yansız $\nabla_{\mathbf{m}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p}]$ ile $\nabla_{\log\mathbf{s}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p} \odot \mathbf{s} \odot \boldsymbol{\epsilon}] + \mathbf{1}$ stokastik gradyanlarını verir.

<!--en:f9404cd1-->
::: {.slide title="Ters KL ve İleri KL"}

<!--en:5ee82e8f-->
[KL Iraksamasının Asimetrisi]{.kicker}

<!--en:e3ada351-->
- **Ters KL ($D_{\mathrm{KL}}(q \,\|\, p) = \int q \log\frac{q}{p}$, VI'nın kullandığı yön):** $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx 0$ ve $q(\boldsymbol{\theta}) > 0$ olan her yerde $+\infty$ değerine patlar. Bu **sıfıra zorlayıcı** (mod arayıcı) ceza, $q$ dağılımını tek bir moda kilitlenmeye ve destek genişliğini olduğundan küçük tahmin etmeye zorlar.

<!--en:3615bacf-->
- **İleri KL ($D_{\mathrm{KL}}(p \,\|\, q) = \int p \log\frac{p}{q}$):** $p > 0$ ve $q \approx 0$ olan her yerde patlar. Bu **kütle örtücü** ceza, $q$ dağılımını tüm modların üzerine köprü kurmaya (tepe noktasını boş bir vadiye koyarak) zorlar ve hesaplanamaz $p$ altında beklentiler gerektirir.

<!--en:038c5e34-->
::: {.slide title="Ortalama Alan VI Sonsal Belirsizliği Neden Küçük Tahmin Eder?"}

<!--en:577f4f42-->
[Koşullu ve Marjinal Varyans]{.kicker}

<!--en:7cecf3a6-->
- **İlişkili Gauss üzerinde ortalama alan teoremi:** $p = \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Lambda}^{-1})$ dağılımı $\boldsymbol{\Lambda}$ kesinlik matrisine ve $\rho$ korelasyonuna sahip olduğunda, çarpanlarına ayrılmış $q = \mathcal{N}(\mathbf{m}, \operatorname{diag}(\mathbf{s}^2))$ Gauss ailesi üzerinde $D_{\mathrm{KL}}(q \,\|\, p)$ ıraksamasını minimize etmek $\mathbf{m} = \boldsymbol{\mu}$ ve şu varyansı verir:
  $$s_j^2 = \frac{1}{\Lambda_{jj}} = \sigma_j^2(1 - \rho^2)$$

<!--en:28f54ae1-->
- **Kesit genişliği ve izdüşüm genişliği:** Eksenlere hizalı bir elips eğilemediğinden, ters KL düşük yoğunluklu köşelerden kaçınmak için her $s_j$ değerini $\sqrt{1 - \rho^2}$ çarpanıyla ($\rho = -0.86$ için $0.51\times$) küçültür:

<!--en:69546134-->
::: {.slide title="Eğim Marjinalinde Yaklaşıklıkların Karşılaştırılması"}

<!--en:ffafbd96-->
[Yan Yana Sentez]{.kicker}

<!--en:28a3740b-->
- **Metropolis (histogram):** Sağa çarpıklığı ve gerçek genişliği de dahil olmak üzere tam ızgara marjinalini sadakatle geri kazanır.

<!--en:2cfd0af2-->
- **Laplace (turuncu eğri):** Sonsal ortalamanın ($1.24$) solundaki MAP modunda ($1.12$) merkezlenir ve $4\%$ fazla dardır.

<!--en:6c1b5082-->
- **Ortalama alan VI (yeşil):** Sonsal ortalamayı ($1.22$) doğru yakalar, ancak gerçek marjinal genişliğin yarısına büzülür ($0.48$ karşısında $s_1 = 0.25$) ve $\rho = 0$ varsayar.

<!--en:d2a43501-->
::: {.slide title="Kavram Kontrolü: Bayesçi Hesaplama"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:1359b166-->
1. **Özilişki ve etkin örneklem büyüklüğü:** Isınma sonrası $N = 19{,}000$ adımlı bir MCMC zinciri, 1 gecikmeli özilişkisi $\phi = 0.90$ olan bir AR(1) süreci gibi davranıyor. Bütünleşik özilişki süresi $\kappa$ nedir ve zincir kaç bağımsız çekiliş değerindedir?

<!--en:d6f28c6e-->
2. **$97\%$ kabul oranını tanılamak:** $97\%$ kabul oranına sahip bir Metropolis rastgele yürüyüşü neden neredeyse kesinlikle sonsalı keşfedemiyordur ve bu başarısızlığı hangi tanı aracı açığa çıkarır?

<!--en:b5c9e527-->
3. **Ortalama alan varyans büzülmesi:** $2\text{D}$ bir Gauss sonsalının marjinal standart sapmaları $(\sigma_1, \sigma_2) = (2.0, 1.0)$ ve korelasyonu $\rho = -0.80$ değerindedir. Ortalama alan varyasyonel çıkarımı hangi $(s_1, s_2)$ standart sapmalarına yakınsar?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:5fc2f7e8-->
1. $\kappa = \frac{1 + \phi}{1 - \phi} = \frac{1.90}{0.10} = 19$ olduğundan $N_{\mathrm{eff}} = \frac{19{,}000}{19} = 1{,}000$ bağımsız çekiliş elde edilir (Monte Carlo standart hatalarını $\sqrt{19000} \approx 137.8$ değil, $\sqrt{1000} \approx 31.6$ çarpanıyla düşürür).

<!--en:c947eb0e-->
2. $97\%$ kabul oranı öneri adım büyüklüğünün çok küçük ($s \ll 1$) olduğu ve zincirin yayınım yoluyla ağır ağır süründüğü anlamına gelir; **bölünmüş $\widehat{R} \gg 1.01$** ve çok küçük bir **$N_{\mathrm{eff}}$** yavaş karışmayı hemen açığa çıkarır.

<!--en:14803730-->
3. $\sqrt{1 - (-0.80)^2} = \sqrt{0.36} = 0.60$ ile $s_j = \sigma_j\sqrt{1 - \rho^2}$ formülü uyarınca ortalama alan VI $(s_1, s_2) = (1.20, 0.60)$ değerlerine yakınsar ve marjinal belirsizliği $40\%$ oranında küçük tahmin eder.

<!--en:9e36a305-->
::: {.slide title="Özet: Bayesçi Hesaplama Yöntemleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:bbc2f3a5-->
| Yöntem | Sonsal temsili | $p(\mathcal{D})$ normalleştiricisi nasıl düşer | Başlıca tanı aracı | Tipik başarısızlık kipi |

<!--en:4222d812-->
| **Laplace yaklaşıklığı** | Modda $\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1})$ | Toplamsal $\log p(\mathcal{D})$ sabiti $\nabla, \nabla^2$ içinde sıfırlanır | MCMC örnekleriyle karşılaştırma | Çarpıklığı, ağır kuyrukları, sınırları, çok modluluğu kaçırır |

<!--en:bb29db69-->
| **Ret örneklemesi** | Bağımsız tam çekilişler | Yalnızca $p(\mathcal{D})/M$ kabul oranında görünür | Ampirik kabul oranı | Oran $n^{-d/2}$ hızıyla çöker; küresel $M$ sınırı gerektirir |

<!--en:ca3ca017-->
| **Önem örneklemesi** | Ağırlıklı çekilişler $(\boldsymbol{\theta}_s, \bar{w}_s)$ | Öz-normalleştirilmiş $\frac{\sum w_s h_s}{\sum w_s}$ oranında sadeleşir | Ağırlık ESS $1/\sum \bar{w}_s^2$ ve maksimum ağırlık | $q$ kuyrukları $p$ kuyruklarından hafifse sonsuz ağırlık varyansı |

<!--en:3f9cbf21-->
| **Metropolis–Hastings** | İlişkili Markov zinciri durumları | $\frac{\widetilde{p}(\boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})}$ kabul oranında sadeleşir | Bölünmüş $\widehat{R} < 1.01$, ESS $cN/\kappa$, MCSE | Yüksek $d$ boyutunda yavaş karışma; tek modda sıkışma |

<!--en:11f74953-->
| **Varyasyonel çıkarım** | Optimize edilmiş parametrik $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ | ELBO $\mathcal{L}(\boldsymbol{\psi})$ değerini sabit kadar kaydırır | MCMC / ayrılmış NLL ile karşılaştırma | Mod arayan ters KL; ortalama alan standart sapmayı $\sqrt{1-\rho^2}$ ile daraltır |
