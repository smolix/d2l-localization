<!--en:03f9ff0c-->
# Ağırlık Sönümü

<!--en:d2c240c4-->
:numref:`sec_generalization_basics` içinde model karmaşıklığını olabilecek en kaba yoldan, yani ayrık polinom öznitelik sayısını $k + 1$ değiştirerek denetledik. Ne var ki ayrık öznitelik seçimi kısa sürede duvara toslar. Yüzlerce ya da binlerce öznitelikli yüksek boyutlu problemlerde $2^d$ olası öznitelik altkümesi bulunur; daha da kötüsü, bir polinom aşırı öğrendiğinde neredeyse eşdoğrusal öznitelikleri birbirine sadeleştirmek için $w_j$ ağırlıklarının milyonlara ve ötesine patladığını görmüştük.

<!--en:5617c51f-->
Temel patolojiyi en yalın iki öznitelikli biçimiyle görmek için oda sıcaklığını yan yana konmuş, her biri gerçek sıcaklığı artı küçücük bir bağımsız gürültü oynamasını okuyan iki gürültülü termometreden ($x_1$ ve $x_2$) tahmin ettiğinizi düşünün. Ağırlıkları toplamı $2$ olan iki doğrusal modeli ele alın:

<!--en:302b7fd5-->
- **Model A**, $\mathbf{w} = (1, 1)^\top$ seçerek iki algılayıcının ortalamasını alır ve algılayıcı gürültü varyansını yarıya indirir.

<!--en:64d1378c-->
- **Model B**, $\mathbf{w} = (501, -499)^\top$ seçer. İki termometre uzlaştığı sürece $501 x_1 - 499 x_2 = 2 x_1$ aynı ortalamayı verir; ancak iki algılayıcı arasındaki küçücük bir $x_1 - x_2$ farkı bile $500$ kat büyütülür.

<!--en:248ab259-->
$x_1 - x_2$ farkının şans eseri etiket gürültüsüyle hafifçe ilintilendiği küçük bir eğitim örnekleminde düzenlileştirilmemiş en küçük kareler eğitim hatasından incecik bir pay tıraşlamak için $(501, -499)^\top$ ağırlıklarını seçecek, ama yeni okumalarda ağır biçimde başarısız olacaktır. Ağırlıkların zayıf belirlenmiş doğrultular boyunca patlamasını önlerken tüm $d$ özniteliği modelde nasıl tutabiliriz?

<!--en:62a4fbf6-->
İstatistikte *ridge regresyonu* veya *Tikhonov düzenlileştirmesi* :cite:`Hoerl.Kennard.1970,tikhonov1977solutions`, derin öğrenmede ise *ağırlık sönümü* olarak bilinen klasik çözüm, doğrudan kayıp fonksiyonuna $\|\mathbf{w}\|_2^2$ karesel Öklid normu üzerinde pürüzsüz bir ceza ekler. Bu bölümde ağırlık sönümünü birbirini tamamlayan dört bakış açısından (cezalı optimizasyon, SGD içinde adım bazlı çarpımsal çürüme, Bayesçi Gauss önselleri ve $\mathbf{X}^\top\mathbf{X}$ özvektörleri boyunca spektral küçültme) türetiyor ve dört çerçevenin tamamında hem sıfırdan hem de özlü biçimde gerçekleştiriyoruz.

<!--en:25b1b282-->
## Norm Cezaları

<!--en:a655a4ce-->
### Cezalı Kayıp

<!--en:aabc9f3c-->
Öznitelik sayısını kısıtlamak yerine doğrusal bir modelin etkin kapasitesini ağırlık vektörünün karesel $\ell_2$ normunu $\|\mathbf{w}\|_2^2 = \sum_{j=1}^d w_j^2$ cezalandırarak denetleriz. Bu cezayı negatif olmayan bir $\lambda \geq 0$ *düzenlileştirme sabitiyle* $L(\mathbf{w}, b)$ ortalama karesel hata kaybına eklemek düzenlileştirilmiş amaç fonksiyonunu verir:

<!--en:1876425b-->
Bir kez daha $\frac{1}{2}$ çarpanı $\|\mathbf{w}\|_2^2$ türevini aldığımızda ortaya çıkan $2$ çarpanını sadeleştirir. :eqref:`eq_wd-objective` ile verilen ifadenin üç temel özelliğine dikkat edin:

<!--en:4eb7520a-->
1. **$\lambda$ üzerinden ödünleşim:** $\lambda = 0$ seçmek düzenlileştirilmemiş en küçük kareleri geri verir; $\lambda$ değerini artırmak büyük ağırlıklara daha dik bir vergi koyarak $\mathbf{w}$ vektörünü $\mathbf{0}$ noktasına çeker (ve $\lambda \to \infty$ iken $\mathbf{w} \to \mathbf{0}$ yapar).

<!--en:ea57fc3f-->
2. **$b$ ek girdisini neden cezasız bırakırız?** $b$ ek girdisi yalnızca ortalama çıktı düzeyini $y$ hedefinin ortalamasıyla eşleşecek biçimde kaydırır; $y$ örneğin Celsius yerine Kelvin cinsinden ölçülseydi $b$ değerini sıfıra doğru küçültmek modelin girdi bozulmalarına duyarlılığını hiç azaltmaksızın her tahmini sıfıra doğru yanlı hale getirirdi.

<!--en:73450303-->
3. **Öznitelik ölçeklemesi önemlidir:** $\sum_j w_j^2$ koordinatlar boyunca ham karesel katsayıları topladığından, bir özniteliği metre yerine milimetre cinsinden yeniden ifade etmek onun $w_j$ ağırlığını $1{,}000$ sayısına böler ve ceza katkısını $10^6$ kat azaltır. Uygulamada eşyönlü bir $\|\mathbf{w}\|_2^2$ cezası uygulamadan önce öznitelikler karşılaştırılabilir ölçeklere (sıfır ortalama, birim varyans) standartlaştırılır.

<!--en:a4462d77-->
Neden karesel $\ell_2$ normu cezalandırılır? İki termometreli örneğimizde $(1, 1)^\top$ için $\|\mathbf{w}\|_2^2 = 2$ olurken $(501, -499)^\top$ için $\|\mathbf{w}\|_2^2 = 500{,}002$ olur; dolayısıyla küçücük bir $\lambda > 0$ bile iki algılayıcıyı birbirinden çıkarmak yerine ortalamalarını almayı güçlü biçimde tercih eder.

<!--en:b540d608-->
### Gradyan Adımında Ağırlık Sönümü

<!--en:6d47223b-->
$\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ cezası mini yığınlı SGD güncelleme kuralımızı nasıl değiştirir? $\nabla_{\mathbf{w}}\left(\frac{\lambda}{2}\|\mathbf{w}\|_2^2\right) = \lambda \mathbf{w}$ olduğundan cezalı gradyan adımı şöyledir:

<!--en:64f716a8-->
Sağdaki ilk terime bakın: **olağan veri güdümlü $-\eta\,\partial L / \partial \mathbf{w}$ gradyan adımını atmadan önce ağırlık vektörünü $(1 - \eta\lambda) < 1$ çarpanıyla çarpar, her güncellemede sıfıra doğru hafifçe küçültürüz ("çürütürüz").** Derin öğrenme uygulayıcılarının $\ell_2$ düzenlileştirmesine *ağırlık sönümü* adını vermesinin nedeni bu $(1 - \eta\lambda)$ çarpımsal küçültme çarpanıdır. (Yalın SGD için kayba $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ eklemek ile ağırlıkları $(1 - \eta\lambda)$ çarpanıyla çürütmek cebirsel olarak özdeştir; :numref:`chap_optimization` içindeki Adam gibi uyarlamalı optimize edicilerde ise çarpımsal ağırlık sönümünü *AdamW* biçiminde ayrıştırmak önemli bir fark yaratır.)

<!--en:1d00da26-->
### $\ell_1$ Cezası ve Seyreklik

<!--en:3cd5388f-->
Karesel $\ell_2$ normu $\|\mathbf{w}\|_2^2 = \sum_j w_j^2$ yerine istatistikte *Lasso* :cite:`Tibshirani.1996` olarak bilinen $\ell_1$ normunu $\|\mathbf{w}\|_1 = \sum_j |w_j|$ koysaydık ne olurdu? Kısıt kümelerinin geometrisini karşılaştırmak (:numref:`fig_ridge_geometry`) çarpıcı bir fark ortaya koyar. $\|\mathbf{w}\|_2^2 \leq r^2$ kısıtı altında $L(\mathbf{w})$ veri kaybını en aza indirmek pürüzsüz yuvarlak bir diskin ($\mathbb{R}^d$ içinde kürenin) içinde arama yapar; burada eliptik kayıp eşyükselti eğrileri sınıra neredeyse her zaman *her* $w_j$ koordinatının küçük ama sıfırdan farklı olduğu bir noktada değer. $\|\mathbf{w}\|_1 \leq r$ kısıtı altında $L(\mathbf{w})$ kaybını en aza indirmek ise buna karşılık köşeleri doğrudan koordinat eksenleri üzerinde yatan keskin köşeli bir eşkenar dörtgenin (çapraz çokyüzlünün) içinde arama yapar. Eliptik kayıp eşyükselti eğrileri çoğu zaman önce bu keskin köşelerden birine çarparak pek çok $w_j$ koordinatını *tam sıfıra* ayarlar ve otomatik öznitelik seçimi (seyreklik) gerçekleştirir.

<!--en:62e1b98b-->
![$\ell_2$ ridge regresyonu (sol panel) ile $\ell_1$ Lasso regresyonunun (sağ panel) kısıt geometrisi. Düzenlileştirilmemiş $\hat{\mathbf{w}}$ en küçüğünden genişleyen eliptik $L(\mathbf{w})$ veri kaybı eşyükselti eğrileri pürüzsüz $\ell_2$ çemberiyle genellikle eksenlerden uzakta buluşup iki ağırlığı da sıfırdan farklı tutarken, $\ell_1$ eşkenar dörtgeninin keskin bir köşesine çoğu zaman tam eksen üzerinde çarpar (ve $w_2 = 0$ yapar).](../img/mdl-linreg-ridge-geometry.svg)

<!--en:90e0766f-->
### Ağırlıklar Üzerinde Gauss Önseli

<!--en:ff0dd985-->
Gauss gözlem gürültüsü altında maksimum olabilirliğin :numref:`subsec_normal_distribution_and_squared_loss` içinde bize karesel veri kaybını vermesi gibi, Bayesçi istatistik de ağırlık sönümüne aynı ölçüde temiz bir olasılıksal yorum kazandırır. Herhangi bir veri gözlemlemeden önce ağırlıklar üzerine bağımsız $w_j \sim \mathcal{N}(0, \tau^2)$ olacak biçimde eşyönlü sıfır ortalamalı bir Gauss *önsel dağılımı* koyduğumuzu, böylece $p(\mathbf{w}) \propto \exp(-\|\mathbf{w}\|_2^2 / (2\tau^2))$ olduğunu, etiketlerin ise $y \mid \mathbf{x}, \mathbf{w}, b \sim \mathcal{N}(\mathbf{w}^\top\mathbf{x} + b, \sigma^2)$ dağılımını izlediğini varsayalım.

<!--en:8a07b62f-->
Bayes teoremi uyarınca $p(\mathbf{w} \mid \mathbf{X}, \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}, b)\,p(\mathbf{w})$ *sonsal yoğunluğu*, negatif logaritması en aza indirilerek en üst düzeye çıkarılır (*maksimum sonsal* veya MAP tahmini):

<!--en:d0e19a01-->
İfadeyi baştan sona $n / \sigma^2$ değerine bölmek $\lambda = \sigma^2 / (n\tau^2)$ ile :eqref:`eq_wd-objective` içindeki ağırlık sönümü amaç fonksiyonumuzu geri verir. Bu oranın ne kadar anlamlı olduğuna dikkat edin: ağırlıkların küçük olduğuna ilişkin daha güçlü önsel inanç (küçük $\tau^2$) ya da daha gürültülü gözlemler (büyük $\sigma^2$) daha güçlü $\lambda$ düzenlileştirmesi gerektirirken, örneklem büyüklüğü $n \to \infty$ büyüdükçe $\lambda = \sigma^2 / (n\tau^2) \to 0$ cezası sıfırlanır; çünkü bol veri sonunda kendi adına konuşur.

<!--en:d961af34-->
## Sıfırdan Ağırlık Sönümü

<!--en:43535bbc-->
Ağırlık sönümünün neredeyse eğitim örneği sayısı kadar ağırlığa sahip bir modeli nasıl kurtardığını görmek için $d = 200$ boyutunun $n_{\textrm{train}} = 300$ eğitim örneklemi büyüklüğüne yaklaştığı yüksek boyutlu bir yapay regresyon problemi kuralım. Açıkça $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{200})$ girdileri çekiyor ve etiketleri şu bağıntıdan üretiyoruz:

<!--en:57c56608-->
bunun için :numref:`sec_oo-design` içindeki `SyntheticRegressionData` sınıfını kullanarak (20 örnekli mini yığınlar halinde) $300$ eğitim örneği ve $1{,}000$ doğrulama örneği oluşturuyoruz. Gerçek $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top$ ağırlıklarının koordinat ölçeği $\tau = 0.1$ düzeyindedir ve gürültü oldukça büyüktür: $\sigma = 1$ standart sapması gürültüsüz sinyalin standart sapması olan $\|\mathbf{w}^*\| = \sqrt{2} \approx 1.4$ ile karşılaştırılabilir büyüklüktedir. Teknik olarak 300 örnek tüm 200 ağırlığı belirlemeye yetse de bunların pek çok doğrusal bileşiminin yalnızca zayıf biçimde sabitlendiğini birazdan göreceğiz.

<!--en:72b723fe-->
Herhangi bir şey eğitmeden önce doğrulama kaybı için iki kıyaslama düzeyi belirleyelim. Bağımsız standart normal $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ girdileri ve $\epsilon \sim \mathcal{N}(0, \sigma^2)$ gürültüsü için $(\mathbf{w}, b^*)$ noktasındaki beklenen kayıp $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \frac{1}{2}\sigma^2$ değerine eşittir (:numref:`sec_linear_scratch`). Dolayısıyla tüm 200 girdiyi görmezden gelip her yerde $b^*$ tahmin eden önemsiz bir sabit model $\frac{1}{2}(\|\mathbf{w}^*\|^2 + \sigma^2) = \frac{1}{2}(2 + 1) = 1.5$ beklenen kaybına uğrarken, kâhin $(\mathbf{w}^*, b^*)$ parametreleri $\sigma^2/2 = 0.5$ değerine ulaşır. Öğrenilen herhangi bir model 200 ağırlığını haklı çıkarmak için 1.5 sınırının rahatça altına inmelidir.

<!--en:c647d9d5-->
### Cezalı Model

<!--en:e4a9ef3a-->
$\frac{1}{2}\|\mathbf{w}\|_2^2$ değerini döndürmek üzere `l2_penalty(w)` fonksiyonunu tanımlıyoruz:

<!--en:7c914706-->
:numref:`sec_oo-design` içindeki `LinearRegressionScratch` sınıfından (:numref:`sec_linear_scratch` içindeki sıfırdan modelimizin nesne yönelimli sürümünden) bir alt sınıf türetiyoruz. Türev alma ve optimizasyon için :eqref:`eq_wd-objective` ile verilen cezalı amaç fonksiyonunu döndürmesi üzere yalnızca `training_step` metodunun değişmesi yeterlidir. Kritik olarak `validation_step` cezasız karesel kaybı bildirmeyi sürdürür; böylece farklı $\lambda$ değerleri arasındaki doğrulama kayıpları tahmin doğruluğunun doğrudan karşılaştırılabilir ölçüleri olarak kalır.

<!--en:22cdfdb8-->
### Cezalı ve Cezasız Eğitim

<!--en:568dc56d-->
Eğitim ve doğrulama eğrilerini çizerken `WeightDecayScratch` modelini $\eta = 0.05$ öğrenme oranıyla 50 dönem boyunca (750 SGD adımı) eğitmek ve uydurulan modeli, dönem bazlı doğrulama kayıplarını ve öğrenilen $\|\mathbf{w}\|_2$ ağırlık normunu döndürmek üzere `train_scratch(lambd, data)` fonksiyonunu yazalım (karşılaştırma için gerçek $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top \in \mathbb{R}^{200}$ ağırlık vektörünün normu $\|\mathbf{w}^*\|_2 = \sqrt{200 \times 0.1^2} \approx 1.4$ düzeyindedir):

<!--en:94afbb21-->
Düzenlileştirmeyi bütünüyle kapatarak `lambd = 0` ile başlıyoruz.

<!--en:15941bf7-->
Eğitim kaybı gerçek parametrelerin ulaştığı 0.5 indirgenemez gürültü tabanının çok altına, kabaca 0.2–0.3 düzeyine dalar ve modelin 300 eğitim etiketindeki gürültüyü ezberlediğini doğrular. Bu sırada doğrulama kaybı yalnızca iki veya üç dönem sonra 0.8–1.0 aralığında bir en küçüğe iner ve ardından düzenli biçimde tırmanarak genellikle 1.1 ile 1.9 arasında sonlanır. 50 dönemin ardından bu 200 ağırlıklı model erken kazancının büyük bölümünü geri vermiştir ve çoğu zaman 1.5 düzeyindeki önemsiz sabit $b^*$ tahmincisinden daha iyi (bazen daha da kötü) sonuç verir: ders kitaplık bir aşırı öğrenme sergisi. Doğrulama kaybı neden yalnızca 30 ila 45 gradyan adımından sonra bu kadar erken dibe vurur? Gradyan inişinin ağırlık uzayında önce hangi doğrultuları öğrendiğini incelediğimizde bunun nedenini açığa çıkaracağız.

<!--en:2098c14c-->
Şimdi ağırlık sönümünü açıyoruz. $\lambda$ değerini körlemesine tahmin etmek yerine Gauss önsel formülüne başvuruyoruz: $\sigma = 1$, $n = 300$ ve gerçek ağırlık ölçeği $\tau = 0.1$ için MAP tahmini $\lambda = \sigma^2/(n\tau^2) = \frac{1}{3}$ değerini önerir.

<!--en:3e068915-->
Artık eğitim eğrisi güvenli biçimde 0.5 üzerinde kalan cezalı amaç fonksiyonunu izler: ceza, modelin eğitim etiketlerindeki gürültünün peşine düşmesini engeller. Doğrulama kaybı sabit tahmincinin 1.5 temel çizgisinin oldukça altında, kabaca 0.75–1.05 aralığına yerleşir ve düz kalırken ağırlık normu yaklaşık 2 değerinden 1.2 civarına, gerçek $\|\mathbf{w}^*\| \approx 1.4$ normundan bile *daha kısa* bir boya küçülür. Düzenlileştirilmiş ağırlıklar gerçek uzunluğun altına küçültülmüş olsa bile düzenlileştirilmemiş ağırlıklardan çarpıcı ölçüde daha iyi genelleme yapar.

<!--en:346aa533-->
Burada ne kazandığımız konusunda dürüst olalım. 50 dönemin tamamı boyunca eğitilen cezasız modelle karşılaştırıldığında ağırlık sönümü doğrulama kaybını dörtte bir ila yarı oranında keser. Ancak en iyi döneminde durdurulan aynı cezasız modelle karşılaştırıldığında kazanç küçüktür: her ikisi de yaklaşık 0.8–1.0 düzeyine ulaşır. Uygulamadaki fark kararlılıktır. Ağırlık sönümü bizzat amaç fonksiyonunu değiştirdiğinden ne kadar uzun süre eğitirsek eğitelim çözümü iyi kalır; cezasız çalıştırma ise tek başına eğitim kaybının hiçbir ipucu vermediği bir denge noktasında durdurulmak zorundadır. Hem düzenlileştirmenin hem de erken durdurmanın *neden* böyle davrandığını anlamak için ağırlık vektörünün içine bakalım ve cezanın gerçekte hangi bileşenleri ayıkladığını soralım.

<!--en:7008eeb7-->
## Özvektörler Boyunca Küçültme

<!--en:ba87bc4b-->
$\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ eklemek her ağırlığı körlemesine aşağı ölçeklemek yerine doğrulama hatasını neden bu kadar çarpıcı biçimde iyileştirir? Bu soruyu sırt amaç fonksiyonunun tam en küçükleyicisine öznitelik kovaryans matrisinin öztabanında bakarak kapalı biçimde yanıtlayabiliriz.

<!--en:89d8783c-->
### Ridge Tahmin Edicisi

<!--en:b2d9375f-->
$b = 0$ olacak biçimde özniteliklerin ve etiketlerin merkezlendiğini varsayalım ve :eqref:`eq_wd-objective` içindeki sırt amaç fonksiyonunu matris biçiminde yazalım:

<!--en:bdbbe0c5-->
$\nabla_{\mathbf{w}} L_{\lambda}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) + \lambda \mathbf{w} = \mathbf{0}$ gradyanını sıfıra eşitlemek düzenlileştirilmiş normal denklemleri verir:

<!--en:a04b02fa-->
Anında ortaya çıkan cebirsel sonuca dikkat edin: $\mathbf{X}^\top\mathbf{X}$ tekil olduğunda bile (örnek sayısı öznitelik sayısından az olduğunda her zaman böyledir: $n = 20$ ve $d = 200$ iken $\mathbf{X}^\top\mathbf{X}$ matrisinin 180 sıfır özdeğeri vardır, bkz. :exref:`ex_weight-decay-more-weights` alıştırması), herhangi bir $\lambda > 0$ için $n\lambda\mathbf{I}$ eklemek her özdeğeri $n\lambda > 0$ kadar yukarı kaydırarak $\mathbf{X}^\top\mathbf{X} + n\lambda\mathbf{I}$ matrisini kesin pozitif tanımlı ve tersinir yapar.

<!--en:405eb427-->
### Küçültme Çarpanları

<!--en:34461345-->
:eqref:`eq_wd-ridge-normal` ile verilen sistemin öznitelik uzayındaki her doğrultu boyunca nasıl etki ettiğini görmek için $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ özniteliklerin $d \times d$ boyutlu örneklem ikinci moment (kovaryans) matrisi olsun. $\mathbf{S}$ bakışımlı ve pozitif yarı tanımlı olduğundan (:numref:`sec_linear-algebra`), $\mu_1 \geq \mu_2 \geq \cdots \geq \mu_d \geq 0$ özdeğerleri ve birim dik $\mathbf{v}_1, \ldots, \mathbf{v}_d$ özvektörleriyle $\mathbf{S} = \sum_{j=1}^d \mu_j \mathbf{v}_j \mathbf{v}_j^\top$ birim dik özayrışımına sahiptir. Burada $\mu_j = \frac{1}{n}\|\mathbf{X}\mathbf{v}_j\|_2^2$, eğitim girdilerinin $\mathbf{v}_j$ doğrultusu boyunca görgül varyansını (yayılımını) ölçer.

<!--en:35373209-->
Bu öztabanda $\mathbf{S}$ matrisi $\mathbf{v}_j$ üzerine onu $\mu_j$ ile çarparak etki ederken, $(\mathbf{S} + \lambda\mathbf{I})^{-1}$ tersi $\mathbf{v}_j$ üzerine onu $\mu_j + \lambda$ değerine bölerek etki eder. $\mu_j > 0$ olduğu her durumda $\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda}$ sırt bileşenini düzenlileştirilmemiş $\mathbf{v}_j^\top \hat{\mathbf{w}}_0$ en küçük kareler bileşeniyle karşılaştırmak şu bağıntıyı verir:

<!--en:1d54113c-->
Her $\mathbf{v}_j$ özdoğrultusu kendine ait bir *küçültme çarpanıyla* çarpılır (:numref:`fig_ridge_shrinkage`):

<!--en:393d6b6f-->
![$\mu$ özdeğerli bir özvektör boyunca $\mu / (\mu + \lambda)$ sırt küçültme çarpanının $\lambda$ düzenlileştirme sabitine (logaritmik ölçek) karşı değişimi. Verinin iyi belirlediği bir doğrultu $\lambda \ll \mu$ iken neredeyse hiç dokunulmadan korunur ve $\lambda \gg \mu$ olduğunda sıfıra doğru güçlü biçimde küçültülür; çarpan $\lambda = \mu$ noktasında $\frac{1}{2}$ değerini alır (noktalarla gösterilmiştir). $\mu = 0$ olan doğrultular her $\lambda > 0$ için sıfıra ayarlanır (kesikli çizgi).](../img/mdl-linreg-ridge-shrinkage.svg)

<!--en:e71d251e-->
Ridge regresyonunun sırrı burada yatar: **ağırlık sönümü tekdüze bir küçültme değil, varyansa uyarlamalı yönlü bir süzgeçlemedir.**

<!--en:a1f86f4a-->
- Verinin zengin biçimde değiştiği **iyi belirlenmiş doğrultular** boyunca ($\mu_j \gg \lambda$) eğim gözlemlerce sıkıca sabitlenir ve $\mu_j / (\mu_j + \lambda) \approx 1$ küçültme çarpanı en küçük kareler tahminine neredeyse hiç dokunmaz.

<!--en:ce283d24-->
- Verinin neredeyse hiç değişmediği **zayıf belirlenmiş doğrultular** boyunca ($\mu_j \ll \lambda$), örneğin neredeyse özdeş iki termometremiz arasındaki $x_1 - x_2$ farkında, düzenlileştirilmemiş en küçük kareler gürültüyü küçücük bir $\mu_j$ değerine bölüp patlarken (katsayı varyansı $\sigma^2 / (n \mu_j)$ olur), ridge regresyonu $\mu_j / (\mu_j + \lambda) \approx \mu_j / \lambda \ll 1$ ile çarparak gürültülü bileşeni sönümler.

<!--en:fe31a261-->
- **Gözlenmeyen sıfır uzayı doğrultuları** boyunca ($\mu_j = 0$) ridge regresyonu ağırlık bileşenini özdeş olarak $0$ değerine ayarlar.

<!--en:b5c33d76-->
### Verimizin Belirlediği Doğrultular

<!--en:867f67b7-->
Bu spektral tabloyu $d = 200$ boyutlu `data` veri kümemiz üzerinde doğrulayalım. İlk olarak 300 eğitim girdisi için (spektrumu neredeyse hiç değiştirmeyen merkezlenmemiş haliyle) $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ matrisinin $\mu_j$ özdeğerlerini ve $\lambda = \frac{1}{3}$ noktasındaki küçültme çarpanlarını hesaplıyoruz. :numref:`sec_linear-algebra` içinde olduğu gibi `eigh` özdeğerleri artan sırada, özvektörleri ise ikinci çıktısının sütunları olarak döndürür. Ayrıca ridge regresyonunun en küçük kareler koordinatının yarısından fazlasını sildiği zayıf belirlenmiş doğrultuları işaretlemek üzere kaç özdeğerin $\lambda$ altında kaldığını da sayıyoruz:

<!--en:c00fdb38-->
Özdeğerlerin hiçbiri sıfır değildir: 300 örnek ağırlık uzayının tüm 200 boyutunu germeye yeter. Yine de veri bazı doğrultuları diğerlerinden çok daha sıkı kısıtlar. Özdeğerler yüzde birkaçtan yaklaşık 3.2 değerine kadar neredeyse iki büyüklük mertebesine yayılır ve kabaca dörtte biri (50 ila 60 doğrultu) $\lambda = \frac{1}{3}$ sınırının altında kalır. Karşılık gelen küçültme çarpanları yaklaşık 0.1 ile 0.9 arasında değişir. Bunların toplamı *etkin parametre sayısını* $\textrm{df}(\lambda) = \sum_j \mu_j/(\mu_j + \lambda)$ tanımlar ve burada $\textrm{df}(\frac{1}{3}) \approx 127$ olur: 200 ham ağırlıktan oluşan düzenlileştirilmiş model sanki yaklaşık 127 etkin parametresi varmış gibi davranır.

<!--en:ab762a42-->
Küçücük bir özdeğer en küçük karelere tam olarak ne kadar zarar verir? $\mathbf{v}_j$ özvektörü boyunca etiket gürültüsü $\frac{1}{n}\mathbf{v}_j^\top\mathbf{X}^\top\mathbf{y}$ içine ($\|\mathbf{X}\mathbf{v}_j\|^2 = n\mu_j$ olduğundan) standart sapması $\sigma\sqrt{\mu_j/n}$ olan rastgele bir $\frac{1}{n}(\mathbf{X}\mathbf{v}_j)^\top\boldsymbol{\epsilon}$ bozulması katar. En küçük kareler $\mu_j$ değerine bölme yaptığı için $\mathbf{v}_j^\top\hat{\mathbf{w}}_0$ koordinatını kabaca $\sigma/\sqrt{n\mu_j}$ kadar kaydırır: bu kayma $\mu_j = 1$ iken yaklaşık 0.06 düzeyindedir ama $\mu_j = 0.04$ iken tam 0.3 düzeyine fırlar. Gerçek koordinatların büyüklüğü yalnızca $\|\mathbf{w}^*\|/\sqrt{200} = 0.1$ civarında olduğundan en küçük özdeğerli doğrultular boyunca en küçük kareler gürültüye boğulur. Bu sırada doğrulama girdileri eşyönlü standart normaldir; dolayısıyla $\|\mathbf{w} - \mathbf{w}^*\|_2^2 = \sum_j c_j^2$ normunun dik dönüşüm değişmezliği uyarınca $\mathbf{v}_j$ boyunca bir $c_j$ hatası, $\mu_j$ değerinden bağımsız olarak beklenen doğrulama kaybını $c_j^2/2$ kadar şişirir. Eğitilmiş her iki modelin $\mathbf{w} - \mathbf{w}^*$ parametre hatasını özvektörler üzerine izdüşürerek (`V.T @ (w - w_star)`) ve zayıf belirlenmiş $k$ doğrultuda biriken toplam karesel hatayı kalan doğrultularla karşılaştırarak bunu doğrudan doğrulayalım:

<!--en:97e1e654-->
Bu döküm tüm öyküyü anlatır. Düzenlileştirme olmadan özvektörlerin kabaca dörtte biri toplam karesel parametre hatasının yarısından fazlasını oluşturur: kalan tüm doğrultuların toplamındaki yaklaşık 0.5 değerine karşılık tipik olarak 0.8 ile 2.2 arasında yer alır. Ağırlık sönümünü açmak bu zayıf belirlenmiş hatayı iki ila altı kat azaltırken geri kalanını ılımlı biçimde kırpar ve her grupta yaklaşık 0.3 ila 0.5 bırakır. Daha iyi belirlenmiş doğrultular boyunca bile etiket gürültüsü gerçek koordinatlara kıyasla önemsiz değildir; bu yüzden onları 0.5–0.9 çarpanıyla küçültmek yine sinyalden çok gürültüyü atar. Hızlı bir doğrulama olarak toplam karesel parametre hatasının yarısı artı $\sigma^2/2 = 0.5$, her iki çalıştırmada gözlemlediğimiz doğrulama kaybıyla kabaca eşleşir. Sonuçta ağırlık sönümü iki termometremizin $x_1 - x_2$ fark doğrultusunda uyguladığı seçici sönümlemenin aynısını kötü koşullu elli kadar doğrultu boyunca eşzamanlı olarak gerçekleştirmiştir.

<!--en:b41b9fdf-->
Bu spektral bakış daha önce açık bıraktığımız gizemi de çözer: cezasız çalıştırma neden yalnızca iki veya üç dönem sonra en düşük doğrulama kaybına ulaşmıştı? Cezasız kayıp üzerinde her gradyan adımı $\mathbf{v}_j$ boyunca geçerli koordinat ile onun en küçük kareler çözümü arasındaki farkı $1 - \eta\mu_j$ çarpanıyla daraltır. $\eta = 0.05$ ile 15 adımlık tek bir dönemden sonra büyük özdeğerli bir doğrultu ($\mu_j = 3.2$) farkının $1 - 0.84^{15} \approx 93\%$ kadarını çoktan kapatmışken, küçük özdeğerli bir doğrultu ($\mu_j = 0.04$) yalnızca $1 - 0.998^{15} \approx 3\%$ kadarını kapatmıştır. İki dönem sonrasında gradyan inişi iyi belirlenmiş doğrultular boyunca özünde yakınsamış, gürültülü doğrultular boyunca ise neredeyse hiç kıpırdamamıştır; bu da ridge tahmin edicisini yakından taklit eder. Bu benzerlik nicel hale getirilebilir. Sıfıra yakın ağırlıklardan başlandığında $t$ adım $\mathbf{v}_j$ boyunca en küçük kareler koordinatının $1 - (1 - \eta\mu_j)^t$ kesrini biriktirir ve bu değer $\lambda \approx 1/(\eta t)$ ile $\mu_j/(\mu_j + \lambda)$ sırt çarpanına yakındır: her ikisi de $\mu_j \gg 1/(\eta t)$ iken yaklaşık $1$, $\mu_j \ll 1/(\eta t)$ iken yaklaşık $\eta t \mu_j$ olur. $\eta = 0.05$ değerinde 30 ila 45 adımlık en iyi durma noktamız $1/(\eta t)$ oranını $0.45$ ile $0.67$ arasına, yani önselin önerdiği $\lambda = \frac{1}{3}$ ile aynı mertebeye koyar. Ne var ki eğitime devam ederseniz zayıf belirlenmiş o doğrultular düzenli biçimde etiket gürültüsünü emerek doğrulama kaybını yeniden yukarı sürer. *Erken durdurma* bu nedenle başlı başına gerçek bir düzenlileştirme biçimidir ve bu deneyde doğruluk bakımından ağırlık sönümüyle boy ölçüşür. Bununla birlikte dağıtımı daha zahmetlidir; çünkü en iyi durma noktası öğrenme oranı ve mini yığın gürültüsüyle kayar ve her çalıştırma boyunca doğrulama verisi üzerinde izlenmelidir (:exref:`ex_weight-decay-early-stopping` alıştırması).

<!--en:d52bb9d8-->
## Özlü Gerçekleştirim

<!--en:ca6763fe-->
Ağırlık sönümü sinir ağı eğitiminde her yerde kullanıldığından başlıca her derin öğrenme çerçevesi :eqref:`eq_wd-update` ile verilen güncellemeyi doğrudan optimize edicinin uygulamasına izin verir; böylece kayıp fonksiyonunu değiştirmeniz gerekmez. Kolaylığın ötesinde bu bütünleştirme hesaplama açısından da temizdir: optimize edici zaten adım başına her parametreyi bir kez ziyaret eder, dolayısıyla çürüme çarpanını uygulamak neredeyse hiç ek yük getirmez. Çerçeveler ayrıca parametre bazında güncelleme kurallarını destekleyerek ek girdilere dokunmadan ağırlıkları çürütmemize olanak tanır.

<!--en:46a15796-->
Yalnızca `d2l.LinearRegression` sınıfından `WeightDecay` alt sınıfını türetiyor ve `configure_optimizers` içinde çerçevenin SGD optimize edicisine `wd` ağırlık sönümü hiperparametresini geçiriyoruz (:eqref:`eq_wd-objective` ile eşleşmesi üzere yalnızca $\mathbf{w}$ ağırlıklarının cezalandırılması için ek girdi parametresini çürümeden muaf tutarak).

<!--en:90d19965-->
Gluon'da `Trainer` örneği oluştururken ağırlık sönümü hiperparametresini doğrudan `wd` olarak geçiriyoruz. Gluon her parametrenin çürümesini kendi `wd_mult` özniteliğiyle ölçeklediğinden ek girdi üzerinde `wd_mult = 0` ayarlamak onu çürümeden muaf tutar.

<!--en:2d516e0f-->
PyTorch optimize edicileri bir `weight_decay` argümanı kabul eder. Parametreleri iki parametre grubuna ayırarak `net.bias` parametresini düzenlileştirmeden bırakırken `weight_decay` cezasını yalnızca `net.weight` üzerine uyguluyoruz. :numref:`sec_linear_concise` içinde olduğu gibi ilk ileri geçiş tembel katmanın parametrelerini somutlaştırdıktan sonra `weight_init` uygulayarak ağırlıkları $\mathcal{N}(0, 0.01^2)$ dağılımından ve ek girdiyi sıfıra ilkliyoruz.

<!--en:024a5fac-->
Keras optimize edicileri bir `weight_decay` argümanı kabul eder ve her güncelleme öncesinde her değişkeni $1 - \eta \cdot$ `weight_decay` ile çarpar. `exclude_from_weight_decay` çağırmak ek girdiyi küçültmeden muaf tutar.

<!--en:a2ebde8c-->
`optax.sgd` doğrudan ağırlık sönümü içermese de Optax gradyan dönüşümlerini zincirleyerek optimize ediciler oluşturur. Burada `add_decayed_weights` her parametrenin `wd` katını kendi gradyanına ekler, `masked` ise bu dönüşümü bir koşulu sağlayan parametrelere, yani birden çok boyutu olan dizilere (ek girdi vektörü hariç ağırlık matrisine) kısıtlar.

<!--en:e2aa15a0-->
`train_scratch(lambd, data)` çalıştırmasıyla bire bir eşleşmek için her iki hiperparametreyi de yeniden ölçeklemeliyiz. Yerleşik karesel hata kaybı bizim $\frac{1}{2}$ çarpanımızı dışarıda bıraktığından, tıpkı :numref:`sec_linear_concise` içinde olduğu gibi öğrenme oranını 0.025 değerine yarılıyoruz. Ancak $\lambda\mathbf{w}$ çürüme terimi kayıp gradyanıyla çarpılmak yerine doğrudan optimize edicinin içine enjekte edilir. Bu nedenle öğrenme oranı yarıya indirildiğinde her adımın bire bir aynı $1 - 0.025 \cdot \frac{2}{3} = 1 - \frac{1}{60}$ daralma çarpanını koruması için optimize edicinin ağırlık sönümü $2\lambda = \frac{2}{3}$ değerine iki katına çıkarılmalıdır.

<!--en:f3701270-->
Ortaya çıkan ağırlık normu (yaklaşık 1.2), $\lambda = \frac{1}{3}$ değerindeki sıfırdan çalıştırmamızı yeniden üretir ve çerçevenin ortalama karesel hatasındaki 2 çarpanını hesaba kattığımızda doğrulama kaybı da (sıfırdan değerin yaklaşık iki katı olarak) uyuşur. Çürüme kayıp fonksiyonu yerine optimize edicinin içinde yaşadığından çizilen eğitim eğrisinin artık cezalı kayıp yerine yalın ortalama karesel hatayı izlediğine dikkat edin.

<!--en:7ef42fab-->
Günlük uygulamada ağırlık sönümünü etkinleştirmek bu tek optimize edici hiperparametresini geçirmek kadar basittir. Yapay kıyaslamaların dışında $\sigma$ gürültü düzeyini veya $\tau$ önsel ölçeğini önceden nadiren biliriz; bu nedenle $\lambda$ tipik olarak aday çalıştırmalar boyunca doğrulama verisi üzerinde ayarlanır. Norm tabanlı öykümüzün, ağırlıkları bizzat fonksiyonun eğimleri olan doğrusal modellere doğrudan uygulandığını unutmayın. Doğrusal olmayan fonksiyonlarda karmaşıklığı titizlikle ölçmek daha inceliklidir: doğuran çekirdek Hilbert uzayları (RKHS) gibi çerçeveler norm cezalarını doğrusal olmayan fonksiyonlara genişletir, ancak klasik çekirdek yöntemleri devasa veri kümelerine zayıf ölçeklenir. Yine de sinir ağı katmanlarının ağırlıklarına ağırlık sönümü uygulamak çağdaş derin öğrenmedeki en güvenilir düzenlileştiricilerden biri olmayı sürdürür.

<!--en:30ac03ff-->
## Özet

<!--en:142c3a5e-->
$b$ ek girdisini cezasız bırakırken eğitim amaç fonksiyonuna karesel bir $\ell_2$ cezası $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ eklemek, yüksek boyutlu modellerin neredeyse eşdoğrusal öznitelik bileşimleri boyunca gürültüyü büyütmesini önler. Mini yığınlı SGD içinde bu ceza her gradyan adımından önce $\mathbf{w}$ vektörünü $(1 - \eta\lambda)$ ile çarpar (*ağırlık sönümü* adı buradan gelir) ve $\lambda = \sigma^2/(n\tau^2)$ ile eşyönlü bir $w_j \sim \mathcal{N}(0, \tau^2)$ Gauss önseli altında maksimum sonsal tahminine karşılık gelir. $\ell_1$ cezasının keskin köşeleri ağırlıkları tam sıfıra sürüklerken, pürüzsüz $\ell_2$ cezası $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ matrisinin öztabanında yönlü bir süzgeç görevi görür: her en küçük kareler bileşenini $\mu_j/(\mu_j + \lambda)$ ile çarpmak verinin iyi belirlediği doğrultuları ($\mu_j \gg \lambda$) korur, gürültülü doğrultuları ($\mu_j \ll \lambda$) güçlü biçimde sönümler ve gözlenmeyen sıfır uzayı doğrultularını ($\mu_j = 0$) sıfırlar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:f004ea9f-->
1. **$\ell_1$ güncellemesi.** $\frac{\lambda}{2}\|\mathbf{w}\|^2$ cezasını $\lambda \sum_j |w_j|$ ile değiştirin.
    1. $|w_j|$ türevi yerine :exref:`ex_linear-regression-laplace-noise` alıştırmasındaki $\operatorname{sign}(w_j)$ altgradyanını kullanarak $\mathbf{w}$ için mini yığınlı SGD güncellemesini türetin.
    1. Bu güncellemenin bir adımında tek başına cezanın $w_j$ üzerinde yaptığı değişikliği bir kez büyük ve bir kez küçük $|w_j|$ için :eqref:`eq_wd-update` ile verilen güncellemede yaptığı değişiklikle karşılaştırın.
    1. İlk şıktaki güncelleme $w_j$ koordinatını neredeyse hiçbir zaman tam sıfıra ayarlamaz. Onu $L$ üzerinde bir gradyan adımı ve ardından gelen ceza adımı olarak ikiye ayırın ve ceza adımını $w_j$ işaretini değiştireceği her durumda $w_j$ değerini sıfıra ayarlayacak biçimde değiştirin. Sonucu Lasso'nun gerçekleştirdiği öznitelik seçimiyle ilişkilendirin. Değiştirilmiş bu adım $\ell_1$ normunun yakınsal adımı olan *yumuşak eşiklemedir* (:numref:`subsec_mdl-proximal-operators`).

<!--en:45bb8ce5-->
1. **Küçültme ve ceza karşılaştırması.** Ağırlık sönümü gradyan adımından önce ağırlıkları küçülterek ya da $L$ kaybına $\frac{\lambda}{2}\|\mathbf{w}\|^2$ ekleyerek uygulanabilir.
    1. $\mathbf{w} \leftarrow (1-\eta\lambda)\mathbf{w} - \eta\nabla L$ güncellemesinin cezalı $L + \frac{\lambda}{2}\|\mathbf{w}\|^2$ kaybı üzerindeki bir gradyan adımıyla özdeş olduğunu gösterin.
    1. Adımdan önce gradyanın koordinat bazında sabit $a_j > 0$ katsayılarıyla yeniden ölçeklendiğini varsayın. Önce küçültüp sonra adım atmak aşağıdaki ilk güncellemeyi, cezalı gradyan üzerinde adım atmak ise ikincisini verir:

       $$w_j \leftarrow (1-\eta\lambda)\, w_j - \eta a_j \,\partial_{w_j} L
       \qquad \textrm{and} \qquad
       w_j \leftarrow w_j - \eta a_j \left(\partial_{w_j} L + \lambda w_j\right).$$

       İkisinin hangi $a_j$ değerleri için çakıştığını ve $\partial_{w_j} L = 0$ olan bir adımda ikinci güncellemenin $w_j$ ağırlığını hangi çarpanla küçülttüğünü belirleyin. Derin öğrenmede kullanılan pek çok optimize edici gradyanı bu biçimde yeniden ölçekler. İki güncellemeden hangisi $\lambda$ parametresini her ağırlık için aynı olan bir çürüme hızı olarak korur?

    *Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Problem 9.5 kaynağından uyarlanmıştır.*
   :exlabel:`ex_weight-decay-shrinkage-vs-penalty`

<!--en:790c804a-->
1. [code] **Genişletilmiş en küçük kareler olarak ridge regresyonu.** Ek girdinin düşmesi için 300 eğitim girdisini ve etiketini merkezleyin ve $\lambda = \frac{1}{3}$ için ridge tahmin edicisini iki yolla hesaplayın.
    1. Örneğin `np.linalg.solve` kullanarak :eqref:`eq_wd-ridge-normal` ile verilen doğrusal sistemi doğrudan çözün.
    1. $\mathbf{y}$ etiketlerinin ardına $d$ adet sıfır ekleyerek $\sqrt{n\lambda}\,\mathbf{I}$ üzerine dizilmiş $\mathbf{X}$ matrisi üzerinde `lstsq` ile sıradan en küçük kareler çalıştırın.

    İkisinin yuvarlama hataları payı içinde uyuştuğunu doğrulayın ve nedenini açıklayın. Ardından sonucun normunu `train_scratch(lambd, data)` çağrısının döndürdüğü normla karşılaştırın ve olası farkı açıklayabilecek iki yordam arasındaki ayrılıkları belirtin.

    *Hastie, Tibshirani ve Friedman, [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), Alıştırma 3.12 kaynağından uyarlanmıştır.*
   :exlabel:`ex_weight-decay-augmented-least-squares`

<!--en:293e151d-->
1. [code] **$\lambda$ taraması.** `data` üzerinde $\lambda \in \{0.01, 0.1, 0.3, 1, 3, 10, 30\}$ değerleri için `WeightDecayScratch` modelini eğitin.
    1. `train_scratch(0, data)` değerlerini yatay doğrular olarak ekleyerek son doğrulama kaybını ve $\mathbf{w}$ normunu logaritmik bir eksende $\lambda$ değerine karşı çizin ve en küçük doğrulama kaybını veren $\lambda$ değerini bildirin.
    1. :numref:`subsec_wd-shrinkage` içindeki özdeğerlerden aynı değerler için $\textrm{df}(\lambda)$ büyüklüğünü hesaplayın ve doğrulama kaybını $\textrm{df}(\lambda)$ değerine karşı çizin. Eğrinin şeklini :numref:`fig_capacity_vs_error` ile karşılaştırın.
    1. Önselin önerdiği $\lambda = \frac{1}{3}$ değeri taramanın en iyi değerine yakın mıdır? $\sigma = 0.5$ ve $\sigma = 2$ gürültüsüyle veri üretin, her biri için önselin $\lambda$ değerini yeniden hesaplayın ve bir taramanın en iyi değerini izleyip izlemediğini kontrol edin.

<!--en:3fb0d4b3-->
1. [code] **Erken durdurma ve çürüme karşılaştırması.** Bu bölümdeki cezasız çalıştırma iki veya üç dönem sonra $\lambda = \frac{1}{3}$ çalıştırmasının sonlandığı düzey kadar düşük olan en küçük doğrulama kaybına ulaşır.
    1. Sıfıra yakın ağırlıklardan başlayarak cezasız kayıp üzerindeki gradyan inişi, $\mathbf{v}_j$ boyunca koordinat ile onun en küçük kareler değeri arasındaki farkı adım başına $1 - \eta\mu_j$ ile çarpar; dolayısıyla $t$ adım sonra o koordinatın $1 - (1 - \eta\mu_j)^t$ kesrini biriktirmiş olur. Bu çarpanı :numref:`subsec_wd-shrinkage` içindeki özdeğerler için $\eta = 0.05$ değerinde 15 adımlık bir, iki ve elli döneme eşit $t$ değerleriyle, $\lambda = \frac{1}{3}$ noktasındaki $\mu_j/(\mu_j + \lambda)$ sırt çarpanının yanında $\mu_j$ özdeğerine karşı çizin. Hangi $t$ ridge regresyonuna en çok yaklaşır?
    1. `WeightDecayScratch` modelini $\lambda = 0$ ile iki dönem eğitin ve hatasını :numref:`subsec_wd-shrinkage` içinde yapıldığı gibi özvektörler boyunca ayırın. Zayıf belirlenmiş $k$ doğrultudaki ve geri kalanındaki karesel hatayı orada $\lambda = 0$ ve $\lambda = \frac{1}{3}$ için 50 dönemde yazdırılan değerlerle karşılaştırın.
    1. Cezasız çalıştırmayı $\eta = 0.01$ ve $\eta = 0.1$ değerlerinde yineleyin ve en iyi dönemi `trainer.history` içinden okuyun. Nasıl kaydığını açıklayın ve erken durdurmanın uygulamada cezanın gerektirmediği neyi gerektirdiğini belirtin.
   :exlabel:`ex_weight-decay-early-stopping`

<!--en:0f14076e-->
1. [code] **Örnekten çok ağırlık.** ● 5 örnekli mini yığınlar halinde 200 öznitelikli ve yalnızca 20 eğitim örnekli, gerçek ağırlıkları $0.01$, ek girdisi $0.05$ ve gürültüsü $\sigma = 0.01$ olan veri üretin.
    1. 20 eğitim girdisi için $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ matrisinin özdeğerlerini hesaplayın. Kaç tanesi sıfırdır ve gradyan inişi bunların özvektörleri boyunca ağırlıkları neden hiçbir zaman değiştirmez?
    1. 0.01 öğrenme oranında 30 dönem boyunca $\lambda = 0$ ve $\lambda = 3$ ile bir kez `WeightDecayScratch` rastgele ilklemesinden, bir kez de $\mathbf{w} = \mathbf{0}$ noktasından (`sigma=0` geçirerek) eğitim yapın. Çalıştırmadan önce belirlenmeyen doğrultulardaki başlangıç ağırlıklarının normundan dört doğrulama kaybını tahmin edin; ardından karşılaştırın.
    1. Dört kaybın tamamını her yerde $b^*$ tahmin eden bir modelin kaybıyla karşılaştırın. Ağırlık sönümü burada neyi başardı ve hiçbir $\lambda$ değerinin başaramayacağı şey neydi?
   :exlabel:`ex_weight-decay-more-weights`

<!--en:844ede37-->
[Tartışmalar](https://d2l.discourse.group/t/98)

<!--en:caa16659-->
[Tartışmalar](https://d2l.discourse.group/t/99)

<!--en:564dca37-->
[Tartışmalar](https://d2l.discourse.group/t/236)

<!--en:6b4232f4-->
[Tartışmalar](https://d2l.discourse.group/t/17979)

<!--en:c0d49fbb-->
Ağırlık sönümü ve spektral düzenlileştirme<br>
**ℓ₂ ridge cezası · çarpımsal çürüme · ℓ₁ Lasso seyrekliği · Gauss MAP önseli · özspektrum küçültmesi**

<!--en:4119b181-->
::: {.slide title="Öznitelik Seçimi Eşdoğrusal Özniteliklerde Neden Başarısız Olur?"}

<!--en:9cc4c16d-->
[Motivasyon: İki Termometre Patolojisi]{.kicker}

<!--en:35b2b139-->
- **Model A ($\mathbf{w} = (1, 1)^\top$):** $\|\mathbf{w}\|_2^2 = 2$ ile $x_1 \approx x_2$ iki algılayıcının ortalamasını alır ve algılayıcı gürültü varyansını yarıya indirir.

<!--en:3f744e10-->
- **Model B ($\mathbf{w} = (501, -499)^\top$):** $\|\mathbf{w}\|_2^2 = 500{,}002$ normuna sahiptir; $x_1 - x_2$ içindeki küçücük gürültüye uyum sağlar ve $2^\circ$ algılayıcı kaymasını $+1{,}000$ büyütür.

<!--en:a66da479-->
- **Sürekli kapasite denetimi:** $\|\mathbf{w}\|_2^2$ normunu cezalandırmak zayıf belirlenmiş doğrultuları sürekli sönümlerken tüm $d$ özniteliği korur.

<!--en:2cf057f6-->
::: {.slide title="ℓ₂ Cezalı Amaç Fonksiyonu: Ridge Regresyonu"}

<!--en:f724b79a-->
[Cezalı Görgül Risk]{.kicker}

<!--en:a2293c59-->
- **Lipschitz duyarlılık sınırı:** $\|\mathbf{w}\|_2$ normunu sınırlamak $|\mathbf{w}^\top(\mathbf{x} - \mathbf{x}')| \leq \|\mathbf{w}\|_2\|\mathbf{x} - \mathbf{x}'\|_2$ değişimini sınırlar.

<!--en:95ba93f3-->
- **Cezasız ek girdi ve standartlaştırılmış öznitelikler:** $b$ kesim noktası yalnızca taban çıktı birimini kaydırır ve cezasız bırakılır; öznitelikler birim varyansa standartlaştırılmalıdır.

<!--en:a5866a01-->
::: {.slide title="ℓ₂ Düzenlileştirmesine Neden “Ağırlık Sönümü” Denir?"}

<!--en:e991f98c-->
[Adım Başına Çarpımsal Küçültme]{.kicker}

<!--en:6503debe-->
- **Çarpımsal daralma:** $-\eta\nabla_{\mathbf{w}} L_{\mathcal{B}}$ veri gradyanı adımını uygulamadan önce her güncelleme $\mathbf{w}$ vektörünü $(1 - \eta\lambda) < 1$ çarpanıyla $\mathbf{0}$ yönünde küçültür.

<!--en:8ea25100-->
- **Pekiştirilmeyen doğrultuların geometrik çürümesi:** $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \mathbf{0}$ olan yerlerde ağırlıklar $(1 - \eta\lambda)^t$ hızıyla üstel olarak çürür.

<!--en:49101ecf-->
::: {.slide title="Kısıt Geometrisi: ℓ₂ Ridge Regresyonu ve ℓ₁ Lasso Seyrekliği"}

<!--en:d00aec2a-->
[Lasso Koordinatları Sıfırlarken Ridge Regresyonu Neden Tutar?]{.kicker}

<!--en:fd70f1b9-->
Lagrange ikiliği uyarınca $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|_p^p$ ifadesini en aza indirmek, $\|\mathbf{w}\|_p \leq r$ norm küresi içinde $L(\mathbf{w})$ kaybını en aza indirmeye eşdeğerdir:

<!--en:e83f8235-->
- **$\ell_2$ ridge regresyonu ($\|\mathbf{w}\|_2 \leq r$ pürüzsüz diski):** $\hat{\mathbf{w}}$ merkezli genişleyen eliptik $L(\mathbf{w})$ eşyükselti eğrileri pürüzsüz çembere eksenlerden uzakta teğet değerek tüm koordinatları sıfırdan farklı tutar ve $(2, 0)^\top$ yerine $(1, 1)^\top$ çözümünü tercih eder.

<!--en:2a112d62-->
- **$\ell_1$ Lasso ($\|\mathbf{w}\|_1 \leq r$ keskin eşkenar dörtgeni):** $\sum_j |w_j| \leq r$ biçimindeki $\ell_1$ küresinin doğrudan koordinat eksenleri üzerinde oturan keskin köşeleri vardır; kayıp eşyükselti eğrileri çoğu zaman önce bir köşeye çarpar ve $w_2 = 0$ yaparak **seyreklik** ve öznitelik seçimi sağlar.

<!--en:01998736-->
::: {.slide title="Bayesçi Bakış: Gauss Önseliyle MAP Tahmini"}

<!--en:93ba63e2-->
[λ Parametresinin Olasılıksal Türetimi]{.kicker}

<!--en:47ad64fc-->
- **Sıfır ortalamalı Gauss önseli $w_j \sim \mathcal{N}(0, \tau^2)$:** Sonsal yoğunluğu en üst düzeye çıkarmak $\lambda = \sigma^2 / (n\tau^2)$ ile ridge regresyonunu verir ($\sigma = 1, n = 300, \tau = 0.1$ için $1/3$).

<!--en:e504a23b-->
::: {.slide title="Yüksek Boyutlu Test Düzeneği: 200 Öznitelik, 300 Örnek"}

<!--en:e315e401-->
[Sıfırdan Deneysel Kurulum]{.kicker}

<!--en:c46e546c-->
- **Referans kıyaslamalar:** Kâhin $(\mathbf{w}^*, b^*)$ parametreleri $\frac{1}{2}\sigma^2 = 0.50$ değerine ulaşırken, sabit $\mathbf{w} = \mathbf{0}$ tahmincisi $\frac{1}{2}(\|\mathbf{w}^*\|_2^2 + \sigma^2) = 1.50$ kaybına uğrar.

<!--en:d7956d5f-->
::: {.slide title="Düzenlileştirmesiz (λ = 0) ve Önsel Çürüme (λ = 1/3)"}

<!--en:89652da5-->
[Ağırlık Sönümüyle İyileşen Aşırı Öğrenme]{.kicker}

<!--en:74f6b6bb-->
$\sigma = 1.0, n = 300, \tau = 0.1$ için Gauss önsel formülü $\lambda = \sigma^2 / (n\tau^2) = 1 / (300 \times 0.01) = \frac{1}{3}$ değerini önerir:

<!--en:75036030-->
- **Cezasız ($\lambda = 0$):** Eğitim kaybı $\sim 0.25$ düzeyine ($0.50$ gürültü tabanının çok altına) düşerken doğrulama kaybı $1.1$–$1.9$ aralığına tırmanır ve $1.50$ düzeyindeki önemsiz sabit tahminciden daha iyi sonuç vermez.

<!--en:0c756b35-->
- **Cezalı ($\lambda = 1/3$):** Doğrulama kaybı kabaca $0.75$–$1.05$ aralığında kararlılaşır ve $\|\hat{\mathbf{w}}\|_2 \approx 1.2$ küçük kalır.

<!--en:993f4194-->
::: {.slide title="Spektral Bakış: XᵀX/n Öztabanında Küçültme"}

<!--en:680c30fc-->
[Ağırlık Sönümü Neden Kör Ölçekleme Değil Yönlü Süzgeçlemedir?]{.kicker}

<!--en:ec37b8fe-->
- **Varyansa uyarlamalı süzgeçleme:** İyi belirlenmiş doğrultuları ($\mu_j \gg \lambda$) korur, gürültülü eşdoğrusal doğrultuları ($\mu_j \ll \lambda$) güçlü biçimde sönümler ve sıfır uzayı doğrultularını ($\mu_j = 0$) sıfırlar.

<!--en:665447b2-->
::: {.slide title="Yönlü Küçültme Çarpanını μ/(μ + λ) Görselleştirme"}

<!--en:343e4f78-->
[Varyansa Uyarlamalı Süzgeçleme]{.kicker}

<!--en:3c7644a3-->
- **Yarı güç eşiği ($\mu_j = \lambda$):** Görgül öznitelik varyansı $\lambda$ değerine eşit olan bir özdoğrultunun en küçük kareler katsayısı yarıya iner ($\frac{\mu_j}{\mu_j + \lambda} = \frac{1}{2}$).

<!--en:e3497bb9-->
- **Sıfır uzayı yok oluşu ($\mu_j = 0$):** Gözlenmeyen her doğrultu ($d > n$ veya tam yinelenen öznitelikler) özdeş olarak $0$ değerine ayarlanır.

<!--en:4ac8d736-->
- **İki termometre çözümü:** $x_1 \approx x_2$ için toplam doğrultusu $\mathbf{v}_+ = (1, 1)^\top/\sqrt{2}$, $\mu_+ \approx 2 \gg \lambda$ değerine sahiptir ve korunur; fark doğrultusu $\mathbf{v}_- = (1, -1)^\top/\sqrt{2}$ ise $\mu_- \approx 10^{-6} \ll \lambda$ değerindedir, sıfırlanır ve $\hat{w}_1 \approx \hat{w}_2 \approx 1$ olmasını zorlar.

<!--en:510ac963-->
::: {.slide title="200 Özniteliğimiz Üzerinde Spektrum ve Hata Dökümü"}

<!--en:f29b11c5-->
[Hatanın Yaşadığı Yer]{.kicker}

<!--en:6a2c0ce3-->
- **Seçici gürültü temizliği:** Kabaca $k \approx 55$ özdeğer $\lambda = 1/3$ sınırının altına düşer ($\operatorname{df} \approx 127$); $\lambda = 1/3$ değerini açmak o gürültülü doğrultulardaki karesel hatayı $2\times$–$6\times$ azaltır.

<!--en:3f1b23b9-->
::: {.slide title="Düzenlileştirmesiz SGD Neden Erken Zirve Yaptı: Erken Durdurma"}

<!--en:136eff50-->
[Gradyan İnişinin Spektral Dinamiği]{.kicker}

<!--en:726e8dea-->
- **Özdeğere bağlı hız:** $\mathbf{v}_j$ boyunca her adım $\hat{w}_{0,j}$ hedefine olan farkı $(1 - \eta\mu_j)$ ile daraltır; 1 dönem ($\eta = 0.05$ ile $15$ adım) sonunda $\mu_j = 3.2$ doğrultusu $93\%$ yakınsamışken $\mu_j = 0.04$ doğrultusu yalnızca $3\%$ yakınsamıştır.

<!--en:96c00333-->
- **Spektral süzgeç olarak erken durdurma:** $T$ adım sonra durmak $1 - (1 - \eta\mu_j)^T \approx \mu_j / (\mu_j + 1/(\eta T))$ süzgecini uygulayarak ceza terimi olmadan ridge regresyonunu taklit eder.

<!--en:d03d2765-->
::: {.slide title="Özlü Gerçekleştirim: Optimize Edici Düzeyinde Ağırlık Sönümü"}

<!--en:e9edcc83-->
[Çerçeve Parametre Grupları ve Maskeler]{.kicker}

<!--en:2b37fcbb-->
- **Ek girdiyi muaf tutma:** Optimize edici ek girdiyi cezasız bırakırken ağırlıkları çürütür.

<!--en:ca7208b3-->
::: {.slide title="Çerçeve MSE Kaybı 1/2 Çarpanını Atladığında Hiperparametre Eşleme"}

<!--en:40f83385-->
[Özlü Eğitim Doğrulaması]{.kicker}

<!--en:a7b7a9a6-->
Çerçeve MSE kaybı veri kaybındaki $\frac{1}{2}$ çarpanını atladığından veri gradyanı iki katına çıkar ($2\nabla L$); buna karşılık optimize edici düzeyindeki ağırlık sönümü kayıptan geçmeksizin doğrudan gradyana `wd` $\cdot\,\mathbf{w}$ ekler:

<!--en:357f75db-->
- **`lr` yarıya, `wd` iki katına:** Hem $-\eta \nabla L$ veri adımını hem de adım başı $(1 - \eta\lambda) = 1 - 0.05 \times \frac{1}{3} = 1 - \frac{1}{60}$ çarpımsal çürüme çarpanını korumak için `lr = 0.025` ($\eta/2$) ve `wd = 2 * lambd` ($2/3$) seçeriz.

<!--en:cc7c8950-->
- **Aynı çözüm:** Özlü çalıştırma aynı $\|\hat{\mathbf{w}}\|_2 \approx 1.2$ ağırlık normunu geri kazanır; doğrulama MSE değeri sıfırdan kaybın iki katıdır; bu da tam olarak eksik $\frac{1}{2}$ çarpanına karşılık gelir.

<!--en:7dbe50c1-->
::: {.slide title="Kavram Kontrolü: Önseller, Küçültme ve Uyarlamalı Çürüme"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:807bdf5d-->
Şu üç soruyu çözün:

<!--en:d05c6f63-->
1. **Gerçek ağırlığı küçültmenin maliyeti:** 200 öznitelikli kıyaslamamızda ($\|\mathbf{w}^*\|_2^2 = 2.0$, beklenen doğrulama kaybı $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + 0.5$), $\mathbf{w} = 0.8\,\mathbf{w}^*$ hangi doğrulama kaybına uğrar?

<!--en:6849d372-->
2. **$\lambda = \mu_j$ noktasında etkin parametreler:** $10$ öznitelikli bir tasarım matrisinin özdeğerleri $\mu = 2.0$ ($5\times$), $0.5$ ($3\times$) ve $0$ ($2\times$) olarak veriliyor. $\lambda = 0.5$ değerinde $\operatorname{df}(\lambda)$ kaçtır?

<!--en:545920f3-->
3. **Ayrık ağırlık sönümü (AdamW ve $\ell_2$ cezası):** Uyarlamalı bir optimize edici her koordinatın gradyanını $a_j > 0$ ile önkoşullandırıyorsa ayrık $w_j \leftarrow (1 - \eta\lambda)w_j - \eta a_j \partial_{w_j} L$ güncellemesini birleşik $w_j \leftarrow w_j - \eta a_j (\partial_{w_j} L + \lambda w_j)$ güncellemesiyle karşılaştırın. Hangisi $a_j$ değerinden bağımsız olarak tüm ağırlıkları aynı hızda çürütür?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:297edb21-->
1. $\mathbf{w}^*$ vektörünü $20\%$ küçültmek $\frac{1}{2}\|(0.8 - 1)\mathbf{w}^*\|_2^2 + 0.5 = \frac{1}{2}(0.04)(2.0) + 0.5 = 0.54$ verir: bu değer $0.50$ kâhin tabanının yalnızca $0.04$ üzerindedir, oysa düzenlileştirmesiz gürültü uydurmanın maliyeti $> 0.70$ olmuştu.

<!--en:9e6a6bf3-->
2. $\operatorname{df}(0.5) = 5 \cdot \frac{2.0}{2.0 + 0.5} + 3 \cdot \frac{0.5}{0.5 + 0.5} + 2 \cdot \frac{0}{0 + 0.5} = 5(0.8) + 3(0.5) + 0 = 5.5$ etkin parametre ($10$ üzerinden).

<!--en:300dc7f0-->
3. **Ayrık güncelleme** (`AdamW`) her ağırlığı birörnek $(1 - \eta\lambda)$ çarpanıyla küçültür; birleşik güncelleme ise $j$ koordinatını $(1 - \eta a_j \lambda)$ ile küçülterek geçmiş gradyanları büyük olan koordinatları ($a_j \ll 1$) gereğinden az çürütür.

<!--en:ba43a2dd-->
::: {.slide title="Özet ve Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:5a8c4df5-->
| Ağırlık sönümü bakışı | Matematiksel formülasyon | Temel içgörü / mekanizma |

<!--en:9a18c861-->
| **Cezalı optimizasyon** | $\min_{\mathbf{w}, b} L(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ | Lipschitz eğimini $\|\mathbf{w}\|_2$ sınırlar; $b$ ek girdisi cezalandırılmaz; öznitelikler standartlaştırılmalıdır |

<!--en:d74fc69a-->
| **SGD çarpımsal adımı** | $\mathbf{w} \leftarrow (1 - \eta\lambda)\mathbf{w} - \eta \nabla_{\mathbf{w}} L_{\mathcal{B}}$ | Veri gradyanını uygulamadan önce her adımda $\mathbf{w}$ vektörünü $1 - \eta\lambda$ çarpanıyla $\mathbf{0}$ yönünde küçültür |

<!--en:00b36fae-->
| **Kısıt geometrisi ($\ell_2$ ve $\ell_1$)** | Pürüzsüz küre $\|\mathbf{w}\|_2 \leq r$ ve eşkenar dörtgen $\|\mathbf{w}\|_1 \leq r$ | $\ell_2$ ridge regresyonu ilintili öznitelikler arasında ağırlığı paylaşır $(1,1)$; $\ell_1$ Lasso eksen köşelerine çarparak seyreklik oluşturur |

<!--en:68a148ea-->
| **Bayesçi MAP önseli** | $w_j \sim \mathcal{N}(0, \tau^2),\, \epsilon \sim \mathcal{N}(0, \sigma^2) \Rightarrow \lambda = \frac{\sigma^2}{n\tau^2}$ | En iyi ceza $\sigma^2/\tau^2$ gürültü-sinyal oranıyla ölçeklenir ve $1/n$ hızıyla azalır |

<!--en:158b27bf-->
| **Spektral küçültme** | $\mathbf{v}_j^\top\hat{\mathbf{w}}_\lambda = \frac{\mu_j}{\mu_j + \lambda}(\mathbf{v}_j^\top\hat{\mathbf{w}}_0)$, $\operatorname{df}(\lambda) = \sum_j \frac{\mu_j}{\mu_j+\lambda}$ | İyi belirlenmiş doğrultuları ($\mu_j \gg \lambda$) korur ve kötü koşullu gürültüyü ($\mu_j \ll \lambda$) bastırır |
