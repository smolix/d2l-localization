<!--en:bf55a7a0-->
# Doğrusal Regresyonun Sıfırdan Gerçekleştirimi

<!--en:6c096796-->
Artık doğrusal regresyon kuramına (:numref:`sec_linear_regression`) ve bilinen gerçek parametrelere sahip yapay bir veri kümesine (:numref:`sec_synthetic-regression-data`) sahip olduğumuza göre her ikisini de koda dökmeye hazırız. Bu bölümde yalnızca temel tensör aritmetiğine ve otomatik türev almaya dayanarak eğitim işlem hattının her bileşenini (parametre ilkleme, doğrusal ileri geçiş, karesel kayıp, otomatik türev alma, mini yığın yineleyicisi ve SGD güncelleme döngüsü) sıfırdan kuruyoruz. Her adımı elle yazmak gizli düzenekleri aradan çıkarır; böylece gradyanların nasıl aktığını ve öğrenme oranı gibi hiperparametrelerin yakınsamayı nasıl biçimlendirdiğini görebiliriz. Hareketli her parça netleştikten sonra :numref:`sec_oo-design` bu bileşenleri yeniden kullanılabilir sınıflar (`Module`, `DataModule` ve `Trainer`) altında düzenler, :numref:`sec_linear_concise` ise çerçeve katmanlarını, yerleşik kayıp fonksiyonlarını ve optimize edicileri kullanarak aynı modeli birkaç satırda yeniden ifade eder.

<!--en:1396cf9a-->
## Model, Kayıp ve Gradyan

<!--en:ddf0cb95-->
Gerçek parametreleri $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$ ve gürültüsü $\sigma = 0.01$ olan $2{,}000$ yapay örnek ($1{,}000$ eğitim ve $1{,}000$ doğrulama için) üreterek başlayalım:

<!--en:4eeafb8a-->
### Parametreler

<!--en:0c91ca15-->
Modelimizin bir ağırlık vektörü $\mathbf{w} \in \mathbb{R}^2$ ve skaler bir ek girdisi $b \in \mathbb{R}$ vardır. Ağırlıkları $\mathcal{N}(0, 0.01^2)$ dağılımından küçük rastgele çekilişlerle ilkliyor ve ek girdiyi $0$ olarak ayarlıyoruz (doğrusal regresyonda tümüyle sıfırdan başlamak da aynı ölçüde işe yarar, bkz. :exref:`ex_linear-regression-scratch-initialization` alıştırması; ancak :numref:`chap_perceptrons` içinde gizli katmanları üst üste dizdiğimizde bakışımı rastgele ağırlıklarla kırmak vazgeçilmez hale gelir).

<!--en:18f3ed98-->
PyTorch otomatik türev motorunun bu tensörleri içeren her işlemi kaydetmesi için her iki tensörde de `requires_grad=True` ayarını yapıyoruz.

<!--en:b9d0e3cc-->
Gradyan arabellekleri ayırmak ve MXNet'e `autograd.record()` içindeki işlemleri izlemesini bildirmek için her iki parametrede `attach_grad()` çağırıyoruz.

<!--en:e4c67612-->
Her iki tensörü de TensorFlow içindeki `GradientTape` yapısının otomatik olarak izlediği `tf.Variable` ile sarmalıyoruz.

<!--en:4e829160-->
JAX dizileri değişmez değerlerdir; `jax.grad` diziler üzerindeki bayrakları değiştirmeden saf fonksiyonların doğrudan argümanlarına göre türevini alır.

<!--en:9a7f0043-->
### İleri Geçiş

<!--en:ac1c3252-->
Bir mini yığın tasarım matrisi $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$, parametreler $\mathbf{w} \in \mathbb{R}^{d \times 1}$ ve skaler ek girdi $b$ verildiğinde doğrusal tahmin $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, tek bir matris-vektör çarpımı artı yayınlamalı bir toplama işlemidir:

<!--en:762f27d1-->
### Kayıp

<!--en:348530b5-->
Ardından ortalama karesel hatayı $L(\mathbf{w}, b) = \frac{1}{2|\mathcal{B}|}\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$ gerçekleştiriyoruz. `y_hat` ile eşleşmesi için `y` tensörünü `(-1, 1)` biçiminde bir sütun vektörüne yeniden şekillendiriyoruz: tensörlerden biri `(n, 1)` ve diğeri `(n,)` şekline sahip olsaydı bunları birbirinden çıkarmak sessizce tüm ikili farklardan oluşan `(n, n)` boyutlu bir matrise yayınlanırdı. Bu hatayı sinsi kılan şey eğitimin çökmeyip çalışmaya devam etmesidir. Tüm $n^2$ karesel farkın ortalaması her tahmin ortalama etikete eşit olduğunda en küçük değerini alır; dolayısıyla SGD, $\mathbf{w}$ vektörünü $\mathbf{0}$ noktasına ve $b$ değerini $\bar{y}$ ortalamasına sürükler ve kayıp verimiz için etiket varyansının yarısı olan $\frac{1}{2}(2^2 + 3.4^2) \approx 7.8$ düzeyine pürüzsüzce düşer. Düşen bir kayıp eğrisi bu nedenle kodun doğru olduğuna dair zayıf bir kanıttır. Bu bölümün ilerleyen kısmında kaybı ulaşması gereken değere, parametreleri de gerçek değerlere karşı sınayacağız.

<!--en:699278a4-->
### Gradyan

<!--en:7ced92d2-->
Otomatik türev almanın dizginleri devralmasına izin vermeden önce, 32 örnekten oluşan tek bir mini yığın üzerinde otomatik türev almanın :numref:`subsec_linear-regression-minibatch-sgd` içinde elle türettiğimiz formüllerle aynı gradyanları ürettiğini doğrulayalım:

<!--en:a0c1cb57-->
İlk 32 eğitim örneğini `(Xb, yb)` olarak dilimleyelim ve analitik gradyanları otomatik türev almayla karşılaştıralım:

<!--en:be03f928-->
Eleman bazındaki en büyük uyuşmazlık sıfırdır (veya en fazla `float32` yuvarlama hassasiyeti olan $\sim 10^{-7}$ mertebesindedir); bu da otomatik türevin beklediğimiz mini yığın gradyanını hesapladığını doğrular. Bundan sonrasında ileri geçişimizin ve kaybımızın türevini çerçeveye otomatik olarak aldırıyoruz.

<!--en:d5d9a066-->
## Sıfırdan Eğitim

<!--en:0a21023b-->
### Güncelleme

<!--en:03d148cf-->
Her adımda parametreleri gradyanlarının tersi yönünde $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta\,(\nabla_{\mathbf{w}} L, \nabla_b L)$ kuralıyla güncellerken bizzat parametre güncellemesinin hesaplama çizgesine kaydedilmemesine özen gösteriyoruz.

<!--en:5573628b-->
### Mini Yığınlar

<!--en:6b6d15f0-->
Veri kümesini $|\mathcal{B}|$ büyüklüğünde rastgele mini yığınlar halinde taramak için `minibatches` üretecimiz her dönemin başında $0, \ldots, n - 1$ indekslerinin taze bir rastgele permütasyonunu çeker ve `batch_size` büyüklüğünde ardışık dilimler üretir (:exref:`ex_linear-regression-scratch-why-reshuffle` alıştırması):

<!--en:d3378927-->
$1{,}000$ eğitim örneği ve `batch_size=32` ile bir dönem $\lceil 1000 / 32 \rceil = 32$ mini yığın üretir: $32$ örnekten oluşan $31$ tam yığın artı $8$ örnekli bir kalan yığını. Üreteç üzerindeki bir geçişi inceleyelim ve yanlışlıkla *aynı* üreteç üzerinde ikinci kez döngü kurarsak ne olacağını görelim.

<!--en:99101c97-->
Üretilen her `(Xb, yb)` çifti `(32, 2)` ve `(32, 1)` şekillerine sahiptir. İlk geçiş (bir *dönem*) beklendiği gibi tüm $32$ mini yığını üretirken ikinci geçiş sıfır yığın üretir. Bir Python üreteci tek kullanımlıktır ve tüketildikten sonra sessizce tükenir; eğitim döngümüzün her dönemin başında `minibatches(...)` çağrısını yeniden yapmasının nedeni budur.

<!--en:b53114de-->
### Eğitim Döngüsü

<!--en:002ca26c-->
Şimdi `train(lr, num_epochs, batch_size)` içinde eksiksiz eğitim döngüsünü birleştiriyoruz. Her dönemde `minibatches(X, y, batch_size)` üzerinde döngü kuruyor, mini yığın kaybını hesaplıyor, `w` ve `b` parametrelerine göre türevini alıyor ve SGD adımını uyguluyoruz:

<!--en:ce25bb1f-->
PyTorch yeni bir gradyanı saklanan gradyanın üzerine yazmak yerine ona eklediğinden (:numref:`sec_autograd`), döngü her gradyanı sıfırlayarak sona erer.

<!--en:23eb57f1-->
Çekirdek eğitim döngüsünün yalnızca bir düzine kod satırından oluştuğuna ve aynı dört adımın (:numref:`fig_linreg_sgd_cycle` içinde çizilen ileri geçiş $\rightarrow$ kayıp $\rightarrow$ geri geçiş $\rightarrow$ parametre güncellemesi) bu kitabın geri kalanındaki her derin ağı eğittiğine dikkat edin.

<!--en:eea94d0a-->
![Mini yığınlı SGD'nin bir adımı. İleri geçiş bir mini yığın için tahminleri hesaplar, kayıp bunları tek bir sayıya indirger, geri geçiş bu sayının parametrelere göre türevini alır ve güncelleme parametreleri gradyanın tersi yönünde hareket ettirir. Ardından döngü bir sonraki mini yığınla yinelenir.](../img/mdl-linreg-sgd-cycle.svg)

<!--en:c9217201-->
## Gerçekleştirimi Kontrol Etme

<!--en:c974d439-->
### Beklenen Kayıp

<!--en:8504ecd2-->
Eğitim başarılı olduğunda kayıp ne kadar küçülmelidir? Gerçek $(\mathbf{w}^*, b^*)$ parametrelerinde bile artıklar $\hat{y}^{(i)} - y^{(i)} = -\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$ Gauss gürültüsüne eşittir; dolayısıyla beklenen kayıp *indirgenemez gürültü tabanıdır*:

<!--en:bac96f95-->
Başlangıçta ($\mathbf{w} \approx \mathbf{0}, b = 0$) ise artık $-y = -(\mathbf{x}^\top\mathbf{w}^* + b^* + \epsilon)$ olur; bunun ortalaması $-b^* = -4.2$ ve varyansı $\|\mathbf{w}^*\|_2^2 + \sigma^2 = 2^2 + (-3.4)^2 + 0.01^2 = 15.5601$ değerindedir. Böylece beklenen başlangıç kaybı şöyledir:

<!--en:151e1dda-->
Dolayısıyla eğitim boyunca kaybın yaklaşık $16.6$ düzeyinden $0.00005$ gürültü tabanına doğru beş büyüklük mertebesi düşmesini bekleriz.

<!--en:6b0922c6-->
Aynı hesaplama kaybın ne kadar *hızlı* düşmesi gerektiğini de öngörür. Keyfi parametrelerde artık $r = \mathbf{x}^\top(\mathbf{w} - \mathbf{w}^*) + (b - b^*) - \epsilon$ biçimindedir. İki öznitelik bağımsız standart normal değişkenler olduğundan ve gürültü her ikisinden de bağımsız olduğundan, her çapraz terimin beklentisi sıfırdır ve şu bağıntı elde edilir:

<!--en:7de38882-->
Bu beklenen kaybın $(\mathbf{w}, b)$ yönündeki gradyanı doğrudan $(\mathbf{w} - \mathbf{w}^*, b - b^*)$ *parametre hatasıdır*; bu nedenle $\eta$ büyüklüğündeki bir gradyan adımı parametre hatasını $1 - \eta$ çarpanıyla, tabanın üzerindeki *fazlalık kaybı* ise $(1 - \eta)^2$ çarpanıyla küçültür. Mini yığın gradyanları beklenen gradyanla yalnızca ortalamada eşleştiğinden bu ifade kesin bir özdeşlikten ziyade yaklaşık bir yörünge verir. $\eta = 0.03$ değerinde $32$ mini yığın güncellemesinden oluşan bir dönem fazlalık kaybı yaklaşık $1 / (1 - 0.03)^{64} \approx 7$ çarpanıyla azaltmalıdır.

<!--en:cd477beb-->
### Eğitim Çalıştırması

<!--en:b042a525-->
$\eta = 0.03$ öğrenme oranı ve $|\mathcal{B}| = 32$ mini yığın büyüklüğüyle `train` fonksiyonunu 10 dönem boyunca çalıştıralım ve her dönem sonrasındaki doğrulama kaybını logaritmik ölçekte çizdirelim:

<!--en:4c17ff8c-->
Gerçekten de doğrulama kaybı düz bir doğru boyunca dalar; dönem 7 veya 8 civarında öngörülen $5 \times 10^{-5}$ tabanı yakınında düzleşmeden önce her dönemde kabaca $7\times$ düşer. İlk yedi dönem boyunca ölçülen fazlalık kaybı kapalı biçimli öngörümüzle dönem dönem karşılaştıralım.

<!--en:079d514b-->
Ölçülen ve öngörülen fazlalık kayıplar ilk dönemlerde birbirini sıkıca izler ve dönem 7'ye gelindiğinde en fazla 3 ya da 4 gibi ılımlı bir çarpanla yavaşça ayrılır. Bu hafif kaymanın nedeni nedir? İdealleştirilmiş öngörümüz örneklem kovaryans matrisinin $\mathbf{H} = \frac{1}{n}\sum_i \tilde{\mathbf{x}}^{(i)}(\tilde{\mathbf{x}}^{(i)})^\top$ (bkz. :exref:`ex_linear-regression-scratch-stability` alıştırması) tam birim matrise eşit olduğunu varsaymıştı. $1{,}000$ örnekten oluşan sonlu bir örneklemde bu matrisin özdeğerleri $1$ değerinin kabaca $10\%$ komşuluğunda yer alır ve birkaç dönem boyunca bu küçük sapmalar birikerek deneysel çalıştırmanın idealleştirilmiş öngörünün biraz önüne geçmesine ya da gerisinde kalmasına yol açar. Hem sönüm hızı hem de gürültü tabanı kuramla uyuşur.

<!--en:4312a4f3-->
### Geri Kazanılan Parametreler

<!--en:f9d55cac-->
Veri kümemiz yapay olduğundan öğrenilen $(\mathbf{w}, b)$ değerlerini doğrudan gerçek $\mathbf{w}^* = (2, -3.4)^\top$ ve $b^* = 4.2$ parametreleriyle de karşılaştırabiliriz:

<!--en:6ec9bfe6-->
Hem ağırlıklar hem de ek girdi binde bir pay içinde geri kazanılır ve :numref:`sec_synthetic-regression-data` içinde en küçük kareler çözücüsüyle bulduğumuz $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ istatistiksel tahmin tabanıyla eşleşir.

<!--en:f319e23f-->
### Öğrenme Oranı

<!--en:0236cbb5-->
Öğrenme oranını kötü seçersek ne olur? Bire bir aynı 10 dönemlik döngüyü üç büyüklük mertebesine yayılan dört öğrenme oranında, $\eta \in \{0.003, 0.03, 0.3, 3\}$ kümesinde çalıştıralım ve her çalıştırmanın son doğrulama kaybını yazdıralım (:exref:`ex_linear-regression-scratch-stability` alıştırması):

<!--en:1ad5d5bb-->
Sonuçlar baştan sona kuramımızla uyuşur. $\eta = 0.003$ değerinde hata adım başına yalnızca $0.997$ oranında daralır ve on dönem sonunda kaybı $2$ ile $3$ arasında (tam $16.6 \times 0.997^{640} \approx 2.4$ yakınında) bırakır. $\eta = 0.3$ değerinde model daha ilk dönem içinde hızla gürültü tabanına iner. $\eta = 3$ değerinde ise her güncelleme ters işaretle hatayı kabaca iki katına çıkarır ve hızla `nan` değerine taşar. $2$ düzeyindeki kararlılık tavanının SGD'nin evrensel bir sabiti değil, *veri ölçeklememizin* bir özelliği olduğunu unutmayın: özniteliklerimiz birim varyansa sahip olduğu için ortaya çıkar. Bir özniteliği $s > 1$ çarpanıyla ölçeklemek o ağırlık boyunca kayıp eğriliğini $s^2$ kat artırır ve kararlı en büyük öğrenme oranını kabaca $2 / s^2$ değerine küçültür; eğitim öncesinde girdi özniteliklerini standartlaştırmamızın başlıca uygulamalı nedenlerinden biri budur (:numref:`sec_pandas`).

<!--en:d1b55dc8-->
Sırada :numref:`sec_oo-design` az önce kurduğumuz eğitim düzeneğini yeniden kullanılabilir nesne yönelimli sınıflara (`Module`, `DataModule` ve `Trainer`) paketler, :numref:`sec_linear_concise` ise elle yazdığımız tensörleri, kaybı ve güncelleyiciyi hazır çerçeve bileşenleriyle nasıl değiştireceğimizi gösterir.

<!--en:30ac03ff-->
## Özet

<!--en:b48c5d36-->
Eksiksiz bir eğitim döngüsü yalnızca dört yapıtaşı gerektirir: parametreli bir ileri geçiş $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, skaler bir kayıp $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$, ters kip otomatik türev alma ve gradyan kaydının dışında çalıştırılan bir mini yığınlı SGD güncellemesi. Tek başına düşen bir kayıp eğrisi kodun hatasız olduğunu kanıtlamadığından (sessiz bir şekil uyuşmazlığı yine de kaybı etiket varyansının yarısına doğru indirebilir), gerçekleştirimimizi yapay veriler üzerinde nicel olarak doğruluyoruz: doğrulama kaybı öngörülen dönem başı $(1 - \eta)^{64}$ hızında üstel olarak $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ gürültü tabanına sönümlenir ve öğrenilen parametreler $O(\sigma/\sqrt{n})$ payı içinde $(\mathbf{w}^*, b^*)$ ile eşleşir. Öğrenme oranları genelinde küçük adım büyüklükleri yavaşça sürünür, ılımlı adım büyüklükleri gürültü tabanına hızla ulaşır ve $2/\mu_{\max}$ sınırını aşan adım büyüklükleri ikinci dereceden çanağı aşarak ıraksar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:b8f90efc-->
1. [code] **Uçlarda ilkleme.** `init_params` ağırlıkları `sigma=0.01` standart sapmasıyla çeker. Ağırlıklar tam sıfıra ilklendiğinde ve `sigma=1000` seçildiğinde eğitimin gürültü tabanına ulaşıp ulaşmayacağını tahmin edin. 0.03 öğrenme oranında ikinci durumun kaç dönem daha fazlasına ihtiyaç duyduğunu tahmin etmek için :eqref:`eq_linreg-scratch-expected-loss` ifadesini kullanın, ardından tahmininizi kontrol edin.
   :exlabel:`ex_linear-regression-scratch-initialization`

<!--en:96f68e6e-->
2. [code] **İkinci türevler.** Mini yığın kaybının $\boldsymbol{\theta} = (\mathbf{w}, b)$ yönündeki $3 \times 3$ boyutlu Hesse matrisini elle hesaplayın ve hangi büyüklüklere bağlı olduğunu belirtin. Ardından yapay verinin sabit bir mini yığını için bir kez ilklemede ve bir kez eğitim sonrasında `torch.func.hessian` (:numref:`sec_autograd`) aracılığıyla otomatik türev almayla hesaplayın. Her iki sonucu kendi formülünüzle ve :eqref:`eq_linreg-scratch-expected-loss` ifadesinin eğriliğiyle karşılaştırın.

<!--en:dc815248-->
2. [code] **İkinci türevler.** Mini yığın kaybının $\boldsymbol{\theta} = (\mathbf{w}, b)$ yönündeki $3 \times 3$ boyutlu Hesse matrisini elle hesaplayın ve hangi büyüklüklere bağlı olduğunu belirtin. Ardından yapay verinin sabit bir mini yığını için bir kez ilklemede ve bir kez eğitim sonrasında `jax.hessian` (veya `jax.jacrev(jax.grad(...))`, :numref:`sec_autograd`) aracılığıyla otomatik türev almayla hesaplayın. Her iki sonucu kendi formülünüzle ve :eqref:`eq_linreg-scratch-expected-loss` ifadesinin eğriliğiyle karşılaştırın.

<!--en:aeb9463d-->
2. [code] **İkinci türevler.** Mini yığın kaybının $\boldsymbol{\theta} = (\mathbf{w}, b)$ yönündeki $3 \times 3$ boyutlu Hesse matrisini elle hesaplayın ve hangi büyüklüklere bağlı olduğunu belirtin. Ardından yapay verinin sabit bir mini yığını için bir kez ilklemede ve bir kez eğitim sonrasında gradyanı dıştaki bir `tf.GradientTape` içine kaydedip `jacobian` (:numref:`sec_autograd`) çağırarak otomatik türev almayla hesaplayın. Her iki sonucu kendi formülünüzle ve :eqref:`eq_linreg-scratch-expected-loss` ifadesinin eğriliğiyle karşılaştırın.

<!--en:fefd91d7-->
2. [code] **İkinci türevler.** Mini yığın kaybının $\boldsymbol{\theta} = (\mathbf{w}, b)$ yönündeki $3 \times 3$ boyutlu Hesse matrisini elle hesaplayın ve hangi büyüklüklere bağlı olduğunu belirtin. MXNet içindeki `autograd` birinci mertebeden ters kip türev almayı desteklediğinden (:numref:`sec_autograd`), yapay verinin sabit bir mini yığını için bir kez ilklemede ve bir kez eğitim sonrasında otomatik türev gradyanının merkezi farklarıyla $(\nabla L(\boldsymbol{\theta} + h\mathbf{e}_j) - \nabla L(\boldsymbol{\theta} - h\mathbf{e}_j)) / (2h)$ Hesse matrisinin üç sütununu oluşturun. Her iki sonucu kendi formülünüzle ve :eqref:`eq_linreg-scratch-expected-loss` ifadesinin eğriliğiyle karşılaştırın.

<!--en:14ab5122-->
1. [code] **Kararlılık ve mini yığın büyüklüğü.** ● Beklenen kayıp, kendi gradyanı yönündeki adımların $\eta > 2$ için ıraksadığını öngörür. Ek girdi için sonuna $1$ eklenmiş bir girdi $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$ olsun.
    1. Tam yığınlı gradyan inişinde, $\mathbf{H}$ eğitim kümesi üzerindeki $\tilde{\mathbf{x}}\tilde{\mathbf{x}}^\top$ ortalaması olmak üzere her adımın parametreler ile en küçük kareler çözümü arasındaki farkı $\mathbf{I} - \eta \mathbf{H}$ matrisiyle çarptığını gösterin. $\mathbf{H}$ matrisinin özdeğerlerini hesaplayın ve kararlı en büyük öğrenme oranını tahmin edin.
    1. Her çalıştırmaya aynı güncelleme sayısını, örneğin 320 güncellemeyi vererek 1,000, 32 ve 1 örnekli mini yığınlarla eğitim yapın. Her mini yığın büyüklüğü için seçeceğiniz bir ızgarada son eğitim kaybının $10^{-3}$ altında kaldığı en büyük öğrenme oranını bulun.
    1. Tek bir örnek üzerindeki adımın parametre hatasının $\tilde{\mathbf{x}}$ yönündeki bileşenini $1 - \eta \|\tilde{\mathbf{x}}\|^2$ ile çarptığını gösterin ve tek örnekli mini yığınlar için bulduğunuz sınırı açıklamak üzere $\mathbb{E}\|\tilde{\mathbf{x}}\|^2 = 3$ bağıntısını kullanın.
   :exlabel:`ex_linear-regression-scratch-stability`

<!--en:74705400-->
1. **Neden yeniden karıştırılır?** `minibatches` her dönemde taze bir rastgele sıralama çeker. Bunun mini yığın gradyanının hangi özelliğini koruduğunu açıklayın. Ardından etikete göre sıralama gibi sabit bir eğitim kümesi düzeni kurarak yeniden karıştırma yapılmayan mini yığınlı SGD'nin farklı davrandığı bir durum oluşturun ve $(\mathbf{w}, b)$ ikilisinin bir dönem içindeki ve dönemler arasındaki yörüngesini betimleyin.
   :exlabel:`ex_linear-regression-scratch-why-reshuffle`

<!--en:7ff3e9e9-->
1. [code] **Dayanıklı kayıplar.** ● `squared_loss` fonksiyonunu ortalama mutlak hatayla `d2l.reduce_mean(d2l.abs(y_hat - d2l.reshape(y, (-1, 1))))` değiştirin.
    1. Yapay veri üzerinde eğitim yapın; geri kazanılan parametreleri ve kayıp eğrisini karesel kaybınkilerle karşılaştırın.
    1. Eğitim etiketlerinden birini :numref:`subsec_linear-regression-loss-function` içinde kullanılan bozulma olan $y^{(5)} = 10{,}000$ değerine ayarlayın ve her iki kayıpla eğitim yapın. Her mini yığın güncellemesinden sonra $b$ değerini kaydedin, her iki çalıştırma için yinelemeye karşı çizin ve karesel kayıp eğrisinin örüntüsünü son değerini neyin belirlediğini de içerecek biçimde açıklayın.
    1. Bozulmuş veride kaybı, ikinci dereceden kısmı bu bölümdeki karesel kayıpla eşleşen Huber kaybının

        $$l_\delta(y, y') = \begin{cases}\frac{1}{2}(y-y')^2 & \textrm{ if } |y-y'| \leq \delta \\ \delta \left(|y-y'| - \frac{\delta}{2}\right) & \textrm{ otherwise,}\end{cases}$$

        mini yığın ortalamasıyla değiştirin. $\delta \in \{1, 10, 10^2, 10^3, 10^4\}$ için eğitim yapın ve öğrenilen ek girdinin üretici $b^* = 4.2$ ek girdisine olan $|\hat{b} - b^*|$ uzaklığını logaritmik eksenlerde $\delta$ değerine karşı çizin. Eğrinin şeklini $l_\delta$ fonksiyonunun $y'$ yönündeki türevinden yola çıkarak açıklayın ve sonucu :numref:`fig_linreg-loss-menu` içindeki ceza eğrileriyle ilişkilendirin.
   :exlabel:`ex_linear-regression-scratch-robust-losses`

<!--en:b47a84f9-->
[Tartışmalar](https://d2l.discourse.group/t/42)

<!--en:a5e79d23-->
[Tartışmalar](https://d2l.discourse.group/t/43)

<!--en:e66727b4-->
[Tartışmalar](https://d2l.discourse.group/t/201)

<!--en:fa843179-->
[Tartışmalar](https://d2l.discourse.group/t/17976)

<!--en:87b5f1cc-->
Doğrusal regresyonun sıfırdan gerçekleştirimi<br>
**tensör parametreleri · yayınlama korumaları · otomatik türev doğrulaması · mini yığınlı SGD döngüsü · yakınsama tabanı**

<!--en:147014b3-->
::: {.slide title="Düşen Bir Kayıp Eğrisi Neden Hiçbir Zaman Doğruluğu Kanıtlamaz?"}

<!--en:49269ae8-->
[Sistem Hata Ayıklama Tehlikesi]{.kicker}

<!--en:a3e84709-->
- **Sessiz yayınlama hatası:** `(32,)` şekilli 1B bir `y` etiket tensörünü `(32, 1)` şekilli `y_hat` tensöründen çıkarmak tüm $1{,}024$ ikili farktan oluşan `(32, 32)` boyutlu bir matrise yayınlanır.

<!--en:f92390c6-->
- **Aldatıcı kayıp eğrisi:** $32 \times 32$ ortalamasını en aza indirmek tahminleri $\bar{y}$ değerine çeker; $\mathbf{w}^* = (2, -3.4)^\top$ yerine $\mathbf{w} \to \mathbf{0}$ olurken kaybın pürüzsüzce düşmesine yol açar.

<!--en:53c48109-->
- **Çifte doğrulama:** Her zaman hem doğrulama kaybı tabanını ($\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$) hem de parametre geri kazanımını ($\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$) kontrol edin.

<!--en:8eb89377-->
::: {.slide title="Gradyan İzlemeyle Parametreleri İlkleme"}

<!--en:019b723c-->
[Sıfırdan Kurulum]{.kicker}

<!--en:5ace2010-->
- **Gradyan izleme:** Parametreler çerçevenin kaybın bunlara göre türevini alabileceği biçimde oluşturulur.

<!--en:d824ed01-->
::: {.slide title="İleri Geçiş ve Karesel Kayıpta Savunmacı Yeniden Şekillendirme"}

<!--en:ec3910ed-->
[Model ve Kayıp Yapıtaşları]{.kicker}

<!--en:9af2bf17-->
- **Savunmacı şekil hizalama:** `squared_loss` çıkarma öncesinde `d2l.reshape(y, (-1, 1))` çağırarak eleman bazında `(32, 1)` şekilli bir artık vektörünü güvence altına alır.

<!--en:05ff6b5e-->
::: {.slide title="Otomatik Türevi Analitik Gradyana Karşı Doğrulama"}

<!--en:f07244df-->
[Gradyan Kontrolü]{.kicker}

<!--en:7754519d-->
- **Tam eşleşme:** Ters kip `autograd` hesabını $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top\mathbf{r}$ ve $\partial_b L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{1}^\top\mathbf{r}$ ile karşılaştırmak `float32` makine epsilonu ($\sim 10^{-7}$) düzeyinde uyumu teyit eder.

<!--en:4ab5cc17-->
::: {.slide title="Her Dönemde Yeniden Karıştırma SGD İçin Neden Vazgeçilmezdir?"}

<!--en:695c58aa-->
[Stokastik Örnekleme Değişmezi]{.kicker}

<!--en:35b439d3-->
- **Yansızlık rastgele örnekleme gerektirir:** Birörnek örneklenmiş bir mini yığın $\mathbb{E}[\nabla L_{\mathcal{B}}] = \nabla L$ koşulunu sağlar ve $\bar{y}_{\mathcal{B}} \approx 4.2 \pm 0.7$ yığın ortalamasıyla $b$ parametresini kararlı biçimde $b^* = 4.2$ yönünde yukarı taşır.

<!--en:4a84ee4c-->
- **Sıralı verinin patolojisi:** Örnekler etikete göre sıralıysa 1. yığın en negatif 32 etiketi tutar ($\bar{y}_{\mathcal{B}} \approx -4.6$), $b$ değerini $4.2$ hedefinden *uzağa* aşağı iter ve parametrelerin her dönemde şiddetle döngüye girmesine yol açar.

<!--en:a158ab12-->
::: {.slide title="Mini Yığın Üreteci ve Tek Geçişte Tükenme"}

<!--en:85923e2b-->
[Veri Yineleme Tuzağı]{.kicker}

<!--en:5f2da984-->
- **Tek kullanımlık üreteç tükenmesi:** Bir Python üreteç nesnesi tek geçişten sonra biter ve ikinci bir `for` döngüsünde $0$ yığın üretir; `minibatches(...)` fonksiyonunu her dönemin içinde yeniden çağırın.

<!--en:ef71ecd5-->
::: {.slide title="Dört Adımlı Güncelleme ve Bir Düzine Satırlık Eğitim Döngüsü"}

<!--en:d811697c-->
[Eksiksiz Sıfırdan Döngü]{.kicker}

<!--en:e2ea1656-->
- **Otomatik türev koruması:** Parametre güncellemesi gradyan kaydının dışında çalışır ve her adım yalnızca geçerli mini yığının gradyanını kullanır.

<!--en:55e6850d-->
::: {.slide title="Kod Çalıştırmadan Önce Yakınsama Hızını Öngörme"}

<!--en:2139f508-->
[Kayıp Eğrisinin Nicel Kuramı]{.kicker}

<!--en:6764b800-->
- **Başlangıç fazlalık kaybı:** $(\mathbf{0}, 0)$ yakınından başlandığında başlangıç kaybı $\frac{1}{2}(2^2 + (-3.4)^2 + 4.2^2) \approx 16.6$ olur; bu değer $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ tabanının $5$ büyüklük mertebesinden fazla üzerindedir.

<!--en:ea4970a5-->
- **Dönem başına daralma ($\eta = 0.03$ ile $32$ adım):** Her adım parametre hatasını $(1 - \eta) = 0.97$ ile ve fazlalık kaybı $0.97^2$ ile çarpar; dolayısıyla bir dönem fazlalık kaybı $0.97^{64} \approx 1/7$ oranında küçültür (**dönem başına $7\times$**).

<!--en:a7de162c-->
::: {.slide title="Eğitim Çalıştırması: Gürültü Tabanına Üstel Sönüm"}

<!--en:63718f6d-->
[Deneysel Doğrulama]{.kicker}

<!--en:b6bfb9ed-->
`train(lr=0.03)` çağrısını 10 dönem boyunca çalıştırmak hem dönem başına $7\times$ üstel eğimi hem de kuramsal gürültü tabanındaki düzleşmeyi doğrular:

<!--en:8e013550-->
Logaritmik ölçekli bir çizimde $(1 - \eta)^{64k}$ üstel yakınsaması, fazlalık kayıp $\sigma^2/2 = 5 \times 10^{-5}$ indirgenemez gürültü tabanının altına inene dek ilk 7 dönem boyunca aşağı yönlü düz bir doğru olarak görünür.

<!--en:2846cf2d-->
::: {.slide title="(2, −3.4) ve 4.2 Değerlerine Parametre Geri Kazanımını Doğrulama"}

<!--en:086ee197-->
[Parametre Doğruluğu Kontrolü]{.kicker}

<!--en:84b2d4bf-->
- **İstatistiksel ve sayısal hata:** Öğrenilen ağırlıklar $(\mathbf{w}^*, b^*)$ değerleriyle $\sim \sigma / \sqrt{n} \approx 3.2 \times 10^{-4}$ payı içinde eşleşir.

<!--en:b6701c45-->
- **Tek başına kayıp $10^{-3}$ kaymasına neden kördür?** $5 \times 10^{-4}$ düzeyinde bir parametre sapması doğrulama kaybını yalnızca $\sim 4 \times 10^{-7}$ artırır ($5 \times 10^{-5}$ gürültü tabanının $<1\%$ kadarı).

<!--en:828fab7c-->
::: {.slide title="Öğrenme Oranı Kararlılığı: Sürünme ve Iraksama"}

<!--en:3881afee-->
[Adım Büyüklüğü Sınırları]{.kicker}

<!--en:b2122e15-->
- **Kararlılık sınırı ($0 < \eta < 2/\mu_{\max}$):** $\eta = 0.003$ sürünür (kayıp $\approx 2$–$3$); $\eta \in \{0.03, 0.3\}$ doğrudan $5 \times 10^{-5}$ tabanını yakalar; $\eta = 3 > 2$ her adımda hatayı $1 - 3 = -2$ ile çarpar ve `nan` değerine taşar.

<!--en:bcbe2478-->
::: {.slide title="Kavram Kontrolü: Gradyanlar, Kayıp Ölçeklemesi ve Kararlılık" only="pytorch"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:29e819e3-->
Eğitim döngüsü işleyişine ilişkin anlayışınızı şu üç senaryoyla sınayın:

<!--en:5e4cecdf-->
1. **Unutulan `zero_grad()`:** Eğitim döngüsü içinde `param.grad.zero_()` çağrısını atlarsanız $t$ adımı `param` tensöründen hangi vektörü çıkarır ve yinelemeler ikinci dereceden bir çanak üzerinde nasıl davranır?

<!--en:eed58c33-->
2. **Toplam kayıp ve ortalama kayıp:** Bir kayıp fonksiyonunun $|\mathcal{B}| = 32$ büyüklüğündeki bir mini yığın üzerinde $2|\mathcal{B}|$ değerine bölmeden $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$ *toplamını* hesapladığını varsayın. Hangi $\eta$ öğrenme oranı $\eta_{\textrm{scratch}} = 0.03$ düzeyindeki sıfırdan adımımızı yeniden üretir?

<!--en:ce98df1a-->
3. **Yeniden ölçeklenmiş öznitelik kararlılığı:** $x_1$ özniteliğini $10$ ile çarparsanız (böylece varyansı $1$ yerine $100$ olursa), kararlı en büyük öğrenme oranına $\eta_{\max}$ ne olur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:9f78f5fc-->
1. Sıfırlama yapılmazsa $t$ adımı geçmiş tüm gradyanların ilerleyen toplamı olan $\eta \sum_{s=1}^t \mathbf{g}_s$ vektörünü çıkarır; en küçüğü aşan ve yakınsamadan salınan indirimsiz bir momentum gibi davranır.

<!--en:7e0d5430-->
2. Toplam kayıp sıfırdan kaybımızdan $2|\mathcal{B}| = 64$ kat büyüktür, dolayısıyla gradyanı $64\mathbf{g}$ olur; öğrenme oranını $64$ değerine bölerek $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$ yapmamız gerekir.

<!--en:0e672b88-->
3. $x_1$ özniteliğini $10$ ile ölçeklemek $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ Hesse matrisinin en büyük özdeğerini $10^2 = 100$ kat artırır ve $\eta_{\max} = 2 / \mu_{\max}$ kararlılık tavanını $100\times$ küçültür ($\approx 2$ değerinden $\approx 0.02$ değerine indirir).

<!--en:c669f7b8-->
::: {.slide title="Kavram Kontrolü: Gradyanlar, Kayıp Ölçeklemesi ve Kararlılık" except="pytorch"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:96ed735b-->
Eğitim döngüsü işleyişine ilişkin anlayışınızı şu iki senaryoyla sınayın:

<!--en:7dea0389-->
1. **Toplam kayıp ve ortalama kayıp:** Bir kayıp fonksiyonunun $|\mathcal{B}| = 32$ büyüklüğündeki bir mini yığın üzerinde $2|\mathcal{B}|$ değerine bölmeden $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$ *toplamını* hesapladığını varsayın. Hangi $\eta$ öğrenme oranı $\eta_{\textrm{scratch}} = 0.03$ düzeyindeki sıfırdan adımımızı yeniden üretir?

<!--en:db60e24c-->
2. **Yeniden ölçeklenmiş öznitelik kararlılığı:** $x_1$ özniteliğini $10$ ile çarparsanız (böylece varyansı $1$ yerine $100$ olursa), kararlı en büyük öğrenme oranına $\eta_{\max}$ ne olur?

<!--en:557b98b6-2-->
**Yanıtlar:**

<!--en:d54fb870-->
1. Toplam kayıp sıfırdan kaybımızdan $2|\mathcal{B}| = 64$ kat büyüktür, dolayısıyla gradyanı $64\mathbf{g}$ olur; öğrenme oranını $64$ değerine bölerek $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$ yapmamız gerekir.

<!--en:0154e750-->
2. $x_1$ özniteliğini $10$ ile ölçeklemek $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ Hesse matrisinin en büyük özdeğerini $10^2 = 100$ kat artırır ve $\eta_{\max} = 2 / \mu_{\max}$ kararlılık tavanını $100\times$ küçültür ($\approx 2$ değerinden $\approx 0.02$ değerine indirir).

<!--en:ba43a2dd-->
::: {.slide title="Özet ve Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:737a3372-->
| Eğitim aşaması | Matematiksel işlem | Sistem / gerçekleştirim koruması | Nicel kontrol ($\sigma = 0.01, n = 1000$) |

<!--en:215f3976-->
| **1. İleri geçiş ve kayıp** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, $L_{\mathcal{B}} = \frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | `(B,) - (B, 1) -> (B, B)` yayınlamasını önlemek için `y` tensörünü `(-1, 1)` şekline getirin | Başlangıç kaybı $\mathbb{E}[L(\mathbf{0}, 0)] \approx 16.6$ |

<!--en:eda190b3-->
| **2. Geri geçiş** | $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top(\hat{\mathbf{y}} - \mathbf{y})$ | 1 yığın üzerinde `autograd` çıktısını el formülüne karşı doğrulayın | En büyük fark $\lesssim 10^{-7}$ (`float32` eps) |

<!--en:617925ae-->
| **3. SGD güncellemesi** | $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$ | Güncellemeyi otomatik türev kaydı dışında çalıştırın; yalnızca geçerli gradyanı kullanın | $0 < \eta < 2/\mu_{\max}$ için kararlı; $\eta=0.03$ kaybı dönem başına $7\times$ düşürür |

<!--en:72b424e3-->
| **4. Dönem karıştırması** | $\{0, \ldots, n-1\}$ kümesinin birörnek permütasyonu | 1. dönemden sonra tükenmemesi için üreteci her dönemde yeniden oluşturun | Kayıp $\sigma^2/2 = 5 \times 10^{-5}$ tabanında düzleşir; $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$ |

<!--en:c7efc539-->
**Sırada (nesne yönelimli tasarım ve özlü gerçekleştirim):** Önce bu yalın döngüyü yeniden kullanılabilir `Module`, `DataModule` ve `Trainer` sınıflarına paketliyor (`LinearRegressionScratch`), ardından üst düzey çerçeve katmanlarını, MSE kayıplarını ve optimize edicilerini devreye alıyoruz (`LinearRegression`).
