<!--en:6c8090c7-->
# Özel Katmanlar ve Fonksiyonlar

<!--en:113b57c0-->
Bir derin öğrenme çerçevesinin yerleşik kütüphanesi dün herkesin ihtiyaç duyduğu standart katmanları kapsar: doğrusal izdüşümler, aktivasyon fonksiyonları ve seyreltme. Ne var ki araştırma sürüm döngülerinden daha hızlı ilerler ve yeni önerilen bir katmanın resmi kütüphanelerde yerini alması yıllar sürebilir. Her aktivasyon vektörünü birim karekök ortalama kare büyüklüğüne yeniden ölçekleyen bir normalleştirme katmanı olan *RMSNorm* bunun tipik bir örneğidir: 2019 yılında yayımlanmasına karşın :cite:`Zhang.Sennrich.2019` standart katman kütüphanelerine girmesi yıllar sürdü. O zamana dek RMSNorm kullanmak isteyen her kod tabanı ya bu katmanı elle gerçekleştirdi ya da üçüncü taraf bir sürümü içe aktardı. Birinci sınıf bir yerleşik katman gibi davranabilmesi için yazdığımız her özel katman çerçeveye pürüzsüzce takılmalıdır: parametreleri optimize ediciye ulaşmalı, durumu kontrol noktalarına serileştirilmeli ve GPU'lara taşınabilmeli, ayrıca yerleşik katmanlarla yan yana ardışık ve özel kapsayıcıların içine yerleşebilmelidir.

<!--en:9beb757b-->
Bazen engel ileri işlemin kendisi değil türevidir. 8 milyar parametreli bir modeli (:numref:`sec_model_construction`) dar bir belleğe sığdırmak için uygulayıcılar çoğu zaman ağırlıkları 4 bitlik tamsayılara nicemleyerek depolamayı yalnızca 4 GB düzeyine (16 bitlik kayan noktanın dörtte birine) indirir. Eğitimi tamamlanmış bir modeli nicemlemek gradyan gerektirmez. İleri geçişte nicemlenmiş ağırlıklarla *eğitim yapmak* ise gradyan gerektirir ve orada yuvarlama işlemi yolumuza çıkar: türevi hemen her yerde sıfır olduğundan ileri geçiş içinde nicemlenen her ağırlık sıfır gradyan alır ve öğrenmeyi durdurur.

<!--en:108a220e-->
Bu bölümde her iki tür uzantıyı da inşa ediyoruz. Her çerçeve işlemi (optimizasyon, kontrol noktası alma ve aygıt taşıma) modül ağacındaki kayıtlı durumu dolaştığından (:numref:`sec_model_construction`), taban modülden alt sınıf türetmek ve tensörlerimizi kaydetmek özel bir katmanın tüm bu süreçlere kendiliğinden katılması için yeterlidir. Dört somut örnek üzerinden ilerliyoruz: durumsuz bir katman, öğrenilen parametreli `RMSNorm`, sabit ve eğitilemeyen tamponlar tutan bir rastgele öznitelik katmanı ve gradyanların yuvarlama işlemi üzerinden akmasını sağlayan özel bir geri geçiş (*doğrudan geçiş tahmin edicisi*).

<!--en:fce2e222-->
## Parametresiz Katmanlar

<!--en:3d5a6aa1-->
Olası en yalın özel katmanla, yani hiçbir durum tutmayan bir katmanla başlıyoruz. `CenteredLayer` kendi girdi tensöründen genel ortalamayı çıkarır. Onu kurmak için çerçevenin taban modülünden bir alt sınıf türetip yalnızca ileri geçişi gerçekleştiririz.

<!--en:4ea1c8fb-->
`[1, 2, 3, 4, 5]` vektörünün ortalaması 3 olduğundan `CenteredLayer` onu $-2$ ile $2$ arasında uzanacak biçimde kaydırır:

<!--en:5939ba1c-->
`CenteredLayer` yerleşik katmanlarla bire bir aynı modül arayüzünü paylaştığından çıktılarını merkezlemek üzere doğrusal bir katmandan hemen sonra ardışık bir kapsayıcının içine doğrudan bırakılabilir. Ortaya çıkan ortalama sıfırlanmalıdır; kayan nokta aritmetiğinde $10^{-8}$ veya daha küçük minik bir kalıntı görmek bir yazılım hatası değil olağan yuvarlama hatasıdır.

<!--en:aa9687f2-->
Yanımızdaki `Dense` katmanının parametreleri olduğundan kapsayıcının ilk çağrıdan önce `initialize()` çağrısına ihtiyacı vardır.

<!--en:23fc7cf7-->
NNX, `Linear` parametrelerini kendi kurucusunda oluşturur; bu nedenle her iki genişliği de orada veririz.

<!--en:102c9ddf-->
## Parametreli Katmanlar

<!--en:22f2a493-->
:numref:`sec_numerical_stability` içinde aktivasyon ölçeklerinin katman ağırlıklarına bağlı olarak derinlik boyunca nasıl kayabildiğini görmüştük. Bir *normalleştirme katmanı* her aktivasyon vektörünü denetimli bir büyüklüğe yeniden ölçekleyip ağa bunu ayarlayacak öğrenilen bir ölçek parametresi vererek bu duyarlılığı ortadan kaldırır. Bu aileyi :numref:`sec_batch_norm` ile başlayarak derinlemesine inceleyeceğiz; burada ise en yalın üyesi olan *RMSNorm* katmanını gerçekleştiriyoruz.

<!--en:bb93ce31-->
### RMSNorm

<!--en:96e0926e-->
Karekök ortalama karesi $\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$ olan bir $\mathbf{x} \in \mathbb{R}^d$ girdi vektörü verildiğinde RMSNorm, $\mathbf{x}$ vektörünü kendi RMS değerine böler ve sonucu öğrenilen bir $\mathbf{g} \in \mathbb{R}^d$ *kazanç* vektörüyle eleman bazında ölçekler:

<!--en:7cb19041-->
Küçük bir $\epsilon$ sabiti ($10^{-6}$ gibi) sıfıra bölmeye karşı koruma sağlar. $\mathbf{g}$ vektörü $\mathbf{1}$ olarak ilklendiğinde girdinin ölçeği ne olursa olsun çıktının karekök ortalama karesi her zaman 1 değerine yakın olur. Örneğin $\mathbf{x} = (3, 4)$ için ortalama kare $(9 + 16)/2 = 12.5$ ve RMS değeri $3.536$ olup $(0.849, 1.131)$ çıktısını verir; girdiyi $(300, 400)$ olarak yeniden ölçeklemek de bire bir aynı çıktıyı üretir. Geometrik olarak (:numref:`fig_bg_rmsnorm`) RMSNorm, $\mathbf{x}$ vektörünün yönünü korurken onu $\sqrt{d}$ yarıçaplı küre üzerine izdüşürür; ardından $\mathbf{g}$ her koordinat eksenini gerer.

<!--en:a452fff6-->
![İki boyutta RMSNorm. Sol: kazanç 1 iken maviyle gösterilen her girdi başlangıç noktasından çıkan kendi ışını boyunca hareket ederek turuncuyla gösterilen $\sqrt{2}$ yarıçaplı çemberin üzerine iner; aynı ışın üzerinde 0.6 ve 2.9 uzunluklarındaki iki girdi aynı noktaya düşer. Sağ: $\mathbf{g} = (1.5, 0.5)$ kazancı çemberi yarı eksenleri $1.5\sqrt{2}$ ve $0.5\sqrt{2}$ olan bir elipse gerer.](../img/bg-rmsnorm.svg)

<!--en:9133da9f-->
RMSNorm, ek olarak her örneğin ortalamasını çıkaran (satır bazında bir `CenteredLayer` gibi) ve yeniden ölçekleme sonrasında öğrenilen bir ek girdi ekleyen *katman normalleştirmesini* :cite:`Ba.Kiros.Hinton.2016` sadeleştirir. Zhang ve Sennrich ortalama merkezlemeyi bırakmanın hesaplamayı azaltırken performansa nadiren zarar verdiğini gösterdi; Llama 3 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` (:numref:`sec_model_construction`) dahil birçok modern dil modelinin baştan sona RMSNorm benimsemesinin nedeni budur.

<!--en:b43cd0c3-->
$\mathbf{g}$ eğitilmesi gereken bir büyüklük olduğundan katman onu bir parametre olarak kaydeder (:numref:`sec_parameters`); gerçekleştirimin geri kalanı doğrudan formülü yansıtır.

<!--en:6f6bb63d-->
Gluon içinde bir özniteliğe `gluon.Parameter` atamak onu kaydeder. Parametre bir ad, bir boyut ve bir ilkleyiciyle bildirilir; dizisi `initialize()` çalıştığında oluşturulur ve ileri geçiş girdinin bulunduğu aygıttaki kopyayı `data(X.device)` ile çeker.

<!--en:d0bec796-->
PyTorch içinde `nn.Parameter` ile sarmalanmış bir tensörü bir özniteliğe atamak onu kaydeder.

<!--en:853b1c21-->
Keras içinde `add_weight` bir değişken oluşturup kaydeder. Bunu girdi boyutu öğrenildiğinde ilk çağrıda çalışan `build` metodu içinde çağırdığımızdan katmanımıza genişliğinin önceden bildirilmesi gerekmez.

<!--en:c9e19d33-->
NNX içinde `nnx.Param` ile sarmalanmış bir diziyi bir özniteliğe atamak onu modülün bir parametresi yapar.

<!--en:5245170c-->
`RMSNorm` katmanını $(3, 4)$ ve 100 kat yeniden ölçeklenmiş $(300, 400)$ vektörü üzerinde sınıyoruz; her iki satır da $(0.849, 1.131)$ değerine eşlenmelidir:

<!--en:4e246375-->
### Kayıt Mekanizması

<!--en:d2329f3e-->
Bağımsız bir kazanç tensörüyle yalın bir fonksiyon çağırmak yerine RMSNorm işlemini neden bir modül alt sınıfının içine sarıyoruz? Çünkü modül kaydı özel katmanımıza yerleşik katmanların dört yeteneğinin tamamını kendiliğinden kazandırır: optimize edicilerin parametreleri keşfetmesi, kapsayıcılar içinde birleştirilebilirlik, kontrol noktası serileştirmesi ve aygıtlar arası taşıma (:numref:`sec_model_construction`, :numref:`sec_parameters`). Bunu uçtan uca doğrulamak için `RMSNorm` katmanını iki doğrusal katmanın arasına yerleştiriyor, kazanç birlerden uzaklaşsın diye tek bir gradyan adımı atıyor ve tam durumu yeni ilklenmiş bir kopyaya aktarıyoruz; bunun ardından her iki model de özdeş çıktılar üretmelidir (:numref:`sec_read_write` bunu disk üzerindeki kontrol noktalarına genişletir).

<!--en:f755d2ea-->
Gerçekten de kazanç birlerden uzaklaşacak biçimde güncellenir ve kopya model, `RMSNorm` içinde `self.gain` kaydı dışında hiçbir basmakalıp kod yazılmadığı halde eğitilmiş modelle bit düzeyinde bire bir eşleşir.

<!--en:f0a7369f-->
### Çerçeve Gerçekleştirimleriyle Karşılaştırma

<!--en:6765297f-->
Tümleştirme kontrollerinden geçmek katmanımızın çerçeveye düzgün biçimde takıldığını kanıtlar, matematiğinin hatasız olduğunu değil. Bir kütüphane yerleşik bir karşılık sunduğunda özel gerçekleştirimimizi önemsiz olmayan ağırlıklarla ona karşı sınamak anında sayısal bir tutarlılık denetimi sağlar.

<!--en:8e4bad43-->
Gluon `nn.LayerNorm` sunar ancak yerleşik bir RMSNorm içermez; bu nedenle kullanılacak gerçekleştirim bizim özel `RMSNorm` sınıfımızdır.

<!--en:f68182cb-->
Hem özel `RMSNorm` katmanımıza hem de yerleşik `nn.RMSNorm` katmanına tekdüze olmayan bir kazanç (`linspace(0.5, 1.5, 8)`) atıyor ve çıktılarının eşleştiğini doğruluyoruz:

<!--en:29091cf2-->
Hem özel `RMSNorm` katmanımıza hem de yerleşik `tf.keras.layers.RMSNormalization` katmanına tekdüze olmayan bir kazanç (`linspace(0.5, 1.5, 8)`) atıyor ve çıktılarının eşleştiğini doğruluyoruz:

<!--en:25f896ce-->
Hem özel `RMSNorm` katmanımıza hem de yerleşik `nnx.RMSNorm` katmanına tekdüze olmayan bir kazanç (`linspace(0.5, 1.5, 8)`) atıyor ve çıktılarının eşleştiğini doğruluyoruz:

<!--en:ae3304f5-->
Yerleşik bir kütüphane katmanı gereksiniminizi karşıladığında bakım kolaylığı ve kaynaştırılmış çekirdek hızı için üretimde onu tercih edin; özel katmanları kütüphanede bulunmayan yeni işlemler veya değişiklikler için yazın.

<!--en:27ce4ae6-->
## Sabit Durumlu Katmanlar

<!--en:03ff3ec5-->
Bazı katmanlar ne gradyan inişiyle öğrenilen ne de her çağrıda sıfırdan yeniden hesaplanan dizilere dayanır: bu diziler kurulum anında bir kez üretilir ve modelin ömrü boyunca sabit kalmalıdır. Klasik bir örnek, bir $\mathbf{X}$ mini yığınını sabit bir standart normal $\mathbf{W} \in \mathbb{R}^{d \times D}$ matrisi üzerinden izdüşüren, $[0, 2\pi]$ aralığından düzgün çekilmiş rastgele $\mathbf{b} \in \mathbb{R}^D$ fazlarıyla kaydıran ve eleman bazında kosinüs uygulayan *rastgele öznitelikler* katmanıdır :cite:`Rahimi.Recht.2007`:

<!--en:4a230b3d-->
$\mathbf{Z}$ matrisinin her satırı $D$ adet sabit doğrusal olmayan öznitelik sağlar; dikkat çekici biçimde $\mathbf{W}$ veya $\mathbf{b}$ hiç güncellenmeden bile üstüne yerleştirilen tek bir eğitilebilir doğrusal katman zengin doğrusal olmayan fonksiyonları yaklaşık olarak temsil edebilir.

<!--en:a8ff0aeb-->
Tıpkı `Standardizer` (:numref:`subsec_params_buffers`) içindeki hareketli istatistikler gibi $\mathbf{W}$ ve $\mathbf{b}$ de optimizasyon sırasında sabit kalmalı, buna karşın kontrol noktalarında ve aygıtlar arasında modelle birlikte taşınmalıdır. Bu nedenle onları tampon olarak kaydediyoruz:

<!--en:a2a5cc02-->
Şimdi Adam ile eğitilen tek bir doğrusal katmanı besleyen 500 rastgele öznitelik kullanarak $[-2, 2]$ aralığında eşit aralıklı 100 noktada $y = \sin(3x)$ eğrisine uyum sağlamak üzere `RandomFeatures` katmanını çalıştırıyoruz. $\mathbf{W}$ ve $\mathbf{b}$ parametre yerine tampon olarak kaydedildiğinden modelin tamamını optimize ediciye vermek yalnızca doğrusal başlığı günceller:

<!--en:09f4acb5-->
Öğrenilen doğrusal birleşim $\sin(3x)$ eğrisini yakından izleyerek ortalama karesel hatayı 0.01 altına indirir (sabit sıfır temel çizgisinde bu hata 0.5 düzeyindedir).

<!--en:1ccef5ce-->
Şimdi bir kontrol noktası yalnızca eğitilmiş doğrusal başlığı kaydederse ne olacağına bakın: yeni oluşturulan bir model bambaşka $\mathbf{W}$ ve $\mathbf{b}$ değerleri çekerek doğrusal katmana daha önce hiç görmediği öznitelikler besler. Aşağıda yalnızca doğrusal başlığı geri yüklemeyi tamponlar dahil tam durumu geri yüklemekle karşılaştırıyoruz:

<!--en:6fd9c038-->
Yalnızca doğrusal ağırlıkları yüklemek ortalama karesel hatanın iki büyüklük mertebesinden fazla patlamasına (sıfır tahmin etmekten farksız bir düzeye çıkmasına) neden olurken tamponlar dahil tam durumu geri yüklemek eğitilmiş uyumu eksiksiz geri kazandırır.

<!--en:6ac608ef-->
Bire bir aynı tampon mekanizması sonraki bölümlerde eğitilemeyen tabloları ve yığın normalleştirmesinin hareketli ortalama ile varyansı (:numref:`sec_batch_norm`) gibi hareketli istatistikleri saklar.

<!--en:3018e5db-->
## Özel Gradyanlı Fonksiyonlar

<!--en:ef8a0dc2-->
Şimdiye dek ileri geçişleri yazdık ve geri geçişi sağlaması için otomatik türev almaya güvendik. Autograd her işlemin türevini aslına sadık biçimde alır; ne var ki bazen yolumuza çıkan şey tam da budur. Girişteki 4 bitlik nicemleme örneğine dönelim: ileri geçişte ağırlıkları tamsayılara yuvarlamak parçalı sabittir; dolayısıyla gerçek türevi hemen her yerde sıfırdır ve yuvarlama adımının arkasındaki her ağırlığı sıfır gradyanla baş başa bırakır:

<!--en:c7d93d64-->
TensorFlow yuvarlama işlemini türevlenemez olarak bildirir; bu yüzden `unconnected_gradients` argümanı verilmezse kayıt bandı `None` döndürür; söz konusu argüman kalkülüsün verdiği sıfırları ister.

<!--en:3dc0468a-->
Matematiksel olarak sıfır gradyan tam doğrudur; pratikte ise öğrenmeyi olduğu yerde durdurur. *Doğrudan geçiş tahmin edicisi* (STE) :cite:`Bengio.Leonard.Courville.2013` iki yönü birbirinden ayırarak bu engeli aşar: ileri geçiş yine tamsayılara yuvarlarken geri geçiş yuvarlama işlemi birim fonksiyonmuş gibi davranır ve yukarıdan gelen gradyanı hiç değiştirmeden aşağı aktarır (türev 1). Bilinçli olarak gerçek türev *olmasa* da basamaklı $\textrm{round}(x)$ fonksiyonu birim fonksiyondan hiçbir zaman $1/2$ değerinden fazla sapmadığı için pratikte çok iyi çalışır (:numref:`fig_bg_ste`). Autograd ileri fonksiyondan farklı bir vekil türev icat edemeyeceğinden geri kuralı açıkça biz sağlarız.

<!--en:e5146107-->
![Doğrudan geçiş tahmin edicisi. İleri geçiş: basamaklı round(x) fonksiyonu kesikli çizgiyle gösterilen birim fonksiyona yakın kalır. Geri geçiş: yuvarlamanın gerçek türevi hemen her yerde sıfırdır; tahmin edici bunun yerine birim fonksiyonun türevi olan 1 değerini kullanır.](../img/bg-ste.svg)

<!--en:2ee77b5e-->
Gluon içinde bu araç, iki yönü metot olarak tanımlayan bir `autograd.Function` alt sınıfıdır:

<!--en:c98f8612-->
PyTorch içinde bu araç, iki yönü durağan metot olarak tanımlayan bir `torch.autograd.Function` alt sınıfıdır:

<!--en:49b5cb73-->
TensorFlow içinde bu araç `@tf.custom_gradient` bezeyicisidir: bezenmiş fonksiyon çıktısını geri kuralıyla birlikte döndürür:

<!--en:454a60d8-->
JAX içinde bu araç, sıradan bir fonksiyona elle yazılmış bir geri kuralı (bir vektör-Jacobi çarpımı) ekleyen `jax.custom_vjp` mekanizmasıdır:

<!--en:2b660eb1-->
Her çağrıda yeni bir `RoundSTE()` örneği oluşturun (bir `Function` örneği tek kullanımlıktır); `backward` ileri geçiş tensörlerine ihtiyaç duyarsa bunları `self.save_for_backward` ile saklayın.

<!--en:43efd269-->
Her zaman `RoundSTE.apply(X)` çağrısını kullanın (`forward` metodunu doğrudan çağırmak autograd kaydını atlar); `backward` ileri geçiş tensörlerine ihtiyaç duyarsa bunları `ctx.save_for_backward` ile saklayın.

<!--en:2b442889-->
`@tf.custom_gradient` bezeyicisi `(output, grad_fn)` çiftini döndürür; içteki `grad(upstream)` kapanışı çevreleyen kapsamdaki tüm ileri geçiş tensörlerini yakalayabilir.

<!--en:68796c57-->
`round_ste_fwd` fonksiyonu `(output, residuals)` döndürür (ileri geçiş değerleri gerekmediğinde `None` kullanılır) ve `round_ste_bwd(residuals, grad_output)` girdi argümanlarıyla eşleşen tek elemanlı `(grad_output,)` demetini döndürür.

<!--en:03a6e364-->
Yuvarlanmış ağırlıkları $(1, 2, 3)$ ile çarpıp toplayarak özel geri kuralımızı doğruluyoruz: doğrudan geçiş tahmin edicisi $\mathbf{w}$ vektörüne göre gradyan olarak doğrudan $(1, 2, 3)$ değerini vermelidir:

<!--en:0f66e764-->
İleri geçiş hâlâ tamsayıya yuvarlanmış ağırlıklar üzerinde çalışırken gradyan sanki yuvarlama birim fonksiyonmuş gibi doğrudan $\mathbf{w}$ üzerine geri geçer. Gradyan inişi bu vekil üzerinden gerçekten öğrenebilir mi? Aşağıda $[-7, 7]$ aralığından (4 bitlik işaretli $[-8, 7]$ aralığının simetrik kısmından) düzgün çekilen ağırlıklarla üretilmiş yapay veriler üzerinde, ağırlıkları ileri geçiş sırasında tamsayılara yuvarlanan sekiz ağırlıklı doğrusal bir modeli uyduruyoruz. $\mathbf{w} = \mathbf{0}$ noktasından başlayarak yalın yuvarlamayı doğrudan geçiş tahmin edicisiyle, başlangıç kaybıyla ve referans noktası olarak yuvarlanmış gerçek ağırlıkların kaybıyla karşılaştırıyoruz (her ağırlığı ayrı ayrı yuvarlamak en iyi tamsayı uyumu değildir):

<!--en:14b58c45-->
Yalın yuvarlamada her gradyan sıfırdır ve kayıp başlangıç değerinden milim kıpırdamaz. Doğrudan geçiş tahmin edicisinde ise kayıp onlu veya yüzlü değerlerden 1 ya da 2 düzeyine, yani yuvarlanmış gerçek ağırlıkların kaybının küçük bir katı yakınına düşer. Bilinçli olarak yaklaşık seçilmiş bir vekil gradyan nicemlenmiş bir modeli başarıyla eğitir.

<!--en:61fd37c6-->
Birim fonksiyon olası vekillerden yalnızca biridir. Tam bir 4 bitlik nicemleyici girdilerini ayrıca $[-8, 7]$ aralığına kıstırır; bu yüzden pratik gerçekleştirimler çoğu zaman gradyanları yalnızca temsil edilebilir aralık içinde geçirip doygunluğa ulaşmış dış bölgede sıfırlar (bkz. alıştırmalar). Doğru vekili seçmek yaklaşıkladığı işleme göre uyarlanan bir modelleme kararıdır.

<!--en:c96fb68c-->
Vekil türev birim fonksiyon *olduğunda* özel bir autograd fonksiyonu yazmaktan tamamen kurtaran zarif, tek satırlık bir hile vardır ve üretim kodlarında en sık bununla karşılaşırsınız. İleri geçişte birim fonksiyon gibi davranıp geri geçişte sıfır türeve sahip olan bir *gradyan durdurma* operatörü kullanarak $X + \textrm{stop}(\textrm{round}(X) - X)$ yazmak ileri yönde $\textrm{round}(X)$ değerini üretirken geri yönde yalnızca baştaki $X$ terimi üzerinden türev alır. Kırpılmış nicemleyiciler gibi birim dışı vekiller için tam özel geri geçiş mekanizmasına yine ihtiyaç duyarız, ancak yalın doğrudan geçişli yuvarlamada her iki tanım da hem değerlerde hem de gradyanlarda özdeş sonuç verir:

<!--en:ce7c8011-->
MXNet içinde gradyan durdurma işlemi `npx.stop_gradient` fonksiyonudur.

<!--en:1f97b86f-->
PyTorch içinde gradyan durdurma işlemi, autograd mekanizmasının sabit olarak ele aldığı aynı değerlere sahip bir tensör döndüren `detach()` metodudur.

<!--en:388b195a-->
TensorFlow içinde gradyan durdurma işlemi `tf.stop_gradient` fonksiyonudur.

<!--en:6b775ebd-->
JAX içinde gradyan durdurma işlemi `jax.lax.stop_gradient` fonksiyonudur.

<!--en:78a559be-->
Elle yazılan bir geri kural hatalı olabilir ve ileri geçişteki hiçbir şey bunu belli etmez. Standart sınama *gradyan kontrolüdür*: her girdiyi küçük bir miktar oynatın, çıktının ne kadar değiştiğini ölçün ve bu sonlu fark eğimini kuralın döndürdüğü gradyanla karşılaştırın. Aşağıda pürüzsüz bir yerleşik fonksiyonu ve doğrudan geçiş kuralımızı kontrol ediyoruz:

<!--en:c9a34505-->
Yerleşik fonksiyon kontrolden geçerken doğrudan geçiş tahmin edicisi kalır. Bu başarısızlık tasarım gereğidir. İleri geçiş sonlu farkın ölçebildiği her yerde eğimi sıfır olan bir merdiven fonksiyonudur; geri kuralımız ise bir eğimini raporlar. Dolayısıyla gradyan kontrolü bir kuralın yararlı olup olmadığını değil ileri geçişinin gerçek türevi olup olmadığını söyler. Alıştırmalardaki kıstırma işlemi gibi tam türev olması amaçlanan her kural üzerinde mutlaka çalıştırın.

<!--en:f0969e75-->
Özel bir gradyanın mevcut tensör yapıtaşlarından kurulan bir ifadenin türevini geçersiz kıldığını unutmayın; sıfırdan özel GPU çekirdekleri yazmak kapsamımızın dışında ayrı bir sistem disiplinidir, ancak :numref:`chap_performance` çerçevelerin halihazırda sunduğu yapıtaşlarıyla hızın nasıl en üst düzeye çıkarılacağını ele alır.

<!--en:3ba34a95-->
`RMSNorm` gibi katmanlar hakkında hayati bir soru geriye kalır: kayan nokta aritmetikleri gerçekten güvenli midir? Aktivasyonların karesini alıp toplamak 16 bitlik biçimlerde kolayca taşmaya yol açabilir. :numref:`sec_numerics` içinde sayısal biçimleri ve karma hassasiyetli eğitimi doğrudan inceliyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:732f25fb-->
Özel bir katman, çerçevenin taban modülünden türetilen ve bir ileri geçiş gerçekleştiren bir alt sınıftan ibarettir; tensörlerini kaydetmek optimizasyonu, kapsayıcıları, kontrol noktası almayı ve aygıt yerleşimini kendiliğinden yönetir. Öğrenilen ağırlıklar parametre olarak kaydedilirken (`RMSNorm` kazancında olduğu gibi), sabit ve eğitilemeyen tensörler (`RandomFeatures` içindeki rastgele izdüşümler gibi) optimize ediciye açılmadan kontrol noktalarında korunmaları için tampon olarak kaydedilir. Yuvarlama gibi bir işlemin gerçek türevi bilgi taşımadığında doğrudan geçiş tahmin edicisi (veya gradyan durdurma kestirmesi) gibi özel bir geri geçiş kuralı eğitimin ilerlemesini sağlar. Yerleşik bir kütüphane katmanı gereksiniminizi karşıladığında bakım kolaylığı ve kaynaştırılmış çekirdek hızı için onu tercih edin.

<!--en:2294243a-->
## Alıştırmalar

<!--en:f425b8b5-->
1. [code] **RMSNorm ölçek değişmezliği.** ● $\epsilon = 0$ alın.
    1. Her $c > 0$ için $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$ olduğunu gösterin.
    1. $c = 1$ noktasında her iki tarafın $c$ değişkenine göre türevini alın ve RMSNorm dönüşümünün $\mathbf{x}$ noktasındaki $\mathbf{J}$ Jacobi matrisinin $\mathbf{J}\mathbf{x} = \mathbf{0}$ eşitliğini sağladığı sonucuna varın.
    1. Herhangi bir kaybın RMSNorm girdisi olan $\mathbf{x}$ vektörüne göre gradyanının $\mathbf{x}$ vektörüne dik olduğu sonucuna varın ve rastgele bir $\mathbf{x}$ ile rastgele bir doğrusal kayıp için bunu otomatik türev almayla kontrol edin. Küçük bir gradyan adımı $\mathbf{x}$ vektörünün uzunluğuna ne yapar?

<!--en:5f38661c-->
2. [code] **RMSNorm ek girdisi.** `RMSNorm` katmanına isteğe bağlı öğrenilen bir $\mathbf{b}$ ek girdisi ekleyin (kazançtan sonra uygulanan ve katman normalleştirmesinde bulunan yapının bir kısmını geri getiren bir kaydırma) ve onu içeren bir model için `save_parameters` çağrısının yazdığı dosyanın beklenen kayıt kadar büyüdüğünü doğrulayın. Ardından bu katmanı $\mathbf{W}$ ağırlıklı ve $\mathbf{c}$ ek girdili bir doğrusal katmanın hemen önüne yerleştirin ve çıktıları değiştirmeden $\mathbf{b}$ teriminin $\mathbf{c}$ içine katlanabileceğini gösterin. Katlanmış ek girdi nedir?

<!--en:6813322e-->
2. [code] **RMSNorm ek girdisi.** `RMSNorm` katmanına isteğe bağlı öğrenilen bir $\mathbf{b}$ ek girdisi ekleyin (kazançtan sonra uygulanan ve katman normalleştirmesinde bulunan yapının bir kısmını geri getiren bir kaydırma) ve onu içeren bir modelin durum sözlüğünün beklenen kayıt kadar büyüdüğünü doğrulayın. Ardından bu katmanı $\mathbf{W}$ ağırlıklı ve $\mathbf{c}$ ek girdili bir doğrusal katmanın hemen önüne yerleştirin ve çıktıları değiştirmeden $\mathbf{b}$ teriminin $\mathbf{c}$ içine katlanabileceğini gösterin. Katlanmış ek girdi nedir?

<!--en:463044e2-->
2. [code] **RMSNorm ek girdisi.** `RMSNorm` katmanına isteğe bağlı öğrenilen bir $\mathbf{b}$ ek girdisi ekleyin (kazançtan sonra uygulanan ve katman normalleştirmesinde bulunan yapının bir kısmını geri getiren bir kaydırma) ve onu içeren bir model üzerinde `get_weights` çıktısının beklenen kayıt kadar büyüdüğünü doğrulayın. Ardından bu katmanı $\mathbf{W}$ ağırlıklı ve $\mathbf{c}$ ek girdili bir doğrusal katmanın hemen önüne yerleştirin ve çıktıları değiştirmeden $\mathbf{b}$ teriminin $\mathbf{c}$ içine katlanabileceğini gösterin. Katlanmış ek girdi nedir?

<!--en:b70bb4ba-->
2. [code] **RMSNorm ek girdisi.** `RMSNorm` katmanına isteğe bağlı öğrenilen bir $\mathbf{b}$ ek girdisi ekleyin (kazançtan sonra uygulanan ve katman normalleştirmesinde bulunan yapının bir kısmını geri getiren bir kaydırma) ve onu içeren bir modelin parametre durumunun beklenen kayıt kadar büyüdüğünü doğrulayın. Ardından bu katmanı $\mathbf{W}$ ağırlıklı ve $\mathbf{c}$ ek girdili bir doğrusal katmanın hemen önüne yerleştirin ve çıktıları değiştirmeden $\mathbf{b}$ teriminin $\mathbf{c}$ içine katlanabileceğini gösterin. Katlanmış ek girdi nedir?

<!--en:b0c1b606-->
3. [code] **Rastgele öznitelikler bir çekirdeği yaklaşıklar.** $\mathbf{w}$ elemanları bağımsız standart normal dağılımlı olsun ve $b$ değişkeni $[0, 2\pi]$ üzerinde düzgün dağılsın.
    1. $\cos\alpha\cos\beta = \frac{1}{2}(\cos(\alpha - \beta) + \cos(\alpha + \beta))$ ve $\mathbb{E}[\cos(\mathbf{w}^\top\mathbf{u})] = \exp(-\|\mathbf{u}\|^2/2)$ özdeşliklerini kullanarak `RandomFeatures` katmanının ürettiği $\mathbf{z}(\mathbf{x})$ özniteliklerinin her $D$ öznitelik sayısı için $\mathbb{E}[\mathbf{z}(\mathbf{x})^\top \mathbf{z}(\mathbf{x}')] = \exp(-\|\mathbf{x} - \mathbf{x}'\|^2/2)$ eşitliğini sağladığını gösterin.
    1. $D = 10$, 100, 1,000, ayrıca 10,000, yani artan öznitelik sayılarındaki her $D$ için birkaç katman üzerinden hata ortalaması alarak aralarındaki uzaklık 1 olan iki girdi üzerinde bunu sayısal olarak kontrol edin. $D$ büyüdükçe hata nasıl küçülür?
    1. Bu bölümdeki $\sin(3x)$ uyumunu $D = 5$ ve $D = 50$ öznitelikle ve rastgele öznitelikler yerine yalnızca $x$ üzerinde çalışan doğrusal bir modelle tekrarlayın. Her biri hangi hataya ulaşır ve neden?

    *:cite:`Rahimi.Recht.2007` çalışmasından uyarlanmıştır.*

<!--en:9b142d6a-->
4. [code] **Özel gradyanlı kıstırma işlemi.** İleri geçişi `mnp.clip(X, lo, hi)` olan ve geri geçişi gradyanı yalnızca girdinin kesin olarak kıstırma aralığının içinde kaldığı yerlerde geçiren bir `autograd.Function` gerçekleştirin; `forward` metodu `X` tensörünü `save_for_backward` ile saklamalıdır. Aralık içindeki, dışındaki ve tam sınır üzerindeki girdiler için gradyanlarını yerleşik `mnp.clip` gradyanlarıyla karşılaştırın. Yerleşik işlem sınırda hangi uzlaşımı kullanır?

    *[Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html) PyTorch öğreticisinden ve [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html) JAX not defterinden uyarlanmıştır.*

<!--en:3d848a36-->
4. [code] **Özel gradyanlı kıstırma işlemi.** İleri geçişi `X.clamp(lo, hi)` olan ve geri geçişi gradyanı yalnızca girdinin kesin olarak kıstırma aralığının içinde kaldığı yerlerde geçiren bir `autograd.Function` gerçekleştirin. Aralık içindeki, dışındaki ve tam sınır üzerindeki girdiler için gradyanlarını yerleşik `torch.clamp` gradyanlarıyla karşılaştırın. Yerleşik işlem sınırda hangi uzlaşımı kullanır?

    *[Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html) PyTorch öğreticisinden ve [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html) JAX not defterinden uyarlanmıştır.*

<!--en:1c134af0-->
4. [code] **Özel gradyanlı kıstırma işlemi.** İleri geçişi `tf.clip_by_value(X, lo, hi)` olan ve geri geçişi gradyanı yalnızca girdinin kesin olarak kıstırma aralığının içinde kaldığı yerlerde geçiren bir `@tf.custom_gradient` fonksiyonu gerçekleştirin; gradyan kapanışı `X` tensörünü yakalamalıdır. Aralık içindeki, dışındaki ve tam sınır üzerindeki girdiler için gradyanlarını yerleşik `tf.clip_by_value` gradyanlarıyla karşılaştırın. Yerleşik işlem sınırda hangi uzlaşımı kullanır?

    *[Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html) PyTorch öğreticisinden ve [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html) JAX not defterinden uyarlanmıştır.*

<!--en:a3f294e2-->
4. [code] **Özel gradyanlı kıstırma işlemi.** İleri geçişi `jnp.clip(X, lo, hi)` olan ve geri geçişi gradyanı yalnızca girdinin kesin olarak kıstırma aralığının içinde kaldığı yerlerde geçiren bir `custom_vjp` fonksiyonu gerçekleştirin; ileri kural `X` dizisini kalıntı olarak saklamalıdır. Aralık içindeki, dışındaki ve tam sınır üzerindeki girdiler için gradyanlarını yerleşik `jnp.clip` gradyanlarıyla karşılaştırın. Yerleşik işlem sınırda hangi uzlaşımı kullanır?

    *[Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html) PyTorch öğreticisinden ve [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html) JAX not defterinden uyarlanmıştır.*

<!--en:37513a18-->
[Tartışmalar](https://d2l.discourse.group/t/36755)

<!--en:fe4d8bc5-->
Özel Katmanlar ve Fonksiyonlar<br>**durumsuz modüller · RMSNorm · sabit tamponlu RandomFeatures · özel geri geçiş ve doğrudan geçiş tahmin edicisi**

<!--en:ee5a19f5-->
::: {.slide title="Her Uygulayıcı Neden Kütüphaneyi Genişletmeyi Bilmelidir?"}

<!--en:7a8cd49a-->
[Yerleşik Yapıtaşlarının Ötesi]{.kicker}

<!--en:15df0653-->
- **Araştırma ile kütüphaneler arasındaki gecikme:** *RMSNorm* 2019'da yayımlanıp Llama ve Gopher genelinde kullanıldı, ancak bazı ana kütüphanelere yıllar sonra girdi.

<!--en:defb959a-->
- **Birinci sınıf birleştirilebilirlik:** Özel katmanlar öğrenilebilir ağırlıkları optimize edicilere açmalı, tamponları kontrol noktalarına serileştirmeli ve aygıtlar arasında kendiliğinden taşınmalıdır.

<!--en:9ef66ea9-->
- **Türevlenemeyen ileri işlemler:** 4 bitlik ağırlık nicemlemesi $\text{round}(w)$ hemen her yerde sıfır türeve sahiptir ve özel bir vekil geri geçiş gerektirir.

<!--en:44b0ab39-->
::: {.slide title="Durumsuz Özel Katmanlar: Taban Modülden Alt Sınıf Türetme"}

<!--en:f65941c9-->
[Parametresiz Katmanlar]{.kicker}

<!--en:8160ffcd-->
- Kalıcı durumu bulunmayan bir katmanın (`CenteredLayer`) yalnızca taban modülden alt sınıf türetip ileri geçişini tanımlaması yeterlidir:

<!--en:be4ebf48-->
::: {.slide title="Durumsuz Katmanlar Ardışık Kapsayıcılar İçinde Birleşir"}

<!--en:8d1d4d16-->
[Kapsayıcı Tümleştirmesi]{.kicker}

<!--en:f8be3352-->
- `CenteredLayer` modül arayüzünü miras aldığından ardışık boru hatlarına doğrudan yerleşir (`|output.mean()| ≲ 10⁻⁸`):

<!--en:a7e87a17-->
::: {.slide title="RMSNorm: Karekök Ortalama Kare Katman Normalleştirmesi"}

<!--en:968fb60f-->
[Parametreli Özel Katmanlar]{.kicker}

<!--en:4ce1f4b3-->
- **Ölçek değişmezliği:** $\mathbf{g} = \mathbf{1}$ iken hem $(3, 4)$ hem de $(300, 400)$ vektörlerini $(0.849, 1.131)$ değerine eşler.

<!--en:db13f357-->
- **Sadeleştirilmiş katman normalleştirmesi:** Llama 3 8B içindeki 65 normalleştirme noktasının tamamında ortalama merkezlemeyi ve ek girdi kaydırmasını dışarıda bırakır.

<!--en:3adbd33c-->
::: {.slide title="İki Boyutta RMSNorm İçin Geometrik Görünüm"}

<!--en:3a4e4bd7-->
[Yön Korunumu ve Eksen Ölçekleme]{.kicker}

<!--en:eb7a5f86-->
- **Küre üzerine izdüşüm:** $\text{RMS}(\mathbf{x}) = \|\mathbf{x}\|_2 / \sqrt{d}$ değerine bölmek başlangıç noktasından çıkan her ışını $\sqrt{d}$ yarıçaplı küre üzerine izdüşürür (sol); ardından $\mathbf{g}$ küreyi eksenlerle hizalı bir elipsoide gerer (sağ).

<!--en:2b4c5e4e-->
::: {.slide title="Kazanç Parametresini Kaydederek RMSNorm Gerçekleştirme"}

<!--en:8bdb981e-->
[Kodda RMSNorm]{.kicker}

<!--en:5c1ba3cc-->
::: {.slide title="Kayıt Mekanizması Uçtan Uca Birleştirilebilirliği Garanti Eder"}

<!--en:2c265d8f-->
[Optimizasyon ve Serileştirmeyi Doğrulama]{.kicker}

<!--en:67b158ea-->
- Tek bir SGD adımı `gain` parametresini birlerden uzaklaştırır; kaydedilen durumdan yüklenen kopya model çıktıları bit düzeyinde bire bir yeniden üretir:

<!--en:a0bd0008-->
::: {.slide title="Özel Bir Katmanı Yerleşik Gerçekleştirimle Doğrulama" except="mxnet"}

<!--en:ff2af144-->
[Sayısal Tutarlılık Denetimi]{.kicker}

<!--en:e44bd121-->
- Özel katmanları tekdüze olmayan ağırlıklar (`linspace(0.5, 1.5, 8)`) kullanarak çerçevenin yerleşik sürümüne karşı sınayın:

<!--en:6e946c52-->
::: {.slide title="Yerleşik Karşılık Yokken Özel Katmanları Sınama" only="mxnet"}

<!--en:ff2af144-2-->
[Sayısal Tutarlılık Denetimi]{.kicker}

<!--en:c8f365f4-->
- **Yeni bir katman için üç doğrulama kontrolü:**
  1. **Analitik el hesabı:** Birim kazançla $(3, 4)$ ve $(300, 400) \mapsto (0.849, 1.131)$ üzerinde ölçek değişmezliğini doğrulayın.
  2. **Gradyan akışı:** 1 optimize edici adımının kayıtlı her parametreyi başlangıç değerinden uzaklaştırdığını onaylayın.
  3. **Serileştirme gidiş dönüşü:** Durumu kaydedip yeni bir kopyaya yükleyin ve tam çıktı eşitliğini doğrulayın.

<!--en:f534a3d6-->
::: {.slide title="Sabit Durumlu Katmanlar: Rastgele Fourier Öznitelikleri"}

<!--en:6b0c034d-->
[Özel Katmanlarda Eğitilemeyen Tamponlar]{.kicker}

<!--en:2c2d5101-->
- **Çekirdek yaklaşıklığı (Rahimi ve Recht, 2007):** Sabit $\mathbf{W} \sim \mathcal{N}(0, 1)$ ve $\mathbf{b} \sim \mathcal{U}(0, 2\pi)$ tensörleri doğrusal bir başın doğrusal olmayan hedeflere uyum sağlayabilmesi için Gauss RBF çekirdeğini yaklaşıklar.

<!--en:f4949bc0-->
- **$\mathbf{W}, \mathbf{b}$ neden tampon olmalıdır:** Optimize edici bunları hiçbir zaman değiştirmemeli, ancak kontrol noktaları mutlaka kaydetmelidir.

<!--en:4d52d0dc-->
::: {.slide title="Kayıtlı Tamponlarla RandomFeatures Gerçekleştirme"}

<!--en:02fa69c4-->
[Kodda Tamponlar]{.kicker}

<!--en:47021609-->
`W` ve `b` tensörlerini eğitilemeyen tamponlar olarak kaydediyoruz:

<!--en:b54a8aa1-->
::: {.slide title="500 Sabit Rastgele Öznitelikle sin(3x) Eğrisine Uyum"}

<!--en:c4cbf17a-->
[Doğrusal Olmayan Öznitelikler Üzerinde Doğrusal Regresyon]{.kicker}

<!--en:74c99878-->
`RandomFeatures(1, 500)` üzerine tek bir eğitilebilir doğrusal katman (`500 -> 1`) dizmek, Adam rastgele izdüşüm tamponlarına hiç dokunmazken $y = \sin(3x)$ fonksiyonuna $0.01$ altında MSE ile uyum sağlar:

<!--en:1845c3c9-->
::: {.slide title="Tuzak: Yalnızca Doğrusal Başlığı Kaydetmek Uyumu Bozar"}

<!--en:95028879-->
[Tamponlar Neden Kontrol Noktasına Kaydedilmelidir?]{.kicker}

<!--en:7a0d7179-->
- Yalnızca doğrusal başlığı (farklı rastgele $\mathbf{W}', \mathbf{b}'$ içeren) yeni bir `RandomFeatures` katmanına yüklemek $100\times$ değerinden daha kötü sonuç verirken tam durumu yüklemek eğitilmiş uyumu geri kazandırır:

<!--en:6d5ffbee-->
::: {.slide title="Gerçek Türevler İşe Yaramadığında: Nicemleme ve Yuvarlama"}

<!--en:88299513-->
[Sıfır Gradyan Engeli]{.kicker}

<!--en:78452938-->
- $\text{round}(w)$ bir basamak fonksiyonu olduğundan gerçek türevi buçuklu sayılar dışında her yerde sıfırdır ve yuvarlama arkasındaki ağırlıkları dondurur:

<!--en:d1a5765a-->
::: {.slide title="Doğrudan Geçiş Tahmin Edicisi (STE)"}

<!--en:d4f8e439-->
[Vekil Geri Geçişler]{.kicker}

<!--en:12e71b1b-->
**Doğrudan geçiş tahmin edicisi** (Bengio vd., 2013) ileri ve geri geçişleri birbirinden ayırır:

<!--en:1634f248-->
- **İleri geçiş (ayrık işlem):** Tam nicemlenmiş $y = \text{round}(x)$ merdiven fonksiyonunu hesaplar.

<!--en:badd18b1-->
- **Geri geçiş (birim vekil türev):** Sıfır türevi birim dönüşümün türeviyle ($\frac{\partial y}{\partial x} \gets 1$) değiştirerek yukarıdan gelen gradyanları değiştirmeden geçirir:
  $$\nabla_{\mathbf{x}} L \gets \nabla_{\mathbf{y}} L$$

<!--en:c968979c-->
::: {.slide title="Özel Bir Geri Geçiş Fonksiyonu Tanımlama"}

<!--en:c2f221d6-->
[Özel Autograd Yapıtaşları]{.kicker}

<!--en:5dfdc939-->
Geri kuralı ileri geçişin türevinden farklı olduğunda her iki yönü de açıkça tanımlarız:

<!--en:a7e71c16-->
::: {.slide title="STE ile Nicemlenmiş Ağırlıkları Eğitme"}

<!--en:e50ed8dc-->
[Nicemleme Duyarlı Optimizasyon]{.kicker}

<!--en:3513c4f8-->
Her ileri geçişte ağırlıkları tamsayılara yuvarlanan 8 ağırlıklı doğrusal bir modeli ($[-7, 7]$ üzerinde düzgün dağılımlı `w_true`) uydurmak, yalın yuvarlama 0. adımda takılı kalırken STE'nin kaybı yuvarlanmış gerçek ağırlıkların kaybı yakınına indirdiğini gösterir:

<!--en:1b9fa3bd-->
- **Tek satırlık gradyan durdurma ifadesi:** Birim vekil için `X + stop_gradient(round(X) - X)` yazmak özel bir sınıfa gerek kalmadan ileri yönde `round(X)` hesaplar ve geri yönde `X` üzerinden türev alır.

<!--en:d9fa4700-->
::: {.slide title="Birim Vekiller İçin Gradyan Durdurma Kestirmesi"}

<!--en:6adb7e79-->
[Tek Satırlık STE Gerçekleştirimi]{.kicker}

<!--en:0976dd65-->
- `X + stop_gradient(round(X) - X)` ifadesinin hem ileri çıktılarda hem de geri gradyanlarda özel `RoundSTE` fonksiyonumuzla eşleştiğini doğruluyoruz:

<!--en:a257c5e5-->
::: {.slide title="Kavram Kontrolü: Özel Katmanlar ve Vekil Gradyanlar"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:f060d63d-->
Şu üç tasarım sorusunu yanıtlayın:

<!--en:028570e3-->
1. Llama 3 8B modelinde (32 blok, gizli genişlik $d = 4096$) her blokta iki `RMSNorm` katmanı ve çıktı başlığından önce son bir `RMSNorm` katmanı bulunur. `RMSNorm` kazançlarına toplam kaç parametre aittir ve bunlar 8B modelin ne kadarlık bir kesrini oluşturur?

<!--en:4baf77c1-->
2. Rastgele `W` matrisini tampon olarak kaydetmek yerine `RandomFeatures` üzerinde sıradan bir öznitelik olarak saklarsanız bir kontrol noktası kaydettiğinizde ve modeli GPU'ya taşıdığınızda hangi iki hata ortaya çıkar?

<!--en:1165786c-->
3. Doğrudan geçişli yuvarlama `round_ste` altında $\mathbf{w} = (0.9, 1.4, 2.6)$ noktasında $L(\mathbf{w}) = \sum_i (\text{round\_ste}(w_i))^2$ kaybının gradyanı nedir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:8917d87d-->
1. **$65 \times 4096 = 266{,}240$ parametre (8B modelin $\approx 0.0033\%$ kadarı):** Bellek ayak izi çok küçüktür ancak her artık dalı kararlı kılmak için hayati önem taşır.

<!--en:3c243253-->
2. **Kontrol noktası bozulması ve GPU çökmesi:** `W` kaydedilen durumdan dışlanır (yeniden yüklenen modeller uyumsuz bir taban çeker) ve model GPU'ya taşındığında CPU üzerinde kalır.

<!--en:334a130d-->
3. **$\nabla_{\mathbf{w}} L = 2\,\text{round}(\mathbf{w}) = (2, 2, 6)$:** Dıştaki kare ileri geçişte yuvarlanmış $(1, 1, 3)$ değerlerini kullanırken STE $\text{round}'(w_i) = 0$ türevini $1$ ile değiştirir.

<!--en:e2ea0c8f-->
::: {.slide title="Özet: Özel Katmanlar ve Fonksiyonlar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:78ece916-->
- **Durumsuz ve parametreli katmanlar:** `Module` sınıfından alt sınıf türetin (`CenteredLayer`) ve öğrenilebilir ağırlıkları `Parameter` olarak kaydedin (`RMSNorm`).

<!--en:e65eab19-->
- **Sabit durumlu tamponlar:** Kontrol noktalarına kaydedilmeleri ve GPU'lara taşınmaları için eğitilemeyen tensörleri tampon olarak kaydedin (`RandomFeatures`).

<!--en:c8590350-->
- **Vekil gradyanlar:** Ayrık işlemler üzerinden eğitim yapmak için özel VJP kurallarını (`RoundSTE`) veya tek satırlık `X + stop_gradient(f(X) - X)` ifadesini gerçekleştirin.
