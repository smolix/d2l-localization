<!--en:8e665c76-->
# İlkleme

<!--en:5a0276f0-->
Şimdiye dek eğittiğimiz her sinir ağı genellikle çerçevenin varsayılan ilkleyicisinin çektiği rastgele ağırlıklardan başladı. Oysa :numref:`sec_numerical_stability` bu başlangıç noktasının ne kadar acımasız olabildiğini göstermişti: her katman aktivasyonları birazcık büyütür veya küçültürse derin bir dizilim bu çarpanı üstel olarak katlar ve eğitimi daha başlamadan durma noktasına getirir.

<!--en:6ce14970-->
Söz konusu bölüm tek bir katman için çözümü de türetmişti: ağırlıkları $g/\sqrt{n_\textrm{in}}$ standart sapmasıyla çekin; burada $n_\textrm{in}$ katmanın girdi genişliğidir ve $g$ *kazancı* arkadan gelen aktivasyon fonksiyonunu telafi eder: ReLU öncesinde $g = \sqrt{2}$ (He ilklemesi, :numref:`subsec_he_init`) ve doğrusal bir çıktı için $g = 1$ seçilir. Bu kural altında her katman kendi girdisinin ortalama karesini korur.

<!--en:290b36c7-->
Bu kuralı her katmana uygulamanın ilkleme sorununu kesin olarak çözeceğini düşünebilirsiniz. Şaşırtıcı biçimde çözmez. Bir artık ağda her tekil katman He ilklemesine uysa bile aktivasyonlar derinlikle birlikte yine patlar. Her artık blok, $f$ gövdesinin çıktısını (:numref:`sec_model_construction`) kendi girdisine ekler. Gövde girdinin ortalama karesini korur ve girdiyle ilintisiz bir çıktı üretirse toplamlarının ortalama karesi *iki katına* çıkar. 32 artık blok boyunca daha tek bir gradyan adımı atılmadan aktivasyon standart sapması $2^{16} \approx 65{,}000$ kat şişer.

<!--en:9d316d5d-->
Sağlam bir ilkleme dolayısıyla yalnızca tekil katman türlerine değil *mimarinin bağlantı yapısına* da bağlıdır ve bir modül ağacı genelinde özel kurallar uygulamak için temiz mekanizmalara ihtiyacımız vardır. Bu bölümün ilk yarısı işin mekaniğini kapsar: tüm modül ağacı boyunca ilkleyicileri uygulamak, kesilmiş normal dağılımlarla aşırı uç çekilişleri sınırlamak, özel ilkleyiciler yazmak ve ağırlıkları yerinde düzenlemek. Artık bloklar boyunca varyans büyümesini çözümlediğimiz ve her bloğun çıktı izdüşümünü aşağı ölçekleyerek veya sıfırlayarak bu sorunu giderdiğimiz ikinci yarıda ise adımlarımızı yavaşlatacağız.

<!--en:d794788b-->
## İlkleyicileri Uygulama

<!--en:9f3f4f2a-->
:numref:`sec_numerical_stability` içinde gördüğümüz üzere varsayılan doğrusal katman ilkleyicileri He ilklemesini (:numref:`subsec_he_init`) uygulamaz. Bir modelin tamamı boyunca He ilklemesini (veya birazdan türeteceğimiz derinliğe bağlı artık ölçeklemeyi) uygulamak için modül ağacını dolaşırız (:numref:`sec_model_construction`). Aşağıda 1024 standart normal girdiyle beslenen 256 genişlikli, 10 katmanlı (ek girdisiz) bir ReLU diziliminde varsayılan ilkleme ile He ilklemesini karşılaştırıyoruz.

<!--en:09971a39-->
Gluon varsayılan olarak $U(-0.07, 0.07)$ dağılımından çeker. `net.initialize(init.MSRAPrelu(factor_type='in', slope=0), force_reinit=True)` çağrısı blok ağacı boyunca He ilklemesini ($g = \sqrt{2}$) uygulayarak mevcut ağırlıkların üzerine yazar:

<!--en:2330a90c-->
PyTorch varsayılan olarak $U(-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}})$ dağılımından çeker (He varyansının altıda biri). `net.apply(init_he)` çağrısı mevcut `nn.Parameter` referansları bozulmasın diye yerinde çalışan `nn.init.kaiming_normal_` (sonda alt çizgi) fonksiyonunu kullanarak her alt modül üzerinde `init_he` çalıştırır:

<!--en:90400139-->
Keras varsayılan olarak Glorot düzgün dağılımını kullanır. Mevcut bir Keras modelini yeniden ilklemek için `model.layers` üzerinde döngü kurup `assign` ile yerinde yeni bir çekiliş atarız; tohumlanmamış bir Keras ilkleyici örneği yeniden kullanıldığında aynı sayıları tekrar ürettiğinden katman başına yeni bir `initializer_class()` örneği oluştururuz:

<!--en:2509bf53-->
NNX varsayılan olarak LeCun normal dağılımını (He varyansının yarısını) kullanır. `nnx.iter_modules(model)` üzerinde dolaşıyor, her `nnx.Linear` katmanı için yeni bir rastgele anahtar bölüyor ve `layer.kernel[...]` dizisini `nnx.initializers.he_normal()` ile yerinde güncelliyoruz:

<!--en:f7fa322f-->
Varsayılan ilkleyici altında her katman varyansı kesin olarak birden küçük bir çarpanla çarptığından çıktının ortalama karesi büyüklük mertebeleri boyunca çöker. He ilklemesine geçmek çıktı ortalama karesini hemen 1 (girdi ortalama karesi) değerinin yaklaşık iki katı komşuluğuna geri getirir; kalan yayılım yalnızca on katman boyunca biriken rastgele sonlu genişlik dalgalanmalarından kaynaklanır.

<!--en:a0c185f9-->
Tüm arayüz bu kalıptan ibarettir. Sonraki bölümler bunu evrişimli ağlar için `init_cnn` gibi yardımcı fonksiyonlar halinde paketler, ancak her biri `apply` metoduna verilen `init_he` benzeri bir fonksiyondur.

<!--en:68e70fa3-->
### Kesilmiş Normal Dağılımlar

<!--en:031a2497-->
Standart bir Gauss dağılımı varyansı doğru ayarlar ancak kuyrukları sonsuza uzanır. Küçük bir katmanda bunun nadiren önemi olur; oysa büyük bir modelin $10^8$ ağırlığı genelinde onlarca elemanın beş standart sapmanın ötesine düşmesi neredeyse kesindir. Aşırı başlangıç aykırı değerlerinden kaçınmak için BERT ve Vision Transformer gibi modern dil ve görü modelleri, $\sigma$ değerinin sabit bir katının dışındaki örnekleri reddedip yeniden çeken *kesilmiş normal dağılımdan* örnekler :cite:`Devlin.Chang.Lee.ea.2018,Dosovitskiy.Beyer.Kolesnikov.ea.2021`. Kuyrukları kırpmak varyansı da hafifçe küçültür; bazı çerçeve gerçekleştirimleri bunu yeniden ölçekleyerek telafi ederken bazıları olduğu gibi bırakır.

<!--en:dde7d87f-->
`mxnet.init` içinde yerleşik kesilmiş normal dağılım bulunmadığından $\pm 2\sigma$ dışındaki elemanları bir döngü içinde yeniden çekiyoruz:

<!--en:865db9a3-->
`nn.init.trunc_normal_` *mutlak* `a` ve `b` kesme sınırları alır (varsayılan $\pm 2$); bu nedenle `std=0.02` için $\pm 2\sigma$ sınırında kesmek `a=-0.04, b=0.04` geçirmeyi gerektirir:

<!--en:e7538756-->
`tf.keras.initializers.TruncatedNormal` yeniden ölçekleme yapmadan $\pm 2\sigma$ sınırında keser (buna karşılık `HeNormal` hedef varyansı tutturmak için kestikten sonra yeniden ölçekler):

<!--en:c81d9fca-->
`nnx.initializers.truncated_normal` kesme sınırlarını $\sigma$ katları cinsinden alır (varsayılan `lower=-2.0, upper=2.0`):

<!--en:3070ac10-->
$\sigma = 0.02$ ile yapılan bir milyon standart normal çekiliş içinde uç ağırlıklar $5\sigma = 0.1$ değerine yaklaşırken kesilmiş normal dağılım $|w| \leq 0.04$ sınırını garanti eder. Kuyrukları kırpmak deneysel standart sapmayı $0.02$ değerinden yaklaşık $0.0176$ değerine düşürür. BERT gibi sabit $\sigma$ kullanan reçeteler bu küçük düşüşü olduğu gibi kabul ederken varyans koruyan şemalar tam hedef varyansı tutturmak için kesme sonrasında yeniden ölçekleme yapar.

<!--en:571b69e3-->
## Özel İlkleyiciler ve Doğrudan Düzenlemeler

<!--en:9cf8b1b0-->
Yerleşik ilkleyiciler bir makalenin veya mimarinin gerektirdiği kuralla örtüşmediğinde kendi ilkleyicimizi yazabilir ya da parametre tensörlerini doğrudan düzenleyebiliriz. Her ikisi de ilgili çerçevenin ilkleyici arayüzü üzerine kurulur:

<!--en:6250ce76-->
Gluon içinde bir ilkleyici, `_init_weight` metodu kendisine verilen diziyi yerinde dolduran bir `init.Initializer` alt sınıfıdır.

<!--en:a1fe1c6a-->
PyTorch içinde bir ilkleyici, bir parametrenin üzerine yerinde yazan bir fonksiyondur.

<!--en:c8d611cc-->
Keras içinde bir ilkleyici `(shape, dtype)` çiftini bir tensöre eşleyen bir nesnedir: `tf.keras.initializers.Initializer` sınıfından alt sınıf türetin ve `__call__` metodunu gerçekleştirin. Ardından katmanlar kendi ilkleyici argümanları üzerinden bu sınıfın bir örneğini kabul eder.

<!--en:aa45a973-->
NNX içinde bir ilkleyici `(key, shape, dtype) -> array` imzasına sahip herhangi bir fonksiyondur.

<!--en:902e89a0-->
### Seçilebilir Kazançlı Kural

<!--en:e90c85b3-->
Şimdi girişte tanımladığımız kazanç parametreli normal kuralı gerçekleştiriyoruz: seçilen herhangi bir $g$ kazancı için ağırlıkları $g/\sqrt{n_\textrm{in}}$ standart sapmasıyla çekin. He ilklemesi $g = \sqrt{2}$ değerine karşılık gelir ve aşağıdaki artık ağ deneylerimiz her bloğun çıktı izdüşümü üzerinde $g = 1$, ($N$ blok için) $g = 1/\sqrt{N}$ ve $g = 0$ seçimlerini de sınayacaktır. Yeniden kullanılabilir tek bir ilkleyici yazmak dört durumun tümünü temiz biçimde çözer.

<!--en:3c1cfdd3-->
Alt sınıf kazancı saklar. Bir Gluon ağırlığının boyutu $(n_\textrm{out}, n_\textrm{in})$ biçimindedir:

<!--en:d2114cd4-->
Fonksiyon `torch.nn.init` geleneğini izler: kendisine verilen tensörün üzerine yazar ve adı bir alt çizgiyle biter. Bir PyTorch ağırlığının boyutu $(n_\textrm{out}, n_\textrm{in})$ biçimindedir:

<!--en:708ae98b-->
Alt sınıf kazancı saklar. Bir Keras çekirdeğinin boyutu $(n_\textrm{in}, n_\textrm{out})$ biçimindedir:

<!--en:a166fe8a-->
Kazancın bir fonksiyonu ilkleyiciyi döndürür. Bir NNX çekirdeğinin boyutu $(n_\textrm{in}, n_\textrm{out})$ biçimindedir:

<!--en:1621841d-->
### Doğrudan Düzenlemeler

<!--en:394186ab-->
Zaman zaman hemen ilkleme sonrasında veya ağırlıkları yükledikten sonra parametre değerlerini doğrudan değiştirmek isteriz. ReLU pozitif türdeş olduğundan on katmanlı dizilimimizde son katmanın ağırlıklarını yarıya indirmek her çıktı aktivasyonunu yarıya indirir ve dolayısıyla çıktı ortalama karesini dörtte birine düşürmelidir.

<!--en:d09c81f1-->
`weight.data()[:] *= 0.5` ifadesi `autograd.record()` dışında alttaki diziyi yerinde düzenler.

<!--en:b59385f9-->
Autograd mekanizmasının bunları reddetmemesi için yaprak `nn.Parameter` tensörleri üzerindeki yerinde düzenlemeleri `with torch.no_grad():` bloğu içine sarın.

<!--en:1ca11600-->
`w.assign(0.5 * w)` ifadesi herhangi bir `GradientTape` dışında `tf.Variable` değişkenini yerinde günceller.

<!--en:f1fbd632-->
`kernel[...] *= 0.5` ifadesi izlenen `nnx.Param` değişkeninin içindeki diziyi yerinde değiştirir.

<!--en:fc0e538e-->
Beklendiği üzere çıktı ortalama karesi tam olarak önceki değerinin dörtte birine düşer.

<!--en:3a31b6a7-->
## Artık Ağların İlklenmesi

<!--en:e05a429d-->
### Bloklar Boyunca Varyans Artışı

<!--en:675db8eb-->
Daha önce, her bir katman tek başına He kuralına uysa bile derin bir artık blok dizisinin ilkleme anında patladığını ileri sürmüştük. Bunu kanıtlamak üzere, bir artık bloğun $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$ hesabını yaptığını göz önüne alalım. :numref:`sec_model_construction` içindeki iki katmanlı gövdeyi, birçok modern artık blokta ve Transformer mimarisinde olduğu gibi ortada dört kat genişletilmiş biçimiyle ele alalım: $d$ genişliğinden $4d$ genişliğine giden bir doğrusal katman, bir ReLU ve $4d$ genişliğinden tekrar $d$ genişliğine dönen doğrusal bir *çıktı izdüşümü*. Tüm ek girdiler sıfırdan başlar. İlk katman, ardından bir ReLU geldiği için He ilklemesini ($g = \sqrt{2}$) kullanırken, çıktı izdüşümü serbest bıraktığımız bir $g$ kazancı için $g/\sqrt{4d}$ standart sapmasını kullanır ($g = 1$, :numref:`sec_numerical_stability` içindeki standart doğrusal katman kuralıdır).

<!--en:666bb71c-->
![Bir artık bloğun her noktasında sinyalin ortalama karesi. He katmanı $m_k$ değerini iki katına çıkarır, ReLU tekrar yarıya indirir ve çıktı izdüşümü $g^2$ ile çarpar. Birim yol $m_k$ değerini gövdenin etrafından taşır ve iki ortalama kare toplam noktasında birbirine eklenir.](../img/bg-res-variance.svg)

<!--en:f9ef1c3c-->
$\mathbf{x}_k$ elemanlarının ortalama karesini $m_k$ ile gösterelim; :numref:`fig_bg_res-variance` bunu blok boyunca izler. İlk doğrusal katmandan geçmek $m_k$ değerini iki katına çıkarır, ReLU ise tekrar yarıya indirerek $m_k$ düzeyine döndürür (:numref:`subsec_he_init`). Ardından çıktı izdüşümü ortalama kareyi $4d \cdot g^2/(4d) = g^2$ çarpanıyla ölçekler; dolayısıyla $f_k(\mathbf{x}_k)$ gövde çıktısının ortalama karesi $g^2 m_k$ olur. Şimdi kritik adıma geliyoruz: çıktı izdüşümünün ağırlıkları sıfır ortalamalı ve $\mathbf{x}_k$ vektöründen bağımsız olduğundan, $f_k(\mathbf{x}_k)$ gövde çıktısı $\mathbf{x}_k$ atlama sinyaliyle ilintisizdir. Bu nedenle ortalama kareleri doğrudan toplanır:

<!--en:9558c174-->
$g \neq 0$ olduğu sürece her blok, aktivasyon ortalama karesini $1 + g^2 > 1$ çarpanıyla büyütür. $g = 1$ seçildiğinde her blok varyansı iki katına çıkarır; dolayısıyla $N$ blok boyunca aktivasyon standart sapması $2^{N/2}$ oranında büyür: 2 blok sonunda $2\times$, 8 blok sonunda $16\times$ ve 32 blok sonunda $65{,}536\times$. Her bir katman tek katman varyans kuralına uysa da bu yerel kural her blokta girdiyi geri ekleyen atlama bağlantısını görmediği için ağ bir bütün olarak patlar.

<!--en:041f0e21-->
### Çıktı İzdüşümünü Küçültme

<!--en:071c6ddb-->
$N$ blok boyunca blok başına çarpan birikerek $(1 + g^2)^N$ değerine ulaşır. Bu nedenle aktivasyonları keyfi derinlikte iyi ölçeklenmiş tutmak, $N$ büyüdükçe $g$ kazancını küçültmeyi gerektirir. $g^2 = 1/N$ seçerek her gövdenin çıktı izdüşümünü $1/\sqrt{N}$ oranında ölçeklemek bu birikimli artışı temiz biçimde sınırlar:

<!--en:647ea4c7-->
çünkü $(1 + 1/N)^N$ dizisi monoton artarak $e$ sayısına yakınsar. Böylece aktivasyon standart sapması derinlikten bağımsız olarak en fazla $\sqrt{e} \approx 1.65$ kat büyür (2 blok sonunda $1.5$, 8 blok sonunda $1.60$ ve 32 blok sonunda $1.64$). Aynı $1/\sqrt{N}$ ölçeklemesi uygulamada yaygın biçimde kullanılır: örneğin GPT-2 :cite:`Radford.Wu.Child.ea.2019`, her bir artık *dalın* çıktı izdüşümünün başlangıç standart sapmasını $1/\sqrt{N}$ oranında küçültür; burada $N$ ağdaki toplam artık dal sayısıdır. GPT-2 blokları girdilerini normalleştirdiği için artış çarpımsal değil toplamsaldır (bkz. alıştırmalar) ve aynı ölçekleme bu toplamı sınırlı tutar. Fixup :cite:`Zhang.Dauphin.Ma.2019` ise hiç normalleştirme katmanı içermeyen artık ağlar için bu tür derinliğe bağlı bir ölçekleme türetir.

<!--en:688036a4-->
### Sıfır Çıktı İzdüşümleri

<!--en:d2050dd3-->
Bu fikri uç noktasına taşıyıp $g = 0$ seçersek ne olur? İlk bakışta sıfırla ilkleme tehlikeli görünür: *her* ağırlığı sıfırlamak tüm gizli birimleri sonsuza dek özdeş simetri tuzağına hapseder (:numref:`sec_numerical_stability`). Her artık gövdenin *yalnızca* çıktı izdüşümünü sıfırlamak ise bambaşka bir durumdur. Sıfırıncı adımda her gövde sıfır üretir; dolayısıyla her blok tam bir birim dönüşüm gibi davranır ve derinlik eğitim sırasında kademeli olarak devreye girerken tüm ağ başlangıçta düzgün bir davranış sergiler. Simetri öğrenmeyi hiçbir zaman dondurmaz, çünkü gövdenin ilk katmanı rastgele ağırlıklarını korur: ilk geri yayılımda çıktı izdüşümü (ReLU girdileri sıfırdan farklı olduğu için) sıfırdan farklı bir gradyan alarak hemen sıfırdan uzaklaşır ve ikinci adımdan itibaren gradyanlar ilk katmana da serbestçe akar. :numref:`fig_bg_zero-out-proj` bu üç aşamayı ortaya koyar ve tüm ağırlıkların sıfırlanması tuzağıyla karşılaştırır.

<!--en:4fa35449-->
![Bir artık gövdenin yalnızca $W_{\mathrm{out}}$ çıktı izdüşümünü sıfırlamak. İlk ileri geçişte gövde $f = 0$ üretir, bu yüzden blok birim dönüşümdür; ancak $\mathbf{h}$ gizli aktivasyonları sıfırdan farklıdır. Dolayısıyla ilk geri geçiş, gövde çıktısına ulaşan gradyan $\boldsymbol{\delta}$ olmak üzere $W_{\mathrm{out}}$ matrisine sıfırdan farklı $\boldsymbol{\delta}\mathbf{h}^\top$ gradyanını verirken $W_{\mathrm{in}}$ hiç gradyan almaz. Bir sonraki adımdan itibaren her iki katman da eğitilir. Alt satır: her iki katman da sıfırlandığında $\mathbf{h} = 0$ olur ve hiçbir katman asla gradyan alamaz.](../img/bg-zero-out-proj.svg)

<!--en:2bd65afb-->
Sıfırla ilklenen dalların belirgin bir tarihsel çizgisi vardır. :citet:`Goyal.Dollar.Girshick.ea.2017`, ResNet modellerini büyük mini yığınlarla eğitmek için her artık bloğun son ölçek çarpanını sıfırladı. Fixup, sıfır çıktı izdüşümlerini derinliğe bağlı ölçeklemesiyle birleştirir. Daha sonraki çalışmalar ise sıfır matrisini her dalda sıfırdan başlayan tek bir öğrenilebilir skalerle değiştirir :cite:`De.Smith.2020,Bachlechner.Majumder.Mao.ea.2021`.

<!--en:f4419e59-->
### Derinlik Boyunca Varyansın Ölçülmesi

<!--en:9f32ca44-->
Şimdi her üç öngörüyü deneysel olarak sınıyoruz. `WideResidualBlock`, genişletme katmanında $\sqrt{2}$ kazancını ve çıktı izdüşümünde yapılandırılabilir bir `out_gain` değerini kullanan özel kazanç ölçekli normal ilkleyicimizle $d \to 4d \to d$ artık bloğumuzu gerçekleştirir:

<!--en:f6b03778-->
Ardından `std_across_depth`, genişliği 64 olan `num_blocks` adet bloktan oluşan bir dizi kurar, içeriye 256 adet $\mathcal{N}(0, 1)$ girdisi verir ve hem girdide hem de her blok sonrasında aktivasyon standart sapmasını izler:

<!--en:b7b94990-->
Her üç kazanç planını karşılaştırıyoruz: ölçeklenmemiş ($g = 1$), ölçeklenmiş ($g = 1/\sqrt{N}$) ve sıfır ($g = 0$). $N = 2, 8, 32$ için son standart sapmaları yazdırıp $N = 32$ için tam derinlik profilini çizdiriyoruz:

<!--en:49d922c0-->
Deneysel eğriler çözümlememizi doğrular. Ölçeklenmemiş blok dizisi her blokta yaklaşık $\sqrt{2}$ oranında büyüyerek (logaritmik ölçekte düz bir doğru) 32 blok sonunda yaklaşık 20 000 ile 200 000 arasına ulaşır (rastgele pozitif çarpanların çarpımı, ortancası ortalamasının karekökünün altında kalan sağa çarpık bir dağılım ürettiğinden tekil çalıştırmaların çoğu kuramsal $\sqrt{\mathbb{E}[m_{32}]} = 65{,}536$ değerinin biraz altında kalır). Başlangıç aktivasyonları daha şimdiden on binler mertebesindeyken ölçeklenmemiş diziyi eğitmeye çalışmanın pek anlamı yoktur. Buna karşılık $1/\sqrt{N}$ ile ölçeklenmiş dizi her derinlikte 1.4 ile 1.9 arasında rahatça kalarak 1.5–1.65 öngörümüzle örtüşür; çıktı izdüşümlerini sıfırlamak ise standart sapmayı 32 bloğun tamamı boyunca 1 değerinde sabit tutar.

<!--en:86496eb7-->
Bunun gibi hızlı bir ileri geçiş tanısı çalıştırmak, eğitimde GPU zamanı harcamadan önce hatalı ilklemeleri anında yakalar. Yine de bu kontrolün, eğitim başladıktan sonra $1/\sqrt{N}$ ölçeklemesinin mi yoksa sıfırla ilklemenin mi daha hızlı optimize edileceğini söyleyemeyeceğine dikkat edin: her ikisi de sıfırıncı adımda sinyal ölçeğini korur ve yalnızca artık dalların başlangıçta etkin olup olmaması ya da ilk birkaç güncellemede uyanması bakımından ayrılır.

<!--en:b1cb85bb-->
Son olarak, ilklemenin yalnızca sıfırıncı adımı denetlediğini unutmayın. Gradyan adımları ağırlıkları güncelledikçe tek başına ilklemedeki hiçbir mekanizma aktivasyonların iyi ölçeklenmiş kalmasını garanti etmez; normalleştirme katmanları (:numref:`sec_batch_norm`) tam bu noktada devreye girer.

<!--en:30ac03ff-->
## Özet

<!--en:1d69c352-->
Çerçevelerin varsayılan ilkleyicileri He ilklemesini kullanmaz; bu nedenle normalleştirme katmanı bulunmayan derin ağlar açık ilkleme gerektirir (yapıcı argümanları, ağaç genelinde geri çağrılar veya doğrudan yerinde düzenlemeler yoluyla uygulanır) ve budanmış normal dağılımlar büyük modellerde nadir aşırı aykırı değerleri önler. En önemlisi, katman başına varyans kuralları (:numref:`sec_numerical_stability`) artık mimariler için yeterli değildir: her bloğun gövdesini girdisine geri eklemek aktivasyon ortalama karesini $1 + g^2$ ile çarpar ve $g = 1$ seçiminde blok başına $\sqrt{2}$ oranında patlamaya yol açar. Her bloğun çıktı izdüşümünü $1/\sqrt{N}$ ile ölçeklemek aktivasyon artışını herhangi bir $N$ derinliği için $\sqrt{e}$ ile sınırlar; çıktı izdüşümünü sıfırlamak ise ağı simetri tuzağına düşürmeden her bloğu birim dönüşüm olarak başlatır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:0b8f0959-->
1. **Budanmış normal dağılım.** $\pm 2\sigma$ sınırında budanmış bir normal dağılım için: bu kesim çekilen örneklerin hangi kesrini atar ve standart sapmayı ne kadar küçültür? Her iki büyüklüğün de temel kapalı bir formu yoktur; ikisini de standart normal yoğunluk ve dağılım fonksiyonları cinsinden ifade edin ve tablolaştırılmış değerleri kullanarak hesaplayın. Standart sapmayı :numref:`subsec_truncated_normals` içindeki gösterimin yazdırılan çıktısıyla, atılan kesri ise düz normal çekilişte $\pm 2\sigma$ dışına düşen elemanları sayarak doğrulayın.

<!--en:e7513012-->
2. [code] **Normalleştirilmiş girdiler.** Birçok artık ağ her gövdenin girdisini normalleştirir: gövde, $\mathbf{x}_k$ yerine her örnek için $\mathbf{x}_k$ elemanlarının karekök ortalama karesi $r_k$ olmak üzere $\mathbf{x}_k / r_k$ değerini okur.
    1. Gövde çıktısının $\mathbf{x}_k$ ölçeği ne olursa olsun $g^2$ ortalama karesine sahip olduğunu ve $m_0 = 1$ iken $N$ blok sonundaki ortalama karenin $1 + N g^2$ olduğunu gösterin. Derinlikle artış hızı bu bölümdeki normalleştirilmemiş bloklarla karşılaştırıldığında nasıldır?
    1. Hangi kazanç değeri her $N$ için blok dizisinin sonundaki ortalama kareyi 2 değerine eşit tutar? Bunu GPT-2'nin ölçeklemesiyle karşılaştırın.
    1. Normalleştirmeyi `WideResidualBlock` sınıfına ekleyin, $N = 32$ değerinde $g = 1$ ve $g = 1/\sqrt{N}$ için derinlik boyunca standart sapmayı ölçün ve sonuçları hem kendi öngörülerinizle hem de :numref:`subsec_variance_across_depth` içindeki ölçülen grafikle karşılaştırın.

<!--en:8ea92892-->
3. [code] **Kaiming ilklemesi.** :numref:`subsec_he_init` içindeki tekdüze ve normal Kaiming (He) ilkleyicilerini, kazancı
   `'relu'` ile
   `'linear'` arasında değiştiren açık bir `nonlinearity` argümanıyla gerçekleştirin.
    1. Her ikisini de 512 girdili ve 256 çıktılı bir katmanın ağırlığı üzerinde ortalama, standart sapma ve değer aralığı bakımından kontrol edin: normal ilkleyiciyi bu bölümdeki ölçeklenmiş normal ilkleyiciyle, tekdüze ilkleyiciyi ise öngörülen sınırı ve standart sapmasıyla karşılaştırın. Değer aralığındaki olası farkları açıklayın.
    1. Normal ilkleyicinizi, her bloğun her iki katmanında da `'relu'` kazancını kullanarak :numref:`subsec_variance_across_depth` içindeki blok dizisine uygulayın. Her bloğun ortalama kareyi hangi çarpanla çarpacağını öngörün ve bunu :numref:`subsec_variance_across_depth` içindeki grafiğe eklenen ölçüm eğrisiyle kontrol edin.

    *CMU 10-714, [Ödev 2](https://github.com/dlsyscourse/hw2) ve [Ödev 4](https://github.com/dlsyscourse/hw4) kapsamından uyarlanmıştır.*

<!--en:87579008-->
4. [code] **Derinlik boyunca gradyanlar.** ● Bir bloktan geçen geri yayılım, gradyanı $\mathbf{x} \mapsto \mathbf{x} + f(\mathbf{x})$ dönüşümünün devrik Jacobi matrisiyle çarpar.
    1. Bu bölümdeki yürütümü geri yayılım için tekrarlayın. Geri yayılım her katmanın girdileri yerine çıktıları üzerinden toplama yapsa da gövdenin gradyanın ortalama karesini $g^2$ ile çarptığını ve böylece her bloğun onu yine $1 + g^2$ ile çarptığını gösterin.
    1. $N = 32$ değerinde üç kazanç seçimi için bu öngörüyü doğrulayın: blok dizisinin çıktılarının toplamının girdisine göre gradyanını hesaplayın ve ortalama karesini çıktıdaki gradyanın ortalama karesiyle karşılaştırın.

<!--en:4e24f4d9-->
5. [code] **Veriye dayalı kalibrasyon.** ● :numref:`subsec_variance_across_depth` içindeki blok dizisini ölçeklenmemiş kazanç seçimiyle ilkleyin, ardından birim varyanslı girdilerden oluşan tek bir mini yığın üzerinde blok blok kalibre edin. Sırayla her blok için mini yığını o bloğa kadar ileri geçirin, $f_k(\mathbf{x}_k)$ gövde çıktısının standart sapmasını ölçün ve bu standart sapma $1/\sqrt{N}$ olacak biçimde bloğun çıktı izdüşümünü yeniden ölçekleyin. Bu yöntem, :citet:`Mishkin.Matas.2016` çalışmasında önerilen katman sıralı birim varyanslı ilklemeyi bir artık blok dizisine uyarlar.
    1. Blokların neden tek bir ileri geçişten hep birlikte değil de sırayla kalibre edilmesi gerektiğini açıklayın.
    1. Kalibrasyonun neden $\mathbf{x}_k + f_k(\mathbf{x}_k)$ blok çıktısını değil de gövde çıktısını hedeflediğini açıklayın.
    1. Kalibre edilmiş blok dizisinin sonundaki standart sapmayı öngörün. Kalibre edilmiş derinlik-standart sapma eğrisini ölçeklenmiş kazanç seçiminin eğrisinin yanına çizin ve aradaki farkı açıklayın.

<!--en:c9cd8213-->
[Tartışmalar](https://d2l.discourse.group/t/36754)

<!--en:63ca25c0-->
Parametre İlkleme<br>**çerçeve varsayılanları · ağaç genelinde ilkleyiciler · kesilmiş normal dağılımlar · artık varyans $(1 + g^2)^N$ · $1/\sqrt{N}$ ve sıfır ölçekleme**

<!--en:ead987e9-->
::: {.slide title="Katman Başına He İlklemesi ResNet'lerde Neden Yine Patlar?"}

<!--en:4bb8ae0b-->
[Artık İlkleme Paradoksu]{.kicker}

<!--en:9f7049f6-->
- **Toplamsal atlama bağlantıları:** Her artık blok $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$ toplamını hesaplar.

<!--en:99a6e699-->
- **İlintisiz varyanslar toplanır:** Hem $\mathbf{x}_k$ hem de $f_k(\mathbf{x}_k)$ birim ortalama kareye sahip ve ilintisiz olduğunda toplamlarının ortalama karesi **iki katına** çıkar (blok başına $2\times$ varyans).

<!--en:0950e4cd-->
- **Derinlikle üstel patlama:** $N = 32$ artık blok boyunca aktivasyon standart sapması daha $0$. adımda $2^{32/2} = 2^{16} = 65{,}536\times$ katlanır.

<!--en:3d87873d-->
::: {.slide title="Varsayılan İlkleyiciler He İlklemesini Kullanmaz" only="pytorch"}

<!--en:c9f9870b-->
[Varsayılanlar Derin ReLU Dizilimlerini Neden Çökertir?]{.kicker}

<!--en:3f3a2187-->
- **ReLU katmanı başına varsayılan varyans çarpanı ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `nn.Linear` katmanı $U(\pm 1/\sqrt{n_{\text{in}}})$ çektiğinden $\sigma^2 = \frac{1}{3n_{\text{in}}}$ olur ve her katman ortalama kareyi $\frac{1}{6}$ ile çarpar (10 katman sonunda $6^{-10} \approx 1.7 \times 10^{-8}$).

<!--en:0324cefa-->
- **He ilklemesi** ($\sigma^2 = 2/n_{\text{in}}$) çarpanı tam olarak $1$ değerinde tutar.

<!--en:48656355-->
::: {.slide title="Varsayılan İlkleyiciler He İlklemesini Kullanmaz" only="tensorflow"}

<!--en:c9f9870b-2-->
[Varsayılanlar Derin ReLU Dizilimlerini Neden Çökertir?]{.kicker}

<!--en:667b5732-->
- **ReLU katmanı başına varsayılan varyans çarpanı ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `Dense` katmanı Glorot düzgün dağılımını kullanır; $n_{\text{in}} = n_{\text{out}}$ iken bu seçim $\sigma^2 = \frac{1}{n_{\text{in}}}$ ve $\frac{1}{2}$ çarpanı verir (10 katman sonunda $2^{-10} \approx 9.8 \times 10^{-4}$).

<!--en:0324cefa-2-->
- **He ilklemesi** ($\sigma^2 = 2/n_{\text{in}}$) çarpanı tam olarak $1$ değerinde tutar.

<!--en:d12b2438-->
::: {.slide title="Varsayılan İlkleyiciler He İlklemesini Kullanmaz" only="jax"}

<!--en:c9f9870b-3-->
[Varsayılanlar Derin ReLU Dizilimlerini Neden Çökertir?]{.kicker}

<!--en:97d082c1-->
- **ReLU katmanı başına varsayılan varyans çarpanı ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `nnx.Linear` katmanı $\sigma^2 = \frac{1}{n_{\text{in}}}$ ile LeCun normal dağılımını kullanır; dolayısıyla her katman ortalama kareyi $\frac{1}{2}$ ile çarpar (10 katman sonunda $2^{-10} \approx 9.8 \times 10^{-4}$).

<!--en:0324cefa-3-->
- **He ilklemesi** ($\sigma^2 = 2/n_{\text{in}}$) çarpanı tam olarak $1$ değerinde tutar.

<!--en:cdc8aaf7-->
::: {.slide title="Varsayılan İlkleyiciler He İlklemesini Kullanmaz" only="mxnet"}

<!--en:c9f9870b-4-->
[Varsayılanlar Derin ReLU Dizilimlerini Neden Çökertir?]{.kicker}

<!--en:2e2cb1d0-->
- **ReLU katmanı başına varsayılan varyans çarpanı ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `nn.Dense` katmanı $U(-0.07, 0.07)$ çeker; bu da $256$ genişliğinde $0.21$ çarpanı verir (10 katman sonunda $\approx 1.6 \times 10^{-7}$).

<!--en:0324cefa-4-->
- **He ilklemesi** ($\sigma^2 = 2/n_{\text{in}}$) çarpanı tam olarak $1$ değerinde tutar.

<!--en:97915821-->
::: {.slide title="10 Katmanlı Modül Ağacına He İlklemesi Uygulama"}

<!--en:40fcfc2c-->
[Ağaç Genelinde İlkleme]{.kicker}

<!--en:3327a490-->
- He ilklemesini ($\sigma = \sqrt{2 / n_{\text{in}}}$) uygulamak üzere modül ağacını dolaşmak 10 katmanlı bir ReLU diziliminin çıktı ortalama karesini bir mertebesine geri getirir.

<!--en:6c981907-->
::: {.slide title="He İlklemesini Uygulamak İçin Ağacı Dolaşma"}

<!--en:40fcfc2c-2-->
[Ağaç Genelinde İlkleme]{.kicker}

<!--en:bc871219-->
::: {.slide title="Kesilmiş Normal Dağılımlar Başlangıç Aykırı Değerlerini Önler"}

<!--en:2e227be1-->
[Büyük Ölçekte Kuyruk Çekilişlerini Sınırlama]{.kicker}

<!--en:50d85ee0-->
- $10^8$ ağırlık genelinde bir Gauss dağılımı onlarca $>5\sigma$ aykırı değeri üretir. BERT ve ViT, $\pm 2\sigma$ dışındaki örnekleri yeniden çeken **kesilmiş normal dağılım** kullanır (standart sapma $\approx 0.88\times$):

<!--en:b382ea61-->
::: {.slide title="Kazanç Parametreli Özel İlkleyici Yazma" only="pytorch,mxnet"}

<!--en:b3fa61f9-->
[Özel İlkleyici Arayüzü]{.kicker}

<!--en:65b4a3cf-->
- $\sigma = g / \sqrt{n_{\text{in}}}$ standart sapmalı, yeniden kullanılabilir bir normal ilkleyici gerçekleştiriyoruz (ağırlıklar `(n_out, n_in)` olarak saklanır):

<!--en:3c28b707-->
::: {.slide title="Kazanç Parametreli Özel İlkleyici Yazma" only="tensorflow,jax"}

<!--en:b3fa61f9-2-->
[Özel İlkleyici Arayüzü]{.kicker}

<!--en:aef389a6-->
- $\sigma = g / \sqrt{n_{\text{in}}}$ standart sapmalı, yeniden kullanılabilir bir normal ilkleyici gerçekleştiriyoruz (çekirdekler `(n_in, n_out)` olarak saklanır):

<!--en:9de1d271-->
::: {.slide title="Parametre Tensörlerini Doğrudan Yerinde Düzenleme"}

<!--en:f4dd4886-->
[Doğrudan Ağırlık İşleme]{.kicker}

<!--en:32be834a-->
Parametre tensörlerini doğrudan yerinde yeniden ölçekleyebilir veya düzenleyebiliriz. ReLU pozitif türdeş olduğundan son katmanın ağırlıklarını yarıya indirmek çıktı ortalama karesini dörtte birine düşürür:

<!--en:52e8d812-->
::: {.slide title="Artık Blok Boyunca Varyans Büyümesini Türetme"}

<!--en:c82ffbad-->
[Artık Blok Varyans Çözümlemesi]{.kicker}

<!--en:5cb33b84-->
1. **Genişletme + ReLU girdi ölçeğini korur:** $d \to 4d$ He katmanı ($\text{Var} = 2/d$) ortalama kareyi $2m_k$ değerine ikiye katlar ve ReLU onu tekrar $m_k$ değerine yarıya indirir.

<!--en:1e112da2-->
2. **Çıktı izdüşümü $g^2$ ile ölçekler:** $4d \to d$ izdüşümü ($\text{Var} = g^2/(4d)$) gövde ortalama karesini $g^2 m_k$ yapar.

<!--en:024d4efc-->
3. **İlintisiz atlama ve gövde toplanır:** $\mathbb{E}[\mathbf{x}_k^\top f_k(\mathbf{x}_k)] = 0 \implies m_N = (1 + g^2)^N m_0$.

<!--en:7fb08e55-->
::: {.slide title="N Derinlikli Artık Dizilimler İçin Üç Kazanç Takvimi"}

<!--en:44f46334-->
[Derinlik Boyunca Birikimi Denetleme]{.kicker}

<!--en:125ac519-->
- **Ölçeksiz ($g = 1$):** Blok başına varyansı ikiye katlar ($m_N = 2^N m_0$) ve $N = 32$ derinlikte aktivasyon standart sapmasını $2^{16} = 65{,}536\times$ şişirir.

<!--en:e701b842-->
- **Derinlik ölçekli ($g = 1/\sqrt{N}$, GPT-2):** Blok başına varyansı $1 + 1/N$ ile çarparak $m_N \le e\,m_0$ sınırını koyar ($\text{std} \le \sqrt{e} \approx 1.65\times$).

<!--en:6f339093-->
- **Sıfır ilklemeli ($g = 0$, Fixup):** Her artık bloğu tam birim dönüşüm olarak başlatır ($m_N = m_0$, $\text{std} = 1.00\times$).

<!--en:685cfc63-->
::: {.slide title="1/√N ile Ölçekleme Büyümeyi Her Derinlikte Neden √e ile Sınırlar?"}

<!--en:ccee0831-->
[GPT-2 Artık Ölçekleme Kuralı]{.kicker}

<!--en:10773cc4-->
- **Derinlikten bağımsız sınır:** $(1 + 1/N)^N \nearrow e$ olduğundan model ister 8, ister 32, ister 1000 bloğa sahip olsun aktivasyon standart sapması girdi ölçeğinin $\sqrt{e} \approx 1.65\times$ katını hiçbir zaman aşmaz.

<!--en:7c37133f-->
- **Uygulamadaki kullanımı:** GPT-2 her artık dalın çıktı izdüşümünün başlangıç standart sapmasını $1/\sqrt{N}$ oranında küçültür.

<!--en:781f5f9d-->
::: {.slide title="Çıktı İzdüşümlerini Sıfırlamak Simetri Tuzağından Neden Kaçınır?"}

<!--en:75f1be44-->
[Sıfır Çıktı İzdüşümleri (g = 0)]{.kicker}

<!--en:0c83a622-->
- **Adım 0 (birim ağ):** *Yalnızca* çıktı izdüşümünü sıfırlamak ($\mathbf{W}_{\text{out}} = \mathbf{0}$), birim varyansla $\mathbf{x}_{k+1} = \mathbf{x}_k$ olsun diye $f_k(\mathbf{x}_k) = \mathbf{0}$ yapar.

<!--en:ed7d43e8-->
- **Adım 1 geri geçişi (sıfırı kırma):** Genişletme katmanı ($d \to 4d$) rastgele He ağırlıklarına sahip olduğundan ReLU sonrası $\mathbf{h}_k$ aktivasyonları sıfırdan farklı ve birbirinden ayrıdır.

<!--en:560efa37-->
- **Anında uyanma:** $\nabla_{\mathbf{W}_{\text{out}}} L = (\nabla_{\mathbf{x}_{k+1}} L)\mathbf{h}_k^\top \neq \mathbf{0}$ gradyanı adım 1'de $\mathbf{W}_{\text{out}}$ matrisini günceller; böylece adım 2'den itibaren gradyanlar gövdenin içine akar.

<!--en:23468837-->
::: {.slide title="Yapılandırılabilir Çıktı Kazançlı WideResidualBlock"}

<!--en:5e7332f1-->
[Deney Düzeni]{.kicker}

<!--en:ca2d0705-->
Her üç planı, genişletme katmanında He ilklemesi ($g = \sqrt{2}$) ve çıktı izdüşümünde `out_gain` kullanan bir $d \to 4d \to d$ artık bloğu (`WideResidualBlock`, genişlik $d = 64$) üzerinde sınıyoruz:

<!--en:cc2c4972-->
::: {.slide title="Derinlik Boyunca Aktivasyon Standart Sapmasını Ölçme"}

<!--en:70e4f6ac-->
[İleri Geçiş Tanısı]{.kicker}

<!--en:7901f818-->
`std_across_depth`, genişliği $d = 64$ olan `num_blocks` adet bloğu üst üste dizer, 256 adet $\mathcal{N}(0, 1)$ vektöründen oluşan bir mini yığın verir ve her bloktan sonra deneysel standart sapmayı kaydeder:

<!--en:94131e87-->
::: {.slide title="32 Artık Blok Boyunca Deneysel Doğrulama"}

<!--en:24d6ce89-->
[Kuram ve Ölçüm Buluşması]{.kicker}

<!--en:bd9175e1-->
$N \in \{2, 8, 32\}$ blok üzerinde $g = 1$, $1/\sqrt{N}$ ve $0$ değerlerini ölçmek $(1+g^2)^N$ bağıntısını doğrular:

<!--en:81229fdc-->
- **Her zaman 0. adım ileri geçiş kontrolü yapın:** yeni bir mimariden geçirilen birim varyanslı tek bir yığın, varyans patlamasını milisaniyeler içinde yakalar.

<!--en:36c90c3c-->
::: {.slide title="Kavram Kontrolü: İlkleme ve Artık Ölçekleme"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:4f7fedec-->
Şu üç ilkleme senaryosu için varyans çarpanlarını hesaplayın:

<!--en:3355259e-->
1. 10 katmanlı bir ReLU MLP ($256 \to 256$, ek girdisiz), $\mathcal{U}(-1/\sqrt{n_{\text{in}}}, 1/\sqrt{n_{\text{in}}})$ ilkleyicisini kullanıyor. Her katman aktivasyon ortalama karesini hangi çarpanla çarpar ve 10 katman sonunda ne olur?

<!--en:0c1c1141-->
2. Bir ilkleyici $\mathcal{N}(0, \sigma^2)$ dağılımından örnek çekiyor, $\pm 2\sigma$ sınırında buduyor (bu işlem standart sapmayı $0.88$ çarpanıyla küçültür) ve son standart sapma $\sigma = 0.02$ olacak biçimde yeniden ölçekliyor. Yeniden ölçekleme sonrasında olası en büyük $|w|$ büyüklüğü nedir?

<!--en:ebce58c3-->
3. $N = 100$ artık blok sonundaki ortalama kareyi girdi ortalama karesinin $3\times$ katı içinde tutan en büyük çıktı izdüşümü kazancı $g$ nedir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:c774da1f-->
1. **Katman başına $\frac{1}{6}$ (10 katman sonunda $6^{-10} \approx 1.7 \times 10^{-8}$):** $\text{Var}(w) = \frac{1}{3 n_{\text{in}}}$ varyansı $\frac{1}{3}$ oranında ölçekler, ReLU ise yarıya indirerek $\frac{1}{6}$ değerine düşürür.

<!--en:f2eadc11-->
2. **$|w|_{\max} = \frac{2\sigma}{0.88} \approx 2.27\sigma = 0.0455$:** Yeniden ölçekleme $\pm 0.04$ kesme sınırını $0.88$ değerine böler.

<!--en:547ac629-->
3. **$g \le \sqrt{3^{1/100} - 1} \approx \sqrt{\ln(3)/100} \approx 0.105$** ($1/\sqrt{100} = 0.10$ değerine yakındır; bu değer $1.01^{100} \approx 2.70$ verir).

<!--en:efdf9274-->
::: {.slide title="Özet: Parametre İlkleme"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:f2767a5e-->
- **Tek katman ve ağaç genelinde ilkleme:** Modül ağacı boyunca uygulanan $\sigma = g/\sqrt{n_{\text{in}}}$ (ReLU için $g = \sqrt{2}$) derin sinyal sönümlenmesini önler; budanmış normal dağılımlar $>2\sigma$ aykırı değerlerini kırpar.

<!--en:1e256ed2-->
- **Artık varyans birikimi:** $m_{k+1} = (1 + g^2)m_k \implies m_N = (1 + g^2)^N m_0$, $g = 1$ olduğunda $2^N$ hızıyla patlar.

<!--en:554487e1-->
- **Artık dal ölçeklemesi:** Çıktı izdüşümü kazancını $g = 1/\sqrt{N}$ yapmak standart sapma artışını $\sqrt{e} \approx 1.65\times$ ile sınırlarken, $g = 0$ tam bir birim dönüşüm olarak başlar.
