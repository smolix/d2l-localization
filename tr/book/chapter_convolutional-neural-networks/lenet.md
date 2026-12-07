<!--en:6e254baa-->
# LeNet

<!--en:629af925-->
Artık bir evrişimli sinir ağının tüm yapı taşları elimizde: evrişim katmanları (:numref:`sec_conv_layer`), dolgu ve adım aralığı (:numref:`sec_padding`), çoklu kanallar (:numref:`sec_channels`) ve ortaklama (:numref:`sec_pooling`). Şimdi bunları eksiksiz bir görüntü sınıflandırıcısında bir araya getirme ve önceki savlarımızı sınama zamanı: iki boyutlu uzamsal yapıyı korumak, gerçekten standart bir MLP'den daha üstün performans sağlar mı?

<!--en:59500680-->
Temel ölçütümüz, Fashion-MNIST üzerinde 30 dönem sonunda yaklaşık %87 doğrulama doğruluğuna ulaşan :numref:`sec_mlp-implementation` içindeki MLP modelidir. MLP her görüntüyü 784 sırasız sayıdan oluşan bir vektöre düzleştirirken (:numref:`sec_why-conv`), bir CNN piksel ızgarasını korur ve her uzamsal konumda paylaşılan yerel çekirdekler uygular. İki mimariyi adil biçimde karşılaştırmak için CNN modelimizi aynı çapraz entropi kaybı, SGD optimize edicisi ve 30 dönemlik bütçeyle eğitiyoruz. Tek bir doğruluk değeri hiçbir zaman hikâyenin tamamını anlatmadığından, ilk evrişim katmanının öğrendiği filtreleri de inceleyecek ve CNN'nin avantajının nereden kaynaklandığını doğrulamak için pikselleri karıştırılmış görüntüler üzerinde kontrollü bir deney yürüteceğiz.

<!--en:87a8f03e-->
Gerçekleştireceğimiz mimari, adını el yazısı rakamları tanımak üzere bu ağı AT&T Bell Labs'teki meslektaşlarıyla birlikte geliştiren Yann LeCun'dan alan *LeNet* modelidir :cite:`LeCun.Bottou.Bengio.ea.1998`. Bu mimari, geriye yayılımla eğitilen en erken uçtan uca evrişimli ağlardan biriyle başlayan on yıllık bir araştırmanın zirvesini temsil ediyordu :cite:`LeCun.Boser.Denker.ea.1989`. 1998 yılına gelindiğinde LeNet-5, el yazısı rakamlarda %1 değerinin altında hata oranlarına ulaşarak o dönemde makine öğrenmesine hakim olan destek vektör makineleriyle boy ölçüşür hale geldi ve çeşitli türevleri banka çekleri ile ATM para yatırma işlemlerindeki el yazısı tutarları okumak için ticari olarak kullanıma alındı. LeNet, uçtan uca öğrenilen bir ağın özenle elle tasarlanmış görü hatlarının yerini alabileceğine dair erken ve ikna edici bir kanıt sundu.

<!--en:83a13027-->
## LeNet Mimarisi

<!--en:3c5b9eb4-->
Üst düzeyden bakıldığında LeNet, :numref:`img_lenet` içinde gösterildiği gibi net biçimde iki aşamaya ayrılır: iki evrişim bloğundan oluşan bir *evrişim kodlayıcısı* ve ardından üç tam bağlı katmandan oluşan bir *yoğun sınıflandırma başlığı*.

<!--en:b734da0c-->
![Tek bir $28\times28$ Fashion-MNIST görüntüsü üzerinde, öznitelik haritaları ölçekli çizilmiş olarak LeNet içindeki veri akışı. Her gölgeli pencere, bir sonraki katmanda işaret ettiği koyu birimi üretir. Üç tam bağlı katmanın sırasıyla 120, 84 ve 10 çıktısı vardır.](../img/lenet.svg)

<!--en:9c8ccaf1-->
Her evrişim bloğu, bir $5\times5$ evrişim katmanı ve sigmoid aktivasyonunu, adım aralığı 2 olan bir $2\times2$ ortalama ortaklama katmanıyla eşleştirir. İlk evrişim katmanı 6 kanal, ikincisi ise 16 kanal üretir.

<!--en:e1eac88f-->
Kodlayıcı çıktısı, kanallar başta olacak biçimde `(batch_size, channels, height, width)` şeklindedir.

<!--en:faa798a0-->
Kodlayıcı çıktısı, kanallar sonda olacak biçimde `(batch_size, height, width, channels)` şeklindedir.

<!--en:2385e032-->
Evrişim kodlayıcısını yoğun bloğa bağlamak için, her örneğin uzamsal öznitelik haritalarını tek bir vektöre düzleştirerek mini yığındaki her örnek için bir satır içeren iki boyutlu bir matris elde ederiz. Ardından üç tam bağlı katman, tıpkı softmax regresyonunda olduğu gibi, bu vektörü 120 ve 84 gizli birim üzerinden her sınıfa bir tane karşılık gelecek biçimde 10 çıktı logitine izdüşürür.

<!--en:918076a4-->
Buradaki ağ, LeNet-5'in bire bir tarihsel kopyası değil, standart eğitsel sürümüdür. Bu sürüm, 1998 yılındaki ağın ardışık evrişim ve ortaklama yapısının yanı sıra katman genişliklerini (6, 16, 120 ve 84) korurken, günümüzde nadiren kullanılan eski ayrıntıları (ölçeklenmiş $\tanh$ aktivasyonu, öğrenilebilir ortaklama ölçekleri ve ek girdileri, iki evrişim arasındaki seyrek kanal bağlantıları ve radyal tabanlı fonksiyon çıktı birimleri gibi) sadeleştirir. Yine de tarihsel bir ayrıntı kodumuzda görünür kalır: özgün LeNet-5, $32\times32$ boyutunda girdiler alıyordu. MNIST rakamları $28\times28$ boyutundadır ve 1998 makalesi, rakamın kenarına yakın çizgilerin üst katmandaki öznitelik algılayıcılarının alıcı alanları içine düşmesi için bunları her taraftan ikişer arka plan pikseliyle çevrelemişti. İlk evrişim katmanımızdaki iki piksellik dolgu aynı görevi görür ve ilk $5\times5$ evrişim yine $28\times28$ boyutunda bir çıktı üretir.

<!--en:0d5281e2-->
Ağı tanımlamadan önce, tüm evrişim ve doğrusal katman ağırlıklarını tekdüze Xavier ilklemesi (:numref:`subsec_xavier`) ile ilklemek üzere `init_cnn` fonksiyonunu yazıyoruz.

<!--en:a66f8205-->
Modern derin öğrenme çerçeveleriyle `LeNet` modelini kurmak, iki evrişim–ortaklama aşamasını üç tam bağlı katmanla zincirleyen ve tüm ek girdileri sıfıra ayarlayan tek bir `Sequential` bloğu (`self.net`) gerektirir.

<!--en:f459d050-->
## Katman Şekilleri

<!--en:b0274796-->
Tek bir uyumsuz dolgu değeri veya unutulmuş bir düzleştirme katmanı sonraki tüm tensör şekillerini kaydıracağından, eğitime başlamadan önce ara şekilleri doğrulamak iyi bir uygulamadır. :numref:`img_lenet_vert`, her sınırdaki beklenen tensör şekliyle birlikte LeNet'i sıkıştırılmış gösterimle şematize eder. Gerçekleştirimimizin bu şemayla eşleştiğini kontrol etmek için modelden tek kanallı $28 \times 28$ boyutunda yapay bir tensör geçiriyor ve her katmandan sonraki çıktı şeklini yazdırıyoruz. Bir sonraki bölümde daha derin mimarilerde yeniden kullanabilmek amacıyla bu tanılama aracını `d2l.Classifier` üzerinde bir `layer_summary` metodu olarak paketliyoruz.

<!--en:1867a293-->
![LeNet için sıkıştırılmış gösterim. Her okun yanında, taşıdığı tensörün şekli kanallar@yükseklik×genişlik biçiminde gösterilir.](../img/lenet-vert.svg)

<!--en:2122c23a-->
Yazdırılan şekiller :numref:`img_lenet_vert` ile bire bir eşleşir ve :numref:`sec_padding` içindeki çıktı şekli kurallarımızı izler. Dolgusuz bir $5\times5$ çekirdek yüksekliği ve genişliği 4 azaltır: ilk evrişim katmanımız $28\times28$ çözünürlüğünü korumak için her kenara 2 piksel dolgu eklerken, ikincisi dolgu kullanmaz ve boyutu $14\times14$ değerinden $10\times10$ değerine küçültür. Her $2\times2$ ortalama ortaklama katmanı her iki uzamsal boyutu da yarıya indirir ($28 \to 14$ ve $10 \to 5$). Bu sırada kodlayıcı uzamsal çözünürlüğü daha zengin öznitelik gösterimleriyle takas ettikçe kanal derinliği 1'den 6'ya ve ardından 16'ya genişler. Son $16 \times 5 \times 5$ tensörünün düzleştirilmesi 400 boyutlu bir vektör verir; yoğun blok da bunu aşamalı olarak 10 sınıf logitine sıkıştırır.

<!--en:f6e676b8-->
## Parametreler ve Çarpma–Toplama İşlemleri

<!--en:713fe72e-->
Her katmanın çıktı şekli doğrulandığına göre hem parametre belleğini hem de aritmetik maliyeti hesaplayabiliriz. :numref:`subsec_multi-output-channels` içinden hatırlayacağımız üzere, $c_\textrm{i}$ girdi kanalına, $c_\textrm{o}$ çıktı kanalına ve $k\times k$ boyutunda bir çekirdeğe sahip bir evrişim katmanı, $c_\textrm{i} c_\textrm{o} k^2$ ağırlık ile $c_\textrm{o}$ ek girdi saklar ve her ağırlığı çıktının her uzamsal konumunda bir kez yeniden kullanır. Buna karşılık tam bağlı bir katman, her ağırlığı örnek başına yalnızca bir kez kullanır. :numref:`tab_lenet_cost` bu sayıları LeNet genelinde ayrıntılı biçimde gösterir.

<!--en:2bc4477b-->
:LeNet katmanlarının örnek başına parametre ve çarpma–toplama sayıları. Ortaklama ve aktivasyon katmanlarının parametresi yoktur.

<!--en:ca5784dc-->
| katman | çıktı | parametreler | çarpma–toplama |

<!--en:bc4602f5-->
| $5\times5$ evrişim, 1'den 6 kanala | 6@28×28 | $150 + 6 = 156$ | $150 \times 784 = 117{,}600$ |

<!--en:6c059c52-->
| $5\times5$ evrişim, 6'dan 16 kanala | 16@10×10 | $2{,}400 + 16 = 2{,}416$ | $2{,}400 \times 100 = 240{,}000$ |

<!--en:8d330626-->
| tam bağlı, 400'den 120'ye | 120 | $48{,}000 + 120 = 48{,}120$ | $48{,}000$ |

<!--en:bcec0073-->
| tam bağlı, 120'den 84'e | 84 | $10{,}080 + 84 = 10{,}164$ | $10{,}080$ |

<!--en:26c8e770-->
| tam bağlı, 84'ten 10'a | 10 | $840 + 10 = 850$ | $840$ |

<!--en:4dfec91a-->
| toplam | | $61{,}706$ | $416{,}520$ |

<!--en:12fbcf12-->
Bu döküm, CNN tasarımı boyunca tekrar tekrar karşımıza çıkan bellek ile hesaplama arasındaki çarpıcı ayrımı ortaya koyar. İki evrişim katmanı LeNet parametrelerinin yalnızca %4'ünü oluşturmasına karşın, her çekirdek ağırlığı tüm uzamsal ızgara boyunca değerlendirildiği için çarpma–toplama işlemlerinin %86'sını gerçekleştirir. Tersine, ilk tam bağlı katman tek başına parametrelerin %78'ini barındırırken aritmetik işlemlerin yalnızca %12'sine katkıda bulunur. Önceki Fashion-MNIST MLP modelimizle (görüntü başına 203 530 parametre ve yaklaşık 203 000 çarpma–toplama) karşılaştırıldığında LeNet, üçte birden daha az parametre kullanırken yaklaşık iki kat fazla hesaplama yapar.

<!--en:4723154f-->
## Eğitim

<!--en:775533ff-->
Tıpkı MLP modelinde olduğu gibi, LeNet'i de 128 boyutunda mini yığınlar (MLP'deki 256 değerinin yarısı) kullanarak 30 dönem boyunca mini yığınlı SGD ile çapraz entropi kaybını en aza indirerek eğitiyoruz. Ancak bir hiperparametrenin önemli ölçüde değişmesi gerekir: öğrenme oranı. Sigmoid aktivasyonunun türevi hiçbir zaman $1/4$ değerini aşmadığından (:numref:`subsec_activation-functions`), ardışık dört sigmoid, ilk evrişim katmanına geri akan gradyanları zayıflatır. MLP'nin 0.1'lik öğrenme oranında eğitim çok yavaş ilerler: doğrulama doğruluğu ilk iki ila dört dönem boyunca rastgele tahmin düzeyinde oyalanır ve 10 dönem sonunda ancak yaklaşık %73 seviyesine tırmanır. Bu nedenle öğrenme oranını (daha küçük gradyan ölçeğini yansıtacak biçimde deneysel olarak ayarlanmış yirmi katlık bir artışla) 2.0 değerine yükseltiyoruz.

<!--en:ffc3de5f-->
:numref:`subsec_device_aware_trainer` içinde olduğu gibi, kullanılabilir bir GPU bulunduğunda `d2l.Trainer` eğitimi otomatik olarak GPU'ya yönlendirir.

<!--en:b2055964-->
30 dönem sonunda LeNet, üçte birden daha az parametreye sahip olmasına rağmen yaklaşık %88–90 doğrulama doğruluğuna ulaşarak MLP'nin yaklaşık %87'lik sonucunu geride bırakır.

<!--en:225296ea-->
Eğitim eğrisinin başlangıcına da dikkatle bakın. Tamamen rastgele ilklemeye bağlı olarak doğruluk bazen hemen yükselirken, bazı çalıştırmalarda kayıp birkaç dönem boyunca $\ln 10 \approx 2.3$ civarında sabitlenmiş halde rastgele tahmin düzeyinde (%10) kalır ve ardından aniden yükselişe geçer. Bu başlangıç platosu sırasında ağ, her görüntü için neredeyse özdeş tekdüze olasılıklar tahmin eder: dört sigmoid katmanından geçtikten sonra logitlerdeki girdiye bağlı değişimler başlangıçta sınıfları ayıramayacak kadar küçüktür. Bu kaybolan sinyal etkisini aşağıdaki bir alıştırmada nicel olarak inceleyeceğiz ve aynı platonun piksel karıştırma deneyimizde yeniden ortaya çıktığını göreceğiz.

<!--en:3b95e448-->
### Öğrenilen Öznitelikler

<!--en:8652eca9-->
Softmax regresyonunda her sınıfın ağırlıklarını doğrudan $28\times28$ boyutunda bir şablon görüntü olarak görselleştirebiliyorduk (:numref:`sec_softmax_scratch`); benzer biçimde bir MLP'nin her gizli birimi de sabit piksel konumlarını ağırlıklandırıyordu (:numref:`sec_mlp-implementation`). Buna karşılık bir evrişim çekirdeği belirli bir piksele bağlı değildir: tek başına yorumlanması güç olan $5\times5$ boyutunda bir ağırlık yamasıdır. İlk evrişim katmanının ne keşfettiğini anlamak için önce bir doğrulama mini yığınından bir spor ayakkabı (sınıf 7) ve bir gömlek (sınıf 6) örneğini iki görüntülü bir `X` tensörüne alıyoruz.

<!--en:eebfd86c-->
Ardından, öğrenilen $5 \times 5$ boyutundaki `kernels` ağırlıklarıyla birlikte altı adet $28 \times 28$ öznitelik haritasını (`maps`) çıkarmak için `X` tensörünü ilk evrişim katmanından ve onun sigmoid aktivasyonundan geçiriyoruz.

<!--en:2a6b26c1-->
Şimdi her paneli kendi en küçük (siyah) ve en büyük (beyaz) değerleri arasında bağımsız olarak ölçekleyerek altı çekirdeği (`kernels`) girdi görüntülerinin (`images`) ve bunların sigmoid sonrası altı öznitelik haritasının (`maps`) üzerindeki üst satırda görselleştirebiliriz.

<!--en:84a317cb-->
Farklı eğitim çalıştırmaları boyunca tutarlı biçimde iki ayrı öznitelik haritası ailesi ortaya çıkar. Bazı kanallar yerel parlaklık veya ön plan algılayıcısı gibi davranarak giysinin dolu silüetini (koyu zemin üzerinde parlak ya da ters çevrilmiş olarak) yeniden üretir. Kalan kanallar ise özellikle sol veya sağ sınırlar olmak üzere giysinin dış hatları boyunca seçici biçimde etkinleşir. Bunların $5\times5$ çekirdeklerini incelemek bunu nasıl başardıklarını ortaya koyar: koyu sütunların yanına eşlenmiş parlak sütunlar, :numref:`subsec_edge_detection` içindeki elle tasarlanmış $(1, -1)$ dikey kenar çekirdeğinin öğrenilmiş, çok satırlı akrabalarını oluşturur. Daha önce gradyan inişinin bir kenar filtresi öğrenmesi için açık bir hedef kenar haritası vermemiz gerekmişti; burada ise yalnızca ham giysi pikselleri ve sınıf etiketleri verildiğinde LeNet, kenarların ve silüetlerin görsel sınıflandırma için yararlı yapı taşları olduğunu kendi başına keşfeder. (Altı kanal arasındaki tam görev dağılımı çalıştırmadan çalıştırmaya değişir.)

<!--en:4a8cca01-->
### Karıştırılmış Pikseller

<!--en:b6768043-->
MLP'ye kıyasla elde edilen 1–3 yüzde puanlık artışa ne kadar önem vermeliyiz? Tek başına ele alındığında bu fark gürültülü olabilir: MLP'nin doğrulama doğruluğu dönemden döneme yaklaşık bir puan dalgalanır (:numref:`sec_mlp-implementation`), ayrıca LeNet derinlik, aktivasyon fonksiyonu ve öğrenme oranı bakımından da farklıdır. Daha temiz bir kontrollü deney, yalnızca evrişimlerin yararlandığı tek bilgi parçasını ortadan kaldırır: uzamsal komşuluk. Bölüm girişindeki düşünce deneyine geri dönerek 784 piksel konumunun sabit bir rastgele permütasyonunu çekiyor ve tam olarak aynı yeniden sıralamayı her eğitim ve doğrulama görüntüsüne uyguluyoruz.

<!--en:bfb39243-->
Şimdi bu ortak `perm` permütasyonuyla `shuffle_pixels` fonksiyonunu `data_shuffled` veri kümesinin eğitim ve doğrulama ayrımlarındaki her görüntüye uyguluyoruz.

<!--en:fa4a499d-->
`data_shuffled` içinden bir doğrulama mini yığınını görselleştirmek, 784 piksel koordinatına permütasyon uygulamanın tanınabilir tüm giysi hatlarını yok ettiğini ve insan gözüne saf karıncalanma gibi görünen örüntüler bıraktığını doğrular.

<!--en:ab4a5b04-->
Bir MLP bu permütasyona karşı tamamen kördür ve nedenini kanıtlamak için onu yeniden eğitmemize bile gerek yoktur: girdi koordinatlarına permütasyon uygulamak, yalnızca ilk ağırlık matrisi $\mathbf{W}^{(1)}$ içindeki satırların sırasını değiştirir. Her ağırlık özdeş ve bağımsız olarak ilklendiğinden, karıştırılmış pikseller üzerinde eğitim yapmak istatistiksel olarak özgün görüntüler üzerinde eğitim yapmakla özdeştir ve aynı yaklaşık %87 doğruluğu verir. Ne var ki LeNet için karıştırma işlemi uzamsal yerelliği yok eder: her $5\times5$ çekirdek artık özgün giysi boyunca rastgele dağılmış 25 pikseli okur. LeNet'i karıştırılmış veri kümesi üzerinde bire bir aynı ayarlarla yeniden eğitelim ve her iki doğrulama eğrisini yan yana çizelim.

<!--en:8e6425cd-->
Karıştırılmış pikseller üzerinde LeNet, tipik bir çalıştırmada birkaç yüzde puan düşerek yaklaşık %85–86 seviyesine, yani MLP ile aynı düzeye veya biraz altına geriler. Uzamsal komşuluk yapısı yok edildiğinde LeNet'in üstünlüğü ortadan kalkar; bu da MLP karşısındaki avantajının doğrudan evrişimli tümevarımsal yanlılığından kaynaklandığını doğrular.

<!--en:313a1350-->
Başlangıçtaki rastgele tahmin platosunun burada da aynı öngörülemezlikle yeniden ortaya çıkabildiğine dikkat edin. Sıralı görüntülerde nadiren birkaç dönemi aşan bu plato, karıştırılmış görüntülerde şanssız bir ilkleme sonucunda modeli bazen 30 dönemlik çalıştırmanın büyük bölümünde rastgele tahmin düzeyine yakın tutarak nihai doğruluğu daha da düşürebilir. Bu kararsızlık piksel sıralamasının kendisinden ziyade dört sigmoid aktivasyonunun üst üste dizilmesinden kaynaklanır; platodan hemen kurtulan çalıştırmalarda bile karıştırılmış pikseller üzerindeki LeNet hiçbir zaman MLP'yi geçemez.

<!--en:eab348fa-->
Son olarak LeNet'i :numref:`sec_why-conv` içindeki simetri ilkeleriyle yeniden ilişkilendirelim. İdealleştirilmiş görüntü sınıflandırıcıları tam ötelemeye eşdeğişimli öznitelik katmanlarına ve tam öteleme değişmez bir çıktıya sahip olurdu; oysa LeNet bunların hiçbirini tam olarak sağlayamaz: dolgulu evrişimler sınırların yakınında eşdeğişimi bozar, ortaklama yalnızca ortaklama bloğu içinde kalan kaymaları soğurur (:numref:`sec_pooling`) ve son $5\times5$ haritaları düzleştirmek her uzamsal hücreye ayrı yoğun ağırlıklar atar. Dolayısıyla LeNet'in kayma toleransı yalnızca kısmidir: her giysinin düzgünce ortalandığı Fashion-MNIST için yeterli olsa da kısıtlanmamış sahneler için yetersizdir.

<!--en:783e6248-->
Birlikte ele alındığında iki deneyimiz, ağırlık paylaşımı sayesinde her çekirdeğin yerel bir görsel örüntüyü bir kez öğrenip ızgaranın her yerinde algılayabilmesi nedeniyle, bir CNN'nin üçte birden daha az parametre kullanarak bir MLP'yi yakalayıp geride bırakabildiğini gösterir. Küçük $28\times28$ görüntülerde bu verimlilik mütevazı bir kazançtır; ancak tek bir yoğun katmanın bir milyar ağırlık gerektirdiği :numref:`sec_why-conv` kapsamındaki megapiksellik fotoğraflarda aynı ilke, modelin kurulup kurulamayacağını belirler. Derin evrişimli ağları büyük ölçekte *kolay eğitilebilir* kılmak bir sonraki zorluktur ve LeNet'in dört sigmoid katmanının yavaş ve düzensiz yakınsaması, modern mimarilerin neden 1998'in çok ötesine evrilmek zorunda kaldığına şimdiden işaret eder.

<!--en:30ac03ff-->
## Özet

<!--en:48f23353-->
LeNet, uzamsal çözünürlüğü aşamalı olarak daha derin kanal gösterimleriyle takas eden bir evrişim kodlayıcısını üç katmanlı tam bağlı bir sınıflandırıcı başlıkla eşleştirir. Evrişim katmanları parametrelerin yalnızca %4'ünü tutarken çarpma–toplama işlemlerinin %86'sını gerçekleştirir; buna karşılık ilk yoğun katman tek başına parametrelerin %78'ini oluşturur. :numref:`sec_mlp-implementation` içindeki MLP ile aynı 30 dönemlik SGD kurulumunda eğitilen LeNet, parametrelerin üçte birinden azıyla Fashion-MNIST üzerinde yaklaşık %88–90 doğrulama doğruluğuna (MLP için yaklaşık %87 karşısında) ulaşır ve yalnızca sınıf etiketlerinden silüet ile dikey kenar filtrelerini otomatik olarak öğrenir. Piksel konumlarını karıştırmak bu kazancı silerek kaynağının uzamsal yerellik olduğunu yalıtır. Aynı zamanda gradyanları dört sigmoid katmanından geçirmek çok daha büyük bir öğrenme oranını (0.1 yerine 2.0) zorunlu kılar ve eğitimin başında öngörülemeyen platolara yol açar.

<!--en:c044f774-->
Kodlayıcı artı başlıktan oluşan genel taslak temel niteliğini korusa da LeNet'in neredeyse her tekil bileşeni o zamandan bu yana modernleşti: sigmoidlerin yerini ReLU'lar, ortalama ortaklamanın yerini maksimum ortaklama ve adım aralıklı evrişimler, ağır yoğun başlıkların yerini küresel ortalama ortaklama ve ardından gelen tek bir doğrusal katman aldı; normalleştirme katmanları ise derin eğitimi kararlı kıldı. Bir sonraki bölümde AlexNet (:numref:`sec_alexnet`) ile başlayarak ağlar derinlik, genişlik ve çözünürlük bakımından ölçeklendikçe bu mimari ilerlemeleri tek tek izleyeceğiz.

<!--en:2294243a-->
## Alıştırmalar

<!--en:13b58d32-->
1. [code] **Modern bileşenler.** Bu alt bölümdeki eğitim ayarlarını kullanarak aşağıdaki değişikliklerle `LeNet` modelini yeniden eğitin ve 30 dönem sonunda her bir türevin doğrulama doğruluğunu `LeNet` ile karşılaştırın.
    1. Ortalama ortaklamayı maksimum ortaklamayla değiştirin.
    1. Sigmoid aktivasyonlarını ReLU ile değiştirin. Kayıp ıraksarsa veya doğruluk rastgele tahmin düzeyinde kalırsa, eğitim başarılı olana kadar öğrenme oranını düşürün ve kullandığınız öğrenme oranını bildirin.
    1. Her iki değişikliği birlikte uygulayın ve sonuca modernleştirilmiş LeNet adını verin. Doğruluktaki farkın büyük kısmını bu iki değişiklikten hangisi açıklar?
    1. ● Eğitimin başlangıcında model ağırlıklarıyla, `LeNet` ve modernleştirilmiş LeNet için kaybın ilk evrişim çekirdeğine göre gradyanının normunu ve bir mini yığın boyunca logitlerin standart sapmasını ölçün. :numref:`subsec_xavier` içindeki Xavier ilklemesi türetimi, sıfır ortalamalı girdiler ve doğrusal olmayan dönüşüm bulunmadığını varsayar. Ölçümlerinizi, `LeNet` modelinin ihtiyaç duyduğu öğrenme oranını ve eğitimin başındaki rastgele tahmin düzeyinde geçen dönemleri açıklamak için sigmoid çıktısının ortalamasını ve $\sigma'(0) = 1/4$ eğimini kullanın.
   :exlabel:`ex_lenet-modern-components`

<!--en:01889a98-->
2. [code] **Özgün MNIST.** `d2l.FashionMNIST` sınıfını uyarlayarak bir `MNIST` veri sınıfı yazın ve hem `LeNet` modelini hem de :numref:`sec_mlp-implementation` içindeki MLP modelini, her birinin Fashion-MNIST için kullandığı ayarlarla bu veri kümesi üzerinde eğitin. :citet:`LeCun.Bottou.Bengio.ea.1998`, MNIST üzerinde LeNet-5 için %1 değerinin altında bir test hata oranı bildirir.
    1. `LeNet` modelinin doğrulama hata oranını bu değerle karşılaştırın. İkisi de aynı görüntüler üzerinde ölçülür: Fashion-MNIST'te olduğu gibi doğrulama kümemiz, veri kümesinin resmi test kümesidir.
    1. Her veri kümesi için iki ağın doğrulama hata oranlarının farkını ve oranını hesaplayın. :numref:`sec_fashion_mnist`, MNIST'in model sınıfları arasındaki farkları daha az görünür kıldığını belirtir. Bu iki ölçütten her biri bu ifadeyi destekliyor mu?

<!--en:acca566c-->
3. [code] **Daha derin öznitelik haritaları.** Metinde ilk evrişim katmanının öznitelik haritaları çizdirilmişti.
    1. Eğitilmiş `LeNet` modelinin ikinci evrişim katmanının sigmoid sonrasındaki 16 öznitelik haritasını, birbiriyle kolayca karıştırılan iki sınıfa (örneğin kazaklar ve paltolar) ait doğrulama görüntüleri için görüntüleyin. Bir kanalın neye tepki verdiğinin hâlâ söylenip söylenemeyeceğini değerlendirin. İki sınıf arasında en çok hangi kanallar farklılaşır?
    1. Alıştırma :exref:`ex_lenet-modern-components` kapsamındaki modernleştirilmiş LeNet modelini eğitin ve iki evrişim katmanının her birinin ReLU sonrasında alınan en büyük aktivasyonunu Fashion-MNIST doğrulama görüntüleri, kedi veya araba gibi dağılım dışı fotoğraflar ve tekdüze rastgele gürültü üzerinde ölçün. Her fotoğrafı $28 \times 28$ boyutunda gri tonlamalı bir görüntüye dönüştürün ve her girdiyi `d2l.FashionMNIST` piksel aralığı olan $[0, 1]$ içinde tutun. Fotoğraflar ve gürültü için elde edilen en büyük değerler, doğrulama görüntülerinde gözlenen aralığın içine mi yoksa açıkça dışına mı düşüyor?

<!--en:6490782e-->
4. [code] **Kaydırılmış giysiler.** Metinde `LeNet` modelinin kaymalara yalnızca kısmen toleranslı olduğu savunulmuştu.
    1. Boşalan sütunları sıfırlarla doldurarak her doğrulama görüntüsünü sağa doğru bir, iki ve dört piksel kaydırın ve kaydırılmış her küme üzerinde eğitilmiş `LeNet` modelinin doğrulama doğruluğunu ölçün. Ağ hangi kaymaları tolere ediyor? Bulgularınızı iki ortaklama katmanıyla ve yoğun başlıkla ilişkilendirin.
    1. Evrişim katmanları tüm konumlarda ağırlıkları paylaşmasına rağmen, `LeNet` modelini eğitim görüntülerinin ötelenmiş kopyaları üzerinde eğitmenin kaydırılmış doğrulama görüntülerindeki doğruluğu neden artırabildiğini açıklayın.

    *Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    Bölüm 6 kaynağından uyarlanmıştır.*

<!--en:f636dc67-->
5. [code] **Yoğun başlık.** ● :numref:`tab_lenet_cost`, ilk tam bağlı katmanın LeNet parametrelerinin %78'ini tuttuğunu gösterir.
    1. Düzleştirme katmanından çıktı katmanına kadar tüm yoğun başlığı, küresel ortalama ortaklama ve ardından 16 birimden 10 birime giden tek bir doğrusal katmanla değiştirin. Ağın artık kaç parametresi vardır? Eğitimden önce doğrulama doğruluğunun `LeNet` modeline kıyasla bir yüzde puanından fazla değişip değişmeyeceğini tahmin edin; ardından yeniden eğitip karşılaştırın.
    1. Bunun yerine düzleştirilmiş 400 boyutlu evrişim çıktısını doğrudan on sınıflı doğrusal bir çıktı katmanına bağlayın. Bu ağın kaç parametresi vardır? Yeniden eğitin ve küçültülmüş iki başlığın doğruluğunu hem birbirleriyle hem de tahmininizle karşılaştırın. Bu karşılaştırma LeNet kapasitesinin nerede kullanıldığı hakkında ne söyler?

    *Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    Bölüm 6 kaynağından uyarlanmıştır.*

<!--en:882b13af-->
[Tartışmalar](https://d2l.discourse.group/t/73)

<!--en:c3a0473c-->
[Tartışmalar](https://d2l.discourse.group/t/74)

<!--en:5d436cd1-->
[Tartışmalar](https://d2l.discourse.group/t/275)

<!--en:65c2bcd0-->
[Tartışmalar](https://d2l.discourse.group/t/18000)

<!--en:d77a1722-->
Evrişimli Sinir Ağları (LeNet)<br>**evrişim kodlayıcısı · yoğun başlık · parametre ve FLOP dağılımı · öğrenilen filtreler · piksel karıştırma testi**

<!--en:492c0a27-->
::: {.slide title="Uzamsal Bir CNN ile Düzleştirilmiş MLP'nin Karşılaştırılması"}

<!--en:81cd2726-->
[Motivasyon ve Fashion-MNIST Kıyaslaması]{.kicker}

<!--en:c4ed34fa-->
- **§{num:chap_perceptrons} numaralı bölümdeki MLP ($784 \to 256 \to 10$):** $28 \times 28$ görüntüleri düzleştirir ve $\approx 87\%$ doğrulama doğruluğuna ulaşmak için **$203{,}530$ parametre** kullanır.

<!--en:b1c34e5d-->
- **LeNet-5 uzamsal CNN:** 2B yerelliği korur ve $5 \times 5$ çekirdekleri uzay boyunca paylaşarak **$3.3\times$ daha az parametreyle** ($61{,}706$) **$\approx 88\text{--}90\%$** doğruluğa ulaşır.

<!--en:8759dcc1-->
- **Kontrollü test:** Uzamsal tümevarımsal yanlılığı yalıtmak için 784 pikselin tamamına permütasyon da uygulayacağız.

<!--en:e50f452a-->
::: {.slide title="LeNet Mimarisi: Kodlayıcı Artı Yoğun Başlık"}

<!--en:c5f70411-->
[İki Evrişim Bloğunun Ardından Üç Yoğun Katman]{.kicker}

<!--en:22a096cd-->
LeNet bir **evrişim kodlayıcısı** (uzamsal çözünürlüğü $28 \to 14 \to 10 \to 5$ biçiminde azaltırken kanal derinliğini $1 \to 6 \to 16$ biçiminde artıran) ve bir **yoğun sınıflandırma başlığı** ($400 \to 120 \to 84 \to 10$) olarak ikiye ayrılır:

<!--en:bb36daae-->
- **1. evrişim bloğu:** $5 \times 5$ evrişim ($1 \to 6$ kanal, $p=2, s=1$) $\to$ Sigmoid $\to$ $2 \times 2$ AvgPool ($s=2$).

<!--en:04c80968-->
- **2. evrişim bloğu:** $5 \times 5$ evrişim ($6 \to 16$ kanal, $p=0, s=1$) $\to$ Sigmoid $\to$ $2 \times 2$ AvgPool ($s=2$).

<!--en:11db2e6e-->
- **Yoğun başlık:** Düzleştirme ($16 \times 5 \times 5 = 400$) $\to$ Yoğun ($120$) $\to$ Sigmoid $\to$ Yoğun ($84$) $\to$ Sigmoid $\to$ Yoğun ($10$).

<!--en:307e5639-->
::: {.slide title="Tarihsel LeNet-5 (1998) ve Eğitsel LeNet Karşılaştırması"}

<!--en:9b1af922-->
[İlk Katmanın 28×28 Görüntülerde Neden p = 2 Dolgusu Kullandığı]{.kicker}

<!--en:fcb91f01-->
- **Conv1 üzerinde $p = 2$ dolgusu:** $28 \times 28$ Fashion-MNIST görüntülerini 1998 makalesinin $32 \times 32$ girdi ızgarasıyla eşleştirmek için $32 \times 32$ boyutuna dolgular.

<!--en:7781f7c1-->
- **Sadeleştirilmiş yapı taşları:** Öklid RBF birimleri yerine standart sigmoid $\sigma(x)$, parametresiz $2 \times 2$ AvgPool, tam bağlantılı $6 \to 16$ Conv2 kanalları ve doğrusal softmax çapraz entropisi kullanır.

<!--en:bacd5e5b-->
::: {.slide title="LeNet'in Sıralı Bir Modül Olarak Gerçekleştirilmesi"}

<!--en:e3a9c3b8-->
[Tekdüze Xavier Ağırlık İlklemesi ve Sıralı Katman Dizilimi]{.kicker}

<!--en:e20fcc30-->
Tüm ağırlıkları Xavier yöntemiyle ilkliyor ve kodlayıcı ile yoğun başlığı tek bir `Sequential` modülünde üst üste diziyoruz:

<!--en:b6da03f3-->
::: {.slide title="LeNet Boyunca Tensör Şekillerinin İzlenmesi" layout="tall-output"}

<!--en:4f849f5f-->
[Katman Katman Uzamsal Küçülme ve Kanal Genişlemesi]{.kicker}

<!--en:dc839126-->
::: {.slide title="Parametrelerin Bulunduğu Yer ve FLOP'ların Gerçekleştiği Yer"}

<!--en:6b0789e3-->
[CNN'lerin Temel Bellek–Hesaplama Asimetrisi]{.kicker}

<!--en:6fe2c2f9-->
- **Evrişimler ($4.2\%$ parametre, $85.9\%$ MAC):** Conv1 ($156$ parametre) ve Conv2 ($2{,}416$ parametre), her ağırlığı $784$ ve $100$ uzamsal konumda yeniden kullanır ($357{,}600$ MAC).

<!--en:b2f786a6-->
- **Yoğun başlık ($95.8\%$ parametre, $14.1\%$ MAC):** `Dense1` ($400 \to 120$), **tüm ağırlıkların $78\%$ kadarını** ($48{,}120$) tutar ancak görüntü başına yalnızca bir kez çalışır.

<!--en:0cef38df-->
::: {.slide title="Tuzak: Dört Sigmoid ve Kaybolan Gradyanlar"}

<!--en:4f83174a-->
[LeNet'in MLP'deki 0.1 Yerine Neden 2.0 Öğrenme Oranına İhtiyaç Duyduğu]{.kicker}

<!--en:e11c7a95-->
- **Türev tavanı $\sigma'(x) \le \tfrac{1}{4}$:** Conv1 gradyanı dört $\sigma'$ çarpanı taşır ve bunların çarpımı en fazla $(1/4)^4 = 1/256$ olur.

<!--en:2080985e-->
- **Başlangıçtaki $\ln 10 \approx 2.30$ platosu:** Sigmoid çıktıları $0.5$ civarında kümelenerek eğitimin başında logit varyansını bastırır.

<!--en:3ff26384-->
- **Telafi:** Klasik LeNet, $\eta = 2.0$ öğrenme oranı gerektirir (ReLU kullanan MLP'nin $\eta = 0.1$ değerinden $20\times$ daha yüksek).

<!--en:0a3764ba-->
::: {.slide title="Fashion-MNIST Üzerinde LeNet Eğitimi"}

<!--en:07c0ec53-->
[30 Dönemlik Mini Yığınlı SGD (Yığın Boyutu 128, Öğrenme Oranı = 2.0)]{.kicker}

<!--en:7679eaff-->
- **Eğitim seyri:** İlklemeye bağlı $\mathcal{L} \approx 2.30$ platosunun (sıfır veya birkaç dönem) ardından doğrulama doğruluğu, MLP'den $3.3\times$ daha az parametreyle **$\approx 88\text{--}90\%$** düzeyine ulaşır.

<!--en:57cf3c2b-->
::: {.slide title="İlk Katman Çekirdeklerini ve Öznitelik Haritalarını Çıkarma"}

<!--en:b780b779-->
[Doğrulama Spor Ayakkabısı ve Gömleği Üzerinde Conv1 İncelemesi]{.kicker}

<!--en:dbb9208b-->
Yoğun bir katmanın $28 \times 28$ küresel şablonlarının aksine Conv1, altı adet $5 \times 5$ yerel çekirdek öğrenir. Her kanalın neyi algıladığını görmek için bir spor ayakkabı ve bir gömlek üzerinde sigmoid sonrası $28 \times 28$ öznitelik haritalarıyla birlikte öğrenilen $6$ adet $5 \times 5$ çekirdeği çıkarıyoruz:

<!--en:056731f1-->
::: {.slide title="LeNet'in Öğrendiği Kenar ve Silüet Filtrelerini Görselleştirme"}

<!--en:22ed13d5-->
[Yalnızca Sınıf Etiketlerinden Yönlü Kenar Algılayıcılarının Ortaya Çıkışı]{.kicker}

<!--en:443367df-->
::: {.slide title="Kontrollü Deney: Piksel Karıştırma Testi"}

<!--en:942bfcb7-->
[Tek Bir Sabit Rastgele Permütasyonla Uzamsal Komşuluğu Yok Etme]{.kicker}

<!--en:b2578795-->
- **MLP değişmezliği:** $(\mathbf{X}\mathbf{P})\mathbf{W}^{(1)} = \mathbf{X}(\mathbf{P}\mathbf{W}^{(1)})$ işlemi yalnızca bağımsız ve özdeş dağılımlı başlangıç satırlarının sırasını değiştirir ($\approx 87\%$).

<!--en:710cd6d1-->
- **Bozulan CNN yerelliği:** Her $5 \times 5$ pencere dağınık 25 pikseli okur.

<!--en:4b2870ea-->
::: {.slide title="Pikselleri Karıştırılmış Fashion-MNIST Giysilerini Görselleştirme"}

<!--en:8561407b-->
[Aynı Bilgi İçeriği, Sıfır Yerel Geometri]{.kicker}

<!--en:e6fdf370-->
Permütasyon uygulanmış her görüntü tutarlı bir koordinat sırasıyla bire bir aynı 784 piksel yoğunluğunu içerir, ancak insan görüsüne saf beyaz gürültü gibi görünür:

<!--en:39c8f583-->
::: {.slide title="Sıralı ve Karıştırılmış Pikseller: Uzamsal Önsel Bilgi"}

<!--en:a08e4c47-->
[Karıştırılmış Fashion-MNIST Üzerinde LeNet'i Yeniden Eğitme]{.kicker}

<!--en:8a230a85-->
::: {.slide title="Sıralı ve Karıştırılmış Pikseller: Uzamsal Önsel Bilgi"}

<!--en:a08e4c47-2-->
[Karıştırılmış Fashion-MNIST Üzerinde LeNet'i Yeniden Eğitme]{.kicker}

<!--en:2338f6dd-->
- **Yalıtılan tümevarımsal yanlılık:** 2B uzamsal yerelliği yok etmek LeNet doğruluğunu $3\text{--}4$ puan düşürerek ($\approx 85\text{--}86\%$) MLP üzerindeki kazancını siler.

<!--en:e114d365-->
::: {.slide title="LeNet'in Öteleme Değişmezliğinde Yetersiz Kaldığı Noktalar"}

<!--en:7de759d8-->
[Sınır Etkileri, Yerel Ortaklama Blokları ve Düzleştirilmiş Yoğun Başlık]{.kicker}

<!--en:66464491-->
- **1. Dolgulu sınırlar:** Çerçeve yakınındaki kaymalar Conv1 ($p=2$) içindeki sıfır sayılarını değiştirir.

<!--en:98278698-->
- **2. Yerel ortaklama blokları:** Bir tepe değer blok sınırını her geçtiğinde $2 \times 2$ AvgPool çıktısı sıçrar.

<!--en:8b5d249d-->
- **3. Düzleştirilmiş yoğun başlık ($400 \to 120$):** $5 \times 5$ uzamsal hücrelerin her birine ayrı ağırlıklar atar.

<!--en:a07c408a-->
::: {.slide title="Otuz Yıllık Evrim: LeNet'ten Modern CNN'lere"}

<!--en:68b00a4d-->
[Aynı Kodlayıcı Artı Başlık Planı, Modernleştirilmiş Bileşenler]{.kicker}

<!--en:749d9fe0-->
- **Sinyal yayılımı:** Modern CNN'ler, Sigmoid + Xavier ikilisini **ReLU/GELU + He ilklemesi + BatchNorm/LayerNorm + artık bağlantılar** ile değiştirerek $(1/4)^L$ gradyan zayıflamasını ortadan kaldırır.

<!--en:f466586f-->
- **Alt örnekleme ve başlık:** Adım aralığı 2 olan evrişimler ve **Küresel Ortalama Ortaklama**, ortalama ortaklamanın ve 3 katmanlı yoğun başlığın yerini alır.

<!--en:65ec60bc-->
::: {.slide title="Kavram Kontrolü: LeNet Mimarisi ve Maliyeti"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:99d3198b-->
- **1. Küresel Ortalama Ortaklama başlığı:** `Flatten + 3 Dense` ($59{,}134$ parametre) yapısını GAP ($16 \times 5 \times 5 \to 16$) + $16 \to 10$ doğrusal katman ($170$ parametre) ile değiştirmek, toplam LeNet parametrelerini $22.5\times$ azaltır ($61{,}706 \to 2{,}742$).

<!--en:16a674c6-->
- **2. ReLU ile neden daha düşük öğrenme oranı gerekir:** ReLU birim eğime sahiptir ($x>0$ için $\sigma' = 1$) ve dört adet $\sigma' \le \tfrac{1}{4}$ çarpanını ortadan kaldırır; bu yüzden $\eta = 2.0$ patlamaya yol açar.

<!--en:de9914b4-->
::: {.slide title="Özet ve Temel Çıkarımlar: MLP ve LeNet"}

<!--en:c686688d-->
[Alt Bölüm ve Bölüm Sentezi]{.kicker}

<!--en:f04be9cc-->
| Ölçüt / Bileşen | §{num:chap_perceptrons} Numaralı Bölümdeki MLP ($784 \to 256 \to 10$) | Klasik LeNet (1998 Düzeni) | Modern CNN'ler (§{num:chap_modern_cnn} Numaralı Bölüm Ön İzlemesi) |

<!--en:57607b42-->
| **Parametreler** | $203{,}530$ (katman 1 içinde $98.6\%$) | **$61{,}706$** ($4.2\%$ evrişim, $95.8\%$ yoğun) | Darboğazlar + Küresel Ort. Ortaklama başlığı |

<!--en:9bb9d68b-->
| **Çarpma–Toplama / Görüntü** | $\approx 203{,}000$ | **$416{,}520$** (evrişim katmanlarında $85.9\%$) | Uzamsal evrişim katmanları baskındır |

<!--en:ba7a8c1b-->
| **Aktivasyon ve Öğrenme Oranı** | ReLU, $\eta = 0.1$ | Sigmoid ($\sigma' \le 1/4$), $\eta = 2.0$ | ReLU / GELU + BatchNorm / LayerNorm |

<!--en:408688a4-->
| **Alt Örnekleme ve Başlık** | Yok (girdiyi başta düzleştirir) | $2 \times 2$ AvgPool + 3 katmanlı yoğun başlık | Adım aralıklı evrişim / maksimum ortaklama + küresel ort. ortaklama |

<!--en:dd2223d0-->
| **Fashion-MNIST (Sıralı)** | $\approx 87\%$ | **$\approx 88\text{--}90\%$** ($3.3\times$ daha az parametre) | Daha derin artık aşamalarla $> 92\%$ |

<!--en:10033a07-->
| **Fashion-MNIST (Karıştırılmış)** | $\approx 87\%$ (permütasyona değişmez) | **$\approx 85\text{--}86\%$** (yerellik bozulmuş) | Uzamsal ızgara olmadan keskin biçimde düşer |
