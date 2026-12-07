<!--en:166ede32-->
# AlexNet ve Öğrenilmiş Görüntü Temsilleri

<!--en:9aae5d5b-->
:numref:`sec_lenet` içinde LeNet, evrişim filtrelerinden son sınıflandırıcıya kadar işleme hattının her aşamasını ham piksellerden uçtan uca eğitti. Ne var ki LeCun'un 1989 sonuçlarından sonraki yirmi yıl boyunca ana akım bilgisayarla görme, öznitelik çıkarımını sınıflandırmadan ayırdı: SIFT :cite:`Lowe.2004`, SURF :cite:`Bay.Tuytelaars.Van-Gool.2006`, HOG :cite:`Dalal.Triggs.2005` ve görsel sözcük torbaları :cite:`Sivic.Zisserman.2003` gibi elle tasarlanmış tanımlayıcılar pikselleri doğrusal veya çekirdek tabanlı bir sınıflandırıcıyı besleyen sabit öznitelik vektörlerine eşliyordu. Eğitim kaybı yalnızca sınıflandırıcıyı güncelleyip özniteliklere hiç dokunmadığından ilerleme insan eliyle yapılan öznitelik mühendisliğine bağlı kaldı.

<!--en:40e28344-->
Dönüm noktası 2012 ImageNet yarışmasında geldi (doğrulama görüntülerinin gerçek etiketinin modelin ilk beş tahmini dışında kalma oranı olan *ilk-5 hatası* ile değerlendirilen 1000 nesne kategorisi). *AlexNet* :cite:`Krizhevsky.Sutskever.Hinton.2012`, sekiz katmanlı bir evrişimli ağı ham pikseller üzerinde uçtan uca eğitti. Bu tür yedi ağın topluluğundan oluşan yarışma katılımı ilk-5 hatasını tek bir sıçramada %26.2 düzeyinden (elle tasarlanmış en iyi işleme hattı için) %15.3 düzeyine indirdi; üstelik tek bir ağ kendi başına bile yaklaşık %18 seviyesine ulaşıyordu. Mimari açıdan AlexNet, LeNet'in büyütülmüş halidir; dolayısıyla bu ani zafer doğrudan 2012 yılında bir araya gelen üç katalizöre işaret eder: milyon görüntülük etiketli bir veri kümesi (ImageNet), on milyonlarca ağırlığı aylar yerine günler içinde eğitecek kadar hızlı GPU'lar ve derin ağları eğitilebilir ve ezberlemeye dirençli kılan temel modelleme uygulamaları (ReLU aktivasyonları, *seyreltme* (dropout) ve veri artırma).

<!--en:b4c8f338-->
## Öğrenilmiş Öznitelikler, Veri ve Donanım

<!--en:fd231cf1-->
Geri yayılım, ImageNet üzerinde elle hazırlanmış tanımlayıcıların gözden kaçırdığı neyi keşfetti? :numref:`fig_filters`, AlexNet'in ilk evrişim katmanındaki öğrenilmiş 96 adet $11 \times 11$ çekirdeği gösterir: renk karşıtı lekelerin yanında yer alan, tamamen sınıflandırma kaybını en aza indirerek bulunmuş ve daha derin katmanlarca dokulara, parçalara ve nesne kategorilerine dönüştürülen yönlü kenar ve frekans algılayıcıları.

<!--en:32ac17c4-->
![AlexNet'in ImageNet üzerinde öğrenilen ilk evrişim katmanının 96 çekirdeği. :citet:`Krizhevsky.Sutskever.Hinton.2012` izniyle yeniden basılmıştır.](../img/filters.png)

<!--en:983bf7f9-->
### Veri ve Donanım

<!--en:dd27076e-->
60 milyon parametreli modeller PASCAL VOC (~$10^4$ görüntü) gibi küçük kıyaslama kümelerini hızla ezberler. 2012 ImageNet eğitim ayrımı :cite:`Deng.Dong.Socher.ea.2009,russakovsky2015imagenet`, 1000 kategori genelinde 1.2 milyon etiketli fotoğraf sundu ve AlexNet, $256 \times 256$ görüntülerden rastgele $224 \times 224$ kırpmalar ve yatay yansımalar çıkararak (fotoğraf başına $32 \cdot 32 \cdot 2 = 2{,}048$ görünüme kadar) veri artırma yoluyla etkin örnek çeşitliliğini katladı.

<!--en:9cc6347b-->
Atılımın ikinci yarısını donanım sağladı. Bir filtreyi her uzamsal konum ve kanal boyunca evriştirmek milyonlarca bağımsız çarpma-toplama işlemi yürütür; bu, tam da grafik işleme birimlerinin (GPU'lar) yüksek bant genişlikli belleğe bağlı yüzlerce paralel çekirdek üzerinde çalıştırmak üzere üretildiği iş yüküdür. AlexNet için kullanılan iki NVIDIA GTX 580 GPU'nun her biri ~1.6 TFLOPS hız ve 192 GB/s bellek bant genişliği sunarken dönemin dört çekirdekli bir CPU'su ~0.2 TFLOPS ve 20 GB/s düzeyinde kalıyordu. $224 \times 224$ boyutlu bir RGB görüntüsü üzerinde AlexNet'in tek bir ileri geçişi ~$10^9$ çarpma-toplama gerektirir; geri geçişi ileri geçişin iki katı ve çarpma-toplama başına 2 FLOP saydığımızda 1.2 milyon görüntü üzerinde 90 dönem şu kadar işlem tutar:

<!--en:9993a536-->
Bu yük, bir CPU üzerinde bir aydan çok daha uzun sürecekken Krizhevsky'nin özel CUDA çekirdekleriyle ([cuda-convnet](https://code.google.com/archive/p/cuda-convnet/)) iki GTX 580 üzerinde beş ila altı gün sürdü.

<!--en:d8a63500-->
## AlexNet Mimarisi

<!--en:be22b458-->
:numref:`fig_alexnet`, LeNet modelini (:numref:`sec_lenet`) aşağıda Fashion-MNIST üzerinde eğiteceğimiz AlexNet türeviyle yan yana karşılaştırır. Her ikisi de yoğun bir sınıflandırma başlığını besleyen üst üste dizilmiş evrişim aşamalarından oluşan aynı üst düzey tasarımı izler; ancak AlexNet her boyutu büyütür ve üç kritik bileşeni çağdaşlaştırır: aktivasyon fonksiyonu, *ortaklama* (pooling) ve düzenlileştirme.

<!--en:e76f9d90-->
![Her ikisi de tek kanallı Fashion-MNIST görüntüleri ve on sınıf için olmak üzere :numref:`sec_lenet` içinde kurulan LeNet (sol) ve bu bölümde kurulan AlexNet (sağ); girdi en alttadır. AlexNet daha derin ve daha geniştir, ReLU aktivasyonları ile maksimum ortaklama kullanır ve yoğun katmanlarını seyreltmeyle düzenlileştirir.](../img/arch-alexnet.svg)

<!--en:38ff34c9-->
### Derinlik, Genişlik, ReLU ve Seyreltme

<!--en:01994f99-->
AlexNet, LeNet'i beş parametreli katmandan sekize (beş evrişim ve üç yoğun katman, :numref:`fig_alexnet`) çıkarır. $224 \times 224$ girdiler $28 \times 28$ küçük görüntülerden sekiz kat daha geniş olduğundan katman 1 adım aralığı 4 olan $11 \times 11$ boyutlu bir çekirdek, katman 2 ise $5 \times 5$ boyutlu bir çekirdek ve katman 3–5 ise $3 \times 3$ boyutlu çekirdekler kullanır; birinci, ikinci ve beşinci evrişimlerden sonra örtüşmeli, adım aralığı 2 olan $3 \times 3$ maksimum ortaklama yer alır. Kanal genişlikleri 96'dan 384'e yükselir (LeNet'teki 6 ve 16 karşısında) ve iki gizli yoğun katmanın her biri 4096 birime genişler (120 ve 84 karşısında). Gerçekleştirimimiz 2012 yılına özgü iki tarihsel ayrıntıyı dışarıda bırakır: katmanları iki adet 3 GB GPU arasında bölmek ve yerel yanıt normalleştirmesi (:numref:`sec_batch_norm` içinde yerini yığın normalleştirmeye bırakmıştır).

<!--en:58e3b4f0-->
Bu daha büyük ağı etkili kılan üç modelleme tercihi vardır. İlk ikisi AlexNet'in kendisine aittir, üçüncüsü ise bizim güncellememizdir:

<!--en:1f8fbf30-->
1. **ReLU aktivasyonları:** Doyuma ulaşan sigmoid fonksiyonlarını ($\le 1/4$ olan türevi derin gradyanları $4^{-K}$ oranında zayıflatır) $\textrm{ReLU}(x) = \max(x, 0)$ ile değiştirmek etkin birimlerde türevi 1 düzeyinde tutar ve %25 CIFAR-10 eğitim hatasına $\tanh$ fonksiyonundan altı kat daha hızlı ulaşır :cite:`Krizhevsky.Sutskever.Hinton.2012`.

<!--en:acd2e8d2-->
2. **Seyreltme:** 4096 birimlik her iki yoğun katmandan sonra seyreltme ($p = 0.5$, :numref:`sec_dropout`) uygulamak sınıflandırıcı başlığının eğitim kümesini ezberlemesini önler.

<!--en:8ce5e2f1-->
3. **He ilklemesi:** AlexNet ağırlıklarını sabit 0.01 standart sapmalı bir Gauss dağılımından çekmişti. Biz bunun yerine :citet:`He.Zhang.Ren.ea.2015` çalışmasının üç yıl sonra ReLU ağları için türettiği ilklemeyi kullanıyoruz. ReLU girdilerinin yaklaşık yarısını sıfırladığından ağırlıkları $\mathcal{N}(0, 2/n_{\textrm{in}})$ dağılımından (:numref:`subsec_he_init`, evrişimler için $n_{\textrm{in}} = c_{\textrm{i}} k^2$) çekiyor ve ek girdileri sıfırla ilkliyoruz.

<!--en:04ec5e6e-->
`init.MSRAPrelu('in', 0)`, ReLU (eğimi 0 olan bir PReLU) için He ilklemesi olan $2/n_\textrm{in}$ varyanslı normal ağırlıklar çeker. Ağ bir `HybridSequential` nesnesidir ve `hybridize()` onu tek bir çizgeye derler.

<!--en:ef1062f1-->
Tembel katmanların ilk mini yığın şekillerini sabitleyene kadar ağırlığı yoktur. LeNet'te olduğu gibi `Trainer` daha sonra her katman üzerinde modelin `weight_init` yöntemini çağırır.

<!--en:8a38b88f-->
Tohumlanmamış bir Keras ilkleyicisi her çağrıda aynı değerleri döndürdüğünden her katman kendi ilkleyicisini alır.

<!--en:b97d36cf-->
NNX katmanları ağırlıklarını kurucu içinde çektiğinden her katman ilkleyiciyi doğrudan alır.

<!--en:b95a4310-->
Kodumuzun :numref:`fig_alexnet` ile eşleştiğini doğrulamak için tek kanallı $224 \times 224$ boyutlu yapay bir görüntüyü `layer_summary` üzerinden geçiriyor ve her çıktı tensörünün şeklini inceliyoruz.

<!--en:caa71645-->
Her boyut :numref:`sec_padding` içindeki formüllerle örtüşür. Başlangıçtaki adım aralığı 4 olan evrişim 224 boyutunu $\lfloor (224 - 11)/4 \rfloor + 1 = 54$ değerine eşler ve adım aralığı 2 olan örtüşmeli her $3 \times 3$ maksimum ortaklama katmanı $n$ boyutunu $\lfloor (n - 3)/2 \rfloor + 1$ değerine taşır ($54 \to 26 \to 12 \to 5$). Aradaki dolgulu evrişimler uzamsal boyutları koruduğundan son evrişim aşaması yoğun sınıflandırıcı başlığı için $256 \times 5 \times 5 = 6400$ elemanlı bir vektöre düzleştirilir.

<!--en:51e9e5ff-->
### Parametreler ve Çarpma-Toplama İşlemleri

<!--en:5cfc6b21-->
Katman şekilleri doğrulandığına göre tıpkı LeNet (:numref:`sec_lenet`) için yaptığımız gibi parametreleri ve aritmetik maliyeti sayabiliriz: Bir evrişim katmanı $c_\textrm{i} c_\textrm{o} k^2$ ağırlığının her birini her uzamsal çıktı konumunda yeniden kullanırken tam bağlı bir katman her ağırlığı örnek başına bir kez çarpar. :numref:`tab_alexnet_cost`, tek kanallı ve on sınıflı AlexNet modelimiz için sonuçları özetler.

<!--en:565b1a22-->
:Tek kanallı bir $224 \times 224$ görüntü ve on sınıf için AlexNet katmanlarının parametreleri ve örnek başına çarpma-toplama sayıları. Ortaklama, aktivasyon ve seyreltme katmanlarının parametresi yoktur.

<!--en:ca5784dc-->
| Katman | Çıktı | Parametreler | Çarpma-toplama |

<!--en:26751744-->
| $11\times11$ evrişim, 1'den 96'ya, adım aralığı 4 | 96@54×54 | $11{,}712$ | $33.9$Mn |

<!--en:be50f70f-->
| $5\times5$ evrişim, 96'dan 256'ya | 256@26×26 | $614{,}656$ | $415.3$Mn |

<!--en:d3af0869-->
| $3\times3$ evrişim, 256'dan 384'e | 384@12×12 | $885{,}120$ | $127.4$Mn |

<!--en:011e42b9-->
| $3\times3$ evrişim, 384'ten 384'e | 384@12×12 | $1{,}327{,}488$ | $191.1$Mn |

<!--en:265c9f4b-->
| $3\times3$ evrişim, 384'ten 256'ya | 256@12×12 | $884{,}992$ | $127.4$Mn |

<!--en:73625dfb-->
| Tam bağlı, 6400'den 4096'ya | 4096 | $26{,}218{,}496$ | $26.2$Mn |

<!--en:9ee71496-->
| Tam bağlı, 4096'dan 4096'ya | 4096 | $16{,}781{,}312$ | $16.8$Mn |

<!--en:6b2a11c6-->
| Tam bağlı, 4096'dan 10'a | 10 | $40{,}970$ | $0.04$Mn |

<!--en:651e3113-->
| Toplam | | $46{,}764{,}746$ | $938.1$Mn |

<!--en:942fa9c7-->
Parametreler ile hesaplama arasındaki dengesizlik LeNet'tekinden bile daha keskindir. Beş evrişim katmanı AlexNet'in 47 milyon parametresinin yalnızca %8'ini oluşturur ama çarpma-toplama işlemlerinin %95'ini yürütür. Buna karşılık üç tam bağlı katman aritmetiğin yalnızca %5'ini yaparken parametrelerin %92'sini (32 bitlik kayan nokta biçiminde yaklaşık 170 MB) tüketir. LeNet'in 61 706 parametresi ve görüntü başına 416 520 çarpma-toplama işlemiyle karşılaştırıldığında AlexNet parametreleri yaklaşık $760\times$, aritmetiği ise $2{,}250\times$ büyütür. ImageNet üzerinde (3 RGB kanalı ve 1000 sınıf) tam model yine aynı yoğun katmanlarda yoğunlaşmış biçimde yaklaşık 60 milyon parametreye ulaşır.

<!--en:f22fafe5-->
## Fashion-MNIST Üzerinde Eğitim

<!--en:b739f70b-->
AlexNet'i ImageNet üzerinde eğitmek modern bir GPU'da bile saatler sürer ve bu GPU'yu besleyebilmek için yaklaşık 150 GB boyutunda bir veri kümesi ile hızlı bir girdi işleme hattı gerektirir. Bu nedenle deneyleri etkileşimli tutmak amacıyla modeli Fashion-MNIST üzerinde eğitiyoruz. Fashion-MNIST'in doğal $28 \times 28$ görüntüleri adım aralığı 4 olan $11 \times 11$ boyutlu ilk katmandan ve üç ortaklama aşamasından sağ çıkamayacak kadar küçük olduğundan `d2l.FashionMNIST` sınıfının `resize` argümanıyla bunları $224 \times 224$ boyutuna üst örnekliyoruz. Gerçek uygulamalarda piksel sayısını 64 kat büyüten üst örnekleme hesaplamayı katlarken sıfır görsel bilgi ekler; burada bu ek yükü yalnızca değiştirilmemiş AlexNet mimarisini çalıştırabilmek için kabul ediyoruz.

<!--en:1e998ac0-->
128 yığın boyutu kullanarak mini yığın SGD ile 10 dönem (LeNet'in 30 döneminin üçte biri) eğitiyoruz. ReLU aktivasyonları sayesinde gradyanlar sigmoid zayıflaması olmadan akar; böylece LeNet'in 2.0 değerinden çok daha küçük bir öğrenme oranı temiz biçimde çalışır.

<!--en:be465fee-->
### Öğrenme Oranı Çizelgesi

<!--en:9a3afc3c-->
Sabit bir öğrenme oranı eğitimin her iki ucunda birden nadiren en uygundur. Başlangıçta ağırlıklar rastgeleyken aşırı saldırgan bir adım optimizasyonu kararsızlaştırabilir; sona doğru ise büyük bir adım parametrelerin bir minimuma yerleşmek yerine etrafında sekmesine yol açar. AlexNet'in özgün yazarları azaltmayı elle yönetip doğrulama hatası her düzleştiğinde öğrenme oranını 10'a bölmüştü. Biz bunun yerine modern bir standart haline gelen pürüzsüz ve müdahalesiz bir çizelge benimsiyoruz; tüm modellerin temiz biçimde karşılaştırılabilmesi için bölümün geri kalanında da bire bir bu çizelgeyi yeniden kullanacağız. Açıkçası doğrusal bir *ısınma* (warmup), öğrenme oranını ilk $t_\textrm{w}$ adımda 0'dan tepe değeri $\eta_0$ düzeyine çıkarır ve ardından yarım kosinüs azalması son $T$ adımında onu tekrar 0'a indirir:

<!--en:b960d7fa-->
$t = t_\textrm{w}$ anında kosinüs terimi 1'e eşittir ve $\eta_t = \eta_0$ olur; azalmanın tam ortasında $\eta_0/2$ değerine düşer ve $t = T$ anında 0'a ulaşır. Yumuşak biçimde ısınmak, adım 1'den itibaren güvenli olmayacak daha yüksek bir tepe öğrenme oranı kullanmamıza olanak tanır. Burada AlexNet'i $\eta_0 = 0.03$ tepe oranıyla eğitiyoruz (:numref:`sec_blocks` içindeki her mimari de benzer biçimde güvenilir olarak eğitilebildiği en yüksek tepe oranı kullanır). Aşağıda `cosine_warmup`, $t$ adımındaki çarpımsal çizelge çarpanını hesaplar; bölüm boyunca yeniden kullanmak üzere onu `d2l` içine kaydediyor ve öğrenme oranı çizelgelerini :numref:`sec_scheduler` içinde sistematik olarak inceliyoruz. :numref:`fig_cosine_warmup` çizelgenin şeklini gösterir.

<!--en:a3913f2f-->
![Bu bölüm boyunca kullanılan öğrenme oranı çizelgesi. Doğrusal ısınma, oranı ilk $t_\textrm{w}$ adımda (burada eğitimin onda biri) 0'dan tepe değeri $\eta_0$ düzeyine yükseltir. Ardından :eqref:`eq_cosine_warmup` içindeki yarım kosinüs, azalmanın ortasında $\eta_0/2$ değerinden geçerek son $T$ adımında oranı 0'a indirir.](../img/arch-cosine-warmup.svg)

<!--en:5a96159f-->
`AlexNet` her mini yığından sonra bu çizelgeyi günceller: `num_steps` çalıştırma boyunca toplam adım sayısı $T$ değerini belirtir ve ısınma eğitimin ilk onda birini (on dönemin birini) kapsar.

<!--en:6f605338-->
### LeNet ile Karşılaştırma

<!--en:672d7973-->
Eğitim döngüsünü çalıştırmadan önce beklentileri kalibre etmek yararlıdır. Fashion-MNIST veri kümesinde AlexNet'in 47 milyon parametresini sınayacak ne veri ölçeği ne de görsel karmaşıklık vardır; bu yüzden LeNet üzerinde yalnızca mütevazı bir doğruluk artışı beklemeliyiz. Buradaki amaç gerçekleştirimi doğrulamak, hesaplama profilini incelemek ve ilk katmanın ne öğrendiğine bakmaktır. Bu incelemeyi mümkün kılmak için eğitim başlamadan önce ilk katmandaki 96 çekirdeğin görüntüsünü kaydediyoruz; böylece optimizasyonun onları tam olarak nasıl değiştirdiğini ölçebileceğiz.

<!--en:62f70a0f-->
Başlangıçtaki $11 \times 11$ çekirdekler `K0` içine kaydedildikten sonra yeniden boyutlandırılmış Fashion-MNIST veri kümesi `data` üzerinde `AlexNet` modelini 10 dönem boyunca eğitiyoruz.

<!--en:ec13376c-->
10 dönemin ardından AlexNet, 0.22 yakınında bir eğitim kaybı ve 0.25 yakınında bir doğrulama kaybıyla yaklaşık %91 doğrulama doğruluğuna ulaşır. Kosinüs çizelgesi son dönemlerde öğrenme oranını sıfıra doğru yumuşatarak indirdiğinden doğruluk sonda bir yüzde puandan daha az dalgalanır ve son dönemi çalıştırmanın güvenilir bir özeti haline getirir. LeNet'in 30 dönem sonundaki ~%88–90 sonucuyla karşılaştırıldığında AlexNet, görüntü başına $2{,}250\times$ daha fazla aritmetik bedeliyle üçte bir dönem sayısında bir veya iki yüzde puan öne geçer; üstelik bu mütevazı kazanç bile daha büyük kapasitesi kadar ReLU aktivasyonlarını, He ilklemesini ve öğrenme oranı çizelgesini yansıtır.

<!--en:041edcb8-->
### Öğrenilmiş İlk Katman

<!--en:438c0f44-->
LeNet'in $5 \times 5$ çekirdekleri görsel olarak okunamayacak kadar küçükken (:numref:`sec_lenet`), AlexNet'in $11 \times 11$ boyutlu 96 çekirdeği ImageNet üzerinde :numref:`fig_filters` içinde gördüğümüz gibi doğrudan küçük görüntüler olarak yorumlanabilecek kadar büyüktür. Modelimizin Fashion-MNIST üzerinde ne öğrendiğini görmek için başlangıçtaki rastgele `K0` ağırlıklarını eğitilmiş ilk katman çekirdeklerinden çıkarıyor ve her ağırlık farkını kendi gri tonlama aralığında çiziyoruz.

<!--en:54055dc7-->
On dönem, ilk katman ağırlıklarını başlangıç büyüklüklerinin yalnızca yaklaşık %4'ü kadar kaydırır; bu yüzden ham eğitilmiş çekirdekleri çizmek hâlâ büyük ölçüde başlangıçtaki rastgele gürültü gibi görünürdü. Buna karşılık *ağırlık güncellemelerinin* kendisi belirgin biçimde yapılandırılmıştır: pürüzsüz parlaklık gradyanları ve geniş yönlü çubuklar, yani :numref:`fig_filters` içindeki keskin ImageNet kenar filtrelerinin düşük frekanslı karşılıkları. Eksik olan her iki bileşen de (ince yüksek frekanslı kenarlar ve renk lekeleri) doğrudan girdi verisinden kaynaklanır: Görüntülerimiz gri tonlamalıdır ve sekiz kat üst örnekleme yaklaşık sekiz pikselden daha ince gerçek bir ayrıntı bırakmaz; $11 \times 11$ boyutlu bir çekirdek de bunu yumuşak bir gradyan olarak algılar. Kısacası ilk katman, veri kümesinin uzamsal istatistiklerine sadakatle uyum sağlar.

<!--en:22605a92-->
Son olarak :numref:`tab_alexnet_cost` üzerinden AlexNet parametrelerinin %92'sinin çok az aritmetik katkı yaptığı halde ezberlemeyi dizginlemek için ağır seyreltme gerektiren devasa tam bağlı başlığında yaşadığını hatırlayın. Bir sonraki bölümde derin mimarileri yeniden kullanılabilir bloklardan sistematik olarak nasıl kuracağımızı ve o dev yoğun başlığa hiç gerek olup olmadığını soruyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:661ef86f-->
Uçtan uca öğrenilmiş görsel temsiller, 2012 yılında üç etken aynı hizaya geldiğinde elle tasarlanmış öznitelik işleme hatlarını geride bıraktı: büyük ölçekli etiketli veri kümeleri (ImageNet), on milyonlarca parametreyi günler içinde eğitebilen yoğun paralel GPU'lar ve modern eğitim bileşenleri (ReLU aktivasyonları, seyreltme ve veri artırma). LeNet'in temel şablonunu bu araçlarla büyüten AlexNet'in yarışma katılımı ImageNet ilk-5 hatasını %26.2'den %15.3'e düşürdü. Katmanlarının muhasebesi keskin bir bakışımsızlığı ortaya koyar: Evrişimli ana yapı aritmetiğin %95'ini yürütürken yoğun başlık parametrelerin %92'sini tutar. Bu denli geniş bir kapasiteyi kullanamayan Fashion-MNIST üzerinde AlexNet, görüntü başına yaklaşık $2{,}250\times$ aritmetik maliyetiyle dönem sayısının üçte birinde LeNet'i bir ila iki yüzde puan geride bırakır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:4665b383-->
1. **Bellek ve hesaplama dökümü.** :numref:`tab_alexnet_cost` içeriğini `AlexNet` modelinin 32 bitlik kayan nokta biçiminde ihtiyaç duyduğu belleğe genişletin.
    1. Her evrişim, ortaklama ve tam bağlı katmanın çıktısını sayarak tek bir $224 \times 224$ görüntünün ileri geçişinin katman katman sakladığı aktivasyon sayısını hesaplayın. Aktivasyon belleği nerede ve parametre belleği nerede yoğunlaşır?
    1. Eğitim sırasında parametreler, gradyanları ve tüm bir mini yığının saklanan aktivasyonları belleğe sığmalıdır. Hangi yığın boyutunda aktivasyon belleği parametreler ve gradyanlar için gereken belleği aşar?
    1. ImageNet sürümü için (3 girdi kanalı, 1000 sınıf, son evrişim aşamasının $5 \times 5$ yerine $6 \times 6$ olması için $227 \times 227$ girdiler) :numref:`tab_alexnet_cost` parametre sayımını tekrarlayın ve toplamınızı :citet:`Krizhevsky.Sutskever.Hinton.2012` tarafından bildirilen 60 milyon parametreyle karşılaştırın.
   :exlabel:`ex_alexnet-memory-compute-ledger`

<!--en:41667d5b-->
1. **İlk katmanların alıcı alanları.** Çekirdek boyutları $k_i$ ve adım aralıkları $s_i$ olan üst üste dizilmiş katmanlar, en üstteki birimine kenar uzunluğu $r = 1 + \sum_{i} (k_i - 1) \prod_{j<i} s_j$ olan bir alıcı alan kazandırır (:numref:`sec_padding`). Her maksimum ortaklama katmanını kendi çekirdek boyutu ve adım aralığıyla sayarak `AlexNet` içindeki beş evrişim katmanının her birinden sonra tek bir birimin alıcı alanını hesaplayın. Her alıcı alan $224 \times 224$ girdi kenarının hangi kesrini kaplar ve herhangi bir evrişim katmanındaki tek bir birim görüntünün tamamını görür mü?

<!--en:9479cb04-->
1. **Aritmetik yoğunluk.** ● Bir katmanın *aritmetik yoğunluğu*, bellekten okunan parametre baytı başına yaptığı çarpma-toplama sayısıdır. :numref:`tab_alexnet_cost` verilerini kullanarak:
    1. 1 görüntülük bir yığın ve 128 görüntülük bir yığın için (her parametrenin yığın başına bir kez okunduğunu varsayarak) `AlexNet` içindeki her katmanın aritmetik yoğunluğunu hesaplayın.
    1. Bellekten bir bayt okuduğu sürede 10 çarpma-toplama yapan ve her katmanın kendi hesaplama süresi ile parametre okuma süresinden büyük olanı kadar sürdüğü bir hızlandırıcıyı ele alın. Tek görüntülü çıkarımı ($B = 1$) hesaplama iş çıkarma hızını ikiye katlamak mı yoksa bellek bant genişliğini ikiye katlamak mı daha çok hızlandırır? $B = 128$ boyutunda eğitimi hangisi daha çok hızlandırır?

<!--en:2593248d-->
1. [code] **Yığın boyutu, iş çıkarma hızı ve bellek.** ● Yalnızca yığın boyutunu değiştirerek `AlexNet` modelini bu bölümdeki gibi eğitin.
    1. Alıştırma :exref:`ex_alexnet-memory-compute-ledger` sonuçlarını kullanarak GPU belleğinize sığan en büyük eğitim yığın boyutunu tahmin edin.
    1. 32 yığın boyutundan başlayıp ikiye katlayarak bellek taşması olmadan eğitilen en büyük yığın boyutunu bulun ve tahmininizle arasındaki olası farkın ana kaynağını açıklayın.
    1. Bu sınıra kadar en az dört yığın boyutunda eğitim iş çıkarma hızını (görüntü/saniye) ölçün. Hangi yığın boyutunun ötesinde iş çıkarma hızı düzleşir ve neden?

<!--en:96178d0b-->
[Tartışmalar](https://d2l.discourse.group/t/75)

<!--en:e8b31413-->
[Tartışmalar](https://d2l.discourse.group/t/76)

<!--en:85e75fe7-->
[Tartışmalar](https://d2l.discourse.group/t/276)

<!--en:5de5d3ba-->
[Tartışmalar](https://d2l.discourse.group/t/18001)

<!--en:84c209f6-->
AlexNet ve Öğrenilmiş Görüntü Temsilleri<br>**uçtan uca öznitelikler · veri ve GPU'lar · ReLU ve seyreltme · parametre ve hesaplama dökümü · kosinüs ısınması**

<!--en:2c07535b-->
::: {.slide title="Elle Tasarlanmış Görme Boru Hatları ImageNet'te Tıkandı"}

<!--en:00b15d4f-->
[Motivasyon ve Tarihsel Darboğaz]{.kicker}

<!--en:0b37144d-->
- **Statik tanımlayıcılar (1990'lar–2011):** SIFT/HOG + SVM yalnızca doğrusal sınıflandırıcıyı güncelleyip öznitelikleri dondurdu ve ImageNet üzerinde **%26.2 ilk-5 hatasında** platoya ulaştı.

<!--en:f5026552-->
- **2012 AlexNet atılımı:** 1.2Mn görüntü boyunca piksellerden uçtan uca 8 katman eğiterek ilk-5 hatasını **%15.3** düzeyine indirdi (yedi ağlık topluluk; tek ağ $\approx 18\%$).

<!--en:fc35e159-->
- **Üç katalizör:** Milyon görüntülük veri, GPU paralelliği ve doyuma ulaşmayan ReLU optimizasyonu.

<!--en:80dfeb4e-->
::: {.slide title="Geri Yayılım Yönlü Kenarları ve Renk Lekelerini Keşfeder"}

<!--en:3d101cf0-->
[Öğrenilmiş Temsiller]{.kicker}

<!--en:8e157bb0-->
Yalnızca çapraz entropi kaybını en aza indirmek bile ilk evrişim katmanlarını biyolojik görmeyi ve klasik dalgacıkları yansıtan uzamsal filtreler öğrenmeye zorlar:

<!--en:c0d75130-->
- **İlk katman filtreleri ($11\times 11$):** Öğrenilmiş 96 çekirdek doğal biçimde yönlü Gabor benzeri kenar/frekans algılayıcılarına ve renk karşıtı lekelere ayrılır.

<!--en:a0d26948-->
- **Hiyerarşik birleşim:** Daha derin katmanlar bu yerel ilkelleri dokulara (2. katman), nesne parçalarına (3–4. katmanlar) ve tam kategori şablonlarına (5. katman) birleştirir.

<!--en:8a5db882-->
- **Göreve uyarlanabilir öznitelikler:** SIFT'in aksine her filtre ağırlığı veri kümesinin kendine özgü sınıf sınırlarını ayırmak üzere sınıflandırıcıyla ortaklaşa uyarlanır.

<!--en:45db8300-->
::: {.slide title="Katalizör 1: ImageNet Ölçeği ve Anında Veri Çoğaltma"}

<!--en:cefd1cad-->
[Veri ve Kapasite]{.kicker}

<!--en:6dbc0cb9-->
- **ILSVRC-2012 ölçeği:** $1{,}000$ kategori genelinde $1.2 \times 10^6$ eğitim görüntüsü (sınıf başına $\sim 1{,}200$).

<!--en:adbb222c-->
- **Geometrik çoğaltma:** $256 \times 256$ görüntülerden alınan rastgele $224 \times 224$ kırpmalar ve yatay çevirmeler görüntü başına $32^2 \times 2 = 2{,}048$ görünüm üretir.

<!--en:45dadd71-->
- **Fotometrik PCA titreşimi:** Aydınlanma değişmezliği için RGB yoğunluklarını veri kümesi özvektörleri boyunca sarsar.

<!--en:dad0ddf7-->
::: {.slide title="Katalizör 2: GPU İş Çıkarma Hızı ve Aritmetik Bütçe"}

<!--en:ebc9fa4f-->
[Donanım Ölçekleme]{.kicker}

<!--en:54722b4a-->
- **Görüntü başı maliyet:** Tek bir $224 \times 224$ ileri geçiş $\approx 10^9$ MAC ($2 \times 10^9$ FLOP) yürütür.

<!--en:17fc5dc9-->
- **90 dönemlik eğitim bütçesi:** Geri geçişleri (ileri geçişin $3\times$ katı) $1.2\textrm{M}$ görüntü üzerinden saymak toplamda $\approx 6.5 \times 10^{17}$ FLOP eder.

<!--en:280a848f-->
- **CPU ve GPU karşılaştırması:** İki GTX 580 GPU (her biri $1.6\textrm{ TFLOPS}$, $192\textrm{ GB/s}$), bir aydan çok uzun süren CPU çalıştırmasını (tepe hızda $\approx 38$ gün) **5–6 güne** indirdi.

<!--en:120aaa9f-->
::: {.slide title="LeNet ve AlexNet'i Yan Yana Karşılaştırma"}

<!--en:d3f1407c-->
[Makro Mimari]{.kicker}

<!--en:5b2044e8-->
AlexNet; derinliği, genişliği ve girdi çözünürlüğünü ölçeklerken tam bağlı bir sınıflandırıcı başlığını besleyen evrişimli öznitelik ana yapısından oluşan LeNet makro şablonunu korur:

<!--en:0e31cc44-->
- **Saldırgan erken alt örnekleme:** $224\times 224$ girdilerde $28\times 28$ küçük görüntülerden $64\times$ daha fazla piksel bulunduğundan katman 1 adım aralığı 4 olan $11\times 11$ çekirdek ve ardından adım aralığı 2 olan $3\times 3$ maksimum ortaklama kullanır.

<!--en:c467659f-->
- **Üç evrişimli ana yapı:** Bir $5\times 5$ evrişim ve ikinci maksimum ortaklama, son maksimum ortaklamadan önce ardışık üç dolgulu $3\times 3$ evrişimi (384 $\to$ 384 $\to$ 256 kanal) besler.

<!--en:0bede016-->
- **Geniş sınıflandırıcı başlığı:** Düzleştirilmiş $256\times 5\times 5$ öznitelikler seyreltmeli ($p=0.5$) 4096 birimlik iki yoğun katmanı besler.

<!--en:c661283a-->
::: {.slide title="LeNet ve AlexNet: Mimari Karşılaştırma"}

<!--en:5ee09b97-->
[Yapısal Yükseltmeler]{.kicker}

<!--en:3c73d9cc-->
- **Ölçek sıçraması:** Girdi çözünürlüğü $64\times$ ($28^2 \to 224^2$), parametreler $760\times$ ($61.7\textrm{K} \to 46.8\textrm{M}$) ve MAC sayısı $2{,}250\times$ ($0.42\textrm{M} \to 938\textrm{M}$) büyür.

<!--en:1d9e1095-->
- **Çağdaşlaştırılmış ilkeller:** Örtüşmeli, adım aralığı 2 olan $3 \times 3$ MaxPool ortalama ortaklamanın yerini alır; doyuma ulaşmayan **ReLU** Sigmoid'in yerini alır; **seyreltme ($p=0.5$)** 4096 birimlik iki yoğun katmanı düzenlileştirir.

<!--en:ea73def2-->
::: {.slide title="Katalizör 3: He İlklemesiyle ReLU ve Seyreltme"}

<!--en:b93e3b0f-->
[Optimizasyon ve Düzenlileştirme]{.kicker}

<!--en:948d8324-->
- **1. Doyuma ulaşmayan ReLU:** $x>0$ için etkin eğim $\textrm{ReLU}'(x) = 1$, $4^{-K}$ sigmoid zayıflamasını ortadan kaldırır ($6\times$ daha hızlı yakınsama).

<!--en:0fd172b3-->
- **2. He varyans ölçeklemesi (2015, bizim güncellememiz):** $W \sim \mathcal{N}(0, 2/(c_\textrm{i} k^2))$, ReLU'nun aktivasyonların yarısını sıfırlamasını telafi eder; özgün AlexNet $\mathcal{N}(0, 0.01^2)$ kullanmıştı.

<!--en:36bbc3db-->
- **3. Seyreltme ($p=0.5$):** Eğitim sırasında 4096 yoğun birimin yarısını sıfırlar (kalanları $2\times$ ile ölçekler).

<!--en:c799eb72-->
::: {.slide title="AlexNet'i Kod İçinde Gerçekleştirme"}

<!--en:c79b0487-->
[Model Tanımı]{.kicker}

<!--en:8257720e-->
Beş evrişim katmanı, üç örtüşmeli maksimum ortaklama ve seyreltmeyle düzenlileştirilmiş iki yoğun katman:

<!--en:b276ceb6-->
::: {.slide title="Kodlayıcı Boyunca Uzamsal Şekilleri İzleme" layout="tall-output"}

<!--en:517b8f22-->
[Şekil Doğrulama]{.kicker}

<!--en:3194ce35-->
Yapay bir $(1, 1, 224, 224)$ tensörünü `layer_summary` içinden geçirmek kanallar genişlerken uzamsal boyutların nasıl daraldığını doğrular:

<!--en:4eeeaf0d-->
- **Adım aralığı 4 olan gövde:** $224 \to \lfloor(224 - 11)/4\rfloor + 1 = 54$ eşlemesiyle $96 \times 54 \times 54$ üretir.

<!--en:702e7ebe-->
- **Örtüşmeli, adım aralığı 2 olan $3\times 3$ ortaklamalar:** Her ortaklama $n \to \lfloor(n - 3)/2\rfloor + 1$ kenar eşlemesi yaparak çözünürlüğü $54$ $\to$ $26$ $\to$ $12$ $\to$ $5$ adımlarıyla indirir.

<!--en:b287cb7b-->
- **Dolgulu evrişimler:** $p = (k-1)/2$ dolgusu ($5\times 5$ için $p=2$, $3\times 3$ için $p=1$) ortaklamalar arasında uzamsal boyutları korur.

<!--en:b5797e25-->
- **Düzleştirme sınırı:** Son $256 \times 5 \times 5$ harita görüntü başına $6{,}400$ özniteliğe düzleştirilir.

<!--en:ed660c11-->
::: {.slide title="Katman Katman Parametre ve Hesaplama Dökümü"}

<!--en:e859c495-->
[Kaynak Muhasebesi]{.kicker}

<!--en:cc83ab10-->
Bir evrişim katmanı $c_{\textrm{i}} c_{\textrm{o}} k^2$ ağırlığının her birini tüm $h_{\textrm{o}} w_{\textrm{o}}$ çıktı piksellerinde yeniden kullanırken yoğun bir katman her ağırlığı görüntü başına yalnızca bir kez kullanır:

<!--en:fab4af05-->
| Katman | Çıktı şekli | Parametreler ($c_{\textrm{i}} c_{\textrm{o}} k^2 + c_{\textrm{o}}$) | Çarpma-toplama ($h_{\textrm{o}} w_{\textrm{o}} c_{\textrm{i}} c_{\textrm{o}} k^2$) |

<!--en:5b763994-->
| Conv1 ($11\times 11$, $1\to 96$, $s=4$) | $96 \times 54 \times 54$ | $11{,}712$ | $33.9\text{M}$ |

<!--en:09037f70-->
| Conv2 ($5\times 5$, $96\to 256$, $p=2$) | $256 \times 26 \times 26$ | $614{,}656$ | $415.3\text{M}$ |

<!--en:2d348c4f-->
| Conv3 ($3\times 3$, $256\to 384$, $p=1$) | $384 \times 12 \times 12$ | $885{,}120$ | $127.4\text{M}$ |

<!--en:6fa3c807-->
| Conv4 ($3\times 3$, $384\to 384$, $p=1$) | $384 \times 12 \times 12$ | $1{,}327{,}488$ | $191.1\text{M}$ |

<!--en:dd023610-->
| Conv5 ($3\times 3$, $384\to 256$, $p=1$) | $256 \times 12 \times 12$ | $884{,}992$ | $127.4\text{M}$ |

<!--en:09fc5a21-->
| Dense1 ($6400 \to 4096$) + Dense2 ($4096 \to 4096$) | $4096 \to 4096$ | $26.22\text{M} + 16.78\text{M}$ | $26.2\text{M} + 16.8\text{M}$ |

<!--en:5c071ebf-->
| Dense3 ($4096 \to 10$) | $10$ | $40{,}970$ | $0.04\text{M}$ |

<!--en:be16500f-->
| **Toplam** | | **$46{,}764{,}746$** | **$938.1\text{M}$** |

<!--en:8a603cad-->
::: {.slide title="Keskin Parametre ve Hesaplama Bakışımsızlığı"}

<!--en:2fc3255e-->
[Sistem Darboğazı]{.kicker}

<!--en:f7aeca79-->
- **Evrişimler (%8 param, %95.4 MAC):** Beş evrişim katmanı $3.72\textrm{M}$ ağırlık ($15\textrm{ MB}$) tutar ama $895.1\textrm{M}$ MAC yürütür.

<!--en:bc6d642b-->
- **Yoğun başlık (%92 param, %4.6 MAC):** Yalnızca $43.0\textrm{M}$ MAC için $43.04\textrm{M}$ ağırlık ($172\textrm{ MB}$) tutar ($B=1$ için $0.25$ MAC/bayt, ağır biçimde bellek bant genişliği sınırlıdır).

<!--en:b6a88d6e-->
::: {.slide title="Doğrusal Isınmalı Kosinüs Öğrenme Oranı Çizelgesi"}

<!--en:28b05c62-->
[Optimizasyon Çizelgesi]{.kicker}

<!--en:035dd722-->
- **Isınma ($t < t_\textrm{w}$):** $T/10$ adım boyunca $0 \to \eta_0$ doğrusal tırmanışı yapar.

<!--en:5c26eb66-->
- **Yarım kosinüs azalması:** $T$ adımında $\eta_t \to 0$ olacak biçimde pürüzsüzce yumuşatır.

<!--en:bc018297-->
::: {.slide title="Mini Yığın Başına Çizelge Adımı Atma"}

<!--en:455c6b5d-->
[Optimize Edici Yapılandırması]{.kicker}

<!--en:a874b7e2-->
Tepe öğrenme oranı $\eta_0 = 0.03$ ile her mini yığın adımından sonra (128 yığın boyutunda 10 dönem boyunca $T = 10 \times 469 = 4{,}690$ adım) $\eta_t$ değerini güncelliyoruz:

<!--en:6587f722-->
ReLU, LeNet'in sigmoidlerindeki $4^{-K}$ gradyan zayıflamasından kaçındığı için AlexNet, LeNet'in saldırgan $\eta = 2.0$ değerine gerek duymadan $\eta_0 = 0.03$ tepe oranında pürüzsüzce eğitilir.

<!--en:b49371ea-->
::: {.slide title="Üst Örneklenmiş Fashion-MNIST Üzerinde AlexNet Eğitimi"}

<!--en:3078e51d-->
[Deneysel Kanıt]{.kicker}

<!--en:ff419ecc-->
Adım aralığı 4 olan gövdeden ve üç ortaklama aşamasından sağ çıkmaları için $28\times 28$ Fashion-MNIST görüntülerini $224\times 224$ boyutuna üst örnekliyor, ardından 10 dönem boyunca eğitiyoruz:

<!--en:dd76aa9c-->
- **LeNet'ten daha hızlı yakınsama:** AlexNet, $\approx 0.22$ eğitim kaybı ve $\approx 0.25$ doğrulama kaybıyla 10 dönemde (LeNet'in 30 döneminin üçte biri) $\approx 91\%$ doğrulama doğruluğuna ulaşır.

<!--en:567ddc7c-->
- **Üst örnekleme neden tanısal bir kolaylıktır:** $64\times$ üst örnekleme hesaplamayı LeNet'e göre $2{,}250\times$ katlarken sıfır görsel bilgi ekler; basit 10 sınıflı bir veri kümesinde 1–2 puanlık doğruluk üstünlüğü model kapasitesi kadar ReLU, He ilklemesi ve kosinüs azalmasından gelir.

<!--en:e398de76-->
::: {.slide title="Fashion-MNIST Üzerinde İlk Katmanın Öğrendikleri"}

<!--en:947e1e93-->
[Ağırlık Güncellemelerini İnceleme]{.kicker}

<!--en:868db9c2-->
Başlangıçtaki rastgele `K0` ağırlıklarını eğitilmiş $11\times 11$ ilk katman filtrelerinden çıkarmak temsilin veri kümesi istatistiklerine nasıl uyum sağladığını gösterir:

<!--en:365da7d2-->
- **Küçük bağıl yer değiştirme:** On dönem, ilk katman ağırlıklarını başlangıçtaki He-normal büyüklüklerinin yalnızca $\approx 4\%$ kadarı kaydırır; bu yüzden ham ağırlık çizimleri hâlâ gürültülü görünür.

<!--en:b4de2b17-->
- **Yapılandırılmış düşük frekanslı güncellemeler:** $\mathbf{K}_{\text{trained}} - \mathbf{K}_0$ farkları pürüzsüz parlaklık rampaları ve geniş yönlü çubuklar oluşturur.

<!--en:3b501b73-->
- **Çözünürlük veriyle eşleşir:** $28\times 28$ gri tonlamalı görüntülerin $8\times$ üst örneklenmesi 8 pikselden daha ince gerçek bir ayrıntı içermediğinden $11\times 11$ filtreler keskin ImageNet kenarları yerine yumuşak gradyanlar öğrenir.

<!--en:cd77233b-->
::: {.slide title="Kavram Kontrolü: Alıcı Alanlar ve Bellek Dökümü"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:3aa51f18-->
Bu iki sistem ve mimari sorusunu çözün:

<!--en:f2645529-->
1. **İlk katman aritmetik yoğunluğu:** Conv1 katmanında $11{,}712$ adet float32 parametresi ($46.8\text{ KB}$) vardır ve görüntü başına $33.9\text{M}$ çarpma-toplama yapılır; Dense1 katmanında ise $26.22\text{M}$ adet float32 parametresi ($104.9\text{ MB}$) vardır ve $26.22\text{M}$ çarpma-toplama yapılır. $B=1$ yığın boyutunda okunan ağırlık baytı başına çarpma-toplama sayısının Conv1 ve Dense1 için oranı nedir?

<!--en:544642c2-->
2. **Uzamsal çıktı hesabı:** Conv1 katmanına ($11\times 11$, adım aralığı 4, dolgu 0) tam ImageNet AlexNet modelindeki gibi $227\times 227$ boyutlu bir RGB görüntüsü besleseydik ilk maksimum ortaklama katmanına hangi uzamsal ızgara girerdi ve üçüncü maksimum ortaklama katmanından sonra düzleştirilmiş vektör boyutu ne olurdu?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:7a13a8ed-->
1. **Conv1:** $33.9\text{M} / 46.8\text{ KB} \approx 724$ MAC/bayt (ağır biçimde hesaplama sınırlı). **Dense1:** $26.22\text{M} / 104.9\text{ MB} = 0.25$ MAC/bayt (neredeyse $2{,}900\times$ daha düşük aritmetik yoğunluk, ağır biçimde bellek bant genişliği sınırlı).

<!--en:e0f3aa8d-->
2. Conv1 katmanı $227 \to \lfloor(227 - 11)/4\rfloor + 1 = 55$ eşlemesi yapar. Ardışık adım aralığı 2 olan $3\times 3$ ortaklamalar $55$ $\to$ $27$ $\to$ $13$ $\to$ $6$ eşlemesini yapar; böylece son $256\times 6\times 6$ öznitelik haritası $9{,}216$ birime düzleştirilir (Dense1 katmanını $9216 \times 4096 = 37.7\text{M}$ ağırlığa çıkarır).

<!--en:7f134bd0-->
::: {.slide title="Özet: AlexNet'ten Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:93d75aff-->
| Kavram / bileşen | Matematiksel / yapısal biçim | Rolü ve sistem çıkarımı |

<!--en:b561cecf-->
| **Uçtan uca temsil öğrenme** | Geri yayılım Conv1–Conv5 ile Dense1–3 katmanlarını ortak günceller | AlexNet katılımı ImageNet ilk-5 hatasını %26.2'den %15.3'e indirerek SIFT/HOG yerini aldı |

<!--en:bbacd6a5-->
| **He ilklemesiyle (2015) ReLU** | $W \sim \mathcal{N}(0, 2/(c_{\textrm{i}}k^2))$ ile $\max(x, 0)$ | Etkin birimlerdeki $1$ türevi $4^{-K}$ sigmoid gradyan sönümlenmesini önler |

<!--en:56d23347-->
| **Örtüşmeli maksimum ortaklama** | $3\times 3$ pencere, adım aralığı $2$: $n \mapsto \lfloor(n-3)/2\rfloor + 1$ | En güçlü aktivasyonları korurken $224$ $\to$ $54$ $\to$ $26$ $\to$ $12$ $\to$ $5$ alt örneklemesi yapar |

<!--en:e1879c70-->
| **Hesaplama ve parametre ayrımı** | Evrişimler: 3.7Mn param (%8), 895Mn MAC (%95)<br>Yoğun başlık: 43.0Mn param (%92), 43Mn MAC (%5) | Evrişimler ağırlıkları uzamsal olarak yeniden kullanır; yoğun başlık belleği şişirir ve Dropout($0.5$) gerektirir |

<!--en:a6c4c949-->
| **Kosinüs ısınma çizelgesi** | $t_{\textrm{w}}$ boyunca $\eta_0$ değerine doğrusal tırmanış, ardından $\frac{\eta_0}{2}(1 + \cos\frac{\pi(t-t_{\textrm{w}})}{T-t_{\textrm{w}}})$ | Rastgele erken ağırlıkları kararlı kılar ve son yinelemelerin temizce yerleşmesini sağlar |
