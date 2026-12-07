<!--en:c4c997a5-->
# Evrişimli Ağlar İçin Modern Eğitim Reçeteleri

<!--en:ab7bab8c-->
Bu bölüm boyunca doğruluk farklarının doğrudan mimariye atfedilebilmesi için her alt konuda eğitim yordamını sabit tutmaya büyük özen gösterdik. Bu kontrollü koşullar altında bile yalnızca tepe öğrenme oranını değiştirmek VGG modelinin doğruluğunu 1.5 yüzde puan kaydırmıştı (:numref:`sec_blocks`). Yayımlanan kıyaslamalar çoğu zaman çok daha az kontrollüdür: yeni önerilen bir ağ en güncel optimizasyon ve düzenlileştirme hileleriyle eğitilir, ardından doğruluğu yıllar önce yazılmış bir makaleden kopyalanan klasik bir temel modelle karşılaştırılır. Bildirilen bir atılımın ne kadarı bizzat mimariden değil de *eğitim reçetesinden* (optimize edici, öğrenme oranı çizelgesi, veri artırma, düzenlileştirme ve eğitim süresi) kaynaklanır?

<!--en:ef4de680-->
:numref:`sec_resnet` içinde kurduğumuz ResNet-18 modelinin daha derin kardeşi ResNet-50 çarpıcı bir yanıt verir. :citet:`wightman2021resnet`, 2015 mimarisinin tek bir katmanını bile değiştirmeden ResNet-50 modelini 2020'lerin başındaki eğitim uygulamalarıyla yeniden eğitti ve ImageNet ilk-1 doğruluğunu %76.1 düzeyinden %80.4 düzeyine çıkardı: tamamen eğitim reçetesinden kaynaklanan 4.3 puanlık bir sıçrama. Bu kazanç, aradaki yıllarda yayımlanan pek çok yeni mimarinin iddia ettiği iyileştirmelere eşittir veya onları aşar. Dolayısıyla bir makale eski bir reçeteyle eğitilmiş temel modele karşı iki puanlık bir üstünlük iddia ettiğinde, övgüyü mimarinin mi yoksa reçetenin mi hak ettiğini bilemeyiz.

<!--en:a50801f9-->
Bu bölümde 2015 ile 2022 arasında nelerin değiştiğini inceliyor, her temel bileşeni birkaç satır kodla gerçekleştiriyor ve farkı doğrudan gözlemlemek üzere özdeş bir ResNet-18 modelini hem klasik hem de modern reçeteyle eğitiyoruz. Bu tekniklerin hiçbiri evrişimlere özgü değildir: bire bir aynı araç takımı modern Transformer eğitimine de güç vererek güncel derin öğrenme pratiği için genel bir temel oluşturur.

<!--en:b7d3f81b-->
## 2015'ten 2022'ye Eğitim Reçeteleri

<!--en:8981fbca-->
Özgün 2015 ResNet reçetesi halihazırda özenle ayarlanmıştı: momentumlu SGD (:numref:`sec_efficient_cnns`), ağırlık sönümü, basamaklı öğrenme oranı azaltımı (iki kez 10'a bölerek) ve yatay çevirmeli rastgele kırpma :cite:`He.Zhang.Ren.ea.2016`. İzleyen birkaç yıl boyunca araştırmacılar bu işleme hattının her bir parçasını önce tek tek, ardından büyük ölçekli sistematik bileşimler halinde yeniden ele aldı :cite:`He.Zhang.Zhang.ea.2019,wightman2021resnet`. :numref:`tab_recipe_2015_2022`, 2015 temel reçetesini 2020'lerin başındaki temsili bir reçeteyle karşılaştırır; hemen aşağıda her yeni bileşeni açıp gerçekleştiriyoruz.

<!--en:a9e73cbd-->
:2015 yılına ait bir ImageNet reçetesi ve 2020'lerin başından temsili bir yüksek doğruluk reçetesi. Sağdaki sütun evrensel bir standart değildir; güçlü reçeteler modele ve hesaplama bütçesine göre değişmeyi sürdürür.

<!--en:5025cb3a-->
| Bileşen | 2015 reçetesi | 2022 reçetesi |

<!--en:7bd86666-->
| Optimize edici | momentumlu SGD | AdamW veya LAMB; iyi ayarlanmış SGD rekabetçiliğini korur |

<!--en:f5c33644-->
| Çizelge | basamaklı azaltma (iki kez 10'a bölme) | doğrusal ısınmalı kosinüs sönümlemesi |

<!--en:87e49180-->
| Veri çoğaltma | rastgele kırpma, yatay çevirme | RandAugment, Mixup, CutMix, rastgele silme |

<!--en:8548bff3-->
| Düzenlileştirme | ağırlık sönümü | + etiket yumuşatma, stokastik derinlik |

<!--en:0db7158c-->
| Süre | 90 dönem | 300 ile 600 dönem arası |

<!--en:d1275538-->
| Değerlendirilen ağırlıklar | son ağırlıklar | ağırlıkların üstel hareketli ortalaması |

<!--en:bbf1305c-->
:numref:`tab_recipe_2015_2022` okunurken iki gözlem hayati önem taşır. İlk olarak satırlar birbirinden bağımsız değil, sıkı etkileşim içinde çalışır. Daha güçlü veri artırma ve düzenlileştirme eğitim amacına uyum sağlamayı zorlaştırır; bu da çok daha fazla eğitim dönemi gerektirerek eğitim çizelgelerinin neden 90 dönemden 300–600 döneme çıktığını açıklar. Düzenlileştirme gücü ile eğitim süresi birlikte ölçeklenmelidir: kısa bir eğitime ağır veri artırma yüklemek daha hafif bir reçeteye kıyasla doğruluğa çoğu zaman *zarar verir*.

<!--en:ace742e2-->
İkinci olarak optimize edici satırı tek tip bir zorunluluktan ziyade genişlemiş bir seçenek kümesini yansıtır. Adam gibi uyarlanabilir optimize ediciler (:numref:`chap_optimization` içinde eksiksiz işlenir) her koordinatın kabaca öğrenme oranı ölçeğinde güncellenmesi için her parametrenin gradyanını büyüklüğünün hareketli bir kestirimiyle normalleştirir. Klasik gerçekleştirimler bu yeniden ölçeklemeden önce ağırlık sönümünü gradyanın içine katarak ceza terimini istemeden bozuyordu. *AdamW* :cite:`Loshchilov.Hutter.2019` ağırlık sönümünü uyarlanabilir gradyan adımından ayırarak her ağırlığı doğrudan öğrenme oranı çarpı çürüme katsayısı oranında küçültür; bu temiz düzeltme görsel kıyaslamalar genelinde uyarlanabilir optimize edicileri iyi ayarlanmış SGD ile rekabetçi hale getirdi. (LAMB, AdamW optimize edicisinin büyük yığınlı bir akrabasıdır. Yukarıdaki %80.4'lük ResNet-50 modeli onunla, 600 dönem boyunca ikili çapraz entropi kaybıyla ve ağırlık ortalaması olmadan eğitilmiştir. Burada ona ihtiyacımız olmayacak.)

<!--en:fd526baf-->
## Bileşenleri Gerçekleştirme

<!--en:98edfcd0-->
Modern bileşenlerin her biri yalnızca birkaç satır kod tutar. Aşağıda etiket yumuşatmayı, kosinüs ısınma çizelgelerini, Mixup yöntemini, stokastik derinliği ve üstel ağırlık ortalamasını gerçekleştiriyoruz. (Standart görüntü dönüşümlerinin rastgele dizilerini ayarlanmış bir şiddette uygulayan RandAugment :cite:`cubuk2020randaugment` yöntemini atlıyoruz; çünkü pratikte değeri gerçekleştirimden çok ayarlamada yatan bir ön işleme kütüphanesi çağrısı olarak kullanılır.)

<!--en:b3b9e624-->
### Etiket Yumuşatma

<!--en:c65e6b69-->
One-hot hedefli standart çapraz entropi altında doğru sınıflandırılmış bir örnek üzerindeki kayıp, gerçek sınıfın logiti $+\infty$ yönünde büyüdükçe sınırsızca düşmeye devam eder. Hiçbir sonlu logit amaç fonksiyonunu minimize etmediğinden ağ sürekli aşırı ve kötü kalibre edilmiş bir güvene itilir. *Etiket yumuşatma* (label smoothing) :cite:`Szegedy.Vanhoucke.Ioffe.ea.2016`, keskin one-hot hedefi gerçek $y$ sınıfına $1-\epsilon$ ağırlık veren ve $\epsilon$ değerini tüm $K$ sınıfa düzgün dağıtan yumuşatılmış bir dağılımla değiştirerek bunu dizginler. Kestirilen softmax olasılıklarını $p_k$ ile yazarsak örnek başına kayıp şöyle olur:

<!--en:5e7af1ed-->
İlk terim $1-\epsilon$ ile ölçeklenmiş sıradan çapraz entropidir, ikinci terim ise herhangi bir sınıf olasılığının sıfıra itilmesini cezalandırır. Kayıp minimum değerine $p_y = 1-\epsilon+\epsilon/K$ ve $k \neq y$ için $p_k = \epsilon/K$ noktasında ulaşır; bu da logitler arasında temiz ve sonlu bir marja karşılık gelir. Halihazırda kendinden emin ve doğru bir kestirime yumuşatılmamış ve yumuşatılmış çapraz entropi altında ne olduğuna bakalım:

<!--en:5c2a9cce-->
$\epsilon = 0.1$ ile kayıp 0.0001 değerinden 0.67 değerine sıçrar. Üç sınıf için olası en küçük yumuşatılmış kayıp kabaca 0.29 olup kazanan logit diğerlerinin yaklaşık 3.3 önüne geçtiğinde elde edilir. Dolayısıyla 10 büyüklüğünde bir marj aşırı özgüvenli sayılarak cezalandırılır ve gradyanın yönü tersine çevrilerek aşırı logitler birbirinden daha da uzaklaştırılmak yerine ılımlı bir aralığa geri çekilir.

<!--en:67ba5751-->
### Isınmalı Kosinüs Çizelgeleri

<!--en:8df91990-->
Geleneksel basamaklı çizelgeler öğrenme oranını düzinelerce dönem boyunca sabit tutar ve ardından aniden 10 kat düşürür; bu da düşüş dönemlerini ayarlanması gereken ek hiperparametreler olarak işin içine sokar. Modern varsayılan yaklaşım :cite:`Loshchilov.Hutter.2016` AlexNet bölümünden bu yana (:numref:`sec_alexnet`) tanıdıktır: $t_\textrm{w}$ adım boyunca 0'dan $\eta_0$ tepe oranına doğrusal bir *ısınma* ve ardından $T$ adımında 0'a inen pürüzsüz bir yarım kosinüs *sönümlemesi*. Erken ıraksamayı önlemenin ötesinde ısınma, tam boy adımlar başlamadan önce yığın normalleştirmenin hareketli istatistiklerine ve uyarlanabilir optimize edici momentlerine oturmaları için zaman tanırken kosinüs sönümlemesi ani düşüş eşiklerini tamamen ortadan kaldırır. Aşağıda dönem başına 79 mini yığınla, bu bölümün ilerisindeki deneyimizde kullanılan ufuklarla bire bir eşleşecek biçimde `step_decay` (iki dönem ısınmalı 30 dönem) ile `d2l.cosine_warmup` (üç dönem ısınmalı 45 dönem) eğrilerini yan yana çiziyoruz.

<!--en:1c567062-->
### Mixup

<!--en:d8821c75-->
*Mixup* :cite:`zhang2018mixup`, eğitim örneği çiftlerinin dışbükey birleşimleri üzerinde eğitim yaparak bir sınıflandırıcıyı düzenlileştirir. Her mini yığın için bir $\lambda \sim \mathrm{Beta}(\alpha, \alpha)$ karıştırma katsayısı örnekler ve her $i$ örneğini rastgele karıştırılmış bir $j$ eşiyle eşleştirerek şu çifti oluşturur:

<!--en:b675a511-->
burada $\mathbf{y}_i$ ve $\mathbf{y}_j$ birer one-hot sınıf vektörü olduğundan $\tilde{\mathbf{y}}$ yumuşak bir hedef dağılımdır. Çapraz entropi hedef dağılımına göre doğrusal olduğundan $\tilde{\mathbf{y}}$ üzerindeki kayıp, $y_i$ ve $y_j$ hedeflerine karşı hesaplanan çapraz entropilerin $\lambda$ ağırlıklı toplamına eşittir; bunun hesaplanması daha basit ve hızlıdır. Kestirimleri eğitim çiftleri arasında doğrusal aradeğerleme yapmaya teşvik etmek tekil noktalar çevresindeki keskin ezberlemeyi kırar. Tipik küçük değerlerde ($\alpha \in [0.1, 0.2]$) Beta dağılımı 0 ve 1 yakınında yoğunlaşarak çoğu mini yığını hafifçe tedirgerken birkaçını güçlü biçimde harmanlar. Aşağıda mini yığın başına paylaşımlı tek bir $\lambda$ kullanarak `mixup` fonksiyonunu gerçekleştiriyor ve :numref:`sec_convnext` içinde yeniden kullanmak üzere `d2l` içine kaydediyoruz.

<!--en:5a3a29de-->
Etkiyi net biçimde görselleştirmek için bir Fashion-MNIST giysi mini yığınını $\lambda$ değerini 0.5 yakınında yoğunlaştıran $\alpha = 2$ ile karıştırıyoruz (eğitimde çok daha küçük bir $\alpha$ kullanılır). Üst satır özgün görüntüleri, alt satır ise üst üste bindirilmiş karışımlarını gösterir.

<!--en:0ac1df1d-->
Mixup gerçek fotoğraflarda hiç rastlanmayan hayaletimsi çift pozlamalar ürettiğinden, *CutMix* :cite:`yun2019cutmix` bunun yerine uzamsal harmanlama yapar: bir görüntüden dikdörtgen bir yama kesip diğerinin üzerine yapıştırır ve her pikseli yerel olarak gerçekçi tutarken etiketleri yamanın alanıyla orantılı biçimde karıştırır. Pek çok modern görsel reçete mini yığından mini yığına Mixup ile CutMix arasında rastgele geçiş yapar (aşağıdaki alıştırmalara bakın).

<!--en:8d5fe393-->
### Stokastik Derinlik

<!--en:4faa31ef-->
Seyreltme (:numref:`sec_dropout`) eğitim sırasında tekil aktivasyonları rastgele sıfırlarken, *stokastik derinlik* :cite:`huang2016stochasticdepth` artık dalların tamamını rastgele düşürür: $p$ olasılıkla bir bloğun artık dalı atlanır ve blok girdisini doğrudan karşıya geçirerek fiilen daha sığ alt ağlardan oluşan bir topluluğu eğitir. Birim kısayol sinyal akışını her zaman koruduğu için artık bağlantılar bu işlemi güvenli kılar. $\mathbf{x} + f(\mathbf{x})$ hesaplayan bir blokta stokastik derinlik dalı şu ifadeyle değiştirir:

<!--en:81025784-->
Tıpkı ters ölçekli seyreltmede olduğu gibi $1/(1-p)$ ile ölçeklemek eğitim sırasında beklenen dal çıktısını değiştirmeden korur; böylece değerlendirme zamanında hiçbir yeniden ölçekleme gerekmez. Modern gerçekleştirimler $b$ değerini mini yığındaki her örnek için bağımsız örnekler (aşağıdaki `drop_path`, ConvNeXt için `d2l` içine kaydedilmiştir). `d2l.Residual` (:numref:`sec_resnet`) sınıfından türeterek kısayolu eklemeden hemen önce artık dalı düşürüyoruz; eğitim kipinde $p = 0.5$ ile bloktan 1000 rastgele girdi geçirildiğinde çıktıların kabaca yarısı $\mathrm{ReLU}(\mathbf{x})$ ile bire bir eşleşmelidir.

<!--en:245ba973-->
MXNet eğitim kipini genel bir bayrakta tutar ve `npx.dropout` ağ çalışırken (melezleştirilmiş bir ağın içinde de) bunu okur. MXNet `drop_path` fonksiyonu örnek başına tek çekiliş yapan bir seyreltmedir ve bu nedenle `training` argümanı almaz.

<!--en:e3bef312-->
Derin mimarilerde $p$ düşürme olasılığı genellikle en erken blokta 0'dan en derin blokta 0.1–0.5 tepe değerine doğrusal olarak yükselir. Örnek bazlı maskelemenin düşürülen örnekleri sıfırlamadan önce her dalı yine de hesapladığına, yani eğitimi hızlandırmadan düzenlileştirme yaptığına dikkat edin; özgün mini yığın bazlı formülasyon ise blok başına tek bir $b$ çeker ve hesaplamadan tasarruf etmek için düşürülen dalları tamamen atlayabilir.

<!--en:51464ebd-->
### Ağırlık Ortalaması Alma

<!--en:1f45044f-->
:numref:`tab_recipe_2015_2022` içindeki son satır neredeyse sıfır ek maliyetle daha temiz genelleme sunar. Eğitimin sonuna doğru mini yığın gürültüsü parametrelerin düşük kayıplı bir çanağın tabanında sekmesine yol açar; dolayısıyla son adımların ortalamasını almak tek bir kayıt noktasına kıyasla çanağın merkezine daha yakın bir noktaya iner. *Stokastik ağırlık ortalaması* (SWA) :cite:`Izmailov.Podoprikhin.Garipov.ea.2018` eğitimin sonlarında anlık görüntülerin eşit ağırlıklı ortalamasını alırken, modern görsel reçeteler çoğunlukla yığın normalleştirmenin hareketli istatistikleri için kullandığı özyinelemenin bire bir aynısı olan (:numref:`sec_batch_norm`) bir *üstel hareketli ortalama* (EMA) tutar. Her optimize edici adımından sonra eğitilebilir parametrelerin bir *gölge kopyası* olan $\bar{\theta}$, en son $\theta$ ağırlıklarını $\rho$ sönümleme katsayısıyla harmanlar:

<!--en:707dbcc2-->
$k$ adım önceki parametreler $(1-\rho)\rho^k$ ağırlığını taşır; bu da kabaca $1/(1-\rho)$ adımlık etkin bir ortalama ufku verir ($\rho = 0.99$ için 100 adım). Optimizasyon her zamanki gibi $\theta$ ağırlıklarını güncellemeyi sürdürürken değerlendirme aşamasında $\bar{\theta}$ devreye alınır. (Yığın normalleştirmenin hareketli istatistikleri eğitilebilir ağırlık değil tampon olduğundan, aşağıdaki bir alıştırma bunların EMA ağırlıklarıyla en iyi nasıl eşleştirileceğini inceler.) $\rho$ seçimindeki ödünleşimi görmek için 50 adımda 0'dan 1'e tırmanan ve ardından 1 çevresinde gürültülü biçimde salınan yapay bir ağırlığı izleyelim.

<!--en:18a8712b-->
$\rho = 0.9$ değerinde (~10 adımlık ufuk) gölge ağırlık tırmanışı yaklaşık 10 adım geriden izler ve ardından gürültüyü çarpıcı biçimde sönümler. $\rho = 0.99$ değerinde (~100 adımlık ufuk) daha da pürüzsüzdür, ancak o kadar geride kalır ki 200 adım sonunda bile hâlâ 1 değerinin yaklaşık %20 altında oturur. Bu durum EMA yönteminin temel tuzağını gösterir: $1/(1-\rho)$ toplam çalıştırma uzunluğuna kıyasla büyük olduğunda gölge kopya iyileşen ağırlıkların gerisinde kalır ve son kayıt noktasından daha düşük performans gösterir. Bu nedenle 0.999 veya 0.9999 gibi çok büyük sönümleme katsayıları yalnızca uzun eğitim çalıştırmalarına aittir.

<!--en:c75ec7c4-->
## Tek Ağ Üzerinde İki Reçete

<!--en:2887d925-->
Şimdi bu parçaları bir araya getirelim ve sabit tek bir mimari üzerinde baş başa bir sınama yürütelim: He ilklemesiyle (:numref:`sec_numerical_stability`) `d2l.Residual` bloklarından yeniden kurulan :numref:`sec_resnet` içindeki ResNet-18. Eğitimi $96 \times 96$ boyutuna yeniden ölçeklenmiş 10 000 Fashion-MNIST görüntüsünden oluşan rastgele bir alt küme üzerinde (her çalıştırmada iki reçetede ortak kullanılır) yapıyoruz: daha az eğitim örneği kullanmak tekrarlanan deneyleri hızlı tutarken düzenlileştirmenin rolünü belirginleştirir. Her iki reçete de adım çizelgelerini doğrudan `lr` ve `num_steps` değerlerinden hesaplar.

<!--en:fea68a3a-->
Her iki model de bire bir aynı mimariyi ve eğitim bölünmesini paylaşırken optimizasyon ve düzenlileştirme reçetesini tamamen değiştirir. *Reçete A* 2015 pratiğini yansıtır: 0.9 momentumlu SGD, $5 \times 10^{-4}$ bağlaşık ağırlık sönümü, iki dönem doğrusal ısınmanın ardından eğitimin %60 ve %85 noktalarında 10 kat düşüş içeren 0.05 tepe öğrenme oranı, yalın çapraz entropi kaybı ve 30 dönem. (İki dönemlik kısa ısınma, büyük mini yığınlı SGD için :citet:`Goyal.Dollar.Girshick.ea.2017` tarafından sunulan küçük bir modern kararlılaştırıcıdır: bu olmadan 0.05 oranındaki yığın normalleştirmeli SGD çalıştırmalarımızın yaklaşık üçte birinde 1. dönemde ıraksadı.) *Derli toplu modern reçetemiz* ise 0.05 ağırlık sönümlü AdamW, üç dönem ısınma ve kosinüs sönümlemeli 0.002 tepe öğrenme oranı, etiket yumuşatma ($\epsilon = 0.1$), Mixup ($\alpha = 0.2$) ve (modern düzenlileştirmenin gerektirdiği daha uzun ufku yansıtan) 45 dönem kullanır. Çalışma süresini yönetilebilir tutmak amacıyla RandAugment, CutMix, stokastik derinlik ve EMA adımlarını dışarıda bırakarak tam menünün yalın bir alt kümesini sınar.

<!--en:f5fb9f2a-->
İki ağırlık sönümü sayısı arasındaki 100 katlık farka (0.05 karşısında $5 \times 10^{-4}$) aldanmayın. Adım başına gerçek kesirli küçülme öğrenme oranı çarpı ağırlık sönümüdür: tepe oranda bu değer AdamW için $0.002 \times 0.05 = 10^{-4}$ iken SGD için $0.05 \times 5 \times 10^{-4} = 2.5 \times 10^{-5}$ olur; momentum bunu on kata kadar büyüttüğünden SGD'nin etkin çürümesi aslında daha güçlüdür. Son olarak her iki reçete de doğrulama kaybını karıştırılmamış doğrulama görüntüleri üzerinde yalın çapraz entropiyle değerlendirir; etiket yumuşatma ve Mixup yalnızca eğitim amacını değiştirir.

<!--en:78e3dda8-->
İlk olarak Reçete A'yı 30 dönem boyunca eğitiyor ve 10 000 görüntülük tam doğrulama bölünmesi üzerinde değerlendiriyoruz.

<!--en:325c0fac-->
Ardından bire bir aynı mimariyi bire bir aynı eğitim alt kümesi üzerinde derli toplu modern reçeteyle 45 dönem boyunca eğitiyoruz.

<!--en:8a5de035-->
:numref:`tab_recipe_results`, tekrarlanan çalıştırmalar genelindeki doğrulama doğruluğu aralığını raporlar (her çalıştırma yeni bir 10 000 görüntülük alt küme, ilkleme ve mini yığın sırası çeker).

<!--en:8c39c630-->
:Her iki reçete altında aynı ResNet-18 ($96 \times 96$ çözünürlükte 10 000 Fashion-MNIST eğitim görüntüsü; doğrulama doğruluğu, tekrarlanan çalıştırmalar üzerindeki aralık).

<!--en:156e6023-->
| Reçete | Dönem | Doğrulama doğruluğu |

<!--en:ce822964-->
| A (2015): SGD, ısınma, basamaklı azaltma | 30 | %89–90.5 |

<!--en:55920dc8-->
| Derli toplu modern: AdamW, kosinüs, yumuşatma, Mixup | 45 | %90.5–91 |

<!--en:3710cf17-->
Aynı 10 000 görüntülük alt küme üzerindeki eşleştirilmiş her çalıştırmada `ModernRecipe`, (RandAugment, CutMix, stokastik derinlik ve EMA adımlarını dışarıda bıraktığı halde) `ClassicRecipe` modelini 0.5–1.5 yüzde puan geride bırakır. Bu karşılaştırmaya üç pratik ders eşlik eder:

<!--en:f3391242-->
1. **Paket karşılaştırmalar ve çıkarma çalışmaları:** Optimize edici, çizelge, kayıp, çoğaltma ve dönem bütçesi birlikte değiştiğinden en çok hangi bileşenin katkı verdiğini yalnızca teker teker yapılan bir çıkarma çalışması (Alıştırma :exref:`ex_training-recipes-ablation`) yalıtabilir; üstelik AdamW ($0.002$) ile SGD ($0.05$) arasında optimal öğrenme oranları $25\times$ farklılaştığından her optimize edici değişiminde öğrenme oranı yeniden ayarlanmalıdır.

<!--en:6ca54307-->
2. **Reçeteler arasında ham eğitim kayıplarını asla karşılaştırmayın:** `ClassicRecipe` altında eğitim kaybı sıfıra doğru çakılırken logitler aşırı özgüvenli hale geldikçe doğrulama kaybı 0.4–0.5 aralığına geri sıçrar; `ModernRecipe` altında ise doğrulama kaybı 0.4 altına inerken Mixup ve etiket yumuşatma yumuşak ve harmanlanmış bir eğitim amacını değerlendirdiği için eğitim kaybı doğrulama kaybından *daha yüksek* kalır.

<!--en:fc4d6290-->
3. **Yayımlanmış liderlik tablolarını okumak:** Eğitim reçeteleri tek başına sabit bir ResNet-50 modelini $>4$ ImageNet puanı oynattığından :cite:`wightman2021resnet`, eski bir makaleden kopyalanmış temel modele karşı ileri sürülen 1 puanlık iddia reçeteyle mimariyi birbirine karıştırır. Eşleştirilmiş reçeteler altında bile ImageNet üzerindeki test kümesi gürültüsü ve çoklu nesne belirsizliği :cite:`Recht.Roelofs.Schmidt.ea.2019,beyer2020imagenetreal`, nesne algılama veya bölütlemeye aktarımın omurga kalitesini ölçmede bir puanın altındaki ImageNet ilk-1 farklarından çoğu zaman daha keskin bir sınama olduğu anlamına gelir.

<!--en:30ac03ff-->
## Özet

<!--en:9f75b629-->
2015 ile 2020'lerin başı arasında evrişimli ağ eğitim reçeteleri her eksende evrim geçirdi: ayrıştırılmış ağırlık sönümlü uyarlanabilir optimize ediciler (AdamW, LAMB), kosinüs ısınma çizelgeleri, RandAugment/Mixup/CutMix, etiket yumuşatma, stokastik derinlik, daha uzun eğitim ufukları ve EMA ağırlık ortalaması. Böyle bir reçete (LAMB, kosinüs çizelgesi, Mixup ve CutMix ile RandAugment, stokastik derinlik, 600 dönem ve ağırlık ortalaması olmadan) değiştirilmemiş bir ResNet-50 modelini ImageNet üzerinde %76.1 düzeyinden %80.4 düzeyine çıkardı. Her bileşen yalnızca birkaç satır kod gerektirir ve derli toplu bir alt küme `FashionMNIST10k` üzerinde ResNet-18 modelini güvenilir biçimde iyileştirir. Sırada :numref:`sec_convnext`, modern reçeteyi sabit tutup bizzat ResNet mimarisini adım adım modernleştirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:73308c8d-->
1. **İkili çapraz entropi ve Mixup.** :citet:`wightman2021resnet`, ImageNet sınıflandırıcılarını $K$ yönlü softmax çapraz entropi yerine ikili çapraz entropiyle ($K$ sınıfın her birini bağımsız birer sigmoid ikili sınıflandırma görevi gibi ele alarak) eğitir. Harmanlanmış bir görüntü aynı anda iki farklı sınıftan nesneler içerdiğinde bağımsız sigmoid çıktılarının neden Mixup ve CutMix ile doğal biçimde eşleştiğini açıklayın.

<!--en:266b1851-->
1. [code] **CutMix.** CutMix :cite:`yun2019cutmix`, $\lambda \sim \mathrm{Beta}(1, 1) = \mathrm{Uniform}(0, 1)$ örnekler ve karıştırılmış eş görüntüden $1 - \lambda$ hedef alan kesrini kaplayan rastgele bir dikdörtgen yamayı yapıştırır. Dikdörtgeni görüntü sınırlarına kırptıktan sonra korunan piksellerin *tam* kesrini kullanarak one-hot etiketleri karıştıran `cutmix` fonksiyonunu `mixup` yerine doğrudan takılabilir bir türev olarak gerçekleştirin. `FashionMNIST10k` üzerinde `ModernRecipe` modelini bir kez Mixup yerine CutMix ile, bir kez de her mini yığında Mixup ve CutMix arasında rastgele geçiş yaparak eğitin; doğrulama doğruluğunu :numref:`tab_recipe_results` ile karşılaştırın.

<!--en:7be79003-->
1. [code] **Ağırlık ortalaması ufku (EMA).** Her optimize edici adımından sonra gölge ağırlıkları güncelleyip doğrulama doğruluğunu gölge parametrelerle değerlendirerek `EMA` sınıfını `ModernRecipe` içine tümleştirin. :eqref:`eq_ema` içindeki sönümleme katsayısını $\rho \in \{0.9, 0.99, 0.999\}$ kümesinde tarayın. En iyi performans gösteren $\rho$ değerini $1/(1-\rho)$ etkin ufku ve toplam adım sayısıyla ($45 \times 79 = 3{,}555$) ilişkilendirin; EMA ağırlıkları değerlendirilirken yığın normalleştirmenin hareketli istatistiklerinin nasıl ele alınması gerektiğini açıklayın.

<!--en:26db2a61-->
1. [code] **Teker teker reçete çıkarma çalışması.** ● :numref:`tab_recipe_results` içinde beş bileşenin tamamı aynı anda değiştiğinde `ModernRecipe`, `ClassicRecipe` modelini 0.5–1.5 yüzde puan geçer.
    1. Çalıştırmadan çalıştırmaya doğrulama doğruluğunun standart sapmasını kestirmek için `FashionMNIST10k` üzerinde hem `ClassicRecipe` hem de `ModernRecipe` modellerini beşer kez çalıştırın.
    1. `ModernRecipe` modelinden başlayarak her seferinde tek bir bileşeni `ClassicRecipe` karşılığına geri döndürün: (i) Mixup adımını kaldırın, (ii) etiket yumuşatmayı kaldırın, (iii) kosinüs ısınmasını `step_decay` ile değiştirin, (iv) AdamW optimize edicisini momentumlu SGD ile değiştirin (tepe öğrenme oranını $0.05$ olarak yeniden ayarlayarak) ve (v) eğitimi 45 dönemden 30 döneme kısaltın. Hangi tekil değişiklikler çalıştırmalar arası gürültü tabanını aşıyor?
    1. Mixup ve etiket yumuşatma açıkken optimize edici (SGD ve AdamW) $\times$ çizelge (`step_decay` ve `cosine_warmup`) için $2 \times 2$ tabloyu tamamlayın. Optimize edici ile çizelge etkileşime giriyor mu?
   :exlabel:`ex_training-recipes-ablation`

<!--en:b10df53f-->
1. [code] **Reçetede stokastik derinlik.** ● Derli toplu modern reçetemiz stokastik derinliği dışarıda bırakmıştı. Bunu `ResNet18` modeline geri ekleyin:
    1. $1 \times 1$ kısayollu adım aralığı 2 alt örnekleme bloklarını destekleyecek biçimde `StochasticResidual` sınıfını genişletin ve düşürme olasılıkları 1. blokta $0$'dan 8. blokta $p_{\max}$ değerine doğrusal artan `ResNet18` modelini kurun. İleri geçiş başına beklenen etkin artık dal sayısı $p_{\max}$ parametresinin bir fonksiyonu olarak nedir?
    1. `FashionMNIST10k` üzerinde `ModernRecipe` altında ($p_{\max} = 0$ ile karşılaştırarak) $p_{\max} \in \{0.1, 0.2, 0.5\}$ değerlerini tarayın. Sığ bir 8 blokluk ağ büyük $p_{\max}$ değerlerinden neden 50 veya 100 blokluk bir ağa göre daha az yararlanır?
    1. Blok başına tek bir $b$ Bernoulli değişkeni çeken ve $b = 0$ olduğunda artık dalı hesaplamayı tamamen atlayan :citet:`huang2016stochasticdepth` mini yığın bazlı türevini gerçekleştirin. $p_{\max} = 0.5$ noktasında atlanan dalların kuramsal oranını ölçülen gerçek eğitim süresi azalmasıyla karşılaştırın.

<!--en:1bf530dd-->
[Tartışmalar](https://d2l.discourse.group/t/36761)

<!--en:8e1d1a79-->
Evrişimli Ağlar İçin Modern Eğitim Reçeteleri<br>**AdamW · kosinüs ısınması · etiket yumuşatma · Mixup ve CutMix · stokastik derinlik · EMA ağırlık ortalaması**

<!--en:967ae85e-->
::: {.slide title="Bildirilen Mimari Kazançları Neden Çoğu Zaman Reçete Kazancıdır?"}

<!--en:41a9af55-->
[Motivasyon ve Kıyaslama Karışıklığı]{.kicker}

<!--en:38eafcaf-->
- **ResNet-50 geri dönüyor (Wightman vd., 2021):** Eğitim reçetesini güncellemek *hiç değiştirilmemiş* bir 2015 ResNet-50 modelini LAMB, BCE kaybı, RandAugment/Mixup/CutMix ve 600 dönem kullanarak ImageNet üzerinde **$76.1\%$ düzeyinden $80.4\%$ düzeyine** (+4.3 puan) taşır.

<!--en:ea9cc06f-->
- **Bilimsel kural:** Mimarileri her zaman eşleştirilmiş eğitim reçeteleri altında karşılaştırın; yeniden eğitilmemiş bir temel modele karşı alınan 1–2 puanlık kazanç reçeteyle mimariyi birbirine karıştırır.

<!--en:47d63efd-->
::: {.slide title="Görsel Eğitim Reçetelerinin Evrimi (2015 ve 2022)"}

<!--en:12640fed-->
[Modern Reçete Menüsü]{.kicker}

<!--en:620a13b1-->
- **Veri ve ileri geçiş:** RandAugment + Mixup + CutMix + stokastik derinlik (`drop_path`).

<!--en:c48ef72c-->
- **Amaç fonksiyonu ve optimize edici:** Etiket yumuşatma ($\epsilon = 0.1$) + AdamW veya LAMB (ayrıştırılmış ağırlık sönümü) + 300–600 dönem boyunca doğrusal ısınma ve yarım kosinüs sönümlemesi.

<!--en:eff40975-->
- **Kayıt noktası:** Çoğunlukla gölge üstel hareketli ortalama (EMA) $\bar{\boldsymbol{\theta}}_T$; $80.4\%$ sonucuna ulaşan ResNet-50 çalıştırması bunu kullanmamıştır.

<!--en:b09bebf5-->
::: {.slide title="AdamW Ayrıştırılmış Ağırlık Sönümü ve Bağlaşık SGD Karşılaştırması"}

<!--en:9d99e476-->
[Optimize Edici İşleyişi]{.kicker}

<!--en:cf6dabdc-->
- **L2 neden Adam içinde başarısız olur:** $\lambda \boldsymbol{\theta}_t$ terimini $\sqrt{\hat{\mathbf{v}}_t}$ değerine bölmek yüksek gradyanlı ağırlıkları *daha az* küçültür.

<!--en:e1d8c97f-->
- **Optimize ediciler arası karşılaştırma:** Adım başına kesirli çürüme çarpımı $\eta_0 \lambda$ değerini karşılaştırın (AdamW için $0.002 \times 0.05 = 10^{-4}$).

<!--en:ae58226a-->
::: {.slide title="Etiket Yumuşatma: Optimal Logit Marjlarını Sınırlama"}

<!--en:f2895473-->
[Kayıp Düzenlileştirmesi]{.kicker}

<!--en:4066a510-->
Standart one-hot çapraz entropi ($-\log p_y$) altında kaybı sıfıra sürmek gerçek sınıf logitini $z_y \to +\infty$ yönüne zorlayarak aşırı özgüvenli ve kötü kalibre edilmiş kestirimler üretir:

<!--en:0c324d55-->
- **Yumuşatılmış hedef dağılım:** *Etiket yumuşatma* (Szegedy vd., 2016) gerçek $y$ sınıfına $1 - \epsilon$ olasılık verir ve $\epsilon$ değerini tüm $K$ sınıfa düzgün dağıtır (her birine $\epsilon / K$):
  $$l_\epsilon(\mathbf{p}, y) = -(1 - \epsilon)\log p_y - \frac{\epsilon}{K} \sum_{k=1}^K \log p_k$$

<!--en:c63fe72c-->
- **Sonlu optimal logit farkı:** $p_y^* = 1 - \epsilon + \epsilon/K$ ve $p_k^* = \epsilon/K$ ($k \neq y$) olduğunda minimize edilir; bu da tam sonlu $z_y^* - z_k^* = \log\bigl(1 + \frac{K(1-\epsilon)}{\epsilon}\bigr)$ logit marjında gerçekleşir (örneğin $K=3, \epsilon=0.1$ için $\approx 3.33$).

<!--en:20733a37-->
- **Aşırı özgüveni cezalandırmak:** $(10, 0, 0)$ logitlerinde $\epsilon=0.1$ seçimi kaybı $0.0001$ değerinden $0.67$ değerine yükselterek aşırı logitleri geri çeker:

<!--en:a4e33015-->
::: {.slide title="Basamaklı Azaltma ve Doğrusal Isınmalı Kosinüs Sönümlemesi"}

<!--en:3f8bdcbc-->
[Öğrenme Oranı Çizelgeleri]{.kicker}

<!--en:f56fcb4e-->
30 dönemlik basamaklı çizelgemizi 45 dönemlik kosinüs ısınma çizelgemize karşı çizmek modern reçetelerin ayrık basamak düşüşlerini neden terk ettiğini gösterir:

<!--en:cda8041a-->
- **Isınma ($0 \le t < t_{\textrm{w}}$):** $\eta_t = \eta_0 \cdot (t / t_{\textrm{w}})$ ile doğrusal yükselerek tam adımlar başlamadan önce BatchNorm hareketli istatistiklerinin ve AdamW ikinci momentleri $\hat{\mathbf{v}}_t$ değerlerinin dengelenmesini sağlar.

<!--en:c2642ee2-->
- **Yarım kosinüs sönümlemesi ($t_{\textrm{w}} \le t \le T$):**
  $$\eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi(t - t_{\textrm{w}})}{T - t_{\textrm{w}}}\right)$$
  Düşüş dönemi ayarlamasını ortadan kaldırır ve $T$ adımında pürüzsüzce $0$ değerine iner.

<!--en:dc7cd99a-->
::: {.slide title="Mixup ve CutMix: Örnekleri ve Etiketleri Harmanlama"}

<!--en:3593950d-->
[Veri Artırma]{.kicker}

<!--en:f5eb25af-->
- **Dışbükey birleşimler ($\lambda \sim \mathrm{Beta}(\alpha, \alpha)$):** Mixup görüntülerin tamamını harmanlar; CutMix alanı $1-\lambda$ olan dikdörtgen bir yamayı yapıştırır ve etiketleri alana göre karıştırır.

<!--en:f8066232-->
::: {.slide title="Mixup Görselleştirmesi ve CutMix ile Karşılaştırma"}

<!--en:71b43dec-->
[Çoğaltma Geometrisi]{.kicker}

<!--en:e1585c10-->
Eğitim sırasında $\alpha = 0.2$ seçimi $\lambda$ değerini $0$ ve $1$ yakınında yoğunlaştırır; aşağıda üst üste binmiş giysi karışımları net görünsün diye $\alpha = 2.0$ ($\lambda \approx 0.5$) ile çizim yapıyoruz:

<!--en:61e293f8-->
- **Doğrusal karar sınırları:** Ağ kestirimlerini eğitim manifoldu dışında keskin salınımlar yapmak yerine sınıflar arasında doğrusal geçiş yapmaya zorlar.

<!--en:5bb91583-->
- **CutMix (Yun vd., 2019):** Küresel alfa harmanlaması hayaletimsi çift pozlamalar oluşturduğundan, CutMix $\mathbf{x}_j$ görüntüsünden alan kesri $1 - \lambda$ olan dikdörtgen bir yamayı $\mathbf{x}_i$ üzerine yapıştırır ve yerel piksel istatistiklerini koruyarak etiketleri tam yama alanına göre karıştırır.

<!--en:67a18c6f-->
::: {.slide title="Stokastik Derinlik: Artık Dalların Tamamını Düşürme"}

<!--en:f8bf7148-->
[Yapısal Düzenlileştirme]{.kicker}

<!--en:a5b18102-->
- **Örtük derinlik topluluğu:** $p_\ell = (\ell/L)p_{\max}$ doğrusal çizelgesiyle örnek bazında artık dalların tamamını düşürür.

<!--en:5cbb04ea-->
- **Beklenti korunumu:** $1/(1-p_\ell)$ ile ölçeklemek $\mathbb{E}[\mathbf{x}_{\ell+1}] = \mathbf{x}_\ell + f(\mathbf{x}_\ell)$ eşitliğini korur; böylece değerlendirmede $b \equiv 1$ kullanılır.

<!--en:b313c488-->
::: {.slide title="`drop_path` Fonksiyonunu Gerçekleştirme ve Doğrulama"}

<!--en:122bdc92-->
[Stokastik Derinlik Kodu]{.kicker}

<!--en:0e46f917-->
::: {.slide title="`drop_path` Fonksiyonunu Gerçekleştirme ve Doğrulama (Devamı)"}

<!--en:122bdc92-2-->
[Stokastik Derinlik Kodu]{.kicker}

<!--en:596e3671-->
Örnek başına bir Bernoulli maskesi örnekleyip (`shape = (B, 1, 1, 1)`) `StochasticResidual(p=0.5)` içinden 1000 girdi geçirmek, örneklerin yarısının dalı atlayarak $\textrm{ReLU}(\mathbf{X})$ ile bire bir aynı çıktıyı verdiğini doğrular:

<!--en:5de347cc-->
::: {.slide title="Model Ağırlıklarının Üstel Hareketli Ortalaması (EMA)"}

<!--en:9570a38b-->
[İterasyon Ortalaması]{.kicker}

<!--en:5bd29606-->
Yakınsama yakınında mini yığın gürültüsü SGD/AdamW iterasyonları olan $\boldsymbol{\theta}_t$ değerlerinin düz bir kayıp vadisinin duvarları arasında sekmesine neden olur. Eğitilemez bir $\bar{\boldsymbol{\theta}}_t$ gölge kopyası tutmak bu salınımın ortalamasını alır:

<!--en:b95c5816-->
- **Her optimize edici adımından sonra EMA güncellemesi:**
  $$\bar{\boldsymbol{\theta}}_t \leftarrow \rho\,\bar{\boldsymbol{\theta}}_{t-1} + (1 - \rho)\,\boldsymbol{\theta}_t$$

<!--en:d2c9e65f-->
- **Etkin bellek ufku $1/(1-\rho)$:** $\boldsymbol{\theta}_{t-k}$ adımı $(1-\rho)\rho^k$ ağırlığını taşır.

<!--en:c8a46f64-->
- **Tuzak (ufuk ve çalıştırma uzunluğu):** $\rho = 0.99$ değerinde ($100$ adımlık ufuk) gölge yörünge 200. adımda bile 50 adımlık bir rampanın $20\%$ gerisinde kalır. Her zaman $1/(1-\rho) \ll T$ seçin (örneğin $\rho = 0.9999$ yalnızca $>50{,}000$ adımlık çalıştırmalar içindir).

<!--en:9b9ffadb-->
::: {.slide title="Kontrollü Deney: İki Reçete Altında Tek Bir ResNet-18"}

<!--en:b2dd487e-->
[Baş Başa Karşılaştırma]{.kicker}

<!--en:5ff67b96-->
- **`FashionMNIST10k` üzerinde aynı 11.2M ResNet-18:** `ClassicRecipe` (30 dönem, SGD $\eta_0=0.05$, basamak düşüşleri, 1-hot CE) ile `ModernRecipe` (45 dönem, AdamW $\eta_0=0.002$, kosinüs ısınması, Mixup $0.2$, etiket yumuşatma $0.1$) karşılaştırılır.

<!--en:a31b360e-->
- **Sonuç:** `ModernRecipe` eşleştirilmiş her çalıştırmayı **+0.5 ile +1.5 yüzde puan arasında** kazanır ($89.0\text{--}90.5\%$ karşısında $90.5\text{--}91.0\%$).

<!--en:c4ffaa83-->
::: {.slide title="Klasik ve Modern Eğitim Adımlarını Gerçekleştirme" except="tensorflow"}

<!--en:bf90e49c-->
[Reçete Gerçekleştirimi]{.kicker}

<!--en:1d35e97e-->
`ClassicRecipe` ve `ModernRecipe` aynı `ResNet18` yapısını paylaşır, yalnızca iki metotta ayrılır:

<!--en:34f62700-->
::: {.slide title="Reçeteleri Gerçekleştirme: Çizelge ve Bağlaşık Ağırlık Sönümü" only="tensorflow"}

<!--en:bf90e49c-2-->
[Reçete Gerçekleştirimi]{.kicker}

<!--en:1d35e97e-2-->
`ClassicRecipe` ve `ModernRecipe` aynı `ResNet18` yapısını paylaşır, yalnızca iki metotta ayrılır:

<!--en:399c317b-->
::: {.slide title="Klasik ve Modern Eğitim Adımlarını Gerçekleştirme" only="tensorflow"}

<!--en:9d4a1416-->
::: {.slide title="Temel Yörünge: Klasik Reçete A ile 30 Dönem"}

<!--en:187bcb15-->
[Klasik Reçete Eğitim Eğrisi]{.kicker}

<!--en:6636b2c2-->
`ClassicRecipe` (30 dönem, Mixup olmadan yumuşatılmamış çapraz entropi) altında eğitim kaybı sıfıra doğru çakılırken logitler aşırı özgüvenli hale geldikçe doğrulama kaybı $0.4\text{--}0.5$ aralığına geri sıçrar:

<!--en:7fc5bb6f-->
::: {.slide title="Tanı Tuzağı: Ham Eğitim Kayıplarını Asla Karşılaştırmayın"}

<!--en:7d41d3bb-->
[Reçete Eğrilerini Okuma]{.kicker}

<!--en:596a47ef-->
`ModernRecipe` eğitim ve doğrulama eğrilerini incelemek pek çok uygulayıcıyı yakalayan bir tanı tuzağını ortaya çıkarır:

<!--en:cf9543d0-->
- **`ModernRecipe` altında neden `train_loss > val_loss` olur:** `train_loss`, etiketleri yumuşatılmış hedeflerle Mixup harmanlı görüntüler üzerinde hesaplanırken (kuramsal minimumu $0$ değerinin epey üzerinde sınırlıdır), `val_loss` temiz ve karıştırılmamış doğrulama görüntüleri üzerindeki yalın çapraz entropidir.

<!--en:26cbd97e-->
- **Daha iyi kalibrasyon:** `ClassicRecipe` altında eğitim kaybı $\approx 0$ değerine inerken aşırı özgüvenli doğrulama kaybı $0.4\text{--}0.5$ düzeyine geri sıçrar; `ModernRecipe` doğrulama kaybını $0.4$ altında tutar.

<!--en:7dbd1c20-->
::: {.slide title="Liderlik Tablolarını Okuma: Ablasyonlar ve Dağılım Kayması"}

<!--en:ca3f2751-->
[Kıyaslama Metodolojisi]{.kicker}

<!--en:4178ac9b-->
- **1. Optimize edici değişiminde öğrenme oranını daima yeniden ayarlayın:** AdamW ($\eta_0 = 0.002$) ile SGD ($\eta_0 = 0.05$) arasında $25\times$ fark vardır.

<!--en:6dcbe7d2-->
- **2. ImageNet-V2 dağılım kayması (Recht vd., 2019):** Göreli model sıralamalarını doğrusal biçimde korurken tüm modelleri $11\text{--}14\%$ düşürür.

<!--en:d3cba3a4-->
- **3. Alt görevlere aktarım:** ImageNet ilk-1 doğruluğu çoklu etiket tabanına yaklaştığında omurgaları COCO nesne algılama ve bölütleme üzerinde sınayın.

<!--en:c5697f19-->
::: {.slide title="Kavram Kontrolü: Yumuşatılmış Logitler, EMA ve Ağırlık Sönümü"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:e2a1fdec-->
Şu üç hesaplamayla modern reçete işleyişine hakimiyetinizi sınayın:

<!--en:e442ab94-->
1. **Etiket yumuşatma altında optimal logit farkı:** $K = 10$ sınıf ve $\epsilon = 0.1$ için etiket yumuşatma gerçek sınıfa hangi $p_y^*$ olasılığını, 9 yanlış sınıfın her birine hangi $p_k^*$ olasılığını atar ve optimal $z_y^* - z_k^* = \log(p_y^* / p_k^*)$ logit farkı nedir?

<!--en:ffe9ea88-->
2. **EMA ufku ve dönem sayısı:** 45 dönemlik `FashionMNIST10k` çalıştırmamızda (dönem başına $79$ adım, toplam $T = 3{,}555$ adım) $\rho = 0.999$ kullanan bir EMA kaç dönem üzerinden ortalama alır ve bu durum son doğrulama doğruluğuna neden zarar verebilir?

<!--en:d6f3adc5-->
3. **EMA + BatchNorm tuzağı:** Değerlendirme zamanında $\bar{\boldsymbol{\theta}}$ EMA gölge ağırlıklarını devreye aldığınızda BatchNorm hareketli istatistikleri $(\hat{\mu}, \hat{\sigma}^2)$ neden hafifçe uyumsuz kalabilir ve bu nasıl düzeltilir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:fa7dfd6c-->
1. $p_y^* = 1 - 0.1 + 0.1/10 = 0.91$ ve diğer 9 sınıfın her biri için $p_k^* = 0.1/10 = 0.01$ olur. Optimal logit farkı $\log(0.91 / 0.01) = \log(91) \approx \mathbf{4.51}$ değeridir (yumuşatma olmadan $\infty$).

<!--en:7e314645-->
2. Etkin pencere $1/(1 - 0.999) = 1{,}000$ adım $\approx \mathbf{12.7\text{ epochs}}$ genişliğindedir (45 dönemlik tüm eğitimin üçte birinden fazlası); bu da ortalamayı yeterince eğitilmemiş erken ağırlıklara doğru geri çeker.

<!--en:3b92e61b-->
3. BatchNorm'un `moving_mean` ve `moving_var` değerleri yumuşatılmış $\bar{\boldsymbol{\theta}}_t$ ağırlıklarıyla değil, $\rho_{\text{BN}} = 0.9$ (10 adımlık pencere) kullanılarak canlı $\boldsymbol{\theta}_t$ ağırlıklarıyla biriktirilmiştir. Ya BN tamponlarının da EMA gölge kopyalarını tutun ya da taze BN istatistiklerini yeniden hesaplamak üzere $\bar{\boldsymbol{\theta}}$ dondurulmuş halde eğitim yığınları üzerinde bir ileri geçiş çalıştırın.

<!--en:489f0ab3-->
::: {.slide title="Özet: Modern Eğitim Reçeteleri Üzerine Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:08d2d255-->
| Bileşen | Matematiksel formülasyon | Pratik rolü ve ayarlama kuralı |

<!--en:39bd2fd3-->
| **AdamW** | $\boldsymbol{\theta}_{t+1} = (1 - \eta_t \lambda)\boldsymbol{\theta}_t - \eta_t \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | $\eta_t \lambda$ ağırlık küçülmesini uyarlanabilir gradyan normalleştirmesinden ayırır; taban öğrenme oranı SGD'den $\sim 25\times$ küçüktür |

<!--en:d9fa35ad-->
| **Kosinüs ısınması** | $t_{\textrm{w}}$ boyunca $0 \to \eta_0$ doğrusal rampa, ardından $\frac{\eta_0}{2}(1 + \cos\frac{\pi(t-t_{\textrm{w}})}{T-t_{\textrm{w}}})$ | Erken BN/Adam ıraksamasını önler ve basamak düşüşü eşiği ayarlamasını ortadan kaldırır |

<!--en:8b1ff5e7-->
| **Etiket yumuşatma** | $l_\epsilon = -(1-\epsilon)\log p_y - \frac{\epsilon}{K}\sum_k \log p_k$ | Optimal logit farkını $\log(1 + K(1-\epsilon)/\epsilon)$ ile sınırlayarak kalibrasyonu iyileştirir |

<!--en:82cac13a-->
| **Mixup / CutMix** | $\tilde{\mathbf{x}} = \lambda \mathbf{x}_i + (1-\lambda)\mathbf{x}_j$, $\tilde{\mathbf{y}} = \lambda \mathbf{y}_i + (1-\lambda)\mathbf{y}_j$ | Sınıflar arası yolları düzenlileştirir; daha uzun eğitim ufukları gerektirir (ImageNet üzerinde 300–600 dönem) |

<!--en:6fb2a641-->
| **Stokastik derinlik** | Örnek başına $b \sim \mathrm{Bernoulli}(1-p)$ ile $\mathbf{x} + \frac{b}{1-p}f(\mathbf{x})$ | Eğitim sırasında artık dalların tamamını düşürür; $p_\ell$ derinlikle $0$'dan $p_{\max}$ değerine doğrusal artar |

<!--en:23b98033-->
| **Ağırlık EMA** | $\bar{\boldsymbol{\theta}}_t \leftarrow \rho \bar{\boldsymbol{\theta}}_{t-1} + (1-\rho)\boldsymbol{\theta}_t$ | Sıfır çıkarım maliyetiyle geç eğitim salınımlarını sönümler; $1/(1-\rho) \ll T$ ufkunu koruyun |
