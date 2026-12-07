<!--en:459023a5-->
# GAN'ların Ötesinde Çekişmeli Kayıplar

<!--en:406dbd51-->
Konut fiyatı gibi tek bir skaları tahmin ederken ortalama karesel hatayı ($L_2$ kaybı) en küçüklemek standart uygulamadır. Süper çözünürlük (düşük çözünürlüklü bir $c$ küçük görüntüsünü yüksek çözünürlüklü bir $x$ görüntüsüne eşlemek) ya da taslaktan fotoğrafa dönüşüm (pix2pix, :citet:`Isola.Zhu.Zhou.ea.2017`) gibi koşullu görüntü üretimi problemlerinde ise piksel bazlı $L_2$ ve $L_1$ regresyon kayıpları bulanık çıktılar üretir. Aynı düşük çözünürlüklü girdiye birbirinden farklı pek çok yüksek çözünürlüklü doku karşılık gelir ve piksel bazlı karesel hatayı en küçüklemek ağı bunların $\mathbb{E}[x \mid c]$ koşullu ortalamasını, yani makul keskin görüntülerin hiçbirine ait olmayan bir bulanıklığı üretmeye zorlar. Regresyon kaybını, çıktının $c$ koşulu için gerçekçi bir görüntü olup olmadığını puanlayan bir $D(x, c)$ ayırt edicisiyle eşleştirmek keskin yüksek frekanslı ayrıntıları geri kazandırır.

<!--en:dcf38e64-->
Bu mekanizma, genel görüntü sentezinde difüzyon ve akış eşleştirme modelleri (:numref:`chap_diffusion`) bağımsız GAN'ların yerini almış olsa bile çekişmeli kayıpların neden hâlâ yaygın biçimde kullanıldığını açıklar. Öğrenilmiş bir ayırt edici bugün de çok adımlı difüzyon modellerinden damıtılan tek adımlı üreticileri, gizil difüzyon modellerinin üzerinde çalıştığı görüntü otokodlayıcılarını (belirteçleyicileri) ve spektrogramlardan konuşma dalga biçimlerini geri çatan sinirsel ses vokoderlerini eğitir. Aşağıda koşullu ortalama alma etkisini yalın bir iki modlu regresyon problemi üzerinde çözümlüyor, yüksek gürültülü bir gürültü giderici öğretmenden yapılan tek adımlı damıtımın ayırt edici olmadan neden koşullu ortalamaya çöktüğünü gösteriyor ve güncel üretici hatlarda çekişmeli kayıpların nerede kullanıldığını özetliyoruz.

<!--en:0682ddb2-->
## Koşullu Ortalamalar ve Çok Modlu Hedefler

<!--en:b39714c3-->
### Koşullu Ortalama Ayrışımı

<!--en:2feda223-->
$g(c)$, $c$ koşulu verildiğinde $x$ hedefinin deterministik bir tahmin edicisi olsun ve $\mu(c) = \mathbb{E}[x \mid c]$ koşullu ortalamayı göstersin. $\mathbb{E}[\|x - g(c)\|^2]$ ifadesinin içinde $\mu(c)$ ekleyip çıkarmak ($c$ üzerinden yinelenmiş beklenti uyarınca) $2\,\mathbb{E}[\langle x - \mu(c), \mu(c) - g(c) \rangle] = 0$ çapraz terimini yok eder ve geriye dik ayrışımı bırakır:

<!--en:f8046c22-->
İlk terim indirgenemez $\operatorname{Var}(x \mid c)$ koşullu varyansı, ikincisi ise $g(c)$ ile $\mu(c)$ arasındaki karesel uzaklıktır. Dolayısıyla karesel hatayı tekil olarak $g^\star(c) = \mu(c)$ koşullu ortalaması en küçükler. $p(x \mid c)$ tek modlu ve yoğunlaşmış olduğunda $\mu(c)$ temsil edici bir hedeftir; $p(x \mid c)$ çok modlu olduğunda ise $\mu(c)$ modlar arasındaki düşük yoğunluklu bölgeye düşer. $L_2$ yerine $\mathbb{E}[|x - g(c)|]$ biçimindeki $L_1$ kaybını koymak yalnızca koşullu ortalamayı koordinat bazlı koşullu ortancayla değiştirir (Alıştırma :exref:`ex_adversarial-losses-mean-and-median`) ve o da simetrik iki modlu bir dağılımın desteğinin dışında kalır.

<!--en:edaf0e92-->
### İki Modlu İki Şeritli Kıyaslama Problemi

<!--en:2ee4f377-->
$c \sim \textrm{Uniform}[-1, 1]$ koşuluna ve boş bir koridorla ayrılmış iki paralel veri şeridine sahip tek boyutlu bir koşullu dağılım düşünün:

<!--en:e642bce1-->
$\mu(c) = c$ koşullu ortalaması $x = c \pm 1$ şeritleri arasındaki boş koridor boyunca uzanır ve $\mathbb{E}[(x - \mu(c))^2] = 1 + 0.05^2 = 1.0025$ değerine ulaşır. Buna karşılık $g(c) = c + 1$ üst şeridine bağlanan bir tahmin edici iki kat büyük olan $\tfrac12(0) + \tfrac12(2^2) + 0.05^2 = 2.0025$ karesel hatasına katlanır. Karesel hata bu nedenle geçerli bir veri moduna bağlanmayı cezalandırır.

<!--en:0c1f6341-->
Koşullu bir $D(x, c)$ ayırt edicisi ise log-yoğunluk oranını tahmin eder (:numref:`sec_gan_conditional`):

<!--en:9f2cb398-->
$p(x, c) \approx 0$ olan boş koridorda $D^\star(x, c)$ güçlü biçimde negatiftir; bu sayede doymayan $-\log \sigma(D(\hat x, c))$ çekişmeli kaybını en küçüklemek $\hat x = g(c)$ tahmin edicisini yüksek yoğunluklu veri şeritlerinden birinin üzerine zorlar.

<!--en:4b6ff38c-->
Bunu aynı başlangıç ağırlıklarından özdeş iki adet 2 gizli katmanlı $\tanh$ MLP (`g_mse` ve `g_adv`) eğiterek sınıyoruz: `g_mse` karesel hatayı en küçüklerken, `g_adv` :numref:`sec_gan_convergence` içindeki `d2l.gan_loss_D` ve `d2l.gan_loss_G` kayıplarını kullanarak sızıntılı ReLU tabanlı bir $D(x, c)$ ayırt edicisine karşı eğitilir.

<!--en:72917b8c-->
İlk öğrenci 2000 adım boyunca öğrenme oranı kosinüs eğrisiyle 0.01 değerinden sıfıra sönümlenen Adam ile karesel hatayı en küçükler. Nerede son bulacağını bilmek için deneye ihtiyacımız yoktur: :eqref:`eq_beyond_condmean` uyarınca her iki şeritten bir birim uzaktaki $x = c$ doğrusunu izlemelidir. Bu model ikinci öğrencinin kontrol grubudur.

<!--en:d37088af-->
İkinci öğrenci :numref:`sec_gan_convergence` içindeki `d2l.gan_loss_D` ve `d2l.gan_loss_G` kayıplarıyla log-kayıp oyununu oynar. Her adımda eleştirmen gerçek $(x, c)$ çiftlerini tahmin edilen $(\hat x, c)$ çiftlerine karşı ayırt etmek üzere bir lojistik regresyon adımı atar; ardından öğrenci güncellenmiş eleştirmene karşı $-\log \sigma\big(D(\hat x, c)\big)$ üzerinde bir adım atar. İki dağılımın ne kadar düzgün olduklarıyla değil kütlelerini nereye koyduklarıyla ayrılması için tahmin oyuna verinin gözlem gürültüsüyle, taze $\xi' \sim \mathcal{N}(0, 1)$ çekilişiyle $\hat x = g(c) + 0.05\,\xi'$ olarak girer. Bir oyun regresyondan daha yavaş ilerlediğinden bu öğrenciye 8000 adım verilir; karesel hata öğrencisi adım 2,000, yani 2000 adımdan sonra zaten en iyi noktasındadır ve daha fazla adım onu yerinden oynatmaz.

<!--en:9e6ab311-->
201 girdilik bir ızgara üzerinde her öğrenciyi üç sayı özetler: eğrisinin daha yakın şeride olan ortalama uzaklığı, $x = c$ koşullu ortalamasına olan ortalama uzaklığı ve eğrinin her iki şeritten de 0.25'ten fazla uzakta kaldığı girdilerin oranı.

<!--en:b4bb506a-->
`curves` içindeki öğrenilmiş iki eğriyi kesikli $x = c$ koşullu ortalamasıyla birlikte `(c_data, x_data)` eğitim örneklemi üzerine çizmek, regresyon ile çekişmeli eğitim arasındaki farkı anında görünür kılar:

<!--en:c38bd3ff-->
Öngörüldüğü gibi karesel hata modeli `g_mse`, boş koridor boyunca $\mu(c) = c$ koşullu ortalamasını izler (her iki şeritten yaklaşık bir birim uzakta, tahminlerin $100\%$ kadarı şeritlerin dışında). Çekişmeli model `g_adv` ise geçerli veri şeritlerine bağlanır (ortalamada en yakın şeritten yüzde birkaç birim uzakta, koridoru geçen noktaların oranı en çok $2\%$).

<!--en:331c5c23-->
Temel algı-bozulma ödünleşimine (:cite:`Blau.Michaeli.2017`) dikkat edin: ideal bir $\hat x \sim p(x \mid c)$ stokastik örnekleyicisi bile $2\,\operatorname{Var}(x \mid c)$ beklenen karesel hatasına, yani bulanık $\mu(c)$ koşullu ortalamasının iki katı MSE (veya $3\text{ dB}$ daha düşük PSNR) değerine sahiptir (Alıştırma :exref:`ex_adversarial-losses-perfect-sampler`). Dahası, deterministik bir $g(c)$ fonksiyonu her $c$ girdisi için yalnızca tek bir değer üretebildiğinden, *her iki* şeridi aynı anda kapsamak $c$ yanında stokastik bir $z$ gizil değişkeni geçirmeyi gerektirir: $\hat x = g(c, z)$ (Alıştırma :exref:`ex_adversarial-losses-latent-bit`).

<!--en:e69310a1-->
## Difüzyon Damıtımında Ayırt Ediciler

<!--en:938213a4-->
### Koşullu Ortalamalar Olarak Gürültü Gidericiler

<!--en:7d7322b2-->
Difüzyon ve akış eşleştirme modelleri (:numref:`chap_diffusion`), gürültülü $x_\tau = x_0 + \tau\xi$ ($\xi \sim \mathcal{N}(0, I)$) girdisinden temiz $x_0$ verisini tahmin etmek üzere karesel hatayla bir gürültü giderici ağ eğitir. :eqref:`eq_beyond_condmean` uyarınca en iyi gürültü giderici $\mathbb{E}[x_0 \mid x_\tau]$ sonsal koşullu ortalamasını hesaplar (:numref:`sec_diffusion-denoising`). Büyük $\tau$ gürültü düzeylerinde pek çok temiz görüntü $x_\tau$ ile tutarlı olduğundan $\mathbb{E}[x_0 \mid x_\tau]$ bulanık bir ortalamadır; çok adımlı örnekleyiciler yüksek gürültüden $\tau \to 0$ sınırına kadar pek çok küçük adım atarak bu ortalamayı döndürmekten kaçınır.

<!--en:0b297d0a-->
Çok adımlı bir difüzyon öğretmenini hızlı, tek adımlı bir öğrenci üreticisine *damıtırken* (:numref:`sec_diffusion-few-step`) yaygın yaklaşımlardan biri öğrencinin $\hat x$ çıktısına $\tau\xi$ gürültüsü ekler ve $\hat x$ çıktısını dondurulmuş öğretmenin $\mathbb{E}[x_0 \mid \hat x + \tau\xi]$ gürültüsü giderilmiş tahminine doğru regrese eder. Ne var ki yüksek $\tau$ gürültüsünde öğretmenin gürültüsü giderilmiş hedefi bizzat bir koşullu ortalamadır ve çekişmeli bir eleştirmen eklenmedikçe tek adımlı öğrenciyi bulanık ortalamaya geri çeker.

<!--en:e4f571a9-->
### İki Şeritli Kıyaslama Üzerinde Kapalı Biçimli Damıtım

<!--en:99930088-->
:eqref:`eq_beyond_twoband` iki şeritli probleminde $\tau$ gürültü düzeyindeki tam Bayes açısından en iyi gürültü giderici öğretmenin kapalı bir ifadesi vardır. $b \in \{-1, +1\}$ şeridi üzerindeki bir noktanın gürültülü $\tilde x = x + \tau\xi$ gözlemi verildiğinde $\tilde x \mid c, b \sim \mathcal{N}(c + b, \tau^2 + 0.05^2)$ olur. Bayes kuralı uyarınca $b = -1$ karşısında $b = +1$ sonsal log-oranı $2(\tilde x - c)/(\tau^2 + 0.05^2)$ değerindedir ve sonsal ortalama şerit merkezini şu biçimde verir:

<!--en:4e6b54b8-->
Şimdi her iki şeridi de kapsama kapasitesine sahip olması için her $g(c, z)$ öğrencisini tek boyutlu bir $z \sim \mathcal{N}(0, 1)$ Gauss giziliyle donatıyor ve $\tau = 2$ öğretmen gürültü düzeyinde üç eğitim amacını karşılaştırıyoruz:

<!--en:6d009697-->
1. *Yalnızca regresyon*: $\|\hat x - \operatorname{stop\_grad}(\text{teacher}(\hat x + \tau\xi, c, \tau))\|^2$ kaybını en küçüklemek. $\tau = 2$ düzeyinde :eqref:`eq_beyond_teacher` ifadesinin $\tilde x$ cinsinden eğimi en çok $(\tau^2 + 0.05^2)^{-1} \approx \tfrac14 < 1$ olduğundan, $u = g(c, z) - c$ kayması için kurulan $u = \mathbb{E}_\xi[\tanh((u + \sqrt{\tau^2 + 0.05^2}\,\xi)/(\tau^2 + 0.05^2))]$ sabit nokta denklemi tekil büzülme sabit noktası olarak $u = 0$ (boş koridor) çözümüne sahiptir.

<!--en:0df62ab1-->
2. *Yalnızca eleştirmen*: `d2l.gan_loss_D` ve `d2l.gan_loss_G` ile koşullu bir $D(x, c)$ ayırt edicisine karşı $g(c, z)$ eğitmek.

<!--en:6cfad6c8-->
3. *Eleştirmen + regresyon*: çekişmeli kayıp ile öğretmen regresyon kaybını eşit ağırlıkla toplamak (Çekişmeli Difüzyon Damıtımı, ADD, :citet:`Sauer.Lorenz.Blattmann.ea.2023` içinde olduğu gibi).

<!--en:f689ab33-->
Öğrenci artık her $c$ değerinde bir çıktılar dağılımıdır. `band_shares` fonksiyonu onu ilk deneyin 201 girdisinde ve gizilin eşit aralıklı 64 kantilinde değerlendirir; daha yakın şeride olan ortalama uzaklığı ve üst ile alt şeridin 0.25 yakınında kalan çıktı paylarını döndürür.

<!--en:caa1cc83-->
Her öğrenci üç ayrı tohumdan eğitilir. Tek bir tohum içinde üç öğrenci aynı ağırlıklardan başlar ve aynı veriyi görür.

<!--en:b2ba4445-->
Üç tohumlu sonuçlar sabit nokta analizini doğrular:

<!--en:7663dd9c-->
- *Yüksek gürültülü öğretmen üzerine regresyon*, $z$ gizilini görmezden gelerek çıktıların $100\%$ kadarını boş koridora (her iki şeritten yaklaşık bir birim uzağa) çökertir.

<!--en:2cb0e85b-->
- *Yalnızca eleştirmen* ve *Eleştirmen + regresyon* seçeneklerinin her ikisi de çıktıların $98\text{--}99\%$ kadarını doğrudan iki veri şeridine yerleştirir (her zaman $0.1$ altında, yüzde birkaçlık ortalama uzaklık) ve $z$ gizili üzerinden olasılık kütlesini üst ve alt şeritler arasında eşit ($\sim 49\% / 49\%$) böler. Şeritler $\sigma = 0.05$ gibi dar bir genişliğe sahip olduğundan en uygun eleştirmenin geri çağırıcı eğimi ($\delta / 0.05^2 = 400\delta$), yüksek gürültülü öğretmenin yumuşak içe çekişine kolayca baskın gelir.

<!--en:5b6daf8c-->
### Büyük Ölçekte Damıtım, Otokodlayıcılar ve Vokoderler

<!--en:ae959f06-->
Bir regresyon veya algısal dayanak noktası ile çekişmeli bir ayırt edicinin bu birleşimi, güncel üretici sistemlerin üç ana sınıfında karşımıza çıkar:

<!--en:f2960c5f-->
1. **Çekişmeli difüzyon damıtımı (ADD ve DMD2):** ADD (:cite:`Sauer.Lorenz.Blattmann.ea.2023`), gürültü giderici öğretmen regresyon kaybını dondurulmuş DINOv2 öznitelikleri üzerine kurulu bir ayırt ediciyle birleştirerek tek adımlı bir görüntü üreticisi eğitir ve yukarıdaki deneyimizle aynı sıralamayı bulur (yalnızca öğretmen regresyonu bulanık görüntüler üretirken ayırt ediciyi eklemek keskin tek adımlı örnekler verir). Dağılım Eşleştirmeli Damıtım (DMD, :citet:`Yin.Gharbi.Zhang.ea.2024`), $D_{\textrm{KL}}(q_\tau \,\|\, p_\tau)$ ıraksamasını azaltmak için dondurulmuş bir öğretmenin $\nabla_x \log p_\tau$ skoru ile sahte dağılım difüzyon modelinin $\nabla_x \log q_\tau$ skoru arasındaki farkı kullanır. Bu farkla daha önce karşılaşmıştık: $\nabla_x \log p_\tau - \nabla_x \log q_\tau = \nabla_x \lambda_\tau$, gürültülendirilmiş dağılımlar arasındaki en uygun $\lambda_\tau = \log(p_\tau/q_\tau)$ eleştirmeninin girdi gradyanıdır. Dolayısıyla DMD'nin üretici güncellemesi, eleştirmen eğiminin bir ayırt edici yerine iki skor ağı tarafından sağlandığı Alıştırma :exref:`ex_gan-generator-weight-divergences` içindeki ağırlıksız ($w = 1$) ters-KL güncellemesidir. Her iki dağılım da gürültülendirildiği için destekleri her $\tau > 0$ gürültü düzeyinde örtüşür; bu da :numref:`subsec_gan_disjoint_supports` içindeki örnek gürültüsüdür. DMD2 (:cite:`Yin.Gharbi.Park.ea.2024`), tek adımlı öğrencinin öğretmenin kalitesini aşabilmesi için gerçek görüntülere karşı çekişmeli bir ayırt edici ekler.

<!--en:f4fd6c32-->
2. **Gizil görüntü otokodlayıcıları (belirteçleyiciler):** Gizil difüzyon modelleri (:numref:`sec_diffusion-latent`), bir otokodlayıcı (VQGAN veya Stable Diffusion VAE gibi; :citet:`Esser.Rombach.Ommer.2021,Rombach.Blattmann.Lorenz.ea.2022`) kullanarak görüntüleri daha düşük boyutlu bir gizil uzaya sıkıştırır. Sıkıştırılmış gizil kod ince yerel dokuları eksik belirlenmiş bıraktığından, kod çözücünün piksel bazlı $L_1/L_2$ ve algısal (LPIPS) kayıplarla eğitimi keskin yüksek frekanslı dokuları güvenceye almak için yama düzeyinde bir ayırt ediciyle (PatchGAN) desteklenir.

<!--en:5984b9f1-->
3. **Sinirsel konuşma vokoderleri:** Metinden konuşmaya sistemler tipik olarak bir mel-spektrogram (çerçeve düzeyinde frekans genliklerini belirten ama fazı atan gösterim) tahmin eder ve spektrogramı ses dalga biçimine ters çevirmek için HiFi-GAN (:cite:`Kong.Kim.Bae.2020`) gibi bir vokoder kullanır. Bilinmeyen bir $\vartheta \sim \textrm{Uniform}[-a, a]$ fazı üzerinden $\sin(\omega n + \vartheta)$ sinüzoidinin beklenen değeri genlikçe $\sin(a)/a$ oranında küçüldüğünden ($\vartheta \sim \textrm{Uniform}[-\pi, \pi]$ için tamamen sıfırlanır; Alıştırma :exref:`ex_adversarial-losses-phase`), dalga biçimi regresyonu sessizliğe çöker; HiFi-GAN bunun yerine mel-spektrogram $L_1$ kaybını ve ayırt edici etkinlikleri üzerindeki öznitelik eşleştirme kaybını çok periyotlu ve çok ölçekli dalga biçimi ayırt edicileriyle birleştirir.

<!--en:75054aad-->
## Bu Bölümdeki Çekişmeli Amaçların Karşılaştırılması

<!--en:6f0e4e44-->
:numref:`tab_gan_games`, bu bölüm boyunca incelenen altı çekişmeli formülasyonu üç boyutta sentezler: en uygun eleştirmenin neyi tahmin ettiği, girdileri nasıl puanladığı ve eleştirmen fonksiyon sınıfının nasıl düzenlileştirildiği.

<!--en:f65f7f1c-->
:Bu bölümde çözümlenen çekişmeli amaçların özeti.

<!--en:8d2e8696-->
| amaç | en uygun eleştirmen tahmini | puanlama kuralı | eleştirmen kısıtı / düzenlileştirme | ayrık desteklerdeki davranış (en uygun eleştirmende) |

<!--en:3cf54432-->
| log-kayıp / $f$-GAN (:numref:`sec_basic_gan`, :numref:`sec_gan_objectives`) | $\log(p/q)$ veya $f'(p/q)$ | tek örnekli sınıflandırma | kısıtsız | doyuma ulaşır |

<!--en:46b71a03-->
| menteşe (:numref:`sec_gan_objectives`) | $\operatorname{sign}\log(p/q)$ | paylı sınıflandırma | kısıtsız (veya spektral norm) | doyuma ulaşır ($\kappa$-Lipschitz eleştirmenle $2/\kappa$ sınırına dek doğrusal) |

<!--en:77c406fa-->
| MMD (:numref:`sec_gan_objectives`) | çekirdekle yumuşatılmış $p - q$ (tanık fonksiyon) | ortalamalar farkı | RKHS birim yuvarı | $s$ çekirdek bant genişliği içinde sıfırdan farklı gradyan |

<!--en:b5b7d8b0-->
| Wasserstein-1 (:numref:`sec_gan_objectives`) | Kantorovich potansiyeli | ortalamalar farkı | 1-Lipschitz yuvarı (örneğin WGAN-GP) | her ayrılık mesafesinde birim eğim |

<!--en:6bbbfc5b-->
| RpGAN (:numref:`sec_gan_relativistic`) | $\log(p/q) + c$ | ikili Bradley-Terry sıralaması | kısıtsız | doyuma ulaşır |

<!--en:b5da4a4c-->
| R3GAN: RpGAN + $R_1 + R_2$ (:numref:`sec_gan_convergence`) | $2\sqrt{\gamma}$ ölçeği altında alçak geçiren filtreli $\log(p/q)$ | ikili Bradley-Terry sıralaması | $p$ ve $q$ üzerinde sıfır merkezli girdi gradyanı cezası | cezalı ağ üzerinden boşluklar boyunca düzgün aradeğerleme |

<!--en:e6bc5681-->
Yinelemeli difüzyon ve akış modelleriyle (:numref:`chap_diffusion`) karşılaştırıldığında çekişmeli üreticiler eksik belirlenmiş ters problemlerde tek geçişli çıkarım ve keskin çıktılar sunar; bunun karşılığında doğasında bulunan dört zorlukla dengelenir: (i) açık olabilirlik değerlendirmesinin bulunmaması, (ii) ayarlanmış gradyan cezaları gerektiren eşleşmiş iki ağlı minimaks dinamiği, (iii) düşürülen modlar için zayıf içsel ceza (:numref:`subsec_gan_mode_dropping`) ve (iv) büyük ölçekte olası eğitim kararsızlıkları (:cite:`Brock.Donahue.Simonyan.2019`). Bir sonraki bölümde (:numref:`chap_diffusion`), minimaks eğitimini çok adımlı yinelemeli gürültü gidermeyle değiştiren difüzyon ve akış eşleştirme modellerine dönüyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:1481ad4d-->
$\mathbb{E}[\|x - g(c)\|^2]$ karesel hatasını en küçüklemek bir tahmin ediciyi $\mu(c) = \mathbb{E}[x \mid c]$ koşullu ortalamasına (:eqref:`eq_beyond_condmean`) sürer ve bu ortalama, $c$ verildiğinde $x$ hedefinin belirsiz kaldığı her durumda ayrı modların ortalamasını alır. Tahmin ediciyi $\log(p(x, c)/q(x, c))$ oranını tahmin eden koşullu bir $D(x, c)$ ayırt edicisiyle eşleştirmek modlar arasındaki düşük yoğunluklu koridorlara düşen tahminleri cezalandırır ve çıktıları veri manifoldunun üzerine zorlayarak MSE değerinde iki kata varan ($3\text{ dB}$ PSNR) bir artışı algısal gerçekçilikle takas eder (:cite:`Blau.Michaeli.2017`). Bir difüzyon gürültü gidericisi de aynı biçimde $\mathbb{E}[x_0 \mid x_\tau]$ sonsal ortalamasını hesapladığından, doğrudan yüksek gürültülü bir gürültü giderici üzerine regresyon yaparak tek adımlı bir üretici damıtmak çekişmeli bir eleştirmen eklenmedikçe tahminleri bulanık ortalamaya büzer. Aynı nedenden ötürü çekişmeli ayırt ediciler gizil görüntü otokodlayıcılarının, sinirsel konuşma vokoderlerinin ve tek adımlı damıtılmış difüzyon üreticilerinin vazgeçilmez bileşenleri olmayı sürdürür.

<!--en:2294243a-->
## Alıştırmalar

<!--en:83b06ae0-->
1. **İdeal bir örnekleyicinin algı-bozulma ödünleşimi.** Tahmin edicinin gerçek $p(x \mid c)$ koşullu dağılımıyla bire bir eşleşmesi için $c$ verildiğinde $\hat x \sim p(x \mid c)$ değişkeninin $x$ hedefinden bağımsız olarak çekildiğini varsayalım (:cite:`Blau.Michaeli.2017`).
    1. :eqref:`eq_beyond_condmean` bağıntısını kullanarak $\mathbb{E}\big[(x - \hat x)^2\big] = 2\, \mathbb{E}\big[(x - \mu(c))^2\big]$ olduğunu kanıtlayın. Tam bir örnekleyici $\mu(c)$ koşullu ortalamasına kıyasla kaç desibel PSNR ($10 \log_{10}(x_{\max}^2 / \text{MSE})$) kaybeder?
    1. :eqref:`eq_beyond_twoband` iki şeritli dağılımı üzerinde tam örnekleyicinin beklenen karesel hatasını $\mu(c) = c$ ($1.0025$) ve tek şeritli $g(c) = c + 1$ tahmin edicisiyle ($2.0025$) karşılaştırın. En uygun $D(x, c)$ eleştirmeni bu üçünden hangisini gerçek veriden ayırt edemez?
    1. Bağımsız $\xi \sim \mathcal{N}(0, 1)$ ile $x \sim \mathcal{N}(0, 1)$ ve $c = x + \tau\xi$ olsun. Deterministik doğrusal $\hat x = c / \sqrt{1 + \tau^2}$ tahmin edicisinin $x$ değişkeninin $\mathcal{N}(0, 1)$ marjinal dağılımıyla eşleştiğini gösterin ve $\tau \in \{0.1, 1, 10\}$ için MSE değerinin $\mathbb{E}[x \mid c]$ koşullu ortalamasının MSE değerine oranını hesaplayın.
   :exlabel:`ex_adversarial-losses-perfect-sampler`

<!--en:b3aa28dc-->
1. [code] **Koşullu ortalama ile koşullu ortanca ($L_2$ ile $L_1$).** $\mathbb{E}[|x - g(c)|]$ mutlak hatasını en küçüklemek, $P(x \leq x_{\textrm{med}}(c) \mid c) = \tfrac12$ koşulunu sağlayan bir $x_{\textrm{med}}(c)$ koşullu ortancası verir.
    1. :eqref:`eq_beyond_twoband` içindeki $b$ kayması $(\tfrac13, \tfrac13, \tfrac13)$ ya da $(\tfrac14, \tfrac14, \tfrac12)$ olasılıklarıyla $(-1, 0, +1)$ değerlerini alıyorsa, her iki durumda koşullu ortalamayı ve koşullu ortancayı bulun ve her birinin bir veri şeridi üzerinde yatıp yatmadığını belirtin.
    1. $P(b = +1) = r$ asimetrik önseline sahip iki şeritli problemde koşullu ortalamayı $r$ cinsinden hesaplayın, $r = \tfrac34$ için koşullu ortancanın üst şerit üzerinde yattığını gösterin ve $r = \tfrac12$ olduğunda $g(c) - c \in (-1, 1)$ koridoru boyunca $L_1$ riskini karakterize edin.
    1. `g_mse` modelinin bir kopyasını (a) ve (b) şıklarındaki ayarlar üzerinde $L_1$ kaybıyla eğitin ve öğrenilen eğrileri analitik öngörülerinizle karşılaştırın.
   :exlabel:`ex_adversarial-losses-mean-and-median`

<!--en:66b6e921-->
1. [code] **İkili bir gizil değişken eklemek.** ● Eleştirmen hâlâ $(x, c)$ çiftlerini puanlarken $\hat x = g(c, z)$ olması için :numref:`subsec_gan_beyond_capacity` içindeki öğrenciyi bağımsız birörnek ikili bir $z \in \{-1, +1\}$ giziliyle genişletin.
    1. Bir öğrenciyi karesel hatayla, bir öğrenciyi de çekişmeli olarak eğitin ve $z = -1$ ile $z = +1$ durumlarının hangi şeritlere eşlendiğini kontrol edin. Karesel hata öğrencisi $z$ değişkenini neden görmezden gelir?
    1. Örtük Maksimum Olabilirlik Tahmini (IMLE, :citet:`Li.Malik.2018`) hiçbir eleştirmen kullanmadan $\mathbb{E}_{(c, x)}[\min_{z \in \{-1, +1\}} (g(c, z) - x)^2]$ kaybını en küçükler. Bu kayıpla bir öğrenci eğitin ve her veri noktası için $z$ üzerinden minimum almanın iki gizil durumu neden ayrı şeritleri kapsamaya zorladığını açıklayın.
   :exlabel:`ex_adversarial-losses-latent-bit`

<!--en:8ff341bf-->
1. **Doğrudan ayırt edici optimizasyon (DDO).** DDO (:cite:`Zheng.Chen.Chen.ea.2025`), eleştirmeni doğrudan $D_\theta(x) = \log(q_\theta(x) / q_{\textrm{ref}}(x))$ log-olabilirlik oranı olarak parametreleyip $\theta = \theta_{\textrm{ref}}$ başlangıcından itibaren $J(\theta) = -\mathbb{E}_{x \sim p}[\log \sigma(D_\theta(x))] - \mathbb{E}_{x \sim q_{\textrm{ref}}}[\log \sigma(-D_\theta(x))]$ lojistik ayırt edici kaybını en küçükleyerek bir $q_\theta$ olabilirlik modeline dondurulmuş bir $q_{\textrm{ref}}$ referans kopyasına karşı ince ayar yapar.
    1. $q_\theta = p$ olduğunda $D_\theta(x)$ fonksiyonunun $p$ ile $q_{\textrm{ref}}$ arasındaki en uygun $D^\star(x)$ eleştirmenine eşit olduğunu gösterin.
    1. $\mathbb{E}_{x \sim q_\theta}[\nabla_\theta \log q_\theta(x)] = 0$ özdeşliğini kullanarak, ilklemede ($D_\theta(x) = 0$ olan $\theta = \theta_{\textrm{ref}}$ noktasında) $\nabla_\theta J(\theta)$ gradyanının $-\nabla_\theta \mathbb{E}_{x \sim p}[\log q_\theta(x)]$ negatif log-olabilirlik gradyanının $\tfrac12$ katına eşit olduğunu gösterin.
   :exlabel:`ex_adversarial-losses-ddo-plays-log-loss`

<!--en:0463b050-->
1. **Konuşma vokoderlerinde faz belirsizliği ve dalga biçimi ortalaması.** $N$ uzunluğundaki tek bir ses çerçevesini $n = 0, \ldots, N - 1$ için $x_n = \sin(\omega n + \vartheta)$ sinüzoidi olarak modelleyin; burada $\omega$ frekansı spektrogramdan bilinir, $\vartheta \sim \textrm{Uniform}[-a, a]$ ($0 < a \leq \pi$) fazı ise gözlemlenmez.
    1. $\mathbb{E}_\vartheta[x_n] = \frac{\sin a}{a}\sin(\omega n)$ koşullu ortalama dalga biçiminin genliğinin $\frac{\sin a}{a}$ oranında zayıfladığını ($a = \pi$ olduğunda sessizliğe gömüldüğünü) gösterin.
    1. $\omega = 2\pi k / N$ ($0 < k < N/2$) için Ayrık Fourier Dönüşümü genlikleri olan $|\hat x_m|$ değerlerinin $\vartheta$ fazından bağımsız olduğunu gösterin.
    1. Komşu iki çerçeve birbirinden bağımsız $\vartheta_1 \neq \vartheta_2$ fazlarıyla üretilirse çerçeve düzeyindeki DFT genlik kayıpları her çerçevede ayrı ayrı sıfır olur. Çerçeve sınırında nasıl bir kusur oluşur ve zaman bölgesinde çalışan bir dalga biçimi ayırt edicisi bunu neden yakalar?
   :exlabel:`ex_adversarial-losses-phase`

<!--en:58234517-->
[Tartışmalar](https://d2l.discourse.group/t/36814)

<!--en:17e6e862-->
Bağımsız GAN'ların Ötesinde Çekişmeli Kayıplar<br>**koşullu ortalama bulanıklaşması · algı-bozulma ödünleşimi · difüzyon damıtımı (ADD ve DMD2) · VQGAN yama eleştirmenleri · HiFi-GAN konuşma vokoderleri**

<!--en:6090b2ea-->
::: {.slide title="Piksel Bazlı Regresyon Çok Modlu Hedefleri Neden Bulanıklaştırır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:4cb40cad-->
- **Noktasal kayıpların ortalama alma kusuru:** Her $c$ koşulu için birden çok makul $x$ çıktısı bulunan görevlerde (süper çözünürlük, iç boyama, spektrogram ters çevirme) piksel bazlı $L_2$ veya $L_1$ kaybını en küçüklemek bir $g(c)$ tahmin edicisini hiçbir moda ait olmayan bulanık **koşullu ortalamayı** veya ortancayı üretmeye zorlar.

<!--en:bf221b7d-->
- **Çekişmeli eleştirmenlerin bugün vazgeçilmez kaldığı yerler:** (1) Tek adımlı difüzyon damıtımı (ADD / SDXL-Turbo, DMD2), (2) gizil görüntü otokodlayıcıları (VQGAN, Stable Diffusion VAE) ve (3) sinirsel konuşma vokoderleri (HiFi-GAN).

<!--en:06099f1c-->
::: {.slide title="Koşullu Ortalama Dik Ayrışımı"}

<!--en:b0b2c77d-->
[L₂ Neden Belirsizliğin Ortalamasını Alır?]{.kicker}

<!--en:d2dd9303-->
- **Tekil $L_2$ en küçükleyicisi:** $\mu(c) = \mathbb{E}[x \mid c]$ ekleyip çıkarmak yinelenmiş beklentiyle çapraz terimi yok eder ve piksel piksel $g^\star(c) = \mu(c)$ olduğunu kanıtlar.

<!--en:450633a9-->
- **Çok modlu boşluk:** $p(x \mid c)$ iki modlu olduğunda hem $\mu(c)$ koşullu ortalaması ($L_2$) hem de koşullu ortanca ($L_1$) modlar arasındaki düşük yoğunluklu boşluğa oturur.

<!--en:a1298380-->
::: {.slide title="İki Modlu İki Şeritli Kıyaslama Problemi"}

<!--en:ee6baa3f-->
[Yalın Analitik Kıyaslama]{.kicker}

<!--en:9fe79ca6-->
- **Koşullu ortalama $\mu(c) = c$ (boş koridor):** Her veri noktasından $20\sigma$ uzakta yatar ama mümkün olan en küçük MSE değerine (**$1.0025$**) ulaşır.

<!--en:233bdf6d-->
- **Şerit üstü tahmin edici $g(c) = c + 1$:** Her zaman geçerli veri üzerine iner ama **$2.0025$** MSE ($2\times$ daha büyük) cezası öder.

<!--en:c4dcf445-->
- **Çekişmeli eleştirmen $D(x, c)$:** Boş koridoru cezalandırır ($D^\star = \log(p/q) \ll 0$) ve tahminleri geçerli bir şeridin üzerine iter.

<!--en:4d33cce4-->
::: {.slide title="Karesel Hata ve Çekişmeli Tahmin Edicilerin Eğitimi" only="pytorch"}

<!--en:ab269957-->
[Kontrollü Kod Karşılaştırması]{.kicker}

<!--en:1b7a5132-->
Aynı başlangıç ağırlıklarından iki özdeş 2 gizli katmanlı $\tanh$ MLP (`g_mse` ve `g_adv`, $1 \to 32 \to 32 \to 1$) eğitilir. `g_adv` verinin $0.05\,\xi'$ gözlem gürültüsünü ekler ve `gan_loss_D` ile `gan_loss_G` üzerinden sızıntılı ReLU tabanlı bir $D(x, c)$ eleştirmenine karşı eğitilir:

<!--en:54069185-->
::: {.slide title="Karesel Hata ve Çekişmeli Tahmin Edicilerin Eğitimi" only="jax"}

<!--en:ab269957-2-->
[Kontrollü Kod Karşılaştırması]{.kicker}

<!--en:1b7a5132-2-->
Aynı başlangıç ağırlıklarından iki özdeş 2 gizli katmanlı $\tanh$ MLP (`g_mse` ve `g_adv`, $1 \to 32 \to 32 \to 1$) eğitilir. `g_adv` verinin $0.05\,\xi'$ gözlem gürültüsünü ekler ve `gan_loss_D` ile `gan_loss_G` üzerinden sızıntılı ReLU tabanlı bir $D(x, c)$ eleştirmenine karşı eğitilir:

<!--en:dd8e650d-->
::: {.slide title="Karesel Hata ve Çekişmeli Tahmin Edicilerin Eğitimi (Devamı)" only="jax"}

<!--en:ab269957-3-->
[Kontrollü Kod Karşılaştırması]{.kicker}

<!--en:22c8e2db-->
`g_adv` bunun yerine yığın başına bir `gan_loss_D` ve bir `gan_loss_G` adımıyla eleştirmene karşı eğitilir:

<!--en:fbd0cff8-->
::: {.slide title="İki Şerit Sonuçları: Koridor ve Moda Bağlanma"}

<!--en:63718f6d-->
[Ampirik Doğrulama]{.kicker}

<!--en:14420d0a-->
Eğitilmiş iki tahmin ediciyi $201$ adet $c \in [-1, 1]$ girdisi boyunca değerlendirmek analitik öngörümüzü doğrular:

<!--en:3b845f42-->
- **Karesel hata öğrencisi (`g_mse`):** Boş koridor boyunca $x = c$ koşullu ortalamasını izler (her iki şeritten yaklaşık bir birim uzakta; tahminlerin $100\%$ kadarı şeritlerin dışında).

<!--en:0a78c00c-->
- **Çekişmeli öğrenci (`g_adv`):** Geçerli bir veri şeridine bağlanır (ortalamada yakın şeritten yüzde birkaç birim uzakta; sürekli eğrinin dal değiştirdiği yerde şerit dışına çıkan noktalar en çok $2\%$).

<!--en:8539f679-->
::: {.slide title="Algı-Bozulma Ödünleşimi"}

<!--en:01e6b853-->
[Blau ve Michaeli Teoremi]{.kicker}

<!--en:a85af4e7-->
- **MSE değerinde tam 2 çarpanı:** Koşullu veri dağılımıyla kusursuz eşleşen ($q = p$) ideal bir $\hat{x} \sim p(x \mid c)$ stokastik örnekleyicisi için beklenen karesel hata, $\mu(c)$ koşullu ortalamasınınkinin **iki katıdır** ($1.0025$ karşısında $2.0050$).

<!--en:602c76fe-->
- **3 dB PSNR cezası (Blau ve Michaeli, 2018):** Kusursuz algısal gerçekçilik, bulanık koşullu ortalamaya kıyasla doğası gereği PSNR değerinde $10\log_{10} 2 \approx 3.01\text{ dB}$ kadar kayba yol açar.

<!--en:f1f165ff-->
::: {.slide title="Hedef Belirsizliği ve Model Kapasitesi"}

<!--en:f59cc544-->
[Neden Bir Gizil Değişken Gerekir?]{.kicker}

<!--en:b3045020-->
- **1. Hedef belirsizliği (içsel rastgelelik):** $c$, $b \in \{-1, +1\}$ şerit işareti hakkında sıfır bit bilgi taşıdığından, genişliği veya derinliği ne olursa olsun *hiçbir* deterministik $g(c)$ fonksiyonu aynı $c$ noktasında her iki şeridi birden kapsayamaz.

<!--en:201aae48-->
- **2. Model kapasitesi sınırı:** Deterministik bir gönderim var olduğunda bile (bir difüzyon ODE'si gibi), küçük bir 1 adımlı ağ $L_2$ regresyonu altında keskin sıçramaların ortalamasını alır.

<!--en:c75a42b1-->
- **Stokastik gizil yönlendirme:** Öğrenciyi $z \sim \mathcal{N}(0, 1)$ ile donatmak, $\hat{x} = g(c, z)$ fonksiyonunun $z > 0$ ve $z < 0$ bölgelerini iki veri şeridine eşit biçimde yönlendirmesini sağlar.

<!--en:949d1c4f-->
::: {.slide title="Difüzyon Gürültü Gidericileri ve Tek Adımlı Damıtım"}

<!--en:1df56169-->
[Yüksek Gürültülü Öğretmenler Neden Bulanıklaştırır?]{.kicker}

<!--en:c4d150e9-->
- **Düşük gürültü ($\tau \ll 1$) ile yüksek gürültü ($\tau \gg 1$):** Düşük gürültüde $x_\tau = x_0 + \tau\xi$, $x_0$ noktasını sabitlediğinden $\mathbb{E}[x_0 \mid x_\tau]$ keskindir; yüksek gürültüde ise pek çok temiz görüntü $x_\tau$ ile eşleştiğinden $\mathbb{E}[x_0 \mid x_\tau]$ bulanık bir ortalamadır.

<!--en:266be1fa-->
- **Tek adımlı damıtım tehlikesi:** 1 adımlı bir $\hat{x} = g(c, z)$ öğrencisini doğrudan dondurulmuş yüksek gürültülü bir $\mathbb{E}[x_0 \mid \hat{x} + \tau\xi]$ öğretmeni üzerine regrese etmek öğrenciyi dosdoğru koşullu ortalamaya çeker.

<!--en:feb446c3-->
::: {.slide title="İki Şerit Üzerinde Kapalı Biçimli Gürültü Giderici Öğretmen"}

<!--en:f3d2431d-->
[Analitik Damıtım Modeli]{.kicker}

<!--en:e29d8ef3-->
- **Tam sonsal öğretmen:** $\tilde{x} = x + \tau\xi$ üzerinde Bayes kuralı uyarınca en iyi gürültü giderici $(\tau^2 + 0.05^2)^{-1}$ eğimiyle $\tanh$ uygular.

<!--en:672be39e-->
- **$\tau = 2$ düzeyinde boş koridora büzülme:** Eğim her yerde $\le (4.0025)^{-1} \approx 0.25 < 1$ olduğundan $u = \mathbb{E}_\xi[\tanh(\frac{u + \sqrt{\tau^2 + 0.05^2}\xi}{\tau^2 + 0.05^2})]$ sabit nokta denklemi her $z$ gizilini tekil $u^\star = 0$ sabit noktasına (boş koridor) büzer.

<!--en:c430154b-->
::: {.slide title="Eleştirmenle Tek Adımlı Damıtımın Gerçekleştirimi" only="pytorch"}

<!--en:29b545ed-->
[Kod Deneyi]{.kicker}

<!--en:c3a96431-->
`train_student`, dondurulmuş gürültü giderici öğretmen regresyon kaybını ($\tau = 2.0$), çekişmeli bir $D(x, c)$ eleştirmenini ya da ikisinin birleşimini (`critic + regression`) kullanarak stokastik bir $g(c, z)$ ($z \sim \mathcal{N}(0, 1)$) öğrencisi eğitir:

<!--en:b59b0c70-->
::: {.slide title="Eleştirmenle Tek Adımlı Damıtımın Gerçekleştirimi (Devamı)" only="pytorch"}

<!--en:29b545ed-2-->
[Kod Deneyi]{.kicker}

<!--en:d9e5a56b-->
Her adım önce (eğer varsa) eleştirmeni günceller, ardından öğrenciyi eleştirmene ve öğretmenin sabit tahminine doğru taşır:

<!--en:1d14a85a-->
::: {.slide title="Eleştirmenle Tek Adımlı Damıtımın Gerçekleştirimi" only="jax"}

<!--en:29b545ed-3-->
[Kod Deneyi]{.kicker}

<!--en:c3a96431-2-->
`train_student`, dondurulmuş gürültü giderici öğretmen regresyon kaybını ($\tau = 2.0$), çekişmeli bir $D(x, c)$ eleştirmenini ya da ikisinin birleşimini (`critic + regression`) kullanarak stokastik bir $g(c, z)$ ($z \sim \mathcal{N}(0, 1)$) öğrencisi eğitir:

<!--en:4f28f33a-->
::: {.slide title="Eleştirmenle Tek Adımlı Damıtımın Gerçekleştirimi (Devamı)" only="jax"}

<!--en:29b545ed-4-->
[Kod Deneyi]{.kicker}

<!--en:020c80e4-->
Öğrencinin kaybı, eleştirmen terimine öğretmenin sabit tahminine yönelik karesel hatanın $\lambda$ katını ekler:

<!--en:584ea3e5-->
::: {.slide title="Damıtım Sonuçları: Eleştirmen Her İki Şeridi Geri Kazandırır"}

<!--en:e0a190f8-->
[Üç Tohumlu Karşılaştırma]{.kicker}

<!--en:843bf78e-->
Üç rastgele tohum üzerinden $201$ adet $c$ girdisi ve $64$ adet $z$ gizil kantili boyunca üç öğrenci yapılandırmasını değerlendirmek sabit nokta analizimizi doğrular:

<!--en:a45a6e16-->
- **1. Yalnızca öğretmen regresyonu:** $z$ değişkenini yok sayarak çıktıların $100\%$ kadarını boş koridora (her iki şeritten yaklaşık bir birim uzağa) çökertir.

<!--en:85381cda-->
- **2. Yalnızca eleştirmen ve eleştirmen + regresyon:** Her ikisi de çıktıların **$98\text{--}99\%$** kadarını doğrudan iki veri şeridine (yüzde birkaç birim yakınına) yerleştirir ve $z$ üzerinden olasılık kütlesini üst ile alt şeritler arasında eşit ($\sim 49\% / 49\%$) böler. Şerit genişliği $\sigma = 0.05$ olduğundan eleştirmenin keskin geri çağırıcı kuvveti ($\sim \delta / 0.05^2 = 400\delta$), yüksek gürültülü öğretmenin yumuşak içe çekişine ($\delta \approx 0.008$) kolayca baskın gelir.

<!--en:afb0ad76-->
::: {.slide title="Çekişmeli Difüzyon Damıtımı (ADD ve DMD2)"}

<!--en:687b319b-->
[Tek Adımlı Temel Model Damıtımı]{.kicker}

<!--en:931595da-->
- **ADD / SDXL-Turbo (Sauer vd., 2023):** Dondurulmuş bir difüzyon öğretmeninin gürültüsü giderilmiş tahminine yönelik karesel hata regresyonunu, dondurulmuş **DINOv2** görsel öznitelikleri üzerine kurulu koşullu bir ayırt ediciyle eşleştirir.

<!--en:8b8239cf-->
- **DMD ve DMD2 (Yin vd., 2024):** DMD, öğrenci örneklerini $\nabla_x \log(p_\tau/q_\tau)$ (en uygun log kayıplı eleştirmenin tam girdi gradyanı) yönünde taşımak için dondurulmuş $\nabla_x \log p_\tau$ öğretmen skorundan $\nabla_x \log q_\tau$ sahte skorunu çıkarır; DMD2 ise mod düşmesini önlemek için gerçek görüntüler üzerinde bir GAN eleştirmeni ekler.

<!--en:db65c1d0-->
::: {.slide title="Gizil Görüntü Belirteçleyicileri (VQGAN) ve PatchGAN"}

<!--en:8ca7697f-->
[Gizil Difüzyon İçin Otokodlayıcılar]{.kicker}

<!--en:9edad0bb-->
- **8× uzamsal gizil sıkıştırma:** Gizil difüzyon modelleri (Stable Diffusion, Flux), bir otokodlayıcı (VQGAN veya KL-VAE; Esser vd., 2021; Rombach vd., 2022) aracılığıyla $H \times W \times 3$ görüntüleri tıkız bir gizil ızgaraya sıkıştırır.

<!--en:c36c9bf1-->
- **Birbirini tamamlayan üç kod çözücü kaybı:**
  1. **Piksel bazlı $L_1$/$L_2$** düşük frekanslı rengi ve yerleşimi sabitler.
  2. **Algısal LPIPS** orta düzey VGG öznitelik istatistiklerini eşleştirir.
  3. **PatchGAN eleştirmeni** keskin yüksek frekanslı dokuları dayatmak için yerel $N \times N$ yamaları puanlar.

<!--en:7218a351-->
::: {.slide title="Konuşma Vokoderleri (HiFi-GAN) ve Faz Belirsizliği"}

<!--en:d4eded27-->
[Dalga Biçimi Regresyonu Neden Sessizliğe Çöker?]{.kicker}

<!--en:23e647dd-->
- **Zaman bölgesinde $L_2$ dalga biçimi regresyonu neden başarısız olur?** Bir mel-spektrogram $\omega$ frekans genliğini belirtir ama $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$ ($a = \pi$) fazını atar; bu yüzden koşullu ortalama dalga biçimi **tam sessizliktir** ($\frac{\sin\pi}{\pi} = 0$).

<!--en:27d20fce-->
- **HiFi-GAN (Kong vd., 2020):** Çerçeveler boyunca tutarlı fazları zorlamak için mel-spektrogram $L_1$ kaybını çok periyotlu ve çok ölçekli zaman bölgesi dalga biçimi eleştirmenleriyle eşleştirir.

<!--en:ae8c7044-->
::: {.slide title="Sentez: §{num:chap_gans} Kapsamındaki Tüm Çekişmeli Oyunlar"}

<!--en:cb8a9aab-->
[Altı Formülasyonun Karşılaştırılması]{.kicker}

<!--en:6de1bfa1-->
| Çekişmeli formülasyon | En uygun eleştirmen tahmini | Puanlama mekanizması | Eleştirmen kısıtı / cezası | Ayrık destek gradyanı ($D^\star$ noktasında) |

<!--en:df74f260-->
| **Lojistik / $f$-GAN (§{sec_basic_gan}–§{num:sec_gan_objectives})** | $\log(p/q)$ veya $f'(p/q)$ | Tek örnekli sınıflandırma | Kısıtsız | Doyuma ulaşır ($\mathrm{JS} = \log 2$) |

<!--en:d4917dfe-->
| **Menteşe (§{sec_gan_objectives})** | $\operatorname{sign}(\log(p/q))$ | Paylı sınıflandırma | Kısıtsız veya spektral norm | Doyuma ulaşır ($\kappa$-Lip ile $2/\kappa$ sınırına dek doğrusal) |

<!--en:0f68cdd7-->
| **MMD (§{sec_gan_objectives})** | Çekirdekle yumuşatılmış $p - q$ | Ortalamalar farkı | RKHS birim yuvarı (eleştirmen ağı yok) | $s$ çekirdek bant genişliği içinde sıfırdan farklı |

<!--en:bab1d83b-->
| **Wasserstein-1 (§{sec_gan_objectives})** | Kantorovich potansiyeli | Ortalamalar farkı | 1-Lipschitz yuvarı (WGAN-GP) | Tüm uzaklıklarda sabit birim eğim |

<!--en:4b844a0e-->
| **RpGAN (§{sec_gan_relativistic})** | $\log(p/q) + c$ | İkili Bradley-Terry sıralaması | Kısıtsız | Doyuma ulaşır ($d_{\mathrm{Rp}} = \log 2$) |

<!--en:7be209f3-->
| **R3GAN (§{sec_gan_convergence}–§{num:sec_gan_conditional})** | $2\sqrt{\gamma}$ ölçeği altında alçak geçiren filtreli $\log(p/q)$ | İkili Bradley-Terry sıralaması | $p, q$ üzerinde sıfır merkezli $R_1 + R_2$ | Sönümlü eleştirmen üzerinden düzgün aradeğerleme |

<!--en:e7534d5d-->
::: {.slide title="Kavram Kontrolü: Bulanıklaşma, Damıtım ve Faz"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:2456dca4-->
Güncel üretici hatlarda koşullu ortalama bulanıklaşması ve çekişmeli kayıplar hakkındaki anlayışınızı sınayın:

<!--en:bb6e08c1-->
1. **Tam örneklemenin PSNR maliyeti:** İdeal bir $\hat{x} \sim p(x \mid c)$ örnekleyicisi için Blau ve Michaeli'nin $\mathbb{E}[\|x - \hat{x}\|^2] = 2\,\mathbb{E}[\|x - \mu(c)\|^2]$ özdeşliğini kullanarak, kusursuz gerçekçilikte bir üreticinin bulanık $\mu(c)$ koşullu ortalamasına göre kaç desibel Tepe Sinyal-Gürültü Oranı ($\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$) kaybettiğini bulun.

<!--en:dcc5edb1-->
2. **Vokoderlerde kısmi faz belirsizliği:** $\vartheta \sim \textrm{Uniform}[-\pi/2, \pi/2]$ fazlı $x_n = \sin(\omega n + \vartheta)$ sinüzoidal ses çerçevesi modelinde, $L_2$ dalga biçimi regresyonu sinyali gerçek genliğin hangi kesrine küçültür? Bir vokoder zaman bölgesi dalga biçimi eleştirmeni olmadan yalnızca çerçeve düzeyinde DFT genlik hatasını en küçüklerse nasıl bir kusur oluşur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:b8ddbd7a-->
1. MSE değerinin iki katına çıkması $\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$ değerini $10\log_{10}(2) \approx \mathbf{3.01\text{ dB}}$ düşürür.

<!--en:23bd1023-->
2. $a = \pi / 2$ değerinde genlik $\frac{\sin(\pi/2)}{\pi/2} = \mathbf{\frac{2}{\pi} \approx 0.637}$ oranında küçülür. Yalnızca çerçeve düzeyinde DFT genlik hatasını en küçüklemek her çerçevenin $\vartheta_k$ fazını bağımsız bırakır; bu da her çerçeve sınırında zaman bölgesi dalga biçimi ayırt edicisinin anında cezalandırdığı **faz süreksizliği çıtırtıları** yaratır.

<!--en:ef20a051-->
::: {.slide title="Kavram Kontrolü: Bulanıklaşma, Damıtım ve Faz (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:ac121b30-->
3. **Doğru eğitim paradigmasını seçmek:** (a) Genel amaçlı bir metinden görüntüye temel modeli sıfırdan önceden eğitmek, (b) 50 adımlı bir difüzyon modelini 1 adımlı bir üreticiye damıtmak ve (c) bir gizil difüzyon görüntü belirteçleyicisinin kod çözücüsünü eğitmek görevlerinden hangileri bugün çekişmeli bir eleştirmen kullanır?

<!--en:23db34b8-->
**Yanıt:**

<!--en:e49cd810-->
3. **(a)** geniş kapsam ve kararlı ölçekleme için çok adımlı difüzyon/akış regresyonu kullanırken, **(b)** tek adımlı difüzyon damıtımı (ADD/DMD2) ve **(c)** gizil otokodlayıcı kod çözücüleri (VQGAN/SD-VAE) koşullu ortalama bulanıklaşmasını önlemek amacıyla regresyon/algısal dayanakları **çekişmeli bir eleştirmenle** eşleştirir.

<!--en:ef74c836-->
::: {.slide title="Özet: GAN'ların Ötesinde Çekişmeli Kayıplar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:1c43dba2-->
| Uygulama / kavram | Temel matematiksel özdeşlik | Yalnızca regresyon neden başarısız olur? | Çekişmeli eleştirmenin rolü |

<!--en:116309ae-->
| **Koşullu ortalama ayrışımı** | $\mathbb{E}[(x - g(c))^2] = \mathrm{Var}(x \mid c)$ $+ \mathbb{E}[(\mu(c) - g(c))^2]$ | Tekil $L_2$ en küçükleyicisi $\mu(c) = \mathbb{E}[x \mid c]$ ayrı modların ortalamasını alır | Moda bağlanmayı zorlamak için düşük yoğunluklu koridorları cezalandırır ($D^\star = \log\frac{p}{q} \ll 0$) |

<!--en:7e9007a9-->
| **Algı-bozulma ödünleşimi** | $\mathrm{MSE}(\hat{x} \sim p(\cdot \mid c)) = 2\,\mathrm{MSE}(\mu(c))$ | PSNR/MSE optimizasyonu (tam örnekler için $-3\text{ dB}$) bulanık ortalamaları ödüllendirir | Noktasal bozulmayı dağılımsal gerçekçilikle ($q(x \mid c) = p(x \mid c)$) takas eder |

<!--en:e4173a6e-->
| **Tek adımlı difüzyon damıtımı** | $D_\tau^\star(x_\tau) = \mathbb{E}[x_0 \mid x_\tau]$ (öğretmen sonsal ortalaması) | Yüksek gürültülü öğretmen hedefleri tek adımlı öğrencileri koşullu ortalamaya büzer | ADD ve DMD2 öğretmen/skor regresyonunu gerçek görüntüler üzerindeki bir öznitelik eleştirmeniyle eşleştirir |

<!--en:7be03784-->
| **Görüntü belirteçleyicileri (VQGAN / VAE)** | $\mathcal{L}_{L_1} + \lambda_{\textrm{perc}}\mathcal{L}_{\textrm{LPIPS}}$ $+ \lambda_{\textrm{adv}}\mathcal{L}_{\textrm{PatchGAN}}$ | $8\times$ gizil darboğaz ince yerel dokuları $L_1$/LPIPS altında belirsiz bırakır | PatchGAN eleştirmeni yerel yamalar boyunca keskin yüksek frekanslı dokuları dayatır |

<!--en:8bc862a1-->
| **Konuşma vokoderleri (HiFi-GAN)** | $\mathbb{E}_\vartheta[\sin(\omega n + \vartheta)] = \frac{\sin a}{a}\sin(\omega n)$ | Bilinmeyen faz ($a = \pi$) $L_2$ dalga biçimi tahminlerini sessizliğe ($0$) çökertir | Çok periyotlu ve çok ölçekli dalga biçimi eleştirmenleri genlik ve faz sürekliliğini zorlar |
