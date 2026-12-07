<!--en:49b70a11-->
# Çekişmeli Görüntü Üretimi

<!--en:0ce6b095-->
:numref:`sec_basic_gan` içindeki çok katmanlı algılayıcı tanınabilir $28 \times 28$ Fashion-MNIST silüetleri üretti, ancak tam bağlı katmanlar uzamsal yerelliği göz ardı ettiği için dokular kumlu kaldı. $64 \times 64$ boyutlu bir RGB görüntü üretmek, 100 boyutlu bir gizil vektörden $12{,}288$ piksel değeri oluşturmayı gerektirir. Burada iki soru ortaya çıkar:

<!--en:c7caa376-->
1. Çekişmeli görüntü üretimi için hangi evrişimli mimariler kararlı biçimde eğitilir?

<!--en:a86b90d2-->
2. Olabilirlik hesaplanamadığında görüntü üreticilerini nicel olarak nasıl değerlendirip karşılaştırabiliriz?

<!--en:dda3900e-->
Evrişimli üreticiler ve ayırt ediciler, :citet:`Radford.Metz.Chintala.2015` tarafından önerilen Derin Evrişimli GAN (DCGAN) ile GAN'ları ilk kez doğal görüntülere ölçekledi. Difüzyon modelleri (:numref:`chap_diffusion`) o zamandan bu yana genel amaçlı görüntü sentezi için başlıca yöntem haline gelmiş olsa da evrişimli ayırt ediciler ve öznitelik uzayı değerlendirme ölçütleri, modern görüntü belirteçleyicileri ile tek adımlı damıtılmış üreticilerin merkezinde yer almaya devam eder (:numref:`sec_gan_beyond`).

<!--en:223f61a6-->
Bu bölümde 40 597 adet $64 \times 64$ Pokémon karakter görüntüsünden oluşan bir veri kümesi üzerinde eğitim yapıyoruz. Önce klasik 2015 DCGAN mimarisini gerçekleştiriyor, ardından R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` çalışmasından esinlenen minimalist, normalleştirmesiz bir evrişimli omurga kuruyoruz. Bu normalleştirmesiz omurgayı üç amaç altında (cezasız klasik lojistik kayıp, $R_1 + R_2$ cezalı klasik lojistik kayıp ve $R_1 + R_2$ cezalı göreceli eşleştirme kaybı) eğiterek sıfır merkezli gradyan cezalarının (:numref:`sec_gan_convergence`) yığın normalleştirme ve diğer mimari sezgisel kuralların yerini alıp almadığını sınıyoruz. Ardından standart öznitelik uzayı değerlendirme ölçütlerini, yani Fréchet uzaklığı (FID), Çekirdek Inception uzaklığı (KID) ile $k$-NN kesinlik ve duyarlılık ölçütlerini gerçekleştiriyor; son olarak gizil uzay aradeğerlemesini ve ayırt edici aşırı öğrenmesini inceliyoruz.

<!--en:f34a8962-->
## DCGAN Mimarisi

<!--en:9a2ac32a-->
DCGAN :cite:`Radford.Metz.Chintala.2015`, :numref:`sec_basic_gan` içindeki klasik doygunlaşmayan lojistik amacı korur ve evrişimli eğitimi bir dizi mimari kural aracılığıyla kararlı hale getirir:

<!--en:5de4940a-->
- Üreticideki uzamsal yukarı örnekleme *devrik evrişimler* (kesirli adım aralıklı evrişimler) kullanırken, ayırt edicideki aşağı örnekleme ortaklama katmanları yerine adım aralıklı evrişimler kullanır.

<!--en:1f14b42f-->
- Üreticinin çıktı katmanı ve ayırt edicinin girdi katmanı dışındaki her evrişimden sonra *yığın normalleştirme* uygulanır.

<!--en:fcfb6174-->
- Üretici gizli katmanlarda ReLU aktivasyonları ve çıktıda ($[-1, 1]$ aralığındaki piksel değerleriyle eşleşen) $\tanh$ aktivasyonu kullanırken, ayırt edici sıfır gradyanlı ölü bölgeleri önlemek için baştan sona sızıntılı ReLU ($\text{slope} = 0.2$) kullanır.

<!--en:416195ca-->
- Ağırlıklar $\mathcal{N}(0, 0.02^2)$ dağılımından ilklenir ve Adam azaltılmış $\beta_1 = 0.5$ momentumuyla çalıştırılır.

<!--en:2c3850f5-->
### Pokémon Karakter Görüntüleri Veri Kümesi

<!--en:1f2c9537-->
Veri kümemiz [pokemondb.net](https://pokemondb.net/sprites) adresinden alınan, $64 \times 64$ boyutuna yeniden ölçeklenmiş ve $[-1, 1]$ aralığına taşınmış 721 Pokémon türüne ait 40 597 RGB karakter görüntüsünden oluşur. Veri kümesinin tamamı belleğe sığdığından `load_pokemon` fonksiyonu tüm görüntüleri tek bir tensöre çözer.

<!--en:5e89459f-->
Sabit bir permütasyon görüntülerin onda birini ayırır; bu görüntüler eğitimde hiçbir zaman kullanılmaz. Üretilen görüntülerin karşılaştırıldığı gerçek örnek kümesini oluştururlar ve eleştirmenin kendi eğitim görüntülerine görülmemiş görüntülerden daha yüksek puan verip vermediğini gösterirler. Ayrım türe göre değil görüntüye göre yapıldığından aynı türün çeşitlemeleri her iki tarafa da düşebilir ve bir eğitim görüntüsünü kopyalayan bir üretici, ayrılmış kümedeki bir çeşitlemeye yakın düşebilir.

<!--en:53d12cd4-->
### Devrik Evrişimler ve Yığın Normalleştirme

<!--en:7944a414-->
DCGAN, 100 kanallı $1 \times 1$ boyutlu bir öznitelik haritasını $64 \times 64$ boyutlu bir görüntüye yukarı örneklemek için *devrik evrişimler* (:numref:`sec_transposed_conv`) kullanır. Çekirdek boyutu $k$, adım aralığı $s$ ve dolgusu $p$ olan bir devrik evrişim, $n \times n$ boyutlu uzamsal bir ızgarayı kenar uzunluğu şu olan bir çıktıya eşler:

<!--en:699a7d9e-->
$k = 4, s = 2, p = 1$ seçildiğinde her katman uzamsal çözünürlüğü ikiye katlar ($n \to 2n$); ilk katmanda ($k = 4, s = 1, p = 0$) ise $1 \times 1$ boyutlu girdi $4 \times 4$ boyutuna genişler. Tersine, $k = 4, s = 2, p = 1$ parametrelerine sahip adım aralıklı bir evrişim uzamsal çözünürlüğü yarıya indirir.

<!--en:4f1346b0-->
:numref:`fig_gan_dcgan` üzerinde gösterildiği gibi DCGAN üreticisi, 3 RGB kanalı üretmeden önce her aşamada kanal genişliğini yarıya indirerek $1 \to 4 \to 8 \to 16 \to 32 \to 64$ çözünürlükleri boyunca beş devrik evrişimi art arda bağlar. Ayırt edici ise bu hiyerarşiyi adım aralıklı evrişimlerle tek bir $1 \times 1$ logit değerine kadar tersine çevirir.

<!--en:f3bfbf48-->
![DCGAN mimarisi :cite:`Radford.Metz.Chintala.2015` (512 temel kanal genişliği ve $4 \times 4$ çekirdeklerle). Üretici 100 boyutlu bir gizil vektörü devrik evrişimlerle $64 \times 64$ RGB görüntüye eşler; eleştirmen ise adım aralıklı evrişimlerle bu hiyerarşiyi tersine çevirir. Üretici çıktı katmanı ve eleştirmen girdi bloğu dışındaki her blokta yığın normalleştirme kullanılır.](../img/mdl-gan-dcgan.svg)

<!--en:261594fc-->
Dört `G_block` aşamasını son bir devrik evrişim ve `tanh` ile üst üste dizmek `net_G` ağını oluştururken, dört `D_block` aşaması (ilk blokta yığın normalleştirme atlanarak) ve bir $4 \times 4$ evrişim `net_D` ağını oluşturur; 100 boyutlu iki gizil vektör üzerindeki ileri geçiş çıktı şekillerini doğrular:

<!--en:d589dd62-->
### Klasik Kayıp ile Eğitim

<!--en:6065b2da-->
:numref:`sec_basic_gan` içindeki eleştirmenin lojistik regresyon adımı ile üreticinin doygunlaşmayan adımını dönüşümlü çalıştıran `d2l.train_gan` döngüsü görüntülere hiç değiştirilmeden uygulanır. Makaledeki 128 yerine 256 görüntülük daha büyük bir mini yığınla DCGAN ayarlarını kullanıyoruz: öğrenme oranı $2 \cdot 10^{-4}$, $\beta_1 = 0.5$ ve $\mathcal{N}(0, 0.02^2)$ dağılımından çekilen evrişim çekirdekleri. Yığın normalleştirme ölçekleri, yazarların yayımladığı koddaki gibi $\mathcal{N}(1, 0.02^2)$ dağılımından, kaydırmaları ise sıfırdan başlar.

<!--en:46765edb-->
Üreticinin son ağırlıklarından değil, yakın geçmişteki ağırlıklarının ortalamasından örnekleme yapıyoruz. `EMA`, parametrelerin her adımdan sonra şu şekilde güncellenen üstel hareketli ortalamasını tutar:

<!--en:df4704de-->
böylece geçmiş bir adımın ağırlığı her $n_{1/2}$ adımda bir, yani *yarı ömür* süresinde yarıya iner. Oyunun yinelemeleri denge noktası etrafında döner (:numref:`sec_gan_convergence`); bu nedenle ortalamaları dengeye tekil yinelemelerden daha yakın durur. Yığın normalleştirme istatistikleri parametre değildir ve ortalama model bunları canlı ağdan kopyalar. Kopyalanan istatistikler ortalaması alınmış ağırlıklara değil canlı ağırlıklara ait olduğundan eğitim sonrasında bunları yeniden tahmin ederiz.

<!--en:55993539-->
Bu bölümün sonraki çalıştırmaları 32 000 görüntü üzerinden ortalama alır; bu da 64 yığın boyutunda 500 adımlık bir yarı ömre karşılık gelir. 256 yığın boyutunda aynı 32 000 görüntü 125 adım sürer ve bu çalıştırmanın 2840 adımının (her biri 142 adımlık 20 dönem) yirmide birinden azdır.

<!--en:fb1ae5b0-->
Yazdırılan eleştirmen kaybı, :numref:`sec_basic_gan` içindeki iki yığın ortalamasının toplamıdır ve dengede $2 \log 2 \approx 1.39$ değerine eşittir; üreticinin kaybı ise orada $\log 2 \approx 0.69$ olur.

<!--en:1b036a95-->
Sonraki hücre, ortalaması alınmış üreticiyi eğitim kipinde 100 yeni gizil kod yığını üzerinde çalıştırarak ortalama modelin yığın normalleştirme istatistiklerini yeniden tahmin eder. Hareketli ortalamalar yığın başına 0.1 oranında unuttuğundan kopyalanmış değerlerin ağırlığı $0.9^{100} \approx 3 \cdot 10^{-5}$ düzeyine, yani pratikte sıfıra iner.

<!--en:058a2619-->
Her görüntünün yalnızca kendi gizil koduna bağlı olması için değerlendirme kipinde örnekleme yapıyoruz.

<!--en:29851e2c-->
Üretilen karakter görüntüleri beyaz arka plan üzerinde çeşitli silüetler ve renk paletleri sergiler, ancak dokular yer yer lekelidir. Ayırt edici kaybının ($\sim 0.25\text{--}0.45$) mod çökmesine yol açmadan $2\log 2 \approx 1.39$ değerinin oldukça altında kaldığına dikkat edin.

<!--en:b69ac394-->
## Normalleştirmesiz Omurga

<!--en:e7113128-->
DCGAN'ı izleyen yıllarda büyük ölçekli görüntü GAN'ları çok sayıda mimari kararlılaştırıcı biriktirdi (StyleGAN2 :cite:`Karras.Laine.Aittala.ea.2020` on ayrı tekniği bir araya getirdi). R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`, amaç fonksiyonu $R_1 + R_2$ gradyan cezaları ve göreceli eşleştirme kaybıyla düzenlileştirildiğinde bu amaca özel mimari eklentilerin kaldırılabileceğini gösterdi. Özellikle $R_1$ ve $R_2$ kullanılırken ayırt edicide yığın normalleştirmenin çıkarılması şarttır; çünkü yığın normalleştirme mini yığın içindeki örnekleri birbirine bağlayarak örnek bazlı girdi gradyanı hesabını bozar.

<!--en:bdd2d929-->
### Mimari ve Giriş Yelpazesi İlklemesi

<!--en:075c9db5-->
Normalleştirme katmanları veya çıktı $\tanh$ aktivasyonu içermeyen minimalist bir evrişimli omurga (:numref:`fig_gan_backbone`) kuruyoruz:

<!--en:9d929955-->
- Üretici, öğrenilen $4 \times 4 \times 128$ boyutlu sabit bir tensörü $z$ vektörünün doğrusal izdüşümüyle ($4 \times 4 \times 100$ ve :numref:`sec_gan_conditional` içinde sınıf koşullaması için kullanılan isteğe bağlı ek kanallarla) birleştirir; ardından çift doğrusal aradeğerleme, $3 \times 3$ evrişim ve sızıntılı ReLU ($\text{slope} = 0.2$) kullanarak dört kez ($4 \to 8 \to 16 \to 32 \to 64$) yukarı örnekler. Çift doğrusal yukarı örneklemeyi izleyen $3 \times 3$ evrişim, düzensiz devrik evrişim örtüşmesinin yol açtığı dama tahtası izlerini önler (:numref:`fig_gan_transposed_overlap`) :cite:`Odena.Dumoulin.Olah.2016`.

<!--en:5fc2d4d5-->
- Eleştirmen bu yapıyı $3 \times 3$ evrişimler, sızıntılı ReLU ve çift doğrusal aşağı örnekleme ile $4 \times 4$ boyutlu $\phi(x)$ öznitelik haritasına ve ardından doğrusal bir çıkış başlığına kadar yansıtır.

<!--en:cfc66be1-->
- Yığın normalleştirme olmadan katmanlar boyunca aktivasyon varyansını korumak için tüm ağırlıklar, $0.2$ eğimli sızıntılı ReLU için ölçeklenmiş He giriş yelpazesi ilklemesini :cite:`He.Zhang.Ren.ea.2015` kullanır: varyans $2 / ((1 + 0.2^2)\,n_{\mathrm{in}})$.

<!--en:871cea05-->
![Normalleştirmesiz evrişimli omurga. Üretici öğrenilen $4 \times 4 \times 128$ sabiti izdüşümlü bir gizil vektörle birleştirir, ardından dört aşamalı çift doğrusal yukarı örnekleme, $3 \times 3$ evrişim ve sızıntılı ReLU uygular. Eleştirmen bu hiyerarşiyi çift doğrusal aşağı örnekleme ile doğrusal bir başlığa kadar tersine çevirir.](../img/mdl-gan-backbone.svg)

<!--en:d0e859ce-->
![Adım aralığı 2 olan bir devrik evrişimin örtüşme sayıları. Her girdi pikseli çıktının üzerine çekirdeğin bir kopyasını basar ve sınırlardan uzaktaki her sayı ilgili çıktı pikselini örten baskı sayısını gösterir. Komşu iki baskı çerçeveyle belirtilmiştir. $3 \times 3$ çekirdekte (sol) sayılar 4, 2 ve 1 arasında değişir; bu yüzden sabit ağırlıklar bile dama tahtası deseni boyar. Boyutu adım aralığının tam katı olan $4 \times 4$ çekirdekte (sağ) ise her piksel tam dört kez örtülür.](../img/mdl-gan-transposed-overlap.svg)

<!--en:16d92ecf-->
Eleştirmen üreticinin ayna görüntüsüdür. Dört aşamalı evrişim, sızıntılı ReLU ve çift doğrusal aşağı örnekleme $64 \times 64$ boyutlu görüntüyü $4 \times 4$ boyutuna indirir; karıştırıcı bir evrişim ve doğrusal başlık tek bir puan döndürür.

<!--en:7267de97-->
Üreticinin $\sim 2.8\text{M}$, eleştirmenin ise $\sim 1.6\text{M}$ parametresi vardır.

<!--en:33e620a8-->
## Kontrollü Kayıp Karşılaştırması

<!--en:ec05deb8-->
### Üç Deney Kolu

<!--en:f7aa79a4-->
Normalleştirmesiz omurgayı özdeş başlangıç ağırlıklarından başlayarak Adam ($\beta_1 = 0, \beta_2 = 0.99, \text{lr} = 2 \times 10^{-4}$), 64 yığın boyutu, rastgele yatay çevirmeler ve EMA ($\text{half-life} = 500$ adım) ile yalnızca eğitim amacını değiştirerek üç kez eğitiyoruz:

<!--en:07a5188f-->
burada $L(D)$ ya klasik lojistik kayıptır (`d2l.gan_loss_D`) ya da göreceli eşleştirme kaybıdır (`d2l.rpgan_loss_D`); üretici ise karşılık gelen doygunlaşmayan kaybı kullanır:

<!--en:8e72bae3-->
| kol | eleştirmen kaybı | gradyan cezası | adım |

<!--en:c298424f-->
| `NS` | klasik lojistik | $\gamma = 0$ (yok) | 6000 |

<!--en:1896ad0d-->
| `NS + R1 + R2` | klasik lojistik | $\gamma = 10$ | 12 000 |

<!--en:5e99d714-->
| `RpGAN + R1 + R2` | göreceli eşleştirme | $\gamma = 10$ | 12 000 |

<!--en:61fe43a0-->
İlk iki kolu karşılaştırmak $R_1 + R_2$ gradyan cezasının etkisini yalıtır (cezasız kol çok daha önce çöktüğü için 6000 adımda durdurulur); ikinci ve üçüncü kolları karşılaştırmak ise ikili sıralamanın etkisini yalıtır (Alıştırma :exref:`ex_dcgan-penalty-weight-resolution`, $\gamma$ katsayısının görüntü çözünürlüğüyle nasıl ölçeklendiğini inceler). Kaydedilmiş iki yardımcı fonksiyon eğitim döngüsünü destekler: `sample_real` yatay çevirmeli rastgele mini yığınlar çeker, `pair_stats` ise ikili sıralama doğruluğunu $\hat P(D(x) > D(x'))$ ve ortalama göreceli sıralama ağırlığını $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$ hesaplar.

<!--en:1360b763-->
JAX'te her eğitim yinelemesinde `d2l.critic_step` ve `d2l.generator_step` adımlarını derlenmiş tek bir çağrıda birleştirmek için önce `r3gan_step` fonksiyonunu derliyoruz:

<!--en:5ac5a855-->
Kaydedilen `train_r3gan` döngüsü, çevrilmiş gerçek yığınlar üzerinde :numref:`sec_gan_convergence` içindeki `d2l.critic_step` ve `d2l.generator_step` fonksiyonlarını dönüşümlü çalıştırır ve her adımdan sonra EMA üreticisini günceller. Eleştirmen adımı $R_1$ ve $R_2$ yığın ortalamalarını döndürdüğünden eleştirmenin gerçek görüntüler üzerindeki dikliği olan $\mathbb{E}_x\|\nabla_x D(x)\|^2$ her kolda kaydedilir (ilk kolda $\gamma = 0$ ağırlığıyla). Döngü ayrıca her 250 adımda bir 256 yeni çifte `pair_stats` uygular:

<!--en:38e55f80-->
`train_arm` fonksiyonu her kolda aynı tohumdan iki ağı kurar, eğitir ve eleştirmenin eğitim–ayrılmış küme farkını, yani 1024 eğitim görüntüsü ile 1024 ayrılmış görüntü üzerindeki ortalama puan farkını döndürür.

<!--en:31fa408d-->
Cezalı bir adım, ceza terimi eleştirmenin girdi gradyanının ikinci kez türevini aldığı için cezasız adımdan daha maliyetlidir. Her çalıştırmadan sonra eleştirmenin son 2000 adımdaki sekiz kontrol üzerinden ortalanmış kaybını ve cezasını, ayrıca eğitim–ayrılmış küme farkını yazdırıyoruz.

<!--en:5c279c0f-->
Her iki cezalı eleştirmen kendi denge değerlerinin biraz altına yerleşirken (klasik lojistik için $2\log 2 \approx 1.39$ karşısında $1.04$; eşleştirme için $\log 2 \approx 0.69$ karşısında $0.47\text{--}0.51$), cezasız eleştirmen $0.57\text{--}0.58$ düzeyine düşer.

<!--en:690cf827-->
### Eğitim İzleri ve Üretilen Örnekler

<!--en:72bd2f80-->
Her 250 adımda bir eleştirmenin karesel girdi gradyanını $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$, ikili sıralama doğruluğunu $\hat P(D(x) > D(x'))$ ve göreceli sıralama ağırlığını $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$ çizdirmek, gradyan cezasının eğitimi nasıl kararlı kıldığını gösterir:

<!--en:2c9526bf-->
$R_1 + R_2$ olmadığında eleştirmenin karesel gradyan normu iki büyüklük mertebesi tırmanır (cezalı eleştirmenlerdeki $\sim 0.01$ karşısında $1\text{--}8$ düzeyine ulaşır). Üç eleştirmenin tamamı çiftlerin $> 90\%$ oranındaki kısmını doğru sıralasa da cezalı eleştirmenler küçük bir puan farkını korurken ($w_{\mathrm{Rp}} \in [0.25, 0.40]$, yaklaşık $0.7$ ortanca logit farkına karşılık gelir), cezasız eleştirmen $w_{\mathrm{Rp}}$ değerini $0.15$ altına iter.

<!--en:a759f42e-->
Örnek kalitesini görsel olarak karşılaştırmak için önce $[-1, 1]$ aralığındaki bir görüntü yığınını tek bir $[0, 1]$ ızgarasına yerleştiren `tile_images` yardımcısını tanımlıyoruz:

<!--en:a9dec851-->
Şimdi dört EMA üreticisinin tamamını (DCGAN ve üç normalleştirmesiz kol) aynı 64 gizil vektör `z_show` üzerinde değerlendiriyor ve çıktılarını $8 \times 8$ ızgaralar halinde döşüyoruz:

<!--en:ee7a24ce-->
Yığın normalleştirme veya gradyan cezaları olmadığında `NS` kolu tam bir mod çökmesi yaşar (64 gizil kodun tamamında tekdüze gri bir doku üretir; bkz. Alıştırma :exref:`ex_dcgan-rerun-arm-classic-loss`). $R_1 + R_2$ eklemek (`NS + R1 + R2` ve `RpGAN + R1 + R2`) çökmeyi önler ve temiz beyaz arka planlar üzerinde ortalanmış, çeşitli karakter silüetleri üretir.

<!--en:ae892e27-->
## Nicel Değerlendirme Ölçütleri

<!--en:c70106dc-->
Görsel inceleme yıkıcı çökmeyi kolayca yakalar, ancak çalışan iki üreticiyi karşılaştırmak nicel ölçütler gerektirir. Standart GAN değerlendirmesi, $n$ gerçek görüntüyü ve $n$ üretilen görüntüyü önceden eğitilmiş bir öznitelik çıkarıcı $\phi(x) \in \mathbb{R}^d$ üzerinden gömer ve iki ampirik öznitelik dağılımı arasındaki uyuşmazlığı :numref:`sec_gan_objectives` içindeki kapalı biçimli uzaklıklarla ölçer.

<!--en:cbb2d481-->
### FID ve KID

<!--en:81b55e3e-->
1. **Fréchet Inception uzaklığı (FID)** :cite:`Heusel.Ramsauer.Unterthiner.ea.2017`, gerçek ve üretilen öznitelik bulutlarına çok değişkenli $\mathcal{N}(\mu_p, \Sigma_p)$ ve $\mathcal{N}(\mu_q, \Sigma_q)$ Gauss dağılımlarını oturtur ve aralarındaki karesel Wasserstein-2 uzaklığını hesaplar :cite:`Dowson.Landau.1982,Givens.Shortt.1984`:

   $$
   \begin{aligned}
   \mathrm{FID}
   &= \big\| \mu_p - \mu_q \big\|^2 \\
   &\quad + \operatorname{tr}\!\Big( \Sigma_p + \Sigma_q
   - 2 \big( \Sigma_p^{1/2}\, \Sigma_q\, \Sigma_p^{1/2} \big)^{1/2} \Big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_fid`

   FID yalnızca öznitelik dağılımının ilk iki momentine bağlıdır ve yerine koymalı örneklem kovaryans tahmin edicisi sonlu örneklem boyutlarında pozitif $O(1/n)$ yanlılığa sahiptir (Alıştırma :exref:`ex_dcgan-measure-finite-sample-bias`).

<!--en:1143fbfe-->
2. **Çekirdek Inception uzaklığı (KID)** :cite:`Binkowski.Sutherland.Arbel.ea.2018`, öznitelik momentlerini üçüncü dereceye kadar karşılaştıran kübik polinom çekirdeği $k(u, v) = (u^\top v / d + 1)^3$ ile yansız karesel maksimum ortalama uyuşmazlığını (`d2l.mmd2_unbiased`, :numref:`sec_gan_objectives`) hesaplar (Alıştırma :exref:`ex_dcgan-moments-fid-kid`):

   $$
   \begin{aligned}
   \widehat{\mathrm{MMD}}^2
   &= \frac{1}{n_p(n_p-1)} \sum_{i \neq i'} k\big(\phi(x_i), \phi(x_{i'})\big) \\
   &\quad + \frac{1}{n_q(n_q-1)} \sum_{j \neq j'} k\big(\phi(x'_j), \phi(x'_{j'})\big) \\
   &\quad - \frac{2}{n_p n_q} \sum_{i,j} k\big(\phi(x_i), \phi(x'_j)\big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_kid`

<!--en:cd64a997-->
### Öznitelik Ağı

<!--en:ccb9c3b6-->
Standart karşılaştırma testleri FID ve KID değerlerini ImageNet üzerinde önceden eğitilmiş bir Inception-v3 ağından alınan 2048 boyutlu özniteliklerle veya özgözetimli DINOv2 öznitelikleriyle hesaplar :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Oquab.Darcet.Moutakanni.ea.2024`. Bu not defterini kendi içinde bağımsız tutmak için $32 \times 32$ çözünürlükte 15 dönem boyunca hafif bir 3 bloklu CIFAR-10 sınıflandırıcısı olan `d2l.FeatureCNN` (:numref:`subsec_utils_feature_cnn`) ağını eğitiyor ve ($64 \times 64$ görüntüleri $2 \times 2$ ortalama ortaklama ile $32 \times 32$ boyutuna indirerek) ağın 128 boyutlu sondan bir önceki katmanını $\phi$ olarak kullanıyoruz.

<!--en:450419b5-->
Bellek açısından güvenli değerlendirme için `batched` yardımcısını kullanarak CIFAR-10 veri kümesini yüklüyor, `d2l.FeatureCNN` ağını $32 \times 32$ çözünürlükte rastgele 4 piksellik kaydırmalarla eğitiyor ve test kümesi sınıflandırma doğruluğunu doğruluyoruz:

<!--en:49a641c9-->
### Kesinlik ve Duyarlılık

<!--en:64be1072-->
FID veya KID gibi tek bir uzaklık ölçütü birbirinden farklı iki hata kipini birbirine karıştırır: *düşük aslına uygunluk* ($p$ desteğinin dışında gerçekçi olmayan görüntüler üretmek) ve *düşük kapsam* (mod düşmesi, yani $p$ dağılımının bazı bölgelerini kaplayamamak). :citet:`Kynkaanniemi.Karras.Laine.ea.2019` çalışması bunları öznitelik uzayındaki $K$-en yakın komşu yuvarlarıyla ayırır. Her gerçek $\phi(x_i)$ özniteliğinin etrafında kendi $K$. en yakın gerçek komşusuna uzanan Öklid yuvarını $B(\phi(x_i), r_i)$ olarak tanımlayalım; üretilen öznitelikler arasında da $B(\phi(x'_j), r'_j)$ yuvarını benzer biçimde tanımlayalım (burada $K = 3$ kullanıyoruz). Bu durumda:

<!--en:fe8ec8eb-->
*Kesinlik*, üretilen örneklerin tahmin edilen gerçek öznitelik desteğinin içine düşen kesridir; *duyarlılık* ise gerçek örneklerin tahmin edilen üretilmiş öznitelik desteğinin kapsadığı kesirdir. Bir üretici tek bir çıktıya çöktüğünde $K$-NN yarıçapları $r'_j$ sıfıra büzülür ve duyarlılığı $0$ değerine düşürür.

<!--en:a6739e5e-->
### Çalıştırmaların Puanlanması

<!--en:7ed020bf-->
Her üreticinin hareketli ortalamasından alınan $n = 4{,}059$ örneği, ayrılmış 4059 karakter görüntüsünün tamamına karşı puanlıyoruz. Her üretici iki ayrı gizil kod çekilişi üzerinde puanlanır; böylece ikinci satır yalnızca örnekler değiştiğinde puanın ne kadar oynadığını gösterir. Taban değeri olarak 4059 eğitim görüntüsünden oluşan ayrık iki kümeyi birbirine karşı puanlıyoruz: aralarındaki her uzaklık tahmin edici gürültüsüdür ve FD için aynı zamanda sonlu örneklem yanlılığıdır. Öznitelik ağı bize ait olduğundan puanları FID ve KID yerine FD ve $\mathrm{MMD}^2$ olarak adlandırıyoruz; ayrıca on iki kat fazla örnek kullanan yayımlanmış değerlerle doğrudan karşılaştırılamazlar. Omurgada tanh bulunmadığından puanlamadan önce çıktılarını kırpıyoruz; son iki sütun $+1$ üstündeki ve $-1$ altındaki ham piksel değerlerinin kesrini raporlar.

<!--en:d3c3cc72-->
Her öznitelik kümesi ayrılmış karakter görüntülerinin öznitelik kümesiyle karşılaştırılır; ilk satır taban değeridir.

<!--en:97919362-->
Tablo birkaç temel dersi öne çıkarır:

<!--en:4e846ab4-->
1. **Gerçeğe karşı gerçek taban değeri:** $4{,}059$ gerçek görüntüden oluşan ayrık iki küme (sonlu örneklem kovaryans yanlılığı nedeniyle) $\text{FD} \approx 0.2$, $\widehat{\mathrm{MMD}}^2 \approx 0.000$ ve $0.95$ kesinlik/duyarlılık puanı alır. İkinci bir gizil kod çekilişini değerlendirmek FD değerini $\leq 0.2$ kadar değiştirir.

<!--en:2caff9c3-->
2. **Çökme ve cezalı eğitim karşılaştırması:** Çökmüş cezasız `NS` kolu $\text{recall} = 0.00$ ve $\text{precision} \leq 0.07$ ile $\text{FD} \approx 64\text{--}72$ puanı alır. $R_1 + R_2$ eklemek FD değerini bir büyüklük mertebesi düşürür ($\sim 3.5\text{--}5.5$), kesinliği $\sim 0.35\text{--}0.4$ ve duyarlılığı $\sim 0.4$ düzeyine çıkarır.

<!--en:9afe1c5e-->
3. **Öznitelik uzayı hassasiyeti (DCGAN ve cezalı omurga):** Cezalı omurga $64 \times 64$ çözünürlükte daha temiz görsel dış hatlar ve beyaz arka planlar üretse de 2015 DCGAN modeli, $2 \times 2$ aşağı örneklemenin DCGAN'ın yüksek frekanslı lekelerini yumuşattığı $32 \times 32$ CIFAR-10 sınıflandırıcı özniteliklerimizde daha düşük FD ($\sim 2$) ve $\widehat{\mathrm{MMD}}^2$ elde eder. Öznitelik uzayı ölçütleri her zaman dayandıkları öznitelik ağının değişmezliklerini ve çözünürlüğünü yansıtır.

<!--en:ee96e2fa-->
## Gizil Uzay Aradeğerlemesi ve Eleştirmen Aşırı Öğrenmesi

<!--en:33782492-->
### Gizil Uzay Aradeğerlemesi

<!--en:b788f25a-->
Üreticinin ayrık şablonları ezberlemek yerine gizil kodlardan görüntülere düzgün bir eşleme öğrenip öğrenmediğini denetlemek için 64 gizil vektör çifti arasında $t \in [0, 1]$ için $z_t = (1 - t)z_0 + t z_1$ ile doğrusal aradeğerleme yapıyor ve üretilen $G(z_t)$ görüntülerini piksel bazlı çapraz geçişlerle $(1 - t)G(z_0) + t G(z_1)$ karşılaştırıyoruz.

<!--en:2955f868-->
Ara gizil aradeğerleme noktaları rastgele üretici çekilişleriyle aynı öznitelik kesinliğini ($\sim 0.35\text{--}0.38$) korur ve şekil ile renkte düzgün biçimde geçiş yaparken, piksel bazlı çapraz geçişler kesinliği yarıya düşen ($\sim 0.18\text{--}0.21$) hayaletli çift pozlamalar üretir.

<!--en:603b81a4-->
### Eleştirmen Aşırı Öğrenmesi ve Sızıntısız Veri Artırma

<!--en:42f4e159-->
$1.6\text{M}$ parametre ve $36{,}538$ eğitim görüntüsüyle eleştirmen, 12 000 adım boyunca her eğitim görüntüsünü kabaca 20 kez görür. Cezalı eleştirmenler çok küçük bir eğitim–ayrılmış küme puan farkı sergiler ($\sim 0.7$ düzeyindeki gerçek–sahte farkına kıyasla $+0.02$ ile $+0.05$ arası; Alıştırma :exref:`ex_dcgan-scale-free-overfitting-statistic`). Ancak daha küçük veri kümelerinde veya daha uzun çalıştırmalarda ayırt edici ezberlemesi FID değerini bozabilir :cite:`Karras.Aittala.Hellsten.ea.2020`. Standart çözüm olan Uyarlamalı Ayırt Edici Artırma (ADA, :citet:`Karras.Aittala.Hellsten.ea.2020`) ve DiffAugment :cite:`Zhao.Liu.Lin.ea.2020`, gradyan yolu içinde hem gerçek hem de üretilen görüntülere tersinir ve *sızıntısız* artırmalar uygular (buna karşılık yatay çevirmelerimizde olduğu gibi yalnızca gerçek görüntüleri artırmak, üreticiyi artırılmış dağılımla eşleşmeye eğitir; Alıştırma :exref:`ex_dcgan-augmentation-leaks`).

<!--en:30ac03ff-->
## Özet

<!--en:c913f398-->
DCGAN, devrik ve adım aralıklı evrişimler, yığın normalleştirme, küçük ağırlık ilklemesi ($\sigma = 0.02$) ve $\beta_1 = 0.5$ seçilmiş Adam aracılığıyla klasik lojistik kayıp altında evrişimli çekişmeli eğitimi kararlı hale getirir. Yığın normalleştirmeyi ve mimari kararlılaştırıcıları kaldırmak cezasız lojistik kaybın tamamen çökmesine yol açarken, sıfır merkezli gradyan cezaları ($R_1 + R_2$) eklemek eleştirmen gradyanlarını iki büyüklük mertebesi sönümleyerek minimalist bir çift doğrusal yeniden örnekleme omurgasının güvenilir biçimde eğitilmesini sağlar. Üretici ağırlıklarının üstel hareketli ortalaması, mevcut olduğunda yığın normalleştirme hareketli istatistiklerinin yeniden kalibre edilmesi koşuluyla minimaks salınımlarını daha da bastırır. Son olarak nicel görüntü değerlendirmesi, gerçek ve üretilen öznitelik bulutlarını her zaman gerçeğe karşı gerçek sonlu örneklem tabanına göre kalibre edilen Fréchet uzaklığı (:eqref:`eq_gan_fid`), Çekirdek Inception uzaklığı (:eqref:`eq_gan_kid`) ile $K$-NN kesinlik ve duyarlılık ölçütleriyle karşılaştırır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:079b218a-->
1. **Gradyan cezası ağırlığı ve görüntü çözünürlüğü.** $\nabla_x D(x)$ ters uzunluk birimine sahip olduğundan ceza ağırlığı $\gamma$, görüntü çözünürlüğüne ve piksel ölçeklemesine bağlıdır.
    1. $U$ operatörü $64 \times 64$ boyutlu bir $x$ görüntüsünü her pikseli $2 \times 2$ bloğa kopyalayarak $128 \times 128$ boyutuna yukarı örneklesin ve $A$ operatörü $D' = D \circ A$ için $D'(Ux) = D(x)$ sağlanacak biçimde her $2 \times 2$ bloğun ortalamasını alsın. $\|\nabla D'(Ux)\|^2$ büyüklüğünü $\|\nabla D(x)\|^2$ cinsinden ifade edin ve $128 \times 128$ cezasını $64 \times 64$ cezasına eşit kılan $\gamma'$ ağırlığını bulun.
    1. Piksel değerleri $[-1, 1]$ yerine $[0, 1]$ aralığına normalleştirilirse $\gamma$ nasıl yeniden ölçeklenmelidir?
    1. (a) şıkkındaki sonucunuzu StyleGAN2-ADA :cite:`Karras.Aittala.Hellsten.ea.2020` içinde kullanılan $\gamma \propto r^2 / B$ ($r$ çözünürlük ve $B$ yığın boyutu olmak üzere) sezgisel kuralıyla ilişkilendirin.
   :exlabel:`ex_dcgan-penalty-weight-resolution`

<!--en:25d1f16f-->
1. [code] **Ölçekten bağımsız eleştirmen aşırı öğrenme istatistikleri.** Farklı puan ölçeklerine sahip amaçlar arasında eleştirmen ezberlemesini karşılaştırmak için :citet:`Karras.Aittala.Hellsten.ea.2020` şu tanımları yapar:

   $$
   \begin{aligned}
   r_v &= \frac{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]}{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{generated}}]}, \\
   r_t &= \mathbb{E}\big[\operatorname{sign}(D_{\textrm{train}})\big].
   \end{aligned}
   $$

    1. Ham fark $\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]$ katsayı $a$ ile ölçeklenirken ve $r_t$ kaydırma $c$ değerine bağlıyken, $r_v$ istatistiğinin pozitif afin dönüşümlere $D \mapsto aD + c$ ($a > 0$) karşı değişmez olduğunu gösterin.
    1. Kaydırmaya karşı değişmez bir eşleştirme eleştirmeni için $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ ifadesi $D$ üzerindeki hangi dönüşümler altında değişmez kalır ve eğitim ile ayrılmış küme puanları özdeş dağılıma sahip olduğunda hangi değeri alır?
    1. `train_arm` fonksiyonunu `net_D` ağını döndürecek biçimde değiştirin ve üç kolun her biri için 1024 görüntü üzerinden $r_v$ ile $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ değerlerini hesaplayın.
   :exlabel:`ex_dcgan-scale-free-overfitting-statistic`

<!--en:9cc0a1eb-->
1. [code] **FID ve KID ölçütlerinin sonlu örneklem yanlılığı.**
    1. $n \in \{250, 500, 1000, 2000, 4059\}$ için her birinde beş rastgele bölme üzerinden $n$ eğitim görüntüsünden oluşan ayrık iki küme arasındaki gerçeğe karşı gerçek FD ve $\widehat{\mathrm{MMD}}^2$ değerlerini hesaplayın.
    1. FD değerine $1/n$ değişkenine göre doğrusal regresyon oturtun ve $1/n \to 0$ sınırına dışdeğerleme yapın (:citet:`Chong.Forsyth.2020`). $n = 500$ ve $n = 4{,}059$ noktalarında sonlu örneklem yanlılığı ne kadar büyüktür?
    1. `RpGAN + R1 + R2` üreticisi için ayrılmış görüntülere karşı $1/n$ doğrusal uyumunu tekrarlayın. $1/n$ eğimi üreticinin öznitelik kovaryansına bağlı olduğundan küçük $n$ değerlerindeki sonlu örneklem yanlılığının iki üreticinin sıralamasını nasıl tersine çevirebileceğini açıklayın.
   :exlabel:`ex_dcgan-measure-finite-sample-bias`

<!--en:8021cfc2-->
1. [code] **Ağırlık ilklemesi ve mod çökmesi.** ● Örnek çeşitliliğini, `z_show` üzerinde üretilen görüntülerin ortalama ikili öznitelik uzaklığının 64 ayrılmış görüntünün ortalama ikili öznitelik uzaklığına oranı olarak tanımlayın.
    1. Cezasız `NS` kolu için He giriş yelpazesi ilklemesi altında ve $\sigma \in \{0.01, 0.02, 0.05\}$ ile $\mathcal{N}(0, \sigma^2)$ ilklemesi altında 5000 adım boyunca her 500 adımda bir örnek çeşitliliğini ve $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$ değerini kaydedin. Eleştirmen gradyan normundaki sıçrama, çeşitlilikteki düşüşten önce mi gerçekleşir?
    1. Giriş yelpazesi çalıştırmasını üç tohum üzerinde tekrarlayın ve çökme adımının tohumdan tohuma ne kadar değiştiğini ölçün.
   :exlabel:`ex_dcgan-rerun-arm-classic-loss`

<!--en:abbb7a5b-->
1. **FID ve KID ölçütlerinin yakaladığı momentler.** ●
    1. Kübik KID çekirdeğini $k(u, v) = (u^\top v / d + 1)^3$ binom teoremiyle açarak anakütle $\mathrm{MMD}^2(p, q)$ değerinin şu ifadeye eşit olduğunu gösterin:

       $$\sum_{j=1}^{3} \binom{3}{j} d^{-j}\, \big\| \mathbb{E}_p[u^{\otimes j}] - \mathbb{E}_q[u^{\otimes j}] \big\|_F^2,$$

       ve dolayısıyla öznitelik dağılımının ilk üç momentini karşılaştırdığını doğrulayın.
    1. Tek boyutlu durumda ($d = 1$), $p = \mathcal{N}(0, 1)$ ile (i) $X \sim \textrm{Exp}(1)$ olmak üzere kaydırılmış üstel dağılım $X - 1$ (ortalama $0$, varyans $1$, çarpıklık $2$) ve (ii) simetrik karışım $\tfrac12\mathcal{N}(-a, 1 - a^2) + \tfrac12\mathcal{N}(a, 1 - a^2)$ ($0 < a < 1$) arasındaki anakütle FID ve kübik çekirdekli $\mathrm{MMD}^2$ değerlerini hesaplayın.
   :exlabel:`ex_dcgan-moments-fid-kid`

<!--en:bce0717a-->
1. **Sızıntısız veri artırmalar.** ● $F$ yatay çevirme operatörü ve $T_\rho r = (1 - \rho)r + \rho\,F_\# r$, $r$ dağılımından gelen örneklerin $\rho$ olasılıkla çevrilmesiyle elde edilen dağılım olsun.
    1. Yalnızca gerçek görüntüler $\rho = \tfrac12$ ile çevrildiğinde (`sample_real` fonksiyonundaki gibi), üretici $T_{1/2} p$ dağılımına doğru eğitilir. Gerçek karakter görüntülerinin $\alpha$ kesri sağa bakan karşılığı olmadan sola bakıyorsa en uygun bir üreticiden alınan örneklerin hangi kesri sağa bakar?
    1. $T_\rho$ eleştirmen içinde hem gerçek hem de üretilen görüntülere uygulandığında, $\rho \neq \tfrac12$ iken $T_\rho q = T_\rho p \implies q = p$ olduğunu (*sızıntısız*, :citet:`Karras.Aittala.Hellsten.ea.2020`), buna karşılık $\rho = \tfrac12$ noktasında $p$ ile aynı çevirme simetrik yoğunluğu paylaşan herhangi bir dağılımın $p$ dağılımından ayırt edilemez olduğunu göstermek için $F^2 = I$ eşitliğini kullanın.
   :exlabel:`ex_dcgan-augmentation-leaks`

<!--en:0168d7f7-->
[Tartışmalar](https://d2l.discourse.group/t/36812)

<!--en:2f3e9583-->
Derin Evrişimli GAN'lar ve Mimari Kararlılaştırma<br>**devrik evrişimler · DCGAN kuralları · EMA ve BatchNorm yeniden kalibrasyonu · normalleştirmesiz R3GAN omurgası · FID, KID ve kesinlik/duyarlılık**

<!--en:35b9cdb9-->
::: {.slide title="Düz Vektörlerden 64×64 RGB Görüntülere Ölçekleme"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:a3111a77-->
Yoğun MLP üreticileri (§{sec_basic_gan}) 2B yerelliği göz ardı eder ve kumlu $28 \times 28$ silüetler verir; $64 \times 64$ RGB üretimi çok daha zordur:

<!--en:e10682ad-->
- **Yüksek boyutlu uzamsal sentez:** $64 \times 64$ boyutlu bir RGB görüntü, $100$ boyutlu bir gizil çekilişten $z \sim \mathcal{N}(0, I_{100})$ üretilen $3 \times 64 \times 64 = 12{,}288$ ilişkili piksel değeri içerir.

<!--en:53247227-->
- **Karşılaştırma veri kümesi ($40{,}597$ Pokémon karakter görüntüsü):** $64 \times 64$ boyutuna getirilip $[-1, 1]$ aralığına ölçeklenir; nicel değerlendirme için $36{,}538$ eğitim ve $4{,}059$ ayrılmış test görüntüsüne bölünür.

<!--en:fc02691c-->
- **İki yol gösterici soru:** (1) Sıfır merkezli gradyan cezaları ($R_1 + R_2$), BatchNorm ve mimari kararlılaştırıcıların yerini alır mı? (2) Olabilirlik olmadan görüntü aslına uygunluğunu ve mod kapsamını nasıl puanlarız?

<!--en:a24e26c4-->
::: {.slide title="Devrik Evrişimler ile Uzamsal Yukarı Örnekleme"}

<!--en:b6eae6dc-->
[Çözünürlüğü İkiye Katlama]{.kicker}

<!--en:ad1ec1ba-->
- **Çözünürlük katlama hiyerarşisi:** Aşama 1 ($k = 4, s = 1, p = 0$) $1 \times 1 \to 4 \times 4$ izdüşümü yapar; Aşama 2–5 ($k = 4, s = 2, p = 1$) uzamsal genişliği $4 \to 8 \to 16 \to 32 \to 64$ boyunca ikiye katlar.

<!--en:b76a100f-->
- **Dama tahtası örtüşme tuzağı (Odena vd., 2016):** Çekirdek boyutu $k$ adım aralığı $s$ ile tam bölünemediğinde (örneğin $k = 3, s = 2$), komşu çıktı pikselleri değişken örtüşme sayıları ($2, 1, 2, 1$) alır ve dama tahtası izleri oluşur.

<!--en:e453b079-->
::: {.slide title="2015 DCGAN Mimarisi ve Kararlılaştırıcılar"}

<!--en:fc0cea51-->
[Mimari Kurallar]{.kicker}

<!--en:9fa67d90-->
Radford, Metz ve Chintala (2015), cezasız doygunlaşmayan lojistik kaybı beş mimari kuralla kararlı hale getirdi:

<!--en:2bac0b35-->
1. **Tamamen evrişimli hiyerarşi:** Tüm ortaklama ve tam bağlı katmanlar $G$ içinde devrik evrişimlerle ($512 \to 256 \to 128 \to 64 \to 3$), $D$ içinde ise adım aralıklı evrişimlerle değiştirilir.

<!--en:1a348546-->
2. **Yığın normalleştirme:** Üretici çıktı katmanı ve ayırt edici girdi bloğu *dışındaki* her evrişimden sonra aktivasyonlar normalleştirilir.

<!--en:fc065211-->
3. **Aktivasyonlar, ilkleme ve Adam:** $G$ içinde ReLU + çıktı $\tanh$; $D$ boyunca sızıntılı ReLU ($\text{slope} = 0.2$); $\mathcal{N}(0, 0.02^2)$ ile çekilen ağırlıklar; $\beta_1 = 0.5$ azaltılmış momentumlu Adam.

<!--en:e8e90be1-->
::: {.slide title="DCGAN Üretici ve Eleştirmen Bloklarının Gerçekleştirimi" only="pytorch"}

<!--en:5a2cf839-->
[Kod Yapısı]{.kicker}

<!--en:bcce77dd-->
::: {.slide title="DCGAN Üretici ve Eleştirmen Bloklarının Gerçekleştirimi" only="jax"}

<!--en:5a2cf839-2-->
[Kod Yapısı]{.kicker}

<!--en:2b40cbf8-->
DCGAN ilklemesi: $\mathcal{N}(0, 0.02^2)$ dağılımından çekirdekler, $\mathcal{N}(1, 0.02^2)$ dağılımından BatchNorm ölçekleri ve $0.9$ hızıyla sönümlenen hareketli ortalamalar:

<!--en:0a270180-->
::: {.slide title="DCGAN Üretici ve Eleştirmen Bloklarının Gerçekleştirimi (Devamı)" only="jax"}

<!--en:5a2cf839-3-->
[Kod Yapısı]{.kicker}

<!--en:53de967e-->
Üretici bloğu devrik evrişimle yukarı örnekler; eleştirmen bloğu adım aralıklı evrişimle aşağı örnekler:

<!--en:6859f9b8-->
::: {.slide title="DCGAN Üretici ve Eleştirmen Bloklarının Gerçekleştirimi (Ağlar)" only="jax"}

<!--en:5a2cf839-4-->
[Kod Yapısı]{.kicker}

<!--en:ad26929f-->
Üst üste dizilen bloklar 100 boyutlu gizil vektörü $64 \times 64$ RGB görüntüye ve oradan tek bir puana eşler:

<!--en:19d942e0-->
::: {.slide title="EMA Ağırlık Ortalaması ve BatchNorm Yeniden Kalibrasyonu" only="pytorch"}

<!--en:b5f00f5b-->
[Dönel Yörüngelerin Sönümlenmesi]{.kicker}

<!--en:2bc5bedd-->
Minimaks gradyan yinelemeleri denge etrafında yörünge çizdiğinden (§{sec_gan_convergence}), kütle merkezleri çözüme son yinelemeden daha yakın durur. Bu nedenle üretici parametrelerinin **üstel hareketli ortalamasından (EMA)** örnekleme yapılır:

<!--en:c4f2d78e-->
- **Yarı ömür parametrelemesi ($n_{1/2}$ adım, $\beta = 2^{-1/n_{1/2}}$):**
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  Yarı ömür $32{,}000$ görüntü olarak seçilir ($256$ yığın boyutunda $n_{1/2} = 125$ adım; $64$ yığın boyutunda $500$ adım).

<!--en:9d2a1a2b-->
- **Tuzak: güncelliğini yitirmiş BatchNorm istatistikleri:** Canlı ağdan kopyalanan hareketli ortalama/varyans tamponları, ortalaması alınmış $\bar{\theta}$ ağırlıklarıyla uyuşmaz. Eğitimden sonra $\bar{\theta}$ için BatchNorm tamponlarını yeniden kalibre etmek üzere `train()` kipinde $100$ yeni ileri yığın ($0.9^{100} \approx 3 \times 10^{-5}$) çalıştırılır.

<!--en:a2c4041d-->
::: {.slide title="EMA Ağırlık Ortalaması ve BatchNorm Yeniden Kalibrasyonu" only="jax"}

<!--en:b5f00f5b-2-->
[Dönel Yörüngelerin Sönümlenmesi]{.kicker}

<!--en:2bc5bedd-2-->
Minimaks gradyan yinelemeleri denge etrafında yörünge çizdiğinden (§{sec_gan_convergence}), kütle merkezleri çözüme son yinelemeden daha yakın durur. Bu nedenle üretici parametrelerinin **üstel hareketli ortalamasından (EMA)** örnekleme yapılır:

<!--en:c4f2d78e-2-->
- **Yarı ömür parametrelemesi ($n_{1/2}$ adım, $\beta = 2^{-1/n_{1/2}}$):**
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  Yarı ömür $32{,}000$ görüntü olarak seçilir ($256$ yığın boyutunda $n_{1/2} = 125$ adım; $64$ yığın boyutunda $500$ adım).

<!--en:9d2a1a2b-2-->
- **Tuzak: güncelliğini yitirmiş BatchNorm istatistikleri:** Canlı ağdan kopyalanan hareketli ortalama/varyans tamponları, ortalaması alınmış $\bar{\theta}$ ağırlıklarıyla uyuşmaz. Eğitimden sonra $\bar{\theta}$ için BatchNorm tamponlarını yeniden kalibre etmek üzere `train()` kipinde $100$ yeni ileri yığın ($0.9^{100} \approx 3 \times 10^{-5}$) çalıştırılır.

<!--en:b432368a-->
::: {.slide title="EMA Ağırlık Ortalaması ve BatchNorm Yeniden Kalibrasyonu (Devamı)" only="jax"}

<!--en:b5f00f5b-3-->
[Dönel Yörüngelerin Sönümlenmesi]{.kicker}

<!--en:d80c2dfa-->
`average` derlenmiş tek bir güncellemedir: kopyanın her parametresini canlı modele doğru kaydırır ve BatchNorm istatistikleri gibi diğer durumları kopyalar:

<!--en:93e63b94-->
::: {.slide title="Pokémon Görüntülerinde DCGAN Eğitim Sonuçları"}

<!--en:14bf9eab-->
[20 Dönemlik Temel Model]{.kicker}

<!--en:7beed333-->
DCGAN'ın klasik doygunlaşmayan lojistik kayıpla $20$ dönem ($256$ yığın boyutunda $2{,}840$ adım, $\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$) eğitilmesi tanınabilir ve çeşitli karakter görüntüleri üretir:

<!--en:3169b1fd-->
- **Görsel inceleme:** Üretilen görüntüler beyaz arka plan üzerinde çeşitli silüetler ve renk paletleri sergiler, ancak yüksek frekanslı lekeli dokular görülür.

<!--en:d0193b27-->
- **Denge altı eleştirmen kaybı:** `loss_D` ($\sim 0.25\text{--}0.45$) rastgele tahmin düzeyi olan $2\log 2 \approx 1.39$ değerinin belirgin biçimde altında kalsa da yığın normalleştirme ve $\mathcal{N}(0, 0.02^2)$ ilklemesi mod çökmesini önler.

<!--en:ae811728-->
::: {.slide title="BatchNorm Neden Kaldırılır? R3GAN Minimalist Omurgası"}

<!--en:9ca574c2-->
[Sezgisel Kurallardan Cezalı Amaçlara]{.kicker}

<!--en:3f445209-->
- **$R_1 + R_2$ için BatchNorm neden kaldırılır?** Yığın normalleştirme bir mini yığındaki tüm örnekleri birbirine bağlar; bu da $R_1$ ve $R_2$ cezalarının hedef aldığı bağımsız örnek bazlı girdi gradyanlarını $\nabla_{x_i} D(x_i)$ geçersiz kılar.

<!--en:c1c99b0b-->
- **Minimalist normalleştirmesiz mimari (R3GAN'dan esinlenilmiş, Huang vd., 2024):**
  - **Çift doğrusal yeniden örnekleme + $3 \times 3$ evrişimler:** Dama tahtası izlerini önlemek için $4 \times 4$ devrik ve adım aralıklı evrişimlerin yerini alır.
  - **Normalleştirme katmanı ve çıktı $\tanh$ yok:** Hem $G$ ($2.8\text{M}$ parametre, öğrenilen $4 \times 4 \times 128$ sabit + izdüşümlü $z$ ile başlar) hem de $D$ ($1.6\text{M}$ parametre), $\mathrm{Var}(w) = \frac{2}{(1 + 0.2^2)\,n_{\mathrm{in}}}$ He giriş yelpazesi ilklemesiyle sızıntılı ReLU ($\text{slope} = 0.2$) kullanır.

<!--en:b461d260-->
::: {.slide title="Normalleştirmesiz Üreticinin Gerçekleştirimi" layout="tight"}

<!--en:ccb020e5-->
[Kod Mimarisi]{.kicker}

<!--en:49cc584e-->
- **4×4 kök + 4 çift doğrusal aşama:** Öğrenilen $4 \times 4 \times 128$ boyutlu sabit tensörü izdüşümlü gizil vektörle birleştirir ve çift doğrusal yeniden örnekleme + $3 \times 3$ evrişimler + sızıntılı ReLU ile yukarı örnekler:

<!--en:dc0074ae-->
::: {.slide title="Normalleştirmesiz Üreticinin Gerçekleştirimi (Kod)" layout="tight"}

<!--en:ccb020e5-2-->
[Kod Mimarisi]{.kicker}

<!--en:2940236e-->
::: {.slide title="Normalleştirmesiz Eleştirmenin Gerçekleştirimi" layout="tight"}

<!--en:ccb020e5-3-->
[Kod Mimarisi]{.kicker}

<!--en:66aaa1ab-->
- **Bağımsız yığın satırları:** BatchNorm olmaksızın dört aşamalı $3 \times 3$ evrişim, sızıntılı ReLU ve çift doğrusal aşağı örnekleme ile $G$ ağını $4 \times 4$ boyutlu $\phi(x)$ öznitelik haritasına kadar yansıtır:

<!--en:6259aa2e-->
::: {.slide title="Normalleştirmesiz Eleştirmenin Gerçekleştirimi (Kod)" layout="tight"}

<!--en:ccb020e5-4-->
[Kod Mimarisi]{.kicker}

<!--en:5fcdb130-->
::: {.slide title="Kontrollü Üç Kollu Amaç Ablasyonu"}

<!--en:0663da23-->
[Deneysel Tasarım]{.kicker}

<!--en:32e84cac-->
Normalleştirmesiz omurga, özdeş başlangıç ağırlıklarından (Adam $\beta_1 = 0$, $\beta_2 = 0.99$, $\text{lr} = 2 \times 10^{-4}$, yığın boyutu $64$, yatay çevirmeler, EMA yarı ömrü $500$ adım) her seferinde tek bir amaç bileşeni değiştirilerek üç kez eğitilir:

<!--en:8162d4c0-->
| Deney kolu | Eleştirmen kaybı $L(D)$ | Gradyan cezası $\frac{\gamma}{2}(R_1 + R_2)$ | Eğitim adımı | Sınanan hipotez |

<!--en:fa0fcd32-->
| **`NS`** | Klasik lojistik (`gan_loss_D`) | $\gamma = 0$ | $6{,}000$ | Yalın omurga BatchNorm veya ceza olmadan eğitilebilir mi? |

<!--en:fdf2ee61-->
| **`NS + R1 + R2`** | Klasik lojistik (`gan_loss_D`) | $\gamma = 10$ | $12{,}000$ | Sıfır merkezli $R_1 + R_2$ cezaları BatchNorm'un yerini alır mı? |

<!--en:35dbe314-->
| **`RpGAN + R1 + R2`** | Göreceli eşleştirme (`rpgan_loss_D`) | $\gamma = 10$ | $12{,}000$ | İkili sıralama cezalı klasik log-kaybını iyileştirir mi? |

<!--en:01dba6a4-->
::: {.slide title="Eleştirmen Dikliği, Çift Doğruluğu ve Sıralama Ağırlıkları" layout="tight"}

<!--en:2b547e79-->
[Eğitim Dinamiği İzleri]{.kicker}

<!--en:b0b9dd59-->
Her $250$ adımda bir $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$, ikili sıralama doğruluğu $\hat{P}(D(x) > D(x'))$ ve göreceli sıralama ağırlığı $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$ değerlerini kaydetmek cezasız çalıştırmanın neden çöktüğünü açıklar:

<!--en:dd7363ec-->
- **Eleştirmen dikliği ($\mathbb{E}_x\|\nabla_x D\|^2$, sol):** $R_1 + R_2$ olmadan eleştirmen gradyan normu $100\times$ daha yükseğe tırmanır (cezalı kollardaki $\sim 0.01$ karşısında $1\text{--}8$).

<!--en:273f7849-->
- **Doğruluk ve sıralama ağırlığı (orta ve sağ):** Üç eleştirmen de çiftlerin $> 90\%$ oranındaki kısmını doğru sıralar; yani sıralama doğruluğu tek başına çökme uyarısı vermez. Buna karşın cezasız eleştirmen $w_{\mathrm{Rp}}$ değerini $0.15$ altına iterken, cezalı eleştirmenler küçük bir logit farkını korur ($w_{\mathrm{Rp}} \in [0.25, 0.40]$, ortanca fark $\approx 0.7$).

<!--en:b8b95539-->
::: {.slide title="Görsel Karşılaştırma: Cezalar Çökmeyi Önler"}

<!--en:2112c738-->
[Üretilen Görüntü Izgaraları]{.kicker}

<!--en:21457778-->
Dört EMA üreticisinin aynı $64$ gizil vektör `z_show` üzerinde değerlendirilmesi:

<!--en:89c9a9fc-->
- BatchNorm veya $R_1 + R_2$ olmadan cezasız `NS` kolu tamamen tekdüze gri bir dokuya çökerken, cezalı her iki kol (`NS + R1 + R2` ve `RpGAN + R1 + R2`) temiz beyaz arka planlar üzerinde net ve çeşitli karakter silüetleri üretir.

<!--en:c6e73c89-->
::: {.slide title="Öznitelik Uzayında Değerlendirme: FID ve KID" layout="tight"}

<!--en:f0159241-->
[Nicel Kalite Ölçütleri]{.kicker}

<!--en:54199155-->
Üreticileri nicel olarak karşılaştırmak için gerçek ve üretilen görüntüleri önceden eğitilmiş bir öznitelik çıkarıcı $\phi(x) \in \mathbb{R}^d$ içinden geçirip öznitelik dağılımları arasındaki kapalı biçimli uzaklıkları hesaplarız:

<!--en:24f70f07-->
- **Fréchet Inception uzaklığı (FID; Heusel vd., 2017):** Gerçek ve üretilen özniteliklere $\mathcal{N}(\mu_p, \Sigma_p)$ ve $\mathcal{N}(\mu_q, \Sigma_q)$ Gauss dağılımlarını oturtur ve karesel $W_2$ uzaklığını hesaplar:
  $$\mathrm{FID} = \|\mu_p - \mu_q\|^2 + \operatorname{tr}\!\Big(\Sigma_p + \Sigma_q - 2\big(\Sigma_p^{1/2}\Sigma_q\Sigma_p^{1/2}\big)^{1/2}\Big)$$
  İlk iki momenti yakalar; pozitif $O(1/n)$ sonlu örneklem kovaryans yanlılığı gösterir.

<!--en:cd71c20c-->
- **Çekirdek Inception uzaklığı (KID; Bińkowski vd., 2018):** Kübik polinom çekirdeği $k(u, v) = (u^\top v / d + 1)^3$ kullanan yansız $\widehat{\mathrm{MMD}}^2$ tahminidir (3. momente kadar karşılaştırır; her örneklem boyutu $n$ için yansızdır).

<!--en:1b1c670f-->
::: {.slide title="Öznitelik Uzayında Değerlendirme: FID ve KID (Kod)" layout="tight"}

<!--en:f0159241-2-->
[Nicel Kalite Ölçütleri]{.kicker}

<!--en:787c5433-->
::: {.slide title="Aslına Uygunluk ve Kapsam: k-NN Kesinlik ve Duyarlılık" layout="tight"}

<!--en:20d5e8e3-->
[k-NN Destek Tahmini]{.kicker}

<!--en:bd718e29-->
FID veya KID gibi tek bir uzaklık **düşük örnek aslına uygunluğunu** (gerçekçi olmayan yapay izler) **düşük mod kapsamıyla** (mod düşmesi) birbirine karıştırır. Kynkäänniemi vd. (2019) bunları öznitelik uzayındaki $K$-en yakın komşu yuvarlarıyla ($K = 3$) ayırır:

<!--en:0b363998-->
- Her gerçek $\phi(x_i)$ özniteliğinin etrafında $K$. en yakın gerçek komşusuna ulaşan $B(\phi(x_i), r_i)$ Öklid yuvarı çizilir; üretilen öznitelikler arasında da $B(\phi(x'_j), r'_j)$ benzer biçimde tanımlanır:
  $$\mathrm{precision} = \frac{1}{n_q}\sum_{j=1}^{n_q}\mathbb{1}\!\left[\phi(x'_j) \in \bigcup_i B\big(\phi(x_i), r_i\big)\right]$$
  $$\mathrm{recall} = \frac{1}{n_p}\sum_{i=1}^{n_p}\mathbb{1}\!\left[\phi(x_i) \in \bigcup_j B\big(\phi(x'_j), r'_j\big)\right]$$

<!--en:9b53153e-->
- Bir üretici tek bir çıktıya çöktüğünde yarıçapları $r'_j \to 0$ olur ve **$\mathrm{recall} \to 0$** sonucunu doğurur.

<!--en:b718d984-->
::: {.slide title="Aslına Uygunluk ve Kapsam: k-NN Kesinlik ve Duyarlılık (Kod)" layout="tight"}

<!--en:20d5e8e3-2-->
[k-NN Destek Tahmini]{.kicker}

<!--en:e5215078-->
::: {.slide title="Çalıştırmaların Gerçeğe Karşı Gerçek Tabanına Göre Puanlanması" layout="tall-output"}

<!--en:8ac029fe-->
[4059 Görüntünün Puanlanması]{.kicker}

<!--en:5bed6823-->
3 bloklu CIFAR-10 sınıflandırıcısı `FeatureCNN` ağından alınan 128 boyutlu özniteliklerle ($64 \times 64$ görüntüler ortalama ortaklamayla $32 \times 32$ boyutuna indirilir), üretilen $n = 4{,}059$ örnek iki bağımsız gizil çekiliş üzerinden $4{,}059$ ayrılmış görüntüye karşı puanlanır:

<!--en:03af1577-->
- **1. Gerçeğe karşı gerçek tabanı:** Ayrık iki gerçek küme $\mathrm{FD} \approx 0.18$ (sonlu örneklem kovaryans yanlılığı), $\widehat{\mathrm{MMD}}^2 \approx 0.000$ ve $0.95$ kesinlik/duyarlılık puanı alır.

<!--en:b563e641-->
::: {.slide title="Çalıştırmaların Gerçeğe Karşı Gerçek Tabanına Göre Puanlanması (Devamı)"}

<!--en:8ac029fe-2-->
[4059 Görüntünün Puanlanması]{.kicker}

<!--en:335de6ba-->
- **2. Çökme ve cezalı kollar:** Cezasız `NS` kolu $\mathrm{recall} = 0.00$ ile $\mathrm{FD} \approx 64\text{--}72$ puanı alır; $R_1 + R_2$ eklemek FD değerini on kat düşürür ($\sim 3.5\text{--}5.5$), kesinliği $\sim 0.35\text{--}0.4$ ve duyarlılığı $\sim 0.4$ düzeyine geri getirir.

<!--en:2da0588a-->
- **3. Öznitelik ağı değişmezliği:** $32 \times 32$ `FeatureCNN` içine yapılan $2 \times 2$ ortaklama DCGAN'ın yüksek frekanslı lekelerini yumuşattığından, DCGAN $64 \times 64$ çözünürlükte daha lekeli görünmesine rağmen en düşük FD ($\sim 2.0$) değerine ulaşır.

<!--en:db5473ce-->
::: {.slide title="Gizil Uzay Aradeğerlemesi ve Piksel Çapraz Geçişleri"}

<!--en:76209c44-->
[Manifold Düzgünlüğünün Sınanması]{.kicker}

<!--en:59b3813b-->
`RpGAN + R1 + R2` modelinin ayrık şablonları ezberlemek yerine düzgün bir görüntü manifoldu öğrendiğini denetlemek için $64$ gizil kod çifti arasında $z_t = (1 - t)z_0 + t z_1$ ($t \in [0, 1]$) ile doğrusal aradeğerleme yapılır ve $G(z_t)$ çıktıları piksel bazlı $(1 - t)G(z_0) + t G(z_1)$ çapraz geçişleriyle karşılaştırılır:

<!--en:97326296-->
- **Manifold üzerindeki geçişler:** Ara gizil adımlar üreticinin tam 3-NN öznitelik kesinliğini ($\sim 0.35\text{--}0.38$) korur ve ayrık sıçramalar olmadan şekil ile renkte düzgün geçiş yapar.

<!--en:542afbe6-->
- **Manifold dışı çapraz geçişler:** Piksel bazlı karışımlar, öznitelik kesinliği yarıya düşen ($\sim 0.18\text{--}0.21$) hayaletli çift pozlamalar oluşturur.

<!--en:f14e1a83-->
::: {.slide title="Eleştirmen Aşırı Öğrenmesi ve Sızıntısız Veri Artırma"}

<!--en:3573544c-->
[Küçük Veride Genelleme Tuzağı]{.kicker}

<!--en:d16ea3fa-->
- **Küçük veri kümesinde aşırı öğrenme tehlikesi:** $R_1 + R_2$ altında eğitim–ayrılmış küme eleştirmen farkı $36{,}538$ görüntüde çok küçük kalır ($+0.02\text{--}0.05$), ancak daha küçük veri kümeleri eleştirmen ezberlemesini önlemek için veri artırma gerektirir.

<!--en:d5350e55-->
- **Yalnızca gerçek görüntüleri artırmak neden sızıntı yapar:** Rastgele bir $T_\rho$ çevirmesini yalnızca gerçek görüntülere uygulamak, $G$ ağını $T_\rho p$ dağılımıyla eşleşmeye eğitir (yalnızca sola bakan karakterlerin sağa bakan kopyalarını üretir).

<!--en:791eb4be-->
- **Sızıntısız veri artırma (ADA / DiffAugment):** Tersinir $T_\rho$ ($\rho \neq \frac{1}{2}$) dönüşümünü $D$ içinde **hem** gerçek hem de üretilen görüntülere uygulayarak $T_\rho q = T_\rho p \implies q = p$ sağlanır.

<!--en:1d3250fe-->
::: {.slide title="Kavram Kontrolü: Evrişimler, Ölçütler ve Çevirmeler"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:8bc0297f-->
Evrişimli GAN mimarileri ve değerlendirme ölçütleri hakkındaki anlayışınızı sınayın:

<!--en:9738d455-->
1. **$\gamma$ katsayısının çözünürlükle ölçeklenmesi:** $64 \times 64$ boyutlu bir $x$ görüntüsünün her pikseli $2 \times 2$ boyutlu bir bloğa kopyalanarak ($Ux$) $128 \times 128$ çözünürlüğe yukarı örneklensin ve $128 \times 128$ boyutlu bir $D'(Ux) = D(x)$ eleştirmeni her $2 \times 2$ bloğun ortalamasını geri alsın. $\|\nabla D'(Ux)\|^2$ değeri $\|\nabla D(x)\|^2$ ile nasıl karşılaştırılır ve cezayı değişmez tutmak için $\gamma'$ çözünürlük $r$ ile nasıl ölçeklenmelidir?

<!--en:1fc8339e-->
2. **Kesinlik ve duyarlılıktan hata kiplerini teşhis etme:** Üretici A $(\text{precision}, \text{recall}) = (0.78, 0.01)$ elde ederken, Üretici B $(\text{precision}, \text{recall}) = (0.12, 0.68)$ elde ediyor. Her bir üretici hangi hata kipini sergiler?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:b2c4dafe-->
1. $x$ görüntüsünün her pikseli $Ux$ içinde her biri $\frac{1}{4}$ ağırlıklı $4$ piksele bölündüğünden $\|\nabla D'(Ux)\|^2 = 4 \cdot \frac{1}{16}\|\nabla D(x)\|^2$ $= \mathbf{\frac{1}{4}\|\nabla D(x)\|^2}$ olur. Çözünürlük iki katına çıktığında cezayı değişmez tutmak için ceza ağırlığı dört katına çıkmalıdır: **$\gamma' = 4\gamma \propto r^2$**.

<!--en:8e071ade-->
2. **Üretici A** yüksek kesinliğe ama sıfıra yakın duyarlılığa sahiptir: **mod çökmesi** yaşar (yalnızca bir veya birkaç moddan gerçekçi örnekler üretir). **Üretici B** düşük kesinliğe ama yüksek duyarlılığa sahiptir: veri desteğini geniş biçimde kapsar ancak çok sayıda **düşük aslına uygunlukta / gürültülü aykırı görüntü** üretir.

<!--en:ffd482b1-->
::: {.slide title="Kavram Kontrolü: Evrişimler, Ölçütler ve Çevirmeler (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:1d3a1a7c-->
3. **Sızıntı yapan yatay çevirmeler:** Gerçek karakter görüntülerinin $\alpha$ kesrinin sağa bakan karşılığı olmadan sola baktığını, diğer tüm görüntülerin ise ayna simetrik olduğunu varsayın. Yalnızca gerçek eğitim görüntüleri $\frac{1}{2}$ olasılıkla çevrilirse, en uygun bir üreticiden alınan örneklerin hangi kesri sağa bakar?

<!--en:23db34b8-->
**Yanıt:**

<!--en:9731ed3c-->
3. Üretici, çevirme ile simetrikleştirilmiş $T_{1/2}p$ dağılımıyla eşleşir; burada asimetrik sola bakan $\alpha$ kütlesinin yarısı sağa döner, dolayısıyla üretilen örneklerin **$\alpha / 2$** kesri sağa bakar.

<!--en:4ae564a6-->
::: {.slide title="Özet: Evrişimli GAN'lar ve Görüntü Değerlendirme"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:c1d616dd-->
- **DCGAN sezgisel kurallarından R3GAN'a:** Çift doğrusal yeniden örnekleme + $3 \times 3$ evrişimler devrik evrişim dama tahtası izlerini ortadan kaldırırken, BatchNorm'un çıkarılması tam örnek bazlı $R_1 + R_2$ gradyan cezaları için yığın satırlarını bağımsız tutar.

<!--en:98821b57-->
- **EMA ağırlık ortalaması:** Dönel minimaks yörüngelerini yumuşatır ($\bar{\theta} \leftarrow \beta\bar{\theta} + (1-\beta)\theta$); BatchNorm bulunduğunda tamponları yeniden kalibre etmek için $100$ yeni `train()` geçişi gerektirir.

<!--en:abe10f69-->
- **Tamamlayıcı öznitelik ölçütleri:** **FID** ölçütünü $+O(1/n)$ gerçeğe karşı gerçek tabanına göre kalibre edin, sonlu $n$ değerlerinde yansız karşılaştırmalar için **KID** kullanın ve aslına uygunluğu mod kapsamından ayırmak için **$K$-NN kesinlik ile duyarlılık** değerlerini raporlayın.
