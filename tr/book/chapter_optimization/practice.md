<!--en:8e3f998d-->
# Uygulama

<!--en:060e9ca8-->
Şimdiye kadarki küçük deneylerimizde eğitim çalıştırma başına yalnızca birkaç saniye sürdüğünden öğrenme oranı ızgaralarını tarayabiliyor ve bir güncelleme ıraksadığında çalıştırmayı yineleyebiliyorduk. Üretim ölçeğindeki eğitim çalıştırmaları ise farklıdır: tek bir eğitim çalıştırması günler veya haftalar sürdüğünde ayarların çoğu önceden sabitlenmelidir, korumasız tek bir gradyan sıçraması saatlerce süren ilerlemeyi bozabilir ve son kayıt noktası son mini yığın çekilişinin şansına bağlı olmamalıdır.

<!--en:39b19ec8-->
Uç ölçekte bile (örneğin etkin gradyan kırpmaya karşın yaklaşık $20$ ani kayıp sıçraması yaşayan, $6{,}144$ TPU yongası üzerinde eğitilmiş $540$ milyar parametreli PaLM modelinde :cite:`chowdhery2022palm`), güvenilir eğitim üç operasyonel temel üzerine oturur:

<!--en:01e4dbf6-->
1. **Geçici kararsızlıklara karşı korumalar:** Küresel normlu **gradyan kırpma** (:numref:`sec_rnn-scratch`), kayıt noktasına geri sarma kurtarmasıyla eşleştirildiğinde SGD altında olağandışı adımları sınırlar ve AdamW'nin ikinci moment biriktiricisi $\mathbf{v}_t$ durumunu geçici gradyan sıçramalarından korur.

<!--en:9253ca9b-->
2. **Yineleme yumuşatma:** Model ağırlıklarının **üstel hareketli ortalamasını** (EMA) tutmak, öğrenme oranını tam olarak sıfıra indirmeye gerek kalmadan yüksek frekanslı gürültü küresi dalgalanmalarını ortadan kaldırır.

<!--en:c96c8651-->
3. **Kısa vekil çalıştırmalardan sistematik kalibrasyon:** Cihaz iş çıkarma hızından ve $b_{\text{noise}}$ ölçeğinden yığın boyutunu seçmek (:numref:`sec_batch_size`), sınanmış optimize edici varsayılanlarını benimsemek ve tam ısınma-azalma çizelgesini (:numref:`sec_scheduler`) başlatmadan önce kısa bir çalıştırmada (ufkun $10\%$ kadarı) tepe öğrenme oranını kalibre etmek.

<!--en:b4c5e360-->
Bu bölümde bu üç temelin her birini inceleyecek ve henüz ayarlanmamış $3.3$ milyon parametreli, $4$ bloklu bir `TinyLM` modeli için uçtan uca eksiksiz bir yapılandırmada bir araya getireceğiz.

<!--en:87bd8eb7-->
## Gradyan Kırpma ve Sıçrama Kurtarma

<!--en:36d967f9-->
Yinelemeli ağlar için :numref:`sec_rnn-scratch` içinde tanıtıldığı üzere küresel normlu **gradyan kırpma**, tüm parametreler boyunca uç uca eklenmiş gradyanı tek bir $\mathbf{g}$ vektörü olarak ele alır ve Öklid normu $\|\mathbf{g}\|_2$ bir $\theta$ eşiğini aştığında yeniden ölçekler:

<!--en:2fab7803-->
$\theta / \|\mathbf{g}\|_2$ ölçekleme çarpanı küresel olduğundan kırpma tüm katmanlar arasındaki göreli yönü korurken optimize ediciye giren gradyanın Öklid normunu $\theta$ ile sınırlar.

<!--en:349acad3-->
### Bir Koruyucu Olarak Kırpma ve Sürekli Bir Fren Olarak Kırpma

<!--en:dae9801e-->
:numref:`sec_adam` içinde `TinyLM` üzerindeki $0.9$ momentumlu SGD, $\eta = 1.0$ değerinde ilk $20$ adım içinde `inf` değerine ıraksamıştı. Peki $\eta = 1.0$ oranı tüm kayıp yüzeyi için mi fazla büyüktür, yoksa yalnızca yeni ilklenmiş ağırlıkların büyük gradyanlar ürettiği başlangıç geçiş adımlarında mı? Önce `WikiText103` akışını ($b = 64$, pencere uzunluğu $64$) yüklüyoruz:

<!--en:fee13756-->
Ardından `run(seed, lr, max_norm)` fonksiyonu `max_norm` değerinde kırpılan $0.9$ momentumlu SGD ile `TinyLM` modelini $2{,}000$ adım eğitir ve hem adım kayıplarını hem de kırpma öncesi gradyan normlarını döndürür:

<!--en:743056b6-->
Şimdi iki tohum boyunca $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$ seçeneklerini sınıyor; kaç adımın kırpmayı tetiklediğini ($\|\mathbf{g}_t\|_2 > \theta$), kırpmanın devreye girdiği son adımı ve ortanca gradyan normunu kaydediyoruz:

<!--en:4e44306d-->
$\eta = 1.0$ değerinde $\theta = 1.0$ eşikli kırpma yalnızca ilk birkaç düzine adımda (tamamı $50$. adımdan önce) devreye girer ve kalan $1{,}950$ adım boyunca (ortanca gradyan normunun $\sim 0.25$ olduğu bölgede) bir daha hiç tetiklenmeyerek çalıştırmayı `inf` çöküşünden kurtarıp $\sim 1.61\text{--}1.64$ nat düzeyine indirir. Burada kırpma bir **koruyucu** olarak işlev görür: erken geçiş patlamasını önlemek (ve ağır kuyruklu gradyan gürültüsünü yönetmek :cite:`Zhang.Karimireddy.Veit.ea.2020`) üzere adımların $<2\%$ kadarında müdahale eder. Buna karşılık $\eta = 3.0$ değerinde kırpma, gradyan normu sonlu kaldığı sürece her adımda devreye girer ve çalıştırma yine de eğitilemez (kayıp $100\text{--}200$ nat düzeyinde takılı kalır ya da `inf` değerine taşar): kırpma sürekli etkin bir **fren** haline geldiğinde $\eta$ öğrenme oranı basitçe fazla büyüktür :cite:`Godbole.Dahl.Gilmer.ea.2023`. Uygulamada $\theta$ değerini kararlı durum ortanca gradyan normunun kabaca $3\text{--}5\times$ üzerine (tipik olarak $\theta = 1.0$) ayarlayın ve kırpma oranını izleyin.

<!--en:261fb223-->
### AdamW Altında Kırpma ve Operasyonel Sıçrama Kurtarma

<!--en:b20c82c5-->
AdamW altında (:numref:`sec_adam`) tek bir olağandışı $g \gg \sqrt{v_{t-1}}$ gradyanı zaten en fazla $\eta(1-\beta_1)/\sqrt{1-\beta_2}$ ($\beta_2 = 0.999$ için $\approx 3.2\,\eta$ veya $\beta_2 = 0.95$ için $0.45\,\eta$) büyüklüğünde sınırlı bir adım üretir. Anlık adımı sınırlamak yerine **AdamW altında kırpma, ikinci moment durumu $\mathbf{v}_t$ tamponunu korur**: kırpılmamış $100\times$ büyüklüğündeki bir gradyan sıçraması $v_t$ içine olağan gradyan karesinin $(1-\beta_2) \times 10^4$ katını enjekte ederek $\sqrt{\hat{v}_t}$ paydasını şişirir ve izleyen $\sim 1/(1-\beta_2)$ adım boyunca ($\beta_2 = 0.999$ için $1{,}000$ adım; $\beta_2 = 0.95$ için $20$ adım) öğrenmeyi felç eder.

<!--en:a9c6171a-->
Gradyan kırpmaya (ve PaLM modelinin $10^{-4}\log^2(\sum_j e^{o_j})$ biçimindeki yardımcı $z$-kaybı gibi logit düzenlileştiricilerine; Alıştırma :exref:`ex_practice-logit-drift`) rağmen ani bir kayıp sıçraması yaşandığında standart operasyonel çözüm :cite:`chowdhery2022palm,zhang2022opt`, **sıçramadan $\sim 100$ adım önce kaydedilmiş bir kayıt noktasına geri sarmak ve tetikleyiciyi çevreleyen $200\text{--}500$ mini yığını atlamaktır**; bu da model ağırlıklarının, $(\mathbf{m}_t, \mathbf{v}_t)$ optimize edici momentlerinin, çizelgeleyici adım sayacının ve veri akışı imlecinin düzenli aralıklarla kaydedilmesini gerektirir.

<!--en:d7a7e8d2-->
## Ağırlık Ortalaması Alma (EMA)

<!--en:6ff92b20-->
Sabit veya sıfırdan farklı bir öğrenme oranında stokastik yinelemeler gürültü küresinin (:numref:`sec_sgd`) içinde optimumun çevresinde sürekli dalgalanır; burada $\lambda_{\text{curv}}$ eğrilikli bir modun özilinti süresi $\sim 1/(\eta\lambda_{\text{curv}})$ adımdır. Canlı $\mathbf{x}_t$ parametrelerinin $\alpha \in [0.99, 0.9999]$ sönüm katsayılı bir **üstel hareketli ortalamasını** $\bar{\mathbf{x}}_t$ tutmak :cite:`Polyak.Juditsky.1992`,

<!--en:c4f42261-->
canlı eğitim yörüngesini değiştirmeden değerlendirme anında gürültü küresi dalgalanmalarını sadeleştirmek üzere $1/(1-\alpha)$ adımlık geriye dönük bir pencere üzerinden ortalama alır.

<!--en:4696c73e-->
`FashionCNN` üzerinde $15$ dönem ($3{,}525$ adım) boyunca ağırlık EMA ($\alpha = 0.999$, pencere $1{,}000$ adım $\approx 4.2$ dönem, başlangıç gecikmesini önlemek üzere $5$. dönemden sonra başlatılır) kullanan ve kullanmayan sabit oranlı SGD'yi ($\eta = 0.3$) kosinüs öğrenme oranı azalmasıyla karşılaştırıyoruz. Önce `FashionMNIST` ($b = 256$) veri kümesini yüklüyor ve `test_acc` doğrulama doğruluğu yardımcısını tanımlıyoruz:

<!--en:6b98a3f9-->
Sonrasında `warmup_cosine` çizelge yardımcısını ve ağırlık EMA yapısını tanımlıyoruz:

<!--en:a5506f4b-->
PyTorch içindeki `torch.optim.swa_utils.AveragedModel` sınıfı EMA durumunu tuttuğundan burada yalnızca çizelgenin tanımlanması yeterlidir.

<!--en:1e8688a2-->
`ema_of_weights`, EMA durumunu optimize edici durumu içinde tutan bir optax dönüşümüdür; `averaged` ise modeli bu ağırlıklarla kopyalar.

<!--en:f6379990-->
`train_fashion` eğitim döngüsü `num_epochs=15` dönem boyunca `schedule(t)` altında yalın SGD çalıştırır ve her dönemin sonunda hem canlı ağırlıklar hem de (`start=5` döneminde başlatılan) EMA ağırlıkları için ayrılmış test doğruluğunu kaydeder:

<!--en:5b76685d-->
Hem sabit öğrenme oranı ($\eta = 0.3$) hem de kosinüs azalması ($\eta: 0.3 \to 0$) için iki tohum üzerinden `train_fashion` çalıştırıyor; son beş dönemdeki canlı doğruluk aralığını son EMA doğruluğuyla karşılaştırıyoruz:

<!--en:5d7c9265-->
İlk tohum için dönem dönem test doğruluğu yörüngelerini çizdirmek, sabit oranlı EMA ağırlıklarının canlı ağırlıklardaki gürültü küresi titreşimini nasıl ortadan kaldırdığını görselleştirir:

<!--en:abd3eb0a-->
Sabit bir öğrenme oranında canlı ağırlıklar son beş dönem boyunca birkaç yüzde puanlık bir test doğruluğu bandında (ve tek bir dönem kötü geçtiğinde ara sıra çok daha fazla) titreşirken EMA ağırlıkları bandın üst sınırı boyunca düzgün biçimde yükselerek yaklaşık $91\%$ düzeyine ulaşır ve öğrenme oranını hiç düşürmeden kosinüs azalmalı çalıştırmanın son doğruluğunu yakalar. Dolayısıyla bir WSD çizelgesinin sabit platosu sırasında ağırlık EMA, soğuma dalının ucuz bir yaklaşıklamasıdır (:numref:`subsec_scheduler-branching`): hiçbir ek adıma mal olmaz. Yine de tam bir ikame değildir. Dil modellerinde plato boyunca ortalama almak soğuma kazancının tamamını değil bir kısmını geri kazanır :cite:`Hagele.Bakouch.Kosson.ea.2024`.

<!--en:4458ad3a-->
## İşlenmiş Uçtan Uca Bir Yapılandırma

<!--en:a5efbb5a-->
Şimdi henüz ayarlanmamış $4$ bloklu, $256$ genişlikli, $4$ başlı bir `TinyLM` ($3.3$ milyon parametre) için $3{,}000$ adımlık bir eğitim çalıştırması yapılandırmak üzere bölümün tamamını bir araya getiriyoruz. :numref:`tab_practice_recipes` dört öncü ön eğitim çalıştırmasının yayımlanmış optimize edici yapılandırmalarını özetlerken :numref:`tab_practice_symptoms` eğitim kaydı belirtilerini çözümleriyle eşleştiren bir tanılama başvuru tablosu sunar.

<!--en:d46501c2-->
:Dört büyük dil modeli ön eğitim çalıştırması için yayımlanmış optimize edici yapılandırmaları.

<!--en:34906255-->
| Model | Optimize edici | $\beta_1, \beta_2$ | Tepe öğrenme oranı ve çizelge | Isınma | Kırpma $\theta$ | Ağırlık sönümü $\lambda$ | Yığın boyutu |

<!--en:f972e312-->
| Llama 3 (405B) :cite:`Grattafiori.Dubey.Jauhri.ea.2024` | AdamW | – | $8{\times}10^{-5}$, $8{\times}10^{-7}$ değerine kosinüs | 8k adım | – | – | 4M $\to$ 16M belirteç rampası |

<!--en:6db75bf6-->
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | AdamW | 0.9, 0.95 | $2.2{\times}10^{-4}$, $2.2{\times}10^{-5}$ değerine WSD kosinüs | 2k adım | 1.0 | 0.1 | 3072 $\to$ 15 360 dizi rampası |

<!--en:00aefb2f-->
| OLMo 2 7B :cite:`OLMo.2025` | AdamW | 0.9, 0.95 | $3{\times}10^{-4}$, $3{\times}10^{-5}$ değerine kosinüs | 2k adım | 1.0 | 0.1 (gömme hariç) | 1024 dizi |

<!--en:747ef2b9-->
| Kimi K2 :cite:`Kimi.Team.2025` | MuonClip | – | $2{\times}10^{-4}$, $2{\times}10^{-5}$ değerine WSD kosinüs | 500 adım | – | 0.1 | 67M belirteç |

<!--en:0d0dc48b-->
:Kaydedilen ölçütlerden (kayıp, kırpma öncesi gradyan normu, kırpma oranı ve göreli adım büyüklüğü $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$) optimizasyon arızalarını tanılamak.

<!--en:4e72506d-->
| Kaydedilen belirti | Tanı | Birincil çözüm |

<!--en:46cd5967-->
| Kayıp ilk birkaç adımda patlayan gradyan normlarıyla ıraksıyor | Adım büyüklüğü başlangıçtaki $2/L$ yerel keskinliğini aşıyor | Doğrusal ısınma veya küresel normlu kırpma ekleyin |

<!--en:8cb1edae-->
| Adam altında kayıp yüksekte takılıyor; ilk göreli ağırlık güncellemeleri $>10\%$ | Soğuk başlangıç adımı ilklemeyi bozuyor | Doğrusal ısınma ekleyin (adımların $1\%\text{--}5\%$ kadarı) |

<!--en:485f3061-->
| Isınma arkasında bile Adam altında kayıp yüksekte takılıyor | Tepe öğrenme oranı $\eta_0$ fazla büyük | $\eta_0$ oranını $2\text{--}3\times$ düşürün |

<!--en:9be8f6a7-->
| Kırpma eğitim boyunca adımların $>20\%\text{--}50\%$ kadarında ateşleniyor | Kırpma sürekli bir fren olarak çalışıyor | $\theta$ değerini ayarlamadan önce $\eta_0$ oranını düşürün |

<!--en:770325ae-->
| Kayıp yüksek adımlar arası varyansla erken düzleşiyor | Mevcut $\eta / b$ oranında durağan gürültü küresi | $\eta_t \to 0$ azaltımı yapın, ağırlık EMA değerlendirin veya $b$ artırın |

<!--en:0d0cd917-->
| Kayıp son adıma dek sabit eğimle düzgün biçimde iniyor | Birikimli $B_T$ yol bütçesi yetersiz | Tepe $\eta_0$ oranını veya toplam $T$ adımını artırın |

<!--en:e983568b-->
:numref:`tab_practice_recipes` içindeki değerleri izleyerek $3.3\text{M}$ parametreli `TinyLM` modelimizi şu ayarlarla yapılandırıyoruz:

<!--en:3669c16f-->
1. **Yığın boyutu:** $b = 256$ dizi (donanım iş çıkarma hızının doyuma ulaştığı ve ısınma sonrası $b_{\text{noise}} \sim 100\text{--}200$ gradyan gürültü ölçeğiyle karşılaştırılabilir nokta).

<!--en:7c87a104-->
2. **Optimize edici ve korumalar:** $(\beta_1, \beta_2) = (0.9, 0.95)$ ile AdamW, yalnızca iki boyutlu gizli matrislere uygulanan $\lambda = 0.1$ ayrıştırılmış ağırlık sönümü (:numref:`subsec_adamw-what-not-to-decay`), $\theta = 1.0$ değerinde küresel normlu gradyan kırpma ve kısa pencereli ağırlık EMA ($\alpha = 0.995$).

<!--en:c44b9075-->
3. **Tepe öğrenme oranı kalibrasyonu:** $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ boyunca yapılan $300$ adımlık ($10\%$ ufuklu) üç deneme çalıştırması $\eta_0 = 3 \times 10^{-3}$ değerini en uygun seçim olarak belirler (adımların $<5\%$ kadarı kırpılır ve $\theta = 1.0$ eşiğinin saf bir koruyucu olarak çalıştığı doğrulanır).

<!--en:7c368a3b-->
4. **Çizelge:** $60$ adımlık doğrusal ısınma ($T = 3{,}000$ bütçesinin $2\%$ kadarı) ve ardından sıfıra kosinüs azalması; bu çizelge doğrulama kaybını sabit oranlı temel modelin $0.05\text{--}0.06$ nat altına indirir ($<0.01$ nat tohum yayılımı).

<!--en:aa305fa2-->
Önce $4$ bloklu, $256$ genişlikli, $4$ başlı `TinyLM` örneğini oluşturmak için `tiny_lm(seed)` fonksiyonunu ve gürültü ölçeği tahmini amacıyla rastgele eğitim pencereleri çekmek için `sample_lm(b)` fonksiyonunu tanımlıyoruz:

<!--en:46534a27-->
`train(seed, schedule, num_steps)` düzeneği AdamW optimize edicisini $(\beta_1, \beta_2) = (0.9, 0.95)$ ve gömme dışı iki boyutlu matrislerle sınırlı $0.1$ ağırlık sönümüyle yapılandırır, küresel normlu kırpma (`max_norm=1.0`) ve ağırlık EMA (`alpha=0.995`) içine sarar ve kayıpları, canlı modeli, EMA modelini ve kırpma oranını döndürür:

<!--en:1ed556d6-->
$b = 256$ değerinde ilkleme anında `d2l.noise_scale` ölçümü yapıyor, tepe öğrenme oranı `peak` değerini seçmek üzere $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ boyunca $300$ adımlık ($10\%$ ufuklu) üç vekil deneme çalıştırıyor ve $300$ adım sonra `noise_scale` ölçeğini yeniden tahmin ediyoruz:

<!--en:b2f61dd7-->
Son olarak yapılandırdığımız çizelgeyi (`warmup_cosine(peak, 60, 3000)`) ve ağırlık EMA çıktısını `peak` değerindeki sabit oranlı temel modelle karşılaştırarak iki tohum boyunca tam $3{,}000$ adımlık çalıştırmayı yürütüyoruz:

<!--en:30ac03ff-->
## Özet

<!--en:9fcc0871-->
**Küresel normlu gradyan kırpma** ($\mathbf{g} \leftarrow \min(1, \theta/\|\mathbf{g}\|_2)\mathbf{g}$), erken veya olağandışı adımların küçük bir kesrinde ($<5\%$) ateşlendiğinde bir **koruyucu** olarak işlev görerek SGD altında başlangıç patlamasını önler ve AdamW'nin ikinci moment tamponu $\mathbf{v}_t$ durumunu gradyan sıçramalarından korur; buna karşılık aralıksız ateşlenmesi $\eta$ oranının fazla büyük olduğuna ve kırpmanın bir **frene** dönüştüğüne işaret eder. Model ağırlıklarının **üstel hareketli ortalaması** ($\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$) canlı yörüngeyi değiştirmeden durağan gürültü küresi dalgalanmalarını yumuşatır ve sabit oranlı çalıştırmalarda tam kosinüs azalmasının doğruluğunu yakalar. Güvenilir büyük ölçekli eğitim; $b_{\text{noise}}$ yakınında konumlandırılmış donanımı doyuran yığın boyutlarını, $(\beta_1, \beta_2) = (0.9, 0.95)$ ve yalnızca iki boyutlu ağırlık matrisleriyle sınırlı $\lambda = 0.1$ ayrıştırılmış ağırlık sönümlü AdamW'yi, $\theta = 1.0$ küresel normlu kırpmayı, kısa ufuklu tepe öğrenme oranı kalibrasyonunu ve doğrusal ısınmayı izleyen kosinüs veya WSD soğumasını bir araya getirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:235de320-->
1. [code] **Kırpma rejimleri: koruyucu ve fren.** `TinyLM` üzerinde `run` ile $\eta = 1.0$ değerinde $\theta \in \{0.01, 0.1, 0.5, 1.0, 4.0, \infty\}$ aralığını tarayın, son kaybı ve kırpma oranını kaydedin ve kırpmayı $20$ adımlık veya $100$ adımlık doğrusal ısınmayla değiştirmeye karşı kıyaslayın.
   :exlabel:`ex_practice-clipping-regimes`

<!--en:49367563-->
1. **Softmax logit sürüklenmesi ve PaLM modelinin $z$-kaybı.** $\mathbf{o} \in \mathbb{R}^V$ çıktı logitleri ve $Z = \sum_{j=1}^V e^{o_j}$ bölüşüm fonksiyonu için çapraz entropi gradyanının sıfır toplamlı olduğunu ($\mathbf{1}^\top \nabla_{\mathbf{o}}\ell_{\text{CE}} = 0$), buna karşılık $10^{-4}\log^2 Z$ yardımcı cezasını eklemenin :cite:`chowdhery2022palm`, $\mathbf{p} = \operatorname{softmax}(\mathbf{o})$ olasılıklarının tekdüze kayma değişmezliğini bozmadan $\log Z$ değerini $0$ yönüne çeken $2 \times 10^{-4}(\log Z)\,\mathbf{p}$ geri çağırıcı gradyanını getirdiğini gösterin.
   :exlabel:`ex_practice-logit-drift`

<!--en:d24be433-->
1. [code] **Ağırlık EMA penceresi ve başlangıç zamanı.** Sabit $\eta = 0.3$ oranında `train_fashion` üzerinde $\alpha \in \{0.9, 0.99, 0.999, 0.9999\}$ EMA sönümünü ve `start` $\in \{0, 5, 10\}$ başlangıç dönemini tarayın; doğruluk yörüngelerini dönem cinsinden $1/(1-\alpha)$ etkin penceresiyle ilişkilendirin.
   :exlabel:`ex_practice-averaging-window`

<!--en:c5909aa5-->
1. [code] **İşlenmiş yapılandırmanın bileşen analizi.** ● `train` içindeki $4$ bloklu ve $256$ genişlikli `TinyLM` üzerinde şunları sınayan iki tohumlu çıkarma deneyleri çalıştırın: (a) WSD geç doğrusal azalma ile kosinüs azalması, (b) ısınmayı kaldırmak veya gradyan kırpmayı kaldırmak, (c) tepe oranı $10^{-3}$ veya $10^{-2}$ değerine kaydırmak ve (d) sabit oranlı temel modelin ağırlık EMA çıktısını $\alpha \in \{0.995, 0.999\}$ değerlerinde değerlendirmek.
   :exlabel:`ex_practice-worked-configuration`

<!--en:aafc6861-->
[Tartışmalar](https://d2l.discourse.group/t/36767)

<!--en:3d62da30-->
Uygulamalı optimizasyon tanılaması ve tarifler<br>**küresel normlu gradyan kırpma · koruyucu ve fren ayrımı · AdamW sıçrama kurtarma · ağırlık EMA · uçtan uca yapılandırma**

<!--en:3fe1acab-->
::: {.slide title="Üretim Ölçeğinde Bir Ön Eğitim Çalıştırmasının Üç Temeli"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:81ff8147-->
- **1. Geçici kararsızlıklara karşı korumalar:** Küresel normlu kırpma ($\theta = 1.0$), $\beta_2 = 0.95$ ve kayıt noktasına geri sarmayla birlikte SGD altında erken yüksek eğrilik patlamalarını önler ve AdamW'nin ikinci momenti $\mathbf{v}_t$ tamponunu sıçramalardan korur.

<!--en:ce8b0df6-->
- **2. Yineleme yumuşatma (ağırlık EMA):** Canlı ağırlıkların üstel ortalamasını almak $\eta_t \to 0$ azaltımına gerek kalmadan geç aşama gürültü küresi titreşimini sadeleştirir.

<!--en:01eae6e3-->
- **3. Kısa ufuklu vekil kalibrasyon:** Tam çalıştırmayı başlatmadan önce adımların $10\%$ dilimi üzerinde ($3{,}000$ adımın $300$ adımı) $\eta_0$ tepe oranını ve $b_{\text{noise}}$ ölçeğini kalibre edin.

<!--en:c92723d8-->
::: {.slide title="Küresel Normlu Gradyan Kırpma: Yön Koruyan Sınır"}

<!--en:8f9cfca1-->
[Kırpma Mekanizması]{.kicker}

<!--en:096e6590-->
Küresel normlu gradyan kırpma, tüm parametreler boyunca uç uca eklenmiş gradyanı tek bir $\mathbf{g} \in \mathbb{R}^d$ vektörü olarak ele alır ve $\|\mathbf{g}\|_2$ Öklid normu bir $\theta > 0$ eşiğini aştığında yeniden ölçekler:

<!--en:48e67730-->
- **Katmanlar arası göreli büyüklükleri korur:** Eleman bazlı kırpmanın (her katmanın yönünü bir işaret vektörüne bozan) aksine küresel normlu kırpma her parametrenin gradyanını aynı $\theta / \|\mathbf{g}\|_2 < 1$ skaleriyle çarpar.

<!--en:f618c7fc-->
- **SGD adım uzunluğunu sınırlar:** Yalın SGD altında hiçbir parametre güncellemesi $\eta\theta$ Öklid uzunluğunu aşamaz.

<!--en:f72a19f7-->
::: {.slide title="η = 1.0 Değerinde SGD Iraksaması İçin İki Hipotezin Sınanması"}

<!--en:4bc3ab9a-->
[Koruyucu ve Fren Deneyi]{.kicker}

<!--en:be0ef14f-->
- `TinyLM` üzerindeki momentumlu SGD ($\beta = 0.9$) neden $\eta = 0.3$ oranında eğitildiği halde $\eta = 1.0$ oranında $20$ adım içinde ıraksadı?

<!--en:87fb9e83-->
- **Hipotez A: geçici başlangıç keskinliği:** $\eta = 1.0$ yalnızca açılış adımlarında fazla büyüktür; $\theta = 1.0$ değerinde kırpma **ilk birkaç düzine adımda** devreye girer, sonra susar (**koruyucu**).

<!--en:62dc0546-->
- **Hipotez B: küresel olarak aşırı öğrenme oranı:** $\eta$ her yerde $2/L$ sınırını aşar; kırpma **hemen her adımda** devreye girer ($>50\text{--}100\%$, **sürekli fren**).

<!--en:ec703f37-->
::: {.slide title="Kırpma Adımların <%2 Kadarında Devreye Girer ve η = 1.0 Oranını Kurtarır"}

<!--en:10b5deac-->
[TinyLM Üzerinde Deneysel Kırpma Tanılaması]{.kicker}

<!--en:3a478c34-->
- İki tohum boyunca $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$ üzerinde $2{,}000$ adım çalıştırmak $\eta = 1.0$ değerinde **Hipotez A** seçeneğini doğrular:
  - **$\eta = 1.0, \theta = \infty$ ayarında:** $20$ adım içinde `inf` değerine ıraksar.
  - **$\eta = 1.0, \theta = 1.0$ ayarında:** Kırpma yalnızca **$14\text{--}17$ adımda (tamamı $30$. adımdan önce)** devreye girer, kalan $1{,}970$ adımda (ortanca $\|\mathbf{g}_t\|_2 \approx 0.25$) bir daha hiç ateşlenmez ve **$1.61\text{--}1.63$ nat** düzeyine ulaşır (kırpmasız $\eta = 0.3$ çalıştırmasını geçer).
  - **$\eta = 3.0, \theta = 1.0$ ayarında:** Taşana veya $100$ natın üzerinde takılı kalana dek **her bir adımda** devreye girer.

<!--en:302a8528-->
::: {.slide title="Eğitim Kayıtlarında Koruyucu ile Freni Ayırt Etme"}

<!--en:9d552a1e-->
[θ Kırpma Eşiğini Belirleme]{.kicker}

<!--en:9e916c15-->
- **Sağlıklı koruyucu ($\eta = 1.0, \theta = 1.0$):**
  - **Adımların $<2\%\text{--}5\%$ kadarında** (açılış geçişinde veya nadir sıçramalarda) devreye girer; kararlı durum ortancası $\|\mathbf{g}_t\|_2 \approx 0.25 \approx \theta/4$ olur.

<!--en:65914da3-->
- **Sürekli fren ($\eta = 3.0, \theta = 1.0$):**
  - **Adımların $>50\%\text{--}100\%$ kadarında** devreye girerek optimize ediciyi sabit adımlı normalleştirilmiş inişe dönüştürür.

<!--en:bcd57174-->
- **Mühendislik kuralı:** Kırpma adımların $>20\%\text{--}50\%$ kadarında devreye girdiğinde $\theta$ değerini ayarlamadan önce **$\eta$ öğrenme oranını düşürün**.

<!--en:ea97656f-->
::: {.slide title="AdamW Altında Kırpma Neden v_t İkinci Momentini Korur?"}

<!--en:6f43d5c0-->
[AdamW Sıçrama Dinamiği]{.kicker}

<!--en:75cdb908-->
- **Anlık adım zaten sınırlıdır:** AdamW içinde bir $g_t \gg \sqrt{v_{t-1}}$ sıçraması hem $\mathbf{m}_t$ hem de $\sqrt{\mathbf{v}_t}$ içinde görünerek adımı $|\Delta x_t| \approx \eta\frac{1-\beta_1}{\sqrt{1-\beta_2}} \le 3.16\eta$ ile sınırlar.

<!--en:8b30696d-->
- **Kırpma $\mathbf{v}_t$ payda durumunu korur:**
  - Kırpılmamış $100\times$ büyüklüğündeki bir sıçrama $v_t$ içine $(1-\beta_2)10^4$ enjekte eder: $\beta_2 = 0.999$ değerinde $v_t$ $11\times$ sıçrar ve sonraki etkin öğrenme oranlarını **$2{,}300$ adım boyunca** $30\%$ düzeyine küçültür.
  - Ortanca normun $\theta = 4\times$ katında kırpmak enjeksiyonu $2\%$ altında tutar ve **$\beta_2 = 0.95$** toparlanma süresini $20\times$ kısaltır ($\sim 120$ adım).

<!--en:a3db385c-->
::: {.slide title="Operasyonel Sıçrama Kurtarma ve Softmax z-Kaybı"}

<!--en:661cfd78-->
[Çalıştırma Ortası Kararsızlıklarını Atlatma]{.kicker}

<!--en:d77d8557-->
- **Çalıştırma ortası sıçramaları neden olur (PaLM, Chowdhery vd., 2022):** Sınırda bir parametre durumunun olağandışı bir veri yığınıyla çakışması sonucunda tetiklenir.

<!--en:837bfb9f-->
- **Operasyonel kurtarma protokolü:**
  1. Sıçramadan $\sim 100$ adım önceki bir kayıt noktasına **geri sarın** (ağırlıkları, $\mathbf{m}_t, \mathbf{v}_t$ durumunu ve $t$ adımını geri yükleyerek).
  2. Sıçramayı çevreleyen $200\text{--}500$ mini yığını **atlayın**.

<!--en:d11d8b7f-->
- **Softmax $z$-kaybı ($10^{-4}\log^2 Z$):** $\mathbf{p}$ dağılımını değiştirmeden $2{\times}10^{-4}(\log Z)\mathbf{p}$ geri çağırıcı gradyanıyla $\log Z \to 0$ çekişi sağlar.

<!--en:1fbb1496-->
::: {.slide title="Ağırlık Ortalaması Alma (EMA): Gürültü Küresini Yumuşatma"}

<!--en:adb5b7fb-->
[Polyak–Ruppert Yineleme Ortalaması]{.kicker}

<!--en:676ebd52-->
- Sıfırdan farklı herhangi bir $\eta$ öğrenme oranında canlı $\mathbf{x}_t$ ağırlıkları durağan gürültü küresinden (§{sec_sgd}) çekilmiş tek bir rastgele örneği temsil eder.

<!--en:044b8a13-->
- Canlı parametrelerin $\alpha \in [0.99, 0.9999]$ sönümlü bir **üstel hareketli ortalamasını** (EMA) $\bar{\mathbf{x}}_t$ tutmak (Polyak ve Juditsky, 1992):
  $$\bar{\mathbf{x}}_t = \alpha\,\bar{\mathbf{x}}_{t-1} + (1 - \alpha)\,\mathbf{x}_t$$
  canlı eğitim yörüngesini değiştirmeden **$\tau_{\text{EMA}} = \frac{1}{1 - \alpha}$ adımlık** geriye dönük bir pencere üzerinden ortalama alır.

<!--en:405079fa-->
- **$\alpha$ ve başlangıç adımını seçmek:** $\tau_{\text{EMA}}$, $\frac{1}{\eta\lambda_{\text{curv}}}$ gürültü küresi özilinti süresini aşmalıdır (örneğin $\alpha = 0.999 \implies 1{,}000$ adım) ve erken yüksek kayıplı ağırlıkların ortalamayı geride bırakmaması için ortalama alma başlangıçtaki hızlı iniş aşamasından sonra başlamalıdır.

<!--en:6c9f392d-->
::: {.slide title="FashionCNN Üzerinde Sabit Oranlı Ağırlık EMA ve Canlı Ağırlıklar"}

<!--en:5d926074-->
[Dönemler Arası Titreşimi Ortadan Kaldırma]{.kicker}

<!--en:683d83ae-->
- Sabit $\eta = 0.3$ öğrenme oranında yalın SGD ile `FashionCNN` modelinin $15$ dönem ($235$ adım/dönem $= 3{,}525$ adım) eğitilmesi:
  - **Canlı ağırlıklar (mavi eğri):** Gürültü küresinin içinde zıplar; son beş dönem boyunca $\approx 91\%$ altında **birkaç yüzde puanlık bir test doğruluğu bandında** titreşir ve ara sıra tek dönemlik daha derin düşüşler yaşar.
  - **Ağırlık EMA ($\alpha = 0.999$, 5. dönemde başlatılan, turuncu eğri):** Bandın üst sınırı boyunca düzgün biçimde yükselerek **yaklaşık $91\%$ test doğruluğuna** ulaşır ve tam kosinüs azalmalı yörüngeyle (yeşil eğri) eşleşir.

<!--en:542af48b-->
::: {.slide title="Ağırlık EMA η Oranını Düşürmeden Kosinüs Azalmasını Yakalar"}

<!--en:dea8463b-->
[İki Tohumlu Nicel Karşılaştırma]{.kicker}

<!--en:66fec9d0-->
- `FashionCNN` üzerinde iki tohum boyunca sabit oranlı SGD ($\eta = 0.3$) ile kosinüs azalmasının ($\eta: 0.3 \to 0$) karşılaştırılması:
  - **Sabit öğrenme oranında:** EMA, gürültülü canlı kayıt noktasına göre son test doğruluğunu yaklaşık $0.5\text{--}2$ yüzde puanı iyileştirerek tam bir kosinüs azalmasının **$\approx 91\%$** doğruluğunu yakalar.
  - **Sıfıra kosinüs azalmasından sonra:** Canlı ağırlıklar zaten gürültü küresinin merkezine yerleşmiştir ($\eta_T = 0$); bu nedenle tam azalmış bir çalıştırmanın üzerine EMA almak ek kazanç sağlamaz (veya bir puanın birkaç onda biri kadar geride kalır).

<!--en:7d3a7ff8-->
- **Ağırlık EMA ne zaman kullanılmalı:** Sabit oranlı / WSD platolu eğitim sırasında bir soğuma dalı beklemeden herhangi bir adımda kullanılabilir bir model elde etmek için (dil modellerinde soğuma kazancının tamamını değil bir kısmını geri kazanır; Hägele vd., 2024).

<!--en:a081d708-->
::: {.slide title="Yayımlanmış Öncü Ön Eğitim Tarifleri: Ortak Noktalar"}

<!--en:e4fdd2d1-->
[Endüstri Referans Yapılandırmaları]{.kicker}

<!--en:0b1217c4-->
- **DeepSeek-V3 671B, OLMo 2 7B ve Kimi K2 1T değer yayımladıkları her noktada uzlaşır (Llama 3 (405B) $\beta$, $\theta$ veya $\lambda$ bildirmez):**
  - **Momentler:** Hızlı sıçrama toparlanması için $(\beta_1, \beta_2) = (0.9, 0.95)$.
  - **Ayrıştırılmış ağırlık sönümü:** Yalnızca 2B matrislerde $\lambda = 0.1$ (ek girdiler ve 1B normlar muaf; OLMo 2 gömmeleri de muaf tutar).
  - **Küresel normlu kırpma:** $\theta = 1.0$.
  - **Çizelge ve yığın politikası:** Çok milyon belirteçli yığın rampalarıyla eşleştirilmiş $500\text{--}8{,}000$ ısınma adımı + $0.01\text{--}0.1\eta_0$ düzeyine kosinüs veya WSD soğuması.

<!--en:50f2ec01-->
::: {.slide title="Tanılama Kılavuzu: Kayıtlardaki Hata İmzalarını Okuma"}

<!--en:4046c42d-->
[Telemetriden Eyleme]{.kicker}

<!--en:40ae6857-->
- **Her zaman 4 eğri kaydedin:** Kayıp, kırpma öncesi $\|\mathbf{g}_t\|_2$, kırpma göstergesi ($\|\mathbf{g}_t\|_2 > \theta$) ve göreli adım $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$:
  - **1–20. adımlarda patlama / 1. adım sıçraması $>10\%$:** Doğrusal ısınma ($1\text{--}5\%$) ve kırpma ($\theta = 1.0$) ekleyin.
  - **Isınma arkasında yüksekte takılma veya $>20\%$ kırpma:** Tepe $\eta_0$ fazla yüksektir $\to$ **$\eta_0$ oranını $2\text{--}3\times$ düşürün**.
  - **Yüksek titreşimli plato:** $\eta_t \to 0$ azaltımı yapın, ağırlık EMA kullanın veya $b$ değerini artırın.
  - **Adım $T$ noktasında sabit eğim:** Yetersiz yol bütçesi $B_T \to$ $\eta_0$ oranını yükseltin veya $T$ süresini uzatın.

<!--en:6ccd0c1c-->
::: {.slide title="Örnek İnceleme: 3.3M Parametreli Bir TinyLM Yapılandırma"}

<!--en:a43d38d8-->
[10 Bölümün Tamamını Bir Araya Getirme]{.kicker}

<!--en:abde942d-->
Tam $3{,}000$ adımlık çalıştırmayı bir ızgara boyunca yinelemeden yeni bir $4$ bloklu, $256$ genişlikli, $4$ başlı `TinyLM` ($3.3\text{M}$ parametre, $2$ bloklu modelimizden $7\times$ daha büyük) için $3{,}000$ adımlık bir eğitim çalıştırması yapılandırıyoruz:

<!--en:b9b8eaca-->
1. **Yığın boyutu ($b = 256$ dizi):** GPU iş çıkarma hızının doyduğu ve ısınma sonrası $b_{\text{noise}} \sim 100$ ölçeğiyle karşılaştırılabilir noktada seçilir.

<!--en:3d6fc6b5-->
2. **Optimize edici ve korumalar:** $(\beta_1, \beta_2) = (0.9, 0.95)$ ile AdamW, yalnızca 2B matrislerde $\lambda = 0.1$ ayrıştırılmış ağırlık sönümü, $\theta = 1.0$ küresel normlu kırpma ve ağırlık EMA ($\alpha = 0.995$).

<!--en:a90f6af5-->
3. **Kısa ufuklu tepe öğrenme oranı kalibrasyonu ($10\%$ bütçe):** $300$ adım boyunca $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}\}$ aralığını tarayın.

<!--en:39bc6a07-->
4. **Çizelge:** $60$ adımlık doğrusal ısınma ($2\%$) + sıfıra kosinüs azalması.

<!--en:2c5be643-->
::: {.slide title="Tepe Öğrenme Oranı ve Gürültü Ölçeğinin 300 Adımlık Vekil Kalibrasyonu"}

<!--en:d3df39b0-->
[%10 Ufuklu Kalibrasyon]{.kicker}

<!--en:e567b1b3-->
- $3{,}000$ adımlık çalıştırmayı başlatmadan önce $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}\}$ boyunca $300$ adımlık üç deneme çalıştırması (toplam $900$ adım, tek bir tam çalıştırmanın $30\%$ kadarı) yürütüyoruz:
  - **$\eta = 10^{-3}$:** Yavaş ($\approx 1.88$ nat, $2\text{--}3\%$ kırpılan adım).
  - **$\eta = 3 \times 10^{-3}$:** **En uygun ($\approx 1.75$ nat, adımların $3\%$ kadarı kırpılır, sağlıklı bir koruyucu)**.
  - **$\eta = 10^{-2}$:** $\approx 2.5$ nat dolayında takılı kalır ($6\%$ kırpılan adım).

<!--en:f770ecc5-->
- **Gürültü ölçeği denetimi:** $b_{\text{noise}}$ değeri 0. adımda $\approx 2$ diziden 300. adımda $\sim 150$ diziye büyüyerek $b = 256$ seçiminin kritik yığın boyutu dirseğinin yakınında oturduğunu doğrular.

<!--en:f849cf79-->
::: {.slide title="Tohumlar Boyunca Tam 3000 Adımlık Doğrulama"}

<!--en:08781ffc-->
[Yapılandırılmış Tarif ve Sabit Oranlı Temel Model]{.kicker}

<!--en:f17a0e1d-->
- Kalibre edilmiş $\eta_0 = 3 \times 10^{-3}$ tepe oranında tam $3{,}000$ adımlık ısınma + kosinüs çizelgesinin iki bağımsız tohum boyunca çalıştırılması:
  - **Yapılandırılmış tarif:** **$\approx 1.25$ doğrulama natına** ulaşarak sabit oranlı temel modeli ($\approx 1.30$) **$0.05\text{--}0.06$ nat** geride bırakır ($<0.01$ natlık tohumlar arası yayılımın birkaç katı).
  - **Koruyucu doğrulaması:** Kırpma **adımların yalnızca $0.5\text{--}0.6\%$ kadarında** ($3{,}000$ adımın $\sim 15\text{--}18$ adımında) devreye girer.
  - **Azalma sonrası EMA:** Kosinüs azalması zaten $\eta_T \to 0$ indirimini yaptığından canlı ağırlıklarla $0.001$ nat hata payı içinde eşleşir.

<!--en:17efe40a-->
::: {.slide title="Kavram Kontrolü: Kırpma, Sıçrama Kurtarma ve Ağırlık EMA"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:a2e0fcc8-->
Her uygulamalı eğitim senaryosunu tanılayın ve çözün:

<!--en:16a1e25d-->
1. **Takılı kalmış bir AdamW çalıştırmasını tanılamak:** $3.3\text{M}$ parametreli `TinyLM` üzerinde $\theta = 1.0$ kırpmayla $\eta = 10^{-2}$ oranında kayıp $2.5$ nat dolayında takılı kalıyor ve kırpma, daha küçük oranlara kıyasla iki kat sık olmak üzere adımların $6\%$ kadarında ateşleniyor. Bir meslektaşınız adımları kısaltmak için kırpma eşiğini $\theta = 0.2$ değerine düşürmeyi öneriyor. Bu öneri takılmayı çözer mi?

<!--en:83fc1f30-->
2. **AdamW ikinci moment toparlanma süresi:** Olağan büyüklüğün $100\times$ katındaki kırpılmamış bir gradyan sıçramasının AdamW'ye çarptığını ve $v_t$ değerini $1 + (1-\beta_2)10^4$ ile çarptığını varsayın. $\beta_2 = 0.999$ ve $\beta_2 = 0.95$ altında $v_t$ içindeki bu aşırı katkının $e^{-3} \approx 5\%$ düzeyine sönümlenmesi kaç adım sürer?

<!--en:19c807f0-->
3. **Ağırlık EMA ne zaman sıfır ek kazanç sağlar?** Son $3{,}000$ adımlık doğrulama tablomuzda yapılandırılmış çalıştırmanın canlı ağırlıkları ile ağırlık EMA modeli neden $0.001$ nat içinde aynı doğrulama kaybına ulaştı?

<!--en:71dd5bec-->
::: {.slide title="Kavram Kontrolü: Kırpma, Sıçrama Kurtarma ve Ağırlık EMA (Yanıtlar)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:54002266-->
1. **Hayır.** AdamW $\hat{\mathbf{m}}_t$ değerini $\sqrt{\hat{\mathbf{v}}_t}$ değerine böldüğünden $\mathbf{g}_t$ gradyanını daha sıkı bir $\theta = 0.2$ küresel kırpma eşiğiyle yeniden ölçeklemek hem payı hem paydayı aynı çarpanla ölçekler ve kararlı durumdaki $\approx \eta$ koordinat adım uzunluğunu değiştirmeden bırakır. Yapmanız gereken **$\eta$ öğrenme oranını düşürmektir** (örneğin $3 \times 10^{-3}$ düzeyine).

<!--en:983b6fdf-->
2. $e^{-3}$ oranında sönümlenme $3\,\tau_2 = \frac{3}{1 - \beta_2}$ adım sürer: **$\beta_2 = 0.999$ değerinde $3{,}000$ adım** sürerken **$\beta_2 = 0.95$ değerinde yalnızca $60$ adım** sürer ($50\times$ daha hızlı toparlanma).

<!--en:4be3e303-->
3. Yapılandırılmış çalıştırma **$\eta_T = 0$ değerine inen kosinüs azalmasıyla** sona erdiğinden son adımlarda gürültü küresi zaten sıfıra büzülmüştür; ağırlık EMA asıl **soğutulmamış sabit oranlı veya WSD platolu kayıt noktalarını** değerlendirirken fark yaratır.

<!--en:61e3245e-->
::: {.slide title="Özet: Uygulamalı Optimizasyon Tanılaması ve Tarifler"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:7918086e-->
| Operasyonel temel | Matematiksel kural / mekanizma | Sağlıklı telemetri hedefi | Üretimdeki rolü |

<!--en:b68fc8b2-->
| **Küresel normlu kırpma** | $\mathbf{g} \leftarrow \min\!\left(1, \frac{\theta}{\|\mathbf{g}\|_2}\right)\mathbf{g}$ ($\theta = 1.0$) | Adımların $<2\%\text{--}5\%$ kadarında ateşlenir (koruyucu görevi); $>20\%$ ise $\eta$ düşürün | Erken SGD adımlarını sınırlar; AdamW içinde $\mathbf{v}_t$ durumunu sıçramalardan korur |

<!--en:671d0021-->
| **$\beta_2 = 0.95$ ve geri sarma** | $\tau_2 = \frac{1}{1-\beta_2} = 20$ adım ($0.999$ için $1{,}000$ iken) | Sıçramada $\sim 100$ adım geri sarın ve $200\text{--}500$ yığını atlayın | Tek bir sıçramanın $\sqrt{\hat{\mathbf{v}}_t}$ paydasını $2{,}300$ adım felç etmesini önler |

<!--en:e3fe1f97-->
| **Ağırlık ortalaması (EMA)** | $\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$ ($\alpha \in [0.995, 0.9999]$) | Pencere $\frac{1}{1-\alpha} > \frac{1}{\eta\lambda_{\text{curv}}}$; erken inişten sonra başlatın | Sabit oranlı yörüngelerde kosinüs azalmalı doğruluğu yakalar |

<!--en:298f512f-->
| **Kısa çalıştırma kalibrasyonu** | $10\%$ ufuk üzerinde $\eta_0$ tarayın ($3{,}000$ adımın $300$ adımı) | Takılma eşiğinin $3\times$ altında $\eta_0$ seçin; $b_{\text{noise}}$ denetleyin | Tek bir tam eğitim çalıştırmasının $30\%$ maliyetine tepe öğrenme oranını kalibre eder |

<!--en:c2525580-->
| **Modern varsayılan tarif** | AdamW $(0.9, 0.95)$, yalnızca matrislerde $\lambda = 0.1$, kırpma $1.0$ | $1\text{--}5\%$ doğrusal ısınma + $\le 0.1\eta_0$ değerine kosinüs veya WSD azalması | Transformer'lar ve modern derin ağlar genelinde güvenilir temel yapılandırma |
