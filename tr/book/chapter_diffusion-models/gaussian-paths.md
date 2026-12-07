<!--en:a7b5ef60-->
# Gauss Yolları: Difüzyon ve Akış Eşleştirme

<!--en:e59b98e2-->
:numref:`sec_diffusion-denoising` içinde gösterildiği gibi tek bir $\sigma$ gürültü düzeyi hem karışmaya hem de keskin üretime aynı anda hizmet edemez: küçük $\sigma$ değerlerinde Langevin zincirleri başlangıç modlarına hapsolurken, büyük $\sigma$ değerlerinde modlar arasında karışır ama aşırı bulanık bir yoğunluğu örnekler. Çözüm, $t = 0$ anındaki veri dağılımını sürekli bir $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ *Gauss yolu* boyunca $t = 1$ anındaki birim Gauss dağılımına bağlamak ve yüksek gürültüden sıfır gürültüye doğru yürümektir.

<!--en:43450d3c-->
Gürültü giderici difüzyon olasılıksal modelleri (DDPM) :cite:`ho2020denoising`, skor tabanlı modeller :cite:`song2019generative,song2021score` ve akış eşleştirme :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023`, $t \in [0, 1]$ düzeyleri boyunca en küçük kareler regresyonuyla zamana koşullu tek bir ağ eğitir. Her yaygın eğitim hedefi ($\mathbf{x}_0$ temiz noktası, $\boldsymbol\epsilon$ gürültüsü, $\nabla \log p_t(\mathbf{x}_t)$ skoru, $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ hızı ve $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$ açısal hızı), $\mathbf{x}_t$ ile $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ sonsal ortalamasının afin bir fonksiyonu olduğundan bu hedeflerden herhangi biri üzerinde eğitilen bir ağ diğerlerinin tümünü belirler. Bu bölümde standart Gauss yollarını ve paylaştıkları log sinyal-gürültü oranı (log-SNR) saatini tanımlıyor, tam skorlar üzerinde tavlanmış Langevin örneklemesini doğruluyor, koşullu akış eşleştirmeyi ve hedef dönüşüm sözlüğünü türetiyor ve son olarak üç modlu karışım üzerinde eğitilmiş ağlarımızı tam kayıp tabanına karşı doğruluyoruz.

<!--en:117b7e12-->
## Veriden Gürültüye Yollar

<!--en:3c6efd83-->
Tüm gürültü düzeyleri boyunca yapılacak bir yürüyüş, her biri bir zamanla etiketlenmiş sıralı düzeylere ihtiyaç duyar.

<!--en:253436b9-->
### Sinyal, Gürültü ve Log-SNR

<!--en:befcb7b0-->
Önceki bölümün gürültülü noktası olan $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$, $\sigma$ zamanla büyüdüğünde bir yola dönüşür. Bu yol veriyi tam boyutta tutar ve veri ihmal edilebilir kalana kadar gürültünün büyümesine izin verir. Varyansı sınırsız büyüdüğü için *varyansı patlatan* (VE) yol adını alır. Bunun üzerindeki bir ağ büyüklüğü gürültüyle birlikte artan girdiler görür; dolayısıyla tek bir ağırlık kümesinin hem bir büyüklüğündeki girdileri hem de Song ve Ermon'un CIFAR-10 görüntü modelinde elli kat daha büyük girdileri işlemesi gerekir. Bu nedenle çoğu model gürültü büyürken veriyi küçültür ve her girdiyi birim büyüklük yakınında tutar. Bir *Gauss yolu*, $t \in [0, 1]$ üzerinde tanımlı bir $\alpha_t$ ve $\sigma_t$ fonksiyon çifti olup gürültülü noktayı şöyle tanımlar:

<!--en:cef8d225-->
Bu yol $(\alpha_0, \sigma_0) = (1, 0)$ noktasından başlar. VE yolunun aksine yaygın kullanılan iki yol saf gürültüde, yani $(\alpha_1, \sigma_1) = (0, 1)$ noktasında ya da ona çok yakın bir yerde sonlanır.

<!--en:8c9c9e7e-->
DDPM modelinin :cite:`ho2020denoising` *varyansı koruyan* (VP) yolu $\alpha_t^2 + \sigma_t^2 = 1$ eşitliğini korur; böylece birim varyanslı veri birim varyansta kalır. $\beta_{\min} = 0.1$ değerinden $\beta_{\max} = 20$ değerine doğrusal büyüyen bir $\beta(t) = \beta_{\min} + (\beta_{\max} - \beta_{\min})\, t$ hızı veriyi ne kadar çabuk unutacağını belirler. Her $dt$ anında sinyal varyansının $\beta(t)\, dt$ kesrini kaybeder; dolayısıyla sağ kalan kesir integre edilmiş hızın eksilisinin üstelidir:

<!--en:ab10fa46-->
$0.1$ ve $20$ sayıları keyfi değildir. Bunlar DDPM zincirinin $10^{-4}$ ve $0.02$ olan ilk ve son adım varyanslarının $1{,}000$ adımıyla çarpılmış halidir ve bir sonraki alt bölüm adımların nasıl bir hıza dönüştüğünü gösterir. Yolun sonunda $\bar\alpha_1 = e^{-10.05} \approx 4 \cdot 10^{-5}$ olur; bu değer her amaç için saf gürültüye yeterince yakındır. Zaman boyunca izlendiğinde VP yolunun bir noktası hızlanan bir saat üzerinde orijine doğru çekilen bir rastgele yürüyüş olan Ornstein-Uhlenbeck sürecini (:numref:`sec_mdl-ornstein-uhlenbeck`) gerçekleştirir: hem çekim hem de gürültü varyansı sonda başlangıçtakinden iki yüz kat daha büyük olan $\beta(t)$ ile ölçeklenir.

<!--en:163cbdaa-->
Akış eşleştirme ve doğrultulmuş akışın :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` *doğrusal* yolu her temiz noktadan kendi gürültüsüne düz bir doğru çizer:

<!--en:8c23b723-->
Tam olarak gürültüde sonlanan en yalın yoldur ve her örnek kendi doğrusu boyunca sabit süratle ilerler. Bu yalınlık onu bölümün varsayılan modelinin ve 2024 yılından bu yana pek çok görüntü üreticisinin yolu haline getirmiştir :cite:`Esser.Kulal.Blattmann.ea.2024`.

<!--en:f286d3e4-->
Farklı zamanlardaki iki yol bir gürültü gidericiye ne zaman aynı şeyi söyler? Bir gürültü gidericinin $\mathbf{x}_t$ noktasından çıkarsayabileceği bilgi yalnızca *log-SNR* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ olarak ölçülen sinyal-gürültü oranına bağlıdır. Nedenini görmek için gürültülü bir noktayı $c = 1/(\alpha_t + \sigma_t)$ ile çarpalım. $c\alpha_t \mathbf{x}_0 + c\sigma_t \boldsymbol\epsilon$ katsayılarının toplamı bir eder; dolayısıyla sonuç aynı sinyal-gürültü oranıyla $\sigma_t/(\alpha_t + \sigma_t)$ anında doğrusal yolun bir noktasıdır. Bilinen bir sayıyla çarpmak bilgi kaybettirmez; bu nedenle yeniden ölçeklenmiş nokta $\mathbf{x}_t$ ile aynı bilgiyi taşır.

<!--en:3f7ff6f1-->
Eşit $\lambda$ zamanlarında okunan iki yol böylece temiz nokta hakkında aynı bilgiyi tutar ve log-SNR tüm yolların paylaştığı bir saattir. Veride $+\infty$ değerinden başlayıp saf gürültüde $-\infty$ değerine kadar iner. Doğrusal yol bu aralığın tamamını kapsar, VP yolu ise $\lambda = -10$ yakınında durur. Bir yol seçmek böylece bu saatin ne kadar hızlı çalışacağını seçmek anlamına gelir; bu da eğitimin ve örneklemenin zamanını nerede harcayacağını belirler.

<!--en:ae0b988f-->
`GaussianPath`, $\alpha_t$ ve $\sigma_t$ katsayılarını tutar, log-SNR değerini hesaplar ve $\mathbf{x}_t$ noktasını çeker. Kurucuları VP yolunu, doğrusal yolu ve aşağıda karşılaşacağımız üçüncü bir yol olan kosinüs yolunu oluşturur.

<!--en:fb556c3a-->
$t = 0.5$ anında doğrusal yol sinyal ve gürültüyü eşit oranda tutar, yani $\lambda = 0$ olur. Peki VP yolu nerededir?

<!--en:8dc7e12e-->
Zamanın yarısında VP yolu $\alpha = 0.28$ ve $\lambda \approx -2.5$ ile şimdiden çoğunlukla gürültüdür ve $t = 0.9$ anında doğrusal yolun yüzde onuna karşılık sinyalin yüzde ikisini korur. $\lambda = 0$ noktasını $t = 0.26$ yakınında geçer ve böylece zamanının dörtte üçünü gürültünün baskın olduğu bölgede geçirir (:numref:`fig_diffusion-paths`).

<!--en:247b1a8c-->
![Tek bir saat üzerinde iki Gauss yolu. (a) $\beta(t)$ hızı $0.1$ değerinden $20$ değerine yükselen varyansı koruyan yolun ve doğrusal yolun düz çizgiyle gösterilen $\alpha_t$ sinyal katsayısı ile kesikli çizgiyle gösterilen $\sigma_t$ gürültü katsayısı. (b) $[-10, 10]$ aralığına kırpılmış $\lambda_t$ log-SNR eğrileri. Varyansı koruyan yol gürültülü rejime çok daha erken ulaşır.](../img/mdl-diffusion-paths.svg)

<!--en:0828cb12-->
Küçük görüntüler için bu savurganlıktır. :citet:`Nichol.Dhariwal.2021`, bir kenarı $32$ ve $64$ piksel olan görüntülerde görüntü $t = 1$ anından çok önce kaybolduğu için DDPM çizelgesinin son bölümünün çok az katkı sağladığını gözlemledi. Onların *kosinüs yolu*, veri yakınındaki küçük bir kaydırma farkına kadar $\alpha_t = \cos\frac{\pi t}{2}$ ve $\sigma_t = \sin\frac{\pi t}{2}$ tanımlar. Bu da yine bir VP yoludur, ancak $\bar\alpha_t$ değeri orta kısımda neredeyse doğrusal düşer ve her iki uçta yavaş değişir; böylece görüntünün çoktan kaybolduğu bölgede daha az zaman harcanır.

<!--en:d3d09605-->
::: {.callout-important title="Zaman Saati"}

<!--en:3405696a-->
Kitap boyunca veri $t = 0$ noktasında, gürültü ise $t = 1$ noktasında oturur ve her örnekleyici $t = 1$ noktasından $0$ noktasına doğru iner. Akış eşleştirme makaleleri zamanı tersine çevirir (:numref:`fig_mdl-dyn-time-conventions`): onların $t$ değişkeni yerine $1 - t$ koyun, onların $\mathbf{x}_0$ gürültüsünü bizim $\boldsymbol\epsilon$ gürültümüz ve $\mathbf{x}_1$ verisini bizim $\mathbf{x}_0$ verimiz olarak okuyun ve her hızın işaretini ters çevirin.

<!--en:d41b94e3-->
Difüzyon makaleleri aynı büyüklükleri birkaç farklı gösterimle yazar. :numref:`tab_diffusion-notation` başvuru içindir: bölümün bundan sonra kullandığı simgeleri ve makalelerin bunları nasıl yazdığını bir araya getirir. İlk okumada atlanabilir ve bir makalenin gösterimi engel oluşturduğunda başvurulabilir.

<!--en:4c3b244e-->
:Difüzyon bölümünün gösterimi. Sonraki bölümler yeri geldikçe kendilerine ait birkaç simge daha ekler.

<!--en:2b476dec-->
| simge | anlamı | makalelerdeki yazılışı |

<!--en:def4f6de-->
| $t \in [0, 1]$ | yol boyunca zaman: $0$ noktasında veri, $1$ noktasında gürültü | akış eşleştirmede $t = 1$ noktasında veri; DDPM içinde tam sayılı adım |

<!--en:d072ade3-->
| $\mathbf{x}_0$, $\boldsymbol\epsilon$, $\mathbf{x}_t$ | temiz bir nokta, standart Gauss gürültüsü, gürültülü nokta | akış eşleştirmede veri için $\mathbf{x}_1$, gürültü için $\mathbf{x}_0$ |

<!--en:088543ae-->
| $\alpha_t$, $\sigma_t$ | yolun sinyal ve gürültü katsayıları | kendi $\alpha_t$ tanımı $1 - \beta_t$ olan DDPM içinde $\sqrt{\bar\alpha_t}$, $\sqrt{1 - \bar\alpha_t}$ |

<!--en:18f265d1-->
| $\bar\alpha_t = \alpha_t^2$, $\beta(t)$ | VP yolunun karesel sinyal katsayısı, hızı | |

<!--en:14ea50d1-->
| $k$, $T$, $\beta_k$ | DDPM zincirinin adımı, adım sayısı, $k$. adımda eklenen varyans | $k$ yerine $t$ |

<!--en:da3d49e5-->
| $\lambda_t$ | log-SNR, $\log(\alpha_t^2 / \sigma_t^2)$ | VDM içinde $-\gamma(t)$ |

<!--en:8a878b57-->
| $\sigma$, $\tilde\sigma_i$ | VE yolunun bir gürültü düzeyi; bir merdivenin $i$. düzeyi | $\tilde\sigma_i$ yerine $\sigma_i$ |

<!--en:18056bbe-->
| $p_t$, $\nabla \log p_t$ | $\mathbf{x}_t$ yoğunluğu, skoru | |

<!--en:15afdbac-->
| $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol\epsilon}$ | $\mathbf{x}_t$ verildiğinde $\mathbf{x}_0$ ve $\boldsymbol\epsilon$ sonsal ortalamaları; $\boldsymbol\theta$ alt indisiyle bir ağın bunlara ilişkin öngörüleri | $D_{\boldsymbol\theta}$ (bir gürültü giderici), $\boldsymbol\epsilon_{\boldsymbol\theta}$ |

<!--en:4b025bf8-->
| $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol\theta}$ | yolun marjinal hızı; onu öngören bir ağ | akış eşleştirmede ters işaretle $u_t$, $v_t$ |

<!--en:f4675ca1-->
| $\mathbf{v}$ | $\alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$, $\mathbf{v}$-öngörüsünün hedefi | |

<!--en:37344ce8-->
| $\pi_k$, $\boldsymbol\mu_k$, $s$ | karışım bileşenlerinin ağırlıkları, ortalamaları ve standart sapması (burada $k$ bileşenleri indisler) | |

<!--en:a14e6867-->
### DDPM Zinciri

<!--en:ffadd2bb-->
VP yolu bir yol olarak doğmadı. :citet:`ho2020denoising`, her biri noktayı biraz küçülten ve biraz gürültü ekleyen $T$ küçük adımdan oluşan bir Markov zinciri tanımlamıştı:

<!--en:e0b3ac0d-->
Burada $\boldsymbol\epsilon_k$ bağımsız standart Gauss değişkenleri ve $\beta_k \in (0, 1)$ adım varyanslarıdır. Her adım birim varyansı birim varyansa eşler ve gürültüler bağımsız Gauss dağılımlı olduğundan $k$ adım birleşerek tek bir çekilişe dönüşür:

<!--en:e5d22fe0-->
Bu ifadede sağ kalan sinyal şimdiye kadarki tüm adımların çarpanlarının çarpımıdır (:numref:`sec_mdl-ddpm-discretized-sde` tümevarımı verir). Eğitimin hiçbir zaman zinciri benzetimle çalıştırmamasının nedeni bu kapalı biçimdir: herhangi bir $\mathbf{x}_k$, $\mathbf{x}_0$ noktasından yalnızca tek bir Gauss çekilişi uzaktadır.

<!--en:212aee69-->
Adımları $t_k = k/T$ zamanlarına yerleştirelim ve $\beta_k = 1 - \bar\alpha_{t_k} / \bar\alpha_{t_{k-1}}$ seçelim. Çarpım teleskopik olarak $\bar\alpha_{t_k}$ değerine sadeleşir ve zincir bir ızgara üzerinde okunan VP yoluna dönüşür. İnce bir ızgarada $\beta_k \approx \beta(t_k)/T$ olduğundan adım varyansları ile hız, adım başına ve birim zaman başına sayılan tek bir büyüklüktür. :numref:`fig_diffusion-forward-reverse`, ileri zinciri ve üretimin çalıştırdığı ters zinciri gösterir.

<!--en:be27e92e-->
![Bir difüzyon modelinin çizgesel modeli. Üstteki ileri süreç, $\mathbf{x}_0$ verisinden $\mathbf{x}_T$ gürültüsüne giden Gauss geçişlerinden oluşan sabit bir Markov zinciridir; alttaki ters süreç ise ortalamalarını bir ağın öngördüğü Gauss geçişlerinden oluşan öğrenilmiş bir zincirdir.](../img/mdl-diffusion-forward-reverse.svg)

<!--en:403f6572-->
`grid`, gürültüden veriye eşit aralıklı zamanlarda $\alpha$ ve $\sigma$ değerlerini listeler; bu, bölümdeki örnekleyicilerin varsayılan ızgarasıdır.

<!--en:b92badcf-->
Yolumuz $T = 1000$ için hangi adım varyanslarını verir? $\beta_k \approx \beta(t_k)/T$ bağıntısından ilk adım için yaklaşık $10^{-4}$ ve son adım için $0.02$ bekleriz. Izgara zamanları gürültü ucundan başlayarak listelediğinden ilk elemanları son adıma aittir.

<!--en:ab9e594f-->
Adımlar $1.1 \cdot 10^{-4}$ değerinden $0.0198$ değerine büyür; bu da Ho vd. tarafından kullanılan ve $10^{-4}$ ile $0.02$ arasında uzanan doğrusal çizelgeye yakındır. Bin adımdan sonra verinin $\sqrt{\bar\alpha_T} \approx 0.007$ çarpanı kadarı sağ kalır.

<!--en:4d881b37-->
### Gürültü Düzeyleri Boyunca Tavlama

<!--en:465970f9-->
Çok sayıda gürültü düzeyi boyunca yapılan bir yürüyüş, tek bir düzeyin başaramadığını başarır mı? Bulanıklaştırılmış karışımın skorları tam olarak bilindiğinden herhangi bir ağ eğitmeden önce önceki bölümün VE yolundan aşağı yürüyerek bunu sınayabiliriz. :numref:`sec_diffusion-denoising` içindeki $\mathbf{x} \leftarrow \mathbf{x} + \tfrac{h}{2}\nabla \log p(\mathbf{x}) + \sqrt{h}\,\boldsymbol\xi$ Langevin güncellemesini taze $\boldsymbol\xi$ Gauss gürültüsüyle, logaritmik ölçekte $3$ değerinden $0.05$ değerine eşit aralıklarla dizilmiş on adet $\tilde\sigma_i$ gürültü düzeyinden oluşan bir *merdivenden* aşağı çalıştırıyoruz. Her düzey tam skor üzerinde $100$ adım atar ve bir önceki düzeyin durduğu yerden başlar. Adım büyüklüğü olan $h_i = 0.1\, \tilde\sigma_i^2$, her adımın $\sqrt{h_i} \approx 0.3\, \tilde\sigma_i$ gürültüsü mevcut bulanıklığın sabit bir kesri olarak kalsın diye düzeyin karesiyle küçülür.

<!--en:0ba4115e-->
Kontrol çalıştırması aynı $1{,}000$ adımı önceki bölümün $h = 0.05$ adım büyüklüğüyle en ince düzeyde harcar. Bu adım, aynı düzeyde merdivenin adımından iki yüz kat büyüktür ve kontrole bir vadiyi geçmek için her türlü şansı tanır. Her ikisi de $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ dağılımından çekilen aynı $2{,}000$ noktadan başlar. Fikir doğruysa merdiven $0.5$, $0.3$ ve $0.2$ ağırlıklarının yakınına, kontrol ise her biri yaklaşık üçte bir olan ağırlıklara iner.

<!--en:01b045a9-->
Merdiven, verinin kendisindeki yaklaşık yüzde bire karşılık yüzde bir ila iki sapanla (her moddan uzak noktalarla) ağırlıkların yaklaşık $0.03$ yakınına iner. Kontrol ise her modun çevresinde doğru yayılıma sahiptir ama başlangıç noktalarının her biri yaklaşık üçte bir olan ağırlıklarını korur. Oranlar yumuşatılmış yoğunluğun vadisi bulunmayan kaba düzeylerde belirlenir; ince düzeyler yalnızca her modu keskinleştirir. Bir difüzyon modeli işi yolu boyunca aynı biçimde böler. Hiçbir ağ yer almadığından bu deney yalnızca fikrin kendisini sınar ve daha sonra ters giden her şey bir ağın kusurudur.

<!--en:ecf581e1-->
Bu *tavlanmış Langevin dinamiği*, bu türün ilk üreticisi olan :citet:`song2019generative` gürültüye koşullu skor ağını örneklemişti. Tek bir ağ gürültü düzeyini girdi olarak alır ve merdivenin her düzeyinde $\tilde\sigma_i^2$ ile ağırlıklandırılmış gürültü giderici skor eşleştirmeyle eğitilir (:numref:`sec_mdl-score-based-generative-modeling`). Düzeyleri, adım büyüklükleri ve adım sayıları elle ayarlanmıştı ki yüksek boyutlarda bu hassas bir iştir (Alıştırma :exref:`ex_gaussian-paths-ladder-spacing`). Bir yol bu on düzeyi sürekli bir aralıkla değiştirir ve tek bir ağın bunların tamamını öğrenmesi gerekir.

<!--en:11f4f331-->
## Marjinal Alana Regresyon

<!--en:ff244abe-->
Tek bir ağ yolun her noktasına hizmet edecektir. Önce ağın orada ne öğrenmesi gerektiğine karar verir, ardından doğru yanıtı önceden bilmeden bunu öğreten bir regresyon kurarız.

<!--en:784ef711-->
### Koşullu Hedefler ve Marjinal Alanlar

<!--en:846890c0-->
Önceki bölümdeki ağ tek bir gürültü düzeyinde skoru ve onunla birlikte Tweedie formülü aracılığıyla temiz noktanın sonsal ortalaması olan $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ değerini öğrenmişti. Her zaman adımında bu tek nesne skoru verir ve gürültülü bir noktaya hangi yöne hareket edeceğini söyler. Tüm veri dağılımına bağlıdır ve bilinmez. Temiz noktaya da koşulladığımızda ise problem önemsizleşir: $\mathbf{x}_0$ verildiğinde $\mathbf{x}_0$ için en iyi tahmin bizzat $\mathbf{x}_0$ olur.

<!--en:700fa94a-->
Bir örnekleyicinin gürültülü bir noktayı hangi yöne taşıyacağını bilmesi gerekeceğinden, ağdan doğrudan bunu isteyelim. Tek bir temiz nokta ve tek bir gürültü çekilişi, doğrusal yol üzerinde $\boldsymbol\epsilon - \mathbf{x}_0$ sabitine eşit olan $\dot{\mathbf{x}}_t = \dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ *koşullu hızı* ile hareket eder. Böyle pek çok nokta $t$ anında belirli bir $\mathbf{x}$ konumundan her biri kendi yönüne doğru geçer ve bulut bir bütün olarak orada bunların ortalama hızıyla, yani

<!--en:8ea71d08-->
*marjinal hız* ile hareket eder. Yalnızca tek bir temiz noktanın $\mathbf{x}$ konumunu üretmiş olabileceği yerlerde bu hız o noktanın hızıdır; birden fazla noktanın üretebileceği yerlerde ise her birinin ne kadar olası olduğuyla ağırlıklandırılmış ortalamalarıdır.

<!--en:c50f192d-->
Karışım dağılımı için bu alan tam olarak hesaplanabilir. Mod bilindiğinde $\mathbf{x}_0$ ve $\boldsymbol\epsilon$, $\mathbf{x}_t$ ile ortaklaşa Gauss dağılımlıdır; dolayısıyla koşullu ortalamaları $\mathbf{x}_t$ cinsinden doğrusaldır ve `velocity` fonksiyonu bunların modların sonsal olasılıklarıyla ağırlıklı ortalamasını alır.

<!--en:c7c18f28-->
Gerçek verilerde bu alanı hesaplayamayız ama öğrenebiliriz. En küçük kareler bir koşullu ortalamayı geri kazandırır; dolayısıyla bir koşullu beklenti, içindeki büyüklük üzerine regresyon yapılarak öğrenilir. Gürültü giderici skor eşleştirmenin skoru geri kazanma biçimi tam olarak buydu. Hız için bu regresyon, bilinmeyen marjinal alan üzerindeki regresyondan yalnızca ağa bağlı olmayan bir $C$ sabiti kadar farklı olan *koşullu akış eşleştirme* kaybını verir:

<!--en:83f84269-->
İki taraf aynı en küçükleyiciye sahiptir; bu nedenle örnek başına hızlar üzerinde eğitilen bir ağ marjinal hızı öğrenir (ispatı :numref:`sec_mdl-flow-matching` içinde verilmiştir). Tıpkı gürültü gidericinin skora hiç ihtiyaç duymaması gibi, marjinal hızı öğrenmek için de $\mathbf{u}_t$ alanına hiçbir zaman ihtiyaç duymayız. :numref:`fig_diffusion-blueprint` karışım üzerindeki her iki görünümü de gösterir. Sabit bir $\mathbf{x}_t = \mathbf{x}$ için doğrusal yolun $\boldsymbol\epsilon - \mathbf{x}_0$ koşullu hızı $(\mathbf{x} - \mathbf{x}_0)/t$ değerine eşittir ve şekil bunun negatifini, yani bir örnekleyicinin ilerlediği yönü çizer.

<!--en:42e2bbc2-->
![Karışım üzerinde doğrusal yolun tam olarak hesaplanmış koşullu ve marjinal görünümleri. (a) En yüksek ağırlıklı moddan gelen tek bir temiz $\mathbf{x}_0$ noktasının koşullu yolu: $0$ ile $1$ arasındaki beş zaman anında $\alpha_t\mathbf{x}_0$ etrafında $2\sigma_t$ yarıçaplı çemberler. (b) Marjinal yol: aynı zaman anlarında $p_t$ eşyükselti eğrileri. (c) $t = 0.5$ anında doğrudan söz konusu tek noktaya yönelen $-(\mathbf{x} - \mathbf{x}_0)/t$ koşullu alanı. (d) Koşullu alanların sonsal ortalaması olan $-\mathbf{u}_{0.5}(\mathbf{x})$ marjinal alanı.](../img/mdl-diffusion-blueprint.svg)

<!--en:9dfdc739-->
`target` fonksiyonu herhangi bir yol üzerinde örnek başına hedefi hesaplar ve aşağıdaki eğitim döngüsü ondan hızı ister. `rates` fonksiyonu ileri kip türev alma yoluyla bu hesap için $\dot\alpha_t$ ve $\dot\sigma_t$ türevlerini sağlar; böylece hiçbir yol için türevlerin elle yazılması gerekmez. Diğer hedef türleri ve bir tahmini yeniden $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ çiftine dönüştüren `x0_eps` fonksiyonu bir sonraki alt bölüme bırakılmıştır.

<!--en:66bb77c0-->
Yöntem artık tek bir hücreye sığar. Her adım karışımdan her biri için ayrı bir zaman ve gürültüyle birlikte $512$ yeni nokta çeker; önceki bölümün noktayı ve zamanın sinüzoidal özniteliklerini okuyan küçük ağı olan `TimeMLP` modelini doğrusal yolun koşullu hızı üzerine regrese eder. Eğitim, kosinüs sönümlü bir öğrenme oranıyla $40{,}000$ Adam adımı boyunca çalışır ve yarı ömrü $700$ adım olan bir ağırlık hareketli ortalaması tutar. Ortalaması alınmış ağırlıklar son adımların gürültüsünü yumuşatır ve aşağıda değerlendirdiğimiz ağırlıklar bunlardır. Her yığın yeni olduğundan, önceki bölümdeki sabit $2{,}000$ noktanın aksine ezberlenecek bir eğitim kümesi yoktur (Alıştırma :exref:`ex_gaussian-paths-memorization` böyle bir sabit küme olduğunda ne yaşanacağını sorar). Her bir ağ tek bir GPU üzerinde bir iki dakikada eğitilir.

<!--en:7f25a388-->
Eğrinin her noktası $400$ adımın ortalamasını alır. Kayıp birkaç bin adım içinde sıfırın bir hayli üzerinde, $5$ civarında düzleşir. Ağ takılıp kalmış mıdır? Birazdan hiçbir ağın bundan çok daha iyisini yapamayacağını göreceğiz.

<!--en:af092958-->
### Eşdeğer Hedefler

<!--en:787aa193-->
DDPM'nin ağı gürültüyü, başka modeller ise temiz noktayı tahmin eder. Bu seçim ağın ne öğrendiğini değiştirir mi? Sabit bir $\mathbf{x}_t$ noktasında bunlar farklı büyüklükler değildir. :eqref:`eq_diffusion-gaussian-path` ile verilen ifadenin her iki tarafının sonsal ortalamasını aldığımızda, $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ olmak üzere $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$ elde edilir; dolayısıyla biri diğerini belirler.

<!--en:174daa88-->
Skor aynı nesnenin üçüncü bir görünümüdür. Önceki bölümdeki Tweedie formülü, $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ için $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla \log p_\sigma(\tilde{\mathbf{x}})$ olduğunu söyler. Bunu temiz nokta rolünde $\alpha_t \mathbf{x}_0$ ve gürültü düzeyi rolünde $\sigma_t$ ile uygularsak $\alpha_t \hat{\mathbf{x}}_0 = \mathbf{x}_t + \sigma_t^2 \nabla \log p_t(\mathbf{x}_t)$ olur ve skor şu biçimi alır:

<!--en:a1bb298f-->
Skor $\mathbf{x}_t$ noktasından ölçeklenmiş sonsal ortalamaya doğru işaret eder ve gürültü tahmininin $-\sigma_t$ değerine bölümüne eşittir.

<!--en:bc3c1057-->
:eqref:`eq_diffusion-marginal-velocity` ile verilen marjinal hız $\dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$ biçimindedir; bununla skor arasından $\hat{\mathbf{x}}_0$ yok edildiğinde skor-hız özdeşliği elde edilir:

<!--en:dfb44afe-->
$\dot\alpha_t = -1$ ve $\dot\sigma_t = 1$ olan doğrusal yol üzerinde bu özdeşlik şöyle yazılır:

<!--en:ccc4dfbd-->
Hız, noktanın bilinen bir katı ile skorun bilinen bir katının toplamıdır ve her iki katsayıyı da doğrudan yol belirler. Bir hız modeli aslında kılık değiştirmiş bir skor modelidir.

<!--en:0d89d092-->
Birçok görüntü modeli beşinci bir hedef olan ve $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$ ile tanımlanan *$\mathbf{v}$-tahmini* (:cite:`Salimans.Ho.2022`) hedefini kullanır. Bir VP yolu üzerinde $\alpha_t = \cos\phi_t$ ve $\sigma_t = \sin\phi_t$ yazabiliriz; bu durumda $\mathbf{v} = d\mathbf{x}_t/d\phi_t$ birim zaman başına değil birim açı başına hız olur. Küçük kaydırma terimi olmayan kosinüs yolunda $\phi_t = \pi t/2$ olur ve $\mathbf{v}$, hızın $2/\pi$ katına eşittir (Alıştırma :exref:`ex_gaussian-paths-v-to-velocity`). Salimans ve Ho bu hedefi, ağı çoğunlukla düşük sinyal-gürültü oranlarında sorgulayan çok az adımlı örnekleyiciler için önerdi. Bu bölgede gürültü tahmini temiz noktayı ancak küçük bir $\alpha_t$ değerine bölündükten sonra verirken, $\mathbf{v}$ hiçbir bölme işlemi gerektirmeden temiz noktayı verir.

<!--en:dabe2726-->
Beş hedefin tümü, yalnızca yola ve zamana bağlı katsayılarla $\mathbf{x}_t$ ile tek bir sonsal ortalamanın afin fonksiyonlarıdır. Tam sonsal ortalamaya, yani hedefi ne olursa olsun kusursuz bir ağın öğreneceği tahmin ediciye *kâhin*, hedefler arasındaki dönüşümlere ise *sözlük* adını veriyoruz. :numref:`tab_mdl-score-noise-velocity` bu sözlüğü eksiksiz olarak listeler. `target` fonksiyonu sözlüğü bir yönde, $(\mathbf{x}_0, \boldsymbol\epsilon)$ çiftinden istenen türdeki hedefe doğru okur; hemen yanında yukarıda tanımlanan `x0_eps` ise sözlüğü ters yönde, herhangi bir türdeki tahminden $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ çiftine doğru okur. Dolayısıyla bir hedef üzerinde eğitilmiş bir ağ diğer tüm hedefleri de tanımlar; başka bir yol üzerinde eğitilmiş bir ağ da eşit log-SNR zamanında okunduğunda aynı şeyi yapar.

<!--en:43947d35-->
Sözlüğü tek bir noktada iş başında izleyelim. Karışım dağılımı için `oracle` fonksiyonu tam $\hat{\mathbf{x}}_0$ ve $\hat{\boldsymbol\epsilon}$ değerlerini döndürür; böylece herhangi bir kayıp veya örnekleyici bir ağ yerine onu kullanabilir. VP yolunun $\alpha = 0.28$ ve $\sigma = 0.96$ olduğu $t = 0.5$ anındaki $(0.5, -0.5)$ noktasında tüm hedefleri yazdırıyoruz. Son satır, noktayı $1/(\alpha + \sigma)$ ile yeniden ölçekleyerek eşit log-SNR zamanı olan $t = 0.773$ anında doğrusal yol üzerine taşır ve orada farklı bir noktada farklı bir formül olan tam `velocity` alanını hesaplar. İlk iki satırın önceden hesaplamamıza olanak tanıdığı $\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$ değerini döndürmelidir.

<!--en:7d695d89-->
Temiz nokta $(-2.5, -1.5)$, $(2.5, -1.5)$ ve $(0, 2.5)$ olmak üzere üç ortalamanın oluşturduğu üçgenin içinde fakat hiçbirine yakın olmayan $(0.29, -0.98)$ konumunda tahmin edilir; çünkü $\alpha = 0.28$ düzeyinde sonsal dağılım hâlâ üç modun tamamına yayılmış durumdadır. Skor, gürültü tahmininin $-0.96$ değerine bölümüdür ve doğrusal yolun hız alanı $(0.15, 0.75) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$ sonucunu döndürür. İki yol üzerindeki beş hedef tek bir sonsal ortalamadan çıkar.

<!--en:3f0cfe1d-->
Öyleyse hangi hedefle eğitim yapmalıyız? Kâhine ulaşabilen bir ağ için bunun hiçbir önemi olmazdı. Gerçek bir ağ ise kâhine tam ulaşamaz ve seçimi iki pratik olgu belirler. Birincisi, bir gürültü tahmin edicisi saf gürültü noktasında temiz nokta hakkında hiçbir şey söylemez; çünkü orada $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ sıfıra bölme yapar ve bu yüzden VP gibi $\alpha_t$ katsayısı pozitif kalan bir yola aittir. İkincisi, hedefler zaman anlarını farklı ağırlıklandırır. Doğrusal yol üzerinde hız kaybı, $1/(1 - t)^2$ ile ağırlıklandırılmış gürültü kaybına ve $1/t^2$ ile ağırlıklandırılmış temiz nokta kaybına eşittir (Alıştırma :exref:`ex_gaussian-paths-prediction-targets`); dolayısıyla hızdaki eşit karesel hatalar gürültü ucuna yakın yerlerde küçük gürültü hataları, veri ucuna yakın yerlerde ise küçük temiz nokta hataları anlamına gelir. Uygulamada üç ikili öne çıkar: doğrusal yolda hız, kosinüs yolunda $\mathbf{v}$ ve VP yolunda gürültü. Üçü de doğrudur ve sözlük aralarında dönüşüm sağlar.

<!--en:364e2a34-->
DDPM'nin *basit kaybı* (:cite:`ho2020denoising`) doğrudan gürültü üzerine regresyon yapar:

<!--en:e3539b04-->
$\mathbf{x}_0$ verildiğinde $\mathbf{x}_t$ değişkeninin $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ koşullu yoğunluğuna ait örnek başına skor $-\boldsymbol\epsilon/\sigma_t$ olduğundan, basit kayıp her düzeyde $\sigma_t^2$ ile ağırlıklandırılmış gürültü giderici skor eşleştirmedir (:numref:`sec_mdl-ddpm-discretized-sde`). Ho ve arkadaşları bu kaybı olabilirlik üzerindeki varyasyonel bir sınırdan türetti, ardından örnekler ağırlıksız daha iyi göründüğü için sınırın $t$ üzerindeki ağırlıklarını attı. İkinci modelimiz başka hiçbir şeyi değiştirmeden DDPM'nin seçimini, yani VP yolu üzerinde gürültü hedefini kullanır.

<!--en:8b6bf4ab-->
Her iki ağ da iyi eğitildiyse, sözlük farklı yol ve hedeflerine rağmen aynı sonsal ortalamayı taşıdıklarını söyler. Kayıp tabanı bunu sınamamıza olanak tanır.

<!--en:576df726-->
### Kayıp Tabanı

<!--en:43d1e1e1-->
Hız kaybı neden $5$ civarında düzleşti? Her hedef kendi örneğinin gürültüsünü içerir ve hiçbir ağ bunu yalnızca $\mathbf{x}_t$ bilgisinden tahmin edemez. Kâhin bile hedefin yol boyunca ortalaması alınmış koşullu varyansını üzerinde taşır. Önceki bölümün tek bir gürültü düzeyinde karşılaştığı bu *kayıp tabanı*, :eqref:`eq_diffusion-cfm-loss` içindeki $C$ sabitidir. $\mathbf{x}_t$ sabitlendiğinde gürültü $(\mathbf{x}_t - \alpha_t \mathbf{x}_0)/\sigma_t$ olduğundan her hedef $c_t \mathbf{x}_0$ artı $\mathbf{x}_t$ değişkeninin bir fonksiyonudur ve $t$ anındaki tabanı şu şekildedir:

<!--en:d848d5fb-->
Temiz nokta için $c_t = 1$, gürültü için $c_t = -\alpha_t/\sigma_t$, doğrusal yolun hızı içinse $c_t = -1/t$ olur. Hedefler yalnızca tek bir sonsal varyansı ne kadar büyüttükleri bakımından ayrılır.

<!--en:7112c213-->
Veriye yakın bölgede bu sayıyı analitik olarak öngörebiliriz. $t = 0.1$ anında modlar gürültüye kıyasla hâlâ birbirinden çok uzaktır; bu yüzden sonsal dağılım, koordinat başına varyansı $s^2 \sigma_t^2 / (\alpha_t^2 s^2 + \sigma_t^2)$ olan tek bir Gauss modunun sonsal dağılımıdır. Bu değer $c_t^2$ ile çarpılıp iki koordinat üzerinden toplandığında gürültü tabanı için $2\alpha_t^2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$ ve $\sigma_t = t$ olan doğrusal yolun hız tabanı için $2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$ elde edilir. $s = 0.5$ alındığında, VP yolu ($\alpha = 0.95$, $\sigma = 0.32$) yaklaşık $1.37$ düzeyinde bir gürültü tabanına, doğrusal yol ($\alpha = 0.9$, $\sigma = 0.1$) ise $2.35$ düzeyinde bir hız tabanına sahiptir.

<!--en:e2a625ea-->
Kod hücresi her bir tabanı bir milyon çekiliş üzerinden üç ayrı zaman anında ve $t$ üzerinden ortalaması alınmış olarak standart hatasıyla birlikte ölçer. Kâhinin hatası $\mathbf{x}_t$ değişkeninin her fonksiyonuyla ilintisiz olduğundan, herhangi bir ağın kaybı taban ile ağ tahmininin kâhin tahminine olan ortalama karesel uzaklığının toplamına ayrışır. Bu nedenle hücre, ortalaması alınmış ağın taban üzerindeki fazlalığını doğrudan bu uzaklık olarak ölçer (`excess` sütunu) ve hemen yanına son $1{,}000$ adımın eğitim kaybını yazdırır (`train loss` sütunu). Son satır hız ağını VP yolu üzerinde bir gürültü tahmin edicisi olarak okur: `eps_from_velocity` her noktayı eşit log-SNR düzeyinde doğrusal yola taşır, oradaki hız ağını sorgular ve yanıtını `x0_eps` ile $\hat{\boldsymbol\epsilon}$ tahminine dönüştürür.

<!--en:7f80245f-->
$t = 0.1$ anındaki taban değerleri tek modlu analitik tahminimizle $0.01$ hata payı içinde örtüşür. Yol boyunca iki taban zıt yönlerde hareket eder: gürültü tabanı $t = 0$ yakınında (küçük gürültünün mod içi varyanstan ayırt edilemediği yerde) en büyüktür ve $t = 0.9$ anında $0.002$ düzeyine düşer; buna karşılık hız tabanı $t = 0.9$ anında $\approx 9$ düzeyine yükselir ve ardından $t = 1$ anında $\operatorname{tr}\textrm{Cov}[\mathbf{x}_0]$ değerine yerleşir (Alıştırma :exref:`ex_gaussian-paths-loss-floor`). $t \sim U(0, 1)$ üzerinden ortalaması alındığında tabanlar, $c_t^2$ hedef ölçeklemesi ve iki yolun farklı saatleri nedeniyle bir büyüklük mertebesi farklılık gösterir (gürültü için $0.54$, hız için $4.9$).

<!--en:da58ebf7-->
Eğitilen her iki ağ da kuramsal tabanlarına ulaşır: tam kâhine göre ortalama karesel hata (`excess`) gürültü ağı için $0.0002$, hız ağı için $0.001$ düzeyindedir ve bizzat tabanın Monte Carlo standart hatasının çok altındadır. Üstelik doğrusal yoldaki hız ağı `eps_from_velocity` aracılığıyla bir VP gürültü tahmin edicisi olarak sorgulandığında, doğrudan VP gürültü hedefi üzerinde eğitilen ağla bire bir aynı kaybı ($0.540$) ve fazlalığı ($0.0002$) yakalar. Her iki ağ da altta yatan aynı sonsal ortalamayı öğrenmiştir. (Ham $-\boldsymbol\epsilon/\sigma_t$ skor hedefi gürültü tabanını $\sigma_t^2$ değerine böler ve $t \to 0$ iken ıraksar; skor ağlarının DSM amacını $\sigma_t^2$ ile ağırlıklandırarak gürültü tahminine indirgemesinin nedeni budur.) Öğrenilen bu alanları örneklere dönüştürmek :numref:`sec_diffusion-integration` konusudur.

<!--en:30ac03ff-->
## Özet

<!--en:759327f9-->
Bir $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ Gauss yolu, $t = 0$ anındaki temiz veri ile $t = 1$ anındaki Gauss gürültüsü arasında aradeğerleme yapar ve bu tür tüm yollar $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ logaritmik sinyal-gürültü oranının verdiği ortak bir kurallı saati paylaşır. Gürültü düzeyleri boyunca tavlama yapmak tek düzeyli ikilemi çözer; çünkü yüksek gürültü düzeyleri yumuşatılmış vadiler boyunca küresel mod ağırlıklarını kurarken düşük gürültü düzeyleri her bir modu keskinleştirir. Örnek başına koşullu hedefler ($\mathbf{x}_0$, $\boldsymbol\epsilon$, $-\boldsymbol\epsilon/\sigma_t$, $\mathbf{v}$ veya $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$) üzerine regresyon yapmak, bir ağı $\mathbf{x}_t$ verildiğinde karşılık gelen koşullu beklentiyi üretecek şekilde eğitir; beş hedefin tamamı $\mathbf{x}_t$ ve $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ cinsinden afin fonksiyonlar olduğundan, eğitilmiş tek bir tahmin edici herhangi bir Gauss yolu üzerinde beşinin tamamını belirler. Son olarak, örnek başına kurulan her regresyon amacı gözlemlenmeyen gürültü gerçekleşmesinden kaynaklanan pozitif bir $c_t^2\, \mathbb{E}\operatorname{tr}\textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$ kayıp tabanına sahiptir; bu nedenle tahmin edici doğruluğu ham eğitim kaybıyla değil, bu tabanın üzerindeki fazla kayıpla ölçülür.

<!--en:2294243a-->
## Alıştırmalar

<!--en:30930e21-->
1. **$\mathbf{v}$ hedefinden hıza.** VP yolunun $\alpha_t = 0.28$ ve $\sigma_t = 0.96$ olduğu $t = 0.5$ anındaki $\mathbf{x} = (0.5, -0.5)$ noktasında metin, tam tahmini $\hat{\mathbf{v}} = (-0.15, 0.88)$ olarak yazdırmıştı.
    1. Bir VP yolu üzerinde $\alpha_t^2 + \sigma_t^2 = 1$ eşitliği sağlanır. $\hat{\mathbf{x}}_0 = \alpha_t \mathbf{x} - \sigma_t \hat{\mathbf{v}}$ ve $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x} + \alpha_t \hat{\mathbf{v}}$ olduğunu gösterin; yazdırılan $\hat{\mathbf{x}}_0$ ve $\hat{\boldsymbol\epsilon}$ değerlerini elle elde edin. Girdileri iki basamağa yuvarlamak yaklaşık $0.01$ fark yaratır.
    1. $\alpha_t = \cos\phi_t$ ve $\sigma_t = \sin\phi_t$ yazın. Hızın $\mathbf{u}_t = \dot\phi_t\, \mathbf{v}$ olduğunu, dolayısıyla $\mathbf{v}$ büyüklüğünün birim açı başına hızı verdiğini gösterin ve kosinüs yolundaki $2/\pi$ çarpanını türetin.
    1. Bu bölümdeki VP yolu için $\dot\phi_t = \beta(t)\, \alpha_t / (2 \sigma_t)$ olduğunu gösterin. Bu ifadeyi $t = 0.5$ anında hesaplayın ve ilk şıktaki yuvarlama payı içinde $\hat{\mathbf{v}}$ değerinden yazdırılan $(-0.22, 1.29)$ hızını elde edin.
   :exlabel:`ex_gaussian-paths-v-to-velocity`

<!--en:78362d2f-->
1. **Hız, gürültü ve temiz nokta hedefleri.** Doğrusal yol üzerinde $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ ifadesinin sonsal ortalamasını alın.
    1. Marjinal hızın hem $(\mathbf{x} - \hat{\mathbf{x}}_0)/t$ hem de $(\hat{\boldsymbol\epsilon} - \mathbf{x})/(1 - t)$ ifadesine eşit olduğunu gösterin.
    1. İlk şık uyarınca $\hat{\mathbf{x}}_0$ tahminindeki bir hata hıza $t$ ile bölünerek, $\hat{\boldsymbol\epsilon}$ tahminindeki bir hata ise $1 - t$ ile bölünerek yansır. Her bir tahmin yolun hangi ucunun yakınında hız için kötü bir kaynaktır ve bu durum bir gürültü modelinin neden hiçbir zaman $\alpha = 0$ noktasında sorgulanmadığını nasıl açıklar? (:numref:`sec_mdl-flow-matching-transport` içindeki Alıştırma :exref:`ex_mdl-flow-matching-transport-target-conditioning`, kosinüs yolu üzerinde tüm hedefler arasındaki hata yayılımını ayrıntılı olarak çıkarır.)
    1. $\mathbf{u}_{\boldsymbol\theta} = (\mathbf{x} - \hat{\mathbf{x}}_{0,\boldsymbol\theta})/t$ için hız kaybının $1/t^2$ ile ağırlıklandırılmış $\mathbb{E}\|\hat{\mathbf{x}}_{0,\boldsymbol\theta} - \mathbf{x}_0\|^2$ temiz nokta kaybına, $\mathbf{u}_{\boldsymbol\theta} = (\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \mathbf{x})/(1 - t)$ için hız kaybının ise $1/(1 - t)^2$ ile ağırlıklandırılmış gürültü kaybına eşit olduğunu gösterin. Akış eşleştirme, bu iki ağırlıksız kaybın her birine kıyasla hangi zaman anlarına daha çok ağırlık verir?
   :exlabel:`ex_gaussian-paths-prediction-targets`

<!--en:ee1080ed-->
1. [code] **Kayıp tabanı.** `oracle` ve `floor_and_excess` fonksiyonlarını kullanın.
    1. Doğrusal yol üzerindeki hız hedefinin ve VP yolu üzerindeki gürültü hedefinin tabanını $(0, 1)$ aralığındaki bir ızgara üzerinde $t$ değişkenine karşı çizin. Her biri nerede en büyüktür? Yazdırılan eğitim kaybı, $512$ noktalı $1{,}000$ mini yığın üzerinden alınan bir ortalamadır; standart hatasını `losses_v` üzerinden tahmin edin ve yazdırılan eğitim kaybı ile taban arasındaki farkla karşılaştırın.
    1. Karışımın kovaryans matrisi $\boldsymbol\Sigma$, özdeğerleri ise $\kappa_1, \kappa_2$ olsun. Bu kovaryansa sahip Gauss verisi için doğrusal yol üzerinde $t$ anındaki hız tabanının $\sum_i \kappa_i / \big((1 - t)^2 \kappa_i + t^2\big)$ olduğunu gösterin. Bu eğriyi grafiğe ekleyin ve neden karışımın tabanının altında kalamayacağını açıklayın. İki taban neden yolun her iki ucunda birbiriyle çakışır?
    1. $-\boldsymbol\epsilon/\sigma_t$ skor hedefi, gürültü hedefinin tabanının $\sigma_t^2$ değerine bölümüne eşittir. Bunu VP yolu üzerinde $t = 0.01$, $0.1$ ve $0.5$ anlarında hesaplayın ve $(0, 1)$ üzerinde birörnek dağılımlı $t$ ile hiçbir ağın neden bu hedef üzerinde eğitilmediğini açıklayın.
    1. Gürültü modelinin eğitim kaybı, hız modelininkinin yaklaşık onda biridir. Bu onu daha iyi bir model yapar mı? $t \in \{0.1, 0.5, 0.9\}$ VP zamanlarında her ağın kâhine karşı hatasını ortak bir birimde, `oracle` fonksiyonunun verdiği $\hat{\mathbf{x}}_0^\star$ ile $\mathbb{E}\|\hat{\mathbf{x}}_0 - \hat{\mathbf{x}}_0^\star\|^2$ cinsinden ölçün. `ema_eps` modelini `vp.x0_eps` ile, `ema_v` modelini ise `eps_from_velocity` ve ardından $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ bağıntısıyla dönüştürün. Ham kayıpların neden bu kadar farklı olduğunu açıklamak için metindeki $c_t$ çarpanlarını kullanın. İki modeli hangi karşılaştırma doğru sıralar: ham kayıplar mı, tabanlar üzerindeki fazlalıkları mı, yoksa ortak bir birimdeki hatalar mı?

    *(d) şıkkı CMU 10-799, [Ödev 2](https://kellyyutonghe.github.io/10799S26/assets/pdf/hw2.pdf) (Bahar 2026), Soru 3(a) kaynağından uyarlanmıştır.*
   :exlabel:`ex_gaussian-paths-loss-floor`

<!--en:c888bbb3-->
1. **Yüksek boyutlarda basamak aralığı.** ● Verinin $\mathbb{R}^d$ uzayının orijininde tek bir nokta olduğunu, dolayısıyla $p_{\tilde\sigma} = \mathcal{N}(\mathbf{0}, \tilde\sigma^2 \mathbf{I})$ biçiminde bulunduğunu ve basamakların $q = \tilde\sigma_{i-1}/\tilde\sigma_i > 1$ oranıyla geometrik olduğunu varsayalım.
    1. $\mathbf{x} \sim p_{\tilde\sigma}$ için $r = \|\mathbf{x}\|$ büyüklüğünün $\mathbb{E}[r^2] = d\tilde\sigma^2$ ve $\textrm{Var}[r^2] = 2d\tilde\sigma^4$ eşitliklerini sağladığını gösterin; buradan büyük $d$ değerleri için $r$ değişkeninin yaklaşık olarak $\mathcal{N}(\tilde\sigma\sqrt d, \tilde\sigma^2/2)$ dağılımına uyduğu sonucuna varın.
    1. $i - 1$ düzeyinden $p_{\tilde\sigma_{i-1}}$ dağılımından bir örnekle ayrılan bir zincir, $i$ düzeyine yüksek olasılıkla $\tilde\sigma_{i-1}(\sqrt d \pm 3/\sqrt 2)$ aralığında yer alan bir yarıçapta girer. $\Phi$ standart normal dağılım fonksiyonu olmak üzere, $p_{\tilde\sigma_i}$ dağılımının bu aralığa $\Phi\big(\sqrt{2d}(q - 1) + 3q\big) - \Phi\big(\sqrt{2d}(q - 1) - 3q\big)$ kütlesini koyduğunu gösterin. Sıfıra yakın bir kütle neden zincirin bu düzeye ağın neredeyse hiç eğitim girdisi görmediği bir bölgeden başladığı anlamına gelir?
    1. :citet:`Song.Ermon.2020` bu kütlenin yaklaşık yarım olması için $q$ oranını seçer. CIFAR-10 görüntülerinin boyutu olan $d = 3072$ değerinde $q$ için çözüm yapın ve $\tilde\sigma = 50$ düzeyinden $0.01$ düzeyine kadar basamak sayısını bulun. Sonucu yazarların CIFAR-10 modelindeki $232$ düzey ile karşılaştırın.
    1. En üst düzey ayrıca modları birleştirecek kadar kaba olmalıdır. $\pm\mu$ konumlarında ve $v$ varyanslı iki eşit Gauss bileşeni, ancak ve ancak $\mu^2 \le v$ olduğunda tek bir moda sahiptir (:numref:`sec_mdl-fokker-planck-probability-flow` içindeki Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`). Bu ölçütü karışımın iki alt modu üzerinde kullanarak birleştikleri gürültü düzeyini tahmin edin ve basamak dizisinin $3$ olan en üst düzeyiyle karşılaştırın.
   :exlabel:`ex_gaussian-paths-ladder-spacing`

<!--en:827c8cfd-->
5. [code] **Tam en iyi çözüm ezberler.** Sonlu bir eğitim kümesi başlı başına bir dağılımdır, yani nokta kütlelerinin bir karışımıdır ve tam hız alanı bilinir. :citet:`Bertrand.Gagneux.Massias.ea.2025`, gürültüden başlayıp bu alanı izlemenin eğitim noktalarını yeniden ürettiği gerçeğini çıkış noktası olarak alır ve eğitilmiş ağların bunun yerine neden genelleme yaptığını sorar.
    1. Karışımdan $64$ nokta çekin ve `TimeMLP(256, 3)` modelini yalnızca bu noktalardan çekilen yığınlar üzerinde `regression_loss(linear, 'velocity')` ile eğitin.
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` ampirik dağılımdır (`device` argümanını da geçirin) ve `velocity` metodu $t > 0$ için tam hız alanıdır. Aynı $2{,}000$ standart Gauss başlangıç noktasından yola çıkarak $t = 1, 0.99, \ldots, 0.01$ anlarında $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$ biçiminde $100$ düz adımla hem bu alanı hem de eğitilmiş ağı izleyin. Her iki örnek kümesi için de en yakın eğitim noktasına olan uzaklığın histogramını çizin.
    1. Hangi alan eğitim kümesini yeniden üretir, hangisi yeni noktalar üretir? Bertrand ve arkadaşları ağın genelleme yapmasını sağlayan şeyin regresyon hedeflerindeki gürültü olmadığını savunur. İlk iki şıkkı $1{,}024$ eğitim noktasıyla tekrarlayın ve iki histogramın nasıl değiştiğini betimleyin.
   :exlabel:`ex_gaussian-paths-memorization`

<!--en:fca5f435-->
5. [code] **Tam en iyi çözüm ezberler.** Sonlu bir eğitim kümesi başlı başına bir dağılımdır, yani nokta kütlelerinin bir karışımıdır ve tam hız alanı bilinir. :citet:`Bertrand.Gagneux.Massias.ea.2025`, gürültüden başlayıp bu alanı izlemenin eğitim noktalarını yeniden ürettiği gerçeğini çıkış noktası olarak alır ve eğitilmiş ağların bunun yerine neden genelleme yaptığını sorar.
    1. Karışımdan $64$ nokta çekin ve `TimeMLP(256, 3)` modelini yalnızca bu noktalardan çekilen yığınlar üzerinde `regression_loss(linear, 'velocity')` ile eğitin.
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` ampirik dağılımdır ve `velocity` metodu $t > 0$ için tam hız alanıdır. Aynı $2{,}000$ standart Gauss başlangıç noktasından yola çıkarak $t = 1, 0.99, \ldots, 0.01$ anlarında $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$ biçiminde $100$ düz adımla hem bu alanı hem de eğitilmiş ağı izleyin. Her iki örnek kümesi için de en yakın eğitim noktasına olan uzaklığın histogramını çizin.
    1. Hangi alan eğitim kümesini yeniden üretir, hangisi yeni noktalar üretir? Bertrand ve arkadaşları ağın genelleme yapmasını sağlayan şeyin regresyon hedeflerindeki gürültü olmadığını savunur. İlk iki şıkkı $1{,}024$ eğitim noktasıyla tekrarlayın ve iki histogramın nasıl değiştiğini betimleyin.
   :exlabel:`ex_gaussian-paths-memorization`

<!--en:d430f574-->
[Tartışmalar](https://d2l.discourse.group/t/36888)

<!--en:790b9f7c-->
Gauss olasılık yolları: difüzyon ve akış eşleştirme<br>**VP, doğrusal ve kosinüs çizelgeleri · log-SNR saati · tavlanmış Langevin merdiveni · koşullu akış eşleştirme · hedef sözlüğü · kayıp tabanları**

<!--en:e9c23ed7-->
::: {.slide title="Neden Sürekli Bir Gürültü Düzeyleri Ailesine İhtiyacımız Var?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:c9abeec0-->
- **Yüksek gürültü ($\sigma \gg s$) küresel ağırlıkları çözer:** Gauss bulanıklığı modlar arasındaki $10\text{--}12$ natlık vadileri doldurduğunda yörüngeler gerçek $0.5 / 0.3 / 0.2$ mod oranlarını kurar.

<!--en:2a165f12-->
- **Düşük gürültü ($\sigma \ll s$) yerel geometriyi çözer:** $\sigma \to 0$ iken $\nabla\log p_\sigma \to \nabla\log p$ olur ve noktaları sıkıca her mod merkezine çeker.

<!--en:fd62e17e-->
- **Birleştirici sürekli yol:** $t \in [0, 1]$ boyunca $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ aradeğerlemesini yapın ve tüm ölçekler üzerinde **zamana koşullu tek bir ağ** eğitin.

<!--en:0f8fd40c-->
::: {.slide title="Tam Skorlar Üzerinde Tavlanmış Langevin Dinamiği"}

<!--en:ab836e82-->
[Eğitim Öncesi Kavram Kanıtı]{.kicker}

<!--en:54c11b0e-->
Herhangi bir ağ eğitmeden önce tam karışım skorları $\nabla \log p_{\tilde\sigma}$ kullanarak 10 gürültü düzeyinden oluşan geometrik bir $\tilde\sigma_i \in [3.0, 0.05]$ merdiveninden aşağı (düzey başına $100$ adım, $h_i = 0.1\tilde\sigma_i^2$ adım büyüklüğü) çok ölçekli tavlama sınanır:

<!--en:9adaa085-->
- **Tek ince düzey ($\tilde\sigma = 0.05$ düzeyinde $1{,}000$ adım):** Zincirler başlangıç modlarında hapsolur ve eşit $\approx [0.33, 0.33, 0.33]$ ağırlıklarını döndürür.

<!--en:f82645c9-->
- **Tavlanmış on düzey ($10 \times 100$ adım):** Kaba düzeyler yumuşatılmış vadiler boyunca karışır, ince düzeyler ise her modu keskinleştirerek $\pm 0.03$ hata içinde $[0.50, 0.30, 0.20]$ ağırlıklarını ve $\approx 1.5\%$ sapan oranını geri kazanır.

<!--en:8f8e15ee-->
- **Neden merdivenden sürekli bir yola geçilir:** Yüksek boyutlarda ayrık $\tilde\sigma_i$ düzeylerini ve $h_i$ adım büyüklüklerini elle ayarlamak kırılgandır; sürekli bir $t \in [0, 1]$ yolu merdiveni düzgün bir ODE veya SDE ile değiştirir.

<!--en:b19a953c-->
::: {.slide title="Gauss Olasılık Yolları: VE, VP ve Doğrusal Yol"}

<!--en:c6d70f98-->
[İleri Aradeğerleme Çizelgeleri]{.kicker}

<!--en:124fd6f7-->
Varyansı patlatan (VE) $\tilde{\mathbf{x}}_t = \mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ yolu girdi normlarının elli kat büyümesine izin verirken modern çizelgeler girdiler $O(1)$ mertebesinde kalsın diye $\sigma_t$ gürültüsü büyüdükçe $\alpha_t$ sinyal katsayısını küçültür:

<!--en:c9cd8648-->
- **Varyansı koruyan yol (VP / DDPM):** Doğrusal bir $\beta(t) = 0.1 + 19.9t$ gürültü hızı aracılığıyla $\alpha_t^2 + \sigma_t^2 = 1$ koşulunu dayatır:
  $$\bar\alpha_t = \alpha_t^2 = \exp\!\Big(-\int_0^t \beta(r)\,dr\Big)$$

<!--en:b689d64e-->
- **Doğrusal yol (akış eşleştirme / Rectified Flow):** $t \in [0, 1]$ boyunca sabit süratle düz bir doğru üzerinden $\mathbf{x}_0$ noktasını $\boldsymbol\epsilon$ gürültüsüne bağlar: $\alpha_t = 1 - t$ ve $\sigma_t = t$.

<!--en:187b8cae-->
::: {.slide title="Paylaşılan Saat: Log Sinyal-Gürültü Oranı"}

<!--en:7a28b62e-->
[Çizelgeler Arası Eşdeğerlik]{.kicker}

<!--en:810385e5-->
- **Doğrusal yol üzerine tam yeniden ölçekleme:** $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ ifadesini $\alpha_t + \sigma_t$ değerine bölmek ($c = 1/(\alpha_t + \sigma_t)$), bire bir aynı $\lambda_t$ log-SNR değeriyle $t_{\textrm{lin}} = \sigma_t/(\alpha_t + \sigma_t)$ anında doğrusal yol üzerine iner.

<!--en:c8d4a14b-->
- **Çizelge = zamanın yeniden parametrelendirilmesi:** Tüm Gauss yolları $\lambda \in (-\infty, +\infty)$ ile indislenen bire bir aynı dağılım ailesini kateder ve yalnızca saat hızında ayrılır.

<!--en:5603f1a9-->
::: {.slide title="Kodda VP, Doğrusal ve Kosinüs Saatlerinin Karşılaştırılması"}

<!--en:27488ad1-->
[Çizelge Temposu]{.kicker}

<!--en:5387826d-->
`GaussianPath.vp()` ve `GaussianPath.linear()` yollarını $t \in \{0.1, 0.5, 0.9\}$ noktalarında değerlendirmek, zamanı log-SNR boyunca ne kadar farklı paylaştırdıklarını gösterir:

<!--en:ebf2f702-->
**Nichol ve Dhariwal (2021) neden kosinüs çizelgesini tanıttı:** Doğrusal $\beta$ çizelgeli VP yolu $\lambda_t = 0$ noktasını (eşit sinyal ve gürültü) $t \approx 0.26$ anında geçer ve zamanının $74\%$ kadarını gürültünün baskın olduğu yerde harcar. **Kosinüs yolu** $\alpha_t \approx \cos(\pi t / 2)$ ise log-SNR düşüşünü $[0, 1]$ aralığına çok daha dengeli yayar.

<!--en:6d0cc269-->
::: {.slide title="DDPM Markov Zinciri Bir Izgara Üzerindeki VP Yoludur"}

<!--en:afbfa960-->
[Ayrık Zamanlı İleri Süreç]{.kicker}

<!--en:f064a467-->
Ho vd. (2020), DDPM sürecini her $k = 1, \ldots, T$ adımında durumu $\sqrt{1 - \beta_k}$ çarpanıyla küçülten ve bağımsız $\sqrt{\beta_k}\,\boldsymbol\epsilon_k$ Gauss gürültüsü ekleyen $T$ adımlı bir Markov zinciri olarak tanımlamıştır:

<!--en:68ddb002-->
- **Kapalı biçimli $k$ adımlı marjinal:** Bağımsız Gauss dağılımlarının varyansları toplandığından $k$ adımın bileşkesi $\bar\alpha_k = \prod_{j=1}^k (1 - \beta_j)$ ile $\mathbf{x}_0$ noktasından yapılan tek bir çekilişe sadeleşir:
  $$\mathbf{x}_k = \sqrt{\bar\alpha_k}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_k}\,\boldsymbol\epsilon$$

<!--en:b44a98ac-->
- **Zincirsiz eğitim:** Eğitim hiçbir zaman $k$ ardışık adımı benzetimle çalıştırmaz; herhangi bir $\mathbf{x}_k$ doğrudan $(\mathbf{x}_0, \boldsymbol\epsilon)$ çiftinden $O(1)$ zamanda örneklenir.

<!--en:fc190140-->
::: {.slide title="Koşullu Hız ve Marjinal Hız Alanları"}

<!--en:49a0efea-->
[Akış Eşleştirme Formülasyonu]{.kicker}

<!--en:b6a4afd3-->
- **Koşullu hız $\dot{\mathbf{x}}_t = \dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon$:** Tek çift hızıdır (doğrusal yol üzerinde: $\boldsymbol\epsilon - \mathbf{x}_0$); farklı çiftlerden gelen kirişler uzay boyunca kesişir.

<!--en:e743313d-->
- **Marjinal hız alanı $\mathbf{u}_t(\mathbf{x})$:** $(\mathbf{x}, t)$ noktasından geçen tüm yörüngelerin sonsal ortalamalı hızıdır ve $p_t$ yoğunluğunu taşıyan tek değerli bir vektör alanı tanımlar.

<!--en:e02863a8-->
::: {.slide title="Koşullu ve Marjinal Alanların Görselleştirilmesi"}

<!--en:b511f6e4-->
[2B Karışım Üzerinde Geometrik Plan]{.kicker}

<!--en:4a7ceddf-->
Üç modlu karışımımız üzerinde hem tek nokta koşullu yolu $p_t(\mathbf{x} \mid \mathbf{x}_0)$ hem de tam marjinal hız alanı $\mathbf{u}_t(\mathbf{x})$ kapalı biçimde çizilebilir:

<!--en:6cf2eeb2-->
- **(a) Koşullu yol:** Tek bir $\mathbf{x}_0$ veri noktası için $\alpha_t\mathbf{x}_0$ merkezli ve $2\sigma_t$ yarıçaplı genişleyen çemberler.

<!--en:25d7c4dd-->
- **(b) Marjinal yoğunluk $p_t$:** $t$ değeri $0$ noktasından $1$ noktasına giderken üç keskin mod birleşerek tek bir birim Gauss dağılımına, yani $\mathcal{N}(\mathbf{0}, \mathbf{I})$ yoğunluğuna dönüşür.

<!--en:621b6423-->
- **(c) Koşullu alan $-(\mathbf{x} - \mathbf{x}_0)/t$:** Doğrudan o tekil $\mathbf{x}_0$ eğitim örneğine işaret eder.

<!--en:c18b19b5-->
- **(d) Marjinal alan $-\mathbf{u}_t(\mathbf{x})$:** $p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ ile ağırlıklandırılmış tüm olası temiz noktalar üzerinden ortalama alır ve düzgün biçimde üç moda doğru yönelir.

<!--en:e0c02b4c-->
::: {.slide title="Koşullu Akış Eşleştirme (CFM) Regresyonu"}

<!--en:fd47286a-->
[Marjinal Alan Olmadan Eğitim]{.kicker}

<!--en:d360e3a3-->
- **Koşullu akış eşleştirme özdeşliği (Lipman vd., 2022):** $\mathbf{x}_t$ üzerine koşullandırmak kaybı marjinal alan hatası artı $\boldsymbol\theta$ parametresinden bağımsız bir $C$ varyans tabanına ayırır.

<!--en:77d1a4a2-->
- **Özdeş gradyanlar:** $\nabla_{\boldsymbol\theta} C = \mathbf{0}$ olduğundan rastgele $(\mathbf{x}_0, \boldsymbol\epsilon)$ çiftleri üzerinde SGD, bilinmeyen $\mathbf{u}_t(\mathbf{x}_t)$ referans alanı üzerine regresyon yapmakla bire bir aynı beklenen gradyana sahiptir.

<!--en:aa14f0c8-->
::: {.slide title="Beş Satır Kodla Hız Ağı Eğitimi"}

<!--en:5e1f4461-->
[Gerçekleştirim ve Yakınsama]{.kicker}

<!--en:7ec8f50e-->
Doğrusal yol üzerinde `TimeMLP(256, 3)` modelini eğitmek, $40{,}000$ Adam adımı boyunca $512$ karışım noktasından, birörnek $t \sim U(0, 1)$ zamanlarından ve $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ gürültüsünden oluşan taze yığınlar çeker:

<!--en:0075f2ce-->
- **Örnek başına hedef:** Doğrusal yol üzerinde `path.target('velocity', x0, eps, t)` yalnızca `eps - x0` farkıdır.

<!--en:6797a842-->
- **Sinüzoidal zaman öznitelikleri:** `TimeMLP`, yakın gürültü düzeylerinin ayırt edilebilir kalması için $t \in [0, 1]$ zamanını $1$ ile $64\,\text{rad}$ arasındaki geometrik frekanslarda gömer.

<!--en:f07a8405-->
- **Kayıp neden $4.9$ civarında düzleşir?** Eğitim eğrisi hızla düşer ve sıfırın çok üzerinde yataylaşır; bunun nedeni eğitimin takılması değil, indirgenemez $C$ varyans tabanıdır.

<!--en:6734bd4c-->
::: {.slide title="Hedef Sözlüğü: Tek Bir Kâhinin Beş Görünümü"}

<!--en:5c6ea3ae-->
[Skor, Gürültü, Temiz Nokta, v ve Hız]{.kicker}

<!--en:3cd3cdc1-->
- **Tek sonsal kâhin, beş koordinat:** Koşullu beklenti doğrusal olduğundan, $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ ve $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ sonsal ortalamaları beş hedefin tamamını belirler:
  - **Skor:** $\nabla\log p_t(\mathbf{x}_t) = -\hat{\boldsymbol\epsilon}/\sigma_t$,
  - **Açısal hız:** $\hat{\mathbf{v}} = \alpha_t\hat{\boldsymbol\epsilon} - \sigma_t\hat{\mathbf{x}}_0$,
  - **Marjinal hız:** $\mathbf{u}_t = \dot\alpha_t\hat{\mathbf{x}}_0 + \dot\sigma_t\hat{\boldsymbol\epsilon}$

<!--en:c80048fb-->
::: {.slide title="Yollar Arasında Skor-Hız Özdeşliği"}

<!--en:7ce64d8a-->
[Skor Modelleri ile Akış Eşleştirmeyi Birleştirme]{.kicker}

<!--en:884f5937-->
- **Doğrusal yol ($\alpha_t = 1 - t, \sigma_t = t$):** $\mathbf{u}_t(\mathbf{x}) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0 = -\frac{\mathbf{x} + t\nabla\log p_t(\mathbf{x})}{1 - t}$.

<!--en:7fcb7149-->
- **VP yolu ($\alpha_t^2 + \sigma_t^2 = 1$):** $\mathbf{u}_t(\mathbf{x}) = -\frac{1}{2}\beta(t)\big(\mathbf{x} + \nabla\log p_t(\mathbf{x})\big)$.

<!--en:1d837a58-->
- **Temel çıkarım:** Akış eşleştirmeli hız ağları ile skor tabanlı difüzyon modelleri bire bir aynı nesneyi farklı koordinatlarda öğrenir.

<!--en:67e46e69-->
::: {.slide title="Hedef Sözlüğünün Tek Bir Noktada Doğrulanması"}

<!--en:8b60e5c1-->
[Kodda Yollar Arası Dönüşüm]{.kicker}

<!--en:83f3e74a-->
VP yolu üzerinde $t = 0.5$ ($\alpha_t = 0.28, \sigma_t = 0.96$) anındaki $\mathbf{x} = (0.5, -0.5)$ noktasında, beş hedefin tümü için tam karışım kâhini `oracle` fonksiyonu sorgulanır ve nokta doğrusal yola taşınır:

<!--en:547993ad-->
::: {.slide title="Pratik Koşulluluk: Hangi Hedef Hangi Yola Uyar?"}

<!--en:9124a48a-->
[Sayısal Farklar ve Ağırlıklandırma]{.kicker}

<!--en:e1aacb23-->
- **Saf gürültüde ($\alpha_1 = 0$) sıfıra bölme tekilliği:** Gürültü tahmini (`'eps'`), $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$ ifadesini kurarken tam saf gürültüye ulaşan çizelgelerde $\alpha_t \to 0$ değerine böler 
  (bu nedenle `'eps'`, $\alpha_1 \approx 0.007 > 0$ olan VP yolunu gerektirir).

<!--en:45fc0d25-->
- **İyi koşullu hız ve $\mathbf{v}$-tahmini:** Doğrusal hız ($\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\hat{\mathbf{u}}$) ve kosinüs $\mathbf{v}$-tahmini ($\hat{\mathbf{x}}_0 = \alpha_t\mathbf{x}_t - \sigma_t\hat{\mathbf{v}}$), $\alpha_t$ değerine bölme yapmadan $\hat{\mathbf{x}}_0$ noktasını geri çatar.

<!--en:3f84af8c-->
::: {.slide title="DDPM Basit Kaybı ve Skor Eşleştirme Ağırlıklandırması"}

<!--en:e80f6bb1-->
[Tarihsel Birleştirme]{.kicker}

<!--en:06b82d3c-->
Başlıca her üretici difüzyon ailesi bir yol, sözlükten bir hedef ve bir zaman ağırlıklandırması seçmeye karşılık gelir:

<!--en:c8778e0b-->
| Üretici model ailesi | İleri yol | Regresyon hedefi | Gürültü giderici skor eşleştirme ile ilişkisi |

<!--en:9e9beb07-->
| **NCSN** (Song ve Ermon, 2019) | VE ($\alpha_t = 1, \tilde\sigma_i$) | Skor $-\boldsymbol\epsilon/\tilde\sigma_i$ | $\tilde\sigma_i^2$ ile ağırlıklandırılır; kaybı $\mathbb{E}\|\tilde\sigma_i\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon\|^2$ yapar |

<!--en:8ef92214-->
| **DDPM** (Ho vd., 2020) | VP ($\alpha_t^2 + \sigma_t^2 = 1$) | Gürültü $\boldsymbol\epsilon$ | $L_{\textrm{simple}} = \mathbb{E}\|\boldsymbol\epsilon - \boldsymbol\epsilon_{\boldsymbol\theta}(\mathbf{x}_t, t)\|^2 = \mathbb{E}\big[\sigma_t^2\|\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon/\sigma_t\|^2\big]$ |

<!--en:9d0564c8-->
| **$\mathbf{v}$-tahmini** (Salimans ve Ho, 2022) | Kosinüs VP ($\cos\frac{\pi t}{2}$) | Açısal hız $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | $(2/\pi)\,\mathbf{u}_t$ değerine eşittir; $\alpha_1 = 0$ noktasında iyi koşulludur |

<!--en:b0307b42-->
| **Akış eşleştirme** (Lipman vd., 2022) | Doğrusal ($1 - t, t$) | Hız $\boldsymbol\epsilon - \mathbf{x}_0$ | $\frac{1}{(1-t)^2}\|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$ ile eşdeğerdir; düz yollar boyunca sabit hızlıdır |

<!--en:36de75c4-->
::: {.slide title="Hedefler ve Zamanlar Boyunca Analitik Kayıp Tabanları"}

<!--en:4517f4a7-->
[Eğitim Kayıpları Neden Asla Sıfıra Ulaşmaz?]{.kicker}

<!--en:780cff5e-->
- **Sabit $\mathbf{x}_t$ için her hedef $c_t\mathbf{x}_0 + f(\mathbf{x}_t)$ biçimindedir:** Bu nedenle her hedefin indirgenemez kayıp tabanı, sonsal kovaryans izinin $c_t^2$ katıdır.

<!--en:0d58c2e7-->
- **$9\times$ plato farkını açıklamak ($4.91$ ile $0.54$):** Doğrusal hız ($c_t = -1/t$) $\approx 4.91$ düzeyinde düzleşirken VP gürültüsü ($c_t = -\alpha_t/\sigma_t$) $\approx 0.54$ düzeyinde düzleşir; hedefler farklı $c_t^2$ çarpanlarıyla ölçeklenir ve iki yol farklı saatlerle çalışır.

<!--en:e362f24d-->
::: {.slide title="Tam Kâhin Tabanı Üzerindeki Fazla Kaybın Ölçülmesi"}

<!--en:00cefcbf-->
[Yollar Arası Eşdeğerliğin Doğrulanması]{.kicker}

<!--en:5f5fdec9-->
$10^6$ Monte Carlo çekilişi kullanarak, eğitilmiş doğrusal hız ağının (`ema_v`) ve VP gürültü ağının (`ema_eps`) kaybı, tam kâhin tabanı artı ağın $\mathbb{E}\|\text{net} - \text{oracle}\|^2$ fazla hatası olarak ayrıştırılır:

<!--en:fdec55ee-->
**Her iki ağ da bire bir aynı sonsal ortalamayı öğrenir:** Kâhin üzerindeki fazla hataları $\le 0.001$ düzeyindedir (Monte Carlo standart hatasından daha küçüktür) ve doğrusal yol hız ağını `eps_from_velocity` üzerinden bir VP gürültü tahmin edicisi olarak sorgulamak `ema_eps` ile virgülden sonra dört basamağa kadar örtüşür ($0.540$ kayıp, $0.0002$ fazlalık).

<!--en:c479528d-->
::: {.slide title="Tuzak: Ham Eğitim Kayıplarını Farklı Hedefler Arasında Karşılaştırma"}

<!--en:3761e17b-->
[Pratik Tanılama]{.kicker}

<!--en:826bb660-->
Kayıp tabanı $c_t^2$ ile ölçeklendiğinden, difüzyon ve akış eşleştirmedeki ham eğitim kayıpları sezgiye aykırı üç tanılama tuzağı barındırır:

<!--en:ea419047-->
- **Tuzak 1: Yüksek plato $\neq$ eksik öğrenme:** $4.9$ düzeyinde düzleşen bir hız akış eşleştirme kaybı ile $0.54$ düzeyinde düzleşen bir DDPM gürültü kaybının *her ikisi de* Bayes açısından en iyi kâhine $0.001$ mesafededir.

<!--en:3ece2ef1-->
- **Tuzak 2: Daha düşük ham kayıp $\neq$ daha iyi model:** $4.9$ ile $0.54$ arasındaki $9\times$ fark, $c_t^2$ büyütme çarpanından ($1/t^2$ karşısında $\alpha_t^2/\sigma_t^2$) ve iki yolun farklı saatlerinden kaynaklanır. Farklı hedefler veya çizelgeler üzerinde eğitilen modeller **ortak bir hedef biriminde** (eşleştirilmiş $\lambda$ log-SNR değerinde $\mathbb{E}\|\hat{\mathbf{x}}_0 - \mathbf{x}_0\|^2$ gibi) ya da örnek kalitesiyle karşılaştırılmalıdır.

<!--en:7811cdc7-->
- **Tuzak 3: Sonlu veri kümesi ezberlemesi:** $N$ noktadan oluşan küçük bir veri kümesindeki ampirik en iyi çözüm, eğitim örneklerini bire bir ezberleyen $N$ adet Dirac delta kütlesinin tam sonsal ortalamasıdır (Alıştırma 17.2.5); sinir ağları, mimari tümevarımsal yanlılığın hız alanını uzay boyunca düzgünleştirmesi sayesinde genelleme yapar.

<!--en:16e1ee8b-->
::: {.slide title="Kavram Kontrolü: Log-SNR Saati ve Hedef Dönüşümleri"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:9db8c264-->
Gauss olasılık yolları ve hedef sözlüğü üzerindeki hâkimiyetinizi sınayın:

<!--en:be4d8ffe-->
1. **Yarı sinyal, yarı gürültü zamanı ($\lambda_t = 0$):** Doğrusal yol ile $\log \bar\alpha_t = -(0.1t + 9.95t^2)$ ifadeli VP yolu üzerinde sinyal varyansı hangi $t \in [0, 1]$ anında gürültü varyansına eşitlenir ($\alpha_t^2 = \sigma_t^2$, yani $\lambda_t = 0$)?

<!--en:93edb066-->
2. **Yollar arası yeniden ölçekleme:** $t = 0.5$ anında VP yolu $\alpha_{0.5} = 0.28$ ve $\sigma_{0.5} = 0.96$ değerlerine sahiptir. Hangi doğrusal yol zamanı $t_{\textrm{lin}}$ aynı log-SNR değerine sahiptir ve bir $\mathbf{x}_{0.5}$ VP noktasının doğrusal yol üzerine düşmesi için hangi $c$ skalarıyla çarpılması gerekir?

<!--en:d6e71d06-->
3. **Uç nokta gürültü tabanları:** 2B karışım üzerinde ($d = 2$), VP gürültü tahmini tabanı neden $t \to 0$ iken $2$ değerine ve $t \to 1$ iken $0$ değerine yaklaşır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:52fd2ea3-->
1. **Doğrusal:** $1 - t = t \implies \mathbf{t = 0.50}$. **VP:** $\bar\alpha_t = 0.5 \implies 0.1t + 9.95t^2 = \log 2 \approx 0.693 \implies \mathbf{t \approx 0.26}$ (VP yolu zamanının $74\%$ kadarını gürültü baskın rejimde geçirir).

<!--en:df941d4a-->
2. **Eşleştirilmiş doğrusal zaman:** $t_{\textrm{lin}} = \frac{\sigma}{\alpha + \sigma} = \frac{0.96}{0.28 + 0.96} \approx \mathbf{0.773}$ ve yeniden ölçekleme çarpanı $c = \frac{1}{\alpha + \sigma} = \frac{1}{1.24} \approx \mathbf{0.806}$.

<!--en:4bd08c7b-->
3. $t \to 1$ iken $\mathbf{x}_t \approx \boldsymbol\epsilon$ olduğundan $\boldsymbol\epsilon$ neredeyse tam olarak bilinir ($\text{floor} \to \mathbf{0}$). $t \to 0$ iken çok küçük $\sigma_t\boldsymbol\epsilon$ gürültüsü mod içi yayılımdan ayırt edilemez; bu yüzden $\hat{\boldsymbol\epsilon} \to \mathbf{0}$ olur ve $\mathbb{E}\|\boldsymbol\epsilon - \mathbf{0}\|^2 = d = \mathbf{2}$ elde edilir.

<!--en:ceceb553-->
::: {.slide title="Özet: Gauss Yolları ve Eşdeğer Hedefler"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:d35f4855-->
| Kavram / yol | Matematiksel tanım | Temel özellik / değişmez | Difüzyondaki pratik rolü |

<!--en:5d475d12-->
| **Varyans koruyan (VP)** | $\mathbf{x}_t = \sqrt{\bar\alpha_t}\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\boldsymbol\epsilon$ | $\alpha_t^2 + \sigma_t^2 = 1$; ızgara üzerinde ayrık DDPM zinciri | Birim varyanslı girdileri birim varyansta tutar; $\alpha_1 \approx 0.007 > 0$ |

<!--en:37badb4d-->
| **Doğrusal yol (akış eşleştirme)** | $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | Düz koşullu yollar; hız $\boldsymbol\epsilon - \mathbf{x}_0$ | Sabit hızla tam saf gürültüye $(\alpha_1 = 0, \sigma_1 = 1)$ ulaşır |

<!--en:3a3111df-->
| **Log-SNR saati** | $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ | $+\infty$ değerinden $-\infty$ değerine monoton azalan | Tüm Gauss yollarını $c = 1/(\alpha_t + \sigma_t)$ ile hizalayan kurallı saat |

<!--en:8b54fe1f-->
| **Koşullu akış eşleştirme** | $\mathbb{E}\big[\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - (\dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon)\|^2\big]$ | Marjinal hataya eşittir: $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta} - \mathbf{u}_t\|^2 + C$ | Örnek başına çiftlerden $\mathbf{u}_t(\mathbf{x})$ marjinal hızını öğrenir |

<!--en:d2b0ed5f-->
| **Hedef sözlüğü** | $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \nabla \log p_t, \hat{\mathbf{v}}, \mathbf{u}_t$ | Tümü $\mathbf{x}_t$ ve $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ cinsinden afindir | Eğitilmiş herhangi bir tahmin ediciyi hedefler ve çizelgeler arasında dönüştürür |

<!--en:20419ccb-->
| **İndirgenemez kayıp tabanı** | $c_t^2\,\mathbb{E}[\operatorname{tr}\mathrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)]$ | $\approx 0.54$ (VP gürültüsü) ile $\approx 4.9$ (doğrusal hız) | Yüksek kayıp platolarını açıklar; modelleri taban üzerindeki fazlalıkla sıralar |
