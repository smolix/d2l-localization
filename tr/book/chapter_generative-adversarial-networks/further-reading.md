<!--en:7902ddfd-->
# İleri Okuma

<!--en:34c6c7c0-->
Bu bölüm, bölümün temel kavramlarını (yoğunluk oranı tahmini, ıraksama formülasyonları, göreceli amaçlar, gradyan cezaları ve çekişmeli eğitim sonrası yöntemler) daha geniş alanyazınla ve açık kaynaklı gerçekleştirimlerle buluşturur.

<!--en:2683e95e-->
## Önerilen Başlangıç Noktaları ve Kod Tabanları

<!--en:e2cac79e-->
1. **Yerel yakınsama ve gradyan cezaları:** :citet:`Mescheder.Geiger.Nowozin.2018`, :numref:`sec_gan_convergence` içinde atıf yapılan yerel yakınsama teoremini ispatlayarak sıfır merkezli gradyan cezalarının ($R_1$ ve $R_2$), ağırlık kırpma ve bir merkezli cezaların (WGAN-GP) başarısız olduğu denge yakınında dönüşümlü gradyan güncellemelerini kararlı kıldığını gösterir. Yazarların [GAN kararlılık deposu](https://github.com/LMescheder/GAN_stability), Dirac-GAN ile $R_1$/$R_2$ düzenlileştiricilerinin gerçekleştirimlerini içerir.

<!--en:16e9e296-->
2. **Modernleştirilmiş GAN temel modeli (R3GAN):** :citet:`Huang.Gokaslan.Kuleshov.ea.2024`, göreceli eşleştirme kaybını $R_1 + R_2$ cezaları ve modern evrişimli bloklarla birleştirerek iyi düzenlileştirilmiş bir amacın önceki GAN'lardaki pek çok amaca özel mimari kararlılaştırıcıyı gereksiz kıldığını gösterir ([resmi R3GAN deposu](https://github.com/brownvc/R3GAN)).

<!--en:971361fe-->
3. **Değerlendirme ölçütleri (kesinlik, duyarlılık, FID, KID):** :citet:`Kynkaanniemi.Karras.Laine.ea.2019`, örnek aslına uygunluğunu mod kapsamından ayıran :numref:`subsec_gan_precision_recall` içindeki $k$-NN kesinlik ve duyarlılık ölçütlerini sunar. [StyleGAN3 deposu](https://github.com/NVlabs/stylegan3) :cite:`Karras.Aittala.Laine.ea.2021`, tam ölçekli FID, KID, kesinlik ve duyarlılık için referans gerçekleştirimler sağlar.

<!--en:fda0b759-->
4. **Çekişmeli difüzyon damıtımı:** DMD2 :cite:`Yin.Gharbi.Park.ea.2024`, dağılım eşleştirmeli skor damıtımını gerçek görüntülere karşı eğitilmiş bir ayırt ediciyle birleştirerek tek adımlı bir öğrenci üreticinin çok adımlı difüzyon öğretmenini geride bırakmasını sağlar.

<!--en:e9b7586f-->
5. **Etkileşimli görselleştirme ve tarihsel derlemeler:** [NIPS 2016 eğitim sunumu](https://arxiv.org/abs/1701.00160) :cite:`Goodfellow.2016` ve [ganhacks kontrol listesi](https://github.com/soumith/ganhacks) erken dönem GAN eğitim sezgilerini derlerken, [GAN Lab](https://poloclub.github.io/ganlab/) :cite:`Kahng.Thorat.Chau.ea.2018` iki boyutlu üretici ve ayırt edici dinamiklerini tarayıcıda görselleştirir. Geniş ölçekli bir karşılaştırmada :citet:`Lucic.Kurach.Michalski.ea.2018`, eşit hiperparametre ayarlama bütçesi verildiğinde pek çok çekişmeli amacın (:numref:`sec_gan_objectives`) benzer FID değerlerine ulaştığını gösterir.

<!--en:9a32726f-->
## Amaç Fonksiyonları ve Minimaks Dinamiği

<!--en:0ad069d1-->
- **En küçük kareler GAN (LSGAN) kodlama şemaları:** :numref:`sec_gan_objectives`, 0–1 en küçük kareler ayırt edicisinin $\tfrac14 \chi^2(p \,\|\, m)$ değerini hesapladığını gösterdi. :citet:`Mao.Li.Xie.ea.2017` genel hedef etiketleri olan $b$ (gerçek), $a$ (sahte) ve $c$ (üretici hedefi) seçimlerini inceleyerek en uygun eleştirmende üretici amacının $\tfrac14 (a + b - 2c)^2 + \tfrac14 (b - a)^2 \chi^2(p \,\|\, m)$ ifadesine, yani $b \neq a$ olan her seçim için aynı $\chi^2$ ıraksamasının pozitif bir katına indirgendiğini gösterir.

<!--en:66c091ce-->
- **$f$-GAN modelleri için çıktı aktivasyonları:** Eleştirmen çıktısı $t$ değerinin dışbükey eşlenik $f^*(t)$ fonksiyonunun sonlu olduğu tanım kümesinde kalmasını sağlamak için (:numref:`sec_gan_objectives`), :citet:`Nowozin.Cseke.Tomioka.2016` ham ağ çıktısı $v$ üzerine tanım kümesine özgü $t(v)$ çıktı aktivasyonları uygular: ileri KL için birim fonksiyon, ters KL ($t < 0$) için $-e^{-v}$ ve Jensen–Shannon ($t < \log 2$) için $\log 2 - \mathrm{softplus}(-v)$.

<!--en:5d940e57-->
- **Genel göreceli ıraksamalar:** :citet:`Jolicoeur-Martineau.2020`, göreceli eşleştirme amacının (:numref:`sec_gan_relativistic`) kalibre edilmiş en uygun değerinin $\ell(0) = 0$, $\ell'(0) \neq 0$ ve $\sup_{t > 0} \ell(t) > 0$ koşullarını sağlayan her içbükey $\ell$ kazanç fonksiyonu için geçerli bir ıraksama tanımladığını ispatlar.

<!--en:83ff3113-->
- **Çift doğrusal minimaks problemleri için optimizasyon algoritmaları:** Çift doğrusal $\min_\theta \max_\psi \theta\psi$ probleminde $h$ adım büyüklüğüne sahip eşzamanlı gradyan inişi, orijine olan uzaklığı adım başına $\sqrt{1 + h^2}$ çarpanıyla büyütür. *Ekstragradyan* yöntemi :cite:`Korpelevich.1976` gradyanı ileri bakışlı bir deneme noktasında değerlendirerek $0 < h < 1$ için uzaklığı $\sqrt{1 - h^2 + h^4} < 1$ oranında daraltır. *İyimser gradyan inişi* :cite:`Daskalakis.Ilyas.Syrgkanis.ea.2018` ileri bakışı bir önceki adımın gradyanıyla yaklaştırır, negatif momentum :cite:`Gidel.Askari-Hemmat.Pezeshki.ea.2019` ise dönüşümlü güncellemeleri kararlı kılar. Bu yöntemler optimize ediciyi değiştirirken, büyük ölçekli görüntü GAN'ları bunun yerine $R_1$/$R_2$ gradyan cezalarıyla (:numref:`sec_gan_convergence`) doğrudan amaç fonksiyonunu değiştirir.

<!--en:6dbea5a1-->
## Sabit ve Öğrenilen Uyuşmazlıklar

<!--en:cef17807-->
Bir üretici eleştirmen ağı olmaksızın sabit bir iki örneklemli uzaklığa karşı doğrudan eğitilebilir mi? Üretici Moment Eşleştirme Ağları :cite:`Li.Swersky.Zemel.2015` sabit çekirdekli MMD ölçütünü (:numref:`sec_gan_objectives`) minimize eder, Örtük Maksimum Olabilirlik Tahmini (IMLE) :cite:`Li.Malik.2018` mod düşmesini önlemek için her gerçek örneği kendisine en yakın üretilen örnekle eşleştirir ve Dilimlenmiş Wasserstein üreticileri :cite:`Deshpande.Zhang.Schwing.2018` rastgele izdüşümler boyunca tek boyutlu en uygun taşıma uzaklıklarının ortalamasını alır. Ancak doğal görüntülerde piksel uzayındaki sabit çekirdekler ve rastgele izdüşümler algısal farkları yakalamakta zorlanır; bu da MMD-GAN içindeki çekişmeli çekirdek öğrenmesini motive eder :cite:`Li.Chang.Cheng.ea.2017,Binkowski.Sutherland.Arbel.ea.2018`.

<!--en:acd8039a-->
## Mimariler, Öznitelik Uzayları ve Veri Verimliliği

<!--en:cff84a2d-->
- **Mimari evrim (2015–2021):** DCGAN :cite:`Radford.Metz.Chintala.2015` ile R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` arasında mimari ilerlemeler eğitim kararlılığını ve yüksek çözünürlüklü sentezi hedefledi: aşamalı büyütme :cite:`Karras.Aila.Laine.ea.2017`, SAGAN ve BigGAN içinde spektral normalleştirme ve özdikkat :cite:`Miyato.Kataoka.Koyama.ea.2018,Zhang.Goodfellow.Metaxas.ea.2019,Brock.Donahue.Simonyan.2019` ile StyleGAN modelinin gizil eşleme ağı, stil modülasyonu/demodülasyonu ve örtüşmesiz yeniden örneklemesi :cite:`Karras.Laine.Aila.2019,Karras.Laine.Aittala.ea.2020,Karras.Aittala.Laine.ea.2021`.

<!--en:65c9d879-->
- **Öznitelik uzayları ve ölçüt tuzakları:** :citet:`Kynkaanniemi.Karras.Aittala.ea.2023`, Inception-v3 özniteliklerinin büyük ölçüde ImageNet sınıf sınırları tarafından biçimlendirildiğini, özgözetimli DINOv2 özniteliklerinin ise insan algısal yargılarıyla daha iyi örtüştüğünü gösterir :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Karras.Aittala.Kynkaanniemi.ea.2024`. Buna ek olarak örtüşmeli görüntü yeniden boyutlandırma FID değerini çarpıtabilir :cite:`Parmar.Zhang.Zhu.2022` ve sonlu örneklem FID yanlılığı modele bağlı bir eğimle $O(1/n)$ hızında ölçeklenir :cite:`Chong.Forsyth.2020`.

<!--en:4d1bda5c-->
- **Eleştirmende önceden eğitilmiş öznitelikler:** Projected GAN :cite:`Sauer.Chitta.Muller.ea.2021` ve StyleGAN-T :cite:`Sauer.Karras.Laine.ea.2023`, dondurulmuş önceden eğitilmiş görü omurgalarının üzerine hafif ayırt edici başlıklar yerleştirerek yakınsamayı hızlandırır; bu yapıldığında değerlendirme için her zaman bağımsız bir öznitelik çıkarıcı kullanılmalıdır.

<!--en:caecb887-->
- **Gradyan cezalarının maliyetini yayma:** $R_1$ ve $R_2$ eleştirmen üzerinden ikinci mertebeden geriye yayılım gerektirdiğinden StyleGAN2 cezayı yalnızca her 16 mini yığında bir hesaplar (*tembel düzenlileştirme*, :citet:`Karras.Laine.Aittala.ea.2020`); büyük video difüzyon eğitim sonrası çalışmaları ise küçük Gauss girdi sarsımları altında sonlu farklarla $R_1$ cezasını yaklaştırır :cite:`Lin.Xia.Ren.ea.2025`.

<!--en:42142a37-->
- **Sızıntısız veri artırma:** Küçük veri kümelerinde eleştirmenler eğitim görüntülerini hızla ezberler (:numref:`sec_dcgan`). Uyarlamalı Ayırt Edici Artırma (ADA) :cite:`Karras.Aittala.Hellsten.ea.2020` ve DiffAugment :cite:`Zhao.Liu.Lin.ea.2020`, hedef dağılımı bozmadan eleştirmen aşırı öğrenmesini önlemek için gradyan yolu içinde hem gerçek hem de üretilen görüntülere tersinir ve *sızıntısız* dönüşümler uygular.

<!--en:84f41cf8-->
## Koşullama, Görüntüden Görüntüye Dönüşüm ve Modern Melez Sistemler

<!--en:2a5e6f9e-->
- **Öznitelik modülasyon katmanları:** :numref:`sec_gan_conditional` içindeki kanal bazlı afin modülasyon $a(c) \odot h + b(c)$, alanyazında Koşullu Yığın Normalleştirme :cite:`De-Vries.Strub.Mary.ea.2017`, FiLM :cite:`Perez.Strub.De-Vries.ea.2018`, stil aktarımı için Uyarlamalı Örnek Normalleştirmesi (AdaIN) :cite:`Huang.Belongie.2017` ve anlamsal görüntü sentezi için uzamsal olarak değişen SPADE :cite:`Park.Liu.Wang.ea.2019` biçimlerinde karşımıza çıkar.

<!--en:d13d9eec-->
- **Eşleşmiş ve eşleşmemiş görüntüden görüntüye dönüşüm:** Pix2pix :cite:`Isola.Zhu.Zhou.ea.2017`, $L_1$ yeniden yapılandırmalarını keskinleştirmek için bir U-Net üreticisini yama düzeyinde bir ayırt ediciyle (PatchGAN) eşleştirir. CycleGAN :cite:`Zhu.Park.Isola.ea.2017` çevrim tutarlılığını ($F(G(x)) \approx x$) dayatarak dönüşümü eşleşmemiş alanlara taşır; ancak alanların entropileri farklı olduğunda çevrim tutarlı eşlemeler kaynak bilgisini yüksek frekanslı steganografik sarsımlar içine gizleyebilir :cite:`Chu.Zhmoginov.Sandler.2017`.

<!--en:900beb96-->
- **Belirteçleyiciler, az adımlı damıtım ve vokoderler:** Görsel belirteçleyicilerde (VQGAN, ViTok) çekişmeli kod çözücü kayıpları, algısal yeniden yapılandırma kalitesi uğruna piksel bazlı PSNR değerinden ödün verir :cite:`Esser.Rombach.Ommer.2021,Hansen-Estruch.Yan.Chung.ea.2025,Hansen-Estruch.Chen.Ramanujan.ea.2026`. Difüzyon damıtımında LADD :cite:`Sauer.Boesel.Dockhorn.ea.2024` (FLUX.1-schnell içinde kullanılır, :citet:`BlackForestLabs.2024`) ve SDXL-Lightning :cite:`Lin.Wang.Yang.2024` ayırt edicileri doğrudan gizil uzayda veya yama uzayında uygularken, MeanFlow :cite:`Geng.Deng.Bai.ea.2025` ve sürekli zamanlı tutarlılık modelleri :cite:`Lu.Song.2025` eleştirmensiz az adımlı regresyon amaçlarını araştırır. Konuşma sentezinde ise RAF :cite:`Lee.Choi.2026`, BigVGAN :cite:`Lee.Ping.Ginsburg.ea.2023` modelini :numref:`sec_gan_relativistic` içindeki göreceli eşleştirme amacıyla günceller.

<!--en:d598dcf4-->
- **Örtük eleştirmen olarak olabilirlik modelleri (DDO):** Doğrudan Ayırt Edici Optimizasyon :cite:`Zheng.Chen.Chen.ea.2025`, bizzat eleştirmeni log-olabilirlik oranı $D_\theta(x) = \beta \log(q_\theta(x) / q_{\textrm{ref}}(x))$ biçiminde parametreleyerek bir olabilirlik veya difüzyon modeli olan $q_\theta$ ağını dondurulmuş referans kopya $q_{\textrm{ref}}$ karşısında ince ayara tabi tutar ve ayrı bir ayırt edici ağına duyulan ihtiyacı ortadan kaldırır (Alıştırma :exref:`ex_adversarial-losses-ddo-plays-log-loss`).

<!--en:78ea4de4-->
[Tartışmalar](https://d2l.discourse.group/t/36874)
