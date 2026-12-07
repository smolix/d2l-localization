<!--en:98cdb6cb-->
# Difüzyon Modelleri

<!--en:ae2dba21-->
:numref:`chap_gans` içindeki çekişmeli üreticiler ikinci bir ağa, bir ayırt edici ya da eleştirmene ihtiyaç duyuyordu; çünkü gürültüyü veriye eşleyen bir üreticinin doğrudan bir regresyon hedefi yoktur. Difüzyon ve akış eşleştirme modelleri, her eğitim örneğini kademeli olarak Gauss gürültüsüyle bozarak doğrudan bir regresyon hedefi inşa eder. Küçük bir Gauss gürültü adımını tersine çevirmek, gürültülü gözlem verildiğinde temiz verinin koşullu beklentisini tahmin etmeyi gerektirir.

<!--en:0904a9bc-->
Bu bakış açısı üç araştırma kolunu birleştirir: denge dışı termodinamik ve gürültü giderici difüzyon olasılıksal modelleri (DDPM) (:cite:`sohl2015deep,ho2020denoising`), skor tabanlı üretici modelleme (:cite:`song2019generative,song2021score`) ve akış eşleştirme veya stokastik aradeğerleyiciler (:cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023`). Her üç formülasyonda da tek bir sinir ağı her $t \in [0, 1]$ gürültü düzeyinde temiz veriyi (ya da eşdeğer olarak eklenen gürültüyü, $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$ skorunu veya yol üzerindeki hızı) tahmin etmeyi öğrenir ve sayısal bir örnekleyici bu tahminleri $t = 1$ anındaki saf gürültüden $t = 0$ anındaki veriye geri tümleştirir.

<!--en:d29c91cc-->
Çekişmeli minimaks amacının yerine regresyon koymak GAN'ların üç kısıtını çözer: eğitim yalnızca karesel hatayla optimize edilen tek bir ağ gerektirir, ağırlıklı regresyon kaybı log-olabilirlik üzerinde varyasyonel bir sınır (ve olasılık akışı ODE'si aracılığıyla tam log-olabilirlik) sağlar ve olabilirlik amacı düşürülen kipleri cezalandırır. Bu bölüm boyunca varsayılan formülasyonumuz, varyans koruyan yol üzerindeki DDPM gürültü tahmin edicisinin yanı sıra $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ doğrusal yolu boyunca hızı regrese eder (:cite:`Esser.Kulal.Blattmann.ea.2024`).

<!--en:bcfb3e03-->
İlk üç bölüm, gerçek yoğunluğun, skorun, sonsal ortalamanın ve hız alanının kapalı biçimde bilindiği iki boyutlu üç Gauss karışımı üzerinde matematiksel ve algoritmik çekirdeğin tamamını geliştirir. :numref:`sec_diffusion-images` zamana koşullu U-Net mimarisini, Fréchet uzaklığı değerlendirmesini ve sınıflandırıcısız kılavuzlamayı tanıtarak Fashion-MNIST görüntülerine geçer. İzleyen dört bölüm örnekleyiciyi (:numref:`sec_diffusion-samplers`), olabilirlik sınırını ve tasarım uzayını (:numref:`sec_diffusion-design-space`), gizil difüzyonu ve Transformer omurgalarını (:numref:`sec_diffusion-latent`) ve akış haritaları üzerinden az adımlı damıtımı (:numref:`sec_diffusion-few-step`) inceler. Son olarak :numref:`sec_diffusion-discrete`, Gauss gürültüsünü belirteç maskelemeyle değiştirerek difüzyonu ayrık belirteçlere genişletir. Daha uzun matematiksel ispatlar :numref:`chap_mdl-dynamics` içinde yer alır; dış öğreticiler, dersler ve referans gerçekleştirimler ise :numref:`sec_diffusion-further-reading` altında toplanmıştır.

<!--en:ff904380-->
Difüzyon ve Akış Tabanlı Üretici Modeller<br>**gürültü giderme ve skorlar · Gauss olasılık yolları · ODE ve SDE tümleştirmesi · U-Net ve DiT · hızlı örnekleyiciler · ayrık maskeleme**

<!--en:76656029-->
::: {.slide title="Difüzyon Neden Çekişmeli Minimaks Oyununun Yerini Alır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:14851172-->
Rastgele gürültüyü veriye eşleyen bir üreticinin doğrudan gözetim hedefi yoktur ve bu durum GAN'ları rakip bir ayırt edici eğitmeye zorlar. Kademeli Gauss bozulması her gürültü düzeyinde açık bir regresyon hedefi yaratır:

<!--en:69e4cf4b-->
- **Tek ağlı regresyon:** Bir $\mathbf{x}_0$ eğitim örneğini $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ olarak bozmak, tek bir ağın karesel hatayla doğrudan temiz nokta, eklenen gürültü, skor veya hız üzerine regresyon yapmasını sağlar.

<!--en:d614b1a5-->
- **Tam olabilirlikler ve sınırlar:** Ağırlıklı gürültü giderme kaybı $-\log p_{\boldsymbol\theta}(\mathbf{x}_0)$ negatif log-olabilirliğini üstten sınırlarken, deterministik olasılık akışı ODE'si değişken değiştirme yoluyla tam log-yoğunluklar verir.

<!--en:9b7f684b-->
- **Kip kapsama güvencesi:** Beklenen negatif log-olabilirliği, yani $\mathbb{E}_p[-\log p_{\boldsymbol\theta}] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$ büyüklüğünü en küçüklemek herhangi bir veri kipinin düşürülmesini ağır biçimde cezalandırır.

<!--en:62dbfe0d-->
::: {.slide title="Gauss Yolları ve Paylaşılan Log-SNR Saati"}

<!--en:7dd17f06-->
[İleri Bozulma ve Zaman Uzlaşımları]{.kicker}

<!--en:3958f321-->
Bu bölümdeki her sürekli model, $t = 0$ anındaki temiz veri ile $t = 1$ anındaki standart Gauss gürültüsü $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ arasında aradeğerleme yapar:

<!--en:4e3aa045-->
- **Doğrusal yol (akış eşleştirme varsayılanı):** $\alpha_t = 1 - t$ ve $\sigma_t = t$; her eğitim çiftini sabit $\dot{\mathbf{x}}_t = \boldsymbol\epsilon - \mathbf{x}_0$ koşullu hızıyla taşır.

<!--en:e712d695-->
- **Varyans koruyan (VP) yol (DDPM):** $\alpha_t^2 + \sigma_t^2 = 1$; ayrık $T = 1{,}000$ ileri adım boyunca birim varyansı korur.

<!--en:46f3992f-->
- **Kurallı log-SNR saati:** $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$, $t = 0$ anında $+\infty$ değerinden $t = 1$ anında $-\infty$ değerine azalır; örnekleyiciler her zaman $t = 1$ anından $t = 0$ anına doğru geriye tümleştirir.

<!--en:172b8637-->
::: {.slide title="Tek Bir Sonsal Ortalama Dört Regresyon Hedefini Birleştirir"}

<!--en:75ce520f-->
[Matematiksel Çekirdek]{.kicker}

<!--en:552bed7f-->
Karesel hatayı, girdi verildiğinde koşullu beklenti en küçüklediğinden, örnek başına hedefler üzerinde eğitim yapmak $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ sonsal ortalamasını geri kazandırır:

<!--en:0c6810e1-->
- **Tweedie özdeşliği:** Temiz noktanın sonsal ortalaması ve gürültünün $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ sonsal ortalaması, $p_t$ marjinal yoğunluğunun skorunu belirler:
  $$\nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t) = -\frac{\hat{\boldsymbol\epsilon}(\mathbf{x}_t)}{\sigma_t}$$

<!--en:e7977c67-->
- **Afin hedef eşdeğerliği:** $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$ olduğundan temiz tahmin $\hat{\mathbf{x}}_0$, gürültü $\hat{\boldsymbol\epsilon}$, skor $\nabla \log p_t$ ve marjinal hız $\mathbf{u}_t = \dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$ birbirinin afin yeniden parametrelemesidir.

<!--en:e8d2cc35-->
- **Ters zamanlı tümleştirme:** Sayısal bir ODE veya SDE çözücüsü, $\mathbf{u}_t(\mathbf{x})$ alanını $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ başlangıcından $\mathbf{x}_0$ düzeyine tümleştirir.

<!--en:9f3d2260-->
::: {.slide title="Literatürdeki Zaman Uzlaşımları Arasında Dönüşüm"}

<!--en:7c962db8-->
[Difüzyon ve Akış Eşleştirme Makalelerini Okuma]{.kicker}

<!--en:19cde150-->
Difüzyon makaleleri temiz veriyi $t = 0$ anına koyarken, pek çok akış eşleştirme makalesi saati ters çevirip gürültüyü $t = 0$ anına yerleştirir:

<!--en:9dc1a6ff-->
- **Bizim uzlaşımımız (difüzyon standardı):** Temiz veri $t = 0$ ($\mathbf{x}_0$) anında, saf gürültü $t = 1$ ($\mathbf{x}_1 = \boldsymbol\epsilon$) anında durur ve üretim $t = 1$ anından $t = 0$ anına doğru tümleştirir.

<!--en:9df74f98-->
- **Akış eşleştirme makalelerini dönüştürme:** Makaledeki $t_{\textrm{FM}}$ zamanını $1 - t$ ile değiştirin, $\mathbf{x}_0^{\textrm{FM}}$ başlangıç gürültüsünü $\boldsymbol\epsilon$ ile ve $\mathbf{x}_1^{\textrm{FM}}$ hedef verisini $\mathbf{x}_0$ ile eşleyin ve her hız vektörünün işaretini ters çevirin ($\mathbf{v}_t^{\textrm{FM}} = -\mathbf{u}_{1-t}$).

<!--en:c84ca325-->
- **Log-SNR ile sağlamlık kontrolü:** Bir makaledeki $t = 0.8$ zamanının yüksek SNR ($\lambda > 0$, çoğunlukla veri) mi yoksa düşük SNR ($\lambda < 0$, çoğunlukla gürültü) mi olduğuna her zaman dikkat edin.

<!--en:7818f8e3-->
::: {.slide title="§{num:chap_diffusion} Boyunca Kullanılan Somut Kıyaslama Problemleri"}

<!--en:f3f40f68-->
[Ampirik Temellendirme]{.kicker}

<!--en:12d83417-->
Her kuramsal iddia ve mimari seçim, tam referansların veya kalibre edilmiş öznitelik ölçütlerinin bulunduğu kontrollü kıyaslamalar üzerinde sınanır:

<!--en:675e2b20-->
- **2B üç modlu Gauss karışımı (§{sec_diffusion-denoising}–§{num:sec_diffusion-integration}, §{sec_diffusion-design-space}, §{sec_diffusion-few-step}):** Tam yoğunluk, skor, sonsal ortalama, hız ve entropinin ($\approx 2.5$ nat) kapalı biçimde bilindiği $(0.5, 0.3, 0.2)$ ağırlıkları ve $s = 0.5$ genişliği.

<!--en:8cfbe205-->
- **Fashion-MNIST pikselleri ve gizilleri (§{sec_diffusion-images}–§{num:sec_diffusion-few-step}):** $[-1, 1]$ aralığında $28 \times 28$ görüntüler ve $7 \times 7 \times 4$ VAE gizilleri; sonlu örneklemli gerçek-gerçek referans tabanına karşı Fréchet uzaklığı (FD) ile değerlendirilir.

<!--en:086ba720-->
- **Ayrık belirteç dizileri (§{sec_diffusion-discrete}):** $[\textrm{M}]$ belirteç maskelemesiyle bozulmuş nicemlenmiş $32 \times 32$ ızgara çiftleri ve 784 belirteçli ikili giysiler.

<!--en:abec5550-->
::: {.slide title="§{num:chap_diffusion} Yol Haritası: Skor Eşleştirmeden Belirteçlere"}

<!--en:123f19cf-->
[Çalışma Rehberi]{.kicker}

<!--en:61afbee2-->
- **§§{sec_diffusion-denoising}–§{num:sec_diffusion-integration} temel kuram:** Gürültü giderici skor eşleştirme, Tweedie formülü, Gauss yolları ($\lambda_t$) ve ters ODE/SDE taşınımı (eğitilmiş MLP tam 2B kâhin ağırlıklarını $0.004$ hata payı içinde yakalar).

<!--en:a2ad194e-->
- **§§{sec_diffusion-images}–§{num:sec_diffusion-design-space} görüntüler, hızlı çözücüler ve tasarım uzayı:** U-Net + CFG ($\approx 90\%$ sınıf uyumu), 20-NFE Heun ve çok adımlı çözücüler, sürekli ELBO ($w(\lambda) \equiv 1$) ve EDM önkoşullandırması.

<!--en:1d327088-->
- **§§{sec_diffusion-latent}–§{num:sec_diffusion-discrete} giziller, az adımlı üretim ve ayrık belirteçler:** KL-otokodlayıcılar + `adaLN-Zero` DiT ($>10\times$ daha az FLOP), iki zamanlı akış haritası damıtımı ($2$ sıçrama $15$ Euler adımına yetişir) ve yutucu maskeli difüzyon ($0.17$ bpp).
