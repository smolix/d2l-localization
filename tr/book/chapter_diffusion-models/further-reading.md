<!--en:7902ddfd-->
# İleri Okuma

<!--en:243f93d1-->
Bu bölüm; bu bölümde geliştirilen yöntemleri genişleten monografileri, öğretici kaynakları, referans gerçekleştirimleri ve birincil literatürü bir araya getirir.

<!--en:21b2a03a-->
## Monografiler, Dersler ve Kod

<!--en:08face5d-->
- [*The Principles of Diffusion Models*](https://arxiv.org/abs/2510.21890) :cite:`Lai.Song.Kim.ea.2025` difüzyon modellerini varyasyonel, skor tabanlı ve akış tabanlı yollar boyunca türetir ve bunların nerede buluştuğunu gösterir.

<!--en:7dd3f191-->
- MIT 6.S184 dersinin [ders notları, dersleri ve laboratuvar çalışmaları](https://diffusion.csail.mit.edu/) :cite:`Holderrieth.Erives.2025` akış eşleştirmeyi, gizil difüzyon Transformer'larını ve ayrık difüzyonu kapsar.

<!--en:7224b94e-->
- [*Diffusion Meets Flow Matching*](https://diffusionflow.github.io/) :cite:`Gao.Hoogeboom.Heek.ea.2024`, DDIM ile Euler akış eşleştirme örnekleyicisinin bir çizelge yeniden ölçeklemesi altında eşdeğer olduğunu etkileşimli şekillerle gösterir.

<!--en:94286aad-->
- [*Flow Matching Guide and Code*](https://arxiv.org/abs/2412.06264) :cite:`Lipman.Havasi.Holderrieth.ea.2024` ve [kütüphanesi](https://github.com/facebookresearch/flow_matching), :numref:`sec_diffusion-gaussian-paths` için eksiksiz ispatlar ve referans kod sağlar.

<!--en:ecb3c42c-->
- [*Step-by-Step Diffusion*](https://arxiv.org/abs/2406.08929) :cite:`Nakkiran.Bradley.Zhou.ea.2025`, belirlenimci ve stokastik örnekleyicileri (:numref:`sec_diffusion-integration` ve :numref:`sec_diffusion-samplers`) stokastik analiz kullanmadan temel olasılık kuramından türetir.

<!--en:292b57c7-->
- Sander Dieleman'ın [blog yazıları](https://sander.ai/); frekans uzayında gürültü gidermeyi :cite:`Dieleman.2024`, gizil temsilleri :cite:`Dieleman.2025`, akış haritalarını :cite:`Dieleman.2026` ve dil için sürekli ile ayrık difüzyon karşılaştırmasını :cite:`Dieleman.2026b` inceler.

<!--en:f4863c1d-->
- Referans gerçekleştirimler arasında [resmî DDPM deposu](https://github.com/hojonathanho/diffusion) :cite:`ho2020denoising`, [Score SDE deposu](https://github.com/yang-song/score_sde_pytorch) :cite:`song2021score` ve [MDLM deposu](https://github.com/kuleshov-group/mdlm) :cite:`Sahoo.Arriola.Schiff.ea.2024` yer alır.

<!--en:c50e15d7-->
- [*Deep Generative Models* dersi](https://kuleshov-group.github.io/dgm-website/) :cite:`Kuleshov.2023`, Yang Song'un [skor tabanlı öğreticisi](https://yang-song.net/blog/2021/score/) :cite:`Song.2021`, Lilian Weng'in [*What Are Diffusion Models?*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) yazısı :cite:`Weng.2021` ve :citet:`Luo.2022`, skor eşleştirme ile varyasyonel difüzyon üzerine erişilebilir derlemeler sunar.

<!--en:bad89039-->
Beş birincil makale özellikle temel niteliktedir: :citet:`Karras.Aittala.Aila.ea.2022` (EDM) örnekleyiciyi, önkoşullandırmayı ve gürültü çizelgesini birbirinden ayırır; :citet:`Esser.Kulal.Blattmann.ea.2024` (Stable Diffusion 3) doğrultulmuş akışı çok kipli difüzyon Transformer'larıyla birleştirir; :citet:`Lu.Zhou.Bao.ea.2025` (DPM-Solver++) kılavuzlama altında yüksek mertebeli çözücüleri inceler; :citet:`Lu.Song.2025` (sCM) sürekli zamanlı tutarlılık modellerini büyük ölçekte kararlı hale getirir ve :citet:`Sahoo.Arriola.Schiff.ea.2024` (MDLM) maskeli ayrık difüzyonun temiz bir formülasyonunu verir. Komşu konular :numref:`sec_gan-further-reading` (çekişmeli ve dağılım eşleştirmeli damıtma, FID değerlendirmesi) ile :numref:`sec_mdl-dynamics-further-reading` (üstel integratörler, skor hatası sınırları ve Schrödinger köprüleri) içinde yer alır.

<!--en:0bde3a80-->
## Enerji Tabanlı Modeller ve Skor Eşleştirme

<!--en:358d6d8c-->
**Enerji tabanlı modellerin eğitimi.** :citet:`Song.Kingma.2021` normalleştirilmemiş yoğunluklar için maksimum olabilirlik eğitimini tarar. Karşılaştırmalı ıraksama kısa MCMC zincirlerini veride ilkler :cite:`Hinton.2002` ve bu da ayrılmış modlar arasında karışmayı engeller (:numref:`sec_diffusion-denoising`); kalıcı karşılaştırmalı ıraksama ise parametre güncellemeleri boyunca zincir durumlarını korur :cite:`Tieleman.2008,Du.Mordatch.2019`.

<!--en:2edb1f15-->
**Gürültü karşılaştırmalı tahmin.** Normalleştiriciyi türev yoluyla ortadan kaldırmak yerine :citet:`Gutmann.Hyvarinen.2012` onu öğrenilebilir bir parametre olarak ele alır ve modeli bilinen bir gürültü dağılımına karşı lojistik regresyonla eğitir.

<!--en:49172c91-->
**Skor eşleştirmenin sınırları.** Düşük yoğunluklu vadiler boyunca Fisher ıraksamasının mod ağırlıklarına körlüğü (:numref:`sec_diffusion-denoising`) :citet:`Wenliang.Kanagawa.2020` tarafından incelenir ve :citet:`Koehler.Heckett.Risteski.2022` izoperimetrik sabitler aracılığıyla skor eşleştirmenin istatistiksel verimliliğini sınırlar.

<!--en:843ff3c7-->
**Gürültü merdiveni sezgiselleri.** :citet:`Song.Ermon.2020`, geometrik gürültü merdivenleri (:numref:`sec_diffusion-gaussian-paths`) için dört uygulamalı kural vermiştir: maksimum gürültü ölçeğini eğitim noktaları arasındaki maksimum ikili uzaklığa ayarlamak, komşu düzeyleri yüksek olasılıklı kabukları örtüşecek kadar yakın seçmek (:numref:`sec_diffusion-gaussian-paths` içindeki Alıştırma :exref:`ex_gaussian-paths-ladder-spacing`), Langevin adım büyüklüğünü ayarlamak ve ağırlıklara üstel hareketli ortalama uygulamak.

<!--en:43c71512-->
**Ampirik Bayes.** Tweedie formülü ampirik Bayes tahmininde doğdu :cite:`Robbins.1956` ve :citet:`Efron.2011` yüksek boyutlu tahminde seçim yanlılığını düzeltmek üzere kullanımını yaygınlaştırdı.

<!--en:6b534ab1-->
## Görüntü Ağları ve Kılavuzlama

<!--en:f06c3c9d-->
**Büyük ölçekte U-Net mimarileri.** :citet:`Dhariwal.Nichol.2021` (ADM), DDPM U-Net mimarisini çok çözünürlüklü dikkat, artık yeniden örnekleme ve uyarlanabilir grup normalleştirmesiyle zenginleştirdi. :citet:`Karras.Aittala.Lehtinen.ea.2024` (EDM2), etkinleştirme ve ağırlık büyüklüklerini korumak üzere U-Net ağını yeniden tasarladı ve dönemsel denetim noktalarından sonradan EMA yeniden oluşturmayı tanıttı.

<!--en:6f1d843b-->
**Doygunluksuz kılavuzlama.** Büyük kılavuzlama ölçekleri piksel yoğunluklarını doygunluğa ulaştırabilir (:numref:`sec_diffusion-images` içindeki Alıştırma :exref:`ex_image-diffusion-thresholding`). :citet:`Sadat.Hilliges.Weber.2025`, kılavuzlama güncellemesini koşullu öngörüye paralel ve dik bileşenlere ayırır; doygunluğu önlemek için paralel bileşeni sönümler.

<!--en:8ecba538-->
**Uzamsal koşullandırma.** ControlNet :cite:`Zhang.Rao.Agrawala.2023`, sıfırda ilklenmiş katmanlarla bağlanan eğitilebilir bir kodlayıcı kopyası kullanarak önceden eğitilmiş bir metinden görüntüye modelini uzamsal haritalar (kenarlar, derinlik, poz) üzerine koşullandırır.

<!--en:d3bea0c1-->
## Değerlendirme, Ezberleme ve Genelleme

<!--en:a8fd78b6-->
**İstem hizalaması.** Fréchet uzaklığı isteme bağlılığı değil dağılımsal benzerliği ölçtüğünden CLIPScore :cite:`Hessel.Holtzman.Forbes.ea.2021` ortak bir gömme uzayında görüntü-altyazı benzerliğini ölçerken, GenEval :cite:`Ghosh.Hajishirzi.Schmidt.2023` bir nesne algılayıcıyla nesne sayılarını, konumlarını ve niteliklerini doğrular.

<!--en:26873971-->
**Ezberleme.** :citet:`Carlini.Hayes.Nasr.ea.2023` büyük metinden görüntüye modellerinden eğitim görüntülerinin neredeyse kopyalarını çıkarır ve :citet:`Biroli.Bonnaire.deBortoli.ea.2024` ters süreçte sınıfa bağlanmaya (türleşme) ve eğitim noktası ezberlemesine (çökme) karşılık gelen ayrı dinamik rejimler belirler.

<!--en:f95f5085-->
**Gürültü gidericilerin genellemesi.** Gürültü giderme amacının tam deneysel minimize edicisi sonlu bir eğitim kümesini ezberlese de :citet:`Bertrand.Gagneux.Massias.ea.2025` hedef gürültüsünün tek başına genellemeyi açıklamadığını gösterir. Ayrık altkümeler üzerinde eğitilen gürültü gidericiler büyük ölçüde evrişimli yerellik ve eşdeğişim tarafından yönetilen :cite:`Kamb.Ganguli.2025` neredeyse özdeş skor alanları öğrenir :cite:`Kadkhodaie.Guth.Simoncelli.ea.2024`; bir derleme için :citet:`Massias.Bertrand.2026` çalışmasına bakınız.

<!--en:d29b7e35-->
## Örnekleyiciler, Düzenleme ve Ters Problemler

<!--en:f945cc79-->
**Kılavuzlamalı örnekleme için çözücüler.** Büyük kılavuzlama ölçekleri yüksek mertebeli gürültü öngörme çözücülerini kararsızlaştırır (:numref:`sec_diffusion-samplers` içindeki Alıştırma :exref:`ex_samplers-dpm-solver`). DPM-Solver++ :cite:`Lu.Zhou.Bao.ea.2025` bunun yerine çok adımlı güncellemeleri temiz görüntü tahmini cinsinden parametrelendirir ve UniPC :cite:`Zhao.Bai.Rao.ea.2023` sıfır ek maliyetli bir düzeltici adımı ekler.

<!--en:278a52df-->
**ODE çözücülerinde stokastiklik.** :citet:`Karras.Aittala.Aila.ea.2022` her Heun adımından önce az miktarda gürültü enjekte ederken Restart örneklemesi :cite:`Xu.Deng.Cheng.ea.2023` birikmiş ayrıklaştırma hatasını daraltmak için belirlenimci ODE integrasyonunu daha büyük ileri gürültü sıçramalarıyla dönüşümlü olarak çalıştırır.

<!--en:c02f2f27-->
**Tam tersine çevirme.** DDIM tersine çevirmesi (:numref:`sec_diffusion-samplers`) sınıflandırıcısız kılavuzlama altında ayrıklaştırma hatası biriktirdiğinden boş metin tersine çevirmesi :cite:`Mokady.Hertz.Aberman.ea.2023` kılavuzlamasız bir yörünge çevresinde koşulsuz gömmeyi optimize ederken EDICT :cite:`Wallace.Gokul.Naik.2023` tam tersinirlik için eşleşmiş afin dönüşümler kullanır.

<!--en:d5ace9b1-->
**Yeniden eğitimsiz ters problemler.** Bulanıklık giderme veya süper çözünürlük gibi doğrusal ters problemler için Difüzyon Sonsal Örneklemesi (DPS) :cite:`Chung.Kim.Mccann.ea.2023` ölçüm olabilirliği gradyanını $\hat{\mathbf{x}}_0(\mathbf{x}_t)$ sonsal ortalamasında yaklaşıklarken DDRM :cite:`Kawar.Elad.Ermon.ea.2022` ölçüm işlecinin tayfsal bölgesinde çalışır.

<!--en:01e8f000-->
## Çizelgeler, Ağırlıklandırma ve Olabilirlik

<!--en:d3bf9c07-->
**Öğrenilmiş ters varyanslar.** Kosinüs çizelgesinin yanı sıra (:numref:`sec_diffusion-gaussian-paths`) :citet:`Nichol.Dhariwal.2021`, ters varyansı varyasyonel sınır üzerinde eğitilen ve $\tilde\beta_k$ ile $\beta_k$ arasında öğrenilen bir aradeğerleme olarak parametrelendirir.

<!--en:ad9f0f6f-->
**Min-SNR ağırlıklandırması.** :citet:`Hang.Gu.Li.ea.2023`, düşük gürültülü adımların gradyan güncellemelerine baskın çıkmasını önlemek için temiz görüntü karesel hatasını $\min(\mathrm{SNR}_t, \gamma)$ ile ağırlıklandırır (eşdeğer biçimde gürültü hatasını $\min(1, \gamma e^{-\lambda})$ ile ağırlıklandırır).

<!--en:189c8f12-->
**Olabilirlik optimizasyonu.** Varyasyonel difüzyon modelleri (VDM) :cite:`Kingma.Salimans.Poole.ea.2021` ELBO tahmin edicisinin varyansını minimize etmek üzere gürültü çizelgesini optimize eder; :citet:`Song.Durkan.Murray.ea.2021` sürekli zamanlı skor eşleştirme için olabilirlik ağırlıklandırma çizelgesini türetir ve :citet:`Zheng.Lu.Chen.ea.2023` olasılık akışı ODE'si için tam olabilirlik eğitimini ve değerlendirmesini iyileştirir.

<!--en:6e0a285c-->
## Gizil Temsiller, Metin ve Video

<!--en:2b27eb53-->
**Metin koşullandırması.** Büyük metinden görüntüye modelleri çapraz dikkat (:numref:`sec_diffusion-latent`) veya ortak görüntü-metin özdikkati :cite:`Esser.Kulal.Blattmann.ea.2024` aracılığıyla dondurulmuş CLIP :cite:`radford2021learning` ya da T5 :cite:`raffel2020exploring` metin kodlayıcıları üzerine koşullandırır; :citet:`saharia2022photorealistic` metin kodlayıcısını ölçeklemenin istem hizalamasını U-Net ağını ölçeklemekten daha fazla iyileştirdiğini gösterdi.

<!--en:e46427f5-->
**Temsil hizalaması ve otokodlayıcılar.** REPA :cite:`Yu.Kwak.Jang.ea.2025`, ara gizli durumları önceden eğitilmiş bir görü kodlayıcısıyla hizalayarak gizil DiT eğitimini hızlandırır. Derin Sıkıştırmalı Otokodlayıcılar (DC-AE) :cite:`Chen.Cai.Chen.ea.2025` uzamsal alt örneklemeyi $8\times$ ötesine çıkarırken, temsil otokodlayıcıları :cite:`Zheng.Ma.Tong.ea.2026` dondurulmuş bir anlamsal kodlayıcıyı (örneğin DINO) öğrenilmiş bir kod çözücüyle eşleştirir.

<!--en:f2481849-->
**Video üretimi.** Video difüzyon modelleri üç boyutlu uzay-zamansal otokodlayıcılar ile uzay ve zaman üzerinde çarpanlarına ayrılmış ya da ortak dikkat uygular :cite:`Ho.Salimans.Gritsenko.ea.2022,Blattmann.Dockhorn.Kulal.ea.2023,Polyak.Zohar.Brown.ea.2024`.

<!--en:0456db4f-->
## Az Adımlı Üretim

<!--en:90de5be8-->
**Aşamalı damıtma ve kılavuzlama damıtması.** Aşamalı damıtma :cite:`Salimans.Ho.2022` bir öğretmenin adım sayısını yinelemeli olarak yarıya indirir ve düşük sinyal-gürültü oranında sayısal kararlılık için $\mathbf{v}$-öngörüsünü tanıttı. :citet:`Meng.Rombach.Gao.ea.2023`, sınıflandırıcısız kılavuzlamayı $\gamma$ kılavuzlama ölçeğine koşullu tek bir geçişe damıtır.

<!--en:510cb2e1-->
**Büyük ölçekte tutarlılık ve akış haritaları.** İyileştirilmiş tutarlılık eğitimi (iCT) :cite:`Song.Dhariwal.2024` ayrık zamanda öğretmeni ortadan kaldırırken sCM :cite:`Lu.Song.2025` trigonometrik yollar ve teğet normalleştirmesi kullanarak sürekli zamanlı tutarlılık eğitimini ImageNet ölçeğinde kararlı hale getirir. İyileştirilmiş MeanFlow :cite:`Geng.Lu.Wu.ea.2026` doğrudan anlık hızlar üzerine regresyon yapar ve :citet:`Boffi.Albergo.VandenEijnden.2025` Euler, Lagrange ve bileşimsel akış haritası özdeşlikleri boyunca özdamıtmayı inceler.

<!--en:cc839eee-->
## Ayrık Difüzyon

<!--en:ccc7c374-->
**Alternatif çekirdekler ve yeniden maskeleme.** Ayrık akış eşleştirme :cite:`Gat.Remez.Shaul.ea.2024`, simpleks üzerindeki olasılık yolları aracılığıyla ayrık üretimi formüle eder. Birörnek bozulma çekirdekleri belirteçlerin herhangi bir adımda düzeltilmesine olanak tanır ve :citet:`Sahoo.Deschenaux.Gokaslan.ea.2025` birörnek ayrık difüzyonu eşiklenmiş Gauss difüzyonuna bağlar. ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025` yutucu difüzyona yeniden maskelemeyi ekler ve :citet:`Kim.Shah.Kontonis.ea.2025` Sudoku gibi akıl yürütme görevlerinde güvene göre sıralı maske kaldırmanın güçlü etkisini gösterir.

<!--en:badadf1b-->
**Difüzyon dil modelleri.** LLaDA :cite:`Nie.Zhu.You.ea.2025` sıfırdan 8 milyar parametreli maskeli bir difüzyon dil modeli eğitirken Dream :cite:`Ye.Xie.Zheng.ea.2025` otoregresif bir denetim noktasından ilklenir. Blok difüzyonu :cite:`Arriola.Gokaslan.Chiu.ea.2025` bloklar arasında otoregresif üretimi bloklar içinde paralel difüzyonla birleştirir ve Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` KV önbelleği yeniden kullanımını (:numref:`sec_kv-cache`) ekler. :citet:`Zheng.Chen.Mao.ea.2025`, 32 bitlik Gumbel-maksimum örneklemesinin örnekleme sıcaklığını yapay olarak düşürdüğü ve örnek entropisi pahasına raporlanan üretici şaşkınlığı olduğundan daha iyi gösterdiği konusunda uyarır.

<!--en:224e09cf-->
## Eğitim Sonrası ve Görü ile Metnin Ötesindeki Uygulamalar

<!--en:6f051c20-->
**Pekiştirmeli öğrenme ve tercih optimizasyonu.** DDPO :cite:`Black.Janner.Du.ea.2024` ve Flow-GRPO :cite:`Liu.Liu.Liang.ea.2025`, difüzyon ve akış modellerinin stokastik ters geçişlerine politika gradyanı güncellemeleri (:numref:`sec_rl_sequences`) uygular. Diffusion-DPO :cite:`Wallace.Dang.Rafailov.ea.2024`, hesaplanması güç model log-olabilirliği yerine difüzyon ELBO sınırını koyarak doğrudan tercih optimizasyonunu uyarlar.

<!--en:aafea46a-->
**Ses, robotik ve proteinler.** DiffWave :cite:`Kong.Ping.Huang.ea.2021` difüzyonu ham ses dalga biçimlerine uygular. Difüzyon politikaları :cite:`Chi.Feng.Du.ea.2023`, doğrudan MSE politika regresyonunun mod ortalaması alma başarısızlığından kaçınarak görsel gözlemlere koşullu çok modlu robot eylem yörüngelerini modeller. Çok kipli protein modelleri :cite:`Campbell.Yim.Barzilay.ea.2024` sürekli üç boyutlu atom koordinatlarını ve ayrık amino asit dizilerini birlikte difüzyona uğratır.

<!--en:f75d086a-->
[Tartışmalar](https://d2l.discourse.group/t/36894)
