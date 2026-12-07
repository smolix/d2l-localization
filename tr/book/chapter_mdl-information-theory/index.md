<!--en:e436e849-->
# Bilgi Teorisi ve Iraksamalar

<!--en:6ef8edf1-->
Bu kitaptaki modellerin büyük çoğunluğu bir çapraz entropi kaybı en küçüklenerek eğitilir: bu kayıp, gözlenen sonuçlara yüksek olasılık atama yönündeki sezgisel hedefi gradyan inişi için düzgün bir amaç fonksiyonuna dönüştürür. Peki bu kayıp sayısı gerçekte neyi ölçer? Bir dil modeli karakter başına 1.2 nat raporladığında bu değer en fazla ne kadar düşebilir ve çapraz entropiyi bir değişimsel otokodlayıcının KL cezasıyla ya da bir çekişmeli üretici ağın eleştirmeniyle değiştirdiğimizde neyi karşılaştırıyor oluruz?

<!--en:666cb776-->
Claude Shannon 1948 yılında bir mesajın gürültülü bir hattan ne kadar verimli geçebileceğini araştırırken bu soruları yanıtladı. Öngörülemezlik ölçüsü olan *entropi*, hiçbir modelin çapraz entropisinin altına inemeyeceği kesin tabanı belirler (:numref:`subsec_info_theory_basics`). Bunun üç sonucu derin öğrenmenin tamamına yayılır. Birincisi, çapraz entropi veri entropisini veriden modele doğru ölçülen *KL ıraksaması* kadar aşar ve bu fark yalnızca ikisi eşleştiğinde sıfırlanır. İkincisi, bir modelin bit cinsinden toplam kaybı en fazla iki bitlik ek yük farkıyla tam anlamıyla sıkıştırılmış bir dosya boyutudur; bu da dil modeli şaşkınlığına (:numref:`subsec_perplexity`) doğrudan işlemsel bir anlam kazandırır. Üçüncüsü, öğrenilmiş eleştirmenler ıraksamalar ve paylaşılan bilgi üzerinde yalnızca alt sınırlar sağlar: karşıtsal öğrenmede $N$ aday arasından doğru eşini bulmak en fazla $\log N$ nat belgeleyebilir ve zayıf çekişmeli eleştirmenler (:numref:`sec_gan_objectives`) birbirinden uzak dağılımları yakınmış gibi gösterebilir.

<!--en:75196a36-->
Bu bölüm üç kısım halinde ilerler. İlk kısım entropi ile çapraz entropiyi geliştirir (:numref:`sec_mdl-information_theory`) ve log-kaybı doğrudan kayıpsız sıkıştırma ile şaşkınlığa bağlar (:numref:`sec_mdl-coding-compression`). İkinci kısım yoğunluk oranına dayalı ıraksamaların kritik bir açmazını ele alır (:numref:`sec_mdl-divergences-distances`): model örnekleri veriyle örtüşmediğinde KL ıraksar ve sınırlı $f$-ıraksamaları sıfır gradyanla doyuma ulaşır. Düzgün test fonksiyonlarının beklentilerini veya optimal taşıma maliyetlerini karşılaştırmak (:numref:`sec_mdl-test-functions-transport`) bilgilendirici gradyanları geri kazandırırken, log-yoğunluk eğimlerini eşleştirmek (:numref:`sec_mdl-scores`) hesaplanması zor bölüşüm fonksiyonlarına gerek kalmadan normalleştirilmemiş modelleri karşılaştırır. Üçüncü kısım karşılıklı bilgi, veri işleme, Fano eşitsizliği ve bilgi darboğazı (:numref:`sec_mdl-mutual-information`) üzerinden rastgele değişken çiftlerini inceler ve örneklem tabanlı tahmin ile InfoNCE (:numref:`sec_mdl-mi-estimation`) ile doruğa ulaşır; taşıma ve skor bölümlerini :numref:`chap_gans` ve :numref:`chap_diffusion` sonrasına bırakmak isterseniz :numref:`sec_mdl-information_theory` sonrasında bu son iki bölüm kendi içinde bütünlüklü olarak okunabilir.

<!--en:6168ab04-->
Jensen eşitsizliği (:numref:`chap_mdl-optimization`), koşullu dağılımlar ve maksimum olabilirlik (:numref:`chap_mdl-probability-statistics`) konularına aşinalık varsayıyoruz. Hata düzeltici kodlar, Kolmogorov karmaşıklığı ve bilgi geometrisi :numref:`sec_mdl-information-theory-further-reading` içinde gözden geçirilir.

<!--en:bb63df72-->
Bilgi Teorisi ve Iraksamalar<br>**entropi · çapraz entropi · kaynak kodlaması · f-ıraksamaları · optimal taşıma · skorlar · karşılıklı bilgi**

<!--en:a1b635eb-->
::: {.slide title="Modelleri Neden Çapraz Entropi ile Eğitiriz?"}

<!--en:d19f72f6-->
[§{num:chap_mdl-information-theory} Numaralı Bölümün Temel Soruları]{.kicker}

<!--en:4220ee9e-->
- **Bir kayıp sayısı neyi ölçer?** Her çapraz entropi kaybı indirgenemez bir veri tabanı ile negatif olmayan bir ıraksama farkına ayrışır: $\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q) \ge H(P)$.

<!--en:f8366967-->
- **Log-kayıp neden doğrudan bir dosya boyutudur?** Aritmetik kodlama, $q(x_i \mid x_{<i})$ altında $n$ sembolü $n\,\textrm{CE}_2(P, Q) + 2$ bite sıkıştırır.

<!--en:0ba6ec15-->
- **KL patladığında ne yapılır?** Optimal taşıma ($W_1$), çekirdek MMD ve skor eşleştirme, dağılımları yalnızca örneklemler veya eğimler üzerinden karşılaştırır.

<!--en:7eb76565-->
::: {.slide title="Her Uygulayıcının Bilmesi Gereken Üç Temel Teorem"}

<!--en:787799c2-->
[Temel Matematiksel Dayanaklar]{.kicker}

<!--en:5e149f89-->
- **Gibbs eşitsizliği (§{sec_mdl-information_theory}):** $D_{\textrm{KL}}(P \| Q) \ge 0$ ($= 0 \iff P = Q$), dolayısıyla hiçbir sınıflandırıcı $H(Y \mid X)$ koşullu etiket entropisinin altına inemez.

<!--en:5c3a99c4-->
- **Kaynak kodlaması (§{sec_mdl-coding-compression}):** Kraft eşitsizliği ($\sum_i 2^{-\ell_i} \le 1$) ve aritmetik kodlama, her nedensel LLM'yi kayıpsız bir sıkıştırıcıya dönüştürür.

<!--en:efa94483-->
- **Değişimsel eleştirmenler (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-mi-estimation}):** $f$-GAN ve InfoNCE, örneklemlerden ıraksamalar ve karşılıklı bilgi için alt sınır üretir; InfoNCE sınırı $N$ yığın büyüklüğünde en fazla $\log N$ nat değerine ulaşır.

<!--en:6045bd7e-->
::: {.slide title="§{num:chap_mdl-information-theory} Numaralı Bölümün Yol Haritası: Birbirine Bağlı Yedi Bölüm"}

<!--en:00be04d1-->
[Bölüm Mimarisi]{.kicker}

<!--en:466fc526-->
- **İzlek 1: Log-kayıp, kodlama ve şaşkınlık (§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}):** Öz-bilgi, Shannon entropisi, Gibbs tabanı, etiket yumuşatma, damıtma, Kraft eşitsizliği, aritmetik kodlama, MDL, AEP ve şaşkınlık.

<!--en:c2ba23fe-->
- **İzlek 2: Iraksamalar, taşıma ve skorlar (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}):** $f$-ıraksamaları, Pinsker eşitsizliği, $f$-GAN, IPM'ler, çekirdek MMD, Wasserstein $W_1$, Sinkhorn OT, Stein özdeşliği, skor eşleştirme ve KSD.

<!--en:69a456db-->
- **İzlek 3: Bağımlılık ve karşıtsal sınırlar (§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}):** Karşılıklı bilgi, veri işleme eşitsizliği, Fano eşitsizliği, bilgi darboğazı, KSG komşuları, McAllester-Stratos tavanı ve InfoNCE.

<!--en:c98d44c1-->
::: {.slide title="Erişim Biçimine Göre Dağılım Karşılaştırması Seçimi"}

<!--en:34675d55-->
[Pratik Karar Rehberi]{.kicker}

<!--en:03a980b7-->
- **Normalleştirilmiş yoğunluk $q_{\boldsymbol{\theta}}(\mathbf{x}) > 0$:** Maksimum olabilirlik yoluyla **ileri KL** $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$ değerini en küçükleyin (mod kapsayıcı).

<!--en:98fc89e4-->
- **Hesaplanabilir $q_{\boldsymbol{\theta}}$ ile normalleştirilmemiş hedef $\tilde{p}(\mathbf{z}, \mathbf{x})$:** Değişimsel çıkarım / ELBO yoluyla **ters KL** $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$ değerini en küçükleyin (mod arayıcı).

<!--en:c8340f17-->
- **Örtük örnek üreteci veya EBM:** Yalnızca örnek üreten modeller için **çekirdek MMD** / **Wasserstein $W_1$**, yalnızca $-\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}$ skoru hesaplanabilir olduğunda ise **Fisher ıraksaması** / **KSD** kullanın.

<!--en:0abd062d-->
::: {.slide title="Sürekli Kıyas Testleri ve Çalışma İzlekleri"}

<!--en:2aa2f8db-->
[Bu Bölüm Nasıl Okunmalı]{.kicker}

<!--en:8e50e6b0-->
Bu bölümdeki her kuramsal sınır somut, yeniden üretilebilir kıyas testleri üzerinde sınanır:

<!--en:7076359f-->
- **Ayrık kıyas testleri:** $(\tfrac12, \tfrac14, \tfrac18, \tfrac18)$ ikili kesirli kaynağı, $P = (0.6, 0.3, 0.1)$ ile $Q = (0.2, 0.5, 0.3)$ asimetrik çifti, ters çevrilen bit ($\delta = 0.1$) ve *The Time Machine* metninin karakter düzeyinde sıkıştırılması.

<!--en:3fb67706-->
- **Sürekli kıyas testleri:** $\mathcal{N}(0, 1)$ karşısında ötelenmiş ve varyansı ölçeklenmiş $\mathcal{N}(d, \sigma^2)$ Gauss dağılımları, iki modlu Gauss karışımları ($70/30$ oranlı) ve $\rho = 0.9$ ile $\rho = 0.99$ korelasyonlu iki değişkenli Gauss çifti.

<!--en:832e47e3-->
- **Üç modüler izlek:**
  1. **Log-kayıp ve dil modelleri (§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}):** Gözetimli öğrenme ve şaşkınlık için baştan sona doğrudan okuyun.
  2. **Üretici modelleme karşılaştırmaları (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}):** GAN'lar, akış eşleştirme ve difüzyon modelleri için temel arka plan.
  3. **Bağımlılık ve karşıtsal öğrenme (§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}):** §{sec_mdl-information_theory} sonrasında kendi içinde bütünlüklüdür; VAE'ler, SimCLR ve CLIP için doğrudan okuyun.
