<!--en:42325983-->
# Olasılık ve İstatistiksel Öğrenme

<!--en:cb182177-->
Ana metin boyunca regresyon modellerini karesel hatayla ve sınıflandırıcıları çapraz entropiyle eğitiyor (:numref:`sec_linear_regression`, :numref:`sec_softmax`), sonlu test kümeleri üzerinde doğruluk değerleri raporluyor ve doğrulama puanlarını karşılaştırarak model seçiyoruz (:numref:`sec_generalization_basics`). Bu adımların her biri sonlu bir örneklemden çıkarım yapar. $13$ atışta $9$ kez tura gelen bir madeni parayı düşünün: ampirik yanlılığı $9/13 \approx 0.69$ değerindedir, oysa adil bir para bile sekiz defadan birinden fazlasında en az dokuz tura üretir. Test doğruluğu da her test örneği için bir kez atılan aynı madeni paradır ve bu bölüm, sonlu örneklemlerin ne zaman güvenilir sonuçları desteklediğini ve bizi ne zaman yanılttığını açıklayan matematiği geliştirir.

<!--en:529dfcd4-->
Örneklem belirsizliğini anlamlandırmak dört ayrı fikre dayanır: sonuçların nasıl değiştiğini betimleyen bir *dağılım*; bir örneklemi bir sayıya eşleyen ve kuramsal örneklemler arasındaki yayılımı önümüzdeki tekil örnekleme koşullandırılmış bir *sonsaldan* farklı olan bir *tahmin edici*; ve sonlu bir örneklem üzerindeki düşük hatanın ne zaman taze veri üzerinde de düşük hatayı garanti ettiğini belgeleyen bir *genelleme sınırı*.

<!--en:1003eeff-->
Bu dört fikri sırasıyla ele alıyoruz. İlk olarak sürekli yoğunlukları (:numref:`sec_mdl-random_variables`), bileşik dağılımları ve Jacobi dönüşümlerini (:numref:`sec_mdl-joint-distributions`), standart adlandırılmış dağılımları (:numref:`sec_mdl-distributions`) ve bunların doğrusal, lojistik ve softmax regresyonun neden "öngörü eksi gözlem" gradyanını paylaştığını açıklayan üstel ailedeki (:numref:`sec_mdl-exponential-family`) birleşimini kuruyoruz. Ardından :numref:`sec_mdl-statistics` hata çubuklarını, hipotez testlerini, güven aralıklarını ve bootstrap yöntemini geliştirirken, :numref:`sec_mdl-maximum_likelihood` eğitim kayıplarımızı maksimum olabilirlikten türetir ve parametre varyansını Fisher eğriliğine bağlar. Gizli değişkenler kanıt alt sınırını ve beklenti–maksimizasyon algoritmasını motive eder (:numref:`sec_mdl-latent-em-elbo`); bunu sonsalların kapalı biçimi olmadığında başvurulan Laplace, Monte Carlo, Markov zinciri Monte Carlo ve varyasyonel yaklaşıklıklar izler (:numref:`sec_mdl-bayesian-computation`). Son olarak :numref:`sec_mdl-concentration-generalization` sonlu örneklem kuyruk sınırlarını ve yüksek boyutlu kabuk yoğunlaşmasını ispatlar, :numref:`sec_mdl-generalization-bounds` bunları seçim sonrası düzgün yakınsamaya taşır (:numref:`chap_classification_generalization`) ve :numref:`sec_mdl-naive_bayes` dağılımları, yumuşatmayı ve kalibrasyonu görüntü sınıflandırma üzerinde bir araya getirir.

<!--en:97b2c763-->
:numref:`sec_prob` konularına aşina okurlar girişteki moment cebirini hızlıca gözden geçirebilir; :numref:`sec_mdl-bayesian-computation` ile :numref:`sec_mdl-naive_bayes` ise ilerideki bağımlılıkları koparmadan ilk okumada atlanabilir. Tam entropi ve ıraksama kuramı :numref:`chap_mdl-information-theory` içinde devam ederken; ölçü kuramı, zaman serileri ve parametrik olmayan uzantılar :numref:`sec_mdl-probability-statistics-further-reading` içinde taranır.

<!--en:cc62f985-->
Olasılık ve İstatistiksel Öğrenme: Belirsizlik Altında Çıkarımın Temelleri<br>**yoğunluklar ve Jacobi determinantları · üstel aileler · tahmin ve hipotez testi · MLE ve ELBO · Bayesçi hesaplama · yoğunlaşma ve genelleme**

<!--en:08c18ba1-->
::: {.slide title="Derin Öğrenme Neden İstatistiksel Temellere İhtiyaç Duyar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:8d7c7f89-->
- **Ortak madeni para örneği ($13$ atışta $9$ tura):** $\hat{\theta} = 9/13 \approx 0.692$, ancak adil bir para ($\theta = 0.5$) zamanın $13.3\%$ kadarında $\ge 9$ tura verir; tıpkı sonlu bir ayırma kümesindeki test doğruluğu gibi.

<!--en:94bc2259-->
- **İleri ve geri akıl yürütme:** *Olasılık* (§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family}) bilinen bir modeli sonuç sıklıklarına eşler; *istatistik* (§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation}) sonlu veriyi tahminlere, hata çubuklarına ve sonsallara geri eşler.

<!--en:f4b9d48f-->
- **Seçim sonrası garantiler (§{sec_mdl-concentration-generalization}–§{num:sec_mdl-generalization-bounds}):** Doğrulama çalıştırmaları arasından en iyi modeli seçmek kılık değiştirmiş çoklu hipotez testidir ve düzgün yakınsama sınırları gerektirir.

<!--en:2246f51c-->
::: {.slide title="Olasılıksal Öğrenmenin Dört Sütunu"}

<!--en:00be04d1-->
[Bölüm Mimarisi]{.kicker}

<!--en:499c9244-->
- **1. Dağılımlar ve birleşik biçim (§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family}):** Yoğunluklar, Jacobi determinantları, adlandırılmış dağılımlar ve $h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})}$ üstel ailesi.

<!--en:ab9f460e-->
- **2. Tahmin, testler ve olabilirlik (§{sec_mdl-statistics}–§{num:sec_mdl-maximum_likelihood}):** Yanlılık–varyans ödünleşimi, $p$-değerleri, güven aralıkları, KL izdüşümü olarak MLE ve Fisher bilgisi.

<!--en:f71e27f4-->
- **3. Gizil modeller ve sonsallar (§{sec_mdl-latent-em-elbo}–§{num:sec_mdl-bayesian-computation}):** Marjinal olabilirlik $\log p(\mathbf{x})$, Jensen eşitsizliği, ELBO, EM, Laplace yaklaşıklığı, VI ve MCMC.

<!--en:374da574-->
- **4. Yoğunlaşma ve genelleme (§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes}):** Chernoff/Hoeffding sınırları, yüksek $d$ kabuk geometrisi, Rademacher karmaşıklığı ve Naif Bayes.

<!--en:4311b0a9-->
::: {.slide title="Yol Haritası: Dağılımlardan Sonsallara (§{sec_mdl-random_variables}–§{num:sec_mdl-bayesian-computation})"}

<!--en:d623abd2-->
[Bölüm Rehberi (I. Kısım)]{.kicker}

<!--en:e65eaf49-->
- **§{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions} (Sürekli Analiz):** $F'(x) = p(x)$, ters dönüşüm örneklemesi $X = F^{-1}(U)$, toplam varyans yasası ve Jacobi hacim esnemesi $|\det J_g|^{-1}$.

<!--en:3b5ddc86-->
- **§{sec_mdl-distributions}–§{num:sec_mdl-exponential-family} (Katalog ve Üstel Aile):** Binomdan Poisson'a ve merkezi limit teoremi limitleri, Schur Gauss koşullaması, kümülant türevleri $\nabla A = \mathbb{E}[T]$ ve eşlenik güncellemeler.

<!--en:baaec0ef-->
- **§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation} (Çıkarım ve Gizil Değişkenler):** $\mathrm{MSE} = \mathrm{Bias}^2 + \mathrm{Var}$, eşleştirilmiş testler, bootstrap, Fisher eğriliği $nI(\theta)$, ELBO üzerinden EM ve MCMC/VI sonsalları.

<!--en:a3fcca6b-->
::: {.slide title="Yol Haritası: Garantiler ve Sentez (§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes})"}

<!--en:1bfcc6b1-->
[Bölüm Rehberi (II. Kısım)]{.kicker}

<!--en:f75f0a61-->
- **§{sec_mdl-concentration-generalization} Yoğunlaşma Eşitsizlikleri:** Chebyshev'in $1/(n\varepsilon^2)$ sınırını Chernoff/Hoeffding yoluyla $\exp(-2n\varepsilon^2)$ üstel azalımına yükseltir ve yüksek $d$ boyutlu Gauss dağılımlarının neden $\sqrt{d}$ yarıçaplı ince bir kabukta yoğunlaştığını ispatlar.

<!--en:0a4c09c1-->
- **§{sec_mdl-generalization-bounds} Genelleme Sınırları:** Model araması boyunca en kötü durum genelleme hatası $\sup_{h \in \mathcal{H}} |R(h) - \hat{R}_n(h)|$ büyüklüğünü birleşim sınırları, Rademacher karmaşıklığı ve zararsız aşırı öğrenme üzerinden sınırlar.

<!--en:72e02ec4-->
- **§{sec_mdl-naive_bayes} Naif Bayes Sınıflandırıcısı:** Kategorik/Bernoulli olabilirliklerini ve Laplace bir eklemeli yumuşatmayı uçtan uca üretici bir görüntü sınıflandırıcısında birleştirir.

<!--en:c8eafc5f-->
::: {.slide title="§{num:chap_mdl-probability-statistics} Nasıl Okunmalı?"}

<!--en:123f19cf-->
[Çalışma Rehberi]{.kicker}

<!--en:988773de-->
- **Temel kuramsal omurga:** Sürekli yoğunlukların ve üstel ailenin ana metindeki her gözetimli kayıp fonksiyonunu ve istatistiksel hata çubuğunu nasıl birleştirdiğini görmek için **§{sec_mdl-random_variables}–§{num:sec_mdl-maximum_likelihood}** aralığını sırasıyla okuyun.

<!--en:6ec8a3b2-->
- **Hızlı geçiş seçeneği:** §{sec_prob} (temel ayrık olasılık) konularına zaten hâkimseniz §{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions} içindeki temel moment cebirini hızlıca geçip ters dönüşüm örneklemesi, toplam varyans yasası, Jacobi determinantları ve Gauss koşullamasına odaklanın.

<!--en:9024af89-->
- **Modüler ileri konular:** **§{sec_mdl-bayesian-computation} (Bayesçi Hesaplama)** ve **§{sec_mdl-naive_bayes} (Naif Bayes)** kendi kendine yeten alt bölümlerdir ve sonraki bağımlılıkları bozmadan ilk okumada atlanabilir.

<!--en:d64cd66b-->
- **Diğer matematik bölümleriyle bağlantılar:** Doğrusal cebirsel spektrumlar ve pozitif tanımlılık **§{num:chap_mdl-linear-algebra}** içinden, çok değişkenli Jacobi matrisleri ve dışbükeylik **§{num:chap_mdl-calculus}–§{num:chap_mdl-optimization}** aralığından gelir; tam entropi ve KL kuramı ise **§{num:chap_mdl-information-theory}** içinde devam eder.

<!--en:c9e005f9-->
**Sırada (§{sec_mdl-random_variables} Rastgele Değişkenler):** Sürekli sonuçların tekil nokta olasılığı neden sıfırdır, yoğunluklar ile birikimli dağılım fonksiyonları $F'(x) = p(x)$ üzerinden nasıl ilişkilidir ve ağır kuyruklar örneklem ortalamalarını neden bozar?
