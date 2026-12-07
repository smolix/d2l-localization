<!--en:5ef9f633-->
# Optimizasyon Algoritmaları

<!--en:267e3a3d-->
Önceki bölümlerdeki her derin ağ standart bir tarifle eğitildi: örneğin $0.9$ momentumlu mini yığın SGD ya da doğrusal ısınma ve kosinüs azalmalı AdamW (:numref:`sec_training_recipes`). Bir eğitim çalıştırması `nan` değerine ıraksadığında öğrenme oranını düşürürüz; ilerleme durakladığında çizelgeyi veya yığın boyutunu ayarlarız. Bu bölüm üç uygulamalı soruyu yanıtlamak üzere optimize edicinin kara kutusunu açar: en büyük güvenli öğrenme oranını ve onun altındaki yakınsama hızını ne belirler, modern bir eğitim tarifinin her bileşeni güncelleme adımını nasıl yeniden şekillendirir ve modeller ile yığın boyutları büyüdükçe bu hiperparametreler nasıl ölçeklenmelidir?

<!--en:a1cfb999-->
Gradyan inişinin kendisi modern hesaplamadan daha eskidir: Augustin-Louis Cauchy gezegen yörüngelerini hesaplamak için bu yöntemi 1847'de önerdi; 1951'de ise Herbert Robbins ve Sutton Monro azalan adım büyüklükleriyle gürültülü gözlemler altında kök bulma problemini inceledi. Hem klasik hem modern ortamlarda iki temel engel gradyan tabanlı her optimize ediciyi sınırlar:

<!--en:20853ff6-->
1. **Kötü koşulluluk (dengesiz eğrilik):** Kayıp yüzeyi bazı yönlerde keskin, bazı yönlerde yumuşak büküldüğünde en dik yön boyunca kararlı kalacak kadar küçük seçilen bir öğrenme oranı en yatay yönler boyunca acı verici ölçüde yavaş ilerler.

<!--en:6d77785d-->
2. **Gradyan gürültüsü:** Gradyanlar tam veri kümesi yerine sonlu mini yığınlardan tahmin edildiğinden her güncelleme, sabit adım büyüklükleriyle çalışan yinelemelerin bir minimuma yerleşmesini engelleyen bir örnekleme varyansı taşır.

<!--en:7f987165-->
![Enine eğriliği boyuna eğriliğinin $20$ katı olan ($\kappa = 20$) bir vadideki iki engel. Sol: gradyan inişi dik yön boyunca zikzak çizer ve yatay yön boyunca sürünür. Sağ: gürültülü gradyanlar ve sabit adım büyüklüğü altında yinelemeler minimuma ulaşır ancak hiçbir zaman durulmaz; bir gürültü küresinin (kesikli elips: iki standart sapma) içinde dolaşır.](../img/mdl-opt-two-obstacles.svg)

<!--en:2eb95fef-->
:numref:`fig_opt_two_obstacles` her iki engeli de aynı iki boyutlu vadi üzerinde gösterir. Modern bir optimize edicideki her tasarım seçimi üç kaldıraç aracılığıyla bu iki engelden birini hedef alır:

<!--en:02b01f48-->
* **Adım yönü:** Momentum (:numref:`sec_momentum`), Adam ve AdamW gibi uyarlamalı koordinat bazlı yöntemler (:numref:`sec_adam`) ve Muon gibi matris düzeyinde dikleştirilmiş yöntemler (:numref:`sec_muon`), ham gradyanı kötü koşullu vadiler boyunca daha hızlı ilerleyen önkoşullanmış veya yumuşatılmış bir yönle değiştirir.

<!--en:26068e71-->
* **Adım büyüklüğü çizelgesi:** Öğrenme oranı ısınması, kosinüs veya doğrusal azalma ve ısınma–sabit–azalma (WSD) çizelgeleri (:numref:`sec_scheduler`), erken aşamadaki hızlı yol alma ile son aşamadaki düşük gürültü arasındaki ödünleşimi yönetir.

<!--en:52fc5741-->
* **Mini yığın boyutu ve ölçekleme:** Kritik yığın boyutu (:numref:`sec_batch_size`) daha büyük mini yığınların optimizasyon adım sayısını azaltmayı ne zaman bıraktığını belirlerken Maksimal Güncelleme Parametrelendirmesi ($\mu\text{P}$, :numref:`sec_scaling`) küçük bir vekil model üzerinde ayarlanan öğrenme oranlarının çok daha geniş ağlara doğrudan aktarılmasına olanak tanır.

<!--en:30161f0b-->
Her yöntemi analitik bir modeli ($\kappa = 20$ koşul sayılı iki boyutlu karesel bir vadi), :numref:`sec_test_models` içinde tanıtılan iki sinir ağı kıyaslama problemi üzerindeki sistematik deneysel ölçümlerle eşleştirerek geliştiriyoruz: evrişimli sınıflandırıcı `FashionCNN` ve bayt düzeyindeki Transformer dil modeli `TinyLM`. Son olarak :numref:`sec_practice`, gradyan kırpma, ağırlık ortalaması alma ve hiperparametre ölçeklemeyi büyük ölçekli eğitim çalıştırmalarını yapılandırmak ve tanılamak için uçtan uca bir protokolde birleştirir.

<!--en:4583ac54-->
Bu bölüm gradyanlara, simetrik matrislerin özdeğerlerine ve temel mini yığın SGD algoritmasına (:numref:`subsec_linear-regression-minibatch-sgd`) aşinalık varsayar. Hiperparametre seçimlerine doğrudan rehberlik eden yerlerde özlü türetimler veriyor, daha uzun matematiksel ispatları ise :numref:`chap_mdl-optimization` içine bırakıyoruz. Ders kitaplarına, makalelere ve uygulayıcı kılavuzlarına yönelik açıklamalı kaynaklar :numref:`sec_optimization-further-reading` içinde yer alır.

<!--en:544e580a-->
Optimizasyon algoritmaları: geometri, stokastiklik ve ölçekleme<br>**kötü koşulluluk · gradyan gürültüsü · momentum · AdamW ve Muon · çizelgeler · kritik yığın boyutu · μP**

<!--en:1ff56a59-->
::: {.slide title="Her Derin Öğrenme Optimize Edicisini Sınırlayan İki Engel"}

<!--en:acc8203e-->
[Temel Problem]{.kicker}

<!--en:b9b351be-->
- **Engel 1: kötü koşulluluk ($\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$):**
  - Vadide $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4, \kappa = 20$) üzerinde $x_2$ boyunca kararlılık $\eta < 2/\lambda_2 = 0.5$ sınırını koyar ve $x_1$ koordinatını adım başına $<10\%$ küçülmeye zorlar ($1\%$ hataya ulaşmak $47$ adım sürer).

<!--en:550499f4-->
- **Engel 2: mini yığın gradyan gürültüsü ($\operatorname{tr}(\boldsymbol{\Sigma})/b$):**
  - Her adımda $b$ örnek örneklemek sabit oranlı yinelemeleri $\eta\sigma^2 / (2\lambda b)$ varyanslı durağan bir **gürültü küresi** içine hapseder.

<!--en:26dd0777-->
- **Bölümün savı:** Modern her optimize edici kaldıracı bu iki darboğazdan birine saldırır.

<!--en:bdab91cc-->
::: {.slide title="Modern Bir Eğitim Tarifinin Üç Tasarım Kaldıracı"}

<!--en:49387932-->
[Mimari Çerçeve]{.kicker}

<!--en:80315afc-->
- **1. Adım yönü ve önkoşullama (§§{sec_momentum}–§{num:sec_muon}):**
  - Ham $-\nabla f(\mathbf{x})$ yönünü momentum hızı ($\mathbf{v}_t$), koordinat bazlı RMS normalleştirmesi (AdamW) veya spektral dikleştirme ($\mathbf{U}\mathbf{V}^\top$, Muon) ile değiştirin.

<!--en:d4d47dfd-->
- **2. Adım büyüklüğü çizelgesi $\eta_t$ (§{sec_scheduler}):**
  - Keskinlik sınırı $2/\eta_0$ altına yönelmek için ısınma sırasında $\eta_t$ oranını artırın, yüksek bir $B_T = \sum_t \eta_t$ yol bütçesini koruyun ve sonunda $\eta_T \to 0$ olacak biçimde azaltın.

<!--en:347a23e7-->
- **3. Yığın boyutu, genişlik ölçeklemesi ve korumalar (§§{sec_batch_size}–§{num:sec_practice}):**
  - Yığın boyutu $b$ değerini $b_{\text{noise}}$ ölçeğiyle eşleştirin, $\mu\text{P}$ ($\eta/m$) aracılığıyla öğrenme oranlarını genişlikler arasında aktarın ve küresel norm kırpma ile ağırlık üstel hareketli ortalamasıyla koruma sağlayın.

<!--en:af68ee7b-->
::: {.slide title="Tam Analitik Modellerden Sinir Ağı Kıyaslamalarına"}

<!--en:b7a658bf-->
[Pedagojik Yöntem]{.kicker}

<!--en:be94bbbe-->
- **Analitik karesel modeller ve doğrusal veri (§§{sec_gd}–§{num:sec_sgd}):**
  - Karesel $\kappa=20$ vadisi ve NASA kanat profili veri kümesi ($n=1{,}500, d=6$) üzerinde tam kararlılık tavanlarını, $\sqrt{\kappa}$ kritik sönümlemesini ve $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ aşırı kaybını çözün.

<!--en:8cabdac7-->
- **Birbirini tamamlayan iki sinir ağı (§§{sec_test_models}–§{num:sec_practice}):**
  - **`FashionCNN` ($421\text{K}$ parametre):** Ayrılmış test doğruluğuyla çok dönemli görüntü sınıflandırma ($b = 256$ değerinde $2{,}000$ adımda $8.5$ dönem).
  - **`TinyLM` ($471\text{K}$ / $3.3\text{M}$ parametre):** WikiText-103 üzerinde tek geçişli bayt düzeyinde Transformer ($40\times$ katman gradyan yayılımı).

<!--en:5ce1636c-->
::: {.slide title="§{num:chap_optimization} Yol Haritası: Bölümler ve Temel Değişmezler"}

<!--en:d1861b99-->
[Bölüm Haritası]{.kicker}

<!--en:6dc634f1-->
- **Temeller ve kıyaslamalar (§§{sec_gd}–§{num:sec_test_models}):**
  - Kararlılık tavanı $\eta < 2/\lambda_{\max}$, $\lambda_{\max} \approx 2/\eta$ kararlılık sınırı, $\frac{\eta\sigma^2}{2\lambda b}$ gürültü küresi, sayım tabanlı referans noktaları ve $3\times$ çoklu tohum eşikleri.

<!--en:46a6adb8-->
- **Önkoşullanmış yönler (§§{sec_momentum}–§{num:sec_muon}):**
  - Momentum $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$ ($O(\sqrt{\kappa})$), AdamW zaman ölçeği $\tau = \frac{1}{\eta\lambda}$ ve Muon 5 adımlı Newton–Schulz dikleştirmesi $-\eta\mathbf{U}\mathbf{V}^\top$.

<!--en:4f271e46-->
- **Çizelgeler, ölçekleme ve uygulama (§§{sec_scheduler}–§{num:sec_practice}):**
  - Isınma + WSD/kosinüs bütçesi $B_T$, kritik yığın boyutu $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$, $\mu\text{P}$ gizli öğrenme oranı $\eta/m$, kırpma ($\theta=1$) ve ağırlık EMA.

<!--en:223f6751-->
::: {.slide title="§{num:chap_optimization} ve Matematik Eki Nasıl İncelenmeli?"}

<!--en:123f19cf-->
[Çalışma Rehberi]{.kicker}

<!--en:70b0b512-->
- **Temel uygulayıcı sırası (§{sec_gd}–§{sec_adam}, §{sec_scheduler}–§{sec_batch_size}, §{sec_practice}):**
  - İki darboğazı (**§{sec_gd}–§{sec_sgd}**), deneysel kıyaslamayı (**§{sec_test_models}**), momentum ve AdamW yöntemlerini (**§{sec_momentum}–§{sec_adam}**), öğrenme oranı çizelgelerini (**§{sec_scheduler}**), kritik yığın boyutunu (**§{sec_batch_size}**) ve üretim tanılama yöntemlerini (**§{sec_practice}**) öğrenin.

<!--en:3da22afa-->
- **İleri ölçekleme ve matris yöntemleri (§{sec_muon}, §{sec_scaling}):**
  - Newton–Schulz polinomlarıyla spektral normlu en dik iniş için **§{sec_muon} (Muon)** konusunu ve $\mu\text{P}$ ile genişlikler arasında sıfır örnekli öğrenme oranı aktarımı için **§{sec_scaling} (Yukarı Ölçekleme)** konusunu inceleyin.

<!--en:5b1bf5f3-->
- **Sonraki bölümler ve ispatlarla bağlantı:**
  - Dil modeli `TinyLM`, WikiText-103 bayt yükleyicisi ve AdamW/çizelge düzeneği Dikkat, Transformer'lar, Durum Uzayı Modelleri ve Başarım bölümlerinde yeniden karşımıza çıkar.
  - Hiperparametre seçimlerine doğrudan rehberlik eden özlü türetimler metin içinde yer alır; tam yakınsama ispatları ve dışbükey analiz ise **§{num:chap_mdl-optimization} (*Derin Öğrenme İçin Matematik: Optimizasyon*)** içinde bulunur.

<!--en:f508964c-->
**Sırada (§{sec_gd} Yüzeyler ve Gradyan İnişi):** Yönlü eğriliğin ve $\kappa = \lambda_{\max}/\lambda_{\min}$ koşul sayısının en yüksek kararlı adım büyüklüğünü ve kararlılık sınırını nasıl belirlediği.
