<!--en:37fbf7fc-->
# Dizi Modelleri

<!--en:1940ee51-->
Görüntülere ayırdığımız iki bölümün ardından kitabın bu kısmını ardışık verilere yönelerek kapatıyoruz. Şimdiye kadar kurduğumuz her model, özniteliklerden oluşan bir tablo vektörü veya $28 \times 28$ boyutlu bir piksel ızgarası gibi sabit şekilli bir girdi bekler ve her örneği bağımsız ele alır. Bir cümle, bir ses kaydı, bir video ya da bir sensör ölçümü akışı ise çok farklı davranır: uzunluğu örnekten örneğe değişir ve elemanları hem birbirine hem de geliş sırasına güçlü biçimde bağımlıdır. Bu bölüm boyunca temel veri kümemiz olarak kullanacağımız H. G. Wells'in *The Time Machine* eserinin açılış cümlesini ele alalım: "The Time Traveller (for so it will be convenient to speak of him) was expounding a recondite matter to us." Son sözcüğü tahmin etmek, ondan önceki on dokuz sözcüğü sırasıyla okumayı gerektirir. Önceki metin keyfi uzunlukta olabilecekken tek bir model bu tahmini nasıl yapabilir?

<!--en:7115d391-->
Claude Shannon bu soruyu bir tahmin oyunu olarak çerçeveledi :cite:`Shannon.1951` ve insan okurlardan bir metin parçasını her seferinde bir karakter tahmin etmelerini isteyerek basılı İngilizcenin öngörülebilirliğini kestirdi. Bir *dil modeli* de aynı oyunu oynar: kendisinden önceki belirteçler verildiğinde sıradaki *belirtece* (token) (ister bir karakter, ister bir alt sözcük, ister tam bir sözcük olsun) bir olasılık atar ve seçilen her belirteci bir sonraki girdi olarak geri besleyerek yeni metin üretebilir.

<!--en:82f17362-->
Okunmuş geçmiş her adımda büyüdüğü için dikkati son belirteçlerden oluşan sabit bir pencereyle sınırlamak daha önceki her şeyi atar. Bir *yinelemeli sinir ağı* (recurrent neural network, RNN) ise bunun yerine şimdiye kadar okunan diziyi özetleyen sabit boyutlu bir *gizli durum* tutar ve her belirteçten sonra bu durumu aynı parametrelerle günceller. Modern büyük dil modelleri yinelemeyi dikkat (:numref:`chap_attention`) veya yapılandırılmış durum uzayı modelleri (:numref:`chap_modern_rnn`) ile değiştirdiğinde bile bu bölümün temel araçları, yani alt sözcük belirteçleme, şaşkınlık ve bayt başına bit değerlendirmesi ile otoregresif kod çözme olduğu gibi geçerliliğini korur.

<!--en:72abfdcf-->
İşe otoregresif dizi öngörüsünü formüle ederek ve çok adımlı açılımların neden tek adımlı tahminlerden çok daha hızlı bozulduğunu gözlemleyerek başlıyoruz (:numref:`sec_sequence`). Ardından bayt düzeyinde bayt çifti kodlaması ile ham metni alt sözcük belirteç dizilerine dönüştürüyor (:numref:`sec_text-sequence`), şaşkınlık ve bayt başına bit ölçütleriyle birlikte sayıma dayalı $n$-gram dil modellerini kuruyoruz (:numref:`sec_language-model`). Sonrasında yinelemeli sinir ağı dil modellerini sıfırdan ve üst düzey API'lerle formüle edip gerçekleştiriyor (:numref:`sec_rnn`), gradyan kırpma ile eğitimi kararlı hale getiriyor ve öğrenilen temsilleri Kneser–Ney $n$-gramlarıyla karşılaştırıyoruz. Son olarak :numref:`sec_bptt` yalın RNN gradyanlarının neden kaybolduğunu veya patladığını açıklamak üzere zamanda geri yayılımı türetirken, :numref:`sec_decoding` metin üretimi için açgözlü kod çözme, ışın arama ve budanmış örnekleme yöntemlerini inceler.

<!--en:a013cd3a-->
Dizi Modelleri ve Yinelemeli Sinir Ağları<br>**otoregresyon · BPE alt sözcük belirteçleme · dil modelleri · şaşkınlık ve bayt başına bit · RNN'ler · BPTT · kod çözme**

<!--en:15ff545e-->
::: {.slide title="Sabit Şekilli İleri Beslemeli Modeller Dizilerde Neden Başarısız Olur?"}

<!--en:25d9aa8a-->
[Motivasyon ve Temel Problem]{.kicker}

<!--en:25f13b36-->
- **Sınırsız nedensel bağlam:** H. G. Wells'in *The Time Machine* eserinin 20 sözcüklük açılış cümlesini tamamlamak, önceki on dokuz sözcüğü tam zamansal sırasıyla bütünleştirmeyi gerektirir.

<!--en:80079357-->
- **Birleşimsel bağlam patlaması:** 1024 belirteçlik bir sözcük dağarcığı üzerinde 20 belirteci izlemek $1024^{20} \approx 10^{60}$ bağlam doğurur; 3 sözcüklük üçlülerde ($n = 3$) bile ayrılmış üçlülerin $87\%$ kadarı eğitimde hiç görülmez.

<!--en:c4c68f58-->
- **Sınırlı durum sıkıştırması:** Bir dizi modeli, keyfi uzunluktaki $x_{<t} = (x_1, \ldots, x_{t-1})$ önekini sabit parametre sayısı ve adım başına $O(1)$ hesaplama ile sabit boyutlu bir temsile sıkıştırmalıdır.

<!--en:281e28aa-->
::: {.slide title="§{num:chap_rnn} Yol Haritası: Zaman Serilerinden Kod Çözmeye"}

<!--en:b514d0e1-->
[Mimari İlerleyiş]{.kicker}

<!--en:4701a887-->
- **Veri ve temsil (§§{sec_sequence}–§{num:sec_text-sequence}):** Zincir kuralı otoregresyonunu ($m$ adımlı pencereler ile gizil durum $\mathbf{h}_t$ karşılaştırması) formüle eder ve ön belirteçlemeli bayt çifti kodlaması (BPE) ile ham UTF-8 dizgelerini alt sözcük kimliklerine dönüştürür.

<!--en:829fa6e4-->
- **Olasılıksal puanlama ve RNN'ler (§§{sec_language-model}–§{num:sec_rnn}):** Kneser–Ney $n$-gramlarını belirteçleyiciden bağımsız bayt başına bit ($\textrm{bpb}$) ölçeğinde kıyaslar, ardından sayım tablolarını genel gradyan kırpmayla kararlı hale getirilen paylaşımlı ağırlıklı $\tanh$ yinelemeli hücresiyle değiştirir.

<!--en:ce722e62-->
- **Kredi atama ve kod çözme (§§{sec_bptt}–§{num:sec_decoding}):** Gradyanların neden kaybolduğunu veya patladığını açıklamak için zamanda geri yayılımı (BPTT) türetir ve ışın aramayı budanmış örnekleyicilerle ($\text{top-}k$, $\text{top-}p$, $\text{min-}p$) karşılaştırır.

<!--en:a94c4ee8-->
::: {.slide title="Wells'in Kısa Romanı Üzerinde Uçtan Uca Nicel Kıyaslamalar"}

<!--en:4ed205ed-->
[Deneysel Dayanaklar]{.kicker}

<!--en:de6cf1d0-->
- **Açılım kayması ve alt sözcük sıkıştırması (§§{sec_sequence}–§{num:sec_text-sequence}):** Doğrusal AR($4$), gürültülü bir sinüs dalgasında $0.05$ değerinde 1 adımlı MSE elde eder ama 64 adımlı açılımda $5\times$ bozularak $0.25$ düzeyine çıkar; BPE-1024 ise *The Time Machine* metnini sıfır OOV ile $2.72$ bayt/belirteç düzeyine sıkıştırır.

<!--en:ae1ca8a4-->
- **Sayıma dayalı ve sinirsel dil modelleri (§§{sec_language-model}–§{num:sec_rnn}):** Kneser–Ney sözcük üçlüsü PPL değerini $2{,}481 \to 300$ düzeyine indirir (küçük harfli BPE-1024 metninde $1.90$ bpb); ham metinde kırpılmış `RNNLMScratch` ($512$ bayt durum, parametrelerin $89\%$ kadarı sözcük dağarcığı katmanlarında) $2.12$ bpb değerine ulaşarak Kneser–Ney üçlüsünü ($2.09$) yakalar.

<!--en:fc45e067-->
- **Gradyan ufku ve üretim (§§{sec_bptt}–§{num:sec_decoding}):** $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$ olmasına rağmen $\tanh'$ büzülmesi ($\approx 0.27$) gradyanları $8$ adım içinde $1\%$ altına düşürür; budanmış örnekleyiciler `distinct-3` $\approx 0.99$ düzeyini geri kazandırır.

<!--en:d709b8c3-->
::: {.slide title="Kavram Kontrolü: Uçtan Uca Bir Dil Modeli Tasarlama"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:8c949491-->
§{sec_sequence} konusuna geçmeden önce dizi modelleme hattının bileşenlerinin birbirleriyle nasıl etkileştiğini sınayın:

<!--en:1974da16-->
1. **Belirteçleyici ve şaşkınlık:** Model A, 27 karakterlik bir sözcük dağarcığı kullanır ve $\textrm{PPL} = 6.5$ test şaşkınlığı elde eder. Model B ise 1024 belirteçlik bir BPE sözcük dağarcığı ($2.78$ bayt/belirteç) kullanır ve $\textrm{PPL} = 60.0$ elde eder. Hangi model test metnini bayt başına bit cinsinden daha iyi sıkıştırır?

<!--en:d54e0235-->
2. **Durum belleği ve dizi uzunluğu:** $h = 128$ birimli tek katmanlı bir `float32` RNN, 32 belirteçlik bir pencereyi işlemek için 1 000 000 belirteçlik bir kitaba kıyasla kaç bayt gizli durum belleğine ihtiyaç duyar?

<!--en:37fb2086-->
3. **Eğitim ve çıkarım uyumsuzluğu:** Otoregresif bir model öğretici zorlamalı eğitim sırasında düşük 1 adımlı çapraz entropi kaybı elde ettiği halde serbest üretim sırasında neden tekrarlı veya konu dışı metne yozlaşabilir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:a024acd9-->
1. **Model B kazanır:** Karakter düzeyindeki Model A (1 bayt/karakter) $\log_2(6.5) / 1.0 \approx 2.70$ bit/bayt kullanırken, BPE tabanlı Model B $\log_2(60.0) / 2.78 \approx 5.91 / 2.78 \approx 2.13$ bit/bayt kullanır. Ham şaşkınlık farklı belirteç ayrıntı düzeyleri arasında doğrudan karşılaştırılamaz.

<!--en:d70b9865-->
2. **Aynıdır ($512$ bayt):** Her adımda $\mathbf{h}_t$ durumu $\mathbf{h}_{t-1}$ durumunun üzerine yerinde yazıldığı için $T$ uzunluğundan bağımsız olarak dizi başına $128 \times 4\text{ bytes} = 512\text{ bytes}$ gerekir.

<!--en:41617665-->
3. **Maruz kalma yanlılığı ve açılım birikimi:** Öğretici zorlama her zaman gerçek $x_{<t}$ öneklerini beslerken, üretim aşaması modelin kendi örneklediği $\hat{x}_t$ belirteçlerini geri besler; düşük olasılıklı tek bir kuyruk belirteci veya deterministik döngü $\mathbf{h}_t$ durumunu eğitim dağılımının dışına iter.

<!--en:e6e88fe1-->
::: {.slide title="Temel Çıkarımlar: Dizi Modelleme Hattı"}

<!--en:1038e504-->
[Bölüm Sentezi]{.kicker}

<!--en:91bc384f-->
- **Evrensel alt sözcükler ve değişmez puanlama (§§{sec_text-sequence}–§{num:sec_language-model}):** Ön belirteçli bayt düzeyinde BPE, özel kimlikleri $|\mathcal{V}_{\textrm{BPE}}|$ üzerinde ayırırken `<unk>` belirteçlerini ortadan kaldırır; bayt başına bit ($\textrm{bpb}$) her belirteçlemeyi ortak bir kayıpsız sıkıştırma ölçeğinde karşılaştırır.

<!--en:8f4729de-->
- **Sabit bellekli yineleme ve BPTT (§§{sec_rnn}–§{num:sec_bptt}):** Paylaşımlı ağırlıklar sabit boyutlu $\mathbf{H}_t \in \mathbb{R}^{b \times h}$ durumunu adım başına $O(1)$ maliyetle günceller; budanmış BPTT belleği $O(T_0 bh)$ ile sınırlar ve genel norm kırpma patlayan gradyan adımlarını önler.

<!--en:c62b15e0-->
- **Denetimli otoregresif kod çözme (§{sec_decoding}):** Uzunluk normalleştirmeli ışın arama kısıtlı görevlere hizmet ederken, sıcaklık + $\text{top-}p / \text{min-}p$ kuyruk budaması açık uçlu üretimdeki tekrar döngülerini ortadan kaldırır.
