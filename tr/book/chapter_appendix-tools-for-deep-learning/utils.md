<!--en:b3547dfe-->
# Yardımcı Fonksiyonlar ve Sınıflar

<!--en:716ee7e7-->
Bu bölüm, kitap boyunca kullanılan yardımcı fonksiyonların ve sınıfların gerçekleştirimlerini içerir. `#@save` işaretli her hücre `d2l` paketine kopyalanır; böylece herhangi bir bölüm bu fonksiyonları `d2l.plot`, `d2l.set_figsize` ve benzeri adlarla çağırabilir.

<!--en:d31c7403-->
## Hiperparametre Yardımcıları

<!--en:2152a294-->
## İlerleme İzleme ve Çizim

<!--en:b4b4870b-->
Bu kitaptaki grafiklerin çoğu tek bir eksen takımında bir veya daha fazla eğri çizen `d2l.plot` fonksiyonundan gelir. İlk hücre bir şeklin biçimini ve boyutunu (`use_svg_display`, `set_figsize`) ve eksenlerinin etiketlerini, aralıklarını ve ölçeklerini (`set_axes`) ayarlar. Logaritmik bir eksende `set_log_ticks` tüm ana bölmeleri tek bir biçimde etiketler.

<!--en:eecf68ce-->
`plot` kodunun büyük bölümü girdilerini bir eğriler listesi biçimine getirir.

<!--en:99808721-->
:numref:`sec_oo-design` içindeki `ProgressBoard` çağıran iş parçacığı üzerinde çizim yapar. `show` metodu tüm eğrileri yeni bir şekle çizer ve not defteri çıktısında aynı panonun önceki karesinin yerini alır. Arayüzsüz kitap derlemesinde yalnızca son çağrı çizilir; böylece çalıştırılmış bir not defteri pano başına tek bir şekil kaydeder. Kayıplar sol eksene, doğruluklar ise sağdaki ikinci bir eksene yerleşir; bu durumda gösterge iki eğri kümesini de kapatmamak için grafiğin üstüne taşınır. Doğrulama noktaları ve tek bir noktaya sahip her eğri noktalarla işaretlenir; böylece tek dönemlik bir çalıştırma bile görünür kalır.

<!--en:f857136c-->
`show_trace_2d`, iki boyutlu bir güncelleme kuralının yinelemelerini (:numref:`sec_gd` içindeki `d2l.train_2d` fonksiyonunun döndürdüğü biçimde) `f` amaç fonksiyonunun eşyükselti eğrileri üzerine çizer. Pencere $(-5, -2)$ başlangıç noktasını ve orijindeki en küçük noktayı kapsar ve yörüngeyi içine alacak şekilde genişler. Yörünge eksenlerden biri boyunca ıraksamadığı sürece her iki eksen tek bir ölçeği paylaşır.

<!--en:5d93bf09-->
`plot_intervals`, yeniden örnekleme (bootstrap) çubuklu doğruluklar gibi tahminleri güven aralıklarıyla birlikte çizer. `series` bir etiketi `x` uzunluğunda üç diziye eşler: tahminler ile aralıklarının alt ve üst uçları; `nan` değeri ilgili noktayı dışarıda bırakır. `kind='errorbar'` seçildiğinde her tahmin çubuklu bir işaretçidir ve hiçbir çubuğun diğerini gizlememesi için seriler her `x` noktasında yan yana dizilir; `kind='band'` seçildiğinde her seri gölgeli bantlı bir çizgidir. `x` sayıları veya kategori adlarını tutar. `reference`, şans doğruluğu veya sıfır gibi kesikli yatay bir başvuru çizgisi çizer; `xscale` ise
`'linear'`,
`'log'` veya
`'log2'` alır. $i$. seri `Ci` renginde çizilir ve çağıranın uyumlu çizgiler ekleyebilmesi için fonksiyon eksen nesnesini döndürür. `marks`, ikinci bir tahmin edici gibi ek noktaları serilere ekler: bir adı bir matplotlib biçimine
(`'--'`,
`'D'`) ve seri etiketi bazında `(xs, ys)` noktalarına eşler; bu noktalar serinin kendi renginde çizilir ve göstergede siyah renkle bir kez listelenir.

<!--en:8c7c700c-->
## Pekiştirmeli Öğrenme Yardımcıları

<!--en:699fc9ea-->
`run_seeds`, her tohum için eğitim üretecini bir kez çalıştırır ve ürettiği eğrileri `plot_curves` fonksiyonunun beklediği (tohum, adım, ...) şekilli tek bir dizide üst üste dizer. Politika dışı etmenler her epizotta bir kez rapor verir ve farklı tohumlar farklı sayıda epizot tamamlar; `on_grid` bu tür epizot bazlı kayıtları ortak bir ortam adımları ızgarasına yerleştirir, böylece bunlar da üst üste dizilip çizdirilebilir.

<!--en:896c846c-->
Pekiştirmeli öğrenme etmenlerinin JAX gerçekleştirimleri her seferinde tek bir durumda eylem seçer ve uzunluğu yığından yığına değişen yığınlar üzerinde güncelleme yapar. Derlenen kod ağın yapısına, girdilerinin şekillerine ve optimize ediciye göre anahtarlandığından üç yardımcı derleme sayısını küçük tutar. `forward_np` her ağ yapısı için tek bir ileri geçiş derler ve her çağrıda ağın güncel parametrelerini okur; böylece optimize edici adımları yeniden derleme gerektirmez. `_pad` ve `_bucket` bir yığını ikinin bir sonraki kuvvetine (en az 64 satır) doldurur, böylece derlenmiş bir güncelleme farklı uzunluktaki yığınlar boyunca yeniden kullanılır; `padded` bir yığının birkaç dizisini birlikte doldurur ve gerçek satırları işaretleyen bir maske ekler, böylece güncelleme ortalamalarda dolgu satırlarını dışarıda bırakabilir. `shared_adam` her öğrenme oranı için tek bir `optax.adam` tutar, böylece aynı öğrenme oranıyla oluşturulan etmenler derlenmiş güncellemelerini paylaşır; `plain_sgd` ise bazı deneylerin Adam yerine kullandığı yalın SGD için aynı işi yapar.

<!--en:5c6c9a8f-->
## Görüntü Puanları İçin Öznitelik Ağları

<!--en:614c641d-->
Üretici model bölümleri görüntüleri küçük bir CIFAR-10 sınıflandırıcısının öznitelik uzayında puanlar (:numref:`sec_dcgan`). `load_cifar10_arrays`, $[-1, 1]$ aralığına ölçeklenmiş CIFAR-10 eğitim ve test görüntülerini etiketleriyle birlikte döndürür. `FeatureCNN`; her biri yığın normalleştirmesi, ReLU ve $2 \times 2$ maksimum ortaklama içeren üç evrişim bloğunun ardından küresel ortalama ortaklama ve doğrusal bir başlık gelen bir sınıflandırıcıdır; `features` metodu ortaklanmış öznitelikleri döndürür, `resolution` argümanı ise girdilerini küçültürken alçak geçiren süzgeç uygulayarak önce yeniden boyutlandıracağı boyutu belirler. `train_feature_cnn`, rastgele yatay çevirmeler ve isteğe bağlı rastgele kaydırmalar üzerinde tek döngülü öğrenme oranı çizelgesi altında bu ağı Adam ile eğitir.

<!--en:65ea0bc6-->
## Eğitim Yardımcıları

<!--en:5cefc575-->
Aşağıdaki eski yardımcı fonksiyonlar geriye dönük uyumluluk için korunmuştur:

<!--en:6d02b03e-->
`show_heatmaps`, matrisleri her matris bir panel olacak biçimde renkli hücre ızgaraları olarak çizer. Argümanı (panel satırları, panel sütunları, yükseklik, genişlik) şeklindedir. Varsayılan olarak tüm paneller tek bir renk ölçeğini ve tek bir renk çubuğunu paylaşır; `cbar='each'` her panele kendi ölçeğini ve renk çubuğunu verir, `cbar=False` ise hiç renk çubuğu çizmez. Eksen işaretleri tamsayı satır ve sütunları gösterir, `xticklabels` ile `yticklabels` ise bunları örneğin belirteçlere göre adlandırır. :numref:`sec_softmax_scratch` içindeki karışıklık matrisini ve :numref:`chap_attention` içindeki dikkat ağırlıklarını görselleştirir.

<!--en:8ef60936-->
## Dizi ve Dikkat Yardımcıları

<!--en:d129838e-->
### Küçük Sözcük Dağarcıkları İçin Gömme Gradyanları

<!--en:1ef3045b-->
Bir gömme aramasının gradyanı, her konumdaki gradyanı o konumun belirtecine ait satıra ekler ve XLA bu toplamaları atomik işlemlerle yürütür. Bir metin mini yığınında binlerce konum boşluk ve `e` baytları gibi aynı birkaç sık belirteci tutar. Aynı satıra yapılan toplamalar birbirini bekler ve bir GPU üzerinde bu toplam rastgele belirteçlere kıyasla onlarca kat daha uzun sürebilir. 1024 belirtece kadar olan sözcük dağarcıklarında `Embed`, aynı toplamı belirteçlerin one-hot satırlarıyla gradyanların tek bir matris çarpımı olarak hesaplar. Bunun dışında bir `nnx.Embed` katmanıdır ve kitaptaki JAX modelleri belirteç tabloları için bunu kullanır.

<!--en:d06b6a5e-->
## Çerçeve Kapsamı Üzerine Bir Not

<!--en:f2d42956-->
Bu bölümdeki eski yardımcılar (`train_ch6`, `train_seq2seq`, `predict_seq2seq`, `MaskedSoftmaxCELoss`), bu baskıda tanıtılan birleşik `d2l.Trainer` sınıfından önceye dayanan özgün D2L gerçekleştirimiyle eşlik sağlamak amacıyla tutulmuştur. JAX için sağlanmazlar. JAX sekmesini okuyorsanız ilgili bölümler uçtan uca `d2l.Trainer.fit(model, data)` kullanır; buna karşılık gelen yığın bazlı mantık `Trainer.fit_epoch` içinde ve onunla birlikte tanımlanan `@d2l.add_to_class` uzantılarında gerçekleştirilmiştir. `evaluate_accuracy` dört çerçevenin tamamında mevcuttur: PyTorch ve JAX :numref:`sec_test_models` içinde `evaluate_accuracy(model, batches)` tanımlar, MXNet ve TensorFlow sekmeleri ise yukarıdaki eski `evaluate_accuracy(net, data_iter)` sürümünü korur.

<!--en:756f8ff0-->
[Tartışmalar](https://d2l.discourse.group/t/36849)

<!--en:7d8a4697-->
Yardımcı fonksiyonlar ve sınıflar: `d2l` paketinin iç altyapısı<br>**HyperParameters · plot ve ProgressBoard · belirsizlik bantları · pekiştirmeli öğrenme tohum birleştirme ve JAX JIT kovalama · FeatureCNN · custom_vjp Embed**

<!--en:ac41e0bf-->
::: {.slide title="d2l Kütüphanesi Neden Vardır ve Nasıl İnşa Edilir?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:ec2b78d6-->
- **Sıfır gizli sihir:** `d2l` içindeki her yardımcı (`plot`, `ProgressBoard`, `Trainer`, `FeatureCNN`, `Embed`) `#@save` işaretli çalıştırılabilir bir not defteri hücresinde tanımlanır.

<!--en:12f8cbb3-->
- **Otomatik çıkarım (`make lib`):** Bölüm kaynaklarından doğrudan `d2l/torch.py`, `d2l/jax.py`, `d2l/tensorflow.py` ve `d2l/mxnet.py` dosyalarını üretir.

<!--en:b8f09b09-->
- **Etkin ve eski yardımcılar:** §{sec_utils}, eski MXNet/TF döngülerinin (`train_ch6`) yanı sıra temel PyTorch/JAX çizim, pekiştirmeli öğrenme ve görü yardımcılarını barındırır.

<!--en:5b76091b-->
::: {.slide title="Otomatik Kurucu İçgözlemi: HyperParameters"}

<!--en:c834f204-->
[Temel Sınıf Mekaniği]{.kicker}

<!--en:ba9c4cc4-->
Her `d2l.Module`, `d2l.DataModule` ve `d2l.Trainer` sınıfı `d2l.HyperParameters` sınıfından miras alır; böylece alt sınıflar tekrarlı `self.x = x` kalıp koduna gerek kalmadan kurucu argümanlarını bağlayabilir:

<!--en:82a4415a-->
- **Yığın çerçevesi incelemesi (`inspect.currentframe().f_back`):**
  - Çağıranın `__init__` yerel değişken sözlüğünü `inspect.getargvalues(frame)` aracılığıyla okur.
  - Özel `'self'` argümanını,
    `'_'` ile başlayan gizli adları ve `ignore` içinde listelenen adları süzer.
  - Temiz sözlüğü `self.hparams` içinde saklar ve her anahtarı `setattr(self, k, v)` ile örnek özniteliği olarak bağlar.

<!--en:229da384-->
::: {.slide title="Yayın Kalitesinde Çizim: d2l.plot ve Logaritmik Eksen Biçimlendirme"}

<!--en:d365bbe0-->
[Görselleştirme Yapı Taşları]{.kicker}

<!--en:e38d1696-->
- **Esnek eğri normalleştirmesi (`d2l.plot`):** Ortak bir `X` dizisini birden fazla `Y` eğrisine yayar, `Y is None` olduğunda indis x-eksenlerini çıkarır ve 5+ eğri için 4 varsayılan çizgi biçimini `C0`–`C9` boyunca otomatik uzatır.

<!--en:8da75a69-->
- **Dar aralıklı logaritmik bölmeler (`set_log_ticks`):** $\text{hi} < 100 \cdot \text{lo}$ olduğunda dar logaritmik eksenlerin tek bir etikete çökmemesi için her onluk dilime **$1, 2, 5$ ana bölmelerini** yerleştirir.

<!--en:5a8c1cba-->
::: {.slide title="Canlı Akan Eğriler: ProgressBoard.show ve _plot"}

<!--en:df56dac6-->
[Eğitim Telemetrisi]{.kicker}

<!--en:f7e294a5-->
- **Çift eksenli kayıp ve doğruluk (`_plot`):** Kayıpları sol eksene (`ax`),
  `'acc'` ile biten her seriyi ise ortak bir üst göstergeyle ikincil sağ eksene (`ax.twinx()`) çizer.

<!--en:b2003c72-->
- **Tek nokta işaretçileri ve derleme kapısı (`show`):** 1 noktalı veya `val_*` serilerinde `marker='o'` çizer ve kitap derlemelerinin yalnızca son kareyi saklaması için `D2L_NB_CAPTURE=1` iken ara yeniden çizimleri atlar.

<!--en:1143ae47-->
::: {.slide title="2B Optimizasyon Yörüngeleri ve Görüntü/Isı Haritası Izgaraları" only="pytorch,jax"}

<!--en:e3a4d4a8-->
[Uzamsal Görselleştirme]{.kicker}

<!--en:2f14ccf6-->
- **`show_trace_2d(f, results)`:** Gradyanların eşyükselti kümelerine dik görünmesi için eşit en-boy oranlı (`set_aspect('equal')`) ve otomatik genişleyen $100 \times 100$ eşyükselti ızgarasında `f` fonksiyonunu hesaplar.

<!--en:f7f0b5bd-->
- **`show_images` ve `show_heatmaps`:** Tensörleri `d2l.numpy` ile dönüştürür ve `(rows, cols, H, W)` şekilli 4B ısı haritası ızgaralarını **ortak bir `Normalize(min, max)` renk ölçeğine** ve tek bir renk çubuğuna (`cbar=True`) kilitler.

<!--en:c6e3e1d3-->
::: {.slide title="İstatistiksel Belirsizlik Grafikleri: plot_intervals" only="pytorch"}

<!--en:23d58a44-->
[Güven Çubukları ve Bantları]{.kicker}

<!--en:77b9e6e4-->
- **Kapsama denetimi ve iki kip (`kind`):** $\text{lo} \le \text{mean} \le \text{hi}$ koşulunu doğrular; yarı saydam `fill_between` zarfları (`kind='band'`) veya doğrusal/logaritmik uzayda yatay kaydırılmış hata çubukları (`kind='errorbar'`) çizer.

<!--en:c44b361c-->
- **Taban çizgileri ve ikincil tahmin ediciler:** Kesikli `reference` çizgilerini, otomatik döndürülen kategorik x-etiketlerini ve ikincil `marks` katmanlarını destekler.

<!--en:1b576db0-->
::: {.slide title="Pekiştirmeli Öğrenme Görselleştirmesi ve Çoklu Tohum Birleştirme" only="pytorch,jax"}

<!--en:53350ec9-->
[Pekiştirmeli Öğrenme Bölüm Yardımcıları]{.kicker}

<!--en:f17039da-->
- **Çoklu tohum hattı (`run_seeds` $\to$ `on_grid` $\to$ `plot_curves`):** Tohumlanmış $K$ çalıştırma yürütür, değişken uzunluklu epizotları nedensel yumuşatmayla ortak adım ızgarasına aradeğerler ve **IQR (%25–75)** veya **en küçük–en büyük** bantlarıyla **tohum ortancasını** çizer.

<!--en:6dab85d5-->
- **Dağılımlar ve ızgara dünyaları:** `plot_hist` getiri histogramlarını üst üste çizer; `show_grid` ise açgözlü $\pi(s)$ eylem oklarıyla birlikte $V(s)$ ısı haritalarını görselleştirir.

<!--en:160241a2-->
::: {.slide title="JAX Pekiştirmeli Öğrenmede XLA Yeniden Derleme Fırtınalarını Önleme" only="jax"}

<!--en:9626b84e-->
[JAX JIT Mühendisliği]{.kicker}

<!--en:2b0f28ac-->
- **Yeniden derlemesiz NumPy çıkarımı (`forward_np`):** `nnx.Module` yapısını bir kez `(graph, tree)` olarak ayırır ve her adımda canlı `get_raw_value()` yapraklarını okur.

<!--en:393009bd-->
- **İkinin kuvvetleriyle yığın kovalama (`_bucket`, `padded`):** Değişken epizot yığınlarını ikili float32 `mask` ile $\{64, 128, 256, 512, 1024\}$ boyutlarına sıfırla doldurur; böylece $1\dots 1{,}024$ aralığındaki tüm yığın uzunluklarına **en fazla 5 XLA çekirdeği** hizmet verir.

<!--en:0280ddcc-->
::: {.slide title="FeatureCNN: CIFAR-10 Üzerinde Algısal Görüntü Puanlama" only="pytorch,jax"}

<!--en:c4160b29-->
[Üretici Model Değerlendirmesi]{.kicker}

<!--en:870baa3f-->
- **Doğrulanmış GPU veri kümesi (`load_cifar10_arrays`):** SHA-1 sağlama toplamlarını doğrular, pikselleri $[-1, 1]$ aralığına ölçekler ve CIFAR-10 verisini çerçevenin doğal görüntü düzeninde doğrudan GPU üzerine yerleştirir.

<!--en:331fb100-->
- **128 boyutlu algısal öznitelikler (`FeatureCNN`):** Girdileri $32 \times 32$ boyutuna getirir, 3 adet Conv-BN-ReLU-MaxPool bloğundan ($[32, 64, 128]$) geçirir ve yalıtılmış yerel PRNG akışları kullanan tek döngülü Adam ile 15 dönem boyunca eğitir.

<!--en:f3935fd8-->
::: {.slide title="Küçük Sözcük Dağarcıkları İçin Özel VJP Gömme Gradyanları" only="jax"}

<!--en:7b6efe39-->
[GPU Çekirdek Çekişmesi Çözümü]{.kicker}

<!--en:2b8f960b-->
- **Atomik dağıtarak toplama darboğazı:** Bayt/karakter modellerinde ($V \le 1{,}024$) binlerce `' '`
  veya `'e'` belirteci `backward()` sırasında aynı gömme satırı için atomik çekişmeye girer ve gradyanları $10\text{--}50\times$ yavaşlatır.

<!--en:02a0f8cf-->
- **One-hot GEMM özel VJP (`d2l.Embed`):** $V \le 1{,}024$ için atomik dağıtarak toplamaları paralel yoğun Tensör Çekirdeği daralmasıyla (`einsum`) değiştirir; $V > 1{,}024$ olduğunda `nnx.Embed` katmanına geri döner.

<!--en:243bd110-->
::: {.slide title="Veri Önbellekleme, Dizi Maskeleme ve Eski Sürüm Eşliği"}

<!--en:d4ed1d1e-->
[G/Ç ve Çerçeve Kapsamı]{.kicker}

<!--en:bd9e0394-->
- **Atomik SHA-1 veri kümesi önbelleği (`download_extract`):** İndirmeleri `tempfile.mkstemp` içine akıtır, `DATA_HUB` karşısında 1 MB SHA-1 parçalarını doğrular, `os.replace` ile atomik olarak yerine taşır ve `.extracted` işaretçisi yazar.

<!--en:9a0bc8f2-->
- **Maskeleme ve eski döngüler:** `sequence_mask` ve `MaskedSoftmaxCELoss` dolgulu belirteçleri sıfırlarken, eski yardımcılar (`train_ch6`, `train_seq2seq`) eski MXNet/TF sekmeleriyle uyumluluğu korur.

<!--en:5e0c30b8-->
::: {.slide title="Kavram Kontrolü: d2l Yardımcı İç Yapısı" only="jax"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:c15f1f46-->
`d2l` içindeki sistemsel ve sayısal tekniklere ilişkin kavrayışınızı sınayın:

<!--en:0c2f1323-->
1. `d2l.ProgressBoard.show()` içinde metot neden `os.environ.get('D2L_NB_CAPTURE') == '1'` denetimi yapar ve `final=False` olduğunda çizimi atlar?

<!--en:7a4580ad-->
2. JAX pekiştirmeli öğrenmede bir etmen, uzunlukları $n = 19$, $n = 47$ ve $n = 58$ olan ardışık üç epizot yığını üzerinde `d2l.padded(states, actions, rewards)` çağırıyor. Kaç farklı dolgulu dizi şekli üretilir ve döndürülen `mask` neden kayıp fonksiyonuna geçirilmelidir?

<!--en:d0f6a0a6-->
3. Sözcük dağarcığı boyutu $1{,}024$ sınırını aştığında `d2l.Embed` neden one-hot matris çarpımından standart dağıtarak toplama yapan `nnx.Embed` yapısına geri döner?

<!--en:034be31e-->
::: {.slide title="Kavram Kontrolü: d2l Yardımcı İç Yapısı (Devamı)" only="jax"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:80b52324-->
1. Etkileşimli not defteri çalıştırmalarında `show(final=False)` birkaç mini yığında bir canlı SVG şeklini günceller. Otomatik kitap derlemesi (`D2L_NB_CAPTURE=1`) sırasında ara yeniden çizimleri atlamak her dönemde matplotlib'i yüzlerce kez çalıştırmayı önler ve kaydedilen not defteri çıktısının **pano başına yalnızca tek bir temiz son şekil** saklamasını sağlar.

<!--en:b4e1bc19-->
2. **Yalnızca 1 şekil (`size = 64`).** `_bucket(n) = 1 << max(6, (n - 1).bit_length())` bağıntısı $n \in [1, 64]$ aralığındaki her değeri $64$ sayısına yuvarladığından XLA güncelleme adımını **yalnızca bir kez** derler. İkili `mask` ($0 \dots n-1$ gerçek satırları için 1, $n \dots 63$ dolgu satırları için 0), sıfırla doldurulmuş yapay satırların yığın ortalamasını veya zamansal fark kaybını bozmamasını sağlar.

<!--en:3fc327ed-->
3. `(B, T, V)` şekilli bir one-hot tensörü $\mathbf{O}$ oluşturmak $O(BTV)$ bellek ve $O(BTVd)$ FLOP gerektirir: atomik çekişmenin en ağır olduğu $V = 256\text{--}1024$ aralığında çok ucuzdur, ancak belirteç sıklıklarının da satırlara daha dengeli dağıldığı $V = 32{,}000\text{--}128{,}000$ ölçeğinde aşırı maliyetlidir.

<!--en:6d3f6571-->
::: {.slide title="Kavram Kontrolü: d2l Yardımcı İç Yapısı" except="jax"}

<!--en:929b7671-3-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:c15f1f46-2-->
`d2l` içindeki sistemsel ve sayısal tekniklere ilişkin kavrayışınızı sınayın:

<!--en:ea8bb0fd-->
`d2l.ProgressBoard.show()` içinde metot neden `os.environ.get('D2L_NB_CAPTURE') == '1'` denetimi yapar ve `final=False` olduğunda çizimi atlar?

<!--en:b09bdd3e-->
**Yanıt:** Etkileşimli not defteri çalıştırmalarında `show(final=False)` birkaç mini yığında bir canlı SVG şeklini günceller. Otomatik kitap derlemesi (`D2L_NB_CAPTURE=1`) sırasında ara yeniden çizimleri atlamak her dönemde matplotlib'i yüzlerce kez çalıştırmayı önler ve kaydedilen not defteri çıktısının **pano başına yalnızca tek bir temiz son şekil** saklamasını sağlar.

<!--en:9bf3fd5a-->
::: {.slide title="Özet: §{num:sec_utils} İçindeki Temel Yardımcı Araçlar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:14d9315f-->
| Kategori | Başlıca semboller (`d2l.*`) | Temel mühendislik düzeneği |

<!--en:292e2397-->
| **İçgözlem** | `HyperParameters.save_hyperparameters` | `__init__` argümanlarını `self.hparams` içine bağlamak için çağıran yığın çerçevesini (`f_back`) inceler |

<!--en:e830811c-->
| **Çizim ve eksenler** | `plot`, `set_axes`, `set_log_ticks`, `ProgressBoard` | SVG çıktısı, dar onluk dilimde $1,2,5$ logaritmik bölmeleri, çift eksenli kayıp/doğruluk düzeni, derleme anı kare kapısı |

<!--en:e3cb32ee-->
| **Uzamsal ve aralıklar** | `show_trace_2d`, `show_images`, `show_heatmaps`, `plot_intervals` | Ortak ısı haritası renk normları, uyarlamalı eşyükselti ızgaraları, yan yana log/doğrusal hata çubukları ve bantlar |

<!--en:7c6a2c5d-->
| **Pekiştirmeli öğrenme ve JAX JIT** | `run_seeds`, `on_grid`, `plot_curves`, `show_grid`, `forward_np`, `padded` | Çoklu tohum ortanca/IQR bantları, ızgara dünyası politika okları, XLA yeniden kullanımı için ikinin kuvvetleriyle kovalama |

<!--en:c6bbed7a-->
| **Görü ve doğal dil işleme** | `FeatureCNN`, `Embed`, `sequence_mask`, `download_extract` | CIFAR-10 algısal öznitelikleri, `@jax.custom_vjp` one-hot gömme geri geçişi, atomik SHA-1 önbelleği |
