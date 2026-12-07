<!--en:b7e6a72e-->
# Ölçekleme Yasaları

<!--en:c4c0d6c2-->
Bir Transformer dil modelini ön eğitirken (:numref:`sec_gpt`) hesaplama faturasını iki makroskopik büyüklük belirler: $L$ Transformer bloğundaki **gömme dışı parametrelerin sayısı $N$** ve optimize ediciden geçirilen **eğitim belirteçlerinin sayısı $D$**. Her belirteç parametre başına öngörülebilir sayıda kayan nokta işlemi (FLOP) gerektirdiğinden, sabit bir $C$ eğitim hesaplama bütçesi (FLOP cinsinden) model boyutu $N$ ile veri bütçesi $D$ arasında doğrudan bir ödünleşim dayatır: daha büyük bir modeli daha az adım mı eğitmeliyiz, yoksa daha küçük bir modeli daha fazla belirteç üzerinde mi?

<!--en:71ccda42-->
Deneysel **sinirsel ölçekleme yasaları** :cite:`kaplan2020scaling`, doğrulama çapraz entropi kaybının $N$ ve $D$ büyüklüklerinde mertebeler boyunca pürüzsüz bir kuvvet yasası yüzeyi $\mathcal{L}(N, D)$ izlediğini ortaya koydu. Ardından :citet:`hoffmann2022training`, sabit $C \approx 6 N D$ ön eğitim hesaplamasında kaybı en aza indirmenin model parametreleri $N^*(C)$ ile eğitim belirteçleri $D^*(C)$ değerlerini **eşit oranda** ölçeklemeyi gerektirdiğini gösterdi ($N^* \propto C^{1/2}, D^* \propto C^{1/2}$; parametre başına yaklaşık $D^* / N^* \approx 20$ belirteç, :numref:`fig_mdl-transformers-chinchilla`). Bu kısım $N \approx 12 L d^2$ parametre sayımını ve $C \approx 6 N D$ FLOP kuralını türetir, her ikisini tam operatör sayaçlarına karşı doğrular, WikiText-103 üzerinde 5 boyut ve 3 belirteç bütçesinden oluşan 15 modelli bir ölçekleme ızgarası çalıştırır ve **çıkarım maliyetini** hesaba katmanın modern açık modelleri neden daha küçük modelleri Chinchilla oranının çok ötesinde eğitmeye yönelttiğini açıklar.

<!--en:b9a7e99d-->
## Parametrelerin ($N \approx 12 L d^2$) ve FLOP Sayısının ($C \approx 6 N D$) Sayımı

<!--en:73aba09e-->
### Bloklar ve Gömmeler

<!--en:3160c592-->
Standart çok başlı dikkate ($H_{\textrm{kv}} = H$) ve $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ genişliğinde `SwiGLU` katmanına (:numref:`sec_transformer-block`) sahip $d$ gizli genişlikli yoğun $L$ bloklu bir `GPT` modelinde:

<!--en:d6cebebe-->
- Her dikkat alt katmanı dört adet $d \times d$ izdüşüm matrisi ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$) tutar: **$4 d^2$** parametre.

<!--en:fdce0f52-->
- Her `SwiGLU` FFN üç matris ($\mathbf{W}_g, \mathbf{W}_1 \in \mathbb{R}^{d \times \frac{8}{3}d}$ ve $\mathbf{W}_2 \in \mathbb{R}^{\frac{8}{3}d \times d}$) tutar: **$8 d^2$** parametre.

<!--en:6a6fc888-->
- Dolayısıyla her blok **$12 d^2$** matris parametresi (artı $2d$ `RMSNorm` kazancı) tutar ve $L$ blok toplamda

  $$N \;=\; 12 L d^2$$

  gömme dışı matris parametresi tutarken, bağlı belirteç gömme tablosu buna $V d$ parametre ekler:

<!--en:8a9d89b6-->
Gömme dışı parametre sayısının (ihmal edilebilir $O(Ld)$ normalleştirme kazançları ve ek girdileri dâhilinde) hem 6 bloklu bayt düzeyindeki `GPT` modelimizde hem de 12 bloklu GPT-2 Small üzerinde $12 L d^2$ değerine eşit olduğunu doğruluyoruz:

<!--en:da12482e-->
### Parametre ve Belirteç Başına Altı FLOP ($C \approx 6 N D$)

<!--en:ab1ec4af-->
Tek bir eğitim belirteci $N = 12 L d^2$ doğrusal izdüşüm parametresi boyunca neden yaklaşık $6 N$ FLOP tüketir?

<!--en:b42a6bac-->
1. **İleri geçiş (belirteç başına $2 N$ FLOP):** Bir $\mathbf{x} \in \mathbb{R}^{d_{\textrm{in}}}$ belirteç vektörünü bir $\mathbf{W} \in \mathbb{R}^{d_{\textrm{in}} \times d_{\textrm{out}}}$ ağırlık matrisiyle çarpmak $d_{\textrm{in}} d_{\textrm{out}}$ çarpma-toplama $= 2 P$ FLOP gerçekleştirir (burada $P = d_{\textrm{in}} d_{\textrm{out}}$ matrisin parametre sayısıdır). $D$ belirteç üzerinden tüm $N$ matris parametresi boyunca toplamak $2 N D$ ileri FLOP verir.

<!--en:3811d602-->
2. **Geri geçiş (belirteç başına $4 N$ FLOP):** $\mathbf{Y} = \mathbf{X}\mathbf{W}$ üzerinden geriye yayılım yapmak belirteç başına $P$ boyutunda *iki* matris çarpımı gerektirir: $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$ ($2P$ FLOP) ve $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ ($2P$ FLOP); bu da toplam $4 N D$ geri FLOP eder.

<!--en:6753554b-->
İleri ve geri geçişleri toplamak temel eğitim hesaplaması yaklaşıklamasını verir :cite:`kaplan2020scaling`:

<!--en:c4d8ba6a-->
($T$ bağlam penceresi uzunluğu üzerindeki $Q K^\top$ ve $A V$ dikkat puanı nokta çarpımlarını eklemek $12 L T d D$ FLOP katarak $6 N D$ değerini $1 + \frac{T}{6d}$ ile çarpar; bu çarpan $T \ll 6d$ olduğu sürece $1$ değerine yakındır. Nedensel bir dikkat matrisinin maskelenmiş yarısını atlayan bir gerçekleştirim bu düzeltmeyi yarıya indirir.)

<!--en:e35a756b-->
### Aritmetiğin Donanım Sayaçlarına Karşı Denetlenmesi

<!--en:b0e9cd2e-->
:eqref:`eq_six_nd` ifadesini `gpt(256, act='gelu')` modelinin tek bir eğitim adımı üzerinde çerçevenin tam FLOP sayımlarına karşı doğrudan doğrulayabiliriz:

<!--en:be97e161-->
PyTorch'un `FlopCounterMode` aracı her operatörün FLOP sayısını sayar.

<!--en:2f0d4996-->
XLA'nın maliyet analizi CPU üzerinde derlenmiş programın FLOP sayısını sayar.

<!--en:3a148e0d-->
Ölçülen geri geçiş, ileri geçişin yaklaşık iki katıdır ($2.0\text{--}2.1\times$) ve $6 N D$ (bağlı çıktı başı ile $12 L T d D$ dikkat puanı terimi hesaba katıldığında) tam operatör sayımıyla yüzde birkaç dâhilinde eşleşir.

<!--en:84b18ab8-->
## WikiText-103 Üzerinde Küçük Ölçekli Bir Ölçekleme Çalışması

<!--en:be99b4fa-->
### Üç Veri Bütçesi Boyunca Beş Model Boyutu

<!--en:1a4381eb-->
Ölçekleme davranışını doğrudan gözlemlemek için WikiText-103 üzerinde **15 modelden** oluşan bir ızgara eğitiyoruz: $N \in [0.3\textrm{M}, 14\textrm{M}]$ gömme dışı parametre aralığını kapsayan beş mimari (`(d, L, H)` için `(96, 3, 4)` değerinden `(384, 8, 8)` değerine kadar) ile üç adım bütçesinin $s \in \{500, 1000, 2000\}$ (bunlar $D \in \{4.10\textrm{M}, 8.19\textrm{M}, 16.38\textrm{M}\}$ eğitim baytına karşılık gelir) çaprazlanması:

<!--en:6f3071c2-->
Derlem yüklendikten sonra, genişlikle ölçeklenmiş $\eta = 2 \times 10^{-3} \cdot (256 / d)$ tepe öğrenme oranlarını kullanarak $5 \times 3 = 15$ `(size, budget)` yapılandırmasının tümünü eğitiyor ve her modelin gömme dışı parametre sayısı `Ns` ile doğrulama çapraz entropisi `val` değerini kaydediyoruz:

<!--en:99d9b157-->
### Model Boyutuna, Veri Bütçesine ve Hesaplamaya Karşı Kayıp

<!--en:544bdad0-->
Her $D$ belirteç bütçesi için doğrulama çapraz entropisini logaritmik eksende gömme dışı parametre sayısı $N$ değerine ve toplam eğitim hesaplaması $C = 6 N D$ büyüklüğüne karşı çizdiriyoruz:

<!--en:32fec6eb-->
Aynı 15 doğrulama kaybını toplam eğitim hesaplaması $C = 6 N D$ değerine karşı yeniden çizdirmek (ve birbirinin $2\times$ katı içinde, benzer hesaplama bütçeli $C \approx 2\text{--}3 \times 10^{14}\textrm{ FLOPs}$ olan üç çalıştırmayı yazdırmak), FLOP bütçesi büyüdükçe hesaplama açısından en uygun model boyutunun nasıl yukarı kaydığını ortaya koyar:

<!--en:9c2394cd-->
İki örüntü öne çıkar:

<!--en:800641f1-->
1. En büyük belirteç bütçesinde ($2{,}000$ adım, $D = 16.4\textrm{M}$ bayt), doğrulama kaybı küçük ve orta modeller boyunca $\log N$ ile neredeyse doğrusal azalır; ancak $2{,}000$ adımın ($D/N \approx 1.2$ bayt/parametre) $14\textrm{M}$ parametreye kıyasla hâlâ veriye aç kaldığı en büyük modelde ($N = 14.16\textrm{M}$) eğri yataylaşır.

<!--en:0d8dc7f6-->
2. 15 çalıştırmanın tümü toplam eğitim FLOP sayısı $C = 6 N D$ karşısında çizdirildiğinde alt zarfları **Pareto-optimal hesaplama sınırını** çizer: düşük hesaplamada küçük modeller kazanır; daha yüksek hesaplamada ise yeterli adım verildiğinde daha büyük modeller onları geçer.

<!--en:0caaf108-->
## Hesaplama Açısından En Uygun Dağıtım (Chinchilla Ölçeklemesi)

<!--en:fa3d0698-->
### Chinchilla Parametrik Yasası

<!--en:dcf8a1fa-->
:citet:`hoffmann2022training` (ve :citet:`Besiroglu.Erdil.Barnett.ea.2024` çalışmasındaki yeniden oturtma), doğrulama kaybı yüzeyi $\mathcal{L}(N, D)$ ifadesini indirgenemez bir metin entropisi tabanı $L_\infty$ ile $N$ ve $D$ cinsinden iki kuvvet yasası cezasının toplamı olarak modeller:

<!--en:0bd0635c-->
### Hesaplama Açısından En Uygun Bölüşüm ($N^*(C)$ ve $D^*(C)$)

<!--en:e67a1825-->
:eqref:`eq_chinchilla_law` ifadesini $C = 6 N D$ kısıtı altında $N$ ve $D$ değişkenlerine göre en aza indirmek ($D = C / (6N)$ yerine koyup $\partial \mathcal{L} / \partial N = 0$ eşitlemek), hem en uygun model boyutu $N^*(C)$ hem de en uygun belirteç bütçesi $D^*(C)$ için kuvvet yasası ölçeklemesi verir:

<!--en:b48111c1-->
burada

<!--en:3c95af28-->
![Aşağıda tanıtılan Besiroglu vd. (2024) yeniden oturtma sabitleriyle Chinchilla yasasının parametreler ve eğitim belirteçleri üzerindeki kayıp eşyükselti eğrileri. Kesikli çizgiler: eşit hesaplama bütçeleri $C = 6ND$; noktalar: her bütçenin hesaplama açısından en uygun modeli; turuncu çizgi: hesaplama açısından en uygun yol. Chinchilla'nın karesi kendi bütçesinin en uygun noktasının üzerine oturarak noktasını örter; Chinchilla'nınkine yakın bir bütçedeki Llama 3 8B ise en uygun boyutun onda birinde, yoldan oldukça uzakta yer alır.](../img/mdl-transformers-chinchilla.svg)

<!--en:fa5e0893-->
$\alpha \approx \beta \approx 0.34\text{--}0.37$ olduğundan üsler $a \approx b \approx 0.5$ koşulunu sağlar: eğitim hesaplaması $C$ büyüklüğü $100\times$ arttığında hem model boyutu $N^*$ hem de eğitim belirteçleri $D^*$ yaklaşık $\sim 10\times$ artar ve hesaplama açısından en uygun $D^* / N^* \approx 20$ belirteç/parametre oranını kabaca sabit tutar.

<!--en:c3d85ec4-->
Bu soruya verilen ilk yanıt bu değildi. İki yıl önce :citet:`kaplan2020scaling` aynı türden kuvvet yasaları oturtmuş ve fazladan hesaplamanın büyük kısmının modele gitmesi gerektiği sonucuna varmıştı: $N^* \propto C^{0.73}$; bu da veriye yalnızca $D^* \propto C^{0.27}$ bırakır (:numref:`fig_mdl-transformers-kaplan-chinchilla`). İki çalışma başlıca öğrenme oranı çizelgesi yüzünden ayrışır. Kaplan vd. tüm çalıştırmalar için tek bir çizelge kullanmış ve daha küçük belirteç bütçelerinin kayıplarını öğrenme oranının henüz sönümlenmediği ara kontrol noktalarından okumuştu. Bu durum daha az belirteç üzerinde eğitimi gerçekte olduğundan daha kötü gösterir ve verinin sağladığı yararı olduğundan küçük gösterir. Ayrıca modelleri de küçüktü; en fazla $1.5\textrm{B}$ parametreye çıkıyordu. Hoffmann vd. $16\textrm{B}$ parametreye varan modeller eğitti ve kosinüs çizelgesini her çalıştırmanın uzunluğuyla eşleştirdi. Yukarıdaki ızgaramız da aynısını yaptı; 15 çalıştırmasının her birinin kendine ait bir kosinüs ufkuna sahip olmasının nedeni budur (Alıştırma :exref:`ex_scaling-laws-frozen-learning-rate` aksi durumda ne olacağını ölçer).

<!--en:6bd3bd5e-->
![Yayımlanmış iki üs olan $0.73$ (Kaplan vd.) ve $0.5$ (Hoffmann vd.) altında eğitim hesaplamasına karşı hesaplama açısından en uygun model boyutu. Her iki doğru da $10^{18}$ FLOP noktasında aynı modelden geçirilir ve yalnızca eğimleri makalelerden gelir. $100\times$ daha büyük bir bütçe ilk üs altında $29\times$, ikinci üs altında ise $10\times$ daha büyük bir model gerektirir. Kare işareti Chinchilla modelini gösterir.](../img/mdl-transformers-kaplan-chinchilla.svg)

<!--en:d1633d65-->
Aşağıdaki `optimum` işlevi, Chinchilla'nın eğitim bütçesi olan $C = 5.76 \times 10^{23}$ FLOP noktasında :eqref:`eq_chinchilla_optimum` ifadesini bir kez Hoffmann vd. tarafından yayımlanan sabitlerle, bir kez de Besiroglu vd. çalışmasındaki yeniden oturtmayla hesaplar:

<!--en:5168d889-->
### Çıkarım İçin Chinchilla Optimumunun Ötesinde Eğitim

<!--en:e7c562b1-->
Llama 3 8B (:numref:`fig_mdl-transformers-chinchilla`), aynı $C \approx 7 \times 10^{23}$ FLOP ön eğitim hesaplamasında Chinchilla açısından en uygun bir $70\textrm{B}$ modelini $1.4\textrm{T}$ belirteç üzerinde eğitmek yerine neden 8B parametreli bir modeli $15\textrm{T}$ belirteç üzerinde (parametre başına $D / N \approx 1{,}875$ belirteç, yani Chinchilla oranının neredeyse $100\times$ katı) eğitti?

<!--en:1fcebce4-->
Çünkü Chinchilla, dağıtım sonrasında modeli sunarken harcanan $2 N D_{\textrm{inf}}$ çıkarım FLOP sayısını ve KV önbelleği belleğini göz ardı ederek **yalnızca $6 N D$ ön eğitim FLOP sayısını** en aza indirir :cite:`Sardana.Portes.Doubov.ea.2024`. Sabit kayıplı bir $\mathcal{L}(N, D) = \mathcal{L}_{\textrm{target}}$ eşyükselti eğrisi boyunca ilerlemek, $15\textrm{T}$ belirteç üzerinde aşırı eğitilmiş bir 8B modelinin Chinchilla dağıtımlı bir $30\textrm{B}\text{--}40\textrm{B}$ modeline yakın bir kayba ulaştığını, buna karşılık sonraki her çıkarım belirtecini sunmayı $4\text{--}5\times$ daha ucuz kıldığını gösterir:

<!--en:30ac03ff-->
## Özet

<!--en:ac4cdbb6-->
SwiGLU ($d_{\textrm{ff}} \approx \frac{8}{3}d$) kullanan $d$ genişlikli yoğun $L$ katmanlı bir Transformer, **$N \approx 12 L d^2$** gömme dışı matris parametresi (dikkatte $4 L d^2$ ve FFN içinde $8 L d^2$) içerir ve $D$ belirteç üzerinde **$C \approx 6 N D$** eğitim FLOP'u tüketir ($2 N D$ ileri ve $4 N D$ geri, :eqref:`eq_six_nd`). $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ **Chinchilla ölçekleme yasası** (:eqref:`eq_chinchilla_law`) altında, sabit $C = 6 N D$ ön eğitim hesaplamasında doğrulama kaybını en aza indirmek parametreleri ve belirteçleri $a = \beta/(\alpha+\beta) \approx 0.5$ ve $b = \alpha/(\alpha+\beta) \approx 0.5$ üsleriyle ölçekler (:eqref:`eq_chinchilla_optimum`–:eqref:`eq_chinchilla_allocation`) ve parametre başına kabaca $D^* / N^* \approx 20$ belirteç verir. **Yaşam boyu çıkarım hesaplamasını** ($2 N D_{\textrm{inf}}$) ve sunum gecikmesini hesaba katmak ise toplam hesaplama optimumunu sabit kayıplı eşyükselti eğrisi boyunca parametre başına yüzlerce veya binlerce belirteç üzerinde aşırı eğitilmiş daha küçük $N$ modellerine doğru kaydırır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:517384ad-->
1. **Dikkat puanı FLOP düzeltmesi ($1 + T / (6d)$).** :eqref:`eq_six_nd` ifadesi, $\mathbf{Q}\mathbf{K}^\top$ ve $\mathbf{A}\mathbf{V}$ dikkat puanı/değer çarpımlarını ve $\mathbf{H}^{(L)}\mathbf{E}^\top$ çıktı başını dışarıda bırakır.
   1. $d$ genişlikli ve $T$ pencere uzunluklu $L$ bloklu bir modelde ileri dikkat nokta çarpımlarının pencere başına $4 L T^2 d$ FLOP (belirteç başına $4 L T d$ FLOP), ileri + geri dikkat nokta çarpımlarının ise belirteç başına $12 L T d$ FLOP (veya FlashAttention nedensel simetriden yararlandığında $6 L T d$) gerçekleştirdiğini gösterin.
   2. $6 L T d$ değerinin $6 N = 72 L d^2$ değerine oranını alarak nedensel dikkatin bağıl olarak $T / (12 d)$ (veya nedensel döşeme atlama olmadan $T / (6 d)$) FLOP kesri eklediğini gösterin. Dikkat hangi $T^*$ bağlam uzunluğunda Llama 3 8B ($d = 4096$) modelinin doğrusal izdüşüm FLOP sayısına eşitlenir?

<!--en:f84661f4-->
2. **Ölçekleme ızgarasında toplam ve gömme dışı parametreler.** 5 boyutlu WikiText-103 taramamızdaki her model, $V d$ çarpımının $12 L d^2$ değerinin en fazla yaklaşık $7\%$ kadarı olduğu bir bayt sözcük dağarcığı ($V = 256$) kullandı. Aynı beş `(d, L, H)` omurgası bunun yerine $V = 128{,}256$ belirteçlik bir BPE sözcük dağarcığı (Llama 3) kullansaydı `census` hesabını tekrarlayın. Gömme tablosu en küçük (`d=96, L=3`) ve en büyük (`d=384, L=8`) modelde toplam parametrelerin kaçta kaçını oluştururdu ve :citet:`kaplan2020scaling` kuvvet yasalarını neden $N_{\textrm{total}}$ yerine $N_{\textrm{non-emb}} = 12 L d^2$ karşısında oturtur?
   :exlabel:`ex_scaling-laws-embedding-count`

<!--en:8e91ef28-->
3. **Kosinüs sönümleme ufku ve sabit adım ufku.** 15 çalıştırmalı ölçekleme çalışmamızda her $s \in \{500, 1000, 2000\}$ bütçesi, öğrenme oranını $s$ adımında sıfıra indiren kendine ait bir kosinüs çizelgesi çalıştırdı (çizelgeyi çalıştırmanın uzunluğuyla eşleştirmek, :citet:`hoffmann2022training` çalışmasının :citet:`kaplan2020scaling` çalışmasına getirdiği kritik düzeltmeydi). Orta ölçekli `(192, 4, 6)` modeli için üç bütçeyi, `LMOptimizer` içinde tek bir sabit `num_steps=2000` kosinüs ufku kullanarak ve yalnızca 500, 1000 ve 2000 adımlarındaki doğrulama kaybını okuyarak yeniden çalıştırın. $s = 500$ ve $s = 1000$ noktalarında öğrenme oranını sönümlememek kısa çalıştırmaların kaybını ne kadar fazla tahmin eder?
   :exlabel:`ex_scaling-laws-frozen-learning-rate`

<!--en:a47d04bb-->
4. **Chinchilla yasasını 15 noktalı ızgaramıza oturtma.** `scipy.optimize.minimize` (veya ızgara araması + doğrusal olmayan en küçük kareler) kullanarak :eqref:`eq_chinchilla_law` ifadesinin $(L_\infty, A, B, \alpha, \beta)$ parametrelerini WikiText-103 taramamızda ölçülen 15 `(N, D, val_loss)` noktasına oturtun. Bayt düzeyindeki 15 noktalı ızgara hangi $a = \beta/(\alpha+\beta)$ ve $b = \alpha/(\alpha+\beta)$ ölçekleme üslerini üretir?
   :exlabel:`ex_scaling-laws-fit-grid`

<!--en:a20fe21b-->
5. **$D_{\textrm{inf}}$ çıkarım talebiyle yaşam boyu hesaplama optimizasyonu.** $D$ belirteç üzerinde eğitilen ve $D_{\textrm{inf}}$ çıkarım belirteci sunmak üzere dağıtılan $N$ boyutlu bir model, yaşam boyu toplam $C_{\textrm{tot}}(N, D) = 6 N D + 2 N D_{\textrm{inf}}$ FLOP tüketir.
   1. $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta} = \mathcal{L}_{\textrm{target}}$ üzerinde Lagrange çarpanlarını kullanarak yaşam boyu hesaplama minimumu $(N^*, D^*)$ noktasında marjinal oranın şu bağıntıyı sağladığını gösterin:

      $$\frac{\beta B (D^*)^{-\beta}}{\alpha A (N^*)^{-\alpha}} \;=\; \frac{6 N^* D^*}{6 N^* D^* + 2 N^* D_{\textrm{inf}}} \;=\; \frac{1}{1 + \frac{D_{\textrm{inf}}}{3 D^*}}.$$

   2. $D_{\textrm{inf}} = 0$ olduğunda bunun $\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$ Chinchilla dengesini geri verdiğini doğrulayın ve $D_{\textrm{inf}} \in \{10\textrm{T}, 100\textrm{T}, 500\textrm{T}\}$ belirteç iken $\mathcal{L}_{\textrm{target}} = \mathcal{L}(70\textrm{B}, 1.4\textrm{T})$ noktasında $(N^*, D^*)$ değerlerini sayısal olarak çözün.
   :exlabel:`ex_scaling-laws-training-for-inference`

<!--en:ad025382-->
6. **Aktivasyon kontrol noktalaması ve $8 N D$ kuralı.** Blok düzeyinde tam aktivasyon kontrol noktalaması, ileri geçiş sırasında ($2 N D$ FLOP) her bloğun yalnızca $\mathbf{X}^{(\ell-1)}$ girdisini kaydeder ve geriye yayılım sırasında geri matris çarpımlarını ($4 N D$ FLOP) hesaplamadan önce her bloğun ileri geçişini bir kez yeniden hesaplar. Aktivasyon kontrol noktalamasının ön eğitim hesaplama formülünü $C \approx 6 N D$ ifadesinden $C \approx 8 N D$ biçimine dönüştürdüğünü gösterin ve sabit $C$ FLOP bütçesinde :eqref:`eq_chinchilla_optimum` içinde $6$ yerine $8$ koymanın $N^*(C)$ ve $D^*(C)$ büyüklüklerini nasıl ölçeklediğini bulun.

<!--en:128c43b6-->
[Tartışmalar](https://d2l.discourse.group/t/36780)

<!--en:e771fb7a-->
Sinirsel Ölçekleme Yasaları ve Hesaplama Açısından En Uygun Eğitim (Chinchilla)<br>**N ≈ 12Ld² ve C ≈ 6ND · 15 modelli ölçekleme ızgarası · IsoFLOP eşyükselti eğrileri · Chinchilla optimumu · çıkarım için aşırı eğitim**

<!--en:01b31777-->
::: {.slide title="10²⁵ FLOP'luk Bir Çalıştırma Neden Başlamadan Önce Planlanmalıdır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:57bce442-->
- Öncü bir dil modelinin ön eğitimi, binlerce GPU üzerinde aylarca süren tek seferlik, tekrarlanamaz bir sermaye harcamasıdır (405B parametreli Llama 3 için $3.8 \times 10^{25}\text{ FLOPs}$).

<!--en:c7f196dd-->
- **Temel kaynak dağıtımı sorusu:** Sabit bir $C \approx 6 N D$ eğitim hesaplama bütçesi verildiğinde, $\mathcal{L}(N, D)$ doğrulama kaybını en aza indirmek için $C$ bütçesini $N$ model parametreleri ile $D$ eğitim belirteçleri arasında nasıl bölmeliyiz?

<!--en:6e893d87-->
::: {.slide title="Parametre Sayımı: Bloklar (12Ld²) ve Gömmeler (Vd)"}

<!--en:90b25bbf-->
[Parametre Muhasebesi]{.kicker}

<!--en:4fe3c052-->
$H_{\text{kv}} = H$ ve `SwiGLU` ($d_{\text{ff}} \approx \frac{8}{3}d$) kullanan $d$ genişlikli yoğun $L$ bloklu bir Transformer modelinde her blok $4d^2$ dikkat ağırlığı ve $8d^2$ FFN ağırlığı tutar:

<!--en:c85e2d1a-->
- **Küçük sözcük dağarcığı ($V = 256$ bayt):** Gömme tablosu $4.79\text{M}$ parametreli modelimizin yalnızca $1.4\%$ kadarıdır ($N_{\text{blocks}} = 12.01\,L d^2$).

<!--en:d5514c9c-->
- **Büyük BPE sözcük dağarcığı (GPT-2 Small içinde $V = 50{,}257$):** Gömme ve konum tabloları $124.4\text{M}$ parametrenin $39.4\text{M}$ ($31.6\%$) kadarını tutarken, 12 blok $85.0\text{M}$ ($12.02\,L d^2$) tutar.

<!--en:fd08bfb3-->
::: {.slide title="Parametre Sayımının Gerçekleştirilmesi"}

<!--en:90b25bbf-2-->
[Parametre Muhasebesi]{.kicker}

<!--en:445b2c32-->
::: {.slide title="Eğitim Neden Parametre ve Belirteç Başına Altı FLOP Tutar?"}

<!--en:65fdc80c-->
[C ≈ 6ND Yasası]{.kicker}

<!--en:4998f802-->
- $D$ belirteç boyunca $P = d_{\text{in}} d_{\text{out}}$ parametreli her $\mathbf{Y} = \mathbf{X}\mathbf{W}$ doğrusal izdüşümü için:
  $$C \approx \underbrace{2 N D}_{\text{forward}} + \underbrace{4 N D}_{\text{backward}} = 6 N D$$

<!--en:3f5f8bbe-->
- **İleri ($2P$ FLOP/belirteç):** $\mathbf{Y} = \mathbf{X}\mathbf{W}$.

<!--en:d3bf5a09-->
- **Geri ($4P$ FLOP/belirteç):** Aktivasyon gradyanı $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$ ($2P$) + ağırlık gradyanı $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ ($2P$).

<!--en:80ec9019-->
::: {.slide title="Dikkat Puanı Nokta Çarpımlarının Hesaba Katılması"}

<!--en:547e34fe-->
[Dikkat FLOP Terimi]{.kicker}

<!--en:b0e8eced-->
- Her bloğun içinde dikkat ayrıca $\mathbf{Q}\mathbf{K}^\top$ ve $\mathbf{A}\mathbf{V}$ çarpımlarını hesaplar (belirteç başına $24d^2$ doğrusal izdüşüm FLOP'una karşılık belirteç başına $4Td$ ileri FLOP); bu da $T / (6d)$ (veya nedensel döşeme atlamayla $T / (12d)$) oranında bağıl bir düzeltme verir.

<!--en:8416a8ec-->
- **Kısa bağlam ($T \ll 6d$):** Bayt düzeyindeki GPT modelimizde ($T = 128, d = 256$) yalnızca $\approx +8\%$.

<!--en:5e7f7910-->
- **Uzun bağlam kesişimi ($T \ge 6d$):** Llama 3 8B modelinde ($d = 4{,}096$) $T = 6d = 24{,}576$ belirteçte izdüşüm FLOP sayısına eşitlenir.

<!--en:04d9fdad-->
::: {.slide title="C ≈ 6ND Yasasını Tam Donanım Sayaçlarıyla Doğrulama" only="pytorch"}

<!--en:f795cc80-->
[Deneysel FLOP Denetimi]{.kicker}

<!--en:6eebfcbf-->
$(64, 128)$ yığını ($D_{\text{step}} = 8{,}192$ belirteç) üzerinde `gpt(256, act='gelu')` modelinin tam bir ileri + geri adımını `FlopCounterMode` ile ölçmek analitik türetmeyi doğrular:

<!--en:447e8b6d-->
Tam matris çarpımı FLOP sayımı **$1.082 \times 6 N D$** noktasına oturarak $1 + \frac{4 L T d}{2 N} = 1.082$ değeriyle virgülden sonra üç basamağa kadar eşleşir ve geri/ileri oranı **$\mathbf{2.00}$** ($2 N D$ karşısında $4 N D$) olur.

<!--en:1bfbea00-->
::: {.slide title="C ≈ 6ND Yasasını Tam Donanım Sayaçlarıyla Doğrulama" only="jax"}

<!--en:f795cc80-2-->
[Deneysel FLOP Denetimi]{.kicker}

<!--en:83d14f1a-->
$(64, 128)$ yığını ($D_{\text{step}} = 8{,}192$ belirteç) üzerinde `gpt(256, act='gelu')` modelinin tam bir ileri + geri adımını derlenmiş adımın HLO `cost_analysis()` çıktısıyla ölçmek analitik türetmeyi doğrular:

<!--en:518ebe35-->
HLO maliyet analizi **$1.116 \times 6 N D$** ve **$2.06$** geri/ileri oranı bildirir; bu değerler matris çarpımı tahmini olan $1 + \frac{4 L T d}{2 N} = 1.082$ ve $2$ oranının ($2 N D$ karşısında $4 N D$) yüzde birkaç üzerindedir.

<!--en:25750c16-->
::: {.slide title="WikiText-103 Üzerinde 15 Modelli Deneysel Ölçekleme Çalışması"}

<!--en:e531ac0c-->
[Ölçekleme Izgarası Tasarımı]{.kicker}

<!--en:43d4b08f-->
Sinirsel ölçekleme yasalarını doğrudan gözlemlemek için gömme dışı parametre sayısı $N$ üzerinde $43\times$ aralığı ve üç $D$ veri bütçesini kapsayan $5 \times 3$ boyutunda **15 bayt düzeyinde GPT** ızgarası eğitiyoruz:

<!--en:7e8a068b-->
| Deneysel eksen | 15 çalıştırmalı ızgaramızdaki değerler | Kapsam ve amaç |

<!--en:bdfc8c0d-->
| **5 omurga boyutu `(d, L, H)`** | `(96, 3, 4)`, `(128, 3, 4)`, `(192, 4, 6)`, `(256, 6, 8)`, `(384, 8, 8)` | $N \in [0.33\text{M},\; 14.16\text{M}]$ gömme dışı parametre ($43\times$ aralık) |

<!--en:b44b3ffd-->
| **3 adım bütçesi ($s$ adım)** | $500$, $1{,}000$, $2{,}000$ adım (adım başına $8{,}192$ bayt) | $D \in \{4.1\text{M},\; 8.2\text{M},\; 16.4\text{M}\}$ bayt ($270\text{M}$ derlemin $\le 6\%$ kadarı) |

<!--en:0844045d-->
| **Genişlikle ölçekli tepe ÖO** | $\eta_{\max}(d) = 2 \times 10^{-3} \cdot (256 / d)$ | En uygun AdamW öğrenme oranı $d$ genişliğiyle ters orantılı ölçeklenir |

<!--en:d94ec85a-->
| **Eşleştirilmiş kosinüs ufku** | Isınma $\max(100, s/10)$, kosinüs $s$ adımında $0$ değerine iner | Her çalıştırma kendi tavlama çizelgesinin sonunda değerlendirilir |

<!--en:c95a1b47-->
::: {.slide title="Tuzak: Sabit Ufuklar Ölçekleme Üslerini Çarpıtır"}

<!--en:80b628f4-->
[Deneysel Yöntem Tuzağı]{.kicker}

<!--en:2db1feaa-->
- **Hoffmann vd. (2022) çalışmasının Kaplan vd. (2020) düzeltmesi:** Tek bir $2{,}000$ adımlık kosinüs çizelgesinde $500$. adımdaki öğrenme oranı hâlâ tepe noktasına yakındır ($\eta_{500} \approx 0.9\,\eta_{\max}$).

<!--en:46964393-->
- **Sistematik küçük bütçe yanlılığı:** Tavlanmamış bir çizelgenin ara kontrol noktalarını okumak kısa çalıştırmaların kaybını yapay biçimde şişirerek ek $D$ belirteçlerini ek $N$ parametrelerinden daha az değerli gösterir.

<!--en:9b405c36-->
::: {.slide title="Izgara Sonuçları: Tek Başına N Büyüdüğünde Azalan Getiriler"}

<!--en:3819a9f6-->
[Deneysel Ölçekleme Yüzeyi]{.kicker}

<!--en:96a546c8-->
- **Sabit $D$ belirteçte $N$ değerini artırmak:** Model boyutunu $0.59\text{M} \to 1.77\text{M}$ aralığında üç katına çıkarmak kaybı $0.05\text{--}0.09\text{ nats}$ düşürürken, $4.72\text{M} \to 14.16\text{M}$ aralığında üç katına çıkarmak yalnızca $0.02\text{--}0.04\text{ nats}$ kazandırır; çünkü $500\text{--}2{,}000$ adım $14.16\text{M}$ modelini veriye aç bırakır.

<!--en:c6ff6572-->
- **Sabit $N$ boyutunda $D$ değerini artırmak:** Belirteçleri dört katına çıkarmak ($4.1\text{M} \to 16.4\text{M}$) her model boyutunda doğrulama kaybını **$0.20\text{--}0.27\text{ nats}$** düşürür.

<!--en:dc0bfcc0-->
::: {.slide title="IsoFLOP Ödünleşimi: Daha Uzun Eğitilen Küçük Modeller Kazanır"}

<!--en:cc89a756-->
[Pareto Hesaplama Sınırı]{.kicker}

<!--en:4a2a1b2c-->
- **15 çalıştırmanın tümünü toplam $C = 6 N D$ FLOP değerine karşı çizdirmek:** Farklı model boyutlarına ait eğrilerin $C$ hesaplamasında örtüştüğü yerde **daha fazla belirteç üzerinde eğitilen daha küçük model** tutarlı biçimde daha düşük doğrulama kaybına ulaşır.

<!--en:e41fb840-->
- **Somut IsoFLOP karşılaştırması:**
  - Model $N = 14.16\text{M}$, veri $D = 4.1\text{M}$ ($C = 3.5 \times 10^{14}$): **$1.42\text{ nats}$**
  - Model $N = 4.72\text{M}$, veri $D = 8.2\text{M}$ ($C = 2.3 \times 10^{14}$): **$1.34\text{ nats}$**
  - Model $N = 1.77\text{M}$, veri $D = 16.4\text{M}$ ($C = 1.7 \times 10^{14}$): **$1.29\text{ nats}$** (*yarı* FLOP maliyetinde en düşük kayıp).

<!--en:aa7ee6b2-->
::: {.slide title="Chinchilla Parametrik Ölçekleme Yasası"}

<!--en:ad7f80de-->
[Parametrik Kayıp Yüzeyi]{.kicker}

<!--en:87174072-->
- Hoffmann vd. (2022) doğrulama kaybı $\mathcal{L}(N, D)$ ifadesini üç toplamsal terime ayrıştırır:
  $$\mathcal{L}(N, D) = L_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

<!--en:d00ebf57-->
- **Entropi tabanı ($L_\infty \approx 1.7\text{--}1.8$):** Doğal dilin indirgenemez entropisi.

<!--en:c0b133b6-->
- **Model kapasitesi ($A / N^\alpha$) ve veri örneği ($B / D^\beta$):** $\alpha \approx 0.35, \beta \approx 0.37$ üslü kuvvet yasası cezaları.

<!--en:65d4d0d7-->
::: {.slide title="Hesaplama Açısından En Uygun N*(C) ve D*(C) Bölüşümünü Türetme"}

<!--en:96ee8bde-->
[Kısıtlı Optimizasyon]{.kicker}

<!--en:6a370cef-->
Sabit bir $C = 6 N D$ hesaplama bütçesi altında $\mathcal{L}(N, D)$ kaybını en aza indirmek için $D = C / (6N)$ eşitliğini $\mathcal{L}(N, C/(6N))$ içine yerleştirin ve $N$ değişkenine göre türevi sıfıra eşitleyin:

<!--en:73fcc85d-->
- **Marjinal getirileri eşitleme ($\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$):** Hesaplama optimumunda sonlu model cezası ile sonlu veri cezası orantılı hızlarda küçülür:
  $$N^*(C) = G\left(\frac{C}{6}\right)^a, \qquad D^*(C) = G^{-1}\left(\frac{C}{6}\right)^b$$
  burada $a = \frac{\beta}{\alpha + \beta}$, $b = \frac{\alpha}{\alpha + \beta}$ ve $G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$ olur.

<!--en:293c5ae9-->
- **Eşit ölçekleme ($a \approx b \approx 0.5$):** $\alpha \approx \beta$ olduğundan $C$ hesaplamasını $100\times$ ölçeklemek **hem $N^*$ hem de $D^*$ büyüklüğünü $\sim 10\times$** ölçekler.

<!--en:837229fa-->
::: {.slide title="IsoFLOP Eşyükselti Eğrileri ve Hesaplama Açısından En Uygun Yol"}

<!--en:9914b045-->
[Geometrik Sezgi]{.kicker}

<!--en:8e4846b4-->
- **IsoFLOP bütçe doğruları (kesikli, log-log eksenlerinde eğim $-1$):** Sabit $C = 6 N D$ eğitim hesaplaması doğruları.

<!--en:8c24a580-->
- **Hesaplama açısından en uygun sırt (turuncu doğru, eğim $\approx +1$):** Her bütçe doğrusunun mümkün olan en düşük kayıp eşyükselti eğrisine değdiği $(N^*(C), D^*(C))$ teğet noktalarını birleştirir.

<!--en:a3700fa1-->
- **Parametre başına 20 belirteç kuralı:** Turuncu yol boyunca parametre başına $D^* / N^* \approx 20$ belirteç düşer ($1.4\text{T}$ belirteç üzerinde `Chinchilla` 70B).

<!--en:bc13df1d-->
::: {.slide title="IsoFLOP Eşyükselti Eğrileri ve Hesaplama Açısından En Uygun Yol (Devamı)"}

<!--en:9914b045-2-->
[Geometrik Sezgi]{.kicker}

<!--en:6c12c439-->
Chinchilla'nın $C = 5.76 \times 10^{23}$ FLOP bütçesinde yayımlanmış iki oturtma için kapalı biçimli $N^*(C), D^*(C)$ optimumunun hesaplanması:

<!--en:9569ad11-->
::: {.slide title="Kaplan (2020) ve Chinchilla (2022) Sonuçlarını Uzlaştırma"}

<!--en:13b166b0-->
[Üsler Neden Değişti?]{.kicker}

<!--en:f3ded24d-->
- **Kaplan vd. (2020):** Tavlanmamış ÖO çizelgelerinden ara kayıpları okuyarak ve $V d$ gömme parametrelerini dışarıda bırakarak $N^* \propto C^{0.73}, D^* \propto C^{0.27}$ buldu.

<!--en:019278e0-->
- **Chinchilla (2022) ve tekrarlar:** Kosinüs sönümleme ufkunu her $s$ bütçesiyle eşleştirmek ve toplam parametreleri/FLOP sayısını hesaba katmak $N^* \propto C^{0.50}, D^* \propto C^{0.50}$ ($D^* / N^* \approx 20$) sonucunu verir.

<!--en:d0c703e0-->
::: {.slide title="Dağıtılan Modeller Neden Chinchilla Oranının Çok Ötesinde Eğitilir?"}

<!--en:acef1204-->
[Çıkarım Duyarlı Ölçekleme]{.kicker}

<!--en:b34a3f48-->
Son dönem açık ağırlıklı modellerin kendi Chinchilla ön eğitim optimumlarına göre nerede konumlandığına bakın:

<!--en:4f730c05-->
- **Chinchilla yalnızca ön eğitim maliyetini ($6 N D$) optimize eder:** Yayımlandıktan sonra modeli sunarken harcanan çıkarım FLOP sayısına (üretilen belirteç başına $2 N$) ve VRAM tüketimine **sıfır maliyet** atar.

<!--en:f49b6d65-->
- **Optimum yakınında sığ kayıp eğrileri:** `Llama 3 8B` modelini $15\text{T}$ belirteç üzerinde ($1{,}875\text{ tokens/param}$, o bütçe için Chinchilla açısından en uygun boyutun $0.10\times$ katı) eğitmek, Chinchilla açısından en uygun $\sim 80\text{B}$ modeline kıyasla yalnızca $+0.054\text{ nats}$ ek kayıp öderken **her çıkarım belirtecinin üretimini $\sim 10\times$ daha ucuz** kılar.

<!--en:8f110e0c-->
::: {.slide title="Yaşam Boyu Hesaplama: Ön Eğitim ve Sunumu Dengeleme"}

<!--en:ffcf5006-->
[Toplam Sahip Olma Maliyeti]{.kicker}

<!--en:dc1a06a2-->
- $D$ eğitim belirteci ve üretilen $D_{\text{inf}}$ çıkarım belirteci boyunca toplam yaşam boyu hesaplama şöyledir:
  $$C_{\mathrm{lifetime}}(N, D) = 6 N D + 2 N D_{\mathrm{inf}}$$

<!--en:f82da7cc-->
- **Eşit kayıplı 34B Chinchilla modeline karşı Llama 3 8B ($D = 15\text{T}$) için geri ödeme eşiği:** Fazladan harcanan $5.9 \times 10^{23}$ peşin eğitim FLOP'u, üretilen belirteç başına $5.2 \times 10^{10}\text{ FLOPs}$ tasarruf sağlar ve **$D_{\text{inf}} \approx 11.3\text{T}$ çıkarım belirtecinden** sonra kendini amorti eder.

<!--en:3fd13d7a-->
::: {.slide title="Kavram Kontrolü: FLOP Muhasebesi ve Bütçe Dağıtımı"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:025f4585-->
Üç hesaplamayla ölçekleme yasalarına ilişkin kavrayışınızı sınayın:

<!--en:684dcdda-->
1. **GPT-2 Small hesaplaması ve dikkat düzeltmesi:** GPT-2 Small toplam $N = 124\text{M}$ parametre içerir ($d = 768$) ve $T = 1{,}024$ bağlam uzunluğunda kabaca $D = 10\text{B}$ belirteç üzerinde eğitilmiştir. $6ND$ eğitim FLOP değerini ve bağıl $T / (6d)$ dikkat puanı düzeltmesini tahmin edin.

<!--en:26099519-->
2. **100× hesaplama bütçesi genişlemesi:** Bir laboratuvar ön eğitim hesaplama bütçesi $C$ değerini $100\times$ artırırsa ($10^{23}$ değerinden $10^{25}\text{ FLOPs}$ düzeyine), Chinchilla hesaplama açısından en uygun yolunda ($a \approx b \approx 0.5$) kalmak için model parametreleri $N^*$ ve eğitim belirteçleri $D^*$ büyüklüklerini hangi çarpanlarla ölçeklemelidir?

<!--en:86abd34e-->
3. **Aktivasyon kontrol noktalaması ($8ND$):** Blok düzeyinde tam aktivasyon kontrol noktalaması, geriye yayılım ($4ND$) sırasında ileri geçişi ($2ND$) bir kez yeniden hesaplar. Bu durum belirteç başına eğitim maliyeti formülünü nasıl değiştirir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:8f73aac5-->
1. **$C \approx 6 \times (1.24 \times 10^8) \times 10^{10} \approx \mathbf{7.4 \times 10^{18}\text{ FLOPs}}$** olur ve dikkat terimi doğrusal izdüşümlerin üzerine $T / (6d) = 1024 / (6 \times 768) \approx \mathbf{22.2\%}$ ekler.

<!--en:59176b1f-->
2. Hem $N^*$ hem de $D^*$ büyüklüğü **$100^{0.5} = \mathbf{10\times}$** ölçeklenir ve parametre başına $D^* / N^* \approx 20$ belirteç oranını değişmez tutar.

<!--en:055a1c49-->
3. Katman başına $O(1)$ aktivasyon belleği karşılığında toplam eğitim hesaplaması $33\%$ artarak $C \approx 6 N D$ değerinden **$C \approx (2 + 2 + 4) N D = \mathbf{8 N D}$** düzeyine çıkar.

<!--en:e3222d32-->
::: {.slide title="Özet: Parametre, FLOP ve Chinchilla Ölçekleme Yasaları"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:8702d295-->
| Yasa / büyüklük | Formül | Pratik anlamı ve pratik kural |

<!--en:e6dac5e6-->
| **Gömme dışı parametreler** | $N \approx 12 L d^2$ ($4 L d^2$ dikkat $+ 8 L d^2$ FFN) | Yoğun modellerde $<1\%$ hata payıyla tamdır; bağlı gömmeler için $V d$ ekleyin |

<!--en:a9c049c2-->
| **Eğitim FLOP sayısı** | $C \approx 6 N D \cdot \bigl(1 + \frac{T}{6d}\bigr)$ | $2ND$ ileri $+ 4ND$ geri; dikkat yalnızca $T \gtrsim 6d$ olduğunda baskın çıkar |

<!--en:9d4de3d2-->
| **Chinchilla kayıp yüzeyi** | $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ | Entropi tabanı, kapasite hatası ve veri hatası olarak toplamsal ayrıştırma |

<!--en:02db57ea-->
| **Hesaplama açısından en uygun bölüşüm** | $N^*(C) \propto C^{\frac{\beta}{\alpha+\beta}} \approx C^{0.5},\; D^*(C) \propto C^{0.5}$ | $N$ ve $D$ değerlerini $\sqrt{C}$ ile eşit ölçekleyin; $D^* / N^* \approx 20\text{ tokens/param}$ oranını koruyun |

<!--en:93494dbf-->
| **Çıkarım açısından en uygun kayma** | $\mathcal{L}(N,D)=\mathcal{L}_0$ boyunca $6 N D + 2 N D_{\text{inf}}$ değerini en aza indir | Sunum maliyetini düşürmek için daha küçük modelleri $200\text{--}2{,}000\text{ tokens/param}$ düzeyine kadar eğitin |
