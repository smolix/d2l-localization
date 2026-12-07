<!--en:07a5ff2e-->
# Dikkat Devreleri

<!--en:8fb72da2-->
:numref:`sec_queries-keys-values` içinde belirtildiği üzere bir dikkat ısı haritası katmanın ne hesapladığına dair bir kanıt değil bir hipotezdir. Isı haritası bir başın nereye baktığını gösterir ki bu da hesaplamanın yalnızca yarısıdır; başın çıktıya gerçekte ne yazdığı değer ve çıktı izdüşümlerine bağlıdır. Bir belirtece keskin biçimde dikkat yönelten bir baş o belirtecin kimliğini kopyalayabilir, tek bir alt uzay özniteliğini çıkarabilir veya ihmal edilebilir büyüklükte bir vektör ekleyebilir.

<!--en:5483a8f3-->
Eğitilmiş dikkat başlarının ne hesapladığını anlamak için yalnızca dikkate dayalı `TinyCharLM` dil modeli (:numref:`sec_positional-information`) üzerinde :citet:`Elhage.Nanda.Olsson.ea.2021` tarafından geliştirilen mekanistik devre formülasyonunu benimsiyoruz. Her baş *artık akış* üzerinde en fazla $d_h$ kerteli iki çift doğrusal/doğrusal operatöre ayrışır: hangi konumlara dikkat yöneltileceğini belirleyen bir *QK devresi* ve dikkat yöneltilen vektörlerin çıktı logitlerini nasıl değiştireceğini belirleyen bir *OV devresi*. Bu ayrışımı kullanarak tek katmanlı bir modelin neden ikilileri (bigram) ve atlamalı üçlüleri (skip-trigram; tek belirteç kopyalama dahil) ifade edebildiğini ama bağlam içi örüntü tamamlamayı ($[\mathrm{A}][\mathrm{B}] \ldots
[\mathrm{A}] \to [\mathrm{B}]$) gerçekleştiremediğini, buna karşılık iki katmanlı bir modelin bir *önceki belirteç başını* bir *eşleştir ve kopyala başıyla* birleştirerek bir *tümevarım başı* oluşturabildiğini gösteriyoruz :cite:`Olsson.Elhage.Nanda.ea.2022`. Son olarak ağırlık incelemesi ve nedensel baş kazımalarıyla bu devre hipotezini sınıyoruz.

<!--en:a0d5299d-->
## Devreler ve Artık Akış

<!--en:97dde2ec-->
### QK ve OV Devreleri

<!--en:6520a2c0-->
`TinyCharLM` (:numref:`subsec_tinycharlm`) içinde $\mathbf{e}_{x_i} \in \mathbb{R}^d$ ($d = 128$) belirteç gömmeleri, her biri MLP, normalleştirme veya ek girdi terimi içermeyen $d_h =
d/H = 32$ genişlikli $H = 4$ nedensel dikkat başından oluşan $N$ artık bloktan geçer ve ardından bağlı bir $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ gömme çözme izdüşümüne girer.

<!--en:fc500027-->
Belirteç vektörlerini $\mathbf{h}_j \in \mathbb{R}^d$ sütun vektörleri olarak yazdığımızda her baş $\mathbf{h}_j$ vektörünü $\mathbf{W}_v \in \mathbb{R}^{d_h \times d}$ ile izdüşürür ve $\sum_{j \le i} \alpha_{ij} \mathbf{W}_v
\mathbf{h}_j$ ağırlıklı toplamını oluşturur. Bloğun çıktı matrisini baş başına bir adet olmak üzere $H$ adet $\mathbf{W}_o \in \mathbb{R}^{d \times d_h}$ sütun dilimine bölmek, bitiştirme ve izdüşüm adımını bağımsız baş katkılarının toplamı olarak ifade eder:

<!--en:a0c5bf54-->
Benzer biçimde $i$ sorgu konumu ile $j$ anahtar konumu arasındaki softmax öncesi puan, $\mathbf{W}_q, \mathbf{W}_k \in \mathbb{R}^{d_h \times d}$ olmak üzere $(\mathbf{W}_q \mathbf{h}_i)^\top (\mathbf{W}_k \mathbf{h}_j) /
\sqrt{d_h}$ değerindedir. Dolayısıyla her baş, kertesi en fazla $d_h$ olan $d \times d$ boyutlu iki matrisle eksiksiz biçimde tanımlanır :cite:`Elhage.Nanda.Olsson.ea.2021`:

<!--en:0ad8fe51-->
* **QK devresi** $\mathbf{W}_{\mathrm{QK}}$ (veya RoPE altında $\mathbf{W}_q^\top
  \mathbf{R}_{j-i} \mathbf{W}_k$, :numref:`subsec_pos-rope`), başın *nereye* dikkat yönelteceğini yönetir.

<!--en:b1ec01dc-->
* **OV devresi** $\mathbf{W}_{\mathrm{OV}}$, bir kaynak konumuna dikkat yöneltildiğinde başın hedef konumuna *hangi* vektörü yazacağını yönetir.

<!--en:884a1a25-->
Tekil çarpanlar yerine $\mathbf{W}_{\mathrm{QK}}$ ve $\mathbf{W}_{\mathrm{OV}}$ çarpımlarını incelemek ayar serbestliğini ortadan kaldırır (tersinir her $\mathbf{G} \in \mathbb{R}^{d_h \times d_h}$ için $\mathbf{W}_o \mathbf{G}^{-1}$ ve $\mathbf{G}\mathbf{W}_v$ bire bir aynı $\mathbf{W}_{\mathrm{OV}}$ matrisini üretir) ve $d_h$ kerteli alt uzay darboğazını açık hale getirir.

<!--en:7e9f97de-->
### Katmanlar Boyunca Artık Temsiller

<!--en:9dc74be1-->
$\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$ olarak tanımlandığında $\ell \in \{1, \ldots,
N\}$ bloğu $i$ konumundaki temsili toplamsal olarak günceller:

<!--en:0f0d95f2-->
ve bağlı çıktı başı $\mathbf{z}_i = \mathbf{E}\,
\mathbf{h}_i^{(N)}$ logitlerini üretir. $\mathbf{h}_i^{(0)}, \ldots,
\mathbf{h}_i^{(N)}$ dizisi $i$ konumundaki *artık akıştır* (:numref:`fig_residual-stream`): her başın toplamsal olarak okuyup yazdığı paylaşılan bir iletişim kanalı işlevi görür.

<!--en:e75097b9-->
![Artık akış. Her konum gömmesinden çıktı logitlerine kadar bir vektör taşır. QK devresi $\alpha_{3j}$ dikkat ağırlıklarını belirlerken OV devresi dikkat yöneltilen her vektörün hedef akışa katkısını belirler.](../img/mdl-attention-residual-stream.svg)

<!--en:8f2af948-->
### İkililer, Atlamalı Üçlüler ve Tek Katmanın Sınırları

<!--en:47f2be2d-->
:eqref:`eq_stream-update` bağıntısını derinliğe göre açmak $N$ dikkat katmanının hangi fonksiyonları ifade edebildiğini ortaya koyar:

<!--en:30bdff45-->
* **Sıfır blok ($N = 0$):** $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$ olur ve simetrik, pozitif yarı tanımlı $\mathbf{E}\mathbf{E}^\top$ Gram matrisi üzerinden yalnızca kısıtlı belirteç ikilisi logitlerini modeller (Alıştırma :exref:`ex_what-attention-computes-tied-bigrams`).

<!--en:510045ab-->
* **Tek blok ($N = 1$):**

  $$
  \mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^{H} \sum_{j \leq i} \alpha_{ij}^{m}\; \mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^{m}\,\mathbf{e}_{x_j}.
  $$
  :eqlabel:`eq_one-layer-paths`

  Her baş terimi $x_j \ldots
  x_i \to x_{\textrm{next}}$ biçiminde bir *atlamalı üçlü* kuralı gerçekleştirir (örneğin *"in"* sözcüğünden daha önceki *"keep"* sözcüğüne dikkat yöneltip *"mind"* olasılığını yükseltmek veya doğrudan $x_j$ belirtecini yükselterek *kopyalamak*).

<!--en:da2791f3-->
* **İki blok ($N = 2$) ve tümevarım başı:** Bir bağlamın $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ içerdiğini ve modelin bağlam içi aramayla $[\mathrm{B}]$ belirtecini tahmin etmesi gerektiğini varsayalım. Tek bloklu bir model içerik eşleştirmeyle bunu yapamaz: $j$ konumundan $[\mathrm{B}]$ değerini kopyalamak için bir başın $j$ konumuna dikkat yöneltmesi gerekir, ancak :eqref:`eq_one-layer-paths` içinde $j$ konumundaki anahtar yalnızca $\mathbf{e}_{x_j} = \mathbf{e}_{[\mathrm{B}]}$ gömmesine bağlıdır ve öncülü olan $x_{j-1} =
  [\mathrm{A}]$ hakkında hiçbir şey bilmez.

  İki blok bu sorunu *K-bileşimi* ile çözer (:numref:`fig_induction-circuit`, Alıştırma :exref:`ex_what-attention-computes-paths`): blok 1 içinde bir *önceki belirteç başı* $-1$ konum farkına dikkat yöneltir ve $j$ konumundaki $\mathbf{h}_j^{(1)}$ artık akışına $x_{j-1} =
  [\mathrm{A}]$ bilgisini yazar; blok 2 içinde ise bir *tümevarım başı* kendi $[\mathrm{A}]$ sorgusunu $\mathbf{h}_j^{(1)}$ içindeki bu anahtar özniteliğiyle eşleştirir ve OV devresini kullanarak $x_j = [\mathrm{B}]$ belirtecini tahmin logitlerine kopyalar.

<!--en:ec65f413-->
![Tümevarım devresi iki katmana yayılır. Katman 1 içinde bir önceki belirteç başı her belirtecin öncülünü kendi akışına yazar; böylece B konumundaki anahtar "A'dan sonra gelir" bilgisini duyurabilir. Katman 2 içinde tümevarım başının QK devresi mevcut A belirtecini bu duyuruyla eşleştirir ve OV devresi B belirtecini tahmine kopyalar.](../img/mdl-attention-induction-circuit.svg)

<!--en:988058d1-->
## Kopyalama ve Tümevarım

<!--en:dadd9db6-->
### Yinelenen Dizi Görevi

<!--en:fd2b32de-->
Gradyan inişinin bu iki katmanlı devreyi keşfedip keşfetmediğini sınamak için *yinelenen rastgele belirteçlerden* oluşan yapay diziler üzerinde eğitim yapıyoruz: her dizi $64$ boyutlu bir sözcük dağarcığından düzgün dağılımla $L \in [L_{\min}, L_{\max}]$ uzunluğunda rastgele bir örüntü çeker ve bunu $64$ uzunluğuna ulaşana dek uç uca döşer. Her örüntü sıfırdan çekildiğinden ilk kopya ($t < L$) öngörülemezdir (rastgele tahmin çapraz entropisi $\log 64
\approx 4.16$ nat). Örüntünün yeniden başladığı $t = L$ konumundaki belirteç de öngörülemezdir: bağlamında henüz hiçbir şey tekrarlanmamıştır ve model $L$ uzunluğunu bilemez. Bu nedenle $t \le L$ hedeflerini ilk kopya olarak sayıyoruz. Sonraki kopyalar ($t > L$) ise bağlam içi aramayla bağlamdan tahmin edilebilir.

<!--en:e7df75f3-->
`eval_copy` fonksiyonu ilk kopya ($t \le L$) üzerindeki çapraz entropiyi, sonraki kopyalar ($t > L$) üzerindeki çapraz entropiyi ve sonraki kopyalardaki ilk-1 doğruluğunu ölçer:

<!--en:af51fdbb-->
### Sabit Konum Farklı Çözüm

<!--en:3fc218c8-->
Değişken periyotları sınamadan önce örüntü periyodunun $L = 32$ değerinde sabitlendiğini varsayalım. *Tek bloklu* bir model (`num_blks=1, bias=True`) ikinci kopyada kolayca $100\%$ doğruluğa ulaşır:

<!--en:b3b2bfad-->
Devre çözümlememiz içerik tabanlı tümevarımın iki katman gerektirdiğini ortaya koyduğu halde tek bir katman ardıl belirteci nasıl kopyalayabilir? $L = 32$ sabit olduğunda $i + 1$ konumundaki hedef belirteç her zaman $j = i - 31$ sabit farkındaki belirtece eşittir. Sabit ek girdili sorgu ve anahtarlara sahip tek bir RoPE başı hiç içerik eşleştirmeden yalnızca $-31$ bağıl farkına dikkat yöneltebilir (Alıştırma :exref:`ex_what-attention-computes-shortcut-bias`). `model_shortcut` modelini $L = 24$ periyotlu örüntüler üzerinde (hedefin $-23$ farkında yattığı durumda) değerlendirmek bu kestirme yolu anında açığa çıkarır: dikkat $-31$ farkında kilitli kalır ve doğruluk rastgele tahmin düzeyine ($1/64 \approx 0.02$) çöker:

<!--en:a3bd48f8-->
### İki Bloklu Tümevarım Devresi

<!--en:19b936d7-->
Örüntü periyodunu $L \in \{16, \ldots, 32\}$ kümesinden düzgün dağılımla örneklemek sabit konum farklı her türlü kestirmeyi ortadan kaldırır. Tümü `bias=False` ayarlı üç bağımsız iki bloklu modeli ve tek bloklu bir kontrol modelini $5{,}000$ adım boyunca eğitiyoruz:

<!--en:dad9bbc2-->
Üç iki bloklu koşunun tamamı sonraki kopyalarda $90\%$ üzerinde doğruluğa (yaklaşık $0.2$–$0.4$ nat kayba) ulaşırken tek bloklu model $3$ nat üzerinde ($\sim 10\%$ doğrulukta, yalnızca bağlamda görünen belirteçlerin tekli kümesini yükselterek) takılır. İlk kopya kaybı her koşuda $\log 64$ rastgele tahmin değerinin biraz *üzerinde* sonlanır. Dört modelin tamamı bağlamda daha önce geçmiş belirteçleri kayırmayı öğrenmiştir ve ilk periyotta bu özgüven yersizdir: bir belirteç ilk periyotta şans eseri tekrarlandığında iki bloklu model onun daha önceki ardılını tahmin eder. Üstelik eğitim eğrisi başlangıçtaki bir düzlüğün ardından ani bir evre geçişi sergiler:

<!--en:74cb450f-->
## Devre İçin Kanıtlar

<!--en:75d397ff-->
`model_two` modelinin :numref:`fig_induction-circuit` içindeki iki adımlı tümevarım devresini gerçekten gerçekleştirip gerçekleştirmediğini doğrulamak için (1) dikkat haritalarını, (2) OV kopyalama matrislerini ve (3) baş kazımalarını inceliyoruz.

<!--en:7d300a69-->
### Öğrenilen Başların Dikkat Örüntüleri

<!--en:a3111dc1-->
$L = 24$ periyotlu bir test dizisinde devremiz, en az bir blok-1 başının bir konum geriye ($j = i - 1$) dikkat yöneltmesi ve $i \ge
24$ olduktan sonra blok-2 başlarının $j = i + 1 - L = i - 23$ tümevarım hedefine dikkat yöneltmesi gerektiğini öngörür:

<!--en:a5a6cfd6-->
Değişken $L \in \{16, \ldots,
32\}$ örüntü uzunlukları ve her üç koşu boyunca bu iki rolü nicelleştirmek üzere `head_scores`, her başın önceki belirteç ($j = i - 1$) ve tümevarım hedefi ($i \ge L$ için $j = i + 1 - L$) üzerindeki ortalama dikkat ağırlığını hesaplar:

<!--en:8d20f638-->
Her koşuda bir ile üç arasında blok-1 başı önceki belirteç başı olarak uzmanlaşırken blok-2 başları dikkati şu tümevarım hedefinde yoğunlaştırır: $j = i + 1

<!--en:f21f8c94-->
- L$.

<!--en:1c548db7-->
### Kopyalama Matrisi

<!--en:3b1569b2-->
$j$ konumuna dikkat yöneltmek ancak blok 2'nin OV devresi $x_j$ belirtecinin logitini yükseltiyorsa $x_j$ tahminini üretir.

<!--en:ed1a3e57-->
ifadesi, bir bloğun toplanmış OV devresi $a$ belirtecini tutan konumlardaki ortalama artık akış vektörü $\bar{\mathbf{h}}_a$ (veya ham $\mathbf{e}_a$ gömmesi) değerini okuduğunda $b$ belirtecine atanan logit artışını göstersin. Kopyalama yapan bir OV devresinde neredeyse tüm $64$ satır boyunca satır maksimumu köşegen üzerinde ($b = a$) yer alır (rastgele tahminde ise $1/64 \approx 0.02$):

<!--en:5c509a52-->
`diagonal_share(copy_matrix(...))` değerini her üç iki bloklu eğitim koşusunda (hem ortalama blok-1 artık akışı $\bar{\mathbf{h}}_a$ hem de ham $\mathbf{e}_a$ belirteç gömmeleri üzerinde) ve tek bloklu kontrol modelinde değerlendirmek, OV devresinin köşegene yakın bir kopyalama matrisi oluşturduğunu gösterir:

<!--en:81054cb5-->
Burada öğretici iki incelik öne çıkar: (1) tek bloklu kontrol modeli *de* köşegen bir OV kopyalama matrisi öğrenir; bu durum QK K-bileşimi olmadan yalnızca OV kopyalamasının bağlam içi ardılları getiremediğini gösterir (bkz. Alıştırma :exref:`ex_what-attention-computes-k-composition`); (2) blok 2, köşegen payının koşudan koşuya büyük değişkenlik gösterdiği tek başına ham $\mathbf{e}_a$ gömmelerine kıyasla blok-1 akışı $\bar{\mathbf{h}}_a$ üzerinden çok daha güvenilir kopyalama yapar.

<!--en:ae39b506-->
### Baş Kazıması

<!--en:44e946a9-->
Nedensel gerekliliği sınamak amacıyla `ablate`, bir bloktaki seçili başların $\mathbf{W}_o^m$ çıktı izdüşümü dilimini sıfırlar. Blok 1'in önceki belirteç başlarını (puanı $> 0.2$ olanları) kaldırmayı, blok 1'in kalan başlarını kaldırmayı ve blok 2'nin tümevarım başlarını en güçlüden en zayıfa doğru birikimli olarak kaldırmayı karşılaştırıyoruz:

<!--en:2f113c13-->
Eğitilmiş üç iki bloklu modelin tümüne `ablate` uygulamak, blok 1'in önceki belirteç başlarını veya blok 2'nin en güçlü tümevarım başlarını kaldırdığımızda sonraki kopya çapraz entropisinin ve kopyalama doğruluğunun ne ölçüde bozulduğunu nicelleştirir:

<!--en:b721adcb-->
Blok 1'in önceki belirteç başlarını kazımak sonraki kopya doğruluğunu tek bloklu model düzeyi olan $0.2$ altına çökertir ve bunların gerekliliğini doğrular. İlginç biçimde blok 1'in *diğer* başlarını kazımak da erişimi bozar: `copy_matrix` blok 1'in dönüştürdüğü akışa dayandığından (ve sıfır kazıması normalleştirilmemiş bir ağda akış normlarını kaydırdığından; ortalama kazıması için bkz. Alıştırma :exref:`ex_what-attention-computes-circuit-ablation`) blok 2 bu başlara da bağımlıdır. Blok 2 içinde ise dört baş tümevarım iş yükünü yedekli olarak paylaşır; doğruluğun rastgele tahmin düzeyine düşmesi için birden fazla başın kazınması gerekir.

<!--en:6a9930c4-->
## Bağlam İçinde Öğrenme

<!--en:c68500e1-->
### Görülmemiş Örüntülere Genelleme

<!--en:8684f784-->
$64^{16} \approx 8 \times 10^{28}$ olası örüntü bulunduğundan her test dizisi yenidir ve eğitim dağılımı genelinde tüm belirteç çiftleri eşit olasılıklıdır. Tümevarım devresi bağlam penceresindeki tek bir görünümden her belirteci anında kendi ardılına bağlar; bu, *bağlam içinde öğrenmenin* en yalın örneğidir:

<!--en:52f1826f-->
Doğruluk ilk kopyadaki (ve içerik eşleştirmenin henüz tekrarlanan bir belirteç görmediği $t = 24$ yeniden başlama sınırındaki) $1/64$ değerinden $25$ konumunda yaklaşık $0.8$ değerine ve birkaç konum sonra $0.9$ üzerine sıçrar.

<!--en:efbdf9fd-->
Yeniden başlamadan sonra kalan hatayı ne açıklar? Bir belirteç $L$ belirteçli örüntü içinde farklı ardıllarla $K > 1$ kez göründüğünde yalnızca mevcut belirteç üzerinden eşleştirme yapmak belirsizlik taşır: $K$ görünüm arasından düzgün rastgele seçim yapmak $1/K$ olasılıkla başarılı olur. $L = 24$ ve $p = 1/64$ için bir belirteç örüntü içinde $1 - (63/64)^{23} \approx 0.30$ olasılıkla tekrarlanır ve tek belirteçli düzgün eşleştirme toplam doğruluk için şu değeri öngörür:

<!--en:ba2e09f9-->
ve yalnızca tekrarlanan belirteçler üzerinde $\approx 0.47$ verir. Test konumlarını $K = 1$ (tekil) ile $K > 1$ (tekrarlanan) olarak ayırmak, üç koşunun tekil belirteçlerde $0.97$ ve üzerine, tekrarlanan belirteçlerde ise $0.47$ tek belirteçli temel çizgisinin oldukça üzerinde yaklaşık $0.7$–$0.9$ düzeyine ulaştığını gösterir. Burada sınamadığımız makul bir neden, modelin daha uzun $n$-gram bağlamını da eşleştirmesi ve belirli RoPE konum farklarını tercih etmesidir (Alıştırma :exref:`ex_what-attention-computes-paths`):

<!--en:b32a8533-->
### Daha Büyük Modellerde Tümevarım Başları

<!--en:0c8550c3-->
:citet:`Olsson.Elhage.Nanda.ea.2022`, farklı ölçeklerdeki dil modellerinde tümevarım başlarının genel bağlam içinde öğrenmenin ortaya çıkışıyla eşzamanlı olarak ani bir evre geçişi sırasında oluştuğunu göstermiştir (Alıştırma :exref:`ex_what-attention-computes-text`). Kopyalama ve bulanık örüntü tamamlamanın ötesinde dikkat katmanları regresyon görevlerinde bağlam içi gradyan adımlarını da gerçekleştirebilir (Alıştırma :exref:`ex_what-attention-computes-in-context-regression`, :cite:`Oswald.Niklasson.Randazzo.ea.2023`); bununla birlikte önceden eğitilmiş dil modellerinin bağlam içinde bu yolla öğrenip öğrenmediği tartışmalıdır :cite:`Shen.Mishra.Khashabi.2024`.

<!--en:9f19e80d-->
Çözümlememiz normalleştirmesiz ve MLP'siz bir modele dayandı; gerçek bir Transformer bloğu ise (:numref:`chap_transformers`) her ikisini de içerir. Her biri ana fikri değiştirmeden yöntemi değiştirir. Katman normalleştirmesi akışı kendi normuna göre yeniden ölçekler; bu yüzden akıştan logitlere giden dönüşüm ancak bu ölçek sabit tutulduğunda doğrusaldır; devre çözümlemeleri ölçeği gözlenen değerinde dondurup kalan kısmı eskisi gibi ele alır. MLP'ler hiçbir dikkat örüntüsünden geçmeyen yollar ekler ve bir MLP, bir başın çıktısını sonraki bir baş okumadan önce yeniden yazabilir. Son olarak eğitilmiş dil modellerindeki tümevarım başları bulanık eşleştirme yapar: daha önce görülenlerle bire bir aynı değil yalnızca benzer olan belirteçler için de $[\mathrm{A}^*][\mathrm{B}^*] \ldots [\mathrm{A}] \to [\mathrm{B}]$ tamamlamasını gerçekleştirir.

<!--en:2c4350f5-->
## Açıklama Olarak Dikkat Ağırlıkları

<!--en:7f9ed73a-->
İncelememiz dikkat ısı haritalarının tek başına mekanistik açıklama olarak neden yetersiz kaldığını ortaya koyar:

<!--en:1c4952b0-->
* **Önemli başların sıradan haritaları olabilir:** Blok 1'in önceki belirteç başı olmayan başları ısı haritalarında etkisiz görünüyordu; buna rağmen kazınmaları blok 2'nin erişimini bozdu.

<!--en:74426518-->
* **Keskin haritaların etkisi ihmal edilebilir olabilir:** Önceden eğitilmiş dil modellerinde boşta kalan başlar ağırlıklarının büyük bölümünü sıkça OV vektörü sıfıra yakın norma sahip ilk belirtece (bir *dikkat yutağına*) koyar :cite:`Xiao.Tian.Chen.ea.2024,Gu.Pang.Du.ea.2025`.

<!--en:c4d031e1-->
:numref:`tab_induction-evidence` tümevarım devresini doğrulamak için kullanılan kanıt sıradüzenini özetler.

<!--en:53e70893-->
:Düzeylerine göre tümevarım başı yorumuna ilişkin kanıtlar.

<!--en:513c843a-->
| bu bölümdeki kontrol | kanıt düzeyi | desteklenen sonuç | kalan sınırlılık |

<!--en:7bd7c8ae-->
| sonraki kopya kaybı | davranışsal | iki blok yinelenen belirteç görevini çözer, tek blok çözemez | hiçbir iç bileşeni belirlemez |

<!--en:dc1997fb-->
| periyot değişimi | girdi müdahalesi | sabit periyotlu model içeriği değil konumu kullanır | girdiyle birlikte görevi de değiştirir |

<!--en:43077ecc-->
| baş puanları | aktivasyon | başlar öngörülen konum farklarıyla dikkat yöneltir | değer dönüşümünü dışarıda bırakır |

<!--en:3bf5165d-->
| kopyalama matrisi | ağırlıklar ve ortalama aktivasyonlar | blok 2'nin OV devreleri belirteçleri kopyalar | geri getirme yapamayan modelde de bulunur |

<!--en:1bce30ca-->
| baş kazıması | bileşen müdahalesi | sonraki kopya tahmini yalnızca önceki belirteç başlarına değil blok 1'in tamamına ve blok 2'nin tümevarım başlarına ihtiyaç duyar | sıfırlama akışı eğitim dağılımının dışına taşır |

<!--en:30ac03ff-->
## Özet

<!--en:063b2e90-->
Her dikkat başı artık akış üzerinde kertesi en fazla $d_h$ olan iki matris aracılığıyla etki eder: nereye dikkat yönelteceğini yöneten bir **QK devresi** $\mathbf{W}_q^\top \mathbf{W}_k$ ve hedef konumuna hangi vektörü yazacağını yöneten bir **OV devresi** $\mathbf{W}_o \mathbf{W}_v$. Tek bir dikkat katmanı ikilileri ve (tek belirteç kopyalama dahil) atlamalı üçlüleri temsil edebilirken bağlam içindeki yeni $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$ örüntülerini tamamlamak, bir **önceki belirteç başı** ile eşleştirip kopyalayan bir **tümevarım başının** artık akış üzerinden birleşebilmesi için en az iki katman gerektirir. Değişken periyotlu yinelenen rastgele örüntüler üzerinde eğitilen iki bloklu bir model keskin bir evre geçişiyle $90\%$ üzerinde bağlam içi doğruluğa ulaşırken sabit bir periyot tek bloklu bir modelin kırılgan bir konumsal kestirmeyi sömürmesine yol açar. Dolayısıyla bir başın pratikte ne hesapladığını ortaya koymak; dikkat örüntüsü sondalarını, OV ağırlık incelemesini ve nedensel baş kazımalarını bir arada kullanmayı gerektirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:b68fb3bc-->
1. **Bağlı ikililer.** Sıfır bloklu bir modelde $a$ belirtecinden sonra $b$ belirtecinin logiti $\mathbf{e}_b^\top \mathbf{e}_a$ olduğundan modelin hangi ardılı tercih edeceğini tek başına gömmelerin geometrisi belirler. $\mathbf{e}_b^\top \mathbf{e}_a$ o satırın en büyük logiti olduğunda $b$ belirtecine $a$ belirtecinin *en güçlü ardılı* diyelim ve beraberlik bulunmadığını varsayalım.
    1. Tüm gömmeler aynı norma sahipse her belirtecin en güçlü ardılının kendisi olduğunu gösterin.
    1. Eşit norm varsayımını kaldırın. $b \neq a$ olan bir belirtecin ancak $\|\mathbf{e}_b\| >
       \|\mathbf{e}_a\|$ olduğunda $a$ belirtecinin en güçlü ardılı olabileceğini gösterin ve buradan en güçlü ardılların $k \geq 2$ için $a_1 \to a_2 \to \cdots \to a_k \to a_1$ biçiminde bir döngü oluşturamayacağı sonucuna varın.
    1. Bir derlemde `t` karakterinin en sık ardılının `h`, `h` karakterininkinin `e`, `e` karakterininkinin boşluk ve boşluğunkinin `t` olduğunu varsayın. Ne kadar uzun süre eğitilirse eğitilsin hiçbir sıfır bloklu modelin bu dördünü aynı anda en güçlü ardıl olarak üretemeyeceğini gösterin.
    1. Tek bloklu bir modelde ilk konumdaki her baş yalnızca o konuma dikkat yöneltir. Oradaki logitleri OV devrelerinden kurulan bir $\mathbf{M}$ matrisi için $\mathbf{E}\mathbf{M}
       \mathbf{e}_{x_0}$ olarak yazın ve önceki şıklardaki iki kısıtın da $\mathbf{E}\mathbf{M}\mathbf{E}^\top$ matrisine neden uygulanmadığını açıklayın.
   :exlabel:`ex_what-attention-computes-tied-bigrams`

<!--en:40336399-->
1. **İki blok içinden geçen yollar.** $T$ belirteçlik bir dizi üzerinde $H$ başlı $N$ bloktan oluşan bir modelin dikkat örüntülerini sabitleyin ve elemanları $\alpha_{ij}^{\ell m}$ olan $T \times T$ boyutlu matrisi $\mathbf{A}^{\ell m}$ ile gösterin.
    1. $N = 2$ için :eqref:`eq_stream-update` logitlerini yol terimlerinin bir toplamı halinde açın. Blok 1'in $m$ başından ve blok 2'nin $m'$ başından geçen yolun, $\mathbf{A}^{2m'}\mathbf{A}^{1m}$ örüntüsüne ve $\mathbf{W}_{\mathrm{OV}}^{2m'}\mathbf{W}_{\mathrm{OV}}^{1m}$ OV devresine sahip tek bir baş gibi davrandığını gösterin ve bu devrenin kertesini üstten sınırlayın.
    1. $N$ blok için yol terimlerinin sayısını bulun ve `model_two` için bu sayıyı hesaplayın.
    1. Eğitilmiş bir modelde blok 2'nin örüntüleri sabit değildir: blok 2'nin QK devresi aracılığıyla $\mathbf{h}^{(1)}$ akışına bağlıdır. $\mathbf{h}_i^{(1)}$ ve $\mathbf{h}_j^{(1)}$ ifadelerini :eqref:`eq_qkov` puanında yerine koyun ve bir blok-1 başının çıktısını sorgu tarafının mı, anahtar tarafının mı yoksa her ikisinin birden mi içerdiğine göre terimleri gruplayın. Bu terimlere *Q-bileşimi* ve *K-bileşimi*, ilk şıktaki yola ise *V-bileşimi* adı verilir :cite:`Elhage.Nanda.Olsson.ea.2021`. :numref:`fig_induction-circuit` içindeki tümevarım devresi hangi tür terime dayanır?
    1. Blok 1 içinde $-1$ ve $-2$ konum farklarına dikkat yönelten başlar bulunduğunda iki bloğun iki belirteçli $(x_{i-1}, x_i)$ ön eki üzerinde eşleşme yapabildiğini gösterin ve eşleşmenin her yarısını hangi bileşim teriminin taşıdığını belirtin.
   :exlabel:`ex_what-attention-computes-paths`

<!--en:4af21001-->
1. [code] **Ek girdisiz kestirme.** :numref:`subsec_fixed-offset-shortcut` içindeki sabit konum farklı modelin izdüşüm ek girdileri vardır.
    1. Bir başın döndürme öncesindeki sorgu ve anahtarı her konumda aynı sabit $\mathbf{q}$ ve $\mathbf{k}$ vektörleri olsun. $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ özdeşliğini kullanarak puanın yalnızca $j - i$ farkına bağlı olduğunu gösterin ve puanın $-31$ farkında en büyük değerini alması için $\mathbf{q}$ ile $\mathbf{k}$ vektörlerinin nasıl seçilebileceğini açıklayın.
    1. Toplamsal ek girdi olmadığında her sorgu ve anahtar akışın doğrusal bir fonksiyonudur. Bir başın neredeyse sabit sorgular ve anahtarlar üretebilmesi için belirteç gömmelerinin ne içermesi gerekir?
    1. Metindeki tek bloklu modeli `bias=False` ayarıyla üç kez eğitin ve ikinci kopya doğruluğunu ve her başın 31 farkındaki dikkat ağırlığını raporlayın. Kestirme, ek girdiler olmadan ne kadar güvenilir biçimde oluşur ve periyot-24 sondasından sağ çıkabilir mi?
   :exlabel:`ex_what-attention-computes-shortcut-bias`

<!--en:3fe27ab2-->
1. **Hiçbir şeyi değiştirmeyen ağırlıklar.** :eqref:`eq_stream-update` gereği $i$ sorgusunda bir başın çıktısı $\mathbf{W}_{\mathrm{OV}} \sum_j \alpha_{ij}\, \mathbf{h}_j$ biçimindedir ve softmax maskelenmemiş bir anahtar üzerindeki her $\alpha_{ij}$ ağırlığını pozitif yapar. :citet:`Jain.Wallace.2019`, eğitilmiş metin sınıflandırıcılarında birbirinden oldukça farklı dikkat dağılımlarının çoğu zaman tahmini değiştirmeden bıraktığını bulmuş ve dikkat ağırlıklarının tahminleri açıklamadığı sonucuna varmıştır.
    1. $n$ anahtar üzerinde $\boldsymbol{\alpha}_i$ ile aynı baş çıktısını veren dikkat dağılımlarının, $\boldsymbol{\alpha}_i$ civarında boyutu en az $n - 1 - d_h$ olan bir afin alt uzay parçası içerdiğini gösterin. `model_two` modeline verilen 63 belirteçli bir girdinin son sorgusu için bu sınırı hesaplayın.
    1. İlk şıktaki alternatifler, tıpkı :citet:`Jain.Wallace.2019` çalışmasındakiler gibi her seferinde tek bir girdi için kurulmuştur. :citet:`Wiegreffe.Pinter.2019`, bir alternatifin ancak tek bir eğitilmiş model neredeyse aynı tahminleri yaparken her girdide böyle alternatifler üretiyorsa açıklamaya karşı kanıt sayılabileceğini savunmuştur. İlk şıktaki boyut hesabının böyle bir modelin var olup olmadığı hakkında neden hiçbir şey söylemediğini açıklayın ve `model_two` için buna karar verecek bir deney tasarlayın.

<!--en:e95788ec-->
1. [code] **Sıfır ve ortalama kazıması.** :numref:`subsec_head-ablation` içindeki kazımalar bir başın çıktısını sıfıra eşitler.
    1. `proj` matrisinde bir başa ait sütunları sıfırlamanın artık akıştan tam olarak o başın katkısını neden kaldırdığını açıklayın. Bir blok-1 başı kaldırıldığında hangi dikkat örüntüleri değişmeden kalır ve hangileri değişebilir?
    1. Eğitim sırasında bir başın çıktısı hiçbir zaman sıfır değildir; bu nedenle sıfırlama akışı modelin hiç görmediği durumlara taşır. *Ortalama kazıması* bunun yerine $m$ başının $\mathbf{o}_m$ çıktısını konumlar ve diziler üzerindeki $\bar{\mathbf{o}}_m$ ortalamasıyla değiştirir. Bunu gerçekleştirin: `bias=True` ile bir `TinyCharLM` kurun, sıfır `qkv` ek girdileriyle `model_two` ağırlıklarını içine kopyalayın, `proj` matrisinde $m$ başının sütunlarını sıfırlayın ve `proj` ek girdisini sıfırlama öncesinde bu sütunların $\bar{\mathbf{o}}_m$ ile çarpımına eşitleyin. Metindeki kazımaları tekrarlayın. Blok 1 içinde önceki belirteç başı olmayan başları kaldırmak erişimi yine bozar mı ve bu yanıt :numref:`subsec_head-ablation` içindeki iki okumadan hangisini destekler?
    1. Blok 2'nin ikinci en güçlü tümevarım başını tek başına kaldırın. Tek başlı iki kaldırmanın sonraki kopya kaybında yarattığı artışların toplamını, iki baş birlikte kaldırıldığında oluşan artışla karşılaştırın. Bu karşılaştırma başların işi nasıl paylaştığı hakkında ne söyler?
    1. Ortalama kazıması :numref:`tab_induction-evidence` içindeki sınırlılıklardan hangilerini ortadan kaldırır ve hangileri kalır?
   :exlabel:`ex_what-attention-computes-circuit-ablation`

<!--en:88d071d9-->
1. [code] **Ağırlıklarda K-bileşimi.** ● Tümevarım başının eşleştirmesi, blok 2'nin QK devresi blok 1'in OV devresinin akışa yazdığını okuduğu için çalışır.
    1. `model_two` içinde blok 1'in her $m$ başı ile blok 2'nin her $m'$ başı çifti için $(a, b)$ elemanı bir $a$ sorgu belirtecini öncülü $b$ olan bir anahtara karşı puanlayan $64 \times 64$ boyutlu
       $$\mathbf{E}\, \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{W}_{\mathrm{OV}}^{1m}\, \mathbf{E}^\top,$$
       matrisini hesaplayın. :eqref:`eq_copy-matrix` kopyalama sınamasının kopyalama için yaptığı gibi en büyük elemanı köşegen üzerinde yer alan satırların oranını ölçün.
    1. Aynı blok-2 başlarının doğrudan $\mathbf{E}\,
       \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{E}^\top$ yoluyla karşılaştırın. Eşleşmeyi hangi baş çiftleri taşır ve bunlar `head_scores` fonksiyonunun dikkate dayalı puanlarıyla uyuşur mu?
    1. Bu hesap RoPE yönteminin QK devresi içinde uyguladığı döndürmeyi yok sayar. Sabit bir konum farkı için $\mathbf{R}_{j-i}$ bağıl döndürmesini hesaba katın ve bunu $-23$ farkında yapmanın çiftlerin sıralamasını değiştirip değiştirmediğini kontrol edin.
   :exlabel:`ex_what-attention-computes-k-composition`

<!--en:d7c763f0-->
1. [code] **Gradyan adımı atan bir baş.** ● Tümevarım başları kopyalayarak bağlamdan öğrenir. Bir model bağlamındaki etiketli örneklerden bir kural da çıkarabilir. Bir dizi, standart normal $\mathbf{x}_i \in
   \mathbb{R}^p$ ve her dizi için yeniden çekilen bir $\mathbf{w}$ vektörüyle $y_i = \mathbf{w}^\top \mathbf{x}_i$ olmak üzere $i = 1, \ldots, n$ için $(\mathbf{x}_i,
   y_i)$ çiftlerini ve ardından etiketi tahmin edilecek bir $\mathbf{x}_q$ sorgusunu tutsun.
    1. $\mathbf{w} =
       \mathbf{0}$ noktasından $\eta$ öğrenme oranıyla başlatılan $\frac{1}{2}\sum_i (y_i -
       \mathbf{w}^\top \mathbf{x}_i)^2$ üzerindeki tek bir gradyan inişi adımının $\hat{y}_q = \eta
       \sum_i y_i\, \mathbf{x}_i^\top \mathbf{x}_q$ tahminini verdiğini gösterin. Bunu softmax içermeyen bir dikkat olarak okuyun: sorgu, anahtarlar ve değerler rolünü neler üstlenir? $\phi(\mathbf{x}) = \mathbf{x}$ öznitelik dönüşümüne sahip :numref:`sec_windowed-linear-attention` doğrusal dikkatiyle karşılaştırın.
    1. Her örneğe $\mathbf{z}_i = [\mathbf{x}_i; y_i] \in
       \mathbb{R}^{p+1}$ belirtecini ve sorguya $\mathbf{z}_q =
       [\mathbf{x}_q; 0]$ belirtecini verin. Sorgu belirtecindeki çıktısı $\hat{y}_q$ olacak biçimde softmax içermeyen tek bir başın sorgu, anahtar ve değer dönüşümlerini seçin. Sorgu belirtecinin kendisine de dikkat yöneltmesinin neden bir önemi yoktur? Başı gerçekleştirin ve gradyan adımıyla karşılaştırarak doğrulayın. Başın ağırlıkları $\mathbf{w}$ vektörüne bağlı mıdır?
    1. $\eta = 1/n$ seçildiğinde adımın $\mathbf{w}_1 =
       \big(\frac{1}{n}\sum_i \mathbf{x}_i \mathbf{x}_i^\top\big)
       \mathbf{w}$ sonucunu verdiğini ve $\mathbb{E}\,\|\mathbf{w}_1 - \mathbf{w}\|^2 =
       \frac{p+1}{n}\|\mathbf{w}\|^2$ olduğunu gösterin. İpucu: standart normal bir $\mathbf{x}$ için $\mathbb{E}[(\mathbf{x}^\top \mathbf{w})^2
       \|\mathbf{x}\|^2] = (p+2)\|\mathbf{w}\|^2$ eşitliği geçerlidir. Buradan $\hat{y}_q$ tahmininin beklenen karesel hatasının $y_q$ varyansına oranla $(p+1)/n$ olduğu sonucuna varın.
    1. $p = 8$ için $n =
       10$, 100 ve 1000 örneklem büyüklüklerinde 500 dizi üzerinden bağıl hatayı ölçün ve $9/n$ kuramsal öngörüsüyle karşılaştırın. $n =
       10$ değerinde bu baş her zaman sıfır tahmin etmekle karşılaştırıldığında nasıl performans gösterir?
   :exlabel:`ex_what-attention-computes-in-context-regression`

<!--en:dabe3f69-->
1. [extended] **Metinde tümevarım başları.** ●● :citet:`Olsson.Elhage.Nanda.ea.2022`, dil modellerinde tümevarım başlarının oluşumunu bağlamın erken konumlarından geç konumlarına gidildikçe kayıpta görülen düşüşle ölçülen ani bir bağlam içinde öğrenme kazancına bağlar. Bunu :numref:`subsec_pos-experiment` içindeki bayt düzeyinde model üzerinde sınayın.
    1. `pos='rope'` ayarlı `d2l.TinyCharLM` modelini :numref:`subsec_pos-experiment` içindeki WikiText-103 baytları üzerinde 100'er adımlık 30 `d2l.train_steps` turunda eğitin. Her turdan sonra iki büyüklüğü kaydedin. İlki, `head_scores` ile hesaplanan, metin sözcük dağarcığı üzerinden 16 ile 32 arası örüntü uzunluklarına sahip yinelenen rastgele dizilerde bir blok-2 başının ulaştığı en yüksek tümevarım hedefi puanıdır. İkincisi ise 0 ile 15 arasındaki hedef konumlarındaki doğrulama kaybından 96 ile 127 arasındaki konumların doğrulama kaybının çıkarılmasıyla tanımlanan bağlam içi kazançtır.
    1. Her iki büyüklüğü de eğitim adımına karşı çizin. Tümevarım puanı ile bağlam içi kazanç aynı zaman penceresinde mi yükselir?
    1. Eğitim sonrasında en yüksek tümevarım puanlarına sahip blok-2 başlarını `ablate` ile kaldırın ve bağlam içi kazançla doğrulama kaybını yeniden ölçün. Kazancın ne kadarını bu başlar taşır?
    1. Yinelenen rastgele diziler tekrar dışında hiçbir yapı içermezken doğal metin sözcükleri ve sözcük öbeklerini düzensiz uzaklıklarda tekrarlar. Metin tekrarlanan hiçbir sözcük içermeseydi sonuçlarınızdan hangileri değişirdi ve neden?
   :exlabel:`ex_what-attention-computes-text`

<!--en:03980222-->
[Tartışmalar](https://d2l.discourse.group/t/36773)

<!--en:9e19b826-->
Dikkat Devreleri: Artık Akış, QK/OV Ayrışımı ve Tümevarım Başları<br>**artık akış · QK ve OV devreleri · atlamalı üçlüler · iki katmanlı tümevarım başları · nedensel baş kazıması · bağlam içinde öğrenme**

<!--en:1bfbdb4d-->
::: {.slide title="Dikkat Isı Haritaları Tek Başına Bir Başı Neden Açıklayamaz?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:fb9908ea-->
- **Konumsal bir kestirme erişimi taklit edebilir:** Rastgele 32 belirteçli bir örüntüyü tekrarlayan 64 belirteçli diziler üzerinde eğitilen 1 bloklu bir model, $31$ konum geriye bakarak ikinci kopyada **$100\%$ doğruluğa** ulaşır.

<!--en:10bc21cc-->
- **Periyot 24 üzerinde sınamak yanılsamayı açığa çıkarır:** 24 belirteçli örüntülerde değerlendirildiğinde başları hâlâ körü körüne $-31$ farkına baktığı için doğruluk **$1.6\%$ (rastgele tahmin düzeyi)** değerine çöker.

<!--en:52559156-->
::: {.slide title="Çok Başlı Çıktıyı Başlar Üzerinden Toplama Ayrıştırma"}

<!--en:04d93862-->
[Toplamsal Baş Ayrışımı]{.kicker}

<!--en:fb205b2d-->
- $\mathbf{W}_o \in \mathbb{R}^{d \times H d_h}$ matrisini $H$ adet $\mathbf{W}_o^m \in \mathbb{R}^{d \times d_h}$ sütun dilimine bölmek çok başlı dikkati $H$ bağımsız güncellemenin toplamı olarak yeniden yazar:
  $$\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m = \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\big(\mathbf{W}_o^m \mathbf{W}_v^m\big)\,\mathbf{h}_j$$

<!--en:fe47a2e6-->
- **Yalnızca $\mathbf{W}_o^m \mathbf{W}_v^m$ çarpımı önemlidir:** $\mathbf{W}_v^m$ değer izdüşümü ve $\mathbf{W}_o^m$ çıktı dilimi yalnızca $d_h$ kerteli çarpımları üzerinden etki eder.

<!--en:2cc4a47a-->
::: {.slide title="Her Baş d_h Kerteli İki Matristir: QK ve OV"}

<!--en:8475a0cd-->
[QK ve OV Devreleri]{.kicker}

<!--en:4a6019dd-->
- $d_h$ genişlikli her dikkat başı kertesi $\le d_h$ olan $d \times d$ boyutlu iki matrisle eksiksiz tanımlanır (Elhage vd., 2021):
  $$\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k, \qquad \mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$$

<!--en:5eeec445-->
- **QK devresi ($\mathbf{W}_{\mathrm{QK}}$):** Başın *nereye* dikkat yönelteceğini ($\alpha_{ij}$) yöneten çift doğrusal form.

<!--en:8c094dee-->
- **OV devresi ($\mathbf{W}_{\mathrm{OV}}$):** $i$ hedefine *hangi* $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ vektörünün ekleneceğini yöneten doğrusal operatör.

<!--en:f02695e8-->
::: {.slide title="Paylaşılan İletişim Hattı Olarak Artık Akış"}

<!--en:50f47a36-->
[Artık Akış]{.kicker}

<!--en:40e02f78-->
- $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$ belirteç gömmesinden başlayarak her $\ell = 1, \ldots, N$ bloğu kendi başlarının çıktılarını doğrudan $i$ konumundaki süregelen vektöre ekler:
  $$\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^{\ell m}\,\mathbf{W}_{\mathrm{OV}}^{\ell m}\,\mathbf{h}_j^{(\ell-1)}$$

<!--en:27aba8c1-->
- **Paylaşılan okuma/yazma kanalı:** Her baş QK ve OV devreleri aracılığıyla $\mathbf{h}^{(\ell-1)}$ alt uzaylarını okur ve sonucunu $\mathbf{h}^{(\ell)}$ içine geri ekleyerek bağlı $\mathbf{z}_i = \mathbf{E}\,\mathbf{h}_i^{(N)}$ çıktı logitlerinde sonlanır.

<!--en:19d34c3d-->
![Her baş önceki artık akışları QK devresiyle okur ve OV devresiyle toplamsal olarak yazar.](../img/mdl-attention-residual-stream.svg){.nostretch width=100%}

<!--en:d2c382f2-->
::: {.slide title="0 ve 1 Dikkat Katmanının İfade Edebildikleri"}

<!--en:f7765c9c-->
[Derinliğe Göre İfade Gücü]{.kicker}

<!--en:9453bd78-->
- $N = 1$ için artık akışı açmak 0 katmanlı ikili ve 1 katmanlı atlamalı üçlü terimlerini ortaya çıkarır:
  $$\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$$

<!--en:16e7e78b-->
- **Sıfır blok ($N = 0$):** Simetrik $\mathbf{E}\mathbf{E}^\top$ tablosudur (asimetrik döngüleri ifade edemez).

<!--en:059fe3a8-->
- **Tek blok ($N = 1$):** $x_j \ldots x_i \to x_{\textrm{next}}$ atlamalı üçlülerini kurar ancak $[\mathrm{B}]$ anahtarı öncülü $[\mathrm{A}]$ hakkında hiçbir şey bilmediğinden yeni $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$ örüntülerini **tamamlayamaz**.

<!--en:cf3141ad-->
::: {.slide title="İki Katman K-Bileşimiyle Tümevarım Başı Oluşturur"}

<!--en:b7379725-->
[İki Katmanlı Tümevarım Devresi]{.kicker}

<!--en:d1b9888c-->
- $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ örüntüsünü tamamlamak **anahtar yolu üzerinden birleşen iki katman (K-bileşimi)** gerektirir:

<!--en:cae5455d-->
- **Katman 1 (önceki belirteç başı):** RoPE konum farkı tercihini kullanarak $1$ adım geriye ($j - 1$) dikkat yöneltir ve $[\mathrm{B}]$ belirtecinin $j$ konumundaki $\mathbf{h}_j^{(1)}$ artık akışına $\mathbf{W}_{\mathrm{OV}}^{1}\,\mathbf{e}_{[\mathrm{A}]}$ yazar.

<!--en:e2490500-->
- **Katman 2 (tümevarım başı):** QK devresi mevcut $\mathbf{e}_{[\mathrm{A}]}$ sorgusunu $\mathbf{h}_j^{(1)}$ içine yazılmış bu anahtar özniteliğiyle eşleştirir ($\mathbf{e}_{[\mathrm{A}]}^\top \mathbf{W}_{\mathrm{QK}}^{2}\mathbf{W}_{\mathrm{OV}}^{1}\mathbf{e}_{[\mathrm{A}]}$) ve OV devresi $x_j = [\mathrm{B}]$ belirtecini çıktı logitlerine kopyalar.

<!--en:aa649f97-->
![İki katmanlı tümevarım devresi katman-1 önceki belirteç başını katman-2 eşleştir ve kopyala başıyla birleştirir.](../img/mdl-attention-induction-circuit.svg){.nostretch width=100%}

<!--en:5331eb5f-->
::: {.slide title="Yapay Kıyaslama: Yinelenen Rastgele Belirteç Örüntüleri"}

<!--en:49023aac-->
[Bağlam İçi Erişimi Yalıtma]{.kicker}

<!--en:2a268c83-->
Gradyan inişi bu devreyi bulabilir mi? Her dizi $L \in [L_{\min}, L_{\max}]$ uzunluğunda rastgele bir örüntüyü $64$ belirteç boyunca döşer:

<!--en:9f9025b6-->
- **Öngörülemez ilk kopya ($t \le L$):** Her örüntü yeni olduğundan ilk periyot rastgele tahmin düzeyinde kalır (çapraz entropi $\log 64 \approx 4.16\text{ nats}$, doğruluk $1/64 \approx 1.6\%$). $t = L$ noktasındaki yeniden başlama belirteci için de aynı durum geçerlidir çünkü henüz hiçbir şey tekrarlanmamıştır.

<!--en:2fcd1fab-->
- **Öngörülebilir sonraki kopyalar ($t > L$):** Örüntü tekrarlanmaya başladığında her belirteç daha önceki görünümü aranarak bağlamdan tahmin edilebilir.

<!--en:8bda1cd7-->
::: {.slide title="Tuzak: Sabit Konum Farklı Konumsal Kestirme"}

<!--en:03853197-->
[Sabit Periyotlar Neden Yanıltır?]{.kicker}

<!--en:cf794029-->
*Sabit* $L = 32$ örüntü periyotlu diziler üzerinde **tek bloklu** bir model (`num_blks=1, bias=True`) eğitirsek ne olur?

<!--en:0f4800bc-->
**Mekanistik tuzak:** $L = 32$ üzerinde 1 bloklu model, yalnızca sabit $j - i = -31$ farkına dikkat yöneltmek için RoPE altında sabit ek girdili sorgu ve anahtarlar kullanarak $1.00$ doğruluğa (yaklaşık $0.1\text{ nats}$) ulaşır. $L = 24$ periyodunda (hedef $-23$ farkındayken) sınandığında başları kütlelerinin $0.9$ değerinden fazlasını hâlâ $-31$ farkına koyar ve doğruluk rastgele tahmin düzeyi olan $0.02$ değerine çöker.

<!--en:3fc4e0a1-->
::: {.slide title="Değişken Periyotlar İçerik Tabanlı Tümevarımı Zorunlu Kılar"}

<!--en:6b1f0238-->
[1 Bloklu ve 2 Bloklu Deney]{.kicker}

<!--en:83be1b7a-->
Her dizide periyodu $L \in \{16, \ldots, 32\}$ kümesinden düzgün dağılımla örneklemek tüm sabit konum farkı kestirmelerini yok eder. Üç adet 2 bloklu koşuyu ve 1 bloklu bir kontrol modelini (`bias=False`) $5{,}000$ Adam adımı boyunca eğitiyoruz:

<!--en:cb4da30b-->
- **İki blok erişimi çözer:** Üç adet 2 bloklu tohumun tamamı $1{,}000$ ile $3{,}000$ adımları arasında $1\text{ nat}$ altına düşerek yaklaşık $0.2$–$0.4\text{ nats}$ kayba ve $90\%$ üzerinde sonraki kopya doğruluğuna ulaşır.

<!--en:ab685f42-->
- **Tek blok başarısız olur:** 1 bloklu kontrol modeli $3.5\text{ nats}$ üzerinde (yaklaşık $10\%$ doğruluk) takılır; yapabildiği tek şey ön ekte herhangi bir yerde geçen belirteçlerin tekli kümesini yükseltmektir.

<!--en:035588c3-->
::: {.slide title="Tümevarım Başı Oluşumu Sırasında Evre Geçişi"}

<!--en:e7406901-->
[Eğitim Dinamiği]{.kicker}

<!--en:3476cd74-->
- **Ani kayıp düşüşü:** Bin adımın oldukça üzerinde bir süre boyunca 2 bloklu model rastgele tahmin düzeyinin hemen altında, $4\text{ nats}$ yakınında bir düzlükte bekler; blok 1'in OV çıktısı blok 2'nin QK devresiyle hizalandığı anda sonraki kopya kaybı $3\text{ nats}$ değerinden fazla düşer.

<!--en:3fccc64c-->
- **İlk kopya yan etkisi:** Tam evre geçişi sırasında ilk kopya kaybı $\log 64 \approx 4.16$ değerinin biraz üzerine *çıkar*: tümevarım devreye girdiğinde ilk periyot içinde şans eseri tekrarlanan bir belirteç modelin onun önceki ardılını tahmin etmesine yol açar.

<!--en:d6b70a45-->
::: {.slide title="Kanıt Düzeyi 1: Dikkat Isı Haritalarını İnceleme"}

<!--en:a33ee4fe-->
[Aktivasyon Örüntüleri]{.kicker}

<!--en:c2c76712-->
- `model_two` modelini $L = 24$ periyotlu bir test dizisinde değerlendirmek iki blok genelinde iki belirgin geometrik imza ortaya çıkarır:

<!--en:7ece2c6d-->
- **Blok 1 (üst satır):** Birkaç baş $j = i - 1$ üzerinde bir alt köşegen şeridi oluşturur (**önceki belirteç başları**).

<!--en:92758ec7-->
- **Blok 2 (alt satır):** $i \ge 24$ konumunda ikinci kopya başladığı anda dört başın tamamı $j = i + 1 - L = i - 23$ üzerinde paralel bir köşegen şerit oluşturur (**tümevarım başları**).

<!--en:4e7cc7bd-->
::: {.slide title="Önceki Belirteç ve Tümevarım Başı Puanlarını Nicelleştirme" layout="tall-output"}

<!--en:d8f4914a-->
[Toplulaştırılmış Dikkat Ölçütleri]{.kicker}

<!--en:0db6a195-->
`head_scores`, $L \in \{16, \ldots, 32\}$ ile $256$ dizi üzerinden her başın önceki belirteç ($j = i - 1$) ve değişken tümevarım hedefi ($i \ge L$ için $j = i + 1 - L$) üzerindeki dikkat ağırlığının ortalamasını alır:

<!--en:88a56f13-->
- **Temiz işbölümü:** Her koşuda blok 1 içinde $1$–$3$ önceki belirteç başı (yaklaşık $0.3$ ile $0.99$ arası puan) ve en fazla $0.02$ tümevarım puanı bulunurken blok 2 başları kütlelerinin $\approx 0.6$ kadarına varan bölümünü doğrudan hareketli $i + 1 - L$ hedefine yoğunlaştırır (düzgün rastgele beklenti $\approx 0.025$).

<!--en:5d95262c-->
::: {.slide title="Kanıt Düzeyi 2: OV Kopyalama Matrisini Okuma"}

<!--en:2c4e4ec6-->
[Ağırlık Uzayında Devre Çözümlemesi]{.kicker}

<!--en:c01b2198-->
- $j$ konumuna dikkat yöneltmek ancak blok 2'nin OV devresi $x_j$ logitini yükseltiyorsa $x_j$ belirtecini tahmin eder:
  $$C_{ab} \stackrel{\textrm{def}}{=} \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\,\bar{\mathbf{h}}_a$$

<!--en:e96216e6-->
- **Kopyalamanın imzası:** OV devresi belirteç kimliğini kopyalıyorsa $a$ satırındaki en büyük eleman $64$ belirtecin neredeyse $100\%$ kadarında köşegen üzerinde ($b = a$) yatar (rastgele ilklemede ise $1/64 \approx 0.02$).

<!--en:586f71ce-->
::: {.slide title="OV Kopyalama Matrisi Sonuçları ve İki Kritik İncelik" layout="tight"}

<!--en:d10a7fc2-->
[Ağırlık İncelemesi Sonuçları]{.kicker}

<!--en:f9c0b043-->
- **İncelik 1 (akış ve gömmeler farkı):** Blok 2'nin OV matrisi blok-1 akışı $\bar{\mathbf{h}}_a$ üzerinde neredeyse kusursuz ($0.9$–$1.0$ köşegen payı), tek başına ham $\mathbf{e}_a$ gömmeleri üzerinde ise daha az güvenilir biçimde ($0.3$ ile neredeyse $1.0$ arasında) kopyalama yapar; blok 2 aynı zamanda blok 1'in OV devrelerince dönüştürülmüş öznitelikleri de okur (**V-bileşimi**).

<!--en:56a41d84-->
- **İncelik 2 (kopyalama $\neq$ erişim):** 1 bloklu modelin *de* kusursuza yakın köşegen bir OV kopyalama matrisi (köşegen payı $\approx 1.00$) vardır; yine de QK devresi hedefi bulamadığı için yalnızca $10\%$ doğruluk alır.

<!--en:11ee6dbd-->
::: {.slide title="Kanıt Düzeyi 3: Nedensel Baş Kazımaları"}

<!--en:698dec90-->
[Bileşen Müdahaleleri]{.kicker}

<!--en:550489bb-->
Dikkat haritalarındaki veya ağırlıklardaki korelasyon nedensellik değildir. Hangi başların nedensel olarak gerekli olduğunu sınamak için `ablate`, seçili başların $\mathbf{W}_o^m$ çıktı izdüşümü dilimini sıfırlar:

<!--en:dbe88289-->
- **Tam toplamsal çıkarma:** $\ell$ bloğu artık akışa $\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m$ eklediğinden $\mathbf{W}_o^m$ dilimini sıfırlamak diğer tüm başlara dokunmadan $m$ başının katkısını siler.

<!--en:1bf71c52-->
- **Deney tasarımı:** Blok 1 içinde önceki belirteç başlarını (puanı $> 0.2$) kaldırmayı *diğer* tüm blok-1 başlarını kaldırmakla karşılaştırıyoruz; blok 2 içinde ise en güçlü $k \in \{1, 2, 3, 4\}$ tümevarım başını birikimli olarak kaldırıyoruz.

<!--en:dbf62909-->
::: {.slide title="Kazıma Sonuçları: Gereklilik, Yedeklilik ve Sürprizler" layout="tall-output"}

<!--en:9396f57c-->
[Müdahaleleri Yorumlama]{.kicker}

<!--en:4e79ed2a-->
- **1. Blok-1 önceki belirteç başları gereklidir:** Kaldırılmaları doğruluğu $0.9$ üzerinden $0.2$ altına düşürür.

<!--en:ec1d9ea7-->
- **2. Sürpriz, blok 1'in "etkisiz" görünen başları da gereklidir:** Kaldırılmaları doğruluğu $0.15$ altına indirir; blok 2'nin OV kopyalama devresi bunların akış dönüşümüne dayanır (sıfır kazıması ayrıca akış normlarını eğitim dağılımı dışına kaydırır).

<!--en:7e284b42-->
- **3. Blok-2 yedekliliği:** Tek başına en güçlü tümevarım başını kaldırmak doğruluğu $0.7$–$0.9$ düzeyinde bırakır; dört blok-2 başının tümü tümevarım yükünü paylaşır ve rastgele tahmin düzeyine inmek için birlikte kaldırılmaları gerekir.

<!--en:feb78033-->
::: {.slide title="Bağlam İçinde Öğrenme: Görülmemiş Örüntülere Genelleme"}

<!--en:aa006219-->
[Tek Örnekli Örüntü Tamamlama]{.kicker}

<!--en:0f3c7333-->
- $24$ uzunluğunda $64^{24} \approx 2.2 \times 10^{43}$ olası örüntü bulunduğundan model hiçbir test örüntüsünü eğitim sırasında görmemiştir ve önsel olarak tüm belirteç geçişleri eşit olasılıklıdır.

<!--en:33c9b25f-->
- **İlk kopya ($t < 24$):** Doğruluk $1/64 \approx 0.016$ rastgele tahmin çizgisinde kalır.

<!--en:d253f70d-->
- **İkinci kopya ($t \ge 25$):** Bağlam içindeki *tek* bir görünümden hemen yaklaşık $0.8$ değerine ve birkaç konum içinde $0.90$ üzerine sıçrar. ($t = 24$ tam yeniden başlama noktasında içerik eşleştirme henüz tekrarlanan bir belirteç görmemiştir.)

<!--en:51737fdf-->
::: {.slide title="Kalan Hatayı Çözümleme: Tekrarlanan Belirteçler"}

<!--en:2362901c-->
[Tek Belirteç Eşleştirmenin Ötesi]{.kicker}

<!--en:1e62e7eb-->
Yeniden başlamadan sonraki doğruluk neden $100\%$ değerinin birkaç puan altında düzleşir? Bir belirteç $L$ belirteçli örüntü içinde farklı ardıllarla $K > 1$ kez geçtiğinde yalnızca mevcut belirteç üzerinden eşleştirme yapmak belirsizdir:

<!--en:a5c9ca9c-->
Tekil örüntü belirteçlerinde ($K = 1$, konumların $70\%$ kadarı) `model_two` **$0.97$–$1.00$ doğruluğa** ulaşır; tekrarlanan belirteçlerde ($K > 1$, konumların $30\%$ kadarı) ise çok belirteçli ön ek bağlamı ile RoPE uzaklık tercihlerini birleştirerek $0.47$ düzgün tek belirteç eşleştirmesini geçip yaklaşık **$0.7$–$0.9$** düzeyine erişir.

<!--en:798a8699-->
::: {.slide title="Doğrusal Dikkatle Bağlam İçi Gradyan İnişi"}

<!--en:164612c3-->
[Kopyalamanın Ötesi]{.kicker}

<!--en:799acb9d-->
- Tek bir doğrusal dikkat başı, bir $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^n$ bağlam içi regresyon görevi üzerinde **tek bir gradyan inişi adımını** da yürütebilir (Oswald vd., 2023):
  $$\mathbf{w}_1 = \eta \sum_{i=1}^n y_i\,\mathbf{x}_i \;\Longrightarrow\; \hat{y}_q = \sum_{i=1}^n (\mathbf{x}_q^\top \mathbf{x}_i)\,(\eta y_i)$$

<!--en:1beea685-->
- Örnekleri $\mathbf{z}_i = [\mathbf{x}_i; y_i]$ ve sorguyu $\mathbf{z}_q = [\mathbf{x}_q; 0]$ olarak paketlemek model ağırlıklarını güncellemeden tek bir ileri geçişte $\hat{y}_q$ tahminini hesaplar.

<!--en:3dc26334-->
::: {.slide title="Mekanistik Kanıt Sıradüzeni"}

<!--en:2f9a0648-->
[Yorumlanabilirlik Metodolojisi]{.kicker}

<!--en:ef6d62ff-->
Tümevarım başları incelememiz, bir devrenin ne hesapladığını ortaya koymanın neden çok düzeyli bir kanıt sıradüzeni gerektirdiğini gösterir:

<!--en:2afb821a-->
| Tanılayıcı sonda | Kanıt düzeyi | Neyi kanıtlar | Neyi açık bırakır / sınırlılık |

<!--en:165f6123-->
| **1. Sonraki kopya kaybı** | Davranışsal | İki blok değişken periyotlu tekrarı çözer; tek blok çözemez | Hiçbir iç bileşeni veya algoritmayı belirlemez |

<!--en:198df1a6-->
| **2. Periyot kaydırma ($32$ $\to$ $24$)** | Girdi müdahalesi | 1 bloklu modelin sabit $-31$ konum farkı kestirmesini açığa çıkarır | Sondayla birlikte girdi dağılımını da değiştirir |

<!--en:ece3421d-->
| **3. Dikkat başı puanları** | Aktivasyon sondası | Blok 1 $i-1$ konumuna, blok 2 $i+1-L$ konumuna dikkat yöneltir | Başların *nereye* baktığını gösterir, değerlerin *ne* ilettiğini değil |

<!--en:d67fa1b7-->
| **4. OV kopyalama matrisi ($\mathbf{C}$)** | Ağırlıklar + akış | Blok 2'nin OV devresi dikkat yöneltilen belirtecin logitini yükseltir | Başarısız 1 bloklu kontrol modelinde de köşegendir ($\approx 1.00$) |

<!--en:3fbcb68d-->
| **5. Sıfır / ortalama kazıması** | Nedensel müdahale | Hem blok-1 grupları hem de blok-2 başları nedensel olarak gereklidir | Sıfır kazıması akış normlarını kaydırır; doğrulamak için ortalama kazıması kullanılır |

<!--en:cb69810b-->
::: {.slide title="Kavram Kontrolü: Devreler, Bileşim ve Dikkat Yutakları"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:46d623a0-->
QK/OV devreleri ve mekanistik müdahaleler konusundaki anlayışınızı sınayın:

<!--en:e0190e48-->
1. **Q-, K- ve V-bileşimi:** Bir blok-2 başı $\mathbf{h}_i^{(1)\top}\mathbf{W}_{\mathrm{QK}}^{2}\mathbf{h}_j^{(1)}$ puanını hesaplarken tümevarım devresi neden Q-bileşimi yerine **K-bileşimine** ($\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2} \mathbf{W}_{\mathrm{OV}}^{1} \mathbf{e}_{x_{j-1}}$) dayanır?

<!--en:be054e6e-->
2. **Dikkat yutakları:** Önceden eğitilmiş LLM'lerde pek çok baş neredeyse tüm sorgular boyunca dikkat ağırlığının $> 80\%$ kadarını en baştaki belirtece (`<bos>`) koyar. `<bos>` belirtecinin kritik anlamsal bilgi taşıdığını iddia etmeden önce hangi iki büyüklüğü ölçmelisiniz?

<!--en:80a9ac2a-->
3. **Sıfır bloklu bigram döngüleri:** Bağlı gömme/gömme çözme logitlerine sahip $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$ biçimindeki 0 bloklu bir model neden hiçbir zaman `t` $\to$ `h` $\to$ `e` $\to$ `␣` $\to$ `t` geçişlerinin her birini ilgili belirtecin en olası ardılı yapamaz?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:cb459024-->
1. Çünkü $i$ hedefindeki sorgu bizzat mevcut $x_i = [\mathrm{A}]$ belirtecidir ($\mathbf{e}_{x_i}$); buna karşılık $j$ kaynak konumundaki ($x_j = [\mathrm{B}]$) *anahtar*, öncülünün $x_{j-1} = [\mathrm{A}]$ olduğunu kodlayan blok-1 OV çıktısını içermek zorundadır.

<!--en:5f082b48-->
2. (1) $\|\mathbf{W}_{\mathrm{OV}}\mathbf{h}_{\langle\mathrm{bos}\rangle}\|$ OV çıktı vektörünün normu (kullanılmayan softmax kütlesini soğuran bir **dikkat yutağı** için sıfıra yakındır) ve (2) baş kazıması altında kayıptaki değişim.

<!--en:03759624-->
3. $b \neq a$ belirtecinin $a$ belirtecinin kendi $\mathbf{e}_a^\top\mathbf{e}_a$ öz-logitini geçebilmesi için Cauchy–Schwarz eşitsizliği $\|\mathbf{e}_b\| > \|\mathbf{e}_a\|$ koşulunu gerektirir; bu eşitsizlik $\|\mathbf{e}_{\texttt{t}}\| < \|\mathbf{e}_{\texttt{h}}\| < \|\mathbf{e}_{\texttt{e}}\| < \|\mathbf{e}_{\texttt{␣}}\| < \|\mathbf{e}_{\texttt{t}}\|$ kapalı döngüsü boyunca sağlanamaz.

<!--en:983eec02-->
::: {.slide title="Özet: Dikkat Devreleri ve Tümevarım Başları"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:aeaee6e3-->
| Kavram / devre | Matematiksel ifade | Kerte / derinlik gereksinimi | Dizi modellerindeki mekanistik rolü |

<!--en:1e60822f-->
| **QK devresi** | $\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k$ (veya $\mathbf{W}_q^\top \mathbf{R}_{j-i}\mathbf{W}_k$) | Kerte $\le d_h$ ($d \times d$) | Bir başın *nereye* dikkat yönelteceğini ($\alpha_{ij}$) belirler |

<!--en:fdced10b-->
| **OV devresi** | $\mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$ | Kerte $\le d_h$ ($d \times d$) | $i$ hedefine *hangi* $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ vektörünün yazılacağını belirler |

<!--en:c27e0c05-->
| **Artık akış** | $\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m, j \le i} \alpha_{ij}^{\ell m}\mathbf{W}_{\mathrm{OV}}^{\ell m}\mathbf{h}_j^{(\ell-1)}$ | Paylaşılan $d$ genişlikli vektör hattı | Sonraki katmanların önceki baş çıktılarını okuyup birleştirmesini sağlar |

<!--en:de8c0681-->
| **Atlamalı üçlü** | $\alpha_{ij}^m$ ağırlıklı $\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$ | $N = 1$ dikkat katmanı | $x_j \ldots x_i \to x_{\textrm{next}}$ kuralını ve tek belirteç kopyalamayı gerçekleştirir |

<!--en:e6cb6b33-->
| **Tümevarım devresi** | K-bileşimi $\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2m'} \mathbf{W}_{\mathrm{OV}}^{1m} \mathbf{e}_{x_{j-1}}$ | **$N \ge 2$ dikkat katmanı** | Bağlam içindeki yeni $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ örüntülerini tamamlar |

<!--en:e0c67418-->
| **Kopyalama matrisi ve kazıma** | $C_{ab} = \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\bar{\mathbf{h}}_a$; sıfır/ortalama $\mathbf{W}_o^m$ | Ağırlıklar + müdahale | Gerçek nedensel devreleri dikkat yutaklarından ve kestirmelerden ayırır |
