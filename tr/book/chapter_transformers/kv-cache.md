<!--en:4ebbe344-->
# KV Önbelleği ve Önbellek Küçültme

<!--en:a53c9ef7-->
`GPT.generate` yönteminin (:numref:`subsec_gpt-sampling`) $t$ kod çözme adımında ne yaptığına yakından bakın: $t+1$ belirtecini örneklemek için $t$ uzunluğundaki tüm $x_{1:t}$ ön eki üzerinde tam bir ileri geçiş çalıştırır, yalnızca son logit vektörü $\mathbf{z}_t \in \mathbb{R}^V$ değerini okur, $x_{t+1}$ belirtecini ekler ve $t+1$ adımında $x_{1:t+1}$ dizisini tüm $L$ bloktan baştan geçirir. Nedensel dikkat alt üçgensel olduğundan, her katmandaki $s \le t$ temsili yalnızca $1, \dots, s$ belirteçlerine bağlıdır; dolayısıyla $t$ adımında $1, \dots, t-1$ konumlarındaki anahtarları ve değerleri yeniden hesaplamak, $t-1$ adımında hesaplanan tensörlerin birebir aynısını yeniden üretir. Üretilen $T$ belirteç boyunca bu gereksiz yeniden hesaplama, $T$ geçişin yeteceği yerde ağırlık matrislerinden $O(T^2)$ belirteç geçirir.

<!--en:c3194b5d-->
Geçmiş anahtarları ve değerleri bir **anahtar-değer (KV) önbelleğinde** (:numref:`fig_kv-cache`) saklamak bu gereksiz tekrarı ortadan kaldırır: $t$ adımında her katman yalnızca tek yeni $x_t$ belirtecini $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$ üçlüsüne izdüşürür, $(\mathbf{k}_t, \mathbf{v}_t)$ çiftini önceden ayrılmış bir tamponun $t$ yuvasına yazar ve $\mathbf{q}_t$ sorgusunu önbellekteki $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ ön ekine karşı dikkate sokar.

<!--en:1062e509-->
Bununla birlikte gereksiz FLOP'ları ortadan kaldırmak bir donanım darboğazını açığa çıkarır: **bellek kapasitesi ve bellek bant genişliği**. Tek belirteçli kod çözme sırasında üretilen her belirteç, birkaç matris-vektör çarpımı gerçekleştirmek için hem model ağırlıklarını hem de tüm KV önbelleğini GPU belleğinden (HBM) akıtmak zorundadır. Uzun bağlamlarda veya büyük yığınlarda KV önbelleği onlarca gigabayta büyür ve kod çözme iş hacmini sınırlar. Bu kısmın ilk yarısı önbellekli ileri geçişi kurar ve donanım çatı çizgisi üzerinde **ön doldurma**, **kod çözme** ve **yığınlama** aşamalarını inceler. İkinci yarı (:numref:`sec_kv-cache-reduction`), KV önbelleğini üç boyutu boyunca sıkıştırır: baş sayısı (**GQA/MQA**), kanal genişliği (**düşük kerteli anahtar-değer izdüşümleri**) ve dizi uzunluğu (**dikkat yutaklı kayan pencereler**).

<!--en:f6154d1c-->
## Yeniden Hesaplamadan Önbelleklemeye

<!--en:27b3595e-->
![$t$ konumunda bir kod çözme adımı. Naif üretim ön ekin her anahtar, değer ve puan satırını yeniden hesaplar ve ardından yalnızca son satırı kullanır. KV önbelleğiyle geçmiş anahtarlar ve değerler bellekten okunur ve adım yalnızca tek bir yeni anahtar, değer ve puan satırı hesaplar.](../img/mdl-transformers-kv-cache.svg)

<!--en:91a2b96a-->
### Önbellekli İleri Geçiş

<!--en:f1eb1560-->
Her blokta neden $\mathbf{Q}_{1:t}$ sorguları veya $\mathbf{H}_{1:t}$ artık durumları yerine $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ anahtarlarını ve değerlerini önbelleğe alıyoruz? Nedensel maskeleme altında $\mathbf{q}_s$ ($s < t$) sorgusu yalnızca $s+1$ belirteci üretilirken kullanılır ve bir daha hiç başvurulan bir değer olmaz. Ayrıca *RoPE sonrası* $\mathbf{k}_s$ anahtarlarını ve $\mathbf{v}_s$ değerlerini (her biri $(B, H_{\textrm{kv}}, 1, d_h)$ şeklinde) önbelleğe almak, geçmiş belirteçlerin bir daha $\mathbf{W}_k, \mathbf{W}_v$ ile yeniden izdüşürülmesine veya RoPE ile yeniden döndürülmesine gerek kalmaması anlamına gelir.

<!--en:d56be464-->
`init_cache`, $L$ bloğun her biri için $(B, H_{\textrm{kv}}, T_{\max}, d_h)$ şeklinde sıfırlanmış `ks, vs` anahtar ve değer tamponlarını önceden ayırır. :numref:`fig_mdl-transformers-kv-buffer`, üretimin ortasında böyle bir tamponu gösterir: $t$ konumundan önceki yuvalar doludur, mevcut adım $t$ yuvasına yazar ve kalan yuvalar hâlâ sıfırdır ve maskeyle gizlenir.

<!--en:a47f30bc-->
![$t$ konumundaki adım sırasında bir bloğun önbellek tamponu (tek dizi, tek anahtar-değer başı). $0, \dots, t-1$ yuvaları önceki adımların anahtarlarını ve değerlerini tutar. Adım $\mathbf{k}_t$ ve $\mathbf{v}_t$ değerlerini $t$ yuvasına yazar. $t$ sonrasındaki yuvalar hâlâ sıfırdır ve maske bunları gizler; böylece $t$ sorgusu $0, \dots, t$ yuvalarına dikkat yöneltir.](../img/mdl-transformers-kv-buffer.svg)

<!--en:718cb812-->
`forward_cached(model, X, ks, vs, t)`, `t` konum kaymasından başlayan $n$ yeni belirteçlik bir `X` dilimini işler (RoPE katmanına `offset=t` geçirerek veya `pos_emb[t:t+n]` dilimini indeksleyerek), anahtarlarını ve değerlerini `[:, :, t:t+n, :]` aralığına yazar ve `[:, :, :t+n, :]` aralığına karşı dikkat uygular:

<!--en:b5e297bb-->
`forward_cached` işlevini kullanan `generate_cached`, üretimi iki aşamaya ayırır: (1) $T_p$ uzunluğundaki tüm istemi tek bir paralel çağrıda (`t = 0, n = T_p`) işleyen **ön doldurma** ve (2) adım başına yeni örneklenmiş tek bir belirteci (`t = T_p, T_p+1, ...` kaymasında `n = 1`) işleyen **kod çözme**:

<!--en:3cc1ed95-->
### Tam Eşdeğerliğin Denetlenmesi

<!--en:55fda0b8-->
`generate_cached` çağrısının süresini ölçmeden önce, bir istemi ön doldurup önbellek üzerinden her seferinde bir belirteç ilerlemenin hem `pos='rope'` hem de `pos='learned'` için tüm dizi üzerinde tek seferde `model(X)` çalıştırmakla (kayan nokta yuvarlaması $\sim 10^{-6}$ dâhilinde) **birebir aynı logitleri** ürettiğini doğruluyoruz:

<!--en:a5cbd2bb-->
Şimdi hem döner (`pos='rope'`) hem de öğrenilmiş mutlak (`pos='learned'`) konum gömmeleri altında 3 bloklu bir `GPT` örneklendiriyor, $48$ belirteçlik bir dizinin ilk $16$ belirtecini tek çağrıda ön dolduruyor, kalan $32$ konum boyunca her seferinde bir belirteç ilerliyor ve önbelleksiz tam ileri geçiş `model(x)` karşısındaki en büyük mutlak sapmayı ölçüyoruz:

<!--en:5be1fa40-->
### Kareselden Doğrusala Hızlanmanın Ölçülmesi

<!--en:ec74c8d8-->
12 katmanlı, GPT-2 boyutunda bir modelde ($d = 768, H = 12, L = 12$), $n$ belirteç üzerindeki önbelleksiz tek bir ileri geçişin gerçek zaman süresini (naif kod çözmenin *her* adımda tekrarladığı `time_forward`) $n$ bağlam uzunluğundaki önbellekli tek bir kod çözme adımıyla (`time_decode`) karşılaştırmak, uzun bağlamlı üretim için önbelleklemenin neden zorunlu olduğunu gösterir:

<!--en:5833f957-->
Ardından `d2l.Benchmark` kullanarak iki zamanlama yardımcısı tanımlıyoruz: `time_forward(model, n)` $n$ belirteç üzerinde derlenmiş tam ön ekli bir ileri geçişi ölçerken, `time_decode(model, batch_size, n)` $n$ bağlam uzunluğundan başlayan $32$ adet tek belirteçli önbellekli kod çözme adımının ortalama gerçek zaman gecikmesini alır:

<!--en:e5763145-->
Bağlam uzunluğu $n$ değerini $256$ ile $4{,}032$ belirteç arasında ikinin kuvvetleri boyunca taramak, önbelleksiz her adımın doğrusal büyümesini önbellekli kod çözme adımının neredeyse sabit kalan gecikmesiyle karşılaştırır:

<!--en:4b5ab363-->
Belirteç başına her iki gecikme eğrisini log-log eksenlerinde çizdirmek, maliyeti bağlam uzunluğu $n$ ile orantılı büyüyen naif bir adımı ve neredeyse yatay kalan önbellekli bir adımı gösterir (yeni sorgu yine önbellekteki tüm $n$ anahtara karşı puanlanır, ancak bu maliyetin sabiti küçüktür):

<!--en:dfc965db-->
$3{,}584$ belirteçlik bir istemin ardından $256$ yeni belirtecin uçtan uca üretimi boyunca toplandığında, `model.generate` yerine `model.generate_cached` kullanmak bir mertebeden fazla gerçek zaman hızlanması sağlar:

<!--en:cd91e1c8-->
## Bellek Kapasitesi ve Donanım Çatı Çizgisi

<!--en:5f90fd33-->
$L$ bloklu, $B$ yığın boyutlu, $n$ dizi uzunluklu ve sayı başına $b$ baytla saklanan ($b = 4$ FP32 için, $2$ BF16/FP16 için, $1$ FP8 için) $d_h$ genişliğinde $H_{\textrm{kv}}$ anahtar-değer başına sahip bir modelde her blok $(B, H_{\textrm{kv}}, n, d_h)$ şeklinde iki tensör ($\mathbf{K}$ ve $\mathbf{V}$) saklar. Toplam KV önbelleği bellek ayak izi dolayısıyla şöyledir:

<!--en:f6881c86-->
124M parametreli FP32 modelimizde $n = 4{,}096$ belirteçte `kv_cache_bytes` değerini hesaplamak, ayrılan önbellek tamponlarının :eqref:`eq_kv-cache-bytes` ifadesiyle ($288\textrm{ MiB}$) eşleştiğini ve şimdiden model ağırlıklarının $471\textrm{ MiB}$ büyüklüğündeki ayak izinin yarısını aştığını doğrular:

<!--en:a97d9621-->
### Çatı Çizgisinde Ön Doldurma ve Kod Çözme

<!--en:a6320d44-->
2048 belirteçlik bir ön doldurma çağrısı neden yaklaşık on beş adet tek belirteçlik kod çözme adımıyla neredeyse aynı mertebede süre aldı? **Çatı çizgisi modeli** (:numref:`fig_kv-cache-roofline`) bu farkı **aritmetik yoğunluk** (HBM ile hesaplama birimleri arasında aktarılan bayt başına gerçekleştirilen FLOP sayısı) üzerinden açıklar:

<!--en:765b16fe-->
- **Ön doldurma (paralel $n = 2048$ belirteç, hesaplama sınırlı):** Her $\mathbf{W}$ ağırlık matrisi HBM'den bir kez okunur ve $B n$ belirteç vektörüyle çarpılır ($b_w N_{\textrm{params}}$ ağırlık baytı boyunca $2 B n N_{\textrm{params}}$ FLOP); bu da GPU'nun sırt noktasının oldukça üzerinde, tensör çekirdeklerini doyuran $\sim 2 B n / b_w \gg 80\textrm{ FLOPs/byte}$ düzeyinde bir aritmetik yoğunluk verir.

<!--en:40694422-->
- **Tek akışlı kod çözme (adım başına $B = 1, n = 1$ belirteç, bellek bant genişliği sınırlı):** Her adım HBM'den **tüm** $b_w N_{\textrm{params}}$ ağırlık baytını ve buna ek olarak $M_{\textrm{KV}}(n, 1)$ önbellek baytını akıtırken yalnızca $2 N_{\textrm{params}}$ matris-vektör FLOP'u gerçekleştirir; bu da hesaplama çatısının $100\times$ katından fazla altında olan $\le 2 / b_w \approx 0.5\textrm{ FLOPs/byte}$ (FP32'de veya BF16'da $1.0\textrm{ FLOP/byte}$) aritmetik yoğunluk verir.

<!--en:4c39b888-->
![Bir RTX 4090 kartının fp32 çatı çizgisi. Ulaşılabilir iş hacmi, yaklaşık 83 TFLOP/s olan hesaplama çatısı ile aritmetik yoğunluk çarpı yaklaşık 1 TB/s bellek bant genişliğinden küçük olanıdır; ikisi bayt başına yaklaşık 82 FLOP olan sırt noktasında kesişir. GPT-2 boyutunda bir modelin 2048 belirteçlik bağlamdaki kod çözme adımı bayt başına 0.38 FLOP gerçekleştirir ve bant genişliği eğiminin çok aşağısında yer alır; yalnızca ağırlıklar ve önbellek sayıldığında yaklaşık 780 değerinde olan 2048 belirteçlik ön doldurma ise çatının altında yer alır.](../img/mdl-transformers-roofline.svg)

<!--en:dcb9f087-->
Ortaya çıkan belirteç iş hacimlerini ve aritmetik yoğunlukları $1\textrm{ TB/s}$ HBM bant genişliği bütçesiyle karşılaştırmak, tek akışlı kod çözmenin neden bellek bant genişliği tavanının yakınında kaldığını, buna karşılık $2{,}048$ belirteçlik bir ön doldurmanın neden $100\times$ katından fazla iş hacmine ulaştığını gösterir:

<!--en:c463d52e-->
### Yığınlı Kod Çözme

<!--en:684fbc1b-->
Tek akışlı bir kod çözme adımı ($B = 1$) zamanını modelin $M_{\textrm{weights}} = b_w N_{\textrm{params}}$ ağırlık baytlarını HBM'den akıtarak harcadığından, $B$ dizilik bir yığının kodunu aynı anda çözmek, $B$ ayrı KV önbelleğini ($B \, M_{\textrm{KV}}(n, 1)$ bayt) okurken her ağırlık okumasını tüm $B$ belirteç boyunca yeniden kullanır. $\mathcal{B}_{\textrm{HBM}}$ (bayt/s) bellek bant genişliğinde bant genişliği sınırlı kod çözme iş hacmi (belirteç/s) şöyledir:

<!--en:d03e0ba6-->
Küçük yığın boyutlarında ($B \, M_{\textrm{KV}} \ll M_{\textrm{weights}}$) iş hacmi $B$ ile neredeyse doğrusal büyür ("bedava yığınlama"); $B$ veya $n$ büyüdüğünde ($B \, M_{\textrm{KV}} \gg M_{\textrm{weights}}$) KV önbelleği okumaları HBM trafiğine baskın çıkar ve iş hacmi $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$ **KV bant genişliği tavanında** doyuma ulaşır:

<!--en:26ac2e35-->
## KV Önbelleğini Küçültme

<!--en:aee8b43c-->
Hem bellek kapasitesi (:eqref:`eq_kv-cache-bytes`) hem de büyük yığınlı kod çözme iş hacmi tavanı (:eqref:`eq_kv-cache-batch-throughput`) dizi başına $M_{\textrm{KV}}(n, 1) = 2 b L n H_{\textrm{kv}} d_h$ önbellek boyutunca belirlendiğinden, modern Transformer mimarileri $n \cdot H_{\textrm{kv}} \cdot d_h$ çarpımını üç dik eksen boyunca sıkıştırır:

<!--en:e2d3d42e-->
1. **Daha az anahtar-değer başı ($H_{\textrm{kv}} < H$):** Gruplu sorgu dikkati (GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` ve çoklu sorgu dikkati (MQA) :cite:`Shazeer.2019`, her anahtar-değer başını $G = H / H_{\textrm{kv}}$ sorgu başı arasında paylaştırır (:numref:`fig_gqa`).

<!--en:7db8b26d-->
2. **Belirteç başına daha dar temsiller ($2 H_{\textrm{kv}} d_h \to r$):** Düşük kerteli anahtar-değer izdüşümleri ve Çok Başlı Gizil Dikkat (MLA) :cite:`Liu.Feng.Xue.ea.2024`, tüm başların anahtarlarını ve değerlerini düşük boyutlu bir gizil vektöre sıkıştırır (:numref:`subsec_kv-cache-low-rank`).

<!--en:16b2dd8a-->
3. **Önbellekte daha kısa bağlam ($n \to w + s$):** Kayan pencereli dikkat, $w$ penceresinden daha eski belirteçleri çıkarırken softmax paydasının kararlı kalması için baştaki $s \ge 1$ **dikkat yutağı** belirtecini :cite:`Xiao.Tian.Chen.ea.2024` korur (:numref:`subsec_kv-cache-sinks`).

<!--en:42bbda8c-->
![Sorgu başları ve okudukları anahtar-değer başları. Çok başlı dikkat her sorgu başına kendi anahtar-değer başını verir; gruplu sorgu dikkati her sorgu başı grubu için bir tanesini paylaştırır; çoklu sorgu dikkati ise tümü arasında tek bir başı paylaştırır. Önbellek, anahtar-değer başlarının sayısıyla ölçeklenir.](../img/mdl-transformers-gqa.svg)

<!--en:3ba8b913-->
### Eksen 1: Gruplu Sorgu Dikkati ve Kontrol Noktası Yukarı Eğitimi

<!--en:098f4fcb-->
`CausalAttention` sınıfımız (:numref:`sec_gpt`) halihazırda `num_kv_heads` argümanını kabul eder: $H_{\textrm{kv}} = H / G$ seçmek $\mathbf{W}_{qkv}$ matrisini küçültür ve $M_{\textrm{KV}}$ boyutunu $G = H / H_{\textrm{kv}}$ çarpanıyla azaltır. Üstelik :citet:`Ainslie.Lee-Thorp.Jong.ea.2023`, mevcut bir çok başlı kontrol noktasının ($H_{\textrm{kv}} = H$), $G$ anahtar ve değer izdüşüm başından oluşan her grubun **ortalama ortaklaması** (`pool_heads`) alınarak ve özgün eğitim bütçesinin küçük bir kesri ($\sim 5\text{--}10\%$) boyunca **yukarı eğitim** uygulanarak bir GQA veya MQA modeline dönüştürülebileceğini göstermiştir.

<!--en:e5952525-->
6 bloklu bayt düzeyindeki `GPT` modelimizi ($H = 8$) $H_{\textrm{kv}} \in \{8, 2\}$ ayarlarında 1000 adım boyunca (ve $H_{\textrm{kv}} = 2$ ayarında yalnızca 50 adım boyunca) sıfırdan eğitmeyi, eğitilmiş $H_{\textrm{kv}} = 8$ kontrol noktasını hem ortalama ortaklamayla hem de her grubun ilk başını koruyarak sıfır atışta (0 adım) ve 50 ile 100 adımlık ($10\%$) yukarı eğitim sonrasında $H_{\textrm{kv}} = 2$ düzeyine dönüştürmekle iki çalıştırmada karşılaştırıyoruz:

<!--en:d61a3099-->
Şimdi 6 bloklu bayt düzeyindeki `GPT` modelimizi `WikiText103` üzerinde $H_{\textrm{kv}} \in \{8, 2\}$ ayarlarında eğitiyor ve `pool_heads` işlevini hem `'mean'` hem de `'first'` baş ortaklamasıyla $0$, $50$ ve $100$ yukarı eğitim adımı boyunca değerlendiriyoruz:

<!--en:8a3f1ad0-->
Anahtarları ve değerleri 4 sorgu başı arasında paylaşmak ($H_{\textrm{kv}} = 2$, yani $4\times$ daha küçük bir KV önbelleği), sıfırdan eğitildiğinde ölçülebilir hiçbir kalite kaybına yol açmaz (1.34 karşısında 1.34–1.35 nat/bayt). Baş ortaklaması yaklaşık 2.8 nat/bayt civarında başlar ve 100 adımlık yukarı eğitim, ortalama ortaklamalı modeli yaklaşık 1.47 düzeyine getirerek yolun kabaca %90 kadarını geri kazanır; buna karşılık sıfırdan 50 adım yalnızca yaklaşık 2.7 düzeyine ulaşır ve her grubun ilk başını korumak yukarı eğitim sonrasında ortalama ortaklamanın gerisinde kalır.

<!--en:5303cab8-->
### Eksen 2: Düşük Kerteli Anahtar-Değer İzdüşümleri

<!--en:34edc0b3-->
$H_{\textrm{kv}}$ baş sayısını azaltmak yerine, $i$ katmanındaki her belirtecin $2 d$ boyutlu birleştirilmiş anahtar-değer vektörü $[\mathbf{k}_t; \mathbf{v}_t] \in \mathbb{R}^{2d}$ ifadesini $r$ kerteli bir alt uzaya ($r \ll 2d$) sıkıştırabilir miyiz? Bunu doğrudan ön eğitimli **GPT-2 Small** (`124M`, burada $d = 768$ ve $2d = 1536$) üzerinde The Time Machine metninin $T = 1024$ belirteçlik bir pasajında sınıyoruz:

<!--en:b25809ca-->
`GPT` sınıfını yeniden yazmadan her katmanın içindeki anahtarları ve değerleri yakalayıp dönüştürmek için, $i$ bloğunun dikkatini bir `attn_fn(q, k, v, i)` geri çağrısına devreden `forward_blocks(model, X, attn_fn)` işlevini tanımlıyor ve standart nedensel dikkatin `gpt2(x)` çıktısıyla $10^{-5}$ dâhilinde eşleştiğini doğrularken $512 \dots 1023$ konumları üzerindeki temel `tail_loss` değerimizi belirliyoruz:

<!--en:4138db14-->
Kitabın sonraki 1024 belirtecini (`calib`) her katmanın birleştirilmiş anahtar-değer satırları için deneysel bir PCA/SVD tabanı $\mathbf{U}_i \in \mathbb{R}^{2d \times r}$ oturtmak üzere kullanmak (`fit_bases`) ve değerlendirilen `x` pasajının anahtarlarını ve değerlerini en üst $r \in \{512, 256, 128\}$ doğrultuya izdüşürmek (`projected`), yeniden eğitim olmadan bile GPT-2'nin KV önbelleğinin ne ölçüde sıkıştırılabilir olduğunu ölçer:

<!--en:5e43661f-->
Her blok $2d$ boyutundaki anahtarlarını ve değerlerini tek bir $d$ boyutlu girdiden tek bir matris ve tek bir ek girdiyle hesapladığından, bunlar yalnızca $d = 768$ boyutlu bir afin alt uzayda yer alır; çıktıdaki "of 768" ifadesi bunu gösterir. Sonradan uygulanan doğrusal izdüşüm bile GPT-2'nin KV vektörlerini ölçülebilir bir bozulma olmadan (3.58 karşısında 3.61 nat) $6\times$ oranında ($2d = 1536$ içinden $r = 256$) sıkıştırırken, $r = 128$ yarım nattan fazlasına mal olur; düşük kerteli darboğaz DeepSeek-V2/V3'ün **Çok Başlı Gizil Dikkat (MLA)** :cite:`Liu.Feng.Xue.ea.2024` mimarisinde olduğu gibi uçtan uca eğitildiğinde ise tek bir 512 boyutlu gizil vektör tüm başların anahtarlarının ve değerlerinin yerini $>16\times$ sıkıştırmayla alır.

<!--en:69f7ea47-->
### Eksen 3: Kayan Pencereler ve Dikkat Yutakları

<!--en:215527fd-->
Üçüncü eksenimiz önbellekte saklanan $n$ dizi uzunluğunu en son $w$ belirteçlik kayan bir pencereyle sınırlar (:numref:`sec_windowed-linear-attention`). Ancak 1024 belirteçlik bir pasaj üzerinde ön eğitimli GPT-2 modeline saf bir kayan pencere ($w = 256$) uygularsak, kuyruk belirteçlerindeki ($t \ge 512$) çapraz entropi $\sim 3.6$ nat düzeyinden $8$ natın üzerine sıçrar.

<!--en:b58bef88-->
Nedenini görmek için `sink_mass`, GPT-2'nin 12 katmanının her birinde $t \ge 64$ konumlarındaki sorguların **belirteç 0** konumuna (dizinin en ilk belirtecine) atadığı ortalama dikkat olasılığını ölçer:

<!--en:9cb64c07-->
GPT-2'nin orta ve üst katmanlarında sorgular, konum 0'da hangi sözcük bulunursa bulunsun **tüm dikkat ağırlıklarının %30 ile yaklaşık %60 kadarını belirteç 0 üzerine** yerleştirir. Softmax olasılıklarının toplamı $1$ olmak zorunda olduğundan dikkat başları, hiçbir yerel belirteç eşleşmediğinde *her* nedensel sorguya görünür olan tek konumlar olan en erken belirteçleri varsayılan bir **dikkat yutağı** :cite:`Xiao.Tian.Chen.ea.2024` olarak kullanır. Saf bir kayan pencere konum 0'ı geçtiğinde ($t \ge w$), belirteç 0'ı softmax paydasından çıkarmak bu $30\text{--}60\%$ olasılık kütlesini kalan pencere belirteçlerinin üzerine zorlar ve artık akışı bozar.

<!--en:b46ea181-->
En son $w = 256$ belirtecin yanı sıra önbelleğin en önünde yalnızca $s \in \{1, 4\}$ başlangıç yutak belirtecini sabit tutmak (toplamda önbellekte $w + s$ belirteç), GPT-2'nin doğrulama kaybını neredeyse tamamen tam bağlamlı temel değerine geri döndürür:

<!--en:4304831a-->
## Önbellek Küçültme Yöntemlerinin Karşılaştırması

<!--en:434460fc-->
:$M_{\textrm{KV}} = 2 b B L n H_{\textrm{kv}} d_h$ ifadesinin üç çarpanı boyunca KV önbelleği küçültme mekanizmalarının özeti.

<!--en:7fa37808-->
| Yöntem | Azaltılan çarpan | Dizi başına saklanan sayı | Eğitim gerekir mi? |

<!--en:726b8869-->
| **Paylaşılan KV başları (GQA, MQA)** :cite:`Shazeer.2019,Ainslie.Lee-Thorp.Jong.ea.2023` | Başlar $H_{\textrm{kv}} < H$ | $2 L n H_{\textrm{kv}} d_h$ | Evet: sıfırdan eğitim veya yukarı eğitim ($\sim 5\text{--}10\%$) |

<!--en:68887846-->
| **Düşük kerteli gizil vektör (MLA)** :cite:`Liu.Feng.Xue.ea.2024` | Genişlik $2 H_{\textrm{kv}} d_h \to r$ | $\approx L n r$ (artı küçük bir döner anahtar) | MLA için evet; sonradan SVD tabanı $\sim 6\times$ düzeye kadar çalışır |

<!--en:54c1e51d-->
| **Yutaklı kayan pencere** :cite:`Xiao.Tian.Chen.ea.2024` | Uzunluk $n \to w + s$ | $2 L (w + s) H_{\textrm{kv}} d_h$ | $s \ge 1$ olduğunda ön eğitimli modellerde sıfır atışta çalışır |

<!--en:30ac03ff-->
## Özet

<!--en:6614a6e0-->
**KV önbellekleme**, geçmiş belirteçlerin RoPE sonrası anahtarlarını ve değerlerini saklayarak her kod çözme adımının yalnızca tek yeni belirteci (`n = 1`) izdüşürmesini sağlar; böylece üretilen $T$ belirteç boyunca izdüşüm işini özdeş logitler üreterek $O(T^2)$ mertebesinden $O(T)$ belirteç değerlendirmesine (ve dikkat puanlamasını $O(T^3)$ mertebesinden $O(T^2)$ mertebesine) indirir. Donanım çatı çizgisi üzerinde (:numref:`fig_kv-cache-roofline`) sunum, hesaplama sınırlı **ön doldurma** (yüksek aritmetik yoğunlukta paralel işlenen $n = T_p$ istem belirteci) ile bellek bant genişliği sınırlı **kod çözme** (düşük aritmetik yoğunlukta adım başına $n = 1$ belirteç) olarak ikiye ayrılır. **Yığınlı kod çözme**, ağırlık okumalarını eşzamanlı $B$ dizi boyunca amorti eder (:eqref:`eq_kv-cache-batch-throughput`); KV önbellek trafiği baskın çıkıp iş hacmi $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$ değerinde doyuma ulaşana dek iş hacmini $B$ ile doğrusal ölçekler. Hem kapasiteyi hem de büyük yığınlı iş hacmini yükseltmek için modern mimariler $M_{\textrm{KV}} = 2 b L n H_{\textrm{kv}} d_h$ (:eqref:`eq_kv-cache-bytes`) büyüklüğünü üç dik eksen boyunca sıkıştırır (:numref:`tab_kv-cache-reduction`): baş sayısı (**GQA/MQA**), kanal genişliği (**düşük kerteli KV / MLA**) ve dizi uzunluğu (**dikkat yutaklı kayan pencereler**).

<!--en:2294243a-->
## Alıştırmalar

<!--en:3ef60c5b-->
1. **70B parametreli bir modelin önbellek belleği ve yığın sınırları.** Llama 3.1 70B modeli, BF16 biçiminde ($b = 2$ bayt) saklanan $L = 80$ katmana, $d = 8192$ gizli boyutuna, $H = 64$ sorgu başına ($d_h = 128$) ve $H_{\textrm{kv}} = 8$ anahtar-değer başı içerir.
   1. Tam $n = 131{,}072$ ($128\textrm{K}$) bağlam uzunluğunda tek bir dizinin KV önbellek boyutu $M_{\textrm{KV}}(n, 1)$ değerini hesaplamak için :eqref:`eq_kv-cache-bytes` ifadesini kullanın ve bunu standart MHA ($H_{\textrm{kv}} = 64$) altında önbelleğin tutacağı maliyetle karşılaştırın.
   2. Toplam $8 \times 80 = 640\textrm{ GB}$ HBM belleğe sahip ($140\textrm{ GB}$ kadarı BF16 model ağırlıklarını tutan) 8 GPU'lu bir düğümde, kalan $500\textrm{ GB}$ içine GQA ($H_{\textrm{kv}} = 8$) ve MHA ($H_{\textrm{kv}} = 64$) altında sığabilecek $128\textrm{K}$ belirteçlik dizilerin en büyük $B$ yığın boyutu nedir?
   :exlabel:`ex_kv-cache-70b`

<!--en:b7661909-->
2. **Yığınlı kod çözme iş hacmi ve KV bant genişliği tavanı.** :exref:`ex_kv-cache-70b` içindeki 70B modelini toplam HBM bant genişliği $\mathcal{B}_{\textrm{HBM}} = 24\textrm{ TB/s}$ ve $M_{\textrm{weights}} = 140\textrm{ GB}$ olan bir sistem üzerinde $n = 32{,}768$ bağlam uzunluğunda sunun.
   1. Hem GQA ($H_{\textrm{kv}} = 8$) hem de MHA ($H_{\textrm{kv}} = 64$) için $B \in \{1, 8, 32, 128, 512\}$ yığın boyutlarında :eqref:`eq_kv-cache-batch-throughput` bant genişliği üst sınırını hesaplayın.
   2. Her bir yapılandırma, asimptotik tavanı olan $\lim_{B \to \infty} \textrm{Throughput}(B, n) = \mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$ değerinin yarısına hangi $B_{1/2}$ yığın boyutunda ulaşır?
   :exlabel:`ex_kv-cache-70b-batch`

<!--en:6df49ae2-->
3. **$K$ tamamlama arasında ön ek paylaşımı.** Bir yığındaki $K = 16$ dizinin $n_{\textrm{shared}} = 4096$ belirteçlik ortak bir sistem istemini paylaştığını ve her birinin $n_{\textrm{unique}} = 256$ özgün belirteç ürettiğini varsayın. Paylaşılan ön ek KV önbelleği tüm $K$ dizi için adım başına **bir kez** saklanıp okunduğunda :eqref:`eq_kv-cache-batch-throughput` paydasını değiştirin ve 70B GQA modeli için $K = 16$ değerinde ortaya çıkan iş hacmi hızlanmasını hesaplayın.
   :exlabel:`ex_kv-cache-shared-reads`

<!--en:84ebd5d7-->
4. **INT8 / FP8 KV önbelleği nicemlemesi.** GPT-2'nin önbelleğe alınmış anahtarlarını ve değerlerini `forward_blocks` içinde belirteç başına simetrik 8 bitlik tamsayı nicemlemesi kullanarak saklayın: her $\mathbf{u} \in \mathbb{R}^d$ belirteç vektörü için $s = \max_j |u_j| / 127$ ölçeğini hesaplayın, $\tilde{\mathbf{u}} = s \cdot \textrm{round}(\mathbf{u} / s)$ olarak nicemleyin ve dikkat içinde $\tilde{\mathbf{u}}$ kullanın. Anahtarları ve değerleri 8 bite (FP32 önbelleğimizden $4\times$, BF16'dan $2\times$ daha küçük) ve 4 bite (`max / 7`, $8\times$ / $4\times$) nicemlediğinizde `x` üzerindeki `tail_loss` değişimini ölçün.
   :exlabel:`ex_kv-cache-quantization`

<!--en:0bdb69b2-->
5. **Dikkat yutakları ve sanal yutak logiti ($\textrm{softmax}_1$).** :citet:`Xiao.Tian.Chen.ea.2024` ve gpt-oss (:numref:`tab_modern-recipe`), standart softmax dikkat ağırlıklarının toplamını $1$ olmaya zorladığı için bir başın dikkat yutağına gereksinim duyduğunu belirtir.
   1. `forward_blocks` içindeki softmax işlemini (herhangi bir değer vektörü eklemeden paydaya belirteç dışı bir $b = 5.0$ yutak logiti ekleyerek) $\textrm{softmax}_1(\mathbf{s})_j = \frac{e^{s_j}}{e^{b} + \sum_{m} e^{s_m}}$ ile değiştirin.
   2. Saf kayan pencereyi ($w = 256, s = 0$ tutulan yutak belirteci) $b = 5.0$ ile GPT-2 üzerinde değerlendirin. Sanal payda logiti, $s = 0$ kayıp sıçramasının ne kadarını ortadan kaldırır?
   :exlabel:`ex_kv-cache-sink-logit`

<!--en:08408049-->
6. **Düşük kerteli anahtar-değer geri çatmalarının $\mathbf{W}_q$ ve $\mathbf{W}_o$ içine soğurulması.** $\ell$ katmanının her $j$ belirtecini tek bir $\mathbf{c}_j \in \mathbb{R}^r$ ($r \ll d_h H$) gizil vektörüne sıkıştırdığını ve $m$ başının anahtarıyla değerinin bundan $\mathbf{k}_{j,m} = \mathbf{c}_j \mathbf{B}_{k,m}$ ve $\mathbf{v}_{j,m} = \mathbf{c}_j \mathbf{B}_{v,m}$ ($\mathbf{B}_{k,m}, \mathbf{B}_{v,m} \in \mathbb{R}^{r \times d_h}$) yoluyla geri çatıldığını varsayın.
   1. $\mathbf{q}_{t,m}\mathbf{k}_{j,m}^\top = (\mathbf{x}_t \mathbf{W}_{q,m} \mathbf{B}_{k,m}^\top)\mathbf{c}_j^\top$ ve $\bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{v}_{j,m}\bigr)\mathbf{W}_{o,m} = \bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{c}_j\bigr)(\mathbf{B}_{v,m}\mathbf{W}_{o,m})$ olduğunu gösterin.
   2. Kod çözme sırasında $\mathbf{B}_{k,m}^\top$ matrisini $\mathbf{W}_{q,m}$ içine ve $\mathbf{B}_{v,m}$ matrisini $\mathbf{W}_{o,m}$ içine soğurmanın tam $\mathbf{k}_{j,m}$ anahtarlarını veya $\mathbf{v}_{j,m}$ değerlerini HBM'de açıkça oluşturmaktan neden kaçındığını ve DeepSeek-V2/V3'ün $\mathbf{c}_j \mathbf{B}_{k,m}$ çarpımını döndürmek yerine RoPE işlemini neden ayrı ve dar bir ayrık $\mathbf{k}_j^{\textrm{RoPE}}$ anahtarına uyguladığını açıklayın.
   :exlabel:`ex_kv-cache-absorbed`

<!--en:a3c66b42-->
7. **Sabit boyutlu bir akış halka tamponu önbelleğinin gerçekleştirilmesi.** Katman başına yalnızca $s + w$ belirteç yuvası önceden ayıran (ilk $s = 4$ yutak konumunu $0 \dots s-1$ yuvalarında tutan ve $t \ge s$ için döngüsel bir tamponda $s + ((t - s) \bmod w)$ yuvalarının üzerine yazan) `init_cache` ve `forward_cached` işlevlerinin bir `StreamingCache` türevini yazın ve sabit $O(s + w)$ önbellek belleği kullanarak 2048 belirteç ürettiğini doğrulayın. `gpt2` modelinde yalnızca 1024 öğrenilmiş konum vardır; bu nedenle ya konum indeksi sınırsız büyüyebilen döner konumlu (`pos='rope'`) bir model kullanın ya da :citet:`Xiao.Tian.Chen.ea.2024` çalışmasında yapıldığı gibi `gpt2` içindeki her belirtece kendi önbellek yuvasının konumunu atayın.
   :exlabel:`ex_kv-cache-streaming`

<!--en:9f984824-->
[Tartışmalar](https://d2l.discourse.group/t/36776)

<!--en:003eaccb-->
KV Önbelleği, Donanım Çatı Çizgisi ve Önbellek Küçültme<br>**KV önbellekleme · ön doldurma ve kod çözme · aritmetik yoğunluk · yığınlı iş hacmi · GQA ve yukarı eğitim · düşük kerteli MLA · dikkat yutakları**

<!--en:e58995e3-->
::: {.slide title="Naif Üretim 250× Gereksiz İş Yapar"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:b40bd735-->
- **Naif `GPT.generate` ($O(T^2)$ iş):** Üretilen her belirteçte $3{,}584, 3{,}585, \dots, 3{,}839$ tam ön ekini yeniden çalıştırır ($950{,}144$ belirteç değerlendirmesi).

<!--en:8f8de9a3-->
- **Geçmişin yeniden hesaplanması neden gereksizdir:** Nedensel bir maske altında $s < t$ konumundaki $(\mathbf{k}_s, \mathbf{v}_s)$ çifti $t$ belirteci geldiğinde asla değişmez.

<!--en:8f1123af-->
- **Önbellekli üretim ($O(T)$ iş):** İstemi bir kez ve her yeni belirteci bir kez işler ($3{,}840$ değerlendirme; **$250\times$ daha az iş**).

<!--en:0e978d61-->
::: {.slide title="Nedensellik Geçmiş Anahtarları ve Değerleri Dondurur"}

<!--en:e49b26ee-->
[Önbellekleme İlkesi]{.kicker}

<!--en:af8f48dd-->
- **Her blokta ne önbelleğe alınır:** $\mathbf{q}_s$ ($s < t$) sorgusu yalnızca $s+1$ belirteci üretilirken kullanılır ve bir daha hiç gerekmez. Gelecekteki adımlar yalnızca RoPE sonrası $\mathbf{K}_{1:t}$ anahtarlarını ve $\mathbf{V}_{1:t}$ değerlerini okur.

<!--en:845101a4-->
- **Aşama 1, ön doldurma ($n = T_p$ belirteç):** Tüm istemi tek bir paralel ileri geçişte (`offset = 0`) işleyerek önbelleğin $0, \dots, T_p - 1$ yuvalarını doldurur.

<!--en:5dce16dd-->
- **Aşama 2, kod çözme (adım başına $n = 1$ belirteç):** Yalnızca en yeni $x_t$ belirtecini $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$ üçlüsüne izdüşürür, $t$ yuvasına yazar ve $\mathbf{q}_t$ sorgusunu önbellekteki $(\mathbf{K}_{0:t}, \mathbf{V}_{0:t})$ boyunca dikkate sokar.

<!--en:d9855c47-->
::: {.slide title="Önceden Ayrılmış Statik Tamponlar ve Konum Kaymaları"}

<!--en:a67ece75-->
[Tampon Mimarisi]{.kicker}

<!--en:5675e9a5-->
- **Sabit şekilli tampon ayırma (`init_cache`):** Üretim başlamadan önce blok başına $(B, H_{\text{kv}}, T_{\max}, d_h)$ şeklinde sıfırlanmış `ks[i], vs[i]` tensörlerini önceden ayırır.

<!--en:6a6ecab7-->
- **Konum kayması `t` ve Boole maskesi:** Sorguları/anahtarları $t$ kaymasında döndürür ve $> t$ olan yazılmamış yuvaları (`arange(T_max) <= pos[:, None]`) maskeler; tensör şekillerini statik tutarak derleyicinin kod çözme adımını **bir kez** derlemesini sağlar.

<!--en:796ed340-->
::: {.slide title="Önbellekli Adım: Bir Yuva Yaz, Ön Eki Oku" only="pytorch"}

<!--en:ce0f4436-->
[Gerçekleştirim]{.kicker}

<!--en:d1dc40ac-->
`forward_cached` içinde her ön normalleştirmeli blok yalnızca yeni `X` belirteçlerini izdüşürür, `k, v` değerlerini yerinde `pos = t + arange(T)` konumuna yazar ve tampon boyunca dikkat uygular:

<!--en:5c86a123-->
Önbellek tensörlerini `torch._dynamo.mark_static_address(u)` ile işaretlemek, `triton.cudagraphs=True` ayarlı `torch.compile` aracının tüm kod çözme adımını sıfıra yakın Python çağrı ek yüküyle yeniden oynatmasına olanak tanır.

<!--en:cfef7cd4-->
::: {.slide title="Önbellekli Adım: Bir Yuva Yaz, Ön Eki Oku" only="jax"}

<!--en:ce0f4436-2-->
[Gerçekleştirim]{.kicker}

<!--en:7b6f6602-->
`forward_cached` içinde her ön normalleştirmeli blok yalnızca yeni `X` belirteçlerini izdüşürür, `ks[i], vs[i]` tamponlarının `(0, t, 0, 0)` dilimini günceller ve tampon boyunca dikkat uygular:

<!--en:311d0222-->
`jax.lax.fori_loop` çevresindeki `@jax.jit` çağrısına `donate_argnames=('ks', 'vs')` geçirmek, XLA'nın bağışlanan KV önbellek tamponlarını kopya ayırmadan yerinde güncellemesine olanak tanır.

<!--en:05debd3e-->
::: {.slide title="Tam Logit Eşdeğerliğinin Doğrulanması"}

<!--en:8cd49386-->
[Doğruluk Denetimi]{.kicker}

<!--en:f630b905-->
KV önbellekleme **bir yaklaşıklama değildir**: $16$ belirteci ön doldurup ardından $32$ belirteç boyunca tek tek ilerlemek, hem döner hem de öğrenilmiş konumlar için tüm $48$ belirteç üzerindeki önbelleksiz tek bir geçişle (yuvarlama dâhilinde, $\sim 10^{-6}$) **aynı logitleri** verir:

<!--en:bd7b7215-->
::: {.slide title="Deneysel Hızlanma: 4000 Belirteçte 20× Üzerinde Daha Hızlı"}

<!--en:974e8e9e-->
[Gerçek Zaman Kıyaslaması]{.kicker}

<!--en:e58adc22-->
- **Naif adım süresi $n$ bağlamıyla doğrusal büyür:** 124M parametreli bir modelde tüm ön eki yeniden hesaplamak $n = 4{,}032$ noktasında $33\text{--}53\text{ ms/token}$ düzeyine ulaşır ve 256 belirteçlik bir devamın $8\text{ seconds}$ üzerinde sürmesine yol açar.

<!--en:1fa95fb7-->
- **Önbellekli adım süresi sabit kalır ($\sim 1\text{ ms/token}$):** Tek bir belirteci izdüşürmek tüm $4{,}096$ belirteçlik aralık boyunca $0.8\text{--}1.3\text{ ms}$ sürer.

<!--en:ae501d39-->
::: {.slide title="KV Önbelleği Bellek Ayak İzi Formülü"}

<!--en:55c7ed9c-->
[Bellek Muhasebesi]{.kicker}

<!--en:10482bf3-->
- $L$ blok, $B$ yığın boyutu, $n$ uzunluğu ve eleman başına $b$ baytla $d_h$ genişliğindeki $H_{\text{kv}}$ baş boyunca hem $\mathbf{K}$ hem de $\mathbf{V}$ saklamak şu kadar bellek gerektirir:
  $$M_{\mathrm{KV}}(n, B) = 2 \, b \, B \, L \, n \, H_{\mathrm{kv}} \, d_h \;\;\text{bytes}$$

<!--en:c93815c9-->
- GPT-2 Small modelinde (FP32, $72\text{ KiB/token}$), $n = 4{,}096$ bağlamı $B = 1$ için $288\text{ MiB}$ ve **$B = 16$ için $4.5\text{ GiB}$** (ağırlıkların $10\times$ katı) yer kaplar.

<!--en:2c081b7b-->
::: {.slide title="Tek Belirteçli Kod Çözme Neden Bellek Bant Genişliği Sınırlıdır?"}

<!--en:463ae47f-->
[Bant Genişliği Tabanı]{.kicker}

<!--en:e7761e84-->
- **Hesaplama ve bellek aktarımı:** GPT-2 Small modelinde ($B = 1$), $2N \approx 2.5 \times 10^8\text{ FLOPs}$ işlemi $83\text{ TFLOP/s}$ hızda $0.003\text{ ms}$ sürer; buna karşılık $498\text{ MB}$ büyüklüğündeki FP32 ağırlıklarını $1\text{ TB/s}$ HBM üzerinden akıtmak katı bir **$0.50\text{ ms/token}$** aktarım tabanı dayatır.

<!--en:6de07444-->
- **Ölçülen gecikme ($0.8\text{--}1.3\text{ ms/token}$):** Ağırlık akıtma tabanının yaklaşık $1.6\text{--}2.6\times$ katı içinde yer alır (uzun bağlamlardaki önbellek baytları sayıldığında daha da yakın).

<!--en:efcc2cae-->
::: {.slide title="Donanım Çatı Çizgisinde Ön Doldurma ve Kod Çözme"}

<!--en:eacee862-->
[Çatı Çizgisi Modeli]{.kicker}

<!--en:ef22d533-->
- **Aritmetik yoğunluk ($I = \text{FLOPs} / \text{Bytes}$):** Tepe hesaplamanın ($83\text{ TFLOP/s}$) HBM bant genişliğine ($1\text{ TB/s}$) oranı, $I^* \approx 82\text{ FLOPs/byte}$ değerindeki donanım **sırt noktasını** tanımlar.

<!--en:09c131c4-->
- **Kod çözme ($n = 1, B = 1$):** $4N + M_{\text{KV}}$ bayt okurken $2N$ FLOP gerçekleştirir ($2{,}048$ bağlamında $I \approx 0.38\text{ FLOPs/byte}$); sırt noktasının $200\times$ altındadır (**bant genişliği sınırlı**).

<!--en:e0900634-->
- **Ön doldurma (paralel $n = 2{,}048$):** Her ağırlık okumasını $2{,}048$ belirteç boyunca yeniden kullanır ($I \approx 780\text{ FLOPs/byte}$); sırt noktasının oldukça üzerindedir (**hesaplama sınırlı**).

<!--en:e0184ea1-->
::: {.slide title="Ön Doldurma ve Kod Çözme İş Hacminin Ölçülmesi"}

<!--en:d66f3092-->
[Çatı Çizgisi Doğrulaması]{.kicker}

<!--en:a1ad9234-->
- 2048 belirteçlik bir ön doldurmayı $2{,}048$ bağlamındaki tek belirteçlik bir kod çözme adımıyla kıyaslamak, iki sunum rejimi arasındaki $100\times$ farkı doğrular:

<!--en:0939a94e-->
- **TTFT** değerini hesaplama sınırlı ön doldurma, **ITL** değerini ise bellek bant genişliği sınırlı kod çözme belirler.

<!--en:674445eb-->
::: {.slide title="Yığınlı Kod Çözme ve KV Bant Genişliği Tavanı"}

<!--en:e5656e41-->
[Ağırlık Okumalarını Amorti Etme]{.kicker}

<!--en:d490a647-->
$B$ dizinin kodunu aynı anda çözmek, tüm $B$ belirteç için adım başına $M_{\text{weights}}$ model ağırlıklarını **bir kez** okur, ancak yine de $B$ ayrı KV önbelleğini ($B \cdot M_{\text{KV}}(n, 1)$ bayt) okumak zorundadır:

<!--en:c8d0e459-->
- **Küçük yığın rejimi ($B \, M_{\text{KV}} \ll M_{\text{weights}}$):** HBM trafiğine ağırlık okumaları baskın çıkar; bu nedenle toplam iş hacmi $B$ ile neredeyse doğrusal ölçeklenir ("bedava yığınlama").

<!--en:868a4297-->
- **Yarı doygunluk yığın boyutu ($B_{1/2} = M_{\text{weights}} / M_{\text{KV}}(n, 1)$):** Toplam KV önbellek baytlarının model ağırlık baytlarına eşit olduğu yığın boyutudur ($n = 128$ için $B_{1/2} \approx 53$, ancak $n = 1{,}024$ için $B_{1/2} \approx 6.6$).

<!--en:e12c7117-->
::: {.slide title="Yığın Boyutuna Karşı Ölçülen Kod Çözme İş Hacmi"}

<!--en:e5656e41-2-->
[Ağırlık Okumalarını Amorti Etme]{.kicker}

<!--en:aa7aa3d9-->
::: {.slide title="KV Önbelleğini Küçültmek İçin Üç Dik Eksen"}

<!--en:4a87d871-->
[Önbellek Sıkıştırmasına Genel Bakış]{.kicker}

<!--en:cba7b250-->
- Hem VRAM kapasitesi hem de büyük yığınlı iş hacmi tavanı $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n, 1)$, $M_{\text{KV}}(n, 1) = 2 b L n H_{\text{kv}} d_h$ değeriyle ters orantılı ölçeklendiğinden modern LLM'ler her üç çarpanı da sıkıştırır:
  1. **Baş sayısı ($H_{\text{kv}}$):** GQA ve MQA ($4\text{--}8\times$).
  2. **Öznitelik genişliği ($2 H_{\text{kv}} d_h$):** Düşük kerteli SVD / MLA ($6\text{--}16\times$).
  3. **Dizi uzunluğu ($n$):** Kayan pencere $w$ + $s$ yutak.

<!--en:e87cb65e-->
::: {.slide title="Eksen 1: Gruplu Sorgu (GQA) ve Çoklu Sorgu Dikkati"}

<!--en:7f410f60-->
[Anahtar-Değer Başlarını Paylaşma]{.kicker}

<!--en:7c95c119-->
- **Çok başlı dikkat (MHA, $H_{\text{kv}} = H$):** Her sorgu başının kendine özel bir anahtar ve değer başı vardır.

<!--en:c768d884-->
- **Çoklu sorgu dikkati (MQA, $H_{\text{kv}} = 1$, Shazeer 2019):** Tüm $H$ sorgu başı tek bir anahtar ve değer başını paylaşarak önbelleği $H\times$ küçültür.

<!--en:0cfd992d-->
- **Gruplu sorgu dikkati (GQA, $1 < H_{\text{kv}} < H$, Ainslie vd. 2023):** $H$ sorgu başını $G = H / H_{\text{kv}}$ boyutunda $H_{\text{kv}}$ gruba ayırarak MHA kalitesini yakalarken önbelleği $G\times$ küçültür (Llama 3 ve Qwen3 modellerinde kullanılır).

<!--en:e1735094-->
::: {.slide title="GQA Yukarı Eğitimiyle MHA Kontrol Noktalarını Dönüştürme"}

<!--en:933f125e-->
[Kontrol Noktası Yukarı Eğitimi]{.kicker}

<!--en:dc081b09-->
Halihazırda eğitilmiş çok başlı bir kontrol noktasını ($H_{\text{kv}} = H$) sıfırdan yeniden eğitmeden bir GQA modeline ($H_{\text{kv}} = H/G$) dönüştürebilir miyiz?

<!--en:cffe9aaf-->
- **Sıfırdan eğitim:** GQA ($H_{\text{kv}} = 2$, $4\times$ daha küçük önbellek), MHA ($H_{\text{kv}} = 8$) ile **$1.34\text{ nats/byte}$** değerinde eşleşir.

<!--en:9c3e11f6-->
- **Ortalama ortaklama + $5\text{--}10\%$ yukarı eğitim:** Sıfır atışlı dönüştürme $2.8\text{ nats}$ civarında başlar, ancak yalnızca $100$ adımlık ($10\%$) yukarı eğitim kaybı **$1.47\text{--}1.48\text{ nats}$** düzeyine geri taşır; bu değer yalnızca ilk başı korumanın (`first`) veya 50 adım sıfırdan eğitmenin ($2.7\text{ nats}$) çok ilerisindedir.

<!--en:a28cf49e-->
::: {.slide title="Eksen 2: Düşük Kerteli KV Alt Uzayları ve Gizil Dikkat (MLA)"}

<!--en:24d8b5d1-->
[Düşük Kerteli KV Sıkıştırması]{.kicker}

<!--en:daa261e7-->
- **Sonradan SVD izdüşümü ($6\times$):** GPT-2'nin $1{,}536$ boyutlu $[\mathbf{k}_t; \mathbf{v}_t]$ vektörünü en üst $r = 256$ tekil vektörüne izdüşürmek şaşkınlığı korur ($36$ karşısında $37$).

<!--en:5f36d824-->
- **Çok başlı gizil dikkat (MLA, DeepSeek-V2/V3):** Paylaşılan bir $\mathbf{c}_t \in \mathbb{R}^{r}$ ($r = 512$) gizil vektörünü önbelleğe alır ve kod çözme sırasında yukarı izdüşümleri $\mathbf{W}_q$ ile $\mathbf{W}_o$ içine soğurur.

<!--en:d090ebf8-->
::: {.slide title="Eksen 3: Dikkat Yutakları Olmadan Kayan Pencereler Başarısız Olur"}

<!--en:b249eb03-->
[Dikkat Yutağı Olgusu]{.kicker}

<!--en:6a3f98f2-->
- Ön eğitimli GPT-2 üzerinde saf bir kayan pencere ($w = 256, s = 0$) kuyruk şaşkınlığının **$36$ değerinden $\approx 3{,}840$ düzeyine** sıçramasına neden olur.

<!--en:7f9ea3c9-->
- **Neden?** Softmax ağırlıklarının toplamı $1$ olmak zorunda olduğundan, boşta kalan başlar ağırlıklarının $30\%\text{--}57\%$ kadarını **belirteç 0** üzerine yerleştirir. $t \ge w$ olduğunda belirteç 0'ı çıkarmak artık akışı bozar.

<!--en:f8b4fed1-->
::: {.slide title="Yutak Belirteçlerle Kayan Pencere Şaşkınlığını Geri Kazanma"}

<!--en:c1175535-->
[StreamingLLM ve Yutaklar]{.kicker}

<!--en:835ccf30-->
$w = 256$ kayan pencere yuvasının yanı sıra baştaki yalnızca $s \in \{1, 4\}$ **dikkat yutağı** belirtecini $0 \dots s-1$ önbellek yuvalarında kalıcı olarak tutmak (toplamda önbellekte $w + s$ belirteç, Xiao vd. 2024) çökmeyi sıfır atışta giderir:

<!--en:722b1ecc-->
Tek bir yutak belirteci tutmak ($s = 1$) şaşkınlığı $\approx 3{,}840$ düzeyinden $47$ değerine düşürür ($s = 4$ seçimi, tam $1{,}024$ belirteçlik dikkatin $36$ değerine karşılık $43$ düzeyine ulaşır). Modern mimariler (`gpt-oss` gibi) softmax paydasında her dikkat başına öğrenilebilir bir sanal yutak ek girdisi vererek bir adım daha ileri gider.

<!--en:89811416-->
::: {.slide title="Kavram Kontrolü: Çatı Çizgisi ve KV Önbelleği Boyutlandırma"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:c216c9f9-->
Şu üç sunum hesaplamasını adım adım yapın:

<!--en:34afe91d-->
1. **70B GQA önbellek ayak izi:** Llama 3.1 70B modelinde $L = 80$ katman, $H = 64$ sorgu başı, $d_h = 128$ genişliğinde $H_{\text{kv}} = 8$ KV başı ile BF16 ağırlıklar ($140\text{ GB}$) ve önbellek ($b = 2\text{ B}$) bulunur. KV önbelleği belirteç başına kaç kilobayt kullanır ve tek bir dizinin önbelleği hangi $n$ bağlam uzunluğunda $140\text{ GB}$ ağırlıklara eşit olur (GQA ile MHA karşılaştırması)?

<!--en:5b77ce44-->
2. **Yarı doygunluk yığın boyutu:** FP32 biçimindeki GPT-2 Small için ($M_{\text{weights}} \approx 498\text{ MB}$, $72\text{ KiB/token}$), $n = 4{,}096$ bağlamında KV önbellek trafiği hangi $B_{1/2}$ yığın boyutunda ağırlık trafiğine eşit olur ve $1\text{ TB/s}$ hızda asimptotik kod çözme iş hacmi tavanı nedir?

<!--en:579607ca-->
3. **Pencere + yutak belleği:** $w = 256$ pencereli ve $s = 4$ yutaklı bir akış önbelleği, GPT-2 Small (FP32) üzerinde $100{,}000$ belirteç üretirken ne kadar bellek kullanır?

<!--en:46176696-->
::: {.slide title="Kavram Kontrolü: Çatı Çizgisi ve KV Önbelleği Boyutlandırma (Yanıtlar)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:e81fb346-->
1. GQA altında **$2 \times 2 \times 80 \times 8 \times 128 = 327{,}680\text{ B} = 320\text{ KiB/token}$** (MHA'nın $2.5\text{ MiB/token}$ değerinden $8\times$ daha küçük). Tek bir dizi $140\text{ GB}$ ağırlıklara GQA ile **$n \approx 427\text{K}$ belirteçte**, MHA ile ise yalnızca **$53\text{K}$ belirteçte** eşitlenir.

<!--en:841e163f-->
2. $n = 4{,}096$ için tek bir önbellek $302\text{ MB}$ yer kaplar; dolayısıyla **$B_{1/2} = 498 / 302 \approx 1.6$ dizi** olur ve iş hacmi hiçbir yığın boyutunda $10^{12} / (3.02 \times 10^8) \approx \mathbf{3{,}310\text{ tokens/s}}$ değerini aşamaz.

<!--en:86430f96-->
3. Herhangi bir dizi uzunluğunda **sabit $(256 + 4) \times 72\text{ KiB} = 18.3\text{ MiB}$** (penceresiz $100\text{K}$ önbelleğin $6.9\text{ GiB}$ değerine kıyasla).

<!--en:8ae0b12a-->
::: {.slide title="Özet: Sunum Rejimleri ve KV Önbelleği Sıkıştırması"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:043ae25d-->
| Kavram / yöntem | Matematiksel bağıntı / kural | Sistem ve mimari çıkarımı |

<!--en:c5e28c2c-->
| **Önbellekli kod çözme** | RoPE sonrası $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ önbellekle, $n = 1$ ile ilerle | $T$ belirteçli üretimin ağırlık FLOP'larını özdeş logitlerle $O(T^2)$ mertebesinden $O(T)$ mertebesine indirir |

<!--en:e033a9e7-->
| **KV önbelleği ayak izi** | $M_{\text{KV}}(n, B) = 2 b B L n H_{\text{kv}} d_h$ | $B$ yığını ve $n$ bağlamıyla doğrusal büyür (GPT-2 üzerinde $n = 4096$ için $288\text{ MiB}$) |

<!--en:87d891f9-->
| **Ön doldurma ve kod çözme** | $I_{\text{prefill}} \approx \frac{2Bn}{b_w} \gg I^*$; $I_{\text{decode}} \le \frac{2}{b_w} \ll I^*$ | Ön doldurma **hesaplama sınırlıdır** ($>10^5\text{ tok/s}$); kod çözme **bant genişliği sınırlıdır** ($\sim 10^3\text{ tok/s}$) |

<!--en:8574c720-->
| **Yığınlı kod çözme** | $\text{Throughput}(B,n) \le \frac{B \mathcal{B}_{\text{HBM}}}{M_{\text{weights}} + B M_{\text{KV}}(n,1)}$ | $B \ll B_{1/2}$ için doğrusal hızlanma; $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n,1)$ tavanında doyuma ulaşır |

<!--en:755966f5-->
| **GQA / MQA** | 1 KV başını $G = H / H_{\text{kv}}$ sorgu başı arasında paylaştır | Önbelleği $G\times$ küçültür; MHA kontrol noktaları ortalama ortaklama + $5\text{--}10\%$ yukarı eğitimle dönüştürülür |

<!--en:f4776996-->
| **Düşük kerte / MLA ve yutaklar** | $r$ kerteli gizil $\mathbf{c}_t \in \mathbb{R}^r$; pencere $w + s$ yutak | Genişliği $6\text{--}16\times$ sıkıştırır; $s \ge 1$ yutak belirteci kayan pencerede softmax çökmesini önler |
