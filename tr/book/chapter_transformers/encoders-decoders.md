<!--en:d7b95771-->
# Kodlayıcılar, Kod Çözücüler ve Çapraz Dikkat

<!--en:f37e8b4d-->
Şimdiye kadar kurduğumuz her Transformer yığını bir **nedensel kod çözücü** (:numref:`sec_gpt`) oldu: üçgensel bir maske $i$ belirtecini yalnızca $j \le i$ ön ek konumlarına dikkat yöneltmekle kısıtlayarak tek bir ileri geçişi $T$ adet paralel sonraki belirteç tahminine dönüştürür. Çıkarım zamanında gelecekteki belirteçler henüz var olmadığı için belirteçleri tek tek üretirken nedensel maskeleme zorunludur. Buna karşılık bir belgeyi erişim için gömerken, belirteçleri sınıflandırırken, çeviri için kaynak bir cümleyi kodlarken ya da bir görüntü yaması ızgarasını kodlarken (:numref:`sec_vision-transformer`) olduğu gibi girdi dizisinin *tamamı* baştan mevcutsa, $i$ konumunun $j > i$ konumlarını okumasını yasaklamak çevredeki bağlamın yarısını çöpe atar.

<!--en:6c96e267-->
Hesaplamanın başında hangi belirteçlerin mevcut olduğuna ve girdi ile çıktının aynı diziye ait olup olmadığına bağlı olarak aynı `TransformerBlock` (:numref:`sec_transformer-block`) üç temel bağlantı düzenini destekler (:numref:`fig_three-wirings`):

<!--en:bff9b4da-->
1. **Yalnızca kodlayıcı (çift yönlü özdikkat):** Her belirteç her belirtece dikkat yöneltir (`is_causal=False`) ve eksiksiz bir girdi dizisinin bağlama duyarlı temsilini tek geçişte hesaplar (BERT :cite:`Devlin.Chang.Lee.ea.2018`, RoBERTa :cite:`Liu.Ott.Goyal.ea.2019`, ViT :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`).

<!--en:cf4590ca-->
2. **Yalnızca kod çözücü (nedensel özdikkat):** Her belirteç yalnızca kendisine ve daha önceki konumlara dikkat yöneltir (`is_causal=True`); böylece tek bir türdeş yığın içinde hem istem okumayı hem de otoregresif üretimi destekler (GPT, Llama 3, Qwen3).

<!--en:5eacca8b-->
3. **Kodlayıcı-kod çözücü (çift yönlü kodlayıcı + çapraz dikkatli nedensel kod çözücü):** Çift yönlü bir kodlayıcı $\mathbf{X}_{\textrm{src}}$ kaynak dizisini $\mathbf{H}_{\textrm{enc}}$ bağlamsal temsillerine eşler; nedensel bir kod çözücü ise **çapraz dikkat** aracılığıyla $\mathbf{H}_{\textrm{enc}}$ temsillerini sorgularken $\mathbf{Y}_{\textrm{tgt}}$ hedef dizisini her seferinde bir belirteç üretir (özgün 2017 Transformer modeli :cite:`Vaswani.Shazeer.Parmar.ea.2017`, T5 :cite:`raffel2020exploring`, Whisper :cite:`radford2023whisper`).

<!--en:222e20ca-->
## Kodlayıcı, Kod Çözücü ve Kodlayıcı-Kod Çözücü Mimarileri

<!--en:62475b2c-->
![Üç bağlantı düzeni ve dikkat örüntüleri (sorgu konumu aşağı, anahtar konumu sağa doğru ilerler; dolu hücre sorgunun o anahtara dikkat yöneltebileceği anlamına gelir). Yalnızca kodlayıcı: her belirteç her belirtece dikkat yöneltir. Yalnızca kod çözücü: her belirteç yalnızca kendisine ve geçmişine dikkat yöneltir. Kodlayıcı-kod çözücü: kaynak dizi kendi içinde çift yönlü dikkat yöneltirken, her hedef belirteç çapraz dikkat yoluyla tüm kaynağa (açık renkli hücreler) ve nedensel olarak kendi geçmişine dikkat yöneltir. Üçüncü panel yapısal bir gerçeği gizler: kaynak satırları ile hedef satırları iki ayrı yığına aittir ve her kod çözücü bloğu son kodlayıcı bloğunun çıktısını okur.](../img/mdl-transformers-three-wirings.svg)

<!--en:7f349cdc-->
## Çift Yönlü Bağlam ve Maskeli Belirteç Tahmini

<!--en:523f954c-->
### Çift Yönlü Kodlayıcı

<!--en:07f8da1a-->
`d2l.TransformerBlock` yapısından nedensel maskeyi kaldırmak, nedensel bir yığını belirteç kimliklerinden oluşan bir girdi yığınını (ve isteğe bağlı bir dolgu maskesini) $(B, n, d)$ şekilli bağlamsal temsillere eşleyen **çift yönlü bir Transformer kodlayıcısına** (`TransformerEncoder`) dönüştürür:

<!--en:9ad2ca11-->
### Maskeli Dil Modelleme (MLM) Amacı

<!--en:949e9a85-->
Çift yönlü bir yığın neden :numref:`sec_gpt` içindeki sonraki belirteç tahmini amacıyla eğitilemez? $t$ konumunun hedefi $x_{t+1}$ belirtecidir ve bu belirteç $t+1$ konumundaki girdidir. Maske olmadığında daha tek bir blok bile $t$ konumunun $t+1$ konumuna dikkat yöneltip kendi hedefini doğrudan oradan okumasına izin verir (:numref:`fig_mdl-transformers-leakage`); bu da sonraki belirteç tahminini önemsiz bir kopyalama işlemine indirger.

<!--en:c1768a8b-->
![Tek blokta sonraki belirteç tahmini. Maske olmadığında konum 3, kendi hedefi olan $x_4$ dahil tüm girdilere dikkat yöneltir. Nedensel maskeyle yalnızca konum 1 ile 3 arasını okur.](../img/mdl-transformers-leakage.svg)

<!--en:4d28580d-->
**BERT** :cite:`Devlin.Chang.Lee.ea.2018` ile tanıtılan **Maskeli Dil Modelleme (MLM)**, sonraki belirteç tahminini bir boşluk doldurma göreviyle değiştirir: rastgele bir $M \subset \{1, \dots, n\}$ konum alt kümesi seçilir (tipik olarak belirteçlerin $p = 15\%$ kadarı), bozulmuş $\tilde{\mathbf{x}}$ girdisinde her $x_i$ ($i \in M$) özel bir `<mask>` belirteç kimliğiyle değiştirilir ve özgün belirteçleri yeniden oluşturmanın çapraz entropisi *yalnızca maskelenmiş konumlarda* ($i \in M$) minimize edilir:

<!--en:d0503cbc-->
`<mask>` için `MASK = len(data.vocab)` ($256$) belirteç kimliğini ayırarak :numref:`sec_gpt` ile bire bir aynı WikiText-103 bayt akışı üzerinde 4 bloklu bayt düzeyinde bir `MaskedLM` ($d = 128, H = 4, L = 4$) eğitiyoruz:

<!--en:d6e9ceb4-->
### Mevcut Bağlama Göre Kayıp

<!--en:df35f2b8-->
:numref:`subsec_gpt-rnn-baseline` içinde nedensel bir dil modelinin konuma göre doğrulama kaybı soldan ($t = 0$, tek baytlık bağlam) sağa ($t = T - 1$, tam ön ek bağlamı) doğru monoton biçimde azalmıştı. Peki her $t \in \{0, \dots, n-1\}$ pencere konumunda yeniden oluşturma kaybını değerlendirdiğimizde çift yönlü bir `MaskedLM` için `loss_by_position` nasıl görünür?

<!--en:45be31d4-->
Çift yönlü kodlayıcı simetrik bir **küvet (U biçimli) eğri** çizer: her iç konum hem sol hem sağ bağlamdan yararlanır (yaklaşık 1.5–1.6 nat/bayt) ve kayıp yalnızca bağlamın bir tarafının pencere sınırıyla kesildiği iki pencere kenarında ($t \approx 0$ ve $t \approx n-1$, yaklaşık 2.4 nat/bayt) yükselir. `model` nesnesini maskelenmiş bir cümle üzerinde değerlendirmek, sağ bağlamın eksik iç baytlardaki belirsizliği nasıl giderdiğini gösterir:

<!--en:6be38e71-->
## Kodlayıcı-Kod Çözücüde Çapraz Dikkat

<!--en:dcb7753f-->
### Bilinen Hizalamalı Diziden Diziye Görev

<!--en:2fed3239-->
Bir **kodlayıcı-kod çözücüyü** (:numref:`fig_three-wirings`, sağ) temiz bir diziden diziye hizalama problemi üzerinde incelemek için $V = 16$ harflik (`a`–`p`) bir alfabe ve $T = 12$ uzunluk üzerinde dizge ters çevirme göreviyle eğitim yapıyoruz: $\mathbf{x} = (x_1, \dots, x_T)$ kaynak dizgesi verildiğinde kod çözücü $\textrm{dec\_in} = (\texttt{<bos>}, x_T, x_{T-1}, \dots, x_2)$ girdisini alır ve ters çevrilmiş $\mathbf{y} = (x_T, x_{T-1}, \dots, x_1)$ dizgesini tahmin eder:

<!--en:f7ac59b4-->
### Kod Çözücü Bloğu ve `EncoderDecoder`

<!--en:d933bcc4-->
Bir `DecoderBlock`, nedensel özdikkat ile SwiGLU FFN arasına bir **çapraz dikkat** alt katmanı (`d2l.MultiHeadAttention`) yerleştirir. Çapraz dikkatte **sorgular kod çözücüden gelirken** ($\mathbf{Q} = \textrm{Norm}(\mathbf{Y})\mathbf{W}_q \in \mathbb{R}^{B \times T_{\textrm{dec}} \times d}$), **anahtarlar ve değerler kodlayıcının tepesinden gelir** ($\mathbf{K} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_k \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$, $\mathbf{V} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_v \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$). Kodlanmış $\mathbf{H}_{\textrm{enc}}$ kaynağının tamamı kod çözme başlamadan önce mevcut olduğundan çapraz dikkat **nedensel maske kullanmaz**:

<!--en:6f59ba51-->
`EncoderDecoder`, bir `TransformerEncoder` yapısını üst üste dizilmiş `DecoderBlock` katmanları ve doğrusal bir çıktı başıyla eşleştirir. `decode(dec_in, enc)` metodu önceden hesaplanmış `enc` kodlayıcı çıktısını alır; bu sayede otoregresif üretim sırasında `decode` hedef belirteçler boyunca adım adım ilerlerken kodlayıcı kaynak dizi üzerinde **yalnızca bir kez** çalışır:

<!--en:8c8eda23-->
### Eğitim ve Otoregresif Kod Çözme

<!--en:bc142ac2-->
`EncoderDecoder` modelini 128 dizgelik rastgele yığınlar üzerinde 300 adım eğitmek ve açgözlü otoregresif kod çözme (`reverse`) çalıştırmak neredeyse kusursuz tam dizge ters çevirme başarımı sağlar:

<!--en:baf87237-->
Çıkarım zamanında `reverse(model, src)` kaynak diziyi bir kez kodlar ve `<bos>` belirtecinden başlayarak her adımda açgözlü biçimde bir hedef belirtecin kodunu çözer; böylece ayrılmış $1{,}000$ rastgele dizge üzerinde neredeyse kusursuz tam dizge eşleşmesine ulaşır:

<!--en:46139c86-->
### Çapraz Dikkat Hizalamasını Okuma

<!--en:2d8e016e-->
Dizge ters çevirmede $t$ hedef adımı $T - 1 - t$ kaynak belirtecini çıktı olarak verir. Öyleyse çapraz dikkat ağırlık matrisinin $(t, T - 1 - t)$ ters köşegeni üzerinde yoğunlaşması şart mıdır? Bir kodlayıcı bloğu ve bir kod çözücü bloğuna sahip eğitilmiş `EncoderDecoder` modelimizi (kodlayıcı özdikkatiyle birlikte, `with`), kodlayıcısında hiç blok bulunmayıp yalnızca gömmeleri yer alan (kodlayıcı özdikkati olmadan, `without`; dolayısıyla $j$ kodlayıcı konumu yalnızca $j$ kaynak belirtecine ilişkin bilgi tutabilir) diğer her bakımdan özdeş bir modelle karşılaştıralım:

<!--en:194e930b-->
Hem kodlayıcı özdikkatli (`with`) hem de özdikkatsiz (`without`) modelin altı bağımsız tohumunu çalıştırıp her gruptan ters köşegenle en az hizalanan çapraz dikkat ısı haritasını çizmek, doğrudan konumsal aramayı çok katmanlı yönlendirmeyle karşı karşıya getirir:

<!--en:2537faaf-->
Kodlayıcıda özdikkat olmadığında (`without`), çapraz dikkat $T - 1 - t$ kaynak belirtecini getirmek için doğrudan $(t, T - 1 - t)$ ters köşegenine bakmak *zorundadır*. Kodlayıcı çift yönlü özdikkat içerdiğinde (`with`) ise çapraz dikkat $\mathbf{H}_{\textrm{enc}}$ temsilini okumadan önce kodlayıcı katmanları kaynak bilgiyi konumlar arasında şimdiden yönlendirebilir veya yeniden düzenleyebilir; bu durum, çok katmanlı bir ağdaki ham dikkat ağırlıklarının doğrudan belirteçten belirtece bir atıf haritasından ziyade katmanlar arası yönlendirmeyi yansıttığına dair klasik bir hatırlatmadır :cite:`Jain.Wallace.2019`.

<!--en:3877c146-->
## Bir Arayüz Olarak Çapraz Dikkat: Sabit Boyutlu Gizil Darboğazlar

<!--en:a503eba4-->
Çapraz dikkat yalnızca $\mathbf{Q} \in \mathbb{R}^{B \times M \times d}$ sorgularının ve $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{B \times N \times d}$ anahtar-değer çiftlerinin aynı $d$ öznitelik genişliğini paylaşmasını gerektirdiğinden, $M$ iç işleme uzunluğunu $N$ ham girdi uzunluğundan ayırabilir (:numref:`fig_latent-bottleneck`).

<!--en:ba788cf6-->
![$N$ girdi uzunluğu, $M$ öğrenilmiş gizil vektör, $d$ genişliği ve $L$ gizil blok içeren bir gizil darboğaz. Her gizil vektör tüm girdileri okur (taralı bant); bir gizil vektörün okuması tam olarak çizilmiştir. Tek bir çapraz dikkat okumasının karıştırma maliyeti $O(MNd)$, izleyen her gizil özdikkat katmanının karıştırma maliyeti ise $O(M^2d)$ olup yığın boyunca toplam $O(LM^2d)$ düzeyindedir. Bu terimler yığın boyutunu, baş sayısını ve genişliği sabit kabul eder; izdüşümleri ve FFN katmanlarını dışarıda bırakır.](../img/mdl-transformers-latent-bottleneck.svg)

<!--en:4a3c302e-->
**Perceiver** modelinde :cite:`Jaegle.Gimeno.Brock.ea.2021` (ve çok kipli görü-dil yeniden örnekleyicilerinde :cite:`alayrac2022flamingo`), $M \ll N$ adet öğrenilmiş gizil sorgu vektöründen oluşan bir $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ dizisi $N$ belirteçlik bir $\mathbf{X} \in \mathbb{R}^{B \times N \times d}$ girdisine $O(M N d)$ işlemle çapraz dikkat yöneltir; ardından $L$ özdikkat bloğu $M$ uzunluklu bu özlü gizil diziyi $O(L N^2 d)$ yerine $O(L M^2 d)$ işlemle işler:

<!--en:8f2fe29d-->
## Üç Bağlantı Düzeni Arasından Seçim Yapma

<!--en:6c2d164e-->
* **Yalnızca kodlayıcı (`is_causal=False`)**, tek bir geçişte her belirtece tam çift yönlü bağlam kazandırır; bu da onu yoğun metin gömmeleri, yeniden sıralama, belirteç sınıflandırma ve otoregresif olmayan görü omurgaları (:numref:`sec_vision-transformer`) için standart omurga haline getirir.

<!--en:0c7e1bbf-->
* **Yalnızca kod çözücü (`is_causal=True`)**, sonraki belirteç tahmini yoluyla dizi belirteçlerinin $100\%$ kadarı üzerinde eğitim yapar (MLM içindeki $15\%$ karşısında) ve istemler ile üretilen devam metinlerini tek bir birleşik parametre yığını ve KV önbelleği (:numref:`sec_kv-cache`) içinde işleyerek genel amaçlı dil modelleri için baskın mimari olur.

<!--en:b699e535-->
* **Kodlayıcı-kod çözücü (çapraz dikkatli)**, girdi ile çıktının farklı kiplere veya uzunluklara sahip olduğu durumlarda öne çıkar: örneğin Whisper modelinde :cite:`radford2023whisper` konuşma spektrogramlarından metne dönüşüm veya sabit boyutlu bir gizil çapraz dikkat arayüzü üzerinden sıkıştırılan yüksek çözünürlüklü görsel/algılayıcı dizileri (:numref:`fig_latent-bottleneck`).

<!--en:30ac03ff-->
## Özet

<!--en:aca49938-->
Aynı `TransformerBlock`, **çift yönlü bir kodlayıcı** (`is_causal=False`), **nedensel bir kod çözücü** (`is_causal=True`) veya **çapraz dikkatli bir kodlayıcı-kod çözücü** (:numref:`fig_three-wirings`) olarak bağlanabilir. Maskesiz özdikkat, sonraki belirteç tahmini altında her konumun kendi hedefini okumasına yol açtığından, çift yönlü kodlayıcılar pencere boyunca simetrik U biçimli bir `loss_by_position` eğrisi üreten **Maskeli Dil Modelleme (MLM)** (:eqref:`eq_mlm`) ile eğitilir. Bir **kodlayıcı-kod çözücü** yapısında her `DecoderBlock`, nedensel hedef özdikkati ile **çapraz dikkati** (kodlayıcı anahtar ve değerlerine dikkat yönelten kod çözücü sorguları) ve konumsal bir FFN katmanını art arda yerleştirir; böylece kod çözücü otoregresif olarak adım adım ilerlerken kodlayıcı kaynak üzerinde yalnızca bir kez çalışır. Daha genel olarak, $M \ll N$ adet öğrenilmiş sorgu vektörü kullanan çapraz dikkat (`PerceiverEncoder`), $N$ belirteçlik bir girdiyi $O(M N d + L M^2 d)$ zamanda $M$ belirteçlik bir gizil darboğaza sıkıştırır (:numref:`fig_latent-bottleneck`).

<!--en:2294243a-->
## Alıştırmalar

<!--en:2415ae1a-->
1. **BERT modelinin 80 / 10 / 10 maskeleme tarifi.** `mask_tokens`, seçilen her konumu (baytların $15\%$ kadarı) `<mask>` ile değiştirir. İnce ayar veya çıkarım zamanında `<mask>` hiç görünmediği için :citet:`Devlin.Chang.Lee.ea.2018`, seçilen belirteçleri zamanın $80\%$ kadarında `<mask>` ile, $10\%$ kadarında sözcük dağarcığından tekdüze rastgele seçilen bir belirteçle değiştirir ve $10\%$ kadarında özgün belirteci değiştirmeden bırakır. Bu 80 / 10 / 10 kuralını `mask_tokens` içinde gerçekleştirin; $10\%$ kısmını maskesiz ve $10\%$ kısmını rastgele tutmanın kodlayıcıyı neden `<mask>` belirteçlerinin yanı sıra *maskelenmemiş* belirteçlerde de doğru temsilleri korumaya zorladığını açıklayın.
   :exlabel:`ex_encdec-masking-recipe`

<!--en:bf5e822e-->
2. **Düzensiz uzunluklu diziden diziye yığınlarda dolgu maskeleri.** Bir yığın $(s_1, \dots, s_B) \le S$ uzunluklarında değişken uzunluklu kaynak dizgeler ve $(t_1, \dots, t_B) \le T_{\textrm{dec}}$ uzunluklarında hedef dizgeler içerdiğinde üç mantıksal maskeye ihtiyaç duyulur: (a) $(B, 1, S, S)$ boyutlu bir kodlayıcı dolgu maskesi, (b) $(B, 1, T_{\textrm{dec}}, T_{\textrm{dec}})$ boyutlu bir kod çözücü nedensel + dolgu maskesi ve (c) $(B, 1, T_{\textrm{dec}}, S)$ boyutlu dikdörtgen bir çapraz dikkat kaynak dolgu maskesi. Bu üç maskeyi kuran bir `make_seq2seq_masks(src_len, tgt_len, S, T_dec)` yardımcı fonksiyonu yazın ve `EncoderDecoder` içinde `src` dizisine dolgu belirteçleri eklemenin dolgulanmamış kod çözücü logitlerini değiştirmediğini doğrulayın.
   :exlabel:`ex_encdec-padding`

<!--en:546c2212-->
3. **MLM maskeleme oranı $p$ değerini değiştirme.** `MaskedLM` modelini $p \in \{0.05, 0.15, 0.30, 0.50\}$ maskeleme oranlarında 2000 adım eğitin ve dört modelin tamamını aynı $p = 0.15$ doğrulama kümesi `masked.val_dataloader()` üzerinde değerlendirin. $p$ oranı, yığın başına denetimli gradyan sinyali sayısı ile her maskenin çevresinde kalan bozulmamış bağlam miktarı arasında nasıl bir ödünleşim kurar?

<!--en:694750dc-->
4. **Nedensel ve çift yönlü modellerde ileri ve geri zaman yönü.** Nedensel bir dil modeli metni soldan sağa ($x_1 \to x_n$) işler. Nedensel modelin sağdan sola ($x_n \to x_1$) tahmin yapması için `WikiText103` içindeki her bayt penceresini ters çevirin, 1000 adım eğitin ve bayt başına ortalama doğrulama kaybı ile `loss_by_position` eğrisini soldan sağa nedensel model ve çift yönlü `MaskedLM` ile karşılaştırın. Toplam birleşik log-olabilirlik $\sum_{t=1}^n \log P(x_t \mid \textrm{past})$ kuramsal olarak neden zamanın ters çevrilmesine karşı değişmezdir ve çift yönlü model her iki tek taraflı yöne kıyasla üstünlüğünü nereden kazanır?
   :exlabel:`ex_encdec-times-arrow`

<!--en:3b90a346-->
5. **İçerik adresli ve konum adresli çapraz dikkat hizalaması.** Dizge ters çevirme deneyimizde rastgele bir dizgedeki her harf tekrar edebildiğinden, yinelenen harfleri ayırt etmek için konum bilgisi gereklidir. 12 uzunluklu her dizge 12 *farklı* harfin rastgele bir permütasyonu olacak biçimde `sample_batch` fonksiyonunu değiştirin ve kodlayıcının ileri geçişinden konum terimi kaldırılmış halde `EncoderDecoder` modelini eğitin. Konum gömmeleri olmayan 1 katmanlı bir kodlayıcı, 12 harfin tamamı birbirinden farklı olduğunda bile dizge ters çevirmede neden başarısız olurken, sıralama görevi (girdi harflerini `a..p` alfabetik sırasıyla çıktı olarak üretmek) hiçbir kodlayıcı konum gömmesi olmadan başarılı olur?
   :exlabel:`ex_encdec-depth-heads`

<!--en:a50359ab-->
6. **Diziden diziye ters çevirme için Perceiver IO.** Perceiver IO :cite:`Jaegle.Borgeaud.Alayrac.ea.2022`, bir `PerceiverEncoder` yapısını ($N$ belirteçlik girdiye dikkat yönelten $M$ öğrenilmiş gizil sorgu), $N_{\textrm{out}}$ adet hedef konum gömmesinin ($\mathbf{Q}_{\textrm{out}} \in \mathbb{R}^{N_{\textrm{out}} \times d}$) $M$ adet gizil vektöre ($\mathbf{Z}^{(L)} \in \mathbb{R}^{B \times M \times d}$) çapraz dikkat yönelttiği bir çapraz dikkat **kod çözücüsüyle** eşleştirir. 12 harflik bir dizgeyi $M \in \{2, 4, 8, 12\}$ gizil vektöre ($d = 128$) kodlayan ve ters çevrilmiş dizgenin kodunu tek bir paralel çapraz dikkat okuma geçişinde çözen bir `PerceiverAutoencoder` kurun. Ters çevirme doğruluğu $M$ darboğaz boyutuyla nasıl değişir?
   :exlabel:`ex_encdec-perceiver-reversal`

<!--en:34839f7f-->
[Tartışmalar](https://d2l.discourse.group/t/36777)

<!--en:6048b93f-->
Çift Yönlü Kodlayıcılar, Kodlayıcı-Kod Çözücüler ve Çapraz Dikkat<br>**üç blok bağlantısı · maskeli dil modelleme · diziden diziye çapraz dikkat · Perceiver gizil darboğazları**

<!--en:8cdd20b6-->
::: {.slide title="Tam Girdi Bilindiğinde Nedensel Maskeleme Neden Zarar Verir?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:4999b5af-->
- **Boşluk doldurmada belirsizlik giderme:** `Homarus gammarus, known as _he European lobster` dizgesinde `known as ` sol ön eki yüzlerce tamamlamaya izin verirken, `he European` sağ bağlamı eksik baytı tekil olarak `t` harfine sabitler ($96\text{--}97\%$ olasılık).

<!--en:37481860-->
- **İki taraflı bağlam kazancı:** WikiText-103 bayt pencerelerinde maskelenmiş bir baytı yeniden oluşturma kaybı, 1 taraflı pencere sınırındaki **$\sim 2.4\text{ nats}$** değerinden 2 taraflı iç bölgede **$\approx 1.55\text{ nats}$** değerine düşer.

<!--en:9dbc3829-->
::: {.slide title="Tek Transformer Bloğu, Üç Temel Bağlantı Düzeni"}

<!--en:161e9166-->
[Mimari Taksonomi]{.kicker}

<!--en:e2a20ee6-->
- **1. Yalnızca kodlayıcı (`is_causal=False`):** Tek bir çift yönlü geçişte tüm $L$ katman boyunca her belirteç her belirtece dikkat yöneltir (BERT, RoBERTa, ViT).

<!--en:38126379-->
- **2. Yalnızca kod çözücü (`is_causal=True`):** Her belirteç yalnızca $j \le i$ konumlarına dikkat yönelterek istem okumayı ve üretimi tek bir türdeş yığında yürütür (GPT, Llama 3, Qwen3).

<!--en:afac055b-->
- **3. Kodlayıcı-kod çözücü:** Çift yönlü bir kodlayıcı kaynağı $\mathbf{X}_{\text{src}} \to \mathbf{H}_{\text{enc}}$ biçiminde eşler ve nedensel bir kod çözücü **çapraz dikkat** ile $\mathbf{H}_{\text{enc}}$ çıktısını okurken $\mathbf{Y}_{\text{tgt}}$ hedefini üretir (2017 Transformer, T5, Whisper).

<!--en:e4c10e20-->
::: {.slide title="Çift Yönlü Kodlayıcı Nedensel Maskeyi Kaldırır" only="pytorch"}

<!--en:0cc5f3e5-->
[Kodlayıcı Gerçekleştirimi]{.kicker}

<!--en:5f2336b2-->
`d2l.TransformerBlock` içinden üçgensel maskeyi kaldırmak, nedensel bir yığını $(B, n)$ boyutlu belirteç kimliği yığınını $\mathbb{R}^{B \times n \times d}$ içindeki çift yönlü bağlamsal temsillere eşleyen `TransformerEncoder` modeline dönüştürür:

<!--en:97508c8c-->
Her $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ çıktı vektörü dizinin tamamını $i$ konumunun bakış açısından özetler; konumlar genelinde ortaklama yapmak (ortalama ortaklama veya indis 0'ı okumak) belge başına sabit genişlikli tek bir gömme üretir.

<!--en:0f63717e-->
::: {.slide title="Çift Yönlü Kodlayıcı Nedensel Maskeyi Kaldırır" only="jax"}

<!--en:0cc5f3e5-2-->
[Kodlayıcı Gerçekleştirimi]{.kicker}

<!--en:5f2336b2-2-->
`d2l.TransformerBlock` içinden üçgensel maskeyi kaldırmak, nedensel bir yığını $(B, n)$ boyutlu belirteç kimliği yığınını $\mathbb{R}^{B \times n \times d}$ içindeki çift yönlü bağlamsal temsillere eşleyen `TransformerEncoder` modeline dönüştürür:

<!--en:97508c8c-2-->
Her $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ çıktı vektörü dizinin tamamını $i$ konumunun bakış açısından özetler; konumlar genelinde ortaklama yapmak (ortalama ortaklama veya indis 0'ı okumak) belge başına sabit genişlikli tek bir gömme üretir.

<!--en:caa34b13-->
::: {.slide title="Tuzak: Kodlayıcılar Neden Sonraki Belirteç Kaybıyla Eğitilemez?"}

<!--en:121d0f94-->
[Bilgi Sızıntısı Tehlikesi]{.kicker}

<!--en:1c3bfe33-->
- **Katman 1 doğrudan sızıntı:** $t$ sorgusu doğrudan $t+1$ anahtarına dikkat yönelterek $\mathbf{e}_{x_{t+1}}$ hedef gömmesini $\mathbf{h}_t^{(1)}$ içine kopyalar.

<!--en:d918912f-->
- **Katman 2 çok sıçramalı sızıntı:** $(t, t+1)$ maskelense bile katman 2'deki $t$ sorgusu, katman 1'de $x_{t+1}$ belirtecini çoktan okumuş olan $t+2$ (veya $t-1$) konumuna dikkat yöneltir.

<!--en:ba91b82b-->
- **Kural:** Her $x_i$ ($i \in \mathcal{M}$) hedef belirteci daha katman 1 öncesinde girdide `<mask>` ile değiştirilmelidir.

<!--en:938f758a-->
::: {.slide title="Maskeli Dil Modelleme (MLM)"}

<!--en:270c247e-->
[Çift Yönlü Ön Eğitim]{.kicker}

<!--en:ad1ada60-->
**BERT** (Devlin vd., 2018) ile tanıtılan **Maskeli Dil Modelleme**, rastgele bir $\mathcal{M} \subset \{1, \dots, n\}$ konum alt kümesi örnekler ($p = 0.15$ olasılıkla), $\tilde{\mathbf{x}}$ içinde her $x_i$ ($i \in \mathcal{M}$) belirtecini özel bir `<mask>` belirteç kimliğiyle değiştirir ve çapraz entropiyi *yalnızca* maskelenmiş $\mathcal{M}$ alt kümesi üzerinde hesaplar:

<!--en:89fea7c4-->
- **Etiket maskeleme (`-100`):** Maskelenmemiş konumlar ($i \notin \mathcal{M}$, belirteçlerin $85\%$ kadarı) kayba önemsiz kopyalama terimleri eklemeden bağlama katkıda bulunmak üzere `-100` hedef etiketini alır.

<!--en:8d8f3462-->
- **Örneklem verimliliği ödünleşimi:** Nedensel bir GPT'de belirteçlerin $100\%$ oranında denetlenmesine karşılık her eğitim penceresi kendi belirteçlerinin yalnızca $15\%$ kadarını ($64$ baytın yaklaşık $10$ tanesini) denetler.

<!--en:ac3a6af9-->
::: {.slide title="Pencere Konumları Boyunca U Biçimli Kayıp Eğrisi"}

<!--en:68ad9631-->
[İki Taraflı Bağlamın Değeri]{.kicker}

<!--en:0eebc105-->
Eğitilmiş 4 bloklu bayt düzeyindeki `MaskedLM` modelimizi $t \in \{0, \dots, 63\}$ pencere konumları boyunca değerlendirmek, nedensel bir modelin monoton azalan eğrisiyle keskin bir karşıtlık oluşturur:

<!--en:0b203097-->
- **Simetrik küvet (U biçimli) profil:** İç konumlar ($t \in [16, 47]$) hem sol hem sağ bağlamdan yararlanarak **$\approx 1.55\text{ nats/byte}$** düzeyinde düz bir ortalama kayba ($\approx 53\%$ tam bayt doğruluğu) ulaşır.

<!--en:f174e77c-->
- **$t = 0$ ve $t = 63$ noktalarında kenar cezası:** Bağlamın bir tarafının kesildiği iki pencere sınırında kayıp **$2.36\text{--}2.44\text{ nats/byte}$** düzeyine sıçrar; bu da bağlamın ikinci tarafına sahip olmanın $\sim 0.85\text{-nat}$ avantajını nicelleştirir.

<!--en:3426b424-->
::: {.slide title="Sağ Bağlam Belirsiz Boşlukları Nasıl Çözer?"}

<!--en:4c18e4bc-->
[Nitel İnceleme]{.kicker}

<!--en:c0941cc5-->
- `'Homarus gammarus , known as the European lobster'` içindeki tekil baytları maskelemek, çift yönlü dikkatin sol ve sağ yazım kısıtlarını nasıl birleştirdiğini gösterir:

<!--en:44b657f1-->
- Konum 28'de (`known as _he European`) kodlayıcı `'t'` harfine $96\text{--}97\%$ olasılık atarken; konum 22'de (`kno_n as`) `'w'` harfine $47\text{--}66\%$ olasılık atar.

<!--en:2fbf75f5-->
::: {.slide title="Sağ Bağlam Belirsiz Boşlukları Nasıl Çözer? (Devamı)"}

<!--en:4c18e4bc-2-->
[Nitel İnceleme]{.kicker}

<!--en:e74d86d3-->
Yoklama işlemi her seferinde bir baytı maskeler ve kodlayıcının onun için ürettiği en yüksek olasılıklı üç tahmini yazdırır:

<!--en:d1b9c804-->
::: {.slide title="Diziden Diziye Hizalama: Dizge Ters Çevirme"}

<!--en:c119ee6c-->
[Kodlayıcı-Kod Çözücü Kıyaslaması]{.kicker}

<!--en:943ce95e-->
- **Öğretici zorlamalı kod çözücü girdisi (`dec_in`):** Başa `<bos>` (`id = 16`) ekler ve ters çevrilmiş hedefi bir yuva sağa kaydırır: `dec_in` $= (\texttt{<bos>}, x_T, \dots, x_2)$ dizisi `tgt` $= (x_T, \dots, x_1)$ dizisini tahmin eder.

<!--en:b08140a8-->
- **Gerçek referans değer hizalaması:** $t$ hedef konumunu üretmek için kod çözücünün $(t, T - 1 - t)$ **ters köşegeni** boyunca $T - 1 - t$ konumundaki kaynak belirteci (yani $x_{T - t}$ elemanını) getirmesi gerekir.

<!--en:a3291564-->
::: {.slide title="Diziden Diziye Hizalama: Dizge Ters Çevirme (Devamı)"}

<!--en:c119ee6c-2-->
[Kodlayıcı-Kod Çözücü Kıyaslaması]{.kicker}

<!--en:954cf6d9-->
Bir yığın örneklemek kaynağı, hedef olarak tersini ve kaydırılmış kod çözücü girdisini oluşturur:

<!--en:7733238a-->
::: {.slide title="Kod Çözücü Bloğu: Çapraz Dikkat Alt Katmanı Ekleme"}

<!--en:f48e9797-->
[Kod Çözücü Bloğu Anatomisi]{.kicker}

<!--en:3d11f1ea-->
- Her `DecoderBlock`, kodlanmış $\mathbf{H}_{\text{enc}} \in \mathbb{R}^{B \times T_{\text{src}} \times d}$ kaynağı verildiğinde $\mathbf{X} \in \mathbb{R}^{B \times T_{\text{dec}} \times d}$ hedef akışı üzerinde **üç** ön normalleştirmeli artık alt katman içerir:
  $$\mathbf{U} = \mathbf{X} + \mathrm{SelfAttn}_{\mathrm{causal}}(\mathrm{Norm}_1(\mathbf{X}))$$
  $$\mathbf{V} = \mathbf{U} + \mathrm{CrossAttn}(\mathrm{Norm}_2(\mathbf{U}), \mathbf{H}_{\mathrm{enc}}, \mathbf{H}_{\mathrm{enc}})$$
  $$\mathbf{Y} = \mathbf{V} + \mathrm{FFN}(\mathrm{Norm}_3(\mathbf{V}))$$

<!--en:d1eac44d-->
::: {.slide title="Kodda DecoderBlock Gerçekleştirimi" only="pytorch"}

<!--en:ce0f4436-->
[Gerçekleştirim]{.kicker}

<!--en:89cbcf40-->
`self_attention` katmanı hedef ön eki üzerinde nedensel bir maske uygularken, `cross_attention` katmanı kodlanmış `enc` kaynağının tamamına (yalnızca isteğe bağlı bir `cross_mask` kaynak dolgusu kullanarak) dikkat yöneltir:

<!--en:801e2e2d-->
Otoregresif çıkarım sırasında `enc = self.encoder(src)` ve çapraz dikkat anahtar-değer izdüşümleri yalnızca kaynak diziye bağlı olduğundan **istem başına bir kez** hesaplanıp önbelleğe alınabilir (`reverse` fonksiyonumuz sadelik adına bunları her adımda yeniden hesaplar; yalnızca kodlayıcı bir kez çalışır).

<!--en:cbcbbb49-->
::: {.slide title="Kodda DecoderBlock Gerçekleştirimi" only="jax"}

<!--en:ce0f4436-2-->
[Gerçekleştirim]{.kicker}

<!--en:89cbcf40-2-->
`self_attention` katmanı hedef ön eki üzerinde nedensel bir maske uygularken, `cross_attention` katmanı kodlanmış `enc` kaynağının tamamına (yalnızca isteğe bağlı bir `cross_mask` kaynak dolgusu kullanarak) dikkat yöneltir:

<!--en:801e2e2d-2-->
Otoregresif çıkarım sırasında `enc = self.encoder(src)` ve çapraz dikkat anahtar-değer izdüşümleri yalnızca kaynak diziye bağlı olduğundan **istem başına bir kez** hesaplanıp önbelleğe alınabilir (`reverse` fonksiyonumuz sadelik adına bunları her adımda yeniden hesaplar; yalnızca kodlayıcı bir kez çalışır).

<!--en:c4cc0fbc-->
::: {.slide title="Dizge Ters Çevirmede Eğitim ve Açgözlü Kod Çözme"}

<!--en:7c2cac5e-->
[Uçtan Uca Seq2Seq]{.kicker}

<!--en:01bb59df-->
1 bloklu bir `EncoderDecoder` modelini $128$ dizgelik yeni rastgele yığınlar üzerinde eğitmek, çapraz entropiyi $300$ adımda $\ln 16 \approx 2.77\text{ nats}$ düzeyinden $0.002\text{ nats}$ düzeyine indirerek daha önce görülmemiş $1{,}000$ test dizgesinde $100\%$ tam dizge eşleşmesi sağlar:

<!--en:0b5b3852-->
::: {.slide title="Üç Dikkat Katmanı Boyunca Maskeleri Birleştirme"}

<!--en:1c82926c-->
[Maskeleme Kuralları]{.kicker}

<!--en:ba807f98-->
- **1. Kodlayıcı özdikkati $(S \times S)$:** Kaynak dolgu maskesi ($j < s_b$).

<!--en:ca4a7f7f-->
- **2. Kod çözücü özdikkati $(T_{\text{dec}} \times T_{\text{dec}})$:** Nedensel alt üçgen $\land$ hedef dolgu maskesi.

<!--en:88ab4966-->
- **3. Çapraz dikkat $(T_{\text{dec}} \times S)$:** **Yalnızca** kaynak dolgu maskesi; $t = 0$ hedef belirtecinin $S - 1$ kaynak belirtecini hemen okuması gerektiğinden çapraz dikkate asla nedensel maske uygulamayın.

<!--en:47901212-->
::: {.slide title="Tuzak: Çapraz Dikkat Ağırlıkları Atıfı Gösterir mi?"}

<!--en:9b60c60d-->
[Yorumlanabilirlik Tuzağı]{.kicker}

<!--en:1168a659-->
- **Kodlayıcı özdikkati olmadan (`without`, sağ ısı haritası):** $j$ kodlayıcı yuvası yalnızca $x_j$ belirtecini tuttuğundan çapraz dikkat tam $(t, T-1-t)$ ters köşegenine zorlanır (satırların $100\%$ kadarı).

<!--en:8289abf2-->
- **Kodlayıcı özdikkatiyle (`with`, sol ısı haritası):** Her iki model de $99.9\text{--}100\%$ ters çevirme doğruluğuna ulaşır; ancak kodlayıcının özdikkat katmanı belirteçleri konumlar arasında şimdiden karıştırabildiği veya katlayabildiği için çapraz dikkat satırların yalnızca $15\%\text{--}17\%$ kadarında ters köşegenle hizalanır.

<!--en:8baa5017-->
::: {.slide title="Sabit Boyutlu Gizil Darboğaz Olarak Çapraz Dikkat"}

<!--en:05922e76-->
[Perceiver Mimarisi]{.kicker}

<!--en:44e68c32-->
- **Hesaplamayı $N$ girdi uzunluğundan ayırma:** `CrossAttn` katmanında çıktı dizisi uzunluğu **anahtar/değer sayısı $N$** değerine değil, **sorgu sayısı $M$** değerine eşittir.

<!--en:15e90338-->
- **Perceiver (Jaegle vd., 2021):** $N$ belirteçlik bir girdiye **$O(M N d)$** zamanda çapraz dikkat yöneltmek için $M \ll N$ adet öğrenilmiş $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ gizil sorgu vektörü kullanır, ardından kısa gizil dizi üzerinde **$O(L M^2 d)$** zamanda $L$ özdikkat bloğu çalıştırarak $O(L N^2 d)$ darboğazını ortadan kaldırır.

<!--en:ffd2b380-->
::: {.slide title="On Satırda PerceiverEncoder Gerçekleştirimi" only="pytorch"}

<!--en:cdeef85c-->
[Gizil Darboğaz Kodu]{.kicker}

<!--en:c99ec4e2-->
::: {.slide title="On Satırda PerceiverEncoder Gerçekleştirimi" only="jax"}

<!--en:cdeef85c-2-->
[Gizil Darboğaz Kodu]{.kicker}

<!--en:9290867c-->
::: {.slide title="Modern Sistemlerde Üç Bağlantı Düzeni Arasından Seçim Yapma"}

<!--en:79da16e4-->
[Mimari Karar Rehberi]{.kicker}

<!--en:1208c7fa-->
- **Yalnızca kodlayıcı:** Tek bir paralel geçişte tam 2 taraflı bağlam (gömmeler, yeniden sıralayıcılar, ViT).

<!--en:57efd542-->
- **Yalnızca kod çözücü:** Tek bir birleşik yığın ve KV önbelleğiyle geçiş başına belirteçlerin $100\%$ kadarını puanlar (genel LLM'ler, kod, sohbet).

<!--en:7a411dc2-->
- **Kodlayıcı-kod çözücü:** Uzun bir kaynak sinyali bir kez kodlar ve çapraz dikkat aracılığıyla özlü hedeflerin kodunu çözer (Whisper konuşmadan metne, Perceiver yeniden örnekleyicileri).

<!--en:089fe715-->
::: {.slide title="Kavram Kontrolü: Maskeleme, Karmaşıklık ve Bağlantı Seçimi"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:6d48d68f-->
Şu üç mimari soruyu yanıtlayın:

<!--en:64f43024-->
1. **Perceiver puan sayısı:** Bir ses veya görüntü dizisinin $N = 8{,}192$ belirteci olduğunu ve bir `PerceiverEncoder` modelinin $M = 64$ öğrenilmiş gizil vektör ile $L = 6$ gizil özdikkat bloğu kullandığını varsayın. Perceiver içindeki baş başına dikkat puanı çifti sayısını 6 katmanlı tam özdikkatli bir kodlayıcıyla karşılaştırın.

<!--en:2c2052fc-->
2. **Çapraz dikkat önbelleklemesi:** $T_{\text{src}} = 1{,}000$ uzunluklu kodlanmış bir kaynaktan $T_{\text{dec}} = 100$ hedef belirtecin otoregresif kod çözümü sırasında $\mathbf{H}_{\text{enc}}\mathbf{W}_k, \mathbf{H}_{\text{enc}}\mathbf{W}_v$ çapraz dikkat anahtar ve değer izdüşümleri kaç kez hesaplanır?

<!--en:8ef5f784-->
3. **Mimari seçimi:** En yakın komşu araması için $50\text{ million}$ ürün açıklamasını $768$ boyutlu vektörlere gömmeniz gerekiyor. Hangi bağlantı düzenini seçersiniz ve neden?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:2fc3049d-->
1. **Tam kodlayıcı:** Baş başına $6 \times 8192^2 \approx \mathbf{4.03 \times 10^8}$ puan çifti. **Perceiver:** Baş başına $64 \times 8192 + 6 \times 64^2 = 524{,}288 + 24{,}576 \approx \mathbf{5.49 \times 10^5}$ puan çifti (**$734\times$ daha az**).

<!--en:8dadebd0-->
2. Kodlayıcı biter bitmez önbelleğe alınırsa **bir kez**; çünkü hedef belirteçler üretilirken $\mathbf{H}_{\text{enc}}$ hiç değişmez (`reverse` fonksiyonumuz gibi saf bir döngü bunları her adımda yeniden hesaplar).

<!--en:cad42121-->
3. **Yalnızca kodlayıcı:** Her belirteç tam çift yönlü bağlamdan yararlanır ve her açıklama hiçbir otoregresif kod çözme döngüsü olmaksızın tek bir paralel ileri geçişte gömülür.

<!--en:80e112eb-->
::: {.slide title="Özet: Kodlayıcılar, Kod Çözücüler ve Çapraz Dikkat"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:d63ef6ea-->
- **Çift yönlü kodlayıcı + MLM:** Maskesiz özdikkat tam sol ve sağ bağlamı okur; belirteçlerin $15\%$ kadarını `<mask>` ile değiştirmek hedef sızıntısını önler.

<!--en:5ec3ebfa-->
- **Çapraz dikkat:** Ayrı kaynak ve hedef yığınları arasında köprü kurar ($\mathbf{Q}$ hedeften, $\mathbf{K}, \mathbf{V}$ ise $\mathbf{H}_{\text{enc}}$ çıktısından gelir).

<!--en:7a591657-->
- **Perceiver gizil darboğazı:** $M \ll N$ adet öğrenilmiş sorgu, dikkat maliyetini $O(L N^2 d)$ düzeyinden $O(M N d + L M^2 d)$ düzeyine indirir.
