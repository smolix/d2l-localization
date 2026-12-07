<!--en:eff35701-->
# Dikkat Puanlaması ve Maskeleme

<!--en:79bcc1ee-->
:numref:`sec_attention-pooling` içinde dikkat ağırlıkları, girdi uzayındaki Öklid uzaklığı üzerinde tanımlı sabit bir Gauss çekirdeğiyle belirlenmişti. Oysa bir dizi modelinde benzerliğin öğrenilmesi gerekir: öznesini arayan bir yüklem, en yakın ham gömmeye değil, o sözdizimsel rolü üstlenen sözcüğe ihtiyaç duyar. Yumuşak tablo aramasını eğitilebilir bir ağ katmanına dönüştürmek iki soruyu gündeme getirir: katman hangi $a(\mathbf{q}, \mathbf{k})$ puanlama fonksiyonunu hesaplamalıdır ve hangi sorgu–anahtar çiftleri aramanın dışında tutulmalıdır?

<!--en:765f696d-->
$n = 1{,}024$ belirteç okuyan tek bir dikkat başı dizi başına $n^2 = 1{,}048{,}576$ sorgu–anahtar çiftini değerlendirdiğinden, puan hesabı ucuz olmalı ve matris çarpımı donanımına doğrudan eşlenmelidir. Ayrıca değişken uzunluklu bir mini yığındaki dolgu belirteçleri veya otoregresif bir dil modelindeki gelecek belirteçler gibi geçersiz çiftler normalleştirme öncesinde sıfırlanmalıdır.

<!--en:360b0c97-->
Bu bölüm *ölçeklendirilmiş nokta çarpımı dikkatini* ($\mathbf{q}^\top\mathbf{k}/\sqrt{d}$) türetir, $1/\sqrt{d}$ çarpanının ilkleme aşamasında softmax doygunluğunu nasıl önlediğini açıklar, boole maskelemeyi ve maske bileşimini gerçekleştirir ve öğrenilen dikkatin yalnızca çıktı gözetiminden dizi hizalamalarını nasıl kurtardığını gösterir.

<!--en:cc1a6ca7-->
## Nokta Çarpımı Dikkati

<!--en:e084fc70-->
:numref:`sec_attention-pooling` içindeki birim bant genişlikli Gauss çekirdeğinin negatif karesel uzaklığını açtığımızda bir iç çarpım ile iki karesel norm ortaya çıkar:

<!--en:2d46eee9-->
$-\tfrac{1}{2}\|\mathbf{q}\|^2$ terimi tüm $i$ anahtarları boyunca sabit kaldığından softmax normalleştirmesi bu terimi sadeleştirir. Tüm anahtarlar eşit norma sahipse $-\tfrac{1}{2}\|\mathbf{k}_i\|^2$ terimi de sadeleşir. Anahtar normları değiştiğinde bile her iki norm terimini atmak $\mathbf{q}^\top
\mathbf{k}_i$ *nokta çarpımı puanını* verir. Büyük $\|\mathbf{k}_i\|$ değerlerini cezalandıran Gauss çekirdeğinin aksine nokta çarpımı, bir anahtarın normunun çarpımsal bir önsel olarak davranmasına izin verir: daha uzun bir anahtar, kendisiyle hizalanan her sorgudan daha yüksek ağırlık çeker (Alıştırma :exref:`ex_queries-keys-values-average-two-values`c).

<!--en:eedb06e3-->
İlk sinirsel makine çevirisi modelleri bunun yerine *toplamsal dikkat* olarak bilinen tek gizli katmanlı bir MLP kullanıyordu :cite:`Bahdanau.Cho.Bengio.2014`:

<!--en:8f9827da-->
burada $\mathbf{W}_q \in \mathbb{R}^{r \times d_q}$ ile $\mathbf{W}_k \in \mathbb{R}^{r \times d_k}$ öğrenilen matrisler ve $\mathbf{w}_v \in \mathbb{R}^{r}$ ağırlık vektörüdür. Toplamsal ve nokta çarpımı puanlaması benzer asimptotik işlem sayılarına sahip olsa da ($n$ sorgu ve $m$ anahtar için $O(nmr)$ ile $O(nmd)$), toplamsal dikkat $n \times m
\times r$ boyutlu bir gizli aktivasyon tensörünü bellekte açıkça oluşturup eleman bazında $\tanh$ uygulamak zorundadır. Nokta çarpımı dikkati ise tüm $n \times m$ puanı tek bir $\mathbf{Q}\mathbf{K}^\top$ matris çarpımıyla hesaplar. Çift doğrusal bir puan bir MLP'den daha az geneldir ancak sorgular ve anahtarlar zaten $(\mathbf{W}_q \mathbf{q})^\top (\mathbf{W}_k \mathbf{k})$ biçiminde öğrenilen izdüşümlerle üretildiğinde bu kaybın pratikte hiçbir önemi kalmaz (ayrıca bkz. Alıştırma :exref:`ex_attention-scoring-additive-near-zero`).

<!--en:71931340-->
Geriye kritik bir ölçekleme çarpanı kalır. $\mathbf{q},
\mathbf{k} \in \mathbb{R}^d$ vektörlerinin koordinatlarının ortalaması $0$ ve varyansı $1$ olan bağımsız rastgele değişkenler olduğunu varsayalım. Bu durumda her bir $q_j k_j$ teriminin ortalaması $0$ ve varyansı $1$ olur; dolayısıyla $\mathbf{q}^\top \mathbf{k}$ toplamının ortalaması $0$ ve varyansı $d$ olur ($d = 64$ için standart sapma $8$). Büyük $d$ değerlerinde yüksek nokta çarpımlarının softmax fonksiyonunu kaybolan gradyan bölgelerine itmesini önlemek amacıyla :citet:`Vaswani.Shazeer.Parmar.ea.2017` birim varyansı geri kazandırmak üzere ifadeyi $\sqrt{d}$ değerine bölerek *ölçeklendirilmiş nokta çarpımı* puanını elde eder:

<!--en:f42d7a71-->
Burada $1/\sqrt{d}$ çarpanı, :numref:`sec_attention-pooling` içindeki $1/\sigma^2$ ters sıcaklığının rolünü üstlenir ve $d$ vektör genişliğine göre otomatik olarak ayarlanır. Ardından softmax normalleştirmesi şu dikkat ağırlıklarını verir:

<!--en:1adb1c4c-->
ve çıktı $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\, \mathbf{v}_i$ olarak elde edilir.

<!--en:7bf4dd3f-->
### Çözümlü Örnek

<!--en:5b1b13f5-->
İki sorgu ve üç anahtar–değer çiftiyle $d = 4$ (dolayısıyla $1/\sqrt{d} = 1/2$) olsun:

<!--en:f0c0bafc-->
1. *Puanlar:* $\mathbf{q}_1$ sorgusunun üç anahtarla ham nokta çarpımları $(4, 0, 0)$ ve $\mathbf{q}_2$ sorgusununkiler $(0, 2, 2)$ olur.

<!--en:505fc8f6-->
2. *Ölçekleme:* $\sqrt{4} = 2$ değerine bölmek $(2, 0, 0)$ ve $(0, 1, 1)$ sonuçlarını verir.

<!--en:fdae2e2b-->
3. *Softmax:* $\mathbf{q}_1$ sorgusu $\big(e^2/(e^2 + 2),\, 1/(e^2 + 2),\, 1/(e^2 + 2)\big) \approx
   (0.787, 0.107, 0.107)$ ağırlıklarını atarken $\mathbf{q}_2$ sorgusu $\big(1/(1 + 2e),\, e/(1 + 2e),\, e/(1 + 2e)\big) \approx
   (0.155, 0.422, 0.422)$ ağırlıklarını atar.

<!--en:3b6ef542-->
4. *Ağırlıklı toplam:* $\mathbf{o}_1 = 0.787\,\mathbf{v}_1 + 0.107\,\mathbf{v}_2
   + 0.107\,\mathbf{v}_3 \approx (0.893, 0.213)$ ve $\mathbf{o}_2 \approx
   (0.578, 0.845)$ bulunur.

<!--en:916f53f1-->
Dik bir anahtar bile sıfırdan farklı bir softmax ağırlığı alır ($0.107$) ve bir sorgunun etkin koordinatlarında berabere kalan anahtarlar ($\mathbf{q}_2$ altında $\mathbf{k}_2$ ve $\mathbf{k}_3$) kalan ağırlığı eşit paylaşır. $1/2$ ölçekleme çarpanını atlamak, $\mathbf{q}_1$ sorgusunun $\mathbf{k}_1$ üzerindeki ağırlığını $0.787$ değerinden $e^4/(e^4 + 2) \approx 0.96$ değerine keskinleştirirdi.

<!--en:7502f5a3-->
### Puan Varyansı ve $1/\sqrt{d}$ Çarpanı

<!--en:31410242-->
Bir puan diğer tüm puanları açık farkla aştığında $\boldsymbol{\alpha}$ ağırlık vektörü bir one-hot vektöre yaklaşır ve softmax *doygunluğa ulaşır*. $\boldsymbol{\alpha} = \mathrm{softmax}(\mathbf{a})$ dönüşümünün Jacobi matrisi,

<!--en:0e391e57-->
$\boldsymbol{\alpha}$ vektörü one-hot biçimine yaklaştıkça sıfır matrisine yakınsar (Alıştırma :exref:`ex_attention-scoring-softmax-jacobian`). Doygunluğa ulaşmış bir satırda puanlara göre geriye yayılan gradyanlar sönümlenir ve seçilmeyen anahtarların eğitim sırasında ağırlık kazanması zorlaşır.

<!--en:347a7a9e-->
Bu etkiyi $d \in
\{4, \ldots, 512\}$ boyutları boyunca rastgele standart normal sorgular üzerinde (her biri $64$ rastgele anahtara dikkat yönelten $2{,}048$ sorgu) ölçeksiz puanları $1/\sqrt{d}$ ile ölçeklenmiş puanlarla karşılaştırarak ölçebiliriz. $64$ anahtar üzerindeki düzgün ağırlıkların entropisi $\log 64 \approx
4.16$ nat iken bir one-hot dağılımın entropisi $0$ değerindedir.

<!--en:8c243bad-->
Baş genişliği $d$ değerini logaritmik eksende $4$ ile $512$ arasında taradığımızda, ölçeksiz nokta çarpımı dikkatinin $d$ büyüdükçe hızlı bir entropi çöküşü yaşadığı, $1/\sqrt{d}$ ile ölçeklemenin ise dikkat entropisini tüm genişliklerde sabit tuttuğu görülür:

<!--en:3ca69b1c-->
Aşağıdaki tablo beş farklı genişlikte entropiyi, ortalama en yüksek ağırlığı ve softmax Jacobi matrisinin ortalama Frobenius normunu raporlar.

<!--en:72db801b-->
$1/\sqrt{d}$ ölçeklemesiyle entropi tüm genişliklerde $\log 64 - \tfrac{1}{2}
\approx 3.66$ nat civarında kalır (Alıştırma :exref:`ex_attention-scoring-entropy-of-random-scores`); en yüksek ağırlık $\approx 0.11$ ve Jacobi normu $\approx 0.18$ düzeyindedir. Ölçekleme olmadığında puanların standart sapması $\sqrt{d}$ ile büyür: $d = 512$ değerine gelindiğinde entropi $\approx 0.2$ nat düzeyine çöker, en yüksek puanlı anahtar rastgele ilklemede ağırlığın $90\%$ değerinden fazlasını tek başına alır ve Jacobi normu yarıya düşer. $1/\sqrt{d}$ ile ölçekleme, başlangıçtaki softmax keskinliğini baş genişliğinden ayırırken öğrenilen izdüşümleri eğitim sırasında ağırlıkları keskinleştirmekte serbest bırakır (sorgular ve anahtarlar hizalandığında nokta çarpımları $O(d)$ mertebesinde büyür; bu durum maksimal güncelleme parametreleştirmesindeki $1/d$ ölçeklemesini motive eder, bkz. :numref:`sec_scaling`). Yakın dönemli pek çok model sıcaklığı izdüşümlere hiç bırakmaz: sorguları ve anahtarları birim uzunluğa normalleştirip puan ölçeğini ayrı bir parametre olarak öğrenir; *QK-norm* adı verilen bu tasarımla :numref:`sec_transformer-block` içinde karşılaşacağız.

<!--en:a2344bb8-->
Ölçekleme, keskinliği $d$ genişliğine karşı sabitler ancak $m$ anahtar sayısına karşı sabitlemez. Birim varyanslı puanlarla entropi yaklaşık $\log m -
\tfrac{1}{2}$ olduğundan ağırlıklar yaklaşık $0.6\,m$ anahtara, yani bağlam ne kadar uzun olursa olsun sabit bir kesrine yayılır. Bir tablo araması da aynı biçimde seyrelir. Eşleşen anahtar diğer $m - 1$ anahtarın her birinin $g$ puan farkıyla önünde yer alıyorsa $1/(1 + (m-1)e^{-g})$ ağırlığını alır. $g = 9$ büyüklüğünde bir fark $1{,}000$ anahtar arasında yaklaşık $0.9$ ağırlık verirken $100{,}000$ anahtar arasında $0.1$ değerinin altına düşer. Keskin kalabilmek için puan farkının $\log m$ gibi büyümesi gerekir. Bu nedenle belirli bir bağlam uzunluğunda eğitilmiş bir model daha uzun bir bağlamda daha dağınık dikkat gösterir; bazı modellerin puan ölçeğini bağlam uzunluğuyla birlikte artırmasının nedeni budur (:numref:`sec_attention-further-reading`).

<!--en:c4d98b0a-->
## Maskeleme

<!--en:919f31c0-->
İki standart koşul belirli sorgu–anahtar çiftlerini dikkatin dışında bırakır:

<!--en:41702b19-->
1. **Dolgu:** Farklı uzunluklardaki diziler bir mini yığın oluşturmak üzere `<blank>` belirteçleriyle doldurulduğunda hiçbir sorgu dolgu konumlarına dikkat yöneltmemelidir.

<!--en:1ba4e8fa-->
2. **Nedensellik:** Otoregresif dil modellemesinde $t$ konumundaki sorgu yalnızca $j \le t$ konumlarındaki anahtarlara dikkat yöneltebilir.

<!--en:9e038af0-->
Her iki kısıt da $i$ sorgusunun $j$ anahtarına dikkat yöneltmesine izin verilen yerlerde `True` değerini alan bir boole *maske* tensörüyle temsil edilir.

<!--en:f30dd2a1-->
### Maskeli Softmax İşlemi

<!--en:f87fde03-->
Yoğun tensör şekillerini korumak amacıyla *maskeli softmax*, `softmax` çağrısından önce dışlanan puanları (`~mask`) büyük negatif bir sayıyla değiştirir. Dolgu değerinin seçimi kayan nokta biçimleri genelinde özen gerektirir:

<!--en:441091d6-->
* $-10^6$ gibi sabit kodlanmış bir sayı, en büyük sonlu büyüklüğü $65{,}504$ olan float16 biçiminde taşmaya neden olur.

<!--en:dad43285-->
* Doğrudan $-\infty$ kullanmak bir sorgu satırının tamamı maskelendiğinde `NaN` üretir; çünkü sayısal olarak kararlı softmax satır maksimumu olan $-\infty$ değerini çıkararak $-\infty - (-\infty) = \mathrm{NaN}$ ifadesini oluşturur.

<!--en:d0d9c4e6-->
* Tensör veri tipinin en küçük *sonlu* negatif değerini (`finfo(dtype).min`) kullanmak, dışlanan üstel terimleri float16, bfloat16 ve float32 biçimlerinde `NaN` üretmeden tam sıfıra indirir. Tüm anahtarların maskelendiği her sorgu satırında (`~mask.any(-1)`) `masked_softmax` fonksiyonu ortaya çıkan ağırlıkları açıkça sıfırlar.

<!--en:4991cabf-->
`mask` tensörünün yalnızca `X` üzerine yayınlanması yeterli olduğundan bir dizideki tüm sorgular arasında paylaşılan bir dolgu maskesi `(batch, 1, keys)` şekliyle saklanabilir.

<!--en:774c6325-->
Geçerli uzunlukları $2$ ve $3$ olan $4$ uzunluğundaki sıfır puanlı iki diziden oluşan bir yığın üzerinde `masked_softmax` fonksiyonu ağırlığı her satırın geçerli ön ekine düzgün biçimde dağıtır:

<!--en:7e834401-->
### Nedensel Maskeleme

<!--en:a39c5cd9-->
Nedensel bir maske, $i$ sorgusunun $j$ anahtarına yalnızca $j \le i$ olduğunda dikkat yöneltmesine izin vererek $n^2$ çiftin $n(n-1)/2$ kadarını ($n = 1{,}024$ için $523{,}776$ çift) dışlayan alt üçgensel bir matris oluşturur. `num_queries < num_keys` olduğunda (önbellekli üretim sırasında olduğu gibi) `causal_mask` fonksiyonu sorguları dizinin son konumlarıyla hizalar.

<!--en:d6d880d9-->
### Maskelerin Bileşimi

<!--en:bec7b2ad-->
Birden fazla kısıt aynı anda geçerli olduğunda bir çift yalnızca her kısıt izin veriyorsa geçerlidir; bu nedenle boole maskeleri yayınlama altında mantıksal VE (`&`) işlemiyle birleştirilir (:numref:`fig_mask-algebra`).

<!--en:cc20a6ce-->
![Maskeler mantıksal VE ile birleşir. Geçerli uzunluğu 3 olan 6 uzunluğundaki bir dizi için dolgu maskesi tek bir anahtar satırı saklar ve yayınlama bunu her sorgu için soluk biçimde tekrarlar; nedensel maske bir alt üçgendir; bunların VE bileşimi bir çifte yalnızca her ikisi de izin verdiğinde izin verir. Satırlar sorguları, sütunlar anahtarları ve dolu hücreler izin verilen çiftleri gösterir.](../img/mdl-attention-mask-algebra.svg)

<!--en:2eb80812-->
Eşit puanlar üzerinde bir dolgu maskesini (geçerli uzunluklar $6$ ve $3$) bir nedensel maskeyle birleştirmek, ilk dizi için tam bir nedensel üçgen üretirken ikinci dizinin tüm satırlarını $3$ numaralı anahtarda keser:

<!--en:ae1132a4-->
Daha kısa olan dizide $4$ ile $6$ arasındaki sorguların kendisi dolgudur; buna rağmen her birinin hâlâ geçerli anahtarları vardır çünkü nedensel üçgen her zaman $1$ numaralı anahtara kadar geriye uzanır. Bu durum mantıksal VE işleminin değil şeklin bir özelliğidir. Dolgu maskesini her sorgunun yalnızca en son birkaç anahtarını görmesine izin veren bir *kayan pencere* ile birleştirmiş olsaydık, penceresi tamamen dolgu bölgesinin içinde kalan bir sorgunun hiçbir geçerli anahtarı kalmazdı. Tek başına zararsız olan maskeler birlikte kullanıldığında bir satırı tamamen boş bırakabilir; `masked_softmax` fonksiyonunun sıfırladığı durum tam olarak budur.

<!--en:8ad5fdf3-->
Aynı boole cebiri, dolgu ek yükünden kaçınmak amacıyla birden fazla kısa belgenin tek bir satırda bitiştirildiği *paketlenmiş dizileri* de yönetir. Aynı belge göstergesi olan `doc[:, None] == doc[None, :]` ifadesini `causal_mask` ile mantıksal VE işlemine sokmak blok köşegen bir nedensel maske üretir:

<!--en:03ac08ca-->
## Mini Yığın İçin Dikkat

<!--en:041d0186-->
$n$ sorguyu $\mathbf{Q} \in \mathbb{R}^{n \times d}$, $m$ anahtarı $\mathbf{K} \in \mathbb{R}^{m \times d}$ ve $m$ değeri $\mathbf{V} \in \mathbb{R}^{m \times d_v}$ içinde üst üste dizmek, ölçeklendirilmiş nokta çarpımı dikkatini iki matris çarpımı ve satır bazında bir softmax işlemi olarak ifade eder (:numref:`fig_attention-shapes`):

<!--en:6e5479e4-->
![Ölçeklendirilmiş nokta çarpımı dikkatinde tensör şekilleri. $\mathbf{Q}\mathbf{K}^\top/\sqrt{d}$ tüm $n \times m$ sorgu–anahtar çiftinin puanlarını tutar; maskeleme ve her satır üzerindeki softmax işlemi bunları $\mathbf{A}$ ağırlıklarına dönüştürür (burada üst üçgeni boş bırakan nedensel bir maske kullanılmıştır); $\mathbf{V}$ ile çarpmak sorgu başına değerlerin bir ağırlıklı toplamını verir.](../img/mdl-attention-shapes.svg)

<!--en:c9b7dd2c-->
Başta yığın (ve dikkat başı) eksenleri bulunan yığınlanmış girdilerde `@` yığınlanmış matris çarpımı son iki boyut üzerinde çalışır ve baştaki eksenleri otomatik olarak yayınlar. Küçük GPT-2 modelinin tek bir başı için ($n = m = 1{,}024$, $d = d_v =
64$) puan matrisi $1{,}048{,}576$ kayan noktalı sayı (fp32 biçiminde 4 MiB) tutar ve iki çarpım $4n^2 d \approx 0.27$ GFLOPs gerektirir; her iki büyüklük de $n$ cinsinden kareseldir.

<!--en:e41b5f81-->
### DotProductAttention Sınıfı

<!--en:639f1439-->
`DotProductAttention` sınıfı, isteğe bağlı maskeleme ve dikkat ağırlığı seyreltmesiyle (varsayılan $0.0$) :eqref:`eq_softmax_QK_V` bağıntısını gerçekleştirir ve incelenebilmesi için en son dikkat ağırlıklarını `attention_weights` özniteliğinde saklar.

<!--en:e3a903ad-->
:numref:`subsec_attention-worked-example` içindeki vektörler üzerinde `DotProductAttention` sınıfını çalıştırmak elle yaptığımız hesabı bire bir yeniden üretir:

<!--en:375cc14a-->
### İki Sözcüğün Harflerini Eşleştirme

<!--en:2cc0b42d-->
İzdüşümsüz içerik eşleştirmenin neleri ayırt edip neleri ayırt edemediğini görmek için `"attention"` ve `"translation"` sözcüklerindeki her farklı harfe rastgele bir standart normal $\mathbf{e} \in \mathbb{R}^{32}$ gömmesi atayalım ve `"attention"` harflerinin `"translation"` harflerini sorgulamasına izin verelim. Aynı harflerin beklenen ölçekli puanı $\mathbb{E}[\|\mathbf{e}\|^2]/\sqrt{32} = \sqrt{32}
\approx 5.7$ iken farklı harflerin beklenen puanı $0$ ve varyansı birimdir.

<!--en:a795a189-->
Üç davranış öne çıkar:

<!--en:01396aaa-->
1. Tekil eşleşmeler (`i`, `o`) neredeyse tüm ağırlığı kendi eşleri üzerinde toplar.

<!--en:0eab7449-->
2. Tekrarlanan eşleşmeler (`a`, `t`, `n`), yalnızca içerik taşıyan anahtarların konumsal kimliği bulunmadığından ağırlıklarını harfin `"translation"` içindeki her görünümü arasında eşit böler.

<!--en:4c759120-->
3. Eşleşmeyen sorgular (`e`), ilgili hiçbir anahtar bulunmadığında bile softmax ağırlıklarının toplamı bir olmak zorunda olduğundan olasılık kütlelerini rastgele anahtarlara yayar (eğitilmiş dil modellerinde başlangıç belirteci bu tür kullanılmayan kütleyi çoğu zaman bir *dikkat yutağı* olarak soğurur, :cite:`Xiao.Tian.Chen.ea.2024`).

<!--en:63642c6b-->
## Öğrenilen Hizalama Olarak Dikkat

<!--en:c9e9ee37-->
Öğrenilen dikkat, diziden diziye RNN'lerin sabit vektör darboğazını gidermek üzere sinirsel makine çevirisinde ortaya çıkmıştır :cite:`Bahdanau.Cho.Bengio.2014` (:numref:`sec_seq2seq`). Her kod çözme adımında kod çözücü tüm kodlayıcı durumlarını sorgulamış ve öğrenilen dikkat ağırlıkları kaynak ile hedef diller arasındaki sözcük hizalamalarını kendiliğinden geri kazanmıştır: sözcük sırasının değiştiği yerlerde köşegen dışı kesişmeler içeren monoton bir köşegen (örneğin İngilizce *"black cat"* ile Fransızca *"chat noir"*).

<!--en:3c0d6ec8-->
Hizalamanın ortaya çıkışını yalın bir `ToyAligner` modelinde gözlemleyebiliriz. Kaynak diziler $16$ boyutlu bir sözcük dağarcığından çekilen $8$ belirteçten oluşur ve hedef dizi $3$ ile $4$ konumlarının yerini değiştiren sabit bir $\pi$ permütasyonu uygular. Her $j$ çıktı konumunun öğrenilen bir sorgu vektörü vardır; her kaynak anahtar bitiştirilmiş one-hot belirteç ile one-hot kaynak konumunun doğrusal bir izdüşümüdür ve değerler one-hot kaynak belirteçleridir.

<!--en:6c8b229e-->
`ToyAligner` modelini permütasyon uygulanmış hedef belirteçlerin negatif log-olabilirliğini en aza indirerek Adam ile 100 adım boyunca eğitiyoruz.

<!--en:16659da1-->
$1{,}000$ test dizisi üzerinde eğitilmemiş bir modeli üç bağımsız eğitim koşusuyla karşılaştırmak, gradyan inişinin güvenilir biçimde $100\%$ doğruluğa yakınsadığını ve çıktı konumları ortalamasında ağırlığın $99\%$ değerinden fazlasını $\pi(j)$ üzerine yerleştirdiğini gösterir:

<!--en:866a051d-->
İlk test dizisi üzerindeki dikkat ağırlık matrisini eğitim öncesinde ve sonrasında görselleştirmek, `ToyAligner` modelinin yapılandırılmamış başlangıç dağılımını ($3$ ve $4$ konumlarındaki köşegen dışı takasla birlikte) $\pi$ permütasyonunun tam matrisine dönüştürdüğünü doğrular:

<!--en:4372bdd8-->
Eğitilmiş dikkat ısı haritası, anahtarlar belirteç kimliğinin yanı sıra konumu da kodladığı için kaynak dizide belirteçler tekrarlansa bile $\pi$ permütasyon matrisini eksiksiz geri kazanır. Ancak genel dizi modellemesinde sorguların bizzat dizinin kendisinden türetilmesi gerekir, tek bir konumun aynı anda birden fazla farklı değeri getirmesi gerekebilir (:numref:`sec_multihead-attention`) ve konumsal kodlamaların farklı dizi uzunluklarına genellemesi zorunludur (:numref:`sec_positional-information`).

<!--en:30ac03ff-->
## Özet

<!--en:a38a4d0f-->
Ölçeklendirilmiş nokta çarpımı puanlaması $a(\mathbf{q}, \mathbf{k}) = \mathbf{q}^\top \mathbf{k} / \sqrt{d}$, Gauss çekirdeğinin karesel norm cezalarını atar ve tüm ikili puanları tek bir $\mathbf{Q}\mathbf{K}^\top$ matris çarpımıyla hesaplar. $\sqrt{d}$ değerine bölmek birim varyanslı girdiler için birim puan varyansını koruyarak baş genişliği $d$ büyüdükçe softmax doygunluğunu ve kaybolan puan gradyanlarını önler. Dizi dolgusu ve nedensel kod çözme gibi yapısal kısıtlar, `float16` taşmasını ve `NaN` yayılımını önlemek amacıyla açık boş satır sıfırlamasıyla birlikte `finfo(dtype).min` kullanan ve mantıksal VE altında birleşen boole maskeleriyle uygulanır. Son olarak yalnızca içerik taşıyan anahtarlar dikkati yinelenen belirteçler arasında eşit bölerken konum duyarlı anahtarlar dizi hizalamalarının uçtan uca öğrenilmesini sağlar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:e148c7aa-->
1. **Puanın değişmezlikleri.** Gauss puanı :eqref:`eq_gaussian-expansion` ile ölçeklendirilmiş nokta çarpımı :eqref:`eq_dot_product_attention` ifadelerinin her ikisi de :eqref:`eq_attn-scoring-alpha` ile verilen softmax bağıntısı üzerinden dikkat ağırlıklarını tanımlar.
    1. İki puanın her biri için aşağıdaki dönüşümlerden hangilerinin ağırlıkları değiştirmeden bıraktığını belirleyin: her anahtara sabit bir $\mathbf{c}$ vektörü eklemek; sorguya ve her anahtara $\mathbf{c}$ eklemek; sorguyu ve her anahtarı aynı ortogonal matrisle çarpmak.
    1. Sorgular ve anahtarlar genellikle girdilerden $\mathbf{q} = \mathbf{W}_q \mathbf{x} + \mathbf{b}_q$ ve $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$ afin dönüşümleriyle hesaplanır. $\mathbf{q}^\top \mathbf{k}_i$ çarpımını dört terime açın ve ağırlıkların $\mathbf{b}_k$ vektörüne bağlı olmadığını gösterin. Kaybın $\mathbf{b}_k$ vektörüne göre gradyanı nedir?
    1. $\mathbf{b}_q$ vektörü bu dört terimden hangisi aracılığıyla ağırlıkları etkiler ve ek girdisiz puanın ifade edemediği hangi anahtar tercihini ifade edebilir?

<!--en:32df9b25-->
1. [code] **Softmax Jacobi matrisi.** `jacobian_norm` fonksiyonu :eqref:`eq_softmax-jacobian` ile verilen Jacobi matrisinin Frobenius normunu ölçer.
    1. :eqref:`eq_attn-scoring-alpha` ifadesinden :eqref:`eq_softmax-jacobian` bağıntısını türetin, sonlu puanlar için sıfır uzayının tüm elemanları bir olan vektörce gerildiğini gösterin ve rastgele bir puan vektörü üzerinde formülü otomatik türev almayla karşılaştırarak doğrulayın.
    1. $m$ anahtarın $k$ tanesine düzgün yayılmış ağırlıklar için normu hesaplayın, normu en büyük yapan $k$ değerini bulun ve rastgele ağırlık vektörleri örnekleyerek hiçbirinin bu maksimumu aşmadığını doğrulayın. Elde ettiğiniz sonucu kullanarak tablodaki ölçeksiz normun neden $d = 4$ ile $d = 16$ arasında yükselip ardından düştüğünü açıklayın.
   :exlabel:`ex_attention-scoring-softmax-jacobian`

<!--en:d9a976bb-->
1. **Tamamen maskelenmiş satırlar.** `masked_softmax` fonksiyonu dışlanan puanların üzerine veri tipinin en küçük sonlu negatif değerini yazar ve ardından geçerli anahtarı olmayan sorguların satırlarını sıfırlar.
    1. Her anahtarın dışlandığı dört puanlık bir satır oluşturun. Bu satırı float16 biçiminde $-10^6$, float32 biçiminde $-\infty$ ve float32 biçiminde `finfo(dtype).min` ile doldurun ve `masked_softmax` fonksiyonunun son sıfırlama adımı olmaksızın her birine çerçevenin softmax fonksiyonunu uygulayın. Ne elde ettiğinizi raporlayın ve her sonucu satır maksimumunun çıkarılması adımı üzerinden izleyin.
    1. Sorguları, anahtarları ve değerleri aynı diziden gelen bir özdikkat katmanında, :numref:`subsec_composing-masks` içindeki bileşik maskelerin yol açabileceği üzere bir dolgu konumundaki sorgunun hiçbir geçerli anahtarı bulunmasın ve dışlanan puanların üzerine $-\infty$ yazılarak o konumdaki çıktının NaN olması sağlansın. Bu çıktı atılsın ve bir sonraki dikkat katmanında her geçerli sorgu söz konusu dolgu konumunu anahtar olarak dışlasın. Buna rağmen NaN değerinin bir sonraki katmanda o dizideki tüm geçerli konumların çıktılarını neden bozduğunu açıklayın.

<!--en:f8004b14-->
1. **Bileşik maskeler.** :numref:`subsec_composing-masks` maskeleri mantıksal VE ile birleştirir ve tek başına zararsız olan maskelerin birlikte bir sorguyu geçerli anahtarsız bırakabileceği konusunda uyarır. $w$ genişlikli nedensel bir kayan pencere, $t$ konumundaki sorgunun $t - w + 1, \ldots,
   t$ konumlarındaki anahtarlara dikkat yöneltmesine izin verir.
    1. Geçerli uzunluğu $3$ olan $6$ uzunluğundaki bir dizi için dolgu maskesini ve $2$ genişlikli nedensel kayan pencereyi $6 \times 6$ boyutlu boole matrisleri olarak yazın. Her birinin tek başına her sorguya en az bir anahtar bıraktığını kontrol edin ve VE matrisindeki satırı boş kalan sorguları bulun.
    1. Her maske her sorgunun kendi konumuna dikkat yöneltmesine izin veriyorsa maskelerin VE bileşiminin hiçbir boş satır içermeyeceğini gösterin. Dolgu, nedensel, kayan pencere ve paketlenmiş dizi maskelerinden hangileri bu koşulu sağlar ve bu yanıt bulduğunuz boş satırlar hakkında ne söyler?
    1. Bazı gerçekleştirimler izin verilen çiftler için $0$ ve dışlanan çiftler için $c < 0$ elemanlarına sahip bir ek girdi matrisi ekler ve maskeleri bu ek girdileri toplayarak birleştirir. $c$ olarak tek hassasiyetli biçimin yaklaşık $-3.4 \times 10^{38}$ olan en küçük sonlu negatif değerini alın. Tek hassasiyette bu tür iki ek girdinin toplamını hesaplayın; her anahtarın her iki maskenin de dışladığı bir satırda ve her anahtarın dışlandığı ancak bazı anahtarların yalnızca tek bir maskenin dışladığı bir satırda softmax fonksiyonunun ne döndürdüğünü belirleyin.
   :exlabel:`ex_attention-scoring-composite-masks`

<!--en:ef81a0c6-->
1. **Rastgele puanların entropisi.** ● Yukarıdaki ölçekli entropi eğrisi düzgün dağılım değeri olan $\log 64 \approx 4.16$ değerinin altında, $3.7$ nat civarında kalır. Tek bir $\mathbf{q} \in \mathbb{R}^d$ sorgusunu sabitleyin ve `softmax_weights` fonksiyonunun yaptığı gibi bağımsız standart normal koordinatlara sahip $m$ anahtar çekin.
    1. $a_i = \mathbf{q}^\top \mathbf{k}_i /
       \sqrt{d}$ ölçekli puanlarının ortalaması $0$ ve varyansı $s^2 = \|\mathbf{q}\|^2 / d$ olan bağımsız normal değişkenler olduğunu gösterin ve $\mathbf{q}$ vektörü `softmax_weights` içindeki gibi çekildiğinde $s^2$ büyüklüğünün beklenen değerini hesaplayın.
    1. Ağırlıkların entropisi $Z = \sum_j \exp(a_j)$ olmak üzere $H = \log Z - \sum_i \alpha_i a_i$ biçimindedir. Büyük $m$ için $Z/m$ ve $\sum_i \exp(a_i)\, a_i / m$ ifadelerini beklenen değerleriyle değiştirin ve şu yaklaşıklığı türetin:
       $$H \approx \log m - \frac{s^2}{2}.$$
       Yaklaşıklığı $m = 64$ ve $s = 1$ için hesaplayın.
    1. Bu yaklaşıklık $Z$ toplamının kendi ortalaması etrafında yoğunlaşmasını gerektirir. $Z$ değerinin bağıl standart sapmasını $s$ ve $m$ cinsinden hesaplayın ve buradan yaklaşıklığın geçerli olmasını sağlayan $s^2$ koşulunu türetin. Ölçeksiz puanlarda beklenen değeri $d$ olan $s^2 = \|\mathbf{q}\|^2$ geçerlidir. $m = 64$ için $s^2 = 4$ ve $s^2 = 8$ noktalarında bağıl standart sapmayı hesaplayın ve yaklaşıklığı yukarıda $d = 4$ ile $d = 8$ için çizilen ölçeksiz entropilerle karşılaştırın.
   :exlabel:`ex_attention-scoring-entropy-of-random-scores`

<!--en:3b849c69-->
1. [code] **Sıfır civarında toplamsal puanlar.** ● :eqref:`eq_additive-attn` ile verilen toplamsal puan, izdüşümü alınmış sorgu ile izdüşümü alınmış anahtarı bir $\tanh$ içinde toplar.
    1. $\tanh$ yerine birim fonksiyonu koyun ve bu durumda dikkat ağırlıklarının sorguya bağlı olmadığını gösterin.
    1. $\tanh$ fonksiyonunu sıfır etrafında üçüncü mertebeye kadar açın, ağırlıkların sorguya bağlı olmasını sağlayan en düşük mertebeli terimleri belirleyin ve hem $\mathbf{W}_q$ hem de $\mathbf{W}_k$ küçük bir $\epsilon$ çarpanıyla çarpıldığında bu bağımlılığın nasıl ölçeklendiğini ifade edin.
    1. Gizli genişliği $r = 16$ olmak üzere standart normal elemanlara sahip $\mathbb{R}^8$ uzayındaki $3$ sorgu ve $6$ anahtar için $\mathbf{W}_q$, $\mathbf{W}_k$ ve $\mathbf{w}_v$ parametrelerini girdi genişliklerinin kareköküne bölünmüş standart normal elemanlarla çekerek toplamsal puanı gerçekleştirin. $\mathbf{W}_q$ ve $\mathbf{W}_k$ matrislerini $\epsilon \in \{1, 0.3, 0.1, 0.03\}$ ile çarpın, birçok çekiliş üzerinden ortalama alarak üç sorgunun ağırlık satırları arasındaki en büyük farkı ölçün ve türettiğiniz ölçeklenmeyi kontrol edin. Bu ölçeklerin hangilerinde ağırlıklar sorguya kayda değer ölçüde bağlıdır?
   :exlabel:`ex_attention-scoring-additive-near-zero`

<!--en:c83eee72-->
1. [code] **Hizalama çeşitlemeleri.** ● :numref:`subsec_learned-alignment` içindeki `ToyAligner` modeli, çıktı konumu başına öğrenilen bir sorgudan ve belirteç ile konumu birlikte taşıyan anahtarlardan $\pi$ permütasyonunu öğrenir.
    1. Anahtarların yalnızca belirtece bağlı kalması için one-hot konumu anahtarlardan çıkarın. Eğitim öncesinde $j$ çıktı konumunun ağırlığını yine $\pi(j)$ üzerine koyup koyamayacağını ve modelin yaklaşık hangi doğruluğa ulaşabileceğini tahmin edin; ardından modeli eğitip karşılaştırın. Sonucu :numref:`subsec_cross-attention-alignment` içindeki harf eşleştirme deneyiyle ilişkilendirin.
    1. Puanı :eqref:`eq_additive-attn` ile verilen toplamsal kuralla değiştirin ve her modelin $99\%$ doğruluğa ulaşması için gereken adım sayısını karşılaştırın. Eğitim öncesinde Alıştırma :exref:`ex_attention-scoring-additive-near-zero` sonucunu kullanarak izdüşümleri küçük ilklendiğinde toplamsal modelin eğitime nasıl başlayacağını tahmin edin ve bu tahmini sınayın.
    1. Sorgulara ve anahtarlara standart normal ilklemeyle $d \in \{16, 256, 1024\}$ genişliklerini verin ve modeli $1/\sqrt{d}$ çarpanıyla ve bu çarpan olmadan eğitin. Eğitim eğrilerini ağırlıkların ilkleme anındaki entropisiyle ilişkilendirin.
    1. `ToyAligner` modelinin belirteçlere bağlı bir yeniden sıralamayı (örneğin iki komşuyu yalnızca ilki sözcük dağarcığının belirli bir alt kümesine ait olduğunda takas etmeyi) öğrenemeyeceğini gösterin. (İpucu: modelin puanı tüm konumlarca paylaşılan bir belirteç terimi ile bir konum teriminin toplamıdır; iki komşunun puanlarını karşılaştırın.) Bunu başarabilmek için sorgunun veya anahtarların neye bağlı olması gerektiğini belirtin.

<!--en:647c3ed8-->
[Tartışmalar](https://d2l.discourse.group/t/36769)

<!--en:6eabebea-->
Dikkat Puanlama Fonksiyonları, Ölçeklendirilmiş Nokta Çarpımı ve Maskeleme<br>**nokta çarpımı ve toplamsal puanlama · 1/√d varyans ölçeklemesi · softmax Jacobi matrisi · boole maske cebiri · öğrenilen hizalama**

<!--en:12f3d0f5-->
::: {.slide title="Eğitilebilir Dikkat Katmanı İçin İki Gereksinim"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:823659a1-->
- **1. Hızlı ve öğrenilebilir puanlama ($n^2$ çift):** $n = 1{,}024$ belirteç okuyan tek bir dikkat başı katman başına $1{,}024^2 = 1{,}048{,}576$ sorgu–anahtar çiftini değerlendirir; $a(\mathbf{q}, \mathbf{k})$ puanlama kuralı yoğun GPU matris çarpımı donanımına doğrudan eşlenmelidir.

<!--en:466d31de-->
- **2. Maskelemeyle geçersiz çiftleri dışlama:** Dolgulu mini yığınlar `<blank>` belirteçleri içerir ve nedensel dil modelleri $t$ konumunun $> t$ konumlarındaki belirteçlere bakamaması için $n(n-1)/2 = 523{,}776$ gelecek çiftini engellemelidir.

<!--en:3bb14460-->
::: {.slide title="Gauss Uzaklığından Nokta Çarpımı Puanına"}

<!--en:74227c94-->
[Puanın Türetilmesi]{.kicker}

<!--en:a63b8a29-->
- **Gauss uzaklığı açılımı:**
  $$-\frac{1}{2}\|\mathbf{q} - \mathbf{k}_i\|^2 = \mathbf{q}^\top \mathbf{k}_i - \frac{1}{2}\|\mathbf{k}_i\|^2 - \frac{1}{2}\|\mathbf{q}\|^2$$

<!--en:19f1b5e3-->
- **Sorgu normu sadeleşir:** $-\frac{1}{2}\|\mathbf{q}\|^2$ terimi tüm $i$ anahtarları boyunca sabit kaldığından softmax fonksiyonunun öteleme değişmezliği bu terimi götürür.

<!--en:6c88bd63-->
- **Önsel olarak anahtar uzunluğu:** $-\frac{1}{2}\|\mathbf{k}_i\|^2$ terimini atmak $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$ puanını verir ve $\|\mathbf{k}_i\|$ büyüklüğünün çarpımsal bir belirginlik önseli gibi davranmasını sağlar.

<!--en:920268df-->
::: {.slide title="Toplamsal (MLP) ve Nokta Çarpımı Puanlaması"}

<!--en:5c3066c9-->
[Donanım Verimliliği]{.kicker}

<!--en:aed405b2-->
- **Toplamsal dikkat (Bahdanau vd., 2014):** $a_{\textrm{add}}(\mathbf{q}, \mathbf{k}) = \mathbf{w}_v^\top \tanh(\mathbf{W}_q \mathbf{q} + \mathbf{W}_k \mathbf{k})$ ifadesi 3B $(n, m, r)$ boyutlu bir ara aktivasyon tensörünü bellekte oluşturur.

<!--en:21b28dfd-->
- **Küçük ağırlık tehlikesi:** $0$ civarında $\tanh(u) \approx u$ doğrusal olduğundan $\mathbf{W}_q\mathbf{q}$ sorgu terimleri softmax içinde anahtarlar boyunca birbirini götürür.

<!--en:1284c47d-->
- **Ölçeklendirilmiş nokta çarpımı ($\mathbf{Q}\mathbf{K}^\top / \sqrt{d}$):** Tüm $n \times m$ puanı tek bir Tensor Core GEMM işlemiyle hesaplar ve $\mathbf{q}$ ile $\mathbf{k}$ vektörlerini her ölçekte çift doğrusal olarak eşleştirir.

<!--en:be5ae169-->
::: {.slide title="Ölçeksiz Nokta Çarpımları Neden √d Gibi Büyür?"}

<!--en:5b01b6a8-->
[Varyans Kalibrasyonu]{.kicker}

<!--en:8cae2414-->
- **Doğrusal varyans artışı:** Bağımsız ve birim varyanslı $q_j, k_j$ koordinatları için:
  $$\mathbb{E}[\mathbf{q}^\top \mathbf{k}] = 0, \qquad \textrm{Var}(\mathbf{q}^\top \mathbf{k}) = d$$

<!--en:744c09b4-->
- **Artan yayılım:** Ölçeksiz nokta çarpımlarının standart sapması $\sqrt{d}$ olur ($d = 64$ için $8$; $d = 512$ için $22.6$) ve softmax fonksiyonunu doygunluğa iter.

<!--en:665ea0f3-->
- **Otomatik sıcaklık ($1/\sqrt{d}$):** $\sqrt{d}$ değerine bölmek tüm $d$ baş genişliklerinde birim puan varyansını geri kazandırır.

<!--en:a8c64602-->
::: {.slide title="Çözümlü Örnek: Elle Ölçeklendirilmiş Nokta Çarpımı Hesabı"}

<!--en:525a8730-->
[Adım Adım İzleme]{.kicker}

<!--en:219d3499-->
- **Kurulum ($d = 4$, ölçek $1/\sqrt{4} = 1/2$):** $\mathbf{q}_1 = (2,2,0,0)$ ve $\mathbf{q}_2 = (0,0,2,0)$ sorguları $\mathbf{k}_1 = (1,1,0,0)$, $\mathbf{k}_2 = (0,0,1,1)$ ve $\mathbf{k}_3 = (0,0,1,-1)$ anahtarlarına dikkat yöneltir.

<!--en:085448f3-->
- **Dik anahtarlar yine ağırlık alır:** $\mathbf{k}_2, \mathbf{k}_3$ anahtarlarının $\mathbf{q}_1$ ile nokta çarpımı $0$ olsa da $e^0 = 1$ her birine $10.7\%$ ağırlık verir.

<!--en:d7a137ef-->
- **Ölçeklemenin etkisi:** $1/2$ ölçek çarpanını atlamak, $\mathbf{q}_1$ sorgusunun $\mathbf{k}_1$ üzerindeki ağırlığını $0.787$ değerinden $0.965$ değerine keskinleştirir.

<!--en:20344e8d-->
::: {.slide title="Softmax Doygunluğu ve Softmax Jacobi Matrisi"}

<!--en:1edfba85-->
[Gradyan Dinamiği]{.kicker}

<!--en:8dd8a272-->
- **Simetrik softmax Jacobi matrisi:**
  $$\frac{\partial \boldsymbol{\alpha}}{\partial \mathbf{a}} = \mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$$

<!--en:2ec8c15e-->
- **One-hot köşelerde sönümlenme:** $\boldsymbol{\alpha} \to \mathbf{e}_{i^*}$ iken her bir köşegen eleman $\alpha_i(1 - \alpha_i) \to 0$ ve köşegen dışı eleman $-\alpha_i \alpha_j \to 0$ olur.

<!--en:bd314f0b-->
- **Eğitime etkisi:** Doygunluğa ulaşmış bir satırda geriye yayılan $\partial \mathcal{L} / \partial \mathbf{a}$ puan gradyanları sıfırlanarak seçilmeyen anahtarları dondurur.

<!--en:06d3586d-->
::: {.slide title="Baş Genişlikleri Boyunca Entropi Çöküşünü Ölçme"}

<!--en:63718f6d-->
[Deneysel Doğrulama]{.kicker}

<!--en:06c69923-->
- **Deney düzeneği:** $2{,}048$ standart normal sorgu, $d \in \{4, \ldots, 512\}$ genişlikleri boyunca $m = 64$ standart normal anahtara dikkat yöneltir.

<!--en:0fcbacf4-->
- **Ölçekli değişmezlik:** $1/\sqrt{d}$ ile ağırlık entropisi tüm genişliklerde $\log 64 - \frac{1}{2} \approx 3.66$ nat civarında ($\approx 39$ anahtarlık etkin bir havuz) sabit kalır.

<!--en:fd6ad26a-->
- **Ölçeksiz çöküş:** $1/\sqrt{d}$ olmadan entropi $d = 512$ değerinde $\approx 0.2$ nat düzeyine çakılır ve daha tek bir gradyan güncellemesi yapılmadan neredeyse one-hot hale gelir.

<!--en:5f2ccfe6-->
::: {.slide title="Boyut d Karşısında En Büyük Ağırlık ve Jacobi Normu"}

<!--en:2a7ab2ed-->
[Nicel Tanılama]{.kicker}

<!--en:7e57ca84-->
Ortalama en yüksek ağırlık $\max_i \alpha_i$ ile ortalama Frobenius normu $\|\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top\|_F$ değerlerini karşılaştırmak, $1/\sqrt{d}$ çarpanının gradyanları nasıl kararlı kıldığını doğrular:

<!--en:1a0f193b-->
Ölçeksiz Jacobi normu neden düşmeden önce $d = 4$ ($\approx 0.26$) değerinden $d = 16$ ($\approx 0.29$) değerine yükselir? $\|\mathbf{J}\|_F$ normu, ağırlık yarışan $k = 2$ anahtar arasında eşit bölündüğünde en büyük değerini alır ($\|\mathbf{J}\|_F = 1/2$); bu durum ağırlıklar düzgün dağılımdan ($m = 64$) one-hot dağılıma ($k = 1$) geçerken geçici olarak ortaya çıkar.

<!--en:393e1afa-->
::: {.slide title="Dizi Modelleri Neden Boole Dikkat Maskelerine İhtiyaç Duyar?"}

<!--en:f9fefd89-->
[Dikkat Maskeleme]{.kicker}

<!--en:1c74b1e4-->
Yoğun GPU matris çarpımı tüm $n \times m$ sorgu–anahtar çiftini tek seferde hesapladığından yapısal kısıtlar yasaklı çiftlerin softmax normalleştirmesinden önce maskelenmesiyle uygulanır:

<!--en:fd603f17-->
- **1. Dolgu maskeleri (değişken uzunluklu yığınlar):** Uzunlukları $2, 3, 4$ olan diziler tek bir `(batch, 4)` tensörünü paylaşmak üzere `<blank>` belirteçleriyle doldurulduğunda hiçbir sorgu bir `<blank>` anahtarını okumamalıdır.

<!--en:cd085010-->
- `(batch, 1, keys)` yayınlama şekli, bir dizideki her sorguya aynı geçerli anahtar ön ekini uygular.

<!--en:f26f02fa-->
- **2. Nedensel maskeler (otoregresif kod çözme):** $\le t$ konumlarından $t + 1$ belirtecini tahmin ederken $i$ sorgusu yalnızca $j \le i$ koşulunu sağlayan $j$ anahtarına dikkat yöneltebilir.

<!--en:1386f54c-->
- `(queries, keys)` şekilli alt üçgensel bir Boole matrisi, üst üçgendeki tüm $n(n-1)/2$ gelecek çiftini dışlar.

<!--en:9d84bd89-->
::: {.slide title="Tuzak: Maskeli Softmax İçin Dolgu Değerini Seçme"}

<!--en:15f6abbb-->
[Kayan Nokta Tehlikeleri]{.kicker}

<!--en:8aa8c519-->
- **Sabit kodlanmış `-1e6`:** En büyük sonlu büyüklüğü $65{,}504$ olan `float16` biçiminde taşmaya yol açar.

<!--en:c273622f-->
- **Doğrudan `-inf`:** Tamamen maskelenmiş herhangi bir satırda (`all False`) satır maksimumu $-\infty$ olduğundan maksimum çıkarma adımı $-\infty - (-\infty) = \mathrm{NaN}$ üretir ve bir sonraki katmanın GEMM işlemindeki tüm belirteçleri bozar.

<!--en:8cc88e4e-->
- **`finfo(dtype).min` + sıfırlama:** Dışlanan üstel terimleri `float16`, `bfloat16` ve `float32` biçimlerinde alt taşmayla `0.0` değerine indirirken `where(mask.any(-1))` boş satırları güvenli biçimde sıfırlar.

<!--en:62edf891-->
::: {.slide title="Güvenli Maskeli Softmax ve Dolgu Maskelerini Gerçekleştirme"}

<!--en:ce0f4436-->
[Gerçekleştirim]{.kicker}

<!--en:adab0fa1-->
`masked_softmax` fonksiyonu dışlanan elemanları `finfo(X.dtype).min` ile doldurur ve geçerli anahtarı bulunmayan her sorgu satırını açıkça sıfırlar:

<!--en:cb017247-->
::: {.slide title="Boole Cebiriyle Maske Bileşimi (Mantıksal VE)"}

<!--en:89b6052d-->
[Maske Bileşimi]{.kicker}

<!--en:650106e1-->
- **Kavuşum kuralı:** Birden fazla kısıt aynı anda uygulandığında $i$ sorgusu $j$ anahtarına ancak ve ancak *her* kısıt $(i, j)$ çiftine izin veriyorsa dikkat yöneltebilir:
  $$\texttt{mask} = \texttt{padding\_mask} \;\mathbin{\&}\; \texttt{causal\_mask}$$

<!--en:d060c208-->
- **Yayınlanmış kesişim:** `(batch, 1, n)` boyutlu bir dolgu maskesi ile `(n, n)` boyutlu bir nedensel maske `&` işlemi altında temiz biçimde `(batch, n, n)` boyutuna yayınlanır.

<!--en:aebfc18b-->
![Dolgu maskesi ile nedensel maske yayınlama altında mantıksal VE ile birleşir.](../img/mdl-attention-mask-algebra.svg){.nostretch width=100%}

<!--en:029f94bf-->
::: {.slide title="Bileşik Dolgu ve Nedensel Maskeyi Görselleştirme"}

<!--en:3450d0fe-->
[Maske Isı Haritaları]{.kicker}

<!--en:c9078cc3-->
- **Dolgu `&` nedensel:** Düzgün sıfır puanlar üzerinde $i$ satırı $\min(i+1, \ell_{\textrm{valid}})$ anahtar üzerinden ortalama alır ve ikinci diziyi $3$ numaralı anahtarda keser.

<!--en:b8c656b8-->
::: {.slide title="Paketlenmiş Belge Maskesini Görselleştirme"}

<!--en:3450d0fe-2-->
[Maske Isı Haritaları]{.kicker}

<!--en:6c7e3f1b-->
- **Belge paketleme:** Kısa belgeleri `doc = [0,0,0, 1,1, 2]` biçiminde tek satırda birleştirip `(doc[:, None] == doc[None, :]) & causal_mask(6)` ifadesini hesaplamak, belgeler arası sızıntısı sıfır olan blok köşegen bir nedensel maske oluşturur.

<!--en:a2a0418b-->
::: {.slide title="İki Matris Çarpımı Olarak Yığınlanmış Dikkat"}

<!--en:a276c29b-->
[Matris Formülasyonu]{.kicker}

<!--en:497641d8-->
- $n$ sorguyu $\mathbf{Q} \in \mathbb{R}^{n \times d}$, $m$ anahtarı $\mathbf{K} \in \mathbb{R}^{m \times d}$ ve $m$ değeri $\mathbf{V} \in \mathbb{R}^{m \times d_v}$ içinde üst üste dizmek tüm $n$ aramayı iki GEMM işleminde hesaplar:
  $$\textrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}}\right)\mathbf{V} \in \mathbb{R}^{n \times d_v}$$

<!--en:7cbf99a2-->
- **Küçük GPT-2 başı ($n=m=1{,}024, d=d_v=64$):** Puan matrisi $1{,}024^2 = 1{,}048{,}576$ kayan noktalı sayı (`float32` biçiminde $4\text{ MiB}$) tutar; iki çarpımın maliyeti $4n^2 d \approx 0.27\text{ GFLOPs}$ olur.

<!--en:045d84f0-->
![Yığınlanmış ölçeklendirilmiş nokta çarpımı dikkatinde tensör şekilleri.](../img/mdl-attention-shapes.svg){.nostretch width=100%}

<!--en:1b29bfcf-->
::: {.slide title="DotProductAttention Modülü"}

<!--en:f18ec381-->
[Modül Gerçekleştirimi]{.kicker}

<!--en:b6700a0e-->
Son iki eksen üzerinde çalışan `DotProductAttention` sınıfı baştaki tüm yığın ve baş eksenlerini koruyarak taşır:

<!--en:724d1b22-->
::: {.slide title="Elle Yapılan Hesabı Kodda Doğrulama"}

<!--en:a7f9a231-->
[Tutarlılık Denetimi]{.kicker}

<!--en:9f5cbd64-->
Çözümlü örneğimizdeki iki adet $4\text{D}$ sorguyu ve üç adet $4\text{D}$ anahtarı `DotProductAttention` içine vermek, elle hesapladığımız ağırlıkları ve çıktıları bire bir yeniden üretir:

<!--en:0713de01-->
Büyük ölçekli eğitime geçmeden önce özel dikkat ve maskeleme modüllerini kapalı form softmax çıktıları bilinen küçük girdiler üzerinde mutlaka doğrulayın.

<!--en:f38af194-->
::: {.slide title="Yalnızca İçeriğe Dayalı Eşleştirme Neleri Yapabilir ve Yapamaz?"}

<!--en:3e2f79c9-->
[Yalnızca İçeriğe Dayalı Arama]{.kicker}

<!--en:4ddfd593-->
- `"attention"` ve `"translation"` içindeki her farklı harfe rastgele bir $\mathbf{e} \in \mathbb{R}^{32}$ gömmesi atayalım (aynı harfler $\approx \sqrt{32} \approx 5.7$ puan alırken farklı harfler $\approx 0 \pm 1$ puan alır):

<!--en:edecf18a-->
- **Tekil eşleşmeler (`i`, `o`):** Ağırlıklarının neredeyse $100\%$ kadarını kendi eşleri üzerinde yoğunlaştırır.

<!--en:6ca907e1-->
- **Tekrarlanan eşleşmeler (`a`, `t`, `n`):** Ağırlığı tüm kopyalar arasında *eşit* böler; içerik tek başına konumları ayırt edemez.

<!--en:21bc5566-->
- **Eşleşmeyen sorgu (`e`):** Toplamı $1$ olmaya zorlandığından kütleyi rastgele anahtarlara yayar (LLM'lerdeki **dikkat yutaklarını** motive eder).

<!--en:0c81e89e-->
::: {.slide title="Dizi Hizalamalarını Uçtan Uca Öğrenme"}

<!--en:70791179-->
[Öğrenilen Hizalama]{.kicker}

<!--en:830e82e7-->
Gradyan inişi yalnızca çıktı gözetiminden sözcüklerin yeniden sıralanışını keşfedebilir mi? `ToyAligner` içinde $j$ çıktı konumu, $3$ ve $4$ konumlarını takas eden $\pi = (0, 1, 2, 4, 3, 5, 6, 7)$ permütasyonu altında $\pi(j)$ kaynak belirtecini kopyalamalıdır:

<!--en:309f8fff-->
- **Model mimarisi:** Her $j$ çıktı konumu eğitilebilir bir $\mathbf{q}_j \in \mathbb{R}^{16}$ sorgusu tutar.

<!--en:4e94faa9-->
- **Konum duyarlı anahtarlar:** $i$ kaynak konumu, $\mathbf{W}_k \in \mathbb{R}^{24 \times 16}$ ile çarpmadan önce one-hot belirtecini ($16\text{D}$) ve one-hot konumunu ($8\text{D}$) bitiştirir.

<!--en:8d3af678-->
- **Değerler:** One-hot kaynak belirteçleridir; böylece dikkat çıktısı doğrudan tahmin edilen belirteç dağılımını verir.

<!--en:4dc63da9-->
::: {.slide title="Dizi Hizalamalarını Uçtan Uca Öğrenme (Devamı)"}

<!--en:70791179-2-->
[Öğrenilen Hizalama]{.kicker}

<!--en:19c8173f-->
`ToyAligner` modeli konum duyarlı anahtarları oluşturur ve `DotProductAttention` modülünün one-hot değerleri okumasına olanak tanır:

<!--en:4c9df242-->
::: {.slide title="ToyAligner İçinde Permütasyon Matrisinin Ortaya Çıkışı"}

<!--en:cba18bb6-->
[Eğitim Sonuçları]{.kicker}

<!--en:4317ee1a-->
- Rastgele diziler üzerinde negatif log-olabilirliği en aza indiren $100$ Adam adımının ardından her üç koşu da $100\%$ test doğruluğuna ulaşır ve ortalama olarak ağırlıklarının $99\%$ değerinden fazlasını $\pi(j)$ üzerine yerleştirir:

<!--en:7ed93b49-->
- Kaynak belirteçler tekrarlansa bile öğrenilen anahtar izdüşümü her sorguyu temiz biçimde $\pi(j)$ konumuna yönlendirir; bu durum ($0$ konumundan saymaya başlayarak) $3$ ve $4$ konumlarındaki köşegen dışı takas olarak görülür.

<!--en:ee26445c-->
::: {.slide title="Kavram Kontrolü: Ölçekleme, Maskeleme ve Değişmezlikler"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:5cdb4b26-->
Ölçeklendirilmiş nokta çarpımı puanlaması ve boole maskeleme konusundaki anlayışınızı sınayın:

<!--en:8d24e785-->
1. **Ölçeklemesiz puan oranı:** Genişliği $d = 64$ olan bir dikkat başında iki anahtar ham nokta çarpımı puanında birbirinden bir standart sapma uzaktadır ($\Delta = \sqrt{64} = 8$). $1/\sqrt{d}$ olmadan ve $1/\sqrt{d}$ ile softmax ağırlıklarının oranı nedir?

<!--en:fa4d3979-->
2. **Afin anahtar ek girdisi değişmezliği:** Anahtarların $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$ afin katmanıyla üretildiğini varsayalım. Nokta çarpımı dikkatinde $\mathbf{b}_k$ ek girdi vektörünün gradyanı neden sıfırdır ($\nabla_{\mathbf{b}_k} \mathcal{L} = \mathbf{0}$)?

<!--en:d823655e-->
3. **Bileşik pencere ve dolgu tehlikesi:** Uzunluğu $6$ olan dolgulu bir tensörde dizi 2'nin geçerli uzunluğunun $3$ olduğunu ve `padding_mask & sliding_window(w=2)` uyguladığımızı varsayalım. $i = 5$ sorgu konumuna ait maske satırına ne olur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:d8029ce2-->
1. **Ölçeksiz:** $e^8 \approx 2{,}981 : 1$. **$1/\sqrt{64} = 1/8$ ile ölçekli:** $\Delta' = 1$ olur ve $e^1 \approx 2.72 : 1$ verir.

<!--en:74402cec-->
2. $\mathbf{q}^\top(\mathbf{W}_k\mathbf{y}_i + \mathbf{b}_k) = \mathbf{q}^\top\mathbf{W}_k\mathbf{y}_i + \mathbf{q}^\top\mathbf{b}_k$ açılımı, $\mathbf{q}^\top\mathbf{b}_k$ teriminin $i$ anahtar indisinden bağımsız olduğunu gösterir; dolayısıyla softmax fonksiyonunun öteleme değişmezliği bu terimi özdeş olarak sadeleştirir.

<!--en:2aa6f810-->
3. **$i = 5$ satırı tamamen boş kalır (`all False`).** Pencere $\{4, 5\}$ anahtarlarına, dolgu ise $\{0, 1, 2\}$ anahtarlarına izin verir; kesişimleri $\emptyset$ olduğundan `masked_softmax` fonksiyonunun boş satırları güvenli biçimde sıfırlaması gerekir.

<!--en:deddbddb-->
::: {.slide title="Özet: Dikkat Puanlaması ve Maskeleme"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:0f5d90b3-->
- **Ölçeklendirilmiş nokta çarpımı ($\mathbf{q}^\top\mathbf{k} / \sqrt{d}$):** Tüm $n \times m$ çifti tek bir GEMM işleminde ($2nmd$ FLOPs) değerlendirirken $\textrm{Var}(a) = 1$ değerini korur; böylece $\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$ softmax Jacobi matrisi hiçbir zaman sönümlenmez.

<!--en:a9850760-->
- **Toplamsal puanlama:** $O(nmr)$ bellek maliyetiyle $\mathbf{w}_v^\top \tanh(\mathbf{W}_q\mathbf{q} + \mathbf{W}_k\mathbf{k})$ üzerinden $d_q \neq d_k$ durumunu işler.

<!--en:e82be382-->
- **Güvenli maske cebiri:** Dolgu ve nedensel maskeleri boole `&` operatörüyle birleştirir ve softmax öncesinde yasaklı puanları doldurur.
