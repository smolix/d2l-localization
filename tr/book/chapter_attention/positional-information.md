<!--en:eaf2b34b-->
# Konumsal Bilgi

<!--en:81c8f7a4-->
*"dog bites man"* ve *"man bites dog"* tümceleri aynı üç sözcüğü içerir. :numref:`sec_multihead-attention` içindeki maskesiz özdikkat katmanından geçirildiklerinde dikkat ağırlıkları yalnızca belirteç içeriğine bağlı olduğundan yalnızca sıraları değişmiş bire bir aynı çıktı vektörlerini üretirler. Sözcük sırasını ayırt edebilmek için konumsal bilginin temsile veya puanlama kuralına katılması gerekir.

<!--en:9437f17f-->
Konumsal şemalar üç ana aileye ayrılır: her belirteç gömmesine bir $\mathbf{p}_i$ konum vektörü eklemek, sorguları ve anahtarları konuma bağlı açılarla döndürmek (*döner konum gömmeleri*, RoPE) veya dikkat puanlarından bir uzaklık cezası çıkarmak (*ALiBi*). Her üç yaklaşım da eğitim bağlam uzunluğu içindeki konumları ayırt etse de daha uzun dizilere dışdeğerleme yapmaları istendiğinde çok farklı davranır. Önce özdikkatin permütasyon simetrisini biçimselleştirecek, ardından $128$ uzunluğunda eğitilip $512$ uzunluğuna kadar değerlendirilen iki katmanlı, yalnızca dikkate dayalı bir bayt dil modeli (`TinyCharLM`) üzerinde beş konumsal şemayı oluşturup karşılaştıracağız.

<!--en:d55116c7-->
## Permütasyona Eşdeğişim

<!--en:bbac62b1-->
$\mathbf{X} \in \mathbb{R}^{n \times d}$ matrisi $n$ belirteç vektörünü tutsun ve $\mathbf{S} = \mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top/\sqrt{d_h}$ olmak üzere $f(\mathbf{X}) = \mathrm{softmax}(\mathbf{S})\,\mathbf{X}\mathbf{W}_v$ ifadesi seyreltmesi kapatılmış maskesiz özdikkati (:numref:`sec_multihead-attention`) göstersin. $n$ belirteci yeniden sıralamak, $\mathbf{X}$ matrisini soldan $n \times n$ boyutlu bir $\boldsymbol{\Pi}$ permütasyon matrisiyle çarpmaya karşılık gelir.

<!--en:588907e2-->
**Önerme (Permütasyona Eşdeğişim).** Her $\boldsymbol{\Pi}$ permütasyon matrisi için $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi}
f(\mathbf{X})$ eşitliği sağlanır.

<!--en:1e186a78-->
**İspat.** Doğrusal izdüşümler satır bazında etki ettiğinden $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$ matrisleri için $(\boldsymbol{\Pi}\mathbf{X})\mathbf{W} = \boldsymbol{\Pi}(\mathbf{X}\mathbf{W})$ olur. Puan matrisi $\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top$ biçimini alır. Satır bazındaki softmax işlemi satır ve sütun permütasyonlarıyla değişmeli olduğundan $\mathrm{softmax}(\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top) =
\boldsymbol{\Pi}\, \mathrm{softmax}(\mathbf{S})\, \boldsymbol{\Pi}^\top$ elde edilir. İfadeyi permütasyon uygulanmış $\boldsymbol{\Pi}\mathbf{X}\mathbf{W}_v$ değerleriyle çarpıp $\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$ özdeşliğini kullanmak $\boldsymbol{\Pi} f(\mathbf{X})$ sonucunu verir. Başları bitiştirip $\mathbf{W}_o$ matrisini satır bazında uygulamak eşdeğişimi korur. $\blacksquare$

<!--en:a448c398-->
Permütasyona eşdeğişimi dört başlı bir `MultiHeadAttention` katmanı üzerinde sayısal olarak doğruluyoruz:

<!--en:7794bbee-->
Eşdeğişimli katmanları veya belirteç bazında çalışan MLP'leri üst üste dizmek eşdeğişimi korur. Bununla birlikte bir *nedensel maske*, $i$ konumu kendisinden önceki $i+1$ konuma dikkat yönelttiği için permütasyon simetrisini kırar; aşağıda *NoPE* bu asimetriden yararlanır.

<!--en:8ed36138-->
## Mutlak Konum Gömmeleri

<!--en:8953f510-->
Özgün Transformer :cite:`Vaswani.Shazeer.Parmar.ea.2017`, her $\mathbf{x}_i$ belirteç gömmesine bir $\mathbf{p}_i
\in \mathbb{R}^d$ konum vektörü ($\mathbf{P}$ matrisinin $i$. satırı) ekleyerek permütasyon simetrisini girdi katmanında kırar: belirteçleri karıştırmak $\mathbf{X} + \mathbf{P}$ toplamını $\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq
\boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$ ifadesine götürür.

<!--en:f0d50527-->
### Öğrenilen Konumlar

<!--en:7382974a-->
BERT :cite:`Devlin.Chang.Lee.ea.2018` ve GPT-2 :cite:`Radford.Wu.Child.ea.2019` gibi modeller, sabit bir $L_{\max}$ maksimum uzunluğuna kadar her konum için bir parametre satırı içeren $\mathbf{P} \in \mathbb{R}^{L_{\max}
\times d}$ matrisini eğitilebilir bir gömme tablosu olarak ele alır. Eğitim bağlam uzunluğunun ötesindeki satırlar hiçbir zaman gradyan almadığından öğrenilen bir tablo görülmemiş konumlara dışdeğerleme yapamaz.

<!--en:b383b8bf-->
### Sinüzoidal Kodlamalar

<!--en:66cb9e89-->
Öğrenilen parametreler kullanmadan keyfi uzunluklar için konum vektörleri tanımlamak amacıyla :citet:`Vaswani.Shazeer.Parmar.ea.2017`, $\mathbf{P}$ matrisinin $i$. satırını geometrik aralıklı $d/2$ adet $\omega_m =
10000^{-2m/d}$ frekansındaki sinüs ve kosinüslerle doldurur:

<!--en:aa50e297-->
$\omega_m$ frekansı belirteç başına $1$ radyandan ($m = 0$) $10^{-4}$ değerine ($m = d/2 - 1$) doğru azalırken sütun çiftleri ikili bir sayacın sürekli karşılığı gibi davranır: düşük indisli sütunlar komşu konumları ayırmak üzere hızla salınırken yüksek indisli sütunlar geniş bölgeler boyunca yavaşça değişir.

<!--en:bcda5c59-->
$60 \times 32$ boyutlu `P` kodlama matrisinin tamamını bir ısı haritası olarak görüntülemek, tıpkı bir tamsayı sayacının ikili basamaklarında olduğu gibi soldaki hızla salınan yüksek frekanslı çiftlerin sağdaki yavaş değişen düşük frekanslı çiftlere nasıl geçtiğini gösterir:

<!--en:69b3a8eb-->
### Döndürme Olarak Sinüzoidal Kodlamalar

<!--en:d9fb6f03-->
Trigonometrik açı toplama özdeşlikleri gereği $i$ konumunu bir $\delta$ farkı kadar kaydırmak, her $(2m, 2m+1)$ frekans çiftine yalnızca $\delta$ değerine bağlı $2 \times 2$ boyutlu bir döndürme uygular:

<!--en:ff9ec4d9-->
Ne var ki $\mathbf{p}_i$ vektörü $\mathbf{x}_i$ üzerine *eklendiğinden*, $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top /
\sqrt{d_h}$ ile tanımlı çift doğrusal dikkat puanı dört terime açılır:

<!--en:cff8dc2e-->
İki çapraz terim içeriği *mutlak* konumla eşleştirir ($i$ ve $j$ birlikte kaydırıldığında değişir) ve $\mathbf{p}_i^\top \mathbf{A}\,
\mathbf{p}_j$ terimi bile ancak $\mathbf{A}$ matrisi $2 \times 2$ boyutlu ölçekli döndürme bloklarından oluşan blok köşegen yapıda olduğunda yalnızca $j - i$ farkına bağlı kalır (Alıştırma :exref:`ex_positional-information-additive-codes`).

<!--en:31aead68-->
## Döner Konum Gömmeleri

<!--en:c5810dcc-->
*Döner konum gömmeleri* (RoPE) :cite:`Su.Lu.Pan.ea.2021`, her puanın yalnızca $j - i$ bağıl farkına bağlı kalması için konum dönüşümlerini sorgulara ve anahtarlara *çarpımsal* olarak uygular:

<!--en:5fdb4a90-->
Tam kerteli $\mathbf{R}_0$ ile $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ koşulunu şart koşmak üç sonuç doğurur: (1) $\mathbf{R}_0^\top
\mathbf{R}_0 = \mathbf{R}_0$ bağıntısından $\mathbf{R}_0 = \mathbf{I}$ gelir; (2) $\mathbf{R}_i^\top \mathbf{R}_i =
\mathbf{I}$ olduğundan her $\mathbf{R}_i$ diktir ve norm korur; (3) $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$ olduğundan $\mathbf{R}_i =
\mathbf{R}_1^i$ bulunur. Uygun bir ortonormal bazda ($\mathbf{W}_q, \mathbf{W}_k$ içine soğurulabilir) her $\mathbf{R}_1$ ortogonal matrisi $2 \times 2$ boyutlu düzlemsel döndürmelere ayrışır. RoPE her sorgu ve anahtarın $d_h$ koordinatını $d_h/2$ çifte böler ve $i$ konumundaki $m$ çiftini $\omega_m = 10000^{-2m/d_h}$ olmak üzere $i\omega_m$ açısıyla döndürür (:numref:`fig_rope-rotation`):

<!--en:5c2cf492-->
Değerler döndürülmez; bu da katman çıktısının genel konum kaydırmalarına karşı değişmez kalmasını sağlar. RoPE, modern açık ağırlıklı dil modellerinde standart konumsal kodlamadır.

<!--en:71e13ed8-->
![Döner gömmeler sorgunun ve anahtarın iki boyutlu her öznitelik çiftini konumla orantılı bir açıyla döndürür. Her iki konumu aynı miktarda, burada 3 birim kaydırmak her iki vektörü birlikte döndürür ve aralarındaki açıyı (her iki panelde de $2\theta + \varphi$), dolayısıyla dikkat puanını değiştirmeden bırakır. Burada $\theta = \omega_m$, $m$ çiftinin konum başına döndüğü açıdır ve $\varphi$ döndürülmemiş sorgu ile anahtar arasındaki açıdır.](../img/mdl-attention-rope-rotation.svg)

<!--en:ebe96f42-->
Tüm konumları keyfi bir fark kadar kaydırmak RoPE puanlarını float32 yuvarlama hatasına kadar özdeş bırakırken toplamsal sinüzoidal puanlar :eqref:`eq_pos-four-terms` içindeki içerik–konum çapraz terimleri yüzünden $O(1)$ mertebesinde değişir:

<!--en:8af2b07b-->
## Uzaklık Cezaları ve Kodlamasız Yaklaşım

<!--en:34a5e94e-->
İki ek şema belirteç, sorgu ve anahtar vektörlerine hiç dokunmaz:

<!--en:20be502d-->
* **ALiBi** (*Attention with Linear Biases*, :cite:`Press.Smith.Lewis.2022`), $h \in \{1, \ldots, H\}$ başındaki nedensel dikkat puanlarından doğrudan doğrusal bir uzaklık cezası çıkarır:

  $$
  \mathrm{score}_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \qquad m_h = 2^{-8h/H}.
  $$
  :eqlabel:`eq_alibi-def`

  Geometrik $m_h$ eğimleri (örneğin $H = 4$ için $1/4, 1/16, 1/64, 1/256$) farklı başları farklı yakınlık ufuklarıyla donatır ve sabit bir tablo boyutu gerektirmez.

<!--en:e425cbf7-->
* **NoPE** (*No Positional Encoding*, :cite:`Kazemnejad.Padhi.Ramamurthy.ea.2023`) hiçbir konumsal sinyal eklemez ve permütasyon simetrisini kırmak için yalnızca ($i$ konumunda $i + 1$ anahtarı görünür kılan) nedensel maskeye güvenir.

<!--en:9d2f8ab2-->
## Eğitim Uzunluğunun Ötesine Dışdeğerleme

<!--en:8fa07ec4-->
Bu beş şemanın eğitim dağılımı içinde ve daha uzun bağlamlara dışdeğerleme yaparken nasıl performans gösterdiğini karşılaştırmak amacıyla modelleri $L = 128$ bayt uzunluğunda eğitip $128$, $256$ ve $512$ uzunluklarında şaşkınlığı değerlendiriyoruz.

<!--en:10838bd3-->
### TinyCharLM Dil Modeli

<!--en:a32739ea-->
`TinyCharLM` modeli 256 bayt değerini $d = 128$ genişliğine gömer, iki nedensel özdikkat bloğu uygular ($d_h = 32$ genişlikli $H = 4$ baş; konum bilgisinin yalnızca `pos` üzerinden girmesi için MLP veya normalleştirme katmanı yoktur) ve bağlı gömme ağırlıkları aracılığıyla tekrar bayt logitlerine izdüşüm yapar :cite:`Press.Wolf.2017`.

<!--en:bc8f79b0-->
`embed` içinde sinüzoidal tablo, bağlı çıktı logitlerini değiştirmeden elemanlarının $\mathcal{N}(0, 0.02^2)$ belirteç gömmelerinin ölçeğiyle eşleşmesi için $1/\sqrt{d}$ ile ölçeklenir:

<!--en:ad338f01-->
`attend` içinde RoPE sorguları ve anahtarları döndürürken ALiBi softmax öncesi puanlara $-m_h(i - j)$ uzaklık ek girdisini ekler:

<!--en:060eb7bf-->
### Deney

<!--en:336100b8-->
Her şemanın üç ayrı rastgele tohumunu `d2l.WikiText103` (:numref:`subsec_tinylm`) veri kümesinin 128 baytlık pencereleri üzerinde $3{,}000$ AdamW adımı boyunca eğitiyoruz.

<!--en:9d0ab10b-->
Doğrulama şaşkınlığını, kapalı form bir bayt ikili (bigram) temel çizgisiyle birlikte $n \in \{128, 256, 512\}$ uzunluklu pencereler halinde yeniden gruplanmış özdeş doğrulama baytları üzerinde ölçüyoruz.

<!--en:f4880414-->
Bu sayılara bir dayanak noktası oluşturmak üzere eğitim derlemi üzerindeki Laplace düzleştirmeli deneysel geçiş sayımlarından aynı doğrulama pencereleri üzerinde tam bayt düzeyi bigram şaşkınlığını hesaplıyoruz:

<!--en:cd2e6a1f-->
Eğitim uzunluğunda ($n = 128$) RoPE; öğrenilen ($9.6$), sinüzoidal ($9.7$–$9.8$) ve ALiBi ($9.9$–$10.0$) şemalarının önünde en düşük şaşkınlığa ($7.3$) ulaşır ve bunların tümü bayt bigram temel çizgisini ($11.6$) iyileştirir; NoPE ise bu küçük iki bloklu modelde bigram düzeyinde kalır.

<!--en:4bcb9820-->
$n = 512$ uzunluğunda temsilleri aralık dışı değerlerle karşılaşan üç şema keskin biçimde bozulur: öğrenilen gömmeler eğitilmemiş satırlara ($128$–$511$) çarpar, sinüzoidal yavaş sütunlar görülmemiş değerler alır ve RoPE yönteminin düşük frekanslı çiftleri eğitim sırasında hiç görülmemiş açılara döner. ALiBi şaşkınlığı ise $9.9$ düzeyinde düz kalır. Nedenini görmek için ALiBi yönteminin dört başının $\ge 128$ uzaklıktaki anahtarlara koyduğu dikkat ağırlığı kesrini ölçüyor ve bunu $\ge 128$ uzaklıktaki tüm anahtarları maskelemekle karşılaştırıyoruz:

<!--en:9876812d-->
Bunu, eğitilmiş ALiBi ağırlıklarını kopyalayan ve $T = 512$ uzunluğunda değerlendirme yaparken $\ge 128$ uzaklıktaki tüm anahtarları kesin biçimde maskeleyen (`window=train_len`) `WindowedALiBi` ile doğrudan doğruluyoruz:

<!--en:7a33f43c-->
$\ge 128$ uzaklıktaki tüm anahtarları kaldırmak ALiBi şaşkınlığını hiç değiştirmez: dik eğimli başları uzak anahtarları zaten yok sayarken yumuşak eğimli başları 128 ötesindeki baytlardan hiçbir kazanç sağlamayan geniş bir yakınlık ağırlıklı ortalama hesaplar. Dolayısıyla düz bir dışdeğerleme eğrisi, bir şemanın uzak anahtarlarda bozulmaktan kaçındığını gösterir; onlardan mutlaka uzun menzilli bilgi çıkardığını göstermez.

<!--en:a0e5a8a0-->
### Eğitilmiş Bir Modelin Bağlamını Uzatma

<!--en:3430fec0-->
RoPE neden $L = 128$ eğitim uzunluğunun ötesinde bozulur ve onu nasıl onarabiliriz? $d_h = 32$ baş genişliği için $16$ koordinat çiftinin periyotları $2\pi / \omega_m = 2\pi \cdot 10000^{m/16}$ biçimindedir. İlk $6$ *hızlı* çift $\le 112 < 128$ periyotlu olup eğitim penceresi içinde tam dönüşlerini zaten tamamlar; kalan $10$ *yavaş* çift ise $199$ ile $35{,}000$ arasında değişen periyotlarla $n = 512$ uzunluğunda görülmemiş açısal bölgelere döner.

<!--en:16186e4c-->
*Konum aradeğerlemesi* :cite:`Chen.Wong.Chen.ea.2023`, yeni bağlam aralığını eğitilmiş $[0, 128)$ aralığına geri eşlemek için tüm açıları $128 / 512 = 1/4$ çarpanıyla ölçekler. Ancak ince ayar yapmadan hızlı çiftleri ölçeklemek, komşu baytları ayırt etmekte kullanılan yerel faz farklarını bozar. Hızlı çiftlere dokunmayıp *yalnızca* yavaş çiftleri ölçeklemek, yani *YaRN* :cite:`Peng.Quesnelle.Fan.ea.2024` ile ($b \mapsto b\, s^{d_h/(d_h - 2)}$ tabanını büyüten) *NTK duyarlı ölçeklemenin* ardındaki temel fikir, sıfır eğitim maliyetiyle dışdeğerleme şaşkınlığının büyük bölümünü geri kazandırır:

<!--en:ec44e8a7-->
Yalnızca yavaş çiftleri yeniden ölçeklemek tek bir ağırlığı bile güncellemeden 512 uzunluğundaki şaşkınlığı yaklaşık $27$ düzeyinden yaklaşık $9$ düzeyine indirir ve hedef uzunlukta yapılacak kısa bir ince ayar kalan farkı ortadan kaldırır (Alıştırma :exref:`ex_positional-information-position-interpolation`).

<!--en:30ac03ff-->
## Özet

<!--en:767d02ff-->
Maskesiz özdikkat permütasyona eşdeğişimlidir ve her $\boldsymbol{\Pi}$ belirteç permütasyonu için $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$ eşitliğini sağlar. Toplamsal konum gömmeleri (öğrenilen veya sinüzoidal) bu simetriyi girdide kırar ancak mutlak indislere bağlı içerik–konum çapraz terimleri doğurur ve eğitim uzunluğunun ötesinde bozulur. Dikkat puanlarının yalnızca $j - i$ bağıl farkına bağlı olmasını şart koşmak sorgular ve anahtarlar üzerinde dik düzlemsel döndürmeleri (*RoPE*) zorunlu kılarken *ALiBi* baş başına doğrusal bir $-m_h(i - j)$ uzaklık cezası çıkarır. Eğitim penceresinin ötesinde RoPE özellikle dalga boyları eğitim uzunluğunu aşan düşük frekanslı koordinat çiftlerinde bozulur ve yüksek frekanslı çiftlere dokunmadan bu yavaş çiftlere seçici aradeğerleme uygulamak uzun bağlam performansını geri kazandırır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:f3b22fbe-->
1. **Farklı konumlar, farklı kodlar.** $\mathbf{p}_i$, $\omega_m = 1/10000^{2m/d}$ frekanslarına sahip $d$ genişlikli :eqref:`eq_sinusoidal-def` sinüzoidal tablosunun $i$. satırı olsun.
    1. Şu eşitliği gösterin:
       $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m),$$
       buradan $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|^2$ ifadesini türetin ve her iki büyüklüğün de yalnızca $\delta$ konum farkına bağlı olduğu sonucuna varın.
    1. $\mathbf{p}_i = \mathbf{p}_{i'}$ eşitliğinin ancak her $m$ için $(i - i')\,\omega_m$ çarpımı $2\pi$ sayısının bir tam katı olduğunda sağlanabileceği ve `max_len` değeri ne olursa olsun birbirinden farklı iki tamsayı konumunun aynı satırı paylaşamayacağı sonucuna varın.
    1. En hızlı çift $2\pi$ periyotludur; bu nedenle $2\pi$ katlarına yakın tamsayı farklarda neredeyse kendini tekrar eder. Açısının bir $2\pi$ katına en çok yaklaştığı $\delta < 512$ konum farkını bulun ve artık açıyı verin. $d = 32$ için bu farktaki $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|$ değerini $\delta = 1$ noktasındaki değeriyle karşılaştırın, bu yakın tekrardaki iki konumu hangi çiftlerin birbirinden ayrı tuttuğunu belirtin ve yanıtı :numref:`subsec_pos-sinusoidal` içindeki ikili sayma yorumuyla ilişkilendirin.
   :exlabel:`ex_positional-information-distinct-positions-distinct-codes`

<!--en:0de0f84e-->
1. **Puandaki toplamsal kodlar.** :numref:`subsec_pos-sinusoidal` içindeki toplamsal kodlamayla ilk katmandaki bir baş, $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$ olmak üzere $i$ ve $j$ konumlarındaki girdileri :eqref:`eq_pos-four-terms` içindeki dört terimle puanlar.
    1. $\mathbf{J}$ düzlemin $\pi/2$ açısıyla döndürülmesi olsun. :eqref:`eq_sinusoidal-rotation` bağıntısını kullanarak $\mathbf{A}$ matrisi her frekans çifti için bir adet $a_m \mathbf{I} + b_m \mathbf{J}$ biçiminde $2 \times 2$ bloktan oluşan blok köşegen yapıda olduğunda $\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j$ konum–konum teriminin yalnızca $j - i$ farkına bağlı olduğunu gösterin. Alıştırma :exref:`ex_positional-information-distinct-positions-distinct-codes` özel olarak $\mathbf{A} = \mathbf{I}$ durumunu inceler. Ardından $\mathbf{A}$ matrisinin iki farklı frekans çiftini eşleştiren tek bir sıfırdan farklı elemanının bile bu özelliği bozduğunu gösterin.
    1. $\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j$ içerik–konum teriminin $j$ indisinin her kaydırılışında ne zaman değişmeden kalacağını belirleyin. Bu yanıtı kullanarak :numref:`subsec_pos-rope` içindeki kaydırma sınamasında toplamsal kodlamanın puan değişimini ve RoPE yönteminin neden içerik–konum terimi içermediğini açıklayın.
   :exlabel:`ex_positional-information-additive-codes`

<!--en:b50c4679-->
1. [code] **Dışdeğerlemenin bozulduğu yer.** :numref:`subsec_pos-experiment` içindeki 512 bağlam uzunluğuna ait şaşkınlıklar her dizinin tüm konumları üzerinden kayıp ortalamasını alır.
    1. Beş modelin her birinde 512 uzunluğundaki bir dizinin 0 ile 127 arasındaki konumlarına ait logitlerin, yalnızca ilk 128 belirteçten hesaplanan logitlerle kayan nokta yuvarlama hatasına kadar uyuştuğunu sayısal olarak kontrol edin. `TinyCharLM` modelinin hangi iki özelliği bunu her şema için garanti eder?
    1. Beş model için 512 uzunluğundaki dizilerin her konumunda doğrulama kaybını hesaplayın, 16 konumluk pencereler üzerinden ortalamasını alın ve konuma karşı çizin. Her şemada eğri 128 konumunun altında koruduğu düzeyden nerede ayrılır ve kayıp 128 konumunda ani bir sıçrama mı yapar yoksa kademeli olarak mı büyür?
    1. `attend` metodunu geçersiz kılan bir alt sınıfta nedensel maskeye bir bant kısıtı ekleyerek `models['rope']` modelinin her sorgusunu kendisi dahil en son 128 anahtarla sınırlandırın, eğitilmiş ağırlıkları bu modele kopyalayın ve ölçümü tekrarlayın. 128 konumunun ötesindeki pencereli eğriyi bu konumun altındaki penceresiz eğriyle karşılaştırın. 127 ötesindeki konum farkları, RoPE yönteminin 512 bağlamındaki bozulmasını açıklar mı?
   :exlabel:`ex_positional-information-where-extrapolation-fails`

<!--en:dcdade14-->
1. **Simetriyi koruyan ek girdiler.** ● İspattaki $\mathbf{S}$ puan matrisine softmax öncesinde sabit bir $\mathbf{B} \in \mathbb{R}^{n \times n}$ matrisinin eklendiğini ve böylece özdikkat katmanının (:numref:`sec_multihead-attention`) $\mathrm{softmax}(\mathbf{S} + \mathbf{B})\, \mathbf{X}\mathbf{W}_v$ ifadesini hesapladığını varsayın.
    1. $\boldsymbol{\Pi}^\top \mathbf{B}
       \boldsymbol{\Pi} = \mathbf{B}$ koşulunu sağlayan her $\boldsymbol{\Pi}$ permütasyon matrisi için önermenin geçerliliğini koruduğunu gösterin.
    1. Bu koşulu tüm permütasyonlar için sağlayan tüm $\mathbf{B}$ matrislerini bulun ve her birinin dikkat ağırlıklarını nasıl değiştirdiğini açıklayın.
    1. Nedensel maske olmadan :eqref:`eq_alibi-def` içindeki ALiBi ek girdisi simetrik olarak $B_{ij} = -m_h\,|i - j|$ biçimine genişler. Bu matrisi koruyan permütasyonları belirleyin ve bu ek girdiyi alıp başka hiçbir konumsal sinyal almayan maskesiz bir katman için sonucun ne anlama geldiğini ifade edin. :eqref:`eq_alibi-def` içindeki nedensel ALiBi yönteminin bu simetriyi neden paylaşmadığını açıklayın.

<!--en:2d2411b9-->
1. **RoPE içinde konum farkı tercihi.** ● Bir $\mathbf{q}$ sorgusunu ve bir $\mathbf{k}$ anahtarını :eqref:`eq_rope-def` bağıntısının etki ettiği iki boyutlu $d_h/2$ adet $\mathbf{q}^{(m)},
   \mathbf{k}^{(m)} \in \mathbb{R}^2$ çiftine bölün ve $\delta = j - i$, $j$ anahtar konumunun $i$ sorgu konumuna göre farkı olsun.
    1. :eqref:`eq_rope-goal` ile verilen RoPE puanının
       $$\sum_{m=0}^{d_h/2-1} \|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\| \cos(\delta\,\omega_m - \psi_m),$$
       toplamına eşit olduğunu gösterin; burada $\psi_m$, $\mathbf{k}^{(m)}$ vektöründen $\mathbf{q}^{(m)}$ vektörüne olan açıdır (:numref:`fig_rope-rotation` içindeki $\varphi$ açısının ters işaretlisi).
    1. Her çiftin en büyük katkısını bir önceki belirteç olan $\delta = -1$ farkında vermesini sağlayacak $\psi_m$ açılarını seçin. Tüm $\|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\|$ çarpımları $c$ değerine eşitken puanın $\delta$ değişkeninin bir fonksiyonu olarak $d_h$ genişlikli bir sinüzoidal tablo için Alıştırma :exref:`ex_positional-information-distinct-positions-distinct-codes` içindeki $\mathbf{p}_i^\top
       \mathbf{p}_{i+\delta}$ iç çarpımının kaydırılmış bir kopyasının $c$ katı olduğunu gösterin.
    1. $d_h = 32$ seçin ve $\delta = -127, \ldots, 0$ farklarına dikkat yönelten 127 konumundaki sorguyu ele alın. $1/\sqrt{d_h}$ çarpanı $c$ içine soğurulmuş olmak üzere dikkat logitleri bu puanlara eşit olsun. $-1$ farkının softmax ağırlığının yarısını aldığı $c$ değerini bulun ve onunla en güçlü biçimde yarışan konum farklarını belirleyin. $-1$ noktasındaki puan ile komşularındaki puanlar arasındaki farkı hangi çiftler belirler?
   :exlabel:`ex_positional-information-offset-preference-rope`

<!--en:317a171f-->
1. [extended] **Konum aradeğerlemesi.** ● :numref:`subsec_pos-context-extension` sonundaki kod hücresi eğitilmiş RoPE modellerinin açılarını hiçbir eğitim yapmadan yeniden ölçekler. Bu problem söz konusu sonucu açıklar, NTK duyarlı ölçeklemenin taban değişikliğini ekler ve reçeteyi bir ince ayarla tamamlar.
    1. 0 ile 127 arasındaki eğitim farkları içinde tam bir dönüşü tamamlayan bir çiftin, daha uzun bir farkın ürettiği her açıyla mod $2\pi$ anlamında $\omega_m/2$ yakınlığı içinde zaten karşılaşmış olduğunu gösterin. $d_h = 32$ için yeniden ölçeklemeden önce, $128/512$ oranında tekdüze yeniden ölçeklemeden sonra ve yalnızca periyodu 128 konumu aşan çiftlerin yeniden ölçeklenmesinden sonra $-1$ farkındaki puan ile komşularındaki puanlar arasında Alıştırma :exref:`ex_positional-information-offset-preference-rope` kapsamında tanımlanan farkı hesaplayın. Sonucu hücredeki 128 bağlam uzunluğuna ait şaşkınlıklarla ilişkilendirin.
    1. $b' = b\, s^{d_h/(d_h-2)}$ tabanının $\omega_0$ frekansını değiştirmeden bıraktığını ve $\omega_{d_h/2-1}$ frekansını $s$ sayısına böldüğünü gösterin. $s = 4$ için `models['rope']` modelinin `rope_base` özniteliğini bu tabana ayarlayın, eğitim yapmadan 128, 256 ve 512 uzunluklarında değerlendirin ve hücredeki iki yeniden ölçeklemeyle karşılaştırın.
    1. Hücredeki iki yeniden ölçeklemenin her biriyle, her seferinde eğitilmiş `models['rope']` modelinin bir kopyasından başlayarak `d2l.WikiText103(batch_size=16, num_steps=512)` üzerinde 512 bağlam uzunluğunda birkaç yüz adımlık ince ayar yapın. Modelleri 128, 256 ve 512 uzunluklarında yeniden değerlendirin ve aynı uzunluklarda ölçeklenmemiş modelle ve :numref:`subsec_pos-experiment` deneyindeki ALiBi modeliyle karşılaştırın.
   :exlabel:`ex_positional-information-position-interpolation`

<!--en:b1c6e1ed-->
[Tartışmalar](https://d2l.discourse.group/t/36771)

<!--en:5b235496-->
Konumsal Bilgi: Sinüzoidal, Öğrenilen, RoPE ve ALiBi<br>**permütasyona eşdeğişim · mutlak gömmeler · döner gömmeler (RoPE) · ALiBi ve NoPE · uzunluk dışdeğerlemesi**

<!--en:7169724b-->
::: {.slide title="Özdikkat Tek Başına Neden Sözcük Sırasına Kördür?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:04bc160b-->
- **Sıra körlüğü:** *"dog bites man"* ve *"man bites dog"* tümceleri aynı üç sözcüğü içerir; maskesiz özdikkatten geçirildiklerinde yalnızca konumları yer değiştirmiş bire bir aynı çıktı vektörlerini üretirler.

<!--en:7ffa190c-->
- **Uzunluk dışdeğerlemesi güçlüğü:** Küçük GPT-2 gibi modeller $1{,}024$ konum vektöründen oluşan sabit bir arama tablosu öğrenir; $1{,}025$ numaralı belirtecin eğitilmiş hiçbir temsili yoktur.

<!--en:75d51c34-->
- **Hedefimiz:** Bağıl uzaklığı koruyan ve eğitim bağlam uzunluğunun ötesine genelleşen konumsal bilgi eklemek.

<!--en:5339050d-->
::: {.slide title="Teorem: Maskesiz Özdikkat Eşdeğişimlidir"}

<!--en:2eb43f08-->
[Permütasyon Simetrisi]{.kicker}

<!--en:8d858e88-->
- **Permütasyona eşdeğişim:** Herhangi bir $n \times n$ boyutlu $\boldsymbol{\Pi}$ permütasyon matrisi ($\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$) için:
  $$f(\boldsymbol{\Pi}\mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$$

<!--en:4d6468e6-->
- **Dört adımlı mekanizma:** Satır bazındaki izdüşümler $\boldsymbol{\Pi}$ ile değişmelidir, puanlar $\boldsymbol{\Pi}\mathbf{S}\boldsymbol{\Pi}^\top$ biçiminde dönüşür, satır bazındaki softmax $\boldsymbol{\Pi}\mathbf{A}\boldsymbol{\Pi}^\top$ yapısını korur ve $\boldsymbol{\Pi}\mathbf{V}$ ile çarpım $\boldsymbol{\Pi}^\top\boldsymbol{\Pi} = \mathbf{I}$ üzerinden sadeleşir.

<!--en:06011a8a-->
- **Derinlik değişmezliği:** İstendiği kadar maskesiz dikkat ve MLP katmanını üst üste dizmek permütasyona eşdeğişimi korur.

<!--en:916900c4-->
::: {.slide title="Permütasyona Eşdeğişimi Kodda Doğrulama"}

<!--en:7484a6ca-->
[Deneysel Kontrol]{.kicker}

<!--en:5b455e43-->
$8$ rastgele belirteç vektörünü rastgele bir permütasyondan önce ve sonra $4$ başlı bir `MultiHeadAttention` katmanından geçirmek `float32` yuvarlama hatasına kadar özdeş çıktılar üretir:

<!--en:0a33d6a6-->
Bir **nedensel maske**, $i$ sorgusu kendisinden önceki $i + 1$ konum üzerinden ortalama aldığı için konum vektörleri olmadan bile (**NoPE**) permütasyon simetrisini kırar.

<!--en:be01a357-->
::: {.slide title="Mutlak Konum Gömmeleri: Öğrenilen Tablolar"}

<!--en:542058a6-->
[Mutlak Kodlamalar]{.kicker}

<!--en:5b60b768-->
- **Girdide simetriyi kırma:** Her $\mathbf{x}_i$ belirtecine bir $\mathbf{p}_i \in \mathbb{R}^d$ konum vektörü ($\mathbf{P}$ matrisinin $i$. satırı) eklemek eşdeğişimi bozar:
  $$\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq \boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$$

<!--en:832853f3-->
- **Öğrenilen konum tabloları (BERT, GPT-2):** $\mathbf{P} \in \mathbb{R}^{L_{\max} \times d}$ matrisini serbest bir parametre matrisi olarak ele alır.

<!--en:d32a8900-->
- **Sıfır gradyanlı dışdeğerleme başarısızlığı:** $L = 128$ uzunluğunda eğitildiğinde $128, \ldots, L_{\max}-1$ satırları sıfır gradyan alır ve rastgele gürültü olarak kalır.

<!--en:7107bb2b-->
::: {.slide title="Frekanslar Boyunca Sinüzoidal Konumsal Kodlamalar"}

<!--en:385c3c56-->
[Belirlenimci Mutlak Kodlar]{.kicker}

<!--en:07d2de36-->
- Vaswani vd. (2017), $\mathbf{P} \in \mathbb{R}^{n \times d}$ matrisinin $i$. satırını geometrik aralıklı $d/2$ adet $\omega_m = 10000^{-2m/d}$ frekansındaki sinüs ve kosinüslerle doldurur:
  $$p_{i, 2m} = \sin(i\,\omega_m)$$
  $$p_{i, 2m+1} = \cos(i\,\omega_m)$$

<!--en:a76addc7-->
- **Geometrik dalga boyları:** $2\pi / \omega_m$ periyotları $2\pi \approx 6.28$ belirteçten ($m = 0$) $2\pi \times 10^4$ belirtece ($d = 32$ için $m = d/2 - 1$ noktasında yaklaşık $35{,}000$) doğru ilerler.

<!--en:a9bd3a1d-->
::: {.slide title="Sürekli İkili Sayaç Olarak Sinüzoitler"}

<!--en:50843f62-->
[Çok Ölçekli Geometri]{.kicker}

<!--en:5d4fefb7-->
- **Sürekli ikili sayaç:** İkili tabanda en düşük anlamlı bit her adımda, bir sonraki her $2$ adımda, bir sonraki ise her $4$ adımda bir yön değiştirir. Sinüzoidal sütun çiftleri aynı işlemi birim çember üzerinde pürüzsüz biçimde yapar.

<!--en:ca38b7ce-->
- **Yalnızca konum farkına bağlı iç çarpım:** İki sinüzoidal satır arasındaki nokta çarpımı yalnızca aralarındaki bağıl $\delta$ farkına bağlıdır:
  $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m)$$

<!--en:5769ecc9-->
::: {.slide title="2×2 Düzlemsel Döndürmeler Olarak Konum Kaydırmaları"}

<!--en:1c761583-->
[Trigonometrik Kaydırma Özdeşliği]{.kicker}

<!--en:0920a24c-->
- **Doğrusal konum farkı operatörü:** Açı toplama özdeşlikleri gereği $i \mapsto i + \delta$ kaydırması *yalnızca* $\delta$ farkına bağlı bir $2 \times 2$ döndürme uygular:
  $$\begin{bmatrix} \cos(\delta \omega_m) & \sin(\delta \omega_m) \\ -\sin(\delta \omega_m) & \cos(\delta \omega_m) \end{bmatrix} \begin{bmatrix} \sin(i \omega_m) \\ \cos(i \omega_m) \end{bmatrix} = \begin{bmatrix} p_{i+\delta, 2m} \\ p_{i+\delta, 2m+1} \end{bmatrix}$$

<!--en:0a82d622-->
- **Bağıl farklar $\mathbf{P}$ içinde yaşar:** Her $m$ frekans çifti için $i + \delta$ konumundaki kod, $i$ konumundaki kodun sabit bir doğrusal döndürmesidir.

<!--en:b6e30302-->
::: {.slide title="Konum Vektörlerini Toplamak Puanı Neden Kirletir?"}

<!--en:80cb6803-->
[Dört Terimli Açılım]{.kicker}

<!--en:e5f0f791-->
- $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$ ile **$(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$ çarpımını açmak** dört çift doğrusal terim üretir.

<!--en:4883efba-->
- **Mutlak çapraz terim eşleşmesi:** $\mathbf{x}_i^\top \mathbf{A}\,\mathbf{p}_j$ ve $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{x}_j$ çapraz terimleri belirteç içeriğini doğrudan *mutlak* konum vektörleriyle eşleştirir ve $i$ ile $j$ birlikte kaydırıldığında değişir.

<!--en:5edffb21-->
- **Frekanslar arası karışma:** $\mathbf{A}$ matrisi farklı frekans çiftlerini karıştırdığında $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{p}_j$ terimi bile kaydırma değişmezliğini kaybeder.

<!--en:3d021a65-->
::: {.slide title="Bağıl Konum Farkı Değişmezliğinden RoPE Türetimi"}

<!--en:973e861d-->
[Döner Konum Gömmeleri (RoPE)]{.kicker}

<!--en:07b02b83-->
**Döner konum gömmeleri** (Su vd., 2021), $\mathbf{p}_i$ vektörünü $\mathbf{x}_i$ üzerine eklemek yerine her iç çarpım yalnızca $j - i$ farkına bağlı kalsın diye sorguları ve anahtarları $\mathbf{R}_i$ matrisleriyle *çarpımsal* olarak dönüştürür:

<!--en:766f7427-->
- **1. Sıfırda birim matris ($i = j = 0$):** $\mathbf{R}_0^\top \mathbf{R}_0 = \mathbf{R}_0$ olur; tam kerte koşulu $\mathbf{R}_0 = \mathbf{I}$ eşitliğini zorunlu kılar.

<!--en:73702c1b-->
- **2. Diklik ($i = j$):** $\mathbf{R}_i^\top \mathbf{R}_i = \mathbf{R}_0 = \mathbf{I}$ olduğundan her $\mathbf{R}_i$ diktir ve sorgu/anahtar normlarını korur.

<!--en:220abbf2-->
- **3. Grup homomorfizması:** $\mathbf{R}_{-i} = \mathbf{R}_i^\top$ ve $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$ bağıntıları $\mathbf{R}_i = \mathbf{R}_1^i$ yapısını ($2 \times 2$ düzlemsel döndürmelere ayrışan tek bir $\mathbf{R}_1$ dik üretecinin kuvvetleri) zorunlu kılar.

<!--en:adbef69c-->
::: {.slide title="RoPE: Blok Köşegen 2×2 Düzlemsel Döndürmeler"}

<!--en:1f4fdb09-->
[RoPE Geometrisi]{.kicker}

<!--en:03977158-->
- $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_h}$ vektörlerini $d_h/2$ adet $(2m, 2m+1)$ koordinat çiftine bölün ve $i$ konumundaki $m$ çiftini $\omega_m = 10000^{-2m/d_h}$ olmak üzere $i\,\omega_m$ açısıyla döndürün:
  $$R(i\omega_m) = \begin{bmatrix} \cos(i\omega_m) & -\sin(i\omega_m) \\ \sin(i\omega_m) & \cos(i\omega_m) \end{bmatrix}$$

<!--en:cdc192dd-->
- **Kaydırma değişmezliği:** Her iki konumu $+3$ kaydırmak $\mathbf{q}$ ve $\mathbf{k}$ vektörlerini bire bir aynı $3\omega_m$ açısıyla döndürerek aralarındaki açıyı ve nokta çarpımlarını değiştirmeden bırakır.

<!--en:efdf3e51-->
- **Değerler döndürülmez:** Yalnızca sorgular ve anahtarlar döndürülür; böylece değer vektörleri kaydırmaya karşı değişmez kalır.

<!--en:7456c787-->
![RoPE her 2B öznitelik çiftini konumla orantılı bir açıyla döndürerek kaydırmalar altında bağıl açıları korur.](../img/mdl-attention-rope-rotation.svg){.nostretch width=100%}

<!--en:fce52cc3-->
::: {.slide title="RoPE Gerçekleştirimi ve Kaydırma Değişmezliğini Sınama"}

<!--en:8e3495db-->
[Kod ve Doğrulama]{.kicker}

<!--en:a2f437e0-->
- `rope` fonksiyonu çift (`0::2`) ve tek (`1::2`) koordinatları ayırır, `x.dtype` tipine dönüştürülen `float32` açılarıyla $2 \times 2$ döndürmeyi uygular ve çiftleri yeniden iç içe dizer.

<!--en:60825335-->
- Tüm $32$ konumu $1$, $17$ veya $480$ birim kaydırmak RoPE puanlarını yalnızca `float32` yuvarlama hatası ($\sim 10^{-6}$ ile $10^{-5}$ arası) kadar değiştirirken toplamsal sinüzoidal puanlar $2.7$ kadar değişir.

<!--en:12c12710-->
::: {.slide title="Uzaklık Cezaları (ALiBi) ve Yalnızca Maske (NoPE)"}

<!--en:a58c6a2f-->
[Alternatif Şemalar]{.kicker}

<!--en:97ca71f3-->
- **ALiBi (Press vd., 2022):** $h$ başındaki softmax öncesi nedensel puanlardan doğrusal bir uzaklık cezası çıkarır:
  $$\mathrm{score}_{ij}^{(h)} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \quad m_h = 2^{-8h/H}$$

<!--en:f7b00ff2-->
- **Çok ufuklu eğimler:** Dik eğimli başlar ($m_1 = 1/4$) yerel bağlama odaklanırken yumuşak eğimli başlar ($m_4 = 1/256$) geniş ölçekte toplama yapar.

<!--en:6642e74d-->
- **NoPE (Kazemnejad vd., 2023):** Simetriyi kırmak için yalnızca ($i$ konumunda $i + 1$ anahtarı görünür kılan) nedensel maskeye dayanır.

<!--en:d2cd6ea1-->
::: {.slide title="TinyCharLM İçinde Beş Konumsal Şema"}

<!--en:d1dbc8f7-->
[Deneysel Mimari]{.kicker}

<!--en:02e9aeb1-->
- **Kıyaslama modeli (`TinyCharLM`):** WikiText-103 üzerinde $n = 128$ uzunluğunda eğitilen iki bloklu, yalnızca dikkate dayalı bayt dil modeli ($d = 128, H = 4, d_h = 32$, bağlı çıktı başı).

<!--en:206e2518-->
- **Girdi şemaları (`learned`, `sinusoidal`):** `embed(X)` içinde konum vektörlerini bir kez ekler.

<!--en:4bb9935a-->
- **Dikkat katmanı şemaları (`rope`, `alibi`, `none`):** Gömmelere dokunmaz ve her bloğun `attend` çağrısı içinde etki eder.

<!--en:f19504de-->
::: {.slide title="embed, alibi ve attend Fonksiyonlarını Gerçekleştirme"}

<!--en:0b473ed6-->
[TinyCharLM Gerçekleştirimi]{.kicker}

<!--en:285cd9c6-->
RoPE her blokta `q` ve `k` tensörlerini döndürür; ALiBi puanlara `-m_h * (i - j)` ek girdisini ekler:

<!--en:aebe575f-->
::: {.slide title="Kısa Eğit (128), Uzun Sına (128, 256, 512)"}

<!--en:4934aaaa-->
[Dışdeğerleme Kıyaslaması]{.kicker}

<!--en:4e1116ab-->
Her şemanın $3$ rastgele tohumunu $n = 128$ bağlamında $3{,}000$ AdamW adımı boyunca eğittikten sonra $n \in \{128, 256, 512\}$ pencereleri halinde yeniden gruplanmış özdeş WikiText-103 baytları üzerinde doğrulama bayt şaşkınlığını değerlendiriyoruz:

<!--en:d504b150-->
::: {.slide title="Aralık İçi ve Aralık Dışı Şaşkınlık Çözümlemesi"}

<!--en:de1bc839-->
[Dışdeğerleme Neden Başarısız Olur?]{.kicker}

<!--en:f8f859e3-->
Nedensel maskeleme toplam pencere uzunluğundan bağımsız olarak $0 \ldots 127$ konumlarının özdeş logitler hesaplamasını sağladığından $n \in \{256, 512\}$ uzunluklarındaki her şaşkınlık artışı $\ge 128$ konumlarından kaynaklanır:

<!--en:0f2a51f8-->
- **RoPE aralık içinde kazanır ($n = 128$ için $7.3$) ancak $512$ uzunluğunda bozulur ($\approx 27$):** Saf konum farkı döndürmeleri eğitim penceresi içinde en güçlü tümevarımsal yanlılığı verir ancak $> 127$ farklarda düşük frekanslı çiftler eğitimde hiç görülmemiş açısal dilimlere döner.

<!--en:041727e7-->
- **Öğrenilen ($9.6 \to 20$–$25$) ve sinüzoidal ($\approx 9.7 \to \approx 15.5$):** Öğrenilen gömmeler eğitilmemiş rastgele $128 \ldots 511$ satırlarına çarpar; sinüzoidal yavaş sütunlar ise içerik–konum çapraz terimleriyle çelişen yeni değer bileşimleri alır.

<!--en:b7f585cf-->
- **NoPE bayt bigram temel çizgisinde takılır ($11.6$):** Açık bir konum kodu olmadan iki bloklu, yalnızca dikkate dayalı bir model neredeyse tamamen artık akıştaki mevcut bayttan tahmin yapar.

<!--en:7b6c3b50-->
::: {.slide title="Tuzak: Düz Şaşkınlık Uzun Menzilli Kullanım Demek midir?"}

<!--en:866a7db4-->
[Pencere Ötesinde ALiBi İncelemesi]{.kicker}

<!--en:6ba9a296-->
ALiBi şaşkınlığı $n = 128$ ile $n = 512$ arasında $\approx 9.9$ düzeyinde tamamen düz kalır. ALiBi gerçekten $\ge 128$ konum gerideki baytlardan yararlı bilgi mi çıkarır, yoksa onları yalnızca görmezden mi gelir?

<!--en:2fe4c0bc-->
**Tanılayıcı not:** $\ge 128$ uzaklıktaki tüm anahtarları kesin biçimde maskelemek (`WindowedALiBi`), ALiBi yönteminin $512$ uzunluğundaki şaşkınlığını değiştirmeden bırakır ($9.9$). Dik başlar ($1, 2$) $128$ ötesine $0.000$ ağırlık verirken yumuşak başlar ($3, 4$) geniş bir yakınlık ortalaması hesaplar. Düz bir dışdeğerleme eğrisi, şemanın uzak anahtarlarda *bozulmaktan kaçındığını* gösterir; onlardan bilgi *getirdiğini* göstermez.

<!--en:b42514ca-->
::: {.slide title="RoPE Neden Bozulur: Hızlı ve Yavaş Frekans Çiftleri"}

<!--en:ef8b95ed-->
[Frekans Ayrışımı]{.kicker}

<!--en:92dc3930-->
- **6 hızlı çift ($m = 0 \ldots 5$, periyotlar $\le 112 < 128$):** $128$ baytlık eğitim penceresi içinde tam $2\pi$ dönüşlerini tamamlar; $400$ konum farkındaki her açı mod $2\pi$ anlamında zaten görülmüştür.

<!--en:e41f760c-->
- **10 yavaş çift ($m = 6 \ldots 15$, periyotlar $199$ ile $35{,}000 > 128$ arası):** $n = 512$ uzunluğunda görülmemiş açısal bölgelere dönerek QK nokta çarpımlarını bozar.

<!--en:cdda6d8a-->
- **Seçici yavaş çift ölçeklemesi:** Hızlı çiftleri yerel bayt fazlarını koruyacak biçimde $1.0$ ölçeğinde tutar ve yalnızca yavaş çiftleri $128/512 = 0.25$ ile ölçekler.

<!--en:821a05f7-->
::: {.slide title="Yavaş Çiftleri Ölçekleyerek Sıfır Örnekli Bağlam Uzatma"}

<!--en:880d147a-->
[Seçici Aradeğerleme]{.kicker}

<!--en:4e52af0e-->
$6$ hızlı çifte dokunmayıp (`scale = 1.0`) *yalnızca* $10$ yavaş çifti $128/512 = 0.25$ ile çarpmak, **tek bir model ağırlığını bile güncellemeden** $512$ uzunluğundaki şaşkınlığı $\approx 27$ düzeyinden $\approx 9$ düzeyine onarır:

<!--en:d280c1fc-->
İnce ayar yapmadan tüm çiftleri (`all pairs`) tekdüze ölçeklemek her bağlam uzunluğunda yerel bayt çözünürlüğünü mahvederken ($\sim 40\text{--}41$ şaşkınlık, bigramdan bile kötü) seçici yavaş çift ölçeklemesi yerel fazları korur ve yalnızca dağılım dışı yavaş açıları sıkıştırır.

<!--en:62ac33bb-->
::: {.slide title="Üretim Reçeteleri: YaRN ve NTK Duyarlı Ölçekleme"}

<!--en:5ab26556-->
[Uzun Bağlamlı LLM Mühendisliği]{.kicker}

<!--en:6fc3f2cc-->
Modern açık ağırlıklı dil modelleri yakından ilişkili iki frekans ölçekleme tekniği kullanarak RoPE bağlamlarını $4\text{K}$/$8\text{K}$ düzeyinden $128\text{K}+$ düzeyine uzatır:

<!--en:5704506c-->
- **NTK duyarlı taban ölçeklemesi:** $s = L_{\textrm{new}} / L_{\textrm{train}}$ bağlam uzatma çarpanı için $b = 10000$ RoPE tabanını $b' = b \cdot s^{d_h / (d_h - 2)}$ ile değiştirir.
  - İlk çift olan $m = 0$ yerel çözünürlüğü koruyarak $\omega_0 = (b')^0 = 1$ radyan/belirteç frekansını sabit tutar.
  - En yavaş çift olan $m = (d_h - 2)/2$ frekansını $(b'/b)^{(d_h-2)/d_h} = s$ çarpanına bölerek $s$ kat daha uzun bağlamı eğitilmiş açısal yayının içine sığdırır.

<!--en:6d49bda8-->
- **YaRN (Yet another RoPE extensioN, Peng vd., 2024):** Hızlı frekansları değiştirmeden tutar ($\text{scale} = 1$), yavaş frekanslara doğrusal aradeğerleme uygular ($\text{scale} = 1/s$), ara frekansları pürüzsüz bir rampayla harmanlar ve bir softmax sıcaklık ölçeği uygulayıp ardından kısa bir ince ayar yapar.

<!--en:2c379d9a-->
::: {.slide title="Kavram Kontrolü: Simetri, RoPE ve Dışdeğerleme"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:fbc3c5d2-->
Konumsal kodlamalar ve bağlam uzatma konusundaki kavrayışınızı sınayın:

<!--en:b47fd322-->
1. **RoPE içinde bağıl açı:** $m = 0$ çifti $\omega_0 = 1\text{ rad/token}$ hızıyla döner. Bir sorgu ve anahtar döndürülmemiş özdeş $0$ numaralı çift vektörlerini paylaşıyorsa sorgu $i = 3$ ve anahtar $j = 5$ konumundayken $0$ numaralı çift vektörlerini hangi açı ayırır? Peki $i = 1{,}003$ ve $j = 1{,}005$ olduğunda ne olur?

<!--en:0dc7c8f7-->
2. **Toplamsal çapraz terimler:** $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$ ifadesinde her iki belirteci de $+17$ konum kaydırdığımızda ($i \mapsto i+17$, $j \mapsto j+17$) hangi terimler değişir?

<!--en:463de279-->
3. **NTK duyarlı taban hesabı:** $d_h = 64$ genişlikli bir başı $b = 10{,}000$ tabanından başlayarak NTK duyarlı ölçeklemeyle $4\text{K}$ belirteçten $16\text{K}$ belirtece ($s = 4$) uzatmak için yeni $b'$ tabanı ne olmalıdır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:2f75b359-->
1. **Her iki durumda da $2\text{ radians}$** ($(5 - 3)\omega_0 = (1005 - 1003)\omega_0 = 2$). Açıyı ve nokta çarpımını yalnızca $j - i$ bağıl farkı etkiler.

<!--en:464c366f-->
2. **İçerik–konum çapraz terimleri** $\mathbf{x}_i^\top\mathbf{A}\mathbf{p}_j$ ve $\mathbf{p}_i^\top\mathbf{A}\mathbf{x}_j$ ($\mathbf{A}$ matrisi $2 \times 2$ ölçekli döndürmelerden oluşan blok köşegen yapıda değilse $\mathbf{p}_i^\top\mathbf{A}\mathbf{p}_j$ terimi de değişir).

<!--en:88789151-->
3. **$b' = 10{,}000 \times 4^{64/62} \approx 41{,}826$**; bu seçim $\omega_0 = 1$ frekansını sabit tutarken en yavaş frekans olan $\omega_{31}$ değerini $4$ sayısına böler.

<!--en:963d3627-->
::: {.slide title="Özet: Dikkatte Konumsal Bilgi"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:037bce8a-->
| Şema | Ekleme kuralı | Bağıl farka değişmez mi? | Aralık içi şaşkınlık ($128$) | Dışdeğerleme şaşkınlığı ($512$) | Temel güçlü yön ve sınırlılık |

<!--en:771888a7-->
| **NoPE** | Yalnızca $j \le i$ nedensel maskesi | Yok | $\approx 11.7$ | $\approx 11.8$ | Sıfır ek yük, ancak sığ modellerde zayıf konum çözünürlüğü |

<!--en:037bbfdf-->
| **Öğrenilen** | $\mathbf{x}_i + \mathbf{p}_i$ (eğitilebilir tablo) | Hayır | $9.6$ | $20$–$25$ | Aralık içinde yalın ve esnek; $\ge L_{\textrm{train}}$ satırları sıfır gradyan alır |

<!--en:aa6ceb2c-->
| **Sinüzoidal** | $\mathbf{x}_i + \mathbf{p}_i/\sqrt{d}$ (sabit sinüsler) | Hayır (çapraz terimler) | $\approx 9.7$ | $\approx 15.5$ | Parametresiz sayaç; toplamsal çapraz terimler kaydırmada bozulur |

<!--en:c5d3ea58-->
| **ALiBi** | $s_{ij} - m_h(i - j)$ | Evet | $\approx 10$ | **$9.9$** | Yakınlık yanlılığıyla düz dışdeğerleme; uzak anahtarları bastırır |

<!--en:e797bed4-->
| **RoPE** | $(\mathbf{R}_i\mathbf{q}_i)^\top(\mathbf{R}_j\mathbf{k}_j) = \mathbf{q}_i^\top\mathbf{R}_{j-i}\mathbf{k}_j$ | **Evet (tam eşleşme)** | **$7.3$** | $\approx 27 \to \mathbf{\approx 9}^*$ | Aralık içinde en iyi kalite; $*$yavaş çift / YaRN ölçeklemesi uzun bağlamı onarır |
