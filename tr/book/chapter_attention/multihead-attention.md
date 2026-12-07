<!--en:400213f5-->
# Özdikkat ve Çoklu Başlar

<!--en:cc5898f1-->
:numref:`sec_attention-scoring-functions` içindeki örneklerde sorgular bir diziden, anahtarlar ve değerler ise başka bir diziden geliyordu. Yalnızca kod çözücüden oluşan bir dil modelinde tek bir dizi vardır: her belirteci bağlamlandırmak için sorguların, anahtarların ve değerlerin tamamı bizzat bu dizinin kendisinden türetilmelidir.

<!--en:8d797dd7-->
*"Alice gave Bob the book"* tümcesini ele alalım. *gave* sözcüğünü yorumlamak; vereni (*Alice*), alıcıyı (*Bob*) ve nesneyi (*book*) belirlemeyi gerektirir. *Özdikkatte* :cite:`Cheng.Dong.Lapata.2016,Lin.Feng.Santos.ea.2017,Vaswani.Shazeer.Parmar.ea.2017` her belirteç kendi temsilini bir sorguya, bir anahtara ve bir değere izdüşürerek *gave* sözcüğünün tümcedeki diğer sözcükleri sorgulamasına ve değerlerini toplamasına olanak tanır.

<!--en:1a0dcb62-->
Ne var ki tek bir dikkat araması sorgu başına yalnızca *tek* bir olasılık dağılımı üretir ve harmanlanmış tek bir vektör döndürür. Bir belirteç birden fazla ayrı argümanı tek bir ortalamaya çökertmeden nasıl geri getirebilir? Önce beş sözcüklü tümcemiz üzerinde özdikkatin tek bir başını adım adım izleyecek, ardından tek bir başın iki bağımsız değeri neden kurtaramadığını gösteren bilgi kuramsal bir alt sınır kanıtlayacak ve son olarak *çok başlı dikkati* ile *gruplu sorgu dikkatini* (GQA) inşa edeceğiz.

<!--en:0c2e5121-->
## Özdikkat

<!--en:3f14d969-->
Özdikkatte her bir $\mathbf{x}_i \in \mathbb{R}^d$ belirteç temsili ($\mathbf{X} \in \mathbb{R}^{n \times d}$ matrisinin $i$. satırı), öğrenilen $\mathbf{W}_q, \mathbf{W}_k \in
\mathbb{R}^{d \times d_h}$ ve $\mathbf{W}_v \in \mathbb{R}^{d \times d_v}$ doğrusal izdüşümleri aracılığıyla üç ayrı rol üstlenir: $\mathbf{x}_i\mathbf{W}_q$ *sorgusu* belirtecin ne aradığını, $\mathbf{x}_i\mathbf{W}_k$ *anahtarı* diğer sorgulara ne sunduğunu ve $\mathbf{x}_i\mathbf{W}_v$ *değeri* seçildiğinde döndürülecek içeriği belirler. Ölçeklendirilmiş nokta çarpımı dikkatinin uygulanması $d_h$ genişliğinde bir dikkat *başı* üretir:

<!--en:2f2a914f-->
### Tek Tümce Üzerinde Tek Baş

<!--en:e3e04557-->
:eqref:`eq_self-attention` ifadesini somut olarak izlemek için *"Alice gave Bob the book"* tümcesindeki her sözcüğü, 4 boyutlu one-hot dilbilgisel rolü (kişi, eylem, nesne veya işlev sözcüğü) ile 5 boyutlu one-hot sözcük kimliğini bitiştiren 9 boyutlu bir vektörle temsil edelim. $\mathbf{W}_q$ ve $\mathbf{W}_k$ matrislerini yalnızca 4 boyutlu rolü $d_h = 2$ boyuta okuyacak biçimde, $\mathbf{W}_v$ matrisini ise 5 boyutlu sözcük göstergesini çıkaracak biçimde ayarlayalım:

<!--en:23607dad-->
| rol | sorgu | anahtar |

<!--en:18adebdb-->
| kişi (Alice, Bob) | $(1, -1)$ | $(1, 1)$ |

<!--en:1081ffe0-->
| eylem (*gave*) | $(1, 1)$ | $(1, -1)$ |

<!--en:e4a3936a-->
| nesne (book) | $(1, -1)$ | $(1, 1)$ |

<!--en:d3658a0d-->
| işlev sözcüğü ("the") | $(0, 0)$ | $(0, 0)$ |

<!--en:a236f130-->
*gave* için $(1, 1)$ sorgusu her adın $(1, 1)$ anahtarıyla $2$, *gave* ve *"the"* ile $0$ nokta çarpımı verir. $\sqrt{2}$ değerine bölmek her ad üzerinde $1.41$ ve diğer yerlerde $0$ ölçekli puanlarını verir; softmax bunu ad başına $e^{1.41}/(3e^{1.41} + 2) \approx 0.29$ ve *gave* ile *"the"* üzerinde $0.07$ ağırlıklarına dönüştürür (:numref:`fig_self-attention`).

<!--en:53fe71d5-->
!["Alice gave Bob the book" üzerinde yukarıdaki kodda elle ayarlanmış dönüşümlerle ($d_h = 2$) tek bir özdikkat başı. Her belirteç bir sorgu, bir anahtar ve bir değer üretir. *gave* sözcüğünün $(1, 1)$ sorgusu $\mathbf{q} \cdot \mathbf{k}/\sqrt{2}$ ile her anahtara karşı puanlanır; softmax $1.41$ ve $0$ puanlarını $0.29$ ve $0.07$ ağırlıklarına dönüştürür; *gave* çıktısı beş sözcüğü işaretleyen değerlerin ağırlıklı toplamıdır.](../img/mdl-attention-self-attention.svg)

<!--en:a840f332-->
Buna karşılık her adın $(1, -1)$ sorgusu *gave* üzerinde $1.41$ puan (ağırlık $0.51$) ve diğer yerlerde $0$ puan alırken sıfır sorguya sahip *"the"* tüm beş sözcüğe düzgün dikkat yöneltir ($0.20$). Nedensel bir maske uygulamak *gave* sözcüğünü *Alice* ve kendisiyle sınırlandırarak $(1.41, 0)$ puanlarını $(0.80, 0.20)$ ağırlıklarına yeniden normalleştirir.

<!--en:17631875-->
### Sorgular ve Anahtarlar İçin Ayrı Dönüşümler

<!--en:2c869620-->
Neden ayrı $\mathbf{W}_q$ ve $\mathbf{W}_k$ matrisleri kullanılır? Tek bir $\mathbf{u}_i = \mathbf{x}_i\mathbf{W}$ izdüşümü hem sorgu hem de anahtar işlevi görseydi $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ puan matrisi simetrik ve pozitif yarı tanımlı olur, Cauchy–Schwarz eşitsizliği gereği $s_{ij} \le
\sqrt{s_{ii}\, s_{jj}} \le \max(s_{ii}, s_{jj})$ bağıntısını sağlardı. Bu durumda iki şey olanaksız hale gelir. $s_{ij} = s_{ji}$ olduğundan bir yüklem bir adı, adın yüklemi aradığından daha güçlü arayamazdı. Ayrıca iki belirteç hiçbir zaman birbirini kendisinin önüne koyamazdı: bir yüklem adları kendisine ancak adlar daha büyük norma sahipse tercih edebilir ve o zaman da adlar kendilerini yükleme tercih ederdi. Ayrı sorgu, anahtar ve değer izdüşümleri *kimin aradığını*, *kimin bulunduğunu* ve *hangi içeriğin aktarıldığını* birbirinden ayırır.

<!--en:99a0ff66-->
## Tek Başın Sınırları

<!--en:07b351d6-->
Beş sözcüklü tümcemizde *gave* sözcüğü *Alice*, *Bob* ve *book* sözcüklerini tek bir ağırlıklı ortalamada harmanladı. Sorgu başına yalnızca tek bir dikkat dağılımına sahip olmanın yarattığı darboğazı nicelleştirmek için *ikisini de kopyala görevini* ele alalım: iki kaynak konumu, yalnızca konuma bağlı sabit anahtarlarla bağımsız standart Gauss değer vektörleri $\mathbf{v}_1,
\mathbf{v}_2 \in \mathbb{R}^{d_v}$ tutar ve tek bir sorgunun doğrusal bir okuma katmanı aracılığıyla bunların bitiştirilmiş hali olan $\mathbf{t} = [\mathbf{v}_1;
\mathbf{v}_2] \in \mathbb{R}^{2d_v}$ vektörünü çıktı olarak üretmesi gerekir.

<!--en:37b9ab15-->
Anahtarlar yalnızca konuma bağlı olduğundan tek bir baş $\alpha_1 + \alpha_2 = 1$ koşulunu sağlayan sabit $(\alpha_1, \alpha_2)$ softmax ağırlıkları atar ve doğrusal okuma katmanına yalnızca tek bir $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2
\in \mathbb{R}^{d_v}$ karışımı aktarır.

<!--en:859946c7-->
**Önerme.** Yalnızca konuma bağlı iki sabit anahtara, bağımsız standart Gauss $\mathbf{v}_1, \mathbf{v}_2 \in
\mathbb{R}^{d_v}$ değerlerine ve doğrusal bir okuma katmanına sahip tek bir dikkat başı için ikisini de kopyala görevinde ulaşılabilir en küçük bağıl karesel hata her $(\alpha_1, \alpha_2)$ softmax çifti için $1/2$ değerindedir.

<!--en:ece735db-->
**İspat.** $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$ verildiğinde $\mathbf{v}_1$ vektörünün en küçük ortalama karesel hata tahmin edicisi $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] =
\tfrac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\, \mathbf{m}$ koşullu beklentisidir; bu ifade $\mathbf{m}$ cinsinden doğrusaldır ve koordinat başına şu artık varyansı bırakır: $1 - \tfrac{\alpha_1^2}{\alpha_1^2

<!--en:50fc153a-->
+ \alpha_2^2} = \tfrac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$. Simetri gereği $\mathbf{v}_2$ tahmini koordinat başına $\tfrac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$ artık varyans bırakır. Bunların toplamı koordinat başına $2$ olan toplam hedef varyansın $1$ kadarıdır ve $(\alpha_1, \alpha_2)$ seçiminden bağımsız olarak $1/2$ bağıl karesel hata verir. $\blacksquare$

<!--en:f7b1f6f6-->
İkisini de kopyala görevini çözmek iki bileşen gerektirir: (1) anahtarlar üzerinde doğrusal bağımsız en az iki *ağırlıklandırma* ve (2) geri getirilen tüm $2d_v$ koordinatı barındıracak yeterli *çıktı boyutu*, yani yeterli alan (Alıştırma :exref:`ex_multihead-what-the-bound-counts`). Tek bir baş için $\sqrt{1/2}
\approx 0.707$ karekök ortalama kare bağıl hata sınırını doğruluyor ve $(0.88, 0.12)$ ile $(0.12, 0.88)$ gibi yumuşak olanlar da dahil farklı ağırlıklandırmalara sahip iki başın, doğrusal bir okuma katmanının $2 \times 2$ boyutlu karıştırma matrisini kayan nokta hassasiyetine kadar tersine çevirmesine olanak tanıdığını gösteriyoruz (:numref:`fig_one-head-averages`).

<!--en:2f2c9c93-->
![Sorgu başına tek ağırlıklandırma ile iki ağırlıklandırmanın karşılaştırması. Tek bir baş ikisini de kopyala görevine tek bir softmax ağırlıklandırmasıyla hizmet eder; bu yüzden çıktısı istenen iki değeri harmanlar. Farklı ağırlıklandırmalara sahip iki baş ise doğrusal bir okuma katmanının her iki değeri de geri kazanabildiği iki ayrı karışım sağlar.](../img/mdl-attention-one-head-averages.svg)

<!--en:ebcc7705-->
## Çok Başlı Dikkat

<!--en:da5595ab-->
### İzdüşümlü Başlar

<!--en:2d09fb9b-->
*Çok başlı dikkat* :cite:`Vaswani.Shazeer.Parmar.ea.2017`, her biri kendi $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)}
\in \mathbb{R}^{d \times d_h}$ sorgu, anahtar ve değer izdüşümlerine sahip $H$ bağımsız dikkat başını paralel çalıştırır:

<!--en:212ce8a9-->
ve son bir $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$ doğrusal izdüşümü uygulamadan önce çıktılarını bitiştirir (:numref:`fig_multi-head-attention`):

<!--en:498d5312-->
![Çok başlı dikkat. Her baş aynı sorguları, anahtarları ve değerleri okur, bunları kendi alt uzayına izdüşürür ve orada dikkat uygular; baş çıktıları bitiştirilir ve tek bir çıktı izdüşümüyle yeniden birleştirilir.](../img/mdl-attention-multi-head.svg)

<!--en:4a9bfc4f-->
### Parametre ve FLOP Sayıları

<!--en:60cddb2b-->
Baş genişliğini $d_h = d/H$ olarak seçmek tüm başlar genelindeki toplam boyutu $H d_h = d$ değerinde tutar. Yan yana dizildiğinde $H$ sorgu izdüşümü tek bir $d \times d$ matris oluşturur; aynı durum anahtar, değer ve çıktı izdüşümleri için de geçerlidir. Bir çarpma–toplama işlemini $2$ FLOPs olarak sayarsak $n$ belirteç üzerindeki çok başlı bir özdikkat katmanı şu kaynakları gerektirir:

<!--en:8eea6b05-->
Küçük GPT-2 modelinin tek bir katmanı için ($d = 768$, $n = 1{,}024$) bu hesap; izdüşümler için $4.8$ GFLOPs, puanlar ve değer karıştırma için $3.2$ GFLOPs ve $2.4 \times 10^6$ parametre anlamına gelir. Dikkat çekici biçimde ne parametre sayısı ne de baskın FLOP sayısı $H$ baş sayısına bağlıdır: $d$ genişliğini $H$ başa bölmek her başın iç çarpımını $1/H$ oranında küçültürken bunlardan $H$ tanesini çalıştırır (yalnızca $O(Hn^2)$ mertebesindeki softmax ek yükü $H$ ile ölçeklenir). Buna karşılık $d_h$ keyfi ölçüde küçültülemez: $d_h = 1$ olduğunda $q k_j$ skaler puanları $k_j$ cinsinden monotondur; dolayısıyla bir sorgu yalnızca uç değerdeki anahtarlara odaklanabilir (Alıştırma :exref:`ex_multihead-narrow-heads`). Uygulamada $d_h \in \{64, 128\}$ standarttır.

<!--en:518a9550-->
### Evrişim ve Yinelemeyle Karşılaştırma

<!--en:87722c23-->
:numref:`fig_cnn-rnn-self-attention` ve :numref:`tab_cnn-rnn-attn`, $d$ genişliğinde $n$ belirteç üzerindeki diziden diziye katmanlar olarak 1B evrişimi (:numref:`chap_cnn`), yinelemeyi (:numref:`sec_rnn`) ve özdikkati karşılaştırır.

<!--en:7facde17-->
![Beş belirteç için dizi katmanı bağlantısallığı. Vurgulanan kenarlar girdilerin tek bir katmanda üçüncü çıktıya nasıl ulaştığını gösterir: $k = 3$ çekirdek boyutlu bir evrişim komşularını görür, yineleme bilgiyi zincir boyunca adım adım aktarır ve özdikkat her konumu doğrudan birbirine bağlar. Her panelin altında uzak belirteçler arasındaki yol uzunluğu ve çıktıların paralel hesaplanıp hesaplanmadığı yer alır.](../img/mdl-attention-cnn-rnn-self-attention.svg)

<!--en:59403698-->
:$d$ boyutlu $n$ belirteci $d$ boyutlu $n$ belirtece eşlemenin katman başına maliyeti.

<!--en:83a8eff7-->
| katman türü | karmaşıklık | ardışık işlemler | en uzun yol uzunluğu |

<!--en:9e063211-->
| evrişim ($k$ çekirdekli) | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |

<!--en:dc1110ce-->
| yineleme | $O(nd^2)$ | $O(n)$ | $O(n)$ |

<!--en:30537b51-->
| özdikkat | $O(nd^2+n^2d)$ | $O(1)$ | $O(1)$ |

<!--en:9dbc3cf4-->
Özdikkat, $O(1)$ ardışık adımı (tam eğitim paralelliği) herhangi bir belirteç çifti arasındaki $O(1)$ maksimum yol uzunluğuyla birleştirerek $O(n)$ adımlı yinelemeli gradyan zincirini ortadan kaldırır (:numref:`sec_bptt`). Bunun bedeli, $n > 2d$ olduğunda (küçük GPT-2 için $n > 1{,}536$) $8nd^2$ izdüşüm maliyetini aşan karesel $4n^2 d$ puanlama ve karıştırma terimidir.

<!--en:869d223f-->
### Gerçekleştirim

<!--en:a10417bb-->
`MultiHeadAttention` içinde tek bir doğrusal katman tüm $H$ baş izdüşümünü aynı anda hesaplar ve `split_heads` yardımcısı, `DotProductAttention` tüm başları yığınlanmış tek bir işlemde yürütebilsin diye `(batch, length, H * d_h)` boyutunu `(batch, H, length, d_h)` biçimine yeniden şekillendirir (:numref:`fig_head-split`). İzdüşümler modern Transformer geleneklerini izleyerek varsayılan olarak toplamsal ek girdileri dışarıda bırakır (`bias=False`). `num_kv_heads` parametresi anahtar–değer başı paylaşımını destekler (:numref:`subsec_kv-head-sharing`).

<!--en:c0a58c1c-->
![Tek bir izdüşümün dilimleri olarak başlar. $n$ belirtecin izdüşümü alınmış sorguları $d_h = d/H$ genişliğinde $H$ sütun dilimine kesilir ve bu dilimler ayrı bir baş ekseni haline gelir; her baş kendi içinde dikkat uygular ve baş çıktıları $\mathbf{W}_o$ çıktı izdüşümünden önce yeniden yan yana dizilir. Anahtarlar ve değerler de aynı biçimde bölünür.](../img/mdl-attention-head-split.svg)

<!--en:fd005a61-->
Yeniden şekillendirme ve devrikleme yardımcıları `split_heads` ile `merge_heads` (:numref:`fig_head-split`), dikkat öncesinde son boyut olan $H d_h$ eksenini açık bir `(batch, num_heads, length, width)` baş eksenine katlar ve dikkat sonrasında $H$ baş çıktısını yeniden bitiştirir:

<!--en:5e388f4e-->
### İkisini de Kopyala Görevinde Öğrenilen Başlar

<!--en:3f1d9e60-->
Şimdi $d = 16$ genişlikli `MultiHeadAttention` modülünü ikisini de kopyala görevi üzerinde sınıyoruz ($d_v = 8$, sıfırlarla $16$ genişliğine doldurulmuş; anahtarlar $\mathbf{e}_1,
\mathbf{e}_2$ ve sorgu $\mathbf{e}_3$).

<!--en:31a7ba14-->
$H \in \{1, 2, 4\}$ baş sayılarının her birinde (tümü aynı $d = 16$ toplam genişliğini ve $1{,}024$ parametre sayısını paylaşacak biçimde) iki farklı rastgele tohum eğitmek, bağıl yeniden yapılandırma hatalarını ve her başın ilk değer vektörü $\mathbf{v}_1$ üzerine koyduğu $\alpha_1$ dikkat ağırlığını karşılaştırır:

<!--en:d114c806-->
Tüm yapılandırmalar $4 \times 16^2 = 1{,}024$ parametre içerir. Önermemizin öngördüğü üzere $H = 1$ yapılandırması $\sqrt{1/2} \approx 0.71$ sınırında takılırken $H \in \{2, 4\}$ farklı baş ağırlıklandırmaları öğrenir ve hatayı $\sim 10^{-7}$ düzeyine indirir.

<!--en:beca7c1b-->
### Paylaşılan Anahtarlar ve Değerler

<!--en:464dc5de-->
Otoregresif üretim sırasında geçmiş anahtarlar ve değerler bellekte önbelleğe alınır; böylece her yeni belirteç önceki konumların izdüşümlerini yeniden hesaplamadan tüm geçmiş konumlara dikkat yöneltebilir (:numref:`sec_kv-cache`). *Gruplu sorgu dikkati* (GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023`, her anahtar–değer başını $H /
H_\textrm{kv}$ sorgu başından oluşan bir grup arasında paylaşarak bu önbelleği $H /
H_\textrm{kv}$ çarpanı kadar küçültür; $H_\textrm{kv} = 1$ seçmek *çoklu sorgu dikkatini* (MQA) verir :cite:`Shazeer.2019`.

<!--en:bd0eb6e6-->
İkisini de kopyala görevinde paylaşılan değer başları değer başına en fazla $H_\textrm{kv}
d_h$ koordinatı gerer; dolayısıyla $d_v$ boyutlu bir değeri kurtarmak $H_\textrm{kv} d_h \ge d_v$ koşulunu gerektirir (Alıştırma :exref:`ex_multihead-sharing-keys-and-values`). $d = 16$ ve $d_v = 8$ ile $(H, H_\textrm{kv}) = (2, 1)$ ve $(4, 2)$ düzenleri $H_\textrm{kv} d_h =
8$ koşulunu sağlar ve görevi fp32 hassasiyetinde çözer; buna karşılık $(4, 1)$ düzeni $H_\textrm{kv}
d_h = 4$ değerinde kaldığından dört sorgu başı boyunca farklı ağırlıklandırmalar öğrenmesine rağmen $0.71$ darboğazına geri döner:

<!--en:b43e5cd7-->
## Çapraz Dikkat

<!--en:55b15d40-->
Özdikkat sorgu, anahtar ve değer olarak aynı $\mathbf{X}$ dizisini geçirirken (`attention(X, X, X)`), *çapraz dikkat* sorguları bir $\mathbf{A}$ hedef dizisinden, anahtarları ve değerleri ise bir $\mathbf{B}$ kaynak dizisinden çeker (`attention(A, B, B)`) ve $\mathbf{A}$ dizisinin her belirteci için bir çıktı satırı üretir. Kodlayıcı–kod çözücü Transformer modelleri çeviri sırasında kodlanmış kaynak tümceyi okumak için, çok kipli modeller ise metin belirteçlerinin görsel öznitelikleri sorgulamasına olanak tanımak için çapraz dikkati kullanır :cite:`alayrac2022flamingo`.

<!--en:69f61a19-->
Bununla birlikte birden fazla başla bile özdikkat sözcük sırasına karşı kör kalır: *"Alice gave Bob the book"* tümcesinde *Alice* ile *Bob* sözcüklerinin yerini değiştirmek *gave* konumundaki çıktıyı hiç değiştirmez. Dizi sırasını modele katmak :numref:`sec_positional-information` konusudur.

<!--en:30ac03ff-->
## Özet

<!--en:656c96ac-->
Özdikkat bir dizideki her belirteci bir sorguya, bir anahtara ve bir değere izdüşürerek $O(nd^2 + n^2d)$ FLOPs maliyetiyle tüm konum çiftlerini $O(1)$ ardışık adımda ve $O(1)$ yol uzunluğunda birbirine bağlar. Tek bir baş sorgu başına değerlerin yalnızca tek bir dışbükey karışımını oluşturduğundan aynı anda iki bağımsız değeri getirmekle görevlendirilen her tek baş en az $1/2$ bağıl karesel hataya uğrar. Çok başlı dikkat, $d_h = d/H$ genişliğinde $H$ alt uzay başını paralel çalıştırıp çıktılarını $\mathbf{W}_o$ üzerinden birleştirerek bu darboğazı aşar ve $H$ sayısından bağımsız olarak $4d^2$ parametre ile $8nd^2 + 4n^2d$ FLOPs gerektirir. Gruplu sorgu ve çoklu sorgu dikkati, üretim önbelleklerini $H/H_\textrm{kv}$ çarpanı kadar küçültmek üzere $H_\textrm{kv} < H$ anahtar–değer başını sorgu grupları arasında paylaşır ve paylaşılan değer genişliği $H_\textrm{kv} d_h$ getirilen öznitelikleri barındırabildiği sürece erişim kapasitesini korur.

<!--en:2294243a-->
## Alıştırmalar

<!--en:f62bba76-->
1. [code] **Dar başlar.** $d_h = d/H$ seçildiğinde :eqref:`eq_multihead-flops` ifadesindeki baskın sayım $H$ değerine bağlı değildir; bu nedenle baş sayısını $H = d$ sınırına kadar artırmak bedavaymış gibi görünür. Maskesiz olarak $\mathbf{k}_1,
   \ldots, \mathbf{k}_m \in \mathbb{R}^{d_h}$ anahtarları üzerinde $\mathbf{q}^\top \mathbf{k}_j / \sqrt{d_h}$ puanlarına sahip tek bir başı ele alın. Sorgu sınırsız büyüyen bir çarpanla ölçeklendiğinde ağırlıkları $\mathbf{k}_j$ üzerinde yoğunlaşıyorsa bu sorguya $j$ anahtarı üzerinde keskin diyelim.
    1. $d_h = 1$ ve birbirinden farklı skaler anahtarlar için her sorgunun ağırlıklarının $k_j$ cinsinden monoton olduğunu gösterin. Buradan böyle bir başın sorgularının yalnızca en büyük veya en küçük anahtar üzerinde keskin olabileceği sonucuna varın.
    1. $d_h = 2$ olduğunda sorguların anahtarlara her atanışı için $n$ sorgunun her birinin kendi seçtiği bir anahtar üzerinde keskin olmasını sağlayacak anahtarların ve sorguların seçilebileceğini gösterin.
    1. Bu iki sonucu kullanarak $H$ değeri $d$ sınırına yaklaştıkça katmanın hangi dikkat örüntülerinden vazgeçtiğini ifade edin.
    1. Seyreltme 0 iken $d = 256$ ve $n = 512$ ile $8$ dizilik bir mini yığın üzerinde özdikkat için $H \in \{1, 2, 4, 8, 16, 32, 64\}$ değerlerinde `MultiHeadAttention` ileri geçişinin süresini ölçün. Önce bir ısınma çağrısı yapın ve sayacı durdurmadan önce sonucun tamamlanmasını bekleyin. En yavaş yapılandırmanın en hızlı yapılandırmaya oranını raporlayın. $H$ ile büyüyen ve :eqref:`eq_multihead-flops` ifadesinin dışarıda bıraktığı maliyeti belirleyin ve gözlenen eğilimi açıkladığını kontrol edin.
   :exlabel:`ex_multihead-narrow-heads`

<!--en:2bd25bf1-->
1. [code] **Dilimler olarak başlar.** `MultiHeadAttention` sorguların, anahtarların ve değerlerin her biri için $d$ genişliğinde tek bir izdüşüm hesaplar ve bunu `split_heads` ile başlara böler.
    1. $i$ numaralı baş `W_q`, `W_k` ve `W_v` çıktı özniteliklerinin bir dilimini tutar. `W_o` matrisinin hangi girdi özniteliklerinin bu başın çıktısını aldığını belirleyin. Başlar üzerinde döngü kuran, dilimlenmiş izdüşümleri uygulayan ve baş başına bir kez `d2l.DotProductAttention` çağıran bir ileri geçiş yazın. Dolgu maskeli rastgele girdiler üzerinde seyreltme 0 iken `MultiHeadAttention` ile eşleştiğini doğrulayın ve döngünüzü `num_kv_heads < num_heads` durumuna genişletin.
    1. `split_heads` gövdesini aynı şekilde bir tensör döndüren `X.reshape(X.shape[0], num_heads, X.shape[1], -1)` ifadesiyle değiştirin. Artık her "başın" hangi sayıları tuttuğunu açıklayın, rastgele girdiler üzerinde çıktının değiştiğini gösterin ve hiçbir şekil kontrolünün bu hatayı neden yakalayamayacağını açıklayın. Varsa hangi girdi uzunlukları ve genişlikleri iki sürümün aynı sonucu vermesini sağlar?

<!--en:88289fc0-->
1. **Kaynağın permütasyonu.** Çapraz dikkatte sorgular $\mathbf{A} \in \mathbb{R}^{n \times d}$ matrisinden, anahtarlar ve değerler ise $\mathbf{B} \in \mathbb{R}^{m \times d}$ matrisinden gelir ve hiçbiri konumsal bilgi taşımaz. $\boldsymbol{\Pi}$ bir $m \times m$ permütasyon matrisi olsun.
    1. Maske uygulanmadığında hem anahtar hem de değer argümanında $\mathbf{B}$ yerine $\boldsymbol{\Pi}\mathbf{B}$ koymanın `MultiHeadAttention` çıktısını değiştirmediğini, yalnızca anahtar argümanında değiştirmenin ise genel olarak çıktıyı değiştirdiğini gösterin.
    1. Şimdi bir dolgu maskesinin $\mathbf{B}$ matrisinin yalnızca ilk $\ell$ satırını geçerli olarak işaretlediğini varsayın. Maske sabit kaldığında hangi permütasyonlar çıktıyı değiştirmeden bırakır?
   :exlabel:`ex_multihead-permuting-the-source`

<!--en:eb00465c-->
1. [code] **Neredeyse özdeş başlar.** ● $(0.5 + \epsilon, 0.5 - \epsilon)$ ve $(0.5 - \epsilon, 0.5 +
   \epsilon)$ ağırlıklarına sahip iki baş iki farklı karışım sağlar; dolayısıyla doğrusal okuma katmanı her $\epsilon > 0$ için bunları tam olarak tersine çevirir.
    1. $2 \times 2$ boyutlu karıştırma matrisini yazın, özdeğerlerini ve özvektörlerini hesaplayın ve koşul sayısını $\epsilon$ cinsinden ifade edin.
    1. Her iki karışıma da standart sapması $\sigma = 0.01$ olan bağımsız Gauss gürültüsü ekleyin ve $\epsilon \in \{0.4, 0.1, 0.03, 0.01, 0.003, 0.001\}$ için `readout_error` ile hatayı ölçün. Logaritmik eksenlerde hatayı $\epsilon$ karşısında çizin, eğrinin doğrusal olduğu bölgedeki eğimi okuyun ve bunu ilk şıktaki koşul sayısıyla açıklayın.
    1. Yeni ilklenmiş bir katmanın her başı ikisini de kopyala görevinin iki konumunu $(0.5, 0.5)$ yakınında ağırlıklandırır. Her 20 adımda bir bağıl hatayı ve her başın ağırlıklarını kaydedecek biçimde `train_copy_both` fonksiyonunu değiştirin ve $H = 2$ için her ikisini de çizin. Karıştırma matrisinin koşullanmasını kullanarak ilk birkaç yüz adımdaki hata eğrisinin şeklini açıklayın. İşlemi $H = 8$ için tekrarlayın ve eğitim sonundaki başları neredeyse one-hot olanlar, yumuşak ama birbirinden farklı olanlar ve başka bir başı neredeyse kopyalayanlar olarak sınıflandırın.
   :exlabel:`ex_multihead-nearly-identical-heads`

<!--en:9c826093-->
1. **Sınırın neyi saydığı.** ● :numref:`subsec_one-mixture-bottleneck` içindeki önerme softmax ağırlıklarını sabitler ancak hata sınırı daha zayıf bir olguya dayanır: okuma katmanı tek bir $\mathbf{m} \in \mathbb{R}^{d_v}$ vektörü alır ve $\mathbf{t} \in \mathbb{R}^{2d_v}$ hedefini üretmek zorundadır.
    1. $\mathbf{m} \in \mathbb{R}^{d_v}$ vektörü, ağırlıkları değerlere bağlı bir karışım da dahil olmak üzere $\mathbf{v}_1$ ve $\mathbf{v}_2$ vektörlerinin herhangi bir fonksiyonu ve $\mathbf{W}_o \in \mathbb{R}^{d_v
       \times 2d_v}$ herhangi bir matris olsun. Şu eşitsizliği gösterin:
       $$\mathbb{E}\,\|\mathbf{m}\mathbf{W}_o - \mathbf{t}\|^2 \geq \tfrac{1}{2}\, \mathbb{E}\,\|\mathbf{t}\|^2.$$
       Okuma katmanı doğrusal olduğu ve $d_v$ sayı aldığı sürece içeriğe bağlı anahtarların, daha fazla katmanın veya bir artık bağlantının bu sınırı değiştirmediği sonucuna varın.
    1. $d_h = d/2$ genişlikli iki başa sahip $d$ genişlikli bir katman, sıfırlarla $d$ genişliğine doldurulmuş $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d/2}$ değerlerini alır. Görevi tam olarak çözen her başa ait dikkat ağırlıklarını, $\mathbf{W}_i^{(v)}$ değer izdüşümlerini ve bir $\mathbf{W}_o$ çıktı izdüşümünü verin. Ağırlıklarınızı :numref:`subsec_copy-both-learned` içinde yazdırılan ağırlıklarla karşılaştırın.
    1. Önermeyi bağımsız standart Gauss $\mathbf{v}_1, \ldots, \mathbf{v}_k \in
       \mathbb{R}^{d_v}$ değerlerine sahip $k$ kaynak konumuna ve $[\mathbf{v}_1; \ldots;
       \mathbf{v}_k]$ hedefine genelleştirin. $H$ başın her biri değerlere sabit ağırlıklar uygular, $i$ başının ağırlıkları bir $\mathbf{A} \in \mathbb{R}^{H \times k}$ matrisinin $i$. satırını oluşturur ve doğrusal bir okuma katmanı tüm $H$ karışımı görür. En iyi bağıl karesel hatanın
       $$1 - \frac{\operatorname{rank}(\mathbf{A})}{k},$$
       olduğunu ve tüm elemanları pozitif olan softmax ağırlıklarının $\operatorname{rank}(\mathbf{A}) = \min(H, k)$ değerine ulaşabildiğini gösterin.
   :exlabel:`ex_multihead-what-the-bound-counts`

<!--en:a3a272ee-->
1. [code] **İkisini de kopyala görevinde anahtarları ve değerleri paylaşma.** ● $d$ genişlikli bir katman $d_h = d/H$ genişliğinde $H$ sorgu başına ve $H_\textrm{kv} < H$ anahtar–değer başına sahip olsun.
    1. Alıştırma :exref:`ex_multihead-what-the-bound-counts` içindeki sayım argümanını kullanarak bu katmanın görevi yalnızca $H_\textrm{kv} d_h \ge d_v$ olduğunda çözebileceğini ve bu koşulun yeterli olduğunu gösterin.
    1. İki sorgu başının tek bir anahtar–değer başını paylaştığı `train_copy_both(2, 1)` çağrısıyla bir katman eğitin. İki baş arasında farklılaşan parametreler ile paylaşılan parametreleri bulun ve ikisini de kopyala görevinden yola çıkarak farkın neden bulduğunuz yerde olması gerektiğini açıklayın.
   :exlabel:`ex_multihead-sharing-keys-and-values`

<!--en:8c0660d6-->
[Tartışmalar](https://d2l.discourse.group/t/36770)

<!--en:fb0a1644-->
Özdikkat, Çok Başlı Dikkat ve Anahtar–Değer Paylaşımı<br>**özdikkat · tek başlı karışım darboğazı · paralel alt uzay başları · FLOP ve parametre sayımları · GQA ve MQA**

<!--en:629dbed1-->
::: {.slide title="Tek Bir Dizi Neden Kendini Birden Fazla Biçimde Sorgulamalıdır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:913159b7-->
- **Çoklu sözdizimsel argümanlar:** *"Alice gave Bob the book"* tümcesinde *gave* yüklemini yorumlamak; vereni (*Alice*), alıcıyı (*Bob*) ve nesneyi (*book*) belirlemeyi gerektirir.

<!--en:b1a1ec0c-->
- **Tek baş darboğazı:** Tek bir dikkat başı sorgu başına *tek* bir olasılık dağılımı hesaplar ve dikkat yöneltilen tüm argümanların ortalamasını alarak harmanlanmış tek bir vektör (küçük GPT-2 modelinde $64$ kayan noktalı sayı) döndürür.

<!--en:289c384d-->
- **Paralel alt uzay başları:** $H$ bağımsız aramayı paralel çalıştırmak bir belirtecin aynı anda birden fazla ayrı argümanı getirmesini sağlar.

<!--en:23178c32-->
::: {.slide title="Özdikkat: Belirteç Başına Öğrenilen Üç İzdüşüm"}

<!--en:bbfaf4b0-->
[Özdikkat Formülasyonu]{.kicker}

<!--en:860561a9-->
- **Tek bir $\mathbf{X} \in \mathbb{R}^{n \times d}$ girdisinden üç ayrı rol:**
  $$\textrm{SelfAttention}(\mathbf{X}) = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_q)(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$$

<!--en:99dc0daf-->
- **Sorgu ($\mathbf{q}_i = \mathbf{x}_i \mathbf{W}_q$):** $i$ konumunun hangi bağlamsal öznitelikleri aradığı.

<!--en:1ea92cb9-->
- **Anahtar ($\mathbf{k}_j = \mathbf{x}_j \mathbf{W}_k$) ve değer ($\mathbf{v}_j = \mathbf{x}_j \mathbf{W}_v$):** $j$ konumunun ne sunduğu ve seçildiğinde hangi içerik vektörünü döndürdüğü.

<!--en:8852c9e9-->
::: {.slide title="Sorgular ve Anahtarlar Neden Ayrı Matrisler Gerektirir?"}

<!--en:ecf8bbbc-->
[Aramanın Asimetrisi]{.kicker}

<!--en:75e169c3-->
- **Simetrik pozitif yarı tanımlı tuzak ($\mathbf{W}_q = \mathbf{W}_k = \mathbf{W}$):** $\mathbf{u}_i = \mathbf{x}_i \mathbf{W}$ seçmek $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ puan matrisini simetrik ve pozitif yarı tanımlı yapar.

<!--en:cd99b9cb-->
- **Cauchy–Schwarz öz yakınlık sınırı:**
  $$s_{ij} \le \sqrt{s_{ii}\,s_{jj}}$$

<!--en:2cc5405c-->
- **Dilbilimsel başarısızlık kipi:** Puanlar simetriktir ($s_{ij} = s_{ji}$) ve $s_{ij} \le \max(s_{ii}, s_{jj})$ olduğundan bir yüklem ile bir ad hiçbir zaman *karşılıklı olarak* diğerini kendisine tercih edemez. Ayrı $\mathbf{W}_q \neq \mathbf{W}_k$ matrisleri her iki sınırı da kaldırır.

<!--en:28f93a01-->
::: {.slide title="Çözümlü Örnek: Beş Sözcüklü Tümcede Tek Baş"}

<!--en:97c38671-->
[Özdikkati İzleme]{.kicker}

<!--en:02917136-->
*"Alice gave Bob the book"* tümcesindeki her sözcüğü, $4\text{D}$ one-hot dilbilgisel rol ile $5\text{D}$ one-hot sözcük göstergesini birleştiren $9\text{D}$ bir vektörle ve $d_h = 2$ baş genişliğiyle temsil edelim:

<!--en:861bbde8-->
| Belirteçler | Dilbilgisel rol | Sorgu $\mathbf{x}_i\mathbf{W}_q$ | Anahtar $\mathbf{x}_i\mathbf{W}_k$ |

<!--en:8f58c532-->
| *Alice, Bob* | Kişi | $(1, -1)$ | $(1, 1)$ |

<!--en:a78be9d0-->
| *gave* | Eylem (yüklem) | $(1, 1)$ | $(1, -1)$ |

<!--en:a27ce4fd-->
| *book* | Nesne | $(1, -1)$ | $(1, 1)$ |

<!--en:cbe2064b-->
| *the* | İşlev sözcüğü | $(0, 0)$ | $(0, 0)$ |

<!--en:f527de4c-->
- **Fiil *gave* için puanlama:** $(1, 1)$ sorgusu her adın $(1, 1)$ anahtarıyla $2$, *gave* ve *the* ile $0$ nokta çarpımı verir.

<!--en:3b0018f6-->
- **Ölçekleme ve softmax:** $\sqrt{2}$ değerine bölmek üç ad üzerinde $1.41$ ve diğer yerlerde $0$ puanlarını vererek ad başına $e^{1.41}/(3e^{1.41}+2) \approx \mathbf{0.29}$ ve *gave* ile *the* üzerinde $\mathbf{0.07}$ ağırlıklarını üretir.

<!--en:ea20b190-->
::: {.slide title="“Alice gave Bob the book” Üzerinde Tek Başı Görselleştirme"}

<!--en:064c597f-->
[Geometri ve Nedensel Maskeleme]{.kicker}

<!--en:aba99a9a-->
!["gave" sözcüğünü beş sözcüğün tamamına karşı puanlayan tek bir özdikkat başı.](../img/mdl-attention-self-attention.svg){.nostretch width=90%}

<!--en:e9abe0bc-->
::: {.slide title="“Alice gave Bob the book” Üzerinde Tek Başı Hesaplama"}

<!--en:064c597f-2-->
[Geometri ve Nedensel Maskeleme]{.kicker}

<!--en:92f06108-->
::: {.slide title="Tek Baş Darboğazı: İkisini de Kopyala Görevi"}

<!--en:b8e68af2-->
[Bilgi Kuramsal Sınır]{.kicker}

<!--en:cb15d985-->
Tümcemizde *gave* sözcüğü $0.29\,\mathbf{v}_{\textrm{Alice}} + 0.29\,\mathbf{v}_{\textrm{Bob}} + 0.29\,\mathbf{v}_{\textrm{book}}$ biçiminde eşit bir karışım aldı. Tek bir başın birden fazla argümanı neden ayrıştıramadığını nicelleştirmek için **ikisini de kopyala görevini** tanımlayalım:

<!--en:bb10351d-->
- **Kurulum:** İki kaynak konumu, yalnızca konuma bağlı sabit anahtarlarla bağımsız Gauss $\mathbf{v}_1, \mathbf{v}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_v})$ değerlerini tutar; tek bir sorgu doğrusal bir okuma katmanı üzerinden $\mathbf{t} = [\mathbf{v}_1; \mathbf{v}_2] \in \mathbb{R}^{2d_v}$ çıktısını üretmelidir.

<!--en:141693ee-->
- **Tek karışım darboğazı:** Anahtarlar sabit olduğundan tek bir baş sabit $(\alpha_1, \alpha_2)$ ağırlıkları atar ve okuma katmanına yalnızca *tek* bir $d_v$ boyutlu $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$ vektörü verir.

<!--en:3cb86014-->
![Tek bir baş harmanlanmış tek bir karışım üretir; iki baş ise iki bağımsız karışım sağlar.](../img/mdl-attention-one-head-averages.svg){.nostretch width=100%}

<!--en:71066c75-->
::: {.slide title="Teorem: Her Tek Baş Varyansın Yarısını Kaybeder"}

<!--en:4967cfe6-->
[Alt Sınır İspatı]{.kicker}

<!--en:48151b9e-->
- **En uygun Bayes tahmin edicisi:** $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$ verildiğinde $\mathbf{v}_1$ için en küçük MSE tahmin edicisi $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] = \frac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\,\mathbf{m}$ olur ve $\frac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$ artık varyans bırakır.

<!--en:878adbad-->
- **Hatanın korunumu:** $\mathbf{v}_2$ tahmini $\frac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$ artık varyans bırakır; toplamları hedef varyans $2$ içinden $1$ olduğundan *her* $(\alpha_1, \alpha_2)$ için bağıl MSE **$1/2$** (RMS hatası $\sqrt{1/2} \approx 0.707$) olur.

<!--en:1c8e1201-->
- **İki baş tam tersini alır:** İki farklı ağırlıklandırma tersinir bir $2 \times 2$ karıştırma matrisi oluşturur.

<!--en:6d32d664-->
::: {.slide title="İki Baş Karışımı Makine Hassasiyetinde Tersine Çevirir"}

<!--en:63718f6d-->
[Deneysel Doğrulama]{.kicker}

<!--en:4b35ed12-->
Farklı ağırlıklandırmalara sahip iki baş, $(0.88, 0.12)$ ve $(0.12, 0.88)$ gibi yumuşak olanlar dahil, doğrusal bir okuma katmanının `float32` hassasiyetinde tersine çevirdiği doğrusal bağımsız iki karışım $[\mathbf{m}_1; \mathbf{m}_2] \in \mathbb{R}^{2d_v}$ sağlar:

<!--en:867609d4-->
$d_v$ boyutlu $k$ bağımsız değeri kurtarmak aynı anda iki kaynak gerektirir: (1) **doğrusal bağımsız en az $k$ dikkat ağırlıklandırması** ($\operatorname{rank}(\mathbf{A}) = k$) ve (2) yeterli çıkış alanı olarak **toplam en az $k\,d_v$ çıktı koordinatı**.

<!--en:35d1c339-->
::: {.slide title="Çok Başlı Dikkat: Paralel Alt uzay Aramaları"}

<!--en:63cf87bb-->
[Çok Başlı Mimari]{.kicker}

<!--en:72ec7b7c-->
- **Alt uzay izdüşümleri ($i = 1, \ldots, H$):** Her $i$ başı, $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)} \in \mathbb{R}^{d \times d_h}$ aracılığıyla $\mathbf{X} \in \mathbb{R}^{n \times d}$ girdisini $d_h = d/H$ genişliğine izdüşürür:
  $$\mathbf{Z}_i = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_i^{(q)})(\mathbf{X}\mathbf{W}_i^{(k)})^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_i^{(v)}$$

<!--en:f5f4b316-->
- **Bitiştirme ve çıktı izdüşümü:** Tüm $H$ baş çıktısını $n \times H d_h$ boyutunda birleştirir ve $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$ ile başlar arasında karıştırır:
  $$\textrm{MHA}(\mathbf{X}) = [\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\,\mathbf{W}_o \in \mathbb{R}^{n \times d}$$

<!--en:097d2bc0-->
![Çok başlı dikkat H paralel alt uzay araması çalıştırır ve bitiştirilen çıktılarını izdüşürür.](../img/mdl-attention-multi-head.svg){.nostretch width=100%}

<!--en:2ae790b2-->
::: {.slide title="Parametre ve FLOP Sayıları H Değerinden Bağımsızdır"}

<!--en:0b56ca18-->
[Hesaplama Karmaşıklığı]{.kicker}

<!--en:f70d4a42-->
- **Baskın karmaşıklık ($d_h = d / H$ ile):**
  $$\textrm{Params} = 4d^2, \qquad \textrm{FLOPs} = 8nd^2 + 4n^2 d$$

<!--en:652f4034-->
- **Küçük GPT-2 katmanı ($d = 768, n = 1{,}024$):** $2.36\text{M}$ parametre, izdüşümler için $4.83\text{ GFLOPs}$ ve puanlar ile değer karıştırma için $3.22\text{ GFLOPs}$; $H = 1$ de olsa $H = 12$ de olsa bire bir aynıdır.

<!--en:b6e0d5c7-->
- **Neden $H = d$ ($d_h = 1$) seçilmez?** $d_h = 1$ olduğunda $q_i k_j$ skaler puanları $k_j$ cinsinden monotondur; bu yüzden sorgular yalnızca uç değerdeki anahtarlara odaklanabilir.

<!--en:08ed6180-->
::: {.slide title="Evrişim, Yineleme ve Dikkatin Karşılaştırılması"}

<!--en:4bd45711-->
[Dizi Katmanı Sınıflandırması]{.kicker}

<!--en:3ab708a0-->
| Katman türü | FLOP karmaşıklığı | Ardışık adım sayısı | En uzun yol uzunluğu |

<!--en:425f27f4-->
| **1B evrişim ($k$ çekirdekli)** | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |

<!--en:638c75be-->
| **Yineleme (RNN)** | $O(nd^2)$ | $O(n)$ | $O(n)$ |

<!--en:93ee534e-->
| **Özdikkat** | $O(nd^2 + n^2d)$ | **$O(1)$** | **$O(1)$** |

<!--en:5aed5527-->
- Özdikkat hem $O(1)$ paralel eğitim derinliğine hem de belirteçler arası $O(1)$ doğrudan yol uzunluğuna ulaşır; $4n^2d$ terimi yalnızca $n > 2d$ olduğunda $8nd^2$ terimini geçer.

<!--en:370a67c4-->
![Evrişim, yineleme ve özdikkatin bağlantısallığı, yol uzunluğu ve paralelliği.](../img/mdl-attention-cnn-rnn-self-attention.svg){.nostretch width=100%}

<!--en:fa2722e1-->
::: {.slide title="Tensör Yeniden Şekillendirme ve Devriklemeyle Başları Vektörleştirme"}

<!--en:db66b284-->
[Yığınlanmış Baş Ekseni]{.kicker}

<!--en:ddaf6310-->
- Bir Python döngüsü içinde $H$ ayrı matris çarpımı başlatmak yerine tüm başları tek seferde `(batch, n, H * d_h)` boyutuna izdüşürürüz.

<!--en:55afb9a1-->
- **`split_heads`:** Öznitelik eksenini `(batch, n, H, d_h)` şekline sokar ve `H` bir yığın boyutu gibi davransın diye `(batch, H, n, d_h)` elde etmek üzere `1` ile `2` eksenlerinin devriğini alır.

<!--en:334952a6-->
- **`merge_heads`:** $\mathbf{W}_o$ öncesinde `1` ile `2` eksenlerini geri çevirir ve `(H, d_h)` boyutlarını `H * d_h` biçiminde düzleştirir.

<!--en:6af436e6-->
![İzdüşümü alınmış (n, d) boyutlu bir tensörün d_h = d/H genişlikli H başa bölünmesi.](../img/mdl-attention-head-split.svg){.nostretch width=100%}

<!--en:ce33121d-->
::: {.slide title="MultiHeadAttention Modülünü Gerçekleştirme"}

<!--en:f18ec381-->
[Modül Gerçekleştirimi]{.kicker}

<!--en:ca0b4701-->
Tek bir modül hem çok başlı (`num_kv_heads = num_heads`) hem de gruplu sorgu dikkatini (`num_kv_heads < num_heads`) kapsar. Kurucu metot anahtar ve değer izdüşümlerini `num_kv_heads` sayısına göre boyutlandırır:

<!--en:df85fa8b-->
::: {.slide title="MultiHeadAttention Modülünü Gerçekleştirme (Devamı)"}

<!--en:f18ec381-2-->
[Modül Gerçekleştirimi]{.kicker}

<!--en:03e5b86b-->
İleri geçiş başları böler, her anahtar–değer başını kendi sorgu grubu boyunca tekrarlar ve dikkati uygular:

<!--en:9c538dbd-->
::: {.slide title="Tuzak: Doğrudan (B, H, n, d_h) Şekline Yeniden Şekillendirme"}

<!--en:8d193ffc-->
[Sessiz Tensör Hatası]{.kicker}

<!--en:9095a8ae-->
- **Doğru yöntem (önce yeniden şekillendirip sonra 1 ve 2 eksenlerini takas etme):** Her belirtecin $d$ boyutlu vektörünü $d_h$ genişliğinde $H$ bloğa böler.

<!--en:97d83595-->
- **Hatalı yöntem (`X.reshape(B, H, n, d_h)`):** Bellek $n$ dizi ekseni boyunca satır öncelikli olduğundan doğrudan yeniden şekillendirme ilk $n/H$ *belirteci* "baş 0" içine paketler.

<!--en:8c07284f-->
- **Sinsi şekil eşleşmesi:** Her iki işlem de `(B, H, n, d_h)` döndürdüğünden hiçbir şekil kontrolü hatayı yakalayamaz.

<!--en:cd3e01aa-->
::: {.slide title="İkisini de Kopyala Görevinde Eğitilmiş Çok Başlı Katmanlar"}

<!--en:63718f6d-2-->
[Deneysel Doğrulama]{.kicker}

<!--en:34c1f832-->
`MultiHeadAttention` modülünü ($d = 16$, $16$ genişliğine doldurulmuş $d_v = 8$ değerleri, tüm modellerde $4 \times 16^2 = 1{,}024$ parametre) ikisini de kopyala görevi üzerinde $2{,}000$ Adam adımı boyunca eğitiyoruz:

<!--en:b7a9f3b2-->
- **$H = 1$ baş:** Teoremimizle uyumlu biçimde $(0.50, 0.50)$ civarındaki dikkat ağırlıklarıyla $0.71 \approx \sqrt{1/2}$ bağıl hatasında takılır.

<!--en:c5aa7129-->
- **$H \in \{2, 4\}$ baş:** Kendiliğinden uzmanlaşır (bir baş $\mathbf{v}_1$ üzerine $> 0.80$ ağırlık koyarken diğer bir baş $\mathbf{v}_1$ üzerine $< 0.20$ koyar) ve bağıl hatayı `float32` yuvarlama düzeyine ($\sim 10^{-7}$) indirir.

<!--en:6e99c590-->
::: {.slide title="Gruplu Sorgu (GQA) ve Çoklu Sorgu Dikkati (MQA)"}

<!--en:88e40e22-->
[Anahtar–Değer Başı Paylaşımı]{.kicker}

<!--en:6067d522-->
- **Üretim darboğazı:** Otoregresif kod çözme geçmiş anahtarları ve değerleri GPU belleğinde önbelleğe alır (katman ve belirteç başına $2 \cdot H \cdot d_h$ kayan noktalı sayı).

<!--en:5e53a177-->
- **GQA ($H_{\textrm{kv}} < H$) ve MQA ($H_{\textrm{kv}} = 1$):** Her anahtar–değer başını $H / H_{\textrm{kv}}$ sorgu başından oluşan bir grup arasında paylaşarak KV önbelleğini $H / H_{\textrm{kv}}$ oranında küçültür (örneğin 16 bitlik küçük GPT-2 modelinde $12 \to 4$ olduğunda belirteç başına $36\text{ KiB} \to 12\text{ KiB}$).

<!--en:e79e3c2e-->
- **Alt uzay kapasite koşulu:** Paylaşılan değer başları belirteç başına $H_{\textrm{kv}} d_h$ koordinatı gerdiğinden $d_v$ boyutlu değerleri kopyalamak $H_{\textrm{kv}} d_h \ge d_v$ koşulunu gerektirir:

<!--en:11758bf4-->
![MHA, GQA ve MQA anahtar–değer başı paylaşım topolojileri.](../img/mdl-transformers-gqa.svg){.nostretch width=100%}

<!--en:eb302660-->
::: {.slide title="İkisini de Kopyala Görevinde Anahtar–Değer Paylaşımını Sınama"}

<!--en:63a4df4c-->
[GQA ve MQA Deneyleri]{.kicker}

<!--en:3d36885e-->
$d = 16$ ve $d_v = 8$ ile $(H, H_{\textrm{kv}}) \in \{(2, 1), (4, 2), (4, 1)\}$ düzenlerini değerlendirmek $H_{\textrm{kv}} d_h \ge d_v$ alt uzay kapasite eşiğini doğrular:

<!--en:656fed8b-->
- **Yeterli değer genişliği ($(2, 1)$ ve $(4, 2)$):** Her ikisi de $H_{\textrm{kv}} d_h = 8 = d_v$ sağlar ve $1{,}024$ yerine yalnızca $768$ parametre kullanarak ikisini de kopyala görevini makine hassasiyetinde ($\sim 10^{-7}$) çözer.

<!--en:17410334-->
- **Değer darboğazı ($(4, 1)$):** Dört sorgu başı (dört farklı ağırlıklandırma) içerir ancak yalnızca $H_{\textrm{kv}} d_h = 1 \times 4 = 4 < 8$ paylaşılan değer koordinatı bulunduğundan $0.71$ hata sınırına geri döner.

<!--en:cf220479-->
::: {.slide title="Özdikkat ve Çapraz Dikkat"}

<!--en:0bb26711-->
[Girdi Yönlendirme]{.kicker}

<!--en:2bb81190-->
- **Özdikkat (`attention(X, X, X)`):** Sorgular, anahtarlar ve değerlerin tümü aynı $\mathbf{X} \in \mathbb{R}^{n \times d}$ dizisinden gelir ve $n \times n$ boyutlu bir puan matrisi üretir.

<!--en:1a3e9b40-->
- **Çapraz dikkat (`attention(A, B, B)`):** Sorgular $\mathbf{A} \in \mathbb{R}^{n \times d}$ hedefinden, anahtarlar ve değerler ise $\mathbf{B} \in \mathbb{R}^{m \times d}$ kaynağından gelir ve $n \times m$ boyutlu bir puan matrisi üretir.

<!--en:2d72d086-->
- **Kaynak permütasyon değişmezliği:** Maskesiz çapraz dikkatte $\mathbf{B} \mapsto \boldsymbol{\Pi}\mathbf{B}$ satır permütasyonu $\mathbf{A}$ içindeki her sorgunun çıktısını değiştirmeden bırakır.

<!--en:21aa31d3-->
::: {.slide title="Kavram Kontrolü: Başlar, FLOPs ve GQA Kapasitesi"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:805ea78e-->
Çok başlı ölçekleme ve kapasite sınırları konusundaki anlayışınızı sınayın:

<!--en:5f1d915c-->
1. **FLOP kesişimi:** Gizli genişliği $d = 4{,}096$ ve baş sayısı $H = 32$ ($d_h = 128$) olan bir katmanda karesel puanlama ve karıştırma FLOP sayısı ($4n^2 d$), hangi $n$ dizi uzunluğunda doğrusal QKVO izdüşüm FLOP sayısına ($8nd^2$) eşit olur? $H$ değerini $64$ yapmak bu kesişimi değiştirir mi?

<!--en:ef42c541-->
2. **Genel $k$ değerli kopyalama sınırı:** Tek bir sorgu $k$ bağımsız Gauss değerini $[\mathbf{v}_1; \ldots; \mathbf{v}_k]$ getirmek için sabit $\mathbf{A} \in \mathbb{R}^{H \times k}$ dikkat ağırlık matrisine sahip $H$ baş kullanıyorsa en küçük bağıl karesel hata nedir?

<!--en:9fe3f06f-->
3. **Sözcük sırası değişmezliği:** *"Bob gave Alice the book"* oluşturmak üzere *Alice* ile *Bob* sözcüklerinin yerini değiştirirsek $H = 12$ başla *gave* konumundaki maskesiz özdikkat çıktısı değişir mi?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:95eb8e22-->
1. **$n = 2d = 8{,}192$ belirteç** ($4n^2d = 8nd^2 \iff n = 2d$). $H$ değerini $64$ yapmak hem baskın FLOP sayılarını hem de kesişim noktasını değiştirmeden bırakır.

<!--en:205a0e31-->
2. **$1 - \operatorname{rank}(\mathbf{A}) / k$** (çıktının $H d_h \ge k d_v$ alanına sahip olması koşuluyla); $H = 1$ ve $k = 2$ için $\operatorname{rank}(\mathbf{A}) = 1$ olduğundan $1 - 1/2 = 1/2$ elde edilir.

<!--en:abe3e9d3-->
3. **Hayır.** İki belirtecin yerini değiştirmek her başta bunların anahtarlarını ve değerlerini birlikte yer değiştirdiğinden *gave* konumundaki ağırlıklı toplam özdeş kalır; bu durum konumsal kodlamaları motive eder (§{sec_positional-information}).

<!--en:0492d443-->
::: {.slide title="Özet: Özdikkat ve Çoklu Başlar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:f1d94201-->
| Kavram / çeşitleme | Matematiksel biçim / boyut | Parametreler ve FLOPs | Temel yetenek / darboğaz |

<!--en:b08a16e8-->
| **Tek baş ($H=1$)** | $\mathrm{softmax}\!\left(\frac{\mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$ | $3d d_h$ parametre; $O(nd d_h + n^2 d_h)$ | Sorgu başına 1 karışım kurar; 2 değerli kopyalamada $\ge 1/2$ MSE |

<!--en:9bf608b4-->
| **Ayrı $\mathbf{W}_q \neq \mathbf{W}_k$** | Asimetrik $\mathbf{Q}\mathbf{K}^\top$ puan matrisi | Sorgu ve anahtar alt uzaylarını ayırır | Paylaşılan dönüşümlerin $s_{ij} \le \sqrt{s_{ii}s_{jj}}$ sınırından kurtulur |

<!--en:cdfc0045-->
| **Çok başlı (MHA)** | $[\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\mathbf{W}_o$, $d_h = d/H$ | **$4d^2$ parametre; $8nd^2 + 4n^2d$ FLOPs** | $H$ sayısından bağımsız maliyetle sorgu başına $H$ ayrı karışım |

<!--en:3d0b6926-->
| **Gruplu sorgu (GQA)** | $H$ sorgu başı $H_{\textrm{kv}}$ KV başını paylaşır | $(2 + 2 H_{\textrm{kv}}/H)d^2$ parametre | Üretim KV önbelleğini $H/H_{\textrm{kv}}$ oranında azaltır; $H_{\textrm{kv}}d_h \ge d_v$ gerekir |

<!--en:a1ea2100-->
| **Çoklu sorgu (MQA)** | Tüm $H$ sorgu başı $H_{\textrm{kv}} = 1$ KV başını paylaşır | $(2 + 2/H)d^2$ parametre | KV önbelleğinde en yüksek $H\times$ küçülme |

<!--en:a2172bd7-->
| **Çapraz dikkat** | `attention(A, B, B)` ($n$ sorgu, $m$ anahtar) | $O((n+m)d^2 + nmd)$ FLOPs | Bilgiyi $\mathbf{B}$ kaynağından $\mathbf{A}$ hedefine yönlendirir |
