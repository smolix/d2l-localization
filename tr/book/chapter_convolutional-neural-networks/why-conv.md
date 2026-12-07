<!--en:de6402d5-->
# Tam Bağlı Katmanlardan Evrişimlere

<!--en:eef99ec7-->
:numref:`chap_perceptrons` içindeki çok katmanlı algılayıcılar her görüntüyü sırasız bir sayı vektörüne düzleştirir: bu yaklaşım tablo verileri için uygundur ancak düzleştirme işlemi hangi piksellerin yan yana durduğunu sildiği için görüntülerde büyük israfa yol açar. Bir megapiksellik ($1000 \times 1000$) gri tonlamalı bir fotoğrafta mütevazı bir 1000 birimli gizli katman bile $10^6 \times 10^3 = 10^9$ ağırlık (fp32 biçiminde 4 GB) gerektirir; tam çözünürlüklü $1000 \times 1000$ boyutunda bir gizli harita ise $10^{12}$ ağırlık ister. Oysa doğal görüntüler keyfi birer milyon boyutlu vektöre hiç benzemez: komşu pikseller güçlü biçimde ilintilidir (yerellik) ve bir bıyık teli gibi görsel bir öznitelik çerçevenin neresinde görünürse görünsün aynı anlamı taşır (*ötelemeye eşdeğişim*).

<!--en:9ac408b5-->
Bu iki geometrik ilkeyi iki boyutlu bir piksel ızgarasını iki boyutlu bir gizli ızgaraya eşleyen yoğun bir katmana doğrudan dayatırsak ne olur? Yalnızca ötelemeye eşdeğişim $10^{12}$ ağırlığı yaklaşık $4 \times 10^6$ düzeyine indirir ve her gizli birimi küçük bir yerel komşulukla sınırlandırmak bunları birkaç yüze kadar düşürür. Her iki kısıtlamadan geriye kalan yapı bir *evrişim katmanıdır*.

<!--en:11b632d3-->
## Eşdeğişim ve Değişmezlik

<!--en:12014b14-->
Çocuk oyunu "Waldo Nerede?" (:numref:`img_waldo`), görsel algının tam zorluğunu yakalar. Kalabalık her sahne dikkat dağıtıcı öğelerle doludur ve Waldo beklenmedik bir yerde saklanır; buna karşın *Waldo'nun nasıl göründüğü*, *nerede durduğuna* bağlı değildir. Dolayısıyla tek bir Waldo algılayıcısını görüntü boyunca tarayarak her konumda bire bir aynı kuralı kullanıp her yamanın Waldo ile ne kadar güçlü eşleştiğini puanlayabiliriz. Modern nesne algılama :cite:`Girshick.Donahue.Darrell.ea.2014` ve anlamsal bölütleme :cite:`Long.Shelhamer.Darrell.2015` hatları doğrudan bu fikir üzerine inşa edilir.

<!--en:9adfb91b-->
![Waldo'yu bulabilir misiniz (görüntü: William Murphy (Infomatique) izniyle)?](../img/waldo-football.jpg)

<!--en:78a61406-->
Bu sezgi bir görü ağının erken katmanları için iki yol gösterici ilkeye işaret eder:

<!--en:0d9b406b-->
1. Nerede göründüğünden bağımsız olarak aynı yerel yamaya özdeş tepki vermelidirler; böylece girdiyi kaydırmak çıktıyı da aynı miktarda kaydırır.

<!--en:57981b65-->
1. Görüntünün uzak kısımlarıyla ilgilenmeden yalnızca küçük yerel komşuluklara odaklanmalıdırlar; buna *yerellik* ilkesi denir.

<!--en:cff4ba40-->
Sonraki katmanlar bu yerel tepkileri aşamalı olarak daha büyük ve daha soyut örüntüler halinde birleştirerek tüm görüntü düzeyinde bir tahmine ulaşabilir.

<!--en:32911ddc-->
İlk ilkeyi biçimselleştirmek için bir görüntüyü $v = (v_1, v_2)$ kayması kadar öteleyen ve $(i, j)$ pikselini $(i + v_1, j + v_2)$ konumuna taşıyarak $[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$ eşitliğini sağlayan kaydırma operatörünü $T_v$ ile gösterelim. Görüntüden görüntüye bir $f$ eşlemesi, girdisini kaydırmak çıktısını da bire bir aynı vektör kadar kaydırıyorsa *ötelemeye eşdeğişimli*; görüntüden etikete bir eşleme ise girdisini kaydırmak çıktısını hiç değiştirmiyorsa *öteleme değişmez* olarak adlandırılır:

<!--en:a03a79ee-->
:numref:`fig_why_conv_equivariance`, ötelemeye eşdeğişimi değişmeli bir diyagram olarak gösterir. Burada $f$, küçük bir şablonu görüntünün her penceresiyle eşleştirir (az sonra türeteceğimiz işlemin ta kendisi). Önce kaydırıp sonra eşleştirmek, önce eşleştirip sonra kaydırmakla özdeş haritayı üretir.

<!--en:4bcbf106-->
![Ötelemeye eşdeğişim. Girdi birlerden oluşan $2\times 2$ boyutunda bir yama içerir ve $f$ her $2\times 2$ pencereyi bu yamayla karşılaştırır; dolayısıyla bir pencerenin yamanın tamamını kapladığı yerde tepki 4 olur. Girdiyi $v = (3, 2)$ kadar kaydırıp ardından $f$ uygulamak (alt satır), önce $f$ uygulayıp ardından tepkiyi kaydırmakla (sağ sütun) aynı haritayı verir.](../img/why-conv-equivariance.svg)

<!--en:62983fa5-->
İş bölümünün ne kadar net olduğuna dikkat edin: *eşdeğişim* bir örüntünün *nerede* göründüğünü korurken, *değişmezlik* konumu atar. Bir Waldo algılayıcısı puan haritasının sahne boyunca Waldo'yu izlemesi için eşdeğişimli olmalıdır; "bu resimde Waldo var mı?" şeklindeki evet-hayır sorusunu yanıtlamak ise en sonda eşdeğişimli haritayı uzay boyunca toplayarak (örneğin en büyük değerini alarak) sağlanan değişmez bir işlem olmalıdır.

<!--en:173ce326-->
## Tam Bağlı Katman Üzerindeki Kısıtlamalar

<!--en:687768a8-->
Ağırlık matrisinin tamamını çizebildiğimiz tek boyutta her iki kısıtlama da son derece açık biçimde görülür. Tam bağlı bir katman aracılığıyla $h_i = u_i + \sum_k W_{i,k} x_k$ biçiminde sekiz gizli birime eşlenen sekiz örnekli bir $x_0, \ldots, x_7$ sinyalini ele alın. Bu katmanın $8 \times 8$ ağırlık matrisinin :numref:`fig_why_conv_weight_sharing` panel (a) içinde gösterilen 64 bağımsız elemanı vardır.

<!--en:7c15e517-->
![8 örnekli (sütunlar) tek boyutlu bir sinyali 8 gizli birime (satırlar) eşleyen doğrusal bir katmanın ağırlıkları. Aynı renkler eşit ağırlıkları gösterir; beyaz sıfırdır. (a) Tam bağlı: her ağırlık serbesttir. (b) Ötelemeye eşdeğişimli: bir ağırlık yalnızca girdi ile çıktı arasındaki kaymaya bağlı olduğundan matris her köşegen boyunca sabittir. (c) Eşdeğişimli ve yerel: yalnızca $-1$, $0$ ve $1$ kaymaları sıfırdan farklı ağırlıklara sahiptir.](../img/why-conv-weight-sharing.svg)

<!--en:50da4510-->
Ötelemeye eşdeğişim $\mathbf{W}$ üzerine nasıl bir koşul getirir? Bir an için ek girdileri yok sayarak (aşağıdaki kanıtımız tüm ek girdilerin birbirine eşit olması gerektiğini gösterir) katmana $k$ örneğinde tek bir 1 bulunan bir birim dürtü verin: katman $\mathbf{W}$ matrisinin $k$. sütununu üretir. Bu dürtüyü $k + 1$ konumuna kaydırdığınızda katman ($k + 1$). sütunu üretir. Eşdeğişim, ($k + 1$). sütunun $k$. sütunun bir satır aşağı kaydırılmış haline eşit olmasını, yani $W_{i+1, k+1} = W_{i, k}$ olmasını zorunlu kılar. Sonuç olarak panel (b) içinde gösterildiği gibi $\mathbf{W}$ her köşegen boyunca sabit olmalıdır (bir *Toeplitz* matrisi). Her köşegen tek bir göreli $a = k - i$ kaymasına karşılık gelerek 64 serbest ağırlığı yalnızca 15 ağırlığa ($-7$ ile $7$ arasındaki kaymalar) düşürür.

<!--en:d1306670-->
Yerellik, kalan bu 15 ağırlığın da neredeyse tamamını budar. Her gizli birimi yalnızca 1 uzaklık içindeki komşulara bakacak biçimde kısıtlamak $\{-1, 0, 1\}$ dışındaki her kaymayı sıfırlayarak panel (c) içinde her satır boyunca tekrarlanan yalnızca 3 paylaşılan ağırlık bırakır. Katman artık tüm sinyal boyunca 3 ağırlıklı küçücük bir şablonu tarar. Türetimin tamamı küçük ölçekte bundan ibarettir; iki boyutlu görüntülere geçmek yalnızca ikinci bir uzamsal indis ekler.

<!--en:c40f013b-->
Görüntülerde hem $\mathbf{X}$ girdisi hem de $\mathbf{H}$ gizli gösterimi iki boyutlu ızgaralardır; $(k, l)$ konumunda $[\mathbf{X}]_{k,l}$ girdi pikseli ve $(i, j)$ konumunda $[\mathbf{H}]_{i,j}$ gizli birimi yer alır. Her gizli birimi her piksele bağlamak, bir $\mathbf{U}$ ek girdi matrisinin yanında ağırlıkları dördüncü mertebeden bir $\mathsf{W}$ tensörüne dönüştürür:

<!--en:509475b9-->
Her iki kısıtlama da bir pikselin $(i, j)$ gizli birimine *göre* nerede durduğuna bağlı olduğundan, $a = k - i$ ve $b = l - j$ kaymalarına göre yeniden indisleyerek $[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$ tanımını yapıyoruz:

<!--en:82c1d42a-->
Burada $a$ ve $b$ hem pozitif hem de negatif kaymaları tarar. Bu yeniden indisleme tamamen biçimseldir: henüz parametre sayısını azaltmadan yalnızca $\mathsf{W}$ tensörünü köşegenleri boyunca okuyoruz. $1000 \times 1000$ boyutunda bir gizli ızgaraya eşlenen $1000 \times 1000$ boyutundaki bir görüntüde bu tek katman hâlâ $10^6 \times 10^6 = 10^{12}$ ağırlık gerektirir.

<!--en:c60a638e-->
### Ötelemeye Eşdeğişim

<!--en:4b50c132-->
Tıpkı tek boyutta olduğu gibi :eqref:`eq_mlp_fourth_order` biçimindeki bir katman, ancak ve ancak ağırlıkları ve ek girdisi $(i, j)$ konumundan bağımsız olduğunda ötelemeye eşdeğişimlidir. Paylaşılan ağırlıkların eşdeğişim sağladığını kontrol etmek tek satır sürer; evrişimi kaçınılmaz kılan ise bu önermenin tersidir, çünkü eşdeğişim başka hiçbir doğrusal seçenek bırakmaz.

<!--en:4758f4ad-->
Sınırları temiz biçimde ele almak için (kaymanın sonlu bir çerçevenin kenarından pikselleri dışarı ittiği durumlar), görüntüyü destek bölgesinin dışında sıfırlarla dolgulanmış sonsuz bir ızgaraya gömüyoruz; böylece hiçbir bilgi ızgaranın dışına çıkmaz. Sonlu görüntülerde eşdeğişim sınırlardan uzakta tam olarak geçerlidir; bu ayrıntıyı :numref:`sec_padding` içinde ele alıyoruz.

<!--en:227468d0-->
**Önerme.** (Sonlu sayıda sıfır dışı piksele sahip) girdinin ve gizli gösterimin sonsuz ızgara üzerinde yaşadığını varsayalım. :eqref:`eq_mlp_fourth_order` ile verilen katmanın her $v$ kayması için ötelemeye eşdeğişimli olması, ancak ve ancak tüm $i, j, a, b$ değerleri için $[\mathbf{U}]_{i,j} = u$ ve $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ olacak biçimde bir $u$ skaleri ve bir $\mathbf{K}$ matrisinin var olmasıyla mümkündür.

<!--en:80c83d83-->
**Kanıt.** Ağırlıklar da ek girdi de $(i, j)$ konumuna bağlı değilse, girdiyi $v$ kadar kaydırmak çıktıyı doğrudan $v$ kadar kaydırır:

<!--en:df55eda6-->
Tersine, katmanın eşdeğişimli olduğunu varsayalım. Tamamı sıfırlardan oluşan görüntü her kayma altında değişmezdir ve $\mathbf{U}$ matrisine eşlenir; bu da tüm $v$ değerleri için $\mathbf{U} = T_v \mathbf{U}$ olmasını zorunlu kılar, dolayısıyla ek girdi sabit bir $u$ değeri olmalıdır. Her iki taraftan $u$ çıkarmak doğrusal kısmın tek başına da eşdeğişimli olduğunu gösterir. Katmana $(k, l)$ konumunda tek bir 1 ve diğer her yerde sıfır içeren bir görüntü verin: $(i, j)$ konumundaki tepkisi $[\mathsf{W}]_{i,j,k,l}$ olur. Bu dürtüyü $v$ kadar kaydırmak onu $(k + v_1, l + v_2)$ konumuna taşır ve eşdeğişim $[\mathsf{W}]_{i, j, k+v_1, l+v_2} = [\mathsf{W}]_{i-v_1, j-v_2, k, l}$ eşitliğini gerektirir. $(k, l) = (a, b)$ ve $v = (i, j)$ koymak, $(i, j)$ konumundan bağımsız olan $[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{i,j,i+a,j+b} = [\mathsf{W}]_{0,0,a,b}$ sonucunu verir. $\blacksquare$

<!--en:159b4f9b-->
Kısacası, katmanı tek bir parlak pikselle yoklamak her konumun bire bir aynı ağırlıkları paylaşmasını zorunlu kılarak katmanı şu biçime indirger:

<!--en:f4f8e981-->
Artık her gizli birim kendi koordinatlarına ortalanmış aynı $\mathbf{K}$ örüntüsünü uygular. Sıfır dolgulu $1000 \times 1000$ boyutundaki bir görüntüde yalnızca $a, b \in [-999, 999]$ kaymaları sıfır dışı bir piksele temas eder; bu da $10^{12}$ ağırlığı $1999^2 \approx 4 \times 10^6$ düzeyine indirir.

<!--en:5d2de8a7-->
### Yerellik

<!--en:c55c08b0-->
Tek bir filtre için dört milyon ağırlık hâlâ çok fazladır ve bu ağırlıkların çoğu bir gizli birimi görüntünün öbür ucundaki piksellere bağlar. *Yerelliği* dayatmak ($[\mathbf{H}]_{i,j}$ değerinin her eksen boyunca yalnızca $\Delta$ uzaklık içindeki piksellere bağlı olmasını şart koşmak), $|a| > \Delta$ veya $|b| > \Delta$ olduğunda $[\mathbf{K}]_{a, b} = 0$ atayarak şu ifadeyi verir:

<!--en:76bc2a3e-->
Artık her gizli birim yalnızca $(2\Delta+1)^2$ paylaşılan ağırlık ve bir ek girdi kullanarak $(i, j)$ merkezli $(2\Delta+1) \times (2\Delta+1)$ boyutunda bir yerel pencere üzerinden ağırlıklı toplam hesaplar: $\Delta = 1$ ($3 \times 3$ pencere) için 9 ağırlık veya $\Delta = 5$ için 121 ağırlık. $\Delta$ tipik olarak 10'un oldukça altında seçildiğinden, gizli haritanın tam uzamsal çözünürlüğü korunurken $4 \times 10^6$ ağırlığın yerini birkaç düzine ya da birkaç yüz ağırlık alır.

<!--en:cc0521a8-->
:eqref:`eq_conv-layer` ifadesi, *evrişimli sinir ağlarının* (CNN'ler) yapı taşı olan bir *evrişim katmanını* tanımlar. Paylaşılan $\mathbf{K}$ matrisine *evrişim çekirdeği* veya *filtre* adı verilir. Uzamsal ve zamansal ağırlık paylaşımının erken öncüleri arasında konuşma tanıma için zaman gecikmeli sinir ağları :cite:`Waibel.Hanazawa.Hinton.ea.1989` ile :citet:`Zhang.ea.1988` çalışmasında önerilen öteleme değişmez ağlar yer alır.

<!--en:1eac75f5-->
En önemli nokta, hipotez sınıfının yerel ve ötelemeye eşdeğişimli eşlemelerle sınırlandırılması sayesinde parametre sayısının $10^{12}$ değerinden $(2\Delta + 1)^2$ değerine küçülmüş olmasıdır. Bu yerleşik *tümevarımsal yanlılık* (:numref:`sec_generalization_deep`), öznitelikler yerel ve konumdan bağımsız olduğunda (kenarlar ve dokular gibi) örneklem verimliliğini çarpıcı biçimde artırır; bununla birlikte tek bir katman özdeş yamaları yalnızca mutlak konuma bakarak ayırt edemez (örneğin bir vesikalık fotoğrafın üst kısmına yakın bir göz ile daha aşağıdaki bir burun deliği). Doğrusal olmayan dönüşümlerle birlikte birden fazla katmanı üst üste dizmek, daha derin birimlerin aşamalı olarak genişleyen bölgeler boyunca bağlamı birleştirmesine olanak tanır.

<!--en:e5caaa8c-->
## Evrişim ve Çapraz Korelasyon

<!--en:2685cbd7-->
Tam anlamıyla konuşmak gerekirse derin öğrenmede kullanılan "evrişim" adı küçük bir adlandırma sapmasıdır. Matematikte tek boyutlu iki fonksiyonun ayrık *evrişimi* ($\mathbb{R}^d$ üzerinde karşılığı integral olmak üzere) $(f * g)(i) = \sum_a f(a) g(i-a)$ olarak tanımlanır ve $f$ ile $g$ fonksiyonunun *ters çevrilmiş*, kaydırılmış bir kopyası arasındaki örtüşmeyi ölçer. İki boyutta bu ifade şöyle yazılır:

<!--en:6d41e24f-->
Bunu $\mathbf{X}$ matrisini $(i - a, j - b)$ yerine $(i + a, j + b)$ noktasında indisleyen :eqref:`eq_conv-layer` ile karşılaştırın. $a$ yerine $-a$ ve $b$ yerine $-b$ koymak, :eqref:`eq_conv-layer` ifadesinin $\mathbf{X}$ ile ters çevrilmiş $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$ çekirdeğinin matematiksel evrişimi olduğunu ortaya koyar:

<!--en:dc12f185-->
Ters çevirme işlemi çekirdeği her iki eksen boyunca yön değiştirterek sol üst ağırlığın sağ alt ağırlık haline gelmesini sağlar (:numref:`fig_conv_flipped_kernel`).

<!--en:80c9ec72-->
![Satır ve sütunları $a$ ve $b$ kaymalarıyla indislenmiş bir $3 \times 3$ boyutlu $\mathbf{K}$ çekirdeği ve ters çevrilmiş kopyası $\mathbf{K}'$. Ters çevirme her iki eksenin yönünü değiştirir: gölgeli iki ağırlık $(-1, -1)$ ve $(-1, 0)$ kaymalarından $(1, 1)$ ve $(1, 0)$ konumlarına taşınır. $\mathbf{K}$ ile çapraz korelasyon, $\mathbf{K}'$ ile evrişimdir.](../img/conv-flipped-kernel.svg)

<!--en:5ee1bcc7-->
Ters çevrilmemiş işlemin doğru adı *çapraz korelasyondur*. CNN çekirdekleri veriden öğrenildiği için bu ayrımın ifade gücü üzerinde hiçbir etkisi yoktur: $\mathbf{K}$ ile çapraz korelasyon yapan bir katman, $\mathbf{K}'$ ile evrişim yapan bir katmanla bire bir aynı fonksiyon ailesini öğrenir. Derin öğrenme çerçeveleri çapraz korelasyon hesaplayıp buna evrişim der; biz de bu kitap boyunca bu standart uzlaşıyı izliyoruz.

<!--en:a2c36647-->
## Kanallar

<!--en:2da7a27a-->
Şimdiye kadar hem girdileri hem de gizli haritaları tek birer gri tonlamalı ızgara olarak ele aldık. Gerçek renkli fotoğraflarda piksel başına üç yoğunluk değeri (kırmızı, yeşil ve mavi) bulunur; dolayısıyla bir görüntü, elemanları $[\mathsf{X}]_{c,i,j}$ olan $3 \times \textrm{height} \times \textrm{width}$ şeklinde üçüncü mertebeden bir $\mathsf{X}$ tensörüdür. Baştaki *kanal* ekseni her uzamsal piksele bir öznitelik vektörü bağlar ve bir çekirdek hem yerel uzamsal pencere hem de tüm girdi kanalları üzerinden toplama yapar.

<!--en:054e1f79-->
Aynı ölçüde önemli bir diğer nokta da tek bir çekirdeğin yalnızca tek bir görsel örüntüyü yakalayan tek bir tepki haritası (:numref:`fig_waldo_mask` içindeki Waldo puan haritası gibi) üretmesidir. Zengin görsel gösterimler pek çok örüntünün (yönlü kenarlar, köşeler, renk karşıtlıkları, dokular) paralel olarak algılanmasını gerektirir; bu nedenle $\mathsf{H}$ gizli gösterimi de bir *çıktı kanalı* ekseni boyunca üst üste dizilmiş üçüncü mertebeden bir tensöre dönüşür. Her $o$ çıktı kanalının kendine ait öğrenilmiş çekirdek dilimi ve $u_o$ ek girdisi vardır; bu da $\mathsf{K}$ yapısını dördüncü mertebeden bir tensör haline getirir:

<!--en:65beb6c1-->
Burada $c$ girdi kanallarını, $o$ ise çıktı kanallarını indisler; bölüm boyunca bu önce çıktı sonra girdi kanalı kuralını koruyoruz. Her çıktı kanalı öğrenilmiş belirli bir özniteliğin ızgara boyunca nerede ortaya çıktığını haritaladığından gizli kanallara *öznitelik haritaları* da denir ve bu dizilimin tamamı bir sonraki katmana beslenir. $c_\textrm{i}$ girdi kanalı ve $c_\textrm{o}$ çıktı kanalı olduğunda katman $(2\Delta+1)^2 c_\textrm{i} c_\textrm{o}$ ağırlık ve $c_\textrm{o}$ ek girdi gerektirir. Dolayısıyla bir RGB görüntüyü 64 öznitelik haritasına eşleyen bir $3 \times 3$ katman, görüntünün çözünürlüğünden tamamen bağımsız olarak yalnızca $9 \cdot 3 \cdot 64 + 64 = 1{,}792$ parametre içerir.

<!--en:be185e73-->
![Bir Waldo algılayıcısı: Waldo ile eşleşen bir çekirdeğin tepkisi onun konumunda tepe yapar (görüntü: William Murphy (Infomatique) izniyle).](../img/waldo-mask.jpg)

<!--en:daa61dce-->
Bu türetimdeki hiçbir adım iki boyuta özgü değildir: bire bir aynı mantık, ses örnekleri veya metin belirteçleri üzerinde kayan tek boyutlu evrişimleri ve video kareleri ya da hacimsel tıbbi taramalar üzerinde kayan üç boyutlu evrişimleri verir.

<!--en:904f7cf3-->
:eqref:`eq_conv-layer-channels` ifadesi bu bölümün geri kalanının temelini oluşturur. Bu ifadeyi idealleştirilmiş sonsuz bir ızgara üzerinde türettiğimiz için üç pratik sorun geriye kalır: sonlu görüntü sınırlarını ele almak, daha derin birimlerin görüntünün ne kadarını görebildiğini genişletmek ve uzamsal öznitelik haritalarını görüntü düzeyinde tek bir kararda toplamak (sahnede *herhangi bir yerde* Waldo'nun görünüp görünmediği gibi). Ancak önce :eqref:`eq_conv-layer` ifadesini kodda hayata geçiriyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:e36b09e5-->
Bir görüntüyü yapısız bir vektöre düzleştirmek yoğun katmanları başa çıkılamayacak kadar büyütür (megapiksellik bir görüntüyü eşit boyutlu bir gizli ızgaraya eşlemek için $10^{12}$ ağırlık). Görüntülere ilişkin iki doğal varsayım bu sayıyı birkaç yüze indirir: *ötelemeye eşdeğişim* (sonsuz ızgara üzerinde kanıtlandığı üzere) her uzamsal konumun tek bir çekirdeği paylaşmasını zorunlu kılar, *yerellik* ise bu çekirdeği küçük bir pencereyle sınırlandırır. Ortaya çıkan katman çapraz korelasyon hesaplar (derin öğrenmede evrensel olarak evrişim diye adlandırılır) ve çoklu girdi ile çıktı kanallarını üst üste dizmek, parametre sayılarını görüntü boyutundan bağımsız tutarken tek bir katmanın birçok görsel örüntüyü eşzamanlı algılamasını sağlar. Bu kazançlar doğrudan tümevarımsal yanlılıktan kaynaklanır: bir evrişim katmanı uzamsal yapılı verilerde güçlü genelleme elde etmek uğruna konuma bağlı keyfi eşlemelerden vazgeçer.

<!--en:2294243a-->
## Alıştırmalar

<!--en:994fc53e-->
1. **Halka üzerinde ağırlık paylaşımı.** Son örnekten hemen sonraki örneğin yeniden ilk örnek olduğu, böylece kaydırmanın hiçbir bilgi kaybettirmediği periyodik bir ızgara üzerindeki dört örnekli bir sinyal için :numref:`fig_why_conv_weight_sharing` içindeki argümanı tekrarlayın.
    1. Katmana sırayla her örnekte tek bir 1 verin ve ötelemeye eşdeğişimli bir katmanın $4 \times 4$ ağırlık matrisini yazın. Bu matrisin kaç serbest ağırlığı vardır? Sıfırlarla çevrili dört örneğin $2 \cdot 4 - 1 = 7$ kaymasıyla karşılaştırın.
    1. $-1$, $0$ ve $1$ kaymalarıyla yerelliği dayatın. Matrisin hangi elemanları sıfırdan farklıdır ve bunların hangilerinin şeklin panel (c) kısmında bir karşılığı yoktur?

<!--en:21deb4f8-->
2. **Evrişimin değişme özelliği.**
    1. :eqref:`eq_2d-conv-discrete` ile verilen evrişimin değişmeli olduğunu, yani $f * g = g * f$ eşitliğini sağladığını kanıtlayın.
    1. $f$ girdisi ve $g$ çekirdeği ile :eqref:`eq_conv-layer` içindeki işlem olan $(f \star g)(i, j) = \sum_a \sum_b f(i+a, j+b)\, g(a, b)$ çapraz korelasyonunu tanımlayın. $(g \star f)(i, j)$ değerini $f \star g$ değerleri cinsinden ifade edin ve bu ifadeye dayanarak çapraz korelasyonun değişmeli olup olmadığına karar verin.

<!--en:7773c061-->
3. **Ses için evrişimler.** Ses verileri sıklıkla örneklerden oluşan tek boyutlu bir dizi olarak temsil edilir.
    1. :eqref:`eq_conv-layer` ifadesinin tek boyutlu karşılığını türetin.
    1. Zamanda yerel ve ötelemeye eşdeğişimli bir katmanın iyi uyum sağladığı bir ses görevi ve uyum sağlamadığı bir ses görevi belirtin. Her seçiminizi gerekçelendirin.
    1. Bir spektrogram, bir ses kaydını eksenleri zaman ve (hertz cinsinden doğrusal ölçekte) frekans olan iki boyutlu bir dizi olarak temsil eder. Her eksen için ötelemeye eşdeğişimin makul bir varsayım olup olmadığını belirtin ve yanıtınızı o eksen boyunca yapılan bir kaydırmanın sese ne yaptığına dayanarak gerekçelendirin. Ardından aynı soruyu logaritmik ölçekli bir frekans ekseni için yanıtlayın.

<!--en:68319090-->
4. **Eşdeğişim ve değişmezlik.** Evrişimli bir sınıflandırıcı, aralarında doğrusal olmayan dönüşümler bulunan üst üste dizilmiş :eqref:`eq_conv-layer-channels` katmanlarıyla $h(\mathsf{X})$ öznitelik haritalarını ve ardından bir $g$ başlığıyla $g(h(\mathsf{X}))$ tahminini hesaplıyor.
    1. Son sütundan sonraki sütunun yeniden ilk sütun olduğu, kendi üzerine sarılan periyodik bir ızgara varsayın; bu ızgara üzerinde önermedeki argüman gereği $h$ ötelemeye eşdeğişimlidir. $g$ başlığının $h(\mathsf{X})$ çıktısının her kanalının tüm konumlar üzerinden ortalamasını aldığını kabul edin. :eqref:`eq_equivariance_invariance` ifadesini kullanarak tahminin öteleme değişmez olduğunu gösterin.
    1. Bir görüntü $3 \times 3$ boyutundaki bir ızgaranın dokuz hücresinden birinde tek bir rakam gösteriyor ve görev bu hücreyi adlandırmak. İlk şıktaki sınıflandırıcının bu görevi neden çözemeyeceğini açıklayın. Aynı $h(\mathsf{X})$ öznitelik haritalarından bu görevi çözen bir $g$ başlığı tanımlayın.

<!--en:a755c6d5-->
5. **Dönmeye eşdeğişim.** ● Bu bölümdeki önerme ağırlık paylaşımını kaymalara göre eşdeğişimden türetmişti. Aynı soruyu dönmeler için sorun. Önermedeki sonsuz ızgara üzerinde $R$, bir görüntüyü başlangıç noktası etrafında $90^\circ$ döndürsün: $[R\mathbf{X}]_{i,j} = [\mathbf{X}]_{-j,i}$.
    1. :eqref:`eq_conv-layer` evrişim katmanının her $\mathbf{X}$ görüntüsü için $f(R\mathbf{X}) = R f(\mathbf{X})$ koşulunu sağlamasının, ancak ve ancak tüm $(a, b)$ kaymaları için $[\mathbf{K}]_{a,b} = [\mathbf{K}]_{-b,a}$ olmasıyla mümkün olduğunu gösterin.
    1. $\Delta = 1$ için böyle bir çekirdeğin kaç serbest ağırlığı vardır? Bir görüntüye verdiği tepkinin, görüntü değerlendirilen piksel etrafında $90^\circ$ döndürüldüğünde değişmediğini, dolayısıyla dikey bir kenarı yatay bir kenardan ayırt edemediğini gösterin.
    1. Tek bir çekirdeği kısıtlamak yerine, çekirdekleri kısıtlanmamış tek bir $\mathbf{K}$ çekirdeğinin $0^\circ$, $90^\circ$, $180^\circ$ ve $270^\circ$ döndürülmüş kopyaları olan dört çıktı kanalı kullanın. Girdiyi döndürmenin her çıktı haritasını döndürdüğünü ve dört kanala döngüsel permütasyon uyguladığını gösterin. Bu katman, ilk şıktaki kısıtlanmış çekirdeğin kaybettiği neyi korur?

<!--en:ad409fba-->
[Tartışmalar](https://d2l.discourse.group/t/64)

<!--en:23eb38f8-->
Tam Bağlı Katmanlardan Evrişimlere<br>**ötelemeye eşdeğişim · yerellik · ağırlık paylaşımı · çapraz korelasyon · kanallar**

<!--en:3b89280e-->
::: {.slide title="Yoğun Katmanlar Yüksek Çözünürlüklü Görüntülerde Neden Başarısız Olur?"}

<!--en:c1155a99-->
[Ölçeklenme Darboğazı]{.kicker}

<!--en:3a97f384-->
- **Tam bağlantılı karesel patlama:** $1000 \times 1000$ boyutundaki bir görüntüyü eşit boyutlu bir gizli ızgaraya eşlemek $10^{12}$ ağırlık gerektirir (gri tonlamalıda **4 TB**, RGB'de **36 TB**).

<!--en:87917efb-->
- **Dar izdüşümler bile yetersiz kalır:** 1 MP RGB bir kareyi yalnızca 300 gizli birime izdüşürmek bile $9 \times 10^8$ ağırlık (**3.6 GB**) gerektirir.

<!--en:a642b4ad-->
- **Temel neden:** Yoğun katmanlar her girdi–çıktı koordinat çiftine ayrı ağırlıklar atar ve 2B uzamsal yakınlığı yok sayar.

<!--en:aae17c5f-->
::: {.slide title="Görsel Algı İki Uzamsal Simetriye Dayanır"}

<!--en:50ccdc3d-->
["Waldo Nerede?" Sezgisi]{.kicker}

<!--en:5183f8a0-->
Karmaşık bir görsel sahnede hedef bir örüntüyü bulmak, erken görü katmanlarını yöneten iki geometrik ilkeyi açıklar:

<!--en:51cf2a23-->
- **Konumdan bağımsız görünüm:** Waldo'nun nasıl göründüğü nerede durduğuna bağlı değildir; dolayısıyla tek bir yerel şablon sahnenin her yamasını tarayabilir.

<!--en:fa9adf73-->
- **Ötelemeye eşdeğişim:** Girdi görüntüsünü kaydırmak, algılayıcının tepki haritasını bire bir aynı miktar kadar kaydırır.

<!--en:33378b1f-->
- **Yerellik:** Erken öznitelik algılayıcılarının her pikselin etrafındaki küçük bir komşuluğu incelemesi yeterlidir; küresel bağlamı toplamak daha derin katmanlara bırakılır.

<!--en:cc3cedc3-->
::: {.slide title="Ötelemeye Eşdeğişim ve Öteleme Değişmezliği"}

<!--en:00a942ee-->
[Uzamsal Simetrileri Biçimselleştirme]{.kicker}

<!--en:6794dc13-->
- **Kaydırma operatörü $T_v$:** $[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$ olacak biçimde görüntüyü $v = (v_1, v_2)$ kadar öteler.

<!--en:05db6145-->
- **Eşdeğişim ($f(T_v \mathbf{X}) = T_v f(\mathbf{X})$):** Öznitelik haritaları girdiyle birlikte kayarak konumlandırma için örüntülerin *nerede* oluştuğunu korur.

<!--en:20bc109d-->
- **Değişmezlik ($f(T_v \mathbf{X}) = f(\mathbf{X})$):** Tüm görüntü sınıflandırıcıları nihai etiketin kaymadan bağımsız olması için eşdeğişimli haritaları uzay boyunca ortaklar.

<!--en:0a7c2355-->
::: {.slide title="Değişmeli Bir Diyagram Olarak Eşdeğişim"}

<!--en:8b462a97-->
[Önce Kaydır Sonra Filtrele ile Önce Filtrele Sonra Kaydır Eşittir]{.kicker}

<!--en:b2560476-->
$f$ her $2 \times 2$ pencereyi birlerden oluşan bir $2 \times 2$ yamaya karşı puanladığında diyagram etrafındaki iki yol da özdeş çıktı ızgarasını üretir:

<!--en:a41b1c52-->
**Değişme özelliği:** Girdiyi $v = (3, 2)$ kadar kaydırıp ardından $f$ filtresini uygulamak (alt yol), önce $f$ uygulayıp çıktıyı $v$ kadar kaydırmakla (sağ yol) bire bir aynı tepki haritasını verir.

<!--en:bcda1502-->
::: {.slide title="1B Sezgi: 64 Ağırlıktan Önce 15'e, Sonra 3'e"}

<!--en:5df8652b-->
[1B Durumda Toeplitz Yapısı ve Yerellik]{.kicker}

<!--en:8371d424-->
8 gizli birime eşlenen ($h_i = u_i + \sum_k W_{i,k} x_k$) 8 örnekli 1B bir sinyalde her geometrik kısıtlama $8 \times 8$ boyutundaki $\mathbf{W}$ ağırlık matrisini budar:

<!--en:9fc3fee7-->
- **(a) Tam bağlı (64 ağırlık):** Her $W_{i,k}$ elemanı bağımsızdır.

<!--en:f27032e2-->
- **(b) Eşdeğişimli / Toeplitz (15 ağırlık):** $k$ konumundaki bir birim dürtüyü $k+1$ konumuna kaydırmak çıktıyı bir satır aşağı kaydırır ($W_{i+1,k+1} = W_{i,k}$) ve $\mathbf{W}$ matrisini her $a = k - i \in \{-7,\dots,7\}$ köşegeni boyunca sabit kılar.

<!--en:19279bc2-->
- **(c) Eşdeğişimli + Yerel (3 ağırlık):** Her birimi $\Delta = 1$ uzaklık içindeki komşularla kısıtlamak $|a| > 1$ olan tüm köşegenleri sıfırlayarak her satır boyunca taranan 3 elemanlı tek bir çekirdek bırakır.

<!--en:80c82f1a-->
::: {.slide title="2B Yoğun Bir Katmanı Göreli Kaymalara Göre Yeniden İndisleme"}

<!--en:b43a1599-->
[4B Ağırlık Tensörlerinden Uzamsal Kaymalara]{.kicker}

<!--en:a1a9adfb-->
- **Değişken değiştirme:** Göreli $(a, b) = (k - i, l - j)$ kaymasını yerine koyun ve $[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$ tanımını yapın.

<!--en:7f68aafc-->
- **Henüz azalma yok:** Yeniden indisleme yalnızca $\mathsf{W}$ tensörünü uzamsal köşegenler boyunca okur ($(i,j)$ bağımlılığı kaldırılana kadar $10^{12}$ serbest ağırlık kalır).

<!--en:20da5483-->
::: {.slide title="Önerme: Paylaşılan Ağırlıklar Eşdeğişim Sağlar"}

<!--en:6ad2acb3-->
[Sonsuz Izgara Üzerinde Yeterlilik Kanıtı]{.kicker}

<!--en:786a2fa5-->
- **Sonsuz sıfır dolgulu ızgara:** Kaymaların sonlu bir sınırda sıfır dışı pikselleri hiçbir zaman kırpmamasını sağlar.

<!--en:d019a06a-->
- **Yeterlilik:** $[\mathbf{U}]_{i,j} = u$ ve $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ bağlaması, $f$ dönüşümünün her $T_v$ kaymasıyla sıra değiştirmesini sağlar.

<!--en:30b86525-->
::: {.slide title="Karşıt Kanıt: Eşdeğişim Ağırlık Paylaşımını Zorunlu Kılar"}

<!--en:a1745b09-->
[Birim Dürtü Yoklamasıyla Gereklilik Kanıtı]{.kicker}

<!--en:f574c4a1-->
- **1. Sabit ek girdi:** $T_v \mathbf{0} = \mathbf{0} \implies \mathbf{U} = T_v \mathbf{U}$ olduğundan $[\mathbf{U}]_{i,j} = u$ olur.

<!--en:46b9cb0b-->
- **2. Dürtü yoklaması:** $(k,l)$ konumunda tek bir $1$ verip $v = (i,j)$ kadar kaydırmak $[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{0,0,a,b} \equiv [\mathbf{K}]_{a,b}$ eşitliğini zorunlu kılar.

<!--en:15bdabe2-->
- **Eşdeğişim teoremi:** Doğrusal katmanın kaymalarla sıra değiştirmesi $\iff$ tek bir $\mathbf{K}$ çekirdeğini ve $u$ skaler ek girdisini paylaşması ($10^{12} \to 4 \times 10^6$ ağırlık).

<!--en:f2e54e5e-->
::: {.slide title="Yerelliği Dayatmak Evrişim Katmanını Verir"}

<!--en:531bb03c-->
[Uzak Kaymaları $(2\Delta+1) \times (2\Delta+1)$ Penceresine Budama]{.kicker}

<!--en:962baced-->
- **Yerel pencere $|a|, |b| \le \Delta$:** Her birimin yalnızca $(2\Delta+1) \times (2\Delta+1)$ komşuluğunu incelemesi için uzak kaymaları sıfırlar.

<!--en:c8865c5f-->
- **11 büyüklük mertebesi küçülme:** $\Delta = 1$ ($3 \times 3$ çekirdek) için $10^{12}$ ağırlık (**4 TB**) yalnızca **9 paylaşılan ağırlığa** (**36 B**) iner.

<!--en:10e6b66f-->
::: {.slide title="Tümevarımsal Yanlılık: Örneklem Verimliliği ve İfade Gücü"}

<!--en:096cde0b-->
[Ne Kazandık ve Neden Vazgeçtik?]{.kicker}

<!--en:5902303e-->
- **Örneklem verimliliği:** Tüm $H \times W$ konumları boyunca kanıt toplamak, yerel ve ötelemeye eşdeğişimli görsel yapılarda aşırı öğrenmeyi önler.

<!--en:35076420-->
- **Tek katman kör noktası:** Bağlı ağırlıklar özdeş yerel yamaları mutlak konuma göre ayırt edemez (örneğin göz ile burun deliği).

<!--en:3060526f-->
- **Derinlikle geri kazanım:** Doğrusal olmayan dönüşümlerle katmanları üst üste dizmek, tüm nesne yerleşimini yakalamak üzere alıcı alanı genişletir.

<!--en:17ef3020-->
::: {.slide title="Matematiksel Evrişim ve Çapraz Korelasyon"}

<!--en:e31fd85a-->
[Derin Öğrenme Kütüphaneleri Çekirdek Ters Çevirmeyi Neden Atlar?]{.kicker}

<!--en:d171eefe-->
- **İşaret kuralı:** Matematiksel evrişim $(i-a, j-b)$ kullanırken çapraz korelasyon $(i+a, j+b)$ kullanır.

<!--en:1e766698-->
- **Özdeş hipotez sınıfı:** $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$ öğrenilen ağırlıkların 180° döndürülmüş hali olduğundan, çerçeveler çapraz korelasyon gerçekleştirir ve buna evrişim katmanı der.

<!--en:21c579c9-->
::: {.slide title="Gri Tonlamalı Izgaralardan 3B Kanal Tensörlerine"}

<!--en:b139de3c-->
[Çok Kanallı Girdiler ve Öznitelik Haritaları]{.kicker}

<!--en:8e9fdf8c-->
Gerçek görüntüler piksel başına birden fazla değer taşır (örneğin Kırmızı, Yeşil, Mavi) ve gizli katmanların onlarca farklı görsel örüntüyü paralel olarak algılaması gerekir:

<!--en:a13814a6-->
- **Girdi tensörü $\mathsf{X} \in \mathbb{R}^{c_\textrm{i} \times H \times W}$:** Her $(i, j)$ uzamsal pikseline $c_\textrm{i}$ boyutlu bir vektör bağlar (RGB için $c_\textrm{i} = 3$).

<!--en:d78a6236-->
- **Tek kanal kısıtı:** Tek bir çekirdek yalnızca tek bir puan haritası üretir (sağdaki tek Waldo aktivasyon haritası gibi).

<!--en:a19d9807-->
- **Çıktı tensörü $\mathsf{H} \in \mathbb{R}^{c_\textrm{o} \times H \times W}$:** Her biri farklı bir öğrenilmiş örüntüyü (yönlü kenarlar, renk karşıtlıkları, dokular) algılayan $c_\textrm{o}$ paralel **öznitelik haritasını** üst üste dizer.

<!--en:be6bd6b3-->
::: {.slide title="4B Evrişim Çekirdeği ve Parametre Sayısı"}

<!--en:0a4cbd46-->
[Uzamsal Ağırlık Paylaşımıyla Tam Bağlantılı Kanal Yapısı]{.kicker}

<!--en:e8a33ab5-->
- **4B çekirdek $\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$:** Toplam parametre sayısı $= c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$.

<!--en:b7d8816e-->
- **Çözünürlükten bağımsızlık:** RGB'den 64 kanala eşleyen bir $3 \times 3$ katman, hem $28 \times 28$ hem de $4000 \times 4000$ görüntülerde $1{,}792$ parametre kullanır.

<!--en:4ea517b7-->
::: {.slide title="2B Görüntülerin Ötesinde Evrişimler: 1B, 2B ve 3B"}

<!--en:6e5465b7-->
[Farklı Veri Kiplerinde Aynı Simetri İlkesi]{.kicker}

<!--en:978fc8f2-->
- **1B, 2B ve 3B ızgaralar:** Eşdeğişim + yerellik, zaman üzerinde 1B evrişimleri $(c_\textrm{i}, T)$, görüntüler üzerinde 2B evrişimleri $(c_\textrm{i}, H, W)$ ve video/hacimler üzerinde 3B evrişimleri $(c_\textrm{i}, D, H, W)$ verir.

<!--en:773ee4fb-->
- **Eşdeğişimin bozulduğu durum:** Doğrusal Hz ölçekli bir spektrogramda frekansı kaydırmak harmonik oranları değiştirir; bu nedenle 2B evrişimler uygulanmadan önce logaritmik frekans (mel) ekseni gerekir.

<!--en:a4a422e7-->
::: {.slide title="Kavram Kontrolü: Evrişimleri Türetme ve Sayma"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:e09e9983-->
Bu üç soruyu temel ilkelerden yola çıkarak çözün:

<!--en:ee05fe7a-->
1. **28×28 ağırlık küçülmesi:** $28 \times 28$ boyutunda bir ızgaraya eşlenen tek kanallı $28 \times 28$ bir görüntüde yoğun bir katmanın kaç ağırlığı vardır; (çerçeve dışında sıfır dolgulu) ötelemeye eşdeğişimden kaç ağırlık sağ çıkar ve $5 \times 5$ yerel pencere ($\Delta = 2$) ile geriye kaç ağırlık kalır?

<!--en:80e529a3-->
2. **Çözünürlük ve parametreler:** Bir $3 \times 3$ katman $c_\textrm{i}=3$ kanalı $c_\textrm{o}=64$ kanala eşliyor. $224 \times 224$ boyutunda bir görüntü ile $1024 \times 1024$ boyutunda bir görüntü üzerinde kaç parametresi vardır? Fashion-MNIST MLP modelimizin ($784 \to 256$) $200{,}704$ ilk katman ağırlığıyla karşılaştırın.

<!--en:dcfaf507-->
3. **Periyodik sınır halkası:** 4 örnekten oluşan 1B periyodik bir halka üzerinde (4. indisin 0. indise sarıldığı durumda) yerellik dayatılmadan önce eşdeğişimli bir $4 \times 4$ matrisin kaç serbest ağırlığı vardır?

<!--en:382d96cc-->
**Yanıtlar:**
(1) Yoğun: $784^2 = 614{,}656$; Eşdeğişimli ($-27 \dots 27$ kaymaları): $55^2 = 3{,}025$; Yerel $5 \times 5$: $25$ ağırlık ($+1$ ek girdi).
(2) Her iki çözünürlük de $64 \times 3 \times 9 + 64 = 1{,}792$ parametre kullanır (MLP'nin ilk katmanının $< 0.9\%$ kadarı).
(3) Tam $4$ serbest ağırlık (sıfır dolgulu bir doğru üzerindeki $2(4)-1 = 7$ karşısında her satırın döngüsel olarak 1 kaydığı dolaşımlı bir matris).

<!--en:ba43a2dd-->
::: {.slide title="Özet ve Temel Çıkarımlar"}

<!--en:ce12e85f-->
[Alt Bölüm Sentezi]{.kicker}

<!--en:39e6da9f-->
| İlke / Mekanizma | Matematiksel Biçim | Parametre Sayısı ($c_\textrm{i} \to c_\textrm{o}$, $H \times W$ ızgarası) | Derin Öğrenmedeki Rolü |

<!--en:f859eddc-->
| **2B Izgara Üzerinde Yoğun Katman** | $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$ | $c_\textrm{o} c_\textrm{i} H^2 W^2 + c_\textrm{o} HW$ | Keyfi uzamsal bağlantılar; yüksek çözünürlükte hesaplanamaz |

<!--en:271fa928-->
| **Ötelemeye Eşdeğişim** | $f(T_v \mathbf{X}) = T_v f(\mathbf{X}) \iff [\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ | $c_\textrm{o} c_\textrm{i} (2H-1)(2W-1) + c_\textrm{o}$ | Öznitelik haritalarının girdiyle hareket etmesi için ağırlıkları uzay boyunca bağlar |

<!--en:33d2f4b2-->
| **Yerellik ($\|a\|, \|b\| \le \Delta$)** | $(2\Delta+1) \times (2\Delta+1)$ dışında $[\mathbf{K}]_{a,b} = 0$ | $c_\textrm{o} c_\textrm{i} (2\Delta+1)^2 + c_\textrm{o}$ | Her birimi yerel komşuluklarla sınırlar; $H, W$ boyutlarından bağımsızdır |

<!--en:81a41628-->
| **Çapraz Korelasyon ve Evrişim** | $(\mathbf{X} \star \mathbf{K})_{i,j} = (\mathbf{K}' * \mathbf{X})_{i,j}$ | Özdeş | Tüm çerçevelerin gerçekleştirdiği ters çevrilmemiş $(i+a, j+b)$ indislemesi |

<!--en:1d647a79-->
**Sıradaki (§{sec_conv_layer}):** Kodda 2B çapraz korelasyonu gerçekleştiriyor, elle bir kenar algılama çekirdeği tasarlayıp gradyan inişiyle *öğreniyor*, evrişimi matris çarpımı (*im2col*) olarak yeniden ifade ediyor ve çok katmanlı alıcı alanları inceliyoruz.
