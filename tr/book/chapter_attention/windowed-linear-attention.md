<!--en:2665d492-->
# Pencereli ve Doğrusal Dikkat

<!--en:41521434-->
Kaynaştırılmış çekirdekler (:numref:`sec_attention-at-scale`) $O(n^2)$ boyutlu ara puan matrisini ortadan kaldırsa da hem $\Theta(n^2 d)$ FLOP sayıları hem de anahtar–değer önbellekleri $n$ dizi uzunluğuyla büyümeye devam eder. Oysa 100 000 belirteçli bir belge işlenirken belirteçlerin çoğu ağırlıklı olarak yerel bağlama dayanır ve yalnızca ara sıra yapılan aramalar uzun menzilli erişim gerektirir.

<!--en:db30ddfc-->
İki temel mimari strateji dikkatin hesaplama maliyetini $O(n)$ mertebesine indirir:

<!--en:be450e5b-->
1. **Kayan pencereli dikkat** :cite:`child2019generating,beltagy2020longformer` her sorguyu en son $w$ anahtarıyla sınırlandırarak katman başına iş yükünü $O(nw)$ düzeyine düşürür ve anahtar–değer önbelleğini $w$ belirteçle sınırlar.

<!--en:44fd3ece-->
2. **Doğrusal dikkat** :cite:`Katharopoulos.Vyas.Pappas.ea.2020`, $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ softmax çekirdeğini çarpanlarına ayrılmış bir $\phi(\mathbf{q})^\top \phi(\mathbf{k})$ çekirdeğiyle değiştirerek anahtarların ve değerlerin sabit boyutlu $d_h \times d_v$ bir yinelemeli durum matrisinde biriktirilmesini sağlar.

<!--en:535cd64b-->
Her iki yaklaşım da yoğun softmax dikkatinden farklı bir fonksiyon hesaplar. Bu bölüm kayan pencerelerin tek adımlı erişimi döşeme seyrekliğiyle nasıl takas ettiğini çözümler, doğrusal dikkatin paralel, yinelemeli ve parçalı biçimlerini türetir ve çarpanlarına ayrılmış öznitelik dönüşümlerinin neden softmax fonksiyonunun keskinleştirici sıcaklığından yoksun olduğunu gösterir.

<!--en:bb9568e1-->
## Kayan Pencereli Dikkat

<!--en:f7acf14d-->
### Bant Maskesi

<!--en:095cd014-->
$w$ genişlikli nedensel *kayan pencereli dikkatte* $i$ sorgusu $j$ anahtarına yalnızca $j \le i$ ve $i - j < w$ olduğunda dikkat yöneltir. Nedensellik ile yerelliğin bu birleşimi, $n(n+1)/2$ etkin çiftten oluşan alt üçgeni en fazla $nw$ çift içeren bir köşegen bantla değiştirir:

<!--en:f90d5f37-->
### Derinlikle Alıcı Alan Büyümesi

<!--en:32100ae2-->
Tıpkı üst üste dizilmiş evrişimlerin derinlikle alıcı alanlarını genişletmesi gibi (:numref:`chap_cnn`), $w$ genişlikli $L$ kayan pencere katmanını üst üste dizmek bilginin katman başına $w - 1$ adım geriye yayılmasına izin vererek kuramsal alıcı alanı şu büyüklüğe çıkarır:

<!--en:1878f4e7-->
belirteç. Örneğin Mistral 7B v0.1 :cite:`Jiang.Sablayrolles.Mensch.ea.2023`, $L = 32$ katman boyunca $w = 4{,}096$ kullanarak $131{,}041$ belirtece kadar uzanmıştır. Ne var ki kuramsal menzil doğrudan erişimden farklıdır: tam özdikkat herhangi iki belirteci tek adımda birbirine bağlarken üst üste dizilmiş pencereler bir olguyu $\Delta$ uzaklığı boyunca aktarmak için katmanlar arasında $\lceil \Delta / (w - 1) \rceil$ ardışık adım gerektirir. Aktarılan bir olgu ayrıca her adımda seyrelir. :numref:`fig_window-receptive-field` en küçük durumu gösterir: düzgün pencere ortalaması altında ($w = 4$, $L = 4$) $\Delta = 12$ sınırındaki bir belirteç tek bir genel katmandaki $1/13$ ağırlığına kıyasla dört adımlı tek bir yol üzerinden $(1/4)^4 = 1/256$ ağırlığıyla ulaşır.

<!--en:ed7cdccc-->
![Tek bir genel katmana karşı üst üste dizilmiş pencereler. Sol: $w = 4$ genişlikli dört pencereli katmanla sağ üstteki çıktı daha önceki konumlardan oluşan bir koniye bağlıdır ve $\Delta = 12$ konum gerideki girdi düzgün dikkat ağırlıkları altında maviyle gösterilen dört adımlı tek bir yol boyunca $(1/4)^4 = 1/256$ ağırlığıyla ulaşır. Sağ: tek bir genel katman aynı iki konumu tek adımda $1/13$ ağırlığıyla birbirine bağlar.](../img/mdl-attention-window-receptive-field.svg)

<!--en:82b6aa27-->
### Genel Katmanlar

<!--en:a67aff3c-->
Yerel pencerelerin bellek ve hesaplama tasarrufunun büyük kısmını korurken tek adımlı uzun menzilli erişimi de sürdürmek amacıyla modern uzun bağlamlı mimariler $r$ pencereli katmanı tek bir tam (genel) dikkat katmanıyla nöbetleşe dizer; örneğin Gemma 3 her genel katman başına $r = 5$ pencereli katman ($w = 1{,}024$) kullanır :cite:`Gemma.Team.2025`. Pencereli bir katman üretim sırasında yalnızca son $\min(n, w)$ anahtar ve değeri önbelleğe aldığından (:numref:`sec_kv-cache`) nöbetleşe dizilim toplam KV önbelleğini tamamı genel katmanlardan oluşan bir dizilimin şu kesrine indirir:

<!--en:36f18588-->
($r = 5, w = 1{,}024$ için $n = 8{,}192$ uzunluğunda $\approx 27\%$ ve asimptotik olarak $1/6$).

<!--en:93d6aeee-->
### Kaynaştırılmış Bir Çekirdekte Döşemeler

<!--en:6f238f9d-->
Yoğun bir $n \times n$ matris çarpımı içinde `window_mask` uygulamak yine tüm $n^2$ puanı hesaplar. $O(nw)$ zaman ve bellek karmaşıklığını gerçeğe dönüştürmek için gerçekleştirimin yalnızca etkin bandı değerlendirmesi gerekir; örneğin sorgular $w$ boyutlu bloklara gruplanıp yalnızca mevcut ve hemen önceki anahtar bloklarına dikkat yöneltilir (toplam $2nw$ puan):

<!--en:5d535bd9-->
FlashAttention veya FlexAttention :cite:`Dong.Feng.Guessous.ea.2025` gibi döşemeli bir GPU çekirdeğinde hesaplama $b \times b$ boyutlu döşemeler halinde ilerler (FlexAttention içinde varsayılan $b = 128$) ve bir döşeme ancak $b^2$ elemanının *tümü* maskelenmişse atlanır. $n = 2{,}048$ ve $b = w = 128$ olduğunda nedensel maske $T^2$ döşemenin $T(T+1)/2$ kadarını ($T = n/b = 16$ için $53.1\%$) ziyaret ederken kayan pencere her döşeme satırında yalnızca köşegen döşemeyi ve sol komşusunu ziyaret eder ($2T - 1 = 31$ döşeme veya $12.1\%$; :numref:`fig_window-tiles`):

<!--en:3abe58c9-->
![$T = 16$ döşeme satırı için kaynaştırılmış bir çekirdeğin ziyaret ettiği döşemeler. Koyu bölgeler izin verilen puanlardır; bir karenin soluk kalan kısmı ise maskenin kestiği ancak çekirdeğin yine de ziyaret etmek zorunda olduğu bir döşemeyi işaretler. Nedensel maske (sol) $T(T+1)/2 = 136$ döşemeyi ziyaret eder ve yalnızca köşegen üzerindeki $16$ döşemeyi keser. $w = b$ genişlikli pencere (sağ) her satırda köşegen döşemeyi ve sol komşusunu olmak üzere $2T - 1 = 31$ döşemeyi ziyaret eder ve bunların her birini keser.](../img/mdl-attention-window-tiles.svg)

<!--en:520c915c-->
Hem `windowed_attention` hem de çerçevenin kaynaştırılmış kayan pencere çekirdeği yoğun maskeli tanımla float32 yuvarlama hatasına kadar uyuşur:

<!--en:c89c427d-->
Kaynaştırılmış çekirdek `create_block_mask` ile birlikte kullanılan `flex_attention` fonksiyonudur.

<!--en:b1dc7d9b-->
Kaynaştırılmış çekirdek `local_window_size=(w - 1, 0)` parametreli `dot_product_attention` fonksiyonudur.

<!--en:10b9afdb-->
### Pencereli ve Yoğun Çekirdeklerin Karşılaştırması

<!--en:75e43f39-->
$T = n / 128$ döşeme satırıyla etkin nedensel döşemelerin etkin pencereli döşemelere ($w = b = 128$) oranı $T(T + 1) / (2(2T - 1)) \approx T/4$ olur ve $n = 32{,}768$ ($T =
256$) uzunluğunda $64\times$ kuramsal döşeme azalması öngörür. Aynı kaynaştırılmış bfloat16 çekirdeği içinde her iki maskeyi $n \in [512, 32{,}768]$ aralığında ($H = 32$ baş, $d_h = 64$) kıyaslıyoruz:

<!--en:d5394fd5-->
$n \approx 2{,}048$ ötesinde yoğun nedensel çalışma süresi karesel ölçeklenirken pencereli çalışma süresi doğrusal ölçeklenir ve $n =
32{,}768$ uzunluğunda $> 30\times$ hızlanmaya ulaşır. Bu değer, döşeme sayısının öngördüğü $64\times$ oranının yarısı ile dörtte üçü arasındadır. Döşeme hesabı ziyaret edilen her döşemeyi aynı iş yükü saydığından kazancın kendisinin tahmini değil bir üst sınırıdır.

<!--en:0005a3d1-->
FlexAttention içinde $b$ genişlikli bir bandın ziyaret edilen her döşemesi maske sınırınca kesilir (:numref:`fig_window-tiles`) ve eleman bazında maskeleme maliyeti öder; oysa nedensel üçgenin iç döşemeleri maskesiz çalışır.

<!--en:e92c71e0-->
cuDNN puan matrisini nasıl döşediğini belgelemediğinden burada $b = 128$ değerini varsayıyoruz.

<!--en:245ed4f7-->
## Doğrusal Dikkat

<!--en:5dddedf6-->
### Puanı Çekirdekleştirme

<!--en:837adff3-->
Hangi çiftlerin puanlanacağını kısıtlamak yerine *doğrusal dikkat* :cite:`Katharopoulos.Vyas.Pappas.ea.2020`, negatif olmayan eleman bazında bir $\phi: \mathbb{R}^{d_h} \to
\mathbb{R}_+^{d_h}$ öznitelik dönüşümü kullanarak $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ üstel benzerliğini çarpanlarına ayrılmış $K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$ çekirdeğiyle değiştirir. Matris çarpımının birleşme özelliği gereği,

<!--en:90221679-->
ifadesi $n \times n$ boyutlu $\phi(\mathbf{Q})\phi(\mathbf{K})^\top$ matrisinden kaçınıp onun yerine $d_h \times d_v$ boyutlu bir özet matris kullanır. Nedensel maske altında ($s \le t$) pay ve payda toplamlarından $\phi(\mathbf{q}_t)^\top$ çarpanını dışarı almak şu bağıntıyı verir:

<!--en:ca86aed8-->
:citet:`Katharopoulos.Vyas.Pappas.ea.2020` çalışmasını izleyerek eleman bazında $\phi(x) =
\mathrm{elu}(x) + 1 > 0$ seçiyoruz (float32 alt taşmasına karşı paydada küçük bir $\epsilon = 10^{-6}$ terimiyle). $(\mathbf{S}_t,
\mathbf{z}_t)$ ön ek toplamları şu doğrusal yinelemeyi sağlar:

<!--en:715e1249-->
böylece nedensel dikkat, gizli durumu dış çarpımlarla güncellenen $d_h \times d_v$ boyutlu bir ilişkisel bellek matrisi olan bir RNN'ye dönüşür (*hızlı ağırlık programlayıcısı*, :cite:`Schlag.Irie.Schmidhuber.2021`). :eqref:`eq_linear-attn` bağıntısını birikimli toplamlarla (`cumsum`) paralel olarak veya $O(d_h d_v)$ bellekte adım adım yinelemeli olarak hesaplayabiliriz:

<!--en:5dbd7fcc-->
### Parçalı Hesaplama

<!--en:077f177e-->
GPU'larda eğitim sırasında `linear_attention_parallel` içinde tüm $n$ adet $\mathbf{S}_t \in \mathbb{R}^{d_h \times d_v}$ ara matrisini bellekte oluşturmak $O(n d_h d_v)$ bellek tüketirken ($n = 16{,}384, d_h = d_v
= 64$ için baş başına 256 MiB), `linear_attention_recurrent` GPU matris çekirdeklerini eksik kullanan $n$ ardışık vektör adımı yürütür. Diziyi $c$ uzunluğunda parçalara bölmek :cite:`Yang.Wang.Shen.ea.2024` her iki yaklaşımın güçlü yönlerini birleştirir: parça öncesi durumu $(\mathbf{S}, \mathbf{z})$ olan ve $t_0$ konumunda başlayan bir parça için,

<!--en:1ffb2719-->
böylece hem parça içi dikkat ($c \times c$) hem de parçalar arası durum yayılımı $O(nc(d_h + d_v) + n d_h d_v)$ FLOPs karmaşıklığında yoğun matris çarpımlarını kullanır ve yalnızca $n/c$ parça durumunu saklar:

<!--en:b56ce3a6-->
Her üç biçim de float32 yuvarlama hatasına kadar bire bir aynı çıktıları hesaplar ve yinelemeli durum, dizi uzunluğundan bağımsız olarak baş başına sabit 16 KiB ($64 \times 64 + 64$ kayan noktalı sayı) yer kaplar:

<!--en:15de51ec-->
### Kapasite ve Keskinlik

<!--en:546a03e8-->
Keyfi sayıda anahtar–değer çiftini $d_h \times d_v$ boyutlu bir durum matrisine sıkıştırmak iki temel bedel doğurur:

<!--en:7f2398c8-->
1. **Sonlu ilişkisel kapasite:** $\phi(\mathbf{k}_s) \in
   \mathbb{R}_+^{d_h}$ negatif olmadığından bir sorgu ancak anahtar öznitelik vektörleri neredeyse birbirine dikse (dayanakları neredeyse ayrıksa) tek bir saklanan değeri çapraz karışma olmadan yalıtabilir; bu da tam erişimi en fazla $d_h$ anahtarla sınırlar.

<!--en:d4398c65-->
2. **Sıcaklık keskinleştirmesinin olmayışı:** Softmax dikkatinde bir sorguyu $\beta > 1$ ile ölçeklemek puan farklarının üssünü alır ($e^{\beta \Delta}$) ve $\beta \to \infty$ iken dağılımı one-hot aramaya sürükler. $\phi(x) = \mathrm{elu}(x) + 1$ kullanan doğrusal dikkatte ise $\mathbf{q}$ sorgusunu büyük bir $\beta$ ile ölçeklemek $\phi(\beta \mathbf{q}) \approx \beta\,
   \mathrm{relu}(\mathbf{q})$ verir; dolayısıyla $\beta$ ölçek çarpanı pay ile payda arasında sadeleşir (Alıştırma :exref:`ex_attention-at-scale-feature-map`):

<!--en:29ab3538-->
### Her Mekanizma Altında Geri Çağırma

<!--en:e6db1d18-->
Bu iki sınır da bir pencerenin sınırıyla birlikte kurabileceğimiz en yalın arama deneyinde ortaya çıkar. $d_h = 64$ genişliğinde $N$ rastgele anahtar–değer çifti saklıyor, saklanan anahtarlardan biriyle sorgulama yapıyor ve çıktının doğru değerle olan iç çarpımı saklanan diğer tüm değerlerle olan iç çarpımından büyük olduğunda bunu başarılı bir isabet sayıyoruz. Sorguyu dört mekanizma yanıtlar: yoğun softmax dikkati; yalnızca son $w = 16$ çifti gören bir pencere; elu+1 öznitelik dönüşümlü doğrusal dikkat; ve birim öznitelik dönüşümlü, normalleştiricisiz doğrusal dikkat olan $\mathbf{q}^\top \sum_i \mathbf{k}_i \mathbf{v}_i^\top$ *dış çarpım durumu*. Sonuncusu öznitelik dönüşümünü bir kenara bırakarak tek başına $d_h
\times d_v$ boyutlu bir durumun kapasitesini gösterir:

<!--en:f41101d4-->
Softmax dikkati her $N$ değerinde doğru çifti bulur. Pencere çifti yalnızca son $w$ kayıt arasındaysa bulur; dolayısıyla geri çağırma oranı yaklaşık $w/N$ olur: $N = 16$ için tam, $N = 64$ için dörtte bir ve $N = 1{,}024$ için yüzde birkaç düzeyindedir. Daha çarpıcı olanı, durum matrisi saklanacak çift sayısının dört katı satıra sahip olduğu halde daha $N = 16$ değerinde bile başarısız olan elu+1 doğrusal dikkatidir. Ağırlıkları keskinleşemediğinden çıktısı saklanan tüm değerlerin ortalamasına yakın kalır ve doğru değer zar zor ayırt edilir.

<!--en:39c07a5c-->
Dış çarpım durumu çok daha iyi sonuç verir ve kapasite sınırını temiz biçimde gösterir. $\mathbf{q} = \mathbf{k}_j$ sorgusu için çıktısı $\|\mathbf{k}_j\|^2\, \mathbf{v}_j \approx d_h \mathbf{v}_j$ artı diğer çiftlerden gelen $\sum_{i \ne j} (\mathbf{k}_j^\top \mathbf{k}_i)\, \mathbf{v}_i$ çapraz karışmasıdır. Her çapraz karışma katsayısının büyüklüğü yaklaşık $\sqrt{d_h}$ olduğundan sinyale göre bağıl gürültü yaklaşık $\sqrt{(N - 1)/d_h}$ olur. Geri çağırma $N \approx d_h$ değerine kadar neredeyse kusursuzdur, $N = 4 d_h$ noktasında yaklaşık üçte ikiye düşer ve $N = 16 d_h$ noktasında tamamen çöker. Softmax dikkati tüm $N$ çifti saklayıp her $N$ değerinde geri çağırırken sabit boyutlu bir durum yalnızca $N$ kendi genişliğine yakın kaldığı sürece geri çağırabilir.

<!--en:e1c036ad-->
## Mekanizma Seçimi

<!--en:06b82224-->
* **Tam kaynaştırılmış dikkat**, kısa ve orta uzunluktaki bağlamlar için varsayılan seçimdir ve $O(n)$ çalışma belleğinde tam tek adımlı erişim sağlar.

<!--en:0d13a5f4-->
* **Nöbetleşe dizilmiş kayan pencereli ve genel katmanlar**, uzun bağlamlı Transformer modelleri (örneğin Gemma 3) için standarttır; periyodik genel katmanlarda tek adımlı genel yönlendirmeyi korurken yerel katmanlarda KV önbellek belleğini ve döşeme FLOP sayısını keser.

<!--en:a42e3a7f-->
* **Doğrusal dikkat**, tam ilişkisel geri çağırmayı başarabilmek için eski kayıtların unutulabilmesini sağlayan veriye bağlı sönümleme kapılarına (bkz. Alıştırma :exref:`ex_attention-at-scale-decaying-state` ve :numref:`chap_modern_rnn`) ve tam softmax katmanlarıyla melez nöbetleşe dizilime (örneğin MiniMax-01, :cite:`MiniMax.2025`) ihtiyaç duyar :cite:`Arora.Eyuboglu.Zhang.ea.2024,Yang.Wang.Shen.ea.2024`.

<!--en:30ac03ff-->
## Özet

<!--en:1bd57f3e-->
Kayan pencereli dikkat her sorguyu en son $w$ anahtarla sınırlandırarak aritmetik maliyeti $O(nw)$ ve önbellek belleğini $O(w)$ düzeyine indirirken $L$ katman boyunca etkin alıcı alanını $1 + L(w - 1)$ belirtece genişletir; modern uzun bağlamlı modeller tek adımlı erişimi korumak için bu yerel katmanları periyodik genel dikkat katmanlarıyla nöbetleşe dizer. GPU'larda döşemeli çekirdekler, sınır maskeleme ek yükü dışında tamamen maskelenmiş $b \times b$ puan döşemelerini atlayarak bu hızlanmayı hayata geçirir. Doğrusal dikkat ise cebirsel bir yol izleyerek üstel puanı çarpanlarına ayrılmış $\phi(\mathbf{q})^\top \phi(\mathbf{k})$ benzerlik çekirdeğiyle değiştirir ve nedensel dikkati paralel parçalar halinde eğitilebilen sabit $d_h \times d_v$ boyutlu bir matris durumu üzerinde $O(n)$ mertebeli bir yinelemeye indirger. Negatif olmayan özniteliklere sahip sabit boyutlu bir durum sorgu ölçeklemesiyle ağırlıkları keskinleştiremediğinden ve çapraz karışma olmadan $O(d_h)$ adetten fazla dik anahtarı saklayamadığından pratik doğrusal dikkat mimarileri veriye bağlı sönümleme kapılarını ve melez softmax katmanlarını bünyesine katar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:5486f914-->
1. [code] **Kaynaştırılmış bir çekirdeğin döşemeleri.** Kaynaştırılmış bir çekirdek $b \times b$ boyutlu puan döşemeleri üzerinde çalışır ve bir döşemeyi ancak maske tamamını dışladığında atlar. $T = n/b$ olsun.
    1. Nedensel bir maskenin $T^2$ döşemenin $T(T+1)/2$ tanesini bıraktığını ve $k < T$ tam sayısı için $w = kb$ genişlikli bir pencerenin $T(k + 1) - k(k + 1)/2$ döşeme bıraktığını gösterin. Her iki sayımı da `tiles_visited` ile kontrol edin. $w$ sayısı $b$ değerinin tam katı olmadığında sayım nasıl değişir?
    1. Birkaç belge $n = 2048$ belirteçlik tek bir dizide paketleniyor ve maske :numref:`sec_attention-scoring-functions` içindeki maskelerde olduğu gibi nedenselliği "aynı belge" koşuluyla birleştiriyor. $b = 128$ ile `tiles_visited` fonksiyonunu kullanarak 512'şer belirteçlik dört belgeyi 1,000, 600, 300 ve 148 belirteçlik belgelerle karşılaştırın. Sınırları döşeme sınırlarına denk gelmeyen belgelerin neden daha fazla döşemeye mal olduğunu açıklayın.

<!--en:371f2083-->
1. [code] **Öznitelik dönüşümü.** `phi` içindeki $\phi(x) =
   \mathrm{elu}(x) + 1$ öznitelik dönüşümü pek çok seçenekten yalnızca biridir. `d_h` genişlikli $n = 512$ rastgele sorgu ve anahtar üzerinde bu seçimi her ikisi de eleman bazında uygulanan $\phi(x) = \mathrm{relu}(x)$ ve $\phi(x) = \exp(x)$ dönüşümleriyle karşılaştırın.
    1. Her dönüşüm için elemanları
       $$\frac{\phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)}{\sum_{s' \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_{s'})}, \qquad s \leq t,$$
       olan nedensel doğrusal dikkat ağırlık matrisini hesaplayın; nedensel softmax ağırlık matrisi `d2l.masked_softmax(Q @ K.T / math.sqrt(d_h), d2l.causal_mask(n))` ile arasındaki en büyük mutlak farkı ve satırlarının ortalama entropisini ölçün.
    1. $\mathbf{q}_t$ ve $\mathbf{k}_1, \ldots, \mathbf{k}_t$ anahtarları üzerindeki hangi koşul altında ReLU dönüşümü tanımsız bir satır üretir? Tüm elemanlar bağımsız standart normal olduğunda $t$ satırı için bu olayın olasılığını türetin ve $t = 1$ için $64$ ve $4$ genişliklerinde hesaplayın.
    1. Bölümde sorgular $\beta \in \{1, 4, 16\}$ ile ölçeklenmiş ve en büyük ağırlık izlenmişti. En büyük ağırlık yerine ortalama satır entropisini ölçerek aynı deneyi ReLU ve üstel dönüşümler için yapın. Üç dönüşümün her biri için $\beta \to \infty$ iken normalleştirilmiş ağırlıkların limitini türetin ve softmax fonksiyonunun one-hot olduğu yerde bunların hiçbirinin neden one-hot olmadığını açıklayın.
   :exlabel:`ex_attention-at-scale-feature-map`

<!--en:ffa857b6-->
1. **Tam bir öznitelik dönüşümü.** ● $K(\mathbf{q},
   \mathbf{k}) = \exp(\mathbf{q}^\top \mathbf{k} / \sqrt{d_h})$ softmax çekirdeği de çarpanlarına ayrılır ancak yalnızca sonsuz sayıda öznitelikle ayrılabilir.
    1. $K$ çekirdeğini Taylor serisine açın ve $p$. dereceden terimin, argümanının $p$ katlı tensör çarpımından kurulan $d_h^p$ boyutlu bir $\phi_p$ öznitelik dönüşümü için $\phi_p(\mathbf{q})^\top \phi_p(\mathbf{k})$ çarpımına eşit olduğunu gösterin.
    1. Seriyi $2$. dereceden sonra kesin. Kesilmiş çekirdeğin her $\mathbf{q}$ ve $\mathbf{k}$ çifti için pozitif olduğunu, dolayısıyla :eqref:`eq_linear-attn` paydasının sıfır olamayacağını gösterin ve $\phi_0$, $\phi_1$ ile $\phi_2$ vektörlerini bitiştiren öznitelik dönüşümünün boyutunu verin. $d_h = 64$ ve $64$ genişlikli değerler için tek hassasiyette $(\mathbf{S}, \mathbf{z})$ durumunun boyutunu ve bir softmax başının anahtar–değer önbelleğinin aynı boyuta ulaştığı $n$ uzunluğunu hesaplayın. Bu tür bir kesme Based mimarisinin öznitelik dönüşümüdür :cite:`Arora.Eyuboglu.Zhang.ea.2024`.
    1. Birbirinden farklı $\mathbf{x}_1, \ldots, \mathbf{x}_n$ noktaları için elemanları $K(\mathbf{x}_i, \mathbf{x}_j)$ olan $n \times n$ matrisin pozitif tanımlı olduğunu veri kabul edin. Sorgular ve anahtarlar çakıştığında $D < n$ boyutlu hiçbir öznitelik dönüşümünün bu noktalar üzerinde $K$ çekirdeğini tam olarak üretemeyeceğini gösterin.

<!--en:e3fd15be-->
1. [code] **Sönümlenen durum.** ● :eqref:`eq_linear-attn-recurrence` durumuna skaler bir $\gamma \in (0, 1)$ sönümleme çarpanı ekleyin:
   $$\mathbf{S}_t = \gamma\, \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top, \qquad \mathbf{z}_t = \gamma\, \mathbf{z}_{t-1} + \phi(\mathbf{k}_t).$$
    1. Paralel biçimin artık $s$ konumunun $t$ çıktısına katkısını $\gamma^{t-s}$ ile ağırlıklandırdığını gösterin ve `linear_attention_parallel` içindeki birikimli toplamları $\gamma$ kuvvetleriyle yeniden ölçekleyerek bunu gerçekleştirin.
    1. Sönümlemeyi `linear_attention_recurrent` fonksiyonuna ekleyin ve $n = 512$ ile $\gamma = 0.99$ için iki biçimin uyuştuğunu doğrulayın.
    1. Yeniden ölçekleme birikimli toplam öncesinde $s$ konumunu $\gamma^{-s}$ ile çarpar. $\gamma = 0.9$ ve $\gamma = 0.5$ değerlerinde bu çarpım hangi $n$ uzunluğunda tek hassasiyette taşmaya yol açar?
    1. Sönümlemeyi `linear_attention_chunked` fonksiyonuna ekleyin: her konumu kendi parçasının başlangıcına göre yeniden ölçekleyin ve durumu sönümlenen yinelemeyle bir parçadan bir sonrakine taşıyın. $\gamma^{-c}$ değerinden daha büyük hiçbir çarpanın ortaya çıkmadığını gösterin, sonucu $\gamma = 0.5$, $n = 512$ ve $c = 64$ için çalıştırın ve yinelemeli biçimle karşılaştırın.
    1. $\gamma = 0.99$ için $\gamma^{t-s}$ ağırlığının $0.01$ altına düştüğü gecikmeyi hesaplayın. Bir görev aradaki belirteçler dolgu niteliğindeyken $2000$ konum gerideki tek bir belirteci hatırlamayı gerektirsin. Sabit hiçbir $\gamma$ değerinin neden hem o belirtece hem de aradaki dolgu belirteçlerine aynı anda hizmet edemediğini ve her belirtecin kendi girdisinden hesaplanan bir sönümlemenin bunun yerine ne yapabileceğini açıklayın.
   :exlabel:`ex_attention-at-scale-decaying-state`

<!--en:d968aeda-->
[Tartışmalar](https://d2l.discourse.group/t/36882)

<!--en:5c10d5ce-->
Pencereli, Seyrek ve Doğrusal Dikkat<br>**kayan pencere maskeleri · çok adımlı alıcı alanlar · döşeme seyrekliği · çekirdekleştirilmiş doğrusal dikkat · yinelemeli ve parçalı biçimler**

<!--en:d039d0df-->
::: {.slide title="Kaynaştırılmış Tam Dikkat Neden Hâlâ O(n²) Zaman Alır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:d9617a11-->
- FlashAttention HBM üzerindeki $O(n^2)$ puan matrisini ortadan kaldırır; ancak $n = 32{,}768$ ($b = 128$ boyutlu $T = 256$ döşeme satırı) uzunluğunda yine $T(T+1)/2 = \mathbf{32{,}896}$ döşemeyi ziyaret eder ve tüm $32{,}768$ KV belirtecini önbellekte tutar.

<!--en:2069a223-->
- Aritmetiği $\Theta(n^2 d)$ altına indirmek ve üretim belleğini sınırlamak için ya **daha az çifti puanlamalı** (pencereler: $511$ döşeme) ya da **benzerlik çekirdeğini çarpanlarına ayırmalıyız** (doğrusal dikkat: $d_h \times d_v$ durum matrisi).

<!--en:c512d92b-->
::: {.slide title="O(n) Dikkate Giden İki Mimari Yol"}

<!--en:5d233c39-->
[Tasarım Ödünleşimleri]{.kicker}

<!--en:c4f28ad4-->
- **Yol 1, kayan pencereli dikkat:** Her $i$ sorgusunu en son $w$ anahtarıyla ($i - w < j \le i$) sınırlandırarak $O(nw)$ maliyetle yerel ölçekte tam softmax keskinliğini korur.

<!--en:9d141887-->
- **Yol 2, doğrusal dikkat:** $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ çekirdeğini negatif olmayan bir $\phi(\mathbf{q})^\top\phi(\mathbf{k})$ öznitelik çarpımıyla değiştirerek geçmiş tüm anahtar ve değerleri sabit $d_h \times d_v$ boyutlu bir durum matrisine katlar.

<!--en:4013534e-->
::: {.slide title="Kayan Pencereli Dikkat: Nedensel Bant Maskesi"}

<!--en:b0d9df37-->
[Yerel Dikkat]{.kicker}

<!--en:2edb9e62-->
$w$ genişlikli nedensel bir kayan pencere, $i$ sorgusunun $j$ anahtarına ancak ve ancak nedensellik gereği $j \le i$ ve yerellik gereği $i - j < w$ koşulları sağlandığında dikkat yöneltmesine izin verir:

<!--en:2e3195dd-->
- **Boole kavuşumu:** `window_mask(n, w)`, `d2l.causal_mask(n)` ile `i[:, None] - i[None, :] < w` fark kısıtının mantıksal VE (`&`) bileşimidir.

<!--en:3838cff9-->
- **Doğrusal çift sayısı:** Nedensel üçgen $n(n+1)/2$ etkin çifti tutarken kayan bant en fazla $nw$ çift tutar ($n = 32{,}768, w = 128$ için $5.4 \times 10^8$ karşısında $\approx 4.2 \times 10^6$).

<!--en:27a1a8a5-->
::: {.slide title="Üst Üste Dizilmiş Pencere Katmanlarında Alıcı Alan Büyümesi"}

<!--en:74d84392-->
[Çok Adımlı Yayılım]{.kicker}

<!--en:44a7314d-->
- $w$ genişlikli $L$ kayan pencere katmanını üst üste dizmek katman başına $w - 1$ konuma kadar geriye adım atar:
  $$\textrm{Receptive Field}(L, w) = 1 + L(w - 1)$$

<!--en:5fa10706-->
- **Kuramsal erişim ve etkin sönümlenme:** $\Delta$ uzaklığına ulaşmak katmanlar boyunca $\lceil \Delta / (w - 1) \rceil$ adım gerektirir; düzgün pencere ağırlıkları altında ($w = 4, L = 4$) $\Delta = 12$ noktasındaki bir sınır belirteci $(1/4)^4 = 1/256$ ağırlığıyla ulaşır.

<!--en:19fbeaa7-->
::: {.slide title="Pencereli ve Genel Dikkat Katmanlarını Nöbetleşe Dizme"}

<!--en:e878e77c-->
[Melez Uzun Bağlam Mimarileri]{.kicker}

<!--en:ac07ac06-->
- Modern uzun bağlamlı Transformer modelleri $r$ pencereli katmanı $1$ tam genel katmanla nöbetleşe dizer:
  $$\frac{\textrm{Hybrid Cache}}{\textrm{All-Global Cache}} = \frac{r \min(n, w) + n}{(r + 1)\,n} \;\xrightarrow{\;n \gg w\;}\; \frac{1}{r + 1}$$

<!--en:5f253d61-->
- **Gemma 3 ($r = 5, w = 1{,}024$):** Her 6. katmanda 1 adımlı genel dikkat yolunu garanti ederken $n = 128\text{K}$ uzunluğunda KV önbelleğini **$17.3\%$** düzeyine küçültür.

<!--en:8bb505fb-->
::: {.slide title="Bloklu Bant Hesabıyla O(nw) Maliyetine Ulaşma"}

<!--en:bc1cb38c-->
[Bloklu Gerçekleştirim]{.kicker}

<!--en:d4e67c74-->
Yoğun bir $n \times n$ matris çarpımına `window_mask(n, w)` geçirmek yine tüm $n^2$ puanı hesaplar. Gerçek $O(nw)$ zaman ve bellekte çalışmak için `windowed_attention` sorguları $w$ boyutlu bloklara döşer ve her bloğu yalnızca kendi anahtar bloğuna ve bir önceki anahtar bloğuna karşı puanlar ($2nw$ puan):

<!--en:0f2239b1-->
::: {.slide title="Kaynaştırılmış Çekirdekler Döşeme Seyrekliğini Nasıl Kullanır?"}

<!--en:507b5f02-->
[Donanımda Döşeme Atlama]{.kicker}

<!--en:acca214e-->
- Döşemeli GPU çekirdekleri (FlashAttention, flex-attention tarzı çekirdekler, cuDNN) $n \times n$ boyutlu puan matrisini $b \times b$ boyutlu döşemelere (tipik olarak $b = 128$) böler ve bir döşemeyi **yalnızca $b^2$ elemanının tümü maskelenmişse** atlar.

<!--en:03709e14-->
- $n = 2{,}048$ ve $b = w = 128$ ($T = n/b = 16$ döşeme satırı) olduğunda:
  - **Nedensel maske:** $256$ döşemenin $T(T+1)/2 = 136$ tanesini (**$53.1\%$**) ziyaret eder.
  - **Kayan pencere ($w = 128$):** Satır başına yalnızca köşegen döşemeyi ve hemen sol komşusunu ziyaret eder: $2T - 1 = 31$ döşeme (**$12.1\%$**).

<!--en:07b4d257-->
::: {.slide title="Pencereli ve Yoğun Nedensel Çekirdeklerin Kıyaslanması" layout="tight"}

<!--en:56da99b6-->
[32K Uzunluğa Kadar Duvar Saati Ölçeklenmesi]{.kicker}

<!--en:2dc398dd-->
- Aynı derlenmiş `bfloat16` kaynaştırılmış çekirdeği ($H = 32, d_h = 64$) içinde $n = 512$ ile $n = 32{,}768$ arasında yoğun nedensel dikkati ve kayan pencereli ($w = 128$) dikkati ölçüyoruz:

<!--en:d7ba6423-->
- **Doğrusal ve karesel eğim:** $n = 2{,}048$ üzerinde $n$ her ikiye katlandığında yoğun çalışma süresi dört katına çıkarken pencereli çalışma süresi doğrusal büyür (her ikiye katlanmada $2\times$).

<!--en:37e4d4b6-->
- **$32\text{K}$ uzunluğunda $> 30\times$ hızlanma:** $64.4\times$ döşeme oranının yarısı ile dörtte üçü arasındadır. Döşeme sayısı ziyaret edilen her döşemeyi eşit iş saydığından kazanç üzerinde bir üst sınırdır.

<!--en:6a9ac9a5-->
::: {.slide title="Doğrusal Dikkat: Benzerlik Çekirdeğini Çarpanlarına Ayırma"}

<!--en:eb42d192-->
[Çarpanlarına Ayrılmış Çekirdekler]{.kicker}

<!--en:10813951-->
- **Doğrusal dikkat** (Katharopoulos vd., 2020), $\phi(x) = \mathrm{elu}(x) + 1 > 0$ olmak üzere $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ ifadesini $K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$ ile değiştirir:
  $$\bigl(\phi(\mathbf{Q})\,\phi(\mathbf{K})^\top\bigr)\,\mathbf{V} \;=\; \phi(\mathbf{Q})\,\bigl(\phi(\mathbf{K})^\top \mathbf{V}\bigr)$$

<!--en:2e7187ec-->
- **Birleşme özelliği hilesi:** Önce $\phi(\mathbf{K})^\top \mathbf{V} \in \mathbb{R}^{d_h \times d_v}$ çarpımını hesaplamak hiç $n \times n$ matris kurmadan maliyeti $\Theta(n^2 d_h)$ düzeyinden **$\Theta(n d_h d_v)$** düzeyine indirir.

<!--en:632b15be-->
::: {.slide title="Hızlı Ağırlıklı RNN Olarak Nedensel Doğrusal Dikkat"}

<!--en:6cf6f5bb-->
[Yinelemeli Matris Durumu]{.kicker}

<!--en:e39a46e9-->
- Nedensel maske altında ($s \le t$) toplamlardan $\phi(\mathbf{q}_t)^\top$ çarpanını dışarı almak nedensel doğrusal dikkati tam bir yinelemeye dönüştürür:
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}, \qquad \mathbf{S}_t = \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top$$

<!--en:818751a9-->
- **Sabit üretim durumu:** $(\mathbf{S}_t, \mathbf{z}_t)$ durumu her $n$ dizi uzunluğu için sabit $d_h d_v + d_h$ boyutundadır ($d_h = d_v = 64$ için `float32` biçiminde $16.25\text{ KiB}$).

<!--en:ebf61ddf-->
::: {.slide title="Kodda Paralel ve Yinelemeli Doğrusal Dikkat"}

<!--en:3e003ea9-->
[İki Eşdeğer Hesaplama]{.kicker}

<!--en:70efb962-->
$\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$ durum yinelemesi bir ön ek toplamı olduğundan `cumsum` ile paralel olarak veya adım adım ardışık biçimde hesaplanabilir. Eğitimde kullanılan paralel biçim:

<!--en:f1f2d486-->
::: {.slide title="Kodda Paralel ve Yinelemeli Doğrusal Dikkat (Devamı)"}

<!--en:3e003ea9-2-->
[İki Eşdeğer Hesaplama]{.kicker}

<!--en:d9e27076-->
Üretimde kullanılan yinelemeli biçim bir $(d_h, d_v)$ durumu taşır ve bunu belirteç belirteç günceller:

<!--en:47f458fd-->
::: {.slide title="Parçalı Doğrusal Dikkat: Donanım Dostu Eğitim"}

<!--en:2be2e366-->
[Parça Bazlı Paralel Biçim]{.kicker}

<!--en:dc37a9db-->
- **Parçalı ayrışım (Yang vd., 2024):** Diziyi $c$ uzunluğunda ($c = 64$) $n/c$ parçaya bölün; parça öncesi durumu $(\mathbf{S}, \mathbf{z})$ olan ve $t_0$ konumunda başlayan bir parça için:
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S} + \sum_{t_0 \le s \le t} \big(\phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s)\big)\,\mathbf{v}_s^\top}{\phi(\mathbf{q}_t)^\top \mathbf{z} + \sum_{t_0 \le s \le t} \phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s) + \epsilon}$$

<!--en:11ae8593-->
- Yalnızca $n/c$ parça durumunu saklarken hem parçalar arası ($\mathbf{Q}_p \mathbf{S}$) hem de parça içi ($\mathrm{tril}(\mathbf{Q}_p \mathbf{K}_p^\top)\mathbf{V}_c$) terimleri yoğun Tensor Core GEMM işlemleri olarak çalıştırır.

<!--en:78c1bba5-->
::: {.slide title="Parçalı Doğrusal Dikkati Gerçekleştirme ve Doğrulama"}

<!--en:7c74fdb6-->
[Parçalı Kod ve Eşdeğerlik]{.kicker}

<!--en:0cab97ec-->
`linear_attention_chunked` fonksiyonu diğer iki biçimle de `float32` hassasiyetinde ($\sim 10^{-7}$) uyuşur:

<!--en:9b0ee779-->
::: {.slide title="Doğrusal Dikkatin Üç Yürütme Kipinin Karşılaştırması"}

<!--en:eb93d8b3-->
[Sistem Karşılaştırması]{.kicker}

<!--en:86d14685-->
- **Paralel (`cumsum`):** Tüm $n$ durum matrisini bellekte kurar ($n = 16\text{K}$ için $256\text{ MiB}$); yalnızca kısa hata ayıklama dizileri için kullanışlıdır.

<!--en:f301ba9f-->
- **Yinelemeli döngü:** Sabit $16\text{ KiB}$ durum (adım başına $O(1)$); belirteç belirteç üretim için idealdir.

<!--en:ad504271-->
- **Parçalı ($c = 64$):** Hızlı paralel eğitim ve ön doldurma için Tensor Core GEMM işlemlerini $64\times$ daha küçük durum belleğiyle birleştirir.

<!--en:c822fc80-->
::: {.slide title="Doğrusal Dikkatin Sınırları: Kapasite ve Keskinlik"}

<!--en:beae4b52-->
[Temel Sınırlılıklar]{.kicker}

<!--en:a260c2f9-->
Sınırsız bir anahtar–değer geçmişini sonlu bir $\phi$ öznitelik dönüşümüyle sabit $d_h \times d_v$ boyutlu bir matrise sıkıştırmak iki temel erişim kaybına yol açar:

<!--en:a2443622-->
- **1. Sonlu dik kapasite ($\le d_h$ anahtar):** $\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$ ifadesi $\mathbb{R}^{d_h \times d_v}$ içinde dış çarpımları topladığından $\mathbf{v}_s$ değerini çapraz karışmasız getirmek $s' \neq s$ için $\phi(\mathbf{q}_t)$ vektörünün $\phi(\mathbf{k}_{s'})$ vektörüne dik olmasını gerektirir; bu da en fazla $d_h$ anahtar için olanaklıdır.

<!--en:da78c2d3-->
- **2. Sıcaklık keskinleştirmesi yoktur:** Softmax içinde $\mathbf{q} \mapsto \beta \mathbf{q}$ ölçeklemesi puan farklarının üssünü alarak ($e^{\beta\Delta} \to \infty$) 1-hot aramaya yakınsar. $\phi(x) = \mathrm{elu}(x) + 1$ içinse büyük $\beta$ değerleri $\phi(\beta \mathbf{q}) \approx \beta\,\mathrm{relu}(\mathbf{q})$ verir ve $\beta$ **pay ile payda arasında sadeleşir**.

<!--en:aa1a6cf0-->
::: {.slide title="Mühendislik Rehberi: Dikkat Mekanizması Seçimi"}

<!--en:79da16e4-->
[Mimari Karar Rehberi]{.kicker}

<!--en:611485e1-->
- **Kısa/orta bağlamlar ($n \le 32\text{K}$):** Tam kaynaştırılmış FlashAttention ($\Theta(n^2 d)$ zaman, tam 1 adımlı geri çağırma).

<!--en:9aa817bd-->
- **Uzun bağlamlar ($n = 128\text{K}\text{--}1\text{M}$):** Nöbetleşe kayan pencere + periyodik genel katmanlar (örneğin Gemma 3 $5{:}1$ takvimi KV önbelleğini $17\%$ düzeyine indirir).

<!--en:10dee32b-->
- **Sabit durumlu akış:** Girdiye bağlı $\gamma_t$ sönümleme kapılarına sahip kapılı doğrusal dikkat / modern RNN'ler + melez softmax katmanları.

<!--en:0ace03ab-->
::: {.slide title="Kavram Kontrolü: Döşemeler, Önbellekler ve Doğrusal Çekirdekler"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:e2f7e05b-->
1. **Döşeme altı pencere genişliği:** $b = 128$ döşeme boyutlu kaynaştırılmış bir çekirdekte $n = 2{,}048$ dizi uzunluğunda ($T = 16$ döşeme satırı) $w = 128$ genişlikli nedensel bir pencere $2T - 1 = 31$ döşemeyi ziyaret eder. Pencereyi $w = 32$ genişliğine küçültürseniz çekirdek kaç adet $128 \times 128$ döşeme ziyaret eder?

<!--en:dacbd070-->
2. **ReLU öznitelik dönüşümü ölçeklemesi:** Doğrusal dikkatte $\phi(x) = \mathrm{relu}(x)$ kullanır ve ($\phi(\mathbf{q}_t)^\top \mathbf{z}_t > 0$ varsayımıyla) bir $\mathbf{q}_t$ sorgu vektörünü $\beta = 16$ ile çarparsanız dikkat ağırlıkları ne kadar değişir?

<!--en:d80f2efd-->
3. **2. dereceden Taylor öznitelik dönüşümü (Based):** $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h}) \approx 1 + \frac{\mathbf{q}^\top\mathbf{k}}{\sqrt{d_h}} + \frac{(\mathbf{q}^\top\mathbf{k})^2}{2d_h}$ açılımı $D = 1 + d_h + d_h^2$ boyutlu bir öznitelik dönüşümüne çarpanlarına ayrılır. $d_h = 64$ için $\mathbf{S}_t \in \mathbb{R}^{D \times d_v}$ ($d_v = 64$) durumu ne kadar yer tutar ve bir softmax KV önbelleği hangi $n$ dizi uzunluğunda bu boyutu aşar?

<!--en:07dcea37-->
::: {.slide title="Kavram Kontrolü: Döşemeler, Önbellekler ve Doğrusal Çekirdekler (Yanıtlar)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:bc4d5998-->
1. **Yine $31$ döşeme.** Çekirdek yalnızca tamamen boş $128 \times 128$ döşemeleri atladığından $2 \le w \le 128$ aralığındaki her pencere sınırı aşıp sol komşu döşemeye taşar ve bire bir aynı $2T - 1 = 31$ döşemeyi ziyaret eder.

<!--en:31cbd9c5-->
2. **Sıfır değişim.** $\mathrm{relu}(16x) = 16\,\mathrm{relu}(x)$ fonksiyonu 1. dereceden pozitif türdeş olduğundan $16$ çarpanı pay ile payda arasında özdeş biçimde sadeleşir.

<!--en:356a13ac-->
3. **$D = 1 + 64 + 4{,}096 = 4{,}161$** olur; dolayısıyla $\mathbf{S}_t$ toplam $4{,}161 \times 64$ kayan noktalı sayı (fp32 biçiminde $1.02\text{ MiB}$) tutar ve belirteç başına $2 \times 64$ kayan noktalı sayı saklayan bir softmax KV önbelleğiyle **$n = 2{,}081$ belirteçte** başa baş gelir.

<!--en:7da8e1ec-->
::: {.slide title="Özet: Pencereli ve Doğrusal Dikkat"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:51cbf751-->
| Kavram / çeşitleme | Matematiksel kural | Zaman ve bellek maliyeti | Temel ödünleşim / mühendislik dersi |

<!--en:dd7faa32-->
| **Nedensel kayan pencere** | $j \le i$ ve $i - j < w$ | $\Theta(nwd)$ FLOPs, $O(wd)$ önbellek | $L$ katman çok adımlı aktarımla $1 + L(w-1)$ belirtece ulaşır |

<!--en:bd018e26-->
| **Melez pencere + genel** | $1$ genel katman başına $r$ pencere katmanı | $n \gg w$ için önbellek oranı $\to \dfrac{1}{r+1}$ | KV önbelleğinin küçük bir kesriyle 1 adımlı uzun menzilli erişimi korur |

<!--en:2a9e9fbf-->
| **Döşemeli blok seyrekliği** | Tüm $b^2$ eleman `False` ise $b \times b$ döşemeyi atla | $w=b$ penceresi $T(T+1)/2$ yerine $2T-1$ döşeme gezer | $n=32\text{K}$ için $> 30\times$ hızlanma; $w$ ve paketli belgeleri $b$ döşeme boyutuyla hizalayın |

<!--en:b76af88d-->
| **Doğrusal dikkat** | $\mathbf{o}_t^\top = \dfrac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}$ | $\Theta(n d_h d_v)$ FLOPs, **$O(d_h d_v)$ durum** | $(\phi(\mathbf{Q})\phi(\mathbf{K})^\top)\mathbf{V} = \phi(\mathbf{Q})(\phi(\mathbf{K})^\top\mathbf{V})$ birleşme özelliği $n^2$ terimini kaldırır |

<!--en:1ed986e8-->
| **Parçalı doğrusal biçim** | Parça içi $c \times c$ + parçalar arası $\mathbf{Q}_p\mathbf{S}$ | $\Theta(nc d_h + n d_h d_v)$ FLOPs | $n$ tam durum matrisini saklamadan GPU Tensor Core birimlerinde çalışır |

<!--en:42af3a35-->
| **Kapasite ve keskinlik** | $\operatorname{rank}(\mathbf{S}_t) \le d_h$; $\mathrm{elu}+1$ için $\beta$ sadeleşir | En fazla $d_h$ dik anahtar saklar | Veriye bağlı $\gamma_t$ sönümleme kapıları ve melez softmax katmanları gerektirir |
