<!--en:17f19eff-->
# Matris Durumlu Yinelemeler

<!--en:1408ca56-->
:numref:`sec_mamba` içindeki seçici durum uzayı modelleri neyi ne kadar süreyle koruyacaklarına belirteç belirteç karar verir; ancak sabit boyutlu bir durumun birbirinden farklı kaç ilişkiyi saklayıp geri getirebileceğini henüz sormadık. Dil modellemenin büyük bölümü *ilişkisel geri çağırma* gerektirir: bir anahtarı bir değere bağlamak (`rate = 0.05` veya *"Mira is the ship's engineer"* gibi) ve anahtar yüzlerce belirteç sonra yeniden belirdiğinde değeri geri getirmek. Transformer modelleri geçmişteki her anahtarı ve değeri büyüyen bir KV önbelleğinde tutarak ve sorguyu bunların tümüyle karşılaştırarak ilişkisel geri çağırmayı çözer. Sabit boyutlu yinelemeli bir durum da anahtar–değer çiftlerini saklayıp geri getirebilir mi ve kapasitesi durum boyutuyla nasıl ölçeklenir?

<!--en:7f17cf58-->
Evet: durum, $\mathbf{v}_t \mathbf{k}_t^\top$ dış çarpımları eklenerek güncellenen ve $\mathbf{S}_t \mathbf{q}_t$ matris-vektör çarpımıyla sorgulanan bir $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ *matrisi* olduğunda bu mümkündür. Bu yapının iki örneğiyle zaten karşılaşmıştık: normalleştirilmemiş doğrusal dikkat (:numref:`sec_windowed-linear-attention`) ve Mamba'nın $H \times N$ boyutlu kanal-durum matrisi (:numref:`sec_mamba`). Aşağıda dış çarpım matris belleklerinin tam erişim hatası ve kapasite ölçeklenme yasasını türetiyor, güncelliğini yitirmiş çiftleri unutmak için girdiye bağlı skaler bir sönümleme ekliyor, sönümlü matris yinelemeleri ile nedensel maskeli doğrusal dikkat arasında *durum uzayı dualitesini* kuruyor, donanım açısından verimli parçalı eğitim algoritmasını (`chunked_linear_attention`) gerçekleştiriyor ve eğitilmiş `GatedLinearAttention` katmanlarının çok sorgulu ilişkisel geri çağırma üzerinde kuramsal kapasite yasasına uyup uymadığını sınıyoruz.

<!--en:0c392e24-->
## İlişkisel Bellek

<!--en:73238bd4-->
### Çiftleri Yazma ve Okuma

<!--en:54eae992-->
En basit ilişkisel bellek, dış çarpımları toplayarak çiftleri saklar. $\mathbb{R}^2$ içinde küçük bir örnek olarak, birbirine dik $\mathbf{k}_1 = (1, 0)^\top$ ve $\mathbf{k}_2 = (0, 1)^\top$ birim anahtarlarını $\mathbf{S} = v_1 \mathbf{k}_1^\top + v_2 \mathbf{k}_2^\top = (3, 5)$ satır vektörü içinde $v_1 = 3$ ve $v_2 = 5$ skaler değerlerine bağlayalım. İki anahtardan herhangi biriyle çarpmak kendi değerini hatasız geri getirir: $\mathbf{S}\mathbf{k}_1 = 3$ ve $\mathbf{S}\mathbf{k}_2 = 5$. Ancak $v_3 = 7$ değeriyle üçüncü bir $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$ çifti eklediğimizde $\mathbf{k}_3$, hem $\mathbf{k}_1$ hem de $\mathbf{k}_2$ ile örtüşür: $\mathbf{S}$ vektörü $(3 + 7/\sqrt{2}, 5 + 7/\sqrt{2}) \approx (7.95, 9.95)$ olur ve $\mathbf{k}_1$ sorgusu $3$ yerine $7.95$ döndürür. İki anahtar boyutu, çapraz karışma olmadan en fazla iki dik anahtar barındırır.

<!--en:d9f524c8-->
Genel durumda $\mathbf{k}_t \in \mathbb{R}^{d_k}$ anahtar vektörleri, $\mathbf{v}_t \in \mathbb{R}^{d_v}$ değer vektörleri ve $\mathbf{q}_t \in \mathbb{R}^{d_k}$ sorgu vektörleriyle durum, her adımda şu bağıntılarla güncellenen ve okunan bir $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ matrisidir:

<!--en:47fc06ed-->
Her yazma işlemi, $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$ belirteç gösteriminin öğrenilmiş doğrusal izdüşümleri olmak üzere $\mathbf{k}_t$ yönünü $\mathbf{v}_t$ değerine eşleyen bir kerteli $\mathbf{v}_t \mathbf{k}_t^\top$ matrisini ekler.

<!--en:c9c1690f-->
### Doğrusal Dikkat

<!--en:22ff05d5-->
:eqref:`eq_ms-recurrence` bağıntısını $\mathbf{S}_0 = \mathbf{0}$ başlangıcından açmak, toplamsal bir matris yinelemesinin normalleştirilmemiş nedensel doğrusal dikkati (:numref:`sec_windowed-linear-attention`, :citet:`Katharopoulos.Vyas.Pappas.ea.2020`) hesapladığını ortaya koyar:

<!--en:6090a26e-->
Sağdan değerlendirildiğinde her $\mathbf{y}_t$ çıktısı geçmişteki her $\mathbf{v}_s$ değerini $\mathbf{k}_s^\top \mathbf{q}_t$ iç çarpım benzerliğiyle ağırlıklandırır; soldan değerlendirildiğinde ise dış çarpımların toplamı sabit boyutlu yinelemeli $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ durumunda ileri taşınır.

<!--en:08d441d6-->
### Girişim

<!--en:bec15793-->
Çapraz karışma sinyali bastırmadan önce $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$ kaç çift saklayabilir? Saklanan bir $\mathbf{k}_j$ birim anahtarıyla ($\|\mathbf{k}_j\| = 1$) sorgulama yapmak, hedef değeri diğer $n - 1$ çiftin girişiminden ayırır:

<!--en:59a81a77-->
Tam sıfır hatalı okuma karşılıklı olarak dik anahtarlar gerektirir ve $\mathbb{R}^{d_k}$ uzayı bunlardan en fazla $d_k$ tanesine izin verir. Rastgele birim anahtarlar için beklenen girişimi tam olarak hesaplayabiliriz.

<!--en:85b1d5a3-->
**Önerme.** $\mathbf{k}_1, \ldots, \mathbf{k}_n$, $\mathbb{R}^{d_k}$ birim küresi üzerinde bağımsız ve tekdüze dağılmış olsun; $\mathbf{v}_1, \ldots, \mathbf{v}_n \in \mathbb{R}^{d_v}$ ise anahtarlardan bağımsız olarak seçilen birim vektörler olsun. Bu durumda saklanan her anahtardaki beklenen karesel erişim hatası şöyledir:

<!--en:e5f1234f-->
**İspat.** $\sum_{i \neq j} (\mathbf{k}_i^\top \mathbf{k}_j)\mathbf{v}_i$ toplamının karesel normu açıldığında, $\mathbf{k}_j$ üzerinde koşullandırıldığında $\mathbf{k}_i^\top \mathbf{k}_j$ ve $\mathbf{k}_l^\top \mathbf{k}_j$ ortalaması sıfır olan bağımsız değişkenler olduğundan $i \neq l$ çapraz terimleri beklentide sıfır olur. $\|\mathbf{v}_i\|^2 = 1$ olduğundan geriye $n - 1$ adet $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2]$ köşegen terimi kalır. $\mathbb{R}^{d_k}$ içindeki birim kürenin dönel bakışımından ötürü $\mathbf{k}_i$ vektörünün her koordinatının beklenen karesi $1/d_k$ olur; dolayısıyla $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2] = 1/d_k$ elde edilir. Girişim yapan $n - 1$ çift üzerinden toplamak $(n - 1)/d_k$ sonucunu verir. $\blacksquare$

<!--en:fde9db7b-->
Erişim hatasının bir çiftin *ne zaman* yazıldığına değil $(n - 1)/d_k$ yük oranına bağlı olduğuna dikkat edin: toplamsal bir bellek çiftleri yaşlanma yüzünden değil kalabalıklaşma yüzünden kaybeder.

<!--en:696b0e5a-->
:eqref:`eq_ms-capacity-law` yasasını NumPy içinde deneysel olarak sınamak üzere `matrix_memory`, birim anahtarlardan ve kod kitabı değerlerinden oluşan $n$ çifti $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$ içine yazar (isteğe bağlı paylaşılan yön ilintisi $\rho$ ile) ve 256 vektörlü bir birim kod kitabı üzerinde hem ortalama karesel erişim hatasını hem de en yakın komşu geri çağırma oranını döndürür:

<!--en:65fd7061-->
Bağımsız rastgele anahtarlar ($d_k \in \{32, 64, 128\}, \rho = 0$) ve ilintili anahtarlar ($d_k = 64, \rho = 0.5$) için $n \in \{8, 16, \ldots, 512\}$ çift yükleri boyunca `matrix_memory` fonksiyonunu değerlendiriyor ve karesel okuma hatalarını $(n - 1)/d_k$ kuramsal doğrusuna karşı çiziyoruz:

<!--en:c49f4300-->
Grafikten ve tablodan iki özellik hemen göze çarpar:

<!--en:21174fba-->
1. **Geri çağırma toplam $d_k d_v$ durum elemanıyla ölçeklenir:** Karesel hata eğrileri doğrudan $(n - 1)/d_k$ üzerinde uzanır. Yine de toplam karesel hatanın $\approx 1$ olduğu ($\|\mathbf{v}_j\|^2 = 1$ birim sinyali kadar büyük) $n = d_k = d_v = 64$ noktasında en yakın komşu geri çağırması hâlâ $1.00$ düzeyindedir ($n = 128$ için $96\%$). Neden? Çünkü girişim vektörü tüm $d_v$ değer boyutu boyunca eşyönlü (izotropik) olarak yayılır; dolayısıyla tek bir aday kod kitabı vektörü üzerindeki izdüşümünün varyansı $\approx n / (d_k d_v)$ olur. $d_v = d_k$ iken $d_k$ boyutunu iki katına çıkarmak $d_k d_v$ durum elemanlarını dört katına çıkarır ve sabit bir doğrulukta geri çağrılan çift sayısını da dört katına çıkarır ($d_k = 32$ için $n = 32$ ve $d_k = 64$ için $n = 128$ yükünde $96\%$; $d_k = 128$ için $n = 512$ yükünde $94\%$; Alıştırma :exref:`ex_ms-value-width`, $d_k$ ve $d_v$ boyutlarını birbirinden bağımsız olarak değiştirir).

<!--en:af16c627-->
2. **Anahtar ilintisi indirgenemez bir hata tabanı yaratır:** Anahtarlar $\rho$ ağırlığıyla bir yönü paylaştığında ikili anahtar örtüşmesi ortalama $\approx \rho^2$ olur ve sıfır ortalamalı değerler için şu beklenen karesel hatayı verir:

   $$
   \mathbb{E}\,\big\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\big\|^2 \approx
   (n - 1)\Big(\rho^4 + \frac{(1 - \rho^2)^2}{d_k}\Big)
   $$

   (buna sonlu kod kitabı örneklem ortalamasından gelen $n$ cinsinden karesel bir terim eklenir; bkz. Alıştırma :exref:`ex_ms-correlated-keys`). $\rho^4$ terimi $d_k$ büyüdükçe küçülmediğinden, ilintili anahtarlar ($\rho = 0.5$) $n = d_k = 64$ noktasındaki geri çağırmayı $1.00$ düzeyinden $0.49$ düzeyine düşürür.

<!--en:f74a1750-->
## Sönümleme

<!--en:707cfc85-->
### Eski Çiftleri Unutma

<!--en:fa3dd979-->
Sönümleme olmadan yazılmış her çift $\mathbf{S}_t$ içinde tam ağırlıkla kalır; dolayısıyla girişim dizi uzunluğuyla sınırsız biçimde büyür. Her yazmadan önce durumu skaler bir $a_t \in (0, 1)$ sönümlemesiyle çarpmak daha eski çiftleri zayıflatır:

<!--en:8c2f15ff-->
Sabit bir $a$ sönümlemesinde $\ell$ adım önce yazılmış bir çift $a^\ell$ ağırlığı taşır. Ağırlıkların toplamı $1/(1 - a)$ olur ($1/(1 - a)$ çiftlik etkin bir pencere); girişim varyansına giren karesel ağırlıkların toplamı ise $1/(1 - a^2)$ değerine eşit olarak toplam dizi uzunluğundan bağımsız biçimde durağan durum beklenen girişimini $1 / ((1 - a^2) d_k)$ ile sınırlar (Alıştırma :exref:`ex_ms-sliding-window`). $a_t$ değerini girdi belirtecinden hesaplamak her başın durumunu bir aralık boyunca tutmasını ve konu ya da yan tümce sınırlarında temizlemesini sağlar. (İlgili türevler RetNet :cite:`Sun.Dong.Huang.ea.2023` içinde baş başına sabit sönümlemeler, Mamba-2 :cite:`Dao.Gu.2024` içinde baş başına girdiye bağlı skaler sönümlemeler veya Geçitli Doğrusal Dikkat :cite:`Yang.Wang.Shen.ea.2024` içinde anahtar koordinatı başına $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$ vektör sönümlemeleri kullanır; biz baş başına girdiye bağlı tek bir skaler sönümleme kullanıyoruz.)

<!--en:f49f0942-->
### Matris Bellekler Olarak Seçici Durum Uzayı Modelleri

<!--en:524ea3a2-->
Mamba'nın seçici SSM katmanının (:numref:`sec_mamba`; $D_c x_{t,c}$ atlama bağlantısı dışarıda bırakılarak) $H$ adet $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ kanal durumunu bir $\mathbf{S}_t \in \mathbb{R}^{H \times N}$ matrisinin satırları olarak üst üste dizmek, Mamba'nın halihazırda sönümlü bir matris durumlu yineleme olduğunu ortaya koyar:

<!--en:1f0370bd-->
Terimler :eqref:`eq_ms-decay` ile eşleştirildiğinde değer vektörü $\mathbf{v}_t = \boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$, anahtar vektörü $\mathbf{k}_t = \mathbf{B}_t \in \mathbb{R}^N$ ve sorgu vektörü $\mathbf{q}_t = \mathbf{C}_t \in \mathbb{R}^N$ olur. Tek fark, Mamba'nın $\mathbf{E}_t \in \mathbb{R}^{H \times N}$ sönümleme matrisinin hem kanallar hem de durumlar boyunca değişmesidir; $\mathbf{E}_t$ matrisini baş başına tek bir $a_t$ skaleriyle kısıtlamak Mamba-2 :cite:`Dao.Gu.2024` mimarisini verir (Alıştırma :exref:`ex_ms-mamba`) ve aşağıdaki matris çarpımlı dual biçimin önünü açar.

<!--en:1d563f52-->
## Dual Biçim

<!--en:7bab332e-->
### Sönümlemeyle Açılım

<!--en:e662ade6-->
:eqref:`eq_ms-decay` bağıntısını $\mathbf{S}_0 = \mathbf{0}$ başlangıcından açmak, $s$ adımında yazılan bir çiftin $t \ge s$ adımına $L_{ts} = a_{s+1} a_{s+2} \cdots a_t$ birikimli sönümleme çarpımıyla zayıflamış olarak ulaştığını gösterir:

<!--en:aebf667d-->
$\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, \mathbf{y}_t$ vektörlerini $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{Y}$ matrislerinin satırları olarak üst üste dizmek ve $s > t$ için $L_{ts} = 0$ koymak *dual biçimi* verir:

<!--en:5922a188-->
:eqref:`eq_ms-semiseparable` bağıntısı, *öğrenilmiş, girdiye bağlı bir sönümleme maskesi* $\mathbf{L}$ içeren nedensel doğrusal dikkattir; :citet:`Dao.Gu.2024` bu karşılıklılığı *durum uzayı dualitesi* (SSD) olarak adlandırır. :eqref:`eq_ms-semiseparable` ifadesini adım adım yineleme olarak hesaplamak $O(T d_v d_k)$ iş ve $O(d_v d_k)$ bellek gerektirirken, tam $T \times T$ boyutlu $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ matrisi üzerinden hesaplamak $O(T^2(d_k + d_v))$ iş ve $O(T^2)$ bellekle paralel matris çarpımları halinde çalışır. Adım adım ilerleyen ardışık `linear_attention_recurrent` yinelemesinden başlayarak her iki biçimi açıkça yazalım:

<!--en:be53f146-->
Ardından `decay_mask(log_a)`, `linear_attention_dual` fonksiyonunun tüm konumlar boyunca tek seferde $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ hesaplayabilmesi için birikimli toplamlar aracılığıyla alt üçgensel $L_{ts} = \exp(\sum_{r=s+1}^t \log a_r)$ sönümleme matrisini oluşturur:

<!--en:5dbd7fcc-->
### Parçalı Hesaplama

<!--en:d5b3a7c5-->
Saf biçimlerin ikisi de GPU eğitimi için ideal değildir: belirteç düzeyindeki yineleme $T$ adet küçücük ardışık adım çalıştırırken, tam dual biçim baş başına $T \times T$ boyutlu bir matris oluşturur. *Parçalama*, diziyi $m$ uzunluğunda $T / m$ parçaya bölerek her iki dünyanın en iyi yanlarını bir araya getirir (:numref:`fig_ms-semiseparable`). Parçalar arası herhangi bir $L_{ts}$ sönümlemesi (anahtarın kendi parçasının sonuna kadarki sönümlemesi) $\times$ (aradaki parçaların sönümlemeleri) $\times$ (sorgunun kendi parçasının başından itibaren sönümlemesi) biçiminde çarpanlarına ayrıldığından, $\mathbf{L}$ matrisinin köşegen dışı her bloğu $1$ kertelidir ve $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ matrisinin köşegen dışı her bloğu en fazla $d_k$ kertelidir; bu da parça sınırları boyunca taşınan $d_v \times d_k$ boyutlu durum matrisiyle eksiksiz olarak özetlenir (Alıştırma :exref:`ex_ms-rank-one`).

<!--en:3d0629df-->
![Rastgele sönümlemeler için parçalara bölünmüş :eqref:`eq_ms-semiseparable` içindeki $\mathbf{L}$ maskesi. Mavi çerçeveli köşegen bloklar paralel olarak hesaplanan küçük maskeli dikkat çarpımlarıdır. Köşegenin altındaki turuncu çerçeveli her blok $\mathbf{L}$ içinde bir kerteli ve $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ içinde en fazla $d_k$ kertelidir ve oklarla gösterilen parçadan parçaya aktarılan durumla karşılanır; sönümlemeler biriktikçe gölgeleme zayıflar.](../img/mdl-modernrnn-semiseparable.svg)

<!--en:676da4f0-->
Her parçanın içindeki konumları $1$ ile $m$ arasında indisleyerek `chunked_linear_attention` üç yığınlanmış adımda ilerler:

<!--en:3047b8ac-->
1. **Parçaların içinde (köşegen bloklar):** $m$ uzunluğundaki her parçanın içinde kendi $m \times m$ sönümleme maskesini kullanarak :eqref:`eq_ms-semiseparable` dual biçimini paralel olarak hesaplar.

<!--en:924f9621-->
2. **Parçalar boyunca (parça sınırı durumları):** $\gamma^{(c)} = a_1 \cdots a_m$, $c$ parçasının toplam sönümlemesi olsun. $c$ parçasının sonundaki durum şu parça düzeyindeki doğrusal yinelemeyi sağlar:

   $$\mathbf{S}^{(c)} = \gamma^{(c)}\, \mathbf{S}^{(c-1)} + \sum_{t=1}^{m}
   L_{mt}\, \mathbf{v}_t \mathbf{k}_t^\top,$$

   `d2l.linear_scan` bunu tüm $T / m$ parça boyunca $\lceil \log_2(T/m) \rceil$ turda hesaplar.

<!--en:1260dfe1-->
3. **Geçmiş durum okuması (köşegen dışı bloklar):** $c$ parçasındaki her $t$ konumuna $(a_1 \cdots a_t)\,\mathbf{S}^{(c-1)}\mathbf{q}_t$ ekler.

<!--en:f7c00f01-->
Artık FLOP işlemlerinin neredeyse tamamı yoğun matris çarpımlarıdır ve tepe çalışma belleği $O(T^2)$ düzeyinden $O(Tm + (T/m) d_v d_k)$ düzeyine düşer.

<!--en:be75fd21-->
Ardışık yinelemenin, tam dual biçimin ve $m \in \{16, 64, 256\}$ parça boyutları boyunca parçalı algoritmanın $T = 512$ uzunluğundaki bir dizi üzerinde float32 hassasiyetine kadar uyuştuğunu denetleyelim.

<!--en:969fb426-->
Tüm biçimler $\sim 10^{-6}$ bağıl hataya kadar uyuşur (Alıştırma :exref:`ex_ms-operations` en uygun $m$ parça boyutunu inceler).

<!--en:03ba5c53-->
## Geçitli Doğrusal Dikkat Katmanı

<!--en:2cdc020d-->
### Katman

<!--en:43fb5364-->
`GatedLinearAttention`, çok başlı parçalı doğrusal dikkati bir dizi karıştırıcısı içine sarar. Her $h$ başı için girdiye bağlı skaler bir $a_{t,h} = \sigma(\mathbf{w}_h^\top \mathbf{x}_t + b_h)$ sönümlemesi hesaplar; ek girdiler başlangıç zaman ölçekleri $\tau_h$ ($a_{t,h} \approx e^{-1/\tau_h}$) başlar boyunca $[4, 256]$ adım aralığını log-tekdüze kapsayacak biçimde `init_decays` aracılığıyla ilklenir.

<!--en:500c3b18-->
:numref:`sec_deltanet` bloğun geri kalanını kopyalamadan `GatedLinearAttention` alt sınıfını oluşturabilsin ve delta kuralını yerine takabilsin diye bellek güncellemesini bir `memory` metodunda yalıtıyoruz. `heads_to_batch` ve `batch_to_heads` metotları baş eksenini yığın eksenine katlar ve geri açar.

<!--en:1743c351-->
İleri geçişte (:numref:`fig_ms-gla-layer`):

<!--en:6024ab52-->
1. 4 genişlikli derinlik bazlı bir nedensel evrişim ve SiLU, $t$ konumundaki bir değer belirtecinin tek bir katman içinde doğrudan $t - 1$ konumundaki anahtar belirtecine bağlanabilmesi için bitişik belirteçleri $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ içine karıştırır (:numref:`sec_hybrids` bu evrişimi çıkararak etkisini inceler).

<!--en:906fcbd5-->
2. Sorgular ve anahtarlar birim uzunluğa $\ell_2$-normalleştirilir (:eqref:`eq_ms-capacity-law` kurulumuyla eşleşecek biçimde).

<!--en:69cd6401-->
3. Her başın okuması RMS ile normalleştirilir, $\textrm{SiLU}(\mathbf{W}_g \mathbf{x}_t)$ ile geçitlenir ve yeniden $d$ genişliğine izdüşürülür :cite:`Yang.Wang.Shen.ea.2024`.

<!--en:a2fecba2-->
![Geçitli doğrusal dikkat katmanı. Bir izdüşüm ve kısa bir nedensel evrişim her başın sorgularını, anahtarlarını ve değerlerini verirken, ikinci bir izdüşüm her başa kendi $a_t$ sönümlemesini verir. Matris bellek parçalar halinde hesaplanır. Okuması baş başına RMS ile normalleştirilir, girdiden hesaplanan bir geçitle çarpılır ve yeniden $d$ genişliğine izdüşürülür.](../img/mdl-modernrnn-gla-layer.svg)

<!--en:a9dfdd80-->
### İlişkisel Geri Çağırma

<!--en:3520e417-->
Eğitilmiş bir sinir ağı, matris durumunu rastgele anahtarlar için türetilen $O(d_k d_v)$ kapasite yasasına göre doldurur mu? Bunu yapay *çok sorgulu ilişkisel geri çağırma* kıyaslamasını :cite:`Arora.Eyuboglu.Timalsina.ea.2024` kullanarak sınıyoruz. Her dizi $n$ anahtar–değer çifti (farklı bir anahtar belirteci ve ardından 4 sınıftan çekilen bir değer belirteci), isteğe bağlı dolgu belirteçleri ve son olarak sorgu olarak rastgele sırada yeniden tüm $n$ anahtarı sunar. (`num_rebound` ve `gap` seçenekleri anahtarların bir alt kümesinin üzerine yeni bir değer yazar ve :numref:`sec_deltanet` içinde kullanılır.)

<!--en:2313cf0b-->
4 çift ve 1 yeniden bağlanan anahtar içeren kısa bir diziyi inceleyelim (`0..3` belirteçleri değer, `4..515` belirteçleri anahtar ve `516` belirteci dolgudur):

<!--en:1110dfe7-->
$n \in \{4, 8, 16, 32, 64\}$ çift yükleri arasında döngü yaparak bir modeli 2000 AdamW adımı boyunca (kosinüs ısınmalı $0.01$ tepe öğrenme oranı) eğiten ve her yükte 1024 yeni dizi üzerinde geri çağırmayı değerlendiren `train_recall` eğitim düzeneğini kaydediyoruz.

<!--en:d6b11775-->
Model genişliğini veya parametre sayısını *değiştirmeden* matris durumu kapasitesini değiştirmek için, `memory_model(num_heads)` içinde iki bloklu bir `SeqLM` modelini $d = 32$ genişliğinde sabitliyor ve bu genişliği boyutu $e = d / h \in \{4, 8, 16\}$ olan $h \in \{8, 4, 2\}$ başa bölüyoruz:

<!--en:385f4e66-->
Her baş $e \times e$ boyutlu bir durum matrisi tuttuğundan, katman başına toplam durum elemanları $h \cdot e^2 = d \cdot e \in \{128, 256, 512\}$ olarak ölçeklenirken toplam parametre sayısı neredeyse bire bir aynı kalır (yaklaşık $37{,}000$). `train_recall` ile her baş yapılandırmasını ikişer kez eğitiyoruz:

<!--en:83e54df0-->
Ortalama geri çağırma doğruluğunu çift sayısı $n \in \{4, 8, 16, 32, 64\}$ karşısında çizmek ve tablolaştırmak, erişim kapasitesinin toplam durum elemanlarıyla nasıl ölçeklendiğini gösterir:

<!--en:18be78bc-->
Üç yapılandırmanın tamamı 4 çifti çözer ($\ge 98\%$) ve çift yükü büyüdükçe geri çağırma doğrudan durum elemanlarıyla ölçeklenir: durum kapasitesini 128 elemandan ($8 \times 4^2$) 256 elemana ($4 \times 8^2$) iki katına çıkarmak verilen bir doğrulukta geri çağrılan çift sayısını yaklaşık iki katına çıkarır (64 çiftte $\sim 0.50$ düzeyinden $\sim 0.75$ düzeyine) ve 512 eleman ($2 \times 16^2$), $\ge 16$ olan tüm yüklerde 128 elemanı geride bırakır.

<!--en:25d350da-->
Her toplamsal matris bellekte yapısal bir kusur kalır: $\mathbf{v}_t \mathbf{k}_t^\top$ yazmak, halihazırda $\mathbf{k}_t$ altında saklanan değere yalnızca *ekleme yapar*. Bir anahtar ikinci kez yeni bir değere bağlanırsa o anahtarı sorgulamak eski ve yeni değerlerin bir üst üste binmesini döndürür. Belleğe bir anahtarın değerinin *üzerine yazmayı* öğretmek :numref:`sec_deltanet` konusudur.

<!--en:30ac03ff-->
## Özet

<!--en:a435fbad-->
Matris değerli bir $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ durumu, $\mathbf{v}_t \mathbf{k}_t^\top$ dış çarpım yazmaları aracılığıyla anahtar–değer çiftlerini saklar ve $\mathbf{S}_t \mathbf{q}_t$ doğrusal sorguları aracılığıyla onları geri getirir. Açıldığında bu yineleme nedensel doğrusal dikkattir ve Mamba'nın seçici SSM katmanı $\mathbf{B}_t$ anahtarı ile $\mathbf{C}_t$ sorgusuna sahip bir örneğidir. Rastgele birim anahtarlar altında ikili çapraz karışma $n$ yazmadan sonra $(n - 1)/d_k$ beklenen karesel erişim hatası üretirken, en yakın komşu geri çağırma kapasitesi toplam $d_k d_v$ durum elemanıyla ölçeklenir. Baş başına girdiye bağlı skaler bir $a_t \in (0, 1)$ sönümlemesi eklemek eski çiftleri zayıflatır ve nedensel maskeli doğrusal dikkat $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ ile *durum uzayı dualitesini* verir. Bu dual biçimi parçalar halinde hesaplamak, paralel parça içi matris çarpımlarını $O(T)$ bellekte parçalar arası bir taramayla birleştirir. Sabit parametre sayısında çok sorgulu ilişkisel geri çağırmada bir `GatedLinearAttention` katmanının durum elemanlarını iki katına çıkarmak geri çağırabildiği çift sayısını yaklaşık iki katına çıkarır; ancak salt toplamsal yazmalar yine de daha önce bağlanmış bir anahtarın üzerine yazamaz.

<!--en:2294243a-->
## Alıştırmalar

<!--en:17cf6afe-->
1. **Matris bellek olarak Mamba.** $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\,
   \boldsymbol{\Lambda})$ olmak üzere $\mathbf{S}_t = \mathbf{E}_t \odot \mathbf{S}_{t-1} +
   (\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\, \mathbf{B}_t^\top$ biçiminde, sönümlemenin logaritması $c$ satırı $\Delta_{t,c}$ adım büyüklüğüyle ölçeklenmiş hızlar matrisidir.
    1. $\boldsymbol{\Delta}_t$ ve $\boldsymbol{\Lambda}$ hızları üzerindeki hangi koşullar altında $\mathbf{E}_t$ birler matrisinin skaler bir katı olur ve böylece güncelleme :eqref:`eq_ms-decay` biçimini alır? Mamba-2 bu koşullardan hangilerini dayatır ve neyi girdiye bağlı tutar?
    1. Bu bölümdeki her sönümleme biçimi (RetNet, Mamba-2, geçitli doğrusal dikkat, Mamba) için $d_v \times d_k$ elemanlı bir başın sönümlemesini belirleyen belirteç başına girdiye bağlı sayı adedini sayın.
   :exlabel:`ex_ms-mamba`

<!--en:00d905e4-->
1. **Bir kerteli bloklar.** $p_t = a_1 a_2 \cdots a_t$, :eqref:`eq_ms-semiseparable` içindeki sönümlemelerin çarpımları olsun.
    1. $L_{ts}$ büyüklüğünü $p_t$ cinsinden ifade edin ve satır indislerinin tümü sütun indislerinin en az kendisi kadar büyük olan her $\mathbf{L}$ alt matrisinin bir kerteli olduğunu gösterin.
    1. Buradan bir parçayı daha önceki bir parçaya bağlayan her $\mathbf{L} \odot
       \mathbf{Q}\mathbf{K}^\top$ bloğunun kertesinin en fazla $d_k$ olduğu sonucunu çıkarın. `chunked_linear_attention` fonksiyonunun böyle bir bloğun sorgu tarafı ve anahtar tarafı sönümlemelerini nerede uyguladığını belirleyin.
    1. Anahtar koordinatı başına sönümleme kullanıldığında, yani $\mathbf{S}_t = \mathbf{S}_{t-1}
       \textrm{diag}(\boldsymbol{\alpha}_t) + \mathbf{v}_t
       \mathbf{k}_t^\top$ durumunda hiçbir tekil $\mathbf{L}$ maskesi $\mathbf{Q}\mathbf{K}^\top$ ile çarpılmaz. $t$ sorgusu ile $s$ anahtarının sönümlü puanını yazın ve iki parçayı birbirine bağlayan bir bloğun kertesinin yine en fazla $d_k$ olduğunu gösterin.
   :exlabel:`ex_ms-rank-one`

<!--en:1b22bd61-->
1. **İşlem sayma.** Bir çarpma-toplama işlemini iki kayan nokta işlemi olarak sayın, $d_k = d_v = d$ alın ve başat terimleri tutun.
    1. $T$ uzunluğunda ve $m$ parça boyutunda yinelemenin, dual biçimin ve parçalı biçimin işlemlerini sayın. Parçalı sayımı algoritmanın üç kısmına ayırın.
    1. $m \le d$ iken parçalı biçimin en fazla yinelemenin küçük bir sabit katı kadar maliyetli olduğunu gösterin ve $T = 4096$, $d = 64$, $m = 256$ değerlerinde parçalı işlemlerin dual işlemlere oranını hesaplayın.
    1. Bir çizelgenin çalışma süresini, işlemlerinin bir $P$ iş çıkarma hızına bölümü artı ardışık adım başına sabit bir $\tau$ süresi olarak modelleyin: yineleme için $T$ adım ve parçalı biçim için $T/m$ adım. Parçalı süreyi en aza indiren parça boyutunu bulun ve $T = 4096$, $d = 64$, saniyede $P = 10^{13}$ işlem ve $\tau = 5\,\mu\textrm{s}$ için hesaplayın. Model parçalı biçimin yinelemeden ne kadar daha hızlı olacağını öngörür?
   :exlabel:`ex_ms-operations`

<!--en:5f715f8d-->
1. **İlintili anahtarlar.** ● `matrix_memory` içindeki $\rho > 0$ anahtarları, bağımsız rastgele $\mathbf{g}_i$ birim vektörleri ve paylaşılan tek bir $\mathbf{c}$ birim vektörüyle $\sqrt{1-\rho^2}\, \mathbf{g}_i + \rho\,
   \mathbf{c}$ ifadesinin normalleştirilmiş biçimleridir. Metindeki formül iki farklı anahtarın örtüşmesini ortalaması sıfır ve varyansı $(1-\rho^2)^2/d_k$ olan bağımsız $\epsilon_{ij}$ terimleriyle $\rho^2 + \epsilon_{ij}$ olarak modeller ve ortalaması sıfır olan değerler varsayar.
    1. `matrix_memory` değerleri, ortalaması $\bar{\mathbf{v}}$ tam olarak sıfır olmayan 256 rastgele vektörlük bir kod kitabından gelir. Bunun beklenen karesel hataya $(n-1)(n-2)\,
       \|\bar{\mathbf{v}}\|^2$ ile orantılı bir terim eklediğini gösterin ve tam öngörünüzü ölçülen hatalarla karşılaştırın.
    1. Kod kitabını merkezleyin (ortalamasını çıkarın, ardından her elemanı yeniden normalleştirin) ve eğrinin yukarı doğru bükülmesinin ortadan kalktığını denetleyin.
    1. $d_k = 64$ ve $d_k = 256$ boyutlarında $\rho \in \{0, 0.25, 0.5,
       0.75\}$ için hatayı ve geri çağırmayı ölçün. Hangi $\rho$ değerleri için daha geniş anahtar hâlâ yardımcı olur ve hata nerede $(n-1)
       \rho^4$ değerine yaklaşır?
   :exlabel:`ex_ms-correlated-keys`

<!--en:711ec0c7-->
1. [code] **Farklı genişlikte anahtarlar ve değerler.** ● Kod kitabının $\mathbb{R}^{d_v}$ içinde 256 rastgele birim vektör tutması için `matrix_memory` fonksiyonuna kendine ait bir `d_v` değer genişliği verin.
    1. $n/(d_k d_v) = 1/32$ oranını sabit tutun ve $(d_k, d_v) = (64,
       64)$, $(256, 16)$ ve $(16, 256)$ için geri çağırmayı ölçün. Geri çağırma yalnızca $d_k d_v$ çarpımına mı bağlıdır?
    1. Beklenen karesel okuma hatasının $d_v$ boyutuna bağlı olmadığını, dolayısıyla ölçtüğünüz sonucu açıklayamayacağını gösterin.
    1. Her kod kitabı elemanı anahtarların yaklaşık $n/256$ kadarı altında saklanır. Bunların okuma anahtarıyla örtüşmelerinin söz konusu eleman boyunca yaklaşık $n/(256\, d_k)$ varyanslı bir bileşen eklediğini gösterin ve çarpım yasasının hangi şekillerde başarısız olduğunu açıklamak için bunu kullanın.
   :exlabel:`ex_ms-value-width`

<!--en:2c2e8660-->
1. [code] **Kayan pencere olarak sönümleme.** ● Sondan $\ell$ adım önce yazılan çiftin son belleğe $a^\ell$ ağırlığıyla girmesi için `matrix_memory` fonksiyonuna sabit bir $a$ sönümlemesi ekleyin.
    1. $d_k = 64$ ve $n = 256$ değerlerinde $a \in \{1, 0.99,
       0.95, 0.9\}$ için çiftlerin en eski ve en yeni dörtte birlik kısımlarında geri çağırmayı ayrı ayrı ölçün. Sönümleme en yeni çiftlere ne kazandırır ve en eski çiftlere neye mal olur?
    1. Önermenin ispatını izleyerek herhangi bir anahtardaki beklenen karesel girişimin en fazla $1 / ((1-a^2)\, d_k)$ olduğunu gösterin. $a < 1$ ne olursa olsun karesel sinyali $a^{2\ell}$ bu sınırı aşan çift sayısının en fazla yaklaşık $d_k / e$ olduğunu gösterin.
   :exlabel:`ex_ms-sliding-window`

<!--en:8afd5e9c-->
[Tartışmalar](https://d2l.discourse.group/t/36783)

<!--en:4bc4427d-->
Matris durumlu yinelemeler ve geçitli doğrusal dikkat<br>**dış çarpım anahtar–değer belleği · kapasite ve girişim yasaları · durum uzayı dualitesi · parçalı eğitim**

<!--en:6488f651-->
::: {.slide title="Vektör Durumlarından İlişkisel Anahtar–Değer Matrislerine"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:02923d0a-->
- **İlişkisel geri çağırma:** Dil ve kod sürekli olarak bir anahtarı bir değere bağlar (`rate = 0.05`) ve yüzlerce belirteç sonra onu geri getirir.

<!--en:bc56dae6-->
- **Dış çarpım matris durumu:** $\mathbf{h}_t \in \mathbb{R}^d$ durumunu $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ matrisine yükseltmek, anahtar adresli 1 kerteli dış çarpımlar yazar ve $\mathbf{S}_t \mathbf{q}_t$ aracılığıyla sorgular.

<!--en:11907a2c-->
::: {.slide title="Boyut 2 Örneğinde Dış Çarpım Yazmaları ve Çapraz Karışma"}

<!--en:9914b045-->
[Geometrik Sezgi]{.kicker}

<!--en:fd786e2a-->
- **$d_k$ dik anahtara kadar tam okuma:** $\mathbb{R}^2$ içinde birbirine dik $\mathbf{k}_1 = (1, 0)^\top, \mathbf{k}_2 = (0, 1)^\top$ sıfır girişim yaşar ($\mathbf{k}_1^\top \mathbf{k}_2 = 0$).

<!--en:2808fd64-->
- **$n > d_k$ olduğunda çapraz karışma:** $v_3 = 7$ ile 3. anahtar $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$ eklendiğinde $\mathbf{S}\mathbf{k}_1 \approx 7.95$ okumasına $7/\sqrt{2}$ sızar.

<!--en:388564bc-->
::: {.slide title="Matris Yinelemesi Normalleştirilmemiş Doğrusal Dikkattir"}

<!--en:6c58586f-->
[Soldan ve Sağdan Birleşme]{.kicker}

<!--en:351162c9-->
- **Soldan birleşme (özyinelemeli):** Kodu çözülen belirteç başına $O(d_v d_k)$ durum ve $O(d_v d_k)$ işle $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ biriktirir.

<!--en:208b5b2c-->
- **Sağdan birleşme (dikkat görünümü):** Paralel Tensor Core GEMM işlemleriyle parçalar boyunca $\mathbf{k}_s^\top \mathbf{q}_t$ iç çarpımlarını hesaplar.

<!--en:8eec64e8-->
::: {.slide title="Rastgele Birim Anahtarlar İçin Tam Erişim Hatası Yasası"}

<!--en:58524fa2-->
[Sinyal ve Girişim]{.kicker}

<!--en:10085186-->
- **Yaşlanma değil kalabalıklaşma:** $\mathbb{R}^{d_k}$ küresi üzerindeki rastgele birim anahtarlar için saklanan her çift $(n - 1)/d_k$ beklenen karesel hatayla karşılaşır.

<!--en:e0bc942f-->
- **1B kod kitabı izdüşümü:** Herhangi bir yanlış $\mathbf{c} \in \mathbb{R}^{d_v}$ kod kitabı vektörü boyunca varyans $(n - 1)/(d_k d_v)$ düzeyine düşer.

<!--en:41026ef0-->
::: {.slide title="Çift Yükü n Karşısında Deneysel Hata ve Kod Kitabı Geri Çağırması"}

<!--en:fe59451a-->
[Kuramsal ve Ölçülen Kapasite]{.kicker}

<!--en:da1bc446-->
$(n - 1)/d_k$ doğrusuna karşı ölçülen karesel hata ve en yakın komşu geri çağırması (256 vektörlü kod kitabı):

<!--en:65db5244-->
::: {.slide title="En Yakın Komşu Geri Çağırması Neden dk dv Elemanlarıyla Ölçeklenir?"}

<!--en:7d5a514d-->
[Eşyönlü Hata İzdüşümü]{.kicker}

<!--en:fd43d6bc-->
Tablonun $d_k = d_v = 64$ satırına bakın: $n = 64$ çiftte karesel hata $(64-1)/64 \approx 1.0$ ($\|\mathbf{v}_j\|^2 = 1$ birim sinyali kadar büyük) olduğu halde en yakın komşu geri çağırması **$1.00$** düzeyindedir ($n = 128$ için $0.96$). Neden?

<!--en:1684dd86-->
- **$d_v$ değer boyutu boyunca eşyönlü yayılım:** Toplam girişim vektörünün karesel normu $\approx n / d_k$ kadardır, ancak $\mathbb{R}^{d_v}$ içinde rastgele bir yönü gösterir.

<!--en:78032b1c-->
- **Herhangi bir yanlış $\mathbf{c} \in \mathbb{R}^{d_v}$ kod kitabı vektörü üzerine 1B izdüşüm:** Gerçek $\mathbf{v}_j$ değeriyle yalnızca $\mathbf{c}$ doğrultusundaki bileşen yarışır ve bu 1B izdüşümün varyansı şöyledir:
  $$\textrm{Var}\big(\mathbf{c}^\top (\mathbf{S}\mathbf{k}_j - \mathbf{v}_j)\big) = \frac{n - 1}{d_k\, d_v}$$

<!--en:9fdd3f65-->
- **$O(d_k d_v)$ eleman yasası:** $d_v = d_k$ iken $d_k$ boyutunu iki katına çıkarmak $d_k^2$ durum elemanlarını **dört katına çıkarır** ve $\sim 95\%$ doğrulukta geri çağrılan çift sayısını **dört katına çıkarır** ($32 \to 128 \to 512$ çift).

<!--en:c451bfd7-->
::: {.slide title="Tuzak: Anahtar İlintisi İndirgenemez Bir Taban Yaratır"}

<!--en:5ea86018-->
[Eşyönsüz Girişim]{.kicker}

<!--en:514aa53b-->
- **Kaybolmayan örtüşme tabanı:** Anahtarlar $\rho > 0$ ağırlığıyla ortak bir $\mathbf{c}$ yönünü paylaştığında $(n - 1)\rho^4$ tabanı $d_k \to \infty$ iken bile küçülmez.

<!--en:6b04a845-->
- **Deneysel çöküş:** $d_k = 64, \rho = 0.5$ değerinde 64 çiftlik geri çağırma $1.00$ düzeyinden $0.49$ düzeyine düşer.

<!--en:1bf73291-->
::: {.slide title="Girdiye Bağlı Sönümlemeyle Sınırlı Girişimli Bellek"}

<!--en:3fc613cb-->
[Eski Çiftleri Unutma]{.kicker}

<!--en:aa7c9867-->
- **Etkin kayan pencere:** Sabit $a$ sönümlemesinde $\ell$ adım önce yazılmış bir çift $a^\ell$ ağırlığı taşır ve bu ağırlıkların toplamı $\frac{1}{1 - a}$ olur ($a = 0.9$ için $10$ çift; $a = 0.99$ için $100$ çift).

<!--en:88fafa97-->
- **Sınırlı durağan durum girişimi:** Karesel ağırlıkların toplamı $\frac{1}{1 - a^2}$ olur ve her $T$ uzunluğunda beklenen karesel girişimi $\frac{1}{(1 - a^2)d_k}$ ile sınırlar.

<!--en:2259d6f9-->
::: {.slide title="Sönümlü Matris Durumlu Yinelemeler Olarak Mamba ve Mamba-2"}

<!--en:aed72d15-->
[SSM ve Doğrusal Dikkati Birleştirme]{.kicker}

<!--en:b2b5f05e-->
Mamba'nın seçici SSM katmanının (§{sec_mamba}) $H$ adet $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ kanal durumunu bir $\mathbf{S}_t \in \mathbb{R}^{H \times N}$ matrisinin satırları olarak üst üste dizmek bire bir aynı dış çarpım bellek yapısını açığa çıkarır:

<!--en:aa44cf48-->
| Mimari | Değer $\mathbf{v}_t$ | Anahtar $\mathbf{k}_t$ ve sorgu $\mathbf{q}_t$ | $\mathbf{S}_{t-1} \in \mathbb{R}^{d_v \times d_k}$ üzerindeki sönümleme yapısı |

<!--en:f15cde86-->
| **Doğrusal dikkat** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Sönümleme yok ($a_t = 1$) |

<!--en:01458323-->
| **RetNet** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Baş başına sabit skaler $a \in (0, 1)$ |

<!--en:086dc0b2-->
| **Mamba-2 / skaler GLA** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Baş başına girdiye bağlı skaler $a_t \in (0, 1)$ |

<!--en:9588f14f-->
| **Vektör sönümlemeli GLA** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Anahtar koordinatı başına $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$ ($\boldsymbol{\alpha}_t \in (0, 1)^{d_k}$) |

<!--en:2e9a9697-->
| **Mamba-1 (§{sec_mamba})** | $\boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$ | $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$ | Tam eleman bazında matris $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\boldsymbol{\Lambda})$ |

<!--en:4ebdb208-->
::: {.slide title="Durum Uzayı Dualitesi (SSD): Yineleme ve Maskeli Dual Biçim"}

<!--en:37aa3886-->
[Primal ve Dual Biçimler]{.kicker}

<!--en:7a0e571c-->
- **Durum uzayı dualitesi (Dao ve Gu, 2024):** $O(T d_v d_k)$ maliyetli $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ asıl yinelemesi ile $O(T^2 d)$ maliyetli nedensel maskeli doğrusal dikkat ikili, $L_{ts} = \prod_{r=s+1}^t a_r$ ile bire bir aynı $\mathbf{Y}$ çıktısını hesaplar.

<!--en:5d9bdb44-->
::: {.slide title="Blok Yarı Ayrılabilir Yapı ve Parçalı Eğitim"}

<!--en:a1391d3c-->
[Donanım Açısından Verimli Parçalama]{.kicker}

<!--en:3e604d70-->
$T$ belirteci $m$ uzunluğunda $T/m$ parçaya bölmek Tensor Core GEMM işlemlerini doğrusal ölçeklenmeyle birleştirir:

<!--en:13cebff9-->
1. **Parça içi (mavi köşegen $m \times m$ bloklar):** Yığınlanmış matris çarpımı aracılığıyla tüm parçalar boyunca paralel olarak $(\mathbf{L}_{\text{diag}} \odot \mathbf{Q}_c \mathbf{K}_c^\top)\mathbf{V}_c$ ifadesini hesaplar.

<!--en:ca65f455-->
2. **Parçalar arası tarama (turuncu köşegen dışı bloklar):** $L_{ts}$ parça sınırları boyunca çarpanlarına ayrıldığından, $\mathbf{L}$ matrisinin köşegen dışı her bloğu **$1$ kertelidir** ($\mathbf{L}\odot\mathbf{Q}\mathbf{K}^\top$ içinde ise kertesi $\le d_k$ olur). $d_v \times d_k$ boyutlu $\mathbf{S}^{(c)} = \gamma^{(c)}\mathbf{S}^{(c-1)} + \text{writes}^{(c)}$ parça sonu durumlarını $T/m$ parça boyunca taramak $\lceil\log_2(T/m)\rceil$ tur sürer.

<!--en:5e3e535d-->
3. **Geçmiş durum okuması:** Her parça konumuna $(a_1\cdots a_t)\mathbf{S}^{(c-1)}\mathbf{q}_t$ ekler.

<!--en:cc29b9e4-->
::: {.slide title="Yinelemeli, Dual ve Parçalı Biçimlerin Eşdeğerliğini Doğrulama"}

<!--en:1b718c47-->
[Sayısal Doğrulama]{.kicker}

<!--en:6b4b4ab2-->
$T = 512, d_k = d_v = 64$ değerlerinde ardışık `linear_attention_recurrent`, tam $T \times T$ boyutlu `linear_attention_dual` ve `chunked_linear_attention` ($m \in \{16, 64, 256\}$) algoritmalarının karşılaştırılması:

<!--en:0af3e80b-->
Parçalama tepe çalışma belleğini $O(T^2)$ düzeyinden $O(Tm + (T/m)d_v d_k)$ düzeyine indirirken her üç algoritma da $\sim 10^{-6}$ bağıl hataya kadar örtüşür.

<!--en:3f70b439-->
::: {.slide title="Geçitli Doğrusal Dikkat (GLA) Dizi Karıştırıcısı"}

<!--en:dc7d6db5-->
[Katman Mimarisi]{.kicker}

<!--en:5ea195b5-->
- **4 genişlikli nedensel evrişim + SiLU:** Dış çarpım yazmasından önce bitişik $(t-1, t)$ anahtar ve değer belirteçlerini bağlar.

<!--en:956f11f4-->
- **$\ell_2$-normalleştirilmiş $\mathbf{Q}, \mathbf{K}$ ve log-tekdüze sönümlemeler:** Birim normlu anahtarları zorunlu kılar ve başlangıç baş ufuklarını $\tau_h \in [4, 256]$ aralığına yayar.

<!--en:354fabcf-->
- **Baş başına RMSNorm ve SiLU geçidi:** $\mathbf{W}_o$ çıktı izdüşümünden önce okuma ölçeğini kararlı hale getirir.

<!--en:8532f0d7-->
::: {.slide title="Çok Sorgulu İlişkisel Geri Çağırma Kıyaslama Kurulumu"}

<!--en:00ffc4b0-->
[Yapay Zorlama Testi]{.kicker}

<!--en:806ac4e2-->
Eğitilmiş bir sinir ağı, rastgele birim anahtarlar için türetilen $O(d_k d_v)$ kapasite yasasına uyar mı? Bunu **çok sorgulu ilişkisel geri çağırma** (Arora vd., 2024) üzerinde sınıyoruz:

<!--en:a4f0b65c-->
- **Dizi biçimi:** Önce $n$ anahtar–değer çifti (olası $128$ anahtardan seçilen farklı anahtar belirteçleri ve her birinin ardından $4$ sınıftan gelen bir değer belirteci), sonra dolgu belirteçleri ve son olarak sorgu olarak rastgele bir permütasyonla yeniden tüm $n$ anahtar sunulur.

<!--en:a66ce3e5-->
::: {.slide title="Sabit Parametre Sayısında Durum Elemanlarını Değiştirme"}

<!--en:a69fdbcb-->
[Deney Tasarımı ve Sonuçlar]{.kicker}

<!--en:7809603f-->
2 bloklu bir `SeqLM` modelini $d = 32$ genişliğinde (yaklaşık $37{,}000$ parametre) sabitliyor ve genişliği boyutu $d_h = 32/h \in \{4, 8, 16\}$ olan $h \in \{8, 4, 2\}$ başa bölüyoruz. Her baş $d_h \times d_h$ boyutlu bir matris tuttuğundan, katman başına toplam durum elemanları **neredeyse bire bir aynı parametre sayısında** $h \cdot d_h^2 \in \{128, 256, 512\}$ olarak ölçeklenir:

<!--en:da2dcc75-->
::: {.slide title="Eğitilmiş GLA Yeniden Bağlamaya Kadar Matris Kapasite Yasasına Uyar"}

<!--en:691c7277-->
[Geri Çağırmayı Yorumlama ve Sonraki Adım]{.kicker}

<!--en:5645bf42-->
Çok sorgulu geri çağırma eğrileri kuramsal ölçeklenme yasasını doğrular ve geriye kalan bir kusuru açığa çıkarır:

<!--en:9f5fb2eb-->
- **Kapasite $h \cdot d_h^2$ durum elemanlarıyla ölçeklenir:** $4$ çiftte her üç baş yapılandırması da $\ge 98\%$ doğruluğa ulaşır. $64$ çiftte durum elemanlarını $128$ ($8 \times 4^2$) değerinden $256$ ($4 \times 8^2$) değerine iki katına çıkarmak geri çağırmayı $\sim 0.50$ düzeyinden $\sim 0.75$ düzeyine yükseltir; yani tek bir eğitilebilir parametre eklemeden sabit bir doğruluk düzeyinde geri çağrılan çift sayısını kabaca ikiye katlar.

<!--en:1102ea04-->
- **Toplamsal üzerine yazma kusuru:** $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ dış çarpımları yalnızca *eklediğinden*, var olan bir $\mathbf{k}$ anahtarını yeni bir $\mathbf{v}^{\text{new}}$ değerine bağlamak eski ve yeni değerlerin bir üst üste binmesini döndürür. Matris durumuna **yazmadan önce okumayı** öğretmek §{sec_deltanet} hedefidir.

<!--en:3245cd82-->
::: {.slide title="Kavram Kontrolü: Kapasite, Parça Belleği ve Dualite"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:aa6b5a39-->
Şu üç soruyu çözün:

<!--en:5916cec1-->
1. $d = 256$ genişliğinde 8 başlı bir `GatedLinearAttention` katmanının ($d_h = 32$) katman başına durum elemanlarını 4 başlı bir katmanla ($d_h = 64$) karşılaştırın. Hangisi daha fazla anahtar–değer çifti tutar ve kaç kat farkla?

<!--en:793b0633-->
2. `float32` ($4$ bayt) biçiminde $T = 4{,}096$ ve $d_k = d_v = 64$ olan tek bir baş için tam $T \times T$ boyutlu $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ dual maskesi, $m = 64$ parça boyutlu parçalı hesaplamaya kıyasla ne kadar bellek kaplar?

<!--en:6a3e45e9-->
3. Sabit bir $a = 0.95$ sönümlemesi altında korunan etkin geçmiş çift sayısı $1/(1 - a)$ nedir ve $d_k = 64$ değerinde en büyük beklenen karesel girişim $1/((1 - a^2)d_k)$ kaçtır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:803a563c-->
1. $32 \times 32$ boyutlu $8$ baş $8 \times 1{,}024 = \mathbf{8{,}192\text{ entries}}$ tutarken, $64 \times 64$ boyutlu $4$ baş $4 \times 4{,}096 = \mathbf{16{,}384\text{ entries}}$ tutar; yani bire bir aynı $W_{qkv}$ parametre sayısında **iki kat fazla durum elemanı ve $\sim 2\times$ çift kapasitesi** sağlar.

<!--en:3b09942a-->
2. Tam dual matris: $4{,}096^2 \times 4\text{ B} = \mathbf{64\text{ MB}}$; parçalı biçim ($64 \times 64$ maskeli $64$ parça + $64 \times 64$ boyutlu $64$ parça durumu): $2 \times 64 \times 64^2 \times 4\text{ B} = \mathbf{2\text{ MB}}$ ($T$ ile doğrusal ölçeklenerek $32\times$ daha küçük).

<!--en:056b13fc-->
3. Etkin pencere: $1/(1 - 0.95) = \mathbf{20\text{ pairs}}$; durağan durum girişim sınırı: $1 / ((1 - 0.95^2) \times 64) \approx 1 / (0.0975 \times 64) \approx \mathbf{0.16}$.

<!--en:633073dc-->
::: {.slide title="Özet: Matris Durumlu Yinelemeler ve Doğrusal Dikkat"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:155c8c60-->
| Özellik / mekanizma | Matematiksel biçim | Ölçeklenme ve modelleme rolü |

<!--en:64c7f360-->
| **Dış çarpım belleği** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top \in \mathbb{R}^{d_v \times d_k}$, $\mathbf{y}_t = \mathbf{S}_t \mathbf{q}_t$ | Nedensel doğrusal dikkat $\sum_{s \le t} (\mathbf{k}_s^\top \mathbf{q}_t)\mathbf{v}_s$ ile eşdeğerlik |

<!--en:cd63b668-->
| **Rastgele anahtar girişimi** | $\mathbb{E}\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\|^2 = (n - 1)/d_k$ | Eşyönlü hata, kod kitabına $(n-1)/(d_k d_v)$ varyansıyla izdüşürülür |

<!--en:583391e8-->
| **Geri çağırma kapasitesi ölçeklenmesi** | Baş başına $n_{\max} \propto d_k d_v$ (katman başına $d^2 / h$) | Daha az sayıda ve daha geniş başlar eşit parametrede orantılı olarak daha fazla çift saklar |

<!--en:e7a535fd-->
| **Durum uzayı dualitesi (SSD)** | $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$, $L_{ts} = \prod_{r=s+1}^t a_r$ | Sönümlü matris yinelemesi ile maskeli doğrusal dikkati birleştirir |

<!--en:de2f4c6a-->
| **Parçalı eğitim** | $m$ uzunluklu köşegen GEMM + $(T/m)$ adımlı tarama | $O(T)$ bellek ve Tensor Core hızı için 1 kerteli köşegen dışı sönümleme bloklarından yararlanır |
