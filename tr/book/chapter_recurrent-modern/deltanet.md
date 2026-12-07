<!--en:a7514c01-->
# Delta Kuralı

<!--en:8c450eec-->
:numref:`sec_matrix-state` içindeki toplamsal matris bellekleri, her yeni çifti $\mathbf{S}_{t-1}$ içinde halihazırda ne varsa onun üzerine $\mathbf{v}_t \mathbf{k}_t^\top$ ekleyerek saklar. Bu yöntem her anahtar yalnızca bir kez bağlandığı sürece işe yarar. Gerçek metinler ve kodlar ise anahtarları sık sık *yeniden bağlar*: bir program `rate = 0.05` ataması yapar ve daha sonra bunu `rate = 0.07` olarak günceller; bir öykü bir karakteri Paris'ten Roma'ya taşır. Toplamsal yazmalar altında iki kez yazılmış bir anahtarı sorgulamak eski ve yeni değerlerinin toplamını döndürür; tekrarlanan güncellemeler ise en son değeri eski değerlerin altına gömer. Sabit boyutlu bir matris belleği bir anahtarın altında saklanan değerin üzerine nasıl yazabilir?

<!--en:dbcf1af4-->
Yanıt *yazmadan önce okumaktır*: belleğin o anda $\mathbf{k}_t$ için ne tahmin ettiğini hesaplayın ($\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$) ve yalnızca $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$ tahmin hatasını yazın. Bu *delta kuralı* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021`, ileri geçiş sırasında $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ karesel geri çağırma kaybı üzerinde tek bir çevrim içi gradyan inişi adımı uygular. Aşağıda delta kuralının izdüşüm geometrisini türetiyor, rastgele ve ilişkili anahtarlar üzerinde hem yeniden bağlama kazancını hem de sinyal aşınması maliyetini ölçüyor, parçalı üçgensel çözümle :cite:`Yang.Wang.Zhang.ea.2024` değerlendirilen `GatedDeltaNet` :cite:`Yang.Kautz.Hatamizadeh.2024` içinde skaler sönümlemeyle birleştiriyor ve dizi belleklerini çevrim içi regresyon çözücüleri olarak ele alan birleşik bir bakışla bölümü tamamlıyoruz.

<!--en:addf4128-->
## Toplamsal Yazmalar

<!--en:eddc9cf6-->
### İki Kez Yazılan Bir Anahtar

<!--en:a29e2b5a-->
İlk olarak bir anahtar yeniden bağlandığında toplamsal yazmaların nasıl başarısız olduğunu nicelendirelim. Birim $\mathbf{k}$ anahtarı $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$ değerleriyle $R$ kez yazılırsa toplamsal bir bellek bunların ağırlıksız toplamını döndürür:

<!--en:cff7d725-->
buna ek olarak $\sum_i (\mathbf{k}_i^\top \mathbf{k})\mathbf{v}_i$ anahtarlar arası girişim terimi gelir. Skaler bir $a_t \in (0, 1)$ sönümlemesi eski değerleri yenilere göre zayıflatır; ancak aynı yaştaki *tüm* anahtarları ayrım gözetmeksizin söndürür ve yalnızca bir kez yazılmış olguları da yeniden bağlanan anahtarların eski değerleri kadar hızlı silikleştirir (Alıştırma :exref:`ex_dn-decay`).

<!--en:f3e9a211-->
Yeniden bağlamayı anahtarlar arası girişimden yalıtmak için `overwrite_recall`, $\mathbb{R}^{64}$ uzayında karşılıklı birimdik 8 anahtarı sınar; her anahtarı 32 vektörlük birim kod kitabından çekilen değerlerle $R \in \{1, 2, 4, 8\}$ kez yazar ve $\mathbf{S}\mathbf{k}$ çıktısına en yakın kod kitabı komşusunun en son değer olan $\mathbf{v}^{(R)}$ ile ne sıklıkla eşleştiğini ölçer.

<!--en:b915f5a8-->
$\mathbb{R}^{64}$ içindeki birimdik 8 anahtar arasında girişim sıfır olduğunda bile toplamsal geri çağırma doğruluğu $R = 1$ için $1.00$ düzeyinden $R = 2$ için $0.51$ düzeyine (toplanan iki değer arasında yazı-tura atışı) ve $R = 8$ için $0.21$ düzeyine düşer (Alıştırma :exref:`ex_dn-order`).

<!--en:8acc7bc5-->
## Gradyan Adımları Olarak Yazmalar

<!--en:bb340002-->
### Delta Kuralı

<!--en:f57461fa-->
Diğer yönleri olabildiğince az bozarak $\mathbf{k}_t$ anahtarına bağlı değeri değiştirmek için gelen $(\mathbf{k}_t, \mathbf{v}_t)$ çifti üzerinde belleğin karesel tahmin hatasını ölçeriz:

<!--en:1e62642d-->
ve $\beta_t$ adım büyüklüğü (*yazma gücü*) ile $\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t \nabla_{\mathbf{S}} \ell_t(\mathbf{S}_{t-1})$ biçiminde tek bir gradyan inişi adımı atarız:

<!--en:d9cace69-->
Bu bağıntı *delta kuralıdır* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021`: mevcut $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$ tahminini okuyun ve bir kerteli $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$ düzeltmesini ekleyin. Bu gradyan adımının hem eğitim hem de çıkarım sırasında her belirteçte *ileri geçişin içinde* gerçekleştiğine dikkat edin. Birim $\|\mathbf{k}_t\| = 1$ anahtarı için :eqref:`eq_dn-delta` güncellemesinden hemen sonra $\mathbf{k}_t$ anahtarını sorgulamak $\mathbf{S}_t \mathbf{k}_t = (1 - \beta_t)\hat{\mathbf{v}}_t + \beta_t \mathbf{v}_t$ döndürür: bu sonuç $\beta_t = 1$ olduğunda tam bir yer değiştirme, $\beta_t \in (0, 1)$ olduğunda ise dışbükey bir karışımdır. (Buna karşılık toplamsal $\mathbf{v}_t \mathbf{k}_t^\top$ yazması, doyma noktası olmayan doğrusal $\mathbf{v}_t^\top \mathbf{S}\mathbf{k}_t$ hizalaması üzerinde bir gradyan çıkışı adımıdır.)

<!--en:76991b4b-->
### Geçiş Matrisi

<!--en:1fe3a9c3-->
:eqref:`eq_dn-delta` içinden $\mathbf{S}_{t-1}$ çarpanını paranteze almak mevcut belleğe uygulanan matris geçişini açığa çıkarır:

<!--en:32eb5d1a-->
Birim bir $\mathbf{k}_t$ anahtarı için simetrik $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ matrisi, $\mathbf{k}_t$ yönüne dik her alt uzayı sabit bırakır (özdeğer $1$) ve $\mathbf{k}_t$ yönünü $1 - \beta_t$ özdeğeriyle ölçekler (:numref:`fig_dn-geometry`):

<!--en:a57359f2-->
- $\beta_t = 0$: birim dönüşüm (yazma yok);

<!--en:1f04d7b4-->
- $\beta_t \in (0, 1)$: $\mathbf{k}_t$ yönü boyunca kısmi büzülme;

<!--en:fe753b0e-->
- $\beta_t = 1$: $\mathbf{v}_t \mathbf{k}_t^\top$ yazmadan önce $\mathbf{k}_t$ bileşenini tamamen silen $\mathbf{I} - \mathbf{k}_t \mathbf{k}_t^\top$ dik izdüşümü;

<!--en:e62cd025-->
- $\beta_t = 2$: $\mathbf{k}_t$ boyunca işareti tersine çeviren $\mathbf{I} - 2\mathbf{k}_t \mathbf{k}_t^\top$ Householder yansıması (özdeğer $-1$).

<!--en:c79aec36-->
![Birim $\mathbf{k}$ anahtarı ile dik bir yönün gerdiği düzlemde bir $\mathbf{s}$ vektörü üzerine etki eden $\mathbf{I} - \beta\mathbf{k}\mathbf{k}^\top$ geçişi. $\mathbf{k}$ yönündeki bileşen $1 - \beta$ ile çarpılır: $\beta = 0$ için korunur, $\beta = 0.5$ için yarıya iner, $\beta = 1$ için silinir ve $\beta = 2$ için ters çevrilir. Dik bileşen ise değişmez.](../img/mdl-modernrnn-delta-geometry.svg)

<!--en:aec4f32b-->
$1 - \beta_t\|\mathbf{k}_t\|^2$ özdeğerinden iki önemli sonuç çıkar:

<!--en:bcc7b4af-->
1. **Birim normlu anahtarlar kararsızlığı önler:** $\|\mathbf{k}_t\| = 1$ ve $\beta_t \in [0, 2]$ olduğunda geçişin tüm özdeğerleri $[-1, 1]$ aralığında kalır; böylece türdeş bellek durumları hiçbir zaman geometrik olarak patlamaz.

<!--en:cbc20745-->
2. **Negatif özdeğerler mod 2 saymayı (eşlik / parite) mümkün kılar:** $\beta_t \in [0, 1]$ olduğunda tüm geçiş özdeğerleri negatif değildir; bu durum sonlu hassasiyette keyfi dizi uzunlukları boyunca eşlik durumunu izleyemez :cite:`Grazzi.Siems.Franke.ea.2025`. $\beta_t$ aralığını $2$ değerine genişletmek, sayılan her belirteçte saklanan durumu ters yüz eden yansımalara (özdeğer $-1$) izin vererek her uzunlukta tam eşlik hesabı sağlar. :numref:`subsec_dn-state-tracking` eğitilmiş bir katmanın bu çözümü bulup bulmadığını sınar.

<!--en:c0e1690e-->
### Düzeltmenin Maliyeti

<!--en:1d613e91-->
Birimdik anahtarlarda $\beta_t = 1$ seçimi diğer hiçbir anahtara dokunmadan yeniden bağlanan anahtarlardaki eski değerleri siler. Peki $n > d_k$ olduğunda ya da farklı $\mathbf{k}_i$ ve $\mathbf{k}_t$ anahtarlarının sıfırdan farklı $\mathbf{k}_t^\top \mathbf{k}_i$ örtüşmesine sahip olması için anahtarlar rastgele birim vektörler olduğunda ne olur? $\mathbf{k}_t$ yönündeki sonraki her delta adımı $\mathbf{v}_i \mathbf{k}_i^\top$ kaydının $\mathbf{k}_t$ bileşenini izdüşürerek dışarı atar ve $i$. anahtarın saklanan sinyalini adım başına $1 - (\mathbf{k}_t^\top \mathbf{k}_i)^2 \approx 1 - 1/d_k$ oranında küçültür; dolayısıyla sonraki $m$ yazmanın ardından eski bir çiftin sinyalinin yalnızca $(1 - 1/d_k)^m \approx e^{-m/d_k}$ kadarı ayakta kalır.

<!--en:7e6fe857-->
Hedefli silmenin ne zaman yardımcı olduğunu ve ne zaman zarar verdiğini görmek için `delta_rule(beta)` çevrim içi delta yazmalarını gerçekleştirir; `correction_cost` ise $d = 64$ genişliğinde birden çok yazma turu ve anahtar korelasyonu boyunca hem karesel okuma hatasını hem de en yakın komşu geri çağırma oranını ölçer:

<!--en:1441e30b-->
Dört bellek kuralını (`additive`, `delta, β = 1`, `delta, β = 0.5` ve `np.linalg.lstsq` çözücüsünün tüm çiftler üzerinden aynı anda $\sum_{s} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ toplamını en aza indirdiği çevrim dışı `least squares`) üç rejimde karşılaştırıyoruz: (1) her biri 4 kez yazılan birimdik 8 anahtar, (2) bir kez yazılan $n \in \{32, 64, 128, 256\}$ bağımsız rastgele birim anahtar ve (3) bir kez yazılan ilişkili 64 anahtar ($\rho = 0.5$):

<!--en:d27535cd-->
Tablo çevrim içi izdüşümün ödünleşimini açıkça ortaya koyar:

<!--en:9033da41-->
- **Yeniden bağlama (`8 orthonormal keys, 4 writes`):** `delta` hem $\beta = 1$ hem de $\beta = 0.5$ değerlerinde $1.00$ geri çağırma başarısına ulaşırken (karesel hata $0.00$ ve $0.33$), `additive` ve ağırlıksız `least squares` her anahtara bağlı 4 değerin tümünün ortalamasını alarak yalnızca $0.28$ puan alır.

<!--en:359c6209-->
- **İlişkili anahtarlar (`64 keys, ρ = 0.5`):** Her anahtar ortak bir yön paylaştığından `additive` her değeri bu paylaşılan bileşenin üzerine yığar (karesel hata $5.82$, geri çağırma $0.54$); buna karşılık `delta` yazmadan önce paylaşılan yön boyunca tahmini çıkarır ($\beta = 1$ için geri çağırma $0.77$ ve $\beta = 0.5$ için $0.89$).

<!--en:ed75b2fa-->
- **Kalabalık bağımsız anahtarlar (`128 keys`, `256 keys`):** Burada `delta, β = 1`, `additive` kuralına göre daha düşük karesel hataya ($n = 128$ için $1.06$ ve $1.99$), fakat *daha düşük* en yakın komşu geri çağırma oranına ($0.53$ ve $0.96$) sahiptir. Neden? Çünkü eski okumaları $\mathbf{0}$ vektörüne doğru küçültmek karesel hatalarını $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ sınırına çekerken erken çiftlerin sinyalini sonrakilere kıyasla aşındırır. Daha yumuşak bir $\beta = 0.5$ adımı kullanmak hem daha düşük karesel hatayı ($0.67$) hem de çok daha yüksek geri çağırma oranını ($0.82$) geri kazandırır; bu da ağın yeniden bağlanan bir anahtarın üzerine yazmak için $\beta_t \approx 1$ ve olguları biriktirirken daha küçük $\beta_t$ kullanabilmesi adına $\beta_t$ katsayısını girdiye bağlı bir geçit yapmayı motive eder.

<!--en:e86329ae-->
## Gated DeltaNet

<!--en:8fbf6ef5-->
### Sönümleme ve Düzeltme

<!--en:dfe58852-->
Delta kuralı $\mathbf{S}_{t-1}$ matrisini yalnızca mevcut $\mathbf{k}_t$ anahtarı doğrultusunda değiştirdiğinden, yakın zamandaki anahtarlara dik yönler kendiliğinden hiçbir zaman sönümlenmez. *Gated DeltaNet* :cite:`Yang.Kautz.Hatamizadeh.2024`, küresel unutma için girdiye bağlı skaler bir $a_t \in (0, 1)$ sönümlemesini, hedefli anahtar üzerine yazma için delta kuralının bir kerteli yönlü güncellemesiyle birleştirir:

<!--en:5e0c0ee7-->
İki geçit farklı görevler üstlenir ve ortak ayarları katmana yeni bir çifti işlemek için üç yol sunar (:numref:`fig_dn-gate-modes`). Sıfıra yakın bir $a_t$ değerinde katman sakladığı her şeyi temizler ve yalnızca yeni çifti tutar; konu değişiminde doğru tepki budur. $a_t \approx 1$ ve $\beta_t = 1$ olduğunda, yukarıdaki yeniden bağlama testinde olduğu gibi mevcut anahtar altındaki değeri değiştirir ve dik anahtarlara dokunmaz. $a_t \approx 1$ ve küçük bir $\beta_t$ değerinde ise okumayı yeni değere doğru yalnızca kısmen kaydırır; böylece benzer anahtarlar altındaki birkaç yazma işleminde sonuncunun kazanması yerine bunların ortalaması alınır.

<!--en:ea903058-->
![Geçitlerinin üç ayarı altında $2 \times 2$ boyutlu bir bellek üzerinde Gated DeltaNet'in bir adımı. Oklar, adımdan önceki kesikli ve sonraki düz çizgiler olmak üzere mavi renkli mevcut $\mathbf{k}_t$ anahtarı ile mor renkli dik bir anahtar boyunca yapılan okumaları gösterir. Sıfıra yakın bir $a_t$ sönümlemesi belleği temizler ve yalnızca yeni çift kalır. $a_t \approx 1$ iken, $\beta_t = 1$ yazma gücü $\mathbf{k}_t$ altındaki değeri $\mathbf{v}_t$ ile değiştirip diğer anahtarı olduğu gibi bırakırken, küçük bir $\beta_t$ değeri okumayı $\mathbf{v}_t$ yönünde yalnızca kısmen kaydırır.](../img/mdl-modernrnn-gated-delta-modes.svg)

<!--en:5dbd7fcc-->
### Parçalı Hesaplama

<!--en:1e26dab2-->
$a_t(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$ geçişi bir skaler değil $d_k \times d_k$ boyutlu bir matris olduğundan, belirteç düzeyinde saf bir tarama $O(T d_k^3)$ maliyetle $d_k \times d_k$ boyutlu matrisleri çarpacaktır. :citet:`Yang.Wang.Zhang.ea.2024`, *WY gösterimini* kullanarak :eqref:`eq_dn-gated` ile verilen ifadeyi $m$ boyutlu parçalar halinde nasıl hesaplayacağımızı gösterdi. :eqref:`eq_dn-gated` bağıntısını, *etkin düzeltilmiş değer* $\mathbf{u}_t = \beta_t(\mathbf{v}_t - a_t \mathbf{S}_{t-1}\mathbf{k}_t)$ olmak üzere $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$ biçiminde toplamsal sönümlü bir güncelleme olarak yeniden yazalım. Başlangıç durumu $\mathbf{S}_0$ olan $m$ uzunluğundaki bir parçanın içinde, $a_t \mathbf{S}_{t-1}\mathbf{k}_t = \gamma_t \mathbf{S}_0 \mathbf{k}_t + \sum_{s < t} L_{ts}(\mathbf{k}_s^\top \mathbf{k}_t)\mathbf{u}_s$ açılımını yapmak ($L_{ts} = \prod_{r=s+1}^t a_r$ ve $\gamma_t = \prod_{r=1}^t a_r$ olmak üzere), parçanın düzeltilmiş $\mathbf{u}_1, \ldots, \mathbf{u}_m$ değerleri için kesin alt üçgensel $m \times m$ boyutlu bir doğrusal sistem verir:

<!--en:03c87c24-->
Sağ taraf $\mathbf{S}_0$ cinsinden afin olduğundan, `delta_rule_writes` fonksiyonu birim alt üçgensel $m \times m$ boyutlu $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ sistemini tüm parçalar ve başlar boyunca paralel olarak iki sağ taraf, yani $\mathbf{W} = \mathbf{M}^{-1}(\boldsymbol{\beta} \odot \mathbf{V})$ ve $\mathbf{Z} = \mathbf{M}^{-1}((\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K})$ için çözer; böylece $\mathbf{S}_0$ bilindiğinde $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ elde edilir.

<!--en:38c5a861-->
$\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ ifadesini parça sonu durumu $\mathbf{S}_m = \gamma_m \mathbf{S}_0 + \mathbf{U}^\top \mathbf{D}\mathbf{K}$ içine ($\mathbf{D}$, parça sonuna kadarki sönümlemelerin köşegen matrisidir) yerine koymak, parça geçişini $T / m$ parça boyunca bir afin matris yinelemesi olarak ifade eder:

<!--en:82ede4ce-->
$(\mathbf{A}, \mathbf{W}^\top \mathbf{D}\mathbf{K})$ ikilisini $T / m$ parça boyunca taramak yalnızca $(T/m) d_k^3$ işlem gerektirir ($m \approx d_k$ olduğunda parça içi $O(T d_k^2)$ matris çarpımlarıyla eşleşir); ardından $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ ve tüm $\mathbf{Y}$ çıktıları tek bir yığınlanmış matris çarpımıyla elde edilir.

<!--en:90e5770f-->
`chunked_delta_rule` fonksiyonunu doğrulamak için önce belirteç belirteç ilerleyen ardışık referans `delta_rule_recurrent` fonksiyonunu gerçekleştiriyoruz:

<!--en:1e07fc2a-->
Şimdi $m \in \{16, 64\}$ parça boyutlarında `chunked_delta_rule` fonksiyonunu, birim normalleştirilmiş anahtarlara sahip $T = 256$ uzunluğundaki rastgele bir dizi üzerinde `delta_rule_recurrent` ile karşılaştırıyoruz:

<!--en:1a831ded-->
Parçalı algoritma, belirteç düzeyindeki yinelemeyle $\sim 10^{-7}$ bağıl hataya kadar örtüşür.

<!--en:2cdc020d-->
### Katman

<!--en:f9495a07-->
`GatedDeltaNet` sınıfı, `d2l.GatedLinearAttention` (:numref:`sec_matrix-state`) alt sınıfı olarak tanımlanır; yalnızca yazma gücü izdüşümü `W_beta` katmanını (baş başına $\beta_{t,h} = \sigma(\mathbf{w}_{\beta,h}^\top \mathbf{x}_t + b_{\beta,h}) \in (0, 1)$) ekler ve `chunked_delta_rule` fonksiyonunu çağırmak üzere `memory` metodunu geçersiz kılar. Diğer her bileşen (4 genişlikli nedensel evrişim, $\ell_2$-normalleştirilmiş sorgular ve anahtarlar, baş başına skaler sönümleme, RMS baş normalleştirmesi ve SiLU çıktı geçidi) bire bir aynıdır.

<!--en:08491a83-->
### Yeniden Bağlama

<!--en:b55ef495-->
Eğitilmiş bir `GatedDeltaNet` katmanı, `GatedLinearAttention` katmanının zorlandığı yeniden bağlanan anahtarların üzerine yazabilir mi? Tek bloklu bir `SeqLM` modelini ($d = 64$, boyutu 16 olan 4 baş, başlangıç sönümleme zaman ölçekleri $[256, 2048]$), 128 içinden seçilen 16 anahtar ve 16 içinden seçilen değerlerle `d2l.associative_recall` üzerinde sınıyoruz; burada 16 anahtardan 8'i ilk bağlanmalarından yalnızca 2 yazma sonra yeni bir değere yeniden bağlanır (`num_rebound=8, gap=2`). Aralığı kısa tutmak iki bağlamanın neredeyse aynı yaşta olmasını sağlar; böylece yaşa dayalı küresel sönümleme, yalnızca bir kez yazılan anahtarları da unutmadan yeni değeri eski değerden kolayca ayıramaz. (Tek bir blok kullanıyoruz, çünkü iki bloklu toplamsal bir model derinlik boyunca bir delta adımını yaklaşık olarak taklit edebilir; bkz. Alıştırma :exref:`ex_dn-rebinding`.)

<!--en:5a3d9dae-->
Yeniden bağlanan anahtarlardaki (`rebound`) doğruluğu yalnızca bir kez yazılan anahtarlardan (`~rebound`) ayırmak için `recall_by_kind` kullanarak, 16 çiftlik yeniden bağlama görevi üzerinde `GatedLinearAttention` ve `GatedDeltaNet` modellerinin her birini ikişer rastgele tohumla eğitiyoruz:

<!--en:f35b0ad3-->
260 parametreli `W_beta` izdüşümünü eklemek, yeniden bağlanan anahtarlardaki geri çağırma oranını yaklaşık $0.9$ düzeyinden (`gated linear attention`) $0.96$ veya üzerine (`Gated DeltaNet`) çıkararak yeniden bağlanan anahtarları yalnızca bir kez yazılan anahtarların yaklaşık $2$ yüzde puanı yakınına getirir.

<!--en:7df486a6-->
### Durum İzleme

<!--en:74e16226-->
Şimdiye kadarki her deney bir bellekten bir şeyi saklamasını ve daha sonra geri döndürmesini istedi. Farklı bir gereksinim ise her belirtecin değiştirebileceği bir durumu *izlemektir*: bir dizi yer değiştirmeden sonra topun hangi bardağın altında saklandığı, bir tırnağın açık olup olmadığı veya en basit durumda şimdiye kadar okunan birlerin sayısının tek mi yoksa çift mi olduğu. *Eşlik* (parity) tek bitlik bir durum gerektirir. Bir 1 değeri onu ters çevirir, bir 0 değeri ise olduğu gibi bırakır. Hiçbir şeyin uzun süre saklanması gerekmez ama hiçbir şey atlanamaz da; çünkü kaçırılan tek bir bit sonraki tüm yanıtları yanlış yapar.

<!--en:5c22d934-->
Bir GRU bu görevi bir programın çözeceği gibi çözer. Geçitleri bir önceki $\mathbf{h}_{t-1}$ durumunu görür; dolayısıyla tek bir adım "girdi 1 ise ters çevir" işlemini hesaplayabilir. Bu bölümdeki doğrusal yinelemeler paralel eğitim uğruna bundan vazgeçti: sönümlemeleri ve yazmaları yalnızca girdiye bağlıdır (:numref:`sec_linear-recurrence`). Saklanan bir biti ters çevirmek için böyle bir yinelemenin durumunun bir koordinatını negatif bir sayıyla çarpması gerekir; oysa bir minGRU modelinin $\mathbf{z}_t \in (0, 1)$ sönümlemesi bir koordinatı küçültebilir ama işaretini asla değiştiremez. Yazma gücü bir sigmoid olduğu sürece delta kuralı da aynı kısıtlama altındadır; çünkü bu durumda :eqref:`eq_dn-transition` ile verilen geçiş anahtar boyunca $1 - \beta_t \in (0, 1)$ özdeğerine sahiptir. $\beta_t \in (0, 2)$ olduğunda özdeğer $-1$ değerine ulaşabilir. Her 1 geldiğinde sabit bir $\mathbf{k}$ anahtarı altına $\beta_t = 2$ ile bir $\mathbf{v}$ değeri yazan ve 0 geldiğinde hiçbir şey yazmayan bir katman, her 1 adımında okumasını $\mathbf{S}_t\mathbf{k} = 2\mathbf{v} - \mathbf{S}_{t-1}\mathbf{k}$ biçiminde değiştirir. Boş bir bellekten başlandığında okuma $2\mathbf{v}$ ile $\mathbf{0}$ arasında gidip gelir; bu da eşliktir.

<!--en:1841b126-->
Öyleyse böyle bir yapı mevcuttur; peki eğitim bunu bulabilir mi? İki bloklu ve 64 genişlikli bir `d2l.SeqLM` modelini (:citet:`Grazzi.Siems.Franke.ea.2025` çalışmasının bu görevde kullandığı derinlik), rastgele 64 bitlik diziler üzerinde her adımda o ana kadarki bitlerin eşliğini çıktı olarak verecek şekilde eğitiyoruz. Ardından modeli 256 bitlik diziler üzerinde sınıyoruz; bu da kuralı öğrenmiş bir modeli yalnızca eğitildiği uzunluklara uyum sağlamış bir modelden ayırır. Dört karıştırıcı yarışır: bir GRU, bir minGRU, `GatedDeltaNet` ve yazma gücünün sigmoid çıktısını iki katına çıkaran, bunun dışında aynı katman olan `GatedDeltaNetReflect`. Yukarıdaki argüman doğruysa, GRU ve $\beta_t \in (0, 2)$ aralığına sahip katman eğitim uzunluğunun ötesindekiler de dahil olmak üzere her konumda doğru olmalı; buna karşılık minGRU ve sigmoid delta kuralı başarısız olmalı ve diziler eğitildikleri uzunluğu aştığında $0.5$ olan şans düzeyine düşmelidir.

<!--en:504dc123-->
Her karıştırıcıyı iki kez eğitiyor ve eğitimde görülen uzunluklar olan 1–64 konumlarındaki doğruluğu ve 65–256 konumlarındaki doğruluğu raporluyoruz:

<!--en:89905f1c-->
GRU her iki çalıştırmada da hem eğitim uzunluklarında hem de bunların ötesinde her konumda doğrudur. minGRU ve sigmoid delta kuralı ise değildir. İlk 64 konumda şans düzeyinin üzerinde kalırlar (minGRU $0.5$ değerinin biraz üzerinde, Gated DeltaNet ise yaklaşık $0.75$ ile $0.8$ arasında), ancak ikisi de kuralı öğrenemez: 64. konumun ötesinde her ikisi de yazı tura atmaya eşdeğer olan $0.50$ düzeyinde yanıt verir. Yazma gücünü iki katına çıkarmak bunu değiştirir. `GatedDeltaNetReflect` eğitim uzunluklarında $1.00$ doğruluğa ulaşır ve bu doğruluğu 256 bite kadar korur. Bu şanslı bir çift çalıştırma değil, tipik sonuçtur: yaklaşık elli ek çalıştırmanın biri hariç tümü bu şekilde genelleme yaptı, istisna olan çalıştırma bile 64. konumun ötesinde yaklaşık $0.9$ puan aldı. Öyleyse engel doğrusallık değildir. Doğrusal yinelemelerin vazgeçtiği şey duruma bağlı bir güncellemedir ve bir matris belleğin yine de bir durumu izleyip izleyemeyeceğini geçişinin özdeğer aralığı belirler. minGRU modelinin ne negatif bir özdeğeri ne de durumunu gören bir geçidi vardır. İkinci bir blok eksik işareti sağlayamaz ve model başarısız olur.

<!--en:c4603589-->
Yine de yansıma hassastır. İki katına çıkarılmış bir sigmoid yalnızca $\beta_t = 2$ değerine yaklaşır; bu nedenle her ters çevirme saklanan biti biraz küçültür ve 2 değerinin gerisinde kalan bir çalıştırma uzun dizilerde doğruluk kaybeder (Alıştırma :exref:`ex_dn-parity`). Birkaç bardağı yer değiştirmeleri boyunca takip etmek gibi daha zor durum izleme görevleri, belirteç başına birden fazla yansıma gerektirir.

<!--en:31afd808-->
## Regresyon Olarak Bellek

<!--en:e4d09b7e-->
Bir adım geri çekilip baktığımızda, bu bölümdeki her matris belleğin yanı sıra softmax dikkat mekanizması da bir dizi okunurken $\mathbf{K}_t \in \mathbb{R}^{t \times d_k}$ anahtarlarından $\mathbf{V}_t \in \mathbb{R}^{t \times d_v}$ değerlerine anlık olarak bir regresyon tahmin edicisi uydurmak biçiminde anlaşılabilir :cite:`Wang.Shi.Fox.2025`. $\sum_{s \le t} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ toplamının tam doğrusal en küçük kareler minimize edicisi şöyledir:

<!--en:4251c516-->
burada $t < d_k$ olduğunda $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$ yerine sözde ters (pseudoinverse) kullanılır. :eqref:`eq_dn-least-squares` ifadesinin iki çarpanına bakalım (:numref:`tab_dn-regression`):

<!--en:7943d2dd-->
- **Doğrusal dikkat**, yalnızca ilk çarpanı, yani normalleştirilmemiş $\mathbf{V}_t^\top \mathbf{K}_t = \sum_{s \le t} \mathbf{v}_s \mathbf{k}_s^\top$ çapraz momentini tutar ve örtüşen anahtarların ilintisini gideren $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$ Gram tersini atlar.

<!--en:af53bcef-->
- **Delta kuralı**, :eqref:`eq_dn-least-squares` çözümüne doğru belirteç başına bir çevrim içi stokastik gradyan adımı atarken, **Gated DeltaNet** her adımdan önce ağırlık sönümü ($a_t < 1$) ekler. Açık gradyan adımını $\arg\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ yakınsal örtük adımıyla değiştirmek, Longhorn :cite:`Liu.Wang.Wu.ea.2024` modelinin normalleştirilmiş $\beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$ adım büyüklüğünü verir (Alıştırma :exref:`ex_dn-implicit`); $(\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$ matrisini açıkça taşımak ise özyinelemeli en küçük kareleri verir (Alıştırma :exref:`ex_dn-rls`).

<!--en:83f55fe6-->
- **Softmax dikkat**, saklanan tüm çiftler üzerinde sorgu anında *parametrik olmayan* Nadaraya–Watson çekirdek regresyonu (:numref:`sec_attention-pooling`) uygular ve $O(t)$ boyutlu bir KV önbelleği pahasına parametrik sıkıştırmadan kaçınır.

<!--en:ab92c337-->
Tam uyum her seferinde tek bir çift işlenerek de güncel tutulabilir. Her çift $\mathbf{K}_t^\top \mathbf{K}_t$ matrisini bir kerteli $\mathbf{k}_t\mathbf{k}_t^\top$ terimi kadar değiştirir; böylece Sherman–Morrison formülü (:numref:`subsec_mdl-block-matrices`) yeni bir matris tersi almaya gerek kalmadan tersi günceller. Bu, özyinelemeli en küçük kareler yöntemidir ve belleğin yanında $d_k \times d_k$ boyutlu ikinci bir durum taşır (Alıştırma :exref:`ex_dn-rls`).

<!--en:c87f7ae0-->
:Şimdiye kadar okunan çiftler üzerinde regresyon olarak bellekler.

<!--en:99d76f8d-->
| Bellek | Neye uyum sağlar | Nasıl | Durum |

<!--en:e898c6e8-->
| Softmax dikkat | tüm değerlerin çekirdek ağırlıklı ortalaması | sorgu anında | tüm çiftler |

<!--en:496a3722-->
| Doğrusal dikkat | $\mathbf{V}^\top\mathbf{K}$, anahtar düzeltmesiz en küçük kareler | çift başına bir toplama | $d_v \times d_k$ |

<!--en:bb77d212-->
| Geçitli doğrusal dikkat | aynısı, yakın tarihli çiftlere ağırlık verilmiş | çift başına bir toplama | $d_v \times d_k$ |

<!--en:1e980258-->
| Delta kuralı | yaklaşık olarak en küçük kareler | çift başına bir gradyan adımı | $d_v \times d_k$ |

<!--en:c5cb210f-->
| Gated DeltaNet | yaklaşık olarak ağırlık sönümlü en küçük kareler | çift başına bir gradyan adımı | $d_v \times d_k$ |

<!--en:de31b8ab-->
Tüm bu mimarilerde öğrenme iki zaman ölçeğinde işler: $\mathbf{S}_t$ durumunun *hızlı ağırlıkları* ileri geçiş sırasında mevcut bağlamın anahtar–değer ilişkilerine uyum sağlarken, ağın *yavaş ağırlıkları* ($\mathbf{W}_{qkv}, \mathbf{W}_a, \mathbf{W}_\beta, \ldots$) bu çevrim içi uyumu etkili kılacak anahtarlar, değerler, sorgular ve adım büyüklükleri üretmek üzere diziler boyunca geriye yayılımla eğitilir. Bununla birlikte en uygun yazma kuralıyla bile $d_v \times d_k$ boyutlu bir matrisin kertesi ve bit kapasitesi sonludur; :numref:`sec_hybrids` bu kesin sınırı ölçer ve küçük bir oranda tam dikkat katmanını araya serpiştirmenin bu sınırı nasıl kaldırdığını gösterir.

<!--en:30ac03ff-->
## Özet

<!--en:644547ce-->
Toplamsal matris bellekler aynı anahtara yapılan her yazmayı üst üste bindirdiğinden, yeniden bağlanan bir anahtarı sorgulamak eski ve yeni değerlerinin toplamını döndürür. Delta kuralı yazmadan önce mevcut $\mathbf{S}_{t-1}\mathbf{k}_t$ tahminini okur ve yalnızca $\beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ hata düzeltmesini ekler; bu, $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ üzerinde geçişi $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ olan ve belleği seçici biçimde $\mathbf{k}_t$ doğrultusunda daraltan tek bir çevrim içi gradyan inişi adımıdır. Anahtarlar yeniden bağlandığında veya ilintili olduğunda hedefli silme toplamsal yazmaları geride bıraksa da, çok sayıda rastgele anahtar örtüştüğünde saldırgan silme ($\beta_t = 1$) daha önceki sinyalleri aşındırabilir. `GatedDeltaNet`, girdiye bağlı bir $\beta_t$ yazma gücünü skaler bir $a_t$ baş sönümlemesiyle eşleştirir ve alt üçgensel bir çözüm (`delta_rule_writes`) ile parça düzeyinde bir tarama (`chunked_delta_rule`) aracılığıyla yinelemeyi paralel parçalar halinde hesaplayarak ilişkisel geri çağırmada yeniden bağlanan anahtarları güvenilir biçimde kurtarır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:abdd1c3b-->
1. **Sıra önemli değildir.** Bir dizi yazma işleminden sonraki toplamsal belleğin yazmaların sırasına bağlı olmadığını gösterin. Buradan, ne kadar zekice olursa olsun hiçbir okuma kuralının yalnızca toplamsal bir bellekten tek bir anahtar altına yazılmış $R$ değerin en sonuncusunu kurtaramayacağı sonucuna varın ve $R$ değer birbirinden farklı olduğunda en iyi kuralın ulaştığı geri çağırma oranını hesaplayın. Kod kitabı 32 değerden 1024 değere büyüdüğünde sekiz yazmadan sonra ölçülen geri çağırma oranı nasıl değişir ve neden?
   :exlabel:`ex_dn-order`

<!--en:00fc44cb-->
1. [code] **Düzeltme yerine sönümleme.** `overwrite_recall` içindeki toplamsal yazmaya sabit bir sönümleme verin: $\mathbf{S} \leftarrow a\mathbf{S} +
   \mathbf{v}\mathbf{k}^\top$.
    1. $R = 2, 4, 8$ için en son değerin en az %95 oranında geri çağrıldığı en büyük $a$ sönümlemesini bulun. Yanıt neden aynı anahtarın iki yazması arasında kaç yazma bulunduğuna bağlıdır ve bu testte daha küçük bir sönümleme neden hiçbir zaman zarar vermez?
    1. Şimdi ortonormal anahtarları 64 genişlikte 16 rastgele birim anahtarla değiştirin. Bunlardan 8'inin üzerine önceki gibi $R$ kez yeniden yazın, diğer 8'ini başta bir kez yazın ve sonda her iki anahtar türünün geri çağırma oranını ölçün. Hangi yazma kuralı her iki anahtar türüne de hizmet eder?
   :exlabel:`ex_dn-decay`

<!--en:e3c84f91-->
1. **Örtük adım.** $\tfrac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 +
   \tfrac{\beta}{2}\|\mathbf{S}\mathbf{k} - \mathbf{v}\|^2$ ifadesini en aza indiren matrisin $\mathbf{S}_{t-1} - \frac{\beta}{1 + \beta\|\mathbf{k}\|^2}
   (\mathbf{S}_{t-1}\mathbf{k} - \mathbf{v})\mathbf{k}^\top$ olduğunu gösterin. (İpucu: gradyanı sıfıra eşitleyin ve önce $\mathbf{S}\mathbf{k}$ değerini bulmak için sonucu $\mathbf{k}$ ile çarpın.) Geçişinin özdeğerlerini verin ve adımın yeni çifti yalnızca $\beta \to \infty$ limitinde tam olarak geri çağırdığını gösterin.
   :exlabel:`ex_dn-implicit`

<!--en:8eea3d19-->
1. [code] **Özyinelemeli en küçük kareler.** $\lambda \to 0$ iken :eqref:`eq_dn-least-squares` çözümüne yaklaşan düzenlileştirilmiş bir en küçük kareler uyumu, bellek ayrıca $\mathbf{P}_t =
   (\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$ matrisini de tutarsa her seferinde bir çift işlenerek güncellenebilir.
    1. Bir yeni çiftten sonra $\mathbf{P}_t$ ve $\mathbf{S}_t$ güncellemelerini türetmek için :numref:`subsec_mdl-block-matrices` içindeki Sherman–Morrison formülünü kullanın ve $\mathbf{S}_t$ güncellemesinin $\mathbf{k}_t$ yerine $\mathbf{P}_t\mathbf{k}_t$ boyunca yazan bir delta kuralı olduğunu gösterin. Delta kuralındaki $d_v d_k$ sayısına karşılık durum artık kaç sayı tutar?
    1. Bunu gerçekleştirin ve üzerine yazma testinde delta kuralıyla karşılaştırın. Tüm çiftlere en iyi uyumu sağlayan özyinelemeli en küçük kareler en son değeri neden zayıf geri çağırır? Bunu ne düzeltir?
   :exlabel:`ex_dn-rls`

<!--en:78302446-->
1. [code] **Eşlik.** ● `GatedDeltaNet` modelinin yazma gücü bir sigmoiddir; dolayısıyla geçişinin anahtar boyunca özdeğeri olan $1 - \beta_t$, $(0, 1)$ aralığında yer alır. $\sigma(\cdot)$ yerine $2\sigma(\cdot)$ kullanıldığında ise $(-1, 1)$ aralığında yer alır.
    1. Bu durumda bile eğitilmiş bir katman $\beta_t = 2$ değerine yalnızca yaklaşabilir. :numref:`subsec_dn-state-tracking` içindeki eşlik yapısında sayılan her belirteçte $\beta = 2 - \epsilon$ yazın ve sayılan $n$ belirteçten sonra okumanın $\big(1 - (\epsilon - 1)^n\big)\mathbf{v}$ olduğunu gösterin. Tek ve çift sayımdan sonraki okumalar arasındaki fark ne kadar hızlı küçülür? $\epsilon = 0.01$ için sayılan kaç belirteçten sonra bu fark $\|\mathbf{v}\|$ büyüklüğünün %1'inin altına düşer ve sonlu hassasiyetli bir okuma için bu ne anlama gelir?
    1. :numref:`subsec_dn-state-tracking` modellerini eğitim uzunluğunun dört katında sınamıştı. `Gated DeltaNet, 2σ` modelini yeniden eğitin ve 1024 ile 4096 bitlik diziler üzerinde sınayın. Doğruluk hangi uzunlukta düşmeye başlar ve bu uzunluk ilk kısımdaki yanıtınızla tutarlı mıdır?
   :exlabel:`ex_dn-parity`

<!--en:23506d47-->
1. [code] **Yeniden bağlamaya giden diğer yollar.** Yeniden bağlama deneyi, bir değeri yalnızca yazma kuralının düzeltebilmesi için üç seçimi sabitlemişti. Bunları teker teker gevşetin ve her sonucu açıklayın.
    1. Geçitli doğrusal dikkatin sönümlemesini, her $a_t = 1$ olacak biçimde aynı şekilli sıfırlar döndürmesi için ($\log a_t$ döndüren) `decays` metodunu geçersiz kılarak kapatın ve yeniden eğitin. Üzerine yeniden yazılan anahtarlardaki ve bir kez yazılan anahtarlardaki geri çağırma oranı nasıl değişir?
    1. Sönümlemeyi geri yükleyin ve her yeniden yazmanın daha sonraki herhangi bir konumda gelmesine izin verin (`task` içinde `gap=None`). İki katman arasındaki fark daralır mı? İki değerin yaşlarıyla açıklayın.
    1. Her iki katmanı bir yerine iki blokla eğitin. İki toplamsal katman birlikte bir değeri nasıl düzeltebilir?
   :exlabel:`ex_dn-rebinding`

<!--en:e74aae10-->
[Tartışmalar](https://d2l.discourse.group/t/36784)

<!--en:6f6e76f7-->
Delta kuralı ve Gated DeltaNet<br>**yazmadan önce oku hata düzeltmesi · Householder izdüşüm geometrisi · parçalı WY üçgensel çözümü · çevrim içi regresyon olarak bellek**

<!--en:149202ac-->
::: {.slide title="Toplamsal Matris Bellekleri Yeniden Bağlanan Anahtarlarda Neden Başarısız Olur?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:6ba14efa-->
Programlar ve anlatılar durumu sürekli günceller (`rate = 0.05` $\to$ `rate = 0.07` veya Paris'ten Roma'ya seyahat eden bir karakter). Birim bir $\mathbf{k}$ anahtarı $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$ değerleriyle $R$ kez yazıldığında toplamsal bir bellek bunların ağırlıksız üst üste binimini döndürür:

<!--en:cb551021-->
$\mathbb{R}^{64}$ içinde karşılıklı birimdik $8$ anahtarın (anahtarlar arası girişim sıfır) her birinin $R \in \{1, 2, 4, 8\}$ kez yazılmasını sınadığımızda:

<!--en:aa850fde-->
Anahtar sayısından $8\times$ daha fazla boyut varken bile en son değerin toplamsal geri çağırması $R = 2$ için yazı-tura düzeyine ($0.51$) ve $R = 8$ için $0.21$ düzeyine çöker. Küresel $a_t < 1$ sönümlemesi eski değerleri ancak *tüm* anahtarları ayrım gözetmeksizin yaşlandırarak silikleştirir.

<!--en:046c7199-->
::: {.slide title="Delta Kuralı: Geri Çağırma Kaybı Üzerinde Tek Bir Çevrim İçi Gradyan Adımı"}

<!--en:f42cfda6-->
[Yazmadan Önce Oku]{.kicker}

<!--en:6c14dae3-->
- **Yazmadan önce okuma:** Önce $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$ tahminini okur, ardından ölçeklenmiş $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$ hata artığını yazar.

<!--en:6002e646-->
- **$\beta_t = 1$ değerinde tam yer değiştirme:** $\|\mathbf{k}_t\| = 1$ için tek adımda $\mathbf{S}_t \mathbf{k}_t = \mathbf{v}_t$ elde edilir.

<!--en:e1d289da-->
::: {.slide title="Delta Geçiş Matrisinin İzdüşüm Geometrisi"}

<!--en:7e4ea30e-->
[Yönlü Silme]{.kicker}

<!--en:30cb410d-->
Delta güncellemesinden $\mathbf{S}_{t-1}$ çarpanını paranteze almak sağdan çarpılan durum geçiş matrisini ortaya çıkarır:

<!--en:12dd69bc-->
Birim $\|\mathbf{k}_t\| = 1$ anahtarı için $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ matrisi, $(d_k - 1)$ boyutlu $\mathbf{k}_t^\perp$ alt uzayında **$1$** özdeğerine ve $\mathbf{k}_t$ boyunca **$1 - \beta_t$** özdeğerine sahiptir:

<!--en:1e237e32-->
- **$\beta_t = 0$:** Birim matris $\mathbf{I}$ (belleğe dokunulmaz).

<!--en:c73bdf92-->
- **$\beta_t \in (0, 1)$:** $\mathbf{k}_t$ boyunca kısmi büzülme.

<!--en:c91fd284-->
- **$\beta_t = 1$:** Dik izdüşüm $\mathbf{I} - \mathbf{k}_t\mathbf{k}_t^\top$ ($\mathbf{v}_t \mathbf{k}_t^\top$ yazmadan önce $\mathbf{k}_t$ bileşenini tamamen siler).

<!--en:37a8eb53-->
- **$\beta_t = 2$:** Householder yansıması $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$ (özdeğer $-1$, $\mathbf{k}_t$ boyunca işareti ters çevirir).

<!--en:c8f2b5b0-->
::: {.slide title="Birim Anahtar Kararlılığı ve Householder Eşlik Yansımaları"}

<!--en:add1fec0-->
[Spektral Özellikler]{.kicker}

<!--en:560229c2-->
- **Zorunlu anahtar $\ell_2$-normalleştirmesi:** $\mathbf{k}_t$ boyunca $\lambda_{\mathbf{k}} = 1 - \beta_t\|\mathbf{k}_t\|^2$ özdeğeri, $\beta_t \in [0, 2]$ için yalnızca $\|\mathbf{k}_t\| = 1$ olduğunda $[-1, 1]$ aralığında kalır.

<!--en:c175820e-->
- **Negatif özdeğerler eşlik sayımını açar:** Pozitif $a_t > 0$ sönümlemeleri mod $2$ sayamaz; $\beta_t = 2$ değerinde Householder yansıması ($\lambda_{\mathbf{k}} = -1$) okumayı $\mathbf{0} \leftrightarrow 2\mathbf{v}$ arasında değiştirir.

<!--en:37abad06-->
::: {.slide title="Düzeltmenin Gizli Maliyeti: Sinyal Aşınması"}

<!--en:c035ecef-->
[Kalabalık Rastgele Anahtarlar]{.kicker}

<!--en:047642b0-->
- **Yan büzülme etkisi:** Sonraki her rastgele birim $\mathbf{k}_s$ anahtarı $\mathbf{k}_i$ ile $1/d_k$ beklenen karesel örtüşmeye sahiptir ve $\mathbf{v}_i$ sinyalini adım başına $1 - 1/d_k$ oranında küçültür.

<!--en:3068966a-->
- **Kalabalık sönümleme:** $\beta = 1$ ile $m = 2d_k$ rastgele yazmadan sonra erken sinyaller $e^{-2} \approx 13.5\%$ düzeyine kadar aşınır.

<!--en:d926a87d-->
::: {.slide title="Üç Rejim Boyunca Dört Yazma Kuralının Kıyaslanması" layout="code"}

<!--en:b8ef1134-->
[Toplamsal, Delta ve En Küçük Kareler]{.kicker}

<!--en:c4fb8137-->
$d = 64$ genişliğinde `additive`, `delta, β = 1`, `delta, β = 0.5` ve çevrim dışı `least squares` ($\mathbf{S}^\star = \mathbf{V}^\top \mathbf{K}(\mathbf{K}^\top \mathbf{K})^+$, tüm çiftleri aynı anda uydurur) kurallarının karşılaştırılması:

<!--en:f14e0e5a-->
::: {.slide title="Hedefli Silme Ne Zaman İşe Yarar ve βt Neden Öğrenilmelidir?"}

<!--en:2cc16424-->
[Yazma Kuralı Tablosunu Yorumlama]{.kicker}

<!--en:ab32d595-->
Kıyaslama, girdiye bağlı bir $\beta_t \in (0, 1)$ geçidinin öğrenilmesini motive eden üç ayrı rejimi ortaya koyar:

<!--en:ff529376-->
1. **Anahtar yeniden bağlama (`8 orthonormal keys, 4 writes`):** `delta` ($\beta = 1$ veya $0.5$) en son değerde **$1.00$ geri çağırma** başarısına ulaşırken, `additive` ve ağırlıksız `least squares` her anahtara bağlı $4$ değerin tümünün ortalamasını alır ($0.28$).

<!--en:de46967a-->
2. **İlişkili anahtarlar (`64 keys, ρ = 0.5`):** `additive` her değeri paylaşılan anahtar yönüne yığarken (hata $5.82$, geri çağırma $0.54$), `delta` yazmadan önce paylaşılan yön tahminini çıkarır ($\beta = 0.5$ için geri çağırma **$0.89$**).

<!--en:ba406d64-->
3. **Kalabalık bağımsız anahtarlar (`128 keys`, `256 keys`):** $n = 128$ değerinde `delta, β = 1`, `additive` kuralına göre *daha düşük* karesel hataya ($1.06$ ve $1.99$) fakat *daha kötü* geri çağırmaya ($0.53$ ve $0.96$) sahiptir; çünkü eski okumaları $\mathbf{0}$ vektörüne doğru küçültmek erken sinyalleri aşındırırken karesel hatayı $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ yakınında sınırlar. Adımı yarıya indirip $\beta = 0.5$ yapmak **$0.67$ karesel hata** ile **$0.82$ geri çağırma** başarısını geri kazandırır.

<!--en:2141b3e2-->
::: {.slide title="Gated DeltaNet: Küresel Sönümleme Artı Hedefli Üzerine Yazma"}

<!--en:3792beea-->
[Gated DeltaNet Yinelemesi]{.kicker}

<!--en:954507c4-->
- **Üç çalışma kipi (Yang vd., 2024):**
  1. **Küresel temizleme ($a_t \to 0$):** Konu sınırlarında tüm matrisi sıfırlar.
  2. **Hedefli anahtar güncellemesi ($a_t \approx 1, \beta_t \to 1$):** $\mathbf{k}_t^\perp$ alt uzayını korurken $\mathbf{k}_t$ üzerine yazar.
  3. **Yumuşak biriktirme ($a_t \approx 1, \beta_t \approx 0.2$):** Düşük aşınmalı çağrışımsal yazma.

<!--en:fdc094b9-->
::: {.slide title="Alt Üçgensel Çözüm Yoluyla Parçalı Değerlendirme (WY Biçimi)"}

<!--en:39be9e78-->
[Parça İçi Üçgensel Sistem]{.kicker}

<!--en:5ced0d7e-->
- **WY gösterimi:** Delta yinelemesini düzeltilmiş $\mathbf{u}_t$ değerleriyle $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$ olarak yeniden yazar.

<!--en:55dac04e-->
- **Paralel $m \times m$ üçgensel çözüm:** $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ matrisini elde etmek üzere tüm parçalar boyunca paralel olarak $\mathbf{M}\mathbf{W} = \boldsymbol{\beta} \odot \mathbf{V}$ ve $\mathbf{M}\mathbf{Z} = (\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K}$ sistemlerini çözer.

<!--en:fbc50197-->
::: {.slide title="Parçalar Arası Matris Taraması ve Sayısal Doğrulama"}

<!--en:eceb3ce9-->
[Parçalı Algoritmanın Doğrulanması]{.kicker}

<!--en:b8891f38-->
$\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ ifadesini parça sonu durumunda yerine koymak, $T/m$ parça boyunca bir afin matris yinelemesi verir:

<!--en:7941f9e5-->
- **Dengeli karmaşıklık:** $\mathbf{A}^{(c)}$ matrislerini $T/m$ parça boyunca birleştirmek $(T/m)d_k^3$ FLOP gerektirir; parça boyutu $m \approx d_k$ olduğunda parça içi $O(T d_k^2)$ GEMM işlemleriyle eşleşir.

<!--en:a0132ae6-->
::: {.slide title="GLA Alt Sınıfı Olarak GatedDeltaNet Gerçekleştirimi"}

<!--en:597bc086-->
[Temiz Nesne Yönelimli Tasarım]{.kicker}

<!--en:9c8d1db4-->
`GatedLinearAttention` (§{sec_matrix-state}) durum yinelemesini `memory(X, Q, K, V, log_a)` içinde yalıttığından, `GatedDeltaNet` yalnızca tek bir `W_beta` ($d \to h$) doğrusal izdüşümü ekler ve `memory` metodunu geçersiz kılar:

<!--en:c98a55d1-->
Diğer her bileşen (4 genişlikli nedensel evrişim, $\ell_2$-normalleştirilmiş sorgular ve anahtarlar, log-tekdüze baş sönümleme ilklemesi, baş başına RMSNorm ve SiLU çıktı geçitlemesi) değiştirilmeden miras alınır.

<!--en:383f1923-->
::: {.slide title="Anahtar Yeniden Bağlama Deneyi: Kısa Aralıklı Üzerine Yazmalar"}

<!--en:edf40355-->
[Yeniden Bağlama Kıyaslama Sonuçları]{.kicker}

<!--en:c17b2812-->
$16$ anahtardan $8$'inin **ilk bağlanmalarından yalnızca `gap=2` yazma sonra** yeni bir değere yeniden bağlandığı $16$ çiftlik ilişkisel geri çağırma görevi üzerinde 1 bloklu `GatedLinearAttention` modelini 1 bloklu `GatedDeltaNet` modeliyle ($d = 64$, $16 \times 16$ boyutlu $4$ baş) karşılaştırıyoruz:

<!--en:81718780-->
- **`gap=2` seçimi delta kuralını neden yalıtır:** Bir anahtarın üzerine ilk bağlanmasından yalnızca $2$ çift sonra yazıldığında her iki bağlama da neredeyse aynı yaştadır; dolayısıyla küresel $a_t$ sönümlemesi, daha önce bir kez yazılmış anahtarları da silmeden eski değeri zayıflatamaz.

<!--en:f18a6bdc-->
- **Güvenilir üzerine yazma:** $260$ parametreli `W_beta` izdüşümünü eklemek, yeniden bağlanan anahtar doğruluğunu çalıştırmalar genelinde **$0.96$ veya üzerine** çıkararak `GatedLinearAttention` modelinin (yaklaşık $0.9$) önüne geçer ve tek yazmalı doğruluğun yaklaşık $2$ puan yakınına ulaşır.

<!--en:667d2e70-->
::: {.slide title="Neden 1 Blok Sınadık? Derinlik Bir Delta Adımına Yaklaşır"}

<!--en:ed9152e6-->
[Çok Katmanlı Etkileşim]{.kicker}

<!--en:20632a06-->
- **İki toplamsal katman bir delta adımına öykünür:** Blok 1 (`GLA`), Blok 2 (`GLA`) katmanının $(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$ yazabilmesi için artık akışına $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}^{(1)}\mathbf{k}_t$ sorgusunu aktarabilir.

<!--en:4cb86c2b-->
- **Katman içi delta neden kazanır:** `GatedDeltaNet`, keyfi $R$ yeniden bağlamaları için *her bir katmanın içinde* yazmadan önce okuma yaparak daha derin katmanları akıl yürütme için serbest bırakır.

<!--en:ac5f68bf-->
::: {.slide title="Örtük Yakınsal Delta Adımı (Longhorn)"}

<!--en:63b3626e-->
[Anahtar Normalleştirmesi Olmadan Koşulsuz Kararlılık]{.kicker}

<!--en:a7ae83c3-->
- **Örtük yakınsal amaç (Liu vd., 2024):** *Yeni* $\mathbf{S}_t$ durumunda $\frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|_F^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ ifadesini en aza indirir.

<!--en:6d44d6ad-->
- **Koşulsuz kararlılık:** Herhangi bir $\|\mathbf{k}_t\|$ ve $\beta_t > 0$ için yönlü özdeğer $\frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$ aralığındadır.

<!--en:56b68b56-->
::: {.slide title="Çevrim İçi Regresyon Çözücüleri Olarak Dizi Karıştırıcılarını Birleştirme"}

<!--en:f8ac5a25-->
[Test Zamanı Regresyon Görünümü]{.kicker}

<!--en:a7c172a4-->
- **Hızlı ağırlıklar ($\mathbf{S}_t$):** İleri geçiş sırasında $1\ldots t$ belirteçleri boyunca bağlam içi $\mathbf{S}_t \mathbf{k}_s \approx \mathbf{v}_s$ doğrusal regresyonunu çözer.

<!--en:b0062406-->
- **Yavaş ağırlıklar ($\theta$):** $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, a_t, \beta_t)$ büyüklüklerini biçimlendirmek üzere dış döngüdeki AdamW optimize edicisiyle eğitilir.

<!--en:337a5401-->
::: {.slide title="Regresyon Algoritmaları Olarak Dizi Belleklerinin Sınıflandırması"}

<!--en:de5cfb1c-->
[Regresyon Tablosu]{.kicker}

<!--en:c760839b-->
| Dizi belleği | Bağlam içi regresyon amacı / tahmin edicisi | Belirteç çifti $(\mathbf{k}_t, \mathbf{v}_t)$ başına çevrim içi güncelleme | Taşınan durum |

<!--en:f2a5d482-->
| **Doğrusal dikkat** | Normalleştirilmemiş çapraz moment $\mathbf{V}_t^\top \mathbf{K}_t$ ($(\mathbf{K}_t^\top\mathbf{K}_t)^{-1}$ terimini atlar) | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:b7ec41c0-->
| **Geçitli doğrusal dikkat** | Üstel ağırlıklı çapraz moment | $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:0881a85e-->
| **DeltaNet** | $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ üzerinde çevrim içi SGD | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:df73f627-->
| **Gated DeltaNet** | $a_t \in (0, 1)$ ağırlık sönümlü çevrim içi SGD | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:392b9550-->
| **Longhorn (örtük adım)** | Yakınsal adım $\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ | Normalleştirilmiş $\frac{\beta_t}{1 + \beta_t\|\mathbf{k}_t\|^2}$ adımlı delta kuralı | $d_v \times d_k$ |

<!--en:5b253289-->
| **Özyinelemeli en küçük kareler** | Tam ridge regresyonu $\mathbf{V}_t^\top\mathbf{K}_t(\mathbf{K}_t^\top\mathbf{K}_t + \lambda\mathbf{I})^{-1}$ | $\mathbf{P}_t\mathbf{k}_t$ boyunca Sherman–Morrison güncellemesi | $d_v d_k + d_k^2$ |

<!--en:e3054842-->
| **Softmax dikkat** | Parametrik olmayan Nadaraya–Watson çekirdek regresyonu | $(\mathbf{k}_t, \mathbf{v}_t)$ çiftini önbelleğe ekler; sorgu anında değerlendirir | $t \times (d_k + d_v)$ |

<!--en:d9a85aa2-->
::: {.slide title="Kavram Kontrolü: Delta Geçişleri ve Parçalı Çözümler"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:b1fef131-->
Şu üç soruyla delta kuralına hâkimiyetinizi sınayın:

<!--en:88f4dcb5-->
1. $\mathbf{S}_{t-1}\mathbf{k}_t = \hat{\mathbf{v}}_t$ olduğunu varsayalım. $\|\mathbf{k}_t\| = 1$ birim anahtarı ve $\beta_t = 0.5$ yazma gücüyle delta kuralını uygularsak, anlık bir $\mathbf{S}_t \mathbf{k}_t$ okuması ne döndürür ve $\mathbf{q} \perp \mathbf{k}_t$ olan herhangi bir sorgu için $\mathbf{S}_t \mathbf{q}$ değerine ne olur?

<!--en:a8e0db03-->
2. Örtük yakınsal güncelleme (Longhorn) neden $\beta_t$ yerine $\tilde{\beta}_t = \beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$ koyar ve örtük bir adım neden tam eşliği hesaplayamaz?

<!--en:7e6824e2-->
3. `chunked_delta_rule` içinde parça içi sistem matrisi $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ neden birim alt üçgenseldir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:cf367c97-->
1. $\mathbf{S}_t \mathbf{k}_t = (1 - 0.5)\hat{\mathbf{v}}_t + 0.5\mathbf{v}_t = \mathbf{\tfrac{1}{2}(\hat{\mathbf{v}}_t + \mathbf{v}_t)}$ (yarı yarıya karışım); $\mathbf{q} \perp \mathbf{k}_t$ için $\mathbf{k}_t^\top \mathbf{q} = 0$ olduğundan $\mathbf{S}_t \mathbf{q} = \mathbf{\mathbf{S}_{t-1}\mathbf{q}}$ (**tamamen değişmeden kalır**).

<!--en:4117543a-->
2. $\mathbf{S} - \mathbf{S}_{t-1} + \beta_t(\mathbf{S}\mathbf{k}_t - \mathbf{v}_t)\mathbf{k}_t^\top = \mathbf{0}$ sistemini çözmek *güncelleme sonrası* $\mathbf{S}\mathbf{k}_t$ tahminini kullanır; bu da tüm $\beta_t > 0$ için $1 - \tilde{\beta}_t\|\mathbf{k}_t\|^2 = \frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$ yönlü özdeğerini vererek anahtar normalleştirmesi olmadan hedefi aşmayı önler, ancak eşlik yansımaları için gereken negatif özdeğerleri ($\lambda = -1$) dışlar.

<!--en:a5193fad-->
3. Nedensellik, $t$ adımındaki düzeltilmiş $\mathbf{u}_t$ değerinin parça içinde yalnızca daha önceki $s < t$ yazmalarına bağlı olmasını sağladığı için ($\textrm{tril}_{-1}$ köşegen üzerinde ve üstünde sıfırlara sahiptir; dolayısıyla $\mathbf{M}$ matrisinin köşegeninde $1$ değerleri yer alır).

<!--en:8c964813-->
::: {.slide title="Özet: Delta Kuralı ve Gated DeltaNet"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:ed4ad812-->
| Kavram / bileşen | Matematiksel biçim | Temel yetenek ve ödünleşim |

<!--en:dc754dcf-->
| **Delta kuralı** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ üzerinde çevrim içi gradyan adımı; yazmadan önce okur |

<!--en:41170557-->
| **Geçiş geometrisi** | $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ ($\|\mathbf{k}_t\| = 1$) | $\mathbf{k}_t^\perp$ üzerinde özdeğer $1$, $\mathbf{k}_t$ boyunca $1 - \beta_t$ ($\beta=1$ için izdüşüm, $\beta=2$ için yansıma) |

<!--en:7ec0b203-->
| **Sinyal aşınma maliyeti** | $m$ rastgele yazmadan sonra $(1 - 1/d_k)^m \approx e^{-m/d_k}$ | Saldırgan $\beta_t = 1$ seçimi erken örtüşen anahtarları aşındırır; öğrenilen $\beta_t \in (0, 1)$ ikisini dengeler |

<!--en:7b244eb5-->
| **Gated DeltaNet** | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | Küresel $a_t$ baş sönümlemesini hedefli $\beta_t$ anahtar üzerine yazmayla birleştirir (yeniden bağlamada $0.96+$) |

<!--en:7bb2223d-->
| **Parçalı WY algoritması** | Üçgensel çözüm $\mathbf{M}\mathbf{W}, \mathbf{M}\mathbf{Z}$ + parça taraması | Paralel Tensor Core GEMM işlemleriyle $d_k \times d_k$ boyutlu matris geçişlerini $O(T d_k^2)$ iş ile hesaplar |
