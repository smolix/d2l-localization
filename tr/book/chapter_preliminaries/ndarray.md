<!--en:cb1cc458-->
# Veri İşleme

<!--en:5632b2b2-->
Makine öğrenmesinde herhangi bir iş yapabilmek için veriyi bellekte verimli biçimde saklamanın ve işlemenin bir yoluna ihtiyacımız vardır. Derin öğrenmede *tensör* olarak adlandırılan $n$ boyutlu dizilerle başlıyoruz.

<!--en:b52a1394-->
Özel dizi kapsayıcılarının neden vazgeçilmez olduğunu görmek için $28 \times 28$ piksel çözünürlüklü $256$ gri tonlamalı fotoğraftan oluşan ve $256 \times 28 \times 28 = 200{,}704$ sayı içeren tek bir *mini yığını* ele alalım. Görüntü dosyaları her pikseli $\{0, \ldots, 255\}$ kümesinde bir tam sayı olarak saklar; biz de bunu $255$ değerine bölerek $[0, 1]$ aralığına yeniden ölçekleriz. Saf Python'da iç içe geçmiş üç döngü yorumlayıcıda $200{,}704$ ayrı skaler bölme işlemi yürütürdü. Bir tensör kütüphanesinde ise tek bir `images / 255` ifadesi, tüm $200{,}704$ sayıyı bir CPU veya GPU üzerinde paralel olarak bölen derlenmiş C++ veya CUDA çekirdeklerine yönlendirilir. Derin öğrenme boyunca Python döngülerinde tekil skaler elemanlar üzerinde gezinmek yerine tüm tensörler üzerinde tek seferde işlem yaparız.

<!--en:39c908fa-->
Tüm modern derin öğrenme çerçevelerinde tensör sınıfı, iki kritik eklemeyle birlikte NumPy kütüphanesinin `ndarray` sınıfını yakından izler :cite:`Harris.Millman.Walt.ea.2020`:

<!--en:123e4041-->
1. **Donanım hızlandırma:** NumPy yalnızca CPU'lar üzerinde çalışırken çerçeve tensörleri GPU'lar ve özelleşmiş yapay zekâ hızlandırıcıları üzerinde çalışır.

<!--en:445a944f-->
2. **Otomatik türev alma:** Çerçeveler tensörler üzerindeki hesaplamaları izler ve geri yayılım yoluyla gradyanları otomatik olarak hesaplar (:numref:`sec_autograd`).

<!--en:83fa9602-->
MXNet içinde tensör sınıfı `ndarray` olarak adlandırılır. MXNet'in NumPy uyumlu dizi modülünü (standart NumPy için `np` adını koruyarak) `mnp` olarak, yanında `npx` (`numpy_extension`) modülünü içe aktarıyor ve NumPy uyumlu tensör anlambilimini etkinleştirmek için `npx.set_np()` çağrısı yapıyoruz.

<!--en:32babc1e-->
PyTorch içinde tensör sınıfı `torch.Tensor` nesnesidir. PyTorch kütüphanesini (`torch`) içe aktarıyoruz.

<!--en:c35bf960-->
TensorFlow içinde tensör sınıfı `tf.Tensor` nesnesidir. TensorFlow kütüphanesini alışılmış `tf` takma adıyla içe aktarıyoruz.

<!--en:04efb4ec-->
JAX içinde tensör sınıfı `jax.Array` nesnesidir. `jax` kütüphanesini ve onun NumPy uyumlu dizi arayüzü olan `jax.numpy` modülünü `jnp` olarak içe aktarıyoruz.

<!--en:7c5d99a4-->
## Tensör Oluşturma

<!--en:f0c15e8f-->
### Şekil

<!--en:0e43cefb-->
Bir tensör sayısal değerleri bir veya daha fazla *eksen* boyunca düzenler. Tek eksenli bir tensör *vektör*, iki eksenli bir tensör *matris* ve $k > 2$ eksenli bir tensör ise $k^\textrm{th}$ *mertebeden tensördür* (eksen sayısı onun *mertebesidir* ve kodda `ndim` olarak sunulur). Çalışma örneğimiz olan gri tonlamalı görüntüler mini yığını, $(256, 1, 28, 28)$ şekilli $4^\textrm{th}$ mertebeden bir tensördür: eksen $0$ yığındaki görüntüyü, eksen $1$ renk kanalını (gri tonlama için $1$, RGB için $3$), eksen $2$ dikey piksel satırını ve eksen $3$ yatay piksel sütununu indeksler.

<!--en:c9c043b0-->
`arange(n)` çağrısı $0$ (dahil) ile $n$ (hariç) arasında eşit aralıklı değerlerden oluşan tek boyutlu bir vektör oluşturur. Yeni oluşturulan tensörler varsayılan olarak CPU hesaplaması için ana bellekte yer alır; burada 32 bitlik kayan nokta değerleri (`float32`) istiyoruz:

<!--en:aad7421d-->
TensorFlow içinde bu fonksiyon `tf.range` adını taşır.

<!--en:06cf7339-->
Bir tensördeki her değer bir *elemandır*. `x` içindeki toplam eleman sayısını (*büyüklüğünü*) sorgulayabiliriz:

<!--en:0f848b6d-->
PyTorch içinde toplam eleman sayısı `numel()` ile döndürülür.

<!--en:81342bbc-->
Ardından her eksen boyunca uzunluğunu listeleyen tensörün *şekil* demetini `x.shape` aracılığıyla inceliyoruz (burada 12 elemanlı vektörümüz için 1 elemanlı `(12,)` demeti):

<!--en:406bcdec-->
:numref:`fig_ndarray_shapes`, $0$ ile $3$ arasındaki mertebelerden tensörleri gösterir. Tek bir sayı (skaler), boş `()` şekline sahip $0^\textrm{th}$ mertebeden bir tensördür. Herhangi bir tensör için büyüklük, şekil demetindeki uzunlukların çarpımına eşittir (görüntü mini yığınımız için $256 \times 1 \times 28 \times 28 = 200{,}704$).

<!--en:3c284b12-->
![Sıfır, bir, iki ve üç eksenli tensörler. Şekil her eksenin uzunluğunu listeler; büyüklük ise bu uzunlukların çarpımıdır: 1, 4, 12 ve 24 eleman.](../img/ndarray-rank-ladder.svg)

<!--en:3abedce3-->
### Veri Türleri

<!--en:38c45ac0-->
Her tensör, her elemanın ikili gösterimini belirten bir *veri türü* (`dtype`) taşır. Derin öğrenme modelleri aritmetik işlemlerin çoğunu 32 bitlik kayan nokta (`float32`, eleman başına $4$ bayt, $\approx 7$ ondalık basamak hassasiyet) veya 16 bitlik biçimlerde (`float16` / `bfloat16`, eleman başına $2$ bayt; bkz. :numref:`sec_numerics`) yürütür. Ham görüntü pikselleri genellikle 8 bitlik işaretsiz tam sayılar (`uint8`, $\{0, \ldots, 255\}$ için piksel başına $1$ bayt) olarak saklanır; dolayısıyla $200{,}704$ piksellik mini yığınımız `uint8` olarak $0.2\textrm{ MB}$ ve `float32` olarak $0.8\textrm{ MB}$ yer kaplar.

<!--en:73e23848-->
MXNet varsayılan olarak `float32` kullanır; tür dönüşümünü `x.astype('int32')` ile yapın.

<!--en:a05aa3d4-->
`torch.arange` tam sayı argümanlarda varsayılan olarak `int64` üretir; tür dönüşümünü `x.to(torch.int32)` ile yapın.

<!--en:d7d18414-->
`tf.range` tam sayı argümanlarda varsayılan olarak `int32` üretir; tür dönüşümünü `tf.cast(x, tf.int32)` ile yapın.

<!--en:80509d43-->
`jnp.arange` tam sayı argümanlarda varsayılan olarak `int32` üretir; tür dönüşümünü `x.astype(jnp.int32)` ile yapın.

<!--en:a1451368-->
### Başlangıç Değerleri

<!--en:a73dab82-->
`zeros` ve `ones` fonksiyonları istenen herhangi bir şekilde, tamamen $0$ veya $1$ değerleriyle dolu bir tensör oluşturur (ek girdiler veya tamponlar için kullanılır):

<!--en:67eb9f20-->
Sinir ağı ağırlıkları genellikle elemanların bir olasılık dağılımından bağımsız olarak örneklenmesiyle ilklenir (:numref:`sec_numerical_stability`). Aşağıda standart bir Gauss dağılımından (ortalama $0$, standart sapma $1$) $3 \times 4$ boyutlu bir matris çekiyoruz:

<!--en:9943c1e2-->
Bilgisayarla üretilen rastgele sayılar *sözde rastgeledir*: deterministik bir algoritma bunları bir tam sayı *tohumdan* hesaplar; dolayısıyla aynı tohumdan yeniden başlamak bire bir aynı diziyi üretir (aşağıda `a` ve `c` eşleşirken `b` eşleşmez):

<!--en:f3a59237-->
MXNet küresel üretecini `mnp.random.seed` aracılığıyla sıfırlar.

<!--en:7c122650-->
PyTorch küresel üretecini `torch.manual_seed` aracılığıyla sıfırlar.

<!--en:019626e5-->
TensorFlow küresel üretecini `tf.random.set_seed` aracılığıyla sıfırlar.

<!--en:847f739a-->
JAX tamamen fonksiyoneldir ve küresel rastgelelik durumu taşımaz: her rastgele fonksiyon açık bir PRNG *anahtarı* alır ve `jax.random.split` deterministik olarak yeni bağımsız alt anahtarlar türetir. Aşağıda `c` değişkeni `key_a` anahtarını yeniden kullandığı için `a` dizisini tekrarlar.

<!--en:2784729a-->
Küçük bir tensörün tam elemanlarını önceden bildiğimizde onu doğrudan iç içe geçmiş Python listelerinden oluşturabiliriz (burada dış listenin üç satırı ve her iç listenin dört sütunu sağladığı $3 \times 4$ boyutlu bir matris oluşturuyoruz):

<!--en:d5df7d75-->
Son olarak $\{0, \ldots, 255\}$ aralığındaki rastgele tam sayılarla doldurulmuş, `(256, 1, 28, 28)` şekilli ve `uint8` türünde çalışma örneğimiz olan yapay `images` mini yığınını oluşturuyoruz:

<!--en:61162d7f-->
## Yeniden Şekillendirme ve İndeksleme

<!--en:78c24351-->
### Yeniden Şekillendirme

<!--en:09daef49-->
`reshape` çağrısı bir tensörün eleman sayısını ve bellekteki satır öncelikli sırasını koruyarak eksenlerini yeniden yapılandırır (:numref:`fig_ndarray_reshape`). Burada 12 elemanlı `x` vektörümüzü $3 \times 4$ boyutlu bir `X` matrisine yeniden şekillendiriyoruz:

<!--en:d9ea25c5-->
![12 elemanlı bir vektörün $3 \times 4$ boyutlu bir matrise yeniden şekillendirilmesi. Elemanlar sıralarını korur ve matrisi her seferinde bir satır olacak biçimde doldurur.](../img/ndarray-reshape.svg)

<!--en:b9d1a50b-->
Toplam büyüklük sabit olduğundan bir boyut için `-1` geçirmek çerçevenin o uzunluğu otomatik olarak çıkarmasını sağlar; örneğin $(256, 1, 28, 28)$ görüntü mini yığınımızı her satırda bir görüntü olacak biçimde $(256, 784)$ şekilli bir matrise düzleştirebiliriz:

<!--en:05c1e3a7-->
TensorFlow içinde `reshape`, `tf.reshape(x, (-1, 4))` biçiminde bir fonksiyondur.

<!--en:ddcd8c3c-->
`None` ile indeksleme o konuma $1$ uzunluğunda yeni bir tekil eksen eklerken, `squeeze` uzunluğu $1$ olan bir ekseni kaldırır:

<!--en:dae7f07d-->
PyTorch içinde `image.unsqueeze(0)` çağrısı da `0` konumuna tekil bir eksen ekler.

<!--en:fef7814a-->
TensorFlow içinde `squeeze` işlemi `tf.squeeze` olarak çağrılır.

<!--en:5f2e805b-->
Yeniden şekillendirme işlemi elemanların sırasını korur ve yalnızca onları yeniden gruplar; bu nedenle hiçbir zaman iki eksenin yerini değiştiremez. Bazı kütüphaneler kanal ekseni en sonda olacak biçimde $(256, 28, 28, 1)$ şekilli bir görüntü mini yığını bekler. $(256, 1, 28, 28)$ mini yığınımızdan bu şekle geçmek, eksen $1$ konumunu en sona taşımak demektir. Bu işlem bir *devrik alma* (transpoz) işlemidir: eski eksenleri yeni sıralarıyla, burada $(0, 2, 3, 1)$ olarak listeleriz. Bir matrisin böyle yalnızca tek bir yeniden sıralaması vardır; o da `X.T` olarak yazılan satır ve sütunların yer değiştirmesidir. Bunu aynı şekle yapılan bir yeniden şekillendirmeyle karşılaştırıyoruz:

<!--en:7d9d078c-->
PyTorch içinde tüm eksenleri yeniden sıralayan metoda `permute` adı verilir; `transpose(i, j)` yalnızca `i` ve `j` eksenlerinin yerini değiştirir.

<!--en:d3fb23c4-->
TensorFlow içinde `tf.transpose(x, perm)` eksenlerin yeni sırasını `perm` olarak alır ve `tf.transpose(X)` ifadesi `X.T` yerine geçer.

<!--en:4cdf3ff5-->
Her iki matris de $4 \times 3$ boyutludur; ancak yeniden şekillendirme satırları boyunca hâlâ $0, 1, 2, \ldots$ değerlerini okurken devrik alma `X` satırlarını sütunlara dönüştürmüştür. Şekiller uyuştuğu için devrik alma kastedilen yerde yazılan bir yeniden şekillendirme hiçbir hata vermez. Yalnızca bir sonraki katmana doğru sayıları yanlış yerlerde teslim eder.

<!--en:38f55b42-->
### İndeksleme ve Dilimleme

<!--en:48cffdf7-->
Elemanlara ve alt tensörlere, eksenler arasında virgülle ayrılan $0$ tabanlı tam sayı indeksleme (negatif indeksler sondan geriye doğru sayar) ve yarı açık `start:stop` dilimleriyle (`start` dahil, `stop` hariç) erişilir:

<!--en:9df70605-->
Şekil farkına dikkat edin (:numref:`fig_ndarray_index`): bir tam sayı indeksi (`X[-1]`) o ekseni daraltarak `(4,)` şekilli bir vektör döndürürken, bir dilim (`X[1:3]`) ekseni koruyarak `(2, 4)` şekilli bir matris döndürür.

<!--en:6db876ee-->
![$3 \times 4$ boyutlu bir matrisin indekslenmesi. `X[-1]` tam sayı indeksi son satırı seçer ve eksen 0 boyutunu kaldırarak geriye $(4,)$ şeklini bırakır. `X[1:3]` dilimi ise 1. ve 2. satırları seçer ve eksen 0 boyutunu koruyarak geriye $(2, 4)$ şeklini bırakır.](../img/ndarray-index-read.svg)

<!--en:2d211507-->
$(256, 1, 28, 28)$ şekilli görüntü mini yığınımızda `images[0]` ilk görüntüyü $(1, 28, 28)$ olarak çıkarır, `images[:32]` ilk $32$ görüntüyü $(32, 1, 28, 28)$ olarak dilimler ve `images[:, 0, 14, 14]` tüm $256$ görüntü boyunca merkez pikseli $(256,)$ olarak çıkarır:

<!--en:ed556481-->
Bir tensörü *tam sayı indeks tensörleri* kullanarak da indeksleyebiliriz (toplama / gather): tek boyutlu iki tam sayı tensörü olan `rows = (0, 1, 2)` ve `cols = (3, 0, 2)` geçirmek `(0, 3)`, `(1, 0)` ve `(2, 2)` elemanlarını seçer:

<!--en:2d74d7e4-->
TensorFlow içinde `tf.gather(X, cols, batch_dims=1)`, `X` matrisinin her `i` satırından `cols[i]` elemanını toplar:

<!--en:5937e24b-->
Benzer biçimde eleman bazında bir karşılaştırma, (`&`, `|`, `~` ile birleştirilebilen) `True`/`False` değerlerinden oluşan bir *Boole maskesi* üretir. `X[mask]` indekslemesi, `mask` değerinin `True` olduğu tüm elemanları düzleştirilmiş tek boyutlu bir vektöre çıkarır:

<!--en:dcd81acb-->
`X[mask]` çıktı uzunluğu veriye bağlı olduğundan Boole maskesiyle indeksleme yalnızca anlık (eager) kipte çalışır; `jax.jit` ile derlenmiş fonksiyonların içinde `jnp.where` kullanın.

<!--en:bafd1481-->
Bunun yerine `X` matrisinin $3 \times 4$ şeklini korumak istediğimizde `where(mask, X, 0)` çağrısı, `mask` değerinin `True` olduğu her yerde `X` içinden seçim yapar ve kalan tüm konumları `0` ile doldurur:

<!--en:f0185de3-->
:numref:`fig_ndarray_gather_mask` bu üç seçimi yan yana koyar. Bunlar döndürdükleri şekil bakımından ayrılır: indeks tensörleri satır başına bir eleman, maske uzunluğu veriye bağlı bir vektör, `where` ise `X` ile aynı şekilde bir tensör verir.

<!--en:e717b5a8-->
![$3 \times 4$ boyutlu `X` matrisinin elemanlarını seçme. (a) `rows = (0, 1, 2)` ve `cols = (3, 0, 2)` indeks tensörleri her satırdan bir eleman seçer. (b) `(X > 2) & (X < 8)` maskesi $2$ ile $8$ arasındaki beş elemanı bir vektör olarak çıkarırken `where` fonksiyonu `X` şeklini korur ve diğer her yere $0$ yazar.](../img/ndarray-gather-mask.svg)

<!--en:57724fb4-->
### Eleman Yazma

<!--en:b6598b00-->
Bir tensörün yerinde üzerine yazılıp yazılamayacağı çerçevenin tasarımına bağlıdır:

<!--en:50b5bbc2-->
MXNet tensörleri *değişebilirdir*: `X[i, j] = val` bellekte yerinde üzerine yazar. `X[1, 2]` konumuna (düz indeks $6$) `17` atıyor ve hem `X` hem de `x` nesnelerini inceliyoruz:

<!--en:0b9633b1-->
PyTorch tensörleri *değişebilirdir*: `X[i, j] = val` bellekte yerinde üzerine yazar. Üstelik `reshape` özgün tamponu paylaşan sıfır kopyalı bir *görünüm* döndürdüğünden `X` üzerinde yapılan değişiklik `x` vektörünü de değiştirir. `X[1, 2]` konumuna (düz indeks $6$) `17` atıyor ve hem `X` hem de `x` nesnelerini inceliyoruz:

<!--en:0488a7c8-->
TensorFlow tensörleri *değişmezdir*. Öğrenilebilir parametreler `.assign()` aracılığıyla güncellenen değişebilir `tf.Variable` kapsayıcılarında yaşar:

<!--en:eebb9866-->
JAX dizileri *değişmezdir*. JAX, `X` dizisini değiştirmeden bırakıp yeni bir dizi döndüren `X.at[1, 2].set(17)` fonksiyonel güncellemelerini sunar:

<!--en:11d7ab24-->
MXNet içinde `reshape` bir kopya ayırdığı için `x[6]` değeri `6.0` olarak kalır.

<!--en:77417afe-->
PyTorch içinde `reshape`, `x` ile depolama alanını paylaşan bir görünüm döndürdüğü için `x[6]` değeri `17.` olarak değişir.

<!--en:d835c242-->
Sol tarafta dilimleme kullanmak tüm bir bloğa tek seferde atama yapar:

<!--en:b10e1541-->
## İşlemler

<!--en:8b8c8f75-->
### Eleman Bazında İşlemler

<!--en:6bbaa75f-->
Standart ikili aritmetik operatörler (`+`, `-`, `*`, `/`, `**`), skaler aritmetiği özdeş şekilli iki `x` ve `y` tensörünün karşılıklı her eleman çifti üzerinde bağımsız çalışacak biçimde genişletir:

<!--en:c562e2d2-->
`exp` gibi tekli matematiksel fonksiyonlar da aynı şekilde eleman bazında uygulanır ve `x` tensörünün her elemanı için $e^{x_i}$ değerini hesaplar:

<!--en:8ccf5103-->
`uint8` türündeki `images` mini yığınımızı `255` değerine bölmek tüm $200{,}704$ pikseli tek seferde yeniden ölçekler ve sonucu `float32` türüne yükseltir:

<!--en:d729dbe7-->
`x == y` gibi ilişkisel operatörler de eleman bazında çalışır ve `x` ile `y` elemanlarının uyuştuğu konumlarda `True` içeren bir Boole tensörü döndürür (burada her ikisinin de `2.0` olduğu yalnızca indeks $1$):

<!--en:7a68e3f5-->
Bir tensörü `sum()` ile toplamak tüm elemanlarını tek bir skalere daraltır (`x` için $1 + 2 + 4 + 8 = 15$); `True` değeri $1$ ve `False` değeri $0$ sayıldığından `(x == y).sum()` Boole maskesini toplamak kaç elemanın eşleştiğini sayar:

<!--en:b24309b1-->
TensorFlow içinde (önce `tf.cast` aracılığıyla Boole değerlerinin türünü dönüştürerek) `tf.reduce_sum` kullanın.

<!--en:2b732c2e-->
### Yayınlama

<!--en:3fe4c267-->
Çoğu zaman *farklı* şekillerdeki tensörleri birleştiririz; örneğin $3 \times 4$ boyutlu bir `X` matrisinin her satırına 4 elemanlı bir `v` ek girdi vektörü ekleriz:

<!--en:d3423cf8-->
Tensör kütüphaneleri fiziksel kopyalar oluşturmak yerine iki adımlı bir *yayınlama* (broadcasting) kuralı uygular:

<!--en:caf27bbf-->
1. **Şekilleri sağdan hizalayın:** Her iki şekil aynı uzunluğa ulaşana kadar düşük mertebeli tensörün şekil demetinin soluna $1$ değerleri ekleyin. Hizalanan iki boyut birbirine eşitse veya içlerinden biri $1$ ise uyumludur.

<!--en:7e123c16-->
2. **Tekil eksenleri uzatın:** Uzunluğu $1$ olan her ekseni belleği kopyalamadan diğer tensörün $k > 1$ uzunluğuyla eşleşecek biçimde sanal olarak çoğaltın, ardından eleman bazındaki işlemi uygulayın.

<!--en:8b7c4d65-->
Her iki tensörün aynı anda uzamasını izlemek için (:numref:`fig_ndarray_broadcasting`), $3 \times 1$ boyutlu bir `a` sütun vektörü ve $1 \times 2$ boyutlu bir `b` satır vektörü oluşturalım:

<!--en:5a2b7ca2-->
![Yayınlama işlemi uzunluğu 1 olan eksenleri uzatır. $(3, 1)$ şekilli `a` sütunu ve $(1, 2)$ şekilli `b` satırı eleman bazındaki toplama öncesinde $(3, 2)$ şekline genişletilir (kesikli çizgiler: sanal kopyalar).](../img/ndarray-broadcasting.svg)

<!--en:4a389b60-->
`a + b` toplamı, tüm $a_{i0} + b_{0j}$ ikili toplamlarından oluşan $3 \times 2$ boyutlu matrisi üretmek üzere `a` vektörünü iki sütun boyunca ve `b` vektörünü üç satır boyunca sanal olarak çoğaltır:

<!--en:695f8011-->
Hizalanan boyut çiftlerinden herhangi biri farklıysa ve ikisi de $1$ değilse (`(3, 2)` ve `(2, 3)` gibi), yayınlama bir hata verir:

<!--en:76ab211e-->
MXNet istisnasının son özet satırını yazdırıyoruz:

<!--en:72f2a96e-->
İstisna sınıfının adını yazdırıyoruz:

<!--en:feb6393f-->
Böylece $(256, 1, 28, 28)$ şekilli `images` tensöründen $(28, 28)$ şekilli bir ortalama görüntüyü çıkarmak $(1, 1, 28, 28)$ olarak temiz biçimde yayınlanırken, düzleştirilmiş $(256, 784)$ görüntülere $(256,)$ şekilli görüntü başına bir vektör eklemek $(256, 1)$ şekilli bir sütuna dönüştürülmedikçe başarısız olur.

<!--en:e3d748fe-->
Bir hata mesajı almak şanslı sonuçtur. $(3, 1)$ şekilli tahminlerden $(3,)$ şekilli etiketleri çıkarmak aynı kurallar altında geçerlidir ve üç hata istediğimiz yerde tüm ikili farklardan oluşan $3 \times 3$ boyutlu bir matris döndürür (:numref:`fig_ndarray_broadcast_bug`). Bu matris üzerinden ortalaması alınan bir kayıp yine tek bir sayı olduğundan, model öğrenmeyi başaramayana dek hiçbir şey yanlış görünmez.

<!--en:348de320-->
![Hata mesajı vermeyen yayınlama. (a) $(3, 1)$ şekilli `y_hat` tahminlerinden $(3,)$ şekilli `y` etiketlerini çıkarmak dokuz ikili farkın tümünü verir; yalnızca köşegen (düz çizgi) istediğimiz üç hatayı tutar. (b) `y` vektörü $(3, 1)$ şekline dönüştürüldüğünde aynı çıkarma işlemi yalnızca o üç hatayı döndürür.](../img/ndarray-broadcast-bug.svg)

<!--en:51414c62-->
### Bitiştirme

<!--en:64c43707-->
`concatenate` (veya `cat` / `concat`) tensörleri *mevcut* bir eksen boyunca uç uca bitiştirir (diğer tüm eksenlerin uzunlukları eşleşmelidir): $3 \times 4$ boyutlu iki `X` ve `Y` matrisini `axis=0` boyunca bitiştirmek satırlarını `(6, 4)` şeklinde üst üste dizerken, `axis=1` sütunlarını `(3, 8)` şeklinde bitiştirir:

<!--en:a7c40ec8-->
Buna karşılık `stack`, özdeş şekilli tensörleri *yeni* bir eksen boyunca birleştirerek `X` ve `Y` matrislerini varsayılan olarak (`axis=0`) `(2, 3, 4)` şekilli ya da `axis=2` boyunca üst üste dizildiğinde `(3, 4, 2)` şekilli $3^\textrm{rd}$ mertebeden bir tensörde paketler:

<!--en:b21e55fe-->
## Bellek ve Dönüştürme

<!--en:baec9e9b-->
### Bellek Ayırma ve Yerinde Güncellemeler

<!--en:e06c866f-->
`Y = Y + X` gibi standart ifadeler yeni bir tampon ayırır ve Python'un `id()` fonksiyonuyla doğrulandığı üzere `Y` adını yeni adrese yeniden bağlar:

<!--en:8904224b-->
Gigabaytlarca parametreye sahip modellerde gereksiz bellek ayırmaları bellek bant genişliğini boşa harcar ve diğer başvuruların eski tamponlara işaret etmesine yol açabilir (ancak ileri geçişlerin içinde otomatik türev almanın hâlâ ihtiyaç duyduğu aktivasyonların üzerine yazmamalısınız; bkz. :numref:`sec_autograd`).

<!--en:bf156b68-->
MXNet ve PyTorch içinde `Z[:] = X + Y` dilim ataması sonucu önceden ayrılmış mevcut bir `Z` tamponuna yazar; böylece `id(Z)` hiçbir zaman değişmez:

<!--en:3e69c8f9-->
TensorFlow içinde `Z.assign(X + Y)` değişebilir bir `tf.Variable` tamponu olan `Z` değişkenini yerinde günceller; böylece `id(Z)` değişmeden kalır:

<!--en:50bc6933-->
JAX içinde diziler değişmezdir; tamponun yeniden kullanımı `@jax.jit` altında XLA derleyicisi tarafından otomatik olarak yönetilir.

<!--en:b07ca996-->
`X` tensörünün eski değerine artık ihtiyaç duyulmadığında `X += Y` artırımlı ataması toplamın doğrudan `X` içine yazılmasını ister; `id(X)` çerçevenin bunu yapıp yapamadığını gösterir:

<!--en:b2f311d8-->
`id(X) == before` değeri `True` olur: `X` yerinde güncellenmiştir.

<!--en:e8b95dcd-->
`X` değişmez bir tensör olduğundan `id(X) == before` değeri `False` olur.

<!--en:8a0a218d-->
### Diğer Python Nesnelerine Dönüştürme

<!--en:9a9b9877-->
Çizim veya veri kütüphaneleriyle olan sınırda çerçeve tensörleri ile NumPy dizileri arasında dönüşüm yapmak olağan bir işlemdir; ancak çerçeveler bu dönüşümün belleği paylaşıp paylaşmadığı veya kopyalayıp kopyalamadığı konusunda farklılaşır:

<!--en:c84a8f6e-->
`X.asnumpy()` ve `mnp.array(A)` çağrılarının her biri bağımsız bir kopya ayırır; bu nedenle aşağıdaki yazma işleminden sonra hem `X[0, 0]` hem de `B[0, 0]` değişmeden kalır.

<!--en:9ea05b86-->
CPU üzerinde `X.numpy()` ve `torch.from_numpy(A)` **altta yatan bellek tamponunun bire bir aynısını paylaşır**; dolayısıyla birini yerinde değiştirmek diğerini de anında değiştirir: aşağıdaki yazma işleminden sonra hem `X[0, 0]` hem de `B[0, 0]` değeri `100.0` olur.

<!--en:7c39c1e3-->
`X.numpy()` ve `tf.constant(A)` çağrılarının her biri bağımsız bir kopya ayırır; bu nedenle aşağıdaki yazma işleminden sonra hem `X[0, 0]` hem de `B[0, 0]` değişmeden kalır.

<!--en:4550f68d-->
`jax.device_get(X)` salt okunur bir NumPy dizisi döndürür (CPU üzerinde sıfır kopyalı olabilir) ve `jax.device_put(A)` onu geri aktarır. NumPy görünümü salt okunur olduğundan aşağıdaki yazma işlemi bir `ValueError` hatası verir.

<!--en:7712ee82-->
NumPy dizisinde `A[0, 0] = 100` atamasıyla üzerine yazıp `X[0, 0]` ve `B[0, 0]` elemanlarını inceleyerek `A`, `B` ve `X` nesnelerinin belleği paylaşıp paylaşmadığını doğrulayabiliriz:

<!--en:bd861d87-->
Tek elemanlı ($0^\textrm{th}$ mertebeden) bir tensörü Python `float` veya `int` türüne çıkarmak için (örneğin skaler kaybı kaydederken) `.item()`, `float()` veya `int()` çağrısı yapın; bunun CPU'yu bekleyen tüm GPU çekirdekleriyle eşzamanlanmaya zorladığını unutmayın:

<!--en:d3669e77-->
Tek elemanlı ($0^\textrm{th}$ mertebeden) bir tensörü Python `float` veya `int` türüne çıkarmak için (örneğin skaler kaybı kaydederken) `.numpy()`, `float()` veya `int()` çağrısı yapın; bunun CPU'yu bekleyen tüm GPU çekirdekleriyle eşzamanlanmaya zorladığını unutmayın:

<!--en:dd106620-->
> **İpucu: Çerçeve API'lerini Keşfetme.** Tanımadığınız bir modül veya fonksiyonla her karşılaştığınızda mevcut öznitelikleri listelemek için `dir(obj)` (veya Tab tamamlama), imzasını ve belge dizgesini incelemek için Jupyter içinde `help(fn)` veya `fn?` (Python kaynak kodunu görmek için ise `fn??`) kullanın ve beklenen çıktısını elle tahmin edebileceğiniz küçücük bir test girdisiyle anlayışınızı doğrulayın.

<!--en:30ac03ff-->
## Özet

<!--en:dbea8ceb-->
Tensörler girdileri, parametreleri, aktivasyonları ve gradyanları bir `shape` ve bir `dtype` ile nitelendirilen $n$ boyutlu diziler olarak saklar. Derin öğrenme kodu hesaplamaları tüm tensörler üzerinde tek seferde ifade ederek bir mini yığının tüm $200{,}704$ pikselini tek bir derlenmiş işlemde (`images / 255`) yeniden ölçekler. `reshape` ile eksenleri yeniden yapılandırır, tam sayı indeksleri, dilimler ve Boole maskeleri (`where`) ile alt kümeleri çıkarır veya değiştirir, `concatenate` ile tensörleri bitiştirip `stack` ile üst üste dizer ve farklı şekillerdeki tensörleri *yayınlama* (şekilleri sağdan hizalayıp tekil eksenleri uzatma) yoluyla bir araya getiririz. Son olarak tensörlerin değişebilir olduğu çerçevelerde yerinde güncellemeler (`Z[:] = ...`, `X += Y`) belleği yeniden kullanır; aksi durumda bu rolü değişebilir kapsayıcılar veya derleyici üstlenir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:04c3f832-->
1. [code] **Çıkarılan yeniden şekillendirme eksenleri.** $28 \times 28$ çözünürlüklü $n$ gri tonlamalı görüntüden oluşan bir mini yığının $(n, 1, 28, 28)$ şekilli bir tensör olarak geldiğini ve her görüntünün $784$ piksel değerinden oluşan bir satır vektörüne düzleştirilmesi gerektiğini varsayın. Aşağıdaki her tahmini kodda doğrulayın:
    1. Mini yığını `(-1, 784)` ve `(256, -1)` şekillerine dönüştürmenin çıktı şeklini önce $n = 256$ görüntülük tam bir mini yığın için, ardından bir dönemin $n = 100$ görüntülük daha küçük son mini yığını için tahmin edin. İki hedef şekilden hangisi *herhangi bir* $n$ yığın büyüklüğü için güvenilir biçimde çalışır?
    1. Görüntülerin yanlışlıkla $(n, 3, 28, 28)$ şekilli 3 kanallı RGB biçiminde yüklendiğini varsayın. Bu tensörü `(-1, 784)` şekline dönüştürdüğünüzde ne olur? `reshape(-1, 784)` kanal sayısı hatasını yakalar mı, yoksa yığın boyutunu sessizce karıştırır mı?

<!--en:f62268d4-->
2. [code] **Yayınlama şekilleri ve sessiz hatalar.** Yayınlama iki şekil demetini sağdan hizalar.
    1. Şekilleri her bir eksende farklı olan ancak yayınlama açısından uyumlu $3^\textrm{rd}$ mertebeden iki `a` ve `b` tensörü oluşturun. `a + b` toplamının şeklini elle tahmin edin, ardından tahmininizi doğrulamak için kodu çalıştırın.
    1. Bir regresyon modeli, gerçek hedef değerleri `y` $(5,)$ şekilli tek boyutlu bir vektör olarak saklanan beş örnek için $(5, 1)$ şekilli bir `y_hat` tahmin sütunu üretiyor. `y_hat - y` artığının şeklini tahmin edin. Ardından `y` vektörüne `[0.0, 1.0, 2.0, 3.0, 4.0]` değerlerini verin ve her tahminin kendi gerçek etiketine bire bir eşit olması için `y_hat = y.reshape(5, 1)` atamasını yapın. `y_hat - y` elemanlarının karelerinin ortalamasını hesaplayın, tahminler kusursuz olduğu halde bu "ortalama karesel hatanın" neden sıfırdan farklı çıktığını açıklayın ve her tahminin yalnızca kendi etiketiyle karşılaştırılması için `y` (veya `y_hat`) tensörünün nasıl yeniden şekillendirileceğini gösterin.

<!--en:dee00484-->
2. [code] **Yayınlama şekilleri ve sessiz hatalar.** Yayınlama iki şekil demetini sağdan hizalar.
    1. Şekilleri her bir eksende farklı olan ancak yayınlama açısından uyumlu $3^\textrm{rd}$ mertebeden iki `a` ve `b` tensörü oluşturun. `a + b` toplamının şeklini elle tahmin edin, ardından tahmininizi doğrulamak için kodu çalıştırın.
    1. Bir regresyon modeli, gerçek hedef değerleri `y` $(5,)$ şekilli tek boyutlu bir vektör olarak saklanan beş örnek için $(5, 1)$ şekilli bir `y_hat` tahmin sütunu üretiyor. `y_hat - y` artığının şeklini tahmin edin. Ardından `y` vektörüne `[0.0, 1.0, 2.0, 3.0, 4.0]` değerlerini verin ve her tahminin kendi gerçek etiketine bire bir eşit olması için `y_hat = tf.reshape(y, (5, 1))` atamasını yapın. `y_hat - y` elemanlarının karelerinin ortalamasını hesaplayın, tahminler kusursuz olduğu halde bu "ortalama karesel hatanın" neden sıfırdan farklı çıktığını açıklayın ve her tahminin yalnızca kendi etiketiyle karşılaştırılması için `y` (veya `y_hat`) tensörünün nasıl yeniden şekillendirileceğini gösterin.

<!--en:7d1c39d7-->
3. [code] **Veri türlerinin aritmetik sınırları.** `images` içindeki ham pikseller 8 bitlik işaretsiz tam sayılar (`uint8`) olarak saklanırken sinir ağı katmanları kayan nokta (`float32`) aritmetiğiyle hesaplama yapar.
    1. `200` değerini tutan bir `uint8` tensör elemanına `100` eklemenin sayısal sonucunu tahmin edin ve tahmininizi kodda doğrulayın. Bu başa sarma davranışının neden gerçekleştiğini açıklayın ve `images` içindeki ilk görüntüyü tam sayı taşması olmadan $100$ yoğunluk düzeyi (üstten sınırlanmış veya türü yükseltilmiş olarak) nasıl aydınlatacağınızı gösterin.
    1. Bir IEEE 754 `float32` sayısı $24$ bitlik anlamlı kısım hassasiyeti ayırır. `float32` türünün $2^{24} = 16{,}777{,}216$ değerine kadar her ardışık tam sayıyı neden tam olarak temsil edebildiğini açıklayın ve `float32(2**24) + float32(1)` ifadesini değerlendirmenin sayıyı $16{,}777{,}216$ değerinde değiştirmeden bıraktığını kodda doğrulayın. Bir eğitim döngüsü işlenen toplam örnek veya belirteç sayısını `float32` türünde bir skaler sayaçta biriktirirse (her seferinde $1$ artırarak), kaç örnekten sonra sayaç tamamen donar ve bunun yerine hangi veri türü kullanılmalıdır?

<!--en:b7e3d5e9-->
4. [code] **Yerinde bileşke hesaplama.** ● Özdeş şekilli iki `float32` tensörü `A` ve `B` için yalnızca PyTorch'un yerinde metotlarını (`add_`, `div_`, `neg_`, `mul_`) veya `out=` anahtar sözcük argümanlarını kullanarak *hiçbir ara tensör ayırmadan* `(A + B) * (-A / 2)` ifadesini hesaplayın. `A.data_ptr()` ve `B.data_ptr()` adreslerinin değişmediğini ve nihai sonucun yerinde olmayan `(A + B) * (-A / 2)` ifadesiyle eşleştiğini doğrulayın. `A[:] = A + B` yazmanın sıfır geçici bellek ayırma koşulunu neden *sağlamayacağını* açıklayın.

    *Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problem 35 kaynağından uyarlanmıştır.*

<!--en:82846945-->
4. [code] **Yerinde bileşke hesaplama.** ● Özdeş şekilli iki `float32` dizisi `A` ve `B` için yalnızca yerinde artırımlı atama operatörleri olan `+=`, `*=` ve `/=` operatörlerini kullanarak *hiçbir ara dizi ayırmadan* `(A + B) * (-A / 2)` ifadesini hesaplayın. Nihai sonucun yerinde olmayan `(A + B) * (-A / 2)` ifadesiyle eşleştiğini doğrulayın ve `A[:] = A + B` yazmanın sıfır geçici bellek ayırma koşulunu neden *sağlamayacağını* açıklayın.

    *Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problem 35 kaynağından uyarlanmıştır.*

<!--en:1c47aae5-->
4. [code] **Yerinde bileşke hesaplama.** ● Sıradan TensorFlow tensörleri değişmez olduğundan her aritmetik operatör yeni bir tensör ayırır. Özdeş şekilli iki `float32` tensörü `A` ve `B` nesnelerini `tf.Variable` kapsayıcılarına sarın ve `assign`, `assign_add` ile ilgili değişken metotlarını kullanarak nihai sonuç iki değişkenden birinin içinde saklanacak biçimde `(A + B) * (-A / 2)` ifadesini hesaplayın. Hesaplamanızın her adımını listeleyin, anlık yürütme altında hangi adımların hâlâ geçici bir `Tensor` ayırdığını belirleyin ve `@tf.function` çizge derlemesi olmadan anlık yürütmenin bu geçici tensörleri neden ortadan kaldıramadığını açıklayın.

    *Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problem 35 kaynağından uyarlanmıştır.*

<!--en:75c3d141-->
4. [code] **Yerinde bileşke hesaplama ve derleyici kaynaştırması.** ● JAX dizileri değişmez olduğundan her anlık aritmetik işlem yeni bir dizi ayırır. `(A + B) * (-A / 2)` ifadesini bir `f(A, B)` Python fonksiyonunun içine yazın ve anlık değerlendirmenin kaç ara dizi oluşturduğunu sayın. Ardından `f` fonksiyonunu `jax.jit(f)` ile derleyin ve geriye kaç kaynaştırılmış çekirdek kaldığını görmek için `jax.jit(f).lower(A, B).compile().as_text()` aracılığıyla indirgenmiş HLO programını inceleyin. Bu derlenmiş yürütmeyi `A` üzerine yazan değişebilir bir NumPy yerinde gerçekleştirimiyle karşılaştırın: `jax.jit` hangi anlık ara bellek ayırmalarını otomatik olarak ortadan kaldırır ve derlenmiş fonksiyon (`donate_argnums` belirtilmedikçe) ne zaman hâlâ bir çıktı tamponu ayırır?

    *Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problem 35 kaynağından uyarlanmıştır.*

<!--en:3354eba6-->
5. [code] **Python döngüleri ile yayınlamanın karşılaştırılması.** ● $200$ elemanlı tek boyutlu bir `a` vektörü ve $300$ elemanlı tek boyutlu bir `b` vektörü verildiğinde, elemanları $d_{ij} = |a_i - b_j|$ olan $200 \times 300$ boyutlu ikili mutlak fark matrisi $D$ nesnesini hesaplamak istiyoruz.
    1. $D$ matrisini önce iç içe geçmiş iki Python `for` döngüsü kullanarak, ardından `a` vektörünü `(200, 1)` ve `b` vektörünü `(1, 300)` şekline getirdikten sonra tek bir yayınlamalı çıkarmayla hesaplayın. Her iki matrisin sayısal olarak uyuştuğunu doğrulayın, her yöntemin gerçek çalışma süresini ölçün ve hızlanma çarpanını raporlayın.
    1. Yayınlama `a` ve `b` girdilerini kopyalamaktan kaçınsa da $D$ çıktı matrisi yine bellekte oluşturulmak zorundadır. `a` ve `b` vektörlerinin her biri $10{,}000$ eleman içeriyorsa `float32` biçiminde $D$ matrisi kaç megabayt yer kaplar? Bu durum yayınlamalı dış işlemlerin tepe bellek ayak izi hakkında ne öğretir?

<!--en:04aaf7ed-->
[Tartışmalar](https://d2l.discourse.group/t/26)

<!--en:217ad141-->
[Tartışmalar](https://d2l.discourse.group/t/27)

<!--en:effab0b9-->
[Tartışmalar](https://d2l.discourse.group/t/187)

<!--en:0bdbb840-->
[Tartışmalar](https://d2l.discourse.group/t/17966)

<!--en:b99fff1d-->
Bitişik Bellek, Geometrik Görünümler ve Paralel Hesaplama Olarak Tensörler<br>**depolama tamponları · şekiller ve veri türleri · sıfır kopyalı görünümler · yayınlama · bellek denetimi**

<!--en:778c16ef-->
::: {.slide title="Neden Tensörler? Python İşaretçilerinden Paralel Çekirdeklere"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:14675fec-->
- **Yığın ölçeği:** 256 görüntülük tek bir Fashion-MNIST yığını ($28 \times 28$) $200{,}704$ piksel barındırır; modern ağlar her adımda milyarlarca parametreyi günceller.

<!--en:a173f09f-->
- **Python listeleri (`PyObject*`):** Dağınık 24 baytlık yığın kutularına giden 8 baytlık işaretçileri izlemek önbellek ıskalamalarına ve yorumlayıcı döngü ek yüküne yol açar.

<!--en:5d595ca8-->
- **Bitişik tensör tamponları:** Kutusuz değerler (`uint8`, `float32`, `bfloat16`) RAM/HBM içinde arka arkaya dizilerek tek bir vektörleştirilmiş CPU/GPU çekirdeğini ve autograd mekanizmasını besler.

<!--en:e0196559-->
::: {.slide title="Birleştirici Zihinsel Model: Depolama Tamponu + Üstveri Başlığı"}

<!--en:c5ccffef-->
[Sistem Bakışı]{.kicker}

<!--en:0b79e11b-->
Her tensör **1B bitişik bir depolama tamponunu** küçük bir **üstveri başlığıyla** (`shape`, `strides`, `offset`, `dtype`) eşleştirir:

<!--en:27b4502e-->
- **$O(1)$ adımlı görünümler** (`X[1:3]` dilimleri, devrik alma, $s_r = 0$ yayınlaması ve görünümlerin desteklendiği yerlerde bitişik `reshape`) *aynı* tampon üzerinde yeni bir başlık oluşturur.

<!--en:bba10d25-->
- **$O(N)$ bellek ayırmaları** (`X + Y`, toplama, maskeleme, `cat`) yepyeni bir tampon yazar.

<!--en:505a1df8-->
::: {.slide title="Eksenler, Mertebe ve Şekil"}

<!--en:d710c13a-->
[Geometri]{.kicker}

<!--en:649036ed-->
- **Mertebe** eksen sayısıdır; **şekil** her eksen uzunluğunu listeler; **büyüklük** ise bu uzunlukların çarpımıdır:
  - **0B skaler `()`** (örneğin $\mathcal{L}$ kaybı) $\;\to\;$ **1B vektör `(d,)`** (ek girdi $\mathbf{b}$) $\;\to\;$ **2B matris `(n, d)`** (ağırlıklar $\mathbf{W}$).
  - **4B görüntü yığını `(N, C, H, W)`:** çalışma örneğimiz olan `(256, 1, 28, 28)` şekilli Fashion-MNIST mini yığını $256 \times 1 \times 28 \times 28 = 200{,}704$ piksel tutar.

<!--en:0239f042-->
::: {.slide title="Tensör Oluşturma ve Üstverisini İnceleme"}

<!--en:e0590469-->
[Başlarken]{.kicker}

<!--en:78966a08-->
- `arange(n)`, tek bir bitişik tamponda $[0, 1, \ldots, n-1]$ şeklinde $n$ ardışık değerden oluşan 1B bir tensör ayırır.

<!--en:d5a67abd-->
- Herhangi bir modelde hata ayıklarken `.shape` (eksen uzunlukları) ve eleman sayısını (`.numel()` veya `.size`, her zaman $\prod_r d_r$ çarpımına eşittir) kontrol edin.

<!--en:4bb85d14-->
::: {.slide title="Veri Türleri Hassasiyeti, Aralığı ve Bellek Ayak İzini Denetler"}

<!--en:f7d5e909-->
[Veri Türleri]{.kicker}

<!--en:839cbf66-->
- **`float32` (4 B):** Ana ağırlıklar, gradyanlar ve kayıp indirgemeleri için varsayılan türdür (parametreler için $4\text{ GB} / 10^9$).

<!--en:2b63bbe6-->
- **`bfloat16` (2 B):** `float32` türünün 8 bitlik üssünü korurken (**aynı dinamik aralık**, taşmayı önler) Tensor Core matris çarpımları için HBM trafiğini yarıya indirir.

<!--en:95e43866-->
- **`uint8` (1 B) ve `int64` (8 B):** Sıkıştırılmış ham görüntü pikselleri ($0\ldots 255$) ve tam sınıf/belirteç indeksleri.

<!--en:c2465420-->
::: {.slide title="Deterministik Oluşturma ve Rastgele Ağırlık İlkleme"}

<!--en:1580e77b-->
[İlkleme]{.kicker}

<!--en:991cb1e8-->
- **Sabitler ve değişmez değerler:** `zeros` ve `ones` ek girdiler, dolgu maskeleri ve biriktiriciler için sabit tamponlar ayırır; Python listeleri küçük arama tabloları kurar.

<!--en:a87d0f07-->
- **Ağırlıklar neden rastgele olmalıdır:** Bir katmandaki tüm nöronlar özdeş ağırlıklarla başlasaydı her nöron bire bir aynı aktivasyonu hesaplar ve bire bir aynı gradyanı alırdı. $\mathcal{N}(0, 1)$ dağılımından örnekleme yapmak (`randn`) bu simetriyi kırar.

<!--en:b4a8e734-->
::: {.slide title="Tekrarlanabilir Rastgelelik: Tohumlar ve PRNG Durumu" except="jax"}

<!--en:0101bb1c-->
[Tekrarlanabilirlik]{.kicker}

<!--en:f9f8aa19-->
- Eğitim her aşamada rastgelelik kullanır: ağırlık ilkleme, mini yığın karıştırma, seyreltme maskeleri ve veri artırma.

<!--en:f73a242e-->
- Sözde rastgele sayı üreteçleri (PRNG'ler) deterministik durum makineleridir: **tohumu** sıfırlamak tekrarlanabilir deneyler için çekiliş dizisini bire bir yeniden üretir.

<!--en:3122909d-->
- **Küresel durum:** Çerçeve her çekilişte durumlu bir üreteci ilerletir; dolayısıyla tek bir tohum onu izleyen tüm diziyi sabitler.

<!--en:4a47b9ac-->
::: {.slide title="Tekrarlanabilir Rastgelelik: Tohumlar ve PRNG Durumu" only="jax"}

<!--en:0101bb1c-2-->
[Tekrarlanabilirlik]{.kicker}

<!--en:f9f8aa19-2-->
- Eğitim her aşamada rastgelelik kullanır: ağırlık ilkleme, mini yığın karıştırma, seyreltme maskeleri ve veri artırma.

<!--en:f73a242e-2-->
- Sözde rastgele sayı üreteçleri (PRNG'ler) deterministik durum makineleridir: **tohumu** sıfırlamak tekrarlanabilir deneyler için çekiliş dizisini bire bir yeniden üretir.

<!--en:0a430843-->
- **Açık durum:** JAX küresel bir üreteci ilerletmek yerine açık bir `PRNGKey` anahtarını böler; böylece paralel JIT kodu saf kalır.

<!--en:7bd087ed-->
::: {.slide title="Yeniden Şekillendirme Eksenleri Satır Öncelikli Sırada Yeniden Yorumlar"}

<!--en:ceb57638-->
[Yeniden Şekillendirme]{.kicker}

<!--en:6b7323fd-->
- `x.reshape(3, 4)`, 12 elemanı yerinden oynatmadan `(12,)` şeklini `(3, 4)` şekliyle değiştirir (**satır öncelikli sıra**: sütun adımı $1$, satır adımı $4$).

<!--en:3e65fa0e-->
- Bitişik değişebilir tensörlerde `reshape` yalnızca şekil/adım üstverisini $O(1)$ zamanda günceller (yalnızca adımlar bitişik olmadığında veya arka uç kopyaladığında yeni kopya ayırır).

<!--en:bdd8106a-->
::: {.slide title="Otomatik Boyut Çıkarımı (-1) ve Tekil Eksenler"}

<!--en:d6fe8036-->
[İş Hatlarında Yeniden Şekillendirme]{.kicker}

<!--en:89bad67a-->
- **`-1` ile düzleştirme:** `images.reshape(256, -1)` satır uzunluğunu $\textrm{size}/256 = 784$ olarak çıkarır; `reshape(-1, 784)` ise bunun yerine yığın büyüklüğünü çıkarır ve böylece daha küçük bir son yığında da sorunsuz çalışır.

<!--en:7f97f90a-->
- **Tekil eksenler (`None` / `squeeze`):** `None`, yığınlama veya yayınlama için 1 uzunluklu bir eksen ekler; `squeeze` ise 1 uzunluklu eksenleri kaldırır.

<!--en:f77a7fcb-->
::: {.slide title="İndeksleme ve Dilimleme: Mertebe Düşürme ve Mertebe Koruma"}

<!--en:ba434d5c-->
[Alt Küme Seçimi]{.kicker}

<!--en:ed229995-->
- **Tam sayı indeksleme bir ekseni daraltır** (mertebe 1 düşer): `X[-1]` son satırı 1B bir vektör `(4,)` olarak döndürür; `images[0]` tek bir görüntüyü `(1, 28, 28)` olarak döndürür.

<!--en:e04a7045-->
- **Dilimleme (`start:stop`) ekseni korur** (mertebe değişmez): `X[1:3]`, 1. ve 2. satırları `(2, 4)` matris görünümü olarak döndürür; `images[:32]` ise 32 görüntülük bir alt yığın alır.

<!--en:0dfef9e5-->
::: {.slide title="Kavram Kontrolü: Şekilleri ve Sıfır Kopyalı Görünümleri Tahmin Etme"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:68661989-->
`(256, 1, 28, 28)` şekilli `images` verildiğinde her ifadenin çıktı şeklini ve bellek davranışını tahmin edin:

<!--en:ed758382-->
1. `images[5]` ile `images[5:6]` karşılaştırması

<!--en:d73dba95-->
3. 100 görüntülük `(100, 1, 28, 28)` şekilli bir son dönem yığınında `images.reshape(256, -1)` ile `images.reshape(-1, 784)` karşılaştırması

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:e6c6443f-->
1. `images[5]` şekli **`(1, 28, 28)`** olur (eksen 0 kaldırılır); `images[5:6]` şekli ise **`(1, 1, 28, 28)`** olur (eksen 0, uzunluk 1 olarak bırakılır). Her ikisi de $O(1)$ sıfır kopyalı görünümdür.

<!--en:d23bfc02-->
2. **`(64, 1, 14, 14)`**: uzamsal adımları iki katına çıkararak 64 görüntüyü ve her ikinci satır/sütunu alır; yine adımlı bir dilimdir.

<!--en:3e40284d-->
3. `reshape(256, -1)` **hata verir** ($100 \times 784$ çarpımı 256 sayısına bölünemez); `reshape(-1, 784)` ise güvenli biçimde **`(100, 784)`** şeklini çıkarır.

<!--en:8232a43c-->
::: {.slide title="Makine Öğrenmesinde Tam Sayı Toplama ve Boole Maskeleme"}

<!--en:cd8888c4-->
[Seçici İndeksleme]{.kicker}

<!--en:e50cf724-->
- **Tam sayı toplama:** Satır ve sütun indekslerini eşleştirir; çapraz entropide örnek başına gerçek sınıf puanını çekmek için kullanılır.

<!--en:be526d20-->
- **Maske ve `where`:** Maskeleme eşleşenleri **1B bir vektöre** daraltırken, `where(mask, X, 0)` ReLU ve dikkat maskeleri için 2B şekli korur.

<!--en:be62489c-->
::: {.slide title="Görünümler ve Değişebilirlik: Yeniden Şekillendirilmiş Tensör Üzerinden Yazma" only="pytorch"}

<!--en:d1c95dc0-->
[Görünümler ve Değiştirme]{.kicker}

<!--en:5a15ccae-->
- `X = x.reshape(3, 4)`, `x` vektörünün depolama tamponunu paylaşan bir **görünüm** olduğundan `X[1, 2] = 17` ifadesi $1 \times 4 + 2 = 6$ konumuna yerinde yazar ve `x[6]` değerini de `17` olarak değiştirir.

<!--en:fb7c25e6-->
::: {.slide title="Değişebilir Tensörlerde Yerinde Atama" only="mxnet"}

<!--en:d1c95dc0-2-->
[Görünümler ve Değiştirme]{.kicker}

<!--en:a8143282-->
- `=` solunda indeksleme yapmak `X` depolama tamponunun içindeki elemanların üzerine yazar (`X[1, 2] = 17`, `X[:2, :] = 12`). MXNet içinde `reshape` tamponu kopyalar, bu yüzden `x` değişmeden kalır.

<!--en:53369b52-->
::: {.slide title="Fonksiyonel Saflık: JAX İçinde Değişmez Diziler ve .at[].set()" only="jax"}

<!--en:d1c95dc0-3-->
[Görünümler ve Değiştirme]{.kicker}

<!--en:41758b1c-->
- XLA derleyicisinin saf fonksiyonları güvenle kaynaştırıp türevini alabilmesi için JAX dizileri **değişmezdir**. Güncellemeler `X.at[1, 2].set(17)` ve `X.at[:2, :].set(12)` kullanır (`@jax.jit` içinde yerinde tampon yeniden kullanımına derlenir).

<!--en:52115b36-->
::: {.slide title="Değişmez Tensörler ve Değişebilir tf.Variable Durumu" only="tensorflow"}

<!--en:d1c95dc0-4-->
[Görünümler ve Değiştirme]{.kicker}

<!--en:152e6e79-->
- TensorFlow içinde `tf.Tensor` değerleri **değişmezdir**; buna karşılık eğitilebilir parametreler `.assign(...)` aracılığıyla yerinde güncellenen değişebilir **`tf.Variable`** kapsayıcılarında yaşar.

<!--en:8ab2a5ef-->
::: {.slide title="Vektörleştirilmiş Eleman Bazında İşlemler ve Tür Yükseltme" except="tensorflow"}

<!--en:4823693b-->
[Eleman Bazında Hesaplama]{.kicker}

<!--en:7fbbfad7-->
- Skaler operatörler (`+`, `-`, `*`, `/`, `**`, `exp`) eleman eleman uygulanır: $c_i = f(x_i, y_i)$. `x * y` işleminin bir matris çarpımı değil, **Hadamard çarpımı** $\mathbf{x} \odot \mathbf{y}$ olduğuna dikkat edin.

<!--en:286a156e-->
- **Tür yükseltme:** `uint8` türündeki `images` piksellerini `255` değerine bölmek çıktıyı $[0, 1]$ aralığında `float32` türüne ($0.8\text{ MB}$) yükselterek gradyan hesabına hazır hale getirir.

<!--en:74d3ac75-->
::: {.slide title="Vektörleştirilmiş Eleman Bazında İşlemler ve Tür Yükseltme" only="tensorflow"}

<!--en:4823693b-2-->
[Eleman Bazında Hesaplama]{.kicker}

<!--en:7fbbfad7-2-->
- Skaler operatörler (`+`, `-`, `*`, `/`, `**`, `exp`) eleman eleman uygulanır: $c_i = f(x_i, y_i)$. `x * y` işleminin bir matris çarpımı değil, **Hadamard çarpımı** $\mathbf{x} \odot \mathbf{y}$ olduğuna dikkat edin.

<!--en:947549d3-->
::: {.slide title="Vektörleştirilmiş Eleman Bazında İşlemler ve Tür Yükseltme (Devamı)" only="tensorflow"}

<!--en:4823693b-3-->
[Eleman Bazında Hesaplama]{.kicker}

<!--en:286a156e-2-->
- **Tür yükseltme:** `uint8` türündeki `images` piksellerini `255` değerine bölmek çıktıyı $[0, 1]$ aralığında `float32` türüne ($0.8\text{ MB}$) yükselterek gradyan hesabına hazır hale getirir.

<!--en:0324c883-->
::: {.slide title="Boole Karşılaştırmaları ve Eksen İndirgemeleri"}

<!--en:e2594c05-->
[Karşılaştırmalar ve İndirgemeler]{.kicker}

<!--en:7e7d5d4b-->
- **Eleman bazında karşılaştırmalar** (`x == y`, `x < y`, `x >= y`) bire bir aynı şekilde bir Boole maske tensörü döndürür.

<!--en:c3244691-->
- **İndirgemeler** (`sum`, `mean`, `max`) bir veya tüm eksenler boyunca toplulaştırma yapar; tüm eksenleri indirgemek **0B bir skaler tensör** `()` verir.

<!--en:cb3e043e-->
- **Tek çağrıda yığın doğruluğu:** `True` değeri `1` ve `False` değeri `0` sayıldığından `(predictions == labels).sum()` döngü olmadan doğru tahminleri sayar.

<!--en:0d66d82d-->
::: {.slide title="Yayınlama: Belleği Kopyalamadan Sanal Çoğaltma"}

<!--en:f09f2998-->
[Yayınlama]{.kicker}

<!--en:59a838df-->
İki şekil farklı olduğunda **yayınlama**, 1 uzunluklu eksenleri iki adımda hizalar ve sanal olarak genişletir:

<!--en:ae8e9fd0-->
1. **Şekilleri sağdan hizalayın** ve düşük mertebeli tensörün soluna `1` uzunluklu eksenler ekleyin: `(3, 4)` ve `(4,)` şekilleri `(3, 4)` ve `(1, 4)` olarak hizalanır.

<!--en:f9ea115e-->
2. **Eşleştirin veya uzatın:** Her eksende uzunluklar eşleşmeli ya da içlerinden biri `1` olmalıdır.

<!--en:d681743b-->
**Sıfır kopya hilesi:** 1 uzunluklu bir ekseni $n$ uzunluğuna uzatmak onun **adım değerini `0`** yapar; böylece çekirdek veriyi kopyalamadan aynı bellek adresini $n$ kez okur.

<!--en:7233882f-->
::: {.slide title="Yayınlama Ne Zaman Başarısız Olur ve Ne Zaman Sessiz Hatalar Üretir?"}

<!--en:bafd8aa9-->
[Yayınlama Tuzakları]{.kicker}

<!--en:501f4648-->
- **Açık hata (`(3, 2)` + `(2, 3)`):** Sondaki $2 \neq 3$ eksenleri ne eşleşir ne de `1` değerine eşittir.

<!--en:ce8e1df9-->
- **Sessiz hata (`(B, 1)` − `(B,)` $\to$ `(B, B)`):** Sağdan hizalama `y: (B,)` vektörünü `(1, B)` olarak görür ve `y_hat - y` işlemini tüm $B^2$ ikili farka dönüştürür.

<!--en:3e6228b0-->
::: {.slide title="Tensörleri Birleştirme: Bitiştirme ve Üst Üste Dizme"}

<!--en:0fc2794e-->
[Tensörleri Birleştirme]{.kicker}

<!--en:fb823954-->
- **`concatenate` / `cat` *mevcut* bir eksen boyunca bitiştirir** (mertebe değişmez):
  - Eksen `axis=0` satırları üst üste dizer: $(3, 4) + (3, 4) \to (6, 4)$ (yığınları birleştirme).
  - Eksen `axis=1` sütunları bitiştirir: $(3, 4) + (3, 4) \to (3, 8)$ (öznitelikleri kaynaştırma).

<!--en:6017a4db-->
- **`stack` *yeni* bir eksen oluşturur** (mertebe $+1$): iki $(3, 4)$ matrisi üst üste dizmek `axis=0` üzerinde $(2, 3, 4)$ veya `axis=2` üzerinde $(3, 4, 2)$ verir.

<!--en:64e7e7df-->
::: {.slide title="Bellek Ayırmayı Denetleme: Yeniden Bağlama ve Yerinde Güncellemeler" except="jax,tensorflow"}

<!--en:19590d36-->
[Bellek Verimliliği]{.kicker}

<!--en:76991d5c-->
- **Yeniden bağlama (`Y = Y + X`):** `Y + X` toplamını **yeni bir tamponda** değerlendirir ve `Y` adını yeniden bağlar (`id(Y)` değişir; $10^9$ adet `float32` parametrede her geçici tensör $4\text{ GB}$ bellek tüketir).

<!--en:f841321d-->
- **Yerinde güncelleme (`Z[:] = X + Y` veya `X += Y`):** Doğrudan mevcut tampona yazar (`id` değişmez). Optimize edici adımları için kullanın; geri gradyanlar için gereken aktivasyonlarda kesinlikle kullanmayın.

<!--en:071fb042-->
::: {.slide title="Bellek Ayırmayı Denetleme: Değişkenler ve Değişmez Tensörler" only="tensorflow"}

<!--en:19590d36-2-->
[Bellek Verimliliği]{.kicker}

<!--en:d8d48069-->
- **Değişmez `tf.Tensor` (`Y = Y + X` veya `X += Y`):** Yeni bir tampon ayırır ve Python adını yeniden bağlar (`id` değişir).

<!--en:a24d3272-->
- **Değişebilir `tf.Variable` (`Z.assign(X + Y)`):** Eğitilebilir parametre tamponlarını ikinci bir kopya ayırmadan yerinde günceller.

<!--en:c2b4ad60-->
::: {.slide title="Bellek Ayırmayı Denetleme: Değişmez Diziler ve XLA Tampon Yeniden Kullanımı" only="jax"}

<!--en:19590d36-3-->
[Bellek Verimliliği]{.kicker}

<!--en:b0429661-->
- Anlık Python kipinde hem `Y = Y + X` hem de `X += Y` yeni bir JAX dizisi ayırır ve adı yeniden bağlar (`id` değişir).

<!--en:eb305b4f-->
- **`@jax.jit`** içinde XLA derleyicisi işlemleri kaynaştırır ve eski değerler artık canlı olmadığında **girdi tamponlarını otomatik olarak bağışlar/yeniden kullanır**.

<!--en:70aaa0df-->
::: {.slide title="NumPy ve Python Skalerleriyle Sıfır Kopyalı Birlikte Çalışabilirlik" only="pytorch"}

<!--en:401c0022-->
[Ekosistem Köprüsü]{.kicker}

<!--en:a0f317d9-->
- **Paylaşılan CPU tamponu (`X.numpy()` / `torch.from_numpy(A)`):** Aynı bitişik RAM tamponunu paylaşır (**sıfır kopya**); dolayısıyla `A` dizisini değiştirmek `X` ve `B` tensörlerini de değiştirir.

<!--en:d54609f6-->
- **Skaler çıkarma (`.item()`, `float()`):** 1 elemanlı bir tensörü Python sayısına dönüştürür (GPU-CPU eşzamanlama engeli tetikler, bu yüzden kayıtları belirli aralıklarla alın).

<!--en:16897b32-->
::: {.slide title="Çerçeve-NumPy Sınırını Geçme ve Skaler Çıkarma" only="mxnet,tensorflow"}

<!--en:401c0022-2-->
[Ekosistem Köprüsü]{.kicker}

<!--en:064f5956-->
- **NumPy dizisine dönüştürme (`X.asnumpy()` / `X.numpy()`):** Çizim, pandas veya SciPy için tamponu bağımsız bir NumPy `ndarray` nesnesine kopyalar (`A` dizisini değiştirmek `X` ve `B` tensörlerini değiştirmez).

<!--en:0d9ad65e-->
- **Skaler çıkarma (`.item()`, `float()`, `int()`):** 1 elemanlı bir tensörü Python skalerine çeker (kuyruktaki GPU çekirdeklerinin bitmesini bekler).

<!--en:ab9b3cc5-->
::: {.slide title="JAX İçinde Sıfır Kopyalı Salt Okunur NumPy Görünümleri ve Skaler Çıkarma" only="jax"}

<!--en:401c0022-3-->
[Ekosistem Köprüsü]{.kicker}

<!--en:5dedeced-->
- **`jax.device_get(X)` / `np.asarray(X)`:** Bir JAX dizisini NumPy `ndarray` nesnesine dönüştürür. CPU üzerinde belleği paylaşabileceği için JAX değişmezliği korumak adına NumPy görünümünü **salt okunur** olarak işaretler.

<!--en:95f44065-->
- **Skaler çıkarma (`.item()`, `float()`, `int()`):** 1 elemanlı bir diziyi Python sayısına çeker (ana bilgisayar ile aygıtı eşzamanlar).

<!--en:a3bc587f-->
::: {.slide title="Özet: Üstveri Görünümleri ve Bellek Ayırmaları"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:821bd817-->
| İşlem | Örnek | Çıktı şekli | Bellek davranışı | Derin öğrenmedeki birincil rolü |

<!--en:d027a570-->
| **Yeniden şekillendirme / düzleştirme** | `images.reshape(-1, 784)` | `(256, 784)` | **Görünüm** (bitişikse $O(1)$) veya kopya | 4B uzamsal tensörleri 2B doğrusal katmanlara bağlama |

<!--en:e68a7ecb-->
| **Dilimleme / adımlama** | `images[:32]`, `X[1:3]` | `(32, 1, 28, 28)` | **Sıfır kopyalı görünüm** ($O(1)$) | Mikro yığınlama, kırpma, adımlı alt örnekleme |

<!--en:52cb6a1e-->
| **Yayınlama** | `X + b` (`(3, 4) + (4,)`) | `(3, 4)` | **Sanal adım $= 0$** | Kanal başına ek girdiler, yığın normalleştirmesi |

<!--en:3a95cfc1-->
| **Toplama / maskeleme** | `X[rows, cols]`, `X[mask]` | `(3,)`, `(k,)` | **Yeni tampon** ($O(k)$ kopya) | Çapraz entropi hedef log-olasılıkları, süzme |

<!--en:e4936183-->
| **Uç uca ekleme / üst üste dizme** | `cat([X, Y], 0)`, `stack` | `(6, 4)`, `(2, 3, 4)` | **Yeni tampon** ($O(N)$ kopya) | Öznitelik kaynaştırma (`axis=1`), mini yığın kurma |

<!--en:32b5a32e-->
| **Yerinde güncelleme** | `X += Y`, `Z[:] = X + Y` | Değişmez | **Tamponu yeniden kullanır** | Optimize edici parametre adımları ($W \leftarrow W - \eta \nabla \mathcal{L}$) |
