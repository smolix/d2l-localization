<!--en:5a7d784a-->
# Doğrusal Cebir

<!--en:a2ee5897-->
Bir görüntü mini yığınını $255$ değerine bölmek her pikseli tek başına yeniden ölçekler; oysa kestirimci bir model yüzlerce veya binlerce girdi özniteliğini tek bir kararda birleştirmelidir. *Doğrusal cebir* bu tür ağırlıklı birleşimlerin matematiksel dilidir; tüm bir katmanın mini yığın üzerindeki ileri geçişini tek ve özlü bir denklemle ifade etmemize ve çıktı şekli ile kayan nokta maliyetini önceden okumamıza olanak tanır.

<!--en:461edbe0-->
$28 \times 28$ boyutlu gri tonlamalı giysi görüntülerini (:numref:`chap_classification`) $10$ kategoriye ayıran doğrusal bir görüntü sınıflandırıcısını ele alalım. Her fotoğrafı düzleştirmek $28 \times 28 = 784$ piksel verir. Düzleştirilmiş $256$ görüntüden oluşan bir mini yığını $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ veri matrisinin satırları olarak üst üste dizmek, $10$ kategorinin her birine ait $784$ ağırlığı $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ matrisinin sütunları olarak düzenlemek ve $10$ kategori kaydırmasını $\mathbf{b} \in \mathbb{R}^{10}$ vektöründe toplamak (toplamda $7{,}850$ parametre), mini yığın genelindeki tüm $256 \times 10 = 2{,}560$ kategori puanını şu ifadeyle verir:

<!--en:81a6ff34-->
burada $\mathbf{b}$ vektörü yayınlama (broadcasting) yoluyla her satıra eklenir (:numref:`fig_la_matmul`).

<!--en:937a7676-->
![256 görüntü ve 10 kategoriden oluşan bir mini yığın için doğrusal bir sınıflandırıcının puanları. $\mathbf{X}$ matrisinin $i$. satırı $i$. görüntüyü, $\mathbf{W}$ matrisinin $j$. sütunu $j$. kategorinin ağırlıklarını tutar ve ikisi $o_{ij}$ puanında buluşur.](../img/linear-algebra-matmul.svg)

<!--en:d4361331-->
Bu bölümde skalerler, vektörler, matrisler ve tensörlerden başlayarak indirgemeler, nokta çarpımları ve matris çarpımları üzerinden $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ ifadesine ulaşıyor ve bölümü *normlar* ile *özdeğerler* konularıyla tamamlıyoruz (gösterim kuralları :numref:`chap_notation` içinde özetlenmiştir).

<!--en:2a9f53fc-->
## Skalerler, Vektörler, Matrisler ve Tensörler

<!--en:c7b8c99c-->
:numref:`sec_ndarray` içinde $0^\textrm{th}$, $1^\textrm{st}$, $2^\textrm{nd}$ ve $4^\textrm{th}$ mertebeden dizileri zaten oluşturup yeniden şekillendirmiştik; burada her mertebeyi (kodda `ndim`) standart matematiksel adı ve gösterimiyle eşleştiriyoruz.

<!--en:3899e623-->
### Skalerler

<!--en:3968eed2-->
Tekil sayılara *skaler* adı verilir ve sıradan küçük eğik harflerle ($x, y, z$) gösterilir. $x \in \mathbb{R}$ yazmak $x$ değişkeninin bir gerçel sayı olduğunu belirtir. Kodda bir skaler, boş `()` şekline sahip $0^\textrm{th}$ mertebeden bir tensördür:

<!--en:c5566523-->
### Vektörler

<!--en:051856e6-->
Bir *vektör*, skalerlerden (*elemanlarından* veya *bileşenlerinden*) oluşan sabit uzunluklu tek boyutlu bir dizidir ve kalın küçük harflerle ($\mathbf{x}, \mathbf{y}, \mathbf{w}$) gösterilir. Varsayılan olarak *sütun vektörü* kabul edilen $n$ boyutlu bir gerçel vektör için $\mathbf{x} \in \mathbb{R}^n$ yazarız:

<!--en:51083aca-->
veya satır içinde $\mathbf{x} = (x_1, \ldots, x_n)$ biçiminde gösteririz. Kodda bir vektör $1^\textrm{st}$ mertebeden bir tensördür:

<!--en:ccce12fe-->
Matematiksel gösterim 1 tabanlı indeksleme ($x_1, \ldots, x_n$) kullanırken Python 0 tabanlı indeksleme kullanır; dolayısıyla üçüncü bileşen $x_3$ değerine `x[2]` ile erişilir:

<!--en:4a1cb6f9-->
Bir vektörün *boyutluluğu* olan $n$ (bileşen sayısı), Python'un yerleşik `len(x)` fonksiyonuyla veya 1 elemanlı `x.shape` şekil demetindeki tek eleman olarak döndürülür:

<!--en:4d0ee512-->
"Boyut" sözcüğü günlük dilde gevşek kullanıldığında oluşabilecek karışıklığı önlemek için bir tensörün eksen sayısına *mertebe* (`ndim`), bir vektörün bileşen sayısına ise *boyutluluk* adını ayırıyoruz.

<!--en:ffb9bb37-->
### Matrisler

<!--en:12b176ce-->
*Matrisler*, kalın büyük harflerle ($\mathbf{A}, \mathbf{X}, \mathbf{W}$) gösterilen $2^\textrm{nd}$ mertebeden tensörlerdir. $\mathbf{A} \in \mathbb{R}^{m \times n}$ yazmak, $i$. satır ve $j$. sütundaki elemanı $a_{ij}$ olmak üzere $m$ satır ve $n$ sütunu ifade eder ($m = n$ olduğunda $\mathbf{A}$ *kare matristir*):

<!--en:5c7f3f90-->
Tablo verisi ve düzleştirilmiş mini yığın matrisleri $\mathbf{X} \in \mathbb{R}^{n \times d}$, her satırda bir örnek ve her sütunda bir öznitelik saklar. Aşağıda $2 \times 3$ boyutlu bir `A` matrisi oluşturuyoruz:

<!--en:fd02dfe6-->
Bir matrisin satırları ile sütunlarının yerini değiştirmek, $[\mathbf{A}^\top]_{ij} = a_{ji}$ elemanlarına sahip olan ve kodda `.T` ile erişilen $\mathbf{A}^\top \in \mathbb{R}^{n \times m}$ *devriğini* (transpozunu) verir:

<!--en:ca183af4-->
TensorFlow içinde `tf.transpose(A)` kullanın.

<!--en:1907be66-->
Bir kare matris $\mathbf{S} = \mathbf{S}^\top$ koşulunu sağlıyorsa (tüm $i, j$ için $s_{ij} = s_{ji}$) *simetriktir*:

<!--en:643e0fff-->
### Yüksek Mertebeli Tensörler

<!--en:0a1e06b5-->
Üç veya daha fazla eksenli tensörler tırnaksız (sans-serif) büyük harflerle ($\mathsf{X}, \mathsf{Y}, \mathsf{Z}$) gösterilir. Aşağıda elemanları $[0, 1]$ aralığında ve şekli $(256, 1, 28, 28)$ olan yapay bir dört boyutlu `images` görüntü mini yığını üretiyor ve iki boyutlu $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ matrisini oluşturmak üzere her görüntüyü düzleştiriyoruz:

<!--en:0311aff7-->
## Eleman Bazında İşlemler ve İndirgemeler

<!--en:0c83abb3-->
### Eleman Bazında İşlemler ve Hadamard Çarpımı

<!--en:cff3b51a-->
Özdeş şekilli iki $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{m \times n}$ matrisinin eleman bazındaki çarpımı, elemanları $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$ olan ve kodda `*` ile hesaplanan $\mathbf{A} \odot \mathbf{B}$ *Hadamard çarpımıdır*:

<!--en:73c269a9-->
### Eksenler Boyunca İndirgemeler

<!--en:6efc58b8-->
`.sum()` metoduna `axis=0` geçirmek sütun toplamlarından oluşan bir vektör ($\sum_{i=1}^m a_{ij}$) üretmek üzere satırlar üzerinden toplama yaparken, `axis=1` satır toplamlarından oluşan bir vektör ($\sum_{j=1}^n a_{ij}$) üretmek üzere sütunlar üzerinden toplama yapar; `axis` argümanını atlamak tüm elemanları toplar (:numref:`fig_la_reduce`):

<!--en:acbfb0a9-->
![$2 \times 3$ boyutlu bir matrisin indirgemeleri. Eksen 0 üzerinden toplamak sütun başına bir toplam, eksen 1 üzerinden toplamak ise satır başına bir toplam bırakır; indirgenen eksen şekilden kaybolur. `keepdims=True` ile satır toplamları $(2, 1)$ şeklini korur; böylece yayınlama onları üç sütun boyunca uzatır ve `A / sum_A` bölmesi her satırı toplamı 1 olacak biçimde ölçekler.](../img/linear-algebra-reduce-axes.svg)

<!--en:474bb3c2-->
### Yayınlama İçin İndirgenen Ekseni Koruma

<!--en:0e6ab631-->
`A` matrisinin (şekli `(2, 3)`) her satırını kendi satır toplamına göre normalleştirmek istediğimizde, sondaki $2$ ve $3$ boyutları çakıştığı için `A.sum(axis=1)` (şekli `(2,)`) ifadesi `(2, 3)` şekline karşı yayınlama yapamaz. `keepdims=True` geçirmek indirgenen ekseni $1$ uzunluğuyla korur ve `sum_A` tensörünün `(2, 1)` şekline sahip olmasını sağlar:

<!--en:8140f768-->
PyTorch hem `dim`/`keepdim` argümanlarını hem de NumPy takma adları olan `axis`/`keepdims` argümanlarını kabul eder.

<!--en:7ffcb41b-->
TensorFlow tensörlerinin `.sum` veya `.mean` metodu yoktur: bunların yerine `tf.reduce_sum(A, axis=1)` ve `tf.reduce_mean(X, axis=1)` kullanın.

<!--en:5519a55b-->
`sum_A` şekli `(2, 1)` olduğundan `A / sum_A` bölme işlemi her satır toplamını üç sütun boyunca yayınlar; böylece elde edilen $2 \times 3$ matrisin her satırının toplamı $1$ olur:

<!--en:0e6774b4-->
$256 \times 784$ boyutlu $\mathbf{X}$ mini yığınımızda piksel başına sütun ortalamalarını çıkarmak (`axis=0`, şekil `(784,)`) doğrudan yayınlama yaparken, görüntü başına satır ortalamalarını çıkarmak (`axis=1`) `keepdims=True` gerektirir (şekil `(256, 1)`):

<!--en:f4df3712-->
Dikkat: $\mathbf{X}$ matrisi tesadüfen kare ($784 \times 784$) olursa `X - X.mean(axis=1)` ifadesinde `keepdims=True` argümanını unutmak hiçbir hata vermez ve sessizce her görüntünün $j$. sütunundan $j$. görüntünün ortalamasını çıkarır (Alıştırma :exref:`ex_linear-algebra-shape-prediction`).

<!--en:a7d9b6e0-->
## Çarpımlar

<!--en:e3d2789e-->
### Nokta Çarpımları

<!--en:7ffcd610-->
İki $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$ vektörü verildiğinde bunların *nokta çarpımı* (veya *iç çarpımı*) $\mathbf{x}^\top \mathbf{y}$ ($\langle \mathbf{x}, \mathbf{y} \rangle$ biçiminde de yazılır), karşılıklı elemanların çarpımlarını toplar:

<!--en:d52c7195-->
Kodda tek boyutlu iki `x` ve `y` vektörünün nokta çarpımını doğrudan çerçevenin `dot` fonksiyonuyla hesaplarız:

<!--en:c060483d-->
TensorFlow bu işlemi `tf.tensordot(x, y, axes=1)` ile hesaplar.

<!--en:0c4b0fe5-->
Eşdeğer olarak `x * y` ifadesini eleman bazında çarpıp elde edilen çarpımları `sum` ile toplayabiliriz ($\mathbf{y} = \mathbf{1}$ olduğunda $\sum_i x_i = 0 + 1 + 2 = 3$ döndürür):

<!--en:ca72f865-->
### Matris-Vektör Çarpımları

<!--en:d2aaa11d-->
$\mathbf{A} \in \mathbb{R}^{m \times n}$ matrisini $m$ adet $\mathbf{a}_1^\top, \ldots, \mathbf{a}_m^\top \in \mathbb{R}^n$ satır vektörüne böldüğümüzde, $\mathbf{x} \in \mathbb{R}^n$ ile yapılan $\mathbf{A}\mathbf{x}$ *matris-vektör çarpımı* satır nokta çarpımlarından oluşan $m$ elemanlı vektördür (:numref:`fig_la_matvec`):

<!--en:b9b0d86b-->
![$\mathbf{A}\mathbf{x}$ matris-vektör çarpımı $\mathbf{A}$ matrisinin her satırı için bir nokta çarpımı alır; dolayısıyla $2\times3$ boyutlu bir matris 3 uzunluğundaki bir vektörü 2 uzunluğundaki bir vektöre eşler. İlk satır $0 \cdot 0 + 1 \cdot 1 + 2 \cdot 2 = 5$ sonucunu verir.](../img/linear-algebra-matvec.svg)

<!--en:6932d4c5-->
Python'da `@` ara operatörü hem matris-vektör hem de matris-matris çarpımlarını hesaplar:

<!--en:eae97a09-->
TensorFlow içinde `@` operatörü iki boyutlu matrisler gerektirir; bu nedenle matris-vektör çarpımları `tf.linalg.matvec(A, x)` kullanır:

<!--en:4376ef49-->
Sütun bazında bakıldığında $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j (\mathbf{A}\mathbf{e}_j)$, $\mathbf{A}$ matrisinin sütunlarının doğrusal bir birleşimidir; burada $j^\textrm{th}$ sütun olan $\mathbf{A}\mathbf{e}_j$, $j^\textrm{th}$ standart taban vektörü $\mathbf{e}_j$ elemanının görüntüsüdür. $\mathbb{R}^2$ uzayında $2 \times 2$ boyutlu bir matris, $\mathbf{e}_1, \mathbf{e}_2$ tarafından gerilen birim kareyi kendi sütunlarının gerdiği paralelkenara eşler (:numref:`fig_la_maps`).

<!--en:329f7bbe-->
![$2 \times 2$ boyutlu bir matris birim kareyi (kesikli çizgi) kendi $\mathbf{A}\mathbf{e}_1$ ve $\mathbf{A}\mathbf{e}_2$ sütunlarının gerdiği paralelkenara eşler. Soldan sağa: $90^\circ$ döndürme, $\mathbf{e}_1$ boyunca 2 ve $\mathbf{e}_2$ boyunca $1/2$ oranında ölçekleme ve kesme dönüşümü.](../img/mdl-prelim-linear-maps.svg)

<!--en:0ecd0b86-->
### Matris-Matris Çarpımları

<!--en:9c0abb6f-->
$\mathbf{A} \in \mathbb{R}^{m \times k}$ ve $\mathbf{B} \in \mathbb{R}^{k \times n}$ verildiğinde bunların $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$ matris çarpımının $(i, j)$ elemanı, $\mathbf{A}$ matrisinin $i$. satırı ile $\mathbf{B}$ matrisinin $j$. sütununun nokta çarpımına eşittir:

<!--en:32fdda9b-->
Artık $256 \times 784$ boyutlu `X` mini yığını üzerinde 10 sınıflı $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ doğrusal sınıflandırıcımızı değerlendirebilir ve eksen $1$ boyunca `argmax` aracılığıyla her görüntünün en yüksek puanlı kategorisini seçebiliriz:

<!--en:38effaa7-->
$m \times k$ boyutlu bir matrisi $k \times n$ boyutlu bir matrisle çarpmak $k$ uzunluğunda $mn$ nokta çarpımı hesaplar ve $\approx 2mkn$ FLOP maliyeti doğurur (`X @ W` için $2 \times 256 \times 784 \times 10 \approx 4 \times 10^6$ FLOP veya iki $n \times n$ matris için yalnızca $3n^2$ bellek elemanına karşılık $2n^3$ FLOP; bkz. :numref:`chap_performance`). Doğrusal cebir boyunca iki özel kare matris sürekli karşımıza çıkar: her vektörü değiştirmeden bırakan ($\mathbf{I}\mathbf{x} = \mathbf{x}$) *birim matris* $\mathbf{I} \in \mathbb{R}^{n \times n}$ (ana köşegende $1$ değerleri ve diğer her yerde $0$ değerleri) ile tersinir bir $\mathbf{A}$ matrisinin $\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$ koşuluyla tanımlanan $\mathbf{A}^{-1}$ *tersi* (:numref:`subsec_mdl-inverses`).

<!--en:7e144df5-->
İlerleyen modeller, mini yığındaki her örnek için bir tane olmak üzere üst üste dizilmiş bir matris grubunun tamamını tek seferde çarpar. `@` operatörü bu işlemi döngü olmadan yapar: ikiden fazla eksenli tensörlerde son iki eksen boyunca çarpma yapar ve baştaki eksenler üzerinden yayınlar (:numref:`subsec_broadcasting`). `@` operatörünün uymadığı yerlerde `einsum`, :eqref:`eq_matmul` içindeki toplamı indeks indeks açıkça yazmamıza olanak tanır.
`'bil,lj->bij'` dizgesi her çarpanın ve sonucun eksenlerini adlandırır; sonuçta yer almayan indeks (burada `l`) üzerinden toplama yapılır. `A` matrisinin üç katını üst üste diziyor ve hepsini `B` ile çarpıyoruz:

<!--en:de5eb4a1-->
Sonuç, dizideki her matris için bir tane olmak üzere üç adet $2 \times 4$ çarpım tutar ve `einsum` her elemanda `@` ile bire bir uyuşur.

<!--en:5c071cc4-->
## Normlar

<!--en:9cdebe33-->
*Normlar* bir vektörün veya matrisin büyüklüğünü ölçer; makine öğrenmesinde hem *kayıp fonksiyonları* ($\hat{\mathbf{y}} - \mathbf{y}$ tahmin hatasını ölçerek) hem de *düzenlileştirme cezaları* (ağırlık büyüklüğünü kısıtlayarak) olarak görev yapar.

<!--en:5343bea0-->
### Öklid Uzunluğu ve Açı

<!--en:b17eba08-->
Bir $\mathbf{x} \in \mathbb{R}^n$ vektörünün *$\ell_2$ normu* (veya *Öklid normu*) şöyledir:

<!--en:fc956649-->
ve çoğu zaman kısaca $\|\mathbf{x}\|$ biçiminde yazılır. Aralarında $\theta$ açısı bulunan iki düzlemsel $\mathbf{x}, \mathbf{y}$ vektörü için $\|\mathbf{x} - \mathbf{y}\|^2 = \|\mathbf{x}\|^2 + \|\mathbf{y}\|^2 - 2\|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ kosinüs teoremini $(\mathbf{x} - \mathbf{y})^\top(\mathbf{x} - \mathbf{y}) = \|\mathbf{x}\|^2 - 2\mathbf{x}^\top\mathbf{y} + \|\mathbf{y}\|^2$ çift doğrusal açılımıyla eşitlemek şunu verir (:numref:`fig_la_dot`):

<!--en:9894b2b0-->
Keyfi $d$ boyutunda sıfırdan farklı vektörler arasındaki *kosinüs benzerliğini* tanımlamak için :eqref:`eq_dot_cos` bağıntısını tersten okuruz:

<!--en:a0f8c0a5-->
bu büyüklük yalnızca yöne bağlıdır ve $+1$ (aynı yönlü) değerinden $0$ (dik) üzerinden $-1$ (zıt yönlü) değerine kadar uzanır (:numref:`fig_la_cosine`).

<!--en:86550ed3-->
![$\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ nokta çarpımı, $\mathbf{x}$ uzunluğu ile $\mathbf{y}$ vektörünün $\mathbf{x}$ üzerinden geçen doğruya izdüşümünün işaretli $\|\mathbf{y}\|\cos\theta$ uzunluğunun çarpımıdır.](../img/linear-algebra-dot.svg)

<!--en:c8ee7197-->
![Aralarında $\theta$ açısı bulunan iki birim vektör: nokta çarpımları $\cos\theta$ değerine eşittir ve $1$ (aynı yönlü) ile $0$ (dik açılı) üzerinden $-1$ (zıt yönlü) arasında değişir.](../img/mdl-prelim-cosine.svg)

<!--en:d016a4b3-->
*Cauchy-Schwarz eşitsizliği* $|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|\|\mathbf{y}\|$ bağıntısını (dolayısıyla $\cos\theta \in [-1, 1]$ aralığını) güvence altına alır: birim $\mathbf{u} = \mathbf{x}/\|\mathbf{x}\|$ ve $\mathbf{v} = \mathbf{y}/\|\mathbf{y}\|$ vektörleri için $0 \leq \|\mathbf{u} \mp \mathbf{v}\|^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ açılımı $|\mathbf{u}^\top\mathbf{v}| \leq 1$ sonucunu verir.

<!--en:b97a9d32-->
### $\ell_1$, $\ell_p$ ve Frobenius Normları

<!--en:9ffe2932-->
*$\ell_1$ normu* (veya *Manhattan uzaklığı*) bileşenlerin mutlak değerlerini toplar (:numref:`fig_la_norms`):

<!--en:1f37d52b-->
![$\mathbf{x}$ vektörünün $\ell_2$ normu $\mathbf{x}$ noktasına giden düz yolun uzunluğudur; $\ell_1$ normu ise ızgara boyunca giden yolun uzunluğudur.](../img/linear-algebra-norms.svg)

<!--en:626727cd-->
$\ell_2$ normu bileşenlerin karesini alırken $\ell_1$ normu almadığından, $\ell_1$ kaybı büyük aykırı hatalara karşı daha dayanıklıdır ve $\ell_1$ ağırlık cezaları ağırlıkları tam sıfıra iter (seyreklik). Her ikisi de $p \to \infty$ iken $\|\mathbf{x}\|_\infty = \max_i |x_i|$ olan $\|\mathbf{x}\|_p = (\sum_{i=1}^n |x_i|^p)^{1/p}$ ($p \geq 1$) *$\ell_p$ normları* ailesine aittir. Geçerli her norm (i) $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$ mutlak türdeşliğini, (ii) $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$ üçgen eşitsizliğini ve (iii) pozitif tanımlılığı ($\mathbf{x} \neq \mathbf{0}$ için $\|\mathbf{x}\| > 0$) sağlar.

<!--en:2913f1cb-->
$m \times n$ boyutlu bir $\mathbf{A}$ matrisi için *Frobenius normu*, matrisin $mn$ elemanının $\ell_2$ normunu hesaplar:

<!--en:3f7ac19a-->
PyTorch, `torch.linalg.vector_norm` ile `torch.linalg.matrix_norm` fonksiyonlarını birbirinden ayırır; ikincisi üç boyutlu bir tensörü iki boyutlu matrislerden oluşan bir yığın olarak ele alır.

<!--en:6149495a-->
## Özvektörler ve Özdeğerler

<!--en:d5e0b636-->
50 katmanlı bir ağ bir $\mathbf{x}$ girdi vektörünü tekrar tekrar matrislerle çarptığında ne olur? Sıfırdan farklı bir $\mathbf{v} \neq \mathbf{0}$ vektörü, $\mathbf{A}$ ile çarpıldığında $\mathbf{v}$ vektörünü döndürmeden yalnızca ölçekliyorsa skaler $\lambda$ *özdeğerine* karşılık gelen $\mathbf{A} \in \mathbb{R}^{n \times n}$ matrisinin bir *özvektörüdür*:

<!--en:e072f8c3-->
Simetrik $\mathbf{S} = \left[\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right]$ matrisimiz için $(1, 1)$ vektörü $\lambda = 3$ özdeğerli bir özvektör ve $(-1, 1)$ vektörü $\lambda = 1$ özdeğerli bir özvektördür (:numref:`fig_la_eigen`).

<!--en:248b1828-->
![Sol: $\mathbf{S}$ matrisi birim çemberi (kesikli çember), eksenleri kendi özvektörleri olan ve $\lambda = 3$ ile $\lambda = 1$ oranlarında gerilmiş bir elipse eşlerken $\mathbf{e}_1$ vektörünü $\mathbf{S}\mathbf{e}_1 = (2, 1)$ yönüne çevirir. Sağ: $k = 0, \ldots, 4$ için $\mathbf{S}^k\mathbf{e}_1$ yönleri en büyük özdeğerin $(1, 1)$ özvektörüne yaklaşır.](../img/mdl-prelim-eigen.svg)

<!--en:d62cfc4f-->
Gerçel simetrik bir matrisin özdeğerlerini ve birim özvektörlerini `linalg.eigh` kullanarak hesaplarız:

<!--en:ef21e9f5-->
*Spektral teorem* (:numref:`sec_mdl-eigendecompositions`) uyarınca her gerçel simetrik $n \times n$ boyutlu $\mathbf{A}$ matrisinin $n$ gerçel özdeğeri ve $\mathbf{v}_1, \ldots, \mathbf{v}_n$ özvektörlerinden oluşan tam bir birimdik tabanı vardır. Herhangi bir vektörü $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ ($c_i = \mathbf{v}_i^\top \mathbf{x}$ olmak üzere) biçiminde açmak şunu verir:

<!--en:9921cce4-->
$k$ büyüdükçe en büyük $|\lambda_i|$ değerine sahip terim baskın hale gelir: $\mathbf{A}^k\mathbf{x}$ baskın özvektörle hizalanır ve adım başına $\max_i |\lambda_i|$ çarpanıyla büyür (kuvvet yinelemesi). Simetrik bir matris için bu büyüme hızı aynı zamanda matrisin herhangi bir vektörü gerebileceği en büyük çarpan, yani $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|/\|\mathbf{x}\|$ *spektral normudur*.

<!--en:3abbe95e-->
50 katmanlı düşünce deneyimize dönersek: özdeğerleri $\lambda_1 = 1.1$ ve $\lambda_2 = 0.9$ olup $1$ değerinden yalnızca $10\%$ sapan $\mathbf{M} = \left[\begin{smallmatrix} 1 & 0.1 \\ 0.1 & 1 \end{smallmatrix}\right]$ matrisi için iki birim özvektörünü $\mathbf{M}$ ile $50$ kez çarpmak birincisini $1.1^{50} \approx 117.4$ kat büyütürken ikincisini $0.9^{50} \approx 0.0052$ düzeyine küçültür:

<!--en:dd011050-->
Bir ağın ağırlık matrisleri simetrik değildir, üstelik çoğu kare bile değildir. Özdeğerler böyle bir matrisin bir vektörü ne kadar gerdiğini yine de söyler mi? Söylemez. $\mathbf{A} = \left[\begin{smallmatrix} 0 & 2 \\ 0 & 0 \end{smallmatrix}\right]$ matrisinin iki özdeğeri de $0$ değerindedir ve $\mathbf{A}^2 = \mathbf{0}$ olur; buna karşın $\mathbf{A}$ matrisi $\mathbf{e}_2$ vektörünü $2\mathbf{e}_1$ vektörüne eşleyerek uzunluğunu iki katına çıkarır. $\|\mathbf{A}\mathbf{x}\|_2^2 = \mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$ olduğundan gerilme miktarı simetrik $\mathbf{A}^\top\mathbf{A}$ matrisi tarafından yönetilir. Bu matrisin özdeğerlerinin karekökleri olan $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ değerleri $\mathbf{A}$ matrisinin *tekil değerleridir* ve kare olsun ya da olmasın her matris için mevcuttur. Bunları $\mathbf{S}$ ve $\mathbf{A}$ için hesaplıyoruz:

<!--en:01e9fe22-->
Simetrik $\mathbf{S}$ matrisi için tekil değerler (yuvarlama farkına kadar) $3$ ve $1$, yani özdeğerlerinin büyüklükleridir: simetrik bir matriste bu iki kavram çakışır. $\mathbf{A}$ matrisi için tekil değerler $2$ ve $0$ olur; $\mathbf{A}^\top\mathbf{A}$ çarpımının özdeğerleri de aynı iki sayıyı artan sırada döndürür. En büyük tekil değer herhangi bir matrisin spektral normudur. Sıfırdan farklı tekil değerlerin sayısı ise matrisin *kertesi* (rank), yani çarpma işleminden sağ çıkan bağımsız yönlerin sayısıdır ve $\mathbf{A}$ için bire eşittir. Her iki olgu da tekil değer ayrışımından kaynaklanır (:numref:`sec_mdl-svd-low-rank`).

<!--en:4f7d783d-->
Her katmanın ağırlık matrisi vektör uzunluklarını ortalama olarak $1$ yakınında tutmadıkça aktivasyonlar ve gradyanlar derinlikle birlikte üstel olarak *patlar* ya da *kaybolur* (:numref:`sec_numerical_stability`).

<!--en:30ac03ff-->
## Özet

<!--en:2339a129-->
Doğrusal cebir tüm mini yığın modellerini özlü biçimde ifade eder: düzleştirilmiş $256$ görüntüyü $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ olarak üst üste dizmek, $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ üzerinden tüm $2{,}560$ kategori puanını hesaplar. İndirgemeler belirtilen eksenler boyunca toplulaştırma yapar (`keepdims=True`, yayınlama için ekseni $1$ uzunluğuyla korur). $\mathbf{x}^\top\mathbf{y} = \sum_i x_i y_i$ nokta çarpımları $\mathbf{A}\mathbf{x}$ matris-vektör çarpımlarını ve ($\approx 2mkn$ FLOP maliyetli) $\mathbf{A}\mathbf{B}$ matris-matris çarpımlarını oluşturur. Normlar ($\ell_2$, $\ell_1$, $\ell_p$, Frobenius ve spektral) vektör ile matris büyüklüklerini ölçer, normalleştirilmiş nokta çarpımları $\cos\theta = \mathbf{x}^\top\mathbf{y}/(\|\mathbf{x}\|\|\mathbf{y}\|)$ kosinüs benzerliğini verir ve özvektörler ($\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$) tekrarlanan matris çarpımının bileşenleri neden $\lambda^k$ oranında ölçeklediğini açıklar. Simetrik olmayan bir matriste gerilmeyi tekil değerler ölçer ve bunların en büyüğü spektral normdur.

<!--en:2294243a-->
## Alıştırmalar

<!--en:e403b4d6-->
1. **Devrik alma ve matris çarpımları.** Aşağıdaki cebirsel özdeşlikleri kanıtlayın:
    1. Bir matris çarpımının devriğinin çarpanların sırasını tersine çevirdiğini gösterin: $\mathbf{A}\mathbf{B}$ tanımlı olduğunda $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$ olur. (:eqref:`eq_matmul` bağıntısını kullanarak her iki tarafın $(i, j)$ elemanını açıkça yazın.)
    1. *Herhangi bir* dikdörtgen $\mathbf{X} \in \mathbb{R}^{m \times n}$ matrisi için $\mathbf{X}\mathbf{X}^\top$ çarpımının her zaman kare ve simetrik olduğunu (ve aynı özelliğin $\mathbf{X}^\top\mathbf{X}$ için de geçerli olduğunu) gösterin. $256 \times 784$ boyutlu görüntü mini yığınımız $\mathbf{X}$ için $\mathbf{X}\mathbf{X}^\top$ çarpımının şekli nedir ve $(i, j)$ elemanı neyi ölçer?

<!--en:6a7bcb2e-->
2. [code] **İndirgeme ve yayınlama şekillerini tahmin etme.** Herhangi bir kod çalıştırmadan önce $(256, 1, 28, 28)$ şekilli `images` ve $(256, 784)$ şekilli `X` için aşağıdaki her ifadenin şeklini (veya vereceği hatayı) tahmin edin, ardından yanıtlarınızı kodda doğrulayın:
    1. `len(images)` ne döndürür? `keepdims=False` ve `keepdims=True` seçenekleriyle `images.sum(axis=(2, 3))` şekilleri nedir? İkisinden hangisi yayınlama yoluyla `images` tensörünü doğrudan bölebilir ve `images / images.sum(axis=(2, 3), keepdims=True)` neyi hesaplar?
    1. $256 \times 784$ boyutlu `X` matrisimiz üzerinde `X - X.mean(axis=1)` ifadesini değerlendirdiğinizde ne olur ve `keepdims=True` bunu nasıl düzeltir?
    1. Şimdi mini yığınınızın tesadüfen $n = 784$ görüntü içerdiğini, dolayısıyla `X` matrisinin $784 \times 784$ boyutlu kare bir matris olduğunu varsayın. `X - X.mean(axis=1)` ifadesinin *hiçbir hata vermeden* çalıştığını gösterin. `X - X.mean(axis=1)` sonucunun $(i, j)$ elemanının `X` elemanları cinsinden gerçekte ne hesapladığını yazın ve kare bir matristeki sessiz yayınlama hatasının bir şekil hatasından neden çok daha tehlikeli olduğunu açıklayın.
   :exlabel:`ex_linear-algebra-shape-prediction`

<!--en:16b2fba5-->
2. [code] **İndirgeme ve yayınlama şekillerini tahmin etme.** Herhangi bir kod çalıştırmadan önce (`float32` türüne dönüştürülmüş) $(256, 1, 28, 28)$ şekilli `images` ve $(256, 784)$ şekilli `X` için aşağıdaki her ifadenin şeklini (veya vereceği hatayı) tahmin edin, ardından yanıtlarınızı kodda doğrulayın:
    1. `len(images)` ne döndürür? `keepdims=False` ve `keepdims=True` seçenekleriyle `tf.reduce_sum(images, axis=(2, 3))` şekilleri nedir? İkisinden hangisi yayınlama yoluyla `images` tensörünü doğrudan bölebilir ve `images / tf.reduce_sum(images, axis=(2, 3), keepdims=True)` neyi hesaplar?
    1. $256 \times 784$ boyutlu `X` matrisimiz üzerinde `X - tf.reduce_mean(X, axis=1)` ifadesini değerlendirdiğinizde ne olur ve `keepdims=True` bunu nasıl düzeltir?
    1. Şimdi mini yığınınızın tesadüfen $n = 784$ görüntü içerdiğini, dolayısıyla `X` matrisinin $784 \times 784$ boyutlu kare bir matris olduğunu varsayın. `X - tf.reduce_mean(X, axis=1)` ifadesinin *hiçbir hata vermeden* çalıştığını gösterin. `X - tf.reduce_mean(X, axis=1)` sonucunun $(i, j)$ elemanının `X` elemanları cinsinden gerçekte ne hesapladığını yazın ve kare bir matristeki sessiz yayınlama hatasının bir şekil hatasından neden çok daha tehlikeli olduğunu açıklayın.
   :exlabel:`ex_linear-algebra-shape-prediction`

<!--en:ea2255e8-->
3. **Bir vektör kümesi karşılıklı olarak ne kadar geniş açılı olabilir?** Aşağıdaki sorular $k$ vektör arasındaki tüm ikili nokta çarpımlarının aynı anda ne kadar negatif olabileceğini inceler.
    1. Düzlemdeki üç $\mathbf{u}, \mathbf{v}, \mathbf{w} \in \mathbb{R}^2$ vektörü aynı anda $\mathbf{u}^\top\mathbf{v} < 0$, $\mathbf{v}^\top\mathbf{w} < 0$ ve $\mathbf{u}^\top\mathbf{w} < 0$ koşullarını sağlayabilir mi? Somut bir sayısal örnek verin ya da böyle bir örneğin bulunmadığını kanıtlayın.
    1. $k \geq 2$ adet birim $\mathbf{u}_1, \ldots, \mathbf{u}_k \in \mathbb{R}^d$ ($d \geq k - 1$) vektörünün tüm $i \neq j$ çiftleri için bire bir aynı $\mathbf{u}_i^\top\mathbf{u}_j = c$ nokta çarpımına sahip olacak biçimde simetrik olarak yerleştirildiğini varsayın. $0 \leq \|\mathbf{u}_1 + \cdots + \mathbf{u}_k\|_2^2$ açılımını yaparak $c \geq -\frac{1}{k - 1}$ olduğunu kanıtlayın. Bu sınır, 10 sınıflı bir sınıflandırıcıda tüm $10$ şablon eşit açılarla ayrıldığında birim uzunluklu $10$ sınıf şablonunun ikili kosinüs benzerliği hakkında ne söyler?

    *MIT 18.06, [Problem Seti 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), Bölüm 1.2, Problem 28 kaynağından uyarlanmıştır.*

<!--en:24c49717-->
1. [code] **Birden çok parametre tensörü boyunca normlar.** Bu bölümde tanıtılan vektör normu yordamları yüksek mertebeli tensörlere de uygulanabilir.
    1. Varsayılan argümanlarla vektör normunu $(2, 3, 4)$ şekilli üç boyutlu bir tensör üzerinde değerlendirin, hangi matematiksel formülü hesapladığını sözel olarak ifade edin ve elemanların karesini alıp toplayarak ve karekökünü elle hesaplayarak yanıtınızı doğrulayın.
    1. Derin bir sinir ağı, öğrenilebilir parametrelerini farklı mertebe ve şekillere sahip ağırlık ve ek girdi tensörlerinden oluşan bir listede saklar. Eğitimi izlerken veya gradyanları kırparken (:numref:`sec_rnn-scratch`), çoğu zaman tek bir dev vektörde bitiştirilmiş tüm parametrelerin tek küresel $\ell_2$ normuna ihtiyaç duyarız. Tensörleri düzleştirmeden veya bitiştirmeden bu küresel $\ell_2$ normunu tekil tensör normları cinsinden ifade edin ve formülünüzü $(3, 4)$, $(4,)$ ve $(2, 3, 5)$ şekilli üç tensör üzerinde kodda doğrulayın.

<!--en:d06354fd-->
1. **Matris çarpımının birleşme özelliği ve hesaplama maliyeti.** Matris çarpımı matematiksel olarak birleşme özelliğine sahip olsa da, yani $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ eşitliği sağlansa da bir matris çarpımları zincirini parantezleme sıranız hesaplama maliyetini büyüklük mertebeleriyle değiştirebilir. $\mathbf{A} \in \mathbb{R}^{1000 \times 50000}$, $\mathbf{B} \in \mathbb{R}^{50000 \times 20}$ ve $\mathbf{C} \in \mathbb{R}^{20 \times 10000}$ verildiğinde hem $(\mathbf{A}\mathbf{B})\mathbf{C}$ hem de $\mathbf{A}(\mathbf{B}\mathbf{C})$ sıralamaları altında toplam FLOP sayısını ve ara çarpım matrisindeki eleman sayısını hesaplayın. İki değerlendirme sırası aritmetik işlem yükü ve ara bellek açısından kaç kat farklılık gösterir?

<!--en:561876fb-->
1. [code] **Döngüsüz tüm çiftler Öklid uzaklık matrisi.** ● $\mathbb{R}^8$ uzayında $\mathbf{X} \in \mathbb{R}^{50 \times 8}$ ve $\mathbf{Y} \in \mathbb{R}^{50 \times 8}$ satırları olarak üst üste dizilmiş $50$ vektörden oluşan iki koleksiyon verildiğinde, Python döngüleri kullanmadan $D_{ij} = \|\mathbf{x}_i - \mathbf{y}_j\|_2^2$ karesel Öklid uzaklıklarından oluşan $50 \times 50$ boyutlu $\mathbf{D}$ matrisini hesaplamak istiyoruz:
    1. $\mathbf{D}$ matrisini önce üç boyutlu yayınlama yoluyla hesaplayın: $\mathbf{X}$ matrisini $(50, 1, 8)$ ve $\mathbf{Y}$ matrisini $(1, 50, 8)$ şekline getirin, farklarını alın, karesini hesaplayın ve son eksen boyunca toplayın. İkinci olarak $\mathbf{D}$ matrisini yalnızca satır normu indirgemeleri, iki boyutlu yayınlama ve tek bir $\mathbf{X}\mathbf{Y}^\top$ matris çarpımı gerektiren $\|\mathbf{x}_i - \mathbf{y}_j\|_2^2 = \|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$ karesel açılımıyla hesaplayın. Her iki sonucun kayan nokta hassasiyetinde eşleştiğini doğrulayın.
    1. $\mathbf{X}$ ve $\mathbf{Y}$ matrislerinin her biri $\mathbb{R}^{128}$ uzayında $10{,}000$ vektör içerdiğinde üç boyutlu yayınlama yöntemi matris çarpımı yöntemine kıyasla kaç ara kayan nokta sayısı ayırmak zorundadır? Büyük ölçekte hangi yöntemi kullanmalısınız?
    1. $\mathbf{x}_i = \mathbf{y}_j$ olduğunda $\|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$ ifadesindeki kayan nokta yuvarlamasının neden bazen çok küçük negatif sayılar ($-10^{-7}$ gibi) üretebildiğini açıklayın ve karekök almadan önce çıktının nasıl alt sınırlanacağını gösterin.

    *Stanford CS231n, [Ödev 1](https://cs231n.github.io/assignments2026/assignment1/) ($k$ en yakın komşu uzaklıkları) ve fast.ai, [Deep Learning from the Foundations](https://github.com/fastai/course-v3/blob/master/files/dl-2019/notes/notes-2-8.md), Ders 8 kaynaklarından uyarlanmıştır.*

<!--en:ffed3a72-->
1. [code] **Kuvvet yinelemesi ve yakınsama hızı.** ● Rastgele bir birim $\mathbf{v}_0$ vektöründen başlayarak $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|_2$ güncellemesini tekrar tekrar uygulayan normalleştirilmiş kuvvet yinelemesini $3 \times 3$ boyutlu şu simetrik matris üzerinde gerçekleştirin:

   $$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 0 & 4 \\ 3 & 4 & 5 \end{bmatrix}.$$

    1. Ardışık yinelemeler arasındaki $|\mathbf{v}_k^\top \mathbf{v}_{k-1}|$ mutlak kosinüs benzerliğinin $0.999$ değerini aştığı ilk $k$ adımını kaydedin. Yakınsayan $\mathbf{v}_k$ vektörünüzü `eigh(A)` tarafından döndürülen baskın özvektörle karşılaştırın ve iki vektörün neden genel bir $\pm 1$ işareti kadar farklılaşabileceğini açıklayın.
    1. Her adımda $\mathbf{v}_k$ ile gerçek baskın özvektör $\mathbf{u}_{\max}$ arasındaki açının sinüsünü, yani $\sin\theta_k = \sqrt{1 - (\mathbf{v}_k^\top \mathbf{u}_{\max})^2}$ değerini ölçün ve adım başına küçülme oranı $\sin\theta_{k+1} / \sin\theta_k$ değerini hesaplayın. :eqref:`eq_matrix_power` bağıntısını kullanarak bu asimptotik oranı $\mathbf{A}$ matrisinin özdeğerleri cinsinden ifade edin ve kuvvet yinelemesinin neden bu kadar az adımda yakınsadığını açıklamak için bundan yararlanın.
    1. Şimdi kuvvet yinelemesini kaydırılmış $\mathbf{B} = \mathbf{A} - 9\mathbf{I}$ matrisi üzerinde çalıştırın. Kuvvet yinelemesi bu kez $\mathbf{A}$ matrisinin hangi özdeğerine ve özvektörüne yakınsar, ardışık $\mathbf{v}_k$ ve $\mathbf{v}_{k+1}$ yinelemelerinin işaretine ne olur ve neden?

    *MIT 18.06, [Problem Seti 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), Bölüm 2.1, Problem 29–30 kaynağından uyarlanmıştır.*

<!--en:1743a7e9-->
[Tartışmalar](https://d2l.discourse.group/t/30)

<!--en:d3a8635e-->
[Tartışmalar](https://d2l.discourse.group/t/31)

<!--en:a8812ecb-->
[Tartışmalar](https://d2l.discourse.group/t/196)

<!--en:cf6c98e6-->
[Tartışmalar](https://d2l.discourse.group/t/17968)

<!--en:375e7c9a-->
Doğrusal Cebir: Derin Öğrenmenin Hesaplama Motoru<br>**tensörler ve simetri · eksen indirgemeleri · izdüşümler ve matris çarpımları · normlar · spektral dinamikler**

<!--en:e3ca9289-->
::: {.slide title="Doğrusal Cebir Derin Öğrenmeye Neden Güç Verir?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:17e9bb10-->
- **Ardışık doğrusal ve doğrusal olmayan dönüşümler:** Her yoğun katman, evrişim katmanı ve dikkat katmanı **doğrusal dönüşümler** ($\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$) ile **doğrusal olmayan aktivasyonlar** arasında dönüşümlü çalışır.

<!--en:4d810f12-->
- **Tekil vektörlerden donanım yığınlarına:** Düzleştirilmiş $256$ Fashion-MNIST görüntüsünü $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ içine ve $10$ sınıf şablonunu $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ içine üst üste dizmek, GPU Tensor Core birimleri üzerinde $256$ değerlendirmeyi **tek bir matris çarpımı** olarak çalıştırır.

<!--en:3eae8dd3-->
- **Öngörülebilir şekiller ve maliyet:** Çıktı şekli $(256, 10)$ ve işlem yükü ($2 \times 256 \times 784 \times 10 \approx 4.0 \times 10^6\text{ FLOPs}$) yürütme öncesinde bilinir.

<!--en:5ee600cb-->
::: {.slide title="Skalerler, Vektörler ve Boyutluluk ile Tensör Mertebesi"}

<!--en:b47479c8-->
[Yapı Taşları]{.kicker}

<!--en:3cca4604-->
- **Skalerler ($x \in \mathbb{R}$):** Boş `()` şekilli $0^\textrm{th}$ mertebeden tensörler (örneğin $\mathcal{L}$ kaybı veya $\eta$ öğrenme oranı).

<!--en:a2ecb13e-->
- **Vektörler ($\mathbf{x} \in \mathbb{R}^d$):** Matematiksel olarak $\mathbf{x} = [x_1, \ldots, x_d]^\top$ sütun vektörleri biçiminde ele alınan `(d,)` şekilli $1^\textrm{st}$ mertebeden tensörler.

<!--en:e6868c4a-->
- **Terminoloji tuzağı:** Bir vektörün **boyutluluğu** $d$, eksen 0 boyunca uzunluğudur (`len(x)`); buna karşılık bir tensörün **mertebesi** eksen sayısıdır (`ndim`). $784$ boyutlu bir vektör $1^\textrm{st}$ mertebeden bir tensördür.

<!--en:b2da0c9f-->
::: {.slide title="Matrisler, Devrik Alma ve Simetri"}

<!--en:a1481f02-->
[2B Gösterimler]{.kicker}

<!--en:1815c456-->
- **Tasarım matrisleri ($\mathbf{X} \in \mathbb{R}^{n \times d}$):** Her $i$ satırında bir örnek ve her $j$ sütununda bir öznitelik saklar.

<!--en:889ecfb2-->
- **Devrik ($[\mathbf{A}^\top]_{ij} = a_{ji}$):** Elemanları ana köşegen üzerinden yansıtarak $(m, n) \to (n, m)$ dönüşümünü yapar.

<!--en:daf1a779-->
- **Simetrik ($\mathbf{S} = \mathbf{S}^\top$):** Kovaryans matrisleri $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ ve Hesse matrisleri $\nabla^2 \mathcal{L}$.

<!--en:36dfe6ca-->
::: {.slide title="Yüksek Mertebeli Tensörler ve Eleman Bazında (Hadamard) Aritmetik"}

<!--en:8b9aed76-->
[Tensörler ve Hadamard Çarpımı]{.kicker}

<!--en:52cb22fd-->
- **Yüksek mertebeli tensörler:** 3B belirteç dizileri `(B, T, d)` ve 4B görüntüler `(256, 1, 28, 28)`, `reshape(256, -1)` aracılığıyla 2B matrislere açılır.

<!--en:d579cab2-->
- **Hadamard çarpımı ($\mathbf{A} \odot \mathbf{B}$, `A * B`):** Kapılama mekanizmaları (LSTM'ler, SwiGLU) için eşleşen $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$ elemanlarını çarpar; `A @ B` matris çarpımından farklıdır.

<!--en:57b5e3d0-->
::: {.slide title="Eksen İndirgemeleri: Boyutları Daraltma"}

<!--en:412006fb-->
[İndirgemeler]{.kicker}

<!--en:5350aca3-->
- İndirgemeler (`.sum()`, `.mean()`) seçilen bir eksen boyunca elemanları toplulaştırır ve **o ekseni şekilden kaldırır**:
  - **Tüm eksenler (`A.sum()`):** `(2, 3) -> ()` daraltmasıyla bir skaler üretir.
  - **Satırlar boyunca aşağı (`axis=0`):** $c_j = \sum_{i=1}^m a_{ij}$ işlemi **`(3,)`** şekilli sütun toplamlarını bırakır.
  - **Sütunlar boyunca yatay (`axis=1`):** $r_i = \sum_{j=1}^n a_{ij}$ işlemi **`(2,)`** şekilli satır toplamlarını bırakır.

<!--en:4d4b8410-->
::: {.slide title="İndirgemesiz Toplamlar (keepdims=True) ve Yayınlamalı Normalleştirme"}

<!--en:de5a2274-->
[İndirgeme + Yayınlama]{.kicker}

<!--en:a3d926ef-->
- **`A / A.sum(axis=1)` neden başarısız olur:** `(2, 3)` şeklini `(2,)` şekline bölmek sağdan `(2, 3)` ve `(1, 2)` olarak hizalanır; sondaki $3 \neq 2$ boyutları çakışır.

<!--en:89e78bf5-->
- **`keepdims=True` uzunluk olarak 1 değerini korur (`(2, 1)`):** Artık `A / sum_A` sütunlar boyunca yayınlanır ve her satırın toplamı $1$ olur (**softmax**, **dikkat**).

<!--en:92140e49-->
- **$\mathbf{X} \in \mathbb{R}^{256 \times 784}$ matrisini merkezleme:** Piksel başına ortalamalar (`axis=0`, `(784,)`) doğrudan yayınlanır; görüntü başına ortalamalar (`axis=1`, `(256, 1)`) ise `keepdims=True` gerektirir (**LayerNorm**).

<!--en:4a076fd7-->
::: {.slide title="Nokta Çarpımı: Ağırlıklı Toplamlar ve Geometrik İzdüşüm"}

<!--en:fc1c769f-->
[İç Çarpımlar]{.kicker}

<!--en:7f04b0d4-->
- $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$ verildiğinde bunların **nokta çarpımı** (iç çarpımı) karşılıklı koordinatların çarpımlarını toplar:
  $$\mathbf{x}^\top \mathbf{y} = \langle \mathbf{x}, \mathbf{y} \rangle = \sum_{i=1}^{d} x_i y_i = \|\mathbf{x}\|_2 \|\mathbf{y}\|_2 \cos\theta$$

<!--en:57eda7b1-->
- **Derin öğrenmedeki rolü:** Tek bir nöronun ön aktivasyonu olan $\mathbf{w}^\top \mathbf{x} + b$ kaydırmalı bir nokta çarpımıdır; $w_i \geq 0$ ve $\sum_i w_i = 1$ olduğunda $\mathbf{w}^\top \mathbf{x}$ dışbükey ağırlıklı bir ortalama hesaplar.

<!--en:a866b490-->
::: {.slide title="Kosinüs Benzerliği ve Cauchy-Schwarz Eşitsizliği"}

<!--en:3dda3eba-->
[Yüksek Boyutlarda Açılar]{.kicker}

<!--en:5e1a83b4-->
- Öklid uzunluklarına bölmek herhangi bir $d$ boyutunda **kosinüs benzerliğini** tanımlar:
  $$\cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} \in [-1, 1]$$

<!--en:3a97012c-->
- **Ölçek değişmezliği:** Parlaklığı veya gömme büyüklüğünü yeniden ölçeklemek (`2 * x`) $\cos\theta$ değerini değiştirmez; bu özellik onu belirteç, görüntü ve erişim gömmeleri için temel benzerlik puanı haline getirir.

<!--en:2e7af27c-->
- **Cauchy-Schwarz ($|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|_2\|\mathbf{y}\|_2$):** Birim $\mathbf{u}, \mathbf{v}$ vektörleri üzerinde doğrudan $0 \leq \|\mathbf{u} \mp \mathbf{v}\|_2^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ bağıntısından çıkar.

<!--en:5361ae52-->
::: {.slide title="Matris-Vektör Çarpımları: Öznitelik Uzaylarında Doğrusal Dönüşümler"}

<!--en:43ed7a0c-->
[Matris-Vektör Çarpımları]{.kicker}

<!--en:d0b78abd-->
- Bir $\mathbf{A} \in \mathbb{R}^{m \times n}$ matrisi birbirini tamamlayan iki bakış açısıyla bir $\mathbb{R}^n \to \mathbb{R}^m$ doğrusal dönüşümü tanımlar:
  1. **Satır bazında ($m$ paralel nokta çarpımı):** $[\mathbf{A}\mathbf{x}]_i = \mathbf{a}_i^\top \mathbf{x}$, $\mathbf{x}$ girdisini $\mathbf{A}$ matrisinin $m$ satır şablonunun her birine izdüşürür.
  2. **Sütun bazında (taban birleşimi):** $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_{:,j}$, $\mathbf{A}$ sütunlarının $\mathbf{x}$ koordinatlarıyla ağırlıklandırılmış doğrusal birleşimini oluşturur.

<!--en:c18351a7-->
::: {.slide title="Geometrik Bakış: Matrisler Uzayı Nasıl Dönüştürür?"}

<!--en:34234143-->
[Doğrusal Geometri]{.kicker}

<!--en:f40b1d19-->
- $\mathbf{A}\mathbf{e}_j$ çarpımı $\mathbf{A}$ matrisinin $j^\textrm{th}$ sütununu çıkardığından sütunlar standart $\mathbf{e}_1, \mathbf{e}_2$ taban vektörlerinin nereye gittiğini gösterir:
  - **Döndürmeler, eksen ölçeklemeleri ve kesme dönüşümleri** kesikli çizgili birim kareyi $\mathbf{A}\mathbf{e}_1$ ve $\mathbf{A}\mathbf{e}_2$ tarafından gerilen paralelkenara dönüştürür.
  - Bir sinir ağının katmanları boyunca her $\mathbf{W}$ ağırlık matrisi iç içe geçmiş sınıfların doğrusal olarak ayrılabilir hale gelmesi için öznitelik uzayını döndürür, gerer ve izdüşürür.

<!--en:5a5f4987-->
::: {.slide title="Matris-Matris Çarpımı: Doğrusal Katmanları Yığınlama"}

<!--en:ec5e4916-->
[Matris-Matris Çarpımları]{.kicker}

<!--en:44e5aac2-->
- $\mathbf{A} \in \mathbb{R}^{m \times k}$ ve $\mathbf{B} \in \mathbb{R}^{k \times n}$ için $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$ (`A @ B`) ifadesi $k$ uzunluğunda $mn$ nokta çarpımı hesaplar:
  $$c_{ij} = \mathbf{a}_i^\top \mathbf{b}_{:,j} = \sum_{l=1}^{k} a_{il}\, b_{lj}$$

<!--en:14b7fe90-->
- **Şekil kuralı:** $(m, k) \times (k, n) \to (m, n)$; iç boyutlar olan $k$ değerleri eşleşmeli ve daralarak sadeleşmelidir.

<!--en:a67cd923-->
- **10 sınıflı bir sınıflandırıcıyı yığınlama ($\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$):** `(256, 784) @ (784, 10) + (10,) -> (256, 10)` tüm $2{,}560$ logiti tek seferde değerlendirir; eksen 1 boyunca `argmax` her görüntünün sınıfını tahmin eder:

<!--en:0bdf452c-->
::: {.slide title="Matris Çarpımının Hesaplama Karmaşıklığı ve Aritmetik Yoğunluğu"}

<!--en:e7fe691c-->
[Sistemler ve FLOP Sayısı]{.kicker}

<!--en:311c2dee-->
- **FLOP sayısı:** $(m, k) \times (k, n)$ çarpımı $k$ uzunluğunda $mn$ nokta çarpımı hesaplar ve **$\approx 2mkn\text{ FLOPs}$** maliyeti doğurur.

<!--en:8d62184e-->
- **$O(n^2)$ bayta karşı $O(n^3)$ FLOP:** Eleman bazında işlemler ($0.33\text{ FLOP/el}$) ve tek vektörlü matris-vektör çarpımları ($2\text{ FLOP/el}$) HBM bant genişliği darboğazına takılır.

<!--en:652c5047-->
- **Neden yığınlarız:** Vektörleri bir $\mathbf{X}\mathbf{W}$ matrisinde gruplamak aritmetik yoğunluğu $O(n)$ düzeyine çıkararak ($n=4096$ için $2{,}730\text{ FLOP/el}$) GPU Tensor Core birimlerini doyurur.

<!--en:8631da31-->
::: {.slide title="Kavram Kontrolü: İndirgeme, Yayınlama ve Matris Çarpımı Şekillerini Tahmin Etme"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:2d84dbac-->
`(256, 784)` şekilli düzleştirilmiş `X` mini yığını ve `(10, 784)` şekliyle satır bazında saklanan `W_T` ağırlık matrisi verildiğinde:

<!--en:5fc52908-->
1. `X @ W_T` neden başarısız olur ve `(256, 10)` şekilli logit matrisini hangi ifade hesaplar?

<!--en:0788f94f-->
2. `X.sum(axis=0)` ve `X.sum(axis=1, keepdims=True)` ifadelerinin şekilleri nedir?

<!--en:304dc4e8-->
3. Bir mini yığının tesadüfen $n = 784$ görüntü içerdiğini ve dolayısıyla `X` matrisinin `(784, 784)` şeklinde kare olduğunu varsayın. `keepdims=True` *olmadan* `X - X.mean(axis=1)` ifadesini değerlendirirseniz ne olur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:1039b8e9-->
1. İç boyutlar $784 \neq 10$ uyuşmaz; **`X @ W_T.T`** ile devrik almak `(256, 784) @ (784, 10) -> (256, 10)` hizalamasını sağlar.

<!--en:e627917e-->
2. `X.sum(axis=0)` ifadesinin şekli **`(784,)`** (piksel başına toplamlar); `X.sum(axis=1, keepdims=True)` ifadesinin şekli ise **`(256, 1)`** (görüntü başına toplamlar) olur.

<!--en:4c5a1955-->
3. **Sessiz yayınlama hatası:** `X.mean(axis=1)` şekli `(784,)` olur; bu şekil sağdan `(1, 784)` olarak hizalanır ve hiçbir hata vermeden *her görüntünün $j$. pikselinden $j$. görüntünün ortalamasını* çıkarır.

<!--en:7d06e264-->
::: {.slide title="Vektör ve Matris Normları: Büyüklüğü Ölçme"}

<!--en:b39d105e-->
[Normlar]{.kicker}

<!--en:a19b37a7-->
- Her $\|\cdot\|$ normu $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$, $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$ ve $\mathbf{x} \neq \mathbf{0}$ için $\|\mathbf{x}\| > 0$ koşullarını sağlar:
  - **Öklid ($\ell_2$):** $\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}$ ($(3, -4)$ için $\|\mathbf{x}\|_2 = 5$).
  - **Manhattan ($\ell_1$):** $\|\mathbf{x}\|_1 = \sum_i |x_i|$ ($(3, -4)$ için $\|\mathbf{x}\|_1 = 7$).
  - **$\ell_p$ ve Frobenius:** $\|\mathbf{x}\|_p = (\sum_i |x_i|^p)^{1/p}$, $\|\mathbf{A}\|_\textrm{F} = \sqrt{\sum_{i,j} a_{ij}^2}$.

<!--en:e2f67264-->
::: {.slide title="Norm Seçimi Neden Önemlidir: Aykırı Değerler, Ağırlık Sönümü ve Seyreklik"}

<!--en:e6689021-->
[Makine Öğrenmesinde Normlar]{.kicker}

<!--en:25657f5a-->
- **Aykırı değerler ($\ell_2^2$ ve $\ell_1$ kaybı):** $\mathbf{r} = (1, -1, 1, -1, 10)$ üzerinde tek aykırı değer olan $10$, $\|\mathbf{r}\|_2^2$ toplamının **$96\%$** kadarına baskın çıkarken (eğim $2r$), $\|\mathbf{r}\|_1$ toplamında **$71\%$** payda kalır (sınırlı eğim $\pm 1$).

<!--en:f2189057-->
- **Ağırlık sönümü ($\frac{\lambda}{2}\|\mathbf{W}\|_\textrm{F}^2$):** Yuvarlak $\ell_2$ küresi ağırlıkları pürüzsüz biçimde sıfıra doğru küçültür.

<!--en:130d50e6-->
- **Seyreklik ($\lambda\|\mathbf{w}\|_1$):** $\ell_1$ eşkenar dörtgeninin keskin eksen köşeleri ilgisiz ağırlıkları **tam sıfıra** iter.

<!--en:a04776c7-->
::: {.slide title="Özayrışım: Değişmez Yönler ve Spektral Teorem"}

<!--en:54cce930-->
[Özayrışım]{.kicker}

<!--en:1465fe79-->
- Sıfırdan farklı bir $\mathbf{v}$, $\mathbf{A}\mathbf{v} = \lambda \mathbf{v} \Longrightarrow \mathbf{A}^k \mathbf{v} = \lambda^k \mathbf{v}$ eşitliğini sağlıyorsa $\lambda$ **özdeğerine** karşılık gelen $\mathbf{A} \in \mathbb{R}^{n \times n}$ matrisinin bir **özvektörüdür**.

<!--en:d2bdf815-->
- **Spektral teorem:** Her gerçel simetrik $\mathbf{S} = \mathbf{S}^\top$ matrisinin $n$ **gerçel özdeğeri** ve bir **birimdik öztabanı** vardır (`linalg.eigh`).

<!--en:8efc277b-->
::: {.slide title="Kuvvet Yinelemesi ve Spektral Norm"}

<!--en:bfa75699-->
[Tekrarlanan Matris Çarpımı]{.kicker}

<!--en:5ef7357f-->
- Herhangi bir $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ girdisini birimdik öztabanda açmak tekrarlanan çarpmanın nasıl evrildiğini gösterir:
  $$\mathbf{A}^k \mathbf{x} = \sum_{i=1}^n c_i \lambda_i^k \mathbf{v}_i$$

<!--en:4bc6f80d-->
- **Kuvvet yinelemesi:** $k$ büyüdükçe en büyük $|\lambda_i|$ terimi baskın çıkar; $\mathbf{A}^k\mathbf{x}$ vektörünü baskın özvektörle hizalar ve normunu her adımda $\max_i |\lambda_i|$ çarpanıyla gerer.

<!--en:345f04ce-->
- Simetrik $\mathbf{A}$ için $\max_i |\lambda_i|$ değeri $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$ **spektral normuna** (en büyük germe çarpanı) eşittir.

<!--en:ca91fb4d-->
::: {.slide title="Derin Ağlarda Spektral Dinamikler: Patlayan ve Kaybolan Sinyaller"}

<!--en:e4de5c27-->
[İlkleme ve Normalleştirme Neden Önemlidir?]{.kicker}

<!--en:e5f6e025-->
- $L = 50$ katman boyunca yalnızca $10\%$ büyüklüğündeki bir özdeğer sapması bile ($\lambda_1 = 1.1$, $\lambda_2 = 0.9$) $1.1^{50} \approx \mathbf{117.4\times}$ olarak patlar ya da $0.9^{50} \approx \mathbf{0.0052\times}$ düzeyine küçülerek yok olur.

<!--en:4e5674a7-->
- Her katmanın germe çarpanlarını (tekil değerlerini) $1$ yakınında tutma gereksinimi **Xavier/He ilklemesini**, **artık bağlantıları** ve **LayerNorm** katmanını motive eder.

<!--en:dc9c827f-->
::: {.slide title="Özet: Doğrusal Cebir İşlemleri, Şekiller ve Roller"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:78c9afef-->
| İşlem | Biçim | Şekil kuralı | FLOP sayısı | Derin öğrenmedeki rolü |

<!--en:34b7c196-->
| **Hadamard çarpımı** | $\mathbf{A} \odot \mathbf{B}$ (`A * B`) | $(m, n) \to (m, n)$ | $mn$ | LSTM'lerde kapılama, SwiGLU, maskeler |

<!--en:df28d43e-->
| **Eksen indirgemesi** | `sum(axis=1, keepdims=True)` | $(m, n) \to (m, 1)$ | $mn$ | Softmax normalleştirmesi, LayerNorm |

<!--en:27eb2724-->
| **Nokta çarpımı ve kosinüs** | $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|_2\|\mathbf{y}\|_2\cos\theta$ | $(d,), (d,) \to ()$ | $2d$ | Nöron logiti, sorgu-anahtar benzerliği |

<!--en:b49749e0-->
| **Matris-vektör** | $\mathbf{A}\mathbf{x}$ (`A @ x`) | $(m, n) \times (n,) \to (m,)$ | $2mn$ | Tek örnekli doğrusal dönüşüm |

<!--en:20ce1c9b-->
| **Matris-matris** | $\mathbf{C} = \mathbf{X}\mathbf{W}$ (`X @ W`) | $(n, k) \times (k, m) \to (n, m)$ | $2nkm$ | Yığınlanmış yoğun katmanlar ve dikkat katmanları |

<!--en:2b77318a-->
| **Normlar ($\ell_2, \ell_1, \textrm{F}$)** | $\|\mathbf{x}\|_2, \|\mathbf{x}\|_1, \|\mathbf{W}\|_\textrm{F}$ | Herhangi bir tensör $\to ()$ | $2N$ | MSE/MAE kaybı, ağırlık sönümü, kırpma |

<!--en:555bc743-->
| **Özayrışım** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v} \Rightarrow \mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}$ | $(n, n) \to (\lambda_i, \mathbf{v}_i)$ | $O(n^3)$ | Patlayan/kaybolan sinyaller, eğrilik |
