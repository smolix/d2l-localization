<!--en:5a7d784a-->
# Doğrusal Cebir

<!--en:0c6eb0f1-->
Bu kitaptaki her sinir ağı matris çarpımlarından inşa edilir: doğrusal bir katman girdisini bir ağırlık matrisiyle çarpar, dikkat mekanizması sorguları anahtarlarla çarpar ve yinelemeli bir ağ her adımda gizli durumunu aynı matrisle çarpar. :numref:`sec_linear-algebra` içinde bir matrisin etki ettiği vektörlere gerçekte ne *yaptığını* sormadan bu çarpımları hesaplamıştık. İsteğe bağlı bu bölüm ispatlarıyla birlikte bu geometrik soruyu ele alır; ana metindeki hiçbir konu buna bağımlı değildir, ancak matris çarpımlarının arkasındaki geometriyi görmek kitaptaki hemen her modeli okuma biçiminizi değiştirir.

<!--en:11da4ad8-->
256 özniteliğe gönderilen 784 piksellik bir Fashion-MNIST görüntüsünü düşünün. İki görüntü birbirine ne kadar benzerdir, katman ne kadar bilgiyi atar ve aynı doğrusal dönüşümü üst üste elli kez uygularsak ne olur? 784 boyutta çizim yapamadığımız için yanıtlarımız, düzlem geometrisini her boyuta taşıyan cebirden gelir.

<!--en:cde83739-->
Karmaşık bir matris doğru yönler boyunca bakıldığında saydamlaşır. 1810 civarında Gauss, Pallas asteroitinin yörüngesini bilinmeyen sayısından fazla gözleme en küçük kareler yöntemiyle uydurdu; bu problem ilk konumuzun çözdüğü ve son konumuzun yeniden ele aldığı problemdir. Ortonormal eksenlerde uzunluklar ve açılar nokta çarpımlarına indirgenir; özvektörler boyunca bir kare matris her yönü tek bir skalerle ölçekler; bir tekil baz çiftinde ise *herhangi* bir matris birbirinden bağımsız gerilmelere ayrışır. Bu fikirler dikkat mekanizmasının puanları neden $\sqrt{d}$ değerine böldüğünü (:numref:`sec_attention-scoring-functions`), yinelemeli gradyanların ne zaman patladığını (:numref:`sec_bptt`) ve düşük kerteli bir uyarlayıcının neyi temsil edebileceğini açıklar.

<!--en:f7f9125b-->
Bölüm iki aşamada ilerler. İlk aşamada bir matrisi tek bir kez uygularız: :numref:`sec_mdl-geometry-linear-algebraic-ops` uzunlukları, açıları ve (bir alt uzaydaki en yakın noktayı veren) dik izdüşümleri genişletirken :numref:`sec_mdl-linear-maps` hangi yönlerin sıfıra çöktüğünü ve bir dönüşümün ne zaman tersinir olduğunu izler. İkinci aşamada matrise özel biçilmiş koordinatlar seçeriz: simetrik matrisler için özvektörler ve spektral teorem (:numref:`sec_mdl-eigendecompositions`), özdeğerlerin tek başına kaçırdığı normal olmayan davranış (:numref:`sec_mdl-spectra-in-practice`) ve her matris boyutu için optimal düşük kerteli budamayla birlikte tekil vektörler (:numref:`sec_mdl-svd-low-rank`). İki küçük matris bölüm boyunca bizi dürüst tutar: karmaşık özdeğerlere sahip $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ matrisi ve özvektörleri düzlemi germekte yetersiz kalan $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ kesme matrisi.

<!--en:3796f690-->
İlk okumada $n$ boyutlu determinantları ve :numref:`sec_mdl-spectra-in-practice` içindeki Gershgorin diskleri, PageRank ile sözde spektrum tartışmalarını hızlıca geçebilirsiniz. Sayısal özdeğer çözücüleri ve doğrusal sistem çözücüleri :numref:`sec_mdl-linear-algebra-further-reading` içinde gözden geçirilir.

<!--en:21595c10-->
Doğrusal Cebir: Geometri, Spektrumlar ve Düşük Kerteli Yapı<br>**izdüşümler · doğrusal dönüşümler · özayrışımlar · spektral kararlılık · tekil değer ayrışımı**

<!--en:8e674e67-->
::: {.slide title="Derin Öğrenme Neden Geometrik Doğrusal Cebire İhtiyaç Duyar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:499aa373-->
- **Mekanik çarpmanın ötesi:** $\mathbf{X}\mathbf{W}$ çarpımına geometrik olarak bakmak bir katmanın $\mathbb{R}^d$ içinde neyi koruduğunu, neyi çökerttiğini veya neyi güçlendirdiğini açığa çıkarır.

<!--en:fe24de8c-->
- **Yüksek boyutlu sezgi:** Nokta çarpımları uzunlukları, açıları ve dik gölgeleri 784 piksellik görüntülere veya 4096 boyutlu gömmelere taşır.

<!--en:b186d65d-->
- **Doğal eksenlerin seçimi:** Bir matris ortonormal alt uzay bazları, özvektörler veya tekil vektörler boyunca saydamlaşır.

<!--en:e9eba208-->
::: {.slide title="İki Aşamalı Yol Haritası: Tekil Dönüşümlerden Doğal Eksenlere"}

<!--en:ddfd1d8f-->
[Bölüm Yapısı]{.kicker}

<!--en:a8f4aa03-->
- **Aşama 1: Standart koordinatlar (§§{sec_mdl-geometry-linear-algebraic-ops}–§{num:sec_mdl-linear-maps}):** Benzerliği ölçün, alt uzaylara izdüşürün ($\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$, $\mathbf{A} = \mathbf{Q}\mathbf{R}$) ve korunan ile çöken boyutları izleyin ($\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$, $\det\mathbf{A}$).

<!--en:39983e36-->
- **Aşama 2: Matrise uyarlanmış koordinatlar (§§{sec_mdl-eigendecompositions}–§{num:sec_mdl-svd-low-rank}):** Yinelenen kare dönüşümleri köşegenleştirin ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$), kuvvet yinelemesini ve normal olmayan büyümeyi inceleyin ve herhangi bir $m \times n$ matrisi SVD ile çarpanlarına ayırın ($\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$).

<!--en:632b51b4-->
::: {.slide title="§{num:chap_mdl-linear-algebra} Numaralı Bölümün Üç Temel Teoremi"}

<!--en:2c5478a1-->
[Temel Kuram]{.kicker}

<!--en:af4f3570-->
- **1. Dik izdüşüm ($\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$):** $S$ içindeki en yakın nokta $\mathbf{y} - \mathbf{P}\mathbf{y} \perp S$ artığını bırakarak en küçük kareleri bir dik üçgene dönüştürür.

<!--en:5fa31978-->
- **2. Spektral teorem ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$):** Her gerçel simetrik matrisin gerçel özdeğerleri ve ortonormal bir özbazı vardır.

<!--en:824da38e-->
- **3. Eckart-Young-Mirsky ($\mathbf{A}_k$):** SVD'yi $k$ kertesinde budamak spektral normda ve Frobenius normunda optimal kerte-$k$ yaklaşıklamasını verir.

<!--en:f71b0cda-->
::: {.slide title="Yinelenen Matrisler ve Deneysel Karşılaştırma Ölçütleri"}

<!--en:05adf916-->
[Pedagojik İzlek]{.kicker}

<!--en:3662cffc-->
- **Somut $2 \times 2$ test matrisleri:** Yinelenen $\mathbf{A}$ matrisi (karmaşık $\lambda = 2 \pm i$, $\det = 5$), kusurlu $\mathbf{T}$ kesme matrisi ($g = 1 < a = 2$, doğrusal sürüklenme) ve kerte-1 tekil $\mathbf{B}$ matrisi.

<!--en:14c9a2bf-->
- **Gerçek yüksek boyutlu veri:** $\mathbb{R}^{784}$ içinde Fashion-MNIST ($92\%$ en yakın ortalama hiperdüzlemi; eşyönsüz olmayan kosinüsler) ve $400 \times 500$ boyutlu bir kedi fotoğrafı ($8\%$ hatayla $9\%$ kerte-20 SVD depolaması).

<!--en:15d021a2-->
::: {.slide title="Bu Bölüm Nasıl Okunmalı?"}

<!--en:123f19cf-->
[Çalışma Rehberi]{.kicker}

<!--en:8bad973b-->
- **İlk okumada temel konular:** Dik izdüşümler ve $1/\sqrt{d}$ dikkat ölçeklemesine (§{sec_mdl-geometry-linear-algebraic-ops}), sütun/sıfır uzayları ve kerte-sıfırlık teoremine (§{sec_mdl-linear-maps}), spektral teorem ve pozitif tanımlılığa (§{sec_mdl-eigendecompositions}), kuvvet yinelemesi ve geçici büyümeye (§{sec_mdl-spectra-in-practice}) ve tam SVD / LoRA / koşullanma iş akışına (§{sec_mdl-svd-low-rank}) odaklanın.

<!--en:17f74952-->
- **İlk okumada hızlı geçilebilecekler:** Aksiyomatik $n$ boyutlu permütasyon determinantı (§{sec_mdl-linear-maps}), Gershgorin diskleri, PageRank ve $\varepsilon$-sözde spektrumlar (§{sec_mdl-spectra-in-practice}) ana izleği kaybetmeden atlanabilir.

<!--en:fc711756-->
- **Gerçel ve karmaşık uzaylar:** Bölüm boyunca $\mathbb{R}^d$ gerçel vektör uzaylarında çalışıyor, $\mathbb{C}$ karmaşık sayılarını yalnızca döndürmeler veya $\mathbf{A}$ gibi gerçel matrisler karmaşık özdeğerleri zorunlu kıldığında devreye sokuyoruz.

<!--en:67b05a19-->
- **Sayısal bakış açısı:** Her konu tam teoremleri kayan nokta gerçekleriyle eşleştirir: kosinüsleri neden $[-1, 1]$ aralığına kırptığımızı, normal denklemler yerine neden QR/SVD kullandığımızı, `inv` yerine neden `solve` çağırdığımızı ve çok küçük tekil değerleri neden eşiklediğimizi açıklar.

<!--en:43c83f81-->
**Sırada (§{sec_mdl-geometry-linear-algebraic-ops} Vektörler, Açılar ve İzdüşümler):** Nokta çarpımının düzlemsel uzunlukları, açıları, dik gölgeleri ve ayırıcı hiperdüzlemleri 784 boyuta nasıl taşıdığı.
