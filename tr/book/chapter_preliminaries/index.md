<!--en:99f029dc-->
# Ön Bilgiler

<!--en:1c878d5c-->
Derin öğrenmeye dalmaya hazırlanırken birkaç temel hayatta kalma becerisine ihtiyacınız olacak: (i) çok boyutlu veriyi bellekte saklama ve işleme teknikleri (:numref:`sec_ndarray`); (ii) eksik elemanlar ve kategorik metin alanları içeren tablo verilerini ham dosyalardan içeri aktarma ve temizleme araçları (:numref:`sec_pandas`); (iii) yüksek boyutlu gösterimleri dönüştüren ve büyüklüklerini ölçen doğrusal cebir işlemlerinde akıcılık (:numref:`sec_linear-algebra`); (iv) bir kayıp fonksiyonunu azaltmak üzere her parametrenin hangi yönde ayarlanacağını belirlemek için diferansiyel kalkülüs (:numref:`sec_calculus`); (v) çerçevenin milyonlarca parametre boyunca zincir kuralını sizin yerinize yürütmesi için otomatik türev alma (:numref:`sec_autograd`); ve (vi) belirsizlik altında akıl yürütmek ve gerçek sinyali örnekleme gürültüsünden ayırt etmek için birincil dilimiz olan olasılık ve istatistiğe uygulamalı hâkimiyet (:numref:`sec_prob`).

<!--en:b260a88f-->
Derin öğrenmenin klasik doğrusal cebir, kalkülüs ve olasılığa kattığı şey *ölçektir*: bunları elle hesaplamanın söz konusu bile olamayacağı milyonlarca veya milyarlarca değişkene uygularız. Bunu yapmak, bundan sonraki her bölümün hazır kabul ettiği iki yazılım sütununa dayanır: derlenmiş işlemleri CPU'lar ve GPU'lar üzerinde paralel olarak tüm sayı dizilerine birden uygulayan *tensör kütüphaneleri* ile keyfi sayısal programların türevini mekanik olarak alan *otomatik türev alma*.

<!--en:f80eaf99-->
Bu bölüm söz konusu ön koşullarda hızlı ve uygulamalı bir giriş sunar. NumPy, doğrusal cebir ve çok değişkenli kalkülüs konularında kendinizi zaten rahat hissediyorsanız aşina olduğunuz kısımlara göz gezdirerek geçebilirsiniz; yine de sonraki bölümler ikisine de sürekli dayandığı için otomatik türev alma üzerine :numref:`sec_autograd` ve standart hatalar ile istatistiksel tahmin üzerine :numref:`sec_prob` kısımlarını okumanızı öneririz. Tam ispatlar ve türetimler içeren daha derin bir kuramsal temel için *Derin Öğrenme İçin Matematik* ekimiz doğrusal cebir (:numref:`chap_mdl-linear-algebra`), kalkülüs (:numref:`chap_mdl-calculus`) ile olasılık ve istatistiği (:numref:`chap_mdl-probability-statistics`) tüm ayrıntılarıyla geliştirir.

<!--en:f95cd064-->
Derin Öğrenmenin Matematiksel Temelleri ve Yazılım Sütunları<br>**tensörler · veri ön işleme · doğrusal cebir · kalkülüs · otomatik türev alma · olasılık**

<!--en:6cf1b367-->
::: {.slide title="Derin Öğrenme Neden İki Yeni Yazılım Sütununa İhtiyaç Duyar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:ae10ee56-->
- **Ölçek skaler kodu işlevsiz bırakır:** 256 görüntülük tek bir Fashion-MNIST yığını $200{,}704$ piksel barındırır; temel modeller adım başına $10^9\text{--}10^{12}$ ağırlık günceller.

<!--en:a3dfb076-->
- **1. sütun (bitişik tensör çekirdekleri):** Veriyi kutusuz RAM/VRAM tamponlarına paketler ve tüm yığınları SIMD/GPU hatları üzerinde dönüştürür.

<!--en:4f0d8e66-->
- **2. sütun (ters kip otomatik türev alma):** Tek bir geri taramada tüm $\nabla_{\mathbf{w}} L$ parametre gradyanlarını elde etmek üzere yürütme DAG'sini kaydeder.

<!--en:b7e16f22-->
- **İstatistiksel temel:** Test kümesi belirsizliğini sınırlar ($\sigma/\sqrt{n}$) ve Bayes kuralı yoluyla inançları günceller.

<!--en:0b98ef17-->
::: {.slide title="Tam Bir Makine Öğrenmesi Yinelemesinin Anatomisi"}

<!--en:23989a1a-->
[Öğrenme Döngüsü]{.kicker}

<!--en:9a266d27-->
- **Veriden tensörlere:** Ham tabloları ayrıştırın, sızıntı olmadan boşlukları doldurun ve yığınları bitişik `float32` / `bfloat16` tamponlarına paketleyin.

<!--en:f26dd743-->
- **İleri geçiş:** Yığınlanmış $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ matris çarpımları aracılığıyla girdileri sınıf logitlerine izdüşürün.

<!--en:23471840-->
- **Kayıp ve geri tarama:** Skaler $L$ kaybını değerlendirin ve $\nabla_{\mathbf{W}} L$ gradyanını hesaplamak için vektör-Jacobi çarpımlarını geriye yayın.

<!--en:5ce4354d-->
- **Adım ve istatistiksel değerlendirme:** Parametreleri güncelleyin ve sonlu örneklem hata çubuklarını nicelendirin.

<!--en:1505df49-->
::: {.slide title="Her Bölümü Sabitleyen Somut Çalışma Örnekleri"}

<!--en:05adf916-->
[Pedagojik Omurga]{.kicker}

<!--en:a48d1fdf-->
- **Tensörler ve doğrusal cebir (`images` yığını):** $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ biçiminde düzleştirilip $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ ile çarpılan `(256, 1, 28, 28)` şekilli Fashion-MNIST mini yığını.

<!--en:e733e01c-->
- **Veri ön işleme (`house_tiny.csv`):** Eksik oda sayıları, kategorik çatı türleri ve $500\times$ ölçek farkları olan 10 ev.

<!--en:ab706a3d-->
- **Kalkülüs ve otomatik türev alma (doğru kaybı ve akış denetimi):** 3 nokta üzerinde $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$ uydurma ve Python döngüleri üzerinden türev alma.

<!--en:3f8a21a9-->
- **Olasılık (yazı-tura ve tarama testi):** $1/\sqrt{n}$ güven bantları ve iki aşamalı Bayesçi tıbbi tanı.

<!--en:caba10a0-->
::: {.slide title="Ön Bilgiler ve Matematik Ekinde Nasıl Yol Alınır?"}

<!--en:123f19cf-->
[Çalışma Rehberi]{.kicker}

<!--en:9b3735d4-->
- **Uygulamalı sistem odağı:** Her kavram şekiller, veri türleri, bellek örtüşmesi ve gradyanlar için doğrudan çalıştırılabilir çerçeve koduyla eşleşir.

<!--en:094e4495-->
- **Mutlaka okunması gereken bölümler:** NumPy ve kalkülüsü bilseniz bile DAG anlambilimi (`detach`, yerinde güncelleme tehlikeleri) için **otomatik türev alma bölümünü** ve sonlu örneklem standart hataları için **olasılık bölümünü** inceleyin.

<!--en:168f56e1-->
- **Derin kuramsal ispatlar:** SVD, matris kalkülüsü özdeşlikleri ve MLE asimptotikleri için **Matematik Eki içindeki §{num:chap_mdl-linear-algebra}, §{num:chap_mdl-calculus} ve §{num:chap_mdl-probability-statistics} numaralı bölümlere** göz atın.
