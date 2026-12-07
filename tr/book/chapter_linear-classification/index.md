<!--en:768360f4-->
# Doğrusal Sınıflandırma

<!--en:0bb62bb9-->
:numref:`chap_regression` içinde amacımız bir evin satış fiyatı gibi sürekli bir niceliği tahmin etmekti. Pek çok görev ise bunun yerine ayrık bir kategori ister: çevrim içi bir katalog fotoğrafı bir gömleği, bir paltoyu ya da bir sandaleti betimler; hiçbir şeyin "5.5" değerini değil. Kategorileri yalnızca 1'den 10'a kadar numaralandırıp doğrusal regresyon çalıştırmak ağır biçimde başarısız olur; çünkü bu yaklaşım sanki kazak, pantolon ile elbisenin tam ortasında duruyormuş gibi keyfi bir sıralama dayatırken modelin kalibre edilmiş belirsizliği ("büyük olasılıkla gömlek, belki kazak") ifade etmesini de engeller.

<!--en:586df2de-->
Sevindirici biçimde regresyon eğitimi düzeneklerimizin neredeyse tamamı (mini yığın veri yükleyicileri, vektörleştirilmiş ileri geçişler, otomatik türev alma ve mini yığınlı SGD) doğrudan *sınıflandırmaya* taşınır. Yalnızca üç bileşen değişir: sırasız kategorileri *one-hot vektörler* aracılığıyla temsil ederiz, kategori başına bir doğrusal puan (*logit*) hesaplayıp bunları *softmax* fonksiyonuyla bir olasılık dağılımına normalleştiririz ve karesel hatanın yerine (tıpkı karesel hatanın Gauss gürültüsünden doğması gibi kategorik bir etiket modeli altında maksimum olabilirlikten türetilen) *çapraz entropi kaybını* koyarız. Bu kitaptaki hemen her sinir ağı sınıflandırıcısı, büyük dil modellerine varıncaya dek bu softmax katmanıyla sonlanır ve bu kayıp altında eğitilir.

<!--en:c5bbaa25-->
İlk olarak softmax regresyonunu ve çapraz entropi kaybını formüle ediyor, $\hat{\mathbf{y}} - \mathbf{y}$ artık gradyanını türetiyor ve bunu Shannon bilgi teorisiyle ilişkilendiriyoruz (:numref:`sec_softmax`). Ardından yeniden kullanılabilir bir `FashionMNIST` görüntü işlem hattı kuruyor (:numref:`sec_fashion_mnist`) ve softmax regresyonunu hem sıfırdan hem de özlü biçimde gerçekleştiriyoruz (:numref:`sec_softmax_scratch`); bu sırada hataları karışıklık matrisleri ve öğrenilmiş $28 \times 28$ şablonlarla tanılarken kayan nokta taşmasını ve alt taşmasını birleşik log-sum-exp kaybıyla gideriyoruz.

<!--en:3a0e3086-->
Sınıflandırmanın regresyondan keskin biçimde ayrıldığı yer, bölümün ikinci yarısını kaplayan *değerlendirme* ve *devreye alma* aşamalarıdır. Pozitif örnekler nadir olduğunda ya da hatalar eşit olmayan maliyetler taşıdığında ham doğruluk yanıltıcı olur; bu da kesinlik, duyarlılık, maliyete duyarlı eşikler ve kalibrasyon tanılamalarını motive eder (:numref:`sec_classification`). Dengeli sınıflarda bile sonlu bir test kümesi, tekrar tekrar kullanıldığında aşınan istatistiksel hata çubukları taşır ve bizi Hoeffding sınırlarına, uyarlamalı aşırı öğrenmeye ve Vapnik-Chervonenkis (VC) kuramına götürür (:numref:`chap_classification_generalization`). Son olarak :numref:`sec_environment-and-distribution-shift`, devreye alma verileri eğitim dağılımından uzaklaştığında ne olacağını sorar; önem ağırlıklı ortak değişken kayması düzeltmesini, karışıklık matrisi tabanlı etiket kayması tahminini ve kontrolden çıkan geri besleme döngülerine karşı savunmaları geliştirir.

<!--en:53a3d02e-->
Sınıflandırma İçin Doğrusal Sinir Ağları: Logitlerden Güvenilir Kararlara<br>**one-hot etiketler · softmax · çapraz entropi · Fashion-MNIST · kalibrasyon · genelleme · dağılım kayması**

<!--en:f8833c6b-->
::: {.slide title="Sınıflandırma Neden Kendi Kaybına ve Tanılamalarına İhtiyaç Duyar?"}

<!--en:1f3b154f-->
[Temel Zorluk]{.kicker}

<!--en:6846f0a9-->
Sırasız ayrık bir kategoriyi ($y \in \{1, \ldots, q\}$) tahmin etmek, sürekli regresyondan üç temel noktada ayrılır:

<!--en:a88f331f-->
- **Keyfi tam sayı kodları geometriyi bozar:** Karesel kayıp altında on giysiyi $1$ ile $10$ arasında numaralandırmak, tişört ($1$) $\to$ bot ($10$) hatasını tişört ($1$) $\to$ pantolon ($2$) hatasından $81\times$ daha fazla cezalandırır.

<!--en:8b78f045-->
- **Ham doğruluk bakışımsız başarısızlıkları gizler:** $1\%$ hastalık yaygınlığı altında her zaman *sağlıklı* tahmini yapmak, hasta bireylerin $0\%$ kadarını yakalarken $99\%$ doğruluk puanı alır.

<!--en:3f28b9a2-->
- **Test kümeleri yalnızca kendi dağılımlarına kefil olur:** Kaynak dağılımda $85\%$ doğruluk veren doğrusal bir model, devreye alma kayması altında $\sim 50\%$ düzeyine çökebilir.

<!--en:5ab41206-->
::: {.slide title="Regresyondan Sınıflandırmaya: Neler Değişir?"}

<!--en:a1c79e72-->
[Modelleme Tarifi]{.kicker}

<!--en:416c0c4a-->
Regresyon eğitim işlem hattımız (mini yığın yükleyicileri, vektörleştirilmiş GEMM, otomatik türev ve SGD) üç hedefli güncellemeyle aynen taşınır:

<!--en:b8e2a924-->
- **One-hot hedef ve çoklu logit başlığı:** Skaler $y \in \mathbb{R}$ ve $\hat{y}$ yerine one-hot $\mathbf{y} \in \{0, 1\}^q$ ile $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$ üzerinden normalleştirilen $q$ afin logit $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$ kullanılır.

<!--en:e3dd7b1d-->
- **Çapraz entropi olabilirlik kaybı:** Gauss karesel hatasının yerini kategorik negatif log-olabilirlik $l(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$ alır.

<!--en:92befe33-->
- **Özdeş artık gradyan biçimi:** Logit gradyanı, tahmin eksi hedef olan $\nabla_{\mathbf{o}}\, l = \hat{\mathbf{y}} - \mathbf{y}$ ifadesine sadeleşir.

<!--en:5ae0c3fe-->
::: {.slide title="§{num:chap_classification}: Mimari ve Yol Haritası"}

<!--en:99e0030a-->
[Bölüm Yol Haritası]{.kicker}

<!--en:7e143e5a-->
Altı bölüm matematiksel formülasyon ve kıyaslama verisinden gerçekleştirime, karar ölçütlerine, istatistiksel güvencelere ve devreye alma gürbüzlüğüne doğru ilerler:

<!--en:c8693da4-->
- **Model ve işlem hattı (§{sec_softmax}–§{sec_softmax_scratch}):** Softmax olasılıkları, çapraz entropi kaybı, Fashion-MNIST `DataModule` ($60\text{k} + 10\text{k}$ giysi), `Classifier` temel sınıfı, $10\times 10$ karışıklık matrisleri ve birleşik LogSumExp kaybı.

<!--en:7f5ddf9f-->
- **Kararlar, sınırlar ve kayma (§{sec_classification}–§{sec_environment-and-distribution-shift}):** Kesinlik/duyarlılık, Bayes maliyet eşikleri, ECE kalibrasyonu, test kümesi hata çubukları ($\le 0.5/\sqrt{n}$), uyarlamalı aşırı öğrenme, VC boyutu ve ortak değişken/etiket kayması düzeltmesi.

<!--en:268ead54-->
::: {.slide title="Her Bölüm Boyunca Somut Sürekli Kıyaslamalar"}

<!--en:4ed205ed-->
[Deneysel Dayanaklar]{.kicker}

<!--en:f91443c1-->
Bu bölümdeki her kavram somut sayılara ve tekrarlanabilir deneylere dayandırılmıştır:

<!--en:58cb1508-->
- **Çekirdek model (§{sec_softmax}–§{sec_softmax_scratch}):** $2\times 2$ oyuncak logitler $(1.0, 2.2, 0.3) \to (0.21, 0.69, 0.10)$ ($0.37\text{ nats}$); $10$ dönemde $\sim 83\%$ doğrulama doğruluğuna ulaşan $7{,}850$ parametreli Fashion-MNIST sınıflandırıcısı.

<!--en:a0955624-->
- **Denetim ve kayma (§{sec_classification}–§{sec_environment-and-distribution-shift}):** $1\%$ yaygınlıklı tarama ($90\%$ duyarlılık $\to 15.4\%$ kesinlik, $100:1$ maliyette $\tau^* \approx 1\%$); $n=10\text{k}$ değerinde $\pm 0.7\%$ normal yarıçap ve $\pm 1.4\%$ Hoeffding yarıçapı; önem ağırlıklandırma ($\sim 55\% \to 95\%$) ve $\mathbf{C}^{-1}\boldsymbol{\mu}$ etiket kayması geri kazanımı.

<!--en:55017918-->
::: {.slide title="Kavram Kontrolü ve Bölüm Çalışma Rehberi"}

<!--en:7a972241-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:73302fd2-->
§{sec_softmax} konusuna geçmeden önce bölüme zemin hazırlayan üç temel soruyla sezginizi sınayın:

<!--en:0b028eac-->
1. **Çıktı sayısı:** $28 \times 28$ boyutlu görüntüler üzerindeki 10 sınıflı doğrusal bir sınıflandırıcı neden doğrusal regresyonda kullanılan $785$ parametre yerine $7{,}850$ parametre gerektirir?

<!--en:9c4d1a39-->
2. **Sayısal aralık:** Tek hassasiyetli kayan nokta (`float32`) aritmetiğinde matematiksel oran $1$ olduğu halde $\exp(1000) / (\exp(1000) + \exp(0) + \exp(0))$ ifadesini hesaplamak neden `NaN` döndürür?

<!--en:4deeeb78-->
3. **Değerlendirme kesinliği:** $10{,}000$ görüntülük bir test kümesinde $83\%$ doğruluk civarında iki model arasında $0.3$ yüzde puanlık fark varsa bu fark örnekleme gürültüsünden istatistiksel olarak ayırt edilebilir mi?

<!--en:c5f3f3eb-->
**Yanıtlar:** **(1)** $q = 10$ sınıfın her biri, $j$ sınıfını diğerlerinin tümüne karşı puanlamak için kendi $784$ piksellik ağırlık vektörüne $\mathbf{w}_j$ ve ek girdisine $b_j$ ihtiyaç duyar ($784 \times 10 + 10 = 7{,}850$). **(2)** `float32`, $\exp(88.7) \approx 3.4 \times 10^{38}$ civarında `inf` değerine taşar ve oranı $\infty / \infty = \texttt{NaN}$ haline getirir; önce $\max_k o_k = 1000$ değerini çıkarmak tüm üsleri $\le 0$ düzeyinde tutar. **(3)** Hayır: $\epsilon = 0.17$ ve $n = 10{,}000$ değerlerinde tek bir modelin standart hatası $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.38$ yüzde puanıdır ($95\%$ yarıçapı $\pm 0.74$ puan).
