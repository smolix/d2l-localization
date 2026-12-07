<!--en:dbe3d8d5-->
# Yapay Veri

<!--en:c9dd53f3-->
Gerçek dünya veri kümeleri dağınıktır ve daha da kötüsü hiçbir zaman bir yanıt anahtarıyla birlikte gelmez: gerçek konut kayıtları üzerinde yeni bir algoritma eğitip bir $\hat{\mathbf{w}}$ ağırlık vektörü elde ettiğinizde, veriyi üreten gerçek $\mathbf{w}^*$ parametrelerini ya da indirgenemez gürültü tabanını bilmenin hiçbir yolu yoktur. Deneyimli bir araştırmacı bir gerçekleştirimi gerçek verilerin üzerine salmadan önce, bilinen gerçek bir modelden üretilmiş *yapay veri* üzerinde sınar.

<!--en:007751a8-->
Yapay bir veri kümesinde öznitelik dağılımını, gerçek $\mathbf{w}^*$ ağırlıklarını ve $b^*$ ek girdisini, örneklem büyüklüğü $n$ değerini ve $\sigma$ gürültü düzeyini biz denetleriz. Bu bize kodumuz üzerinde iki doğrudan sınama olanağı verir: öğrenilen $(\hat{\mathbf{w}}, \hat{b})$ parametrelerinin $(\mathbf{w}^*, b^*)$ değerlerine yaklaşıp yaklaşmadığını sınayabilir ve son kaybı kuramsal $\frac{1}{2}\sigma^2$ gürültü tabanıyla karşılaştırabiliriz. Bu bölümde izleyen üç bölüm boyunca kullanacağımız yapay veri kümesini kuruyor, saçılım çizimlerini inceliyor ve referans kıyaslama ölçütü olarak en küçük kareler uyumunu hesaplıyoruz.

<!--en:ad7b0083-->
## Veriyi Üretme

<!--en:ef4135b1-->
Çok öznitelikli matris cebirini çalıştırırken görselleştirmeyi zahmetsiz tutmak için $d = 2$ öznitelikli $n = 1{,}000$ eğitim örneği üretiyoruz. Elemanları bağımsız standart normal $X_{ij} \sim \mathcal{N}(0, 1)$ olan $\mathbf{X} \in \mathbb{R}^{1000 \times 2}$ tasarım matrisini çekiyor ve etiketleri şu doğrusal modelden üretiyoruz:

<!--en:ceffe8eb-->
bunun için şu gerçek parametreleri

<!--en:ddd6fb7a-->
ve $\sigma = 0.01$ standart sapmalı toplamsal $\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$ Gauss gürültüsünü kullanıyoruz. $(\mathbf{X}\mathbf{w}^* + b^*)$ sinyalinin birkaç birim ölçeğinde değiştiğine, $\sigma = 0.01$ gürültüsünün ise yüzlerce kat daha küçük olduğuna dikkat edin; dolayısıyla sağlıklı her optimize edici $\mathbf{w}^*$ ve $b^*$ değerlerini binde birkaç pay içinde geri kazanmalıdır.

<!--en:11e04bc9-->
JAX açık fonksiyonel sözde rastgele anahtarlar kullandığından (:numref:`sec_ndarray`), veri üretecimiz durum bilgili anahtar yardımcısı `d2l.get_key` içinden çektiğimiz bir `key` olmak üzere fazladan bir argüman alır.

<!--en:0f375d73-->
$\mathbf{w}^* = (2, -3.4)$, $b^* = 4.2$ ve $\sigma = 0.01$ kullanarak $2{,}000$ örnek çekelim: ilk $1{,}000$ örneği eğitim için, kalan $1{,}000$ örneği ise doğrulama için ayıracağız. Doğrulama örnekleri bire bir aynı dağılımdan geldiği halde uydurma sırasında kendilerine hiç dokunulmadığından, kaybımızı bunlar üzerinde değerlendirmek modelin görülmemiş verileri ne kadar doğru tahmin ettiğini ortaya koyar; bu ayrımı :numref:`sec_generalization_basics` içinde yakından inceliyoruz.

<!--en:5245bfbb-->
`X` matrisinin her satırı iki boyutlu bir öznitelik vektörünü ve `y` tensörünün her satırı buna karşılık gelen skaler etiketi saklar. İlk örneği inceleyip $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$ gürültüsünü geriye doğru çıkarmak bize anında bir tutarlılık denetimi sağlar.

<!--en:3ad23f9c-->
İlk örneğimiz için matematiği elle doğrulayın: $2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ ifadesi küçücük $\mathcal{N}(0, 0.01^2)$ bozulması farkıyla $y^{(1)}$ değerine eşittir.

<!--en:27181f46-->
## Veriyi İnceleme

<!--en:f9f75fac-->
Herhangi bir model uydurmadan önce $y$ etiketini tek tek $x_1$ ve $x_2$ özniteliklerinin her birine karşı çizdirelim:

<!--en:91fc7890-->
Her saçılım çizimi beklenen işaretle belirgin bir doğrusal eğilim ortaya koyar: $y$ değeri $x_1$ ile yükselir (eğim $+2$) ve $x_2$ ile daha dik biçimde düşer (eğim $-3.4$). $\sigma = 0.01$ bu denli küçükken iki boyutlu her saçılım çizimi neden jilet inceliğinde bir doğru yerine kalın bir bant gibi görünür? Çünkü $y$ etiketini tek başına $x_2$ değişkenine karşı çizmek her noktanın $x_1$ içindeki değişimini görmezden gelir: çizilmeyen $2 x_1$ teriminin standart sapması $2$'dir ve bu da noktaların dikey konumunu birkaç birim genişliğinde bir banda yayar. Çok değişkenli bir ilişkinin marjinal iki boyutlu izdüşümlerine bakmak çizilmeyen koordinatları her zaman görünür dikey saçılımın içine katlar.

<!--en:afe3cea8-->
## Parametreleri Geri Kazanma

<!--en:956882f2-->
:numref:`subsec_linear-regression-analytic-solution` içinde kapalı biçimli normal denklemleri türettiğimize göre genişletilmiş $[\mathbf{X}, \mathbf{1}]$ tasarım matrisi üzerinde `lstsq` kullanarak 1000 örneğimiz üzerindeki tam $(\hat{\mathbf{w}}, \hat{b})$ en küçük kareler çözümünü hemen şimdi hesaplayalım. Bu hesaplama :numref:`sec_linear_scratch` içindeki mini yığınlı SGD'nin yakalamayı hedefleyeceği altın standart sonlu örneklem uyumunu verir:

<!--en:7c381e18-->
Şimdi gerçek tahmin hatalarını öngördüğümüz $\sigma / \sqrt{n}$ standart hatasının yanında yazdırıyoruz.

<!--en:fd42669e-->
`lstsq` görgül kaybı makine hassasiyetinde çözdüğünde bile $(\hat{\mathbf{w}}, \hat{b})$ gerçek $(2, -3.4, 4.2)$ değerlerinden dördüncü ondalık basamakta ayrılır. Bu küçücük uyuşmazlık sayısal hata değil, *istatistiksel tahmin hatasıdır*: 1000 adet $\boldsymbol{\epsilon}$ gürültü çekilişi tesadüfen $\mathbf{X}$ sütunlarıyla hafifçe ilintilenir ve en küçük kareler düzlemini $\sigma / \sqrt{n} = 0.01 / \sqrt{1000} \approx 3 \times 10^{-4}$ mertebesinde bir miktar eğer (:exref:`ex_synthetic-regression-data-recovery-under-noise` alıştırması). Bu çözücünün değil, verinin bir sınırıdır: tek bir çalıştırma şans eseri daha yakına düşebilse de bu 1000 gürültülü noktadan hesaplanan hiçbir yansız tahmin edicinin beklenen karesel hatası daha küçük olamaz (*Cramér-Rao sınırı*). Ayrıca :exref:`ex_synthetic-regression-data-misspecified` alıştırmasının incelediği üzere gerçek veri üretme fonksiyonu doğrusal olmadığında en küçük kareler öznitelik dağılımı üzerinde ona en iyi doğrusal yaklaşıklamayı bulur.

<!--en:30ac03ff-->
## Özet

<!--en:80072e72-->
$\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$ ve $\sigma = 0.01$ ile bilinen bir $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ doğrusal modelinden yapay veri üretmek, gerçek verilerin yoksun olduğu iki nicel kontrol sağlar: $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ düzeyinde indirgenemez bir kayıp tabanı ve bilinen gerçek parametreler. $y$ değerini tek bir $x_j$ koordinatına karşı çizmek çizilmeyen özniteliklerin değişimini dikey yayılımın içine katlayarak neredeyse gürültüsüz bir düzlemi geniş bir iki boyutlu banda dönüştürür. Tam bir en küçük kareler çözücüsü bile $(\mathbf{w}^*, b^*)$ ikilisinden $\sigma/\sqrt{n}$ mertebesinde ($n = 1{,}000$ için $\approx 3 \times 10^{-4}$) istatistiksel tahmin hatasıyla sapar ve bir sonraki bölümdeki yinelemeli optimizasyon için doğruluk hedefini belirler.

<!--en:2294243a-->
## Alıştırmalar

<!--en:26bd0fb8-->
1. [code] **Gürültü altında geri kazanım.** ● Aşağıdaki her ayar için :numref:`subsec_synthetic-regression-data-recovery` içindeki en küçük kareler uyumunu 1000 bağımsız veri kümesi üzerinde yineleyin ve ilk ağırlığın $\hat{w}_1 - w_1^*$ tahmin hatasının standart sapmasını ölçün.
    1. 1000 eğitim örneğiyle `noise` değerini $\{0.001, 0.01, 0.1, 1\}$ kümesi üzerinde, `noise=0.01` ile eğitim örneği sayısı $n$ değerini ise $\{10, 100, 1{,}000, 10{,}000\}$ kümesi üzerinde değiştirin. Her iki ölçümü de logaritmik eksenlerde $\sigma/\sqrt{n}$ öngörüsüne karşı çizin.
    1. Ölçümün $\sigma/\sqrt{n}$ ile %10 pay içinde uyuştuğu en küçük $n$ değerini bulun ve bu öngörünün arkasındaki hangi yaklaşıklamanın daha az örnekte bozulduğunu belirtin.
    1. $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$, $\tilde{\mathbf{w}}^* = (\mathbf{w}^*, b^*)$ ve $\hat{\tilde{\mathbf{w}}} = (\hat{\mathbf{w}}, \hat{b})$ yazın. Normal denklemlerden $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$ olduğunu gösterin ve buradan $\textrm{Cov}(\hat{\tilde{\mathbf{w}}}) = \sigma^2(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$ bağıntısını türetin. Ardından $\rho \in \{0, 0.9, 0.99\}$ için $x_1$ ve $z$ bağımsız standart normal değişkenler olmak üzere $x_2 = \rho x_1 + \sqrt{1 - \rho^2}\, z$ ile ilintili öznitelikler üretin. Bu formülden $\hat{w}_1$ standart hatasını tahmin edin, sayısal olarak kontrol edin ve ağırlıklar doğru değilken aynı dağılımdan çekilen yeni örnekler üzerindeki $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$ ile yapılan $\hat{\tilde{\mathbf{w}}}^\top \tilde{\mathbf{x}}$ tahminlerinin neden doğru kaldığını açıklayın.
   :exlabel:`ex_synthetic-regression-data-recovery-under-noise`

<!--en:7fb8973a-->
1. [code] **Uymayan bir model.** ● Etiketlerin artık özniteliklerin doğrusal bir fonksiyonunu izlememesi için her etikete $c = 0.5$ ile $c\,x_1^2$ terimini ekleyin ve bu bölümdeki gibi doğrusal modeli en küçük karelerle uydurun.
    1. $\mathbb{E}[x_1^2] = 1$ ve $\mathbb{E}[x_1^3] = 0$ özelliklerini kullanarak $\hat{w}_1$, $\hat{w}_2$ ve $\hat{b}$ arasından hangilerinin gerçek değerlerden ne kadar uzakta sonlanacağını tahmin edin.
    1. Tahmini $n \in \{100, 1{,}000, 10{,}000\}$ eğitim örneği için kontrol edin. $n$ büyüdükçe hangi tahmin hataları küçülür, hangileri küçülmez ve küçülenler $\sigma/\sqrt{n}$ ile nasıl karşılaştırılır?
    1. Yaklaşık üç standart hata olan $10^{-3}$ üzerindeki her parametre hatasını işaretleyen bir test bu bölümün verisi üzerinde doğru bir gerçekleştirimi geçirir. Aynı test bu veriler üzerinde doğru bir gerçekleştirimi hatalı ilan eder mi? Model veriye uymadığında böyle bir testi geçmenin ya da geçememenin size ne söyleyebileceğini açıklayın.
   :exlabel:`ex_synthetic-regression-data-misspecified`

<!--en:b667324b-->
1. **Kayıp tabanı ve dalgalanması.** Bir sonraki bölüm bir eğitim çalıştırmasını 1000 doğrulama örneği üzerindeki $\frac{1}{2}(\hat{y} - y)^2$ ortalaması olan doğrulama kaybıyla değerlendirir.
    1. Gerçek parametrelere sahip bir modelin yeni bir örnek üzerinde $\sigma^2/2$ beklenen kaybına sahip olduğunu ve başka hiçbir parametre kümesinin daha küçük bir beklenen kayba sahip olamayacağını gösterin. Doğru bir eğitim çalıştırmasının düzleştiği taban budur.
    1. $\epsilon \sim \mathcal{N}(0, \sigma^2)$ için $\mathbb{E}[\epsilon^4] = 3\sigma^4$ sağlanır. Tek bir örneğin $\frac{1}{2}\epsilon^2$ kaybının standart sapmasını ve buradan $n' = 1{,}000$ örnek üzerinde gerçek parametrelerin doğrulama kaybının standart hatasını tabanın bir kesri olarak hesaplayın.
    1. [code] Gerçek parametreleri çok sayıda bağımsız doğrulama kümesi üzerinde değerlendirerek her iki sayıyı da kontrol edin. Ardından ilk şıkkın sonucunu kullanarak beklenen kaybı doğrulama kaybının bir standart hatası kadar yükselten en küçük parametre hatasını bulun ve bir önceki alıştırmadaki $10^{-3}$ parametre hatası eşiğiyle karşılaştırın.
   :exlabel:`ex_synthetic-regression-data-loss-floor`

<!--en:e071e12b-->
[Tartışmalar](https://d2l.discourse.group/t/6662)

<!--en:be388e90-->
[Tartışmalar](https://d2l.discourse.group/t/6663)

<!--en:6f0f1fa4-->
[Tartışmalar](https://d2l.discourse.group/t/6664)

<!--en:b998e753-->
[Tartışmalar](https://d2l.discourse.group/t/17975)

<!--en:2ed41750-->
Yapay regresyon verisi: gerçek değer doğrulaması<br>
**bilinen parametreler · Gauss üreteci · gürültü tabanı · istatistiksel tahmin hatası**

<!--en:ff3e9dca-->
::: {.slide title="Makine Öğrenmesi Kodu Neden Yapay Veri Üzerinde Ayıklanır?"}

<!--en:66f66102-->
[Hata Ayıklama İkilemi]{.kicker}

<!--en:f6e6f2c3-->
- **Gerçek dünya belirsizliği:** Gerçek veride kayıp düzleştiğinde model mi yanlış belirtilmiştir, etiketler mi bozulmuştur yoksa kodda sessiz bir hata mı vardır?

<!--en:54e67ecc-->
- **Denetimli gerçek değerler:** $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$ ve $\sigma = 0.01$ ile $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ üretmek kurulum gereği doğrusal modeli ve karesel kaybı istatistiksel olarak en iyi kılar.

<!--en:4d99c362-->
- **Nicel geçti/kaldı ölçütü:** $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ kayıp tabanına inemeyen veya $(\mathbf{w}^*, b^*)$ ikilisini $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ payı içinde bulamayan her çalıştırma kodu mahkûm eder.

<!--en:d7691e62-->
::: {.slide title="Gerçek Veri Üretme Süreci"}

<!--en:697851d4-->
[Matematiksel Belirtim]{.kicker}

<!--en:4dc08b7b-->
- **Gerçek parametreler ve yüksek SNR:** $\mathbf{w}^* = (2, -3.4)^\top$ ağırlıkları, $b^* = 4.2$ ek girdisi ve $\sigma = 0.01$ gürültüsünden $400\times$ büyük olan $\sqrt{2^2 + (-3.4)^2} \approx 3.94$ sinyal standart sapması.

<!--en:e01df669-->
- **Eğitim/doğrulama ayrımı:** Bağımsız ve özdeş dağılımlı $2{,}000$ örnek çekmek uydurma için $1{,}000$ eğitim örneği ve örneklem dışı değerlendirme için $1{,}000$ doğrulama örneği sağlar.

<!--en:820c5e2f-->
::: {.slide title="Yapay Üreteci Gerçekleştirme"}

<!--en:88a2d6d8-->
[Vektörleştirilmiş Veri Üretimi]{.kicker}

<!--en:b4b76810-->
- **Açık `(-1, 1)` sütun şekli:** `w` tensörünü `(d, 1)` şekline getirmek `matmul(X, w)` çarpımının `(n, 1)` şekilli `eps` ile eşleşen `(n, 1)` boyutlu bir sütun üretmesini sağlar ve `(n, n)` dış toplam yayınlama felaketini önler.

<!--en:20fb2ed6-->
::: {.slide title="JAX İçinde Açık PRNG Anahtar Bölme" only="jax"}

<!--en:901bc94e-->
[Durumsuz Rastgelelik · JAX]{.kicker}

<!--en:0e314633-->
- **Anahtarlar neden bölünür?** Hem `X` hem de `eps` için *aynı* `key` değerini geçirmek özdeş normal rastgele değişkenler çekerdi; `jax.random.split` belirlenimci biçimde bağımsız `key1` ve `key2` alt anahtarları çatallandırır.

<!--en:c17ceb2e-->
::: {.slide title="Üretilen Tensörleri ve Gerçekleşen Gürültüyü İnceleme"}

<!--en:0c466f91-->
[Veride Tutarlılık Denetimi]{.kicker}

<!--en:f25e1fa3-->
$2{,}000$ örnek çekiyor ve ilk eğitim çiftini $(\mathbf{x}^{(1)}, y^{(1)})$ gerçekleşen $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$ gürültüsüyle birlikte inceliyoruz:

<!--en:4c44d0b0-->
Aritmetiği doğrudan doğrulayın: $2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ ifadesi $\sigma = 0.01$ mertebesindeki küçücük $\epsilon^{(1)}$ Gauss bozulması farkıyla gözlenen $y^{(1)}$ etiketiyle eşleşir.

<!--en:2fbb2298-->
::: {.slide title="2B Marjinal Saçılım Çizimleri Neden Kalın Bantlar Gibi Görünür?"}

<!--en:9914b045-->
[Geometrik Sezgi]{.kicker}

<!--en:458d70d1-->
$\sigma = 0.01$ küçücükse $y$ değerini $x_1$ ve $x_2$ değişkenlerine karşı çizmek neden jilet inceliğinde doğrular yerine birkaç birim genişliğinde kalın dikey bulutlar gösterir?

<!--en:149b790b-->
- **Dışlanan değişken izdüşümü:** $(x_1, x_2, y)$ 3B uzayında $1{,}000$ noktadan bir avuç nokta dışındakilerin tamamı eğik $y = 2x_1 - 3.4x_2 + 4.2$ düzleminin $\pm 0.03$ ($3\sigma$) komşuluğunda yer alır.

<!--en:7c7cd578-->
- **Çizilmeyen öznitelik varyansı:** $(x_2, y)$ düzlemine izdüşürmek her noktanın çizilmeyen $2x_1 \sim \mathcal{N}(0, 4)$ koordinatını dikey yayılıma ($\textrm{std} = 2.0$) katlarken, $(x_1, y)$ düzlemine izdüşürmek $-3.4x_2$ terimini ($\textrm{std} = 3.4$) katlar.

<!--en:93b1bc7d-->
Çok değişkenli bir fonksiyonun marjinal 2B saçılım çizimleri çizilmeyen özniteliklerin değişimini her zaman dikey saçılımın içine katlar.

<!--en:7360c17c-->
::: {.slide title="Gerçek Parametrelerin İndirgenemez Kayıp Tabanı"}

<!--en:42df1fda-->
[Kuramsal Kıyaslama]{.kicker}

<!--en:5ca1df46-->
- **İndirgenemez gürültü tabanı:** Gelecekteki $\epsilon \sim \mathcal{N}(0, \sigma^2)$ gürültü çekilişleri $\mathbf{x}$ vektöründen bağımsız olduğundan *hiçbir* tahminci $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ altında beklenen doğrulama kaybına ulaşamaz.

<!--en:15095610-->
- **Sonlu örneklem dalgalanması:** $n' = 1{,}000$ doğrulama örneği üzerinde $\frac{1}{2}\epsilon^2$ örneklem ortalaması $\sigma^2/\sqrt{2n'} \approx 2.2 \times 10^{-6}$ standart hatayla $5 \times 10^{-5}$ etrafında dalgalanır.

<!--en:06a33aae-->
::: {.slide title="Geri Kazanım I: Tahmin Hatası Gürültüde Doğrusaldır"}

<!--en:58261667-->
[İstatistiksel Geri Kazanım Çözümlemesi]{.kicker}

<!--en:2eff2f8a-->
- **Sinyal sadeleşmesi:** $\mathbf{y} = \tilde{\mathbf{X}}\tilde{\mathbf{w}}^* + \boldsymbol{\epsilon}$ bağıntısını normal denklemlere yerleştirmek gerçek $\tilde{\mathbf{w}}^*$ parametre vektörünü sadeleştirir.

<!--en:1075f988-->
- **Yansızlık ve gürültüsüz limit:** $\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$ olduğundan $\hat{\tilde{\mathbf{w}}}$ yansızdır ($\mathbb{E}[\hat{\tilde{\mathbf{w}}}] = \tilde{\mathbf{w}}^*$) ve $\sigma = 0$ iken $\tilde{\mathbf{w}}^*$ vektörünü makine hassasiyetinde geri kazanır.

<!--en:95fa89b9-->
::: {.slide title="Geri Kazanım II: Eşyönlü Öznitelikler X̃ᵀX̃ ≈ nI Yapar"}

<!--en:e1feba22-->
[Gram Matrisinde Büyük Sayılar Yasası]{.kicker}

<!--en:3168b44a-->
- **Köşegen yoğunlaşması:** $\frac{1}{n}\sum_{i=1}^n (x_j^{(i)})^2$ örneklem varyansları $\mathbb{E}[x_j^2] = 1$ etrafında sıkıca yoğunlaşır.

<!--en:9d5dac77-->
- **Köşegen dışı ayrışma:** $\frac{1}{n}\sum_{i=1}^n x_j^{(i)} x_k^{(i)}$ örneklem çapraz çarpımları $\mathbb{E}[x_j x_k] = 0$ etrafında yoğunlaşarak üç parametre hatasını birbirinden ayırır.

<!--en:7bea5ef7-->
::: {.slide title="Geri Kazanım III: σ/√n Standart Hata Tabanı"}

<!--en:51037c3f-->
[İstatistiksel Sınır]{.kicker}

<!--en:0933f563-->
- **Karekök örneklem ölçeklemesi:** Tahmin hatasını $10\times$ azaltmak $100\times$ daha fazla eğitim örneği ($n = 100{,}000$) gerektirirken, $\sigma$ değerini $10\times$ azaltmak hatayı anında $10\times$ küçültür.

<!--en:ba157fba-->
- **Tam kovaryans:** Öznitelikler eşdoğrusal olduğunda $\operatorname{Cov}(\hat{\tilde{\mathbf{w}}} \mid \tilde{\mathbf{X}}) = \sigma^2 (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$ şişer.

<!--en:3cc55571-->
::: {.slide title="Kodda En Küçük Kareler Referans Uyumunu Doğrulama"}

<!--en:bad5a28e-->
[Altın Standart Kıyaslama]{.kicker}

<!--en:a6d08a77-->
`lstsq` ile $n = 1{,}000$ eğitim örneğimiz üzerinde normal denklemleri çözüyor ve gerçek parametre hatalarını $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ ile karşılaştırıyoruz:

<!--en:a571df4e-->
- **Geçti/kaldı toleransı:** Bu bölümdeki yakınsamış her yinelemeli optimize edici $(\mathbf{w}^*, b^*)$ ikilisinin $\sim 10^{-3}$ ($\approx 3\text{ SE}$) komşuluğuna yerleşmelidir.

<!--en:c26d20c4-->
::: {.slide title="Kavram Kontrolü: Kayıp Tabanları, Örneklem Büyüklüğü ve Eşdoğrusallık"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:a53f3b8a-->
Yapay kıyaslamamızda yapılacak her değişikliğin nicel etkisini öngörün:

<!--en:bf23bb97-->
1. **Örneklem büyüklüğü ve gürültü:** (a) $n = 100, \sigma = 0.01$ ve (b) $n = 1{,}000, \sigma = 0.1$ olduğunda $\hat{w}_1$ standart hatası nedir?

<!--en:8c48b484-->
2. **Yanlış belirtilmiş ikinci dereceden terim:** Gerçek etiketlerin $x_1, x_2 \sim \mathcal{N}(0, 1)$ ile $y = 2x_1 - 3.4x_2 + 4.2 + 0.5x_1^2 + \epsilon$ sürecinden üretildiğini ve $\hat{y} = w_1 x_1 + w_2 x_2 + b$ doğrusal modelini uydurduğumuzu varsayın. $n \to \infty$ iken modellenmeyen $0.5x_1^2$ terimini hangi parametre soğurur?

<!--en:628ea3a3-->
3. **İlintili öznitelikler:** $x_2 = 0.99 x_1 + \sqrt{1 - 0.99^2}\,z$ ise tekil ağırlık hataları $|\hat{w}_j - w_j^*|$ neden $\sim 7\times$ patlarken aynı dağılımdan gelen yeni test noktalarındaki $\hat{\mathbf{w}}^\top\mathbf{x}$ tahminleri doğru kalır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:ca2b99de-->
1. (a) $\sigma / \sqrt{n} = 0.01 / \sqrt{100} = 10^{-3}$; (b) $0.1 / \sqrt{1000} \approx 3.16 \times 10^{-3}$.

<!--en:b068f1be-->
2. $\mathbb{E}[x_1^2] = 1$ ve $\mathbb{E}[x_1 \cdot x_1^2] = \mathbb{E}[x_1^3] = 0$ olduğundan ikinci dereceden $0.5x_1^2$ terimi $x_1$ ve $x_2$ değişkenlerine diktir ama ortalama etiketi $+0.5$ kaydırır; böylece $\hat{\mathbf{w}} \to (2, -3.4)^\top$ kalırken $\hat{b} \to 4.2 + 0.5 = 4.7$ olur.

<!--en:b38b5dce-->
3. $x_1 \approx x_2$ olduğunda $x_1 - x_2$ fark doğrultusunun varyansı küçücüktür ($1 - \rho = 0.01$) ve bu durum $\operatorname{Var}(\hat{w}_1 - \hat{w}_2)$ değerini şişirir; ancak aynı dağılımdan gelen yeni test noktalarında da $x_1 \approx x_2$ olduğundan bu noktalar yalnızca iyi belirlenmiş $\hat{w}_1 + \hat{w}_2$ toplamını yoklar.

<!--en:ba43a2dd-->
::: {.slide title="Özet ve Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:4f24074f-->
| Kıyaslama büyüklüğü | Formül / tanım | Sürekli örnekteki değer | Sonraki bölümlerdeki tanısal rolü |

<!--en:c31a22e8-->
| **Veri üreteci** | $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ | $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$, $\sigma = 0.01$ | Gerçek değerli doğrusal test düzeneği ($n = 1{,}000$ eğitim, $1{,}000$ doğrulama) |

<!--en:e3ccc6b9-->
| **İndirgenemez kayıp tabanı** | $\mathbb{E}[L(\mathbf{w}^*, b^*)] = \frac{1}{2}\sigma^2$ | $5 \times 10^{-5}$ (veya $\frac{1}{2}$ olmadan $\sigma^2 = 10^{-4}$) | Eğitim ve doğrulama kayıp eğrileri için hedef düzlük |

<!--en:6b9d7afe-->
| **Tahmin hatası** | $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$ | $\sigma = 0$ iken tam sıfır | İstatistiksel gürültü tabanını optimizasyon hatasından ayırır |

<!--en:3e6f3f25-->
| **Parametre standart hatası** | $\operatorname{SE}(\hat{w}_j) \approx \sigma / \sqrt{n}$ | $0.01 / \sqrt{1000} \approx 3.2 \times 10^{-4}$ | Geri kazanılan ağırlıklar için $3\text{ SE} \approx 10^{-3}$ geçti/kaldı toleransını belirler |
