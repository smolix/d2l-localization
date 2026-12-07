<!--en:dfe88535-->
# Geri Yayılım

<!--en:93f840b7-->
:numref:`sec_mlp-implementation` içinde Fashion-MNIST MLP modelimizin tüm $203{,}530$ parametresini elle tek bir türev bile yazmadan eğittik: otomatik türev alma her gradyanı bizim yerimize hesapladı. :numref:`sec_autograd` içinde genel ilkeyi gördük: ters mod otomatik türev alma ileri geçişi bir hesaplama çizgesi olarak kaydeder ve zincir kuralını skaler kayıptan geriye doğru yürütür.

<!--en:3c8bfbcf-->
Bu bölümde çok katmanlı algılayıcılar için o kara kutuyu açıyoruz. Tüm bir MLP yalnızca **üç yerel matris kalkülüsü kuralı** gerektirir: matris çarpımı, yayınlanan *ek girdi* (bias) toplama ve eleman bazlı aktivasyon. Bunların üzerinden geçmek üç temel mühendislik sorusunu yanıtlar:

<!--en:6130e6f7-->
1. Tek bir geri geçiş, yüz binlerce kısmi türevi tek bir ileri geçişin aritmetik maliyetinin en fazla yaklaşık $2\times$ kadarıyla nasıl hesaplar?

<!--en:68bc102c-->
2. Eğitim neden çıkarımdan çok daha fazla GPU belleği tüketir ve bu bellek neden mini yığın büyüklüğü $n$ ve derinlik $K$ ile doğrusal ölçeklenir?

<!--en:6ee47c78-->
3. Ölü ReLU birimleri ile kaybolan/patlayan gradyanlar geri yinelemeden mekanik olarak nasıl doğar?

<!--en:7c4f2d09-->
## Hesaplama Çizgeleri

<!--en:f5edf441-->
### Küçük Bir Çizge

<!--en:113b7acd-->
Ters mod türev almayı en yalın biçimiyle gözden geçirmek için $a = 2, b = 1, c = -3$ noktasında üç skalerli $e = (a + b)\,c$ ifadesini ele alalım (:numref:`fig_mdl-mlp-backprop-small`). *İleri geçiş* (soldan sağa) $u = a + b = 3$ ve $e = u\,c = -9$ değerlerini hesaplar. *Geri geçiş* (sağdan sola) başlangıç değeri olarak $\partial e / \partial e = 1$ atar ve düğüm başına bir yerel türev uygular:

<!--en:02aae982-->
- $e = u\,c$ çarpma düğümünde: $\partial e / \partial u = c = -3$ ve $\partial e / \partial c = u = 3$.

<!--en:34bcecc4-->
- $u = a + b$ toplama düğümünde: $\partial u / \partial a = \partial u / \partial b = 1$, dolayısıyla $\partial e / \partial a = \partial e / \partial b = -3$.

<!--en:d9319349-->
![$a = 2, b = 1, c = -3$ noktasında $e = (a + b)\,c$ ifadesinin hesaplama çizgesi; ileri değerleri (siyah gösterimli) ve ters mod türevleri olan $\partial e / \partial (\cdot)$ değerlerini (kırmızı) gösterir.](../img/mdl-mlp-backprop-small.svg)

<!--en:dc037565-->
Burada şimdiden görülebilen iki evrensel kurala dikkat edin: (i) bir toplama düğümü gelen gradyanı her toplanana değiştirmeden kopyalarken bir çarpma düğümü gelen gradyanı *diğer* çarpanla çarpar (bu da ileri geçişin $u$ ve $c$ değerlerini önbelleğe almasını gerektirir); (ii) geri geçiş çizgeyi *ters topolojik sırada* dolaşır.

<!--en:2abc79ed-->
### Bir MLP'nin Çizgesi

<!--en:f1ab404a-->
Şimdi $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$, $\mathbf{b}^{(1)} \in \mathbb{R}^h$, $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$, $\mathbf{b}^{(2)} \in \mathbb{R}^q$ parametrelerine ve $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$ biçiminde $\ell_2$ ağırlık sönümü cezasına sahip tek gizli katmanlı MLP modelimizi (:numref:`fig_forward`) bir $\mathbf{X} \in \mathbb{R}^{n \times d}$ mini yığını üzerinde ele alalım:

<!--en:0d0c3a5d-->
Burada $L$, mini yığın üzerindeki ortalama çapraz entropi kaybı ve $\|\mathbf{W}\|_{\textrm{F}}^2 = \sum_{r,j} w_{rj}^2$ ise Frobenius normunun karesidir.

<!--en:d0836c3f-->
![Ağırlık sönümlü tek gizli katmanlı bir MLP'nin ($d = 784, h = 256, q = 10$) ileri geçişine ait hesaplama çizgesi. Parametre düğümleri gölgelidir; her ağırlık matrisi hem kendi afin katmanını hem de $s$ düzenlileştirme cezasını besler.](../img/mdl-mlp-forward-graph.svg)

<!--en:17b008a9-->
## Bir MLP Boyunca Geri Yayılım

<!--en:798c3056-->
### Matrisler İçin Yerel Kurallar

<!--en:0f7bdb09-->
Herhangi bir $\mathbf{A}$ matrisi için $\mathbf{A}$ ile *birebir aynı şekle* sahip $(\partial J / \partial a_{ij})$ kısmi türevler matrisini $\partial J / \partial \mathbf{A}$ ile yazarız. Üç yerel vektör-Jacobi kuralı (:numref:`subsec_mdl-layer-vjp`) bir MLP'nin her katmanını işler:

<!--en:7fd937bb-->
1. **Matris çarpımı ($\mathbf{X} \in \mathbb{R}^{n \times d}, \mathbf{W} \in \mathbb{R}^{d \times h}$ ile $\mathbf{A} = \mathbf{X}\mathbf{W}$):** Yukarı akış gradyanı $\mathbf{G} = \partial J / \partial \mathbf{A} \in \mathbb{R}^{n \times h}$ verildiğinde $a_{ij} = \sum_r x_{ir} w_{rj}$ olduğundan zincir kuralı $\partial J / \partial w_{rj} = \sum_i x_{ir} g_{ij}$ ve $\partial J / \partial x_{ir} = \sum_j g_{ij} w_{rj}$ sonuçlarını ya da matris biçiminde şu ifadeleri verir:
   $$
   \frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top \mathbf{G}, \qquad
   \frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\,\mathbf{W}^\top.
   $$
   :eqlabel:`eq_backprop-matmul`
   Şekiller burada tam yerine oturur: $\mathbf{X}^\top\mathbf{G}$ çarpımı $(d \times n)(n \times h) = d \times h$ boyutundadır ($\mathbf{W}$ ile eşleşir) ve $\mathbf{G}\mathbf{W}^\top$ çarpımı $(n \times h)(h \times d) = n \times d$ boyutundadır ($\mathbf{X}$ ile eşleşir). Tıpkı skaler çarpmada olduğu gibi $\partial J / \partial \mathbf{W}$ türevini hesaplamak önbelleğe alınmış $\mathbf{X}$ girdisini gerektirirken $\partial J / \partial \mathbf{X}$ türevini hesaplamak hata sinyalini $\mathbf{W}^\top$ üzerinden geriye doğru yayar.

<!--en:786b77d2-->
2. **Yayınlanan ek girdi toplama ($\mathbf{b} \in \mathbb{R}^h$ ile $\mathbf{Z} = \mathbf{A} + \mathbf{b}$):** $b_j$ elemanı $j$. sütunun her $i$ satırına eklendiğinden $\partial J / \partial \mathbf{A} = \mathbf{G}$ hiç değişmeden doğrudan geçerken $\partial J / \partial \mathbf{b} = \mathbf{G}^\top\mathbf{1}_n$ ifadesi $\mathbf{G}$ gradyanını $n$ örnek (satır) boyunca toplar.

<!--en:32d98056-->
3. **Eleman bazlı aktivasyon ($\mathbf{H} = \phi(\mathbf{Z})$):** $h_{ij} = \phi(z_{ij})$ yalnızca $(i, j)$ elemanına bağlı olduğundan yukarı akış gradyanı yerel aktivasyon eğimiyle eleman bazında (Hadamard çarpımı $\odot$) kapılanır:
   $$\frac{\partial J}{\partial \mathbf{Z}} = \frac{\partial J}{\partial \mathbf{H}} \odot \phi'(\mathbf{Z}).$$

<!--en:e2e02f72-->
### Geri Geçiş

<!--en:a55b8c8b-->
$\partial J / \partial \mathbf{O} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$ (:numref:`subsec_softmax_and_derivatives`; burada $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{O})$ ve $\mathbf{Y} \in \{0, 1\}^{n \times q}$ one-hot etiket matrisidir) ile $\partial s / \partial \mathbf{W}^{(k)} = \lambda \mathbf{W}^{(k)}$ ifadelerinden başlayarak üç kuralımızı çıktıdan girdiye doğru ters topolojik sırada uygulamak eksiksiz MLP geri geçişini verir:

<!--en:aa31ea54-->
Genel bir $K$ katmanlı MLP ($\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}, \mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$) için her $k = K-1, \ldots, 1$ katmanı birebir aynı iki adımlı modülü yürütür:

<!--en:7bf4dd3f-->
### Çözümlü Bir Örnek

<!--en:b248a355-->
:eqref:`eq_backprop-mlp` ile verilen adımları çok küçük bir ağ üzerinde ($n = 1, d = h = 2, q = 1$, ReLU aktivasyonu, sıfır ek girdi, $\lambda = 0$ ve karesel kayıp $L = \frac{1}{2}(o - y)^2$) elle izleyelim:

<!--en:46a61340-->
İleri geçişte (:numref:`fig_mdl-mlp-backprop-graph`), $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} = \begin{bmatrix} -1 & 2 \end{bmatrix}$, $\mathbf{H} = \mathrm{ReLU}(\mathbf{Z}) = \begin{bmatrix} 0 & 2 \end{bmatrix}$ (1. birim etkin değildir), $o = \mathbf{H}\mathbf{W}^{(2)} = -2$ ve $L = \frac{1}{2}(-2)^2 = 2$ olur. Geri geçişte $\partial L / \partial o = o - y = -2$ ve

<!--en:e83fafed-->
Dikkat edilirse $\partial L / \partial \mathbf{W}^{(1)}$ matrisinin birinci sütununun tamamı sıfırdır: $z_1 = -1 < 0$ olduğundan $\phi'(z_1) = 0$ değeri, $\partial L / \partial h_1 = -4$ yukarı akış gradyanının 1. birimi besleyen herhangi bir ağırlığa ulaşmasını engeller.

<!--en:2fd42c2f-->
![:eqref:`eq_backprop-example` ile verilen çözümlü örnek için ileri değerler (siyah gösterimli) ve geri gradyanlar (kırmızı). $z_1 = -1 < 0$ olduğundan ReLU kapısı $\partial L / \partial z_1$ türevini ve $\partial L / \partial \mathbf{W}^{(1)}$ matrisinin birinci sütununu sıfırlar.](../img/mdl-mlp-backprop-graph.svg)

<!--en:4f5d3d74-->
### Bir Mini Yığın Üzerinde Geri Geçişi Kontrol Etme

<!--en:70adbda6-->
:eqref:`eq_backprop-mlp` ifadelerini `mlp_backward` içinde gerçekleştirelim ve rastgele bir $256 \times 784$ mini yığın ($h = 256, q = 10, \lambda = 10^{-3}$) üzerinde 64 bit kayan nokta hassasiyetinde her çerçevenin otomatik türev almasıyla karşılaştırarak doğrulayalım:

<!--en:118d7b60-->
:numref:`sec_mlp-implementation` içindeki boyutların ve ilklemenin birebir aynısıyla ve $\lambda = 10^{-3}$ eklenerek rastgele 256 örnekli bir mini yığın üretelim ve `mlp_backward` fonksiyonunu her çerçevenin yerleşik otomatik türev alma mekanizmasıyla karşılaştıralım. Gradyan kontrollerine ilişkin en iyi uygulamayı izleyerek kodu 64 bit kayan nokta hassasiyetinde (~$10^{-16}$ yuvarlama tabanı en küçük cebirsel hataları bile temiz biçimde yakalar) çalıştırıyor ve parametre tensörü başına maksimum göreli uyuşmazlığı raporluyoruz.

<!--en:b1140cd7-->
Her parametre gradyanı, çift hassasiyetli makine epsilonu olan $2.2 \times 10^{-16}$ değerinin birkaç katı mertebesindeki $10^{-15}$ göreli hata sınırı içinde otomatik türev almayla örtüşür.

<!--en:08580c55-->
## Bellek ve Hesaplama

<!--en:7fa4ab64-->
### Saklanan Aktivasyonlar ile Parametre Belleği

<!--en:9269bfbf-->
:eqref:`eq_backprop-mlp` ifadelerine bakıldığında, geri geçiş sırasında $\partial J / \partial \mathbf{W}^{(2)}$ ve $\partial J / \partial \mathbf{W}^{(1)}$ gradyanlarını hesaplamak ileri geçişin $\mathbf{X}$, $\mathbf{H}$ (ReLU için $\mathbf{Z} > 0$ maskesini de kodlar) ve $\hat{\mathbf{Y}}$ tensörlerini saklamasını gerektirir. Mini yığın büyüklüğü $n = 256$ olan Fashion-MNIST MLP modelimizde ($d = 784, h = 256, q = 10$) önbelleğe alınan bu tensörler

<!--en:266b7ecd-->
tutar ve şimdiden $203{,}530$ parametreyi ($\approx 0.8\textrm{ MB}$) aşar. $K$ katmanlı bir ağda aktivasyon belleği *hem* yığın büyüklüğü $n$ *hem de* derinlik $K$ ile doğrusal büyür; oysa çıkarım bir sonraki katmanı hesaplar hesaplamaz her katmanın aktivasyonlarını atabilir.

<!--en:bb419b69-->
### Aritmetik Maliyet

<!--en:45c6d9f1-->
İleri geçişte her örnek $d h + h q = 784 \times 256 + 256 \times 10 = 203{,}264$ çarp-topla işlemi yapar. Geri geçişte her $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ iç matris çarpımı aynı büyüklükte *iki* geri matris çarpımı doğururken (ağırlıklar için $\mathbf{H}^{(k-1)\top}\mathbf{G}$ ve alttaki aktivasyonlar için $\mathbf{G}\mathbf{W}^{(k)\top}$), ilk katman yalnızca $\mathbf{X}^\top\mathbf{G}_Z$ çarpımına ihtiyaç duyar ($\partial J / \partial \mathbf{X}$ gerekli olmadığından). İki katmanlı MLP modelimizde geri geçiş bu nedenle $d h + 2 h q = 205{,}824$ çarp-topla sürer, yani ileri geçişle hemen hemen aynıdır: işin neredeyse tamamı ilk katmandadır ve tek bir geri çarpıma ihtiyaç duyar. Derin bir ağda ise hemen her katman iç katman olduğundan geri geçiş ileri geçişin $\sim 2\times$ kadarına, tam bir eğitim adımı da kabaca $3\times$ ileri çıkarım maliyetine ulaşır. Her iki durumda da $203{,}530$ türevin tamamı bir veya iki ek ileri geçişe mal olurken tek yönlü bir sonlu fark *tek bir* skaler parametre için bir ek ileri geçiş harcar.

<!--en:30ac03ff-->
## Özet

<!--en:c3f7335d-->
Çok katmanlı bir algılayıcı boyunca geri yayılım, ters topolojik sırada uygulanan üç yerel matris kuralına indirgenir: $\mathbf{A} = \mathbf{X}\mathbf{W}$ matris çarpımları için $\partial J / \partial \mathbf{W} = \mathbf{X}^\top\mathbf{G}$ ve $\partial J / \partial \mathbf{X} = \mathbf{G}\mathbf{W}^\top$, yayınlanan ek girdiler için $\mathbf{G}^\top\mathbf{1}$ satır toplamı ve aktivasyonlar için $\mathbf{G} \odot \phi'(\mathbf{Z})$ eleman bazlı kapılaması; bir parametre hem veri kaybını hem de ağırlık sönümünü beslediğinde ise gelen gradyanlar toplanır. $\mathbf{X}^\top\mathbf{G}$ her katmanın ileri girdilerine bağlı olduğundan eğitim, ileri tarama boyunca ara aktivasyonları önbelleğe almak zorundadır ve yığın büyüklüğü ile derinlikle doğrusal büyüyen $O(nKh)$ bellek gerektirir. Bunun karşılığında tek bir geri tarama tüm parametre gradyanlarını bir ileri geçişin en fazla yaklaşık iki katı FLOP maliyetiyle hesaplar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:449eeca1-->
1. **Bir katmanın Jacobi tensörü.** Skaler $J$ değerinin $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ matrisine göre gradyanı $\mathbf{W}^{(2)}$ ile aynı şekildedir. $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} \in \mathbb{R}^{n \times q}$ matrisinin $\mathbf{W}^{(2)}$ matrisine göre türevi ise dört indisin her bileşimi için bir $\partial o_{ij} / \partial w_{rt}$ elemanı içeren daha büyük bir nesnedir.
    1. $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ tensörünün kaç elemanı vardır ve bunların kaç tanesi sıfırdan farklı olabilir?
    1. $\mathbf{H}^\top \partial J / \partial \mathbf{O}$ ifadesini elde etmek için $\partial J / \partial w_{rt} = \sum_{i, j} (\partial J / \partial o_{ij})(\partial o_{ij} / \partial w_{rt})$ zincir kuralını hesaplayın.
    1. $n = 256$ ile :numref:`sec_mlp-implementation` içindeki MLP için $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ tensörü 32 bit kayan nokta biçiminde ne kadar bellek tutardı? Geri yayılımın onu neden hiçbir zaman oluşturmadığını açıklayın.

<!--en:808a22a0-->
1. **Daha derin bir ağın belleği.** $d$ girdili, $q$ çıktılı ve $K - 1$ gizli katmanı $h$ genişliğinde ReLU katmanları olan $K$ katmanlı bir MLP'nin $n$ örnekli mini yığınlar üzerinde eğitildiğini düşünün.
    1. Metindeki $K$ katmanlı adımı kullanarak geri geçişin okuduğu değerleri listeleyin ve sayın. Parametreleri sayın.
    1. Tahmin işlemi, bir sonraki katman kullanır kullanmaz her değeri atabilir. Tahmin işleminin herhangi bir anda tuttuğu en büyük değer sayısını bulun.
    1. $d = 784$, $h = 256$ ve $q = 10$ için $K = 2$ ve $K = 11$ durumlarında saklanan değerlerin parametre sayısını aştığı en küçük mini yığın büyüklüğünü bulun.

<!--en:1db58f6f-->
1. [code] **Gradyan kontrolü.** Otomatik türev almadan önce elle yazılmış bir geri geçiş sonlu farklarla kontrol edilirdi.
    1. $\mathbf{W}^{(1)}$ matrisinden bir $w$ elemanı seçin ve `mlp_backward` fonksiyonunun verdiği gradyanı $\epsilon = 10^{-1}, 10^{-2}, \ldots, 10^{-7}$ için bir kez 32 bit, bir kez de 64 bit kayan nokta hassasiyetinde $\bigl(J(w + \epsilon) - J(w - \epsilon)\bigr) / (2\epsilon)$ merkezi farkıyla karşılaştırın. Göreli hatayı logaritmik eksenlerde $\epsilon$ değerine karşı çizin.
    1. Eğrilerin biçimini açıklayın. Hangi hata $\epsilon$ ile azalır, hangisi artar ve her bir hassasiyette nerede dengelenirler?
    1. Bir ön aktivasyon sıfırın $\epsilon$ komşuluğuna düştüğünde doğru bir gradyanda bile kontrol başarısız olabilir. Nedenini ve bundan nasıl kaçınılacağını açıklayın.

<!--en:5fc8b664-->
1. **İleri mod.** Geri yayılım çıktıda $\partial J / \partial J = 1$ başlangıç değerini atar ve çizgeyi geriye doğru tarar. İleri mod türev alma ise seçilmiş tek bir skaler $w$ parametresinde $\partial w / \partial w = 1$ başlangıç değerini atar ve ileriye doğru tarar: her düğüm kendi değerinin $w$ parametresine göre türevini girdilerinin türevlerinden hesaplar.
    1. :eqref:`eq_backprop-example` içindeki ağ için $\mathbf{W}^{(1)}$ matrisinin her elemanına bir tarama düşecek biçimde ileri modu kullanarak $\partial L / \partial \mathbf{W}^{(1)}$ gradyanını yeniden hesaplayın.
    1. Bu ağın altı ağırlık gradyanının tamamını elde etmek için her bir mod kaç taramaya ihtiyaç duyar? Ters modun yalnızca bir kez hesapladığı hangi çarpımları ileri mod her taramada yeniden hesaplar?

    *Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/),
    Problem 7.12 ve 7.13'ten uyarlanmıştır.*

<!--en:346234ed-->
1. [extended] **Otomatik türev motoru.** ● Minyatür bir otomatik türev alma motoru kurun ve :eqref:`eq_backprop-example` içindeki ağın gradyanlarını yeniden hesaplamak için kullanın.
    1. Her sonuç için girdilerini ve onu üreten işlemi (hesaplama çizgesini) kaydeden, `+`, `*` ve `relu` işlemlerini destekleyen skaler bir `Value` sınıfı yazın. (*İpucu:* `__add__` ve `__mul__` metotlarını, her biri üst düğümlerine referanslar ve gradyanı bir adım yayan küçük bir fonksiyon tutan yeni bir `Value` döndürecek biçimde gerçekleştirin.)
    1. `backward()` metodunu gerçekleştirin: çizgeyi topolojik olarak sıralayın, çıktının gradyanına $1$ başlangıç değerini atayın ve her düğümün gradyanını üst düğümlerine aktarmasını sağlayarak düğümleri ters sırada ziyaret edin. Bir değer birden çok kez kullanıldığında gradyanların (`=` değil `+=` ile) *biriktiğinden* emin olun.
    1. Motorunuzla :numref:`fig_mdl-mlp-backprop-small` çizgesini ve :eqref:`eq_backprop-example` çözümlü örneğini (matris çarpımlarını skalerlere açarak) yeniden hesaplayın ve gradyanları bu bölümde türetilenlerle karşılaştırın.
    1. Skaler bir $x$ girdisinin $i = 1, 2, 3$ için $v_i = f_i(x)$ değerlerini, $m = v_1 + v_2 + v_3$ ara değerini, $j = 1, 2, 3$ için $p_j = g_j(m)$ değerlerini ve $L = p_1 + p_2 + p_3$ kaybını ürettiği zinciri ele alın. $\alpha_i = f_i'(x)$ ve $\beta_j = g_j'(m)$ yazın. Yollar üzerinden toplam olarak yazılan zincir kuralı $x$'ten $L$'ye her biri $\alpha_i \beta_j$ çarpımıyla katkıda bulunan $3 \times 3 = 9$ yol sayar. Motorunuzun bunun yerine $m$ noktasında gradyanı bir kez biriktirerek $(\alpha_1 + \alpha_2 + \alpha_3)(\beta_1 + \beta_2 + \beta_3)$ çarpımını hesapladığını gösterin ve bu paylaşımın derin ağlarda geri yayılımı neden hesaplanabilir tuttuğunu açıklayın.

    *Andrej Karpathy,
    [micrograd](https://github.com/karpathy/micrograd),
    `micrograd/engine.py` kaynağından uyarlanmıştır.*
   :exlabel:`ex_backprop-autograd-engine`

<!--en:d24f2249-->
[Tartışmalar](https://d2l.discourse.group/t/102)

<!--en:cefa09b6-->
MLP'lerde Geri Yayılım ve Hesaplama Çizgeleri<br>**ters mod YÇÇ'ler · yerel matris kuralları · 5 satırlık MLP geri geçişi · aktivasyon belleği ve FLOP maliyeti**

<!--en:ffe91e05-->
::: {.slide title="Tek Bir Geri Geçiş Neden Tüm 203 530 Gradyanı Hesaplar?"}

<!--en:00b9344a-->
[Kara Kutuyu Açma]{.kicker}

<!--en:150ba285-->
- **Sonlu farklar ile ters mod:** Her bir skaler $w \pm \epsilon$ ağırlığını tedirgin etmek adım başına $203{,}530$ ileri geçiş gerektirirdi; ters mod türev alma *tüm* parametre gradyanlarını **tek bir ileri geçişin en fazla $\sim 2\times$ FLOP maliyetiyle** hesaplar.

<!--en:7dad2e69-->
- **Paylaşılan ara katman hataları:** Geri yayılım her katmanın $\partial J / \partial \mathbf{Z}^{(k)}$ yukarı akış duyarlılığını yukarıdan aşağıya *bir kez* hesaplar ve tek bir matris çarpımıyla $\partial J / \partial \mathbf{W}^{(k)}$ gradyanını okur.

<!--en:dae56e1b-->
- **Eğitimin bellek bedeli:** $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$ çarpımını oluşturmak, her gizli katmanın ileri aktivasyonunu $O(nKh)$ GPU RAM alanında önbelleğe almayı gerektirir.

<!--en:80281870-->
::: {.slide title="Üç Düğümlü Hesaplama Çizgesi: İleri ve Geri"}

<!--en:c166b87e-->
[Hesaplama Çizgeleri · Skaler Yapı]{.kicker}

<!--en:f8e88bd0-->
Ters mod türev almayı en yalın biçimiyle görmek için $a = 2, b = 1, c = -3$ noktasında $e = (a + b)\,c$ ifadesini izleyin:

<!--en:1c1dfb36-->
- **İleri geçiş (soldan sağa):** Ara değerleri hesaplar ve önbelleğe alır: $u = a + b = 3$, ardından $e = u\,c = -9$.

<!--en:7d09f9a6-->
- **Geri geçiş (sağdan sola):** Başlangıç değeri olarak $\partial e / \partial e = 1$ atar ve ters topolojik sırada düğüm başına bir yerel türev uygular:
  - **Çarpma düğümü ($e = u\,c$):** Önbelleğe alınan *diğer* girdiyle yer değiştirip ölçekler: $\partial e / \partial u = c = -3$ ve $\partial e / \partial c = u = 3$.
  - **Toplama düğümü ($u = a + b$):** Gelen gradyanı her iki dala değiştirmeden yönlendirir: $\partial e / \partial a = \partial e / \partial b = -3$.

<!--en:31d7c373-->
::: {.slide title="Düzenlileştirilmiş Bir MLP'nin Hesaplama Çizgesi"}

<!--en:c632b454-->
[Hesaplama Çizgeleri · Matris YÇÇ]{.kicker}

<!--en:eadc9beb-->
Bir $\mathbf{X} \in \mathbb{R}^{n \times d}$ mini yığını için $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$ biçiminde $\ell_2$ ağırlık sönümüne sahip tek gizli katmanlı MLP modelimiz yönlü çevrimsiz bir çizge oluşturur:

<!--en:5a589966-->
- **İleri geçiş zinciri:** $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ $\to$ $\mathbf{H} = \phi(\mathbf{Z})$ $\to$ $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$:
  $$J = L(\mathbf{O}, \mathbf{Y}) + s$$

<!--en:885d08d9-->
- **Dallanan parametre düğümleri (gölgeli):** Her $\mathbf{W}^{(k)}$ ağırlık matrisi *iki* alt düğümü besler: kendi afin katmanını ve $s$ Frobenius cezasını.

<!--en:a7ab9a20-->
- **Dallanmalarda çok değişkenli zincir kuralı:** Bir düğüm birden çok aşağı akış yolunu beslediğinde geri gradyanı, çıkan tüm kenarlar boyunca dönen gradyanların **toplamıdır** (`+=`).

<!--en:fb6750af-->
::: {.slide title="Yerel Kural 1: A = XW Matris Çarpımı"}

<!--en:304ee12b-->
[Yerel Matris Kalkülüsü]{.kicker}

<!--en:0c4a8f41-->
- **Koordinat açılımı:** $w_{rj}$ elemanı $j$. sütundaki her $i$ örneğini etkilerken ($\sum_i x_{ir} g_{ij}$), $x_{ir}$ elemanı $i$. satırdaki her $j$ çıktı birimini etkiler ($\sum_j g_{ij} w_{rj}$).

<!--en:8f36b97e-->
- **Şekil kilidi kontrolü:** $\mathbf{X}^\top\mathbf{G}$, $(n \times d)$ ile $(n \times h)$ boyutlarını $(d \times h)$ boyutuna çarpmanın *tek* yoludur ve önbelleğe alınmış $\mathbf{X}$ ileri girdisini gerektirir.

<!--en:00b8514b-->
::: {.slide title="Yerel Kurallar 2 ve 3: Yayınlanan Ek Girdiler ve Aktivasyonlar"}

<!--en:304ee12b-2-->
[Yerel Matris Kalkülüsü]{.kicker}

<!--en:e634be2f-->
- **Yayınlanan ek girdi ($\mathbf{Z} = \mathbf{A} + \mathbf{b}$):** $\mathbf{G}$ gradyanını $\mathbf{A}$ matrisine değiştirmeden kopyalar ve yığın ekseni boyunca toplar (`G.sum(axis=0)`).

<!--en:93d29a19-->
- **Eleman bazlı aktivasyon ($\mathbf{H} = \phi(\mathbf{Z})$):** Yukarı akış gradyanını $\phi'(z_{ij})$ yerel eğimiyle eleman eleman (Hadamard çarpımı $\odot$) kapılar.

<!--en:b68ad3e4-->
::: {.slide title="Bir MLP'nin Eksiksiz Beş Satırlık Geri Geçişi"}

<!--en:f7d3012f-->
[Geri Taramayı Birleştirme]{.kicker}

<!--en:f545a8c8-->
- **Yukarıdan aşağıya kredi ataması:** Softmax logitlerinde $\mathbf{G}_{\mathbf{O}} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$ başlangıç değerini atar ve $\nabla\mathbf{W}^{(2)} = \mathbf{H}^\top\mathbf{G}_{\mathbf{O}} + \lambda\mathbf{W}^{(2)}$ gradyanını okur.

<!--en:08e384b5-->
- **Gizli hata yönlendirmesi:** $\mathbf{G}_{\mathbf{O}}\mathbf{W}^{(2)\top}$ çarpımını gizli birimlere geri yansıtır, $\odot\,\phi'(\mathbf{Z})$ ile kapılar ve $\nabla\mathbf{W}^{(1)} = \mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} + \lambda\mathbf{W}^{(1)}$ ifadesini oluşturur.

<!--en:21e3f219-->
::: {.slide title="K Katmana Genelleştirme: Geri Yineleme"}

<!--en:66910ece-->
[Derin MLP Yinelemesi]{.kicker}

<!--en:ae9382f3-->
- **İki adımlı katman modülü:** Her $k = K - 1, \ldots, 1$ gizli katmanı yukarı akış hatalarını $\mathbf{W}^{(k+1)\top}$ üzerinden yansıtır, $\odot\,\phi'(\mathbf{Z}^{(k)})$ ile kapılar ve $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$ çarpımını okur.

<!--en:2140e1df-->
- **Derinlik boyunca çarpım zinciri:** $\mathbf{W}^{(k)\top}$ ve $\phi'(\mathbf{Z}^{(k)})$ ile tekrar tekrar çarpmak, derin ağlarda gradyanların neden kaybolduğunu veya patladığını açıklar.

<!--en:0fe6ad9f-->
::: {.slide title="Çözümlü Sayısal Örnek: Elle İleri ve Geri Geçiş"}

<!--en:0a27393b-->
[Çözümlü Örnek · Sayılar]{.kicker}

<!--en:f5c368f1-->
- **Kurulum ($2 \to 2 \to 1$ ReLU):** $\mathbf{X} = [1, 2]$, $\mathbf{W}^{(1)} = \begin{bmatrix} 1 & 0 \\ -1 & 1 \end{bmatrix}$, $\mathbf{W}^{(2)} = [2, -1]^\top$, $y = 0$, $L = \frac{1}{2}(o - y)^2$.

<!--en:de1aec6c-->
- **İleri:** $\mathbf{Z} = [-1, 2] \to \mathbf{H} = [0, 2] \to o = -2 \to L = 2$.

<!--en:ad645a55-->
- **Geri:** $\partial L/\partial o = -2 \implies \nabla\mathbf{H} = [-4, 2] \implies \nabla\mathbf{Z} = [-4, 2] \odot [0, 1] = [0, 2]$; bu işlem $\nabla\mathbf{W}^{(1)}$ matrisinin 1. sütununu sıfırlar.

<!--en:a3be2b57-->
::: {.slide title="Geri Çizgede Ölü ReLU Kapısını Görselleştirme"}

<!--en:b9fee103-->
[Çözümlü Örnek · Çizge]{.kicker}

<!--en:d8c8e724-->
Hesaplama çizgesi üzerindeki ileri değerleri (siyah gösterimli) ve ters mod türevleri (kırmızı) incelemek, **ölü bir ReLU biriminin** öğrenmeyi mekanik olarak nasıl dondurduğunu açıklar:

<!--en:b0688692-->
- **Sıfırlanan gelen sütun:** 1. birimin $\partial L / \partial h_1 = -4$ gibi büyük bir yukarı akış duyarlılığı olsa bile negatif $z_1 = -1 < 0$ ön aktivasyonu ReLU eğimini $\phi'(z_1) = 0$ yapar.

<!--en:63815ea4-->
- **Veri kümesi genelinde etkin değilse kalıcı durma:** $\partial L / \partial z_1 = 0$ kapılaması $\partial L / \partial \mathbf{W}^{(1)}$ matrisinin birinci sütununun tamamını ($\begin{bmatrix} 0 & 0 \end{bmatrix}^\top$) sıfırlar; dolayısıyla $\mathbf{W}^{(1)}$ matrisinin 1. sütunu hiçbir zaman güncellenmez.

<!--en:550d1a10-->
::: {.slide title="Beş Satırlık Geri Geçişi Kodda Gerçekleştirme"}

<!--en:871c4e3e-->
[Geri Yayılımı Otomatik Türevle Doğrulama]{.kicker}

<!--en:7cd802aa-->
Beş matris denklemi doğrudan `mlp_backward(X, Y, W1, b1, W2, b2, lambd)` fonksiyonuna aktarılır:

<!--en:ade79fab-->
ReLU için $\mathbf{H}$ (veya $\mathbf{Z}$) tensörünü saklamak, `G_Z = (G_O @ W2.T) * (Z > 0)` satırındaki `(Z > 0)` ikili maskesini hesaplamaya yeter.

<!--en:5d96c8cb-->
::: {.slide title="Float64 Gradyan Kontrolü: Otomatik Türevle 10⁻¹⁵ Düzeyinde Eşleşme"}

<!--en:871c4e3e-2-->
[Geri Yayılımı Otomatik Türevle Doğrulama]{.kicker}

<!--en:25b33e0d-->
Hem `mlp_backward` fonksiyonunu hem de çerçevenin `autograd` mekanizmasını rastgele bir $256 \times 784$ mini yığın üzerinde 64 bit kayan nokta (`float64`, makine epsilonu $\approx 2.2 \times 10^{-16}$) hassasiyetinde çalıştırmak, türetimimizi $10^{-15}$ göreli hata içinde doğrular:

<!--en:14347382-->
::: {.slide title="Eğitim Neden Çıkarımdan Daha Fazla Bellek Kullanır?"}

<!--en:24f0683f-->
[Sistem Maliyeti · Aktivasyon Belleği]{.kicker}

<!--en:cb40bdc7-->
- **Çıkarım ($O(nh)$ RAM):** Bir sonraki katman biter bitmez her katmanın aktivasyon tamponunun üzerine yazar.

<!--en:b197aa82-->
- **Eğitim ($O(nKh)$ RAM):** Geri geçiş $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$ çarpımını oluşturana dek $\mathbf{X}$ ($0.80\textrm{ MB}$), $\mathbf{H}$ ($0.26\textrm{ MB}$) ve $\hat{\mathbf{Y}}$ ($0.01\textrm{ MB}$) tensörlerini önbellekte tutmalıdır.

<!--en:27d97f97-->
- **Yığın ölçeklenmesi:** $n = 256$ büyüklüğünde 1 gizli katmanlı bir MLP için bile önbelleğe alınan aktivasyonlar ($1.08\textrm{ MB}$) model parametrelerini ($0.81\textrm{ MB}$) aşar.

<!--en:c5d73f20-->
::: {.slide title="Aritmetik Maliyet: Derin Ağlarda Geri Geçiş Neden İleri Geçişin ~2× Kadarıdır?"}

<!--en:1848d3ca-->
[Sistem Maliyeti · FLOP]{.kicker}

<!--en:58a4b519-->
- **İleri geçiş (görüntü başına $203{,}264$ çarp-topla):** Katman başına bir matris çarpımı hesaplar ($\mathbf{X}\mathbf{W}^{(1)}$ ve $\mathbf{H}\mathbf{W}^{(2)}$).

<!--en:92762c7a-->
- **Geri geçiş (görüntü başına $205{,}824$ çarp-topla):** Her iç ileri matris çarpımı $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$, birebir aynı FLOP sayısına sahip **iki** geri matris çarpımı doğurur ($\mathbf{H}^{(k-1)\top}\mathbf{G}$ ve $\mathbf{G}\mathbf{W}^{(k)\top}$).

<!--en:799c3afa-->
- **3× pratik kuralı:** 2 katmanlı MLP modelimizde geri geçiş yaklaşık ileri geçiş kadardır (ilk katman $\partial J/\partial \mathbf{X}$ hesabını atlar); derin ağlarda hemen her katman iç katman olduğundan geri geçiş $\approx 2\times$ ileri FLOP ve tam bir eğitim adımı $\approx 3\times$ çıkarım FLOP maliyetindedir.

<!--en:043907fd-->
::: {.slide title="Ters Mod Karşısında İleri Mod ve Sonlu Farklar"}

<!--en:9420b48e-->
[Sistem Maliyeti · Algoritmik Karşılaştırma]{.kicker}

<!--en:54396114-->
Skaler bir $J: \mathbb{R}^P \to \mathbb{R}$ ($P = 203{,}530$) kaybı için derin öğrenme neden ileri mod türev alma veya sayısal sonlu farklar yerine ters mod geri yayılıma dayanır?

<!--en:01373feb-->
| Türev alma yöntemi | Tek bir taramanın hesapladığı | $\nabla J \in \mathbb{R}^P$ için gereken tarama | Aktivasyon belleği | Adım başına toplam FLOP ($P = 203{,}530$) |

<!--en:e3dcea2a-->
| **Sonlu farklar** $\frac{J(w+\epsilon)-J(w-\epsilon)}{2\epsilon}$ | $1$ skaler yönlü türev | $P$ (veya merkezi $2P$) | $O(nh)$ (önbellek yok) | $\sim 203{,}530 \times$ ileri ($\sim 4 \times 10^{10}$) |

<!--en:c19f1d9c-->
| **İleri mod** (başlangıç $\dot{w}_i = 1$) | 1 ağırlık için $\partial (\cdot) / \partial w_i$ teğetleri | $P$ ileri tarama | $O(nh)$ (önbellek yok) | $\sim 203{,}530 \times$ ileri |

<!--en:ef868ba6-->
| **Ters mod (geri yayılım)** (başlangıç $\bar{J} = 1$) | **Tüm** ağırlıklar için $\partial J / \partial (\cdot)$ eşlenikleri | **$1$ geri tarama** | **$O(nKh)$ önbellekli** | **$\sim 3 \times$ ileri ($\sim 6 \times 10^5$)** |

<!--en:f75f89af-->
Ters mod çok girdili ($P \gg 1$) skaler çıktılar için $O(1)$ tarama gerektirirken ileri mod yalnızca çıktılar girdilerden fazla olduğunda ($q \gg P$) tercih edilir.

<!--en:b73cda75-->
::: {.slide title="Kavram Kontrolü: Şekiller, Bellek Ölçeklenmesi ve Jacobi Matrisleri"}

<!--en:ffcb46a8-->
[Kavram Kontrolü]{.kicker}

<!--en:4281f3c3-->
Geri yayılım mekaniğine ve sistem ölçeklenmesine hakimiyetinizi sınayın:

<!--en:3b454001-->
1. **Dış çarpım toplamı:** Yığın büyüklüğü $n = 256$ olan Fashion-MNIST MLP modelimizde $\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}}$ çarpımı $(784, 256) \times (256, 256) = (784, 256)$ şeklindedir. $i = 1, \ldots, 256$ örnekleri üzerinden bir toplam olarak yazıldığında her örnek hangi kerte-1 matrisle katkıda bulunur?

<!--en:16d46932-->
2. **10 katmanlı aktivasyon belleği:** MLP modelimizi $256$ genişliğinde $10$ gizli katmana ($n = 256$) derinleştirirsek parametre belleğine kıyasla eğitim mini yığın başına kaç megabayt `float32` aktivasyon önbelleğe almalıdır?

<!--en:e6a84cac-->
3. **Neden tam Jacobi tensörü oluşturulmaz?** $(n, q, h, q) = (256, 10, 256, 10)$ şeklindeki tam 4B $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ tensörü açıkça bellekte oluşturulsaydı ne kadar `float32` bellek kaplardı?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:53e1aa1d-->
1. **Dış çarpımların toplamı:** $\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} = \sum_{i=1}^{256} \mathbf{x}_i \mathbf{g}_{\mathbf{z}, i}^\top$; burada $\mathbf{x}_i \in \mathbb{R}^{784}$ vektörü $i$. örneğin girdisi ve $\mathbf{g}_{\mathbf{z}, i} \in \mathbb{R}^{256}$ onun ön aktivasyon gradyanıdır.

<!--en:f3de1c92-->
2. **Derinlik 10'da bellek:** $\mathbf{X}$ ($200{,}704$) + $10 \times \mathbf{H}^{(k)}$ ($10 \times 65{,}536$) + $\hat{\mathbf{Y}}$ ($2{,}560$) $= 858{,}624$ kayan nokta $\approx 3.43\textrm{ MB}$ ($795{,}658$ parametreyi $\approx 3.18\textrm{ MB}$ aşar).

<!--en:d32644ad-->
3. **Tam Jacobi patlaması:** Yalnızca küçük çıktı katmanı için bile $256 \times 10 \times 256 \times 10 \times 4\textrm{ B} \approx 26.2\textrm{ MB}$. Vektör-Jacobi çarpımları $\mathbf{H}^\top\mathbf{G}_{\mathbf{O}}$ hesabını doğrudan $256 \times 10$ ($10\textrm{ KB}$) boyutuna daraltır.

<!--en:d95790c1-->
::: {.slide title="Özet: Çok Katmanlı Algılayıcılarda Geri Yayılım"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:5df37c66-->
| İleri işlem | Önbellekteki tensör(ler) | Geri parametre gradyanı | Geri girdi gradyanı | FLOP / bellek ölçeklenmesi |

<!--en:80ccfd86-->
| **Doğrusal $\mathbf{A} = \mathbf{X}\mathbf{W}$** | $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W} \in \mathbb{R}^{d \times h}$ | $\frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top\mathbf{G}$ | $\frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\mathbf{W}^\top$ | $2 \times n d h$ geri çarp-topla |

<!--en:04c254f1-->
| **Yayınlanan ek girdi $\mathbf{Z} = \mathbf{A} + \mathbf{b}$** | Yok | $\frac{\partial J}{\partial \mathbf{b}} = \mathbf{G}^\top\mathbf{1}_n$ (satır toplamı) | $\frac{\partial J}{\partial \mathbf{A}} = \mathbf{G}$ | $O(nh)$ toplam; ek önbellek yok |

<!--en:6abceaea-->
| **Aktivasyon $\mathbf{H} = \phi(\mathbf{Z})$** | $\mathbf{Z}$ (veya ReLU için $\mathbf{H}$) | Yok | $\frac{\partial J}{\partial \mathbf{Z}} = \mathbf{G} \odot \phi'(\mathbf{Z})$ | $O(nh)$ eleman bazlı; $\phi' = 0$ ise ölü |

<!--en:05c831e6-->
| **Ağırlık sönümü $s = \frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$** | $\mathbf{W}$ | $\frac{\partial J}{\partial \mathbf{W}}$ gradyanına $+\lambda\mathbf{W}$ ekler | Yok | YÇÇ dalı gelen gradyanları toplar |

<!--en:382af61b-->
| **Tam $K$ katmanlı MLP taraması** | $\mathbf{X}, \mathbf{H}^{(1 \dots K-1)}, \hat{\mathbf{Y}}$ | 1 ters geçişte tüm $\mathbf{W}^{(k)}, \mathbf{b}^{(k)}$ | $\mathbf{G}\mathbf{W}^{(k)\top} \odot \phi'$ yayar | $\sim 2\times$ ileri FLOP; $O(nKh)$ RAM |
