<!--en:af0fe3df-->
# Sorgular, Anahtarlar ve Değerler

<!--en:c52a8f04-->
Yinelemeli bir sinir ağı (:numref:`sec_rnn`), daha sonraki bir tahminin hangi ayrıntılara ihtiyaç duyacağını bilmeden okuduğu her şeyi sabit boyutlu bir durum vektörüne sıkıştırır. Örneğin 1024 belirteç okuyan 768 gizli boyutlu yinelemeli bir model tüm 1024 konumu 768 sayıda özetlemek zorundadır.

<!--en:c1071ac6-->
Bir veritabanı kayıtları olduğu gibi saklayarak ve neyin getirileceğine yalnızca bir sorgu geldiğinde karar vererek erken sıkıştırmadan kaçınır. Ancak tam veritabanı araması süreksizdir: $\mathcal{D}=\{(2,10),(5,20)\}$ anahtar–değer çiftleri verildiğinde $q=5$ tam sorgusu $20$ değerini döndürürken $q=4$ hiçbir anahtarla eşleşmez. Gradyan inişiyle eğitim yapabilmek için kesin aramayı, her anahtarı örneğin negatif karesel uzaklık $a(q,k)=-(q-k)^2$ ile puanlayan ve bu puanları bir softmax aracılığıyla dışbükey ağırlıklara dönüştüren *yumuşak* bir aramayla değiştiririz. $q=4$ noktasında $2$ ve $5$ anahtarlarının puanları $-4$ ve $-1$ olur; bu puanlar $e^{-4}/(e^{-4}+e^{-1}) \approx 0.05$ ve $0.95$ ağırlıklarını ve $0.05 \cdot 10 + 0.95 \cdot 20 \approx 19.5$ ağırlıklı değerini verir. Çıktı sorguyla birlikte pürüzsüz biçimde değişir, saklanan istenildiği kadar kayda ölçeklenir ve sorgulama öncesinde sabit boyutlu bir darboğaz gerektirmez.

<!--en:00de58de-->
Bu türevlenebilir anahtar–değer araması *dikkat mekanizmasıdır* :cite:`Bahdanau.Cho.Bengio.2014`. Önce vektör sorgular, anahtarlar ve değerler için dikkat ortaklamasını biçimselleştirecek, ardından tek bir bant genişliği parametresinin aramanın keskinliğini denetlediği klasik parametresiz öncülü olan Nadaraya–Watson çekirdek regresyonunu inceleyeceğiz.

<!--en:347f47f9-->
## Türevlenebilir Arama Olarak Dikkat

<!--en:1a70b45a-->
$\mathcal{D} \stackrel{\textrm{def}}{=} \{(\mathbf{k}_1, \mathbf{v}_1),
\ldots, (\mathbf{k}_m, \mathbf{v}_m)\}$, $\mathbf{k}_i \in \mathbb{R}^{d}$ anahtarlarına ve $\mathbf{v}_i \in
\mathbb{R}^{d_v}$ değerlerine sahip $m$ anahtar–değer çiftinden oluşan bir veritabanı olsun. Bir $\mathbf{q} \in \mathbb{R}^{d}$ sorgusu verildiğinde *dikkat ortaklaması* değerlerin ağırlıklı bir toplamını döndürür:

<!--en:7cf1aaaf-->
burada $\alpha(\mathbf{q},\mathbf{k}_i) \ge 0$ ve $\sum_{i=1}^m
\alpha(\mathbf{q},\mathbf{k}_i) = 1$ koşulu sağlanır. Dolayısıyla çıktı tam arama (one-hot ağırlık vektörü) ile ortalama ortaklama ($1/m$ düzgün ağırlıkları) arasında aradeğerleme yapan dışbükey bir değer birleşimidir.

<!--en:85f808ce-->
Keyfi gerçel değerli $a(\mathbf{q},
\mathbf{k}_i)$ uyumluluk puanlarını dışbükey ağırlıklara eşlemek için softmax fonksiyonunu uygularız (:numref:`sec_softmax`):

<!--en:28d893ff-->
$\alpha_i = 1 / \big(1 + \sum_{j \neq i} e^{a_j - a_i}\big)$ olduğundan ağırlıklar yalnızca $a_j - a_i$ puan farklarına bağlıdır ve tüm anahtarlara sabit bir sayı eklenmesine karşı değişmezdir. Hem softmax hem de doğrusal birleşim $\mathbf{q}$, $\mathbf{k}_i$ ve $\mathbf{v}_i$ değişkenlerine göre türevlenebilirdir.

<!--en:4ba4e9fd-->
Somut bir vektör örneği olarak puanlama kuralını şöyle alalım: $a(\mathbf{q}, \mathbf{k}) = -\|\mathbf{q}

<!--en:884264f4-->
- \mathbf{k}\|^2$; burada sorgu $\mathbf{q} = (1, 1)$, anahtarlar $\mathbf{k}_1 = (1,
1)$, $\mathbf{k}_2 = (2, 1)$, $\mathbf{k}_3 = (0, 0)$ ve değerler $\mathbf{v}_1 = (1, 3)$, $\mathbf{v}_2 = (0, 0)$, $\mathbf{v}_3 = (4, 1)$ olsun. Puanlar $0$, $-1$ ve $-2$ çıkar; bunlar $(1, e^{-1}, e^{-2}) / (1 + e^{-1} + e^{-2}) \approx (0.67, 0.24, 0.09)$ softmax ağırlıklarını ve şu çıktıyı verir:

<!--en:b5e43445-->
:numref:`fig_qkv` üzerinde iki önemli özellik görülür. İlk olarak $\mathbf{k}_1$ anahtarı $\mathbf{q}$ sorgusuyla tam eşleşse bile ağırlığın yalnızca üçte ikisini alır; puanları $10$ çarpanıyla ($0, -10, -20$ değerlerine) ölçeklemek ağırlığın $99.995\%$ kadarını $\mathbf{k}_1$ üzerinde toplar. Dolayısıyla puanların büyüklüğü softmax fonksiyonunun ne kadar keskin karar vereceğini yönetir. İkinci olarak $\mathbf{v}_2 = (0, 0)$ değeri toplama sıfır eklese de $0.24$ büyüklüğündeki ağırlığı diğer değerleri seyrelterek çıktıyı yine başlangıç noktasına doğru çeker.

<!--en:94d3274c-->
![Anahtarları $(1, 1)$, $(2, 1)$, $(0, 0)$ ve değerleri $(1, 3)$, $(0, 0)$, $(4, 1)$ olan üç anahtar–değer çiftinde $\mathbf{q} = (1, 1)$ sorgusunun yumuşak araması. $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$ puanları toplamı bir olan $\alpha_i$ softmax ağırlıklarına dönüşür (sol) ve $\mathbf{o} \approx (1.0, 2.1)$ çıktısı değerlerin ağırlıklı toplamı olarak köşeleri değerler olan üçgenin içindeki bir noktayı verir (sağ).](../img/mdl-attention-soft-lookup.svg)

<!--en:34483fb8-->
:eqref:`eq_attention_pooling` ile verilen dikkat kuralı herhangi bir $m$ kayıt sayısına hiç değişmeden uygulanır ve tek bir katmanın sabit boyutlu bir duruma sıkıştırmadan keyfi uzunluktaki dizileri işlemesine olanak tanır. Maliyet belleğe kayar: 768 genişlikli yinelemeli bir katman 768 sayı tutarken küçük GPT-2 modelinin 1024 belirteç üzerindeki 12 başlı tek bir dikkat katmanı (baş başına $d = 64$) baş başına $2 \times 1{,}024 \times 64 = 131{,}072$ anahtar ve değer elemanı, yani tüm 12 baş boyunca yaklaşık $1.6 \times 10^6$ sayı saklar.

<!--en:f957e553-->
## Sabit Çekirdeklerle Dikkat Ortaklaması

<!--en:265b8c11-->
Derin öğrenmeden çok önce *Nadaraya–Watson çekirdek regresyonu* :cite:`Nadaraya.1964,Watson.1964`, eğitim girdilerini anahtar, eğitim etiketlerini değer ve sabit bir benzerlik çekirdeğini puanlama kuralı olarak ele alıp parametresiz regresyon için :eqref:`eq_attention_pooling` bağıntısını kullanmıştır.

<!--en:d880db0d-->
### Çekirdekler ve Nadaraya–Watson Tahmin Edicisi

<!--en:bf1acd80-->
$\sigma > 0$ *bant genişliğine* sahip Gauss çekirdeği gibi negatif olmayan bir $K(\mathbf{q}, \mathbf{k})$ benzerlik çekirdeği verildiğinde,

<!--en:1797c97f-->
anahtarlar boyunca normalleştirme yapmak *Nadaraya–Watson tahmin edicisini* verir:

<!--en:515d2a21-->
Kesin pozitif her çekirdek için :eqref:`eq_nadaraya-watson` ifadesi, $a(\mathbf{q}, \mathbf{k})
= \log K(\mathbf{q}, \mathbf{k})$ puanına sahip :eqref:`eq_softmax_attention` softmax dikkatidir. Gauss çekirdeği için $a(\mathbf{q},
\mathbf{k}) = -\|\mathbf{q} - \mathbf{k}\|^2 / (2\sigma^2)$ olur ve bu ifade $2\sigma^2 = 1$ olduğunda açılış örneğimizi geri verir. Yoğunluk ve hedef fonksiyon üzerindeki düzgünlük koşulları altında $m \to \infty$ ve uygun bir hızla $\sigma \to 0$ iken $f(\mathbf{q})$ tahmini $\mathbb{E}[y \mid \mathbf{q}]$ koşullu beklentisine yakınsar :cite:`mack1982weak`.

<!--en:85398a97-->
### Bant Genişliği

<!--en:db1f1f8b-->
$\sigma$ bant genişliğinin tahmin ediciyi nasıl denetlediğini görmek için $[0, 5)$ aralığında $\epsilon
\sim \mathcal{N}(0, 1)$ olmak üzere $y = 2\sin(x) + x + \epsilon$ modelinden $n = 40$ gürültülü eğitim gözlemi çekiyor ve yoğun bir ızgara üzerinde tahminleri değerlendiriyoruz.

<!--en:e296f2df-->
Gerçekleştirim tüm ikili sorgu–anahtar uzaklıklarını hesaplar, Gauss çekirdeğini değerlendirir, her sorgu satırını normalleştirir ve `y_train` ile çarpar.

<!--en:a5e6c63a-->
$\sigma \to 0$ iken tüm ağırlık en yakın eğitim noktasında toplanır (1-en yakın komşu aradeğerlemesi); $\sigma \to \infty$ iken tüm ağırlıklar $1/n$ değerine (genel örneklem ortalamasına) yaklaşır. Aşağıda $\sigma \in \{0.1, 0.5,
2.0\}$ değerlerini çiziyoruz.

<!--en:7b82baf1-->
Dar bir bant genişliği ($\sigma = 0.1$) tekil gürültülü etiketleri aşırı öğrenirken geniş bir bant genişliği ($\sigma = 2.0$) yatay bir doğruya doğru aşırı düzleştirme yapar. Ara değer olan $\sigma = 0.5$, tüm komşuların tek bir tarafta kaldığı sınır bölgeleri dışında gerçek eğriyi yakından izler. Uygulamada $\sigma$ değeri, yalnızca ağırlık matrisinin köşegenini sıfırlayıp satırlarını yeniden normalleştirmeyi gerektiren birini dışarıda bırak çapraz doğrulamasıyla seçilebilir (Alıştırma :exref:`ex_queries-keys-values-learned-metric`).

<!--en:14809aef-->
Daha geniş bir bakışla $1/\sigma^2$ büyüklüğü, softmax öncesinde $-\tfrac{1}{2}(q - k)^2$ ham puanlarını çarpan bir ters sıcaklık gibi davranır. Puanları büyütmek ikili farkları gererek softmax fonksiyonunu one-hot aramaya iter; puanları küçültmek ise farkları sıkıştırarak softmax fonksiyonunu düzgün ortalamaya iter. Aynı sıcaklık ölçeklemesini nokta çarpımı dikkatinde de göreceğiz (:numref:`sec_attention-scoring-functions`).

<!--en:45db0849-->
## Tanılama Aracı Olarak Dikkat Ağırlıkları

<!--en:3e3b98d5-->
$\mathbf{A}$ dikkat matrisinin her satırı anahtarlar üzerinde bir olasılık dağılımı olduğundan $\mathbf{A}$ matrisini ısı haritası olarak çizmek her sorgunun hangi anahtarlara başvurduğunu gösterir.

<!--en:d3a79b80-->
$\sigma = 0.1$ değerinde ağırlık en yakın eğitim girdilerinin etrafında dar bir köşegen bantta yoğunlaşır; $\sigma = 2.0$ değerinde ise ağırlık veri kümesinin geneline yayılır: hiçbir ağırlık $1/40 = 0.025$ düzgün değerinin yaklaşık iki katını aşmaz; yaklaşık $0.05$ olan en büyük ağırlıklar uçlardaki sorgulara aittir ve bunların uzak anahtarları bile yine yalnızca yaklaşık $0.002$ ağırlık alır.

<!--en:48cfc3c4-->
Derin ağlarda dikkat ısı haritalarını incelerken iki uyarı geçerlidir:

<!--en:12500eef-->
1. **Ağırlıklar katmanın nereye baktığını gösterir, ne ilettiğini değil:** Bir anahtar, değer vektörü sıfır olsa (vektör örneğimizdeki $\mathbf{v}_2 = (0, 0)$ gibi) veya sonraki izdüşümlerin sıfır uzayında yatsa bile büyük bir dikkat ağırlığı alabilir. Bir başın nedensel rolünü doğrulamak müdahaleci deneyler gerektirir (:numref:`sec_what-attention-computes`).

<!--en:b73e3f57-->
2. **Sabit çekirdekler durağan bir benzerlik metriği dayatır:** :eqref:`eq_nadaraya-watson` ifadesinde her sorgu girdi uzayında aynı Öklid uzaklığını kullanır. Oysa dizi modellemesinde ilgililik bağlama ve göreve bağlıdır: bir yüklem birkaç belirteç ötedeki sözdizimsel öznesine ihtiyaç duyabilir. Bu nedenle öğrenilen dikkat katmanları puanlama öncesinde girdileri eğitilebilir sorgu, anahtar ve değer uzaylarına izdüşürür.

<!--en:30ac03ff-->
## Özet

<!--en:940d33e8-->
Dikkat ortaklaması, $\alpha(\mathbf{q}, \mathbf{k}_i)$ softmax ağırlıkları tam sözlük araması ile düzgün ortalama ortaklama arasında pürüzsüz biçimde aradeğerleme yapan dışbükey bir $\sum_i \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$ değer vektörü birleşimi hesaplar. Sabit boyutlu yinelemeli durumun aksine dikkat, çalışma belleği $m$ çift sayısıyla doğrusal büyürken $m$ sayısından bağımsız bir kuralla saklanan tüm anahtar–değer çiftlerine doğrudan erişir. Nadaraya–Watson çekirdek regresyonu, $\sigma$ bant genişliği yanlılık–varyans ödünleşimini yöneten bir softmax sıcaklığı gibi davranan sabit Öklid benzerlik çekirdekli dikkat ortaklamasına karşılık gelir. Dikkat ısı haritaları sorgu–anahtar hizalamalarını görselleştirse de sabit girdi uzayı uzaklığının ötesine geçmek eğitilebilir izdüşümler ve öğrenilen puanlama fonksiyonları gerektirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:269b9cdf-->
1. **İki değerin ortalaması.** $\mathbf{k}_1, \ldots,
   \mathbf{k}_m$ anahtarları birim dik ve puan :eqref:`eq_softmax_attention` ağırlıklarıyla $a(\mathbf{q},
   \mathbf{k}) = \mathbf{q}^\top \mathbf{k}$ olsun.
    1. $c > 0$ olmak üzere $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ sorgusu için tüm $m$ ağırlığı hesaplayın ve $c \to \infty$ iken çıktının $\tfrac{1}{2}(\mathbf{v}_a + \mathbf{v}_b)$ değerine yakınsadığını gösterin.
    1. $m = 10$ iken seçilen iki anahtarın toplam ağırlığın en az %99 kadarını alması için $c$ ne kadar büyük olmalıdır?
    1. Şimdi anahtarlar $\|\mathbf{k}_b\| =
       2\,\|\mathbf{k}_a\|$ koşulunu sağlayacak biçimde birbirine dik olsun. Yine $\mathbf{v}_a$ ve $\mathbf{v}_b$ değerlerinin ortalamasını veren bir sorgu bulun ve $c \to \infty$ iken $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ sorgusunun bunun yerine ne döndürdüğünü belirtin.

    *Stanford CS224N, [Ödev 4](https://web.stanford.edu/class/cs224n/assignments_w25/a4.pdf), Problem 1(b) ve 1(c) kaynağından uyarlanmıştır.*
   :exlabel:`ex_queries-keys-values-average-two-values`

<!--en:60f4a429-->
1. [code] **Etkin anahtar sayısı.** Tek bir sorgunun $\alpha_i(q)$ ağırlıkları için etkin anahtar sayısını $n_{\textrm{eff}}(q) = 1 / \sum_i \alpha_i(q)^2$ olarak tanımlayın.
    1. Değerler $s^2$ varyanslı bağımsız gürültüyle $y_i = g(x_i) + \epsilon_i$ biçiminde olsun ve anahtarları sabit tutun. $q$ noktasındaki :eqref:`eq_nadaraya-watson` tahmininin varyansının $s^2 / n_{\textrm{eff}}(q)$ olduğunu gösterin.
    1. `sigmas` içindeki her bant genişliği için `nadaraya_watson` fonksiyonunun döndürdüğü ağırlıklardan `x_val` içindeki her sorguda $n_{\textrm{eff}}$ değerini hesaplayın ve üç eğriyi çizin. Ardından `x_train` sabitken `y_train` içindeki gürültüyü 200 kez yeniden çekin ve her sorgudaki tahminin standart sapmasını $1 / \sqrt{n_{\textrm{eff}}(q)}$ ile karşılaştırın.

<!--en:1878df0a-->
1. [code] **Dikkatin gradyanı.** ● $i = 1, \ldots, m$ için $a(\mathbf{q},
   \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$ ve $\mathbf{k}_i =
   \mathbf{v}_i$ olduğunu varsayın. :eqref:`eq_softmax_attention` softmax normalleştirmesinin anahtarlar üzerinde tanımladığı dağılımı $p(\mathbf{k}_i;
   \mathbf{q})$ ile gösterin.
    1. Şu özdeşliği kanıtlayın:
       $$\nabla_{\mathbf{q}} \mathop{\textrm{Attention}}(\mathbf{q}, \mathcal{D}) = \textrm{Cov}_{p(\mathbf{k}_i; \mathbf{q})}[\mathbf{k}_i].$$
    1. Buradan bu Jacobi matrisinin pozitif yarı tanımlı olduğu sonucuna varın ve hangi veritabanları için sıfır matrisi olduğunu belirleyin.
    1. Yalnızca tek bir anahtarın en büyük $\mathbf{u}^\top \mathbf{k}_i$ puanına ulaştığı sabit bir $\mathbf{u}$ yönü için $\mathbf{q} = c\,\mathbf{u}$ olsun. $c \to \infty$ iken Jacobi matrisinin limitini bulun ve bunun sorguyu gradyan inişiyle eğitmek açısından ne anlama geldiğini ifade edin.
    1. $m = 8$ ve $d = 4$ boyutlu rastgele bir veritabanı üzerinde otomatik türev almayla bu özdeşliği ve limiti doğrulayın.

<!--en:c06772d1-->
1. [code] **Erişim olarak yumuşak arama.** ● $\mathbb{R}^{16}$ uzayındaki birim küreden düzgün dağılımla çekilmiş $m$ anahtardan oluşan, $\mathbf{v}_i$ değeri $i$ indisinin one-hot göstergesi olan bir veritabanı kurun ve çıktı ağırlıklar vektörü olacak biçimde bunları :eqref:`eq_nadaraya-watson` içindeki gibi normalleştirilmiş $\sigma$ bant genişlikli Gauss çekirdeğiyle ağırlıklandırın. Saklanan bir anahtarın $\boldsymbol{\epsilon} \sim
   \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$ gürültülü bir kopyası olan $\mathbf{q} = \mathbf{k}_i +
   \boldsymbol{\epsilon}$ ile sorgulama yapın.
    1. Her $\sigma > 0$ için en büyük ağırlığın sorguya en yakın anahtara gittiğini gösterin; dolayısıyla bant genişliği hangi indisin kazanacağını etkilemez, yalnızca kazananın ağırlıktan ne kadar pay alacağını etkiler.
    1. Gürültü olmadığında doğru anahtar üzerindeki ağırlık şöyledir:
       $$\alpha_i = \frac{1}{1 + \sum_{j \neq i} \exp\big(-\|\mathbf{k}_i - \mathbf{k}_j\|^2 / 2\sigma^2\big)}.$$
       Rastgele birim vektörler için $\|\mathbf{k}_i - \mathbf{k}_j\|^2 \approx 2$ olacak biçimde $\mathbf{k}_i^\top \mathbf{k}_j \approx 0$ yaklaşıklığını kullanın ve $m = 20$ ile $m = 200$ için $\alpha_i$ değerinin $0.9$ düzeyine düştüğü bant genişliğini türetin. $m$ büyüdükçe $\sigma$ nasıl küçülmelidir?
    1. Çıktısını bir sonraki katmanın kullanabileceği bir aramada ağırlığın yalnızca en büyük payının değil büyük çoğunluğunun tek bir anahtarda toplanması gerekir. $\alpha_i \geq 0.5$ olduğunda sorgunun başarıyla getirildiğini söyleyelim. Her $m$ için bir önceki şıktan bulduğunuz bant genişliğini kullanarak $m = 20$ ve $m = 200$ değerlerinde $\tau$ parametresini $0$ ile $1$ arasında tarayın ve geri getirme doğruluğunu $\tau$ karşısında çizin. Ağırlıkları $-\|\mathbf{q} - \mathbf{k}_j\|^2 / 2\sigma^2$ puanlarının :eqref:`eq_softmax_attention` softmax çıktısı olarak hesaplayın. Sorgudan doğru anahtara olan uzaklık değişmediği halde sabit $\tau$ değerinde daha büyük bir $m$ sayısının doğruluğu neden düşürdüğünü açıklayın.

<!--en:c68ac9ce-->
1. [extended] **Öğrenilen bir metrik.** ● Öğrenilen uzaklıklı çekirdek regresyonu :cite:`Weinberger.Tesauro.2007`, :eqref:`eq_nadaraya-watson` içindeki sabit benzerliği öğrenilen bir benzerlikle değiştirir. $[0, 5]^5$ kümesinden düzgün dağılımla $n = 200$ adet $\mathbf{x}_i$ girdisi ve yalnızca ilk koordinat önemli olacak biçimde standart Gauss gürültülü $y_i =
   2\sin(x_{i1}) + x_{i1} + \epsilon_i$ etiketleri çekin. Bir sorguyu bir anahtara karşı
   $$a(\mathbf{q}, \mathbf{k}) = -\tfrac{1}{2} \|\mathbf{W}(\mathbf{q} - \mathbf{k})\|^2, \qquad \mathbf{W} = \textrm{diag}(w_1, \ldots, w_5),$$
   ile puanlayın, :eqref:`eq_softmax_attention` içindeki gibi normalleştirin ve $\mathbf{x}_i$ noktasındaki tahminin $(\mathbf{x}_i, y_i)$ çiftini dışladığı birini dışarıda bırak hatasına göre $\mathbf{W}$ matrisini uydurun. Gürültüsüz fonksiyona karşı $1000$ yeni girdi üzerinde test hatasını ölçün.
    1. $\sigma$ üzerinde ızgara araması yaparak $w_1 = \cdots = w_5 = 1/\sigma$ eşyönlü çekirdeğini uydurun.
    1. Eşyönlü çözümden başlayarak beş ölçeği gradyan inişiyle uydurun. Öğrenilen ölçekleri her koordinatın ilgililiğiyle, test hatasını ise eşyönlü çekirdeğin ve en iyi bant genişliğinde yalnızca ilk koordinatı kullanan bir kahinin test hatasıyla karşılaştırın.
    1. Öğrenilen ve kahin metriklerinin birini dışarıda bırak hatalarını test hatalarıyla karşılaştırın ve karşılaştırmayı $n = 1000$ örneklem büyüklüğünde tekrarlayın. Sonuç sonlu bir örneklemden benzerlik öğrenmek hakkında ne söyler?
    1. Tam bir $\mathbf{W} \in \mathbb{R}^{5 \times 5}$ matrisi sorguları ve anahtarları aynı doğrusal dönüşümle eşlerken öğrenilen dikkat bunları ayrı $\mathbf{W}_q$ ve $\mathbf{W}_k$ matrisleriyle eşler. Paylaşılan dönüşümün garanti ettiği ve ayrı dönüşümlerin kaybettiği iki $a$ puanı özelliğini belirtin.
   :exlabel:`ex_queries-keys-values-learned-metric`

<!--en:afed111e-->
[Tartışmalar](https://d2l.discourse.group/t/36768)

<!--en:8f9a1575-->
Sorgular, Anahtarlar ve Değerler: Parametresiz Düzleştirmeden Dikkate<br>**türevlenebilir arama · dışbükey birleşimler · Nadaraya–Watson çekirdek regresyonu · sıcaklık olarak bant genişliği**

<!--en:19722da5-->
::: {.slide title="Sabit Boyutlu Yinelemeli Durumlar Erken Bağlamı Neden Kaybeder?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:ba2c0c99-->
- **Somut kapasite açığı:** $n = 1{,}024$ belirteç okuyan küçük GPT-2 ölçeğindeki bir modelde ($d = 768$) belirteç temsilleri $1{,}024 \times 768 = 786{,}432$ sayı tutarken yinelemeli bir durum yalnızca $768$ sayı saklar.

<!--en:e16a9f13-->
- **Erken özetleme:** Bir RNN, $t$ belirtecinin $900$ adım sonra gerekip gerekmeyeceğini bilmeden $t$ adımında $\mathbf{h}_t$ durumunu yazar.

<!--en:0c1cf627-->
- **Veritabanı alternatifi:** Tüm $m$ kaydı $O(md)$ bellekte olduğu gibi saklar ve ilgili değerleri yalnızca bir **sorgu** geldiğinde getirir.

<!--en:3cf4ad1d-->
::: {.slide title="Tam Veritabanı Araması Neden Eğitilemez?"}

<!--en:aaa3d47e-->
[Kesin Aramadan Yumuşak Aramaya]{.kicker}

<!--en:71d62326-->
- **Süreksiz kesin arama:** $\mathcal{D} = \{(2, 10), (5, 20)\}$ verildiğinde $q = 5$ tam sorgusu $20$ döndürürken $q = 4$ hiçbir eşleşme bulamaz (veya $q = 3.5$ orta noktasında sert biçimde sıçrar).

<!--en:f70c40a8-->
- **Her yerde sıfır gradyan:** Parçalı sabit bir basamak fonksiyonu sıçrama noktaları dışında düz olduğundan sorgulara ve anahtarlara göre türevi hemen her yerde sıfırdır.

<!--en:6e412a61-->
- **Türevlenebilir gevşetme:** *Her* anahtarı sorguya karşı puanlar ve saklanan tüm değerlerin pürüzsüz bir softmax ağırlıklı ortalamasını döndürür.

<!--en:2632b703-->
::: {.slide title="Çözümlü Örnek: İki Skaler Kayıt Üzerinde Yumuşak Arama"}

<!--en:a94b2d66-->
[Skaler Yumuşak Arama]{.kicker}

<!--en:d404a4e6-->
- **Negatif karesel uzaklıkla puanlama:** $q = 4$ sorgusunda $k_1 = 2$ ve $k_2 = 5$ anahtarları $a_1 = -(4-2)^2 = -4$ ve $a_2 = -(4-5)^2 = -1$ puanlarını alır.

<!--en:18b31f9b-->
- **Softmax ile normalleştirme:** Üs alıp $e^{-4} + e^{-1}$ toplamına bölmek $\alpha_1 \approx 0.047$ ve $\alpha_2 \approx 0.953$ ağırlıklarını verir.

<!--en:bb71774c-->
- **Dışbükey değer toplamı:**
  $$\textrm{Attention}(q=4, \mathcal{D}) = 0.047(10) + 0.953(20) \approx 19.53$$

<!--en:76aca579-->
::: {.slide title="Vektör Kayıtları Üzerinde Dikkat Ortaklamasını Biçimselleştirme"}

<!--en:6f14e397-->
[Matematiksel Formülasyon]{.kicker}

<!--en:b478bf3a-->
- **Dikkat ortaklaması:** $\mathbf{q}, \mathbf{k}_i \in \mathbb{R}^d$ ve $\mathbf{v}_i \in \mathbb{R}^{d_v}$ ile $m$ adet $\mathcal{D} = \{(\mathbf{k}_i, \mathbf{v}_i)\}_{i=1}^m$ kaydı üzerinde:
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) \stackrel{\textrm{def}}{=} \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i \in \mathbb{R}^{d_v}$$

<!--en:662164db-->
- **Simpleks kısıtı:** $\alpha(\mathbf{q}, \mathbf{k}_i) \ge 0$ ve $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i) = 1$ koşulları çıktıyı $\{\mathbf{v}_i\}$ kümesinin dışbükey zarfına hapseder.

<!--en:cc17b57a-->
- **Aradeğerleme yelpazesi:** One-hot $\mathbf{e}_{i^*}$ ağırlıkları tam aramayı, düzgün $1/m$ ağırlıkları ise ortalama ortaklamayı geri verir.

<!--en:5f49820d-->
::: {.slide title="Uyumluluk Puanlarından Softmax Ağırlıklarına"}

<!--en:50e125bc-->
[Softmax Normalleştirmesi]{.kicker}

<!--en:e5d08fee-->
- **Softmax dönüşümü:** Herhangi bir gerçel $a(\mathbf{q}, \mathbf{k}_i) \in \mathbb{R}$ uyumluluk puanı simplekse şu bağıntıyla eşlenir:
  $$\alpha(\mathbf{q}, \mathbf{k}_i) = \frac{\exp(a(\mathbf{q}, \mathbf{k}_i))}{\sum_{j=1}^m \exp(a(\mathbf{q}, \mathbf{k}_j))}$$

<!--en:075e24ce-->
- **Öteleme değişmezliği:** Tüm puanlara anahtardan bağımsız bir $c(\mathbf{q})$ sabiti eklemek sadeleşir; dolayısıyla ağırlıklar yalnızca $a_j - a_i$ farklarına bağlıdır.

<!--en:1e29dadc-->
- **Sayısal kararlılık:** $M = \max_j a_j$ değerini çıkarmak tüm üsleri üstten $0$ ile sınırlayarak taşmayı veya $0/0$ alt taşmasını önler.

<!--en:4c94dd5e-->
::: {.slide title="Çözümlü Örnek: Düzlemde Vektör Yumuşak Araması"}

<!--en:3a19eee9-->
[2B Vektör Araması]{.kicker}

<!--en:f017ce4e-->
- **3 kayıt üzerinde $\mathbf{q} = (1, 1)$ sorgusu:** $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$ kuralı altında $(1,1)$, $(2,1)$ ve $(0,0)$ anahtarları $0, -1, -2$ puanlarını ve $(0.67, 0.24, 0.09)$ ağırlıklarını alır.

<!--en:69cf01b8-->
- **Eksik yoğunlaşma:** Puanlar yukarı ölçeklenmedikçe $\mathbf{k}_1 = \mathbf{q}$ tam eşleşmesi bile ağırlığın yalnızca $67\%$ kadarını yakalar.

<!--en:7133a94c-->
- **Sıfır değerli seyreltme:** Kayıt 2'nin değeri $\mathbf{v}_2 = (0, 0)$ olduğundan toplama sıfır ekler; yine de ağırlığın $24\%$ kadarını soğurup $\mathbf{o} \approx (1.03, 2.09)$ çıktısını başlangıç noktasına doğru çeker.

<!--en:f8207474-->
::: {.slide title="Geometrik Görünüm: Saklanan Değerlerin Dışbükey Zarfı"}

<!--en:5931bd17-->
[Dikkat Geometrisi]{.kicker}

<!--en:df99adcc-->
- **Dışbükey zarf değişmezi:** $\alpha_i \ge 0$ ve $\sum_{i=1}^m \alpha_i = 1$ olduğundan $\mathbf{o}$ çıktısı kesin olarak $\{\mathbf{v}_1, \ldots, \mathbf{v}_m\}$ kümesinin dışbükey zarfı (köşeleri $(1,3)$, $(0,0)$ ve $(4,1)$ olan üçgen) içinde kalır.

<!--en:796dea6f-->
- **Puan ölçekleme kararlılığı keskinleştirir:** Tüm puanları $10$ ile çarpmak ($0, -10, -20$ değerlerine) ağırlığın $99.995\%$ kadarını $\mathbf{k}_1$ üzerinde toplayarak $\mathbf{o}$ çıktısını $\mathbf{v}_1 = (1, 3)$ köşesine çeker.

<!--en:c6e49d00-->
- **Dışdeğerleme yoktur:** Softmax dikkati saklanan değerler arasında aradeğerleme yapar; dışbükey zarflarının dışındaki bir noktayı hiçbir zaman çıktı olarak üretemez.

<!--en:17b93f41-->
![Yumuşak arama puanları simpleks ağırlıklarına eşler ve değerler üçgeninin içindeki bir noktayı çıktı olarak üretir.](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}

<!--en:06a0b949-->
::: {.slide title="Uzunluk Bağımsızlığı ve Doğrusal Bellek Ölçeklenmesi"}

<!--en:d94bd695-->
[Sistem Ölçeklenmesi]{.kicker}

<!--en:7bb3bd85-->
- **Uzunluktan bağımsız kural:** $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$ dikkat ortaklama operatörünün $m$ bağlam uzunluğuna bağlı hiçbir parametresi yoktur.

<!--en:eab48098-->
- **Doğrusal anahtar–değer belleği:** Küçük GPT-2 modelinde ($d = 768, H = 12, d_h = 64$) $m = 1{,}024$ iken tek bir baş $2 \times 1{,}024 \times 64 = 131{,}072$ kayan noktalı sayı saklar ($12$ baş genelinde $1.57\text{M}$ sayı; bir RNN'de ise yalnızca $768$).

<!--en:37b42a74-->
- **Doğrudan 1 adımlı erişim:** $m$ belirteci yinelemeli sıkıştırma olmaksızın $\alpha(\mathbf{q}_m, \mathbf{k}_1)$ üzerinden $1$ belirtecini doğrudan puanlar.

<!--en:c1dcc233-->
::: {.slide title="Klasik Öncül: Nadaraya–Watson Regresyonu"}

<!--en:1e32c07a-->
[Parametresiz İstatistik (1964)]{.kicker}

<!--en:11a552e8-->
Derin öğrenmeden çok önce Nadaraya (1964) ve Watson (1964), parametresiz regresyonu bir $\{(x_i, y_i)\}_{i=1}^n$ eğitim veri kümesi üzerinde dikkat ortaklaması olarak formüle etmiştir:

<!--en:9bcfebbb-->
- **Veritabanı eşleştirmesi:** $x_i$ eğitim girdileri **anahtar**, $y_i$ eğitim etiketleri **değer** ve $q$ test konumu **sorgu** işlevi görür.

<!--en:6654a09a-->
- **Softmax dikkatine eşdeğerlik:** Kesin pozitif her $K(q, k) > 0$ çekirdeği için $K(q, x_i)$ değerlerini anahtarlar boyunca normalleştirmek, $a(q, k) = \log K(q, k) = -\|q - k\|^2 / (2\sigma^2)$ puanlı softmax dikkatiyle özdeştir.

<!--en:74878e44-->
- **İstatistiksel tutarlılık:** $n \to \infty$ ve uygun bir hızda $\sigma \to 0$ iken $f(q)$ tahmini gerçek $\mathbb{E}[y \mid x = q]$ koşullu beklentisine yakınsar.

<!--en:ea41f332-->
::: {.slide title="Yapay Kıyaslama ve Vektörleştirilmiş Gerçekleştirim"}

<!--en:a4fbb6b9-->
[Kod Gerçekleştirimi]{.kicker}

<!--en:4a322a49-->
$[0, 5)$ aralığında $\epsilon \sim \mathcal{N}(0, 1)$ olmak üzere $y = 2\sin(x) + x + \epsilon$ modelinden $n = 40$ gürültülü gözlem çekiyor ve tüm sorgu–anahtar uzaklıklarını yayınlama yoluyla hesaplıyoruz:

<!--en:5bdf5176-->
- **Yayınlanmış uzaklık matrisi:** `x_val[:, None] - x_train[None, :]` ifadesi `(50, 1)` ile `(1, 40)` boyutlarını birbirine yayınlayarak ikili $q - k_i$ farklarından oluşan `(50, 40)` matrisini kurar.

<!--en:5af0a447-->
- **Satır bazında normalleştirme:** `k / k.sum(1, keepdims=True)` her sorgu satırını tüm $40$ anahtar üzerinde normalleştirir ve `attention_w @ y_train` tek bir matris–vektör çarpımıyla tüm $50$ tahmini hesaplar.

<!--en:eff5268f-->
::: {.slide title="Bant Genişliği Yanlılık–Varyans Ödünleşimini Nasıl Denetler?"}

<!--en:76c7c8c5-->
[Tahmin Ediciyi Görselleştirme]{.kicker}

<!--en:9a99010a-->
- **Dar bant genişliği ($\sigma = 0.1$):** Düşük yanlılık, yüksek varyans; ağırlık en yakın eğitim noktasında toplanır ($\sigma \to 0$ iken $\to$ 1-NN aradeğerlemesi) ve tekil gürültü sıçramalarını kovalar.

<!--en:b23941eb-->
- **Orta bant genişliği ($\sigma = 0.5$):** İç bölgede gerçek $2\sin(x) + x$ eğrisini yakından izler; yalnızca tüm komşuların tek tarafta kaldığı sınır yakınlarında geride kalır.

<!--en:95e1c9f2-->
- **Geniş bant genişliği ($\sigma = 2.0$):** Yüksek yanlılık, düşük varyans; ağırlıklar $1/n$ değerine düzleşerek genel örneklem ortalaması $\bar{y}$ etrafında aşırı düzleştirme yapar.

<!--en:be3c1440-->
::: {.slide title="Ters Softmax Sıcaklığı Olarak Bant Genişliği"}

<!--en:7b16e109-->
[Keskinlik Ayarı]{.kicker}

<!--en:0de8192f-->
- **Sıcaklık olarak ters varyans ($\beta = 1/\sigma^2$):**
  $$\alpha_i(q) = \mathrm{softmax}_i\!\left(\frac{1}{\sigma^2} \cdot \left(-\frac{1}{2}\|q - k_i\|^2\right)\right)$$

<!--en:b5341294-->
- **Düşük sıcaklık ($\sigma \to 0$, büyük $1/\sigma^2$):** İkili puan farklarını $\Delta a / \sigma^2 \to \infty$ yönünde gererek softmax fonksiyonunu **one-hot argmax** aramasına sürükler.

<!--en:7f9e7b88-->
- **Yüksek sıcaklık ($\sigma \to \infty$, küçük $1/\sigma^2$):** Puan farklarını sıfıra sıkıştırarak ağırlıkları **düzgün $1/n$** ortalamasına sürükler ($\sigma: 2.0 \to 0.1$ geçişi puan farklarını $400\times$ büyütür).

<!--en:69afbca0-->
::: {.slide title="Etkin Anahtar Sayısı ve Tahmin Edici Varyansı"}

<!--en:94526b3d-->
[İstatistiksel Tanılama]{.kicker}

<!--en:e66a440c-->
Bir sorgunun tahminine etkin olarak kaç anahtar katkıda bulunur? Bağımsız gözlem gürültüsü $\textrm{Var}(\epsilon_i) = s^2$ olmak üzere $y_i = g(x_i) + \epsilon_i$ ise dikkat tahmininin koşullu varyansı şöyledir:

<!--en:2bcca72a-->
- **Etkin örneklem büyüklüğü $n_{\textrm{eff}}(q) \in [1, n]$:** $q$ sorgusunda kaç eğitim değerinin etkin biçimde ortalamaya katıldığını ölçer.

<!--en:cb736376-->
- **One-hot limiti ($\sigma \to 0$):** $\sum_i \alpha_i^2 = 1$ $\to$ $n_{\textrm{eff}}(q) = 1$ olur ve tek gözlemli tam $s^2$ gürültü varyansını olduğu gibi bırakır.

<!--en:bc572e8a-->
- **Düzgün dağılım limiti ($\sigma \to \infty$):** $\alpha_i = 1/n$ $\to$ $\sum_i \alpha_i^2 = 1/n$ $\to$ $n_{\textrm{eff}}(q) = n$ olur ve gürültü varyansını $s^2/n$ düzeyine düşürür.

<!--en:fec6abe7-->
::: {.slide title="Dikkat Ağırlığı Isı Haritalarını İnceleme"}

<!--en:9b77dc58-->
[Görsel Tanılama]{.kicker}

<!--en:7eb06795-->
- **Satır stokastik matris:** $\mathbf{A} \in \mathbb{R}^{n_q \times n_k}$ matrisinin her satırı bir sorgu için anahtarlar üzerinde bir olasılık dağılımıdır.

<!--en:f2c95b23-->
- **$\sigma = 0.1$ değerinde köşegen bant:** Sıralanmış sorgular ve anahtarlar, her sorgunun yalnızca $2$–$3$ yerel anahtara başvurduğu ince bir köşegen sırt oluşturur.

<!--en:97515ffb-->
- **$\sigma = 2.0$ değerinde dağınık tabaka:** Olasılık kütlesi neredeyse tüm $40$ anahtara yayılır ve $1/40 = 0.025$ düzgün temel çizgisinin en fazla yaklaşık iki katına çıkar (uçlarda tepe değeri $\approx 0.05$).

<!--en:7316f363-->
::: {.slide title="Tuzak 1: Aralık Dışı Sorgular ve Alt Taşma"}

<!--en:48ee3cb6-->
[Sayısal ve İstatistiksel Tuzaklar]{.kicker}

<!--en:67310bb4-->
- **Dışbükey zarf kıstırması:** $[0, 5)$ dışına doğru $q \to \infty$ iken en yakın sınır anahtarı $x_{\max}$ diğer tüm anahtarlara baskın çıkar; dolayısıyla $f(q) \to y_{\max}$ olur (doğrusal eğilimi izleyemeyen yatay bir asimptot).

<!--en:703af4ae-->
- **`NaN` üreten float32 alt taşması:** $q = 15, \sigma = 0.5$ noktasında $-(q - x_i)^2/(2\sigma^2) < -200$ üssü `float32` biçiminde $\exp(-200) \to 0.0$ alt taşmasına uğrar ve `k / k.sum()` ifadesi `0.0 / 0.0 = NaN` hesaplar.

<!--en:dc5c02ee-->
- **Çözüm:** $-(q - k_i)^2/(2\sigma^2)$ log-puanlarını doğrudan maksimumu çıkarılmış bir `softmax` fonksiyonuna geçirin.

<!--en:04547451-->
::: {.slide title="Tuzak 2: Sabit Çekirdekler ve Isı Haritaları Neden Yanıltır?"}

<!--en:b088e25c-->
[Yorumlanabilirlik ve Modelleme Sınırları]{.kicker}

<!--en:061bb831-->
Derin dikkat katmanlarını kurmadan önce sabit çekirdekli ortaklamanın iki temel sınırlılığını aklınızda tutun:

<!--en:79b7426d-->
- **1. Dikkat ağırlıkları katmanın *nereye* baktığını gösterir, *ne* ilettiğini değil:** 2B vektör örneğimizde $\mathbf{k}_2 = (2, 1)$ anahtarı, $\mathbf{v}_2 = (0, 0)$ değeri hiçbir şey iletmediği halde dikkat ağırlığının $24\%$ kadarını yakalamıştı. Derin ağlarda değeri sonraki izdüşümlerin sıfır uzayında yatan yoğun dikkat almış bir belirtecin nedensel etkisi sıfırdır.

<!--en:55652c32-->
- **2. Sabit girdi uzayı metrikleri sözdizimsel veya göreve özgü ilgililiği yakalayamaz:** Nadaraya–Watson ham girdi koordinatlarında tek bir eşyönlü $\sigma$ bant genişliğiyle $\|q - k\|^2$ Öklid uzaklığını ölçer.

<!--en:5734ac5e-->
- **Derin ağlar neden izdüşümleri öğrenir:** Dilde veya görüde öznesini arayan bir yüklem ya da öncülünü arayan bir adıl, benzerliği görevin tanımlaması için **öğrenilen sorgu, anahtar ve değer izdüşümlerine** ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$) ihtiyaç duyar.

<!--en:254c6e82-->
::: {.slide title="Kavram Kontrolü: Yumuşak Arama, Bant Genişliği ve Ölçekleme"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:793a3cfa-->
Softmax dikkat bağıntılarından yola çıkarak şu üç soruyu yanıtlayın:

<!--en:6c0b2326-->
1. **Bant genişliğini yarıya indirme:** $\sigma$ bant genişliğinde iki anahtar $\alpha_1 / \alpha_2 = 2 : 1$ oranında dikkat ağırlığı alıyor. Bant genişliğini $\sigma / 2$ değerine indirirsek yeni $\alpha_1' / \alpha_2'$ ağırlık oranı ne olur?

<!--en:1047c934-->
2. **Ortonormal anahtar ortalaması:** $\mathbf{k}_1, \ldots, \mathbf{k}_m$ anahtarları $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$ nokta çarpımı puanıyla ortonormal olsun. $c \to \infty$ iken $\mathbf{q} = c\,(\mathbf{k}_1 + \mathbf{k}_2)$ sorgusu için dikkat çıktısına ne olur?

<!--en:9657b2e1-->
3. **Sönümlenen sorgu gradyanı:** $c \to \infty$ iken ve $\boldsymbol{\alpha}$ tek bir kazanan anahtar üzerinde one-hot vektöre yakınsarken $\nabla_{\mathbf{q}} \textrm{Attention}(\mathbf{q}, \mathcal{D})$ gradyanına ne olur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:70cf0cc0-->
1. **$16 : 1$.** $\sigma$ değerini yarıya indirmek $1/\sigma^2$ çarpanını $4$ ile çarpar; dolayısıyla $\Delta$ puan farkı $4\Delta$ olur ve $e^{4\Delta} = (e^\Delta)^4 = 2^4 = 16$ bulunur.

<!--en:81265ac4-->
2. **$\frac{1}{2}(\mathbf{v}_1 + \mathbf{v}_2)$ değerine yakınsar.** Anahtar $1$ ve $2$, $c$ puanıyla berabere kalırken diğer tüm anahtarlar $0$ puan alır; dolayısıyla her birinin ağırlığı $e^c / (2e^c + m - 2) \to 1/2$ değerine yaklaşır.

<!--en:6324fae3-->
3. **Sıfıra sönümlenir ($\to \mathbf{0}$).** Tek bir anahtar $1$ ağırlığını tuttuğunda $\mathbf{q}$ üzerindeki küçük oynamalar ağırlıkları neredeyse hiç değiştirmez ve softmax Jacobi matrisi doygunluğa ulaşır.

<!--en:7e5ca085-->
::: {.slide title="Özet: Türevlenebilir Anahtar–Değer Araması"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:33942d70-->
- **Yumuşak dışbükey ortaklama:** $\boldsymbol{\alpha} \in \Delta^{m-1}$ olmak üzere $\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$.

<!--en:3ab4e260-->
- **Sıcaklık ve etkin anahtarlar:** $\sigma$ bant genişliği en yakın komşudan ($\sigma \to 0, n_{\textrm{eff}} \to 1$) düzgün ortalamaya ($\sigma \to \infty, n_{\textrm{eff}} \to m$) kadar aradeğerleme yapar.

<!--en:646fd4d6-->
- **Maksimum çıkarma kararlılığı:** $m(\mathbf{q}) = \max_j a(\mathbf{q}, \mathbf{k}_j)$ değerini çıkarmak `0/0 = NaN` alt taşmasını önler.
