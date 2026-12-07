<!--en:17747603-->
# Ayrık Difüzyon

<!--en:9859e393-->
Önceki bölümlerdeki her model sürekli vektörlere, yani $\mathbb{R}^2$ içindeki noktalara, piksel yoğunluklarına veya otokodlayıcı gizil temsillerine Gauss gürültüsü eklemeye dayanıyordu. Metin belirteçleri, kaynak kodu veya nicemlenmiş görüntü belirteçleri gibi ayrık diziler ise küçük toplamsal gerçel sayılarla bozulamaz. Otoregresif modeller (:numref:`sec_gpt`) soldan sağa doğru $L$ ardışık ileri geçişte $L$ belirteç üretirken, ayrık difüzyon modelleri iki yönlü bağlamla ağ değerlendirmesi başına birden çok belirteci paralel olarak üretir.

<!--en:26a59434-->
Sonlu bir sözcük dağarcığı üzerinde difüzyon tanımlamak için :citet:`Hoogeboom.Nielsen.Jaini.ea.2021` ve :citet:`Austin.Johnson.Ho.ea.2021`, Gauss bozulmasını $\mathbf{Q}_t$ geçiş matrisleriyle yönetilen ayrık durumlu bir Markov zinciriyle değiştirdi. Metin ve ayrık kodlar üzerinde en etkili bozulma süreci, dizi tamamen silinene kadar belirteçleri birbirinden bağımsız olarak bir $[\textrm{M}]$ maske simgesiyle değiştiren *yutucu ve maskeleyici çekirdektir*. Bu yutucu zincir altında :numref:`sec_diffusion-design-space` içindeki varyasyonel alt sınır, ağırlıklı bir maskeli çapraz entropi amacına sadeleşir :cite:`Sahoo.Arriola.Schiff.ea.2024,Shi.Han.Wang.ea.2024`. Bu bölümde yutucu Markov zincirini ve varyasyonel sınırını türetiyor, üç modlu karışımın nicemlenmiş iki belirteçli sürümü ile ikili Fashion-MNIST görüntüleri üzerinde birden çok belirtecin maskesini paralel olarak kaldırırken ortaya çıkan bağımsızlık hatasını inceliyor ve maskeli difüzyonu otoregresif ile maskeli dil modellerine bağlıyoruz (:numref:`sec_transformer` ve :numref:`sec_gpt`).

<!--en:a18c4881-->
## Belirteçleri Bozma

<!--en:6038689a-->
Belirteçler için kurulan bir ileri süreçten, :numref:`sec_diffusion-gaussian-paths` içindeki Gauss zincirinin sağladığı şeyleri bekliyoruz: kapalı biçimde marjinaller ile sonsallar ve veri hakkında hiçbir bilgi taşımayan bir bitiş durumu.

<!--en:965725d3-->
### Geçiş Matrisleri

<!--en:71b55519-->
Önce bir gösterim değişikliği yapalım. Ayrık difüzyon makaleleriyle uyumlu olmak için $t = 1, \ldots, T$ artık adımları sayan bir tam sayıdır; yani Gauss zincirinde $k$ indisinin üstlendiği rolü oynar. Ağ yine bölümün saatindeki zaman olan $t/T$ değerini alır.

<!--en:cd5d66ac-->
Bir belirtecin, one-hot satır vektörü $\mathbf{x} \in \{0, 1\}^K$ olarak yazılan $K$ değerden birini aldığını varsayalım. Bir belirteç için gürültü, satır toplamları bir olan $\mathbf{Q}_t \in [0, 1]^{K \times K}$ *geçiş matrisleriyle* verilen rastgele bir değer değişimidir: $[\mathbf{Q}_t]_{ij}$, $t$. adımda $i$ değerinden $j$ değerine geçme olasılığıdır. Bunlar Markov zinciri Monte Carlo yönteminin (:numref:`sec_mdl-bayes-mcmc`) satır-stokastik matrisleridir: bir dağılım sağdan $\mathbf{Q}_t$ ile çarpılan bir satır vektörüdür. Dolayısıyla

<!--en:3c1676ba-->
yazılır; burada $\mathrm{Cat}(\mathbf{x}; \mathbf{p})$, $\mathbf{p}$ olasılık vektörlü kategorik dağılımdır ve buradaki vektör mevcut değerin seçtiği $\mathbf{Q}_t$ satırıdır. $L$ belirteçten oluşan bir dizi, zinciri her konumda bağımsız olarak çalıştırarak bozulur. İki geçişin bileşkesi matrislerini çarpar; bu nedenle $t$ üzerinden tümevarımla $t$ adım sonrasındaki marjinal dağılım şudur:

<!--en:94675da4-->
Her iki ucu verildiğinde tek bir adımın sonsal dağılımı Bayes kuralından ve Markov özelliğinden elde edilir:

<!--en:5ec85c22-->
Burada $\odot$ eleman bazlı çarpımdır: her olası öncül durum, başlangıç verildiğindeki olasılığıyla ve gözlenen $\mathbf{x}_t$ durumuna yol açma olasılığıyla ağırlıklandırılır.

<!--en:a6ee19f1-->
Her adımda $0.1$ olasılıkla ters dönen ikili bir belirteç bu sonsalı iş başında gösterir. Burada $\mathbf{Q}_1 = \mathbf{Q}_2 = \left(\begin{smallmatrix} 0.9 & 0.1 \\ 0.1 & 0.9 \end{smallmatrix}\right)$ olur. İlk değer olan $\mathbf{x}_0 = (1, 0)$ noktasından başlayalım ve iki adım sonra belirtecin ikinci değer olan $\mathbf{x}_2 = (0, 1)$ durumunu gösterdiğini varsayalım. Bu olay paydadaki $0.9 \cdot 0.1 + 0.1 \cdot 0.9 = 0.18$ olasılığıyla gerçekleşir. Orta durum için $\mathbf{x}_2 \mathbf{Q}_2^\top = (0.1, 0.9)$ ve $\mathbf{x}_0 \bar{\mathbf{Q}}_1 = (0.9, 0.1)$ bulunur. Bunların eleman bazlı çarpımı $(0.09, 0.09)$ olur ve $0.18$ değerine bölündüğünde $(1/2, 1/2)$ verir. Belirteç bir kez ters dönmüştür ve her iki uç verildiğinde bu dönüşün birinci adımda ya da ikinci adımda gerçekleşmiş olma olasılığı eşittir.

<!--en:2d2af037-->
### Yutucu Çekirdek

<!--en:51bd260e-->
Sınır $\bar{\mathbf{Q}}_t$ için kapalı bir biçime, örnekleyici ise bilinen bir başlangıç durumuna ihtiyaç duyar. :citet:`Austin.Johnson.Ho.ea.2021` tarafından önerilen *yutucu çekirdek* her ikisini de sağlar. Sözcük dağarcığını tek bir değerle, yani $[\textrm{M}]$ *maskesiyle* genişletir ve $t$. adımda her belirteci $\beta_t$ olasılıkla oraya taşır; maskelenmiş bir belirteç maskeli kalır:

<!--en:4758fb21-->
Burada $\mathbf{1}$ tüm elemanları bir olan sütun vektörü ve $\mathbf{e}_{\textrm{M}}$ maskenin one-hot sütun vektörüdür; böylece $\mathbf{1} \mathbf{e}_{\textrm{M}}^\top$ matrisinin her satırı tüm kütlesini maskenin üzerine koyar.

<!--en:ce437910-->
Bu tür matrislerin çarpımları kendi içine çöker. $\mathbf{P} = \mathbf{1} \mathbf{e}_{\textrm{M}}^\top$ yazalım. $\mathbf{e}_{\textrm{M}}^\top \mathbf{1} = 1$ olduğundan $\mathbf{P}^2 = \mathbf{P}$ eşitliği sağlanır ve bu nedenle $(a\mathbf{I} + b\mathbf{P})(c\mathbf{I} + d\mathbf{P}) = ac\, \mathbf{I} + (ad + bc + bd)\, \mathbf{P}$ olur. $a + b = c + d = 1$ olduğunda ikinci katsayı $1 - ac$ değerine eşittir; dolayısıyla $\mathbf{I}$ katsayısı zincir boyunca çarpılır. :numref:`sec_diffusion-gaussian-paths` içindeki Gauss zinciriyle aynı çarpım olan $\bar{\alpha}_t = \prod_{s \leq t} (1 - \beta_s)$ büyüklüğünü tanımlayalım. Orada bu büyüklük temiz noktanın karesel ağırlığıydı; burada ise daha doğrudan bir anlamı vardır: bir belirtecin maskelenmeden $t$ adım boyunca sağ kalma olasılığı. O zaman şu bağıntı elde edilir:

<!--en:1cf6454b-->
Zincir hiçbir zaman bir belirteci diğeriyle karıştırmaz; yalnızca siler. $\bar{\alpha}_T = 0$ koşulunu sağlayan bir çizelge, tıpkı Gauss zincirinin saf gürültüde sonlanması gibi veri hakkında hiçbir bilgi taşımayan tamamen maskeli dizide sonlanır (:numref:`fig_diffusion-masking`). Diğer yaygın seçim olan *birörnek çekirdek*, bir belirteci sözcük dağarcığından birörnek olarak yeniden örnekler :cite:`Hoogeboom.Nielsen.Jaini.ea.2021` (Alıştırma :exref:`ex_discrete-diffusion-uniform-kernel`).

<!--en:b888af41-->
![Dokuz belirteç üzerinde yutucu zincir. İleri yönde her belirteç adım başına $\beta_t$ olasılıkla birbirinden bağımsız olarak maskeyle (? simgesiyle çizilmiştir) değiştirilir ve maskeli kalır; $T$ adım sonra her belirteç maskelenmiştir. Ters yönde model kısmen maskeli diziden maskeli belirteçleri öngörür ve açığa çıkarılan bir belirteç bir daha hiç değiştirilmez.](../img/mdl-diffusion-masking.svg)

<!--en:69e1ef78-->
Bundan sonra yutucu çekirdeği kullanıyoruz. Austin vd. karşılaştırmalarında metin üzerinde en iyi olabilirlikleri bu çekirdek vermiştir ve sonsalı olabilecek en yalın biçimdedir. Buna karşılık bir şeyden feragat eder. Ters yönde zincir yalnızca maskeyi açar; dolayısıyla örnekleyici tıpkı soldan sağa bir modelin yaptığı gibi yazdığı her belirtece kesin olarak bağlanır. Birörnek çekirdek gibi belirteçleri yeniden örnekleyen zincirler ve ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025` gibi açığa çıkarılmış belirteçleri yeniden maskeleyen örnekleyiciler erken bir hatayı düzeltebilir (:numref:`sec_diffusion-further-reading`).

<!--en:76511b7f-->
## Maskeli Sınır

<!--en:288b968e-->
Bir ters zincir eğitmek için bir kayba ihtiyacımız vardır ve :numref:`sec_diffusion-design-space` içindeki varyasyonel sınır bunu sunar.

<!--en:ff7849fa-->
### Aynı Sınır, Farklı Bir Hedef

<!--en:3118e594-->
Ters model, tamamı maskeli diziden başlatılan bir $p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ Markov zinciridir. :numref:`sec_diffusion-design-space`, böyle bir zincirin negatif log-olabilirliğini şu ifadeyle sınırlamıştı:

<!--en:e85c4b9b-->
Bu, varyasyonel dağılım olarak ileri zincirin alındığı :numref:`sec_mdl-latent-em-elbo` kanıt alt sınırının negatifidir. Türetilmesi yalnızca Markov özelliğini ve Bayes kuralını kullandığından belirteçler için de olduğu gibi geçerlidir.

<!--en:a633538f-->
Değişen şey hedeftir. Gauss gürültüsünde ağ gürültüyü, hızı veya temiz noktayı öngörüyordu ve bunların her biri tek bir $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ sonsal ortalamasının afin fonksiyonuydu (:numref:`sec_diffusion-denoising`). Bir one-hot belirteç için bu sonsal ortalama, temiz belirtecin alabileceği değerlerin olasılık vektörüdür; dolayısıyla bu dağılımı öngörmek, bölümün başlangıç noktası olan gürültü gidericinin ayrık biçimidir. :citet:`Austin.Johnson.Ho.ea.2021` yaklaşımını izleyerek ağ her $i$ konumu için bozulmuş dizinin tamamı verildiğinde temiz değerler üzerinde bir $p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ dağılımı üretir ve ters geçiş gerçek sonsalın bu öngörü üzerinden ortalamasını alır:

<!--en:fd2a5c6e-->
Bu işlem konum bazında yapılır ve maskelenmemiş bir konumdaki öngörü doğrudan gözlenen belirteç olarak alınır. Tek bir belirteç için kusursuz bir öngörü bunu gerçek ters geçiş yapar (Alıştırma :exref:`ex_discrete-diffusion-two-forms`a). Bir dizi içinse bir bakımdan eksik kalır: aynı adımda geri dönen konumlar birbirinden bağımsız olarak çekilirken gerçek ters geçiş bunları birlikte çeker. Bu bölümün büyük kısmı bu eksikliğin neye mal olduğuyla ilgilidir.

<!--en:3042d67f-->
### Yutucu Zincirin Sonsal Dağılımı

<!--en:44d7502f-->
**Önerme (yutucu zincirin sonsal dağılımı).** *Her $t \geq 1$ için $\bar{\alpha}_t < 1$ olacak biçimde $\beta_1 > 0$ koşulunu sağlayan yutucu çekirdek altında, temiz değeri $\mathbf{x}_0 \neq [\textrm{M}]$ olan tek bir konumu ele alalım. $\mathbf{x}_t = \mathbf{x}_0$ ise bir olasılıkla $\mathbf{x}_{t-1} = \mathbf{x}_0$ olur. $\mathbf{x}_t = [\textrm{M}]$ ise*

<!--en:1acf3433-->
*olur ve başka hiçbir değerin pozitif olasılığı yoktur.*

<!--en:990f78fb-->
**İspat.** :eqref:`eq_diffusion-discrete-posterior` ifadesini :eqref:`eq_diffusion-absorbing-kernel` ve :eqref:`eq_diffusion-discrete-qbar` ile değerlendirelim. $\mathbf{x}_0 \bar{\mathbf{Q}}_{t-1}$ vektörü $\mathbf{x}_0$ üzerine $\bar{\alpha}_{t-1}$ ve maske üzerine $1 - \bar{\alpha}_{t-1}$ kütlesi koyar; dolayısıyla yalnızca bu iki öncül durum mümkündür. $\mathbf{x}_t = \mathbf{x}_0$ ise bir maske hiçbir zaman bir belirtece geri dönmediği için $\mathbf{x}_t \mathbf{Q}_t^\top$ vektörü $\mathbf{x}_0$ konumunda $1 - \beta_t$ ve maske konumunda $0$ elemanına sahiptir ve sonsal bir nokta kütlesidir. $\mathbf{x}_t = [\textrm{M}]$ ise elemanlar $\mathbf{x}_0$ konumunda $\beta_t$ ve maske konumunda $1$ olur; bu nedenle normalleştirilmemiş sonsal $\mathbf{x}_0$ üzerinde $\bar{\alpha}_{t-1}\beta_t$ ve maske üzerinde $1 - \bar{\alpha}_{t-1}$ değerini alır. Bunların toplamı olan $1 - \bar{\alpha}_{t-1}(1 - \beta_t) = 1 - \bar{\alpha}_t$, paydadaki $q(\mathbf{x}_t = [\textrm{M}] \mid \mathbf{x}_0)$ olasılığıdır ve $\bar{\alpha}_{t-1}\beta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$ eşitliği sağlanır. $\blacksquare$

<!--en:c12e5b76-->
Bir adım geriye gidildiğinde maskeli bir belirteç ya maskeli kalır ya da temiz değerine geri döner. Bu nedenle :eqref:`eq_diffusion-x0-parameterization` ters modeli $\mathbf{x}_t$ dizisinin maskelenmemiş konumlarını kopyalar ve maskeli olanların her birini birbirinden bağımsız olarak geri dönme olasılığıyla $p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ dağılımından yapılan bir çekilişle değiştirir.

<!--en:8d1277d7-->
### Ağırlıklı Bir Çapraz Entropi

<!--en:48424cae-->
Ters model görünür olanı kopyalar ve yalnızca maskeleri doldurur; dolayısıyla sınırda yalnızca maskeli konumlar bir maliyet yaratabilir. Bu biçimiyle :citet:`Sahoo.Arriola.Schiff.ea.2024` ve :citet:`Shi.Han.Wang.ea.2024` tarafından bulunan sıradaki sonuç bu bölümün merkezindedir: maskeli konumların maliyeti bir çapraz entropidir.

<!--en:bf6e837c-->
**Önerme (maskeli difüzyon sınırı).** *$\bar{\alpha}_0 = 1$, $t \geq 1$ için $\bar{\alpha}_t < 1$ ve $\bar{\alpha}_T = 0$ koşullarını sağlayan yutucu çekirdek ile az önce tanımlanan ters model için,*

<!--en:5fb06c66-->
**İspat.** Önsel terim sıfırlanır: $\bar{\alpha}_T = 0$, $q(\mathbf{x}_T \mid \mathbf{x}_0)$ dağılımını tamamı maskeli dizi üzerinde, aynı zamanda $p(\mathbf{x}_T)$ dağılımına eşit olan nokta kütlesine dönüştürür. Hem $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ hem de $p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ konumlar üzerinden çarpanlarına ayrılır; bu nedenle her ıraksama konum bazlı ıraksamaların bir toplamıdır. Maskelenmemiş bir konumda her iki dağılım da aynı nokta kütlesidir ve ıraksama sıfırdır. Maskeli bir konumda $w_t = (\bar{\alpha}_{t-1} - \bar{\alpha}_t) / (1 - \bar{\alpha}_t)$ yazalım. Gerçek sonsal maske üzerine $1 - w_t$ ve $\mathbf{x}_0^i$ üzerine $w_t$ koyar; model ise maske üzerine $1 - w_t$ ve belirteçler üzerine $w_t\, p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$ koyar; buradan

<!--en:f437fce7-->
elde edilir. Bu ifade $t = 2, \ldots, T$ adımlarını açıklar. Yeniden yapılandırma terimi $\mathbb{E}[-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0 \mid \mathbf{x}_1)]$ değeridir. $w_1 = (1 - \bar{\alpha}_1)/(1 - \bar{\alpha}_1) = 1$ olduğundan model $1$. adımda maskeli olan her konumu $p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_1)$ dağılımından bir çekilişle değiştirir ve geri kalanını kopyalar; dolayısıyla bu terim maskeli konumlar üzerinden $-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_1)$ toplamına, yani toplamın $t = 1$ terimine eşittir. $\blacksquare$

<!--en:e834479c-->
Bu, iki değişiklikle maskeli bir dil modelinin kaybıdır: maskeleme oranı tek bir değerde sabit kalmak yerine hiçten tamama tüm düzeyler boyunca değişir ve her düzey kendi ağırlığını taşır. $\log 2$ değerine ve belirteç sayısına bölündüğünde sınır, görüntüler üzerinde okuyacağımız birim olan belirteç başına bit cinsinden bir kod uzunluğudur (:numref:`sec_mdl-coding-compression`).

<!--en:94dcb8ab-->
$\bar{\alpha}_t = 1 - t/T$ *doğrusal çizelgesi* altında $t$. adımda belirteçlerin $t/T$ kesri maskelenir ve $w_t = (1/T)/(t/T) = 1/t$ olur. Ağır biçimde maskelenmiş bir dizideki hata, hafifçe maskelenmiş bir dizideki aynı hatadan daha az sayılır. Maskeli konumların sayısı $t$ ile orantılı büyüdüğünden her adım, $L$ belirteç için $L/T$ olmak üzere aynı beklenen ağırlıklı maskeli konum sayısını taşır; adımlar yalnızca maskeli belirteçlerini öngörmenin ne kadar zor olduğunda ayrılır.

<!--en:1c449fd9-->
Bu toplam aynı zamanda bir Riemann toplamıdır. :eqref:`eq_diffusion-masked-loss` içindeki iç toplam olan $\mathbf{x}$ dizisinin maskeli konumları üzerindeki çapraz entropi için $\ell(\mathbf{x}_0, \mathbf{x})$ yazalım ve bölümün saatinde $0$ anında veri, $1$ anında tamamı maskeli dizi olacak biçimde azalan bir fonksiyonla $\bar{\alpha}_t = \bar{\alpha}(t/T)$ alarak $T \to \infty$ limitine geçelim. $t$ artık adımları saydığı için zamanı $\tau = t/T$ ile gösteriyoruz. Bu durumda $w_t \approx -\bar{\alpha}'(\tau)/(T(1 - \bar{\alpha}(\tau)))$ olur. Bunun $1/T$ çarpanı tek bir adımın $d\tau$ genişliğidir; böylece sınır şu integrale yakınsar:

<!--en:9dfab90c-->
Şimdi $u = 1 - \bar{\alpha}(\tau)$ maskeleme olasılığını yerine koyalım (bu bölümde $u$ bir hız değil bir olasılıktır). $du = -\bar{\alpha}'(\tau)\, d\tau$ olduğundan integral şu biçimi alır:

<!--en:13dd5814-->
Burada $\mathbb{E}_u$ her belirteci birbirinden bağımsız olarak $u$ olasılıkla maskeler. Zaman yerine maskeleme olasılığı bildirilen bir ağ için bu limit çizelgeye bağlı değildir; bu sonuç Gauss sınırının çizelge değişmezliğinin (:numref:`sec_diffusion-design-space`) ayrık karşılığıdır :cite:`Kingma.Salimans.Poole.ea.2021`.

<!--en:60bfca58-->
Aslında en iyi ağın ikisine de ihtiyacı yoktur. Hangi konumların maskeleneceği belirteçlere hiç bakmayan yazı tura atışlarıyla belirlenir. Girdi hangi konumların maskeli olduğunu ve diğerlerinin ne tuttuğunu bir kez gösterdikten sonra zaman gizli belirteçler hakkında hiçbir ek bilgi katmaz. Maskeli bir konumdaki en iyi öngörü, yani görünür belirteçler verildiğinde o belirtecin koşullu dağılımı, bu nedenle zamana hiç bağlı değildir :cite:`Ou.Nie.Xue.ea.2025` (Alıştırma :exref:`ex_discrete-diffusion-time-agnostic`).

<!--en:e87b8afb-->
Yakın tarihli makalelerin okurları bu limitle başka bir biçimde karşılaşacaktır: sağ kalan her belirteci $-\bar{\alpha}'(\tau)/\bar{\alpha}(\tau)$ hızında maskeleyen :cite:`Campbell.Benton.DeBortoli.ea.2022` ve tek bir belirteçte farklılaşan diziler arasındaki olasılık oranları yardımıyla tersine çevrilen :cite:`Lou.Meng.Ermon.2024` bir *sürekli zamanlı Markov zinciri*. Yutucu çekirdek için böyle bir oran, ağımızın öngördüğü temiz koşullu dağılım ile zamanın bilinen bir fonksiyonunun çarpımıdır :cite:`Ou.Nie.Xue.ea.2025`; dolayısıyla her iki bakış açısı da aynı nesneyi eğitir.

<!--en:8f35283e-->
`masked_loss` fonksiyonu, `alpha_bar` çizelgesi ($\bar{\alpha}_0, \ldots, \bar{\alpha}_T$ değerleri) ve maskenin `mask_id` indisi verildiğinde dizi başına tek bir $t$ adımıyla sınırı tahmin eder; $T$ çarpanı birörnek çekilen bir adımı adımlar üzerindeki toplam için yansız yapar. Toplam birinciden sonraki her eksen üzerinden çalışır, böylece belirteç çiftleri ve görüntüler aynı fonksiyonu paylaşır. Bölümün arayüzlerini korumak için ağlarımız yine $t/T$ değerini alır; Alıştırma :exref:`ex_discrete-diffusion-time-agnostic` eğitilmiş çift modelinin bunu ne kadar az kullandığını ölçer.

<!--en:abad2af4-->
## Maske Kaldırarak Örnekleme

<!--en:4906586e-->
Eğitilmiş bir ağ maskeli her konumda bir dağılım verir. Üretim süreci hangi konumların ne zaman doldurulacağına karar vermelidir.

<!--en:abd82a27-->
### Paralel Açığa Çıkarmalar ve Bağımsızlık Hatası

<!--en:b91d9d37-->
Üretim tamamı maskeli diziden başlar. $t$. adımda tek bir ileri geçiş maskeli her konumda $p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$ dağılımını verir; maskeli her konum bir aday belirteç çeker ve bunu $w_t$ olasılıkla kabul eder. :numref:`sec_diffusion-samplers` içindeki Gauss örnekleyicilerinde olduğu gibi $T$ ağ değerlendirmesi harcamak istemeyiz; bu yüzden $T = t_0 > t_1 > \cdots > t_S = 0$ düzeylerini seçer ve aralarında sıçrarız. Düzey atlamak çekirdeklerin bileşkesini alır ve yukarıda gösterilen çökme özelliği uyarınca yutucu çekirdeklerin çarpımı yine yutucudur. Dolayısıyla daha kaba zincir kendi düzeylerinde :eqref:`eq_diffusion-discrete-qbar` marjinallerine sahiptir ve önerme ona hiç değişmeden uygulanır: `unmask` fonksiyonu her maskeli belirteci $(\bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}) / (1 - \bar{\alpha}_{t_k})$ olasılıkla açığa çıkararak $t_k$ düzeyinden $t_{k+1}$ düzeyine sıçrar.

<!--en:0a499ed3-->
Açığa çıkarma kararları hiçbir zaman ağa bakmaz; bu nedenle her belirtecin ne zaman belireceğini önceden söyleyebiliriz. Maskeli kalma olasılıkları olan $(1 - \bar{\alpha}_{t_{k+1}})/(1 - \bar{\alpha}_{t_k})$ sıçramalar boyunca çarpılır ve teleskopik olarak sadeleşir: ileri zincir altında olduğu gibi bir belirteç $t_k$ düzeyinde hâlâ $1 - \bar{\alpha}_{t_k}$ olasılıkla maskelidir. Dolayısıyla diğer konumlardan bağımsız olarak $k = 0, \ldots, S - 1$ için $k$. sıçramada $\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$ olasılıkla açığa çıkarılır.

<!--en:3b3d2d0f-->
Ağın öngörüsü konumlar üzerinden bir çarpımdır. Aynı sıçramada açığa çıkarılan belirteçler bu nedenle her biri kendi öngörülen dağılımından olmak üzere birbirinden bağımsız çekilirken, farklı sıçramalarda açığa çıkarılan belirteçler her biri halihazırda açığa çıkarılmış olanlara koşullu olmak üzere art arda çekilir. Bu bağımsızlığın maliyeti nedir? Herhangi bir maliyet yaratabileceği en küçük durumla, yani iki belirteçle başlayalım.

<!--en:4ce8897c-->
Bölümün ortak örneği bu iki belirteci sağlar. Bu örnek, düzlemde $(-2.5, -1.5)$, $(2.5, -1.5)$ ve $(0, 2.5)$ ortalamalarına, $0.5$, $0.3$ ve $0.2$ ağırlıklarına ve $0.5$ standart sapmasına sahip üç Gauss karışımıdır (:numref:`sec_diffusion-denoising`). Düzlemi $[-5, 5]^2$ üzerinde $32 \times 32$ boyutlu bir ızgaraya nicemlemek her örneği iki eksen boyunca hücresinin indisleri olan bir belirteç çiftine dönüştürür. Çiftlerin $p$ tablosunda her moda bir tane düşmek üzere üç öbek bulunur. Bunun $p^1$ ve $p^2$ marjinalleri birinci eksen boyunca üç tepeye sahipken iki mod aynı yüksekliği paylaştığı için ikinci eksen boyunca yalnızca iki tepeye sahiptir. Marjinallerin çarpımı olan $p^1 \otimes p^2$, iki belirteci bağımsız olarak çeker ve birinin bir tepesiyle diğerinin bir tepesinin her kesişimine bir öbek koyar: üçü hiçbir verinin bulunmadığı yerde olmak üzere altı öbek.

<!--en:9229e90e-->
Şimdi maskeli her konumdaki öngörüsü, maskelenmemiş olanlar verildiğinde o belirtecin gerçek koşullu dağılımı olan *tam* bir ağ ele alalım. Doğrusal çizelge altında $S$ eşit sıçramayla her sıçrama için $\Delta_k = 1/S$ olur; dolayısıyla her iki belirteç $S \cdot (1/S)^2 = 1/S$ olasılıkla aynı sıçramada açığa çıkarılır ve bu olayda çift $p^1 \otimes p^2$ çarpımından gelir. Aksi halde bir belirteç kendi marjinalinden, diğeri ise daha sonra kendi koşullu dağılımından çekilir ve çift $p$ dağılımından gelir. Örnekleyici şu karışımdan çekiliş yapar:

<!--en:98d9a40f-->
İki olasılık tablosunun mutlak farkları toplamının yarısı olan toplam değişim uzaklığında bu karışım, $p$ dağılımından $\mathrm{TV}(p^1 \otimes p^2, p)/S$ kadar uzaktadır. Hata adım sayısının tersiyle düşer ve belirteçler arasındaki bağımlılıkla büyür.

<!--en:aa78435a-->
Hiçbir şey hesaplamadan önce tek adım hatasını öngörebiliriz. Çarpımın üç hayalet öbeği kütlenin $0.5 \cdot 0.2 + 0.3 \cdot 0.2 + 0.2 \cdot 0.8 = 0.32$ kadarını alır ve hiçbir öbek örtüşmeseydi toplam değişim uzaklığı tam olarak bu olurdu. Hücre olasılıkları tek boyutlu Gauss integrallerine ayrışır; böylece aşağıdaki hücre entropisi, iki belirtecin karşılıklı bilgisi ve dört adım sayısı için tam bir ağın örnekleyici hatasıyla birlikte $p$ tablosunu tam olarak hesaplar.

<!--en:62cb2dd9-->
Tek adımlı örnekleyici kütlenin $0.314$ kadarını yanlış yere koyar; komşu öbekler hafifçe örtüştüğü için bu değer öngörülen $0.32$ değerinden biraz küçüktür ve otuz iki adım hatayı $0.010$ düzeyine indirir.

<!--en:bee37495-->
### Güvene Göre Sıralı Açığa Çıkarmalar

<!--en:9db219f4-->
Uygulamadaki birçok örnekleyici maskeleri rastgele açmaz. MaskGIT :cite:`Chang.Zhang.Jiang.ea.2022` ve difüzyon dil modeli LLaDA :cite:`Nie.Zhu.You.ea.2025` maskeli her konumda bir aday çeker, kendi öngörülen dağılımları altında en yüksek olasılıklı adayları tutar ve diğerlerini yeniden maskeler. Bu *güvene dayalı yeniden maskeleme*, hangi belirteçlerin açığa çıkarılacağını çektiği değerlerden seçer. Bu yöntem rastgele bir sıradan daha mı iyidir? İki belirteçli tablo hiçbir eğitime gerek kalmadan yanıt verir. İki belirteç için güvene dayalı yeniden maskeleme her ikisini de marjinallerinden çeker ($A \sim p^1$ ve $B \sim p^2$), kendi marjinali altında daha olası olan çekilişi tutar ve diğerini tutulan belirteç verildiğindeki koşullu dağılımından yeniden çeker. Çıktı tablosu şudur:

<!--en:2dd998ac-->
Burada birinci terim birinci belirtecin $a$ çekilişini, ikinci terim ise ikincinin $b$ çekilişini tutar. Hücre bu tabloyu tek adımın, iki rastgele sıçramanın ve sabit bir sıranın (birinci belirteç marjinalinden, ikincisi koşullu dağılımından) tablolarıyla karşılaştırır.

<!--en:1d3c8edf-->
Tam koşullu dağılımlarla, belirteçler çekilmeden önce sabitlenen soldan sağa veya rastgele bir sıra, sabit sıranın gösterdiği gibi adım başına bir belirteç açığa çıkardığında tamdır. İki rastgele sıçrama zamanın yarısında her iki belirteci birlikte açığa çıkarır ve tek adım hatasını yarıya indirir. Şaşırtıcı biçimde, yine adım başına bir belirteç açığa çıkaran ama sırasını çektiği değerlerden seçen güvene dayalı yeniden maskeleme, $0.157$ değerine karşı $0.179$ ile $p$ dağılımından iki rastgele sıçramaya göre daha uzağa düşer. Formül bunun nedenini gösterir. Küçük bir moddan yapılan çekilişin marjinal olasılığı küçüktür; bu yüzden karşılaştırmayı kaybetme eğilimindedir ve kazanan verildiğinde küçük moda nadiren geri dönen koşullu dağılımdan yeniden çekilen taraf o olur. Örnekleyici modları arar: en küçük mod $0.2$ değerinden yaklaşık $0.07$ değerine düşer ve entropi $4.84$ değerinden $4.41$ nata iner. Metin üzerinde daha düşük entropi çoğu zaman akıcılık olarak okunur ve kusurlu bir ağla önce kolay konumları açığa çıkarmak yardımcı olabilir. Ancak sınır bu örnekleyiciyi tanımlamaz ve yanlılığını saptayamaz. Sınır öngörüleri rastgele maskeler altında puanlar; başka bir deyişle rastgele sıralı örnekleyiciyi tanımlar.

<!--en:87124d53-->
## Eğitilmiş Gürültü Gidericiler

<!--en:dca92cf6-->
Şimdiye kadar her sayı tam bir tablodan geldi. Şimdi önce her hatanın kaynağına atanabildiği çift üzerinde, ardından da görüntüler üzerinde ağlar eğitiyoruz.

<!--en:cefbc8a2-->
### Nicemlenmiş Karışım

<!--en:68f906cf-->
Çift için kurulan ağ, $K$ indisinde otuz üçüncü bir değer olarak maskeyle birlikte her iki belirtecin one-hot kodlamasını ve $t/T$ zamanını alır; her konumda $32$ temiz değer üzerindeki logitleri üretir. Çizelge $T = 32$ adımlı doğrusal çizelgedir.

<!--en:7c0e1ab8-->
Ağı, karışımdan yapılan taze çekilişler üzerinde yığın başına her biri birörnek çekilmiş bir adıma sahip 512 çiftle ve 6000 güncelleme boyunca bir kosinüs eğrisi izleyerek azalan öğrenme oranıyla `d2l.train_regression` (:numref:`sec_diffusion-denoising`) kullanarak eğitiyoruz.

<!--en:bd4e1baf-->
İki konum olduğunda sınırdaki beklenti tam olarak hesaplanabilir. Her adımda en az bir maske içeren üç maske örüntüsü vardır. $m$ maskeli bir örüntünün olasılığı $u = 1 - \bar{\alpha}_t$ olmak üzere $u^m (1 - u)^{2 - m}$ değeridir ve 1024 çift tabloyla ağırlıklandırılır. Bu ortalama, herhangi bir modelin ulaşabildiği en küçük ortalama negatif log-olabilirlik olan tablo entropisinin altına düşemez (:numref:`sec_mdl-information_theory`). Bir ağ buna ne kadar yaklaşabilir?

<!--en:06450b94-->
Tablodan çekilen bir çiftin iki belirteci için $X^1$ ve $X^2$ yazarak bunu tam bir ağ için hesaplayalım. Sınır, her belirteci ters zincirin onu açığa çıkardığı adımda puanlar: $w_t$ ağırlığı ile belirtecin $t$. adımda maskeli olma olasılığı olan $1 - \bar{\alpha}_t$ değerinin çarpımı, ters zincirin onu $t$. adımda açığa çıkarma olasılığı olan $\bar{\alpha}_{t-1} - \bar{\alpha}_t$ farkına eşittir. Belirteçler farklı adımlarda açığa çıkarıldığında ilki marjinalinden, ikincisi ise ilki verildiğindeki koşullu dağılımından öngörülür; ikisi birlikte $H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$ maliyet yaratır, daha fazlasını değil. Aynı adımda açığa çıkarılan iki belirteç ise marjinallerinden bağımsız olarak öngörülür ve $H(X^1, X^2)$ yerine $H(X^1) + H(X^2)$ maliyet yaratarak $I(X^1; X^2)$ karşılıklı bilgisi kadar bir fazlalık doğurur (:numref:`sec_mdl-mutual-information`). Doğrusal çizelge altında her belirteç belirli bir adımda $1/T$ olasılıkla açığa çıkarılır; bu nedenle her ikisi aynı adımda $T \cdot (1/T)^2 = 1/T$ olasılıkla açığa çıkarılır ve tam bir ağ şu değere ulaşır:

<!--en:7304284a-->
(Alıştırma :exref:`ex_discrete-diffusion-revealed-together` bu argümanı her çizelge için geçerli bir ispata dönüştürür.) Konumları bağımsız olarak öngören hiçbir ağ $4.840 + 0.479/32 \approx 4.855$ nat olan bu tabanın altına inemez. $T \to \infty$ iken hiçbir iki belirteç aynı adımda açığa çıkarılmaz ve taban entropiye düşer.

<!--en:e0b5d0a8-->
Sınır, entropinin yüzde iki nattan daha az üzerinde yer alır: model her belirtecin marjinalini ve diğeri verildiğindeki koşullu dağılımını öğrenmiştir. Boşluğun neredeyse tamamı tabandan kaynaklanır; ağın taban üzerindeki kendi fazlalığı binde bir nat mertebesindedir. Bu taban yalnızca sınırın gevşekliği değildir: tam bir ağın otuz iki adımlı örnekleyicisi $p$ yerine $(1 - 1/32)\, p + (1/32)\, p^1 \otimes p^2$ dağılımını modeller. Sınır ve örnekleyici neyin kaybedildiği konusunda hemfikirdir.

<!--en:9c2e5bc8-->
Eğitilmiş örnekleyici de aynı kaybı mı yaşar? İki belirteçle bunun çıktı tablosu örneklenmek yerine toplanarak hesaplanabilir. Her belirteç diğerinden bağımsız olarak $k$. sıçramada $\Delta_k$ (kodda `pi`) olasılıkla açığa çıkarılır. Birlikte açığa çıkarılan belirteçler ağın o düzeydeki iki marjinalinden, daha sonra açığa çıkarılan bir belirteç ise ilki verildiğindeki koşullu dağılımından çekilir. `conditionals` bir çift modelinden bu öngörüleri okur ve `sampler_table` sıçramalar üzerinden toplam alır; gerçek marjinaller ve koşullu dağılımlar beslendiğinde daha önce yazdırılan tam ağ hatalarını yeniden üretmelidir.

<!--en:5e326cb0-->
`conditionals` imzasına sahip bir `cond` fonksiyonu verildiğinde `sampler_table`, $S$ adımlı maske kaldırma örnekleyicisinin tam çıktı dağılımını oluşturmak üzere tüm sıçrama bileşimleri üzerinden toplam alır; bunu $S \in \{32, 8, 2, 1\}$ boyunca hem `pair_model` hem de `exact` için gerçek bileşik `table` dağılımıyla karşılaştırıyoruz:

<!--en:387b6941-->
Tam sütun $0.314/S$ yasasını yeniden üretir ve eğitilmiş örnekleyici her adım sayısında onu izler. Ağın kendi hatası, yani eğitilmiş tablo ile tam tablo arasındaki uzaklık, her $S$ için yaklaşık $0.01$ düzeyindedir. Bu hata otuz iki adımda uzaklığı $0.010$ değerine karşı $0.020$ yaparak iki katına çıkarırken bir veya iki adımda neredeyse hiç fark yaratmaz. Daha fazla adım bu hatayı ortadan kaldıramaz; yalnızca daha iyi bir ağ kaldırabilir.

<!--en:96a67ca5-->
Aşağıdaki paneller 2000 veri çiftini ve her örnekleyiciden `unmask` ile çekilip kendi hücresi içine rastgele yerleştirilen 2000 çifti gösterir. Tek adımlı örnekleyici, bir modun sütununun başka bir modun satırıyla kesiştiği üç hayalet öbeği doldurur.

<!--en:5eee50d2-->
### İkili Belirteçler Olarak Görüntüler

<!--en:a21e47ef-->
İki belirteç işleyişi gösterir; bir görüntü ise bunu ölçekli olarak sergiler. Görüntüler için maskeli difüzyon öğrenilmiş bir belirteçleştiricinin ayrık kodları üzerinde çalışır :cite:`Chang.Zhang.Jiang.ea.2022`. Burada hiçbir belirteçleştirici gerektirmedikleri için ikili pikseller bu tür kodların yerini tutar. Fashion-MNIST görüntülerini yarı yoğunlukta eşiklemek her pikseli iki değerli bir belirteç yapar ve maskeli bir piksel üçüncü değere sahip olur. Böylece bir görüntü bir ızgara üzerinde 784 belirteçlik bir diziye dönüşür; dolayısıyla ağ bu bölümün U-Net mimarisi olabilir (:numref:`sec_diffusion-images`); one-hot kodlamasını üç girdi kanalı olarak alır ve temiz pikselin logitlerini iki çıktı kanalı olarak döndürür. Kayıp ve örnekleyici, $T = 100$ adımlı doğrusal bir çizelge ve 2 indisindeki maskeyle çift modelininkilerle aynıdır.

<!--en:f8b0eec9-->
Eğitim, sabit öğrenme oranıyla ve yarı ömrü 1000 güncelleme olan hareketli ağırlık ortalamasıyla 128 görüntülük yığınlar üzerinde 6000 güncelleme sürer.

<!--en:35b02d21-->
Ayrılmış 1000 görüntü üzerinde her görüntü ve düzey için bir rastgele maskeyle sınırı tahmin ediyor ve bunu eğitim kümesindeki her konumda beyaz piksel sıklığını kullanarak pikselleri bağımsız kabul eden bir modelin çapraz entropisiyle karşılaştırıyoruz.

<!--en:72143753-->
Bağımsız pikseller için yaklaşık 0.70 bit değerine karşılık sınır piksel başına yaklaşık 0.17 bittir: kod uzunluğu olarak okunduğunda ayrılmış bir giysi için yaklaşık 550 bit yerine yaklaşık 135 bit demektir. Kabul etmek gerekir ki bir pikselin komşularına bakan hemen her model bağımsız pikselleri açık farkla geçtiği için bu zayıf bir ölçüttür. Çalıştırmanın ortaya koyduğu şey bu farkın büyüklüğüdür: pikseller arasındaki bağımlılığı modellemek bağımsız piksellerin kod uzunluğunun en az dörtte üçünü tasarruf ettirir ve ağ bunu başaracak kadar bağımlılık öğrenmiştir. Adil rakip, pikselleri tarama sırasıyla teker teker açığa çıkaran aynı büyüklükte bir model olurdu. Burada böyle bir model eğitmiyoruz; :numref:`subsec_diffusion-autoregression` metin üzerinde maskeli difüzyon ile soldan sağa modellerin nasıl karşılaştırıldığını aktarır.

<!--en:26ba011e-->
Örnekleyici yüz adımda 1000 görüntü çeker; ızgara ilk 48 tanesini gösterir.

<!--en:adc0cdf4-->
Örneklerin çoğu önceki bölümlerin gri düzeyli örneklerinden daha kaba olsa da tanınabilir ikili giysilerdir; yaklaşık beşte biri bir parçadan ibarettir ya da neredeyse boştur. Altı bin güncelleme U-Net ağını eksik eğitilmiş bırakır; ancak bu burada kabul edilebilirdir: deney en iyi giysiyle değil sınır ve adım sayısıyla ilgilidir. Yüz sıçramanın her biri, daha önceki sıçramalarda açığa çıkarılan her pikseli gören öngörülerden çekilen yaklaşık sekiz pikseli açığa çıkarır. Bir sonraki ızgara her biri yaklaşık 200 piksellik dört sıçrama kullanır.

<!--en:dd641660-->
Hiçbir giysi sağ kalmaz. İlk sıçrama piksellerini, yalnızca giysilerin nerede bulunma eğiliminde olduğunu bilen tamamı maskeli görüntü öngörülerinden bağımsız olarak çeker ve daha sonraki her sıçrama bu gürültü üzerine koşullandırır. Geriye, dokularla doldurulmuş ve belirli bir giysiden çok ortalama bir giysiye benzeyen bir dış hat kalır.

<!--en:423a8961-->
Dört adımın ne kaybettiğini ölçmek için her türden 1000 görüntüde dört komşusunun tamamından farklı olan pikselleri, yani *benekleri* sayıyor ve her kesri 1000 görüntü üzerindeki standart hatasıyla birlikte yazdırıyoruz. Üçüncü bir grup, yüz adımın hâlâ ne kaybettiğini göstermek için sıçrama başına ortalama bir piksel düşecek biçimde 784 sıçrama yapar. Zincirin yüz düzeyi bu kadar çok sıçramayı taşıyamaz: `unmask` düzeylerini zincirin düzeylerine yuvarlar ve iki eşit düzey arasındaki bir sıçrama hiçbir şey açığa çıkarmaz. Bu nedenle bu sıçramalar kendilerine ait 784 düzeyli doğrusal bir çizelge üzerinde çalışır. Bunların $k/784$ zamanlarının çoğu ağın eğitildiği yüz zamanın arasına düşer (son yedisi en küçüğünün altında kalır) ve maskeli piksel sayısı her durumda ağa zamanı söyler.

<!--en:630b8e2c-->
Veride bin iç piksel başına yaklaşık dört benek varken dört adımlı örneklerde yaklaşık dokuz katı bulunur: bu, tek adımlı çiftteki hayalet öbeklerin görüntüdeki karşılığıdır. Yüz adımlı örneklerde veridekinin yaklaşık iki katı benek vardır ve burada iki neden birbirine karışır: sıçrama başına hâlâ yaklaşık sekiz piksel belirir ve 6000 güncellemeden sonra ağ kusurludur. 784 adımlı satır bu ikisini birbirinden ayırır. Çift modelinde olduğu gibi daha fazla sıçrama bağımsızlık hatasını küçültürken ağın kendi hatasını olduğu yerde bırakır ve sıçrama başına bir piksel yüz adımlı fazlalığın üçte ikisini ila dörtte üçünü ortadan kaldırır. Yalnızca görüntü çekilişlerindeki rastgelelik bu düşüşü üretebilir miydi? Her iki satır da aynı ağdan gelir; dolayısıyla karşılaştırmadaki tek şans etkeni her birinin 1000 görüntüsüdür. Her sayım, standart hatası 0.00016 ila 0.0002 olan bağımsız görüntüler üzerinden bir ortalamadır ve bu tür iki ortalamanın farkının standart hatası yaklaşık 0.00026 düzeyindedir; düşüş bunun yaklaşık on katıdır. Yüz adımın kaybettiği şeyin çoğu bu nedenle ağ değil bağımsızlık hatasıdır. 784 adımlı örnekleri veridekinin yaklaşık 1.3 katı benekle, yani verinin hâlâ yaklaşık dört fark standart hatası üzerinde bırakan geri kalan kısım ise ağın kendi hatası artı bir pikselin sıçramasını bir komşusuyla nadiren paylaştığında geriye kalan az miktardaki bağımsızlıktır; Alıştırma :exref:`ex_discrete-diffusion-pairs-revealed`e bu ikisini birbirinden ayırır.

<!--en:e449282d-->
## Komşu Modeller ve Geriye Bakış

<!--en:ebfe418b-->
Bu bölüm maskeli difüzyonu kendi kavramlarıyla ele aldı. Kitaptaki komşuları :numref:`sec_gpt` ve :numref:`sec_transformer` dil modelleri, ataları ise bu bölümün daha önceki alt bölümleridir.

<!--en:3e62b17a-->
### Difüzyon ve Otoregresyon

<!--en:c39c2aeb-->
:numref:`sec_gpt` içindeki dil modelini eğitmiş bir okur onun bu modelle nasıl ilişkili olduğunu bilmek isteyecektir. Örnekleyicileri adım başına açığa çıkardıkları belirteç sayısına göre sıraladığımızda iki belirteçli tablolar bu soruyu yanıtlar.

<!--en:ab02578d-->
Soldan sağa sabit bir sırayla adım başına bir belirteç açığa çıkardığınızda örnekleyici :numref:`sec_gpt` içindeki dil modelinin biçimini alır. Koşullu dağılımları, ağın maskelenmemiş bir öneke ve maskeli bir geri kalana sahip girdilerdeki öngörüleridir. Çift üzerinde bu, dört sıralı tablonun $p$ dağılımından $0.000$ uzaklıktaki sabit sıralı satırıdır: tam koşullu dağılımlarla tek belirteçlik açığa çıkarmalardan oluşan bir zincir tamdır ve kaybı entropidir.

<!--en:2e15e121-->
Birörnek rastgele bir sırayla adım başına bir belirteç açığa çıkardığınızda örnekleyici, kaybı tüm sıraların negatif log-olabilirliklerinin ortalamasını alan *sıradan bağımsız bir otoregresif model* olur :cite:`Uria.Murray.Larochelle.2014`. :citet:`Hoogeboom.Gritsenko.Bastings.ea.2022`, bu kaybın zamanı yok sayan bir ağ için :numref:`subsec_diffusion-masked-ce` sürekli zaman sınırı olduğunu (Alıştırma :exref:`ex_discrete-diffusion-order-agnostic` bunu bir Beta integraliyle türetir); :citet:`Ou.Nie.Xue.ea.2025` ise maskeli bir belirteç için en iyi öngörü yalnızca halihazırda açığa çıkarılmış belirteçlere bağlı olduğundan zamanı yok saymanın hiçbir şey kaybettirmediğini gösterdi. Böylece maskeli bir difüzyon modeli tüm sıralar üzerinde aynı anda bir dil modeli olarak eğitilir. Tam bir ağ için her sıra aynı bileşik olabilirliği, yani verinin entropisini verir; dolayısıyla sürekli zaman sınırı sıkıdır. Çiftin tabanına sıralar açısından bakıldığında görülen şey budur: $T \to \infty$ iken hiçbir iki belirteç birlikte açığa çıkarılmaz ve $I/T$ fazlalığı yok olur.

<!--en:302980fc-->
Adım başına birkaç belirteç açığa çıkardığınızda örnekleyici bağımsızlık hatasına katlanır: çift üzerinde $S$ sıçrama kütlenin $1/S$ kadarını marjinallerin çarpımından çeker ve $T$ adımlı sınır $I/T$ kadar yükselir. Karşılığında soldan sağa bir modelin $L$ değerlendirmeye ihtiyaç duyduğu yerde $S$ ağ değerlendirmesi $L$ belirteç üretir.

<!--en:6510aee3-->
Ne var ki bu iki değerlendirme türü aynı büyüklükte değildir. Anahtarlarını ve değerlerini önbelleğe alan soldan sağa bir model (:numref:`sec_kv-cache`) adım başına tek bir yeni belirteç işler. Gürültü gidericinin ise nedensel maskesi yoktur; bu yüzden açığa çıkarılan bir belirteç her konumdaki etkinleştirmeleri değiştirir, hiçbir şey önbelleğe alınamaz ve her değerlendirme tüm $L$ konum üzerinde tam bir geçiştir. Belirteç geçişi cinsinden sayıldığında maliyetler $S L$ karşısında yaklaşık $L$ kadardır. Dolayısıyla paralel kod çözme ardışık adımlardan ve onlarla birlikte gecikmeden tasarruf ederken toplam aritmetik maliyeti tipik olarak daha yüksektir. Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` adımlar boyunca yaklaşık önbellekleri yeniden kullanarak, blok difüzyonu :cite:`Arriola.Gokaslan.Chiu.ea.2025` ise tamamlanmış bloklar üzerinde tam bir önbellekle blok blok kod çözerek bu maliyetin bir kısmını geri kazanır.

<!--en:5ca15a75-->
Uç noktada, bir metnin belirteçlerinin %15 kadarını gizleyip bunları her iki taraftan öngören BERT yer alır :cite:`Devlin.Chang.Lee.ea.2018`; :numref:`sec_transformer` içindeki maskeli dil modeli de her baytı %15 olasılıkla maskeleyerek aynı şeyi yapar. Bu tek maskeleme düzeyine kısıtlandığında :eqref:`eq_diffusion-masked-loss` kaybı, BERT modelinin bazı maskeleri rastgele veya değişmemiş belirteçlerle değiştirmesi farkına kadar onların maskeli belirteç amacına, yani gizli belirteçlerin toplanmış negatif log-olabilirliğine dönüşür. Maskeli bir dil modeli böylece tek bir maskeleme düzeyi görmüş olsa da tek adımlı bir ayrık difüzyon modelidir :cite:`Austin.Johnson.Ho.ea.2021`; tamamı maskeli diziden başlayan bir örnekleyici ona eğitildiği her şeyden çok uzak girdiler gösterirdi.

<!--en:969f7786-->
Bu iki ucun arasında, gürültü gidericisi nedensel maskesi olmayan, $[\textrm{M}]$ için fazladan bir sözcük dağarcığı girdisine sahip ve zaman girdisi bulunmayan bir Transformer olan günümüzün difüzyon dil modelleri yer alır :cite:`Nie.Zhu.You.ea.2025`. Bu modeller ne kazandırır? Verinin bol olduğu yerde olabilirlik kazandırmaz: baştan sona taze veri kullanıldığında maskeli difüzyon, aynı kayba ulaşmak için otoregresif bir modelden sabit bir çarpan kadar daha fazla hesaplama gerektirir :cite:`Nie.Zhu.Du.ea.2025`. Veri kıt olduğunda ve defalarca tekrarlandığında ise öne geçebilir :cite:`Prabhudesai.Wu.Zadeh.ea.2025`; yazarlar bunu rastgele maskelerin veri artırma işlevi görmesine bağlar. Bu modellerin gerekçesi ağ değerlendirmesi başına çok sayıda belirteç yazıp daha az ardışık adıma ihtiyaç duyan paralel kod çözmeye ve bir boşluğun her iki yanındaki metne koşullandıran boşluk doldurmaya dayanır.

<!--en:f855e60b-->
### Difüzyon Modellerine Geriye Bakış

<!--en:e235f60e-->
Ek okuma bölümü dışında bu bölüm ve onunla birlikte İleri Düzey faslı burada sona eriyor; bu yüzden bir kez geriye dönüp bakalım. Her alt bölümü tek bir fikir taşıdı: her gürültü düzeyinde gürültülü bir noktadan temiz noktayı öngören bir ağ bir üreticidir ve bir örnekleyici onun öngörülerini integre ederek veriye dönüştürür. Belirteçler için gürültülü nokta kısmen silinmiş bir diziye, öngörü silinen değerler üzerinde bir dağılıma ve integrasyon ise bir açığa çıkarmalar dizisine dönüştü; sınır hiç değişmeden taşındı.

<!--en:63601d02-->
Bu yanıtın her parçasının bir sakıncası vardır ve bir uygulayıcı bunların tümüyle karşılaşır. Yoğunluk bir sınır olarak gelir ve en iyi sınırı veren ağırlıklandırma en iyi örnekleri veren ağırlıklandırma değildir (:numref:`sec_diffusion-design-space`). Bir regresyon :numref:`chap_gans` içindeki çekişmeli oyunun yerini alır, ancak örnekleme ağı defalarca çağırır: özgün DDPM zinciri için bin kez, iyi bir çözücüyle birkaç on kez (:numref:`sec_diffusion-samplers`) ve ancak bir öğrenci ağı damıtan ikinci bir eğitim çalıştırmasından sonra bir avuç kez (:numref:`sec_diffusion-few-step`). Bir gizil uzay büyük görüntüleri karşılanabilir kılar ama önce eğitilip sonra dondurulan ikinci bir modeli, yani otokodlayıcıyı ekler (:numref:`sec_diffusion-latent`). Metin içinse değerlendirme başına çok sayıda belirteç bağımsızlık hatasını beraberinde getirir ve örnekleyici yazdığını geri alamaz.

<!--en:55fcb1bb-->
Birkaç soru açık kalmaya devam ediyor. Öğretmenlerinin yörüngeleri boyunca eğitilen az adımlı öğrenciler hâlâ öğretmenin gerisinde kalır. Öğretmenlerini yakalayan veya geçen öğrenciler dağılım eşleştirmeye bir eleştirmen ekler ve gürültüden örneğe giden gönderimden vazgeçer (:numref:`sec_diffusion-few-step`). Hem en iyi olabilirliği hem de en iyi örnekleri verdiği bilinen tek bir ağırlıklandırma yoktur. Metin üzerinde maskeli difüzyon ile otoregresyon arasındaki hesaplama farkının en büyük ölçeklerde sürüp sürmediği ise bu kitaptakilerden çok daha büyük deneylerle belirleniyor[; Dil Modelleri faslı incelediği mimariler arasında difüzyon dil modellerine geri döner (:numref:`sec_lm_architectures_fr`)]{.content-visible when-profile="staging"}.

<!--en:30ac03ff-->
## Özet

<!--en:149affee-->
Ayrık difüzyon kategorik belirteçleri satır-stokastik $\mathbf{Q}_t$ geçiş matrisleri aracılığıyla bozar; yutucu çekirdek altında her belirteç $t$ adım boyunca $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$ olasılıkla sağ kalır, aksi halde $[\textrm{M}]$ ile değiştirilir. Negatif log-olabilirlik üzerindeki varyasyonel sınırı, $w_t = (\bar\alpha_{t-1} - \bar\alpha_t)/(1 - \bar\alpha_t)$ ağırlıklı (doğrusal çizelge altında $1/t$) ve sürekli zaman limiti $\int_0^1 \frac{1}{u}\, \mathbb{E}_u[\ell]\, du$ olan maskeli belirteç çapraz entropilerinin ağırlıklı bir toplamına sadeleşir; burada bağımsız maskeleme, maskeli bir konumdaki en iyi temiz belirteç dağılımını zamandan bağımsız kılar. Ters model her adım içinde konumlar boyunca çarpanlarına ayrıldığından birden çok belirtecin maskesini aynı anda kaldırmak bir bağımsızlık hatası doğurur: iki belirteçli bir $p$ dağılımı üzerinde $S$ eşit doğrusal sıçrama, $1/S$ ile orantılı toplam değişim hatasıyla $(1 - 1/S)p + (1/S)p^1 \otimes p^2$ karışımından örnekleme yapar ve $T$ adımlı sınır tabanı $H(X^1, X^2)$ entropisini $I(X^1; X^2)/T$ kadar aşar. Maske kaldırma çizelgeleri üzerinden bakıldığında maskeli difüzyon klasik dizi modellerini birbirine bağlar: soldan sağa adım başına bir belirteç açığa çıkarmak otoregresif modellemeyi (:numref:`sec_gpt`), rastgele bir sırayla adım başına bir belirteç açığa çıkarmak sıradan bağımsız otoregresyonu ve tek bir $u = 0.15$ maskeleme oranında eğitim yapmak BERT modelini (:numref:`sec_transformer`) geri verir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:26f0478c-->
1. **Birörnek çekirdek.** İleri zincirin her adımda $\beta_t > 0$ olmak üzere $\mathbf{Q}_t = (1 - \beta_t)\, \mathbf{I} + \beta_t\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$ birörnek çekirdeğini kullandığını varsayın.
    1. $\bar{\mathbf{Q}}_t = \bar{\alpha}_t\, \mathbf{I} + (1 - \bar{\alpha}_t)\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$ olduğunu ve $\bar{\alpha}_t + (1 - \bar{\alpha}_t)/K$ olasılıkla $\mathbf{x}_t = \mathbf{x}_0$ sağlandığını gösterin. Dolayısıyla $t$. adımda bir değer gösteren bir belirteç yeniden örneklenmiş olabilir. Bir ağın bu çekirdek altında her konum hakkında yanıtlaması gereken ama yutucu çekirdek altında yanıtlamak zorunda olmadığı soru nedir?
    1. $\mathbf{x}_t = \mathbf{x}_0$ ve $\mathbf{x}_t \neq \mathbf{x}_0$ durumlarını ayrı ayrı ele alarak :eqref:`eq_diffusion-discrete-posterior` ifadesinden $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ sonsal dağılımını türetin. İki noktalı :eqref:`eq_diffusion-masked-posterior` sonsalının aksine $t \geq 2$ için $K$ değerin her birinin pozitif olasılığa sahip olduğunu gösterin.
    1. Sınırın ıraksama terimleri bu sonsalı her konumda ters modelle karşılaştırır. Bunları değerlendirmek :eqref:`eq_diffusion-masked-loss` içindeki toplam terimine kıyasla neden daha maliyetlidir?
   :exlabel:`ex_discrete-diffusion-uniform-kernel`

<!--en:5c2cb4c8-->
1. [code] **Birlikte açığa çıkarılan çiftler.** Örnekleyicinin $\bar{\alpha}_0 = 1$ ve $\bar{\alpha}_T = 0$ koşullarını sağlayan bir çizelge altında $T = t_0 > t_1 > \cdots > t_S = 0$ düzeylerini kullandığını varsayın ve $k = 0, \ldots, S - 1$ için $k$. sıçramadaki $\bar{\alpha}$ artışını $\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$ ile gösterin.
    1. $t_k$ düzeyleri üzerindeki daha kaba zincirde bir belirteç diğer konumlardan bağımsız olarak $k$. sıçramada $\Delta_k$ olasılıkla açığa çıkarılır. İki belirtecin aynı sıçramada $\rho = \sum_k \Delta_k^2$ olasılıkla açığa çıkarıldığını ve toplamı bir olan tüm $S$ artışlar arasında eşit $\Delta_k = 1/S$ artışlarının $\rho$ olasılığını minimize ettiğini gösterin.
    1. Tam bir ağla örnekleyicinin nicemlenmiş karışımın iki belirtecini $(1 - \rho)\, p + \rho\, p^1 \otimes p^2$ dağılımından çektiğini gösterin.
    1. $L$ belirteçlik bir dizi ve eşit artışlar için aynı sıçramada açığa çıkarılan belirteç çiftlerinin beklenen sayısını hesaplayın. $L = 1024$ için kaç adım bu sayıyı birin altında tutar? Bu sayım metin üzerindeki örnekleyici hatasını neden olduğundan büyük gösterir?
    1. Hiçbir belirteç açığa çıkarmayan bir sıçrama bir sonraki sıçramanın girdisini değiştirmeden bırakır. Ağı Alıştırma :exref:`ex_discrete-diffusion-time-agnostic`a uyarınca tam ağın yaptığı gibi zamanı yok sayan bir örnekleyici, bu nedenle önce açığa çıkarma kararlarını çekip ağı yalnızca en az bir belirteç açığa çıkaran sıçramalarda değerlendirebilir. Doğrusal çizelge altında $S$ eşit sıçramayla beklenen değerlendirme sayısının $L$ belirteç için $S\, (1 - (1 - 1/S)^L)$ olduğunu gösterin. Bu ifadeyi $S = 32$ ile çift için, $S = 100$ ve $S = 784$ ile ikili görüntüler için ve $L = S = 1024$ için değerlendirin.
    1. :numref:`subsec_diffusion-binary-images` içindeki 784 adımlı örnekler yüz adımlı benek fazlalığının dörtte birini ila üçte birini korur. $S$ eşit sıçramayla bir iç pikselin sıçramasını dört komşusundan en az biriyle $1 - (1 - 1/S)^4$ olasılıkla paylaştığını gösterin ve bunu $S = 4$, $100$ ve $784$ için değerlendirin. Ardından `unet` ağını iki kat fazla güncellemeyle eğitin ve 100 ile 784 sıçramada benekleri yeniden sayın. Hangi sayım düşer ve bu sonuç kalan fazlalığın ağa ait payı hakkında ne söyler?
   :exlabel:`ex_discrete-diffusion-pairs-revealed`

<!--en:33f94ad5-->
1. **İki ters parametrelendirme.** ● :eqref:`eq_diffusion-x0-parameterization` ters modeli sonsalın ağ öngörüsü üzerinden ortalamasını alır. :citet:`Austin.Johnson.Ho.ea.2021` bunun yerine bir $\tilde{p}_{\boldsymbol{\theta}}$ ağ çıktısı için her adayı $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$ ile yeniden ağırlıklandıran

   $$p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \propto \sum_{\hat{\mathbf{x}}_0} q(\mathbf{x}_{t-1}, \mathbf{x}_t \mid \hat{\mathbf{x}}_0)\, \tilde{p}_{\boldsymbol{\theta}}(\hat{\mathbf{x}}_0 \mid \mathbf{x}_t)$$

   tanımını kullanır. Çoğu çekirdek için bu iki biçim farklıdır. Veriden başlatılan ileri sürecin koşullu dağılımlarını $q(\mathbf{x}_0 \mid \mathbf{x}_t)$ ve $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ ile gösterelim.
    1. Tek bir belirteç alın. :eqref:`eq_diffusion-x0-parameterization` içindeki öngörü $q(\mathbf{x}_0 \mid \mathbf{x}_t)$ dağılımına eşitse ters modelin her çekirdek için gerçek ters geçiş olan $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ olduğunu gösterin.
    1. Yutucu çekirdek altında $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$ ağırlığının maskeli bir konumdaki her aday için aynı olduğunu, dolayısıyla iki biçimin uyuştuğunu gösterin.
   :exlabel:`ex_discrete-diffusion-two-forms`

<!--en:cca70f0f-->
1. [code] **Zamandan bağımsız öngörüler.** ● Bu bölüm yutucu çekirdek altında maskeli bir konumdaki en iyi öngörünün $t$ indisine bağlı olmadığını savundu :cite:`Ou.Nie.Xue.ea.2025`.
    1. Bu argümanı kısa bir ispat olarak yazın. Yutucu ileri sürecin hangi özelliğini kullanır? Aynı sonuç birörnek çekirdek için de geçerli midir?
    1. :numref:`sec_transformer` içindeki maskeli dil modeli her belirteci birbirinden bağımsız olarak %15 olasılıkla maskeler. İlk şık uyarınca bu modelin tam öngörüleri, örnekleyicinin söz konusu yoğunluktaki maske örüntülerinde ihtiyaç duyduğu öngörülerdir. $L = 512$ belirteçlik diziler için böyle bir modelin eğitimde gördüğü maskeli kesir aralığını, örneğin %15 değerinin üç standart sapması içindeki aralığı bulun. Doğrusal çizelge altında $S = 512$ eşit aralıklı düzeyle tamamı maskeli diziden başlayan bir çalıştırmanın adımlarının hangi kesri ağa bu aralıkta bir maskeli kesir gösterir?
    1. `MaskedMLP` girdi olarak zamanı alır. Birinci belirtecin maskeli, ikincisinin gözlenmiş olduğu örüntüyü sabitleyin ve $t \in \{1, 16, 31\}$ değerlerinde, yani $t/32$ zaman girdilerinde ikinci belirtecin tüm 32 değeri için `pair_model` öngörülerini hesaplayın. Ardından her ikisi de ikinci belirtecin marjinali üzerinden ortalanmış iki tür Kullback-Leibler ıraksaması hesaplayın: $t = 16$ ve $t = 31$ öngörülerinin $t = 1$ öngörülerinden ıraksaması ile her $t$ noktasındaki öngörülerin `table` tam koşullu dağılımlarından ıraksaması (olasılıkları $10^{-12}$ düzeyinde alttan kıstırın). Bu iki türün büyüklükleri eğitilmiş ağın zaman girdisini nasıl kullandığı hakkında ne söyler?
   :exlabel:`ex_discrete-diffusion-time-agnostic`

<!--en:833e0253-->
1. [code] **Tam bir ağın tabanı.** ● $\bar{\alpha}_0 = 1$ ve $\bar{\alpha}_T = 0$ koşullarını sağlayan bir çizelgenin artışları $\Delta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$ olsun ve nicemlenmiş karışımın iki belirtecini ele alın.
    1. Tam bir ağın gerçek tablo üzerinden ortalaması alınan :eqref:`eq_diffusion-masked-loss` sınırının

       $$H(X^1, X^2) + I(X^1; X^2) \sum_{t=1}^{T} \Delta_t^2.$$

       olduğunu gösterin. Üç maske örüntüsü ve olasılıklarıyla $t$. adımın terimini yazın; $(1 - \bar{\alpha}_t)^2$ terimlerinin teleskopik toplamı $t$ üzerindeki toplamı hesaplar. Doğrusal çizelgenin $H(X^1, X^2) + I(X^1; X^2)/T$ verdiğini kontrol edin.
    1. $\bar{\alpha}_t = 1 - (t/T)^2$ çizelgesi için toplamı kapalı biçimde ve $T = 32$ değerinde hesaplayın; elde edilen tabanı doğrusal çizelgeninkiyle karşılaştırın. $T \to \infty$ iken çizelge seçimi neden önemini yitirir?
    1. `MaskedMLP` çağrı imzasına sahip olup `table` üzerinden hesaplanan tam koşullu dağılımların ve her iki belirtecin maskeli olduğu yerde marjinallerin logaritmalarını döndüren bir fonksiyon yazın (olasılıkları $10^{-12}$ düzeyinde alttan kıstırın). İki çizelgenin her birini `alpha_bar` olarak vererek bu fonksiyonu `exact_bound` içine iletin.
    1. `pair_model` için kullanılan ayarlarla ikinci şıktaki çizelge altında `masked_loss` ile `MaskedMLP` ağını eğitin ve tam sınırını kendi tabanıyla ve `pair_model` tam sınırıyla karşılaştırın.
   :exlabel:`ex_discrete-diffusion-revealed-together`

<!--en:9baa5984-->
1. **Sıradan bağımsız sınır.** ● Bir ağın Alıştırma :exref:`ex_discrete-diffusion-time-agnostic`a uyarınca tam ağın yaptığı gibi zamanı yok saydığını varsayın ve yalnızca $U$ kümesindeki konumlar maskesiz olduğunda $i$ konumundaki kaybı için $\ell(i, U) = -\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_0^U)$ yazın. :numref:`subsec_diffusion-masked-ce` içindeki sınırın $u$ maskeleme olasılığı üzerinden bir integral olarak yazılan sürekli zaman limiti, bu durumda $i \notin U$ üzerinden $\ell(i, U)$ kayıplarının ağırlıklı bir toplamıdır. :citet:`Hoogeboom.Gritsenko.Bastings.ea.2022` ve :citet:`Ou.Nie.Xue.ea.2025`, bunun sıradan bağımsız bir otoregresif modelin beklenen negatif log-olabilirliğine eşit olduğunu gösterir :cite:`Uria.Murray.Larochelle.2014`:

   $$\mathbb{E}_{\sigma} \Big[ \sum_{k=1}^{L} -\log p_{\boldsymbol{\theta}}\big(\mathbf{x}_0^{\sigma(k)} \mid \mathbf{x}_0^{\sigma(1)}, \ldots, \mathbf{x}_0^{\sigma(k-1)}\big) \Big],$$

   Burada $\sigma$, $L$ konumun birörnek rastgele bir permütasyonudur.
    1. $|U| = L - m$ olduğunda integraldeki $\ell(i, U)$ ağırlığını bulun. $\int_0^1 u^{m-1} (1 - u)^{L-m}\, du = (m-1)!\, (L-m)! / L!$ Beta integrali bunu hesaplar.
    1. Rastgele bir sıranın önce $U$ konumlarını ve hemen ardından $i$ konumunu açığa çıkarma olasılığını bulun ve iki ifadenin uyuştuğu sonucuna varın.
    1. Tam bir ağ için her sıra aynı değeri verir. Bu hangi değerdir? $T \to \infty$ iken Alıştırma :exref:`ex_discrete-diffusion-revealed-together`a ile karşılaştırın.
    1. Bu ifadenin aynı zamanda birörnek rastgele bir sıra çekip ardından belirteçleri o sırayla örnekleyen modelin negatif log-olabilirliğini de üstten sınırladığını göstermek için Jensen eşitsizliğini kullanın.
   :exlabel:`ex_discrete-diffusion-order-agnostic`

<!--en:330b9b57-->
1. [extended] **Maskeli bir difüzyon dil modeli.** ●● :citet:`Prabhudesai.Wu.Zadeh.ea.2025`, maskeli difüzyon modellerinin tekrarlanan veriyi otoregresif modellerden daha iyi değerlendirdiğini bildirir. Bu problem veriyi bilerek tekrarlar. 100 000 eğitim penceresi *The Time Machine* metninin ilk 100 000 konumundan başlayan :numref:`sec_text-sequence` içindeki karakter düzeyli `d2l.TimeMachine(batch_size=64, num_steps=128, tokenization='char', num_train=100000, num_val=3000)` pencerelerini kullanın; 128 karakterlik 64 pencereden oluşan mini yığınlar üzerinde 2000 güncelleme böylece bu konumların üzerinden yaklaşık 160 kez geçer.
    1. :numref:`sec_gpt` içindeki `GPT` modelini kendi tarifi olan `LMOptimizer` ile bu pencereler üzerinde 2000 güncelleme boyunca eğitin ve her 200 güncellemede eğitim ile doğrulama kayıplarını kaydedin. Doğrulama kaybı hangi güncellemede minimumuna ulaşır ve bundan sonra iki kayıp nasıl davranır?
    1. Gürültü gidericiyi sonuncusu maske olmak üzere `vocab_size + 1` belirteçli bir `d2l.GPT` alt sınıfı olarak ve bu bölümün argümanının izin verdiği gibi zamanı kabul edip yok sayan bir ileri geçişle kurun. (İpucu: nedensel maskeyi kaldırmak için iç içe `CausalAttention` sınıfını geçersiz kılın ve çerçevenin birleşik dikkat fonksiyonunu maskesiz çağırın.) Modeli `masked_loss` ve $T = 128$ adımlı doğrusal `alpha_bar` ile 2000 güncelleme boyunca eğitin.
    1. Her 200 güncellemede pencere başına birkaç maskeyle doğrulama pencereleri üzerinde karakter başına bit cinsinden sınırını tahmin edin. Bunu karakter başına bit cinsinden `GPT` doğrulama kaybının yanına çizin. Her eğrinin en iyi değerini ve buna ulaşılan güncellemeyi karşılaştırın. `GPT` aşırı uyum sağlamaya başlamadan önceki her güncellemede gürültü giderici sınırının `GPT` kaybının oldukça üzerinde kalmasını bekleyin: bu fark bir yazılım hatası değil ölçekleme çalışmalarının ölçtüğü maliyettir.
    1. 2000. güncellemede sınırı hâlâ düşüyorsa gürültü gidericiyi 8000 güncellemeye kadar eğitmeye devam edin. Hangi model daha geç aşırı uyum sağlamaya başlar? Rastgele maskelenmiş pencereler üzerinde eğitim yapmak gürültü gidericinin defalarca gördüğü bir pencereden ezberleyebileceği şeyi nasıl değiştirir?
    1. $S \in \{128, 32, 8\}$ adımla pencereler örnekleyin ve bunları `GPT` örnekleriyle karşılaştırın. Az adımlı örnekler nerede başarısız olur? Bu başarısızlıkları Alıştırma :exref:`ex_discrete-diffusion-pairs-revealed`c ile ilişkilendirin.
   :exlabel:`ex_discrete-diffusion-language-model`

<!--en:f3582890-->
[Tartışmalar](https://d2l.discourse.group/t/36825)

<!--en:c85731cf-->
Ayrık ve maskeli difüzyon modelleri<br>**Q_t geçiş matrisleri · yutucu ve maskeleyici çekirdek · ağırlıklı çapraz entropi ELBO · paralel maske kaldırma ve bağımsızlık hatası · BERT ve GPT karşılaştırması**

<!--en:53c2d012-->
::: {.slide title="Ayrık Belirteçler Neden Gauss Olmayan Bir Bozulmaya İhtiyaç Duyar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:ea924ed9-->
- **Sürekli vektör toplaması yoktur:** `412` numaralı belirteç indisine (*"kedi"*) $0.3\,\boldsymbol\epsilon$ eklemek anlamsızdır; kategorik kimliklerin Öklid metrik yapısı yoktur.

<!--en:43a97739-->
- **GPT modelinin ardışık darboğazı:** $L = 1{,}024$ belirtecin otoregresif kod çözümü, her biri tek bir yeni belirteç üzerinde önbellekli bir geçiş olan $1{,}024$ ardışık çağrı gerektirir.

<!--en:eacbfd40-->
- **Ayrık difüzyon (Austin vd., 2021; Sahoo vd., 2024):** Bir Markov zinciri aracılığıyla belirteçleri $[\textrm{M}]$ maskelerine bozar ve belirteçlerin maskesini paralel olarak kaldırmak üzere iki yönlü bir gürültü giderici eğitir.

<!--en:22bea60c-->
::: {.slide title="Geçiş Matrisleriyle Ayrık İleri Zincirler"}

<!--en:cb4c730e-->
[Sonlu Bir Sözcük Dağarcığı Üzerinde Markov Zincirleri]{.kicker}

<!--en:f7f2f967-->
- **Satır-stokastik geçişler:** One-hot satır vektörü $\mathbf{x} \in \{0, 1\}^K$ için $[\mathbf{Q}_t]_{ij} = P(i \to j)$ her konumu bağımsız olarak bozar.

<!--en:434d3343-->
- **Tam Bayes sonsalı:** $(\mathbf{x}_0, \mathbf{x}_t)$ verildiğinde öncül dağılımı, geri ve ileri olasılıkların eleman bazlı çarpımıdır ($\odot$):
  $$q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = \mathrm{Cat}\!\left(\frac{\mathbf{x}_t\mathbf{Q}_t^\top \odot \mathbf{x}_0\bar{\mathbf{Q}}_{t-1}}{\mathbf{x}_0\bar{\mathbf{Q}}_t\mathbf{x}_t^\top}\right)$$

<!--en:96d89b4e-->
::: {.slide title="Çözümlü Örnek: İki Adımlı İkili Ters Dönme Sonsalı"}

<!--en:174040a0-->
[Ayrık İleri Sonsalın Elle Hesaplanması]{.kicker}

<!--en:cd136347-->
- **Simetrik $10\%$ ikili ters dönme ($\mathbf{Q}_1 = \mathbf{Q}_2$):** $\mathbf{x}_0 = (1, 0)$ durumundan başlayıp iki adım sonra $\mathbf{x}_2 = (0, 1)$ gözlemek tam olarak bir ters dönmenin gerçekleştiği anlamına gelir.

<!--en:9e8d65bd-->
- **İleri önsel $\odot$ geri olabilirlik:** $\mathbf{x}_0\bar{\mathbf{Q}}_1 = (0.9, 0.1)$ ve $\mathbf{x}_2\mathbf{Q}_2^\top = (0.1, 0.9)$ vektörleri $0.18$ marjinal kanıtıyla eleman bazında çarpılarak $(0.09, 0.09)$ verir.

<!--en:206ab350-->
- **Normalleştirilmiş $(0.50, 0.50)$ sonsalı:** Tek ters dönmenin 1. adımda ($\mathbf{x}_1 = 1$) veya 2. adımda ($\mathbf{x}_1 = 0$) gerçekleşmiş olma olasılığı eşittir.

<!--en:71994719-->
::: {.slide title="Yutucu Maskeleme Çekirdeği"}

<!--en:f4ef5b82-->
[Belirteç Silme Olarak Gürültü]{.kicker}

<!--en:aea72c22-->
Metin ve ayrık görüntü kodları üzerinde **yutucu çekirdek** (Austin vd., 2021), sözcük dağarcığını bir $[\textrm{M}]$ maske belirteciyle ($K$ indisi) genişletir. $t$. adımda maskelenmemiş her belirteç birbirinden bağımsız olarak $\beta_t$ olasılıkla $[\textrm{M}]$ ile değiştirilirken maskeli belirteçler sonsuza dek maskeli kalır:

<!--en:7fe8f4fe-->
- **Eşgüçlü izdüşüm çökmesi:** $\mathbf{P} = \mathbf{1}\mathbf{e}_{\textrm{M}}^\top$ matrisi $\mathbf{P}^2 = \mathbf{P}$ eşitliğini sağladığından $t$ adımlık $\bar{\mathbf{Q}}_t$ çarpımı $\bar\alpha_t = \prod_{s=1}^t (1 - \beta_s)$ sağ kalma olasılığıyla analitik olarak sadeleşir:
  $$\bar{\mathbf{Q}}_t = \bar\alpha_t\,\mathbf{I} + (1 - \bar\alpha_t)\,\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$$

<!--en:d387f2db-->
- **Saf maskeli uç durum ($\bar\alpha_T = 0$):** $t = T$ adımında her belirteç $1$ olasılıkla $[\textrm{M}]$ olur.

<!--en:66e82968-->
::: {.slide title="Yutucu Zincirin İki Noktalı Sonsalı"}

<!--en:f42bf360-->
[Görünür Belirteçler Ters Süreçte Neden Hiç Değişmez?]{.kicker}

<!--en:e89b2c21-->
- **$\mathbf{x}_t^i \neq [\textrm{M}]$ ise (görünür durum):** Hiç bozulmamıştır; dolayısıyla $1$ olasılıkla $\mathbf{x}_{t-1}^i = \mathbf{x}_t^i$ olur (açığa çıkarılan belirteçler hiçbir zaman değiştirilmez).

<!--en:e263eff7-->
- **$\mathbf{x}_t^i = [\textrm{M}]$ ise (maskeliyse, yani maskeli konumda):** Yalnızca iki öncül vardır; $1 - w_t$ olasılıkla $[\textrm{M}]$ olarak kalmak veya $w_t$ olasılıkla $\mathbf{x}_{t-1}^i \sim p_{\boldsymbol\theta}(\cdot \mid \mathbf{x}_t)$ çekerek maskeyi kaldırmak.

<!--en:a89f84ff-->
::: {.slide title="Maskeli Difüzyon ELBO Sınırı Ağırlıklı Çapraz Entropidir"}

<!--en:faec8a59-->
[Varyasyonel Sınırın Sadeleştirilmesi (Sahoo vd., 2024; Shi vd., 2024)]{.kicker}

<!--en:d966aef1-->
- **$D_{\textrm{KL}}$ içinde tam sadeleşme:** Maskelenmemiş ıraksamalar sıfırlanırken ($0$), $(1-w_t)\log\frac{1-w_t}{1-w_t} = 0$ eşitliği maskeli konumlarda yalnızca $-w_t\log p_{\boldsymbol\theta}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ terimini bırakır.

<!--en:8c567823-->
- **Doğrusal çizelge ($\bar\alpha_t = 1 - t/T$):** Belirteçlerin $t/T$ kesri $w_t = 1/t$ ağırlığıyla maskelenir ve her adımda sabit $L/T$ beklenen ağırlıklı maske sayısı verir.

<!--en:0d053d2c-->
::: {.slide title="Çizelge Değişmezliği ve Zamandan Bağımsız En İyilik"}

<!--en:b4f5a2ac-->
[Sürekli Zamanlı CTMC Limiti (T → ∞)]{.kicker}

<!--en:2344b8b3-->
- **Çizelge değişmezliği:** Değişkeni $u(\tau) = 1 - \bar\alpha(\tau) \in [0, 1]$ maskeleme oranına dönüştürmek $\bar\alpha(\tau)$ çizelgesini tamamen ortadan kaldırır.

<!--en:917a2d17-->
- **Zamandan bağımsız en iyilik (Ou vd., 2025):** $\mathbf{x}_t$ hangi konumların maskeli olduğunu bir kez gösterdiğinde $t$ adım indisi $\mathbf{x}_0$ hakkında sıfır ek bilgi taşır; dolayısıyla $p^\star(\mathbf{x}_0^i \mid \mathbf{x}_t)$ dağılımının $t$ indisine ihtiyacı yoktur.

<!--en:3b26966a-->
::: {.slide title="Maskeli Difüzyon Kaybının ve Örnekleyicisinin Gerçekleştirimi"}

<!--en:a894be85-->
[Vektörleştirilmiş Çapraz Entropi ve Sıçramalı Maske Kaldırma]{.kicker}

<!--en:701ab880-->
Yutucu çekirdeklerin bileşkesi yine yutucu bir çekirdek verdiğinden `unmask`, her maskeli belirteci $(\bar\alpha_s - \bar\alpha_t)/(1 - \bar\alpha_t)$ olasılıkla açığa çıkararak herhangi bir kaba $T = t_0 > t_1 > \cdots > t_S = 0$ ızgarası üzerinde $S$ değerlendirmede sıçrayabilir:

<!--en:f3044103-->
- **Teleskopik açığa çıkma olasılıkları:** $S$ sıçrama boyunca her $i$ konumu, diğer tüm konumlardan bağımsız olarak $k$. sıçramada $\Delta_k = \bar\alpha_{t_{k+1}} - \bar\alpha_{t_k}$ olasılıkla (eşit aralıklı doğrusal bir ızgarada $1/S$) açığa çıkarılır.

<!--en:58d1967e-->
::: {.slide title="İki Belirteç Üzerinde Paralel Bağımsızlık Hatası"}

<!--en:2a91c572-->
[Nicemlenmiş 32×32 Karışım Üzerinde Analitik Türetme]{.kicker}

<!--en:15cd2517-->
- **Ardışık açığa çıkma ($1 - 1/S$ olasılık):** $X^1$ ve $X^2$ farklı sıçramalarda (önce marjinal sonra koşullu olarak) açığa çıkarak $p$ dağılımından tam bir örnek çeker.

<!--en:16d3d4b0-->
- **Eşzamanlı çakışma ($S \cdot (1/S)^2 = 1/S$ olasılık):** Her ikisi de $([\textrm{M}], [\textrm{M}])$ durumundan aynı sıçramada açığa çıkar; $p^1 \otimes p^2$ çarpımından bağımsız çekiliş yaparak hayalet modlar oluşturur.

<!--en:373870c1-->
::: {.slide title="Marjinallerin Çarpımındaki Hayalet Modlar"}

<!--en:924b514e-->
[0.314 / S Toplam Değişim Yasasının Doğrulanması]{.kicker}

<!--en:e147bd47-->
Üç Gauss modumuzdan ikisi aynı düşey ortalamayı ($y = -1.5$) paylaştığından $p^1$ marjinalinin $3$ tepesi varken $p^2$ marjinalinin $2$ tepesi vardır; bu nedenle bağımsız $p^1 \otimes p^2$ çarpımı **$3 \times 2 = 6$ öbek** ($3$ gerçek mod + kütlenin $0.32$ kadarını taşıyan $3$ hayalet mod) oluşturur:

<!--en:e459aa63-->
::: {.slide title="Rastgele Sıra ve Güvene Göre Sıralı Yeniden Maskeleme"}

<!--en:e35b5032-->
[MaskGIT / LLaDA Güven Sıralaması Neden Modları Arar?]{.kicker}

<!--en:7d38edcc-->
Uygulamada MaskGIT (Chang vd., 2022) ve LLaDA (Nie vd., 2025) tüm maskeli konumlarda aday belirteçler çeker, **en güvenli çekilişi tutar** (öngörülen en yüksek marjinal olasılık) ve geri kalanını yeniden maskeler. Bunu tam 2 belirteçli tablomuz üzerinde sınamak gizli bir yanlılığı açığa çıkarır:

<!--en:5949ac13-->
- **Sabit sıra (adım başına 1 belirteç):** Sıfır bağımsızlık hatası ($\mathrm{TV} = 0.000$); tam $4.840$ nat entropiyi ve $[0.500, 0.300, 0.200]$ mod ağırlıklarını geri kazanır.

<!--en:92531e14-->
- **Güvene dayalı yeniden maskeleme ($\mathrm{TV} = 0.179$, $0.157$ düzeyindeki 2 rastgele sıçramadan daha kötü):** En hafif moddan ($\pi_3 = 0.20$) gelen çekilişler daha düşük marjinal olasılığa sahip olduğundan güven yarışını kaybedip üzerine yazılır; bu da 3. modun ağırlığını **$0.200$ değerinden $0.072$ değerine** çökertir ve entropiyi $4.41$ nata düşürür.

<!--en:bd6f9a4b-->
::: {.slide title="Çarpanlarına Ayrılmış Her Gürültü Gidericinin ELBO Tabanı"}

<!--en:15da59d1-->
[Sonlu T Ayrık ELBO Neden Gerçek Entropiyi I / T Kadar Aşar?]{.kicker}

<!--en:60809271-->
Nicemlenmiş karışım çiftleri üzerinde `MaskedMLP` ($K = 32, T = 32$) ağı $6{,}000$ güncelleme boyunca eğitilir ve tüm $T = 32$ adım ile maske örüntüleri üzerinden toplanan tam ayrık ELBO değeri hesaplanır:

<!--en:08ed2835-->
- **$H(X^1, X^2) + I(X^1; X^2)/T$ tabanının analitik türetilmesi:**
  * $X^1$ ve $X^2$ farklı adımlarda açığa çıkarıldığında ($1 - 1/T$ olasılık), beklenen çapraz entropileri $H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$ olur.
  * Her ikisi aynı adımda açığa çıkarıldığında ($1/T$ olasılık), $([\textrm{M}], [\textrm{M}])$ durumundan bağımsız olarak öngörülmeleri $H(X^1) + H(X^2) = H(X^1, X^2) + I(X^1; X^2)$ maliyet yaratır.
  * Dolayısıyla çarpanlarına ayrılmış hiçbir ters ağ $H + I/T = 4.840 + 0.479/32 = \mathbf{4.855\text{ nats}}$ değerinin altına inemez (eğitilmiş MLP ağımız kuramsal tabanın $0.001$ nat yakınında, **$4.856\text{ nats}$** değerine ulaşır).

<!--en:677a48fe-->
::: {.slide title="Adım Bütçeleri Boyunca Eğitilmiş ve Tam Maske Kaldırma"}

<!--en:8ed4ec7d-->
[Paralel Bağımsızlık Hatasının Ağ Hatasından Ayrılması]{.kicker}

<!--en:d34b9134-->
$S \in \{32, 8, 2, 1\}$ adımları boyunca eğitilmiş `pair_model` ağımız ile tam tablo referansı için `unmask` tam çıktı dağılımını toplamak, $1/S$ paralel hatasını ağın yaklaşıklama hatasından ayırır:

<!--en:235d36ff-->
- **1 adım ($\mathrm{TV} = 0.315$):** Tamamen paralel bağımsızlık hatası ($0.314$) baskındır; saçılım grafiği mod sütunları ile satırlarının kesiştiği **üç hayalet modu** gözle görülür biçimde doldurur.

<!--en:cc067256-->
- **32 adım ($\mathrm{TV} = 0.020$):** Paralel hata $32\times$ düşerek $0.010$ olur ve geriye ağın sabit $\approx 0.010$ yaklaşıklama hatasını bırakır.

<!--en:9b06ac2f-->
::: {.slide title="784 Belirteçli İkili Fashion-MNIST Giysilerine Ölçekleme"}

<!--en:f0e47f31-->
[Piksel Başına Bit Sınırı ve 100 Adımlı Maske Kaldırma]{.kicker}

<!--en:c3601525-->
Fashion-MNIST görüntülerini $[\textrm{M}] = 2$ maske belirteciyle $\{0, 1\}$ ikili piksellerine eşiklemek her görüntüyü $L = 784$ belirtece dönüştürür. 3 girdi kanallı ve 2 çıktı kanallı bir `MaskedUNet` ($T = 100$) ağı $6{,}000$ güncelleme boyunca eğitilir:

<!--en:cb636943-->
- **Bağımsız piksellere göre $4\times$ sıkıştırma:** Bağımsız piksel marjinallerinin $0.702\text{ bits/pixel}$ ($\approx 550$ bit) değerine karşılık varyasyonel sınır **$\approx 0.170\text{ bits/pixel}$** (giysi görüntüsü başına $\approx 133$ bit) düzeyine ulaşır.

<!--en:e84840d5-->
- **100 adımlı üretim (sıçrama başına maskesi kaldırılan $\approx 8$ piksel):** Tutarlı ikili giysi silüetleri üretir.

<!--en:cf3d13f3-->
::: {.slide title="Görüntülerde Paralel Maske Kaldırma Başarısızlığının Tanısı"}

<!--en:d54de35c-->
[4 Sıçrama Giysileri Neden Beneklere Parçalar?]{.kicker}

<!--en:683a6c2f-->
$L = 784$ ikili pikselin maskesini $S = 4$ sıçramada (sıçrama başına $\approx 196$) kaldırmak ile $S = 100$ veya $784$ sıçramada (sıçrama başına $\approx 1$) kaldırmanın karşılaştırılması:

<!--en:91d6d9fa-->
- **4 adım (gerçek veriden $9\times$ daha fazla benek):** 1. sıçramada $\approx 196$ piksel tamamı maskeli marjinalden bağımsız olarak çekilir ve sonraki sıçramaların silemediği ilişkisiz tuz-biber gürültüsü oluşturur.

<!--en:02fa7647-->
- **100 ve 784 adım karşılaştırması (beneklerde $10\,\mathrm{SE}$ düşüş):** *Bire bir aynı eğitilmiş U-Net* kullanılarak $100$ adımdan $784$ adıma inceltme yapmak fazladan beneklerin $70\%$ kadarını ortadan kaldırır; bu da 100 adımdaki kusurların paralel bağımsızlık hatası olduğunu kanıtlar.

<!--en:a725fb6c-->
::: {.slide title="GPT, Sıradan Bağımsız Otoregresyon ve BERT Modellerinin Birleştirilmesi"}

<!--en:94a88708-->
[Maskeli Difüzyonun Özel Durumları Olarak Dizi Modelleri]{.kicker}

<!--en:c7de0916-->
- **Otoregresif (GPT) ve sıradan bağımsız otoregresyon:** Ya nedensel bir soldan sağa önek boyunca ya da $1/u$ ağırlığıyla $u \sim U(0, 1)$ üzerinde eğitilen rastgele bir $\sigma$ permütasyonu boyunca çağrı başına $1$ belirtecin maskesini kaldırır (toplam $L$ çağrı, $\mathrm{TV} = 0$).

<!--en:432211d9-->
- **Maskeli difüzyon dil modeli (MDLM / LLaDA):** $1/u$ ağırlığıyla $u \sim U(0, 1)$ üzerinde eğitilir, ancak çağrı başına $\approx L/S$ belirteci paralel olarak açığa çıkarır; $\propto 1/S$ bağımsızlık hatasını $L/S\times$ daha az ardışık çağrıyla takas eder (her çağrı KV önbelleği olmadan tüm $L$ konum üzerinde tam bir geçiştir).

<!--en:b2116ba3-->
- **Maskeli dil modeli (BERT):** Tek bir sabit $u = 0.15$ maskeleme dilimi kullanır; $u = 1.0$ tamamı maskeli başlangıçtan üretim yapamaz.

<!--en:0510fd7c-->
::: {.slide title="§{num:chap_diffusion} İçin Geriye Bakış: Güçlü Yönler ve Açık Ufuklar"}

<!--en:8fe36042-->
[Tasarım Uzayı Boyunca Difüzyon ve Akış Modellerinin Karşılaştırılması]{.kicker}

<!--en:ca65da3f-->
Dokuz alt bölümün tamamında her sürekli ve ayrık üreticiyi tek bir ilke yönlendirdi: **tüm bozulma düzeyleri boyunca temiz nokta üzerine regresyon yapın, ardından saf gürültüden veya maskeden geriye doğru integral alın**:

<!--en:75b92111-->
| Üretici yetenek | Difüzyon / akış eşleştirme bunu nasıl başarır? | Doğal mühendislik ödünleşimi ve açık ufuk |

<!--en:116280d5-->
| **Kararlı tek ağ eğitimi** | $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \mathbf{u}_t$ veya $\log p(\mathbf{x}_0^i \mid \mathbf{x}_t)$ üzerine en küçük kareler regresyonu | GAN minimaks kararsızlığını ortadan kaldırır ancak çıkarımda çok adımlı integrasyon gerektirir |

<!--en:3bf226d6-->
| **Tam olabilirlikler ve mod kapsaması** | Sürekli ELBO ($w(\lambda) \equiv 1$) ve ODE değişken değiştirme | En iyi olabilirlik ağırlıklandırması ($w \equiv 1$), en iyi algısal örnek ağırlıklandırmasından ($e^{-\lambda/2}$) farklıdır |

<!--en:1e557e9c-->
| **Hızlı $20$–$50$ adımlı ODE örneklemesi** | Belirlenimci DDIM, ikinci mertebeden Heun ve çok adımlı çözücüler | İkincil akış haritası damıtması olmadan 1 adımlı üreticilerden hâlâ $20$–$50\times$ daha yavaştır |

<!--en:4cacbd64-->
| **Yüksek çözünürlüğe ölçekleme ($512^2+$)** | Gizil difüzyon (VAE) + `adaLN-Zero` difüzyon Transformer'ları | Otokodlayıcı modellenebilirliğinin örnek FD puanını sınırladığı iki aşamalı bir boru hattı ekler |

<!--en:ee3a1a0a-->
| **Paralel ayrık belirteç üretimi** | Yutucu maskeli difüzyon ($w_t = (\bar\alpha_{t-1}-\bar\alpha_t)/(1-\bar\alpha_t)$) | Eşzamanlı açığa çıkarmalar $\propto 1/S$ bağımsızlık hatası doğurur ve kesinleşen belirteçleri geri alamaz |

<!--en:a9b7773e-->
::: {.slide title="Kavram Kontrolü: Yutucu Sonsallar ve Paralel Hata"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:7b309179-->
Ayrık ve maskeli difüzyon mekaniği üzerindeki hakimiyetinizi sınayın:

<!--en:09b9ac8e-->
1. **Yutucu ve birörnek çekirdek görünürlüğü:** Birörnek $\mathbf{Q}_t = (1 - \beta_t)\mathbf{I} + (\beta_t/K)\mathbf{1}\mathbf{1}^\top$ bozulma çekirdeği altında her belirteç değeri maskelenmemiş konumlarda bile pozitif sonsal olasılığa sahiptir. Bir ağın birörnek çekirdek altında görünür her belirteçte yanıtlaması gereken ama yutucu çekirdek altında hiçbir zaman yanıtlamak zorunda olmadığı soru nedir?

<!--en:8bd11106-->
2. **Doğrusal çizelge ELBO ağırlıkları:** $T = 32$ adımlı $\bar\alpha_t = 1 - t/T$ doğrusal çizelgesi altında bir belirteç çifti ($L = 2$) için $w_1$ ve $w_{32}$ adım ağırlıkları nedir ve herhangi bir $t$ adımında maskeli belirteçlerin beklenen ağırlıklı sayısı kaçtır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:2c954566-->
1. Birörnek çekirdek altında ağ **görünür her belirtecin gerçek temiz veri mi yoksa gürültüyle rastgele yeniden örneklenmiş bir değer mi olduğunu** çıkarsamalıdır; yutucu çekirdek altında ise görünür her belirtecin ($\neq [\textrm{M}]$) $100\%$ temiz olduğu güvence altındadır.

<!--en:af7e3e43-->
2. $w_t = 1/t$ olduğundan **$w_1 = 1$** ve **$w_{32} = 1/32$** bulunur. $t$. adımda maskeli belirteçlerin beklenen sayısı $L(t/T) = 2t/32$ olduğundan beklenen ağırlıklı sayı her $t$ adımında $(2t/32) \cdot (1/t) = \mathbf{1/16 = L/T}$ olur.

<!--en:215bece6-->
::: {.slide title="Kavram Kontrolü: Yutucu Sonsallar ve Paralel Hata (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:1a1cd0da-->
3. **Paralel hatayı ağ hatasından ayırma:** Nicemlenmiş karışım çiftimiz üzerinde tam referans örnekleyicinin toplam değişim hatası $0.314 / S$ iken eğitilmiş `pair_model` ağımız $S = 32$ adımda $\mathrm{TV} = 0.020$ hatasına sahiptir. Örnekleyici bütçesini $S = 1{,}024$ adıma çıkarmak eğitilmiş ağın TV hatasını $0.005$ altına indirir mi?

<!--en:23db34b8-->
**Yanıt:**

<!--en:0e8da30b-->
3. **Hayır:** $S = 32$ düzeyinde paralel bağımsızlık hatası $0.314/32 \approx 0.010$ ve eğitilmiş ağın kendi koşullu yaklaşıklama hatası $\approx 0.010$ değerindedir. $S = 1{,}024$ almak $0.314/S$ terimini ortadan kaldırır ama $\approx 0.010$ büyüklüğündeki ağ hatası adım sayısından bağımsız olarak sabit kalır.

<!--en:67572005-->
::: {.slide title="Özet: Ayrık ve Maskeli Difüzyon Modelleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:faf9cb35-->
| Kavram / formül | Matematiksel ifade | Temel özellik / ölçekleme | Ayrık difüzyondaki rolü |

<!--en:affff6b7-->
| **Yutucu ileri zincir** | $\bar{\mathbf{Q}}_t = \bar\alpha_t\mathbf{I} + (1 - \bar\alpha_t)\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$ | Belirteç $t$ adım boyunca $\bar\alpha_t = \prod_{s \le t}(1-\beta_s)$ olasılıkla sağ kalır | $\bar\alpha_T = 0$ noktasında her diziyi tamamı maskeli $[\textrm{M}]^L$ durumuna eşler |

<!--en:cd2431a4-->
| **Yutucu adım sonsalı** | $q(\mathbf{x}_{t-1} = \mathbf{x}_0 \mid [\textrm{M}], \mathbf{x}_0) = w_t = \frac{\bar\alpha_{t-1}-\bar\alpha_t}{1-\bar\alpha_t}$ | Maskelenmemiş belirteçler $\mathbf{x}_t$ değerini kopyalar; maskeler $w_t$ olasılıkla geri döner | Tüm KL ıraksamasını maskeli konumlar üzerinde yoğunlaştırır |

<!--en:a767ec5a-->
| **Maskeli difüzyon ELBO** | $\sum_{t=1}^T w_t\,\mathbb{E}_q\!\big[\sum_{i:\mathbf{x}_t^i=[\textrm{M}]} -\log p_{\boldsymbol\theta}(\mathbf{x}_0^i \mid \mathbf{x}_t)\big]$ | Sürekli limit $\int_0^1 \frac{1}{u}\mathbb{E}_u[\ell]\,du$; doğrusal çizelgede $w_t = 1/t$ | Çizelgeden bağımsız sınır; en iyi öngörücü zamandan bağımsızdır |

<!--en:c94ca324-->
| **Çarpanlarına ayrılmış ELBO tabanı** | $H(X^1, X^2) + \frac{1}{T}I(X^1; X^2)$ | Entropi üzerindeki fazlalık $1/T \to 0$ iken sıfırlanır | Eğitilmiş 2 belirteçli MLP kuramsal tabanla $0.001$ nat içinde eşleşir |

<!--en:6dc120df-->
| **Paralel bağımsızlık hatası** | $q_S = (1 - \frac{1}{S})p + \frac{1}{S}p^1 \otimes p^2$ | $\mathrm{TV}(q_S, p) = \mathrm{TV}(p^1 \otimes p^2, p)/S \propto 1/S$ | Eşzamanlı açığa çıkarmalar marjinallerin çarpımından çeker (benekler ve hayalet öbekler) |
