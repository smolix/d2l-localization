<!--en:5e7faec5-->
# Olasılık ve İstatistik

<!--en:45ce2983-->
Makine öğrenmesi bütünüyle belirsizlik altında akıl yürütmeyle ilgilidir: bir hastanın kalp krizi geçirme olasılığını tahmin etmek, bir sensör okumasının olağandışı olup olmadığına karar vermek ya da bir sonraki mini yığında doğruluğun $0.90$ ($230/256$ test görüntüsü) değerinden $0.87$ değerine düşmesinin gerçek bir değişimi mi yoksa rastgele örnekleme dalgalanmasını mı yansıttığını ayırt etmek.

<!--en:67be9aaf-->
Olasılık kuramının en berrak düşünce deneyi hâlâ yazı-tura atışıdır: bir madeni para $100$ atışta $56$ kez tura gelirse yanlı olduğundan kuşkulanmalı mıyız? Adil bir para bile nadiren tam $50$ kez tura gelir; bu nedenle $6$ turalık bir sapmanın şansın olağan olarak ürettiğinden daha büyük olup olmadığını sormalıyız. *Olasılık*, bilinen bir modelden (adil bir para) sonuçların olabilirliğine doğru ileriye dönük akıl yürütürken, *istatistik* gözlemlenen veriden ($100$ atışta $56$ tura) altta yatan sürecin özelliklerini çıkarmak üzere geriye dönük akıl yürütür.

<!--en:64f8ff51-->
Bu bölümde örnekleme dalgalanmalarının nasıl geliştiğini görmek için yazı-tura benzetimleri yapıyor, örneklem uzaylarını, olayları, rastgele değişkenleri, bileşik dağılımları ve bağımsızlığı tanıtıyor ve madeni para sorusunu çözüme kavuşturmak üzere beklenti ile varyans üzerinden $\sigma/\sqrt{n}$ *standart hatasını* türetiyoruz. Ardından iki aşamalı bir tıbbi tanı testi üzerinde koşullu olasılığı ve Bayes teoremini geliştiriyoruz.

<!--en:21d45b56-->
## Örnekleme

<!--en:116bea33-->
### Yazı-Tura Benzetimi

<!--en:2b66d2b6-->
*Adil* bir para için tura ile yazı arasındaki simetri $P(\textrm{heads}) = 0.5$ olmasını gerektirir. Rastgele bir süreçten gerçekleşmeler çekmeye *örnekleme* adı verilir: aşağıda önce $[0, 1)$ aralığından yapılan birörnek çekilişlerin $0.5$ değerini aşıp aşmadığını sınayarak, ardından $n = 100$ ve $(0.5, 0.5)$ olasılıklarıyla çerçevemizin *multinom* örnekleyicisini kullanarak $100$ atışın benzetimini yapıyoruz:

<!--en:633c48bd-->
JAX içinde her çalışmanın yeni sayımlar üretmesi için `random` ile tohumlanan açık bir PRNG anahtarını bölüyoruz.

<!--en:8885d18f-->
### Sıklıklar ve Olasılıklar

<!--en:ecd75a0b-->
Gözlemlenen sayımları $n$ sayısına bölmek, gerçek $p = P(\textrm{heads}) = 0.5$ olasılığının bir *tahmin edicisi* olan deneysel $\hat{p}$ *sıklığını* verir. 100 atışlık deneyi aynı anda beş kez tekrarlamak, $0.5$ çevresinde gözle görülür biçimde dalgalanan deneysel sıklıklardan oluşan $5 \times 2$ boyutlu bir matris üretir:

<!--en:433a88e9-->
Örneklem büyüklüğünü yüz kat artırıp $n = 10{,}000$ atışa çıkarmak tipik örnekleme hatasını $\sqrt{100} = 10$ kat küçülterek deneysel tura ve yazı sıklıklarını $(0.5, 0.5)$ değerine çok daha fazla yaklaştırır:

<!--en:6d42a65e-->
`cumsum` aracılığıyla $1$ ile $10{,}000$ arasındaki her atıştan sonra kümülatif sıklığı izlemek, $n \to \infty$ iken $\hat{p} \to p$ yakınsamasını güvence altına alan *büyük sayılar yasasını* (:numref:`sec_mdl-statistics`) gözler önüne serer:

<!--en:bcf814a9-->
$\hat{p}$ değerinin *ne kadar hızlı* durulduğunu (ve $56/100$ sonucunun kuşkulu olup olmadığını) bilmek için şimdi rastgele değişkenleri ve yayılımlarını biçimselleştiriyoruz.

<!--en:60a76152-->
## Olaylar ve Rastgele Değişkenler

<!--en:22e6763c-->
### Örneklem Uzayları ve Olaylar

<!--en:9ebdac3a-->
Rastgele bir deneyin olası tüm sonuçlarının kümesi onun $\mathcal{S}$ *örneklem uzayıdır* (tek bir zar atışı için $\mathcal{S} = \{1, 2, 3, 4, 5, 6\}$). Bir *olay*, herhangi bir $\mathcal{A} \subseteq \mathcal{S}$ alt kümesidir ("çift sayı gelmesi" için $\mathcal{A} = \{2, 4, 6\}$ veya "en az $5$ gelmesi" için $\mathcal{B} = \{5, 6\}$ gibi). Bir $P$ *olasılık* fonksiyonu, üç Kolmogorov aksiyomuna :cite:`Kolmogorov.1933` uymak koşuluyla her $\mathcal{A} \subseteq \mathcal{S}$ olayına bir gerçel sayı atar:

<!--en:e0616503-->
* **Negatif olmama:** $P(\mathcal{A}) \geq 0$;

<!--en:f7cdeb8b-->
* **Normalleştirme:** $P(\mathcal{S}) = 1$;

<!--en:44515ed4-->
* **Sayılabilir toplanabilirlik:** karşılıklı ayrık $\mathcal{A}_1, \mathcal{A}_2, \ldots$ olayları için ($i \neq j$ iken $\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$), $P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$.

<!--en:49a04015-->
Bu aksiyomlardan $P(\mathcal{A}') = 1 - P(\mathcal{A})$ tümleyen kuralı, $P(\emptyset) = 0$ eşitliği ve içerme-dışlama formülü çıkar (:numref:`fig_prob_venn`):

<!--en:11562f8e-->
![Bir $\mathcal{S}$ örneklem uzayında iki $\mathcal{A}$ ve $\mathcal{B}$ olayı. $P(\mathcal{A}) + P(\mathcal{B})$ toplamı $\mathcal{A} \cap \mathcal{B}$ kesişimini iki kez sayar.](../img/probability-venn.svg)

<!--en:4198d9ae-->
### Rastgele Değişkenler ve Dağılımlar

<!--en:2aa73bd4-->
Bir $X$ *rastgele değişkeni*, $\mathcal{S}$ içindeki sonuçları sayısal değerlere eşler (örneğin $100$ para atışındaki tura sayısı $2^{100}$ diziyi $\{0, \ldots, 100\}$ kümesine eşler). *Ayrık* bir rastgele değişken her $v$ değerine $P(X = v)$ olasılık kütlesini atar (kendi $P(X)$ *dağılımı*). *Sürekli* bir rastgele değişken (bir kişinin tam boyu gibi) ise bunun yerine bir $p(x)$ *olasılık yoğunluğu* ile betimlenir (:numref:`fig_prob_density`); burada $[a, b]$ aralığına düşme olasılığı yoğunluk eğrisinin altındaki alandır: $P(a \leq X \leq b) = \int_a^b p(x)\,dx$ (:numref:`sec_mdl-random_variables`).

<!--en:8b29ebbd-->
![Ayrık bir rastgele değişken tekil değerlere olasılık atar (sol). Sürekli bir rastgele değişkenin yoğunluğu vardır ve bir aralığın olasılığı yoğunluğun altındaki alandır (sağ).](../img/probability-density.svg)

<!--en:44ed8621-->
### Ortak, Marjinal ve Bağımsız Dağılımlar

<!--en:e30c626d-->
İki rastgele değişkenin $P(X = x, Y = y)$ *bileşik dağılımı*, $X = x$ ve $Y = y$ durumlarının birlikte gerçekleşme olasılığını verir. Örneğin rastgele bir günde yağmur yağması ($X$) ve şemsiye taşınması ($Y$) için:

<!--en:460ae05a-->
| $P(X, Y)$ | şemsiye var | şemsiye yok |

<!--en:17ff837f-->
| yağmur var | 0.25 | 0.05 |

<!--en:a07cf1d6-->
| yağmur yok | 0.10 | 0.60 |

<!--en:60710b96-->
Değişkenlerden biri üzerinden toplama yapmak diğerinin *marjinal dağılımını* verir (*marjinalleştirme*, :numref:`fig_prob_joint`):

<!--en:7dc9e814-->
böylece $P(\textrm{rain}) = 0.25 + 0.05 = 0.30$ ve $P(\textrm{umbrella}) = 0.25 + 0.10 = 0.35$ bulunur.

<!--en:fcbddb37-->
![Tablo olarak bir $P(X, Y)$ bileşik dağılımı. Bir satırı veya sütunu toplamak marjinal dağılımı verir. Bir satırı kendi toplamına bölmek ise koşullu dağılımı, burada $P(Y \mid X = x_2)$ dağılımını verir.](../img/probability-joint-grid.svg)

<!--en:66134e2b-->
İki $X$ ve $Y$ rastgele değişkeninin bileşik dağılımı marjinal dağılımlarının çarpımına ayrışıyorsa bu değişkenler *bağımsızdır* ($X \perp Y$):

<!--en:cd9362d1-->
Ardışık para atışları bağımsızdır; oysa yağmur ile şemsiye bağımsız değildir ($0.25 \neq 0.30 \cdot 0.35 = 0.105$).

<!--en:20d1800c-->
## Beklenti ve Varyans

<!--en:42b5db2a-->
### Beklenti

<!--en:9be8230c-->
Ayrık bir $X$ rastgele değişkeninin *beklentisi* (veya *ortalaması*) onun olasılık ağırlıklı ortalamasıdır:

<!--en:8087d91f-->
ve herhangi bir $f$ fonksiyonu için $\mathbb{E}[f(X)] = \sum_x f(x)\,P(X = x)$ olur. $0.5$ olasılıkla $0\times$, $0.4$ olasılıkla $2\times$ ve $0.1$ olasılıkla $10\times$ getiri sağlayan bir yatırım için $\mathbb{E}[X] = 0.5(0) + 0.4(2) + 0.1(10) = 1.8$ bulunur. Bir para atışı göstergesi $X = \mathbf{1}(\textrm{heads}) \in \{0, 1\}$ için $\mathbb{E}[X] = 1\cdot p + 0\cdot(1-p) = p$ olur.

<!--en:e4c01879-->
Beklenti her zaman *doğrusaldır*: $X$ ve $Y$ bağımsız olsun ya da olmasın $\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$ eşitliği geçerlidir. Sonuç olarak örneklem sıklığı $\hat{p} = \frac{1}{n}\sum_{i=1}^n X_i$, $\mathbb{E}[\hat{p}] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p$ koşulunu sağlayarak $\hat{p}$ istatistiğini $p$ parametresinin *yansız* bir tahmin edicisi yapar.

<!--en:95c6df73-->
### Varyans ve Bağımsız Değişkenlerin Toplamı

<!--en:3045b6ff-->
$\mu = \mathbb{E}[X]$ çevresindeki yayılımı ölçmek için *varyans* karesel sapmaların ortalamasını alır; $\sigma = \sqrt{\textrm{Var}(X)}$ *standart sapması* ise özgün birimlere geri döner:

<!--en:4e3a9569-->
Yatırım örneğimizde $\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$ olduğundan $\textrm{Var}(X) = 11.6 - 1.8^2 = 8.36$ ($\sigma \approx 2.9$) bulunur. Tek bir para atışı göstergesi $X \in \{0, 1\}$ için $X^2 = X$ olduğundan $\textrm{Var}(X) = p - p^2 = p(1 - p)$ elde edilir ve bu değer $p = 0.5$ noktasında en büyük değeri olan $1/4$ seviyesine ulaşır. :numref:`sec_pandas` içinde olduğu gibi $n$ gözlemden kendi örneklem ortalamaları çevresinde varyans tahmin edilirken $n - 1$ değerine bölmek (*Bessel düzeltmesi*), $n$ değerine bölmenin yarattığı hafif aşağı yönlü yanlılığı telafi eder.

<!--en:d769985f-->
İki rastgele değişkenin toplamı için $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ açılımını yapmak şunu verir:

<!--en:dcb17034-->
burada $\textrm{Cov}(X, Y)$ *kovaryansı* ve boyutsuz $\rho = \textrm{Cov}(X, Y)/(\sigma_X\sigma_Y) \in [-1, 1]$ *korelasyonu* doğrusal birlikte hareketi ölçer (:numref:`fig_prob_covariance`). Daha genel olarak ortalaması $\boldsymbol{\mu} = \mathbb{E}[\mathbf{x}]$ olan bir $\mathbf{x} \in \mathbb{R}^d$ rastgele vektörü için tüm ikili $\Sigma_{ij} = \textrm{Cov}(x_i, x_j)$ kovaryanslarını bir araya getirmek simetrik $d \times d$ boyutlu $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{x}-\boldsymbol{\mu})(\mathbf{x}-\boldsymbol{\mu})^\top]$ *kovaryans matrisini* oluşturur ve herhangi bir $\mathbf{v}^\top\mathbf{x}$ doğrusal birleşiminin varyansı $\textrm{Var}(\mathbf{v}^\top\mathbf{x}) = \mathbf{v}^\top\boldsymbol{\Sigma}\mathbf{v}$ olur.

<!--en:e9f8d942-->
![Pozitif, sıfıra yakın ve negatif kovaryanslı üç rastgele değişken çiftinden örneklemler.](../img/probability-covariance.svg)

<!--en:2d95b396-->
$X$ ve $Y$ *bağımsız* olduğunda beklentileri çarpanlarına ayrılır; böylece $\textrm{Cov}(X, Y) = \mathbb{E}[X - \mu_X]\mathbb{E}[Y - \mu_Y] = 0$ olur ve **bağımsız değişkenlerin varyansları toplanır**:

<!--en:0ef2ea53-->
Ancak sıfır kovaryans bağımsızlık anlamına gelmez: $X$ eşit olasılıkla $-1, 0, +1$ değerlerini alıyor ve $Y = X^2$ oluyorsa $Y$ tamamen $X$ ile belirlenir; buna karşın simetri gereği $\mathbb{E}[X] = 0$ ve $\mathbb{E}[XY] = \mathbb{E}[X^3] = 0$ olduğundan $\textrm{Cov}(X, Y) = 0$ çıkar.

<!--en:7ea660aa-->
## Tahmin Hatası

<!--en:c38a5ba5-->
### Sıklığın Standart Hatası

<!--en:b9f8257e-->
$n$ bağımsız para atışının her birinin varyansı $p(1 - p)$ olduğundan toplamlarının varyansı $np(1 - p)$ olur ve $n$ sayısına bölmek varyansı $1/n^2$ oranında ölçekler:

<!--en:1c8b4ca0-->
Karekök almak $\hat{p}$ tahmin edicisinin *standart hatasını* verir: $\sqrt{p(1-p)/n}$; adil bir para ($p = 0.5$) için bu değer $0.5/\sqrt{n}$ olur ($n = 100$ için $0.05$; $n = 10{,}000$ için $0.005$). $1/\sqrt{n}$ hızı nedeniyle hatayı yarıya indirmek $4\times$ veri gerektirir. Daha genel olarak varyansı $\sigma^2$ olan herhangi bir $n$ bağımsız çekilişin ortalamasının standart hatası $\sigma/\sqrt{n}$ değerindedir. Her $n \in \{10, 100, 1000, 10000\}$ değerinde $1000$ tekrarın benzetimini yapmak $-1/2$ eğimli $0.5/\sqrt{n}$ doğrusunu doğrular:

<!--en:566725a3-->
### Yanlılık ve Belirsizlik Sınaması

<!--en:59563b5e-->
Artık madeni para sorumuzu yanıtlayabiliriz. $100$ atışta $\hat{p} = 0.56$ değeri $0.5$ noktasından $0.06 / 0.05 = 1.2$ standart hata uzaktadır; $10{,}000$ atışta ise aynı $\hat{p} = 0.56$ sıklığı ($5{,}600$ tura) $0.06 / 0.005 = 12$ standart hata uzaktadır. $1000$ adil para deneyinin benzetimini yapmak adil bir paranın ne sıklıkla en az bu kadar saptığını gösterir (*p-değerini* tahmin ederek):

<!--en:b72daa07-->
Adil 100 atışlık çalışmaların yaklaşık dörtte biri $6$ veya daha fazla tura sapar; dolayısıyla $56/100$ yanlılık için bir kanıt değildir; buna karşılık $1000$ adil 10 000 atışlık çalışmanın sıfır tanesi $5{,}600$ değerinin yakınına bile yaklaşır. İki genel teorem bu kuyruk olasılıklarını nicelendirir: *Chebyshev eşitsizliği* (:numref:`sec_mdl-random_variables`) sonlu varyanslı her dağılım için $P(|X - \mu| \geq k\sigma) \leq 1/k^2$ sınırını güvence altına alırken, *merkezi limit teoremi* (:numref:`sec_mdl-distributions`) bağımsız çekiliş ortalamalarının bir Gauss çan eğrisine yaklaştığını ve zamanın yaklaşık $95\%$ kadarında $2$ standart hata aralığına düştüğünü gösterir. Aynı aritmetik model değerlendirmesini de yönetir: gerçek doğruluğu $0.9$ olan bir sınıflandırıcının $256$ görüntülük tek bir mini yığın üzerindeki standart hatası $\sqrt{0.9 \cdot 0.1 / 256} \approx 0.019$ olur (bu nedenle $\pm 2\%$ salınımlar olağan gürültüdür); oysa $10{,}000$ görüntülük bir test kümesi üzerinde bu değer $0.003$ düzeyine iner.

<!--en:c1f39df0-->
Son olarak daha fazla veri toplamanın *epistemik belirsizliği* ($1/\sqrt{n}$ hızıyla azalan $p$ model parametresi hakkındaki belirsizliği) küçülttüğüne, fakat *aleatorik belirsizliği* (bir sonraki para atışının kendisindeki içsel 50/50 rastgeleliği veya doğası gereği muğlak bir görüntüyü) hiçbir zaman azaltmadığına dikkat edin :cite:`Der-Kiureghian.Ditlevsen.2009`.

<!--en:86264e99-->
## Koşullu Olasılık

<!--en:ae4c0a7d-->
### Koşullandırma, Bayes Teoremi ve Koşullu Bağımsızlık

<!--en:c52bf91f-->
Dikkati $X = x$ olan sonuçlarla sınırlandırıp ($P(X = x) > 0$) yeniden normalleştirmek, $X = x$ verildiğinde $Y = y$ olayının *koşullu olasılığını* tanımlar:

<!--en:cc8bde37-->
Hava durumu tablomuzda yağmura koşullandırmak $(0.25, 0.05)$ yağmur satırını $0.30$ ile yeniden ölçekleyerek (koşulsuz $0.35$ değerine karşılık) $P(\textrm{umbrella} \mid \textrm{rain}) = 0.25/0.30 \approx 0.83$ sonucunu verir. Ortak olasılığı her iki sırayla $P(X, Y) = P(Y \mid X)P(X) = P(X \mid Y)P(Y)$ biçiminde yazmak ve $P(Y) = \sum_x P(Y \mid X = x)P(X = x)$ değerine bölmek *Bayes teoremini* verir :cite:`Bayes.1763`:

<!--en:4234dfe3-->
Bir $H$ hipotezi ve gözlemlenen $D$ verisi için Bayes teoremi, $P(H \mid D) \propto P(D \mid H)P(H)$ *sonsal* olasılığını üretmek üzere $P(H)$ *önsel* olasılığını $P(D \mid H)$ *olabilirliği* ve $P(D)$ kanıtı aracılığıyla günceller.

<!--en:1382fa82-->
$Z$ verildiğinde $P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$ eşitliği sağlanıyorsa iki $X$ ve $Y$ değişkeni *koşullu bağımsızdır* ($X \perp Y \mid Z$). Koşullandırma bağımlılığı ortadan kaldırabileceği gibi yeni bağımlılık da doğurabilir (:numref:`fig_prob_explaining_away`): *ortak bir nedeni* $Z$ gözlemlemek (bir çocuğun yaşı gibi) ayakkabı numarası ile okuma düzeyi arasındaki korelasyonu ortadan kaldırır ve bir $X \to Y \to Z$ *Markov zincirinde* şimdiki $Y$ durumunu gözlemlemek geçmiş $X$ ile gelecek $Z$ değişkenlerini bağımsız kılar; tersine *ortak bir sonuca* $Z$ koşullandırmak (*açıklayarak dışlama*), hastaneye yatırılan bir hastanın kırık bir kemiği olduğunu öğrenmenin akciğer kanseri nedeniyle yatırılmış olma olasılığını düşürmesinde olduğu gibi birbirinden bağımsız iki nedeni birbirine bağlar.

<!--en:f6a16d94-->
![Koşullandırma bağımlılığı değiştirir. Ortak bir $Z$ nedeni $X$ ve $Y$ değişkenlerini bağımlı kılar ve $Z$ gözlemlendiğinde bu bağımlılık kalkar. Bir zincirde $Y$ verildiğinde $X$ ve $Z$ bağımsızdır. Ortak bir $Z$ sonucu ise $Z$ gözlemlendiği anda kendi bağımsız nedenlerini bağımlı hale getirir.](../img/probability-explaining-away.svg)

<!--en:02da8c89-->
### Örnek: Tanı Testleri

<!--en:b1037728-->
Gerçek HIV durumu $H \in \{0, 1\}$ olan bir hastanın $D_1 \in \{0, 1\}$ HIV tarama testine girdiğini varsayalım. Testin duyarlılığı $100\%$ ve yanlış pozitif oranı $1\%$ değerindedir:

<!--en:f9874071-->
| $P(D_1 \mid H)$ | $H=1$ (HIV) | $H=0$ (sağlıklı) |

<!--en:97ba14ac-->
| test pozitif, $D_1 = 1$ | 1.00 | 0.01 |

<!--en:a2f58449-->
| test negatif, $D_1 = 0$ | 0.00 | 0.99 |

<!--en:44608e23-->
Toplumdaki yaygınlık oranı $P(H = 1) = 0.0015$ ($P(H = 0) = 0.9985$) ise ve hastanın testi pozitif çıkarsa ($D_1 = 1$), marjinalleştirme $P(D_1 = 1) = 0.01(0.9985) + 1(0.0015) = 0.011485$ değerini ve Bayes teoremi şu sonucu verir:

<!--en:d4bea9ed-->
Toplam $10{,}000$ kişi içinden (:numref:`fig_prob_natural_freq`) enfekte olan $15$ kişinin tamamı pozitif sonuç alır; ancak sağlıklı $9{,}985$ kişinin $1\%$ kadarı da pozitif çıkar ($\approx 100$ yanlış alarm) ve pozitif testlerin yalnızca $15 / 115 \approx 13\%$ kadarı gerçekten enfekte çıkar.

<!--en:bb6b676b-->
![10 000 kişiye uygulanan HIV testi. Enfekte 15 kişinin testi pozitif çıkar; sağlıklı 9985 kişinin yaklaşık 100 tanesi de pozitif sonuç alır ve böylece yaklaşık 115 pozitif sonucun yalnızca 15 tanesi doğrudur.](../img/probability-natural-frequencies.svg)

<!--en:d4a11661-->
Şimdi ($P(D_2 = 1 \mid H = 1) = 0.98$ duyarlılığa ve $P(D_2 = 1 \mid H = 0) = 0.03$ yanlış pozitif oranına sahip) bir $D_2$ izleme testinin de pozitif geldiğini varsayalım. $H$ verildiğinde $D_1$ ve $D_2$ testlerinin koşullu bağımsız olduğunu varsayarsak ortak yanlış pozitif oranı $0.01 \cdot 0.03 = 0.0003$ düzeyine düşerken duyarlılık $1 \cdot 0.98 = 0.98$ olur. Marjinalleştirme $P(D_1 = 1, D_2 = 1) = 0.0003(0.9985) + 0.98(0.0015) = 0.00176955$ verir ve Bayes teoremi enfeksiyonun sonsal olasılığını (:numref:`fig_prob_update`) şu değere yükseltir:

<!--en:c1784fa1-->
İki milyon sanal hastanın benzetimini yapmak, çift pozitif çıkan $\approx 3{,}500$ hasta üzerinden tam değer olan $0.8307$ sayısının iki $\pm 0.006$ standart hata ($\sqrt{0.83 \cdot 0.17 / 3500}$) komşuluğunda, yaklaşık $0.82\text{--}0.83$ düzeyinde bir deneysel oran üretir:

<!--en:d7015574-->
![Hastanın HIV taşıma olasılığı: önsel olasılık, tek pozitif testten sonraki olasılık ve koşullu bağımsız iki pozitif testten sonraki olasılık.](../img/probability-bayes-update.svg)

<!--en:30ac03ff-->
## Özet

<!--en:50d0cf2b-->
Olasılık bir modelden sonuçların olabilirliğine doğru ileriye dönük akıl yürütürken, istatistik altta yatan sürecin özelliklerini çıkarmak üzere gözlemlenen veriden geriye dönük akıl yürütür. Üç Kolmogorov aksiyomu üzerine kurulan $P(X, Y)$ bileşik dağılımları değişkenler üzerinden toplanarak marjinalleştirilir ve değişkenler bağımsız olduğunda $P(X)P(Y)$ biçiminde çarpanlarına ayrılır. $\mathbb{E}[X]$ beklentisi her zaman doğrusaldır; buna karşılık $\textrm{Var}(X) = \mathbb{E}[(X-\mu)^2]$ varyansı bağımsız değişkenler boyunca toplanarak $n$ bağımsız çekilişin ortalamasına $\sigma/\sqrt{n}$ standart hatasını kazandırır: sapmaları standart hatalar cinsinden ölçmek $56/100$ turanın ($1.2$ standart hata) neden olağan şans dalgalanmasıyken $5{,}600/10{,}000$ sonucunun ($12$ standart hata) belirleyici olduğunu ve daha fazla veri toplamanın *aleatorik* belirsizliği değiştirmeden *epistemik* belirsizliği neden $1/\sqrt{n}$ hızıyla küçülttüğünü gösterir. Son olarak $P(H \mid D) = P(D \mid H)P(H)/P(D)$ Bayes teoremi kanıt ışığında önsel inançları günceller ve nadir bir durum ($0.15\%$ yaygınlık, $1\%$ yanlış pozitif oranı) için tek bir pozitif testin, koşullu bağımsız ikinci bir test onu $83.1\%$ düzeyine çıkarana dek neden yalnızca $13.1\%$ sonsal olasılık verdiğini açıklar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:1d2fb6a6-->
1. **Portföy getirisi ve riski.** Getirileri $\mathbf{s} \in \mathbb{R}^n$, ortalaması $\boldsymbol{\mu} = \mathbb{E}[\mathbf{s}]$ ve kovaryans matrisi $\boldsymbol{\Sigma}$ olan rastgele bir dağılıma sahip $n$ hisse senedinden oluşan bir portföy yönettiğinizi varsayın. Sermayenizin $\sum_i \alpha_i = 1$ olmak üzere $\alpha_i \geq 0$ kadarını $i$. hisse senedine yatırıyorsunuz.
    1. $\boldsymbol{\alpha}$ portföyünün beklenen getirisini ve getirisinin varyansını hesaplayın.
    1. Her hisse senedinin varyansının $\sigma^2$ ve farklı her hisse senedi çiftinin korelasyonunun $\rho \geq 0$ olduğunu varsayın. Eşit ağırlıklı $\alpha_i = 1/n$ portföyünün varyansını ve $n \to \infty$ limitini hesaplayın. $\rho = 0$ durumunu :eqref:`eq_prob_var_phat` ile karşılaştırın.
    1. (İsteğe bağlı.) Varyansı bir üst sınırla kısıtlarken beklenen getiriyi en çoğa çıkaran bir optimizasyon problemi formüle edin. Bu problem [Markowitz portföy](https://en.wikipedia.org/wiki/Markowitz_model) problemidir :cite:`Markowitz.1952`. Bu tür kısıtlı problemlere yönelik yöntemler :numref:`sec_mdl-constrained-optimization-duality` içinde geliştirilmiştir.

<!--en:e424b986-->
1. [code] **Yazı-tura tahmin edicisi için Chebyshev sınırı.** :eqref:`eq_prob_var_phat`, $n$ atış sonrasındaki $\hat{p}$ tura sıklığının varyansını verir.
    1. Adil bir para ve $n = 100$ için $P(|\hat{p} - p| \geq 0.1)$ olasılığını üstten sınırlamak üzere Chebyshev eşitsizliğini kullanın.
    1. 100 atışın 10 000 tekrarının benzetimini yaparak aynı olasılığı tahmin edin, elde ettiğiniz değeri sınırla karşılaştırın ve aradaki farkı açıklayın.
    1. Adil bir parada $P(|\hat{p} - p| \geq 0.01) \leq 0.05$ güvencesini sağlamak için Chebyshev eşitsizliğinin kaç atış gerektirdiğini belirleyin ve bunu $\sqrt{p(1-p)/n}$ standart hatasının doğrudan $0.01$ değerine eşit olduğu $n$ sayısıyla karşılaştırın.

<!--en:822f8189-->
1. **İki sınıflandırıcıyı karşılaştırma.** ● İki sınıflandırıcı $n = 10{,}000$ görüntüden oluşan aynı test kümesi üzerinde değerlendiriliyor. Sınıflandırıcı A 9050 görüntüyü, sınıflandırıcı B ise 9000 görüntüyü doğru etiketliyor. Test görüntülerini bağımsız çekilişler olarak ele alın.
    1. Her doğruluğun standart hatasını hesaplayın.
    1. İki doğruluğun bağımsız olduğunu varsayın ve farklarının standart hatasını hesaplayın. $0.005$ büyüklüğündeki fark gürültüye kıyasla büyük müdür?
    1. İki doğruluk aynı görüntüler üzerinde ölçüldüğü için bağımsız değildir. Sınıflandırıcıların 300 görüntüde ayrıştığını, bunların 175 tanesinde A'nın ve 125 tanesinde B'nin doğru olduğunu varsayın. $i$. görüntü için yalnızca A doğruysa $Z_i = 1$, yalnızca B doğruysa $Z_i = -1$ ve diğer durumlarda $Z_i = 0$ olsun; böylece doğruluk farkı $Z_i$ değerlerinin ortalaması olur. Bu ortalamanın standart hatasını hesaplayın ve önceki şıktaki yanıtınızla karşılaştırın.
    1. Aradaki farkı açıklamak için $\textrm{Var}(X - Y) = \textrm{Var}(X) + \textrm{Var}(Y) - 2\,\textrm{Cov}(X, Y)$ bağıntısını kullanın. Bir görüntü üzerinde iki sınıflandırıcının doğruluğu arasındaki kovaryansın işareti nedir ve neden?

<!--en:8c8c6158-->
1. **Bir zinciri çarpanlarına ayırma.** :numref:`fig_prob_explaining_away` içindeki zincirde olduğu gibi $Y$ verildiğinde $Z$ değişkeninin $X$ değişkeninden koşullu bağımsız olduğu $X$, $Y$ ve $Z$ rastgele değişkenlerini ele alın.
    1. $P(X, Y, Z)$ ortak olasılığını her biri en fazla iki değişken içeren çarpanların çarpımı olarak yazın.
    1. Her $X_t$ değişkeninin önceki değişkenlere yalnızca $X_{t-1}$ üzerinden bağlı olduğu bir $X_1, \ldots, X_T$ dizisine genelleyin. Her $X_t$ değişkeni $k$ farklı değer alıyorsa bu tür $T$ değişkenin keyfi bir bileşik dağılımına kıyasla bileşik dağılımı kaç sayı belirler?

<!--en:3d5abd85-->
1. **Ortak bir sonuca koşullandırma.** Birbirinden bağımsız iki adil para atın ve $X, Y \in \{0, 1\}$ her birinde tura gelmesini göstersin. $Z = \max(X, Y)$ en az bir paranın tura geldiğini göstersin. $P(X = 1)$, $P(X = 1 \mid Z = 1)$ ve $P(X = 1 \mid Z = 1, Y = 1)$ olasılıklarını hesaplayın. $Z = 1$ verildiğinde $X$ ve $Y$ değişkenlerinin koşullu bağımsız olup olmadığına karar vermek için bu değerleri kullanın ve ikinci değerden üçüncü değere geçişteki değişimi :numref:`fig_prob_explaining_away` ile ilişkilendirin.

<!--en:1f0dc65d-->
1. **İlişkili ikinci bir test.** ● Sonuçları HIV taşıyan hastalar için koşullu bağımsız olan ancak sağlıklı hastalar için koşullu bağımsız olmayan iki yeni testle :numref:`subsec_probability_hiv_app` örneğini yeniden ele alın. Her bir testin tek başına yanlış pozitif oranı %10 ve yanlış negatif oranı %1 değerindedir:

   $$P(D_i = 1 \mid H = 0) = 0.1, \quad P(D_i = 0 \mid H = 1) = 0.01 \quad \textrm{for } i = 1, 2.$$

   $H = 1$ için bileşik dağılım $P(D_1, D_2 \mid H = 1) = P(D_1 \mid H = 1)\, P(D_2 \mid H = 1)$ biçiminde çarpanlarına ayrılır. $H = 0$ için ise sonuçlar $P(D_1 = D_2 = 1 \mid H = 0) = 0.02$ üzerinden birbirine bağlıdır. Temel olasılık daha önce olduğu gibi $P(H = 1) = 0.0015$ değerindedir.
    1. $H = 0$ verildiğinde $D_1$ ve $D_2$ için bileşik olasılık tablosunu çıkarın.
    1. İkinci test yapılmadan önce ilk test pozitif döndüğünde hastanın HIV taşıma olasılığını türetin.
    1. Her iki test de pozitif döndükten sonra hastanın HIV taşıma olasılığını türetin.
    1. Önceki hesaplamayı $H = 0$ verildiğinde de koşullu bağımsız olan testler için tekrarlayın ve iki sonsal olasılığın neden farklı çıktığını açıklayın.

<!--en:153ec9f7-->
1. **Bir savunma avukatının istatistiği.** Bir şüphelinin, şimdi öldürülmüş olan eşine şiddet uyguladığına dair belgelenmiş bir geçmişi bulunuyor. Avukatı istatistiksel olarak eşine şiddet uygulayan her bin kişiden yalnızca birinin eşini öldürdüğünü, dolayısıyla şiddet geçmişinin zayıf bir kanıt olduğunu ve jürinin beraat kararı vermesi gerektiğini savunuyor. "Şüpheli eşini öldürdü" için $M$, "eşi öldürüldü" için $K$ ve "eşine şiddet uygulama geçmişi vardı" için $B$ yazın.
    1. Avukatın binde bir oranını ve suçluluğun sonsal olasılığını bu terimler cinsinden ifade edin; avukatın hangi olasılığı hangisiyle karıştırdığını belirleyin.
    1. Avukatın istatistiğinin kapsadığı zaman diliminde şiddete maruz kalan bir kadının eşinden başka biri tarafından öldürülme olasılığının $10^{-5}$ olduğunu varsayın. Suçluluğun sonsal olasılığını hesaplayın ve avukatın oranıyla karşılaştırın.

    *MIT 18.05, [Problem Seti 7](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_pset07_sol.pdf), Problem 4 kaynağından uyarlanmıştır.*

<!--en:28f298cb-->
[Tartışmalar](https://d2l.discourse.group/t/36)

<!--en:f725f385-->
[Tartışmalar](https://d2l.discourse.group/t/37)

<!--en:52633beb-->
[Tartışmalar](https://d2l.discourse.group/t/198)

<!--en:11272efa-->
[Tartışmalar](https://d2l.discourse.group/t/17971)

<!--en:f5de5028-->
Olasılık ve İstatistik: Makine Öğrenmesinde Belirsizlik Altında Akıl Yürütme<br>**aleatorik ve epistemik belirsizlik · dağılımlar ve koşullandırma · Bayes teoremi · beklenti ve kovaryans · $\sigma/\sqrt{n}$ hata çubukları**

<!--en:27d2cbe9-->
::: {.slide title="Olasılık ve İstatistik Neden Makine Öğrenmesinin Dilidir?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:92c3aaaf-->
- **Kalibre edilmiş tahminler ve kayıplar:** Softmax çıktıları $P(Y \mid \mathbf{x})$ kestirim riskini nicelendirir; çapraz entropi ve MSE doğrudan $P(\mathcal{D} \mid \mathbf{w})$ maksimum olabilirlik ilkesinden doğar.

<!--en:25686f2a-->
- **Monte Carlo eğitimi ve değerlendirmesi:** Mini yığın SGD $B = 256$ örnekten $\nabla \mathbb{E}[\ell]$ tahmini yaparken, $\sigma/\sqrt{n}$ standart hataları gerçek kazanımları test kümesi gürültüsünden ayırır.

<!--en:6eefb9d8-->
- **İleri ve ters ikilik:** Olasılık bilinen $\boldsymbol{\theta}$ parametresinden veriyi öngörür; istatistik ise $\mathcal{D}$ verisinden $\hat{\boldsymbol{\theta}}$ tahminini ve hata çubuklarını çıkarır.

<!--en:9e26fdc0-->
::: {.slide title="İki Belirsizlik Kaynağı: Aleatorik ve Epistemik"}

<!--en:c5327de9-->
[Belirsizlik Sınıflandırması]{.kicker}

<!--en:724ae8fe-->
- **Veri kaynaklı aleatorik belirsizlik (*indirgenemez*):** Gözlemin kendisindeki içsel rastgelelik veya muğlaklık.
  - Bir paranın adil olduğunu ($p = 0.5$) bilsek bile bir sonraki atış yine 50/50 şansa sahiptir.
  - İnsanların *kazak* ile *palto* arasında 60/40 oranında bölündüğü bulanık bir $28 \times 28$ Fashion-MNIST görüntüsü ne kadar eğitim görüntüsü toplarsak toplayalım muğlak kalır.

<!--en:f43613bf-->
- **Model kaynaklı epistemik belirsizlik (*indirgenebilir*):** Sonlu $n$ örneklem büyüklüğü nedeniyle gerçek parametreler ($p$ veya $\mathbf{w}$ ağırlıkları) hakkındaki bilgi eksikliği.
  - Daha fazla veri topladıkça **$1/\sqrt{n}$** hızıyla küçülür.

<!--en:262cf78b-->
::: {.slide title="Örnekleme ve Deneysel Sıklıklar"}

<!--en:80dfa118-->
[Modellerden Veriye]{.kicker}

<!--en:c1c41b79-->
Bir $P$ dağılımından gerçekleşmeler çekmeye **örnekleme** denir. $P = (0.5, 0.5)$ olasılıklı adil bir paranın $n$ bağımsız atışı için sayım vektörü **multinom dağılımını** izler:

<!--en:5c4c0934-->
- Gözlemlenen sayımları $n$ sayısına bölmek, gerçek $P = (0.5, 0.5)$ olasılığının bir tahmin edicisi olan deneysel $\hat{P}_n = \textrm{counts}/n$ **sıklığını** verir.

<!--en:ebc6bbfe-->
- Tek bir $100$ atışlık denemede sayımlar olağan biçimde $(50, 50)$ değerinden birkaç tura sapar:

<!--en:b95b7f4e-->
- Beş bağımsız $100$ atışlık deney boyunca $\hat{p}_n$ değeri $0.50$ çevresinde belirgin biçimde dalgalanır (buna karşılık $n = 10{,}000$ değerinde dalgalanmalar on kat daralarak $\approx \pm 0.005$ düzeyine iner):

<!--en:2419d8f6-->
::: {.slide title="Büyük Sayılar Yasası: Kümülatif Sıklıkların Yakınsaması"}

<!--en:6acdd8cf-->
[Asimptotik Tutarlılık]{.kicker}

<!--en:4853ed3d-->
- `cumsum` aracılığıyla her $n = 1, 2, \ldots, 10{,}000$ atışından sonra $\hat{p}_n = \frac{1}{n}\sum_{i=1}^n X_i$ kümülatif sıklığını izlemek **Büyük Sayılar Yasasını (LLN)** gösterir:
  $$\hat{p}_n = \frac{1}{n}\sum_{i=1}^n X_i \xrightarrow{n \to \infty} p = 0.5$$

<!--en:879ae180-->
- $n < 100$ iken erken salınımlar geniştir; ancak $n \to 10{,}000$ oldukça deneysel eğri $P(\textrm{heads}) = 0.5$ değerine kilitlenir.

<!--en:b6b320fb-->
**Eksik parça:** Büyük Sayılar Yasası $n \to \infty$ iken *nihai* yakınsamayı garanti eder, ancak sonlu $n$ değerlerinde tahmin hatasının **ne kadar hızlı** küçüldüğünü söylemez.

<!--en:7cbca09a-->
::: {.slide title="Deneysel Tahminler Ne Kadar Hızlı Yakınsar? 1/√n Zarfı"}

<!--en:f733ea99-->
[Yakınsama Hızı]{.kicker}

<!--en:d3f26f29-->
- Her $n \in \{10, 100, 1{,}000, 10{,}000\}$ örneklem büyüklüğünde $1{,}000$ deneyin benzetimini yapmak log-log çiziminde **$-1/2$ eğimli** düz bir doğru ortaya koyar:
  $$\textrm{std}(\hat{p}_n) = \frac{0.5}{\sqrt{n}}$$

<!--en:b8a497c7-->
- **Hassasiyetin karesel maliyeti:**
  - Hatayı **$2\times$** küçültmek **$4\times$** daha fazla değerlendirme örneği gerektirir.
  - Hatayı **$10\times$** küçültmek **$100\times$** daha fazla örnek gerektirir ($n = 100 \to \pm 5\%$; $n = 10{,}000 \to \pm 0.5\%$).

<!--en:50db443f-->
- Bu $1/\sqrt{n}$ yasasını temel ilkelerden türetmek için olayları, rastgele değişkenleri, beklentiyi ve varyansı biçimselleştiriyoruz.

<!--en:d5ba0483-->
::: {.slide title="Örneklem Uzayları, Olaylar ve Kolmogorov Aksiyomları"}

<!--en:9fb9ca65-->
[Olasılığın Temelleri]{.kicker}

<!--en:3751a251-->
- Rastgele bir deneyin olası tüm sonuçlardan oluşan bir $\mathcal{S}$ **örneklem uzayı** vardır; bir **olay** herhangi bir $\mathcal{A} \subseteq \mathcal{S}$ alt kümesidir.

<!--en:4b83eaae-->
- **Üç Kolmogorov aksiyomu** (1933):
  1. **Negatif olmama:** Her $\mathcal{A} \subseteq \mathcal{S}$ için $P(\mathcal{A}) \ge 0$.
  2. **Normalleştirme:** $P(\mathcal{S}) = 1$ (ve $P(\emptyset) = 0$).
  3. **Toplanabilirlik:** Karşılıklı ayrık olaylar için ($\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$), $P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$.

<!--en:fc2c3744-->
- **Tümleyen ($P(\mathcal{A}^\complement) = 1 - P(\mathcal{A})$) ve içerme-dışlama:**
  $$P(\mathcal{A} \cup \mathcal{B}) = P(\mathcal{A}) + P(\mathcal{B}) - P(\mathcal{A} \cap \mathcal{B})$$

<!--en:a7d6022d-->
*Zar atışı ($\mathcal{S} = \{1,\ldots,6\}$):* $\mathcal{A} = \{2, 4, 6\}$ (çift sayı) ve $\mathcal{B} = \{5, 6\}$ ($\ge 5$) için $\mathcal{A} \cap \mathcal{B} = \{6\}$ olduğundan $P(\mathcal{A} \cup \mathcal{B}) = \frac{3}{6} + \frac{2}{6} - \frac{1}{6} = \frac{2}{3}$ bulunur.

<!--en:06c4d216-->
::: {.slide title="Ayrık ve Sürekli Rastgele Değişkenler"}

<!--en:300af185-->
[Rastgele Değişkenler ve Dağılımlar]{.kicker}

<!--en:f4780548-->
- Bir $X: \mathcal{S} \to \mathbb{R}$ **rastgele değişkeni** sonuçları sayılara eşler (örneğin $2^{100}$ yazı-tura dizisini $\{0, \ldots, 100\}$ tura sayısına eşler).

<!--en:9d9819b7-->
- **Ayrık (olasılık kütle fonksiyonu):** $\sum_v P(X = v) = 1$ olmak üzere tekil değerlere $P(X = v) \ge 0$ kütlesini atar (örneğin sınıflar veya sözcük dağarcığı belirteçleri üzerindeki softmax).

<!--en:8f3cbe73-->
- **Sürekli (olasılık yoğunluk fonksiyonu):** Olasılığın **eğrinin altındaki alan** olduğu bir $p(x) \ge 0$ yoğunluğuyla betimlenir:
  $$P(a \le X \le b) = \int_a^b p(x)\,dx, \quad \int_{-\infty}^{\infty} p(x)\,dx = 1$$
  Not: $p(x)$ değeri $1$ sayısını aşabilirken tek bir noktada $P(X = x) = 0$ olur.

<!--en:8ffd3b4f-->
::: {.slide title="Ortak, Marjinal ve Koşullu Olasılık"}

<!--en:ab69b515-->
[Toplam Kuralı ve Çarpım Kuralı]{.kicker}

<!--en:8b275ef2-->
- **Bileşik dağılım $P(X = x, Y = y)$:** $X = x$ ve $Y = y$ durumlarının birlikte gerçekleşme olasılığıdır (elemanlarının toplamı $1$ olan 2B bir tablo).

<!--en:50f56265-->
- **Toplam kuralı (marjinalleştirme):** Bozucu veya gizil değişkenleri bir eksen boyunca toplayarak dışarı çıkarın (`sum(axis=1)`):
  $$P(X = x) = \sum_y P(X = x, Y = y)$$

<!--en:f8e831c3-->
- **Koşullandırma ve çarpım (zincir kuralı):** $X = x$ satırıyla sınırlandırın ve $P(X = x)$ ile yeniden normalleştirin:
  $$P(Y \mid X) = \frac{P(X, Y)}{P(X)} \iff P(X, Y) = P(Y \mid X)\,P(X)$$
  Çarpım kuralını yinelemek özbağlanımlı dil modellerini çarpanlarına ayırır: $P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$.

<!--en:1c01486f-->
::: {.slide title="Bayes Teoremi: Koşullandırmayı Tersine Çevirme"}

<!--en:8877c5c6-->
[Ters Olasılık]{.kicker}

<!--en:0434ccb2-->
- Bileşik dağılımı her iki sırayla $P(H, D) = P(D \mid H)P(H) = P(H \mid D)P(D)$ olarak yazıp $P(D)$ değerine bölmek **Bayes teoremini** verir:
  $$P(H \mid D) = \frac{P(D \mid H)\,P(H)}{P(D)} = \frac{\textrm{likelihood} \times \textrm{prior}}{\textrm{evidence}}$$
  burada $P(D) = \sum_h P(D \mid H = h)\,P(H = h)$ tüm hipotezler üzerinden sonsal olasılığı normalleştirir.

<!--en:08f5a2e4-->
- **İleri model $\to$ ters çıkarım:** Üretici modeller gizli nedenlerin veya $H$ etiketlerinin gözlemlenen öznitelikleri ya da $D$ test sonuçlarını nasıl ürettiğini belirtir ($P(D \mid H)$); Bayes teoremi $P(H \mid D)$ çıkarımını yapmak üzere bunu tersine çevirir.

<!--en:8ec28ab9-->
::: {.slide title="Bağımlılık, Bağımsızlık ve “Açıklayarak Dışlama”"}

<!--en:0f393ff5-->
[Çizgesel Yapı ve Koşullandırma]{.kicker}

<!--en:ad9bbd54-->
- **Marjinal bağımsızlık ($X \perp Y$):** $P(X, Y) = P(X)P(Y)$.

<!--en:1df2d13d-->
- **Koşullu bağımsızlık ($X \perp Y \mid Z$):** $P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$. Koşullandırma bağımlılığı *ortadan kaldırabilir* veya *yaratabilir*:
  1. **Ortak neden ($X \leftarrow Z \to Y$):** Marjinal olarak bağımlıdır, ancak ortak neden $Z$ gözlemlendiğinde bağımsız hale gelir.
  2. **Markov zinciri ($X \to Y \to Z$):** Şimdiki durum $Y$ verildiğinde geçmiş $X \perp$ gelecek $Z$ olur.
  3. **Ortak sonuç ($X \to Z \leftarrow Y$, *açıklayarak dışlama*):** Bağımsız nedenler (Yağmur $\perp$ Fıskiye), ortak sonuç $Z = 1$ (ıslak çim) gözlemlendiği anda **negatif bağımlı** hale gelir.

<!--en:9f73dcd8-->
::: {.slide title="Beklenti: Kütle Merkezi ve Yansız Tahmin Ediciler"}

<!--en:45e66ad7-->
[Birinci Moment]{.kicker}

<!--en:02e2ca85-->
- **Beklenti** (ortalama $\mu = \mathbb{E}[X]$) olasılık ağırlıklı kütle merkezidir:
  $$\mathbb{E}[X] = \sum_x x\,P(X = x), \qquad \mathbb{E}[f(X)] = \sum_x f(x)\,P(X = x)$$

<!--en:c42211d9-->
- *Örnekler:* Yatırım getirisi $0.5(0) + 0.4(2) + 0.1(10) = 1.8$; Bernoulli göstergesi $X \in \{0, 1\}$ için $\mathbb{E}[X] = p$.

<!--en:b5510b37-->
- **Beklentinin doğrusallığı ($X, Y$ bağımlı olsa bile her zaman geçerlidir):**
  $$\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$$
  Böylece $\mathbb{E}[\hat{p}_n] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p$ olur: örneklem sıklıkları ve mini yığın SGD gradyanları **yansız** tahmin edicilerdir.

<!--en:c3c77644-->
::: {.slide title="Varyans ve Standart Sapma: Yayılımı Ölçme"}

<!--en:8269df49-->
[İkinci Merkezi Moment]{.kicker}

<!--en:65d4ecb1-->
- **Varyans**, $\mu = \mathbb{E}[X]$ çevresindeki beklenen karesel sapmayı ölçer; **standart sapma** $\sigma = \sqrt{\mathrm{Var}(X)}$ ise $X$ değişkeninin özgün birimlerine döner:
  $$\mathrm{Var}(X) = \mathbb{E}\!\left[(X - \mu)^2\right] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$$

<!--en:f5e046ac-->
- **Öteleme değişmezliği ve karesel ölçekleme:** $\mathrm{Var}(aX + b) = a^2\,\mathrm{Var}(X)$.

<!--en:cda4da9c-->
- *Yatırım getirisi:* $\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$ olduğundan $\mathrm{Var}(X) = 11.6 - 1.8^2 = 8.36$ ($\sigma \approx 2.9$) bulunur.

<!--en:aec83d02-->
- *Bernoulli göstergesi $X \in \{0, 1\}$:* $X^2 = X$ olduğundan $\mathrm{Var}(X) = p - p^2 = p(1 - p) \le \frac{1}{4}$ olur (en büyük değerine $p = 0.5$ noktasında ulaşır).

<!--en:7e8bdda9-->
::: {.slide title="Kovaryans, Korelasyon ve Bir Ortalamanın Varyansı"}

<!--en:15c0aab1-->
[Birlikte Hareket ve 1/√n Ölçeklemesi]{.kicker}

<!--en:0341ff07-->
- **Kovaryans ve korelasyon** ($\rho = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$) doğrusal birlikte hareketi nicelendirir:
  $$\mathrm{Cov}(X, Y) = \mathbb{E}\!\left[(X - \mu_X)(Y - \mu_Y)\right]$$

<!--en:ecb28b4e-->
- **Bir toplamın varyansı:** $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ açılımı şunu verir:
  $$\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\,\mathrm{Cov}(X, Y)$$

<!--en:533580da-->
- **Ortalama almak varyansı neden $n$ sayısına böler:** $n$ bağımsız çekiliş için ($\mathrm{Cov} = 0$) varyanslar toplanır ($\mathrm{Var}(\sum_{i=1}^n X_i) = n\sigma^2$) ve $n$ sayısına bölmek varyansı $1/n^2$ ile ölçekler:
  $$\mathrm{Var}(\bar{X}_n) = \frac{\sigma^2}{n} \implies \mathrm{SE}(\bar{X}_n) = \frac{\sigma}{\sqrt{n}}$$

<!--en:1865614f-->
::: {.slide title="Chebyshev Eşitsizliği, Merkezi Limit Teoremi ve Yanlılık Sınaması"}

<!--en:0812d2b4-->
[İstatistiksel Anlamlılık]{.kicker}

<!--en:08c4e4c4-->
- Adil bir para ($p = 0.5$) için $\mathrm{SE}(\hat{p}_n) = \sqrt{p(1-p)/n} = 0.5/\sqrt{n}$ olur. İki örneklem büyüklüğünde $\hat{p} = 0.56$ değerini karşılaştırırsak:
  - **$56/100$ atış ($\mathrm{SE} = 0.05$):** $0.06$ sapma **$1.2\,\mathrm{SE}$** düzeyindedir ($p\text{-value} \approx 0.27$, olağan şans dalgalanması).
  - **$5{,}600/10{,}000$ atış ($\mathrm{SE} = 0.005$):** $0.06$ sapma **$12\,\mathrm{SE}$** düzeyindedir ($p\text{-value} \approx 0$, yanlılık için kesin kanıt).

<!--en:7b048ff4-->
- **Chebyshev eşitsizliği (her dağılım için):** $P(|X - \mu| \ge k\sigma) \le 1/k^2$ ($k=2$ için kuyruk $\le 25\%$).

<!--en:a8c62a3f-->
- **Merkezi Limit Teoremi (ortalamalar için Gauss kuyrukları):** $\bar{X}_n$ değeri **$68\% / 95\% / 99.7\%$** olasılıkla $\pm 1\sigma / \pm 2\sigma / \pm 3\sigma$ aralığına düşer ($95\%$ güven aralığı: $\hat{p} \pm 1.96\,\mathrm{SE}$).

<!--en:cb8f37b3-->
::: {.slide title="Sınıflandırıcıları Değerlendirme: Mini Yığın Gürültüsü ve Eşleştirilmiş Karşılaştırmalar"}

<!--en:31e88643-->
[Makine Öğrenmesi Değerlendirmesi ve Hata Çubukları]{.kicker}

<!--en:958e0905-->
Her test tahmini $\mathrm{SE}(\hat{p}_n) = \sqrt{p(1-p)/n}$ standart hatalı bir Bernoulli değişkenidir:

<!--en:bd98f10b-->
- **$p = 0.90$ değerinde mini yığın ($n = 256$) ve test kümesi ($n = 10{,}000$):** Mini yığın için $\mathrm{SE} \approx \mathbf{1.9\%}$ ($3\%$ düşüş olağan gürültüdür); buna karşılık test kümesi için $\mathrm{SE} = \mathbf{0.30\%}$ olur.

<!--en:365f0b25-->
- **Test kümesi *aynı* olduğunda eşleştirilmiş değerlendirme neden kazanır:** Paylaşılan $10{,}000$ görüntü üzerinde uzlaşılan $9{,}700$ örnek birbirini götürür ($\mathrm{Cov} > 0$) ve $\mathrm{SE}(\hat{p}_A - \hat{p}_B)$ hatasını $0.42\%$ değerinden **$\mathbf{0.17\%}$** düzeyine indirir ($+0.5\%$ kazanç $= 2.9\,\mathrm{SE}$).

<!--en:247dd6d0-->
::: {.slide title="Çözümlü Örnek: Tıbbi ve Anomali Taramalarında Taban Oranı İhmali"}

<!--en:c1a9134c-->
[Uygulamada Bayes Teoremi]{.kicker}

<!--en:c56e8af6-->
- HIV durumu $H \in \{0, 1\}$ için bir $D_1 \in \{0, 1\}$ tanı testi, $P(H{=}1) = 0.0015$ yaygınlık oranıyla **$100\%$ duyarlılığa** ($P(D_1{=}1 \mid H{=}1) = 1.00$) ve **$99\%$ özgüllüğe** ($P(D_1{=}1 \mid H{=}0) = 0.01$) sahiptir.

<!--en:63dd198d-->
- Toplam kuralı uyarınca $P(D_1{=}1) = 1.00(0.0015) + 0.01(0.9985)$ $= 0.011485$ bulunur. Bayes teoremi şunu verir:
  $$P(H{=}1 \mid D_1{=}1) = \frac{0.0015}{0.011485} = \mathbf{0.1306} \;(13.1\%)$$

<!--en:d89a9fc6-->
- **Neden bu kadar düşük?** Toplam $10{,}000$ kişi içinden enfekte $15$ vakanın tümü pozitif çıkar, ancak sağlıklı $9{,}985$ kişinin $1\%$ kadarı **$\approx 100$ yanlış alarm** üretir ($15 / 115 \approx 13.1\%$).

<!--en:9abbc32a-->
::: {.slide title="Ardışık Bayesçi Güncelleme ve İlişkili Kanıtlar"}

<!--en:0da9f409-->
[İki Aşamalı Tarama ve Monte Carlo]{.kicker}

<!--en:8f39ef7a-->
- **İzleme testi $D_2$** (duyarlılık $0.98$, yanlış pozitif oranı $0.03$): $D_1 \perp D_2 \mid H$ koşullu bağımsızlığı altında ortak yanlış pozitifler $0.01 \times 0.03 = 0.0003$ düzeyine düşer:
  $$P(H{=}1 \mid D_1{=}1, D_2{=}1) = \frac{0.00147}{0.00147 + 0.00030} = \mathbf{0.8307}$$

<!--en:1d50146a-->
- **İlişkili hatalar:** Ortak biyokimya yanlış pozitifleri birbirine bağlarsa ($P(D_1{=}1, D_2{=}1 \mid H{=}0) > 0.0003$), yanlış alarmlar çoğalır ve sonsal olasılık düşer (örneğin ortak yanlış pozitif oranı on kat artıp $0.003$ olursa $32.9\%$ düzeyine iner).

<!--en:84c48cec-->
::: {.slide title="Kavram Kontrolü: Standart Hatalar ve Bayesçi Güncelleme"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:9268f8b6-->
Üç pratik makine öğrenmesi tasarım probleminde sezginizi sınayın:

<!--en:0c168fc2-->
1. **Test kümesini boyutlandırma:** Sınıflandırıcınızın doğruluğu $p \approx 0.90$ düzeyindedir. $\mathrm{SE}(\hat{p}_n) = 0.005$ ($0.5\%$) standart hatasına ulaşmak için kaç $n$ test örneği gerekir? $\mathrm{SE} = 0.0025$ için kaç örnek gerekir?

<!--en:015aa304-->
2. **Açıklayarak dışlama:** Birbirinden bağımsız iki adil para $X, Y \in \{0, 1\}$ atılıyor ve $Z = \max(X, Y) = 1$ (en az bir tura) gözlemleniyor. $P(X = 1 \mid Z = 1)$ nedir ve ardından $Y = 1$ gözlemlersek nasıl değişir?

<!--en:b2c31618-->
3. **Önsel olasılığı kaydırma:** İlk HIV testi ($100\%$ duyarlılık, $1\%$ yanlış pozitif oranı) yaygınlığın $0.15\%$ yerine $P(H = 1) = 0.01$ ($1\%$) olduğu yüksek riskli bir klinikte kullanılırsa $P(H = 1 \mid D_1 = 1)$ ne olur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:dc4b901c-->
1. $\sqrt{0.9 \times 0.1 / n} = 0.005 \implies n = 0.09 / 0.000025 = \mathbf{3{,}600}$ görüntü gerekir. $\mathrm{SE}$ değerini yarıya indirip $0.0025$ yapmak $4\times$ daha fazla veri, yani **$\mathbf{14{,}400}$** görüntü gerektirir.

<!--en:555b5988-->
2. ($\{(1,0), (0,1), (1,1)\}$ içinden) $P(X = 1 \mid Z = 1) = \mathbf{2/3}$ olur. $Y = 1$ gözlemlemek $Z = 1$ sonucunu *açıklayarak dışlar* ve $P(X = 1 \mid Z = 1, Y = 1)$ olasılığını yeniden **$\mathbf{1/2}$** düzeyine düşürür.

<!--en:0b39d077-->
3. $P(H = 1 \mid D_1 = 1) = \frac{1.00 \times 0.01}{1.00(0.01) + 0.01(0.99)} = \frac{0.01}{0.0199} \approx \mathbf{50.3\%}$ (doğru pozitifler ile yanlış pozitifler artık $1{:}1$ oranındadır).

<!--en:97369ca1-->
::: {.slide title="Özet: Olasılıksal Araçlar ve Derin Öğrenmedeki Rolleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:0df08f04-->
| Kavram / kural | Matematiksel biçim | Ölçekleme / davranış | Derin öğrenmedeki birincil rolü |

<!--en:cbf6a3dc-->
| **Marjinalleştirme (toplam kuralı)** | $P(X) = \sum_y P(X, Y)$ | Bir ekseni daraltır (`sum(axis=...)`) | Gizil değişkenler ve topluluklar üzerinden ortalama alma |

<!--en:2df3342e-->
| **Zincir kuralı (çarpım kuralı)** | $P(X, Y) = P(Y \mid X)\,P(X)$ | Her ortak $P(\mathbf{x})$ dağılımının tam çarpanlara ayrımı | Özbağlanımlı büyük dil modelleri $\prod_t P(x_t \mid x_{<t})$ |

<!--en:e5e74da6-->
| **Bayes teoremi** | $P(H \mid D) = \frac{P(D \mid H)P(H)}{P(D)}$ | Sonsal $\propto$ olabilirlik $\times$ önsel | MAP tahmini, anomali ve tıbbi tarama |

<!--en:d42c3d5d-->
| **Beklentinin doğrusallığı** | $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$ | $X, Y$ bağımlı olduğunda bile geçerlidir | Yansız mini yığın SGD gradyan tahminleri |

<!--en:ccdf4e8f-->
| **Bir ortalamanın standart hatası** | $\mathrm{SE}(\bar{X}_n) = \sigma / \sqrt{n}$ | $4\times$ veri $\to \frac{1}{2}$ hata; $100\times$ veri $\to \frac{1}{10}$ hata | Test kümesi boyutlandırma ve eşleştirilmiş model karşılaştırmaları |

<!--en:47b5876e-->
| **Aleatorik ve epistemik belirsizlik** | Veri gürültüsü ve parametre bilgisizliği | Aleatorik: indirgenemez; epistemik: $\propto 1/\sqrt{n}$ | Softmax kalibrasyonu ve etkin veri toplama |
