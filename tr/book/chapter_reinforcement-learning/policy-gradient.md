<!--en:765ae55e-->
# Politika Gradyanı

<!--en:18a2f980-->
:numref:`sec_imitation` içinde bir politika bir uzmandan öğrendi ve her eylem bir ile ağırlıklandırılmış olarak gösterilen her eylemin log-olasılığı üzerinde bir yükseliş adımı attı. :numref:`sec_optimal_control` içinde bir planlayıcı geriye doğru Riccati kazançlarını hesaplamak üzere bilinen $f(\mathbf{x}_t, \mathbf{u}_t)$ geçiş denklemlerinin türevini aldı. Şimdi ne bir uzmanın ne de ortamın bilinen türevlenebilir bir modelinin bulunduğunu, elimizde yalnızca etmenin kendi girişimlerinin ve her girişimin kazandığı ödülün olduğunu varsayalım. İlk akla gelen tahmin klonlama güncellemesini koruyup ağırlıkları değiştirir: ödül kazandıran epizotlardaki eylemlerin daha olası hale gelmesi için etmenin aldığı her eylemin log-olasılığını ait olduğu epizodun getirisiyle ağırlıklandırarak yukarı itin. Bu tahmin ilkeli midir? Politikanın $\theta$ parametreleri hareket ettiğinde beklenen getiri nasıl değişir?

<!--en:9ac3789b-->
Ronald Williams bu soruyu 1992 yılında yanıtladı :cite:`Williams.1992`. Tahmin edilen güncellemenin ortalaması beklenen getirinin gradyanıdır; dolayısıyla bu tahmin stokastik gradyan yükselişidir ve Williams algoritmaya REINFORCE adını verdi. Bir epizodun getirisi ortamın etmenin bilmediği geçiş olasılıklarına bağlıdır, ancak tahmin yalnızca örneklenen epizotlara ve politikanın kendi log-olasılıklarına ihtiyaç duyar. Politikayı bir $\pi_\theta(a \mid s)$ fonksiyonu olarak yazmak :numref:`sec_qlearning` içindeki değer tablolarının bir sınırını da ortadan kaldırır. Bir tablo üzerinde açgözlü davranmak sonlu bir eylemler listesi üzerinde maksimum almayı gerektirirken parametreli bir politika bir tork veya bir belirteç dağarcığı üzerinde bir dağılım üretebilir. Bir dil modelinin sonraki belirteç dağılımına uygulanan aynı özdeşlik, tamamlanmış yanıta verilen tek bir ödülden akıl yürütme modellerini eğitir.

<!--en:5fee8714-->
Tahmin ediciyi politika gradyanına sahip en küçük problemden türetiyor ve her gradyanın tam olarak hesaplanabildiği :numref:`sec_mdp` doğrulayıcı görevi ile göl üzerinde çalıştırıyoruz. Yöntem ortalamada doğrudur, ancak her güncellemeden sonra yeni epizotlara ihtiyaç duyar ve küçük bir yığın geriye çok fazla gürültü bırakır.

<!--en:1e5b5377-->
## Politikayı Parametrelendirme

<!--en:3d1e860b-->
Gradyan yükselişi parametreleriyle düzgün biçimde değişen bir politikaya ihtiyaç duyar. Belirlenimci bir politika parçalı sabit bir argmax işlemidir: parametrelerdeki küçük bir değişiklik ya hiçbir şeyi değiştirmez ya da eylemi birden değiştirir. Stokastik bir politikanın olasılıkları ise istenildiği kadar küçük bir miktarda hareket edebilir.

<!--en:a84cd6be-->
### Softmax Tercihleri

<!--en:ad4dd53f-->
:numref:`sec_imitation` içindeki `Policy.tabular`, her durum-eylem çifti için *tercih* adı verilen bir $\theta_{s,a}$ parametresi saklar. Eylemler üzerindeki bir softmax işlemi $s$ durumundaki tercihleri olasılıklara dönüştürür:

<!--en:62e0dc01-->
Bu, girdisi bir durum indeksi olan :numref:`sec_softmax` içindeki softmax regresyonudur ve davranış klonlamanın oturttuğu politikanın aynısıdır. Sıfır tablosu tekdüze politikayı verir. $Q(s,a)$ değerinin aksine bir tercih getiri tahmini değildir; bir durumdaki her tercihe aynı sabiti eklemek politikayı değiştirmeden bırakır.

<!--en:32c59112-->
### Skor Fonksiyonu

<!--en:a2491da0-->
Softmax fonksiyonunun türevini almak kolaydır. $\log \pi_\theta(a \mid s) = \theta_{s,a} - \log \sum_{a''} e^{\theta_{s,a''}}$ olduğundan aynı durumdaki herhangi bir $a'$ eyleminin $\theta_{s,a'}$ tercihine göre türev şöyledir:

<!--en:ba65204a-->
ve diğer her durumdaki tercihlere göre türev sıfırdır. $\nabla_\theta\log\pi_\theta(a\mid s)$ vektörüne *skor fonksiyonu* denir. Sözle ifade edersek, $a$ eyleminin log-olasılığını artırmak kendi tercihini yükseltmek ve $s$ durumundaki her tercihi olasılığıyla orantılı olarak düşürmek demektir. $a$ eyleminin gösterge vektörü için $e_a$ yazarsak $s$ durumundaki skor satırı $e_a - \pi_\theta(\cdot \mid s)$ olur. Bileşenlerinin toplamı sıfırdır; dolayısıyla skorun politikayı değiştirmeden bırakan tek yön boyunca, yani $s$ durumundaki her tercihe bir sabit ekleme yönünde hiçbir bileşeni yoktur. Formülü rastgele bir tabloda `Policy.log_prob` otomatik türevine karşı denetliyoruz:

<!--en:868aa8cb-->
JAX bir modülün yerinde türevini değil bir fonksiyonun türevini alır; bu nedenle denetim tıpkı `policy_step` fonksiyonunun yaptığı gibi politika ağını `log_prob` içine geri aktarır ve ona göre `nnx.grad` alır.

<!--en:dd27cf6c-->
Kütüphanedeki `log_prob` metodunun durum 6 ve eylem 2 noktasındaki gradyanı :eqref:`eq_softmax_score` ile eşleşir ve tablonun diğer her satırında sıfırdır.

<!--en:d6236e11-->
## Politika Gradyanı

<!--en:dcef83f6-->
Beklenen getirinin gradyanı nedir ve etmenin kendi epizotlarından tahmin edilebilir mi? Yanıt tek bir durumda en sadedir ve yörüngeler için de aynı biçimi korur.

<!--en:c392d439-->
### En Küçük Durum

<!--en:74e9b017-->
$\theta_1$ ve $\theta_2$ tercihlerine sahip tek bir durumu ve iki eylemi ele alın. Eylem 1, $1$ ödül kazandırır ve eylem 2, $0$ kazandırır. $p = \pi_\theta(1)$ yazalım. Beklenen ödül $J(\theta) = p$ olur ve :eqref:`eq_softmax_score` uyarınca $\theta_1$ parametresine göre türevi $p(1 - p)$ değeridir. $p$ değerini hesaplayamadığımızı ama yalnızca eylemleri deneyebildiğimizi varsayalım. Türev yine de politikanın kendi eylemleri üzerinde bir ortalama olarak yazılabilir. Her terimi $\pi_\theta(a)$ ile çarpıp bölün:

<!--en:e1f13b10-->
Dolayısıyla örneklenen tek bir eylem, yani ödülü ile skorunun çarpımı, türevin bir tahminidir. Örnek $p$ olasılıkla ödülü $1$ ve skoru $1 - p$ olan eylem 1'dir; $1 - p$ olasılıkla ödül sıfırdır ve tahmin de sıfırdır. Ortalama türevin kendisi olan $p(1 - p)$ değeridir. İkinci moment $p(1-p)^2$ olduğundan standart sapma $(1-p)\sqrt{p(1-p)}$ olur ve bu da ortalamanın

<!--en:778347fc-->
katıdır. Ödeme yapan eylem nadir olduğunda tahmin ortalamada doğrudur ama neredeyse her tekil çekilişte işe yaramazdır: çoğunlukla sıfırdır ve ara sıra yaklaşık $1/p$ kat fazla büyüktür. $n$ bağımsız çekilişin ortalamasını almak bu oranı $\sqrt n$ değerine böler.

<!--en:0522dfdd-->
Öğrenmenin başında göl de aynı yapıya sahiptir. Tekdüze rastgele bir komut tekdüze rastgele bir hamle olduğundan tekdüze politika hem sakin hem de kaygan buzda epizotların yaklaşık $1.4\%$ kadarında hedefe ulaşır (:numref:`sec_valueiter`). Hedefi kaçıran bir epizot hiçbir şey kazanmaz. $p = 0.014$ değerinde oran $8.4$ olur ve 16 epizotluk bir yığın $(1 - 0.014)^{16} \approx 0.80$ olasılıkla hiç başarı içermez. Bu durumda beş yığından dördü sıfır tahmini verir. Bu bölümün geri kalanı iki eylemin yerine yörüngeleri koyarak aynı hesabı yürütür.

<!--en:1fe0f284-->
### Yörüngeler Üzerinde Bir Optimizasyon Problemi

<!--en:3dbf5358-->
Gölde bir epizot, ilk sonlandırıcı $s_T$ durumunda biten bir $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots, s_T)$ yörüngesidir; dolayısıyla $T$ uzunluğu rastgeledir. Her eylemi etmen ve sonraki her durumu ortam seçtiğinden bir yörüngenin olasılığı politikanın çarpanlarının, geçiş çekirdeğinin çarpanlarının ve :numref:`sec_mdp` içindeki $\mu_0$ başlangıç dağılımının çarpımıdır:

<!--en:ace8c561-->
Yalnızca politikanın çarpanları $\theta$ parametresine bağlıdır. Amaç, $R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t$ olmak üzere bu yörüngeler üzerindeki beklenen getiridir:

<!--en:e285f867-->
Göl sabit bir başlangıç durumuna sahip olduğundan :numref:`sec_valueiter` gösterimiyle $J(\theta) = V^{\pi_\theta}(s_0)$ olur. Doğrulayıcı görevinde ise $\mu_0$ dört istem üzerindeki tekdüze dağılımdır.

<!--en:32c1454d-->
### Log-Türev Hilesi

<!--en:ae8d4541-->
En küçük durumdaki adım hiç değişmeden geçerlidir. Sabit bir yörüngenin $R(\tau)$ getirisi $\theta$ parametresine bağlı değildir; yalnızca olasılığı bağlıdır. Gradyanı toplamın içine taşımak ve $P(\tau;\theta)$ ile çarpıp bölmek şunu verir:

<!--en:5647e274-->
yani,

<!--en:8b503aba-->
$\nabla \log P = \nabla P / P$ özdeşliğine *log-türev hilesi* denir. Gradyanı yeniden mevcut politikanın ürettiği ve bizim örnekleyebildiğimiz yörüngeler üzerindeki bir ortalamaya dönüştürür. Bir epizot herhangi bir adım sayısı kadar sürebildiğinden yörüngeler üzerindeki toplam sonsuzdur. Gradyanı içeri taşımaya yine de izin verilir: bir softmax politikası altında her durumun birkaç adım içinde terminal bir duruma ulaşma olasılığı pozitiftir; dolayısıyla uzun epizotlar üstel olarak nadirdir ve her adım sınırlı uzunlukta bir skor ekler.

<!--en:168894b0-->
### Geçiş Olasılıklarının Sadeleşmesi

<!--en:aaab4077-->
Gradyan hâlâ $\log P(\tau;\theta)$ terimini içerir ve $P(\tau;\theta)$ etmenin bilmediği geçiş çekirdeğini barındırır. :eqref:`eq_traj_prob` çarpımının logaritması bir toplamdır ve türev alındığında yalnızca politikanın terimleri ayakta kalır:

<!--en:44af7ec5-->
:numref:`fig_rl_trajectory_chain` çarpanlar zincirini gösterir. Başlangıç dağılımı ve çekirdek $\theta$ parametresine bağlı olmadığından logaritmalarının gradyanı sıfırdır. Çekirdek yine de hangi yörüngeleri örnekleyeceğimizi belirler, ancak tahmin edici onu hiçbir zaman hesaplamaz. Yöntemi *modelsiz* kılan şey budur ve türetimin ihtiyaç duyduğu varsayımı adlandırır: dinamikler politikanın parametrelerine bağlı olmamalıdır (alıştırma :exref:`ex_policy-gradient-parameter-dependent-dynamics` bu varsayımı kaldırır).

<!--en:4a3306a9-->
![Bir çarpanlar zinciri olarak yörünge olasılığı, $P(\tau;\theta) = \mu_0(s_0)\prod_t \pi_\theta(a_t \mid s_t)\,P(s_{t+1} \mid s_t, a_t)$. Yalnızca politika çarpanları (zincirin üstündeki mavi düğümler) $\theta$ parametresine bağlıdır. Başlangıç dağılımı ve geçiş çekirdeği (alttaki gri düğümler) bağlı değildir; bu nedenle logaritmalarının gradyanı sıfırdır ve bir yörüngenin skoru $P$ bilinmeden hesaplanabilen politika skorlarının toplamıdır.](../img/mdl-rl-trajectory-chain.svg)

<!--en:a0ec3c86-->
### REINFORCE Tahmin Edicisi

<!--en:3095db29-->
Skorların toplamını :eqref:`eq_pg_gradient` içinde yerine koymak ve beklentiyi mevcut politikadan örneklenen $n$ adet $\tau_1, \ldots, \tau_n$ yörüngesi üzerindeki bir ortalamayla değiştirmek şunu verir:

<!--en:707b56f1-->
Her yörünge aldığı her eylemin log-olasılığını kendi getirisiyle orantılı bir miktarda yukarı iter. Bu, bölümün açılışındaki tahmindir ve her terimin beklentisi $\nabla_\theta J(\theta)$ olduğundan $\hat u$ gradyanın yansız bir tahminidir. REINFORCE :cite:`Williams.1992` bir $\eta$ adım büyüklüğüyle $\theta \leftarrow \theta + \eta\, \hat u$ yükseliş adımını atar, ardından güncellenmiş politikadan yeni bir yığın örnekler. Gölde her getiri negatif olmadığından örneklenen her eylem yukarı itilir. Örneklenmeyen eylemler skorun $-\pi_\theta(\cdot\mid s)$ kısmı üzerinden olasılık kaybeder ve getirisi sıfır olan bir epizot hiçbir şeyi değiştirmez.

<!--en:25cd73a9-->
:numref:`fig_rl_score_ascent`, dört eylem üzerindeki bir softmax işleminin eğri olarak gösteremeyeceği sürekli eylemli tek adımlık bir problem için bir adımı çizer. Politika, ortalamaya göre skoru $a - \mu$ olan bir $\mathcal{N}(a; \mu, 1)$ Gauss dağılımıdır. Bir epizot tek bir $a$ eylemidir, dolayısıyla $R(a)$ getirisi o eylemin ödülüdür ve adım $\mu \leftarrow \mu + \eta\, \frac{1}{n}\sum_i R(a_i)(a_i - \mu)$ biçimini alır: ortalama en çok ödeme yapan örneklenmiş eylemlere doğru hareket eder. On iki örnek tam gradyanın $0.52$ vereceği yerde onu $0.32$ noktasına taşır.

<!--en:0668dbbe-->
![Tek adımlık bir problem üzerinde bir REINFORCE adımı. Politika $\mu = 0$ ile $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$ ve ödül $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ olduğundan beklenen ödül $J = 0.92$ ve tam gradyan $\mathrm{d}J/\mathrm{d}\mu = 0.52$ olur. (a) Örneklenen on iki eylemin her biri ödülleriyle ağırlıklandırılmış olarak kendi log-olasılığını yukarı iter; tüm ödüller pozitif olduğundan her ok yukarı bakar. (b) $\eta = 1$ ile $\mu \leftarrow \mu + \eta\,\frac{1}{12}\sum_i R(a_i)(a_i - \mu)$ adımı ortalamayı daha yüksek ödüllü eylemlere doğru $0$ noktasından $0.32$ noktasına taşır; tam gradyan onu $0.52$ noktasına taşırdı.](../img/mdl-rl-score-ascent.svg)

<!--en:7130dbbc-->
## Sürekli Örnekler Üzerinde REINFORCE

<!--en:27b4451a-->
Doğrulayıcı görevi epizot başına tek bir adıma sahiptir ve hiç geçiş içermez; dolayısıyla her büyüklük tam olarak hesaplanabilir. Göl ise birden çok adımlı epizotlara ve güncellemenin hiç okumadığı bir geçiş çekirdeğine sahiptir.

<!--en:b5194d2b-->
### Doğrulayıcı Görevi

<!--en:42eabb80-->
:numref:`sec_mdp` içindeki doğrulayıcı görevi dört aritmetik $x$ isteminden ve tümünün paylaştığı dokuz aday $y$ yanıtından oluşur. Politika istem başına bir tercih satırı içeren bir $\theta$ tablosudur, $\pi_\theta(y \mid x)$ ifadesi $x$ satırının softmax çıktısıdır ve doğrulayıcı doğru yanıt için $r(x, y) = 1$, aksi halde $0$ öder. Bir yörünge hiç çekirdek içermeyen ve olasılığı $\mu_0(x)\,\pi_\theta(y \mid x)$ olan tek bir istem yanıtıdır. $\theta$ tablosunun $x$ satırı yalnızca $x$ isteminin beklenen puanını, yani $J_x(\theta) = \sum_y \pi_\theta(y \mid x)\, r(x, y)$ büyüklüğünü etkiler ve durumun yerine istemi koyarak :eqref:`eq_softmax_score` uyarınca tam gradyanı dokuz terimli bir toplamdır:

<!--en:47445218-->
REINFORCE bu toplamı örneklenen $K$ yanıt üzerindeki bir ortalamayla değiştirir. `verifier_step` her istem için $K$ yanıt örnekler, `weighting` fonksiyonuyla bunların ödüllerini ağırlıklara dönüştürür ve $\theta$ satırını `lr` $= \eta$ çarpı $K$ skorun ağırlıklı ortalaması kadar hareket ettirir. `weighting = lambda r: r` ile ağırlıklar ödüllerin kendisidir ve adım :eqref:`eq_reinforce` olur; :numref:`sec_baselines` başka ağırlıklandırmalar aktarır. Denetleyici `reward` argümanıdır, dolayısıyla aynı adım farklı bir doğrulayıcıya karşı da eğitim yapabilir.

<!--en:4237cb5f-->
Tam eşleşme doğrulayıcısı yalnızca doğru $y^*$ yanıtına ödeme yapar; bu nedenle $x$ istemi için tahmin, $c$ sayısı $K$ yanıt içindeki doğru yanıtları saymak üzere $\frac{c}{K}\big(e_{y^*} - \pi_\theta(\cdot \mid x)\big)$ olur. $c$ sayımı $p = \pi_\theta(y^* \mid x)$ başarı olasılıklı binom dağılımına sahiptir; dolayısıyla tahmin tam gradyan olan $p\,(e_{y^*} - \pi_\theta(\cdot\mid x))$ ortalamasına ve $\sqrt{(1-p)/(Kp)}$ göreli standart sapmasına, yani en küçük durumdaki oranın $\sqrt K$ değerine bölünmüş haline sahiptir. Referans tabloda yanıtlanabilir iki istem üzerinde $p \approx 1/8$ olduğundan $K = 16$ büyüklüğündeki bir grup gradyan uzunluğunun yaklaşık $0.66$ katı kadar sapmalıdır.

<!--en:22a2b4d7-->
Sıradaki hücre bu öngörüyü denetler. Referans tabloda 10 000 tahmin çeker (`lr=1.0` ile adım eksi $\theta$ tahminin kendisidir) ve $\eta = 2$ ile bir adım atar:

<!--en:80aadcfb-->
Tek bir tahmin öngörüldüğü gibi gradyan uzunluğunun $0.66$ katı kadar sapar. $M$ tahminin ortalamasının hatası $M$ büyüdükçe ortalamada $0.66/\sqrt M$ gibi düşmeyi sürdürür ve hiçbir taban göstermez: tahmin edici yansızdır. Her tahmin yanıtlanabilir istem başına bir binom sayımına karşılık geldiğinden tek bir ortalama bu hızın oldukça altına veya yaklaşık iki kat üzerine düşebilir. Yanıtlanabilir her istemde grupların yaklaşık $12\%$ kadarı hiç doğru yanıt içermez, $(7/8)^{16} \approx 0.12$, ve hiçbir katkı yapmaz. Hiçbir adayın doğrulayıcıyı geçemediği `8*8` ve `9*9` istemlerinde her grup boştur: hiçbir yanıtın çözemediği bir istem için ne kadar örnekleme yapılırsa yapılsın gradyan üretilemez. $\eta = 2$ ile bir tam adım başarıyı $0.062$ değerinden $0.077$ değerine yükseltir ve örneklenmiş bir adım ortancada yaklaşık aynı ölçüde başarılı olur. Örneklenmiş bir adım bu görevde başarıyı hiçbir zaman düşürmez, çünkü ağırlıklandırılan tek skor doğru yanıtın skorudur.

<!--en:453924d2-->
### Göl

<!--en:4e0afc88-->
Gölde bir epizot birkaç adımdan oluşur ve çekirdek devreye girer. Önceki bölümlerdeki kaygan buz yerine her komutun etmeni amaçlandığı gibi hareket ettirdiği sakin gölü kullanıyoruz. Bunun nedeni tek bir epizodun tek bir eylem hakkında ne kadar şey söylediğidir. Tekdüze başlangıçta her iki harita da aynı yürüyüşü ve yaklaşık $1.4\%$ düzeyindeki aynı başarı olasılığını verir. Ancak kaygan buzda bir komut etmeni her biri $1/3$ olasılıkla kendi yönünde veya iki dik yönden birinde hareket ettirir; dolayısıyla denetlediği tek şey etmenin ters yöne hareket etmemesidir. Tekdüze başlangıçta bu durum kaygan buzdaki tam gradyanı sakin buzdakinin üçte biri uzunluğuna indirirken tek epizotluk bir tahminin gürültüsü yaklaşık aynı kalır; bu nedenle aynı kesinlik için yığının dokuz kat daha büyük olması gerekir (alıştırma :exref:`ex_policy-gradient-theorem-table` bu çarpanı türetir).

<!--en:f8eaf0dd-->
Politika iyileştikçe fark açılır: kaygan buzdaki başarılı epizotlar altı yerine onlarca adım sürer, böylece her başarı çok daha fazla eylem arasında paylaşılır ve $\gamma^{T-1}$ ile iskontolanır. REINFORCE kaygan buzda da öğrenir ama yavaşça öğrenir (alıştırma :exref:`ex_policy-gradient-softmax-plateaus`).

<!--en:f45789b7-->
Bu harita için Gymnasium'un varsayılan 100 adımlık sınırını kaldırıyoruz. :eqref:`eq_pg_objective` amacı eksiksiz epizotlar üzerinde tanımlanmıştır ve kesilen bir epizodun ödüllerinin toplamı onun getirisi değildir (:numref:`sec_mdp`). Bir softmax politikası her eyleme pozitif olasılık verdiğinden bu haritada her epizot bir olasılıkla sona erer ve 10 000 adımlık üst sınır bu çalıştırmaların ürettiği tüm epizotların çok üzerinde kalan bir güvenlik önlemidir:

<!--en:acee10d6-->
`Batch`, birkaç epizodun geçişlerini her epizodun son adımının bir sonrasını gösteren indeksle birlikte düz dizilerde saklar. `episode_returns` her epizot için $R(\tau)$ değerini hesaplar ve `per_step` epizot başına bir değeri o epizodun adımları boyunca tekrarlayarak bir getiriyi kendi eylemlerinin her birinin ağırlığına dönüştürür. Kapsayıcı ayrıca sonraki durumu ve *kesilmiş* durumu değil yalnızca *sonlanmış* durumu işaretleyen bir `term` bayrağını kaydeder: :numref:`sec_mdp` kuralı uyarınca kesilen bir epizot terminal bir duruma ulaşmaz. Buradaki her göl epizodu sonlandığından bayrak yalnızca epizotlar kesildiğinde önem kazanır.

<!--en:5ac47bc4-->
`rollout` bir yığını doldurur. :numref:`sec_valueiter` içindeki `evaluate` eylem protokolü olan `policy(obs, rng) -> action` fonksiyonu biçiminde yazılmış herhangi bir politikayla eksiksiz epizotlar oynatır ve her adımın durumunu, eylemini, ödülünü, sonraki durumunu ve sonlanma bayrağını sona ekler. Etmenin tüm rastgeleliği `rng` NumPy üretecinden geldiğinden tohum örneklenen her epizodu sabitler.

<!--en:90526c54-->
Eğitim döngüsü, bir yığının $N$ adımı üzerinde $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ amacında bir optimize edici adımı atan :numref:`sec_imitation` içindeki `policy_step` fonksiyonunu yeniden kullanır. Davranış klonlama $w_t = 1$ aktarmıştı; REINFORCE ise $t$ adımını içeren epizodun getirisini aktarır. `policy_step` içeride bu toplamın negatifini, yani değeri politikanın ne kadar iyi başarım gösterdiği hakkında hiçbir şey söylemeyen bir *vekil kaybı* en aza indirir; yalnızca mevcut $\theta$ noktasındaki gradyanı, yani tahmin önemlidir.

<!--en:7d7ef581-->
İki ayrıntı :eqref:`eq_reinforce` ifadesinden farklıdır. İlk olarak `policy_step`, $n$ epizot sayısı yerine $N$ adım sayısına böler; bu da tahmini yığından yığına değişen bir çarpan olan yığının ortalama epizot uzunluğuna böler. İkinci olarak optimize edici yalın $\theta \leftarrow \theta + \eta\hat u$ adımı değil, `Policy.tabular` içindeki $0.1$ öğrenme oranına sahip Adam optimize edicisidir. Bir eylemin olasılığının küçük olduğu her yerde yalın yükseliş sürünerek ilerler, çünkü :eqref:`eq_softmax_score` uyarınca tercihinin gradyanı o olasılığı bir çarpan olarak taşır; oysa Adam her koordinatı yaklaşık öğrenme oranı kadar hareket ettirir (alıştırma :exref:`ex_policy-gradient-softmax-plateaus` ikisini karşılaştırır). Döngü yeni bir yığın toplar, her adımı kendi epizodunun getirisiyle ağırlıklandırır, bir adım atar ve yığının ortalama getirisini ve adım sayısını üretir:

<!--en:41092905-->
Tekdüze politikadan her biri kendi tohumuna sahip on iki etmen eğitiyor ve $J(\theta)$ büyüklüğünün bir tahmini olan her eğitim yığınının ortalama getirisini altı adımlık bir yolun $\gamma^5 \approx 0.774$ tavanına karşı çiziyoruz:

<!--en:10013f4a-->
Grafik en yavaştan en hızlıya uzanan bir bantla birlikte on iki çalıştırmanın ortancasını gösterir. En küçük durumun öngördüğü üzere erken yığınların çoğu hiç başarı içermeyip sıfır tahmini verdiğinden ortanca yatay başlar. Bir yığın başarılı olur olmaz eylemleri daha olası hale gelir, başarılar sıklaşır ve ortalama getiri hızla yükselir. Her çalıştırma birkaç düzine güncelleme içinde kesikli tavana yaklaşır ve politika hâlâ stokastik olup bazen en kısa yoldan ayrıldığı için tavanın biraz altında kalır. Sıradaki hücre her hücredeki en olası eylem ve olasılığıyla birlikte ilk etmenin öğrendiği politikayı gösterir:

<!--en:d00085a8-->
Politika ilk başarılı olan epizotların seçtiği hedefe giden üç en kısa yoldan biri üzerinde yoğunlaşır. Delikler ve hedef tekdüze kalır, çünkü oralarda hiçbir zaman eylem alınmaz. Seçilen yolun dışındaki hücreler içlerinden geçen erken başarılı epizotlardan aldıkları tercihlerin çoğunu korur. Yalnızca bir epizot yolunu şaşırıp içlerinden geçtiğinde değişir; yol sağlamlaştıkça bu durum da nadirleşir ve ziyaretler arasında Adam'ın momentumu son değişimi birkaç düzine güncelleme boyunca sürdürür, ardından hücreler oldukları yerde kalır. Bu döngüdeki hiçbir şey geçiş çekirdeğini hesaplamadı: `rollout` benzeticinin örneklediği sonraki durumları kaydetti ve güncelleme yalnızca durumları, eylemleri ve getirileri okudu. Bu, hiç çekirdeği olmayan doğrulayıcı görevinin gösteremediği, iş başındaki :numref:`subsec_pg-cancellation` sadeleşmesidir.

<!--en:33fb9e4b-->
## Politika Gradyanı Teoremi

<!--en:c978f12f-->
REINFORCE her eylemin skorunu, eylem alınmadan önce gelmiş ödüller dahil olmak üzere tüm yörüngenin getirisiyle ağırlıklandırır. Bir eylem halihazırda toplanmış ödülleri etkileyemez, bu nedenle o ödüller ortalamada hiçbir katkı yapmamalıdır. Politika gradyanı teoremi :cite:`Sutton.McAllester.Singh.ea.2000` bunu kesinleştirir ve gradyanı tüm yörüngeler yerine politikanın ziyaret ettiği durumlar üzerindeki bir ortalama olarak yeniden yazar. Teoremi ifade etmek için $s_t$ her $t$ için tanımlı olsun diye epizot bittikten sonra zincirin sıfır ödülle terminal durumunda kaldığını varsayalım. $\pi_\theta$ altında $s_t$ dağılımı için $d^{\pi_\theta}_t(s) = \Pr(s_t = s)$ ve zaman üzerindeki iskontolu ortalaması olan *iskontolu durum doluluğu dağılımı* için

<!--en:22311afe-->
yazalım. $1-\gamma$ çarpanı $\gamma^t$ ağırlıklarının toplamını bir yapar; dolayısıyla $d^{\pi_\theta}_\gamma$ durumlar üzerinde bir olasılık dağılımıdır.

<!--en:fa871d2e-->
### İfade ve İspat

<!--en:25143585-->
**Önerme (politika gradyanı teoremi).** *$J(\theta) = \mathbb{E}_{s_0 \sim \mu_0} [V^{\pi_\theta}(s_0)]$ amacı için,*

<!--en:8d37cafc-->
**İspat.** :eqref:`eq_pg_gradient` ve sadeleşme uyarınca $\nabla_\theta J = \mathbb{E}\big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, R(\tau)\big]$ olur. Her $t$ adımında getiriyi $t$ öncesindeki ödüller ve $t$ adımından itibaren olan ödüller olarak ikiye ayırın. Etmen $s_t$ durumunda durduğunda $a_t$ henüz çekilmemişken $t$ öncesindeki ödüller sabittir ve $s_t$ verildiğinde $a_t$ skorunun ortalaması sıfırdır: $\sum_a \pi_\theta(a \mid s)\nabla_\theta \log\pi_\theta(a\mid s) = \sum_a \nabla_\theta \pi_\theta(a\mid s) = \nabla_\theta 1 = 0$. Dolayısıyla önceki ödüller sıfır katkı yapar. $t$ adımından itibaren olan ödüller için $(s_t, a_t)$ üzerine koşullandırın: Markov özelliği uyarınca beklenen iskontolu toplamları $\gamma^t Q^{\pi_\theta}(s_t, a_t)$ olur. Bu ilk biçimi verir. İkinci biçim için $t$ üzerindeki toplamı ziyaret edilen duruma göre gruplayın: herhangi bir $f$ fonksiyonu için $\mathbb{E}\big[\sum_t \gamma^t f(s_t, a_t)\big] = \sum_s \sum_t \gamma^t d^{\pi_\theta}_t(s)\ \mathbb{E}_{a \sim \pi_\theta(\cdot\mid s)} f(s, a)$ yazıp $d^{\pi_\theta}_\gamma$ tanımını yerine koyun. Terminal durumlarda $Q^{\pi_\theta} = 0$ olduğundan bir epizodun bitişinden sonraki adımlar hiçbir katkı yapmaz. $\blacksquare$

<!--en:a089e776-->
### Sonuçlar

<!--en:ab46ed47-->
Teoremin üç sonucu vardır. İlk olarak $t$ zamanındaki skor yalnızca $t$ adımından itibaren olan ödüllere ihtiyaç duyar; çünkü ispat önceki ödülleri sıfır ortalamalı gürültü olarak kaldırmıştır, dolayısıyla onları atan bir tahmin edici aynı ortalamaya ve genellikle daha az gürültüye sahiptir. İkinci olarak gradyan, politikanın durumları ne kadar sık ve ne kadar erken ziyaret ettiğiyle ağırlıklandırılmış olarak ziyaret ettiği durumlar üzerindeki bir ortalamadır; bu nedenle politikanın nadiren ulaştığı bir durum çok az gradyan alır ve onu hiç ziyaret etmeyen bir yığın satırına tam olarak sıfır tahmini verir; yukarıda öğrenilen yolun dışındaki hücrelerin neredeyse hiç değişmemesinin nedeni budur. Üçüncü olarak birçok gerçekleştirim ilk biçimdeki $\gamma^t$ çarpanını atar. Bu işlem $d^{\pi_\theta}_\gamma$ dağılımını durumların iskontosuz ziyaretiyle değiştirir, geç ziyaret edilen durumların göreli ağırlığını farklılaştırır ve genel durumda herhangi bir amacın gradyanı olmayan bir güncelleme verir :cite:`Nota.Thomas.2020`. Alıştırma :exref:`ex_policy-gradient-discount-that-implementations-drop` aradaki farkı inceler.

<!--en:7ccd180d-->
## Maliyetler ve Sınırlılıklar

<!--en:b0b86ca3-->
### Politika İçi Veri Gereksinimi

<!--en:ab017358-->
:eqref:`eq_reinforce` tahmin edicisi *mevcut* politikadan çekilen yörüngelerin ortalamasını alır. Tek bir güncellemeden sonra parametreler değişmiştir ve halihazırda toplanmış yörüngeler artık $P(\tau;\theta)$ dağılımını izlemez. Bu gereksinime sahip yöntemlere *politika içi* denir ve her güncelleme için yeni bir yığın toplarlar. Q-öğrenmesi ise *politika dışıdır*: güncellemesi herhangi bir davranış politikasının ürettiği geçişlerden açgözlü politika hakkında öğrenir (:numref:`sec_qlearning`). REINFORCE yönteminin kullandığı verileri ortam adımı cinsinden sayıyoruz:

<!--en:c49c7657-->
Yığın ortalaması tavanın yaklaşık $90\%$ kadarı olan $0.7$ değerine ilk kez 25 ila 50 güncelleme sonrasında, yani 3000 ila 7000 ortam adımında ulaşır. 256 güncellemelik tam çalıştırma yaklaşık 27 000 adım kullanır, çünkü politika iyileşmeyi durdurduktan çok sonra bile her güncelleme yeni bir yığın toplamayı sürdürür. Aynı harita üzerinde $\alpha = 0.9$ ile tablosal Q-öğrenmesi neredeyse her çalıştırmada hedefe ulaşan bir açgözlü tablo bulmuş ve tüm çalıştırma yaklaşık 3500 adım sürmüştü (:numref:`sec_qlearning`). Bir yığını birkaç güncelleme boyunca yeniden kullanmak akla gelen ilk çözümdür ve bir düzeltme olmadan geçersizdir (alıştırma :exref:`ex_policy-gradient-breaking-policy-rule-purpose`).

<!--en:f19bfe1b-->
### Yansızlık ve Varyans

<!--en:47ab1d45-->
Doğrulayıcı görevi gibi göl de modeli bilindiği için tam gradyana karşı bir denetime olanak tanır. :numref:`sec_valueiter` içinde bir politikanın değeri, $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ ve $r_\pi(s) = \sum_a \pi(a \mid s)\, r(s, a)$ olmak üzere $V^\pi = r_\pi + \gamma P_\pi V^\pi$ doğrusal sistemini çözmüştü. Dolayısıyla amaç şudur:

<!--en:996939ee-->
$P_{\pi_\theta}$ ve $r_{\pi_\theta}$ içindeki her eleman $\theta$ parametresinin düzgün bir fonksiyonudur; bu nedenle doğrusal çözüm üzerinden otomatik türev almak tam $\nabla_\theta J$ gradyanını verir. `TabularMDP.from_gym` içinde delikler ve hedef sıfır ödüllü yutucu durumlar olduğundan çözüm sonlanmayı hesaba katar. O zamana kadar tırmanmaya başlamış olan tohum 3 çalıştırmasının 16 güncellemesinden sonra bir `probe` politikasını donduruyoruz:

<!--en:4c00875a-->
`policy_objective`, bir tercih tablosundan, bir `P[s, a, s']` çekirdeğinden ve `r[s, a]` ödüllerinden :eqref:`eq_pg_exact_objective` uyarınca $J(\theta)$ değerini hesaplar ve çerçevenin `grad` dönüşümü çözüm üzerinden bunun türevini alır. Yoklama noktasında $J$ amacını ve tam gradyanını hesaplıyoruz:

<!--en:05409cb8-->
Yoklama politikası tekdüze politika ile tavan arasında yarı yolda yer alır. Şimdi $\theta$ parametresini sabit tutun ve tahmin ediciyi birçok kez çekin. `tabular_score`, bir yığının ağırlıklı $w_t\,(e_{a_t} - \pi_\theta(\cdot \mid s_t))$ skorlarını :eqref:`eq_softmax_score` uyarınca her birini kendi durumunun satırına gelecek biçimde toplar. `reinforce_estimate`, tıpkı `verifier_step` fonksiyonunun yaptığı gibi bununla :eqref:`eq_reinforce` ifadesinin bir çekilişini hesaplar: her adım kendi epizodunun getirisiyle ağırlıklandırılır ve toplam $n$ sayısına bölünür. Her $n$ yığın büyüklüğü için elli tahmin çekiyor ve $\|\nabla_\theta J\|$ normuna göre üç sayı yazdırıyoruz: tek bir çekilişin kök ortalama kare hatası, elli çekilişin ortalamasının hatası ve yansız bir tahmin edicinin o ortalamada bırakacağı hata, yani ilk sayının $\sqrt{50}$ değerine bölümü:

<!--en:df10ab1e-->
$n = 4$ değerinde tek bir çekiliş tahmin ettiği gradyanın uzunluğunun üç katından fazla sapar ve yığındaki hiçbir epizot hedefe ulaşmadığı için bazı çekilişler sıfır olabilir. $n$ her dört katına çıktığında hata yarıya iner; bu da en küçük durumun $1/\sqrt n$ yasasıdır. Her $n$ değerinde elli çekilişin ortalaması yaklaşık yansız bir tahmin edicinin sapacağı kadar sapar, dolayısıyla sınama hiçbir yanlılık bulmaz; alıştırma :exref:`ex_policy-gradient-testing-unbiasedness` küçük bir yanlılığın görünür hale geleceği çok daha fazla çekilişe çıkar.

<!--en:f82d046d-->
### Platolar ve Yakınsama

<!--en:6430a96e-->
Amaç $\theta$ cinsinden içbükey değildir. Daha en küçük durumda bile $J = p$, iki ucunda da yatay olan $\theta_1 - \theta_2$ farkının bir lojistik fonksiyonudur. İçbükey olmayan bir fonksiyon üzerinde gradyan yükselişi genel olarak zayıf bir durağan noktada durabilir. Tablosal softmax politikası içinse duramaz: hiçbir en iyi altı durağan nokta yoktur ve başlangıç dağılımı her duruma pozitif olasılık verdiğinde yeterince küçük bir adımla tam gradyan yükselişi en iyi bir politikaya yakınsar :cite:`Agarwal.Kakade.Lee.ea.2021,Mei.Xiao.Szepesvari.ea.2020`. Yakınsama yine de yavaş olabilir. Bir durumda daha iyi olan eylem küçük olasılığa sahip olduğunda tercihinin gradyanı o olasılığı bir çarpan olarak taşır; bu yüzden yükseliş bir plato boyunca ağır ağır ilerler ve tam softmax yükselişinin durum sayısında üstel sayıda adıma ihtiyaç duyduğu MDP'ler vardır :cite:`Li.Wei.Chi.ea.2021`.

<!--en:ad72a7f9-->
Sabit adım büyüklüklü örneklenmiş güncellemeler ikinci bir risk ekler. Birkaç şanslı yığın bir durumdaki politikayı daha kötü bir eylem üzerinde neredeyse belirlenimci hale getirebilir; bundan sonra seçimi geri alacak gradyan çok küçüktür ve çalıştırma uzun süre bu karara bağlı kalır :cite:`Mei.Dai.Xiao.ea.2021`. Sakin gölde on iki çalıştırmanın tümü tavanın yüzde birkaç yakınında bitti; kaygan buzda aynı reçete tohumdan tohuma farklı düzeylerde, bazıları en iyi değerin oldukça altında karar kılar ve alıştırma :exref:`ex_policy-gradient-softmax-plateaus` bunun nedenini bulur.

<!--en:d8e2142c-->
Artık bir model, bir uzman veya bir değerler tablosu olmadan yalnızca kendi epizotlarından ve ödüllerinden bir politikayı iyileştirebiliyoruz ve doğrulayıcı görevinde aynı güncelleme şimdiden bir dil modelinin eğitim sonrası biçimini taşıyor: bir yanıt bir yörüngedir ve ödülü en sonda gelir. Tahmin ortalamada doğrudur, ancak yoklama politikasında yığın başına dört epizotla tek bir çekiliş gradyan uzunluğunun üç katından fazla sapar ve başarısız olan her epizot sıfır katkı yapar. :numref:`sec_baselines` ortalamayı oynatmadan bu gürültünün ne kadarının kaldırılabileceğini sorar.

<!--en:30ac03ff-->
## Özet

<!--en:9ebc28cf-->
Politika gradyanı yöntemleri parametreli bir $\pi_\theta$ politikasını beklenen $J(\theta)$ getirisi üzerinde doğrudan gradyan yükselişiyle iyileştirir. Log-türev hilesi $\nabla_\theta J$ gradyanını politikanın kendi yörüngeleri üzerinde getiri çarpı yörünge skorunun bir ortalaması olarak yazar ve geçiş çekirdeği skordan düşer; böylece gradyan bir model olmadan örneklenen epizotlardan tahmin edilebilir. REINFORCE her eylemin skorunu kendi epizodunun getirisiyle ağırlıklandırır; bu işlem birim ağırlıkların yerini getirilerin aldığı davranış klonlama güncellemesidir. Doğrulayıcı görevinde ve sakin gölde tahmin ortalamada tam gradyanla eşleşir, ancak gölde küçük bir yığın gradyan uzunluğunun birkaç katı kadar sapar ve hata yalnızca $1/\sqrt n$ hızında küçülür. Politika gradyanı teoremi bir eylemden önce toplanan ödüllerin yalnızca gürültü kattığını gösterir; her güncelleme mevcut politikadan yeni bir yığına ihtiyaç duyar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:87bbf6a5-->
1. **Parametreye bağlı dinamikler.** :numref:`subsec_pg-cancellation` türetimi geçiş olasılıklarının $\theta$ parametresine bağlı olmadığını varsayar. Bir öğeyi daha sık gören kullanıcılar ona daha az tıkladığında bir öneri sistemi bu varsayımı ihlal eder.
    1. Dinamiklerin $P_\theta(s_{t+1} \mid s_t, a_t)$ olduğunu varsayın. $\nabla_\theta \log P(\tau; \theta)$ türetimini tekrarlayın ve artık sıfırlanmayan terimi belirtin. Bunu hesaplamak için etmenin neyi bilmesi gerekirdi?
    1. Tek adımlık bir modelde öneri sistemi $\sigma$ lojistik fonksiyon olmak üzere öğe 1'i $\pi_\theta(1) = \sigma(\theta)$ olasılıkla, aksi halde öğe 0'ı gösterir. Gösterilen bir öğe 1, $1 - \sigma(\theta)$ olasılıkla tıklanır, öğe 0 hiçbir zaman tıklanmaz ve bir tıklama $1$ ödül kazandırır. $J(\theta)$ ve $\mathrm{d}J/\mathrm{d}\theta$ ifadelerini hesaplayın. Türevi bu terimi atan :eqref:`eq_reinforce` REINFORCE tahmininin beklentisiyle karşılaştırın. İkisinin her biriyle yalın gradyan yükselişi nereye yakınsar?
   :exlabel:`ex_policy-gradient-parameter-dependent-dynamics`

<!--en:a1353787-->
1. [code] **Seyrek ödüller.** Metindeki en küçük durum tek duruma, iki eyleme, eylem 1 için $1$ ve eylem 2 için $0$ ödülüne ve $p = \pi_\theta(1)$ olasılığına sahiptir; tek örnekli bir tahmin ortalamasının $\sqrt{(1-p)/p}$ katı standart sapmaya sahiptir. Gölde buna karşılık gelen büyüklük, :numref:`subsec_vi_slippery_ice` içinde $\gamma = 1$ noktasında politika değerlendirmeyle hesaplanan tekdüze politikanın bir epizodunun hedefe ulaşma olasılığı $p_0 \approx 0.014$ değeridir.
    1. Hiç başarı içermeyen bir yığın sıfır tahmini verir ve `policy_step` bu durumda sıfır tablosunu değiştirmeden bırakır; dolayısıyla politika ilk başarıya kadar tekdüze kalır. Sıfırdan farklı ilk tahmine kadarki ve o tahmin dahil güncelleme sayısı hangi dağılımı izler ve 16 epizotluk yığınlar için ortalaması nedir? On iki eğitim çalıştırmasının her biri için bu sayıyı kaydedin ve hem öngörüyle hem de eğitim eğrisinin yatay başlangıcıyla karşılaştırın.
    1. $n$ bağımsız tek örnekli tahminin ortalamasının kendi ortalamasının $\sqrt{(1-p)/(np)}$ katı standart sapmaya sahip olduğunu gösterin. $p = p_0$ noktasında standart sapmayı ortalamaya eşitlemek için yığın başına kaç epizot gerekir? Eğitim başarı olasılığını yükselttikçe bu yanıt nasıl değişir?
   :exlabel:`ex_policy-gradient-sparse-rewards`

<!--en:294f3897-->
1. [code] **Tabloda teorem.** ● Tablosal softmax politikası için :eqref:`eq_pg_theorem` içinde $d^{\pi_\theta}_\gamma = (1 - \gamma)\rho_\gamma$ olacak biçimde $s$ durumuna yapılan iskontolu ziyaret sayısı olarak $\rho_\gamma(s) = \sum_{t \geq 0} \gamma^t d^{\pi_\theta}_t(s)$ yazın.
    1. :eqref:`eq_pg_theorem` içindeki doluluk biçimini :eqref:`eq_softmax_score` ile birleştirerek şunu gösterin:
       $$\frac{\partial J}{\partial \theta_{s,a'}} = \rho_\gamma(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big).$$
    1. :numref:`sec_valueiter` içindeki problem :exref:`ex_value-iter-linear-system` b şıkkına göre $\rho_\gamma^\top$, $(I - \gamma P_{\pi_\theta})^{-1}$ matrisinin $s_0$ durumuna ait satırıdır. `mdp.P` ve `mdp.r` ile doğrusal çözümler yaparak `probe` parametrelerinde $\rho_\gamma$, $V^{\pi_\theta}$ ve $Q^{\pi_\theta}$ büyüklüklerini hesaplayın, formülü birleştirin ve sonucu `g_exact` ile karşılaştırın.
    1. Kaygan buzda bir $a$ komutu etmeni her biri $1/3$ olasılıkla $a$ yönünde veya iki dik yönden birinde hareket ettirir. Tekdüze politikada her iki haritanın aynı zinciri, dolayısıyla aynı $\rho_\gamma$ ve $V$ değerlerini doğurduğunu ve kaygan $Q(s, a)$ fonksiyonunun $\bar a$, $a$ komutunun zıt komutu olmak üzere $Q_\textrm{slip}(s,a) - V(s) =
       -\tfrac{1}{3}\big(Q_\textrm{calm}(s, \bar a) - V(s)\big)$ bağıntısını sağladığını gösterin. Buradan $\theta = 0$ noktasındaki tam gradyanın kaygan buzda üçte bir uzunlukta olduğu sonucuna varın ve bunu her iki geçiş tablosunda `policy_objective` ile kontrol edin.
   :exlabel:`ex_policy-gradient-theorem-table`

<!--en:695b3000-->
1. [code] **Bir yığını yeniden kullanma.** ● `train_reinforce_tabular` fonksiyonunu $k \in \{1, 2, 5, 20\}$ için herhangi bir düzeltme yapmadan her yığın üzerinde `policy_step` çağrısını $k$ kez yapacak biçimde değiştirin. Yığını toplayan parametreler için $\theta_\textrm{old}$ yazın.
    1. Sakin gölde yığın ortalama getirisini ve $k$. adımdan sonra $\pi_\theta(a_t \mid s_t) / \pi_{\theta_\textrm{old}}(a_t \mid s_t)$ oranının yığın üzerindeki ortalamasını ve maksimumunu kaydedin; `log_prob_np` her iki politikayı da hesaplar. Yığın ortalama getirisi $0.7$ değerine ulaşmadan önce her $k$ değeri kaç ortam adımına ihtiyaç duyar ve oran ne kadar büyür?
    1. $k$ büyüdükçe adımlar, $w_t$ değerinin $t$ adımını içeren epizodun getirisi olduğu sabit yığın üzerindeki $\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ vekil amacının bir maksimize edicisine yaklaşır. Maksimize eden tablosal politikayı kapalı biçimde bulun ve a şıkkının sonucunu açıklamak için bunu kullanın.
    1. Kaygan geçiş tablosundan :eqref:`eq_pg_exact_objective` ile hesaplanan son $J(\theta)$ değerine göre kaygan haritada (`is_slippery=True`) $k = 1$ ile $k = 20$ ayarlarını karşılaştırın. Her çalıştırma birkaç saniye sürer. Sakin gölden farkını b şıkkındaki kapalı biçimle açıklayın.
   :exlabel:`ex_policy-gradient-breaking-policy-rule-purpose`

<!--en:1c0a1669-->
1. [code] **Yansızlığı sınama.** ● Metindeki elli çekilişlik sınama elli çekilişin gürültüsünden daha küçük bir yanlılığı ortaya çıkaramaz. Daha keskin bir sınama $M$ tahminin ortalamasını alır: yansız bir tahmin edici için ortalamanın hatası $M$ büyüdükçe küçülmeyi sürdürürken yanlı bir tahmin edicide yanlılık düzeyinde yataylaşır.
    1. `probe` parametrelerinde $n = 1$ değerinde `reinforce_estimate` ile $M = 25{,}600$ tahmin çekin. Süregelen ortalamanın $\|$`g_exact`$\|$ normuna göre hatasını logaritmik eksenlerde $M$ sayısına karşı çizin. Eğrinin eğimini açıklayın.
    1. `rollout` fonksiyonunun bazı epizotları kesmeyle bitirmesi için `max_episode_steps` değeri $20$ ve $10$ düzeyine düşürülerek yeniden kurulmuş ve `reinforce_estimate` içine aktarılmış bir ortamla ölçümü tekrarlayın. Her eğri hangi düzeyde karar kılar? Kesilmiş tahminler hangi amacın gradyanının yansız tahminleridir?
   :exlabel:`ex_policy-gradient-testing-unbiasedness`

<!--en:3ea06591-->
1. **Softmax platoları.** ● Daha iyi olan eylemin $1/(1 + e^L)$ olasılıkla başlaması için ödülleri $1$ ve $0$, başlangıç tercihleri ise $L > 0$ olmak üzere $\theta = (0, L)$ olan tek durumlu ve iki eylemli bir problemi ele alın. Bu, en küçük biçimiyle :numref:`subsec_pg-nonconcavity` içindeki platodur.
    1. $\sigma$ lojistik fonksiyon olmak üzere $J$ amacının $\theta$ parametresine yalnızca $x = \theta_1 - \theta_2$ üzerinden $J = \sigma(x)$ biçiminde bağlı olduğunu gösterin. Buradan $J$ fonksiyonunun içbükey olmadığı sonucuna varın.
    1. $\eta$ adım büyüklüğüyle bir yalın gradyan yükselişi adımının $x$ değerini $2\eta\, \sigma(x)(1 - \sigma(x))$ kadar artırdığını gösterin. Bunu bir diferansiyel denklem olarak ele alın ve $L$ büyük olduğunda $x = -L$ noktasından $\pi_\theta(1) = 1/2$ düzeyine ulaşmanın yaklaşık $e^L / (2\eta)$ adım sürdüğünü gösterin.
    1. Aynı tam gradyanlarla beslenen Adam, gradyanın işareti sabit kaldığı sürece her adımda her koordinatı yaklaşık kendi $\eta$ öğrenme oranı kadar hareket ettirir. İhtiyaç duyduğu adım sayısını tahmin edin ve $L = 10$ ile $\eta = 0.1$ değerlerinde b şıkkının yanıtıyla karşılaştırın. Bu karşılaştırma `Policy.tabular` içinde Adam kullanımı hakkında ne önerir?
    1. [code] Kaygan harita üzerinde birkaç tohumla 1024 güncelleme boyunca `train_reinforce_tabular` çalıştırın ve :eqref:`eq_pg_exact_objective` ile son $J(\theta)$ değerini hesaplayın. $V^*(s_0)$ değerinin oldukça altında biten bir çalıştırmanın son politikası hangi durumlarda ve hangi eylemler üzerinde neredeyse belirlenimcidir? Orada ve tekdüze başlangıçta $\|\nabla_\theta J\|$ normunu hesaplayın. Son $\theta$ bir durağan nokta mıdır? Hem ondan hem de $\theta = 0$ noktasından tam gradyan yükselişi çalıştırın ve gördüklerinizi b ve c şıklarıyla ilişkilendirin.
   :exlabel:`ex_policy-gradient-softmax-plateaus`

<!--en:04ec64f2-->
1. [code] **Atlanan iskonto.** ●● Birçok gerçekleştirim :eqref:`eq_pg_theorem` yörünge biçimindeki $\gamma^t$ çarpanını atar ve bu da şu güncelleme alanını verir:

   $$F(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t \geq 0} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ Q^{\pi_\theta}(s_t, a_t) \Big].$$

   :citet:`Nota.Thomas.2020`, $F$ alanının herhangi bir fonksiyonun gradyanı olmak zorunda olmadığını kanıtlar ve $F$ boyunca yapılan tam güncellemelerin politikayı mümkün olan en kötü politikaya doğru sürdüğü bir MDP kurar. Aşağıdaki şıklar FrozenLake üzerinde ilk bulguyu denetler ve ardından ikinci bulgunun başlangıç noktası olan, $F$ boyunca bir adımın $J$ amacını düşürdüğü küçük bir MDP kurar.
    1. Problem :exref:`ex_policy-gradient-theorem-table` a şıkkını izleyerek şunu gösterin:

       $$F_{s,a'}(\theta) = \rho_1(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big),$$

       burada $\rho_1(s) = \sum_{t \geq 0} \Pr(s_t = s,\ t < T)$, epizot bitmeden önce $s$ durumuna yapılan beklenen ziyaret sayısıdır. Politikanın geçiş matrisinin terminal durumlara ait satırlarının sıfıra ayarlandığı bir doğrusal çözümle $\rho_1$ vektörünü hesaplayın.
    1. Sürekli türevlenebilir bir gradyan alanının Jacobi matrisi bir Hesse matrisidir ve dolayısıyla simetriktir. Sıfır tablosunda ve `probe` parametrelerinde otomatik türevle $DF$ Jacobi matrisini hesaplayın ve Frobenius normunda $\|DF - DF^\top\| / \|DF\|$ oranını raporlayın. Kontrol olarak aynı denetimi $\nabla_\theta J$ üzerinde de çalıştırın.
    1. Aynı iki noktada $F$ ile $\nabla_\theta J$ arasındaki kosinüsü ölçün. Gerçekleştirimlerin $F$ alanını yine de kabul etmesinin pratik bir nedenini verin.
    1. Her $\theta$ noktasında tablosal softmax politikası için $F(\theta)^\top \nabla_\theta J(\theta) \geq 0$ olduğunu, dolayısıyla FrozenLake üzerinde $F$ boyunca küçük bir adımın $J$ amacını hiçbir zaman düşürmediğini gösterin. Ardından sırayla ziyaret edilen iki durumdaki politikayı tek bir parametrenin denetlediği küçük bir epizodik MDP'yi, $F(\theta)\, \mathrm{d}J/\mathrm{d}\theta < 0$ eşitsizliğini sağlayan bir $\theta$ değeriyle birlikte kurun.
   :exlabel:`ex_policy-gradient-discount-that-implementations-drop`

<!--en:d3d8dcd9-->
[Tartışmalar](https://d2l.discourse.group/t/36798)

<!--en:64a6a941-->
Politika Gradyanı ve REINFORCE<br>**softmax tercihleri ve skor fonksiyonu · log-türev hilesi · çekirdek sadeleşmesi · REINFORCE · politika gradyanı teoremi · politika içi varyans**

<!--en:2e41d95c-->
::: {.slide title="Epizot Getirilerinden Doğrudan Politika Öğrenme"}

<!--en:b0445376-->
[Motivasyon ve Zihinsel Model]{.kicker}

<!--en:423fc5cc-->
- **Klonlama ağırlıklarından getiri ağırlıklarına:** Davranış klonlama uzman verileri üzerinde $w_t = 1$ ile $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ amacını yükseltti; REINFORCE ise bizzat $\pi_\theta$ politikasını koşturur ve $w_t = R(\tau)$ atar.

<!--en:74d22bcc-->
- **Williams'ın içgörüsü (1992):** Örneklenen her eylemin $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ skorunu $R(\tau)$ ile ağırlıklandırmak $J(\theta) = \mathbb{E}[R(\tau)]$ amacının yansız bir stokastik gradyanını verir.

<!--en:81b6237c-->
::: {.slide title="Softmax Tercihleri ve Skor Fonksiyonu"}

<!--en:8507060c-->
[Stokastik Bir Politikanın Türevini Alma]{.kicker}

<!--en:e2aebfbd-->
Belirlenimci bir $\mathrm{argmax}$ politikası hemen her yerde sıfır gradyana sahip olduğundan ve süreksiz sıçradığından politika gradyanı yöntemleri düzgün stokastik bir $\pi_\theta(a \mid s)$ politikasını parametrelendirir:

<!--en:99fa7700-->
- **Skor vektörü $\nabla_\theta \log \pi_\theta(a \mid s)$:** $s$ durumunda gradyan $\mathbf{e}_a - \pi_\theta(\cdot \mid s)$ şeklindedir: seçilen eylemin tercihini $1 - \pi_\theta(a \mid s)$ kadar yükseltir ve diğer her eylemin tercihini mevcut olasılığıyla orantılı olarak düşürür.

<!--en:5be8ce5e-->
- **Sıfır satır toplamı:** $\sum_{a'} (\mathbf{1}(a' = a) - \pi_\theta(a' \mid s)) = 0$ olduğundan skor sabit satır kaymalarına diktir.

<!--en:fd7a3d0e-->
::: {.slide title="En Küçük Durum: Nadir Ödüller Yüksek Varyans Demektir"}

<!--en:627804ee-->
[Tek Durumlu Bir Tahmin Edicinin Yanlılığı ve Varyansı]{.kicker}

<!--en:d061d047-->
- **Yansız ama sivri uçlu:** Eylem $1$, $p$ olasılıkla $1 - p$ tahmin edicisini döndürür; eylem $2$ ise $1 - p$ olasılıkla $0$ döndürür.

<!--en:944a00b9-->
- **Göreli standart sapma $\sqrt{(1 - p)/p}$:** FrozenLake üzerinde $p \approx 0.014$ değerinde tek epizot gürültüsü gerçek gradyanın $8.4\times$ katıdır.

<!--en:b8602f4a-->
::: {.slide title="Yörünge Olasılıkları ve Log-Türev Hilesi"}

<!--en:deb34594-->
[Bir Beklenti Üzerinden Türev Alma]{.kicker}

<!--en:385fdd82-->
- **Log-türev hilesi ($\nabla_\theta P = P\,\nabla_\theta \log P$):** $P(\tau; \theta)$ ile çarpıp bölmek $\nabla_\theta \sum_\tau P(\tau; \theta)R(\tau)$ ifadesini örneklenebilir bir $\mathbb{E}_{\tau \sim P}[R(\tau)\,\nabla_\theta \log P(\tau; \theta)]$ beklentisine dönüştürür.

<!--en:fe8778b4-->
::: {.slide title="Bilinmeyen Geçiş Çekirdeği Neden Düşer?"}

<!--en:e351748a-->
[Modelsiz Sadeleşme]{.kicker}

<!--en:b242f332-->
$P(\tau; \theta)$ yörünge çarpımının logaritmasını almak onu yalnızca politika terimlerinin $\theta$ parametresine bağlı olduğu bir toplama dönüştürür:

<!--en:de9d12e3-->
- **Modelsiz gradyan tahmini:** Ortam dinamikleri $P(s_{t+1} \mid s_t, a_t)$ hangi yörüngelerin örnekleneceğini yönetir, ancak $\theta$ parametresine göre türevleri özdeş olarak sıfırdır.

<!--en:2024699c-->
::: {.slide title="REINFORCE Tahmin Edicisi ve Geometrik Sezgi"}

<!--en:d8cf329d-->
[Monte Carlo Politika Gradyanı]{.kicker}

<!--en:c44ab3eb-->
Örneklenen $n$ adet $\tau_1, \ldots, \tau_n$ yörüngesi üzerinde $R(\tau)\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ ortalamasını almak Williams'ın **REINFORCE** tahmin edicisini verir:

<!--en:f69a7b68-->
- **Gauss 1 adımlı gösterimi:** $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$ için skor $\partial_\mu \log \pi_\theta(a) = a - \mu$ olur.

<!--en:088f8b7c-->
- **Ödül ağırlıklı çekim:** Örneklenen her $a_i$ eylemi $R(a_i)$ ile orantılı biçimde $\mu$ değerini $a_i$ yönüne çekerek 12 örnekte $\mu$ değerini $0$ noktasından $0.32$ noktasına taşır (tam gradyan $0.52$).

<!--en:15c2166b-->
::: {.slide title="Doğrulayıcı Görevinde REINFORCE"}

<!--en:140a50c6-->
[Tek Adımlık Dil Modeli Eğitim Sonrası]{.kicker}

<!--en:e34f39a5-->
`VerifierTask` (4 istem, 9 yanıt) üzerinde bir yörünge tek bir $y \sim \pi_\theta(\cdot \mid x)$ yanıtıdır ve `verifier_step` istem başına ödül ağırlıklı $K$ adet $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$ skorunun ortalamasını alır:

<!--en:5c9eac0b-->
- **Esnek ağırlıklandırma kancası:** `weighting = lambda r: r` aktarmak yalın REINFORCE çalıştırır; §{sec_baselines} içinde grup bazında standartlaştırılmış ödüller aktarmak bire bir aynı fonksiyonu GRPO'ya dönüştürür.

<!--en:7c97a577-->
::: {.slide title="Doğrulayıcı Görevinde Yansızlığı Doğrulama"}

<!--en:b8503742-->
[Örneklenen Tahminler ve Tam Dokuz Terimli Gradyan]{.kicker}

<!--en:d781f7f7-->
$10{,}000$ bağımsız $K = 16$ grup tahminini tam 9 terimli $\nabla_{\theta_x} J_x = \sum_y \pi_\theta(y \mid x)r(x, y)(\mathbf{e}_y - \pi_\theta(\cdot \mid x))$ gradyanıyla karşılaştırmak kuramsal varyans formülümüzü doğrular:

<!--en:a1a57a15-->
- **$\sqrt{(1-p)/(Kp)}$ ile tam uyum:** $p \approx 1/8$ ve $K = 16$ değerlerinde tek bir grup tahmini $\sqrt{7 / 16} = 0.66$ RMS göreli hatasına sahiptir ve $M$ grubun ortalamasını almak hiçbir yanlılık tabanı olmadan hatayı kabaca $0.66/\sqrt{M}$ hızında küçültür (tek bir ortalama bunun yaklaşık iki kat üzerine kadar düşebilir).

<!--en:a534dee4-->
- **Çözümsüz istemler sıfır gradyan alır:** `8*8` ve `9*9` üzerinde (tüm adaylar için $r = 0$), grupların $100\%$ kadarı $\hat{u} = \mathbf{0}$ üretir.

<!--en:44ba988c-->
::: {.slide title="FrozenLake Üzerinde Epizodik REINFORCE Gerçekleştirimi"}

<!--en:deaa8662-->
[Açılım Yığınlama ve Vekil Kayıp Yükselişi]{.kicker}

<!--en:a86d8671-->
`train_reinforce_tabular`, $n = 16$ eksiksiz epizodu düz bir `Batch` içine toplar, `batch.per_step(R)` aracılığıyla her epizodun $R(\tau_i)$ getirisini kendi adımları boyunca tekrarlar ve `d2l.policy_step` çağrısı yapar:

<!--en:4ba31ea3-->
- **Neden önce sakin buz:** Tekdüze başlangıçta kaygan buz her eylemin yön denetimini $1/3$ oranında zayıflatarak $\|\nabla_\theta J\|$ normunu üç kat küçültür ve eşit sinyal-gürültü oranı için $9\times$ daha büyük yığınlar gerektirir.

<!--en:127fa4ff-->
::: {.slide title="Eğitim Yörüngeleri ve Öğrenilen Politika Izgarası" layout="tight"}

<!--en:b47186a7-->
[Yatay Keşiften Belirlenimci En Kısa Yola]{.kicker}

<!--en:4408ef86-->
Sakin FrozenLake üzerinde 256 güncelleme boyunca `Policy.tabular(16, 4)` modelinin 12 tohumunu eğitmek politika gradyanı öğrenmesinin karakteristik S-eğrisini gösterir:

<!--en:bab91dd8-->
- **Başlangıç platosundan kaçış:** Erken yığınlar çoğunlukla başarısız olur ($\hat{u} = \mathbf{0}$); bir yığın hedefe ulaşır ulaşmaz Adam o 6 eylemi güçlendirir ve 6 hamlelik en kısa yollardan birine kilitlenir ($\gamma^5 \approx 0.774$).

<!--en:148f264f-->
::: {.slide title="Politika Gradyanı Teoremi"}

<!--en:854a8a69-->
[Nedensellik ve İskontolu Durum Doluluğu]{.kicker}

<!--en:e6c17e94-->
- **Nedensellik sadeleşmesi:** $\mathbb{E}_{a_t}[\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$ iken geçmiş $r_{<t}$ ödülleri $s_t$ durumunda sabittir.

<!--en:343ca8de-->
- **Durum doluluğu ağırlıklandırması:** $s$ durumundaki güncellemeleri $d_\gamma^{\pi_\theta}(s) = (1-\gamma)\sum_{t \geq 0} \gamma^t \Pr(s_t = s)$ ile ölçeklendirir.

<!--en:c1e56a51-->
::: {.slide title="Politika İçi Veri Toplamanın Örneklem Maliyeti"}

<!--en:ffe7c45f-->
[REINFORCE Neden Her Adımda Yeni Epizotlara İhtiyaç Duyar?]{.kicker}

<!--en:c64ff3a7-->
$\mathbb{E}_{\tau \sim P(\cdot; \theta)}$ beklentisi *mevcut* $\theta$ parametreleri altında alındığından tek bir parametre güncellemesinden sonra eski yörüngeler geçerliliğini yitirir:

<!--en:61eb1b37-->
- **Politika içi örneklem vergisi:** $0.70$ yığın getirisine ulaşmak ortanca $32$ güncelleme ($4{,}313$ adım) alır ve 256 güncelleme $\approx 27{,}000$ adım tüketir; buna karşılık aynı sakin gölde politika dışı Q-öğrenmesi $\approx 3{,}500$ adım harcar.

<!--en:6476c0b5-->
::: {.slide title="Türevlenebilir Doğrusal Çözümle Tam Politika Gradyanı"}

<!--en:69cbf500-->
[FrozenLake Üzerinde Kesin Referans]{.kicker}

<!--en:581a899e-->
$J(\theta) = V^{\pi_\theta}(s_0) = [(I - \gamma P_{\pi_\theta})^{-1}r_{\pi_\theta}]_{s_0}$ ifadesi $\theta$ parametresinin düzgün bir rasyonel fonksiyonu olduğundan tam $\nabla_\theta J(\theta)$ gradyanını elde etmek için `linalg.solve` üzerinden türev alabiliriz:

<!--en:0a770f6d-->
- **Dondurulmuş yoklama politikası:** Tohum 3'ün 16 güncellemesinden sonra yoklama politikası $J(\theta) = 0.313$ değerine ulaşarak (tekdüze politikanın $0.008$ değeri ile $0.774$ tavanının kabaca ortasında) tahmin edici gürültüsünü ölçmek üzere bir referans noktası sağlar.

<!--en:d8a526b8-->
::: {.slide title="Tam Grad J Karşısında REINFORCE Varyansını Ölçme"}

<!--en:0d4983c6-->
[1/sqrt(n) Ölçeklenme Yasası]{.kicker}

<!--en:b436f8f8-->
$n \in \{4, 16, 64\}$ yığın büyüklükleri için dondurulmuş yoklama noktasında 50 bağımsız REINFORCE yığın tahmini çekmek ham getiri ağırlıklandırmasının şiddetli gürültüsünü nicelleştirir:

<!--en:da96fc11-->
- **$n = 4$ değerinde yaklaşık dört gradyan boyu gürültü:** Tek bir 4 epizotluk çekiliş $\nabla_\theta J$ değerini **gradyan normunun $3.85\times$ katı** kadar ıskalar (ve $3/50$ yığın özdeş olarak sıfırdır); $n$ değerini dört katına çıkarmak hatayı kabaca yarıya indirir ($3.85 \to 1.78 \to 0.96$), 50 çekiliş ortalaması ise $\textrm{one}/\sqrt{50}$ ile eşleşerek sıfır yanlılığı doğrular.

<!--en:98fdb748-->
::: {.slide title="İçbükey Olmama, Softmax Platoları ve Kilitlenme"}

<!--en:7507dbc1-->
[Politika Gradyanlarının Optimizasyon Yüzeyi]{.kicker}

<!--en:6671bdc4-->
$J(\theta)$ fonksiyonu $\theta$ cinsinden içbükey olmasa da (1 durum ve 2 eylem için bile $J(\theta) = \sigma(\theta_1 - \theta_2)$ yatay sigmoid kuyruklarına sahiptir), tablosal softmax politika gradyanı pratik çekincelerle birlikte elverişli bir küresel geometriye sahiptir:

<!--en:52c16c49-->
- **En iyi altı durağan nokta yoktur (Agarwal vd., 2021; Mei vd., 2020):** Her yerde $\mu_0(s) > 0$ olduğunda tam tablosal softmax gradyan yükselişi küresel olarak $\pi^*$ politikasına yakınsar.

<!--en:c9dd684f-->
- **Nadir en iyi eylemlerde kaybolan gradyan (Li vd., 2021):** $\partial_{\theta_{s,a}} J \propto \pi_\theta(a \mid s)$ olduğundan en iyi $a^*$ eylemi o an çok küçük $\pi_\theta(a^* \mid s) \ll 1$ olasılığına sahipse yalın SGD üstel bir plato boyunca sürünür (Adam'ın ikinci moment normalleştirmesi bunu hafifletir).

<!--en:4f000344-->
- **Gürültü altında erken bağlanma (Mei vd., 2021):** Büyük gürültülü adımlar, durumu tersine çevirmeye yetecek kadar örnek gelmeden önce $\pi_\theta(\cdot \mid s)$ dağılımını en iyi altı bir eylem üzerinde neredeyse belirlenimci hale getirebilir.

<!--en:120a0d51-->
::: {.slide title="Kavram Kontrolü: Politika Gradyanları ve REINFORCE"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:bd583f31-->
Skor fonksiyonu, log-türev sadeleşmesi ve varyans ölçeklenmesi konularındaki hakimiyetinizi doğrulayın:

<!--en:8e494dc7-->
1. **Şanslı bir yörünge:** $n = 16$ yığın büyüklüğüyle tekdüze politikada ($\pi_\theta(a \mid s) = 1/4$), 15 epizodun deliklere düştüğünü ($R = 0$) ve 1 epizodun 6 adımda hedefe ulaştığını ($R = \gamma^5 \approx 0.774$) varsayın. Ziyaret edilen 6 durumun her birinde REINFORCE güncelleme vektörü $\hat{u}$ nedir?

<!--en:021e2b8c-->
2. **Modelsizlik özelliği:** $P(s_{t+1} \mid s_t, a_t)$ geçiş olasılıkları $\nabla_\theta \log P(\tau; \theta)$ içinden kayboluyorsa $\nabla_\theta J(\theta)$ içine nereden girer?

<!--en:2741072b-->
3. **Yığın büyüklüğü ölçeklenmesi:** Dondurulmuş yoklama noktasında $n = 4$ epizotluk bir yığın $3.85$ göreli RMS hatasına sahiptir. Tek yığın göreli hatasını $0.50$ altına düşürmek için yığın başına yaklaşık kaç epizot gerekir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:d09d7faa-->
1. Yalnızca başarılı olan tek epizot katkı yapar: ziyaret ettiği 6 durumun her birinde $\hat{u}_s = \frac{\gamma^5}{16}(\mathbf{e}_{a_t} - \frac{1}{4}\mathbf{1})$ olur; bu da alınan eylemde $+0.0363$ ve diğer üç eylemde $-0.0121$ değerini verir.

<!--en:e14650cc-->
2. $P(s_{t+1} \mid s_t, a_t)$, ortam benzeticisinin bizim yerimize yürüttüğü $\mathbb{E}_{\tau \sim P(\cdot; \theta)}[\cdots]$ beklentisinin üzerinden alındığı $P(\tau; \theta)$ örnekleme dağılımını belirler.

<!--en:e3fd949f-->
3. RMS hatası $1/\sqrt{n}$ hızında ölçeklendiğinden yığın başına $n \approx 4 \times (3.85 / 0.50)^2 \approx 4 \times 59.3 \approx 237$ epizoda ihtiyacımız vardır; bu da §{sec_baselines} içinde temel çizgilerle varyans azaltmayı motive eder.

<!--en:42735f67-->
::: {.slide title="Özet: Politika Gradyanı Temelleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:207d291d-->
| Kavram | Matematiksel formül | Rolü ve pratik çıkarım |

<!--en:79184098-->
| **Softmax skor fonksiyonu** | $\nabla_{\theta_s} \log \pi_\theta(a \mid s) = \mathbf{e}_a - \pi_\theta(\cdot \mid s)$ | Seçilen $a$ eylemini güçlendiren ve diğerlerini bastıran sıfır toplamlı vektör |

<!--en:966f2914-->
| **Log-türev hilesi** | $\nabla_\theta P(\tau; \theta) = P(\tau; \theta)\,\nabla_\theta \log P(\tau; \theta)$ | Bir beklentinin gradyanını bir skorun beklentisine dönüştürür |

<!--en:dabb4fd1-->
| **Çekirdek sadeleşmesi** | $\nabla_\theta \log P(\tau; \theta) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ | Bilinmeyen $P(s' \mid s, a)$ dinamiklerini gradyan tahmin edicisinden eler |

<!--en:c2aae91d-->
| **REINFORCE tahmin edicisi** | $\hat{u} = \frac{1}{n}\sum_{i=1}^n R(\tau_i)\sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$ | Yansız politika içi Monte Carlo gradyanı; yüksek varyanslı ($O(1/\sqrt{n})$) |

<!--en:1222f89c-->
| **Politika gradyanı teoremi** | $\nabla_\theta J = \mathbb{E}_\tau[\sum_{t \geq 0} \gamma^t \nabla_\theta \log \pi_\theta(a_t \mid s_t) Q^{\pi_\theta}(s_t, a_t)]$ | Geçmiş $r_{<t}$ ödüllerinin $t$ adımı skoruyla sıfır beklenen çarpıma sahip olduğunu kanıtlar |
