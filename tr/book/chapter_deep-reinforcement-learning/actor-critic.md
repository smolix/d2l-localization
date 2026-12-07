<!--en:0984934b-->
# Aktör-Eleştirmen Yöntemleri ve Çok Adımlı Getiriler

<!--en:e10976f8-->
:numref:`sec_deeprl` içindeki etmen çubuğu dengede tutmayı öğrenir, ancak bunu geç öğrenir. Güncellemelerinin her biri sekiz tam epizodun, yani 4000 adıma varan dengelemenin tamamlanmasını bekler ve ancak ondan sonra her eylem için epizodun geri kalanının beklenenden daha iyi gidip gitmediğini sorar. Oysa :numref:`sec_qlearning` içindeki Q-öğrenmesi etmeninin böyle bir sabra ihtiyacı yoktu: epizodun geri kalanının yerine bundan sonra ne geleceğine dair kendi tahminini koyarak her geçişten sonra tek bir tablo elemanını değiştiriyordu. Bir politika gradyanı etmeni de aynı yolla öğrenebilir mi?

<!--en:4943fe0b-->
Öğrenebilir ve ihtiyaç duyduğu parça zaten elindedir. :numref:`sec_deeprl` içindeki öğrenilmiş $\hat{V}$ temel çizgisi, bir durumu izleyen ödüllerin iskonto edilmiş toplamı olan kalan ödül toplamını tahmin etmek üzere eğitilir. Epizodun geri kalanını tahmin ediyorsa etmenin bunu beklemesine gerek kalmaz: tek bir ödül artı bir sonraki durumdaki tahmin, örneklenmiş kuyruğun yerini alabilir. Böylece politika *aktör*, değer tahmini ise onun *eleştirmeni* haline gelir. :citet:`Barto.Sutton.Anderson.1983`, tam da bu araba-çubuk problemi için böyle bir çifti ilk kez kurdu ve makalelerindeki "uyarlanabilir eleştirmen öğesi" eleştirmene adını verdi.

<!--en:5053891f-->
Bu yerine koyma, geleceğin rastgeleliğini eleştirmenin hatasıyla takas eder. Bu bölüm söz konusu takası ayrıntılarıyla inceler: tek bir geçişin aktöre ne söyleyebileceğini, örneklenmiş kuyruğun ne kadarının tutulacağını ve eleştirmenin hatasının giderdiği varyanstan daha belirleyici çıktığı CartPole üzerinde bu ödünleşimin nasıl sonuçlandığını ortaya koyar. Bu bölümün geri kalanındaki yöntemlerin çoğu bir tür eleştirmen taşır ve burada kurulan, tek adımlı ile çok adımlı hedeflerin geometrik bir karışımı olan tahmin edici, PPO algoritmasının kullandığı tahmin edicidir.

<!--en:1561e3e6-->
:numref:`sec_deeprl` içindeki görevi ve etmeni koruyoruz. CartPole'un durumu dört sayıdan (arabanın konumu ile hızı ve çubuğun açısı ile açısal hızı) oluşur; iki eylemi arabayı sola veya sağa iter; çubuğun dik kaldığı her adım $1$ ödül verir ve bir epizot 500 adım sonunda kesilir, dolayısıyla olası en büyük getiri 500 olur. İskonto katsayısı $\gamma = 0.99$ değerindedir. Etmen, her biri 64 birimli tek bir gizli katmana ve kendine ait bir Adam optimize edicisine sahip bir politika ağı ile bir değer ağından oluşan `ActorCritic.mlp` modelidir. Aşağıdaki ana eğitim çalıştırmaları, toplamda 600 000 ortam adımına varan sekizer epizotluk 150 güncelleme alır. Yeni hiperparametre `critic_steps` eleştirmenin her yığın başına kaç regresyon geçişi yapacağını belirlerken, `grad_clip` aktörün gradyan normuna üst sınır koyar; her ikisi de eğitim döngüsüyle birlikte açıklanır.

<!--en:43e6495a-->
## Zamansal Fark Avantajı

<!--en:747d6f24-->
### Kalan Ödül Toplamını Özyükleme

<!--en:ab8eec65-->
Eleştirmenin neyin yerini alabileceğini görmek için kalan ödül toplamının bir adımını açık yazalım:

<!--en:019d352c-->
Öğrenilmiş referans değer kalan ödül toplamına doğru regresyonla eğitildiğinden, $\hat{V}(s_{t+1})$ tam olarak $\hat{G}_{t+1}$ büyüklüğünün örneklediği niceliği tahmin eder. Örneği beklemek yerine tahmini yerine koyarız: $\hat{G}_t \approx r_t + \gamma \hat{V}(s_{t+1})$. $t$ adımındaki puanın ağırlığı $\hat{G}_t - \hat{V}(s_t)$ idi; bu yerine koymadan sonra şu biçimi alır:

<!--en:9d170512-->
Burada $s_{t+1}$ terminal bir durum olduğunda $\hat{V}(s_{t+1}) = 0$ alınır. Bu *zamansal fark (TD) hatası*, aynı getiriye ilişkin iki tahmini karşılaştırır: biri $s_t$ durumunda yapılan tahmin, diğeri ise elde gerçek bir ödülle bir adım sonra yapılan tahmin.

<!--en:2901c000-->
:numref:`sec_qlearning` içindeki TD hatası, tek bir farkla aynı biçime sahipti. Q-öğrenmesi en uygun değerleri tahmin ettiği için en iyi devam değeri olan $\max_{a'} \hat{Q}(s', a')$ üzerinden özyükleme yapar; burada ise özyükleme, o bölümdeki SARSA hedefinde olduğu gibi mevcut politikanın kendi devam değeridir. Sonlandırma maskesi `truncated` değil, `terminated` bayrağını izler: süre sınırı görevi sonlandırmadan gözlemi durdurur; bu nedenle kesme anındaki durumun değeri sıfır değildir (:numref:`sec_mdp`). `td_target`, durumları değerlere eşleyen herhangi bir fonksiyondan yararlanarak `d2l.rollout` tarafından doldurulan düz geçiş ve epizot sınırları kaydı (:numref:`sec_policygradient`) olan bir `Batch` içindeki her geçiş için $r_t + \gamma \hat{V}(s_{t+1})$ hedefini hesaplar. Bir NumPy dizisi döndürdüğü için eleştirmenin gradyanı hedef üzerinden akmaz.

<!--en:d864a1b0-->
:numref:`sec_baselines` içindeki kalan ödül toplamı tahmin edicisinde olduğu gibi, aktörün güncellemesi bir epizodun geç adımlarını erken adımlarına göre iskonto edecek $\gamma^t$ çarpanını dışarıda bırakır.

<!--en:8cc3e9a3-->
### Elle Tek Bir Geçiş

<!--en:4f71f245-->
Yeni ağırlığın ne söylediğini üç sayı açıkça gösterir. Eleştirmenin her durumda $\gamma = 0.99$ ile sonsuza dek dengede tutmanın değeri olan $1/(1-\gamma)$, yani $100$ tahmininde bulunduğunu varsayalım. Çubuğun dik kaldığı bir adımda $\delta_t = 1 + 0.99 \cdot 100 - 100 = 0$ olur: adım tahmin edildiği gibi gitmiştir ve seçilen eylem ne teşvik edilir ne de baskılanır. Çubuğun düştüğü adımda ise epizot sona erer, özyükleme maskelenir ve $\delta_t = 1 - 100 = -99$ olur: epizodu sonlandıran eylem sert biçimde aşağı çekilir.

<!--en:0fd3af25-->
Yeni ilklenmiş bir eleştirmen her yerde $0$ civarında değerler tahmin eder. Bu durumda eylemi ister çubuğu dik tutsun ister düşürsün her adım $\delta_t \approx 1$ verir. Seçilen her eylem aynı miktarda yukarı itilir ve eleştirmen bu iki durumu birbirinden ayırt edebilene kadar aktör çok az şey öğrenir.

<!--en:9f08753e-->
### Kusursuz Bir Eleştirmen Avantajı Verir

<!--en:27fec17d-->
Kusursuz bir eleştirmenle TD hatası, Monte Carlo ağırlığıyla aynı niceliği tahmin eder. Bir an için $\hat{V} = V^\pi$ olduğunu varsayalım. Eylem değeri, :numref:`sec_valueiter` içindeki Bellman denkleminin $V^\pi$ ile yazılmış hali olan $Q^\pi(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s')$ bağıntısını sağlar. Dolayısıyla :eqref:`eq_td_error_v` ifadesinin bir sonraki durum üzerinden ortalamasını almak şunu verir:

<!--en:ec8ef3cc-->
Sağ taraf, seçilen eylemin o durumdaki politika ortalamasından ne kadar daha iyi olduğunu ölçen $A^\pi(s_t, a_t)$ avantajıdır. :numref:`sec_baselines` içindeki öğrenilmiş temel çizgi bunu $\hat{G}_t - \hat{V}(s_t)$ ile tahmin ediyordu. Monte Carlo ağırlığı epizodun kalan tamamına ihtiyaç duyarken, bir ödül ve iki eleştirmen değerlendirmesi içeren tek bir geçiş avantajın yansız bir örneğini verir.

<!--en:c7d73386-->
Eğitim sırasında $\hat{V}$ değeri $V^\pi$ değerine eşit değildir; bu durumda $\delta_t$ avantajın yanlı bir tahminidir. :numref:`sec_baselines` içindeki sıfır ortalama özdeşliği, eylemden önce sabitlenen herhangi bir büyüklüğün gradyanın ortalamasını değiştirmeden ağırlıktan çıkarılabileceğini söyler. Bu özdeşlik yalnızca mevcut duruma bağlı olan $\hat{V}(s_t)$ terimini kapsar. Ancak bir sonraki durum üzerinden eyleme bağlı olan $\hat{V}(s_{t+1})$ terimini kapsamaz; bu nedenle eylemlerin götürdüğü durumlarda eleştirmenin yaptığı hata güncellemeye yanlılık olarak girer (Alıştırma :exref:`ex_actor-critic-why-baseline-argument-does`). Bu yanlılık, $\gamma^t$ çarpanını düşürmenin halihazırda getirdiği eğilimin (:numref:`sec_baselines`) üzerine eklenir.

<!--en:96072dab-->
Eleştirmenin kendi güncellemesi örneklenmiş politika değerlendirmesidir. :numref:`sec_valueiter` içindeki politika değerlendirmesi, sabit noktası $V^\pi$ olan Bellman beklenti geri aktarımını uyguluyordu. $\hat{V}(s_t)$ tahminini $r_t + \gamma \hat{V}(s_{t+1})$ hedefine doğru regresyonla yaklaştırmak, tıpkı Q-öğrenmesinin optimalite geri aktarımını tek bir örnekle değiştirmesi gibi bu beklentiyi örneklenmiş tek bir geçişle değiştirir. Eleştirmen mevcut politikanın değerini tahmin eder, aktör de politikayı bu tahmine göre iyileştirir; dolayısıyla aktör-eleştirmen, :numref:`sec_valueiter` içindeki genelleştirilmiş politika yinelemesinin yaklaşık bir biçimidir. Regresyon hedefi bizzat $\hat{V}$ içerdiğinden gradyan hedef üzerinden değil, $\hat{V}(s_t)$ tahmini üzerinden alınır. Böyle bir güncellemeye *yarı gradyan* adımı denir: beklenen güncellemesi hiçbir sabit amaç fonksiyonunun gradyanı değildir.

<!--en:99f26d2f-->
### Zincir Örneği

<!--en:31745466-->
Özyükleme ne kadar varyansı ortadan kaldırır ve ne kadar yanlılık ekler? Küçük bir zincir her iki soruyu da kapalı biçimde yanıtlar. $0, 1, \ldots, 9$ olmak üzere on durum ele alın. $s$ durumundan etmen her zaman $s+1$ durumuna geçer ve $9$ durumundan çıkış epizodu sonlandırarak $1$ ödül verir. Her ödül standart sapması $\sigma = 0.15$ olan bağımsız Gauss gürültüsü taşır ve $\gamma = 0.97$ değerindedir. Eleştirmen $e(s) = 0.5\,(1 - s/9)^2$ kadar yanılır: başlangıçta ciddi ölçüde hatalıdır, sonda ise hiç hatası yoktur. Sıfır ilklemesinden başlayan TD öğrenmesi bu şekilde hatalar üretme eğilimindedir, çünkü sondaki ödül önce geç durumlara ulaşır.

<!--en:92c5f040-->
$n$ ödül örnekleyip ardından $n$ durumundaki eleştirmenden özyükleme yapan bir hedef, eleştirmenin oradaki iskonto edilmiş hatasını ve $n$ ödülün gürültüsünü devralır. Yanlılığı ve varyansı şöyledir:

<!--en:ab8a113b-->
Bu ifadeler $n \leq 9$ için geçerlidir; $n = 10$ olan Monte Carlo hedefinin yanlılığı yoktur. $n = 1$ için yanlılık $0.38$ ve varyans $0.02$ olurken, $n = 10$ için yanlılık sıfır ve varyans $0.17$ olur. Yanlılığın karesi artı varyans olan ortalama karesel hata, $n = 1$ değerindeki $0.17$ düzeyinden $n = 4$ değerinde $0.10$ düzeyine düşer ve $n = 10$ değerinde yeniden $0.17$ düzeyine yükselir.

<!--en:122b1dfc-->
En iyi derinlik iç bölgede yer alır, çünkü daha derin hedefler daha iyi bilinen durumlardan özyükleme yapar. Her durumda aynı $0.5$ kadar yanılan bir eleştirmen, özyüklemeli derinlikler boyunca hatayı monoton hale getirirdi (Alıştırma :exref:`ex_actor-critic-optimal-bootstrap-depth`). :numref:`fig_rl_td_mc_spectrum` bu hedef ailesini ve ölçülen eğrileri çizer.

<!--en:604231de-->
![Özyüklemeli hedefler ailesi. Sol: bir, iki, $n$ derinliğindeki ve sonlanmaya kadar uzanan geri aktarım diyagramları; yeşil düğüm hedefin örneklemeyi bırakıp eleştirmene güvendiği durumu işaretler ve yanında bu bölümün $\lambda$-getirisinin $\lambda = 0.9$ değerinde bunlara verdiği $(1-\lambda)\lambda^{n-1}$ ağırlıkları yer alır. Sağ: metindeki on durumlu zincir üzerinde $n$ derinlikli hedefin $20{,}000$ açılım üzerinden ölçülen yanlılığı, varyansı ve ortalama karesel hatası; en küçük hata $n = 4$ değerindedir.](../img/mdl-rl-td-mc-spectrum.svg)

<!--en:20898e9e-->
## Aktör-Eleştirmen Güncellemesi

<!--en:ddede46d-->
### Tek Sayıdan İki Güncelleme

<!--en:cc5eb809-->
Artık her iki öğrenici de aynı skaler üzerinden güncellenir. Eleştirmenin parametrelerini $w$, eleştirmeni ise $\hat{V}_w$ ile gösterelim. $(s_t, a_t, r_t, s_{t+1})$ geçişinden sonra iki güncelleme şöyledir:

<!--en:ff5bbda5-->
burada eleştirmen için adım büyüklüğü :numref:`sec_qlearning` içindeki TD öğrenmesinde olduğu gibi $\alpha$, aktör için ise :numref:`sec_policygradient` içindeki politika gradyanında olduğu gibi $\eta$ değeridir. Eleştirmenin güncellemesi, tek adımlı hedefe doğru atılan yarı gradyan adımıdır. Aktörün güncellemesi ise ağırlık olarak $\delta_t$ değerini kullanan :numref:`sec_baselines` politika gradyanı adımıdır. Tek bir sayı her iki işi birden görür: $\delta_t$, eleştirmene tahmininin ne kadar hatalı olduğunu, aktöre ise az önce seçilen eylemin eleştirmenin beklediğinden daha iyi mi yoksa daha kötü mü sonuçlandığını bildirir (:numref:`fig_rl_actor_critic_loop`). $\delta_t$ tek bir geçişe ihtiyaç duyduğundan, :eqref:`eq_actor_critic` ifadesi tıpkı Q-öğrenmesinin kendi tablosunu güncellemesi gibi etmen eylemde bulunurken her adımda uygulanabilir; öğrenmenin başlaması için hiçbir şeyin sonlanması gerekmez.

<!--en:f4b5f9c3-->
![Aktör-eleştirmen döngüsü: tek bir geçiş tek bir TD hatası üretir; bu hata eleştirmenin tahminini düzeltir ve aktörün adımını ağırlıklandırır.](../img/mdl-rl-actor-critic-loop.svg)

<!--en:e8e0fe5e-->
Eleştirmenin hedefi her iki ağla birlikte hareket eder. Bir aktör adımı eleştirmenin tahmin etmesi gereken değerleri değiştirirken, bir eleştirmen adımı da ağın kendi hedeflerini değiştirir. Aktör, eleştirmenin takip edebileceğinden daha hızlı hareket ederse aktör güncellemeleri güncelliğini yitirmiş bir eleştirmenin hatalarıyla ağırlıklandırılmış olur. :citet:`Konda.Tsitsiklis.2000`, doğrusal eleştirmenler ve azalan adım büyüklükleri için eleştirmenin adım büyüklükleri aktörünkilerden daha yavaş küçüldüğünde, yani eleştirmen mevcut politikaya ayak uydurduğunda aktör-eleştirmen yönteminin yakınsadığını ispatladı. Aşağıdaki döngü, yığın başına eleştirmene birkaç regresyon geçişi vererek aynı etkiyi elde eder.

<!--en:7c44dbb7-->
### Yığınlı Döngü

<!--en:b092719b-->
Kod, :eqref:`eq_actor_critic` güncellemesini her geçişten sonra uygulamaz. :numref:`sec_deeprl` içindeki sekiz epizotluk yığınları korur ve her yığına ne yapıldığını değiştirir. Eleştirmen önce yığının tek adımlı hedeflerine doğru `critic_steps` adet regresyon geçişi yapar ve her geçişten önce hedefleri mevcut eleştirmenden yeniden hesaplar. Regresyon modelinin kendi tahminlerini içeren hedeflere doğru yapılan regresyona *uyumlu TD* (fitted TD) denir ve hedeflerin yeniden hesaplanması bunları hareketli bir hedef haline getirir. Ardından aktör, yeniden uyumlandırılmış eleştirmenin TD hatalarıyla ağırlıklandırılmış tek bir adım atar. Bu döngüyü yığınlı tek adımlı aktör-eleştirmen olarak adlandırıyoruz. En bilinen akrabası, aynı skoru $n$ adımlı avantajlarla ağırlıklandıran ve bir entropi bonusu ekleyen :citet:`Mnih.Badia.Mirza.ea.2016` avantaj aktör-eleştirmen yöntemidir. Özgün algoritma olan A3C birçok işçiyi eşzamansız çalıştırıyordu. Günümüzdeki gerçekleştirimlerin kullandığı eşzamanlı biçim olan *A2C* ise paralel çalışan birçok ortamdan toplanan her açılım başına tek bir birleşik gradyan adımı atar.

<!--en:1f4f8c02-->
Aktörün ağırlığı, :numref:`sec_deeprl` içindeki Monte Carlo ağırlığının aksine yığın içinde normalleştirilmemiş ham TD hatasıdır; bunun nedeni Adam optimize edicisinin adımlarını ölçekleme biçimidir. Adam her gradyan koordinatını geçmiş karelerinin hareketli ortalamasının kareköküne böler; bu ortalama varsayılan sönümlemeyle yaklaşık bin adımı, yani bizim 150 güncellememizden daha uzun bir geçmişi hatırlar. Dolayısıyla ilk adımları ağırlıkların ölçeği ne olursa olsun yaklaşık aynı büyüklüktedir ve sonraki adımlar ancak gradyanlar başlangıçtaki boyutlarının altına indiğinde küçülür. Eleştirmen iyileştikçe TD hataları eğitimin başındaki yaklaşık $3$ standart sapmadan tavana yakın bölgede $0.1$ veya altına (o noktada çoğunlukla eleştirmenin kendi gürültüsüne) düşer ve Adam'ın adımları da bunlarla birlikte bir çalıştırma boyunca yaklaşık sekiz kat küçülür. Normalleştirilmiş TD hataları gradyanı başlangıçtaki büyüklüğüne yakın tutar ve Adam bu gürültünün belirlediği yönlerde büyük adımlar atmayı sürdürürdü (alıştırma :exref:`ex_actor-critic-gradient-norms`).

<!--en:6a7b0bff-->
Eğitimin başlarında ham ağırlıklar ve onlarla birlikte aktörün gradyanı, normalleştirilmiş bir ağırlığın vereceğinden daha büyüktür. Gradyan normunu yaygın bir değer olan $0.5$ ile sınırlandırıyoruz. Adam altında bu üst sınır tek bir adımın büyüklüğünü doğrudan kısıtlamaz; başlangıçtaki bu büyük yığınların Adam'ın hareketli ortalamalarına ne ölçüde katılacağını sınırlar. `policy_step_clip`, :numref:`sec_imitation` içindeki `policy_step` fonksiyonunun (yığındaki eylemlerin ağırlıklı log-olasılıkları üzerinde atılan tek bir gradyan adımının) üst sınır eklenmiş halidir ve kırpma öncesinde ölçülen normu döndürür.

<!--en:1830f367-->
Tek başına kayıp fonksiyonu `actor_loss` olarak ayrılmıştır; bölüm sonundaki yoklama deneyi bunu yeniden kullanır.

<!--en:66a1198b-->
`policy_step_clip`, derlenmiş `_actor_pass` fonksiyonunun farklı uzunluklardaki yığınlarda yeniden kullanılabilmesi için tıpkı `d2l.policy_step` gibi yığınını `d2l.padded` ile bir kova uzunluğuna doldurur; maske, dolgulu satırları kaybın dışında tutar. Tek başına gradyan `actor_grads` olarak ayrılır ve bölüm sonundaki yoklama deneyi bunu yeniden kullanır.

<!--en:57ed6861-->
Döngüyü `train` yürütür. Her güncelleme `d2l.rollout` ile bir yığın toplar, `weight(ac, b)` fonksiyonundan `b` yığınının her adımındaki aktör ağırlığını ister, bu ağırlıklarla üst sınırlı tek bir aktör adımı atar ve o ana kadar atılan ortam adımı sayısını, yığının ortalama getirisini ve kırpma öncesi aktör gradyan normunu üretir. Ağırlık fonksiyonu aynı zamanda eleştirmeni de uyumlandırdığından, bu bölümdeki tüm tahmin ediciler için döngü aynı kalır ve yalnızca ağırlık değişir. Aktör-eleştirmen ağırlığı `td_weight` fonksiyonudur: `d2l.fit_value` (:numref:`sec_deeprl`) eleştirmenin tahminleri ile hedef vektörü arasındaki karesel hata üzerinde tek bir Adam adımı atar, `ac.value_np` eleştirmeni bir durum yığını üzerinde değerlendirir ve eleştirmenin geçişleri tamamlandıktan sonra ağırlık, yeniden uyumlandırılmış eleştirmenin ham TD hatası olur.

<!--en:d2c40009-->
Aktörün ağırlıklarını hesaplamadan önce eleştirmeni uyumlandırmak bir tasarım tercihidir. A2C ve çoğu GAE gerçekleştirimi, TD hatalarını yığın toplandığı anda geçerli olan eleştirmenle hesaplar ve her iki ağı sonradan günceller. A2C'de olduğu gibi açılım başına tek bir eleştirmen adımı atıldığında sıralama pek fark yaratmaz. Yığın başına yirmi geçiş yapıldığında ise fark yaratabilir: yeniden uyumlandırılmış eleştirmen, yığının kendi durumları üzerinde $V^\pi$ değerine çok daha yakındır; böylece burada tamamen eleştirmene dayanan aktör ağırlıkları eleştirmenin hatasını daha az taşır (alıştırma :exref:`ex_actor-critic-critic-passes` bu iki sıralamayı karşılaştırır).

<!--en:efed8168-->
Taze yığınlar eleştirmene ikinci bir yoldan daha yardımcı olur. Her yığın mevcut politikadan ve onun ziyaret ettiği durumlardan geldiği için, mevcut davranış açısından önem taşıyan bir eleştirmen hatasının bir sonraki yığında ilgili geçişlerle karşılaşma olasılığı yüksektir. Bu geri besleme yakınsamayı garanti etmez: doğrusal olmayan bir eleştirmenle yarı gradyan TD, kendi politikasının verileri üzerinde bile ıraksayabilir :cite:`Tsitsiklis.VanRoy.1997`. Daha eski politikaların tekrarlanan geçişleri üzerinde eğitildiğinde ise aynı güncelleme fonksiyon yaklaşıklama, özyükleme ve politika dışı veriyi, yani :citet:`Sutton.Barto.2018` tarafından tanımlanan *ölümcül üçlü* (deadly triad) bileşenlerini bir araya getirir ve ıraksama yaygınlaşır; :numref:`sec_dqn` bu durumu ele alır.

<!--en:1fcf03a6-->
### CartPole Üzerinde Özyüklemeli ve Monte Carlo Ağırlıkları

<!--en:0761e890-->
Özyüklemeli ağırlık, yerini aldığı Monte Carlo ağırlığından daha hızlı öğrenir mi? Referansımız, iki kolun diğer tüm satırları paylaşması için ikinci bir ağırlık fonksiyonu (`mc_weight`) olarak yazılan :numref:`sec_deeprl` döngüsü, yani öğrenilmiş temel çizgili REINFORCE yöntemidir. Yalnızca ağırlığın farklı kalmasını sağlayan iki ayrıntı daha vardır: aktörün adımı `policy_step_clip` üzerinden geçer ve eleştirmen burada sabit Monte Carlo hedefleri $\hat{G}_t$ yönünde olmak üzere yığın başına aynı `critic_steps` regresyon geçişini yapar. :numref:`sec_deeprl` içinde olduğu gibi `truncation_bootstrap`, süre sınırı kesintisinde eleştirmenin iskonto edilmiş değerini kalan ödül toplamına ekler, `d2l.standardize` ağırlıkları yığın içinde standartlaştırır ve ağırlıklar eleştirmenin geçişlerinden önce hesaplanır; aktör ve eleştirmen ayrı ağlar olduğundan bu sıralama aktörün adımını değiştirmez.

<!--en:980df5ed-->
Her birinden üçer tohum eğitiyor ve yığının ortalama getirisini bölümün geri kalanının maliyet ölçütü olarak kullandığı ortam adımı sayısına karşı çizdiriyoruz. `d2l.plot_curves` (:numref:`sec_utils`), en düşük tohumdan en yüksek tohuma uzanan bir bantla birlikte tohumlar üzerinden ortancayı çizer. Tohumlar güncelleme başına farklı sayıda adım attığından, `d2l.on_grid` önce her çalıştırmayı ortak bir adım ızgarası üzerine ara değerler.

<!--en:3b5e8dd5-->
Şimdi aynı üç tohum üzerinde `td_weight` kullanarak
`'actor-critic'` kolunu eğitiyor, her iki kolu `d2l.on_grid` ile ortak bir `grid` adım ızgarasına ara değerleyip tohumlar genelinde ortanca yığın getirisini ve alt-üst bandını çizdiriyoruz:

<!--en:f16fd4b4-->
Grafiği tohum bazında okumak için her çalıştırmanın son on yığınının ortalama getirisi ilk kez 450 değerine ulaşana kadar kaç adım attığını ve aktör gradyanındaki üst sınırın ne sıklıkla devreye girdiğini sayıyoruz. `steps_to`, bir çalıştırmanın satırlarında bu koşulu sağlayan ilk adımı bulur; :numref:`sec_sac` bunu yeniden kullanır.

<!--en:0312f550-->
`runs` içindeki her tohuma `steps_to(run, 450, 10)` uygulamak, aktör gradyan normunun `grad_clip` sınırını aştığı güncellemelerin oranıyla birlikte her kolun on yığın boyunca 450 ortalama getiriyi sürdürmek için kaç bin ortam adımına ihtiyaç duyduğunu özetler:

<!--en:b9e5d5a6-->
Monte Carlo ağırlığı gösterilen üç tohumun en az ikisinde tavana daha önce ulaşır. Üç tohum küçük bir örneklemdir; 40 tohum üzerinden yine yığın başına yirmi eleştirmen geçişiyle REINFORCE en az 35 tohumda 450 düzeyine daha önce ulaşır, bunu tipik olarak altıda bir ile üçte bir arasında daha az ortam adımıyla başarır ve hiçbir REINFORCE çalıştırması tavanın çok altında kalmazken iki aktör-eleştirmen çalıştırması kalır. Gradyan üst sınırı aktör-eleştirmen güncellemelerinin beşte biri ila beşte ikisinde etkinleşirken, normalleştirilmiş ağırlıkları gradyanı küçük tutan REINFORCE güncellemelerinin hiçbirinde etkinleşmez.

<!--en:a9273f04-->
CartPole üzerinde özyükleme, çalıştırmaları daha istikrarlı bile kılmaz. Ödül adım başına belirlenimci bir $+1$ değeridir ve süre sınırındaki özyükleme kesilen her epizodun uzun kuyruğunu zaten eleştirmenin değeriyle değiştirdiğinden Monte Carlo ağırlığı en kötü durumuna kıyasla çok daha az gürültülüdür. Geriye eleştirmenin yanlılığı kalır ve bu yanlılık en çok eleştirmen henüz gençken, yani aktör-eleştirmenin geriye düştüğü evrede büyüktür. Eğitilmemiş bir eleştirmenin tekdüze $\delta_t \approx 1$ hatası bunun uç örneğidir.

<!--en:d1790810-->
### Ortak Yığınlar Üzerinde İki Ağırlık

<!--en:f72fef94-->
Özyükleme burada öğrenmeyi hızlandırmıyorsa neyi değiştirir? Her iki ağırlığı aynı yığınlar üzerinde ölçüyoruz. Aşağıdaki hücre aktör-eleştirmen kolunu tek bir tohum için `td_weight` fonksiyonunu çağıran ve her güncellemede hem TD hatasının hem de standartlaştırma öncesi `mc_weight` ağırlığı olan Monte Carlo avantajı `A_mc` değerinin standart sapmasını kaydeden bir ağırlıkla yeniden çalıştırır.

<!--en:72302ea0-->
`trace` kayıtlarından ilk 10 ve son 50 güncelleme boyunca TD hatasının ortanca standart sapmasını Monte Carlo avantajınınkiyle karşılaştırıyor, ortanca varyans oranlarını hesaplıyor ve yığın başına her iki varyansı logaritmik ölçekte çizdiriyoruz:

<!--en:ba2de90c-->
Aynı geçişler üzerinde Monte Carlo avantajı ilk güncellemelerde TD hatasının iki ila üç katı standart sapmaya, yani beş ila on kat daha büyük bir varyansa sahiptir; tüm çalıştırma genelinde ise varyansı TD hatasınınkinin birkaç on katıdır (grafiğin ölçeği logaritmiktir). TD hatası tek bir ödüle ve tek bir geçişe bağlıyken, Monte Carlo avantajı epizotta kalan tüm ödül ve geçişlere bağlıdır. Neredeyse her epizot 500 adımlık kesintiye ulaşmaya başladığında her iki varyans da sert biçimde düşer: TD hatasınınki o aşamada eleştirmen artık doğru tahmin yaptığı için, Monte Carlo avantajınınki ise özyükleme kesilen her epizodun kuyruğunu eleştirmenin değeriyle değiştirdiği için küçülür.

<!--en:f0bcf2cd-->
Varyans tasarrufu gerçektir ancak CartPole üzerinde öğrenmeyi sınırlayan etken bu değildir. REINFORCE güncelleme başına sekiz epizodun ortalamasını alıp ağırlıklarını normalleştirir ve iyi uyumlandırılmış bir temel çizgiyle bu yeterli olur; buna karşılık eleştirmenin yanlılığı, eleştirmen yetişene kadar her güncellemeyi yavaşlatır.

<!--en:ab85078d-->
Özyüklemenin kalıcı üstünlüğü yapısaldır: TD hatası tek bir geçişe ihtiyaç duyduğundan güncelleme epizot bitmeden yapılabilir. Sürekli devam eden bir görevde getiri hiçbir zaman tamamlanmaz ve epizotları binlerce adım süren bir görevde güncelleme başına sekiz epizot on binlerce adım gerektirir. Böyle durumlarda eleştirmen tek seçenektir (alıştırma :exref:`ex_actor-critic-fully-online` tamamen çevrim içi biçimi kurar). Bu iki uç arasında bir ayar düğmesi yer alır: bir adım yerine birkaç adım sonra özyükleme yaparak eleştirmenin yanlılığını daha az üstlenirken varyans tasarrufunun büyük kısmını korumak mümkündür.

<!--en:edef40c8-->
## Çok Adımlı Getiriler ve GAE

<!--en:46000c1f-->
### n-Adımlı Getiriler

<!--en:aa091060-->
Tek adımlı hedef ile Monte Carlo getirisi aynı ailenin iki uç noktasıdır. Örneklenmiş $n$ ödülü dahil edip ardından eleştirmenden özyükleme yapalım:

<!--en:bae22576-->
ve avantaj tahmini olarak $\hat{G}^{(n)}_t-\hat{V}(s_t)$ farkını kullanalım. $n=1$ için bu ifade $\delta_t$ olur; $n$ epizot sonuna ulaştığında ise Monte Carlo avantajına dönüşür. Eklenen her adım, eleştirmenin hatasını bir $\gamma$ çarpanı daha iskonto ederek daha ileri bir durumda değerlendirir ve örneklenmiş bir ödül ile bir geçiş daha ekler. Bu, $n = 4$ değerinin iki etkeni dengelediği zincir örneğindeki ödünleşimdir.

<!--en:b3c92ca0-->
### $\lambda$-Getirisi ve Teleskopik Özdeşlik

<!--en:16327494-->
Tek bir derinlik seçmek yerine ortalamayı hesaplanabilir kılan geometrik ağırlıklarla tüm derinliklerin ortalamasını alabiliriz:

<!--en:c7187455-->
$(1-\lambda)\lambda^{n-1}$ ağırlıklarının toplamı bire eşittir. $\lambda = 0$ noktasında tüm ağırlık tek adımlı tahmindedir. Sonlanan bir epizotta bitişin ötesindeki her derinlik Monte Carlo avantajına eşit olduğundan, $\lambda \to 1$ iken karışım Monte Carlo avantajına yakınsar. Bu şekilde yazıldığında tahmin edicinin her derinliği ayrı ayrı hesaplaması gerekiyormuş gibi görünür. Oysa karışım sadeleştiği için buna gerek kalmaz.

<!--en:4aa5f413-->
**Önerme.** Bu karışım, TD hatalarının iskonto edilmiş bir toplamıdır:

<!--en:42612293-->
**İspat.** Her derinlik teleskopik toplamla TD hatalarına indirgenir: $\sum_{l=0}^{n-1} \gamma^l \delta_{t+l} = \sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t) = \hat{G}^{(n)}_t - \hat{V}(s_t)$; aradaki $\hat{V}$ terimleri çiftler halinde sadeleşir. Bunu :eqref:`eq_lambda_return` içinde yerine koyup iki toplamın sırasını değiştirelim: $l < n$ koşulunu sağlayan $(n, l)$ çifti $(1-\lambda)\lambda^{n-1} \gamma^l \delta_{t+l}$ katkısı yapar; dolayısıyla $\hat{A}^{\textrm{GAE}}_t = \sum_{l \ge 0} \gamma^l \delta_{t+l}\, (1-\lambda) \sum_{n \ge l+1} \lambda^{n-1}$ elde edilir. İçteki geometrik toplam $\lambda^l$ değerine eşittir. $\blacksquare$

<!--en:8f706c1a-->
Bu özdeşlik, tüm derinlikler üzerindeki ortalamayı epizot boyunca uzunlukla doğrusal zamanda çalışan tek bir geriye doğru geçişe dönüştürür; gerçekleştirimler de hesabı bu şekilde yapar :cite:`Schulman.Moritz.Levine.ea.2016`. Epizodik bir görevde toplamlar, $\hat{V} = 0$ olan ve sonrasında ödül gelmeyen sonlanma anında durur; bu nedenle bitişten sonraki her $\delta$ sıfırdır ve sonsuz toplam aynı zamanda sonlu toplama eşittir.

<!--en:46601a7f-->
### Geriye Doğru Tarama Olarak GAE

<!--en:17bbaeda-->
:eqref:`eq_gae_deltas` toplamı, *genelleştirilmiş avantaj tahmini* (generalized advantage estimation, GAE) için doğrudan bir algoritmadır: TD hatalarını hesaplayın, ardından her epizot sınırında yeniden başlayarak bunları $\gamma\lambda$ çarpanıyla geriye doğru biriktirin. Kalan ödül toplamını $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$ yinelemesiyle hesaplayan :numref:`sec_baselines` içindeki `Batch.backward_scan` metodu bu yinelemeyi zaten gerçekleştirir; yalnızca girdisi ve çarpanı değişir.

<!--en:8660bcf5-->
Her iki uç nokta da bir yığın üzerinde doğrulayabileceğimiz birer özdeşliktir. $\lambda = 0$ değerinde tarama doğrudan TD hatalarını döndürür. $\lambda = 1$ değerinde ise sonlanan epizotlar üzerinde teleskopik toplam sonlanmaya kadar ilerler ve kalan ödül toplamı eksi temel çizgiyi, yani :numref:`sec_baselines` içindeki Monte Carlo avantajını döndürür.

<!--en:2544e4b6-->
$\lambda = 1$ özdeşliği sonlanan epizotlar gerektirir. Süre sınırıyla kesilen bir epizotta `gae` eksik geleceği son TD hatası üzerinden özyüklerken, `reward_to_go` fonksiyonu `truncation_bootstrap` onu geri ekleyene kadar geleceği boş kabul eder; yukarıdaki eğitilmemiş politika çubuğu kesintiden çok önce düşürdüğü için doğrulama geçerlidir. Aynı geriye doğru toplamın, her eleştirmen parametresi için sönümlenen bir *uygunluk izi* (eligibility trace) tutan ve epizotları saklamadan veri akışından öğrenen etmenlere uyan TD($\lambda$) adlı çevrim içi bir biçimi de vardır :cite:`Sutton.1988,Elsayed.Vasan.Mahmood.2024`.

<!--en:91dc9a94-->
## $\lambda$-Getirisinin Yanlılığı ve Varyansı

<!--en:82cd75cc-->
### $\lambda$ Taraması

<!--en:486bd1cc-->
Hangi $\lambda$ en iyi eğitimi sağlar? Bu ayar düğmesi yeni bir ağırlık ve yeni bir eleştirmen hedefi gerektirir. Aktör GAE avantajıyla ağırlıklandırılır, eleştirmen ise `lambda_return` fonksiyonunun hesapladığı $\lambda$-getirisine, yani avantaj artı ölçüldüğü başlangıç değerine doğru uyumlandırılır; $\lambda = 0$ noktasında bu, `td_weight` fonksiyonunun tek adımlı hedefidir. :numref:`sec_ppo` kendi eleştirmenini aynı biçimde uyumlandırır.

<!--en:043131ee-->
`gae_weight(lam)` ayar düğmesinin belirli bir konumuna karşılık gelen ağırlık fonksiyonunu döndürür ve `gae_run` bununla tek bir tohum eğitir. `td_weight` fonksiyonunun aksine burada ağırlık standartlaştırılır; çünkü $\lambda = 1$ civarında birkaç onluk varyansla Monte Carlo avantajının ölçeğine sahiptir ve ham ağırlıklar küçük $\lambda$ değerlerinde sınıra takılmazken büyük $\lambda$ değerlerinde üst sınıra çarpardı. Bütçe kısadır (dörder epizotluk 50 güncelleme); dolayısıyla karşılaştırma eleştirmeni hâlâ öğrenilmekte olan bir etmene hangi tahmin edicinin daha çok yardım ettiğini gösterir.

<!--en:0b1ad7ca-->
`sweep` içindeki her $\lambda$ değeri için tohum başına en iyi 20 güncellemeli hareketli ortalama getiriyi (tohumlar arası ortancayla birlikte) raporluyor ve 50 güncelleme boyunca ortanca yığın getirisini çizdiriyoruz:

<!--en:e8a07d4c-->
Tohumlar üzerinden ortancada $\lambda = 0$ ve $\lambda = 0.5$, tavanın çok altında kalarak yaklaşık 150 ila 250 arasında bir en iyi 20 güncelleme penceresine ulaşırken, $\lambda \geq 0.9$ yaklaşık iki kat daha yükseğe çıkar. Tekil tohumlar bu ayrımın iki yanında örtüştüğü için ortancaları karşılaştırıyoruz. Kısa bütçede eleştirmen eğitimin büyük bölümünde hatalıdır ve ona en az yaslanan tahmin ediciler en hızlı öğrenir. Bu, yukarıdaki CartPole karşılaştırmasının diğer uçtan görünümüdür: CartPole üzerinde genç bir eleştirmenin yanlılığı, ortadan kaldırdığı varyanstan daha pahalıya mal olur.

<!--en:86166ce3-->
### Dondurulmuş Politika Yoklaması

<!--en:3c5c641a-->
Eğitim eğrileri tahmin edicinin kalitesini optimizasyon ve değişen verilerle birbirine karıştırır. Yalnızca tahmin ediciyi incelemek için kısmen eğitilmiş bir etmeni donduruyor, sabit parametrelerinde çok sayıda yığın çekiyor ve her $\lambda$ değerinin politika gradyanı tahminini bir referansla karşılaştırıyoruz. Referans, tüm çekimler üzerinden $\lambda = 1$ tahminlerinin ortalamasıdır. Epizotlar süre sınırından önce sonlandığında bu ortalama, ortamın bir modeline ihtiyaç duymadan yansız Monte Carlo gradyanına yaklaşır (alıştırma :exref:`ex_actor-critic-lambda-return-recursion` kesilmiş epizotları inceler). `grad_vec`, tek bir yığının ağırlıklı log-olasılıklarının gradyanını düz bir vektör olarak döndürür.

<!--en:5e036e65-->
Ardından `freeze`, eleştirmeni hâlâ hatalıyken politika gradyanı tahminlerini inceleyebilmemiz için `td_weight` ile sıfırdan bir etmeni `warmup=40` aktör-eleştirmen güncellemesi boyunca (tam bir çalıştırmanın yaklaşık dörtte biri kadar) eğitir:

<!--en:7eb39b9b-->
`probe`, dondurulmuş bir etmende dörder epizotluk 200 yığın çeker ve her $\lambda$ için ortalama tahminin yanlılığını ve tek bir tahminin varyansını (yanlılığı referansın uzunluğuna, varyansı ise uzunluğunun karesine oranlayarak) döndürür. Bunların toplamı, yani yanlılığın karesi artı varyans, tek bir çekimin beklenen karesel hatasıdır.

<!--en:23827e43-->
Dondurulmuş tek bir etmen olası birçok etmen arasından yapılan tek bir çekimdir ve belirli bir etmen için en iyi $\lambda$ değeri onun kendi eleştirmeninin ne ölçüde hatalı olduğuna bağlıdır. Bu nedenle sekiz etmeni donduruyor ve her $\lambda$ için yanlılığın, varyansın ve aynı etmenin $\lambda = 1$ noktasındaki hatasına bölünmüş hatanın etmenler üzerinden ortancasını raporluyoruz:

<!--en:638662b0-->
Dondurulmuş sekiz etmen genelinde ortanca hata $\lambda = 0.9$ veya $0.95$ noktasında en küçüktür ve $\lambda = 1$ hatasının yaklaşık yarısı ila beşte üçü kadardır. Çalıştırmadan çalıştırmaya büyük ölçüde değişen bir farkla $\lambda = 0$ hatasının da altında kalır. $\lambda = 0$ değerinden $\lambda = 1$ değerine gidildikçe yanlılık sıfıra düşerken varyans on kattan fazla artar; artışın büyük bölümü, uzak TD hatalarına ait $(\gamma\lambda)^l$ ağırlığının sönümlenmeyi bıraktığı son adımda gerçekleşir. Tekil etmenler farklılık gösterir: çoğunda en küçük hata $0.9$ veya $0.95$ düzeyindeyken, diğerlerinde aşağıdaki önermenin halihazırda isabetli bir eleştirmen için öngördüğü üzere daha küçük bir $\lambda$ kazanır. Kendi ortalaması referans alındığından $\lambda = 1$ satırının yanlılığı tanım gereği sıfırdır. PPO gerçekleştirimlerindeki yaygın varsayılan değer $\lambda = 0.95$ olarak seçilir :cite:`Schulman.Wolski.Dhariwal.ea.2017`.

<!--en:34b39483-->
### İç Optimumun Kaynağı

<!--en:32ec377b-->
En iyi $\lambda$ neden uç noktaların kesin olarak arasında yer alır? Kusursuz bir eleştirmen karşıtlık yoluyla yanıtı verir.

<!--en:6bb1fa9a-->
**Önerme.** Eleştirmenin tam olduğunu ($\hat{V} = V^\pi$) ve epizotların süre sınırı bulunmadığını varsayalım. Bu durumda her $\lambda$, $A^\pi(s_t, a_t)$ için yansız bir tahmin verir ve

<!--en:f8357cbe-->
dolayısıyla tahminin hatası $\lambda = 0$ noktasında en küçüktür.

<!--en:e7d3026d-->
**İspat.** Tam bir eleştirmenle herhangi bir durumdaki TD hatasının o durum verildiğinde koşullu ortalaması sıfırdır: bir önceki bölümün eylem üzerinden ortalaması alınmış özdeşliği uyarınca $\mathbb{E}[\delta_{t+l} \mid s_{t+l}] = \sum_a \pi(a \mid s_{t+l})\, Q^\pi(s_{t+l}, a) - V^\pi(s_{t+l}) = 0$ olur. Markov özelliği gereği bu eşitlik $s_{t+l}$ adımına kadarki tüm geçmiş verildiğinde de geçerlidir; $l \geq 1$ için bu geçmiş $s_t$, $a_t$ ve daha önceki tüm TD hatalarını içerir. Dolayısıyla :eqref:`eq_gae_deltas` içindeki $l \geq 1$ koşulunu sağlayan her terimin $(s_t, a_t)$ verildiğinde ortalaması sıfırdır ve tahminin ortalaması $\mathbb{E}[\delta_t \mid s_t, a_t] = A^\pi(s_t, a_t)$ olur. $k < l$ için $\mathbb{E}[\delta_{t+k}\, \delta_{t+l} \mid s_t, a_t]$ çapraz terimi de aynı nedenle sıfırlanır ve geriye kareler toplamı kalır. Her karesel terim negatif değildir ve $(\gamma\lambda)^{2l}$ ağırlığı $\lambda$ ile büyürken ortalama değişmez; bu yüzden ortalama karesel hata $\lambda$ ile büyür. $\blacksquare$

<!--en:c426439a-->
Tam bir eleştirmen varken örneklenmiş kuyruk yalnızca gürültü ekler ve tek adımlı TD hatası en iyisidir. Dolayısıyla bir iç optimum, eleştirmenin hatasını ölçer: eleştirmen hatalı olduğu için var olur ve eleştirmen iyileştikçe $\lambda = 0$ yönüne kaymalıdır; alıştırma :exref:`ex_actor-critic-bias-of-gae` bunu dondurulmuş bir politikada sınar. Varsayılan $\lambda = 0.95$ seçimi bu anlamda eğitim sırasında eleştirmenlerin genellikle ne kadar isabetli olduğuna dair bir ifadedir.

<!--en:dda65763-->
### Eleştirmen mi Grup Temel Çizgi mi?

<!--en:76c9f2ba-->
Öğrenilmiş bir eleştirmen avantajı tahmin etmenin bir yoludur. :numref:`sec_baselines` bir diğerini, aynı başlangıç durumundan alınan birkaç örneği birbiriyle karşılaştıran grup temel çizgiyi tanıtmıştı. Hangisinin kullanılacağı bu bölümdeki ödünleşimden anlaşılır. Ödüllerin her adımda geldiği, epizotların uzun sürdüğü ve durumları değerlendirmenin ucuz olduğu yerlerde eleştirmen daha iyi bir tahmin edicidir: öğrendikçe hatası küçülür ve epizot bitmeden güncelleme yapılmasına olanak tanır. Her epizodun tek bir ödülle bittiği ve örneklerin pahalı olduğu yerlerde, örneğin bir dil modeli bir istemi yanıtlayıp bir denetleyici yanıtı notlandırdığında ise grup temel çizgisi daha iyi bir tahmin edicidir. Bir eleştirmenin her yanıtın her ön ekinden nihai notu tahmin etmesi gerekirdi; bu ise başlı başına zor bir regresyon problemidir. Oysa aynı isteme verilen diğer yanıtlar ikinci bir ağa gerek bırakmadan bir temel çizgi sunar. Ağırlıklarını :numref:`sec_baselines` içinde türettiğimiz GRPO bu tercihi yapar.

<!--en:0177a1e8-->
Sahada kullanılan aktör-eleştirmen gerçekleştirimleri de tam epizotlar toplamaz. Birçok ortamı paralel olarak sabit sayıda adım boyunca ilerletir, epizotların bitip bitmediğine bakmaksızın her parçayı orada keser ve güncelleme yapar. Bu kesinti bir süre sınırı gibi işlenir: tamamlanmamış bir parçanın son TD hatası kesinti noktasındaki eleştirmen değerinden özyükleme yapar (`td_target` fonksiyonunun kesilmiş bir epizotta yaptığı da budur) ve `gae` geriye doğru taraması her kesintide yeniden başlar. Sabit uzunluklu parçalar güncellemeler arasındaki aralığı epizot uzunluğundan bağımsız kılar; bu, tam epizot yığınlarının kullanmadan bıraktığı yapısal özyükleme özelliğidir.

<!--en:cd5cc470-->
Artık tek bir geçişten bir politikayı güncelleyebiliyor ve örneklenmiş kuyruğun ne kadarını tutacağımızı seçebiliyoruz: tek adım için TD hatası, tüm derinliklerin geometrik karışımı için $\lambda$-getirisi ve bu karışımı tek bir geriye doğru geçişte hesaplamak için GAE. CartPole üzerinde en iyi seçim kuyruğun büyük bölümünü tutan $0.95$ civarındaki $\lambda$ değeridir, çünkü eğitimin büyük kısmında eleştirmen henüz gençtir. :numref:`sec_deeprl` içindeki iki sınır ise varlığını korur: her yığın tek bir aktör adımı için kullanılıp atılır ve bu adımın politikayı ne kadar uzağa taşıyacağını hiçbir şey sınırlamaz. :numref:`sec_ppo` her ikisini de ele alır.

<!--en:30ac03ff-->
## Özet

<!--en:e63e70cc-->
Bir aktör-eleştirmen yöntemi, politika gradyanını örneklenmiş getiri yerine öğrenilmiş bir eleştirmenin TD hatasıyla ağırlıklandırır. Tam bir eleştirmenle TD hatası avantajın tek geçişlik yansız bir örneğidir; öğrenilmiş bir eleştirmenle ise örneklenmiş kuyruğun varyansını eleştirmenin yanlılığıyla takas eder ve eleştirmenin kendi güncellemesi örneklenmiş politika değerlendirmenin bir yarı gradyan adımıdır. CartPole üzerinde eşit eleştirmen bütçeleriyle Monte Carlo ağırlığı tavana daha az ortam adımında ulaşır; çünkü genç eleştirmenin yanlılığı ortadan kaldırdığı varyanstan daha çok zarar verir. Özyüklemenin kalıcı üstünlüğü ise güncellemenin tamamlanmış bir epizoda ihtiyaç duymamasıdır. $n$ adımlı getiriler ve $\lambda$-getirisi iki ağırlık arasında aradeğerleme yapar ve GAE, $\lambda$-getirisini TD hatalarının geriye doğru bir taraması olarak hesaplar. Dondurulmuş bir politikada hata $\lambda = 0.9$ ile $0.95$ arasında en küçük değerini alır; tam bir eleştirmenle en küçük hata $\lambda = 0$ noktasında elde edileceğinden iç optimum eleştirmenin hatasını ölçer.

<!--en:2294243a-->
## Alıştırmalar

<!--en:010374b1-->
1. **Özyüklemeli ağırlığın yanlılığı.** :numref:`sec_baselines` içindeki koşullu sıfır ortalama özdeşliği, mevcut durumun herhangi bir $b(s_t)$ fonksiyonunun gradyanı yanlı kılmadan $\boldsymbol{\psi}_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ skor ağırlığından çıkarılmasına izin verir. Eleştirmenin hatasını $e(s) = \hat{V}(s) - V^{\pi}(s)$ ile gösterin ve her iki değerin de sıfır olduğu terminal durumlarda $e = 0$ alın.
    1. :eqref:`eq_td_error_v` içindeki TD hatasının, tam eleştirmen $V^{\pi}$ için TD hatası $\delta^{\pi}_t$ olmak üzere $\delta_t = \delta^{\pi}_t + \gamma\, e(s_{t+1}) - e(s_t)$ biçiminde ayrıştığını gösterin. Özdeşlik iki hata teriminden birini ortadan kaldırır. Diğer terim için özdeşlik ispatının hangi adımı geçersiz kalır?
    1. $t$ adımındaki $\mathbb{E}[\delta_t\, \boldsymbol{\psi}_t]$ teriminin $\mathbb{E}[A^{\pi}(s_t, a_t)\, \boldsymbol{\psi}_t]$ değerine göre yanlılığının, $\bar{e}(s, a) = \mathbb{E}[e(s_{t+1}) \mid s_t = s, a_t = a]$ olmak üzere $\gamma\, \mathbb{E}\big[\bar{e}(s_t, a_t)\, \boldsymbol{\psi}_t\big]$ olduğunu gösterin. $e$ üzerindeki hangi koşul altında yanlılık sıfırlanır? Bunun için $\hat{V} = V^{\pi}$ koşulu zorunlu mudur?
    1. Eleştirmenin sonlanmayan her durumu aynı $c > 0$ sabiti kadar fazla tahmin ettiğini varsayın. Bir eylemin epizodu sonlandırdığı, diğerinin ise sonlandırmadığı bir durumda yanlılık hangi eylemi kayırır ve $c < 0$ olduğunda ne değişir? Adım başına $1$ ödeyen CartPole görevinde yeni ilklenmiş bir eleştirmen sıfıra yakın değerler tahmin ederken $V^{\pi}$ pozitiftir. Bu model, eğitimin başlarında yanlılığın politikayı hangi yöne iteceğini öngörür?
   :exlabel:`ex_actor-critic-why-baseline-argument-does`

<!--en:708dffcc-->
1. [code] **En iyi özyükleme derinliği.** Bu bölümdeki zincir örneğini ele alın: $\sigma = 0.15$, $\gamma = 0.97$ ve eleştirmen hatası $e(s) = 0.5\,(1 - s/9)^2$.
    1. $0$ durumundan başlayan $n$ derinlikli hedefin $\gamma^n e(n)$ yanlılığını ve $\sigma^2 (1 - \gamma^{2n}) / (1 - \gamma^2)$ varyansını türetin. Ardından her derinlik için $20{,}000$ açılım benzetimi yapın, ölçülen ortalama karesel hataları formüllerle karşılaştırın ve en iyi derinliğin $n = 4$ olduğunu doğrulayın.
    1. Eleştirmenin hatasını sonlanmayan her durumda sabit $e(s) = 0.5$ ile değiştirin. $n \leq 9$ için ortalama karesel hatanın

       $$\frac{\sigma^2}{1 - \gamma^2} + \gamma^{2n} \Big( 0.25 - \frac{\sigma^2}{1 - \gamma^2} \Big),$$

       olduğunu ve dolayısıyla her $\sigma$ için özyüklemeli derinlikler üzerindemonoton davrandığını gösterin. $n = 10$ Monte Carlo hedefi de dahil edildiğinde ifade monoton kalır mı? Böyle bir eleştirmen için hangi derinlikler en iyi olabilir ve $\sigma = 0.15$ değerinde hangisi en iyidir?
    1. Azalan hata modeline geri dönün ve $\sigma = 0.04$ ile $\sigma = 0.3$ için en iyi derinliği bulun. Optimum noktanın hareket ettiği yönü açıklayın.
   :exlabel:`ex_actor-critic-optimal-bootstrap-depth`

<!--en:fa7c97df-->
1. [code] **Eleştirmen geçişleri ve güncellemelerin sırası.** `td_weight`, yığın başına eleştirmene `critic_steps` adet regresyon geçişi yaptırır ve her geçişten önce `td_target` değerini yeniden hesaplar.
    1. Aktör-eleştirmen kolunu $\{1, 5, 20\}$ kümesindeki `critic_steps` değerleriyle ikişer tohum üzerinden yeniden çalıştırın ve eğrileri çizin. Geçiş sayısı öğrenme hızını ve $500$ tavanı yakınındaki davranışı nasıl değiştirir?
    1. Bunun yerine hedefi yığın başına bir kez hesaplayın ve `d2l.fit_value(ac, b.obs, target, num_steps=critic_steps)` ile uyumlandırın. Aynı iki tohumu $20$ geçişle eğitin. Durumlar arası genellemeyi göz ardı edersek sabit bir hedefle tek bir yığın sırasında bir ödülün $\hat{V}$ üzerindeki etkisi epizot boyunca geriye doğru kaç adım ilerleyebilir? Her geçişten önce yeniden hesaplanan bir hedefle en fazla kaç adım ilerleyebilir? $20$ geçişte sabit hedef ve yeniden hesaplanan hedef eğrileri arasındaki farkı açıklamak için bu iki yanıtı kullanın.
    1. Aktörün, yığın toplandığında geçerli olan eleştirmenin TD hatalarıyla ağırlıklandırılması için `delta` değerini hesaplayan satırı eleştirmen geçişlerinin üstüne taşıyın. Her iki sıralama altında onar tohum eğitin ve son on yığınının ortalaması 300 değerinin altında kalan çalıştırmaları sayın. Sıralama neden bir geçişe kıyasla yirmi geçişte daha fazla önem taşır?
   :exlabel:`ex_actor-critic-critic-passes`

<!--en:74a551db-->
1. **$\lambda$-getirisi özyinelemesi.** `gae_weight` fonksiyonunun eleştirmeni uyumlandırdığı hedefi $G^{\lambda}_t = \hat{A}^{\textrm{GAE}}_t + \hat{V}(s_t)$ ile gösterin.
    1. :eqref:`eq_gae_deltas` ifadesinden yola çıkarak bir epizot içinde $\hat{A}^{\textrm{GAE}}_t = \delta_t + \gamma \lambda\, \hat{A}^{\textrm{GAE}}_{t+1}$ olduğunu gösterin ve kendi epizodunun son adımı olmayan, sonlanmamış bir adımda

       $$G^{\lambda}_t = r_t + \gamma \big( (1 - \lambda)\, \hat{V}(s_{t+1}) + \lambda\, G^{\lambda}_{t+1} \big).$$

       eşitliğinin sağlandığı sonucuna varın. Özyineleme, normal sonlanan bir epizodun son adımında ve süre sınırının kestiği bir epizodun son adımında neye dönüşür?
    1. Bir epizodun $T$ adım sonra kesildiğini ve son `next_obs` değerinin $s_T$ olduğunu varsayın. Bu epizodun $t$ adımında `b.gae(value_fn, gamma, 1.0)` değerinin `b.reward_to_go(gamma) - value_fn(b.obs)` farkını tam olarak $\gamma^{T-t}\, \hat{V}(s_T)$ kadar aştığını gösterin. Genel $\lambda$ için $G^{\lambda}_t$ büyüklüğünün $\hat{V}(s_T)$ değerine göre türevini hesaplayın. $\lambda < 1$ olduğunda kesinti noktasındaki eleştirmen değeri, kesilmiş bir epizodun hangi adımlarını etkiler?
    1. :eqref:`eq_gae_deltas` içindeki $\delta_{t+l}$ ağırlığı $(\gamma \lambda)^l$ değeridir. Bu ağırlığın $l = 0$ değerinin yarısına düştüğü adım sayısı olan yarı ömrü ($\tau$) türetin ve $\gamma = 0.99$ değerinde $\lambda \in \{0.5, 0.9, 0.95, 1\}$ için hesaplayın. Dondurulmuş politika yoklamasının yazdırdığı varyans en çok $\lambda = 0.95$ ile $\lambda = 1$ arasında artar. Bunu yarı ömürlerle ilişkilendirin.

   *Richard S. Sutton ve Andrew G. Barto'nun
   [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf)
   kitabındaki Alıştırma 12.1 ve 12.2'den uyarlanmıştır.*
   :exlabel:`ex_actor-critic-lambda-return-recursion`

<!--en:b2e3d594-->
1. [extended] **Tamamen çevrim içi öğrenme.** ● :eqref:`eq_actor_critic` güncellemesi hiçbir yığın kullanmadan her geçişten sonra uygulanabilir: sonlanmada maskelenmiş tekil $r_t + \gamma\, \hat{V}(s_{t+1})$ hedefine doğru bir eleştirmen adımı ve `td_weight` içinde olduğu gibi doğrudan $\delta_t$ ile ağırlıklandırılmış bir aktör adımı.
    1. Bu çeşitlemeyi bir uzunluklu dizilere uygulanan `d2l.fit_value` ve `policy_step_clip` ile gerçekleştirin. Tek bir `train` aktör-eleştirmen çalıştırmasının ortam adımlarını sayın ve çevrim içi çeşitlemeye aynı adım bütçesini verin. `ActorCritic.mlp` varsayılan öğrenme oranında ve `cartpole_agent` içine `lr` olarak geçirilen on kat daha küçük bir oranda üçer tohum eğitip eğrileri yığınlı döngünün eğrileriyle karşılaştırın.
    1. Ardışık güncellemeler artık tek bir epizodun ardışık durumlarından gelir. Neler ters gider? Bir deneyim tekrarı tamponu geçmiş geçişleri saklar ve onlardan tekdüze çekilen mini yığınlar üzerinde eğitim yapar. Bu yapı söz konusu aksaklıklardan hangisini giderir? Aktörün skor fonksiyonu güncellemesi neden doğrudan tekrarlanan geçişler üzerinde eğitilemez?
    1. Paralel ortamlar bir tekrar tamponuna gerek kalmadan verideki korelasyonu kırar :cite:`Mnih.Badia.Mirza.ea.2016`. Sekiz CartPole ortamını eşzamanlı ilerletin ve her ortamdan birer tane gelen sekiz geçişlik her dilim üzerinde güncelleme yapın. Bu yöntem aksaklıklardan hangisini onarır, hangisini olduğu gibi bırakır?
   :exlabel:`ex_actor-critic-fully-online`

<!--en:0fd97653-->
1. [code] **Gradyan normları ve üst sınır.** ● `policy_step_clip` fonksiyonunun raporladığı norm, $\hat{A}_t$ aktörün ağırlığı (`mc_weight` içindeki normalleştirilmiş Monte Carlo avantajı ve `td_weight` içindeki ham TD hatası) ve $\boldsymbol{\psi}_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ olmak üzere $\hat{\mathbf{g}} = \frac{1}{N} \sum_t \hat{A}_t\, \boldsymbol{\psi}_t$ vektörünün normudur. `runs` çıktısının son sütunu her güncelleme için bu değeri kaydeder.
    1. `runs` içindeki iki kolun ortanca normunu karşılaştırın. $N$ terimi bağımsız ve özdeş dağılımlı kabul ederek şunu gösterin:

       $$\mathbb{E}\big[\|\hat{\mathbf{g}}\|^2\big] = \big\|\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]\big\|^2 + \frac{1}{N} \Big( \mathbb{E}\big[\|\hat{A}_t\, \boldsymbol{\psi}_t\|^2\big] - \big\|\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]\big\|^2 \Big).$$

       Ağırlığı kendi sinyali olan $\mathbb{E}[\hat{A}_t \mid s_t, a_t] - \mathbb{E}[\hat{A}_t \mid s_t]$ kısmına ve geri kalanına ayırın; $\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]$ beklentisine yalnızca sinyalin katkıda bulunduğunu gösterin. Birim varyanslı bir ağırlığın kalan kısmının büyük olması norma ne yapar?
    1. `freeze(0)` etmeninde `d2l.rollout` ile sekizer epizotluk 50 yığın çekin. Her yığın için TD hatası ve `b.reward_to_go(gamma) - ac.value_np(b.obs)` Monte Carlo avantajı üzerinde hem doğrudan hem de her ağırlık vektörünü yığın içinde rastgele karıştırdıktan sonra `grad_vec(ac, b, d2l.standardize(w))` normunu hesaplayın. Her iki ağırlığı normalleştirmek, `td_weight` içindeki ham TD hatasının taşıdığı ölçek farkını kaldırır. Rastgele karıştırma neyi ortadan kaldırır? Her tahmin edicinin normu kendi karıştırılmış sürümünün normuyla karşılaştırıldığında nasıl görünür?
    1. Aktör-eleştirmen kolunu her yığında (`td_weight` içindeki) `delta` standart sapmasını ve (`train` içindeki) adımın aktör parametrelerinde yarattığı değişimin normunu kaydedecek biçimde değiştirin. Üç kural altında onar tohum eğitin: yazıldığı haliyle, `clip=float('inf')` ile ve ağırlık olarak `d2l.standardize(delta)` kullanarak. Her kural altında ilk on ve son elli güncelleme boyunca parametre değişimini karşılaştırın ve 475 düzeyine ulaştıktan sonra hareketli ortalaması 300 değerinin altına düşen çalıştırmaları sayın. Eleştirmen gürültüsüne doğru küçülen bir ağırlığı normalleştirmenin eğitimin ilerleyen evrelerinde neden zarar verebildiğini ve Adam altında üst sınırın neyi değiştirdiğini açıklamak için kaydedilen standart sapmaları ve Adam'ın koordinat bazlı ölçeklemesini kullanın.
   :exlabel:`ex_actor-critic-gradient-norms`

<!--en:405ad163-->
1. [code] **GAE yanlılığı.** ● :exref:`ex_actor-critic-why-baseline-argument-does` numaralı problem $\delta_t$ ağırlığının yanlılığını $e = \hat{V} - V^{\pi}$ eleştirmen hatası cinsinden bulmuştu. Bu problem sonucu her $\lambda$ değerine genişletir; sonlanma anında ve sonrasında $e = 0$ olmak üzere sonlanan epizotları ele alın.
    1. $\delta^{\pi}$, $V^{\pi}$ değer fonksiyonunun TD hatası olmak üzere şunu gösterin:

       $$\hat{A}^{\textrm{GAE}}_t = \sum_{l \geq 0} (\gamma \lambda)^l\, \delta^{\pi}_{t+l} - e(s_t) + (1 - \lambda) \sum_{k \geq 1} \gamma^k \lambda^{k-1}\, e(s_{t+k}),$$

       İç optimum önermesiyle birlikte, gradyan tahmininin $t$ adımındaki teriminin yanlılığının $\mathbf{c}_k = \mathbb{E}[e(s_{t+k})\, \boldsymbol{\psi}_t]$ olmak üzere $\mathbf{b}(\lambda) = (1 - \lambda) \sum_{k \geq 1} \gamma^k \lambda^{k-1}\, \mathbf{c}_k$ olduğu sonucuna varın.
    1. Sabit bir $\mathbf{c}_1$ vektörü ve bir $0 \leq q \leq 1$ sayısı için $\mathbf{c}_k = q^{k-1} \mathbf{c}_1$ olduğunu, yani eylemin sonraki durumlardaki eleştirmen hatası üzerindeki etkisinin geometrik olarak azaldığını varsayın. $\|\mathbf{b}(\lambda)\| / \|\mathbf{b}(0)\| = (1 - \lambda) / (1 - \gamma \lambda q)$ olduğunu gösterin ve bu oranı $\gamma = 0.99$ değerinde $q = 1$ ve $q = 0.9$ için `lams` içindeki değerlerde hesaplayın. Dondurulmuş politika yoklamasındaki sekiz etmenin her biri için her $\lambda$ değerindeki yanlılığını $\lambda = 0$ yanlılığına bölün ve sonuçları öngörülen oranlarla karşılaştırın. Hangi $q$ uyum sağlar? Bir oran $1$ değerini aşarsa bu durum $\mathbf{c}_k$ vektörleri hakkında ne söyler?
    1. `freeze(0)` politikasını sabit tutun ve yalnızca eleştirmenini uyumlandırmayı sürdürün: aktör adımı olmaksızın eleştirmen geçişlerini 50 yığın daha çalıştırın ve yoklamayı tekrarlayın. Sabit bir politikada eleştirmen daha uzun süre uyumlandırıldıkça bağıl yanlılık ve tek çekim hatası en küçük olan $\lambda$ nasıl hareket eder? Ölçülen optimum, önermenin tam bir eleştirmen için öngördüğü $\lambda = 0$ noktasına doğru kayar mı?
   :exlabel:`ex_actor-critic-bias-of-gae`

<!--en:741da015-->
[Tartışmalar](https://d2l.discourse.group/t/36801)

<!--en:f3cb366d-->
Aktör-Eleştirmen Yöntemleri ve Genelleştirilmiş Avantaj Tahmini<br>**avantaj olarak TD hatası · yarı gradyan eleştirmenler · yanlılık–varyans ödünleşimi · n adımlı getiriler · GAE geriye doğru taraması**

<!--en:8e5f789f-->
::: {.slide title="Güncelleme Yapmadan Önce Neden Bir Epizodun Bitmesini Bekleyelim?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:2f0fa2b9-->
- **Monte Carlo darboğazı:** $\hat{G}_t - \hat{V}(s_t)$ ile ağırlıklandırmak sonlanmayı bekler ve kalan tüm adımlar boyunca yüksek kuyruk varyansı biriktirir.

<!--en:e6f4c2ec-->
- **Aktör-Eleştirmen sentezi:** $\hat{V}(s_{t+1})$ halihazırda $\hat{G}_{t+1}$ değerini tahmin ettiğinden, örneklenmiş kuyruk yerine eleştirmenin tahminini koyarak kalan epizot varyansını genç eleştirmen yanlılığıyla takas ederiz.

<!--en:3ad198c4-->
::: {.slide title="Bir Kritikle Kalan Ödül Toplamını Özyükleme"}

<!--en:fea45a4a-->
[TD Avantajı]{.kicker}

<!--en:888d2dc6-->
$\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$ kalan ödül toplamı yinelemesini bir adım açıp $\hat{G}_{t+1}$ yerine $\hat{V}(s_{t+1})$ koymak, referans değeri çıkarılmış $\hat{G}_t - \hat{V}(s_t)$ ağırlığını **zamansal fark (TD) hatasına** dönüştürür:

<!--en:3b4151fc-->
**Sonlanma ve Kesilme:** Özyükleme yalnızca `terminated` doğru olduğunda sıfırlanır ($\hat{V}(s_{\textrm{term}}) = 0$); 500 adımlık süre sınırındaki `truncated` kesmesinde çubuk düşmemiştir ve gelecekteki değer sıfır değildir.

<!--en:b86ae5e7-->
::: {.slide title="CartPole Üzerinde Tek Bir Geçişi Elle İzleme"}

<!--en:21490583-->
[Somut Sezgi]{.kicker}

<!--en:afbbe55f-->
- **Kalibre edilmiş eleştirmen ($\hat{V}(s) = 100$):** Ayakta kalmak $\delta_t = 1 + 0.99(100) - 100 = 0$ verir; çubuğu düşürmek (`terminated`) ise $\delta_t = 1 + 0 - 100 = -99$ verir.

<!--en:bfd3b994-->
- **Yeni ilklenmiş eleştirmen ($\hat{V}(s) \approx 0$):** Hem ayakta kalma hem de düşme bire bir aynı pozitif $\delta_t \approx +1$ TD hatasını üreterek eleştirmen yetişene kadar aktöre hiçbir şey öğretmez.

<!--en:07d7b39a-->
::: {.slide title="Kusursuz Bir Eleştirmen Yansız Bir Avantaj Örneği Verir"}

<!--en:014e75ac-->
[Kuramsal Temel]{.kicker}

<!--en:4c2babd6-->
- **Mevcut durum hatası yok olur:** $e(s_t) = \hat{V}(s_t) - V^\pi(s_t)$ hatası yalnızca $s_t$ durumuna bağlıdır ve politika gradyanında ortalaması sıfır olur.

<!--en:eb24e44e-->
- **Sonraki durum eşleşmesi:** $\gamma e(s_{t+1})$ hatası, $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ üzerinden $a_t$ eylemine bağlıdır ve aktör güncellemesini yanlı hale getirir.

<!--en:22cb3ce7-->
::: {.slide title="Eleştirmende Yarı Gradyan Politika Değerlendirmesi"}

<!--en:ae66fdcb-->
[Eleştirmen Mekaniği]{.kicker}

<!--en:cb73393c-->
- **Örneklenmiş Bellman geri aktarımı:** $\hat{V}_w(s_t)$ tahminini tek adımlı $y_t = r_t + \gamma \hat{V}_w(s_{t+1})$ hedefine doğru regresyonla yaklaştırır.

<!--en:4722814d-->
- **Neden yarı gradyan?** `td_target`, türevlerin yalnızca $\hat{V}_w(s_t)$ tahmini üzerinden alınması için $y_t$ üzerinden gradyan akışını durdurur.

<!--en:7cab5db0-->
::: {.slide title="On Durumlu Bir Zincirde Yanlılık–Varyans Ödünleşimi"}

<!--en:31238753-->
[Kapalı Biçimli Analiz]{.kicker}

<!--en:fe1ab023-->
- Genç bir eleştirmenin azalan $e(s) = 0.5(1 - s/9)^2$ hatasına sahip olduğu 10 durumlu belirlenimci bir zinciri ($s \to s+1$, ödül gürültüsü $\sigma = 0.15$, $\gamma = 0.97$) ele alın.

<!--en:698f5425-->
- $n$ adımlı bir hedef $n$ ödül örnekler ve $n$ durumunda özyükleme yapar:
  $$\textrm{Bias}(n) = \gamma^n e(n), \quad \textrm{Var}(n) = \sigma^2 \frac{1 - \gamma^{2n}}{1 - \gamma^2}$$

<!--en:6de3f706-->
- **İç en iyi nokta ($n = 4$):** $\textrm{MSE} = \textrm{Bias}^2 + \textrm{Var}$ değeri $n=1$ noktasındaki $0.17$ düzeyinden $n=4$ noktasında $0.10$ düzeyine düşer, ardından $n=10$ (Monte Carlo) noktasında yeniden $0.17$ düzeyine yükselir.

<!--en:0b94c5ac-->
::: {.slide title="Tek Bir Skalerle Yürütülen İki Parametre Güncellemesi"}

<!--en:1f34cfe9-->
[Aktör-Eleştirmen Döngüsü]{.kicker}

<!--en:3c971ad6-->
- Her $(s_t, a_t, r_t, s_{t+1})$ geçişi, her iki ağı da yönlendiren tek bir skaler $\delta_t = r_t + \gamma \hat{V}_w(s_{t+1}) - \hat{V}_w(s_t)$ TD hatası üretir:
  $$w \leftarrow w + \alpha\, \delta_t\, \nabla_w \hat{V}_w(s_t)$$
  $$\theta \leftarrow \theta + \eta\, \delta_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

<!--en:d4471ad1-->
- **İki zaman ölçeği gereksinimi (Konda ve Tsitsiklis, 2000):** Aktör eleştirmenden daha hızlı hareket ederse güncelliğini yitirmiş değer tahminlerine tırmanır; eleştirmenin $V^{\pi_\theta}$ değerini izleyebilmesi için daha hızlı güncellenmesi gerekir (yığın başına `critic_steps = 20` geçiş).

<!--en:506d00e0-->
::: {.slide title="Adam Altında Aktör Gradyanlarını Sınırlandırma" only="pytorch"}

<!--en:f3cf294d-->
[Optimizasyon Mekaniği]{.kicker}

<!--en:eca6a08f-->
Gradyan normunu `grad_clip = 0.5` ile sınırlandırırken aktörü ham (normalleştirilmemiş) TD hataları üzerinden güncelliyoruz:

<!--en:7876bdac-->
**Adam ile neden ham $\delta_t$ kullanılır?** Eleştirmen yakınsadıkça $\textrm{std}(\delta_t)$ değeri $\sim 3.0$ düzeyinden $\le 0.1$ düzeyine (çoğunlukla eleştirmen gürültüsüne) iner. Adam gradyan karelerinin uzun süreli hareketli ortalamasına ($\beta_2 = 0.999$) böldüğü için, küçülen ham TD hataları tavana yaklaşıldığında etkin adım büyüklüğünü doğal biçimde $\sim 8\times$ azaltır; oysa yığın içinde standartlaştırılmış TD hataları geç evredeki eleştirmen gürültüsünü büyütürdü.

<!--en:54ba8c42-->
::: {.slide title="Adam Altında Aktör Gradyanlarını Sınırlandırma" only="jax"}

<!--en:f3cf294d-2-->
[Optimizasyon Mekaniği]{.kicker}

<!--en:eca6a08f-2-->
Gradyan normunu `grad_clip = 0.5` ile sınırlandırırken aktörü ham (normalleştirilmemiş) TD hataları üzerinden güncelliyoruz:

<!--en:54bb5e53-->
::: {.slide title="Adam Altında Aktör Gradyanlarını Sınırlandırma (Devamı)" only="jax"}

<!--en:f3cf294d-3-->
[Optimizasyon Mekaniği]{.kicker}

<!--en:a6e0e4cb-->
`policy_step_clip` yığını doldurur ve derlenmiş, üst sınırlı adımı çalıştırır:

<!--en:7876bdac-2-->
**Adam ile neden ham $\delta_t$ kullanılır?** Eleştirmen yakınsadıkça $\textrm{std}(\delta_t)$ değeri $\sim 3.0$ düzeyinden $\le 0.1$ düzeyine (çoğunlukla eleştirmen gürültüsüne) iner. Adam gradyan karelerinin uzun süreli hareketli ortalamasına ($\beta_2 = 0.999$) böldüğü için, küçülen ham TD hataları tavana yaklaşıldığında etkin adım büyüklüğünü doğal biçimde $\sim 8\times$ azaltır; oysa yığın içinde standartlaştırılmış TD hataları geç evredeki eleştirmen gürültüsünü büyütürdü.

<!--en:e804c3f4-->
::: {.slide title="Yığınlı Uyumlu-TD Aktör-Eleştirmen Döngüsü"}

<!--en:ce0f4436-->
[Gerçekleştirim]{.kicker}

<!--en:a2775fc9-->
Her güncelleme 8 epizotluk bir açılım toplar, eleştirmeni taze hesaplanan tek adımlı hedeflere karşı `critic_steps = 20` geçiş boyunca yeniden uyumlandırır ve kırpılmış tek bir aktör adımı atar:

<!--en:54532a0e-->
::: {.slide title="Yığınlı Aktör-Eleştirmende Üç Sistem Tercihi"}

<!--en:17e72255-->
[Tasarım Kararları]{.kicker}

<!--en:d0b6fb39-->
- **1. Aktörü puanlamadan *önce* eleştirmeni yeniden uyumlandırma:** `b` üzerindeki 20 uyumlu-TD geçişi $\delta_t$ hesaplanmadan önce çalışır; böylece aktör ağırlıkları eleştirmenin hatasını daha az taşır.

<!--en:2cccc504-->
- **2. Her geçişte hedefleri yeniden hesaplama:** 20 adımlık döngünün içinde `b.td_target` çağırmak ödülü yığın başına geriye doğru 20 adıma kadar yayar.

<!--en:56e1b092-->
- **3. Ham $\delta_t$ + gradyan üst sınırı $0.5$:** Adam altında başlangıçtaki büyük TD adımlarını sınırlarken geç evredeki eleştirmen gürültüsünü büyütmekten kaçınır.

<!--en:3af76e05-->
::: {.slide title="CartPole Üzerinde Özyüklemeli ve Monte Carlo Ağırlıkları"}

<!--en:5b1e3b8b-->
[Deneysel Karşılaştırma]{.kicker}

<!--en:267a7970-->
- Yalnızca ağırlığın etkisini yalıtmak için `mc_weight`, REINFORCE yöntemine bire bir aynı `critic_steps = 20` regresyon geçişini ve `0.5` gradyan normu sınırını verir.

<!--en:0bd727e8-->
- 40 tohum üzerinden **REINFORCE + temel çizgi**, tek adımlı aktör-eleştirmene göre $15\%$–$35\%$ daha az ortam adımı kullanarak en az 35 tohumda 450 getirisine daha önce ulaşır.

<!--en:e7bfbeaf-->
- Gradyan üst sınırı aktör-eleştirmen güncellemelerinin $20\%$–$40\%$ kadarında (başlangıçtaki normalleştirilmemiş $\delta_t$ yüzünden) tetiklenirken REINFORCE güncellemelerinin $0\%$ kadarında tetiklenir.

<!--en:5f53ab89-->
::: {.slide title="Genç Eleştirmen Yanlılığı Erken CartPole Öğrenmesini Neden Yavaşlatır?"}

<!--en:858fcfb2-->
[Tanılayıcı Çözümleme]{.kicker}

<!--en:6fbef916-->
- Her iki ağırlığı bire bir aynı yörüngeler üzerinde ölçmek, TD hatasının varyansının Monte Carlo avantajının varyansından **$25\times$ ila $60\times$ daha küçük** olduğunu doğrular.

<!--en:8ffee643-->
- **Düşük varyans CartPole üzerinde neden kazanmaz?** CartPole ödülü adım başına belirlenimci $+1$ değeridir ve 500 adımlık kesme sınırında yapılan özyükleme sonsuz kuyruk varyansını zaten ortadan kaldırır.

<!--en:0ab0bc99-->
- Yığın başına 8 epizotla Monte Carlo varyansı zaten yönetilebilir düzeydeyken, genç eleştirmenin **yanlılığı** erken aktör güncellemelerini yanlış yönlendirir.

<!--en:2585ca13-->
::: {.slide title="n-Adımlı Getirilerle Ufuklar Arasında Aradeğerleme"}

<!--en:5780512f-->
[Çok Adımlı Getiriler]{.kicker}

<!--en:c92004dd-->
- **Uç nokta $\lambda = 0$:** Tüm ağırlığı $n = 1$ üzerine koyarak tek adımlı TD hatası $\delta_t$ değerini geri verir.

<!--en:b373039a-->
- **Uç nokta $\lambda \to 1$:** Tüm ağırlığı tam epizot getirisine koyarak $\hat{G}_t - \hat{V}(s_t)$ ifadesini geri verir.

<!--en:9642aee8-->
::: {.slide title="Lambda-Getirisini TD Hatalarına Teleskopik Toplamla İndirgeme"}

<!--en:de057a66-->
[Matematiksel Türetim]{.kicker}

<!--en:51505bcf-->
- **Teleskopik sadeleşme:** İçteki $\pm \gamma^l \hat{V}(s_{t+l})$ terimleri çiftler halinde birbirini götürdüğünden her $n$ adımlı avantaj $\hat{G}^{(n)}_t - \hat{V}(s_t)$, $\sum_{l=0}^{n-1} \gamma^l \delta_{t+l}$ toplamına çöker.

<!--en:8623aaa7-->
- **Geometrik toplam:** $\gamma^l \delta_{t+l}$ terimi $n \ge l + 1$ koşulunu sağlayan her derinlikte $(1 - \lambda) \sum_{n > l} \lambda^{n-1} = \lambda^l$ toplam ağırlığıyla görünür.

<!--en:1dbd3f4f-->
::: {.slide title="İki Satırda Genelleştirilmiş Avantaj Tahmini"}

<!--en:fc59d994-->
[GAE Gerçekleştirimi]{.kicker}

<!--en:c3991695-->
$\hat{A}^{\textrm{GAE}}_t = \delta_t + \gamma\lambda\, \hat{A}^{\textrm{GAE}}_{t+1}$ olduğundan GAE, §{num:chap_reinforcement_learning} içinde kalan ödül toplamı için kullanılan `backward_scan` işleminin $\delta_t$ üzerinde $\gamma\lambda$ iskonto faktörüyle çalıştırılan halinin bire bir aynısıdır:

<!--en:1073e590-->
::: {.slide title="Kısa Bütçeli CartPole Çalıştırmalarında Lambda Taraması" layout="tight"}

<!--en:61fca2e0-->
[Deneysel Tarama]{.kicker}

<!--en:3a816602-->
- GAE ile eleştirmen **$\lambda$-getirisi** $G^\lambda_t = \hat{A}^{\textrm{GAE}}_t + \hat{V}(s_t)$ hedefine uyum sağlarken aktör standartlaştırılmış avantajları kullanır.

<!--en:b5a93611-->
- Kısa bir bütçede (4 epizotluk 50 güncelleme, 5 tohum) yoğun özyüklemeli tahmin ediciler ($\lambda = 0$ ve $\lambda = 0.5$) $150$–$250$ ortanca getirilerinde takılı kalır.

<!--en:3264577c-->
- Daha uzun ufuklu karışımlar ($\lambda \in \{0.9, 0.95, 1.0\}$) yaklaşık iki kat daha yükseğe (kabaca $350$–$450$ ortancalarına) ulaşır; çünkü genç eleştirmenin yanlılığını azaltmak ek ödül gürültüsüne ağır basar.

<!--en:3de8713a-->
::: {.slide title="Dondurulmuş Politikalarda Gradyan Yanlılığı ve Varyansını Ölçme"}

<!--en:9d495338-->
[Dondurulmuş Politika Yoklaması]{.kicker}

<!--en:0939109b-->
Tahmin edici kalitesini eğitim dinamiklerinden ayırmak için kısmen eğitilmiş 8 etmeni (40 güncellemede) donduruyor, her biri 4 epizotluk 200 yığın çekiyor ve $\lambda = 1$ durumunun 200 yığınlık ortalamasına göre bağıl gradyan yanlılığı ile varyansını ölçüyoruz:

<!--en:3ebf2459-->
Dondurulmuş 8 etmen genelinde $\lambda$ değerini $0$ noktasından $1$ noktasına çıkarmak yanlılığı $0$ düzeyine indirirken varyansı $10\times$ üzerinde artırır (en sert artış, $(\gamma\lambda)^l$ yarı ömrünün $11$ adımdan $69$ adıma sıçradığı $0.95$ ile $1.0$ arasında görülür). Toplam $\textrm{Bias}^2 + \textrm{Var}$ hatası **$\lambda \in [0.9, 0.95]$** aralığında en küçük değerini alır.

<!--en:86023579-->
::: {.slide title="Tam Bir Eleştirmen Neden Lambda = 0 Seçimini En İyi Yapar?"}

<!--en:038d89f8-->
[Kuram ve Uygulama]{.kicker}

<!--en:6408d0dd-->
- **Önerme (tam eleştirmen $\hat{V} = V^\pi$):** Markov özelliği gereği tüm $l \ge 1$ için $\mathbb{E}[\delta_{t+l} \mid s_t, a_t, \delta_t, \dots, \delta_{t+l-1}] = 0$ olduğundan tüm çapraz terimler sıfırlanır ve:
  $$\mathbb{E}\big[(\hat{A}^{\textrm{GAE}}_t)^2 \mid s_t, a_t\big] = \sum_{l=0}^{\infty} (\gamma\lambda)^{2l}\, \mathbb{E}\big[\delta_{t+l}^2 \mid s_t, a_t\big]$$
  ifadesi kesin olarak **$\lambda = 0$** noktasında en küçüklenir. Dolayısıyla bir iç optimum ($\lambda \approx 0.95$) *yalnızca* eleştirmen kusurlu olduğu için ortaya çıkar.

<!--en:b33bc58f-->
| Tahmin edici mimarisi | Ödül yapısı | Epizot ufku | Ek maliyet | Başlıca kullanım alanı |

<!--en:4de61cbf-->
| **Öğrenilmiş eleştirmen + GAE** | Adım başına yoğun ödül | Uzun veya sürekli | Değer ağı + eleştirmen yanlılığı | Robotik, oyunlar, PPO (§{sec_ppo}) |

<!--en:568b29ad-->
| **Grup temel çizgisi (GRPO)** | Tek bir sonlanma kararı | Tek tamamlama | İstem başına $K$ paralel açılım | Doğrulayıcılı LLM akıl yürütmesi (§{sec_rl_sequences}) |

<!--en:b465137a-->
::: {.slide title="Kavram Kontrolü: TD Hataları, GAE Ufukları ve Eleştirmen Yanlılığı"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:6ad34534-->
Şu üç tanılayıcı soruyu yanıtlayın:

<!--en:b60050df-->
1. **Etkin ufuk:** $\gamma = 0.99$ değerinde $(\gamma\lambda)^l$ GAE ağırlığı $\lambda = 0.95$ iken ve $\lambda = 1.0$ iken kaç $l$ adım sonra $0.5$ düzeyine düşer?

<!--en:3a8207d9-->
2. **Çizelge uyarlaması:** Uzun bir eğitim çalıştırmasının sonlarına doğru $\hat{V}_w$ eleştirmeniniz ziyaret edilen tüm durumlarda neredeyse tam hale geldi. $\lambda$ değerini $1$ yönünde artırmalı mısınız yoksa $0$ yönünde azaltmalı mısınız?

<!--en:d30eeb70-->
3. **Sabit aşırı tahmin:** Sonlanmayan her durumda pozitif bir $c > 0$ sabiti için $\hat{V}(s) = V^\pi(s) + c$ olduğunu (ve terminal durumlarda $\hat{V} = 0$ kaldığını) varsayalım. $\delta_t$ yansız kalır mı?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:41c1d72d-->
1. Yarı ömür $l_{1/2} = \ln 2 / (-\ln(\gamma\lambda))$: $\lambda = 0.95$ ($\gamma\lambda = 0.9405$) için **$l_{1/2} \approx 11.3$ adım**; $\lambda = 1.0$ ($\gamma\lambda = 0.99$) için **$l_{1/2} \approx 69.0$ adım**.

<!--en:76939824-->
2. **$\lambda$ değerini $0$ yönünde azaltın:** Eleştirmen yanlılığı kaybolduğunda gelecekteki $\delta_{t+l}$ ($l \ge 1$) TD hatalarının koşullu ortalaması sıfırdır ve yalnızca varyans eklerler.

<!--en:213baf08-->
3. **Yalnızca sonlanmayan geçişlerde:** Burada $\gamma c - c = (\gamma - 1)c$ durumdan bağımsızdır; ancak bir eylemin sonlanma riski taşıdığı ($e(s') = 0$) herhangi bir durumda $+c$ sabiti aktörü sonlanmaya *karşı* yanlı kılar.

<!--en:0bda4151-->
::: {.slide title="Özet: TD–MC Yelpazesi Boyunca Avantaj Tahmin Edicileri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:50ad3804-->
| Tahmin edici | Avantaj ağırlığı $\hat{A}_t$ formülü | Yanlılık ($\hat{V} \neq V^\pi$ iken) | Tek örnek varyansı | Bitmiş epizot gerekir mi? |

<!--en:75377a47-->
| **Tek adımlı TD ($\lambda = 0$)** | $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ | **En yüksek** ($\gamma \mathbb{E}[e(s_{t+1})]$) | **En düşük** ($1$ geçiş) | **Hayır** (tam çevrim içi / 1 adım) |

<!--en:5cac73d6-->
| **$n$-adımlı getiri** | $\sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t)$ | $\gamma^n \mathbb{E}[e(s_{t+n})]$ hızında azalır | $n$ ufkuyla büyür | **Hayır** ($n$ adım ileri bakış) |

<!--en:cd6d6114-->
| **GAE ($\lambda \in (0, 1)$)** | $\sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$ (`backward_scan`) | $1 - \lambda$ ile ayarlanabilir | $\lambda \approx 0.95$ civarında dengeli | Parça kesimi + özyükleme |

<!--en:1e07a48a-->
| **Monte Carlo ($\lambda = 1$)** | $\hat{G}_t - \hat{V}(s_t) = \sum_{l=0}^{T-t-1} \gamma^l r_{t+l} - \hat{V}(s_t)$ | **Sıfır** (tam temel çizgi) | **En yüksek** (tam kuyruk toplamı) | **Evet** (veya süre kesimi) |
