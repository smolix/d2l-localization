<!--en:2f930a8b-->
# Çevrim Dışı Pekiştirmeli Öğrenme

<!--en:0cc7f509-->
Bu bölümde şimdiye kadar ele alınan her yöntem bir şeyleri deneyebiliyordu. Q-öğrenme bir eylemi aşırı tahmin ettiğinde etmen sonunda o eylemi seçiyor, ne olduğunu görüyor ve tablosunu düzeltiyordu; :numref:`sec_model_based` içindeki planlayıcı, öğrenilmiş modeline yalnızca kendi epizotlarının ziyaret ettiği durumların yakınında güveniyor ve gerektiğinde daha fazla epizot topluyordu. Şimdi hiç yeni epizot olmadığını varsayın. Bir hastanenin yıllara yayılan tedavi kayıtları vardır ama hastaları üzerinde deney yapmayacaktır. Bir şirketin geçen yıl devreye aldığı öneri sisteminin günlükleri vardır. Bir robotik laboratuvarının saatlerce süren uzaktan kumandalı gösterimleri vardır. Yalnızca böyle sabit bir kayıttan bir politika öğrenilebilir mi ve bu politika ne kadar iyi olabilir?

<!--en:ef2bae7f-->
Kaydı bir $\pi_e$ *davranış politikası* toplar ve Q-öğrenmenin hedefi eylemi kimin seçtiğine bağlı değildir; dolayısıyla kaydedilmiş geçişler üzerinde Q-öğrenmeyi çalıştırabiliriz. Güçlük bir sonraki adımda ortaya çıkar. Öğrenilen politikanın davranış politikasından daha iyisini yapabilmesi için davranış politikasının nadiren seçtiği eylemleri tercih etmesi gerekir ve bunlar değerleri en az örnekleme dayanan eylemlerdir. Hedefteki maksimum en büyük tahminleri seçer, en büyük tahminler çoğu zaman en şanslı olanlardır ve hiçbir yeni deneme bunları asla sınamayacaktır. *Kötümserlik* adı verilen çare, bir tahmine dayandığı verinin azlığı ölçüsünde güvensizlik duyar. Bu, :numref:`sec_exploration` içinde keşfi yönlendiren iyimserliğin ayna görüntüsüdür.

<!--en:63bd9e2f-->
Öğrenilen bir tablonun tahmin ettiği her değerin gerçekle karşılaştırılabilmesi için tam optimumun bilindiği :numref:`sec_valueiter` içindeki kaygan göl üzerinde çalışıyoruz. Önce hangi güncelleme kurallarının başka bir politikanın verilerini kullanabildiğini soruyoruz. Ardından iki sabit günlükten öğreniyor, tahminlerin herhangi bir politikanın kazanabileceğini ne kadar aştığını ölçüyor ve kötümserliğin neyi onardığını ve ne zaman gereksiz olduğunu görüyoruz.

<!--en:f42c105a-->
## Sabit Bir Kayıttan Öğrenme

<!--en:b3c53532-->
### Başka Bir Politikanın Verilerini Kullanabilen Hedefler

<!--en:3954d209-->
Son iki bölümdeki güncelleme kuralları iki aileye ayrılır. Bir politika gradyanı, mevcut politikanın kendi yörüngeleri üzerindeki bir beklentidir; bu nedenle başka bir politikadan gelen örnekler farklı bir niceliği tahmin eder. Bu yüzden REINFORCE ve aktör-eleştirmen *politika içi* yöntemlerdir ve PPO tek bir yığını birkaç dönem boyunca yalnızca her eylemin olasılığını bir oranla düzelterek esnetir. Q-öğrenme hedefi $r + \gamma \max_{a'} \hat{Q}(s', a')$, ortamın $(s, a)$ çiftine nasıl yanıt verdiğine bağlıdır, ancak $a$ eylemini seçen politikaya bağlı değildir. Dolayısıyla daha önceki bir politika, başka bir etmen ya da sabit bir günlük tarafından toplanan bir geçiş aynı geri aktarımın geçerli bir örneğidir ve Q-öğrenme *politika dışı* bir yöntemdir. :numref:`fig_rl_data_rules` veriyi kullanmanın üç yolunu yan yana gösterir.

<!--en:b5a22b83-->
![Üç veri rejimi. (a) Politika içi: her yığın mevcut politikadan gelir ve güncellemeden sonra eskir; PPO'nun oranları birkaç dönemlik yeniden kullanıma izin verir. (b) Politika dışı: Bellman hedefi geçişleri toplayan politikaya bağlı olmadığı için bir tampon daha eski geçişleri saklar. (c) Çevrim dışı: sabit bir veri kümesi tekrar tekrar taranır ve hiçbir yeni geçiş devreye alınan politikanın seçtiği eylemleri sınamaz.](../img/mdl-rl-data-rules.svg)

<!--en:ddf5883c-->
Q-öğrenmenin :numref:`sec_qlearning` içindeki politika içi akrabası olan SARSA, en iyi eylem yerine davranış politikasının $s'$ durumunda fiilen seçtiği $a'$ eylemi üzerinden özyükleme yapar. Zamansal fark hatasını :numref:`sec_qlearning` içinden yeniden ifade edelim:

<!--en:8ac89a88-->
$a' \sim \pi_e(\cdot \mid s')$ üzerinden ortalaması alındığında bu hedef $\pi_e$ politikasının Bellman beklenti geri aktarımıdır; dolayısıyla SARSA veriyi toplayan politikanın değerleri olan $Q^{\pi_e}$ fonksiyonunu öğrenir. Başka birinden gelen bir günlük SARSA'ya yalnızca o başkasını öğretir. Q-öğrenme ise herhangi bir günlükten $Q^*$ değerlerini öğrenir ve :numref:`sec_qlearning` içindeki :exref:`ex_qlearning-cliff-walking` alıştırması uçurum üzerinde ikisini yan yana gösterir.

<!--en:06b062ee-->
Politika dışı olmak, her verinin işe yarayacağı anlamına gelmez. Q-öğrenme tablosunun bir girdisi yalnızca arkasındaki geçişler kadar iyidir; bu nedenle açgözlü politikanın seçtiği çiftlerin, ulaştığı her durumda denenmiş ve tahmin edilebilecek kadar sık denenmiş olması gerekir. Bu gereksinime *kapsama koşulu* denir. Çevrim içi ortamda etmen, tahminlerinin belirsiz olduğu yerlere giderek zayıf kapsamayı onarır. *Çevrim dışı pekiştirmeli öğrenmede* ise etmen sabit bir veri kümesi alır ve başka hiçbir şey almaz :cite:`Levine.Kumar.Tucker.ea.2020`; dolayısıyla elde olan tek şey günlüğün kapsamasıdır.

<!--en:382edc4e-->
### Kaygan Gölün İki Günlüğü

<!--en:cb0e9a43-->
Kaygan gölün 16 hücresi ve 4 eylemi vardır. On bir hücre ne deliktir ne de hedeftir; bu yüzden etmen 44 durum-eylem çiftinde eylem seçebilir ve her hamle üçte iki olasılıkla yana kayar. Deneyci gölün geçiş tablosunu bilir ve bunu :numref:`sec_mdp` içindeki $P(s' \mid s, a)$ ve $r(s, a)$ dizileri olan bir `d2l.TabularMDP` nesnesine okur; aşağıdaki öğreniciler bunu hiçbir zaman görmez. Her türden 40 günlük çekeriz:

<!--en:0ebe2ebe-->
Gerçek model üzerinde :numref:`sec_valueiter` içindeki değer yinelemesi ölçütü verir: hiçbir politika başlangıç hücresinden $V^*(s_0)$ değerinden fazlasını kazanamaz. `greedy`, bir eylem değerleri tablosunu eylem olasılıkları tablosu olarak yazılan açgözlü politikasına dönüştürür ve tıpkı `d2l.epsilon_greedy` gibi eşitlikleri eşit biçimde böler; her eşitliği ilk eyleme gönderen bir kural, sıfırlardan oluşan her satırdan sola yürürdü. `mdp.policy_value`, :numref:`sec_valueiter` içindeki $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$ doğrusal Bellman denklemlerini çözerek böyle bir tabloyu tam olarak değerlendirir. Aşağıda bir politikanın *kazandığı* belirtilen her değer, açılım yapılmaksızın bu yolla hesaplanır.

<!--en:4dbcc763-->
İlk günlük türü hiçbir yetkinliği olmayan bir etmenden gelir: tekdüze rastgele eylemlerden oluşan 500 epizot. Her yerde her eylemi dener ama hedefe nadiren ulaşır. İkincisi ise yetkin ama kusurlu bir operatörden gelir: $\epsilon = 0.2$ ile $Q^*$ üzerinde $\epsilon$-açgözlü eylemlerden oluşan 100 epizot; yani operatör $0.8 + 0.2/4 = 0.85$ olasılıkla en iyi eylemi, aksi halde rastgele bir eylemi seçer. Örneklemlerini operatörün seçimleri üzerinde yoğunlaştırdığı için buna *dar* günlük diyoruz. `make_log`, bir politikayı tam epizotlar boyunca çalıştıran ve geçişleri `obs`, `act`, `rew`, `next_obs` ile `term` alanlarına sahip bir `d2l.Batch` olarak döndüren `d2l.rollout` ile bir günlük toplar; tohum günlüğü sabitler. `count`, günlüğün her çifti ne sıklıkla denediğini gösteren $n(s, a)$ değerini sayar. Davranışın kendisini de değerlendirebilmemiz için `logs` içindeki her girdi davranışın eylem olasılıkları tablosunu da taşır:

<!--en:42c3e24e-->
Rastgele etmen başlangıç hücresinden optimum olan $0.180$ değerinin yaklaşık yirmide biri kadar, yani $0.008$ kazanır; ancak 500 epizodu her canlı çifti, tipik bir çifti yaklaşık kırk kez dener. Operatör ise yarı uzunluktaki bir günlükten optimumun yaklaşık yarısı olan $0.087$ değerini kazanır. Örneklemlerini kendi seçimleri üzerine yığar, iki çifti hiç denenmemiş bırakır ve tipik bir çifte yalnızca sekiz örneklem verir. Kapsama ve yetkinlik zıt yönlere çeker ve bu iki günlük iki uçta yer alır.

<!--en:a1df4a35-->
### Tam Optimum Karşısında Dağılım Kayması

<!--en:30505c11-->
Q-öğrenme bir ortam üzerinde nasıl çalışıyorsa bir günlük üzerinde de öyle çalışır. `offline_q_sweeps`, kaydedilmiş geçişleri karıştırır, $n$ şimdiye kadar çiftin aldığı güncellemeleri saymak üzere `d2l.q_learning` fonksiyonunun azalan $1/(1 + 0.1\, n)$ adım boyuyla :numref:`sec_qlearning` içindeki güncellemeyi uygular ve bunu 200 tarama boyunca tekrarlar:

<!--en:1de5e643-->
Her tarama aynı geçişleri yeniden ziyaret eder; bu nedenle tablo yalnızca günlüğe bağlı bir sabit noktaya yerleşir. Günlüğü sayarak tahmin edilen bir modele dönüştürün: $\hat{P}(s' \mid s, a)$, $(s, a)$ denemelerinin $s'$ durumuna varan kesri, $\hat{r}(s, a)$ ise ortalama ödülleridir. Sabit nokta, bu *ampirik MDP*'nin optimal eylem değerleri tablosu, yani :numref:`sec_qlearning` içindeki belirlilik eşdeğeri tablosudur. `offline_q` bunu sayımlı model üzerinde değer yinelemesiyle doğrudan hesaplar. `kappa` argümanı her geri aktarımın içinde çıkarılan çift başına bir cezadır ve aşağıda kötümserliğe geçene kadar sıfır kalır. Denenmemiş bir çift sıfırlardan oluşan bir satıra sahiptir; dolayısıyla hiçbir yere varmaz ve değeri sıfırdır. Bu gölde ödüller hiçbir zaman negatif olmadığından herhangi bir politikanın sahip olabileceği en küçük değer olan sıfırda kırpma, cezanın değerleri bu sınırın altına indirmesini önler. Pozitif bir `kappa` ile fonksiyon denenmemiş bir çifte sonsuz ceza da uygular; ancak kırpma onu aynı sıfır tabanına geri döndürür, dolayısıyla kötümserlik denenmemiş çiftleri saf tablonun zaten koyduğu yerde bırakır:

<!--en:f948b945-->
Döngü ile doğrudan çözüm uyuşuyor mu? İkisini de ilk tekdüze günlük üzerinde çalıştırıyoruz:

<!--en:2942d193-->
İki tablo her girdide yüzde birden daha az farklılık gösterir ve açgözlü politikaları aynı getiriyi kazanır. Döngü günlük başına saniyeler, doğrudan çözüm ise milisaniyeler sürer; bu yüzden aşağıdaki deneyler `offline_q` fonksiyonunu çağırır. Alıştırma :exref:`ex_offline-rl-dataset-size`, tablonun kalan hatasının günlüğün büyüklüğüyle nasıl küçüldüğünü sorar.

<!--en:e7c62b4e-->
İkinci öğrenici, günlüğü toplayan politikayı uyduran :numref:`sec_imitation` içindeki davranış klonlamadır. Bir tablo üzerinde çapraz entropi eğitimi her durumda günlüğün eylem sıklıklarını geri kazanır; bu nedenle `clone_policy` bunları sayar ve günlüğün hiç ziyaret etmediği bir durumda tekdüze davranır. Klon, günlüğün başardığını, yani epizotlarının ortalama iskontolu getirisini tahmin eder:

<!--en:26db761b-->
Her türden 40 günlüğün her birinde saf tabloyu (cezasız olanı) ve klonu uydurur, her birinin başlangıç hücresinde ne tahmin ettiğini ve politikasının orada ne kazandığını kaydederiz. `fit_and_score` bunu herhangi bir `kappa` cezasıyla tablo için yapar ve `Batch` metodu `episode_returns` kaydedilmiş her epizodun iskontolu getirisini, yani klonun tahminini verir:

<!--en:1cdc9338-->
`summary`, 40 günlük üzerindeki ortancaları ve kaç günlükte tahminin optimumu ve politikanın kendi tam değerini aştığını yazdırır; `tally` ise bir öğrenicinin politikasının kaç günlükte diğerininkinden daha çok, daha az veya aynı kazandığını sayar:

<!--en:d495e091-->
Tekdüze günlüklerde saf tablo, 40 günlüğün 36'sında kendi politikasının kazandığından fazlasını ve 28'inde herhangi bir politikanın kazanabileceğinden fazlasını tahmin eder; ortanca tahmin yaklaşık $0.20$ olup $0.18$ optimumunun üzerindedir. Dar günlüklerde uçurum daha geniştir: tahmin 40 günlüğün 39'unda $V^*$ değerini aşar ve ortancası $0.25$ olurken, politikalar yalnızca yaklaşık $0.1$ kazanır. Bir öğrenicinin ne tahmin ettiğini politikasının ne kazandığıyla karşılaştırmak çevrim dışı pekiştirmeli öğrenmenin standart tanı aracıdır ve derin ağlarla bu uçurum çok daha büyük olabilir :cite:`Fujimoto.Meger.Precup.2019`.

<!--en:193df6b7-->
Şişirilmiş tahminler nereden gelir? İlk dar günlüğü alır, denenmiş her canlı çifti $n(s, a)$ desteğine karşılık saf tablonun $\hat{Q}(s, a) - Q^*(s, a)$ hatasıyla çizer ve açgözlü politikanın her hücrede seçtiği çifti işaretleriz (iki eylem eşit kaldığında `argmax` ilkini işaretlerken `greedy` eşitliği böler; bu günlüklerde seçimler arasında eşitlik nadirdir):

<!--en:5b305700-->
Yirmiden fazla örneği bulunan her çift yukarı yönde yaklaşık $0.05$ ile $0.15$ arasında hata yapar. Kendi geçişleri iyi tahmin edilmiştir; ancak hedefleri sonraki hücrelerin değerlerinden özyükleme yapar ve bunlar kendilerinden sonraki hücrelerin, sonraki her geri aktarımdaki maksimumun yukarı doğru eğdiği hatalarını taşır. Yaklaşık on örneğin altında hatalar $-0.15$ ile $+0.26$ arasında her iki yöne yayılır ve açgözlü politikanın zayıf destekli seçimleri çizimdeki en büyük iki hatayı içerir: iki seçim iki örneğe ve biri beş örneğe dayanır; ikisi optimumun kendisinden bile fazla olacak şekilde $0.26$ ve $0.20$ aşırı tahmin edilir. Tek bir günlük rastlantı olabileceği için 40 dar günlüğün tamamı üzerinden seçimleri bir araya toplar ve bir ila beş örneğe dayanan seçimleri bu kadar az desteğe sahip tüm çiftlerle karşılaştırırız:

<!--en:6587a646-->
Açgözlü politikanın seçimlerinin yaklaşık dörtte biri beş veya daha az örneğe dayanır ve bu seçimler yaklaşık $0.2$, yani bu kadar az desteğe sahip çiftlerin tipik hatasının iki ila üç katı kadar aşırı tahmin edilir. Maksimum zayıf destekli çiftleri rastgele seçmez. :numref:`subsec_dqn-max-bias` içindeki maksimizasyon yanlılığı uyarınca hataları pozitif denk gelen zayıf destekli çiftleri seçer ve bir sonraki geri aktarım bunların şişirilmiş değerlerini kendilerinden önceki hücrelere aktarır. Günlüğün içerdiği eylemler ile öğrenilen politikanın seçtiği eylemler arasında ortaya çıkan bu uyumsuzluğa *dağılım kayması* denir. Çevrim içi ortamda bu durum kendi kendini düzeltirdi: etmen aşırı tahmin edilen eylemi seçer, değerini aşağı çeken geçişleri toplar ve yoluna devam ederdi. Çevrim dışı ortamda ise günlük hiç değişmez; bu yüzden hata kalıcı olur.

<!--en:ec50538d-->
### Klon ve Birleştirme

<!--en:f6326055-->
Klon neredeyse kalibredir. Tahmini günlüğün kendi ortalama getirisidir; bu da klonun değerinin yakından yaklaştığı davranış değerinin yansız bir tahminidir ve tahmin günlüklerin yaklaşık yarısında klonun değerinin üzerinde, geri kalanında ise altında kalır. Tekdüze günlüklerde aynı özellik klonun zayıf noktasıdır: rastgele yürüyüşü kopyalar ve $0.01$ kazanır.

<!--en:afd2fd00-->
Saf tablo 40 tekdüze günlüğün tamamında klonu geçer ve toplayıcısı $0.008$ kazanan verilerden optimumun dörtte üçü olan yaklaşık $0.14$ değerini kazanır. Bunun nedeni geçiş başına geri aktarımdır. Rastgele bir epizodun hücre 10'a ulaşıp ardından bir deliğe düştüğünü, bir diğerinin ise farklı bir rotadan hücre 10'a ulaşıp kayarak hedefe vardığını varsayın (:numref:`fig_rl_stitching`). Geri aktarım hücre 10'u ikinci epizodun devamıyla değerler ve bu değeri ilk epizodun rotası boyunca geriye aktararak tek hiçbir epizodun izlemediği bir yol oluşturur. Bu bileşime *birleştirme* denir ve çevrim dışı Q-öğrenmenin verilerini toplayan politikayı aşmasını sağlayan şey budur. Dar günlüklerde ise klon güçlü bir temel çizgi haline gelir: $0.087$ kazanan bir operatörü kopyalar ve kendisi yaklaşık $0.09$ kazanır; zayıf destekli seçimleriyle yanıltılan saf tablo ise onu 40 günlüğün yalnızca 27'sinde geçebilir.

<!--en:78161965-->
![Göl üzerinde birleştirme. (a) Kaydedilmiş iki epizot dış hatları çizili hücre 10'dan geçer. İlki (mavi çizgi) sol kenardan aşağı iner ve delik 11'de sonlanır; ikincisi (turuncu çizgi) üst satır boyunca gelir ve hedefe devam eder. (b) Geçiş başına geri aktarım ilk epizodun rotasını ikinci epizodun devamına bağlayarak kaydedilmiş hiçbir epizodun izlemediği bir yol oluşturur.](../img/mdl-rl-stitching.svg)

<!--en:8fa19aaa-->
## Kötümserlik

<!--en:4f4d0fa3-->
### Elle Çözülen İki Kollu Bir Haydut

<!--en:e25527a6-->
Göldeki öğreniciyi değiştirmeden önce en küçük durumu ele alalım. İki kollu bir haydut için tutulan çevrim dışı bir günlük, her zaman $1/2$ ödeyen kol 1'in 100 çekilişini ve $1/4$ olasılıkla $1$, aksi halde $0$ ödeyen kol 2'nin tek bir çekilişini içerir. Dörtte bir olasılıkla gerçekleşen bir durum olarak bu tek çekilişin $1$ ödediğini varsayın. Bu durumda en iyi ampirik ortalamaya sahip kol $0.5$ karşısında $1$ ile kol 2 olur ve onu seçmek ortalama $0.25$ kazandırır.

<!--en:a8864dce-->
Bir *alt güven sınırı*, her $\hat{r}(a)$ ampirik ortalamasından kolun $n(a)$ sayımıyla birlikte küçülen bir yarıçap çıkarır. Ödüller $[0, 1]$ aralığındayken Hoeffding eşitsizliği şu yarıçapı verir:

<!--en:cc4828e8-->
$K$ kol ve bir $q$ başarısızlık olasılığı için en az $1 - q$ olasılıkla her kolun gerçek ortalaması kendi ampirik ortalamasının $b(a)$ komşuluğunda yer alır. $K = 2$ ve $q = 0.1$ olduğunda, $b(1) = \sqrt{\log 40 / 200} \approx 0.136$ ve $b(2) = \sqrt{\log 40 / 2} \approx 1.358$ olur. Alt sınırlar kol 1 için $0.5 - 0.136 = 0.364$ ve kol 2 için $1 - 1.358 = -0.358$ olduğundan kural kol 1'i seçer :cite:`Rashidinejad.Zhu.Ma.ea.2021`. Tek çekilişin ödeyebilecekleri üzerinden ortalaması alındığında ampirik en iyi kol $\frac34 \cdot 0.5 + \frac14 \cdot 0.25 \approx 0.44$ kazanırken, alt sınır kuralı her seferinde $0.5$ kazanır.

<!--en:878254ba-->
Kötümserliğin bir bedeli vardır. Kol 2 ortalama $0.7$ ödeseydi ve ampirik ortalaması $0.7$ olsaydı, kural $0.7 - \sqrt{\log 40 / (2 n_2)}$ ifadesi $0.364$ değerini aşana kadar onu reddetmeyi sürdürürdü; bu da ilk kez $n_2 = 17$ çekilişte gerçekleşir. Kötümser bir öğrenici, veriler kefil olana kadar iyi eylemlerden vazgeçer.

<!--en:e09a48e7-->
### Tek Satırlık Ceza

<!--en:5e9272b0-->
Göldeki öğreniciye de aynı işlem uygulanır. Saf tablonun her girdisi $n(s, a)$ gürültülü hedefin ortalamasını alır; dolayısıyla örnekleme hatası $1/\sqrt{n(s, a)}$ gibi küçülür. $\kappa > 0$ olduğunda, `offline_q` her geri aktarımın içinde $\kappa/\sqrt{n(s, a)}$ değerini çıkarır ve sonucu sıfırda kırpar:

<!--en:11af50cb-->
Güncelleme saf güncellemeyle aynıdır; tek fark günlüğün en seyrek olduğu yerde en büyük olan cezadır. Hiç denenmemiş bir çift, cezalı veya cezasız sıfır tabanında kalır. Bu biçim, kötümser değer yinelemesinin tablolu sürümüdür :cite:`Jin.Yang.Wang.2021`. Burada $\kappa$, Hoeffding eşitsizliğinin sabiti yerine serbest bir ölçektir; çünkü bir çiftin hedefleri aynı tahmin edilen ardıl durumlardan özyükleme yapar ve bağımsız değildir.

<!--en:c577d488-->
Bu ceza, en büyük $\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}$ değerine sahip kolu seçen :numref:`sec_exploration` içindeki üst güven sınırı kuralının bonusunun ayna görüntüsüdür. Her iki terim de $1/\sqrt{n}$ gibi küçülür; geri bildirimleri farklı olduğu için işaretleri farklıdır. Çevrim içi ortamda iyimser bir tahmin etmeni eylemi denemeye gönderir ve deneme tahmini düzeltir. Çevrim dışı ortamda ise hiçbir deneme yapılamaz; bu yüzden aynı belirsizlik çıkarılır ve bir eylem yalnızca veriler desteklediğinde seçilir.

<!--en:a78be2ac-->
### Dar Veri ve Tekdüze Veri

<!--en:5c2eeed9-->
Şimdi $\kappa = 0.1$ ile :eqref:`eq_offline_pessimistic` geri aktarımı olan `offline_q` fonksiyonunu aynı 80 günlük üzerinde yeniden çalıştırıyoruz:

<!--en:bb964254-->
Dar günlüklerde kötümserlik, haydut probleminin vaat ettiğini yapar. Tahmin $0.25$ değerinden yaklaşık $0.13$ değerine düşer ve optimumu yalnızca 4 günlükte aşar. Politika 40 günlüğün 29'unda saf tablodan daha çok, 1'inde ise daha az kazanır; ortancası yaklaşık $0.14$ olur ve 40 günlüğün 39'unda klonu geçer.

<!--en:97b68437-->
Tekdüze günlüklerde aynı ceza aşırı tahmini ortadan kaldırır ve hiçbir tahmin optimumun üzerine çıkmaz; ancak 40 günlüğün 28'inde getiriyi düşürürken yalnızca 4'ünde yükseltir. Her eylem onlarca kez denendiğinde korunulacak şanslı tahmin sayısı azdır ve çiftten çifte değişen bir ceza yalnızca iyi desteklenen hangi eylemin en iyi göründüğünü değiştirir. Kötümser çevrim dışı öğrenme kuramı hangi sonucun ne zaman bekleneceğini söyler: alt güven öğrenicisinin güvencesi, günlüğün her çifti değil, *optimal* politikanın çiftlerini kapsamasını gerektirir :cite:`Rashidinejad.Zhu.Ma.ea.2021`. Dar günlük optimal politikanın seçimlerini yoğun biçimde, diğer her şeyi ise seyrek biçimde kapsar ve kötümserliğin yardımcı olduğu yer burasıdır; tekdüze bir günlük ise her şeyi kapsar ve saf tablonun korunmaya ihtiyacı yoktur.

<!--en:7cc44447-->
### Cezanın Seçimi

<!--en:e7d8e68d-->
$\kappa$ ne kadar büyük olmalıdır? Daha büyük bir değer tabloyu daha temkinli kılar; şimdi aynı günlükler üzerinde $\kappa = 0.3$ değerini deniyoruz:

<!--en:d4261d1b-->
$\kappa = 0.3$ değerinde başlangıç değeri neredeyse her günlükte sıfıra çekilir ve politika 40 dar günlüğün 36'sında ve 40 tekdüze günlüğün tamamında saf tabloya kaybeder. Bunun nedeni cezanın her geri aktarımda kesilmesi ve bir değerin bir yol üzerindeki iskontolu toplam olmasıdır. Çiftlerinin her biri yaklaşık $n$ örneği bulunan bir yol boyunca kesintiler en çok yaklaşık $\kappa / (\sqrt{n}\,(1 - \gamma))$ değerine, yani $\gamma = 0.95$ için adım başına kesintinin yirmi katına kadar birikir; epizotlar hedefte veya bir delikte sona erdiğinden bir yol boyunca fiilen toplanan kesintiler daha azdır. Yine de yol üzerindeki her çift binin üzerinde örneğe ulaşana dek üst sınır bile $\kappa = 0.3$ değerinde $V^*(s_0) = 0.18$ değerinin altında kalmaz; oysa 100 epizotluk günlükler başlangıç hücresinde birkaç yüz örnek, ilerleyen hücrelerde ise çok daha azını barındırır. Aynı operatörden beş kat fazla veri alındığında adım başına kesinti $\sqrt{5}$ oranında küçülür. Bu durumda optimal yol üzerindeki çoğu çift sınırın istediği bin sayısının altında kalarak birkaç yüz örnek tutar; yine de :exref:`ex_offline-rl-how-much-pessimism` alıştırmasının gösterdiği gibi orada $\kappa = 0.3$ çok az zarar verir, çünkü fiilen toplanan kesinti zaten yeterince küçüktür. Cezanın veri miktarıyla eşleşmesi gerekir; dolayısıyla $\kappa$ seçimi bir model seçimi problemidir.

<!--en:49991b7b-->
### Kalibrasyon ve Model Seçimi

<!--en:75a22ff4-->
Yukarıdaki her karşılaştırma deneycinin tam göl modelini kullandı; hiçbir çevrim dışı uygulamanın elinde bu yoktur. Uygulamanın elinde günlük vardır ve her $\kappa$ değeri veya öğrenilen her tablo için bir aday politikanın ne kadar başarılı olacağını yalnızca bu günlükten tahmin etmelidir. Bir tahmin edici, kaydedilmiş epizotları aday politika ile davranış politikası altındaki her eylemin olasılık oranıyla yeniden ağırlıklandırır. Ağırlığı bir epizot boyunca bu oranların çarpımıdır, yani :numref:`sec_ppo` içinde varyansı ufukla birlikte büyüyen çarpımdır ve açgözlü bir aday için çoğu epizot sıfır ağırlık alır. Bir başka yöntem ise adayı günlüğün ayrılmış bir kısmının ampirik MDP'sinde değerlendirir; bu da yalnızca söz konusu kısım adayın seçimlerini kapsadığında güvenilirdir. Kalibrasyon kısmen denetlenebilir: kendi günlüğündeki en iyi iskontolu getiriden daha fazlasını tahmin eden bir tablo kuşkuludur. Göl üzerinde bu denetim hiçbir zaman tetiklenmez: her günlüğün en iyi epizodu yaklaşık $0.5$ veya daha fazla getiri üretir ve bu değer bu kısımdaki tüm tahminlerin üzerindedir. Alıştırma :exref:`ex_offline-rl-what-you-cannot-measure` tekdüze günlükler üzerinde her iki tahmin ediciyi de dener.

<!--en:c25fbbb0-->
## Tablonun Ötesi

<!--en:6d4ab51b-->
### Politikayı veya Değerleri Kısıtlama

<!--en:2591873f-->
Sürekli durum ve eylemlerde sayımlar yoktur, ancak bu kısmın iki yanıtı geçerliliğini korur: politikayı günlüğün desteklediği eylemlere yakın tutmak veya desteklemediği eylemlerin değerlerini aşağı itmek. İlki, referans olarak davranış politikasının alındığı :numref:`sec_regularized` içindeki KL düzenlileştirmeli amaçtır. Her durumda politika şunu maksimize eder:

<!--en:3b7c239b-->
ve günlüğün hiç seçmediği bir eylem sonsuz ceza taşır. Uygulamada $\pi_e$ bilinmez ve yerini günlük alır. Örneğin TD3+BC, aktörün amacına politikanın eylemi ile kaydedilmiş eylem arasındaki karesel uzaklığı ekler :cite:`Fujimoto.Gu.2021`. Bir sabite kadar karesel uzaklık, politikanın eyleminde merkezlenen bir Gauss dağılımı altında kaydedilmiş eylemin negatif log-olabilirliğidir; dolayısıyla bu terim ters yöndeki $D_{\textrm{KL}}(\pi_e \Vert \pi)$ ıraksamasının bir örneklem tahminidir. Bir sonraki kısmı kapatan doğrudan tercih optimizasyonu, $\pi_e$ rolünde bir referans politikayla aynı kısıt altında yanıt çiftleri arasındaki tercihlerden oluşan sabit bir veri kümesinden öğrenir.

<!--en:cdaba0ae-->
İkinci yanıt, sayım gerektiren $\kappa/\sqrt{n}$ terimini yalnızca ağın çıktılarına ihtiyaç duyan bir cezayla değiştirir. Muhafazakâr Q-öğrenme (CQL), zamansal fark kaybına kaydedilmiş bir durumdaki tüm eylemlerin değerlerini düşüren ve kaydedilmiş eylemin değerini yükselten bir terim ekler; ayrık eylemlerde bu terim $\alpha_{\textrm{c}}\big(\log\sum_{a'} e^{Q(s, a')} - Q(s, a)\big)$ biçimindedir :cite:`Kumar.Zhou.Tucker.ea.2020`. Terimin ilk kısmı eylemler üzerinde yumuşak bir maksimumdur; bu nedenle gradyanı her değeri kendi softmax ağırlığıyla orantılı olarak düşürür: günlük desteklesin ya da desteklemesin en iyi görünen eylemler en çok düşürülür ve yalnızca kaydedilmiş eylem yükseltilir (:numref:`fig_rl_cql_push_pull`). :numref:`tab_rl_offline_families` bu iki aileyi bu kısımda sayımlarla yapılanların karşısına koyar.

<!--en:c1c09b85-->
![Günlüğün $a_3$ eylemini tuttuğu altı eylemli kaydedilmiş bir durumdaki muhafazakâr ceza. (a) Ceza, değerlerin yumuşak maksimumu $\log\sum_{a'} e^{Q(s, a')}$ (kesikli çizgi) ile kaydedilmiş eylemin değeri arasındaki farktır. (b) Ceza üzerinde bir birimlik tek bir gradyan adımı, her değeri kendi softmax ağırlığı kadar, en büyük değerleri en çok olacak şekilde düşürür ve yükselen tek değer olan kaydedilmiş değere bir ekler. Değişimlerin toplamı sıfırdır.](../img/mdl-rl-cql-push-pull.svg)

<!--en:9595701d-->
:Çevrim dışı yöntemlerin iki ailesi ve göl üzerindeki karşılıkları.

<!--en:c8f9ef2c-->
| aile | neyi kısıtlar | bu kısımda | temsilci |

<!--en:6918034d-->
| politika kısıtı | politika kaydedilmiş eylemlerin yakınında kalır | uç noktada klon | TD3+BC |

<!--en:23c2e267-->
| değer cezası | desteklenmeyen eylemlerin değerleri aşağı itilir | `offline_q` içindeki $\kappa/\sqrt{n}$ | CQL |

<!--en:eb2221b0-->
Maksimumun içinde yalnızca kaydedilmiş eylemlere izin veren katı bir kural göl üzerinde hiçbir şeyi değiştirmezdi: denenmemiş bir çift zaten taban değer olan sıfıra sahiptir, dolayısıyla hiçbir zaman maksimumu kazanamaz. Oradaki güçlük desteğin yokluğu değil, zayıf destekti. Bu bölümün İleri Okuma başlığı (:numref:`sec_deep_rl-further-reading`) bu iki fikir üzerine kurulan derin yöntemleri karşılaştırır.

<!--en:b381d1ed-->
### Getiri Koşullandırma

<!--en:83e46a25-->
Üçüncü bir yaklaşım maksimumdan tamamen kaçınır. Decision Transformer, kaydedilmiş her yörüngeyi kalan getiriler, durumlar ve eylemler dizisi olarak ele alır, her eylemi tahmin etmek üzere otoregresif bir model eğitir ve test zamanında modeli istenen yüksek bir getiriye koşullandırır :cite:`Chen.Lu.Rajeswaran.ea.2021`. Sıradan denetimli öğrenmeyle getiriye koşullanan küçük bir ağ bu başarımın büyük kısmını yakalar; yani kazancın büyük bölümü dizi mimarisinden ziyade getiriye koşullandırmadan gelir :cite:`Emmons.Eysenbach.Kostrikov.ea.2022`. Getiri koşullu yöntemler, günlükte iyi yörüngelerin bulunduğu kıyaslamalarda değer tabanlı yöntemlerle yaklaşık aynı başarımı gösterir. İyi bir politikanın farklı epizotların parçalarından birleştirilmesi gereken yerlerde geride kalırlar ve günlükteki yüksek bir getirinin şans eseri olabileceği rastlantısal ortamlarda başarısız olabilirler :cite:`Paster.McIlraith.Ba.2022,Brandfonbrener.Bietti.Buckman.ea.2022`.

<!--en:894ffea5-->
En küçük durum bu başarısızlığı gösterir. Tek adımlı bir görevde eylem A, $1/2$ olasılıkla $1$ ve aksi halde $0$ öderken, eylem B her zaman $0.6$ öder; tekdüze rastgele bir davranış ikisini de defalarca kaydeder. Getirisi $1$ olan kaydedilmiş her epizot eylem A'yı seçer; bu nedenle günlükteki en yüksek getiriye koşullandırılan bir politika her zaman A'yı seçer ve B'nin $0.6$ değerinden daha düşük olan $0.5$ kazanır. Getiri koşullu politika şanslı epizotları taklit ederken, bir Q-öğrenici her eylemin sonuçlarının ortalamasını alır ve B'yi seçer.

<!--en:2d03aff7-->
Artık sabit bir günlükten bir politika öğrenebiliyor, ne tahmin ettiğini ne kazandığıyla karşılaştırabiliyor ve desteklenen bir tahmini şanslı bir tahminden ayırt edebiliyoruz. Kötümserlik, günlük dar olduğunda saf tabloyu iyileştirir; günlük her şeyi kapsadığında ise dışarıda bırakılmalıdır. Sayımlar bir günlüğün çiftleri ne kadar dengeli kapsadığını gösterir, ancak optimal politikanın çiftlerini kapsayıp kapsamadığını göstermez ve günlükteki hiçbir şey $\kappa$ değerini sabitlemez. Yaygın pratik yanıt tamamen çevrim dışı kalmayı bırakmaktır: günlükten öğrenin, ardından biraz yeni veri toplayıp ince ayar yapın. Bu kısmın bir fikri :numref:`sec_rl_sequences` içine uzanır: orada DPO, yukarıdaki KL kısıtı altında sabit bir tercih veri kümesinden bir dil modeli öğrenir.

<!--en:30ac03ff-->
## Özet

<!--en:acb0f7d6-->
Çevrim dışı pekiştirmeli öğrenme, yalnızca Q-öğrenmeninki gibi politika dışı hedeflerin kullanabildiği sabit bir günlükten ve yalnızca günlüğün öğrenilen politikanın seçtiği çiftleri kapsadığı yerlerde bir politika öğrenir. Etkileşim olmadığında geri aktarımdaki maksimum, tahminleri yüksek denk gelen zayıf destekli eylemleri seçer ve hiçbir yeni deneme bunları düzeltmez: kaygan göl üzerinde saf tablo çoğu günlükte optimumdan fazlasını tahmin eder ve tahmin ettiğinden çok daha azını kazanır. Kötümserlik, keşif bonusunun ayna görüntüsü olan bir $\kappa/\sqrt{n}$ belirsizlik cezasını geri aktarımın içinde çıkarır. Günlük dar olduğunda politikayı iyileştirir, günlük her eylemi zaten kapsadığında ise getiri kaybına yol açar ve ölçeği buradaki deneylerin dayandığı değerlendirme olmaksızın seçilmelidir. Derin çevrim dışı yöntemler politikayı kaydedilmiş eylemlere doğru kısıtlar veya desteklenmeyen değerleri cezalandırır; getiri koşullu yöntemler ise birleştirmeden feragat etme ve şanslı epizotlara güvenme pahasına maksimumdan kaçınır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:59fd218d-->
1. [code] **Ne kadar kötümserlik?** `offline_q` fonksiyonunu tekdüze ve dar
   günlükler ile her birinden 40'ar günlük içeren iki ek tür üzerinde
   $\kappa \in \{0, 0.02, 0.05, 0.1, 0.2, 0.3, 1\}$ değerleriyle yeniden
   çalıştırın: $\epsilon = 0.2$ operatörünün 500 epizodu ve bir $\epsilon = 0.1$
   operatörünün 100 epizodu.
    1. Her günlük türü için açgözlü politikanın ortanca tam değerini $\kappa$
       karşısında, klonun değerini yatay bir çizgi olarak ekleyerek çizin. Ceza
       nerede yardımcı olur, nerede zararsızdır ve nerede zarar verir?
    1. $\kappa = 1$ değerinde açgözlü politika ne yapar ve tahmini ne kadar iyi
       kalibredir? Bu durum, $\kappa$ seçimi için bir ölçüt olarak kalibrasyon
       hakkında ne söyler?
    1. Günlük aynı operatörün 100 epizodundan 500 epizoduna büyüdükçe en iyi
       $\kappa$ nasıl hareket eder? Yanıtınızı birikimli kesinti üzerindeki
       $\kappa / (\sqrt{n}\,(1 - \gamma))$ sınırı ile ilişkilendirin ve fiilen
       toplanan kesintinin neden daha küçük olduğunu açıklayın.
    1. En iyi $\kappa$ değerini bulmak için çevrim dışı bir uygulamanın sahip
       olmadığı hangi bilgiyi kullandınız?
   :exlabel:`ex_offline-rl-how-much-pessimism`

<!--en:ddbfa5ec-->
1. **Şansa koşullandırma.** Decision Transformer'nün en basit tablolu biçimi olan
   getiri koşullu denetimli öğrenme, bir $g$ hedef getirisi için $s$ durumunda
   günlükte $g$ değerine ulaşan epizotlar arasındaki eylem dağılımıyla, yani
   $\pi(a \mid s, g) = P_{\mathcal{D}}(a \mid s, G = g)$ ile hareket eder
   :cite:`Brandfonbrener.Bietti.Buckman.ea.2022`. Metindeki tek adımlı görevi
   alın, ancak eylem A'nın $p$ olasılıkla $1$ ödediğini varsayın.
    1. Hangi $p$ değerleri için günlükteki en yüksek getiriye koşullandırma
       optimal eylemi seçer?
    1. Çevrim dışı Q-öğrenme aynı verilerden ne öğrenir ve şanslı epizotlar onu
       neden yanıltmaz?
    1. [code] Kaygan göl üzerinde her tekdüze günlüğün yalnızca hedefe ulaşan
       epizotlarını tutun, bunları `clone_policy` ile klonlayın ve sonucu tam
       olarak değerlendirin. Sonuç, tüm günlüğün klonuyla ve saf tabloyla
       karşılaştırıldığında nasıldır? Bu karşılaştırma, getiri koşullandırmanın
       metinde adlandırılan iki sınırlılığından hangisini gösterir?

<!--en:b4fba1bc-->
1. [code] **Veri kümesi büyüklüğü ve hata tabanı.** Saf tablonun her girdisi
   $n(s, a)$ hedefin ortalamasını alır; bu da $1/\sqrt{n}$ gibi düşen hatalara
   işaret eder. $100$, $500$ ve $2{,}000$ epizotluk beşer tekdüze günlük
   çekin. Canlı çiftlerin $n$ desteklerini ve $e = |\hat{Q} - Q^*|$ mutlak
   hatalarını bir araya toplayın ve $[1, 10)$, $[10, 30)$, $[30, 100)$ ile
   $[100, \infty)$ aralıklarındaki $n$ değerleri için $e\sqrt{n}$ ortancasını
   hesaplayın. $e\sqrt{n}$ sabit kalıyor mu? $n$ ile yükseliyorsa hatalar
   $1/\sqrt{n}$ hızından daha yavaş düşüyor demektir. Artığı iyi örneklenmiş bir
   çiftin hedefiyle açıklayın: bu hedef çiftin kendi örneklemleri dışında ne
   içerir ve günlük büyüdükçe hatası nasıl küçülür?
   :exlabel:`ex_offline-rl-dataset-size`

<!--en:3ef72739-->
1. **İki kollu bir haydutta kötümserlik.** ● İki kollu bir haydut için tutulan
   çevrim dışı bir günlük, her zaman $1/2$ ödeyen kol 1'in $n_1$ çekilişini ve
   $1/4$ olasılıkla $1$, aksi halde $0$ ödeyen kol 2'nin $n_2$ çekilişini
   içerir. $a$ kolunun ortalama ödülü için $r(a)$, ampirik ortalaması için
   $\hat{r}(a)$ ve en iyi kol için $a^*$ yazın. Eşitlikler kol 1'e gider.
    1. Ampirik en iyi kol $\hat{r}(a)$ değerini maksimize eder. $n_2 \in \{1, 5, 20\}$
       için bunun kol 2 olma olasılığını ve beklenen kayıp
       $r(a^*) - r(\hat{a})$ değerini hesaplayın. Yanıt $n_1$ değerine nasıl
       bağlıdır?
    1. Metindeki alt güven sınırı kuralı,
       $b(a) = \sqrt{\log(2K/q) / (2 n(a))}$ olmak üzere
       $\hat{a} = \operatorname{argmax}_a \hat{r}(a) - b(a)$ seçimini yapar. Her
       kolun en az bir çekilişe sahip olduğunu varsayın. :numref:`sec_exploration`
       içindeki :exref:`ex_qlearning-ucb-logarithmic-regret` alıştırmasında
       ifade edilen Hoeffding eşitsizliğini ve birleşim sınırını kullanarak en
       az $1 - q$ olasılıkla $r(a^*) - r(\hat{a}) \leq 2 b(a^*)$ olduğunu
       gösterin.
    1. İyimser kural $\operatorname{argmax}_a \hat{r}(a) + b(a)$, üst güven
       sınırı kuralı biçimindedir. Bunun için benzer sınırı türetin. Sınır şimdi
       hangi kolun sayımına bağlıdır ve bu bağımlılık çevrim içi ortamda neden
       zararsızken çevrim dışı ortamda zararlıdır?
    1. Şimdi kol 2'nin $0.7$ olasılıkla $1$ ödediğini varsayın ve $n_1 = 100$
       ile $q = 0.1$ alın. $n_2 \in \{5, 10, 17, 30\}$ için her iki kuralın,
       yani ampirik en iyi kol ile alt sınırın kol 2'yi seçme tam olasılığını ve
       her kuralın beklenen ödülünü hesaplayın. Kol 2'nin daha kötü kol olduğu
       (a) şıkkıyla karşılaştırın: kötümserlik neye karşı korur ve bedeli nedir?

<!--en:3768d179-->
1. [code] **Benzetici olmadan değerlendirme.** ● Bu kısımdaki her karşılaştırma
   öğrenilen politikaları gerçek model içinde tam olarak değerlendirdi; gerçek
   bir çevrim dışı uygulama bunu yapamaz. Sıradan önem örneklemesi bir $\pi_e$
   davranış politikasının $m$ epizodundan bir $\pi$ hedef politikasının değerini
   $\frac{1}{m} \sum_i w_i G_i$ ile, ağırlıklı önem örneklemesi ise
   $\sum_i w_i G_i / \sum_i w_i$ ile tahmin eder; burada $G_i$, $i$ epizodunun
   iskontolu getirisi ve $w_i = \prod_t \pi(a_t \mid s_t) / \pi_e(a_t \mid s_t)$
   adımları boyunca çarpımıdır.
    1. İlk tekdüze günlüğün saf tablosunun açgözlü politikası için günlüğün
       500 epizodundan kaçı sıfırdan farklı bir ağırlık alır? Bu sayıyı
       epizotların uzunluğuyla açıklayın.
    1. Bunun yerine her tekdüze günlüğün saf tablosunun $\epsilon = 0.3$ ile
       $\epsilon$-açgözlü sürümünü onu eğiten günlük üzerinde değerlendirin. Her
       iki tahmini ve ağırlıkların etkin örneklem büyüklüğü
       $(\sum_i w_i)^2 / \sum_i w_i^2$ değerini hesaplayın ve tahminleri yalnızca
       deneycinin hesaplayabildiği tam değer `mdp.policy_value(pi)[0]` ile
       karşılaştırın. Sabit bir hedef politika için sıradan önem örneklemesi
       yansızdır. Ağırlıkların yayılımı iki tahminin hatalarını nasıl açıklar?
    1. İki tahmin ediciden herhangi biri :exref:`ex_offline-rl-how-much-pessimism`
       alıştırmasında $\kappa$ değerini güvenilir biçimde seçebilir miydi?

    *Richard S. Sutton ve Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Kısım 5.5 kaynağından uyarlanmıştır.*
   :exlabel:`ex_offline-rl-what-you-cannot-measure`

<!--en:ee3f6dde-->
1. **Tabloda muhafazakâr Q-öğrenme.** ●● Muhafazakâr Q-öğrenme
   :cite:`Kumar.Zhou.Tucker.ea.2020`, karesel Bellman hatasına seçilmiş bir
   $\mu(a \mid s)$ eylem dağılımı altında değerleri düşüren ve $n(s) = \sum_a n(s, a)$
   olmak üzere günlüğün ampirik eylem dağılımı $\hat{\pi}_e(a \mid s) = n(s, a) / n(s)$
   altında değerleri yükselten bir terim ekler. Bir tabloda tek bir yineleme şunu seçer:
   $$
   \begin{aligned}
   \hat{Q}_{k+1} &= \operatorname*{argmin}_Q\; \alpha_{\textrm{c}} \Big( \mathbb{E}_{s \sim \mathcal{D},\, a \sim \mu(\cdot \mid s)}\big[Q(s, a)\big] - \mathbb{E}_{(s, a) \sim \mathcal{D}}\big[Q(s, a)\big] \Big) \\
   &\quad + \frac{1}{2} \mathbb{E}_{(s, a) \sim \mathcal{D}} \Big[ \big( Q(s, a) - \hat{\mathcal{T}} \hat{Q}_k(s, a) \big)^2 \Big],
   \end{aligned}
   $$
   burada $\mathbb{E}_{\mathcal{D}}$ günlüğün geçişleri üzerinden ortalama alır,
   $\alpha_{\textrm{c}} > 0$ cezanın gücünü belirler ve $\hat{\mathcal{T}} \hat{Q}_k(s, a)$
   ise günlükte $(s, a)$ çiftinden çıkan geçişler üzerinden
   $r + \gamma \max_{a'} \hat{Q}_k(s', a')$ Q-öğrenme hedefinin ortalamasını
   alır. $\mu(a \mid s) > 0$ eşitsizliğinin yalnızca $n(s, a) > 0$ olan yerlerde
   sağlandığını varsayın; aksi halde amaç alttan sınırsız olur.
    1. $n(s, a) > 0$ olan her çiftin şu eşitliği sağladığını gösterin:
       $$\hat{Q}_{k+1}(s, a) = \hat{\mathcal{T}} \hat{Q}_k(s, a) - \alpha_{\textrm{c}} \Big( \frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1 \Big).$$
       Ceza hangi çiftleri düşürür ve hangilerini yükseltir?
    1. Bir $\pi$ politikası için $\mu = \pi$ olsun. Bir yinelemenin
       $\sum_a \pi(a \mid s) \hat{Q}_{k+1}(s, a)$ toplamını geri aktarımın aynı
       ortalamasına göre
       $\alpha_{\textrm{c}} \big( \sum_a \pi(a \mid s)^2 / \hat{\pi}_e(a \mid s) - 1 \big)$
       kadar düşürdüğünü ve bu miktarın negatif olmadığını gösterin.
    1. $\mu$ olarak ilk dar günlüğün saf tablosunun açgözlü politikasını alın.
       Canlı çiftleri için (a) şıkkındaki CQL cezasını ve `offline_q` içindeki
       $\kappa / \sqrt{n(s, a)}$ cezasını $n(s, a)$ karşısında çizin. Her ceza
       verinin hangi özelliğine yanıt verir ve ikisi hangi çiftlere farklı
       davranır?

<!--en:020c9d61-->
[Tartışmalar](https://d2l.discourse.group/t/36806)

<!--en:00f52c3d-->
Çevrim dışı Pekiştirmeli Öğrenme: Dağılım Kayması ve Kötümserlik<br>**sabit veri kümeleri · yörünge birleştirme · dağılım dışı dışdeğerleme · alt güven sınırları · CQL ve politika kısıtları**

<!--en:a480379a-->
::: {.slide title="Hiçbir Yeni Eylem Denenemediğinde Öğrenme"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:2b5ccfa1-->
- **Tamamen çevrim dışı ortamlar:** Klinik kayıtlar, öneri sistemleri ve robot uzaktan kumanda günlükleri, **ortamla sıfır ek etkileşimle** sabit bir $\mathcal{D}$ veri kümesi sağlar.

<!--en:8ebf5f4e-->
- **Denetlenmeyen maksimizasyon yanlılığı:** 100 dar FrozenLake epizodunda ($V^*(s_0) = 0.180$), saf çevrim dışı Q-öğrenme **$0.25$** tahmin ederken yalnızca **$0.11$** kazanır; çünkü hiçbir açılım şanslı zayıf destekli eylemleri çürütmez.

<!--en:7434d8f9-->
::: {.slide title="Üç Veri Rejimi: Politika İçi, Politika Dışı ve Çevrim Dışı"}

<!--en:9bcb4542-->
[Veri ve Hedef Uyumluluğu]{.kicker}

<!--en:8f4d4475-->
- **Politika içi (REINFORCE, A2C, PPO):** Mevcut $\pi_\theta$ politikasından yörüngeler gerektirir; $\rho_t$ oranları bir yığını yalnızca birkaç dönem boyunca esnetir.

<!--en:6c181ba6-->
- **Politika içi TD ($\delta_{\textrm{SARSA}} = r + \gamma Q(s', a') - Q(s, a)$):** $a' \sim \pi_e(\cdot \mid s')$ olduğundan, sabit bir günlük üzerinde SARSA $Q^{\pi_e}$ değerine yakınsar (toplayıcıyı iyileştirmek yerine değerlendirir).

<!--en:f5c0a2be-->
- **Politika dışı optimalite ($r + \gamma \max_{a'} Q(s', a')$):** $\pi_e$ politikasına bağlı değildir ve $\mathcal{D}$ açgözlü politikanın ziyaret ettiği tüm çiftler üzerinde **kapsama koşulunu** sağladığı sürece $Q^*$ değerini hedefler.

<!--en:b35c598f-->
::: {.slide title="Kaygan FrozenLake Üzerinde İki Sabit Günlük"}

<!--en:1d93fbaf-->
[Deneysel Kıyaslama]{.kicker}

<!--en:d925f941-->
$4 \times 4$ kaygan FrozenLake üzerinde ($11$ sonlanmayan hücre $\times 4$ eylem $= 44$ canlı çift, tam optimal başlangıç değeri $V^*(s_0) = 0.180$), zıt iki davranış politikasının her birinden 40'ar veri kümesi üretiyoruz:

<!--en:b6bba99b-->
- **Kapsama ve yetkinlik ödünleşimi:**
  - **Tekdüze günlük (500 rastgele epizot):** Çok düşük davranış getirisi ($0.008$), ancak ortanca destek $n(s, a) = 42$ ile canlı çiftlerin $44/44$ tamamını dener.
  - **Dar günlük (100 $\epsilon$-açgözlü uzman epizodu, $\epsilon = 0.2$):** Güçlü davranış getirisi ($0.087$), ancak eylemlerinin $85\%$ kadarını $\pi^*$ üzerinde yoğunlaştırarak ortanca desteği çift başına yalnızca $8$ örneklemde bırakır.

<!--en:d0c882ba-->
::: {.slide title="Sabit Bir Günlük Üzerinde Tablolu Q-Öğrenmeyi Tarama"}

<!--en:dfd24976-->
[Artımlı Çevrim Dışı Q]{.kicker}

<!--en:97670018-->
Kaydedilmiş geçişleri azalan adım boyu $\alpha_n = 1/(1 + 0.1 n(s, a))$ ile 200 dönem boyunca karıştırarak sabit bir $\mathcal{D}$ günlüğü üzerinde standart tablolu Q-öğrenmeyi (`offline_q_sweeps`) çalıştırabiliriz:

<!--en:5563fa44-->
::: {.slide title="Belirlilik Eşdeğerliği: Ampirik MDP'yi Çözme"}

<!--en:634596ab-->
[Ampirik Sabit Nokta]{.kicker}

<!--en:8db10f11-->
Her tarama bire bir aynı kaydedilmiş geçişleri yeniden ziyaret ettiğinden, artımlı Q-öğrenme günlüğün **ampirik MDP** optimal değer tablosuna ($\hat{P}(s' \mid s, a) = n(s, a, s')/n(s, a)$, $\hat{r}(s, a) = \sum r / n(s, a)$) yakınsar:

<!--en:a0b2de32-->
::: {.slide title="Belirlilik Eşdeğerliği: Ampirik MDP'yi Çözme (Devamı)"}

<!--en:634596ab-2-->
[Ampirik Sabit Nokta]{.kicker}

<!--en:119ffd2d-->
Tekdüze politikadan gelen 500 epizotluk bir günlükte (yaklaşık 4000 geçiş), artımlı taramalar ile doğrudan çözüm uyuşur:

<!--en:5c02a558-->
::: {.slide title="Davranış Klonlama ve Yörünge Birleştirme"}

<!--en:2d32e5c8-->
[Alt Yörüngeleri Birleştirme]{.kicker}

<!--en:deba1571-->
- **Davranış klonlama (`clone_policy`):** İyileştirme yapmaksızın ampirik sıklıkları $\hat{\pi}_e(a \mid s) = n(s, a)/n(s)$ kopyalar.

<!--en:5dbdfd65-->
- **Yörünge birleştirme:** Bellman geri aktarımları Epizot 2'nin hücre 10'daki hedefe varan devamını Epizot 1'in hızlı ön eki boyunca geriye yayar.

<!--en:e7372c1b-->
::: {.slide title="Saf Çevrim Dışı Q-Öğrenme ile Davranış Klonlama Karşılaştırması"}

<!--en:343fa0a9-->
[Ampirik Karşılaştırma]{.kicker}

<!--en:f89024af-->
40 tekdüze ve 40 dar günlük genelinde her öğrenicinin başlangıç hücresinde **tahmin ettiğini** ($\max_a \hat{Q}(s_0, a)$) politikasının **fiilen kazandığıyla** (gerçek MDP içinde tam çözülen $V^\pi(s_0)$) karşılaştırdığımızda:

<!--en:146425cf-->
- **Tekdüze günlüklerde yörünge birleştirme:** Davranış klonlama rastgele yürüyüşü kopyalar ve **$0.01$** kazanırken, saf Q-öğrenme farklı rastgele epizotlardaki iyi parçaları birleştirerek **$0.14$** kazanır ($40/40$ günlükte klonu geçerek).

<!--en:c67f6ffc-->
- **Dar günlüklerde aşırı tahmin:** Saf Q-öğrenme $39/40$ dar günlükte **$0.25 > V^* = 0.18$** tahmin ederken yalnızca **$0.11$** kazanır ($27/40$ günlükte klonun $0.09$ değerini zar zor geçerek).

<!--en:bd1aa539-->
::: {.slide title="Şişirilmiş Tahminlerin Kaynağı"}

<!--en:ef4e9d12-->
[Dağılım Dışı Seçimler]{.kicker}

<!--en:25b030e0-->
- İlk dar günlük üzerinde $\hat{Q}(s, a) - Q^*(s, a)$ tahmin hatasını çiftin örnek sayısı $n(s, a)$ karşısında çizmek, saf Q-öğrenmenin neden başarısız olduğunu ortaya koyar:

<!--en:d23c2d9c-->
- Seyrek örneklenmiş çiftler için ($n \le 10$) ampirik geçişler çok yüksek varyansa sahiptir ve hataları $-0.15$ ile **$+0.26$** arasına yayar.

<!--en:5074c256-->
- Açgözlü operatör $\operatorname{argmax}_a \hat{Q}(s, a)$, şans eseri pozitif hatalara maruz kalan zayıf destekli çiftleri ($n = 2$ veya $n = 5$) sistematik olarak seçer.

<!--en:0f2fb0e9-->
::: {.slide title="40 Dar Günlüğün Tamamında Açgözlü Seçimleri Bir Araya Toplama"}

<!--en:17b075e2-->
[Ölçülen Dağılım Kayması]{.kicker}

<!--en:87400ca6-->
Açgözlü politikanın seçtiği durum-eylem çiftlerini 40 dar veri kümesinin tamamı üzerinde bir araya toplamak, $\max_a$ operatörünün zayıf destekli ve aşırı tahmin edilmiş eylemler için bir seçim süzgeci gibi davrandığını doğrular:

<!--en:2d926f7b-->
**Çevrim dışı Dağılım Kayması:** **Açgözlü politikanın seçimlerinin tam $23\%$ kadarı** $1$ ila $5$ kaydedilmiş geçişe dayanır ve **$+0.22$** ortanca yukarı yönlü hata taşır (gerçek optimal değer $V^*(s_0) = 0.180$ değerinin kendisinden daha büyük). Günlük sabit olduğundan hiçbir çevrim içi açılım bu hayali değerleri çürütmez.

<!--en:32ec57e8-->
::: {.slide title="Belirsizlik Altında Kötümserlik: İki Kollu Haydut"}

<!--en:95a92155-->
[Alt Güven Sınırları]{.kicker}

<!--en:709237c1-->
- **Saf ampirik argmax:** Kol 2'nin 1 şanslı çekilişine aldanır ($\hat{r}(2) = 1.0$, gerçek ortalama $0.25$) ve $0.4375$ beklenen getiri kazanır.

<!--en:bea038e5-->
- **Alt güven sınırı (LCB):** $b(1) = 0.136$ ve $b(2) = 1.358$ belirsizlik yarıçaplarını çıkararak iyi desteklenen Kol 1'i güvenle seçer ($+0.364 > -0.358$).

<!--en:bdd5a639-->
::: {.slide title="Göl Üzerinde Kötümser Değer Yinelemesi"}

<!--en:5b80a234-->
[Tablolu Kötümserlik]{.kicker}

<!--en:18af06c9-->
Bir MDP'de **Kötümser Değer Yinelemesi** (Jin, Yang ve Wang, 2021), her Bellman geri aktarımının içinde ters karekök sayım cezası $\kappa / \sqrt{n(s, a)}$ çıkarır (ortamın bilinen alt sınırı olan $0$ değerinde kırparak):

<!--en:28aef53f-->
- **UCB keşfinin ayna görüntüsü (§{sec_exploration}):** Çevrim içi UCB, etmeni belirsiz çiftleri ziyaret etmeye ve düzeltici veri toplamaya teşvik etmek için $+\kappa \sqrt{\log t / n(s, a)}$ *ekler*; çevrim dışı LCB ise hiçbir zaman yeni verinin gelmeyeceği desteksiz çiftlerden politikayı uzaklaştırmak için $-\kappa / \sqrt{n(s, a)}$ *çıkarır*.

<!--en:09bec38a-->
::: {.slide title="Kötümserlik Ne Zaman Yardımcı Olur ve Ne Zaman Zarar Verir?"}

<!--en:764d8e2e-->
[Dar ve Tekdüze Günlükler]{.kicker}

<!--en:810bc883-->
40 dar ve 40 tekdüze günlüğün tamamında $\kappa = 0.1$ ile kötümser değer yinelemesini çalıştırmak, çevrim dışı kötümserliğin tam kuramsal sınırını gösterir (Rashidinejad vd., 2021):

<!--en:c55c2199-->
- **Dar uzman günlüklerinde ($\kappa = 0.1$ kazanır):** Aşırı tahmini ortadan kaldırır ($0.25 \to 0.13$), **$29/40$ günlükte** saf Q-öğrenmeyi geçer (yalnızca $1$ tanesinde kaybederek) ve **$39/40$ günlükte** davranış klonlamayı geçer.

<!--en:dd957bca-->
- **Tekdüze rastgele günlüklerde ($\kappa = 0.1$ zarar verir):** Her çift zaten iyi kapsandığında ($n \approx 42$), budanacak zayıf destekli şanslı aykırı değerler yoktur ve eşit olmayan sayım cezaları geçerli değer farklarını bozar ($28/40$ günlükte saf Q-öğrenmeye kaybederek).

<!--en:ee723c4f-->
::: {.slide title="Aşırı Kötümserlik ve Çevrim Dışı Model Seçimi İkilemi"}

<!--en:34a4af66-->
[Kappa Seçimi]{.kicker}

<!--en:811385d1-->
100 epizotluk dar günlüklerde cezayı $\kappa = 0.3$ değerine çıkarırsak ne olur?

<!--en:58ae8850-->
- **Birikimli ufuk kesintisi:** $-\kappa/\sqrt{n(s,a)}$ *her* geri aktarım adımında çıkarıldığından, cezalar bir yörünge boyunca $\sim \frac{\kappa}{\sqrt{n}(1 - \gamma)} = 20 \frac{\kappa}{\sqrt{n}}$ düzeyine kadar birikir ve $\kappa = 0.3$ değerinde başlangıç değerlerini $0.00$ düzeyine indirir.

<!--en:508d448f-->
- **Çevrim dışı $\kappa$ ayarlamak neden zordur:** Bir benzetici olmadan, yörünge önem ağırlıkları $\prod_t \frac{\pi(a_t \mid s_t)}{\pi_e(a_t \mid s_t)}$ üzerinden politika dışı değerlendirme, belirlenimci bir politika altında çoğu epizoda $0$ ağırlık atar ve geri kalanlarda varyansı patlatır.

<!--en:f6e78aab-->
::: {.slide title="Derin Çevrim Dışı Pekiştirmeli Öğrenme: Politika Kısıtları ve Değer Cezaları"}

<!--en:0c75face-->
[Tablolu Sayımların Ötesi]{.kicker}

<!--en:e31b8e4f-->
- **1. Politika kısıtları (TD3+BC, IQL, DPO):** KL veya $L_2$ eylem cezaları aracılığıyla $\pi(\cdot \mid s)$ politikasını davranış politikası $\pi_e(\cdot \mid s)$ yakınında tutar.

<!--en:820058ca-->
- **2. Muhafazakâr Q-Öğrenme (CQL; Kumar vd., 2020):** Tüm eylem değerlerini aşağı itmek (dağılım dışı zirveleri bastırarak) ve kaydedilmiş eylemleri $\hat{\pi}_e(a \mid s)$ ile orantılı biçimde yukarı çekmek için $\alpha_{\textrm{c}}\mathbb{E}_s[\log\sum_{a'} e^{Q_w(s,a')} - Q_w(s, a_{\textrm{log}})]$ terimini ekler.

<!--en:a5736104-->
::: {.slide title="Getiri Koşullu Dizi Modelleme ve Tuzakları"}

<!--en:7c1baf25-->
[Getiri Koşullandırma]{.kicker}

<!--en:0ff26c1e-->
**Decision Transformer** (Chen vd., 2021), istenen bir kalan getiri $g_t$ verildiğinde $a_t$ eylemini tahmin etmek üzere $(g_0, s_0, a_0, g_1, s_1, a_1, \dots)$ üzerinde otoregresif bir dizi modeli eğiterek Bellman geri aktarımlarını ve $\max_{a'}$ operatörünü tamamen devre dışı bırakır:

<!--en:23915724-->
- **Üstünlük (ölümcül üçlü yok):** Kaydedilmiş diziler üzerinde saf denetimli çapraz entropi veya MSE kaybı kullanılır; özyükleme ve dağılım dışı değer ıraksaması yoktur.

<!--en:1be4844d-->
- **Sınırlılık 1 (zayıf birleştirme):** Yüksek bir $g$ getirisine koşullandırıldığında model, başarısız epizotlar arasındaki alt yörüngeleri birleştirmek yerine $g$ değerine ulaşan tam yörüngeleri taklit eder.

<!--en:b1b9095f-->
- **Sınırlılık 2 (rastlantısal şans tuzağı):** **Eylem A**'nın $0.5$ olasılıkla $1$ ödediği (diğer durumda $0$, ortalama $0.5$) ve **Eylem B**'nin belirlenimci biçimde $0.6$ ödediği 1 adımlı bir haydutta:
  - Getirisi $g = 1.0$ olan kaydedilmiş her epizot Eylem A'yı seçmiştir.
  - Bu nedenle maksimum getiri $g = 1.0$ üzerine koşullandırma, optimal Eylem B ($0.60$) yerine Eylem A'yı ($0.50$) seçer.

<!--en:fc9fefcc-->
::: {.slide title="Kavram Kontrolü: Birleştirme, LCB Eşikleri ve CQL"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:9e55f275-->
Çevrim dışı pekiştirmeli öğrenmenin temellerini kavrayışınızı sınayın:

<!--en:b32c4788-->
1. **Kalibrasyon ve getiri:** Tekdüze rastgele FrozenLake günlüklerinde, davranış klonlama neden kusursuz kalibre olduğu halde ($\text{pred } 0.01 \approx \text{earned } 0.01$) saf çevrim dışı Q-öğrenmeden ($\text{earned } 0.14$) on kattan fazla daha kötüdür?

<!--en:a4167b05-->
2. **LCB için en az destek:** Bu 2 kollu haydudumuzda ($b(a) = \sqrt{\log 40 / (2n(a))}$, Kol 1 LCB $= 0.364$), Kol 2'nin ampirik ortalaması $\hat{r}(2) = 0.70$ ise LCB neden $n(2) = 10$ çekilişte Kol 2'yi reddeder de $n(2) = 17$ çekilişte kabul eder?

<!--en:f22563cb-->
3. **Tablolu CQL sabit noktası:** Tablolu CQL'de bir adım $\hat{Q}(s, a) = \hat{\mathcal{T}}\hat{Q}(s, a) - \alpha_{\textrm{c}}\big(\frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1\big)$ değerini atar. Hangi durum-eylem çiftlerinin değerleri düşürülür ve hangilerininki yükseltilir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:4b6eb8ff-->
1. Davranış klonlama herhangi bir $\max_a$ yanlılığı olmaksızın rastgele toplayıcının ortalama getirisini tahmin eder; çevrim dışı Q-öğrenme ise bir ara hücreye ulaşan rastgele bir epizodu o hücreden hedefe ulaşan *farklı* bir epizotla **birleştirir**.

<!--en:0c6e0ed9-->
2. $n(2) = 10$ iken $0.70 - \sqrt{\log 40 / 20} = 0.70 - 0.430 = \mathbf{0.270 < 0.364}$ olur; $n(2) = 17$ iken $0.70 - \sqrt{\log 40 / 34} = 0.70 - 0.329 = \mathbf{0.371 > 0.364}$ olur.

<!--en:b38d171d-->
3. $\mu$ tarafından davranış günlüğünden *daha sık* seçilen eylemler ($\mu(a \mid s) > \hat{\pi}_e(a \mid s)$) **aşağı itilirken**, günlükte yaygın olan eylemler ($\mu(a \mid s) < \hat{\pi}_e(a \mid s)$) **yukarı çekilir**.

<!--en:6789a403-->
::: {.slide title="Özet: Çevrim Dışı Pekiştirmeli Öğrenme Yöntemleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:1d065aef-->
| Yöntem | Neyi optimize eder | Birleştirme yeteneği | Dağılım dışı eylemlere karşı koruma | Dar ve tekdüze günlüklerdeki davranışı |

<!--en:5d1edee0-->
| **Davranış klonlama (BC)** | Denetimli $\max_\pi \mathbb{E}_{\mathcal{D}}[\log \pi(a \mid s)]$ | **Yok** | Tam ($\hat{\pi}_e$ üzerinde kalır) | Dar uzman günlüklerinde güçlü ($0.09$), tekdüzede başarısız ($0.01$) |

<!--en:4944aef5-->
| **Çevrim dışı SARSA** | Politika içi TD $r + \gamma Q(s', a'_{\textrm{log}})$ | **Yok** | Yalnızca $Q^{\pi_e}$ değerini hesaplar | İyileştirme olmaksızın toplayıcının değerine yakınsar |

<!--en:da9fc920-->
| **Saf çevrim dışı Q** | Ampirik Bellman $\max_{a'} \hat{Q}(s', a')$ | **Yüksek** | **Yok** (az destekli şanslı çiftleri seçer) | Tekdüzede üstün ($0.14$), dar günlükte aşırı tahmin eder ($0.25$ ile $0.11$) |

<!--en:626dd8a7-->
| **Kötümser Q / CQL** | Geri aktarımı $-\kappa/\sqrt{n}$ veya log-sum-exp ile cezalandırır | **Yüksek** | **Güçlü** (az destekli çiftleri bastırır) | Dar günlüklerde kazanır ($0.14$, $39/40$ günlükte BC'yi geçer); aşırı uygulanırsa zarar verir |

<!--en:8cf430c7-->
| **Getiri koşullandırma (DT)** | Otoregresif $\pi(a_t \mid s_{\le t}, g_{\le t})$ | **Sınırlı** | $\max_{a'}$ operatöründen kaçınır | Rastlantısal "şanslı yörünge" yanlılığına açıktır |
