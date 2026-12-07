<!--en:b311d0df-->
# Derin Q-Ağları

<!--en:128e2fcd-->
:numref:`sec_qlearning` içinde bir etmen, herhangi bir davranışın üretmiş olabileceği geçişlerden her seferinde bir geçiş işleyerek bir eylem değerleri tablosu öğrenmişti. :numref:`sec_deeprl` içinde bir politika tablosunu bir ağla değiştirip CartPole üzerinde eğittik. Q-öğrenmesi için aynısını yapmak tek satırlık bir değişiklik gibi görünür: bir ağ iki eylem değerini çıktı olarak versin ve güncelleme kuralı aynı kalsın. Politika gradyanında bu değişimin hiçbir bedeli yoktu, çünkü türetiminde tabloya dayanan hiçbir adım bulunmuyordu. Q-öğrenmesinde ise tablo $r + \gamma \max_{a'} Q(s', a')$ hedefinin tam içinde oturur. Tablo bir ağa dönüştüğü anda her güncelleme tahminle birlikte hedefi de hareket ettirir, tek bir güncelleme ağın hiç ziyaret etmediği durumların değerlerini değiştirir ve tablolu yöntemin yakınsamasını sağlayan daralma argümanı artık geçerli olmaz. Bir ağ, tablonun herhangi bir geçişten öğrenme ehliyetini koruyabilir mi?

<!--en:c4c3377b-->
2013 yılında DeepMind bünyesindeki bir grup bu değişimi çalışır hale getirdi: geçmiş geçişlerden oluşan bir depo üzerinde eğitilen bir ağ, doğrudan ekran piksellerinden yedi Atari oyununu oynamayı öğrendi :cite:`mnih2013playing`. Buna Derin Q-Ağı (Deep Q-Network, DQN) adını verdiler. 2015 yılına gelindiğinde aynı ağ ve hiperparametreler, bu kez hedefleri hesaplamak üzere ağın dondurulmuş bir kopyasıyla birlikte 49 oyunu oynadı ve bunların yarısından fazlasında bir insan test oyuncusu kadar başarılı oldu :cite:`mnih2015human`. Yöntemi kararlı tutan iki düzenek olan geçiş deposu ve dondurulmuş kopya, o günden bu yana neredeyse tüm politika dışı derin yöntemlerin parçası haline geldi. Bunlar aynı zamanda etmene önceki bölümlerin veremediği bir olanağı sağlar: aktör-eleştirmen her yığını bir kez, PPO ise birkaç dönem boyunca kullanırken DQN sakladığı her geçiş üzerinde defalarca eğitim yapar.

<!--en:d6dac93a-->
Önce saf değişimin neden başarısız olabildiğini, örnekleme gürültüsü bulunmamasına rağmen ağırlıkları sınırsız büyüyen yedi durumlu bir örnek üzerinde göstereceğiz. Ardından CartPole üzerinde DQN kuracak, neyi önlediğini görmek için dondurulmuş kopyayı kaldıracak ve hedefteki maksimum işleminin yarattığı yanlılık ile bunu azaltan küçük bir değişiklikle bölümü tamamlayacağız. :numref:`sec_regularized` bu maksimumu yumuşak bir maksimumla değiştirmişti; burada ise sert maksimum olarak kalır.

<!--en:d4e4bda9-->
Yine $0.99$ iskonto faktörüyle CartPole kullanıyoruz, ancak politika iyileştikçe epizot uzunluğu değiştiği için eğitim bütçesini $50{,}000$ ortam adımı olarak belirliyoruz. Etmen her iki ortam adımında bir, saklanan geçişlerden çekilen 128 elemanlı bir mini yığın üzerinde tek bir gradyan adımı atar. Q-ağı, bir durumu 128 birimli iki gizli katmandan geçirerek eylem başına bir değere eşler ve açgözlü eylem argmax ile seçilir. Keşif $\epsilon$-açgözlüdür ve $\epsilon$, :numref:`sec_qlearning` içindeki `linear_schedule` ile ilk 10 000 adım boyunca doğrusal olarak 1 değerinden 0.05 değerine iner. `make_env` ortamı kurar; isteğe bağlı `copies` argümanı her eylemi birkaç kez sunar (bölümün son deneyine hizmet eder ve o zamana kadar değeri 1 kalır).

<!--en:951d39c8-->
Ardından `make_qnet(seed, copies=1)`, 4 boyutlu CartPole durumunu $2 \times \text{copies}$ eylem değerine eşleyen tohumlanmış iki gizli katmanlı bir MLP kurar:

<!--en:fda610a6-->
Q-ağının katmanları, tekdüze ilklemesi :numref:`sec_deeprl` içinde anlatılan `d2l.Linear` katmanlarıdır. Flax kütüphanesinin varsayılan ilklemesiyle bu DQN çalıştırmalarımızda CartPole görevini daha az tohumda çözdü.

<!--en:61874785-->
## Kararsızlık Kaynakları

<!--en:1c0358b2-->
### Yarı Gradyan Güncellemesi

<!--en:aebed964-->
:numref:`sec_qlearning` içindeki tabloyu $w$ parametreli bir $Q_w$ ağıyla değiştirdiğimizde güncelleme eskisi gibi özyüklemeli hedefe doğru atılan bir yarı gradyan adımı olarak kalır. Bir $(s, a, r, s')$ geçişi örnekleyin, hedefi oluşturun,

<!--en:a77af6e1-->
$y$ değerini sabit tutun ve $Q_w(s, a)$ tahminini $y$ yönüne taşıyan tek bir optimize edici adımı atın. Gösterge fonksiyonu, $s'$ epizodu sonlandırdığında özyüklemeyi kaldırır. Her adım sabit bir sayıya doğru yapılan sıradan bir regresyon adımıdır. Ne var ki adımlar dizisi sabit herhangi bir amaç fonksiyonu üzerinde iniş değildir; çünkü :numref:`sec_deeprl` içinde her özyüklemeli hedef için gözlemlendiği üzere hedef sayı $w$ ile birlikte hareket eder. Dolayısıyla düşen bir kayıp, hedeflerin doğru olduğunu değil, ağın o anki hedeflerine uyum sağladığını gösterir.

<!--en:c48b5ef8-->
Bir tablo için beklenen güncelleme değer yinelemesinin sönümlü bir adımıdır ve Bellman geri aktarımı bir daralmadır (:numref:`sec_valueiter`): tüm durumlar üzerindeki en büyük hatayı $\gamma$ çarpanı kadar küçültür. Bir ağ geri aktarılmış her fonksiyonu temsil edemediğinden, her regresyon kendi sınıfı içinde hedeflere en yakın fonksiyonu döndürür. "En yakın", bir durumdaki hatanın verilerin o durumu ziyaret etme sıklığıyla orantılı sayıldığı eğitim verileri üzerindeki en küçük karelerle ölçülür; doğrusal öznitelikler için bu uyum bir izdüşümdür. Geri aktarım en büyük hatayı küçültürken, regresyon uyumu ziyaret ağırlıklı ortalama hatayı küçültür. Bu iki ölçüt uyuşmaz ve ağırlıklı hatayı azaltan bir uyum, nadir ziyaret edilen bir durumdaki hatayı büyütebilir; bir sonraki geri aktarım da bu hatayı oraya açılan durumların hedeflerine taşır. Veriler değerlendirilen politikanın kendisinden geldiğinde iki ölçüt doğrusal özniteliklerin yakınsamasına yetecek ölçüde uzlaşır :cite:`Tsitsiklis.VanRoy.1997`. Başka bir politikadan gelen verilerle ise doğrusal öznitelikler bile ıraksayabilir.

<!--en:1f9d0f60-->
### İlişkili Veriler ve Hareketli Hedefler

<!--en:069d56a1-->
Uygulamada ağ durumunu tablo durumundan daha zor kılan iki eşleşme vardır. İlki verilerdedir. Araba ve çubuk bir adımdan diğerine çok az hareket ettiğinden tek bir epizodun ardışık geçişleri neredeyse birbirinin aynıdır; bu yüzden veri akışı üzerinde geldiği anda eğitim yapmak durum uzayının dar bir bölgesini üst üste defalarca günceller. Bir tablo yalnızca ziyaret edilen elemanı değiştirdiğinden korelasyon onu yalnızca yavaşlatır. Bir ağ ise her adımda birçok durumdaki tahminini birden değiştirir (:numref:`fig_rl_table_vs_network`); dolayısıyla benzer güncellemelerden oluşan bir dizi, ağın başka yerlerde öğrendiklerini ezebilir.

<!--en:e39f7031-->
İkinci eşleşme hedeflerdedir. $y$ hedefi $Q_w$ ağını içerdiğinden her optimize edici adımı hem tahmini hem de kendisine doğru regresyon yapılan sayıyı değiştirir. :numref:`sec_actorcritic` içindeki eleştirmende de aynı eşleşme vardı, ancak o her güncellemeden sonra mevcut politikanın taze geçişleri üzerinde yeniden uyumlandırılıyordu; böylece politikanın ziyaret ettiği durumlardaki bir hata kısa sürede açığa çıkıp düzeltiliyordu.

<!--en:8462ae85-->
### Ölümcül Üçlü ve Baird Karşı Örneği

<!--en:b7a799b3-->
Q-öğrenmesinin ağ sürümünde üç bileşen bir araya gelir: *fonksiyon yaklaşıklama*, *özyükleme* ve *politika dışı veri*, yani değerleri öğrenilen politikadan başka bir politikanın topladığı veri. :numref:`fig_rl_deadly_triad` bu bölümdeki ve bir önceki bölümdeki algoritmaları kullandıkları bileşenlere göre yerleştirir. İki bileşenli her bölgede kendi koşulları altında yakınsayan bir yöntem yer alır. Tablolu Q-öğrenmesi politika dışı veriden özyükleme yapar ve :numref:`sec_qlearning` adım büyüklüğü koşulları altında yakınsar. Aktör-eleştirmendeki eleştirmenin en yalın biçimi olan doğrusal zamansal fark öğrenmesi fonksiyon yaklaşıklamayla özyükleme yapar ve veriler değerlendirilen politikadan geldiğinde doğrusal öznitelikler için yakınsar. Davranış klonlama ise bir ağı özyükleme yapmaksızın politika dışı veriye uyumlandırır; bu işlem sabit etiketlere yönelik gözetimli regresyondur. Bunlar ikililer hakkında genel bir teorem değil, yeterli koşullardır: doğrusal olmayan zamansal fark öğrenmesi politika içi veride bile ıraksayabilir :cite:`Tsitsiklis.VanRoy.1997`. *Ölümcül üçlü* adı üç bileşenin aynı anda bulunmasını ifade eder :cite:`Sutton.Barto.2018,vanHasselt.Doron.Strub.ea.2018`.

<!--en:cf009db2-->
Baird karşı örneği bu üçlüyü yedi durumlu doğrusal bir problemde yalıtır :cite:`Baird.1995`. Her ödül sıfırdır; dolayısıyla gerçek değer fonksiyonu sıfırdır ve $w = 0$ ile tam olarak temsil edilir. Hesaplama beklenen zamansal fark güncellemelerini kullandığı için örnekleme gürültüsü yoktur. Her zaman durum 7'ye giden bir politikayı değerlendirirken yedi durumu eşit ağırlıklandırır (politika dışı bir dağılım):

<!--en:9265af0e-->
Geçici bir evrenin ardından ağırlıklar her taramada sabitleşen bir çarpanla büyür: bin tarama sonunda supremum normları $10$ değerinden $335$ değerine çıkmıştır ve gerçek değeri sıfır olmasına rağmen ağırlıkların durum 7 için iddia ettiği değer $677$ olur. İşin içinde hiçbir örnekleme hatası yoktur ve adım büyüklüğünü küçültmek ıraksamayı yavaşlatsa da ortadan kaldırmaz. Gerçek değer fonksiyonu temsil edilebilir olduğundan neden yaklaşıklama hatası da değildir. Politika dışı ağırlıklandırma altında beklenen güncellemenin ağırlıkların büyüdüğü bir yönü vardır :cite:`Sutton.Barto.2018`. Durumları bunun yerine değerlendirilen politikanın kendi ziyaretleriyle ağırlıklandırmak ıraksamayı durdurur; gerçi ulaştığı değerler bu ağırlıklandırmanın hiç ziyaret etmediği durumlarda hatalıdır (alıştırma :exref:`ex_dqn-baird-on-policy`).

<!--en:7be64a52-->
Deneyim tekrarı ve hedef ağlar üçlünün hiçbir bileşenini ortadan kaldırmaz. Zamansal korelasyonu azaltır ve hedeflerin değişimini yavaşlatırlar; bu da uygulamada eğitimi çok daha kararlı kılar ancak genel bir yakınsama garantisini geri getirmez.

<!--en:23dec802-->
![Ölümcül üçlü. Her çember bir bileşendir ve her bölge bu iki bölümün öğrettiği bir algoritmayla doludur; üç bileşenin aynı anda bulunduğu merkez, DQN ile çevrim dışı Q-öğrenmesinin yaşadığı ve Baird karşı örneğinin ıraksamanın mümkün olduğunu gösterdiği yerdir. Bileşenlerden herhangi biri çıkarıldığında her biri kendi adım büyüklüğü, kapsama ve temsil koşulları altında olmak üzere bir yakınsama argümanı elde edilir: üçlü ancak ve ancak biçiminde bir teorem değil, bir uyarı örüntüsüdür.](../img/mdl-rl-deadly-triad.svg)

<!--en:d64bdad9-->
## Deneyim Tekrarı ve Hedef Ağlar

<!--en:5f272508-->
DQN iki eşleşmeye her biri için birer tane olmak üzere iki düzenekle yanıt verir. :numref:`fig_rl_dqn_dataflow` bunların birbirine nasıl oturduğunu gösterir.

<!--en:2bfefa15-->
![Bir veri akışı olarak derin Q-öğrenmesi. Davranış politikası çevrim içi ağla eylem seçer; geçişler tekrar tamponuna girer ve tekdüze örneklenen mini yığınlar zaman sırasını karıştırarak verileri neredeyse bağımsız ve yeniden kullanılabilir kılar. Regresyon hedefi ağın her $C$ adımda bir yenilenen dondurulmuş kopyasıyla hesaplanır; böylece eşzamanlamalar arasında hedefler sabit kalır. Gradyan tam olarak tek bir yol boyunca çevrim içi ağın içine akar; dondurulmuş kopyadan gelen işaretli kenar gradyan taşımaz. Saklanan her geçiş $\mathrm{term}$ bayrağını taşır ve hedefteki $1 - \mathrm{term}$ maskesi özyüklemeyi yalnızca gerçek bir sonlanmada durdurur. Çizilen tampon doludur ve uzun bir çalıştırmanın durağan durumu olarak en eski elemanlarını dışarı atar; bu bölümdeki çalıştırmalarda ise 50 000 adımlık bütçe 200 000 yuvalık halkayı hiçbir zaman doldurmadığından hiçbir kayıt çıkarılmaz.](../img/mdl-rl-dqn-dataflow.svg)

<!--en:55e44b01-->
### Deneyim Tekrarı

<!--en:2f2b808e-->
İlişkili verilerin çaresi bir *deneyim tekrarı tamponu* (experience replay buffer) kullanmaktır :cite:`Lin.1992`. Her geçiş büyük bir dizide saklanır ve her eğitim mini yığını bu diziden tekdüze çekilir. Böylece bir mini yığın farklı zamanlarda toplanmış geçişleri bir araya getirir ve her geçiş birçok güncellemede kullanılır. Q-öğrenmesi buna izin verir, çünkü $(s, a, r, s')$ için hedef $a$ eylemini seçen politikaya bağlı değildir. Deneyim tekrarının bir sakıncası vardır: saklanan geçişlerin çoğu daha eski politikalarca toplandığından hedeflerdeki bir hata, mevcut davranış o hatanın yaşadığı durumları yeniden ziyaret edene kadar birçok güncelleme boyunca varlığını sürdürebilir.

<!--en:ff315f26-->
`ReplayBuffer`, bir geçişin beş alanını önceden ayrılmış dizilerde tutar: durum, eylem, ödül, sonraki durum ve sonlanmayı kaydeden `term` bayrağı. `add` bir sonraki boş yuvaya bir geçiş yazar (dizi dolduğunda en eskisinin üzerine yazar), `sample` ise tekdüze olarak `batch_size` adet yuva çekip bunları :numref:`sec_policygradient` içindeki `Batch` nesnesi olarak döndürür:

<!--en:1f440462-->
Bu bölümdeki kapasite $200{,}000$ geçiştir; bu sayı $50{,}000$ adımlık bütçeden büyük olduğundan hiçbir geçiş dışarı atılmaz (alıştırma :exref:`ex_dqn-shrink-buffer` daha küçük bir tamponu inceler). Tekdüze çekimde epizot sırası bulunmadığı için `sample` her geçişi bir uzunluklu bir epizot parçası olarak bildirir. Böyle bir yığın üzerinde `reward_to_go` ödülün kendisidir ve :numref:`sec_deeprl` içindeki `truncation_bootstrap` verilen bir $\hat V$ değer tahmini için $\gamma (1 - \mathrm{term})\, \hat{V}(s')$ terimini ekler; dolayısıyla toplamları :numref:`sec_actorcritic` içindeki `td_target` fonksiyonunun hesapladığı tek adımlı hedeftir. Deneyim tekrarı geriye yalnızca tek adımlı hedefi bıraktığından tek adımlı özyüklemeyle eşleşir. $n$ adımlı bir hedef ardışık geçişlere ihtiyaç duyar, bu yüzden tamponun bunların sırasını koruması gerekirdi (alıştırma :exref:`ex_dqn-nstep-replay`).

<!--en:c26cac42-->
### Hedef Ağ

<!--en:4e0657d7-->
Hareketli hedeflerin çaresi *hedef ağ* (target network) kullanmaktır :cite:`mnih2015human`. Çevrim içi ağın dondurulmuş bir $Q_{w^-}$ kopyası tüm özyüklemeleri hesaplar:

<!--en:d6901edc-->
ve bu kopya her $C$ ortam adımında bir (burada 250 adımda bir) $w^- \leftarrow w$ atamasıyla çevrim içi ağırlıklarla eşzamanlanır. Eşzamanlamalar arasında hedefler sabit durur ve çevrim içi ağ sıradan bir regresyon problemi çözer. Tahminler hedeflere her gradyan adımında bir değil, eşzamanlama başına bir kez geri beslenir. :numref:`sec_actorcritic` içindeki eleştirmen her yığın taze olduğu için en yeni ağırlıklarından özyükleme yapıyordu; deneyim tekrarı bu tazeliği ortadan kaldırır ve DQN, yavaş değişen bir regresyon problemi karşılığında birkaç yüz adım eski hedefleri kabul eder.

<!--en:2aad4569-->
Bir adımın büyüklüğünü iki ek denetim daha sınırlar. Huber kaybı 1 değerinin altındaki kalıntılar için karesel, üstündekiler için doğrusaldır; bu sayede tahmine göre türevi hiçbir zaman 1 değerini aşmaz. Tam gradyan aynı zamanda Huber kaybının sınırlamadığı $\nabla_w Q_w(s, a)$ çarpanını da içerdiğinden, güncelleme parametre gradyanının normunu özgün makalenin değil Stable-Baselines3 kütüphanesinin varsayılanı olan 10 değerinde kırpar :cite:`Raffin.Hill.Gleave.ea.2021`. Kodda `q_values` ağı gradyan kaydetmeden bir NumPy durumu üzerinde çalıştırır, `fit_q` sabit $y$ hedeflerine doğru $Q_w(s, a)$ üzerinde kırpılmış tek bir Huber adımı atar ve `q_step` ise DQN güncellemesini yapar: hedefler, dondurulmuş kopyanın $\max_{a'} Q_{w^-}(s', a')$ özyüklemesiyle hesaplanan `batch.td_target` değerleridir.

<!--en:bee12a54-->
`q_values`, ağ yapısı başına bir ileri geçiş derleyen `d2l.forward_np` fonksiyonudur (:numref:`sec_utils`). Norm kırpma optimize edici zincirinin bir parçasıdır ve `q_step` kendi içindeki `td_target` hesabıyla birlikte derlenir. Derlenmiş bir fonksiyon `d2l.Batch` değil diziler aldığından, `q_step` yığının sütunlarını alır ve yalnızca `td_target` çağırmak için içeride yeniden bir `Batch` kurar.

<!--en:b53114de-->
### Eğitim Döngüsü

<!--en:02d20d5a-->
Öğrenicinin çerçeveler arasında farklılık gösteren kısımları `make_learner` içinden gelir: dondurulmuş kopya, optimize edici, örneklenmiş bir yığın üzerinde `step` güncelleme kuralının bir adımını atan `update` ve çevrim içi ağırlıkları dondurulmuş kopyaya kopyalayan `sync`.

<!--en:dec6d9e3-->
`nnx.cached_partial`, döngünün her çağrıda modülleri baştan dolaşmaması için ağı, kopyasını ve optimize ediciyi derlenmiş adıma bir kez bağlar.

<!--en:d48e636d-->
Döngü, $\epsilon$ olasılıkla rastgele eylem ve aksi halde argmax seçen :numref:`sec_qlearning` içindeki `epsilon_greedy` ile $\epsilon$-açgözlü davranır, her geçişi saklar ve 1000 adımlık ısınmanın ardından her iki adımda bir örneklenmiş bir mini yığın üzerinde `update` çağırır. Bu bölümün deneyini tek bir anahtar kurar. `use_target=True` iken kopya her `sync_every` adımda bir yenilenir. `use_target=False` iken her adımdan sonra yenilenir; böylece hedefi doğrudan çevrim içi ağın kendisi hesaplar; bu da hedef ağsız saf reçetedir. `step` argümanı güncelleme kuralını, `copies` ise her eylemin kopya sayısını seçer. Her epizodun sonunda üreteç adım sayısını, epizodun getirisini ve merkezlenmiş $s_0 = \mathbf{0}$ başlangıç durumundaki $\max_a Q_w(s_0, a)$ ağ tahminini döndürür.

<!--en:5fed1bb3-->
Tampon hiçbir zaman `truncated` bayrağını değil, yalnızca `terminated` bayrağını saklar. 500 adımda kesilen bir CartPole epizodu geleceği olan bir durumda sona erer ve :numref:`sec_qlearning` orada özyüklemeyi maskelemenin ağa hayatta kalmanın değersiz olduğunu öğrettiğini göstermişti; alıştırma :exref:`ex_dqn-terminated-not-done` nelerin ters gideceğini izler.

<!--en:ecb04604-->
### Hedef Ağ Ablasyonu

<!--en:3bbdd245-->
Dondurulmuş kopya gerekli midir? Her koldan, bu anahtar dışında bire bir aynı olan üçer tohum eğitiyoruz. Aşağıda bir olayın tohumlar arasında ne sıklıkla gerçekleştiğine dair ifadeler kol başına yirmi tohum üzerinden doğrulandı. Sonraki hücrelerin eğitilmiş etmenleri değerlendirebilmesi için ağlar eğitim döngüsünün dışında kurulur. `train_checked` fonksiyonu `train_dqn` döngüsünü sarar. Epizot bazlı kayıtları toplar ve 5000 ortam adımının her katını geçen ilk epizot bitiminde (ve bütçe sonunda bir kez daha) her zaman $\mathrm{argmax}_a Q_w(s, a)$ seçen *açgözlü politikayı* ortamın ayrı bir kopyası üzerinde on epizot boyunca çalıştırır; `d2l.evaluate`, bir politikanın belirli sayıda epizot üzerindeki getiri ortalamasını alan :numref:`sec_valueiter` Monte Carlo değerlendirmesidir ve `greedy` bir Q-ağını böyle bir politikaya dönüştürür. Bu kontroller eğitimi değiştirmez; değer tahminleri anlaşıldıktan sonra bunları okuruz.

<!--en:c5068294-->
`train_checked` kullanarak şimdi `arms = ('DQN', 'no target network')` içindeki her kol için üçer tohum eğitiyor, epizot bazlı eğitim kayıtlarını `runs` içinde ve düzenli açgözlü değerlendirme puanlarını `checks` içinde saklıyoruz:

<!--en:107c7b9d-->
Tohumlar farklı sayıda epizot tamamladığından grafiği bütçenin yazıldığı birim olan ortam adımlarına karşı çizdiriyoruz. `d2l.on_grid` her çalıştırmanın epizot bazlı kayıtlarını ortak bir ortam adımı ızgarasına yeniden örnekler ve `d2l.plot_curves` en düşükten en yüksek tohuma uzanan bir bantla birlikte tohumlar üzerinden ortancayı çizer:

<!--en:6a4f41ed-->
Bir hedef ağ varken her tohum rastgele politikanın yaklaşık 20 olan getirisinden yüzlerce adımlık getirilere yükselir; gerçi eğriler tırtıklı kalır. Son keşif oranı $\epsilon = 0.05$ yirmi adımda bir rastgele eylem zorlamayı sürdürdüğü için davranış getirisi politikayı olduğundan düşük gösterir. Hedef ağ olmadığında ise getiri hiçbir zaman rastgele politikanınkinin üzerine çıkamaz ve kısa sürede arabanın her adımda aynı yöne itildiği bir epizodun uzunluğu olan yaklaşık 9 düzeyine düşer.

<!--en:e5baa4b5-->
Değer tahminleri neyin ters gittiğini ortaya koyar. Eğitim döngüsü merkezlenmiş başlangıç durumunda $\max_a Q_w(s_0, a)$ değerini kaydeder ve bunun nerede bitmesi gerektiğini önceden söyleyebiliriz. Tampon özyüklemeyi yalnızca `terminated` üzerinde maskelediği için güncelleme 500 adım sınırının ötesine özyükleme yapmayı sürdürür ve durumda saat bilgisi yoktur. Dolayısıyla ağ, süre sınırının süreci değil yalnızca veri toplamayı durdurduğu sürekli bir görevin değerini öğrenir. Çubuğu sonsuza dek dengede tutan bir politika başlangıçtan itibaren $\sum_t \gamma^t = 1/(1-\gamma) = 100$ kazanır ve her adım 1 ödediği için hiçbir politika bundan fazlasını kazanamaz. Kesikli çizgi bu tavanı işaretler:

<!--en:774b2742-->
DQN tahmini tavana doğru tırmanırken hedef ağsız tahmin $10^8$ sınırını aşar. Bu kaçışın keyfi bir yöne değil yukarı doğru gerçekleşmesinin nedeni CartPole görevinin her adımda 1 ödemesidir. Epizodu sonlandırmayan her geçişin hedefi $1 + \gamma \max_{a'} Q_w(s', a')$, yani ağın kendi iskonto edilmiş çıktısından bir fazladır ve $Q_w(s, a)$ değerini ona doğru yükselten paylaşılan parametreler, $s'$ durumu $s$ durumuna yakın olduğu için $Q_w(s', \cdot)$ değerini de yükseltir. Hedef her adımda tahminin önünde gider ve tırmanışı hiçbir şey durduramaz. :numref:`fig_rl_target_feedback` bu döngüyü ve dondurulmuş kopyanın kestiği tek kenarı çizer.

<!--en:b745e16a-->
![CartPole üzerinde hedef ağsız Q-öğrenmesi. Bir gradyan adımı $Q_w(s, a)$ değerini kendi $y$ hedefine doğru yükseltir; paylaşılan ağırlıklar $Q_w(s', \cdot)$ değerini de yükseltir; bir sonraki hedef $Q_w(s', \cdot)$ üzerinden hesaplandığından onunla birlikte yükselir ve bir sonraki adım bu daha yüksek hedefi izler. Bunun yerine hedefi dondurulmuş bir $Q_{w^-}$ kopyası hesapladığında bir sonraki eşzamanlamaya kadar işaretli kenar kesilmiş olur.](../img/mdl-rl-target-feedback.svg)

<!--en:547603cc-->
Dondurulmuş kopya hedefi 125 gradyan adımı boyunca sabit tuttuğundan değerler her seferinde ancak bir eşzamanlama kadar tırmanabilir. Her değerin sıfırdan başladığını ve çevrim içi ağın iki eşzamanlama arasında kendi hedeflerine tam uyum sağladığını varsayalım. O zaman $n$ eşzamanlama sonrasında hiçbir değer

<!--en:7368074c-->
yani 1 ödüllü $n$ adımın iskonto edilmiş getirisini aşamaz. Bütçe ilk gradyan adımından sonra yaklaşık 196 eşzamanlama barındırır; bu da başlangıç durumu değerini yaklaşık 86 ile sınırlar. Çizdirilen tahmin bu sınırı yakından izler, yaklaşık 10 000 adımdan itibaren birkaç puan üzerinde seyreder ve her tohumda 86 üzerinde biter; çünkü ağ genelleme yapar: bir durumun değerini yükselten bir adım komşularını da yükselttiğinden değer, eşzamanlama başına bir geri aktarımdan daha hızlı yayılır (alıştırma :exref:`ex_dqn-sync-period`).

<!--en:f4528e64-->
Hedef ağ bu geri besleme için tek onarım yolu değildir. PQN :cite:`Gallici.Fellows.Ellis.ea.2025` hem dondurulmuş kopyayı hem de tekrar tamponunu bırakır, her gizli katmanın aktivasyonlarını normalleştirir ve paralel çalışan birçok ortamdan veri toplar; alıştırma :exref:`ex_dqn-layernorm` bu normalleştirmeyi CartPole üzerinde dener.

<!--en:f1b8c48d-->
### Açgözlü Politikanın Değerlendirilmesi

<!--en:ff7ed917-->
Getiri eğrisi bir çalıştırmanın zayıf bir özetidir. Keşif eylemlerini içerir, son değeri çalıştırmanın ne zaman durduğuna bağlıdır ve en iyi değeri tüm eğriye bakıldıktan sonra seçildiğinden her yöntemi olduğundan başarılı gösterir. Bu nedenle açgözlü politikayı önceden sabitlenmiş bütçelerde değerlendiriyoruz. Bunlar `train_checked` fonksiyonunun kaydettiği kontrollerdir: her 5000 ortam adımından sonraki on epizotluk açgözlü getiri ve bütçe sonundaki son ölçüm:

<!--en:113dd0c2-->
Bu biçimde kontrol edildiğinde DQN'nin açgözlü politikası ilk 30 000 adım boyunca çoğunlukla yaklaşık 50 ila 250 getiride kalır (ara sıra erken bir kontrolde 500 görülür) ve ardından çoğu tohumda 35 000 ile 45 000 adım arasında 500 düzeyine ulaşır. İyi bir kontrol nihai değildir: çıktıdaki bir tohumun yaptığı gibi bazı tohumlar daha sonra yüzlerce puan geriye düşer ve yirmi tohumun yaklaşık yarısında bu durum görülür. Hedef ağ olmadığında açgözlü politika hiçbir kontrolde yaklaşık 10 adımdan fazla dayanamaz; yani daha uzun eğitmek onu kurtarmaz. DQN saklanan her geçiş üzerinde defalarca eğitim yapsa da çubuğu tam epizot boyunca dengede tutmak için :numref:`sec_ppo` içinde yığın başına dört dönem çalıştıran PPO'nun ihtiyaç duyduğundan daha fazla ortam adımına gereksinim duyar.

<!--en:a4a3e02e-->
Açgözlü getiri, ağın politikanın ne kadar iyi olduğunu bilip bilmediğini değil, yalnızca politikanın ne kadar iyi olduğunu söyler. :citet:`Hasselt.Guez.Silver.2016` bir değer tahminini, tahmin ettiğini iddia ettiği büyüklük olan açgözlü politikanın fiilen kazandığı iskonto edilmiş getiriye karşı sınar. `audit` eğitilmiş bir ağ için üç sayı hesaplar: 100 epizot üzerinden açgözlü getiri, 20 epizot üzerinden açgözlü politikanın iskonto edilmiş getirisi (`gamma` ile `d2l.evaluate`) ve $\max_a Q_w(s_0, a)$ tahmini. Epizotlar merkezlenmiş duruma yakın başladığından iskonto edilmiş getiri $s_0$ durumunun değerini ölçer. 500 adım sınırı altında kusursuz bir politika bile yalnızca $(1 - \gamma^{500})/(1 - \gamma) \approx 99.3$ kazanır; bu değer sürekli görevin tavanından biraz daha küçüktür.

<!--en:1a6f6a89-->
Açgözlü politikanın çubuğu dengede tuttuğu çalıştırmalarda tahmin, politikanın kazandığı iskonto edilmiş getirinin yaklaşık sekiz puan yakınında ve çoğunlukla altında kalır; çünkü bütçe sonunda değerler hâlâ tırmanmaya devam eder (yukarıdaki başlangıç durumu değeri grafiği henüz düzleşmemiştir). Açgözlü politikanın başarısız olduğu çalıştırmalarda ise (beş tohumun yaklaşık ikisinde) tahmin politikanın kazandığının üzerindedir ve bu tür çalıştırmaların yaklaşık yarısında fark 20 puanı aşar. İki eylem varken ağın politikasının sunduğundan fazlasını vaat ettiğine dair tek işaret bu başarısız çalıştırmalardır; ancak etkiyi ölçmek için sayıları çok azdır ve başka hatalarla fazla iç içe geçmişlerdir. Daha temiz bir sınama daha fazla eylem üzerinden alınan bir maksimuma ihtiyaç duyar.

<!--en:aa00c0b7-->
## Aşırı Tahmin

<!--en:5f8d90a6-->
### Sayılarla Maksimizasyon Yanlılığı

<!--en:099f8fba-->
:eqref:`eq_dqn_target` ile verilen hedef, tahmin edilen eylem değerlerini maksimize eder. Gürültülü tahminler için $\mathbb{E}[\max_{a'}\hat{Q}(s',a')]\geq\max_{a'}\mathbb{E}[\hat{Q}(s',a')]$ eşitsizliği geçerlidir ve gürültü hangi eylemin en büyük olduğunu değiştirebildiğinde eşitsizlik kesin olur. :numref:`sec_qlearning` bu yanlılığı bir tabloda göstermiş, :numref:`sec_regularized` ise sert maksimumun tekdüze referanslı yumuşak geri aktarımın $\beta\to0$ limiti olduğunu ortaya koymuştu. Fonksiyon yaklaşıklamayla birlikte bir durumdaki yanlılık, o duruma ulaşan durumların hedeflerine taşınır :cite:`Thrun.Schwartz.1993`.

<!--en:ad2acbcb-->
Aşağıdaki benzetim dört eyleme sıfır olan aynı gerçek değeri verir ve her tahmine bağımsız birim gürültü ekler. Tekil tahmin edici bir eylemi aynı gürültülü değerlerle hem seçer hem değerlendirir. Çift tahmin edici ise bir gürültülü değer kümesiyle seçer ve bağımsız ikinci bir kümeyle değerlendirir :cite:`vanHasselt.2010`:

<!--en:6cbce485-->
Birim gürültülü dört tahminin maksimumu yaklaşık bir birimlik yukarı yönlü yanlılık taşır. Seçim ve değerlendirme için bağımsız tahminler kullanıldığında, hangi eylem seçilmiş olursa olsun değerlendiricinin gürültüsü sıfır ortalamaya sahiptir ve ölçülen yanlılık sıfıra yakındır. :numref:`fig_rl_max_bias`, bağımsız çift tahmin edici sıfırda kalırken tekil tahmin edicinin yanlılığının eylem sayısıyla büyüdüğünü gösterir. Bir sonraki belirtecini $10^5$ eylem arasından seçen bir dil modeli, gürültülü tahminler üzerinden alınan bir maksimum nedeniyle çok daha büyük bir yanlılıkla karşılaşırdı; dil modellerinin eğitim sonrasında Q-ağı yerine politika gradyanları kullanmasının birkaç nedeninden biri budur. Sabit bir veri kümesi ise abartılmış bir eylemi düzeltecek hiçbir yeni etkileşim gerçekleşmediği için yanlılığı daha da kötüleştirir (:numref:`sec_offline`).

<!--en:ec722469-->
![Gürültülü tahminler üzerinden alınan maksimum yukarı yönlü yanlıdır. Sol: gerçek değeri sıfır olan dört bağımsız tahminden en büyüğünün dağılımı ile tek bir tahminin dağılımının karşılaştırması; maksimum $1.03$ düzeyinde ölçülen bir yanlılık taşır. Sağ: tekil tahmin edicinin yanlılığı eylem sayısıyla büyürken, bir tahmin kümesinin eylemi seçip bağımsız diğer kümenin puanladığı bağımsız çift tahmin edicinin yanlılığı tüm aralık boyunca sıfırdan ayırt edilemez.](../img/mdl-rl-max-bias.svg)

<!--en:539886ec-->
### Çift DQN

<!--en:17ea875b-->
Çift tahmin edici iki değer tahminine ihtiyaç duyar ve DQN'de halihazırda iki ağ vardır. Çift DQN (Double DQN) :cite:`Hasselt.Guez.Silver.2016`, eylemi çevrim içi ağla seçer ve hedef ağla değerlendirir:

<!--en:651ad81e-->
Böylece çevrim içi ağın şans eseri yüksek değer biçtiği bir eylemi farklı bir ağ puanlar. Bu değişiklik yeni bir ağ gerektirmez; yalnızca $s'$ üzerinde çevrim içi ağın fazladan bir ileri geçiş yapması yeterlidir. Kopya en fazla 125 gradyan adımı önceki çevrim içi ağ olduğu için iki ağ tam bağımsız değildir; bu yüzden Çift DQN yanlılığın yalnızca bir kısmını giderir. Değerlendiren tahmin seçen tahminle $\rho$ katsayısıyla ilişkiliyse geriye kalan yanlılık, tekil tahmin edici yanlılığının $\rho$ katıdır (alıştırma :exref:`ex_dqn-max-bias-closed-form`). `q_step` üzerinde gereken değişiklik üç satırdır:

<!--en:06f726ac-->
### Çoğaltılmış Eylemler

<!--en:280c9c0a-->
CartPole maksimum işlemine seçebileceği pek az seçenek sunar. Birim gürültülü iki bağımsız tahminden büyüğünün yanlılığı $1/\sqrt{\pi} \approx 0.56$, yani dört eylemli değerin yaklaşık yarısıdır ve ablasyondaki iki eylemli tahminler eşzamanlama gecikmesiyle ters yöne çekilir. Görevi değiştirmeden eğitilmiş bir ağ üzerinde yanlılığı görmek için CartPole eylemlerinin her birini dokuz kez sunuyoruz. `make_env(copies=9)` tam Atari eylem kümesinin büyüklüğü olan 18 eylem açar ve $a$ eylemi arabayı $a \bmod 2$ eylemiyle aynı biçimde iter; `make_qnet(seed, copies=9)` ise 18 çıktı üretir. Kopyalar ne en iyi değerleri ne de 100 olan tavanı değiştirir. 18 çıktı iki değerin her birine ait dokuzar gürültülü tahmindir ve hedefteki maksimum, gerçek bir ağ üzerinde :numref:`fig_rl_max_bias` sağ paneline karşılık gelecek biçimde dokuz tahminden en şanslı olanını seçer. Bir sonraki hücre 18 eylemli DQN ve Çift DQN ile iki eylemli Çift DQN'yi eğitir ve eğitilen her ağı denetler (iki eylemli DQN ablasyondaki koldur):

<!--en:ce0b73aa-->
Her kol için tohum başına açgözlü getiriyi, açgözlü politikanın iskonto edilmiş getirisini ve başlangıç durumu tahminini yazdırıyoruz:

<!--en:6a5bbd4b-->
18 eylemli ikilinin eğitim boyunca tavana karşı başlangıç durumu tahminleri şöyledir:

<!--en:b9bc5cb9-->
Her eylem dokuz kez sunulduğunda DQN'nin başlangıç durumu tahmini her tohumda tavanın üzerinde, tipik olarak 10 ila 30 puan üstünde sonlanır. Açgözlü politikasının çubuğu dengede tutup yaklaşık 99 kazandığı çalıştırmalarda tahmin bu getiriyi de yaklaşık aynı miktarda aşar. Görevin izin verdiği hiçbir değer tavanın üzerinde yer almadığından aşırı tahmin başka hiçbir değerlendirmeye gerek kalmaksızın kesindir. Grafikte DQN tahmini 40 000 adımdan önce tavanı aşar ve yükselmeyi sürdürürken Çift DQN tahmini tavana yakın veya altında kalır. Çift DQN tahmini neredeyse her tohumda 10 ila 25 puan daha düşük, yani tavana yakın biter; yine de politikası başarısız olan bir tohum hedefi aşabilir. Yirmi adet 18 eylemli DQN çalıştırmasından birkaçı, yanlılığın özyükleme üzerinden geri beslenmesiyle 50 000 adımda hâlâ tırmanmaya devam eder. İki eylemle iki hedef birkaç puan içinde uyuşur ve bu bütçede hiçbir kolun açgözlü getirisi tohumlar arası değişkenliğin ötesinde farklılaşmaz. CartPole üzerinde çift tahmin edici, açgözlü politikanın çubuğu ne kadar iyi dengelediğini değiştirmeden değer tahminlerini daha doğru hale getirir.

<!--en:3c10f2ec-->
Artık bir değer ağını herhangi bir politikadan gelen ve defalarca tekrarlanan geçişler üzerinde, hedefleri sabit tutan dondurulmuş bir kopya ve maksimumun hedefleri şişirmesini önleyen ikinci bir tahminle eğitebiliyoruz. Her iki onarım da eylemler üzerinden maksimumun hesaplanabildiğini varsayar: CartPole'un iki itişi ve Atari'nin 18 oyun kolu eylemi sonlu bir liste oluşturur. Bir motorun torku ise bir aralıktaki gerçek sayıdır ve bunun üzerinden argmax almak her adımda başlı başına bir optimizasyon problemidir. Bir sonraki bölüm deneyim tekrarını ve dondurulmuş kopyayı koruyup maksimumu en iyi eylemi önermek üzere eğitilen ikinci bir ağla değiştirir ve böylece :numref:`fig_rl_roadmap` politika dışı sütununu tamamlar.

<!--en:30ac03ff-->
## Özet

<!--en:81c838a6-->
Q-tablosunun yerine geçen bir ağ fonksiyon yaklaşıklama, özyükleme ve politika dışı veriyi bir araya getirir; Baird'in yedi durumu bu bileşimin gerçek değerler temsil edilebilir olduğunda ve örnekleme gürültüsü bulunmadığında bile ıraksayabildiğini gösterir. DQN üç bileşeni de korur ve iki eşleşmeyi onarır: bir tekrar tamponu ardışık geçişlerin korelasyonunu kırıp her birini defalarca yeniden kullanır, dondurulmuş bir hedef ağ ise eşzamanlamalar arasında regresyon hedeflerini sabit tutar. CartPole üzerinde dondurulmuş kopyayı kaldırmak başlangıç durumu değerini $10^8$ üzerine fırlatır; kopya kullanıldığında değer her seferinde bir eşzamanlama ilerleyerek 100 tavanına doğru tırmanır ve açgözlü politika çoğu tohumda 35 000 ile 45 000 ortam adımı sonrasında tam 500 adım boyunca çubuğu dengede tutar. Hedefteki maksimum değerleri yukarı yönlü yanlı kılar; aralarından seçim yaptığı eylem sayısı arttıkça bu yanlılık büyür ve her eylem dokuz kez sunulduğunda DQN tahmini her tohumda tavanın üzerinde biter. Çift DQN eylemi çevrim içi ağla seçip dondurulmuş kopyayla değerlendirir ve fazladan tek bir ileri geçiş bedeliyle bu yanlılığın büyük kısmını ortadan kaldırır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:3e98d4e8-->
1. [code] **Politika içi ağırlıklandırma altında Baird örneği.** :numref:`subsec_dqn-deadly-triad` içindeki Baird karşı örneği hesabı, `.mean(0)` aracılığıyla yedi durumu eşit ağırlıklandırır. Matris biçiminde tek bir tarama $\alpha = 0.01$ ile $\mathbf{w} \leftarrow \mathbf{w} + \alpha A \mathbf{w}$ şeklindedir ve burada

   $$A = \Phi^\top D (\gamma P - I) \Phi,$$

   ifadesinde $D$ durum ağırlıklarının köşegen matrisi, $P$ ise her satırı tüm olasılığı durum 7'ye koyan değerlendirilen politikanın geçiş matrisidir.
    1. $D = I/7$ için $A$ matrisinin özdeğerlerini hesaplayın. Gerçel kısmı en büyük olan $\lambda$ özdeğeri için $1 + \alpha\lambda$ büyüklüğünü, $20{,}000$ taramalık bir çalıştırmanın sonlarında $\mathbf{w}$ supremum normunun tarama başına büyüme çarpanıyla karşılaştırın.
    1. Değerlendirilen politika durum 7'ye geçip orada kaldığı için ziyaret dağılımı tüm ağırlığı durum 7'ye verir. Yinelemeyi bu ağırlıklandırmayla yeniden çalıştırın. Hangi ağırlıklara ve hangi durum değerlerine yakınsar ve bu değerler gerçek değerlerle karşılaştırıldığında nasıldır?
    1. İki ağırlıklandırmayı $\mathbf{d} = (1 - p)\,\mathbf{1}/7 + p\,\mathbf{e}_7$ biçiminde karıştırın ve $\gamma \in \{0.9, 0.95, 0.99\}$ için ikiye bölme yöntemiyle $A$ matrisinin hiçbir özdeğerinin pozitif gerçel kısma sahip olmadığı en küçük $p$ değerini bulun. Yinelemenin tolere ettiği politika dışı ağırlık miktarı iskonto faktörüne nasıl bağlıdır?
   :exlabel:`ex_dqn-baird-on-policy`

<!--en:c4352e39-->
1. **Tamamlandı değil, sonlandı.** `train_dqn` yalnızca `float(terminated)` sakladığı için CartPole görevinin 500 adımlık süre sınırına giren bir geçiş özyükleme yapmayı sürdürür. Bunun yerine `float(terminated or truncated)` saklayan bir gerçekleştirimi ele alın.
    1. Açgözlü politika henüz birkaç yüz adım içinde başarısız olurken bu değişiklik saklanan geçişlerden hangilerini etkiler; her epizot süre sınırına ulaşmaya başladığında hangilerini etkiler?
    1. Gözlemde saat bulunmadığı için ağ, 499. adımdaki bir durumu 50. adımdaki benzer bir dengeli durumdan ayırt edemez. Dengeli durumlar üzerindeki tahminini, her adımda 1 ödül ödeyen ve $H$ adım sonra kesilen tek durumlu bir görevin değeri olan tek bir $q$ sayısıyla modelleyin. Hatalı maskeyle bir epizodun $H$ geçişinden $H - 1$ tanesinin hedefi $1 + \gamma q$, sonuncusununki ise $1$ olur. Ortalaması alınmış güncellemenin sabit noktasının $q = H / \big(H - \gamma (H - 1)\big)$ olduğunu gösterin ve $H = 500$ ile $\gamma = 0.99$ için hesaplayın. :numref:`subsec_dqn-ablation` başlangıç durumu değeri grafiği tavan olarak $1/(1 - \gamma)$ çizgisini işaretler. $q$ değerini, kalan zaman bilindiğinde 500 adımlık bir epizodun başlangıç durumunun değeri olan $(1 - \gamma^{H})/(1 - \gamma)$ ile karşılaştırın. Saati olmayan bir ağ için bu ikisinden hangisi hatalı gerçekleştirimin tavanıdır? Son tahminin $94$ çıkması neye işaret eder?
   :exlabel:`ex_dqn-terminated-not-done`

<!--en:56bc4aca-->
1. [code] **Kapalı biçimde maksimizasyon yanlılığı.** Aynı $0$ gerçek değerine sahip $m$ eyleme ait $X_1, \ldots, X_m$ tahminlerinin her biri $\sigma^2$ varyanslı ortak normal dağılımlı olsun.
    1. $m = 2$ ve bağımsız tahminler için $\max(x, y) = (x + y)/2 + |x - y|/2$ özdeşliğini kullanarak $\mathbb{E}[\max(X_1, X_2)] = \sigma/\sqrt{\pi}$ olduğunu gösterin.
    1. Tek bir ağın çıktıları gizli katmanlarını paylaştığı için hataları ilişkilidir. $m = 2$ ve $X_1$ ile $X_2$ arasındaki korelasyon $c$ iken yanlılığın $\sigma \sqrt{(1 - c)/\pi}$ haline geldiğini gösterin.
    1. Çift DQN'de çevrim içi ağın seçtiği eylemi hedef ağ değerlendirir ve iki ağın hataları ilişkilidir. $a$ eyleminin değerlendiren tahminini $Y_a = \rho X_a + \sqrt{1 - \rho^2}\, Z_a$ olarak modelleyin; burada $Z_1, \ldots, Z_m$ her biri sıfır ortalamalı, $\sigma^2$ varyanslı ve $X_1, \ldots, X_m$ değişkenlerinden bağımsız olsun ki $Y_a$ değişkeni $\sigma^2$ varyansa ve $X_a$ ile $\rho$ korelasyonuna sahip olsun. $Y_{\mathrm{argmax}_a X_a}$ yanlılığının $\rho\, \mathbb{E}[\max_a X_a]$ olduğunu gösterin.
    1. :numref:`subsec_dqn-max-bias` içindeki benzetimi değiştirerek (a) ve (c) şıklarını doğrulayın: iki eylem kullanın ve $\rho \in \{0, 0.5, 0.9\}$ için taze standart normal `noise` kullanarak ikinci tahmini `rho * est + np.sqrt(1 - rho**2) * noise` biçiminde çekin.
   :exlabel:`ex_dqn-max-bias-closed-form`

<!--en:666f19a7-->
1. [code] **Tekrar kullanımı ve tampon kapasitesi.** ● Tampon `warmup` adet geçiş tutmaya başladıktan sonra `train_dqn`, her `train_freq` $= 2$ ortam adımında bir tekdüze örneklenmiş `batch_size` $= 128$ geçiş üzerinde bir gradyan adımı atar. Varsayılan kapasiteyle hiçbir geçiş tampondan çıkarılmaz.
    1. $t_0 \geq 1000$ adımında saklanan bir geçişin çalıştırma boyunca beklenti olarak yaklaşık $64 \ln(50{,}000/t_0)$ kez örneklendiğini gösterin ve bunu $t_0 \in \{1000, 25{,}000, 49{,}000\}$ için hesaplayın. Güncellemelere eğitimin hangi evresinden gelen veriler baskın çıkar?
    1. 500 geçişlik kapasiteyle bir geçiş, dolu tamponda kaldığı süre boyunca beklenti olarak kaç kez örneklenir? Bunu (a) şıkkıyla karşılaştırın.
    1. `buffer_size` değerini $500$ ve $5000$ yapın; `train_dqn` tamponda `warmup` geçiş birikene kadar beklediği için küçük kapasitede `warmup` değerini 500 düzeyine indirin. Her kapasite için birer tohum eğitin ve getiri eğrisi ile başlangıç durumu değeri izini varsayılan çalıştırmayla karşılaştırın. Bozulma eğitimin hangi aşamasında ortaya çıkar?
    1. Küçük bir tampon hem bir mini yığındaki geçişleri ilişkili hale getirir hem de eski durumları atar. İki etkiyi ayırmak için varsayılan kapasiteyi koruyun ve `ReplayBuffer.sample` metodunu tekdüze çekilen bir başlangıç indisinden itibaren `batch_size` adet ardışık geçiş döndürecek biçimde değiştirin. Bu çalıştırmayı 500 kapasiteli çalıştırmayla karşılaştırın. (c) şıkkındaki hasarı iki etkiden hangisi açıklar?
   :exlabel:`ex_dqn-shrink-buffer`

<!--en:4d7d3a57-->
1. [code] **Eşzamanlama periyodu.** ● `train_dqn` çevrim içi ağırlıkları her `sync_every` $= 250$ ortam adımında, yani her 125 gradyan adımında bir hedef ağa kopyalar.
    1. :numref:`subsec_dqn-ablation`, $n$ eşzamanlama sonrasında her değeri $(1 - \gamma^n)/(1 - \gamma)$ ile sınırlar. İlk gradyan adımını izleyen eşzamanlamaları sayarak `sync_every` $\in \{10, 50, 250, 1000, 5000\}$ değerleri için bütçe sonunda bu sınırı hesaplayın.
    1. DQN kolunu bu beş değerle ikişer tohum üzerinden yeniden çalıştırın ve bütçe sonundaki açgözlü değerlendirmeyi ve başlangıç durumu değeri izini kaydedin. Taramanın hangi ucu hedef ağsız çalıştırma gibi davranır? Hangi uçta (a) şıkkındaki sınır çalıştırmanın ulaşabileceği değeri kısıtlar?
    1. Sınır, her değerin sıfırdan başladığını ve çevrim içi ağın eşzamanlamalar arasında hedeflerine tam uyum sağladığını varsayar. `sync_every` $= 250$ ile tek bir tohumun ilk 40 eşzamanlamasının her birinin hemen öncesinde $\max_a Q_w(s_0, a)$ değerini kaydedin ve sınıra karşı çizdirin. Çalıştırma sınırı ilk nerede aşar ve bu aşma iki varsayımdan hangisini ihlal eder?
   :exlabel:`ex_dqn-sync-period`

<!--en:4d8f3f9a-->
1. **Tekrar tamponundan n-adımlı hedefler.** ● DQN'nin birçok ardılı :eqref:`eq_dqn_target` tek adımlı hedefini, :numref:`sec_actorcritic` içindeki $n$ adımlı getirinin sonunda maksimum bulunan hali olan $n$ adımlı bir hedefle değiştirir:

   $$y^{(n)}_t = \sum_{i=0}^{n-1} \gamma^i r_{t+i} + \gamma^n \max_{a'} Q_{w^-}(s_{t+n}, a'),$$

   burada ifade $t + n$ adımının ötesine devam eden bir epizot için yazılmıştır.
    1. `ReplayBuffer.sample` yalıtılmış geçişler döndürür. $y^{(n)}_t$ hedefinin oluşturulabilmesi için tampon ne saklamalı ve `sample` indislerini nasıl seçmelidir?
    1. $j < n$ olmak üzere $t + j$ adımında sonlanan bir epizot için $y^{(n)}_t$ ifadesini yazın. Epizot bunun yerine $t + j$ adımında süre sınırıyla kesildiğinde ifade nasıl değişir?
    1. $a_{t+1}, \ldots, a_{t+n-1}$ eylemleri daha eski bir ağın $\epsilon$-açgözlü davranış politikası tarafından seçilmişti. $n = 2$ ve $Q_{w^-} = Q^*$ için $\mathbb{E}[y^{(2)}_t \mid s_t, a_t]$ beklentisini yazın ve bunun ancak $a_{t+1}$ eyleminin bir olasılıkla $Q^*$ için açgözlü olması halinde $Q^*$ değerinin tek adımlı hedefine eşit olduğunu gösterin. $n$ adımlı hedef hangi politikanın değerini tahmin eder?
    1. :numref:`sec_actorcritic` içindeki $n$ adımlı getiriler (c) şıkkındaki soruyu gündeme getirmemişti. Neden?
   :exlabel:`ex_dqn-nstep-replay`

<!--en:b24c3ccb-->
1. [code] **Hedef ağlı Baird örneği.** ●● DQN kendi özyüklemesini ağırlıkların dondurulmuş bir kopyasından hesaplar. :numref:`subsec_dqn-deadly-triad` içindeki Baird karşı örneği hesabında `delta` değerini bir `w_target` kopyasından `gamma * (Phi @ w_target)[6] - Phi @ w` olarak hesaplayın ve her $k$ taramada bir `w_target = w.copy()` ataması yapın.
    1. $k \in \{1, 10, 30, 100, 300, 1000\}$ için $100{,}000$ tarama çalıştırın ve hem $\mathbf{w}$ supremum normunu hem de en büyük değer hatası $\max_i |(\Phi \mathbf{w})_i|$ büyüklüğünü çizdirin. Yineleme hangi $k$ değerleri için yakınsar ve hızı $k$'ye nasıl bağlıdır? Değerlerin sıfıra yaklaştığı yerde $\mathbf{w}$ supremum normu neden sıfıra yaklaşmaz?
    1. `Phi` matrisinin yedi satırının doğrusal bağımsız olduğunu, dolayısıyla her hedef değer vektörünün bir $\mathbf{w}$ tarafından tam olarak temsil edildiğini gösterin. İki eşzamanlama arasındaki regresyon tam olarak çözülseydi her pozitif durum ağırlıklandırması altında her eşzamanlamanın $\mathbf{v}$ değerlerini $\gamma P \mathbf{v}$ vektörüne eşleyeceği sonucunu çıkarın. (a) şıkkının her iki ucunu açıklamak için bunu kullanın.
    1. Tsitsiklis ve Van Roy'un karşı örneğinde sonlanmayan iki durum tek bir $w$ ağırlığı için $w$ ve $2w$ değerlerine sahiptir ve her ödül sıfırdır. Birinci durum ikinciye geçer; ikinci durum $1 - \xi$ olasılıkla olduğu yerde kalır, aksi halde sonlanır. Her iki durumu eşit ağırlıklandırın. Dondurulmuş bir $w_k$ ağırlığının hedeflerine yapılan tam en küçük kareler regresyonunun $w_{k+1} = \gamma (6 - 4\xi)\, w_k / 5$ verdiğini ve hedef ağsız yarı gradyan yinelemesinin de $\gamma$ ve $\xi$ üzerindeki aynı koşul altında ıraksadığını gösterin.
    1. Her iki örnek de üçlünün tüm bileşenlerini içerir. Fonksiyon sınıfının hangi özelliği hedef ağın onardığı örneği onaramadığından ayırır?

    *Richard S. Sutton ve Andrew G. Barto'nun
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf)
    kitabındaki Örnek 11.1'den uyarlanmıştır.*
   :exlabel:`ex_dqn-baird-target-network`

<!--en:a9593da7-->
1. [extended] **Hedef ağ yerine LayerNorm.** ●● :citet:`Gallici.Fellows.Ellis.ea.2025`, son katman ağırlıkları üzerinde $\ell_2$ cezasıyla eğitilen LayerNorm katmanlı yeterince geniş bir Q-ağının politika dışı veride bile hedef ağ olmaksızın zamansal fark öğrenmesi için bir kararlılık koşulunu sağladığını ispatlar. Deneylerinde Baird karşı örneği dışındaki tüm ortamlarda tek başına LayerNorm yeterli olmuştur.
    1. `make_qnet` içindeki her gizli doğrusal katmandan sonra, ReLU öncesine bir LayerNorm ekleyin ve hedef ağsız kolu üç tohum üzerinde yeniden çalıştırın. Başlangıç durumu değeri izlerini ve açgözlü değerlendirmeleri :numref:`subsec_dqn-ablation` içindeki her iki kolla karşılaştırın.
    1. Aynı katmanları hedef ağını koruyan DQN koluna ekleyin. LayerNorm orada neyi değiştirir?
    1. (a) şıkkındaki bir tohum yine de ıraksarsa son doğrusal katmanın ağırlıklarına bir $\ell_2$ cezası ekleyin ve ıraksamayı önleyen en küçük katsayıyı bulun. Büyük bir katsayı öğrenilen değerlere ne yapar?
    1. Teorem yeterince geniş ağları ve düzenlileştirilmiş bir güncellemeyi ele alır. Deneyiniz teoremin hangi varsayımlarını sağlar? (a)–(c) şıklarındaki hangi sonuçlar makalenin iddiasıyla çelişir, hangileri yalnızca kapsamının dışında kalır?
   :exlabel:`ex_dqn-layernorm`

<!--en:42be191d-->
[Tartışmalar](https://d2l.discourse.group/t/36804)

<!--en:486893f4-->
Derin Q-Ağları, Tekrar Tamponları ve Çift DQN<br>**ölümcül üçlü · Baird karşı örneği · deneyim tekrarı · hedef ağlar · maksimizasyon yanlılığı · Çift DQN**

<!--en:09051ca5-->
::: {.slide title="Saf Sinirsel Q-Öğrenmesi Neden 10^8 Üzerine Patlar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:cd1bcb68-->
- **Kontrolsüz geri besleme döngüsü:** CartPole üzerinde ($\gamma = 0.99$ değerinde $V^\infty = 100$), $Q_w(s, a)$ değerini doğrudan $1 + \gamma \max_{a'} Q_w(s', a')$ üzerine regrese etmek paylaşılan ağırlıklar aracılığıyla $Q_w(s', \cdot)$ değerini de yukarı çekerek açgözlü getiri $\sim 9$ düzeyine çökerken tahminleri **$10^8$** üzerine fırlatır.

<!--en:6458e095-->
- **DQN atılımı (Mnih vd., 2015):** Deneyim tekrarı ve dondurulmuş bir $Q_{w^-}$ hedef ağı politika dışı değer öğrenmesini kararlı kılar.

<!--en:1748ced5-->
::: {.slide title="Yarı Gradyan Geri Aktarımları En Küçük Karelerle Neden Çatışır?"}

<!--en:470751d7-->
[Kararsızlık Kaynakları]{.kicker}

<!--en:6e52c0f2-->
- **Hareketli hedefler:** Yarı gradyan adımları $w$ parametresini güncellerken $y$ hedefini sabit tutar; dolayısıyla sabit hiçbir kayıp üzerinde gradyan inişi değildir.

<!--en:fa09cfc0-->
- **Norm uyuşmazlığı:** Bellman geri aktarımı $\|\cdot\|_\infty$ supremum normunda daralma sağlarken, sinirsel regresyon $\|\cdot\|_\infty$ normunu genişletebilen ziyaret ağırlıklı bir $L_2(d)$ normunda izdüşüm yapar.

<!--en:d4f25bd9-->
::: {.slide title="Ölümcül Üçlü ve Baird Karşı Örneği"}

<!--en:db0f0718-->
[Temel Kuram]{.kicker}

<!--en:bc6dbafd-->
- **Ölümcül üçlü (Sutton ve Barto, 2018):** Kararsızlık, **fonksiyon yaklaşıklama**, **özyükleme** ve **politika dışı veri** aynı anda bir araya geldiğinde ortaya çıkar.

<!--en:3bd7a315-->
- **Baird 7 durumlu karşı örneği (1995):** Doğrusal değer fonksiyonu $v = \Phi \mathbf{w}$ (8 ağırlık, 7 durum), her yerde sıfır ödül ($\mathbf{w} = \mathbf{0}$ ile tam temsil edilebilen $V^* = \mathbf{0}$) ve tam beklenen güncellemeler (sıfır gürültü).

<!--en:824ae128-->
- Her zaman durum 7'ye sıçrayan bir politikayı değerlendirirken tekdüze politika dışı durum ağırlıklandırması altında $\|\mathbf{w}\|_\infty$ normu $10 \to 335$ biçiminde üstel olarak ıraksar.

<!--en:800afc5b-->
::: {.slide title="Algoritmalar Ölümcül Üçlünün Neresinde Yaşar?"}

<!--en:e9c6b82f-->
[Algoritmik Sınıflandırma]{.kicker}

<!--en:1092ca7e-->
- **Herhangi iki bileşen yakınsayabilir:**
  - *Özyükleme + politika dışı (ağ yok):* **Tablolu Q-öğrenmesi** $\|\cdot\|_\infty$ büzülmesiyle yakınsar.
  - *Fonksiyon yaklaşıklama + özyükleme (politika içi):* **Doğrusal TD($0$) / aktör-eleştirmen** değerlendirilen politikanın durağan dağılımı altında yakınsar (Tsitsiklis ve Van Roy, 1997).
  - *Fonksiyon yaklaşıklama + politika dışı (özyükleme yok):* **Davranış klonlama** sabit hedefler üzerinde standart gözetimli öğrenmedir.

<!--en:1334c912-->
- **Merkez kesişim:** DQN ve çevrim dışı pekiştirmeli öğrenme üçünü birden birleştirir ve mimari kararlılaştırma gerektirir.

<!--en:9bd23766-->
::: {.slide title="İki Mimari Düzenek: Deneyim Tekrarı ve Hedef Ağlar"}

<!--en:d9229db3-->
[DQN Mimarisi]{.kicker}

<!--en:dcc216fe-->
- **Düzenek 1 (deneyim tekrarı tamponu):** $(s, a, r, s', \textrm{term})$ geçişlerini dairesel bir halkada saklar ve tekdüze mini yığınlar örnekleyerek zamansal korelasyonu kırar ve her geçişi onlarca kez yeniden kullanır.

<!--en:0198cf3d-->
- **Düzenek 2 (dondurulmuş hedef ağ $Q_{w^-}$):** $\max_{a'} Q_{w^-}(s', a')$ özyüklemesini yalnızca her $C = 250$ ortam adımında bir eşzamanlanan dondurulmuş ağırlık kopyasından hesaplayarak hedefleri $125$ gradyan adımı boyunca durağan tutar.

<!--en:6f93c5df-->
::: {.slide title="Deneyim Tekrarı: Önceden Ayrılmış Halka Tampon" layout="tight"}

<!--en:db513a2b-->
[Tekrar Mekaniği]{.kicker}

<!--en:cfc13c85-->
- **Dairesel halka tampon ($200{,}000$ yuva):** `ptr = (ptr + 1) % cap` konumunda en eski geçişlerin üzerine yazar ve korelasyonsuz 1 adımlı parçalardan oluşan $128$ elemanlı tekdüze mini yığınlar örnekler.

<!--en:f30d83c6-->
::: {.slide title="Deneyim Tekrarı: Önceden Ayrılmış Halka Tampon (Kod)" layout="tight"}

<!--en:db513a2b-2-->
[Tekrar Mekaniği]{.kicker}

<!--en:fe7c93aa-->
::: {.slide title="Kırpılmış Huber Kaybıyla Hedef Ağ Regresyonu"}

<!--en:90a8fefb-->
[Güncelleme Gerçekleştirimi]{.kicker}

<!--en:79e8791c-->
Eşzamanlamalar arasında (her $C = 250$ adımda bir) $Q_w$, gradyan normu `10.0` değerinde kırpılmış durağan bir Huber regresyonu çözer:

<!--en:8320039f-->
::: {.slide title="CartPole Üzerinde DQN Eğitim Döngüsü" layout="tight"}

<!--en:b0a65151-->
[Eğitim Döngüsü]{.kicker}

<!--en:d77fcefa-->
$1{,}000$ adımlık ısınmanın ardından `train_dqn` $\epsilon$-açgözlü davranır ($10\text{k}$ adımda $\epsilon: 1.0 \to 0.05$), her `train_freq = 2` adımda bir güncellenir ve her `sync_every = 250` adımda bir (`use_target=False` olduğunda her adımda) $w^- \leftarrow w$ eşzamanlaması yapar:

<!--en:4620fd49-->
::: {.slide title="CartPole Üzerinde DQN Eğitim Döngüsü (Devamı)" layout="tight"}

<!--en:b0a65151-2-->
[Eğitim Döngüsü]{.kicker}

<!--en:7df0f4b2-->
Her ortam adımı eylem seçer, geçişi saklar ve ardından kendi çizelgelerine göre eğitim ve eşzamanlama yapar:

<!--en:7f1aa261-->
CartPole görevinin 500 adımlık süre sınırına ulaşan epizotların devam değerini özyüklemeyi sürdürmesi için hiçbir zaman `terminated or truncated` değil, her zaman `float(terminated)` saklayın.

<!--en:405891d6-->
::: {.slide title="Ablasyon: Hedef Eşzamanlamalı ve Eşzamanlamasız Davranış Getirileri"}

<!--en:2f6749f2-->
[Hedef Ağ Ablasyonu]{.kicker}

<!--en:ea26f3b3-->
- Her $250$ adımda bir yenilenen dondurulmuş hedef ağla (**DQN**) her tohum rastgele politikanın getirisinden ($\sim 20$) yüzlerce adıma tırmanır ($\epsilon = 0.05$ keşfi hâlâ $20$ eylemde $1$ tanesini rastgele seçer).

<!--en:4461ad27-->
- **Hedef ağ olmadan** (`use_target=False`, her adımdan sonra eşzamanlama) politika her tohumda $\sim 9$ adıma çöker ve bir daha toparlanamaz.

<!--en:fd8ab646-->
::: {.slide title="Hedef Eşzamanlamaları Boyunca Değer Yayılımını Sınırlama"}

<!--en:81350fdb-->
[Hedef Ağ Neden Çalışır?]{.kicker}

<!--en:2a98ddb3-->
- Hedef ağ olmadığında paylaşılan ağırlıklar $Q_w(s, a)$ ile birlikte $Q_w(s', \cdot)$ değerini de yükselterek $\max_a Q_w(s_0, a) > 10^8$ patlamasına yol açar.

<!--en:094c384d-->
- **Eşzamanlama sınırı:** Değerler $0$ noktasından başlar ve eşzamanlamalar arasında hedeflere tam uyum sağlarsa $r=1$ ile $n$ eşzamanlama sonunda hiçbir değer şu sınırı aşamaz:
  $$Q \le \sum_{k=0}^{n-1} \gamma^k = \frac{1 - \gamma^n}{1 - \gamma}$$

<!--en:237ccba5-->
- $50{,}000$ adım boyunca (ısınma sonrası $n \approx 196$ eşzamanlama) üst sınır $\approx 86$ olur; sinirsel genelleme $\max_a Q_w(s_0, a)$ değerini bu eğrinin hemen üzerine çıkararak gerçek tavan olan $100$ değerine taşır.

<!--en:a719fa6e-->
::: {.slide title="Sabit Adım Bütçelerinde Düzenli Açgözlü Değerlendirme"}

<!--en:024ded35-->
[Politika Değerlendirme]{.kicker}

<!--en:0aeed4eb-->
Eğitim getiri eğrileri keşif amaçlı $\epsilon$-açgözlü eylemleri politika iyileştirmeleriyle karıştırır. Belirlenimci **açgözlü politikayı** ($\operatorname{argmax}_a Q_w(s, a)$) sabit $5{,}000$ adımlık kilometre taşlarında 10 epizot boyunca değerlendirmek yansız bir ilerleme izi sağlar:

<!--en:9f7466b0-->
- **DQN ilerlemesi:** Açgözlü getiriler ilk $30{,}000$ adım boyunca $50$–$250$ civarında kalır, ardından çoğu tohumda $35{,}000$ ile $45{,}000$ adım arasında $500$ adım tavanına ulaşır (bazı tohumlar geçici olarak geri düşse de).

<!--en:f042b146-->
- **Hedef ağ yok:** $50{,}000$ adımlık çalıştırmanın tamamı boyunca hiçbir değerlendirme kontrol noktasında $\sim 10$ adımı aşamaz.

<!--en:7122e43b-->
::: {.slide title="Değer Tahminlerini Gerçekleşen Getirilere Karşı Denetleme"}

<!--en:b9106305-->
[Değer Kalibrasyonu]{.kicker}

<!--en:d38551fc-->
Yüksek bir açgözlü getiri *değer tahminlerinin* doğru olduğunu değil, *argmax sıralamasının* iyi olduğunu gösterir. van Hasselt, Guez ve Silver (2016) yaklaşımını izleyerek `audit`, $\max_a Q_w(s_0, a)$ tahminini politikanın gerçek 500 adımlık iskonto edilmiş getirisiyle karşılaştırır ($(1 - 0.99^{500})/0.01 \approx 99.3$ tavanı):

<!--en:1578fc72-->
- Çözülen tohumlarda $Q_w(s_0, a)$ değeri $99.3$ sınırının $\sim 8$ puan yakınında durur; başarısız tohumlarda (politikanın çubuğu erken düşürdüğü durumlarda) ağ çoğu kez kendi iskonto edilmiş getirisini $20+$ puan **fazla tahmin eder**.

<!--en:97b51fe1-->
::: {.slide title="Maksimizasyon Yanlılığı: Maksimum Alma Neden Aşırı Tahmin Üretir?"}

<!--en:bc589876-->
[Aşırı Tahmin Yanlılığı]{.kicker}

<!--en:4c82cfe3-->
- Jensen eşitsizliği uyarınca gürültülü tahminlerin maksimumu yukarı yönlü yanlıdır: $\mathbb{E}[\max_a \hat{Q}(s', a)] \ge \max_a \mathbb{E}[\hat{Q}(s', a)]$ (Thrun ve Schwartz, 1993).

<!--en:17577cfb-->
- Gerçek değeri $0$ ve bağımsız $\mathcal{N}(0, 1)$ gürültülü $m = 4$ eylem için tekil $\max_a \hat{Q}(a)$ tahmin edicisi ortalama **$+1.03$** verir.

<!--en:f5941ee7-->
- **Çift tahmin edici (van Hasselt, 2010):** Bir tahminle $a^\star = \operatorname{argmax}_a \hat{Q}^{(1)}(a)$ seçip bağımsız ikinci bir tahminle $\hat{Q}^{(2)}(a^\star)$ değerini hesaplamak her $m$ eylem sayısı için **$0.000$** beklentisine sahiptir.

<!--en:e70eeab7-->
::: {.slide title="Çift DQN: Seçimi Değerlendirmeden Ayırma"}

<!--en:85d73890-->
[Çift DQN]{.kicker}

<!--en:391ab3f7-->
- **Ayrıştırılmış seçim ve değerlendirme (van Hasselt vd., 2016):** $a^\star$ eylemini *seçmek* için çevrim içi $Q_w$ ağını, *değerlendirmek* için ise $Q_{w^-}$ hedef ağını yeniden kullanır.

<!--en:6c00916a-->
::: {.slide title="Çoğaltılmış 18 Eylemle Aşırı Tahmini Açığa Çıkarma"}

<!--en:e6766613-->
[18 Eylemli Denetim]{.kicker}

<!--en:afd57b88-->
CartPole'un 2 itişinin her birini $9$ kez sunmak (`copies=9`, Atari eylem kümesinin boyutu olan 18 eylem) $Q^*$ değerini ve $V^\infty = 100$ tavanını değiştirmez, ancak $\max_{a'}$ işlemini $9$ gürültülü eylem başlığından en şanslısını seçmeye zorlar:

<!--en:bfea2a5c-->
- 18 eylemle **standart DQN her tohumda ulaşılmaz $100$ tavanının $10$ ila $30$ puan üzerinde biterken**, **Çift DQN** tahminleri $10$–$25$ puan aşağı çekerek $100$ yakınında tutar.

<!--en:c83ebc57-->
::: {.slide title="Çift DQN 18 Eylemli Tahminleri Tavana Yakın Tutar"}

<!--en:cdbe23e5-->
[Değer Yörüngesi Karşılaştırması]{.kicker}

<!--en:816c0ca8-->
- 18 eylemli CartPole görevinde eğitim boyunca $\max_a Q_w(s_0, a)$ izlendiğinde standart DQN'nin $40{,}000$ adımdan önce $100$ kuramsal tavanını aştığı ve maksimizasyon yanlılığı özyükleme üzerinden geri beslendikçe tırmanmayı sürdürdüğü görülür.

<!--en:5de72181-->
- Çift DQN'nin ayrıştırılmış hedefi değer yörüngesini gerçek sürekli görev tavanı olan $100$ yakınında sınırlı tutar.

<!--en:a712b046-->
::: {.slide title="Kavram Kontrolü: Üçlü, Eşzamanlama Sıklığı ve Belirteç Uzayları"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:1775cdbb-->
Şu üç tasarım sorusunu çözün:

<!--en:3e0b5ed6-->
1. **Üçlü tespiti:** (a) Tablolu Q-öğrenmesi, (b) sinir ağlı politika içi REINFORCE ve (c) davranış klonlama yöntemlerinde ölümcül üçlünün hangi bileşenleri eksiktir?

<!--en:c976ac55-->
2. **Eşzamanlama periyodunu yavaşlatma:** $50{,}000$ adımlık bütçemizde ($1{,}000$ adımlık ısınma) `sync_every` değerini $C = 250$ yerine $C = 1{,}000$ yaparsak $\gamma = 0.99$ değerinde $n = 49$ eşzamanlama sonrasında $Q(s_0, a)$ üzerindeki $(1 - \gamma^n)/(1 - \gamma)$ kuramsal üst sınırı nedir?

<!--en:37199cdf-->
3. **LLM'ler için Q-öğrenmesi:** Bir dil modelinin $m = 10^5$ belirteçlik sözcük dağarcığı üzerinde neden standart bir DQN eğitmiyoruz?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:58007ad6-->
1. (a) **Fonksiyon yaklaşıklama** yok; (b) **özyükleme** ve **politika dışı veri** yok; (c) **özyükleme** yok.

<!--en:9347ea17-->
2. $n = 49$ eşzamanlamayla $(1 - 0.99^{49}) / 0.01 \approx \mathbf{38.9}$ bulunur: çok yavaş hedef eşzamanlaması regresyonu kararlı kılar ancak değer yayılımını aç bırakır.

<!--en:9dc336cb-->
3. Birim varyanslı $m = 10^5$ gürültü değişkeninin beklenen maksimumu $\approx \mathbf{4.4\sigma}$ düzeyindedir ($\sqrt{2 \ln 10^5} \approx 4.8\sigma$ ile sınırlanır ve $Q_{w^-}$, $Q_w$ ile yüksek korelasyonlu kalır); bu da $10^5$ başlık üzerinde devasa bir maksimizasyon yanlılığı yaratır.

<!--en:c5f03741-->
::: {.slide title="Özet: Politika Dışı Derin Değer Öğrenmesini Kararlı Kılma"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:e6a8810d-->
| Bileşen / çeşitleme | Mekanizma | Önlenen hata kipi | Maliyet / ödünleşim |

<!--en:2c1036ed-->
| **Deneyim tekrarı** | Halka tampondan tekdüze mini yığın örneklemesi | Zamansal korelasyon ve yıkıcı unutma | Politika dışı hedef gerektirir; 1 adımlı parçalar kullanır |

<!--en:226bca0c-->
| **Hedef ağ ($Q_{w^-}$)** | Her $C = 250$ adımda bir eşzamanlanan dondurulmuş kopya | Kontrolsüz geri besleme döngüsü ($Q(s_0) > 10^8$) | Ödülü eşzamanlama başına $1$ ufuk adımı yayar |

<!--en:3d051f78-->
| **Sonlanma maskesi** | Özyüklemeyi `truncated` değil `terminated` üzerinde maskeleme | 500. adıma kadar hayatta kalmanın $0$ değerinde olduğunu yanlış öğretme | Sürekli görev değeri $V^\infty = 1/(1-\gamma) = 100$ öğrenir |

<!--en:ebfe42b6-->
| **Çift DQN** | $Q_{w^-}(s', \operatorname{argmax}_{a'} Q_w(s', a'))$ | Çok sayıda eylem üzerinde yukarı yönlü maksimizasyon yanlılığı | Güncelleme başına $1$ ek çevrim içi ileri geçiş |
