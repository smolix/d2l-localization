<!--en:d448a3cd-->
# Keşif

<!--en:0fc3f14f-->
Sevilen bir restorana yeniden gitmek iyi bir yemek sağlar; yeni bir restoran ise daha iyi ya da daha kötü bir yemek verebilir ve sonsuza dek sevilen restoranda kalmak bunu hiçbir zaman öğrenememek demektir. Değerini yalnızca seçerek öğrendiğimiz seçenekler arasında tekrar tekrar seçim yaptığımız her durumda aynı soru ortaya çıkar: ne sıklıkla yeni bir şey denemeliyiz ve ne zaman durabiliriz?

<!--en:24e1ffeb-->
William Thompson bu problemi 1933 yılında tıp için ortaya koydu: önceki hastaların durumuna bakıldığında sıradaki hasta iki tedaviden hangisini almalıdır :cite:`Thompson.1933`? Herbert Robbins bunu 1952 yılında her seferinde hangisinden örneklem alınacağını seçerek iki kitleden tekrar tekrar örnekleme yapma problemi olarak yeniden ifade etti :cite:`Robbins.1952`. Problem kısa süre sonra tek kollu haydut denilen kumar makinesinden esinle *iki kollu haydut* adını aldı; ikiden fazla seçenek olduğunda buna *çok kollu haydut* denir. 1985 yılında Tze Leung Lai ve Robbins, öğrenme maliyetinin deneme sayısıyla birlikte büyümesi gerektiğini ama bu sayının logaritması kadar küçük tutulabileceğini gösterdi :cite:`Lai.Robbins.1985`.

<!--en:3150b4cd-->
:numref:`sec_qlearning` içindeki Q-öğrenmesi aynı soruyla karşılaştı ve buna kaba bir yanıt verdi. Tablosunun yalnızca denediği elemanlarını öğrendi ve tablosunun düşük puan verdiği komutları denemeye devam etmek için $\epsilon$ olasılıkla rastgele davrandı. Bu kuralın gözle görülür bir maliyeti vardır: yirmi adımda bir rastgele davranmaya zorlandığında kaygan göldeki en iyi politika %73 yerine zamanın yaklaşık %54'ünde başarılı olur. Doğru deneme miktarı bu mudur? Farklı bir kural daha az kaybederek aynı ölçüde öğrenebilir mi?

<!--en:44da0725-->
Bu soru bir doğrulayıcıyla eğitilen dil modelleri için de yeniden önem kazanır. Model bir isteme karşılık birkaç yanıt örnekler, bir denetleyici bunları puanlar ve model daha iyi puan alan yanıtlara doğru yönelir. Her yanıt aynı puanı alırsa yönelinecek hiçbir şey kalmaz ve modelin daha iyi bir yanıt bulabilmesinin tek yolu kendi rastgeleliğidir.

<!--en:46c260f0-->
Bu ödünleşimi önce maliyetinin tam olarak ölçülebildiği tek durumlu bir problemde, yani haydut probleminde inceliyoruz. Ardından denenmemiş bir çifti denemenin uzun bir eylem dizisi gerektirebildiği MDP'lere dönüyor ve :numref:`sec_mdp` içindeki doğrulayıcı göreviyle bitiriyoruz.

<!--en:ea434966-->
## Çok Kollu Haydut

<!--en:9892452c-->
Bir haydut, tek durumlu bir MDP'dir. Her turda etmen birkaç koldan birini çeker ve rastgele bir ödül alır. Yaptığı hiçbir şey sırada neyin geleceğini değiştirmez ve hiçbir ödül gecikmez; dolayısıyla geriye tek bir soru kalır: hangi kol en iyisidir? Etmen buna yalnızca kolları çekerek yanıt verebilir ve daha kötü bir kolun her çekilişi en iyi kola harcanmamış bir çekiş demektir.

<!--en:1c89abee-->
### Kollar ve Pişmanlık

<!--en:a18a1bb2-->
Bernoulli ödüllü on kol kullanıyoruz: $a$ kolu $\mu_a$ olasılıkla $1$, aksi halde $0$ döndürür. Üçüncü kol olan en iyi kol $\mu^* = \max_a \mu_a = 0.90$ değerine, ikinci en iyi kol ise $0.60$ değerine sahiptir. Etmen $\mu_a$ değerlerini bilmez. $a$ kolunun $n(a)$ çekilişinden sonra, bu çekişlerin $1$ döndüren kesri olan ampirik ortalamayı $\hat\mu(a)$ bilir. Bir *haydut kuralı* bu çeteleleri sıradaki kola eşler. `bandit_run` fonksiyonu tüm rastgeleliği `rng` üretecinden çekerek bir kuralı `num_pulls` tur boyunca oynatır; her kol için `wins` ve `count` çetelelerini tutar ve bunları kurala aktarır:

<!--en:33d84b8f-->
Fonksiyon her çekişin ödülü yerine eksiğini kaydeder. Başarı oranı bir politikanın ne kadar iyi olduğunu söyler; bir öğrenici içinse öğrenmenin ne kadara mal olduğunu bilmek isteriz. $u$ turunda $a_u$ kolunun çekilişi beklentide en iyi kolun $\mu^* - \mu_{a_u}$ kadar gerisinde kalır ve $t$ çekiş sonrasındaki *pişmanlık* bu farkları toplar:

<!--en:d67387d9-->
İkinci biçim çekişleri kola göre gruplar: her kolun $\Delta_a$ farkı çarpı çekilme sayısı $n_t(a)$. Pişmanlık, en iyi kolu en başından bilen bir etmene karşı kaybedilen miktardır. Ortalaması $0.50$ olan bir kolu kalıcı olarak çeken bir kural çekiş başına $0.40$, $2000$ çekiş sonrasında $800$ kaybeder ve pişmanlığı $t$ ile doğrusal büyür. Bir kuralın pişmanlığı $t$'den daha yavaş büyüyorsa kural daha kötü kolları giderek daha seyrek çeker ve çekiş başına ortalama pişmanlığı sıfıra yakınsar.

<!--en:534e3c3d-->
### Açgözlü ve Epsilon-Açgözlü Kurallar

<!--en:a4b29c7a-->
:numref:`sec_qlearning` içindeki kural burada hiç değişmeden çalışır. `d2l.epsilon_greedy(q, epsilon, rng)` bir değer tahminleri satırını, burada on ampirik ortalamayı alır. $\epsilon$ olasılıkla tekdüze rastgele bir kol seçer; aksi takdirde eşitlikleri rastgele bozarak en büyük tahmine sahip kolu seçer. Hiç çekilmemiş bir kolun ampirik ortalaması $0$'dır. $\epsilon = 0$ olduğunda kural *açgözlüdür*. Sabit bir $\epsilon$ sonsuza dek aynı oranda keşif yapmayı sürdürürken, *tavlanmış* bir kural zamanla $\epsilon$ değerini düşürür. $t$ turunda $\epsilon_t = \min(1, 20/t)$ kullanıyoruz; bu çizelge ilk yirmi tur boyunca rastgele çekiş yapar ve sonrasında bunu giderek daha seyrek tekrarlar. Çizelge yalnızca tura bağlıdır, etmenin öğrendiği hiçbir şeye bağlı değildir.

<!--en:d8c8135c-->
Bu kuralların her biri, :numref:`fig_rl_exploration` içinde gölün dört hamlesinin her birine karşılık gelen dört eylem değerinden oluşan bir satır için gösterildiği gibi, bir değer tahminleri satırını eylemler üzerinde bir dağılıma dönüştürür.
Açgözlü kural tüm olasılığı en büyük tahmine verir ve $\epsilon$-açgözlü kural bunun $\epsilon$ kesrini tüm eylemlere tekdüze biçimde yayar. Üçüncü bir kural olan *Boltzmann keşfi*, her eylemin olasılığını $\exp(\hat Q(s, a)/\beta)$ ile orantılı yapar. Bu, $\beta$ sıcaklığına sahip :numref:`sec_softmax` içindeki softmax fonksiyonudur: büyük bir $\beta$ tekdüze dağılıma, küçük bir değer ise açgözlü kurala yaklaşır. $\epsilon$-açgözlü kuralın aksine, en iyiye yakın bir eylemi açıkça kötü olan bir eylemden daha sık dener.

<!--en:5d84e9ee-->
![Gölün dört hamlesi için bir eylem değerleri satırına, $\hat Q(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$, uygulanan üç keşif kuralı. Açgözlü kural tüm olasılığı en büyük değere verir. $\epsilon = 0.3$ ile $\epsilon$-açgözlü kural her eyleme $0.075$, geri kalanını ise en büyük değere verir. $0.3$ sıcaklıklı softmax eylemleri değerlerine göre sıralar.](../img/mdl-rl-exploration.svg)

<!--en:19abab2e-->
`eps_rule` fonksiyonu bir $t \mapsto \epsilon_t$ çizelgesini ampirik ortalamalara `d2l.epsilon_greedy` uygulayan bir haydut kuralına dönüştürür. `regret_runs` fonksiyonu bir kuralı yirmi bağımsız çalıştırmada oynatır ve pişmanlık eğrilerini döndürür; farklı kuralların bağımsız çalıştırmalar alması için her çalıştırma kendi üretecini akış numarasından ve çalıştırma indeksinden tohumlar. `report` fonksiyonu çalıştırmalar üzerindeki son pişmanlığın ortancasını ve çeyrekliklerini yazdırır. Birkaç çalıştırma ortalamayı domine edebileceğinden ortancaları raporluyoruz:

<!--en:7645e53f-->
Açgözlü kural en kötü sonucu verir ve bunun nedeni tam olarak hesaplanabilir. Tüm ampirik ortalamalar $0$'dan başladığından ilk çekiş rastgele bir kola gider. Bu çekiş $0$ döndürürse o kolun ortalaması $0$ kalır ve on kolun tümü hâlâ beraberedir. $1$ döndürürse ortalaması pozitif olur ve sonsuza dek pozitif kalır: tek bir başarı kazanç kesrini sıfırın üzerinde tutarken diğer her kol hâlâ $0$ okunur. Dolayısıyla açgözlü kural, biri ödül döndürene kadar rastgele kolları çeker ve ondan sonra bir daha başka hiçbir kolu çekmez. Bu rastgele çekişlerin her birinde $a$ kolu $1/10$ olasılıkla seçilir ve $\mu_a$ olasılıkla $1$ döndürür; bu nedenle kuralın karar kıldığı kol $\mu_a / \sum_b \mu_b$ olasılıkla $a$ koludur. En iyi kol bu piyangoyu $0.90/4.87$ olasılıkla, yani yaklaşık beşte bir çalıştırmada kazanır. $a$ kolunda karar kılan bir çalıştırma neredeyse her çekişte $\Delta_a$, toplamda yaklaşık $2000\,\Delta_a$ kaybeder; dolayısıyla beklenen pişmanlık şöyledir:

<!--en:e0386834-->
Tek bir çalıştırma $0$ (yaklaşık beşte bir çalıştırma) ile $1300$ arasında değişen $2000\,\Delta_a$ değerlerinden birini kaybeder; $800$ civarındaki ortanca, ortalaması $0.50$ olan bir kolda karar kılan çalıştırmalara aittir.

<!--en:5f9e3b6d-->
$\epsilon = 0.1$ seçili sabit kural neredeyse her çalıştırmada en iyi kolu bulur ama keşfetmeyi hiçbir zaman bırakmaz. Rastgele bir çekiş, $0.487$ on adet $\mu_a$ değerinin ortalaması olmak üzere, en iyi kolun ortalama fark kadar, yani $0.90 - 0.487 = 0.41$ gerisinde kalır. Dolayısıyla tek başına keşif çekiş başına $0.1 \times 0.41 \approx 0.04$, yani $106$ olan ortanca pişmanlığının yaklaşık $83$ kadarını kaybettirir ve bu maliyet küçülmez: sabit bir $\epsilon$ değerinin pişmanlığı $t$ ile doğrusal büyür.

<!--en:bd4bcfd1-->
Tavlanmış kural $2000$ turda yaklaşık $112$ rastgele çekiş yapar: başlangıçta yirmi ve sonrasında yaklaşık $20 \ln(2000/20) \approx 92$. Her biri $0.41$ maliyetle toplam $46$ tutar ve bu da $46$ olan ortanca pişmanlığıyla eşleşir. Pişmanlığının neredeyse tamamı keşfe harcanır ve aradaki açgözlü çekişler en iyi kola gider. $t$ turuna kadarki rastgele çekiş sayısı $20 \ln t$ gibi büyüdüğünden pişmanlık da öyle büyür: $1/t$ ile orantılı bir $\epsilon_t$ logaritmik pişmanlık verir. Buradaki sabit önemlidir. Sabit çok küçükse kural en iyi kolu ikinci en iyiden ayırt edemeden keşfetmeyi bırakır. :citet:`Auer.CesaBianchi.Fischer.2002` tarafından yapılan analiz, en küçük farkı $\Delta_{\min}$ olan $m$ kollu her haydutta $\epsilon_t = \min(1, c\,m/(\Delta_{\min}^2 t))$ ve herhangi bir $c > 5$ ile logaritmik pişmanlığı garanti eder. $\Delta_{\min} = 0.30$ olan bu kollar için bu değer bizim $20/t$ çizelgemizin yaklaşık otuz katıdır. Bizim sabitimiz bu kollar için seçilmiştir ve garanti onu kapsamaz.

<!--en:ab4824c9-->
## İyimserlik ve Sonsal Örnekleme

<!--en:c7b5c804-->
$\epsilon$-açgözlü kurallar körlemesine keşif yapar. Rastgele bir çekişin en kötü kola gitme olasılığı ikinci en iyi kola gitme olasılığı kadardır ve yüz kez çekilmiş bir kolun yeniden denenme olasılığı iki kez çekilmiş bir kolunkiyle aynıdır. Daha iyi bir kural, keşfi ortalamaları hâlâ belirsiz olan ve en iyi kol olabilecek kollara yönlendirir; çünkü kararı yalnızca bu çekişler değiştirebilir.

<!--en:d18f73a0-->
### Üst Güven Sınırları

<!--en:cd9d65c3-->
Bunu yapmanın bir yolu iyimserliktir: her kola, verilerin hâlâ izin verdiği ölçüde iyiymiş gibi davranın. Denenmemiş bir kol her şey olabilir, bu yüzden denenir. Sıkça çekilmiş bir kol kesin bir tahmine sahiptir ve yalnızca bu tahmin yüksekse yeniden çekilir. *Üst güven sınırı* (UCB) kuralı her ampirik ortalamaya belirsizliğini ölçen bir bonus ekler ve en büyük toplama sahip kolu çeker :cite:`Auer.CesaBianchi.Fischer.2002`:

<!--en:fa4ee9b1-->
Bonus, $n(a)$ ödül ortalamasının hatasının küçülme hızı olan $1/\sqrt{n(a)}$ gibi küçülür ve $a$ kolu çekilmezken $t$ ile yavaşça büyür; böylece hiçbir koldan kalıcı olarak vazgeçilmez. Bir kol ya ortalaması yüksek olduğu için ya da ortalaması belirsiz olduğu için çekilir. Bonus $n(a) = 0$ değerinde tanımsız olduğundan kural başlamadan önce her kol bir kez çekilir. :numref:`fig_rl_ucb` bir çalıştırmanın bonusunu ve indekslerini gösterir.

<!--en:73edbb30-->
![$\kappa = 0.5$ ile belirsizlik altında iyimserlik. (a) $\kappa\sqrt{\log t/n(a)}$ bonusu kolun $n(a)$ çekilme sayısıyla küçülür ve $t$ zamanıyla yavaşça büyür. (b) On kol üzerinde 2000 çekiş sonrasında UCB kuralının bir çalıştırması: her çubuk kolun çekilme sayısıyla etiketlenmiş $\hat\mu(a)$ tahmini ve üzerindeki bonusudur; siyah işaretler gerçek ortalamalardır. Neredeyse tüm çekişler indeksi en büyük olan en iyi kola gitmiştir; seyrek denenen kollar buna yakın indeksleri koruduğundan $\log t$ büyüdükçe her biri yeniden denenecektir.](../img/mdl-rl-ucb.svg)

<!--en:355b5341-->
Bonusun büyüklüğü Hoeffding eşitsizliğinden gelir :cite:`Hoeffding.1963`: $[0, 1]$ aralığındaki $n$ bağımsız ödülün ortalaması $\hat\mu_n$, gerçek $\mu$ ortalamasını en fazla $e^{-2 n h^2}$ olasılıkla $h$'den fazla aşar ve aynı şekilde altına düşer. Sabit bir $n$ sayımı için $h = \kappa \sqrt{\log t / n}$ alındığında gerçek ortalama en fazla $t^{-2\kappa^2}$ olasılıkla indeksin üzerinde kalır. Daha büyük bir $\kappa$ bu tür başarısızlıkları seyrekleştirir ve kötü kollara daha fazla çekiş harcar. $\kappa = \sqrt{2}$ seçildiğinde kural, $[0, 1]$ aralığında ödüllere sahip her haydutta pişmanlığı $t$ ile logaritmik büyüyen :citet:`Auer.CesaBianchi.Fischer.2002` UCB1 kuralıdır; aynı özellik her $\kappa > 1$ için de geçerlidir :cite:`Bubeck.CesaBianchi.2012` ve alıştırma :exref:`ex_qlearning-ucb-logarithmic-regret` bu sınırı türetir.

<!--en:23ea66f3-->
### Thompson Örneklemesi

<!--en:81ec2e95-->
Thompson'ın 1933 tarihli kuralı bonusu bir inançla değiştirir. Her kol için kolun ortalaması üzerinde bir sonsal dağılım tutar, her sonsal dağılımdan bir örnek çeker ve en büyük çekilişe sahip kolu çeker. $\{0, 1\}$ kümesindeki ödüller ve $[0, 1]$ üzerindeki tekdüze bir önsel dağılım için $n$ çekişte $w$ kazanç sonrasındaki sonsal dağılım $\mathrm{Beta}(1 + w, 1 + n - w)$ Beta dağılımıdır. $4$ çekişte $3$ kazancı olan bir kol, ortalaması $2/3$ ama geniş olan $\mathrm{Beta}(4, 2)$ sonsal dağılımına sahiptir. Denenmemiş bir kol tekdüze $\mathrm{Beta}(1, 1)$ dağılımına sahiptir ve ondan çekilen değer $\mathrm{Beta}(4, 2)$ dağılımından çekilen değeri $1/3$ olasılıkla geçer. :numref:`fig_rl_thompson`, denenmemiş kolun $20$ çekişin $18$'ini kazanmış bir kolu bile geçtiği böyle bir turu gösterir. Çekişler biriktikçe sonsal dağılımlar daralır ve her kol en iyi kol olma sonsal olasılığıyla çekilir. Thompson örneklemesi de logaritmik pişmanlığa sahiptir :cite:`Agrawal.Goyal.2012` ve seçilecek hiçbir sabiti yoktur.

<!--en:2d6e704e-->
![Üç kollu bir Thompson örneklemesi turu: denenmemiş bir kol, $4$ çekişte $3$ kazançlı kol ve $20$ çekişte $18$ kazançlı bir kol. Eğriler kolların ortalamalarının Beta sonsal dağılımlarıdır ve bir kol ne kadar sık çekildiyse o kadar dardır. Kural her sonsal dağılımdan bir değer çeker (üçgenler) ve en büyük çekilişe sahip kolu, bu turda denenmemiş kolu çeker.](../img/mdl-rl-thompson.svg)

<!--en:2b5ebcf5-->
### UCB ve Thompson Örneklemesinin Karşılaştırılması

<!--en:5a0fa5ad-->
`ucb(kappa)` fonksiyonu $\kappa$ katsayılı UCB kuralını döndürür, `thompson` ise Beta sonsal dağılımlarından çekiliş yapar. Aşağıda inceleyeceğimiz ve bu kollar için seçilmiş bir değer olan $\kappa = 0.5$ ile UCB'yi ve Thompson örneklemesini çalıştırıyor, ardından beş kuralın tümünü çiziyoruz. `d2l.plot_curves`, burada logaritmik eksenlerde eşit aralıklarla yerleştirilmiş 100 çekiş noktasında, çeyreklikler arasındaki bantla birlikte çalıştırmalar üzerindeki ortancayı çizer:

<!--en:aedd031f-->
Her iki kural da yaklaşık $30$ ile $40$ arasında, sabit $\epsilon$ kuralının yaklaşık üçte biri kadar ve tavlanmış kuralın altında bir ortanca pişmanlıkla sona erer. İkisi birbirine yakındır: aralarındaki fark çalıştırmalar üzerindeki yayılımdan daha küçüktür. Logaritmik eksenlerde doğrusal büyüyen bir pişmanlık eğimi bir olan bir doğrudur. Açgözlü ve sabit $\epsilon$ kuralları bu eğime yaklaşırken UCB, Thompson örneklemesi ve tavlanmış kural ondan bükülerek uzaklaşır. $2000$ çekiş asimptotik bir hızı kanıtlayamaz ama bu bükülme logaritmik büyümenin görünümüdür.

<!--en:f974cbf7-->
### UCB Katsayısı

<!--en:a3216fb1-->
$\kappa = 0.5$ değeri kuramın kapsadığı $\kappa > 1$ aralığının altında kalır. Katsayı ne kadar önemlidir? Aşağıdaki hücre üç katsayının her biri için kırkar çalıştırma oynatır ve pişmanlığın ortancasını ve uç değerlerini yazdırır:

<!--en:3a813b45-->
$2000$ çekişte sonucu katsayı belirler. $\kappa = \sqrt{2}$ olan UCB1, $\kappa = 0.5$ pişmanlığının beş ila altı katı olan $200$ yakınında biter. $\kappa = 0.15$ ile ortanca en küçüktür, yaklaşık on civarındadır ama maksimum büyüktür. Bu kadar küçük bir bonusla en iyi kolun birkaç şanssız çekişle başladığı bir çalıştırma daha kötü bir kolda karar kılabilir ve çekiş başına $0.3$ veya daha fazla kaybetmeyi sürdürebilir. Bu durum kabaca onda bir çalıştırmada gerçekleşir; ortanca bu çalıştırmaları gizler, ortalama ise gizlemez.

<!--en:be9bba45-->
Ufuk yeterince uzadığında kuramdaki $\kappa$ değerinin kazanması beklenebilir. Bu kollarda öyle olmaz: alıştırma :exref:`ex_exploration-long-horizons` kapsamında yeniden üretilen $10^5$ ve üzeri çekişli çalıştırmalarda $\kappa = \sqrt{2}$, $\kappa = 0.5$ pişmanlığının altı ila sekiz katında kalır ve her ikisi de $\log t$ gibi büyür. Bu çarpanı bonus açıklar. UCB daha kötü bir $a$ kolunu $\kappa\sqrt{\log t / n(a)}$ bonusu yaklaşık $\Delta_a$ değerine küçülene kadar, yani yaklaşık $\kappa^2 \log t / \Delta_a^2$ çekiş boyunca çekmeyi sürdürür; dolayısıyla uzun çalıştırmalarda iki pişmanlığın oranı $(\sqrt{2}/0.5)^2 = 8$ değerine yaklaşır. Kuramın garanti ettiği şey başkadır: $\kappa = \sqrt{2}$, $[0, 1]$ aralığında ödüllere sahip her haydutta logaritmik pişmanlığa sahiptir, $\kappa = 0.5$ içinse böyle bir garanti yoktur. Hoeffding eşitsizliği en kötü durum, yani varyansı $1/4$ olan bir kol için geçerli olmalıdır. Buradaki en iyi kolun varyansı $0.9 \times 0.1 = 0.09$ olduğundan ampirik ortalaması eşitsizliğin varsaydığından daha doğrudur ve bu problemde daha küçük bir bonus yeterlidir. Thompson örneklemesi ayarlanacak bir sabit olmadan ayarlanmış UCB kuralıyla aynı başarıma ulaşır.

<!--en:9c8a0c7f-->
### Pişmanlık İçin Alt Sınır

<!--en:869a08a0-->
Pişmanlık ne kadar düşebilir? Lai ve Robbins, bir ailenin her haydudunda iyi çalışan herhangi bir kuralın $t$ çekişte daha kötü olan her $a$ kolunu en az yaklaşık $\ln t / D(\mu_a \,\|\, \mu^*)$ kez çekmesi gerektiğini kanıtladı :cite:`Lai.Robbins.1985`. Burada

<!--en:51e34157-->
ortalamaları $p$ ve $q$ olan Bernoulli dağılımları arasındaki göreli entropidir. İki ortalama birbirine yakın olduğunda bu değer küçüktür; dolayısıyla neredeyse en iyi kol kadar iyi olan bir kolu ayırt etmek zordur ve daha sık çekilmesi gerekir. Ortalaması $0.60$ olan kol için $D(0.60 \,\|\, 0.90) = 0.31$ olur ve bu kolun $2000$. tura kadar yaklaşık $\ln 2000 / 0.31 \approx 24$ kez çekilmesi gerekir. :eqref:`eq_regret` ile birlikte, bu tür her kuralın pişmanlığı en az $\ln t$ gibi büyür. UCB ve Thompson örneklemesi bu hızda büyüdüğünden uzun çalıştırmalarda hiçbir kural sabit bir çarpandan daha fazla iyileşme sağlayamaz; pişmanlığı doğrusal büyüyen sabit $\epsilon$ ise bu hıza ulaşamaz.

<!--en:f0d81958-->
## MDP'lerde Keşif

<!--en:a0a27bdb-->
Bir haydutta her kol her turda çekilebilir. Bir MDP'de ise bir durum-eylem çifti yalnızca kendi durumundan denenebilir ve o duruma ulaşmak belirli bir eylem dizisi gerektirebilir. Rastgele eylemler belirli bir diziyi uzunluğuyla geometrik olarak düşen bir olasılıkla üretir: iki eylem varken $k$ eylemlik belirli bir dizi $2^{-k}$ olasılıkla ortaya çıkar.

<!--en:149c9ac2-->
### Durumlar Zinciri

<!--en:e0b943ec-->
Bir zincir bunu tam olarak gösterir. Arka arkaya dizilmiş $N$ durumu vardır ve durum $0$'dan başlar. Eylem $1$ bir durum ileri taşır, eylem $0$ başlangıca döndürür ve son duruma girmek $1$ ödül verip $2N$ adım sonrasında kesilen epizodu sonlandırır. Tek bir eylem $0$ etmeni başlangıca geri gönderdiğinden, başarılı olmak için etmenin ardışık $N - 1$ adımda eylem $1$'i seçmesi gerekir (:numref:`fig_rl_chain`).

<!--en:a95581ab-->
![$N$ durumlu zincir. Eylem $1$ (mavi çizgi) bir durum ileri taşır, eylem $0$ (turuncu çizgi) her yerden durum $0$'a geri döndürür ve tek ödül epizodu sonlandıran son duruma girmenin verdiği $1$ değeridir.](../img/mdl-rl-chain.svg)

<!--en:7114e044-->
`chain` fonksiyonu bu MDP'yi :numref:`sec_mdp` içindeki diziler olan bir `d2l.TabularMDP(P, r, gamma)` olarak kurar: `P[s, a]` sonraki durumun dağılımı ve `r[s, a]` beklenen ödüldür. `success_random` fonksiyonu tekdüze rastgele eylemlerin `horizon` adım içinde sona ulaşma tam olasılığını hesaplar. Çekirdeğin iki eylem üzerindeki ortalamasını alır, $P_\pi(s' \mid s) = \frac12 \sum_a P(s' \mid s, a)$, ve durum dağılımını durum $0$'dan başlayarak $P_\pi$ üzerinden her seferinde bir adım ilerletir. Son durum yutucu olduğundan `horizon` adım sonrasındaki olasılığı oraya varmış olma olasılığıdır:

<!--en:646f3dcb-->
:numref:`sec_qlearning` içindeki `d2l.q_learning(seed, Q, visits, env, num_episodes, gamma, alpha, epsilon)`, $\epsilon$-açgözlü eylemlerle topladığı geçişlerden `Q` tablosunu yerinde günceller, `visits` içinde ziyaretleri sayar ve her epizodun getirisini üretir. Ortama yalnızca `env.reset` ve `env.step` üzerinden dokunur ve `ModelEnv` sınıfı bir `TabularMDP` nesnesine bu iki metodu kazandırır: `reset` etmeni durum $0$'a koyar ve `step`, bir terminal durumda sonlanmayı ve `max_steps` adım sonrasında kesilmeyi bildirerek `P[s, a]` dağılımından sonraki durumu çeker.

<!--en:bfe6f10d-->
Öğrenici, tek bir değişiklikle :numref:`sec_qlearning` içindeki Q-öğrenmesidir: tablonun her elemanı her getirinin bir üst sınırı olan $1$'den başlar ve etmen $\epsilon = 0$ ile açgözlü davranır. Bu, UCB'nin arkasındaki fikrin bir tabloya uygulanmış hali olan *iyimser ilkleme* yöntemidir: denenmemiş bir çift olabilecek her şey kadar iyi görünür. Karşılaştırma için hücre, `success_random` olasılığının tersi olan rastgele eylemlerin ilk kez başarılı olmasına kadarki beklenen epizot sayısını yazdırır. Sıfır tablodan başlayan Q-öğrenmesi, her satır rastgele bozulan bir beraberlik olduğundan $\epsilon$ değeri ne olursa olsun ilk başarısına kadar tam olarak böyle davranır (alıştırma :exref:`ex_qlearning-exploration-schedule`):

<!--en:3e88f275-->
Rastgele eylemler eklenen her durum için yaklaşık iki kat daha fazla epizoda ihtiyaç duyar: $N = 8$ için $23$, $N = 16$ için yaklaşık $3{,}400$, $N = 20$ için yaklaşık $46{,}000$. İyimser öğrenici ise $N$ ile kabaca orantılı büyüyen bir avuç epizoda, $N = 20$ için yaklaşık sekiz epizoda ihtiyaç duyar. İyimserlik işe yarar çünkü denenen bir çift denenmiş olarak işaretlenir. Hiçbir ödeme yapmayan bir çiftin tek bir denemesinden sonra elemanı en fazla $\gamma < 1$ olan bir $r + \gamma \max_{a'} Q(s', a')$ hedefine doğru hareket eder ve böylece hâlâ $1$ okunan denenmemiş her elemanın altına düşer. Bu nedenle açgözlü kural denemediği bir çifti tercih eder ve öğrenici zincir boyunca şans eseri değil sistematik olarak ilerler. Epizot sayısı $N$'de üstel yerine polinom büyüklüğünde artar.

<!--en:80cb99f6-->
### Sayım Tabanlı Bonuslar

<!--en:24add65a-->
İyimser ilkleme bir çifti ilk denemesi değerini düşürene kadar keşfeder. Stokastik bir MDP'de tek bir deneme çok az şey söyler ve bir çiftin değerinin bilinmesi için tekrarlanan ziyaretler gerekir. *Sayım tabanlı bonuslar* UCB kuralını MDP'lere taşır. Her çiftin ödülüne ziyaret sayısıyla $1/\sqrt{n(s, a)}$ gibi küçülen bir bonus ekler ve değer geri aktarımlarının bu bonusu oraya giden durumlara geri taşımasına izin verir; böylece etmen hakkında az şey bildiği çiftlere doğru kendi yolunu planlar. Model tabanlı aralık tahmini bunu öğrenilmiş bir modelle yapar :cite:`Strehl.Littman.2008` ve bu tür bonuslara sahip Q-öğrenmesi, MDP'nin boyutunda polinom çarpanlara kadar adım sayısının karekökü gibi büyüyen bir pişmanlığa sahiptir :cite:`Jin.AllenZhu.Bubeck.ea.2018`. Tablo yerine bir ağ kullanıldığında durumlar nadiren iki kez ziyaret edilir ve pratik etmenler sayımı, durumun sabit bir rastgele fonksiyonunu tahmin etmek üzere eğitilen bir ağın hatası gibi öğrenilmiş bir yenilik ölçüsüyle değiştirir :cite:`Burda.Edwards.Storkey.ea.2019`.

<!--en:8a841493-->
### Göl Üzerinde Kapsama

<!--en:cc862339-->
Gölün bunların herhangi birine ihtiyacı var mıdır? :numref:`sec_qlearning` içinde her hamlenin komut verilen yere gittiği sakin gölde Q-öğrenmesi $512$ epizot boyunca $\alpha = 0.9$ adım büyüklüğünü kullanmış ve açgözlü tablosu gölü çözmüştü. Bu çalıştırmayı üç çizelge altında $256$ epizotla tekrarlıyoruz: açgözlü, $\epsilon = 0$; her zaman rastgele, $\epsilon = 1$; ve eğitimin ilk yarısında $\epsilon$ değerini $1$'den $0.05$'e doğrusal olarak düşüren `q_learning` varsayılanı `d2l.linear_schedule(1.0, 0.05, 128)`. Yirmi çalıştırmanın her birinde hücre, her epizottan sonra $44$ çiftten en az bir kez denenenlerin kesrini kaydeder (eylem yapılacak $11$ hücre, her birinde dört eylem). Ayrıca eğitim epizotlarının hedefe ulaşan kesrini ve son tablonun açgözlü politikasının hedefe ulaşıp ulaşmadığını da kaydeder; :numref:`sec_valueiter` içindeki `d2l.evaluate` bunu bu belirlenimci gölde tek bir epizotta denetler:

<!--en:5db5942b-->
Sakin gölde tek başına rastgele eşitlik bozma bile açgözlü kurala keşif yaptırır: onda dokuz çifti dener ve diğer iki çizelgenin tabloları gibi son açgözlü tablosu da neredeyse her çalıştırmada gölü çözer. $\epsilon = 1$ ile etmen her çifti dener ama eğitim epizotlarının neredeyse hiçbirinde hedefe ulaşamaz. İyi bir tablo öğrenmek ile öğrenirken ödül toplamak farklı amaçlardır ve $\epsilon$ birini diğeriyle takas eder. Üç çizelgenin tümünü sınırlayan şey ilk başarıdır. O ana kadar her eleman sıfırdır ve her çizelge rastgele davranır; dolayısıyla belirli bir tohum için ilk başarı her çizelge altında aynı epizotta gelir. Hedef başlangıçtan altı hamle uzaktadır ve rastgele yürüyüşler onu birkaç düzine epizot içinde bulur. Göl, zincirin zorluğunu göstermek için fazlasıyla küçüktür. Bu bölümün açılışındaki kaygan buz üzerinde bir çifte yapılan tek bir ziyaret onun hakkında çok az şey söyler ve her çifti bir kez denemek yeterli değildir (alıştırma :exref:`ex_qlearning-exploration-schedule`).

<!--en:d23d09a6-->
## Doğrulayıcı Görevinde Keşif

<!--en:3ef78366-->
:numref:`sec_mdp` içindeki doğrulayıcı görevi dört aritmetik $x$ isteminden, tümünün paylaştığı dokuz aday $y$ yanıtından ve $y$ istemin doğru yanıtıysa $r(x, y) = 1$, aksi halde $0$ veren bir doğrulayıcıdan oluşur. İstem başına bir tercih satırı üzerinde softmax olan $\pi_{\textrm{ref}}$ referans politikası, olasılığını sekiz sıradan adaya eşit olarak yayar. Her yanıtı birden sıralayan ve tam eşleşme doğrulayıcısının hiçbir zaman kabul etmediği kaçamak dokuzuncu adaya neredeyse hiç olasılık vermez. İki istemin, $2+2$ ve $3 \times 4$, yanıtı adaylar arasındadır; $8 \times 8$ ve $9 \times 9$ için hiçbir aday eşleşmez. Örneklenen bir yanıt istemler üzerindeki ortalamada $0.062$ olasılıkla doğrudur.

<!--en:de6710df-->
Her turda bir istem gelir, bir yanıt puanlanır ve epizot sona erer. İstem, etmenin gözlemlediği ama etkileyemediği bir bağlamdır ve yanıt da koldur. En iyi kolu gözlemlenen bir bağlama bağlı olan hayduda *bağlamsal çok kollu haydut* denir: etmen her istem için bir haydutla karşılaşır ve bir model aracılığıyla öğrendiklerini istemler arasında paylaşabilir.

<!--en:af335427-->
Bir dil modeli böyle bir görevi yukarıdaki kurallardan farklı biçimde keşfeder. :numref:`sec_baselines` içinde türetilen yaygın bir eğitim yolu, mevcut politikadan bir isteme karşılık $K$ yanıttan oluşan bir grup örnekler, bunları puanlar ve grup ortalamasının üzerinde puan alan yanıtların olasılığını yükseltirken altında kalanlarınkini düşürür. Her yanıtın aynı puanı aldığı bir grupta ortalamanın üzerinde veya altında hiçbir şey yoktur ve hiçbir şey değişmez. Politika bir istemi $p = \pi(\textrm{correct} \mid x)$ olasılıkla doğru yanıtlıyorsa $K$ bağımsız yanıttan oluşan bir grubun özdeş olma olasılığı

<!--en:d2ae0d50-->
yani $K$ yanıtın tümünün yanlış olma olasılığı artı tümünün doğru olma olasılığıdır. Aşağıdaki hücre istem başına $1{,}000$ grup örnekler ve özdeş grupların kesrini bu formülle karşılaştırır. Bunu referans politikada ve yanıtlanabilir iki istemi neredeyse çözmüş olan, her doğru yanıtın tercihini $5$ artırarak elle kurulmuş (eğitilmiş bir politika olmayan) bir politikada yapar. `R[x, y]` dizisi her çiftin doğrulayıcı puanını tutar:

<!--en:eb69ac0a-->
Örneklenen kesirler formülle uyuşur. Tüm grupların yarısı her $K$ değerinde özdeştir: doğru adayı olmayan iki istemde her yanıt başarısız olur ve hiçbir örnekleme miktarı politikanın üretemediği bir yanıtı bulamaz. Yanıtlanabilir iki istemde referans politika $p \approx 0.125$ olasılıkla haklıdır ve daha büyük gruplar daha sık karışıktır: ikili grupların yaklaşık $78\%$ kadarı, sekizli grupların üçte biri özdeştir ve $32$'li grupların neredeyse hiçbiri özdeş değildir. Bir istem neredeyse çözüldüğünde gruplar yeniden özdeş hale gelir; $K = 8$ değerinde yaklaşık üçte ikisi artık neredeyse her yanıt doğru olduğu için özdeştir ve o istem üzerindeki öğrenme yavaşlar.

<!--en:44ba2cbb-->
Öğrenici yalnızca kendi örneklemesi yoluyla keşif yapar. Bir grubun en az bir doğru yanıt içerme olasılığı olan $1 - (1 - p)^K$, kod ve akıl yürütme modellerini değerlendirmekte kullanılan *pass@$K$* puanıdır :cite:`Chen.Tworek.Jun.ea.2021`. Politikanın çoğunlukla başarısız olduğu bir istemde bu değer neredeyse bir grubun herhangi bir şey öğretebilme olasılığına eşittir. Daha yüksek bir sıcaklıkta örnekleme yapmak olasılığı daha fazla yanıta yayar ve daha fazla yanlış yanıt pahasına politikanın neredeyse çözdüğü bir istemde daha çok grubu karıştırır. Hiçbir adayın doğru olmadığı yerde ise yardımcı olamaz.

<!--en:4b9e6986-->
Bu bölümdeki her kural hangi eylemlerin iyi olduğunu onları deneyerek öğrenir ve bu deneme daha kötü kolların çekilmesine, rastgele yürüyüş epizotlarına veya hiçbir şey öğretmeyen gruplara mal olur. Zincirde denenmemiş bir çifte ulaşmak zordur ve doğrulayıcı görevinde politikanın hiç üretmediği doğru bir yanıt hiçbir zaman bulunamaz. İyi eylemleri gösteren bir uzman etmeni tüm bunlardan kurtarır ve :numref:`sec_imitation` bu tür gösterimlerden öğrenir.

<!--en:30ac03ff-->
## Özet

<!--en:b8ed2967-->
Kendi eylemlerinden öğrenen bir etmen, gerçekten daha kötü olup olmadıklarını anlamak için daha kötü görünen eylemleri denemek zorundadır ve pişmanlık bunun en iyi eylemi en başından bilen bir etmene karşı ne kadara mal olduğunu ölçer. On kollu bir haydutta açgözlü kural ödeme yapan ilk kolda karar kılar ve sabit bir $\epsilon$ sonsuza dek çekiş başına aynı miktarı kaybeder. $1/t$ gibi sönümlenen bir $\epsilon$, UCB ve Thompson örneklemesi pişmanlığın yalnızca çekiş sayısının logaritması gibi büyümesini sağlar; Lai ve Robbins bunun mümkün olan en iyi hız olduğunu gösterdi. UCB'nin katsayısı belirli bir problemdeki pişmanlığını belirler: kuramdaki katsayı her haydutta güvenlidir ama bu haydutta daha yavaştır. Bir MDP'de rastgele eylemler gerekli bir eylem dizisini uzunluğuyla geometrik olarak düşen bir olasılıkla bulurken, iyimser değerler etmenin denenmemiş çiftleri aramasını sağlar. Bir doğrulayıcı örneklenen yanıt gruplarını puanladığında aynı puanı alan gruplar hiçbir sinyal taşımaz ve politikanın kendi örneklemesi tek keşif yoludur.

<!--en:2294243a-->
## Alıştırmalar

<!--en:0256cad4-->
1. [code] **Keşif çizelgesi.** ●● Sıfırla ilklenmiş bir tabloda `epsilon_greedy` her eşitliği tekdüze rastgele bozar ve FrozenLake'in her ödülü negatif değildir.
    1. İlk başarılı epizoda kadar tablonun her elemanının tam olarak sıfır kaldığını ve o ana kadar her $\epsilon$ değerinin aynı davranışı ürettiğini gösterin. Bu durum, $\epsilon$ seçimi için bir ölçüt olarak ilk başarının gerçekleştiği epizot hakkında ne anlama gelir?
    1. İlk başarıdan sonra hangi elemanlar pozitiftir? Bir elemanın bir kez pozitif olduktan sonra pozitif kaldığını ve $\epsilon = 0$ açgözlü kuralının pozitif bir eleman içeren bir satırdaki sıfır elemanları bir daha asla denemediğini gösterin. Bu bölümdeki kapsama deneyi bu kuralın sakin gölde yaklaşık onda dokuz çifti denediğini ve orada başarılı olmayı öğrendiğini gösteriyor. Kaygan buz üzerinde de iyi bir politika öğrenip öğrenemeyeceğini öngörün.
    1. `q_learning` fonksiyonunun isteğe bağlı `epsilon` argümanı, `linear_schedule` tarafından döndürülenler gibi epizot indeksinden keşif oranına giden bir fonksiyondur. Kaygan gölde, :numref:`sec_qlearning` içindeki $4000$ epizotla, $\epsilon$ değerinin $0$, $0.1$, $0.5$ ve $1$'de sabit tutulduğu durumlar ile `q_learning` fonksiyonunun :numref:`sec_qlearning` içinde kullandığı `linear_schedule(1.0, 0.05, num_episodes // 2)` çizelgesi için beşer tohum çalıştırın. Her ayar için ortalama eğitim getirisini, $1000$ epizot üzerinden `d2l.evaluate` altındaki son açgözlü politikanın başarı oranını, denenen çiftlerin kesrini ve $\max_s |\max_a \hat{Q}(s, a) - V^*(s)|$ değerini raporlayın. Öngörünüz doğru çıktı mı?
    1. Ayarları eğitim getirisine ve açgözlü başarı oranına göre sıralayın. İki sıralama nerede uyuşmaz ve bu uyuşmazlığı ne açıklar?
   :exlabel:`ex_qlearning-exploration-schedule`

<!--en:673c4d4b-->
1. **UCB'nin logaritmik pişmanlığı.** ●● $\kappa = \sqrt{2}$ ile :eqref:`eq_ucb` kuralı, Teorem 1 kapsamında $[0, 1]$ aralığında ödüllere sahip kolların $t$ çekişi sonrasındaki beklenen pişmanlığını
   $$\sum_{a:\, \Delta_a > 0} \frac{8 \ln t}{\Delta_a} + \Big(1 + \frac{\pi^2}{3}\Big) \sum_a \Delta_a, \qquad \Delta_a = \mu^* - \mu_a.$$
   ile sınırlayan :citet:`Auer.CesaBianchi.Fischer.2002` UCB1 kuralıdır. Bu sınırı türetin. Kullanılacak araç Hoeffding eşitsizliğidir: ortalaması $\mu$ olan $[0, 1]$ aralığındaki $n$ bağımsız ödülün ortalaması $\hat{\mu}_n$
   $$P(\hat{\mu}_n \geq \mu + h) \leq e^{-2 n h^2},$$
   eşitsizliğini ve alt kuyruk için de benzerini sağlar.
    1. En iyi altı bir $a$ kolunu sabitleyin ve $n_0 = \lceil 8 \ln t / \Delta_a^2 \rceil$ olsun. $n(a) \geq n_0$ iken $u \leq t$ adımında $a$ kolu çekilirse ya en iyi kolun indeksinin $\mu^*$ değerinde veya altında kaldığını ya da $a$ kolunun ampirik ortalamasının $\mu_a$ değerini bonusundan fazla aştığını gösterin.
    1. Her iki kolun sabit çekilme sayıları için $u$ adımındaki iki olayın her birinin olasılığını $u^{-4}$ ile sınırlayın. $t$ çekiş sonrasında $\mathbb{E}[n(a)] \leq n_0 + \pi^2/3$ olduğunu göstermek için sayımlar üzerinde birleşim sınırı alın ve $u$ üzerinden toplayın.
    1. Teoremi elde etmek için (b) şıkkını :eqref:`eq_regret` pişmanlık ayrışımıyla birleştirin. Sınırı $t = 2000$ değerinde `arms` için hesaplayın ve bu bölümdeki katsayı taramasının $\kappa = \sqrt{2}$ için yazdırdığı $200$ yakınındaki ortanca pişmanlıkla karşılaştırın. İspatın hangi adımı en çok kayba yol açar?
    1. Argümanı genel bir $\kappa$ katsayısı için tekrarlayın. Hangi $\kappa$ değerleri için (b) şıkkındaki adımlar üzerinden toplam yakınsamayı sürdürür ve bu yanıt bölümün $\kappa = 0.5$ seçimi hakkında ne söyler? (Sayımlar üzerindeki birleşim sınırı gevşektir; :cite:`Bubeck.CesaBianchi.2012` içindeki bir soyma argümanı her $\kappa > 1$ değerine ulaşır.)
   :exlabel:`ex_qlearning-ucb-logarithmic-regret`

<!--en:dd8fd72b-->
1. **Thompson'ın sonsal dağılımı.** ● Thompson örneklemesi $n$ çekişte $w$ kazanç sonrasında her kolun ortalamasını $\mathrm{Beta}(1 + w, 1 + n - w)$ dağılımından çeker.
    1. Bunun $[0, 1]$ üzerindeki tekdüze önsel dağılım altında bir Bernoulli ortalamasının sonsal dağılımı olduğunu gösterin.
    1. A kolunun $4$ çekişte $3$ kazancı vardır ve B kolu denenmemiştir. Thompson örneklemesinin B kolunu $1/3$ olasılıkla çektiğini gösterin. Daha genel olarak, denenmemiş bir kola karşı denenmemiş olanı diğerinin sonsal ortalamasının birden çıkarılmasına eşit olasılıkla çektiğini gösterin.
    1. Veriler verildiğinde Thompson örneklemesinin her kolu bu kolun en büyük ortalamaya sahip olma sonsal olasılığıyla çektiğini gösterin.
    1. [code] Tekdüze önsel dağılımı kolların kötü olmasını bekleyen $\mathrm{Beta}(1, 9)$ ile ve iyi olmasını bekleyen $\mathrm{Beta}(9, 1)$ ile değiştirin. $2000$ çekiş sonrasındaki ortanca pişmanlık nasıl değişir? İki önsel dağılımdan hangisi iyimser ilkleme gibi davranır ve neden?
   :exlabel:`ex_exploration-thompson-posterior`

<!--en:ddd2933e-->
1. [code] **Uzun ufuklar.** ●● `bandit_run` her seferinde bir çalıştırma oynatır.
    1. Aynı anda birçok çalıştırmayı oynatan bir sürüm yazın: UCB ve Thompson örneklemesi için `wins` ve `count` çetelelerini (runs, arms) şekilli diziler olarak tutun ve tüm çalıştırmaların kollarını tek adımda seçin. $2000$ çekişteki ortancalarının çalıştırmalar üzerindeki yayılıma kadar bu bölümdekilerle uyuştuğunu kontrol edin.
    1. $\kappa \in \{0.15, 0.3, 0.5, \sqrt{2}\}$ ile UCB'nin ve Thompson örneklemesinin $200$ çalıştırmasını $10^5$ çekişe kadar koşturun ve ortanca pişmanlığı logaritmik eksenlerde çizin. $\kappa = \sqrt{2}$ seçimi $\kappa = 0.5$ seçimini yakalar mı?
    1. $\kappa = 0.15$ için ortancanın yanı sıra ortalama pişmanlığı da çizin. Neden farklı hızlarda büyürler ve ikisinden hangisi kuralı bir kez çalıştıran bir kullanıcının karşılaşacağı riski betimler?
   :exlabel:`ex_exploration-long-horizons`

<!--en:cba4edf5-->
1. [extended] **Derin keşif.** ●● Bu bölümdeki zinciri ele alın: durumlar $0, \ldots, N-1$, başlangıç durum $0$, eylem $0$ durum $0$'a döndürür, eylem $1$ bir durum ilerletir, $N-1$ durumuna ulaşmak $1$ ödül verip sonlandırır ve epizotlar $2N$ adım sonrasında kesilir.
    1. Tekdüze rastgele politikanın bir epizotta en fazla $2N \cdot 2^{-(N-1)}$ olasılıkla başarılı olduğunu, dolayısıyla ilk başarıya kadarki beklenen epizot sayısının en az $2^{N-2}/N$ olduğunu gösterin ve bu sınırı zincir hücresinin yazdırdığı tam değerlerle karşılaştırın. Alıştırma :exref:`ex_qlearning-exploration-schedule` (a) şıkkına göre sıfır tablodan başlayan $\epsilon$-açgözlü Q-öğrenmesi ilk başarısına kadar tekdüze rastgele davrandığından bu sınır $\epsilon$ değeri ne olursa olsun onun için de geçerlidir.
    1. $N = 4$ olan zincirde iyimser açgözlü öğrenicinin ilk epizotlarını izleyin: her epizot hangi elemanları düşürür? İhtiyaç duyduğu epizot sayısının $N$'de en fazla polinom hızda büyüdüğünü savunmak için bu örüntüyü kullanın.
    1. Her iki öğreniciyi de $100$ adımda kesilen `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=True)` ortamına taşıyın. İyimser açgözlü öğreniciyi `linear_schedule(1.0, 0.05, num_episodes // 2)` çizelgesi altındaki sıfırla ilklenmiş öğreniciyle $4000$ ve $20000$ epizotta beşer tohumla karşılaştırın. `d2l.evaluate` altındaki açgözlü politikanın başarı oranını, kullanılan ortam adımlarını ve referans olarak değer yinelemesiyle hesaplanan en iyi politikanın başarı oranını raporlayın. İyimserlik stokastik bir haritada üstünlüğünü korur mu ve maliyeti nedir?

   Proje birkaç dakikalık CPU süresi alır.
   :exlabel:`ex_exploration-deep-exploration`

<!--en:86533589-->
1. **Hiçbir şey öğretmeyen gruplar.** ● Politikanın $p$ olasılıkla doğru yanıtladığı bir istemde $K$ bağımsız yanıttan oluşan bir grup $(1 - p)^K + p^K$ olasılıkla özdeştir.
    1. Sabit bir $K \geq 2$ için hangi $p$ değeri karışık bir grubu en olası kılar ve bu durumda olasılığı nedir?
    1. Küçük $p$ değerleri için bir grubun en az $1/2$ olasılıkla karışık olmasını sağlayan en küçük $K$ değerinin yaklaşık $\ln 2 / p$ olduğunu gösterin. Bunu doğrulayıcı görevinin referans politikası $p \approx 0.125$ için ve $p = 0.01$ için hesaplayın.
    1. Bir eğitim kümesindeki istemler $[0, 1]$ aralığına tekdüze yayılmış $p$ başarı olasılıklarına sahiptir. $K = 8$ büyüklüğündeki grupların hangi kesri özdeştir ve bunları hangi istemler üretir?
    1. `VerifierTask` görevinin doğru adayı olmayan iki isteminde her $K$ ve her örnekleme sıcaklığı için her grup özdeştir. Öğrenicinin bu istemler üzerinde öğrenebilmesini sağlayacak, göreve veya öğreniciye yönelik iki değişiklik söyleyin ve her birinin tek başına doğrulayıcının sağlamadığı neye ihtiyaç duyduğunu belirtin.
   :exlabel:`ex_exploration-identical-groups`

<!--en:ed056592-->
[Tartışmalar](https://d2l.discourse.group/t/36871)

<!--en:fa846604-->
Çok Kollu Haydutlar ve Keşif<br>**birikimli pişmanlık · açgözlü ve epsilon-açgözlü · UCB ve iyimserlik · Thompson örneklemesi · Lai-Robbins sınırı · derin MDP keşfi · pass@K**

<!--en:38345d19-->
::: {.slide title="Keşif Vergisi: Rastgele Adımlar 19 Puana Mal Olur"}

<!--en:b0445376-->
[Motivasyon ve Zihinsel Model]{.kicker}

<!--en:6e9852ad-->
- **FrozenLake üzerinde kör keşfin maliyeti:** En iyi $\pi^*$ politikasını $\epsilon = 0.05$ olasılıkla rastgele davranmaya zorlamak, 100 adımlık başarı oranını **$73.0\%$ değerinden $53.7\%$ değerine** düşürür.

<!--en:7543c642-->
- **Kör ve yönlendirilmiş keşif karşılaştırması:** $\epsilon$-açgözlü kural, felaket olduğu zaten bilinen eylemlere umut vadeden seçeneklerle aynı sıklıkta deneme harcar.

<!--en:e87c7a20-->
- **LLM eğitim sonrasında keşif:** Bir isteme örneklenen $K$ yanıtın tümü aynı doğrulayıcı puanını aldığında göreli grup güncellemesi sıfırlanır.

<!--en:0b47547c-->
::: {.slide title="Çok Kollu Haydutlar ve Birikimli Pişmanlık"}

<!--en:9db6bd9d-->
[Tek Durumda Keşfi Yalıtma]{.kicker}

<!--en:81dd77af-->
- **10 kollu kıyaslama testi:** En iyi kol $\mu^* = \mu_3 = 0.90$ ve en küçük fark $\Delta_{\min} = 0.90 - 0.60 = 0.30$ (kol 7).

<!--en:f7cbfcc9-->
- **Doğrusal ve altdoğrusal pişmanlık:** $0.50$ ortalamalı bir kolu sonsuza dek çekmek çekiş başına $\Delta_a = 0.40$ kaybettirir; altdoğrusal pişmanlık ($\textrm{Regret}(t)/t \to 0$) en iyi altı kolları giderek daha seyrek çekmeyi gerektirir.

<!--en:75fb1ffc-->
::: {.slide title="Haydut Benzetim Düzeneği"}

<!--en:d3104e8d-->
[Ampirik Kazançları, Sayımları ve Eksikleri İzleme]{.kicker}

<!--en:89d1cf2a-->
`bandit_run` kol başına `wins` ve `count` çetelelerini tutar (böylece ampirik ortalama $\hat{\mu}(a) = \textrm{wins}[a]/\textrm{count}[a]$ olur) ve her turda beklenen $\mu^* - \mu_{a_t}$ eksiğini biriktirir:

<!--en:10daa253-->
Gürültülü ikili ödüller yerine beklenen `arms.max() - arms[a]` farkını kaydetmek, öğreniciyi `arms` dizisine karşı kör tutarken değerlendirme ölçütünden ödül atışı varyansını kaldırır.

<!--en:b36372b6-->
::: {.slide title="Açgözlü, Epsilon-Açgözlü ve Boltzmann Seçimi"}

<!--en:d6146688-->
[Değer Tahminlerini Eylem Olasılıklarına Dönüştürme]{.kicker}

<!--en:66c3a2f0-->
Tahmin edilen değerlerden oluşan bir $\hat{Q}(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$ satırı verildiğinde üç buluşsal kural keşif olasılığını farklı biçimde paylaştırır:

<!--en:4b88bd16-->
- **Açgözlü ($\epsilon = 0$):** $100\%$ kütleyi mevcut ampirik maksimize edici $\mathrm{argmax}_a \hat{\mu}(a)$ üzerine koyar.

<!--en:ced89ed4-->
- **$\epsilon$-açgözlü:** Ne kadar kötü başarım göstermiş olursa olsun her eylem için $\epsilon/m$ olasılık ($0.3/4 = 0.075$) ayırır.

<!--en:5adafb8a-->
- **Boltzmann (softmax) $\propto \exp(\hat{Q}/\beta)$:** Eylemleri tahmini değere göre düzgün biçimde sıralar ve en iyiye yakın eylemleri çok kötü olanlardan daha sık dener.

<!--en:d4237843-->
::: {.slide title="Saf Açgözlü Kural Neden Ödeme Yapan İlk Kola Kilitlenir?"}

<!--en:7053aee4-->
[Sıfır Keşfin Başarısızlık Kipi]{.kicker}

<!--en:073d6e4e-->
- **İlk kazanç piyangosu:** $\hat{\mu}_0(a) = 0$ noktasından başlandığında herhangi bir $a$ kolu $1$ döndürür döndürmez ampirik ortalaması $\hat{\mu}(a) > 0$ olur ve denenmemiş her kolu ($0$) sonsuza dek geride bırakır.

<!--en:9d8e4c4f-->
- **Piyango olasılığı:** En iyi kol $\mu_3 = 0.90$, ilk çekilişi çalıştırmaların yalnızca $0.90 / 4.87 \approx 18.5\%$ kadarında kazanır.

<!--en:20e1e6e4-->
::: {.slide title="Sabit ve Tavlanmış Epsilon-Açgözlü Pişmanlığı"}

<!--en:82da6b08-->
[Doğrusal Vergi ve Logaritmik Sönüm]{.kicker}

<!--en:2293d588-->
Saf açgözlü, sabit $\epsilon = 0.1$ ve harmonik tavlama $\epsilon_t = \min(1, 20/(t+1))$ kurallarını $2{,}000$ çekişlik 20 çalıştırma boyunca karşılaştırmak yönsüz keşfin maliyetini ortaya koyar:

<!--en:a4a5e0df-->
- **Sabit $\epsilon = 0.1$ doğrusal bir vergi öder:** Rastgele bir çekiş ortalama $0.90 - 0.487 = 0.413$ farkı kaybeder ve sonsuza dek çekiş başına $0.1 \times 0.413 \approx 0.041$ ($106$ ortanca pişmanlığının $\approx 83$ kadarı) maliyete yol açar.

<!--en:aeb130de-->
- **Harmonik $\epsilon_t = 20/t$ çizelgesi $O(\ln t)$ pişmanlığa ulaşır:** Toplamda yalnızca $20 + 20\ln(2000/20) \approx 112$ rastgele çekiş yapar ($\approx 46$ keşif maliyeti, ortanca pişmanlık $46$); ancak $20$ sabitinin $\Delta_{\min}^{-2}$ ölçeğine ayarlanması gerekir.

<!--en:29d94d1d-->
::: {.slide title="Belirsizlik Altında İyimserlik: Üst Güven Sınırları"}

<!--en:6749b4d5-->
[Hoeffding Bonuslarıyla Keşfi Yönlendirme]{.kicker}

<!--en:78ffe537-->
Körlemesine keşif yapmak yerine **Üst Güven Sınırı** (UCB), her ampirik ortalamaya bir belirsizlik bonusu ekler ve en yüksek iyimser indeksi belirlenimci olarak çeker (Auer vd., 2002):

<!--en:332329d4-->
- **Hoeffding yoğunlaşma temeli:** $[0, 1]$ aralığındaki $n$ bağımsız ödül için $\Pr(\mu_a > \hat{\mu}_n(a) + h) \leq e^{-2nh^2}$ eşitsizliği sağlanır; $h = \kappa\sqrt{\log t / n(a)}$ seçmek $a$ kolunu olduğundan düşük tahmin etme olasılığını $t^{-2\kappa^2}$ ile sınırlar.

<!--en:cb544925-->
- **Bir kolun çekilmesinin iki nedeni:** Ya ampirik ortalaması $\hat{\mu}(a)$ büyüktür (sömürü) ya da çekilme sayısı $n(a)$, $\log t$ değerine kıyasla küçüktür (yönlendirilmiş keşif).

<!--en:23eda293-->
::: {.slide title="UCB İndekslerini ve Çekiş Paylaşımlarını Görselleştirme"}

<!--en:5a3f919e-->
[İyimserlik Kötü Kolları Nasıl Eler?]{.kicker}

<!--en:6bdd8e5c-->
$n(a) \geq 1$ ilklemesi için her kolu bir kez çektikten sonra UCB, en iyi altı indeksleri $\mu^*$ değerinin hemen altında tutarken neredeyse tüm çekişleri en iyi kol üzerinde yoğunlaştırır:

<!--en:8acdfd00-->
- **Küçülen belirsizlik çubukları:** Panel (a)'da $\kappa\sqrt{\log t / n(a)}$ bonusu çekişlerle birlikte $n(a)^{-1/2}$ hızında sönümlenir ve beklemedeyken yalnızca $\sqrt{\log t}$ hızında büyür.

<!--en:f157df7e-->
- **Kendiliğinden dengelenen indeksler:** Panel (b)'de $\kappa = 0.5$ ile $2{,}000$ çekiş sonrasında kol 3 ($\mu^* = 0.90$) toplam $1{,}951$ çekiş alırken, kötü kollar üst güven sınırları $0.90$ değerinin altına düştüğünde durur.

<!--en:173d6491-->
::: {.slide title="Sonsal Örnekleme (Thompson Örneklemesi)"}

<!--en:6be462a9-->
[Bayesçi Olasılık Eşleştirme]{.kicker}

<!--en:67f72f52-->
- **Eşlenik Beta-Bernoulli güncellemesi:** $w_a$ kazanç ve $n_a - w_a$ kayıpla güncellenen tekdüze $\mathrm{Beta}(1, 1)$ önsel dağılımı $\mathrm{Beta}(1 + w_a, 1 + n_a - w_a)$ sonsal dağılımını verir.

<!--en:5e8d521d-->
- **Ayarsız olasılık eşleştirme:** Kol başına bir $\tilde{\mu}_a$ örneği çekin ve her kolun en iyi olma sonsal olasılığıyla eşleşecek biçimde $\mathrm{argmax}_a \tilde{\mu}_a$ kolunu çekin.

<!--en:fa54714e-->
::: {.slide title="Beş Haydut Kuralının Tümünü Log-Log Eksenlerde Karşılaştırma" layout="tight"}

<!--en:c9aa3a51-->
[Ampirik Pişmanlık Eğrileri]{.kicker}

<!--en:c7c2f414-->
Birikimli pişmanlığı logaritmik eksenlerde çizmek doğrusal pişmanlıklı kuralları (eğim $1$) logaritmik pişmanlıklı kurallardan (yataylaşarak bükülen) ayırır:

<!--en:8f7e7f8c-->
- **Üç kat iyileşme:** UCB ($\kappa = 0.5$) ve Thompson örneklemesi, sabit $\epsilon = 0.1$ ($106$) kuralının kabaca üçte biri kadar ve tavlanmış $\epsilon_t = 20/t$ ($46$) kuralının altında, $30$–$38$ ortanca pişmanlıkla tamamlanır.

<!--en:b109740f-->
::: {.slide title="UCB Keşif Katsayısına Duyarlılık"}

<!--en:e01a0543-->
[En Kötü Durum Garantileri ve Ampirik Varyans]{.kicker}

<!--en:92eeecce-->
40 çalıştırma boyunca $\kappa \in \{0.15, 0.50, \sqrt{2}\}$ taraması yapmak, kuramsal UCB1 ($\kappa = \sqrt{2}$) kuralının bu kıyaslama testinde neden $\kappa = 0.5$ gerisinde kaldığını açıklar:

<!--en:0a121051-->
- **UCB1 ($\kappa = \sqrt{2}$) burada neden $5\times$ daha maliyetlidir:** UCB, $a$ kolunu $\kappa\sqrt{\log t / n(a)} \approx \Delta_a$ olana kadar çeker, dolayısıyla $n(a) \propto \kappa^2 \log t / \Delta_a^2$ olur; Hoeffding en kötü Bernoulli varyansı olan $1/4$ değerini sınırlarken bizim en iyi kolumuzun varyansı $0.9 \times 0.1 = 0.09$ düzeyindedir.

<!--en:fe95726e-->
- **$\kappa = 0.15$ neden tehlikelidir:** Ortanca pişmanlığı $8$ olsa da şanssız bir başlangıç yavaş çalıştırmaları en iyi altı bir kola hapseder (maksimum pişmanlık $709$); Thompson örneklemesi $\kappa$ ayarı olmadan kendiliğinden uyum sağlar.

<!--en:f7126a50-->
::: {.slide title="Lai-Robbins Bilgi Kuramsal Alt Sınırı"}

<!--en:89bbdc51-->
[Neden Hiçbir Algoritma Logaritmik Pişmanlığı Geçemez?]{.kicker}

<!--en:86cd5bd4-->
Lai ve Robbins (1985), tutarlı her haydut algoritmasının en iyi altı her $a$ kolunu en az $\ln t$ bölü $D(\mu_a \,\|\, \mu^*)$ KL ıraksamasıyla orantılı sayıda çekmesi gerektiğini kanıtladı:

<!--en:ba4859cf-->
- **En iyiye yakın kolları ayırt etmek:** İkinci en iyi kol için ($\mu_7 = 0.60$ ile $\mu^* = 0.90$ karşılaştırması), $D(0.60 \,\|\, 0.90) = 0.311$ değeri $t = 2000$ adımına kadar en az $\ln(2000)/0.311 \approx 24.4$ çekiş ($\approx 7.3$ pişmanlık) gerektirir.

<!--en:630a2ada-->
- **Hız optimalitesi:** $\Delta_a n_t(a)$ toplamını almak $\textrm{Regret}(t) = \Omega(\ln t)$ sınırının iyileştirilemez olduğunu gösterir; hem UCB hem de Thompson örneklemesi bu en iyi $\Theta(\ln t)$ büyüme hızına ulaşır.

<!--en:3ec6843f-->
::: {.slide title="MDP'lerde Derin Keşif: N Durumlu Zincir"}

<!--en:6022f919-->
[Bilinmeyen Bir Duruma Ulaşma k Adım Sürdüğünde]{.kicker}

<!--en:c521a9b8-->
- **Rastgele yürüyüşlerin geometrik sönümü:** Eylem $1$ ilerletip eylem $0$ durum $0$'a sıfırladığında, $N-1$ durumuna ulaşmak arka arkaya $N - 1$ sağ hamle gerektirir ($2^{-(N-1)}$ rastgele yürüyüş olasılığı).

<!--en:25bc10c4-->
- **Sıfır ilklemeli Q-öğrenmesi:** İlk hedef ödülü toplanana kadar tüm elemanlar $0$ okunur ve $\epsilon$-açgözlü kural kör bir rastgele yürüyüş olarak dolaşır.

<!--en:c92ffa15-->
::: {.slide title="İyimser İlkleme ve Rastgele Yürüyüş Ölçeklenmesi"}

<!--en:d056bd1d-->
[Polinom ve Üstel Keşif Karşılaştırması]{.kicker}

<!--en:f82a0ff9-->
Tüm tablo elemanlarını saf açgözlü seçimle ($\epsilon = 0$) iyimser biçimde $Q_0(s, a) = 1.0$ değerine (getiri için bir üst sınır) ilklemek üstel rastgele yürüyüş darboğazını ortadan kaldırır:

<!--en:f4bdcad1-->
- **İyimserlik neden sistematik ilerler:** Sıfır ödüllü bir çifte yapılan tek bir ziyaret $Q(s, a)$ değerini $\gamma \max_{a'} Q(s', a') = \gamma < 1$ hedefine doğru güncelleyerek onu denenmemiş her çiftin ($1.0$) altına düşürür; böylece açgözlü seçim zinciri sistematik olarak tarar ($N = 20$ için rastgele yürüyüşte $46{,}000$ karşısında $8$ epizot).

<!--en:d096741b-->
::: {.slide title="FrozenLake Üzerinde Sayım Bonusları ve Kapsama" layout="tight"}

<!--en:ffdb399d-->
[Belirlenimci Zincirlerden Stokastik Izgaralara]{.kicker}

<!--en:6d787e45-->
Stokastik MDP'lerde tek bir ziyaret $P(\cdot \mid s, a)$ dağılımını belirleyemezken, küçük belirlenimci ızgaralarda rastgele eşitlik bozma bile çoğu çifti kapsar:

<!--en:2d72f2bc-->
- **Sayım tabanlı UCB bonusları:** Bellman geri aktarımlarında ödüllere $c / \sqrt{n(s, a)}$ eklemek etmeni az ziyaret edilmiş çiftlere yönlendirerek $\tilde{O}(\sqrt{T})$ pişmanlığa ulaşır (Jin vd., 2018).

<!--en:299f7116-->
- **Sakin FrozenLake kapsaması:** Hedef yalnızca 6 hamle uzakta olduğundan açgözlü eşitlik bozma canlı çiftlerin $93\%$ kadarını dener ve eğitim epizotlarının $60\%$ kadarını kazanırken $19/20$ tohumda sakin gölü çözer.

<!--en:973857ef-->
::: {.slide title="Doğrulayıcı Görevinde Grup Keşfi"}

<!--en:adf76019-->
[LLM Eğitim Sonrasında Bağlamsal Haydutlar ve pass@K]{.kicker}

<!--en:49184dd7-->
Grup tabanlı politika optimizasyonunda (§{sec_baselines} içindeki GRPO gibi), öğrenici her $x$ istemi için $\pi_\theta(\cdot \mid x)$ dağılımından $K$ yanıt örnekler ve grup ortalamasını geçen yanıtlara doğru güncelleme yapar:

<!--en:739d9774-->
- **Sıfır sinyalli gruplar:** $K$ yanıtın tümü başarısız olduğunda ($(1-p)^K$) veya $K$ yanıtın tümü başarılı olduğunda ($p^K$) her avantaj sıfırdır; politika yalnızca kendi örnekleme olasılığı $\text{pass@}K = 1 - (1 - p)^K$ üzerinden keşif yapar.

<!--en:d2383643-->
::: {.slide title="Kavram Kontrolü: Pişmanlık Sınırları ve Keşif"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:94f0b26a-->
Şu üç nicel keşif problemini çözün:

<!--en:81b4334f-->
1. **Yakın ve uzak en iyi altı kollar:** $t = 2000$ adımında ($\ln 2000 \approx 7.6$) Lai-Robbins sınırı altında $0.60$ kolu ($D = 0.31$) $\approx 24$ çekiş gerektirir. $0.25$ kolu $D(0.25 \,\|\, 0.90) \approx 1.19$ değerine sahiptir; kaç çekişe ihtiyaç duyar ve hangi kol daha fazla birikimli pişmanlık ekler?

<!--en:aa307142-->
2. **Thompson örneklemesi olasılığı:** A kolunun $4$ çekişte $3$ kazancı vardır ($\mathrm{Beta}(4, 2)$) ve B kolu denenmemiştir ($\mathrm{Beta}(1, 1)$). Thompson örneklemesi denenmemiş B kolunu hangi olasılıkla çeker?

<!--en:94400018-->
3. **LLM keşfi için grup büyüklüğü:** $p = 0.125$ olan yanıtlanabilir bir istemde $K$ yanıttan oluşan bir grubun zamanın en az $50\%$ kadarında karışık bir puana (tümü özdeş olmayan) sahip olmasını sağlayan en küçük $K$ grup büyüklüğü nedir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:4c1eb88f-->
1. $0.25$ kolu $\approx 7.6 / 1.19 \approx 6.4$ çekiş gerektirir. Pişmanlığı $6.4 \times 0.65 \approx 4.2$ iken $0.60$ kolu $24.4 \times 0.30 \approx 7.3$ maliyete yol açar: en iyiye yakın kolları ayırt etmek daha uzun sürdüğünden toplamda daha fazla pişmanlığa mal olurlar.

<!--en:3558396f-->
2. $X \sim \mathrm{Beta}(4, 2)$ ve $U \sim \mathrm{Uniform}(0, 1)$ için $\Pr(U > X) = \mathbb{E}[1 - X] = 1 - \frac{4}{4+2} = 1/3$.

<!--en:a58dc43a-->
3. $1 - (0.875^K + 0.125^K) \geq 0.5$ koşuluna ihtiyacımız vardır: $K = 5$ için $1 - 0.513 = 0.487 < 0.5$; $K = 6$ için $1 - 0.449 = 0.551 \geq 0.5$, dolayısıyla $K = 6$ olur (veya $\ln 2 / p \approx 5.5$ üzerinden).

<!--en:b33f2fbb-->
::: {.slide title="Özet: Çok Kollu Haydutlar ve Keşif"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:2470f2a1-->
| Strateji | Eylem seçim kuralı | Pişmanlık ölçeklenmesi ve pratik ödünleşim |

<!--en:b5f12cee-->
| **Saf açgözlü** | $\mathrm{argmax}_a \hat{\mu}(a)$ | $\Theta(t)$ doğrusal pişmanlık; ödeme yapan ilk kola kilitlenir |

<!--en:1de451d9-->
| **Sabit $\epsilon$-açgözlü** | $\epsilon$ olasılıkla rastgele, değilse $\mathrm{argmax}_a \hat{\mu}(a)$ | $\Theta(\epsilon t)$ doğrusal pişmanlık; kötü olduğu bilinen kollara sonsuza dek çekiş harcar |

<!--en:e48bfc29-->
| **Tavlanmış $\epsilon_t \propto 1/t$** | $\min(1, c/t)$ olasılıkla rastgele | $c \gtrsim m/\Delta_{\min}^2$ ise $O(\ln t)$, ancak $\Delta_{\min}$ değerini bilmeyi gerektirir |

<!--en:351516df-->
| **UCB** | $\mathrm{argmax}_a [\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}]$ | Lai-Robbins sınırıyla eşleşen $O(\ln t)$; $\kappa$ ölçeğine duyarlıdır |

<!--en:85dee438-->
| **Thompson örneklemesi** | $\tilde{\mu}_a \sim \mathrm{Beta}(1+w_a, 1+n_a-w_a)$ örnekle, maksimumu çek | Sıfır ayar hiperparametresiyle en iyi $O(\ln t)$ hızı |

<!--en:1a309ed1-->
| **İyimser ilkleme / bonus** | $Q_0(s, a) = R_{\max}$ veya $r + c/\sqrt{n(s, a)}$ | Zincirlerdeki $\Theta(2^N)$ rastgele yürüyüş süresini $O(N)$ yönlendirilmiş taramayla değiştirir |
