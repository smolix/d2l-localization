<!--en:4fb31a04-->
# Zamansal Fark Öğrenmesi

<!--en:b1663aa0-->
Önceki bölüm geçiş tablosunu okuyarak kaygan gölü geçmenin en iyi yolunu buldu: her hücre ve her komut için etmenin kayabileceği üç yer üzerinden toplama yaptı. Gerçek bir göle bırakılan bir etmenin ise böyle bir tablosu yoktur. Yalnızca eylemde bulunabilir, nereye indiğine bakabilir ve ardından gelen ödülü toplayabilir. Her adım ona olasılıklarıyla birlikte olası ardılların listesini değil, ortamın seçtiği tek bir ardılı gösterir. Etmen böyle tekil çekilişlerden her komutun ne kadar iyi olduğunu ve oradan da en iyi politikayı yine de öğrenebilir mi?

<!--en:2f632049-->
Yanıtı değerleri tahmin etmek için 1988 yılında Richard Sutton ve eylemleri seçmek için 1989 yılında Chris Watkins buldu :cite:`Sutton.1988,Watkins.1989,Watkins.Dayan.1992`. Etmenin gördüğü tek ardılı hesaplayamadığı toplamın tek örnekli bir tahmini olarak ele alın ve tablo elemanını bu tahmine doğru küçük bir adım hareket ettirin. Birçok ziyaret boyunca bu adımlar örneklerin ortalamasını alır ve bu ortalama dinamik programlamanın geri aktarımıdır. Ortaya çıkan *Q-öğrenmesi* yöntemi ortamın hiçbir modeline ihtiyaç duymaz. Tablonun yerini bir sinir ağı aldığında sonraki bölümün derin Q-öğrenmesine dönüşür.

<!--en:b4e04cad-->
Örneklerden öğrenmek iki soru doğurur. Örnekler gürültülü olduğundan ziyaretler biriktikçe adımların küçülmesi gerekir; ne kadar hızlı küçülmelidir? Ayrıca etmenin hiç denemediği bir komutun elemanı hiçbir zaman güncellenmediğinden etmen tablosunun düşük puan verdiği komutları denemeyi sürdürmelidir. Bu bölüm ilk soruyu yanıtlar ve ikinci soruyu en basit kuralla, yani küçük bir oranda rastgele davranarak karşılar; :numref:`sec_exploration` bu kuralın neye mal olduğunu inceler. Bölüm aynı geçişleri ikinci bir yoldan, geçiş tablosunun kendisini tahmin edip o tahminde planlama yapmak üzere kullanarak sona erer.

<!--en:4daebbe4-->
## Örneklenmiş Geri Aktarım

<!--en:b77db790-->
Değer yinelemesinin çözdüğü denklemden başlıyor ve hangi kısmının modele ihtiyaç duyduğunu soruyoruz.

<!--en:cd00a1e3-->
### Bellman Operatöründen Tek Bir Örneğe

<!--en:25694936-->
:numref:`sec_valueiter` içindeki değer yinelemesi tek bir işlemi, Bellman optimalite geri aktarımını tekrarladı. Durum değerleri yerine eylem değerleri için yazıldığında $\mathcal{T}$ Bellman operatörü bir $Q$ tablosunu şu tabloya eşler:

<!--en:808dd994-->
$\mathcal{T}Q$ tablosunun her elemanı beklenen anlık ödül artı etmenin indiği yerden itibaren $Q$ üzerinde açgözlü davranmanın iskontolu değeridir. Sabit noktası $Q^*$ tablosudur ve tekrarlanan uygulaması herhangi bir tablodan $Q^*$ tablosuna yakınsar; çünkü :numref:`sec_valueiter` içindeki daralma argümanının eylem değerlerine uygulanmasıyla $\mathcal{T}$ iki tablo arasındaki en büyük farkı $\gamma$ çarpanı kadar küçültür.

<!--en:72090934-->
Model geri aktarıma tek bir yerde, $s'$ ardılı üzerindeki ortalamada girer. Bir ortalama örneklerden tahmin edilebilir. Etmenin $s$ durumunda durduğunu, $a$ komutunu verdiğini, $r$ ödülünü aldığını ve $s'$ durumuna indiğini varsayalım. $r + \gamma \max_{a'} Q(s', a')$ sayısı rastgeledir. Gölde ödül de etmenin nereye indiğine bağlıdır. Ardıl ve ödül üzerinden ortalaması alındığında bu sayı $(\mathcal{T}Q)(s, a)$ değerine eşit olur. Dolayısıyla tek bir geçiş, geri aktarımın bir elemanının yansız tek örnekli bir tahminidir.

<!--en:9f0bcfa7-->
Modelsiz denetimin $V$ yerine $Q$ öğrenmesinin nedeni budur. Durum değeri geri aktarımı $V(s) \leftarrow \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')]$ maksimumu $s'$ üzerindeki ortalamanın dışına koyar. Tek bir geçiş bir eylemin ne yaptığını gösterir ve diğer eylemlerin parantez içleri hakkında hiçbir şey söylemez; bu nedenle onların maksimumunu tahmin edemez. $Q$ biçiminde ise her eylemin kendi elemanı vardır, ortalama o elemanın içinde yer alır ve maksimum yalnızca tablonun halihazırda tuttuğu sayılar üzerinde çalışır. Aynı biçim, yine model olmadan $\mathrm{argmax}_a Q(s, a)$ açgözlü politikasını tablonun tek bir satırında yapılan bir aramaya dönüştürür.

<!--en:79d5761f-->
Q-öğrenmesi ziyaret edilen elemanı *hedefi* adı verilen örneğe doğru yolun $\alpha$ kesri kadar hareket ettirir:

<!--en:c5d39adc-->
$\alpha \in (0, 1]$ adım büyüklüğü ne kadar hareket edileceğini söyler: $\alpha = 1$ elemanı hedefle değiştirir, küçük bir $\alpha$ ise birçok hedefin ortalamasını alır. Hedef sonraki durumda tablonun kendi tahmininden kurulduğu için güncellemenin *özyükleme* yaptığı söylenir. Yeniden düzenlendiğinde değişim tek bir sayıyla orantılıdır:

<!--en:f043993a-->
$\delta$ sayısı *zamansal fark hatasıdır* :cite:`Sutton.1988`: çiftin bir adım sonra sahip göründüğü değer eksi adımdan önce tablonun söylediği değer. :numref:`fig_rl_backups` içindeki panel (d) bu ikameyi çizer. Tam geri aktarım her ardıl üzerinden toplama yaparken örneklenmiş geri aktarım gözlemlenen tek geçişi izler ve sonraki durumdaki maksimumu korur.

<!--en:a989c960-->
Özyükleme bir tercihtir. *Monte Carlo* tahmini epizot bitene kadar bekler ve gerçekleşen getiriyi $Q(s_t, a_t)$ için hedef olarak kullanır. Bu hedef epizodu üreten politikanın değeri için yansızdır ama sonraki her geçişin rastgeleliğini taşır. Bir *zamansal fark* hedefi ise bir adım ileriye bakar ve geri kalanı için tabloya güvenir. Tablo henüz tam doğru değilken yanlıdır ama genellikle çok daha düşük değişkenlik gösterir :cite:`Sutton.1988,Sutton.Barto.2018`. Q-öğrenmesi tek adımlık hedefe maksimumu ekler ve bununla veri toplayan politikanın değeri yerine $Q^*$ değerini tahmin eder.

<!--en:8cc3e9a3-->
### Elle Tek Bir Geçiş

<!--en:08c4aa20-->
Kaygan gölde $\gamma = 0.95$ ve kolay aritmetik için $\alpha = 0.5$ ile sıfırlardan oluşan bir tablodan başlayalım. Etmen ilk kez hedefe ulaşana kadar her hedef sıfırdır, çünkü diğer yerlerde ödüller sıfırdır ve özyükleme yapabileceği her eleman sıfırdır. İlk başarının *sağ* komutunun $1/3$ olasılıkla hedef olan hücre $15$'e kaydığı hücre $14$'ten geldiğini varsayalım. Hedef sonlandırıcı olduğundan hedef yalnızca ödüldür ve

<!--en:dcdaea37-->
Tablodaki başka hiçbir şey değişmez. Daha sonra etmen hücre $13$'te durur, *sağ* komutu verir ve $14$'e kayar. Hedefi $0 + 0.95 \cdot \max_{a'} Q(14, a') = 0.95 \cdot 0.5 = 0.475$ olur, böylece $Q(13, \textrm{right}) \leftarrow 0.5 \cdot 0.475 \approx 0.24$ güncellenir. $14$ numaralı hücredeki güncellemeden önce $13$'ten gerçekleşen aynı geçiş etmene hiçbir şey öğretmezdi. Böylece değer, etmenin yaptığı geçişler boyunca ziyaret başına bir hücre olmak üzere hedeften geriye doğru akar. Değer yinelemesi ise tüm geçişler boyunca aynı anda tarama başına bir hücre taşımıştı.

<!--en:50e0bd8c-->
Hedefler gürültülüdür. Etmen bir sonraki sefer $14$ üzerinde *sağ* komutu verip elemanları hâlâ sıfır olan hücre $10$'a yukarı kayarsa hedef $0$ olur ve $Q(14, \textrm{right}) \leftarrow 0.25$ değerine iner. Eleman $1$ ve $0$ hedefleri arasında, daha sonra ise hücre $10$ ve $14$'ten özyüklenen değerler arasında sıçrar. Geri aktarım yalnızca bu hedeflerin ortalamasıdır ve bu ortalamayı oluşturmak üzere adımın ne kadar hızlı küçülmesi gerektiği aşağıdaki adım büyüklüklerinin konusudur.

<!--en:cb983037-->
### En Küçük Kareler ve Çift Örnekleme

<!--en:e3b7ae62-->
Bu kadar gürültülü adımlar neden bir yere varsın? Tabloyu sabit tutun ve zamansal fark hatasının ardıl ile ödül üzerinden ortalamasını alın:

<!--en:d22e6f56-->
Beklenen güncelleme olan $Q(s, a) \leftarrow Q(s, a) + \alpha \big((\mathcal{T}Q)(s, a) - Q(s, a)\big)$, o tek eleman üzerinde sönümlenmiş bir değer yinelemesi adımıdır. Q-öğrenmesi her adımı sıfır ortalamalı gürültüyle tedirgenmiş, her seferinde örneklenen bir eleman üzerinde yürütülen değer yinelemesidir.

<!--en:201cf635-->
Regresyon modelleri oturtmuş bir okur bir tabloyu hedeflere oturtmanın doğal yolunun en küçük kareler olduğuna itiraz edecektir. Kaydedilmiş $N$ adet $(s_i, a_i, r_i, s_i')$ geçişi verildiğinde karesel zamansal fark hatasını gradyan inişiyle en aza indirebilirdik:

<!--en:adac7b82-->
Tek bir terimin gradyanının iki parçası vardır: biri $Q(s_i, a_i)$ üzerinden, diğeri hedefin içindeki maksimum üzerinden. :eqref:`eq_td_error` güncellemesi hedefi sabit tutarak birincisini korur ve ikincisini atar. Bu nedenle buna *yarı gradyan* adımı denir ve $\ell$ üzerinde gradyan inişi değildir.

<!--en:23f30319-->
Q-öğrenmesini doğru kılan şey ikinci parçayı atmaktır. Verilerin her $(s, a)$ çiftini veri toplayan politikanın ziyaret dağılımı olan $d(s, a)$ sıklığıyla içerdiğini ve sonsuz sayıda geçiş bulunduğunu varsayalım. $(s, a)$ üzerine koşullandırmak her beklenen karesel terimi ortalamasının karesi ile hedefin varyansına ayırır:

<!--en:eefb0cad-->
İlk terim karesel Bellman artığıdır ve $Q^*$ noktasında sıfırdır. İkincisi hedefin ardıl ve ödül üzerindeki varyansıdır ve geçişler rastgele olduğu sürece $Q$ tablosuna bağlıdır. $L$ amacını en aza indirmek küçük bir artığı daha az değişken bir hedefle takas eder; dolayısıyla minimize edicisi $Q^*$ olmak zorunda değildir. Üç durum çarpıtmanın yönünü gösterir. $s$ durumundan tek eylem her biri $1/2$ olasılıkla $1$ ödeyip sonlanan $u_1$ durumuna veya $0$ ödeyip sonlanan $u_2$ durumuna götürür; dolayısıyla $Q^*(u_1) = 1$, $Q^*(u_2) = 0$ ve $Q^*(s) = \gamma/2$ olur. $s$ noktasında hedefin varyansı $\gamma^2 (Q(u_1) - Q(u_2))^2/4$ kadardır ve $L$ amacının minimize edicisi iki ardıl değeri $1$ ve $0$ değerlerinden uzaklaştırıp birbirine doğru çekerek bunu düşürür. Alıştırma :exref:`ex_qlearning-double-sampling-counterexample` ne kadar çektiğini hesaplar.

<!--en:2c90a146-->
Artık gradyanı yöntemleri karesel artığın tam gradyanı boyunca iner ve aynı zorlukla karşılaşır :cite:`Baird.1995`. Bu gradyanın yansız bir tahmini aynı çiftin biri hedef, diğeri türev için iki bağımsız ardılına ihtiyaç duyar; oysa tek bir yörüngeyi yaşayan bir etmen yalnızca birini görür. Buna *çift örnekleme problemi* denir. Belirlenimci geçişler ve ödüllerle varyans terimi sıfırlanır ve iki yaklaşım birbiriyle uyuşur. Hedefi sabit tutma fikri ağlarla birlikte hedefleri hesaplayan ağın yavaşça güncellenen ikinci bir kopyası, yani :numref:`sec_dqn` içindeki hedef ağ olarak geri döner.

<!--en:ca1b4742-->
### Adım Büyüklükleri ve Yakınsama

<!--en:8902acb0-->
Elle çözülen geçiş bir elemanın gürültülü bir $y_1, y_2, \ldots$ hedefler akışı aldığını gösterdi. Bunları birleştirmenin en yalın yolu ortalama almaktır. Çiftin $n$. ziyaretinde $\alpha_n = 1/n$ adım büyüklüğüyle güncelleme $Q_n = Q_{n-1} + (y_n - Q_{n-1})/n = \big((n-1) Q_{n-1} + y_n\big)/n$ olur ve tümevarımla

<!--en:d0e9f938-->
yani başlangıç değeri ne olursa olsun hedeflerin örneklem ortalamasını verir. Hedefler sabit ortalamalı bağımsız çekilişler olsaydı eleman büyük sayılar yasası uyarınca o ortalamaya yakınsardı. Robbins ve Monro azalan bir adım büyüklüğünün genel durumda da bu etkiyi göstermesini sağlayan koşulları verdi :cite:`Robbins.Monro.1951`:

<!--en:d2b12f99-->
İlk koşul adımların her mesafeyi katetmesine izin verir, böylece başlangıç değeri unutulur. İkincisi biriken gürültüyü sonlu kılar. Örneklem ortalaması $\alpha_n = 1/n$ her iki koşulu da sağlar. Sabit bir adım büyüklüğü ikinci koşulu ihlal eder ve elemanı küçük $\alpha$ değerleri için $\alpha$ mertebesinde bir varyansla ortalama etrafında dalgalanmayı sürdürür.

<!--en:9d0da42b-->
**Önerme (tablosal Q-öğrenmesinin yakınsaması).** *Durum ve eylem kümeleri sonlu, ödüller sınırlı ve $\gamma < 1$ olsun. Her $(s, a)$ çifti sonsuz sık güncellenirse ve adım büyüklükleri Robbins-Monro koşullarını sağlarsa $Q$ bir olasılıkla $Q^*$ tablosuna yakınsar* :cite:`Watkins.Dayan.1992,Jaakkola.Jordan.Singh.1994,Tsitsiklis.1994`.

<!--en:337d4354-->
Tek başına ortalama almak bunu kanıtlamaz, çünkü hedefler öğrenilmekte olan tablodan hesaplanır ve sabit bir ortalamaları yoktur. Artık gradyanı inişi de bir sabit noktada, ama yanlış sabit noktada sıfırlanan bir beklenen adıma sahiptir. Q-öğrenmesini öne çıkaran özellik daralmadır: mevcut hatalar ne olursa olsun beklenen adım en büyük hatayı küçültür ve adım büyüklüğü koşulları bu adımların etrafındaki gürültünün ortalamada sıfırlanmasını sağlar.

<!--en:a4fd3e94-->
Her komutun söylenen yere gittiği sakin buzda her çiftin tek bir ardılı vardır ve hedef hiçbir geçiş gürültüsü taşımaz. Sabit bir $\alpha$ ile güncelleme bu durumda sönümlenmiş bir geri aktarımdır, $Q(s, a) \leftarrow (1 - \alpha) Q(s, a) + \alpha (\mathcal{T}Q)(s, a)$, ve tüm elemanlara uygulandığında $(1 - \alpha) + \alpha \gamma < 1$ katsayısıyla daralır. Bu durumda $\alpha = 0.9$ kadar büyük bir adım bile güvenlidir.

<!--en:ba485de8-->
Bu koşullar sonlu bir bütçeyle değil limitle ilgilidir. Örneklem ortalaması, tablo hâlâ çoğunlukla sıfırken hesaplanan ve gölde fazlasıyla küçük kalan erken hedefler dahil her hedefe aynı ağırlığı verir. $\alpha_n = 1/n$ ile Q-öğrenmesinin ihtiyaç duyduğu güncelleme sayısı burada $20$ olan $1/(1 - \gamma)$ değerinde üstel büyüyebilirken, $1/2 < \omega < 1$ için $\alpha_n = 1/n^\omega$ ile yalnızca polinom hızda büyür :cite:`EvenDar.Mansour.2003`. Aşağıda sıfır başlangıç değerinin bir hedef daha sayıldığı örneklem ortalaması olan $\alpha_n = 1/(1 + n)$ çizelgesini sınıyoruz. Varsayılan çizelgemiz olan $\alpha_n = 1/(1 + 0.1\, n)$ de her iki koşulu sağlar ve adımı örneklem ortalamasının on katına yaklaşır. Sonraki hedefleri daha ağır, $k$. hedefi yaklaşık $k^9$ ile orantılı biçimde ağırlıklandırır (alıştırma :exref:`ex_qlearning-step-sizes`); böylece tahmin iyileşen hedefleri izler.

<!--en:04feb20a-->
### Sonlanma Maskelemesi

<!--en:c124d2c4-->
Epizodik bir görevde hedef tek bir düzeltmeye ihtiyaç duyar. Terminal bir durumun, burada bir deliğin veya hedefin geleceği yoktur; bu nedenle devam değeri sıfırdır ve hedef yalnızca anlık ödülü içerir:

<!--en:bc0244f5-->
Maske `truncated` bayrağını değil `terminated` bayrağını kullanır. :numref:`sec_mdp` içinde açıklandığı üzere bir süre sınırı kaydı sürecin devam edeceği bir durumda durdurur, dolayısıyla devamı sıfır değildir. Kesmeyi sonlanma gibi ele almak tabloya her uzun epizodun son hücresinin değersiz olduğunu öğretirdi. Kodda düzeltme tek bir çarpandır: `gamma * (1 - terminated) * Q[s_next].max()`.

<!--en:dc02fb55-->
## Kaygan Göl Üzerinde Q-Öğrenmesi

<!--en:b1653528-->
Şimdi güncellemeyi $\gamma = 0.95$ ile :numref:`sec_mdp` içindeki kaygan göl üzerinde çalıştırıyor ve sonucu :numref:`sec_valueiter` içindeki tam çözüme karşı notlandırıyoruz. Öğrenici ortama yalnızca `reset` ve `step` üzerinden dokunur. `mdp` modeli, en iyi değerler `V_star`, en iyi eylem değerleri `Q_star` ($V^*$ değerinin bir geri aktarımı) ve en iyi politika `pi_star` yalnızca notlandırma işlevi görür.

<!--en:1a5e768e-->
### Davranış Politikası

<!--en:d884c02c-->
Q-öğrenmesi öğrenirken eylemleri seçmek için bir kurala, yani $\pi_e$ *davranış politikasına* ihtiyaç duyar. Mevcut tablo üzerinde açgözlü davranmak iki biçimde başarısız olur. Sıfırlardan oluşan bir tabloda her satır dörtlü bir beraberliktir ve `np.argmax` ilk indeksi döndürür; dolayısıyla açgözlü bir etmen her zaman *sol* komutu verir ve hedefi hiçbir zaman bulamazdı. Ayrıca elemanı o an düşük olan bir eylem hiç denenmez, böylece elemanı hiç güncellenmez ve bu düşük tahmin kalıcı olur. En basit onarım küçük bir $\epsilon$ olasılıkla rastgele davranmaktır:

<!--en:6da01a76-->
Bu, *$\epsilon$-açgözlü* politikadır. $\epsilon$ olasılıkla keşif yapar ve aksi halde argmax içindeki eşitlikleri tekdüze rastgele bozarak açgözlü eylemi seçer. Fonksiyon hangisini yapacağına karar vermek için bir tekdüze sayı çeker, ardından rastgele bir eylemi veya maksimize ediciler kümesinin rastgele bir üyesini seçer:

<!--en:6e07d801-->
Hiçbir şey bilmeyen bir tablo bolca keşif yapmalı, neredeyse doğru olan bir tablo ise çoğunlukla sömürü yapmalıdır. Bu nedenle eğitim boyunca $\epsilon$ değerinin düşmesine izin veriyoruz. `linear_schedule` bir başlangıç değerini, bir bitiş değerini ve bir adım sayısını doğrusal aradeğerleme yapan ve ardından bitiş değerini koruyan adımın bir fonksiyonuna dönüştürür:

<!--en:f0852b4a-->
### Öğrenme Döngüsü

<!--en:605dc9dd-->
`q_learning` sonlanma maskesiyle :eqref:`q_learning` güncellemesini çalıştırır. `Q` tablosunu ve bir `visits` ziyaret sayıları tablosunu alır ve her ikisini yerinde değiştirir. Sayımlar `alpha(n)` fonksiyonu üzerinden her çiftin adım büyüklüğünü belirler ve sonrasında hangi çiftlerin denendiğini kaydeder. Keşif oranı epizodun bir `epsilon(k)` fonksiyonudur; varsayılan olarak eğitimin ilk yarısında $1$'den $0.05$'e düşer ve ondan sonra $0.05$'te sabit tutulur. Döngü gövdesi bir eylem seçer, bir geçiş gözlemler ve bir elemanı $\alpha\delta$ kadar değiştirir; fonksiyon her epizodun getirisini üretir:

<!--en:efd8d8aa-->
Bir tablo yalnızca indeks aritmetiğine ihtiyaç duyduğundan bu bölümdeki her hücre yalın NumPy kodudur. Tohum başına bir tabloyu $4{,}000$ epizot boyunca eğitiyor ve her epizodun getirisini çiziyoruz:

<!--en:10fd7323-->
Eğrinin her noktası orada biten $200$ epizodun ortalamasını alır, bu nedenle eğri $200$. epizottan başlar; bant tohumları kapsar. Getiri başarılar nadirken sıfıra yakın kalır, değer hedeften geriye doğru aktıkça yükselir ve keşif oranı $2{,}000$. epizotta taban değerine ulaştıktan sonra $0.5$ yakınında yataylaşır.

<!--en:6ea8a72c-->
### Öğrenilen Tablo ve Tam Çözüm

<!--en:523fcfc0-->
$0.5$ yakınında bir getiri iyi midir? :numref:`sec_valueiter` içindeki en iyi politika $100$ adımlık sınır içinde zamanın yaklaşık $73\%$ kadarında hedefe ulaşır. Hızı ödüllendiren iskontolu getiriyi maksimize ettiğinden iskontoyu göz ardı eden bir politika yaklaşık bir puan daha sık başarılı olur. Üstelik eğitim eğrisi yirmi adımda bir hâlâ rastgele davranan davranış politikasını ölçer, dolayısıyla tablonun kendisini notlandırmaz.

<!--en:51a44728-->
Model burada bilindiği için tabloyu tam olarak notlandırabiliriz. $\gamma = 1$ ve yalnızca hedefte $1$ ödülle başlangıç durumunun değeri hedefe ulaşma olasılığıdır. Sıfırdan $100$ tarama boyunca çalıştırıldığında :numref:`sec_valueiter` içindeki `policy_evaluation` hedefe $100$ adım içinde ulaşma olasılığını hesaplar ve `success` bunu durum başına bir eylem olasılıkları satırı olarak verilen bir politika için sarar. `live` maskesi etmenin eylemde bulunduğu hücreleri işaretler ve `greedy` her tablonun açgözlü politikasını tutar. Hücre her tablonun değer hatasını ve eylem-değer hatasını, bir açgözlü eylemin $Q^*$ altında vazgeçtiği en büyük değeri, tam başarı oranlarını, $0.05$ olasılıkla rastgele davranan $\pi^*$ başarısını ve bir çalıştırmanın kullandığı adımları yazdırır:

<!--en:1499f299-->
Üçüncü satır her tohum için sıfırdır: hiçbir hücrede öğrenilen bir açgözlü eylem $Q^*$ altında değer kaybetmez; dolayısıyla her açgözlü politika eşitliklere kadar en iyidir ve $\pi^*$ politikasının tam $73\%$ oranıyla başarılı olur. Bu, söz konusu bütçede bir garanti değil tipik çalıştırmadır. Sekiz çalıştırmanın yaklaşık birinde bazı açgözlü eylemler $4{,}000$ epizottan sonra çoğunlukla küçük bir maliyetle (başarı $71\%$ ila $74\%$) hâlâ en iyi altıdır. Nadir görülen en kötü durumda etmen başlangıçta hâlâ *sağ* komutunu tercih eder ve zamanın yarısından azında başarılı olur. Oradaki en iyi iki eylem $Q^*$ içinde $0.01$ değerinden az farklılaşır, çalıştırmanın tahminleri düşük kalmıştır ve açgözlü kural o eylemi yalnızca keşif yaparken denediği için düşük bir tahmin yavaş düzeltilir. Değer hatası tohumlar boyunca $V^*$ değerinin yaklaşık $0.03$ komşuluğunda kalır. Eylem-değer hatası birkaç kat daha büyüktür, yaklaşık $0.05$ ile $0.17$ arasındadır: açgözlü politikanın almadığı eylemlerin elemanları ağırlıklı olarak etmen keşif yaparken güncellenir, bu yüzden daha az hedefin ortalamasını alırlar.

<!--en:27ce36d7-->
Yirmi adımda bir rastgele davranmaya zorlandığında bizzat $\pi^*$ bile zamanın yalnızca yaklaşık $54\%$ kadarında başarılı olur. Eğitim eğrisinin $0.5$ yakınındaki platosu tablonun bir kusuru değil bu keşif maliyetidir.

<!--en:e8049ffc-->
Bir çalıştırma tipik olarak yaklaşık $96{,}000$ ortam adımı kullanır. Değer yinelemesi $V^*$ değerini $64$ geri aktarımlı $164$ tarama, yani yaklaşık $10{,}500$ geri aktarım sonrasında doğrulamıştı, ancak bu iki sayı farklı şeyleri ölçer: bir geri aktarım geçiş tablosunun tüm bir satırını okurken bir adım örneklenen tek bir ardılı ortaya çıkarır. Alıştırma :exref:`ex_qlearning-samples-backups` bu bilgi gereksinimlerini açık hale getirerek ikisini karşılaştırır.

<!--en:33fcf77e-->
Tam çözümün yanında ilk tohumun öğrenilen değerleri ve okları:

<!--en:a15af705-->
Öğrenilen oklar, Q-öğrenmesinin *sağ* ve $\pi^*$ politikasının *sol* komutu verdiği hücre $6$ dışında :numref:`sec_valueiter` içindeki kayma duyarlı stratejiyi yeniden üretir. Hücre $6$, $5$ ve $7$ numaralı deliklerin arasında yer alır ve iki komut $Q^*$ altında eşit değerlere sahiptir; dolayısıyla bu uyuşmazlık tam bir beraberliğin farklı bir çözümüdür. Değerler etmenin sık ziyaret ettiği hücrelerde en doğru, nadiren ziyaret edilen sağ üst köşede ise daha kabadır.

<!--en:038b30e9-->
### Adım Büyüklüğü Çizelgelerinin Karşılaştırılması

<!--en:6ad62b70-->
Sakin buzda hedefler hiçbir geçiş gürültüsü taşımaz ve yukarıdaki daralma argümanı sabit $\alpha = 0.9$ adımına izin verir. Bu durumda epizot bütçesinin sekizde biri neredeyse her zaman yeterlidir ve burada son tablonun açgözlü politikası her epizotta hedefe ulaşır:

<!--en:3b3678ee-->
Sakin buz çalıştırması kaygan buzdaki bir çalıştırmanın yaklaşık $96{,}000$ adımına karşılık yaklaşık $3{,}500$ ortam adımı alır. Başarısız olan nadir çalıştırmada etmen, değerinin başlangıca geri akmasına yetmeyecek kadar az kez hedefe ulaşır; bu da :numref:`sec_exploration` içinde incelenen bir keşif başarısızlığıdır. Maliyetin çoğunu öğrenme kuralı değil geçiş gürültüsü belirler. Kaygan buzda adım büyüklüğü önemlidir. Tam değeri olan $0.180$ aynı zamanda $\pi^*$ altında başlangıcın değeri olan tek bir elemanı, $Q(s_0, \textrm{left})$ elemanını izleyerek aynı tohumlar üzerinde üç çizelgeyi karşılaştırıyoruz. Grafik en küçükten en büyüğe uzanan bir bantla birlikte tohumlar üzerindeki ortancayı gösterir:

<!--en:d6f1a061-->
Sabit adım hiçbir zaman durulmaz. Her hedef tahmini hatasının $90\%$ kadarı hareket ettirir; bu yüzden $4{,}000$ epizottan sonra son tahminler $0.05$ yakınından $0.25$ üzerine kadar $0.180$ etrafında genişçe dağılır. Varsayılan çizelge tipik çalıştırmada tam değerin yaklaşık $0.02$ komşuluğunda biter. $1/(1 + n)$ çizelgesi de Robbins-Monro koşullarını sağlar, ancak bu bütçede her çalıştırma tam değerin altıda biri olan $0.03$ altında kalır; çünkü sıfırlardan oluşan bir tablodan hesaplanan erken hedefler tam ağırlıklarını korur. Bu, Even-Dar ve Mansour'un öngördüğü yavaş hızdır. Koşullar limiti garanti eder; sonlu bir bütçe için çizelge seçmezler.

<!--en:06619221-->
### Tahmin ile Veri Toplama Arasındaki Geri Besleme

<!--en:61cd5ba2-->
Davranış politikası mevcut tahminlere bağlı olduğundan tahminlerdeki hatalar sırada hangi verilerin toplanacağını değiştirir. $Q(s, a)$ çok büyükse $\epsilon$-açgözlü politika $a$ eylemini daha sık seçer ve hedefleri tahmini aşağı çeken geçişler toplar. $Q(s, a)$ çok küçükse eylem yalnızca etmen keşif yaparken denenir ve yukarıdaki çalıştırmanın gösterdiği gibi hata yavaş düzeltilir. Böylece yüksek tahminler kendi kendini düzeltirken düşük tahminler düzeltmez; yukarıdaki düşük çalıştırmanın ilk eylemini değiştirmesinin bu kadar uzun sürmesinin nedeni budur.

<!--en:cf3e4aa1-->
Güncellemenin bir sabit noktasında davranış politikasının ziyaret ettiği her çift için beklenen düzeltme sıfırlanır: orada $Q(s, a) = (\mathcal{T}Q)(s, a)$ olur. Bu henüz optimalite denklemi değildir, çünkü $\mathcal{T}Q$ içindeki maksimum hâlâ hiç ziyaret edilmeyen ve dolayısıyla hiç kısıtlanmayan elemanlar üzerinde dolaşır. Bir tablo ziyaret edilen çiftlerde denklemleri sağlayıp yine de yanlış olabilir; yakınsama sonucunun her çiftin denenmesini istemesinin nedeni budur. Sabit bir geçiş kaydından öğrenen bir etmen bu geri beslemeyi bütünüyle kaybeder; sonraki bölüm bu duruma geri döner.

<!--en:453a9043-->
## Politika Dışı Öğrenme

<!--en:449b7134-->
Hedefteki maksimum işlemi Q-öğrenmesinin bir politikayı izlerken bir başka politika hakkında öğrenmesini sağlar. Aşağıdaki iki alt bölüm bu özelliği ve beraberinde gelen yanlılığı adlandırır.

<!--en:7ea44568-->
### Politika Dışı Hedef ve SARSA

<!--en:5c7f78da-->
:eqref:`eq_td_error` içindeki $\max_{a'}$, davranış politikasının bir sonraki adımda $s'$ durumunda hangi eylemi aldığına bakmaksızın açgözlü bir devamı değerlendirir. Bu nedenle Q-öğrenmesi *politika dışıdır*: veriler keşif yapan $\pi_e$ politikasından gelirken açgözlü politikanın değerlerini tahmin eder. Politika içi alternatif ise davranış politikasının $s'$ durumunda fiilen seçtiği $a'$ eyleminden özyükleme yapar:

<!--en:3dd16099-->
Bu yönteme her güncellemenin kullandığı $(s, a, r, s', a')$ demetinden esinle *SARSA* denir :cite:`Rummery.Niranjan.1994,Sutton.Barto.2018`. Sabit bir davranış politikası için beklenen SARSA güncellemesi sabit noktası olarak $\pi_e$ politikasının Bellman beklenti denklemine sahiptir; dolayısıyla SARSA rastgele eylemleri de dahil olmak üzere keşif yapan politikanın değerlerini, yani $Q^{\pi_e}$ fonksiyonunu öğrenir. Kaygan gölde $\epsilon = 0.05$ oranını koruyan bir SARSA etmeni kendi rastgele adımları bazen deliklere düştüğü için deliklerin yanındaki hücrelere $\pi^*$ politikasının orada başardığından daha düşük değer biçerdi. Q-öğrenmesi ise yukarıda yaptığı gibi ısrarla keşif yapmayı sürdürüp yine de $\pi^*$ ile uyuşan bir açgözlü politika bildirebilir. Aynı özellik, veriler açgözlü politikanın ihtiyaç duyduğu çiftleri kapsadığı sürece daha eski deneyimlerden, başka bir etmenden veya sabit bir kayıttan öğrenmesine olanak tanır. Tablonun yerini ağlar aldığında bu esneklik sonraki bölümün göstereceği üzere öğrenmeyi kararsız hale getirebilir.

<!--en:9d46ae7f-->
### Maksimizasyon Yanlılığı

<!--en:286a23f0-->
Maksimum işlemi hataları tesadüfen pozitif olan elemanları seçtiğinden gürültülü tahminlerin maksimumu ortalamalarının maksimumunu aşma eğilimindedir. Maksimum dışbükey olduğundan $\mathbb{E}[\max_{a'} \hat{Q}(s', a')] \geq \max_{a'} \mathbb{E}[\hat{Q}(s', a')]$ eşitsizliği sağlanır ve gürültülü bir satırdan özyükleme yapan her hedef bu *maksimizasyon yanlılığını* miras alır. Yukarıdaki adım büyüklüğü izleri bunu gösterir. Varsayılan çizelge altında $Q(s_0, \textrm{left})$ tahmini önce $0.180$ değerinin üzerine tırmanır ve ancak ondan sonra durulur. Gürültü olmasaydı tahmin bunu yapamazdı. Hiçbir zaman negatif olmayan ödüllerle sıfırlardan oluşan bir tablodan başlayan her tam geri aktarım değerleri yalnızca $Q^*$ yönünde yükseltebilir; bu yüzden değer yinelemesi $0.180$ değerine alttan yaklaşır. Oysa ortanca iz $500$. epizottan $1{,}500$. epizoda kadar yaklaşık $0.22$ veya üzerinde oturur; maksimumdan geçen gürültü onu yukarı iter. Yazdırılan çalıştırmaların tepe noktaları yaklaşık $0.2$ ile $0.33$ arasında yer alır ve on iki tohum boyunca çoğu çalıştırma yüzde birkaçtan onda birden fazlasına kadar bu şekilde hedefi aşar. Tahminleri daha gürültülü olan sabit adım ise ilk bin epizodun büyük bölümünde yaklaşık $0.5$ düzeyine kadar daha da fazla aşım yapar.

<!--en:536f2e19-->
Tablosal tahminler yakınsadıkça bu yanlılık küçülür, ancak gürültünün kaybolmadığı fonksiyon yaklaşıklaması altında kalıcı olabilir. Çift Q-öğrenmesi iki tahmin edici tutar, maksimize eden eylemi seçmek için birini ve onu değerlendirmek için diğerini kullanır ve böylece tahminleri düşük kalabilse de yukarı yönlü yanlılığı ortadan kaldırır :cite:`vanHasselt.2010`. Alıştırma :exref:`ex_qlearning-maximization-bias` bu yanlılığın etmeni yanılttığı bir görev üzerinde yöntemi kurar.

<!--en:1e62898a-->
## Öğrenilmiş Bir Modelde Planlama

<!--en:a4135651-->
Q-öğrenmesi her geçişi bir kez kullanır. Tek bir elemanı hareket ettirip örneği atar ve hedefin değeri bir sonraki sefer değiştiğinde bu değişimi geriye taşıyacak eski geçiş artık orada değildir. Aynı geçişler bunun yerine sayılabilir. $N(s, a, s')$, $s$ durumundan $a$ altında $s'$ durumuna gözlemlenen geçişleri saysın ve $N(s, a) = \sum_{s'} N(s, a, s')$ olsun. Bu sayımlar tahmini bir model verir:

<!--en:f68165ab-->
yani her ardılın ampirik sıklığı ve her çiftin ortalama ödülü. Tahmini sanki tammış gibi ele alarak $(\hat{P}, \hat{r})$ üzerinde değer yinelemesi yapmaya *belirlilik eşdeğerliği* denir. Modelsiz problemi yeniden :numref:`sec_valueiter` problemine dönüştürür.

<!--en:798fb7e3-->
`Counts` bir ortamı sarar: her adımı değiştirmeden geçirir ve $N(s, a, s')$ ile toplanan ödülleri kaydeder. `q_learning` ortama yalnızca `reset` ve `step` üzerinden dokunduğundan sarmalayıcı üzerinde hiç değişmeden çalışır ve sarmalayıcı olmadan öğreneceği tablonun aynısını öğrenir. `learned_model` sayımları bölerek $\hat{P}$ ve $\hat{r}$ dizilerini oluşturur ve bunları bir `d2l.TabularMDP` olarak döndürür. Hiç denenmemiş çiftlerin satırları sıfır kalır, böylece planlayıcı onlara değersiz çıkmaz sokaklar gibi davranır:

<!--en:270c1e87-->
Modelin verileri kullanma biçimi ne kadar daha iyidir? Q-öğrenmesine her biri kendi keşif çizelgesine sahip tam bir çalıştırma olmak üzere $500$ epizotluk kısa bir bütçe ve $2{,}000$ epizotluk daha uzun bir bütçe veriyoruz. Her çalıştırmanın geçişleri üzerinde iki tabloyu karşılaştırıyoruz: Q-öğrenmesinin öğrendiği tablo ve tahmini modelin değer yinelemesi çözümünün bir geri aktarımı olan eylem değerleri. `grade`, bir tablonun `V_star` karşısındaki sup-norm değer hatasını ve `success` tarafından hesaplanan açgözlü politikasının tam başarısını döndürür:

<!--en:c43df607-->
Az veriyle, yaklaşık $10{,}000$ adımda, planlanan açgözlü politika daha iyidir. Tipik olarak Q-öğrenmesinin yaklaşık ikide bir oranına karşılık üç seferin ikisinde hedefe ulaşır ve on çalıştırmanın yaklaşık dokuzunda en az onun kadar iyi sonuç verdi. Bu bütçede en kötü durum değer hatasını nadiren ziyaret edilen birkaç hücre belirler. Bu hata model için çoğunlukla daha küçüktür ama her zaman değil ve burada yazdırılan beş çalıştırma tesadüfen Q-öğrenmesinin lehinedir. Yaklaşık $47{,}000$ adımda çoğu çalıştırmada her iki açgözlü politika da en iyidir ve planlanan değerler yaklaşık iki kat daha doğrudur. Neredeyse her tohumda daha iyi çıkmış ve iki kat fazla epizot sonrasındaki Q-öğrenmesi tabloları kadar doğru sonuç verdi. Bunun nedeni elle çözülen geçişin gösterdiği nedendir. Q-öğrenmesi geçiş geldiğinde yanlış olan bir tablodan hesaplanmış hedefleri kullanarak değeri ziyaret başına bir geçiş geriye taşır. Model ise her geçişi saklar ve değer yinelemesinin birkaç yüz taramasının her biri hedefin ödülünü tüm geçişler üzerinden yayar. Alıştırma :exref:`ex_qlearning-batch-td-monte-carlo` iki durumlu bir süreçte aynı etkiyi gösterir.

<!--en:8f429352-->
Modelin kendine özgü maliyetleri de vardır. $|\mathcal{S}|^2 |\mathcal{A}|$ sayım, yani burada yaklaşık bin sayı ve geniş bir durum uzayı için çok fazla sayı saklar ve her yeni veri yığını modeli yeniden çözmek anlamına gelir. Planlayıcı ayrıca tahmine bütünüyle güvenir: hiç denenmemiş bir çift değersiz görünür ve bir kez denenip şansı yaver gitmiş bir çift olduğundan daha iyi görünür. :numref:`sec_model_based` sayımlar yerine regresyonla Pendulum üzerinde böyle bir model oturtur ve onun içinde planlama yapar.

<!--en:3364ec8f-->
Etmen artık yalnızca örneklerden en iyi eylem değerlerini öğrenip bunlara göre davranabilir ya da aynı örnekleri bir modele dönüştürüp planlama yapabilir. Her iki yol da verileri nasıl topladığına dayanır ve burada kullanılan $\epsilon$-açgözlü kural kabadır. Yirmi adımda bir rastgele davranmaya zorlandığında $\pi^*$ bile $73\%$ yerine zamanın yalnızca yaklaşık $54\%$ kadarında başarılı olur ve açgözlü bir tablo üzerinde maksimum alınacak sonlu bir eylemler kümesine ihtiyaç duyar. :numref:`sec_exploration` farklı bir kuralın daha az kaybederek aynı ölçüde öğrenip öğrenemeyeceğini sorar; bölümün ilerleyen kısımlarında ise politikanın kendisi öğrenilen nesne haline gelir.

<!--en:30ac03ff-->
## Özet

<!--en:4b56f23f-->
Q-öğrenmesi Bellman geri aktarımındaki beklentiyi gözlemlenen tek bir geçişle değiştirir ve ziyaret edilen elemanı $\delta$ zamansal fark hatası boyunca bir $\alpha$ adımı hareket ettirir. Beklenen adım sönümlenmiş bir değer yinelemesi adımıdır ve Bellman operatörü daraldığı için her çift sonsuz sık denendiğinde ve adım büyüklükleri Robbins-Monro koşullarını sağladığında tablosal Q-öğrenmesi $Q^*$ tablosuna yakınsar. Yöntem bir yarı gradyan yöntemidir: karesel zamansal fark hatası üzerinde gradyan inişi geçişler rastgele olduğunda başka bir noktaya yakınsar; bu da çift örnekleme problemidir. Kaygan gölde açgözlü tabloları tipik çalıştırmada en iyidir, oraya ne kadar hızlı ulaşacağını adım büyüklüğü çizelgesi belirler ve hedefteki maksimum işlemi yöntemi politika dışı yaparken tahminler gürültülü olduğu sürece onları yukarı yönlü yanlı kılar. Aynı geçişleri sayıp tahmini modelde planlama yapmak modeli saklama ve çözme maliyeti karşılığında aynı verilerden daha doğru değerler verir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:82cde62d-->
1. **Monte Carlo karşısında yığın TD.** Bir Markov ödül süreci eylemsiz bir MDP'dir: her durum ödül ve ardıl durum üzerinde sabit bir dağılıma sahiptir. Böyle bir süreç sonlandırıcı olmayan iki $x$ ve $y$ durumuna ve $\gamma = 1$ değerine sahiptir. Bir yığın sekiz epizot tutar: biri $0$ ödülle $x$ durumundan $y$ durumuna geçer ve ardından $0$ ödülle sonlanır; altısı $y$ durumundan başlar ve $1$ ödülle sonlanır; biri $y$ durumundan başlar ve $0$ ödülle sonlanır. TD(0), maksimum olmadan :eqref:`eq_td_error` güncellemesinin durum değeri biçimidir: $V(s) \leftarrow V(s) + \alpha \big(r + \gamma V(s') - V(s)\big)$.
    1. Yığından $V(x)$ ve $V(y)$ için Monte Carlo tahminlerini ve küçük bir adım büyüklüğüyle yığını birçok kez tekrarladığında TD(0) yönteminin yakınsadığı değerleri hesaplayın.
    1. Hangi tahmin çifti gözlemlenen sekiz getiri üzerinde daha küçük karesel hataya sahiptir?
    1. Sayım yoluyla sürecin geçiş olasılıklarını ve beklenen ödüllerini tahmin edin ve Bellman denklemini tam olarak çözün. Çözüm iki tahmin çiftinden hangisini yeniden üretir?
    1. Hangi çiftin $x$ durumundan başlayacak gelecek epizotların getirilerini daha iyi öngörmesini beklersiniz ve süreç hakkında hangi varsayım altında?

    *Richard S. Sutton ve Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Örnek 6.4'ten uyarlanmıştır.*
   :exlabel:`ex_qlearning-batch-td-monte-carlo`

<!--en:c788c1fe-->
1. **Sonlanma gibi işlenen kesme.** Bir görev tek bir duruma ve tek bir eyleme sahiptir, her adımda $1$ ödül öder ve hiçbir zaman sonlanmaz. `FrozenLake-v1` ortamının $100$ adımdan sonra yaptığı gibi bir süre sınırı her epizodu $H$ adımdan sonra keser. Hatalı bir gerçekleştirim özyüklemeyi `terminated` yerine `terminated or truncated` ile maskeler.
    1. Sönümlenen adım büyüklükleriyle tahmin bir epizodun $H$ geçişi üzerindeki beklenen güncellemenin sıfırlandığı değere yakınsar. Bu değeri $\gamma$ ve $H$ cinsinden bir fonksiyon olarak bulun ve $\gamma = 0.95$ ile $H = 100$ değerlerinde doğru $1/(1 - \gamma)$ değeriyle karşılaştırın. Hatalı gerçekleştirim etkin olarak hangi iskonto faktörünü kullanır?
    1. Bunun yerine süre sınırının görevin bir parçası olduğunu, dolayısıyla getirinin gerçekten $H$ adımdan sonra bittiğini varsayın. Tek bir sayının durumun doğru değeri olamayacağını gösterin. :numref:`sec_mdp` içindeki problem :exref:`ex_mdp-time-limits` kapsamında olduğu gibi kalan $h$ adım sayısını duruma ekleyin. Her $(s, h)$ durumunun değerini bulun ve `terminated or truncated` maskesinin bu durumda doğru olduğunu gösterin.
   :exlabel:`ex_qlearning-truncation-termination`

<!--en:221a3720-->
1. **Açgözlü SARSA ve Q-öğrenmesi.** SARSA, :eqref:`eq_qlearning_sarsa` içinde olduğu gibi :eqref:`eq_td_error` içindeki maksimumu davranış politikasının $s'$ durumunda seçtiği $a'$ eyleminin değeriyle değiştirir. Bir gerçekleştirim $Q(s, a)$ değerini güncellemeden önce $a'$ eylemini seçer ve ardından sonraki adımda $a'$ eylemini alır. Her iki yöntemin de mevcut tabloları üzerinde eylemleri açgözlü biçimde seçtiğini ve eşitlikleri aynı sabit kuralla bozduğunu varsayın. Bu durumda SARSA ve Q-öğrenmesi aynı eylem seçimlerini ve aynı güncellemeleri yapan aynı algoritma mıdır? Farklılarsa sakin gölün bir geçişini ve iki yöntemin sonraki adımda farklı eylemler seçtiği tablo değerlerini kurun.

    *Richard S. Sutton ve Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Alıştırma 6.12'den uyarlanmıştır.*
   :exlabel:`ex_qlearning-greedy-sarsa`

<!--en:61ee3bbd-->
1. [code] **Çift örnekleme karşıt örneği.** ● Durum başına tek eylemli üç durumlu bir MDP kurun. $s$ durumundan eylem $0$ ödül verir ve her biri $1/2$ olasılıkla $u_1$ veya $u_2$ durumuna geçer. $u_1$ durumundan $1$ ödül verip sonlanır; $u_2$ durumundan $0$ ödül verip sonlanır. Üç eleman için $Q(s)$, $Q(u_1)$ ve $Q(u_2)$ yazın.
    1. Örneklenmiş :eqref:`q_learning_optimization_problem` amacının bir teriminin tabloya göre türevini alın. Hangi elemanların türevi sıfırdan farklıdır ve yarı gradyan :eqref:`eq_td_error` güncellemesi bu türevlerden hangisini atar?
    1. Üç eleman için $Q^*$ değerlerini yazın.
    1. Üç çift üzerinde tekdüze $d$ ile :eqref:`eq_double_sampling` kitle amacını açık olarak yazın ve $\gamma$ cinsinden bir fonksiyon olarak kapalı biçimde en aza indirin. Minimize edici $Q^*$ değerlerine göre hangi elemanları ve hangi yönde çarpıtır?
    1. Üç çifti eşit sıklıkta ziyaret edin ve sönümlenen bir adım büyüklüğüyle hem yarı gradyan güncellemesini hem de (a) şıkkındaki tam türev üzerinde stokastik gradyan inişini çalıştırın. Her birinin (b) ve (c) şıklarında öngörülen noktaya yakınsadığını doğrulayın.
    1. $s$ durumuna yapılan her ziyaretin iki bağımsız ardıl üretmesi için ortamın $s$ durumuna sıfırlanabildiğini varsayın. Bunlardan birini hedefte ve diğerini (a) şıkkındaki türevde kullanın. Ortaya çıkan stokastik gradyanın karesel Bellman artığının gradyanı için yansız olduğunu gösterin ve benzetimle $Q^*$ değerine yakınsadığını doğrulayın.
   :exlabel:`ex_qlearning-double-sampling-counterexample`

<!--en:ab077ea7-->
1. [code] **Sonlu bütçe altında adım büyüklükleri.** ● Bu bölüm sabit bir adım büyüklüğünü, $n$ mevcut ziyaret dahil elemana yapılan ziyaretleri saymak üzere $c = 0.1$ ve $c = 1$ için $\alpha = 1/(1 + c\, n)$ çizelgeleriyle karşılaştırır. Analiz için bir elemanın aldığı hedefleri ortalaması $m$ ve varyansı $\sigma^2$ olan bağımsız çekilişler olarak ele alın.
    1. Sabit bir $\alpha$ için birçok güncellemeden sonra tahminin varyansını bulun. `mdp.P[0, a0]` dağılımından çekilen $s'$ ve bölümdeki `V_star` ile hedefleri $r + \gamma V^*(s')$ olarak alıp $Q(s_0, \textrm{left})$ için bunu $\alpha = 0.9$ noktasında hesaplayın ve ortaya çıkan standart sapmayı bölümün tam $0.180$ değeri etrafında yazdırdığı son sabit adımlı tahminlerin yayılımıyla karşılaştırın. Bu eleman için analizin hangi varsayımı başarısız olur ve yayılımın geri kalanı nereden gelir?
    1. $c = 1$ için $n$ ziyaretten sonraki tahmini başlangıç değerinin ve $n$ hedefin ağırlıklı toplamı olarak yazın. Sıfır ilklemesi hangi ağırlığı alır?
    1. Genel $c$ için $n$ ziyaretten sonra $k$. hedefin ağırlığını bir çarpım olarak yazın ve büyük $k \leq n$ için ağırlığın $k$ cinsinden $k^{1/c - 1}$ gibi büyüdüğünü göstermek üzere çarpımın logaritmasını bir integralle karşılaştırın. $c = 0.1$ seçimi erken, henüz yanlış tablodan hesaplanmış hedeflere nasıl davranır?
    1. Kaygan gölde her biri beş tohumla $c \in \{0.01, 0.03, 0.1, 0.3, 1\}$ değerlerini tarayın ve hem son $|\hat{Q}(s_0, \textrm{left}) - Q^*(s_0, \textrm{left})|$ hatasını hem de tüm elemanlar üzerindeki $\|\hat{Q} - Q^*\|_\infty$ sup-norm hatasını $c$ değerine karşı çizin. Eğrilerin şeklini (a) ve (c) şıklarıyla açıklayın. İki hata ölçütü aynı $c$ değerini seçer mi?
   :exlabel:`ex_qlearning-step-sizes`

<!--en:0467eb2c-->
1. [code] **Geri aktarımlar karşısında örnekler.** ● Kesin referans olarak `Q_star` tablosunu alın.
    1. Kaygan gölde `q_learning` fonksiyonunun her epizodundan sonra $\|\hat{Q} - Q^*\|_\infty$ değerini kaydedin ve `visits` çetelesinin saydığı ortam adımı sayısına karşı çizin. Aynı eksenlerde `d2l.value_iteration` fonksiyonunun $k$. yinelemesinin `mdp.backup` çıktısı olan $Q_k$ ile değer yinelemesinin hatasını tarama başına $64$ üzerinden Bellman geri aktarımı sayısına karşı çizin. Değer yinelemesinin $4000$ epizot sonrasında Q-öğrenmesinin ulaştığı hataya ulaşması için kaç geri aktarıma ihtiyacı vardır?
    1. `Counts(env)` üzerinde `q_learning` çalıştırın ve bölümde olduğu gibi $100$, $400$, $1000$ ve $4000$ epizot sonrasında `d2l.value_iteration` ile `learned_model` modelini çözün. Modelin eylem değerlerinin hatasını aynı ortam adımlarında grafiğe ekleyin. Modelin $4000$ epizot sonrasında Q-öğrenmesinin hatasına ulaşması için kaç ortam adımına ihtiyacı vardır ve modelin her çözümü kaç geri aktarıma mal olur?
    1. Değer yinelemesi model geri aktarımlarını, Q-öğrenmesi ortam adımlarını ve (b) şıkkındaki tahmini model her ikisini birden tüketir. Bir ortam adımının $b$ geri aktarım kadar hesaplamaya mal olduğunu varsayın. Ölçümlerinizi kullanarak üç yöntemden her birinin hangi $b$ aralığında $4000$ epizot sonrasındaki Q-öğrenmesi hatasına en düşük toplam maliyetle ulaştığını bulun. Geçiş çekirdeğini okuyamayan bir etmen için yöntemlerden hangileri kullanılabilir kalır?
   :exlabel:`ex_qlearning-samples-backups`

<!--en:631dde7a-->
1. [code] **İki durumlu bir görevde maksimizasyon yanlılığı.** ● Her epizot iki eylem sunan $s_0$ durumundan başlar: *sağ* $0$ ödülle sonlanır ve *sol* $0$ ödülle $s_1$ durumuna geçer. $s_1$ durumunda $m$ eylemin her biri $\mathcal{N}(-0.1, 1)$ dağılımından çekilen bir ödülle sonlanır; dolayısıyla *sol* bir hatadır. $\gamma = 1$, sabit $\alpha = 0.1$ adım büyüklüğü, sıfır başlangıç değerleri ve $\epsilon = 0.1$ ile `epsilon_greedy` kullanın.
    1. $m = 10$ için tablosal Q-öğrenmesini gerçekleştirin ve $300$ epizotluk $1000$ çalıştırma üzerinden ortalaması alınmış olarak $s_0$ durumunda *sol* seçen çalıştırmaların kesrini epizot indeksine karşı çizin. $Q^*$ üzerinde hareket eden $\epsilon$-açgözlü bir etmen hangi kesri gösterirdi?
    1. Çift Q-öğrenmesi :cite:`vanHasselt.2010` iki $Q_1$ ve $Q_2$ tablosu tutar, $Q_1 + Q_2$ üzerinde $\epsilon$-açgözlü davranır ve her geçişte yansız bir yazı tura atar. Tura geldiğinde
       $$Q_1(s, a) \leftarrow Q_1(s, a) + \alpha \big( r + \gamma\, Q_2(s', \mathrm{argmax}_{a'} Q_1(s', a')) - Q_1(s, a) \big),$$
       güncellemesini, yazı geldiğinde ise iki tablonun yer değiştirdiği aynı güncellemeyi uygular. Eğrisini grafiğe ekleyin.
    1. *Sol* üzerinden ulaşılabilen her ödül negatif bir ortalamaya sahiptir. Q-öğrenmesinin $Q(s_0, \textrm{left})$ tahmininin buna rağmen nasıl pozitif hale geldiğini açıklayın. $m = 1$ ve $m = 100$ için Q-öğrenmesi eğrisinin nasıl değişeceğini öngörün ve kontrol edin. $m = 100$ değerindeki etkinin hangi kısmı gürültülü tahminlerden ve hangi kısmı hiç denenmemiş eylemlerden kaynaklanır?

    *Richard S. Sutton ve Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Örnek 6.7'den uyarlanmıştır.*
   :exlabel:`ex_qlearning-maximization-bias`

<!--en:1eaf2b87-->
1. [code] **Uçurum kenarında SARSA ve Q-öğrenmesi.** ● `CliffWalking-v1` ortamında etmen sol alt köşeden sağ alt köşeye $4 \times 12$ boyutlu bir ızgarayı geçer. Her adım $-1$ maliyetlidir ve alt kenar boyunca uzanan uçuruma atılan bir adım $-100$ maliyete yol açıp etmeni başlangıca geri döndürür. $\gamma = 1$, sabit $\alpha = 0.5$ adım büyüklüğü ve sabit bir $\epsilon = 0.1$ kullanın.
    1. Güncellemeden önce `d2l.epsilon_greedy` ile sonraki $a'$ eylemini seçen, bunu :eqref:`eq_qlearning_sarsa` hedefinde kullanan ve ardından o eylemi alan bir `q_learning` kopyası olan `sarsa` fonksiyonunu yazın. Her iki yöntemi de on tohum üzerinde $500$ epizot boyunca eğitin ve epizot başına getiriyi çizin.
    1. Başlangıçtan itibaren her son tablonun açgözlü politikasını izleyin. Her yöntem hangi yolu öğrenir ve bu yol ne kadar uzundur? Öğrenirken hangi yöntem daha fazla ödül toplar ve iki yanıt neden birbirinden farklıdır?
    1. Eğitim boyunca $\epsilon$ değerinin sıfıra düşmesine izin verin. Öğrenilen iki yola ne olur ve limitte her yöntem hangi değerleri öğrenir?

    *Richard S. Sutton ve Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Örnek 6.6'dan uyarlanmıştır.*
   :exlabel:`ex_qlearning-cliff-walking`

<!--en:f8c6172a-->
[Tartışmalar](https://d2l.discourse.group/t/36797)

<!--en:356fdf80-->
Zamansal Fark Öğrenmesi<br>**örneklenmiş geri aktarımlar · Q-öğrenmesi ve SARSA · çift örnekleme yanlılığı · Robbins-Monro adım büyüklükleri · maksimizasyon yanlılığı · belirlilik eşdeğerli planlama**

<!--en:2f1f4b17-->
::: {.slide title="P Geçiş Tablosu Olmadan Eylem Seçmeyi Öğrenme"}

<!--en:b0445376-->
[Motivasyon ve Zihinsel Model]{.kicker}

<!--en:0ab460ad-->
Dinamik programlama bilinen $P(s' \mid s, a)$ tensörünü kullanarak olası tüm kaymalar üzerinden toplama yaparken, bilinmeyen bir göle bırakılan bir etmen adım başına yalnızca gerçekleşen tek bir geçiş gözlemler:

<!--en:13ec2826-->
- **Tek örnek gerçekliği:** Hücre 9'da *aşağı* komutu vermek 8, 13 ve 10 numaralı hücreler üzerindeki tam $(1/3, 1/3, 1/3)$ dağılımını değil, ortamdan tek bir $(r, s')$ çekilişini verir.

<!--en:fe810973-->
- **Stokastik yaklaşıklama:** Sutton (1988) ve Watkins (1989) Bellman geri aktarımındaki tam beklentiyi gözlemlenen tek bir ardılla değiştirdi ve ona doğru sönümlenmiş küçük bir $\alpha$ adımı attı.

<!--en:d826ecad-->
::: {.slide title="Modelsiz Denetim Neden Q Eylem Değerlerini Öğrenir?"}

<!--en:1825611e-->
[Durum Değerleri ve Eylem Değerleri]{.kicker}

<!--en:498c3c69-->
- **$V^*(s)$ neden örneklenemez:** $\max_a \mathbb{E}_{s'}[r + \gamma V(s')]$ ifadesinde $\max_a$ beklentinin *dışında* durur.

<!--en:28382a73-->
- **$Q^*(s, a)$ neden örneklenebilir:** Sabit $(s, a)$ için $\mathbb{E}_{s'}$ beklentisi $\max_{a'} Q(s', a')$ işleminin *dışında* durur ve $r + \gamma \max_{a'} Q(s', a')$ büyüklüğünü $(\mathcal{T}Q)(s, a)$ değerinin yansız bir örneği yapar.

<!--en:fafe2110-->
::: {.slide title="Tam Bellman Geri Aktarımlarından Örneklenmiş Hedeflere"}

<!--en:ecb9103a-->
[Q-Öğrenmesi Geri Aktarımı]{.kicker}

<!--en:0ba3b488-->
Panel (c) ile Panel (d) karşılaştırması, Q-öğrenmesinin sonraki $s'$ durumundaki açgözlü maksimizasyonu korurken ortam ortalamasını gözlemlenen tek geçişle nasıl değiştirdiğini gösterir:

<!--en:6aa19915-->
- **Zamansal fark (TD) hatası $\delta_t$:** Tek adımlık özyüklemeli $y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$ hedefi ile mevcut $Q(s_t, a_t)$ tahmini arasındaki uyuşmazlığı ölçer.

<!--en:c732830b-->
::: {.slide title="Özyükleme ve Monte Carlo Tahmini"}

<!--en:eb86dc8c-->
[Değer Hedeflerinde Yanlılık-Varyans Ödünleşimi]{.kicker}

<!--en:b7bc5ff4-->
- **Monte Carlo hedefi ($R_t = \sum_{k \geq 0} \gamma^k r_{t+k}$):** Epizot sonlanana kadar beklemelidir; davranış değeri $Q^{\pi_e}$ için yansızdır ama tüm epizot kuyruğu boyunca yüksek geçiş varyansı biriktirir.

<!--en:6f880448-->
- **Tek adımlık TD hedefi ($y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$):** Düşük tek adım varyansıyla her tekil geçişten sonra çevrim içi güncellenir ve politika dışı biçimde $Q^*$ tahmin ederken kuyruk gürültüsünü mevcut tablo yanlılığıyla takas eder.

<!--en:c7041c83-->
::: {.slide title="Ziyaretler Boyunca Geriye Doğru Değer Akışını İzleme"}

<!--en:5111126b-->
[Elle Çözümlü Hesaplama]{.kicker}

<!--en:c1eba7bf-->
- **İlk hedef girişi ($14 \xrightarrow{\textrm{right}} 15$):** Sonlandırıcı $y = 1$ hedefi $Q(14, \textrm{right}) \leftarrow 0.500$ günceller.

<!--en:7076647d-->
- **14'e adım ($13 \xrightarrow{\textrm{right}} 14$):** $y = 0.95(0.500) = 0.475$ özyükleyerek $Q(13, \textrm{right}) \leftarrow 0.238$ atar.

<!--en:cefdc94f-->
- **Ziyaret edilmemiş 10'a kayma ($14 \xrightarrow{\textrm{right}} 10$):** $y = 0$ hedefi $Q(14, \textrm{right}) \leftarrow 0.250$ değerine çekerek $\alpha_n$ büyüklüğünün neden sönümlenmesi gerektiğini gösterir.

<!--en:1f050bb8-->
::: {.slide title="Q-Öğrenmesi Neden En Küçük Kareler Değil Yarı Gradyandır?"}

<!--en:d229612b-->
[Çift Örnekleme Problemi]{.kicker}

<!--en:9733aff9-->
- **$\delta^2$ üzerinde tam gradyan neden başarısız olur (Baird, 1995):** Ampirik $\delta_i^2$ büyüklüğünü en aza indirmek $\textrm{Var}(y \mid s, a)$ geçiş varyansını cezalandırarak stokastik dal değerlerini $Q(u_1), Q(u_2)$ birbirine doğru çeker.

<!--en:bff111d8-->
- **Yarı gradyan çözümü:** $\mathbb{E}[\delta \mid s, a] = (\mathcal{T}Q)(s, a) - Q(s, a)$ eşitliğinin sağlanması için adım sırasında $y_i = r_i + \gamma \max_{a'} Q(s_i', a')$ hedefini sabit tutun.

<!--en:91a7e54a-->
::: {.slide title="Robbins-Monro Adım Büyüklükleri ve Yakınsama"}

<!--en:92092676-->
[Geçiş Gürültüsünü Ortalamayla Giderme]{.kicker}

<!--en:d74843d6-->
$(s, a)$ çiftine yapılan $n$. ziyarette $\alpha_n = 1/n$ seçmek hedeflerin tam örneklem ortalamasını hesaplar; daha genel olarak Robbins ve Monro (1951) şu koşulları ister:

<!--en:d593e228-->
- **Asimptotik yakınsama teoremi (Watkins ve Dayan, 1992):** $\gamma < 1$ olan sonlu bir MDP'de her $(s, a)$ çifti sonsuz sık ziyaret edilirse ve $\alpha_n(s, a)$ Robbins-Monro koşullarını sağlarsa $1$ olasılıkla $Q_n \to Q^*$ yakınsar.

<!--en:9bf2ec86-->
- **$\alpha_n = 1/n$ seçiminin sonlu bütçe tuzağı:** Eşit ağırlıklandırma erken hedeflere ($Q$ hâlâ çoğunlukla sıfırken özyüklenen) geç hedeflerle aynı ağırlığı vererek $1/(1-\gamma)$ cinsinden üstel sayıda güncelleme gerektirir (Even-Dar ve Mansour, 2003).

<!--en:debee8b2-->
- **Polinom ağırlıklı varsayılan:** $\alpha_n = 1/(1 + 0.1\,n)$ çizelgemiz Robbins-Monro koşullarını sağlarken $k$. hedefi $\approx k^9$ ile orantılı ağırlıklandırarak erken sıfır hedeflerini hızla unutur.

<!--en:b0f73b5f-->
::: {.slide title="Özyüklemeleri Yalnızca Sonlanmada Maskeleme"}

<!--en:8f52446a-->
[Epizot Bitişlerini Doğru İşleme]{.kicker}

<!--en:a1f09f98-->
Bir adım $s'$ durumuna indiğinde fiziksel sonlanmada (`terminated=True`) $\max_{a'} Q(s', a')$ özyüklemesini sıfırlamalı ama saat kesmesinde (`truncated=True`) korumalıyız:

<!--en:0290dce9-->
- **Sonlandırıcı delikler ve hedef:** Gelecek getirileri sıfırdır, bu nedenle `(1 - terminated)` çarpanı `Q[s_next].max()` değerini maskeler.

<!--en:74bd13bc-->
- **100 adımlık süre sınırı:** Kaydı canlı buz üzerinde keser; `truncated` durumunda maskelemek 100. adım yakınındaki değerleri yanlış biçimde sıfıra sürerdi.

<!--en:c66251ee-->
::: {.slide title="Eşitlik Bozmalı Epsilon-Açgözlü Davranış Politikası"}

<!--en:1d01f36f-->
[Tüm Çiftlerin Denenmesini Sağlama]{.kicker}

<!--en:69ef0087-->
Açgözlü seçimin ziyaret edilmemiş bir sıfır tablosunda takılıp kalmasını veya olduğundan düşük tahmin edilen bir eylemi kalıcı olarak göz ardı etmesini önlemek için $\pi_e$ davranış politikası $\epsilon$ olasılıkla keşif yapar:

<!--en:2ae3818e-->
- **Rastgele eşitlik bozma neden vazgeçilmezdir:** Tümü sıfır olan bir tabloda `np.argmax` belirlenimci biçimde indeks `0` (*sol*) döndürürken eşitlikleri tekdüze bozmak $\epsilon$ küçük olduğunda bile keşif yapar.

<!--en:76759ca2-->
::: {.slide title="Tablosal Q-Öğrenmesi Eğitim Döngüsü"}

<!--en:908271a0-->
[NumPy Gerçekleştirimi]{.kicker}

<!--en:fcfdcd06-->
`q_learning` eğitimin ilk yarısında $\epsilon$ değerini $1.0$'dan $0.05$'e doğrusal olarak sönümler ve her çiftin adım büyüklüğünü `visits[s, a]` ziyaret sayısıyla ölçeklendirir:

<!--en:30342af8-->
- **Saf indeks aritmetiği:** Her ortam adımı yalnızca `(s, a, r, s_next, terminated)` kullanarak $O(|\mathcal{A}|)$ zamanda tek bir `Q[s, a]` tablo elemanını günceller.

<!--en:46ea1a8f-->
::: {.slide title="Eğitim Eğrisi Neden 0.50 Yakınında Platoya Ulaşır?"}

<!--en:2b4e4bb4-->
[Davranış Getirisi ve Açgözlü Değerlendirme]{.kicker}

<!--en:4e6e9d05-->
Kaygan FrozenLake üzerinde $4{,}000$ epizotluk 5 tohum boyunca eğitim getirilerinin 200 epizotluk hareketli ortalaması tırmanır ve $0.50$ yakınında yataylaşır:

<!--en:ded4fb6a-->
- **Eğrinin gerçekte ölçtüğü şey:** Eğitim getirileri, $2{,}000$. epizottan sonra bile yirmi adımda bir ($\epsilon = 0.05$) rastgele bir eylem alan $\pi_e$ *davranış politikasını* notlandırır.

<!--en:c3220adb-->
- **Keşif vergisi:** Tam en iyi $\pi^*$ politikası bile $\epsilon = 0.05$ oranında rastgele davranmaya zorlandığında 100 adımlık başarı oranının **$73.0\%$ değerinden $53.7\%$ değerine** düştüğünü görür.

<!--en:0a8bd8c1-->
::: {.slide title="Öğrenilen Tabloları Tam V* ve Q* Karşısında Notlandırma"}

<!--en:7d16f0b2-->
[Tam Model Değerlendirmesi]{.kicker}

<!--en:12205e5f-->
Öğrenilen $\mathrm{argmax}_a \hat{Q}(s, a)$ açgözlü politikalarını $\epsilon = 0$ ile tam politika değerlendirmesi üzerinden incelemek her tohumun en iyi bir politikayı geri elde ettiğini ortaya koyar:

<!--en:4a420ff4-->
- **Sıfır açgözlü pişmanlık:** Her tohum ortanca $\approx 96{,}000$ ortam adımından sonra $Q^*$ altında $0.000$ pişmanlığa ve tam **$73.0\%$** başarı oranına ulaşır.

<!--en:f5b9cabf-->
- **Asimetrik hata:** $\max_a \hat{Q}(s, a)$ durum değerleri $V^*$ ile $0.03$ içinde eşleşirken en iyi altı eylem elemanları yalnızca rastgele keşif adımları sırasında ziyaret edildikleri için daha büyük hataya ($0.05$–$0.17$) sahiptir.

<!--en:f11a23a3-->
::: {.slide title="Öğrenilen Q-Tablosu ve Tam Değer Yinelemesi"}

<!--en:775e9956-->
[Açgözlü Politikayı Görselleştirme]{.kicker}

<!--en:0263a7de-->
Tohum 0'ın öğrenilen $\max_a \hat{Q}(s, a)$ değerlerini ve açgözlü komutlarını tam değer yinelemesiyle karşılaştırmak kayma duyarlı stratejiyi doğrular:

<!--en:7e587962-->
- **Hücre 6'da tam eşitlik çözümü:** Değer yinelemesi hücre 6'da *sol* (`<`) seçmişken tohum 0 *sağ* (`>`) komutu verir; her iki eylem de özdeş $Q^*(6, \textrm{left}) = Q^*(6, \textrm{right})$ değerine ve $1/3$ delik riskine sahiptir.

<!--en:2ec0fa29-->
::: {.slide title="Sakin ve Kaygan Buzda Adım Büyüklüğü Çizelgeleri" layout="tight"}

<!--en:6ba35433-->
[Sonlu Bütçe Yakınsama Dinamikleri]{.kicker}

<!--en:f553becf-->
Belirlenimci sakin buzda hedeflerin geçiş varyansı sıfır olduğundan sabit $\alpha = 0.9$ gölü $3{,}500$ adımda çözer; kaygan buzda ise $Q(s_0, \textrm{left})$ değerini $Q^*(s_0, \textrm{left}) = 0.180$ karşısında izlemek üç çizelgeyi birbirinden ayırır:

<!--en:05564744-->
- **Sabit $\alpha = 0.9$:** Hiçbir zaman durulmaz, tekil kaymalar geldikçe $0.05$ ile $0.25+$ arasında şiddetle salınır.

<!--en:f1846d16-->
- **Örneklem ortalaması $1/(1+n)$:** Erken sıfır hedefleri tam $1/n$ ağırlığını koruduğu için $0.03$ altında sıkışıp kalır.

<!--en:439d7d74-->
- **Varsayılan $1/(1+0.1n)$:** Erken sıfırları unutacak kadar yavaş sönümlenir ve $0.180$ yakınında karar kılar.

<!--en:39b3f45a-->
::: {.slide title="Politika Dışı Q-Öğrenmesi ve Politika İçi SARSA"}

<!--en:1e9febfa-->
[Hedef Politika ve Davranış Politikası]{.kicker}

<!--en:39bc8a82-->
- **Politika dışı (Q-öğrenmesi):** $(s, a, r, s')$ geçişini hangi davranış politikası üretmiş olursa olsun açgözlü hedef politika için $Q^*$ öğrenir.

<!--en:41d76097-->
- **Politika içi (SARSA):** Bir sonraki adımda fiilen alınan $a' \sim \pi_e(\cdot \mid s')$ eyleminden özyükleme yaparak $Q^{\pi_e}$ değerine yakınsar.

<!--en:a95a8b96-->
::: {.slide title="Maksimizasyon Yanlılığı ve Çift Q-Öğrenmesi"}

<!--en:a0420b05-->
[Gürültülü Maksimumlar Neden Hedefi Aşar?]{.kicker}

<!--en:6445e5cf-->
Yukarıdaki $Q(s_0, \textrm{left})$ adım büyüklüğü izinde sıfırdan yapılan tam geri aktarımlar $0.180$ değerine alttan monoton biçimde yaklaşırken Q-öğrenmesi 500 ile 1500. epizotlar arasında $0.22$–$0.33$ aralığına taşar:

<!--en:d0e3f35c-->
- **$\max$ üzerinde Jensen eşitsizliği:** Gürültülü tahminler üzerinde maksimum almak o an pozitif tahmin hatasına sahip olan eylemi seçerek özyüklenen her hedefi yukarı yönlü yanlı kılar.

<!--en:2faf54a9-->
- **Çift Q-öğrenmesi (van Hasselt, 2010):** İki bağımsız $\hat{Q}_A$ ve $\hat{Q}_B$ tablosu tutar; $a^* = \mathrm{argmax}_{a'} \hat{Q}_A(s', a')$ seçimi için $\hat{Q}_A$ tablosunu ve hedefini değerlendirmek için $\hat{Q}_B(s', a^*)$ değerini kullanarak yukarı yönlü maksimizasyon yanlılığını ortadan kaldırır.

<!--en:f9a73ce6-->
::: {.slide title="Öğrenilmiş Bir Modelde Belirlilik Eşdeğerli Planlama"}

<!--en:afa21842-->
[Örneklem Verimliliği: Modelsiz ve Model Tabanlı]{.kicker}

<!--en:5290c04b-->
Her $(s, a, r, s')$ geçişini tek bir TD adımından sonra atmak yerine ampirik $N(s, a, s')$ geçiş sayılarını $\hat{P}(s' \mid s, a) = N(s, a, s')/N(s, a)$ içinde çeteleyebilir ve $(\hat{P}, \hat{r})$ üzerinde değer yinelemesi çalıştırabiliriz:

<!--en:5cac4c79-->
- **Küresel ve yerel yayılım:** 500 epizotta ($\approx 10{,}000$ adım), değer yinelemesi ödülleri kaydedilen tüm geçişler boyunca aynı anda taradığından $\hat{P}$ içinde planlama Q-öğrenmesinin $48.6\%$ oranına karşılık $63.9\%$ ortanca başarı oranına ulaşır.

<!--en:7cd8a964-->
::: {.slide title="Kavram Kontrolü: Zamansal Fark Denetimi"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:9da0f1b0-->
TD güncellemeleri, adım büyüklükleri ve ampirik modeller hakkındaki anlayışınızı sınayın:

<!--en:d5a2d7fa-->
1. **Elle TD güncellemesi:** $Q(14, \textrm{right}) = 0.25$ olduğunu ve bir sonraki ziyarette *sağ* komutunun sonlandırıcı hedefe ($r = 1$) kaydığını varsayın. $\alpha = 0.5$ ile $\delta$ TD hatası ve güncellenen eleman nedir?

<!--en:9c0deb6d-->
2. **Robbins-Monro koşulları:** $\alpha_n = 1/(1 + n)$ çizelgesi Robbins-Monro yakınsama teoremini sağladığı halde kaygan FrozenLake üzerinde $4{,}000$ epizot sonrasında neden düşük başarım gösterir?

<!--en:7f8b737e-->
3. **Model tabanlı tuzak:** Belirlilik eşdeğerli planlamada ampirik $\hat{P}$ çekirdeği yalnızca bir kez denenmiş ve tesadüfen bir deliğe kaymış bir $(s, a)$ durum-eylem çifti hakkında ne varsayar?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:a6beb8c3-->
1. Hedef sonlandırıcı olduğundan hedef $y = 1.0$, TD hatası $\delta = 1.0 - 0.25 = +0.75$ ve $Q(14, \textrm{right}) \leftarrow 0.25 + 0.5(0.75) = 0.625$ olur.

<!--en:ba413a81-->
2. $\alpha_n = 1/(1+n)$ tüm hedefleri eşit ağırlıklandırır ($1/n$ örneklem ortalaması); erken hedefler tümü sıfır olan bir tablodan özyüklendiği için bu sıfırları temizlemek $1/(1-\gamma) = 20$ cinsinden üstel sayıda ziyaret gerektirir.

<!--en:c37e56e5-->
3. $N(s, a) = 1$ iken $\hat{P}(\textrm{hole} \mid s, a) = 1/1 = 1.0$ olur; planlayıcı ampirik tahmine bütünüyle güvenir ve keşif yeni bir ziyareti zorlayana dek $(s, a)$ çiftine kesin bir delik gibi davranır.

<!--en:492b4da4-->
::: {.slide title="Özet: Modelsiz ve Model Tabanlı Tablosal Denetim"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:59a03092-->
| Yöntem | Hedef / güncelleme kuralı | Politika türü ve temel özellikler |

<!--en:1868d39f-->
| **Monte Carlo** | $Q(s_t, a_t) \leftarrow Q + \alpha(R_t - Q(s_t, a_t))$ | Yansız hedef; tüm epizot kuyruğu üzerinde yüksek varyans |

<!--en:b285a5c7-->
| **SARSA** | $Q(s, a) \leftarrow Q + \alpha(r + \gamma Q(s', a') - Q(s, a))$ | Politika içi TD; keşif riski dahil $Q^{\pi_e}$ öğrenir |

<!--en:7bc3bc82-->
| **Q-Öğrenmesi** | $Q(s, a) \leftarrow Q + \alpha(r + \gamma \max_{a'} Q(s', a') - Q(s, a))$ | Politika dışı yarı gradyan TD; Robbins-Monro altında $Q^*$ değerine yakınsar |

<!--en:e037837b-->
| **Çift Q-Öğrenmesi** | $y = r + \gamma Q_B(s', \mathrm{argmax}_{a'} Q_A(s', a'))$ | Maksimizasyon yanlılığını kaldırmak için eylem seçimini değerlendirmeden ayırır |

<!--en:d03f4730-->
| **Ampirik planlama** | $\hat{P} = N(s,a,s')/N(s,a)$ üzerinde $V = \mathcal{T}_{\hat{P}, \hat{r}} V$ çöz | Yüksek örneklem verimliliği; $O(|\mathcal{S}|^2|\mathcal{A}|)$ model belleği gerektirir |
