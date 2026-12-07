<!--en:9ab3c867-->
# Dinamik Programlama

<!--en:730c0ea3-->
Önceki bölüm donmuş gölü iki dizi ve bir iskonto olarak kağıda döktü ve bir soruyu açık bıraktı. Hücre 9'da etmeni hemen yanındaki deliğe kaydıramayan tek komut *aşağı* komutudur, ancak o da etmeni üç seferin ikisinde yana kaydırır. Bu güvenlik kaybedilen hamlelere değer mi? Sakin buzda karar verilecek hiçbir şey olmazdı: hedefe giden en kısa yol altı hamle sürer ve onu izlemek en iyisidir. Kaygan buzda ise en kısa yol deliklerin yanından geçer ve bir hücre kazandıran bir komut bir kaymada epizodu bitirebilir. Hangi komutun en iyi olduğu bir sonraki hücreden doğrudan okunamaz. Etmen oradan itibaren iyi davranmayı sürdürürse inebileceği her hücreden hâlâ ne kadar ödül bekleyebileceğine bağlıdır.

<!--en:c7da81f1-->
Richard Bellman 1950'lerde bu tür çok aşamalı kararları inceledi ve bir durumun *değeri* olan bu puanın yerel bir denklemi sağladığını buldu :cite:`BellmanDPBook`. Bir hücrenin değeri bir hamlenin ödülü artı o hamlenin götürdüğü hücrenin kaymalar üzerinden ortalaması alınmış iskontolu değeridir. Değerler tüm gelecek üzerinden tanımlanır, ancak her biri yalnızca komşularının değerlerine bağlıdır; dolayısıyla tek adımlık bir ileri bakışı tekrarlayarak tümü birlikte hesaplanabilir. Bellman bu yönteme *dinamik programlama* adını verdi. Yanıtları sonraki bölümlerdeki öğrenme yöntemlerinin yaklaşmaya çalıştığı tam yanıtlardır ve küçük bir problemde bu yöntemleri denetlememize olanak tanır.

<!--en:a05bff06-->
Bu bölüm sabit bir politika ve en iyi politika için değerleri tanımlar, Bellman denklemlerini türetir ve ne zaman durulacağını söyleyen bir kuralla birlikte ileri bakışı tekrarlamanın yakınsadığını gösterir. Kaygan gölde bulduğu politika en kısa yoldan yaklaşık on altı kat daha sık hedefe ulaşır ve dört hücrede hedeften uzağa yürür; nedenini hesaplıyoruz. Bölümün sonunda önceki bölümdeki yaklaşma bonusuna geri dönüyor ve en iyi politikaya ne yaptığını hesaplıyoruz. Buradaki her şey bilinen $P$ geçiş tablosunu okur.

<!--en:63c44335-->
## Değerler ve Bellman Denklemleri

<!--en:d1ffe34a-->
### Politikalar ve Değerler

<!--en:960b970d-->
:numref:`sec_mdp` eylemleri seçmeye yönelik herhangi bir kurala politika adını vermişti. Genel olarak bir $\pi(a \mid s)$ *politikası*, $s \in \mathcal{S}$ durumu verildiğinde $a \in \mathcal{A}$ eylemleri üzerinde koşullu bir dağılımdır: gölün bir hücresinde *sol*, *aşağı*, *sağ* ve *yukarı* olasılıkları $(0.4, 0.2, 0.1, 0.3)$ olabilir. $s$ durumundaki tüm dağılım için $\pi(\cdot \mid s)$ yazarız. *Belirlenimci* bir politika tüm olasılığını $\pi(s)$ olarak yazdığımız tek bir eyleme verir.

<!--en:e6a57176-->
Bir politikayı sabitleyin. $s_0$ durumundan başlayan bir etmen $a_t \sim \pi(\cdot \mid s_t)$ çeker, $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ durumuna geçer ve :numref:`sec_mdp` içindeki $\sum_t \gamma^t r(s_t, a_t)$ iskontolu getirisini toplar. Farklı çalıştırmalar farklı yörüngeler verdiğinden başlangıç durumunu ortalama getiriyle puanlarız:

<!--en:32a62b72-->
Bu, $\pi$ politikasının *değer fonksiyonudur*. Başlangıç durumu keyfi olduğundan $V^\pi$ her duruma bir sayı atar: oradan itibaren $\pi$ politikasını izleyen bir etmenin toplamayı bekleyebileceği ödül. Gölde tek ödül hedefe girmenin verdiği ödül olduğundan $V^\pi(s)$, her başarı hedefe girdiği $t$ adımı için $\gamma^t$ ile ağırlıklandırılmış olmak üzere $s$ durumundan hedefe ulaşma olasılığıdır.

<!--en:1acd58c0-->
Hücre 9'daki soru komutları karşılaştırırken $V^\pi$ bunların ortalamasını alır. *Eylem değeri* ilk eylemi sabitler ve sonrasında politikayı izler:

<!--en:c32989e7-->
İlk ödülü $a_0$ belirlediğinden toplam $t = 1$ adımından başlar: bir adım boyunca verilen eylemi alın, ardından sonsuza dek politikayı izleyin. Eylem değerinin politikanın kendi ilk eylemi üzerinden ortalamasını almak değeri geri verir:

<!--en:975432be-->
Dolayısıyla $V^\pi(s)$, $Q^\pi(s, \cdot)$ sayılarının ağırlıklı bir ortalamasıdır ve bunların en büyüğünü hiçbir zaman aşmaz: $\max_a Q^\pi(s, a) \geq V^\pi(s)$ olup eşitlik yalnızca politika tüm olasılığını maksimuma ulaşan eylemlere verdiğinde sağlanır. Bu bölümdeki her iyileştirme adımı bu eşitsizlikten başlar.

<!--en:75970310-->
### Beklenti Biçimi

<!--en:7b600de9-->
Değerler sonsuz toplamlarla tanımlanır, ancak Markov özelliği her birini komşularına bağlar. Bir yörüngeyi ilk geçişinden sonra ikiye bölün. İlk parça $a_0$ eylemini, $r(s_0, a_0)$ ödülünü ve sonraki $s_1$ durumunu içerir; geri kalanı ise $s_1$ durumundan başlayan bir yörüngedir. Markov özelliği uyarınca geri kalanın beklenen getirisi geçmişe yalnızca $s_1$ üzerinden bağlıdır ve $V^\pi(s_1)$ değerine eşittir. Bu nedenle $s_0$ noktasındaki değer beklenen anlık ödül artı sonraki durumun iskontolu beklenen değeridir:

<!--en:49fd169b-->
Dıştaki beklenti politikanın $a_0$ seçimi üzerinden, içteki beklenti ise bu eylem verildiğinde ortamın sonraki $s_1$ durumu üzerinden ortalama alır. Sonlu durum ve eylem uzayları için beklentiler birer toplamdır:

<!--en:18d825df-->
İlk eylem üzerine de koşullandırmak eylem değeri için buna karşılık gelen denklemi verir:

<!--en:2db2357b-->
Bunlara *Bellman beklenti denklemleri* denir. Sabit bir politika için :eqref:`eq_dynamic_programming_val`, $|\mathcal{S}|$ adet $V^\pi(s)$ bilinmeyeninde $|\mathcal{S}|$ doğrusal denklemden oluşan bir sistemdir: sonsuz ufuk özyinelemenin içinde kaybolur.

<!--en:a2ff5392-->
Gölün bir hücresi bunun ne tür bir sistem olduğunu gösterir. Hedefin yanındaki hücre 14'te *aşağı* komutu veren bir politikayı ele alın. *Aşağı* alt duvara çarparak etmeni hücre 14'te bırakır ve iki kayma onu sola hücre 13'e veya bir ödül ödeyen sağdaki hedefe taşır. Her sonuç $1/3$ olasılığa sahiptir ve terminal bir durum olan hedefin değeri sıfırdır; dolayısıyla hücre 14'te :eqref:`eq_dynamic_programming_val` şu biçimi alır:

<!--en:b6e924d6-->
Bir kayma etmeni bulunduğu yerde bırakabildiğinden bilinmeyen $V^\pi(14)$ her iki tarafta da görünür ve $V^\pi(13)$ de aralarında hücre 14'ün bulunduğu kendi komşularına bağlıdır. Bir oyun ağacında değerler yapraklardan köke doğru her seferinde bir tane olmak üzere doldurulabilirdi. Kaygan göl ise döngülere sahiptir ve denklemleri birlikte çözülmelidir: tek bir doğrusal sistem olarak ya da bir tahminden başlayıp sağ tarafı tekrar tekrar uygulayarak. Her iki yol da aşağıda karşımıza çıkar.

<!--en:8af570d1-->
Yukarıdaki her sağ taraf bir durum-eylem çifti için aynı köşeli parantezi hesaplar: anlık ödül artı sonraki durumun iskontolu beklenen değeri. Tek adımlık bu ileri bakışa değerleri ardıllardan duruma geri taşıdığı için *geri aktarım* denir. :numref:`sec_mdp` içindeki `TabularMDP` dizileri üzerinde tüm durum-eylem çiftlerinin geri aktarımları, `P[s, a, s']` dizisinin son eksenini bir `V` değer vektörüyle daraltan tek bir matris çarpımıdır. Bunu sınıfa $(s, a)$ ile indekslenen parantez değerleri dizisini döndüren `backup` metodu olarak ekliyoruz:

<!--en:2e4fbddf-->
### Optimalite Denklemi

<!--en:3d871996-->
*En iyi* bir politika değeri maksimize eder. İlke olarak en iyi politika başlangıç durumuna bağlı olabilir, epizodun tüm geçmişine bakabilir veya rastgele seçim yapabilir. İskontolu sonlu bir MDP için :numref:`sec_mdp` içinde belirtildiği gibi bunların hiçbirine gerek yoktur:

<!--en:36afc271-->
**Önerme (düzgün en iyi bir politika vardır).** *$0 \leq \gamma < 1$ iskontolu sonlu bir MDP'de aynı anda her durumda en iyi olan belirlenimci ve durağan bir $\pi^*$ politikası vardır: stokastik politikalar ve geçmişe bağlı politikalar dahil olmak üzere tüm $s \in \mathcal{S}$ durumları ve tüm $\pi$ politikaları için $V^{\pi^*}(s) \geq V^\pi(s)$ eşitsizliği sağlanır* :cite:`Puterman.1994`.

<!--en:e865eeec-->
Geçmişe bağlı bir politikanın değeri aynı beklenen getiriyle tanımlanır. $V^* \equiv V^{\pi^*}$ ve $Q^* \equiv Q^{\pi^*}$ yazıyor ve $V^*$ fonksiyonunun hangi denklemi sağladığını soruyoruz. İki karşılaştırma yanıtı verir. İlk olarak $\pi^*$ beklenti denklemi $V^*(s)$ değerinin $a = \pi^*(s)$ eylemine ait $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^*(s')$ parantezine eşit olduğunu söyler; dolayısıyla $V^*(s)$ en büyük parantezi aşamaz. İkinci olarak $s$ durumunda bir kez herhangi bir $a$ eylemini alıp sonrasında $\pi^*$ politikasını izleyen bir politika $a$ parantezine eşit değere sahiptir; önerme uyarınca hiçbir politika $\pi^*$ politikasını geçemediğinden hiçbir parantez $V^*(s)$ değerini aşamaz. Bu iki karşılaştırma birlikte $V^*(s)$ değerinin en büyük parantez olduğunu söyler:

<!--en:6dd0deb2-->
Bu, *Bellman optimalite denklemidir* :cite:`BellmanDPPaper,BellmanDPBook`. Sözle ifade edersek en iyi oyun altında bir durumun değeri, en iyi ilk hamlenin ardından o hamlenin götürdüğü her yerden en iyi oyunun sürdürülmesinin değeridir. Beklenti biçiminin aksine denklem hiçbir politikadan söz etmez: bilinmeyen $V^*$ tablosunda bir denklemdir ve maksimum nedeniyle doğrusal değildir. İlk karşılaştırma ayrıca $\pi^*(s)$ eyleminin maksimuma ulaştığını gösterir. Dolayısıyla $V^*$ verildiğinde modelle yapılan tek bir ileri bakışla en iyi bir eylem bulunur:

<!--en:d7ccc7ef-->
:eqref:`eq_bellman_optimality` bağıntısının eylem değeri sürümü parantezin içine $V^*(s') = \max_{a'} Q^*(s', a')$ yerleştirilerek elde edilir:

<!--en:ea432ab6-->
İki biçim politika çıkarımının neye ihtiyaç duyduğu bakımından ayrılır. $Q^*$ üzerinden en iyi eylem hiçbir model gerektirmeden $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$ ile bulunurken, :eqref:`eq_optimal_policy` üzerinden $V^*$ içinden çıkarım yapmak $P$ ve $r$ gerektirir. Model bilinmez hale gelir gelmez bu fark önem kazanır. Model bilindiğinde :eqref:`eq_optimal_policy` içindeki tek adımlık ileri bakış birçok adıma da genişletilebilir. Masa oyunları oynayan programlar model olarak oyunun kurallarıyla :cite:`Silver.Hubert.Schrittwieser.ea.2018` veya öğrendikleri bir modelle :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020` birçok hamle ilerisini arar.

<!--en:f667fe8f-->
### Geri Aktarım Diyagramları

<!--en:72553858-->
Dört denklem tek bir yapıyı paylaşır: bir kökteki değer kendisinden bir adım aşağıdaki değerlerden birleştirilir. :numref:`fig_rl_backups` bunları yan yana çizer. Son diyagram model olmadan bir öğrenicinin ne yapması gerektiğini gösterir: ortamın sonraki durumları üzerinden ortalama alamadığından gözlemlediği tek geçişi kullanır.

<!--en:8a29f13b-->
![Geri aktarım diyagramları. İçi boş daireler durumlar, içi dolu noktalar durum-eylem çiftleridir ve her diyagram kökteki değerin bir adım altındaki değerlerden nasıl birleştirildiğini gösterir. Soldan sağa: (a) değer fonksiyonu politikanın eylemleri ve ortamın sonraki durumları üzerinden ortalama alır; (b) eylem-değer fonksiyonu ilk eylemi sabitler ve sonrasında ortalama alır; (c) optimalite operatörü eylemler üzerindeki ortalamayı yay olarak çizilen maksimumla değiştirir; (d) örneklenmiş bir geri aktarım ortamın ortalamasını alamadığından maviyle çizilen gözlemlenmiş tek geçişi kullanır ve sonraki durumdaki maksimumu korur.](../img/mdl-rl-backups.svg)

<!--en:f7a40e5e-->
## Değer Yinelemesi

<!--en:df8e6716-->
:numref:`sec_mdp` içindeki kaygan gölü, yazdırma sırasında her eyleme karşılık gelen birer ok simgesiyle birlikte $\gamma = 0.95$ seçilmiş bir `TabularMDP` nesnesi olarak yüklüyoruz:

<!--en:23685785-->
### Algoritma

<!--en:a4600db9-->
Optimalite denklemi $V^*$ tablosunu yalnızca örtük biçimde tanımlar. Bunu hesaplamak için :eqref:`eq_bellman_optimality` sağ tarafını bir gönderim olarak okuyalım: *Bellman optimalite operatörü* $\mathcal{T}$, herhangi bir $V: \mathcal{S} \to \mathbb{R}$ tablosunu alır ve en iyi köşeli parantez değerlerinden oluşan tabloyu döndürür:

<!--en:29325f5a-->
Optimalite denklemi $V^* = \mathcal{T}V^*$ olduğunu söyler: en iyi değer fonksiyonu, $\mathcal{T}$ operatörünün bir *sabit noktasıdır*. Bir sabit nokta aramanın en yalın yolu gönderimi tekrar tekrar uygulamaktır. $V_0 = 0$ değerinden başlayıp şu taramayı yapalım:

<!--en:86594dc2-->
yani $V_{k+1} = \mathcal{T}V_k$. Bu yöntem *değer yinelemesidir* :cite:`BellmanDPBook`. Her tarama, durum-eylem çifti başına bir geri aktarım yapar ve durum başına en iyisini tutar. `backup` tüm köşeli parantez ifadelerini tek seferde hesapladığı için kodda bir tarama tek satırdır. Değerlerin nasıl hareket ettiğini izleyebilmemiz için fonksiyon tüm ara yinelemeleri döndürür:

<!--en:829ba9f6-->
Bu ara tablolar, $V^*$ değerine giden yoldaki basamaklardan fazlasıdır; her biri kendi başına anlamlı bir soruyu yanıtlar. Etmenin hareket etmek için yalnızca $k$ adımı kaldığını ve sonrasında hiçbir ödeme yapılmadığını varsayalım. Hiç adımı kalmadığında hiçbir şey toplayamaz; bu $V_0 = 0$ demektir. Tek bir adımı kaldığında yapabileceği en iyi şey en büyük beklenen anlık ödül olan $\mathcal{T}V_0$ değerini almaktır ve tümevarımla $V_k = \mathcal{T}V_{k-1}$, $k$ adım boyunca elde edilebilecek en iyi beklenen getiridir. Buna *sonlu ufuklu* dinamik programlama denir. $H$ adım sonra sona eren bir problem sondan başa doğru çözülür: $V_t$, $t$ adımından itibaren en iyi getiriyi gösteriyorsa $V_H = 0$ (veya ödeniyorsa terminal ödül) ve $V_t = \mathcal{T}V_{t+1}$ olur. Durağan duruma kıyasla tek bir şey değişir: değer yalnızca duruma değil zamana da bağlıdır ve en iyi eylem için de aynısı geçerlidir; uzun vadede en iyi olan güvenli bir dolambaçlı yol, geriye az adım kaldığında seçilmeye değmeyebilir. :numref:`sec_optimal_control` içindeki denetim problemleri bu geriye doğru biçimde çözülür.

<!--en:abc63e25-->
### Durgun Buz

<!--en:e5fe5e44-->
En küçük örnek, her komutun tam olarak söyleneni yaptığı kaymasız göldür. Hedefin ödülü hedefe girilen hamlede ödendiği için hedefe bir hamle uzaklıktaki bir hücrenin değeri 1 olur. İki hamle uzaktaki bir hücrenin değeri $\gamma$ olur, çünkü en iyi hamlesi bir adım sonra değeri 1 olan bir hücreye ulaşır. Genel olarak deliklerin etrafından en kısa rotası $j$ hamle süren bir hücrenin değeri $V^*(s) = \gamma^{j-1}$ olur. $V_0 = 0$ noktasından başlayan değer yinelemesi bu değerleri her seferinde bir halka genişleterek bulur. $k$. taramadan sonra hedefe en çok $k$ hamle uzaklıktaki hücreler sıfırdan farklı ve nihai değerlerini almış olur; diğerleri ise hâlâ sıfırdır. :numref:`fig_rl_value_wavefront` ilk altı taramayı gösterir.

<!--en:33a1636c-->
![Değerleri kapalı biçime sahip durgun FrozenLake üzerinde değer yinelemesi. $k$. tarama hedefe $k$ hamle mesafedeki hücrelere ulaşır (turuncu çerçeve yeni ulaşılan hücreleri işaretler) ve hedeften $j$ hamle uzaktaki bir hücrenin değeri $\gamma^{j-1}$ olur. Başlangıç hücresi altı hamle uzakta olduğundan tahmini beş tarama boyunca sıfırda kalır ve altıncı taramadan itibaren $\gamma^5 = 0.774$ değerine eşitlenir.](../img/mdl-rl-value-wavefront.svg)

<!--en:ba1678be-->
Aşağıdaki hücre durgun göl üzerinde on tarama çalıştırır, her taramadan sonra sıfırdan farklı değere sahip hücreleri sayar ve :eqref:`eq_optimal_policy` uyarınca `shortest` açgözlü politikasını çıkarır:

<!--en:93d99de8-->
Sayım 1, 3, 5, 7, 10, 11 şeklinde artar ve ardından hedef dışındaki donmuş hücrelerin sayısı olan 11 değerinde sabit kalır. Altı taramadan sonra her değer nihai halini alır ve başlangıç hücresi $\gamma^5 = 0.774$ değerini tutar. Durgun buz üzerinde değer yinelemesi bir en kısa yol algoritmasıdır: değerler hedeften geriye doğru tarama başına bir hamle ilerler. Bunun `shortest` açgözlü politikası her hücreden en kısa rota boyunca ilerler. Hücre 0 ve hücre 9'da iki hamle eşit kısalıktadır ve `argmax` bunlardan ilki olan *aşağı* yönünü seçer.

<!--en:899a5917-->
Kaymalar tek bir şeyi değiştirir. Bir kayma etmeni geldiği hücreye geri taşıyabilir ya da yukarıdaki hücre 14'te olduğu gibi yerinde bırakabilir; dolayısıyla değerler birbirini besler. Bu durumda sonlu sayıda hiçbir tarama nihai değerlere ulaşamaz ve yinelemenin yakınsayıp yakınsamadığını, ne kadar hızlı yakınsadığını ve ne zaman durulacağını sormamız gerekir.

<!--en:3888aabb-->
### Daralma Yoluyla Yakınsama

<!--en:d95e0fd2-->
Üç yanıtın tamamı $\mathcal{T}$ operatörünün tek bir özelliğine dayanır: herhangi iki tabloyu birbirine yaklaştırır. Tablolar arasındaki uzaklığı, herhangi bir durumdaki en büyük uyuşmazlık olan $\|V\|_\infty = \max_{s} |V(s)|$ supremum normuyla ölçüyoruz.

<!--en:f6386d48-->
**Önerme (Bellman operatörü bir $\gamma$-daralmasıdır).** *Herhangi iki $V, V': \mathcal{S} \to \mathbb{R}$ tablosu için,*

<!--en:f9d4939d-->
**İspat.** $s$ durumunu sabitleyelim ve $(\mathcal{T}V)(s)$ ile $(\mathcal{T}V')(s)$ içindeki köşeli parantezli terimleri sırasıyla $f(a)$ ve $g(a)$ ile gösterelim. Olasılıklar negatif olmadığı ve toplamları bire eşit olduğu için her $a$ eyleminde $|f(a) - g(a)| = \gamma\, |\sum_{s'} P(s' \mid s, a)(V(s') - V'(s'))| \leq \gamma \|V - V'\|_\infty$ eşitsizliği sağlanır. İki maksimum arasındaki fark, girdilerinin en büyük farkıyla sınırlıdır: $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$. Dolayısıyla her $s$ için $|(\mathcal{T}V)(s) - (\mathcal{T}V')(s)| \leq \gamma \|V - V'\|_\infty$ elde edilir. $\blacksquare$

<!--en:ed92fe7f-->
Böylece tek bir tarama, tablolar ne olursa olsun herhangi iki tablo arasındaki en büyük uyuşmazlığı en az $\gamma$ çarpanı kadar küçültür. Bunu $V_k$ tablosuna ve $\mathcal{T}$ operatörünün sabit bıraktığı $V^*$ tablosuna uyguladığımızda, her taramanın değer yinelemesi hatasını en az $\gamma$ oranında küçülttüğünü görürüz. :numref:`fig_rl_contraction`, bir tablonun düzlemde bir nokta olduğu iki durumlu bir MDP üzerinde bunu gösterir.

<!--en:c2e0ea41-->
![Değer yinelemesi, Bellman operatörü $\mathcal T$ supremum normunda bir daralma olduğu için yakınsar. MDP iki durumludur; her birinde etmen kalabilir veya durum değiştirebilir, $s_1$ durumunda kalmak 1, diğer her seçim 0 öder ve $\gamma = 0.8$ olduğundan $V^* = (5, 4)$ bulunur. Kareler, $V_0 = (-2, 3)$ başlangıcı için $r_0 = \|V_0 - V^*\|_\infty = 7$ olmak üzere $V^*$ çevresindeki $\gamma^k r_0$ yarıçaplı supremum normu yuvarlarıdır ve $k$. tarama $k$. karenin içine düşer.](../img/mdl-rl-contraction.svg)

<!--en:b0df4595-->
Bundan dört sonuç çıkar. Birincisi, sabit noktanın tek olmasıdır. Hem $V$ hem de $V'$ birer sabit noktaysa $\|V - V'\|_\infty = \|\mathcal{T}V - \mathcal{T}V'\|_\infty \leq \gamma \|V - V'\|_\infty$ olur ve $\gamma < 1$ için bu eşitsizlik $V = V'$ eşitliğini zorunlu kılar. Dolayısıyla $V^*$, optimalite denkleminin tek çözümüdür.

<!--en:2f50204d-->
İkincisi, değer yinelemesinin herhangi bir başlangıçtan geometrik hızla yakınsamasıdır. $k$ tarama sonrasındaki hatayı $e_k = \|V_k - V^*\|_\infty$ ile gösterelim. Bu durumda

<!--en:e906e8b6-->
olur; dolayısıyla hata en çok $\log(e_0/10^{-6})/\log(1/\gamma)$ tarama sonunda $10^{-6}$ düzeyinin altına iner. $\gamma$ bire yakınken payda yaklaşık $1-\gamma$ kadardır ve tarama sayısı :numref:`sec_mdp` içindeki $1/(1-\gamma)$ etkin ufkuyla orantılı büyür.

<!--en:e78824b7-->
Üçüncüsü, ara yinelemelerin kendi doğruluklarını belgelemesidir. Hesaplamakta olduğumuz nicelik zaten $V^*$ olduğundan $e_k$ hatası doğrudan gözlemlenemez; ancak ardışık yinelemeler arasındaki değişim gözlemlenebilir ve hatayı üstten sınırlar (alıştırma :exref:`ex_value-iter-certificate` bu sınırı türetir):

<!--en:a77270fc-->
Sağ taraf yalnızca son iki yinelemeye bağlı olduğundan değer yinelemesi bu büyüklük hedef eşiğinin altına düşer düşmez durabilir.

<!--en:a8709a0c-->
Dördüncüsü politikalarla ilgilidir. $\mathcal{T}$ içindeki maksimum işlemini sabit bir $\pi$ politikası altındaki ortalamayla değiştirdiğimizde, bir $V$ tablosunu :eqref:`eq_dynamic_programming_val` beklenti denkleminin sağ tarafına ($V^\pi$ yerine $V$ koyarak) eşleyen $\mathcal{T}^\pi$ operatörünü elde ederiz. Yukarıdaki ispat maksimum yerine ortalama konularak tekrarlandığında $\mathcal{T}^\pi$ operatörünün de bir $\gamma$-daralması olduğunu, dolayısıyla $V^\pi$ tablosunun onun tek sabit noktası olduğunu gösterir :cite:`Puterman.1994,Bertsekas.2025`. Şimdi $\pi$, :eqref:`eq_optimal_policy` uyarınca $V^*$ değerine göre açgözlü bir politika olsun. Bu durumda $\mathcal{T}^\pi V^* = \mathcal{T}V^* = V^*$ olur; yani $V^*$, $\mathcal{T}^\pi$ operatörünün sabit noktası olan $V^\pi$ tablosuna eşittir. Dolayısıyla maksimize eden eylemler arasındaki eşitlikler nasıl bozulursa bozulsun $V^*$ tablosunun her açgözlü politikası en iyi politikadır ve `argmax` ile politika çıkarmak güvenlidir.

<!--en:4185711a-->
Dört sonucun tamamı $\gamma < 1$ koşuluna ihtiyaç duyar. $\gamma = 1$ değerinde ispat yalnızca $\mathcal{T}$ operatörünün uzaklıkları artırmadığını gösterir ve hem teklik hem de yakınsama bozulabilir (alıştırma :exref:`ex_value-iter-undiscounted-lake`). :numref:`sec_mdp` içindeki epizodunu hiçbir zaman bitirmeyen her zaman *yukarı* politikası bunun nasıl gerçekleştiğini gösterir: adım başına $0.05$ ödülle iskontosuz değerleri her taramada $0.05$ artar ve hiçbir zaman yakınsamaz. Her politikanın epizotlarını bir olasılıkla sonlandırdığı ve stokastik en kısa yol problemleri olarak adlandırılan problemlerde ise terminal durumların değerleri sıfıra sabitlendiğinde $\gamma = 1$ için de tek bir çözüm korunur :cite:`Bertsekas.2025`.

<!--en:d729abbf-->
### Kaygan Buz

<!--en:71d82027-->
Şimdi değer yinelemesini kaygan göl üzerinde çalıştırıyoruz. 1000 taramadan sonra $\gamma^{1000} e_0$ güvencesi $10^{-22}$ değerinin altına indiğinden son yinelemeyi $V^*$ olarak alıyor ve :eqref:`eq_optimal_policy` uyarınca onun $\pi^*$ açgözlü politikasını çıkarıyoruz. Aşağıdaki hücre hesaplanan değerlerle hücre 14 denklemini doğrular, hücre 9'daki soruya ait $Q^*(9, \cdot)$ eylem değerlerini yazdırır ve her iki gölün değerlerini ve açgözlü komutlarını çizer:

<!--en:054e5584-->
Hücre 14 denklemi $V^*(13) = 0.509$ ile sağlanır: $\tfrac13 + 0.95\,(0.509 + 0.724)/3 = 0.724$, yani her iki tarafta da aynı sayı elde edilir. Hücre 9'daki soru da yanıtını bulur. *Aşağı* komutu $0.375$ değerindeyken, delik riski taşıyan komutların daha iyisi olan *sağ* komutu $0.289$ değerindedir: *aşağı* yönünün güvenliği yana doğru kaymalara değer. Durgun buzla karşılaştırıldığında kaymalar her değeri düşürür. Başlangıç hücresi $0.774$ düzeyinden $0.180$ düzeyine geriler ve hedefin hemen yanındaki hücre 14 bile $1$ yerine $0.724$ değerindedir. Komutlar da değişir. Dört hücrede kaygan buzdaki en iyi seçim hedeften uzağa, birkaç başka hücrede ise doğrudan duvara doğru bakar; :numref:`subsec_vi_slippery_ice` bunların her birini açıklar.

<!--en:4ca16f33-->
Taramalar ne kadar hızlı yakınsadı? Aşağıdaki hücre ilk 170 taramanın $e_k$ hatasını, $10^{-6}$ toleransını kesikli bir çizgi olarak göstererek $\gamma^k e_0$ güvencesine karşı çizer ve güvencenin hiçbir zaman ihlal edilmediğini doğrular:

<!--en:12791b6b-->
Logaritmik ölçekte geometrik bir azalma düz bir doğrudur. Güvence tarama başına $\gamma = 0.95$ oranında düşer; $e_0 = V^*(14) = 0.724$ değerinden başlayarak 264. taramada $10^{-6}$ düzeyine ulaşır. Ölçülen hata ise tarama başına yaklaşık $0.92$ oranıyla daha hızlı düşer ve kesikli çizgiyi 158. taramada keser. Bu güvence aynı iskonto faktörüne sahip her MDP için geçerli olduğundan ne hücre sayısı ne de hedefe olan uzaklıkları bu sınıra girer (alıştırma :exref:`ex_value-iter-contraction-rate` daha hızlı azalma oranını açıklar).

<!--en:e030a58e-->
### Durdurma Kuralları

<!--en:edde3ee9-->
Bir gerçekleştirim $V^*$ değerini bilmediği için gerçek hatayı izleyemez; görebildiği bir büyüklüğe bakarak durmak zorundadır. Aşağıdaki hücre gözlemlenebilir iki kuralı gerçek hatayla karşılaştırır: taramadan taramaya değişim $\|V_k - V_{k-1}\|_\infty$ büyüklüğü $10^{-6}$ değerinin altına indiğinde durmak veya :eqref:`eq_vi_certificate` içindeki sertifika bu eşiğin altına indiğinde durmak:

<!--en:9d227453-->
Değişime dayalı kural 128. taramada durur. O noktada gerçek hata hâlâ $1.1 \times 10^{-5}$, yani toleransın on bir katından fazladır ve kuralın görebildiği hiçbir şey bunu açığa çıkarmaz. Sertifika ise gerçek hatanın 158. taramada ilk kez $10^{-6}$ altına düşmesinden altı tarama sonra, 164. taramada durur. İhtiyatlıdır, ancak yalnızca çok az.

<!--en:e0aeac20-->
## Politika Değerlendirme ve Politika Yinelemesi

<!--en:d91f88e6-->
Değer yinelemesi politikayı her taramada örtük olarak iyileştirir. İkinci bir yöntem ailesi bu iki işi birbirinden ayırır: önce verilen bir politikanın ne kadar iyi olduğunu ölçer, ardından onu iyileştirir. Ölçme işlemi kendi başına da yararlıdır; çünkü optimize etmediğimiz politikalar da dahil olmak üzere herhangi bir politikayı puanlar.

<!--en:fd6fea82-->
### Politika Değerlendirme

<!--en:7e44746e-->
Taramadaki maksimum işlemini politikanın kendi ortalamasıyla değiştirelim, yani $\mathcal{T}$ yerine $\mathcal{T}^\pi$ uygulayalım:

<!--en:43139aca-->
Bu işlem *politika değerlendirmedir*. $\mathcal{T}^\pi$ bir $\gamma$-daralması olduğundan herhangi bir başlangıçtan $V^\pi$ tablosuna yakınsar. Kod, değer yinelemesi taramasındaki maksimumun `pi[s, a]` altındaki ortalamayla değiştirilmiş halidir; bunu tekdüze rastgele politikaya uyguluyoruz:

<!--en:93bafc7f-->
Tekdüze rastgele politikanın başlangıç değeri $0.0078$, yani $0.180$ olan en iyi değerin yaklaşık yüzde dördüdür: komutlarını rastgele seçen bir yürüyücü hedefe nadiren ulaşır, ulaştığında da geç ulaşır.

<!--en:5f82ae4d-->
Maksimum işlemi kalktığında denklemler doğrusaldır ve bir tablo doğrudan çözüme izin verir. Eylem $\pi$ dağılımından çekildiğinde tek adımda $s$ durumundan $s'$ durumuna geçme olasılığı olan $\pi$ altındaki geçiş çekirdeğini $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ ile, beklenen ödülünü ise $r_\pi(s) = \sum_a \pi(a \mid s) r(s, a)$ ile gösterelim. Bu durumda :eqref:`eq_dynamic_programming_val`, $V^\pi = r_\pi + \gamma P_\pi V^\pi$ biçimini alır ve çözümü şöyledir:

<!--en:df83b985-->
$\gamma P_\pi$ her vektörü supremum normunda küçülttüğü için $\gamma < 1$ iken $I - \gamma P_\pi$ matrisi tersinirdir; alıştırma :exref:`ex_value-iter-linear-system` bu matrisin tersini iskonto edilmiş ziyaret sayıları olarak yorumlar. Bir tablo için tek bir doğrusal sistem çözümü $V^\pi$ değerini tam olarak verir. Taramalar ise aynı işi her seferinde bir daralma adımıyla yapar ve doğrudan çözülemeyecek kadar büyük problemlere genellenen biçim taramalardır. Bu çözümü `TabularMDP` sınıfına ekliyoruz:

<!--en:f181f6ec-->
Her iki yöntem de $0.0078$ sonucunu verir. `einsum`, çekirdeğin satırlarının eylemler üzerinden politikanın olasılıklarıyla ortalamasını alarak $P_\pi$ matrisini oluşturur. Bu diziler üzerinde doğrudan çözüm $\gamma < 1$ koşuluna ihtiyaç duyar: `from_gym` her terminal durumu eylemleri kendisine geri dönen bir durum olarak sakladığından, $\gamma = 1$ değerinde $I - P_\pi$ matrisinin ilgili satırı sıfır olur ve matris tekil hale gelir. Bu nedenle hedefe ulaşma olasılıkları gibi $\gamma = 1$ nicelikleri taramalarla hesaplanır.

<!--en:5f4d239c-->
### Politika Yinelemesi ve Genelleştirilmiş Politika Yinelemesi

<!--en:fa649ff4-->
Değerlendirme ve açgözlü adım bir araya geldiğinde :citet:`Howard.1960` tarafından önerilen farklı bir algoritmaya işaret eder: mevcut politikayı tam olarak değerlendir, değerlerine göre açgözlü hareket et ve bunu tekrarla. Açgözlü adım, bölümün başındaki $\max_a Q^\pi(s, a) \geq V^\pi(s)$ eşitsizliğinin aynı anda her durumda uygulanmasına dayanır.

<!--en:3de83b04-->
**Önerme (politika iyileştirme).** *$\pi$ herhangi bir politika ve $\pi'$, $V^\pi$ tablosuna göre açgözlü politika olsun; yani $\pi'(s) = \mathrm{argmax}_a \big[ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^\pi(s') \big]$. Bu durumda her durumda $V^{\pi'}(s) \geq V^\pi(s)$ sağlanır ve eşitlik her yerde geçerliyse her iki politika da en iyi politikadır.*

<!--en:9f69dd47-->
**İspat.** Açgözlülük, bir adım $\pi'$ uygulanıp ardından $\pi$ değerlerinin izlenmesinin en az bir adım $\pi$ uygulamak kadar iyi olduğunu söyler: $\mathcal{T}^{\pi'} V^\pi = \mathcal{T} V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$. Katsayıları olasılık olduğu için $\mathcal{T}^{\pi'}$ operatörü monotondur: her durumda $V \leq U$ olması $\mathcal{T}^{\pi'} V \leq \mathcal{T}^{\pi'} U$ olmasını gerektirir. Operatörün tekrar tekrar uygulanması $V^\pi \leq \mathcal{T}^{\pi'} V^\pi \leq (\mathcal{T}^{\pi'})^2 V^\pi \leq \cdots$ dizisini verir ve bu dizi $\mathcal{T}^{\pi'}$ operatörünün tek sabit noktası olan $V^{\pi'}$ tablosuna yakınsar. $V^{\pi'} = V^\pi$ ise ilk satır $\mathcal{T}V^\pi = V^\pi$ haline gelir; yani $V^\pi$ optimalite denklemini çözer. Bu denklemin tek çözümü $V^*$ olduğundan $\pi$ en iyi politikadır. $\blacksquare$

<!--en:a225ecce-->
Dolayısıyla *politika yinelemesinin* her turu ya en az bir durumdaki değeri yükseltir ya da tüm değerleri olduğu gibi bırakır; ikinci durumda politika zaten en iyi politikadır. Değerler hiçbir zaman azalmadığı için en iyi politikaya ulaşılmadan hiçbir politika tekrar etmez ve sonlu bir MDP'nin sonlu sayıda belirlenimci politikası vardır: politika yinelemesi sonlu sayıda tur sonunda biter :cite:`Puterman.1994`. Bitiş testi önermedeki eşitlik koşuludur, yani açgözlü adımın hiçbir durumda kazanç sağlamamasıdır. Bunun yerine açgözlü politikanın değişmeyi bırakıp bırakmadığını sınamak eşitlik durumlarında başarısız olabilir; nitekim kaygan gölde böyle eşitlikler vardır: hücre 6'da *sol* ve *sağ* aynı eylem değerine sahiptir ve yuvarlama hatası bir turdan diğerine `argmax` seçimini ikisi arasında değiştirebilir. Aşağıdaki döngü tekdüze politikadan başlar, her politikayı `policy_value` ile değerlendirir ve hiçbir eylem mevcut değeri yuvarlama hatasından fazla geçemediğinde durur:

<!--en:8f359bfc-->
Doğrulama ifadesi, politika yinelemesi ile değer yinelemesinin $V^*$ üzerinde on iki ondalık basamağa kadar uzlaştığını denetler. Bir sonraki hücre her ikisinin yaptığı işi sayar. Bir geri aktarım, bir durum-eylem çifti için köşeli parantez ifadesinin bir kez hesaplanmasıdır; dolayısıyla bir değer yinelemesi taraması $|\mathcal{S}||\mathcal{A}| = 64$ geri aktarıma mal olur:

<!--en:67311b3f-->
Politika yinelemesi iki tam çözüme ihtiyaç duydu. Tekdüze politikanın değerlerine karşılık gelen açgözlü politika şimdiden $\pi^*$ politikasıdır ve ikinci tur yalnızca açgözlü adımın ek kazanç sağlamadığını doğrular. Değer yinelemesi değerlerini belgelemek için 10 496 geri aktarıma ihtiyaç duydu, ancak açgözlü politikası daha 14. taramada (yani 896 geri aktarımda) $\pi^*$ politikasına ulaşmıştı. Bir politika yalnızca hangi eylem değerinin en büyük olduğuna bağlı olduğundan değerlerden çok daha önce yerine oturabilir. Politika yinelemesinin her turu 16 bilinmeyenli doğrusal bir sistemi çözer ve bu işlem burada ucuzdur; durum sayısı büyüdüğünde ise taramaları tercih edilir kılan şey doğrudan çözümün kübik maliyetidir (alıştırma :exref:`ex_value-iter-backup-budgets` maliyetleri karşılaştırır).

<!--en:ea16b9c7-->
Değerlendirme ve iyileştirmenin eksiksiz aşamalar halinde sırayla yapılması şart değildir. *Genelleştirilmiş politika yinelemesi*, değerleri $V^\pi$ tablosuna yaklaştıran adımlarla politikayı açgözlü politikaya yaklaştıran adımları iç içe geçiren tüm şemalara verilen addır :cite:`Sutton.Barto.2018`. Politika yinelemesi iyileştirmeden önce her değerlendirmeyi sonuna kadar tamamlar; değer yinelemesi ise tek bir değerlendirme taramasının ardından iyileştirme yapar. Deneyimden öğrenen yöntemler, model yerine örneklenmiş geçişlerden hesaplanan aynı iki türden daha küçük ve daha gürültülü adımlar atar. :numref:`fig_rl_gpi` bu tür dört şemayı çizer.

<!--en:e2226811-->
![Genelleştirilmiş politika yinelemesi. $V = V^\pi$ doğrusu kendi politikaları için tam olan değer tahminlerini, $\pi = \mathrm{greedy}(V)$ eğrisi kendi tahminleri için açgözlü olan politikaları taşır ve her ikisi yalnızca $(V^*, \pi^*)$ noktasında bir arada sağlanır. Aynı başlangıçtan yola çıkıldığında politika yinelemesi her iyileştirmeden önce ilk doğruya kadar tam değerlendirme yapar, değer yinelemesi ona doğru tek bir tarama yapar, örneklenmiş geri aktarımlar kısa ve gürültülü adımlar atar, bir politikayı ve değer tahminini birlikte güncelleyen yöntemler ise her iki koordinatı aynı anda biraz hareket ettirir. Eksenler değer fonksiyonları ve politikalar uzaylarını temsil eder; çizim şematiktir.](../img/mdl-rl-gpi.svg)

<!--en:a819bbae-->
## Kaygan Buzda En İyi Politika

<!--en:770c4729-->
Değerler $\pi^*$ politikasının en iyi politika olduğunu söyler. Peki akla ilk gelen alternatiften, yani durgun buzdaki en kısa yoldan ne kadar daha iyidir ve neden dört hücrede hedeften uzağa doğru bakar? Her iki soruyu da modelden tam olarak yanıtlıyor ve yanıtları benzetimle doğruluyoruz.

<!--en:2662cbd9-->
### Monte Carlo Değerlendirmesi

<!--en:ea5e5cd0-->
Modeli kullanmayan bir doğrulama, politikayı benzetici içinde çalıştırır ve getirilerin ortalamasını alır. Bu amaçla bir politikayı, gözlemden eyleme giden ve politika stokastikse `rng` rastgele sayı üretecinden örnek çeken bir `policy(obs, rng)` fonksiyonu olarak temsil ediyoruz. `evaluate` fonksiyonu belirli sayıda epizot üzerinden ortalama iskonto edilmiş getiriyi döndürür:

<!--en:0f52be98-->
`discount` değişkeni mevcut adım için $\gamma^t$ değerini tutar ve bir epizot `terminated` ya da `truncated` bayraklarından biriyle sona erer. Varsayılan $\gamma = 1$ değeri ve gölün hedefe girildiğinde verilen tek ödülüyle ortalama getiri, benzeticinin 100 adımlık sınırı içinde hedefe ulaşan epizotların oranıdır.

<!--en:501fa7cd-->
### Başarı Oranları

<!--en:c182f26c-->
Aynı olasılık modelden de hesaplanabilir. $\gamma = 1$ değerinde, $V_0 = 0$ başlangıcından itibaren yapılan $k$ politika değerlendirme taraması ilk $k$ adımın beklenen ödüllerini toplar. Tek ödül hedefe girildiğinde alınan ödül olduğundan, $s_0$ durumundaki $k$. yineleme $k$ adım içinde hedefe ulaşma olasılığıdır ve $k = 100$ seçimi benzeticinin sınırıyla eşleşir. Modeli $\gamma = 1$ ile `lake1` olarak kuruyor ve bu olasılığı $\pi^*$, `shortest` ve tekdüze politika için yanında 2000 epizotluk birer Monte Carlo tahminiyle birlikte hesaplıyoruz:

<!--en:ccede963-->
En iyi politika 100 adım içinde hedefe $0.730$ olasılıkla ulaşırken, en kısa yol politikası bunun yaklaşık on altıda biri sıklıkla $0.045$ olasılıkla, rastgele yürüyücü ise $0.014$ olasılıkla ulaşır. Her Monte Carlo tahmini tam değerinden örnekleme gürültüsünün açıklayabileceğinden fazla sapmaz: 2000 epizodun standart hatası $0.73$ düzeyinde yaklaşık bir yüzde puanı, $0.014$ düzeyinde ise çeyrek yüzde puanıdır. Süre sınırı $\pi^*$ politikasına küçük bir kayıp yaşatır; çünkü ihtiyatlı komutları uzun epizotlara yol açar ve 100 adımdan fazla sürede hedefe ulaşacak bazı epizotlar yarıda kesilir.

<!--en:95e449f1-->
### Hedeften Uzaklaşan Komutlar

<!--en:4a7bea43-->
En kısa yol neden bu kadar ağır başarısız olur? Etmenin eylem seçtiği on bir donmuş hücrenin her birine bakarak iki şey soruyoruz: $\pi^*$ komutunun nereye baktığı ve her politikanın komutunun bir sonraki adımda etmeni bir deliğe düşürme olasılığının ne olduğu. Yön, durgun buz değerlerinden okunur: bir komutun durgun buzdaki ardılı daha büyük bir `V_calm` değerine sahipse komut hedefe doğru, ardıl hücrenin kendisiyse duvara doğru, aksi halde hedeften uzağa hareket eder; durgun buzda hem deliklerin hem de hedefin değeri sıfır olduğundan deliğe veya hedefe doğru yapılan bir hamle uzağa olarak sayılır. `risk[s, a]` dizisi $\sum_{s' \textrm{ a hole}} P(s' \mid s, a)$ tek adımlı delik olasılığını tutar:

<!--en:af0e6889-->
En iyi politika yalnızca iki hücrede, hücre 9 ve 13'te hedefe doğru hareket eder. Beş hücrede (0, 1, 3, 4 ve 14) duvara doğru komut verir. Böyle bir komut amaçlanan hamleyi yerinde kalmaya dönüştürür ve gerçekleşen hareketler olarak geriye iki kaymayı bırakır. Örneğin hücre 4'te *sol* komutu etmeni duvar boyunca yukarı veya aşağı kaydırır ve hiçbir zaman sağdaki hücre 5 deliğine götürmez. Hücre 14'te hem *aşağı* hem *sağ* komutu üçte bir olasılıkla hedefe ulaşır ve üçte bir olasılıkla hücre 14'te kalır. Üçüncü sonuç *aşağı* için hücre 13, *sağ* için hücre 10'dur ve hücre 10 daha düşük değerlidir (yukarıdaki ızgarada 0.51 karşısında 0.40).

<!--en:bfcc6397-->
Dört hücrede (2, 6, 8 ve 10) en iyi politika hedeften uzağa bakar. Hücre 8 ve 10'da hedefe yönelik komutlar deliğe (hücre 8'in altındaki 12 ve hücre 10'un yanındaki 11) düşürebilir; hücre 8'de *yukarı* ve hücre 10'da *sol* komutu ise düşüremez, üstelik hücre 10'daki *sol* komutu yine de üçte bir olasılıkla etmeni aşağıya, hücre 14'e kaydırır. Hücre 6'da her iki yanında delik bulunduğu için tüm komutlar delik riski taşır. *Sol* ve *sağ* üçte bir, *yukarı* ve *aşağı* üçte iki risk taşır ve $\pi^*$ berabere kalan en az riskli iki komuttan birini seçer; `argmax` *sol* yönünü seçer, oysa *sağ* hedefe doğru bakardı. Politika üçte bir olasılıkla gerçekleşen delik 5'e doğru hamleyi seçer; çünkü bu komutun her iki kayması da güvenli hücrelere inerken *yukarı* ve *aşağı* komutlarının her iki kayması da deliklere düşer. Hücre 2'de hiçbir komut delik riski taşımaz ve *sol* kazanır; çünkü etmeni her rotanın yeniden hücre 2 üzerinden geçtiği üst satırın en değersiz hücresi olan köşe hücre 3'e kaydıramaz.

<!--en:3f49937f-->
On bir hücrenin tamamında en iyi komutun riski mevcut seçeneklerin en düşüğüdür ve hücre 6 dışında her yerde sıfırdır. En kısa yol politikası ise hücre 1, 3, 4, 8 ve 10'da üçte bir, hücre 6'da üçte iki risk alır. Bu tek adımlı riskler epizotların nerede sonlandığını tek başına söylemez, çünkü sonuç her hücrenin ne sıklıkla ziyaret edildiğine de bağlıdır. Belirlenimci bir $\pi$ politikası için, süreç oralarda dursun diye terminal durumların satırları sıfırlanmış $\pi$ altındaki geçiş çekirdeğini $P_\pi$ ile gösterelim. Burada incelenen her iki politika da her epizodu bir olasılıkla sonlandırdığından $I - P_\pi$ tersinirdir ve $s_0 = 0$ durumundan başlayarak durumlara yapılan beklenen ziyaret sayıları, $(I - P_\pi)^{-1}$ matrisinin $s_0$ durumuna ait satırını oluşturur; `falls` fonksiyonu bunu devrik sistemi çözerek elde eder. Her hücredeki ziyaret sayısıyla o hücredeki komutun delik riskinin çarpımı, epizodun o hücreden bir deliğe düşerek sonlanma olasılığını verir:

<!--en:daf624df-->
Süre sınırı olmadığında en iyi politika tamamı hücre 6'da olmak üzere $0.22$ olasılıkla bir deliğe düşer ve epizotlarının diğer yüzde $78$ kısmında hedefe ulaşır; 100 adımlık sınır bu oranı yukarıdaki $0.730$ değerine indirir. En kısa yol politikası ise epizotlarının yüzde $96$ kısmında deliğe düşer. Düşüşlerin yaklaşık üçte biri kendi rotası üzerindeki hücre 4'ten, diğer üçte biri ise rotasında hiç yer almayan hücre 1'den kaynaklanır. Hücre 0'daki ilk komut olan *aşağı*, üçte bir olasılıkla etmeni sağdaki hücre 1'e kaydırır ve `shortest` orada *sağ* komutu verir; bu da üçte bir olasılıkla aşağıdaki hücre 5 deliğine kayar. Düşüşlerin geri kalanı hücre 8, 6, 3 ve 10'dan başlar. En kısa yol kendi rotasından çok kaymaların onu savurduğu hücrelerde başarısız olur; en iyi politika ise bunu yapabilen bir komutun bulunduğu her hücrede deliklerden kaçınır.

<!--en:4075de2a-->
## Ödül Şekillendirme ve En İyi Politika

<!--en:40c0ad6b-->
:numref:`sec_mdp`, seyrek ödüllü göldeki bir öğreniciye $\ell(s)$ Manhattan uzaklığına göre hedefe yaklaşan her hamle için $0.3$ bonus vererek yardımcı olmayı önermiş ve durgun buz aritmetiğiyle bu bonusun daireler çizerek kazanç sağlamayı ödüllendirdiğini göstermişti. Değer yinelemesi ve tam politika değerlendirme sayesinde artık bu bonusun kaygan buzdaki en iyi politikaya ne yaptığını hesaplayabilir ve orada önerilen potansiyel biçiminin en iyi politikayı değiştirmediğini ispatlayabiliriz.

<!--en:a93e1c84-->
### Yaklaşma Bonusu

<!--en:06be0f27-->
Bir sonraki durum üzerinden ortalaması alındığında bonus, beklenen ödüle hedefe yaklaşma olasılığının $0.3$ katını ekler:

<!--en:114450e4-->
Aşağıdaki hücre $0.3$, $0.1$ ve $0$ bonusları için bu ödülü kurar, değer yinelemesiyle şekillendirilmiş her MDP'nin en iyi politikasını bulur ve bu politikayı `policy_value` ile özgün ödül altında değerlendirir. $0$ bonuslu satır özgün problemdir:

<!--en:f8689aee-->
$0.3$ bonusla şekillendirilmiş en iyi politika hücre 14'te *sol* komutu verir; bu da hücre 13, 10 veya 14'e götürür ama hiçbir zaman hedefe götürmez. Şekillendirilmiş ödül altında başlangıç değeri $2.15$ olup özgün en iyi politikanın $0.180$ değerinin çok üzerindedir; özgün ödül altında ise hedefe hiç ulaşmadığı için değeri sıfırdır. Şekillendirilmiş değerler bunun nedenini gösterir. Şekillendirilmiş ödül altında hücre 13, $1.52$ karşısında $1.71$ ile hücre 14'ten daha değerlidir; çünkü 13'ten 14'e doğru bir hamle bonusu toplar ve etmen bonusu yeniden toplamak üzere 14'ten her zaman 13'e dönebilir. Bu, :numref:`sec_mdp` içindeki döngünün değerlerle donatılmış halidir: hücre 13 ile 14 arasında mekik dokumak her turda bonus kazandırır ve bu kazanç hedefe girmenin tek seferde topladığı ödül ve bonustan daha değerlidir. $0.1$ bonusta döngü hedeften daha az değerlidir ve şekillendirilmiş en iyi politika yeniden hedefe ulaşır; ancak gerçek değeri $0.180$ yerine $0.115$ olduğundan farklı ve daha kötü bir politikadır. Makul görünen bir bonus en iyi politikayı baştan aşağı değiştirir, daha küçüğü bile onu bozar.

<!--en:dc46e414-->
### Potansiyel Tabanlı Şekillendirme

<!--en:ef661e97-->
:numref:`sec_mdp` içinde bunun yerine önerilen bonus bir potansiyel farkıdır:

<!--en:51bb53d5-->
burada $\Phi$, durumlar üzerinde tanımlı sınırlı bir fonksiyondur. Bir döngü etrafında terimleri iskonto faktörüne kadar birbirini götürür ve aşağıdaki önerme bunun her politikanın değerini aynı miktarda değiştirdiğini gösterir.

<!--en:9c803deb-->
**Önerme (potansiyel tabanlı şekillendirme).** *$0 \leq \gamma < 1$ olsun, `TabularMDP` içinde olduğu gibi terminal durumlar yutucu olsun ve şekillendirilmiş ödül altındaki değerler $\tilde V^\pi$ ile $\tilde Q^\pi$ olsun. Bu durumda her $\pi$ politikası, $s$ durumu ve $a$ eylemi için,*

<!--en:ae21837e-->
*Özel olarak $\tilde V^* = V^* - \Phi$ ve $\tilde Q^*(s, a) = Q^*(s, a) - \Phi(s)$ sağlanır ve şekillendirilmiş MDP ile özgün MDP aynı en iyi politikalara sahiptir* :cite:`Ng.Harada.Russell.1999`.

<!--en:7e381f09-->
**İspat.** Herhangi bir yörünge boyunca ilk $T$ adımın şekillendirme terimleri teleskopik olarak sadeleşir:

<!--en:8144ab1b-->
$\Phi$ sınırlı ve $\gamma < 1$ olduğundan $T \to \infty$ iken ilk terim sıfıra gider. Dolayısıyla her yörüngenin şekillendirilmiş getirisi, özgün getirisinden $\Phi(s_0)$ çıkarılmış halidir. $s$ durumundan başlayarak $\pi$ altında beklenti almak ilk özdeşliği, $(s, a)$ çiftinden başlayarak almak ise ikincisini verir. Her durumda $\Phi(s)$ kayması her politika ve her eylem için aynı olduğundan, politikaların sıralaması ve $Q^*(s, \cdot)$ fonksiyonunu maksimize eden eylemler değişmez. $\blacksquare$

<!--en:7ac37a39-->
Böylece bir potansiyel her değeri değiştirir, ancak her politika bu değişimi eşit hisseder ve optimizasyonun kullandığı tek şey olan politikalar arası karşılaştırma aynı kalır. Alıştırma :exref:`ex_mdp-reward-design-its-failure`c göl üzerinde $\tilde V^* = V^* - \Phi$ eşitliğini doğrular. :citet:`Ng.Harada.Russell.1999` bunun tersini de ispatladı. Eklenen bir $F(s, a, s')$ terimi potansiyellerin farkı değilse, aynı durumlar ve eylemler üzerinde öyle bir geçiş çekirdeği ve ödül vardır ki şekillendirilmiş MDP'nin hiçbir en iyi politikası özgün MDP için en iyi değildir. Yaklaşma bonusu böyle bir terimdir, kaygan göl de böyle bir MDP'dir.

<!--en:1bda9a3a-->
Bir potansiyel en iyi politikayı değiştiremiyorsa neden kullanılsın? Tam planlama için hiçbir neden yoktur; çünkü değer yinelemesi potansiyel olsa da olmasa da aynı politikayı bulur. Amaç, yalnızca örneklenmiş geçişleri gören bir öğreniciye yardımcı olmaktır. Hedefe doğru yükselen $\Phi = -0.3\,\ell$ gibi bir potansiyel, hedefin ödülünü rota boyunca yayarak öğrenicinin yalnızca son hamlede değil her hamlede bir sinyal almasını sağlar.

<!--en:9d3d887d-->
İspat, `TabularMDP` yapısının tek bir özelliğini kullandı: terminal durumları yutucudur, dolayısıyla yörüngeler sonsuza dek sürer ve $\gamma^T \Phi(s_T)$ terimi limitte sıfıra gider. Oysa bir benzetici ilk terminal durumda durur. Bu durum $T$ adım sonra gerçekleşirse epizodun şekillendirilmiş getirisi, özgün getiri artı $\gamma^T \Phi(s_T) - \Phi(s_0)$ olur. $\gamma^T \Phi(s_T)$ terimi epizodun hangi terminal durumda ve ne zaman bittiğine bağlıdır; bu nedenle $\Phi$ her terminal durumda sıfır olmadığı sürece hangi politikanın en iyi olduğunu değiştirebilir. :numref:`sec_mdp` içinde sözlü olarak ifade edilen koşul budur. $\Phi = -0.3\,\ell$ potansiyeli hedefte sıfırdır ama deliklerde negatiftir. Dolayısıyla bir benzetici içinde etmene deliğe düştüğü için (geç düşüşten çok erken düşüşü cezalandırarak) özgün görevde bulunmayan ek bir ceza keserdi.

<!--en:9ca2e4b1-->
Bu bölümdeki her hesap $P$ tablosunu okudu: her geri aktarım, bir sonraki durumlar üzerinden tam olasılıklarıyla ortalama aldı. Artık bilinen sonlu bir MDP'nin her durumunun ve her komutunun değerini hesaplayabiliyor, sertifikalı bir en iyi politika bulabiliyor ve ödüldeki bir değişikliğin ona ne yaptığını denetleyebiliyoruz. Öğrenen bir etmene ise bu tablo nadiren verilir. Etmen her seferinde yalnızca kendi eyleminin ürettiği tek bir geçişi görür. :numref:`sec_qlearning`, yalnızca bu tür örneklerden değerlerin ve en iyi politikanın öğrenilip öğrenilemeyeceğini sorar.

<!--en:30ac03ff-->
## Özet

<!--en:a4f5ad35-->
Dinamik programlama, bilinen bir MDP'nin en iyi politikasını durumlarının değerlerinden hesaplar. $V^\pi(s)$ değeri, $\pi$ altında $s$ durumundan beklenen iskonto edilmiş getiridir ve Bellman denklemleri her değeri ardıllarının değerlerine bağlar: sabit bir politika için eylemler üzerinden ortalamayla, en iyi politika için maksimumla. $\gamma < 1$ iken Bellman operatörü $\mathcal{T}$ bir $\gamma$-daralmasıdır; bu sayede değer yinelemesi herhangi bir başlangıçtan tek $V^*$ çözümüne geometrik olarak yakınsar ve taramalar arasındaki değişim hatasını belgeler; politika yinelemesi ise tek bir doğrusal çözümden oluşan tam değerlendirmeyle açgözlü iyileştirmeyi ardışık olarak uygular. Kaygan gölde en iyi politika, hedefe en kısa yoldan yaklaşık on altı kat daha sık ulaşır; çünkü komut hedeften uzağa baksa bile her hücrede delik riski en düşük olan komutu seçer. Hedefe yaklaşmayı ödüllendiren bir bonus en iyi politikayı değiştirebilirken, potansiyellerin farkı olan bir bonus değiştiremez.

<!--en:2294243a-->
## Alıştırmalar

<!--en:e3d5ef90-->
1. [code] **Doğrusal bir sistem olarak politika değerlendirme.** :eqref:`eq_policy_value_solve` uyarınca $M_\pi = (I - \gamma P_\pi)^{-1}$ olmak üzere $V^\pi = M_\pi r_\pi$ eşitliği geçerlidir.
    1. $0 \leq \gamma < 1$ için $I - \gamma P_\pi$ matrisinin tersinir olduğunu ve $M_\pi = \sum_{t \geq 0} \gamma^t P_\pi^t$ eşitliğinin sağlandığını gösterin.
    1. $M_\pi(s, s')$ elemanını, :numref:`sec_mdp` içindeki :exref:`ex_mdp-discount-as-termination`b probleminin sonlanan sürecinde $s$ durumundan başlayıp $\pi$ politikasını izleyen bir etmenin $s'$ durumuna yaptığı ziyaretler cinsinden yorumlayın. Buradan $M_\pi$ matrisinin her satır toplamının $1/(1-\gamma)$ olduğu, dolayısıyla $(1 - \gamma) M_\pi(s, \cdot)$ vektörünün durumlar üzerinde bir dağılım, yani $\pi$ politikasının $s$ başlangıçlı *iskonto edilmiş durum ziyaret dağılımı* olduğu sonucunu çıkarın. $V^\pi(s)$ değerini, bu dağılım altında $r_\pi$ beklentisinin $1/(1-\gamma)$ katı olarak yazın.
    1. Kaygan göl üzerinde `uniform` politikası için $M_\pi$ matrisini hesaplayın ve $M_\pi r_\pi$ çarpımının `policy_evaluation` tarafından yazdırılan $0.0078$ başlangıç durumu değerini yeniden ürettiğini doğrulayın. Bu politikanın epizotları ortalama sekiz adımdan kısa sürer, ancak başlangıç durumunun satır toplamı $20$ değerindedir. Kütlenin geri kalanı nerede durur?
   :exlabel:`ex_value-iter-linear-system`

<!--en:0ef2dd89-->
1. **Durdurma sertifikası.** :eqref:`eq_vi_certificate` sertifikası, gözlemlenemeyen $\|V_k - V^*\|_\infty$ hatasını gözlemlenebilir $\|V_k - V_{k-1}\|_\infty$ değişimiyle üstten sınırlar.
    1. Teleskopik bir toplamın $\sum_{j \geq k} \|V_{j+1} - V_j\|_\infty$ kuyruğunu üstten sınırlayarak bunu :numref:`subsec_vi_contraction` içindeki daralma önermesinden türetin. Verilen bir toleransın altında hatayı güvence altına almak için taramadan taramaya değişim ne kadar küçük olmalıdır?
    1. Değer yinelemesi başlamadan önce tarama sayısını sabitleyen ve yalnızca $\gamma$, tolerans ve $\|V_1 - V_0\|_\infty$ büyüklüklerini kullanan bir önsel sınır türetin. Bunu $V_0 = 0$ ve $10^{-6}$ toleransıyla kaygan göl için hesaplayın ve bu göl üzerinde :numref:`subsec_vi_value_iteration` değer yinelemesinde sertifikanın ihtiyaç duyduğu $164$ taramayla karşılaştırın.
   :exlabel:`ex_value-iter-certificate`

<!--en:ee0d0cd3-->
1. **İskontosuz göl.** :numref:`subsec_vi_contraction` içindeki daralma önermesi $\gamma < 1$ koşuluna ihtiyaç duyar, ancak FrozenLake üzerinde değer yinelemesi $\gamma = 1$ değerinde de yakınsar. FrozenLake ortamında delikler ve hedef sıfır ödüllü yutucu durumlardır; sıfırdan farklı tek ödül olan $1$ ise hedefe girilirken toplanır.
    1. Önermenin ispatını $\gamma = 1$ ile tekrarlayın. İspat hâlâ neyi gösterir? Ardından :eqref:`eq_bellman_operator` içindeki $\mathcal{T}$ operatörünün $\gamma = 1$ değerinde bir sabit noktası varsa sonsuz sayıda sabit noktası olduğunu gösterin.
    1. $\gamma = 1$ değerinde $V_0 = 0$ başlangıcından yapılan değer yinelemesinin bir ile üstten sınırlı, azalmayan bir $V_0 \leq V_1 \leq V_2 \leq \cdots$ dizisi ürettiğini ve bu nedenle yakınsadığını gösterin. $V_k(s)$ neyi ölçer?
    1. $\gamma = 1$ değerinde $V_k$ değerlerinin sınırsız büyüdüğü tek eylemli, iki durumlu bir MDP kurun. Bu MDP, b şıkkında kullanılan hangi FrozenLake özelliğinden yoksundur?
   :exlabel:`ex_value-iter-undiscounted-lake`

<!--en:926237fa-->
1. [code] **Yerinde taramalar.** ● `value_iteration`, $V_{k+1}$ tablosunun tamamını $V_k$ üzerinden hesaplar. *Yerinde* bir tarama ise durumları sabit bir sırayla ziyaret eder ve $V(s)$ değerinin üzerine anında yazar; böylece aynı taramanın ilerisindeki durumlar şimdiden yeni değerleri kullanır.
    1. Yerinde bir taramanın durumların her sıralaması için supremum normunda bir $\gamma$-daralması olduğunu ve :eqref:`eq_bellman_operator` içindeki $\mathcal{T}$ ile aynı sabit noktaya sahip olduğunu gösterin. Buradan :eqref:`eq_vi_certificate` sertifikasının bu yinelemeler için de geçerli kaldığı sonucunu çıkarın.
    1. Yerinde taramayı gerçekleştirin ve kaygan ile durgun $4 \times 4$ ve $8 \times 8$ haritalarda durumlar artan ve azalan sıradayken sertifikanın $10^{-6}$ düzeyine ulaşmak için ihtiyaç duyduğu taramaları sayın. Bu sayıları `value_iteration` sayılarıyla karşılaştırın.
    1. Sıralama neden durgun buzda kaygan buza kıyasla çok daha fazla önem taşır? Durgun buz sayılarını :numref:`fig_rl_value_wavefront` ile açıklayın.

    *Sutton ve Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf) (2. baskı, Bölüm 4.1 ve 4.5) kitabından uyarlanmıştır.*

<!--en:f9baee31-->
1. [code] **Ölçülen daralma hızı.** ● :numref:`subsec_vi_value_iteration` içinde değer yinelemesinin hatası tarama başına yaklaşık $0.92$ çarpanıyla, yani güvence altına alınan $\gamma = 0.95$ oranından daha hızlı küçülür. 14. taramadan itibaren her yinelemenin açgözlü politikası `pi_star` politikasıdır.
    1. O andan itibaren hatanın, $P_{\pi^*}$ :eqref:`eq_policy_value_solve` içindeki $\pi^*$ altındaki geçiş çekirdeği olmak üzere $V_{k+1} - V^* = \gamma P_{\pi^*} (V_k - V^*)$ doğrusal özyinelemesine uyduğunu ve delikler ile hedefte hatanın sıfır olduğunu gösterin. Asimptotik hızın, terminal olmayan durumlara kısıtlanmış $\gamma P_{\pi^*}$ matrisinin $\rho$ spektral yarıçapı olduğu sonucunu çıkarın ve $\rho$ değerini hesaplayın.
    1. Bu iskonto faktöründeki en iyi politikayı kullanarak $\gamma = 0.999$ değerinde $\rho$ yarıçapını hesaplayın ve değer yinelemesinin $10^{-6}$ hatasına ulaşmak için kaç taramaya ihtiyaç duyduğunu tahmin edin. $\gamma^k \|V_0 - V^*\|_\infty$ güvencesi $13{,}000$ taramadan fazlasına ihtiyaç duyar. Tahmininizi `value_iteration` ile kontrol edin. FrozenLake ortamının hangi özelliği $\rho$ değerini $\gamma$ değerinden küçük kılar?
    1. :numref:`subsec_vi_value_iteration` içindeki $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ kuralı 128. taramada durur. O noktada gerçek hata, taramadan taramaya değişimin $11.7$ katıydı ve sertifikanın $\gamma/(1-\gamma) = 19$ çarpanının oldukça altındaydı. $\rho$ oranıyla geometrik olarak küçülen bir hatanın $\rho/(1-\rho)$ çarpanını verdiğini gösterin. :eqref:`eq_vi_certificate` sertifikası neden $\gamma$ yerine $\rho$ kullanamaz?
   :exlabel:`ex_value-iter-contraction-rate`

<!--en:2c72df1b-->
1. [code] **İyileştirmenin nicelleştirilmesi.** ● :numref:`subsec_vi_policy_iteration` içindeki politika iyileştirme önermesi açgözlü bir adımın değeri düşürmediğini söyler. Başarım farkı lemmasının :cite:`Kakade.Langford.2002` bir matris biçimi olan aşağıdaki özdeşlik bu kazancı ölçer. Bir $\pi'$ politikası için $\mathcal{T}^{\pi'}$, :eqref:`eq_policy_eval` içindeki $\pi'$ politika değerlendirme operatörü ve $M_{\pi'}$ ise problem :exref:`ex_value-iter-linear-system` içindeki matris olsun.
    1. Herhangi iki $\pi$ ve $\pi'$ politikası için

       $$V^{\pi'} - V^\pi = M_{\pi'} \big( \mathcal{T}^{\pi'} V^\pi - V^\pi \big),$$

       ve
       $(\mathcal{T}^{\pi'} V^\pi - V^\pi)(s) = \sum_a \pi'(a \mid s)\, \big[ Q^\pi(s, a) - V^\pi(s) \big]$ olduğunu gösterin.
    1. Bu özdeşliği kullanarak politika iyileştirme önermesini yeniden ispatlayın. $Q^\pi(s, \pi'(s)) > V^\pi(s)$ koşulunu sağlayan her $s$ durumunda iyileşmenin kesin olduğunu gösterin.
    1. Özdeşliği $\pi$ rolünde $\pi^*$ ile uygulayarak stokastik olanlar da dahil her durağan $\pi'$ politikası için $V^{\pi'} \leq V^*$ olduğunu gösterin.
    1. Özdeşliği $\pi$ = `uniform` ve $\pi' = \pi^*$ için başlangıç durumunda sayısal olarak doğrulayın.
   :exlabel:`ex_value-iter-improvement-quantified`

<!--en:bbfc3b9e-->
1. [code] **Potansiyel tabanlı şekillendirme.** ● :numref:`subsec_vi_shaping` içindeki önerme, `TabularMDP` içinde olduğu gibi terminal durumlar yutucu olduğunda her potansiyel için geçerlidir; ancak benzeticide olduğu gibi epizotlar terminal durumlarda durduğunda yalnızca bu durumlarda sıfırlanan potansiyeller için geçerlidir.
    1. Yutucu durumlar da dahil olmak üzere `mdp.r` dizisinin her elemanına sabit bir $c$ değeri ekleyin. Her yörüngenin iskonto edilmiş getirisinin aynı miktarda değiştiğini gösterin ve bu miktarı bulun. Hangi sabit $\Phi$ potansiyeli $\gamma \Phi(s') - \Phi(s) = c$ eşitliğini sağlar?
    1. Şimdi bu sabiti yalnızca epizot sürerken uygulayın: $c$ değerini yalnızca terminal olmayan durumlarda $r(s, a)$ ödülüne ekleyin. $c \in \{-0.02, -0.01, 0.01, 0.05\}$ için `value_iteration` ile en iyi politikayı hesaplayın; durum 0'daki eylemini, `mdp.policy_value` ile özgün ödül altındaki değerini ve :numref:`subsec_vi_slippery_ice` içinde olduğu gibi hesaplanan 100 adım içinde hedefe ulaşma olasılığını raporlayın. $c$ sabitinin her bir işaretinin etkisini sabit potansiyel ve terminal koşuluyla açıklayın.
    1. `shaped` içindeki yaklaşma bonusunu, $\ell$ `dist` Manhattan uzaklığı olmak üzere $\Phi(s) = -0.3\, \ell(s)$ potansiyeliyle değiştirin ve şekillendirilmiş ödülün bir sonraki durum üzerinden ortalamasını alın; bu işlem her durumda şu ifadeyi verir:

        $$\tilde r(s, a) = r(s, a) + \sum_{s'} P(s' \mid s, a)\,[\gamma \Phi(s') - \Phi(s)].$$

       `value_iteration` fonksiyonunun döndürdüğü $\tilde V$ değerlerinin her durumda $\tilde V(s) = V^*(s) - \Phi(s)$ eşitliğini sağladığını ve şekillendirilmiş en iyi politikanın özgün ödül altında `pi_star` ile aynı değere sahip olduğunu doğrulayın (*sol* ile *sağ* komutlarının berabere kaldığı hücre 6'da iki politika farklılaşabilir). Ardından orada duran bir benzeticinin yapacağı gibi terminal durumlarda şekillendirme terimini kaldırın ve en iyi politikanın özgün ödül altındaki değerini yeniden hesaplayın. Son olarak terminal durumlarda $\Phi$ değerini sıfıra ayarlayıp işlemi tekrarlayın.

    *Sutton ve Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Alıştırma 3.15 ve 3.16'dan uyarlanmıştır.*
   :exlabel:`ex_mdp-reward-design-its-failure`

<!--en:9a9f64f2-->
1. [extended] **Geri aktarım bütçeleri.** ●● :numref:`subsec_vi_policy_iteration` içindeki politika yinelemesi her biri tek bir tam doğrusal çözüm içeren yalnızca iki tura ihtiyaç duyarken, değer yinelemesi değerlerini belgelemek için 164 taramaya ihtiyaç duydu. Çok sayıda durum olduğunda doğrudan çözüm aşırı pahalıdır ve değerlendirme onun yerine taramalarla yapılır. Maliyeti *geri aktarım* cinsinden ölçün: tek bir geri aktarım bir durum-eylem çifti için :eqref:`eq_value_iteration` köşeli parantezini bir kez hesaplar; dolayısıyla bir değer yinelemesi taraması $|\mathcal{S}||\mathcal{A}|$ geri aktarıma, belirlenimci bir politikanın değerlendirme taraması ise $|\mathcal{S}|$ geri aktarıma mal olur.
   *Değiştirilmiş politika yinelemesi* :cite:`Puterman.1994` iki algoritma arasında aradeğerleme yapar. $U_0 = 0$ tablosundan başlar. $k$. tur, $U_k$ tablosunun $\pi_k$ açgözlü politikasını da veren bir değer yinelemesi taraması yapar ve ardından mevcut tablodan başlayarak $\pi_k$ için $m$ adet :eqref:`eq_policy_eval` taraması uygular. :eqref:`eq_policy_eval` içindeki $\mathcal{T}^{\pi_k}$ operatörüyle bir tur $U_{k+1} = (\mathcal{T}^{\pi_k})^{m+1} U_k$ biçiminde yazılır. $m = 0$ için bu değer yinelemesidir; $m \to \infty$ iken politika yinelemesine dönüşür.
    1. $V_k = \mathcal{T}^k U_0$ değer yinelemesinin ara tabloları olsun. $\mathcal{T} U_0 \geq U_0$ koşulunun her $k$ ve her $m$ için $V_k \leq U_k \leq U_{k+1} \leq V^*$ eşitsizliğini gerektirdiğini gösterin ve bu öncülün FrozenLake üzerinde sağlandığını doğrulayın. Buradan eşit sayıda tur sonunda değiştirilmiş politika yinelemesinin $V^*$ çözümünden hiçbir zaman değer yinelemesinden daha uzakta olmadığı sonucunu çıkarın.
    1. Değiştirilmiş politika yinelemesini gerçekleştirin ve $\gamma = 0.95$ değerinde kaygan $4 \times 4$ ve $8 \times 8$ haritalar üzerinde $m \in \{0, 1, 5, 20, 100\}$ için her taramadan sonra mevcut $U$ tablosunun $\|U - V^*\|_\infty$ hatasını birikimli geri aktarım sayısına karşı çizin.
    1. Büyük $m$ değerleri için eğrilerin şeklini açıklayın. Hata açgözlü adımlar arasında neden duraklar?
    1. b şıkkını $\gamma = 0.99$ değerinde tekrarlayın. $\gamma \to 1$ iken en az geri aktarımla $10^{-6}$ hatasına ulaşan $m$ değeri nasıl hareket eder?
   :exlabel:`ex_value-iter-backup-budgets`

<!--en:ce0b2b04-->
[Tartışmalar](https://d2l.discourse.group/t/36795)

<!--en:1b62fa42-->
Dinamik Programlama<br>**durum ve eylem değerleri · Bellman beklenti ve optimalite denklemleri · daralma ve sertifikalar · politika yinelemesi · riskten kaçınan denetim**

<!--en:555c188b-->
::: {.slide title="Kaygan Buzda Yerel Uzaklık Neden Başarısız Olur?"}

<!--en:b0445376-->
[Motivasyon ve Zihinsel Model]{.kicker}

<!--en:8da6cdaa-->
Sakin buzda 6 hamlelik en kısa yolu izlemek her zaman hedefe ulaşır; kaygan buzda aynı en kısa yol politikası epizotların yalnızca **$4.5\%$** kadarında başarılı olur:

<!--en:bf686d10-->
- **Bağlaşık çok aşamalı kararlar:** Hücre 9'da *sağ* komutu sakin buzda hedefe yaklaştırır ama kaygan buzda üç seferin birinde delik 5'e iner.

<!--en:b83836a8-->
- **Güvenlik ve gecikme:** *Aşağı* hiçbir zaman delik 5'e girmez, ancak üç seferin ikisinde yana, hücre 8 veya 10'a kayar.

<!--en:322d3848-->
- **Bellman'ın temel içgörüsü:** Eylemleri tek adımlık uzaklıkla sıralayamayız; her hücreyi oradan hâlâ ulaşılabilecek toplam gelecek getirisiyle puanlamamız gerekir.

<!--en:3bb12176-->
::: {.slide title="Durum-Değer ve Eylem-Değer Fonksiyonları"}

<!--en:92fe9cf1-->
[Durumları ve Komutları Puanlama]{.kicker}

<!--en:3889dc13-->
- **FrozenLake üzerinde yorumu:** $V^\pi(s)$, her varış adımı $t$ için $\gamma^t$ ile ağırlıklandırılmış olarak $s$ durumundan hedefe ulaşma olasılığıdır.

<!--en:cde3de2b-->
- **Eylem değeri $Q^\pi(s, a)$:** Adım $0$'da $a$ eylemine bağlanır, sonrasında $\pi$ politikasını izleyerek $V^\pi(s) = \sum_a \pi(a \mid s) Q^\pi(s, a)$ bağıntısını sağlar.

<!--en:66b77e0a-->
::: {.slide title="Bellman Beklenti Denklemleri ve Tensör Geri Aktarımı"}

<!--en:34c79b0f-->
[Özyinelemeli Tek Adımlık İleri Bakış]{.kicker}

<!--en:ac872332-->
Bir yörüngeyi ilk adımından sonra bölmek ve Markov özelliğini kullanmak sonsuz ufuklu toplamı komşu durumlar boyunca bağlaşık bir doğrusal sisteme dönüştürür:

<!--en:2ce38032-->
- **Tek adımlık geri aktarım parantezi:** Herhangi bir $\mathbf{V} \in \mathbb{R}^{|\mathcal{S}|}$ değer vektörü için tüm $(s, a)$ çiftleri boyunca parantez içindeki ileri bakış tek bir matris-vektör çarpımıdır:

<!--en:f651b358-->
::: {.slide title="Bellman Optimalite Denklemleri"}

<!--en:dcdc949b-->
[En İyi Oyunu Karakterize Etme]{.kicker}

<!--en:d7967fea-->
- **Eylem değeri optimalitesi:** $Q^*(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \max_{a'} Q^*(s', a')$.

<!--en:51cf7fc7-->
- **Model tabanlı ve modelsiz çıkarım:** $V^*$ içinden $\pi^*$ çıkarmak $P$ ve $r$ ile bir ileri bakış gerektirirken $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$ hiçbir model gerektirmez.

<!--en:087c261e-->
::: {.slide title="Tam ve Örneklenmiş Bellman Geri Aktarımlarını Görselleştirme"}

<!--en:2f96d869-->
[Geri Aktarım Ağacı Diyagramları]{.kicker}

<!--en:54c6716a-->
Her Bellman denklemi bir kök düğümdeki değeri kendisinden bir adım aşağıdaki değerlerden birleştirir:

<!--en:d1e1c032-->
- **Beklenti ve optimalite (a–c):** $V^\pi$ ve $Q^\pi$ politika eylemleri $\pi(a \mid s)$ üzerinden ortalama alırken optimalite operatörü eylem ortalamasını (yay olarak çizilen) $\max_a$ ile değiştirir.

<!--en:60cb5163-->
- **Örneklenmiş geri aktarım (d):** $P$ bilinmediğinde (§{sec_qlearning}), öğrenici $P(s' \mid s, a)$ üzerinden toplamak yerine gerçekleşen tek bir ortam geçişini (mavi çizgi) izler.

<!--en:664cb022-->
::: {.slide title="Değer Yinelemesi: Bellman Operatörünü Tarama"}

<!--en:19e495e0-->
[Sabit Nokta Yinelemesi]{.kicker}

<!--en:eb14323f-->
**Bellman optimalite operatörü** $\mathcal{T}$, herhangi bir $V$ değer tablosunu en iyi tek adımlı ileri bakışına $(\mathcal{T}V)(s) = \max_a \big[r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V(s')\big]$ eşler:

<!--en:0712e503-->
- **Sabit nokta karakterizasyonu:** En iyi değer tablosu $V^*$, $V^* = \mathcal{T}V^*$ eşitliğini sağlar; değer yinelemesi $V_0 = \mathbf{0}$ noktasından başlar ve $V_{k+1} = \mathcal{T}V_k$ kuralını tekrar tekrar uygular.

<!--en:aed428c2-->
::: {.slide title="Durgun Buz Üzerinde Dalga Cephesi Yayılımı"}

<!--en:7293394c-->
[Belirlenimci En Kısa Yol Limiti]{.kicker}

<!--en:d537fd9b-->
Geçişler belirlenimci olduğunda değer yinelemesi tam değerleri hedeften geriye doğru her taramada bir halka yayar:

<!--en:a84e6853-->
- **Kapalı biçimli durgun buz değerleri:** Deliklerin etrafından en kısa yolu $j$ hamle süren bir hücrenin tam değeri $V^*(s) = \gamma^{j-1}$ olur.

<!--en:64155355-->
- **6 taramada sonlu bitiş:** $k$. tarama $k$ uzaklığındaki tüm hücreleri kesinleştirir; başlangıç hücresi ($j = 6$) beş tarama boyunca $0$ değerinde kalır ve 6. taramada $\gamma^5 = 0.774$ değerine kilitlenir.

<!--en:052ba08a-->
- **Kaymalar neden analiz gerektirir:** Stokastik kaymalar ($14 \leftrightarrow 13$ gibi) döngüler oluşturarak tüm durumları sonsuz sayıda tarama boyunca birbirine bağlar.

<!--en:d2d8b543-->
::: {.slide title="Supremum Normunda Bellman Operatörünün Daralması"}

<!--en:d1b75494-->
[Değer Yinelemesi Neden Her Zaman Yakınsar?]{.kicker}

<!--en:67832d9a-->
$\|V\|_\infty = \max_s |V(s)|$ supremum normunda $\mathcal{T}$, herhangi iki değer tablosu arasındaki farkı en az $\gamma$ çarpanıyla küçültür:

<!--en:9ad3ea62-->
- **İki eşitsizlikle ispat:** Birincisi, $P(\cdot \mid s, a)$ üzerinden alınan ortalama $\max_{s'} |V(s') - V'(s')|$ değerini aşamaz; ikincisi, $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$ sağlanır.

<!--en:45740789-->
- **İç içe geometrik yuvarlar:** $r_0 = \|V_0 - V^*\|_\infty$ uzaklığından başlayarak $k$. tarama, $V^*$ çevresindeki $\gamma^k r_0$ yarıçaplı supremum normu karesinin içine düşer.

<!--en:792cbb83-->
::: {.slide title="Teklik, Yakınsama Hızı ve Sertifikalar"}

<!--en:52f43092-->
[Daralmanın Dört Sonucu]{.kicker}

<!--en:f7f52528-->
1. **Tek sabit nokta:** $V = \mathcal{T}V$ ve $V' = \mathcal{T}V'$ olması $V = V' = V^*$ eşitliğini gerektirir.

<!--en:f403a5dc-->
2. **Geometrik azalma:** $e_k \leq \gamma^k e_0$ hatası her taramada $\gamma$ çarpanıyla küçülür.

<!--en:c01a676b-->
3. **Gözlemlenebilir durdurma sertifikası:** Ardışık yinelemeleri ve $\gamma/(1-\gamma)$ ufuk çarpanını kullanarak gerçek uzaklığı üstten sınırlar.

<!--en:e217d5e1-->
::: {.slide title="Durgun ve Kaygan Buzda En İyi Değerler ve Politikalar" layout="tight"}

<!--en:7194fcf9-->
[FrozenLake Görevini Tam Olarak Çözme]{.kicker}

<!--en:227b84e0-->
Kaygan FrozenLake üzerinde değer yinelemesi çalıştırmak hücre 9 sorusunu yanıtlar ve stokastik kaymaların en iyi davranışı ne ölçüde yeniden şekillendirdiğini ortaya koyar:

<!--en:5a4d2891-->
- **Hücre 9'da güvenlik kazanır:** $Q^*(9, \textrm{down}) = 0.375$ değeri $Q^*(9, \textrm{right}) = 0.289$ değerini geçer; delik 5'ten kaçınmak üç seferin ikisinde yana kaymaya değer.

<!--en:bd399c64-->
- **Her yerde daha düşük değerler:** Kaymalar $V^*(s_0)$ başlangıç durumu değerini $0.774$ düzeyinden $0.180$ düzeyine düşürür; hedefe bitişik hücre 14 bile $1.000$ değerinden $0.724$ değerine geriler.

<!--en:91639a44-->
::: {.slide title="Ampirik Yakınsama ve Durdurma Kuralları" layout="tight"}

<!--en:5293367e-->
[Doğruluğu Belgeleme]{.kicker}

<!--en:5ac981b8-->
$\|V_k - V^*\|_\infty$ gerçek uzaklığını $\gamma^k e_0$ önsel sınırıyla ve gözlemlenebilir sertifikayla karşılaştırmak yaygın bir durdurma tuzağını gözler önüne serer:

<!--en:e568236a-->
- **Ham değişime göre durmak erkendir:** $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ koşuluyla durmak 128. taramada sonlanır; oysa gerçek hata hâlâ $1.1 \times 10^{-5}$ düzeyindedir (toleransın $11\times$ üzerindedir).

<!--en:e2bcfc15-->
- **Sertifikanın güvenilirliği:** $\frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ koşulunu beklemek, gerçek hatanın 158. taramada $10^{-6}$ eşiğini geçmesinden yalnızca 6 tarama sonra, 164. taramada durur.

<!--en:8e5a53e1-->
::: {.slide title="Politika Değerlendirme: Taramalar ve Doğrudan Doğrusal Çözüm" layout="tight"}

<!--en:5ceb004b-->
[Sabit Bir Politikayı Puanlama]{.kicker}

<!--en:7b898573-->
- **Doğrusal Bellman sistemi:** Sabit bir $\pi$ politikası altında $P_\pi(s' \mid s) = \sum_a \pi(a \mid s)P(s' \mid s, a)$ olmak üzere $V^\pi = r_\pi + \gamma P_\pi V^\pi$ sağlanır.

<!--en:f74ed5d1-->
- **Tam matris çözümü:** $\gamma < 1$ için $V^\pi = (I - \gamma P_\pi)^{-1}r_\pi$ formülü, tekdüze politikanın $V(s_0) = 0.0078$ başlangıç değerini tek bir $O(|\mathcal{S}|^3)$ çözümde verir.

<!--en:34bf1fdc-->
::: {.slide title="Politika Değerlendirme: Taramalar ve Doğrudan Doğrusal Çözüm (Kod)" layout="tight"}

<!--en:5ceb004b-2-->
[Sabit Bir Politikayı Puanlama]{.kicker}

<!--en:1ef322e5-->
::: {.slide title="Politika İyileştirme ve Politika Yinelemesi"}

<!--en:a68c6885-->
[Howard'ın Monoton İyileştirme Döngüsü]{.kicker}

<!--en:b2d65eab-->
$\pi'(s) = \mathrm{argmax}_a Q^\pi(s, a)$ aracılığıyla $V^\pi$ değerine göre açgözlü hareket etmek, her durumda $V^{\pi'}(s) \geq V^\pi(s)$ monoton iyileşmesini güvence altına alır:

<!--en:ffe9bd9d-->
- **Monotonlukla ispat:** Açgözlülük $\mathcal{T}^{\pi'}V^\pi = \mathcal{T}V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$ eşitsizliğini sağlar; monoton $\mathcal{T}^{\pi'}$ operatörünün tekrar tekrar uygulanması $V^\pi \leq (\mathcal{T}^{\pi'})^k V^\pi \to V^{\pi'}$ yakınsamasını verir.

<!--en:c9296845-->
- **Eşitliklere dayanıklı sonlandırma:** `argmax` indislerinin değişip değişmediğine bakmak yerine (hücre 6 gibi eşit değerli eylemlerde döngüye girebilir), her yerde $\max_a Q^\pi(s, a) \leq V^\pi(s) + \varepsilon$ sağlandığında durulur.

<!--en:089ab257-->
::: {.slide title="Genelleştirilmiş Politika Yinelemesi (GPI)"}

<!--en:e8a031aa-->
[Değerlendirme ve İyileştirmeyi İç İçe Geçirme]{.kicker}

<!--en:e8e7fa98-->
Politika yinelemesi ve değer yinelemesi, $V^\pi$ yönündeki değer değerlendirme adımlarıyla $\textrm{greedy}(V)$ yönündeki açgözlü iyileştirme adımlarını ardışık olarak uygulayan **Genelleştirilmiş Politika Yinelemesi** çerçevesinin iki uç noktasıdır:

<!--en:2e221f6d-->
- **Politika yinelemesi:** Her açgözlü adımdan önce tam değerlendirmeyi ($V = V^\pi$) tamamlar; FrozenLake üzerinde tekdüze politikanın değerleri üzerindeki daha ilk açgözlü adım $\pi^*$ politikasını verir (toplam 2 çözüm).

<!--en:e7b054f2-->
- **Değer yinelemesi:** İyileştirmeden önce tek bir değerlendirme taraması yapar; $V^*$ tablosunu belgelemek 164 tarama ($10{,}496$ geri aktarım) sürse de açgözlü politikası 14. taramada ($896$ geri aktarım) $\pi^*$ politikasına kilitlenir.

<!--en:3966e81e-->
::: {.slide title="Kaymaya Duyarlı En İyi Politika En Kısa Yolu 16'ya 1 Geride Bırakır"}

<!--en:f45c4686-->
[Tam Hesap ve Monte Carlo Başarı Oranları]{.kicker}

<!--en:96b69d9c-->
$\gamma = 1$ değerinde 100 tarama üzerinden politikaları değerlendirmek, Gymnasium'un 100 adımlık sınırı içinde hedefe ulaşma olasılığını tam olarak verir ve 2000 epizotluk Monte Carlo açılımlarıyla örtüşür:

<!--en:020fd65c-->
- **Çarpıcı sağkalım farkı:** Kaymaya duyarlı en iyi politika $\pi^*$ epizotların **$73.0\%$** kadarında hedefe ulaşırken, durgun buz en kısa yolu **$4.5\%$** ve rastgele oyun **$1.4\%$** oranında kalır.

<!--en:6efb5c1a-->
::: {.slide title="En İyi Politika Neden Hedeften Uzağa Yürür?"}

<!--en:319135b6-->
[Hücreler Genelinde Risk Analizi]{.kicker}

<!--en:2c7b8016-->
Sonlanma öncesindeki beklenen hücre ziyaretleri için $(I - P_\pi^\top)\,\mathbf{v} = \mathbf{e}_{s_0}$ sistemini çözmek, epizotların tam olarak nerede deliklere düştüğünü ortaya çıkarır:

<!--en:890dbc6a-->
- **Kalkan olarak duvara çarpma:** Beş hücrede (0, 1, 3, 4, 14) $\pi^*$ *duvara doğru* komut verir; böylece amaçlanan yön yerinde kalır ve her iki dik kayma deliklerden uzak durur.

<!--en:027d43c0-->
- **Hedeften uzağa yönelme:** Dört hücrede (2, 6, 8, 10) $\pi^*$ hedeften uzağa bakarak tek adımlı delik riskini hücre 6 (delik 5 ve 7 ile çevrilidir ve düşüşlerin tüm $22\%$ kısmı burada gerçekleşir) dışındaki her yerde $0$ düzeyine indirir.

<!--en:9b643a1a-->
::: {.slide title="Saf Yaklaşma Bonusları En İyi Oyunu Nasıl Bozar?"}

<!--en:b6946204-->
[Ödül Şekillendirme Doğrulaması]{.kicker}

<!--en:1795567c-->
Şekillendirilmiş $\tilde{r}(s, a) = r(s, a) + b \sum_{s'} P(s' \mid s, a)\mathbf{1}(\ell(s') < \ell(s))$ MDP'si üzerinde değer yinelemesi kullanmak, saf ilerleme bonuslarının kaygan buzda $\pi^*$ politikasını bozduğunu kanıtlar:

<!--en:e4faffb7-->
- **Yıkıcı döngüye girme ($b = 0.3$):** Şekillendirilmiş en iyi politika, hücre 13'e geri dönüp bonus toplamak için hücre 14'te *sol* (`<`) komutu verir; böylece $2.15$ şekillendirilmiş değer kazanırken **$0.000$ gerçek hedef değeri** elde eder.

<!--en:d001c7e5-->
- **Potansiyel tabanlı değişmezlik (Ng vd., 1999):** $\tilde{r} = r + \gamma\Phi(s') - \Phi(s)$ ile şekillendirme her politikanın değerini aynı $-\Phi(s)$ miktarında kaydırır ($\tilde{V}^\pi = V^\pi - \Phi$) ve $\pi^*$ politikasını değişmez bırakır.

<!--en:95ccbec2-->
::: {.slide title="Kavram Kontrolü: Bellman Denklemleri ve Daralma"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:7e2f748c-->
Dinamik programlamaya ilişkin şu üç soruyu yanıtlayın:

<!--en:279e30a8-->
1. **Hücre 14'te Bellman denklemi:** Hücre 14 alt duvar üzerinde hedefin solunda yer alır. $\pi$ hücre 14'te *aşağı* komutu veriyorsa, $V^\pi(14)$ için Bellman beklenti denklemini $V^\pi(13)$ ve $V^\pi(14)$ cinsinden yazın.

<!--en:09bf1316-->
2. **Daralma ve sertifikalar:** $\gamma = 0.95$ ise ve ardışık değer yinelemesi taramaları $\|V_k - V_{k-1}\|_\infty = 10^{-5}$ eşitliğini sağlıyorsa, sertifika $\|V_k - V^*\|_\infty$ üzerine hangi üst sınırı koyar?

<!--en:37a95d2a-->
3. **Eylem değerleri ve durum değerleri:** En iyi tablolara yakınsadıktan sonra bir etmen neden $P(s' \mid s, a)$ dağılımını bilmeden $Q^*$ üzerinden en iyi biçimde hareket edebilirken, $V^*$ üzerinden hareket etmek hâlâ $P$ bilgisini gerektirir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:8f71996d-->
1. *Aşağı* komutu her biri $1/3$ olasılıkla alt duvara çarpar (14'te kalır), sola 13'e kayar ya da sağa hedefe kayar (ödül 1, değer 0): $V^\pi(14) = \frac{1}{3} + \frac{\gamma}{3}[V^\pi(13) + V^\pi(14)]$.

<!--en:b1dfe87c-->
2. Sertifika eşitsizliği uyarınca $\|V_k - V^*\|_\infty \leq \frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty = 19 \times 10^{-5} = 1.9 \times 10^{-4}$ bulunur.

<!--en:b1226b0e-->
3. $Q^*(s, a)$ halihazırda $P(\cdot \mid s, a)$ geçiş dağılımı üzerinden ortalama aldığı için açgözlü seçim yalnızca $\mathrm{argmax}_a Q^*(s, a)$ işlemidir; oysa $V^*$ için $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V^*(s')$ toplamının hesaplanması gerekir.

<!--en:ab5fb31e-->
::: {.slide title="Özet: Dinamik Programlama Yöntemleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:4f8b270a-->
| Yöntem / operatör | Matematiksel güncelleme | Hesaplama maliyeti ve güvence |

<!--en:075d9f66-->
| **Bellman beklentisi $\mathcal{T}^\pi$** | $(\mathcal{T}^\pi V)(s) = \sum_a \pi(a \mid s)[r + \gamma \sum_{s'} P V(s')]$ | Doğrusal $\gamma$-daralması; sabit nokta $V^\pi = (I - \gamma P_\pi)^{-1}r_\pi$ |

<!--en:c0cccee4-->
| **Bellman optimalitesi $\mathcal{T}$** | $(\mathcal{T}V)(s) = \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V(s')]$ | $\|\cdot\|_\infty$ normunda doğrusal olmayan $\gamma$-daralması; tek sabit nokta $V^*$ |

<!--en:d9315a92-->
| **Değer yinelemesi** | $V_0 = \mathbf{0}$ başlangıcından $V_{k+1} = \mathcal{T}V_k$ | Tarama başına $O(|\mathcal{S}|^2|\mathcal{A}|)$; hata $\leq \frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty$ |

<!--en:e0ca16e9-->
| **Politika yinelemesi** | $V^{\pi_k} = \mathcal{T}^{\pi_k}V^{\pi_k}$ çöz, $\pi_{k+1} = \mathrm{argmax}_a Q^{\pi_k}$ ata | Tam çözüm başına $O(|\mathcal{S}|^3)$; göl üzerinde 2 dış turda yakınsar |

<!--en:93c77c3d-->
| **Potansiyel şekillendirme** | $\tilde{r}(s, a, s') = r(s, a) + \gamma\Phi(s') - \Phi(s)$ | $\tilde{Q}^*(s, a) = Q^*(s, a) - \Phi(s)$ kaymasıyla $\pi^*$ politikasını tam korur |
