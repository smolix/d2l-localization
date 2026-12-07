<!--en:6e4c07ac-->
# Yumuşak Aktör-Eleştirmen

<!--en:36dcbe6a-->
:numref:`sec_deeprl` sonunda bir politika ağı bir sarkacı yukarı savurup dengede tutmayı öğrendi, ancak bunu yalnızca birkaç yüz bin ortam adımından sonra başarabildi. 1600 adımlık her yığın tek bir güncellemeyi besledi ve ardından çöpe atıldı. Bir benzetici bu tür adımları ucuz kılar. Bir robot kolu ise kılmaz: her adım gerçek zaman alır, donanımı aşındırır ve bir şeyleri kırma tehlikesi taşır. Bu kısım, bir etmenin aynı denetleyiciyi birkaç bin adımdan nasıl öğrenebileceğini sorar.

<!--en:bb369864-->
Daha önce karşılaştığımız iki fikir kazancın büyük kısmını taşır. :numref:`sec_dqn` içinde eğitim yapılan geçmiş geçişler tamponu olan deneyim tekrarı, bir eleştirmen daha eski bir politikanın seçtiği eylemlerden öğrenebildiği sürece her geçişin bir yerine pek çok güncellemeyi beslemesini sağlar. Ardından :numref:`sec_deeprl` içindeki yol boyu gradyan, bu eleştirmenin doğrudan eylemin kendisi üzerinden türevini alarak aktörü hareket ettirir. DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016` bu ikisini belirlenimci bir aktörle birleştirdi ve kırılgan çıktı; çünkü kendi eleştirmenini tırmanan bir aktör eleştirmenin hatalarını da tırmanır. TD3 :cite:`Fujimoto.vanHoof.Meger.2018` bunun büyük kısmının izini :numref:`subsec_dqn-max-bias` içindeki maksimizasyon yanlılığına sürdü ve düşük olana güvenerek iki eleştirmen eğitti. Yumuşak Aktör-Eleştirmen (SAC) :cite:`Haarnoja.Zhou.Abbeel.ea.2018,Haarnoja.Zhou.Hartikainen.ea.2018` her iki onarımı da korur ve üçüncü bir fikir olan :numref:`sec_regularized` içindeki entropi ödülünü ekler. Politikaya rastgele kaldığı için ödeme yapılır; böylece kendi eleştirmenine karşı eğitilen bir aktör, eleştirmenin o an tercih ettiği eylem üzerine çökmek yerine keşfetmeyi sürdürür.

<!--en:7d62f33b-->
Tek cümleyle SAC, politikanın entropisini ödüle ekler, ortaya çıkan değeri yeniden oynatılan geçişlerden politika dışı olarak öğrenir ve kendi örneklediği eylem üzerinden eleştirmenin türevini alarak aktörü hareket ettirir. İki ayrıntı özen gerektirir. $[-2, 2]$ aralığına hapsedilmiş bir tork, doğru yoğunluğa sahip sınırlı bir politikaya ihtiyaç duyar; çünkü gradyan artık eylemin içinden akar. Ayrıca entropinin ağırlığı ödülün ölçeğine uymalıdır; bu yüzden SAC onu sabitlemek yerine öğrenir. Entropi düzenlileştirmeli amacın değerlendirme ve iyileştirme adımlarını türetir, sınırlı politikayı kurup denetler, güncellemeyi bir araya getirir ve ardından sarkacın kaç adıma ihtiyaç duyduğunu ve eleştirmenin tahminlerine ne ölçüde güvenilebileceğini ölçeriz.

<!--en:37de964a-->
Çalışma örneğimiz :numref:`sec_deeprl` içindeki Pendulum ortamıdır. Bir sarkaç motorlu bir milden sarkar. Etmen, $\vartheta$ dik konumdan ölçülen açı olmak üzere $(\cos\vartheta, \sin\vartheta, \dot\vartheta)$ gözlemini alır ve bir $u \in [-2, 2]$ torku uygular. Her adımın maliyeti $\vartheta^2 + 0.1\,\dot\vartheta^2 + 0.001\,u^2$ kadardır; dolayısıyla en altta hareketsiz sarkan bir sarkaç ($\vartheta = \pi$) diğer tüm durgun konumlardan daha fazla olacak biçimde adım başına $\pi^2 \approx 9.9$ maliyet üretir. Bir epizot 200 adım sürer. Tekdüze rastgele torklar yaklaşık $-1{,}200$ getiri üretirken, yukarı savurup dengede tutan bir denetleyici yaklaşık $-200$ veya daha iyi getiri üretir. Aşağıdaki her çalıştırma en çok 20 000 ortam adımı atar ve her yapılandırma üç tohumla eğitilir; $c = 2$ eylem ölçeğidir. Adım aralıkları ve bir durumun çalıştırmalar genelinde ne sıklıkla gerçekleştiğine ilişkin ifadeler yapılandırma başına yirmi çalıştırma üzerinde doğrulandı.

<!--en:c4abc28d-->
## Maksimum Entropi Amacı

<!--en:b2c3e389-->
### Ödül Olarak Entropi

<!--en:24fb225a-->
:numref:`sec_regularized` içinde beklenen ödülden $\beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ çıkarılarak bir politika sabit bir $\pi_{\textrm{ref}}$ referans politikasının yakınında tutulmuştu; burada $\beta > 0$ ıraksamayı ödüle karşı ağırlıklandırır. Referans $|\mathcal{A}|$ eylem üzerinde tekdüze olduğunda, $H(\pi) = -\mathbb{E}_{a \sim \pi}[\log \pi(a)]$ politikanın entropisi olmak üzere $D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log|\mathcal{A}| - H(\pi)$ olur. Bu durumda ceza, bir entropi bonusu artı hiçbir politikanın değiştiremeyeceği bir sabittir. Aynı durum Pendulum ortamının tork aralığı için de geçerlidir: $[-2, 2]$ üzerindeki tekdüze yoğunluk bu aralıktaki herhangi bir yoğunluğun en büyüğü olan $\log 4 \approx 1.39$ nat entropiye sahiptir ve $\log 4$ terimi $\log|\mathcal{A}|$ teriminin yerini alır. SAC bu bonusu her adımda uygular:

<!--en:fa8bfbc3-->
Etmen ziyaret ettiği her durumda her bir nat entropi için $\beta$ birim ödül toplar; dolayısıyla $\beta$ *sıcaklığı* nat başına ödül birimine sahiptir. :numref:`sec_regularized` içindeki $\beta$ harfini koruyoruz. SAC makaleleri $\alpha$ yazar; bu kitapta ise bu harf zamansal fark öğrenmesinin adım boyudur.

<!--en:26d25071-->
:numref:`sec_ppo` içindeki aktör kaybında yer alan isteğe bağlı entropi bonusunun aksine bu terim amacın bir parçasıdır. Optimumu değiştirir ve birkaç eylemin neredeyse eşit derecede iyi olduğu her yerde en iyi politika rastgele kalır. Sürekli eylemler için $H$, bir yoğunluk üzerinden $-\pi \log \pi$ integrali olan diferansiyel entropidir ve birden kısa bir aralık üzerinde yoğunlaşan bir yoğunluk için negatiftir. Maksimum entropili pekiştirmeli öğrenme derin öğrenmeden daha eskidir :cite:`Ziebart.Maas.Bagnell.ea.2008`; SAC bunun politika dışı aktör-eleştirmenidir.

<!--en:70fa3051-->
Bu bölümün diğer yöntemleri gibi SAC de genelleştirilmiş politika yinelemesinin yaptığı gibi (:numref:`fig_rl_gpi`) iki tür adımı dönüşümlü olarak çalıştırır: değerlendirme adımı değer tahminlerini mevcut politikanınkilere taşırken, iyileştirme adımı politikayı bu tahminlerin desteklediği eylemlere taşır. Entropi her iki adımı da değiştirir. Herhangi bir ağ devreye girmeden önce iki eylemli bir durum bunun nasıl işlediğini gösterir.

<!--en:73554caf-->
### Elle Çözülen İki Eylem

<!--en:d8bf959d-->
Değerleri $Q = (1, 0)$ olan iki eylemli tek bir durumu ele alın ve $\beta = 0.5$ olsun. :numref:`sec_regularized` içinde KL düzenlileştirmeli optimumun referansı $e^{Q/\beta}$ ile çarpıp yeniden normalleştirdiği ve değerinin $\beta \log Z$ olduğu gösterilmişti. Tekdüze bir referansla,

<!--en:a0892825-->
Burada $\pi^\star = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$ olur. Entropisi $0.37$ nat ve $\mathbb{E}_{\pi^\star}[Q] = 0.88$ olduğundan yumuşak değer $0.88 + 0.5 \cdot 0.37 = 1.06$ bulunur; bu da $0.5 \log(e^2 + 1)$ değerine eşittir. Yumuşak değer katı maksimum olan $1$ değerini aşar: eğilmiş politika beklenen değerden $0.12$ feda eder ve entropi bonusundan $0.18$ kazanır. Sonrası için ikinci bir olgu daha önemlidir. $Q(a) - \beta \log \pi^\star(a)$ parantezi her iki eylem için de aynı değeri, yani $1 + 0.5 \cdot 0.13$ ve $0 + 0.5 \cdot 2.13$ ile ikisinde de $1.06$ değerini alır. Optimumda örneklenen tek bir eylem yumuşak değeri hatasız verir. Aşağıdaki hücre $\pi^\star$ dağılımını tekdüze politikayla ve neredeyse açgözlü bir politikayla karşılaştırır:

<!--en:2d7e293c-->
Eğilmiş politika $\beta \log Z = 1.063$ değerine ulaşırken diğer iki politika bunun gerisinde kalır: neredeyse açgözlü olan $1.018$, tekdüze olan ise $0.847$ değerindedir. Bu politikalar altında parantez içi iki eylem arasında farklılaşır (tekdüze politika için bir birim farkla); dolayısıyla örneklenen tek bir eylem yumuşak değerlerinin gürültülü bir tahminini verir. Tahmin yalnızca optimumda tamdır.

<!--en:bcbbe7ee-->
### Yumuşak Politika Değerlendirmesi

<!--en:50a48faf-->
Bir durumun yumuşak değeri gelecekteki ödülle birlikte orada toplanan entropiyi de sayar: $Q^\pi(s, a)$ sonraki tüm durumların entropi bonuslarını içerip $s$ durumunun kendisininkini içermemek üzere $V^\pi(s) = \mathbb{E}_{a \sim \pi}\big[Q^\pi(s, a) - \beta \log \pi(a \mid s)\big]$. :numref:`sec_actorcritic` içindeki eleştirmen, terminal bir durumda $r$ değerine kesilen tek adımlı $r + \gamma V(s')$ hedefine regrese edilmişti. SAC'nin eleştirmeni $Q$ fonksiyonunu öğrenir; dolayısıyla bir sonraki durumun değerine $Q$ cinsinden ihtiyaç duyar ve bunu örneklenen tek bir eylemle yukarıdaki özdeşlikten alır. $Q_{w^-}$, regresyon hedefinin her güncellemeyle birlikte hareket etmesini önleyen :numref:`sec_dqn` içindeki hedef ağ, yani $Q_w$ eleştirmeninin yavaş değişen bir kopyası olsun. Hedef şudur:

<!--en:b9a64894-->
Yeni olan tek terim, $-\beta \log \pi_\theta(\tilde{a}' \mid s')$, az önce çekilen eylem üzerinden tahmin edilen $s'$ durumundaki entropi bonusudur. $(s, a, r, s')$ geçişi deneyim tekrarı tamponundan gelir, ancak $\tilde{a}'$ mevcut politikadan taze çekilir; çünkü $V^\pi$ değerlendirilen politika altındaki bir beklentidir. Tampon ne olduğunu sağlar; politika ise bir sonraki adımda ne yapacağını sağlar.

<!--en:496c6d05-->
Tek bir çekiliş mevcut politikanın yumuşak değerini tahmin eder; dolayısıyla bu adım yumuşak politika değerlendirmesidir. Eğilmiş optimumun değerini hesaplayan :numref:`sec_regularized` içindeki log-sum-exp geri aktarımı değildir. İkisi yalnızca mevcut politika bu optimum olduğunda, yani iki eylemli durumda olduğu gibi parantez içinin her eylem için aynı olduğu noktada çakışır. Yumuşak değerlendirme, entropi bonusuyla genişletilmiş bir ödül için sıradan politika değerlendirmesidir; bu yüzden :numref:`sec_valueiter` içindeki argüman geçerlidir: değerlendirme operatörünün her uygulanışı en büyük hatayı $\gamma$ çarpanı kadar küçültür ve tekrarlanan uygulama $Q^\pi$ değerine yakınsar. Argüman sınırlı genişletilmiş ödüllere ihtiyaç duyar; dolayısıyla ödüllerin yanı sıra entropilerin de sınırlı olması gerekir. Bu koşul sonlu sayıda eylem için ve yoğunluğu sınırlı kalan (bizim de varsaydığımız) sürekli politikalar için sağlanır.

<!--en:e534471b-->
### Yumuşak Politika İyileştirmesi

<!--en:c738412e-->
İyileştirme adımı da herhangi bir politikanın düzenlileştirmeli amacının optimumun değerinden bir KL ıraksaması kadar geride kaldığını gösteren :numref:`sec_regularized` içinden gelir:

<!--en:76e2ad1a-->
burada $\pi^\star \propto \pi_{\textrm{ref}}\, e^{r/\beta}$ eğilmiş optimumdur. $r$ yerine $Q(s, \cdot)$ konulduğunda ve tekdüze bir referans alındığında, bir durumda $\mathbb{E}_\pi[Q] + \beta H(\pi)$ amacını maksimize etmek $D_{\textrm{KL}}\big(\pi \Vert e^{Q/\beta}/Z\big)$ ıraksamasını minimize etmekle aynıdır; çünkü ikisi $\pi$ politikasına bağlı olmayan $\beta \log Z$ kadar farklılaşır. Bir ağ politikası çoğunlukla eğilmiş dağılımı temsil edemez; bu yüzden SAC onu kendi ailesi içinde bu ıraksamada en yakın olan üyeye, yani *ters KL izdüşümüne* taşır. Bu yönde ıraksama, politikanın $e^{Q/\beta}$ değerinin küçük olduğu yere koyduğu her kütleyi cezalandırır; dolayısıyla eğilmiş dağılım birbirinden ayrık iki tepeye sahip olduğunda bir Gauss dağılımı ikisinin üzerine yayılmak yerine tepelerden birine yerleşir (:numref:`subsec_kl_direction`). Eylemi gürültünün türevlenebilir bir fonksiyonu olarak yazmak şu aktör kaybını verir:

<!--en:ae6c4e07-->
burada $z \sim \mathcal{N}(0, I)$ olup durumlar $\mathcal{D}$ deneyim tekrarı tamponundan çekilir. Kayıp yeni bir eylemin negatif yumuşak değeridir; dolayısıyla onu düşürmek eleştirmenin değerini ve entropiyi birlikte yükseltir; eylemi aralık içinde tutan $c \tanh$ sıkıştırması ise bir sonraki alt kısmın konusudur. Gradyanı :numref:`sec_deeprl` içindeki yol boyu gradyandır. Bir Gauss eylemi $a = \mu + \sigma z$ için bu gradyan $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}[Q'(\mu + \sigma z)]$ biçimindedir: bir puanı ağırlıklandırmak yerine doğrudan eylemin içinden türev alır ve o kısmın örneğinde puan fonksiyonunun $21.75$ varyansına karşılık tek örneklem varyansı $1.0$ çıkmıştı. Eyleme göre türevlenebilir bir eleştirmene ihtiyaç duyar. Ayrık eylemlerde ise beklenti eylemler üzerinden toplanır.

<!--en:0e967b2c-->
Her durumun maksimizasyonu tam olsaydı iyileştirme adımı yumuşak değeri her yerde yükseltirdi.

<!--en:d1c07b76-->
**Önerme.** Ödüller ve entropiler sınırlı olsun ve $\Pi$ ailesi $\pi_{\textrm{old}}$ politikasını içersin ve bir tablonun yaptığı gibi her durumdaki politikanın bağımsız seçilmesine izin versin. $\pi_{\textrm{new}}(\cdot \mid s)$ her $s$ durumunda $\Pi$ üzerinde $\mathbb{E}_{a \sim \pi}\big[ Q^{\pi_{\textrm{old}}}(s, a) \big] + \beta H(\pi(\cdot \mid s))$ değerini maksimize ediyorsa her yerde $V^{\pi_{\textrm{new}}} \geq V^{\pi_{\textrm{old}}}$ sağlanır.

<!--en:df01ce48-->
**İspat.** $\pi_{\textrm{new}}$ politikasının $s_t$ durumundaki entropisi için $H_t$ yazalım. $\pi_{\textrm{old}} \in \Pi$ olduğundan, $s_0 = s$ noktasındaki optimalite ve ardından gelen $Q^{\pi_{\textrm{old}}}(s, a) = r(s, a) + \gamma\, \mathbb{E}[V^{\pi_{\textrm{old}}}(s_1)]$ özdeşliği şunu verir:

<!--en:481a4431-->
Aynı eşitsizliği önce $V^{\pi_{\textrm{old}}}(s_1)$, ardından $V^{\pi_{\textrm{old}}}(s_2)$ ve bu şekilde $n$ kez uygulamak $V^{\pi_{\textrm{old}}}(s) \leq \mathbb{E}_{\pi_{\textrm{new}}}\big[ \sum_{t < n} \gamma^t (r_t + \beta H_t) \big] + \gamma^n\, \mathbb{E}\big[V^{\pi_{\textrm{old}}}(s_n)\big]$ sonucunu verir. Değerler sınırlı olduğundan $n \to \infty$ iken son terim sıfıra gider ve toplam $V^{\pi_{\textrm{new}}}(s)$ değerine yakınsar. $\blacksquare$

<!--en:700227f8-->
SAC, eleştirmen hâlâ öğrenmekteyken her kayıp üzerinde tek bir gradyan adımı atar; dolayısıyla önerme bizim çalıştırdığımız döngüyü değil tam algoritmayı betimler; :citet:`Haarnoja.Zhou.Abbeel.ea.2018` tam argümanı Ek B'de verir.

<!--en:757e46a5-->
## Sıkıştırılmış Gauss Politikası

<!--en:45adbc80-->
### Kırpma ve Yol Boyu Gradyan

<!--en:32bbb7d0-->
:numref:`sec_deeprl` içindeki Gauss politikası sınırsız bir tork çekiyor ve ortamın bunu $[-2, 2]$ aralığına kırpmasına izin veriyordu. Bu durum, hiçbir zaman eylem üzerinden türev almayan skor fonksiyonu tahmin edicisine zarar vermedi. Buna karşılık SAC algoritmasının yol boyu tahmin edicisi eylem üzerinden türev alır ve kırpma iki soruna yol açar. Aralığın dışında kırpma işleminin türevi sıfırdır; dolayısıyla sınırın ötesine düşen bir örnek, sınır torkunun en iyi eylem olduğu durumlarda bile aktöre hiçbir gradyan sağlamaz. Ayrıca kırpma, her bir sınırın ötesindeki tüm olasılık kütlesini doğrudan sınırın üzerine taşır; bu nedenle kırpılmış dağılımın sınırda yoğunluğu yoktur ve :eqref:`eq_sac_target` ile :eqref:`eq_sac_actor` ifadelerindeki $\log \pi$ tanımsız kalır. Bir Gauss dağılımından düzgün ve tersinir bir gönderimle elde edilen sınırlı bir dağılım her iki sorunu da ortadan kaldırır. :numref:`fig_rl_clip_vs_tanh`, kırpma işlemini kullanacağımız $2 \tanh u$ gönderimiyle yan yana koyar.

<!--en:2c4fc1ea-->
![Bir Gauss örneği olan $u$ değerinin $[-2, 2]$ aralığına kırpılması ve sıkıştırılması. (a) Kırpma işleminin sınırların ötesinde eğimi sıfırdır, bu yüzden oradaki bir örnek aktöre hiç gradyan vermez; $2 \tanh u$ ise her yerde pozitif eğime sahiptir. (b) $u \sim \mathcal{N}(0.7, 0.8^2)$ için kırpma, üst sınırın ötesindeki yaklaşık $0.05$ büyüklüğündeki olasılığı tek bir $a = 2$ eylemine taşır ve kırpılmış dağılımın orada yoğunluğu yoktur; sıkıştırma ise tüm aralık boyunca geçerli bir yoğunluk verir.](../img/mdl-rl-clip-vs-tanh.svg)

<!--en:53ca4a82-->
### Tanh Değişken Değiştirme İşlemi

<!--en:b8dfebb7-->
$u \sim \mathcal{N}\big(\mu_\theta(s), \sigma_\theta(s)^2\big)$ örneğini çekelim ve $a = c \tanh u$ ile sıkıştıralım. Bu gönderim düzgün ve artandır; dolayısıyla $u$ çevresindeki kısa bir aralık ile onun $a$ çevresindeki görüntüsü aynı olasılığa sahiptir ve görüntü $da/du = c\,(1 - \tanh^2 u)$ çarpanı kadar daha kısadır. Bu nedenle $a$ değişkeninin yoğunluğu, koordinat bazında bu çarpana bölünen Gauss yoğunluğudur:

<!--en:ea588970-->
Toplamdaki her terim, bir koordinatın sıkışması için Gauss log-yoğunluğunu düzeltir. :numref:`fig_rl_squashed_density`, tek bir ortalama ve yayılım için bu etkiyi gösterir. $a = 2$ yakınında sıkıştırma işlemi, $u$ dağılımının tüm üst kuyruğunu kısa bir eylem aralığına toplar; bu yüzden yoğunluk orada yükselir. Bu düzeltme olmadan ifade söz konusu sıkışmayı kaçırır ve integrali $1$ yerine $1.13$ değerini verir.

<!--en:155bcc5f-->
![Sıkıştırılmış Gauss dağılımı. (a) $u \sim \mathcal{N}(0.7, 0.8^2)$ yoğunluğu. (b) $a = 2\tanh u$ eyleminin yoğunluğu. :eqref:`eq_tanh_logdet` içindeki Jacobi terimiyle yoğunluğun integrali 1 olur ve sıkıştırmanın $u$ değişkeninin üst kuyruğunu kısa bir aralığa topladığı $a = 2$ yakınında yükselir. Bu terim olmadığında ifade, $\operatorname{arctanh}(a/2)$ noktasında okunan Gauss yoğunluğuna dönüşür; bunun integrali 1.13 çıkar ve söz konusu yığılmayı kaçırır.](../img/mdl-rl-squashed-density.svg)

<!--en:2ace714b-->
$\log c$ terimi aktörün gradyanını değiştirmez; ancak her log-yoğunluğu ve onunla birlikte raporlanan entropiyi ve hedefteki $\beta \log \pi$ terimini $\log 2 \approx 0.69$ nat kadar kaydırır. Raporlanan entropilerin gerçek tork dağılımının entropileri olması için bu terimi koruyoruz.

<!--en:be13197f-->
Politika ağı, :numref:`sec_deeprl` içindeki `GaussianHead` yapısıdır. Bir *gövde* öznitelikleri hesaplar, doğrusal bir katman bunları $\mu_\theta(s)$ ortalamasına eşler ve `state_std=True` ayarıyla ikinci bir doğrusal katman $[-5, 2]$ aralığına kıstırılmış $\log \sigma_\theta(s)$ değerini verir. SAC algoritması duruma bağlı bir yayılıma ihtiyaç duyar, çünkü entropi ödülü her durumda ödenir: tepede dengede duran bir sarkaç dar bir politikaya ihtiyaç duyarken, yukarı savrulan bir sarkaç geniş bir politika kullanabilir ve paylaşılan tek bir $\sigma$ her ikisini birden sağlayamaz. Gövde için :numref:`sec_deeprl` içindeki tek tanh katmanı yerine, aşağıdaki eleştirmenlerle aynı biçimde 64 birimli iki ReLU katmanı kullanıyoruz; yayımlanmış SAC gerçekleştirimleri aynı yapıyı 256 birimle kullanır. Kıstırma işlemi bizim çalıştırmalarımızda hiçbir zaman devreye girmez; burada $\log \sigma$ yaklaşık $-3.5$ değerinin üzerinde kalır ve kıstırmayı kaldırmak sonucu değiştirmez. Bunu bir koruma önlemi olarak tutuyoruz: $\sigma$ değerini sıfırdan uzak tutar, böylece hedefteki $\log\pi$ çöken bir yayılım yüzünden patlayamaz. Buna karşılık, sıkıştırma sınırının çok ötesine geçen bir ortalamanın hâlâ aşağı çekebildiği sıkıştırılmış eylem entropisini alttan sınırlamaz. Yaygın gerçekleştirimler bu değeri $[-20, 2]$ aralığına kıstırır.

<!--en:2f3ebfc4-->
`SquashedGaussianPolicy` bu başlığı sarar. `sample` metodu $u = \mu + \sigma z$ örneğini çeker ve kayıplar için her ikisi de türevlenebilir olmak üzere sıkıştırılmış eylemi log-olasılığıyla birlikte döndürür. `log_prob_u` metodu, örnekleyicinin sakladığı sıkıştırma öncesi $u$ değerinden :eqref:`eq_tanh_logdet` ifadesini hesaplar; böylece türevlenebilir yol üzerinde hiçbir ters hiperbolik tanjant yer almaz. `act` ortam için bir NumPy eylemi çeker, `act_logp` bu alt bölümün sonundaki ölçümler için böyle bir eylemi log-olasılığıyla birlikte döndürür ve her ikisi de $u$ örneğini `_draw` metodundan alır; `act_greedy` ise sıkıştırılmış ortalama olan $c \tanh \mu_\theta(s)$ değerini döndürür. Bir sonraki bölüm bu sınıfı yeniden kullandığı için sınıf kütüphaneye kaydedilir.

<!--en:579c1fce-->
`act` ve `act_logp` metotlarının paylaştığı `_draw` ile `act_greedy`, başlığı ağ başına tek bir ileri geçiş derleyen ve her çağrıda güncel parametreleri okuyan `d2l.forward_np` üzerinden çalıştırır (:numref:`sec_utils`); böylece her seferinde tek bir durumda eylem seçmek güncelleme sonrasında yeniden derleme gerektirmez.

<!--en:908645f6-->
`log_prob_u` içinde Gauss ve Jacobi terimleri, yığın üzerinden herhangi bir ortalama alınmadan önce eylem koordinatları üzerinden toplanır. Birini toplayıp diğerinin ortalamasını almak, Pendulum ortamının tek koordinatı için doğru yanıtı verirken daha büyük tüm eylem uzayları için yanlış sonuç üretir.

<!--en:95dc4a84-->
### Sayısal Olarak Kararlı Bir Log-Determinant

<!--en:9703249c-->
Doğrudan `log(1 - tanh(u)**2)` biçimi, $\tanh u$ değeri $1$ sayısına yaklaştığında birbirine neredeyse eşit iki sayıyı birbirinden çıkarır ve float32 biçimi $\tanh u$ değerini tam olarak $1$ sayısına yuvarladığında başarısız olur. $1 - \tanh^2 u = 4 e^{-2u} / (1 + e^{-2u})^2$ olduğundan logaritma alındığında

<!--en:98ad3da1-->
özdeşliği elde edilir; bu özdeşlik her $u$ için geçerlidir ve birbirine neredeyse eşit sayıların çıkarılmasını içermez; `log_prob_u` bunu kullanır. Aşağıdaki float32 hesabı doğrudan biçimi, $10^{-6}$ ekleyen yaygın korumalı sürümü ve kararlı biçimi karşılaştırır:

<!--en:afe5bd16-->
Doğrudan biçim, float32 gösteriminin $1 - \tanh^2 u$ için çok az basamak bıraktığı $u = 8$ değerinde bile hafifçe sapar ve $u = 10$ değerinden itibaren $-\infty$ olur. Koruma terimi sonsuzluğu önler, ancak $u = 8$ noktasında bir nattan fazla yüksek kalır ve $u = 10$ değerinden itibaren $\log 10^{-6} = -13.8155$ düzeyinde sabitlenir; dolayısıyla daha ileri doygunluğu artık algılamaz. Bunun sonucunda getiri eğrisi normal görünürken raporlanan entropi ve :eqref:`eq_sac_actor` içindeki entropi terimi bozulur.

<!--en:6d8cd9de-->
Normalleştirme, değişken değiştirme işlemi için ikinci ve bağımsız bir denetim sağlar. Yoğunluğu ince bir eylem ızgarası üzerinde değerlendiriyor, bu ızgara üzerinde sıkıştırmanın tersini alıyor ve Jacobi terimi varken ve yokken yamuk kuralıyla :eqref:`eq_tanh_logdet` ifadesinin integralini hesaplıyoruz:

<!--en:1354c8cb-->
Düzeltme varken yoğunluğun integrali her iki ayarda da $1.000000$ değerini verir; düzeltme yokken integraller $1.65$ ve $1.13$ çıkar. Bu hata Pendulum üzerindeki getiriyi neredeyse hiç değiştirmezken raporlanan her entropiyi yanlış hale getirir; bu denetim ise hiçbir eğitime gerek kalmadan hatayı yakalar. Izgara, $\operatorname{arctanh}$ fonksiyonunun sonsuz olduğu $\pm c$ sınırlarından $10^{-6}$ kadar önce durur; denetimin ılımlı $\sigma$ kullanmasının nedeni budur.

<!--en:cb93618d-->
## Algoritma

<!--en:359b81a7-->
### İkiz Eleştirmenler ve Polyak Hedefleri

<!--en:8afdde55-->
Gürültülü tahminlerin maksimumu yukarı yönlü yanlıdır (:numref:`subsec_dqn-max-bias`): aynı değere ilişkin, her biri sıfır ortalamalı ve $\sigma$ standart sapmalı gürültüyle sapan iki bağımsız tahminin maksimumu, gerçek değeri ortalama olarak yaklaşık $0.56\sigma$ kadar aşar. Eleştirmeninin gradyanını tırmanan bir aktör de aynı şeyi sürekli biçimde yapar. Eleştirmenin rastlantısal olarak aşırı tahmin ettiği eylemlere doğru yönelir ve özyükleme bu hatayı bir sonraki hedefe taşır. TD3 algoritmasını izleyen SAC, farklı ilklemelerden başlayan $Q_{w_1}$ ve $Q_{w_2}$ adlı iki eleştirmen eğitir ve hedefte bunların noktasal minimumunu kullanır:

<!--en:a1d4078b-->
Aynı biçimde, $Q_w$ yerine $\min_j Q_{w_j}$ konularak aktör kaybı olan :eqref:`eq_sac_actor` içinde de bu minimum kullanılır. Her iki eleştirmen de aynı $y$ hedefine doğru regresyon yapar. Uyuşmadıkları yerlerde minimum daha düşük olana inanır; dolayısıyla bu bilinçli olarak kötümser bir tahmindir. Bu alt bölümün sonunda söz konusu kötümserliğin neye mal olduğunu ve neyi önlediğini ölçüyoruz.

<!--en:f3f753b7-->
DQN algoritmasında olduğu gibi her eleştirmenin bir $w_j^-$ hedef kopyası vardır; ancak bu kopya :numref:`sec_dqn` içindeki gibi her 250 ortam adımında bir tamamen üzerine yazılarak yenilenmez. Her güncellemeden sonra çevrim içi ağırlıklara doğru yolun küçük bir $\nu$ kesri kadar ilerler:

<!--en:aa298a67-->
Bu *Polyak ortalaması*, yarı ömrü $\ln 2/\nu \approx 139$ güncelleme olan bir üstel hareketli ortalamadır; böylece regresyon hedefi sabit durup birden sıçramak yerine yavaşça kayar. Yalnızca eleştirmenlerin kopyaları vardır. Hedefteki $\tilde{a}'$ eylemi güncel politikadan gelir ve stokastik bir politika kendi hedeflerini yayılımı üzerinden ortaladığı için hedefin bu eylem üzerinde ek bir yumuşatmaya ihtiyacı yoktur. :numref:`fig_rl_sac_update`, bir güncellemenin parçalarının birbirine nasıl bağlandığını gösterir.

<!--en:81184639-->
![Bir SAC güncellemesi. Üst satır: güncel aktörden $s'$ durumunda çekilen taze bir $\tilde a'$ eyleminde hedef eleştirmenlerin hesapladığı yumuşak $y$ hedefi (ikisinin minimumundan $\beta \log \pi_\theta(\tilde a' \mid s')$ çıkarılmış hali). Orta satır: eleştirmenler $Q_{w_j}(s, a)$ değerini $y$ hedefine doğru regresyona sokar. Alt satır: aktör kaybı, eleştirmenler ve taze $\tilde a$ eylemi üzerinden aktöre ulaşır (kırmızı, yol boyu gradyan) ve sıcaklığın aynı log-olasılık üzerinde kendi kaybı vardır; kesikli turuncu ok, hedef eleştirmenlere yazan tek kenar olan Polyak güncellemesidir.](../img/mdl-rl-sac-update.svg)

<!--en:85cdf46e-->
### Otomatik Sıcaklık

<!--en:ab4f4804-->
Sabit bir $\beta$, ödül ile entropi arasında sabit bir değişim oranı belirler ve doğru oran ödülün birimlerine bağlıdır. Her ödülü $10$ ile çarpmak, en iyi politika üzerinde $\beta$ değerini $10$ sayısına bölmekle aynı etkiyi yaratır (:exref:`ex_sac-quadratic-critic` numaralı alıştırma); dolayısıyla bir görev için ayarlanmış sıcaklık, başka birimlerle ölçülen aynı görev için yanlıştır. İkinci SAC makalesi :cite:`Haarnoja.Zhou.Hartikainen.ea.2018` bunun yerine entropiyi sabitler. Ziyaret edilen durumlardaki entropisi en az bir $\bar H$ hedefi kadar olan en iyi politikayı arar,

<!--en:32564c77-->
ve $\beta$ değerini bu kısıtın Lagrange çarpanı olarak ele alır. Yaygın seçim $\bar H = -\dim \mathcal{A}$ değeridir; burada bu $-1$ nat olur. Çarpan, aşağıdaki ifade üzerinde gradyan inişiyle öğrenilir:

<!--en:4ae23dac-->
Bu ifadenin $\log\beta$ değişkenine göre türevi, yığının entropi tahmini olan $\hat H = -\mathbb{E}[\log \pi_\theta]$ değerinin hedef üzerindeki fazlalığına, yani $\hat H - \bar H$ farkına eşittir. Dolayısıyla bir adım, politika hedeften daha rastgele olduğu sürece $\beta$ değerini düşürerek rastgelelikten vazgeçmeyi ucuzlatır; daha az rastgele olduğunda ise $\beta$ değerini yükseltir. $\beta$ pozitif kalsın diye $\log\beta$ değerini öğreniyor, yaygın gerçekleştirimlerin varsayılanı olan $\beta = 1$ değerinden başlıyor ve ağların öğrenme oranı olan $3 \times 10^{-4}$ ile Adam kullanıyoruz. Adam, gradyan işaretini koruduğu sürece bir parametreyi adım başına yaklaşık öğrenme oranı kadar hareket ettirir; bu nedenle entropi hedefin üzerinde kaldığı sürece $\log \beta$ güncelleme başına yaklaşık $3 \times 10^{-4}$ kadar düşer. 6000 güncelleme sonrasında bu durum $\beta \approx e^{-1.8} \approx 0.17$ değerini öngörür; bunu ölçülen izle karşılaştıracağız.

<!--en:47b7e476-->
İlk SAC makalesi, durum değeri için ayrı bir ağla birlikte zaten iki eleştirmen eğitiyordu. Burada kurulan algoritmanın değer ağı yoktur ve ikinci makalede olduğu gibi sıcaklığını öğrenir; yaygın gerçekleştirimlerin kullandığı sürüm budur.

<!--en:a22f4fb4-->
### Güncelleme Adımı ve Döngü

<!--en:279d12c3-->
:numref:`sec_dqn` içindeki tekrar tamponu olan `d2l.ReplayBuffer`, $(s, a, r, s', \textrm{term})$ geçişlerini önceden ayrılmış dizilerde tutar. `add` bir geçişi saklar ve tampon dolduğunda en eskisinin üzerine yazar; `sample` ise bir yığını tekdüze olarak çeker ve bunu bir `d2l.Batch` olarak döndürür. Bunun eylem sütunu tam sayılar tutar. `ReplayBufferC` bu sütunu kayan noktalı vektörlere genişletir ve başka hiçbir şeyi değiştirmez. Politika gibi bu sınıf da bir sonraki bölümde yeniden kullanıldığı için kaydedilir.

<!--en:a3f33be1-->
SAC, önem oranları olmadan politika dışı öğrenir. Eleştirmen hedefi olan :eqref:`eq_sac_target_twin`, bir sonraki eylem taze olarak çekildiği için geçişi toplayan politikaya bağlı değildir; aktör kaybı da kendi eylemlerini çeker. Yine de tampon durumlarını daha eski politikalar ziyaret ettiği için deneyim tekrarı, kayıpların ortalamasının alındığı durum dağılımını değiştirir ve hiçbir eylem olasılığı oranı bunu düzeltmez.

<!--en:deb748b4-->
:numref:`sec_deeprl` içindeki tek bir durum-değer ağı ve optimize edicisi olan bir politikadan oluşan `ActorCritic` kapsayıcısı, eylem-değer eleştirmenlerine, bunların hedef kopyalarına ve bir sıcaklığa sahip olan SAC yapısına uymaz. `SoftActorCritic`; aktörü, bir eleştirmen listesini ve bir hedef kopya listesini, $\log\beta$ parametresini ve aktör, eleştirmenler ile $\log\beta$ için birer Adam optimize edicisini barındırır. `beta=None` verildiğinde sıcaklık $\beta = 1$ değerinden başlayarak öğrenilir; bir sayı verildiğinde ise sabitlenir. `beta` metodu sıcaklığı skaler bir dizi olarak döndürür. `min_q`, varsayılan olarak çevrim içi olanlar olmak üzere bir eleştirmen listesi üzerinden minimumu hesaplar; `q_np` ise sondaki ölçümler için NumPy girdileri üzerinde aynı işlemi yapar.

<!--en:d213fd0f-->
`make_critic`, birleştirilmiş durum ve eylemden tek bir sayıya giden, 64 birimli iki ReLU katmanına sahip bir eleştirmen ağı kurar. `make_sac` ise hedef kopyaları eleştirmenlerine eşit başlayan bir etmen oluşturur.

<!--en:3f9f2d09-->
Bir güncelleme :numref:`fig_rl_sac_update` akışını izler ve üç fonksiyon bunun kayıplarını tutar. `soft_target`, canlı politikadan çekilen taze bir eylemde :eqref:`eq_sac_target_twin` hedefini hesaplar; bu, regresyon için veridir ve içine gradyan akmaz. `critic_loss` her eleştirmeni bu tek hedefe doğru regresyona sokar; `actor_loss` ise yeniden parametrelendirilmiş taze bir eylemde eleştirmenlerin minimumunu kullanan :eqref:`eq_sac_actor` ifadesidir ve sıcaklık kaybının yeniden kullandığı log-olasılıkları da döndürür.

<!--en:604d6f23-->
`sac_step` güncellemeyi gerçekleştirir. Önce eleştirmenler `critic_loss` üzerinde bir adım atar, ardından aktör `actor_loss` üzerinde bir adım atar. Etmen $\beta$ değerini öğreniyorsa sıcaklık, aktörün log-olasılıklarıyla $J(\beta)$ üzerinde bir adım atar. Son olarak hedef eleştirmenler kodda `polyak` olarak adlandırılan $\nu$ kadar hareket eder. Adım, negatifi politikanın entropisini tahmin eden $\log\pi_\theta$ yığın ortalamasını döndürür ve eğitim döngüsünün her güncellemeyi beklememesi için bunu cihaz üzerinde bırakır.

<!--en:d9cbc8cc-->
`descend` bir kayıp üzerinde tek bir optimize edici adımı atar; `lerp_` ise her hedef ağırlığı kendi eleştirmeninin ağırlığına doğru yolun `polyak` kesri kadar yaklaştırır.

<!--en:7fdf2c2a-->
`sac_step` fonksiyonu `nnx.jit` ile derlenir; bu nedenle bir `d2l.Batch` yerine yığının dizilerini ve bir rastgele anahtar alır. `nnx.grad`, her kaybın ilk argümanına, yani eleştirmenlere veya aktöre göre türevini alır; `y` hedefi eleştirmenlerin kaybına veri olarak girer. Yığın biçimi hiçbir zaman değişmediğinden adım bir kez derlenir. `optax.incremental_update`, her eleştirmenin parametreleri ile kopyasının parametrelerinin Polyak ortalamasını hesaplar.

<!--en:20dedf9d-->
`train_sac` bir etmeni Pendulum üzerinde çalıştırır. İlk `warmup` adımı tekdüze rastgele torklar uygular; bundan sonra aktör eylem seçer ve her ortam adımını `utd` adet güncelleme izler. Bu *güncelleme-veri oranı*, ortam adımı başına atılan gradyan adımı sayısıdır. Döngü `truncated` bayrağını değil `terminated` bayrağını saklar. Pendulum hiçbir zaman sonlanmaz ve epizotları yalnızca 200 adımlık süre sınırında biter; dolayısıyla saklanan bayrak her zaman sıfırdır ve bir süre sınırının gerektirdiği gibi (:numref:`sec_deeprl`) eleştirmen kesinti boyunca özyükleme yapar. Her epizodun sonunda döngü; adım sayısını, epizodun getirisini, entropinin bir tahmini olarak epizot güncellemeleri üzerinden $-\log\pi_\theta$ ortalamasını ve güncel $\beta$ değerini üretir. Güncelleme oranı ve tampon birer argümandır; böylece aşağıdaki her deney, sürekli eylemlerle :numref:`sec_dqn` içindeki `train_dqn` politika dışı döngüsünün aynısı olan bu tek döngüyü kullanır. `make_update`, `sac_step` adımını etmene bağlar ve örneklenen bir `d2l.Batch` nesnesini dizilere dönüştürür. Ayrıca çalıştırmanın örnekleme gürültüsünün tohumunu ayarlar; böylece bir çalıştırma tek başına da çalışsa başkalarından sonra da çalışsa aynı sonucu verir.

<!--en:90b2f004-->
`nnx.cached_partial`, etmeni derlenmiş adıma bir kez bağlar; böylece döngü her çağrıda etmenin modüllerini yeniden dolaşmaz.

<!--en:3f3d8ba7-->
`run_arm`, bir yapılandırmayı birkaç tohum üzerinde eğitir ve daha sonraki ölçümler için etmenleri saklar. Tamponu bir çalıştırmanın tüm geçişlerini tutar. İkiz eleştirmenli ve öğrenilen sıcaklığa sahip iki yapılandırmayla başlıyoruz: 20 000 adım boyunca ortam adımı başına bir güncelleme ve 4000 adım boyunca adım başına on güncelleme.

<!--en:9e1dbd17-->
## Örneklem Verimliliği ve Kalibrasyon

<!--en:f439845f-->
### Ortam Adımlarına Karşı Getiri

<!--en:e83ebda9-->
Grafik, her epizodun son beş epizot üzerinden ortalaması alınmış getirisini ortam adımlarına karşı gösterir; sarkacı yukarı savurup dengede tutan bir denetleyicinin düzeyi olarak $-200$ işaretlenmiştir. `crossings`, bir kolun her tohumu için çalıştırmanın beş epizotluk ortalamasının bu düzeye ulaştığı ilk adımı listeler ve bu adım :numref:`sec_actorcritic` içindeki `d2l.steps_to` ile bulunur; bu düzeye hiçbir zaman ulaşamayan bir çalıştırma `inf` ile işaretlenir.

<!--en:cd024928-->
Ortam adımı başına bir güncellemede her tohum yaklaşık beş ila on bir bin ortam adımından sonra $-200$ eşiğini geçer. Öğrenilmiş temel çizgili REINFORCE aynı görevde aynı eşiği ancak birkaç yüz bin adımdan sonra, yani bir ila iki büyüklük mertebesi daha fazla adımda geçebilmişti (:numref:`sec_deeprl`). Bu farkı üç değişiklik açıklar. Deneyim tekrarı, REINFORCE algoritmasının tek bir güncellemeye 1600 adım harcadığı yerde her ortam adımının bir gradyan adımını sürmesini sağlar. Özyüklemeli hedef, eleştirmenin tüm getiriler yerine tekil geçişlerden öğrenmesine olanak tanır. Yol boyu gradyan ise eleştirmenin değerin torkla nasıl değiştiğine ilişkin bilgisini doğrudan aktöre taşır.

<!--en:f5188bbd-->
Eğriler yükselmeden önce düşer. Rastgele ısınma torkları altındaki epizotlar yaklaşık $-1{,}200$ getiri sağlar; aktör devraldığında getiriler tırmanmadan önce 1500 ile 3000 adım arasında rastgeleden de kötü biçimde yaklaşık $-1{,}600$ düzeyine düşer. İki davranış bu kadar yüksek maliyete yol açabilir. Aktör sarkacı döndürüp hız maliyetine katlanıyor olabilir ya da sarkacı en altta tutup en büyük açı maliyetine katlanıyor olabilir. Bunları ayırt etmek için bir politikanın sarkaca ne yaptığını ölçüyoruz: `behavior` on epizot çalıştırır ve ortalama getiriyi, en altta $-1$ ve en üstte $1$ olan $\cos\vartheta$ ortalamasını ve ortalama $|\dot\vartheta|$ hızını raporlar. Üç sabit denetleyici referans görevi görür: sıfır tork, hareket boyunca her zaman $2\,\mathrm{sign}(\dot\vartheta)$ torkuyla iten bir döndürme denetleyicisi ve her harekete karşı koyan $-2\tanh(2\dot\vartheta)$ sönümleme denetleyicisi.

<!--en:235802e8-->
Bunları çukurun ortasındaki 2000 adımdan sonra her tohumun aktörüyle ve eğitilmiş bir etmenle karşılaştırıyoruz. Her çalıştırma kendi tohumunu ayarladığından, bir tohumu yeniden 2000 adım eğitmek yukarıdaki çalıştırmasının başlangıcını bire bir izler. Aktörün ortalama eylemi olan $c \tanh \mu_\theta(s)$ değerini ölçüyoruz:

<!--en:26768077-->
2000 adımdan sonra her aktör sarkacı yaklaşık $-0.9$ değerinde bir $\cos\vartheta$ ile en alta yakın ve saniyede yaklaşık bir radyan veya daha düşük bir hızla neredeyse hareketsiz tutar. Üç referans arasında en kötü puanı alan sönümleme denetleyicisi gibi davranırken, eğitilmiş etmen sarkacı tepeye yakın tutar. Döndürme denetleyicisi ise hızlı ve sıfıra yakın $\cos\vartheta$ değerli çok farklı bir hareketle benzer bir getiri elde eder; aktörlerin hiçbiri bu davranışı sergilemez. Dolayısıyla aktör önce salınımı sönümlemeyi öğrenir; bu davranış sarkacı en maliyetli konumunda asılı bırakır ve aktör ancak daha sonra ona enerji pompalayıp yukarı savurmayı öğrenir. Yirmi çalıştırmanın tamamında aktörün 2000 adımdan sonraki ortalama eylemi sarkacı aynı biçimde en altta tuttu. Ayrı olarak sınamadığımız olası bir neden şudur: genç bir eleştirmen maliyetleri yalnızca birkaç adım ileriye yaymıştır ve birkaç adım boyunca bir eylemin değiştirdiği şey hız ile tork maliyetleridir; bu yüzden sönümleme en iyisi gibi görünür.

<!--en:bba4361e-->
İkinci eğri ortam adımı başına on güncelleme yapar. Adım başına bir güncellemedeki 5400 ila 11 200 adıma karşılık, yaklaşık 2.5 kat daha az bir süreyle 2400 ila 4000 ortam adımından sonra $-200$ eşiğini geçer. Çukuru daha erken, 1200 adım yakınında gelir ve 1600 adımda kaybolur. Tasarruf edilen ortam adımlarının bedeli hesaplamadır: eşiği geçene kadar yüksek oran yaklaşık üç kat fazla gradyan adımı atar ve 4000 adımlık çalıştırmanın tamamı 30 000 gradyan adımı alır; bu da 20 000 adımlık çalıştırmanın 19 000 adımının yaklaşık 1.6 katıdır. Daha yüksek bir güncelleme oranı hesaplamayı etkileşimle takas eder; bu tam da bir robot kolunun istediği takastır. İlk 1000 adım rastgele olduğundan ve beş epizotluk bir ortalama 2000. adımdan önce $-200$ düzeyine ulaşamadığından, 2400 adımın altında bu yolla kazanılacak pek bir şey kalmaz. Daha zor görevlerde bu takas iki sınırla karşılaşır. Biri aşağıda incelenen aşırı tahmindir. Diğeri ise *öncelik yanlılığıdır*: ilk birkaç geçişi üzerinde defalarca güncellenen bir ağ bunlara o kadar yakından uyum sağlar ki daha sonraki verilerden zayıf öğrenir; tampon korunurken ağları zaman zaman sıfırlamak standart bir çözümdür :cite:`Nikishin.Schwarzer.DOro.ea.2022`.

<!--en:0698b6c4-->
### Entropi ve Sıcaklık

<!--en:7fd7d762-->
Öğrenilen sıcaklığın ne yaptığını görmek için, ortam adımı başına bir güncellemeli üç ek çalıştırmada bunu birçok gerçekleştirimin kullandığı sabit $\beta = 0.2$ değeriyle karşılaştırıyoruz:

<!--en:0ea71f26-->
Sabit sıcaklık, öğrenilen sıcaklıkla aynı adım aralığında $-200$ eşiğini geçer ve ikisi de tutarlı olarak daha erken geçmez. Her ikisinin $-1$ nat hedefine karşı entropi tahminleri şöyledir:

<!--en:abf9f08e-->
Öğrenilen sıcaklıkla entropi bir natın üzerinden hedefe doğru düzenli biçimde düşer ve yaklaşık 15 000 adımdan itibaren hedefe yakın kalır. Sabit $\beta = 0.2$ değerinde ise yukarı savurma öğrenilirken sıfırın birkaç onda bir nat altına iner ve ardından yeniden yükselir. Sarkaç dengelendiğinde eleştirmen en iyi tork çevresinde neredeyse düzdür, bu yüzden yayılım çok az değer kaybettirir: eylemde $h$ eğrilikli ikinci dereceden bir eleştirmen için en iyi Gauss dağılımı $\beta/h$ varyansına sahiptir (:exref:`ex_sac-quadratic-critic` numaralı alıştırma) ve daha düz bir eleştirmen daha geniş bir politikaya izin verir. 20 000 adımda yükseliş hâlâ devam eder; dolayısıyla sabit sıcaklıkta son entropi çalıştırmanın ne zaman durduğuna bağlıdır. Her iki yapılandırmanın logaritmik ölçekteki sıcaklığı şöyledir:

<!--en:a9884e84-->
Yaklaşık 10 000 adıma kadar öğrenilen $\beta$, logaritmik ölçekte $1$ değerinden düz bir doğru boyunca düşer: bu, entropi hedefini aştığı sürece atılan, güncelleme başına yaklaşık öğrenme oranı büyüklüğündeki Adam adımıdır. Çalıştırmalar $-200$ eşiğini geçtiğinde $0.2$ yakınındadır ve 6000 güncelleme sonrasındaki $0.17$ öngörüsüne yakındır. Entropi hedefe ulaştığında düşüş yavaşlar ve $\beta$ yüzde birkaç düzeyinde sonlanır. Öğrenilen sıcaklık, eleştirmen düzleştikçe $\beta$ değerini düşürerek entropideki çukuru ve geri sıçramayı ortadan kaldırır; sarkacın ne kadar hızlı öğrenildiğini ise değiştirmez.

<!--en:77760a16-->
Entropi stokastik politikanın maksimize ettiği amacın bir parçası olduğundan eğitim getirileri bu politikadan gelir. Ayrıca eğitilmiş her etmenin ortalama eylemi olan $c\tanh\mu_\theta(s)$ değerini de her biri yirmişer epizot üzerinde değerlendiriyoruz:

<!--en:03df6812-->
Her etmenin ortalama eylemi yaklaşık $-120$ ile $-190$ arasında getiri sağlar ve bunun yerine politikadan örnekleme yapmak getiriyi en fazla on puan kadar değiştirir. Öğrenilen, duruma bağlı yayılım getiride çok küçük bir bedelle politikayı rastgele tutar.

<!--en:45c7d4a9-->
### Eleştirmen Kalibrasyonu

<!--en:0ed24a86-->
Aktör eleştirmenini tırmanır; dolayısıyla eleştirmenin hataları aktörün hatalarına dönüşür. İki eleştirmenin minimumunun tasarlandığı işi yapıp yapmadığını görmek için bir epizodun ilk durumundaki öngörüyü politikanın daha sonra topladığı getiriyle karşılaştırıyoruz. Her etmen için yirmi stokastik epizot çalıştırıyor ve $\min_j Q_{w_j}(s_0, a_0)$ değerini yumuşak bir eleştirmenin öngördüğü gerçekleşen iskontolu yumuşak getiri olan $r_0 + \sum_{t \geq 1} \gamma^t \big(r_t - \beta \log \pi_\theta(a_t \mid s_t)\big)$ değerinin yanına kaydediyoruz. Gerçekleşen getiri, ortalaması $\beta$ çarpı $s_0$ durumundaki entropi olan ve bu etmenler için büyüklüğü $0.1$ değerinin altında kalan $-\beta \log \pi_\theta(a_0 \mid s_0)$ terimini de saymaz. Ayrıca 200. adımda durur; oysa eleştirmen süre sınırı boyunca özyükleme yapar ve sonu olmayan bir getiri öngörür; eksik kuyruk $\gamma^{200} \approx 0.13$ çarpı 200. adımdaki değerdir; bu da dengelenmiş bir sarkaç için sıfıra yakındır.

<!--en:adcf44e8-->
Minimum içermeyen bir eleştirmen için, yukarıdaki ikiz eleştirmenlerin en hızlı öğrendiği ayar olan ortam adımı başına on güncellemede tek eleştirmenli etmenler eğitiyoruz:

<!--en:4fb1bc40-->
Tek eleştirmen bu oranda ikiz eleştirmenlerle aynı adım aralığında $-200$ düzeyine ulaşır; dolayısıyla getiri ikisini birbirinden ayırmaz. Kalibrasyon ise ayırır:

<!--en:c817f4b7-->
İkiz minimum neredeyse her çalıştırmada gerçekleşen getirinin altında, diğerlerinde ise en fazla birkaç puan üzerinde kalır. Tek eleştirmen ise her çalıştırmada ikiz minimumdan daha fazlasını ve çoğunda gerçekleşen getiriden daha fazlasını öngörür. Yapılandırma başına yirmi çalıştırma boyunca bu işaretler belirtildiği gibi korunurken farkların büyüklüğü çalıştırmadan çalıştırmaya onlarca puan değişti. Dolayısıyla minimum, tek bir eleştirmenin burada sergilediği aşırı tahmini önlerken kendisi biraz düşük tahminde bulunur; Pendulum üzerinde ikisi de getiriyi değiştirmez. Daha yüksek bir güncelleme oranının tek bir eleştirmeni daha fazla aşırı tahmine itip itmediği :exref:`ex_sac-update-ratio` numaralı alıştırmanın konusudur.

<!--en:229aaa71-->
Sarkaç artık birkaç bin ortam adımından öğrenilir ve daha yüksek bir güncelleme oranı hesaplamayı ek ortam adımlarıyla takas eder. Yine de her geçiş eleştirmene tek bir regresyonun hedefi olan tek bir sayı öğretir ve adım başına on güncellemede bile yukarı savurma birkaç bin geçiş gerektirdi. Bir salıncağı birkaç kez itmiş bir insan ise bir sonraki anda nereye gideceğini öngörebilir. :numref:`sec_model_based`, sarkacın fiziğini geçişlerinden öğrenen bir etmenin birkaç yüz adımdan yukarı çıkacak yolu planlayıp planlayamayacağını sorar.

<!--en:30ac03ff-->
## Özet

<!--en:3d809c0c-->
SAC, politika dışı bir aktör-eleştirmen yapısıyla ödül artı entropiyi maksimize eder. Yumuşak politika değerlendirme, eleştirmenin özyükleme hedefine $-\beta \log \pi$ ekler; yumuşak politika iyileştirme ise eleştirmen üzerinden alınan bir yol boyu gradyanla aktörü $e^{Q/\beta}$ dağılımının ters-KL izdüşümüne doğru taşır. Bir tanh sıkıştırması eylemleri sınırlı tutar ve log-yoğunluğu kararlı biçimde hesaplanan değişken değiştirme terimine ihtiyaç duyar. Polyak ortalamalı kopyalara sahip ikiz eleştirmenler eleştirmenin aşırı tahminde bulunmasını önler ve öğrenilen bir sıcaklık, ödül ile entropi arasında sabit bir değişim oranı belirlemek yerine entropiyi bir hedefte tutar. Pendulum üzerinde SAC, adım başına bir güncellemede yaklaşık beş ila on bir bin ortam adımı içinde, adım başına on güncellemede ise yaklaşık üç bin adım içinde, yani REINFORCE yönteminden bir ila iki büyüklük mertebesi daha az adımda sarkacı yukarı savurur.

<!--en:2294243a-->
## Alıştırmalar

<!--en:06619925-->
1. **Hedefteki entropi.** :eqref:`eq_sac_target` içindeki $-\beta \log \pi_\theta$ terimi, eleştirmenin daha sonraki durumlarda toplanan entropiye değer vermesini sağlarken, :numref:`sec_ppo` içindeki entropi bonusu yalnızca aktör kaybında etki gösterir. Her ikisi de $0$ ödüllü L ve R adlı iki eyleme sahip bir $s_0$ başlangıç durumunu ele alın. L eylemi tek bir kullanılabilir eylemi olan $s_L$ durumuna, R eylemi ise $n$ kullanılabilir eylemi olan $s_R$ durumuna götürür. $s_L$ ve $s_R$ durumlarındaki her eylem $0$ ödül verir ve epizodu sonlandırır.
    1. :eqref:`eq_maxent_objective` altında $s_L$ ve $s_R$ durumlarının en iyi yumuşak değerlerini ve $s_0$ durumunda R eyleminin en iyi olasılığını hesaplayın. Bu olasılığı $n = 10$ ve $\gamma = 0.99$ için değerlendirin. Sonuç $\beta$ değerine nasıl bağlıdır?
    1. Eleştirmen hedefinin $-\beta \log \pi_\theta$ terimini dışarıda bıraktığını, aktör kaybının ise $\beta \log \pi_\theta$ terimini koruduğunu varsayın. Aktör hangi R olasılığına yakınsar ve bu türev hangi amacı optimize eder?
    1. :numref:`sec_regularized` içindeki KL cezası, her durumda kullanılabilir eylemler üzerinde tekdüze olan bir referansla kullanıldığında bir sabite kadar entropi bonusuna eşittir. İlk şıkkı bu cezayla tekrarlayın. Sabit terim burada en iyi politikayı neden değiştirir ve Pendulum üzerinde en iyi politikayı neden değiştirmez?
   :exlabel:`ex_sac-entropy-in-target`

<!--en:35f1fb9f-->
1. [code] **İkinci dereceden eleştirmen.** En iyi eylemi olan $a^\star$ yakınında bir eleştirmenin tek boyutlu bir eylemde $h > 0$ eğrilikli ikinci dereceden bir fonksiyon olduğunu, yani $Q(s, a) = Q(s, a^\star) - \frac{h}{2} (a - a^\star)^2$ biçiminde verildiğini ve politikanın sıkıştırılmamış $\mathcal{N}(\mu, \sigma^2)$ Gauss dağılımı olduğunu varsayın.
    1. $\mathbb{E}_{a \sim \pi}[Q(s, a)] + \beta H(\pi)$ ifadesini $\mu$ ve $\sigma$ üzerinden maksimize edin. Maksimize edicinin eğik $e^{Q(s, \cdot)/\beta}/Z$ dağılımı olduğunu, dolayısıyla :numref:`subsec_sac-soft-improvement` içindeki ters-KL izdüşümünün bu aile için tam olduğunu gösterin.
    1. En iyi politikanın her $h$ için $Q(s, a^\star) - \mathbb{E}_{a \sim \pi}[Q(s, a)] = \beta/2$ kadar değer kaybettiğini gösterin.
    1. :numref:`sec_regularized` kapsamındaki :exref:`ex_regularized-identifiability`c numaralı alıştırma, tek bir karar için ödülü ölçeklemenin KL katsayısını aynı çarpana bölmekle aynı etkiye sahip olduğunu göstermişti. Herhangi bir MDP içinde her ödülü $k > 0$ ile çarpmanın, :eqref:`eq_maxent_objective` altında $\beta$ değerini $k$ sayısına bölmekle aynı en iyi politikaya yol açtığını gösterin. Ödülün birimleri değiştiğinde sabit bir $\beta$ neden yeniden ayarlanmalıdır?
    1. $\beta \to 0$ limitini alın. $\sigma$ parametresine ne olur? $\beta = 0$ ve $\sigma_\theta = 0$ olduğunda :eqref:`eq_sac_actor` kaybı, DDPG algoritmasının belirlenimci aktör kaybı olan $-Q_w\big(s, c \tanh \mu_\theta(s)\big)$ ifadesine dönüşür :cite:`Lillicrap.Hunt.Pritzel.ea.2016`. Böyle bir etmenin keşfi nereden gelmelidir? Bu limitin :numref:`sec_deeprl` kapsamındaki :exref:`ex_deep-rl-gaussian-score`b numaralı problemle ilişkisi nedir?
    1. Tampona girmeden önce her ödülü $10$ ile çarpın, raporlanan epizot getirisini ölçeklenmemiş halde tutun ve bir tohumu sabit $\beta = 0.2$ ile, bir tohumu da öğrenilen sıcaklıkla eğitin. İlk çalıştırmanın entropisinin ve ikinci çalıştırmanın son $\beta$ değerinin :numref:`subsec_sac-entropy` içindeki çalıştırmalarla nasıl karşılaştırılacağını öngörmek için üçüncü şıkkı kullanın, ardından kontrol edin. :citet:`Haarnoja.Zhou.Abbeel.ea.2018`, sabit sıcaklıklı SAC algoritmasının ödül ölçeğine duyarlılığını kendi makalelerindeki Şekil 3(b)'de gösterir.
   :exlabel:`ex_sac-quadratic-critic`

<!--en:71252ca2-->
1. [code] **Sıkıştırılmış politikanın entropisi.** `SquashedGaussianPolicy` sınıfında olduğu gibi $u \sim \mathcal{N}(\mu, \sigma^2)$ ve $c = 2$ ile $a = c \tanh u$ olsun.
    1. :eqref:`eq_tanh_logdet` ifadesini kullanarak şunu gösterin:

       $$H(\pi) = \tfrac{1}{2} \log(2 \pi e \sigma^2) + \mathbb{E}_u\big[\log(1 - \tanh^2 u)\big] + \log c.$$

       $\mu = 0$ noktasında hangi terim $\sigma$ ile büyür ve hangisi küçülür?
    1. $\mu = 0$ noktasında $\sigma \in \{0.1, 0.3, 1, 3\}$ için $H$ değerini $u$ üzerinden bir beklenti olarak, `log_prob_u` ile Monte Carlo yöntemiyle veya $u$ değişkeninde sayısal integralle değerlendirin. $H$ hangi $\sigma$ yakınında tepe yapar? Bu tepe değerini, $[-c, c]$ üzerindeki hiçbir yoğunluğun aşamadığı tekdüze dağılım entropisi olan $\log 2c$ ile karşılaştırın.
    1. Pendulum için yeni ilklenmiş bir `SquashedGaussianPolicy` oluşturun. `train_sac` ısınmasında olduğu gibi tekdüze rastgele torklar altında ziyaret edilen $1{,}000$ durum üzerinden ortalama alarak `sample` ile Monte Carlo yöntemiyle entropisini tahmin edin. Tahmin, ikinci şıktaki $\mu = 0$ ve $\sigma = 1$ değerine ne kadar yaklaşır? Yeni ağın bu durumlardaki hangi çıktıları aradaki farkı açıklar? Aktör kaybı yalnızca $\beta \log \pi_\theta$ terimini korusaydı :numref:`subsec_sac-entropy` içindeki entropi izi hangi değere yaklaşırdı?

    *Berkeley CS 285, [Ödev 3](https://rail.eecs.berkeley.edu/deeprlcourse/static/homeworks/hw3.pdf), Bölüm 3.3 kaynağından uyarlanmıştır.*
   :exlabel:`ex_sac-squashed-entropy`

<!--en:59171369-->
1. **Oransız politika dışı öğrenme.** `train_sac` tamponu, $1{,}000$ adet tekdüze rastgele ısınma eylemi dahil olmak üzere bir çalıştırmanın tüm geçişlerini saklarken, :eqref:`eq_sac_target` ve :eqref:`eq_sac_actor` güncel politikadan taze eylemler çeker.
    1. `sac_step` fonksiyonunun bir türevi, $\tilde{a}'$ yerine veri toplayan politikanın $s'$ durumunda bir sonraki adımda aldığı eylemi koyar. Bu durumda eleştirmen hangi politikanın değerini tahmin eder ve $-\beta \log \pi_\theta(a' \mid s')$ terimi böyle bir eylemde neyi ölçer? Hedefi hangi oran düzeltir ve bu oran neden bu tampondan hesaplanamaz?
    1. Her iki kayıp da güncel politika yerine tampondan çekilen durumlar üzerinden ortalama alır. :numref:`subsec_sac-soft-improvement` içindeki Önerme, politikayı her durumda iyileştirir. Tam durum bazlı maksimizasyon için durumların ağırlıklandırması neden önemli değildir? Sınırlı kapasiteli bir aktör ağı için neden önemlidir?
   :exlabel:`ex_sac-off-policy-without-ratios`

<!--en:e771d181-->
1. [code] **Jacobi teriminin geri çağırıcı kuvveti.** ● Aktör kaybı olan :eqref:`eq_sac_actor` içinde $\beta \log \pi_\theta$ terimi, $u = \mu_\theta(s) + \sigma_\theta(s) z$ olmak üzere her eylem koordinatı için $-\beta \log(1 - \tanh^2 u)$ içerir.
    1. :eqref:`eq_tanh_logdet_stable` ifadesini kullanarak bu terimin kayıp gradyanına $2 \beta \tanh(u)\, \partial u / \partial \theta$ katkısı yaptığını gösterin. Bu katkı $u$ değişkenini hangi yöne hareket ettirir ve bu itme ne kadar güçlenebilir?
    1. float32 aritmetiğinde otomatik türev kullanarak kararlı biçimin ve korumalı `log(1 - tanh(u)**2 + 1e-6)` ifadesinin $u$ değişkenine göre türevini $u \in \{3, 5, 7, 10, 20\}$ noktalarında değerlendirin ve her ikisini $-2 \tanh u$ ile karşılaştırın. Korumalı ifadeyle eğitilen bir aktör hangi $|u|$ değerinin ötesinde ilk şıktaki itmeyi kaybeder?
    1. `log_prob_u` içinden `logdet` terimini silin. Kalan entropi teriminin kaybı birim $\sigma$ başına $-\beta/\sigma$ hızında değiştirdiğini ve $\mu$ değerine bağlı olmadığını gösterin. $u$ doygunluğa ulaştığında kaybın eleştirmen terimi $\sigma$ değerini neden geri tutamaz? $\sigma$ kıstırma sınırı olan $e^2$ değerine ulaşırsa iz hangi entropiyi raporlar ve bu değer :exref:`ex_sac-squashed-entropy`b numaralı problemdeki sınırla nasıl karşılaştırılır?
    1. Silinen terimle bir tohumu yeniden eğitin. Getiri eğrisini, entropi izini ve değiştirilmiş yoğunluğa uygulanan `squashed_logp` sayısal integral denetimini kaydedin. Bu üç okumadan hangileri hatayı açığa çıkarır?
   :exlabel:`ex_sac-jacobian-force`

<!--en:8fd00e6d-->
1. [code] **Güncelleme oranı.** :numref:`subsec_sac-sample-efficiency` içindeki çalıştırmalar ortam adımı başına bir ve on güncelleme kullanmıştı.
    1. İkiz eleştirmenlerle ve tek eleştirmenle 3000 ortam adımı boyunca `utd=20` ayarıyla üç tohum eğitin. Eşik geçişi adım başına on güncellemeye göre daha erken gerçekleşir mi? Deneyi `warmup=200` ile tekrarlayın.
    1. İlk şıktaki etmenleri `calibration` ile ölçün. Tek eleştirmenin farkı adım başına on güncellemeden yirmi güncellemeye çıkarken büyür mü? İkiz minimum gerçekleşen getiride veya altında kalır mı?
    1. Adım başına bir, on ve yirmi güncellemede her çalıştırmanın $-200$ eşiğini geçmeden önce attığı gradyan adımlarını sayın. Daha yüksek bir oran ortam adımları karşılığında neyi takas eder ve bu takasın ne kadar ileri gidebileceğini ne sınırlar?
   :exlabel:`ex_sac-update-ratio`

<!--en:be9a20d9-->
1. [extended] **Ayrık yumuşak aktör-eleştirmen.** ● Sonlu bir eylem kümesinde politika ağı bir softmax üzerinden $\pi_\theta(\cdot \mid s)$ olasılıklarını üretir ve her eleştirmen, :numref:`sec_dqn` içindeki Q-ağının yaptığı gibi eylem başına bir değer üretir :cite:`Christodoulou.2019`.
    1. $\tilde{a}'$ ve $\tilde{a}$ üzerindeki beklentileri eylemler üzerinden toplayarak tam biçimde hesaplayan eleştirmen hedefini ve aktör kaybını yazın. `SquashedGaussianPolicy` sınıfının hangi bölümlerine artık gerek yoktur? Aktör gradyanı neden artık eylemde türevlenebilir bir eleştirmen gerektirmez?
    1. :numref:`subsec_sac-temperature` içindeki otomatik sıcaklığın $\bar{H} = -\dim \mathcal{A}$ hedefi ayrık bir politika için neden anlamsızdır ve $|\mathcal{A}|$ eylem için bir hedef hangi aralıkta yer almalıdır?
    1. Yöntemi CartPole üzerinde ikiz eleştirmenler ve Polyak hedefleriyle gerçekleştirin ve aynı bütçe ile tohumlarda ortam adımlarına karşı getirisini :numref:`sec_dqn` içindeki `train_dqn` ile karşılaştırın.
   :exlabel:`ex_sac-discrete`

<!--en:e28a5f88-->
[Tartışmalar](https://d2l.discourse.group/t/36805)

<!--en:dc7582ed-->
Sürekli Denetim: DDPG, TD3 ve Yumuşak Aktör-Eleştirmen<br>**maksimum entropili RL · yol boyu gradyanlar · sıkıştırılmış Gauss Jacobi çarpanı · ikiz eleştirmenler · otomatik sıcaklık · güncelleme-veri oranı**

<!--en:1f6db362-->
::: {.slide title="Sürekli Denetim Neden Deneyim Tekrarına ve Yol Boyu Gradyanlara İhtiyaç Duyar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:6f63e2a0-->
- **DQN neden doğrudan uygulanamaz:** Sürekli $u \in [-2, 2]$ torklarında her Bellman hedefinin içinde $\max_{u'} Q_w(s', u')$ değerini hesaplamak her adımda bir iç optimizasyon problemi gerektirir.

<!--en:6169a044-->
- **Yol boyu aktör + deneyim tekrarı:** DQN'nin deneyim tekrarı tamponunu ve hedef ağlarını korur, bir $\tilde{a}_\theta(s, z)$ aktörünü doğrudan $\partial Q_w(s, a)/\partial a$ eğimini tırmanacak biçimde eğitiriz; bu da Pendulum'un örneklem maliyetini $\sim 300{,}000$ adımdan $\sim 3{,}000$ adıma indirir.

<!--en:df56e321-->
::: {.slide title="DDPG ve TD3 Yöntemlerinden Yumuşak Aktör-Eleştirmene (SAC)"}

<!--en:ea151974-->
[Algoritmik Evrim]{.kicker}

<!--en:211a39bd-->
- **DDPG (2016):** Belirlenimci $\mu_\theta(s)$ aktörü + tekil $Q_{w^-}$ eleştirmeni; aktör eleştirmen hatasının dar tepelerini istismar ettiği için kırılgandır.

<!--en:55a8cd3c-->
- **TD3 (2018):** Yukarı yönlü maksimizasyon yanlılığını ortadan kaldırmak için $\min_{j=1,2} Q_{w_j^-}(s', \tilde{a}')$ **ikiz eleştirmenlerini** ekler, ancak hâlâ amaca özel keşif gürültüsüne dayanır.

<!--en:ef4f305d-->
- **SAC (2018):** İkiz eleştirmenleri **rastlantısal sıkıştırılmış Gauss aktörü** ve $-\beta \log \pi_\theta$ maksimum entropi ödülüyle eşleştirir.

<!--en:2a328e2a-->
::: {.slide title="Maksimum Entropili Pekiştirmeli Öğrenme Amacı"}

<!--en:9b0446a6-->
[Maksimum Entropili RL]{.kicker}

<!--en:e39250ce-->
- **Sıcaklık $\beta > 0$:** Diferansiyel entropi $H(\pi) = -\mathbb{E}[\log \pi(a \mid s)]$ başına nat cinsinden ödül birimiyle dönüşüm kurunu belirler.

<!--en:b48f45ca-->
- **Gelecek entropi kredisi:** Eleştirmen hedefinin içinde $\beta H(\pi(\cdot \mid s'))$ ödemek, yüksek entropili ve çok seçenekli gelecek durumlara götüren eylemleri ödüllendirir.

<!--en:fb0d5ed6-->
::: {.slide title="Elle Çözülen İki Eylem: Tam Tek Örneklemli Yumuşak Değerler"}

<!--en:21490583-->
[Somut Sezgi]{.kicker}

<!--en:2ce78d51-->
$\beta = 0.5$ sıcaklığında $Q = (1, 0)$ değerli iki eyleme sahip tek bir durumu düşünün. §{sec_regularized} uyarınca eğilmiş optimum $\pi^\star \propto e^{Q/\beta} = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$ ve yumuşak değeri $\beta \log(e^2 + 1) = 1.063$ olur:

<!--en:ddd39126-->
**$\pi^\star$ Noktasında Sıfır Varyans Özelliği:** Eğilmiş optimum $\pi^\star(a) = e^{Q(a)/\beta}/Z$ noktasında $Q(a) - \beta \log \pi^\star(a) = \beta \log Z = 1.063$ yumuşak parantezi **her $a$ eylemi için bire bir aynı değeri** alır.

<!--en:a4494992-->
::: {.slide title="Yumuşak Politika Değerlendirmesi: Hedefte Tek Bir Taze Eylem"}

<!--en:aff7f43d-->
[Yumuşak Politika Değerlendirmesi]{.kicker}

<!--en:b94e2eb0-->
- **Önem oranlarına hiç gerek yoktur:** $(s, a, r, s')$ geçişi deneyim tekrarından çekilirken, devam eylemi $\tilde{a}' \sim \pi_\theta(\cdot \mid s')$ canlı politikadan *taze* örneklenir.

<!--en:5cce934f-->
- **Daralma güvencesi:** Sınırlı ödüller ve entropiler için tam yumuşak politika değerlendirmesi bir $\gamma$-daralmadır.

<!--en:0a78767d-->
::: {.slide title="Ters KL İzdüşümüyle Yumuşak Politika İyileştirmesi"}

<!--en:6e8f02fe-->
[Yumuşak Politika İyileştirmesi]{.kicker}

<!--en:76eb3867-->
Her $s$ durumunda $\mathbb{E}_{a \sim \pi}[Q_w(s, a)] + \beta H(\pi(\cdot \mid s))$ değerini maksimize etmek, $e^{Q_w(s, \cdot)/\beta} / Z(s)$ Boltzmann dağılımına olan **ters KL ıraksamasını** minimize etmeye eşdeğerdir:

<!--en:72ad1e5b-->
- **Kip arayıcı davranış:** $Q_w(s, \cdot)$ birbirinden ayrık iki tepeye sahip olduğunda ters KL $D_{\textrm{KL}}(\pi_\theta \Vert e^{Q/\beta}/Z)$ minimizasyonu aralarındaki vadiye olasılık kütlesi koymayı cezalandırır; böylece tek kipli bir politika temiz biçimde tepelerden birine kilitlenir.

<!--en:52946d31-->
- **Yeniden parametrelendirme ve yol boyu gradyan:** $\tilde{a}_\theta(s, z) = c \tanh\big(\mu_\theta(s) + \sigma_\theta(s) z\big)$ yazmak, zincir kuralı aracılığıyla $\nabla_\theta L_\pi(\theta)$ gradyanının doğrudan $\partial Q_w(s, a) / \partial a$ içinden akmasını sağlar.

<!--en:a9e3f451-->
- **Yumuşak politika iyileştirme teoremi:** Her durumun ters KL izdüşümü $\pi_{\textrm{old}}$ politikasını iyileştirirse tüm $s$ durumları genelinde $V^{\pi_{\textrm{new}}}(s) \ge V^{\pi_{\textrm{old}}}(s)$ eşitsizliği sağlanır.

<!--en:d66c160e-->
::: {.slide title="Katı Kırpma Yol Boyu Gradyanı Neden Bozar?"}

<!--en:1a02c719-->
[Sınırlı Sürekli Eylemler]{.kicker}

<!--en:4f72deb8-->
- **Katı kırpma neden başarısız olur:** $|u| > c$ için $\frac{d}{du}\textrm{clip}(u, -c, c) = 0$ olması yol boyu aktör gradyanını sıfırlar ve kuyruk kütlesini $\pm c$ noktalarına yığmak sürekli $\log \pi(a \mid s)$ yoğunluğunu tanımsız hale getirir.

<!--en:35b3cbdc-->
- **Düzgün sıkıştırılmış Gauss:** $u \sim \mathcal{N}(\mu_\theta(s), \sigma_\theta(s)^2)$ örnekleyip $a = c\tanh(u) \in (-c, c)$ atamak her yerde $da/du = c(1 - \tanh^2 u) > 0$ kalmasını sağlar.

<!--en:f26f37a7-->
::: {.slide title="Tanh Değişken Değiştirme Jacobi Çarpanı"}

<!--en:adc8d257-->
[Yoğunluk Türetimi]{.kicker}

<!--en:f135fbf4-->
- $a_i = c \tanh(u_i)$ dönüşümü $\pm c$ sınırları yakınındaki aralıkları $da_i / du_i = c(1 - \tanh^2 u_i)$ Jacobi çarpanıyla sıkıştırdığından, $\pi(a)\,da = \mathcal{N}(u; \mu, \sigma)\,du$ olasılık korunumu şunu verir:
  $$\log \pi(a \mid s) = \sum_{i=1}^d \Big[\log \mathcal{N}(u_i; \mu_i, \sigma_i) - \log(1 - \tanh^2 u_i) - \log c\Big]$$

<!--en:699f940c-->
- $a = \pm 2$ yakınında $u$ değişkeninin üst kuyruğunu sıkıştırmak sınırda bir yoğunluk sivrilmesi üretir; Jacobi çarpanını atlamak bu yığılmayı kaçırır ve integrali $1.13 \neq 1$ yapar.

<!--en:0e9ec8e3-->
::: {.slide title="Sıkıştırılmış Gauss Politikasının Gerçekleştirimi"}

<!--en:927d2e90-->
[Politika Gerçekleştirimi]{.kicker}

<!--en:99758412-->
`SquashedGaussianPolicy`, 2 katmanlı bir ReLU gövdesini ve duruma bağlı ortalama ile log-standart sapma başlıklarını (`state_std=True`) sarar ve hiçbir zaman `arctanh` çağırmadan doğrudan sıkıştırma öncesi $u$ çekilişinden $\log \pi(a \mid s)$ değerini hesaplar:

<!--en:cbfb6e63-->
::: {.slide title="Sıkıştırılmış Gauss Politikasının Gerçekleştirimi (Devamı)"}

<!--en:927d2e90-2-->
[Politika Gerçekleştirimi]{.kicker}

<!--en:4e5c3e98-->
Değişken değiştirme: `log_prob_u` sıkıştırma öncesi $u$ çekilişinin log-olasılığını hesaplar ve `sample` yeniden parametrelendirilmiş bir eylemi log-olasılığıyla birlikte çeker:

<!--en:6f38d51d-->
::: {.slide title="Sıkıştırılmış Gauss Politikasının Gerçekleştirimi (Eylem Seçimi)"}

<!--en:927d2e90-3-->
[Politika Gerçekleştirimi]{.kicker}

<!--en:286a115b-->
Ortamda eylem seçimi NumPy durumlarını alır: `_draw`, `rng` gürültüsüyle başlıktan $u$ örneğini çeker ve `act` bunu sıkıştırır:

<!--en:503b5857-->
::: {.slide title="Sıkıştırılmış Gauss Politikasının Gerçekleştirimi (Eylem Seçimi, Devamı)"}

<!--en:927d2e90-4-->
[Politika Gerçekleştirimi]{.kicker}

<!--en:855b5fe8-->
`act_logp` ek olarak $\log \pi(a \mid s)$ değerini döndürür ve `act_greedy` değerlendirme için ortalamayı sıkıştırır:

<!--en:e70decf0-->
::: {.slide title="Sayısal Olarak Kararlı Log-Determinant ve Sayısal İntegral Denetimi"}

<!--en:16100594-->
[Sayısal Duyarlılık]{.kicker}

<!--en:3dbc339e-->
`float32` aritmetiğinde $|u| \ge 10$ için $\tanh(u)$ değeri $1.000000$ sayısına yuvarlanır ve $\log(1 - \tanh^2 u) = -\infty$ olur (basit bir $+10^{-6}$ koruması ise $-13.82$ değerinde donar ve $-2\tanh u$ geri çağırıcı gradyanını yok eder). Cebirsel yeniden yazım yıkıcı basamak kaybını ortadan kaldırır:

<!--en:6b9ddb5d-->
::: {.slide title="İkiz Eleştirmenler ve Polyak Ortalamalı Hedef Ağlar"}

<!--en:5dd2ff1d-->
[Eleştirmen Mimarisi]{.kicker}

<!--en:b5770f1d-->
- **Kırpılmış çift-Q, ikiz eleştirmenler:** $\nabla_a Q_w(s, a)$ yönünde tırmanan bir aktör sistematik olarak aşırı tahmin edilen eylemleri aradığından, SAC iki bağımsız $Q_{w_1}, Q_{w_2}$ eleştirmeni eğitir ve hem hedefte hem de aktör kaybında bunların **noktasal minimumunu** alır:
  $$y = r + \gamma(1 - \textrm{term})\Big(\min_{j=1,2} Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\Big)$$

<!--en:e060fc71-->
- **Polyak ortalaması ($\nu = 0.005$):** Her $250$ adımda bir sert sıçramalar yapmak yerine hedef ağırlıklar her güncellemeden sonra yavaşça kayar: $w_j^- \leftarrow \nu w_j + (1 - \nu) w_j^-$ (yarı ömür $\ln 2 / \nu \approx 139$ güncelleme).

<!--en:15576e8a-->
::: {.slide title="İkili Gradyan İnişi ile Otomatik Sıcaklık Ayarı"}

<!--en:c830629f-->
[Entropi Kısıtı]{.kicker}

<!--en:3877a89e-->
- **Hedef entropi $\bar{H} = -\dim(\mathcal{A})$:** Ödül ölçeklemesinden bağımsız olarak Pendulum üzerinde $-1.0\text{ nat}$ değerini dayatır.

<!--en:654b0ab0-->
- **Otomatik geri besleme döngüsü:** $\partial J / \partial \log\beta = \hat{H}_{\textrm{batch}} - \bar{H}$ bağıntısıyla aşırı rastgelelik ($\hat{H} > \bar{H}$) $\log\beta$ değerini düşürürken, dar entropi ($\hat{H} < \bar{H}$) $\log\beta$ değerini yükseltir.

<!--en:8be8012b-->
::: {.slide title="SoftActorCritic Kapsayıcısı ve Kayıp Fonksiyonları"}

<!--en:d5663700-->
[Modüler Bileşenler]{.kicker}

<!--en:2dcea2e4-->
`SoftActorCritic`; sıkıştırılmış Gauss aktörünü, birleştirilmiş $[s, a] \in \mathbb{R}^4$ girdisini alan ikiz eylem-değer eleştirmenleri $Q_{w_1}, Q_{w_2}$ ağlarını, bunların Polyak hedef kopyalarını ve $\log \beta$ parametresini bir araya getirir:

<!--en:556bceaf-->
::: {.slide title="Tam Bir SAC Güncelleme Adımının Yürütülmesi" layout="tight" only="pytorch"}

<!--en:61ab2693-->
[Güncelleme Adımı]{.kicker}

<!--en:51b6823b-->
Her `sac_step` çağrısı her iki eleştirmeni paylaşılan ikiz-minimum yumuşak hedefi $y$ üzerine regresyona sokar, $\beta \log \pi_\theta - \min_j Q_{w_j}$ ifadesinin yol boyu gradyanla aktörü günceller, politika entropisinin $\bar{H} = -1$ hedefini izlemesi için $\log \beta$ değerini günceller ve hedef ağları $\nu = 0.005$ oranıyla harmanlar:

<!--en:291e231e-->
::: {.slide title="Tam Bir SAC Güncelleme Adımının Yürütülmesi (Devamı)" layout="tight" only="pytorch"}

<!--en:61ab2693-2-->
[Güncelleme Adımı]{.kicker}

<!--en:c495f3c8-->
Sıcaklık adımı politika entropisini hedefine itmek için $\log \beta$ değerini ayarlar ve Polyak ortalaması hedef eleştirmenleri yavaşça kaydırır:

<!--en:2dd30582-->
::: {.slide title="Tam Bir SAC Güncelleme Adımının Yürütülmesi" layout="tight" only="jax"}

<!--en:61ab2693-3-->
[Güncelleme Adımı]{.kicker}

<!--en:51b6823b-2-->
Her `sac_step` çağrısı her iki eleştirmeni paylaşılan ikiz-minimum yumuşak hedefi $y$ üzerine regresyona sokar, $\beta \log \pi_\theta - \min_j Q_{w_j}$ ifadesinin yol boyu gradyanla aktörü günceller, politika entropisinin $\bar{H} = -1$ hedefini izlemesi için $\log \beta$ değerini günceller ve hedef ağları $\nu = 0.005$ oranıyla harmanlar:

<!--en:31bd7697-->
::: {.slide title="Tam Bir SAC Güncelleme Adımının Yürütülmesi (Devamı)" layout="tight" only="jax"}

<!--en:61ab2693-4-->
[Güncelleme Adımı]{.kicker}

<!--en:c495f3c8-2-->
Sıcaklık adımı politika entropisini hedefine itmek için $\log \beta$ değerini ayarlar ve Polyak ortalaması hedef eleştirmenleri yavaşça kaydırır:

<!--en:1b95cb3b-->
::: {.slide title="Politika Dışı Sürekli Eğitim Döngüsü"}

<!--en:b0a65151-->
[Eğitim Döngüsü]{.kicker}

<!--en:c1aad572-->
`warmup = 1000` tekdüze rastgele adımdan sonra `train_sac`, ortam adımı başına `utd` (**güncelleme-veri oranı**) adet gradyan adımı yürüterek hesaplama gücünü gerçek ortam etkileşimiyle takas etmemizi sağlar:

<!--en:db5e9a83-->
::: {.slide title="Politika Dışı Sürekli Eğitim Döngüsü (Devamı)"}

<!--en:b0a65151-2-->
[Eğitim Döngüsü]{.kicker}

<!--en:d6de6c4d-->
Her ortam adımı eylem seçer (ısınma sırasında tekdüze rastgele), geçişi saklar ve `utd` güncelleme çalıştırır; epizot sonları getiriyi, entropiyi ve $\beta$ değerini raporlar:

<!--en:87ff1839-->
::: {.slide title="Pendulum Üzerinde Örneklem Verimliliği: UTD 1 ve UTD 10"}

<!--en:a7187495-->
[Örneklem Verimliliği]{.kicker}

<!--en:b12ed616-->
- **Adım başına 1 güncelleme (`UTD 1`):** 20 tohum üzerinde **$5{,}400$ ila $11{,}200$ adımda** $-200$ eşiğini geçer (gösterilen üç tohumda $5{,}400$–$6{,}600$), yani REINFORCE algoritmasından yaklaşık $50\times$ daha az adım kullanır.

<!--en:d96b3565-->
- **Adım başına 10 güncelleme (`UTD 10`):** 20 tohum üzerinde **$2{,}400$ ila $4{,}000$ adımda** $-200$ eşiğini geçer (gösterilen üç tohumda $2{,}400$–$2{,}600$, yani $2{,}000$ adımlık ısınma artı pencere tabanına yakın) ve geçişe kadar $\sim 3\times$ daha fazla gradyan adımı öder.

<!--en:089ce766-->
::: {.slide title="Erken Getiri Çukurunun Tanısı: Pompalamadan Önce Sönümleme"}

<!--en:0ef4395b-->
[Davranışsal Analiz]{.kicker}

<!--en:3782b1e8-->
Getiriler neden $-170$ düzeyine tırmanmadan önce $2{,}000$. adım civarında rastgele politikanın $-1{,}200$ düzeyinden $-1{,}700$ düzeyine düşer? $2{,}000$. adımdaki aktörü üç analitik denetleyiciyle karşılaştırmak bu çukuru açıklar:

<!--en:0d4228ff-->
**Uzağı göremeyen sönümleme evresi:** $2{,}000$ adımda genç eleştirmen ödülleri yalnızca birkaç adım ileriye yaymıştır ve burada $0.1\dot\vartheta^2$ açısal hız maliyetini azaltmak baskındır. Bu nedenle aktör, çok adımlı yukarı savurma değeri yayılana kadar **hareketi sönümler** ($|\dot\vartheta| < 1\text{ rad/s}$) ve sarkacı en altta hareketsiz asılı bırakır ($\cos\vartheta \approx -0.93$, adım başına $\pi^2 \approx 9.9$ maliyet).

<!--en:3d5c2b80-->
::: {.slide title="Politika Entropisi Dinamiği: Öğrenilen ve Sabit Beta"}

<!--en:9e35e966-->
[Entropi Yörüngesi]{.kicker}

<!--en:ff697da5-->
- **Öğrenilen $\beta$, mavi eğri:** Politika entropisini yaklaşık $+1.3\text{ nats}$ değerinden $\bar{H} = -1.0\text{ nat}$ hedefine düzgün biçimde indirir ve $15{,}000$ adımdan itibaren sabit tutar.

<!--en:9c5bcf97-->
- **Sabit $\beta = 0.2$, turuncu eğri:** Entropi yukarı savurma öğrenilirken sıfırın birkaç onda bir nat altına düşer, ardından dengeleme öğrenildiğinde **yeniden yukarı sıçrar**; çünkü dengelenmiş bir eleştirmenin $h$ eğriliği düzdür ve ikinci dereceden bir eleştirmenin en iyi Gauss varyansı $\sigma^2 = \beta / h$ olarak ölçeklenir.

<!--en:24f4b275-->
::: {.slide title="İkili Sıcaklık Yörüngesi ve Örnekleme Maliyeti" layout="tight"}

<!--en:ebde68c7-->
[Sıcaklık ve Değerlendirme]{.kicker}

<!--en:a8e6633d-->
- **Log-doğrusal azalma:** $\hat{H} > -1$ iken Adam, $\log \beta$ değerini güncelleme başına yaklaşık $\approx 3 \times 10^{-4}$ öğrenme oranı kadar aşağı indirir ve $0.03$ yakınına yerleşmeden önce $6{,}000$ güncellemede ($7\text{k}$ ortam adımı) öngörülen $e^{-1.8} \approx 0.17$ değeriyle eşleşir.

<!--en:8a2dbc78-->
::: {.slide title="İkili Sıcaklık Yörüngesi ve Örnekleme Maliyeti (Devamı)" layout="tight"}

<!--en:ebde68c7-2-->
[Sıcaklık ve Değerlendirme]{.kicker}

<!--en:7d15b2bb-->
- **Yakınsamada sıfır maliyetli keşif:** Belirlenimci ortalama eylem $c\tanh\mu_\theta(s)$ ile stokastik örneklemeyi karşılaştırmak, duruma bağlı yayılımın en fazla $\sim 10$ getiri puanına mal olduğunu gösterir.

<!--en:69256d1a-->
::: {.slide title="Eleştirmen Kalibrasyonu: İkiz Minimum ve Tek Eleştirmen"}

<!--en:b9106305-->
[Değer Kalibrasyonu]{.kicker}

<!--en:6d78db23-->
Başlangıç durumu öngörüsü olan $\min_j Q_{w_j}(s_0, a_0)$ değerini gerçekleşen 200 adımlık iskontolu yumuşak getiri $\sum_{t=0}^{199} \gamma^t (r_t - \beta \log \pi_\theta(a_t \mid s_t))$ ile karşılaştırmak, ikiz eleştirmen minimumunun neyi önlediğini ortaya koyar:

<!--en:2ef729ed-->
Pendulum üzerinde her ikisi de $-200$ düzeyine ulaşsa da **tek eleştirmen** neredeyse her tohumda gerçek yumuşak getiriyi **sistematik olarak aşırı tahmin ederken**, **ikiz minimum** hemen her çalıştırmada gerçekleşen getirinin altında (en fazla birkaç puan üzerinde) kalır.

<!--en:b104f0fc-->
::: {.slide title="Kavram Kontrolü: Limitler, Eğrilik ve Jacobi Kuvvetleri"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:29bcd7d9-->
SAC algoritmasının matematiksel işleyişine ilişkin anlayışınızı sınayın:

<!--en:a43955d3-->
1. **Belirlenimci limit:** SAC algoritmasının aktör kaybında ve ikiz eleştirmen hedefinde hem $\beta = 0$ sıcaklığını hem de $\sigma_\theta = 0$ politika standart sapmasını sıfıra ayarlarsanız hangi algoritmayı geri elde edersiniz ve bu algoritma nasıl keşif yapmalıdır?

<!--en:a1fcfdf0-->
2. **Ödül yeniden ölçekleme:** Tüm Pendulum ödüllerini $10$ ile çarparsanız tam en iyi politika olan $\pi^\star$ değişmeden kalsın diye $\beta$ nasıl değişmelidir ve otomatik sıcaklık ayarı buna nasıl tepki verir?

<!--en:f67053a0-->
3. **Jacobi geri çağırıcı kuvveti:** $\log(1 - \tanh^2 u) = 2(\log 2 - u - \operatorname{softplus}(-2u))$ özdeşliğini kullanarak aktör kaybındaki $\frac{\partial}{\partial u}\big[-\beta \log(1 - \tanh^2 u)\big]$ türevini bulun; `float32` aritmetiğinde $u = 12$ noktasında korumalı $\log(1 - \tanh^2 u + 10^{-6})$ formülünü kullanırsanız ne olur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:7ecb603d-->
1. Aktör kaybı $-\min_{j=1,2} Q_{w_j}(s, c\tanh\mu_\theta(s))$ biçimini alır: **TD3 ikiz eleştirmenlerine sahip DDPG**. Politika belirlenimci olduğundan veri toplama sırasında eylemlere dışarıdan gürültü eklenmelidir.

<!--en:aad6789f-->
2. $r \to 10r$ ölçeklemesi, $r/\beta$ oranı değişmez kalsın diye **$\beta \to 10\beta$** gerektirir; $\partial J(\beta)/\partial \log\beta = \hat{H} - \bar{H}$ yalnızca entropiye bağlı olduğundan otomatik sıcaklık ayarı kendiliğinden $10\times$ daha büyük bir $\beta$ değerine yerleşir.

<!--en:a69fac6c-->
3. Tam türev **$+2\beta \tanh(u)$** değeridir ve doygunluğa ulaşmış sıkıştırma öncesi $u$ etkinleştirmelerini $0$ yönüne geri çeker; `float32` aritmetiğinde $u = 12$ noktasında $1 - \tanh^2(12)$ alttan taşarak $0$ olur, dolayısıyla korumalı formülün türevi **$0$** değerine düşüp kaybolur.

<!--en:b0e32c95-->
::: {.slide title="Özet: Yumuşak Aktör-Eleştirmen Bileşenleri ve Görevleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:a0b98ceb-->
| SAC bileşeni | Matematiksel ifade | Çözülen sorun | Pendulum üzerindeki ölçülen etki |

<!--en:1fe5cca1-->
| **Yumuşak eleştirmen hedefi** | $r + \gamma(1-\textrm{term})\big(\min_j Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\big)$ | Önem oranları olmadan politika dışı değer tahmini | 1 taze $\tilde{a}'$ çekilişinden ödül artı gelecek entropiyi değerlendirir |

<!--en:946fa5b5-->
| **Yol boyu aktör kaybı** | $\mathbb{E}_{s, z}\big[\beta \log \pi_\theta(\tilde{a}_\theta \mid s) - \min_j Q_{w_j}(s, \tilde{a}_\theta)\big]$ | Skor fonksiyonu gradyanlarının yüksek varyansı | Doğrudan $\partial Q / \partial a$ eğimi; REINFORCE yönteminden $\sim 50\times$ daha az adım |

<!--en:cb175832-->
| **Tanh log-det Jacobi terimi** | $-2\big(\log 2 - u - \operatorname{softplus}(-2u)\big) - \log c$ | Sert kırpmanın tanımsız yoğunluğu ve ölü gradyanları | `float32` alttan taşması olmadan yoğunluk integrali $1.000000$ olur |

<!--en:3cf2f648-->
| **İkiz eleştirmenler + Polyak** | $\min(Q_{w_1^-}, Q_{w_2^-})$, $w_j^- \leftarrow 0.005 w_j + 0.995 w_j^-$ | Aktör $Q$ değerini tırmanırken oluşan sürekli maksimizasyon yanlılığı | Öngörülen yumuşak değerleri hemen her çalıştırmada gerçekleşen getirilerde veya altında tutar |

<!--en:55257f7e-->
| **İkili sıcaklık ($\beta$)** | $\min_{\log\beta} -\log\beta\, \mathbb{E}[\log \pi_\theta(a \mid s) + \bar{H}]$ | Sabit $\beta$ değerinin ödül ölçeğine ve eleştirmen eğriliğine duyarlılığı | Eleştirmen düzleştikçe politika entropisini $\bar{H} = -1\text{ nat}$ düzeyine kilitler |
