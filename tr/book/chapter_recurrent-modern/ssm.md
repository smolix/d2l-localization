<!--en:e79c11de-->
# Durum Uzayı Modelleri

<!--en:2ee9485f-->
Bir bellek ne kadar sürmelidir? Bir tümcenin öznesi birkaç sözcük boyunca, bir paragrafın konusu birkaç yüz sözcük boyunca ve bir romandaki karakterin kimliği tüm kitap boyunca önem taşır. İlke olarak :numref:`sec_linear-recurrence` içindeki minGRU bu zaman ölçeklerinin herhangi birini öğrenebilir; ancak geçitleri $\sigma(0) = 1/2$ yakınında (tek adımlık bir yarı ömürle) başlar. Bir simgeyi 1000 adım boyunca korumak $0.999$ yakınında bir sönümleme (yarı ömür 693 adım) gerektirir ve $1/2$ başlangıç sönümlemeleri üzerinden 1000 adım geriye taşınan bir gradyan $2^{-1000}$ çarpanıyla küçülerek tek hassasiyette alttan taşar ve sıfırlanır. Tekdüze geçit ilklemesi de her kanala en baştan çeşitli bir zaman ölçekleri bankası sağlamaz.

<!--en:74f4035f-->
Sürekli zamanlı dinamik sistemler, çok zaman ölçekli sönümleme için doğal bir parametrelendirme sunar. Bir *durum uzayı modeli* (SSM), her kanalın belleğini ayrık $\Delta$ adım büyüklüğünde örneklenen, birbirinden farklı sönümleme hızlarına sahip sürekli zamanlı doğrusal diferansiyel denklemlerden oluşan bir banka olarak ele alır. Sistemi ayrıklaştırmak, adım başına sönümlemesi bir durum hızı ile bir kanal adım büyüklüğünün çarpımı tarafından belirlenen doğrusal bir yineleme verir; böylece daha eğitim başlamadan geniş bir yarı ömür yelpazesini ilkleyebilir, her kanala aynı anda $N$ zaman ölçeği verebilir ve zamanla değişmez dinamikleri FFT aracılığıyla nedensel bir evrişim olarak paralel hesaplayabiliriz. Aşağıda tam sıfırıncı mertebeden tutucu ayrıklaştırmasını türetiyor, :citet:`Gu.Gupta.Goel.Re.2022` tarafından önerilen köşegen S4D katmanını gerçekleştiriyor ve çok zaman ölçekli ilklemenin uzun menzilli bellek için kilit bileşen olup olmadığını 1000 adımlı gecikmeli geri çağırma üzerinde sınıyoruz.

<!--en:3e48283b-->
## Sürekli Zamandan Yinelemeye

<!--en:527c09ea-->
### Sürekli Zaman Dinamikleri

<!--en:e642048b-->
Bir $x(t)$ girdi sinyaliyle sürülürken $\lambda$ hızında sönümlenen skaler bir $h(t)$ durumuyla başlayalım:

<!--en:6c79490d-->
$x(t) = 0$ olduğunda çözüm $h(t) = e^{\lambda t} h(0)$ biçimindedir. Kararlılık, $h(t)$ üstel olarak sönümlensin diye $\lambda < 0$ koşulunu gerektirir ($\lambda = -1$ değerinde sürekli zamanın bir biriminden sonra $e^{-1} \approx 0.37$ kesri kalır); buna karşılık $\lambda > 0$ sınırsız biçimde büyür. Hepsinden önemlisi, $\lambda$ belirteç adımı başına değil *birim zaman başına* sönümleme hızıdır.

<!--en:99e10c8a-->
Bir *durum uzayı modeli*, :eqref:`eq_ssm_scalar` bağıntısını skaler bir $x(t)$ girdisinin sürdüğü ve skaler bir $y(t)$ çıktısına izdüşürülen $N$ boyutlu bir $\mathbf{h}(t) \in \mathbb{R}^N$ durum vektörüne genelleştirir:

<!--en:f3fe1487-->
burada $\mathbf{B} \in \mathbb{R}^N$ girdiyi duruma izdüşürür, *durum matrisi* $\mathbf{A} \in \mathbb{R}^{N \times N}$ durumu evrimleştirir, $\mathbf{C} \in \mathbb{R}^{1 \times N}$ onu okur ve $D \in \mathbb{R}$ doğrudan bir atlama bağlantısıdır.

<!--en:2ff4dddd-->
$\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$ matrisini köşegen olacak biçimde kısıtlayarak :eqref:`eq_ssm_cont` sistemini $\lambda_1, \ldots, \lambda_N$ hızlarında evrilen ve $\mathbf{C}$ tarafından doğrusal olarak birleştirilen $N$ bağımsız :eqref:`eq_ssm_scalar` kopyasına indirgiyoruz. Yoğun bir $\mathbf{A}$ matrisi adım başına $O(N^2)$ ve birleşmeli tarama birleştirmesi başına $O(N^3)$ maliyet getirirken, köşegen bir $\mathbf{A}$ yalnızca $O(N)$ skaler işlem gerektirir. Karmaşık sayılar üzerinde hemen hemen her matris köşegenleştirilebilir ve $\mathbf{B}, \mathbf{C}$ özvektör taban değişimini soğurur; dolayısıyla köşegen yapı ifade gücünden neredeyse hiçbir şey feda etmez :cite:`Gu.Gupta.Goel.Re.2022`. *Gerçel* $\lambda_n < 0$ hızları kullanmak, salt gerçel aritmetik karşılığında salınımlı kipleri ($\lambda = -\alpha + i\omega$, alıştırmalarda incelenir) bırakır.

<!--en:53018e88-->
Bir SSM katmanı, koordinat (kanal) başına böyle bir $N$ durumlu sistemi bağımsız olarak çalıştırarak $d$ boyutlu bir girdi dizisini işler ve toplam $d \times N$ sayılık bir katman durumu verir; bu da $d$ genişliğindeki bir minGRU katmanından $N$ kat daha büyüktür.

<!--en:4dd71554-->
### Ayrıklaştırma

<!--en:964492d5-->
:eqref:`eq_ssm_cont` sistemini ayrık bir belirteç dizisine uygulamak için sistemi $\Delta$ adım büyüklüğündeki aralıklarla örnekliyoruz; böylece $t$ adımı sürekli $t\Delta$ zamanına karşılık gelir. Girdiyi $((t-1)\Delta, t\Delta]$ aralığı boyunca $x_t$ değerinde sabit tutmak (*sıfırıncı mertebeden tutucu* veya ZOH varsayımı), :eqref:`eq_ssm_scalar` bağıntısının tam integralini almamızı sağlar. $\frac{\textrm{d}}{\textrm{d}t}(h + x_t/\lambda) = \lambda(h + x_t/\lambda)$ olduğundan, kaydırılmış $h + x_t/\lambda$ durumu bir adım boyunca $e^{\Delta\lambda}$ çarpanıyla sönümlenir: $h_t + x_t/\lambda = e^{\Delta\lambda}(h_{t-1} + x_t/\lambda)$. Yeniden düzenleme tam ayrık doğrusal yinelemeyi verir:

<!--en:7e0658bd-->
$\lambda = -1$ olduğunda $\bar{b} = 1 - \bar{a}$ elde ederiz; böylece :eqref:`eq_zoh`, $\bar{a} = e^{-\Delta}$ güncelleme geçidi rolünü üstlenmek üzere minimal GRU güncellemesiyle (:numref:`subsec_mingru`) bire bir aynı olan $h_t = \bar{a}\, h_{t-1} + (1 - \bar{a})\, x_t$ dışbükey birleşimine dönüşür. $\Delta$ adım büyüklüğü bellek uzunluğunu doğrudan denetler: $\lambda = -1$ için $\Delta = 0.01$ seçimi $\bar{a} = 0.990$ (yarı ömür 69 adım), $\Delta = 0.1$ seçimi $\bar{a} = 0.905$ (yarı ömür 7 adım) ve $\Delta = 1$ seçimi $\bar{a} = 0.37$ verir.

<!--en:3b561892-->
$\lambda = -e^\theta < 0$ ve $\Delta > 0$ olarak parametrelendirmek, tıpkı bir sigmoid geçit gibi $\bar{a} = e^{\Delta\lambda} \in (0, 1)$ olmasını güvence altına alır. Yeni olan şey, $\ln 2 / (\Delta|\lambda|)$ yarı ömrünün çarpanlarına ayrılmış yapısıdır (:numref:`fig_ssm_discretization`): $N$ adet $\lambda_1, \ldots, \lambda_N$ hızı bir kanalın durumlarını birbirinden farklı bağıl zaman ölçeklerine yayarken, tek kanal adım büyüklüğü $\Delta$ tüm $N$ zaman ölçeğini birlikte genişletir veya sıkıştırır.

<!--en:ef08f5bb-->
![Sıfırıncı mertebeden tutucu, gerçel bir $\lambda < 0$ hızını yalnızca $\Delta|\lambda|$ çarpımına bağlı olan adım başına $\bar{a} = e^{-\Delta|\lambda|}$ sönümlemesine dönüştürür. Etiketler adım cinsinden $\ln 2 / (\Delta|\lambda|)$ yarı ömrünü verir. Gölgeli bant, $\Delta$ değeri 0.001 ile 0.1 arasında ve $|\lambda|$ değeri 1 ile 16 arasında olmak üzere S4D ilklemesinin kapsadığı aralıktır.](../img/mdl-modernrnn-discretization.svg)

<!--en:a8e4daf6-->
Köşegen bir $\mathbf{A}$ için ZOH eleman bazında uygulanır: $\bar{a}_n = e^{\Delta \lambda_n}$ ve $\bar{b}_n = (e^{\Delta \lambda_n} - 1) b_n / \lambda_n$ ($\Delta\lambda_n$ küçükken yıkıcı birbirini götürmeyi önlemek için `expm1` aracılığıyla hesaplanır; yoğun matris üsteli $\bar{\mathbf{A}} = e^{\Delta\mathbf{A}}$ için bkz. :numref:`subsec_mdl-ode-driven-linear`).

<!--en:775ff312-->
Gerçel değerli S4D, $n = 1, \ldots, N$ için $\lambda_n = -n$ olarak ilkler (HiPPO Legendre izdüşüm matrisinin köşegeni :cite:`Gu.Dao.Ermon.ea.2020`) ve her kanalın $\Delta$ adım büyüklüğünü $[0.001, 0.1]$ aralığından log-tekdüze çeker. $N = 16$ ile başlangıç yarı ömürleri yarım adımın altından ($\Delta = 0.1, \lambda = -16$) 693 adıma ($\Delta = 0.001, \lambda = -1$) kadar uzanır ve daha tek bir gradyan adımı atılmadan :numref:`fig_ssm_discretization` içindeki gölgeli bandı kaplar.

<!--en:cce5006f-->
### Evrişimli Biçim

<!--en:b85c3a7c-->
$\bar{a}_n$, $\bar{b}_n$ ve $\mathbf{C}$ büyüklükleri $t$ belirteç konumuyla değişmediğinde sistem *doğrusal ve zamanla değişmezdir* (LTI). :eqref:`eq_zoh` bağıntısını $\mathbf{h}_0 = \mathbf{0}$ başlangıcından açmak, $n$ durumunun $\sum_{k \ge 0} \bar{a}_n^k \bar{b}_n x_{t-k}$ biriktirdiğini ve $\mathbf{C}$ okumasının $N$ durumu tek bir *nedensel evrişimde* topladığını gösterir:

<!--en:119e6caa-->
Her kanalın $\mathbf{K} = (K_0, K_1, \ldots)$ dürtü yanıtı, sönümlenen $N$ üstelin doğrusal bir birleşimidir. Dolayısıyla zamanla değişmez bir SSM üç eşdeğer görünüme izin verir (:numref:`fig_ssm_views`):

<!--en:bed05dd0-->
1. Parametrelerin hızları ve adım büyüklüklerini belirttiği **sürekli zamanlı ODE**;

<!--en:1fc07a07-->
2. Otoregresif üretim sırasında belirteç başına $O(1)$ zaman ve durumla kullanılan **ayrık yineleme**;

<!--en:51f52739-->
3. Hızlı Fourier Dönüşümü (FFT) aracılığıyla tüm $T$ eğitim konumu boyunca $O(T \log T)$ işle hesaplanan **nedensel evrişim**. S4 :cite:`Gu.Goel.Re.2022`, 16 384 adımlı Path-X kıyaslamasını çözmek için bu evrişimli görünümü kullandı. Evrişimli görünümün zamanla değişmez dinamikler gerektirdiğine, buna karşılık :numref:`sec_linear-recurrence` içindeki paralel taramanın sönümlemeler belirteç başına değiştiğinde bile çalıştığına dikkat edin.

<!--en:615bdadf-->
![Tek bir durum uzayı modelinin üç biçimi. Sol: sürekli zamanlı durum bir girdi darbesine yanıt verir. Orta: ayrıklaştırılmış sistem belirteç başına bir adım ilerleyen doğrusal bir yinelemedir. Sağ: açıldığında aynı sistem, çekirdeği tek bir darbeye verilen yanıt olan nedensel bir evrişimdir.](../img/mdl-modernrnn-ssm-views.svg)

<!--en:fce48777-->
### Zaman Ölçekleri ve Öğrenilen Çekirdekler

<!--en:f87a2adf-->
Çok durumlu köşegen bir SSM, bir minGRU katmanının başlangıç geçit ek girdilerini S4D sönümlemeleriyle eşleşecek biçimde ayarlamanın ötesinde ne katar? Birincisi, kanal başına tek $\Delta$ adım büyüklüğü tüm $N$ zaman ölçeğini birlikte ölçekler ve :numref:`sec_mamba` bunu girdiye bağlı hale getirecektir. İkincisi, $N$ durumu $\mathbf{C}$ okuması aracılığıyla birleştirmek her kanalın tek bir monoton sönümleme yerine $N$ üstelin toplamı olan bir $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$ evrişim çekirdeğini biçimlendirmesini sağlar.

<!--en:cb864c26-->
$N$ gerçel üstel, monoton olmayan bir gecikme çekirdeğine ne kadar yaklaşabilir? Bir kanalın 20 adım gerideki girdiyi okuması gerektiğini varsayalım: ya keskin bir sıçrama ($K_{20} = 1$, diğer her yerde sıfır) ya da gecikme 20 etrafında düzgün bir Gauss tümseği. Tek bir durum ($N = 1$) her zaman gecikme $0$ noktasında tepe yapar. Aşağıda $N \in \{1, 4, 16\}$ durumun ($\lambda_n = -n$ S4D hızlarında ve sabit $\Delta = 0.05$ değerinde) $\mathbf{c}$ okuma ağırlıklarını en küçük karelerle uyduruyor ve hem $\|\mathbf{K} - \textrm{target}\| / \|\textrm{target}\|$ bağıl artık hatasını hem de gereken $|\mathbf{c}|_\infty$ okuma ağırlıklarının büyüklüğünü inceliyoruz.

<!--en:6c5e8e17-->
$N = 1$ olduğunda çekirdek gecikme 0 noktasında tepe yapar ve her iki hedefi de kaçırır. $N = 16$ olduğunda tepe gecikme 20 noktasına kayar ve düzgün tümseğe 0.03 bağıl hatayla uyum sağlarken keskin sıçrama zayıf bir yaklaşıklıkta kalır (0.89 hata). Ancak `|c|` değerine bakın: gerçel üstellerle bu uyuma ulaşmak, almaşık işaretli ve birbirini neredeyse götüren $10^{11}$ civarında okuma ağırlıkları gerektirir; çünkü $e^{-n\Delta k}$ gerçel üstelleri bir taban olarak ağır biçimde kötü koşulludur. Bir mertebesindeki ağırlıklardan başlayan gradyan inişi böyle bir birbirini götürmeye ulaşamaz; bu nedenle gerçel değerli SSM çekirdekleri zaman pencereleri üzerinde geniş ortalamalar olarak kalır (buna karşılık $\lambda = -\alpha + i\omega$ karmaşık salınımlı hızları dik, Fourier benzeri bir taban sağlar; bkz. Alıştırma 3).

<!--en:8b3a515e-->
## Köşegen Durum Uzayı Katmanı

<!--en:8533ca20-->
### S4D Katmanı

<!--en:68f9d1f9-->
`S4D` katmanı $d$ kanalının her biri için $N$ gerçel durum tutar. Hızları $\lambda_n = -e^{\theta_n} < 0$ (`log_neg_rate`) ve adım büyüklüklerini `log_dt` aracılığıyla parametrelendirir, $\mathbf{B} = \mathbf{1}$ olarak sabitler (:eqref:`eq_ssm_kernel` içine yalnızca $b_n c_n$ çarpımı girdiğinden ve $\mathbf{C}$ öğrenildiğinden) ve `discretize` içinde :eqref:`eq_zoh` aracılığıyla $(\bar{\mathbf{a}}, \bar{\mathbf{b}})$ çiftini hesaplar.

<!--en:25cd3c62-->
Eğitim sırasında ileri geçiş her kanal için $T$ uzunluğundaki :eqref:`eq_ssm_kernel` çekirdeğini oluşturur ve dairesel taşmayı önleyen sıfır dolgulu $2T$ uzunluklu bir FFT aracılığıyla nedensel evrişim uygular.

<!--en:e7479483-->
Otoregresif üretim sırasında `step`, $d \times N$ boyutlu yinelemeli durumu sabit bellekle ve $O(dN)$ zamanda bir belirteç ilerletir.

<!--en:457429a8-->
FFT evrişiminin, paralel `linear_scan` taramasının ve ardışık `step` değerlendirmesinin tek hassasiyetli kayan nokta toleransına kadar uyuştuğunu doğrulayalım.

<!--en:452fa502-->
Her üç görünüm de $\sim 10^{-7}$ hata sınırına kadar örtüşür. LTI katmanları için FFT evrişiminin yığın boyunca dört boyutlu $(B, T, d, N)$ ara durum tensörünü bellekte oluşturmaktan kaçındığına ve yalnızca $(d, N, T)$ çekirdek kuvvetlerini gerektirdiğine dikkat edin.

<!--en:9ba405fa-->
### Uzun Menzilli Geri Çağırma

<!--en:f96efe62-->
Başlangıç zaman ölçeklerinin uzun menzilli belleği yönetip yönetmediğini sınamak için, :numref:`sec_lstm` içindeki gecikmeli geri çağırma karşılaştırma ölçütüne $T = 100$ ve $T = 1{,}000$ adımlık gecikmelerle geri dönüyoruz; görevin içeriğe dayalı süzme (:numref:`sec_mamba`) yerine salt koruma süresini sınaması için özdeş boş dolgular (`blank_fillers=True`) kullanıyoruz.

<!--en:574f60f4-->
Katmanı başlangıç zaman ölçekleriyle çaprazlayan dört yapılandırmayı karşılaştırıyoruz (:numref:`fig_ssm-recall-design`):

<!--en:d46724b2-->
1. Geçitleri $1/2$ yakınında başlayan **varsayılan `minGRU`**;

<!--en:f95d7602-->
2. **Varsayılan `S4D`** ($d = 64, N = 16$, $\Delta \in [0.001, 0.1]$, 693 adıma varan yarı ömürler);

<!--en:7a3b1b74-->
3. Hiçbir başlangıç yarı ömrü 7 adımı aşmasın diye $\Delta \in [0.1, 1.0]$ ile ilklenen **`S4D, short timescales`**;

<!--en:eecfeee3-->
4. Güncelleme geçidi ek girdileri her S4D kanalının en yavaş durumuyla eşleşecek biçimde $\Delta \in [0.001, 0.1]$ ile $\sigma(b) = e^{-\Delta}$ ($b = -\log(e^\Delta - 1)$) sağlayacak şekilde `init_timescales` aracılığıyla ilklenen **`minGRU, S4D timescales`**.

<!--en:5fe7d3d1-->
![Uzun menzilli geri çağırma deneyinin dört yapılandırması: her biri kısa ve uzun başlangıç zaman ölçeklerine sahip iki katman (minGRU ve S4D). Her hücre ilklemedeki en yavaş yarı ömrü ve bu en yavaş durumun 1000 adımlık gecikmeden sonra saklanan bir değerin ne kadarını hâlâ tuttuğunu verir. Sonucu zaman ölçekleri belirliyorsa sütunlar, katman belirliyorsa satırlar farklılaşacaktır.](../img/mdl-modernrnn-recall-grid.svg)

<!--en:0ccbeca0-->
`d2l.train_delayed_recall` aracılığıyla ($3 \times 10^{-3}$ öğrenme oranında 1500 Adam adımı) her modeli ikişer rastgele tohumla eğitiyor ve iki S4D türevi için eğitim sonrasındaki en yavaş $\ln 2 / \min_{d,n}(\Delta|\lambda_n|)$ yarı ömrünü de yazdırıyoruz.

<!--en:c35c7df7-->
Sonuç, katman sınıfını değil başlangıç zaman ölçeklerini izler: $T = 1{,}000$ gecikmesinde hem `S4D` hem de `minGRU, S4D timescales` tüm çalıştırmalarda %100 doğruluğa ulaşırken, varsayılan `minGRU` ve `S4D, short timescales` şans düzeyinde ($0.12$) takılı kalır. `S4D, short timescales` modelinin $T = 100$ gecikmesinde neden yine de başarılı olduğuna dikkat edin: en yavaş başlangıç yarı ömrü 7 adım olsa bile 99 adım boyunca zayıflama $e^{-0.1 \times 99} \approx 5 \times 10^{-5}$ kadardır; bu değer float32 hassasiyetinin üzerinde kalır ve Adam optimize edicisinin en yavaş yarı ömrü 100–200 adıma uzatması için yeterli gradyan sinyali sağlar. Oysa 999 adım boyunca $e^{-100} \approx 10^{-44}$ makine hassasiyetinin altında kaybolur ve en yavaş yarı ömrü 7 adım yakınında donmuş bırakır.

<!--en:d5817aad-->
Bununla birlikte zamanla değişmez dinamiklerin temel bir kör noktası vardır: $k$ gecikmesindeki her belirteç, ister kritik bir simge ister bilgi taşımayan bir dolgu olsun bire bir aynı $K_k$ ağırlığını alır. :numref:`sec_mamba` içinde her belirtecin kendi $\Delta_t$ adım büyüklüğünü seçmesine izin vererek S4D'nin çok zaman ölçekli durum bankasını girdiye bağlı seçimle birleştiriyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:d59e130a-->
$\lambda_n < 0$ hızlarına sahip sürekli zamanlı köşegen bir $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ durum uzayı modelini $\Delta$ adım büyüklüğünde sıfırıncı mertebeden tutucu altında ayrıklaştırmak, sönümlemeleri $\bar{a}_n = e^{\Delta\lambda_n}$ ve yarı ömürleri $\ln 2 / (\Delta|\lambda_n|)$ olan doğrusal bir yineleme verir. $\lambda_n = -n$ olarak ilklemek ve $\Delta$ değerini $[0.001, 0.1]$ boyunca log-tekdüze çekmek, `S4D` katmanının her kanalını yarı ömürleri 1 adımın altından yaklaşık 700 adıma kadar uzanan üstel sönümlü $N$ durumla donatır. Parametreleri zamanla değişmez olduğundan `S4D`, çıkarım zamanında $O(1)$ durumlu bir yineleme olarak ya da eğitim sırasında FFT aracılığıyla nedensel bir evrişim olarak eşdeğer biçimde hesaplanabilir. 1000 adımlı gecikmeli geri çağırmada uzun zaman ölçekli sönümlemelerle başlamak (ister `S4D` içinde ister `minGRU` geçit ek girdilerine aktarılmış olsun) öğrenmeyi mümkün kılan belirleyici etkendir; ancak sabit dinamikler ilgisiz girdileri yine de seçici olarak yok sayamaz.

<!--en:2294243a-->
## Alıştırmalar

<!--en:92b9e130-->
1. [code] **Ayrıklaştırma kuralları.** Sıfırıncı mertebeden tutucu, :eqref:`eq_ssm_scalar` bağıntısını bir yinelemeye dönüştürmenin birkaç yolundan biridir. İleri Euler kuralı $\bar{a} = 1 + \Delta\lambda$, geri Euler kuralı $\bar{a} = 1/(1 - \Delta\lambda)$ ve çift doğrusal kural $\bar{a} = (1 +
   \Delta\lambda/2)/(1 - \Delta\lambda/2)$ kullanır (:numref:`sec_mdl-stiffness-implicit`, iki Euler kuralını diferansiyel denklem çözücüleri olarak inceler).
    1. Her kural için her $\lambda < 0$ değerinin $|\bar{a}| < 1$ verdiği $\Delta$ adım büyüklüklerini bulun. Hangi kural kararlı bir sürekli sistemi kararsız hale getirebilir?
    1. $\lambda = -1$ ile geri Euler kuralının $z = \sigma(-\log\Delta)$ olmak üzere $h_t =
       z h_{t-1} + (1 - z) x_t$ güncellemesini, yani güncelleme geçidinin ön aktivasyonu adım büyüklüğünün negatif logaritması olan bir GRU karışımını verdiğini gösterin.
    1. $\lambda = -1$ ve $\Delta \in \{0.1, 1, 3\}$ için her kuralın birim basamak girdisine yanıtını benzetimle hesaplayın ve $1 - e^{-t}$ tam çözümüyle karşılaştırın.

<!--en:215647ef-->
1. [code] **Gecikmeler ve çekirdekler.** $N$ gerçel üstelin hangi bellekleri temsil edebildiğini incelemek için `fit_kernel` fonksiyonunu kullanın.
    1. $N = 16$ durum ve $\Delta = 0.05$ ile 5, 20 ve 50 gecikmelerindeki bir birim sıçramaya uyum sağlayın. Hata gecikmeyle nasıl değişir? Yanıtınızı en yavaş ve en hızlı durumun yarı ömürleriyle ilişkilendirin.
    1. 0.01 ile 0.2 arasındaki $\Delta$ adım büyüklükleri için gecikme 20 noktasındaki sıçramaya uyum sağlayın. Hangi $\Delta$ en iyi uyumu verir? Bu sonuç, eğitilmiş bir S4D katmanının belirli uzunlukta bir belleğe ihtiyaç duyan bir kanalın adım büyüklüğünü nasıl ayarlaması gerektiği konusunda ne düşündürür?
    1. En küçük kareler yerine sıfırdan başlayan gradyan inişiyle (Adam, birkaç bin adım) $\mathbf{c}$ vektörünü uydurun. Tümsek ve sıçrama için en küçük kareler hatasına ne kadar yaklaşırsınız? En küçük kareler uyumlarının ağırlıkları bu konuda ne öngörür?

<!--en:f62ddc7b-->
1. [code] **Karmaşık hızlar.** $\alpha > 0$ olmak üzere $\lambda =
   -\alpha + i\omega$ karmaşık hızına sahip bir durum dönerken sönümlenir.
    1. Sıfırıncı mertebeden tutucunun $\bar{a} = e^{-\alpha\Delta}
       e^{i\omega\Delta}$ verdiğini ve eşlenik hızlara, girdi ağırlıklarına ve okuma ağırlıklarına sahip iki durumun belirli $r \ge 0$ ve $\varphi$ için gerçel bir $K_k = r\,
       e^{-\alpha\Delta k} \cos(\omega\Delta k + \varphi)$ çekirdeği katkısı yaptığını gösterin. Böyle bir çiftin kaç gerçel parametresi ve bir gerçel durum çiftinin kaç parametresi vardır?
    1. Gerçel hızların temsil edemediği hangi çekirdekleri bu tür çiftler temsil edebilir? Sabit bir periyotla kendini tekrar eden bir girdiyi düşünün.
    1. `fit_kernel` fonksiyonunu $m = 0, \ldots, N-1$ için $\lambda_m = -1/2 + i\pi
       m$ karmaşık hızlarını (:citet:`Gu.Gupta.Goel.Re.2022` çalışmasındaki S4D-Lin ilklemesi) kullanacak ve çekirdeğin gerçel kısmına uyum sağlayacak biçimde değiştirin. Gecikme 20 noktasındaki sıçrama için hatayı ve ağırlıkların büyüklüğünü gerçel hızların uyumuyla karşılaştırın ve farkı açıklayın.

<!--en:f23f14ba-->
1. [code] **FFT ile evrişim.** `S4D` ileri geçişi FFT öncesinde diziyi ve çekirdeği dolguyla $2T$ uzunluğuna uzatır.
    1. FFT uzunluğu $T$ olacak biçimde dolguyu kaldırın ve çıktıları `step` çıktılarıyla karşılaştırın. Hangi çıktılar yanlıştır ve onlara ne eklenmiştir?
    1. Tam nedensel evrişimi veren en kısa dolgulu uzunluk nedir? Gerçekleştirimler bunu neden sıklıkla ikinin bir kuvvetine yukarı yuvarlar?

<!--en:bb1cffb5-->
[Tartışmalar](https://d2l.discourse.group/t/36781)

<!--en:7e974109-->
Yapılandırılmış durum uzayı modelleri (S4D)<br>**sürekli zaman dinamikleri · sıfırıncı mertebeden tutucu ayrıklaştırması · ODE–yineleme–evrişim üçlüsü · çok zaman ölçekli ilkleme**

<!--en:7707b282-->
::: {.slide title="Çok Zaman Ölçekli Bellek Neden Yapılandırılmış Sönümlemelere İhtiyaç Duyar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:c5811638-->
- **Üç büyüklük mertebesi:** Dil 10 belirteçlik sözdizimini, 200 belirteçlik paragraf konularını ve 1000+ belirteçlik varlık kalıcılığını kapsar.

<!--en:a8b45d49-->
- **Sıfır ek girdili alt taşma:** $\sigma(0) = 0.5$ değerindeki geçitler 1000 adımlık bir sinyali `float32` içinde $2^{-1000} = 0$ düzeyine zayıflatır.

<!--en:2b72389f-->
- **Yapılandırılmış durum bankası:** Sürekli zamanlı SSM'ler her kanala log-tekdüze bir $\Delta$ adım büyüklüğüyle ölçeklenen $N$ adet $\lambda_n = -n$ sönümleme hızı verir.

<!--en:18322994-->
::: {.slide title="Sürekli Zamanlı Doğrusal Durum Uzayı Modelleri (ODE Görünümü)"}

<!--en:921fe6a0-->
[Sürekli Zaman Dinamikleri]{.kicker}

<!--en:99303edb-->
- **Üstel kararlılık:** Negatif gerçel kısımlar $\textrm{Re}(\lambda_n) < 0$, bağdaşık $e^{\lambda_n t}$ çözümlerinin patlamadan düzgünce sönümlenmesini sağlar.

<!--en:a4bb8231-->
- **Dört işlemci:** Yazma vektörü $\mathbf{B}$, durum evrim matrisi $\mathbf{A} \in \mathbb{C}^{N \times N}$, okuma $\mathbf{C}$ ve atlama $D$.

<!--en:6b9a2f12-->
::: {.slide title="Köşegen Durum Matrisleri: Kanal Başına N Sızıntılı İntegral Alıcı"}

<!--en:c7674127-->
[Köşegen Yapı]{.kicker}

<!--en:2bdd717c-->
- **Ayrışık $O(N)$ bankası:** Köşegen $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$, $O(N^2)$ boyutlu bir matris ODE sistemini kanal başına $N$ paralel skaler sızıntılı integral alıcıya dönüştürür ($d \times N$ toplam durum).

<!--en:3eecd81a-->
- **Gerçel ve karmaşık köşegen:** Gerçel $\lambda_n = -e^{\theta_n}$ hızları düzgün sönümleme pencereleri verirken karmaşık hızlar salınım ekler.

<!--en:6d2b3497-->
::: {.slide title="Sıfırıncı Mertebeden Tutucu (ZOH) ile Tam Ayrıklaştırma"}

<!--en:9fe1a3e7-->
[Sürekliden Ayrığa]{.kicker}

<!--en:18a871ee-->
- **Sıfırıncı mertebeden tutucu:** $((t-1)\Delta, t\Delta]$ üzerinde $x(\tau) \equiv x_t$ sabit tutmak doğrusal ODE sisteminin kapalı biçimde integralini alır.

<!--en:dfa42e42-->
- **Sayısal kararlılık:** $\Delta|\lambda| \ll 1$ olduğunda birbirini götürmeyi önlemek için $\bar{b}$ değerini `expm1(dt * rate) / rate` ile hesaplayın.

<!--en:d66403c7-->
::: {.slide title="Adım Büyüklüğü Δ Bir Zaman Ölçeği Genişletme Geçidi Gibi Davranır"}

<!--en:ab5225f7-->
[Adım Büyüklüğü ve Güncelleme Geçidi]{.kicker}

<!--en:6daaceda-->
- **Tam dışbükey karışım ($\lambda = -1$):** Ayrıklaştırılmış ZOH, $\bar{a} = e^{-\Delta}$ koruma geçidiyle GRU/`minGRU` güncellemesiyle örtüşür.

<!--en:5fbf05a1-->
- **Ters zaman ölçeği yasası:** $\Delta$ değerini $1.0$ düzeyinden $0.001$ düzeyine küçültmek ayrık bellek yarı ömrünü $0.7$ adımdan $693$ adıma genişletir.

<!--en:ec27d088-->
::: {.slide title="Çarpanlarına Ayrılmış Yarı Ömürler ve S4D İlkleme Bandı"}

<!--en:0fbf111a-->
[Çok Zaman Ölçekli İlkleme]{.kicker}

<!--en:974aec87-->
- **Çarpanlarına ayrılmış yarı ömür:** $\lambda_n < 0$ ve kanal adım büyüklüğü $\Delta_c > 0$ olduğunda $(c, n)$ durumunun yarı ömrü şöyledir:
  $$\tau_{1/2}(c, n) = \frac{\ln 2}{\Delta_c\, |\lambda_n|}$$

<!--en:881bea9d-->
- **Gerçel S4D ilklemesi:** $n = 1, \ldots, 16$ için $\lambda_n = -n$ ayarlar (HiPPO Legendre matrisinin köşegeni, Gu vd., 2020) ve $\Delta_c$ değerini $[0.001, 0.1]$ üzerinden log-tekdüze çeker.

<!--en:46988ad1-->
- **Adım 0 yelpazesi:** Başlangıç yarı ömürleri $\ln 2 / (0.1 \times 16) = \mathbf{0.43\text{ steps}}$ ile $\ln 2 / (0.001 \times 1) = \mathbf{693\text{ steps}}$ arasına yayılır.

<!--en:ad169f10-->
::: {.slide title="Zamanla Değişmez SSM Modellerinin Evrişimli Görünümü"}

<!--en:78aa2b6e-->
[LTI Dualitesi]{.kicker}

<!--en:affc721a-->
- **Dürtü süzgeci:** $(\bar{a}_n, \bar{b}_n, c_n)$ zamanla değişmez olduğunda yinelemeyi açmak $T$ uzunluğunda nedensel bir $\mathbf{K}$ süzgeci verir.

<!--en:c821ec5e-->
- **$O(T \log T)$ FFT eğitimi:** $\mathbf{X}$ ve $\mathbf{K}$ dizilerini sıfır dolgusuyla $2T$ uzunluğuna uzatmak `rfft` / `irfft` aracılığıyla tüm $T$ çıktıyı paralel hesaplar.

<!--en:a616463a-->
::: {.slide title="Tek Sistem, Üç Görünüm: ODE, Yineleme, Evrişim"}

<!--en:44822927-->
[SSM Üçlüsü]{.kicker}

<!--en:3511b1ee-->
| Gösterim | Matematiksel biçim | Temel derin öğrenme rolü |

<!--en:411a20aa-->
| **1. Sürekli zamanlı ODE** | $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ | İlkeli çok zaman ölçekli ilkleme ($\lambda_n, \Delta$) ve çözünürlük değişmezliği |

<!--en:07755cb0-->
| **2. Ayrık yineleme** | $\mathbf{h}_t = \bar{\mathbf{a}} \odot \mathbf{h}_{t-1} + \bar{\mathbf{b}} x_t$ | Hızlı $O(1)$ durumlu, $O(dN)$ işli otoregresif belirteç üretimi (`step`) |

<!--en:b43be6a6-->
| **3. Nedensel evrişim** | $y = \mathbf{K} * x + D x$ | Sıfır dolgulu $2T$ uzunluklu FFT aracılığıyla hızlı $O(Td\log T)$ paralel LTI eğitimi |

<!--en:15d1b09d-->
::: {.slide title="N Gerçel Üstelin Yaklaşabildiği ve Yaklaşamadığı Hedefler"}

<!--en:3f6a346f-->
[Çekirdek İfade Gücü ve Koşullanma]{.kicker}

<!--en:baa5f505-->
Monoton $N$ gerçel üstelin toplamı olan $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$ ($\lambda_n = -n, \Delta = 0.05$) geçmiş bir belirteci okumak üzere $k = 20$ gecikmesinde tepe yapabilir mi? Keskin bir gecikme-20 **sıçramasına** ve düzgün bir gecikme-20 **Gauss tümseğine** en küçük karelerle $\mathbf{c} \in \mathbb{R}^N$ uyduruyoruz:

<!--en:45106644-->
**`bump |c|` değerine bakın ($\mathbf{8 \times 10^{10}}$):** $N = 16$ gerçel üstel en küçük karelerde gecikme-20 tümseğine uyum sağlasa da ($0.03$ hata), bunu başarmak $10$ ondalık basamağa kadar birbirini götüren almaşık işaretli ve $\sim 10^{11}$ büyüklüğünde okuma ağırlıkları gerektirir.

<!--en:43f24a52-->
::: {.slide title="Tuzak: Gerçel Üstel Tabanların Kötü Koşullanması"}

<!--en:482d49ef-->
[Gerçel SSM Modelleri Neden Pencere Ortalaması Alır?]{.kicker}

<!--en:7a421645-->
- **Vandermonde kötü koşullanması:** Gerçel $e^{-n\Delta k}$ kipleri monoton olarak sönümlenir; $k^*=20$ noktasında gecikmeli bir tümsek oluşturmak $\|\mathbf{c}\|_\infty \sim 10^{11}$ ile neredeyse eşdoğrusal eğrileri birbirinden çıkarmayı gerektirir.

<!--en:24d6c5c2-->
- **Karmaşık eşlenik hızlar (`S4D-Lin`):** Sanal kısımlar eklemek ($\lambda_m = -1/2 \pm i\pi m$), gecikmeli sıçramalara $O(1)$ ağırlıklarla uyum sağlayan dik sönümlü kosinüsler $e^{-\Delta k/2}\cos(\omega_m \Delta k)$ oluşturur.

<!--en:e3432875-->
::: {.slide title="S4D Gerçekleştirimi: Ayrıklaştırma, FFT ve Adım"}

<!--en:4b336367-->
[S4D Kod Mimarisi]{.kicker}

<!--en:1745f88b-->
`S4D`, `log_neg_rate` ($\lambda_n = -e^{\theta_n} < 0$) ve `log_dt` ($\Delta = e^\phi > 0$) parametrelerini tanımlar, $\mathbf{B} = \mathbf{1}$ sabitler ($K_k$ içine yalnızca $b_n c_n$ girdiğinden) ve hem FFT eğitimini hem de $O(1)$ durumlu üretimi destekler:

<!--en:24c722e9-->
- **LTI eğitimi sırasında bellek üstünlüğü:** FFT yolu, diziler boyunca 4B $(B, T, d, N)$ durumunu bellekte oluşturmak yerine yığın başına yalnızca bir kez $(d, N, T)$ kuvvet tensörünü kurar.

<!--en:1e976f6f-->
::: {.slide title="Evrişim, Tarama ve Adım İşlemlerinin Sayısal Eşdeğerliği"}

<!--en:76eb996f-->
[Doğrulanmış S4D Katmanı]{.kicker}

<!--en:15c10c38-->
`S4D` modülümüz `log_neg_rate` ($\lambda_n = -e^{\theta_n} < 0$), `log_dt` ($\Delta = e^{\phi} > 0$), okuma `C` ve atlama `D` parametrelerini saklar ($K_k$ içine yalnızca $b_n c_n$ girdiğinden $\mathbf{B} = \mathbf{1}$ sabitlenir). $T = 50$ üzerinde FFT `forward`, `linear_scan` ve belirteç belirteç `step` karşılaştırması:

<!--en:7342022b-->
Her üç değerlendirme algoritması da `float32` yuvarlamasına ($\sim 10^{-7}$) kadar bire bir aynı matematiksel fonksiyonu hesaplar.

<!--en:15881a62-->
::: {.slide title="Geri Çağırmada Zaman Ölçeklerini Mimariden Ayırma"}

<!--en:5fc3bff8-->
[Kontrollü Çıkarma Tasarımı]{.kicker}

<!--en:04ba46d0-->
- **2×2 deney matrisi:** Gecikmeli geri çağırma ($T \in \{100, 1{,}000\}$) üzerinde mimariyi ($N=1$ ile `minGRU` ve $N=16$ ile `S4D`) başlangıç yarı ömür yelpazesiyle ($\le 7$ adım ve $693$ adım) çaprazlar.

<!--en:bda7ebd7-->
- **S4D zaman ölçeklerini geçitlere aktarma:** $b_c = -\log(e^{\Delta_c} - 1)$ ayarlamak, `minGRU` başlangıç geçidi $\sigma(b_c) = e^{-\Delta_c}$ değerini S4D'nin log-tekdüze ufkuyla hizalar.

<!--en:27b81d22-->
::: {.slide title="1000 Adımlı Gecikmeli Geri Çağırma: Başlangıç Zaman Ölçekleri Belirler"}

<!--en:935fbeb2-->
[Uzun Menzilli Geri Çağırma Sonuçları]{.kicker}

<!--en:1b486384-->
$T = 100$ ve $T = 1{,}000$ gecikmelerinde iki rastgele tohum boyunca test doğruluğu (şans düzeyi $= 0.125$) ve eğitim sonrası en yavaş yarı ömür ($\ln 2 / \min(\Delta|\lambda_n|)$):

<!--en:7ec9d66c-->
**Kontrol modelleri yer değiştirir:** $T = 1{,}000$ gecikmesinde S4D zaman ölçekleriyle ilklenen `minGRU` **$1.00$ doğruluğa** ulaşırken, kısa zaman ölçekleriyle ($\le 7$ adım) ilklenen `S4D` **$0.12$ (şans düzeyi)** değerine çöker.

<!--en:a5233211-->
::: {.slide title="7 Adımlık Başlangıç Yarı Ömürleri Neden 1000 Değil de 100 Adımda Başarır?"}

<!--en:48906f30-->
[Kayan Nokta Gradyan Ufku]{.kicker}

<!--en:56026645-->
Çıktı tablosunun alt satırlarına (`slowest half-life after training`) dikkatle bakın:

<!--en:f90ef5bc-->
- **$T = 100$ gecikmesinde (`S4D, short timescales` başarır):** En yavaş başlangıç hızı $\Delta|\lambda_1| = 0.1$ iken $99$ dolgu adımı boyunca başlangıç sinyal zayıflaması $e^{-0.1 \times 99} = e^{-9.9} \approx \mathbf{5 \times 10^{-5}}$ olur. $5 \times 10^{-5}$ değeri `float32` hassasiyetinin ($\sim 10^{-7}$) oldukça üzerinde olduğundan Adam sıfırdan farklı bir gradyan alır ve en yavaş yarı ömrü **$7$ adımdan yaklaşık $100$–$200$ adıma** uzatır.

<!--en:20ffc36d-->
- **$T = 1{,}000$ gecikmesinde (`S4D, short timescales` donar):** $999$ adım boyunca başlangıç zayıflaması $e^{-0.1 \times 999} \approx \mathbf{4 \times 10^{-44}}$ olur; bu da `float32` gradyan birikiminde tamamen alttan taşarak sıfırlanır ve en yavaş yarı ömrü **$7$ adımda** donmuş bırakır.

<!--en:f270d9d8-->
::: {.slide title="LTI Modellerinin Kör Noktası: İçerik Körlüğü"}

<!--en:3ad8870e-->
[LTI Modellerinden Seçiciliğe]{.kicker}

<!--en:2a010b17-->
$1{,}000$ adımlı S4D geri çağırma testinde neden *özdeş boş dolgular* (`blank_fillers=True`) kullandık?

<!--en:1d3ffda7-->
- **Sabit gecikme ağırlıkları:** Zamanla değişmez bir $y_t = \sum_{k=0}^{t-1} K_k x_{t-k} + D x_t$ evrişiminde $K_k$ ağırlığı hiçbir zaman $x_{t-k}$ belirtecinin kendisine değil, **yalnızca $k$ uzaklığına** bağlıdır.

<!--en:1fa20c86-->
- **Gürültülü dolguları veya değişken gecikmeleri yok sayamaz:** Önemli belirteçler değişen dolgu belirteçleri arasında öngörülemez konumlarda belirdiğinde herhangi bir sabit $K_k$ süzgeci hedef belirteçlerle dolgu gürültüsünü sabit ağırlıklarla karıştırır.

<!--en:45663d15-->
**Sırada (§{sec_mamba} Seçici Durum Uzayı Modelleri):** $\boldsymbol{\Delta}_t$ adım büyüklüğünü, $\mathbf{B}_t$ yazma vektörünü ve $\mathbf{C}_t$ okuma vektörünü $\mathbf{x}_t$ girdi belirtecinin fonksiyonları haline getirerek S4D'nin çok zaman ölçekli durum bankasını `minGRU` modelinin içeriğe dayalı geçitlemesiyle birleştiriyoruz.

<!--en:c0622270-->
::: {.slide title="Kavram Kontrolü: ZOH Ayrıklaştırması ve FFT Dolgusu"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:a3845fe0-->
Sürekli zamanlı durum uzayı modellerine hâkimiyetinizi şu üç soruyla sınayın:

<!--en:a5c7c573-->
1. Hızı $\lambda = -2$ olan sürekli zamanlı bir durum için sıfırıncı mertebeden tutucu altında hangi $\Delta$ adım büyüklüğü $500$ belirteç adımlık bir ayrık yarı ömür verir?

<!--en:7a7bd16f-->
2. `S4D.forward` neden `rfft` ve `irfft` çağırmadan önce hem $\mathbf{X}$ girdi dizisini hem de $\mathbf{K}$ çekirdeğini dolguyla $T$ uzunluğundan $2T$ uzunluğuna uzatır?

<!--en:f044c02b-->
3. S4D'nin $\bar{a} = e^{-\Delta}$ ($\Delta \in [0.001, 0.1]$) başlangıç sönümleme yelpazesini standart bir $\sigma(b)$ sigmoid geçidinin $b$ güncelleme geçidi ek girdisine nasıl aktarabilirsiniz?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:975df078-->
2. DFT frekans bölgesindeki çarpma, periyodu $N_{\text{FFT}}$ olan **dairesel evrişimi** hesaplar; en az $2T - 1$ uzunluğuna ($2T$ değerine yuvarlanır) sıfır dolgusu yapılmazsa $t \approx T$ civarındaki geç belirteçler başa sararak $t \approx 0$ civarındaki erken çıktıları bozar ve nedenselliği ihlal eder.

<!--en:a66f8a13-->
3. $\sigma(b) = 1/(1 + e^{-b}) = e^{-\Delta} \implies e^{-b} = e^\Delta - 1 \implies \mathbf{b = -\log(e^\Delta - 1)}$ denklemi çözülür (`-log(expm1(dt))` aracılığıyla hesaplanır).

<!--en:835f3573-->
::: {.slide title="Özet: Yapılandırılmış Durum Uzayı Modelleri (S4D)"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:3d797bd1-->
| Kavram / bileşen | Matematiksel biçim | Uygulama ve sistem rolü |

<!--en:52257ad4-->
| **Köşegen ODE bankası** | $h_n'(t) = \lambda_n h_n(t) + x(t)$, $\lambda_n = -e^{\theta_n} < 0$ | Kanal başına $N$ bağımsız hız; $O(dN)$ durum ve adım başına iş |

<!--en:bf8440a8-->
| **Sıfırıncı mertebeden tutucu (ZOH)** | $\bar{a}_n = e^{\Delta \lambda_n}$, $\bar{b}_n = (e^{\Delta \lambda_n} - 1)/\lambda_n$ | $\Delta$ adımı boyunca parçalı sabit girdiler için tam ayrık yineleme |

<!--en:e71670cb-->
| **Çarpanlarına ayrılmış yarı ömür** | $\tau_{1/2} = \ln 2 / (\Delta|\lambda_n|)$ | $\lambda_n = -n$ hızları durumları ayırır; $\Delta \in [10^{-3}, 10^{-1}]$ yarı ömürleri $693$ adıma ölçekler |

<!--en:3370971e-->
| **Evrişimli dualite** | $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$, $y = \mathbf{K} * x + D x$ | Sıfır dolgulu $2T$ uzunluklu FFT, LTI eğitim geçişini $O(Td\log T)$ zamanda hesaplar |

<!--en:2cfab0d0-->
| **Gerçel ve karmaşık hızlar** | $\lambda_n \in \mathbb{R}_-$ karşısında $\lambda_n = -\alpha + i\omega$ | Gerçel hızlar düzgün pencere ortalamaları kurar; karmaşık hızlar keskin gecikme sıçramalarına uyar |

<!--en:6c4ee562-->
| **LTI sınırlaması** | $x_{t-k}$ değerinden bağımsız sabit $K_k$ gecikme ağırlıkları | $1{,}000$ adımlı sabit gecikmeli geri çağırmayı çözer ama hedef konumlar değiştiğinde başarısız olur (§{sec_mamba}) |
