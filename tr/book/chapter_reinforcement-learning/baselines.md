<!--en:6ae91db4-->
# Temel Çizgiler ve Varyans Azaltma

<!--en:33079fe0-->
Bir önceki bölümde örneklenen her eylemin log-olasılığını kendi yörüngesinin getirisiyle orantılı biçimde yükselterek bir politika eğitmiştik:

<!--en:b28bd62a-->
Ortalamada bu tahmin, beklenen getiri $J(\theta)$ büyüklüğünün gradyanıdır. Ancak tek bir çekilişte öyle değildir: güncelleme başına dört epizot kullanıldığında kısmen eğitilmiş bir politikadaki tek bir tahmin çoğunlukla gradyan uzunluğunun üç katından fazla sapıyor ve hiç başarı içermeyen bir yığın hiçbir güncelleme üretmiyordu. Ağırlıklar bunun büyük kısmını açıklar. Durgun gölde her getiri ya sıfırdır ya da $\gamma^{T-1}$ değerindedir; dolayısıyla bir eylem ya görmezden gelinir ya da ödüllendirilir. Başarılı bir epizottaki gereksiz bir dolambaç yukarı itilirken başarısız bir epizotta deliğe atılan adım hiçbir zaman aşağı itilmez.

<!--en:a3678510-->
Williams, REINFORCE yöntemini tanıtan 1992 tarihli makalesinde bu sorunu gördü ve orada bir çare önerdi: ağırlıklandırmadan önce getiriden bir referans düzeyini, yani bir *temel çizgiyi* (baseline) çıkarmak :cite:`Williams.1992`. İstatistikçiler buna *kontrol değişkeni* (control variate) der. Ortalamasını bildiğiniz bir büyüklüğü çıkardığınızda tahmin ortalamasını korurken varyansı düşebilir. Bu bölüm, politikanın kendi eyleminin skorunun ortalamasının sıfır olduğu gerçeğinden yola çıkarak hangi büyüklüklerin çıkarılabileceğini ve her birinin tam gradyanlara göre ölçüldüğünde ne kadar varyans giderdiğini ortaya koyar. Bir sonraki bölümün aktör-eleştirmen yöntemleri ile dil modellerinin eğitim sonrası aşamasında kullanılan grup tabanlı güncellemeler, başka temel çizgilere sahip aynı tahmin edicidir.

<!--en:b04bfb8d-->
Durgun gölü, $\gamma = 0.95$ değerini ve :numref:`sec_policygradient` içindeki softmax tablosunu koruyoruz. Durgun gölde her eylem getiriyi gözle görülür biçimde etkiler; kaygan buzda ise başarı büyük ölçüde şanstır ve getiri tek bir eylem hakkında pek az şey söyler (:numref:`sec_policygradient` bulgusuna göre tekdüze başlangıçta aynı hassasiyet için orada yaklaşık dokuz kat daha büyük bir yığın gerekir). Her güncelleme varyans farklarının görünmesine yetecek kadar az olan dört epizot kullanır ve her eğitim karşılaştırması yirmi tohum, en büyük adım büyüklüğünde ise yüz tohum çalıştırır. Epizotlar 200 adımdan sonra kesilir. Yalnızca bir döngüye sıkışmış bir politika bu kadar uzun yürür ve değeri sıfıra yakındır; dolayısıyla bu kesme hiçbir ağırlığı ölçülebilir ölçüde değiştirmez, ancak o olmasaydı aşağıda kullanılan büyük adım büyüklükleri binlerce adım uzunluğunda epizotlar üretirdi.

<!--en:61f302bc-->
## Sıfır Ortalamalı Özdeşlik

<!--en:7ac04572-->
Bu bölümdeki her yöntem bir skorun ağırlığını değiştirir ve ortalamayı yerinde bırakmak zorundadır. Politika gradyanı teoreminin (:numref:`sec_policygradient`) ispatında zaten kullanılan tek bir özdeşlik bunu garanti eder; burada onu türevlenebilir her politika için ifade ediyoruz.

<!--en:e462f16d-->
### Sıfır Ortalamalı Lemma

<!--en:28bca877-->
Softmax tablosu için $s$ durumundaki $a$ eyleminin skoru yalnızca tek bir sıfırdan farklı bloğa, yani $s$ durumunun tercihlerine sahiptir:

<!--en:c3f18593-->
$s$ durumunda politikanın kendi eylemi üzerinden ortalandığında gösterge fonksiyonunun ortalaması $\pi_\theta(a' \mid s)$ olur ve ikinci terimi götürür. Bu sadeleşme türevlenebilir her politika için geçerlidir.

<!--en:9e9cc77a-->
**Lemma.** Her $s$ durumu için $\ \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\ \nabla_\theta \log \pi_\theta(a \mid s) = 0$.

<!--en:be95708e-->
**İspat.** $\sum_a \pi_\theta(a \mid s) \nabla_\theta \log \pi_\theta(a \mid s) = \sum_a \nabla_\theta\, \pi_\theta(a \mid s) = \nabla_\theta \sum_a \pi_\theta(a \mid s) = \nabla_\theta 1 = 0.$ $\blacksquare$

<!--en:74eaf309-->
Sözlü olarak ifade edersek: herhangi bir durumda örneklenen eylemin skorunun ortalaması sıfırdır. Bir eylemin kazandığı olasılık kütlesini diğerleri kaybeder.

<!--en:384e71b5-->
### Koşullu Özdeşlik

<!--en:8ce32343-->
İşe yarar sonuç biraz daha güçlüdür. $c$ büyüklüğünün, etmen $s_t$ durumunda durduğu anda zaten belirlenmiş herhangi bir nicelik olduğunu varsayalım: yörüngede daha önce toplanmış bir ödül, bir sabit ya da doğrudan $s_t$ durumunun bir fonksiyonu. $(s_0, a_0, r_0, \ldots, s_t)$ yörünge önekine koşullandığında $a_t$ eylemi hâlâ rastgeleyken $c$ değeri sabittir ve politika yalnızca $s_t$ durumuna başvurduğu için içteki beklenti tam olarak lemmanın kapsadığı beklentidir:

<!--en:4d785fac-->
Bu nedenle REINFORCE tahmin edicisindeki herhangi bir skoru böyle bir büyüklükle çarpabilir ya da böyle bir büyüklüğü ağırlığından çıkarabiliriz; ortalama yerinden oynamaz. Koşul önek hakkındadır: $a_t$ eylemine veya ondan sonra gerçekleşen herhangi bir şeye bağlı olan bir büyüklük bu kapsamda değildir.

<!--en:ef33d8d7-->
## Kalan Ödül, Temel Çizgiler ve Kontrol Değişkenleri

<!--en:659ba126-->
Bu özdeşlik $t$ adımındaki ağırlık üzerinde iki işleme izin verir: $a_t$ öncesinde sabitlenen terimleri düşürmek ve $a_t$ öncesinde sabitlenen bir büyüklüğü çıkarmak. İkisi de ortalamayı değiştirmez. Varyansı azaltıp azaltmadıkları ise ayrı bir sorudur.

<!--en:331c31a1-->
### Kalan Ödül ve Nedensellik

<!--en:7413758e-->
REINFORCE tahmin edicisinde $t$ adımındaki skor, $a_t^i$ eylemi çekilmeden önce toplanan ödüller de dahil olmak üzere tüm yörüngenin $R(\tau_i)$ getirisiyle çarpılır. Ön ek bu ödülleri zaten sabitler; dolayısıyla koşullu özdeşlik gereği $t$ adımındaki skorla çarpımlarının ortalaması sıfırdır. Bunları kaldırmak geriye şunu bırakır:

<!--en:3e798be9-->
Bu *nedenselliktir*: bir eylem geçmişi değil geleceği etkileyebilir. İçteki toplam $\gamma^t \hat{G}_t$ değerine eşittir; burada

<!--en:60db3d61-->
$t$ adımından itibaren *kalan ödül* (reward-to-go), yani epizodun geri kalanının iskontolu getirisidir. Yalın tahmin edici $T$ adet skordan oluşan bir toplamı kendisi de $T$ adım üzerinden bir toplam olan getiriyle çarptığından ödüller her adımda geldiğinde varyansı epizot uzunluğuyla hızla büyür; daha önceki ödülleri kaldırmak her skoru çarpan toplamı kısaltır. Yine de ortalaması sıfır olan bir terimi kaldırmak tek başına varyansı her zaman düşürmez; çünkü kaldırılan terim geriye kalanla ilintili olabilir. Aşağıdaki ölçümler her iki sonucu da gösterir.

<!--en:633fae28-->
Bizimki de dahil olmak üzere gerçekleştirimler $\gamma^t$ çarpanını da düşürür ve $t$ adımındaki skoru yalnızca $\hat{G}_t$ ile ağırlıklandırır:

<!--en:fe1073e8-->
$\gamma^t$ çarpanını düşürmeye özdeşlik izin vermez. Bu tercih bir duruma yapılan geç bir ziyareti erken bir ziyaret kadar ağır sayar; dolayısıyla $\gamma < 1$ için :eqref:`eq_rtg` ortalaması $\nabla_\theta J$ yönünden sapar. :citet:`Thomas.2014` aktör-eleştirmen algoritmalarındaki bu yanlılığı saptamış ve :citet:`Nota.Thomas.2020` bu güncellemenin hiçbir amaç fonksiyonunun gradyanı olmadığını gösterdi. Aşağıda incelenen politikada bu eğilme yaklaşık sekiz derecedir ($0.991$ kosinüs değeri) ve ortalama yaklaşık $1.4$ kat daha uzundur (:exref:`ex_baselines-reward-to-go-taken-apart` alıştırması). Bu tahmin edici üzerine kurulan yöntemlerin paylaştığı bu uzlaşıyı koruyor ve her iki sürümü de ölçüyoruz.

<!--en:f78f8c78-->
Her adımın kalan ödülü, son adımdan sonra sıfırdan başlayarak $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$ bağıntısıyla epizot başına tek bir geri geçişten elde edilir. `backward_scan`, :numref:`sec_policygradient` içindeki `Batch.episodes` metodunun bildirdiği her epizot üzerinde herhangi bir vektör ve çarpan için bu özyinelemeyi çalıştırır (ilerleyen bölümler başka büyüklükleri başka çarpanlarla tarar); `reward_to_go` ise bunu $\gamma$ çarpanıyla ödüllere uygular:

<!--en:f1e0afa7-->
### Temel Çizgiler

<!--en:7c5f1810-->
İkinci işlem çıkarmadır. İster bir sabit ister mevcut durumun bir $b(s_t)$ fonksiyonu olsun, $s_t$ durumuna kadarki yörünge ön ekinin belirlediği herhangi bir $b$ büyüklüğü kalan ödülden çıkarılabilir:

<!--en:aac9fe65-->
Böyle bir $b$ büyüklüğüne *temel çizgi* denir. Ek terim $b(s_t)$ ile skorun çarpımıdır ve koşullu özdeşlik uyarınca ortalaması sıfırdır; dolayısıyla :eqref:`eq_pg_baseline` ile :eqref:`eq_rtg` aynı ortalamaya sahiptir.

<!--en:0e435392-->
Gölde hiçbir kalan ödül negatif değildir; bu yüzden bir temel çizgi olmadan örneklenen hiçbir eylem aşağı itilmez. Tipik kalan ödüle yakın bir değeri çıkarmak tipik düzeyden daha iyi sonuç veren devamlara pozitif, daha kötü sonuç verenlere ise negatif ağırlıklar verir. Ortalama değişmiyorsa öğrenme nasıl değişebilir? Bir sonraki alt bölümün hesaplayacağı varyans aracılığıyla. Peki ağırlığın en iyi tahmin edicisi olan $Q(s_t, a_t)$ değerinin bir tahminini neden çıkarmayalım? Çünkü bu değer $a_t$ eylemine bağlıdır; bu durumda özdeşlik artık geçerli olmaz ve ortalama kayar (:exref:`ex_baselines-admissible` alıştırması).

<!--en:50a04b06-->
### Kontrol Değişkenleri

<!--en:f39b095f-->
Temel çizgi çıkarma işlemi Monte Carlo tahminine yönelik genel bir yöntemin özel bir örneğidir. $\mathbb{E}[X]$ değerini istediğimizi ve her örneğin beklentisi bilinen ilintili bir $Y$ büyüklüğünü de içerdiğini varsayalım. Herhangi bir $c$ skaleri için şunu tanımlayalım:

<!--en:2c3d53da-->
$\mathbb{E}[Y-\mathbb{E}[Y]]=0$ olduğundan her $c$ için $X_c$ tahmin edicisi $X$ ile aynı beklentiye sahiptir. Varyansı ise

<!--en:b6bae1d5-->
$c$ cinsinden ikinci dereceden bir ifadedir ve şu noktada en aza iner:

<!--en:d5203bfa-->
$c^*$ değerini yerine koymak varyansı $(1 - \mathrm{corr}^2)\, \textrm{Var}(X)$ düzeyine indirir; burada $\mathrm{corr}$, $X$ ile $Y$ arasındaki ilintidir. Güçlü ilinti büyük bir azalmaya olanak tanır: $\mathrm{corr}=0.9$ değerinde varyans yaklaşık beş kat düşerken $\mathrm{corr}=0$ değerinde değişmeden kalır. $Y$ büyüklüğüne $X$ için bir *kontrol değişkeni* denir.

<!--en:60c07ccb-->
Bir politika gradyanı için $X = \hat{G}_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ ve $Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ alalım. Lemma uyarınca $\mathbb{E}[Y\mid s_t]=0$ olur ve $c=b(s_t)$ seçimi :eqref:`eq_pg_baseline` ifadesini geri verir: bir temel çizgi, skordan kurulan bir kontrol değişkenidir. En iyi katsayı her durum için ayrı hesaplanan $c^*$ değeridir; vektör değerli bir skor için çarpımların yerini iç çarpımlar alır ve :exref:`ex_baselines-optimal-constant-baseline` alıştırmasındaki en iyi $b^*$ temel çizgisini verir. :citet:`Greensmith.Bartlett.Baxter.2004` bu analizi politika gradyanları için geliştirir.

<!--en:31c62bf6-->
En küçük örnek etkinin büyüklüğünü gözler önüne serer. :numref:`fig_rl_score_ascent` içindeki tek adımlı problemi ele alalım: $\mu = 0$ değerinde $\mathcal{N}(a; \mu, 1)$ normal dağılımından çekilen tek bir $a$ eylemi ve $R(a)=0.4+2e^{-(a-2)^2/2}$ ödülü. Beklenen ödül $J = \mathbb{E}[R] = 0.92$, $\mu$ parametresine göre skor $a - \mu = a$ ve tam gradyan $\mathrm{d}J/\mathrm{d}\mu = 0.52$ olur. Tek örneklemli $R(a)\,a$ tahmini bu ortalamaya ve tahmin ettiği büyüklüğün iki buçuk katından fazla olan $1.34$ standart sapmasına sahiptir. Ortalama ödülü çıkarmak, yani $(R(a) - 0.92)\,a$ kullanmak standart sapmayı $0.69$ düzeyine indirir. En iyi sabit ise $b^* = \mathbb{E}[R(a)\,a^2] / \mathbb{E}[a^2] = 1.18$ olup ortalama ödülün üzerindedir; çünkü sıfırdan uzak eylemlerin hem skorları hem de bu problemde ödülleri büyüktür ve bu seçim temel çizgisiz varyansın yalnızca $1-\mathrm{corr}^2 = 0.23$ kadarını geride bırakır (:numref:`fig_rl_variance_reduction`).

<!--en:95b9a87d-->
![Skor fonksiyonu tahmin edicisini sakinleştirmenin iki yolu. (a) Çok adımlı bir epizotta bir eylemden önce toplanan ödüllerin onun skoruyla beklenen çarpımı sıfırdır; bu nedenle geriye yalnızca $\hat G_3$ kalan ödülü kalır. (b) :numref:`fig_rl_score_ascent` içindeki tek adımlı problemde ortalama ödülü çıkarmak tek örnekli tahminin standart sapmasını $1.34$ düzeyinden $0.69$ düzeyine indirir; her iki histogram da 1. ve 95. yüzdelik dilimlerinden kırpılmıştır. (c) Sabit bir $b$ temel çizgisinin fonksiyonu olarak varyans bir paraboldür ve $b = 0$ varyansının $0.23$ kadarının kaldığı $b^* = 1.18$ noktasında en küçüktür.](../img/mdl-rl-variance-reduction.svg)

<!--en:5d30aca9-->
### Avantaj ve Öğrenilmiş Temel Çizgi

<!--en:eb3c70c4-->
Gölde tek bir sabit her duruma uyamaz: hedefin bitişiğindeki bir hücre başlangıçtan çok daha yüksek bir beklenen kalan ödüle sahiptir. Duruma bağlı doğal temel çizgi, durumun değeridir. :numref:`sec_valueiter` uyarınca $V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a)$, politikanın kendi eylemlerinin değerleri üzerindeki ortalamasıdır. Bir eylemin *avantajı* bu ortalamadan ne kadar daha iyi olduğunu ölçer:

<!--en:eb12b62b-->
Az önce belirtilen bağıntı gereği bunun ortalaması sıfırdır. Pozitif bir avantaj, $s$ durumunda politikanın ortalamasını geçen bir eylemi işaretler. $\mathbb{E}[\hat{G}_t \mid s_t, a_t] = Q^{\pi_\theta}(s_t, a_t)$ olduğundan $\hat G_t - V^{\pi_\theta}(s_t)$ ağırlığı yapılan eylemin avantajının bir örneklemidir; dolayısıyla güncelleme durum ortalamasını geçen eylemleri yükseltir ve diğerlerini düşürür.

<!--en:1b488bcc-->
$V^{\pi_\theta}$ fonksiyonunu bilmiyoruz, ancak aynı yığınlardan tahmin edebiliriz. Bir $\hat{V}(s)$ tablosu tutun ve her yığından sonra ziyaret edilen her durumun elemanını orada gözlemlenen kalan ödüle doğru kaydırın:

<!--en:5d2afa11-->
burada $\eta_V$ bir adım büyüklüğüdür. Bu, temel çizgili REINFORCE yöntemidir :cite:`Williams.1992`. Tablo, tam epizotların kalan ödül değerleri olan Monte Carlo getirileri üzerinde regresyonla uydurulur. Bir adım sonrasında $\hat{V}$ tablosunun kendi tahminlerinden kurulan hedefler ise :numref:`chap_deep_rl` içindeki aktör-eleştirmen yöntemlerini verir; bu yöntemlerin avantaj tahmini hiç özyükleme (bootstrapping) yapmadığında $\hat{G}_t - \hat{V}(s_t)$ farkına indirgenir.

<!--en:381d306c-->
## Merkezleme, Ölçekleme ve Normalleştirme

<!--en:33986c4a-->
Uygulayıcılar çoğu zaman her yığının ağırlıklarını standartlaştırır veya bir gruptaki örnekleri birbiriyle karşılaştırır; ayrıca her gerçekleştirim toplanmış bir kaybın neye bölüneceğine karar vermek zorundadır. Her tercih ya tahmin edicinin kendisini ya da yalnızca ölçeğini değiştirir ve bu ikisini birbirine karıştırmak kolaydır. İkisini ayırt etmek, tam gradyanını bildiğimiz sabit bir politika gerektirir.

<!--en:4cbf63b6-->
`probe` politikasını tıpkı :numref:`sec_policygradient` içinde olduğu gibi `d2l.train_reinforce_tabular` ve on altı epizotluk aynı on altı güncellemeyle yeniden kuruyoruz. $J(\theta)=V^{\pi_\theta}(s_0)$ değeri, $P_\pi(s' \mid s) = \sum_a \pi_\theta(a \mid s)\, P(s' \mid s, a)$ ve $r_\pi(s) = \sum_a \pi_\theta(a \mid s)\, r(s, a)$ olmak üzere :numref:`sec_valueiter` içindeki $V = r_\pi + \gamma P_\pi V$ doğrusal sisteminin çözümünün ilk elemanıdır. `probe.probs` yoklama politikasından $\pi_\theta$ dağılımını okur ve `mdp.policy_value(pi_np)` bu sistemi NumPy içinde çözerek her durumda tam durum temel çizgisi olan $V^{\pi_\theta}$ değerini döndürür:

<!--en:5151054a-->
`exact_gradient`, aynı sistemin çerçeve dizileriyle yazılmış hali olan :numref:`sec_policygradient` içindeki `d2l.policy_objective` fonksiyonunun yoklama politikasının tercih tablosundaki türevini alır. Ödül tablosu `r` nesnesini bir argüman olarak aldığından daha sonra değiştirilmiş bir ödül için de görev yapar:

<!--en:568cf6bb-->
Mümkün olan en iyi $\gamma^5 \approx 0.77$ karşısında yazdırılan $J(\theta) = 0.313$, yoklama politikasının :numref:`sec_policygradient` içindeki değeridir. Tam gradyanı aşağıdaki her ölçüm için referans oluşturur.

<!--en:81cb41df-->
### Yığın Merkezleme ve Varyans Ölçekleme

<!--en:4971e47a-->
Yaygın bir türev her yığın içindeki kalan ödül değerlerini standartlaştırır. Mevcut yığındaki her $\hat{G}_t^i$ değerini toplayın, ortalamaları $\bar{R}$ ve standart sapmaları $\sigma$ değerini hesaplayın ve şu ifadeyi

<!--en:d9cb34ed-->
$\hat{G}_t^i$ yerine kullanın; burada $10^{-8}$ sabiti sıfıra bölmeyi önler. $\bar{R}$ değerini çıkarmak bir temel çizgidir: örneklerin bağıl ağırlıklarını değiştirir ve tahminin yönünü değiştirebilir. $\bar{R}$ aynı yığından geldiği için örneklenen eylemlere zayıf biçimde bağlıdır; bir sonraki alt bölüm yörünge başına ağırlıklar için, :exref:`ex_baselines-batch-centering` alıştırması ise burada kullanılan adım düzeyindeki ağırlıklar için ortaya çıkan yanlılığı hesaplar.

<!--en:cdc80d56-->
$\sigma + 10^{-8}$ değerine bölmek tüm yığın tahminini tek bir pozitif sayıyla çarpar; dolayısıyla bir yığın içinde temel çizgi olarak değil ödüllerin yayılımına uyum sağlayan bir adım büyüklüğü olarak davranır. Yığınlar genelinde bu çarpan rastgeledir ve yığınla ilintilidir; bu nedenle beklenen güncelleme de eğilir; :exref:`ex_baselines-sigma-objective` alıştırması istemler arasında değişen bir $\sigma$ değerinin ilişkili etkisini inceler. Gölde $0\leq\hat{G}_t\leq1$ olması $\sigma\leq1/2$ sonucunu doğurur; bu yüzden sabit bir adım büyüklüğünde normalleştirme merkezlemeden en az iki kat uzun adımlar atar; aşağıda bunu yaklaşık üç kat olarak ölçüyoruz. `standardize` fonksiyonu :eqref:`eq_pg_normalized` bağıntısını gerçekleştirir:

<!--en:4e24b8a9-->
### Birini Dışarıda Bırakma Temel Çizgisi

<!--en:2aab77ce-->
Yığın ortalaması, içinden çıkarıldığı örneği de kapsar. Birini dışarıda bırakma (leave-one-out) merkezlemesi her yörüngeye temel çizgi olarak *diğer* yörüngelerin ortalamasını vererek bu öz bağımlılığı ortadan kaldırır:

<!--en:6c517835-->
Yörüngeler bağımsız çekildiği için $b_i$ değeri $i$ yörüngesinden bağımsızdır ve koşullu sıfır ortalamalı özdeşlik hiçbir düzeltme gerektirmeden geçerli olur: tahmin edici her yığın boyutunda yansızdır. Ağırlıkları $\bar{R}$ ile merkezlemenin ölçeklenmiş ağırlıklarıdır:

<!--en:ae166cad-->
dolayısıyla yörünge başına ağırlıklarla yalın merkezleme, tahmin edicinin ortalamasını $(n-1)/n$ ile, yani $n = 2$ durumunda yarısıyla çarpar. Her iki ifadeyi de tek tek sayılabilecek kadar küçük bir problemde doğruluyoruz: sırayla ziyaret edilen iki durum, her birinde iki eylem ve bir tablodan gelen ödüller. `leave_one_out` tek bir yığının $R_i - b_i$ ağırlıklarını hesaplar:

<!--en:122a056d-->
Sonraki hücre dört olası yörüngeden tam `g` gradyanını ve iki elemanlı on altı sıralı yığının tamamı üzerinden her iki tahmin edicinin tam ortalamasını hesaplar:

<!--en:6f85c8c0-->
Her iki özdeşlik de makine hassasiyetinde sağlanır. :citet:`Kool.Hoof.Welling.2019`, girdi başına birkaç örnek kullanan REINFORCE için birini dışarıda bırakma temel çizgisini önermiştir ve yöntem RLOO adıyla dil modellerinin eğitim sonrası aşamasında kullanılır :cite:`Ahmadian.Cremer.Galle.ea.2024`: bir isteme $n$ yanıt örnekleyin ve her birini kendi ödülünden diğer $n-1$ yanıtın ortalama ödülünü çıkararak ağırlıklandırın.

<!--en:2adc7917-->
### Yığın Olarak Grup

<!--en:33ec5a6e-->
Gölde her epizot aynı hücrede başladığından tek bir yığın ortalaması hepsine hizmet eder. :numref:`sec_mdp` içindeki doğrulayıcı görevi ise farklıdır: dört aritmetik istemi, paylaşılan dokuz aday yanıt ve doğru yanıt için bir ödeyen bir doğrulayıcı vardır; referans politikası $0.062$ olasılıkla başarılı olur ve iki istemin hiçbir doğru adayı bulunmadığından hiçbir politika $0.5$ değerini aşamaz. Her istem kendi başarı oranına sahip ayrı bir başlangıç durumudur; bu nedenle temel çizgi istem başına olmalıdır. :numref:`sec_policygradient` içindeki `verifier_step`, her isteme $K$ yanıt örnekler ve her $y$ yanıtının $\mathbf{e}_y - \pi(\cdot \mid x)$ skorunu $K$ ödülün bir fonksiyonuyla ağırlıklandırır. Tek bir isteme verilen $K$ yanıt, yani *grup*, temel çizgiyi sağlar.

<!--en:248bd1dc-->
Sıfır ve bir ödülleriyle grup ortalamasına göre merkezleme basit bir biçim alır. $K$ yanıttan $k$ tanesi doğruysa grup ortalaması $k/K$ olur; böylece doğru bir yanıt $1 - k/K$, yanlış bir yanıt ise $-k/K$ ağırlığını alır. Temel çizgi olmadan yanlış bir yanıtın ağırlığı sıfırdı; şimdi ise aşağı itilir ve politika o istemde halihazırda ne kadar sık başarılı oluyorsa o kadar sert itilir. $\hat p = k/K$ olmak üzere grubun $\sqrt{\hat p(1 - \hat p)}$ standart sapmasına bölmek bu iki ağırlığı şuna dönüştürür:

<!--en:c8732a52-->
$K = 16$ ve iki doğru yanıt varken her doğru yanıt yaklaşık $+2.65$, her yanlış yanıt ise yaklaşık $-0.38$ alır: zor bir istemdeki nadir bir başarı büyük bir itki kazanır. Tüm yanıtların aynı puanı aldığı (tamamı yanlış veya tamamı doğru) bir grupta karşılaştırılacak hiçbir şey yoktur ve her yanıta sıfır ağırlık verilir; :numref:`sec_exploration` bunun ne sıklıkla yaşandığını saymıştı.

<!--en:ef73bc8a-->
Grubu içindeki $j$ yanıtının standartlaştırılmış ağırlığı şöyledir:

<!--en:146bad4f-->
burada $\bar{R}$ ve $\sigma$, grubun $K$ ödülünün ortalaması ve standart sapmasıdır. Bu, başlangıç durumu olarak istemin ve yığın olarak grubun alındığı :eqref:`eq_pg_normalized` bağıntısının yörünge başına biçimidir: adım başına bir kalan ödül değil, yanıt başına bir ödül standartlaştırılır. Bu ifade Grup Bağıl Politika Optimizasyonu (GRPO) :cite:`Shao.Wang.Zhu.ea.2024` ağırlığıdır ve `group_step`, ağırlıklandırma olarak `standardize` kullanan `verifier_step` fonksiyonudur:

<!--en:cfff1b19-->
Grup ortalaması yanıtın kendi ödülünü de içerdiğinden birini dışarıda bırakma hesabına göre beklenen grup merkezlemeli güncelleme, gradyanın $(K-1)/K$ katıdır. Bunu $\sigma$ ile bölme olmaksızın ikişerli gruplar için tam olarak kontrol ediyoruz. Hücre her yanıtın skorunu (`Sv`), her istemin başarısının tam gradyanını dokuz terimli $\sum_y \pi(y \mid x)\, r(x, y)\, (\mathbf{e}_y - \pi(\cdot \mid x))$ toplamı olarak (`gv`) ve tüm sıralı yanıt çiftleri üzerinden merkezlenmiş güncellemenin tam ortalamasını (`u`) hesaplar:

<!--en:f134a051-->
Bu yanlılık ne kadar önemlidir? $K=1$ değerinde çarpan sıfırdır: grup ortalaması yanıtın kendi ödülüne eşittir, her ağırlık sıfırdır ve gradyanı sıfır olmadığı halde politika hiç kıpırdamaz. $K \geq 2$ için çarpan yalnızca adımı küçültür. Tarama bütçeyi istem başına $6{,}400$ puanlanmış yanıt olarak sabitler; dolayısıyla daha küçük gruplar daha fazla adım atar ($K = 2$ değerinde $3{,}200$, $K = 32$ değerinde $200$):

<!--en:617dbd61-->
$K=1$ değerinde politika öngörüldüğü gibi $0.062$ referans puanında kalır ve denediğimiz on tohumun her birinde $K\geq2$ olan her seçim aynı bütçe içinde $0.5$ tavanına ulaşır. Grup, aksi halde öğrenilmiş bir değer tablosunun sağlayacağı istem başına karşılaştırmayı sağlar. İstem başına $\sigma$ ile bölmenin bu örneğin göstermediği bir etkisi daha vardır: güncellemenin hangi istemleri kayırdığını değiştirir (:exref:`ex_baselines-sigma-objective` alıştırması).

<!--en:b9ec0747-->
### Kayıp Böleni

<!--en:627987d4-->
:eqref:`eq_rtg` içindeki çift toplam epizotlar ve adımlar üzerinden ilerler ve bir gerçekleştirim bunu bir şeye bölmek zorundadır. $n$ epizot sayısına bölmek doğrudan o denklemi verir. Toplam adım sayısına bölmek her yığını ortalama epizot uzunluğunun tersiyle yeniden ölçekler; üstelik bu değer politika iyileştikçe değişir. Her epizodu kendi uzunluğuna bölmek epizotları yeniden ağırlıklandırır ve yönü değiştirebilir. Sabit bir sayıya bölmek ise yalnızca ölçeği değiştirir. Farklı uzunluklardaki dört epizottan oluşan tek bir yığın üzerinde dördünü de hesaplıyoruz; `agg`, her biri kendi kalan ödülü çarpı adım başına bir `scale` çarpanıyla ağırlıklandırılmış olarak :numref:`sec_policygradient` içindeki `d2l.tabular_score` aracılığıyla `pi` politikası altında `b` yığınının skorlarını toplar:

<!--en:fe4b6958-->
Dört gradyandan üçü birbirine paraleldir ve büyüklükleri bir büyüklük mertebesi ayrılır; uzunluk başına bölünen sürüm ise diğerlerinden sapar. :numref:`sec_imitation` içindeki `policy_step` üçüncü tercihi izleyerek toplam adım sayısına böler; bu yüzden aşağıdaki eğitim döngüsü ilk tercihi geri kazanmak üzere ağırlıklarını yeniden ölçekler. Dil modeli eğitimi de epizot olarak yanıtlar ve adım olarak belirteçlerle aynı tercihle karşılaşır: GRPO her yanıtı kendi uzunluğuna böler, DAPO toplam belirteç sayısına böler :cite:`Yu.Zhang.Zhu.ea.2025` ve Dr. GRPO her yığını aynı çarpanla yeniden ölçekleyen tek seçenek olan bir sabite böler :cite:`Liu.Chen.Li.ea.2025`.

<!--en:9a39e3c4-->
## Beş Tahmin Edicinin Karşılaştırması

<!--en:c9bad0fa-->
Artık $t$ adımındaki skor için beş farklı ağırlıklandırmamız var. Bunlardan hangileri varyansı azaltır ve ne kadar azaltır? Bu soruyu önce tam gradyanın bilindiği sabit bir politikada, ardından eğitim sırasında yanıtlıyoruz.

<!--en:192ed29b-->
### Dondurulmuş Bir Politikada Tahmin Ediciler

<!--en:c4f6a8b2-->
Beş ağırlıklandırma şunlardır:

<!--en:001b7aaf-->
1. **Yörünge getirisi** $R(\tau)$: bu bölümün başında gösterilen yansız REINFORCE tahmin edicisi.

<!--en:9e6eb192-->
2. **Kalan ödül** $\hat{G}_t$: :eqref:`eq_rtg` içinde olduğu gibi $\gamma^t$ çarpanı düşürülmüş biçimiyle.

<!--en:08296160-->
3. **Merkezlenmiş** kalan ödül $\hat{G}_t - \bar{R}$: burada $\bar{R}$, yığının adımları üzerindeki ortalamadır.

<!--en:f8ae4c0d-->
4. **Normalleştirilmiş** kalan ödül: :eqref:`eq_pg_normalized`.

<!--en:f77174ec-->
5. **Değer temel çizgisi** $\hat{G}_t - V(s_t)$: sabit politikada burada hesaplamaya gücümüzün yettiği doğrusal çözümden gelen tam $V^{\pi_\theta}$; eğitimde ise :eqref:`eq_value_baseline` içindeki öğrenilmiş $\hat{V}$ tablosu.

<!--en:fd2fd487-->
Altıncı bir satır olan **nedensel** tahmin edici ise $t$ adımındaki skoru nedensellik argümanının yansız tahmin edicisi olan $\gamma^t \hat{G}_t$ ile ağırlıklandırır; bu satır geçmiş ödülleri düşürmeyi $\gamma^t$ çarpanını düşürmekten ayırır.

<!--en:e2aef09a-->
Yoklama politikasını sabit tutarak dört epizotluk $2{,}000$ yığın çekiyor ve her birinde tüm tahmin edicileri hesaplıyoruz. `estimate`, :eqref:`eq_rtg` içinde olduğu gibi bir yığının ağırlıklı skorlarını `d2l.tabular_score` ile toplar ve epizot sayısına böler; `discounted`, $t$ indisini epizodun başlangıcından sayarak her kalan ödülü $\gamma^t$ ile çarpar; `weightings` ise her adı yığının, kalan ödülünün ve değer tablosunun bir fonksiyonuna eşler (`per_step` her epizodun getirisini adımları boyunca tekrarlar). `stats` yazdırılan üç sütunu hesaplar. `|mean|/|grad J|` ve `cos` tahmin edici ortalamasının ölçeğini ve yönünü verir: çekilişlerin ortalamasının $\nabla_\theta J$ vektörüne göre bağıl uzunluğu ve aralarındaki kosinüs. `noise` sütunu ise bağıl varyanstır; yani çekilişlerin kovaryans matrisinin izinin kendi ortalamalarının karesel uzunluğuna bölümüdür. Normalleştirilmiş ağırlıklar $\sigma$ ile bölünmüş merkezlenmiş ağırlıklar olduğundan ve yeniden ölçeklenmiş bir tahmin edici ölçeğinden ötürü cezalandırılmaması gerektiğinden bu değer her tahmin edicinin kendi ortalamasına göre ölçülür.

<!--en:0b15246c-->
Gölde yalnızca hedefte olmak üzere tek bir ödül bulunduğundan düşürülecek geçmiş ödül yoktur. Nedenselliği iş başında görmek için hücre, canlı bir hücreden yapılan her hamleye $0.1$ tutarında bir bedel koyarak ölçümü tekrarlar. Kaydedilen her adım böyle bir hamle olduğundan bir yığındaki her ödülden $0.1$ çıkarmak yeni ödül altında aynı epizotları verir; `costly`, aynı çekirdeğe ve bedelli ödüle sahip olup tam gradyanı ve $V^\pi$ değerini sağlayan MDP'dir:

<!--en:bfb65ef8-->
Gölde getiri satırı ile nedensel satır çekiliş çekiliş uyuşur: başarılı bir epizodun sonunda tek bir ödül varken her adımda $\gamma^t \hat{G}_t = \gamma^{T-1}$ doğrudan getirinin kendisidir. Kalan ödül bunlardan yalnızca düşürülen $\gamma^t$ çarpanı kadar ayrılır; ortalaması yaklaşık $1.4$ kat daha uzundur ve kosinüsü çok az daha düşüktür. $2{,}000$ çekiliş üzerinden ortalanan yansız bir tahmin edicinin kosinüsü $0.997$ yakınındadır; dolayısıyla o sütun esas olarak bu eğilmeyi gösterir. Gürültü sütunu, çekilişler başka tohumlarla tekrarlandığında da korunan sıralamayı verir: değer temel çizgisi en sessiz olanıdır, ardından birbirleriyle uyuşan merkezlenmiş ve normalleştirilmiş tahmin ediciler gelir, getiri ile kalan ödül ise en gürültülü olanlardır. Merkezleme kalan ödül gürültüsünün yaklaşık %40'ını, değer temel çizgisi ise yaklaşık yarısını giderir. Merkezleme ayrıca ortalamayı kalan ödül ortalamasının yaklaşık 0.8 katına, yani yörünge başına merkezlemenin $(n-1)/n = 3/4$ çarpanının yakınına kısaltır. $\sigma$ ile bölmek ise bir adım büyüklüğünün yapması gerektiği gibi ortalamayı yaklaşık üç kat uzatır ve gürültüyü merkezlemenin bıraktığı yerde tutar.

<!--en:9ce86b21-->
Hamle başına bedel eklendiğinde geçmiş ödülleri düşürmek burada getirinin gürültüsünü yaklaşık üç kat azaltır. Ancak her zaman böyle olması gerekmez. Düşürülen terimlerin ortalaması sıfırdır ama geri kalanla ilintilidirler ve $\textrm{Var}(X+Y) = \textrm{Var}(X) + \textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y)$ toplamı $\textrm{Var}(X)$ değerinden daha küçük olabilir: hamle başına $0.01$ bedelde bunları düşürmek gürültüyü yaklaşık altıda bir oranında artırır (:exref:`ex_baselines-reward-to-go-taken-apart` alıştırması). Diğer satırların sıralaması da bu politikaya özgüdür; tekdüze politikada merkezleme yardımcı olmaz (:exref:`ex_baselines-variance-ordering` alıştırması).

<!--en:6359d511-->
### Eğitimde Adım Büyüklüğü ve Varyans

<!--en:be00a4c2-->
Eğitim pek çok adımı üst üste bindirir ve işin içine adım büyüklüğü girer. Aşağıdaki kollar aynı tohumları kullanır ve yalnızca `policy_step` fonksiyonuna geçilen ağırlık bakımından ayrılır. Adam her koordinatı yeniden ölçekleyip incelenen ölçek farklarını kısmen geri alacağından tüm kollar $\eta$ adım büyüklüğüne sahip yalın SGD ile güncellenir. Yalnızca değer temel çizgisi kolu kullansa da her çalıştırma $\hat{V}$ tablosunu :eqref:`eq_value_baseline` ile günceller. `entropy`, nat cinsinden $-\sum_a \pi(a \mid s) \log \pi(a \mid s)$ entropisini bir yığının durumları üzerinden ortalar; böylece her durum etmenin onu ziyaret ettiği sıklıkta sayılır:

<!--en:91564d7a-->
`train`, `weightings` seçeneklerinden biri ve bir `eta` adım büyüklüğüyle çalışan yalın SGD tabanlı REINFORCE döngüsüdür. Diğer argümanları ortam ve bölümün başında sabitlenen ayarlardır. `policy_step` bir yığının $N$ adımı üzerinden ortalama alırken dondurulmuş tablo $n$ epizodu üzerinden ortalama almıştı; her ağırlığı $N/n$ ile çarpmak ilk ortalamayı ikinciye dönüştürür, böylece her kol tablonun ölçtüğü tahmin ediciyi çalıştırır. Bu çarpan olmasaydı etkin adım epizotlar kısaldıkça büyüyen $\eta\, n/N$ olurdu. MDP `exact` olarak verildiğinde `train`, öğrenilmiş tabloyu dondurulmuş politikada olduğu gibi her güncellemeden önce sıfırdan çözülen ve güncellenmek üzere olan politikanın tam $V^{\pi_\theta}$ değeriyle değiştirir; bu kola *tam temel çizgi* diyoruz. Her güncelleme yığının başarı oranını, parametre adımının uzunluğunu ve yığın boyunca entropiyi kaydeder.

<!--en:a86b3202-->
`table` tercih tablosunu politikadan kopyalar, `d2l.plain_sgd` (:numref:`sec_utils`) politikanın Adam optimize edicisini yalın SGD ile değiştirir ve `d2l.run_seeds` (:numref:`sec_utils`) her tohum için bir kez `train` çağrısı yapıp sonuçları üst üste dizer:

<!--en:de5ef1c3-->
`train` tüm tohumları tek seferde çalıştırır. Her tohum kendi rastgele sayı üretecini, ortamını ve değer tablosunu tutar; ortam Python'da her seferinde bir durum ilerlediği için açılımlar tohumlar üzerinde döngü kurar. Güncelleme ise tek bir JAX hesaplamasıdır: `sgd_step`, tek bir tercih tablosu üzerinde yalın SGD ile çalışan `policy_step` fonksiyonudur ve `jax.vmap` bunu baştaki tohumlar ekseni boyunca eşleyerek derlenmiş tek bir çağrıyla tüm tabloları günceller. Her tohum tek başına çalışırken çekeceği rastgele sayıların aynısını çeker:

<!--en:e3b70bbe-->
Bu yardımcılar hazır olduğunda `train`, `num_updates` yığın boyunca yalın SGD tabanlı REINFORCE döngüsünü çalıştırır; `weighting(batch, G, V)` çağrısından gelen adım başına her ağırlığı `len(batch) / batch_episodes` ile ölçekler, `V` değer tablosunu :eqref:`eq_value_baseline` üzerinden günceller (`exact` verildiğinde ise $V^\pi$ değerini tam olarak çözer) ve ortalama getiriyi, parametre adımı normunu ve politika entropisini kaydeder:

<!--en:e477fe1e-->
Ağırlıklandırmalar farklı ölçeklere sahip olduğundan paylaşılan bir $\eta$ onlara farklı uzunluklarda adımlar verir ve adım uzunluğu tek başına bir çalıştırmanın ne kadar hızlı öğrendiğini değiştirir. Ortalama adım uzunluğunu eşitlemek bu etkiyi ortadan kaldırmaz. Bir adımın uzunluğu kendi gürültüsünü de içerir ve temel çizgili bir kolun adımları politikası başarılı olmaya başladığında küçülürken temel çizgisiz bir kol zaten seçtiği eylemleri yukarı itmeyi sürdürür; dolayısıyla ortalamada eşitlenen kollar öğrenme sırasında yine farklı uzunluklarda adımlar atar. Temiz sınama bunun yerine beklenen güncellemeyi sabit tutar. Tam $V^{\pi_\theta}$ yığın çekilmeden önce sabittir; yalnızca daha önceki yığınlar üzerinde uydurulmuş olan öğrenilmiş $\hat{V}$ için de aynı şey geçerlidir. Koşullu özdeşlik uyarınca kalan ödül, değer temel çizgisi ve tam temel çizgi bu nedenle her $\theta$ noktasında aynı beklenen güncellemeye sahiptir ve tek bir $\eta$ değerinde yalnızca gürültüleri bakımından ayrılırlar. Altı kolun tamamını $\eta = 2$ değerinde (`shared`), bu üç kolu ise yeniden `num_seeds_large` tohum üzerinde $\eta = 16$ değerinde (`large`) çalıştırıyoruz. `setup` her çalıştırmanın paylaştığı ayarları toplar ve her kolun çalıştırmaları (tohum, güncelleme, 3) şekilli bir dizide üst üste dizilir:

<!--en:c789bd0c-->
$\eta = 16$ değerinde ortak ortalamaya sahip üç kolun on güncellemelik bir pencere üzerinde yumuşatılmış başarı oranı (her bant tohumların ortancası etrafındaki çeyrekler açıklığını kapsar):

<!--en:165ba123-->
`to90`, son on güncellemedeki başarı oranının %90 düzeyine ulaştığı ilk güncellemeyi bulur; tolerans onda dokuz yuvarlamasını soğurur. Hücre her iki adım büyüklüğü için de en hızlı ve en yavaş tohumla birlikte tohumlar üzerindeki ortancayı, 150 güncelleme içinde %90 düzeyine hiç ulaşamayan çalıştırma sayısını ve bir çalıştırma %90 düzeyine ulaşmadan önceki güncellemeler üzerinden ortalama adım uzunluğunu yazdırır:

<!--en:06a92d0c-->
Paylaşılan adım büyüklüğünde sıralama bir adım büyüklüğü etkisidir. Normalleştirme 50 ila 70 yerine yaklaşık 30 güncellemeyle en az güncellemeyi gerektirir; ancak %90 düzeyine ulaşmadan önce adımları merkezlemenin yaklaşık üç katı ve kalan ödülün bir buçuk katından fazladır. Merkezleme, adımı küçülttüğü için yalın getiriyle yaklaşık aynı hızdadır ve merkezlediği ağırlık olan kalan ödülden daha yavaştır. Ortak ortalamalı üç kol bu adım büyüklüğünde birbirinden ayırt edilemez: her biri yaklaşık 50 güncellemeye ihtiyaç duyar.

<!--en:3c7d0e5d-->
$\eta = 16$ değerinde ise birbirlerinden ayrılırlar. Üçü de $\eta = 2$ durumuna göre daha hızlı öğrenir ama en büyük kazancı tam temel çizgi sağlar: ortancası 50'den yaklaşık 20 güncellemeye düşerken kalan ödülün ortancası 51'den yaklaşık 35'e iner. Daha büyük fark başarısızlıklardadır. Tam temel çizgi çalıştırmalarının hiçbirinde görülmezken yaklaşık her yedi kalan ödül çalıştırmasından biri %90 düzeyine hiç ulaşamaz. Bu tür çalıştırmaların neredeyse tamamı kilitlenir: gürültülü yönler boyunca atılan uzun adımlar politikayı süre sınırına kadar dönüp duran veya delikte biten bir yol üzerinde neredeyse belirlenimci hale getirir, sonraki her epizot sıfır döndürür, her ağırlık sıfır olur ve politika bir daha hiç kıpırdayamaz. Öğrenilmiş tablo ikisinin arasına düşer (26 güncellemelik ortanca ve yirmi çalıştırmadan biri %90 düzeyine hiç ulaşamaz); çünkü bu adım büyüklüğünde politika $\hat{V}$ tablosunun izleyebileceğinden daha hızlı değişir. Adım sütunu bu kazancın daha uzun bir adımdan kaynaklanmadığını gösterir: %90 düzeyine ulaşmadan önce tam temel çizgi güncelleme başına kalan ödülden en fazla yaklaşık altıda bir daha uzağa gider. Daha düşük varyans küçük bir adımı daha iyi yapmaz, çünkü çok sayıda küçük adım gürültüyü zaten ortalayarak eritir; daha düşük varyans daha uzun bir adımı kullanılabilir kılar (:exref:`ex_baselines-step-size-confound-quantified` alıştırması).

<!--en:01cfce7b-->
$\eta = 2$ değerinde her kolun en yavaş tohumu en hızlısının iki ila altı katı güncellemeye ihtiyaç duyar ve $\eta = 16$ değerinde tam temel çizgi dışındaki çalıştırmalar daha da geniş yayılır. Bu nedenle yirmi tohum birbirine yakın duran ortancaların sırasını değiştirebilir. Kol başına 200 tohumlu ayrı bir deneyde rastgele yirmi tohum çekildiğinde, $\eta = 2$ değerinde kalan ödül ile tam temel çizginin ortancaları yaklaşık yedide bir olasılıkla altı güncellemeden fazla ayrılırken, $\eta = 16$ değerinde tam temel çizgi 50 çekilişin yaklaşık 49'unda daha düşük ortancaya sahiptir; ancak yön değiştiren tek bir kalan ödül tohumu bile yirmi tohumun ortancasını on beş güncellemeden fazla oynatabilir. Bu nedenle $\eta = 16$ kolları 100 tohum çalıştırır. Ortancaları ve aralıkları raporluyor ve bir iddiaya güvenmeden önce onu daha fazla tohum üzerinde sınıyoruz :cite:`Henderson.Islam.Bachman.ea.2018,Agarwal.Schwarzer.Castro.ea.2021`.

<!--en:0c01badf-->
Etmenin ziyaret ettiği durumlar boyunca politika ne kadar belirlenimci hale gelir?

<!--en:9674362e-->
$\eta = 16$ değerinde her iki kolun ortancası ilk 20 ila 40 güncelleme içinde yığın boyunca tekdüze politikanın $\ln 4 \approx 1.39$ nat düzeyinden $0.1$ natın altına düşer ve kalan ödül kolunda bu düşüş çoğunlukla daha erken gerçekleşir. Kilitlenen bir çalıştırma da başarılı bir çalıştırma kadar belirlenimcidir ve tekrarladığı yol üzerinde sıfır nata yakındır. On altı durumun tamamı üzerinden alınan bir ortalama ise $0.4$ natın üzerinde kalırdı; çünkü dört delikte ve hedefte hiçbir zaman eylem seçilmez ve bunlar $\ln 4$ değerini korur.

<!--en:724f49a6-->
Artık hangi ağırlıkların kullanılabileceğini, her birinin ne kadar varyans giderdiğini ve daha iyi bir tahmin ediciyi daha uzun bir adımdan nasıl ayırt edeceğimizi söyleyebiliriz. Buradaki her tahmin edici on altı tercih satırından ve $\hat{V}$ içindeki on altı elemandan oluşan bir tabloyu indisledi. Ray üzerindeki bir araba ise dört gerçel sayıyla betimlenir ve aynı durumu hiçbir zaman iki kez ziyaret etmez; :numref:`sec_deeprl` her iki tabloyu da ağlarla değiştirir.

<!--en:30ac03ff-->
## Özet

<!--en:ca4c1c48-->
Bir politikanın kendi eyleminin skorunun ortalaması sıfırdır; eylemden önce sabitlenen herhangi bir büyüklükle çarpımının ortalaması da sıfırdır. Bu özellik, beklenen gradyanı değiştirmeden önceki ödülleri düşürmemize ve bir temel çizgi çıkarmamıza olanak tanır. Temel çizgi bir kontrol değişkenidir; ağırlığı örneklenen bir avantaja dönüştüren $V^\pi$ durum değeri, ölçtüğümüz politikada gürültünün yaklaşık yarısını giderdi. Her yörüngenin getirisini yığın veya grup ortalamasına göre merkezlemek beklenen gradyanı $(n-1)/n$ ile çarpar ve birini dışarıda bırakma yöntemi bunu ortadan kaldırır; adım adım merkezleme ise onu farklı bir çarpanla küçültür. Yayılıma bölmek adım büyüklüğünü değiştirir ve ikili ödüllerde GRPO'nun grupla normalleştirilmiş ağırlığı başarısızlıkları aşağı iter; bir elemanlı bir grup ise öğrenemez. Paylaşılan bir adım büyüklüğü en uzun adımları atan ağırlıklandırmayı kayırır. Tek bir adım büyüklüğünde ve aynı ortalamayla karşılaştırıldığında tam değer temel çizgisi ile kalan ödül küçük bir adımda eşit hızda öğrenirken, büyük bir adımda temel çizgi daha hızlı öğrenir ve kilitlenmez.

<!--en:2294243a-->
## Alıştırmalar

<!--en:112c73aa-->
1. **Kabul edilebilir temel çizgiler.** Koşullu sıfır ortalamalı özdeşlik, etmen $s_t$ durumunda durduğu anda zaten belirlenmiş olan her büyüklüğün $\hat{G}_t$ değerinden çıkarılmasına izin verir. Aşağıdaki adayların her biri için :eqref:`eq_pg_baseline` içinde onu çıkarmanın beklenen gradyanı değiştirmeden bırakıp bırakmadığına karar verin ve yanıtınızı bu koşulla gerekçelendirin:
    1. $t$ zaman indisi;
    1. $t$ adımından önce toplanan ödüllerin $r_0 + \cdots + r_{t-1}$ toplamı;
    1. epizotta kalan adım sayısı $T - t$;
    1. bir sonraki durum $s_{t+1}$ değerinin bir fonksiyonu;
    1. bir eylem-değer tahmini $\hat{Q}(s_t, a_t)$.

   Son aday için $\hat{Q} = Q^{\pi_\theta}$ alarak çıkarma işleminden sonra $t$ adımının beklenen katkısını hesaplayın. Sonuç eyleme bağlı temel çizgiler hakkında ne söylüyor?
   :exlabel:`ex_baselines-admissible`

<!--en:c1989873-->
1. **En iyi sabit temel çizgi.** Bir $s$ durumunu sabitleyin, örneklenen eylemin skoru için $\boldsymbol{\psi} = \nabla_\theta \log \pi_\theta(a \mid s)$ yazın ve sabit bir $b$ ile tek adımlı $(\hat{G} - b)\, \boldsymbol{\psi}$ tahmin edicisini ele alın. Ortalaması $b$'ye bağlı olmadığından gürültüsünü kovaryansının iziyle ölçüyoruz:

   $$\mathbb{E}\big[\|(\hat{G} - b)\, \boldsymbol{\psi}\|^2\big] - \big\|\mathbb{E}[\hat{G}\, \boldsymbol{\psi}]\big\|^2.$$

    1. İzi $b$ üzerinden en aza indirin ve en aza indiren değerin

       $$b^* = \frac{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\, \hat{G}\big]}{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]}.$$

       olduğunu gösterin. Başka herhangi bir $b$ seçiminin ize tam olarak $\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]\, (b - b^*)^2$ eklediğini ve çarpımların yerine iç çarpımlar koyulduğunda $X = \hat{G}\, \boldsymbol{\psi}$ ile $Y = \boldsymbol{\psi}$ için $b^*$ değerinin :eqref:`eq_control_variate` içindeki $c^*$ katsayısı olduğunu gösterin.
    1. :numref:`fig_rl_variance_reduction` içindeki tek adımlı problemde eylem $\mu = 0$ noktasında $a \sim \mathcal{N}(\mu, 1)$ olduğundan $\mu$ parametresine göre skor $a$ olur. $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ için $b^*$ değerini hesaplayın ve $b^* = 1.18$ değerini doğrulayın. Standart normal yoğunluğun $e^{-(a-2)^2/2}$ ile çarpımı başka bir normal yoğunlukla orantılıdır. $b^*$ değeri neden $\mathbb{E}[R] = 0.92$ değerini aşar?
   :exlabel:`ex_baselines-optimal-constant-baseline`

<!--en:3da7fceb-->
1. [code] **Yığın merkezlemesinin yanlılığı.** ● :numref:`subsec_leave_one_out`, yörünge başına yığın merkezlemesinin beklenen gradyanı küçülttüğü $(n-1)/n$ çarpanını $R_i - b_i = \frac{n}{n-1}(R_i - \bar{R})$ birini dışarıda bırakma özdeşliğinden elde eder. Bu argüman yalnızca yörünge başına ağırlıklar için geçerlidir.
    1. Birini dışarıda bırakma temel çizgisini kullanmadan çarpanı doğrudan türetin. Merkezlenmiş tahmini $\mathbf{S}_i$, $i$ yörüngesinin toplanmış skoru ve $\bar{R}$ yığının ortalama getirisi olmak üzere $\frac{1}{n}\sum_{i=1}^n \big(R(\tau_i) - \bar{R}\big)\, \mathbf{S}_i$ biçiminde yazın; $\mathbb{E}[\bar{R}\, \mathbf{S}_i]$ ifadesini $n$ terimine açın ve yörüngelerin bağımsızlığını kullanın. Terimlerden hangilerinin beklentisi sıfırdan farklıdır?
    1. `train` içindeki merkezlenmiş kol bunun yerine yığındaki tüm kalan ödül değerlerinin ortalamasını adım adım çıkarır. Tam sayımı bu ağırlıklandırmaya genişletin. Tam sayım iskonto kullanmadığından iki durumlu problemin her yörüngesinde $\hat{G}_0 = r_0 + r_1$ ve $\hat{G}_1 = r_1$ olur ve `S[i]` dizisinin $s$ satırı $s$ durumunda atılan adımın skorudur. $n \in \{2, 4, 8\}$ için beklenen tahmini hesaplayın ve normların oranı ile kosinüs üzerinden `g` ile karşılaştırın.
    1. Karşılaştırmayı açıklayın. İki adımın her biri için yığın ortalaması içindeki hangi kalan ödül değerleri o adımın skoruyla sıfırdan farklı beklenen çarpıma sahiptir?
   :exlabel:`ex_baselines-batch-centering`

<!--en:9f9c3ceb-->
1. **$\sigma$-normalleştirmeli amaç fonksiyonu.** ● GRPO her grubun merkezlenmiş ödüllerini $\sigma$ standart sapmasına böler; :citet:`Liu.Chen.Li.ea.2025` bu tercihi analiz eder. Mevcut politikanın $p_x$ olasılıkla başarılı olduğu, doğru yanıt için $r = 1$ ve aksi durumda $r = 0$ ikili ödülüne sahip bir $x$ istemini ele alın. Grubu $\bar{R}$ ve $\sigma$ büyüklüklerinin kendi anakütle değerleri olan $p_x$ ve $\sqrt{p_x (1 - p_x)}$ değerlerine eşit olacağı kadar büyük alın.
    1. $p_x = 0.5$ ve $p_x = 0.9$ için $\sigma$ değerini hesaplayın. Bölme işlemi ikinci istemin güncellemesini birinciye göre hangi çarpanla büyütür?
    1. Örneklenen yanıtı $y$ göstersin. Şunu gösterin:

       $$\mathbb{E}\big[(r - p_x)\, \nabla_\theta \log \pi_\theta(y \mid x)\big] = \nabla_\theta\, p_x.$$

       Buradan $\sigma$-normalleştirmeli güncellemenin $h'(p) = 1/\sqrt{p(1-p)}$ özelliğine sahip bir $h$ fonksiyonu için $\sum_x h(p_x)$ toplamında gradyan çıkışı yaptığını çıkarın ve $h$ fonksiyonunu bulun.
    1. $h$ fonksiyonunu normalleştirilmemiş güncellemenin $\sum_x p_x$ amacıyla karşılaştırın. Buna göre hangi istemler ağırlık kazanır? Bir eğitim kümesindeki istemlerin çoğu ya neredeyse her zaman ya da neredeyse hiçbir zaman çözülemiyorsa bir uygulayıcının istediği ağırlıklandırma bu mudur?
    1. $K$ yanıttan oluşan sonlu bir grupta $K$ ödülün tamamı aynı olduğunda istem hiçbir gradyan katkısı sağlamaz. $p_x = 0.9$ ve $K = 8$ için bu olayın olasılığını hesaplayın ve küçük $\sigma$ değerine sahip istemlerin büyütülmesini nasıl sınırladığını açıklayın.
   :exlabel:`ex_baselines-sigma-objective`

<!--en:078414eb-->
1. [code] **Politikalar genelinde varyans sıralaması.** ● :numref:`subsec_five_estimators` içindeki dondurulmuş politika karşılaştırması tek bir politikayı, yani on altı güncellemeden sonraki $J(\theta) = 0.313$ değerli `probe` politikasını inceler. Bunu $k \in \{0, 8, 32, 64\}$ yoklama güncellemesinden sonra ulaşılan politikalarda tekrarlayın: `probe` politikasını eğiten döngünün yineleme sayısını değiştirin ve $2{,}000$ yığını çekmeden önce `theta_probe`, `pi_np`, `g_exact` ve `V_pi` büyüklüklerini yeniden hesaplayın.
    1. Beş tahmin edicinin gürültüsünü $k$ değerine karşı tablolaştırın. On altı güncellemede bulunan sıralama her politikada korunuyor mu? Hangi politikada merkezleme yardımcı olmayı bırakır ve neden?
    1. $J(\theta)$ en büyük değeri olan $\gamma^5 \approx 0.77$ düzeyine yaklaşırken temel çizgisiz iki tahmin edici nasıl davranır ve neden?
    1. $k = 0$ değerinde yığınların kaçının hiç başarı içermediğini sayın ve böyle bir yığının beş tahmin edicinin her birine ne katkı verdiğini açıklayın.
   :exlabel:`ex_baselines-variance-ordering`

<!--en:c3fb6458-->
1. [code] **Adım büyüklüğü karıştırıcısı.** ● Paylaşılan adım büyüklüğünde `train` içindeki normalleştirilmiş kol en az güncellemede %90 başarıya ulaştı ama aynı zamanda en uzun adımları attı. $\sigma > 0$ olan bir yığında :eqref:`eq_pg_normalized` normalleştirilmiş ağırlıkları, $\eta / (\sigma + 10^{-8})$ adım büyüklüğündeki merkezlenmiş ağırlıkların SGD güncellemesini üretir.
    1. Normalleştirilmiş kolda yığın başına $\sigma$ değerini kaydedin ve hiç başarı içermeyen yığınları atlayarak tohumlar üzerinden $1/(\sigma + 10^{-8})$ ortancasını güncelleme indisine karşı çizin. Adım büyüklüğünün bu çarpanı politika iyileştikçe nasıl değişir? Normalleştirilmiş kolu $\eta$ değerinin $1/(\sigma + 10^{-8})$ çalıştırma ortalamasına bölümünde çalıştırarak iki kolu eşitleme girişimi açısından bu ne anlama gelir?
    1. Kalan ödül, değer temel çizgisi ve tam temel çizgi karşılaştırmasını $\eta \in \{4, 8, 32\}$ değerlerinde tekrarlayın ve her kol için %90 düzeyine kadar ortanca güncelleme sayısını ve oraya hiç ulaşamayan çalıştırmaların oranını $\eta$ değerine karşı çizin. Her kol için en iyi adım büyüklüğü hangisidir? Tahmin edicinin gürültüsü düştükçe en iyi adım büyüklüğünün neden büyüdüğünü açıklayın.
    1. Bunun yerine adım uzunluklarını eşitlemek daha gürültülü bir kola daha küçük bir $\eta$ verir. `shared` içindeki beş kolun her biri için ilk 40 güncellemedeki ortalama adım uzunluğunun yaklaşık $0.6$ olduğu bir adım büyüklüğü seçin ve her çalıştırma %90 düzeyine ulaşmadan önce ve ulaştıktan sonra ortalama adım uzunluğunu ayrı ayrı kaydedin. Öğrenme sırasında hangi kollar daha uzun adımlar atar ve eşitlenmiş ortalama adım uzunluklarında yapılan bir karşılaştırma neden varyansı hâlâ adım büyüklüğüyle karıştırır?
   :exlabel:`ex_baselines-step-size-confound-quantified`

<!--en:6bc444ef-->
1. [code] **En iyi durum temel çizgisi.** ●● :exref:`ex_baselines-optimal-constant-baseline` alıştırması tek bir durumda varyans açısından en iyi sabit temel çizgiyi türetti. Durum durum uygulandığında tek bir adımın teriminin varyansını en aza indiren :citet:`Greensmith.Bartlett.Baxter.2004` en iyi temel çizgi fonksiyonunu verir. Bu problem bunu tablo tabanlı softmax politikası için çözer ve epizodik `estimate` tahmini için de ne zaman en iyi olduğunu sorar.
    1. Softmax skorundan şunu gösterin:

       $$\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2 = 1 - 2\pi_\theta(a \mid s) + \sum_{a'} \pi_\theta(a' \mid s)^2.$$

       En iyi $b^*(s)$ temel çizgisini $\pi_\theta(\cdot \mid s)$ ve $Q^{\pi_\theta}(s, \cdot)$ cinsinden yazmak için $\mathbb{E}[\hat{G}_t \mid s_t = s, a_t = a] = Q^{\pi_\theta}(s, a)$ eşitliğini kullanın.
    1. Tek bir epizodun tahmini tüm adımlarının ağırlıklı skorlarını toplar. Tablo parametreleştirmesinde farklı durumlardaki iki adımın skorlarının birbirine dik olduğunu, böylece tahminin karesel normunun adım başına bir terime artı aynı duruma yapılan ziyaretler arasındaki çapraz terimlere ayrıldığını gösterin. Epizotlar üzerindeki hangi koşul altında $b^*(s)$, `estimate` kovaryansının izini tam olarak en aza indirir? FrozenLake bu koşulu sağlar mı?
    1. $Q^{\pi_\theta}$ değerini `mdp.backup(V_pi)` ile alarak `probe` noktasında $b^*(s)$ değerini hesaplayın ve `G - b_star[b.obs]` ağırlıklandırmasını :numref:`subsec_five_estimators` içindeki `weightings` sözlüğüne `lambda b, G, V: G - b_star[b.obs]` olarak ekleyin. Gürültüsünü `probe` noktasında ve 64 yoklama güncellemesinden sonraki politikada tam temel çizginin gürültüsüyle karşılaştırın.
    1. Hangi durumlarda $b^*(s)$ değeri $V^{\pi_\theta}(s)$ değerinden en çok ayrılır? Neredeyse belirlenimci bir durumun $b^*(s)$ değerini neden nadiren seçilen eylemlerinin eylem değerlerine doğru çektiğini $\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2$ ağırlıklarıyla açıklayın ve iki temel çizgi arasındaki farkı :exref:`ex_baselines-optimal-constant-baseline`a probleminde bulunan fazladan varyansla ilişkilendirin.
   :exlabel:`ex_baselines-optimal-state-baseline`

<!--en:ad2110f7-->
1. [code] **Parçalarına ayrılmış kalan ödül.** ● :eqref:`eq_rtg` kalan ödül ağırlığı yörünge getirisinde iki değişiklik yapar: koşullu özdeşliğin izin verdiği biçimde her eylemden önce toplanan ödülleri düşürür ve özdeşliğin izin vermediği biçimde $\gamma^t$ çarpanını düşürür.
    1. Tek bir epizotta $s$ durumuna yapılan beklenen ziyaret sayısı $\rho(s) = \mathbb{E}\big[\sum_t \mathbf{1}(s_t = s)\big]$ olsun. :exref:`ex_policy-gradient-discount-that-implementations-drop`a probleminde olduğu gibi :eqref:`eq_rtg` ortalaması $\sum_s \rho(s) \sum_a \nabla_\theta \pi_\theta(a \mid s)\,
       Q^{\pi_\theta}(s, a)$ iken politika gradyanı durumları bunun yerine $\sum_t \gamma^t \Pr(s_t = s)$ ile ağırlıklandırır. Hangi $\gamma$ değerinde bu ikisi uyuşur?
    1. `probe` noktasında ne delik ne de hedef olan on bir hücre üzerinde $\rho = \mathbf{e}_{s_0} + P_\pi^\top \rho$ denklemini çözerek $\rho$ vektörünü hesaplayın, `mdp.backup(V_pi)` çağrısından $Q^{\pi_\theta}$ değerini alın ve :eqref:`eq_rtg` ortalamasını tam olarak değerlendirin. `g_exact` ile kosinüsünü ve `g_exact` uzunluğuna göre bağıl uzunluğunu dondurulmuş politika tablosunun kalan ödül satırıyla karşılaştırın.
    1. Daha önceki ödülleri düşürmek bir $X + Y$ tahmininden ortalaması sıfır olan bir $Y$ terimini kaldırır. $\textrm{Var}(X) < \textrm{Var}(X + Y)$ eşitsizliğinin tam olarak $\textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y) > 0$ olduğunda sağlandığını gösterin. Getiri satırı ile nedensel satır karşılaştırmasını hamle başına $0.1$ yerine $0.01$ bedelle ve 64 yoklama güncellemesinden sonra ulaşılan politikada tekrarlayın. Nedensellik gürültüyü her zaman azaltır mı? Her durumu geçmiş ödüller ile kalan ödül arasındaki kovaryansın işaretiyle açıklayın.
   :exlabel:`ex_baselines-reward-to-go-taken-apart`

<!--en:ebf297c4-->
[Tartışmalar](https://d2l.discourse.group/t/36799)

<!--en:dffe2f88-->
Temel Çizgiler ve Varyans Azaltma<br>**sıfır ortalamalı skor özdeşliği · kalan ödül · kontrol değişkeni temel çizgileri · avantaj ve öğrenilmiş V · RLOO ve GRPO grup normalleştirmesi**

<!--en:533ae521-->
::: {.slide title="Ham Getiri Ağırlıklandırması Neden Çok Gürültülüdür?"}

<!--en:b0445376-->
[Motivasyon ve Zihinsel Model]{.kicker}

<!--en:745d5632-->
- **Ya hep ya hiç ağırlıklar:** Negatif olmayan $R(\tau) \in \{0, \gamma^{T-1}\}$ getirileri kazanan epizotların içindeki savurgan döngüleri *yukarı* iterken, deliklere atılan ölümcül adımlar $0$ ağırlık alır ve hiçbir zaman *aşağı* itilmez.

<!--en:e4bc493e-->
- **Kontrol değişkeni çözümü:** $b(s_t)$ çıkarmak $\mathbb{E}[\hat{u}]$ beklentisini değiştirmeden ortalamanın üzerindeki eylemleri yukarı, ortalamanın altındaki eylemleri ise aşağı iter.

<!--en:97f9f7a7-->
::: {.slide title="Sıfır Ortalamalı Skor Lemması ve Önek Özdeşliği"}

<!--en:389cf276-->
[Temel Çizgi Çıkarma Neden Yansızdır?]{.kicker}

<!--en:d9be8a31-->
- **Koşullu önek özdeşliği:** $a_t$ örneklenmeden önce belirlenen her $c(s_{0:t}, a_{0:t-1})$ büyüklüğü için $\mathbb{E}[c\,\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$ eşitliği sağlanır.

<!--en:5cff622d-->
- **Kabul edilebilirlik kuralı:** Her önek büyüklüğü yanlılık katmadan çıkarılabilir; $a_t$ veya $s_{t+1}$ üzerine bağlı herhangi bir büyüklük ise beklentiye yanlılık katar.

<!--en:b704994c-->
::: {.slide title="Nedensellik ve Kalan Ödül"}

<!--en:644fd8f5-->
[Geri Tarama ile Geçmiş Ödülleri Düşürme]{.kicker}

<!--en:23971d1c-->
$R(\tau)$ içindeki $\sum_{t'<t} \gamma^{t'} r_{t'}$ önekini düşürmek ($t$ adımının skoruyla beklenen çarpımı sıfırdır) geriye **kalan ödülü** bırakır:

<!--en:238141df-->
- **Pratik uzlaşı ve tam $\gamma^t\hat{G}_t$ karşılaştırması:** Çoğu gerçekleştirim $t$ adımını $\gamma^t\hat{G}_t$ yerine $\hat{G}_t$ ile ağırlıklandırır (geç ziyaretleri erken ziyaretler kadar ağır sayarak dondurulmuş yoklama politikamızda ortalamayı $\approx 8^\circ$ eğer).

<!--en:d58103e5-->
::: {.slide title="İstatistiksel Kontrol Değişkenleri Olarak Temel Çizgiler"}

<!--en:9dcf8809-->
[Tahmin Edici Varyansını En Aza İndirme]{.kicker}

<!--en:ee75705f-->
$\mathbb{E}[X]$ büyüklüğünün Monte Carlo tahmininde sıfır ortalamalı ilintili bir $c\,(Y - \mathbb{E}[Y])$ değişkenini çıkarmak ortalamayı değiştirmeden varyansı $c$ cinsinden bir parabole indirir:

<!--en:0ded1da5-->
- **En iyi $c^* = \textrm{Cov}(X, Y)/\textrm{Var}(Y)$ katsayısı:** Varyansı $(1 - \textrm{corr}^2)\,\textrm{Var}(X)$ düzeyine indirir ($\textrm{corr} = 0.9$ olduğunda $5\times$ azalma).

<!--en:88f8c300-->
- **Politika gradyanına özelleştirme:** $X = \hat{G}_t\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ ve $Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ ($\mathbb{E}[Y \mid s_t] = \mathbf{0}$ olmak üzere) seçimi duruma bağlı temel çizgi tahmin edicisini verir:
  $$\hat{u} = \frac{1}{n}\sum_{i=1}^n \sum_{t=0}^{T_i-1} \big(\hat{G}_t^i - b(s_t^i)\big)\,\nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$$

<!--en:67492c16-->
::: {.slide title="1 Adımlı Bir Görevde Varyans Azaltmayı Görselleştirme"}

<!--en:4e7c7a19-->
[Nedensellik ve Varyans Parabolü]{.kicker}

<!--en:675ba320-->
$R(a) = 0.4 + 2e^{-(a-2)^2/2}$ ödüllü ($\mathbb{E}[R] = 0.92$, tam gradyan $0.52$) ve $\mu = 0$ noktasındaki $a \sim \mathcal{N}(\mu, 1)$ 1 adımlı Gauss probleminde sabit bir $b$ temel çizgisi çıkarmak tahmin edici yayılımını çarpıcı biçimde daraltır:

<!--en:22c29961-->
- **$4\times$ üzerinde varyans azalması:** Ham $R(a)\,a$ tahmini $1.34$ standart sapmaya sahiptir; $b = 0.92$ ortalama ödülünü çıkarmak yayılımı yarıya indirerek $0.69$ düzeyine çeker, skor ağırlıklı en iyi $b^* = \mathbb{E}[R(a)a^2]/\mathbb{E}[a^2] = 1.18$ seçimi ise özgün varyansın yalnızca $23\%$ kadarını bırakır.

<!--en:deb2152a-->
::: {.slide title="Durum Değerleri ve Avantaj Fonksiyonu"}

<!--en:766c7fa8-->
[Duruma Bağlı Bir Temel Çizgi Öğrenme]{.kicker}

<!--en:0d30e2f8-->
- **Örneklenen avantaj $\hat{G}_t - V^{\pi_\theta}(s_t)$:** $V^{\pi_\theta}(s_t)$ değerini çıkarmak her durumu sıfır etrafında merkezleyerek $Q^\pi(s_t, a_t) > V^\pi(s_t)$ olan eylemleri yukarı, daha kötü eylemleri ise aşağı iter.

<!--en:2269b0a4-->
- **Çevrim içi değer tablosu temel çizgisi:** Her yığından sonra $\hat{V}(s_t) \leftarrow \hat{V}(s_t) + \eta_V(\hat{G}_t - \hat{V}(s_t))$ kuralıyla güncellenen bir $\hat{V}(s)$ tablosu tutar.

<!--en:be258995-->
::: {.slide title="Yığın Merkezleme ve Standart Sapma Ölçeklemesi"}

<!--en:4ce1d0b2-->
[Temel Çizgi Çıkarmayı Adım Büyüklüğü Ölçeklemesinden Ayırma]{.kicker}

<!--en:6b61fcc6-->
Uygulayıcılar her yığın içindeki tüm kalan ödül ağırlıklarını sıklıkla $\tilde{G}_t^i = (\hat{G}_t^i - \bar{R})/(\sigma + 10^{-8})$ ile standartlaştırır:

<!--en:8c5d4127-->
- **$\bar{R}$ çıkarmak bir temel çizgidir:** Ortalamanın altındaki yörüngelerin negatif ağırlık alması için bağıl ağırlıkları kaydırır (küçük bir $(n-1)/n$ kendini içerme küçültme çarpanıyla).

<!--en:722de56f-->
- **$\sigma$ değerine bölmek uyarlamalı bir adım büyüklüğü çarpanıdır:** Tüm yığın gradyanını $1/\sigma$ ile çarpar; $\hat{G}_t \in [0, 1]$ olan FrozenLake üzerinde $\sigma \leq 0.5$ olduğundan $\sigma$ ile bölmek SGD adımlarını $\approx 3\times$ büyütür.

<!--en:806f5f6d-->
::: {.slide title="Birini Dışarıda Bırakma (RLOO) Merkezleme Yanlılığını Giderir"}

<!--en:a3d299be-->
[Tam Yansız Yığın Merkezleme]{.kicker}

<!--en:0b38c952-->
$\bar{R} = \frac{1}{n}\sum_{j=1}^n R_j$ yığın ortalaması $i$ yörüngesinin kendi $R_i$ getirisini de içerdiğinden yalın merkezleme beklenen gradyanı $(n-1)/n$ oranında küçültür; **Birini Dışarıda Bırakma (RLOO)** (Kool vd., 2019; Ahmadian vd., 2024) ise *diğer* $n-1$ yörüngenin ortalamasını kullanır:

<!--en:b629872c-->
- **Her $n \geq 2$ için tam yansızlık:** Bağımsız $j \neq i$ yörüngeleri $\tau_i$ yörüngesinin eylemlerine bağlı olmadığından $\mathbb{E}[b_i \nabla_\theta \log P(\tau_i; \theta)] = \mathbf{0}$ eşitliği tam olarak sağlanır.

<!--en:c95604af-->
::: {.slide title="Grup Bağıl Politika Optimizasyonu (GRPO)"}

<!--en:9ac9a8b7-->
[Dil Modelleri İçin Eleştirmen İçermeyen Temel Çizgiler]{.kicker}

<!--en:ad635d2f-->
LLM eğitim sonrası aşamasında her $x$ isteminin kendine özgü bir $p_x$ zorluğu vardır; bu nedenle **GRPO** (Shao vd., 2024), $x$ istemine $K$ yanıttan oluşan bir grup örnekler ve temel çizgi olarak grubun kendi ortalaması ile yayılımını kullanır:

<!--en:d1035abb-->
- **$K = 1$ neden hiç öğrenmez ve $K \geq 2$ neden tavana ulaşır:** $K = 1$ iken $r_1 - \bar{R}_x = 0$ özdeş olarak sıfırdır; her $K \geq 2$ için grup merkezlemesi yanlış yanıtları aşağı ($-k/K$) ve doğru yanıtları yukarı ($1 - k/K$) iterek bir değer ağına gerek duymadan $0.500$ tavanına ulaşır.

<!--en:e808deff-->
::: {.slide title="Kayıp Böleni Yönü ve Ölçeği Nasıl Etkiler?"}

<!--en:f90d4612-->
[Epizot Sayısı, Toplam Adım ve Epizot Başına Uzunluk]{.kicker}

<!--en:ce0bf540-->
Değişen $T_i$ uzunluklarındaki epizotlar boyunca ağırlıklı skorları toplarken ($N = \sum_{i=1}^n T_i$ toplam adım olmak üzere), yaygın dört bölen farklı davranır:

<!--en:27adba86-->
- **Üçü paralel, biri eğik:** $n$ epizot sayısına, $N$ toplam adım sayısına (DAPO) veya sabit bir sayıya (Dr. GRPO) bölmek yalnızca ölçekçe farklılaşan paralel gradyanlar (`cos = 1.000`) üretirken, her epizodu kendi $T_i$ uzunluğuna bölmek (GRPO) kısa ve uzun epizotları yeniden ağırlıklandırarak yönü eğer (`cos = 0.937`).

<!--en:195ffe22-->
::: {.slide title="Dondurulmuş Politikada Altı Tahmin Ediciyi Kıyaslama" layout="tall-output"}

<!--en:e9bf0272-->
[Ölçek, Yön ve Bağıl Varyans]{.kicker}

<!--en:3f11e499-->
Dondurulmuş yoklama politikamızda ($J = 0.313$; burada tam $\nabla_\theta J$ ve $V^{\pi_\theta}$ doğrusal çözümden bilinir) 4 epizotluk $2{,}000$ yığını değerlendirmek yanlılığı ve $\textrm{tr}(\textrm{Cov})/\|\textrm{mean}\|^2$ bağıl gürültüsünü karşılaştırır:

<!--en:a0224a51-->
::: {.slide title="Dondurulmuş Politika Varyans Tablosunu Yorumlama"}

<!--en:be19ce8b-->
[Gürültüyü Ne Düşürür ve Nedensellik Ne Zaman Yardımcı Olur?]{.kicker}

<!--en:597cdbfe-->
- **Durum değeri temel çizgisi en sessiz olanıdır:** $V^{\pi_\theta}(s_t)$ çıkarmak ortalama ölçeğini ($1.38$) ve yönünü (`cos = 0.990`) korurken bağıl gürültüyü yarıdan fazla azaltır (yaklaşık $12$ düzeyinden $6$'nın altına).

<!--en:84b2f4b0-->
- **Merkezleme ve normalleştirme:** Yığın merkezlemesi $(n-1)/n$ küçülmesiyle gürültüyü $\approx 40\%$ azaltır; $\sigma$ ile bölmek bağıl gürültüyü değiştirmeden ($7.5$) adım uzunluğunu üç katına çıkarır ($3.28$).

<!--en:dbf80a07-->
- **Geçmiş ödülleri düşürme:** Adım başına $-0.1$ bedelle nedensellik gürültüyü **$3\times$** oranından fazla keser ($19.5 \to 5.8$).

<!--en:18f18cd3-->
::: {.slide title="Eğitimde Adım Büyüklüğünü Varyanstan Ayırma" layout="tall-output"}

<!--en:81050056-->
[Paylaşılan Küçük Adım Büyüklüğü ve Büyük Adım Büyüklüğü]{.kicker}

<!--en:4cdab83a-->
Yalın SGD altında $\eta = 2$ (20 tohum) düzeyindeki altı tahmin edicinin tamamını $\eta = 16$ (100 tohum) düzeyindeki eşit ortalamalı üç tahmin ediciyle karşılaştırmak adım büyüklüğü karıştırıcısını açığa çıkarır:

<!--en:b5fe7f6d-->
- **$\eta = 2$ düzeyinde normalleştirme sırf $3\times$ daha büyük adımlar attığı için kazanır:** Adım normu merkezlenmiş tahmin edicide $0.32$ ve kalan ödülde $0.53$ iken normalleştirmede $0.93$ olduğu için normalleştirme ortanca $32.0$ güncellemede $90\%$ başarıya ulaşır.

<!--en:2d24c3d6-->
::: {.slide title="Düşük Varyans Daha Büyük ve Kararlı Adım Büyüklüklerinin Önünü Açar"}

<!--en:bc10bc9c-->
[Değer Temel Çizgisi eta = 16 Düzeyinde Neden Kazanır?]{.kicker}

<!--en:707cae07-->
$\eta = 16$ düzeyinde `reward-to-go`, `value baseline` (öğrenilmiş $\hat{V}$) ve `exact baseline` ($V^{\pi_\theta}$) kolları arasında beklenen güncelleme vektörünü özdeş tutmak varyans azaltmanın gerçekte ne kazandırdığını gösterir:

<!--en:e9247ab1-->
- **Kilitlenmeden daha hızlı yakınsama:** $\eta = 16$ düzeyinde `exact baseline` **$0/100$ kilitlenen çalıştırmayla ortanca yaklaşık $20$ güncellemede** $90\%$ başarıya ulaşır.

<!--en:b53ca352-->
- **Temel çizgi olmadan yıkıcı kilitlenme:** Gürültülü büyük bir adım politikayı gelecekteki tüm ağırlıkların $0$ olduğu sıfır getirili bir döngüye kilitlediği için `reward-to-go` **yaklaşık yedi çalıştırmanın birinde** $90\%$ düzeyine ulaşamaz.

<!--en:d1c04235-->
::: {.slide title="Büyük Adım Büyüklükleri Altında Politika Entropisi Çöküşü"}

<!--en:3c2cabd2-->
[Yığın Üzeri Entropiyle Kilitlenen Çalıştırmaları Tanılama]{.kicker}

<!--en:a228dc04-->
Ziyaret edilen durumlar boyunca ortalanan $\mathcal{H}(\pi_\theta(\cdot \mid s)) = -\sum_a \pi_\theta(a \mid s)\log\pi_\theta(a \mid s)$ Shannon entropisini izlemek büyük adımların politikayı ne kadar hızla belirlenimci hale getirdiğini gösterir:

<!--en:eab0e9de-->
- **Tekdüzeden ($\ln 4 \approx 1.39$ nat) belirlenimciye ($< 0.1$ nat):** $\eta = 16$ düzeyinde 20 ila 40 güncelleme içinde her iki kol da neredeyse belirlenimci bir yörüngeye çöker.

<!--en:014739af-->
- **Kilitlenen çalıştırmalar neden hiç toparlanamaz:** Kilitlenen bir `reward-to-go` çalıştırması da kazanan bir çalıştırma kadar belirlenimcidir ($\approx 0$ nat); sıfır entropi ve sıfır gradyanla deliğe giden bir döngüyü tekrarlar.

<!--en:f4fdc111-->
::: {.slide title="Kavram Kontrolü: Temel Çizgiler ve Varyans Azaltma"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:90f1de82-->
Kabul edilebilir temel çizgiler, RLOO ve adım büyüklüğü karıştırıcıları konusundaki kavrayışınızı sınayın:

<!--en:44a4199d-->
1. **Kabul edilebilir temel çizgiler:** Beklenen gradyana yanlılık katmadan $t$ adımında $\hat{G}_t$ değerinden aşağıdakilerden hangisi çıkarılabilir: (a) $t$ adım indisi, (b) kalan epizot uzunluğu $T - t$ veya (c) bir eylem-değer tahmini $\hat{Q}(s_t, a_t)$?

<!--en:c4007f8b-->
2. **Merkezleme ve RLOO:** Bir epizodun hedefe ulaştığı ($R_1 = 0.77$) ve üçünün deliğe düştüğü ($R_2 = R_3 = R_4 = 0$) $n = 4$ epizotluk bir yığında yığın merkezlemesi ($R_i - \bar{R}$) ve RLOO ($R_i - b_i$) kazanan ve kaybeden epizotlara hangi ağırlıkları atar?

<!--en:8f12cea0-->
3. **Normalleştirmeyi değerlendirme:** $\eta = 2$ düzeyinde sırf daha az güncellemede $90\%$ başarıya ulaştı diye `normalized` tahmin edicisinin `value baseline` tahmin edicisinden daha düşük varyanslı bir gradyan tahmin edicisi olduğu sonucuna varmak neden hatadır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:13d43b8e-->
1. Yalnızca **(a) $t$ adım indisi** kabul edilebilirdir, çünkü $a_t$ örneklenmeden önce belirlenmiştir; hem $T - t$ hem de $\hat{Q}(s_t, a_t)$ örneklenen $a_t$ eylemine bağlıdır ve beklentiye yanlılık katar.

<!--en:ae3a026b-->
2. $\bar{R} = 0.77/4 = 0.1925$ olduğundan yığın merkezlemesi kazanana $+0.5775$, her kaybedene ise $-0.1925$ atar; RLOO bunları $\frac{n}{n-1} = \frac{4}{3}$ ile ölçekleyerek kazanana $0.77 - 0 = +0.77$, her kaybedene ise $0 - 0.77/3 = -0.2567$ atar.

<!--en:3122838b-->
3. $\sigma \leq 0.5$ değerine bölmek etkin SGD öğrenme oranını $\approx 3\times$ çarpar; dondurulmuş yoklama politikasında `normalized` aslında `value baseline` ($5.7$) tahmin edicisinden daha yüksek bağıl gürültüye ($7.5$) sahiptir.

<!--en:ccb1ad59-->
::: {.slide title="Özet: Politika Gradyanında Varyans Azaltma"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:cc748a01-->
| Tahmin edici / teknik | Ağırlıklandırma formülü $w_t^i$ | Beklenti ve varyans özellikleri |

<!--en:4b0e8845-->
| **Yörünge getirisi** | $R(\tau_i) = \sum_{t'=0}^{T_i-1} \gamma^{t'} r_{t'}^i$ | Yansız ($\nabla_\theta J$); tam yörünge boyunca en yüksek varyans |

<!--en:d3fdac4b-->
| **Nedensel kalan ödül** | $\hat{G}_t^i = \sum_{t' \geq t} \gamma^{t'-t} r_{t'}^i$ ile $\gamma^t \hat{G}_t^i$ | Yansız ($\nabla_\theta J$); sıfır ortalamalı lemmayla geçmiş $r_{<t}$ ödüllerini düşürür |

<!--en:84727a94-->
| **Durum değeri temel çizgisi** | $\hat{G}_t^i - V(s_t^i)$ (örneklenen avantaj $A_t^i$) | Beklentiyi korur; gölde bağıl varyansı $\approx 50\%$ azaltır |

<!--en:6a318c33-->
| **Birini dışarıda bırakma (RLOO)** | $R(\tau_i) - \frac{1}{n-1}\sum_{j \neq i} R(\tau_j) = \frac{n}{n-1}(R_i - \bar{R})$ | $(n-1)/n$ küçültme çarpanı olmaksızın yansız yığın/grup merkezlemesi |

<!--en:bf628a1e-->
| **GRPO grup ağırlığı** | $K \geq 2$ çekiliş üzerinden $(r(x, y_j) - \bar{R}_x)/(\sigma_x + \varepsilon)$ | Eleştirmen içermeyen istem başına temel çizgi + uyarlamalı $\sigma_x^{-1}$ adım ölçeklemesi |
