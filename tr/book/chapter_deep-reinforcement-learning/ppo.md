<!--en:ce329911-->
# Güven Bölgeleri ve Yakınsal Politika Optimizasyonu

<!--en:25d8cdf3-->
:numref:`sec_deeprl` ve :numref:`sec_actorcritic` içindeki etmenler sekiz epizot toplar, bir gradyan adımı atar ve yığını çöpe atar. Etmen çubuğu iyi dengelemeye başladığında bu sekiz epizot dört bin adımlık deneyim demektir ve tamamı tek bir güncellemeyi besler. Üstelik bu adım korumasızdır. Büyük bir güncellemenin politikayı çok uzağa taşımasını hiçbir şey engellemez ve bir sonraki yığını o güncellemenin ürettiği politika toplar. Tek bir yığın üzerinde birkaç adım atabilir miyiz ve bu adımlar ne kadar uzağa gidebilir?

<!--en:c14d7554-->
Yanıt, parametrelerle ilgili bir olguyla başlar. Parametrelerdeki aynı değişim, nereden başladığına bağlı olarak bir politikanın davranışını neredeyse hiç değiştirmeyebilir ya da tamamen değiştirebilir; dolayısıyla parametre uzayındaki bir adım boyu asıl önemli olan niceliği, yani davranıştaki değişimi denetlemez. 2015 yılında John Schulman ve meslektaşları denetlenecek şeyi bu değişim haline getirdi. Güven Bölgesi Politika Optimizasyonu (TRPO), böyle bir adımın ne kadar iyileşmeyi güvence altına aldığına dair bir teoremin rehberliğinde, ziyaret edilen durumlarda eski ve yeni eylem dağılımları arasındaki ıraksamayı sınırlar :cite:`Schulman.Levine.Abbeel.ea.2015`. İki yıl sonra Yakınsal Politika Optimizasyonu (PPO), bu kısıtı herhangi bir gradyan optimize edicisinin çalıştırabileceği kırpılmış bir amaçla değiştirdi :cite:`Schulman.Wolski.Dhariwal.ea.2017`. PPO, benzetimli robotlardan dil modellerinin insan geri bildirimiyle ince ayarına kadar varsayılan politika gradyanı yöntemi haline geldi :cite:`ouyang2022training`.

<!--en:4bd21aa9-->
Bu kısım her iki yöntemi de kurar. İki eylemli bir politika, parametre uzaklığının neden yanlış nicelik olduğunu gösterir. Ardından bir ölçü değişimi, eski politikanın topladığı bir yığının yeni bir politikayı tam olarak ama epizot uzunluğuyla birlikte büyüyen bir varyansla değerlendirmesini sağlar ve adım başına tek bir oranı korumak yeniden kullanımı karşılanabilir kılar. Kısa bir lemma bu yaklaşıklığın neyi dışarıda bıraktığını söyler; TRPO hatayı sınırlar, PPO ise kırpar. Ardından CartPole üzerinde yeniden kullanımın kaç ortam adımı kazandırdığını, kırpma olmadan neyin ters gittiğini ve bir politika eğitilirken hangi sayıların izlenmesi gerektiğini ölçeriz.

<!--en:3cf86ce2-->
`torch.set_num_threads(1)`, PyTorch'un bu ağlardaki küçük matris çarpımlarını yalnızca yavaşlamaya yol açacak biçimde çok sayıda çekirdeğe yaymasını önler.

<!--en:f0b46d65-->
## Parametre Uzayı ve Politika Uzayı

<!--en:68a69362-->
Politikanın parametrelerini güncellediğimize göre, bir parametre güncellemesinin politikanın kendisine ne yaptığını sormalıyız. Tek bir $\theta$ parametresine ve iki eyleme sahip bir politika ailesi bu soruyu yanıtlar; örnek Joshua Achiam'ın politika optimizasyonu derslerinden alınmıştır :cite:`Achiam.2017`. Şöyle tanımlayalım:

<!--en:06fce596-->
İki farklı başlangıç noktasından aynı $\Delta\theta = 2$ büyüklüğünde iki parametre güncellemesi alalım:

<!--en:41f12ca0-->
İlk güncelleme etmeni iki eylem arasındaki kayıtsızlıktan birini güçlü biçimde tercih etmeye taşır. İkincisi ise etmeni izleyen bir gözlemcinin fark edebileceği hiçbir şeyi değiştirmez. Parametreden politikaya giden dönüşümün eğimi bunun nedenini söyler: $\sigma'(\theta)=\sigma(\theta)(1-\sigma(\theta))$ değeri $\theta=0$ noktasında $0.25$ iken $\theta=6$ noktasında yaklaşık $0.0025$ düzeyindedir. :numref:`fig_rl-policy-vs-parameter` her iki güncellemeyi de çizer.

<!--en:439d7b8b-->
![Aynı $\Delta\theta = 2$ büyüklüğünde iki parametre güncellemesi. Sol: her iki güncellemeyle ve başlangıç noktalarındaki eğimlerle birlikte $\pi_\theta(a{=}1) = \sigma(\theta)$ dönüşümü. Sağ: her güncellemeden önce ve sonra iki eylem dağılımı.](../img/mdl-rl-policy-vs-parameter.svg)

<!--en:69ba2222-->
Bu fark politika içi eğitimi kırılgan hale getirir. $\theta=0$ yakınındaki büyük ve gürültülü bir güncelleme politikayı doyuma itebilir. Orada sık seçilen eylemin puanı neredeyse sıfırdır; $\theta = 6$ noktasında $\nabla_\theta \log \pi_\theta(a{=}1) = 1 - \sigma(\theta) \approx 0.0025$ olurken, diğer eylemin puanı $-1$ yakınındadır ama dört yüz adımda yalnızca bir kez örneklenir. Böylece sonraki politika içi yığınlar güncellemeyi tersine çevirmeye yetmeyecek kadar az kanıt taşır. Parametre adımının Öklid uzunluğuna konulan bir sınır bunu önlemez; çünkü aynı uzunluk $\theta = 6$ noktasında zararsızken $\theta = 0$ noktasında serttir.

<!--en:228f8a52-->
Bu nedenle bir güncelleme parametreler arasındaki değil, politikalar arasındaki uzaklığı sınırlamalıdır. Böyle bir sınır içinde optimize edici, politikayı az değiştirdiği yerlerde uzun bir parametre adımı atabilir ve göreceğimiz gibi aynı yığın üzerinde birkaç adım atabilir.

<!--en:75835b54-->
## Önem Örneklemesi

<!--en:e8f55151-->
### Ölçü Değişimi

<!--en:cf9be377-->
:numref:`sec_policygradient` içinden bu yana her tahmin edici mevcut politikadan örneklenen yörüngeleri kullandığından, bir yığın tek bir gradyan adımından sonra işe yaramaz hale geliyordu. Bunun yerine yığını daha önceki bir $\pi_{\theta_{\textrm{old}}}$ politikasının topladığını varsayalım. Bu yığın yine de güncellenmiş bir $\pi_\theta$ politikasının ne kadar başarılı olduğunu gösterebilir mi?

<!--en:3430e6e4-->
Önem örneklemesi tam bir yanıt verir. Yörüngelerin herhangi bir $f$ fonksiyonu için,

<!--en:c2e5ddd8-->
yeni politikanın üretebildiği her yörünge eski politika altında pozitif olasılığa sahip olduğu sürece geçerlidir. Softmax politikaları hiçbir zaman bir eyleme sıfır olasılık atamadıkları için bu koşulu sağlar. Getiri olan $f = R$ ile uygulandığında bu özdeşlik, amacı *eski* politika altında bir beklenti olarak yeniden yazar:

<!--en:76377c36-->
Böylece eski politikadan gelen veriler, her yörünge kendi olabilirlik oranıyla ağırlıklandırıldığında yeni politikanın getirisini yansız olarak tahmin eder. Bir yörüngenin olasılığı, tıpkı :numref:`sec_policygradient` içinde olduğu gibi başlangıç durumu olasılığının, politikanın eylem olasılıklarının ve ortamın geçiş olasılıklarının çarpımıdır. Oranda politika dışındaki her şey sadeleşir; dolayısıyla ağırlık ortamın bir modeline ihtiyaç duymaz:

<!--en:f9631363-->
### Patlayan Çarpım

<!--en:1d382c4e-->
Tahmin edici yansızdır, ancak varyansı epizodun uzunluğuyla birlikte büyür. Durumu yok sayan, $\pi_{\theta_{\textrm{old}}} = (0.5, 0.5)$ ile veri toplayan ve $\pi_\theta = (0.6, 0.4)$ noktasında değerlendirilen bir politikayı ele alın. :eqref:`eq_traj_ratio` ifadesindeki her çarpan eşit olasılıkla $1.2$ veya $0.8$ değerini alır; dolayısıyla ortalaması $1$ ve karesinin ortalaması $(1.44 + 0.64)/2 = 1.04$ olur. Farklı adımların çarpanları bağımsız olduğundan, $T$ adımlı bir epizodun $W_T$ yörünge ağırlığının ortalaması $1$, varyansı ise şudur:

<!--en:678133ff-->
bu değer $T = 10$ için yaklaşık $0.5$, $T = 100$ için yaklaşık $50$ ve CartPole'un $500$ adımı için yaklaşık $3 \times 10^8$ düzeyindedir. Karar başına verinin politikasından on yüzde puanı farklılaşan bir politika bu nedenle tam CartPole epizotlarından değerlendirilemez: büyük ağırlıklara sahip bir avuç yörünge tahmini belirler.

<!--en:d612b3c6-->
### Adım Başına Vekil Amaç

<!--en:c1d6140a-->
$t$ adımındaki ödül yalnızca $t$ adımına kadar seçilen eylemlere bağlı olduğundan, bu ödül için tam düzeltme yalnızca $\rho_0 \cdots \rho_t$ oranlarına ihtiyaç duyar; burada

<!--en:f159741f-->
Daha önceki oranların $\rho_0 \cdots \rho_{t-1}$ çarpımı durumlar için düzeltme yapar: eski politikanın $s_t$ dağılımını yeni politikanınkine dönüştürür. Bu çarpımı bırakıp $s_t$ durumundaki eylem için yalnızca $\rho_t$ oranını tutmak, varyansı artık $t$ ile büyümeyen bir ağırlık verir. Bu tek yaklaşıklık, yeni politikanın eylemlerini eski politikanın durumlarında değerlendirir. $i$ yörüngesinin $t$ adımı için bir $\hat{A}_t^i$ avantaj tahminiyle, ortaya çıkan *vekil amaç* $n$ yörüngelik bir yığının tüm $N = \sum_i T_i$ adımları üzerinden ortalama alır:

<!--en:501820c4-->
Kodun hesapladığı şey yörüngeler yerine adımlar üzerinden alınan ortalamadır ve bu seçim aşağıdaki ıraksama kısıtını durumlar üzerinde bir ortalama haline getirir. $\theta = \theta_{\textrm{old}}$ noktasında her oran bire eşittir ve $\nabla_\theta \rho_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ sağlanır; dolayısıyla $\hat{L}$ amacının oradaki gradyanı :numref:`sec_baselines` içindeki tahmin ediciyle aynı yönü gösterir: o zamandan beri her gerçekleştirimin yaptığı gibi $\gamma^t$ çarpanı bırakılmış halde her puan kendi avantajıyla ağırlıklandırılır. Avantajlar ortalaması sıfır olacak biçimde standartlaştırıldığında tam olarak $\hat{L}(\theta_{\textrm{old}}) = 0$ olur. $\theta_{\textrm{old}}$ noktasından uzaklaştıkça vekil amaç doğruluğunu yitirir ve bir sonraki soru ona ne kadar uzağa dek güvenilebileceğidir.

<!--en:7422edf9-->
## Güven Bölgeleri

<!--en:4d13198d-->
### Başarım Farkı Lemması

<!--en:34b34a38-->
Vekil amaç, yeni politikanın eylemlerini eski politikanın durumlarında değerlendirir. Bu yerine koymanın neyi değiştirdiğini görmek için iki getiriyi tam olarak karşılaştırırız. Eski politikanın avantajı için, yani sonrasında eski politika hareket ettiğinde $a$ eyleminin $s$ durumunda eski politikanın ortalamasından ne kadar daha iyi olduğunu göstermek üzere $A^{\textrm{old}}(s,a)=Q^{\pi_{\theta_{\textrm{old}}}}(s,a)-V^{\pi_{\theta_{\textrm{old}}}}(s)$ yazalım. Aşağıdaki lemma, bir terminal durumda sona eren epizotlar ve $\gamma < 1$ olan süregelen görevler için geçerlidir. CartPole çalıştırmalarımız :numref:`sec_deeprl` içinde olduğu gibi 500 adımlık zaman sınırında özyükleme yapar; dolayısıyla optimize ettikleri amaç süregelen amaçtır.

<!--en:5b04c238-->
**Önerme** (başarım farkı lemması, :citet:`Kakade.Langford.2002`).

<!--en:bd822cb5-->
**İspat.** $V^{\pi_{\theta_{\textrm{old}}}}$ yerine $V$ yazalım. Herhangi bir yörünge boyunca $\sum_t \gamma^t \big( r_t + \gamma V(s_{t+1}) - V(s_t) \big)$ toplamı teleskopik olarak sadeleşir: içteki $V$ terimleri çiftler halinde birbirini götürür ve son terim bir terminal durumda sıfırdır ya da $\gamma < 1$ iken $t \to \infty$ limitinde sıfıra gider. Geriye $R(\tau) - V(s_0)$ kalır. Şimdi $\tau \sim P(\cdot;\, \theta)$ altında beklenti alalım. $(s_t, a_t)$ verildiğinde bir sonraki durum üzerinden $r_t + \gamma V(s_{t+1})$ ifadesinin beklentisi eski politikanın Bellman denklemine göre $Q^{\pi_{\theta_{\textrm{old}}}}(s_t, a_t)$ değeridir; dolayısıyla $t$ adımındaki terim $\gamma^t\, \mathbb{E}\big[ A^{\textrm{old}}(s_t, a_t) \big]$ olur. Diğer tarafta ise $\mathbb{E}[R(\tau)] = J(\theta)$ elde edilir ve her iki politika da $s_0$ durumunu aynı başlangıç dağılımından çektiği için $\mathbb{E}[V(s_0)] = J(\theta_{\textrm{old}})$ olur. $\blacksquare$

<!--en:f63c44e4-->
Lemma, yeni politikanın kendi yörüngeleri boyunca toplanan eski politikanın avantajları kadar iyileştiğini söyler. Terimlerini duruma göre gruplamak vekil amaçla karşılaştırmayı tam hale getirir. $d^{\pi}_\gamma(s) = (1 - \gamma) \sum_{t \geq 0} \gamma^t \Pr(s_t = s)$, :numref:`sec_policygradient` içindeki iskontolu durum doluluk dağılımı, yani $t$ adımı $\gamma^t$ ile ağırlıklandırılmak üzere bir politikanın ziyaret ettiği durumların dağılımı olsun. Bu durumda

<!--en:48b5d6d8-->
Vekil amaç bu toplamı yeni politikanınki yerine eski politikanın $d^{\pi_{\theta_{\textrm{old}}}}_\gamma$ doluluğuyla hesaplar; tek hatası bu yerine koymadır. Hata, durum dağılımının ne kadar hareket ettiğine bağlıdır; bu da parametrelerin ne kadar uzağa gittiğine değil, politikanın ne kadar değiştiğine bağlıdır.

<!--en:ca147fd1-->
### Monoton İyileştirme Sınırı

<!--en:2baeefc1-->
Son ifadede doluluk dağılımını değiştirmek vekil amacın anakütle sürümünü tanımlar:

<!--en:38aa694e-->
$\hat{L}$ ise $\gamma^t$ çarpanı olmaksızın bunun örneklenmiş tahminidir. Eski politikanın avantajı her durumda sıfır ortalamaya sahip olduğundan $\bar{L}(\theta_{\textrm{old}}) = 0$ olur. $\bar{L}$ iyileşmeyi öngörmeyi bırakmadan önce $\theta$ ne kadar hareket edebilir? Yanıt, herhangi bir durumda eylem dağılımının en büyük değişimi cinsinden bir sınırdır.

<!--en:a20fa4d2-->
**Önerme** (:citet:`Kakade.Langford.2002,Schulman.Levine.Abbeel.ea.2015`). *$\gamma < 1$ ve $A_{\max} = \max_{s, a} \lvert A^{\textrm{old}}(s, a) \rvert$ için,*

<!--en:0fc7cfe6-->
Vekil amaç, herhangi bir durumda eski ve yeni eylem dağılımları arasındaki en büyük Kullback-Leibler ıraksamasıyla orantılı bir cezaya kadar doğrudur. Alıştırma :exref:`ex_ppo-monotonic-bound`, eşleşmiş eylemlerle iki politikayı yan yana çalıştırarak bu sınırı türetir. Sınırın her iki tarafı da $\theta = \theta_{\textrm{old}}$ noktasında $J(\theta_{\textrm{old}})$ değerine eşittir; dolayısıyla sağ tarafı yükselten herhangi bir adım gerçek getiriyi de yükseltir: sınırı maksimize etmek monoton iyileşme sağlar. Sabit, olduğu haliyle kullanılamayacak kadar büyüktür. $\gamma = 0.99$ değerinde $A_{\max}$ büyüklüğünün $4 \cdot 0.99 / 0.01^2 \approx 40{,}000$ katıdır; bu nedenle onayladığı adımlar çok küçüktür.

<!--en:0d569316-->
TRPO sınırın biçimini korur ve parçalarını bir yığının tahmin edebileceği niceliklerle değiştirir. Yığının durumları üzerindeki ortalama ıraksama üzerinde bir $\Delta_{\textrm{KL}}$ bütçesi kısıtı altında örneklenmiş vekil amacı maksimize eder:

<!--en:eb80cf46-->
burada tüm durumlar üzerindeki maksimumun yerini ortalama, muhafazakâr katsayının yerini ise tipik olarak $\Delta_{\textrm{KL}} = 0.01$ seçilen bir bütçe alır. Bu problemi, :exref:`ex_ppo-trpo` alıştırmasının bu kısmın parçalarından kurduğu ikinci mertebe bir yöntemle çözer. :numref:`fig_rl_trust_region`, kısıtın neden politika uzayında yaşadığını gösterir.

<!--en:31207e00-->
![Bir politika güncellemesini sınırlama. Sol: vekil amaç $L$, $\theta_{\textrm{old}}$ noktasında gerçek amaç $J$ eğrisine teğettir, ancak büyük bir politika değişiminden sonra doğruluğunu yitirir. $L$ amacının kısıtsız maksimize edicisi $J$ değerini $0.82$ düzeyinden $-0.38$ düzeyine düşürürken, gölgeli güven bölgesi $D_{\textrm{KL}} \leq \Delta_{\textrm{KL}}$ (tek parametre için $\theta_{\textrm{old}} \pm \delta$ aralığı) içindeki en iyi nokta onu $1.52$ düzeyine çıkarır. Sağ: üç eylemli bir softmax politikası için, $F$ matrisi $\theta_{\textrm{old}}$ noktasında ıraksamanın Hesse matrisi olmak üzere ıraksama kısıtının ikinci mertebe yaklaşıklığı $\frac{1}{2}\Delta\theta^\top F \Delta\theta \leq 0.02$, parametre uzayında bir elipstir. Eşit Öklid uzunluğundaki iki parametre adımı politikayı $0.009$ ve $0.062$ ıraksamaları kadar değiştirir: aynı parametre uzaklığı politikayı bir yönde diğerine göre yaklaşık yedi kat daha uzağa taşır.](../img/mdl-rl-trust-region.svg)

<!--en:95644032-->
### Kırpılmış Amaç

<!--en:878c8786-->
PPO, kısıtlı ikinci mertebe problemi yerleşik bir sınıra sahip birinci mertebe bir amaçla değiştirir. Oranların kendisini kırpmaz; bir örneğin oranı birin etrafındaki $\epsilon_{\textrm{clip}}$ yarı genişlikli bandın dışına çıktığında onu ödüllendirmeyi durdurur:

<!--en:53fcda75-->
Tek bir örneği ele alın. $\hat{A}_t > 0$ ise katkısı yalnızca $\rho_t = 1+\epsilon_{\textrm{clip}}$ olana dek $\rho_t$ ile büyür; bunun ötesinde kırpılmış terim daha küçük olan terimdir ve gradyanı sıfırdır. $\hat{A}_t < 0$ ise eşik $1-\epsilon_{\textrm{clip}}$ olur. Alışılmış $\epsilon_{\textrm{clip}} = 0.2$ değeri ve eski politikanın $0.5$ olasılıkla seçtiği bir eylem için, pozitif avantajlı bir örneklem yeni politika o eyleme $0.6$ olasılık verdiğinde güncellemeyi ödüllendirmeyi bırakır; negatif avantajlı bir örneklem ise olasılık $0.4$ değerine düştüğünde durur. Minimum alma işlemi sınırı tek taraflı kılar: amacı düşüren bir değişim her zaman hesaba katılırken, elverişli yönde daha fazla ilerlemek hiçbir şey eklemez. :numref:`fig_rl_ppo_clip`, avantajın her iki işareti için tek bir örneğin katkısını çizer.

<!--en:743066ec-->
![$\rho_t$ oranına karşılık tek bir örneğin :eqref:`eq_ppo_clip` kırpılmış amacına katkısı. Pozitif avantaj için $1+\epsilon_{\textrm{clip}}$ üzerinde artmayı durdurur; negatif avantaj için $1-\epsilon_{\textrm{clip}}$ altında artmayı durdurur. Birin diğer tarafında minimum işlemi kırpılmamış terimi korur; dolayısıyla amacı düşüren bir değişim hiçbir zaman gizlenmez.](../img/mdl-rl-ppo-clip.svg)

<!--en:e2ff6f49-->
Oranın kendisi kırpılmadığı için iki nedenden ötürü yine de bandın dışına çıkabilir. Tüm örnekler ağın parametrelerini paylaşır; dolayısıyla bir örnek için atılan bir adım diğerlerinin oranlarını hareket ettirir ve bir örneğin gradyanı sıfır olduktan sonra bile Adam'ın momentumu parametreleri birkaç adım daha hareket ettirmeyi sürdürür. :citet:`Engstrom.Ilyas.Santurkar.ea.2020`, PPO'nun oranlarının gerçekten bandın dışına çıktığını ve güncelleme başına ıraksamasının herhangi bir sabit bütçenin altında tutulmadığını ölçtü. Bu nedenle kırpma bir kısıttan ziyade bir teşviktir ve :eqref:`eq_trpo_bound` sınırının aksine hiçbir iyileşmeyi güvence altına almaz. İzin verdiği şey ise tekil eylem olasılıklarında gittikçe büyüyen değişimleri ödüllendirmeden tek bir yığın üzerinde birkaç optimizasyon geçişi yapılmasıdır.

<!--en:726a1fb3-->
### Entropi Bonusu

<!--en:a43e13bd-->
Gerçekleştirimler çoğu zaman küçük bir *entropi bonusu*, yani bir `entropy_coef` ağırlığı çarpı yığının durumlarındaki eylem dağılımlarının ortalama entropisini ekler. Bonus, iki eylemli örnekte olduğu gibi sık seçilen eylemin puanının küçük ve toparlanmanın yavaş olduğu sıfır ve bir değerlerinden olasılıkları uzaklaştırır. $K$ eylem üzerindeki bir dağılımın entropisi, $\log K$ eksi tekdüze dağılımdan olan ıraksamasıdır; dolayısıyla bonus tekdüze politikadan uzaklaşmaya verilen bir cezadır.

<!--en:aecbe0d2-->
## Uygulamada PPO

<!--en:36893fe2-->
### Avantaj Tahmini

<!--en:ccf059a6-->
Herhangi bir avantaj tahmini :eqref:`eq_ppo_clip` içindeki $\hat{A}$ teriminin yerini alabilir. Biz :numref:`sec_actorcritic` içindeki genelleştirilmiş avantaj tahminini (GAE) kullanıyoruz: `Batch.gae`, eleştirmenin $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ TD hatalarını her epizot boyunca geriye doğru $(\gamma\lambda)^k$ ağırlıklarıyla toplar ve $\lambda$ her avantajın ne kadar ileriye bakacağını belirler. O kısım, bu tahminin hatasını $\lambda = 0.9$ ile $0.95$ yakınında en küçük bulmuştu; $0.95$ aynı zamanda PPO makalesinin de ayarıdır. Avantajlar, GAE makalesinin sırasına uygun biçimde eleştirmen yığına uydurulmadan önceki haliyle hesaplanır :cite:`Schulman.Moritz.Levine.ea.2016`. :numref:`sec_actorcritic` içindeki `td_weight` ters sırayı kullanmıştı; çünkü orada aktörün ağırlığı tamamen eleştirmene dayanan tek adımlı TD hatasıydı. $\lambda = 0.95$ değerinde avantaj çoğunlukla yığının kendi örneklenmiş ödüllerinden oluşur ve eleştirmene çok az dayanır; bu nedenle sıralama bu kısmın hiçbir sonucunu değiştirmez ve biz makaleyi izleriz.

<!--en:fc2afe82-->
### Gerçekleştirim

<!--en:0502771f-->
:numref:`sec_actorcritic` içindeki CartPole kurulumunu koruyoruz. Etmen, :numref:`sec_deeprl` içindeki `ActorCritic.mlp(4, 2)` yapısıdır: her biri 64 tanh birimli tek bir gizli katmana ve $10^{-2}$ öğrenme oranlı kendi Adam optimize edicisine sahip bir politika ağı ve bir değer ağı. Her güncelleme sekiz epizotluk bir yığın toplar ve eleştirmen bunun üzerinde `critic_steps = 20` regresyon geçişi yapar. Üç hiperparametre yenidir: aktörün her yığın üzerindeki `num_epochs = 20` geçişi, bandın `epsilon_clip = 0.2` yarı genişliği ve `entropy_coef = 0.01` entropi ağırlığı. Yirmi geçiş, RL Baselines3 Zoo'nun da CartPole ayarıdır :cite:`Raffin.Hill.Gleave.ea.2021`, ancak oradaki öğrenme oranı bizimkinden on kat küçük olan $10^{-3}$ değeridir. Bizim oranımızda her geçiş politikayı uzağa taşır; bu da eğitimi hızlandırır ve kırpmanın önem kazandığı ayardır; aşağıdaki ablasyon onsuz ne olduğunu gösterir.

<!--en:7d59fd5a-->
Örnek başına amaç, güncellemeye bir fonksiyon olarak geçirilir. `clipped_surrogate` :eqref:`eq_ppo_clip` ifadesidir ve yalnızca $\rho_t \hat{A}_t$ teriminden oluşan `plain_surrogate` aşağıdaki ablasyona hizmet eder; her ikisi de yalnızca ilkinin kullandığı $\epsilon_{\textrm{clip}}$ bant yarı genişliğini alır.

<!--en:2f629dc2-->
`ppo_epochs`, bir yığının durumlarını ve eylemlerini yeniden kullanımdan önce dondurulan iki nicelikle birlikte alır: avantajlar ve toplayıcı politikanın log-olasılıkları `logp_old`. Negatif ortalama vekil amaç eksi entropi bonusu üzerinde aktörün `opt_pi` optimize edicisinin `num_epochs` adımını atar. Entropi her durumda dağılımın tamamına ihtiyaç duyduğundan, güncelleme tüm eylemler üzerinde log-softmax değerini bir kez hesaplar ve $\log\pi_\theta(a_t \mid s_t)$ değerini oradan okur. Her geçişten önce bir tanılama satırı kaydeder: bandın dışındaki oranların kesri, $\log\pi_{\theta_{\textrm{old}}}-\log\pi_\theta$ örneklem ortalaması ve ortalama entropi. İkinci sayıya *yaklaşık KL* denir: sonlu bir yığın üzerinde negatif çıkabilse de eski politika altındaki beklentisi ziyaret edilen durumlardaki $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$ ıraksamasıdır. Satır geçişten önce kaydedildiği için ilk satır her zaman sıfır, sıfır ve eski politikanın entropisidir.

<!--en:cbb82714-->
`ppo_epochs`, gerçek satırların bir maskesini de döndüren `d2l.padded` (:numref:`sec_utils`) ile yığını bir kova uzunluğuna doldurur; `_ppo_step` doldurulan satırları her ortalamanın dışında bırakır, böylece derlenmiş adım farklı uzunluktaki yığınlar arasında yeniden kullanılır. Vekil amaç derlenmiş adımın durağan bir argümanıdır; bu nedenle iki vekil amaçtan her biri bir kez derlenir. Tanılamalar tüm geçişler tamamlanana dek aygıtta kalır.

<!--en:7545b5cc-->
Eğitim döngüsü, tekil aktör adımının yerini `ppo_epochs` fonksiyonunun aldığı ve avantajların eleştirmenin geçişlerinden önce hesaplandığı :numref:`sec_actorcritic` içindeki aktör-eleştirmen döngüsüdür. `rollout`, sekiz epizodu bir `Batch` içine oynar. Döngü ardından `Batch.gae` ve mevcut eleştirmenle avantajları hesaplar ve `standardize` ile yığın üzerinde standartlaştırır. Ayrıca verilen durum ve eylemler için $\log \pi(a \mid s)$ değerini bir NumPy dizisi olarak döndüren `log_prob_np` ile `logp_old` değerini okur. Sonrasında eleştirmen, :numref:`sec_actorcritic` içindeki `Batch.lambda_return` ve :numref:`sec_deeprl` içindeki `fit_value` ile $\lambda$-getiri hedefine doğru regresyon geçişlerini yapar ve son olarak aktör kendi geçişlerini yapar. Her güncelleme şimdiye kadar harcanan ortam adımlarını ve yığının ortalama getirisini üretir. Her yığının tanılamaları çağıranın dışarıdan verdiği bir `diag` listesine gider; `CLIPPED`, `KL` ve `ENTROPY` bunun üç sütununu adlandırır.

<!--en:41160d5f-->
### Ortam Adımlarına Karşı Yeniden Kullanım

<!--en:6d439b61-->
Yeniden kullanım kaç ortam adımı kazandırır? Kırpılmış PPO'yu yığın başına bir, dört ve yirmi geçişle, her biri sekiz tohum üzerinde eğitir, her çalıştırmayı 50 000 ortam adımı harcadığında durdurur ve yığının ortalama getirisini şimdiye dek harcanan adımlara karşı çizeriz. Tek geçişte her oran bire eşittir ve kırpma hiç devreye girmez; dolayısıyla bu kol, entropi bonuslu, gradyan üst sınırı olmayan ve avantajları eleştirmenin geçişlerinden önce hesaplanan :numref:`sec_actorcritic` içindeki $\lambda$ taramasına yakındır. Orada olduğu gibi `d2l.on_grid`, her çalıştırmayı ortak bir adım ızgarasına yerleştirir. Bu çalıştırmalar tanılamaya ihtiyaç duymadığından her birine boş bir liste verilir.

<!--en:9fc59f93-->
`reuse` içindeki ara değerlenmiş getiri eğrilerini `grid` karşısında çizmek, yığın yeniden kullanımının daha az ortam etkileşimi karşılığında ek gradyan geçişlerini nasıl takas ettiğini gösterir:

<!--en:6af2adfb-->
Her yığını dört dönem boyunca yeniden kullanmak, tek dönemin ihtiyaç duyduğu ortam adımlarının yaklaşık yarısında (50 000 veya daha fazlasına karşılık kabaca 25 000 adımda) ve güncellemelerin yaklaşık yarısında tavana ulaşır; 50 000 adımlık bütçe içinde tek dönemli ortanca tavanın hemen altında kalır. Yirmi döneme çıkmak buna kıyasla çok az şey değiştirir ve kırpılmış hiçbir çalıştırma çökmez. Kazanç yığından gelir: birkaç bin adımlık bir yığın tek bir gradyan adımının çıkarabileceğinden daha fazla bilgi barındırır ve kırpma, optimize edicinin herhangi bir eylem olasılığını çok uzağa taşımadan birkaç adım atmasına olanak tanır.

<!--en:3dd76ef9-->
### Kırpma Ablasyonu

<!--en:fdb1b83a-->
Kazancın büyük kısmını toplamak için dört geçiş yeterlidir; bizim öğrenme oranımızda yirmi geçiş politikayı tek bir yığın içinde çok uzağa taşır. Orada kırpma fark yaratır mı? Kırpma açıkken aynı sekiz tohum üzerinde yirmi dönemli PPO'yu eğitir, eğitilmiş etmenleri sonraki denetimler için ve tam tanılamaları da bir sonraki alt kısım için saklarız:

<!--en:41a32367-->
Ardından vekil amacın kırpılmamış olması dışında her satırı özdeş olan kontrol kolunu çalıştırırız. Daha sonra her kolun tanılamaları (tohum, güncelleme, dönem, sütun) biçimine yeniden şekillendirilir:

<!--en:c32d54b3-->
Her çalıştırmayı iki ölçüt özetler. Bir çalıştırmanın yığın getirisi ilk kez 475'e ulaştıktan sonra bir daha maksimumun yarısı olan 250'nin altına hiç düşmezse o çalıştırma görevi *korur*. Son on güncellemesinin ortalaması 100 getirisinin altında kalırsa çalıştırma *ölü* biter:

<!--en:be8536fd-->
Tüm güncellemeler boyunca `r[:, :, 1]` yığın getirisi yörüngelerini çizmek,
`'clipped (PPO)'` kolunun kararlı platosunu
`'no clip'` kolunun çöküşüyle karşılaştırır:

<!--en:32c47d5b-->
Yirmi dönemde ve $10^{-2}$ öğrenme oranında kırpılmış her tohum tavana ulaşır ve onu korur. Kırpma olmadan neredeyse hiçbir tohum onu koruyamaz ve bazıları ölü biter. Not defteri dışındaki 64 tohum üzerinde yirmi çalıştırmadan yaklaşık biri görevi korur ve yaklaşık yarısı ölü biter; bunların çoğu arabanın her adımda aynı yöne itildiği bir epizodun uzunluğu olan yaklaşık 9 getirisinde kalır. Sekiz tohum bu oranları güvenilir biçimde göstermek için çok azdır ve yukarıda yazdırılan ölü çalıştırma sayısı yarının oldukça altında kalabilir. Tekrarlanan kırpılmamış geçişler politikayı doyuma sürükler; orada iki eylemli örnekte olduğu gibi seçilen eylemin log-olasılığının gradyanı küçüktür; sonraki yığınları doyuma ulaşmış politika toplar ve gidişatı tersine çevirecek eylemleri nadiren içerir. PPO makalesinin kendi ablasyonu da aynı sonucu buldu: ne kırpma ne de ceza içeren türevi, sınananların tümü arasında en kötüsü oldu :cite:`Schulman.Wolski.Dhariwal.ea.2017`. Kırpmayı zorunlu kılan şey büyük öğrenme oranıdır. On kat daha küçük olan $10^{-3}$ aktör öğrenme oranında kırpılmamış PPO on tohumun hiçbirinde artık çökmez ve tavana kırpılmış PPO kadar hızlı ulaşır; $3 \times 10^{-4}$ oranında ise kırpma neredeyse hiç devreye girmez. Ancak her iki oran da bizimkinden daha yavaştır: buradaki yaklaşık 24 000 adıma karşılık tavana ulaşmak için yaklaşık 35 000 ila 40 000 ve yaklaşık 85 000 ila 90 000 adıma ihtiyaç duyarlar. Büyük oran eğitimi hızlandırır, kırpma ise büyük oranı güvenli kılar.

<!--en:c01734a1-->
Kırpma ne sıklıkla devreye girer? Her güncelleme her örneği dönem başına bir kez denetler ve ilk dönem her örnek için $\rho_t=1$ ile başlar. Dönem başına tüm denetimlerin bant dışında kalan kesrini ve her yığının son dönemindeki aynı kesri raporluyoruz:

<!--en:6abcccf9-->
Kırpılmış çalıştırmalarda her iki sayım da yirmide bir denetim civarındadır. Kırpılmamış kontrol kolunda ise oranlar bandın dışına birkaç kat daha sık ve bir yığının son döneminde ortalamadan daha sık çıkar; çünkü hiçbir şey her geçişte daha uzağa gitmelerini durdurmaz.

<!--en:b26fa1a6-->
### Eğitim Tanılamaları

<!--en:3da49be1-->
:numref:`sec_deeprl` içinde bir politika gradyanı kaybının değerinin ilerleme hakkında hiçbir şey söylemediği gösterilmişti: getiri 20'den 500'e tırmanırken kayıp sıfır yakınında kalır. İzlenmeye değer olanlar güncellemenin kendisinin ölçümleridir ve `diag` her çalıştırma, tohum, güncelleme ve dönem için bunları zaten tutar. Önce güncellemeler üzerinden ortalama alır ve tek bir yığının yirmi dönemine bakarız:

<!--en:dbdf75bd-->
Bir yığın içinde bandın dışındaki kesir, her oranın bire eşit olduğu ilk dönemde tam olarak sıfırdır. Beşinci veya altıncı dönem civarında bir zirveye yükselir ve yirminci döneme gelindiğinde zirvenin yaklaşık yarısına düşer. Bu düşüş tek taraflı minimumdan kaynaklanır. Oranı kaybeden taraftan bandın dışına çıkan bir örneklem kırpılmamış teriminin oranı geri çeken gradyanını korurken, kazanan taraftan bandı geçen bir örneklem sıfır gradyan alır ve olduğu yerde kalır. Yaklaşık KL de aynı şekle sahiptir ve yaklaşık on kat daha küçüktür; hücre zirve değerini yazdırır. Kırpma olmadan ıraksama her geçişte büyümeyi sürdürür ve bir yığının son döneminde tipik olarak kırpılmış çalıştırmanın onlarca katına ulaşır.

<!--en:262361be-->
Güncellemeler boyunca kırpılmış politikaların entropisi, ne kadar kararlı hale geldiklerini anlatır:

<!--en:a69a026a-->
Kırpılmış çalıştırmaların entropisi yaklaşık $0.65$ nat düzeyinden yaklaşık $0.25$ düzeyine düşer: politika öğrendikçe daha kararlı hale gelir ve entropi bonusu bunu durdurmadan yavaşlatır. Kırpılmamış çalıştırmalar entropilerini çok daha hızlı kaybeder; bu da ölen çalıştırmaları sonlandıran doyumdur.

<!--en:6b2ba619-->
Özet kesirler oranların nasıl dağıldığını gizler. Bir yığın içindeki sürüklenmenin en büyük olduğu eğitimin başında özdeş iki yeni etmen alır, ikisine de aynı dondurulmuş avantajlara ve log-olasılıklara sahip aynı yığını verir ve her geçişten sonra her oranı okuyarak birinde kırpma açık, diğerinde kapalı halde yirmi geçiş yaparız. Üçüncü bir ikiz olan `collector` yığını toplar ve her oranın eski politikası olarak olduğu gibi kalır:

<!--en:df3e4797-->
`d2l.plot_hist` (:numref:`sec_utils`), son geçişten sonra iki oran kümesinin histogramlarını üst üste bindirir ve bant kenarlarını kesikli çizgilerle işaretler:

<!--en:922a4952-->
Yirmi geçişten sonra kırpılmış etmenin oranları birin yakınında kalır ve küçük bir azınlık kesikli bant kenarlarının ötesine geçer. Kırpılmamış oranlar ise sıfır yakınında yığılır ve diğerlerinin çoğu bandın çok üzerinde, yaklaşık iki veya üçe kadar uzanır. İki veya üçlük bir oran, yeni başlatılmış politikanın ikide bir ya da üçte bir olasılıkla seçtiği ve yeni politikanın neredeyse her zaman seçtiği bir eylem için $1/\pi_{\theta_{\textrm{old}}}(a)$ değeridir; sıfır yakınındaki bir oran ise diğer eyleme aittir. Yeniden ağırlıklandırılmış böyle bir yığın hâlâ ne kadar değer taşır? $n$ önem ağırlığının *etkin örneklem büyüklüğü* bunu yanıtlar: $\bar{w}_j$, $j$ adımının oranının yığının tüm oranlarının toplamına bölümü olmak üzere $N_{\textrm{eff}} = 1 / \sum_j \bar{w}_j^2$. Tüm ağırlıklar eşit olduğunda $n$ değerine, tek bir ağırlık baskın çıktığında ise bire eşittir.

<!--en:9aa572a9-->
Kırpma ile ağırlıklar yirminci döneme kadar neredeyse eşit kalır. Kırpma olmadan etkin örneklem büyüklüğü kırpılmış kolunkinin oldukça altına, yığının yaklaşık yarısına düşer. Doyum bu değeri açıklar. Yeni politikanın bir $a^*(s)$ eylemini kesin olarak seçtiğini varsayın. Bu durumda $s$ durumundaki bir örneklem, eylemi $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ olasılıkla gerçekleşen $a^*$ ise $1/\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ ağırlığını, aksi halde sıfır ağırlığını alır. Ortalama ağırlık bir ve karesel ağırlık ortalaması $1/\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ olduğundan, yığın büyüdükçe $N_{\textrm{eff}}/n$ oranı ziyaret edilen durumlar üzerinde $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ değerlerinin harmonik ortalamasına yaklaşır. İki eylem üzerinde neredeyse tekdüze olan yeni başlatılmış bir politika için bu değer yaklaşık ikide birdir. Bunu denetlemek için yalnızca örneklenen eylemin değil tüm eylemlerin olasılıklarına ihtiyacımız vardır; `action_probs` bunları bir NumPy dizisi olarak döndürür ve eğitilmemiş ikiz `collector` toplayıcı politikadır.

<!--en:454a9610-->
`action_probs`, politikayı `act` metodunun kullandığı derlenmiş ileri geçiş olan `d2l.forward_np` (:numref:`sec_utils`) üzerinden çalıştırır.

<!--en:baf909fd-->
Kırpılmamış politika belirlenimci olmaya yakındır ve harmonik ortalama, politika tam anlamıyla belirlenimci olmadığı için kırpılmamış kolun etkin örneklem büyüklüğünün biraz altında, yaklaşık onda birlik bir komşuluğunda yer alır. Etkin örneklem büyüklüğü ağırlıkların ne kadar dengeli yayıldığını ölçer; avantajları ve yeni politikanın ziyaret edeceği durumları yok sayar, dolayısıyla ıraksamanın ve kırpma kesrinin yerini almak yerine onları tamamlar.

<!--en:45a39582-->
Son olarak, örnekleme gürültüsünü ortadan kaldırmak üzere en olası eylemi açgözlü biçimde seçen eğitilmiş bir kırpılmış etmen, zaman sınırına dek çubuğu dengede tutmalıdır:

<!--en:dd9691d3-->
### Vektörleştirilmiş Veri Toplama ve Mini Yığınlar

<!--en:1f63cb11-->
Döngümüz tek bir ortamda tam epizotlar oynar ve tam yığın geçişleri yapar. `cleanrl/ppo.py` :cite:`Huang.Dossa.Ye.ea.2022` gibi üretim gerçekleştirimleri ise ortamın $N$ kopyasını sabit bir $T$ ufku boyunca paralel adımlayarak $N\times T$ boyutunda bir geçiş dikdörtgeni üretir ve dikdörtgenin kenarında hâlâ devam eden her epizodu keser. Kesim noktasında eleştirmen, kaydedilmemiş geleceğin değerini sağlar; bu, :numref:`sec_deeprl` içinde CartPole'un zaman sınırında kullanılan özyüklemenin aynısıdır. Eğitilmiş etmenle sekiz ortamda 32 adımlık böyle bir dikdörtgen topluyoruz:

<!--en:59b6352b-->
Eğitilmiş etmen 32 adım içinde düşmez; dolayısıyla sekiz yörüngenin tamamı kesim noktasında biter ve değerleri sonsuza dek dengede tutmanın iskontolu değeri olan $1/(1-\gamma)=100$ yakınındadır. Özyükleme olmasaydı GAE her kesimi bir düşüş olarak ele alır ve ondan önceki son eylemlere büyük negatif avantajlar verirdi. Gymnasium'un vektör ortamları biten bir epizodu kendi başlarına yeniden de başlatır: bir epizot bittikten sonraki adım, sıfır ödülle yeni bir epizodun ilk gözlemini döndürür ve eylemi yok sayar; bu yüzden gerçekleştirimler o adımı avantajların ve kaybın dışına maskeler. Son olarak üretim kodu, dikdörtgeni karıştırarak mini yığınlara böler ve üzerlerinde tipik olarak dört olmak üzere birkaç dönem çalıştırır; böylece her oran yirmi yerine dört kez denetlenir, daha küçük adımlar daha az bellek gerektirir ve gradyan gürültüsü ekler. Alıştırma :exref:`ex_ppo-standard-recipe` bu döngüyü kurar.

<!--en:51d036ab-->
Vektörleştirilmiş veri toplama bir örneğin maliyetini de değiştirir. Bu bölüm ortam adımlarını sayar, çünkü bir robot kolunda her adım gerçektir. GPU üzerinde çalışan bir fizik benzetici ise bir robotun binlerce kopyasını aynı anda adımlar :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`; böylece binlerce ortam genişliğinde bir dikdörtgen saniyenin kesri içinde gelir ve önem taşıyan maliyet duvar saati süresidir. Çok büyük bir yığın az sayıdaki güncellemelerinin her birini isabetli kıldığı için PPO bu rejime uygundur. Politikanın gerçek makineye aktarılabilmesi için benzetici parametrelerinin rastgeleleştirildiği *alan rastgeleleştirmesi* :cite:`Tobin.Fong.Ray.ea.2017` uygulamasıyla, bacaklı robotlar birkaç dakikalık eğitimde yürümeyi öğrenir :cite:`Rudin.Hoeller.Reist.ea.2022`. Sonraki kısımların yöntemleri çok daha az adıma ihtiyaç duysa da PPO'nun bu alanda varsayılan yöntem olarak kalmasının nedeni budur. Diğer yöntemler adımlar gerçek olduğunda kazanır.

<!--en:d1d23f16-->
PPO bir etmenin her yığın üzerinde birkaç adım atmasına olanak tanır ve CartPole üzerinde dört dönem, tek dönemin ortam adımlarının yarısında tavana ulaşır. Kırpması her adımın eylem olasılıklarını ne kadar uzağa taşıyacağını sınırlar, ancak varış noktasını değil yolu sınırlar. Kırpılmış çalıştırmaların entropisi yine de $0.65$ düzeyinden $0.25$ nat düzeyine düşer; çünkü amaç hâlâ optimumu neredeyse belirlenimci olan küçük entropi bonuslu getiridir. :numref:`sec_regularized` ise bunun yerine amacı değiştirir: politikayı sabit bir referansın yakınında tutar ve böylece yalnızca yolu değil optimumu da hareket ettirir.

<!--en:30ac03ff-->
## Özet

<!--en:b1def804-->
Binlerce ortam adımından oluşan politika içi bir yığın birden fazla gradyan adımını beslemelidir, ancak parametre uzayındaki eşit adımlar bir politikayı çok farklı miktarlarda değiştirebilir. Önem örneklemesi yeni bir politikayı eski veriler üzerinde tam olarak, ancak epizot uzunluğuyla birlikte üstel büyüyen bir varyansla değerlendirir; adım başına tek bir oranı tutmak bu büyümeyi ortadan kaldırır ve bunun yerine yeni politikanın eylemlerini eski politikanın durumlarında değerlendirir. Başarım farkı lemması bu yerine koymanın vekil amacın tek hatası olduğunu gösterir ve TRPO eski ile yeni eylem dağılımları arasındaki ıraksamayı kısıtlayarak bu hatayı sınırlar. PPO ise oranı birin etrafındaki bir bandın dışına çıktığında her örneğin amaca katkısını kırpar ve birkaç dönemin her yığını yeniden kullanmasına olanak tanır: CartPole üzerinde dört dönem, tek dönemin ortam adımlarının yaklaşık yarısında tavana ulaşır ve kırpma büyük bir öğrenme oranının politikayı çökertmesini önler. Kırpma kesri, yaklaşık KL, entropi ve oranların etkin örneklem büyüklüğü, her güncellemenin politikayı ne kadar uzağa taşıdığını gösterir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:8b65e204-->
1. **Tek bir logit için adım sınırları.** ● :numref:`fig_rl-policy-vs-parameter`
   içindeki iki eylemli $\pi_\theta(a{=}1) = \sigma(\theta)$ politikasını ve bir
   $\theta \to \theta + \Delta$ güncellemesini sınırlamanın üç yolunu ele alın:
   ıraksama üzerinde bir güven bölgesi, PPO kırpması ve $|\Delta|$ üzerinde bir
   üst sınır.
    1. $D_{\textrm{KL}}\big(\pi_\theta \Vert \pi_{\theta+\Delta}\big)$
       ıraksamasını $\Delta$ cinsinden ikinci mertebeye kadar açın ve
       $\frac{1}{2}\sigma'(\theta)\,\Delta^2$ değerine eşit olduğunu gösterin.
       Şekilde çizilen $\theta = 0$ ve $\theta = 6$ başlangıçlı, $\Delta = 2$
       büyüklüğündeki iki güncellemenin tam ıraksamasını hesaplayın. Bunlardan
       hangisi $\Delta_{\textrm{KL}} = 0.02$ olan bir güven bölgesinin içinde
       kalır?
    1. Bu güven bölgesinin $\theta = 0$ ve $\theta = 6$ noktalarında izin
       verdiği en büyük $|\Delta|$ değerini bulmak için ikinci mertebe biçimi
       kullanın. $\theta = 6$ noktasında her yönde birer tane olmak üzere bu
       büyüklükteki iki adımın tam ıraksamasını hesaplayın. İkinci mertebe biçim
       orada neden $\theta = 0$ noktasına göre çok daha az doğrudur?
    1. Şimdi pozitif avantajlı tek bir örnek için adımı $\epsilon_{\textrm{clip}} = 0.2$
       ile :eqref:`eq_ppo_clip` içindeki kırpmanın sınırlamasına izin verin.
       Güncelleme örneklenen eylemin olasılığını artırır; dolayısıyla örneklem
       $a = 1$ olduğunda $\Delta > 0$ ve $a = 2$ olduğunda $\Delta < 0$ olur.
       $\theta = 0$ ve $\theta = 6$ noktalarında her iki eylem için kırpılmış
       amacın artmayı sürdürdüğü en büyük $|\Delta|$ değerini bulun.
    1. Üç sınırdan hangisi politikanın $\theta$ parametresine duyarsız olduğu
       yerde büyük, duyarlı olduğu yerde ise yalnızca küçük parametre adımlarına
       izin verir? $\theta = 6$ noktasında hangi örneklenen eylem için kırpma
       güven bölgesinden daha gevşek, hangisi için daha sıkıdır?
   :exlabel:`ex_ppo-step-limits`

<!--en:36fddde2-->
1. **Oranların patlayan çarpımı.** Durumu yok sayan bir politika
   $\pi_{\theta_{\textrm{old}}}$ ile epizotlar toplar ve veriler $\pi_\theta$
   politikasını değerlendirmek için kullanılır. $T$ adımlı bir epizodun
   :eqref:`eq_traj_ratio` yörünge oranı için $W_T$ yazın.
    1. Eski politika altında $\chi^2 = \sum_a \big(\pi_\theta(a) - \pi_{\theta_{\textrm{old}}}(a)\big)^2 / \pi_{\theta_{\textrm{old}}}(a)$
       olmak üzere $\mathbb{E}[W_T] = 1$ ve $\textrm{Var}[W_T] = (1 + \chi^2)^T - 1$
       olduğunu gösterin. $\pi_{\theta_{\textrm{old}}} = (0.5, 0.5)$ ve
       $\pi_\theta = (0.6, 0.4)$ için metindeki $1.04^T - 1$ değerini doğrulayın.
    1. Epizot sayısı $n$ büyüdükçe $W_T$ ağırlıklarının etkin örneklem büyüklüğü
       $n / \mathbb{E}[W_T^2]$ değerine yaklaşır. (a) şıkkındaki iki politika
       için $T = 200$ değerinde bu limit hangi $n$ için bire eşittir? Bu sayıda
       epizottan oluşan bir yığının benzetimini yapın (bir epizotta $a = 1$ olan
       adım sayısı binom dağılımlıdır) ve etkin örneklem büyüklüğünü hesaplayın.
       Yığın neden limitten çok daha büyük bir etkin örneklem büyüklüğü bildirir?
       İkisinden hangisi önem ağırlıklı tahminin varyansını betimler?
    1. :eqref:`eq_surrogate` adım başına vekil amacı her adımı tek bir $\rho_t$
       oranıyla ağırlıklandırır. Burada bu ağırlığın varyansı nedir ve
       :eqref:`eq_surrogate` içindeki hangi yaklaşıklık onu $T$ değerinden
       bağımsız kılar?
   :exlabel:`ex_ppo-exploding-product`

<!--en:2acf163f-->
1. **Tanılamaların neyi tahmin ettiği.** ● Bir $s$ durumunu sabitleyin,
   $a \sim \pi_{\theta_{\textrm{old}}}(\cdot \mid s)$ çekin ve
   $\rho = \pi_\theta(a \mid s) / \pi_{\theta_{\textrm{old}}}(a \mid s)$ tanımlayın.
    1. `ppo_epochs` fonksiyonunun yaklaşık KL ölçümü yığın üzerinden
       $k_1 = -\log \rho$ ortalamasını alır.
       $\mathbb{E}[k_1] = D_{\textrm{KL}}\big(\pi_{\theta_{\textrm{old}}}(\cdot \mid s) \Vert \pi_\theta(\cdot \mid s)\big)$
       olduğunu gösterin. Ardından $k_3 = (\rho - 1) - \log \rho$ ifadesinin aynı
       beklentiye sahip olduğunu ve her örnek için negatif olmadığını
       gösterin. Her iki tahmin ediciyi $\rho - 1$ cinsinden ikinci mertebeye
       kadar açın. Politika az değiştiğinde $k_3$ neden $k_1$ tahmin edicisinden
       çok daha küçük bir varyansa sahiptir? `cleanrl/ppo.py` her ikisini de
       kaydeder.
    1. :exref:`ex_ppo-exploding-product` probleminin (b) şıkkı, $\mathbb{E}[w] = 1$
       koşulunu sağlayan $n$ bağımsız $w$ ağırlığının etkin örneklem
       büyüklüğünün $n / \mathbb{E}[w^2]$ limitini kullanır. Büyük sayılar
       yasasıyla bu limiti türetin. Ardından $\mathbb{E}[\rho^2] = 1 + \chi^2$
       olduğunu ve böylece $\rho$ ağırlıklarının etkin örneklem büyüklüğünün $n$
       sayısına bölümünün $1 / (1 + \chi^2)$ değerine yaklaştığını gösterin;
       burada

       $$\chi^2 = \sum_a \frac{\big(\pi_\theta(a \mid s) - \pi_{\theta_{\textrm{old}}}(a \mid s)\big)^2}{\pi_{\theta_{\textrm{old}}}(a \mid s)}.$$

       Politika değişiminde ikinci mertebeye kadar $\chi^2 \approx 2 D_{\textrm{KL}}$
       olduğunu gösterin.
    1. Durumlar bir yığından çekildiğinde $\chi^2$, ziyaret edilen durumlar
       üzerindeki ortalaması haline gelir. :numref:`subsec_ppo_diagnostics`
       içindeki iki `ess[name][-1]` kesri hangi $\chi^2$ değerlerine karşılık
       gelir? (b) şıkkındaki ikinci mertebe bağıntı her biri için hangi yaklaşık
       KL değerini öngörür? Her öngörüyü aynı oranların $k_1$ tahminiyle, yani
       her `arm` için `(-np.log(rhos[arm][-1])).mean()` değeriyle karşılaştırın.
       İkinci mertebe bağıntı hangi etmen için başarısız olur? Politika
       değişiminin büyüklüğü dışında, politikanın üzerinde eğitildiği yığının ta
       kendisinde ölçülen oranlar (b) şıkkındaki hangi varsayımı ihlal eder?

   *John Schulman,
   [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html),
   $k_1$ ve $k_3$ tahmin edicilerinden uyarlanmıştır.*
   :exlabel:`ex_ppo-diagnostics-estimate`

<!--en:19bf5cb7-->
1. [code] **KL erken durdurma.** ● Kırpmanın yanı sıra bir gerçekleştirim,
   politika yeterince uzağa hareket ettiğinde yığını yeniden kullanmayı
   durdurabilir. Spinning Up'ın PPO gerçekleştirimi her geçişten önce yaklaşık
   KL değerini hesaplar ve bu değer varsayılan olarak $0.01$ olan `target_kl`
   değerinin $1.5$ katını aştığında yığın üzerindeki geçişleri sonlandırır.
    1. `train_ppo` içindeki `ppo_epochs` çağrısını, :numref:`subsec_ppo_diagnostics`
       içinde `rhos` toplayan döngünün yaptığı gibi tekil geçişlerden oluşan bir
       `ppo_epochs(..., 1, ...)` döngüsüyle değiştirin. Her geçişten önce
       `log_prob_np` üzerinden yaklaşık KL değerini hesaplayın ve durdurma
       kuralını uygulayın. Her yığın üzerinde harcanan geçiş sayısını kaydedin.
    1. Kırpılmamış türevi erken durdurmayla ablasyonun sekiz tohumu üzerinde
       çalıştırın. Durdurma kuralı tek başına çöküşü önler mi? Yığın başına
       geçiş sayısı eğitim boyunca nasıl değişir?
    1. Kırpılmış türevi de erken durdurmayla çalıştırın. Bu çalıştırmada bir
       yığının politika değişimini iki mekanizmadan hangisi sınırlar? Bu yanıt,
       kırpmayı bir güven bölgesi olarak betimlemek hakkında ne söyler?

   *Joshua Achiam,
   [Spinning Up in Deep RL](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py),
   PPO gerçekleştirimi, `target_kl` üzerinde erken durdurmadan uyarlanmıştır.*

<!--en:9216e3f5-->
1. [code] **Standart tarif.** ●● :numref:`subsec_ppo_vectorized` içinde açıklanan
   döngüyü kurun: güncelleme başına 32 adım ilerletilen bir
   `gym.vector.SyncVectorEnv` içinde sekiz ortam, her kesim noktasında
   eleştirmenin değeri kullanılarak ve otomatik sıfırlama adımı maskelenerek
   $32 \times 8$ dikdörtgeni üzerinde GAE, ardından dikdörtgen üzerinde 64'lük
   karıştırılmış mini yığınlarla dört dönem; her mini yığın kendi
   standartlaştırılmış avantajlarıyla bir `ppo_epochs` geçişi ve dönemlerden
   önce hesaplanan $\lambda$-getiri hedefine doğru bir `fit_value` adımı atsın.
   Her iki ağ için $10^{-3}$ öğrenme oranı kullanın.
    1. Üç tohum eğitin ve tamamlanan son sekiz epizodun ortalaması en az 475
       olana dek harcanan ortam adımlarını kaydedin. Doğru bir gerçekleştirim
       çoğu tohumda 35 000 ile 55 000 arasında olmak üzere yaklaşık 45 000 adıma
       ihtiyaç duyar: bu, :numref:`subsec_ppo_reuse` içindeki yeniden kullanım
       deneyinin yaklaşık 25 000 adıma ihtiyaç duyan dört dönemli kolundan daha
       fazladır.
    1. Eleştirmenin öğrenme oranını döngümüzün oranı olan $10^{-2}$ değerine
       yükseltin ve aktörünkini $10^{-3}$ değerinde tutun. Doğru bir
       gerçekleştirim artık yeniden kullanım deneyinin tüm kollarından daha az
       olacak biçimde yaklaşık 15 000 ila 20 000 adımda 475 değerine ulaşır.
       (a) şıkkındaki çalıştırmayı hangi ağ sınırlamıştır? Vektörleştirme veya
       mini yığınlar olmadan aynı iki orandaki döngümüz yaklaşık 35 000 ila
       40 000 adıma ihtiyaç duyar. Kısa dikdörtgenler ortam adımı başına
       politikanın ne sıklıkla güncellendiği konusunda neyi değiştirir?
    1. Otomatik sıfırlama adımındaki maskeyi kaldırın. Çalıştırma hâlâ öğreniyor
       mu? Maskesiz sürüm eleştirmenin hedeflerine hangi geçişleri ekler ve
       CartPole bunları neden neredeyse hiç fark etmez?
   :exlabel:`ex_ppo-standard-recipe`

<!--en:b65e1265-->
1. **Monoton iyileştirme sınırı.** ●● Bu problem, :citet:`Schulman.Levine.Abbeel.ea.2015`
   tarafından verilen eşleştirme argümanıyla :eqref:`eq_trpo_bound` sınırını
   türetir. $\gamma < 1$ olan sonsuz ufuklu bir görev alın ve
   $\pi = \pi_{\theta_{\textrm{old}}}$, $\tilde{\pi} = \pi_\theta$,
   $A = A^{\textrm{old}}$ ile $\bar{A}(s) = \sum_a \tilde{\pi}(a \mid s)\, A(s, a)$
   yazın. Toplam değişim uzaklığı
   $D_{\textrm{TV}}(p, q) = \frac{1}{2} \sum_a |p(a) - q(a)|$ ile
   $\Delta_{\textrm{TV}} = \max_s D_{\textrm{TV}}\big(\pi(\cdot \mid s), \tilde{\pi}(\cdot \mid s)\big)$
   olsun.
    1. :eqref:`eq_perf_diff` üzerinden
       $J(\theta) - J(\theta_{\textrm{old}}) = \sum_t \gamma^t \mathbb{E}_{s_t \sim \tilde{\pi}}\big[\bar{A}(s_t)\big]$
       olduğunu ve :eqref:`eq_pop_surrogate` anakütle vekilinin
       $\bar{L}(\theta) = \sum_t \gamma^t \mathbb{E}_{s_t \sim \pi}\big[\bar{A}(s_t)\big]$
       olduğunu gösterin; burada $s_t \sim \pi$, $\pi$ altında $t$ anındaki durum
       dağılımını gösterir.
    1. Toplam değişim uzaklığı $\Delta_{\textrm{TV}}$ olan iki dağılım
       eşleştirilebilir: marjinalleri $\pi(\cdot \mid s)$ ve
       $\tilde{\pi}(\cdot \mid s)$ olan ve altında her durumda
       $P(a \neq \tilde{a}) \leq \Delta_{\textrm{TV}}$ sağlanan bir $(a, \tilde{a})$
       bileşik dağılımı vardır. $|\bar{A}(s)| \leq 2\Delta_{\textrm{TV}} A_{\max}$
       olduğunu göstermek için $\mathbb{E}_{a \sim \pi}[A(s, a)] = 0$ eşitliğini
       kullanın.
    1. Her iki politikayı da her adımda eşleştirilmiş eylemlerle aynı başlangıç
       durumundan çalıştırın ve $m_t$, $t$ anından önce iki eylemin farklılaştığı
       adımları saysın. $m_t = 0$ olayında iki yörünge $t$ anına kadar çakışır.
       Şunu gösterin:

       $$\big|\mathbb{E}_{s_t \sim \tilde{\pi}}[\bar{A}(s_t)] - \mathbb{E}_{s_t \sim \pi}[\bar{A}(s_t)]\big| \leq 4\Delta_{\textrm{TV}} \big(1 - (1 - \Delta_{\textrm{TV}})^t\big) A_{\max}.$$
    1. Şunu elde etmek üzere $t$ üzerinden toplayın:

       $$\big|J(\theta) - J(\theta_{\textrm{old}}) - \bar{L}(\theta)\big| \leq \frac{4 \Delta_{\textrm{TV}}^2 \gamma A_{\max}}{(1-\gamma)^2},$$

       ve $D_{\textrm{TV}}^2 \leq D_{\textrm{KL}}$ eşitsizliğiyle ispatı tamamlayın.
    1. $\gamma = 0.99$ değerinde $4\gamma / (1-\gamma)^2$ katsayısını hesaplayın.
       $\bar{L}(\theta) \leq 2\Delta_{\textrm{TV}} A_{\max} / (1-\gamma)$ olduğunu
       göstermek için (b) şıkkını kullanın. Pinsker eşitsizliği
       $D_{\textrm{KL}} \geq 2 D_{\textrm{TV}}^2$ yardımıyla, sınırın yalnızca
       $\Delta_{\textrm{TV}} < (1-\gamma) / (4\gamma)$ olduğunda bir iyileşmeyi
       onayladığını gösterin. Bu durumda onaylanmış bir adımın $\bar{L}(\theta)$
       değeri $A_{\max}$ biriminde en fazla ne kadar büyük olabilir?
       $\Delta_{\textrm{TV}}$ üzerindeki bu sınırı, :citet:`Schulman.Levine.Abbeel.ea.2015`
       çalışmasının tüm deneylerinde kullandığı $\Delta_{\textrm{KL}} = 0.01$
       bütçesine eşit ıraksamaya sahip bir durumda Pinsker eşitsizliğinin izin
       verdiği $\sqrt{\Delta_{\textrm{KL}} / 2}$ toplam değişimiyle karşılaştırın.
   :exlabel:`ex_ppo-monotonic-bound`

<!--en:0d6f9602-->
1. [extended] **Parçalardan TRPO kurma.** ●● `train_ppo` içindeki `ppo_epochs`
   çağrısını $\Delta_{\textrm{KL}} = 0.01$ ile :eqref:`eq_trpo_constraint`
   kısıtlı problemi üzerinde tek bir TRPO güncellemesiyle
   :cite:`Schulman.Levine.Abbeel.ea.2015` değiştirin; eleştirmeni ve avantajları
   ise değiştirmeden bırakın. `ac.policy` parametrelerini tek bir düz vektör
   olarak ele alın ve toplayıcı politikanın `action_probs(ac, b.obs)` eylem
   olasılıklarını `logp_old` ile birlikte dondurun.
    1. $\theta_{\textrm{old}}$ noktasında :eqref:`eq_surrogate` vekilinin
       $\mathbf{g}$ gradyanını hesaplayın. Yığının durumları üzerindeki ortalama
       ıraksamanın gradyanının ikinci kez türevini alarak $\theta_{\textrm{old}}$
       noktasında $\mathbf{v}$ vektörüne uygulanan Hesse matrisi olan
       $F\mathbf{v}$ Fisher-vektör çarpımını döndüren bir fonksiyon yazın. Bunu
       gradyanın sonlu farkıyla denetleyin.
    1. On eşlenik gradyan yinelemesiyle $F\mathbf{x} = \mathbf{g}$ denklemini
       yaklaşık olarak çözün ve adımı
       $\xi = \sqrt{2\Delta_{\textrm{KL}} / \mathbf{x}^\top F \mathbf{x}}$ ile
       $\xi\mathbf{x}$ değerine ölçekleyin. Ölçülen ortalama ıraksama en çok
       $\Delta_{\textrm{KL}}$ olana ve vekil amaç artana kadar $\xi$ değerini
       yarıya indirin.
    1. Üç tohum eğitin ve bunları :numref:`subsec_ppo_ablation` içindeki
       kırpılmış çalıştırmalarla karşılaştırın: öğrenme eğrileri, her
       güncellemenin ölçülen ıraksaması ve yarıya indirme sayısı. Her yöntem
       yığın başına kaç gradyan ve Fisher-vektör hesaplaması harcar?
    1. :citet:`Engstrom.Ilyas.Santurkar.ea.2020`, kod düzeyindeki seçimleri
       eşleştirildiğinde PPO ve TRPO'nun benzer başarım gösterdiğini bulmuştur.
       Burada ikisi politika güncellemesi dışındaki tüm seçimleri paylaşır.
       Karşılaştırmanız bu bulguyla uyuşuyor mu?
   :exlabel:`ex_ppo-trpo`

<!--en:fe4caa17-->
[Tartışmalar](https://d2l.discourse.group/t/36802)

<!--en:345d6ff1-->
Güven Bölgeleri ve Yakınsal Politika Optimizasyonu<br>**parametre ve politika uzaklığı · önem örneklemesi · başarım farkı lemması · TRPO · PPO kırpması · yığın tanılamaları**

<!--en:ec0e327f-->
::: {.slide title="Tek Bir Gradyan Adımı Neden 4000 Adımlık Bir Yığını İsraf Eder?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:71c5dd2b-->
- **Yetersiz çıkarılan bilgi:** Binlerce geçiş, tek bir birinci mertebe adımın özümseyebileceğinden çok daha fazla sinyal içerir.

<!--en:e95315d2-->
- **Saf çok dönemli yeniden kullanım neden başarısız olur:** $\theta$ bir kez bile güncellendiğinde yığın daha eski bir $\pi_{\theta_{\textrm{old}}}$ politikasından gelmiş olur ve tekrarlanan korumasız geçişler eylem olasılıklarını geri döndürülemez bir çöküşe sürükler.

<!--en:e789a251-->
::: {.slide title="Parametre Uzaklığı Politika Uzaklığını Denetlemez"}

<!--en:b45158bc-->
[Politika Uzayının Geometrisi]{.kicker}

<!--en:a48e41d5-->
- İki eşit $\Delta \theta = 2$ parametre adımı altında 1 parametreli bir Bernoulli politikası $\pi_\theta(a{=}1) = \sigma(\theta) = (1 + e^{-\theta})^{-1}$ düşünün (Achiam, 2017):
  - Başlangıç $\theta = 0$ noktasında (eğim $\sigma'(0) = 0.25$): $\pi(a{=}1)$ değeri **$0.50 \to 0.88$** düzeyine sıçrar.
  - Başlangıç $\theta = 6$ noktasında (eğim $\sigma'(6) \approx 0.0025$): $\pi(a{=}1)$ değeri **$0.9975 \to 0.9997$** ile neredeyse hiç kıpırdamaz.

<!--en:d03d0cca-->
- **Doyum tuzağı:** $\theta = 6$ noktasında $\nabla_\theta \log \pi_\theta(a{=}1) = 1 - \sigma(6) \approx 0.0025$ puanı sıfıra yaklaşırken $a{=}2$ eylemi $400$ denemede yalnızca bir kez örneklenir ve politika içi öğrenicileri tuzağa düşürür.

<!--en:f1f35ab3-->
::: {.slide title="Ölçü Değişimi: Eski Veriler Üzerinde Yeni Politikaları Değerlendirme"}

<!--en:bf736773-->
[Önem Örneklemesi]{.kicker}

<!--en:0f6c722b-->
- **Fizik sadeleşmesi:** Başlangıç dağılımı $\mu_0(s_0)$ ve geçiş dinamikleri $P(s_{t+1} \mid s_t, a_t)$, $P(\tau; \theta) / P(\tau; \theta_{\textrm{old}})$ oranında tamamen sadeleşerek geriye $\prod_{t=0}^{T-1} \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\textrm{old}}}(a_t \mid s_t)}$ çarpımını bırakır.

<!--en:ba7282ef-->
::: {.slide title="Tam Yörünge Önem Ağırlıkları Neden Patlar?"}

<!--en:e2fdd1e5-->
[Ufkun Laneti]{.kicker}

<!--en:6108d254-->
- **Üstel varyans büyümesi:** Her adım oranı $\rho_t \in \{0.8, 1.2\}$ yalnızca $0.04$ gibi çok küçük bir varyansa sahip olsa bile, $W_T = \prod_{t=0}^{T-1} \rho_t$ çarpımının varyansı $\textrm{Var}(W_T) = 1.04^T - 1$ olur.

<!--en:078fd999-->
- **500 adımlı CartPole çöküşü:** $T = 500$ olduğunda $\textrm{Var}(W_T) = 3.3 \times 10^8$ olur ve tek bir yörünge tüm yığına baskın çıkar; bunun yerine PPO yalnızca tek adımlı $\rho_t(\theta)$ oranını tutar.

<!--en:4b090456-->
::: {.slide title="Adım Başına Vekil Amaç"}

<!--en:1c1ddd02-->
[Yerel Yaklaşıklık]{.kicker}

<!--en:303a02e5-->
Ufukla üstel büyümeyi ortadan kaldırmak için geçmişteki $\rho_0 \cdots \rho_{t-1}$ çarpımını ($t$ anındaki durum dağılımını düzelten çarpanı) bırakır ve yalnızca **tek adımlı olasılık oranı** $\rho_t(\theta)$ terimini tutarız:

<!--en:c7c17a58-->
- **Birinci mertebe tutarlılık:** $\theta = \theta_{\textrm{old}}$ noktasında her oran $\rho_t(\theta_{\textrm{old}}) = 1$ ve $\nabla_\theta \rho_t(\theta_{\textrm{old}}) = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ olduğundan, $\nabla_\theta \hat{L}(\theta_{\textrm{old}})$ standart politika gradyanına eşittir.

<!--en:fde2f17d-->
- **Dışarıda bırakılan:** Vekil amaç $\hat{L}(\theta)$, *yeni* politikanın eylem olasılıklarını *eski* politikanın durum ziyaret dağılımında değerlendirir.

<!--en:927b6f28-->
::: {.slide title="Başarım Farkı Lemması"}

<!--en:55053c6f-->
[Tam Getiri Ayrışımı]{.kicker}

<!--en:f6625ee6-->
- **Teleskopik ispat (Kakade ve Langford, 2002):** $\gamma^t(r_t + \gamma V^{\textrm{old}}(s_{t+1}) - V^{\textrm{old}}(s_t))$ terimlerini toplamak teleskopik sadeleşmeyle $R(\tau) - V^{\textrm{old}}(s_0)$ sonucunu verir.

<!--en:a3f8a8c0-->
- **Vekil hatası:** Anakütle vekili $\bar{L}(\theta)$, yalnızca yeni durum doluluk ölçüsü $d^{\pi_\theta}_\gamma(s)$ yerine eski $d^{\pi_{\theta_{\textrm{old}}}}_\gamma(s)$ ölçüsünü koyar.

<!--en:6b9d9925-->
::: {.slide title="Monoton İyileştirme ve Güven Bölgesi Sınırları (TRPO)"}

<!--en:414a73ea-->
[Kuramdan TRPO'ya]{.kicker}

<!--en:2b62a928-->
- **Kakade–Langford / Schulman sınırı:** Gerçek iyileşme $J(\theta) - J(\theta_{\textrm{old}})$ ile $\bar{L}(\theta)$ arasındaki fark, durumlar üzerindeki en kötü durum KL ıraksamasıyla sınırlıdır:
  $$J(\theta) \ge J(\theta_{\textrm{old}}) + \bar{L}(\theta) - \frac{4\gamma A_{\max}}{(1-\gamma)^2} \max_s D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$$

<!--en:1db3b538-->
- **TRPO (Schulman vd., 2015):** $\gamma=0.99$ için $4\gamma/(1-\gamma)^2 \approx 40{,}000$ fazlasıyla muhafazakâr olduğundan, TRPO eşlenik gradyanlar aracılığıyla ortalama KL kısıtı $\bar{D}_{\textrm{KL}} \le \Delta_{\textrm{KL}} = 0.01$ altında $\hat{L}(\theta)$ amacını maksimize eder.

<!--en:85da90ea-->
::: {.slide title="PPO: Politika Oranı Uzayında Birinci Mertebe Kırpma"}

<!--en:8437012b-->
[Yakınsal Politika Optimizasyonu]{.kicker}

<!--en:7a48b182-->
- **PPO (Schulman vd., 2017)**, TRPO'nun ikinci mertebe Fisher-vektör kısıtını birinci mertebe kırpılmış bir vekille ($\epsilon_{\textrm{clip}} = 0.2$) değiştirir:
  $$L^{\textrm{CLIP}}(\theta) = \frac{1}{N} \sum_{i,t} \min\Big(\rho_t^i \hat{A}_t^i,\ \textrm{clip}(\rho_t^i, 1-\epsilon_{\textrm{clip}}, 1+\epsilon_{\textrm{clip}})\hat{A}_t^i\Big)$$

<!--en:33e2322e-->
- **Kötümser alt sınır:** $\hat{A}_t > 0$ olduğunda amaç $\rho_t = 1 + \epsilon_{\textrm{clip}}$ üzerinde düzleşir (sıfır gradyan); $\hat{A}_t < 0$ olduğunda ise $1 - \epsilon_{\textrm{clip}}$ altında düzleşerek oranları $[0.8, 1.2]$ dışına itme teşvikini ortadan kaldırır.

<!--en:7676fd1e-->
::: {.slide title="Oranlar Neden Hâlâ Bandın Dışına Çıkar ve Entropi Bonusu"}

<!--en:9a67a6d8-->
[Optimizasyon İncelikleri]{.kicker}

<!--en:0f5dba15-->
- **Paylaşılan ağ eşleşimi ve momentum:** Bir yığındaki kırpılmamış geçişler, zaten kırpılmış geçişler için paylaşılan $\theta$ ağırlıklarını hareket ettirir ve Adam'ın birinci moment biriktiricisi $m_t$ sürüklenmeye devam eder.

<!--en:9592a239-->
- **Kaybeden taraf eğimi ve entropi bonusu (`0.01`):** Kaybeden tarafı geçen örnekler ($\hat{A} > 0$ için $\rho < 0.8$) geri çağırıcı eğimlerini korurken, $+\beta_H H(\pi_\theta)$ olasılıkları $0$ ve $1$ değerlerinden uzak tutar.

<!--en:ff52c79f-->
::: {.slide title="Kırpılmış ve Kırpılmamış Vekil Amaçları Gerçekleştirme"}

<!--en:8f069e89-->
[Kod Yapıtaşları]{.kicker}

<!--en:3c0edbb7-->
Ablasyonumuzun özdeş koşullar altında ikisini karşılaştırabilmesi için hem kırpılmış PPO amacını hem de kırpılmamış önem ağırlıklı amacı ($\rho_t \hat{A}_t$) gerçekleştiriyoruz:

<!--en:512336f8-->
CartPole kurulumumuzda (64 birimli `tanh` katmanlarına ve $10^{-2}$ Adam öğrenme oranına sahip `ActorCritic.mlp(4, 2)`), $\gamma = 0.99$ ve $\lambda = 0.95$ ile GAE, `critic_steps = 20` ve 8 epizotluk yığın başına `num_epochs = 20` aktör geçişi kullanıyoruz.

<!--en:9c4b97ae-->
::: {.slide title="Çok Dönemli Aktör Güncellemeleri ve Canlı Tanılamalar" layout="tight" only="pytorch"}

<!--en:44740089-->
[İç Dönem Döngüsü]{.kicker}

<!--en:b1cd7fb1-->
Dondurulmuş `(obs, act, adv, logp_old)` yığını üzerindeki `num_epochs` geçişin her birinden önce `ppo_epochs` üç tanılama skalerini kaydeder: **kırpma kesri**, **yaklaşık KL** $\frac{1}{N}\sum (\log \pi_{\theta_{\textrm{old}}} - \log \pi_\theta)$ ve **politika entropisi**:

<!--en:a60b7773-->
::: {.slide title="Çok Dönemli Aktör Güncellemeleri ve Canlı Tanılamalar (Devamı)" layout="tight" only="pytorch"}

<!--en:44740089-2-->
[İç Dönem Döngüsü]{.kicker}

<!--en:1c76b3f2-->
Her geçiş aktörü ortalama kırpılmış vekil amaç artı bir entropi bonusu üzerinde adımlar ve üç tanılamayı kaydeder:

<!--en:4553b26a-->
::: {.slide title="Çok Dönemli Aktör Güncellemeleri ve Canlı Tanılamalar" layout="tight" only="jax"}

<!--en:44740089-3-->
[İç Dönem Döngüsü]{.kicker}

<!--en:b1cd7fb1-2-->
Dondurulmuş `(obs, act, adv, logp_old)` yığını üzerindeki `num_epochs` geçişin her birinden önce `ppo_epochs` üç tanılama skalerini kaydeder: **kırpma kesri**, **yaklaşık KL** $\frac{1}{N}\sum (\log \pi_{\theta_{\textrm{old}}} - \log \pi_\theta)$ ve **politika entropisi**:

<!--en:e0b13df8-->
::: {.slide title="Çok Dönemli Aktör Güncellemeleri ve Canlı Tanılamalar (Devamı)" layout="tight" only="jax"}

<!--en:44740089-4-->
[İç Dönem Döngüsü]{.kicker}

<!--en:9474d9b5-->
Derlenmiş tek bir adım güncelleme yapmadan önce ölçülen tanılamaları döndürür; `ppo_epochs` doldurulmuş yığın üzerinde bunlardan `num_epochs` tanesini çalıştırır:

<!--en:297fc889-->
::: {.slide title="Tam PPO Eğitim Döngüsü"}

<!--en:36914a72-->
[Dış Döngü]{.kicker}

<!--en:1b2e0418-->
Her dış yineleme 8 epizot toplar, standartlaştırılmış GAE avantajlarını (eğitim öncesi eleştirmenle değerlendirilen) ve eski log-olasılıkları dondurur, eleştirmeni $\lambda$-getirisine doğru 20 adım boyunca yeniden uydurur ve `ppo_epochs` fonksiyonunu çalıştırır:

<!--en:a43b5020-->
::: {.slide title="Tam PPO Eğitim Döngüsü (Devamı)"}

<!--en:36914a72-2-->
[Dış Döngü]{.kicker}

<!--en:d03c6635-->
Her yineleme: açılım yap, avantajları ve eski log-olasılıkları dondur, eleştirmeni yeniden uydur, ardından aktör dönemlerini çalıştır:

<!--en:d603e5e5-->
::: {.slide title="Yığın Yeniden Kullanımı Gereken Ortam Adımlarını Yarıya İndirir"}

<!--en:a7187495-->
[Örneklem Verimliliği]{.kicker}

<!--en:5e025b69-->
- $50{,}000$ ortam adımıyla sınırlandırılmış 8 tohum genelinde, yığın başına **4 dönem** çalıştırmak getiri tavanına ($475+$) **$\sim 25{,}000$ adımda**, yani 1 dönemin ($\ge 50{,}000$ adım) ihtiyaç duyduğu adımların ve açılımların yarısında ulaşır.

<!--en:106c4043-->
- Yığın başına 1 dönemde her oran $\rho_t = 1$ olur ve kırpma hiç etkinleşmeyerek PPO'yu GAE aktör-eleştirmene indirger.

<!--en:09d7116d-->
- Yeniden kullanımı 4 dönemden 20 döneme çıkarmak kırpma altında tamamen kararlı kalırken yalnızca küçük ek hızlanmalar sağlar.

<!--en:d87320f1-->
::: {.slide title="Ablasyon: 20 Dönemde Kırpma Olmadan Ne Olur?"}

<!--en:a4b31f09-->
[Kırpma Ablasyonu]{.kicker}

<!--en:68c49a63-->
- $10^{-2}$ öğrenme oranında ve yığın başına 20 dönemde **kırpılmış her bir PPO tohumu (8/8)** 500 puana ulaşır ve görevi 250 üzerinde tutar.

<!--en:220b0d08-->
- **Kırpma olmadan**, tekrarlanan korumasız geçişler politikayı doyuma sürükler: 64 tohum üzerinde $20$ çalıştırmadan yalnızca $\sim 1$ tanesi görevi tutar ve **yarısı ölü biter**; getiri $\sim 9$ civarında kalır (çubuk düşene kadar arabayı tek yöne iterek).

<!--en:55b34704-->
- Aktör öğrenme oranını $10\times$ düşürerek $10^{-3}$ yapmak kırpılmamış çöküşü önler, ancak yakınsamayı $24\text{k}$ adımdan $\sim 40\text{k}$ adıma yavaşlatır.

<!--en:8c2d6e88-->
::: {.slide title="PPO İzleme: Kırpma Kesri ve Yaklaşık KL"}

<!--en:c43d1777-->
[Eğitim Tanılamaları]{.kicker}

<!--en:0979ecb9-->
- Politika gradyanı kaybı başarımdan bağımsız olarak sıfır yakınında kaldığından, bir yığın içindeki 20 dönem boyunca **kırpma kesrini** ve **yaklaşık KL** değerini izleriz.

<!--en:8d528925-->
- Dönem 1'de $\rho_t = 1$ olduğundan ikisi de $0$ olur. Kırpılmış PPO'da bant dışı kesir dönem 5–6 civarında zirve yapar ($\sim 8$–$10\%$) ve dönem 20'ye gelindiğinde **yarı yarıya geri düşer**.

<!--en:d4b5f38f-->
- **Neden düşer?** Bandı *kaybeden* taraftan geçen örnekler ($\hat{A} > 0$ için $\rho < 0.8$) kırpılmamış gradyanlarını korur ve tekrar içeri çekilir.

<!--en:e23b8b0d-->
::: {.slide title="Politika Entropisi Azalması: Kırpılmış ve Kırpılmamış Çalıştırmalar"}

<!--en:0c7bed25-->
[Doyum Tanılamaları]{.kicker}

<!--en:f5886b19-->
- **Denetimli kararlılık:** Kırpılmış PPO, `entropy_coef = 0.01` bonusuyla yavaşlatılarak CartPole'da ustalaştıkça 60 güncelleme boyunca politika entropisini $0.65$ düzeyinden $0.25\text{ nats}$ düzeyine kademeli olarak indirir.

<!--en:18353dab-->
- **Kırpılmamış doyum:** Kırpma olmadan, tekrarlanan geçişler eylem olasılıklarını $0$ ve $1$ değerlerine ittikçe politika entropisi hızla $0\text{ nats}$ yönüne çakılır.

<!--en:6c5dc029-->
::: {.slide title="Oran Çöküşü ve Etkin Örneklem Büyüklüğü" layout="tight"}

<!--en:57b01190-->
[Önem Ağırlığı Tanılamaları]{.kicker}

<!--en:8d819336-->
- Aynı başlangıç yığını üzerinde 20 geçişten sonra kırpılmış oranlar $1.0$ yakınında kümelenmiş kalırken, kırpılmamış oranlar $0$ ve $2 \approx 1/\pi_{\theta_{\textrm{old}}}(a^*)$ yakınında yığılır.

<!--en:80d07de8-->
::: {.slide title="Oran Çöküşü ve Etkin Örneklem Büyüklüğü (Devamı)" layout="tight"}

<!--en:57b01190-2-->
[Önem Ağırlığı Tanılamaları]{.kicker}

<!--en:8470dad8-->
- **Etkin örneklem büyüklüğü ($N_{\textrm{eff}} = 1 / \sum_j \bar{w}_j^2$):** Kırpılmış PPO dönem 20'de yığının **$N_{\textrm{eff}}/N \approx 96\%$–$97\%$** kadarını korurken, kırpılmamış doyum $N_{\textrm{eff}}/N$ oranını yaklaşık yarıya indirir ($\approx 47\%$–$55\%$, yani $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ harmonik ortalaması yakınına).

<!--en:134ff6d0-->
::: {.slide title="Üretimde PPO: Vektörleştirilmiş Açılımlar ve Kesim Özyüklemeleri"}

<!--en:5012f40d-->
[Sistem Mimarisi]{.kicker}

<!--en:361bdcc6-->
Üretim gerçekleştirimleri (`cleanrl/ppo.py`), $32 \times 8$ boyutlu bir açılım dikdörtgeni oluşturmak üzere $N = 8$ paralel ortamı sabit bir $T = 32$ ufku boyunca adımlar, kenarda özyükleme yapar ve karıştırılmış mini yığınlar üzerinde eğitim yapar:

<!--en:58ff8598-->
**Üretimde iki tuzak:** (1) $T$ adımında bitmemiş epizotlar sıfır yerine $\hat{V}(s_T) \approx 100$ ile özyükleme yapmalıdır; (2) Gymnasium'un `SyncVectorEnv` yapısı sonlanmadan *sonraki* adımda otomatik sıfırlama yapar, bu yüzden o geçiş GAE dışına maskelenmelidir.

<!--en:f1135f78-->
::: {.slide title="Kavram Kontrolü: Kırpma Eşikleri ve Kesme Noktaları"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:7c8d0c29-->
Sezginizi üç somut hesaplamayla sınayın:

<!--en:ac454583-->
1. **İlk geçiş özdeşliği:** $\hat{A}_t$ avantajlarının $0$ ortalama ve birim varyansa standartlaştırıldığı yeni bir yığının 1. döneminde $\rho_t(\theta_{\textrm{old}})$, $L^{\textrm{CLIP}}(\theta_{\textrm{old}})$ ve $\nabla_\theta L^{\textrm{CLIP}}(\theta_{\textrm{old}})$ nedir?

<!--en:9c0f1fc1-->
2. **Bağıl bant genişliği:** $\epsilon_{\textrm{clip}} = 0.2$ ve $\hat{A}_t > 0$ iken amaç, $\pi_{\theta_{\textrm{old}}} = 0.01$ olan bir eylemi $\pi_{\theta_{\textrm{old}}} = 0.60$ olan bir eyleme kıyasla hangi yeni $\pi_\theta(a_t \mid s_t)$ olasılığına kadar artırmayı ödüllendirir?

<!--en:5e9dcf88-->
3. **Unutulan kesim özyüklemesi:** $\hat{V}(s_T) = 100$, $\gamma = 0.99$ ve $\lambda = 0.95$ olan 32 adımlı bir açılım kesiminde, kesim yanlışlıkla terminal durum olarak maskelenirse ($\hat{V}(s_T) = 0$) $T-1$ adımında ve $T-11$ adımında GAE avantajı ne kadar düşer?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:e21ea8be-->
1. Her $\rho_t = 1$ olduğundan $L^{\textrm{CLIP}}(\theta_{\textrm{old}}) = \frac{1}{N}\sum \hat{A}_t = 0$ ve $\nabla_\theta L^{\textrm{CLIP}}(\theta_{\textrm{old}}) = \frac{1}{N}\sum \hat{A}_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ olur (tek adımlı tam politika gradyanı).

<!--en:f86e7d3e-->
2. Nadir eylem için $1.2 \times 0.01 = \mathbf{0.012}$ değerine kadar ($+0.002$ mutlak kazanç), yaygın eylem için ise $1.2 \times 0.60 = \mathbf{0.72}$ değerine kadar ($+0.12$ kazanç) ödüllendirir.

<!--en:0ae2a3f8-->
3. $T-1$ adımında $\gamma \hat{V}(s_T) = \mathbf{99}$ kadar; on adım öncesinde ($T-11$) ise $(\gamma\lambda)^{10} \cdot 99 \approx \mathbf{54}$ kadar düşerek kesimden önceki iyi eylemleri haksız yere cezalandırır.

<!--en:96fd4c8a-->
::: {.slide title="Özet: REINFORCE Yönteminden PPO'ya Politika Optimizasyonu"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:a33fcd14-->
| Yöntem | Yığın başına veri yeniden kullanımı | Adım kısıtlama mekanizması | Optimizasyon maliyeti | CartPole üzerindeki davranışı ($50\text{k}$ bütçe) |

<!--en:be83de85-->
| **Aktör-Eleştirmen + GAE** | $1$ geçiş ($\rho_t = 1$) | İsteğe bağlı gradyan normu kırpması | $1$ birinci mertebe adım | $50{,}000$ adım yakınında $\sim 450$ değerine ulaşır |

<!--en:c3da831d-->
| **Kırpılmamış önem oranı** | $\rho_t \hat{A}_t$ üzerinde $K$ geçiş | Yok (korumasız oran) | $K$ birinci mertebe adım | $K=20, \eta=10^{-2}$ değerinde $\sim 9$ getirisine çöker |

<!--en:fd3944ad-->
| **TRPO** | Doğru aramalı $1$ adım | Katı ortalama KL $\bar{D}_{\textrm{KL}} \le \Delta_{\textrm{KL}}$ | Eşlenik gradyan ($F\mathbf{x}=\mathbf{g}$) | Monoton ilerleme, güncelleme başına daha yüksek hesaplama |

<!--en:7a4ebd2a-->
| **Kırpılmış PPO** | $L^{\textrm{CLIP}}$ üzerinde $4$–$20$ dönem | Tek taraflı oran kırpması $1 \pm \epsilon_{\textrm{clip}}$ | $K$ birinci mertebe Adam adımı | CartPole görevini ($475+$) $\sim 25{,}000$ adımda çözer |
