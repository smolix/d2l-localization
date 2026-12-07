<!--en:65379d98-->
# Göreceli Amaçlar

<!--en:5ea410fa-->
Standart bir sınıflandırıcı eleştirmen, her bir örneği sabit bir sıfır eşiğine göre puanlar ($D(x') > 0$). Oysa pek çok durumda ikili karşılaştırmalar mutlak puanlardan daha doğaldır; tıpkı iki aday arasındaki puan farkını kazanma olasılığına dönüştüren Bradley–Terry tercih modelleri (:numref:`sec_regularized`) gibi. :citet:`Jolicoeur-Martineau.2019`, gerçek bir $x \sim p$ örneği ile üretilmiş bir $x' \sim q$ örneğini alıp bunların $D(x) - D(x')$ puan farkından hangisinin gerçek olduğunu tahmin eden *göreceli* GAN eleştirmenlerini tanıttı.

<!--en:5045403a-->
:numref:`sec_gan_convergence` içinde kurduğumuz ve bölümün geri kalanında kullandığımız R3GAN tarifi bu ikili amaca dayandığından burada üç soruyu inceliyoruz:

<!--en:78595a6f-->
1. En uygun ikili sıralama eleştirmeni yine log yoğunluk oranı $\lambda(x) = \log(p(x)/q(x))$ değerini geri kazanır mı?

<!--en:01ace11a-->
2. İkili amaç en uygun noktasında hangi ıraksamayı ölçer ve bu büyüklük $\mathrm{JS}(p, q)$ ile nasıl karşılaştırılır?

<!--en:7537a329-->
3. İkili sıralama hangi koşullar altında kip düşüren yerel minimumları ortadan kaldırır?

<!--en:f37648b9-->
## Çiftlerin Puanlanması

<!--en:1d856b33-->
### Bradley–Terry Eşleştirme Eleştirmeni

<!--en:40a9ff30-->
$x \sim p$ ve $x' \sim q$ ile bağımsız bir $(x, x')$ çifti verildiğinde, *göreceli eşleştirme* amacı (RpGAN, :citet:`Jolicoeur-Martineau.2019,Jolicoeur-Martineau.2020`), $x$ örneğinin $x'$ örneğinden daha gerçekçi olma olasılığını Bradley–Terry olabilirliği $\sigma(D(x) - D(x'))$ :cite:`Bradley.Terry.1952` aracılığıyla modeller:

<!--en:e2056be1-->
Eleştirmen $\Phi(D)$ değerini en üst düzeye çıkarır ($-\Phi(D)$ değerini en aza indirir). Bir mini yığın üzerinde `rpgan_loss_D`, hizalanmış $(x_i, x'_i)$ çiftleri boyunca $-\log \sigma(D(x_i) - D(x'_i)) = \operatorname{softplus}(D(x'_i) - D(x_i))$ ortalamasını alırken, `rpgan_loss_G` argümanların yerini değiştirerek doyuma ulaşmayan üretici kaybını gerçekleştirir:

<!--en:a71a9a67-->
### Kaydırma Değişmezliği ve En Uygun Eleştirmen

<!--en:25861b39-->
Sıfır eşiği log kaybıyla sabitlenen tek örnekli bir sınıflandırıcının aksine, ikili sıralama amacı yalnızca $D(x) - D(x')$ farklarına bağlıdır (:numref:`fig_gan_pairing`). $D$ eleştirmenine herhangi bir $b$ sabiti eklemek $\Phi(D + b) = \Phi(D)$ değerini değiştirmez. Sonuç olarak tekil bir $D(x')$ puanının işareti keyfidir; doğal doğruluk metriği ise bunun yerine ikili sıralama doğruluğu $P(D(x) > D(x'))$ değeridir.

<!--en:e53f715e-->
![Tek örnekli eşikleme (sol) ile ikili fark puanlaması (sağ). Tüm eleştirmen puanlarını sabit bir $b$ kadar kaydırmak sıfıra göre tek örnekli sınıflandırmayı değiştirir, ancak ikili $D(x) - D(x')$ farklarını değişmez bırakır.](../img/mdl-gan-pairing.svg)

<!--en:2231494b-->
Tek örnekli log kaybı amacında $V(D)$ ifadesini en üst düzeye çıkarmak $x$ boyunca noktasal olarak ayrışıyordu. :eqref:`eq_gan_rp` içinde ise tüm noktalar $D(x) - D(x')$ farkları aracılığıyla birbirine bağlıdır, ancak içbükeylik yine de kapalı biçimli bir en uygun çözüm verir.

<!--en:2014a401-->
**Önerme.** *$\Phi(D)$, $D$ cinsinden içbükeydir ve $p$ ile $q$ aynı desteği paylaştığında, toplamsal bir sabite kadar tekil maksimumuna $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$ noktasında ulaşır.*

<!--en:e7405a75-->
**İspat.** $D \mapsto D(x) - D(x')$ dönüşümü doğrusal ve $\log \sigma$ kesin içbükey olduğundan, $\Phi(D)$ fonksiyonu $D$ cinsinden içbükey ve puan farkları cinsinden kesin içbükeydir. $\Phi(D)$ fonksiyonelinin $D(t)$ değerine göre fonksiyonel türevini almak (burada $t$ hem gerçek örnek $x$ hem de üretilmiş örnek $x'$ olarak görünür) ve $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$ özdeşliğini kullanmak şunu verir:

<!--en:4714b0f3-->
$D = \lambda = \log \rho$ ($\rho = p/q$ olmak üzere) noktasında değerlendirme yapıldığında $\sigma(\lambda(x') - \lambda(t)) = \rho(x')/(\rho(x') + \rho(t))$ elde edilir. $q\rho = p$ bağıntısı kullanıldığında :eqref:`eq_gan_rp_stationarity` içindeki her iki terim de $p(t) \int \frac{p(x)}{\rho(x) + \rho(t)}\,dx$ değerine eşit olur; dolayısıyla her yerde $\frac{\delta \Phi}{\delta D(t)} = 0$ sağlanır. Puan farklarında $\log \sigma$ fonksiyonunun kesin içbükeyliği gereği $D^\star = \lambda + c$, sabit bir $c$ kaydırmasına kadar tek maksimize edicidir. $\blacksquare$

<!--en:2239329d-->
## Eşleştirme Iraksaması

<!--en:4c5af20e-->
### İki Durumlu Bir Örnek

<!--en:0f51970b-->
$\Phi(D)$ amacının en uygun değerinin Jensen–Shannon ıraksamasıyla nasıl ilişkili olduğunu görmek için $p = (0.8, 0.2)$ ve $q = (0.2, 0.8)$ ile iki durumlu $\{0, 1\}$ uzayını ele alalım. Gerçek örnek ilk sırada olacak biçimde çekilen sıralı bir $(a_1, a_2)$ çifti $P(a_1, a_2) = p(a_1)q(a_2)$ çarpım dağılımını izlerken, gerçek örnek ikinci sırada olan bir çift $Q(a_1, a_2) = q(a_1)p(a_2)$ dağılımını izler:

<!--en:6a711827-->
| çift $(a_1, a_2)$ | $(0, 0)$ | $(1, 1)$ | $(0, 1)$ | $(1, 0)$ |

<!--en:88b04e94-->
| $P = p \otimes q$ (önce gerçek) | 0.16 | 0.16 | 0.64 | 0.04 |

<!--en:5a42dbbb-->
| $Q = q \otimes p$ (ikinci sırada gerçek) | 0.16 | 0.16 | 0.04 | 0.64 |

<!--en:bbbc711f-->
Berabere kalan $(0, 0)$ ve $(1, 1)$ çiftleri hangi elemanın gerçek olduğuna ilişkin hiçbir bilgi taşımazken, karışık $(0, 1)$ ve $(1, 0)$ çiftleri gerçek elemanı $0.64/(0.64 + 0.04) = 16/17 \approx 0.94$ sonsal olasılıkla belirler (tek bir örneği gözlemlemekten elde edilen $0.80$ değerine kıyasla). En uygun puan farkı $d = D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$ noktasında rastgele tahmine ($\Phi(0) = -\log 2$) göre kazanç $\sup_D \Phi(D) + \log 2 = 0.68\big(\log 2 - H_b(\tfrac{1}{17})\big) \approx 0.319$ nat olur; bu değer $\mathrm{JS}(p, q) = \log 2 - H_b(0.8) \approx 0.193$ nat büyüklüğünden $1.66\times$ daha büyüktür ve iki çift dağılımı $P$ ile $Q$ arasındaki $\mathrm{JS}(P, Q)$ değerine tam olarak eşittir:

<!--en:88eff532-->
### Çarpım Ölçülerine Yükseltme

<!--en:aeadd9cd-->
Bu eşdeğerliği genel durumda kanıtlamak için sıralı $(a_1, a_2) \in \mathcal{X} \times \mathcal{X}$ çiftini ya $P = p \otimes q$ (önce gerçek) ya da $Q = q \otimes p$ (ikinci sırada gerçek) dağılımından çekilen tek bir gözlem olarak görebilir ve bir çift eleştirmeni $\mathcal{D}(a_1, a_2)$ ile $\mathcal{X} \times \mathcal{X}$ üzerinde :numref:`sec_basic_gan` içindeki standart log kaybı amacını ele alabiliriz:

<!--en:76b6ed17-->
**Lemma (Çarpım Uzayına Yükseltme).** *$P = p \otimes q$ ve $Q = q \otimes p$ olsun. Bu durumda:*

<!--en:a0795b87-->
1. *Çarpım uzayı üzerindeki log yoğunluk oranı toplamsal olarak ayrışır: $\log \frac{dP}{dQ}(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$.*

<!--en:e04eeeb6-->
2. *Her ters bakışımlı fark eleştirmeni $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$, $V_{P,Q}(\mathcal{D}) = 2\,\Phi(D)$ eşitliğini sağlar.*

<!--en:35739379-->
3. *$\mathcal{D}$ sınıfını $D(a_1) - D(a_2)$ fark eleştirmenleriyle kısıtlamak supremumu küçültmez: $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = \sup_{D} V_{P,Q}\big(D(a_1) - D(a_2)\big)$.*

<!--en:5f8c4f23-->
**İspat.** (1), $\frac{dP}{dQ}(a_1, a_2) = \frac{p(a_1)q(a_2)}{q(a_1)p(a_2)} = \frac{\rho(a_1)}{\rho(a_2)}$ eşitliğinden doğrudan çıkar. (2) için, $Q$ altında $(a_1, a_2) \sim q \otimes p$ ve $-\mathcal{D}(a_1, a_2) = D(a_2) - D(a_1)$ olduğundan $V_{P,Q}(\mathcal{D})$ içindeki her iki beklenti de $\Phi(D)$ değerine eşittir. (3) için, $V_{P,Q}(\mathcal{D})$ amacının kısıtsız maksimize edicisi $\mathcal{D}^\star(a_1, a_2) = \log \frac{dP}{dQ}(a_1, a_2)$ olup (1) uyarınca zaten $\lambda(a_1) - \lambda(a_2)$ fark biçimindedir. $\blacksquare$

<!--en:97417d08-->
(Özellik 3'ün özellikle lojistik getirinin logaritmik bağlantısına dayandığına dikkat edin; en küçük kareler gibi diğer getirilerde en uygun çift eleştirmeni $\lambda(a_1) - \lambda(a_2)$ farkının toplamsal olarak ayrıştırılamayan doğrusal olmayan bir fonksiyonudur; bkz. Alıştırma :exref:`ex_relativistic-separability-choice-loss-replace`.)

<!--en:37effc34-->
**Teorem.** *Kalibre edilmiş eşleştirme ıraksaması $d_{\mathrm{Rp}}(p, q) := \sup_D \Phi(D) + \log 2$ şu bağıntıyı sağlar:*

<!--en:e32df4d0-->
**İspat.** Yükseltme Lemması'nın 2. ve 3. kısımlarını $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$ Jensen–Shannon minimaks özdeşliğiyle (:numref:`sec_basic_gan`) birleştirmek $2\sup_D \Phi(D) = \sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$ sonucunu vererek ilk eşitliği ispatlar. $\mathrm{JS}(P, Q) = H(\tfrac{1}{2}(P + Q)) - \tfrac{1}{2}(H(P) + H(Q))$ entropi farkı özdeşliğini (:numref:`sec_basic_gan`) uygulamak ve $H(p \otimes q) = H(q \otimes p) = H(p) + H(q)$ özelliğini kullanmak ikinci eşitliği verir. $\blacksquare$

<!--en:c0e3aa8c-->
$D^\star = \lambda$ çözümünü doğrudan :eqref:`eq_gan_rp` içine koymak açık beklenti biçimini de verir:

<!--en:2d7c6be6-->
ve çift uzayı üzerindeki karşılıklı bilgi özdeşliği $\mathrm{JS}(P, Q) = I((a_1, a_2); y)$ (:numref:`sec_basic_gan`), sıralama etiketi $y \in \{0, 1\}$ olan rastgele sıralanmış bir $(a_1, a_2)$ çifti için şunu gösterir:

<!--en:efe739f7-->
### Bilgi Sınırları

<!--en:85a970cb-->
:eqref:`eq_gan_rp_mi` ifadesini kullanarak $d_{\mathrm{Rp}}(p, q)$ büyüklüğünü doğrudan $\mathrm{JS}(p, q)$ ile ilişkilendirebiliriz. Rastgele sıralanmış çiftin her bir marjinal elemanı $a_k$, $m = (p+q)/2$ dağılımına sahiptir ve $y$ sıralama etiketi hakkında $I(a_k; y) = \mathrm{JS}(p, q)$ nat bilgi taşır; öte yandan $a_1$ ve $a_2$, $y$ verildiğinde koşullu bağımsızdır ($H(a_2 \mid a_1, y) = H(a_2 \mid y)$). Karşılıklı bilginin zincir kuralı uyarınca:

<!--en:df9aaac2-->
$I(a_2; y \mid a_1) \geq 0$, $I(a_1; a_2) \geq 0$ ve $d_{\mathrm{Rp}}(p, q) \leq \log 2$ olduğundan şu sıkı sıkıştırma sınırlarını elde ederiz:

<!--en:10136a66-->
Denge yakınında ($q \to p$), $I(a_1; a_2)$ terimi $p - q$ cinsinden dördüncü mertebeden iken $\mathrm{JS}(p, q)$ ikinci mertebedendir; dolayısıyla $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$ olur (Alıştırma :exref:`ex_relativistic-gap-twice-js`). $p$ ve $q$ ayrık desteklere sahip olduğunda hem $\mathrm{JS}(p, q)$ hem de $d_{\mathrm{Rp}}(p, q)$, $\log 2$ değerinde doyuma ulaşır.

<!--en:320e9bf1-->
## Sıralama ve Mod Kapsamı

<!--en:2426c181-->
### Göreceli Sıra Ağırlığı

<!--en:6917859b-->
$\Phi(D)$ ifadesinin $x' = G(z)$ üzerinden üretici parametreleri $\theta$ cinsinden türevini almak şunu verir:

<!--en:bbf42228-->
Doyuma ulaşan sıfır toplamlı formülasyonda ($\Phi$ en aza indirilirken), üretilen her örnek $x'$ örneğinin rastgele çekilen bir gerçek $x \sim p$ örneğini geride bırakma yumuşatılmış olasılığı olan $w_{\textrm{Rp}}(x')$ ağırlığıyla $\nabla_\theta D(G(z))$ yönünde itilir. Doyuma ulaşmayan formülasyonda ise (`rpgan_loss_G`, $-\mathbb{E}[\log \sigma(D(x') - D(x))]$ en aza indirilirken) ağırlık $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x) - D(x'))]$ biçimini alır. $D(x')$ puanını yalnızca sıfırla karşılaştıran tek örnekli $\sigma(\pm D(x'))$ ağırlıklarının aksine, göreceli ağırlık $D(x')$ değerini gerçek $D(x)$ puanlarının dağılımıyla karşılaştırır ve $D$ üzerindeki sabit kaydırmalara karşı değişmezdir.

<!--en:64e667b5-->
### Sabit Eşleştirmeye Karşı Tüm Çiftler Yüzeyleri

<!--en:af38e704-->
İkili sıralama kip düşüren yerel minimumları ortadan kaldırır mı? :citet:`Sun.Fang.Schwing.2020`, tam en iyi tepki eleştirmeni $D$ noktasında değerlendirilen $n$ adet ayrık gerçek nokta $x_1, \ldots, x_n$ ve serbestçe hareket edebilen $n$ adet üretilmiş nokta $x'_1, \ldots, x'_n$ içeren ayrık kurulumu inceledi:

<!--en:c88714c2-->
Burada $\mathcal{E}_{\mathrm{GAN}}$ klasik tek örnekli amaç, $\mathcal{E}_{\mathrm{diag}}$ *sabit eşleştirmeli* amaç (gerçek $x_i$ noktasının üretilmiş $x'_i$ noktasıyla kalıcı olarak eşleştirildiği durum) ve $\mathcal{E}_{\mathrm{all}}$ ise $n^2$ gerçek–üretilmiş çiftin tamamı üzerindeki ortalamadır. Tüm $x'_i$ noktalarının gerçek noktalar üzerine düştüğü ancak en az ikisinin üst üste bindiği (bazı gerçek noktaları kapsanmamış bıraktığı) bir yapılandırmaya *çakışma* denir. :citet:`Sun.Fang.Schwing.2020`, her bir çakışmanın ($n^n - n!$ tanesinin tamamının) $\mathcal{E}_{\mathrm{GAN}}$ için kesin yerel minimum olduğunu, buna karşılık $\mathcal{E}_{\mathrm{diag}}$ amacının her çakışmadan $-\log 2$ küresel minimumuna giden azalmayan bir kaçış yoluna sahip olduğunu kanıtladı.

<!--en:cf90bd07-->
Bunu $n = 2$ ve $n = 3$ için doğrudan doğrulayabiliriz. Ampirik $\hat p$ ve $\hat q$ dağılımlarıyla $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat p, \hat q) - \log 2$ ve $\mathcal{E}_{\mathrm{all}} = \mathrm{JS}(\hat p \otimes \hat q, \hat q \otimes \hat p) - \log 2$ olurken, $\mathcal{E}_{\mathrm{diag}}$ bir döngü üzerinde yer alan yönlü $i \to \text{gen}[i]$ kenarlarının oranının $-\log 2$ katına eşittir (Alıştırma :exref:`ex_relativistic-random-repairing`).

<!--en:a052f601-->
$x'_2$ noktasını $0$ konumundan $0.1$ konumuna taşımak klasik ve tüm çiftler kayıplarını yükseltirken (`[0, 0]` çakışmasının her ikisi için de kesin bir yerel minimum olduğunu doğrulayarak) sabit eşleştirmeli kaybı $-\frac{1}{2}\log 2$ düzeyinde sabit bırakır. Tüm $n^n$ yapılandırmayı sistematik olarak denetlemek için `count_bad_minima(n)`, her atamayı `small_moves(gen)` içinden gelen yerel sarsımlara karşı sınar:

<!--en:351b1bc5-->
$n \in \{2, 3\}$ için `count_bad_minima` fonksiyonunu çalıştırmak, her bir amaç altındaki en uygun altı kesin yerel minimum sayısını kuramsal çakışma sayısı $n^n - n!$ ile karşılaştırır:

<!--en:108672dd-->
Kritik olarak bu sayım, sabit eşleşmeli $\mathcal{E}_{\mathrm{diag}}$ kaybının sıfır çakışma minimumuna sahip olmasına karşın, tüm çiftler kaybı $\mathcal{E}_{\mathrm{all}}$ amacının tıpkı $\mathcal{E}_{\mathrm{GAN}}$ gibi $n^n - n!$ çakışma minimumunun tamamına sahip olduğunu gösterir. Standart mini yığın eğitimi her adımda bağımsız gerçek ve üretilmiş mini yığınları yeniden örneklediğinden, rastgele eşleştirmeler üzerindeki beklenen amacı $\mathcal{E}_{\mathrm{diag}}$ değil $\mathcal{E}_{\mathrm{all}}$ olur (Alıştırma :exref:`ex_relativistic-random-repairing`). Dolayısıyla :citet:`Sun.Fang.Schwing.2020` çalışmasındaki yüzey teoremi yalnızca sabit bire bir eşleşme için geçerlidir ve mini yığınlı RpGAN'ın herhangi bir mod kapsama yararı ampirik olarak sınanmalıdır (:numref:`sec_gan_convergence`).

<!--en:b7bf1cc2-->
### Eğitimde Doyuma Ulaşan ve Doyuma Ulaşmayan Eşleştirme

<!--en:24b2d63c-->
Hem doyuma ulaşan üretici kaybı ($\Phi$) hem de doyuma ulaşmayan üretici kaybı (`rpgan_loss_G`), $q = p$ küresel minimumunu paylaşır. :numref:`subsec_gan_objectives_testbed` içindeki 3 modlu Gauss karışımı karşılaştırma ölçütünde olduğu gibi $p$ ve $q$ zaten örtüştüğünde, her iki türev de natın birkaç binde biri yakınlığa yakınsar:

<!--en:2288bd7b-->
Her iki kol da natın birkaç binde biri veya daha altına kadar uyum sağlar. Doyuma ulaşmayan çalıştırmalar 2200 ile 2,600, yani tıpkı :numref:`sec_gan_objectives` içindeki lojistik kaybın geçtiği adımlar arasında 0.01 nat eşiğini geçer; yani eşleştirme uyumdan hiçbir şey kaybetmez ve verinin yakınında ağırlığı küçük olmayan doyuma ulaşan kol her çalıştırmada 1800. adımda bu eşiği daha önce geçer.

<!--en:2b05de8b-->
Bununla birlikte üretici veriden uzakta başladığında (:numref:`subsec_gan_objectives_separated_start` içindeki `d2l.train_shift` kurulumunda $\theta_0 = 6$), üretilen her örnek her gerçek örneğin çok altında sıralanır ($D(x') \ll D(x)$) ve doyuma ulaşan sıra ağırlığı $w_{\textrm{Rp}}(x')$ değerini sıfıra indirir:

<!--en:b9dc8c9e-->
$\theta_0 = 6$ başlangıcından itibaren doyuma ulaşan eşleştirme üreticisi $5 \times 10^{-4}$ altında bir ortanca gradyana sahiptir ve 1500 adım sonrasında $\theta \approx 6.00$ düzeyinde takılı kalırken, doyuma ulaşmayan eşleştirme üreticisi (`rpgan_loss_G`) $\sim 3$ büyüklüğünde gradyanlar alır ve tüm tohumlarda 330. adım civarında $|\theta| < 0.5$ bölgesine ulaşır. Bu nedenle bölümün geri kalanı boyunca doyuma ulaşmayan eşleştirme kaybını kullanıyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:637dea50-->
Göreceli eşleştirme amacı (RpGAN), gerçek bir örneği üretilmiş bir örneğin üzerinde sıralamanın Bradley–Terry log-olabilirliği $\Phi(D) = \mathbb{E}_{x \sim p, x' \sim q}[\log \sigma(D(x) - D(x'))]$ değerini en üst düzeye çıkararak toplamsal bir sabite kadar $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$ log yoğunluk oranını geri kazanır. $(a_1, a_2)$ çiftini $\mathcal{X} \times \mathcal{X}$ çarpım uzayına yükseltmek, kalibre edilmiş en uygun değer $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ büyüklüğünün $\mathrm{JS}(p, q) \leq d_{\mathrm{Rp}}(p, q) \leq \min(2\,\mathrm{JS}(p, q), \log 2)$ eşitsizliğini sağlayan $\mathrm{JS}(p \otimes q, q \otimes p) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ değerine eşit olduğunu gösterir. Kalıcı bire bir eşleşme $\mathcal{E}_{\mathrm{diag}}$ en iyi tepki eleştirmeninde ayrık kip düşürücü çakışma minimumlarını ortadan kaldırsa da bağımsız mini yığın yeniden örneklemesi ortalamada tüm çiftler amacı $\mathcal{E}_{\mathrm{all}}$ değerine geri döner ve bu minimumları korur. Son olarak, üretilen örnekler veriden uzakta yer aldığında doyuma ulaşan sıra ağırlığı $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ sıfırlanırken, doyuma ulaşmayan $1 - w_{\textrm{Rp}}(x')$ ağırlığı $1$ yakınında kalarak üretici gradyanını korur.

<!--en:2294243a-->
## Alıştırmalar

<!--en:d378be3e-->
1. [code] **Doyuma ulaşan ve doyuma ulaşmayan sıra ağırlıkları.** Veri dağılımı $p = (0.35, 0.25, 0.20, 0.12, 0.08)$ ve üretici dağılımı $q = (0.02, 0.05, 0.13, 0.30, 0.50)$ olan 5 durumlu ayrık bir uzay düşünün.
    1. İki durumlu hücredeki `js` fonksiyonunu kullanarak $\mathrm{JS}(p, q)$ ve $d_{\mathrm{Rp}}(p, q)$ değerlerini hesaplayın ve 25 çift durumu üzerindeki $\mathrm{JS}(P, Q)$ değerinin $D = \lambda$ noktasındaki $\sup_D \Phi(D) + \log 2$ değeriyle ($\approx 0.234$ ve $0.377$) eşleştiğini doğrulayın.
    1. $D = \lambda$ altında her durumda doyuma ulaşan $w_{\mathrm{Rp}}$ (:eqref:`eq_gan_rp_weights`) ağırlığını ve doyuma ulaşmayan $1 - w_{\mathrm{Rp}}$ ağırlığını hesaplayın ve bunların $q$ beklentilerini karşılaştırın.
    1. $D = \lambda$ noktasında, eşitlik ancak ve ancak $q = p$ olduğunda sağlanmak üzere $\mathbb{E}_{x' \sim q}[w_{\mathrm{Rp}}(x')] = \iint \frac{P Q}{P + Q}\, da_1\, da_2 \leq \tfrac12$ olduğunu ve $p$ ile $q$ destekleri ayrıldıkça bu değerin sıfırlandığını gösterin.
    1. Doyuma ulaşan üreticinin tıkandığı ayrıklığı bulmak için başlangıç kaymaları `theta0` $\in \{1, 2, 3, 4\}$ (her biri için üç tohum) üzerinden eşleştirme eleştirmeni ve her iki üretici kaybıyla `d2l.train_shift` fonksiyonunu çalıştırın.
   :exlabel:`ex_relativistic-zero-sum-weights`

<!--en:d3b008b1-->
1. **$d_{\mathrm{Rp}}$ ile $2\,\mathrm{JS}(p, q)$ arasındaki fark.** ● :eqref:`eq_gan_rp_mi` içindeki rastgele sıralanmış $(a_1, a_2)$ çiftini ve onun $y$ sıralama etiketini ele alın.
    1. $y$ verildiğinde $a_1$ ve $a_2$ elemanlarının koşullu bağımsız olduğunu ve $k \in \{1, 2\}$ için $I(a_k; y) = \mathrm{JS}(p, q)$ eşitliğini sağladığını gösterin.
    1. $p$ ve $q$ ayrık desteklere sahip olduğunda, $\tfrac12(P + Q)$ çift karışımından doğrudan $I(a_1; a_2)$ değerini hesaplayın ve $I(a_1; a_2) = \mathrm{JS}(p, q) = \log 2$ olduğunu doğrulayın.
    1. $\mathbb{E}_p[v] = 0$ koşulunu sağlayan yerel bir $q = p\,(1 + \epsilon v)$ sarsımı için $\mathrm{JS}(p, q) = \Theta(\epsilon^2)$ iken $I(a_1; a_2) = \Theta(\epsilon^4)$ olduğunu, dolayısıyla $\epsilon \to 0$ iken $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) \to 2$ yakınsamasının geçerli olduğunu gösterin.
    1. Alıştırma :exref:`ex_relativistic-zero-sum-weights` içindeki 5 durumlu dağılım üzerinde $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ eşitliğini sayısal olarak doğrulayın.
   :exlabel:`ex_relativistic-gap-twice-js`

<!--en:90c57ade-->
1. **İki Gauss dağılımı.** $\mathbb{R}^d$ üzerinde $p = \mathcal{N}(0, I_d)$ ve $q = \mathcal{N}(\mu, I_d)$ olsun.
    1. $\lambda(x)$ fonksiyonunun $x$ cinsinden afin olduğunu ve :eqref:`eq_gan_rp_explicit` içindeki $u = \lambda(x') - \lambda(x)$ değişkeninin Gauss dağılımlı olduğunu gösterin; ortalamasını ve varyansını bulun.
    1. $\mathrm{JS}(p, q)$ değerini aynı biçimde ifade edin ve tüm $\mu$ vektörleri için $\mathrm{JS}\big(p, \mathcal{N}(c\mu, I_d)\big) = d_{\mathrm{Rp}}(p, q)$ eşitliğini sağlayan $c$ ölçeklendirme sabitini bulun.
    1. $\|\mu\| \in \{0.1, 1, 2, 4\}$ için tek boyutlu sayısal tümlevlemeyle $d_{\mathrm{Rp}}(p, q)$ ve $\mathrm{JS}(p, q)$ değerlerini hesaplayın ve oranlarını yerel ve büyük ayrıklık limitleriyle karşılaştırın.
   :exlabel:`ex_relativistic-two-gaussians`

<!--en:56c1a17f-->
1. **Çift eleştirmeninin ayrıştırılabilirliği.** ● :eqref:`eq_gan_rp` içindeki $\log \sigma$ yerine genel bir içbükey $\ell$ getirisi koyarak $\Phi_\ell(D) = \mathbb{E}_{x \sim p, x' \sim q}[\ell(D(x) - D(x'))]$ amacını elde edin.
    1. En küçük kareler getirisi $\ell(t) = -(1 - t)^2$ için $\mathcal{X} \times \mathcal{X}$ üzerindeki kısıtsız en uygun çift eleştirmeninin $\eta = P/(P + Q)$ olmak üzere $2\eta - 1 = \tanh\big(\tfrac{\lambda(a_1) - \lambda(a_2)}{2}\big)$ olduğunu ve bunun $D(a_1) - D(a_2)$ biçiminde toplamsal olarak ayrıştırılamadığını gösterin.
    1. Alıştırma :exref:`ex_relativistic-zero-sum-weights` içindeki 5 durumlu örnek üzerinde kısıtsız çift en uygun değeri ile $\sup_{D \in \mathbb{R}^5} 2\,\Phi_\ell(D)$ arasındaki farkı hesaplayın.
    1. Dengesiz $\alpha \neq \tfrac12$ sıralama önsel olasılığına sahip lojistik getiri altında Bayes anlamında en uygun çift eleştirmenini türetin ve buna ulaşmak için $D(a_1) - D(a_2)$ fark sınıfının nasıl genişletilmesi gerektiğini gösterin.
   :exlabel:`ex_relativistic-separability-choice-loss-replace`

<!--en:bc16e062-->
1. [code] **Sabit eşleşmeye karşı rastgele yeniden eşleştirme.** ●●
    1. $\mathcal{E}_{\mathrm{diag}}$ için `losses` içinde kullanılan döngü kuralını kanıtlayın: yönlü çevrimsiz herhangi bir kenar üzerinde eleştirmen $D(x_i) - D(x'_i) \to +\infty$ yaparak kaybını sıfırlayabilirken, bir $k$-döngüsü etrafında farkların toplamı sıfırdır ve $\log \sigma$ fonksiyonunun içbükeyliği eşit puanlarda en fazla $-k\log 2$ değerini verir.
    1. `count_bad_minima` fonksiyonunu $n = 4$ durumuna (256 yapılandırma) genişletin ve $\mathcal{E}_{\mathrm{GAN}}$, $\mathcal{E}_{\mathrm{all}}$ ile $\mathcal{E}_{\mathrm{diag}}$ için sayıları doğrulayın.
    1. Permütasyon ortalamalı en iyi tepki amacı $\frac{1}{n!} \sum_\pi \sup_D \frac{1}{n} \sum_i \log \sigma(D(x_i) - D(x'_{\pi(i)}))$ ifadesini tanımlayın ve $n = 3$ için kesin en uygun altı yerel minimumlarını sayın. Bu rejimi, rastgele eşleştirmeli çok sayıda mini yığın boyunca yavaşça uyum sağlayan ($\mathcal{E}_{\mathrm{all}}$ ile karşılaşan) bir eleştirmenle karşılaştırın.
   :exlabel:`ex_relativistic-random-repairing`

<!--en:adb62eb1-->
[Tartışmalar](https://d2l.discourse.group/t/36810)

<!--en:6b6051e4-->
Göreceli Amaçlar ve İkili Sıralama<br>**Bradley–Terry eşleştirme eleştirmeni · kaydırma değişmezliği · çarpım ölçüsü JS ıraksaması · bilgi sınırları · sabit ve rastgele eşleştirme yüzeyleri**

<!--en:fa64a2ec-->
::: {.slide title="Mutlak Eşiklerden İkili Sıralamaya"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:1e28327e-->
Tek örnekli bir ayırt edici her bir $x$ gözlemini sabit bir sıfır eşiğine göre puanlarken ($D(x) \gtrless 0$), RLHF'deki Bradley–Terry ödül modelleri gibi ikili tercih modelleri iki adaydan hangisinin daha iyi olduğunu puan farklarından tahmin eder:

<!--en:5088f224-->
- **Puan kaymaları altında eşik kırılganlığı:** Tüm eleştirmen puanlarına sabit bir $b$ eklemek, gerçek ve üretilmiş örneklerin göreli sıralaması hiç değişmediği halde $0$ eşiğine göre verilen tek örnekli kararları tersine çevirir.

<!--en:a1121de6-->
- **Göreceli eşleştirme (RpGAN; Jolicoeur-Martineau, 2019):** Gerçek bir $x \sim p$ örneğini üretilmiş bir $x' \sim q$ örneğiyle eşleştirir ve $D(x) - D(x')$ farkından hangisinin gerçek olduğunu tahmin eder.

<!--en:0bfa90d6-->
- **Üç temel soru:** (1) En uygun sıralayıcı yine $\lambda(x) = \log(p(x)/q(x))$ oranını kestirir mi? (2) Hangi ıraksamayı ölçer? (3) İkili sıralama ne zaman mod çökmesini önler?

<!--en:5720a4f4-->
::: {.slide title="Bradley–Terry Eşleştirme Amacı (RpGAN)"}

<!--en:4704b0ac-->
[Formülasyon ve Gerçekleştirim]{.kicker}

<!--en:c1ec06c7-->
$x \sim p$ ve $x' \sim q$ ile bağımsız bir $(x, x')$ çifti verildiğinde göreceli eşleştirme amacı, $x$ örneğinin $x'$ örneğini geride bırakma olasılığını **Bradley–Terry olabilirliği** $\sigma(D(x) - D(x'))$ ile modeller:

<!--en:e37eeb14-->
- Eleştirmen $\Phi(D)$ değerini en üst düzeye çıkarır (hizalanmış $(x_i, x'_i)$ mini yığın çiftleri üzerinde $-\Phi(D) = \mathbb{E}[\operatorname{softplus}(D(x') - D(x))]$ değerini en aza indirir); uygulamadaki doyuma ulaşmayan üretici kaybı `rpgan_loss_G` ise argümanların yerini değiştirir:

<!--en:fd363a8e-->
::: {.slide title="Kaydırma Değişmezliği ve En Uygun Eşleştirme Eleştirmeni"}

<!--en:8fc0c5eb-->
[En Uygunluk Teoremi]{.kicker}

<!--en:e8eaf26e-->
- **Kaydırma değişmezliği:** Herhangi bir $b \in \mathbb{R}$ sabiti için $\Phi(D + b) = \Phi(D)$ olur. Tekil bir $D(x')$ puanının işareti keyfidir; **ikili sıralama doğruluğu** $P(D(x) > D(x'))$ değerini izleyin.

<!--en:c123e5dc-->
- **Tekil en uygun sıralayıcı:** $\log \sigma$ kesin içbükey olduğundan, fonksiyonel türev $\delta \Phi / \delta D(t)$ değerini sıfıra eşitlemek toplamsal bir $c$ kaydırmasına kadar $D^\star(x) = \lambda(x) + c$ çözümünü tekil olarak belirler.

<!--en:384990e3-->
::: {.slide title="Çözümlü Örnek: İki Durum Üzerinde İkili Sıralama"}

<!--en:b1fd6283-->
[Somut Hesaplama]{.kicker}

<!--en:b6177ede-->
$p = (0.8, 0.2)$ ve $q = (0.2, 0.8)$ ile iki durumlu $\{0, 1\}$ uzayını düşünün. Çarpım dağılımı $P = p \otimes q$ (önce gerçek örnek) ile $Q = q \otimes p$ (ikinci sırada gerçek örnek) dağılımını karşılaştırın:

<!--en:5a7ad8de-->
| Sıralı çift $(a_1, a_2)$ | $(0, 0)$ | $(1, 1)$ | $(0, 1)$ (karışık) | $(1, 0)$ (karışık) |

<!--en:8ddcabeb-->
| **$P = p \otimes q$ (önce gerçek)** | $0.16$ | $0.16$ | **$0.64$** | $0.04$ |

<!--en:84b72ec3-->
| **$Q = q \otimes p$ (ikinci sırada gerçek)** | $0.16$ | $0.16$ | $0.04$ | **$0.64$** |

<!--en:eb156980-->
- Berabere kalan $(0, 0)$ ve $(1, 1)$ çiftleri sıfır sıralama bilgisi taşırken, karışık $(0, 1)$ çifti gerçek elemanı $\frac{0.64}{0.64 + 0.04} = \frac{16}{17} \approx 94.1\%$ sonsal olasılıkla belirler (tek bir örnekten elde edilen $80\%$ değerine kıyasla).

<!--en:2a3ddb1d-->
- $D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$ noktasında $\sup_D \Phi(D) + \log 2 \approx 0.319$ nat kazancı $\mathrm{JS}(P, Q)$ değerine eşittir ($\mathrm{JS}(p, q) \approx 0.193$ nat değerinden $1.66\times$ daha büyük):

<!--en:22143f9d-->
::: {.slide title="Çarpım Uzayına Yükseltme: Farklar Neden Yeterlidir?"}

<!--en:38fb7b94-->
[Yükseltme Lemması]{.kicker}

<!--en:07bca067-->
- **Çarpım uzayı log kaybı oyunu:** Sıralı bir $(a_1, a_2)$ çiftini $P = p \otimes q$ (önce gerçek) ile $Q = q \otimes p$ (ikinci sırada gerçek) arasından gelen tek bir çekim olarak görün.

<!--en:dfad0bd0-->
- **Sıfır kısıtlama açığı:** Kısıtsız çift maksimize edicisi $\mathcal{D}^\star(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$ zaten fark biçiminde olduğundan, eleştirmenleri $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ ile kısıtlamak tam $V_{P,Q} = 2\,\Phi(D)$ supremumuna ulaşır.

<!--en:b6f033e4-->
::: {.slide title="Teorem: Kalibre Edilmiş Eşleştirme Iraksaması"}

<!--en:fab0cf90-->
[Çarpım Uzayı Jensen–Shannon]{.kicker}

<!--en:1096a682-->
- **Entropi ve açık beklenti biçimleri:** $H(\frac{1}{2}(p \otimes q + q \otimes p)) - H(p) - H(q) = \log 2 - \mathbb{E}_{p,q}[\log(1 + \frac{q(x)p(x')}{p(x)q(x')})]$ ifadesine eşittir.

<!--en:d60f9f9b-->
- **Karşılıklı bilgi yorumu:** Sıralama etiketi $y \in \{0, 1\}$ olan rastgele sıralanmış bir $(a_1, a_2)$ çifti için $d_{\mathrm{Rp}}(p, q) = I((a_1, a_2); y)$, çiftin hangi üyenin gerçek olduğuna dair taşıdığı bilgidir.

<!--en:ac634560-->
::: {.slide title="Bilgi Sınırları: d_Rp ve JS Karşılaştırması"}

<!--en:63971820-->
[Karşılıklı Bilginin Zincir Kuralı]{.kicker}

<!--en:b25b22fe-->
- **Denge yakınında ($q \to p$):** Artıklık $I(a_1; a_2) = \Theta(\|p - q\|^4)$, $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$ teriminden daha hızlı sıfırlanır; bu nedenle $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$ olur.

<!--en:80302fd1-->
- **Genel sıkıştırma sınırı:** $\mathrm{JS}(p, q) \le d_{\mathrm{Rp}}(p, q) \le \min(2\,\mathrm{JS}(p, q), \log 2)$ eşitsizliği sağlanır ve ayrık desteklerde yine $\log 2$ değerinde doyuma ulaşılır.

<!--en:7f9bbdc9-->
::: {.slide title="Üretici Güncellemelerinde Göreceli Sıra Ağırlığı"}

<!--en:53d1dafc-->
[Örnek Başına Gradyan Ağırlıklandırması]{.kicker}

<!--en:b00f11f1-->
- **Doyuma ulaşan ve ulaşmayan sıra ağırlığı:** $w_{\textrm{Rp}}(x')$, $x'$ örneğinin gerçek $x \sim p$ verisine karşı beklenen kazanma olasılığıdır; `rpgan_loss_G` ise $D(x') \ll D(x)$ olduğunda $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x) - D(x'))] \approx 1$ ağırlığını kullanır.

<!--en:39568240-->
- **Kaydırmaya değişmez karşılaştırma:** $D(x')$ puanını sabit bir sıfır eşiği yerine gerçek $D(x)$ puanlarının canlı dağılımıyla karşılaştırır.

<!--en:facbc8de-->
::: {.slide title="Ayrık Mod Kapsama Yüzeyleri: Üç Amaç"}

<!--en:987570b1-->
[Sun, Fang ve Schwing Analizi]{.kicker}

<!--en:ef6f19f6-->
- **Üç eşleşme rejimi:** $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat{p}, \hat{q}) - \log 2$ (tek örnekli), $\mathcal{E}_{\mathrm{diag}}$ (kalıcı 1'e 1 eşleşme $x_i \leftrightarrow x'_i$) ve $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$ ($n^2$ çiftin tamamı).

<!--en:17c54863-->
- **Çakışmalar ($n^n - n!$ yapılandırma):** Her $x'_i$ bir gerçek $\{x_1, \ldots, x_n\}$ noktasının üzerine oturur ancak en az ikisi çakışarak gerçek bir modu kapsanmamış bırakır.

<!--en:a8a71a1b-->
::: {.slide title="Çakışmadan Ayrılma: Sabit Eşleştirme ve Tüm Çiftler"}

<!--en:19d5f5e9-->
[Yönlü Çizgelerde Döngü Kuralı]{.kicker}

<!--en:08e935b0-->
Sabit eşleştirme $\mathcal{E}_{\mathrm{diag}}$ altında her gerçek $i$ indisinden eşleştirildiği üretilmiş $x'_i$ noktasının konumuna yönlü bir ok çizin. Herhangi bir yönlü döngü etrafında $\sum (D(x_i) - D(x'_i)) = 0$ puan farkları birbirini götürür; dolayısıyla $\log\sigma$ içbükeyliği eşit puanları zorunlu kılar (döngü kenarı başına $-\log 2$); çevrimsiz oklarda ise $D(x_i) - D(x'_i) \to +\infty$ değeri $0$ kaybına ulaşır:

<!--en:7f3ea63d-->
- Üretilen her iki nokta da $x_1$ üzerinde çakıştığında (`[0, 0]`) ve $x'_2$ oradan $x_2$ yönüne doğru ayrıldığında (`[0, 0.1]`), hem $\mathcal{E}_{\mathrm{GAN}}$ hem de $\mathcal{E}_{\mathrm{all}}$ kesin olarak **artar** ($-0.477$ ve $-0.347$ değerlerinden $-0.347$ ve $-0.173$ değerlerine çıkar) ve $x'_2$ noktasını çakışmada hapseder.

<!--en:d7661e01-->
- Sabit eşleştirme $\mathcal{E}_{\mathrm{diag}}$ altında ise $1 \to 1$ öz-döngüsü $-\log 2$ değerinde bağlı kalırken çevrimsiz $2 \to x'_2$ kenarı $0$ değerinde kalır; böylece kayıp $x_2$ noktasına kadar tüm yol boyunca $-0.5\log 2 \approx -0.347$ düzeyinde **tamamen düz** kalır.

<!--en:c7e13e66-->
::: {.slide title="En Uygun Altı Çakışma Minimumlarının Sayılması"}

<!--en:ea5dd031-->
[Sabit Eşleşme ve Mini Yığın Yeniden Eşleştirmesi]{.kicker}

<!--en:a97188e2-->
$\{0, \ldots, n-1\}^n$ ($n = 2, 3$) içindeki tüm atamalar üzerinden kesin yerel minimum olan çakışmaların sayılması:

<!--en:d13cacf2-->
::: {.slide title="Mini Yığın Eğitimi Neden Tüm Çiftler Çakışmalarıyla Karşılaşır?"}

<!--en:e623fc07-->
[Uygulamadaki Tuzak]{.kicker}

<!--en:8a452706-->
- **Sun vd. (2020) neyi kanıtladı:** Sabit bire bir eşleşme amacı $\mathcal{E}_{\mathrm{diag}}$, **$0$** adet en uygun altı çakışma yerel minimumuna sahiptir ($n^n - n!$ karşısında $0$); çünkü yönlü bir döngü üzerinde yer almayan çakışmış herhangi bir $x'_i$ noktası düz bir plato boyunca $x_i$ noktasına doğru hareket edebilir.

<!--en:1dc1d638-->
- **Mini yığın yeniden eşleştirmesinde ne olur:** Her adımda $p$ ve $q$ dağılımlarından taze bağımsız mini yığınlar çekmek rastgele eşleştirmeler üzerinden ortalama alarak ($n^n - n!$ çakışma minimumunun tamamını koruyan) **tüm çiftler beklentisi** $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$ değerini hesaplar.

<!--en:3bb4f5ae-->
- **Çıkarım:** §{sec_gan_convergence} içinde, 25 Gauss dağılımı üzerindeki $2 \times 2$ deneyimiz mod kapsamını tek başına eşleştirmeden ziyade $R_1 + R_2$ gradyan cezalarının sağladığını doğrular.

<!--en:bb42fd8a-->
::: {.slide title="Veri Yakınında Doyuma Ulaşan ve Ulaşmayan Eşleştirme"}

<!--en:b06a0c81-->
[Örtüşen Karışım Karşılaştırma Ölçütü]{.kicker}

<!--en:6a6444c0-->
3 bileşenli 2B Gauss karışımı karşılaştırma ölçütünde ($\mathrm{JS}(p, q_0) = 0.529$ nat) olduğu gibi $p$ ve $q$ zaten örtüştüğünde, hem doyuma ulaşan eşleştirme üretici kaybı ($\min_G \Phi(D)$, ağırlık $w_{\textrm{Rp}}$) hem de doyuma ulaşmayan eşleştirme kaybı (`rpgan_loss_G`, ağırlık $1 - w_{\textrm{Rp}}$) natın birkaç binde biri yakınlığa yakınsar:

<!--en:63532489-->
- Veri dağılımının yakınında üretilen örnekler gerçek örnekleri sık sık geride bırakır ($w_{\textrm{Rp}}(x') \approx \frac{1}{2}$); bu nedenle hiçbir ağırlık doyuma ulaşmaz ve doyuma ulaşan kol aslında $\mathrm{JS} < 0.01$ nat eşiğini biraz daha erken geçer (adım $2{,}200\text{--}2{,}600$ karşısında adım $1{,}800$).

<!--en:8b6caa9a-->
::: {.slide title="Altı Birim Uzakta: Doyuma Ulaşan Eşleştirme Tıkanır"}

<!--en:a50ee01c-->
[Ayrık Başlangıç Karşılaştırma Ölçütü]{.kicker}

<!--en:5e65481b-->
1B Gauss kayma probleminde ($p = \mathcal{N}(0, 1)$, $q_\theta = \mathcal{N}(\theta, 1)$) veriden uzakta $\theta_0 = 6.0$ noktasında ilklendiğinde, üretilen her örnek her gerçek örneğin çok altında sıralanır ($D(x') \ll D(x)$) ve $w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x') - D(x))] \to 0$ sonucuna yol açar:

<!--en:3e06eb82-->
**Neden her zaman `rpgan_loss_G` kullanılır?** $\theta_0 = 6.0$ noktasında doyuma ulaşan eşleştirme üreticisi $5 \times 10^{-4}$ altında bir ortanca gradyan alır ve $1{,}500$ adım sonunda $\theta = 6.00$ düzeyinde takılı kalırken, doyuma ulaşmayan eşleştirme üreticisi ($1 - w_{\textrm{Rp}} \approx 1$) $\approx 3.1$ gradyan alır ve adım $330$ civarında $|\theta| < 0.5$ bölgesine ulaşır.

<!--en:c26da8a5-->
::: {.slide title="Kavram Kontrolü: Göreceli Eleştirmenler ve Eşleştirmeler"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:b4df2e32-->
Göreceli ikili amaçlara ilişkin anlayışınızı sınayın:

<!--en:fcb90de7-->
1. **$d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q)$ ıraksama oranının davranışı:** İki durumlu örneğimizde $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) = 0.319 / 0.193 \approx 1.66$ bulundu. Bu oran $q \to p$ iken hangi değere, $p$ ve $q$ ayrık desteklere sahip olduğunda ise hangi değere yaklaşır?

<!--en:64c370cc-->
2. **Sabit eşleştirme altında kaçış yolu:** $x_1 \leftrightarrow x'_1$ ve $x_2 \leftrightarrow x'_2$ sabit eşleştirmeli $n = 2$ durumunda üretilen her iki noktanın da $x_1$ üzerinde çakıştığını varsayın ($x'_1 = x'_2 = x_1$). En iyi tepki eşleştirilmiş kaybı $\mathcal{E}_{\mathrm{diag}}$ nedir ve $x'_2$ noktası $x_1$ konumundan $x_2$ konumuna sürekli olarak hareket ederken nasıl davranır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:b401ae0b-->
1. $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ bağıntısı uyarınca: $q \to p$ iken $I(a_1; a_2) = \Theta(\|p - q\|^4)$ $\ll$ $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$ olduğundan oran **$2$** değerine yaklaşır. Ayrık desteklerde ise hem $d_{\mathrm{Rp}}$ hem de $\mathrm{JS}$, $\log 2$ değerinde doyuma ulaştığından oran **$1$** değerine yaklaşır.

<!--en:7e2c3354-->
2. $x'_1 = x'_2 = x_1$ konumunda $1 \to 1$ kenarı bir 1-döngüsü oluştururken ($-\frac{1}{2}\log 2$ katkısı verir), $2 \to 1$ kenarı çevrimsizdir ($0$ katkısı verir) ve $\mathcal{E}_{\mathrm{diag}} = -\frac{1}{2}\log 2 \approx -0.347$ sonucunu doğurur. $x'_2$ boş uzay boyunca $x_2$ yönüne ilerlerken $\mathcal{E}_{\mathrm{diag}}$ değeri $-\frac{1}{2}\log 2$ düzeyinde **tamamen düz** kalır ve $x'_2$ noktası $x_2$ üzerine oturduğu anda (ikinci 1-döngüsü $2 \to 2$ kapandığında) $-\log 2$ düzeyine düşer.

<!--en:461ab958-->
::: {.slide title="Kavram Kontrolü: Göreceli Eleştirmenler ve Eşleştirmeler (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:aa55925c-->
3. **Tekil eleştirmen puanlarını yorumlama:** Bir RpGAN eleştirmenini eğittikten sonra üretilmiş bir görüntü üzerinde $D(x') = +3.5$ hesaplıyorsunuz. $D(x') > 0$ olması, eleştirmenin $x'$ görüntüsünü üretilmiş olmaktan çok gerçek olarak sınıflandırdığı anlamına gelir mi?

<!--en:23db34b8-->
**Yanıt:**

<!--en:f14baebd-->
3. **Hayır.** $\Phi(D + b) = \Phi(D)$ kaydırmaya değişmez olduğundan $D$ eleştirmeninin sıfır düzeyi keyfidir. Yalnızca ikili $D(x) - D(x')$ farkları (veya sıralama doğruluğu $P(D(x) > D(x'))$) anlamlıdır.

<!--en:d3cb3134-->
::: {.slide title="Özet: Göreceli Eşleştirme Amaçları"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:68e3f327-->
| Kavram / özellik | Matematiksel ifade | Klasik log kayıplı GAN ile ilişkisi | Uygulamadaki sonucu |

<!--en:17f9a47a-->
| **Bradley–Terry eleştirmeni ($\Phi$)** | $\Phi(D) = \mathbb{E}_{x \sim p,\, x' \sim q}[\log\sigma(D(x) - D(x'))]$ | $D(x) \gtrless 0$ eşiğini çift sıralamasıyla değiştirir | Sabit $D \mapsto D + b$ kaydırmalarına değişmezdir |

<!--en:de2935c3-->
| **En uygun sıralama eleştirmeni** | $D^\star(x) = \lambda(x) + c = \log \frac{p(x)}{q(x)} + c$ | $c$ kaydırmasına kadar özdeş log yoğunluk oranı | İşaretleri değil ikili doğruluk $P(D(x) > D(x'))$ değerini izleyin |

<!--en:1c4fdadb-->
| **Kalibre edilmiş eşleştirme ıraksaması** | $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ $= \mathrm{JS}(p \otimes q, q \otimes p)$ | $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ | $\mathrm{JS} \le d_{\mathrm{Rp}} \le \min(2\,\mathrm{JS}, \log 2)$; $\log 2$ düzeyinde doyuma ulaşır |

<!--en:1f62d369-->
| **Göreceli sıra ağırlığı** | $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ | $D(x')$ değerini gerçek $D(x)$ dağılımıyla karşılaştırır | Doyuma ulaşmayan $1 - w_{\textrm{Rp}}(x')$ ağırlığını (`rpgan_loss_G`) kullanın |

<!--en:d5857cf3-->
| **Sabit ve tüm çiftler yüzeyi** | $\mathcal{E}_{\mathrm{diag}}$ (sabit $x_i \leftrightarrow x'_i$) ve $\mathcal{E}_{\mathrm{all}}$ ($n^2$ çift) | $\mathcal{E}_{\mathrm{diag}}$ için $0$ çakışma minimumu; $\mathcal{E}_{\mathrm{all}}$ için $n^n - n!$ | Rastgele mini yığın yeniden eşleştirmesi $\mathcal{E}_{\mathrm{all}}$ ortalamasını verir |
