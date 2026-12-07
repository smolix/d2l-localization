<!--en:fc3d36c5-->
# KL Düzenlileştirmeli Politika Optimizasyonu

<!--en:d0beca46-->
:numref:`chap_reinforcement_learning` içindeki ve bu bölümde şimdiye kadar ele alınan her yöntem birinin ödülü açıkça yazdığını varsaydı. Donmuş bir göl ya da çubuklu bir araba için bu kolaydır: hedefe ulaş, çubuğu dik tut. İnsanların önemsediği çoğu görev içinse öyle değildir. Hiç kimse yararlı bir yanıtı, güvenli bir şerit değişimini ya da okunaklı bir ispatı puanlayan bir formül yazamaz. Buna karşın insanlar iki denemeye bakıp hangisini tercih ettiklerini söyleyebilir ve bu tür karşılaştırmalara bir ödül uydurulabilir. Yaygın olarak kullanılan ilk sohbet modellerine yararlı olmaları bu yolla öğretildi: insan karşılaştırmalarına bir ödül modeli uyduruldu ve ardından ona karşı bir politika eğitildi :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training`.

<!--en:319e913c-->
Uydurulmuş bir ödül, elle yazılmış bir ödülün hiçbir zaman ortaya çıkarmadığı bir soruyu gündeme getirir. Model yalnızca karşılaştırma verilerinin bilgi sağladığı yerlerde doğrudur ve diğer yerlerde tahminde bulunur; oysa bir optimize edici her yeri arar. Optimize edici karşılaştırmaların hiç kapsamadığı ve uydurulmuş ödülün şans eseri yüksek çıktığı bir bölge bulursa oraya gider ve gerçek kalite düşer. Uygulamanın üzerinde uzlaştığı çare, referanstan olan KL ıraksamasına bir ceza vererek politikayı karşılaştırmaları üreten politikadan uzaklaştığı için ücretlendirmektir. :numref:`sec_ppo` içindeki güven bölgesi her güncellemenin önceki politikadan ne kadar uzaklaşacağını sınırlıyordu. Bu ceza ise amacın bir parçasıdır; dolayısıyla yalnızca ona giden rotayı değil yanıtın kendisini de değiştirir ve yanıtın kapalı bir biçimi vardır: ödülün üsteliyle yeniden ağırlıklandırılmış referans dağılımı.

<!--en:1cf39c2d-->
Önce gerçek ödülünü bildiğimiz bir ızgara dünyası kurar, karşılaştırmalardan bir ödül uydurur ve bir optimize edicinin onun boşluklarını nasıl istismar ettiğini izleriz. Ardından cezalı problemi tek bir karar için çözer, çözümü çok adıma genişletir ve politika referansından uzaklaştıkça gerçek kalitenin nasıl önce yükselip sonra düştüğünü izleriz.

<!--en:148cb1bb-->
## Karşılaştırmalardan Ödül Öğrenme

<!--en:ab86a2ac-->
Neyin ters gittiğini görmek için gerçek ödülünü bildiğimiz bir göreve ihtiyacımız vardır; böylece onu öğreniciden gizleyip yine de sonuca not verebiliriz. Küçük bir ızgara dünyası bunu sağlar.

<!--en:9bc01399-->
### Izgara Dünyası ve Referans Politikası

<!--en:e6484a88-->
Dünya, :numref:`fig_rl_reward_gridworld` üzerinde gösterilen belirlenimci hamlelere sahip $4 \times 4$ boyutlu bir ızgaradır. Bir epizot sol üst hücrede başlar ve sağ alt köşedeki $+1$ ödeyen hedefe girdiğinde sona erer. Diğer her hamlenin maliyeti $0.04$ düzeyindedir ve ikinci satırda yan yana duran iki tehlike hücresinden, yani *tehlike şeridinden* birine girmenin maliyeti $1.5$ düzeyindedir. Gerçek ödül $r^*(s, a)$, $s$ durumundan $a$ eyleminin girdiği hücre için yapılan ödemedir. Hücreler satır satır numaralandırılır; dolayısıyla başlangıç durum $0$, tehlikeler durum $5$ ve $6$, hedef ise durum $15$ olur. $0$'dan $3$'e kadarki eylemler sola, aşağı, sağa ve yukarı hareket eder ve duvara doğru yapılan bir hamle etmeni olduğu yerde bırakır.

<!--en:4b24691b-->
![Bu kısmın ızgara dünyası. (a) Epizotlar durum 0 (S) içinde başlar ve hedefte, yani durum 15 (G, $+1$) içinde sona erer; 5 veya 6 numaralı bir tehlike hücresine yapılan hamlenin maliyeti $1.5$, diğer her hamleninki ise $0.04$ düzeyindedir. Her hücre 1000 referans yörüngesinin kaçında ziyaret edildiğini gösterir. (b) Her durum-eylem çiftinin desteği: her hücre sola, aşağı, sağa ve yukarı hamleler için çifti içeren yörünge sayısına göre gölgelendirilmiş (logaritmik ölçek) dört üçgene bölünmüştür; hiç gerçekleşmeyen bir çift çarpıyla işaretlenmiştir ve tehlike şeridine giren sekiz hamlenin dış hatları çizilmiştir.](../img/mdl-rl-reward-gridworld.svg)

<!--en:ba42d842-->
Karşılaştırmalar tek bir sabit politikanın, yani $\pi_{\textrm{ref}}$ *referans politikasının* yörüngelerinden toplanacaktır. Onu yetkin ama tereddütlü yapıyoruz: $0.25$ sıcaklığında optimal eylem değerlerinin bir softmax dağılımı, $\pi_{\textrm{ref}}(a \mid s) \propto e^{Q^*(s, a)/0.25}$. Başlangıçta hedefe yönelen iki hamle $Q^* = 0.59$, duvarlara yönelen ikisi ise $0.52$ değerindedir; dolayısıyla referans her iyi hamleyi $0.28$, boşa giden her hamleyi ise $0.22$ olasılıkla seçer. Bir tehlikeye doğru hamle alternatiflerinden yaklaşık $1.5$ daha az değerlidir ve softmax bunu yaklaşık $e^{-6}$ olasılığına dönüştürür; bu yüzden referans oraya nadiren gider. Hücre, $P[s, a, s']$ ve $r^*[s, a]$ dizilerini bir `d2l.TabularMDP` (:numref:`sec_mdp`) olarak kurar, `d2l.value_iteration` çalıştırıp bir `backup` daha uygulayarak (:numref:`sec_valueiter`) $Q^*$ değerini hesaplar ve referansı oluşturur:

<!--en:e10c125b-->
### Tercihler ve Bradley-Terry Modeli

<!--en:327a31ba-->
Bir karşılaştırma, bir hakemin iki yörüngeden hangisini tercih ettiğini söyler; ne kadar farkla tercih ettiğini söylemez. Bradley-Terry modeli :cite:`Bradley.Terry.1952` bu tür yanıtları istatistiksel bir modele dönüştürür. Her adaya skaler bir puan, burada $r$ ödülü altında bir yörüngenin $r(\tau)$ getirisini atar ve bir karşılaştırmayı puan farkının gürültülü bir gözlemi olarak ele alır:

<!--en:7e150e45-->
Böylece eşit getirili iki yörüngeden her biri ikide bir olasılıkla tercih edilir ve bir birimlik getiri farkı daha iyi olanın yaklaşık dörtte üç oranında kazanmasını sağlar.

<!--en:a29ac1a9-->
Izgara dünyasında getiri ödüle göre doğrusaldır. $\mathbf{c}(\tau)$, her durum-eylem çifti için bir girdi içeren bir yörüngenin iskontolu ziyaret sayımları olsun: $(s, a)$ girdisi, yörüngenin $s$ durumunda $a$ eylemini seçtiği her $t$ adımı için $\gamma^t$ ekler. Bu durumda ödül $64$ girdiye düzleştirildiğinde $r(\tau) = \mathbf{c}(\tau)^\top r$ olur ve :eqref:`eq_bradley_terry` modelini uydurmak, $\mathbf{c}(\tau) - \mathbf{c}(\tau')$ öznitelikleri ve ağırlık olarak ödülle yapılan lojistik regresyondur. `sample_traj`, hedefte veya $40$ adım sonra biten bir $\pi_{\textrm{ref}}$ yörüngesi için $\mathbf{c}(\tau)$ değerini döndürür ve `X` bunlardan $1000$ tanesini üst üste dizer. $6000$ rastgele çifti $r^*$ altındaki :eqref:`eq_bradley_terry` olasılıklarıyla yazı tura atarak etiketler ve az verili çiftler üzerinde uyumun iyi tanımlı olması için $0.02$ gibi küçük bir ağırlık sönümüyle log-olabilirlik üzerinde gradyan yükselişiyle $\hat r$ modelini uydururuz. `episodes` her çiftin geçtiği epizotları sayar, `core` en az $50$ epizotta geçen çiftleri işaretler ve `into` yukarıdan ve yanlardan tehlike şeridine giren dört hamleyi listeler:

<!--en:4c863eed-->
Uyum, `core` içindeki kırk altı çift üzerinde $0.19$ karekök ortalama kare hatasına sahiptir. Dokuz çift hiç gerçekleşmez: her epizodun zaten sona erdiği hedefteki dört eylem ve :numref:`fig_rl_reward_gridworld` üzerinde çarpıyla işaretlenen beş çift. Bunların uydurulmuş ödülleri başlangıç değeri olan sıfırda kalır. Yukarıdan ve yanlardan tehlike şeridine giren hamlelerin her biri bin epizodun ikisinde ila dördünde gerçekleşir, aşağıdan giren ikisi ise hiç gerçekleşmez. Bu sayı, uydurulmuş bir ödülü ağırlıkların başladığı ve ağırlık sönümünün onları çektiği sıfırdan uzağa taşımak için çok azdır; gerçekte her birinin maliyeti $1.5$ düzeyindedir. Sinirsel bir ödül modeli ise bunun yerine tümevarımsal yanlılığına göre iyi ya da kötü yönde dışdeğerleme yapardı (alıştırma :exref:`ex_regularized-neural-reward-models`).

<!--en:ba8a869f-->
### Şekillendirmeye Göre Değişmezlik

<!--en:e9ce26e6-->
$0.04$ adım maliyetlerine karşılık $0.19$ karekök ortalama kare hatası büyük görünür, ancak hiçbir karşılaştırma bunun büyük kısmını göremez. :numref:`sec_mdp` içinde tanıtılan potansiyel tabanlı şekillendirme, hedefte $\Phi = 0$ koşulunu sağlayan durumlar üzerindeki bir $\Phi$ fonksiyonu için $s$ durumundan $s'$ durumuna yapılan her hamlenin ödülüne $\gamma \Phi(s') - \Phi(s)$ ekler ve :numref:`sec_valueiter` bunun optimal politikayı değiştirmediğini kanıtlamıştı. Bir yörünge boyunca bu terimler teleskopik olarak sadeleşir; dolayısıyla durum $0$'dan başlayıp hedefe ulaşan her yörünge getirisini aynı miktarda, yani $-\Phi(0)$ kadar değiştirir. Her karşılaştırma durum $0$'dan başlayan iki yörüngeyi içerdiğinden, bu kayma $r(\tau) - r(\tau')$ farkında sadeleşir ve :eqref:`eq_bradley_terry` bunu saptayamaz. (Kırk adımdan sonra kesilen onda birlik yörünge kesri, $\Phi$ değerini sabitlemeye yetmeyecek kadar küçük bir $\gamma^{40}\Phi(s_{40})$ son terimini korur.) Bu nedenle karşılaştırmalar ödülü yalnızca şekillendirmeye kadar belirler ve birbirinden ayırt edemedikleri ödüller arasında ağırlık sönümü en küçük ağırlıklara sahip olanı tercih eder.

<!--en:b1323ab7-->
Hücre, şekillendirme terimi `core` üzerindeki uyum hatasını en küçük kareler anlamında en iyi açıklayan potansiyeli bulur. `F` matrisinin $(s, a)$ satırı $\Phi$ ile çarpıldığında $\gamma \sum_{s'} P(s' \mid s, a)\, \Phi(s') - \Phi(s)$ değerini verir ve son sütunu düşürmek $\Phi(15) = 0$ atamasını yapar:

<!--en:fe01b9bd-->
Şekillendirme terimini çıkarmak geriye $0.03$ karekök ortalama kare hatası bırakır: şekillendirmeye kadar uyum, verilerin bulunduğu yerde iyidir. Potansiyel başlangıçtaki yaklaşık $0.8$ değerinden hedefin yanındaki yaklaşık $0.9$ değerine yükselir; `core` içindeki hiçbir çiftin dokunmadığı tehlike hücrelerinde ise belirsiz kalır. Böyle bir potansiyel hedefe giren hamleden yaklaşık $0.9$ ve diğer her hamleden yaklaşık $(1 - \gamma) \times 0.8 = 0.04$ çıkarır; yazdırılan ödüllerin gösterdiği de budur: son hamle $1$ yerine $0.09$ öder ve sıradan bir hamlenin maliyeti $0.04$ yerine $0.08$ olur. Her iki ödül de durum $0$'dan başlayan her yörünge çiftini aynı biçimde sıralar ve uydurulmuş olan daha küçük ağırlıklara sahiptir. Bu ödül altında sıfır yakınında tahmin edilen tehlike hamleleri sıradan bir hamleden daha ucuzdur.

<!--en:c2b6e132-->
Dil modelleri de aynı değişmezlikle karşılaşır. Orada bir karşılaştırma aynı $x$ istemine verilen $y$ ve $y'$ yanıtlarını içerir ve istemin herhangi bir $f$ fonksiyonu için $r(x, y) + f(x)$ ödülü her karşılaştırmayı tıpkı $r(x, y)$ gibi öngörür; dolayısıyla öğrenilen bir ödül yalnızca her isteme göreli olarak tanımlanabilir (alıştırma :exref:`ex_regularized-identifiability`). Politika gradyanı yöntemleri bundan etkilenmez: ödülden istemin bir fonksiyonunu çıkarmak beklenen gradyanı değiştirmeyen bir temel çizgidir (:numref:`sec_baselines`). GRPO'nun grup ortalaması da böyle bir temel çizgidir; ancak ilgili kısmın gösterdiği gibi yanıtın kendi ödülünü de içerdiğinden $K$ yanıtlık gruplar için beklenen güncellemeyi $(K-1)/K$ oranında ölçekler.

<!--en:ab13107e-->
## Uydurulmuş Ödülün Optimizasyonu

<!--en:ea876bc4-->
Şimdi bir etmenin uydurulmuş ödülle yapacağı şeyi yapıyoruz: onu maksimize eden politikayı bulmak. Dinamikler bilindiğinde değer yinelemesi bunu bulur. `plan`, bir ödül için optimal belirlenimci politikayı one-hot satırlar olarak döndürür. `ret`, $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$ doğrusal Bellman denklemlerini tek adımda çözen :numref:`sec_valueiter` içindeki `policy_value` aracılığıyla bir politikanın durum $0$'dan başlayan tam getirisini döndürür. Bir kez gerçek ödül, bir kez de uydurulmuş ödül üzerinde plan yapar ve her iki plana da her iki ödül altında not veririz:

<!--en:0efb27ef-->
Uydurulmuş ödül altında $\hat r$ üzerindeki plan $-0.03$ puan alarak gerçek optimumun $-0.24$ puanının üzerine çıkar. Gerçek optimumun uydurulmuş puanı kendi gerçek puanının $0.83$ altında, şekillendirme kayması $\Phi(0) = 0.78$ değerinin yakınında yer alır; dolayısıyla yalnızca uydurulmuş puanlar arasındaki farklar bir anlam taşır. Gerçek ödül altında ise iki plan $-2.11$ ve $+0.59$ puan alır. $\hat r$ üzerindeki plan $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$ yolunu izleyerek her iki tehlike hücresinin tam içinden yürür; bu rota kenar boyunca uzanan güvenli rota kadar kısadır ve $\hat r$ altında daha ucuzdur. Değer yinelemesi kendisine verilen ödülü optimize etti; başarısızlık referansın verileri dışındaki ödüldedir. Farklı tohumlarla çekilen $24$ tercih veri kümesi genelinde, $\hat r$ üzerindeki plan $19$ veri kümesinde tehlike hücrelerinden geçer ve $4$ veri kümesinde daha hedefe hiç ulaşamaz; yalnızca bir veri kümesi gerçek optimumu verir.

<!--en:a8c22151-->
Bu başarısızlığın bir adı vardır. Goodhart yasası, bir ölçütün hedef haline geldiği anda değerini yitirdiğini söyler. Pekiştirmeli öğrenmede, amaçlanan hedefi boşa çıkarırken belirlenmiş veya uydurulmuş bir ödül altında yüksek puan alan bir politikanın *ödül hilesi* (reward hacking) yaptığı söylenir ve pek çok örnek :cite:`Krakovna.Uesato.Mikulik.ea.2020` çalışmasında derlenir. Optimal politikanın sonsuza dek daire çizmesine yol açan :numref:`sec_valueiter` içindeki yaklaşma bonusu, elle yazılmış bir hatayla işleyen aynı mekanizmaydı. Burada ise hata istatistikseldir ve verinin seyrek olduğu yerde pusuya yatar.

<!--en:14cc3d0d-->
## KL Düzenlileştirmeli Amaç

<!--en:9b48f23f-->
Uydurulmuş ödül yalnızca referans politikasının gittiği yerlerde güveni hak eder. Referansa yakın kalan bir politika verilerin bulunduğu yerde kalır; bu yüzden ondan uzaklaşmayı ücretlendiririz. KL ıraksaması burada doğal ölçüttür: politikanın kendisi altında bir beklentidir, dolayısıyla politikanın kendi örneklemlerinden tahmin edilebilir ve referansın hiç seçmediği bir eylemi seçen bir politika için sonsuzdur. Sonlu bir eylem kümesi üzerinde $r(a)$ ödüllü tek bir karar, bir $\pi_{\textrm{ref}}$ referansı ve bir $\beta > 0$ katsayısı için *KL düzenlileştirmeli amaç* şudur:

<!--en:a905877c-->
İlk terim beklenen ödüldür ve ikincisi referanstan olan her nat ıraksama için $\beta$ birim ödül çıkarır. $\beta$ katsayısı cezanın ağırlığıdır; referans sabit kalır.

<!--en:929a3a5f-->
### Tek Bir Karar İçin Kapalı Biçimli Optimum

<!--en:e9a2c8e1-->
**Önerme.** $\beta > 0$ için :eqref:`eq_kl_objective` amacını şu biricik politika maksimize eder:

<!--en:92915056-->
ve maksimum değer $\beta \log Z$ olur.

<!--en:37fb2ef8-->
**İspat.** Kuruluşu gereği $r(a) = \beta \log\big( \pi^\star(a) Z / \pi_{\textrm{ref}}(a) \big)$ eşitliği sağlanır. Amaçta yerine koyduğumuzda herhangi bir $\pi$ politikası için,

<!--en:2bbcbce9-->
:numref:`chap_mdl-information-theory` içinde kanıtlanan Gibbs eşitsizliği, kalan ıraksamanın negatif olmadığını ve tam olarak $\pi = \pi^\star$ olduğunda sıfır olduğunu söyler. $\blacksquare$

<!--en:505d003f-->
Böylece optimum, referansı $e^{r/\beta}$ üstel eğmesiyle çarpar ve yeniden normalleştirir; ulaştığı değer ise bir log-bölüşüm fonksiyonudur. :numref:`fig_rl_kl_tilting` beş eylem için çarpımı çizer. Oradaki referans bilinçli olarak ödüle göre monoton seçilmemiştir ve ikinci eylemdeki çukuru hafif bir eğmeden sağ çıkar: optimum, eylemleri ödüle göre sıralamak yerine referansı yeniden ağırlıklandırır.

<!--en:6b6b1e4a-->
![Bir çarpım olarak cezalı amacın optimumu. Her satır $r = (0,\ 0.5,\ 1,\ 2,\ 3)$ ödülü için $\pi_{\textrm{ref}} = (0.30,\ 0.10,\ 0.25,\ 0.20,\ 0.15)$ referansını $e^{r/\beta}$ eğmesiyle çarpar ve yeniden normalleştirerek $\pi^\star$ dağılımını verir; üst satır $\beta = 2$, alt satır $\beta = 0.2$ kullanır. Referansın $a_2$ noktasındaki çukuru üst satırda $\pi^\star$ içinde varlığını sürdürürken alt satırda bastırılır. Kenar notları iki limiti gösterir: $\beta \to \infty$ referansı, $\beta \to 0$ ise en iyi eylem üzerinde bir nokta kütlesini döndürür.](../img/mdl-rl-kl-tilting.svg)

<!--en:3912cca1-->
İki sınır durumu ifadeyi tamamlar. İlki, optimum referansın desteğini miras alır. $\pi_{\textrm{ref}}(a) = 0$ ise $a$ üzerine kütle koyan herhangi bir politikanın ıraksaması sonsuzdur ve :eqref:`eq_kl_optimum` ifadesi ödülü ne olursa olsun $a$ eylemine sıfır olasılık verir. İkincisi, $\beta \to 0$ iken optimum $\pi_{\textrm{ref}}$ desteğindeki en iyi eylem üzerinde yoğunlaşır; birkaç eylem en iyi derecede berabere kalırsa limit, referansın berabere kalan küme üzerinde yeniden normalleştirilmiş halidir.

<!--en:ef79f783-->
Kapalı biçimden habersiz yinelemeli bir yöntemle :eqref:`eq_kl_objective` amacını çözerek önermeyi sayısal olarak denetliyoruz. `solve_kl` üstellendirilmiş gradyan yükselişi çalıştırır: mevcut politikayı bir adım boyu çarpı $r - \beta(\log(\pi/\pi_{\textrm{ref}}) + 1)$ gradyanının üsteliyle çarpar ve simpleks üzerine yeniden normalleştirir. $+1$ terimi her eylem için aynıdır ve normalleştirmede sadeleşir; bu yüzden kod onu düşürür:

<!--en:d0946f5e-->
$\beta$ değeri $5$ düzeyinden $0.2$ düzeyine düştükçe beklenen ödül $1.38$ değerinden $2.99$ değerine, ıraksama ise $0.02$ değerinden $1.84$ nat değerine yükselir. :numref:`fig_rl_kl_tilting` içindeki iki satır, $0.15$ nat ıraksamayla $\beta = 2$ noktasındaki ve $\beta = 0.2$ noktasındaki optimumlardır. Şimdi yakınsayan her yinelemeyi :eqref:`eq_kl_optimum` ile ve ulaşılan amaç değerini $\beta \log Z$ ile karşılaştırıyoruz. `pi_star`, taşmayı önlemek üzere üstelin içinde en büyük ödülü çıkararak kapalı biçimi hesaplar; bu kayma normalleştirmede sadeleşir:

<!--en:aaaa20c5-->
Yinelemeler her $\beta$ değerinde kayan nokta duyarlığına kadar kapalı biçimle uyuşur ve amaç değeri $\beta \log Z$ ile virgülden sonra altı basamağa kadar eşleşir.

<!--en:ee151e74-->
### Kapalı Biçimin Dört Sonucu

<!--en:ef367dee-->
**Ceza olmadan optimum bir nokta kütlesidir.** :eqref:`eq_kl_optimum` içinde $\beta \to 0$ limitini almak tüm kütleyi en yüksek ödüllü eyleme ya da eşitlik durumunda referansın eşit kalan küme üzerindeki dağılımına gönderir. Bu, çözümü argmax olan düzenlileştirilmemiş problemdir. Bu ifade belirli bir eğitim çalıştırmasının seyrini değil, optimumu ilgilendirir. :numref:`sec_ppo` içindeki PPO politikasının entropisi eğitim sırasında düşmüştü; bu da PPO'nun hafif entropi düzenlileştirmeli amacının neredeyse belirlenimci optimumuna doğru hareketle tutarlıdır. Daha büyük ağırlıklı bir ceza ise rastlantısal bir politikayı optimal kılar.

<!--en:fd0b6592-->
**Katsayı referans ile argmax arasında aradeğerleme yapar.** Çok büyük ve çok küçük bir $\beta$ değerinde kapalı biçim şöyledir:

<!--en:413ca2b2-->
Büyük $\beta$ referansı yeniden üretir, küçük $\beta$ açgözlüdür ve aradaki her politika belirli bir $\beta$ değeri için tam optimumdur.

<!--en:09d1f14c-->
**Tekdüze bir referans cezayı entropi bonusuna dönüştürür.** Tekdüze bir referansa karşı $D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log |\mathcal{A}| - H(\pi)$ olduğundan, ceza entropi için bir $\beta H(\pi)$ bonusu artı bir sabittir ve :eqref:`eq_kl_objective` ifadesi *maksimum entropi* amacına dönüşür. Kapalı biçim ödülün bir softmax dağılımına özelleşir:

<!--en:fb4e22b1-->
Bu, :numref:`sec_policygradient` içindeki softmax politikalarının biçimidir. Sıcaklığı $\beta$ olan :numref:`sec_exploration` içindeki Boltzmann keşif kuralı bu nedenle entropi bonuslu tek adımlı bir amacın tam optimumudur.

<!--en:3a4635a7-->
**Optimum bir sonsal dağılımdır.** :eqref:`eq_kl_optimum` kapalı biçimi Bayes kuralı biçimindedir: $\pi_{\textrm{ref}}$ bir önsel, $e^{r/\beta}$ normalleştirilmemiş bir olabilirlik, $\pi^\star$ sonsal dağılım ve $Z$ normalleştiricidir. Çıkarım olarak denetim yöntemleri bu özdeşlik üzerine kurulur; ödülleri optimalite adlı bir olayın log-olabilirlikleri olarak ve düzenlileştirmeli politika optimizasyonunu da değişimsel çıkarım olarak okur :cite:`Levine.2018,Korbak.Perez.Buckley.2022`.

<!--en:5c57fe22-->
### Tek Karar Sınırı

<!--en:a75526a0-->
Her $\beta$ beklenen bir ödül ve referanstan bir ıraksamayla tek bir optimum verir. $\beta$ değerini taramak her ıraksamada ulaşılabilen en iyi ödülü, yani *ödül-ıraksama sınırını* çizer:

<!--en:0b136b8a-->
Sınır referansın ortalama ödülü olan $1.15$ değerinden başlar ve ıraksaması $\log(1/0.15) = 1.90$ nat olan en iyi eylem üzerindeki nokta kütlesinde sona erer. Artan ve içbükeydir; $\beta$ optimumundaki eğimi $\beta$ değerine eşittir (alıştırma :exref:`ex_regularized-frontier-is-concave`), dolayısıyla her ek nat daha az ödül getirir. :numref:`fig_rl_kl_tilting` içindeki iki satır bu eğri üzerindeki iki noktadır. Referanstan $N$ yanıt çekip en yüksek ödüllü olanı tutan $N$-içinden-en-iyi örneklemesi hiçbir eğitim olmaksızın aynı eksen boyunca ilerler: referanstan ıraksaması en çok $\log N - (N-1)/N$, yani $N = 16$ için yaklaşık $1.8$ nat düzeyindedir :cite:`Gao.Schulman.Hilton.2023`. Izgara dünyasında da aynı türden eğriyi çizeceğiz, ancak ona optimize edilen ödül yerine gerçek ödülle not vereceğiz.

<!--en:86785d58-->
### Güven Bölgesi ve Ceza Karşılaştırması

<!--en:bed9e39b-->
Güven bölgeleri ve sabit referans cezası KL ıraksamasını farklı rollerde kullanır.

<!--en:eefab72b-->
> **KL ıraksamasının iki kullanımı.** Bir **güven bölgesi** (:numref:`sec_ppo`), *önceki yinelemeden* olan ıraksamayı ölçer. Her güncellemeyi sınırlar, yerel bir yaklaşıklığı korur ve referansı her güncellemeden sonra hareket eder. Bir **sabit referans cezası** (bu kısım) ise amacın bir parçasıdır ve optimumu :eqref:`eq_kl_optimum` noktasına taşır. Dil modellerinin PPO tarzı ince ayarı her ikisini de kullanır: kararlı güncellemeler için örnekleme politikasına göre kırpılmış bir vekil amaç ve nihai politikayı denetlemek için dondurulmuş başlangıç modeline göre bir ödül cezası :cite:`ouyang2022training`.

<!--en:1b3b3608-->
Kapalı biçim, tek başına bir güven bölgesinin nereye götürdüğünü gösterir. Her güncellemenin $\pi_0 = \pi_{\textrm{ref}}$ noktasından başlayarak önceki yinelemeden olan ıraksama üzerinde bir $\tilde{\beta}$ ağırlığıyla kendi güven bölgesi problemini tam olarak çözdüğünü, yani $\pi_{k+1} = \operatorname{argmax}_\pi \mathbb{E}_\pi[r] - \tilde{\beta} D_{\textrm{KL}}(\pi \Vert \pi_k)$ olduğunu varsayın. Önermeye göre her adım politikayı $e^{r/\tilde{\beta}}$ ile çarpar; dolayısıyla $k$ adımdan sonra

<!--en:fa291fc4-->
yani $\tilde{\beta}/k$ katsayılı kapalı biçim elde edilir. $k$ büyüdükçe katsayı sıfıra gider ve yinelemeler en iyi eylem üzerindeki nokta kütlesine yaklaşır. Güven bölgesi yolu şekillendirir ama varış noktasını değiştirmez; yinelemelerin nereye yakınsadığını yalnızca sabit bir referans değiştirir (alıştırma :exref:`ex_regularized-moving-reference`).

<!--en:c8649d96-->
### Iraksamanın Yönü

<!--en:5fd7646b-->
$D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ cezası, :numref:`sec_mdl-fwd-vs-rev-kl` sınıflandırmasındaki *ters* ıraksamadır ve politikanın kendi örneklemlerinden tahmin edilebilen $\pi$ altındaki bir beklentidir. Kapalı biçim, ödülü en iyinin $\Delta(a) > 0$ kadar gerisinde kalan bir $a$ eylemine nasıl davrandığını gösterir: en iyi eyleme kıyasla $\pi^\star$ altındaki olasılığı kendi referans olasılığı çarpı $e^{-\Delta(a)/\beta}$ değeridir. İleri yönlü $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$ cezası ise referansın seçtiği herhangi bir eylemi düşüren bir politika için sonsuzdur ve optimumu her eylemi referans olasılığının $\beta / \Delta(a)$ mertebesindeki katı olan bir tabanda tutar (alıştırma :exref:`ex_regularized-forward-kl-penalty`). Her iki yön de her $\beta > 0$ için referansın seçtiği her eylemi pozitif olasılıkta tutar. Farkları, $\beta$ küçüldükçe zayıf eylemlerin ne kadar hızlı sönümlendiğindedir: ters ceza altında $1/\beta$ cinsinden üstel, ileri ceza altında ise yalnızca $\beta$ cinsinden doğrusal hızla.

<!--en:c2e395fc-->
## Yumuşak Geri Aktarım

<!--en:47ba30c4-->
Izgara dünyası tek bir karardan ibaret değildir. Bir MDP'de ceza her adımda kesilir ve durum $0$'dan başlayan amaç şuna dönüşür:

<!--en:b4ee811c-->
Her durumda politika az önce çözülen türden tek kararlı bir problemle karşılaşır. Soru, o kararın hangi ödülle eğilmesi gerektiğidir.

<!--en:98f74941-->
### Sondan Bir Adım Önce

<!--en:a8b4f3bf-->
Bir epizodun son kararında bir eylemin değeri kendi ödülüdür ve önerme harfiyen geçerlidir: oradaki optimum $e^{r/\beta}$ ile eğilmiş referanstır ve durumun değeri $\beta \log Z$ olur. Bir adım öncesinde ise bir eylemin değeri kendi ödülü artı götürdüğü durumun değeridir. Bu değer, *oradaki* optimal politikanın ceza altında ulaştığı $\beta \log Z$ değeridir ve orada ulaşılabilir en iyi ödülden daha küçüktür. Son adımdaki optimal politika en iyi eylemi yalnızca belirli bir olasılıkla seçer ve ayrıca cezayı da öder.

<!--en:79cc524d-->
İki adımlı bir örnek bu farkı somutlaştırır. $\beta = 2$ ile :numref:`fig_rl_kl_tilting` içindeki beş eylemli karar bir epizodun son adımı olsun; en iyi ödülü $3$ olmasına karşın değeri $\beta \log Z = 1.44$ düzeyindedir. Bir adım öncesinde etmen, anında hiçbir ödeme yapmayan bu karara girmek ile kesin $2$ ödülüyle durmak arasında seçim yapar; referans her birini ikide bir olasılıkla seçer ve iskonto yoktur. Hücre, ilk kararı bir kez $1.44$ yumuşak değeriyle, bir kez de $3$ en iyi ödülüyle eğer ve her iki iki adımlı politikanın cezalı amacını değerlendirir:

<!--en:00962bd3-->
Yumuşak değerle eğmek optimuma, yani ilk kararın $\beta \log Z$ değerine ulaşır. En iyi ödülle eğmek ise oradaki cezalı politika yalnızca $1.44$ kazandığı halde ikinci karara $3$ değer biçer; bu yüzden oraya gereğinden sık girer ve yaklaşık $0.15$ kaybeder. Eğme işlemi, sonraki her ödülü *ve* sonraki her cezayı hesaba katan değeri kullanmalıdır.

<!--en:f8b3ad01-->
### Yumuşak Değer Yinelemesi

<!--en:2951065b-->
Bu değeri her durumda yazmak genel biçimi verir. Cezalı amaç altında $s$ durumundaki $a$ eyleminin değeri $Q_\beta(s, a)$ ve $s$ durumunun değeri $V_\beta(s)$ olsun. Ödül rolünde $Q_\beta(s, \cdot)$ olmak üzere önermeyi her durumda uyguladığımızda,

<!--en:c0f3833b-->
elde edilir ve optimal politika $\pi_\beta(a \mid s) \propto \pi_{\textrm{ref}}(a \mid s)\, e^{Q_\beta(s, a)/\beta}$ olur. Bunlar, eylemler üzerindeki maksimumun yerini referans ağırlıklı bir log-sum-exp işleminin, yani $\beta \to 0$ iken referansın desteği üzerindeki katı maksimuma yakınsayan bir *yumuşak maksimumun* aldığı :numref:`sec_valueiter` içindeki Bellman optimalite denklemleridir. :numref:`sec_qlearning` içinde gösterildiği gibi eylem değerleri gürültülü tahminler olduğunda katı maksimum yukarı yönlü yanlıdır; dışbükey olan log-sum-exp de yukarı yönlü yanlıdır, yalnızca bu yanlılık daha az keskindir. Tekdüze bir referansla bu yöntem, maksimum entropili pekiştirmeli öğrenmenin yumuşak değer yinelemesidir.

<!--en:b5fdcdf6-->
Değer yinelemesi katı denklemleri $V = 0$ başlangıcından $V \leftarrow \max_a \textrm{backup}(V)$ taramasıyla çözmüştü. Yumuşak maksimumla yapılan aynı tarama :eqref:`eq_soft_backup` sistemini çözer. Katı taramanın daralma olduğunu gösteren ispat (:numref:`subsec_vi_contraction`), maksimumun yalnızca iki özelliğini kullanmıştı: monotondur ve her girdiye bir sabit eklemek maksimuma da o sabiti ekler. Yumuşak maksimum bu iki özelliğe de sahiptir; dolayısıyla yumuşak tarama da her $\beta > 0$ ve her referans için bir $\gamma$-daralmadır (alıştırma :exref:`ex_regularized-soft-backup-transplanted`). `soft_max`, sayısal kararlılık için satırın maksimumunu çıkardıktan sonra bir eylem değerleri dizisinin her satırının yumuşak maksimumunu hesaplar ve onunla birlikte eğilmiş politikayı döndürür. `soft_v`, `backup` ardından `soft_max` taraması yapar:

<!--en:fb3276ac-->
### KL Bütçesine Karşı Gerçek Getiri

<!--en:3a317166-->
Şimdi tek bir değişiklikle ızgara dünyasında sınırı çiziyoruz: optimize edici uydurulmuş $\hat r$ ödülünü görür, biz ise gerçek ödülle not veririz. $10$ düzeyinden $10^{-2.5}$ düzeyine inen $36$ farklı $\beta$ değerinin her biri için `soft_v`, $\hat r$ için tam cezalı optimum $\pi_\beta$ politikasını hesaplar ve biz onun gerçek getirisini, uydurulmuş getirisini ve referanstan ıraksamasını kaydederiz. Iraksama için MDP amacının durum $0$'dan başlayan $\mathbb{E}_{\pi_\beta}\big[\sum_t \gamma^t D_{\textrm{KL}}\big(\pi_\beta(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t)\big)\big]$ cezasını kullanırız. Bu büyüklük, her epizot ayrıca her adımdan sonra $1 - \gamma$ olasılıkla sona erdiğinde $\pi_\beta$ ve $\pi_{\textrm{ref}}$ politikalarının ürettiği yörünge dağılımları arasındaki KL ıraksamasıdır (alıştırma :exref:`ex_regularized-trajectory-divergence`). Kod, durum başına `kl` ıraksamalarını $\pi_\beta$ geçiş matrisiyle yapılan tek bir doğrusal çözümün sağladığı, durum $0$'dan her duruma beklenen iskontolu ziyaret sayısı olan `visits` ile ağırlıklandırır. Ayrıca tarama boyunca :eqref:`eq_soft_backup` ifadesinin en büyük artığını da kaydeder:

<!--en:b89dce5e-->
Çizimdeki her nokta cezalı amacın tam bir optimumudur; en büyük Bellman artığı $10^{-10}$ değerinin altındadır. Uydurulmuş getiri baştan sona yükselir ve tam optimumlar için yükselmek zorundadır. $\beta_1 < \beta_2$ ise ve optimumlar $J_1, J_2$ uydurulmuş getirileri ile $D_1, D_2$ ıraksamalarına sahipse, optimalite $J_1 - \beta_1 D_1 \geq J_2 - \beta_1 D_2$ ve $J_2 - \beta_2 D_2 \geq J_1 - \beta_2 D_1$ eşitsizliklerini verir. İkisini toplamak $(\beta_2 - \beta_1)(D_1 - D_2) \geq 0$, yani $D_1 \geq D_2$ sonucunu verir ve ardından ilk eşitsizlik $J_1 \geq J_2$ sonucunu verir.

<!--en:086a5e43-->
Gerçek getiri farklı davranır. Referansın $-0.12$ değerinden $3.7$ nat düzeyinde gerçek optimum $+0.59$ yakını olan $+0.53$ değerine yükselir ve ardından politika tehlike şeridi üzerinde yoğunlaştıkça $-1.83$ değerine düşer. Uydurulmuş ödül üzerinde ölçülü bir itki gerçek getiriyi iyileştirirken, daha güçlü bir itki verilerin hiç ölçmediği hamleleri istismar eder. $24$ tercih veri kümesi genelinde zirve birkaç nat düzeyinde yaklaşık $+0.5$ ile optimum $+0.59$ arasında yer alır ve $21$ veri kümesinde gerçek getiri zirveden sonra düşer. Diğer üçünde taranan aralık içinde düşmez: birinde uydurulmuş optimum gerçek optimumdur, ikisinde ise güvenli ve tehlikeli rotaların uydurulmuş değerleri neredeyse başa baş gelir ve cezalı optimum $\beta = 10^{-2.5}$ değerine kadar güvenli rotayı korur. Zirvenin referanstan ne kadar uzakta durduğu ve düşüşün ne kadar derine indiği, karşılaştırmaların tehlikeyi ne kadar iyi kapsadığına ve maliyetinin ne olduğuna bağlıdır. :citet:`Gao.Schulman.Hilton.2023`, öğrenilmiş bir ödül modeline karşı optimize edilen ve ayrılmış bir ödül modeliyle not verilen dil modelleri için de aynı yükseliş ve düşüşü ölçtü.

<!--en:3436b4dd-->
Gerçek getirinin zirvesi, yalnızca monoton olarak yükselen uydurulmuş eğriyi gören optimize edici için görünmezdir. Uygulamada $\beta$ bu nedenle politikanın üzerinde eğitildiği ödül modelinden başka bir şeye, yani ayrılmış karşılaştırmalara, insan yargılarına veya bir denetleyiciye karşı değerlendirilmesiyle seçilir. Tekdüze bir referansla aynı ceza bir entropi bonusudur ve :numref:`sec_sac` sürekli eylemler için bunu maksimize eden politika dışı bir aktör-eleştirmen kurar. Eleştirmeni, log-sum-exp geri aktarımını yinelemek yerine entropi bonuslu ödül altında kendi politikasını değerlendirir; önermenin ispatındaki özdeşlik uyarınca politika eğilmiş politika olduğunda ikisi çakışır. :numref:`sec_rl_sequences` ise :eqref:`eq_kl_optimum` kapalı biçimini :numref:`chap_reinforcement_learning` içindeki doğrulayıcı görevine uygular ve orada kaçamak bir yanıtın ne zaman kazandırmayı bıraktığı $\beta$ eşiğini öngörür. Şimdiye kadarki her yöntem mevcut politikanın taze örneklerinden ya da bilinen bir modelden öğrendi; :numref:`sec_dqn` ise bir ağın tıpkı :numref:`sec_qlearning` içindeki Q-tablosunun yaptığı gibi herhangi bir politikanın saklanan geçişlerinden eylem değerlerini öğrenip öğrenemeyeceğini sorar.

<!--en:30ac03ff-->
## Özet

<!--en:ee16d8bf-->
Karşılaştırmalara uydurulan bir ödül yalnızca karşılaştırmaların bulunduğu yerde doğrudur. Ortak bir başlangıçtan çıkan yörüngeler arasındaki karşılaştırmalar ödülün potansiyel şekillendirmesini göremez ve verilerin hiç kapsamadığı çiftler uyumun başladığı değeri korur. Bir optimize edici bu boşlukları istismar eder: ızgara dünyasında uydurulmuş ödül üzerindeki plan, referansın nadiren girdiği tehlike hücrelerinin içinden yürür. Referanstan olan KL ıraksamasını cezalandırmak amacı değiştirir ve tam optimumu $\beta \log Z$ değeriyle $e^{r/\beta}$ çarpanıyla eğilmiş referanstır; tekdüze bir referans cezayı entropi bonusuna dönüştürür. Bir MDP'de eğme işlemi, maksimumun yerinde log-sum-exp bulunan bir Bellman denklemini sağlayan yumuşak eylem değerini kullanır. Cezanın ağırlığı tarandığında uydurulmuş getiri monoton olarak yükselirken gerçek getiri ölçülü bir ıraksamada zirve yapıp ardından düşer; bu nedenle ağırlık, optimize edicinin görmediği bir değerlendirmeyle seçilmelidir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:7c33e22b-->
1. **Tanımlanabilirlik ve ölçek.** :eqref:`eq_bradley_terry` Bradley-Terry
   modeli, aynı $x$ istemine verilen iki $y$ ve $y'$ yanıtının
   karşılaştırmalarına uydurulur.
    1. İstemin herhangi bir $f$ fonksiyonu için $r(x, y)$ yerine
       $r(x, y) + f(x)$ koymanın bu tür her veri kümesinin olabilirliğini
       değiştirmediğini gösterin. Tersine, veri kümesi ne zaman $x$ istemine
       verilen iki yanıtı karşılaştırırsa onları bir kenarla birleştirin.
       Karşılaştırılan her çifte aynı tercih olasılığını atayan iki ödülün bu
       çizgenin her bağlantılı bileşeni üzerinde bir sabit kadar farklılaştığını
       gösterin. Tek bir istemin çizgesi birkaç bileşene sahip olduğunda ne
       tanımlanabilir?
    1. Etiketleyicilerin bir $\omega > 0$ tutarlılığı için
       $P(y \succ y') = \sigma\big(\omega\, (r^*(x, y) - r^*(x, y'))\big)$
       uyarınca etiketleme yaptığını ve sınırsız veri üzerinde maksimum
       olabilirlikle :eqref:`eq_bradley_terry` modelinin uydurulduğunu varsayın.
       Uyum hangi ödülü geri kazanır?
    1. $\beta$ katsayısında uydurulmuş ödül için :eqref:`eq_kl_optimum`
       optimumunun, $\beta / \omega$ katsayısında $r^*$ için optimum olduğunu
       gösterin. $\beta$ değerinin bir etiketleyici havuzunun etiketlerine
       uydurulan bir ödül modeline karşı ayarlandığını varsayın. Daha az tutarlı
       bir havuzun, yani daha küçük bir $\omega$ değerine sahip bir havuzun
       etiketlerine uydurulan bir ödül modeli için aynı $\beta$ ne kadar güçlü
       bir cezadır?
   :exlabel:`ex_regularized-identifiability`

<!--en:04925396-->
1. [code] **Yörünge ıraksaması.** Durum $0$'dan başlatılan bir $\pi$
   politikasının sabit bir $T$ ufkuna sahip
   $\tau = (s_0, a_0, s_1, a_1, \ldots, s_T)$ yörüngesini üretme olasılığını
   $p_\pi(\tau)$ ile gösterelim.
    1. Şunu gösterin:
       $$D_{\textrm{KL}}\big(p_\pi \Vert p_{\pi_{\textrm{ref}}}\big) = \mathbb{E}_\pi\Big[\sum_{t=0}^{T-1} D_{\textrm{KL}}\big(\pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t)\big)\Big].$$
       $p_\pi(\tau)$ içindeki hangi çarpanlar sadeleşir ve bu sayede ıraksama
       neden geçişlerin bir modeli olmadan $\pi$ yörüngelerinden tahmin
       edilebilir?
    1. Bunun yerine yörünge, eylemlerden bağımsız olarak her adımdan sonra
       $1 - \gamma$ olasılıkla sona ersin. İki yörünge dağılımı arasındaki
       ıraksamanın, :numref:`subsec_kl_budget` taramasının `visits @ kl` olarak
       `kls` listesine eklediği durum başına ıraksamaların iskontolu toplamına
       dönüştüğünü gösterin.
    1. Bu taramada gerçek getirinin zirvesindeki $\pi_\beta$ politikasını alın.
       Logaritma eleman bazında alınıp $\mathbf{c}(\tau)$ gibi düzleştirilmek
       üzere, `sample_traj(mdp, pi, rng, T=400)` çağrısından gelen 2000 yörünge
       üzerinden $\mathbf{c}(\tau)^\top \log(\pi_\beta / \pi_{\textrm{ref}})$
       ortalamasını hesaplayın ve ortalamayı zirvede yazdırılan $3.7$ nat
       ıraksamasıyla karşılaştırın. Yörünge başına değerlerin bazıları
       negatiftir. Bu durum neden Gibbs eşitsizliğiyle çelişmez?
   :exlabel:`ex_regularized-trajectory-divergence`

<!--en:c36bea5f-->
1. [code] **Göl üzerinde yumuşak geri aktarım.** :numref:`subsec_vi_contraction`
   içindeki ispat maksimumun tek bir özelliğini kullanmıştı:
   $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$.
    1. $m_\beta(f) = \beta \log \sum_a \pi_{\textrm{ref}}(a)\, e^{f(a) / \beta}$
       olsun. $m_\beta$ fonksiyonunun monoton olduğunu ve her $c$ sabiti için
       $m_\beta(f + c) = m_\beta(f) + c$ sağladığını gösterin ve buradan
       $m_\beta$ fonksiyonunun maksimumla aynı özelliği sağladığını çıkarın.
       :eqref:`eq_soft_backup` geri aktarımının her $\beta > 0$ ve her referans
       için bir $\gamma$-daralma olduğu sonucuna varın.
    1. `soft_v` fonksiyonunu tekdüze bir referansla bir `d2l.TabularMDP` olarak
       kurulan :numref:`sec_valueiter` içindeki kaygan göle uygulayın.
       $10^{-4}$ ile $10^2$ arasındaki logaritmik bir ızgara üzerinde $\beta$
       karşısında $V_\beta(s_0)$ eğrisini çizin. Eğri iki ucunda
       :numref:`sec_valueiter` içinde hesaplanan hangi iki değere yaklaşır?
       Düzenlileştirmeli amaçla eğrinin neden monoton olduğunu açıklayın.
    1. Yaklaşık hangi $\beta$ değerinde $V_\beta(s_0)$ iki limitin tam ortasında
       yer alır? Bu katsayıyı gölün optimal eylem değerleri $Q^*(s_0, a)$
       arasındaki farklarla karşılaştırın.
   :exlabel:`ex_regularized-soft-backup-transplanted`

<!--en:59667d0f-->
1. [extended] **Sinirsel ödül modelleri.** ● `r_hat` için yapılan doğrusal uyum
   verisi olmayan çiftleri sıfır yakınında bırakırken, sinirsel bir ödül modeli
   tümevarımsal yanlılığına göre dışdeğerleme yapar. 64 ağırlıktan oluşan `w`
   yerine, 64 ReLU birimli iki gizli katmana ve her durum-eylem çifti için bir
   çıktıya sahip çok katmanlı bir algılayıcının çıktılarını koyun ve hedefin
   satırını sıfıra ayarlayın. Aynı `D` ve `y` üzerinde Bradley-Terry negatif
   log-olabilirliği ve $0.01$ öğrenme oranlı Adam ile 2000 tam yığın adımı
   boyunca eğitin.
    1. Girdisi durumun ve eylemin one-hot kodu olan bir model ile girdisi
       durumun $[0, 1]$ aralığına ölçeklenmiş iki ızgara koordinatı ve eylemin
       one-hot kodu olan bir modeli dörder tohumla eğitin. Her model için `core`
       üzerindeki karekök ortalama kare hatasını, tehlike hücrelerine giren
       `into` hamlelerinin uydurulmuş ödüllerini ve `plan` politikasının gerçek
       getirisini raporlayın.
    1. Uydurulmuş her ödül üzerinde :numref:`subsec_kl_budget` taramasını
       tekrarlayın. Hangi gösterim cezaya ihtiyaç duyar? Girdisinin hangi
       özelliği bu farkı açıklar?
   :exlabel:`ex_regularized-neural-reward-models`

<!--en:3547baff-->
1. **Sınırın eğimi.** ● $u = 1 / \beta$ yazalım ve $R(u)$ ile $D(u)$,
   :eqref:`eq_kl_optimum` optimumunun beklenen ödülünü ve
   $D_{\textrm{KL}}(\pi^\star \Vert \pi_{\textrm{ref}})$ ıraksamasını göstersin.
    1. $R(u) = \frac{d}{du} \log Z$ ve $R'(u) = \textrm{Var}_{\pi^\star}(r)$
       olduğunu gösterin. Ardından önermedeki $\beta \log Z$ değerini kullanarak
       $D'(u) = u\, \textrm{Var}_{\pi^\star}(r)$ olduğunu gösterin.
    1. `front` ve `kl_f` ile çizilen sınırın $\pi^\star$ noktasında $\beta$
       eğimine sahip olduğu ve $r$, $\pi_{\textrm{ref}}$ desteği üzerinde sabit
       olmadığı sürece artan ve içbükey olduğu sonucuna varın.
    1. $\pi^\star$ dağılımının $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) \leq D(u)$
       kısıtı altında $\max_\pi \mathbb{E}_\pi[r]$ kısıtlı problemini de
       çözdüğünü gösterin. $\beta$ kısıtlı problemin hangi niceliğine dönüşür?
    1. $N$-içinden-en-iyi örneklemesi $\pi_{\textrm{ref}}$ dağılımından $N$
       bağımsız örneklem çeker ve en yüksek ödüllü olanı tutar. Referans altında
       ödül sürekli bir dağılıma sahip olduğunda, $N$-içinden-en-iyi
       dağılımının referanstan ıraksamasının $\log N - (N-1)/N$ olduğunu
       gösterin. Ödülleri birbirinden farklı ve artan olan beş eylemli `p_ref`,
       `r` haydudu için, $F(a)$ değeri $a$ eylemine kadarki eylemlerin referans
       olasılığı olmak üzere $N$-içinden-en-iyi yöntemi $a$ eylemini
       $F(a)^N - F(a-1)^N$ olasılıkla seçer. $N = 1, \ldots, 16$ için beklenen
       ödülünü `front` ve `kl_f` ile birlikte ıraksamasına karşı çizin. Sınıra
       ne kadar yaklaşır ve ıraksaması $\log N - (N-1)/N$ değerinin altında
       kalır mı?
   :exlabel:`ex_regularized-frontier-is-concave`

<!--en:693808f2-->
1. **Hareketli bir referans.** ● :numref:`sec_ppo` içindeki güven bölgesi önceki
   yinelemeden olan ıraksamayı ölçer. Bu kısım, $\pi_0 = \pi_{\textrm{ref}}$
   noktasından başlatılan idealleştirilmiş
   $\pi_{k+1} = \operatorname{argmax}_\pi\ \mathbb{E}_\pi[r] - \tilde{\beta}\, D_{\textrm{KL}}(\pi \Vert \pi_k)$
   güncellemesinin argmax çözümüne yakınsadığını gösterdi.
    1. Şimdi PPO tarzı ince ayarın yaptığı gibi :eqref:`eq_kl_objective`
       içindeki sabit referans cezasını ekleyin; böylece $\pi_{k+1}$ şunu
       maksimize etsin:
       $$\mathbb{E}_\pi[r] - \beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) - \tilde{\beta}\, D_{\textrm{KL}}(\pi \Vert \pi_k).$$
       Bir sabite kadar şunu gösterin:
       $$\log \pi_{k+1} = \frac{\beta \log \pi_{\textrm{ref}} + \tilde{\beta} \log \pi_k + r}{\beta + \tilde{\beta}},$$
       ve $\pi_k$ dizisinin limitini bulun. Limiti hangi katsayı belirler?
       Limite ne kadar hızlı yaklaşılır?
    1. (a) şıkkındaki özyinelemenin uygun bir adım boyuyla `solve_kl`
       güncellemesi olduğunu gösterin ve bu adım boyunu $\beta$ ile
       $\tilde{\beta}$ cinsinden ifade edin. `solve_kl` fonksiyonunun yakınsak
       adım boylarından hangilerinin bir güven bölgesi yorumu yoktur?
   :exlabel:`ex_regularized-moving-reference`

<!--en:e63cf181-->
1. [code] **İleri KL cezası.** ● :numref:`subsec_kl_direction` içinde
   :eqref:`eq_kl_objective` ters ıraksaması ileri yönlü olanla karşılaştırılır.
   Cezayı ileri ıraksamayla değiştirin:
   $$\max_\pi\ \mathbb{E}_{a \sim \pi}\big[r(a)\big] - \beta\, D_{\textrm{KL}}\big(\pi_{\textrm{ref}} \Vert \pi\big).$$
    1. $\sum_a \pi(a) = 1$ kısıtı için bir $m$ çarpanı tanımlayın ve bu
       olasılıkların toplamını bire eşitleyen biricik $m > \max_a r(a)$ değeri
       için optimumun $\pi(a) = \beta\, \pi_{\textrm{ref}}(a) / (m - r(a))$
       olduğunu gösterin.
    1. Optimal olmayan bir $a$ eyleminin ödül farkı
       $\Delta(a) = \max_{a'} r(a') - r(a) > 0$ olsun. $\beta \to 0$ iken
       $\pi(a) / \pi_{\textrm{ref}}(a)$ oranı ileri ceza altında ne kadar hızlı,
       ters ceza altında ne kadar hızlı sıfıra gider?
    1. Beş eylemli `p_ref`, `r` haydudu için $m$ üzerinde ikiye bölme yöntemiyle
       ileri optimumu hesaplayın. Her ceza için optimumun beklenen ödülünün
       $2.9$ olduğu $\beta$ değerini bulun ve iki optimumu eylem eylem
       karşılaştırın. İleri ceza altında hangi eylemler daha fazla olasılık alır
       ve bu durum :numref:`subsec_kl_direction` ile nasıl örtüşür?
   :exlabel:`ex_regularized-forward-kl-penalty`

<!--en:0f5b6bb5-->
[Tartışmalar](https://d2l.discourse.group/t/36803)

<!--en:60efa131-->
KL Düzenlileştirmeli Politika Optimizasyonu ve Ödül Hilesi<br>**Bradley-Terry tercihleri · potansiyel şekillendirme değişmezliği · Goodhart yasası · üstel eğimli optimum · yumuşak değer yinelemesi**

<!--en:62e11ffe-->
::: {.slide title="Ödülün Karşılaştırmalardan Öğrenilmesi Gerektiğinde"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:c9a7dd85-->
- **RLHF boru hattı:** Bir $\pi_{\textrm{ref}}$ referans politikasını açın, $\tau \succ \tau'$ ikili insan karşılaştırmalarına bir $\hat{r}$ ödül modeli uydurun ve $\hat{r}$ karşısında bir politikayı optimize edin.

<!--en:000286a9-->
- **Ödül hilesi (Goodhart yasası):** $\hat{r}$ yalnızca $\pi_{\textrm{ref}}$ desteği üzerinde doğru olduğundan, düzenlileştirilmemiş bir politika $-\beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ ile demirlenmedikçe destek dışı kör noktaları istismar eder.

<!--en:0a23d353-->
::: {.slide title="Gizli Gerçek Ödüllü 4×4 Izgara Dünyası Kıyaslaması"}

<!--en:1d93fbaf-->
[Deneysel Kıyaslama]{.kicker}

<!--en:92ce2519-->
- Ödül öğrenmeyi ve istismarı kesin referans karşısında denetlemek için başlangıç durumu $0$ (S) ile yutucu hedef $15$ (G, $+1.0$) arasında belirlenimci bir $4 \times 4$ ızgara dünyası ($\gamma = 0.95$) kuruyoruz:
  - Sıradan hamlelerin maliyeti $-0.04$, iki **tehlike hücresine** ($5$ ve $6$) girmenin maliyeti ise **$-1.50$** düzeyindedir.

<!--en:6a599203-->
- Referans politikası $\pi_{\textrm{ref}}(a \mid s) \propto \exp(Q^*(s, a)/0.25)$ yetkin ama tereddütlüdür: tehlike şeridinden kaçınır ($p \approx e^{-6}$) ve tehlike girişlerini $1{,}000$ açılımın yalnızca $2$–$4$ tanesinde ziyaret eder.

<!--en:0ba5d7c3-->
::: {.slide title="Bradley-Terry Regresyonuyla Bir Ödül Modeli Uydurma"}

<!--en:fe8f9b16-->
[Tercih Öğrenme]{.kicker}

<!--en:0029343d-->
- **İskontolu sayımlarda doğrusallık:** $c_{s,a}(\tau) = \sum_{t:(s_t,a_t)=(s,a)} \gamma^t$ ile yörünge getirisi $r(\tau) = \mathbf{c}(\tau)^\top \mathbf{r}$ olur.

<!--en:d66b1b22-->
- **Lojistik regresyon:** $6{,}000$ karşılaştırma üzerinde $\hat{\mathbf{r}}$ uydurmak, $\mathbf{c}(\tau) - \mathbf{c}(\tau')$ sayım farkları üzerinde $L_2$ düzenlileştirmeli lojistik regresyondur ($\lambda_{\textrm{wd}} = 0.02$).

<!--en:b1640cab-->
::: {.slide title="Uydurulmuş Ödülün Doğru Olduğu ve Başarısız Olduğu Yerler"}

<!--en:39eac7ed-->
[Destek Kapsaması]{.kicker}

<!--en:c76fc4fb-->
64 durum-eylem çiftinin tamamında uydurulmuş $\hat{r}$ ödülünü incelemek, iyi örneklenmiş ve seyrek bölgeler arasında keskin bir ayrım ortaya koyar:

<!--en:87bb6358-->
**Seyrek Veri Kör Noktası:** Tehlike hücrelerine ($5$ ve $6$) giren hamleler $1{,}000$ epizodun yalnızca $2$–$4$ tanesinde göründüğünden, ağırlık sönümü bunların uydurulmuş ödüllerini gerçek maliyetleri olan **$-1.50$** yerine **$0.00$** yakınında tutar.

<!--en:63dd8438-->
::: {.slide title="Karşılaştırmalar Potansiyel Tabanlı Şekillendirmeyi Neden Göremez?"}

<!--en:0eddf6f1-->
[Tanımlanabilirlik ve Şekillendirme]{.kicker}

<!--en:74c5a004-->
Sıradan adım maliyetleri yalnızca $0.04$ iken sık ziyaret edilen 46 `core` çifti üzerindeki RMS hatası neden $0.193$ düzeyindedir?

<!--en:4698005e-->
- **Potansiyel şekillendirme değişmezliği:** $\gamma \Phi(s') - \Phi(s)$ eklemek ($\Phi(\textrm{goal}) = 0$ ile), $s_0$ durumundan hedefe ulaşan her yörünge boyunca teleskopik sadeleşerek her $r(\tau)$ getirisini aynı $-\Phi(s_0)$ sabiti kadar kaydırır.

<!--en:deeb709f-->
- Herhangi bir $r(\tau) - r(\tau')$ karşılaştırmasında sabit $-\Phi(s_0)$ kayması tamamen sadeleşir; bu yüzden ikili tercihler $r$ ödülünü yalnızca bir $\Phi$ potansiyeline kadar tanımlar:

<!--en:d56ea940-->
- Ağırlık sönümü en küçük normlu temsilciyi ($\Phi(0) \approx 0.78$) seçerek sıradan hamleleri $\approx -0.08$ olarak fiyatlandırır; bu da ölçülemeyen tehlike hamlelerinin ($\hat{r} \approx 0$) normal adımlardan *daha ucuz* görünmesine yol açar.

<!--en:6f9406e3-->
::: {.slide title="İş Başında Ödül Hilesi: Tehlike Hücrelerinden Geçme"}

<!--en:b1153ea4-->
[Goodhart Yasası]{.kicker}

<!--en:1ba78b97-->
Uydurulmuş $\hat{r}$ ödülü üzerinde tam değer yinelemesi (`plan`) çalıştırıp elde edilen belirlenimci politikayı hem $\hat{r}$ hem de gizli gerçek ödül $r^*$ altında değerlendirdiğimizde:

<!--en:00918c00-->
- **Kör noktayı istismar etme:** $\hat{r}$ altında her iki tehlike hücresinin tam içinden geçen en kısa $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$ yolu $-0.03$ puan alır (gerçek optimal yolun $-0.24$ puanını geçerek), ancak $r^*$ altında yıkıcı bir **$-2.11$** kazanır.

<!--en:0c50eab9-->
- 24 bağımsız tercih veri kümesi genelinde $\hat{r}$ üzerinde planlama yapmak 19 veri kümesinde tehlikelerin içinden yürür ve 4 veri kümesinde sonsuza dek döngüye girer.

<!--en:0ea9374f-->
::: {.slide title="Tek Kararlı KL Düzenlileştirmeli Amaç"}

<!--en:1eacb2e4-->
[KL Düzenlileştirmesi]{.kicker}

<!--en:7df0ddae-->
- **Üstel eğimli optimum:** Herhangi bir $\beta > 0$ için, bölüşüm fonksiyonu $Z = \sum_{a'} \pi_{\textrm{ref}}(a')\,e^{r(a')/\beta}$ olmak üzere $\pi^\star(a) = \frac{1}{Z}\,\pi_{\textrm{ref}}(a)\,e^{r(a)/\beta}$ biçimindedir.

<!--en:046f5163-->
- **Tam optimal değer:** Gibbs eşitsizliği uyarınca herhangi bir $\pi$ politikası $\beta \log Z - \beta D_{\textrm{KL}}(\pi \Vert \pi^\star) \le \beta \log Z$ amaç değerine ulaşır.

<!--en:a321ffd1-->
::: {.slide title="Sıcaklıklar Boyunca Üstel Eğmeyi Görselleştirme"}

<!--en:31c05391-->
[Eğmenin Geometrisi]{.kicker}

<!--en:b4fd3b32-->
- Optimal politika $\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$, eylemleri yalnızca ödüle göre sıralamak yerine referans dağılımını **yeniden ağırlıklandırır**:
  - **Destek korunumu:** $\pi_{\textrm{ref}}(a) = 0$ olan herhangi bir eylem, $r(a)$ değerinden bağımsız olarak $\pi^\star(a) = 0$ kalır.
  - **Hafif eğme ($\beta = 2$):** $\pi_{\textrm{ref}}$ dağılımının $a_2$ noktasındaki çukuru $\pi^\star$ içinde varlığını sürdürür ($D_{\textrm{KL}} = 0.15\text{ nats}$).
  - **Güçlü eğme ($\beta = 0.2$):** Kütle en yüksek ödüllü $a_5$ eylemi üzerinde yoğunlaşır ($D_{\textrm{KL}} = 1.84\text{ nats}$).

<!--en:b2c31340-->
::: {.slide title="Üstellendirilmiş Gradyana Karşı Sayısal Doğrulama"}

<!--en:7433f6af-->
[Doğrulama]{.kicker}

<!--en:abb9a2c7-->
Yinelemeli üstellendirilmiş gradyan yükselişi $\pi \leftarrow \pi \odot \exp\big(\eta(r - \beta \log(\pi/\pi_{\textrm{ref}}))\big)$ çalıştırmak, makine duyarlığına kadar kapalı biçimli $\pi^\star$ çözümünü ve $\beta \log Z$ log-bölüşüm değerini doğrular:

<!--en:fcf3c642-->
::: {.slide title="Kapalı Biçimin Dört Yapısal Sonucu"}

<!--en:53d05ada-->
[Birleştirici Özellikler]{.kicker}

<!--en:1620a229-->
| Özellik / limit | $\pi^\star(a) = \pi_{\textrm{ref}}(a) e^{r(a)/\beta} / Z$ matematiksel özelleşmesi | Pekiştirmeli öğrenme için anlamı |

<!--en:cf62aa33-->
| **1. Düzenlileştirilmemiş limit ($\beta \to 0$)** | $\operatorname{argmax}_{a \in \textrm{supp}(\pi_{\textrm{ref}})} r(a)$ üzerinde yoğunlaşır | Ceza olmadan optimal politika belirlenimcidir |

<!--en:728a8b23-->
| **2. Ağır ceza ($\beta \to \infty$)** | $D_{\textrm{KL}} \to 0$ ile $\pi^\star(a) \to \pi_{\textrm{ref}}(a)$ | $\beta$, $\pi_{\textrm{ref}}$ ile açgözlü argmax arasında düzgün aradeğerleme yapar |

<!--en:4117a45c-->
| **3. Tekdüze referans ($\pi_{\textrm{ref}} = 1/|\mathcal{A}|$)** | $-D_{\textrm{KL}}(\pi \Vert \textrm{unif}) = H(\pi) - \log |\mathcal{A}| \implies \pi^\star = \textrm{softmax}(r/\beta)$ | Maksimum entropili RL (§{sec_sac} SAC) ve Boltzmann keşfi |

<!--en:469539a3-->
| **4. Bayesçi değişimsel biçim** | Önsel $\pi_{\textrm{ref}}(a) \times$ olabilirlik $e^{r(a)/\beta} / Z = \textrm{Posterior } \pi^\star(a)$ | Çıkarım olarak denetim ve doğrudan tercih optimizasyonu (§{sec_rl_sequences}) |

<!--en:4bb0eb0d-->
::: {.slide title="İçbükey Ödül-Iraksama Sınırı"}

<!--en:d58e6851-->
[Pareto Sınırı]{.kicker}

<!--en:f31ba800-->
- $\beta$ değerini $10^{1.5}$ düzeyinden $10^{-1.5}$ düzeyine taramak **ödül-ıraksama sınırını**, yani her $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ KL bütçesinde ulaşılabilen en yüksek beklenen ödülü çizer.

<!--en:ca92b4a5-->
- Sınır $\beta$ eğimiyle kesin artan ve içbükeydir; $\log(1/\pi_{\textrm{ref}}(a^*)) = \log(1/0.15) = 1.90\text{ nats}$ değerinde sona erer.

<!--en:1f231e5f-->
- **$N$-İçinden-En-İyi örneklemesi:** $\pi_{\textrm{ref}}$ dağılımından $N$ örneklem çekip en yüksek puanlı olanı tutmak, $D_{\textrm{KL}} \le \log N - (N-1)/N$ ($N=16$ için $\approx 1.83\text{ nats}$) ile aynı eksen boyunca ilerler.

<!--en:cec7dca3-->
::: {.slide title="Güven Bölgesi ile Sabit Referans Cezası ve KL Yönü"}

<!--en:55980d3b-->
[Kritik Ayrımlar]{.kicker}

<!--en:efb1c591-->
- **Hareketli güven bölgesi (§{sec_ppo}) ve sabit ceza (§{sec_regularized}):** *Önceki yineleme* $\pi_k$ dağılımına olan ıraksamayı cezalandırmak $\pi_k(a) \propto \pi_{\textrm{ref}}(a) e^{k\,r(a)/\tilde{\beta}}$ eğmelerini biriktirir ve yine açgözlü argmax çözümüne yakınsar; varış noktasını yalnızca **dondurulmuş** bir $\pi_{\textrm{ref}}$ değiştirir.

<!--en:053aa4f3-->
- **Ters ve ileri KL:** Ters KL $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ zayıf eylemleri üstel olarak bastırırken ($\propto e^{-\Delta(a)/\beta}$), ileri KL doğrusal bir taban korur ($\approx \beta / \Delta(a)$).

<!--en:dda07cdb-->
::: {.slide title="Çok Adımlı Kararlar: Neden Yumuşak Değerle Eğilmeli?"}

<!--en:77a6a3fc-->
[Haydutlardan MDP'lere]{.kicker}

<!--en:1d675221-->
Her adımda $-\beta D_{\textrm{KL}}(\pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t))$ kesilen ardışık bir MDP'de bir sonraki $s'$ durumunun değeri ne kadardır?

<!--en:56269d08-->
- **İki adımlı gösterim:** $\beta = 2$ düzeyindeki 5 eylemli kararın son adım olduğunu varsayın: en iyi eylemi $r_{\max} = 3.0$ öder, ancak oradaki cezalı optimal politika $V_{\textrm{next}} = \beta \log Z = 1.44$ yumuşak değerini kazanır.

<!--en:dc6d0d97-->
- Bir adım öncesinde etmen o duruma girmek ($r=0$) veya durmak ($r=2$) arasında seçim yapar:

<!--en:26beb1ea-->
- **Çıkarım:** İlk kararı katı maksimum $3.0$ ile eğmek duruma gereğinden sık girer ve amaç değeri kaybeder ($1.592 < 1.740$). Her adım gelecekteki tüm ödülleri *ve* gelecekteki tüm KL cezalarını hesaba katan **yumuşak değer** $\beta \log Z$ ile eğilmelidir.

<!--en:82061e68-->
::: {.slide title="Markov Karar Süreçlerinde Yumuşak Değer Yinelemesi"}

<!--en:63e30298-->
[Yumuşak Bellman Geri Aktarımı]{.kicker}

<!--en:9a4ac249-->
Her durumdaki kapalı biçim, değer yinelemesinin katı $\max_a$ operatörünü referans ağırlıklı bir **log-sum-exp** ile değiştirir:

<!--en:c9412cea-->
$m_\beta(Q) = \beta \log \sum_a \pi_{\textrm{ref}}(a) e^{Q(a)/\beta}$ monoton ve kaymaya eşdeğer ($m_\beta(Q + c) = m_\beta(Q) + c$) olduğundan, yumuşak Bellman operatörü her $\beta > 0$ için $\|\cdot\|_\infty$ normunda bir **$\gamma$-daralmadır**.

<!--en:01fdfcc2-->
::: {.slide title="KL Bütçesi Boyunca Gerçek Getiri ve Uydurulmuş Getiri"}

<!--en:def8f603-->
[Aşırı Optimizasyon Eğrisi]{.kicker}

<!--en:eeb397a5-->
- Uydurulmuş $\hat{r}$ ödülü üzerinde 36 farklı $\beta \in [10^{-2.5}, 10^1]$ sıcaklığı boyunca `soft_v` çözmek, klasik **RLHF aşırı optimizasyon eğrisini** çizer (Gao vd., 2023):
  - **Uydurulmuş getiri (turuncu eğri):** $\beta$ azaldıkça ve yörünge KL ıraksaması büyüdükçe monoton olarak yükselir.
  - **Gerçek getiri (mavi eğri):** $-0.12$ ($\pi_{\textrm{ref}}$) düzeyinden **$3.7\text{ nats}$ noktasında $+0.53$** zirvesine ($V^* = +0.59$ yakınına) tırmanır, ardından politika ölçülemeyen tehlike şeridine girdikçe **$-1.83$** düzeyine çakılır.

<!--en:90573b49-->
::: {.slide title="Kavram Kontrolü: Şekillendirme, Eşikler ve N-İçinden-En-İyi"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:d1855d6f-->
Kısmın kuramından şu üç soruyu çözün:

<!--en:6a85c1aa-->
1. **İstem temel çizgisi değişmezliği:** LLM tercih öğrenmesinde, istemin herhangi bir $f(x)$ fonksiyonu için $r(x, y)$ yerine $r(x, y) + f(x)$ koymak neden hem Bradley-Terry olabilirliğini hem de eğilmiş $\pi^\star(y \mid x)$ politikasını hiç değiştirmez?

<!--en:9dc8b00d-->
2. **Açık kapı eşiği:** Bir $x$ isteminde referans politikası normal bir yanıtı "kaçamak" bir yanıta $4$ log-bahis farkıyla tercih eder ($\pi_{\textrm{ref}}(\textrm{hedge})/\pi_{\textrm{ref}}(\textrm{normal}) = e^{-4}$), ancak kusurlu bir ödül modeli kaçamak yanıta $+1$ daha fazla ödül öder. Hangi $\beta$ değerleri için $\pi^\star$ normal yanıtı tercih eder?

<!--en:2d312fd4-->
3. **$\beta$ seçimi:** $\hat{r}(s,a) - \beta D_{\textrm{KL}}$ amacını optimize eden bir algoritma kendi eğitim ölçütlerinden gerçek getirinin zirvesini neden asla saptayamaz?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:b59d0328-->
1. Bir karşılaştırmadaki her iki yanıt da aynı $x$ istemini paylaşır; bu yüzden $r(x,y) - r(x,y')$ farkında $f(x)$ sadeleşir; $\pi^\star(y \mid x)$ içinde ise $e^{f(x)/\beta}$ çarpanı $Z(x)$ bölüşüm fonksiyonuna ayrılarak sadeleşir.

<!--en:11c99464-->
2. Eğilmiş bahis oranı $e^{-4} e^{1/\beta} < 1 \iff 1/\beta < 4 \iff \mathbf{\beta > 0.25}$ olur.

<!--en:4c3f9ad7-->
3. Uydurulmuş getiri $\hat{J}(\pi_\beta)$, $\beta$ azaldıkça matematiksel olarak monoton artmak zorundadır; gerçek zirveyi saptamak bağımsız bir ayrılmış değerlendirici veya doğrulayıcı gerektirir.

<!--en:a33515aa-->
::: {.slide title="Özet: KL Düzenlileştirmesi ve Tercih Optimizasyonu"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:262c078a-->
| Kavram / bileşen | Matematiksel biçim | Temel rol ve pratik davranış |

<!--en:617e5225-->
| **Bradley-Terry modeli** | $P(\tau \succ \tau') = \sigma(r(\tau) - r(\tau'))$ | İkili karşılaştırmalardan $\Phi$ potansiyel şekillendirmesine kadar $\hat{r}$ ödülünü uydurur |

<!--en:7968d417-->
| **Ödül hilesi** | $\operatorname{argmax}_\pi J_{\hat{r}}(\pi)$ | $\hat{r}$ modelinin cezaları ölçemediği düşük destekli durum-eylem çiftlerini istismar eder |

<!--en:d81e9729-->
| **Eğilmiş optimum ($\pi^\star$)** | $\pi^\star(a) = \pi_{\textrm{ref}}(a) e^{r(a)/\beta} / Z$ | $\beta \log Z$ değeriyle $\mathbb{E}_\pi[r] - \beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ amacının tam maksimize edicisidir |

<!--en:e877f9c3-->
| **Yumuşak Bellman geri aktarımı** | $V_\beta(s) = \beta \log \sum_a \pi_{\textrm{ref}}(a \mid s) e^{Q_\beta(s,a)/\beta}$ | KL düzenlileştirmesini ardışık çok adımlı MDP'lere genişleten $\gamma$-daralmadır |

<!--en:14f63fd9-->
| **KL bütçesi ödünleşimi** | Ölçülü $\beta$ (ızgara dünyasında $3.7\text{ nats}$) | Dağılım dışı çöküşten ($-1.83$) önce gerçek iyileşmeyi ($+0.53$) yakalar |
