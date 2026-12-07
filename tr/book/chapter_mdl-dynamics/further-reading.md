<!--en:7902ddfd-->
# İleri Okuma

<!--en:e3a1d72f-->
Yedi bölüm boyunca tek bir noktanın yörüngesinden gürültüyü veriye dönüştüren bir akışa kadar ilerledik ve yol üstünde pek çok soruya durmadan teğet geçtik. Fiziksel bir sistemdeki gürültüyü hangi stokastik integral tanımlar? Modelin kendisi bir SDE olduğunda eşlenik durum yöntemine ne olur? Aşağıdaki her başlık bu tür bir soruyu ele alır ve yanıtının nerede bulunduğunu gösterir.

<!--en:25736441-->
Difüzyon modellerinin uygulamalı yönü :numref:`chap_diffusion` ve onun ileri okuma listesi (:numref:`sec_diffusion-further-reading`) kapsamındadır; bu nedenle orada işlenen bir yönteme yalnızca kısa bir gönderme yapılır. Geriye matematik kalır. Biz olsak önce şu üç başlığı okurduk: bir difüzyon örnekleyicisinin neden az sayıda adımla yetinebildiğini açıklayan üstel integratörler; yayılan bir yoğunluğun neyi aşağı indiğini söyleyen Wasserstein gradyan akışları; optimal bir eşleştirmenin stokastik karşılığı olan Schrödinger köprüleri. Kalan başlıklar okurun aklına gelebilecek diğer soruları yanıtlar. :numref:`sec_mdl-flow-matching-transport` sonunda duran bir okur, kitabın geri kalanının kullandığı hiçbir şeyi kaçırmaz.

<!--en:86e5b87a-->
## Çözücüler

<!--en:96f8e5b4-->
### Üstel İntegratörler

<!--en:85c914c1-->
Öğrenilmiş bir skora sahip varyansı koruyan sürecin olasılık akışı ODE'si (:numref:`sec_mdl-score-based-generative-modeling`), yani $\dot{\mathbf x}=-\tfrac12\beta\,\mathbf x-\tfrac12\beta\,\mathbf s_{\boldsymbol\theta}(\mathbf x,t)$, yarı doğrusaldır: kapalı biçimde bilinen doğrusal bir terim ile öğrenilmiş bir parçanın toplamından oluşur. Bir Runge-Kutta adımı her ikisini de ayrıklaştırır; bu yüzden doğrusal terim hem hataya eklenir hem de öğrenilmiş parça ne kadar düzgün olursa olsun :numref:`sec_mdl-stiffness-implicit` içindeki kararlılık sınırı üzerinden adım büyüklüğünü kısıtlar. Doğrusal terim tam çözülebildiğine göre bu gereksiz bir kayıptır. Üstel bir integratör, öğrenilmiş parçayı sürülen bir doğrusal denklemin girdisi olarak ele alır (:numref:`subsec_mdl-ode-driven-linear`): sabitlerin değişimi formülü durumu doğrusal terim üzerinden tam olarak taşır ve yalnızca öğrenilmiş parçanın integrali yaklaşık hesaplanır.

<!--en:a0ad20ba-->
Adım boyunca öğrenilmiş parçayı sabit tuttuğumuzda ağın çıktısını girdi kabul eden o alt bölümdeki sıfırıncı mertebe tutucu elde edilir. Bu çıktı değişmeseydi adım tam olurdu; değiştiği için birinci mertebedendir. Bölüm bu adımı adını koymadan bir kez zaten atmıştı: :numref:`sec_mdl-ddim-guidance` içinde $\sqrt{\bar\alpha_t}$ değerine bölmek doğrusal terimi ortadan kaldırmıştı ve DDIM gürültü tahminini bir adım aralığı boyunca sabit tutar. DDIM, birinci mertebeden üstel integratördür.

<!--en:6ddb12f6-->
Bu ailenin örnekleyicileri hangi çıktıyı sabit tuttuklarına (skoru, gürültü tahminini veya temiz nokta tahminini) ve hangi saat parametresini kullandıklarına göre ayrılır. Daha yüksek mertebeli yöntemler sabitin yerine birkaç tahminden geçen bir polinom koyar. :citet:`Hochbruck.Ostermann.2010` kuramı derler. Bunun üzerine kurulan difüzyon örnekleyicileri arasında DEIS :cite:`Zhang.Chen.2023` ve DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022` yer alır. İkincisi, :numref:`sec_diffusion-samplers` içindeki :exref:`ex_samplers-dpm-solver` alıştırmasının konusudur ve ardılları :numref:`sec_diffusion-further-reading` içinde sıralanır. Bir SDE için aynı fikir, :numref:`sec_mdl-sdes` içindeki :exref:`ex_mdl-sdes-exact-vp-discretization` alıştırmasında yer alan üstel Euler-Maruyama adımını verir.

<!--en:c8d19ae2-->
### Geometrik İntegrasyon ve Sıçramalı Adım

<!--en:a097bea8-->
Sürtünmesiz bir salınıcıda ileri Euler her adımda enerji kazanırken geri Euler enerji kaybeder; bu nedenle uzun bir çalıştırmada ilki dışarı savrulur, ikincisi ise durur. Daha yüksek mertebeli bir yöntem bunu yalnızca geciktirir. *Geometrik integrasyon* bir yöntemden başka bir şey ister: tam akışı yakından izlesin ya da izlemesin, tam akışın bir yapısını korumasını bekler. Semplektik Euler veya birdirbir (leapfrog) integratörü gibi *semplektik* bir yöntem, tıpkı tam akışın yaptığı gibi konum ve momentum düzlemindeki alanı korur (daha fazla koordinatta alan hacme dönüşür).

<!--en:3c680ab6-->
Geriye dönük hata analizi böyle bir yöntemin, $1/h$ cinsinden üstel derecede küçük bir hataya kadar biraz farklı bir enerjinin tam akışını izlediğini gösterir. Böylece gerçek enerjideki hatası ufukla büyümek yerine çok uzun süreler boyunca sınırlı kalır. :numref:`sec_mdl-euler-runge-kutta` içindeki :exref:`ex_mdl-odes-solvers-symplectic-euler` alıştırması salınıcı üzerinde semplektik Euler için bu farklı enerjiyi bulur: düzey kümeleri gerçek enerjinin çemberlerine yakın elipslerdir. Gradyan inişi de enerjinin yerini kaybın aldığı aynı analize uyar ve kayba eklediği terim :citet:`Barrett.Dherin.2021` çalışmasındaki örtük gradyan düzenlileştiricisidir (aynı bölümdeki :exref:`ex_mdl-odes-solvers-implicit-gradient-regularization` alıştırması). :citet:`Hairer.Lubich.Wanner.2006` kuramı ayrıntılı biçimde geliştirir.

<!--en:88e5e63d-->
Leapfrog aynı zamanda Hamilton Monte Carlo yönteminin içindeki integratördür :cite:`Duane.Kennedy.Pendleton.ea.1987,Neal.2011`. Bu örnekleyici, potansiyel enerjisi hedef dağılımın negatif log-yoğunluğu olan sürtünmesiz bir parçacığı simüle ederek uzaktaki bir hareketi önerir ve bunu Metropolis kuralıyla (:numref:`sec_mdl-bayes-mcmc`) kabul veya reddeder. Leapfrog yönteminin enerji hatası sınırlı kaldığı için hareket yüksek olasılıkla kabul edilebilir. Ayrıca bir leapfrog adımı tersinir olduğundan ve hacmi koruduğundan kabul kuralı yalnızca iki enerjiyi karşılaştırır ve Jacobi determinantına ihtiyaç duymaz.

<!--en:77bb31eb-->
## Sürekli Zamanlı Modeller

<!--en:1902d89b-->
### Ucuz Determinantlı Akışlar

<!--en:0bb35516-->
Ayrık normalleştirici akışlar, Jacobi determinantının ucuz hesaplanması için her katmanı kısıtlar; :numref:`sec_mdl-continuous-normalizing-flows` alışılmış kısıt olan üçgensel Jacobi matrisini anmış ancak bir katmanın bunu nasıl elde ettiğini söylememişti. Bir kuplaj katmanı :cite:`dinh2014nice,dinh2017density` koordinatların yarısını olduğu gibi bırakır, diğer yarısını ise ilk yarının fonksiyonlarıyla öteler ve ölçekler. Jacobi matrisi üçgenseldir ve katmanın tersi yalnızca bir çıkarma ve bir bölmeyle alınır. Tek bir katman durumun yalnızca yarısını değiştirdiği için çok sayıda katman üst üste dizilir ve yarılar katmandan katmana yer değiştirir.

<!--en:dbec08fc-->
Tersinir bir artık ağ :cite:`Behrmann.Grathwohl.Chen.ea.2019` başka bir şeyi kısıtlar. Bir artık blok bir Euler adımıdır (:numref:`sec_mdl-neural-odes`) ve Lipschitz sabiti birin altında olan bir kol, tıpkı bir Lipschitz alanının akışında olduğu gibi (:numref:`subsec_mdl-ode-flow-map`) o adımı tersinir kılar. Jacobi matrisi genel biçimini korur ve log-determinantı :numref:`sec_mdl-neural-odes-cnf` içindeki :exref:`ex_mdl-odes-solvers-residual-logdet` alıştırmasında yer alan kuvvet serisiyle tahmin edilir. :citet:`Papamakarios.Nalisnick.Rezende.ea.2021` akış ailelerini ve her birinin neden ödün verdiğini derler.

<!--en:7b17430b-->
### Tersinir Çözücüler ve Düzenlileştirilmiş Akışlar

<!--en:c4a80ee0-->
:numref:`sec_mdl-adjoint-method` içindeki eşlenik durum yöntemi geri dönüş yolunda ileri durumları yeniden kurarak bellekten tasarruf eder ve büzülen bir akış bu yeniden kurmanın yuvarlama hatasını büyütür. Yeniden kurmanın büzülme gerektirmeyen ikinci bir hatası daha vardır. Çözücünün geri adımı ileri adımın tersine yakındır ama tam tersi değildir. Bu nedenle geri dönen durumlar ileri giderken geçilen durumlarla aynı olmaz ve elde edilen gradyan da çalıştırılan hesaplamanın tam gradyanı değildir. Tersinir bir çözücü her adım cebirsel olarak geri alınabilecek biçimde kurulur ve bu ikinci hatayı ortadan kaldırır. Yuvarlama hatası yine de büyüdüğünden katı bir vektör alanı için kontrol noktası alma daha güvenli seçenek olmayı sürdürür; :citet:`Kidger.2022` (Bölüm 5) ikisini karşılaştırır.

<!--en:6153f544-->
Olabilirlikle eğitilen bir akışın ucuz entegre edilir olması için hiçbir neden yoktur: olabilirlik her noktanın hangi rotayı izlediğine değil, nereye vardığına bağlıdır. Bu nedenle :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` eğitim sırasında $\int\mathbb{E}\|\mathbf f_{\boldsymbol\theta}\|^2\,dt$ kinetik enerjisini cezalandırır. Sabit iki uç nokta arasında en düşük kinetik enerji sabit hızlı düz yola aittir; dolayısıyla ceza yolları düzleştirir ve çözücü düz bir yolu az sayıda adımda geçer. Akış eşleştirme de düz regresyon hedefleri ve gürültünün veriyle eşleştirilmesi yoluyla aynı hedefi gözetir (:numref:`sec_mdl-ot-connection`).

<!--en:b9a0c8c8-->
### Gizil ve Kontrollü Diferansiyel Denklemler

<!--en:2a366507-->
Bölümdeki modeller bir başlangıç durumunu bir son duruma eşler. Oysa bir hasta kaydı gibi bir zaman serisi düzensiz zamanlarda gelir ve onu modelleyen yapının her gözlemi geldiği anda içeri alması gerekir. Bir gizil ODE :cite:`Rubanova.Chen.Duvenaud.2019` bunun yarısını yapar: gözlemleri tek bir başlangıç durumuna kodlar ve yörüngeyi istenen herhangi bir zaman kümesinde çözer; dolayısıyla sonradan gelen bir gözlem gidişatı değiştiremez.

<!--en:91cbfb6c-->
Sinirsel kontrollü bir diferansiyel denklem :cite:`Kidger.Morrill.Foster.ea.2020` ise her gözlemin etki etmesine izin verir. Matris değerli bir $\mathbf f_{\boldsymbol\theta}$ ile durumu doğrudan aradeğerlenmiş $\mathbf X_t$ veri yolu üzerinden $d\mathbf z=\mathbf f_{\boldsymbol\theta}(\mathbf z)\,d\mathbf X_t$ biçiminde sürer. Denklem, Brown yolunun yerini verinin aldığı bir SDE biçimindedir; ancak aradeğerlenmiş yol düzgün olduğundan integral olağan integraldir. Bunun $\mathbf z_{n+1}=\mathbf z_n+\mathbf f_{\boldsymbol\theta}(\mathbf z_n)(\mathbf X_{n+1}-\mathbf X_n)$ Euler adımı, verinin artışlarını okuyan yinelemeli bir ağdır.

<!--en:5a42a7b9-->
### Etkileşen Parçacıklar Olarak Transformer Modelleri

<!--en:80d6cc3a-->
Bir artık ağ tek bir durumu Euler adımlarıyla taşır (:numref:`sec_mdl-neural-odes`). Bir Transformer ise bir dizideki tüm belirteçleri aynı anda taşır ve dikkat mekanizması her belirtecin hızını diğerlerinin nerede bulunduğuna bağlı kılar. Belirteçler birbiriyle etkileşen parçacıklardır. :citet:`Geshkovski.Letrouit.Polyanskiy.ea.2023` katman normalleştirmenin her belirteci birim küre üzerinde tuttuğu idealleştirilmiş bir modelde bu sistemi inceler ve derinlik arttıkça belirteçlerin kümeler halinde toplandığını gösterir. Bölümdeki çerçeveden tek farkı, vektör alanının taşıdığı yoğunluğa bağlı olması ve bu yüzden süreklilik denkleminin artık yoğunlukta doğrusal kalmamasıdır.

<!--en:1842496b-->
## Gürültü

<!--en:30de2a42-->
### Wasserstein Gradyan Akışları

<!--en:e36d2003-->
Gradyan akışı üzerindeki bir nokta kendi kaybını aşağı iner (:numref:`sec_mdl-gd-as-solver`). Bir difüzyonun yoğunluğu da Fokker-Planck denklemi uyarınca deterministik olarak hareket eder. Peki o da bir büyüklüğü aşağı iner mi? Sürüklenme bir gradyan olduğunda, yani $\mathbf f=-\nabla V$ ve $g$ sabit olduğunda evet. Bu durumda yoğunluk $\mathcal F(p)=\int Vp\,d\mathbf x+\tfrac{g^2}2\int p\log p\,d\mathbf x$ serbest enerjisini aşağı iner. İlk terim ortalama potansiyel enerjidir ve tüm kütle $V$ potansiyelinin dibinde toplandığında en küçüktür. İkinci terim negatif entropidir ve kütle yayıldığında en küçüktür. Sürüklenme ilkine, gürültü ikincisine hizmet eder ve ikisi $e^{-2V/g^2}$ ile orantılı olan durağan yoğunlukta dengelenir.

<!--en:ae635dea-->
En dik iniş uzaklığın nasıl ölçüldüğüne bağlıdır ve burada iki yoğunluk arasındaki uzaklık, birini diğerine taşımanın maliyetini ölçen Wasserstein-2 uzaklığı olmak zorundadır. Uzaklığın devreye nereden girdiğini :numref:`sec_mdl-gd-as-solver` içindeki geri Euler adımı gösterir: dışbükey bir kayıp için bu adım $\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$ ifadesini en küçükler. JKO şeması :cite:`Jordan.Kinderlehrer.Otto.1998`, noktaların yerini yoğunlukların ve karesel uzaklığın yerini taşıma maliyetinin aldığı aynı adımdır: $p_{k+1}=\arg\min_p\,\mathcal F(p)+\tfrac1{2\eta}W_2^2(p,p_k)$. $\eta\to0$ iken adımları Fokker-Planck denkleminin çözümüne yakınsar.

<!--en:b007d2c8-->
Akılda tutulması gereken örnek Langevin dinamiğidir. Sürüklenmesi hedefinin skorunun yarısıdır ve gürültüsü $g=1$ değerindedir (:numref:`sec_mdl-langevin-sampling`). Bulutun yoğunluğu için $p$ harfini korumak üzere hedef yoğunluğu $p_\infty$ ile yazalım. Bu durumda $V=-\tfrac12\log p_\infty$ olur ve serbest enerji $\tfrac12D_{\textrm{KL}}(p\,\|\,p_\infty)$ biçimini alır. Bir Langevin parçacıkları bulutu, uzaklık taşımayla ölçülmek üzere hedefe olan KL ıraksaması üzerinde gradyan inişi yürütür. Süreklilik denkleminden Benamou-Brenier kuramına :cite:`Benamou.Brenier.2000` kadar taşıma kavramının bölüm boyunca sürekli yeniden belirmesinin nedeni budur.

<!--en:00509409-->
### Fiziksel Gürültü ve Wong-Zakai Teoremi

<!--en:ce3236a7-->
:numref:`sec_mdl-ito-integral` Itô integralini sol uç noktayla tanımlar ve Stratonovich integralini tanımlayan orta nokta kuralının olağan zincir kuralını koruduğunu belirtir. Fiziksel bir sistemi bu ikisinden hangisi betimler? Fiziksel bir sistemdeki gürültü bir Brown yolu değildir; kısa bir belleği ve düzgün bir yolu vardır, düzgün bir yol içinse yalnızca tek bir integral, yani olağan integral söz konusudur. :citet:`Wong.Zakai.1965` bu tür yollar bir Brown yoluna yaklaşırken olağan denklemlerin çözümlerinin Stratonovich çözümüne yakınsadığını ispatladı. Tek boyutta $dX=f\,dt+g\,dW$ denkleminin Stratonovich okuması, sürüklenmesi $f+\tfrac12g\,\partial_xg$ olan Itô denklemidir.

<!--en:c76997b9-->
Difüzyon modellerinin toplamsal gürültüsü için iki okuma birbiriyle örtüşür. Çarpımsal gürültüde ise ayrılırlar ve seçimin nasıl yapılacağını teorem söyler. Düzgün fiziksel gürültüyü idealleştiren bir denklem Stratonovich olarak okunur. Ayrık zamanda kurulan ve katsayısı çarptığı artışı önceden göremeyen bir model ise Itô olarak okunur; stokastik gradyan inişinin bir adımı bu türdendir.

<!--en:5ec6a72e-->
### Bir SDE Olarak Stokastik Gradyan İnişi

<!--en:980ad8bf-->
Gradyan inişi, gradyan akışı üzerinde ileri Euler yöntemidir (:numref:`sec_mdl-gd-as-solver`). Peki stokastik gradyan inişi neyin ayrıklaştırmasıdır? Bir mini yığın gradyanı, $B$ yığın büyüklüğüyle birlikte $1/B$ oranında küçülen bir $\boldsymbol\Sigma$ kovaryansına sahip gürültü eklenmiş tam gradyandır. :citet:`Li.Tai.E.2017` bunun için $d\boldsymbol\theta=-\nabla\mathcal L\,dt+\sqrt{\eta}\,\boldsymbol\Sigma^{1/2}d\mathbf W$ SDE modelini önerir. Uzunluğu $\eta$ olan bir Euler-Maruyama adımı attığımızda gürültü katsayısı bir $\sqrt\eta$ çarpanıyla daha çarpılır ve sonuç $\eta$ öğrenme oranlı bir stokastik gradyan inişi adımı olur.

<!--en:8af7bb48-->
Dolayısıyla öğrenme oranı hem adımın uzunluğu olarak hem de gürültünün içinde olmak üzere iki kez görünür. $\boldsymbol\Sigma$ her yerde birim matrisin aynı $c\,\mathbf I$ katı olduğunda yukarıdaki serbest enerji $V=\mathcal L$ ve $g^2=\eta c$ ile geçerli olur; bu da entropiyi kayba karşı tartar. Bu anlamda öğrenme oranı bir sıcaklıktır. İkinci dereceden bir kayıp üzerinde yinelemeler, varyansı $\eta/B$ oranıyla büyüyen bir Ornstein-Uhlenbeck sürecinin (:numref:`sec_mdl-ornstein-uhlenbeck`) durağan Gauss dağılımına yerleşir. :citet:`Mandt.Hoffman.Blei.2017` bunu stokastik gradyan inişini yaklaşık bir sonsal örnekleyici olarak çalıştırmak için kullanır. Model küçük öğrenme oranları ve neredeyse Gauss dağılımlı gradyan gürültüsü gerektirir; uygulamada bu iki varsayım da bozulabilir.

<!--en:a5f93a21-->
### Sinirsel SDE Modelleri

<!--en:e056f93e-->
Öğrenilen modelin kendisi öğrenilmiş bir sürüklenmeye ve öğrenilmiş bir $g$ gürültü genliğine sahip bir SDE olduğunda eşlenik durum yöntemine ne olur? Saklanması veya rastgele tohumundan yeniden üretilmesi gereken aynı Brown yolunun sürdüğü geriye doğru bir SDE haline gelir :cite:`Li.Wong.Chen.ea.2020`. Kayıp da değişir. Böyle bir modelin çıktısı rastgele olduğundan tek bir uç nokta tek bir hedefle karşılaştırılamaz. Eğitim sinyali tüm yolların yasaları arasındaki bir ıraksama ya da onları karşılaştıran bir ayırt edicidir :cite:`Kidger.2022`.

<!--en:b376600f-->
Girsanov teoremi :cite:`Oksendal.2003`, aynı $g$ katsayısına ve $\mathbf f$ ile $\mathbf f'$ sürüklenmelerine sahip iki süreç için bu ıraksamayı kapalı biçimde verir. Yol yasaları arasındaki KL ıraksaması, başlangıç yasaları arasındaki KL ıraksaması ile beklentisi ilk sürecin yolları üzerinden alınan $\tfrac12\int\mathbb{E}\|\mathbf f-\mathbf f'\|^2/g^2\,dt$ integralinin toplamıdır. $g$ üzerindeki eşitlik koşulu kaldırılamaz: farklı $g$ katsayılarına sahip iki süreç karesel varyasyonları üzerinden (:numref:`sec_mdl-quadratic-variation`) tek bir yoldan bile ayırt edilebilir ve yol yasaları arasındaki KL ıraksaması sonsuzdur.

<!--en:68bbb405-->
:numref:`subsec_mdl-f-div-data-processing` içindeki veri işleme eşitsizliği gereğince uç noktaların yasaları, yolların yasalarından daha fazla farklılaşamaz. Dolayısıyla bir difüzyon modelinin tam ve öğrenilmiş ters sürüklenmelerine uygulandığında Girsanov formülü, :numref:`sec_mdl-score-matching-diffusion-flow` içindeki :exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound` alıştırmasının yol yasalarına başvurmadan türettiği olabilirlik sınırını verir.

<!--en:88b03294-->
## Öğrenilmiş Üreteçler

<!--en:08b536d0-->
Bu doğrultuda bölümü izleyen konuların çoğu :numref:`chap_diffusion` kapsamında işlenir. Tahmin hedefleri, kayıp ağırlıklandırmaları ve çizelgeler, :numref:`sec_mdl-ddim-guidance` gösterimindeki $-2\log\bar\sigma_t$ sinyal-gürültü oranı logaritmasının seçenekleri sıraya dizdiği :numref:`sec_diffusion-design-space` içinde yer alır :cite:`Kingma.Salimans.Poole.ea.2021`. Tek veya birkaç adımda üretim :numref:`sec_diffusion-few-step` konusudur. Dört başlık ise her iki bölümün de ötesinde kalır.

<!--en:941c0c9a-->
### Dilimlenmiş Skor Eşleştirme

<!--en:b796e83f-->
:numref:`sec_mdl-score-matching` iz hesabı maliyeti yüzünden örtük skor eşleştirmeyi bir kenara bırakmış ve izlemediği bir çıkış yoluna değinmişti: rastgele yön başına tek bir vektör-Jacobi matrisi çarpımı kullanan Hutchinson tahmini. Bu tahminle eğitildiğinde yönteme dilimlenmiş skor eşleştirme adı verilir :cite:`Song.Garg.Shi.ea.2019`. Seçilecek hiçbir gürültü düzeyi olmaksızın doğrudan verinin kendi skorunu öğrenir. Bir difüzyon modelinin bu üstünlüğe ihtiyacı yoktur; gürültülendirilmiş verinin her düzeydeki skorlarına gereksinim duyar ve gürültü giderici skor eşleştirme bunları hiçbir iz hesabına girmeden sunar. Gürültü gidermenin standart haline gelmesinin nedeni budur.

<!--en:dd71487c-->
### Skor Hatası ve Örnekleme Hatası

<!--en:c5634f2d-->
Bölümdeki hemen her örnekleyici tam bir skor üzerinde çalıştı, oysa eğitilmiş bir skor hiçbir yerde tam değildir. Ne kadar iyi olması gerekir? Ortalamada iyi olması yeterlidir, fazlası değil. :citet:`Chen.Chewi.Li.ea.2023` veri ile ayrıklaştırılmış ters SDE çıktısı arasındaki toplam varyasyon uzaklığını üç terimin toplamıyla sınırlar ve bölüm bunların her biriyle ayrı ayrı tanışmıştır. $p_T$ dağılımının örnekleyicinin başladığı Gauss dağılımına uzaklığı $e^{-T}$ gibi sönümlenir; ayrıklaştırma hatası ise boyutla büyür ve adım küçüldükçe düşer (:numref:`sec_mdl-time-reversal` her ikisini de ölçmüştü). Üçüncü terim, gürültülendirilmiş veri altında skorun kök ortalama karesel hatasıdır; gürültü giderme kaybının taban değerinin üzerinde ölçtüğü büyüklük tam olarak budur. Teorem başka hiçbir şeyin devreye girmediğini söyler ve çok az koşul ister: verinin sonlu ikinci momenti ile gürültülü yoğunlukların Lipschitz skorları. Tek modluluk şart değildir; böylece :numref:`sec_mdl-langevin-sampling` içinde Langevin dinamiğini bozguna uğratan iki modlu dağılım da kapsanır.

<!--en:77190567-->
### Schrödinger Köprüleri ve Entropik Taşıma

<!--en:14cbdb7b-->
1931 yılında Schrödinger parçacıklar hakkında bir soru sordu. Serbestçe yayılan bir bulut şimdi bir biçimde, daha sonra ise pek olası görünmeyen başka bir biçimde gözlemleniyor: oraya ulaşmış olmasının en olası yolu nedir? Bağımsız parçacıklardan oluşan büyük bir bulut için bulutun başka bir yol yasasını izlediğini görme olasılığı, o yasanın serbest difüzyona olan KL ıraksamasıyla verilen hızda üstel olarak düşer. Dolayısıyla yanıt, verilen iki marjinal dağılıma sahip yol yasaları arasında KL ıraksaması bakımından serbest difüzyona en yakın olan yasadır. Buna *Schrödinger köprüsü* denir.

<!--en:636411c2-->
Köprüyü :numref:`sec_mdl-ot-connection` içindeki mini yığın eşleştirmesinin yanına koyalım. O eşleştirme her yığın üzerinde tam bir atamadır ve eğittiği üreteç bir ODE'dir. Köprü ise iki ucunu :numref:`subsec_mdl-sinkhorn` içindeki Sinkhorn yinelemeleriyle hesaplanan entropi düzenlileştirmeli optimal taşıma planıyla eşleştirir :cite:`Cuturi.2013,Peyre.Cuturi.2019` ve üreteci bir SDE'dir. Serbest difüzyonun gürültüsü küçüldükçe plan optimal plana yakınsar.

<!--en:309ef511-->
Bir difüzyon modelinin yanına konulduğunda köprü daha zor bir problemdir. Difüzyon modeli ileri sürecini sabitler, yalnızca ters süreci öğrenir ve önsel dağılımına ancak yaklaşık olarak ulaşır. Köprü ise verilen iki yasayı sonlu zamanda birleştirir; dolayısıyla her iki yönün de öğrenilmesi gerekir. :citet:`DeBortoli.Thornton.Heng.ea.2021` ileri ve geri difüzyonları dönüşümlü olarak uydurur ve bu dönüşümün ilk turu bir difüzyon modelinin eğitimidir. :citet:`Albergo.Boffi.VandenEijnden.2023` bir köprü problemi çözmeden hem ODE hem de SDE üreteçlerine ulaşır: herhangi iki dağılımdan $\mathbf x_0$ ve $\mathbf x_1$ örnekleriyle bağımsız bir $\mathbf w$ Gauss vektörü aldığımızda iki uçta $c_t$ sıfır olmak üzere $a_t\mathbf x_0+b_t\mathbf x_1+c_t\mathbf w$ yolunun marjinallerini bir ODE veya bir SDE ailesi üretebilir (:numref:`sec_mdl-flow-matching-transport` içindeki :exref:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants` alıştırması).

<!--en:ea666aec-->
### Düz Kuplajlar ve Optimal Kuplajlar

<!--en:c1e1db73-->
Reflow işleminin değiştirmeden bıraktığı bir eşleştirme kesişmeyen düz yollara sahiptir ve birden fazla boyutta optimal olmak zorunda değildir. :numref:`sec_mdl-ot-connection` içindeki örnek, bir Gauss bulutunun her noktasını kendi çeyrek dönüşüyle eşleştirir. Doğru parçaları hiçbir zaman kesişmez ve $W_2^2=0$ olduğu yerde $4$ maliyet çıkarır. Bu eşleştirmede bulunan ama optimal eşleştirmede bulunmayan şey dönmedir. Optimal bir akışın hız alanı bir gradyandır :cite:`Benamou.Brenier.2000`, oysa bir bulutu başlangıç noktası etrafında döndüren alan bir gradyan değildir.

<!--en:9c6d535b-->
Bu nedenle :citet:`Liu.2022` hız alanını bir $\nabla\phi_t$ gradyanıyla kısıtlar ve bu kısıtlı Reflow işleminin değiştirmeden bıraktığı eşleştirmelerin optimal eşleştirmeler olduğunu savunur. Ne var ki bu ifade varsaydığından daha güçlü koşullar gerektirir. :citet:`Hertrich.Chambolle.Delon.2025` taşınan bulutun her anda tüm uzayı kapladığı durumda iddiayı kanıtlar ve bulutun ayrı parçalardan oluştuğu karşı örnekler verir. Dolayısıyla bu kısıtlama, :numref:`sec_mdl-ot-connection` sonunda açık bırakılan yalnızca eğitim yoluyla optimal bir eşleştirmenin nasıl bulunacağı sorusunu tek başına çözmez.

<!--en:77fc72da-->
## Genel Dinamik ve Üretici Akış Kaynakları

<!--en:d87a6a53-->
Aşağıdaki kaynakları açmadan önce tek bir uyarı: MIT ders notları ve dersi, Flow Matching Guide ve iki akış eşleştirme makalesi zamanı $0$ anındaki gürültüden $1$ anındaki veriye doğru çalıştırırken bu bölüm zamanı ters yönde çalıştırır (:numref:`fig_mdl-dyn-time-conventions`).

<!--en:cd0bff15-->
**Kitaplar ve ders notları**

<!--en:89d51682-->
- [Nonlinear Dynamics and Chaos – Steven Strogatz](https://www.stevenstrogatz.com/books/nonlinear-dynamics-and-chaos-with-applications-to-physics-biology-chemistry-and-engineering): :numref:`sec_mdl-odes-solvers` konusunu oluşturan akışlara, sabit noktalara ve kararlılıklarına geometrik bir giriş.

<!--en:a70411fb-->
- [On Neural Differential Equations – Patrick Kidger (2022)](https://arxiv.org/abs/2202.02435): :numref:`sec_mdl-neural-odes-cnf` içindeki eşlenik durum düzeneğini eksiksiz ortaya koyan ve :numref:`sec_mdl-euler-runge-kutta` çözücüleri arasında seçim yapmaya yönelik öneriler sunan, sinirsel ODE'ler ile kontrollü ve stokastik diferansiyel denklemler üzerine kitap uzunluğunda bir inceleme.

<!--en:5157c74d-->
- [Applied Stochastic Differential Equations – Särkkä ve Solin](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf): :numref:`sec_mdl-sdes` ve :numref:`sec_mdl-fokker-planck-probability-flow` için Itô hesabı, SDE'ler ve Fokker-Planck denkleminin uygulama odaklı bir sunumu; yazarlar tam PDF metnini açık olarak sunuyor.

<!--en:bdd1055b-->
- [Stochastic Differential Equations: An Introduction with Applications – Bernt Øksendal](https://link.springer.com/book/10.1007/978-3-642-14394-6): :numref:`sec_mdl-sdes` arkasındaki Brown hareketi, Itô integrali ve varlık kuramı için titiz bir başvuru kaynağı.

<!--en:cc2b7925-->
- [Numerical Solution of Stochastic Differential Equations – Kloeden ve Platen](https://link.springer.com/book/10.1007/978-3-662-12616-5): :numref:`sec_mdl-sdes` simülasyon kısmı için Euler-Maruyama, Milstein ve daha yüksek mertebeli şemalar ile bunların güçlü ve zayıf yakınsama mertebeleri üzerine temel başvuru eseri.

<!--en:21d945a4-->
- [An Introduction to Flow Matching and Diffusion Models (MIT 6.S184 lecture notes) – Holderrieth ve Erives](https://diffusion.csail.mit.edu/docs/lecture-notes.pdf): :numref:`sec_mdl-score-matching-diffusion-flow` ve :numref:`sec_mdl-flow-matching-transport` konularına eşlik eden, difüzyon ve akış eşleştirmeyi SDE'lerden ve süreklilik denkleminden türeten kendi içinde bütünlüklü ders notları.

<!--en:e59c5bd6-->
**Dersler ve öğreticiler**

<!--en:296e4fea-->
- [MIT 6.S184: Generative AI with Stochastic Differential Equations](https://diffusion.csail.mit.edu/): :numref:`sec_mdl-fokker-planck-probability-flow` ile :numref:`sec_mdl-flow-matching-transport` arasındaki rotayı izleyerek bir difüzyon modelini temel ilkelerden kuran açık lisanslı ders videoları, slaytlar ve laboratuvar çalışmaları.

<!--en:d927865f-->
- [Understanding Diffusion Models: A Unified Perspective – Calvin Luo (2022)](https://arxiv.org/abs/2208.11970): :numref:`sec_mdl-score-matching-diffusion-flow` için difüzyonun varyasyonel ve skor tabanlı görünümlerini yan yana türetir.

<!--en:594ec7b6-->
- [Flow Matching Guide and Code – Lipman vd. (2024)](https://arxiv.org/abs/2412.06264): [`facebookresearch/flow_matching`](https://github.com/facebookresearch/flow_matching) PyTorch kütüphanesiyle eşleştirilmiş, :numref:`sec_mdl-flow-matching-transport` için ayrıntılı bir akış eşleştirme kaynağı.

<!--en:d63f4e40-->
**Temel makaleler**

<!--en:c066a683-->
- [Neural Ordinary Differential Equations – Chen vd. (NeurIPS 2018)](https://arxiv.org/abs/1806.07366): :numref:`sec_mdl-neural-odes-cnf` içinde olduğu gibi bir ağın dinamiğini bir ODE olarak parametrelendirir ve eşlenik durum yöntemiyle eğitir.

<!--en:813c7ef8-->
- [Generative Modeling by Estimating Gradients of the Data Distribution – Song ve Ermon (NeurIPS 2019)](https://arxiv.org/abs/1907.05600): :numref:`sec_mdl-score-matching-diffusion-flow` için gürültü giderici skor eşleştirme ve tavlanmış Langevin örneklemesiyle skor tabanlı üretim.

<!--en:2265ceb8-->
- [Denoising Diffusion Probabilistic Models – Ho, Jain ve Abbeel (NeurIPS 2020)](https://arxiv.org/abs/2006.11239): :numref:`sec_mdl-score-matching-diffusion-flow` içinde ayrıklaştırılmış bir SDE olarak okunan ayrık zamanlı DDPM formülasyonu.

<!--en:cdc87fc5-->
- [Score-Based Generative Modeling through SDEs – Song vd. (ICLR 2021)](https://arxiv.org/abs/2011.13456): skor eşleştirmeyi ve difüzyonu ileri ve ters SDE'ler olarak birleştirir ve :numref:`sec_mdl-fokker-planck-probability-flow` içindeki olasılık akışı ODE'sini tanıtır.

<!--en:30f50e8f-->
- [Denoising Diffusion Implicit Models – Song, Meng ve Ermon (ICLR 2021)](https://arxiv.org/abs/2010.02502): eğitilmiş bir DDPM modelini daha az adımla yeniden kullanan, :numref:`sec_mdl-score-matching-diffusion-flow` içindeki deterministik örnekleyici.

<!--en:4f139db9-->
- [Flow Matching for Generative Modeling – Lipman vd. (ICLR 2023)](https://arxiv.org/abs/2210.02747): koşullu vektör alanlarına regresyon uygulayarak sürekli akışların simülasyonsuz eğitimi, yani :numref:`sec_mdl-flow-matching-transport` yöntemi.

<!--en:b2ee27b6-->
- [Flow Straight and Fast: Rectified Flow – Liu, Gong ve Liu (ICLR 2023)](https://arxiv.org/abs/2209.03003): :numref:`sec_mdl-flow-matching-transport` için az adımlı örnekleme amacıyla düz aradeğerleme yolları ve Reflow.

<!--en:959bee44-->
**Blog yazıları ve görsel anlatımlar**

<!--en:47132f47-->
- [Generative Modeling by Estimating Gradients of the Data Distribution – Yang Song](https://yang-song.net/blog/2021/score/): yazarın skor eşleştirmeyi, Langevin dinamiğini ve :numref:`sec_mdl-score-matching-diffusion-flow` içindeki SDE tablosunu şekillerle birbirine bağlayan rehberi.

<!--en:15e13d3e-->
- [What are Diffusion Models? – Lilian Weng](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/): :numref:`sec_mdl-score-matching-diffusion-flow` için DDPM'den skor SDE'lerine ve kılavuzlamaya uzanan, 2024 yılına dek güncellenmiş kapsamlı bir difüzyon derlemesi.

<!--en:de445ead-->
- [Perspectives on Diffusion – Sander Dieleman](https://sander.ai/2023/07/20/perspectives.html): bir difüzyon modelinin nasıl aynı anda hem gürültü giderici, hem skor tahmin edicisi, hem ters SDE çözücüsü hem de bir akış olduğunu, yani :numref:`sec_mdl-score-velocity-dictionary` sözlüğünü gösterir.

<!--en:b5b5d4a7-->
- [The Annotated Diffusion Model – Hugging Face](https://huggingface.co/blog/annotated-diffusion): :numref:`sec_mdl-score-matching-diffusion-flow` matematiğini çalıştırılabilir koda bağlayan satır satır bir PyTorch DDPM gerçekleştirimi.

<!--en:48a210aa-->
[Tartışmalar](https://d2l.discourse.group/t/36870)
