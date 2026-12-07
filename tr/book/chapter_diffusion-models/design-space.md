<!--en:846cfc4f-->
# Olabilirlik, Ağırlıklandırma ve Tasarım Uzayı

<!--en:1251f191-->
Önceki bölümlerde difüzyon ve akış eşleştirme modellerini gürültü veya hız hedefleri üzerinde ağırlıksız karesel hatayla eğittik ve ürettikleri örneklerle değerlendirdik. :numref:`chap_gans` içindeki çekişmeli modellerin aksine difüzyon modelleri veri noktalarına olasılık yoğunlukları da atar: :citet:`sohl2015deep` ve :citet:`ho2020denoising`, ters Markov zincirinin kanıt alt sınırı (ELBO) gürültü düzeyleri boyunca gürültü öngörme regresyonlarının ağırlıklı bir toplamına ayrışan bir gizil değişken modeli tanımladığını gösterirken; olasılık akışı ODE'si anlık değişken değiştirme formülü aracılığıyla tam bir log-olabilirlik tanımlar :cite:`song2021score`.

<!--en:f1341191-->
Ayrıca :citet:`Kingma.Salimans.Poole.ea.2021` ve :citet:`Kingma.Gao.2023`, log sinyal-gürültü oranı $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ cinsinden yazıldığında her standart difüzyon ve akış eşleştirme amacının, bir $w(\lambda)$ fonksiyonuyla ağırlıklandırılmış aynı gürültü öngörme hatası integraline indirgendiğini gösterdi. Bu kayıp ağırlıklandırmasının yanı sıra :citet:`Karras.Aittala.Aila.ea.2022` (EDM), girdi/çıktı önkoşullandırmasını ve eğitim gürültü düzeyi dağılımını bağımsız tasarım eksenleri olarak belirledi. Bu bölümde ayrık ve sürekli ELBO ifadelerini türetiyor, üç modlu karışım üzerinde tam akış olabilirliklerini ve sınırlarını karşılaştırıyor, yayımlanmış amaçları ima ettikleri $w(\lambda)$ log-SNR ağırlıklandırmalarıyla birleştiriyor ve Fashion-MNIST üzerinde kontrollü tek etkenli bir ablasyon çalıştırıyoruz.

<!--en:f4fd67ad-->
## Olabilirlik Sınırı

<!--en:a0d2ecd0-->
Önce :numref:`sec_diffusion-gaussian-paths` içindeki zinciri bir üretici model olarak yazalım ve olabilirliğini sınırlayalım; gürültü regresyonu bundan kendiliğinden ortaya çıkacaktır.

<!--en:d5fa52ba-->
### Bir Gizil Değişken Modeli Olarak Zincir

<!--en:ed2f0518-->
İleri zincirin $k$. adımı mevcut noktayı küçültür ve gürültü ekler: $\mathbf{x}_k = \sqrt{1 - \beta_k}\, \mathbf{x}_{k-1} + \sqrt{\beta_k}\, \boldsymbol\epsilon_k$. Bu adımlar birleşerek $\alpha_k^2 = \prod_{j \le k}(1 - \beta_j)$ ve $\sigma_k^2 = 1 - \alpha_k^2$ olmak üzere tek bir Gauss çekilişine, yani $t_k = k/T$ zamanlarındaki VP yolu olan $\mathbf{x}_k = \alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon$ ifadesine dönüşür. Bu ileri zincirin dağılımları için $q$ yazıyoruz. Üretici model bunu öğrenilmiş Gauss adımları üzerinden geriye doğru çalıştırır:

<!--en:6ea44d1c-->
Burada $p(\mathbf{x}_T) = \mathcal{N}(\mathbf{0}, \mathbf{I})$ olup $\boldsymbol\mu_{\boldsymbol\theta}$ ağın hesapladığı ortalama, $\nu_k$ ise sabit varyanslardır ($\sigma_k$ yolun gürültü ölçeği olarak kalır).

<!--en:dfe8309f-->
$\mathbf{x}_0$ noktasının yoğunluğu, bu bileşik dağılımın $\mathbf{x}_{1:T}$ gizil değişkenleri üzerinden integralidir; bu da veri uzayının $T$ kopyası üzerinde hesaplayamadığımız bir integraldir. Gizil değişkenler üzerindeki herhangi bir $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)$ dağılımı bunu bir beklentiye dönüştürür: $p_{\boldsymbol\theta}(\mathbf{x}_0) = \mathbb{E}_{q}\big[p_{\boldsymbol\theta}(\mathbf{x}_{0:T}) / q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big]$. Logaritma içbükey olduğundan bir ortalamanın logaritması en az logaritmaların ortalaması kadardır (Jensen eşitsizliği). Negatif log-olabilirlik için bu bir üst sınır verir:

<!--en:c5e598b9-->
Bu, varyasyonel çıkarımın (:numref:`sec_mdl-latent-em-elbo`) işareti ters çevrilmiş *kanıt alt sınırıdır* (ELBO). Çoğu gizil değişken modelinde gerçek sonsala yaklaşması için $q$ dağılımının öğrenilmesi gerekir; burada ise onu ileri zincir sağlar ve hakkında hiçbir şey öğrenilmez. Eşitsizlikteki boşluk $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$ değeridir; dolayısıyla $\mathbf{x}_0$ verildiğinde öğrenilen ters zincir ileri zinciri bire bir izlediğinde sınır sıkıdır. Veri üzerinden ortalaması alındığında sınır en az $\mathbb{E}_{p}[-\log p_{\boldsymbol\theta}(\mathbf{x}_0)] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$ çapraz entropisi kadardır; bu nedenle bir kipi düşüren bir model o modun her noktasında bedel öder.

<!--en:db15ae47-->
İki zinciri karşılaştırmak için çarpanlarına ayrılmış biçimlerini, yani $p_{\boldsymbol\theta}$ için yukarıdaki çarpımı ve $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) = \prod_k q(\mathbf{x}_k \mid \mathbf{x}_{k-1})$ ifadesini yerine koyarız; bu işlem sınırı adım başına bir terime böler:

<!--en:3e30ae1d-->
Öğrenilen adım $\mathbf{x}_k$ noktasından $\mathbf{x}_{k-1}$ noktasına, ileri adım ise ters yöne gittiğinden $k$. terim henüz bir ıraksama olarak okunamaz. Bayes kuralı ileri adımı tersine çevirir. Markov özelliği gereği ayrıca $\mathbf{x}_0$ üzerine koşullandırdığımızda ileri adım değişmez ve ardından şu bağıntı elde edilir:

<!--en:9e32b743-->
$k \ge 2$ için yerine konulduğunda marjinallerin oranları teleskopik biçimde sadeleşir: $\prod_{k=2}^{T} q(\mathbf{x}_{k-1} \mid \mathbf{x}_0) / q(\mathbf{x}_k \mid \mathbf{x}_0) = q(\mathbf{x}_1 \mid \mathbf{x}_0) / q(\mathbf{x}_T \mid \mathbf{x}_0)$ ve pay, $k = 1$ adımında geriye kalan ileri adımı götürür. Kalan her logaritma beklenti altında bir ıraksamadır:

<!--en:f21b9390-->
$L_T$ *önsel terimi* zincirin örnekleyicinin başladığı Gauss dağılımında sonlandığını denetler; $L_{k-1}$ *gürültü giderme terimleri* öğrenilen her adımı bilinen bir temiz nokta için $k$. adımın tersi olan *ileri sonsal dağılım* ile karşılaştırır ve $L_0$ *yeniden yapılandırma terimi* son adımı puanlar. $\mathbf{x}_0$ üzerine koşullandırmak ileri sonsal dağılımı hesaplanabilir kılar: $\mathbf{x}_{k-1}$ değişkeninde iki Gauss dağılımının, yani ileri adım ile $q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$ dağılımının çarpımı olarak kendisi de bir Gauss dağılımıdır (Alıştırma :exref:`ex_design-space-forward-posterior` tam kareye tamamlar):

<!--en:8a58f511-->
Ortalama, temiz noktanın ve gürültülü noktanın $\mathbf{x}_{k-1}$ değişkenini koyduğu yerlerin ağırlıklı bir ortalamasıdır ve varyans ileri adımın $\beta_k$ değerinin altındadır: her iki ucu bilmek ortayı sabitleştirir.

<!--en:c88c9d42-->
Önsel terim ve gürültü giderme terimleri Gauss dağılımlarını karşılaştırır; dolayısıyla tek bir formül bunları değerlendirir. $d$ boyutta eşyönlü Gauss dağılımları için

<!--en:22acdd36-->
ifadesi geçerlidir; bu da :numref:`subsec_gan_fit` içindeki formülün özel bir durumudur. İlk kısım yanlış varyansı, ikinci kısım ise ikinci varyansın birimleriyle ölçülen yanlış ortalamayı cezalandırır.

<!--en:583b8091-->
Her terim ne kadar büyüktür? En küçük örnek elle çözülebilir. Tek bir koordinat, $\mathcal{N}(0, 1)$ dağılımından çekilen veri, $\alpha_1^2 = \tfrac12$ ve $\alpha_2^2 = \tfrac14$ olacak biçimde $\beta_1 = \beta_2 = \tfrac12$ seçilmiş $T = 2$ adımlı bir zincir ve mümkün olan en iyi öğrenilmiş ortalamaları ele alalım. Önsel terim zincirin sonu olan $\mathcal{N}(\alpha_2 x_0, \tfrac34)$ dağılımını $\mathcal{N}(0, 1)$ ile karşılaştırır ve $x_0^2/8 + 0.019$, yani ortalama olarak $0.144$ değerine eşittir: iki büyük adım $x_0$ bilgisinin çoğunu geride bırakır. İkinci adımın ileri sonsal dağılımı $\tfrac{\sqrt 2}{3}(x_0 + x_2)$ ortalamasına ve $\tilde\beta_2 = \tfrac13$ varyansına sahiptir; en iyi öğrenilmiş adım ise bu ortalamadaki $x_0$ yerine $x_2$ üzerinden yapılan ve hâlâ $\tfrac34$ varyansla belirsiz olan en iyi tahminini koyar. İleri adımın kendi varyansı olan $\nu_k = \beta_k$ seçildiğinde beklenen sınır

<!--en:38306be6-->
yani $\mathcal{N}(0, 1)$ dağılımının gerçek negatif log-olabilirliğidir: Gauss verisi ve bu varyanslar için iki adım bile sınırı tam yapar. Kontrol etmesi en kolay olanı yeniden yapılandırma terimidir. $x_1$ verildiğinde temiz nokta hâlâ tam olarak $\nu_1$ değerine eşit olan $\tfrac12$ varyansla belirsizdir; dolayısıyla $L_0 = \tfrac12 \log(2\pi \cdot \tfrac12) + \tfrac12 = 1.072$ olur. Bunun yerine $\nu_2 = \tilde\beta_2$ seçilirse $L_1$ değeri $0.25$ düzeyine ve sınır da $1.466$ değerine yükselir. Bunun nedeni akılda tutmaya değerdir. İleri sonsal dağılım $x_0$ noktasını bilir, bu yüzden varyansı küçüktür; $x_2$ noktasından başlayan öğrenilmiş adım ise bunu bilmez ve varyansının bu belirsizliği de içermesi gerekir. $T = 1000$ değerinde önsel terim neredeyse sıfırdır, her adım küçüktür ve eğitim sinyalini gürültü giderme terimleri taşır.

<!--en:a64206d7-->
### Sınırdan Ağırlıklı Regresyona

<!--en:6fe9c849-->
Her gürültü giderme terimi varyansları ağa bağlı olmayan iki Gauss dağılımını karşılaştırır; bu nedenle :eqref:`eq_diffusion-gauss-kl` uyarınca yalnızca ortalamalar arasındaki uzaklık $\boldsymbol\theta$ parametresini içerir:

<!--en:f9421773-->
Burada sabit terim $\nu_k = \tilde\beta_k$ için sıfırlanır: her adım ağdan ileri sonsal dağılımın ortalamasını ister.

<!--en:87610964-->
Ağın bu ortalamayı doğrudan üretmesi gerekmez. :eqref:`eq_diffusion-posterior` içine $\mathbf{x}_0 = (\mathbf{x}_k - \sigma_k \boldsymbol\epsilon)/\alpha_k$ konulduğunda ve $\sigma_k^2 = \beta_k + (1 - \beta_k)\sigma_{k-1}^2$ kullanıldığında $\mathbf{x}_k$ katsayıları birleşerek $1/\sqrt{1 - \beta_k}$ olur ve ortalama şu biçimi alır:

<!--en:09f5e99e-->
$\mathbf{x}_k$ ve $k$ girdilerini alan bir ağ burada $\boldsymbol\epsilon$ dışındaki her büyüklüğü bilir; bu yüzden ağın gürültüyü öngörmesine izin verir ve ortalamasını aynı yolla oluştururuz:

<!--en:f6c18877-->
Böylece iki ortalamanın farkı gürültü hatasının bir katı olur:

<!--en:773c3093-->
Sınırın her terimi, bir ağırlıkla çarpılmış olarak tek bir düzeyde :numref:`sec_diffusion-gaussian-paths` gürültü regresyonudur ve bu ağırlık $\nu_k = \tilde\beta_k$ için $\beta_k / (2(1 - \beta_k)\sigma_{k-1}^2)$ değerine eşittir. $k$. adım boyunca sinyal-gürültü oranı $\alpha_k^2/\sigma_k^2$, $\sigma_k^2 / ((1 - \beta_k)\sigma_{k-1}^2) = 1 + \beta_k/((1 - \beta_k)\sigma_{k-1}^2)$ çarpanı kadar düşer; dolayısıyla $\lambda_k = \log(\alpha_k^2/\sigma_k^2)$ ile ağırlık şöyle yazılır:

<!--en:72a3a39d-->
Sınır, her adımı log-SNR değerini ne kadar düşürdüğüne göre ücretlendirir. Hücre, VP zincirimiz ($T = 1000$) boyunca her iki ağırlığı yarım log-SNR adımının yanında yazdırır.

<!--en:70dfbb6d-->
Adımların küçük olduğu yerlerde $\nu_k = \tilde\beta_k$ ağırlığı log-SNR adımının yarısına eşittir ve $\nu_k = \beta_k$ ağırlığı bundan yalnızca başlangıçta ayrılır. Her ikisi de log-SNR değerinin en hızlı düştüğü ilk adımlarda en büyüktür: yazdırılan yarım adımların iki katı $k = 2$ noktasında $0.78$ ve $k = 10$ noktasında $0.157$ verir. Eşit zaman adımlı hiçbir ızgara bundan kaçamaz. Sabit bir $\beta$ bile $k$. adımda log-SNR değerini en az $\log(k/(k-1))$ kadar düşürür ($k = 2$ için $\log 2 \approx 0.69$, $k = 10$ için $\log(10/9) \approx 0.105$); bizim $\beta$ değerimiz zincir boyunca büyür ve ilk adımlarımız daha da fazla düşer. İlk birkaç düzine adımdan sonra her iki ağırlık da $0.01$ yakınında veya altında kalır. :numref:`sec_diffusion-gaussian-paths` içindeki basit kayıp olan

<!--en:886be93e-->
ifadesi, $\{1, \ldots, T\}$ üzerinde birörnek dağılımlı $k$ ile her ağırlığı bire eşitler ve böylece sınıra kıyasla en az gürültülü adımları ihmal eder. :citet:`ho2020denoising` buna karşın bu kaybın daha iyi örnekler verdiğini buldu. Söz konusu adımlar bir görüntünün en ince ayrıntılarını taşır (:numref:`subsec_diffusion-design-space-scales`); bir olabilirlik bunları eksiksiz sayarken bir izleyici neredeyse hiç fark etmez.

<!--en:e9ed5cb8-->
Adımlar küçüldükçe ağırlıklı toplam log-SNR üzerinden bir integrale dönüşür:

<!--en:e2b46504-->
Burada $\mathbf{x}_\lambda$, en küçük gürültü düzeyindeki $\lambda_{\max}$ değerinden yolun sonundaki $\lambda_{\min}$ değerine kadar uzanan, log-SNR değeri $\lambda$ olan yol noktasıdır :cite:`Kingma.Salimans.Poole.ea.2021`. Sözlü olarak sınır, birim ağırlıkla log-SNR üzerinden integrali alınan gürültü hatası artı iki uç terimdir. Bu limit $\lambda$ cinsinden küçük adımlar gerektirir ki zincirin ızgarası veri ucunda bundan yoksundur: $T$ ne olursa olsun birinci adımdan ikinci adıma log-SNR $\log 2$ değerinden fazla düşer. Orada zincirin sınırı gevşektir (Alıştırma :exref:`ex_design-space-weights-of-the-bound`).

<!--en:12482cc8-->
### Karışım İçin Sayısal Değerlendirme

<!--en:63ba440e-->
Eğitilmiş bir ağın olabilirliğini iki sayı ölçer. :eqref:`eq_diffusion-elbo-continuous` sınırı stokastik ters sürece aittir. :numref:`sec_diffusion-integration` içindeki olasılık akışı ODE'si ise gürültüden veriye belirlenimci bir gönderimdir ve yoğunluğu değişken değiştirme yoluyla bulunur. Tam alan için bu ikisi uyuşur; eğitilmiş bir ağ için uyuşmaları gerekmez. VP yolu üzerinde :numref:`sec_diffusion-gaussian-paths` karışım tarifiyle $20{,}000$ adım boyunca bir gürültü öngörücüsü eğitiyoruz.

<!--en:225f161a-->
$d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ denkleminin bir yörüngesi boyunca log-yoğunluk $-\nabla \cdot \mathbf{u}_t$ hızında değişir: akış noktaları birbirinden uzaklaştırdığında yoğunluk incelir. Bu, :numref:`sec_mdl-continuous-normalizing-flows` içindeki anlık değişken değiştirme formülüdür. Küçük bir $t_{\min}$ anındaki veri noktasından yoğunluğun standart bir Gauss olduğu $t = 1$ anına kadar integral alındığında şu ifade elde edilir:

<!--en:d39b2bd2-->
`pf_nll`, alanın en hızlı değiştiği veriye doğru sıklaşan 100 adım üzerinde noktayı ve birikmiş ıraksamasını birlikte integre eder. Adım başına alanı dört kez değerlendiren ve :numref:`sec_diffusion-samplers` içindeki Heun yönteminin bir akrabası olan klasik dördüncü mertebeden Runge-Kutta yöntemini (:numref:`sec_mdl-euler-runge-kutta`) kullanır. Hız, :numref:`sec_diffusion-gaussian-paths` dönüşümleri aracılığıyla gürültü öngörüsünden gelir. Iraksama, koordinat başına bir ileri kip türeviyle hesaplanan $2 \times 2$ Jacobi matrisinin izidir; $d$ boyutta bu, değerlendirme başına $d$ türev demektir ve bir görüntünün daha ucuz bir tahmine ihtiyaç duymasının nedeni budur (Alıştırma :exref:`ex_design-space-hutchinson`). Gürültünün sinyalin yaklaşık $1\%$ kadarı olduğu $t_{\min} = 0.001$ noktasından başlıyor ve karışımın tam gürültü öngörüsünü referans olarak alıyoruz.

<!--en:3835c530-->
Şimdi `mix` üzerinden 20 000 test noktası çekiyor ve ilk 4000 nokta üzerinde hem tam gürültü öngörücüsü `eps_exact` hem de eğitilmiş ağ `ema` ile `pf_nll` çalıştırarak olasılık akışı negatif log-olabilirliklerini gerçek `-mix.log_prob(test)` değerleriyle karşılaştırıyoruz:

<!--en:735e69e5-->
Tam alanın akışı, nokta başına gerçek 2.5 nat değerini yaklaşık dört ondalık basamağa kadar yeniden üretir; bu da integratörü doğrular. Eğitilmiş ağın negatif log-olabilirliği bunun binde birkaç nat yakınında yer alır ve eşleştirilmiş farkın standart hatası yaklaşık binde bir düzeyindedir. Ağ yalnızca nasıl örnek çekileceğini değil, yoğunluğun kendisini de öğrenmiştir.

<!--en:57f2db83-->
Sınırın iki uç terimine ihtiyacı vardır. Önsel terim yaklaşık $\tfrac12 \alpha_1^2 \|\mathbf{x}_0\|^2 \approx 2 \cdot 10^{-4}$ nattır. Son adım, en küçük gürültü düzeyinin $e^{-\lambda_{\max}} = \sigma^2/\alpha^2$ varyansıyla $\hat{\mathbf{x}}_0$ çevresinde bir Gauss üretir ve $\mathbf{x}_0 - \hat{\mathbf{x}}_0 = (\sigma/\alpha)(\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)$ olduğundan şu elde edilir:

<!--en:6354cc87-->
Hücre yazdırmadan önce bu dağılımı öngörebiliriz. İki boyutta $0.01$ gürültü düzeyinde ilk kısım, çok dar bir Gauss dağılımının log-normalleştiricisi olan yaklaşık $-7.3$ nattır. İkinci kısım ise bu kadar küçük bir gürültüyü verinin kendi değişiminden ayırt edemeyen bir ağın beklenen karesel hatasının yarısı olan yaklaşık $1$ değerindedir; böylece $L_0 \approx -6.3$ olur. Sınırın tamamı 2.5 nat yakınındaysa tek başına integral yaklaşık $2.5 + 6.3 \approx 8.8$ nat olmalıdır. İki parça da tek başına bir olabilirlik değildir; yalnızca toplamları bir olabilirliği sınırlar.

<!--en:647d8fe1-->
`bound`, birörnek ve katmanlı $\lambda$ kullanarak integrali Monte Carlo yöntemiyle tahmin eder. Sınırı $0.01$ nat duyarlılığına sabitlemek birkaç milyon ağ değerlendirmesi gerektirir. İki öngörücü arasındaki fark ise her ikisi de aynı noktaları, düzeyleri ve gürültüyü gördüğünde çok daha az değerlendirme gerektirir; çünkü Monte Carlo gürültüsünün çoğu bu durumda her ikisinde ortaktır ve birbirini götürür (:numref:`subsec_mdl-paired-comparisons`); bu nedenle `bound`, paylaşılan çekilişler üzerinde bir öngörücü listesini değerlendirir.

<!--en:872fd08e-->
Hücre öngörüyü doğrular: yaklaşık 8.75 natlık bir integral ve yaklaşık $-6.3$ değerinde uç terimler. Tam alan için 20 000 test noktasının tamamı üzerinden nokta nokta eşleştirilmiş sınır eksi gerçek negatif log-olabilirlik farkı, $0.015$ standart hatası dahilinde sıfırdır; dolayısıyla mümkün olan en iyi öngörücüyle sürekli sınır bu duyarlılıkta hiçbir boşluk göstermez. Ağın sınırı, binde yarım duyarlılıkla çözümlenen eşleştirilmiş bir farkla tam alanın sınırının yaklaşık yüzde yarım nat üzerinde yer alır. Her iki ölçüt de hemfikirdir: bu karışım üzerinde ağ, maksimum olabilirliğin yüzde yarım nat yakınındadır.

<!--en:54f9595e-->
### Sınıra Karşı Basit Kayıp

<!--en:2d5f8698-->
Bu sonuç girişteki soruyu henüz yanıtlamaz. Fazladan kapasite varken tüm düzeyleri kapsayan her ağırlıklandırma aynı minimize ediciye, yani tam gürültü öngörüsüne sahiptir; dolayısıyla herhangi biri bu kadar yakına düşerdi. Ağırlıklandırma ancak ağ her yerde tam olamayacak kadar küçük olduğunda önem kazanabilir; o zaman hatanın nereye gideceğine karar verir. Bu nedenle iki ağırlıklandırmayla, yani basit kayıpla ve sınırın kendi ağırlıklandırmasıyla (`bound_loss` fonksiyonunun `time_at` aracılığıyla çektiği birörnek $\lambda$), tam genişlikte ve 32 gizli birimle ikişer tohumdan gürültü öngörücüleri eğitiyoruz. Deneyi karşılanabilir tutmak için sekiz modelin her birine yukarıdaki modelin yarı bütçesi olan 10 000 adım verilir. Sonucu okumadan önce tahmin edebiliriz. Tam genişlikte iki ağırlıklandırma neredeyse uyuşmalıdır. 32 birimde ise sınır ağırlıklı model, doğrudan onun üzerinde eğitildiği için daha düşük sınıra sahip olmalıdır. Basit kayıp çekilişlerinin çok daha azını neredeyse temiz noktalara, daha fazlasını ise her örneğin ve her akış yörüngesinin içinden geçtiği gürültülü düzeylere harcar; dolayısıyla orada daha iyi sonuç verebilir.

<!--en:fcf88413-->
Her model üç yolla puanlanır: test noktaları üzerinde tam alandan eşleştirilmiş fark olarak sınırla ve akış olabilirliğiyle, ayrıca paylaşılan gürültüden atasal zincirle çekilip gerçek yoğunluk altında puanlanan örnekleriyle. Örnekler için gerçek yoğunluk altındaki ortalama negatif log-olabilirliklerini ve her moddan üç standart sapmadan daha uzakta kalan noktalar olan sapanların kesrini raporluyoruz; verinin kendisi yaklaşık 2.47 nat ve %1 puan alır.

<!--en:928b5178-->
Tam genişlikte ağırlıklandırma çok az fark yaratır. Dört modelin tamamı her iki ölçütte de tam alanın yüzde iki nat yakınında yer alır ve verininkine yakın sapan kesirleriyle örnekleri birbirinden ayırt edilemez. Yine de her ağırlıklandırma kendi ölçütünde şimdiden öndedir: sınırda binde bir ila beş nat, akışta ise yüzde yarım ila bir nat kadar. 32 birimde bu ayrışma büyür ve örneklere ulaşır. Sınır ağırlıklı model yüzde bir ila iki nat daha düşük bir sınıra sahiptir. Olabilirlik üzerinde bir sınır olmayan basit kayıp ise buna karşın daha iyi akış olabilirliği (yüzde bir ila iki daha düşük negatif log-olabilirlik) ve daha iyi örnekler verir: yüzde iki ila altı daha düşük örnek negatif log-olabilirliği ve %2.0 ila %2.3 değerine karşılık yaklaşık %1.5 ila %1.8 ile daha az sapan. Bu karışım üzerinde sınırla eğitim yapmak küçük ağa en iyi olabilirliğini vermemiştir. Olası neden tahmin ettiğimiz şeydir, yani çekilişlerin nereye gittiğidir: $[-10.05, 9.12]$ üzerinde birörnek $\lambda$, sınır çekilişlerinin yaklaşık $7/19$ kadarını, yani üçte birinden fazlasını noktanın neredeyse temiz olduğu $\lambda = 2$ üzerine koyarken, VP yolumuz üzerindeki birörnek $t$ oraya yaklaşık onda birini koyar.

<!--en:b7e9512b-->
Dolayısıyla girişteki sorunun yanıtı bir şerhle birlikte hayırdır. Basit kayıp olabilirlik sınırı değil, sınırın başka bir ağırlık altındaki integrandıdır. Bol kapasite varken ağırlık her iki olabilirliği de en fazla yüzde bir nat civarında oynatır; az kapasite varken ise bir yanda daha iyi bir sınır, diğer yanda daha iyi bir akış olabilirliği ve daha iyi örnekler arasında seçim yapar.

<!--en:b77ff78d-->
## Ağırlıklandırmalar Olarak Amaç Fonksiyonları

<!--en:9e8895f3-->
Sınır log-SNR değişkeninin her birimini eşit ağırlıklandırır, basit kayıp zincirin her adımını eşit ağırlıklandırır ve akış eşleştirme başka bir yol üzerinde bir hız regresyonu yapar. Ortak bir değişkende bunlar üç farklı ağırlıklandırmaya sahip tek bir amaçtır.

<!--en:16a96aed-->
### Log-SNR Biçimi

<!--en:bb35f8a3-->
Kayıplarımızın her biri bir $t$ zamanı çeker, $\mathbf{x}_t$ noktasını oluşturur ve bir hedefin karesel hatasını alır. Sabit $\mathbf{x}_t$ noktasında her hedef, yalnızca $t$ değerine bağlı skaler bir eğimle gürültü öngörüsünün afin bir fonksiyonudur; dolayısıyla her karesel hata, hedef ve yol tarafından belirlenen bir $c(t)$ çarpanı için $c(t)\, \|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$ biçimindedir. Değişkeni $t$ yerine $\lambda$ yapmak :citet:`Kingma.Gao.2023` biçimini verir:

<!--en:73d84973-->
Burada $p(t)$ eğitim zamanlarının yoğunluğudur. Böylece bir kayıp tek bir fonksiyonla, yani her log-SNR değerinde gürültü hatasını ne kadar önemsediğiyle eksiksiz olarak tanımlanır. :eqref:`eq_diffusion-elbo-continuous` sınırı $w \equiv 1$ ağırlıklandırmasıdır.

<!--en:448409c4-->
İntegralin içindeki beklenti yola bağlı değildir: aynı $\lambda$ değerinde iki yol ölçeğe kadar aynı gürültülü noktayı tutar (:numref:`sec_diffusion-gaussian-paths`), bu yüzden ağ aynı öngörü problemiyle karşılaşır. Dolayısıyla bir çizelge $\mathcal{L}_w$ kaybına yalnızca ağırlıklandırma ve $\lambda_{\min}$ ile $\lambda_{\max}$ uç noktaları aracılığıyla girer; sınır için aynı uç noktalara sahip çizelgeler aynı kaybı verir :cite:`Kingma.Salimans.Poole.ea.2021`.

<!--en:ada8b379-->
En küçük çözümlü örnek olarak doğrusal yol üzerinde birörnek $t$ ile gürültü kaybını, yani $c = p = 1$ durumunu ele alalım. Orada $\sigma_t/\alpha_t = t/(1 - t) = e^{-\lambda/2}$ olduğundan $t = 1/(1 + e^{\lambda/2})$ ve $|dt/d\lambda| = \tfrac18 \operatorname{sech}^2(\lambda/4)$ bulunur. $w(\lambda) = \tfrac14 \operatorname{sech}^2(\lambda/4)$ ağırlıklandırması, sinyal ile gürültünün eşit güçte olduğu $\lambda = 0$ merkezli ve her iki yanda $e^{-|\lambda|/2}$ gibi azalan bir tümsektir.

<!--en:d1c27fb2-->
### Yayımlanmış Amaçların Ağırlıklandırmaları

<!--en:fc11ddbc-->
Diğer amaçlar iki dönüşüm gerektirir. VP yolu üzerinde :citet:`Salimans.Ho.2022` tarafından tanımlanan $\mathbf{v}$-hedefi $\hat{\mathbf{v}} - \mathbf{v} = (\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)/\alpha_t$ bağıntısını sağlar; dolayısıyla $c = 1/\alpha_t^2 = 1 + e^{-\lambda}$ olur. Doğrusal yol üzerindeki hız da aynı bağıntıyı sağlar ve orada $1/\alpha_t = 1 + e^{-\lambda/2}$ geçerlidir. Birörnek $t$ ile bu durum, her biri sabit bir çarpana kadar aşağıdaki ağırlıklandırmaları verir (Alıştırma :exref:`ex_design-space-implied-weighting` bunları türetir). Kendi düzeylerini çeken EDM satırı, aşağıda EDM ile birlikte tanımlanan $\sigma_{\mathrm{data}}$ veri ölçeğini kullanır.

<!--en:da256756-->
| amaç | yol ve gürültü düzeyleri | $w(\lambda)$ |

<!--en:c3891fb2-->
| sınır (ELBO) | herhangi bir yol | $1$ |

<!--en:b4980c9a-->
| gürültü, DDPM | VP, doğrusal $\beta$, birörnek $t$ | $\lvert dt/d\lambda\rvert$ |

<!--en:578f4130-->
| gürültü | doğrusal, birörnek $t$ | $\operatorname{sech}^2(\lambda/4)$, $\lambda = 0$ noktasında bir tümsek |

<!--en:710fa150-->
| gürültü | kosinüs, birörnek $t$ | $\operatorname{sech}(\lambda/2)$ |

<!--en:6028811a-->
| $\mathbf{v}$ | kosinüs, birörnek $t$ | $e^{-\lambda/2}$ |

<!--en:878d5ddc-->
| hız (akış eşleştirme) | doğrusal, birörnek $t$ | $e^{-\lambda/2}$ |

<!--en:8974faf6-->
| EDM | $\log(\sigma_t/\alpha_t) \sim \mathcal{N}(-1.2, 1.2^2)$ | $\mathcal{N}(\lambda; 2.4, 2.4^2)\,(e^{-\lambda} + \sigma_{\mathrm{data}}^2)$ |

<!--en:fec6f9e5-->
Bu tür cebirsel işlemlerde bir çarpan hatası yapmak kolaydır; bu yüzden iki satırı ve DDPM ağırlıklandırmasının tepe noktasını bilgisayara kontrol ettirelim. `weighting`, birörnek $t$ için hiçbir cebir kullanmadan $w(\lambda)$ değerini hesaplar: $c(t)$ çarpanı sabit bir $\mathbf{x}_t$ noktasında `x0_eps` ve `target` fonksiyonlarının verdiği öngörülen gürültüye göre hedef eğiminin karesidir ve $d\lambda/dt$ türevi `rates` fonksiyonunda olduğu gibi ileri kip türevle elde edilir.

<!--en:6469e729-->
Hız ağırlıklandırması yazdırılan her basamağa kadar $e^{-\lambda/2}$ değerindedir ve $\mathbf{v}$ ağırlıklandırması $\lambda = -8$ ile $4$ arasında aynı eğrinin $0.64$ katıdır. Gürültülü uçta $0.642$ olan bu sabit $2 \cdot 1.008/\pi$ değeridir. Bizim kosinüs yolumuz, $0.008$ büyüklüğünde küçük bir kaydırmayla ve birden başlayacak biçimde yeniden ölçeklenerek tanımlanan $\alpha_t \propto \cos\big(\tfrac{\pi}{2}(t + 0.008)/1.008\big)$ biçimindeki :citet:`Nichol.Dhariwal.2021` yoludur; dolayısıyla açısı $\cos\frac{\pi t}{2}$ açısına göre biraz daha yavaş ilerler. Kaydırma yalnızca noktanın neredeyse temiz olduğu yerde önem taşır ve orada oran düşerek $\lambda = 6$ noktasında $0.62$, $\lambda = 8$ noktasında ise $0.53$ olur. O halde bir sabite ve söz konusu temiz uca kadar kosinüs yolu üzerindeki $\mathbf{v}$-öngörüsü ile doğrusal yol üzerindeki akış eşleştirme aynı amaçtır :cite:`Gao.Hoogeboom.Heek.ea.2024`. VP yolu üzerindeki gürültü kaybı, sinyal ile gürültünün eşit olduğu noktanın biraz gürültülü tarafında, $\lambda = -0.9$ değerinde tepe yapar. :numref:`sec_diffusion-gaussian-paths` içindeki hız ve gürültü modelleri öğrendikleri şeyde değil ağırlıklandırmalarında ayrılır (:numref:`fig_diffusion-weightings`).

<!--en:dd2a113f-->
![Log sinyal-gürültü oranı $\lambda$ üzerinde gürültü hatasının ağırlıklandırmaları olarak difüzyon amaçları. (a) Logaritmik ölçekte $w(\lambda)$: sınır düzdür, doğrusal $\beta$ çizelgeli VP yolu üzerindeki gürültü kaybı $\lambda \approx -1$ yakınında tepe yapar, $\mathbf{v}$-öngörüsü ile akış eşleştirme $e^{-\lambda/2}$ eğrisini paylaşır ve EDM ağırlıklandırması (makaledeki $\sigma_{\mathrm{data}} = 0.5$ değeriyle) bir tümsektir. (b) Üç yol üzerinde birörnek $t$ altında ve doğrusal yol üzerinde :citet:`Esser.Kulal.Blattmann.ea.2024` logit-normal zamanları altında $\lambda$ yoğunluğu.](../img/mdl-diffusion-weightings.svg)

<!--en:846b6517-->
Bu ağırlıklandırmalardan hangileri olabilirlik sınırıdır? Şaşırtıcı biçimde birden fazlası. Bir $\mu$ düzeyinin altında bir ve üzerinde sıfır olan bir ağırlıklandırma, $\mu$ log-SNR düzeyine kadar gürültü eklenmiş veri için :eqref:`eq_diffusion-elbo-continuous` sınırıdır: böyle bir veri yola $\mu$ noktasından başlar, dolayısıyla sınırında yalnızca $\mu$ altındaki düzeyler kalır. $\lambda$ değişkeninde monoton olarak azalan bir ağırlıklandırma bu tür basamakların pozitif bir karışımıdır. Böyle bir $\mathcal{L}_w$ bu nedenle rastgele düzeyde Gauss gürültüsüyle çoğaltılmış veri için olabilirlik sınırıdır :cite:`Kingma.Gao.2023`. $w = e^{-\lambda/2}$ için karıştırma yoğunluğu olan $-w'(\mu) = \tfrac12 e^{-\mu/2}$ düşük log-SNR yönünde büyür; bu yüzden $\mathbf{v}$-öngörüsü ve akış eşleştirme, çoğunlukla ağır olmak üzere rastgele bir düzeye kadar gürültü eklenmiş verinin olabilirlik eğitimidir. Bunlar ağır gürültüden sağ çıkan kaba yapıyı eğitir ve olabilirliğe baskın çıkan en ince ayrıntıya çok az ağırlık verir. DDPM gürültü kaybı ve EDM ağırlıklandırması ise birer tepe noktasına sahiptir ve bu türden bir sınır değildir.

<!--en:08a7608c-->
### Önem Örneklemesi Olarak Zaman Dağılımı

<!--en:30949ba4-->
Eğitim zamanları :eqref:`eq_diffusion-weighted-loss` ifadesine yalnızca $w(\lambda) = 2c\, p\, |dt/d\lambda|$ çarpımı aracılığıyla girer. İlke olarak eğitim zamanlarının yoğunluğu ve ağırlıklandırma ayrı seçimlerdir: aralığı kapsayan herhangi bir $p(\lambda)$ yoğunluğundan çekilen $\lambda$ için

<!--en:d596c229-->
bağıntısı :numref:`sec_mdl-bayes-importance` içindeki önem örneklemesi özdeşliğidir; dolayısıyla $p(\lambda)$ yalnızca tahminin varyansını değiştirir. Yine de bu seçim önemlidir. Doğrusal $\beta$ çizelgeli VP yolu üzerinde birörnek $t$, çekilişlerinin neredeyse yarısını sınır integrandının küçük olduğu $\lambda = -3$ altına harcar (:numref:`fig_diffusion-weightings` içindeki (b) paneli): oradaki $\mathbf{x}_t$ neredeyse gürültünün kendisidir ve ondan gürültüyü öngörmek kolaydır. :citet:`Nichol.Dhariwal.2021` bu nedenle kosinüs yoluna geçti. Sınırın kendisini tahmin etmek için adımlarını da önem örneklemesiyle çektiler (Alıştırma :exref:`ex_design-space-weights-of-the-bound`).

<!--en:f4a1e89d-->
Uygulamada kimse $p(\lambda)$ değerine bölmez; bu yüzden zaman dağılımı kılık değiştirmiş bir ağırlıklandırmadır. Yaygın bir seçim, $n \sim \mathcal{N}(0, 1)$ olmak üzere $t = 1/(1 + e^{-(m + s n)})$ biçimindeki :citet:`Esser.Kulal.Blattmann.ea.2024` *logit-normal* dağılımıdır: $m$ merkezi zamanları yol boyunca kaydırır, $s$ yayılımı ne kadar sıkı kümelendiklerini belirler ve $m = 0$ bunları $t = \tfrac12$ çevresinde yoğunlaştırır. $m = 0$ değerinde bölme yapılmadan kullanıldığında kaybın ağırlıklandırmasını yolun ortası çevresindeki bir tümsekle çarpar.

<!--en:d6330026-->
## Tasarım Uzayı

<!--en:a22fd4be-->
Bir difüzyon makalesi bir yolu, bir hedefi, bir ağırlıklandırmayı, eğitim düzeylerini, bir ağı ve bir örnekleyiciyi sabitler. :citet:`Karras.Aittala.Aila.ea.2022` bu seçimleri birbirinden ayırmış ve çoğunun bağımsız olarak yapılabileceğini göstermiştir; bunları teker teker karşılaştırmamıza olanak tanıyan şey budur.

<!--en:4347bbe1-->
Bu seçimlerden biri olan hedef, her hedefin aynı gürültü hatasının bir ağırlıklandırmasına dönüştüğü önceki kısımda ortadan kaybolmuş gibi görünür. Ağırlıklandırma bakış açısı bir kaybı hangi fonksiyonun minimize ettiğini söyler. Buna karşılık sonlu bir ağın o fonksiyonu üretmesinin ne kadar zor olduğu veya bir çıktı başka bir çıktıya dönüştürüldüğünde hatanın ne kadar büyüdüğü hakkında hiçbir şey söylemez. Dolayısıyla aynı ağırlıklandırmaya sahip iki kayıp farklı ağlar eğitebilir (Alıştırma :exref:`ex_design-space-implied-weighting` içindeki son şık bu farkı inceler) ve ağdan ne üretmesinin istendiği hâlâ önem taşır.

<!--en:9e162eeb-->
### EDM Tablosu

<!--en:0417e37d-->
Kendi yöntemlerini EDM olarak adlandıran Karras vd. tarafından tanımlanan sütunlarda, :numref:`tab_diffusion_models` içindeki üç model ve EDM yönteminin kendisi şöyle okunur:

<!--en:6f21075b-->
| yöntem | eğitim: yol, düzeyler, ağırlıklandırma | ağ çıktısı | örnekleyici |

<!--en:fae3b5a9-->
| DDPM | VP, doğrusal $\beta$, birörnek $t$, basit kayıp | gürültü | atasal zincir, 1000 adım |

<!--en:94398cef-->
| NCSN | $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$, geometrik $\sigma$ merdiveni, $\sigma^2$ ağırlığı | skor | tavlanmış Langevin dinamiği |

<!--en:f2a6dd45-->
| akış eşleştirme | doğrusal, birörnek $t$ | hız | Euler veya uyarlanabilir bir ODE çözücüsü |

<!--en:f6561eeb-->
| EDM | $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$, $1/c_{\mathrm{out}}^2$ ağırlığı | önkoşullandırılmış temiz görüntü | $\rho = 7$ ızgarası üzerinde Heun |

<!--en:b9134297-->
NCSN :cite:`song2019generative` (:numref:`sec_mdl-score-based-generative-modeling`) veriyi hiçbir zaman ölçeklemez ($\alpha = 1$); bu, *varyansı patlatan* bakış açısıdır. EDM, `ode_sample` fonksiyonunun yaptığı gibi her yol üzerinde $\bar\sigma = \sigma/\alpha$ gürültü düzeyiyle $\bar{\mathbf{x}} = \mathbf{x}/\alpha$ koordinatlarında çalışır.

<!--en:6837bc90-->
EDM yönteminin yeni sütunu bu parametrelendirmedir: ağın ne ürettiği ve girdisiyle çıktısının nasıl ölçeklendiği. Bunu iki değerlendirme belirler. İlki ölçektir. $F$ ağı ağırlıklarını gürültü düzeyleri boyunca paylaşır; bu nedenle her düzeyde birim varyanslı girdiler görmeli ve birim varyanslı çıktılar üretmelidir. Sıfır ortalamalı ve $\sigma_{\mathrm{data}}$ standart sapmalı veri için gürültü giderici

<!--en:18a3f227-->
biçimindedir ve ağı $1/c_{\mathrm{out}}^2$ ağırlığıyla $\|D - \mathbf{x}_0\|^2$ üzerinde eğitir; bu da $F$ ağına birim varyanslı bir hedef verir (Alıştırma :exref:`ex_design-space-edm-preconditioning` katsayıları türetir). Düşük gürültüde gürültü giderici girdisini doğrudan geçirir ($c_{\mathrm{skip}} \to 1$, $c_{\mathrm{out}} \to 0$) ve $F$ yalnızca onu düzeltir; yüksek gürültüde ise çıktı, $F$ ağının veriye ölçeklenmiş tahminidir ($c_{\mathrm{skip}} \to 0$, $c_{\mathrm{out}} \to \sigma_{\mathrm{data}}$). Merkezlenmemiş verilerde türetme $\sigma_{\mathrm{data}}$ yerine karekök ortalama kare konularak aynen geçerli kalır; çünkü içindeki her varyans bu durumda sıfır etrafında ikinci momente dönüşür. Karras vd. doğal görüntüleri için $\sigma_{\mathrm{data}} = 0.5$ kullanır; biz aşağıda kendi verimiz üzerindeki değeri ölçüyoruz.

<!--en:57e688b3-->
Ölçek argümanı yalın bir gürültü öngörücüsünde neyin ters gittiğini de gösterir. Böyle bir ağ çıktısını sinyal katsayısına bölerek temiz görüntüye dönüştürür: $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$. VP yolu üzerinde $\alpha_1 \approx 0.007$ olduğundan saf gürültü yakınında bu bölme işlemi gürültü hatasını yaklaşık 150 kat büyütür. Orada girdiyi kopyalayarak neredeyse sağlanan gürültü kaybının, hatasını bölme işleminin gerektirdiği 150'de bir düzeyinin altına itmek için hiçbir nedeni yoktur. EDM hiçbir zaman küçük bir sayıya bölmez.

<!--en:7e510ca4-->
İkinci değerlendirme sonlu bir ağın neyi temsil edebileceğidir. Bir görüntü piksel sayısından çok daha düşük boyutlu bir kümenin yakınında yer alırken gürültü her boyutu doldurur. Ağın çok az sinyalden bütün bir görüntüyü üretmesi gereken yüksek gürültüde daha kolay çıktı temiz görüntüdür ve orada $c_{\mathrm{skip}} \to 0$ olurken $F$ ölçeklenmiş bir temiz görüntü öngörür; düşük gürültüde ise $F$, girdisine küçük bir düzeltme olarak gürültünün bir katını öngörür. :citet:`Li.He.2026` bu argümanı uç noktasına taşır: büyük piksel yamaları üzerindeki Transformer ağları gürültüyü veya hızı öngörmekte başarısız olurken temiz görüntüyü öngörmekte başarılı olur.

<!--en:95b3ab72-->
`EDM`, bir yolun koordinatlarında ($\alpha = 0$ noktasında bile sonlu kalan $n^2 = \sigma^2 + \alpha^2 \sigma_{\mathrm{data}}^2$ ile $c_{\mathrm{in}} \bar{\mathbf{x}} = \mathbf{x}/n$) bir $F(\mathbf{x}, t)$ ağını bu önkoşullandırmayla sarar ve temiz görüntüyü öngörür; `edm_loss` ise log-normal düzeyleri çeker ve ağırlığı uygular. Karras vd. ayrıca ağa gürültü düzeyini $\tfrac14 \log \bar\sigma$ olarak besler. Aşağıdaki karşılaştırmalar yalnızca çıktıyı değiştirsin diye bizim `EDM` sınıfımız bu bölümdeki diğer tüm modeller gibi yolun $t$ zamanını iletir.

<!--en:57930892-->
### Gürültü Düzeyleri ve Görüntü Ölçekleri

<!--en:ca5a8afc-->
Bir gürültü düzeyi bir görüntüden neyi siler? İki boyutlu dikgen bir Fourier dönüşümü altında $\sigma$ standart sapmalı beyaz gürültü her frekansta $\sigma^2$ gücüne sahipken görüntüler güçlerini düşük frekanslarda yoğunlaştırır; gürültü gücü görüntünün gücünü aştığında bir frekans gizlenir. Hücre, görüntü başına $r$ çevrim yarıçaplı halkalar üzerinden ortalaması alınan test görüntüsü gücünü üç gürültü düzeyine karşı çizer.

<!--en:c802195a-->
Görüntü gücü, görüntü başına bir çevrimden on dört çevrime kadar üç büyüklük mertebesi düşer. $\sigma = 0.1$ düzeyindeki gürültü her yerde bunun altında kalır; $\sigma = 0.3$ görüntü başına yaklaşık 9 çevrimden dışarıya doğru halkaları gizler, $\sigma = 1$ ise yaklaşık 4 çevrimden itibaren gizler. Gürültü eklemek böylece kesim frekansı $\sigma$ büyüdükçe düşen bir alçak geçiren filtredir ve örnekleme kabadan inceye doğru ilerler: yüksek gürültülü adımlar bir giysinin silüetini, son adımlar ise dokusunu belirler :cite:`Dieleman.2024`.

<!--en:6a735f81-->
Aynı bakış açısı bir çizelgenin neden çözünürlüğe bağlı olduğunu da açıklar. Aynı piksel başı gürültüyle $56 \times 56$ çözünürlükte her $2 \times 2$ bloğun ortalamasını almak $28 \times 28$ görüntüyü geri verirken dört gürültü değerinin ortalaması $\sigma^2/4$ varyansına düşer: kaba yapı için sinyal-gürültü oranı dört kat büyümüştür ve bir çözünürlükte ayarlanan çizelge daha yüksek bir çözünürlükte fazla kolay kalır. :citet:`Hoogeboom.Heek.Salimans.2023`, $\lambda_t$ değerini piksel sayıları oranının logaritması kadar aşağı kaydırır (Alıştırma :exref:`ex_design-space-resolution-schedule`, :numref:`fig_diffusion-schedules`).

<!--en:d362d8b2-->
![Log-SNR saatinde gürültü çizelgeleri: doğrusal $\beta$ çizelgeli VP, kosinüs ve doğrusal yollar ile kenar uzunluğunun dört katı için kaydırılmış kosinüs yolu ($\lambda_t - \log 16$) için $t$ zamanına karşı $\lambda_t$. VP yolu $\lambda \approx -10$ değerinde, diğerleri ise $-\infty$ noktasında sonlanır. Şerit, Fashion-MNIST üzerinde gürültünün görüntü başına 6 çevrimin üzerindeki görüntüyü gizlediği log-SNR aralığını işaretler.](../img/mdl-diffusion-schedules.svg)

<!--en:34ace9e9-->
Blok ortalaması aynı zamanda bir çizelgenin sonunun geride bıraktığı her türlü sinyali de büyütür. VP yolumuz $\lambda \approx -10$ noktasında biter; burada tüm 784 pikselin ortalaması okunamayacak kadar küçük olan en fazla $784\, e^{-10} \approx 0.04$ sinyal-gürültü oranına sahiptir. Stable Diffusion çizelgesi ise kanal başına $64 \times 64$ değerli gizil temsiller üzerinde yaklaşık $-5$ log-SNR düzeyinde duruyordu; orada bir kanalın ortalaması $4096\, e^{-5} \approx 28$ değerine ulaşır. Model sağ kalan bu parlaklığa güvenmeyi öğrendi ve örnekleyicisi sıfır ortalamalı gürültüden başladığı için çok parlak veya çok karanlık görüntüler üretemedi :cite:`Lin.Liu.Li.ea.2024`.

<!--en:54be2b45-->
### Tek Etkenli Karşılaştırmalar

<!--en:7bc87fae-->
Artık seçimleri görüntüler üzerinde her seferinde bir tanesini değiştirerek sınayabiliriz. Taban model :numref:`sec_diffusion-images` tarifidir, yani birörnek $t$ ile doğrusal yol üzerindeki hızdır; diğer her satır tek bir şeyi değiştirir:

<!--en:5021597c-->
| satır | taban modele göre neyin değiştiği |

<!--en:3f5d6a23-->
| `t logit-normal` | $m = 0$, $s = 1$ ile logit-normal zamanlar, :citet:`Esser.Kulal.Blattmann.ea.2024` seçimi |

<!--en:b7266e7d-->
| `t logit-normal, m = -0.5` | aynı dağılım, veriye daha yakın olan $t \approx 0.38$ merkezli |

<!--en:84eb6986-->
| `cosine path, v` | kosinüs yolu üzerinde $\mathbf{v}$, ağırlıklandırma tablosuna göre taban modelin amacı |

<!--en:4d3eb97f-->
| `t at EDM's levels` | EDM yönteminin log-normal gürültü düzeyleri, bir sonraki satır için kontrol |

<!--en:2f9bbdbc-->
| `EDM, clean image` | kendi düzeyleri ve ağırlığıyla EDM önkoşullandırılmış temiz görüntüsü |

<!--en:e48d361a-->
Her model, :numref:`sec_diffusion-images` bütçesinin üçte biri olan 5000 güncelleme boyunca iki tohumdan eğitilen koşulsuz 64 kanallı bir `d2l.UNet` ağıdır; karşılaştırması en zor okunan taban model, kontrol modeli ve EDM ise dört tohum alır. Modellerin tümü aynı 5000 gürültü görüntüsünden Heun yöntemiyle örneklenir ve 5000 test görüntüsüne karşı Fréchet uzaklığı (FD) ile puanlanır. Örnekleyici bir adillik sorusu doğurur. EDM makalesinin kendisi $\rho = 7$ ızgarası üzerinde örnekleme yapar, ancak birörnek zamanlarla eğitilen bir model için :numref:`sec_diffusion-samplers` bu bütçede söz konusu ızgarayı doğrusal ızgaradan daha iyi bulmamıştı. Yine de EDM düzeylerinde eğitilen bir modele uygun gelebilir ki kontrol satırı bunu denetlememize izin verir. Tek bir ızgaradaki karşılaştırma böylece bir tarifi kayırabileceğinden her model hem EDM ızgarası (49 değerlendirme) hem de doğrusal ızgara (48 değerlendirme) üzerinde örneklenir. Hücre önce EDM yönteminin $\sigma_{\mathrm{data}}$ parametresi için pikselleri ve :numref:`subsec_diffusion-fd-reference` tabanını, yani iki gerçek görüntü kümesi arasındaki FD değerini ölçer.

<!--en:ad2a398a-->
Fashion-MNIST çoğunlukla siyah arka plandan oluşur: piksellerin ortalaması $-0.43$ ve karekök ortalama karesi makaledeki $0.5$ değerinin oldukça üzerinde, $0.83$ düzeyindedir ve hücre bu ölçülen değeri `EDM` sınıfına iletir. 5000 gerçek görüntüden oluşan iki küme birbirine karşı $0.2$ değerinin biraz altında puan alır.

<!--en:558a9e89-->
`logit_normal_loss`, birörnek zamanlar yerine logit-normal zamanlar kullanan `regression_loss` fonksiyonudur. Doğrusal yol üzerinde $\bar\sigma = t/(1 - t)$ olduğundan $\log \bar\sigma = m + s n$ olur: $m = -1.2$ ve $s = 1.2$ ile hız modeli EDM yönteminin log-normal düzeylerinde eğitilir ve bu adı taşıyan satır EDM satırından yalnızca parametrelendirme ve ağırlık bakımından ayrılır. Aynı zamanda $m = -0.5$ satırına göre veriye daha da yakın, $t \approx 0.23$ noktasında merkezlenmiş bir logit-normal dağılımdır.

<!--en:000ebe4f-->
Döngü her tarifi eğitir, her modeli aynı gürültüden her iki ızgara üzerinde örnekler ve her satır ile ızgara için tohumlar üzerindeki ortalama FD değerini ve ardından parantez içinde her tohumun FD değerini yazdırır. Çalıştırmadan önce bir sonucu öngörebiliriz. Kosinüs yolu üzerindeki $\mathbf{v}$-kaybı taban modelin başka koordinatlardaki amacıdır; dolayısıyla daha kötü performans göstermemelidir.

<!--en:ec06881c-->
5000 güncellemede (:numref:`sec_diffusion-latent` içindeki gizil difüzyon için kullanacağımız 20 000 adımlık bütçenin dörtte biri), bu tablo iki örnekleme ızgarası üzerinde birden çok tohum boyunca eğitimin erken evresindeki örnek kalitesini ölçer:

<!--en:f77f3b0c-->
1. **Örnekleme ızgarası duyarlılığı:** Doğrusal yol üzerinde eğitilen her hız modeli (EDM gürültü düzeylerinde eğitilen kontrol modeli dahil), doğrusal ızgara üzerinde EDM ızgarasına kıyasla $0.3$–$1.3$ daha düşük FD puanı alırken önkoşullandırılmış EDM modeli ızgara seçimine duyarsızdır. EDM düzeylerinde eğitim yapmak tek başına onun ızgarasını daha iyi kılmaz.

<!--en:3b9a57ca-->
2. **Eğitim gürültü düzeyi dağılımı:** Logit-normal eğitim zamanlarını $m = 0$ ($t = 0.5$) noktasında merkezlemek, birörnek $t$ dağılımına kıyasla FD değerini EDM ızgarasında $1.1$–$1.3$ (doğrusal ızgarada $0.5$–$0.75$) kötüleştirir. Logit-normal merkezini veriye doğru kaydırmak ($m = -0.5$, $t \approx 0.38$) veya EDM düzeylerini kullanmak ($m = -1.2$, $t \approx 0.23$) bu kaybı ortadan kaldırır.

<!--en:d393d409-->
3. **Hedef ve önkoşullandırma:** Doğrusal ızgara üzerinde taban hız tarifi, kosinüs yolu üzerindeki $\mathbf{v}$-öngörüsü ve EDM, tohumlar boyunca birbiriyle örtüşen FD aralıklarına ulaşır.

<!--en:720c53b4-->
İlk tohumun EDM ızgarası üzerindeki örnekleri, tablodaki sırayla her tarife bir satır düşecek biçimde aynı on gürültü görüntüsünden üretilmiştir:

<!--en:3dfb4f58-->
Çoğu sütunda altı tarifin tümü aynı gürültüden yalnızca ayrıntıda farklılaşan aynı giysiyi çizer; yalnızca birkaç sütunda giysi tür değiştirir. Farklı ağırlıklandırmalardaki tek bir sonsal ortalamanın yapması gerektiği gibi tarifler gürültüden görüntüye neredeyse aynı gönderimi öğrenir.

<!--en:380c91a7-->
Düzey bazlı test kaybı merkezlenmiş logit-normal modelin açığını tam yerine oturtur. Hücre bu modeli ve taban modeli aynı 2000 test görüntüsü ve gürültü üzerinde tekil gürültü düzeylerinde değerlendirir.

<!--en:a380813f-->
Eğitim zamanlarının çoğunun düştüğü $t = \tfrac12$ noktasında logit-normal model taban modelden biraz daha iyidir (131 değerine karşı 127 kayıp); $t = 0.01$ noktasında ise çok daha kötüdür (420 ila 440 değerine karşı yaklaşık 670 ila 700). Birörnek zamanların yüzde üç çekiliş yaptığı $t = 0.03$ altında üç binde birden daha az eğitim zamanı çeker; oysa her örnekleyicinin son adımları ince ayrıntıyı sabitlemek için bu düzeyleri kullanır. Esser vd. bu merkezi çok daha büyük görüntülerin gizil temsilleri için seçmiştir; yukarıdaki ölçek argümanına göre $28 \times 28$ boyutlu bir görüntü yapısını daha az gürültüde belirler ve kaydırılmış satır eğitim düzeylerini oraya taşır.

<!--en:87a4e31b-->
### Tarif Seçimi

<!--en:00eb6a2c-->
Yeni bir model için analizimizden üç tasarım kuralı ortaya çıkar:

<!--en:4754eb46-->
1. **Saf gürültüye ulaşan bir yol üzerinde ($\alpha_1 = 0$) iyi koşullu bir hedef seçin:** Doğrusal yol üzerinde hız öngörüsü, kosinüs yolu üzerinde $\mathbf{v}$-öngörüsü ve EDM önkoşullandırması $[0, 1]$ aralığının her iki ucunda da iyi ölçeklenmiş kalırken; yalın gürültü öngörüsü yüksek gürültüde $\hat{\mathbf{x}}_0$ değerini yeniden oluştururken $\alpha_t \to 0$ katsayısına bölme yapar.

<!--en:60be8586-->
2. **Eğitim düzeylerini uzamsal yapının oluştuğu yere yerleştirin:** $28 \times 28$ görüntüler için birörnek $t$ veya düşük gürültüye doğru kaydırılmış bir logit-normal ($m < 0$), $t = 0.5$ merkezli bir logit-normal dağılımdan daha iyi sonuç verir; görüntü çözünürlüğü $r$ çarpanıyla arttıkça log-SNR değerini $\log r^2$ kadar aşağı kaydırın (:numref:`subsec_diffusion-design-space-scales`).

<!--en:c79081ca-->
3. **Kayıp ağırlıklandırmasını sınır için değil örnekler için seçin:** $w(\lambda) \equiv 1$ ağırlıklandırması olabilirlik sınırını eğitir ve çabasının çoğunu düşük gürültülü ince ayrıntılara harcar. Uygulamada iyi görüntü örnekleri veren ağırlıklandırmalar, $w(\lambda) = e^{-\lambda/2}$ (akış eşleştirme ve $\mathbf{v}$-öngörüsü) gibi yüksek log-SNR bölgesini iskonto edenlerdir :cite:`Kingma.Gao.2023`. Karışımımız üzerinde sınır ağırlıklandırması küçük ağa en iyi akış olabilirliğini bile vermemiştir.

<!--en:4b2b8d49-->
Bu bölümün varsayılanı olan doğrusal ızgara üzerinde integre edilen birörnek $t$ ile doğrusal yol üzerinde hız regresyonu, ek hiperparametrelere gerek kalmadan bu ölçütleri karşılar. :numref:`sec_diffusion-latent` içinde difüzyonu öğrenilmiş bir gizil uzaya taşıyarak yüksek frekanslı piksel ayrıntılarına ağ değerlendirmesi harcamaktan nasıl kaçınılacağını inceliyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:711539b9-->
İleri gürültü ekleme zincirini tersine çevirmek, negatif log-olabilirliği sürekli zaman limiti $\frac12 \int \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\, d\lambda$ olan ve adım başına log-SNR düşüşünün yarısı $\tfrac12(\lambda_{k-1} - \lambda_k)$ ile ağırlıklandırılmış gürültü öngörme hatalarının bir toplamından oluşan ELBO ile sınırlanan bir gizil değişken modeli tanımlar. Daha genel olarak her standart difüzyon ve akış eşleştirme amacı log-SNR koordinatlarında $\mathcal{L}_w = \frac12 \int w(\lambda)\, \mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\, d\lambda$ biçiminde yazılabilir; burada monoton azalan $w(\lambda)$ ağırlıklandırmaları gürültüyle çoğaltılmış veri üzerindeki olabilirlik sınırlarına karşılık gelir ve özellikle doğrusal yol üzerindeki akış eşleştirme ile kosinüs yolu üzerindeki $\mathbf{v}$-öngörüsü $w(\lambda) \propto e^{-\lambda/2}$ ağırlığını paylaşır. Üç modlu karışım üzerinde eğitilen bir ağ hem sürekli ELBO hem de olasılık akışı ODE'si değişken değiştirme formülü altında tam referans çözümün negatif log-olabilirliğiyle $0.005$ nat içinde eşleşirken; kısıtlı kapasite altında $w(\lambda) \equiv 1$ daha sıkı bir ELBO verir, buna karşılık ağırlıksız gürültü regresyonu daha iyi akış olabilirlikleri ve daha az sapan örnek üretir. Son olarak EDM önkoşullandırması ağ girdilerini, atlama bağlantılarını ve hedefleri gürültü düzeyleri boyunca birim varyansa ölçekler ve beyaz gürültü doğal görüntüler üzerinde alçak geçiren bir filtre gibi davrandığından görüntü çözünürlüğünü $r$ çarpanıyla artırmak log-SNR çizelgesini $2 \log r$ kadar aşağı kaydırmayı gerektirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:ea86337d-->
1. [code] **Sınırın ağırlıkları.** ● :eqref:`eq_diffusion-lt-eps` içindeki ağırlık $\omega_k$ olsun.
    1. VP zincirinin her $k = 2, \ldots, 1000$ adımında $\nu_k = \beta_k$ ve $\nu_k = \tilde\beta_k$ için $\omega_k$ değerini hesaplayın ve her ikisini logaritmik bir eksen üzerinde çizin. Her seçim için $\sum_k \omega_k$ toplamının ne kadarı $k \le 20$ adımlarında yer alır? Basit kayıp oraya hangi kesri koyar?
    1. Zincirin :eqref:`eq_diffusion-elbo-terms` sınırını karışım üzerinde tam gürültü öngörücüsü, $\nu_k = \tilde\beta_k$ ve metindeki 1. adım gürültü düzeyinde hesaplanan yeniden yapılandırma terimiyle değerlendirin. Bunu gerçek negatif log-olabilirlikle ve metindeki sürekli sınırla karşılaştırın. Metindeki iki adımlı örneğe dayanarak fazlalığın çoğuna hangi adımların katkıda bulunmasını beklersiniz ve neden?
    1. Zincir sınırının bir mini yığın tahmini $k$ adımını birörnek olarak çeker. :citet:`Nichol.Dhariwal.2021` bunun yerine $k$ adımını $L_{k-1}$ teriminin örnek bazlı değerinin karekök ortalama karesiyle orantılı $p_k$ olasılığıyla çeker ve çekilen terimi $p_k$ değerine böler. Bu işlem tahminin varyansını neden azaltır? Böyle bir örnekleyici karışım üzerinde en sık hangi adımları çeker?
   :exlabel:`ex_design-space-weights-of-the-bound`

<!--en:2c7944c6-->
1. **İma edilen ağırlıklandırma.** :eqref:`eq_diffusion-weighted-loss` ifadesini kullanın.
    1. Birörnek $t$ ile doğrusal yol üzerindeki hız kaybının $w(\lambda) \propto e^{-\lambda/2}$ ağırlığına sahip olduğunu ve $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$ kosinüs yolu üzerindeki $\mathbf{v}$-kaybının da aynı ağırlıklandırmaya sahip olduğunu gösterin.
    1. Birörnek $t$ ile kosinüs yolu üzerindeki gürültü kaybının $w(\lambda) \propto \operatorname{sech}(\lambda/2)$ ağırlığına sahip olduğunu gösterin ve doğrusal $\beta$ çizelgeli `vp` VP yolu üzerinde gürültü kaybı ile $\mathbf{v}$-kaybı için $w$ fonksiyonunu hesaplayın.
    1. Bu ağırlıklandırmalardan hangileri $\lambda$ değişkeninde monotondur? VP yolu üzerindeki gürültü kaybı aynı yol üzerindeki $\mathbf{v}$-kaybına kıyasla hangi gürültü düzeylerinin ağırlığını düşürür ve son adımında bunu hangi çarpanla yapar?
    1. Kod uygulaması: İlk şık uyarınca kosinüs yolu üzerindeki $\mathbf{v}$-kaybı ile doğrusal yol üzerindeki hız kaybı tek bir amaçtır; buna karşın metindeki karşılaştırma bunlarla iki farklı ağ eğitir. Her iki çıktıyı `make_pred` ile aynı $\lambda$ değerinde gürültü öngörülerine dönüştürdükten sonra karşılaştırmanın son hücresinin yaptığı gibi karşılaştırmadaki iki birinci tohum modelini tekil gürültü düzeylerinde değerlendirin. Hangi düzeylerde birbirlerinden ayrılırlar? İki yol ağa aynı noktayı farklı ölçeklerde besler: $t = 1/2$ anında her yolun girdisi hangi ölçeğe sahiptir ve bu fark gördüğünüz sonucu nasıl açıklayabilir?
   :exlabel:`ex_design-space-implied-weighting`

<!--en:4a91eff7-->
1. [code] **Çok boyutta olabilirlikler.** ● $d$ boyutta `pf_nll` içindeki tam ıraksama değerlendirme başına $d$ ileri kip türevi alır. Bunu adım başına tek bir Rademacher vektörü $\mathbf{r}$ kullanan ve tek bir türev alan :numref:`sec_mdl-neural-odes-cnf` içindeki $\mathbf{r}^\top (\partial \mathbf{u}/\partial \mathbf{x})\, \mathbf{r}$ Hutchinson iz tahminiyle değiştirin :cite:`Grathwohl.Chen.Bettencourt.ea.2018`.
    1. Elde edilen $\log p$ tahmininin yansız olduğunu gösterin. Tek bir yoklamanın varyansı :numref:`sec_mdl-neural-odes-cnf` kapsamındaki Alıştırma :exref:`ex_mdl-odes-solvers-hutchinson-variance` ilk şıkkında türetilmiştir; karışım üzerinde nokta başına tahminin standart sapmasını ölçün ve bunu eğitilmiş ağ ile tam alan arasındaki binde birkaç natlık farkla karşılaştırın. Bu farkı çözümlemek adım başına kaç yoklama veya kaç nokta gerektirir?
    1. Her piksele bir gri düzeyi genişliğinde, yani $2/255$ genişliğinde birörnek gürültü ekledikten sonra bu tahmini 100 test görüntüsü üzerinde karşılaştırmanın taban modeline (doğrusal yol üzerindeki hıza) uygulayın. Sonucu 8 bitlik görüntünün piksel başına bitlerini sayan boyut başına bit cinsinden, yani $\big(-\log p(\mathbf{x})/d + \log 127.5\big)/\log 2$ olarak raporlayın. 256 gri düzeyi üzerinde birörnek olan bir yoğunluk tam olarak 8 bit puan alır; çalışan bir model çok daha az, birkaç bit veya daha düşük puan alır ve 8 yakınında ya da üzerindeki bir değer genellikle eksik bir $\log 127.5$ terimi veya bir işaret hatası anlamına gelir. 15 000 güncelleme neyi değiştirirdi?
   :exlabel:`ex_design-space-hutchinson`

<!--en:063a1299-->
1. **Çözünürlük ve çizelge.** Piksel başına birim varyanslı veri için $\mathrm{SNR}_t = \alpha_t^2/\sigma_t^2$ yazın.
    1. Veriyi sabit bir $\kappa$ sayısıyla çarpmanın her $t$ anında $\mathbf{x}_t$ içindeki sinyal-gürültü varyans oranını $\kappa^2$ ile çarptığını gösterin.
    1. Her pikseli bir $r \times r$ blok içinde tekrarlayarak her görüntüyü $28 r \times 28 r$ piksele üst örnekleyin ve büyük görüntüye aynı çizelgeyle gürültü ekleyin. Gürültülü görüntünün bloklar üzerinden ortalamasını almanın özgün görüntüyü $r^2\, \mathrm{SNR}_t$ oranında verdiğini gösterin.
    1. $896 \times 896$ boyutlu bir görüntü olan $r = 32$ için `vp` üzerinde $r^2\, \mathrm{SNR}_1$ değerini hesaplayın ve $28 \times 28$ yolunun aynı orana sahip zamanını bulun. Bu sonuç, örnekleyicisi saf gürültüden başlayan ve bu çizelgeyle eğitilen bir $896 \times 896$ modeli için ne anlama gelir?
    1. Hangi $\lambda_t$ kaydırması ortalaması alınmış büyük görüntünün $28 \times 28$ modeliyle aynı oranlardan geçmesini sağlar? Bunu :citet:`Hoogeboom.Heek.Salimans.2023` kaydırmasıyla karşılaştırın.
    1. Kod uygulaması: Pikselleri tekrarlayarak Fashion-MNIST veri kümesini $56 \times 56$ boyutuna üst örnekleyin ve karşılaştırmanın taban tarifini bunun üzerinde her biri ikişer tohumdan olmak üzere bir kez doğrusal yol üzerinde, bir kez de $-\log 4$ kadar kaydırılmış $\lambda_t$ ile iki kez eğitin. Dördüncü şıkkın beklemenize yol açtığı gibi bu kaydırma tohum yayılımından daha fazla yardımcı oluyor mu?
   :exlabel:`ex_design-space-resolution-schedule`

<!--en:23666b3c-->
1. **İleri sonsal dağılım.** :eqref:`eq_diffusion-posterior` bağıntısını türetin.
    1. Şu ifadeyi

       $$q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) \propto q(\mathbf{x}_k \mid \mathbf{x}_{k-1})\, q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$$

       $\mathbf{x}_{k-1}$ değişkeninde iki Gauss dağılımının çarpımı olarak yazın, kesinliklerini toplayın ve ortalamalarını kesinlikle orantılı biçimde birleştirin.
    1. Eşitliğin yalnızca $\sigma_{k-1}^2 = 1$ olduğunda sağlandığını ve $\tilde\beta_k \le \beta_k$ eşitsizliğinin geçerli olduğunu gösterin. Zincirin neresinde $\tilde\beta_k$ değeri $\beta_k$ değerinden çok daha küçüktür?
    1. Metindeki iki adımlı örnekte verinin $\mathcal{N}(0, a^2)$ olduğunu varsayın. Sınırı minimize eden $\nu_2$ varyansının $\mathrm{Var}(x_1 \mid x_2)$ olduğunu ve :citet:`ho2020denoising` makalesindeki iki seçimle uyumlu biçimde $a \to 0$ iken $\tilde\beta_2$ değerine, $a = 1$ noktasında ise $\beta_2$ değerine eşit olduğunu gösterin.
   :exlabel:`ex_design-space-forward-posterior`

<!--en:fbc3f79d-->
1. **EDM önkoşullandırması.** ● Gürültüden bağımsız olarak $\mathbf{x}_0$ sıfır ortalamaya ve koordinat başına $\sigma_{\mathrm{data}}^2$ varyansına sahip olsun.
    1. $F$ ağının $c_{\mathrm{in}}(\mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon)$ girdisi birim varyansa sahip olacak biçimde $c_{\mathrm{in}}$ katsayısını seçin. $F$ ağının eğitim hedefini $(\mathbf{x}_0 - c_{\mathrm{skip}}\, \bar{\mathbf{x}})/c_{\mathrm{out}}$ olarak yazarak varyansını minimize edecek biçimde $c_{\mathrm{skip}}$ katsayısını, ardından bu varyansı bire eşitleyecek biçimde $c_{\mathrm{out}}$ katsayısını seçin. Sonucu :eqref:`eq_diffusion-edm-precond` ile karşılaştırın. Ortalaması sıfır olmayan veri için varyanslar yerine ikinci momentleri koyarak işlemi tekrarlayın ve $\sigma_{\mathrm{data}}$ büyüklüğünün karekök ortalama kareye dönüştüğünü gösterin.
    1. $\|D - \mathbf{x}_0\|^2 / c_{\mathrm{out}}^2$ kaybının $\|F - \textrm{target}\|^2$ olduğunu ve bir gürültü kaybı olarak yazıldığında gürültü hatasının $(e^{-\lambda} + \sigma_{\mathrm{data}}^2)/\sigma_{\mathrm{data}}^2$ katına eşit olduğunu gösterin.
    1. $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$ seçimiyle EDM ağırlıklandırmasının $w(\lambda) \propto \mathcal{N}(\lambda; 2.4, 2.4^2)\, (e^{-\lambda} + \sigma_{\mathrm{data}}^2)$ olduğunu gösterin. Tepe noktası nerededir? :citet:`Kingma.Gao.2023`, tepe noktasının altındaki tüm $\lambda$ değerleri için ağırlığı tepe değerinde sabit tutarak bunu monoton hale getirir. Metindeki teoreme göre bu değişiklik EDM amacını neye dönüştürür?
   :exlabel:`ex_design-space-edm-preconditioning`

<!--en:c9739d21-->
[Tartışmalar](https://d2l.discourse.group/t/36891)

<!--en:0d841739-->
Olabilirlik, ağırlıklandırma ve difüzyon tasarım uzayı<br>**varyasyonel sınır (ELBO) · w(λ) log-SNR ağırlıklandırmaları · olasılık akışı ODE olabilirliği · EDM önkoşullandırması · çözünürlük ölçeklemesi**

<!--en:4281c7c2-->
::: {.slide title="Gürültü Regresyonu Maksimum Olabilirlikle Nasıl İlişkilidir?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:a61dd408-->
- **1. Varyasyonel sınır (ELBO):** Sohl-Dickstein vd. (2015) ile Ho vd. (2020), ters zincirin negatif log-olabilirliği ağırlıklı gürültü öngörme hatalarıyla sınırlanan bir gizil değişken modeli olduğunu göstermiştir.

<!--en:c4e1be51-->
- **2. Olasılık akışı ODE olabilirliği:** Song vd. (2021), tam $\log p_{\boldsymbol\theta}(\mathbf{x}_0)$ log-yoğunluğu için belirlenimci ODE yörüngesi boyunca $-\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$ ifadesinin integralini almıştır.

<!--en:092fc48b-->
- **3. Log-SNR ağırlıklandırması $w(\lambda)$:** Kingma ve Gao (2023), her difüzyon ve akış amacının $\frac{1}{2}\int w(\lambda)\,\mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\,d\lambda$ integraline indirgendiğini kanıtlamıştır.

<!--en:c410087f-->
::: {.slide title="Bir Gizil Değişken Modeli Olarak Ters Zincir (ELBO)"}

<!--en:37bbea7c-->
[Negatif Log-Olabilirlik Üzerinde Varyasyonel Üst Sınır]{.kicker}

<!--en:309c4dd4-->
- **Tam Jensen boşluğu:** Sınır boşluğu $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$ değeridir ve ters zincir gerçek zamanda ters çevrilmiş sonsalla eşleştiğinde sıfırlanır.

<!--en:a95eaeed-->
- **Kip düşürme cezası:** $p(\mathbf{x}_0)$ üzerinden ortalaması alındığında $\mathbb{E}_p[L(\mathbf{x}_0)] \ge H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$ olur ve düşürülen her kip için ağır bir ceza keser.

<!--en:7e0bcafe-->
::: {.slide title="ELBO İfadesinin Adım Bazlı KL Iraksamalarına Teleskopik Ayrışımı"}

<!--en:f7e11043-->
[Önsel, Gürültü Giderme ve Yeniden Yapılandırma Terimleri]{.kicker}

<!--en:2fc0c7b3-->
- **Bayes teleskopik sadeleşmesi:** $q(\mathbf{x}_k \mid \mathbf{x}_{k-1}, \mathbf{x}_0)$ dağılımını Bayes kuralıyla yeniden yazmak $k = 2, \ldots, T$ boyunca ara marjinalleri birbirini götürecek biçimde sadeleştirir.

<!--en:2f71a1eb-->
- **Hesaplanabilir Gauss sonsalı:** Her iki uç noktaya $(\mathbf{x}_0, \mathbf{x}_k)$ koşullandırmak, $\tilde\beta_k = \beta_k\sigma_{k-1}^2/\sigma_k^2 < \beta_k$ varyanslı $q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) = \mathcal{N}(\tilde{\boldsymbol\mu}_k, \tilde\beta_k\mathbf{I})$ dağılımını tam bir Gauss yapar.

<!--en:1a7300f4-->
::: {.slide title="Çözümlü Örnek: N(0, 1) Verisi Üzerinde Tam İki Adımlı ELBO"}

<!--en:348c8689-->
[Her Terimin Elle Doğrulanması]{.kicker}

<!--en:83f3a18f-->
$1\text{D}$ standart normal $x_0 \sim \mathcal{N}(0, 1)$ verisini, $\beta_1 = \beta_2 = \frac{1}{2}$ ($\alpha_1^2 = \frac{1}{2}, \alpha_2^2 = \frac{1}{4}$) parametreli bir $T = 2$ zincirini, en iyi sonsal ortalama öngörücülerini ve $\nu_k = \beta_k$ ters varyansını ele alın:

<!--en:003b251a-->
- **İki adımda tamlık:** $\beta_k = 0.5$ gibi dev adımlarla bile toplam, $\mathcal{N}(0, 1)$ dağılımının tam diferansiyel entropisi olan $\frac{1}{2}\log(2\pi e) \approx 1.419$ nata eşit çıkar.

<!--en:1442141e-->
- **Burada $\nu_2 = \beta_2 = \frac{1}{2}$ seçimi neden $\nu_2 = \tilde\beta_2 = \frac{1}{3}$ seçimini geçer:** İleri sonsal $q(x_1 \mid x_2, x_0)$ dağılımı $x_0$ değerini bilir (bu yüzden koşullu varyansı $\tilde\beta_2 = \frac{1}{3}$ olur), oysa $p_{\boldsymbol\theta}(x_1 \mid x_2)$ ters adımı $x_0$ değerini *bilmez*; $\nu_2 = \tilde\beta_2$ seçmek gerçek ters varyansı düşük tahmin eder ve sınırı $1.466$ nata şişirir.

<!--en:58db2a50-->
::: {.slide title="Gauss KL Iraksamasından Log-SNR Ağırlıklı Regresyona"}

<!--en:30ed93cd-->
[Sürekli Zamanlı ELBO İntegralinin Türetilmesi]{.kicker}

<!--en:16fe3620-->
- **ELBO ağırlığı log-SNR düşüşünün yarısıdır:** $\nu_k = \tilde\beta_k$ için her adımın Gauss KL ağırlığı $\frac{1}{2}(e^{\lambda_{k-1} - \lambda_k} - 1) \approx \frac{1}{2}(\lambda_{k-1} - \lambda_k)$ biçimine sadeleşir.

<!--en:aceb3a82-->
- **Sürekli zaman limiti ($T \to \infty$, Kingma vd., 2021):** $\Delta\lambda_k$ üzerindeki Riemann toplamı, düz $w(\lambda) \equiv 1$ ağırlıklandırmalı ve çizelgeden bağımsız bir integrale yakınsar.

<!--en:141494df-->
::: {.slide title="VP Zinciri Boyunca Ayrık ELBO Ağırlıklarının İncelenmesi"}

<!--en:40785f49-->
[DDPM Neden Varyasyonel Ağırlıkları Bıraktı?]{.kicker}

<!--en:f730876f-->
$T = 1{,}000$ adımlı VP zincirimiz üzerinde $\nu_k = \beta_k$ ve $\nu_k = \tilde\beta_k$ için ayrık $\omega_k$ ELBO ağırlıklarını $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$ ile birlikte değerlendirmek $k \to 0$ ucuna doğru aşırı bir çarpıklık ortaya koyar:

<!--en:03fe670d-->
- **Temiz veri yakınında ($k \le 10$) devasa ağırlık sıçraması:** $\sigma_k^2$ sıfıra yakın başladığından log-SNR $k \ge 100$ için yaklaşık $0.01$–$0.02$ düşerken $k = 2$ adımında $\approx 0.78$ ve $k = 10$ adımında $\approx 0.16$ düşer.

<!--en:a030dcb4-->
- **$L_{\textrm{simple}}$ neden tüm ağırlıkları $1$ yapar:** Gerçek ELBO, ağırlığının yaklaşık beşte birini 1000 adımın ilk 20 adımına ($k \le 20$), yani birörnek ağırlıklandırmanın verdiği payın yaklaşık on katına koyar ve bu adımlar algılanamayan düşük gürültülü piksel bozulmalarıdır; birörnek adım ağırlıklandırması kapasiteyi küresel görüntü yapısının oluştuğu orta gürültü düzeylerine odaklar.

<!--en:6a08f491-->
::: {.slide title="Tam Akış Olabilirliği ve Sürekli ELBO"}

<!--en:4dcc0c27-->
[Öğrenilen Yoğunluğun 2.47 Natlık Gerçek Değerle Ölçülmesi]{.kicker}

<!--en:11f9d680-->
$d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ olasılık akışı ODE'sinin herhangi bir yörüngesi boyunca log-yoğunluk, $d\log p_t(\mathbf{x}_t)/dt = -\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$ anlık değişken değiştirme formülüyle evrilir:

<!--en:c6e4ee17-->
**Maksimum olabilirliğin $0.005$ nat yakınında:** 100 adımlı RK4 ile `pf_nll` integralini almak ve katmanlı sürekli ELBO `bound` tahminini hesaplamak, eğitilmiş MLP ağımızın tam analitik karışım alanıyla **$0.002$–$0.005$ nat** içinde eşleştiğini doğrular.

<!--en:7bfce0e4-->
::: {.slide title="Kapasite Darboğazı: ELBO Ağırlıklandırması ve Basit Kayıp"}

<!--en:5809455f-->
[Kayıp Ağırlıklandırması Ne Zaman Önemlidir?]{.kicker}

<!--en:7c226828-->
Bol kapasiteyle (`width = 256`) herhangi bir pozitif ağırlıklandırma tam referans çözüme ulaşır. Kapasite kısıtlandığında (`width = 32`) yaklaşıklama hatasının nereye gideceğine ağırlıklandırma karar verir:

<!--en:eeed3623-->
- **`width = 32` düzeyinde her ağırlıklandırma kendi amacında kazanır:** Birörnek $\lambda$ (`bound`), eğitim çekilişlerinin $>35\%$ kadarını $\lambda > 2$ bölgesine (neredeyse temiz veri bölgesine) yerleştirdiği için $0.01$–$0.02$ nat daha düşük bir ELBO elde eder.

<!--en:f59480e4-->
- **Basit kayıp akış olabilirliğinde ve örneklerde kazanır:** Birörnek $t$ (`simple`), çekilişlerin $90\%$ kadarını gürültülü taşıma rejimine ($\lambda < 2$) yerleştirerek daha iyi tam ODE olabilirlikleri (`flow - exact`) ve daha az sapan örnek ($2.2\%$ yerine $1.6\%$) üretir.

<!--en:5a8d2c84-->
::: {.slide title="Tüm Amaçların w(λ) Log-SNR Ağırlıklandırmasıyla Birleştirilmesi"}

<!--en:1ce34103-->
[Kanonik İntegral Biçimi (Kingma ve Gao, 2023)]{.kicker}

<!--en:8b74b111-->
- **Sürekli ELBO ($w(\lambda) = 1$):** Tüm ölçekler boyunca düzdür; temiz veri üzerindeki olabilirlik sınırını eğitir.

<!--en:153bde80-->
- **Akış eşleştirme ve kosinüs $\mathbf{v}$-öngörüsü ($w(\lambda) = e^{-\lambda/2}$):** Monoton azalandır; gürültüyle çoğaltılmış veri üzerinde bir ELBO değerine eşittir.

<!--en:e22abeaf-->
- **DDPM basit kaybı, doğrusal gürültü ve EDM:** Algısal orta-SNR yapısına odaklanan çan biçimli tümseklerdir; olabilirlik sınırı değildirler.

<!--en:cbff5474-->
::: {.slide title="Akış Eşleştirme ve v-Öngörüsü Özdeşliğinin Doğrulanması"}

<!--en:ab304e64-->
[w(λ) İçin Otomatik Türev Denetimi]{.kicker}

<!--en:7aeff404-->
İleri mod otomatik türevle sayısal olarak $w(\lambda) = 2\,c(t)\,|dt/d\lambda|$ hesaplamak, doğrusal yol hız regresyonu ile kosinüs yolu $\mathbf{v}$-öngörüsünün bire bir aynı $e^{-\lambda/2}$ ağırlıklandırmasını paylaştığını doğrular:

<!--en:53294845-->
::: {.slide title="Monoton Ağırlıklandırmalar Neden Olabilirlik Sınırlarıdır?"}

<!--en:207e7df2-->
[Gürültüyle Çoğaltılmış Veri Yorumu ve Zaman Örneklemesi]{.kicker}

<!--en:676be692-->
- **Basamak fonksiyonu tabanı:** $w_\mu(\lambda) = \mathbf{1}\{\lambda \le \mu\}$ basamak ağırlıklandırması, önceden $\mu$ log-SNR düzeyine kadar bozulmuş veri için tam sürekli ELBO değeridir.

<!--en:848fb639-->
- **Monoton azalan $w(\lambda)$ = sınırların karışımı (Kingma ve Gao, 2023):** $w'(\lambda) \le 0$ koşulunu sağlayan her fonksiyon $\int w_\mu(\lambda)\,(-w'(\mu))\,d\mu$ biçiminde, yani gürültüyle çoğaltılmış veri üzerindeki ELBO sınırlarının bir ortalaması olarak ayrışır.

<!--en:5db3897b-->
- **Bir çarpan olarak $p(t)$ zaman örneklemesi:** $\operatorname{logit}(t) \sim \mathcal{N}(m, s^2)$ çekmek, $w(\lambda)$ ağırlığını $\lambda = -2m$ merkezli bir $\lambda$ çan eğrisiyle çarpar (doğrusal yol üzerinde $\lambda = -2\operatorname{logit} t$).

<!--en:363d7217-->
::: {.slide title="EDM Tasarım Uzayı ve Ağ Önkoşullandırması"}

<!--en:f0925f8f-->
[Birim Varyanslı Girdiler, Atlama Bağlantıları ve Hedefler]{.kicker}

<!--en:33213342-->
- **Tam birim varyanslı normalleştirme (Karras vd., 2022):** $n = \sqrt{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}$ ile $c_{\mathrm{in}} = 1/n$, $c_{\mathrm{skip}} = \sigma_{\mathrm{data}}^2/n^2$ ve $c_{\mathrm{out}} = \bar\sigma\sigma_{\mathrm{data}}/n$ seçmek, $\bar\sigma \in [0.002, 80]$ boyunca hem ağ girdilerini hem de eğitim hedeflerini birim varyansa normalleştirir.

<!--en:b8dce2d1-->
- **Uyarlanabilir hedef aradeğerlemesi:** $F_{\boldsymbol\theta}$ ağını yüksek gürültüde temiz $\mathbf{x}_0/\sigma_{\mathrm{data}}$ verisini öngörmekten düşük gürültüde $-\boldsymbol\epsilon$ öngörmeye düzgün biçimde geçirir.

<!--en:854aede5-->
::: {.slide title="EDM Önkoşullandırmasının ve Log-Normal Kaybın Gerçekleştirimi"}

<!--en:2b9c6183-->
[Herhangi Bir Yolu Birim Varyanslı Koordinatlarla Sarma]{.kicker}

<!--en:457d9dc1-->
$\mathbf{x} = \alpha\mathbf{x}_0 + \sigma\boldsymbol\epsilon$ yol koordinatlarında normalleştirici payda olan $n = \sqrt{\sigma^2 + (\alpha\sigma_{\mathrm{data}})^2}$, $\alpha_1 = 0$ olduğunda bile kesin pozitif kalır:

<!--en:4914589b-->
::: {.slide title="EDM Önkoşullandırmasının ve Log-Normal Kaybın Gerçekleştirimi (Devamı)"}

<!--en:2b9c6183-2-->
[Herhangi Bir Yolu Birim Varyanslı Koordinatlarla Sarma]{.kicker}

<!--en:c0bc0f44-->
`edm_loss`, log-normal $\bar\sigma$ gürültü düzeylerini çeker ve her karesel hatayı $1/c_{\mathrm{out}}^2$ ile ağırlıklandırır:

<!--en:10fe255f-->
::: {.slide title="Beyaz Gürültü Neden Uzamsal Alçak Geçiren Filtre Gibi Davranır?" layout="tight"}

<!--en:3d6f8902-->
[Doğal Görüntülerin Fourier Güç Tayfı]{.kicker}

<!--en:b01a6590-->
İki boyutlu dikgen bir Fourier dönüşümü (`fft2`) altında eşyönlü $\sigma\boldsymbol\epsilon$ Gauss gürültüsü tüm $k$ uzamsal frekansları boyunca düz $\sigma^2$ beklenen gücüne sahipken doğal görüntüler ve giysi görüntüleri dik bir kuvvet yasası düşüşü izler:

<!--en:c71aef0c-->
- **Üç büyüklük mertebesi tayfsal düşüş:** Fashion-MNIST üzerinde görüntü başına $k = 1$ çevrimden $14$ çevrime kadar sinyal gücü $1{,}000\times$ düşer.

<!--en:fb35c2a7-->
- **Frekansa bağlı SNR kesimi:**
  * $\sigma = 1.0$ düzeyinde gürültü görüntü başına $k \ge 4$ çevrimlik tüm frekansları gömer (yalnızca kaba küresel silüeti bırakır).
  * $\sigma = 0.3$ düzeyinde görüntü başına $k \ge 9$ çevrimlik frekanslar gizlenir.
  * $\sigma = 0.1$ düzeyinde sinyal tüm $14$ frekans halkası boyunca baskındır.

<!--en:3cfe02bc-->
::: {.slide title="Çözünürlük Ölçeklemesi ve Çizelge Uç Nokta Sızıntısı"}

<!--en:ed51feab-->
[Yüksek Çözünürlüklerde Log-SNR Değerini 2 log r Kadar Kaydırma]{.kicker}

<!--en:a53030b6-->
Komşu pikseller güçlü biçimde ilişkili olduğundan görüntü çözünürlüğünü $H \times W$ değerinden $(rH) \times (rW)$ değerine çıkarmak kaba uzamsal yapının etkin sinyal-gürültü oranını kökten değiştirir:

<!--en:d9fba5dd-->
- **Blok ortalamasıyla SNR artışı ($r^2\times$):** Bir $r \times r$ piksel bloğunun ortalamasını almak kaba sinyali korurken bağımsız piksel başı gürültü varyansını $r^2$ değerine böler ve kaba log-SNR değerini $+2\log r$ kadar yukarı kaydırır.

<!--en:ef44c4c5-->
- **Çözünürlük çizelgesi kaydırması (Hoogeboom vd., 2023):** Kaba yapının aynı $t$ anında oluşmasını sürdürmek için çizelgeyi $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$ kadar aşağı kaydırın (örneğin $4\times$ kenar uzunluğu için $-\log 16 \approx -2.77$).

<!--en:8f952d7a-->
- **Uç nokta parlaklık sızıntısı (Lin vd., 2024):** $64 \times 64$ ızgara üzerinde bir çizelgeyi $\lambda_1 = -5$ değerinde durdurmak kanal ortalamasında $\mathrm{SNR} = 4096\,e^{-5} \approx 28$ bırakır ve sıfır ortalamalı gürültü başlangıçlarının çok karanlık veya çok parlak görüntüler üretmesini engeller.

<!--en:9f4ddae2-->
::: {.slide title="Fashion-MNIST Üzerinde Kontrollü Tek Etkenli Ablasyon"}

<!--en:f0fca970-->
[Zaman Dağılımlarının, Hedeflerin ve Izgaraların Sınanması]{.kicker}

<!--en:cf2c37dc-->
Taban tarifimizden (doğrusal yol hızı, $t \sim U(0, 1)$, 64 kanallı U-Net, $5{,}000$ güncelleme) başlayarak 2–4 eğitim tohumu boyunca satır başına bir tasarım ekseni değiştirilir ve hem EDM ($\rho = 7$) hem de doğrusal ızgaralar üzerinde 5000 örneklik Heun FD puanı değerlendirilir:

<!--en:380353a1-->
::: {.slide title="Logit-Normal Düşük Gürültü Açlığının Tanısı"}

<!--en:eff9785e-->
[Merkezlenmiş Logit-Normal Zamanlar 28×28 Giysilere Neden Zarar Verir?]{.kicker}

<!--en:63d18fa7-->
Logit-normal eğitim zamanlarını $m = 0$ ($t = 0.5$) noktasında merkezlemek FD değerini neden $+0.5$ ila $+1.3$ kötüleştirirken merkezi $m = -0.5$ ($t \approx 0.38$) veya EDM yönteminin $m = -1.2$ ($t \approx 0.23$) değerine kaydırmak en yüksek kaliteyi geri kazandırdı?

<!--en:72f1b51a-->
- **İnce ayrıntı rejiminin ($t \le 0.03$) aç bırakılması:** Standart bir logit-normal ($m = 0, s = 1$), eğitim çekilişlerinin $< 1/3000$ kadarını $t = 0.03$ altına yerleştirir (birörnek $t$ için bu oran $3\%$ düzeyindedir) ve $t = 0.01$ noktasındaki test hız kaybını **$430$ değerinden $690$ değerine** şişirir.

<!--en:9bc31ffb-->
- **Çözünürlük bağımlılığı:** Büyük $512^2$ gizil modeller yüksek çözünürlük kaba SNR değerini yükselttiği için $m = 0$ merkezine ihtiyaç duyar; küçük $28 \times 28$ görüntüler ise yapıyı daha düşük gürültüde ($m < 0$) oluşturur.

<!--en:2d7a029d-->
::: {.slide title="Difüzyon Tarifi Seçimi: Üç Tasarım Kuralı"}

<!--en:3feb0d15-->
[Ampirik ve Kuramsal Bulgularımızın Bireşimi]{.kicker}

<!--en:f0b78cbc-->
Yeni bir alanda veya çözünürlükte bir difüzyon ya da akış eşleştirme tarifi yapılandırırken tasarım uzayını üç kural yönetir:

<!--en:4a5788e4-->
1. **Saf gürültüye ulaşan bir yol üzerinde ($\alpha_1 = 0$) iyi koşullu bir hedef seçin:** Doğrusal yol üzerinde hız öngörüsü, kosinüs yolu üzerinde $\mathbf{v}$-öngörüsü ve EDM önkoşullandırması $[0, 1]$ uç noktalarının her ikisinde de iyi ölçeklenmiş kalarak hem $\alpha_1 \to 0$ bölme patlamasından hem de parlaklık sızıntısından ($\lambda_1 > -\infty$) kaçınır.

<!--en:eec46856-->
2. **Eğitim gürültü düzeylerini uzamsal yapının oluştuğu yere yerleştirin:** Küçük $28 \times 28$ görüntüler birörnek $t$ veya düşük gürültüye doğru kaydırılmış bir logit-normal ($m < 0$) gerektirir; kenar çözünürlüğü $r$ katına çıktıkça log-SNR çizelgesini $2\log r$ kadar aşağı kaydırın.

<!--en:53295774-->
3. **$w(\lambda)$ kayıp ağırlıklandırmasını sınır için değil örnekler için seçin:** Düz $w(\lambda) \equiv 1$ (`bound`) olabilirlik sınırını eğitir; uygulamada iyi örnekler verenler ise $w(\lambda) = e^{-\lambda/2}$ (akış eşleştirme veya $\mathbf{v}$-öngörüsü) gibi yüksek log-SNR bölgesini iskonto eden ağırlıklandırmalardır (Kingma ve Gao, 2023). Karışım üzerinde sınır ağırlıklandırması küçük ağa en iyi akış olabilirliğini bile vermemiştir.

<!--en:6cb6e02d-->
::: {.slide title="Kavram Kontrolü: ELBO Ayrışımı, Ağırlıklandırmalar ve Çözünürlük"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:d4ef7bc2-->
Difüzyon olabilirlik sınırı ve tasarım uzayı üzerindeki hakimiyetinizi sınayın:

<!--en:235bd789-->
1. **Sürekli uzayda $L_0$ neden negatif olabilir:** İndirgenemez gürültü hatasının $\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 \approx 2$ olduğu $e^{-\lambda_{\max}} = \sigma_{\min}^2/\alpha_{\min}^2 = 10^{-4}$ minimum gürültü oranındaki iki boyutlu veri ($d = 2$) için $L_0 = \frac{d}{2}\log(2\pi e^{-\lambda_{\max}}) + \frac{1}{2}\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2$ yeniden yapılandırma terimi nedir?

<!--en:dae5616d-->
2. **Geçerli olabilirlik sınırlarını belirleme:** $t \sim U(0, 1)$ ile doğrusal yol üzerinde gürültü kaybı $w(\lambda) \propto \operatorname{sech}^2(\lambda/4)$ ağırlığına sahipken hız kaybı $w(\lambda) \propto e^{-\lambda/2}$ ağırlığına sahiptir. Hangisi gürültüyle çoğaltılmış veri üzerinde geçerli bir olabilirlik sınırıdır ve neden?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:f58a381b-->
1. $L_0 = \log(2\pi \times 10^{-4}) + \frac{1}{2}(2) \approx -7.37 + 1.00 = \mathbf{-6.37\text{ nats}}$ (diferansiyel bir log-yoğunluk terimi). Ölçülen log-SNR integraline ($\approx +8.75$ nat; hücrenin gerçek $e^{-\lambda_{\max}} \approx 1.1 \times 10^{-4}$ değerinde uç terimler $\approx -6.3$ nattır) eklendiğinde toplam sınır $\approx \mathbf{+2.47\text{ nats}}$ olur.

<!--en:cf754d6a-->
2. **Hız kaybı ($w(\lambda) \propto e^{-\lambda/2}$):** $e^{-\lambda/2}$ fonksiyonu $\lambda$ değişkeninde **monoton azalan** olduğundan gürültüyle çoğaltılmış veri üzerindeki basamak fonksiyonlu ELBO sınırlarının pozitif bir karışımıdır; $\operatorname{sech}^2(\lambda/4)$ ise $\lambda = 0$ noktasında tepe yapar.

<!--en:bddada72-->
::: {.slide title="Kavram Kontrolü: ELBO Ayrışımı, Ağırlıklandırmalar ve Çözünürlük (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:052be68a-->
3. **Çözünürlükler arasında çizelge kaydırma:** Bir $\lambda_t$ log-SNR çizelgesi $28 \times 28$ görüntüler için ayarlanmışsa, $56 \times 56$ görüntüler ve $112 \times 112$ görüntüler için $\lambda_t$ kaç log-SNR birimi kaydırılmalıdır?

<!--en:23db34b8-->
**Yanıt:**

<!--en:d4c14d15-->
3. $\log(r^2) = 2\log r$ kadar aşağı kaydırın: $56 \times 56$ ($r = 2$) için **$-\log 4 \approx -1.39$** kadar; $112 \times 112$ ($r = 4$) için **$-\log 16 \approx -2.77$** kadar kaydırın.

<!--en:47e475e6-->
::: {.slide title="Özet: Olabilirlik, Ağırlıklandırma ve Tasarım Uzayı"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:62f50a9a-->
| Tasarım ekseni | Matematiksel formülasyon | Temel kuramsal / ampirik sonuç | Uygulamalı tasarım kuralı |

<!--en:b8b5e132-->
| **Ayrık ve sürekli ELBO** | $\frac{1}{2}\int_{\lambda_{\min}}^{\lambda_{\max}} \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\,d\lambda + L_T + L_0$ | Adım başı ağırlık $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$; $w(\lambda) \equiv 1$ | İki boyutlu karışımda tam NLL değerinin $0.005$ nat yakınında sıkıdır |

<!--en:2d53b279-->
| **Olasılık akışı ODE NLL** | $\log p_1(\mathbf{x}_1) + \int_{t_{\min}}^1 \nabla \cdot \mathbf{u}_t(\mathbf{x}_t)\,dt$ | Jacobi izi ($\text{RK4}$) üzerinden tam log-yoğunluk | Yüksek $d$ boyutunda $\mathbf{r}^\top(\nabla\mathbf{u}_t)\mathbf{r}$ Hutchinson iz tahmin edicisini kullanın |

<!--en:51878abe-->
| **Kanonik $w(\lambda)$ ağırlıklandırması** | $w(\lambda) = 2\,c(t)\,p(t)\,|dt/d\lambda|$ | Akış eşleştirme ve kosinüs $\mathbf{v}$ aynı $w(\lambda) \propto e^{-\lambda/2}$ ağırlığını paylaşır | Monoton azalan $w(\lambda)$ algısal örnek FD kalitesini destekler |

<!--en:77c44d3d-->
| **EDM önkoşullandırması** | $c_{\mathrm{skip}}\bar{\mathbf{x}} + c_{\mathrm{out}}F_{\boldsymbol\theta}(c_{\mathrm{in}}\bar{\mathbf{x}}; \bar\sigma)$ | $\bar\sigma$ boyunca girdi ve hedef varyansını $1$ değerine normalleştirir | Veri kümesi karekök ortalama karesi olan $\sigma_{\mathrm{data}}$ değerini ölçün (Fashion-MNIST üzerinde $0.83$) |

<!--en:4771741c-->
| **Çözünürlük çizelgesi kaydırması** | $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$ | $r \times r$ ortaklama kaba SNR değerini $r^2$ kat artırır | Çözünürlük büyüdükçe eğitim gürültü düzeylerini yukarı kaydırın |
