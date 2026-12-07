<!--en:a8bb76ca-->
# Gürültü Giderme ve Skor

<!--en:75d7c82e-->
Karesel hatayla eğitilen bir ağ, girdisi verildiğinde hedefinin koşullu beklentisini öğrenir (:numref:`sec_gan_beyond`). Temiz bir $\mathbf{x}_0 \sim p$ veri noktasını eşyönlü $\sigma \boldsymbol\epsilon$ Gauss gürültüsüyle bozarak $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$ oluşturduğumuzda, en küçük kareler anlamında en iyi gürültü giderici bu nedenle $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ sonsal ortalamasıdır. *Tweedie formülü* uyarınca :cite:`Robbins.1956,Miyasawa.1961,Efron.2011`, bu sonsal ortalama doğrudan gürültülü verinin log-yoğunluğunun gradyanı olan ve *skor* fonksiyonu olarak bilinen $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$ ile belirlenir. Üstelik :citet:`Vincent.2011`, bir ağı Gauss bozulma çekirdeğinin skoru üzerine regresyona sokmanın, altta yatan $p$ veri yoğunluğuna erişim gerektirmeden $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$ fonksiyonuna uyum sağladığını gösterdi.

<!--en:15fee751-->
Yoğunluğun kendisi yerine skoru öğrenmek, enerji tabanlı modellerin gerektirdiği hesaplanması güç normalleştirme sabitini devre dışı bırakırken Langevin dinamiği gibi gradyan tabanlı MCMC yöntemleriyle örnek üretmek için gereken vektör alanını yine de sağlar. Bu bölümde önce her gürültü düzeyinde yoğunluğun, skorun ve sonsal ortalamanın tam olarak bilindiği iki boyutlu bir Gauss karışımını tanıtıyoruz. Bu kıyaslama problemini Tweedie formülünü doğrulamak, tek bir $\sigma$ gürültü düzeyinde eğitilen bir skor modelinin yerel mod yapısını ve küresel mod ağırlıklarını neden aynı anda çözemediğini incelemek ve son olarak tek düzeyli gürültü gidermeyi Fashion-MNIST görüntülerine uygulamak için kullanıyoruz.

<!--en:5a419206-->
## Ortak Örnek

<!--en:d04fb858-->
Öğrenilen her alanın ve örnekleyicinin gerçek değerlerle denetlenebilmesi için bu bölümdeki her büyüklüğün her gürültü düzeyinde tam olarak hesaplanabildiği tek bir dağılım istiyoruz. Düzlemdeki bir Gauss karışımı bu işi görür. Bizim karışımımız ortalamaları $(-2.5, -1.5)$, $(2.5, -1.5)$ ve $(0, 2.5)$, karışım ağırlıkları $\pi_k = 0.5, 0.3, 0.2$ ve koordinat başına ortak standart sapması $s = 0.5$ olan üç bileşene sahiptir. Modlar genişliklerine kıyasla birbirinden uzaktır; bu yüzden yoğunluğun aralarında derin vadiler vardır ve eşit olmayan ağırlıklar bir örnekleyiciye hata yapabileceği bir sınama sunar.

<!--en:372928da-->
Bir $p$ yoğunluğunun *skoru*, logaritmasının gradyanı olan $\nabla \log p(\mathbf{x})$ ifadesidir; bu, yoğunluğun en hızlı büyüdüğü yönü gösteren bir vektör alanıdır. $p(\mathbf{x}) = \sum_k \pi_k\, \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I})$ karışımı için bu ifade şöyle yazılır:

<!--en:f139bcdd-->
Her bileşen noktayı kendi ortalamasına doğru çeker ve bu çekimler, $\mathbf{x}$ noktasının $k$ bileşeninden çekilmiş olmasına ilişkin sonsal olasılıklar olan $r_k(\mathbf{x})$ *sorumlulukları* ile ağırlıklı olarak ortalanır (:numref:`fig_diffusion-score-field`). $\pi_k$ ağırlıkları ifadeye yalnızca sorumluluklar aracılığıyla girer. Bir modun yakınında ağırlıklar ne olursa olsun sorumluluklardan biri bire yakındır; dolayısıyla ağırlıklar skoru yalnızca çok az noktanın bulunduğu vadilerde değiştirir. Bu gözlem zararsız görünür ama bir skor modelinin ne öğrenebileceğini belirleyecektir.

<!--en:5cf19119-->
![Skor, log-yoğunluğun gradyanıdır. Sol: üstte tek boyutta iki modlu bir yoğunluk ve altta her iki modda ve aralarındaki vadide sıfır olan skoru. Sağ: gölgeli eşyükselti eğrileriyle yoğunluğu ve modlara doğru yönelen oklarla skor alanı gösterilen ortak örnek (ok uzunlukları kırpılmıştır).](../img/mdl-diffusion-score-field.svg)

<!--en:2642f573-->
Gürültü, bir Gauss karışımını yine bir Gauss karışımı olarak tutar. Bir çekilişe $\sigma$ standart sapmalı Gauss gürültüsü eklemek her bileşenin varyansına $\sigma^2$ ekler; böylece $s^2$ değeri $s^2 + \sigma^2$ olur ve yoğunluk, skor ile sonsal ortalama her gürültü düzeyinde kapalı biçime sahip olur. Aşağıdaki sınıf bu üçünü de hesaplar; temiz nokta üzerindeki bir ölçek olan `alpha` argümanı bir sonraki bölüme kadar bir değerinde kalır.

<!--en:deb00be0-->
Bölüm boyunca bu karışım üzerindeki örnekleyiciler aynı ölçütlerle değerlendirilir: ürettikleri noktaların gerçek yoğunluk altındaki ortalama negatif log-olabilirliği ve `summary` fonksiyonundan gelen üç sayı. *Mod ağırlıkları* her noktayı en yakın ortalamasında sayar. *Sapanlar*, her ortalamadan $3s = 1.5$ mesafeden daha uzakta kalan noktaların kesridir. *Yayılım*, kalan noktaların en yakın ortalamalarına olan ortalama karesel uzaklığıdır; sapanları dışarıda bıraktığı için hiçbir zaman $(3s)^2 = 2.25$ değerini aşamaz ve aşırı geniş bir örnekleyici kendisini başlıca sapanlar olarak belli eder.

<!--en:9a67eaa1-->
Bu sayısal özetlerin yanı sıra iki boyutlu nokta bulutlarını görsel olarak karşılaştırmak için `scatter_panels`, bir veya daha fazla örnek kümesini ortak eksenler üzerinde yan yana çizer (isteğe bağlı olarak açık gri renkte bir `data` referans veri kümesini üst üste bindirir):

<!--en:b01a27a7-->
Kusursuz bir örnekleyici ne yazdırmalıdır? Örnekleme gürültüsüne kadar $0.5$, $0.3$ ve $0.2$ ağırlıklarını. İki boyutta bir Gauss çekilişinin ortalamasından karesel uzaklığı $2s^2 = 0.5$ ortalamalı üstel dağılıma sahiptir; bu nedenle noktaların $e^{-(3s)^2/(2s^2)} = e^{-4.5} \approx 1\%$ kadarı sapar ve geri kalanların yayılımı $0.5$ değerinin biraz altındadır. Bunu, bu bölümün iki boyutlu deneylerinin eğitim kümesi olan 2000 çekiliş üzerinde kontrol ediyoruz.

<!--en:866ab11a-->
Çekilişler öngördüğümüz değerleri yazdırır. Karışım üzerindeki her örnekleyicinin hedeflediği değerler bunlardır. Negatif log-olabilirlik dikkatli yorumlanmalıdır. Nokta başına yaklaşık $2.5$ nat karışımın entropisidir: hiçbir yoğunluk modeli taze veriyi ortalama olarak bundan daha düşük puanlayamaz ve doğru bir örnekleyicinin noktaları $p$ altında yaklaşık bu değeri alır. Bir örnekleyici için bu, geçilmesi gereken bir sınır değil bir hedeftir: modlara yığılan noktalar daha düşük, vadilerdeki noktalar ise daha yüksek puan alır.

<!--en:7c167b7d-->
## En İyi Gürültü Giderici

<!--en:97ee1d18-->
Girişteki regresyonun iki doğal hedefi vardır: temiz nokta ve ona işaret eden bir vektör. Bunların minimize edicilerini birbirine bağlayan özdeşlik bu bölümün en önemli sonucudur.

<!--en:c64fb05a-->
### Gürültü ve Regresyon Hedefi

<!--en:8ceacdf9-->
Bir $\sigma > 0$ gürültü düzeyi seçin, temiz bir $\mathbf{x}_0 \sim p$ noktası ile standart $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ Gauss gürültüsü çekin ve gürültülü $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$ noktasını oluşturun. Bunun $p_\sigma$ yoğunluğu, $\sigma$ genişlikli bir Gauss ile bulanıklaştırılmış veri yoğunluğudur; $p$ düzgün veya pozitif olmasa bile her yerde pozitif ve düzgündür. Bir $D$ gürültü gidericisi $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ ifadesini minimize edecek biçimde eğitilir. Bu bölümün başında hatırlatıldığı gibi (:numref:`sec_gan_beyond`), karesel hatayı girdi verildiğinde hedefin koşullu ortalaması minimize eder; dolayısıyla en iyi gürültü giderici $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ *sonsal ortalamasıdır*: $\tilde{\mathbf{x}}$ noktasını üretmiş olabilecek temiz noktaların, bunu yapmış olma olasılıklarıyla ağırlıklandırılmış ortalaması.

<!--en:27ec3d73-->
Aynı regresyon farklı bir hedefe de yönelebilir. Temiz nokta verildiğinde gürültülü nokta onun çevresinde Gauss dağılımlıdır ve bu koşullu yoğunluğun skoru

<!--en:01bd9008-->
yani gürültülü noktadan temiz noktaya geri işaret eden bir vektördür. *Gürültü giderici skor eşleştirme*, bir $\mathbf{s}_{\boldsymbol\theta}$ vektör alanını bu hedef üzerine regresyona sokar :cite:`Vincent.2011`:

<!--en:d6e52403-->
Minimize edici yine bir koşullu ortalamadır, ancak bu kez koşullu skorun ortalamasıdır ve Vincent teoremi bunu özdeşleştirir: *gürültülü verinin skoru, koşullu skorun sonsal ortalamasıdır*,

<!--en:55cd4860-->
İspat iki satırlık Bayes kuralından ibarettir. Gürültülü yoğunluk, temiz yoğunluğun gürültüyle bulanıklaştırılmış halidir: $p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\, d\mathbf{x}_0$. İntegral altında türev alın, çekirdeğin gradyanını çekirdek çarpı logaritmasının gradyanı olarak yazın ve $p_\sigma(\tilde{\mathbf{x}})$ değerine bölün:

<!--en:88f14be5-->
Kesir, $p(\mathbf{x}_0 \mid \tilde{\mathbf{x}})$ sonsal dağılımı için Bayes kuralıdır; dolayısıyla sağ taraf koşullu skorun sonsal ortalamasıdır ve bu da :eqref:`eq_diffusion-posterior-mean-score` ifadesini verir. Bu iki satırda hiçbir şey gürültünün Gauss olmasına dayanmamıştır; gradyanın integralin içine hangi koşullar altında girebileceği :numref:`sec_mdl-denoising-score-matching` içinde verilmiştir.

<!--en:f74c7fc4-->
Böylece çift bazlı hedefler üzerindeki regresyon, açıkça hiç yazmadığımız $p_\sigma$ yoğunluğunun skoruna uyum sağlar. Bu bölümün üreticileri regresyonla eğitebilmesinin nedeni tam olarak budur: verinin skorunu hesaplayamayız ama kendi eklediğimiz gürültünün skorunu hesaplayabiliriz.

<!--en:bc53a216-->
### Tweedie Formülü

<!--en:40d693bf-->
Temiz nokta üzerine ve $-\boldsymbol\epsilon/\sigma$ üzerine yapılan iki regresyonun hedefleri, $\tilde{\mathbf{x}}$ verildiğinde afin olan $\mathbf{x}_0 \mapsto (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$ gönderimiyle birbirine bağlıdır; dolayısıyla bunların iki koşullu ortalama olan minimize edicileri de aynı gönderimle birbirine bağlıdır. Sonsal ortalama için çözüm yapıldığında *Tweedie formülü* elde edilir :cite:`Efron.2011`:

<!--en:701440a2-->
En iyi gürültü giderici, gürültülü yoğunluğun skoru yönünde $\sigma^2$ büyüklüğünde tek bir adım atar (:numref:`fig_mdl-dyn-tweedie`). Bir gürültü giderici, bir skor ve bir gürültü öngörücüsü bu nedenle tek bir sonsal ortalamayı yazmanın üç yoludur:

<!--en:8f3284ac-->
Bu üçünden herhangi birini üretmek üzere eğitilen bir ağ diğer ikisini de verir.

<!--en:5bfb0b69-->
En küçük örnek bu adımın ne yaptığını gösterir. Verinin $\mathcal{N}(\boldsymbol\mu, v\mathbf{I})$ Gauss dağılımı olduğunu varsayalım. O zaman $p_\sigma = \mathcal{N}(\boldsymbol\mu, (v + \sigma^2)\mathbf{I})$ yoğunluğunun skoru $-(\tilde{\mathbf{x}} - \boldsymbol\mu)/(v + \sigma^2)$ olur ve Tweedie formülü şunu verir:

<!--en:b9a9329e-->
Gürültü giderici, ortalamadan olan gürültülü sapmayı $v/(v + \sigma^2)$ çarpanıyla küçültür ve koordinat başına sonsal varyans $v\sigma^2/(v + \sigma^2)$ olur. $v = s^2 = 0.25$ ve $\sigma = 0.3$ için çarpan $0.74$ değerindedir ve koordinat başına karesel hata $\sigma^2 = 0.09$ değerinden $0.066$ değerine düşer. Vadilerden uzakta ortak örneğin sonsal ortalaması en yakın ortalamaya doğru bu büzülmedir; dolayısıyla bir noktanın iki koordinatı toplamında gürültü giderme karesel hatayı $0.18$ değerinden yaklaşık $0.13$ değerine indirmelidir.

<!--en:c2060065-->
### Eğitilmiş Bir Skor

<!--en:9935cb26-->
Öğrenilen bir skor bu en iyi gürültü gidericiye ulaşır mı? Bunu öğrenmek için bir ağa ihtiyacımız var ve bu bölüm iki boyutlu tüm deneyleri için tek bir küçük MLP kullanır. Ağ, noktanın yanı sıra gürültü düzeyinin (bir sonraki bölümden itibaren ise veriden gürültüye giden bir yol üzerindeki $t \in [0, 1]$ zamanının) sinüs ve kosinüslerini okur. Burada gürültü düzeyi sabittir ve bu öznitelikler bir şey yapmaz. Bir sonraki bölümden itibaren tek bir ağ her düzeye hizmet eder ve birbirine yakın düzeyleri ayırt etmesi gerekir; bu yüzden frekanslar birim $t$ başına 1 ile 64 radyan arasında uzanır ve en hızlı öznitelikler $[0, 1]$ aralığında yaklaşık on periyot tamamlar. Binlerce tam sayılı belirteç konumu için kurulan :numref:`sec_positional-information` konumsal kodlamaları bu aralıkta neredeyse sabit veya doğrusal kalırdı. :numref:`sec_diffusion-few-step` içindeki az adımlı üreticiler ise orada açıklanan bir nedenle frekansları yeniden düşürür.

<!--en:9ffdeccd-->
Tüm bölüme tek bir eğitim döngüsü hizmet eder: her adımda taze gürültülü yeni bir mini yığın üzerinde Adam. Ayrıca :numref:`sec_diffusion-images` itibarıyla önem kazanan bir ağırlık üstel hareketli ortalaması (EMA) tutar; belge dizgesi diğer seçenekleri listeler.

<!--en:cc58a369-->
Karışım için 128 birimli iki gizli katmana sahip bir ağ, her adımda 2000 eğitim noktasının 256 tanesi üzerinde taze gürültüyle 2000 adım boyunca :eqref:`eq_diffusion-dsm` ifadesini minimize eder ve eğitilmiş skoru yalnızca noktanın bir fonksiyonu olarak saklarız.

<!--en:e4b2a173-->
$\sigma = 0.3$ düzeyinde 20 000 taze noktaya gürültü ekliyor ve temiz noktaya ilişkin üç tahmini karşılaştırıyoruz: gürültülü noktanın kendisi, tam sonsal ortalama ve eğitilmiş skorla atılan Tweedie adımı.

<!--en:42e51d7d-->
Tam sonsal ortalama, Gauss durumunun öngördüğü gibi karesel hatayı $0.18$ değerinden yaklaşık $0.13$ değerine indirir ve eğitilmiş skorla atılan Tweedie adımı buna yaklaşık %1 kadar yaklaşır. 2000 nokta üzerinde 2000 adımdan sonra ağ neredeyse en iyi gürültü gidericidir ve dolayısıyla kullanılabilir bir skordur.

<!--en:65c52458-->
Bir skor olarak ise kulağa geldiğinden biraz daha az iyidir. Skor, gürültü gidericiye $\sigma^2 = 0.09$ ile çarpılarak girer ve beklenti altında Tweedie adımının sonsal ortalama üzerindeki fazladan hatası tam olarak skorun ortalama karesel hatasının $\sigma^4$ katıdır; sonsal ortalama hatasının $\tilde{\mathbf{x}}$ verildiğinde ortalaması sıfır olduğu için çapraz terim yok olur. Yaklaşık $0.001$ büyüklüğündeki fark böylece yaklaşık $0.06$ büyüklüğünde bir $\tfrac12\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$ skor hatasına karşılık gelir. Bir gürültü giderici neredeyse kusursuz görünürken skoru gözle görülür biçimde hatalı olabilir ve bir örnekleyicinin izlediği şey skordur.

<!--en:24331c68-->
### Skorlar ve Normalleştiriciler

<!--en:931ccc28-->
Neden yoğunluk yerine skor öğrenelim? *Enerji* adı verilen skaler bir $E_{\boldsymbol\theta}$ çıktısına sahip bir ağ, bir *enerji tabanlı model* aracılığıyla bir yoğunluk tanımlar:

<!--en:91603da5-->
Öğrenmeyi anlamlı kılan şey normalleştiricidir: toplam kütle sabit olduğundan eğitim noktaları üzerindeki yoğunluğu artırmak diğer yerlerdeki yoğunluğu düşürür. Ne yazık ki $Z_{\boldsymbol\theta}$, tüm girdi uzayı üzerinde her güncellemeyle değişen bir integraldir ve log-olabilirliğin gradyanı $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$ terimini içerir; bu beklentinin modelden örnekleme yapılarak, uygulamada bir Markov zinciriyle tahmin edilmesi gerekir. Skor ise $Z_{\boldsymbol\theta}$ sabitini hiç görmez, çünkü $Z_{\boldsymbol\theta}$ sabiti $\mathbf{x}$ değişkenine bağlı değildir: $\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta} = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}$.

<!--en:ea31d3ae-->
Bir $\mathbf{s}$ alanı, verinin bulunduğu yerlerde iki alan arasındaki ortalama karesel uzaklık olan *Fisher ıraksaması* ile veriyle karşılaştırılır:

<!--en:5f365f80-->
Bu ifade bilinmeyen veri skorunu içerir; *Hyvärinen özdeşliği* :cite:`Hyvarinen.2005` kısmi integrasyonla bunu ortadan kaldırır: bir sabite kadar $D_{\mathrm{F}}$, normalleştirici ve zincir içermeyen bir veri ortalaması olan $\mathbb{E}_{p}[\tfrac12\|\mathbf{s}\|^2 + \nabla \cdot \mathbf{s}]$ ifadesine eşittir (:numref:`sec_mdl-score-matching`). Bunun ikinci terimi olan ve $\mathbf{s}$ alanının Jacobi matrisinin izine eşit olan $\nabla \cdot \mathbf{s}$, girdi boyutu başına bir geri geçiş gerektirir; görüntüler için bu maliyet çok yüksektir. Gürültü giderme bu maliyeti de ortadan kaldırır: Vincent teoremi uyarınca :eqref:`eq_diffusion-dsm`, bir sabite kadar $p_\sigma$ dağılımına olan Fisher ıraksamasıdır.

<!--en:1dbdba49-->
## Tek Bir Gürültü Düzeyinin Sınırları

<!--en:9f81cb71-->
Tek bir gürültü düzeyinde eğitilen bir gürültü giderici, bulanıklaştırılmış tek bir $p_\sigma$ dağılımının skorunu verir. $p$ dağılımından örnek çekmek için $p$ skorunu isteriz; dolayısıyla ilk soru hangi $\sigma$ değerinin seçileceğidir.

<!--en:4c99c160-->
### Gürültü Düzeyinin Seçimi

<!--en:883be293-->
Küçük bir gürültü düzeyinin iki sorunu vardır. İlki istatistikseldir. Ortak örnek gibi düzgün yoğunluklu verilerde $-\boldsymbol\epsilon/\sigma$ hedefi $1/\sigma$ gibi büyürken ortalamasının yakınsadığı skor sınırlı kalır; dolayısıyla küçük $\sigma$ değerlerinde hedef çoğunlukla gürültüdür ve ağ buna zayıf uyum sağlar. Tam skor bile hedefin koşullu ortalaması çevresindeki varyansını kaybın içinde bırakır ve $d$ boyutta bu taban, $\sigma$ küçüldükçe $d/\sigma^2$ gibi büyür (:numref:`sec_mdl-denoising-score-matching`). Bu nedenle sıfırın oldukça üzerinde düzleşen bir gürültü giderme kaybı kötü bir ağın işareti değildir.

<!--en:2db2f752-->
İkinci sorun en çok piksel uzayı içinde düşük boyutlu bir kümenin yakınında yer aldığı düşünülen görüntüler için önemlidir :cite:`Bengio.Courville.Vincent.2013`. Düzlemde bir doğru üzerinde yer alan verilerden oluşan uç durumu ele alalım. Gürültü bu doğruyu, dik kesitinde $p_\sigma$ yoğunluğunun $\sigma^2$ varyanslı bir Gauss olduğu bir şeride kalınlaştırır; böylece doğrudan $\tilde{x}_2$ uzaklıkta şerit boyunca skor $-\tilde{x}_2/\sigma^2$ olur (Alıştırma :exref:`ex_denoising-data-on-a-line`). Bunun eğimi olan $-1/\sigma^2$, $\sigma \to 0$ iken sınırsız büyür. Şeride dik yönde $-\epsilon_2/\sigma$ hedefi tam olarak bu skora eşittir, yani oradaki sorun gürültü değildir: ağın veri kümesine dik yönde bir uçuruma dönüşen bir alanı temsil etmesi gerekirken küme boyunca hedefler çoğunlukla gürültüdür.

<!--en:1b0d2c5e-->
Büyük bir gürültü düzeyinin ise tam tersi bir sorunu vardır. Regresyon iyi koşulludur ama yanıtı $p$ dağılımının değil $p_\sigma$ dağılımının skorudur. $d$ boyutta tek bir $\mathcal{N}(\boldsymbol\mu, s^2\mathbf{I})$ Gauss bileşeni için iki skor $-(\mathbf{x} - \boldsymbol\mu)/(s^2 + \sigma^2)$ ve $-(\mathbf{x} - \boldsymbol\mu)/s^2$ olup farklarının karesel normunun $p$ üzerinden ortalaması şu yanlılığı verir:

<!--en:fddbf6a0-->
Yanlılık başlangıçta $\sigma^4$ gibi büyür. $s = 0.5$ ve $d = 2$ için $\sigma = 0.05$ düzeyinde $0.0004$, $\sigma = 0.3$ düzeyinde $0.28$ ve $\sigma = 1$ düzeyinde $2.6$ olur; iyi ayrılmış karışım da neredeyse aynı değerlere sahiptir. Temiz skorun büyüklüğü olan $\tfrac12 \mathbb{E}_p\|\nabla \log p\|^2 = d/(2s^2)$ değerine bölündüğünde yalnızca $\sigma/s$ oranına bağlı olan $(\sigma^2/(s^2 + \sigma^2))^2$ biçimini alır. Yumuşatılmış skor, karekök ortalama kare anlamında $\sigma < s/3 \approx 0.17$ iken temiz skorun $10\%$ komşuluğu içinde kalır; dolayısıyla yanlılığın bu civarda önem kazanmaya başlamasını beklemeliyiz.

<!--en:17233bb2-->
Bu iki sorunun arasında en iyi bir düzey bulunmalıdır. $0.05$ ile $1$ arasındaki yedi düzeyin her birinde iki tohumla birer ağ eğitiyor ve 20 000 test noktası üzerinde her birinin temiz skordan olan Fisher ıraksamasını (:eqref:`eq_diffusion-esm`) tam yumuşatılmış skorun yanlılığının yanında tahmin ediyoruz.

<!--en:1bb1199e-->
Öğrenilen hata bir U eğrisi çizer. Sağ tarafta $\sigma = 0.5$ değerinden itibaren yaklaşık $0.1$ farkla yanlılık çizgisini izler: ağlar bulanık hedeflerine iyi uyum sağlar ama hedefler yanlıştır. Sol tarafta ise yanlılık sıfırlanmasına karşın hedefler çoğunlukla gürültü olduğu için hata yeniden yükselir ve ikinci tohum oradaki bazı hataları yarı yarıya veya daha fazla değiştirir. En iyi düzey, bileşen genişliğinin beşte biri ila beşte ikisi olan ve yanlılık kuralındaki $s/3$ civarına düşen $\sigma = 0.1$ ile $0.2$ arasında, yaklaşık $0.15$ ila $0.25$ hatada yer alır. Tek bir düzey için kural budur: $\sigma$ değerini verinin ölçeği cinsinden ölçün ve ağın hâlâ uyum sağlayabildiği kadar küçük seçin.

<!--en:787bf668-->
### Mod Ağırlıklarına Körlük

<!--en:da5fd3bc-->
Fisher ıraksamasında $0.2$ büyüklüğünde bir hata kulağa küçük gelir, ancak neye kıyasla küçüktür? Ortak örneği eşit ağırlıklı kopyasıyla karşılaştıralım. Bu yanlış ağırlıklara sahip bir model nokta başına $0.07$ nat olabilirlik kaybeder; bu ikisinin Kullback-Leibler ıraksamasıdır. Ne var ki skoru, gerçek skordan yalnızca :eqref:`eq_diffusion-mixture-score` içindeki sorumluluklar aracılığıyla ayrılır; bunlar da yalnızca $p$ yoğunluğunun neredeyse sıfır olduğu vadilerde farklılaşır. Dolayısıyla $p$ altında bir ortalama olan Fisher ıraksaması bu farkı neredeyse hiç görmez.

<!--en:2e897aa0-->
Fisher integrali çok az Monte Carlo çekilişinin düştüğü vadilerde yaşadığından her iki ıraksamayı örnekleme yerine $721 \times 721$ boyutlu bir ızgara üzerinde sayısal integralle hesaplıyor, ardından her iki karışımı da aynı gürültüyle bulanıklaştırarak karşılaştırmayı tekrarlıyoruz.

<!--en:2c45aac2-->
Temiz karışımlar arasında Fisher ıraksaması yaklaşık $10^{-5}$ düzeyindedir; bu değer, hiçbiri $0.1$ altına düşmeyen eğitilmiş ağ hatalarının dört büyüklük mertebesi altındadır; buna karşılık KL ıraksaması $0.07$ nattır. Bu nedenle temiz verinin yakınında eğitilen bir skor modeli ağırlıkları öğrenemez: yanlış ağırlıklı bir alan da doğru ağırlıklı bir alan kadar iyi uyum sağlar (:numref:`sec_mdl-fisher-divergence`; :numref:`sec_mdl-scores` içindeki Alıştırma :exref:`ex_mdl-divergences-distances-score-blindness`). Bir skor verinin yakınında mükemmel olup her bir modun ne sıklıkta ortaya çıktığı hakkında hiçbir şey bilmeyebilir.

<!--en:70fc4225-->
Gürültü ağırlıkları görünür kılar. $\sigma$ büyüdükçe bileşenler vadilere yayılır (:numref:`fig_diffusion-noise-ladder`), sorumluluklar $p_\sigma$ yoğunluğunun kütleye sahip olduğu yerlerde farklılaşır ve KL ıraksaması neredeyse hiç değişmezken Fisher ıraksaması $\sigma = 0.5$ düzeyinde yaklaşık $10^{-3}$, $\sigma = 1$ düzeyinde ise $10^{-2}$ değerine yükselir. $\sigma = 1$ düzeyinde bile bu Fisher ıraksaması taramadaki tüm hatalardan on kattan fazla küçüktür; yani gürültü tek başına ağırlıkların öğrenilmesini kolaylaştırmaz. İlk değiştirdiği şey zincirlerin vadileri geçebilmesidir.

<!--en:2e457a0d-->
![Artan $\sigma$ standart sapmalı Gauss gürültüsüyle bulanıklaştırılan ortak örnek; artı işaretleri bileşen ortalamalarını gösterir. $\sigma$ büyüdükçe modlar arasındaki vadiler dolar ve sonunda $\sigma = 2$ düzeyinde tek bir geniş tepe kalır.](../img/mdl-diffusion-noise-ladder.svg)

<!--en:55a61c67-->
### Bir Skorla Örnekleme

<!--en:e7291aa6-->
Örnek çekmek için bir skor yeterlidir ve bunu yapmanın en basit yolu bir yüzyıldan daha eskidir. Paul Langevin 1908 yılında bir akışkan içinde bir kuvvetle itilen ve çevresindeki moleküller tarafından rastgele tekmelenen bir parçacık için bu türden bir denklem yazdı. Ayrık biçimde *Langevin dinamiği* herhangi bir noktadan başlar ve şu güncellemeyi tekrarlar:

<!--en:f0f7975e-->
Burada $h$ küçük bir adım büyüklüğüdür. Sürüklenme terimi noktayı log-yoğunlukta yukarı taşır, gürültü ise bir modun üzerine çökmesini önler. Sürekli zaman limitinde $\mathbf{s} = \nabla \log p$ olduğunda durağan dağılım her zaman $p$ olur (:numref:`sec_mdl-langevin-sampling`) ve yeterince uzun çalıştırılan bir zincir başlangıcını unutur. Ayrık güncelleme hafifçe sapar: $v$ varyanslı bir Gauss için durağan varyansı $v/(1 - h/(4v))$ olur; bu da $h = 0.05$ değerinde bileşenlerimiz için %5 fazlalık demektir. Güncellemedeki hiçbir şey bir yoğunluğa başvurmaz; dolayısıyla hiçbir şeyin gradyanı olmayan eğitilmiş bir alan da dahil herhangi bir vektör alanı onu sürebilir.

<!--en:e6993ce0-->
Her modun yaklaşık üçte birini alması için $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ dağılımından 2000 zincir başlatıyor ve $h = 0.05$ adım büyüklüğüyle beş alan kullanarak 2000 adım çalıştırıyoruz: $p$ yoğunluğunun tam skoru; `p_1` ve `p_0.3` olarak yazdırılan $\sigma = 1$ ve $\sigma = 0.3$ düzeylerindeki tam $p_\sigma$ skorları ve taramada $\sigma = 0.3$ düzeyinde eğitilip sanki $p$ skoruymuş gibi kullanılan iki ağ. $0.3$ düzeyindeki tam alan, ağların taklit etmek üzere eğitildiği alandır; dolayısıyla davranışlarının hangisinin gürültü düzeyine, hangisinin kendilerine ait olduğunu bize söyler.

<!--en:3b3a0aa3-->
Tam $p$ skoruyla zincirler $0.5$, $0.3$ ve $0.2$ ağırlıklarıyla mı sonlanmalıdır? 2000 adım bir zincirin başlangıcını unutması için yeterince uzunsa öyle olmalıdır. $\sigma = 1$ düzeyindeki zincirler, bileşenleri koordinat başına $p$ varyansının beş katı olan $s^2 + \sigma^2 = 1.25$ varyansına sahip $p_\sigma$ dağılımını örneklemelidir. Kusursuz örnekleyici hesabında $2s^2$ yerine $2 \cdot 1.25$ konulduğunda $e^{-2.25/2.5} \approx 41\%$ sapan ve verininkinin yalnızca yaklaşık iki katı olan $1$ civarında bir yayılım öngörülür.

<!--en:c8a5226a-->
Tam $p$ skoru her zinciri doğru yerel yayılımla bir moda sürer, ancak mod ağırlıkları başlangıç değerlerinde (her biri $\approx 1/3$) kalır. Modlar arasındaki vadiler $-\log p$ cinsinden modların 10 ila 12 nat üzerinde yer aldığından, beklenen Kramers kaçış süresi $h = 0.05$ değerinde $10^6$ adım mertebesindedir (Alıştırma :exref:`ex_denoising-escaping-mode`); 2000 adım modlar arasında karışamaz. Tersine, $\sigma = 1$ düzeyinde gürültü vadileri doldurarak zincirlerin karışmasına ve gerçek ağırlıkları ($0.5, 0.3, 0.2$) geri kazanmasına olanak tanır; ancak zincirler geniş $p_1$ dağılımını örnekler ($s^2 + \sigma^2 = 1.25$ bileşen varyansıyla $\approx 41\%$ sapan ve $1$ civarında yayılım üretir).

<!--en:da97d00d-->
$\sigma = 0.3$ düzeyinde eğitilen ağlar $p_{0.3}$ skoruna yaklaşır (bileşen varyansı $0.34$, $\approx 4\%$ sapan ve yayılım $\approx 0.6$). Tam $p_{0.3}$ skoru 7 ila 9 natlık engelleri üzerinden 2000 adımda neredeyse hiç karışmasa da (en ağır modu en fazla $0.03$ kaydırır), öğrenilen ağlar seyrek verili vadilerdeki yaklaşıklama hatalarının yapay sürüklenme kanalları oluşturması nedeniyle modlar arasında daha fazla kütle taşır.

<!--en:f7f7c739-->
Böylece tek bir gürültü düzeyi temel bir ödünleşimle karşı karşıya kalır: küçük $\sigma$ keskin modları korur ancak zincirleri hapseder ve Fisher ıraksamasını mod ağırlıklarına kör bırakır; büyük $\sigma$ ise modlar arasında hızla karışır ancak aşırı yumuşatılmış bir yoğunluğu örnekler. :numref:`sec_diffusion-gaussian-paths`, kabadan inceye tüm gürültü düzeyleri boyunca tavlama yaparak bunu çözer.

<!--en:8b205eab-->
## Görüntülerde Gürültü Giderme

<!--en:204e861a-->
Bunların herhangi biri düzlemin dışında da geçerliliğini korur mu? Gürültü giderme kaybındaki hiçbir şey verinin boyutuna bağlı değildir; bu nedenle görüntülere hiç değişmeden uygulanır. Kaybettiğimiz şey ölçüttür: görüntülerin sonsal ortalaması hesaplanamaz, dolayısıyla ağı hesaplayabildiğimiz en iyi gürültü gidericiyle, yani doğrusal bir gürültü gidericiyle karşılaştırırız. Piksel değerleri $[-1, 1]$ aralığına ölçeklenmiş, iki küçük yardımcı fonksiyonla yüklenip gösterilen Fashion-MNIST (:numref:`sec_fashion_mnist`) veri kümesini ve $\sigma = 0.5$ standart sapmalı gürültüyü kullanıyoruz. Ağ, 32 kanallı ve SiLU etkinleştirmeli dört adet $3 \times 3$ evrişim katmanından oluşur; skor ağıyla aynı döngüde, her birine taze gürültü eklenen 128 görüntülük mini yığınlarla 600 adım boyunca eğitilir. Elde ettiği her sonucun yanında ikinci bir çalıştırma bulunsun diye ağı iki farklı tohumdan iki kez eğitiyoruz. Ağ $\boldsymbol\epsilon$ gürültüsünü öngörür; dolayısıyla :eqref:`eq_diffusion-three-predictions` uyarınca çıktısının $-\sigma$ değerine bölümü, hiçbir zaman bir yoğunluk yazmadan elde edilen $784$ boyutlu gürültülü görüntülerin bir skorudur ve $\tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ gürültüsü giderilmiş görüntüdür.

<!--en:e276f188-->
Bu yardımcılar hazır olduğunda $[-1, 1]$ aralığındaki Fashion-MNIST görüntülerini yüklüyor, $\sigma = 0.5$ düzeyinde `noise_loss` gürültü öngörme amacını tanımlıyor ve dört katmanlı evrişimli gürültü gidericinin iki tohumunu `d2l.train_regression` ile 600 adım boyunca eğitiyoruz:

<!--en:54cf8736-->
Piksel başına öngörülen gürültünün karesel hatası olan kayıp, her iki tohum için de sıfırın oldukça üzerinde, $0.12$ yakınında düzleşir. Bunun $\sigma^2 = 0.25$ ile çarpımı, gürültüsü giderilmiş görüntünün piksel başına yaklaşık $0.03$ olan karesel hatasını verir; aşağıdaki test bunu ağın daha önce görmediği görüntüler üzerinde doğrular.

<!--en:5d429226-->
Şimdi referansa, yani en iyi *doğrusal* gürültü gidericiye gelelim. Görüntüler $\boldsymbol\mu$ ortalamalı ve $\boldsymbol\Sigma$ kovaryanslı Gauss dağılımlı olsaydı, Tweedie formülü yukarıdaki Gauss durumunun büzülmesini $\boldsymbol\Sigma$ matrisinin her özvektörü boyunca kendi $\lambda/(\lambda + \sigma^2)$ çarpanıyla verirdi:

<!--en:c8bc8e0b-->
Bu *Wiener filtresi*, görüntülerin gürültüden daha fazla değiştiği yönleri korur ve diğerlerini bastırır; bu ortalamaya ve kovaryansa sahip herhangi bir dağılım için en iyi afin gürültü gidericidir (Alıştırma :exref:`ex_denoising-linear-denoiser`). 60 000 eğitim görüntüsünden $\boldsymbol\mu$ ve $\boldsymbol\Sigma$ değerlerini tahmin ediyor ve 1000 test görüntüsü üzerinde gürültülü girdinin, Wiener filtresinin ve her iki ağın piksel başına karesel hatasını karşılaştırıyoruz; hücre her ortalamanın yanında görüntüler üzerindeki standart hatasını yazdırır. Şeklin satırları sırasıyla temiz görüntüleri, gürültülü sürümlerini, filtrenin çıktısını ve ilk ağın çıktısını gösterir.

<!--en:2296cf05-->
Gürültülü girdinin piksel başına karesel hatası $\sigma^2 = 0.25$ düzeyindedir; en iyi doğrusal (Wiener) filtre $\approx 0.045$ değerine ulaşır ve dört katmanlı her iki evrişimli ağ $\approx 0.031$ düzeyine iner (20 standart hatadan daha fazlasıyla ayrılan, $30\%$ daha düşük bir hata). Wiener filtresi her görüntüyü tek bir küresel doğrusal altuzaya doğru büzerek bulanık kenarlar ve arka plan tanecikleri bırakırken, evrişimli ağ gürültülü noktaları giysi görüntülerinin doğrusal olmayan manifolduna doğru izdüşürür (Alıştırma :exref:`ex_denoising-data-on-a-line` ile karşılaştırın). Bununla birlikte sonsal ortalama $\tilde{\mathbf{x}}$ ile uyumlu tüm temiz görüntüler üzerinden ortalama aldığından, gürültünün yok ettiği ince yüksek frekanslı doku yine de düzgün bir ortalamayla değiştirilir. Bir gürültü gidericiyi keskinliği koruyan bir üreticiye dönüştürmek, gürültü düzeyleri boyunca integrasyon yapmayı gerektirir (:numref:`sec_diffusion-gaussian-paths` ve :numref:`sec_diffusion-integration`).

<!--en:30ac03ff-->
## Özet

<!--en:bc779829-->
$\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ için karesel gürültü giderme hatası olan $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ ifadesini minimize etmek $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ sonsal ortalamasını geri kazandırır. Vincent teoremi ve Tweedie formülü uyarınca $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$ olduğundan temiz noktayı ($\hat{\mathbf{x}}_0$), gürültüyü ($\hat{\boldsymbol\epsilon}$) ve skoru ($\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma$) öngörmek, tek bir koşullu beklentinin afin yeniden parametrelendirmeleridir. Skoru öğrenmek hem enerji tabanlı modellerin hesaplanması güç $Z_{\boldsymbol\theta}$ normalleştirme sabitinden hem de açık skor eşleştirmenin $\nabla \cdot \mathbf{s}$ Jacobi izinden kaçınır. Ne var ki tek bir $\sigma$ gürültü düzeyi keskin bir ödünleşimle karşılaşır: küçük $\sigma$ yüksek varyanslı hedefler, düşük boyutlu veri manifoldlarının yakınında dik gradyanlar, Fisher ıraksamasının mod ağırlıklarına körlüğü ve karışmayan Langevin zincirleri üretirken; büyük $\sigma$ hızla karışıp mod ağırlıklarını geri kazanır ama yalnızca aşırı yumuşatılmış $p_\sigma$ yoğunluğunu örnekler.

<!--en:2294243a-->
## Alıştırmalar

<!--en:1ad13b34-->
1. **Normalleştirmesiz öğrenme.** En az iki farklı değer alan $x_1, \ldots, x_n$ verilerine uydurulan, $E(x) = (x - \mu)^2 / (2 \tau^2)$ enerjili tek boyutlu $\tilde{p}(x) = \exp(-E(x))$ modelini ele alın.
    1. Normalleştirme yapmadan $\sum_i \log \tilde{p}(x_i)$ toplamını $\mu$ ve $\tau$ üzerinden maksimize edin. Amaç fonksiyonu en küçük üst sınırına yaklaşırken veriden uzakta $\tilde{p}$ nasıl görünür?
    1. İşlemi normalleştirilmiş $\tilde{p} / Z$ modeliyle tekrarlayın. Amaç fonksiyonunun hangi terimi ilk şıktaki başarısızlığı önler ve maksimize edici nedir?
    1. Bir ağ enerjisi genellikle $c$ çıktı ek girdisine sahip doğrusal bir katmanla biter. Normalleştirilmiş :eqref:`eq_diffusion-ebm` yoğunluğunun $c$ değerine bağlı olmadığını gösterin. Yalnızca $-\sum_i E_{\boldsymbol{\theta}}(\mathbf{x}_i)$ üzerinde gradyan yükselişi yapmak $c$ parametresine ne yapar?
   :exlabel:`ex_denoising-learning-without-normalization`

<!--en:6e8f9333-->
1. [code] **Normalleştiriciyi tahmin etme.** Bir enerjinin $Z = \int e^{-E(\mathbf{x})}\, d\mathbf{x}$ normalleştiricisini hesaplamanın doğrudan bir yolu önem örneklemesidir (:numref:`sec_mdl-bayes-importance`): bir $q$ öneri dağılımından $\mathbf{x}_1, \ldots, \mathbf{x}_n$ örneklerini çekin ve ortalaması $Z$ olan $w_i = e^{-E(\mathbf{x}_i)} / q(\mathbf{x}_i)$ ağırlıklarının ortalamasını alın. Hedef normalleştirmeye kadar $\mathcal{N}(\mathbf{m}, \mathbf{I})$ olsun diye $E(\mathbf{x}) = \|\mathbf{x} - \mathbf{m}\|^2 / 2$ ve öneri dağılımını $q = \mathcal{N}(\mathbf{0}, \mathbf{I})$ alın.
    1. $w / Z = \exp(\mathbf{m}^\top \mathbf{x} - \|\mathbf{m}\|^2 / 2)$ bağıntısını türetin ve bir Gauss dağılımının moment üreten fonksiyonunu kullanarak $\mathbb{E}_q[w / Z] = 1$ ile $\mathbb{E}_q[(w / Z)^2] = \exp(\|\mathbf{m}\|^2)$ olduğunu gösterin. Buradan $n$ örneklemli tahminin göreli standart hatasının $\sqrt{(e^{\|\mathbf{m}\|^2} - 1) / n}$ olduğu sonucuna varın. $\|\mathbf{m}\|^2 = 20$ olduğunda $0.1$ büyüklüğünde bir göreli hata için kaç örnek gerekir?
    1. Öneri dağılımı her koordinatta yalnızca bir standart sapma sapsın diye $\mathbf{m}$ vektörünü $d$ boyutta tüm elemanları bir olan vektör olarak alın. $n = 10^5$ ile $d \in \{2, 4, 8, 16, 32\}$ için $Z$ değerini tahmin edin; tahminin gerçek $Z = (2\pi)^{d/2}$ değerine oranını ve $(\sum_i w_i)^2 / \sum_i w_i^2$ *etkin örneklem büyüklüğünü* raporlayın ve her ikisini ilk şıkkın öngörüleriyle karşılaştırın (etkin örneklem büyüklüğü $n\, e^{-\|\mathbf{m}\|^2}$ değerine yakın olmalıdır). $d$ büyüdüğünde bu değer neden öngörüsünü aşar ve bu durum onun bir tanı aracı olarak kullanımı açısından ne anlama gelir?
    1. Bir görüntünün yüz binlerce koordinatı vardır. Sonuçlarınız, görüntülerin enerji tabanlı bir modelinin normalleştiricisini tahmin etme ve böyle bir modeli maksimum olabilirlikle eğitme hakkında ne söyler?
   :exlabel:`ex_denoising-log-normal-weight`

<!--en:da1e0253-->
1. **Doğru üzerindeki veri.** Verinin $\mathbb{R}^2$ uzayının birinci koordinat ekseni üzerinde yer aldığını, yani $\mathbb{R}$ üzerinde düzgün pozitif bir $q$ yoğunluğu için $u \sim q$ olmak üzere $\mathbf{x}_0 = (u, 0)$ olduğunu ve dolayısıyla $p$ dağılımının $\mathbb{R}^2$ üzerinde yoğunluğu bulunmadığını varsayın.
    1. $q_\sigma$, $\mathcal{N}(0, \sigma^2)$ ile bulanıklaştırılmış $q$ olmak üzere $p_\sigma(\tilde{\mathbf{x}}) = q_\sigma(\tilde{x}_1)\, \mathcal{N}(\tilde{x}_2;\, 0, \sigma^2)$ olduğunu gösterin ve $\nabla \log p_\sigma$ skorunu yazın.
    1. Skorun ikinci bileşeninin $p_\sigma$ altında ortalama karesinin $1 / \sigma^2$ ve $\tilde{x}_2$ değişkenine göre eğiminin $-1 / \sigma^2$ olduğunu gösterin. $\sigma \to 0$ iken her ikisine ne olur ve küçük bir gürültü düzeyinde skoru temsil etmesi gereken bir ağ için bu ne anlama gelir?
    1. Tweedie formülünü (:eqref:`eq_diffusion-tweedie`) uygulayın. En iyi gürültü giderici $\tilde{\mathbf{x}}$ noktasının her koordinatına ne yapar ve hangi geometrik işlemi gerçekleştirir?
    1. Bunun yerine verinin $\mathbb{R}^d$ uzayının $k$ boyutlu doğrusal bir altuzayı üzerinde yer aldığını varsayın. Skorun altuzaya dik bileşeninin ortalama karesini hesaplayın.
   :exlabel:`ex_denoising-data-on-a-line`

<!--en:4a6fae78-->
1. **İki noktalı veri ve kayıp tabanı.** Tek boyutta $\sigma$ düzeyinde gürültü eklenmiş $p = \tfrac12 \delta_{-1} + \tfrac12 \delta_{+1}$ dağılımını ele alın.
    1. Bayes kuralıyla $\mathbb{E}[x_0 \mid \tilde{x}]$ sonsal ortalamasını hesaplayın ve Tweedie formülünün (:eqref:`eq_diffusion-tweedie`) gerektirdiği gibi bunun $\tilde{x} + \sigma^2 \frac{d}{d\tilde{x}} \log p_\sigma(\tilde{x})$ ifadesine eşit olduğunu gösterin.
    1. En iyi gürültü giderici $\tilde{x} = 0$ için ne döndürür? Olası bir temiz değer olmamasına karşın karesel hata altında en iyi yanıt neden budur?
    1. :eqref:`eq_diffusion-dsm` minimumunu $\frac{1}{2 \sigma^4}\, \mathbb{E}\big[\operatorname{tr} \textrm{Cov}(\mathbf{x}_0 \mid \tilde{\mathbf{x}})\big]$ biçiminde yazın ve tek bir noktada yoğunlaşmamış her veri dağılımı için bunun pozitif olduğunu gösterin.
    1. İki noktalı veri için bu minimumu $\tilde{x}$ üzerinden tek boyutlu bir integral olarak yazın ve $\sigma \in \{0.25, 0.5, 1, 2\}$ için sayısal integralle değerlendirin. Gürültü öngörme kaybının birimleriyle ifade etmek üzere her değeri $2\sigma^2$ ile çarpın. Yeniden ölçeklenmiş bu tabanın $\sigma \to 0$ iken neden sıfırlandığını ve $\sigma \to \infty$ iken de neden sıfırlandığını açıklayın.
   :exlabel:`ex_denoising-regression-identity`

<!--en:440462d9-->
1. [code] **En iyi doğrusal gürültü giderici.**
    1. Wiener filtresinin (:eqref:`eq_diffusion-wiener`), $\boldsymbol{\mu}$ ortalamalı ve $\boldsymbol{\Sigma}$ kovaryanslı her veri dağılımı için tüm afin $D$ gönderimleri arasında $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ hatasını minimize ettiğini ve $\lambda_1, \ldots, \lambda_d$ değerleri $\boldsymbol{\Sigma}$ matrisinin özdeğerleri olmak üzere piksel başına karesel hatasının $\frac{1}{d} \sum_i \sigma^2 \lambda_i / (\lambda_i + \sigma^2)$ olduğunu gösterin.
    1. `Sigma` üzerinden $\sigma = 0.5$ noktasında bu öngörüyü hesaplayın ve `x_lin` için yazdırılan hatayla karşılaştırın.
    1. $\sigma \in \{0.25, 0.5, 1\}$ için `Sigma` matrisinin $\sigma^2$ üzerindeki özdeğerlerini sayın ve karşılık gelen özvektörlerden birkaçını görüntü olarak çizin. Filtre her gürültü düzeyinde neyi korur?
   :exlabel:`ex_denoising-linear-denoiser`

<!--en:10b2f440-->
1. [code] **Bir moddan kaçış.** ● Ortak örneğin iki alt modu arasındaki vadiyi tek boyutta, $U = -\log p$ potansiyeline, $a = \pm 2.5$ kuyularına ve $b = 0$ engeline sahip $\mathcal{N}(-2.5, 0.25)$ ile $\mathcal{N}(2.5, 0.25)$ eşit karışımıyla modelleyin. Engel yüksekliği $\Delta U = U(b) - U(a)$ bir sayısına kıyasla büyük olduğunda Kramers formülü :cite:`Kramers.1940`, :eqref:`eq_diffusion-langevin` güncellemesinin sürekli zaman limiti olan $dX = -\tfrac12 U'(X)\, dt + dW$ difüzyonunun bir kuyudan diğerine geçmesi için beklenen süreyi verir:

   $$
   \tau \approx \frac{4 \pi}{\sqrt{U''(a)\, |U''(b)|}}\, e^{\Delta U}.
   $$

    1. $\Delta U$, $U''(a)$ ve $U''(b)$ değerlerini hesaplayın ve $h = 0.05$ adım büyüklüğünde $\tau$ süresini Langevin adımı sayısına dönüştürün.
    1. Ortak örneğin 3. modu, 1. moddan (ve 2. moddan) yaklaşık $4.7$ uzaklıktadır; bu mesafe iki alt mod arasındaki $5$ birimlik uzaklıktan daha kısadır. Ortak örneğin $U = -\log p$ potansiyelini iki ortalama arasındaki doğru parçası boyunca değerlendirin, engel yüksekliğini okuyun ve geçiş süresini aynı yolla tahmin edin. 2000 zincirden kaç tanesi 2000 adımda 1. moddan 3. moda geçmelidir?
    1. $\Delta U$ küçük olduğunda sonucu bir büyüklük mertebesi olarak ele alarak ilk şıkkı $\sigma = 0.3$ ve $\sigma = 1$ düzeylerindeki $p_\sigma$ için tekrarlayın ve bunu $\sigma = 1$ zincirlerinin ağırlıklarını açıklamak için kullanın. $\sigma = 0.3$ düzeyinde 2000 zincirden kaçı 2000 adımda karşıya geçmelidir ve yazdırılan `p_0.3` satırı bununla uyuşuyor mu? $\sigma = 0.3$ düzeyinde eğitilen ağlar en az iki kat fazla kütle taşır. Bu durum modlar arasında öğrenilen alan hakkında ne söyler?
   :exlabel:`ex_denoising-escaping-mode`

<!--en:772a15d3-->
[Tartışmalar](https://d2l.discourse.group/t/36818)

<!--en:71093565-->
Gürültü giderme ve skor fonksiyonu<br>**sonsal ortalama · gürültü giderici skor eşleştirme · Tweedie formülü · Fisher ıraksaması körlüğü · Langevin dinamiği**

<!--en:3ef19b18-->
::: {.slide title="Gürültü Giderme Neden Üretici Modellemeye Açılan Kapıdır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:1120a81f-->
$\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ Gauss gürültüsünü en küçük karelerle gidermek bir ağa verinin yerel geometrisini öğretir:

<!--en:e12220ce-->
- **Doğrusal olmayan manifold izdüşümü:** $\sigma = 0.5$ gürültü düzeyinde (piksel başına $\textrm{MSE} = 0.25$), 4 katmanlı bir evrişimli ağ Fashion-MNIST test hatasını **$0.031$** düzeyine indirerek en iyi $784 \times 784$ doğrusal Wiener filtresini ($0.045$) $30\%$ oranında geride bırakır.

<!--en:78c0e6f9-->
- **Gürültü giderme $\iff$ skor tahmini:** Tweedie formülü uyarınca en küçük kareler anlamında en iyi gürültü giderici olan $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$, $\tilde{\mathbf{x}} + \sigma^2\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$ ifadesine eşittir; yani $\tilde{\mathbf{x}}$ noktasına yaptığı düzeltme skorun $\sigma^2$ katıdır.

<!--en:351dd1ce-->
- **Tek düzey sorusu:** Bir gürültü giderici örtük olarak $\nabla \log p_\sigma$ skor vektör alanını öğreniyorsa, gürültüden başlayıp bu alanı yukarı doğru izleyerek yeni görüntüler üretebilir miyiz?

<!--en:e6bc2db5-->
::: {.slide title="Skor Vektör Alanı Log-Yoğunlukta Yukarı Yönü Gösterir"}

<!--en:6f665dee-->
[Ortak Kıyaslama: 2B Gauss Karışımı]{.kicker}

<!--en:e9f668a6-->
Öğrenilen gürültü gidericileri ve örnekleyicileri tam referans değerlere karşı sınamak için $\mathbb{R}^2$ içinde ortalamaları $(-2.5, -1.5)$, $(2.5, -1.5)$, $(0, 2.5)$, ağırlıkları $\pi_k = (0.5, 0.3, 0.2)$ ve genişliği $s = 0.5$ olan üç modlu bir Gauss karışımı kullanılır:

<!--en:3dd2d4c6-->
- **Tam skor alanı:** $\nabla_{\mathbf{x}} \log p(\mathbf{x})$ skoru, her modun geri çağırıcı çekimini $r_k(\mathbf{x}) = \pi_k \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I}) / p(\mathbf{x})$ sonsal sorumluluğuyla ağırlıklandırır:
  $$\nabla_{\mathbf{x}} \log p(\mathbf{x}) = \sum_{k=1}^3 r_k(\mathbf{x})\,\frac{\boldsymbol\mu_k - \mathbf{x}}{s^2}$$

<!--en:286adea1-->
- **Kapalı biçimli Gauss evrişimi:** Eşyönlü $\sigma\boldsymbol\epsilon$ gürültüsü eklemek, her bileşen varyansını doğrudan $s^2$ değerinden $s^2 + \sigma^2$ değerine şişirir.

<!--en:ed58121c-->
- **Mod ağırlıklarının yaşadığı yer:** $k$ modunun yakınında $\pi_k$ ne olursa olsun $r_k(\mathbf{x}) \approx 1$ olur; karışım ağırlıkları skoru *yalnızca* modlar arasındaki düşük yoğunluklu vadilerde değiştirir.

<!--en:e9608744-->
::: {.slide title="Üç Modlu Karışım Üzerinde Nicel Ölçütler" layout="tight"}

<!--en:56ead355-->
[2B Örnekleyicilerin Değerlendirilmesi]{.kicker}

<!--en:1fa2f4e7-->
- **Mod ağırlıkları (`weights`):** En yakın ortalamaya göre her moda atanan noktaların kesri; kalibre edilmiş bir örnekleyici binom hatası sınırları içinde ($\pm 0.011$) $[0.500, 0.300, 0.200]$ değerlerini geri kazanır.

<!--en:c632a9b6-->
- **Sapan kesri (`stray`):** Her mod merkezinden $3s = 1.5$ mesafeden daha uzakta kalan noktalar; iki boyutlu bir Gauss dağılımı için radyal uzaklığın karesi $e^{-4.5} \approx 1.1\%$ kuyruklu üstel dağılıma sahiptir.

<!--en:c42a7a46-->
- **Mod içi yayılım (`spread`):** Sapan olmayan noktaların en yakın ortalamalarına olan ortalama karesel uzaklığı ($\approx 2s^2 = 0.50$, üst sınırı $2.25$).

<!--en:fac4bb31-->
- **Negatif log-olabilirlik (`NLL`):** Gerçek karışım entropisi nokta başına $\approx 2.47$ nattır (mod merkezlerine çökmek NLL değerini yapay biçimde düşürdüğü için bu eşleşilmesi gereken bir hedeftir).

<!--en:7c8fa86d-->
Bu bölümdeki her iki boyutlu deney, üretilen nokta kümelerini $2{,}000$ çekiliş üzerinde dört referans ölçütle değerlendirir:

<!--en:728256bb-->
::: {.slide title="En Küçük Karelerle Gürültü Giderme Sonsal Ortalamayı Öğrenir"}

<!--en:45f2af35-->
[En İyi Gürültü Giderme]{.kicker}

<!--en:037f21fa-->
- **Dik ayrışım:** $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ üzerine koşullandırıldığında yinelenmiş beklenti uyarınca çapraz terim yok olur.

<!--en:398c6b50-->
- **Bayes anlamında en iyi gürültü giderici:** Her $\tilde{\mathbf{x}}$ noktasında karesel hatayı tekil olarak $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ **sonsal ortalaması** minimize eder.

<!--en:44a0d5b6-->
::: {.slide title="Gürültü Giderici Skor Eşleştirme: Vincent Özdeşliği"}

<!--en:6424cbc4-->
[Koşullu Skorlardan Marjinal Skorlara]{.kicker}

<!--en:17998d6f-->
- **Bilinen koşullu skor:** $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_0, \sigma^2\mathbf{I})$ için koşullu skor $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2 = -\boldsymbol\epsilon/\sigma$ olur.

<!--en:43f62f46-->
- **Vincent teoremi (2011):** $p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\,d\mathbf{x}_0$ integralinin türevini almak $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}[-\boldsymbol\epsilon/\sigma \mid \tilde{\mathbf{x}}]$ eşitliğini gösterir; dolayısıyla $-\boldsymbol\epsilon/\sigma$ üzerine regresyon yapmak tam olarak $\nabla\log p_\sigma$ skoruna uyum sağlar.

<!--en:ea77baab-->
::: {.slide title="Tweedie Formülü ve Öngörü Sözlüğü"}

<!--en:1f70213d-->
[Gürültü Giderici, Skor ve Gürültünün Eşdeğerliği]{.kicker}

<!--en:2bbae4ac-->
Sabit $\tilde{\mathbf{x}}$ noktasında $(\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$ koşullu skoru $\mathbf{x}_0$ değişkeninin afin bir fonksiyonu olduğundan koşullu beklenti almak **Tweedie formülünü** verir:

<!--en:6be1e3a0-->
- **Geometrik yorum:** En iyi gürültü giderici, bulanıklaştırılmış $p_\sigma$ yoğunluğunun skoru boyunca yukarı yönde $\sigma^2$ adım büyüklüğünde belirlenimci tek bir adım atar.

<!--en:03869b06-->
- **Üç eşdeğer parametrelendirme:** Eğitilmiş herhangi bir öngörücü diğer ikisini anında belirler:
  $$\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + \sigma^2 \hat{\mathbf{s}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}(\tilde{\mathbf{x}})$$

<!--en:ee2459a9-->
::: {.slide title="Çözümlü Örnek: Gauss Dağılımlarında Analitik Büzülme"}

<!--en:a112197e-->
[Kapalı Biçimde Tweedie Formülü]{.kicker}

<!--en:c3812658-->
- **James–Stein / Wiener büzülmesi:** $\mathbf{x}_0 \sim \mathcal{N}(\boldsymbol\mu, v\mathbf{I})$ için Tweedie adımı, gürültülü sapmaları sinyal-toplam varyans oranı olan $v/(v + \sigma^2)$ çarpanıyla $\boldsymbol\mu$ mod merkezine doğru büzer.

<!--en:fc440a5e-->
- **Nicel sınama ($v = s^2 = 0.25, \sigma = 0.3$):** Büzülme çarpanı $0.25/0.34 = \mathbf{0.735}$ olup iki boyutlu nokta ortalama karesel hatasını $2\sigma^2 = 0.180$ değerinden $27\%$ azaltarak $0.132$ düzeyine indirir.

<!--en:f2561cf5-->
::: {.slide title="Eğitilmiş Bir Skor MLP Ağıyla Tweedie Adımının Doğrulanması"}

<!--en:63718f6d-->
[Ampirik Doğrulama]{.kicker}

<!--en:336b9541-->
$\sigma = 0.3$ düzeyinde $J_{\mathrm{DSM}}$ üzerinde $2{,}000$ Adam adımı boyunca 2 katmanlı bir MLP (`TimeMLP(128, 2)`) eğitilir ve $20{,}000$ taze test çekilişi üzerinde Tweedie formülü değerlendirilir:

<!--en:ab343583-->
**Skor hatalarının gizli büyütülmesi:** Tam sonsal ortalama üzerindeki fazladan gürültü giderme karesel hatası $\mathbb{E}\|\sigma^2(\hat{\mathbf{s}} - \nabla \log p_\sigma)\|^2 = \sigma^4\,\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$ değeridir. $\sigma^4 = 0.0081$ olduğundan $0.001$ gibi küçücük bir gürültü giderme farkı **$0.06$ büyüklüğünde bir Fisher skor hatasını** gizler.

<!--en:a5894893-->
::: {.slide title="Neden Enerji Yoğunluğu Yerine Skor Öğrenilir?"}

<!--en:14024a29-->
[Bölüşüm Fonksiyonunu Devre Dışı Bırakma]{.kicker}

<!--en:e8c1f945-->
Enerji tabanlı bir model (EBM), skaler bir $E_{\boldsymbol\theta}(\mathbf{x})$ ağı kullanarak $p_{\boldsymbol\theta}(\mathbf{x}) = \exp(-E_{\boldsymbol\theta}(\mathbf{x})) / Z_{\boldsymbol\theta}$ yoğunluğunu tanımlar:

<!--en:9488f6b3-->
- **Hesaplanması güç $Z_{\boldsymbol\theta}$ normalleştiricisi:** Toplam olasılık kütlesinin $1$ olmasını sağlamak tüm $\mathbb{R}^d$ uzayı üzerinde integrasyon gerektirir:
  $$Z_{\boldsymbol\theta} = \int \exp(-E_{\boldsymbol\theta}(\mathbf{x}))\,d\mathbf{x}$$

<!--en:6e5b0f41-->
- **Maliyetli olabilirlik gradyanları:** $\log p_{\boldsymbol\theta}(\mathbf{x})$ ifadesini maksimize etmek $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$ terimini, yani her gradyan adımının içinde pahalı MCMC örneklemesini gerektirir.

<!--en:0617697d-->
- **Skor değişmezliği:** $\log p_{\boldsymbol\theta}(\mathbf{x})$ ifadesinin $\mathbf{x}$ değişkenine göre türevini almak $\log Z_{\boldsymbol\theta}$ terimini tamamen ortadan kaldırır: $\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta}(\mathbf{x}) = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}(\mathbf{x})$.

<!--en:0eefbf5a-->
::: {.slide title="Üç Skor Eşleştirme Amacının Karşılaştırılması"}

<!--en:38e40ada-->
[Fisher Iraksamasından Gürültü Gidermeye]{.kicker}

<!--en:7f0c7fa7-->
- **Tam Fisher ıraksaması $D_{\mathrm{F}}(p, \mathbf{s}_{\boldsymbol\theta}) = \frac{1}{2}\mathbb{E}_p[\|\mathbf{s}_{\boldsymbol\theta} - \nabla\log p\|^2]$:** İdeal amaçtır, ancak gerçek veri skoru $\nabla\log p(\mathbf{x})$ bilinmediği için doğrudan hesaplanamaz.

<!--en:2cc56934-->
- **Açık skor eşleştirme (Hyvärinen, 2005):** Kısmi integrasyonla $\nabla\log p$ terimini ortadan kaldırır, ancak $\nabla \cdot \mathbf{s}_{\boldsymbol\theta}$ Jacobi ıraksaması $O(d)$ geri geçiş gerektirir.

<!--en:8c9e7cba-->
- **Gürültü giderici skor eşleştirme (Vincent, 2011):** Herhangi bir $d$ boyutunda hızlı $O(1)$ gürültü regresyonu geçişi sağlar ve Jacobi izini $\sigma$ ölçeğinde denetlenebilir bir yumuşatma yanlılığıyla takas eder.

<!--en:ce3974ee-->
::: {.slide title="Tek Gürültü Düzeyi İkilemi: Varyans ve Yanlılık"}

<!--en:2f10aa11-->
[σ Seçiminde İstatistiksel Ödünleşim]{.kicker}

<!--en:d3c3c6ee-->
- **Küçük $\sigma$, patlayan hedef varyansı:** $-\boldsymbol\epsilon/\sigma$ koşullu hedefi $\sigma \to 0$ iken $d/\sigma^2 \to \infty$ varyansına sahiptir; tahmin edici varyansını şişirir ve zincirleri yerel modlara hapseder.

<!--en:2adad3df-->
- **Büyük $\sigma$, yumuşatma yanlılığı:** Regresyon iyi koşulludur, ancak $\nabla\log p_\sigma$ keskin temiz skor $\nabla\log p$ değerini düşük tahmin eder (yanlılık $\sigma = 0.05$ düzeyindeki $0.0004$ değerinden $\sigma = 1.0$ düzeyinde $2.6$ değerine tırmanır).

<!--en:2d197043-->
::: {.slide title="Düşük Boyutlu Manifoldların Yakınında Patolojik Gradyanlar"}

<!--en:fa49430c-->
[Küçük σ Değerlerinde Geometrik Çöküş]{.kicker}

<!--en:d6ef6ace-->
- **Eşyönsüz Gauss kalınlaşması:** $\mathbb{R}^2$ içindeki tek boyutlu $x_2 = 0$ doğrusu üzerinde desteklenen veri için teğetsel skor $\partial_{\tilde{x}_1}\log q_\sigma$ büyüklük olarak $O(1)$ mertebesindeyken dik skor $-\tilde{x}_2/\sigma^2$ olur.

<!--en:6b2f9ba6-->
- **Manifold uçurumu tehlikesi:** $\sigma \to 0$ iken bir ağın manifolda teğet $O(1/\sigma)$ gürültüsünün ortalamasını alırken sonsuz diklikte bir normal uçuruma ($-1/\sigma^2$ eğimi) uyum sağlaması gerekir.

<!--en:3d178259-->
::: {.slide title="σ Boyunca Skor Tahmin Hatasının U Eğrisi" layout="tight"}

<!--en:9c65169a-->
[Ampirik Yanlılık–Varyans Taraması]{.kicker}

<!--en:a7878d09-->
$\sigma \in [0.05, 1.0]$ aralığındaki yedi gürültü düzeyinde `TimeMLP` modelleri eğitmek ve temiz skor $\nabla \log p$ karşısındaki Fisher ıraksamalarını değerlendirmek klasik bir U eğrisi ortaya koyar:

<!--en:8d45cc92-->
- **Yanlılık baskın rejim ($\sigma \ge 0.5$):** Her iki eğitim tohumu da analitik yumuşatma yanlılığı eğrisinin yaklaşık $0.1$ yakınında yer alır; ağ $\nabla \log p_\sigma$ skorunu doğru öğrenir ama $p_\sigma \neq p$ olur.

<!--en:c4305295-->
- **Varyans baskın rejim ($\sigma < 0.1$):** Yumuşatma yanlılığı sıfırlanır, ancak $1/\sigma$ hedef gürültüsü test hatasının keskin biçimde geri sıçramasına ve tohumlar arasında büyük ölçüde değişmesine neden olur.

<!--en:faa58119-->
- **Tek düzey en uygun noktası:** Hata $\sigma \approx s/3 \in [0.1, 0.2]$ yakınında (yaklaşık $0.15$–$0.25$ civarında) minimize edilir.

<!--en:060fd76a-->
::: {.slide title="Fisher Iraksaması Neden Mod Ağırlıklarına Kördür?"}

<!--en:6c3b1909-->
[Yerel Skorların Yapısal Sınırı]{.kicker}

<!--en:9e937740-->
Gerçek $\pi = (0.5, 0.3, 0.2)$ karışımımızı eşit ağırlıklı $\pi_{\textrm{eq}} = (1/3, 1/3, 1/3)$ karışımıyla $721 \times 721$ ızgara üzerinde iki boyutlu sayısal integralle karşılaştırılır:

<!--en:7cee7047-->
- **Ağ hatasının dört büyüklük mertebesi altında:** $\sigma = 0$ düzeyinde KL ıraksaması $0.069$ nat iken Fisher ıraksaması yalnızca **$1.5 \times 10^{-5}$** değerindedir (en iyi eğitilmiş MLP ağımızdaki $\ge 0.15$ değerine kıyasla).

<!--en:d594db06-->
- **Nedeni:** Her $k$ modunun içinde $\nabla \log p(\mathbf{x}) \approx (\boldsymbol\mu_k - \mathbf{x})/s^2$ ifadesi $\pi_k$ ağırlığından bağımsızdır; skorlar yalnızca $p(\mathbf{x}) \approx 0$ olan boş vadilerde farklılaşır.

<!--en:3bd2d2ca-->
::: {.slide title="Langevin Dinamiği: Yalnızca Bir Skor Alanıyla Örnekleme"}

<!--en:bf0c0444-->
[Skor Tabanlı MCMC]{.kicker}

<!--en:8a10a542-->
- **Durağanlık güvencesi ve adım şişmesi:** $\mathbf{s} = \nabla\log p$ ile $h \to 0$ iken yukarı yönlü sürüklenme Brown gürültüsünü dengeleyerek $p(\mathbf{x})$ dağılımını değişmez tutar (sonlu $h$ ise varyansı $v/(1 - h/4v)$ değerine şişirir).

<!--en:9f75ce68-->
- **Kramers engel darboğazı:** Modlar arasındaki $\Delta U \approx 10\text{--}12$ natlık bir vadiyi aşmak $\tau \propto e^{\Delta U} \approx 10^6$ adım mertebesinde beklenen süre gerektirir.

<!--en:58752f33-->
::: {.slide title="Tam ve Öğrenilmiş Skor Alanları Üzerinde Langevin Zincirleri"}

<!--en:044dfbc9-->
[Ampirik Karışma Sınaması]{.kicker}

<!--en:d876b96e-->
$\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ dağılımından (mod başına $\approx 1/3$) $2{,}000$ zincir başlatarak beş skor alanı boyunca $2{,}000$ Langevin adımı ($h = 0.05$) çalıştırılır:

<!--en:1e99b2d4-->
::: {.slide title="Tek Düzeyli Örnekleme Çöküşünün Tanısı"}

<!--en:2767482d-->
[Karışma ve Keskinlik]{.kicker}

<!--en:75dc3015-->
- **Tam temiz skor ($\nabla\log p$):** Keskin modlar üretir ($\text{spread} \approx 0.50, \text{strays} = 1\text{--}2\%$), ancak $10\text{--}12$ natlık vadiler zincirleri yaklaşık üçte birlik başlangıç oranlarında hapseder.

<!--en:c5a1b13a-->
- **Geniş bulanık skor ($\nabla\log p_{1.0}$):** Vadileri doldurarak gerçek $[0.5, 0.3, 0.2]$ değerlerine yakın ağırlıkları geri kazanır, ancak mod içi yayılımı iki katına çıkararak $\approx 0.97$ düzeyine taşır ($\text{strays} = 41\text{--}42\%$).

<!--en:bb254374-->
- **Eğitilmiş MLP skorları ($\sigma = 0.3$):** Hâlâ $7\text{--}9$ natlık engellere takılır; modlar arası sürüklenme büyük olasılıkla boş vadilerdeki yaklaşıklama hatalarından kaynaklanır.

<!--en:88f5b598-->
::: {.slide title="Yüksek Boyutlu Gürültü Giderme: Evrişimli Ağlar ve Wiener Filtresi"}

<!--en:3f92be53-->
[784 Boyutlu Giysi Görüntülerine Ölçekleme]{.kicker}

<!--en:ebefc0d0-->
- **Doğrusal altuzay ve eğrisel manifold (Fashion-MNIST üzerinde $\sigma = 0.5$):** En iyi $784 \times 784$ Wiener filtresi her PCA bileşenini $\lambda_i/(\lambda_i + \sigma^2)$ oranında büzer ($\textrm{MSE} = 0.045$); buna karşılık 4 katmanlı evrişimli ağımız doğrusal olmayan giysi manifoldu üzerine izdüşüm yapar ($\textrm{MSE} \approx 0.031$, yani 20 standart hatadan fazla düşüş).

<!--en:eaa50c97-->
- **Tek adımlı gürültü giderme neden üretim değildir:** Yüksek gürültüde $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$, uyumlu giysiler üzerinden ortalama alarak bulanık bir görüntü üretir.

<!--en:44a7f100-->
::: {.slide title="Kavram Kontrolü: Tweedie Formülü ve Gürültü Ölçekleri"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:8e1c2299-->
Üç temel skor eşleştirme hesabı üzerinde sezginizi sınayın:

<!--en:0768e674-->
1. **Gürültüyü skora ve temiz noktaya dönüştürme:** $\sigma = 0.5$ gürültü düzeyinde gürültü öngören bir ağ, gürültülü $\tilde{\mathbf{x}} = (1.0, 1.0)$ girdisi için $\hat{\boldsymbol\epsilon} = (0.6, -0.3)$ çıktısını üretiyor. Buna karşılık gelen $\hat{\mathbf{s}}(\tilde{\mathbf{x}})$ skoru ve Tweedie gürültüsü giderilmiş $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}})$ tahmini nedir?

<!--en:0fa7d9f6-->
2. **Yumuşatma yanlılığını hesaplama:** $s = 0.5$ genişlikli iki boyutlu bir Gauss bileşeni için ($d = 2$), $\sigma = 0.5$ noktasında analitik Fisher yanlılığı olan $\frac{1}{2}\mathbb{E}_p\|\nabla \log p_\sigma - \nabla \log p\|^2$ nedir ve $\sigma \to \infty$ iken hangi limite yaklaşır?

<!--en:2c1fc5a8-->
3. **Tek düzey ödünleşimi:** Neden hiçbir tekil $\sigma$ gürültü düzeyi Langevin dinamiği altında aynı anda hem doğru küresel mod ağırlıklarını hem de keskin yerel örnekleri veremez?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:df93b0f2-->
1. **Skor:** $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma = \mathbf{(-1.2, 0.6)}$. **Gürültüsü giderilmiş nokta:** $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon} = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = (1, 1) - (0.3, -0.15) = \mathbf{(0.7, 1.15)}$.

<!--en:4e961506-->
2. **$\sigma = s = 0.5$ noktasında yanlılık:** $\frac{d\sigma^4}{2s^2(s^2+\sigma^2)^2} = \frac{2(0.0625)}{2(0.25)(0.5)^2} = \mathbf{1.0}$. $\sigma \to \infty$ iken $\nabla \log p_\sigma \to \mathbf{0}$ olduğundan yanlılık tam temiz skor normu olan $d/(2s^2) = \mathbf{4.0}$ değerinde doygunluğa ulaşır.

<!--en:2dd8e481-->
3. Küçük $\sigma$ değerlerinde düşük yoğunluklu vadiler modları birbirinden yalıtır ($D_{\mathrm{F}}$ ağırlıklara kördür ve Kramers kaçışı $\sim 10^6$ adım sürer); büyük $\sigma$ değerlerinde ise vadiler dolar ve zincirler karışır, ancak durağan örnekler geniş $p_\sigma$ yoğunluğunu izler.

<!--en:017ce887-->
::: {.slide title="Özet: Gürültü Giderme, Skorlar ve Tek Düzey Sınırları"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:09fa3c65-->
| Kavram / araç | Matematiksel biçim | Davranış / karmaşıklık | Üretici difüzyondaki rolü |

<!--en:70b09eb8-->
| **En iyi MSE gürültü giderici** | $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ | Temiz noktalar üzerinden sonsal ortalama | Çekişmeli oyunu doğrudan regresyonla değiştirir |

<!--en:d2f73785-->
| **Gürültü giderici skor eşleştirme** | $\frac{1}{2}\mathbb{E}\big[\|\mathbf{s}_{\boldsymbol\theta}(\mathbf{x}_0 + \sigma\boldsymbol\epsilon) + \boldsymbol\epsilon/\sigma\|^2\big]$ | $O(1)$ geri yayılım geçişi; $Z_{\boldsymbol\theta}$ veya Jacobi izi yok | Bulanık marjinal skor olan $\nabla \log p_\sigma(\tilde{\mathbf{x}})$ alanına uyum sağlar |

<!--en:259e8aa8-->
| **Tweedie formülü** | $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ | $\hat{\mathbf{x}}_0$, $\hat{\mathbf{s}}$ ve $\hat{\boldsymbol\epsilon}$ büyüklüklerini bağlayan afin gönderim | Gürültü giderme, gürültü ve skor öngörücülerini birleştirir |

<!--en:d309a924-->
| **Küçük $\sigma$ rejimi** | $-\boldsymbol\epsilon/\sigma$ hedefi, $-1/\sigma^2$ dik eğimi | Kayıp tabanı $\propto d/\sigma^2$; Kramers süresi $\propto e^{\Delta U}$ | Keskin yerel modlar sağlar ama zincirler hapsolur ve ağırlıkları kaçırır |

<!--en:96111313-->
| **Büyük $\sigma$ rejimi** | Bulanık yoğunluk $p_\sigma = p * \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ | Skor yanlılığı $\propto \sigma^4$; mod varyansı $s^2 + \sigma^2$ | Hızlı küresel mod karışması sağlar ama aşırı bulanık örnekler üretir |

<!--en:17cab15e-->
| **Sıradaki konu: §{sec_diffusion-gaussian-paths} yolları** | $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ ($t \in [0, 1]$) | Saf gürültüden ($t=1$) veriye ($t=0$) doğru tavlama yapar | Kaba düzeydeki karışmayı ince düzeydeki keskinlikle birleştirir |
