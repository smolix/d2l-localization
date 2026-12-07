<!--en:124938d3-->
# Stokastik Gradyan Yöntemleri

<!--en:68dc6425-->
Bir sinir ağını eğitmek, kayıp fonksiyonunun tam gradyanını neredeyse hiçbir zaman kullanmaz. Her güncelleme için tüm veri kümesini baştan sona taramak yerine, her adım birkaç yüz örnekten oluşan rastgele bir mini yığın üzerinde gradyan hesaplar. Şimdiye kadarki tüm bölümler tam gradyanları varsaymıştı; orada adım sayısını eğrilik belirler ve dışbükeylik her durağan noktayı küresel bir minimize ediciye dönüştürür. Mini yığın gradyanı ortalama olarak doğru yönü gösterir ama gürültülüdür ve bu gürültü optimizasyonun temel sorusunu bir çalıştırmanın kaç adıma ihtiyaç duyduğundan minimize ediciye ne kadar yaklaşabileceğine çevirir. Bu bölüm gradyan gürültüsünün neye mal olduğunu ve bunun üstesinden nasıl gelebileceğimizi inceler.

<!--en:106f3fd0-->
Olabilecek en basit kayıp bile bu maliyeti gözler önüne serer. Minimize edicisi $0$ olan $f(x) = \tfrac12 x^2$ fonksiyonunu düşünelim ve $\eta = 0.1$ büyüklüğünde sabit adımlar atarken her gradyana birim varyanslı bağımsız gürültü eklediğimizi varsayalım. Tam gradyanlarla her adım $x$ değerini onda bir oranında küçülterek yinelemeyi $0$ noktasına istediğimiz kadar yaklaştırırdı. Gürültülü gradyanlarla ise yineleme hiçbir zaman durulmaz: karesinin ortalaması $0.1/1.9 \approx 0.053$ değerine yakınsar, yani kaç adım atarsak atalım minimize ediciden kabaca $0.23$ uzakta dolaşıp durur. Kaybın ne kadar düşebileceğini üç nicelik belirler: gürültünün büyüklüğü, adım büyüklüğü ve karşılayabileceğimiz adım sayısı.

<!--en:aad476a7-->
İşe bir mini yığın gradyanının gürültüsünü nicelleştirerek başlıyoruz. Ardından ikinci dereceden bir amaç fonksiyonu üzerinde sabit bir adım büyüklüğünün nerede takıldığını ve oraya ulaşmanın kaç adım sürdüğünü hesaplıyoruz. Daha sonra hem dışbükey hem de dışbükey olmayan kayıplarda sabit bir bütçeye göre ayarlanmış sabit bir adımın ulaştığı hatayı sınırlamadan önce, azalan adım büyüklüklerinin bu takılmayı nasıl ortadan kaldırdığını ve $1/k$ çizelgesinin hangi sabiti gerektirdiğini gösteriyoruz. Son olarak, saklanan bir anlık görüntü gradyanı kullanarak sonlu bir eğitim kümesindeki gürültünün nasıl yok edileceğini gösteriyoruz. Bölüm boyunca şu üç temel çıkarımı akılda tutmakta yarar vardır: gürültü tabanı adım büyüklüğüyle orantılıdır, $1/k$ çizelgesi yakınsama hızına ulaşmak için yeterince büyük bir sabite ihtiyaç duyar ve $K$ adımlık sabit bir bütçe $1/\sqrt{K}$ ile orantılı bir adım büyüklüğü gerektirir. Varyans azaltma üzerine olan son alt bölüm ilk okumada atlanabilir.

<!--en:b8c3634a-->
## Mini Yığın Gradyanları

<!--en:3bf0eee5-->
### Tam Gradyanın Maliyeti

<!--en:3712bc78-->
Tipik bir eğitim amacı $n$ örneğin kayıplarının ortalamasını alır:

<!--en:ee182e18-->
burada $f_i$, $i$. örnek üzerindeki kayıp ve $\mathbf{x} \in \mathbb{R}^d$ model parametrelerini tutan vektördür. Gradyanı $\nabla f = \tfrac1n \sum_i \nabla f_i$ de bir ortalama olduğundan, onu hesaplamak $n$ örneğin tamamına dokunur. $n = 10^9$ olduğunda gradyan inişinin tek bir adımı veri kümesi üzerinde tam bir geçiş gerektirir; oysa gradyan inişi tipik olarak binlerce adıma ihtiyaç duyar. Bu bölüm boyunca izlediğimiz ve eğrilikleri $1000$ çarpanıyla ayrılan $\tfrac12(x_1^2 + 1000\,x_2^2)$ örneğinde bile en uygun sabit adım, hatayı milyonda birine indirmek için yaklaşık $7{,}000$ yineleme gerektirir (:numref:`sec_mdl-gradient-based-optimization`). **Stokastik gradyan inişi** (SGD), tam ortalamayı $b$ indisten oluşan rastgele bir $\mathcal{B}$ **mini yığını** üzerindeki ortalamayla değiştirerek bu maliyetten kaçınır:

<!--en:74d18f65-->
Artık her adım $n$ yerine yalnızca $b$ örneği inceler: $10^9$ örnek içinden seçilen $b = 256$ büyüklüğündeki bir mini yığın, tam bir geçişten kabaca dört milyon kat daha ucuzdur. Bu bölüm boyunca $k$ optimize edici adımlarını indisler ve $\eta_k$ adım büyüklüğü $k$ ile değişebilir. Çözümlememizde her adımda, $b$ indisi $\{1, \ldots, n\}$ üzerinde bağımsız ve düzgün dağılmış yeni bir mini yığın çekiyoruz (yerine koyarak örnekleme). Gerçek eğitim döngüleri çoğunlukla veri kümesini karıştırıp yerine koymadan örnekleme yapar; bu da aşağıda türetilen gradyan varyansını $(n-b)/(n-1)$ çarpanıyla çarpar; $b \ll n$ olduğu her durumda bu çarpan bire çok yakındır (:numref:`sec_sgd`).

<!--en:9a7d8915-->
### Yansızlık ve $1/b$ Yasası

<!--en:479aa5c1-->
Bir mini yığın gradyanı ne kadar doğrudur? Kalitesini iki nicelik yakalar: ortalama olarak doğru yönü gösterip göstermediğini söyleyen ortalaması ve gerçek gradyana olan ortalama karesel uzaklığı; bu ikincisine *gürültü gücü* diyoruz. Bu gürültü gücü, kovaryans matrisleriyle ölçüldüğü üzere, tekil örnek gradyanlarının kendi ortalamaları etrafında ne kadar geniş dağıldığına bağlıdır.

<!--en:7cd31abb-->
**Önerme (mini yığın gradyanları yansızdır ve gürültü gücü $\operatorname{tr}\boldsymbol{\Sigma}/b$ değerindedir).** *$\mathbf{x}$ noktasını sabitleyelim ve*

<!--en:d2f03285-->
*düzgün dağılımla çekilen tek bir örnek gradyanının kovaryansı olsun. $\mathcal{B}$ kümesinin $b$ indisi $\{1, \ldots, n\}$ üzerinde bağımsız ve düzgün dağılmışsa:*

<!--en:646b3c13-->
**İspat.** Düzgün dağılımlı tek bir $i$ indisi için $\mathbb{E}[\nabla f_i(\mathbf{x})] = \tfrac1n \sum_i \nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x})$ olur. Dolayısıyla mini yığındaki her terimin ortalaması $\nabla f(\mathbf{x})$ vektörüdür; ortalamaları için de aynısı geçerlidir. $b$ indis bağımsız olduğundan ve her terim $\boldsymbol{\Sigma}$ kovaryansına sahip olduğundan, toplamlarının kovaryansı $b\boldsymbol{\Sigma}$ olur ve $b$'ye bölmek kovaryansı $1/b^2$ ile ölçekleyerek $\boldsymbol{\Sigma}/b$ sonucunu verir. Son olarak, ortalaması sıfır olan herhangi bir rastgele vektörün beklenen norm karesi, kovaryans matrisinin izine eşittir. $\blacksquare$

<!--en:b8659d9e-->
Optimizasyon sırasında $\mathbf{x}$ mevcut $\mathbf{x}_k$ yinelemesidir ve mini yığın geçmiş adımlardan bağımsız olarak çekilir; dolayısıyla her iki özdeşlik de $\mathbf{x}_k$ koşulu altında geçerlidir. Yansızlığın düzgün örneklemeye bağlı olduğuna dikkat edin: bir örnekleyici $i$. örneği $p_i$ olasılıkla çekiyorsa, tahmin ediciyi yansız tutmak için her gradyan $1/(np_i)$ ile yeniden ağırlıklandırılmalıdır.

<!--en:c887a8a8-->
Gürültü gücü $1/b$ gibi azaldığından, karekök ortalama kare (RMS) genliği yalnızca $1/\sqrt{b}$ gibi azalır: gradyan gürültüsünü onda birine indirmek adım başına yüz kat daha fazla örnek gerektirir. Öte yandan gerçek gradyan sinyalinin norm karesi yığın büyüklüğünden bağımsız olarak $\|\nabla f\|^2$ değerindedir. Sinyal ve gürültü, ana metnin *gradyan gürültüsü ölçeği* olarak adlandırdığı (:numref:`sec_batch_size`) $b_{\textrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f\|^2$ yığın büyüklüğünde eşit güce sahiptir; :exref:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl` numaralı alıştırma bunun eğrilik ağırlıklı karşılığını türetir.

<!--en:2f5eeac2-->
Bu gürültünün somut veriler üzerinde ne kadar büyük olduğunu görmek için aşağıdaki adım büyüklüğü deneyinde de yeniden kullanacağımız küçük bir lojistik regresyon problemi kuruyoruz. Problem, standart normal özniteliklere sahip $n = 200$ adet $\mathbf{a}_i \in \mathbb{R}^5$ örneğinden, gerçek ağırlıkları $(1, -2, 1.5, 0, 2)$ olan bir lojistik modelden üretilmiş $y_i \in \{-1, +1\}$ etiketlerinden ve şu düzenlileştirilmiş kayıptan oluşur:

<!--en:dc84b34d-->
İkinci dereceden ceza terimi $f$ fonksiyonunu $\mu \ge 0.1$ ile güçlü dışbükey yapar. $i$. örneğin gradyanı $\nabla f_i(\mathbf{x}) = -y_i s_i \mathbf{a}_i + 0.1\,\mathbf{x}$ olup burada $s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$, modelin yanlış etikete atadığı olasılıktır. Aşağıdaki hücre veri kümesini üretir ve örnek bazındaki $n$ gradyanın tamamını $n \times d$ boyutlu bir matrisin satırları olarak döndüren vektörleştirilmiş bir yardımcı fonksiyonla birlikte kaybı tanımlar.

<!--en:d50682b6-->
Önerme tam olduğundan, benzetim esasen bir sağlamlık kontrolü işlevi görür ve bu problem üzerinde $\operatorname{tr}\boldsymbol{\Sigma}$ değerinin gerçek ölçeğini gösterir. Aşağıda, $\mathbf{x} = \mathbf{0}$ noktasında her büyüklükten $10{,}000$ rastgele mini yığını değerlendiriyor ve deneysel hatayı $\operatorname{tr}\boldsymbol{\Sigma}/b$ ile karşılaştırıyoruz.

<!--en:a4f13276-->
Tek örnekli gürültü gücü $\operatorname{tr}\boldsymbol{\Sigma}$ yaklaşık $1.1$ düzeyindedir ve dört yığın büyüklüğünün tamamında ölçülen hata, birkaç yüzdelik örnekleme dalgalanması içinde $\operatorname{tr}\boldsymbol{\Sigma}/b$ ile örtüşür. Tek bir adımın gürültüsünü öğrendiğimize göre, şimdi bu gürültünün tüm bir optimizasyon çalıştırması boyunca ne yaptığını sorabiliriz.

<!--en:349f11f8-->
### Gürültü Tabanı

<!--en:f875d0eb-->
Gradyan gürültüsü çok sayıda adım boyunca ortalamada birbirini götürür mü, yoksa birikir mi? :numref:`sec_sgd`, SGD'nin bir vadi içinde yerleştiği bulutu ölçmüş ve yarıçapını türetmişti. Burada tüm yörüngeyi kapalı biçimde çözüyoruz; bu çözüm aynı zamanda o buluta ulaşmanın kaç adım sürdüğünü de söyler. En basit durum bile tüm mekanizmayı barındırır: eğriliği $\lambda > 0$ ve minimize edicisi $0$ olan ikinci dereceden bir fonksiyonun tek bir koordinatı, $f(x) = \tfrac12 \lambda x^2$. Stokastik gradyanı, gerçek gradyan $\lambda x_k$ artı $x_k$ verildiğinde ortalaması sıfır ve varyansı $\sigma^2$ olan rastgele $\xi_k$ gürültüsü olarak modelleyelim. Burada $\sigma^2$, $\boldsymbol{\Sigma}/b$ matrisinin bir köşegen elemanı rolünü oynar; dolayısıyla $\sigma^2$ ile orantılı her nicelik $1/b$ gibi ölçeklenir. Tek bir SGD adımı şöyle yazılır:

<!--en:2d999506-->
Her adımda belirlenimci kısım, tıpkı tam gradyan inişinin yaptığı gibi yinelemeyi $\rho$ çarpanıyla minimize ediciye doğru çekerken, stokastik kısım $-\eta\xi_k$ büyüklüğünde rastgele bir tekme vurur. Yinelemenin büyüklüğünü izlemek için ikinci momenti olan $e_k = \mathbb{E}[x_k^2]$ niceliğini takip ediyoruz. Güncellemenin karesini alıp beklenti aldığımızda, $\xi_k$ değişkeninin $x_k$ koşulu altında ortalaması sıfır olduğu için $-2\rho\eta\,\mathbb{E}[x_k \xi_k]$ çapraz terimi sıfırlanır ve geriye şu bağıntı kalır:

<!--en:4ee61622-->
Her adım ikinci momenti $\rho^2$ oranında daraltır ve sisteme $\eta^2\sigma^2$ gücünde taze gürültü ekler. Bu bölümdeki neredeyse her sonuç tek başına bu özyinelemeden okunabilir. Sabit sürücü terimli doğrusal bir özyineleme, $V = \rho^2 V + \eta^2\sigma^2$ koşulunu sağlayan $V$ sabit noktası bulunarak çözülür. Bu sabit nokta denklemini özyinelemeden çıkarmak, $e_k - V$ farkının her adımda $\rho^2$ çarpanıyla küçüldüğünü gösterir ve şu çözümü verir:

<!--en:aea47cfe-->
burada **gürültü tabanı** şöyledir:

<!--en:d78d590b-->
Bu taban adım büyüklüğü ve gürültü varyansıyla doğrusal olarak büyür, eğrilikle ise ters orantılı olarak küçülür. Her iki formül de ikinci dereceden bir fonksiyon üzerinde tam gradyan inişiyle aynı kararlılık tavanı olan $0 < \eta < 2/\lambda$ koşulunu gerektirir; bu sınırın üzerinde ikinci moment gürültü olmasa bile ıraksar.

<!--en:96613c93-->
Yörünge temiz biçimde iki evreye ayrılır. Geçici terim $\rho^{2k}(e_0 - V)$ tıpkı belirlenimci gradyan inişinde olduğu gibi geometrik olarak sönümlenirken, $V$ tabanı tamamen gürültünün bir sonucudur. Minimize ediciden uzakta geçici terim baskındır ve SGD büyük ölçüde gradyan inişi gibi davranır. Minimize ediciye yaklaşıldığında merkeze doğru çeken $\eta\lambda x$ kuvveti zayıflarken rastgele tekmeler aynı $\eta^2\sigma^2$ varyansını korur ve sonunda iki etki $e = V$ düzeyinde dengelenir. O andan sonra yineleme hiçbir zaman yakınsamaz; bunun yerine dağılımı, minimize edicinin etrafında karekök ortalama kare yarıçapı kabaca $\sqrt{\eta\sigma^2/(2\lambda)}$ olan ve $\sqrt{\eta}$ ile ölçeklenen durağan bir **gürültü küresine** yerleşir. :numref:`fig_mdl-opt-sgd-noise-ball`, iki boyutlu ikinci dereceden bir çanak üzerinde her iki evreyi de gösterir.

<!--en:b7a105de-->
![$\eta=0.15$ ve standart sapması $0.6$ olan gradyan gürültüsüyle $\tfrac12\|\mathbf{x}\|^2$ üzerinde gradyan inişi ve sabit adımlı SGD. Tam yığın yolu minimize ediciye yakınsarken, SGD önce gradyan inişi gibi iner ve ardından bir gürültü küresinin içinde dalgalanır. Kesikli çemberler bu adım büyüklüğündeki ve yarı adım büyüklüğündeki gürültü küresini işaretler; dağılımı çevrelemek için koordinat başına karekök ortalama kare uzaklık olan $\sqrt{\eta\sigma^2/(2\lambda)}$ değerinin üç katında çizilen yarıçapları $\sqrt{2}$ çarpanıyla ayrılır.](../img/mdl-opt-sgd-noise-ball.svg)

<!--en:8766c256-->
Uygulamada karesel uzaklıktan ziyade beklenen kayıpla ilgileniriz. $\mathbb{E} f(x_k) = \tfrac12 \lambda e_k$ olduğundan kayıp tabanı şöyledir:

<!--en:cbc1ce30-->
Şaşırtıcı biçimde, küçük adımlar için $\lambda$ eğriliği tamamen sadeleşir: daha yatık bir yön yinelemenin daha uzağa savrulmasına izin verir, ama bu savrulma tam da yatıklığın kayıpta yaptığı indirim oranındadır.

<!--en:016b8601-->
$d$ boyutlu ikinci dereceden bir fonksiyon üzerinde Hesse matrisinin özvektörleri doğrultusundaki koordinatlar, her biri kendi $\lambda_i$ özdeğerine ve $\sigma_i^2$ gürültü varyansına sahip $d$ bağımsız skaler özyineleme kopyasına ayrışır. Toplam beklenen kayıp tabanı bu nedenle $\sum_i \eta\sigma_i^2/(2(2 - \eta\lambda_i))$ toplamıdır. $\sigma_i^2$ değerleri özbazda $\boldsymbol{\Sigma}/b$ matrisinin köşegen elemanları olduğundan toplamları $\operatorname{tr}\boldsymbol{\Sigma}/b$ değerini verir. Her $\eta\lambda_i \ll 1$ olduğunda toplam kayıp tabanı yaklaşık olarak $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$ ifadesine sadeleşir; bu ifade adım büyüklüğüne ve yığın büyüklüğüne yalnızca $\eta/b$ oranı üzerinden bağlıdır. Dolayısıyla adım büyüklüğünü yarıya indirmek ile yığın büyüklüğünü iki katına çıkarmak tabanı aynı çarpanla düşürür; :numref:`sec_batch_size` içindeki büyük yığın öğrenme oranı kurallarının ardındaki eşleşme budur.

<!--en:86ad2857-->
Bir çalıştırma tabanına ne kadar hızlı ulaşır? Giriş örneğinde olduğu gibi $\lambda = \sigma = 1$ alalım; orada $\eta = 0.1$ seçimi $V = 0.053$ üretmişti. Adımı $\eta = 0.3$ değerine çıkarmak tabanı $V = 0.176$ düzeyine (üç kattan biraz fazlaya, $0.088$ kayıp tabanıyla) yükseltir. $x_0 = 3$ ($e_0 = 9$) noktasından başlandığında $e_k - V$ geçici terimi, $\eta = 0.1$ ($\rho^2 = 0.81$) değerinde $36$ adım sonra $V$'nin onda birinin altına inerken $\eta = 0.3$ ($\rho^2 = 0.49$) değerinde yalnızca $9$ adımda bu düzeye iner. Adım büyüklüğünü üçte birine indirmek tabanı kabaca üçte birine düşürür, ancak oraya ulaşmak için dört kat fazla adım ister. Bu bölümün geri kalanındaki her yöntem, hız ile doğruluk arasındaki bu ödünleşimi yönetmenin farklı bir yoludur.

<!--en:639cb270-->
Şimdi bölüm boyunca izlediğimiz $\tfrac12(x_1^2 + 1000\,x_2^2)$ örneğine dönelim ve her adımda $(x_1, 1000\,x_2)$ gradyanının her koordinatına varyansı $\sigma^2 = 1$ olan sıfır ortalamalı bağımsız gürültü ekleyerek gürültüyü doğrudan modelleyelim. İki koordinat $\lambda_1 = 1$ ve $\lambda_2 = 1000$ ile skaler özyinelemeye uyar. Kararlılık tavanı olan $2/1000$ değerinin yarısını alarak $\eta = 1/L = 10^{-3}$ seçelim. Dik koordinatta $\rho_2 = 0$ olur: tek bir adım geçici terimini tamamen siler ve onu $V_2 = 10^{-3}/1000 = 10^{-6}$ tabanına bırakır. Yavaş koordinatta ise $\rho_1 = 0.999$ ve taban $V_1 = 10^{-3}/1.999 = 5.0 \times 10^{-4}$ olur; geçici teriminin binde birine küçülmesi $\log 1000/(-2\log 0.999) \approx 3{,}450$ adım sürer. Toplam kayıp tabanı $7.5 \times 10^{-4}$ olup bunun $2.5 \times 10^{-4}$ kadarı yavaş koordinattan, $5 \times 10^{-4}$ kadarı dik koordinattan gelir. Buradaki ironiye dikkat edin: gradyan inişinin tek adımda sıfırladığı dik koordinat, kayıp tabanının üçte ikisinden sorumludur; çünkü $\eta\lambda_2 = 1$ noktasında kayıp tabanı $\eta\sigma^2/2$ olup küçük adım değeri olan $\eta\sigma^2/4$ düzeyinin iki katıdır. Kötü koşulluluk yatık yönü yavaşlatırken gürültü her iki yönde de kaybı yükseltir.

<!--en:253c1ab5-->
Kapalı biçimli taban formülümüz yalnızca toplamsal gürültülü ikinci dereceden bir fonksiyon için tamdır. Şimdi "tabanın $\eta$ ile orantılı olması" ölçeklenmesinin ikinci dereceden olmayan lojistik kayıpta da geçerli olup olmadığını sınayacak ve azalan adım büyüklüklerinin bu tabanı nasıl delip geçtiğini göreceğiz.

<!--en:86123d71-->
## Adım Büyüklüğü Azaltımı

<!--en:27d5de3d-->
### Robbins–Monro Koşulları

<!--en:f15c05a1-->
Gürültü tabanı $\eta$ ile doğrusal ölçeklendiğinden, minimize ediciye gerçekten ulaşmak adım büyüklüğünü sıfıra doğru küçültmeyi gerektirir. Ne var ki çok hızlı küçültülürse yineleme hedefe varamadan durur: birim büyüklükte gradyanlarla katedilebilecek toplam mesafe $\sum_k \eta_k$ toplamını aşamaz. :citet:`Robbins.Monro.1951` tarafından ortaya konan klasik koşullar her iki gereksinimi birden yakalar:

<!--en:4e2d00f5-->
İlk koşul yinelemenin başlangıç noktasından istenildiği kadar uzağa gidebilmesini güvence altına alırken, ikinci koşul gürültünün eklediği $\sigma^2 \sum_k \eta_k^2$ birikimli varyansını sonlu tutar. $\eta_k = c/k$ çizelgesi her iki koşulu da sağlarken $\eta_k = c/\sqrt{k}$ ve sabit adım yalnızca ilkini sağlar. Varyansı minimize ediciye olan uzaklıkla en fazla karesel büyüyen yansız gradyanlarla birleştiğinde bu iki koşul, güçlü dışbükey herhangi bir kayıp fonksiyonunda SGD'nin minimize ediciye yakınsamasını garanti eder :cite:`Robbins.Monro.1951,Bottou.Curtis.Nocedal.2018`.

<!--en:204d3a0c-->
Skaler ikinci dereceden fonksiyonumuzda ortalama kare anlamında yakınsama aslında daha azıyla yetinir. Özyinelemeyi açmak, ($\eta_k < 2/\lambda$ olmak kaydıyla) $\eta_k \to 0$ ve $\sum_k \eta_k = \infty$ olduğunda $e_k \to 0$ elde edildiğini gösterir; özel olarak $\eta_k = c/\sqrt{k}$ seçimi, yalnızca mevcut adımın anlık tabanını izleyen $e_k \approx c\sigma^2/(2\lambda\sqrt{k})$ davranışını üretir. Daha güçlü olan kareleri toplanabilirlik koşulu, genel teoremin hemen her tekil örnek yörüngesi boyunca yakınsamayı garanti etmek için ihtiyaç duyduğu koşuldur.

<!--en:6d72e248-->
İkinci dereceden olmayan bir amaç fonksiyonu için geriye iki soru kalır: gürültü tabanı hâlâ $\eta$ ile doğrusal ölçeklenir mi ve azalan bir çizelge bu tabanın altına iner mi? Lojistik regresyon problemimiz üzerinde bunu denetlemek için önce $4{,}000$ tam gradyan adımıyla $f^\star$ referans optimumunu hesaplıyor, ardından her adımda $f(\mathbf{x}_k) - f^\star$ alt-optimallik farkını kaydeden bir mini yığın SGD döngüsü tanımlıyoruz.

<!--en:4bd8e5d1-->
İkinci dereceden model güvenilir bir kılavuzsa, sabit adım büyüklüğünü yarıya indirmek SGD'nin takıldığı farkı da yarıya indirmelidir. $b = 8$ ile $\eta = 0.8$ ve $\eta = 0.4$ sabit adımlarının yanı sıra $0.8$ değerinden başlayan $\eta_k = 80/(k + 100) = 0.8/(1 + k/100)$ azalan çizelgesini kullanarak $4{,}000$ adım çalıştırıyoruz. Kod hücresi her çalıştırmanın son $1{,}000$ adımı üzerindeki ortalama farkı yazdırır, aralarındaki oranları raporlar ve log–log eksenlerde $100$ adımlık hareketli ortalamaları çizer.

<!--en:b78def87-->
Sabit adımlı iki çalıştırma da bir tabanda takılır. $\eta = 0.8$ değerinde son $1{,}000$ adımın ortalama farkı $1$ ila $2 \times 10^{-2}$ civarına yerleşir ve adım büyüklüğünü yarıya indirmek bu farkı da kabaca yarıya düşürür: tekrarlanan çalıştırmalarda oran yaklaşık $1.7$ ile $2.8$ arasında dalgalanır ve lojistik kayıp ikinci dereceden olmasa bile ikinci dereceden modelin öngördüğü $2$ çarpanı etrafında merkezlenir. Buna karşılık azalan çizelge, $\eta = 0.8$ tabanının kabaca $20$ ila $90$ kat altında tamamlanır ve log–log grafiğindeki eğrisi mini yığın titreşimlerine rağmen hâlâ aşağı yönlüdür. Başlangıçtaki büyük adımları minimize ediciye olan mesafeyi hızla kapatırken sondaki küçük adımları gürültü küresini daraltır.

<!--en:ae41e77f-->
### $1/k$ Çizelgesindeki Sabit

<!--en:2063355a-->
$\eta_k = c/(k + k_0)$ çizelgesi her $c > 0$ için iki Robbins–Monro koşulunu da sağlar; buradaki $k_0$ kaydırması ilk adımları kararlılık tavanının güvenli biçimde altında tutar. Peki her $c$ seçimi $O(1/k)$ hızına ulaşır mı? Eğriliği $\lambda = \mu$ olan skaler ikinci dereceden model tam yanıtı verir. $t = k + k_0$ yazıldığında ikinci moment özyinelemesi şu biçimi alır:

<!--en:13054f88-->
Burada daralma $1/t$ gibi zayıflarken eklenen gürültü gücü $1/t^2$ gibi düşer. Hangi etkinin baskın çıkacağı kritik biçimde $c$ değerine bağlıdır: $c$ fazla küçükse adım büyüklüğü yinelemenin minimize ediciye doğru daralabildiğinden daha hızlı küçülür; böylece darboğaz gürültü değil, bizzat çizelgenin kendisi haline gelir.

<!--en:3f79e238-->
**Önerme ($1/k$ çizelgesinin sabiti).** *$\mu$ eğrilikli ve $\eta_k = c/(k + k_0)$ adım büyüklüklerine sahip skaler model üzerinde, $2c\mu > 1$ ise $k\, e_k \to A$ olur ve burada*

<!--en:657a49ca-->
*Eğer $2c\mu < 1$ ise $e_k$, $1/k$ hızından kesin olarak daha yavaş biçimde $k^{-2c\mu}$ gibi azalır; $2c\mu = 1$ sınırında ise $\log k / k$ gibi azalır. Her $c > 0$ için $e_k \to 0$ sağlanır.*

<!--en:3bf90d9d-->
Tam ispatı burada atlayarak $A$ sabitini başat terimleri eşleştirerek türetiyor ve diğer iki rejimi sezgisel olarak özetliyoruz; :exref:`ex_mdl-gradient-based-optimization-one-over-k-constant` numaralı alıştırma eşiğin üzerinde tümevarımla, altında ise özyinelemeyi açarak eksiksiz bir ispat sunar.

<!--en:9ad4b89a-->
**Sabitin türetimi.** Asimptotik $e_k \approx A/t$ biçimini deneyelim. Özyinelemenin sol tarafı $A/(t+1) \approx A/t - A/t^2$ olur. Sağ tarafta $(1 - c\mu/t)^2 \approx 1 - 2c\mu/t$ açılımı, $t^{-3}$ mertebesindeki terimlere kadar $A/t - 2c\mu A/t^2 + c^2\sigma^2/t^2$ ifadesini verir. $1/t$ terimleri kendiliğinden eşleşir ve $1/t^2$ katsayılarını eşitlemek $-A = -2c\mu A + c^2\sigma^2$, yani $A(2c\mu - 1) = c^2\sigma^2$ bağıntısını verir. Soldaki ince terime dikkat edin: $t$ adımından $t+1$ adımına ilerlemek $-A/t^2$ katkısı getirir; bu katkı daralma terimiyle aynı mertebededir ve $2c\mu > 1$ eşiğini doğurur. Bu kaymayı göz ardı etmek, her $c > 0$ için yanıltıcı biçimde $A = c\sigma^2/(2\mu)$ öngörürdü.

<!--en:b3e3f3b7-->
**Eşiğin altı (sezgisel özet).** $2c\mu < 1$ olduğunda hem başlangıç hatasının hem de erken dönem gürültüsünün azalma hızını birikimli daralma belirler. $\log(1 - u) \approx -u$ ve $\sum_{j \le t} 1/j \approx \log t$ olduğundan daralmaların çarpımı $\prod_{j}(1 - c\mu/(j + k_0))^2 \approx (k_0/t)^{2c\mu}$ gibi davranır ve $1/t$ hızından daha yavaş azalır. $2c\mu = 1$ sınırında ise $j$. adımda eklenen gürültü $t$. adıma kabaca $c^2\sigma^2/(jt)$ ağırlığıyla ulaşır ve $j$ üzerinden toplamak fazladan $\log k$ çarpanını üretir.

<!--en:945084b5-->
Bu duyarlılığı sayılarla görmek için $\mu = \sigma = 1$ alalım. $c = 1$ seçmek $A = 1$ verir ve özyinelemeyi $e_0 = 1$ ile $k_0 = 10$ değerlerinden başlatıp yürütmek $k = 10^6$ adımında $k\, e_k = 1.0001$ sonucunu üretir. Sabiti iki katına çıkarıp $c = 2$ yapmak katsayıyı yalnızca ılımlı biçimde $A = 4/3$ değerine yükseltir. Eşiğin altına düşmek çok daha yıkıcıdır: $c = 0.25$ seçimi $k = 10^5$ ile $10^6$ arasında $-0.50$ değerinde bir log–log eğimi verirken $c = 0.1$ seçimi yalnızca $-0.20$ eğim verir. $A$ ifadesini $c$ üzerinden minimize etmek en uygun sabit olan $c = 1/\mu$ değerini verir; bu noktada $A = \sigma^2/\mu^2$ ve $e_k \approx \sigma^2/(\mu^2 k)$ olur. Dikkat çekici biçimde, sabit adımlı bir çalıştırmanın yinelemelerinin ortalamasını almak, adım büyüklüğünü hiç azaltmadan tam olarak aynı en uygun sabite ulaşır (:exref:`ex_mdl-stochastic-gradient-methods-iterate-averaging` numaralı alıştırma). $c = 1/(2\mu)$ noktasındaki keskin eşik, $1/k$ çizelgelerini uygulamada kırılgan kılar: en küçük eğrilik $\mu$ nadiren bilinir ve $c$ değerini olduğundan küçük seçmek bizzat yakınsama hızını feda eder. Uygulamadaki öğrenme oranı çizelgelerinin $1/k$ hızından daha yavaş azalmasının başlıca nedenlerinden biri bu kırılganlıktır.

<!--en:8887ac2d-->
Bölüm boyunca izlediğimiz $\tfrac12(x_1^2 + 1000\,x_2^2)$ örneğinde $k_0$ kaydırması ikinci bir güçlük yaratır. Daha ilk adımda kararlılık $c/k_0 < 2/L$, yani $k_0 > cL/2$ koşulunu gerektirir. Dolayısıyla yavaş koordinat için en uygun sabit olan $c = 1/\mu = 1$ değerini seçmek $k_0 > 500$ koşulunu zorunlu kılar. $k_0 = 1000$ ve $\mathbf{x}_0 = (1, 1)$ alındığında, $k = 10^4$ adım sonra yavaş koordinatın geçici terimi başlangıç hatasının hâlâ $(k_0/(k + k_0))^2 \approx 0.008$ kadarını korur ve beklenen kaybı $4.2 \times 10^{-3}$ düzeyinde bırakır; bu değer $7.5 \times 10^{-4}$ sabit adım tabanından beş kattan fazla daha kötüdür. Dik koordinatın dayattığı küçük başlangıç adımları yavaş koordinatı aç bırakır ve koşul sayısı bu kez $k_0$ içinde yeniden karşımıza çıkar.

<!--en:e50c62a9-->
### Tam Özyineleme Altında Çizelge Biçimleri

<!--en:03db2ab2-->
Modern eğitimde $1/k$ azaltımı nadiren kullanılır; bunun yerine uygulayıcılar :numref:`sec_scheduler` içinde sinir ağları üzerinde karşılaştırılan kosinüs azaltımını ve ısınma–sabit–azaltım çizelgesini tercih eder. Derin ağlarda bu çizelgeleri sıralayan genel bir teorem bulunmasa da ikinci dereceden modelimiz, örnekleme yapmadan ve rastgele gürültü olmadan *herhangi bir* çizelgenin beklenen kaybını tam olarak hesaplamamıza olanak tanır. İkinci moment özyinelemesi için daha önce yaptığımız türetim $\eta_k$ değişirken de adım adım geçerli kaldığından doğrudan şu bağıntıyı elde ederiz:

<!--en:83ba5d3f-->
Bu güncellemeyi yinelemek, $K$ adımlık bir bütçe boyunca tam beklenen kayıp eğrisini $K$ çarpma işleminde hesaplar. Aynı $K$ bütçesi üzerinde, :numref:`fig_mdl-opt-schedule-zoo` ile gösterilen dört biçimi karşılaştırıyoruz: sabit $\eta_0$ adımı; yine $\eta_0$ değerinden başlaması için $c = \eta_0 k_0$ seçilmiş $c/(k + k_0)$ biçimindeki $1/k$ çizelgesi; **kosinüs azaltımı** :cite:`Loshchilov.Hutter.2016`; ve bütçenin ilk $80\%$ diliminde $\eta_0$ değerini sabit tutup ardından sıfıra doğrusal olarak inen **ısınma–sabit–azaltım** (WSD) :cite:`Hu.Tu.Han.ea.2024`:

<!--en:f4b96de3-->
Hem kosinüs hem de WSD çizelgesi $\eta_0$ değerinden başlayıp sıfırda biter, ancak kosinüs çizelgesi çalıştırma boyunca sürekli azalırken WSD tüm azaltımı son beşte birlik dilime erteler. İkinci dereceden model daha sıfırıncı adımdan itibaren $\eta_0$ değerinde kararlı olduğu için başlangıçtaki kısa ısınma rampasını (:numref:`subsec_mdl-schedules-warmup` içinde ele alınır) dışarıda bırakıyoruz. WSD, büyük ölçekli ön eğitimde operasyonel bir nedenle popülerdir: sabit platosundaki herhangi bir kontrol noktasından istenen herhangi bir ufka doğru azaltım başlatılabildiğinden toplam bütçenin baştan kesinleştirilmesi gerekmez. İkinci dereceden modelimiz bu esnekliği değil, son beklenen kaybı değerlendirir.

<!--en:f6b32a42-->
![Tek bir $K$ bütçesi üzerinde çizelge biçimleri: sabit, $1/k$ azaltımı ($c/k$ etiketli), kosinüs ve ısınma–sabit–azaltım (WSD); her birinin başındaki kısa doğrusal ısınma aşağıdaki hesaplamada dışarıda bırakılır. Şekil adım büyüklüğü dizilerini çizer; her birinin ikinci dereceden model üzerinde ürettiği beklenen kayıp aşağıda hesaplanır.](../img/mdl-opt-schedule-zoo.svg)

<!--en:0f81b771-->
Bu dört çizelgeden hangisi en düşük son kayba ulaşır? Sayıları çalıştırmadan önce tahmin yürütmeye değer. Aşağıdaki hücre $\lambda = \sigma = 1$, $K = 2000$, $\eta_0 = 0.3$, $x_0 = 3$ ve $1/k$ çizelgesi için $k_0 = 50$ parametreleriyle tam özyinelemeyi çalıştırır; $\mathbb{E} f(x_k)$ eğrisini çizmeden önce bütçenin $80\%$ noktasındaki ve sonundaki beklenen kaybı yazdırır.

<!--en:bdf5ba8a-->
Özyineleme belirlenimci olduğundan sayılar her çalıştırmada bire bir aynıdır. Sabit adım, $9$. adıma gelindiğinde $0.0882$ kayıp tabanının onda birlik komşuluğuna yerleşir ve orada kalır. WSD, azaltım evresi başlayana kadar sabit çalıştırmanın *kendisidir*; dolayısıyla bütçenin $80\%$ noktasında tam olarak aynı tabanda oturur, ardından son $400$ adımı kaybı $14.4$ çarpanıyla $6.1 \times 10^{-3}$ değerine düşürerek tüm kazancını bu evrede sağlar. Kosinüs azaltımı ve $1/k$ azaltımı ise sırasıyla $1.7 \times 10^{-3}$ ve $1.9 \times 10^{-3}$ değerlerinde, yani WSD'nin kabaca üç ila dört kat altında birbirine çok yakın tamamlanır.

<!--en:774ed9a5-->
$1/k$ uç noktası önermemizle yakından örtüşür: burada $c = 0.3 \cdot 50 = 15$ olup $A = 225/29 \approx 7.8$ ve $\mathbb{E} f(x_K) \approx \tfrac12 A/(K + k_0) = 1.9 \times 10^{-3}$ verir. Bu sıralamanın bu ikinci dereceden model parametreleri için tam olduğunu ve sinir ağlarına doğrudan taşınması gerekmediğini unutmayın. İkinci dereceden modelin kendisinde sabit bir plato tutmak son kaybı iyileştirmez: WSD'nin azaltım evresini uzatmak son kaybı monoton biçimde düşürür ve tüm çalıştırmaya yayılan doğrusal bir azaltımda $2.7 \times 10^{-3}$ değerine indirir.

<!--en:70947fb4-->
## Sabit Bütçe İçin Yakınsama Hızları

<!--en:0b9296e6-->
Azalan bir çizelge ucu açık bir çalıştırma için tasarlanır. Oysa uygulamada hesaplama bütçemiz olan $K$ değerini genellikle önceden biliriz; bu da soruyu yeniden çerçeveler: $K$ adım için hangi sabit adım büyüklüğünü seçmeliyiz ve bu seçim ne kadar doğruluk garanti eder? Güçlü dışbükeylik olmadığında geometrik daralma çarpanı ve tam gürültü tabanı yoktur; bu nedenle tam yörüngeler yerine üst sınırlar ispatlarız. Aşağıdaki iki sınır da aynı iki terimli yapıyı paylaşır: $1/(\eta K)$ gibi azalan bir geçici terim artı $\eta$ gibi büyüyen bir gürültü terimi. İkisini dengelemek, :numref:`fig_mdl-opt-budget-tradeoff` içinde gösterildiği üzere $\eta \propto 1/\sqrt{K}$ seçimini verir.

<!--en:c3535668-->
![$D=G=1$ ve iki farklı bütçe için :eqref:`eq_mdl-opt-convex-averaged` ile verilen $D^2/(2\eta K)+\eta G^2/2$ iki terimli sınırının $\eta$ adım büyüklüğüne karşı grafiği. Geçici terim $\eta$ ile düşerken taban onunla birlikte yükselir; toplamları $\eta^\star=D/(G\sqrt{K})$ noktasında $DG/\sqrt{K}$ minimumuna ulaşır, dolayısıyla $100\times$ daha büyük bir bütçe hem en uygun adımı hem de sınırı $10\times$ düşürür.](../img/mdl-opt-budget-tradeoff.svg)

<!--en:fb89b6ef-->
### Dışbükey Kayıplarda Ortalaması Alınmış Yinelemeler

<!--en:2242c28f-->
İlk sınırımız, :numref:`sec_mdl-convexity` içindeki alt gradyan eşitsizliği üzerinden uygulanan dışbükeylik dışında hiçbir koşul gerektirmez: tüm $\mathbf{y}$ noktaları ve her $\mathbf{s} \in \partial f(\mathbf{x})$ alt gradyanı için ($f$ fonksiyonunun türevlenebilir olduğu her yerde $\nabla f(\mathbf{x})$ gradyanına indirgenir) $f(\mathbf{y}) \ge f(\mathbf{x}) + \mathbf{s}^\top(\mathbf{y} - \mathbf{x})$ sağlanır.

<!--en:f2105440-->
**Önerme (dışbükey kayıp üzerinde SGD, ortalaması alınmış yineleme).** *$f$, bir $\mathbf{x}^\star$ minimize edicisine ve $f^\star = f(\mathbf{x}^\star)$ en uygun değerine sahip dışbükey bir fonksiyon olsun. $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$ koşulunu sağlayan bir başlangıç noktasından $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$ yinelemesini çalıştıralım; burada her stokastik gradyan $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] \in \partial f(\mathbf{x}_k)$ ve $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$ koşullarını sağlasın. Bu durumda ortalaması alınmış $\bar{\mathbf{x}}_K = \frac1K \sum_{k=0}^{K-1} \mathbf{x}_k$ yinelemesi şu sınırı sağlar:*

<!--en:eb25d4cd-->
*ve $\eta = D/(G\sqrt{K})$ seçimi $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le DG/\sqrt{K}$ sonucunu verir.*

<!--en:d5458c98-->
**İspat.** Minimize ediciye olan karesel uzaklığı izliyoruz. Tek bir güncellemeyi açmak şu ifadeyi verir:

<!--en:9145b8b2-->
Şimdi $\mathbf{x}_k$ verildiğinde koşullu beklenti alalım. $\mathbf{s}_k = \mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k]$ yazıldığında çapraz terim $-2\eta\, \mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star)$ olur. $\mathbf{y} = \mathbf{x}^\star$ noktasındaki alt gradyan eşitsizliği uyarınca $\mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star) \ge f(\mathbf{x}_k) - f^\star$ sağlanır. Tüm argüman bu adıma dayanır: kayıp farkı büyük olduğunda gradyan $\mathbf{x}^\star$ noktasından olan yer değiştirmeyle hizalanır ve yinelemeyi daha yakına çeker. Son terimi $\eta^2 G^2$ ile üstten sınırlayıp toplam beklentiyi alarak ve $r_k = \mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$ koyarak şu eşitsizliği elde ederiz:

<!--en:8ce85456-->
$k = 0, \ldots, K-1$ üzerinden toplamak uzaklıkları teleskopik biçimde sadeleştirir ve $r_0 - r_K \le r_0 \le D^2$ olduğundan $2\eta \sum_{k<K} \mathbb{E}[f(\mathbf{x}_k) - f^\star] \le D^2 + K\eta^2 G^2$ bulunur. $2\eta K$ değerine bölmek ve dışbükey $f$ fonksiyonuna $f(\bar{\mathbf{x}}_K) \le \frac1K \sum_{k<K} f(\mathbf{x}_k)$ Jensen eşitsizliğini uygulamak :eqref:`eq_mdl-opt-convex-averaged` ile verilen sınırı verir. İki terim $\eta = D/(G\sqrt{K})$ noktasında birbirine eşitlenir ve her biri $DG/(2\sqrt{K})$ değerini alır. $\blacksquare$

<!--en:fb34963d-->
İki terimin anlamı son derece şeffaftır: $D^2/(2\eta K)$, $D$ mesafesini $\eta$ büyüklüğünde $K$ adımda katetmenin geçici maliyetiyken, $\eta G^2/2$ adım başına eklenen gürültü tabanıdır. Dikkat edilirse ispat hiçbir düzgünlük koşulu gerektirmez; dolayısıyla sınır, menteşe kaybı (hinge loss) gibi köşeli ve düzgün olmayan kayıplar için bile geçerlidir. Bütçeyi $100$ ile çarpmak hem en uygun adım büyüklüğünü hem de garanti edilen hatayı $10$ çarpanıyla küçültür. Bu $O(1/\sqrt{K})$ hızı en kötü durumda iyileştirilemez: önermedeki problem sınıfı üzerinde, yalnızca $\mathbb{E}\|\mathbf{g}\|^2 \le G^2$ koşulunu sağlayan yansız stokastik gradyanları gören hiçbir algoritma $DG/\sqrt{K}$ ifadesinin sabit bir katından daha iyisini garanti edemez :cite:`Nemirovski.Yudin.1983`.

<!--en:3cdda828-->
Güçlü dışbükeylik eklemek ölçeklenmeyi kökten değiştirir. Skaler ikinci dereceden modelimizde $K$ bütçesi için en uygun sabit adım $e_K = \Theta(\log K / K)$ hızına ulaşır; çünkü güçlü dışbükeylik geçici terimi $1/(\eta K)$ gibi cebirsel değil, $\rho^{2K}$ gibi geometrik olarak küçültür.

<!--en:77f44c7c-->
İki çekinceyi belirtmekte yarar vardır. Birincisi, önerme *ortalaması alınmış* $\bar{\mathbf{x}}_K$ yinelemesini sınırlar; son yineleme daha zayıf bir sınıra uyar ve bilinen bir bütçe üzerinde son yineleme için en kötü durumda en uygun çizelge sıfıra doğru doğrusal azalır :cite:`Defazio.Cutkosky.Mehta.ea.2023`. İkincisi, $\mathbb{E}\|\mathbf{g}_k\|^2 \le G^2$ varsayımı tüm $\mathbb{R}^d$ üzerinde tanımlı ikinci dereceden bir fonksiyon gibi sınırsız gradyanlı kayıpları dışarıda bırakır; bununla birlikte sınırlı özniteliklere sahip Lipschitz kayıplar için (düzenlileştirilmemiş lojistik regresyon gibi) veya yinelemeler sınırlı bir küme içinde kaldığı sürece geçerlidir. En kötü durum sınırı olduğu için uysal problemlerde tutucu da kalabilir: bir küreye kısıtlanmış lojistik regresyon görevimizde gerçek farkı kabaca bir büyüklük mertebesi kadar abartır.

<!--en:08ae0cc9-->
### Dışbükey Olmayan Kayıplarda Rastgele Yinelemeler

<!--en:3e6e76c0-->
Sinir ağları bizi aynı anda hem dışbükey olmayan kayıplarla *hem de* gürültülü gradyanlarla karşı karşıya bırakır; oysa şimdiye kadarki sonuçlarımız her seferinde tek bir güçlüğü ele aldı. Gradyanı $L$-Lipschitz olan bir $f$ fonksiyonu ($L$-düzgün fonksiyon) için kayıp yüzeyi her yerde $L$ eğrilikli teğet bir parabolün altında kalır:

<!--en:509f5529-->
Tam gradyanlarla ve $\eta = 1/L$ seçimiyle bu ikinci dereceden üst sınır, herhangi bir dışbükeylik varsayımı olmaksızın $\min_{k<K}\|\nabla f(\mathbf{x}_k)\|^2 \le 2L\Delta/K$ sonucunu verir; burada $f^\star$, $f$ için bir alt sınır ve $\Delta = f(\mathbf{x}_0) - f^\star$ başlangıç farkıdır (:numref:`sec_mdl-gradient-based-optimization`). İkinci dereceden bir fonksiyonda gürültülü gradyanlarla ise sabit adım bir gürültü tabanında takılır. :citet:`Ghadimi.Lan.2013` tarafından kanıtlanan teorem bu iki bileşeni bir araya getirir. Her SGD adımını $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$ olarak modelleyelim ve stokastik gradyanın şu koşulları sağladığını varsayalım:

<!--en:21b82625-->
Sözlü olarak ifade edersek stokastik gradyan yansızdır ve gürültü gücü düzgün biçimde $\sigma^2$ ile üstten sınırlıdır. :eqref:`eq_mdl-opt-variance` uyarınca, üst sınır sonlu olduğu sürece bir mini yığın gradyanı $\sigma^2 = \sup_{\mathbf{x}} \operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x})/b$ ile her iki varsayımı da sağlar. Bu üst sınır aşağıdaki sınırlı $\tanh$ modeli için sonludur; ancak gradyan gürültüsünün minimize ediciye olan uzaklıkla büyüdüğü tüm $\mathbb{R}^d$ üzerindeki en küçük kareler probleminde sonsuzdur.

<!--en:05131c66-->
**Önerme (SGD yaklaşık durağan noktalar bulur).** *$f$ fonksiyonu $L$-düzgün ve alttan $f^\star$ ile sınırlı olsun; $\Delta = f(\mathbf{x}_0) - f^\star$ tanımlayalım ve :eqref:`eq_mdl-opt-sgd-oracle` koşullarını sağlayan stokastik gradyanlarla ve $\eta \le 1/L$ sabit adım büyüklüğüyle SGD çalıştıralım. Bu durumda:*

<!--en:987691d9-->
*ve $\eta = \min\bigl(1/L,\ \sqrt{2\Delta/(L\sigma^2 K)}\bigr)$ seçimi, çalıştırmadan bağımsız olarak $\{0, \ldots, K-1\}$ kümesinden düzgün dağılımla çekilen bir $R$ indisi için şu sınırı garanti eder:*

<!--en:1c68af5a-->
**İspat.** $L$-düzgünlük üst sınırını $\mathbf{y} - \mathbf{x} = -\eta\, \mathbf{g}_k$ gerçek adımına uygulayalım:

<!--en:1835e6e4-->
$\mathbf{x}_k$ verildiğinde koşullu beklenti almak aynı anda iki işi başarır: yansızlık ortadaki terimi $-\eta\,\|\nabla f(\mathbf{x}_k)\|^2$ ifadesine dönüştürür ve varyans ayrışımı ikinci dereceden terimi sinyal artı gürültü olarak böler: $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] = \|\nabla f(\mathbf{x}_k)\|^2 + \mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$. Terimleri toplamak şu eşitsizliği verir:

<!--en:e9dbe493-->
Bu, adım başına fazladan bir $\tfrac12 L\eta^2\sigma^2$ varyans cezası içeren standart iniş lemmasıdır. $\eta \le 1/L$ olduğunda $1 - \tfrac{L\eta}{2} \ge \tfrac12$ sağlanır. Toplam beklentiyi alıp $k = 0, \ldots, K-1$ üzerinden topladığımızda kayıplar teleskopik olarak $\mathbb{E}[f(\mathbf{x}_K)] - f(\mathbf{x}_0) \ge -\Delta$ sınırına sadeleşir; her iki tarafı $\eta K/2$ değerine bölmek :eqref:`eq_mdl-opt-ghadimi-lan` ile verilen eşitsizliği verir. Sol taraf, düzgün rastgele bir $R$ indisi için tam olarak $\mathbb{E}[\|\nabla f(\mathbf{x}_R)\|^2]$ beklentisidir. Son olarak dengelenmiş adım büyüklüğü için iki durum vardır. $\sqrt{2\Delta/(L\sigma^2 K)} \le 1/L$ ise :eqref:`eq_mdl-opt-ghadimi-lan` içindeki iki terim birbirine eşittir ve her biri $\sigma\sqrt{2L\Delta/K}$ verir. Aksi halde $\eta = 1/L$ ve $\sigma^2 < 2L\Delta/K$ olur; böylece sınır $2L\Delta/K + \sigma^2 \le 2L\Delta/K + \sigma\sqrt{2L\Delta/K}$ biçimini alır. Her iki durum da :eqref:`eq_mdl-opt-ghadimi-lan-balanced` ile üstten sınırlanır. $\blacksquare$

<!--en:29cba9ab-->
$\sigma = 0$ olduğunda ikinci terim kaybolur ve $2L\Delta/K$ belirlenimci hızını geri kazanırız. Gürültü varken ve bütçe $K > 2L\Delta/\sigma^2$ (yani $\eta < 1/L$) olacak kadar büyük olduğunda gürültü terimi baskın çıkar ve yalnızca $K^{-1/2}$ hızıyla azalır. Örneğin $L = \Delta = \sigma = 1$ ve $K = 10^4$ için dengelenmiş adım $\eta \approx 0.014$ olur ve sınır $2 \times 10^{-4} + 0.028$ biçimini alır; yani gürültü terimi belirlenimci terimden $140$ kat daha büyüktür. Bu sınırın gradyan normunun *karesini* kontrol ettiğine de dikkat edin: bütçeyi $100$ ile çarpmak $\mathbb{E}\|\nabla f\|^2$ değerini $10$ çarpanıyla azaltır; yani bizzat gradyan normunu $10$ çarpanıyla küçültmek $10^4$ kat daha fazla adım gerektirir. Gradyan tahmin edicisi yanlıysa ispattan fazladan bir iç çarpım sağ çıkar ve $K$ büyüdükçe hiçbir zaman sıfırlanmayan sabit bir taban ekler (:exref:`ex_mdl-stochastic-gradient-methods-biased-estimators` numaralı alıştırma).

<!--en:a36a82af-->
Teorem neden en iyi yineleme yerine *rastgele* bir $\mathbf{x}_R$ yinelemesi döndürür? Tam gradyanlarla her adımda $\|\nabla f(\mathbf{x}_k)\|$ değerini gözlemleriz ve doğrudan en küçük gradyanlı yinelemeyi seçebiliriz. Stokastik gradyanlarla ise gerçek gradyan normu algoritmadan gizlidir; düzgün rastgele bir $R$ indisi seçmek gerçekleştirilebilir bir kuraldır ve :eqref:`eq_mdl-opt-ghadimi-lan` içindeki zaman ortalaması tam olarak bu yinelemenin beklenen gradyan norm karesine eşittir.

<!--en:0bbf68e5-->
Dışbükey durumla karşılaştırıldığında iki şey değişir: kayıp farkı yerine gradyan normunun karesini sınırlarız ve ortalama yerine rastgele bir yinelemede değerlendirme yaparız. Dışbükeylik olmadan durağan bir noktanın küresel minimize edici olması gerekmediğinden, birinci mertebe bir yöntemin belgeleyebileceği tek şey gradyanın küçüklüğüdür. Dışbükey sınır gibi bu $K^{-1/2}$ hızı da yalnızca :eqref:`eq_mdl-opt-sgd-oracle` koşullarını sağlayan stokastik gradyanlara erişebilen herhangi bir yöntem için en kötü durumda en uygundur :cite:`Arjevani.Carmon.Duchi.ea.2023`.

<!--en:54e7bbe8-->
### Tek Bir $\tanh$ Nöronu Üzerinde Yakınsama Hızı

<!--en:26448d82-->
Önerme bir üst sınır olduğundan, bir deney bu hızın sıkı olduğunu kanıtlayamaz; yalnızca gerçek çalıştırmaların $K^{-1/2}$ tavanına göre nasıl davrandığını denetleyebilir. Aşağıda, küçük bir dışbükey olmayan problem üzerinde (beş boyutta $n = 64$ gürültülü örneğe en küçük karelerle tek bir $\tanh$ nöronu uydurma) hem rastgele yineleme ölçütünü hem de en iyi yinelemeyi ölçüyoruz:

<!--en:24085b56-->
Her bileşen düzgün ve sınırlıdır, ancak büyük argümanlarda $\tanh$ yatay platolarda doyuma ulaştığı için hiçbiri dışbükey değildir. Aşağıdaki hücre veriyi oluşturur ve `X` matrisinin her satırındaki parametre vektörü için tam gradyanı hesaplayan vektörleştirilmiş bir yardımcı fonksiyon tanımlar.

<!--en:83c756c9-->
Teoremin $\eta = 0.5/\sqrt{K}$ ölçeklemesini kullanarak $K \in \{125, 500, 2000, 8000\}$ bütçeleri için tek örnekli SGD çalıştırıyor ve `X` matrisinin satırları olarak paralel biçimde $20$ bağımsız çalıştırma yürütüyoruz. Hücre her bütçe için çalıştırma boyunca $\|\nabla f(\mathbf{x}_k)\|^2$ değerinin hem ortalamasını (rastgele yineleme ölçütü) hem de minimumunu (en iyi yineleme) kaydeder, $K$'ye karşı log–log eğimlerini yazdırır ve rastgele yineleme eğrisini $-1/2$ referans eğiminin yanında çizer.

<!--en:c2182db9-->
Bütçedeki $64$ katlık artış boyunca rastgele yineleme ölçütü yaklaşık $12$ çarpanıyla (çalıştırmalar arasında tipik olarak $9$ ile $16$ arasında) düşer; bu da $-0.6$ civarında bir log–log eğimine karşılık gelir. Beklendiği üzere bu değer teoremin $-1/2$ üst sınırından biraz daha diktir. En iyi yineleme çok daha hızlı, $-1$ civarında veya daha dik bir eğimle düşer; ancak yukarıda belirtildiği gibi yalnızca gürültülü gradyanları gören bir algoritmanın onu tespit etme yolu yoktur.

<!--en:57adbd24-->
## Varyans Azaltma

<!--en:50a04b06-->
### Kontrol Değişkenleri

<!--en:44a8c81e-->
Adım büyüklüğünü azaltmak $\eta$ değerini küçülterek gürültü tabanını ortadan kaldırır, ama bunu ancak ilerlemeyi cebirsel bir hıza yavaşlatarak başarır. Amaç fonksiyonu $n$ örnek üzerinden *sonlu* bir toplam olduğunda ikinci bir seçenek vardır: bizzat gradyan gürültüsünün kendisini yok etmek. Minimize edici $\mathbf{x}^\star$ noktasında tam gradyan sıfırlanır, oysa tekil örnek gradyanları $\nabla f_i(\mathbf{x}^\star)$ genellikle sıfırlanmaz ve sabit adım büyüklüğünün sürekli içeri pompaladığı gürültü tam olarak bu sıfırdan farklı bileşen gradyanlarıdır.

<!--en:4502628c-->
Önemli bir rejim hiçbir müdahaleye ihtiyaç duymaz. Bir model eğitim kümesini aradeğerliyorsa (yani her bir örneği sıfır kayıpla tam uyduruyorsa), minimize edicide her $\nabla f_i(\mathbf{x}^\star)$ sıfırlanır ve güçlü dışbükey bir amaç üzerinde sabit adımlı SGD hiçbir gürültü tabanı olmaksızın doğrusal yakınsar (:exref:`ex_mdl-stochastic-gradient-methods-interpolation` numaralı alıştırma). Büyük sinir ağları çoğunlukla eğitim kümelerini aradeğerler; bu durum, sabit adımlı SGD'nin bu ağlarda toplamsal gürültü tabanının öngördüğünden neden çok daha iyi sonuç verdiğini açıklamaya yardımcı olur.

<!--en:ed1bdd42-->
Bileşen gradyanları $\mathbf{x}^\star$ noktasında sıfırlanmadığında varyanslarını doğrudan sadeleştirmemiz gerekir. Standart bir Monte Carlo tekniği bunu şöyle yapar: gürültülü $\nabla f_i(\mathbf{x})$ tahmin edicisinden tam ortalamasını bildiğimiz ilişkili bir rastgele değişkeni çıkarır ve o ortalamayı geri ekleriz. Böyle bir düzeltmeye **kontrol değişkeni** (control variate) denir; politika gradyanlarındaki taban çizgisinde (:numref:`sec_baselines`) onunla yeniden karşılaşacağız. Sonlu bir toplamda doğal bir kontrol değişkeni, aynı örneğin kaydedilmiş bir $\tilde{\mathbf{x}}$ anlık görüntüsünde hesaplanan $\nabla f_i(\tilde{\mathbf{x}})$ gradyanıdır; bunun tüm $i$ indisleri üzerindeki ortalaması, veri kümesi üzerinden geçiş başına bir kez hesaplanan $\nabla f(\tilde{\mathbf{x}})$ tam gradyanıdır. Bu yapı **SVRG** (stokastik varyansı azaltılmış gradyan) tahmin edicisini verir :cite:`Johnson.Zhang.2013`:

<!--en:006d52a0-->
Sözlü olarak SVRG, anlık görüntüdeki tam gradyandan başlar ve onu tek bir örneğin gradyanının $\tilde{\mathbf{x}}$ ile $\mathbf{x}$ arasında ne kadar değiştiğine göre düzeltir. Düzgün dağılımla çekilen bir $i$ indisi için tahmin edici yansız kalır:

<!--en:f2883d79-->
buna karşılık yineleme ve anlık görüntü birbirine yakınsadıkça varyansı sıfıra küçülür.

<!--en:5381b9e7-->
**Önerme (SVRG varyansı anlık görüntüye olan uzaklıkla sınırlıdır).** *Her $f_i$ bileşeni $L_i$-Lipschitz gradyana sahipse ve $L_{\max} = \max_i L_i$ ise, düzgün dağılımla çekilen bir $i$ indisi için:*

<!--en:5a05afbe-->
**İspat.** Sol taraf, ortalaması $\nabla f(\mathbf{x}) - \nabla f(\tilde{\mathbf{x}})$ olan $\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}})$ rastgele vektörünün varyansıdır. Herhangi bir rastgele vektörün varyansı en fazla ikinci momentine eşit olduğundan ilk eşitsizlik hemen elde edilir. İkinci momentin her terimine $L_i$-Lipschitz sınırını uygulamak ikinci eşitsizliği verir. $\blacksquare$

<!--en:7fa77dc6-->
Gürültü gücü $\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$ büyüklüğünün bir katıyla sınırlı olduğundan, hem $\mathbf{x}$ hem de $\tilde{\mathbf{x}}$ vektörleri $\mathbf{x}^\star$ noktasına yaklaştıkça kendiliğinden sıfırlanır ve sabit adım büyüklüğünde bile gürültü tabanını ortadan kaldırır. Sezgisel olarak, aynı örneği birbirine yakın iki noktada değerlendirmek neredeyse özdeş gürültü paylaşan gradyanlar üretir; farklarını almak paylaşılan bu gürültüyü yok ederken gradyandaki küçük gerçek değişimi korur.

<!--en:3214065c-->
### SVRG ve SAGA

<!--en:3c760daa-->
:eqref:`eq_mdl-opt-svrg-variance` ile verilen sınırın küçülmeye devam etmesi için anlık görüntünün belirli aralıklarla yinelemeye yetişmesi gerekir; ancak her adımda tam gradyanı yeniden hesaplamak stokastik optimizasyonun amacını boşa çıkarırdı. SVRG bunu dönemler halinde çalışarak çözer. Her dönemin başında mevcut yinelemeyi $\tilde{\mathbf{x}}$ anlık görüntüsü olarak kaydeder ve $\nabla f(\tilde{\mathbf{x}})$ tam gradyanını hesaplar. Ardından taze rastgele indislerle $m$ adet $\mathbf{x} \leftarrow \mathbf{x} - \eta\, \tilde{\mathbf{g}}_i(\mathbf{x})$ iç güncellemesi yapar ve son iç yinelemeyi bir sonraki anlık görüntü olarak atar. Dolayısıyla bir dönem $n + 2m$ örnek gradyanı değerlendirmesine mal olur. :citet:`Johnson.Zhang.2013` (Teorem 1), her $f_i$ bileşeni $L_{\max}$-Lipschitz gradyanlı dışbükey, $f$ fonksiyonu $\mu$-güçlü dışbükey, $\eta < 1/(4L_{\max})$ ve $m$ dönem başına daralma çarpanını birin altına indirecek kadar büyükse $\mathbb{E}[f(\tilde{\mathbf{x}})] - f^\star$ beklenen alt-optimalliğinin dönem sayısıyla geometrik olarak azaldığını ispatlar. (Teorem bir sonraki anlık görüntü olarak rastgele bir iç yinelemeyi seçer; bizim gerçekleştirimimiz uygulamada benzer davranan son yinelemeyi kullanır.)

<!--en:6153c599-->
SVRG yöntemini, $f_i(\mathbf{x}) = \tfrac12(\mathbf{a}_i^\top\mathbf{x} - y_i)^2 + \tfrac{0.1}{2}\|\mathbf{x}\|^2$, $n = 300$ örnek ve $d = 12$ parametreli güçlü dışbükey bir sonlu toplam olan ridge regresyonu üzerinde sınıyoruz. Tam minimize edicisi normal denklemleri çözer ve her bileşen gradyanı $L_i = \|\mathbf{a}_i\|^2 + 0.1$ ile $L_i$-Lipschitz özelliğindedir. Aşağıdaki hücre veriyi üretir, bileşen gradyanları ile tam gradyanı tanımlar ve $L_{\max}$ değerini $1/(4L_{\max})$ kuramsal adım büyüklüğü tavanıyla birlikte yazdırır.

<!--en:99ec77a2-->
Verinin rastgele çekilişleri boyunca $L_{\max}$ tipik olarak $25$ ile $40$ arasında yer alır; bu da teoremin $1/(4L_{\max})$ adım büyüklüğü tavanını kabaca $0.006$ ile $0.01$ arasına koyar.

<!--en:d800ba14-->
Ardından her biri $3n$ örnek gradyanı değerlendirmesine mal olan $12$ dönem boyunca, aynı $\eta = 0.02$ sabit adım büyüklüğünde (teorem sınırının iki katından fazla) SVRG ($m = n$) ile tek örnekli SGD'yi karşılaştırıyoruz. Ayrıca SGD üzerinde daha önceki ikinci dereceden taban formülümüzü de sınıyoruz: durağan durumdaki kayıp farkı, Hesse matrisinin özvektörleri üzerinden $\eta\sigma_i^2/(2(2 - \eta\lambda_i))$ toplamına eşit olmalıdır; burada $\sigma_i^2$, $\mathbf{x}^\star$ noktasındaki örnek gradyanlarının $i$. özvektör doğrultusundaki varyansıdır.

<!--en:8c40b589-->
SGD başlangıçta hızla düşer ve ardından tam da taban formülümüzün öngördüğü yerde, birkaç çarpı $10^{-2}$ düzeyinde platoya oturur. Çalıştırmalar boyunca ölçülen plato, öngörünün kabaca $10\%$ altı ile $40\%$ üstü arasına düşer; çoğunlukla biraz üzerinde kalır çünkü formül gradyan varyansını yalnızca $\mathbf{x}^\star$ noktasında değerlendirirken örnek gradyanları minimize ediciden uzakta biraz daha fazla yayılır. SVRG ise geriden başlayıp çok önde bitirir. İlk döneminin (başlangıç noktasına demirlenmiş yalnızca $n$ iç adım atar) ardından farkı hâlâ SGD'nin üzerindedir. Ancak $2$. dönemden itibaren dönem başına kabaca sekiz çarpanıyla (çalıştırmalar arasında beş ile on üç arasında) küçülerek $12$. dönemde $10^{-13}$ ila $10^{-8}$ düzeyine ulaşır. Üstelik bu doğrusal yakınsamayı teorem sınırının iki katından büyük bir adım büyüklüğünde başararak kuramsal adım koşulunun gerek değil yeter koşul olduğunu gösterir. Bu başarının ardındaki üç varsayımı unutmayın: sonlu bir toplam, üzerinde birden fazla geçiş ve doğrusal hız için güçlü dışbükeylik. Her örneğin yalnızca bir kez görüldüğü akan veride anlık görüntüsü alınacak sonlu bir toplam yoktur.

<!--en:25b7e2e5-->
**SAGA** :cite:`Defazio.Bach.Lacoste-Julien.2014`, anlık görüntüyü her örnek için hesaplanan en son gradyanı saklayan bir $\mathbf{t}_1, \ldots, \mathbf{t}_n$ tablosuyla değiştirerek dönemsel tam geçişlerden tamamen kaçınır. Her adımda $\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n\sum_j \mathbf{t}_j$ tahmin edicisini kurar ve ardından $\mathbf{t}_i$ kaydının üzerine $\nabla f_i(\mathbf{x})$ yazar. SAGA $n \times d$ sayı saklama bedeli karşılığında (genelleştirilmiş doğrusal modellerde örnek başına yalnızca tek bir skaler; bkz. :exref:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop` numaralı alıştırma) adım başına yalnızca bir yeni örnek gradyanı hesaplar.

<!--en:41a6b8c6-->
Ne yazık ki derin sinir ağlarında ne SVRG ne de SAGA tutarlı kazançlar sağlayabilir: kayıp yüzeyi hızla kaydığında veya veri artırma her geçişte her örneği değiştirdiğinde kontrol değişkeni çabucak bayatlar. Öte yandan kötü koşullu vadiden bu yana ikinci bir kısıt da peşimizi bırakmadı: bu bölümdeki her yöntem tüm koordinatlara tek bir küresel adım büyüklüğü uyguluyor ve bölüm örneğimizdeki en dik yönün $\eta$ adımını $2/1000$ ile sınırlamasına yol açıyor. Bir sonraki bölümde her koordinatın gözlemlediği gradyanlardan kendi adım büyüklüğünü uyarlamasına izin vererek bu darboğazı ortadan kaldıracağız.

<!--en:30ac03ff-->
## Özet

<!--en:c8f63e5d-->
$b$ büyüklüğündeki bir mini yığın gradyanı, gürültü gücü $\operatorname{tr}\boldsymbol{\Sigma}/b$ olan yansız bir $\nabla f$ tahmin edicisidir. İkinci dereceden bir fonksiyon üzerinde sabit $\eta$ adım büyüklüğü, her koordinatın ikinci momentini $(1 - \eta\lambda)^2$ hızıyla geometrik olarak $\eta\sigma^2/(\lambda(2 - \eta\lambda))$ gürültü tabanına indirir ve koordinat başına $\eta\sigma^2/(2(2 - \eta\lambda))$ kayıp tabanları boyutlar boyunca toplanır. Taban $\eta$ ile doğrusal büyürken geçici terim daha büyük $\eta$ değerlerinde daha hızlı küçüldüğünden hiçbir sabit adım minimize ediciye ulaşamaz ve bu bölümdeki her teknik bu ödünleşimi yönetir. Robbins–Monro çizelgesi tabanı ortadan kaldırır; $\eta_k = c/k$ seçimi ancak $c > 1/(2\mu)$ olduğunda $O(1/k)$ hızına ulaşır. $K$ adımlık sabit bir bütçe üzerinde $\eta \propto 1/\sqrt{K}$ sabit adımı, dışbükey kayıplarda ortalaması alınmış yineleme için $DG/\sqrt{K}$ sınırını, düzgün dışbükey olmayan kayıplarda ise rastgele bir yinelemedeki beklenen gradyan norm karesi için $O(\sigma\sqrt{L\Delta/K})$ hızını garanti eder. Son olarak sonlu bir toplam üzerinde SVRG kontrol değişkeni yansız kalır ve varyansı en fazla $L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$ olur; böylece güçlü dışbükey problemlerde sabit adım büyüklüğünün doğrusal yakınsamasına olanak tanır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:00e82327-->
1. [code] **Gürültü ölçeği ve kritik yığın büyüklüğü.** ● Tek bir mini yığın adımı kaybı ne kadar düşürür ve bu kazanç $b$ büyüklüğüne nasıl bağlıdır? $\mathbf{g} = \nabla f(\mathbf{x})$ ve $\mathbf{H} = \nabla^2 f(\mathbf{x})$ yazın ve :eqref:`eq_mdl-opt-minibatch` ile verilen $\mathbf{x} - \eta\,\hat{\mathbf{g}}_b$ adımından sonraki kaybı $\mathbf{x}$ noktasındaki ikinci mertebe Taylor açılımıyla yaklaşık olarak ifade edin. Çözümleme :citet:`McCandlish.Kaplan.Amodei.ea.2018` çalışmasını izler.
    1. :eqref:`eq_mdl-opt-variance` ispatında kurulan $\hat{\mathbf{g}}_b$ kovaryansı $\boldsymbol{\Sigma}/b$ ifadesini kullanarak adımdan sonraki beklenen kaybın
       $\eta_{\textrm{opt}}(b) = \eta_{\max} / (1 + B_{\textrm{noise}}/b)$
       ile minimize edildiğini ve beklenen iyileşmenin $\Delta_{\max} / (1 + B_{\textrm{noise}}/b)$ olduğunu gösterin; burada

       $$
       \eta_{\max} = \frac{\|\mathbf{g}\|^2}{\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       \Delta_{\max} = \frac{\|\mathbf{g}\|^4}{2\,\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       B_{\textrm{noise}} = \frac{\operatorname{tr}(\mathbf{H} \boldsymbol{\Sigma})}{\mathbf{g}^\top \mathbf{H} \mathbf{g}}.
       $$

    1. :citet:`Goyal.Dollar.Girshick.ea.2017` tarafından önerilen doğrusal ölçekleme kuralı $\eta$ değerini $b$ ile aynı çarpanla çarpar. Bu kural hangi yığın büyüklükleri için $\eta_{\textrm{opt}}(b)$ ifadesinden çıkar? $b \gg B_{\textrm{noise}}$ bölgesine geçildiğinde daha büyük bir yığın adım başına ne kazandırır?
    1. $\mathbf{H}$ birim matrisle orantılı olduğunda $B_{\textrm{noise}}$, metindeki gradyan gürültüsü ölçeği $b_{\textrm{noise}}$ olan $B_{\textrm{simple}} = \operatorname{tr}\boldsymbol{\Sigma} / \|\mathbf{g}\|^2$ ifadesine indirgenir. `example_grads` fonksiyonunu ve $s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$ olmak üzere $\mathbf{H}(\mathbf{x}) = \frac1n \sum_i s_i(1 - s_i)\,\mathbf{a}_i \mathbf{a}_i^\top + 0.1\,\mathbf{I}$ Hesse matrisini kullanarak bu bölümdeki lojistik regresyon problemi için $\mathbf{x} = \mathbf{0}$ noktasında ve $\eta = 0.5$ ile $5$, $10$ ve $20$ tam gradyan adımından sonra $B_{\textrm{simple}}$ ile $B_{\textrm{noise}}$ değerlerini hesaplayın. Yinelemeler optimuma yaklaştıkça gürültü ölçeği nasıl değişir? $B_{\textrm{noise}}$ niceliğini (b) şıkkındaki iki rejimi ayıran kritik yığın büyüklüğü olarak ele alın. Bir eğitim çalıştırması boyunca yığın büyüklüğü nasıl değişmelidir?
   :exlabel:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl`

<!--en:a4e9acd2-->
1. [code] **$1/k$ çizelgesindeki sabit.** ●● Metin, :eqref:`eq_mdl-opt-one-over-k-constant` içindeki $A$ sabitini başat mertebede bulmuştu. Bu alıştırma sonucu titiz bir ispata kavuşturur ve bölüm örneğine taşır.
    1. $t = k + k_0$ olsun ve $a > 1$, $q > 0$, $u_k \ge 0$ ve $k_0 \ge a$ olmak üzere tüm $k \ge 0$ için $u_{k+1} \le (1 - a/t)\, u_k + q/t^2$ sağlandığını varsayın. $\nu = \max\{q/(a - 1),\ k_0 u_0\}$ ile $u_k \le \nu/(k + k_0)$ olduğunu tümevarımla ispatlayın. (İpucu: $1 - a/t \ge 0$ ve $1/t - 1/t^2 \le 1/(t + 1)$.)
    1. Lemmayı $e_{k+1} = (1 - c\mu/t)^2 e_k + c^2\sigma^2/t^2$ özyinelemesine uygulayın. $t \ge k_0$ için $(1 - c\mu/t)^2 \le 1 - (2c\mu - (c\mu)^2/k_0)/t$ olduğunu, dolayısıyla $k_0$ yeterince büyük seçildiğinde her $2c\mu > 1$ için $e_k = O(1/k)$ elde edildiğini gösterin. $a$ ve $q$ niceliklerini belirleyin ve $k_0 \to \infty$ iken $q/(a - 1) \to A$ olduğunu gösterin.
    1. $2c\mu < 1$ için $\prod_{j<k}(1 - c\mu/(j + k_0))^2$ çarpımından ve açılmış gürültü toplamından $e_k = \Theta(k^{-2c\mu})$ olduğunu gösterin.
    1. $c \in \{0.1, 0.25, 0.5, 1, 2\}$ için $\mu = \sigma = 1$, $k_0 = 10$ ve $e_0 = 1$ alarak özyinelemeyi $k = 10^6$ adımına kadar çalıştırın. $k = 10^5$ ile $10^6$ arasındaki log–log eğimini ve $10^6$ adımındaki $k\, e_k$ değerini raporlayın. Hangisi daha ağır bedel ödetir: $A$ sabitini minimize eden değerin iki katı bir sabit mi, yoksa yarısı mı?
    1. Koordinat başına birim gürültülü $\tfrac12(x_1^2 + 1000\,x_2^2)$ bölüm örneğinde ilk adımda kararlılık $c/k_0 < 2/1000$ koşulunu zorunlu kılar. $c = 1/\mu = 1$, $k_0 = 1000$, $\mathbf{x}_0 = (1, 1)$ ve $K = 10^4$ alın. İki koordinatlı özyinelemeyle beklenen kaybı hesaplayın (yaklaşık $4.2 \times 10^{-3}$ çıkar) ve bunu $\eta = 10^{-3}$ sabit adımıyla ($7.5 \times 10^{-4}$) ve aynı $\eta_0$ değerinden başlayan kosinüs azaltımıyla ($1.0 \times 10^{-4}$) karşılaştırın. $1/k$ azaltımı hangi koordinatı aç bırakır ve koşul sayısı neden $k_0$ içinde yeniden ortaya çıkar?
   :exlabel:`ex_mdl-gradient-based-optimization-one-over-k-constant`

<!--en:113e341b-->
1. [code] **SVRG iç döngüsü ve SAGA.** SVRG hücresinde raporlanan $12$ dönemin ardındaki bütçe olan $36n = 10{,}800$ örnek gradyanı değerlendirmesi bütçesiyle bu bölümün ridge verisini ve `component_grad`, `full_grad_sum` ile `objective` fonksiyonlarını kullanın. Her çalıştırmayı dönem başına bir kez denetleyerek farkı $10^{-10}$ altına indirmek için ihtiyaç duyduğu değerlendirme sayısıyla ölçün.
    1. İç döngü $m$ adım çalışsın (böylece bir dönem $n + 2m$ değerlendirmeye mal olur) ve $\eta \in \{0.01, 0.02\}$ değerlerinde $m \in \{10, 30, 75, 300, 1200\}$ kümesini tarayın. Her adım büyüklüğünde hangi $m$ en iyisidir? Anlık görüntü gradyanının maliyetini zamana yaymak ile kontrol değişkeninin bayatlamasına izin vermek arasındaki ödünleşimi ve en iyi $m$ değerinin neden $\eta$ ile kaydığını açıklayın.
    1. SAGA yöntemini gerçekleştirin: $\mathbf{x}_0$ noktasında $n$ değerlendirmeyle doldurulan, her örneğin en son gradyanını tutan bir tablo saklayın ve $\mathbf{t}_i$, $i$. örneğin tablo kaydı olmak üzere tahmin edici olarak $\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n \sum_j \mathbf{t}_j$ ifadesini kullanın. Her iki adım büyüklüğünde de SAGA'yı en iyi SVRG çalıştırmasıyla karşılaştırın. Bu problem için tablo kaç sayı tutar ve örnek başına yalnızca $\mathbf{a}_i^\top\mathbf{x} - y_i$ skalerini saklasaydınız kaç sayı yeterli olurdu?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`

<!--en:2fa32718-->
1. **Yanlı gradyan tahmin edicileri.** ● :eqref:`eq_mdl-opt-sgd-oracle` içindeki varyans sınırını (bu kez koşullu ortalama etrafında ölçülerek) koruyun, ancak yansızlık koşulunu $\|\boldsymbol{\delta}_k\| \le \delta$ olmak üzere $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k$ ile değiştirin.
    1. $\eta \le 1/L$ için :eqref:`eq_mdl-opt-ghadimi-lan` ispatını yeniden yapın ve şu sınırı gösterin:

       $$\frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\left[\|\nabla f(\mathbf{x}_k)\|^2\right] \;\le\; \frac{2\Delta}{\eta K} + L\eta\sigma^2 + \delta^2.$$

       $\tfrac{L\eta^2}{2}\|\nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k\|^2$ terimini açmadan önce üzerinde $L\eta \le 1$ eşitsizliğini kullanın.
    1. $\delta^2$ teriminin kaldırılamayacağını gösterin: $\sigma = 0$ ile SGD'nin $|f'|^2 = \delta^2$ olan bir noktaya yakınsadığı tek boyutlu bir $f$ ve sabit bir yanlılık örneği verin.
    1. Yerine koymadan düzgün dağılımla çekilen tek bir mini yığın yine de tam gradyanın yansız bir tahmin edicisidir. Aşağıdaki tahmin edicilerden hangileri bu anlamda yanlıdır: her dönemde her örneği taze bir rastgele sırayla tam bir kez ziyaret eden rastgele yeniden karıştırmanın (:numref:`sec_sgd`) bir adımındaki örnek gradyanı; sabit bir maksimum norma kırpılmış stokastik gradyan; eşzamansız eğitimde olduğu gibi $\tau$ adım önceki yinelemede değerlendirilen gradyan?
   :exlabel:`ex_mdl-stochastic-gradient-methods-biased-estimators`

<!--en:e19e5fb3-->
1. [code] **Yineleme ortalaması.** ● :citet:`Polyak.Juditsky.1992`, yavaş azalan veya sabit adımlı bir çalıştırmanın yinelemelerinin ortalamasını almanın mümkün olan en iyi sabite ulaştığını gösterir. Durağan dağılımında başlatılan ve sabit adımı $\eta \in (0, 2/\lambda)$ olan skaler modeli ele alın.
    1. $\textrm{Cov}(x_j, x_k) = V\rho^{|j - k|}$ olduğunu gösterin.
    1. $\bar{x}_K = \frac1K \sum_{k<K} x_k$ ortalamasının $\mathbb{E}[\bar{x}_K^2] = \frac{V}{K}\cdot\frac{1 + \rho}{1 - \rho} - O(K^{-2})$ sağladığını ve böyle her $\eta$ için $V(1 + \rho)/(1 - \rho) = \sigma^2/\lambda^2$ olduğunu gösterin: başat mertebede ortalaması alınmış yineleme adım büyüklüğüne bağlı değildir.
    1. $\lambda = \sigma = 1$ ile $\eta = 0.3$ ve $\eta = 0.1$ değerlerinde $K = 2000$ ve $4{,}000$ çalıştırmalı benzetimle bunu denetleyin. Son yinelemenin $0.18$ ve $0.053$ tabanlarına karşılık her iki durumda da $\mathbb{E}[\bar{x}_K^2] \approx 5 \times 10^{-4}$ bulmalısınız.
    1. Bunun yerine $x_0 = 3$ noktasından başlandığında ortalama, geçici terimi hatırlar. Bunun $\mathbb{E}[\bar{x}_K^2]$ değerine katkısının yaklaşık $(x_0/(\eta\lambda K))^2$ olduğunu gösterin ve ne zaman çalıştırmanın yalnızca ikinci yarısının ortalamasını almanın daha iyi olduğuna karar verin.
    1. Sabiti $A = \sigma^2/\mu^2$ olan en iyi $1/k$ çizelgesiyle karşılaştırın. $\sigma^2/(\mu^2 K)$ hızına giden bu iki yoldan her biri neyi bilmeyi gerektirir?
   :exlabel:`ex_mdl-stochastic-gradient-methods-iterate-averaging`

<!--en:7e4cfcab-->
1. [code] **Aradeğerleme ve doğrusal yakınsama.** ●● Her $f_i$ bileşeninin $L_i$-Lipschitz gradyanlı dışbükey, $f$ fonksiyonunun $\mu$-güçlü dışbükey olduğunu ve bir modelin her eğitim örneğini tam olarak uydurduğu durumda olduğu gibi her $f_i$ bileşeninin aynı $\mathbf{x}^\star$ noktasında minimize edildiğini varsayın. Çözümleme :citet:`Vaswani.Bach.Schmidt.2019` çalışmasını izler.
    1. $\mathbb{E}_i\|\nabla f_i(\mathbf{x})\|^2 \le 2L_{\max}(f(\mathbf{x}) - f^\star)$ olduğunu gösterin. (İpucu: $\mathbf{x}^\star$ noktasında minimize edilen dışbükey ve $L$-düzgün bir $h$ fonksiyonu $\|\nabla h(\mathbf{x})\|^2 \le 2L(h(\mathbf{x}) - h(\mathbf{x}^\star))$ eşitsizliğini sağlar.)
    1. Sabit $\eta \le 1/L_{\max}$ ile tek örnekli SGD'nin $\mathbb{E}\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2 \le (1 - \eta\mu)\,\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$ sağladığını, yani hiçbir taban olmaksızın doğrusal yakınsadığını çıkarın. Bu durumda $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ nedir?
    1. Bunu $n = 50$ örnek ve $d = 100$ parametre, $\eta = 1/L_{\max}$ ve $\mathbf{x}_0 = \mathbf{0}$ ile en küçük kareler üzerinde denetleyin. Yinelemeler, $f$ fonksiyonunun güçlü dışbükey olduğu $\mathbf{A}$ satır uzayında kalır; dolayısıyla orada (b) şıkkı geçerlidir. Hem tutarlı etiketlerle hem de standart sapması $0.5$ olan gürültüyle bozulmuş etiketlerle farkın doğrusal düştüğünü gösterin ve gürültünün burada neden önem taşımadığını açıklayın.
    1. Deneyi $n = 200$ ve $d = 100$ ile tekrarlayın. Şimdi gürültülü etiketler tabanı geri getirir. Neden?
   :exlabel:`ex_mdl-stochastic-gradient-methods-interpolation`

<!--en:f363d5b5-->
[Tartışmalar](https://d2l.discourse.group/t/36859)

<!--en:a462aad3-->
Stokastik Gradyan Yöntemleri<br>**mini yığın varyansı · durağan gürültü tabanı · Robbins–Monro azaltımı · sabit bütçe hızları · varyans azaltma**

<!--en:d371db32-->
::: {.slide title="Mini Yığın Gürültüsü Optimizasyon Sorusunu Neden Değiştirir?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:ce6c5c4d-->
$n = 10^9$ örnek üzerinde bir temel model eğitirken $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$ tam gradyanı hiçbir zaman hesaplanmaz:

<!--en:0284c14c-->
- **Tam gradyanların maliyeti:** $\tfrac12(x_1^2 + 1000\,x_2^2)$ üzerinde altı basamak doğruluğa ulaşmak $\approx 7{,}000$ tam yığın adımı, yani $7 \times 10^{12}$ örnek değerlendirmesi gerektirir.

<!--en:e6d49404-->
- **Mini yığın kestirmesi:** $b = 256$ büyüklüğünde rastgele bir $\mathcal{B}$ mini yığını üzerinde ortalama almak adım başına kabaca $4 \times 10^6$ kat daha ucuzdur ve ortalama olarak doğru yönü gösterir.

<!--en:e5ddccb6-->
- **Gradyan gürültüsünün bedeli:** Birim varyanslı gradyan gürültüsü ve $\eta = 0.1$ sabit adımıyla $f(x) = \tfrac12 x^2$ üzerinde yineleme hiçbir zaman $x^\star = 0$ noktasına yakınsamaz.

<!--en:2312c6a9-->
- Bunun yerine karesinin ortalaması $\mathbb{E}[x_k^2] \to \frac{0.1}{1.9} \approx 0.053$ düzeyine yerleşir ve minimumdan $\approx 0.23$ uzaklıkta sonsuza dek dolaşır.

<!--en:09729137-->
Gradyan gürültüsü temel soruyu bir optimize edicinin *kaç adıma* ihtiyaç duyduğundan, verilen bir adım büyüklüğü ve bütçeyle *minimuma ne kadar yaklaşabileceğine* kaydırır.

<!--en:c40a7d86-->
::: {.slide title="Mini Yığın Gradyanları ve 1/b Varyans Yasası"}

<!--en:6c734e16-->
[Mini Yığın İstatistikleri]{.kicker}

<!--en:32a924db-->
Örnek başına kovaryansı $\boldsymbol{\Sigma}$ olan $b$ bağımsız örnek gradyanı için $\hat{\mathbf{g}}_b(\mathbf{x}) = \frac{1}{b}\sum_{i \in \mathcal{B}}\nabla f_i(\mathbf{x})$ mini yığın ortalaması yansızdır ve varyansı şöyledir:

<!--en:73030be0-->
- **Karekök genlik yasası:** RMS gürültü genliği $1/\sqrt{b}$ hızıyla düşer; dolayısıyla gürültüyü $10\times$ azaltmak $100\times$ daha büyük yığınlar gerektirir.

<!--en:b8f12646-->
- **Gradyan gürültüsü ölçeği:** Sinyal ve gürültü $b_{\mathrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f(\mathbf{x})\|^2$ noktasında eşit güce sahiptir.

<!--en:742f5caa-->
::: {.slide title="1/b Gürültü Yasasının Deneysel Doğrulanması"}

<!--en:6c734e16-2-->
[Mini Yığın İstatistikleri]{.kicker}

<!--en:5d112051-->
$\mathbf{x} = \mathbf{0}$ noktasında değerlendirilen $\ell_2$ düzenlileştirmeli lojistik regresyonda ($n = 200$ örnek, $d = 5$ öznitelik), tek örnekli gürültü gücü $\operatorname{tr}\boldsymbol{\Sigma} \approx 1.1$ düzeyindedir ve büyüklük başına $10{,}000$ rastgele mini yığın tüm ölçeklerde $\operatorname{tr}\boldsymbol{\Sigma}/b$ yasasıyla örtüşür:

<!--en:59e01eb8-->
Yerine koymadan örnekleme (standart dönem karıştırması) bu varyansı $(n - b)/(n - 1)$ sonlu anakütle çarpanıyla çarpar; bu çarpan $b \ll n$ olduğunda yaklaşık $1$ değerindedir.

<!--en:7c59f2d0-->
::: {.slide title="Gradyan Gürültüsü Altında Tam İkinci Moment Özyinelemesi"}

<!--en:ee17cedc-->
[Gürültü Tabanı]{.kicker}

<!--en:93bb3ed2-->
Gürültülü gradyanı $g_k = \lambda x_k + \xi_k$ ($\mathbb{E}[\xi_k \mid x_k] = 0, \mathbb{E}[\xi_k^2 \mid x_k] = \sigma^2$) olan $f(x) = \tfrac12\lambda x^2$ skaler kipinde $e_k = \mathbb{E}[x_k^2]$ ikinci momenti ($\rho = 1 - \eta\lambda$ olmak üzere) şu bağıntıya uyar:

<!--en:e775cb25-->
- **Dik gürültü eklenmesi:** $\mathbb{E}[x_k\xi_k] = 0$ çapraz terimi yinelenmiş beklenti özelliğiyle sıfırlanır.

<!--en:58698df9-->
- **Fiziksel denge:** Her adım mevcut varyansı $\rho^2$ oranında daraltırken sisteme $\eta^2\sigma^2$ gücünde taze gürültü ekler.

<!--en:895d9304-->
::: {.slide title="Kapalı Biçimli Yörünge ve Durağan Gürültü Küresi"}

<!--en:ee17cedc-2-->
[Gürültü Tabanı]{.kicker}

<!--en:2a555e82-->
$0 < \eta < 2/\lambda$ ($|\rho| < 1$) olduğunda, $e_{k+1} = \rho^2 e_k + \eta^2\sigma^2$ doğrusal yinelemesinin $V = \rho^2 V + \eta^2\sigma^2$ koşulunu sağlayan tek bir durağan sabit noktası vardır:

<!--en:fc29bf0b-->
- **Durağan gürültü tabanı:**
  $$V = \frac{\eta^2\sigma^2}{1 - \rho^2} = \frac{\eta\,\sigma^2}{\lambda(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$

<!--en:d55cb483-->
- **İki evreli dinamik:** Belirlenimci $\rho^{2k}(e_0 - V)$ geçici terimi geometrik olarak sönümlenerek RMS yarıçapı $\sqrt{V} \propto \sqrt{\eta}$ olan durağan bir **gürültü küresine** yerleşir.

<!--en:413c96fb-->
::: {.slide title="Toplamsal Kayıp Tabanları ve Doğrusal Yığın Büyüklüğü Ölçeklenmesi"}

<!--en:ee17cedc-3-->
[Gürültü Tabanı]{.kicker}

<!--en:dc11521d-->
Derin öğrenmede parametre uzaklığından ziyade $\mathbb{E}[f(\mathbf{x}_k)] - f^\star$ beklenen alt-optimallik farkıyla ilgileniriz:

<!--en:eab309cc-->
- **Kayıp tabanında eğriliğin sadeleşmesi:** $f(x) = \tfrac12\lambda x^2$ skaler kipinde $V$ değerini $\tfrac12\lambda$ ile çarpmak, küçük adım rejiminde ($\eta\lambda \ll 1$) $\lambda$ terimini sadeleştirir:
  $$\mathbb{E}[f(x_\infty)] = \tfrac12\lambda V = \frac{\eta\,\sigma^2}{2(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{4}$$
  Daha yatık yönler yinelemenin daha uzağa savrulmasına ($\propto 1/\lambda$) izin verir; ancak yatıklık kaybı da tam aynı çarpanla ($\propto \lambda$) indirger.

<!--en:e409ef6b-->
- **$d$ özkip üzerinden toplama:** Mini yığın kovaryansı $\boldsymbol{\Sigma}/b$ olan $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ üzerinde kip varyanslarının toplamı $\sum_{i=1}^d \sigma_i^2 = \operatorname{tr}\boldsymbol{\Sigma}/b$ olduğundan toplam beklenen kayıp tabanı şöyledir:
  $$\mathbb{E}[f(\mathbf{x}_\infty)] = \sum_{i=1}^d \frac{\eta\,\sigma_i^2}{2(2 - \eta\lambda_i)} \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}}{4b}$$

<!--en:8d130fd2-->
- **Doğrusal ölçekleme kuralı:** Taban $(\eta, b)$ ikilisine yalnızca $\eta/b$ oranı üzerinden bağlı olduğundan, $b$ yığın büyüklüğünü iki katına çıkarmak ile $\eta$ öğrenme oranını yarıya indirmek gürültü tabanını tam olarak aynı çarpanla düşürür.

<!--en:e1e2f17c-->
::: {.slide title="κ = 1000 Vadisinde Hız ve Doğruluk"}

<!--en:44c0ed7b-->
[Ortak Denektaşı]{.kicker}

<!--en:e5afd9ac-->
$\eta = 1/L = 10^{-3}$ ve birim gürültü ($\sigma_1^2 = \sigma_2^2 = 1$) altında $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ üzerinde:

<!--en:13ffae0c-->
- **Yatık kip ($\lambda_1 = 1$):** $\rho_1 = 0.999$ çarpanıyla daralır; geçici teriminin $\tfrac12\lambda_1 V_1 = 2.5 \times 10^{-4}$ ($33\%$) tabanına inmesi $\approx 3{,}450$ adım sürer.

<!--en:0a75a11d-->
- **Dik kip ($\lambda_2 = 1000$):** $1$ adımda daralır ($\rho_2 = 0$), ancak $2 - \eta\lambda_2 = 1$ olduğundan toplam $7.5 \times 10^{-4}$ kayıp tabanına $\tfrac12\lambda_2 V_2 = 5.0 \times 10^{-4}$ ($67\%$ pay) katkıda bulunur.

<!--en:97154522-->
::: {.slide title="Tabanı Aşma: Robbins–Monro Koşulları"}

<!--en:b4e3c4d2-->
[Adım Büyüklüğü Azaltımı]{.kicker}

<!--en:63b1de23-->
Sabit adımlı gürültü tabanını aşmak için $\eta_k \to 0$ azalan çizelgesi iki seriyi dengelemelidir:

<!--en:6dfdf5d9-->
- **Sonsuz erişim ($\sum \eta_k = \infty$):** Yinelemenin $\mathbf{x}^\star$ noktasına ulaşmak üzere $\mathbf{x}_0$ başlangıcından istenildiği kadar uzağa gidebilmesini sağlar.

<!--en:1fafee8b-->
- **Sonlu birikimli gürültü ($\sum \eta_k^2 < \infty$):** Toplam eklenen $\sigma^2\sum \eta_k^2$ varyansının sonlu kalmasını sağlar ($\eta_k = c/(k + k_0)$ seçimiyle sağlanır).

<!--en:8825d460-->
::: {.slide title="Lojistik Regresyonda Sabit Adımlar ve 1/k Azaltımı"}

<!--en:b4e3c4d2-2-->
[Adım Büyüklüğü Azaltımı]{.kicker}

<!--en:4fcddd80-->
$\ell_2$ düzenlileştirmeli lojistik regresyon ölçütümüzde ($n = 200, d = 5, b = 8$), $\eta = 0.8$ ve $\eta = 0.4$ sabit adımlarını $\eta_k = 0.8 / (1 + k/100)$ azalan çizelgesiyle karşılaştırılır:

<!--en:580c606e-->
- Sabit adımı $0.8$ değerinden $0.4$ değerine yarıya indirmek asimptotik kayıp platosunu yarıya düşürür (ikinci dereceden olmayan bir amaçta $V \propto \eta$ bağıntısını doğrular); buna karşılık $1/k$ çizelgesi $20\times$–$90\times$ daha aşağı iner ve düşmeye devam eder.

<!--en:b3c76e56-->
::: {.slide title="c/k Çizelgesinde c Sabiti Neden Kritiktir?"}

<!--en:b4e3c4d2-3-->
[Adım Büyüklüğü Azaltımı]{.kicker}

<!--en:a5256da1-->
İkinci moment özyinelemesinde $\eta_k = c/t$ ($t = k + k_0$) yerine konulduğunda şu ifade elde edilir:

<!--en:042f1b7d-->
- **Kritik eşik ($2c\mu > 1$):** $e_k \approx A/t$ eşleştirmesi $A = \frac{c^2\sigma^2}{2c\mu - 1}$ verir ve bu sabit $c^\star = 1/\mu$ seçiminde minimize edilerek $e_k \approx \frac{\sigma^2}{\mu^2 k}$ hızına ulaşır.

<!--en:7270ed55-->
- **Yıkıcı yavaşlama ($2c\mu < 1$):** Adımlar yinelemenin daralabildiğinden daha hızlı küçülür ve yakınsama hızını $\Theta(k^{-2c\mu})$ mertebesine düşürür.

<!--en:2f44c245-->
::: {.slide title="1/k Çizelgelerinin Duyarlılığı ve Koşul Sayısı"}

<!--en:b4e3c4d2-4-->
[Adım Büyüklüğü Azaltımı]{.kicker}

<!--en:2632880f-->
$2c\mu > 1$ eşiği, ham $1/k$ azaltımının derin öğrenmede neden kırılgan olduğunu ve modern iş akışlarının neden daha yavaş azalan çizelgeleri ya da yineleme ortalamasını tercih ettiğini açıklar:

<!--en:c29bfdf7-->
- **En uygun sabit $c^\star = 1/\mu$:** $A(c) = \frac{c^2\sigma^2}{2c\mu - 1}$ ifadesini $c > \frac{1}{2\mu}$ üzerinde minimize etmek $c^\star = \frac{1}{\mu}$ değerini seçer ve $e_k \approx \frac{\sigma^2}{\mu^2 k}$ minimaks hızına ulaşır.

<!--en:565d2ec2-->
- **Asimetrik duyarlılık:** $c$ değerini iki kat büyük seçmek ($c = 2/\mu$) $A$ sabitini yalnızca $33\%$ artırırken ($A = \frac{4}{3}\frac{\sigma^2}{\mu^2}$), $c$ değerini dört kat küçük seçmek ($c = 1/(4\mu)$) üssü $O(k^{-1})$ mertebesinden $O(k^{-1/2})$ mertebesine bozar.

<!--en:bb1d19ed-->
- **Kötü koşulluluğun $k_0$ üzerinden geri dönüşü:** $\tfrac12(x_1^2 + 1000\,x_2^2)$ üzerinde yatık kip için $c = 1/\mu = 1$ seçerken dik kip için $\eta_0 = c/k_0 < 2/L = 2/1000$ kararlılığını korumak $k_0 > 500$ değerini zorunlu kılar ve yatık kipi erken ilerlemeden mahrum bırakır.

<!--en:1b54064e-->
::: {.slide title="Modern Çizelge Biçimleri: Kosinüs ve WSD"}

<!--en:11d04aca-->
[Uygulamalı Çizelgeler]{.kicker}

<!--en:1020a938-->
$\eta_0$ temel öğrenme oranından başlayan $K$ adımlık sabit bir eğitim ufkunda, modern ön eğitim başlangıçta büyük kalan ve $k = K$ noktasında düzgün biçimde sıfıra inen çizelgeleri tercih eder:

<!--en:126fc50f-->
- **Kosinüs azaltımı:**
  $$\eta_k^{\mathrm{cos}} = \tfrac12\eta_0\left(1 + \cos\frac{\pi k}{K}\right)$$

<!--en:175ff53d-->
- **Isınma–sabit–azaltım (WSD):** Bütçenin $80\%$ diliminde $\eta_0$ değerini sabit tutar, ardından son $20\%$ diliminde doğrusal olarak azaltır; böylece platodaki kontrol noktaları istenen herhangi bir $K$ ufkuna dallandırılabilir.

<!--en:2cfdde8d-->
::: {.slide title="Tam Özyineleme ile Çizelge Biçimlerini Sıralama"}

<!--en:11d04aca-2-->
[Uygulamalı Çizelgeler]{.kicker}

<!--en:8e43cead-->
$e_{k+1} = (1 - \eta_k\lambda)^2 e_k + \eta_k^2\sigma^2$ bağıntısı zamana bağlı herhangi bir $\eta_k$ dizisi için adım adım geçerli olduğundan, $K = 2000$ adım boyunca $\mathbb{E}[f(x_k)] = \tfrac12\lambda e_k$ tam beklenen kayıp eğrisini sıfır örnekleme gürültüsüyle hesaplayabiliriz:

<!--en:99c47225-->
- WSD ilk $1{,}600$ adım boyunca sabit adım tabanında ($0.0882$) oturur, ardından $400$ adımlık doğrusal soğuma evresinde $14.4\times$ düşer; kosinüs ve $c/(k+k_0)$ çizelgeleri ise sürekli azalarak $\approx 1.8 \times 10^{-3}$ düzeyine ulaşır.

<!--en:8216e6dd-->
::: {.slide title="Sabit Hesaplama Bütçeleri: Geçici Evre ve Gürültü Dengesi"}

<!--en:c0824b57-->
[Sabit Bütçe Hızları]{.kicker}

<!--en:e25f4053-->
Hesaplama bütçesi $K$ önceden sabitlendiğinde ve $\mu = 0$ olduğunda (güçlü dışbükeylik yokken), son hatayı hangi sabit $\eta$ öğrenme oranı minimize eder?

<!--en:b3b02a38-->
- **Evrensel iki terimli sınır yapısı:**
  $$\text{Error}(K, \eta) \le \underbrace{\frac{\text{Initial Gap}}{\eta K}}_{\text{transient progress}} + \underbrace{\eta \cdot (\text{Noise Scale})}_{\text{stationary noise floor}}$$

<!--en:f510a72e-->
- **En uygun bütçe ölçeklemesi:** Birbiriyle yarışan iki terimi eşitlemek her zaman $\eta^\star \propto 1/\sqrt{K}$ seçimini verir ve toplamda $O(1/\sqrt{K})$ yakınsama hızı sağlar.

<!--en:966e63b1-->
::: {.slide title="Dışbükey SGD İçin O(1/√K) Hızının İspatı"}

<!--en:071badcc-->
[Dışbükey Bütçe İspatı]{.kicker}

<!--en:0cf0e045-->
$\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$ ve $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$ koşulları altında dışbükey $f$ için uzaklık açılımını teleskopik olarak toplamak ve $\bar{\mathbf{x}}_K = \frac{1}{K}\sum_{k=0}^{K-1}\mathbf{x}_k$ ortalamasına Jensen eşitsizliğini uygulamak şu sınırı verir:

<!--en:57187788-->
- **Minimaks bütçe adımı:** $\eta^\star = \frac{D}{G\sqrt{K}}$ seçimi iki terimi eşitler ve düzgünlük gerektirmeden $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$ sınırına ulaşır.

<!--en:16621c28-->
::: {.slide title="Dışbükey Olmayan SGD: Ghadimi–Lan Durağanlık Sınırı"}

<!--en:6c18aace-->
[Dışbükey Olmayan Bütçe İspatı]{.kicker}

<!--en:1b191a1e-->
Dışbükey olmayan sinir ağları için $f$ fonksiyonunun $\Delta = f(\mathbf{x}_0) - f^\star$ ile $L$-düzgün olduğunu ve stokastik gradyanların $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k)$ ile $\mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \sigma^2$ koşullarını sağladığı varsayılsın:

<!--en:ce00f77f-->
- **Adım 1: stokastik iniş lemması:** $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$ güncellemesini $L$-düzgünlük ikinci dereceden üst sınırına yerleştirin ve $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$ bağıntısını kullanın:
  $$\mathbb{E}\big[f(\mathbf{x}_{k+1}) \mid \mathbf{x}_k\big] \le f(\mathbf{x}_k) - \eta\left(1 - \frac{L\eta}{2}\right)\|\nabla f(\mathbf{x}_k)\|^2 + \frac{L\eta^2\sigma^2}{2}$$

<!--en:3c3d4e79-->
- **Adım 2: $\eta \le 1/L$ için teleskopik toplam ($1 - L\eta/2 \ge \tfrac12$):** $k = 0, \ldots, K-1$ üzerinden toplayıp $\eta K / 2$ değerine bölmek ortalama gradyan norm karesini sınırlar:
  $$\frac{1}{K}\sum_{k=0}^{K-1}\mathbb{E}\big[\|\nabla f(\mathbf{x}_k)\|^2\big] \le \frac{2\Delta}{\eta K} + L\eta\sigma^2$$

<!--en:58446edf-->
::: {.slide title="En Uygun Dışbükey Olmayan Adım ve Örneklem Karmaşıklığı"}

<!--en:6c18aace-2-->
[Dışbükey Olmayan Bütçe İspatı]{.kicker}

<!--en:1a805b41-->
$\eta^\star = \min\!\big(\frac{1}{L}, \sqrt{\frac{2\Delta}{L\sigma^2 K}}\big)$ adım büyüklüğüyle düzgün rastgele çekilen bir $\mathbf{x}_R$ ($R \sim \mathrm{Uniform}\{0, \ldots, K-1\}$) yinelemesini döndürmek şu garantiyi verir:

<!--en:f8f93e0b-->
- **Neden rastgele durdurma?** SGD en iyi yinelemeyi seçmek için tam $\|\nabla f(\mathbf{x}_k)\|$ değerini gözlemleyemez; bu nedenle $R$ indisini örneklemek ortalamayı bir beklentiye dönüştürür.

<!--en:7f8afc9f-->
- **$O(1/\epsilon^4)$ örneklem karmaşıklığı:** $\mathbb{E}\|\nabla f\|^2$ değerini $100\times$ küçültmek (böylece RMS gradyanı $10\times$ düşürmek) $10^4\times$ daha fazla adım gerektirir.

<!--en:fd43fb6a-->
::: {.slide title="tanh Nöronu Üzerinde Dışbükey Olmayan Hızı Ölçme"}

<!--en:63718f6d-->
[Deneysel Doğrulama]{.kicker}

<!--en:332a7917-->
Dışbükey olmayan tek nöronlu $f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \big(\tanh(\mathbf{a}_i^\top\mathbf{x}) - y_i\big)^2$ ($n = 64, d = 5$) regresyon modelini $K \in \{125, 500, 2000, 8000\}$ bütçeleri boyunca $\eta = 0.5/\sqrt{K}$ ile eğitmek, kuramsal $K^{-1/2}$ yasasını izler:

<!--en:40a5f0df-->
- Rastgele yineleme ölçütü $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2$, en kötü durumdaki $-0.50$ garantisini yakından takip ederek $\approx -0.60$ log–log eğimiyle azalır.

<!--en:0094a7b9-->
::: {.slide title="Sonlu Toplam Amaçları ve Aradeğerleme ile Gürültü"}

<!--en:b789c329-->
[Varyans Azaltma]{.kicker}

<!--en:4a2b9b1a-->
Sabit adımlı SGD neden bir gürültü tabanında takılır? Küresel minimize edici $\mathbf{x}^\star$ noktasında ortalama gradyan sıfırlanır ($\nabla f(\mathbf{x}^\star) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$), ancak tekil örnek gradyanları olan $\nabla f_i(\mathbf{x}^\star)$ genellikle sıfırlanmaz:

<!--en:4fc00667-->
- **Aradeğerleme rejimi (her $i$ için $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$):** Aşırı parametreli bir ağ her eğitim örneğini sıfır kayıpla tam uydurduğunda, $\mathbf{x}^\star$ noktasında tüm bileşen gradyanları sıfırlanır. $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ gürültü varyansı optimumda kendiliğinden yok olur ve sabit adımlı SGD hiçbir gürültü tabanı olmadan doğrusal yakınsar.

<!--en:5b2143c3-->
- **Aradeğerlemeyen sonlu toplamlar ($\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$):** Tekil örnekler $\mathbf{x}^\star$ noktasında uyuşmadığında, $n$ örnek üzerindeki tam ortalaması bilinen ilişkili bir gradyanı çıkararak Monte Carlo **kontrol değişkeni** yardımıyla bu kalıcı varyansı yok edebiliriz.

<!--en:5fa884bb-->
::: {.slide title="SVRG: Anlık Görüntü Kontrol Değişkenleri Varyansı Küçültür"}

<!--en:b789c329-2-->
[Varyans Azaltma]{.kicker}

<!--en:7552b150-->
**SVRG** belirli aralıklarla tam gradyanı $\nabla f(\tilde{\mathbf{x}})$ olan bir $\tilde{\mathbf{x}}$ anlık görüntüsü kaydeder ve şu yansız kontrol değişkenli tahmin ediciyi kurar:

<!--en:0a22239d-->
- **Sıfırlanan varyans:** Her $f_i$ bileşeninin $L_{\max}$-düzgünlüğü sayesinde $\mathbb{E}_i\|\tilde{\mathbf{g}}_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2 \le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$ sağlanır.

<!--en:f30c382d-->
- **Sabit $\eta$ ile doğrusal yakınsama:** $\mathbf{x}, \tilde{\mathbf{x}} \to \mathbf{x}^\star$ iken gradyan gürültüsü $\eta$ azaltılmadan yok olur.

<!--en:e0d0bbd9-->
::: {.slide title="Ridge Regresyonunda SVRG ve SGD"}

<!--en:b789c329-3-->
[Varyans Azaltma]{.kicker}

<!--en:0de87909-->
Ridge regresyonu ($n = 300, d = 12$) üzerinde aynı $\eta = 0.02$ sabit adımında ve dönem başına aynı $3n$ örnek gradyanı bütçesinde tek örnekli SGD ile SVRG karşılaştırması:

<!--en:c3ea56e4-->
- **SGD**, tam kuramsal gürültü tabanı olan $\sum_i \frac{\eta\sigma_i^2}{2(2-\eta\lambda_i)} \approx 2 \times 10^{-2}$ düzeyinde kalıcı olarak takılırken, **SVRG** dönem başına $\sim 8\times$ geometrik daralmayla makine hassasiyetine ($10^{-11}$) kadar iner.

<!--en:3f1f0a04-->
::: {.slide title="Kavram Kontrolü: Gürültü Tabanları, Çizelgeler ve Bütçeler"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:68138b72-->
Stokastik gradyan dinamikleri konusundaki kavrayışınızı sınayın:

<!--en:9be41fd0-->
1. $\lambda = \sigma = 1$ olan skaler ikinci dereceden bir fonksiyonda $\eta = 0.3$ iken beklenen kayıp tabanı nedir ve aynı anda $\eta$ değerini $0.15$ düzeyine yarıya indirip $b$ yığın büyüklüğünü iki katına çıkarırsak taban hangi çarpanla düşer?

<!--en:1235f100-->
2. Güçlü dışbükey bir amaç fonksiyonunun minimum eğriliğinin $\mu = 0.25$ olduğunu varsayın. $\eta_k = c/(k + k_0)$ çizelgesinin $O(1/k)$ hızına ulaşması için $c$ hangi koşulu sağlamalıdır ve hangi $c$ seçimi asimptotik sabiti minimize eder?

<!--en:9ea21079-->
3. $L = \Delta = \sigma = 1$ ve $K = 10^6$ bütçeli düzgün dışbükey olmayan bir kayıp için Ghadimi–Lan teoremi hangi $\eta$ adım büyüklüğünü ve durağanlık sınırını öngörür?

<!--en:fe1b9715-->
**Yanıtlar:** **(1)** $\eta = 0.3$ değerinde kayıp tabanı $\frac{\eta\sigma^2}{2(2 - \eta\lambda)} = \frac{0.3}{3.4} \approx 0.0882$ olur. $\eta$ değerini yarıya indirip $b$ değerini iki katına çıkarmak $\eta/b$ oranını **$4\times$** çarpanıyla (hatta $2 - \eta\lambda$ ifadesi $1.7$'den $1.85$'e çıktığı için biraz daha fazla, $\approx 4.3\times$) küçültür. **(2)** $\mu = 0.25$ ile $2c\mu > 1$ koşulu **$c > 2$** gerektirir; $c = 2$ altında yakınsama $O(k^{-c/2})$ hızına yavaşlar. En uygun sabit $c^\star = 1/\mu = \mathbf{4}$ değeridir. **(3)** $\eta = \sqrt{2\Delta/(L\sigma^2 K)} = \sqrt{2} \times 10^{-3} \approx \mathbf{0.00141}$ olup $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le 2 \times 10^{-6} + 2\sqrt{2} \times 10^{-3} \approx \mathbf{0.00283}$ sınırını garanti eder.

<!--en:af620c2d-->
::: {.slide title="Özet: Stokastik Gradyan Yöntemleri ve Hızları"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:a5f23339-->
| Rejim / algoritma | Adım büyüklüğü / tahmin edici | Yakınsama hızı / taban | Temel mekanizma ve pratik çıkarım |

<!--en:8cc0715e-->
| **Sabit adımlı SGD** | Sabit $\eta \in (0, 2/L)$, mini yığın $b$ | Geçici $\rho^{2k} \to$ kayıp tabanı $\approx \frac{\eta \operatorname{tr}\boldsymbol{\Sigma}}{4b}$ | Hızlı başlangıç inişi, $\propto \eta/b$ gürültü küresinde takılır |

<!--en:41e774e8-->
| **Robbins–Monro azaltımı** | $2c\mu > 1$ ile $\eta_k = \frac{c}{k + k_0}$ | $\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2 \approx \frac{c^2\sigma^2}{(2c\mu - 1)k}$ | Gürültü tabanını aşar; $c < \frac{1}{2\mu}$ ise $O(k^{-2c\mu})$ hızına düşer |

<!--en:3fe24b99-->
| **Dışbükey sabit bütçe** | Sabit $\eta = \frac{D}{G\sqrt{K}}$, ortalama $\bar{\mathbf{x}}_K$ | $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$ | Düzgünlük gerektirmeden minimaks en uygun $O(K^{-1/2})$ |

<!--en:360c82e9-->
| **Dışbükey olmayan sabit bütçe** | Sabit $\eta = \sqrt{\frac{2\Delta}{L\sigma^2 K}}$, rastgele $\mathbf{x}_R$ | $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le \frac{2L\Delta}{K} + 2\sigma\sqrt{\frac{2L\Delta}{K}}$ | $O(1/\epsilon^4)$ adımda yaklaşık durağanlığı belgeler |

<!--en:baf08874-->
| **SVRG / SAGA** | $\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}})$ | Varyans $\le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2 \to 0$; doğrusal hız | Sabit $\eta$ değerinde sonlu toplam gürültü tabanını yok eder |
