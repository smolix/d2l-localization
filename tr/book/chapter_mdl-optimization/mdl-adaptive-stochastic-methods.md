<!--en:f28333bc-->
# Uyarlamalı Yöntemler

<!--en:b4d32036-->
Bu kitaptaki Transformer modelleri, çoğu büyük sinir ağı gibi, yalın stokastik gradyan inişi yerine Adam veya onun türevi olan AdamW (:numref:`sec_adamw`) ile eğitilir. Bunun başlıca nedenlerinden biri adım büyüklüğüdür. :numref:`sec_mdl-stochastic-gradient-methods` içindeki yöntemler her koordinata tek bir adım büyüklüğü uygular ve bu değeri yalnızca zaman içinde ayarlar. Oysa modern bir ağda eğrilikleri mertebelerce farklılaşan ve önceden bilinmeyen $10^7$ ile $10^{11}$ arasında parametre bulunur. Tüm koordinatlar tek bir adım büyüklüğünü paylaştığında en dik yön adımı sınırlar ve yatay yönler neredeyse hiç kıpırdamaz. Bu bölüm, bir optimize edicinin yalnızca gradyanlardan yararlanarak her koordinat için ayrı bir adım büyüklüğünü nasıl seçebileceğini ve bu stratejinin nerede bozulduğunu inceler.

<!--en:6cd120e1-->
Süregelen örneğimiz ne kadar büyük bir farkın söz konusu olduğunu açıkça gösterir. $(1, 1)$ noktasından başlayan $f(\mathbf{x}) = \tfrac12\bigl(x_1^2 + 1000\, x_2^2\bigr)$ dar vadisini ele alalım. En uygun tek adım büyüklüğü $\eta = 2/1001$ ile çalışan gradyan inişi, $f$ değerini $10^{-8}$ altına indirmek için 6160 adıma ihtiyaç duyar; çünkü $x_2$ koordinatını kararlı tutacak kadar küçük bir adım $x_1$ için bin kat fazla küçüktür. Her yeni adıma bir önceki adımın belirli bir kesrini ekleyen :numref:`sec_mdl-gradient-based-optimization` içindeki ağır top yöntemi bu sayıyı 296 adıma indirir. (Her iki sayı da orada aktarılan $6{,}908$ ve $315$ adım değerlerinin biraz altındadır; zira o bölüm minimize ediciye olan uzaklığa göre dururken bu bölüm $f$ değerine göre durur.) Gözlemlediği gradyanlardan yola çıkarak her koordinata kendi adım büyüklüğünü veren bir optimize edici ise yalnızca birkaç düzine adıma ihtiyaç duyar. Daha da çarpıcı olan, bu sayının neye bağlı olmadığıdır: vadiyi yüz kat daha daralttığınızda iterasyon sayısı yalnızca altı adım artar.

<!--en:3879fea3-->
Böyle çarpıcı adım sayıları üretmek de yanlış okumak da kolaydır; bu nedenle bu bölümün önemli bir kısmı karşılaştırmayı adil kılmaya ayrılır. Ağır top yöntemini kuramsal açıdan en uygun ayarlarında çalıştıracak, Adam'a basit bir adım büyüklüğü taraması verecek ve ayrıca vadiyi $45^\circ$ döndüreceğiz. Bu daha adil sınama altında Adam'ın üstünlüğü, ilk sayının düşündürdüğünden oldukça farklı görünür.

<!--en:bf050975-->
Altta yatan mekanizma basittir: AdaGrad, RMSProp ve Adam'ın yaptığı gibi her koordinatın adımını geçmiş gradyanlarının karekök ortalamasına bölün. Önce bu normalleştirmenin Adam'ı her bir koordinatın ölçeğine karşı kör kıldığını ispatlayacak, ardından bu simetriyi kırıldığı sınırlara kadar izleyeceğiz: vadinin döndürülmesi, dışbükey kayıplardan oluşan periyodik bir dizi, ağırlık sönümü, eğitimin açılış adımları ve bir katmanın matris yapısı. İki sonuç en büyük ağırlığı taşır: ölçek değişmezliği önermesi ve AdamW'nin sabit nokta çözümlemesi. AdaGrad için pişmanlık sınırları ile sondaki yapılandırılmış önkoşullayıcılar ilk okumada atlanabilir. Bölüm boyunca $t$ optimize edici adımlarını, $h_i$ ise $i$ koordinatının eğriliğini gösterir ve $\lambda$ ağırlık sönümü katsayısıdır.

<!--en:b8cb0084-->
## Koordinat Bazında Adım Büyüklükleri

<!--en:048b9652-->
### Köşegen İkinci Dereceden Fonksiyon

<!--en:9f17ce41-->
İkinci dereceden bir fonksiyon üzerinde gradyan inişi, tek adım büyüklüğü $2/h_{\max}$ sınırının altında kalmak zorunda olduğundan $\kappa = h_{\max}/h_{\min}$ koşul sayısıyla orantılı sayıda adım gerektirir (:numref:`sec_mdl-gradient-based-optimization`). Çözümün görünür hale geldiği en basit ortam iki değişkenli köşegen ikinci dereceden fonksiyondur:

<!--en:40c33980-->
Her kısmi türev yalnızca kendi koordinatına bağlı olduğundan, iki koordinatı aynı adım büyüklüğünü paylaşmaya zorlayan hiçbir şey yoktur. Her koordinat için ayrı bir $\eta_i$ adımı seçildiğinde $x_i$ değeri $x_i - \eta_i h_i x_i = (1 - \eta_i h_i)\, x_i$ biçiminde güncellenir ve $\eta_i = 1/h_i$ seçimi her koordinatı tek bir adımda sıfıra gönderir. $h = (1, 1000)$ için ideal adımlar $1$ ve $10^{-3}$ değerleridir. Bu, köşegen bir Hesse matrisi için Newton yöntemidir ve koşul sayısı iterasyon sayısından tamamen silinir.

<!--en:9c090f49-->
Bu ideal ile pratik bir optimize edici arasında iki engel durur: $h_i$ eğrilikleri bilinmez ve eğitim boyunca kayar; ayrıca gözlemlediğimiz gradyanlar gürültülü mini yığın kestirimleridir. Dolayısıyla gradyan büyüklüğünü vekil olarak kullanarak her koordinatın adım büyüklüğünü yalnızca gradyanlardan çıkarmamız gerekir. Köşegen ikinci dereceden fonksiyon üzerinde $g_i = h_i x_i$ gradyan elemanının büyüklüğü $h_i |x_i|$ değeridir. Koordinatlar karşılaştırılabilir büyüklükte olduğu sürece büyük gradyanlı bir koordinat aynı zamanda yüksek eğriliğe sahiptir; bu yüzden gradyan büyüklüğüne bölmek fiilen eğriliğine bölmek anlamına gelir. Buna karşılık koordinatlar ölçek bakımından keskin biçimde ayrıştığında $g_i/|g_i|$ oranı yine birim büyüklükte kalır: normalleştirme, gerçek $x_i$ Newton adımını atmak yerine adım başına kat edilen mesafeyi $\eta$ değerinde sabitler.

<!--en:6bfb8f01-->
### AdaGrad

<!--en:e90d9fc2-->
Değişken eğrilik her koordinata kendi adım büyüklüğünü vermenin bir nedenidir. Bundan bağımsız ikinci bir neden ise koordinatların çok farklı sıklıklarda güncellenmesidir. Çevrim içi ve düzgün olmayan dışbükey optimizasyondaki klasik seçim olan $\eta/\sqrt{t}$ gibi küresel olarak azalan bir adım büyüklüğü her koordinata aynı biçimde davranır. Sözcük torbası modelinde nadir bir sözcüğün ağırlığında olduğu gibi, 1 numaralı koordinatın her adımda $\pm 1$ gradyanı aldığını, 2 numaralı koordinatın ise yalnızca her $10^4$ adımda bir gradyan aldığını varsayalım. $t = 10^4$ adımına gelindiğinde küresel bir çizelge her iki adım büyüklüğünü de $\eta/100$ değerine düşürür; böylece nadir koordinat hakkındaki tek kanıt onu $\eta$ değerinin yalnızca yüzde biri kadar hareket ettirir. Bunun yerine her koordinat kendi gradyan karelerini biriktirirse hareketli toplamlar $10^4$ ve $1$ olur; $\eta$ değerini bunların kareköklerine bölmek yoğun koordinata $\eta/100$ verirken nadir koordinatı $\eta$ değerinde bırakır.

<!--en:521c1141-->
Bu yöntem **AdaGrad** olarak adlandırılır :cite:`Duchi.Hazan.Singer.2011`. Gradyan elemanlarının karelerinden oluşan vektörü $\mathbf{g}_t \odot \mathbf{g}_t$ ile gösterelim (buradan itibaren kısaca $\mathbf{g}_t^2$ yazacağız); vektörlerin karekökleri ve bölmeleri de benzer şekilde eleman bazında uygulanır. AdaGrad gradyan karelerinin hareketli toplamı $\mathbf{s}_t$ vektörünü tutar ve adımı bunun kareköküne böler:

<!--en:04ee4944-->
Burada işlem $\mathbf{s}_0 = \mathbf{0}$ değerinden başlar ve küçük bir $\epsilon$ sabiti sıfıra bölmeyi önler (ana metindeki :numref:`sec_adam`, $\epsilon$ sabitini karekökün içine yerleştirir; bu durum burada nitel bir fark yaratmaz). Böylece her koordinatın adım büyüklüğü küresel adım sayısına göre değil, kendi gradyan geçmişine göre azalır.

<!--en:a5e0521d-->
*Metrik yorumu.* En dik iniş, adım uzunluğunu nasıl ölçtüğümüze bağlıdır. Pozitif tanımlı bir $\mathbf{P}$ matrisi için $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$ ağırlıklı normu altında en dik iniş yönü $-\mathbf{P}^{-1}\nabla f$ vektörüdür (:numref:`sec_mdl-gradient-based-optimization` içindeki Alıştırma :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`). AdaGrad, $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$ köşegen metriğinde en dik iniştir: $i$ koordinatı boyunca hareket etmek, gradyanının büyük olduğuna dair birikmiş $\sqrt{\sum_{\tau \le t} g_{\tau,i}^2}$ kanıtıyla orantılı olarak cezalandırılır. Adım atmadan önce gradyanı yeniden ölçekleyen $\mathbf{P}_t$ gibi bir matrise **önkoşullayıcı** (preconditioner) denir. Newton yöntemi gerçek $\mathrm{diag}(h_i)$ eğriliğini kullanırken, AdaGrad bunun yerine gradyan geçmişini koyar (Alıştırma :exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`).

<!--en:4309c785-->
*Pişmanlık yorumu.* AdaGrad başlangıçta, $f_1, f_2, \ldots$ dışbükey kayıplarının teker teker geldiği ve öğrenicinin $f_t$ fonksiyonunu görmeden önce $\mathbf{x}_t$ noktasını seçmek zorunda olduğu **çevrim içi dışbükey optimizasyon** için tasarlanmıştı. $T$ tur boyunca başarım, geriye dönük bakıldığında seçilebilecek en iyi sabit noktaya göre birikimli aşırı kayıp olan **pişmanlık** (regret), yani $\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$ ile ölçülür. Bu çerçevede bir algoritma, ortalama pişmanlığı ($T$ değerine bölünmüş pişmanlık) sıfıra yakınsadığında öğrenir.

<!--en:69eba129-->
Öklid çapı $D_2$ olan dışbükey bir küme üzerinde $\|\mathbf{g}_t\| \le G$ sınırlı gradyanlarla, ayarlanmış küresel adım büyüklüğüne sahip çevrim içi gradyan inişi $D_2 G \sqrt{T}$ mertebesinde pişmanlığa ulaşır (Alıştırma :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd` içinde ispatlanır). Buna karşılık AdaGrad şu mertebede pişmanlık elde eder :cite:`Duchi.Hazan.Singer.2011`:

<!--en:500e447f-->
Burada $D_\infty$, kümenin $\ell_\infty$ normundaki çapıdır. $d$ koordinatın her biri, tüm koordinatlar üzerindeki en kötü durum gradyan normu yerine yalnızca kendi gradyan geçmişinin bedelini öder.

<!--en:d259a5e5-->
$[-1, 1]^d$ kutusu üzerinde $D_2 = \sqrt{d}\, D_\infty$ eşitliği geçerlidir. Gradyan kütlesi küçük bir koordinat alt kümesinde yoğunlaştığında AdaGrad'ın sınırı $\sqrt{d}$ çarpanına kadar daha küçüktür; kütle koordinatlara eşit yayıldığında ise iki sınır çakışır. $i$ koordinatına $p_i$ olasılıkla isabet eden one-hot gradyanlar için iki sınırın beklenen oranı en fazla $\sum_i \sqrt{p_i}/\sqrt{d}$ olur (Alıştırma :exref:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`). Tekdüze $p_i$ dağılımında her bir tekil gradyan seyrek olduğu halde bu oran $1.00$ değerindedir; buna karşılık $d = 10^4$ boyutunda üssü $1$ olan Zipf yasasını izleyen sözcük sıklıklarında oran $0.63$ düzeyine düşer. Dolayısıyla AdaGrad'ın üstünlüğü tek başına seyreklikten değil, gradyan kütlesinin belirli koordinatlarda *yoğunlaşmasından* kaynaklanır.

<!--en:150aae49-->
:eqref:`eq_mdl-opt-adagrad` içindeki karekök keyfi değildir: pişmanlık ispatındaki birbiriyle yarışan iki terimi tam olarak dengeleyen üstür (Alıştırma :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`, (c) şıkkı).

<!--en:3820097b-->
Ne var ki çevrim içi dışbükey optimizasyonun dışında sınırsız birikim AdaGrad'ın temel zayıflığına dönüşür. $\sigma^2$ varyanslı kalıcı gradyan gürültüsü altında toplam $s_{t,i} \approx \sigma^2 t$ olarak büyür ve dolayısıyla etkin adım büyüklüğü $\eta/(\sigma\sqrt{t})$ hızıyla küçülür. Böylece AdaGrad, optimizasyon ilerlemesine değil adım sayısına bağlı yerleşik bir sönüm çizelgesi taşır. Bu $1/\sqrt{t}$ hızı dışbükey pişmanlık için en uygun hızdır; ancak uzun ve dışbükey olmayan eğitim süreçlerinde kayıp hâlâ iyileşiyor olsun ya da olmasın adım büyüklüğünün durmaksızın erimesine yol açar ve optimize edici geç bir düzlüğe ulaştığında geriye neredeyse hiç adım büyüklüğü bırakmaz.

<!--en:edc5ebc3-->
### RMSProp

<!--en:5ed10ad8-->
**RMSProp** :cite:`Tieleman.Hinton.2012`, tüm zamanların toplamını üstel hareketli ortalamayla değiştirerek bu erimeyi düzeltir ve ölçek kestirimini yakın geçmişteki gradyanlara duyarlı tutar:

<!--en:b940d53b-->
Özyineleme açıldığında $\mathbf{v}_t$ vektörünün $k$ adım önceki gradyan karesine $(1 - \beta_2)\beta_2^k$ ağırlığını verdiği görülür; dolayısıyla eski gradyanların ağırlığı yaklaşık her $\log 2/(1 - \beta_2)$ adımda bir yarıya iner: RMSProp'un alışılagelmiş $\beta_2 = 0.9$ değerinde her 7 adımda bir, $\beta_2 = 0.999$ değerinde ise her 693 adımda bir. Adım büyüklükleri artık yapısı gereği sıfıra gitmez. Bunun bedeli ise tekil bir büyük gradyanın da aynı zaman ölçeğinde unutulmasıdır; aşağıda bir karşı örnekte bu güvenlik açığından yararlanacağız.

<!--en:2f22123d-->
### Adam ve Yanlılık Düzeltmesi

<!--en:7c73fcf4-->
**Adam** :cite:`Kingma.Ba.2014`, RMSProp'un ikinci moment kestirimini bizzat gradyanın üstel hareketli ortalamasıyla birleştirir ve her iki ortalamayı da sıfırdan ilklenmelerinden kaynaklanan yanlılığa karşı düzeltir. :numref:`sec_adam` gösterimiyle güncelleme kuralı şöyledir:

<!--en:533062a7-->
Burada $\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$ alınır ve standart varsayılan değerler $\beta_1 = 0.9$, $\beta_2 = 0.999$ ve $\epsilon = 10^{-8}$ şeklindedir. Birinci moment $\mathbf{m}_t$, :numref:`subsec_mdl-momentum-acceleration` içindeki ağır top hızının $1 - \beta_1$ ile ölçeklenmiş halidir; bu çarpan hareketli toplamı ağırlıklı ortalamaya dönüştürür ve yalın RMSProp'un doğrudan üzerinden adım attığı mini yığın gürültüsünü yumuşatır.

<!--en:37466fe4-->
$1 - \beta_2^t$ değerine bölmek $\mathbf{v}_0 = \mathbf{0}$ noktasından başlamanın etkisini telafi eder. Özyineleme açıldığında $\mathbf{v}_t = (1 - \beta_2) \sum_{\tau \le t} \beta_2^{\,t-\tau}\, \mathbf{g}_\tau^2$ elde edilir. Gradyan karesi ölçeği durağan ise, yani her $\tau$ için $\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$ sağlanıyorsa, geometrik serinin toplanması şu sonucu verir:

<!--en:7dfcc360-->
Böylece durağanlık altında $\hat{\mathbf{v}}_t$, her $t$ adımında $\overline{\mathbf{g}^2}$ değerinin yansız bir kestirimidir; $\beta_1$ ile yapılan aynı hesap $\hat{\mathbf{m}}_t$ vektörünün de ortalama gradyan için yansız olduğunu gösterir.

<!--en:7e2584b3-->
Bu düzeltme olmadığında ilkleme açığı hem büyük hem de uzun ömürlüdür: varsayılan $\beta_2 = 0.999$ değerinde $\mathbf{v}_{10}$ durağan hedefinin yalnızca yaklaşık $1\%$ kadarını yakalar ve $t = 1000$ adımında bile ancak $63\%$ düzeyine ulaşır (:numref:`sec_adam`). Daha da çarpıcı olan, hatanın zaman içinde nasıl evrildiğidir. Her iki yanlılık düzeltmesini de kaldırmak $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ güncellemesini $(1 - \beta_1^t)/\sqrt{1 - \beta_2^t}$ çarpanıyla yanlış ölçekler; bu çarpan $t = 1$ adımında $3.16$ değerinden başlar ve belki de şaşırtıcı biçimde $t = 12$ adımında $6.6$ tepe değerine tırmanır. Birinci moment ortalaması yaklaşık on adımda dolarken ikinci moment ortalaması yaklaşık bin adıma ihtiyaç duyar. :numref:`fig_mdl-opt-bias-correction` hem bu açığı hem de yol açtığı adım şişmesini çizer.

<!--en:fcba4800-->
![Adam'da yanlılık düzeltmesi. Sol: sıfırdan başlayan $\mathbf{v}_t$ hareketli ortalaması gradyan karesi ölçeğinin yalnızca $1-\beta_2^t$ kesrini yakalar ($\beta_2=0.999$ için $t=1000$ adımında $63\%$); $1-\beta_2^t$ değerine bölmek her adımda tam ölçeği geri kazandırır. Sağ: yanlılık düzeltmesi olmadan $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ güncellemesi $(1-\beta_1^t)/\sqrt{1-\beta_2^t}$ oranında şişer; pay on adımda dolarken payda bin adım sürdüğünden $t=1$ adımında $3.16$ değerinden başlayıp $t=12$ adımında $6.6$ tepe değerine ulaşır ve $1$ düzeyine ancak $1/(1-\beta_2)$ zaman ölçeğinde döner. Dolayısıyla düzeltmesiz Adam en büyük adımlarını önkoşullayıcısı en az sayıda gradyana dayandığı sırada atar.](../img/mdl-opt-bias-correction.svg)

<!--en:c1db5e82-->
Yansız bir $\hat{\mathbf{v}}_t$ bile bizzat adım büyüklüğünü yansız kılmaz. Adam $\hat{\mathbf{v}}_t$ yerine $\sqrt{\hat{\mathbf{v}}_t}$ değerine böldüğü için karekökün içbükeyliği paydayı aşağı doğru yanlı hale getirir: Jensen eşitsizliği uyarınca $\hat{v}_t$ sabit olmadığı sürece $\mathbb{E}\sqrt{\hat{v}_t} < \sqrt{\mathbb{E}[\hat{v}_t]}$ olur. İlk adım bunun uç örneğidir. $t = 1$ adımında $\hat{m}_1 = g_1$ ve $\sqrt{\hat{v}_1} = |g_1|$ olduğundan oran $\mathrm{sign}(g_1)$ değerini alır ve adım, $\sigma$ ölçekli bir gradyan için $\eta\,|g_1|/\sigma$ olmak yerine gradyan ne olursa olsun her koordinatta $\eta$ büyüklüğüne sahip olur. Bunun ne ölçüde önem taşıdığını :numref:`subsec_mdl-schedules-warmup` içinde inceliyoruz.

<!--en:b651f2b7-->
### Ölçek Değişmezliği

<!--en:a4db9f9c-->
Açılış örneğimizde $h_2 = 1000\, h_1$ olduğu halde Adam vadiyi sanki bu bin katlık oran hiç yokmuş gibi geçer. Bunun nedeni güncellemenin tam bir simetrisidir ve bu bölümün merkezî sonucunu oluşturur.

<!--en:cc559ffa-->
**Önerme (Adam her koordinatın ölçeğini görmezden gelir).** *$\epsilon = 0$ ve her $c_i > 0$ olmak üzere $\mathbf{C} = \mathrm{diag}(c_1, \ldots, c_d)$ olsun. İki problemin gradyanlarının her $\mathbf{x}$ noktasında $\nabla \tilde{f}(\mathbf{x}) = \mathbf{C}\, \nabla f(\mathbf{x})$ bağıntısını sağladığını varsayalım. Bu durumda aynı $\beta_1$, $\beta_2$, adım çizelgesi ve başlangıç noktasıyla çalıştırılan Adam, güncellemeler tanımlı kaldığı sürece her iki problem üzerinde bire bir aynı iterasyonları üretir.*

<!--en:2fc71354-->
Başka bir deyişle ikinci problem, birincisinin $i$ koordinatındaki gradyanının pozitif bir $c_i$ sabitiyle yeniden ölçeklenmiş halidir. İkinci probleme ait büyüklükleri dalga işaretiyle gösteriyoruz.

<!--en:e02a93e7-->
**İspat.** $t$ üzerinden tümevarımla ilerleyelim. İterasyonların $\mathbf{x}_t$ noktasına kadar çakıştığını varsayalım. Bu durumda her $\tau \le t$ için $\tilde{\mathbf{g}}_\tau = \mathbf{C}\mathbf{g}_\tau$ olur. $\mathbf{m}$ ve $\mathbf{v}$ özyinelemeleri sırasıyla $\mathbf{g}_\tau$ ve $\mathbf{g}_\tau^2$ cinsinden doğrusal olduğundan $\tilde{m}_{t,i} = c_i m_{t,i}$ ve $\tilde{v}_{t,i} = c_i^2 v_{t,i}$ elde ederiz. Yanlılık düzeltmesi paydaları her iki problemde de aynı skalerlerdir; dolayısıyla ikinci problemin düzeltilmiş $\hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$ oranı $c_i \hat{m}_{t,i}/(c_i \sqrt{\hat{v}_{t,i}}) = \hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$ olur. Böylece güncellemeler çakışır ve $\tilde{\mathbf{x}}_{t+1} = \mathbf{x}_{t+1}$ bulunur. $\blacksquare$

<!--en:8b8b3462-->
Köşegen ikinci dereceden fonksiyon üzerinde $\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$, yalnızca $\tfrac12\|\mathbf{x}\|^2$ yuvarlak çanağının gradyanının $\mathbf{C} = \mathrm{diag}(h)$ ile çarpılmış halidir. Sonuç olarak $1000{:}1$ vadisi üzerindeki Adam, adım adım yuvarlak çanak üzerindeki Adam ile bire bir aynı yörüngeyi izler ve çanak üzerinde eşit değerlerden başlatılan iki koordinat sonsuza dek eşit kalır. Her koordinat $\tfrac12 x^2$ üzerinde aynı tek boyutlu iterasyonu izler:

<!--en:b56dc9eb-->
Burada $\hat{v}_t$, $\tau \le t$ için geçmiş $x_\tau^2$ karelerinin ortalamasını alır. Daha önceki iterasyonlar daha büyük olduğundan ikinci adımdan itibaren $\sqrt{\hat{v}_t}$ değeri $|x_t|$ değerini aşar; böylece her güncelleme $\eta$ değerinden daha az hareket eder ve $1 - \eta/\sqrt{\hat{v}_t}$ çarpanıyla geometrik olarak daralır. $\eta = 0.1$ değerinde $\hat{v}_t$ küçülen iterasyonlara yetiştikçe bu çarpan $t = 1$ adımındaki $0.9$ düzeyinden $t = 48$ adımında $0.67$ düzeyine sıkılaşır. İterasyonların kendisi $h_2/h_1$ oranından tamamen bağımsızdır. Yalnızca durdurma sınaması eğrilik oranına bağlıdır; çünkü $f(\mathbf{x}_t) = \tfrac12(h_1 + h_2)\, x_t^2$ ortak iterasyonu eğriliklerle ağırlıklandırır. Bu nedenle vadiyi çok daha dar hale getirmek asla $\kappa$ çarpanı kadar değil, yalnızca birkaç geometrik daralma adımı eklemelidir.

<!--en:1e4bfbe8-->
Adım sayısının *gerçekten* bağlı olduğu büyüklük, $\eta$ biriminde ölçülen başlangıç uzaklığıdır; zira ilk adımlar eğrilikten bağımsız olarak koordinat başına yaklaşık $\eta$ uzunluğundadır. Bir sonraki alt bölümdeki deney her iki öngörüyü de doğrudan sınar.

<!--en:b77b3ded-->
Kısacası Adam her koordinatı kendi gradyan büyüklüğü biriminde ölçerek koordinat bazındaki ölçeklemeyi kendisi için görünmez kılar. Bu değişmezliği üç uyarı sınırlar. Birincisi, bir koordinatın gradyanları $\epsilon$ mertebesine küçüldüğünde $\epsilon > 0$ simetriyi bozar. İkincisi, önerme koordinatları birbirine karıştıran bir baz değişimi hakkında hiçbir şey söylemez; bunu birazdan döndürülmüş vadi üzerinde sınayacağız. Üçüncüsü, Adam genel durumda işaret inişi değildir: güncellemesi yalnızca üç özel durumda $\eta\,\mathrm{sign}(\mathbf{g}_t)$ **işaret adımına** indirgenir: $t = 1$ adımında, $\beta_1 = \beta_2 = 0$ olduğunda (Alıştırma :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`, (d) şıkkı) ve $\beta_1 = 0$ iken her koordinatın gradyan büyüklüğü $\hat{\mathbf{v}}$ belleği boyunca sabit kaldığında.

<!--en:599b401d-->
## Koordinat Ölçekleme ve Sınırları

<!--en:19e92af2-->
### Eksenlerle Hizalı ve Döndürülmüş Vadiler

<!--en:5b375ea8-->
Koordinat ölçekleme tek başına gradyan inişinin 6160 adımının ne kadarını ortadan kaldırır ve vadi döndürüldüğünde bu kazanç ayakta kalır mı? Koordinat bazında ölçeklemeyi momentumdan ayırmak için dört yöntemi karşılaştırıyoruz: en uygun tek adım büyüklüğünde gradyan inişi; en uygun adım büyüklüğü ve momentumda ağır top; yalnızca yeniden ölçekleme yapan $\beta_1 = 0$ ayarlı Adam ve varsayılan $\beta_1 = 0.9$ momentumlu Adam. Problemi $\theta$ açısıyla döndürmek için $\mathrm{diag}(h)$ yerine, $\mathbf{R}_\theta$ matrisi $2 \times 2$ döndürme matrisi olmak üzere $\mathbf{A}_\theta = \mathbf{R}_\theta\, \mathrm{diag}(h)\, \mathbf{R}_\theta^\top$ koyuyor ve başlangıç noktasının her iki eğrilik ekseni boyunca aynı bileşenleri koruması için başlangıç noktasını da onunla birlikte $\mathbf{x}_0 = \mathbf{R}_\theta (1, 1)^\top$ biçiminde döndürüyoruz. $\theta = \pi/4$ değerinde bu işlem $\mathbf{A} = \left(\begin{smallmatrix}500.5 & -499.5\\ -499.5 & 500.5\end{smallmatrix}\right)$ matrisini verir. Aşağıdaki kod vadiyi, hedef toleransa ulaşmak için gereken adımları sayan bir döngüyü ve üç optimize edici güncellemesini tanımlar.

<!--en:4908b919-->
Adım sayılarını okumadan önce her yönteme hangi bilginin verildiğine dikkat edin. Gradyan inişi ve ağır top, gerçek $1$ ve $1000$ eğriliklerinden kapalı biçimde hesaplanan kuramsal açıdan en uygun ayarlarında çalışır. Uygulamada kimse bir sinir ağının uç eğriliklerini bilmediğinden bu oldukça cömert bir avantajdır. Adam'ın kapalı biçimli bir formülü yoktur; bu yüzden ona bir uygulayıcının kullanacağı şeyi veriyoruz: $0.002$ ile $2$ arasında (yaklaşık üçer kat aralıklarla) logaritmik aralıklı yedi adım büyüklüğü taraması yapıyor ve her satırı en iyi değerinden okuyoruz. Izgara $\eta = 1$ değerini bilerek atlar: Adam'ın ilk adımı her koordinatta $\eta$ uzunluğunda olduğundan (:numref:`subsec_mdl-schedules-warmup`), $(1, 1)$ noktasından $\eta = 1$ ile başlamak tek adımda doğrudan başlangıç noktasına inerdi. Bu da optimize edici hızının adil bir ölçüsü değil, başlangıç noktasının bir rastlantısı olurdu.

<!--en:3e6314ec-->
Önce eksenlerle hizalı vadiyi ele alalım. Yalnızca koordinat bazında ölçekleme ($\beta_1 = 0$), gradyan inişinin 6160 ve ağır topun 296 adımına karşılık en iyi adım büyüklüğünde yalnızca 22 adıma ihtiyaç duyar: gerçek eğriliklerin ikisi de kendisine verilen bir ağır top yönteminden on üç kat daha az adımı, ikisi de söylenmeyen bir optimize edici başarır. Bu satır Adam'ı ayarlamanın gerçekte neyi değiştirdiğini de netleştirir. İterasyon sayısı kabaca $1/\eta$ ile ölçeklenir; çünkü ilk adımlar yaklaşık $\eta$ uzunluğundadır ve toplam sayı esasen adım uzunlukları cinsinden ölçülen minimize ediciye olan uzaklığı yansıtır. Buna karşılık en büyük iki adım büyüklüğünde yalnızca ölçekleme asla yakınsamaz: iterasyon minimumu aşar ve her koordinatı $+\eta/2$ ile $-\eta/2$ arasında zıplatan bir çevrime yerleşir. Böylece Adam bir bilinmeyeni (eğriliği) başka bir bilinmeyenle, yani $\eta$ biriminde minimize ediciye olan uzaklıkla takas eder.

<!--en:65d8a2e1-->
Adam'ın varsayılan momentumunu ($\beta_1 = 0.9$) eklemek, $0.02$ ile $2$ arasındaki tüm adım büyüklüğü aralığında adım sayısını 165 ile 205 arasına getirir. İki özellik öne çıkar. Birincisi dayanıklılıktır: $\eta$ değerindeki yüz katlık bir değişim iterasyon sayısını yalnızca dörtte bir oranında kaydırır ve momentumsuz sonsuza dek çevrimde kalan en büyük iki adım büyüklüğü, momentum ortalaması dönüşümlü işaretleri sönümlediği için artık temiz biçimde yakınsar. Ağır top yönteminin böyle bir güvenlik payı yoktur: en uygun adım büyüklüğü $(2 + 2\beta)/\lambda_{\max}$ kararlılık sınırının $0.1\%$ yakınında oturur (:numref:`sec_mdl-gradient-based-optimization` içindeki Alıştırma :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`, (a) şıkkı); dolayısıyla 296 adımlık sonucu en büyük eğriliğin neredeyse tam olarak bilindiğini varsayar. İkinci özellik ise bu dayanıklılığın bedelidir: momentum, Adam'ı yalnızca ölçeklemeye kıyasla yaklaşık yedi kat yavaşlatır. Bunun nedeni :numref:`subsec_mdl-momentum-acceleration` içindeki $\sqrt\beta$ daralma sınırıdır: $\beta$ momentumlu bir iterasyon karmaşık köklere sahip her modu adım başına en fazla $\sqrt\beta$ hızında daraltır, daha hızlı değil. Koordinat bazında ölçeklemeden sonra her iki koordinat da fiilen koşul sayısı bir olan yuvarlak bir çanak üzerinde çalışır; burada ise en uygun momentum sıfırdır. $\beta_1 = 0.9$ seçildiğinde daralma çarpanı adım başına $\sqrt{0.9} \approx 0.95$ olur; bu da toleransa ulaşmak için gözlenen sayılarla yakından örtüşen yaklaşık 230 adım öngörür. Kötü koşullu bir vadi boyunca ilerlemeyi hızlandıran momentum yuvarlak bir çanak üzerinde fren işlevi görür; buna rağmen Adam'ın varsayılan ayarı onu koşulsuz uygular.

<!--en:7bd57a4e-->
Şimdi döndürülmüş vadiye geçelim. Gradyan inişi ve ağır top öncekiyle bire bir aynı sayıda adım gerektirir; çünkü güncellemeleri döndürmeyle değişmezdir ve problemle birlikte döner. Adam'ın güncellemeleri ise böyle değildir. Yalnızca ölçekleme ızgaradaki hiçbir adım büyüklüğünde toleransa ulaşamaz. Momentumlu Adam yakınsar, ancak yalnızca ızgaranın üst ucuna doğru: en iyi sayısı $\eta = 2$ değerinde 559 adımdır (ağır topun 296 adımının neredeyse iki katı) ve en küçük adım büyüklüğünde 12 862 adıma, yani yalın gradyan inişinin iki katına ihtiyaç duyar. Adım büyüklüğüne karşı dayanıklılığı da ortadan kalkar ve sayılar artık ızgara boyunca yirmi katı aşan bir aralığa yayılır.

<!--en:6ef861f0-->
Dolayısıyla adil hüküm iki yarıdan oluşur. Koordinat eksenleri asal eğrilik yönleriyle hizalandığında koordinat bazında ölçekleme, çok daha az önsel bilgi gerektirirken kusursuz ayarlanmış ağır top yöntemini bir mertebe farkla geçer. Vadi döndürüldüğünde ise köşegen ölçeklemenin yararı tamamen kaybolur; geriye kalan yakınsama momentumdan gelir ve iyi ayarlanmış bir ağır top bu işi iki kat hızlı yapar. Şimdi her iki yarıyı da daha yakından inceleyelim.

<!--en:acd76d3c-->
Eksenlerle hizalı vadi üzerinde ölçek değişmezliği önermemiz, dik koordinat bin kat daha küçük bir etkin adım alırken her iki koordinatın özdeş iterasyonları izleyeceğini öngörür. Aşağıda yalnızca ölçekleme yapan Adam'ın ($\epsilon = 0$, $\eta = 0.1$) iterasyonlarını ve $\eta/\sqrt{\hat{\mathbf{v}}_t}$ etkin adım büyüklüklerini yazdırıyoruz. Son iki satır ise eğrilik oranını beş mertebe boyunca değiştirip başlangıç noktasını başlangıçtan yüz kat uzağa taşıyarak iterasyon sayısını gerçekte neyin denetlediğini sınar.

<!--en:99fcdd29-->
Daha ilk adımdan itibaren etkin adım büyüklükleri tam $1000{:}1$ oranında durur; yani hiçbir Hesse matrisi oluşturmadan yalnızca gradyan büyüklüklerinden gerçek eğrilik oranı geri kazanılır. İki koordinat baştan sona kayan nokta hassasiyetine kadar uyuşur ve $\hat{v}_t$ küçülen gradyanlara uyum sağladıkça yatay koordinattaki etkin adım $0.1$ değerinden $0.33$ değerine büyür. Eğrilik oranını $1$ düzeyinden $10^3$ ve $10^5$ düzeyine çıkarmak adım sayısını yalnızca 40'tan 48'e ve 54'e yükseltir: koşullulukta yüz bin katlık bir kötüleşme yalnızca on dört ek adıma mal olur. Buna karşılık başlangıç noktasını yüz kat uzağa taşımak adım sayısını 4145 değerine çıkarır. İterasyon sayısı $\eta$ biriminde başlangıç uzaklığını ölçer ve eğriliği neredeyse hiç hissetmez.

<!--en:41e7682b-->
$45^\circ$ döndürme tüm bunları neden yıkıma uğratır? Döndürülmüş matrisin köşegen elemanları $500$ yakınındadır ve $(-1, 1)/\sqrt{2}$ dik yönü her iki koordinat eksenine eşit izdüşüm verir. Dolayısıyla her koordinatın gradyanına dik mod baskın çıkar ve her iki koordinat neredeyse özdeş ölçek kestirimleri biriktirir (koşular boyunca $\hat{v}$ değerleri yüzde bir fark içinde uyuşur). Koordinat bazında bir önkoşullayıcı her koordinata yalnızca tek bir skaler atadığından, bir koordinatın gradyanındaki dik bileşeni yatay bileşenini de aynı oranda küçültmeden küçültemez. Her iki koordinatta eşit ölçekler oluştuğunda önkoşullayıcı birim matrisin skaler bir katına indirgenir. Böylece yalnızca ölçekleme yapan Adam ($\beta_1 = 0$), adım büyüklüğünü dik modun dayattığı ve yatay modu sürünmeye bırakan gradyan inişine geri döner. $\beta_1 = 0.9$ ayarlı Adam ise ağır top yöntemine geri döner: momentumu en uygun $0.88$ değerine yakındır, ancak $\eta/\sqrt{\hat{v}_t}$ etkin adımı eğrilik yerine gradyan geçmişince belirlendiğinden en iyi ızgara noktası bile ayarlanmış ağır toptan iki kat yavaş kalır.

<!--en:311747ef-->
Momentum olmadığında döndürülmüş koşu salınımla sonlanır. Başlangıçta dik bileşen küçüldükçe $\hat{\mathbf{v}}$ azalır ve etkin adım büyüklüğü dik modun $2/h_{\max}$ kararlılık sınırını aşana kadar büyür. Eksenlerle hizalı vadi için en uygun adım büyüklüğü olan $\eta = 0.2$ değerinde kayıp $t = 1{,}700$ civarında yaklaşık $10^{-3}$ düzeyine düşer ve bu noktada dik mod salınmaya başlar. Bu kararlı salınım gradyan büyüklüğünü olduğu yere kilitler ve $\hat{\mathbf{v}}_t \to \mathbf{g}_t^2$ yakınsamasına yol açarak güncellemeyi vadi boyunca $\eta\sqrt{2}$ uzunluğundaki $\eta\,\mathrm{sign}(\mathbf{g}_t)$ işaret adımına çökertir. İterasyon sonsuza dek $f = 250\,\eta^2 = 10$ kayıplı ve $\eta/\sqrt{2}$ genlikli ikili bir çevrime hapsolur (Alıştırma :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity` bu formülü adım büyüklüğü ızgarası boyunca doğrular). Momentum bu dönüşümlü adımların ortalamasını alır; $\beta_1 = 0.9$ koşularının sonunda hedef toleransa ulaşmasının nedeni budur. :numref:`fig_mdl-opt-per-coordinate`, açıkça çizilebilecek kadar sığ bir vadi üzerinde her üç davranışı da görselleştirir.

<!--en:2ce1db85-->
![Aynı başlangıç noktasından iki boyutlu bir vadi ($\kappa=20$; metindeki koşular eşyükselti eğrileri çizilemeyecek kadar ince olan $\kappa=10^3$ değerini kullanır) üzerinde karşılaştırma. (a) Kararlılık sınırına yakın tek adım büyüklüğüne sahip gradyan inişi dik yön boyunca salınırken yatay yön boyunca sürünür. (b) Koordinat bazında normalleştirme ($\beta_1=0$ ayarlı Adam) her iki koordinatı aynı hızda hareket ettirir ve minimuma düzgün biçimde kıvrılır. (c) Vadiyi ve başlangıç noktasını $45^\circ$ döndürmek koordinat eksenlerini eğrilik yönlerinden ayırır ve iterasyonu vadi tabanı boyunca ağır ağır ilerlemeye bırakır (40 adım sonunda (b) panelindeki $4\times10^{-7}$ değerine karşılık $f=0.19$).](../img/mdl-opt-per-coordinate.svg)

<!--en:310c0576-->
**Koordinat bazında ölçekleme, kötü koşulluluğu ancak ve ancak koordinat eksenleri eğriliğin özvektörleriyle hizalandığında ortadan kaldırır.** Ölçekleme metriği köşegen bir matrisle değiştirir ve hiçbir köşegen matris koordinatları birbirine karıştıran yönler boyunca eğriliği yakalayamaz. $\mathbf{g}_\tau\mathbf{g}_\tau^\top$ dış çarpımlarından kurulan tam bir matris problemle birlikte döner ve bu kusurdan kaçınır; ancak onu saklamak ve tersini almak büyük sinir ağları için çok maliyetlidir. Bu bölümün sonundaki yapılandırılmış önkoşullayıcılar, koordinatları karıştıran sıkı çarpanlar kullanarak ağırlık matrisleri için bu sınırlamayı aşar.

<!--en:2a362872-->
### Adam İçin Dışbükey Karşı Örnek

<!--en:26a8ad8c-->
RMSProp ve Adam geçmiş gradyanları unuturken AdaGrad onları süresiz hatırlar. Bu unutma basit bir dışbükey problemi bile çözülemez hale getirebilir mi? :citet:`Reddi.Kale.Kumar.2019`, dışbükey kayıplardan oluşan tek boyutlu periyodik bir dizi kullanarak bunun mümkün olduğunu gösterir.

<!--en:7ab5b8c6-->
**Önerme (Adam yakınsamayabilir).** *$C > 2$ olsun ve $x \in [-1, 1]$ üzerinde aşağıdaki periyodik kayıplarla çevrim içi optimizasyonu ele alalım:*

<!--en:218e7b84-->
*Yanlılık düzeltmesi olmadan, $\beta_1 = 0$, $\beta_2 = 1/(1 + C^2)$, $\eta < \sqrt{1 - \beta_2}$ koşulunu sağlayan $\eta_t = \eta/\sqrt{t}$ adım büyüklükleri ve her iterasyonun $[-1, 1]$ aralığına geri izdüşümüyle $x_1 = 1$ noktasından başlayarak Adam'ı çalıştıralım. Bu durumda her $t$ için $x_t > 0$ ve her $k \ge 0$ için $x_{3k+1} = 1$ olur. Her üç adımlık periyot pişmanlığa en az $2C - 4 > 0$ ekler; dolayısıyla ortalama pişmanlık asla sıfıra yakınsamaz.* :cite:`Reddi.Kale.Kumar.2019`

<!--en:0e799958-->
Burada $[-1, 1]$ üzerine izdüşüm yalnızca kırpmadan ibarettir (:numref:`sec_mdl-constrained-optimization-duality` izdüşümü genel olarak ele alır). Her üç adımlık periyot boyunca gradyanların toplamı $C - 2 > 0$ olduğundan geriye dönük en iyi sabit nokta $x^\star = -1$ noktasıdır. Buna rağmen Adam her periyodun başında aralığın en kötü noktası olan $x = +1$ değerine geri döner. Her periyot Adam'a en az $C - 2$ kayıp yükler (ilk adımda $x = 1$ noktasında $C$, diğer iki adımın her birinde en az $-1$ alır); oysa $x^\star = -1$ noktası $-(C - 2)$ kayıp alır ve periyot başına en az $2C - 4$ pişmanlık artışı doğar. İspat periyotlar üzerinden tümevarımla ilerler; Alıştırma :exref:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand`, $\eta < \sqrt{1 - \beta_2}$ koşulunun aşağı yönlü adımı $(0, 1]$ içinde tuttuğu kilit adımı ayrıntısıyla işler. Üstelik bu başarısızlık $\beta_1 = 0$ seçiminin bir yan ürünü değildir: aynı makale $\beta_1 < \sqrt{\beta_2}$ koşulunu sağlayan her sabit çift için Adam'ın yakınsamadığı hem bir çevrim içi dışbükey dizi hem de bir stokastik dışbükey problem kurar.

<!--en:cfeb61e0-->
$v$ kararlı periyodik çevrimine yerleştikten sonra $C = 4$ ve $\beta_2 = 1/17$ ile tek bir periyotta bu mekanizmayı doğrudan görebiliriz. $+4, -1, -1$ gradyanlarını izleyen ikinci moment kestirimi $v$ sırasıyla $15.12$, $1.83$ ve $1.05$ değerlerini alır; dolayısıyla $\sqrt{v}$ değerleri $3.89$, $1.35$ ve $1.02$ olur. Ortaya çıkan üç $-\eta g_t/\sqrt{v_t}$ yer değiştirmesi şöyledir:

<!--en:e2f22645-->
Bu da periyot başına $+1$ yönünde $+0.69\,\eta$ net sürüklenme verir. Normalleştirme, nadir görülen büyük $+C$ gradyanını yaklaşık $\eta$ büyüklüğünde bir harekete ($1$ büyüklüğündeki bir gradyanın hareketinden yalnızca biraz büyük) sınırlar ve $v$, $C^2$ sıçramasını iki adım içinde unutur. Böylece iki adet $-1$ gradyanı birlikte $x$ noktasını, tek $+C$ gradyanının aşağı çektiğinden daha fazla yukarı iter. Buna karşılık $\eta g_t/C$ adımlı yalın SGD sırasıyla $-\eta$, $+0.25\,\eta$ ve $+0.25\,\eta$ hareket ederek optimuma doğru net $-0.5\,\eta$ ilerler. Sabit adımlı SGD'nin gürültü tabanının (:numref:`sec_mdl-stochastic-gradient-methods`) aksine Adam'ın ters yöndeki sürüklenmesi adım büyüklüğü küçüldükçe kaybolmaz: her adım büyüklüğünde $+1$ yönünü gösterir.

<!--en:c89fcc42-->
Bu kusuru onarmak için :citet:`Reddi.Kale.Kumar.2019`, paydadaki $\mathbf{v}_t$ yerine düzeltilmemiş ortalamanın hareketli maksimumu $\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$ değerini koyan **AMSGrad** yöntemini önerir. Böylece etkin adım $\eta_t/\sqrt{\tilde{v}_t}$ artmayan hale gelir ve büyük bir gradyan asla unutulmaz. Periyodik örneğimizde $\tilde{v}$ baştan sona $15.12$ değerinde sabit kalır ve üç yer değiştirmeyi $-1.03\,\eta$, $+0.26\,\eta$ ve $+0.26\,\eta$, yani optimuma doğru net $-0.51\,\eta$ haline getirir. Dolayısıyla Adam $+1$ noktasına yakınsarken AMSGrad ve SGD $-1$ noktasına yakınsamalıdır. Aşağıdaki hücre, Adam kötü uç noktadan bile ilklenmesin diye aralığın orta noktası $x = 0$ değerinden başlayarak aynı $1/\sqrt{t}$ azalmasıyla her üç yöntemi de sınar.

<!--en:9b327bb1-->
Burada `alpha` önermedeki $\eta$ rolünü oynar ve $\eta = 0.5 < \sqrt{16/17}$ olduğundan adım büyüklüğü hipotezi sağlanır. Aralığın orta noktasından başlasa bile Adam yine dosdoğru $+1$ noktasına yürür: $t \approx 300$ adımından itibaren her periyotta $+1$ değerine döner ve bir daha asla $0.97$ altına düşmez. Bu sırada AMSGrad ve SGD kararlı biçimde $-1$ optimumuna yaklaşır ve virgülden sonra iki basamağa kadar uyuşur. Bu karşı örnek Adam'ın genel bir dışbükey yakınsama garantisinden yoksun olduğunu kanıtlar; bununla birlikte tipik derin öğrenme problemlerinde başarısızlık öngörüsü olarak değil, bir varlık sonucu olarak okunmalıdır.

<!--en:23148934-->
## Ayrıştırılmış Ağırlık Sönümü

<!--en:b3edf4e9-->
### Bağlı ve Ayrıştırılmış Sönüm

<!--en:724c667f-->
Hemen her modern eğitim reçetesi ağırlık sönümü içerir ve bu durum uyarlamalı bir optimize ediciyi bir tasarım seçimine zorlar: sönüm terimi önkoşullayıcıdan geçmeli midir? SGD altında böyle bir ayrım yoktur. Kayba $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ biçiminde bir $\ell_2$ cezası eklemek gradyana $\lambda \mathbf{w}$ ekler ve ortaya çıkan $\mathbf{w}_t - \eta\,(\mathbf{g}_t + \lambda \mathbf{w}_t) = (1 - \eta\lambda)\, \mathbf{w}_t - \eta\, \mathbf{g}_t$ güncellemesi aynı anda hem kayıp üzerinde bir gradyan adımı hem de ağırlıkların tekdüze büzülmesidir (ağırlıklar için $\mathbf{x}$ yazan :numref:`sec_adamw`). Adam içinde ise bu iki mekanizma birbirinden ayrılır. Cezalı gradyanı :eqref:`eq_mdl-opt-adam` ifadesine besleyip sönüm terimini yalıttığımızda (açıklık için $\beta_1 = 0$ koyarak güncellemenin $-\eta\,(\mathbf{g}_t + \lambda\mathbf{w}_t)/(\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ olmasını sağladığımızda), $i$ koordinatının adım başına büzülmesi şu biçimi alır:

<!--en:de0b11f2-->
Bağlı Adam'da önkoşullayıcı hem kayıp gradyanını hem de ceza gradyanını böler; dolayısıyla bir koordinatın büzülme hızı gradyan ölçeğiyle ters orantılı olur: büyük gradyanlı ağırlıklar neredeyse hiç sönümlenmezken sakin ağırlıklar ağır biçimde sönümlenir. **AdamW** :cite:`Loshchilov.Hutter.2019`, yalnızca kayıp gradyanı önkoşullayıcıdan geçecek ve ağırlık sönümü doğrudan parametrelere etki edecek biçimde iki işlemi ayrıştırır:

<!--en:302a6c6f-->
Artık tıpkı SGD'de olduğu gibi her koordinat adım başına aynı $1 - \eta\lambda$ çarpanıyla küçülür ve moment ortalamaları yalnızca kayıp gradyanını izler.

<!--en:56064a30-->
`torch.optim.Adam(weight_decay=...)` gradyana $\lambda\mathbf{w}$ ekler, yani bağlı kuralı gerçekleştirir. `torch.optim.AdamW` ise :eqref:`eq_mdl-opt-adamw-decoupled` ile verilen ayrıştırılmış kuralı gerçekleştirir.

<!--en:12fe1b77-->
`mx.optimizer.Adam(wd=...)` gradyana $\lambda\mathbf{w}$ ekler, yani bağlı kuralı gerçekleştirir. `mx.optimizer.AdamW` ağırlık sönümünü önkoşullayıcının dışında uygular.

<!--en:dcfaee23-->
Keras'ta `weight_decay` her optimize edicinin bir argümanıdır ve ağırlıklara önkoşullayıcının dışında uygulanır; bu nedenle `keras.optimizers.Adam(weight_decay=...)` ve `keras.optimizers.AdamW` sınıflarının her ikisi de ayrıştırılmış kuralı gerçekleştirir. Bağlı kural kayba açık bir $\ell_2$ cezası eklemeyi gerektirir.

<!--en:b8ef462e-->
`optax.adam` fonksiyonunun ağırlık sönümü argümanı yoktur; ayrıştırılmış kuralı `optax.adamw` gerçekleştirir. Bağlı kural kayıp içinde açık bir ceza terimi ya da Adam görmeden önce gradyana $\lambda\mathbf{w}$ ekleyen `optax.chain(optax.add_decayed_weights(lam), optax.adam(eta))` yapısını gerektirir.

<!--en:20363763-->
:eqref:`eq_mdl-opt-adamw` ifadesinin en keskin sınaması, kayıp gradyanı saf sıfır ortalamalı gürültüden ibaret olan ve tek sistematik sürüklenme olarak ağırlık sönümünü bırakan bir ağırlıktır. Gürültünün standart sapması $\sigma$ ise $\sqrt{\hat{v}} \approx \sigma$ olur; dolayısıyla $T$ adım sonunda bağlı Adam'ın ağırlığı yaklaşık $e^{-\eta\lambda T/\sigma}$ değerine küçültmesini, AdamW'nin ise $\sigma$ değerinden bağımsız olarak her ağırlığı $(1 - \eta\lambda)^T$ değerine küçültmesini bekleriz. Aşağıda tümü $w = 1$ noktasında olmak üzere $\sigma = 10$ gürültü ölçekli $10^4$ ağırlık ile $\sigma = 0.1$ gürültü ölçekli $10^4$ ağırlığı ilkliyor, $\eta = 10^{-3}$ ve $\lambda = 0.1$ ile her iki yöntemi 4000 adım çalıştırıyor ve grup ortalamalarını bu öngörülerle karşılaştırıyoruz.

<!--en:d367a808-->
Tek bir $\lambda$ değeri iki gruba adım başına $10^{-5}$ ve $10^{-3}$ olmak üzere yüz kat farklı bağlı sönüm hızları verir. Gürültülü ağırlıklar öngörüldüğü gibi başlangıç büyüklüklerinin $0.96$ kadarını korurken, sakin ağırlıklar $0.018$ tahmininin biraz üzerinde yaklaşık $0.03$ düzeyine düşer. Bu küçük farkın doğrudan bir nedeni vardır: $w = 1$ yakınında sakin bir ağırlık üzerindeki $\lambda w = 0.1$ ceza gradyanı kendi gürültüsüyle karşılaştırılabilir büyüklüktedir ve kendi $\hat{v}$ değerini şişirerek başlangıçtaki sönümünü yavaşlatır. Buna karşılık AdamW altında her iki grup da tam $0.67 = (1 - \eta\lambda)^{4000}$ değerinde bitirir. AdamW için bu öngörü beklenti anlamında tamdır; çünkü normalleştirilmiş gürültü adımlarının ortalaması sıfırdır ve çarpımsal sönüm her adımda özdeştir.

<!--en:fffcc2e8-->
### Sabit Noktalar

<!--en:31a51a35-->
Saf gürültü deneyinde gradyanlar hiç durulmadığı için durağan nokta yoktur. Tam gradyanlarla ise bir optimize edici durgunluğa ulaşabilir ve bir sabit noktada $\lambda$ şaşırtıcı derecede farklı bir anlam kazanır.

<!--en:a83d47ae-->
**Önerme (bağlı ve ayrıştırılmış sönümün sabit noktaları).** *Bir $\ell$ kaybının $\mathbf{g}(\mathbf{w}) = \nabla\ell(\mathbf{w})$ gradyanı tam (gürültüsüz) ve $\epsilon > 0$ olsun; moment kestirimleri durulduktan sonra güncellemenin sıfır olduğu bir $\mathbf{w}$ noktasına güncellemenin sabit noktası diyelim. (a) $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ üzerindeki Adam'ın $\mathbf{w}$ noktasında bir sabit noktaya sahip olması için gerek ve yeter koşul, cezalı kayıp üzerindeki SGD ile aynı durağan nokta koşulu olan $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ eşitliğidir. (b) AdamW'nin $\mathbf{w}$ noktasında bir sabit noktaya sahip olması için gerek ve yeter koşul, her $i$ koordinatı için şu bağıntının sağlanmasıdır:*

<!--en:b4d018d0-->
*Dolayısıyla AdamW'nin her sabit noktası kesin olarak $|w_i| < 1/\lambda$ kutusunun içinde yer alır ve $\epsilon \to 0$ iken koşul ikili bir ayrıma indirgenir: ya $g_i = 0$ olur ya da $w_i$ işareti $g_i$ işaretinin tersi olmak üzere $|w_i| = 1/\lambda$ sağlanır.*

<!--en:0dbecf85-->
**İspat.** Bir sabit noktada moment ortalamalarına beslenen $\mathbf{u}$ vektörü sabittir; dolayısıyla $\hat{\mathbf{m}}_t \to \mathbf{u}$ ve $\hat{\mathbf{v}}_t \to \mathbf{u}^2$ olur. (a) Bağlı Adam için $\mathbf{u} = \mathbf{g} + \lambda\mathbf{w}$ olduğundan $i$ koordinatının güncellemesi $-\eta\, u_i/(|u_i| + \epsilon)$ değerine yaklaşır ve bu ifade ancak ve ancak $u_i = 0$ iken sıfır olur. (b) AdamW için $\mathbf{u} = \mathbf{g}$ olduğundan $i$ koordinatının güncellemesi $-\eta\lambda w_i - \eta\, g_i/(|g_i| + \epsilon)$ değerine yaklaşır; bunu sıfıra eşitleyip $(|g_i| + \epsilon)/\eta$ ile çarpmak :eqref:`eq_mdl-opt-adamw-fixed-point` bağıntısını verir. Mutlak değer alındığında $|w_i| = |g_i|/\bigl(\lambda(|g_i| + \epsilon)\bigr) < 1/\lambda$ bulunur. $\epsilon \to 0$ limiti alındığında koşul $\lambda w_i |g_i| = -g_i$ biçimine dönüşür ve bu da tam olarak $g_i = 0$ veya $\lambda w_i = -\mathrm{sign}(g_i)$ olduğunda sağlanır. $\blacksquare$

<!--en:05dcd101-->
Bu önerme sabit noktaları karakterize eder; bir sabit noktanın var olduğunu ya da iterasyonların oraya yakınsadığını iddia etmez. Söz konusu ikili ayrım yalnızca bir limit merakı da değildir: $1 - \lambda|w_i| = \epsilon/(|g_i| + \epsilon)$ olduğundan $\epsilon = 10^{-8}$ değerinde her koordinat ya kutu sınırına $\epsilon/|g_i|$ kesri kadar yakın oturur ya da $\epsilon$ mertebesinde bir gradyana sahiptir.

<!--en:f4d7c4be-->
Tek boyutlu bir örnek bu karşıtlığı somutlaştırır. Kısıtsız minimize edicisi $w = 3$ olan $\ell(w) = \tfrac12 (w - 3)^2$ kaybını ele alalım. $\lambda = \tfrac14$ seçildiğinde bağlı Adam $3/(1 + \lambda) = 2.4$ cezalı minimize edicisinde dururken, AdamW $3.0$ noktasında durur: $|w| \le 4$ kutusu bağlayıcı olmadığından ayrıştırılmış sönüm minimize ediciye dokunmaz. $\lambda = 1$ seçildiğinde ise bağlı Adam $1.5$ noktasında dururken AdamW kutunun tam sınırında, $1.0$ değerinde sabitlenir.

<!--en:097017df-->
Böylece $\lambda$ parametresinin iki yorumu birbirinden tamamen ayrılır. Eğitimin gürültü baskın rejiminde AdamW tüm koordinatlara adım başına tekdüze büzülme uygularken, bağlı Adam bunu gradyan ölçeğine göre çarpıtır. Tam gradyanlı sabit noktalarda ise roller tersine döner: bağlı Adam ağırlıklar üzerindeki bir Gauss önselinin sonsal maksimum (MAP) çözümünü (:numref:`sec_mdl-maximum_likelihood`) korurken, AdamW $\lambda$ parametresini bir $\ell_\infty$ kısıt kutusunun $1/\lambda$ yarıçapına dönüştürür :cite:`Xie.Li.2024`. Alıştırma :exref:`ex_mdl-adaptive-stochastic-methods-adamw-linf` bu kutuyu doğrudan kısıtlı optimizasyona bağlar.

<!--en:8ba51c39-->
## Isınma

<!--en:662df56c-->
$t = 1$ adımında Adam'ın yanlılığı düzeltilmiş momentleri $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ ve $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$ olduğundan güncelleme doğrudan $\eta\,\mathrm{sign}(\mathbf{g}_1)$, yani her koordinatta $\eta$ tam büyüklüğünde bir adımdır. Tek bir mini yığının kanıtına dayanarak gradyanı $10^{-6}$ olan bir koordinat, gradyanı $10^3$ olan bir koordinatla aynı mesafeyi kat eder. **Isınma** (warmup), eğitimin açılış adımları boyunca adım büyüklüğünü sıfıra yakın bir düzeyden kademeli olarak artırarak :cite:`Goyal.Dollar.Girshick.ea.2017` bu erken güncellemeleri küçük tutar. Bu erken kararsızlığı $t = 1$ anında tek bir örneğe dayanan $\hat{\mathbf{v}}_t$ önkoşullayıcısına yüklemek cazip görünür. Basit bir deney işin içinde başka bir etkenin bulunduğunu gösterir.

<!--en:91368d6f-->
$\eta$ büyüklüğünde bir adım gerçekten fazla mı büyüktür? Kararlı durum adımı da $\eta$ olan tutarlı gradyanlı bir koordinat için hayır. Ancak gradyanı saf gürültü olan bir koordinat için bu boşa harcanan bir harekettir. Bu boşa hareketin ne kadar büyük olduğunu ölçmek amacıyla her adımda $\mathcal{N}(0, 1)$ dağılımından $2 \times 10^4$ bağımsız gradyan koordinatı çekiyor, varsayılan Adam'ı çalıştırıyor ve $\eta$ biriminde karekök ortalama (RMS) güncellemeyi izliyoruz. Dört eğriyi karşılaştırıyoruz: standart Adam; önkoşullayıcı kestirim hatasını tamamen ortadan kaldırmak üzere $\hat{\mathbf{v}}_t$ yerine tam $\sigma^2 = 1$ varyansı konulan Adam; her iki yanlılık düzeltmesi de kaldırılmış Adam ve ilk $20$ adım boyunca doğrusal ısınmayla çarpılan Adam.

<!--en:8f93d401-->
Standart Adam $1.00\,\eta$ değerinde bir RMS güncellemeyle başlar, $t = 10$ adımında $0.33\,\eta$ düzeyine iner ve yaklaşık elli adım içinde bağımsız birim gürültünün üstel hareketli ortalamasının kararlı durum büyüklüğü olan $\sqrt{(1 - \beta_1)/(1 + \beta_1)}\,\eta = 0.23\,\eta$ düzeyine yerleşir. Dolayısıyla saf gürültülü bir koordinatta Adam'ın açılış adımları kararlı durum büyüklüğünden yaklaşık dört kat büyüktür ve bu geçici evre yaklaşık on adım sürer.

<!--en:1f64076c-->
Suçlu gürültülü önkoşullayıcı mıdır? İkinci eğri hayır yanıtını verir. $\hat{\mathbf{v}}_t$ yerine tam varyansı koymak, RMS güncellemeyi her adımda $0.01$ fark içinde ($2 \times 10^4$ koordinatın örnekleme gürültüsü kadar) değiştirmeden bırakır. Dört katlık şişme, bağımsız gürültünün ortalamasını almak için yaklaşık $1/(1 - \beta_1) = 10$ adıma ihtiyaç duyan *momentum* ortalamasından kaynaklanır. Önkoşullayıcının $t = 1$ adımında gerçekte yaptığı iş farklı ölçeklerdeki koordinatları eşitlemektir; her koordinat $\sigma = 1$ değerini paylaştığında bu etki gizli kalır.

<!--en:0a3d43a1-->
Yanlılık düzeltmesi çok daha belirleyicidir. O olmadığında açılış güncellemesi (:numref:`fig_mdl-opt-bias-correction` içindeki $(1 - \beta_1)/\sqrt{1 - \beta_2}$ çarpanıyla uyumlu biçimde) $3.16\,\eta$ düzeyine sıçrar ve geçici evre on adımdan yüzlerce adıma uzar: düzeltilmemiş $\mathbf{v}_t$ yavaş $1/(1 - \beta_2) = 1000$ zaman ölçeğinde dolduğu için güncelleme $t = 100$ adımında hâlâ yaklaşık $0.75\,\eta$ ve $t = 1000$ adımında $0.29\,\eta$ düzeyindedir. Düzeltmesiz bir optimize edici sırf kendi sıfır ilklemesini geri almak için bin adımlık bir ısınmaya ihtiyaç duyardı. Yanlılık düzeltmesi devredeyken yalnızca $20$ adımlık doğrusal bir rampa geriye kalan şişmeyi dizginler ve ısınma eğrisini baştan sona $0.26\,\eta$ altında tutar.

<!--en:03533d22-->
Bu açıklama büyük ölçekli eğitimde sıkça kullanılan binlerce adımlık ısınmaları değil, onlarca adımlık ısınmaları açıklar. Daha uzun ısınmalar bu gürültü modelinde yer almayan ikinci bir mekanizmaya, yani eğriliğe yanıt verir. Bir adım büyüklüğü ancak en dik eğrilik yönünün dayattığı $2/\lambda_{\max}$ tavanının altında kararlıdır (:numref:`subsec_mdl-quadratic-model`). Rastgele ilklemenin hemen ardından bu eğrilik olağandışı derecede büyük olabilir ve hızla kayabilir; bu nedenle eğitimin ilerleyen aşamalarında güvenli olan bir adım büyüklüğü başlangıçta kararsız kalabilir. :numref:`subsec_scheduler-warmup` gerçek bir sinir ağı üzerinde her iki mekanizmaya yeniden döner ve açılış adım büyüklüklerini doğrudan ölçer.

<!--en:88072fff-->
## Yapılandırılmış Önkoşullayıcılar

<!--en:60b912af-->
### Kronecker Çarpanları

<!--en:ddb91a09-->
Döndürülmüş vadimiz tüm köşegen önkoşullayıcıları yenilgiye uğrattı. Bu bölümdeki yöntemlerin tümü pozitif tanımlı bir $\mathbf{P}_t$ matrisi için $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\, \mathbf{P}_t^{-1} \mathbf{g}_t$ önkoşullu biçimini paylaşır: gradyan inişi $\mathbf{P} = \mathbf{I}$, Newton yöntemi $\nabla^2 f$ Hesse matrisini ve Adam geçmiş gradyanlardan kestirilen köşegen bir matrisi kullanır. Tam bir eğrilik matrisi eksenlerle hizalı olsun ya da olmasın her yöndeki dikliği yakalar, ancak saklanamayacak kadar büyüktür. Tek bir $4096 \times 4096$ ağırlık matrisinde şimdiden $1.7 \times 10^7$ parametre vardır; tam eğrilik matrisi $2.8 \times 10^{14}$ eleman içerir ve çift hassasiyette yaklaşık iki petabayt bellek gerektirir.

<!--en:5459c0b2-->
Bir orta yolu mümkün kılan şey, sinir ağı parametrelerinin matrisler halinde düzenlenmiş olmasıdır. Ağırlık matrisi $\mathbf{W} \in \mathbb{R}^{m \times n}$, girdisi $\mathbf{a} \in \mathbb{R}^n$ ve çıktı gradyanı $\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$ olan doğrusal bir $\mathbf{y} = \mathbf{W}\mathbf{a}$ katmanını ele alalım. $\mathbf{W}$ matrisine göre gradyan, kerte-bir $\boldsymbol{\delta}\mathbf{a}^\top$ dış çarpımıdır. Bir $\mathbf{V}$ matrisinin sütunlarını alt alta dizerek elde edilen vektörü $\mathrm{vec}(\mathbf{V})$ ile gösterirsek, $(i, j)$ bloğu $b_{ij}\mathbf{D}$ olan blok matrise **Kronecker çarpımı** $\mathbf{B} \otimes \mathbf{D}$ denmek üzere $\mathrm{vec}(\boldsymbol{\delta}\mathbf{a}^\top) = \mathbf{a} \otimes \boldsymbol{\delta}$ eşitliği geçerlidir.

<!--en:142468bc-->
Dolayısıyla bu katmanın dış çarpım eğriliği, yani (:numref:`sec_mdl-maximum_likelihood` içinde inceleyeceğimiz) $\mathbb{E}[\nabla\log p\,\nabla\log p^\top]$ Fisher bilgi matrisinin $\mathbf{W}$ ağırlığına karşılık gelen bloğu $\mathbb{E}\bigl[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)\bigr]$ olur. **K-FAC** :cite:`Martens.Grosse.2015`, bu beklentiyi $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top]$ matrisi $n \times n$ boyutlu ve $\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top]$ matrisi $m \times m$ boyutlu olmak üzere $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$ Kronecker çarpımıyla yaklaşıklar. Girdiler ile çıktı gradyanları istatistiksel olarak bağımsız olsaydı bu çarpanlara ayırma tam olurdu; eğitilmiş bir ağda kimse bunun sağlanmasını beklemez, ancak tersi ucuza alınabildiği için bu yaklaşıklama benimsenir.

<!--en:886d89a0-->
Özellikle bir Kronecker çarpımının tersi, sütunları açılmamış gradyan matrisi üzerine doğrudan etki eder. Simetrik tersinir çarpanlar için:

<!--en:bdd447e3-->
Bu özdeşliği doğrulamak için $\mathbf{v}_k$, $\mathbf{V}$ matrisinin $k$. sütunu olmak üzere $\mathbf{D}\mathbf{V}\mathbf{B}$ çarpımının $j$. sütununu $\sum_k b_{kj}\, \mathbf{D}\mathbf{v}_k$ biçiminde yazalım. Bu sütunları alt alta dizmek $(\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$ blok çarpımını üretir; dolayısıyla $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$ olur. Çarpanların simetrisiyle birlikte $(\mathbf{B} \otimes \mathbf{D})^{-1} = \mathbf{B}^{-1} \otimes \mathbf{D}^{-1}$ özelliğini kullanıp $\mathbf{B} = \mathbf{S}_{\mathrm{in}}^{-1}$ ve $\mathbf{D} = \mathbf{S}_{\mathrm{out}}^{-1}$ koyduğumuzda :eqref:`eq_mdl-opt-kronecker` ifadesi elde edilir. Böylece $(mn)^2$ elemanlı bir eğrilik matrisinin tersi, $n$ ve $m$ boyutlarında iki mütevazı matris tersi üzerinden alınır ve uygulanır. Aşağıdaki hücre $4096 \times 4096$ boyutlu katmanımız için bellek ve işlem sayılarını karşılaştırır.

<!--en:65faa8c8-->
Çarpanlara ayırma, depolamayı $2.8 \times 10^{14}$ elemandan $3.4 \times 10^7$ elemana ve ters alma maliyetini $4.7 \times 10^{21}$ işlemden yaklaşık $1.4 \times 10^{11}$ işleme indirir.

<!--en:fa8c223c-->
### K-FAC, Shampoo ve Muon

<!--en:39747b8b-->
Kronecker özdeşliği iki seçimi açık bırakır: hangi matrislerin çarpanlarına ayrılacağı ve bunlara hangi üssün uygulanacağı. Modern yapılandırılmış optimize ediciler, bir katmanın $\mathbf{G}$ gradyan matrisine (pişmanlık çözümlemesindeki skaler $G$ gradyan sınırından ayırt etmek için koyu yazılmıştır) uygulanan iki taraflı $\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-a}$ önkoşullama biçimini paylaşır. Bunlar birlikte Adam'ın köşegen ölçeklemesinden matris düzeyinde normalleştirmeye uzanan doğal bir ilerleme oluşturur.

<!--en:0d6c4c71-->
K-FAC kendi çarpanlarını $a = 1$ üssüyle katman girdilerinin ve çıktı gradyanlarının ikinci momentlerinden kurar. Fisher matrisini metrik olarak kullanan AdaGrad metrik yorumuna karşılık gelen **doğal gradyanı** :cite:`Amari.1998`, yani Fisher bilgi matrisiyle önkoşullamayı yaklaşıklar. Softmax çapraz entropi ve karesel kayıp için (etiketler modelden örneklendiğinde) Fisher matrisi, ağın ikinci türevlerini içeren terimi atan pozitif yarı tanımlı bir Hesse yaklaşıklaması olan Gauss-Newton matrisiyle çakışır. Dolayısıyla bu kayıplar için K-FAC gerçek eğriliği yaklaşıklar.

<!--en:0cf51a1e-->
**Shampoo** :cite:`Gupta.Koren.Singer.2018` bunun yerine AdaGrad ruhuyla sol ve sağ çarpanlarını doğrudan birikmiş gradyan matrislerinden kurar ve $a = \tfrac14$ ile $\mathbf{P}_{\mathrm{l}} = \sum_t \mathbf{G}_t\mathbf{G}_t^\top$ ve $\mathbf{P}_{\mathrm{r}} = \sum_t \mathbf{G}_t^\top\mathbf{G}_t$ tanımlar. **Muon** :cite:`Jordan.Jin.Boza.ea.2024` ise belleksiz Shampoo olarak görülebilir: yalnızca mevcut $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ matrisini (kare ve tersinir varsayılır) kullanarak,

<!--en:5f530062-->
ifadesini, yani $\mathbf{G}$ matrisinin kutupsal çarpanını üretir. $\mathbf{G}$ matrisinin tekil vektörlerini korurken her tekil değeri bire eşitler. Adam güncellemenin koordinatlarını eşitlerken Muon tekil yönlerini eşitler ve koordinat bazında normalleştirmenin aksine bu gönderim satırların ve sütunların ortogonal döndürmeleriyle sıra değişme özelliğine sahiptir (Alıştırma :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`, (d) şıkkı). Bu dikleştirmeyi momentum matrisine uygulayan pratik bir optimize edici olarak Muon ana metinde (:numref:`sec_muon`) ele alınırken, yalnızca matris çarpımlarıyla kutupsal çarpanı hesaplayan Newton-Schulz iterasyonu :numref:`subsec_mdl-orthogonalized-updates` içinde çözümlenir.

<!--en:3bb1f9b7-->
Bu üç yöntemden hiçbiri tam Newton yöntemini yeniden üretmez. Muon ikinci moment matrislerini hiç saklamaz ve adım başına yalnızca birkaç matris çarpımı gerektirir; K-FAC ve Shampoo ise iki çarpanının tersini veya matris kökünü alır ve bu maliyeti tipik olarak birkaç adıma yayarak amorti eder. Üstelik bu bölümdeki her olumlu sonuç, eğriliğin ya koordinat eksenleriyle ya da tekil katmanların Kronecker yapısıyla hizalandığını varsayar. Derin bir sinir ağının gerçek eğriliği ne köşegen ne de sabit olduğundan, bu uyarlamalı yöntemlerin uygulamada neden bu denli iyi çalıştığını açıklamak etkin bir açık soru olmayı sürdürüyor.

<!--en:30ac03ff-->
## Özet

<!--en:ab35c525-->
AdaGrad, RMSProp ve Adam'ı birbirine bağlayan ortak ilke olan her koordinatın güncellemesini geçmiş gradyanlarının karekök ortalamasına bölmek, eğrilik koordinat eksenleriyle hizalandığı sürece koşul sayısını ortadan kaldırır. $\epsilon = 0$ iken Adam'ın iterasyonları koordinat bazında yeniden ölçeklemeye karşı tam anlamıyla değişmezdir; bu özellik hizalı bir vadi üzerinde yalnızca ölçeklemenin en uygun biçimde ayarlanmış ağır top yöntemini bir mertebe farkla geçmesini sağlar. Ne var ki vadiyi $45^\circ$ döndürdüğünüzde bu üstünlük yok olur: yalnızca ölçekleme asla yakınsamaz ve momentumlu Adam ağır topun yaklaşık iki katı adıma ihtiyaç duyar.

<!--en:ca71d1bd-->
Geçmiş gradyanları unutmak ek incelikler doğurur. Dışbükey kayıplardan oluşan periyodik bir dizide Adam'ın kısa ikinci moment belleği onu tanım kümesinin en kötü noktasına sürükleyebilir; bu kusur AMSGrad'ın hareketli maksimumuyla düzeltilir. Ağırlık sönümünde ise bir $\ell_2$ cezasını Adam üzerinden geçirmek MAP sabit noktasını korurken her koordinatın büzülmesini gradyan büyüklüğüyle ters orantılı ölçekler; AdamW sönümü ayrıştırarak her koordinatın adım başına tekdüze küçülmesini sağlar ve tam gradyanlı sabit noktalarda $\lambda$ parametresini bir $\ell_\infty$ kutusunun $1/\lambda$ yarıçapına dönüştürür.

<!--en:9896e968-->
Son olarak saf gürültülü koordinatlarda Adam'ın açılış güncellemeleri, önkoşullayıcıdan değil momentum ortalamasından dolayı kararlı durum büyüklüğünden yaklaşık dört kat büyüktür ve yanlılık düzeltmesini kaldırmak bu şişmeyi yüzlerce adım boyunca çok daha fazla büyütür; uygulamadaki daha uzun ısınmalar ise erken aşama eğriliğini hedef alır. Köşegen ölçeklemenin ötesinde K-FAC, Shampoo ve Muon gibi Kronecker çarpanlı önkoşullayıcılar iki sıkı çarpan kullanarak ağırlık matrisleri içindeki koordinatlar arası yapıyı yakalar; bunlar arasında Muon bir katman güncellemesinin tekil yönlerini birbirine eşitler.

<!--en:2294243a-->
## Alıştırmalar

<!--en:915d4364-->
1. **Metrik yorumundan AdaGrad.** :numref:`sec_mdl-gradient-based-optimization` içindeki Alıştırma :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`, (b) şıkkı, $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P} \mathbf{d}}$ normu altında en dik iniş yönünün $-\mathbf{P}^{-1}\nabla f$ ile orantılı olduğunu göstermişti.
    1. $\mathbf{s}_t = \sum_{\tau \le t} \mathbf{g}_\tau^2$ ile $\mathbf{P}_t = \mathrm{diag}\bigl(\sqrt{\mathbf{s}_t}\bigr) + \epsilon \mathbf{I}$ koyun ve :eqref:`eq_mdl-opt-adagrad` ifadesini elde edin.
    1. Sabit bir $c > 0$ için $f$ amaç fonksiyonunu $cf$ ile değiştirin ve $\epsilon = 0$ alın. AdaGrad güncellemesi nasıl değişir? $\mathbf{P}_t$, $\sqrt{\mathbf{s}_t}$ yerine $\mathbf{s}_t$ üzerinden kurulsaydı nasıl değişirdi? Her ikisini de gradyan inişiyle ve Newton yöntemiyle karşılaştırın.
    1. Bir koordinatın gradyanları $\mathbb{E}[g_{t,i}^2] = \sigma^2$ koşulunu sağlayan bağımsız ve özdeş dağılımlı değişkenler olsun. İki seçimin her biri altında bu koordinatın etkin adımı $t$ cinsinden ne kadar hızlı azalır ve $\sigma$ parametresine nasıl bağlıdır?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`

<!--en:ddefe05e-->
1. **Yoğunlaşmış gradyanlar ve AdaGrad sınırı.** Sabit çarpanlar bir yana bırakıldığında, ayarlanmış küresel adımlı izdüşümlü çevrim içi gradyan inişi $\|\mathbf{g}_t\| \le G$ iken Öklid çapı $D_2$ olan dışbükey bir küme üzerinde $D_2 G \sqrt{T}$ pişmanlığa sahiptir (Alıştırma :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`). Köşegen AdaGrad ise $D_\infty$ kümenin $\ell_\infty$ normundaki çapı olmak üzere $D_\infty \sum_{i=1}^{d} \sqrt{\sum_{t=1}^{T} g_{t,i}^2}$ pişmanlığa sahiptir :cite:`Duchi.Hazan.Singer.2011`. $[-1, 1]^d$ kutusunu ve one-hot gradyanları ele alın: her adımda bağımsız olarak $p_i$ olasılıkla çekilen bir $i$ koordinatı $+1$ veya $-1$ gradyanını alır, diğer tüm koordinatlar ise $0$ alır.
    1. Her iki sınırı da hesaplayın. AdaGrad için her bir karekökün beklentisini Jensen eşitsizliğiyle üstten sınırlayın ve AdaGrad sınırının gradyan inişi sınırına oranının en fazla $\sum_i \sqrt{p_i}/\sqrt{d}$ olduğunu gösterin.
    1. Bu oranı tekdüze $p_i$ dağılımı için ve $d = 10^4$ ile $\alpha \in \{1, 2, 3\}$ olmak üzere $p_i \propto i^{-\alpha}$ Zipf sıklıkları için hesaplayın.
    1. Doğal metindeki sözcük sıklıkları $\alpha \approx 1$ ile Zipf yasasını izler ve bu durumdaki oranınız yaklaşık $0.63$ çıkar. Bir sözcük torbası modeli :numref:`subsec_mdl-per-coordinate` içindeki $\sqrt{d}$ çarpanının ne kadarını elde eder? Hangi gradyan kütlesi dağılımı bu çarpanın tamamını elde ederdi?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`

<!--en:d7f40a1b-->
1. **Elle Reddi örneği.** `online` hücresinde olduğu gibi $C = 4$, $\beta_1 = 0$, önermedeki $\beta_2 = 1/(1 + C^2) = 1/17$ değerlerini alın ve yanlılık düzeltmesi kullanmayın.
    1. Sabit bir $\eta$ adımı, $[-1, 1]$ aralığının iç kısmında bir iterasyon noktası ve periyodik örüntüsüne yerleşmiş bir $v_t$ varsayın. $+C$ adımından sonraki $v$ değerini $v_a$ ile yazın, $v_a$ için üç adımlık özyinelemeyi kapalı biçimde çözün ve metindeki $15.12$, $1.83$, $1.05$ periyodik değerleriyle üç yer değiştirmeyi türetin. SGD'nin üç adet $\eta g_t/C$ adımını hesaplayın. Adam, SGD'ye göre hangi adımları büyütür ve neden?
    1. AMSGrad, $v_t$ yerine $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$ koyar. $\eta_t$ artmayan olduğunda etkin adım $\eta_t/\sqrt{\tilde{v}_t}$ büyüklüğünün de $t$ cinsinden artmayan olduğunu gösterin. Periyodik rejimdeki üç yer değiştirmesini hesaplayın ve net yer değiştirmenin $-0.51\,\eta$ olduğunu gösterin.
    1. Önerme $\eta_t = \eta/\sqrt{t}$ adımları için $\eta < \sqrt{1 - \beta_2}$ koşuluna ihtiyaç duyar. Bunun nerede kullanıldığını gösterin: bir periyoda $x = 1$ noktasından başlayıp $+C$ gradyanından sonra $v \ge (1-\beta_2)C^2$ eşitsizliğini kullanarak periyodun ilk adımının $(0, 1)$ içine düştüğünü ve dolayısıyla izdüşümün bu adıma etki etmediğini gösterin.
   :exlabel:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand`

<!--en:2e9f42d0-->
1. **Çevrim içi gradyan inişinin pişmanlığı.** ● İzdüşümlü çevrim içi gradyan inişi, $\Pi_{\mathcal{C}}$ çapı $D$ olan kapalı dışbükey bir $\mathcal{C}$ kümesi üzerine Öklid izdüşümü, $\|\mathbf{g}_t\| \le G$ ve $\eta_t$ adımları artmayan olmak üzere $\mathbf{g}_t = \nabla f_t(\mathbf{x}_t)$ ile $\mathbf{x}_{t+1} = \Pi_{\mathcal{C}}(\mathbf{x}_t - \eta_t \mathbf{g}_t)$ kuralını uygular :cite:`Zinkevich.2003`.
    1. Pişmanlığın aşağıdaki eşitsizliği sağladığını ispatlayın:

       $$\sum_{t=1}^{T} f_t(\mathbf{x}_t) - \min_{\mathbf{x} \in \mathcal{C}} \sum_{t=1}^{T} f_t(\mathbf{x}) \;\le\; \frac{D^2}{2\eta_T} + \frac{G^2}{2} \sum_{t=1}^{T} \eta_t.$$

       $f_t(\mathbf{x}_t) - f_t(\mathbf{x}) \le \mathbf{g}_t^\top(\mathbf{x}_t - \mathbf{x})$ eşitsizliğinden başlayın ve izdüşümün $\mathcal{C}$ noktalarına olan uzaklıkları artırmadığı özelliğini kullanın.
    1. $\eta_t = D/(G\sqrt{t})$ seçiminin en fazla $\tfrac32 DG\sqrt{T}$ pişmanlık verdiğini ve $\eta_t = c/t$ için sınırın her $c > 0$ değerinde $T$ ile doğrusal büyüdüğünü gösterin.
    1. AdaGrad'ın neden $\mathbf{s}_t$ yerine $\sqrt{\mathbf{s}_t}$ değerine böldüğünü açıklamak için bu iki sınırı Alıştırma :exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`, (c) şıkkındaki azalma hızlarıyla birleştirin.
   :exlabel:`ex_mdl-adaptive-stochastic-methods-regret-ogd`

<!--en:235dcc95-->
1. [code] **Döndürmeye duyarlılık.** ● `#adaptive-stochastic-methods-adam-vs-gd` hücresindeki `rotated` ve `run` fonksiyonları ile güncelleme üreticilerini kullanın.
    1. $\mathbf{R}_\theta(1, 1)^\top$ noktasından başlayan $\mathbf{A}_\theta$ üzerindeki gradyan inişi ve ağır top iterasyonlarının, hizalı vadi üzerindeki iterasyonlarının $\mathbf{R}_\theta$ katı olduğunu ve dolayısıyla adım sayılarının $\theta$ açısına bağlı olmadığını gösterin.
    1. $\theta = \pi/4$ açısında $\beta_1 = 0$ için tablonun ızgarasındaki her $\eta$ değerinde $40{,}000$ adım sonundaki $f$ değerini yazdırın ve metindeki $250\,\eta^2$ değeriyle karşılaştırın. Adam'ın gradyan inişine karşı üstünlüğünden geriye kalan kısmı hangi bileşeni sağlar?
    1. $\theta = \pi/16$ açısında Adam'ın koordinat bazındaki etkin adımlarını yazdırın. Bu küçük döndürme bile neden Adam'ın hizalı vadide kurduğu adım büyüklüğü oranının büyük kısmını ortadan kaldırır?
    1. :numref:`sec_mdl-gradient-based-optimization` içindeki Alıştırma :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms`, $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ olmak üzere $-\mathrm{sign}(\mathbf{g})$ yönünü $\ell_\infty$ normu altındaki en dik yön, $-\mathbf{U}\mathbf{V}^\top$ yönünü ise spektral norm altındaki en dik yön olarak belirler. $\beta_1 = \beta_2 = 0$ ve $\epsilon = 0$ ayarlı Adam'ın $-\mathrm{sign}(\mathbf{g}_t)$ yönünde adım attığını gösterin. Ardından $\mathbf{Q}_1$ ve $\mathbf{Q}_2$ ortogonal matrisler olsun; $\mathbf{G} \mapsto \mathbf{U}\mathbf{V}^\top$ gönderiminin $\mathbf{G} \mapsto \mathbf{Q}_1 \mathbf{G} \mathbf{Q}_2$ gönderimiyle sıra değiştirdiğini gösterin ve işaret gönderiminin sıra değiştirmediği $2 \times 2$ boyutlu bir örnek verin. Bu durum Adam ile karşılaştırıldığında Muon'un döndürmeye duyarlılığı hakkında ne düşündürür?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`

<!--en:990611fd-->
1. [extended] **AdamW'nin örtük $\ell_\infty$ kısıtı.** ●● :numref:`subsec_mdl-decoupled-weight-decay` önermesi, AdamW sabit noktalarının $|w_i| < 1/\lambda$ kutusu içinde ve $\epsilon \to 0$ iken gradyanın sıfır olmadığı her yerde kutunun sınırında yer aldığını bulmuştu. :citet:`Xie.Li.2024`, $\beta_1 \le \beta_2$ koşulunu sağlayan ve toplamı ıraksak, artmayan bir adım çizelgesine sahip tam yığın AdamW yakınsadığında limitinin $\|\mathbf{w}\|_\infty \le 1/\lambda$ kısıtı altında $\min_{\mathbf{w}} \ell(\mathbf{w})$ probleminin bir KKT noktası olduğunu ispatlar.
    1. Olurlu bir $\mathbf{w}$ noktası, her koordinat $|w_i| < 1/\lambda$ ise $\partial_i \ell(\mathbf{w}) = 0$ ve $|w_i| = 1/\lambda$ ise $w_i\, \partial_i \ell(\mathbf{w}) \le 0$ koşulunu sağladığında bu problemin bir KKT noktasıdır (:numref:`sec_mdl-constrained-optimization-duality` koşulları genel durumda türetir). Böyle bir noktada olurlu hiçbir yönün $\ell$ kaybını birinci mertebede azaltmadığını gösterin.
    1. :eqref:`eq_mdl-opt-adamw-fixed-point` ile verilen AdamW koşulunda teoremin ayarı olan $\epsilon = 0$ değerini koyun. $\partial_i \ell \ne 0$ olan bir koordinatın KKT koşullarını sağladığını gösterin. Gradyanı sıfır olan bir koordinat için bu koşul tek başına neden $|w_i| \le 1/\lambda$ eşitsizliğini göstermez?
    1. Düzenlileştirilmemiş kaybın sonlu bir minimize edicisi olmaması için $n = 100$, $d = 5$, standart normal öznitelikler ve $y_i = \mathrm{sign}(\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}})$ etiketleriyle doğrusal olarak ayrılabilir lojistik regresyon verisi üretin. $\lambda \in \{0.05, 0.1, 0.2\}$ için kosinüs çizelgesiyle $10^{-2}$ değerinden $0$ değerine azalan $\eta$ ve $\epsilon = 10^{-16}$ ile tam yığın AdamW'yi $5 \times 10^4$ adım çalıştırın. Sonucu, burada her gradyan adımından sonra her koordinatı $[-1/\lambda, 1/\lambda]$ aralığına kırpan izdüşümlü gradyan inişiyle hesaplanan kutu kısıtlı problemin çözümüyle ve $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ üzerindeki Adam ile karşılaştırın.
    1. AdamW koşularını $10$ ve $50$ büyüklüğünde mini yığın gradyanlarıyla tekrarlayın. İterasyon kutuya göre nerede sonlanır ve neden?
    1. Bu sonuçlara göre AdamW içinde $\lambda$ neyi denetler ve bu durum :numref:`sec_mdl-maximum_likelihood` içindeki $\lambda$ parametresinin Gauss önseli yorumundan nasıl ayrılır?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adamw-linf`

<!--en:a60e1f77-->
1. **Kronecker özdeşliği ve maliyeti.** $\mathrm{vec}$ için sütun dizilimini kullanın.
    1. Çarpımın $j$. sütununu açıkça yazarak $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$ özdeşliğini ve $(\mathbf{B} \otimes \mathbf{D})(\mathbf{B}' \otimes \mathbf{D}') = (\mathbf{B}\mathbf{B}') \otimes (\mathbf{D}\mathbf{D}')$ eşitliğini ispatlayın.
    1. Simetrik tersinir çarpanlar için :eqref:`eq_mdl-opt-kronecker` bağıntısını çıkarın. Simetrik olmayan çarpanlar için ve satır dizilimi için bunun yerini hangi formül alır?
    1. $m \times n$ boyutlu bir katman için tam $mn \times mn$ matrisin tersini alıp uygulamak için gereken işlem sayısını, iki çarpanın tersini alıp :eqref:`eq_mdl-opt-kronecker` ile uygulamanın işlem sayısıyla ($O(m^3 + n^3 + mn(m + n))$) karşılaştırın. Her iki sayımı da $m = n = 4096$ ve $m = 4096$, $n = 16384$ değerlerinde hesaplayın.
    1. Tek bir $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ gradyanı için $\mathbf{P}_{\mathrm{l}} = \mathbf{G}\mathbf{G}^\top$ ve $\mathbf{P}_{\mathrm{r}} = \mathbf{G}^\top\mathbf{G}$ koyun. $\mathbf{P}_{\mathrm{l}}^{-1/4}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-1/4}$ Shampoo adımının $\mathbf{U}\mathbf{V}^\top$ çarpımına eşit olduğunu gösterin. $\mathbf{G}$ kare olmadığında ters dördüncü dereceden kök ne anlama gelmelidir ve sonuç hangi tekil vektörleri korur?

<!--en:f53f2a34-->
[Tartışmalar](https://d2l.discourse.group/t/36829)

<!--en:b694fbe2-->
Uyarlamalı Yöntemler<br>**AdaGrad · RMSProp · Adam ve yanlılık düzeltmesi · ölçek değişmezliği · döndürmeye duyarlılık · AdamW · ısınma · K-FAC ve Muon**

<!--en:9654e43b-->
::: {.slide title="Tek Bir Küresel Öğrenme Oranı Ağları Neden Darboğaza Sokar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:25d8c212-->
Modern sinir ağlarında eğrilikleri katmanlar ve koordinatlar arasında mertebelerce farklılaşan $10^7$ ile $10^{11}$ arasında parametre bulunur. $(1, 1)$ noktasından $f(\mathbf{x}) < 10^{-8}$ düzeyine kadar $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ üzerinde:

<!--en:250c7aad-->
- **En uygun tek adımlı gradyan inişi ($\eta = 2/1001$):** $6{,}160$ adım.

<!--en:c790cd3d-->
- **Ayarlanmış ağır top momentumu:** $296$ adım.

<!--en:2382bcd5-->
- **Koordinat bazında RMS ölçekleme (eksenlerle hizalı):** **$22$ adım**; üstelik $\kappa$ değerini $10^3$ düzeyinden $10^5$ düzeyine çıkarmak yalnızca $6$ adım ekler.

<!--en:dfb2be84-->
- **$45^\circ$ döndürüldüğünde:** Yalnızca ölçekleme **asla** $10^{-8}$ düzeyine ulaşamaz.

<!--en:1b295193-->
::: {.slide title="İdeal Köşegen Önkoşullama ve Gradyan Vekilleri"}

<!--en:a292733c-->
[Koordinat Bazında Ölçekleme]{.kicker}

<!--en:c764f46d-->
Köşegen bir $f(\mathbf{x}) = \tfrac12\sum_i h_i x_i^2$ çanağı üzerinde her koordinat $x_{t+1,i} = (1 - \eta_i h_i)x_{t,i}$ kuralıyla güncellenir:

<!--en:65f5dfc6-->
- **Köşegen Newton ideali:** $\eta_i = 1/h_i$ seçimi 1 adımda sıfıra ulaşır ve $\kappa = h_{\max}/h_{\min}$ koşul sayısını ortadan kaldırır.

<!--en:19092a99-->
- **Bilinmeyen ve gürültülü eğrilikler:** Derin öğrenmede $h_i$ bilinmez ve mini yığın gürültüsüyle maskelenir.

<!--en:090e1d6e-->
- **Gradyan RMS vekili:** $|g_i| = h_i|x_i|$ olduğundan her adımı geçmiş gradyanların hareketli karekök ortalaması $\sqrt{v_{t,i}}$ değerine bölmek, daha dik eksenlere otomatik olarak daha küçük adımlar atar.

<!--en:b1927b21-->
::: {.slide title="AdaGrad: Birikimli Koordinat Bazında Normalleştirme"}

<!--en:260a9800-->
[AdaGrad]{.kicker}

<!--en:25a4f19e-->
**AdaGrad** gradyan karelerinin toplamı $\mathbf{s}_t$ vektörünü eleman bazında biriktirir ve her adımı $\sqrt{s_{t,i}}$ değerine böler:

<!--en:a57928d1-->
- **Nadir ve sık öznitelikler:** $10^4$ adım sonunda yoğun bir öznitelik ($g_{t,1} = \pm 1$) $\eta/100$ adımı alırken, bir kez etkinleşen nadir bir belirteç gömmesi tam $\eta$ adımı alır.

<!--en:46b4d4ab-->
- **Köşegen metrik:** $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$ altında en dik iniş.

<!--en:fa9992cb-->
::: {.slide title="Çevrim İçi Dışbükey Pişmanlık ve AdaGrad'ın Yerleşik Sönümü"}

<!--en:260a9800-2-->
[AdaGrad]{.kicker}

<!--en:20310b10-->
AdaGrad, $\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$ birikimli pişmanlığını minimize eden **çevrim içi dışbükey optimizasyon** için tasarlanır:

<!--en:b5ac5605-->
- **Koordinata uyarlamalı pişmanlık sınırı:** $\ell_\infty$ çapı $D_\infty$ ($D_2 = \sqrt{d}\,D_\infty$) olan bir kutu üzerinde çevrim içi gradyan inişi $O(D_2 G\sqrt{T})$ pişmanlığa ulaşırken, AdaGrad şu sınırı sağlar:
  $$\text{Regret}_T(\text{AdaGrad}) = O\!\left(D_\infty \sum_{i=1}^d \sqrt{\sum_{t=1}^T g_{t,i}^2}\right)$$
  Gradyan kütlesi küçük bir koordinat alt kümesinde yoğunlaştığında (örneğin Zipf sözcük sıklıkları), AdaGrad'ın sınırı $\sqrt{d}$ kata kadar daha küçüktür.

<!--en:97e879f1-->
- **AdaGrad derin ağlarda neden tıkanır?** $\sigma^2$ varyanslı kalıcı mini yığın gürültüsü altında birikimli toplam doğrusal büyür ($s_{t,i} \approx \sigma^2 t$) ve optimize edici minimumdan çok uzakta olsa bile etkin adım büyüklüğü $\eta/(\sigma\sqrt{t})$ değerini durmaksızın sıfıra eritir.

<!--en:92b46ebf-->
::: {.slide title="RMSProp: Karelerin Üstel Hareketli Ortalaması"}

<!--en:574f0b23-->
[RMSProp]{.kicker}

<!--en:347d2c90-->
**RMSProp**, AdaGrad'ın tüm zamanlar toplamını gradyan karelerinin üstel hareketli ortalamasıyla (EMA) değiştirir:

<!--en:226fb179-->
- **Sonlu bellek penceresi:** Geçmiş gradyan karelerinin ağırlığı her $k_{1/2} = \frac{\log 2}{1 - \beta_2}$ adımda bir yarıya iner ($\beta_2 = 0.9$ için $\approx 7$ adım, $\beta_2 = 0.999$ için $\approx 693$ adım).

<!--en:e128daba-->
- **Sıfırlanmayan adımlar:** Etkin adım büyüklükleri durağan gürültü altında sıfırdan uzak kalır ve değişen eğriliği izler.

<!--en:b7ef2396-->
::: {.slide title="Adam: Momentumu RMS Normalleştirmesiyle Birleştirme"}

<!--en:4fdf6ec1-->
[Adam]{.kicker}

<!--en:fc28ac09-->
**Adam**, RMSProp'un ikinci moment üstel hareketli ortalaması $\mathbf{v}_t$ ile birinci moment momentum ortalaması $\mathbf{m}_t$ vektörünü eşleştirir ve her ikisini de sıfır ilklemesine karşı düzeltir:

<!--en:e75da66f-->
- **Standart varsayılanlar:** $\beta_1 = 0.9$ (yarı ömür $\approx 7$ adım), $\beta_2 = 0.999$ (yarı ömür $\approx 693$ adım), $\epsilon = 10^{-8}$.

<!--en:31d19444-->
- **İkili etki:** $\hat{\mathbf{m}}_t$, $\sqrt{\hat{\mathbf{v}}_t}$ ile yeniden ölçeklemeden önce yüksek frekanslı salınımların ortalamasını alır.

<!--en:e318e5f1-->
::: {.slide title="Sıfır İlklemesi Neden Yanlılık Düzeltmesi Gerektirir?"}

<!--en:4fdf6ec1-2-->
[Adam]{.kicker}

<!--en:d0e9eca6-->
Gradyan karesi ölçeği durağan olduğunda ($\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$), geometrik serinin toplanması şu sonucu verir:

<!--en:b13cf763-->
- $\beta_2 = 0.999$ değerinde $\mathbf{v}_{10}$, $\overline{\mathbf{g}^2}$ büyüklüğünün yalnızca $1\%$ kadarını, $\mathbf{v}_{1000}$ ise ancak $63\%$ kadarını taşır.

<!--en:8fdff086-->
- **Düzeltmesiz adım şişmesi:** Her iki düzeltmeyi de kaldırmak güncellemeyi $\frac{1 - \beta_1^t}{\sqrt{1 - \beta_2^t}}$ ile çarpar; $\mathbf{m}_t$ vektörü $\mathbf{v}_t$ vektöründen $100\times$ hızlı dolduğu için bu çarpan $3.16\times$ ($t=1$) değerinden başlayıp **$6.6\times$** ($t=12$) tepe değerine çıkar.

<!--en:4cada730-->
::: {.slide title="Adam'ın Tam Koordinat Ölçek Değişmezliği"}

<!--en:3142969a-->
[Ölçek Değişmezliği]{.kicker}

<!--en:02aab5fa-->
$\epsilon = 0$ ve $\nabla\tilde{f}(\mathbf{x}) = \mathrm{diag}(c_1, \ldots, c_d)\nabla f(\mathbf{x})$ ($c_i > 0$) olduğunda üstel hareketli ortalamaların doğrusallığı $\tilde{m}_{t,i} = c_i m_{t,i}$ ve $\tilde{v}_{t,i} = c_i^2 v_{t,i}$ verir:

<!--en:1a77bd6b-->
- **Özdeş yörüngeler:** $(1, 1)$ noktasından başlayan $\tfrac12(x_1^2 + 1000\,x_2^2)$ üzerindeki Adam, $\tfrac12(x_1^2 + x_2^2)$ yuvarlak küresi üzerindekiyle bire bir aynı $x_{t,1} = x_{t,2}$ yolunu izler.

<!--en:54c5cecd-->
::: {.slide title="Ölçek Değişmezliğinin Sonuçları ve Sınırları"}

<!--en:3142969a-2-->
[Ölçek Değişmezliği]{.kicker}

<!--en:7a7a8004-->
Ölçek değişmezliği teoremini $f(\mathbf{x}) = \tfrac12\sum_{i=1}^d h_i x_i^2$ fonksiyonuna uygulamak, hem Adam'ın eksenlerle hizalı vadilerdeki gücünü hem de yapısal sınırlarını açıklar:

<!--en:cb22dd60-->
- **Eksenlerle hizalı her vadi yuvarlak bir çanaktır:** $\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$ ifadesi $\tfrac12\|\mathbf{x}\|^2$ izotropik küre gradyanının $c_i = h_i$ ile yeniden ölçeklenmiş hali olduğundan, $(1, 1)$ noktasından başlayan $\tfrac12(x_1^2 + 1000\,x_2^2)$ üzerindeki Adam, $\tfrac12(x_1^2 + x_2^2)$ üzerindeki Adam ile *bire bir aynı* $x_{t,1} = x_{t,2}$ yörüngesini izler.

<!--en:c0ace18b-->
- **Eğriliğin yerini uzaklık alır:** İlk adımlar $h_i$ değerinden bağımsız olarak her koordinatı yaklaşık $\pm\eta$ kadar kaydırdığından, iterasyon sayısı $\kappa = h_{\max}/h_{\min}$ yerine $\|\mathbf{x}_0\|_\infty / \eta$ başlangıç uzaklığıyla ölçeklenir.

<!--en:a5b0c075-->
- **Değişmezliğin üç sınırı:**
  1. $|g_{t,i}| \lesssim \epsilon$ düzeyine indiğinde $\epsilon > 0$ değişmezliği bozar.
  2. Adam genel durumda işaret inişi *değildir*: $-\eta\,\mathrm{sign}(\mathbf{g}_t)$ adımına yalnızca $t=1$ anında, $\beta_1 = \beta_2 = 0$ olduğunda veya $|g_{t,i}|$ değeri $\hat{v}_t$ belleği boyunca sabit kaldığında indirgenir.
  3. Değişmezlik yalnızca *köşegen* koordinat ölçeklemeleri için geçerlidir; ortogonal döndürmeler altında çöker.

<!--en:d49581f7-->
::: {.slide title="Adil Karşılaştırma: Hizalı ve 45° Döndürülmüş Vadi"}

<!--en:61096002-->
[Döndürmeye Duyarlılık]{.kicker}

<!--en:069f4ab7-->
Tam $\mu = 1, L = 1000$ özdeğerleri verilen en uygun ayarlı gradyan inişi ve ağır top yöntemleri, eksenlerle hizalı vadi ile $\theta = 45^\circ$ döndürülmüş vadi üzerinde Adam'ın ($\beta_1 = 0$ yalnızca ölçekleme ve $\beta_1 = 0.9$) 7 noktalı öğrenme oranı taramasıyla karşılaştırılır:

<!--en:3e8670ce-->
::: {.slide title="Karşılaştırmanın Analizi: Dayanıklılık ve Döndürme"}

<!--en:61096002-2-->
[Döndürmeye Duyarlılık]{.kicker}

<!--en:d4c5362d-->
- **Hizalı ($\theta = 0^\circ$):** Yalnızca ölçekleme yapan Adam ($\beta_1 = 0$) **$22$ adımda**, varsayılan Adam ($\beta_1 = 0.9$) ise $100\times$ genişliğindeki bir $\eta$ aralığında $165$–$205$ adımda bitirir.

<!--en:e5f02348-->
- **Döndürülmüş ($\theta = 45^\circ$):** Gradyan inişi ($6{,}160$ adım) ve ağır top ($296$ adım) döndürmeyle değişmez kalırken, yalnızca ölçekleme yapan Adam 2 adımlı bir çevrime kilitlenir ve varsayılan Adam $559$–$12{,}862$ adıma yavaşlar.

<!--en:2264e929-->
- **$45^\circ$ köşegen ölçeklemeyi neden bozar?** $(-1, 1)/\sqrt{2}$ dik modu her iki eksene eşit izdüşüm vererek $\hat{v}_{t,1} \approx \hat{v}_{t,2}$ yapar ve köşegen önkoşullayıcıyı bir skalere çökertir.

<!--en:0440115c-->
::: {.slide title="Eğrilik Oranları Boyunca Etkin Adım Büyüklükleri"}

<!--en:61096002-3-->
[Döndürmeye Duyarlılık]{.kicker}

<!--en:0107200e-->
Hizalı vadi üzerinde ($\beta_1 = 0, \eta = 0.1, \epsilon = 0$) Adam, yalnızca gradyan büyüklüklerinden yola çıkarak daha 1. adımda $1000{:}1$ eğrilik oranını keşfeder:

<!--en:eac28b69-->
- $\kappa$ değerini $10^5\times$ artırmak ($1$ $\to$ $10^3$ $\to$ $10^5$) yalnızca $14$ adım eklerken ($40$ $\to$ $48$ $\to$ $54$), $\mathbf{x}_0$ noktasını $100\times$ uzağa taşımak ($1$ $\to$ $100$) adım sayısını $\approx 86\times$ katlar ($48$ $\to$ $4{,}145$).

<!--en:31d4da85-->
::: {.slide title="Reddi'nin Dışbükey Karşı Örneği: Adam Ne Zaman Iraksar?"}

<!--en:b72f7060-->
[Yakınsama Sınırları]{.kicker}

<!--en:5e7d86f7-->
$x \in [-1, 1]$ üzerinde eğimleri her periyotta $+2$ toplamını veren ve biricik optimumu $x^\star = -1$ olan 3 periyotlu $(+4x, -x, -x)$ dışbükey kayıpları ele alınır:

<!--en:a75ecaf2-->
- **Kısa EMA belleği ($\beta_2 = 1/17, \beta_1 = 0$):** $(+4, -1, -1)$ boyunca $\sqrt{v_t}$ değerleri $(3.89, 1.35, 1.02)$ çevrimine yerleşerek $-1.03\eta, +0.74\eta, +0.98\eta$ normalleştirilmiş adımlarını üretir (en kötü nokta $x = +1$ yönünde net sürüklenme **$+0.69\eta > 0$**).

<!--en:57a5cb31-->
- **AMSGrad çözümü:** Hareketli maksimum $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$ kullanımı $\sqrt{\tilde{v}_t} = 3.89$ değerini sabitleyerek $x^\star = -1$ yönündeki $-0.51\eta$ net sürüklenmeyi geri kazandırır.

<!--en:43db8fef-->
::: {.slide title="AMSGrad Hareketli Maksimumla Yakınsamayı Geri Kazandırır"}

<!--en:b72f7060-2-->
[Yakınsama Sınırları]{.kicker}

<!--en:de40e535-->
**AMSGrad**, paydadaki $\mathbf{v}_t$ yerine hareketli maksimum $\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$ değerini koyarak Reddi karşı örneğini onarır ve artmayan $\eta_t / \sqrt{\tilde{\mathbf{v}}_t}$ etkin adımlarını garanti eder:

<!--en:0fa73d66-->
- $\tilde{v}_t$ değeri $15.12$ düzeyinde sabitlendiğinde üç adım $-1.03\eta, +0.26\eta, +0.26\eta$ ($x^\star = -1$ yönünde net sürüklenme $-0.51\eta$) olur; standart Adam $x = +1$ noktasına kilitlenirken AMSGrad, SGD ile uyuşur.

<!--en:1cb52370-->
::: {.slide title="Uyarlamalı Yöntemlerde Ağırlık Sönümü: Bağlı Sönüm ve AdamW"}

<!--en:1fdef517-->
[Ayrıştırılmış Ağırlık Sönümü]{.kicker}

<!--en:de06a05d-->
Yalın SGD'de kayba $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ biçiminde bir $\ell_2$ cezası eklemek ($\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{w}_t$), her adımda ağırlıkları $(1 - \eta\lambda)$ ile çarpmakla özdeştir. Adam'da ise $\lambda\mathbf{w}_t$ terimini $\sqrt{\hat{\mathbf{v}}_t}$ önkoşullayıcısından geçirmek sönümü gradyan ölçeğine bağlar:

<!--en:8073ff85-->
- **Bağlı $\ell_2$ sönümünün kusuru:** Geçmiş gradyanları büyük olan koordinatlar ($\sqrt{\hat{v}_{t,i}} \gg 1$) neredeyse sıfır ağırlık sönümü alırken, sakin koordinatlar ($\sqrt{\hat{v}_{t,i}} \ll 1$) sert biçimde küçültülür.

<!--en:c0526a26-->
- **AdamW güncellemesi (Loshchilov ve Hutter, 2019):**
  $$\mathbf{w}_{t+1} = (1 - \eta\lambda)\,\mathbf{w}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$
  $\mathbf{m}_t$ ve $\mathbf{v}_t$ momentlerine yalnızca veri kaybı gradyanı girerken, çarpımsal $(1 - \eta\lambda)$ büzülmesi tüm parametrelere eşit biçimde etki eder.

<!--en:339f1e6f-->
::: {.slide title="Bağlı Sönüm Gürültü Altında Büzülmeyi Nasıl Çarpıtır?"}

<!--en:1fdef517-2-->
[Ayrıştırılmış Ağırlık Sönümü]{.kicker}

<!--en:096e57bb-->
$w_0 = 1$ noktasında ilklenen ve $T = 4{,}000$ adım boyunca ($\eta = 10^{-3}, \lambda = 0.1$) $\sigma_1 = 10$ ile $\sigma_2 = 0.1$ ölçeklerinde saf sıfır ortalamalı Gauss gradyan gürültüsü alan $10^4$ ağırlıklı iki grup simüle edilir:

<!--en:c86a3eec-->
- Bağlı Adam sakin ağırlıkları $100\times$ daha hızlı sönümlerken (adım başına $10^{-5}$ yerine $10^{-3}$; sonda $0.96$ yerine yaklaşık $0.03$), AdamW her iki grubu da tekdüze biçimde $(1 - \eta\lambda)^T \approx \exp(-0.4) \approx 0.670$ değerine küçültür.

<!--en:b5ab4f4f-->
::: {.slide title="Tam Gradyanlı Sabit Noktalar: MAP ve ℓ∞ Kutusu"}

<!--en:1fdef517-3-->
[Ayrıştırılmış Ağırlık Sönümü]{.kicker}

<!--en:fed116f0-->
Tam gradyanlar durulduğunda ($\hat{\mathbf{m}}_t \to \mathbf{u}, \hat{\mathbf{v}}_t \to \mathbf{u}^2$), bağlı Adam ve AdamW farklı durağan noktalara yakınsar:

<!--en:2b28feef-->
- **Bağlı Adam:** Ancak ve ancak $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ olduğunda sıfırlanır.

<!--en:01558ae1-->
- **Ayrıştırılmış AdamW ($\epsilon \to 0$):** Örtük bir $\min_{\|\mathbf{w}\|_\infty \le 1/\lambda} \ell(\mathbf{w})$ biçimindeki $\ell_\infty$ kutu kısıtının KKT koşullarını dayatır.

<!--en:050a06db-->
::: {.slide title="Açılış Adımlarının Anatomisi ve Öğrenme Oranı Isınması"}

<!--en:88464b8d-->
[Isınma Dinamikleri]{.kicker}

<!--en:fae3482b-->
$t = 1$ adımında yanlılık düzeltmesi $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ ve $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$ verir; dolayısıyla Adam'ın ilk güncellemesi her koordinatta tam bir işaret adımıdır:

<!--en:ba615cc3-->
- **Saf gürültülü koordinatlar $t = 1$ adımında neden $4\times$ uzağa sıçrar?** Gradyanı bağımsız sıfır ortalamalı $g_t \sim \mathcal{N}(0, \sigma^2)$ gürültüsü olan bir koordinatta $t = 1$ adımının RMS büyüklüğü $1.00\,\eta$ değerindedir.

<!--en:b389e874-->
- **Momentum ortalamasının kararlı durum varyansı:** $\mathbf{m}_t = (1 - \beta_1)\sum_{\tau \le t}\beta_1^{t-\tau}g_\tau$ yaklaşık $\sim \frac{1}{1-\beta_1} = 10$ bağımsız örneğin ortalamasını aldığında varyansı $\frac{1 - \beta_1}{1 + \beta_1}\sigma^2$ düzeyine düşer; böylece kararlı durum RMS güncellemesi yalnızca şu değer olur:
  $$\text{RMS}\!\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}}\right) \to \sqrt{\frac{1 - \beta_1}{1 + \beta_1}} = \sqrt{\frac{0.1}{1.9}} \approx 0.23$$

<!--en:0f7f8b3e-->
::: {.slide title="Erken Kararsızlığı Ayrıştırma: Momentum ve Yanlılık"}

<!--en:88464b8d-2-->
[Isınma Dinamikleri]{.kicker}

<!--en:aca4ddae-->
$20{,}000$ bağımsız gürültü koordinatı boyunca RMS güncellemeyi ($\eta$ biriminde) izlemek, momentum penceresinin, yanlılık düzeltmesinin ve doğrusal ısınmanın rollerini birbirinden ayırır:

<!--en:e787d57a-->
::: {.slide title="Erken Kararsızlığı Ayrıştırma: Momentum ve Yanlılık (Devamı)"}

<!--en:88464b8d-3-->
[Isınma Dinamikleri]{.kicker}

<!--en:dbfd61e5-->
- $\hat{\mathbf{v}}_t$ yerine tam $\sigma^2 = 1$ varyansını koymak $1.00 \to 0.23$ eğrisini değiştirmez: gürültülü koordinatlardaki erken adım şişmesi $10$ adımlık momentum penceresinden gelir ($20$ adımlık ısınmayla dizginlenir); derin ağlardaki daha uzun ısınmalar ise yüksek başlangıç Hesse keskinliği $\lambda_{\max}$ değerine karşı koruma sağlar.

<!--en:e154f377-->
::: {.slide title="Köşegen Ölçeklemenin Ötesi: Kronecker Çarpanlı Metrikler"}

<!--en:03593d93-->
[Yapılandırılmış Önkoşullayıcılar]{.kicker}

<!--en:603ac64b-->
Tam bir $d \times d$ önkoşullayıcı için $O(d^2)$ depolama bedeli ödemeden eğriliğin koordinatları karıştırdığı döndürülmüş vadileri ele almak amacıyla, yapılandırılmış yöntemler sinir ağı katmanlarının **matris biçiminden** yararlanır:

<!--en:78c115b8-->
- **Kerte-bir katman gradyanları:** $\mathbf{W} \in \mathbb{R}^{m \times n}$, girdi $\mathbf{a} \in \mathbb{R}^n$ ve çıktı gradyanı $\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$ olan doğrusal bir $\mathbf{y} = \mathbf{W}\mathbf{a}$ katmanında ağırlık gradyanı $\mathbf{G} = \boldsymbol{\delta}\mathbf{a}^\top$ veya sütunları dizilmiş vektör biçiminde $\mathrm{vec}(\mathbf{G}) = \mathbf{a} \otimes \boldsymbol{\delta}$ olur.

<!--en:27c59ab3-->
- **Kronecker çarpanlarına ayırma:** $(mn) \times (mn)$ boyutlu $\mathbb{E}[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)]$ dış çarpım eğriliğini ($\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top] \in \mathbb{R}^{n \times n}$ ve $\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top] \in \mathbb{R}^{m \times m}$ olmak üzere) $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$ ile yaklaşıklamak, önkoşullayıcının tersini alıp uygulamayı iki küçük matris çarpımına indirger:
  $$\big(\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}\big)^{-1}\mathrm{vec}(\mathbf{V}) = \mathrm{vec}\big(\mathbf{S}_{\mathrm{out}}^{-1}\,\mathbf{V}\,\mathbf{S}_{\mathrm{in}}^{-1}\big)$$

<!--en:d1ed3954-->
::: {.slide title="Kronecker Çarpanlarına Ayırmanın Bellek ve FLOP Tasarrufu"}

<!--en:03593d93-2-->
[Yapılandırılmış Önkoşullayıcılar]{.kicker}

<!--en:9822a076-->
Tek bir $4096 \times 4096$ Transformer ağırlık matrisi ($d = mn \approx 1.68 \times 10^7$ parametre) için tam bir $(mn) \times (mn)$ eğrilik matrisi iki adet $4096 \times 4096$ Kronecker çarpanıyla karşılaştırılır:

<!--en:6514b2d5-->
- Kronecker çarpanlarına ayırma depolamayı **$8.4 \times 10^6\times$** ($2.8 \times 10^{14}$ elemandan $3.4 \times 10^7$ elemana), ters alma maliyetini ise **$3.4 \times 10^{10}\times$** ($4.7 \times 10^{21}$ FLOP'tan $1.4 \times 10^{11}$ FLOP'a) azaltır.

<!--en:9548be14-->
::: {.slide title="Önkoşullama Merdiveni: K-FAC, Shampoo, Muon"}

<!--en:03593d93-3-->
[Yapılandırılmış Önkoşullayıcılar]{.kicker}

<!--en:c4bc3293-->
Modern matris optimize edicileri, $m \times n$ boyutlu bir $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ gradyan/momentum matrisine iki taraflı $\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$ önkoşullaması uygular:

<!--en:79e6fe78-->
- **K-FAC ($a = 1$) ve Shampoo ($a = 1/4$):** Satır ve sütun kovaryansları üzerinden Fisher / matris-AdaGrad çarpanlarını yaklaşıklar.

<!--en:14ca6977-->
- **Muon ($\mathbf{U}\mathbf{V}^\top$ kutupsal çarpanı):** Hızlı Newton-Schulz iterasyonlarıyla tüm tekil değerleri $1$ düzeyine eşitler ve keyfi ortogonal döndürmelerle sıra değiştirir.

<!--en:c798e3a3-->
::: {.slide title="Kavram Kontrolü: Ölçek Değişmezliği, AdamW ve Muon"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:d5f3fdb4-->
Uyarlamalı ve matris önkoşullu optimize edicilere ilişkin anlayışınızı sınayın:

<!--en:7e3f3b1c-->
1. $t = 1$ adımında yanlılığı düzeltilmiş Adam ($\epsilon = 10^{-8}$), gradyanı $g_{1,i} = 10^{-6}$ olan bir koordinatı ne kadar hareket ettirir ve $\beta_2 = 0.999$ eski bir gradyan karesinin ağırlığını kaç adım sonra yarıya indirir?

<!--en:3b6989ab-->
2. Tam gradyanlar ve $\lambda = 1$ ile 1B $\ell(w) = \tfrac12(w - 3)^2$ kaybı üzerinde bağlı Adam'ın ($\ell_2$ cezası) ve ayrıştırılmış AdamW'nin ($\epsilon \to 0$) durağan sabit noktası nedir?

<!--en:6fce0983-->
3. $1000{:}1$ vadisini $45^\circ$ döndürmek neden Adam'ın köşegen ölçeklemesini bozarken Muon'un $\mathbf{U}\mathbf{V}^\top$ kutupsal çarpanını eşdeğişken bırakır?

<!--en:399b9ffa-->
**Yanıtlar:** **(1)** $t = 1$ anında $\hat{m}_{1,i}/\sqrt{\hat{v}_{1,i}} = \mathrm{sign}(g_{1,i})$ olduğundan adım büyüklüğü $\eta \frac{10^{-6}}{10^{-6} + 10^{-8}} \approx \mathbf{0.99\,\eta}$ olur. $\beta_2 = 0.999$ için yarı ömür $\frac{\log 2}{1 - 0.999} \approx \mathbf{693\text{ steps}}$ değeridir. **(2) Bağlı Adam** $(w - 3) + \lambda w = 0 \implies w^\star = \frac{3}{1+1} = \mathbf{1.5}$ denklemini çözer. **AdamW** ise kısıtsız $w = 3$ minimize edicisini $|w| \le 1/\lambda = 1$ biçimindeki $\ell_\infty$ kutusuna kırparak $w^\star = \mathbf{1.0}$ noktasında durur. **(3)** $45^\circ$ döndürme koordinatları karıştırır; böylece her iki eksen de dik modu görür ($\hat{v}_1 \approx \hat{v}_2$) ve Adam'ın köşegen önkoşullayıcısı skaler bir birim matrise indirgenir. Buna karşılık $\mathbf{Q}_1\mathbf{G}\mathbf{Q}_2^\top = (\mathbf{Q}_1\mathbf{U})\boldsymbol{\Sigma}(\mathbf{Q}_2\mathbf{V})^\top$ ortogonal döndürmeleri altında kutupsal çarpan $\mathbf{Q}_1(\mathbf{U}\mathbf{V}^\top)\mathbf{Q}_2^\top$ biçimine dönüşerek bazla birlikte temizce döner.

<!--en:912429bf-->
::: {.slide title="Özet: Uyarlamalı ve Yapılandırılmış Önkoşullayıcılar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:b5b0979a-->
| Optimize edici | Önkoşullayıcı / güncelleme biçimi | Değişmezlik özelliği | Bellek ek yükü | Başlıca gücü ve sınırı |

<!--en:96274ca8-->
| **AdaGrad** | $\mathbf{s}_t = \sum_{\tau \le t}\mathbf{g}_\tau^2$, adım $\propto \mathbf{s}_t^{-1/2}\mathbf{g}_t$ | Köşegen koordinat ölçeği | $1$ vektör ($d$) | En uygun seyrek dışbükey pişmanlık; $1/\sqrt{t}$ sönümü derin ağlarda tıkanır |

<!--en:b5b66ecb-->
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | Köşegen koordinat ölçeği | $1$ vektör ($d$) | Sıfırlanmayan adımlar; momentum yumuşatması olmadan gürültülüdür |

<!--en:d7397442-->
| **Adam / AMSGrad** | Yanlılığı düzeltilmiş $\hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | Tam köşegen ölçek ($\epsilon=0$) | $2$ vektör ($2d$) | Eksenlerle hizalı vadilerde hızlı ve dayanıklı; $45^\circ$ döndürmede başarısız |

<!--en:a17d0641-->
| **AdamW** | Ayrıştırılmış $(1-\eta\lambda)\mathbf{w}_t - \eta\hat{\mathbf{m}}_t/\sqrt{\hat{\mathbf{v}}_t}$ | Ölçekler boyunca tekdüze sönüm | $2$ vektör ($2d$) | Transformer modelleri için varsayılan; sabit noktalar $\|\mathbf{w}\|_\infty \le 1/\lambda$ biçimindeki $\ell_\infty$ kutusundadır |

<!--en:1a64a295-->
| **K-FAC / Shampoo** | İki taraflı $\mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$ ($m \times n$ katman) | Katman satır/sütun dönüşümleri | Katman başına $m^2 + n^2$ | Koordinatlar arası ilintileri yakalar; periyodik matris kökleri/tersleri gerektirir |

<!--en:6fe15f13-->
| **Muon** | $\mathbf{M}_t$ matrisinin $\mathbf{U}\mathbf{V}^\top$ ortogonal kutupsal çarpanı | Ortogonal satır/sütun döndürmeleri | $1$ matris ($mn$) | Hızlı Newton–Schulz matris çarpımlarıyla tekil değerleri eşitler |
