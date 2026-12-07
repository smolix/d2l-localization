<!--en:75c07670-->
# Dışbükeylik

<!--en:ff8ee6bf-->
Bir eğitim koşusu tamamlandığında, durduğu nokta hakkında çoğunlukla yalnızca tek bir şey biliriz: kayıp orada artık azalmaz. Güvenli bir adım büyüklüğüne sahip gradyan inişi gradyanın neredeyse sıfır olduğu böyle bir noktaya güvenilir biçimde ulaşır (:numref:`sec_mdl-gradient-based-optimization`); Newton yöntemi ise durağan nokta bir eyer noktası çıksa bile oraya daha hızlı varır (:numref:`sec_mdl-curvature-methods`). Bu garantilerin hiçbiri başka bir yerde çok daha iyi bir noktanın gizlenip gizlenmediğini söylemez. Bu bölümde bir durağan noktanın ne zaman gerçekten mevcut en iyi nokta olduğunu ve gradyan inişinin ona ne kadar hızlı yakınsadığını soruyoruz.

<!--en:3c25e1d1-->
Yalın bir tek boyutlu deney bunun boş bir soru olmadığını gösterir. Rastgele seçilmiş $500$ başlangıç noktasından bire bir aynı gradyan inişi döngüsünü önce $f(x) = (x - \tfrac12)^2$ çanağı, ardından eğik çift kuyu $\phi(x) = (x^2 - 1)^2 + x/2$ üzerinde çalıştırdığımızı varsayalım. Çanak üzerinde her bir koşu aynı minimize ediciye iner. Çift kuyu üzerinde ise koşuların neredeyse yarısı, kaybı küresel minimumun hemen hemen bir tam birim üzerinde kalan daha sığ bir vadide sıkışıp kalır. Mahsur kalan bu koşular yine sıfır gradyana sahiptir ve bir durağanlık garantisinin vaat ettiği tek şey de budur; yalnızca gradyana bakmak yakınlarda daha derin bir vadinin bulunduğuna dair hiçbir ipucu vermez.

<!--en:2e54a59c-->
İki fonksiyon arasındaki fark tek bir geometrik özelliğe dayanır. Çanak üzerindeki herhangi iki nokta arasına çizilen her kiriş grafiğin üzerinde kalırken, çift kuyuda eğrinin altından geçen kirişler bulunur. Kirişleri her zaman grafiğinin üzerinde veya üstünde kalan fonksiyonlara *dışbükey* denir ve bu fonksiyonlar için açılış sorumuz olabilecek en duru yanıta sahiptir: her yerel minimum bir küresel minimumdur. İspatı yalnızca üç satır sürer (:numref:`subsec_mdl-local-global`). Bunun altında daha da kullanışlı bir olgu yatar: dışbükey bir fonksiyona çizilen herhangi bir teğet doğrusu tüm tanım kümesi boyunca grafiğin altında kalır; böylece tek bir noktadaki yerel bilgi fonksiyonu her yerde sınırlar. Bu teğet sınırını gradyan inişinin iterasyonları boyunca toplamak, her başlangıç noktasından geçerli olan yakınsama hızları verir. Rastgele bir değişken üzerinden ortalamasını almak ise olasılık ve bilgi kuramı bölümlerinin temel aracı olan Jensen eşitsizliğini üretir.

<!--en:7a9de611-->
Burada geniş bir alanı tarıyoruz ve her sonuç aynı ağırlığı taşımaz. Üç fikri elinizin altında tutmaya değer: teğet alt sınırı, yerel minimumların küresel olması ve ispatı dışbükeylik bozulduğunda bile ayakta kalan tek bir eşitsizliğe dayanan gradyan inişinin doğrusal yakınsama hızı. Dışbükey kümelerle ve dışbükey fonksiyonlar için üç eşdeğer sınamayla başlıyor, bunların başlıca sonuçlarını türetiyor ve dışbükey kayıpları tanımak için kısa bir kalkülüs kuruyoruz. Derin ağ kayıpları dışbükey olmadığından, kuramın hangi kısımlarının onlara taşındığını sorarak bölümü kapatıyoruz. Aceleniz varsa :numref:`subsec_mdl-three-lenses` içindeki kiriş ve teğet koşullarını okuyup doğrudan :numref:`subsec_mdl-why-convexity-matters` başlığına atlayabilirsiniz. Bölüm boyunca bize iki örnek eşlik edecek: yakınsama hızlarını ölçmek için bölümün süregelen ikinci dereceden fonksiyonu $\tfrac12(x_1^2 + 1000\,x_2^2)$ ve karşısına çıkardığımız her dışbükeylik sınamasında başarısız olan çift kuyu $\phi$.

<!--en:3896d366-->
## Dışbükey Kümeler

<!--en:b850c450-->
Dışbükey fonksiyonlar tanım kümelerindeki noktalar arasındaki doğru parçaları boyunca tanımlandığından, önce bu noktaların yaşadığı kümelerle başlıyoruz. Bir kaybın tanım kümesi, kısıtlı bir problemin olurlu bölgesi ve tüm minimize edicilerin kümesi birer kümedir. Neyse ki yalnızca kısa bir araç kutusuna ihtiyacımız var: bir tanım, üç standart örnek ailesi ve eski dışbükey kümelerden yenilerini inşa etmek için bir kural.

<!--en:21ba3fb9-->
### Tanım ve Örnekler

<!--en:89f8bc2d-->
Geometrik olarak bir küme, herhangi iki noktasını birleştiren düz doğru parçası tümüyle kümenin içinde kalıyorsa dışbükeydir. Biçimsel olarak, $d$ boyutlu noktalardan oluşan bir $C \subseteq \mathbb{R}^d$ kümesi aşağıdaki koşul sağlanıyorsa **dışbükeydir**:

<!--en:274230d2-->
$\theta$ değeri $1$ noktasından $0$ noktasına doğru ilerlerken $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ kombinasyonu $\mathbf{x}$ ile $\mathbf{y}$ arasındaki doğru parçasını tarar. :numref:`fig_mdl-opt-convex-vs-nonconvex-set`, dışbükey bir kümeyi dışbükey olmayan bir hilalle karşılaştırır ve derin öğrenmede en sık karşılaşılan iki dışbükey kümeyi, olasılık simpleksini ve bir yarı uzayı gösterir.

<!--en:eb0bdfd1-->
![Dışbükey ve dışbükey olmayan kümeler. Sol: herhangi iki nokta arasındaki doğru parçasının içeride kaldığı dışbükey bir küme. Orta: iki noktası arasındaki bir kirişin kümenin dışına çıktığı dışbükey olmayan bir hilal. Sağ: her ikisi de dışbükey olan $\{\mathbf{p}\succeq0,\ \mathbf{1}^\top\mathbf{p}=1\}$ olasılık simpleksi ve $\{\mathbf{x}:\mathbf{a}^\top\mathbf{x}\leq b\}$ yarı uzayı.](../img/mdl-opt-convex-vs-nonconvex-set.svg)

<!--en:f2f3f9c0-->
Tanımın neleri dışarıda bıraktığını görmek için $\{\mathbf{x} : 1 \le \|\mathbf{x}\| \le 2\}$ halkasını düşünün. Bu küme hem $(\tfrac32, 0)$ hem de $(-\tfrac32, 0)$ noktasını içerir, oysa orta noktaları olan orijin ortadaki boşluktadır. Tek bir eksik orta nokta bile :eqref:`eq_mdl-opt-convex-set` koşulunu ihlal etmeye yeter.

<!--en:4fa3d563-->
Üç dışbükey küme ailesi bu bölümde karşılaşacağımız neredeyse her şeyi kapsar. Birincisi, herhangi bir $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ hiperdüzlemi ve herhangi bir $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$ yarı uzayı dışbükeydir, çünkü $\mathbf{a}^\top\mathbf{x}$ doğrusaldır: $b$ değerine eşit (veya en fazla $b$) olan iki sayının ağırlıklı ortalaması yine $b$ değerine eşittir (veya en fazla $b$ olur). İkincisi, herhangi bir $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ norm yuvarı üçgen eşitsizliği ve türdeşlik gereği dışbükeydir: $\|\theta\mathbf{x} + (1-\theta)\mathbf{y}\| \le \theta\|\mathbf{x}\| + (1-\theta)\|\mathbf{y}\| \le r$. Bu tek doğrulama hem ağırlık sönümü ve gradyan kırpmanın $\ell_2$ yuvarlarını hem de seyreklik üreten düzenlileştirmenin $\ell_1$ yuvarlarını kapsar. Üçüncüsü, $\mathbf{p} \succeq 0$ gösteriminin her elemanın negatif olmadığını ifade ettiği $\Delta = \{\mathbf{p} \in \mathbb{R}^d : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$ olasılık simpleksidir. Dikkat ağırlıkları, sınıf olasılıkları ve karışım ağırlıklarının tümü $\Delta$ üzerinde yaşar ve dışbükeyliği doğrudan bir sonraki kuralımızdan çıkar.

<!--en:3df53121-->
### Eski Dışbükey Kümelerden Yenileri

<!--en:e068cc9e-->
Sonlu ya da sonsuz herhangi bir dışbükey küme ailesinin kesişimi her zaman dışbükeydir. İki nokta kesişimde yer alıyorsa ailenin her kümesinde yer alıyor demektir; dolayısıyla aralarındaki doğru parçası her kümenin ve böylece kesişimin içinde kalır. Sezgisel olarak dışbükey bir kümede girinti yoktur ve girintisiz bir kümeyi bir başka girintisiz kümeyle yontmak yeni bir girinti yaratamaz. Birleşimlerin ise böyle bir garantisi yoktur: $[0,1] \cup [2,3]$ iki dışbükey aralığın birleşimidir, ancak $1$ ile $2$ arasındaki doğru parçası kümenin dışına çıkar.

<!--en:f6a475ab-->
Bu tek kesişim kuralı iki merkezi kümeyi aynı anda belgeler. Olasılık simpleksi bir hiperdüzlem ($\mathbf{1}^\top\mathbf{p} = 1$) ile $d$ yarı uzayın ($-p_i \le 0$) kesişimidir, dolayısıyla dışbükeydir. Benzer biçimde, simetrik pozitif yarı tanımlı (PSD) matrisler kümesi de sonsuz sayıda yarı uzayın kesişimi olduğu için dışbükeydir: her sabit $\mathbf{z}$ vektörü için $\mathbf{z}^\top \mathbf{A} \mathbf{z} \ge 0$ kısıtı, $\mathbf{A}$ matrisinin elemanlarında tek bir doğrusal eşitsizliktir.

<!--en:44646dcb-->
Dışbükey bir kümeyi içeriden dışarıya doğru da inşa edebiliriz. Bir $S$ kümesinin **dışbükey zarfı**, $\theta_i \ge 0$ ve $\sum_i \theta_i = 1$ koşuluyla $\mathbf{x}_i \in S$ noktalarının tüm $\sum_i \theta_i \mathbf{x}_i$ ağırlıklı ortalamalarının topluluğudur. Bu küme dışbükeydir ve aslında $S$ kümesini içeren en küçük dışbükey kümedir (Alıştırma :exref:`ex_mdl-convexity-prove-jensen-s-finite`). Bu açıdan bakıldığında olasılık simpleksi, $\mathbf{e}_1, \ldots, \mathbf{e}_d$ standart taban vektörlerinin dışbükey zarfından ibarettir: her olasılık dağılımı kesinliklerin ağırlıklı bir ortalamasıdır.

<!--en:533dffd2-->
## Dışbükey Fonksiyonlar

<!--en:f9e4bff9-->
Tıpkı dışbükey bir kümenin girintisiz olması gibi, dışbükey bir fonksiyon da grafiği ikinci bir vadiye hiç dalmadan yukarı doğru bükülen fonksiyondur. Şimdi dışbükeylik için sırasıyla sıfır, bir ve iki türev gerektiren üç eşdeğer sınama ve ardından iki incelikli uzantı geliştireceğiz: gradyan inişinin ne kadar hızlı yakınsadığını belirleyen güçlü dışbükeylik ve köşeli kayıpları ele alan alt gradyanlar. Üç sınamadan yalnızca birini aklınızda tutacaksanız bu ikincisi olsun: teğet alt sınırı bu bölümdeki neredeyse her ispatın arkasındaki motordur.

<!--en:8ef3421c-->
### Kiriş Koşulu

<!--en:e91f5187-->
İlk sınama hiç türev gerektirmez; bu da düzgün amaç fonksiyonlarına olduğu kadar mutlak değere ve menteşe kaybına da aynı kolaylıkla uygulanabileceği anlamına gelir. Dışbükey bir $C$ tanım kümesi üzerindeki bir $f : C \to \mathbb{R}$ fonksiyonu, grafiği iki noktasını birleştiren her kirişin üzerinde veya altında kalıyorsa **dışbükeydir**:

<!--en:9857a3e8-->
Burada sol taraf $f$ fonksiyonunu $\mathbf{x}$ ile $\mathbf{y}$ arasındaki doğru parçası üzerindeki bir noktada hesaplarken, sağ taraf $(\mathbf{x}, f(\mathbf{x}))$ ile $(\mathbf{y}, f(\mathbf{y}))$ noktalarını birleştiren düz kirişin tam o noktanın üzerindeki yüksekliğini verir. Somut bir durumu kontrol edelim: $x = 0$, $y = 2$ ve $\theta = \tfrac12$ ile $f(x) = x^2$ için grafik $f(1) = 1$ yüksekliğinde otururken kiriş $\tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$ yüksekliğinde oturur ve gerçekten de $1 \le 2$ olur. Keyfi $x$, $y$ ve $\theta$ için kareleri açmak kiriş ile grafik arasındaki yükseklik farkının şu olduğunu gösterir:

<!--en:6fdc76d6-->
Dolayısıyla $x^2$ dışbükeydir ve iki nokta arasındaki ayrılıkla ikinci dereceden büyüyen bir farka sahiptir. Tam bu ifadeyle kısa süre sonra Jensen eşitsizliğindeki varyans olarak yeniden karşılaşacağız.

<!--en:ba992571-->
Yakın iki kavramı hemen adlandırmaya değer. :eqref:`eq_mdl-opt-chord` eşitsizliği $\mathbf{x} \neq \mathbf{y}$ ve $\theta \in (0, 1)$ olduğunda kesin olarak sağlanıyorsa $f$ fonksiyonuna **katı dışbükey**, $-f$ dışbükeyse $f$ fonksiyonuna **içbükey** deriz. Doğrusal bir $f(x) = x$ fonksiyonunun dışbükey (ve içbükey) olduğuna, ancak her kiriş doğrudan grafiğinin üzerinde yattığı için katı dışbükey olmadığına dikkat edin. Ayrıca $C$ tanım kümesinin neden dışbükey olması gerektiğine de dikkat edin: bu koşul olmadan $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ ara noktası $f$ fonksiyonunun tanımlı olduğu kümeye ait bile olmayabilir.

<!--en:6cff0c2c-->
Dışbükey fonksiyonlar ve dışbükey kümeler aynı geometrik madalyonun iki yüzüdür. $f$ fonksiyonunun **üstgrafiği**, grafiğinin üzerindeki ve üstündeki bölgedir: $\{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$. Bir $f$ fonksiyonunun dışbükey olması için gerek ve yeter koşul üstgrafiğinin dışbükey bir küme olmasıdır; çünkü üstgrafiğin iki noktası arasındaki bir kiriş tam olarak :eqref:`eq_mdl-opt-chord` sağlandığında grafiğin üzerinde kalır. Dışbükeylik, fonksiyonlardan kümelere $\{\mathbf{x} \in C : f(\mathbf{x}) \le c\}$ **alt seviye kümeleri** aracılığıyla da geçer: $f(\mathbf{x}) \le c$ ve $f(\mathbf{y}) \le c$ ise kiriş eşitsizliği doğrudan $f(\theta\mathbf{x} + (1-\theta)\mathbf{y}) \le \theta c + (1-\theta) c = c$ verir. Dışbükey bir $g$ ile verilen herhangi bir $g(\mathbf{x}) \le 0$ eşitsizlik kısıtının kendiliğinden dışbükey bir olurlu bölge tanımlamasının nedeni budur. :numref:`fig_mdl-opt-epigraph-sublevel`(a) bir parabol için her iki kümeyi de gösterir.

<!--en:51ced664-->
![Üstgrafikler ve alt seviye kümeleri. (a) Dışbükey $f(x) = \tfrac12 x^2 + \tfrac14$ fonksiyonunun üstgrafiği (taralı, yukarı doğru sınırsız uzanır) dışbükey bir kümedir; bu nedenle herhangi iki noktası arasındaki kiriş kümenin içinde kalır. Üstgrafiği $c$ yüksekliğinde kesip $x$ eksenine izdüşürmek $\{f \le c\}$ alt seviye kümesini verir. (b) $f(x) = \sqrt{|x|}$ fonksiyonunun her alt seviye kümesi bir aralıktır, ancak üstgrafiği dışbükey değildir: kirişin orta noktası grafiğin altında kalır.](../img/mdl-opt-epigraph-sublevel.svg)

<!--en:cfa27d6b-->
Bununla birlikte dikkatli olun: tersi geçerli değildir. $f(x) = \sqrt{|x|}$ fonksiyonunun her alt seviye kümesi dışbükey bir $\{|x| \le c^2\}$ aralığıdır, oysa $f$ fonksiyonunun kendisi dışbükey değildir. $x = 0$, $y = 1$ ve $\theta = \tfrac12$ değerlerinde grafik $\sqrt{1/2} \approx 0.71$ düzeyinde otururken kiriş onun altında $0.5$ düzeyinde kalır (:numref:`fig_mdl-opt-epigraph-sublevel`(b)).

<!--en:2a5e20d5-->
### Yerel Minimumlar Küreseldir

<!--en:11cd2ece-->
Dikkat çekici biçimde, yalnızca kiriş koşulu bile açılışta ortaya attığımız soruyu yanıtlamaya yeter. :numref:`fig_mdl-opt-local-equals-global` iki yüzeyi karşılaştırır: dışbükey bir amaç fonksiyonundaki tek çanağa karşılık çift kuyudaki yarışan iki çanak.

<!--en:4d0516ac-->
![(a) Dışbükey bir amaç fonksiyonunda küçük sabit adımlı gradyan inişi her iki başlangıçtan da küresel minimize ediciye ulaşır. (b) Bir çift kuyuda farklı başlangıçlardan uygulanan aynı güncelleme farklı minimumlara ulaşır; çanaklar yerel maksimumda birleşir.](../img/mdl-opt-local-equals-global.svg)

<!--en:14171149-->
**Önerme (yerel minimumlar küreseldir).** *$f$ dışbükey bir $C$ kümesi üzerinde dışbükeyse, $f$ fonksiyonunun $C$ üzerindeki her yerel minimize edicisi bir küresel minimize edicidir.*

<!--en:14a5c097-->
**İspat.** $\mathbf{x}^\star$ bir yerel minimize edici ve $\mathbf{y} \in C$ başka herhangi bir nokta olsun. Yeterince küçük $\theta > 0$ için $\mathbf{y}$ yönündeki doğru parçası üzerinde yer alan $\mathbf{z}_\theta = (1-\theta)\mathbf{x}^\star + \theta\mathbf{y}$ noktası, $\mathbf{x}^\star$ noktasının minimal olduğu komşuluğun içine düşer. Yerel minimalliği kiriş eşitsizliğiyle birleştirmek şunu verir:

<!--en:b27b891b-->
Her iki taraftan $(1-\theta)f(\mathbf{x}^\star)$ çıkarıp $\theta > 0$ değerine bölerek $f(\mathbf{x}^\star) \le f(\mathbf{y})$ elde ederiz. $\blacksquare$

<!--en:6c1143fe-->
Geometrik tablo da aynı ölçüde berraktır: $C$ içinde herhangi bir yerde kesin olarak daha iyi bir $\mathbf{y}$ noktası bulunsaydı, $\mathbf{x}^\star$ noktasından $\mathbf{y}$ yönüne çizilen kiriş hemen aşağı doğru eğimlenir, grafiği $\mathbf{x}^\star$ noktasına istenildiği kadar yakın yerlerde $f(\mathbf{x}^\star)$ değerinin altına iter ve yerel minimallikle çelişirdi.

<!--en:f62d9851-->
Şimdi açılıştaki deneyi çalıştıralım ve önermenin sayısal olarak nasıl işlediğini görelim. Aynı gradyan inişi döngüsünü ($0.05$ adım büyüklüğü, $600$ adım), $[-1.5, 1.5]$ aralığından birörnek çekilen aynı $500$ başlangıç noktasından hem $(x - \tfrac12)^2$ çanağına hem de çift kuyu $\phi$ fonksiyonuna uyguluyoruz. Adım küçük olduğundan her iterasyon orta tümseğin üzerinden atlamadan yokuş aşağı yuvarlanır; dolayısıyla $\phi$ üzerindeki bir koşu yerel maksimumun hangi tarafında başladıysa o taraftaki kuyuya inmelidir. Söz konusu yerel maksimumu $\phi'(x) = 4x^3 - 4x + \tfrac12$ türevinin bir kökü olarak hesaplıyor ve onun sağına düşen başlangıçların oranının daha sığ olan sağ kuyuda sonlanan koşuların oranıyla örtüşüp örtüşmediğini kontrol ediyoruz.

<!--en:46aa4227-->
Çanak üzerinde $500$ koşunun tamamı sayısal yuvarlama payı içinde $x = 0.5$ noktasına yakınsar. Çift kuyu üzerinde ise koşular net biçimde iki kampa ayrılır: biri $\phi \approx -0.515$ ile $x \approx -1.0575$ noktasında, diğeri ise neredeyse bir tam birim daha kötü olan $\phi \approx 0.483$ ile $x \approx 0.9304$ noktasında toplanır. İki çanağı ayıran yerel maksimum $x \approx 0.127$ konumunda oturur; dolayısıyla birörnek başlangıçların $(1.5 - 0.127)/3 \approx 0.458$ kesri onun sağına düşer. Rastgele çekilişler boyunca gözlenen pay $46\%$ değerinin birkaç yüzde puanı yakınında gezinerek $500$ başlangıcın örnekleme gürültüsüne kadar kuramsal öngörüyle örtüşür.

<!--en:8ec25432-->
Her iki deney de bire bir aynı optimize ediciyi çalıştırdı; değişen tek şey amaç fonksiyonuydu. Dışbükeylik ikinci çanağı ortadan kaldırır, ancak tek başına gradyan inişinin minimize ediciye ulaşacağını garanti etmez; bunun için :numref:`subsec_mdl-gd-smoothness` içinde olduğu gibi yine düzgünlük ve güvenli bir adım büyüklüğü gerekir.

<!--en:a849caf9-->
### Birinci Mertebe Koşul

<!--en:65c97375-->
Kiriş koşulu hiç türev gerektirmeme erdemine sahiptir, ancak optimizasyon ispatları gradyanlardan inşa edilir. $f$ türevlenebilir olduğunda dışbükeylik eşdeğer bir birinci mertebe biçim alır: herhangi bir noktadaki teğet hiperdüzlem fonksiyonun *küresel bir alt kestirimcisidir*,

<!--en:84f06534-->
Bunu $x = 1$ noktasında $f(x) = x^2$ üzerinde kontrol edin: teğet doğrusu $1 + 2(y - 1) = 2y - 1$ olur ve grafik ile teğet arasındaki düşey fark her $y$ için $y^2 - (2y - 1) = (y - 1)^2 \ge 0$ değerini alır. :eqref:`eq_mdl-opt-first-order` bağıntısının ne kadar güçlü bir ifade olduğunu takdir etmek için bir an durun: tek bir $\mathbf{x}$ noktasında hesaplanan tek bir gradyan, tanım kümesindeki diğer her noktada $f$ fonksiyonunu alttan sınırlar. Bu bölümün geri kalanındaki neredeyse her ispat bu tek eşitsizliğe dayanır. :numref:`fig_mdl-opt-chord-above-graph` ilk iki sınamayı yan yana koyar: kirişler grafiğin üzerinde, teğetler ise altında kalır.

<!--en:992465aa-->
![İki eşdeğer koşul. (a) Grafiğin iki noktasını birleştiren kiriş grafiğin üzerinde kalır: $f(\theta\mathbf{x}+(1-\theta)\mathbf{y})\le\theta f(\mathbf{x})+(1-\theta)f(\mathbf{y})$. (b) Herhangi bir noktadaki teğet grafiğin altında kalır: $f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$.](../img/mdl-opt-chord-above-graph.svg)

<!--en:995af2b5-->
### İkinci Mertebe Koşul

<!--en:237024ae-->
Düzgün amaç fonksiyonları için dışbükeyliği doğrulamanın en hızlı yolu genellikle bir matris sınamasıdır. $f$ **açık** dışbükey bir $C$ tanım kümesi üzerinde iki kez türevlenebilir olduğunda, $f$ fonksiyonunun dışbükey olması için gerek ve yeter koşul Hesse matrisinin her yerde pozitif yarı tanımlı olmasıdır:

<!--en:767c0037-->
Tek boyutta bu koşul tanıdık $f''(x) \ge 0$ kalkülüs kuralına indirgenir: eğri yukarı doğru bükülür. $d$ boyutta ise $\mathbf{x}$ üzerinden geçen her tek boyutlu kesitin yukarı doğru büküldüğünü söyler; çünkü $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v}$, $\mathbf{v}$ yönündeki doğru boyunca $f$ fonksiyonunun ikinci türevidir (:numref:`sec_mdl-multivariable_calculus`).

<!--en:11f5ca83-->
Bu matris sınaması üç temel örneği anında çözüme kavuşturur. Birincisi, simetrik $\mathbf{A}$ matrisine sahip ikinci dereceden $\tfrac12\mathbf{x}^\top \mathbf{A} \mathbf{x} + \mathbf{b}^\top\mathbf{x}$ fonksiyonunun sabit Hesse matrisi $\mathbf{A}$ olduğundan, dışbükey olması için gerek ve yeter koşul $\mathbf{A} \succeq 0$ olmasıdır. İkincisi, bir $\mathbf{X} \in \mathbb{R}^{n \times d}$ tasarım matrisi ($n$ örnek, $d$ ağırlık) için $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ en küçük kareler kaybının Hesse matrisi $\mathbf{X}^\top \mathbf{X}$ olup her $\mathbf{v}$ için $\mathbf{v}^\top \mathbf{X}^\top\mathbf{X} \mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$ sağlandığından en küçük kareler her zaman dışbükeydir (:numref:`subsec_mdl-psd`). Üçüncüsü, $e^x$, $-\log x$ ve $x \log x$ skaler fonksiyonlarının tümü kendi tanım kümeleri üzerinde dışbükeydir; çünkü ikinci türevleri olan $e^x$, $1/x^2$ ve $1/x$ her yerde pozitiftir.

<!--en:16be4dec-->
$C$ tanım kümesinin açık olması konusunda neden ısrar ettik? Daha düşük boyutlu bir tanım kümesinde yalnızca $C$ içinde kalan yönler önem taşır: örneğin $x^2 - y^2$ fonksiyonunun iki boyutlu tam Hesse matrisi belirsiz olduğu halde, $y = 0$ doğrusuna kısıtlandığında fonksiyon dışbükeydir.

<!--en:cd477d12-->
Şimdi üç sınamanın da bire bir aynı fonksiyon sınıfını seçtiğini doğruluyoruz. İspat dört kısa bölümden oluşur ve hatırlamaya değer olan ikincisidir: teğet sınırını bir kirişin *ara* noktasında uygulamak gradyan terimlerinin sadeleşmesini sağlar; Jensen eşitsizliğini ispatlamak için de aynı fikri kullanacağız.

<!--en:986a4d51-->
**Önerme (üç karakterizasyon örtüşür).** *$f$, açık dışbükey bir $C$ tanım kümesi üzerinde türevlenebilir olsun. Bu durumda :eqref:`eq_mdl-opt-chord` kiriş koşulu ile :eqref:`eq_mdl-opt-first-order` birinci mertebe koşulu eşdeğerdir. $f$ iki kez türevlenebilir ise her ikisi de $C$ üzerinde $\nabla^2 f(\mathbf{x}) \succeq 0$ koşuluna eşdeğerdir.*

<!--en:e4bcfe29-->
**İspat.** *(Kiriş $\Rightarrow$ birinci mertebe.)* $\mathbf{x}, \mathbf{y} \in C$ ve $\theta \in (0, 1]$ sabitleyelim. Kiriş eşitsizliğini $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$ ara noktasında uygulayıp her iki taraftan $f(\mathbf{x})$ çıkaralım ve $\theta$ değerine bölelim:

<!--en:d53a5641-->
$\theta \downarrow 0$ limitinde sol taraf $\nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$ yönlü türevine yaklaşır ve :eqref:`eq_mdl-opt-first-order` elde edilir.

<!--en:e0c7e4fb-->
*(Birinci mertebe $\Rightarrow$ kiriş.)* $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$ koyalım ve $\mathbf{z}$ noktasındaki teğet alt sınırını her bir uç noktaya doğru birer kez olmak üzere iki kez uygulayalım:

<!--en:82d30ac3-->
İlk eşitsizliği $\theta$ ile, ikincisini $1 - \theta$ ile çarpıp toplayalım. Doğrusal terimler birleşerek $\nabla f(\mathbf{z})^\top(\theta\mathbf{x} + (1-\theta)\mathbf{y} - \mathbf{z}) = 0$ verir ve geriye :eqref:`eq_mdl-opt-chord` kalır.

<!--en:477e3ca3-->
*(İkinci mertebe $\Rightarrow$ birinci mertebe.)* $g(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$ tanımlayarak $f$ fonksiyonunu $\mathbf{x}$ ile $\mathbf{y}$ arasındaki doğru parçasına kısıtlayalım. İkinci türevi $g''(t) = (\mathbf{y} - \mathbf{x})^\top \nabla^2 f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))\,(\mathbf{y} - \mathbf{x}) \ge 0$ olur. Lagrange kalanlı Taylor teoremi gereği (:numref:`sec_mdl-single_variable_calculus`), bir $\tau \in (0, 1)$ için $g(1) = g(0) + g'(0) + \tfrac12 g''(\tau)$ eşitliği geçerlidir. Negatif olmayan kalan terimini atmak :eqref:`eq_mdl-opt-first-order` bağıntısını verir.

<!--en:9e1372f8-->
*(Birinci mertebe $\Rightarrow$ ikinci mertebe.)* Çelişki elde etmek amacıyla bir $\mathbf{x} \in C$ noktası ve bir $\mathbf{v}$ yönü için $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v} < 0$ olduğunu varsayalım. $f$ fonksiyonunu $\mathbf{v}$ boyunca açmak şunu verir:

<!--en:27160f2f-->
Yeterince küçük $t > 0$ için negatif ikinci dereceden terim $o(t^2)$ kalanına baskın çıkar; böylece $f(\mathbf{x} + t\mathbf{v})$ değeri $f(\mathbf{x}) + t \nabla f(\mathbf{x})^\top\mathbf{v}$ teğet değerinin kesin olarak altına düşer ve :eqref:`eq_mdl-opt-first-order` ile çelişir. $\blacksquare$

<!--en:ef309e68-->
### Üç Sınamanın Sayısal Kontrolü

<!--en:1d016cbd-->
Üç sınamayı da iki kayıp üzerinde sayısal olarak çalıştıralım: $n = 20$ rastgele örnek ve $d = 2$ ağırlığa sahip $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ en küçük kareler amacı ile açılış deneyimizdeki çift kuyu $\phi$. En küçük kareler için ihlallerin tam formüllerini zaten biliyoruz: kareleri $x^2$ için yaptığımız gibi açmak, kiriş farkını (grafik eksi kiriş) $-\tfrac12\theta(1-\theta)\|\mathbf{X}(\mathbf{u} - \mathbf{v})\|^2$ ve teğet farkını (teğet eksi grafik) $-\tfrac12\|\mathbf{X}(\mathbf{v} - \mathbf{u})\|^2$ olarak verir; ikisi de pozitif değildir. Aşağıdaki kod her kayıp için $[-1.5, 1.5]^d$ içinde $1{,}000$ rastgele kiriş ve teğet örnekler, her türden en büyük ihlali raporlar ve örneklenen noktalar boyunca en küçük Hesse özdeğerini kontrol eder.

<!--en:8db38376-->
En küçük karelerde örneklenen tek bir kiriş bile grafiğin altına inmez, hiçbir teğet grafiğin üzerine çıkmaz ve Hesse özdeğerleri tam da cebirin öngördüğü gibi pozitif kalır. Çift kuyu ise üç kontrolde de başarısız olur: en kötü kirişi iki vadideki noktalar arasında grafiğin neredeyse bir birim altından geçer, teğetleri eğriyi delip geçer ve ikinci türevi $\phi''(0) = -4$ olan orta tümsekte $-4$ yakınına düşer. Bununla birlikte sınamalar arasındaki bakışımsızlığa dikkat edin. Rastgele örnekleme dışbükeyliği *çürütebilir*, nitekim tek bir kötü kiriş $\phi$ için eksiksiz bir karşı örnektir, ancak dışbükeyliği asla *ispatlayamaz*; en küçük kareler için yalnızca bir ihlal bulamaz. En küçük kareler için dışbükeyliği ispatlayan şey Hesse sınamasıdır, çünkü $\mathbf{X}^\top \mathbf{X}$ her $\mathbf{w}$ noktasında aynı PSD matristir.

<!--en:f2f22fcf-->
### Katı ve Güçlü Dışbükeylik

<!--en:a6b7b66f-->
Yalın dışbükeylik yine de istenildiği kadar yatay bölgelere izin verir ve yatay bir bölgede gradyan inişi istenildiği kadar yavaş sürünebilir. Hızlı yakınsamayı garanti etmek için her yerde sıfırdan uzak sınırlı kalan bir eğriliğe ihtiyacımız vardır. :numref:`fig_mdl-opt-convexity-hierarchy`(a) içinde gösterilen üç yalın fonksiyon bu hiyerarşiyi örnekler. $f(x) = x$ doğrusu dışbükeydir ama katı dışbükey değildir, çünkü kirişleri doğrudan grafiğinin üzerinde oturur. Dördüncü dereceden $x^4$ fonksiyonu katı dışbükeydir, çünkü $12x^2$ ikinci türevi yalnızca $0$ noktasında sıfırlanır ve eğimi her yerde kesin olarak artar; ancak $f''(0) = 0$ olması onu minimize edicide tamamen yatay bırakır. Buna karşılık ikinci dereceden $x^2$ fonksiyonu her noktada $f''(x) = 2$ sabit eğriliğine sahiptir.

<!--en:ffcfe37f-->
Güçlü dışbükeylik bu gözlemi nicel bir sınıra dönüştürür. $\mu > 0$ için bir $f$ fonksiyonundan $\mu$ eğrilikli bir ikinci dereceden fonksiyon çıkarıldığında geriye dışbükey bir fonksiyon kalıyorsa, yani $h(\mathbf{x}) = f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ dışbükeyse bu fonksiyon **$\mu$-güçlü dışbükeydir**. $f$ türevlenebilir olduğunda birinci mertebe koşulu (gradyanı $\nabla f(\mathbf{x}) - \mu\mathbf{x}$ olan) $h$ fonksiyonuna uygulamak ve $\|\mathbf{y}\|^2 - \|\mathbf{x}\|^2 - 2\mathbf{x}^\top(\mathbf{y} - \mathbf{x}) = \|\mathbf{y} - \mathbf{x}\|^2$ özdeşliğini kullanmak eşdeğer şu eşitsizliği verir:

<!--en:a585a5b1-->
Geometrik olarak $f$ grafiği $\mathbf{x}$ noktasında yalnızca teğet doğrusunun değil, orada kendisine teğet olan $\mu$ eğrilikli bir parabolün de üzerinde kalmalıdır. İkinci mertebe koşulu $h$ fonksiyonuna uygulamak matris sınamasını verir: iki kez türevlenebilir bir $f$ fonksiyonunun $\mu$-güçlü dışbükey olması için gerek ve yeter koşul, $\mathbf{I}$ birim matris olmak üzere her yerde $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ olmasıdır. Dolayısıyla $x^2$ fonksiyonu $2$-güçlü dışbükeydir; buna karşılık $x^4$, her $\mu > 0$ için $f''(0) = 0 < \mu$ olduğundan $0$ noktasının hiçbir komşuluğunda güçlü dışbükey olamaz. Uygulamadaki şu ek kazanca da dikkat edin: herhangi bir dışbükey kayba $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ ridge cezasını eklemek toplamı anında $\lambda$-güçlü dışbükey yapar, çünkü $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ terimini çıkarmak başlangıçtaki dışbükey kaybı geri verir. Ağırlık sönümü yalnızca parametreleri küçültmekle kalmaz; güçlü dışbükeyliği de garanti eder.

<!--en:93c9238c-->
![(a) Dışbükey, katı dışbükey, güçlü dışbükey: $x$ doğrusunun kirişleri grafiğinin üzerindedir, $x^4$ orijinde yataydır, $x^2$ her yerde bükülür. (b) $\mu$-güçlü dışbükey ve $L$-düzgün bir fonksiyon, burada $f(x)=\tfrac12x^2+3\log\cosh x$, $x_0=1$ noktasında teğet olan $\mu=1$ ve $L=4$ eğrilikli iki parabol arasında kalır; oranları $\kappa$ değeridir.](../img/mdl-opt-convexity-hierarchy.svg)

<!--en:d5ffa2c7-->
Güçlü dışbükeylik düzgünlüğün doğal karşılığıdır. :numref:`subsec_mdl-gd-smoothness` içinden $f$ fonksiyonunun gradyanı $L$-Lipschitz olduğunda, yani $\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$ sağlandığında **$L$-düzgün** olduğunu hatırlayın; iki kez türevlenebilir dışbükey bir fonksiyon için bu $\nabla^2 f \preceq L\mathbf{I}$ anlamına gelir. Düzgünlük grafiğin üstüne $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$ ikinci dereceden tavanını yerleştirirken, güçlü dışbükeylik grafiğin altına :eqref:`eq_mdl-opt-strong-convexity` ikinci dereceden tabanını yerleştirir. İkisi birlikte, ikinci türevi $f''(x) = 1 + 3/\cosh^2 x$ olup $\mu = 1$ ile $L = 4$ arasında değişen $f(x) = \tfrac12 x^2 + 3\log\cosh x$ için :numref:`fig_mdl-opt-convexity-hierarchy`(b) içinde gösterildiği gibi $f$ fonksiyonunu $\mu$ ve $L$ eğrilikli iki teğet parabol arasına sıkıştırır.

<!--en:fed5d6cb-->
$\kappa = L/\mu$ oranı **koşul sayısıdır** ve :numref:`subsec_mdl-quadratic-model` içinde ikinci dereceden fonksiyonlar için karşılaştığımız özdeğer oranını genelleştirir. Süregelen ikinci dereceden $\tfrac12(x_1^2 + 1000\,x_2^2)$ fonksiyonumuzda uç eğrilikler $\mu = 1$ ve $L = 1000$ olup $\kappa = 10^3$ verir.

<!--en:c8455b4b-->
### Alt Gradyanlar

<!--en:69d13674-->
$\|\mathbf{x}\|_1$ biçimindeki $\ell_1$ normu ve $\max(0, 1 - z)$ menteşe kaybı gibi önemli kayıpların keskin köşeleri vardır; buralarda gradyan yoktur ve :eqref:`eq_mdl-opt-first-order` olduğu gibi yazılamaz. Teğet sınırından vazgeçmek yerine gradyanın yaptığı *işi*, yani küresel bir doğrusal alt kestirimci üretme işini korur ve bu işi bir tanıma dönüştürürüz. Aşağıdaki eşitsizlik sağlanıyorsa bir $\mathbf{g}$ vektörü $\mathbf{x}$ noktasında $f$ fonksiyonunun bir **alt gradyanıdır**:

<!--en:46e4a657-->
$\mathbf{x}$ noktasındaki tüm alt gradyanların kümesine **alt diferansiyel** denir ve $\partial f(\mathbf{x})$ biçiminde yazılır. Dışbükey bir $f$ fonksiyonunun türevlenebilir olduğu her yerde alt diferansiyel tek bir vektöre, yani $\{\nabla f(\mathbf{x})\}$ kümesine çöker. Bir köşede ise destek eğimlerinden oluşan koca bir kümeye yayılır (:numref:`fig_mdl-opt-subgradient-fan`). $x = 0$ noktasında $f(x) = |x|$ için her $g \in [-1, 1]$ eğimi tüm $y$ değerleri için $|y| \ge g y$ koşulunu sağlar, dolayısıyla $\partial f(0) = [-1, 1]$ olur; benzer biçimde $z = 1$ köşesinde $\max(0, 1 - z)$ menteşe kaybı için $\partial f(1) = [-1, 0]$ elde ederiz.

<!--en:1c09a385-->
![$f(x) = |x|$ fonksiyonunun köşesinde gradyan yoktur, ancak alt diferansiyel bir kümedir: her $g \in \left(-1, 1\right)$ eğimi V şeklinin altında bir destek doğrusu tanımlar ve $\pm 1$ uç eğimleri doğrudan kollar boyunca uzanır; böylece $\partial f(0)$, $-1$ ile $1$ arasındaki tüm aralık olur. Sıfır eğimli eleman (turuncu çizgi), $0 \in \partial f(0)$ optimallik sertifikasıdır: köşe, türevlenebilirlik olmaksızın belgelenen bir minimumdur.](../img/mdl-opt-subgradient-fan.svg)

<!--en:656c7b8d-->
Bu tanım anında türevsiz bir optimallik sınaması verir: $\mathbf{x}^\star$ noktasının $f$ fonksiyonunu minimize etmesi için gerek ve yeter koşul $\mathbf{0} \in \partial f(\mathbf{x}^\star)$ olmasıdır. İspat tek satırlık bir totolojidir: :eqref:`eq_mdl-opt-subgradient` içinde $\mathbf{g} = \mathbf{0}$ koymak tüm $\mathbf{y}$ noktaları için $f(\mathbf{y}) \ge f(\mathbf{x}^\star)$ verir; bu da bire bir küresel minimize edicinin tanımıdır.

<!--en:e58b5bd5-->
Dışbükey bir fonksiyonun her zaman bir alt gradyanı var mıdır? Tanım kümesinin her iç noktasında evet; Jensen eşitsizliğini ispatlamak için bu olguya dayanacağız. Tek boyutta bunun nedeni temel düzeydedir. $f$ fonksiyonunun dışbükey olduğu açık bir aralıktaki herhangi üç $a < b < c$ noktası için $b$ noktasındaki kiriş eşitsizliğini yeniden düzenlemek şunu verir:

<!--en:c948b032-->
yani kiriş eğimleri soldan sağa azalmayandır. Sonuç olarak herhangi bir $x_0$ iç noktasındaki $q(x) = (f(x) - f(x_0))/(x - x_0)$ fark bölümü $x$ değişkeninde azalmayandır; bu nedenle tek taraflı limitleri olan $f'_-(x_0) \le f'_+(x_0)$ sol ve sağ türevlerin her ikisi de vardır ve sonludur. Her $g \in [f'_-(x_0), f'_+(x_0)]$ eğimi bir alt gradyandır: $y > x_0$ için $q(y) \ge f'_+(x_0) \ge g$ olur ve bu ifade $f(y) \ge f(x_0) + g(y - x_0)$ biçimine düzenlenir; $y < x_0$ durumu ise simetriktir.

<!--en:4db7a88a-->
Aynı garanti $d$ boyuta da uzanır: dışbükey bir fonksiyonun tanım kümesinin her iç noktasında en az bir alt gradyanı vardır, dolayısıyla grafiğinin altına her zaman bir destek hiperdüzlemi yerleşir (:citet:`Rockafellar.1970`; :citet:`Boyd.Vandenberghe.2004`, 2.5 numaralı alt başlık). Bu sonucu ispatsız kullanacağız. Bununla birlikte bir arama yönü olarak alt gradyanın gerçek bir gradyandan çok daha zayıf olduğunu unutmayın: $-\mathbf{g}$ yönünde adım atmak $f$ değerini azaltmak zorunda değildir ($|x|$ fonksiyonunun $x = 0$ minimumunda geçerli bir alt gradyan olan $g = \tfrac12$, $-\eta/2$ noktasına adım atarak kaybı artırır). Bu nedenle alt gradyan yöntemi azalan adım büyüklükleri gerektirir ve hatanın yalnızca $1/\sqrt{k}$ hızında düştüğü yavaş bir yakınsama sergiler.

<!--en:06502333-->
## Dışbükeyliğin Sonuçları

<!--en:e1c57cd9-->
Bu kitabın geri kalanı dışbükeyliğin üç büyük sonucundan yararlanır ve üçü de aynı geometrik kaynaktan doğar: fonksiyonu her yerde alttan sınırlayan bir destek doğrusu ya da hiperdüzlemi. Rastgele bir değişken üzerinden ortalaması alındığında bu sınır Jensen eşitsizliğini verir. Bir durağan noktada değerlendirildiğinde küresel optimalliği belgeleyerek :numref:`subsec_mdl-local-global` kapsamında yalnızca kiriş koşulundan çıkardığımız sonucu keskinleştirir. Gradyan inişinin adımları boyunca toplandığında ise yerel ilerlemeyi küresel yakınsama hızlarına dönüştürür. Jensen eşitsizliği kendi başına bağımsız bir konudur; bu yüzden yalnızca optimizasyon için okuyorsanız doğrudan bir sonraki alt bölüme geçebilirsiniz.

<!--en:89da2f99-->
### Jensen Eşitsizliği

<!--en:7cef0fc3-->
Beklenen kayıplar, ortalama log-olabilirlikler ve KL ıraksamalarının tümü aynı temel soruyla yüzleşir: bir ortalamanın fonksiyonu ile fonksiyonun ortalaması nasıl karşılaştırılır? İki noktalı en yalın örnek eşitsizliğin hangi yöne baktığını gösterir. $Z$ rastgele değişkeni $\tfrac12$ olasılıkla $0$ ve $2$ değerlerini alsın ve $f(x) = x^2$ olsun. $f$ fonksiyonunu ortalamada hesaplamak $f(\mathbb{E}[Z]) = f(1) = 1$ verirken, sonuçlar üzerinden $f$ ortalamasını almak $\mathbb{E}[f(Z)] = \tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$ verir. Aradaki $1$ birimlik fark yalnızca $Z$ değişkeninin varyansıdır; nitekim $f(x) = x^2$ için $\mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$ farkı her zaman varyansa eşittir. :numref:`fig_mdl-opt-chord-above-graph`(a) çizimine geri dönüp bakın: kiriş eşitsizliği $\theta$ ve $1 - \theta$ ağırlıklı iki noktalı bir dağılım için tam olarak bu karşılaştırmayı yapar ve daha önce $x^2$ için hesapladığımız $\theta(1-\theta)(x - y)^2$ farkı bu dağılımın varyansıdır.

<!--en:865080bc-->
Bu argümandaki hiçbir şey iki noktayla sınırlı değildir. :eqref:`eq_mdl-opt-chord` bağıntısını tümevarımla uygulamak (Alıştırma :exref:`ex_mdl-convexity-prove-jensen-s-finite`) sonlu biçimi verir:

<!--en:1c0a0085-->
Toplamı bire eşit negatif olmayan ağırlıklar $\mathbf{x}_i$ noktaları üzerinde ayrık bir olasılık dağılımı tanımladığından, doğal genelleştirme sonlu ortalamayı keyfi bir beklentiyle değiştirir.

<!--en:ec16afbb-->
**Önerme (Jensen eşitsizliği).** *$f$, dışbükey bir $C \subseteq \mathbb{R}^d$ kümesi üzerinde dışbükey olsun ve $\mathbf{Z}$, $\mathbb{E}\|\mathbf{Z}\| < \infty$ koşulunu sağlayan ve ortalaması $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ değeri $C$ kümesinin iç kısmında yer alan, $C$ içinde değer alan bir rastgele vektör olsun. Bu durumda,*

<!--en:3485b54c-->
*$f$ katı dışbükeyse eşitliğin sağlanması için gerek ve yeter koşul bir olasılıkla $\mathbf{Z} = \mathbf{m}$ olmasıdır.*

<!--en:4cb30ec0-->
**İspat.** $\mathbf{m}$, $C$ kümesinin iç kısmında yer aldığından $f$ en az bir $\mathbf{g} \in \partial f(\mathbf{m})$ alt gradyanına sahiptir. $\mathbf{m}$ noktasındaki destek hiperdüzlemi her olası değer için aynı anda $f$ fonksiyonunu sınırlar; :eqref:`eq_mdl-opt-subgradient` gereği,

<!--en:7ff0f251-->
Şimdi her iki tarafın beklentisini alalım. $\mathbb{E}[\mathbf{Z} - \mathbf{m}] = \mathbf{0}$ olduğundan doğrusal terim yok olur ve geriye $\mathbb{E}[f(\mathbf{Z})] \ge f(\mathbf{m})$ kalır. $f$ katı dışbükey olduğunda bu destek hiperdüzlemi grafiğe *yalnızca* $\mathbf{m}$ noktasında değer: bir $\mathbf{x} \neq \mathbf{m}$ noktasında da değseydi katı dışbükeylik $f\bigl(\tfrac{\mathbf{x} + \mathbf{m}}{2}\bigr) < \tfrac12 f(\mathbf{x}) + \tfrac12 f(\mathbf{m})$ olmasını zorunlu kılar ve orta noktada grafiği destek hiperdüzleminin kesin olarak altına yerleştirerek çelişki yaratırdı. Dolayısıyla noktasal eşitsizlik $\mathbf{Z} \neq \mathbf{m}$ olan her yerde kesindir; bu yüzden beklentide eşitlik bir olasılıkla $\mathbf{Z} = \mathbf{m}$ olmasını zorlar. $\blacksquare$

<!--en:8ec1afc7-->
Ek bir kazanç olarak aynı noktasal sınır, $f(\mathbf{Z})$ rastgele değişkeninin integrallenebilir bir rastgele değişkenle alttan sınırlı olduğunu gösterir; dolayısıyla $\mathbb{E}[f(\mathbf{Z})]$ her zaman iyi tanımlıdır ($+\infty$ olabilir ve bu durumda eşitsizlik aşikâr biçimde sağlanır). Yalın bir ifadeyle bir rastgele değişkeni ortalamasını sabit tutarak yaymak, dışbükey bir fonksiyonun beklenen değerini ancak artırabilir. İçbükey bir $f$ fonksiyonu için eşitsizlik yön değiştirir: $\mathbb{E}[f(\mathbf{Z})] \le f(\mathbb{E}[\mathbf{Z}])$.

<!--en:12ebdb6d-->
Makine öğrenmesinde Jensen eşitsizliğinin en sık uygulaması KL ıraksamasının hiçbir zaman negatif olmadığını ispatlamaktır; :numref:`sec_mdl-information_theory` aynı sonuçla Gibbs eşitsizliği adıyla karşılaşır.

<!--en:9f86bada-->
**Sonuç (KL ıraksamasının negatif olmaması).** *Ortak sonlu bir alfabe üzerinde tanımlı ve $p(x) > 0$ olan her yerde $q(x) > 0$ koşulunu sağlayan $p$ ve $q$ olasılık dağılımları için,*

<!--en:3dbf6202-->
*ve eşitlik ancak ve ancak $p = q$ olduğunda sağlanır.*

<!--en:5e9dad9b-->
**İspat.** $Z \sim p$ çekelim ve Jensen eşitsizliğini katı dışbükey $-\log$ fonksiyonu ile pozitif $R = q(Z)/p(Z)$ rastgele değişkenine uygulayalım:

<!--en:3c3d5ca9-->
burada son adım $\sum_{x : p(x) > 0} q(x) \le 1$ eşitsizliğini kullanır. Jensen eşitsizliğinin eşitlik koşulu gereği eşitliğin sağlanması için gerek ve yeter koşul, $R$ değişkeninin bir olasılıkla sabit olması ve $q$ dağılımının $p$ desteğinin dışına hiç kütle koymamasıdır; yani $c = 1$ ile $q = c\,p$ olmasıdır. $\blacksquare$

<!--en:b001c2ef-->
Aynı fikri içbükey $\log$ fonksiyonuna uygulamak klasik **aritmetik–geometrik ortalama eşitsizliğini** verir: herhangi pozitif $x_1, \ldots, x_N$ sayıları için içbükeylik $\log\bigl(\tfrac1N \sum_i x_i\bigr) \ge \tfrac1N \sum_i \log x_i$ verir ve her iki tarafın üstelini almak şunu üretir:

<!--en:7a07b059-->
$\log$ katı içbükey olduğundan eşitlik ancak ve ancak tüm $x_i$ değerleri birbirine eşit olduğunda sağlanır. Benzer biçimde, bir beklentinin logaritmasını alttan sınırlayan :numref:`sec_mdl-latent-em-elbo` içindeki kanıt alt sınırı (ELBO) da Jensen eşitsizliğinin $\log$ fonksiyonuna doğrudan bir başka uygulamasıdır.

<!--en:5f110595-->
Hem Jensen farkını hem de KL eşitlik durumunu sayısal olarak sınayalım. İlk olarak $Z \sim \mathcal{N}(0, 1)$ ve $f(x) = e^x$ için her iki tarafı kapalı biçimde hesaplayabilir, yani $e^{\mathbb{E}[Z]} = 1$ değerine karşılık $\mathbb{E}[e^Z] = \sqrt{e} \approx 1.649$ bulabilir ve Monte Carlo ortalamasının bunlara ne kadar yaklaştığını görebiliriz. İkinci olarak $q$ dağılımını $(1 - \varepsilon)p + \varepsilon q$ yoluyla $p$ içine karıştırırken KL ıraksaması ne kadar hızlı sıfırlanır: $\varepsilon$ ile doğrusal mı yoksa daha hızlı mı?

<!--en:1ca47878-->
Monte Carlo ortalamaları $1.00$ değerine karşılık tam $1.65$ civarına oturur; daha fazla örnek çekmek kestirim gürültüsünü küçültür, ancak yapısal Jensen farkı sabit kalır. KL deneyinde ise ıraksama $\varepsilon$ değerinden çok daha hızlı sıfırlanır: $\varepsilon$ değerindeki her on katlık azalma ortanca ıraksamayı kabaca yüz kat küçültür. Logaritmayı açmak nedenini açıklar: her $x$ için $\varepsilon\,q(x)/p(x)$ küçük hale geldiğinde $D_{\textrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \tfrac{\varepsilon^2}{2}\sum_x (q(x) - p(x))^2/p(x)$ olur. ($p$ dağılımının bir simgeye çok küçük olasılık atadığı çiftler bu ikinci dereceden rejime en son girer; maksimum yerine ortancayı raporlamamızın nedeni budur.) Eşitliğe ikinci dereceden yaklaşılır ve yalnızca $q \to p$ limitinde ulaşılır.

<!--en:5a805be6-->
### Yerel ve Küresel Minimumlar

<!--en:ef4ab970-->
Dışbükey bir fonksiyonun her yerel minimumunun küresel olduğunu zaten ispatlamıştık (:numref:`subsec_mdl-local-global`). Buna eşlik eden üç olgu da aynı zahmetsizlikle, her biri tek bir satırda çıkar. Birincisi, tüm küresel minimize edicilerin kümesi dışbükeydir: hem $\mathbf{x}$ hem de $\mathbf{y}$ noktaları $f^\star$ minimum değerine ulaşıyorsa, kiriş eşitsizliği aralarındaki her noktayı $f^\star$ değerinde ya da altında kalmaya zorlar. İkincisi, açık bir küme üzerindeki türevlenebilir dışbükey bir $f$ için $\nabla f(\mathbf{x}) = \mathbf{0}$ doğrudan $f(\mathbf{x}) = f^\star$ sonucunu verir; çünkü sıfır gradyanlı birinci mertebe koşul tüm $\mathbf{y}$ noktaları için $f(\mathbf{y}) \ge f(\mathbf{x})$ biçiminde okunur. Üçüncüsü, küçük bir gradyan küçük bir alt optimallik farkını garanti eder: birinci mertebe koşulu bir $\mathbf{x}^\star$ minimize edicisine yöneltmek $f(\mathbf{x}) - f^\star \le \nabla f(\mathbf{x})^\top(\mathbf{x} - \mathbf{x}^\star) \le \|\nabla f(\mathbf{x})\|\,\|\mathbf{x} - \mathbf{x}^\star\|$ verir. Böylece :numref:`subsec_mdl-gd-smoothness` içindeki durağanlık sonucu, yani $\eta = 1/L$ adımlı gradyan inişinin en küçük gradyan normunu sıfıra indirmesi, iterasyonlar $\mathbf{x}^\star$ noktasından sınırlı bir uzaklık içinde kaldığı sürece dışbükey amaçlar için doğrudan *kayıp değerinin* kendisi üzerinde bir garantiye yükselir. :numref:`subsec_mdl-convergence-rates` kapsamında iterasyonların gerçekten sınırlı kaldığını ispatlayacak ve tam hızı belirleyeceğiz.

<!--en:d8e6b35a-->
Yalın dışbükeyliğin garanti *etmediği* iki şeye dikkat edin: bir minimize edicinin tek olması gerekmez (dışbükey bir fonksiyon bütün bir doğru parçası boyunca yatay olabilir) ve hatta var olması bile gerekmez ($e^x$, $x \to -\infty$ iken $0$ değerine hiçbir zaman ulaşmadan yaklaşır). Katı dışbükeylik birden fazla minimize ediciyi elerken, güçlü dışbükeylik hem varlığı hem de tekliği garanti eder.

<!--en:f07bf119-->
**Önerme (teklik).** *Katı dışbükey bir $f$ fonksiyonunun en fazla bir minimize edicisi vardır. İçi boş olmayan kapalı dışbükey bir $C$ kümesi üzerindeki sürekli ve $\mu$-güçlü dışbükey bir $f$ fonksiyonunun ise tam olarak bir minimize edicisi vardır.*

<!--en:10ba11d5-->
**İspat.** $\mathbf{x} \neq \mathbf{y}$ noktalarının her ikisinin de $f^\star$ değerine sahip birer küresel minimize edici olduğunu varsayalım. $\theta = \tfrac12$ değerindeki katı kiriş eşitsizliği gereği orta noktaları $f\bigl(\tfrac{\mathbf{x} + \mathbf{y}}{2}\bigr) < f^\star$ sağlayarak çelişki yaratırdı. Güçlü dışbükeylik katı dışbükeyliği gerektirdiğinden geriye yalnızca varlığı ispatlamak kalır. Bunu kitaptaki kısıtsız kayıpları kapsayan $C = \mathbb{R}^d$ üzerindeki türevlenebilir bir $f$ için ispatlıyoruz; genel durum $C$ kümesinin bir iç noktasında $f - \tfrac{\mu}{2}\|\cdot\|^2$ fonksiyonunun bir alt gradyanını kullanarak aynı adımları izler. Herhangi bir $\mathbf{x}_0$ başlangıç noktasını sabitleyelim. :eqref:`eq_mdl-opt-strong-convexity` içinde doğrusal terim en az $-\|\nabla f(\mathbf{x}_0)\|\,\|\mathbf{y} - \mathbf{x}_0\|$ kadardır; dolayısıyla $\|\mathbf{y} - \mathbf{x}_0\| > 2\|\nabla f(\mathbf{x}_0)\|/\mu$ olduğunda $f(\mathbf{y}) > f(\mathbf{x}_0)$ olur. Böylece $\{\mathbf{y} : f(\mathbf{y}) \le f(\mathbf{x}_0)\}$ alt seviye kümesi sınırlıdır ve $f$ fonksiyonunun sürekliliği kapalı olmasını güvence altına alır. Boş olmayan kapalı ve sınırlı bir küme üzerindeki her sürekli fonksiyon minimumuna ulaşır ve bu alt seviye kümesi üzerindeki minimum kendiliğinden $\mathbb{R}^d$ üzerindeki küresel minimumdur. $\blacksquare$

<!--en:53e948e4-->
$C$ ve süreklilik üzerindeki teknik varsayımlar yalnızca tanım kümelerinin sınırında yukarı sıçrayan ve bu kitaptaki kayıplarda hiçbir zaman ortaya çıkmayan patolojik fonksiyonları dışlar. Buna karşılık $e^x$ fonksiyonunun eksik minimize edicisi gerçek makine öğrenmesi problemlerinde karşımıza çıkar: Alıştırma :exref:`ex_mdl-convexity-minimizer-existence` bunun izini doğrudan doğrusal ayrılabilir veri üzerindeki lojistik regresyona kadar sürer.

<!--en:268ca032-->
### Yakınsama Hızları

<!--en:ff0caaf1-->
Dışbükeylik gradyan inişinin *nerede* duracağını söyler ama oraya *ne kadar hızlı* varacağını söylemez; üstelik hız konusunda yalın dışbükeylik şaşırtıcı derecede az şey vaat eder. $f(x) = x^2$ ile $f(x) = x^4$ fonksiyonlarını karşılaştırın: her ikisi de tek minimize edicisi $0$ olan katı dışbükey fonksiyonlardır, ancak yalnızca $x^2$ güçlü dışbükeydir. Her iki fonksiyon üzerinde bire bir aynı gradyan inişi döngüsünü ($x_0 = 1$ noktasından başlayarak $\eta = \tfrac18$) $10^4$ adım boyunca çalıştıralım ve ne kadar farklı davrandıklarını izleyelim.

<!--en:b0ddb527-->
Karşıtlık çarpıcıdır. $x^2$ üzerinde her adım iterasyonu sabit $1 - 2\eta = 0.75$ çarpanıyla çarparak yalnızca $49$ adımda $10^{-6}$ altına indirir; kayıp neredeyse anında grafiğin alt sınırından düşer. $x^4$ üzerinde ise her adım $x_k$ değerini $1 - 4\eta x_k^2$ ile çarpar; bu büzülme çarpanı iterasyon $0$ noktasındaki yatay vadiye yaklaştıkça adım adım $1$ değerine sokulur. Yazdırılan $x_k\sqrt{k}$ çarpımları $1$ yakınında durulur; bu da $x_k$ değerinin yalnızca $1/\sqrt{k}$ gibi sönümlendiğini ve $10{,}000$ adımdan sonra bile $0.01$ düzeyinde kaldığını gösterir. Dolayısıyla çift logaritmik grafikte $x_k^4$ kayıp farkı $-2$ eğimli düz bir doğru çizer. Katı dışbükeylik çoklu minimize edicileri eler ama hızlı yakınsamayı garanti edemez; geometrik bir hız $\mu > 0$ gerektirir.

<!--en:ccc25186-->
Sıradaki iki önerme bu karşıtlığı tümüyle genel kılar: her düzgün güçlü dışbükey fonksiyon tıpkı $x^2$ gibi geometrik olarak yakınsarken, $\mu > 0$ olmadan yalnızca $O(1/k)$ hızında bir azalmayı garanti edebiliriz. Her iki ispat da :numref:`subsec_mdl-gd-smoothness` içindeki **iniş lemması** ile başlar: $L$-düzgün bir $f$ fonksiyonu ve $\mathbf{x}_{k+1} = \mathbf{x}_k - \tfrac1L\nabla f(\mathbf{x}_k)$ gradyan adımı için,

<!--en:cd59d500-->
Her adım amaç fonksiyonunu en az $\|\nabla f(\mathbf{x}_k)\|^2/(2L)$ kadar azaltır. Genel bir dışbükey olmayan fonksiyonda bu yalnızca gradyanın sıfıra küçüldüğünü ispatlar. Dışbükeylik ise gradyan ile alt optimallik farkı arasındaki eksik halkayı tamamlar: $f(\mathbf{x}_k) - f^\star$ hâlâ büyük olduğunda gradyan ilerlemeyi sürdürecek kadar büyük kalmak zorundadır, dolayısıyla iterasyonlar optimumdan uzakta takılıp kalamaz.

<!--en:acabd28d-->
**Önerme (düzgün dışbükey fonksiyonlarda gradyan inişi).** *$f$, bir $\mathbf{x}^\star$ minimize edicisine sahip dışbükey ve $L$-düzgün bir fonksiyon olsun. $\eta = 1/L$ adımlı gradyan inişi her $k \ge 1$ için şunu sağlar:*

<!--en:c746bd44-->
Dolayısıyla kayıp farkı, düzgünlük sabiti ve minimize ediciye olan başlangıçtaki karesel uzaklıkla ölçeklenmiş olarak en az $1/k$ hızında azalır. Sayılarla somutlaştırmak gerekirse $L = 1$ ve $\|\mathbf{x}_0 - \mathbf{x}^\star\| = 10$ ise üst sınır $50/k$ olur ve $5{,}000$ adım içinde farkın $10^{-2}$ altına inmesini garanti eder.

<!--en:ede5f310-->
**İspat.** İniş lemmasını, $\mathbf{x}_k$ noktasında optimuma doğru hesaplanan :eqref:`eq_mdl-opt-first-order` birinci mertebe koşuluyla, yani $f(\mathbf{x}_k) - f(\mathbf{x}^\star) \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$ eşitsizliğiyle birleştirelim:

<!--en:1bda333e-->
Şimdi zekice adım gelir: sağ taraf $\mathbf{x}^\star$ noktasına olan iki karesel uzaklığın farkına dönüşecek biçimde tam kareye tamamlayalım,

<!--en:357c2142-->
İkinci normun yalnızca $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2$ olduğuna dikkat edin. $j = 0, \ldots, k - 1$ üzerinden toplandığında sağ taraf temiz biçimde teleskopik olarak sadeleşir:

<!--en:7528e2f5-->
İniş lemması $f(\mathbf{x}_j)$ değerinin hiçbir zaman artmamasını sağladığından, son terim olan $f(\mathbf{x}_k) - f(\mathbf{x}^\star)$ toplamdaki en küçük terimdir; dolayısıyla $k\left(f(\mathbf{x}_k) - f(\mathbf{x}^\star)\right)$ genel toplamla üstten sınırlıdır. $k$ değerine bölmek :eqref:`eq_mdl-opt-rate-convex` bağıntısını verir. $\blacksquare$

<!--en:c6a596ad-->
Bu ispatın iki özelliği kayda değerdir. Birincisi, $d$ boyutu hiçbir yerde görünmez: bir milyar ağırlıklı bir model, aynı $L$ ve başlangıç uzaklığına sahipse bire bir aynı en kötü durum garantisinden yararlanır. İkincisi, toplamadan önce adım başına eşitsizliğin sol tarafı $f(\mathbf{x}_{k+1}) - f^\star \ge 0$ olup negatif değildir; bu da $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \|\mathbf{x}_k - \mathbf{x}^\star\|$ olmasını zorlar: atılan her bir adım her minimize ediciye monoton olarak yaklaşır.

<!--en:1cab575b-->
Güçlü dışbükeyliği eklemek bu $1/k$ azalmasını geometrik bir hıza dönüştürür.

<!--en:0dbd6b5d-->
**Önerme (güçlü dışbükeylik altında doğrusal hız).** *$f$, minimize edicisi $\mathbf{x}^\star$ olan $\mu$-güçlü dışbükey ve $L$-düzgün bir fonksiyon olsun. $\eta = 1/L$ adımlı gradyan inişi şunu sağlar:*

<!--en:01106eb8-->
Sözlü olarak her iterasyon kalan kayıp farkının en az $\mu/L = 1/\kappa$ kesrini tıraşlar.

<!--en:3e2f2a65-->
**İspat.** İspat iki kısa adıma ayrılır. İlk olarak güçlü dışbükeylik, karesel gradyan normunu alt optimallik farkı cinsinden alttan sınırlar. :eqref:`eq_mdl-opt-strong-convexity` bağıntısının her iki tarafını $\mathbf{y}$ üzerinden minimize edelim: sol taraf $f(\mathbf{x}^\star)$ minimumuna ulaşırken, sağ taraf $\mathbf{y}$ değişkeninde yalın bir ikinci dereceden fonksiyon olup $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$ noktasında minimize edilir ve oradaki değeri $f(\mathbf{x}) - \tfrac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2$ olur. Yeniden düzenlemek şunu verir:

<!--en:98fe0429-->
İkinci olarak :eqref:`eq_mdl-opt-pl` eşitsizliğini doğrudan iniş lemmasında yerine koyalım:

<!--en:99bbb3a5-->
Bu büzülmeyi $k$ kez uygulamak ispatı tamamlar. $\blacksquare$

<!--en:d5ce0f53-->
Bu ispatın ikinci yarısına dikkatle bakın: dışbükeyliğe hiç başvurmadı, yalnızca :eqref:`eq_mdl-opt-pl` eşitsizliğini kullandı. Bu şaşırtıcı gerçeğe :numref:`subsec_mdl-beyond-convexity` içinde geri döneceğiz. Güçlü dışbükey olmayan duruma kıyasla ortaya çıkan muazzam hızlanmaya da dikkat edin: $\epsilon$ göreli doğruluğuna ulaşmak artık $O(1/\epsilon)$ yerine kabaca $\kappa \log(1/\epsilon)$ adım sürer. $\kappa = 10^3$ olan süregelen ikinci dereceden fonksiyonumuzda altı basamak doğruluk kazanmak, yani $(1 - 10^{-3})^k \le 10^{-6}$, bu sınıra göre yaklaşık $13{,}800$ adım alır.

<!--en:b382bfd5-->
:eqref:`eq_mdl-opt-rate-strong` bağıntısı uygulamada ne kadar sıkıdır? Bunu, $\mathbf{X}^\top\mathbf{X}$ Hesse matrisi kuruluşu gereği $1$ ve $10$ özdeğerlerine sahip olan ($\mu = 1$, $L = 10$, $\kappa = 10$) bir en küçük kareler problemi üzerinde ölçelim. $\eta = 1/L$ ile gradyan inişini çalıştırıyor ve ardışık kayıp farklarının adım başına gerçek oranını, yani $(f(\mathbf{w}_{k+1}) - f^\star)/(f(\mathbf{w}_k) - f^\star)$ büyüklüğünü izliyoruz.

<!--en:5bc5eb4b-->
Sınırımız adım başına $0.9$ büyüklüğünde bir büzülme çarpanı vaat eder, oysa ikinci adımdan itibaren ölçülen oran $(1 - \mu/L)^2$ değerine eşit olan $0.81$ çıkar. (İlk oranın kendisi rastgele başlangıç yönüne bağlıdır ve koşudan koşuya değişir.) Güncellemeyi $\mathbf{X}^\top\mathbf{X}$ matrisinin özvektör koordinatlarında incelemek ne olduğunu açıklar. $\eta = 1/L$ seçildiğinde ilk adım $\mathbf{w} - \mathbf{w}^\star$ farkının dik öz-bileşenini $1 - L/L = 0$ ile çarparak tamamen siler. İki boyutta geriye yalnızca yavaş bileşen kalır; onun $\mathbf{w}^\star$ noktasına uzaklığı her adımda $1 - \mu/L$ çarpanıyla küçülür ve bu uzaklığın karesiyle orantılı olan kayıp farkı $(1 - \mu/L)^2$ çarpanıyla küçülür. Daha yüksek boyutlarda ise daha hızlı öz-bileşenler sönümlendikçe oran $(1 - \mu/L)^2$ değerine doğru tırmanır.

<!--en:98c55b1d-->
Kısa ispatımız büzülme çarpanında bir kareyi feda etmişti. Daha keskin bir çözümleme, $\eta = 1/L$ adımlı gradyan inişinin aslında *her* $L$-düzgün $\mu$-güçlü dışbükey fonksiyonda $f - f^\star$ farkını adım başına $(1 - \mu/L)^2$ çarpanıyla büzdüğünü ve ikinci dereceden fonksiyonların eşitliğe ulaştığını gösterir :cite:`Taylor.Hendrickx.Glineur.2018`; Alıştırma :exref:`ex_mdl-convexity-distance-contraction` bununla yakından ilişkili $\kappa(1 - \mu/L)^{2k}$ sınırını ispatlar. $\kappa = 10^3$ olan süregelen ikinci dereceden fonksiyonumuza dönersek, kayıp farkında altı basamak doğruluk (minimize ediciye olan uzaklıkta üç basamak) yalın sınırımıza göre kabaca $13{,}800$ adım, gerçek $(1 - \mu/L)^2$ hızında yaklaşık $6{,}900$ adım ve en uygun sabit adım olan $\eta = 2/(\mu + L)$ değerinde bunun yarısı olan $3{,}454$ adım tutar. Bu sayı, uzaklıkta altı basamak doğruluk için :numref:`sec_mdl-gradient-based-optimization` içinde aynı adımda sayılan $6{,}908$ adımın yarısıdır. İki katlık çarpanlardan biri ispatımızın gevşekliğinden, ikincisi ise adım büyüklüğünü iki katına çıkarmaktan gelir.

<!--en:f4bde6c4-->
## Dışbükeyliği Tanıma

<!--en:83281031-->
Küresel optimallik ve temiz yakınsama hızları yalnızca verilen bir kayıp fonksiyonunun en başta dışbükey olup olmadığını anlayabildiğimiz sürece işe yarar. Hesse matrislerini elle hesaplamak kısa sürede zahmetli hale gelir (ve köşelerde bütünüyle işlevsiz kalır); bu nedenle uygulamada dışbükeyliği nadiren sıfırdan kontrol ederiz. Bunun yerine dışbükey amaçları yalın dışbükey yapıtaşlarından birleştirerek tanırız.

<!--en:3cd93f17-->
### Dışbükey Fonksiyonlar Kalkülüsü

<!--en:28eb4318-->
Dört temel işlem dışbükeyliği korur ve makine öğrenmesindeki neredeyse her dışbükey kayıp, temel dışbükey yapıtaşlarından yalnızca bu dört kuralla inşa edilir.

<!--en:332dc3eb-->
1. **Negatif olmayan ağırlıklı toplamlar.** $f_1, \ldots, f_m$ dışbükey ve $w_i \ge 0$ ise $\sum_i w_i f_i$ dışbükeydir: her $f_i$ için kiriş eşitsizliğini $w_i$ ile çarpıp toplamak yeterlidir. Özel olarak, örnek başına dışbükey bir kaybın bir eğitim kümesi üzerinden ortalamasını almak her zaman dışbükey bir amaç fonksiyonu verir.

<!--en:892140b2-->
2. **Afin ön-bileşke.** $f$ dışbükeyse $\mathbf{x} \mapsto f(\mathbf{A}\mathbf{x} + \mathbf{b})$ dönüşümü de dışbükeydir: afin bir dönüşüm $\mathbf{x}$ ile $\mathbf{y}$ arasındaki doğru parçasını bire bir aynı $\theta$ ağırlığıyla görüntülerinin arasındaki doğru parçasına taşır, böylece kiriş eşitsizliği doğrudan aktarılır. Sonuç olarak bir modelin *öngörülerinde* dışbükey olan her kayıp, bu öngörüleri üreten bir *doğrusal modelin ağırlıklarında* da kendiliğinden dışbükeydir.

<!--en:d752cea1-->
3. **Noktasal maksimum ve supremum.** Her $f_i$ dışbükeyse $\max_i f_i$ fonksiyonu da dışbükeydir. En hızlı ispat üstgrafikleri kullanır: noktasal maksimumun üstgrafiği tekil üstgrafiklerin kesişimidir ve dışbükey kümelerin kesişimi dışbükeydir. Sonuç olarak, büyüklüğü ne olursa olsun herhangi bir afin fonksiyon ailesinin üst zarfı dışbükeydir.

<!--en:f0dfff30-->
4. **Monoton bileşke.** $g$ dışbükey, $h$ ise hem dışbükey *hem de azalmayan* ise $h \circ g$ bileşkesi dışbükeydir. İki satır bunu ispatlar:

   $$
   h\bigl(g(\theta\mathbf{x} + (1-\theta)\mathbf{y})\bigr)
   \;\le\; h\bigl(\theta g(\mathbf{x}) + (1-\theta) g(\mathbf{y})\bigr)
   \;\le\; \theta\, h(g(\mathbf{x})) + (1-\theta)\, h(g(\mathbf{y})),
   $$

   burada ilk eşitsizlik $g$ fonksiyonunun dışbükeyliği ile $h$ fonksiyonunun monotonluğunu, ikincisi ise $h$ fonksiyonunun dışbükeyliğini kullanır. $h$ üzerindeki monotonluk şartını unutmayın: $h(t) = t^2$ dışbükeydir ama azalmayan değildir ve onu dışbükey $g(x) = x^2 - 1$ fonksiyonuyla birleştirmek dışbükey olmayan $(x^2 - 1)^2$ çift kuyusunu üretir ($x/2$ eklendiğinde $\phi$ olur).

<!--en:90e53495-->
Bu dört kural standart dışbükey kayıpların neredeyse tamamını tek çırpıda belgeler. $\max(0, 1 - y\,\mathbf{w}^\top\mathbf{x})$ menteşe kaybı, $\mathbf{w}$ değişkeninin iki afin fonksiyonunun maksimumudur (kural 3 ve 2). $\|\mathbf{w}\|_1 = \sum_i \max(w_i, -w_i)$ biçimindeki $\ell_1$ normu, afin fonksiyonların maksimumlarının toplamıdır (kural 1, 3 ve 2). $\log(1 + e^{-y\,\mathbf{w}^\top\mathbf{x}})$ lojistik kaybı ise ikinci türevi $e^t/(1 + e^t)^2$ kesin pozitif olduğu için dışbükey olan $t \mapsto \log(1 + e^t)$ skaler fonksiyonundan başlar, afin bir dönüşümle ön-bileşkeye girer (kural 2) ve eğitim örnekleri üzerinden toplanır (kural 1). Bunlardan herhangi birine $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ ridge cezasını eklemek güçlü dışbükey bir amaç üretir. Bununla birlikte kural 3 altında dışbükeyliğin kendiliğinden güçlü dışbükeyliğe yükselmediğine dikkat edin: $\max(x^2, 1 - x)$ dışbükeydir, ancak $x^2 = 1 - x$ denkleminin iki kökü arasındaki tüm $(-1.618, 0.618)$ aralığı boyunca yatay $1 - x$ afin doğrusuna eşit olduğundan güçlü dışbükey değildir.

<!--en:08fc6ea5-->
Listemizde göze çarpan biçimde neyin eksik olduğuna dikkat edin: ne afin ne de dışbükey olan bir iç dönüşümle bileşke. İki katmanlı $\mathbf{W}_2\,\mathrm{relu}(\mathbf{W}_1\mathbf{x})$ sinir ağı ağırlıklarında tam olarak böyle bir bileşkedir ve dışbükeyliğin bozulduğu nokta da tam burasıdır (:numref:`subsec_mdl-beyond-convexity`).

<!--en:1c77ea07-->
### Log-Sum-Exp ve Softmax Kovaryansı

<!--en:97aa70eb-->
Temel bir kayıp yukarıdaki dört kuralın hemen dışında kalır: her softmax çapraz entropi kaybının kalbinde yer alan $\mathrm{lse}(\mathbf{x}) = \log \sum_{i=1}^d e^{x_i}$ log-sum-exp fonksiyonu. Geometrik olarak $\mathrm{lse}(\mathbf{x})$, $\max_i x_i$ değerini hiçbir zaman $\log d$ miktarından fazla aşmayan düzgün bir üst yaklaşımdır. Onu bileşke kurallarına zorla sığdırmak yerine dışbükeyliğini doğrudan Hesse matrisi üzerinden belgeleyebiliriz; üstelik bu Hesse matrisinin son derece duru bir olasılıksal yorumu vardır.

<!--en:433510e8-->
**Önerme (log-sum-exp dışbükeydir).** *$\mathrm{lse}$ fonksiyonunun $\mathbf{x}$ noktasındaki Hesse matrisi,*

<!--en:b75a86fd-->
*biçimindedir ve bu matris $\mathbf{s}$ dağılımından çekilen bir sınıfın one-hot kodlamasının kovaryans matrisidir. Her kovaryans matrisi PSD olduğundan $\mathrm{lse}$ dışbükeydir.*

<!--en:b7f541a3-->
**İspat.** Bir kez türev almak $\partial\, \mathrm{lse} / \partial x_i = e^{x_i} / \sum_k e^{x_k} = s_i$ verir; dolayısıyla $\mathrm{lse}$ gradyanı doğrudan $\mathbf{s}$ softmax vektörüdür. $s_i = e^{x_i}/\sum_k e^{x_k}$ ifadesinin bölüm kuralıyla ikinci kez türevini almak şunu verir:

<!--en:ec5af53f-->
bu ise $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ matrisinin $(i, j)$ elemanıdır (:numref:`sec_mdl-matrix-calculus` içinde türetilen aynı softmax Jacobi matrisi). Şimdi $Y$, $P(Y = i) = s_i$ olasılıklarıyla çekilen rastgele bir sınıf indisi ve $\mathbf{e}_Y$ onun one-hot vektörü olsun. Bu durumda $\mathbb{E}[\mathbf{e}_Y] = \mathbf{s}$ ve $\mathbb{E}[\mathbf{e}_Y \mathbf{e}_Y^\top] = \mathrm{diag}(\mathbf{s})$ olur; dolayısıyla Hesse matrisi doğrudan $\textrm{Cov}(\mathbf{e}_Y) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ matrisidir. Her kovaryans matrisi PSD'dir; açıkça herhangi bir $\mathbf{v}$ yönü için,

<!--en:ec06593b-->
Başka bir deyişle log-sum-exp fonksiyonunun bir $\mathbf{v}$ yönü boyunca eğriliği, softmax dağılımı altında $v_Y$ koordinatının varyansından başka bir şey değildir.

<!--en:5658f425-->
Bu formülden hemen üç pratik sonuç çıkar. Birincisi, gerçek $y$ sınıfı için logitlerin bir fonksiyonu olarak çapraz entropi kaybı $\ell(\mathbf{z}) = \mathrm{lse}(\mathbf{z}) - z_y$, log-sum-exp eksi doğrusal bir terimdir ve dolayısıyla dışbükeydir. İkincisi, softmax regresyonu (:numref:`sec_softmax`) $\ell(\mathbf{z})$ içine $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ afin logitlerini besler; bu nedenle kural 2 gereği kayıp ağırlıklarda dışbükeydir: sabit öznitelikler üzerinde doğrusal bir sınıflandırıcı eğitmek her zaman dışbükey bir problemdir. Üçüncüsü, tüm $v_i$ elemanları birbirine eşit olduğunda $\textrm{Var}(v_Y) = 0$ olduğundan varyans formülü $\mathbf{1}$ birler vektörü boyunca hemen bir *sıfır* özdeğer öngörür. Bu yatay yön, sayısal açıdan kararlı softmax hesabını mümkün kılan $\mathrm{lse}(\mathbf{x} + c\mathbf{1}) = \mathrm{lse}(\mathbf{x}) + c$ kaydırma değişmezliğini yansıtır. Bire bir aynı $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ Jacobi matrisi, dikkat ağırlıkları sorgu-anahtar puanlarının bir softmax çıktısı olan her dikkat başlığının geri yayılımını da yönetir (:numref:`sec_attention-scoring-functions`).

<!--en:c0f7d4e9-->
Log-sum-exp eğriliği ne kadar büyüyebilir? Alıştırma :exref:`ex_mdl-convexity-smoothing-maximum` içinde ispatlandığı üzere, logitler ne olursa olsun Hesse matrisinin hiçbir özdeğeri $\tfrac12$ değerini aşamaz; dolayısıyla $\tfrac12$ küresel bir düzgünlük sabitidir. Bu tavana nerede yaklaşılır ve tipik logitlerde kayıp ne kadar eğridir? Aşağıda altı sınıflı $10{,}000$ rastgele logit vektörü çekiyor, bunları bir $c$ sıcaklık çarpanıyla yeniden ölçekliyor ve tüm çekilişler boyunca hem en büyük Hesse özdeğerini hem de ortancayı raporluyoruz.

<!--en:bd729257-->
Öngörüldüğü gibi en büyük özdeğer hiçbir zaman $\tfrac12$ değerini aşmaz; bu da softmax çapraz entropisinin her sıcaklıkta logitlerde $\tfrac12$-düzgün olduğunu doğrular. Logitler küçük olduğunda ($c = 0.1$) softmax altı sınıf boyunca neredeyse birörnektir ve eğrilik $\tfrac16$ değerinin hemen üzerinde gezinir. Orta ölçeklerde tipik eğrilik $0.3$ yakınında bir ortancayla zirve yapar. Ancak $c$ daha da büyütüldüğünde bir ayrışma ortaya çıkar: tipik bir çekiliş keskin biçimde emin hale gelir (neredeyse one-hot olur) ve ortanca eğriliği sıfıra doğru çöker; yani emin bir öngörü çevresinde kayıp neredeyse tamamen yataydır. Bu arada $10{,}000$ çekiliş üzerindeki *maksimum* $\tfrac12$ değerine doğru tırmanır; bu değer en büyük iki logitin neredeyse berabere kaldığı ve softmax çıktısının olasılığı iki sınıf arasında eşit paylaştırdığı nadir çekilişlerden gelir.

<!--en:b5b089fc-->
## Dışbükeyliğin Ötesinde

<!--en:d7a42409-->
Derin sinir ağları dışbükey kayıp yüzeylerine sahip değildir. Bu son alt bölümde yalnızca iki skaler ağırlıkla bunun nedenini gösteriyor, dışbükeylik olmaksızın gradyan inişinin doğrusal yakınsama hızını koruyan daha zayıf koşulu belirliyor ve sonsuz sayıda küresel minimize edici bulunduğunda bir optimize edicinin tek bir çözümü nasıl seçtiğini soruyoruz.

<!--en:c66d598f-->
### Dışbükey Olmayan Ağlar

<!--en:6a58ade7-->
Karesel kayıp altında ardışık dizilmiş iki skaler ağırlığa sahip doğrusal bir model olan $f(a, b) = (ab - 1)^2$ fonksiyonunu, yani olabilecek en yalın "derin" ağı ele alalım. :numref:`fig_mdl-opt-factored-model` içinde gösterildiği gibi küresel minimize edicileri $\{ab = 1\}$ hiperbolünü oluşturur. :numref:`subsec_mdl-why-convexity-matters` kapsamında herhangi bir dışbükey fonksiyonun minimize edici kümesinin dışbükey olması gerektiğini ispatlamıştık; oysa bir hiperbol açıkça dışbükey değildir: $(1, 1)$ ve $(-1, -1)$ minimize edicilerinin orta noktası olan $(0, 0)$ orijininde $f(0, 0) = 1$ olup $0$ minimum değerinin bir hayli üzerindedir. Orijin bir minimum değil durağan noktadır; $\nabla^2 f(0, 0)$ Hesse matrisinin özdeğerleri $\pm 2$ olduğundan bir eyer noktasıdır.

<!--en:e46f10de-->
![İki ağırlıklı $(ab-1)^2$ modeli. Minimize edicileri dışbükey olmayan $ab=1$ hiperbolünü oluşturur: $(1,1)$ ve $(-1,-1)$ noktalarının orta noktası, $f=1$ olan ve Hesse matrisi $\pm2$ özdeğerlerine sahip olan orijindir.](../img/mdl-opt-factored-model.svg)

<!--en:90b1a8e7-->
Gerçek sinir ağları yakından ilişkili yapısal bir nedenle dışbükeyliği kaybeder. Herhangi bir katmanın gizli birimlerini gelen ve giden ağırlıklarıyla birlikte permüte etmek ağın girdi-çıktı fonksiyonunu değiştirmez; dolayısıyla her minimize edici kendiliğinden parametre uzayına dağılmış çok sayıda simetrik kopyayla birlikte gelir. Genel durumda bu kopyalar birbirinden farklıdır ve ikisinin ortalamasını almak, tıpkı $(1, 1)$ ile $(-1, -1)$ ortalamasının orijindeki eyer noktasına düşmesi gibi fonksiyonu değiştirip kaybı yükseltir. Birbirinden farklı noktaları içerip bunların orta noktalarını içermeyen bir minimize edici kümesi dışbükey bir amaç fonksiyonuna ait olamaz.

<!--en:d0bed95d-->
İki ReLU birimli küçücük bir ağ bile bu bozulmayı sergiler. $v_1\,\mathrm{relu}(w_1 x) + v_2\,\mathrm{relu}(w_2 x)$ ifadesindeki $(w_1, v_1, w_2, v_2) = (1, 1, -1, 1)$ parametre vektörü $|x|$ fonksiyonunu hesaplar ve iki birimin yerini değiştirmek yine özdeş biçimde $|x|$ hesaplar. Ne var ki iki parametre vektörünün ortalamasını almak girdi ağırlıklarını sadeleştirerek sıfırlar ve ağı sıfır fonksiyonuna çökertir.

<!--en:5593b62f-->
### Polyak–Łojasiewicz Koşulu

<!--en:7fdb4db3-->
Güçlü dışbükeylik altında doğrusal yakınsama hızı ispatımızın nasıl işlediğini hatırlıyor musunuz? Dışbükeyliği *yalnızca* ilk adımda :eqref:`eq_mdl-opt-pl` eşitsizliğini türetmek için kullanmış, ikinci adımda dışbükeyliğe hiç dokunmamıştı. Bu ara eşitsizliğin kendine ait bir adı vardır. İnfimumu $f^\star$ olan bir $f$ fonksiyonu tüm $\mathbf{x}$ noktaları için $\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\,(f(\mathbf{x}) - f^\star)$ koşulunu sağlıyorsa $\mu > 0$ sabitiyle **Polyak–Łojasiewicz (PL) eşitsizliğini** sağlıyor denir; bu koşul 1963 yılında Polyak ve Łojasiewicz tarafından birbirinden bağımsız olarak ortaya konmuştur :cite:`Polyak.1963,Lojasiewicz.1963`. Sezgisel olarak gradyanın yalnızca kaybın zaten optimuma yakın olduğu yerlerde küçük olmasına izin verildiğini söyler.

<!--en:de626095-->
**Önerme (PL altında doğrusal hız).** *$f$, $L$-düzgün, $f^\star = \inf f$ ile alttan sınırlı ve $\mu$ sabitiyle PL eşitsizliğini sağlayan bir fonksiyon olsun. Bu durumda $\eta = 1/L$ adımlı gradyan inişi $f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k\,(f(\mathbf{x}_0) - f^\star)$ eşitsizliğini sağlar.*

<!--en:a470dc02-->
**İspat.** Güçlü dışbükeylik ispatının ikinci yarısını harfi harfine tekrarlayın: iniş lemmasını PL eşitsizliğiyle birleştirmek $f(\mathbf{x}_{k+1}) - f^\star \le (1 - \mu/L)(f(\mathbf{x}_k) - f^\star)$ verir :cite:`Karimi.Nutini.Schmidt.2016` ve $k$ kez yinelemek ispatı tamamlar. $\blacksquare$

<!--en:48619841-->
PL koşulunu bu denli çekici kılan şey, dışbükey olmamaya ne kadar geniş ölçüde izin verdiğidir. Bir PL fonksiyonu birden fazla minimize ediciye, yatay minimize edici manifoldlarına ve negatif eğrilikli bölgelere sahip olabilir. Ancak iki şey tartışmaya kapalıdır: her durağan nokta bir küresel minimize edici olmalıdır (çünkü $\nabla f(\mathbf{x}) = \mathbf{0}$ doğrudan $f(\mathbf{x}) = f^\star$ zorlar) *ve* $f - f^\star$ farkı minimize edici kümesinden uzaklaştıkça en az ikinci dereceden büyümelidir. Dördüncü dereceden $x^4$ fonksiyonu ikinci şartın neden önemli olduğunu gösterir: küresel minimumu olan tek bir durağan noktaya sahiptir, ancak hiçbir $\mu > 0$ için $x \to 0$ iken $\tfrac12 f'(x)^2 = 8x^6$ ifadesi $\mu x^4$ üzerinde kalamadığı için PL koşulunu sağlayamaz. Gradyan inişinin :numref:`subsec_mdl-convergence-rates` içinde $x^4$ üzerinde sürünmesinin tam nedeni bu başarısızlıktır. Kısacası güçlü dışbükeylik PL koşulunu gerektirir (daha önce ispatladığımız gibi), ancak tersi yanlıştır.

<!--en:6c7efbd6-->
Dışbükey olmayan bir PL fonksiyonunun klasik örneği, $2 + 6\cos 2x$ ikinci türevi $-4$ düzeyine kadar inip $L = 8$ değerinde zirve yapan $f(x) = x^2 + 3\sin^2 x$ fonksiyonudur. Bu fonksiyonun $[-5, 5]$ üzerindeki PL sabitini sayısal olarak kestirelim ve $\eta = \tfrac1{16} = 1/(2L)$ adım büyüklüğünü kullanarak $x_0 = 4.5$ noktasından gradyan inişini çalıştıralım. ($1/L$ yerine $1/(2L)$ seçiyoruz, çünkü $\eta = 1/L$ değerinde $1 - f''(0)\,\eta$ yerel büzülme çarpanı orijinde sıfırlanarak asimptotik hızı gizler.) $\eta = 1/(2L)$ değerinde ikinci dereceden tavan adım başına $\tfrac{3}{8L} f'(x_k)^2$ düşüşünü garanti eder ve PL eşitsizliği bunu $1 - \tfrac{3\mu}{4L}$ büzülme çarpanına dönüştürür.

<!--en:efad8e5b-->
$[-5, 5]$ üzerindeki PL sabiti $\mu \approx 0.1755$ ve $f''$ minimumu $-4$ olarak bulunur: fonksiyon dışbükey değildir ama PL koşulunu sağlar. Bu pencere yeterlidir; çünkü onun dışında $\tfrac12 f'(x)^2 / f(x)$ oranı bu değerin bir hayli üzerinde kalır ve $|x| \to \infty$ iken $2$ değerine yakınsar; Alıştırma :exref:`ex_mdl-convexity-show-that-polyak-ojasiewicz` bu sınırı ispatlar.

<!--en:cb1e8a8a-->
Bu $\mu$ ile garanti edilen çarpan adım başına yaklaşık $0.98$ olur. Ölçülen en büyük oran olan yaklaşık $0.978$, $\tfrac12 f'(x)^2/f(x)$ oranının $\mu$ minimumuna ulaştığı $x \approx 2.2$ yakınından gelir; dolayısıyla orada garanti neredeyse sıkıdır. Minimize edici yakınında oran $0.25$ değerine yerleşir. Bu limit yerel ikinci dereceden yaklaşımdan gelir: $0$ yakınında $f''(0) = 8$ ile $f \approx \tfrac12 f''(0)\,x^2$ olduğundan her adım $x$ değerini $1 - 8/16 = \tfrac12$ ile, $x$ değişkeninde ikinci dereceden olan kayıp farkını ise $\tfrac14$ ile çarpar.

<!--en:a3c12568-->
PL uzayın bir bölümünde de geçerli olabilir. $(ab - 1)^2$ için gradyan $\tfrac12\|\nabla f\|^2 = 2(a^2 + b^2) f$ eşitliğini sağlar; bu nedenle PL, $\{a^2 + b^2 \ge r^2\}$ bölgesi üzerinde $2r^2$ sabitiyle sağlanırken orijindeki eyer noktası yakınında hiçbir sabitle sağlanmaz. Geniş ağların çözümlemeleri aradeğerleyen çözümler yakınında bu tür yerel PL eşitsizlikleri kurar :cite:`Liu.Zhu.Belkin.2022`; bu sonuç eğitim kaybı için bir yakınsama hızı verir ancak genelleme hakkında bir şey söylemez.

<!--en:f10c4872-->
### Örtük Yanlılık

<!--en:df0273ff-->
Dışbükey olsun ya da olmasın bir kaybın çok sayıda küresel minimize edicisi bulunduğunda hangisine ulaşılacağına optimize edici karar verir: bir **örtük yanlılığa** sahiptir. Derin öğrenme için bu salt bir merak konusu değildir. Eğitim örneklerinden daha fazla ağırlığa sahip bir ağ verisine pek çok biçimde uyum sağlayabilir; bunların tümü aynı eğitim kaybına sahipken başka noktalarda farklı öngörüler üretir, dolayısıyla aralarındaki seçim modelin nasıl genelleyeceğini belirler. En yalın durum, örnek sayısının ağırlık sayısından az olduğu ve $\mathbf{X}$ matrisinin tam satır kertesine sahip olduğu eksik belirlenmiş en küçük karelerdir. Her $\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ gradyanı $\mathbf{X}$ matrisinin satır uzayında yer alır; bu nedenle $\mathbf{w}_0 = \mathbf{0}$ noktasından başlayan iterasyonlar bu uzaydan asla çıkmaz. Dolayısıyla limit, satır uzayındaki tek aradeğerleyici olan ve sözde tersin hesapladığı *en küçük normlu* aradeğerleyicidir (:numref:`sec_mdl-svd-low-rank` içindeki Alıştırma :exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent`). Ayrılabilir veri üzerindeki lojistik regresyonda ise kaybın hiçbir minimize edicisi yoktur; buna karşın iterasyonların yönü sert marjlı destek vektör makinesinin çözümü olan maksimum marjlı ayırıcıya yakınsar :cite:`Soudry.Hoffer.Nacson.ea.2018` (Alıştırma :exref:`ex_mdl-convexity-max-margin-bias`). Hangi minimize edicinin seçileceği modele, kayba, başlangıç noktasına ve güncelleme kuralına bağlıdır. Örneğin sabit bir köşegen $\mathbf{D}$ önkoşullayıcısı $\|\mathbf{w}\|^2$ yerine $\mathbf{w}^\top\mathbf{D}^{-1}\mathbf{w}$ ifadesini minimize eden aradeğerleyiciye götürür (Alıştırma :exref:`ex_mdl-convexity-implicit-bias-verified`); bu yüzden Adam optimize edicisinin (:numref:`sec_adam`) koordinat bazındaki adımları gradyan inişinin seçtiği çözümü seçmek zorunda değildir.

<!--en:4557e09f-->
Bu bölümdeki her sonuç tam gradyanı ve tüm $\mathbb{R}^d$ üzerinde serbestçe değişebilen ağırlıkları varsayar. Eğitim, yalnızca ortalamada doğru olan mini yığın gradyanlarını kullanır (:numref:`sec_mdl-stochastic-gradient-methods`) ve bir yuvara, simplekse ya da yarı uzaya hapsedilmiş bir ağırlık vektörü :numref:`sec_mdl-constrained-optimization-duality` içindeki izdüşümlere ve çarpanlara ihtiyaç duyar.

<!--en:30ac03ff-->
## Özet

<!--en:3b1d6e3c-->
Dışbükey bir fonksiyon kirişlerinin altında kalır. Türevlenebilir fonksiyonlar için bu özellik her teğetin üzerinde kalmaya, iki kez türevlenebilir fonksiyonlar için ise Hesse matrisinin pozitif yarı tanımlı olmasına eşdeğerdir; bir köşe noktasında gradyanın yerini alt gradyan alır. Tek bir gradyan fonksiyonu her yerde alttan sınırladığı için durağan bir nokta aynı zamanda küresel bir minimize edicidir ve iniş lemması gradyan inişi için küresel yakınsama hızlarına dönüşür: düzgün dışbükey $f$ için $L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$, güçlü dışbükeylik altında ise adım başına $1 - \mu/L$ çarpanı, yani yaklaşık $\kappa\log(1/\epsilon)$ adım elde edilir. Jensen eşitsizliği, beklentiler için yazılmış kiriş eşitsizliğidir ve $D_{\textrm{KL}} \ge 0$ sonucunu verir. Dört kapalılık kuralı menteşe, $\ell_1$ ve lojistik kayıpların dışbükeyliğini doğrular; log-sum-exp ve onunla birlikte softmax çapraz entropisi, Hesse matrisi bir kovaryans matrisi olduğu için dışbükeydir. Ağ kayıpları genel olarak dışbükey değildir. Bir PL eşitsizliğinin sağlandığı yerlerde doğrusal yakınsama hızı dışbükeylik olmadan da korunur ve çok sayıdaki minimize edici arasından optimize edicinin dinamiği bir tanesini seçer.

<!--en:2294243a-->
## Alıştırmalar

<!--en:f452c86c-->
1. **Normların ve maksimumların alt diferansiyelleri.** Her bir alt diferansiyeli :eqref:`eq_mdl-opt-subgradient` tanımından yararlanarak hesaplayın.
    1. $\mathbf{x} = \mathbf{0}$ noktası da dahil olmak üzere her $\mathbf{x} \in \mathbb{R}^d$ noktasında $\partial \|\mathbf{x}\|_2$ kümesini hesaplayın.
    1. $f(\mathbf{x}) = \max_i x_i$ olsun ve $\mathcal{A}(\mathbf{x}) = \{i : x_i = f(\mathbf{x})\}$ etkin koordinatlar kümesini göstersin. $\partial f(\mathbf{x})$ kümesinin $\{\mathbf{e}_i : i \in \mathcal{A}(\mathbf{x})\}$ kümesinin dışbükey zarfı olduğunu gösterin. Maksimum ortaklama üzerinden geri yayılım, gelen gradyanı en büyük değeri alan tek bir girdiye aktarır; dolayısıyla bu zarfın yalnızca bir $\mathbf{e}_i$ köşesini kullanır. İki veya daha fazla girdinin eşit maksimum değere ulaştığını varsayın. $-\mathbf{e}_i$ yönünde atılan küçük bir adımın $f$ değerini azaltmadığını gösterin. Hangi $\mathbf{g} \in \partial f(\mathbf{x})$ vektörleri için $-\mathbf{g}$ bir iniş yönüdür ve bunlardan hangisi $f$ fonksiyonunun $-\mathbf{g}/\|\mathbf{g}\|$ yönündeki yönlü türevini en negatif yapar?
    1. (a) şıkkını ve $\mathbf{0} \in \partial(\cdot)$ optimallik ölçütünü kullanarak $\lambda\|\mathbf{w}\|_2 + \tfrac12\|\mathbf{w} - \mathbf{z}\|^2$ ifadesini $\mathbf{w} \in \mathbb{R}^d$ üzerinde minimize edin; bu çözüm $\lambda\|\cdot\|_2$ fonksiyonunun proksimal operatörünü verir. Çözümün sıfır örüntüsünü, koordinat bazlı yumuşak eşikleme olan $w_i = \mathrm{sign}(z_i)\max(|z_i| - \lambda, 0)$ çözümününkiyle karşılaştırın. $\mathbf{w}$ tek bir gizli birimin çıkış ağırlıklarını topladığında bu ceza terimi ne işlev görür?
   :exlabel:`ex_mdl-convexity-compute-full-subdifferential-f`

<!--en:ea60ac33-->
1. **Dışbükey kombinasyonlar ve Jensen eşitsizliği.** $N$ noktanın dışbükey kombinasyonunu $\theta_i \ge 0$ ve $\sum_i \theta_i = 1$ olmak üzere $\sum_{i=1}^N \theta_i \mathbf{x}_i$ biçiminde yazalım.
    1. $N$ üzerinde tümevarım kullanarak dışbükey bir $C$ kümesinin, $C$ elemanlarının her dışbükey kombinasyonunu içerdiğini gösterin. Bu kapsama bağıntısı, :numref:`subsec_mdl-convex-sets` içindeki dışbükey zarf tanımını tamamlar.
    1. (a) şıkkını dışbükey bir $f$ fonksiyonunun epigrafına uygulayarak Jensen eşitsizliğinin :eqref:`eq_mdl-opt-jensen-finite` ile verilen sonlu biçimini türetin.
    1. Ortalaması $m$ ve varyansı $s^2$ olan bir $Z$ rastgele değişkeninin değerlerini içeren bir aralık üzerinde $f$ iki kez türevlenebilir olsun ve $\alpha \le f'' \le \beta$ koşulunu sağlasın. $\mathbb{E}[f(Z)] - f(m)$ Jensen farkının $\alpha s^2/2$ ile $\beta s^2/2$ arasında kaldığını gösterin. Bu sınırları metindeki $\alpha = \beta = 2$ olan $Z \in \{0, 2\}$ ve $f(x) = x^2$ iki noktalı örneği üzerinde doğrulayın. Ardından bu sonucu $f = -\log$ fonksiyonuna uygulayarak değerleri $[a, b] \subset (0, \infty)$ aralığında kalan bir $Z$ için $\log \mathbb{E}[Z] - \mathbb{E}[\log Z]$ ifadesini sınırlayın.
   :exlabel:`ex_mdl-convexity-prove-jensen-s-finite`

<!--en:79416eb2-->
1. **Minimize edicilerin varlığı.** $y_i \in \{\pm 1\}$ etiketleri için lojistik kayıp $\ell(\mathbf{w}) = \sum_i \log\bigl(1 + e^{-y_i \mathbf{w}^\top \mathbf{x}_i}\bigr)$ olsun ve $\mathbf{X}$, satırları $\mathbf{x}_i^\top$ olan matrisi göstersin. :numref:`subsec_mdl-why-convexity-matters` içindeki teklik önermesi, katı dışbükey bir fonksiyonun en fazla bir minimize edicisi olduğunu; boş olmayan içi boş olmayan kapalı bir dışbükey küme üzerindeki sürekli ve güçlü dışbükey bir fonksiyonun ise tam olarak bir minimize edicisi bulunduğunu belirtir.
    1. Bir $\mathbf{w}$ vektörünün her $i$ için $y_i \mathbf{w}^\top \mathbf{x}_i > 0$ koşulunu sağladığını, yani verilerin orijinden geçen bir hiperdüzlemle doğrusal olarak ayrılabildiğini varsayın. $\inf_{\mathbf{w}} \ell(\mathbf{w}) = 0$ olduğunu ve $\ell$ fonksiyonunun hiçbir minimize edicisi bulunmadığını gösterin.
    1. $\mathbf{X}$ tam sütun kertesine sahip olduğunda $\ell$ fonksiyonunun katı dışbükey olduğunu gösterin. Bu sonuç neden (a) şıkkıyla çelişmez?
    1. Her $\lambda > 0$ ve her veri kümesi için $\ell(\mathbf{w}) + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ fonksiyonunun tam olarak bir minimize edicisi olduğunu gösterin. Ceza terimi, teklik önermesinin hangi hipotezini sağlar?
   :exlabel:`ex_mdl-convexity-minimizer-existence`

<!--en:bedbd322-->
1. **Dışbükeyliğin ötesinde PL koşulu.** $f(x) = x^2 + 3\sin^2 x$ fonksiyonunu inceleyen kod hücresi, $[-5, 5]$ penceresi üzerinde PL sabitini $\mu \approx 0.1755$ olarak ölçer.
    1. $|x| \ge 5$ için $|f'(x)|$ değerini alttan ve $f(x)$ değerini üstten sınırlayın. Buradan :eqref:`eq_mdl-opt-pl` ile verilen PL eşitsizliğinin pencere üzerinde ölçülen sabitle tüm $\mathbb{R}$ üzerinde geçerli olduğu sonucuna varın.
    1. $n < d$ olmak üzere $\mathbf{X} \in \mathbb{R}^{n \times d}$ matrisi tam satır kertesine sahip olsun ve $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ tanımlansın. $f$ fonksiyonunun güçlü dışbükey olmadığını ve sonsuz sayıda minimize edicisi bulunduğunu, ancak $\mathbf{X}\mathbf{X}^\top$ matrisinin en küçük özdeğeri olan $\mu = \lambda_{\min}(\mathbf{X}\mathbf{X}^\top)$ sabitiyle PL eşitsizliğini sağladığını gösterin. Bu durumda $\eta = 1/L$ adım büyüklüğüne sahip gradyan inişi hangi doğrusal yakınsama hızına ulaşır ve $L$ sabiti $\mathbf{X}\mathbf{X}^\top$ ile nasıl ilişkilidir?
   :exlabel:`ex_mdl-convexity-show-that-polyak-ojasiewicz`

<!--en:f2de82c9-->
1. [code] **Uzaklığın büzülmesi.** ● :eqref:`eq_mdl-opt-rate-strong` yakınsama hızı $f - f^\star$ için adım başına $1 - \mu/L$ çarpanını garanti eder, ancak hız doğrulama hücresi $(1 - \mu/L)^2$ oranını ölçer. $f$, $\mu \mathbf{I} \preceq \nabla^2 f \preceq L \mathbf{I}$ koşulunu sağlayan iki kez sürekli türevlenebilir bir fonksiyon ve $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$ olsun. :numref:`sec_mdl-gradient-based-optimization` içinden iki sonuç kullanılır: $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$ kuadratik üst sınırı ve bir kuadratik fonksiyon üzerindeki en iyi sabit adım olan $\eta^\star = 2/(\mu + L)$ adımı.
    1. $\bar{\mathbf{H}}_k = \int_0^1 \nabla^2 f\bigl(\mathbf{x}^\star + s(\mathbf{x}_k - \mathbf{x}^\star)\bigr)\,ds$ olmak üzere $\nabla f(\mathbf{x}_k) = \bar{\mathbf{H}}_k (\mathbf{x}_k - \mathbf{x}^\star)$ yazın. Şu eşitsizliği gösterin:

       $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \max\bigl(|1 - \eta\mu|,\, |1 - \eta L|\bigr)\, \|\mathbf{x}_k - \mathbf{x}^\star\|.$$

    1. $\eta = 1/L$ ve $\kappa = L/\mu$ seçin. (a) şıkkını, her ikisi de $\mathbf{x}^\star$ noktasında yazılan :eqref:`eq_mdl-opt-strong-convexity` alt sınırı ve kuadratik üst sınır ile birleştirerek $f(\mathbf{x}_k) - f^\star \le \kappa\,(1 - \mu/L)^{2k}\,(f(\mathbf{x}_0) - f^\star)$ olduğunu gösterin. Hangi $k$ adımından itibaren bu sınır :eqref:`eq_mdl-opt-rate-strong` sınırından daha güçlüdür?
    1. Hız doğrulama hücresindeki $\kappa = 10$ tasarımında $\eta^\star = 2/11$ seçildiğinde $f - f^\star$ değerinin adım başına büzülme oranını öngörün. (İpucu: her iki özbileşen de mutlak değeri $9/11$ olan sayılarla çarpılır.) Hücredeki adımı değiştirerek öngörünüzü doğrulayın ve $\eta = 1/L$ durumunun aksine ilk oranın neden artık özel olmadığını açıklayın.
   :exlabel:`ex_mdl-convexity-distance-contraction`

<!--en:dd06d228-->
1. **Maksimum fonksiyonunun düzgünleştirilmesi.** ● Menteşe tipi ve en kötü durum amaç fonksiyonlarının biçimi olan afin fonksiyonların maksimumu, iki parçanın eşitlendiği her yerde bir kırılma noktasına sahiptir. Bir $\tau > 0$ sıcaklığı için $\mathbf{z} \in \mathbb{R}^m$ üzerinde $\mathrm{lse}_\tau(\mathbf{z}) = \tau\, \mathrm{lse}(\mathbf{z}/\tau)$ tanımlansın. Bu düzgünleştirme tekniği :citet:`Nesterov.2005` çalışmasına aittir.
    1. $\max_j z_j \le \mathrm{lse}(\mathbf{z}) \le \max_j z_j + \log m$ olduğunu gösterin ve buradan $\max_j z_j \le \mathrm{lse}_\tau(\mathbf{z}) \le \max_j z_j + \tau\log m$ sonucuna varın.
    1. Uygun seçilmiş bir $c$ sabiti için $\textrm{Var}(v_Y)$ değerini $\mathbb{E}[(v_Y - c)^2]$ ile üstten sınırlayarak ve :eqref:`eq_mdl-opt-lse-hessian` ifadesini kullanarak $\nabla^2 \mathrm{lse}_\tau(\mathbf{z})$ matrisinin en büyük özdeğerinin en fazla $1/(2\tau)$ olduğunu gösterin. Bu sınıra ulaşılır mı?
    1. $F(\mathbf{w}) = \max_j (\mathbf{A}\mathbf{w} + \mathbf{r})_j$ ve $F_\tau(\mathbf{w}) = \mathrm{lse}_\tau(\mathbf{A}\mathbf{w} + \mathbf{r})$ olsun; ayrıca $F_\tau$ fonksiyonunun $\mathbf{w}_0$ noktasına en fazla $R$ uzaklıkta bir minimize edicisi bulunduğunu varsayın. (b) şıkkını kullanarak $F_\tau$ fonksiyonunun $L = \|\mathbf{A}\|_2^2/(2\tau)$ için $L$-düzgün olduğunu ve $F_\tau$ üzerinde $\eta = 1/L$ ile atılan $k$ gradyan inişi adımının şu sınırı verdiğini gösterin:

       $$F(\mathbf{w}_k) - \min F \le \tau \log m + \frac{\|\mathbf{A}\|_2^2 R^2}{4\tau k}.$$

       Bu sınırı minimize edecek $\tau$ değerini seçin ve $\epsilon$ doğruluğunu garanti eden adım sayısını bulun. Gradyan inişinin yerini $O(LR^2/k^2)$ hatalı hızlandırılmış bir yöntem aldığında adım sayısı nasıl değişir?
   :exlabel:`ex_mdl-convexity-smoothing-maximum`

<!--en:6f2dfe68-->
1. [code] **Örtük yanlılık ve optimize edici.** ● :numref:`sec_mdl-svd-low-rank` içindeki :exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent` numaralı alıştırma, $n < d$ ve tam satır kerteli $\mathbf{X} \in \mathbb{R}^{n \times d}$ için $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ üzerinde $\mathbf{w}_0 = \mathbf{0}$ noktasından başlatılan gradyan inişinin $\mathbf{X}$ matrisinin satır uzayında kaldığını ve minimum normlu aradeğerleyici olan $\mathbf{X}^+\mathbf{y}$ çözümüne yakınsadığını kâğıt üzerinde gösterir. Burada başlangıç noktası yine $\mathbf{w}_0 = \mathbf{0}$ olarak kalırken algoritma değişir. Rastgele bir $4 \times 10$ boyutlu sistem alın ve her yöntemin limitini ve normunu `np.linalg.pinv(X) @ y` sonucuyla karşılaştırın.
    1. Gradyan inişini $\eta = 1/\lambda_{\max}(\mathbf{X}^\top \mathbf{X})$ adım büyüklüğüyle çalıştırın ve $\mathbf{I} - \mathbf{X}^+\mathbf{X}$ izdüşüm operatörüyle hesaplanan, $\mathbf{w}_k$ vektörünün satır uzayına dik bileşeninin normunu izleyin.
    1. Ağır top momentumu $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla f(\mathbf{w}_k) + \beta(\mathbf{w}_k - \mathbf{w}_{k-1})$ güncellemesini uygular. İterasyonların satır uzayında kaldığını gösterin ve limitlerini öngörün. Öngörünüzü (a) şıkkındaki adım büyüklüğü ve $\beta = 0.9$ ile doğrulayın.
    1. Güncellemeyi, elemanları $[0.1, 10]$ aralığından birörnek çekilmiş sabit bir $\mathbf{D}$ köşegen matrisi ve $\eta = 1/\lambda_{\max}(\mathbf{D}^{1/2} \mathbf{X}^\top \mathbf{X} \mathbf{D}^{1/2})$ için $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\, \mathbf{D} \mathbf{X}^\top (\mathbf{X}\mathbf{w}_k - \mathbf{y})$ köşegen önkoşullu adımıyla değiştirin. $\mathbf{u} = \mathbf{D}^{-1/2}\mathbf{w}$ değişken değiştirmesini kullanarak limiti kapalı biçimde bulun ve sayısal olarak doğrulayın. Limit hâlâ minimum normlu aradeğerleyici midir? Bu sonuç, koordinat bazlı adım büyüklükleri $\mathbf{D}$ gibi davranan Adam (:numref:`sec_adam`) benzeri uyarlamalı yöntemlerin örtük yanlılığı hakkında ne düşündürür?
    1. $\mathbf{A} = \mathbf{X}^\top \mathbf{X}$, $\mathbf{b} = \mathbf{X}^\top \mathbf{y}$ ve sırasıyla $j = 1, \ldots, d$ için $w_j \leftarrow (b_j - \sum_{i \ne j} A_{ji} w_i)/A_{jj}$ güncellemesiyle 1000 tarama boyunca tam döngüsel koordinat inişi çalıştırın. Limitin verileri aradeğerlediğini doğrulayın. Bu limit minimum normlu aradeğerleyici midir ve satır uzayı argümanının hangi adımı burada geçersiz kalır? Koordinatları birörnek rastgele seçerek çalıştırmayı üç kez tekrarlayın. Limit rastgele çekilişe bağlı mıdır?
   :exlabel:`ex_mdl-convexity-implicit-bias-verified`

<!--en:e208cbb4-->
1. [extended] **Gradyan inişinin maksimum marj yanlılığı.** ●● Orijinden geçen bir hiperdüzlemin ayırdığı veriler üzerinde lojistik kaybın minimize edicisi yoktur (:exref:`ex_mdl-convexity-minimizer-existence` numaralı alıştırmanın (a) şıkkı). Buna karşın :citet:`Soudry.Hoffer.Nacson.ea.2018`, bu kayıp üzerinde gradyan inişinin belirli bir yönde ıraksadığını kanıtlar: hemen hemen her veri kümesi için $\boldsymbol{\rho}_k$ sınırlı kalmak üzere iterasyonlar $\mathbf{w}_k = \hat{\mathbf{w}} \log k + \boldsymbol{\rho}_k$ bağıntısını sağlar; burada

   $$\hat{\mathbf{w}} = \mathop{\mathrm{argmin}}_{\mathbf{w}} \|\mathbf{w}\| \quad \textrm{subject to} \quad y_i \mathbf{w}^\top \mathbf{x}_i \ge 1 \textrm{ for all } i$$

   $\gamma = 1/\|\hat{\mathbf{w}}\|$ marjlı katı marjlı SVM çözümüdür. $\hat{\mathbf{w}}$ vektörü, $\alpha_i \ge 0$ olmak üzere $\hat{\mathbf{w}} = \sum_i \alpha_i y_i \mathbf{x}_i$ biçimiyle karakterize edilir; burada $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i = 1$ olmadığı sürece $\alpha_i = 0$ olur ve eşitliği sağlayan noktalar destek vektörleridir.
    1. Yönü sezgisel olarak türetin. $q = y_i \mathbf{w}^\top \mathbf{x}_i$ marjı cinsinden lojistik kaybı $e^{-q}$ kuyruğuyla değiştirin ve $\|\mathbf{u}\| = 1$ ile $g(k) \to \infty$ olmak üzere $\mathbf{w}_k = g(k)\,\mathbf{u} + O(1)$ biçimini varsayın. Negatif gradyanın asimptotik olarak en küçük $y_i \mathbf{u}^\top \mathbf{x}_i$ marjına sahip $y_i\mathbf{x}_i$ noktalarının negatif olmayan bir kombinasyonu olduğunu gösterin. Buradan $\mathbf{u}$ vektörünün $\hat{\mathbf{w}}$ ile orantılı olduğu sonucuna varın.
    1. Büyüme hızını türetin. $\dot{\mathbf{w}} = -\nabla \ell(\mathbf{w})$ gradyan akışında yalnızca destek vektörlerini tutun, bir $c > 0$ sabiti için $\dot g \approx c\, e^{-\gamma g}$ olduğunu gösterin ve $\|\mathbf{w}(t)\| \approx \|\hat{\mathbf{w}}\| \log t$ sonucuna varın.
    1. $+1$ etiketli $\mathbf{x}_1 = (0.5, 1.5)$ ve $\mathbf{x}_2 = (1.5, 0.5)$ destek vektörlerini, bunların $-1$ etiketli negatiflerini ve $\hat{\mathbf{w}} = (\tfrac12, \tfrac12)$ için $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i > 1$ koşulunu sağlayan sınıf başına 6 adet olmak üzere toplam 12 rastgele noktayı alın. $\mathbf{X}$, satırları $\mathbf{x}_i^\top$ olan $16 \times 2$ boyutlu matris olsun. Vektörleştirilmiş NumPy ile saniyeler içinde tamamlanan $10^6$ adım boyunca $\eta = 1/\|\mathbf{X}\|_2^2$ adım büyüklüğüyle $\mathbf{w}_0 = \mathbf{0}$ noktasından başlayarak toplam lojistik kayıp üzerinde gradyan inişi çalıştırın. Logaritmik eksende $k$'ye karşı $\|\mathbf{w}_k\|$ normunu, eğitim kaybını, $\mathbf{w}_k$ ile $\hat{\mathbf{w}}$ arasındaki açıyı ve $\gamma - \min_i y_i \mathbf{w}_k^\top \mathbf{x}_i / \|\mathbf{w}_k\|$ marj farkını çizin. $\|\mathbf{w}_k\|$ değerinin $\log k$ karşısındaki eğimini (b) şıkkıyla karşılaştırın.
    1. Eğitim hatası ilk birkaç adım içinde sıfıra ulaşır. $k = 10^3$ ile $k = 10^6$ arasında marj farkı ve eğitim kaybı hangi çarpanla değişir? Bu karşılaştırma, eğitim hatası sıfıra ulaşır ulaşmaz eğitimi durdurmak hakkında ne ifade eder?
   :exlabel:`ex_mdl-convexity-max-margin-bias`

<!--en:aee20456-->
1. **Log-bölüşüm fonksiyonunun dışbükeyliği.** Bu alıştırma, log-sum-exp önermesini :numref:`sec_mdl-exponential-family` içinde temel alınan log-bölüşüm fonksiyonlarına genelleştirir. Sonlu bir $\mathcal{X}$ kümesi, $h(x) > 0$ ağırlıkları, $\mathbf{T}(x) \in \mathbb{R}^p$ istatistikleri ve $\boldsymbol{\eta} \in \mathbb{R}^p$ doğal parametreleri (burada adım büyüklüğü değildir) için $A(\boldsymbol{\eta}) = \log\sum_{x \in \mathcal{X}} h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x))$ ve $p_{\boldsymbol{\eta}}(x) = h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x) - A(\boldsymbol{\eta}))$ tanımlansın.
    1. Beklenti ve kovaryans $p_{\boldsymbol{\eta}}$ altında alınmak üzere $\nabla A(\boldsymbol{\eta}) = \mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}]$ ve $\nabla^2 A(\boldsymbol{\eta}) = \textrm{Cov}_{\boldsymbol{\eta}}[\mathbf{T}]$ olduğunu gösterin.
    1. Buradan $A$ fonksiyonunun dışbükey olduğu ve ancak ve ancak sıfırdan farklı hiçbir $\mathbf{v}$ vektörü $\mathbf{v}^\top\mathbf{T}(x)$ ifadesini $\mathcal{X}$ üzerinde sabit yapmadığında katı dışbükey olduğu sonucuna varın.
    1. $\mathcal{X} = \{1, \ldots, d\}$, $\mathbf{T}(x) = \mathbf{e}_x$ ve $h \equiv 1$ seçimleriyle :eqref:`eq_mdl-opt-lse-hessian` ifadesini yeniden elde edin ve $A$ fonksiyonunun düz olduğu yönü belirtin.
    1. Ortalama istatistiği $\bar{\mathbf{T}} = \tfrac1n\sum_i \mathbf{T}(x_i)$ olan $x_1, \ldots, x_n$ gözlemleri için ortalama negatif log-olabilirlik fonksiyonu olan $A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top\bar{\mathbf{T}} - \tfrac1n\sum_i \log h(x_i)$ ifadesinin $\boldsymbol{\eta}$ cinsinden dışbükey olduğunu ve her minimize edicinin $\mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}] = \bar{\mathbf{T}}$ (moment eşleştirme) koşulunu sağladığını gösterin. (c) şıkkındaki softmax durumunda, sınıflardan biri hiç gözlemlenmediğinde neden hiçbir minimize edici bulunmaz?
   :exlabel:`ex_mdl-convexity-log-partition`

<!--en:0773990d-->
[Tartışmalar](https://d2l.discourse.group/t/36830)

<!--en:80446db9-->
Dışbükeylik<br>**dışbükey kümeler · kirişler, teğetler ve Hesse matrisleri · alt gradyanlar · Jensen eşitsizliği · yakınsama hızları · PL koşulu**

<!--en:9cd731ab-->
::: {.slide title="Durağan Nokta Ne Zaman Küresel Ölçekte Optimaldir?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:fff4d3fb-->
$\eta = 1/L$ adımlı gradyan inişi $\nabla f(\mathbf{x}) \approx \mathbf{0}$ olan bir noktaya güvenilir biçimde ulaşır ve Newton yöntemi oraya daha da hızlı varır. Ne var ki yerel durağanlık tek başına başka bir yerde çok daha derin bir vadinin bulunup bulunmadığını söyleyemez:

<!--en:b07e8d6b-->
- **Deney ($[-1.5, 1.5]$ üzerinde $500$ rastgele başlangıç):** İki 1B fonksiyon üzerinde özdeş gradyan inişini ($600$ adım, $\eta = 0.05$) çalıştırın:
  - **İkinci dereceden çanak** $f(x) = (x - \tfrac12)^2$: Her bir koşu tek küresel minimum olan $x^\star = 0.5$ noktasına yakınsar.
  - **Eğik çift kuyu** $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$: Koşuların kabaca $46\%$ kadarı, $x \approx -1.06$ ($\phi \approx -0.52$) konumundaki küresel minimumdan neredeyse bir tam birim daha kötü olan $x \approx 0.93$ ($\phi \approx 0.48$) noktasında tuzağa düşer.

<!--en:3f48f90c-->
- **Geometrik ayrım:** Çanak üzerindeki iki nokta arasına çizilen her kiriş grafiğin üzerinde kalırken, çift kuyunun orta tümseğini aşan kirişler eğrinin altından geçer.

<!--en:ad64379f-->
- **Dışbükeyliğin kazandırdığı:** Dışbükey bir fonksiyonda her teğet hiperdüzlem amaç fonksiyonunu küresel olarak alttan kestirir ve $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ koşulunu sarsılmaz bir küresel optimallik sertifikasına dönüştürür.

<!--en:b195e95c-->
::: {.slide title="Dışbükey Kümeler: Doğru Parçaları Kümenin İçinde Kalır"}

<!--en:a8826c43-->
[Dışbükey Kümeler]{.kicker}

<!--en:f0dd9e3b-->
Bir $C \subseteq \mathbb{R}^d$ kümesi, herhangi iki $\mathbf{x}, \mathbf{y} \in C$ noktasını birleştiren doğru parçası tüm $\theta \in [0, 1]$ değerleri için bütünüyle $C$ içinde kalıyorsa **dışbükeydir**:

<!--en:ddf9d996-->
- **Dışbükey olmayan karşı örnek:** $\{1 \le \|\mathbf{x}\|_2 \le 2\}$ halkası $(\pm\tfrac32, 0)$ noktalarını içerir, ancak orta noktaları olan $\mathbf{0}$ ortadaki boşluğa düşer.

<!--en:33ed726c-->
- **Üç temel aile:**
  1. **Hiperdüzlemler ve yarı uzaylar:** $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ ve $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$ (doğrusallık gereği).
  2. **Norm yuvarları:** Herhangi bir norm için $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ (üçgen eşitsizliği ve türdeşlik gereği).
  3. **Olasılık simpleksi:** $\Delta = \{\mathbf{p} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{p} = 1\}$.

<!--en:916d6604-->
::: {.slide title="Kesişimler ve Dışbükey Zarflar Yeni Kümeler İnşa Eder"}

<!--en:a8826c43-2-->
[Dışbükey Kümeler]{.kicker}

<!--en:b13e7b3f-->
- **Keyfi kesişimler dışbükeyliği korur:** Her $C_i$ dışbükeyse $\bigcap_{i \in \mathcal{I}} C_i$ kümesi de dışbükeydir (örneğin $\Delta$ simpleksi ve $\mathbb{S}_+^d$ PSD konisi).

<!--en:e99a2684-->
- **Dışbükey zarf (içeriden dışarıya):** $S$ kümesini içeren en küçük dışbükey küme tüm dışbükey kombinasyonların kümesidir:
  $$\mathrm{conv}(S) = \left\{\sum_{i=1}^m \theta_i \mathbf{x}_i : \mathbf{x}_i \in S,\; \theta_i \ge 0,\; \sum_{i=1}^m \theta_i = 1\right\}$$

<!--en:e2ff44f4-->
::: {.slide title="Sıfırıncı Mertebe Sınama: Kirişler Grafiğin Üzerinde Kalır"}

<!--en:4015f8bd-->
[Dışbükey Fonksiyonlar]{.kicker}

<!--en:f2ee8071-->
Dışbükey bir $C$ kümesi üzerindeki bir $f : C \to \mathbb{R}$ fonksiyonu, her kiriş grafiğinin üzerinde veya üstünde kalıyorsa ($\theta \in [0, 1]$) **dışbükeydir**:

<!--en:d8437643-->
- **Üstgrafikler:** $f$ fonksiyonunun dışbükey olması için gerek ve yeter koşul $\mathrm{epi}(f) = \{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$ üstgrafiğinin dışbükey bir küme olmasıdır.

<!--en:02ecbaff-->
- **Alt seviye kümeleri:** Dışbükey bir fonksiyonun her $\{\mathbf{x} : f(\mathbf{x}) \le c\}$ alt seviye kümesi dışbükeydir ($\sqrt{|x|}$ için tersi geçerli olmasa da).

<!--en:3fa07f14-->
::: {.slide title="Dışbükey Fonksiyonun Her Yerel Minimumu Küreseldir"}

<!--en:b100cd5e-->
[Küresel Optimallik]{.kicker}

<!--en:4ac05efc-->
Sıfırıncı mertebe kiriş eşitsizliği sahte yerel minimumları doğrudan eler:

<!--en:b06df74f-->
- **Teorem:** $f$ dışbükey bir $C$ kümesi üzerinde dışbükeyse, $f$ fonksiyonunun $C$ üzerindeki her $\mathbf{x}^\star$ yerel minimize edicisi bir küresel minimize edicidir.

<!--en:d36cceac-->
- **Üç satırlık ispat:** Herhangi bir $\mathbf{y} \in C$ ve küçük $\theta > 0$ için $\mathbf{z}_\theta = (1 - \theta)\mathbf{x}^\star + \theta\mathbf{y}$ noktası, $\mathbf{x}^\star$ noktasının minimal olduğu yerel komşuluğun içinde kalır:
  $$f(\mathbf{x}^\star) \le f(\mathbf{z}_\theta) \le (1 - \theta)f(\mathbf{x}^\star) + \theta f(\mathbf{y})$$

<!--en:84c3b383-->
- $(1-\theta)f(\mathbf{x}^\star)$ terimini çıkarıp $\theta > 0$ değerine bölmek tüm $\mathbf{y} \in C$ için $f(\mathbf{x}^\star) \le f(\mathbf{y})$ verir.

<!--en:20076d86-->
::: {.slide title="Eğik Çift Kuyu Üzerinde Yarışan Çanaklar"}

<!--en:b100cd5e-2-->
[Küresel Optimallik]{.kicker}

<!--en:f32d4238-->
$[-1.5, 1.5]$ üzerinde birörnek rastgele seçilen $500$ ilk değerden $600$ adımlık gradyan inişi ($\eta = 0.05$) çalıştırmak, $(x - \tfrac12)^2$ fonksiyonunun tek çanağını $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$ fonksiyonunun iki çanağıyla karşılaştırır:

<!--en:40b9f993-->
- $\phi$ fonksiyonunun iki çanağını ayıran yerel maksimum, $\phi'(x) = 4x^3 - 4x + \tfrac12 = 0$ denkleminin $x_{\max} \approx 0.127$ noktasındaki orta köküdür; bu nedenle başlangıçların $(1.5 - 0.127)/3 \approx 45.8\%$ kadarı alt optimal sağ kuyuya iner.

<!--en:4a1cec23-->
::: {.slide title="Birinci Mertebe Sınama: Teğetlerin Küresel Alt Sınırı"}

<!--en:4015f8bd-2-->
[Dışbükey Fonksiyonlar]{.kicker}

<!--en:76b2b73b-->
$f$ dışbükey bir $C$ kümesi üzerinde türevlenebilir olduğunda dışbükeylik, herhangi bir $\mathbf{x} \in C$ noktasındaki teğet hiperdüzlemin tüm $\mathbf{y} \in C$ noktaları için $f$ fonksiyonunun **küresel bir alt kestirimcisi** olmasına eşdeğerdir:

<!--en:9744116a-->
- **Optimizasyon ispatlarına neden güç verir?** $\mathbf{x}$ noktasında hesaplanan *tek* bir gradyan, tüm tanım kümesi boyunca $f(\mathbf{y})$ değerini alttan sınırlar.

<!--en:53dacb90-->
- **Doğrudan optimallik sertifikası:** $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ ise her $\mathbf{y} \in C$ için $f(\mathbf{y}) \ge f(\mathbf{x}^\star) + \mathbf{0}^\top(\mathbf{y} - \mathbf{x}^\star) = f(\mathbf{x}^\star)$ olur.

<!--en:20ee7bd0-->
::: {.slide title="İkinci Mertebe Sınama: Pozitif Yarı Tanımlı Hesse Matrisi"}

<!--en:4015f8bd-3-->
[Dışbükey Fonksiyonlar]{.kicker}

<!--en:e89c6ac0-->
$f$ *açık* dışbükey bir $C$ kümesi üzerinde iki kez türevlenebilir olduğunda, $f$ fonksiyonunun dışbükey olması için gerek ve yeter koşul Hesse matrisinin her yerde pozitif yarı tanımlı olmasıdır:

<!--en:0f766e7c-->
- **Geometrik yorum:** Her 1B $g(t) = f(\mathbf{x} + t\mathbf{v})$ kesiti negatif olmayan $g''(0) = \mathbf{v}^\top \nabla^2 f(\mathbf{x})\mathbf{v} \ge 0$ ikinci türevine sahiptir; dolayısıyla yüzey her yön boyunca yukarı doğru bükülür.

<!--en:01ffc71f-->
- **Tek satırda belgelenen temel örnekler:**
  - *İkinci dereceden fonksiyonlar:* $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} + \mathbf{b}^\top\mathbf{x}$ için $\nabla^2 f(\mathbf{x}) = \mathbf{A}$ olduğundan dışbükeylik $\iff \mathbf{A} \succeq \mathbf{0}$.
  - *Doğrusal en küçük kareler:* $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ için $\nabla^2 f(\mathbf{w}) = \mathbf{X}^\top\mathbf{X}$ ve tüm $\mathbf{v}$ vektörleri için $\mathbf{v}^\top\mathbf{X}^\top\mathbf{X}\mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$.
  - *Skaler yapıtaşları:* $e^x$ ($f'' = e^x > 0$), $x > 0$ üzerinde $-\log x$ ($f'' = 1/x^2 > 0$) ve $x > 0$ üzerinde $x\log x$ ($f'' = 1/x > 0$).

<!--en:10f50a00-->
::: {.slide title="Üç Karakterizasyon Birbirini Nasıl İspatlar?"}

<!--en:7a33f583-->
[Eşdeğerlik İspatı]{.kicker}

<!--en:12728b35-->
Üç sınamanın tümü bire bir aynı düzgün fonksiyon sınıfını tanımlar:

<!--en:23c30b95-->
- **0. $\Rightarrow$ 1. mertebe:** $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$ noktasındaki kiriş eşitsizliğini $\theta$ değerine bölün ve $\theta \downarrow 0$ limitini alın.

<!--en:26d83a91-->
- **1. $\Rightarrow$ 0. mertebe:** $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$ noktasındaki teğet sınırını $\mathbf{x}$ ve $\mathbf{y}$ yönlerinde uygulayıp ağırlıklı toplamlarını alın.

<!--en:c5b90c0c-->
- **1. $\iff$ 2. mertebe:** $\mathbf{x} + t(\mathbf{y}-\mathbf{x})$ boyunca 1B Taylor açılımıyla teğetin üzerindeki fark $\tfrac12(\mathbf{y}-\mathbf{x})^\top\nabla^2 f(\mathbf{z}_\tau)(\mathbf{y}-\mathbf{x}) \ge 0$ olur.

<!--en:559519a0-->
::: {.slide title="Kirişleri, Teğetleri ve Hesse Matrislerini Kodda Sınama"}

<!--en:63718f6d-->
[Deneysel Doğrulama]{.kicker}

<!--en:b3fb47aa-->
$[-1.5, 1.5]^d$ üzerinde rastgele $1{,}000$ nokta çifti örneklemek, en küçük kareler $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ ile çift kuyu $\phi(x)$ üzerinde her üç koşulu da sınar:

<!--en:ea5f41fe-->
**Sayısal sınamanın bakışımsızlığı:** Tek bir pozitif kiriş veya teğet farkı çift kuyu için dışbükeyliği *çürüten* eksiksiz bir karşı örnektir ($\phi''(0) = -4 < 0$); oysa en küçük kareler için dışbükeyliği ispatlamak $\mathbf{X}^\top\mathbf{X} \succeq \mathbf{0}$ analitik kanıtını gerektirir.

<!--en:f4e8803e-->
::: {.slide title="Katı ve Güçlü Dışbükeylik ile İkinci Dereceden Taban"}

<!--en:4ee0f87f-->
[Güçlü Dışbükeylik]{.kicker}

<!--en:87a72c3c-->
Yalın ve hatta katı dışbükeylik, gradyan inişinin süründüğü keyfi derecede yatay bölgelere izin verir ($x = 0$ yakınında $f''(0) = 0$ olan $f(x) = x^4$ gibi). **$\mu$-güçlü dışbükeylik** ($\mu > 0$), $f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ farkının dışbükey olmasını şart koşar:

<!--en:cd37f07f-->
- **Matris karakterizasyonu:** İki kez türevlenebilir $f$ için $\mu$-güçlü dışbükeyliğin sağlanması için gerek ve yeter koşul her yerde $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ olmasıdır (her Hesse özdeğeri en az $\mu$ kadardır).

<!--en:ec5e6b50-->
- **Varlık ve teklik:** Kapalı dışbükey bir küme üzerindeki her sürekli $\mu$-güçlü dışbükey fonksiyonun alt seviye kümeleri sınırlıdır ve bu nedenle *tek bir* $\mathbf{x}^\star$ küresel minimize edicisi vardır.

<!--en:f78a8d75-->
- **Ağırlık sönümü optimizasyona neden yardımcı olur?** Herhangi bir dışbükey kayba $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ eklemek amaç fonksiyonunu hemen $\lambda$-güçlü dışbükey yapar.

<!--en:16d3105b-->
::: {.slide title="Eğrilik Kıskacı ve Koşul Sayısı"}

<!--en:4ee0f87f-2-->
[Güçlü Dışbükeylik]{.kicker}

<!--en:f1ca05d7-->
$\mu$-güçlü dışbükeyliği $L$-düzgünlükle birleştirmek ($\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$), her $\mathbf{x}$ noktasında $f(\mathbf{y})$ fonksiyonunu iki teğet parabol arasına sıkıştırır:

<!--en:92cbef3c-->
- **İkinci dereceden taban ($\mu$):**
  $$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$$

<!--en:8dd0cb9b-->
- **İkinci dereceden tavan ($L$):**
  $$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{L}{2}\|\mathbf{y}-\mathbf{x}\|^2$$

<!--en:16168754-->
- **Genel koşul sayısı:** $\kappa = L/\mu \ge 1$ (sağdaki $\tfrac12 x^2 + 3\log\cosh x$ için $\mu = 1, L = 4 \implies \kappa = 4$).

<!--en:0f324e80-->
::: {.slide title="Alt Gradyanlar: Köşelerde Destek Hiperdüzlemleri"}

<!--en:50f1e4aa-->
[Düzgün Olmayan Dışbükeylik]{.kicker}

<!--en:0e1c0b7d-->
$\|\mathbf{x}\|_1$ ve $\max(0, 1 - z)$ menteşe kaybı gibi düzgün olmayan dışbükey kayıpların gradyanın var olmadığı köşeleri vardır. Bir $\mathbf{g} \in \mathbb{R}^d$ vektörü tüm $\mathbf{y}$ noktaları için küresel bir destek hiperdüzlemi tanımlıyorsa $\mathbf{x}$ noktasında $f$ fonksiyonunun bir **alt gradyanıdır**:

<!--en:a940a468-->
- **Alt diferansiyel $\partial f(\mathbf{x})$:** $\mathbf{x}$ noktasındaki tüm alt gradyanların kümesi (örneğin $\partial|x|(0) = [-1, 1]$).

<!--en:509d0cb4-->
- **Evrensel optimallik kuralı:** $\mathbf{x}^\star$ noktasının $f$ fonksiyonunun küresel bir minimize edicisi olması için gerek ve yeter koşul $\mathbf{0} \in \partial f(\mathbf{x}^\star)$ olmasıdır.

<!--en:d7b945fa-->
::: {.slide title="Jensen Eşitsizliği: Dışbükey Fonksiyonların Beklentileri"}

<!--en:fcd9e0bd-->
[Dışbükeyliğin Sonuçları]{.kicker}

<!--en:f0f71b66-->
Herhangi bir dışbükey $f : C \to \mathbb{R}$ ve ortalaması $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ olan rastgele bir $\mathbf{Z} \in C$ vektörü için:

<!--en:0e181874-->
- **Üç satırlık ispat:** $f(\mathbf{Z}) \ge f(\mathbf{m}) + \mathbf{g}^\top(\mathbf{Z} - \mathbf{m})$ olacak biçimde bir $\mathbf{g} \in \partial f(\mathbf{m})$ alt gradyanı seçin; beklenti almak $\mathbf{g}^\top\mathbb{E}[\mathbf{Z} - \mathbf{m}] = 0$ doğrusal terimini yok eder.

<!--en:239bfef5-->
- **Katı eşitlik sertifikası:** Katı dışbükey $f$ için eşitliğin sağlanması için gerek ve yeter koşul neredeyse kesin olarak $\mathbf{Z} = \mathbf{m}$ olmasıdır.

<!--en:a7b455d2-->
::: {.slide title="Jensen Eşitsizliği KL Iraksamasının ≥ 0 Olduğunu İspatlar"}

<!--en:e3be9381-->
[Bilgi Kuramı]{.kicker}

<!--en:51b32d5b-->
Jensen eşitsizliği olasılık, istatistik ve varyasyonel çıkarım genelindeki temel eşitsizliklerin arkasındaki ana araçtır:

<!--en:284e65a3-->
- **KL ıraksamasının negatif olmaması (Gibbs eşitsizliği):** $Z \sim p$ iken $R = q(Z)/p(Z)$ tanımlanan $p, q$ dağılımları için katı dışbükey $-\log$ fonksiyonuna Jensen eşitsizliğini uygulayın:
  $$D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_p\big[-\log R\big] \ge -\log\big(\mathbb{E}_p[R]\big) = -\log\sum_x p(x)\frac{q(x)}{p(x)} = -\log 1 = 0$$
  $-\log$ fonksiyonunun katı dışbükeyliği, neredeyse kesin olarak $D_{\mathrm{KL}}(p \,\|\, q) = 0 \iff R = 1$ ve $\iff p = q$ olmasını garanti eder.

<!--en:3bf2bb19-->
- **AO–GO eşitsizliği:** İçbükey $\log$ fonksiyonuna Jensen eşitsizliğini uygulamak $x_i > 0$ için $\frac{1}{N}\sum_{i=1}^N x_i \ge \big(\prod_{i=1}^N x_i\big)^{1/N}$ verir.

<!--en:582a684b-->
- **Kanıt alt sınırı (ELBO):** $\log \mathbb{E}_{q(z)}[p(x, z)/q(z)] \ge \mathbb{E}_{q(z)}[\log(p(x, z)/q(z))]$ alt sınırı varyasyonel otokodlayıcılara ve EM algoritmasına güç verir.

<!--en:96f818c0-->
::: {.slide title="Jensen ve KL Ölçeklenmesinin Monte Carlo Doğrulaması"}

<!--en:e3be9381-2-->
[Bilgi Kuramı]{.kicker}

<!--en:d1fb8799-->
$10^6$ adet standart normal $Z \sim \mathcal{N}(0, 1)$ örneği çekmek $f(x) = e^x$ için sabit yapısal Jensen farkını doğrularken, $q$ dağılımını $p$ içine karıştırmak KL ıraksamasının ikinci dereceden $O(\varepsilon^2)$ yakınsamasını gösterir:

<!--en:a21b110e-->
- $Z \sim \mathcal{N}(0, 1)$ için $\mathbb{E}[e^Z] = e^{1/2} \approx 1.6487 > 1 = e^{\mathbb{E}[Z]}$.

<!--en:542a5403-->
- $\varepsilon$ değerindeki her $10\times$ azalma, $D_{\mathrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \frac{\varepsilon^2}{2}\sum_x \frac{(q(x)-p(x))^2}{p(x)}$ değerini $100\times$ küçültür.

<!--en:780a0661-->
::: {.slide title="Yalın Dışbükeylik Neden Yavaş Kalabilir: x² ve x⁴"}

<!--en:9050d033-->
[Yakınsama Hızları]{.kicker}

<!--en:e3c6fb43-->
Hem $f(x) = x^2$ hem de $f(x) = x^4$ tek küresel minimize edicisi $x^\star = 0$ olan düzgün ve katı dışbükey fonksiyonlardır, ancak yalnızca $x^2$ güçlü dışbükeydir. Gradyan inişini ($\eta = 1/8$, $x_0 = 1$) çalıştırmak büyük bir hız uçurumu ortaya koyar:

<!--en:2796c0b6-->
- $x^2$ ($\mu = 2$) üzerinde $x_k = (0.75)^k$ yalnızca $49$ adımda $10^{-6}$ altına düşer; $x^4$ ($f''(0) = 0$) üzerinde ise $1 - 4\eta x_k^2 \to 1$ büzülme çarpanı bire yaklaşır ve $x_k \sim 1/\sqrt{k}$ ($f(x_k) \sim 1/k^2$) hızında kalır.

<!--en:165fdd8a-->
::: {.slide title="Düzgün Dışbükey İniş İçin O(1/k) Hızını İspatlama"}

<!--en:92320639-->
[Yakınsama İspatı]{.kicker}

<!--en:81d7acc1-->
Minimize edicisi $\mathbf{x}^\star$ olan herhangi bir dışbükey ve $L$-düzgün $f$ fonksiyonu için $\eta = 1/L$ adımlı gradyan inişi şunu sağlar:

<!--en:d162cd14-->
- **Adım 1: İniş lemmasını ve teğet alt sınırını birleştirin:** $f(\mathbf{x}_k) - f^\star \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$ olduğundan,
  $$f(\mathbf{x}_{j+1}) - f^\star \le \nabla f(\mathbf{x}_j)^\top(\mathbf{x}_j - \mathbf{x}^\star) - \frac{1}{2L}\|\nabla f(\mathbf{x}_j)\|^2$$

<!--en:34ed45c4-->
- **Adım 2: Tam kareye tamamlayarak uzaklık düşüşüne çevirin:**
  $$f(\mathbf{x}_{j+1}) - f^\star \le \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \big\|\mathbf{x}_j - \tfrac{1}{L}\nabla f(\mathbf{x}_j) - \mathbf{x}^\star\big\|^2\Big) = \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \|\mathbf{x}_{j+1} - \mathbf{x}^\star\|^2\Big)$$

<!--en:bb5f595e-->
- **Adım 3: $j = 0, \ldots, k-1$ üzerinden teleskopik toplam alın:** $f(\mathbf{x}_j)$ artmayan olduğundan, $d$ boyutundan bağımsız biçimde $k(f(\mathbf{x}_k) - f^\star) \le \sum_{j=0}^{k-1}(f(\mathbf{x}_{j+1}) - f^\star) \le \frac{L}{2}\|\mathbf{x}_0 - \mathbf{x}^\star\|^2$ elde edilir.

<!--en:52dd19f1-->
::: {.slide title="Güçlü Dışbükeylik Altında Doğrusal Hızı İspatlama"}

<!--en:92320639-2-->
[Yakınsama İspatı]{.kicker}

<!--en:73099295-->
$\mu$-güçlü dışbükeyliği eklemek, doğrusal altı $O(1/k)$ hızını geometrik (doğrusal) yakınsamaya yükseltir:

<!--en:ea749ebe-->
- **Adım 1: Gradyan normunu alt optimallik farkıyla alttan sınırlayın:** $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$ ikinci dereceden tabanının her iki tarafını $\mathbf{y}$ üzerinden minimize edin (sağ taraf $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$ noktasında minimize edilir):
  $$f^\star \ge f(\mathbf{x}) - \frac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2 \implies \frac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\big(f(\mathbf{x}) - f^\star\big)$$

<!--en:2526f1eb-->
- **Adım 2: $\eta = 1/L$ adımındaki iniş lemmasında yerine koyun:**
  $$f(\mathbf{x}_{k+1}) - f^\star \le \big(f(\mathbf{x}_k) - f^\star\big) - \frac{1}{2L}\|\nabla f(\mathbf{x}_k)\|^2 \le \left(1 - \frac{\mu}{L}\right)\big(f(\mathbf{x}_k) - f^\star\big)$$

<!--en:582851f3-->
- **Geometrik büzülme:** $k$ adımı açmak $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f(\mathbf{x}_0) - f^\star)$ verir ve $\epsilon$ göreli doğruluğuna $O(\kappa \log(1/\epsilon))$ iterasyonda ulaşır.

<!--en:4d93f125-->
::: {.slide title="İkinci Dereceden Fonksiyonlarda Gerçek Büzülme Çarpanını Ölçme"}

<!--en:63718f6d-2-->
[Deneysel Doğrulama]{.kicker}

<!--en:2f4003d3-->
Özdeğerleri $\mu = 1$ ve $L = 10$ ($\kappa = 10$) olan bir en küçük kareler probleminde $\eta = 1/L$ adımlı gradyan inişini sınamak, gerçek kayıp farkının $1 - \mu/L = 0.90$ yerine $(1 - \mu/L)^2 = 0.81$ çarpanıyla büzüldüğünü gösterir:

<!--en:3928dd22-->
- **Çarpanın neden karesi alınır?** $\eta = 1/L$ değerinde ilk adım dik özvektör hatasını $1 - L/L = 0$ ile çarpar; geriye kalan yavaş uzaklık her adımda $1 - \mu/L = 0.9$ çarpanıyla küçüldüğünden ikinci dereceden kayıp farkı $(1 - \mu/L)^2 = 0.81$ çarpanıyla küçülür.

<!--en:0c6ba39e-->
::: {.slide title="Dışbükey Kayıpları Tanımak İçin Dört Kapalılık Kuralı"}

<!--en:1f29e515-->
[Dışbükey Kalkülüs]{.kicker}

<!--en:8afceaec-->
- **Negatif olmayan toplamlar ve afin girdiler:** $\sum_{i=1}^m w_i f_i(\mathbf{x})$ ($w_i \ge 0$) ve $\mathbf{w} \mapsto f(\mathbf{X}\mathbf{w} + \mathbf{b})$ dışbükeyliği korur.

<!--en:18639ae6-->
- **Noktasal maksimum:** $\mathrm{epi}(\max_i f_i) = \bigcap_i \mathrm{epi}(f_i)$ olduğundan $\max_i f_i(\mathbf{x})$ dışbükeydir (menteşe kaybını ve $\|\mathbf{w}\|_1$ normunu belgeler).

<!--en:b03d5ac7-->
- **Monoton bileşke:** $g$ dışbükey, $h$ ise dışbükey *ve azalmayan* olduğunda $h(g(\mathbf{x}))$ dışbükeydir (monotonluğu bırakmak dışbükey olmayan $(x^2 - 1)^2$ çift kuyusunu verir).

<!--en:8d7280ca-->
::: {.slide title="Log-Sum-Exp ve Softmax Kovaryans Hesse Matrisi"}

<!--en:1f29e515-2-->
[Dışbükey Kalkülüs]{.kicker}

<!--en:d9ebe4a6-->
Çok sınıflı çapraz entropi için $\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^d e^{x_i}$ fonksiyonunun gradyanı $\nabla\mathrm{lse}(\mathbf{x}) = \mathbf{s} = \mathrm{softmax}(\mathbf{x})$, Hesse matrisi ise $Y \sim \mathbf{s}$ dağılımından çekilen bir $\mathbf{e}_Y$ one-hot sınıf vektörünün kovaryansıdır:

<!--en:94281aa2-->
- $v_Y$ sınırlı olduğundan her yerde $\lambda_{\max}(\nabla^2\mathrm{lse}(\mathbf{x})) \le \tfrac12$ ($\tfrac12$-düzgün) sağlanır; $\mathbf{1}$ boyunca eğrilik sıfırdır (kaydırma değişmezliği) ve öngörüler emin olduğunda eğrilik sıfıra yakındır.

<!--en:d6629923-->
::: {.slide title="Derin Sinir Ağları Neden Dışbükey Değildir?"}

<!--en:c74a1608-->
[Dışbükeyliğin Ötesinde]{.kicker}

<!--en:ad1e3d46-->
İki ağırlıklı skaler bir $f(a, b) = (ab - 1)^2$ ağı bile dışbükeyliği bozar; çünkü afin olmayan bir iç katmanla bileşke almak kapalılık kurallarımızı ihlal eder:

<!--en:5befc1c4-->
- **Dışbükey olmayan minimize edici kümesi:** Küresel minimize ediciler $\{ab = 1\}$ hiperbolünü oluşturur. $(1, 1)$ ile $(-1, -1)$ noktalarının orta noktası olan $(0, 0)$ orijini, $f(0, 0) = 1$ değerine ve $\pm 2$ Hesse özdeğerlerine sahip bir eyer noktasıdır.

<!--en:4dfbf226-->
- **Derin ağlarda permütasyon simetrisi:** Bir katmanın $m$ gizli birimini permüte etmek aynı kayba sahip $m!$ farklı parametre vektörü üretir; bunların orta noktaları gizli öznitelikleri çökertir ve kaybı yükseltir.

<!--en:7339282e-->
::: {.slide title="Polyak–Łojasiewicz Koşulu ve Örtük Yanlılık"}

<!--en:c74a1608-2-->
[Dışbükeyliğin Ötesinde]{.kicker}

<!--en:65b591a7-->
Güçlü dışbükeylik ispatımıza geri dönüp bakın: dışbükeyliği *yalnızca* **Polyak–Łojasiewicz (PL) eşitsizliğini** kurmak için kullanmıştı:

<!--en:48dedfb4-->
- **Dışbükey olmayan PL yüzeyleri:** $f(x) = x^2 + 3\sin^2 x$ fonksiyonu $f''(x) \in [-4, 8]$ özelliğine sahiptir (dışbükey değildir), ancak $\mu \approx 0.1755$ ile PL koşulunu sağlar ve doğrusal yakınsar. Geniş aşırı parametreli ağlar aradeğerleyen minimize edici manifoldları çevresinde yerel PL koşullarını sağlar ve burada optimize edicinin **örtük yanlılığı** belirli bir çözümü seçer (örneğin en küçük $\ell_2$ normu veya maksimum marj).

<!--en:c812d48e-->
::: {.slide title="Kavram Kontrolü: Dışbükeylik, Hızlar ve Alt Gradyanlar"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:a36280b3-->
Dışbükeylik sınamaları, alt gradyanlar ve yakınsama hızları üzerindeki kavrayışınızı sınayın:

<!--en:180ee966-->
1. $x > 0$ üzerinde $f(x) = x\log x$ fonksiyonunu ele alın. $f$, $(0, \infty)$ üzerinde dışbükey midir? $(0, 1]$ üzerinde $\mu$-güçlü dışbükey midir? $(0, \infty)$ üzerinde $\mu$-güçlü dışbükey midir?

<!--en:ee1df048-->
2. $f(z) = \max(0, 1 - z)$ menteşe kaybının $z = 1$ köşesindeki $\partial f(z)$ alt diferansiyeli nedir?

<!--en:5a73af4e-->
3. $\eta = 1/L = 10^{-3}$ ile $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ üzerinde $f(\mathbf{x}_k) - f^\star$ farkını $10^{-6}$ oranında küçültmek için genel $(1 - \mu/L)^k$ sınırına karşılık ikinci dereceden tam $(1 - \mu/L)^{2k}$ hızına göre kaç adım gerekir?

<!--en:ca5ab381-->
**Yanıtlar:** **(1)** $f''(x) = 1/x > 0$ olduğundan $f$, $(0, \infty)$ üzerinde katı dışbükeydir. $(0, 1]$ üzerinde $f''(x) \ge 1$ olduğundan $1$-güçlü dışbükeydir. $(0, \infty)$ üzerinde ise $x \to \infty$ iken $f''(x) = 1/x \to 0$ olduğundan hiçbir pozitif $\mu > 0$ değeri $f''(x)$ türevini küresel olarak alttan sınırlayamaz. **(2)** Sol türev $f'_-(1) = -1$ ve sağ türev $f'_+(1) = 0$ olduğundan $\partial f(1) = [-1, 0]$ olur. **(3)** Genel sınıf sınırı olan $(1 - 10^{-3})^k \le 10^{-6}$ yaklaşık $k \approx 13{,}815$ adım verir; ikinci dereceden tam $(1 - 10^{-3})^{2k}$ büzülmesi bunu yarıya indirerek $\approx 6{,}908$ adıma düşürür (ve optimal $\eta^\star = 2/(\mu+L)$ bunu bir kez daha yarıya indirerek $3{,}454$ adıma çeker).

<!--en:cb6f66c4-->
::: {.slide title="Özet: Dışbükeylik ve Optimizasyon Garantileri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:66c27d60-->
| Fonksiyon sınıfı | Tanımlayıcı matematiksel koşul | Minimize edici özellikleri | GD hızı ($\eta = 1/L$) | Temel örnekler |

<!--en:ce0bffd7-->
| **Dışbükey ($L$-düzgün)** | $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$ ($\nabla^2 f \succeq \mathbf{0}$) | Yerel = küresel; minimize edici kümesi dışbükeydir | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | En küçük kareler, lojistik ve softmax çapraz entropisi |

<!--en:6c5c2cde-->
| **Katı dışbükey** | $\mathbf{x} \neq \mathbf{y}$ için katı kiriş/teğet eşitsizliği | En fazla bir küresel minimize edici | $f''(\mathbf{x}^\star) = 0$ ise doğrusal altı (örneğin $x^4 \sim 1/k^2$) | $x^4$, $e^x$, $D_{\mathrm{KL}}(p \,\|\, q)$ KL ıraksaması |

<!--en:36cf1f76-->
| **$\mu$-güçlü dışbükey** | $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I} \succ \mathbf{0}$ ($\kappa = L/\mu$) | Tek $\mathbf{x}^\star$ küresel minimize edicisi her zaman vardır | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | Herhangi bir dışbükey kayıp + $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ ridge ağırlık sönümü |

<!--en:9812987c-->
| **Düzgün olmayan dışbükey** | $\mathbf{g} \in \partial f(\mathbf{x})$ destek hiperdüzlemi | $\mathbf{x}^\star$ optimal $\iff \mathbf{0} \in \partial f(\mathbf{x}^\star)$ | Azalan alt gradyan adımlarıyla $O(1/\sqrt{k})$ | $\|\mathbf{w}\|_1$ biçiminde $\ell_1$ cezası, SVM menteşe kaybı |

<!--en:90b66439-->
| **Dışbükey olmayan PL** | $\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu(f(\mathbf{x}) - f^\star)$ | Her durağan nokta bir küresel minimumdur | $f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k(f_0 - f^\star)$ | $x^2 + 3\sin^2 x$; yerel olarak geniş aradeğerleyen ağlar |
