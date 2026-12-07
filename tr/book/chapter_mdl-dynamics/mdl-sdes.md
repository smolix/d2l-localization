<!--en:ff7f2011-->
# Stokastik Diferansiyel Denklemler

<!--en:7c0f24b1-->
Önceki bölümlerdeki her yörüngeyi kendi başlangıcı sabitlemişti ve bir akış nereden geldiğini asla unutmaz: iki farklı başlangıç her zaman iki farklı sona ulaşır. :numref:`chap_diffusion` kapsamındaki difüzyon modelleri ise unutan bir süreç üzerine kuruludur. Bunların *ileri süreci*, başlangıçtan hiçbir iz kalmayana dek durumuna azar azar yeni gürültü karıştırır ve süreci geriye doğru çalıştıran üretimin başlayacağı bilinen bir yeri olur. Böyle bir süreç de bir diferansiyel denklemi çözer, ancak bu olağan analizin başa çıkabileceği bir denklem değildir.

<!--en:b435d507-->
Elle takip edilebilecek kadar küçük bir durumla başlayalım. Tek bir sayı alın:
$x_0 = 2$. Her adımda bunun $99\%$ kadarını koruyun ve standart sapması
$\sqrt{0.02} \approx 0.14$ olan bağımsız bir Gauss çekilişi ekleyin:

<!--en:e2f2b0d5-->
$400$ adımdan sonra ortalama $2 \cdot 0.99^{400} \approx 0.036$ olur ve varyans, bir adımın sildiği $2\%$ oranının eklediği $0.02$ miktarını dengelediği $1$ değerine yaklaşır. Başka herhangi bir başlangıç da aynı yerde, yaklaşık $\mathcal{N}(0, 1)$ dağılımından bir çekilişte sonlanır. Yinelemenin bir özelliği tuhaf görünür. Eğer bu yineleme $h = 0.01$ zaman adımlı sürekli zamanlı bir süreci betimliyorsa, $0.99 = 1 - h$ sönümü $x$ değerini $h$ mertebesinde bir miktar değiştirirken gürültü $h$ değil $\sqrt{h}$ büyüklüğündedir. Bu seçim zorunludur. $h$ büyüklüğündeki gürültü $h \to 0$ iken yok olurken, $\sqrt{h}$ büyüklüğündeki gürültü varlığını sürdürür ve karesi sürüklenme ile aynı mertebe olan $h$ mertebesindedir. Olağan analiz küçük değişimlerin karelerini atar; dolayısıyla bu tek olgu yeni bir türev ve integral hesabı gerektirir.

<!--en:0538cde5-->
Bu tür bir gürültünün limiti, 1827 yılında polen tanelerinden çıkan parçacıkların su içindeki titreşimini izleyen botanikçi Robert Brown'ın adını taşıyan Brown hareketidir. Norbert Wiener bunu 1923 yılında matematiksel bir nesne haline getirmiş, Kiyoshi Itô ise 1940'larda :cite:`Ito.1944` bunun hesabını tek bir kural üzerine kurmuştur: kısa Brown artışlarının kareleri toplamı geçen zamana eşittir; bu yüzden zincir kuralı ikinci türevli bir terim kazanır.

<!--en:61777fbc-->
Brown hareketini yazı-tura atışlarından, Itô hesabını ise bu kuraldan inşa edeceğiz. Ardından yinelemenin arkasındaki süreci, yani :numref:`sec_diffusion-gaussian-paths` içindeki ileri süreci çözeceğiz. Başlangıç verildiğinde her andaki dağılımı bir Gauss dağılımıdır; böylece bir difüzyon modeli verisine tek bir çekilişle istediği düzeyde gürültü ekleyebilir. Simülasyon ve hatasının ölçümü ikinci bir okumayı bekleyebilir. İnanması zor olan tek şey kareler kuralıdır ve ispatı altı satır sürer.

<!--en:30ccf6fd-->
## Brown Hareketi

<!--en:f453f989-->
### Bir İleri Süreç Olarak Gürültü

<!--en:ee5b333a-->
Herhangi bir matematiksel araç kurmadan önce bir ileri sürecin ne yapması
gerektiğini kontrol edelim. $p_0 = p_{\textrm{data}}$ olarak dağılmış veriden
başlayarak, veri nasıl görünürse görünsün bilinen tek bir dağılımda sonlanmalıdır;

<!--en:153024a1-->
böylece üretim her zaman nereden başlayacağını bilir. Hiçbir sabit akış bunu
aynı anda iki veri kümesi için yapamaz. Bir akış tersinir bir $\Phi$
gönderimidir (:numref:`sec_mdl-odes-solvers`); dolayısıyla iki $p$ ve $q$
dağılımını aynı dağılıma taşısaydı, $\Phi^{-1}$ uygulamak $p = q$ olduğunu
gösterirdi.

<!--en:373a4ef7-->
Olabilecek en basit iki "veri kümesi", yani $x_0 = 2$ ve $x_0 = -2$
noktalarındaki nokta kütleleri üzerinde üç süreç deneyelim.

<!--en:173cba01-->
- **Yalnızca sürüklenme**, $\dot{x} = -x$. $x(t) = x_0 e^{-t}$ çözümü iki
  başlangıcı $t = 3$ anında $\pm 2e^{-3} = \pm 0.0996$ noktalarına getirir.
  Bunlar bir Gauss dağılımı olmayan $0$ noktasına yaklaşır ve her sonlu zamanda
  hâlâ iki ayrı noktadır.

<!--en:3321b299-->
- **Yalnızca gürültü**, $dX = \sqrt{2}\, dW$; bu, varyansı zamanda doğrusal
  büyüyen bir $W$ gürültüsü için $X_t = x_0 + \sqrt{2}\, W_t$ anlamına gelir
  (bir sonraki alt bölüm bunu inşa eder). $X_t$ değişkeninin dağılımı, yani
  *yasası*, $\mathcal{N}(x_0, 2t)$ biçimindedir: her bulut merkezini $\pm 2$
  noktasında korurken $\sqrt{2t}$ standart sapması sınırsızca büyür ($t = 3$
  anında $2.45$). Başlangıç yalnızca bu büyüyen genişliğe kıyasla unutulur ve
  bir limit yasası yoktur.

<!--en:83bfd0b9-->
- **İkisi birlikte**, $dX = -X\,dt + \sqrt{2}\, dW$. Her iki başlangıçtan da
  $t = 3$ anındaki yasa, :numref:`sec_mdl-ornstein-uhlenbeck` içinde
  ispatlandığı üzere $\mathcal{N}(\pm 0.0996,\, 0.9975)$ dağılımıdır. Bu iki
  yasa hem birbirinden hem de $\mathcal{N}(0, 1)$ dağılımından neredeyse ayırt
  edilemez.

<!--en:35ba17f3-->
![$x_0=\pm2$ başlangıçlarından bir başarısız süreç, bir kullanılabilir süreç ve kullandığımız süreç. Yalnızca sürüklenme her başlangıcı $0$ noktasına gönderir. Yalnızca gürültü her başlangıcı, iki standart sapmalık $x_0\pm2\sqrt{2t}$ zarfı (kesikli çizgi) sınırsızca büyüyen bir bulutun merkezi olarak tutar. İkisi birlikte her başlangıcı sağda yan yatırılmış olarak çizilen aynı $\mathcal N(0,1)$ limit yasasına taşır. Yeşil çizgiler ortalamalardır.](../img/mdl-dyn-sde-paths.svg)

<!--en:cf1ad5c4-->
:numref:`fig_mdl-dyn-sde-paths` bu üçünü çizer. Yalnızca birincisi tamamen
başarısız olur. İkincisi kullanılabilir niteliktedir ve kullanımdadır. $2t$
varyansı verinin varyansından çok daha büyük hale geldiğinde başlangıç neredeyse
önemini yitirir. Bu tür süreçlere *varyansı patlatan* süreçler denir, çünkü bir
limit yasası olmaksızın son varyanslarını çok büyük yapmak zorundadırlar.
Üçüncüsü ise bu bölümün süregelen örneğidir ve girişteki yineleme onu simüle
eder. Sürüklenmesi her başlangıcı sıfıra doğru çekerken gürültü sürüklenmenin
sildiği varyansı yeniden doldurur ve ikisi $1$ varyansında dengelenir.

<!--en:45d6d527-->
Genel olarak bu tür bir ileri süreç, deterministik bir vektör alanı artı bir
gürültü terimidir. $\mathbb{R}^d$ içindeki veri için şunu yazarız:

<!--en:0af15bdd-->
Bu ifade şöyle okunur: kısa bir $dt$ süresi boyunca durum, $\mathbf{f}$ hızı çarpı $dt$ kadar hareket eder ve büyüklüğünü $g$ gürültü genliğinin belirlediği rastgele bir itki alır. Sürüklenme ortalamayı yönlendirir, difüzyon ise varyans enjekte eder. Şimdilik $d\mathbf{W}$ itkisi yalnızca bir semboldür. Ona tek bir koordinatta anlam kazandıracağız ve $\mathbb{R}^d$ uzayına ancak Itô hesabının sonunda döneceğiz.

<!--en:e0cc7d24-->
### Rastgele Yürüyüşlerden Wiener Sürecine

<!--en:5c4b8f66-->
Var olan en basit rastgele sürecin, yani yazı-tura atışlarıyla sürülen bir
yürüyüşün limitini alarak sembolün arkasına bir nesne koyuyoruz. Bu limit,
yinelememizdeki karekökü açıklar.

<!--en:2ea9e82e-->
Bir $\Delta t$ adım süresi sabitleyin ve bir yürüyüşçünün her işareti adil bir
madeni parayla seçilen $\pm\sqrt{\Delta t}$ büyüklüğünde bağımsız adımlar
atmasına izin verin. $k$ adımdan sonra, $t = k\,\Delta t$ anında konum, her biri
$\Delta t$ varyanslı ve sıfır ortalamalı $k$ bağımsız adımın toplamıdır.
Bağımsız terimlerin varyansları toplanır (:numref:`subsec_mdl-covariance`);
dolayısıyla

<!--en:eaac1a0f-->
adım büyüklüğü ne olursa olsun bu böyledir. Örneğin $\Delta t = 0.01$ ile
$\pm 0.1$ büyüklüğündeki $100$ adım, $1$ anında $100 \cdot 0.01 = 1$ varyansı
verir. Aynı saat üzerinde $\pm 0.01$ adımları $0.01$ varyansı, $\pm 1$ adımları
ise $100$ varyansı verirdi. Genel olarak $c\,\Delta t^{a}$ büyüklüğündeki
adımlar $t$ anında $c^2\, t\, \Delta t^{2a - 1}$ varyansı verir; bu da
$a > \tfrac12$ için $0$ değerine, $a < \tfrac12$ için ise $\infty$ değerine
yakınsar. Limitte sonlu ve sıfırdan farklı bir varyans bırakan tek seçim
kareköktür; aşağıdaki her sayısal şemanın gürültü teriminde karekökün geri
dönmesinin nedeni budur.

<!--en:e45351f9-->
$\Delta t \to 0$ iken $t$ anından önceki adım sayısı sınırsızca büyür ve
merkezi limit teoremi (:numref:`subsec_mdl-gaussian-clt`) konumu Gauss yapar:
toplam varyansı $t$ olan çok sayıda bağımsız ve sıfır ortalamalı terimin toplamı
yaklaşık olarak $\mathcal{N}(0, t)$ dağılımlıdır.

<!--en:59b3439d-->
Limit sürecine **Brown hareketi** veya **Wiener süreci** :cite:`Wiener.1923`
denir. Dört özellikle tanımlanır:

<!--en:7ed5f095-->
2. **bağımsız artışlar**: $s < t$ için $W_t - W_s$ artışı, $s$ anına kadarki tüm
   yoldan bağımsızdır;

<!--en:8608fa13-->
3. **Gauss artışlar**: $W_t - W_s \sim \mathcal{N}(0,\, t - s)$;

<!--en:3570656f-->
4. sürekli örnek yollar.

<!--en:fadae081-->
Bu özelliklere sahip bir sürecin var olduğu Wiener teoremidir ve yeniden
ölçeklenmiş yürüyüşlerin ona yakınsadığı Donsker teoremidir; her ikisini de
verili kabul ediyoruz. Süreç sonsuza dek $\sqrt{t}$ standart sapmasıyla yayılır
(:numref:`fig_mdl-dyn-brownian-paths`) ve artışları şu biçimdedir:

<!--en:c5870210-->
yani $\sqrt{\Delta t}$ ile ölçeklenmiş bir standart normal çekiliştir.

<!--en:258ca581-->
![$\Delta t=0.1$, $0.01$ ve $0.001$ ağları üzerinde görüntülenen, $\pm\sqrt{0.001}$ büyüklüğünde $1000$ adımlı tek bir yazı-tura yürüyüşü (soluk gri çizgi: tam yol). Her görünüm kendi başına $\Delta t$ adım varyanslı bir rastgele yürüyüştür; ağı inceltmek büyük ölçekli yolu değiştirmeden ayrıntıları doldurur. Her sabit zamanda yayılım $\pm\sqrt t$ ve $\pm2\sqrt t$ zarflarını izler.](../img/mdl-dyn-brownian-paths.svg)

<!--en:3aab2198-->
Bağımsız artışlar, $W$ sürecinin iki zamandaki değerlerinin birbirine nasıl bağlı olduğunu da belirler. $s \le t$ için $W_t = W_s + (W_t - W_s)$ yazın. Artış $W_s$ değerinden bağımsızdır ve ortalaması sıfırdır; dolayısıyla $\textrm{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = s = \min(s, t)$ olur: yürüyüş $s$ anındaki konumunu ileri taşır ve onunla ilintisiz gürültü ekler. Bu formül, tek satırlık ispatının düşündürdüğünden çok daha değerlidir. Ortak Gauss dağılımlı değerleri ortalamaları ve kovaryansları belirler; bu nedenle herhangi bir sonlu zamanlar kümesinde ortak Gauss değerlere, sıfır ortalamaya, $\min(s, t)$ kovaryansına ve sürekli yollara sahip bir süreç bir Brown hareketidir.

<!--en:8a51c6d8-->
Aynı artışlar yolu pürüzlü kılar. Brown yolları süreklidir ancak hiçbir yerde
türevlenemez; bu Paley, Wiener ve Zygmund'un bir teoremidir
:cite:`Paley.Wiener.Zygmund.1933`. :eqref:`eq_mdl-sde-increment` artış
ölçeklemesi bunun sezgisel nedenini verir:

<!--en:86b22cbf-->
dolayısıyla adım küçüldükçe bir fark bölümü sınırsızca büyür. Bu bir ispat
değildir ("hiçbir yerde" ifadesi tüm zamanları aynı anda ilgilendirirken bu
argüman her sabit zamandaki türevi dışlar), ancak engeli açıkça gösterir.

<!--en:f7a154dd-->
Zamanı bir $c$ çarpanıyla ve uzayı $\sqrt{c}$ ile yeniden ölçeklemek yine bir
Brown hareketi verir
(Alıştırma :exref:`ex_mdl-sdes-brownian-scaling-exit-times`); bu yüzden bir yola
yakınlaşmak, türevlenebilir bir eğrinin teğetine düzleşeceği yerde her ölçekte
aynı pürüzlülüğü gösterir. Dolayısıyla $dW/dt$ mevcut değildir ve $dW$ ifadesine
integraller içinde bir anlam verilmesi gerekir. Itô hesabı bu anlamı sağlar.

<!--en:b5bcac24-->
### Brown Yollarının Simülasyonu

<!--en:34c5c28c-->
:eqref:`eq_mdl-sde-increment` artış formu aynı zamanda bir simülasyon tarifidir:
$\sqrt{\Delta t}\,\xi$ adımlarının birikimli toplamlarını alın. $[0, 1]$
üzerinde $500$ adımda $20{,}000$ yol üretiyor ve onlara bir soru yöneltiyoruz.
Herhangi bir tek zamanda $W_t \sim \mathcal{N}(0, t)$ olduğundan, yolların
$95.4\%$ kadarı :numref:`fig_mdl-dyn-brownian-paths` üzerindeki dış zarf olan
$\pm 2\sqrt{t}$ içinde yer alır. Hangi oran tüm zamanlarda zarfın içinde kalır?
Hücreyi çalıştırmadan önce tahmin etmeye değer.

<!--en:0b61dce5-->
Tek bir $t = 1$ anında oran olması gerektiği gibi yaklaşık $95\%$ düzeyindedir.
Ancak eşit aralıklı $50$ zamanın her birinde içeride kalanlar on yoldan yalnızca
yaklaşık yedisidir ve $500$ zamanın tamamında içeride kalanlar yarının yalnızca
biraz üzerindedir. Her bir tek zamanda geçerli olan bir kuşak bütün bir yol için
geçerli olmaz: her bakış, yolu dışarıda bulmak için yeni bir fırsattır. Her an
izlendiğinde hiçbir yol içeride kalmaz; çünkü $t = 0$ yakınında bir Brown yolu
$\pm 2\sqrt{t}$ sınırını tekrar tekrar keser (ispatlamadığımız tekrarlı
logaritma yasası). Tek bir zamandaki yasaya ilişkin bir ifade, tüm yollara
ilişkin bir ifadeden çok daha zayıftır ve bu ikisi bir simülasyonun zayıf ve
güçlü hatası olarak geri döner (:numref:`sec_mdl-sde-strong-weak`).

<!--en:c0dbd53c-->
## Itô Hesabı

<!--en:46e155d7-->
### Karesel Değişim

<!--en:b75cb6df-->
Olağan analiz Taylor açılımlarını birinci mertebede durdurur, çünkü küçük bir
değişimin karesi ihmal edilebilir düzeydedir. Brown hareketi için bu geçersizdir
ve bu alt bölümün sonucu bunun ne ölçüde bozulduğunu söyler. Bölümün geri kalanı
bu sonuca dayanır.

<!--en:67452993-->
$\Delta t_i = t_{i+1} - t_i$ artışlarına ve $h_{\max} = \max_i \Delta t_i$ ağ
boyutuna sahip bir $0 = t_0 < t_1 < \cdots < t_n = t$ parçalanışı alın ve bir
yolun bu parçalanış boyunca karesel artışlarını toplayın. $|x'| \le M$ koşulunu
sağlayan türevlenebilir bir $x$ yolu için ortalama değer teoremi
$|\Delta x_i| \le M\, \Delta t_i$ verir; dolayısıyla

<!--en:59fc8cc0-->
ağ küçüldükçe sıfıra gider: düzgün bir artışın karesi $\Delta t^2$
mertebesindedir. Bir Brown artışının karesi ise
$\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$ olduğundan $\Delta t$ mertebesindedir
ve ağ ne kadar ince olursa olsun bunlar toplanarak $t$ değerini verir
(:numref:`fig_mdl-dyn-qv-convergence`). Toplam rastgeledir, ancak dalgalanmaları
limitte yok olur.

<!--en:7cf34bb8-->
**Önerme (Brown hareketinin karesel değişimi).** *$h_{\max} \to 0$ ağ
limitinde,*

<!--en:c0743fc3-->
**İspat.** Her artış $\mathcal{N}(0, \Delta t_i)$ dağılımlıdır; dolayısıyla her
parçalanış için $\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$ ve
$\mathbb{E}[Q_n] = \sum_i \Delta t_i = t$ olur. Yayılım için, bir Gauss
değişkeninin dördüncü momenti $3\,\Delta t_i^2$ olduğundan
$\textrm{Var}\!\left((\Delta W_i)^2\right) = 3\Delta t_i^2 - \Delta t_i^2
= 2\Delta t_i^2$ bulunur; artışlar bağımsız olduğundan varyansları toplanır:

<!--en:1128b7ca-->
ve buradan ortalama kare anlamında yakınsama elde edilir. $\blacksquare$

<!--en:ba1cb219-->
Bu ifade ikinci bir bakışı hak eder: her bir artış rastgeledir, ancak limitte
karelerinin toplamı rastgele değildir. $[0, 1]$ aralığının $n$ alt aralıklı
tekdüze bir ızgarasında ispat, toplama $\sqrt{2/n}$ standart sapmasını verir;
bu değer $n = 16$ için $0.35$, $n = 2^{18}$ için ise $0.003$ düzeyindedir.

<!--en:e3320174-->
![$n = 16$, $256$ ve $4096$ aralıklı ağlar için tek bir Brown yolu boyunca karesel artışların birikimli toplamları (koyu tonlar daha ince ağları gösterir). Toplamlar $y = t$ doğrusuna yaklaşırken, düzgün $\sin 2\pi t$ yolu (gri eğri) için toplamlar $2\pi^2/n$ gibi küçülür.](../img/mdl-dyn-qv-convergence.svg)

<!--en:cf3592df-->
Bu önerme genellikle diferansiyellerin çarpımlarına yönelik çalışma kuralları
olan **Itô çarpım tablosu** olarak yazılır:

<!--en:bd648622-->
Birinci kural :eqref:`eq_mdl-sde-qv` ifadesinin kısa yazılışıdır ve toplamlar
hakkında bir önermedir. Tek bir karesel artış $\Delta t\,\xi^2$ biçimindedir ve
nadiren $\Delta t$ değerine yakındır: yaklaşık dört seferden birinde $\Delta t$
değerinin onda birinin altında, yaklaşık altı seferden birinde ise $\Delta t$
değerinin iki katının üzerindedir. İspatın gösterdiği gibi yalnızca çok sayıda
adım üzerinden alınan toplam kararlı hale gelir. (Yazı-tura yürüyüşünde her
karesel adım $\Delta t$ değerine eşittir ve kararlı hale gelmesi gereken hiçbir
şey yoktur.) Diğer iki kural, $\Delta t^{3/2}$ büyüklüğündeki $dW\,dt$ ile
$(dt)^2$ terimlerinin $\Delta t$ değerinden daha hızlı yok olduğunu ve limitte
hiçbir katkı yapmadığını kaydeder.

<!--en:30afdaba-->
İnce ağlarda dalgalanmalar o kadar küçüktür ki tek bir yol bile limiti gösterir.
$[0, 1]$ aralığının $2^{18}$ alt aralığı üzerinde bir yol örnekliyor, onu daha
kaba alt ızgaralarda görüntülüyor ve kareler toplamını öngörülen standart
sapmanın yanına yazdırıyoruz. Karşılaştırma amacıyla düzgün
$x(t) = \sin 2\pi t$ yolu için aynı toplamı, $1/n$ ağ boyutu ile
$\int_0^1 x'(t)^2\,dt = 2\pi^2$ çarpımı olan $2\pi^2/n$ değerinin yanına
yazdırıyoruz.

<!--en:9c6cf51c-->
Brown sütunu, ispatın öngördüğü $\sqrt{2/n}$ standart sapmasıyla $1$ etrafında
dağılır. $16$ aralıkta tipik olarak yaklaşık $0.5$ ile $1.6$ arasına düşer ve
$n = 2^{18}$ düzeyinde $1$ değerinin yaklaşık $0.01$ yakınına gelir. Düzgün
sütun $n = 16$ düzeyinde hâlâ $1.22$ değerindedir, ancak $2\pi^2/n$ gibi küçülür
ve $n = 256$ değerinden itibaren bu öngörüyle üç basamağa kadar uyuşur.

<!--en:ec6da67a-->
### Itô İntegrali

<!--en:9b573eeb-->
Pürüzlü yol bizi $dW$ üzerinden integralleri doğrudan tanımlamaya zorlar. En
basit olanıyla, yani $\int_0^t W\,dW$ ile başlıyor ve alışılmış Riemann toplamı
tanımının tek bir yanıt seçmediğini görüyoruz.

<!--en:b5a4fad2-->
Düzgün bir integratör için, integrandın her aralığın sol uç noktasında, sağ uç
noktasında veya orta noktasında değerlendirildiği Riemann toplamlarının tümü aynı
limite yakınsar. Burada ise yakınsamazlar. İntegrand olarak bizzat $W$
alındığında, sağ uç nokta toplamı sol uç nokta toplamını şu kadar aşar:

<!--en:f95d2e80-->
az önce ispatlanan önerme uyarınca. "Aynı" integralin iki ayrıklaştırması sonlu
ve deterministik bir miktar kadar uyuşmaz. $1000$ adımlı tek bir yola bakalım.

<!--en:432fa0c6-->
Sol toplam, çalıştırmadan çalıştırmaya değişen rastgele bir sayıdır. Sağ toplam,
yukarıdaki özdeşliğin söylediği gibi yazdırılan her basamakta onu karesel
artışların toplamı kadar aşar. Çalıştırmanın eklediği bilgi bu farkın
büyüklüğüdür. Fark genellikle $1$ değerinin yaklaşık $0.1$ yakınında yer alır
(standart sapması $\sqrt{2/1000} \approx 0.045$ düzeyindedir) ve daha ince bir
ağ bu farkı kapatmaz.

<!--en:6191f2fb-->
Her iki toplamın da limiti vardır ve elimizdekilerle bunları bulabiliriz. Toplamları teleskopik olarak sadeleşir; çünkü $\left(W_{t_{i+1}} + W_{t_i}\right)\Delta W_i = W_{t_{i+1}}^2 - W_{t_i}^2$ her parçalanışta toplanarak $W_t^2$ değerini verir, farkları ise $t$ değerine yakınsar. Dolayısıyla ortalama kare anlamında sol toplam $\tfrac12\left(W_t^2 - t\right)$ değerine, sağ toplam ise $\tfrac12\left(W_t^2 + t\right)$ değerine yakınsar. Olağan analiz iki limitten hiçbiri olmayıp ikisinin ortalaması olan $\tfrac12 W_t^2$ yanıtını verirdi. Bir değerlendirme noktası seçmemiz gerekir ve bu seçim yanıtı değiştirir. İki toplamdan hangisi integral olmalıdır?

<!--en:8000af2e-->
Itô'nun seçimi, integrandın gelecek artışı asla görmemesi için sol uç noktadır.
Adil bir oyun bunun nedenini açıklar. $\Delta W_i$ değerini $i$. adil bahsin
sonucu, $H_i$ değerini ise ona yatırılan miktar olarak düşünün. Bir oyuncunun
yatıracağı miktarı bahis sonuçlanmadan önce, $t_i$ anında bilinenlerden seçmesi
gerekir ve toplam kazanç $\sum_i H_i\,\Delta W_i$ olur. $\Delta W_i$ artışı
$H_i$ dahil $t_i$ anında bilinen her şeyden bağımsız olduğundan, her bahsin
beklenen kazancı
$\mathbb{E}[H_i\,\Delta W_i] = \mathbb{E}[H_i]\,\mathbb{E}[\Delta W_i] = 0$
olur; böylece hiçbir bahis stratejisinin pozitif beklenen kazancı olmaz. Sonuca
önceden göz atabilen bir bahis ortalama olarak para kazanırdı. Sağ uç nokta
toplamı böyle bir bahis oynar ve ortalaması gerçekten de sıfır değil $t$ olur.

<!--en:a3c0dd36-->
Tanım bu kuralı kayda geçirir. Bir integrandın her aralıktaki değeri o aralık üzerindeki artış çekilmeden önce belirleniyorsa o integrand *öngörülebilir* olarak adlandırılır. Bir **basit öngörülebilir süreç** $H$, $H_i$ değerini $t_i$ anına kadarki yolun belirlediği ve $\mathbb{E}[H_i^2] < \infty$ koşulunun sağlandığı, $s \in (t_i, t_{i+1}]$ için $H_s = H_i$ biçiminde her aralıkta sabit kalan bir süreçtir. Bunun **Itô integrali** kazançların toplamıdır:

<!--en:a7902a57-->
Adil oyun argümanı bu integralin ortalamasının sıfır olduğunu, yani
$\mathbb{E}\!\left[\int_0^t H\,dW\right] = 0$ olduğunu gösterir. Varyansı da
hesaplanabilir.

<!--en:f76364ea-->
**Önerme (Itô izometrisi).** *Basit öngörülebilir bir $H$ için,*

<!--en:a4fff5f4-->
**İspat.** :eqref:`eq_mdl-sde-ito-integral` içindeki toplamın karesini açın.
Dikkat gerektiren adım çapraz terimlerdir. $i < j$ koşulunu sağlayan bir çapraz
terim, $H_i\,\Delta W_i\,H_j$ çarpımı dahil $t_j$ anında bilinen her şeyden
bağımsız olan $\Delta W_j$ çarpanını içerir. Bu nedenle beklenti çarpanlarına
ayrılır:
$\mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\, \Delta W_j\right] =
\mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\right]\mathbb{E}[\Delta W_j] = 0$.
Köşegen bir terim de aynı biçimde
$\mathbb{E}\!\left[H_i^2\right]\mathbb{E}\!\left[(\Delta W_i)^2\right] =
\mathbb{E}\!\left[H_i^2\right]\Delta t_i$ olarak çarpanlarına ayrılır. Köşegenin
toplanması $\sum_i \mathbb{E}[H_i^2]\,\Delta t_i = \int_0^t \mathbb{E}[H_s^2]\,ds$
sonucunu verir. $\blacksquare$

<!--en:7d4392d9-->
İzometri aynı zamanda tanımı basamak süreçlerinin ötesine, bizzat $H = W$ gibi
integrandlara taşır. $H \mapsto \int H\,dW$ gönderiminin
$\|H\|^2 = \int_0^t \mathbb{E}[H_s^2]\,ds$ normunu koruduğunu söyler.
Dolayısıyla basit öngörülebilir süreçler bu normda $H$ sürecine yakınsarsa,
integralleri de ortalama kare anlamında yakınsar ve bu limit $\int_0^t H\,dW$
integralinin tanımı olarak alınır. Sıfır ortalama ve izometri bu limitte korunur
ve sonlu normlu her öngörülebilir $H$ için geçerli kalır; bu tür sürekli bir
integrandın sol uç nokta toplamları da kendi integraline yakınsar. Bu ifadeleri
ispatlamıyoruz; bkz. :citet:`Oksendal.2003`, Bölüm 3.

<!--en:9283919a-->
Başladığımız integralin artık bir değeri, yani sol uç nokta toplamlarının limiti
vardır:

<!--en:3cd55abe-->
Bu, olağan analizin yanıtından $t/2$ çıkarılmış halidir. $\mathbb{E}[W_t^2] = t$
olduğundan, $-t/2$ terimi ona adil bir oyunun sahip olması gereken sıfır
ortalamayı kazandırır. İzometri bunun üzerinde de doğrulanabilir. Bir gürültü
integralinin varyansını ikinci momentin olağan bir integraline, burada $t = 1$
anında $\int_0^1 \mathbb{E}[W_s^2]\,ds = \int_0^1 s\,ds = \tfrac12$ değerine
dönüştürür ve kapalı form da bununla uyuşur: $W_1^2$, varyansı $2$ olan bir
standart normal değişkenin karesidir; dolayısıyla
$\textrm{Var}\big(\tfrac12(W_1^2 - 1)\big) = \tfrac14 \cdot 2 = \tfrac12$ olur.

<!--en:a9432953-->
Diğer değerlendirme noktaları başka integraller tanımlar. Orta nokta seçimi veya
sol ve sağ toplamların ortalaması, *Stratonovich integralini*
:cite:`Stratonovich.1966` tanımlar. Yukarıdaki $\tfrac12 W_t^2$ ortalamasının
düşündürdüğü gibi bu integral olağan zincir kuralına uyar, ancak integrandı
gelecek artışın yarısını gördüğü için sıfır ortalamadan vazgeçer. Bu kitap iki
nedenden ötürü Itô uzlaşımını kullanır: sıfır ortalama beklentileri kolaylaştırır
ve katsayıları adımın başlangıcında değerlendiren en basit simülasyon adımı bir
Itô toplamıdır (Alıştırma :exref:`ex_mdl-sdes-ito-versus-stratonovich`).

<!--en:b9f07385-->
### Sürüklenme, Difüzyon ve Çözümler

<!--en:47ea1c17-->
İntegral elimizde olduğuna göre :eqref:`eq_mdl-sde-template` ileri süreç şablonu
bir anlam kazanır. Bir **stokastik diferansiyel denklem** şöyle yazılır:

<!--en:5fbc76c3-->
ve diferansiyel form şu integral denkleminin kısa yazılışıdır:

<!--en:7c7c35dc-->
yani bir olağan integral artı bir Itô integralidir. Katsayıların adımın başında
dondurulduğu kısa bir adım boyunca $\mathbb{E}[dX] = f\,dt$ ve
$\textrm{Var}(dX) = g^2\,dt$ olur. Dolayısıyla $f$ **sürüklenmesi** koşullu
ortalama hızdır ve $g$ **difüzyon** katsayısı içeriye varyans pompalanma hızı
olan $g^2$ değerini belirler. $g \equiv 0$ iken bu ifade
:numref:`sec_mdl-odes-solvers` içindeki ODE'dir; $f \equiv 0$ ve sabit bir $g$
ile ise :numref:`fig_mdl-dyn-sde-paths` üzerindeki yalnızca gürültülü
$X_t = X_0 + g\,W_t$ sürecidir.

<!--en:c1903223-->
Çözüm nedir? Bir ODE için tek bir eğridir. Burada ise her bir Brown yolu için bir eğridir. $f$ ve $g$, $x$ değişkeninde Lipschitz ise ve en fazla doğrusal büyüyorsa, yani $|f(x, t)| + |g(x, t)| \le C(1 + |x|)$ ise ve $X_0$, $\mathbb{E}[X_0^2] < \infty$ koşuluyla $W$ sürecinden bağımsızsa, başlangıç ve Brown yolu çözüm yolunu tek olarak belirler (:citet:`Oksendal.2003`, Teorem 5.2.1). İspat, integral sınırı yerine izometrinin kullanıldığı, :numref:`sec_mdl-ode-existence-uniqueness` içindeki Picard yinelemesinin stokastik bir sürümüdür. Bu nedenle tüm rastgelelik $W$ içinde yer alır. Denklemi aynı başlangıçtan taze gürültüyle birçok kez çalıştırmak, :numref:`fig_mdl-dyn-sde-paths` içindekilere benzer bir yollar bulutu verir ve üretici bir modelin önemsediği şey her andaki bu bulutun yasasıdır.

<!--en:2c0938be-->
Simülasyon yaptığımızda bir ayrım önem kazanacaktır. Gürültünün genliği
:eqref:`eq_mdl-sde-template` şablonunda ve aralarında süregelen örneğin de
bulunduğu bu bölümdeki her difüzyon modeli SDE'sinde olduğu gibi yalnızca zamana
bağlıysa, yani $g = g(t)$ ise gürültü **toplamsaldır**. Dalgalanmaları kendi
düzeyiyle orantılı olan bir hisse senedi fiyatında olduğu gibi genlik duruma
bağlıysa, yani $g = g(X, t)$ ise gürültü **çarpımsaldır**. Bu fark yüzeysel
görünür, ancak simüle edilen bir yolun gerçek yolu ne kadar doğru izleyeceğini
belirler (:numref:`sec_mdl-sde-strong-weak`).

<!--en:11c1a042-->
### Itô Lemması

<!--en:b9dfa6b4-->
Bir SDE ile hesap yapmak için zincir kuralına ihtiyacımız vardır: $X$ bir
SDE'yi çözüyorsa $\phi(X_t, t)$ fonksiyonu hangi denklemi çözer? Olağan zincir
kuralı $d(W^2) = 2W\,dW$ verirdi ve :eqref:`eq_mdl-sde-wdw` uyarınca
$\int_0^t 2W\,dW = W_t^2 - t$ olduğundan bunun yanlış olduğunu biliyoruz. Bir
şey eksiktir.

<!--en:ab8ee5bc-->
Bir yürüyüşün tek bir adımı, eksik terimin nereden geldiğini ve diğer
fonksiyonlar için ne olduğunu gösterir. $\phi(x) = x^2$ fonksiyonunu ve $x$
noktasından her işareti $\tfrac12$ olasılıklı $\pm\sqrt{\Delta t}$ büyüklüğünde
tek bir adımı ele alın. Adımdan sonra $\phi$ fonksiyonunun ortalaması şöyledir:

<!--en:3a685135-->
çünkü $\phi'' = 2$ olur. Artış, bir yazı-tura atışı için her seferinde
$\Delta t$ olan ve olağan zincir kuralının çöpe attığı adım karesinden
kaynaklanır.

<!--en:7e430f27-->
$x = 0.7$ ve $\Delta t = 0.25$ ile adım, $\phi$ değerinin $0.04$ veya $1.44$
olduğu $0.2$ veya $1.2$ noktasına düşer. $0.74$ ortalaması, $\phi(0.7) = 0.49$
değerinin $0.25 = \Delta t$ kadar üzerinde yer alır
(:numref:`fig_mdl-dyn-ito-jensen`). Dışbükey bir fonksiyon simetrik gürültüden
kazanç sağlar ve karesel bir Brown artışı $dt$ mertebesinde olduğundan birim
zaman başına kazanç olan $\tfrac12\phi''$ limitte yok olmaz.

<!--en:f140fa45-->
![Jensen farkı olarak Itô düzeltmesi. $x$ noktasından atılan $\pm\sqrt{\Delta t}$ büyüklüğündeki bir adım, dışbükey bir $\phi$ fonksiyonunu $\phi(x)$ değerinin $\tfrac12\phi''(x)\,\Delta t$ kadar üzerinde yer alan bir ortalamaya taşır; burada $\phi=x^2$, $x=0.7$, $\Delta t=0.25$ ve fark $0.25$ değerindedir.](../img/mdl-dyn-ito-jensen.svg)

<!--en:0330b8ed-->
Genel formül aynı hesaptan gelir. $X$ süreci $dX = f\,dt + g\,dW$ denklemini
çözsün ve $\phi(x, t)$ düzgün olsun. Birinci mertebe artık yeterli olmadığı
için ikinci mertebeye kadar açılan küçük bir $\phi$ değişimi şöyledir:

<!--en:02647c3f-->
$dX = f\,dt + g\,dW$ ifadesini yerine koyun ve $(dX)^2$ çarpımını
:eqref:`eq_mdl-sde-ito-table` çarpım kurallarıyla açın:

<!--en:e44c5aa2-->
Sürüklenme ve çapraz terimler yok olur, gürültü terimi ise birinci mertebede
varlığını sürdürür. Terimleri toplamak stokastik hesabın zincir kuralını
verir. Sunduğumuz çıkarım sezgisel bir türetim olduğundan sonucu ispatsız bir
teorem olarak ifade ediyoruz.

<!--en:7e9636b5-->
**Teorem (Itô lemması).** *$X$, önceki alt bölümün koşulları altında
$dX = f\,dt + g\,dW$ denklemini çözsün ve $\phi \in C^{1,2}$, yani zamanda bir
kez, durumda ise iki kez sürekli türevlenebilir olsun. O halde
$Y_t = \phi(X_t, t)$ şu bağıntıyı sağlar:*

<!--en:d515740c-->
Bu, konunun temel çalışma formülüdür: olağan zincir kuralı artı ikinci türevin
yarısı çarpı varyansın geliş hızı. Yeni $\tfrac12 g^2 \phi_{xx}\,dt$ terimine
**Itô düzeltmesi** denir. İspatın, Taylor açılımının kalan terimlerini ortalama
kare anlamında kontrol etmesi gerekir (:citet:`Oksendal.2003`, Bölüm 4) ve durum
değişkeninde her iki türeve de ihtiyaç duyar: lemma, $\phi(x) = |x|$ gibi köşeli
bir fonksiyona ifade edildiği haliyle uygulanamaz.

<!--en:9f2202fa-->
**Örnek 1: $W^2$.** $X = W$ (dolayısıyla $f = 0$, $g = 1$) ve $\phi(x) = x^2$ alın. Lemma, olağan zincir kuralının düşürdüğü $dt$ terimiyle birlikte $d(W^2) = 2W\,dW + dt$ verir. Entegre edilmiş biçimde bu eşitlik yeniden :eqref:`eq_mdl-sde-wdw` bağıntısı olan $W_t^2 = \int_0^t 2W_s\,dW_s + t$ ifadesidir. Lemmanın tek bir satırı teleskopik toplamların yerini almıştır.

<!--en:4a7dcef9-->
Düzeltmenin birikimi adım adım izlenebilir. Herhangi bir ızgarada $W_t^2$ ile
$\int_0^t 2W\,dW$ için sol uç nokta toplamı arasındaki fark teleskopik olarak
sadeleşir:
$W_t^2 - \sum_{t_i < t} 2W_{t_i}\Delta W_i = \sum_{t_i < t} (\Delta W_i)^2$;
dolayısıyla bu fark birikimli karesel değişimdir ve $t$ doğrusunu izlemelidir.
Sol ve sağ toplamların yolunu yeniden kullanıyoruz.

<!--en:65e79715-->
Naif olarak etiketlenen eğri, olağan zincir kuralının $W_t^2$ sanacağı
$\int_0^t 2W\,dW$ Itô integralidir. $W_t^2$ eğrisinin altına sarkar ve $t$
eklemek onu tekrar üst üste getirir. Tüm yol boyunca fark genellikle $t$
değerinin yaklaşık $0.1$ yakınında kalır; çünkü :eqref:`eq_mdl-sde-qv`
ispatına göre bu ızgarada $t$ anındaki standart sapması
$\sqrt{2t\,\Delta t} \le 0.045$ düzeyindedir. $t = 1$ anında fark, önceki
hücrenin yazdırdığı karesel artışlar toplamıdır.

<!--en:af10d78e-->
**Örnek 2: geometrik Brown hareketi.** $X_0 > 0$ koşuluyla
$dX = \mu X\,dt + \nu X\,dW$ SDE'si, büyüklüğüyle orantılı gürültü altında $\mu$
ortalama hızıyla büyüyen bir niceliği modeller. Bu, Black ve Scholes'un opsiyon
fiyatlama formülünün dayandığı :cite:`Black.Scholes.1973`, Samuelson'ın hisse
senedi fiyatı modelidir :cite:`Samuelson.1965`. Gürültüsü çarpımsaldır. Lemmayı
$\phi' = 1/x$, $\phi'' = -1/x^2$ ve $g^2 = \nu^2 x^2$ olmak üzere
$\phi(x) = \log x$ fonksiyonuna uygulayın. Logaritma yalnızca $x > 0$ için
düzgün olduğundan şimdilik $X$ sürecinin pozitif kaldığını varsayın:

<!--en:91a7fa37-->
Elde ettiğimiz formül pozitiftir ve ona $W_t$ ile $t$ değişkenlerinin bir
fonksiyonu olarak uygulanan lemma denklemi çözdüğünü doğrulayarak varsayımı
ortadan kaldırır. $-\tfrac12\nu^2$ terimi, $\phi'' < 0$ durumundaki
düzeltmedir: içbükey bir fonksiyon simetrik gürültüden kayıp yaşar. Bu nedenle
gürültü, tipik büyüme hızı olan $\mu - \tfrac12\nu^2$ değerini $\mu$ ortalama
büyüme hızının altına düşürür ve
Alıştırma :exref:`ex_mdl-sdes-geometric-brownian-motion-correction`, $X_t$
değişkeninin ortalaması ile medyanının birbirinden ne kadar uzaklaştığını
gösterir. Simülasyon hatalarını bu tam çözüme karşı ölçeceğiz.

<!--en:02564ffd-->
Çok boyutta da örüntü aynıdır ve sonucu verili kabul ediyoruz
:cite:`Oksendal.2003`. $\mathbf{X} \in \mathbb{R}^d$, bir $\mathbf{G}$ matrisi
ve koordinatları bağımsız skaler Brown hareketleri olan bir $\mathbf{W}$ Brown
hareketi için $d\mathbf{X} = \mathbf{f}\,dt + \mathbf{G}\,d\mathbf{W}$
denkleminde çarpım tablosu $dW_i\, dW_j = \delta_{ij}\,dt$ biçimindedir ve iki
kez sürekli türevlenebilir bir $\phi$ şu bağıntıyı sağlar:

<!--en:c8cc6353-->
Düzeltme, her ikinci türevi gürültünün $\mathbf{G}\mathbf{G}^\top$ kovaryans
hızıyla ağırlıklandırır. Bu bölümdeki difüzyon modeli SDE'leri her koordinata
aynı biçimde davranır ($\mathbf{G} = g(t)\,\mathbf{I}$) ve bunlar için düzeltme
$\phi$ fonksiyonunun Laplasyeninin bir katı olan
$\tfrac12 g(t)^2 \sum_i \partial^2\phi/\partial x_i^2\; dt$ biçimine indirgenir.
Bir sonraki bölüm lemmaya bu biçimde ihtiyaç duyacaktır.

<!--en:11c515af-->
## Ornstein-Uhlenbeck Süreci

<!--en:af719b6c-->
Süregelen örneğimiz artık adına ve çözümüne kavuşuyor. Ornstein-Uhlenbeck (OU)
süreci :cite:`Uhlenbeck.Ornstein.1930`,

<!--en:780b2058-->
:numref:`sec_mdl-linear-odes-stability` içindeki $\dot{x} = -\theta x$ sönüm ODE'sine sabit $g$ genlikli gürültü eklenmiş halidir. Yazarları bunu, moleküllerin ittiği ve sürtünmenin yavaşlattığı bir parçacığın hızı için yazmıştır. Sürüklenme sapmaları $\theta$ hızıyla sıfıra doğru geri çekerken gürültü sürekli yenilerini üretir (:numref:`fig_mdl-dyn-ou-mean-reversion`). Girişteki yineleme, sürüklenmenin her adım boyunca dondurulmasıyla $h = 0.01$ adımlı bir ızgara üzerinde ilerletilen, $\theta = 1$ ve $g = \sqrt{2}$ seçilmiş bu süreçtir: bir adım $1 - \theta h = 0.99$ ile çarpar ve standart sapması $g\sqrt{h} = \sqrt{0.02}$ olan gürültü ekler.

<!--en:d507611c-->
![Ortalamaya dönüş. $-\theta x$ sürüklenmesi (oklarla gösterilen) her yolu $\theta=1$ hızıyla $0$ noktasına doğru çekerken $g=\sqrt2$ genlikli gürültü onu hareket halinde tutar; üç başlangıçtan çıkan yollar $1/\theta$ süresinin birkaç katı içinde başlangıçlarını unutur ve ardından limit yasasının iki standart sapmalık kuşağı olan $\pm2\sqrt{g^2/2\theta}=\pm2$ (durağan olarak etiketli) içinde dalgalanır. Sağda: yoğunluğu.](../img/mdl-dyn-ou-mean-reversion.svg)

<!--en:84154bbb-->
### Geçiş Çekirdeği

<!--en:78af57e3-->
OU süreci, yasası her zamanda kapalı formda bilinen az sayıdaki SDE'den biridir
ve difüzyon modellerinin onun üzerine kurulmasının nedeni budur. $X_0 = x_0$
başlangıcı verildiğinde $X_t$ değişkeninin başlangıcın bir fonksiyonu olarak
okunan yasasına *geçiş çekirdeği* denir (evrişim çekirdekleriyle bir ilgisi
yoktur). OU süreci için bu çekirdek Gauss dağılımlıdır. Bu bölümün tüm sonuçları
arasında kitabın geri kalanının en çok kullandığı sonuç budur.

<!--en:64c36531-->
**Önerme (OU geçiş çekirdeği).** *:eqref:`eq_mdl-sde-ou` OU süreci için,*

<!--en:93858840-->
**İspat.** $e^{\theta t}$ integrasyon çarpanı,
:numref:`subsec_mdl-ode-driven-linear` içinde girdili sönüm denklemini
(sabitlerin değişimi formülüyle) çözmüştü ve girdi gürültü olduğunda da işe
yarar. :eqref:`eq_mdl-sde-ito-lemma` Itô lemmasını $\phi(x, t) = e^{\theta t} x$
fonksiyonuna uygulayın; bunun için $\phi_t = \theta e^{\theta t} x$,
$\phi_x = e^{\theta t}$ ve $\phi_{xx} = 0$ olduğundan düzeltme terimi yoktur:

<!--en:3eb10e7a-->
Sürüklenme sadeleşir; $0$ ile $t$ arasında integral alıp $e^{-\theta t}$ ile
çarpmak şunu verir:

<!--en:b8331baa-->
Kalan integral deterministik bir integranda sahiptir; dolayısıyla bağımsız Gauss
artışlarının ağırlıklı toplamlarının bir limitidir ve ortalaması sıfır olan bir
Gauss değişkenidir (Gauss değişkenlerinin ortalama kare limitlerinin de Gauss
olduğunu kabul ediyoruz). :eqref:`eq_mdl-sde-ito-isometry` Itô izometrisi bunun
varyansını verir:

<!--en:e089bc74-->
:eqref:`eq_mdl-sde-ou-solution` çözümü zayıflayan bir bellek olarak okunur.
Başlangıç $\theta$ hızıyla sönümlenir ve $s$ anından gelen bir gürültü itkisi
$e^{-\theta(t-s)}$ ağırlığıyla varlığını sürdürür: yakın zamanlı gürültü etkili
olur, eski gürültü unutulur. Yinelemede $k$ adım önceki bir itki
$0.99^k \approx e^{-0.01k}$ ağırlığıyla kalır. Sonraki her bölüm ve ana
metindeki :numref:`sec_diffusion-gaussian-paths`, çekirdeği ortalama çarpanı ve
standart sapma olmak üzere iki katsayıyla yazar:

<!--en:c67668ee-->
Veri yalnızca $\alpha_t x_0$ ortalaması üzerinden, gürültü ise yalnızca
$\sigma_t^2$ varyansı üzerinden devreye girer. $x_0 = 2$ noktasından başlatılan
süregelen örnek ($\theta = 1$, $g = \sqrt{2}$, $\sigma_t^2 = 1 - e^{-2t}$) için
çekirdek $t = 0.5$ anında $\mathcal{N}(1.213,\, 0.795^2)$, $t = 1$ anında
$\mathcal{N}(0.736,\, 0.930^2)$ ve $t = 4$ anında
$\mathcal{N}(0.037,\, 1.000^2)$ biçimindedir. Çekirdek her zamanda ve her
başlangıç için Gauss olduğundan, başlangıcı verildiğinde gürültülü durum
hakkındaki her şey, log-yoğunluğunun gradyanı olan
$-(x-\alpha_t x_0)/\sigma_t^2$ dahil kapalı formda bilinir. Üretimin bu gradyana
dayandığı ortaya çıkacaktır.

<!--en:923c6380-->
Yineleme sürecin yalnızca bir ayrıklaştırmasıdır; bu yüzden bulutunun çekirdeği
yakından izlemesi gerekir ama tam olarak izlemesi şart değildir. Bunu $x_0 = 2$
değerinin $10{,}000$ kopyası üzerinde düz bir döngü olarak çalıştırıyor, bulutu
beş zaman noktasında kaydediyor ve ortalaması ile standart sapmasını, bulutun
$2\alpha_t \pm 2\sigma_t$ içinde kalan oranıyla birlikte $2\alpha_t$ ve
$\sigma_t$ değerlerinin yanına yazdırıyoruz.

<!--en:dc3d66c6-->
Ortalamalar ve standart sapmalar çekirdekle iki veya üç standart hata dahilinde
uyuşur ($10{,}000$ örnekten ortalama için yaklaşık $0.01$ ve standart sapma için
$0.007$). Her Gauss dağılımında olduğu gibi her zamanda bulutun yaklaşık $95\%$
kadarı kuşağın içinde yer alır. Tek bir $2$ noktası olarak başlayan bulut hızla
genişler ve ardından genişlemeyi durdurur. Bu örneklem büyüklüğünde
ayrıklaştırma fark edilemez.

<!--en:59f58997-->
### Durağan Dağılım

<!--en:ca240089-->
Bir ileri süreç başlangıcını unutmalıdır ve :eqref:`eq_mdl-sde-ou-kernel`
çekirdeği OU sürecinin bunu yaptığını gösterir. $t \to \infty$ iken
$x_0 e^{-\theta t}$ ortalaması sıfıra sönümlenir ve varyans $g^2/(2\theta)$
değerine yaklaşır; dolayısıyla

<!--en:e218d924-->
Bu, :numref:`sec_mdl-why-randomness` kapsamında aranan ve tüm veriler için aynı
olan uç noktadır. Limit bir uç noktadan daha fazlasıdır. Onun içinde başlatılan
bir süreç onun içinde kalır ve bu özelliğe sahip bir yasaya *durağan* yasa
denir. Bunu görmek için $X_0 \sim \mathcal{N}(0, g^2/2\theta)$ değişkeninin $W$
sürecinden bağımsız olduğunu varsayın. :eqref:`eq_mdl-sde-ou-solution` uyarınca
$X_t$, $X_0 e^{-\theta t}$ ile $\sigma_t^2$ varyanslı bağımsız bir Gauss
değişkeninin toplamıdır; dolayısıyla ortalaması sıfır olan bir Gauss
değişkenidir ve varyansı şöyledir:

<!--en:abf917f1-->
Başlangıcın sönümü, gürültünün eklediği kadar varyansı siler. Unutma ne kadar
sürer? Zaman ölçeği *gevşeme süresi* olan $1/\theta$ değeridir ve bunun birkaç
katından sonra $e^{-\theta t}$ ihmal edilebilir hale gelir. Süregelen örnekte
$g^2/2\theta = 1$ ve $1/\theta = 1$ olduğundan durağan yasa $\mathcal{N}(0, 1)$
olur ve $t = 4$ itibarıyla ortalama $2$ değerinden $0.037$ değerine düşmüştür.

<!--en:05714b79-->
Yinelemenin kendine ait bir durağan yasası vardır ve biraz farklıdır. Bir adım,
bir $v$ varyansını $(1 - \theta h)^2 v + g^2 h$ değerine götürür. $v = 1$
değerinden süregelen örneğin bir adımı, $1$ değerinden biraz büyük olan
$0.9801 + 0.02 = 1.0001$ değerini verir ve gönderimin sabit noktası şudur:

<!--en:c7caefea-->
Dolayısıyla yineleme, tam varyans olan $1$ değerinin yüzde yarım üzerinde kararlı
hale gelir. $10{,}000$ noktalık hiçbir bulut yüzde yarımı gösteremez, ancak
kağıt-kalem gösterebilir. Bu bir ayrıklaştırma hatasının ilk işaretidir ve
:numref:`sec_mdl-sde-strong-weak` bunun $h$ ile orantılı olarak küçüldüğünü
gösterir.

<!--en:5aebc59f-->
### Varyansı Koruyan Normalleştirme

<!--en:fbcfb4d3-->
$g^2/2\theta$ durağan varyansı serbest bir parametredir ve difüzyon modelleri
şunu seçerek onu $1$ değerine sabitler:

<!--en:2b5e9e1b-->
Süregelen örnek bu seçimi yapar. Bununla birlikte $\sigma_t^2 = 1 - \alpha_t^2$
olur; böylece tek bir katsayı çekirdeği betimler.

<!--en:d3cf7cdc-->
Şimdiye dek başlangıç tek bir $x_0$ sayısıydı. Şimdi bunun veriden alınan bir
$X_0$ çekilişi olduğunu varsayalım. Dağılım anlamında
:eqref:`eq_mdl-sde-ou-solution` çözümü bu durumda, $X_0$ değişkeninden bağımsız
bir standart Gauss $\epsilon$ ile
$X_t = \alpha_t X_0 + \sqrt{1 - \alpha_t^2}\,\epsilon$ biçimini alır. Çekirdeğin
veri üzerinden ortalaması olan bu $X_t$ değişkeninin yasasına $t$ anındaki
*marjinal* denir. Çoğu makale bunu başka bir harfle yazar. Bizim
$\alpha_t^2 = e^{-2\theta t}$ değerimiz için $\bar{\alpha}_t$ yazan,
:numref:`sec_diffusion-gaussian-paths` içindeki ayrık zamanlı difüzyon modeli
olan :citet:`ho2020denoising` gürültü giderici difüzyon olasılıksal modelini
(DDPM) izlerler. Ana metin de aynısını yapar, biz de öyle yapıyoruz:

<!--en:298e5a08-->
Marjinal, kareleri toplamı bire eşit ağırlıklarla veri ve taze gürültünün
ağırlıklı bir karışımıdır. Verinin sıfır ortalamaya ve birim varyansa sahip
olduğunu varsayın. İki bağımsız terimin varyanslarını almak şunu verir:

<!--en:5752e78a-->
**Varyansı koruyan** (VP) ifadesinin anlamı budur. Birim varyanslı veri için marjinal varyans yalnızca limitte değil, her zamanda $1$ değerine eşittir. Süreç, toplamı değiştirmeden varyansı veriden gürültüye taşır; $\bar{\alpha}_t$ kadarını hâlâ veri taşırken $1 - \bar{\alpha}_t$ kadarı çoktan gürültüyle değiştirilmiştir. Bu adlandırma yalnızca birim varyanslı veri için doğrudur. $s^2$ varyanslı veri için marjinal varyans $s^2$ değerinden $1$ değerine kayar (Alıştırma :exref:`ex_mdl-sdes-variance-preservation-exactly`); dolayısıyla verinin ölçeği önemlidir. :numref:`sec_diffusion-denoising` içinde olduğu gibi $[-1, 1]$ aralığına ölçeklenmiş görüntülerin varyansı birin altındayken, gizil difüzyon modelleri gizil temsillerini yaklaşık birim varyansa yeniden ölçekler :cite:`Rombach.Blattmann.Lorenz.ea.2022`.

<!--en:ee8a9630-->
Varyans korunur; dağılımın şekli ise korunmaz. Bir yazı-tura atışının sonucu
olarak her biri $\tfrac12$ olasılıkla $\pm 1$ değerini alan veriyi ele alın.
Dördüncü momenti standart bir Gauss dağılımındaki $3$ değerine karşılık $1$
düzeyindedir ve süreç boyunca $\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2$
olarak tırmanır; bu değer süregelen örnek için $t = 0.25$ anında $2.264$ ve
$t = 1$ anında $2.963$ olur (aynı alıştırma). Madeni para bir çan eğrisine
dönüşürken varyansı hiç kıpırdamaz.

<!--en:88cc19c8-->
Difüzyon modelleri genellikle hızın zamanla değişmesine izin verir. Skor tabanlı
difüzyonun **VP-SDE** modeli :cite:`song2021score`,

<!--en:f9c3b012-->
zamana bağlı $\theta(t) = \beta(t)/2$ hızına ve $g(t)^2 = \beta(t)$ gürültü
genliğine sahip bir OU sürecidir; süregelen örnek $\beta = 2$ sabit
çizelgesidir. Her anda $g^2 = 2\theta$ bağıntısını koruduğundan varyans tüm
çizelge boyunca $1$ değerinde kalır ve marjinali
$\bar{\alpha}_t = e^{-\int_0^t \beta(s)\,ds}$ ile
:eqref:`eq_mdl-sde-vp-marginal` ifadesidir
(Alıştırma :exref:`ex_mdl-sdes-exact-vp-discretization` geçişlerinin tam Gauss
olduğunu ispatlar). Bu, bir difüzyon modelinin tersine çevirmeyi öğrendiği ileri
süreç olan :numref:`sec_diffusion-gaussian-paths` içindeki varyansı koruyan
yoldur.

<!--en:3bce61f4-->
## Simülasyon

<!--en:46dcb863-->
### Euler-Maruyama Şeması

<!--en:6a836bb8-->
Çoğu SDE'nin kapalı formlu bir çözümü yoktur; bu yüzden onları simüle etmemiz
gerekir. Yinelememiz bunun nasıl yapılacağını zaten gösteriyor.
:eqref:`eq_mdl-sde-general` ifadesini bir $t_n = n\,\Delta t$ ızgarası üzerinde
simüle etmek için, ileri Euler yönteminin ODE'ler için yaptığı gibi
(:numref:`sec_mdl-euler-runge-kutta`) her adım boyunca katsayıları dondurur ve
büyüklüğünü :eqref:`eq_mdl-sde-increment` artış formunun belirlediği bir Gauss
itkisi ekleriz. **Euler-Maruyama** güncellemesi :cite:`Maruyama.1955` şöyledir:

<!--en:e1ff17da-->
burada $\hat{X}_n$, $X_{t_n}$ değerine yaklaşır ve $\hat X_0 = X_0$ alınır.
Başka herhangi bir üs limitte gürültüyü yok ettiği veya patlattığı için
(:numref:`sec_mdl-wiener-process`) itki $\sqrt{\Delta t}$ olarak ölçeklenir ve
$g = 0$ olduğunda şema ileri Euler yöntemine dönüşür.

<!--en:241ee22c-->
OU süreci için adım şu biçimi alır:

<!--en:c065d864-->
burada ikinci form, baştan beri çalıştırdığımız yineleme olan
$\Delta t = h = 0.01$ düzeyindeki süregelen örnektir.

<!--en:b8a9f24c-->
Bu süreç için daha iyisini yapabilirdik. $g^2 = 2\theta$ ile bir aralık
boyunca :eqref:`eq_mdl-sde-ou-kernel` çekirdeği
$\mathcal{N}(e^{-\theta\Delta t}x, 1 - e^{-2\theta\Delta t})$ biçimindedir ve
bundan örnekleme yapmak, $\beta_k = 1 - e^{-2\theta\Delta t}$ olmak üzere
DDPM'nin (:numref:`sec_diffusion-gaussian-paths`)
$x_k = \sqrt{1 - \beta_k}\, x_{k-1} + \sqrt{\beta_k}\,\epsilon_k$ ileri
adımıdır. Dolayısıyla DDPM adımı her adım büyüklüğünde tamdır, Euler-Maruyama
ise bunun birinci mertebeden yaklaşıklığıdır. $\theta = 1$ ve $\Delta t = 0.01$
değerlerinde tam adım, $0.99$ ve $0.02$ karşısında $e^{-0.01} = 0.99005$ ile
çarpar ve $\beta_k = 1 - e^{-0.02} = 0.0198$ varyanslı gürültü ekler. Bu iki
beta karıştırılmamalıdır. Adımdaki $\beta_k$, bir adımın gürültüyle değiştirdiği
varyans oranıdır. :eqref:`eq_mdl-sde-vp-sde` içindeki $\beta(t)$ hızı için
yaklaşık $\beta(t)\,\Delta t$ kadardır; burada $2 \cdot 0.01$ karşısında
$0.0198$ düzeyindedir. Tam adımlar doğrusal bir denklem gerektirir
(Alıştırma :exref:`ex_mdl-sdes-exact-vp-discretization`). Genel bir sürüklenmenin
kapalı formda geçiş yasası yoktur ve elimizdeki tek araç yaklaşık şemadır.

<!--en:c19c3a1c-->
Aşağıdaki yardımcı fonksiyon :eqref:`eq_mdl-sde-em` güncellemesini bütün bir
yollar yığını için gerçekleştirir. İki simülasyonun aynı gürültüyle
sürülebilmesi için $\Delta W$ artışlarını bir argüman olarak alır. Buna hemen
ihtiyacımız var: gürültü devreye girdiğinde bizzat "hata" kavramının bir tanıma
ihtiyacı vardır ve bu tanımdan iki tane bulunur.

<!--en:bb80f981-->
### Güçlü ve Zayıf Yakınsama

<!--en:9cd8bc55-->
Simüle edilen bir yol rastgeledir; gerçek yol da öyledir. İki hata tanımı neyi
karşılaştırdıkları bakımından ayrılır: kuşak deneyinin birbirinden ayırdığı iki
ifade türü olan yolları mı yoksa yasaları mı?

<!--en:64820ec8-->
Adım sayısı $N = T/\Delta t$ olsun; böylece $\hat{X}_N$, $X_T$ değerine
yaklaşır. Şemayı ve tam çözümü aynı Brown artışlarıyla sürün. **Güçlü hata**
$\mathbb{E}\,|\hat{X}_N - X_T|$, yol bazında izlemeyi ölçer: simüle edilen
yörünge, aynı gürültüyle sürülen gerçek yörüngeyi izliyor mu? Düzgün $\varphi$
test fonksiyonları için **zayıf hata**
$|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)|$ ise yalnızca $T$
anındaki yasanın doğru çıkıp çıkmadığını ölçer. Üretici bir model yalnızca son
zamandaki örnekleri kullandığı için zayıf doğruluğa ihtiyaç duyar. Güçlü
doğruluk ise tahmininin büyük kısmını ucuz kaba yollar üzerinde yapan ve bunu az
sayıda pahalı ince yolla düzelten çok düzeyli Monte Carlo yönteminde olduğu gibi
yollar farklı çözünürlükler arasında eşleştirildiğinde önem kazanır
(Alıştırma :exref:`ex_mdl-sdes-multilevel-monte-carlo`).
:numref:`fig_mdl-dyn-strong-weak` bu iki kavramı yan yana gösterir.

<!--en:5afb5655-->
![$[0,1]$ üzerinde $X_0=2$ başlangıcından süregelen örnekte Euler-Maruyama şemasının güçlü ve zayıf yakınsaması. Solda: aynı Brown artışlarıyla sürülen ince bir referansa ($4096$ adım, mavi eğri) karşı kaba bir yol ($16$ adım, turuncu eğri); alttaki şerit güçlü hatanın ölçtüğü büyüklük olan kaba ızgara zamanlarındaki farklarını büyütür. Sağda: iki adım büyüklüğündeki $20{,}000$ yolun son an histogramları hem birbiriyle hem de tam yasayla (siyah eğri) neredeyse örtüşür; ancak $16$ adımda varyans yaklaşık $4\%$ fazla büyüktür.](../img/mdl-dyn-strong-weak.svg)

<!--en:af6c929a-->
Bir şemanın güçlü hatası en fazla $C\,\Delta t^{p}$ ise şema $p$ güçlü
mertebesine sahiptir; zayıf mertebe $p$ de benzer biçimde tanımlanır.
Euler-Maruyama şemasının mertebeleri klasiktir.

<!--en:4e84df19-->
**Teorem (Euler-Maruyama mertebeleri; ispatsız ifade edilmiştir).** *$f$, $g$ ve $\varphi$, :citet:`Kloeden.Platen.1992` çalışmasında kesinleştirilen büyüme koşulları ve $X_0$ momentleriyle düzgün olsun.*

<!--en:29dc6d4b-->
1. *Euler-Maruyama $\tfrac12$ güçlü mertebesine sahiptir:
   $\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^{1/2}$.*

<!--en:96f1c7f2-->
2. *Gürültü toplamsalsa, yani $g = g(t)$ ise güçlü mertebe $1$ olur:
   $\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t$.*

<!--en:d6c24f09-->
3. *Zayıf mertebe hem toplamsal hem de çarpımsal gürültü için $1$ düzeyindedir:
   $|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t$.*

<!--en:ad330462-->
Tek adım hatalarının bir sayımı bu üsleri açıklar. Bu bir ispat değildir:
adımların hatalarını sanki her biri yapıldığı yerde kalıyormuş gibi toplar; oysa
ispatların sonraki dinamiğin erken bir hatayı nasıl ileri taşıdığını da kontrol
etmesi gerekir.

<!--en:a5f62fe5-->
Euler-Maruyama adım boyunca $g$ katsayısını dondurur, ancak $g$ yolla birlikte
hareket eder. Adım içindeki bir $s$ anında yol yaklaşık $g\,(W_s - W_{t_n})$
kadar hareket etmiştir; dolayısıyla oradaki gürültü katsayısı yaklaşık
$g + g\,\partial_x g\,(W_s - W_{t_n})$ kadardır. Şemanın dışarıda bıraktığı en
büyük terim, ikinci kısmın $dW$ üzerinden integralidir ki bu da $t_n$ anında
sıfırdan başlayan $W_s - W_{t_n}$ Brown hareketi için :eqref:`eq_mdl-sde-wdw`
bağıntısıdır:

<!--en:d3e1ae72-->
Milstein şeması bu terimi geri koyar :cite:`Milstein.1975`. Rastgele çarpanı,
her seferinde tek bir adımda görülen kareler kuralıdır: $(\Delta W)^2 = \Delta t$
toplamlarda doğrudur, ancak her bir tek adımda ortalaması sıfır ve büyüklüğü
$\Delta t$ olan bir miktar kadar sapar. $N = T/\Delta t$ adım bu tür ilintisiz
terimler katar ve bunlar bir rastgele yürüyüş gibi toplanarak
$\sqrt{N}\,\Delta t = \sqrt{T\,\Delta t}$ değerini verir. Bu da $\tfrac12$
mertebesidir.

<!--en:f2f660d0-->
Toplamsal gürültüde $\partial_x g = 0$ bu terimi ortadan kaldırır. İhmal edilen
sonraki stokastik terimler adım başına $\Delta t^{3/2}$ büyüklüğündedir ve
$N\,\Delta t^2 = O(\Delta t)$ deterministik kalanları gibi toplanarak
$\sqrt{N}\,\Delta t^{3/2} = O(\Delta t)$ verir; böylece mertebe $1$ olur. Zayıf
hata için ise yalnızca ortalamalar önemlidir. İhmal edilen her stokastik terimin
ortalaması sıfırdır, bir adımın yanlılığı $\Delta t^2$ mertebesindedir ve
gürültü ne olursa olsun $N$ adım $O(\Delta t)$ verir.

<!--en:9d6d27ac-->
Her iki güçlü mertebeyi de aynı gürültü üzerinde ölçüyoruz. Geometrik Brown
hareketi ($\mu = \nu = 1$, $X_0 = 1.5$) :eqref:`eq_mdl-sde-gbm` tam çözümüyle,
$X_0 = 2$ başlangıçlı süregelen örnek ise :eqref:`eq_mdl-sde-ou-solution` tam
çözümündeki gürültü integrali de ancak bir ızgara üzerinde hesaplanabildiğinden
$4096$ adımlı bir ızgara üzerindeki referansla karşılaştırılır. Kaba artışlar
ardışık ince artışların toplamıdır; böylece her çözünürlük aynı Brown yolunu
görür.

<!--en:49423cff-->
Ölçülen eğimler, teoremdeki iki güçlü mertebe olan toplamsal gürültülü OU süreci
için $1$ değerine ve çarpımsal gürültülü geometrik Brown hareketi için $\tfrac12$
değerine yakındır. Süreçler farklı ölçeklere sahip olduğundan iki eğrinin
yükseklikleri farklıdır. Karşılaştırılabilecek olan şey nasıl düştükleridir:
adımı her yarıya indiriş OU hatasını yarıya indirirken geometrik Brown
hareketinin hatasını yaklaşık $\sqrt{2}$ değerine böler.

<!--en:15edc738-->
Zayıf mertebe için örneklemeye gerek yoktur. OU sürecine uygulanan
Euler-Maruyama doğrusal bir Gauss yinelemesidir: $\hat{X}_n$ Gauss ise
$\hat{X}_{n+1}$ de Gauss olur. Dolayısıyla simüle edilen marjinal her adımda
Gauss dağılımlıdır ve ortalaması ile varyansı şöyledir:

<!--en:1c30aaeb-->
Tam çözümün adım başına $e^{-\theta\Delta t}$ ile çarptığı yerde ortalama
$1 - \theta\Delta t$ ile çarpılır ($\Delta t = 0.1$ düzeyinde $0.905$ karşısında
$0.900$). Varyans yinelemesi, $a = 1 - \theta\Delta t$ ve $v_0 = 0$ olmak
üzere limiti daha önce bulunan $v_\infty$ sabit noktası olan
$v_n = g^2\Delta t\,(1 - a^{2n})/(1 - a^2)$ geometrik serisini toplar. Bu kapalı
formları $X_0 = 2$ başlangıcından $T = 1$ anında altı adım sayısı için
hesaplamak, eğimlerini bulanıklaştıracak hiçbir örnekleme hatası olmaksızın
simüle edilen yasanın hatalarını verir.

<!--en:bb422d4f-->
$10$ adımda simüle edilen yasa, tam $0.736$ ve $0.865$ değerlerine (daha önceki $\mathcal{N}(0.736,\, 0.930^2)$ çekirdeği) karşılık $0.697$ ortalamasına ve $0.925$ varyansına sahiptir; $320$ adımda ise $0.735$ ve $0.866$ değerlerini alır. Uydurulan her iki eğim de $1.01$ düzeyindedir: adımı yarıya indirmek simüle edilen yasanın hatasını yarıya indirir; bu da zayıf mertebenin $1$ olması demektir.

<!--en:cf934efd-->
Geometrik Brown hareketi için yapılan aynı hesap da zayıf mertebe $1$ sonucunu
verir; dolayısıyla çarpımsal gürültü yollarda yarım mertebeye mal olurken yasada
hiçbir kayba yol açmaz. Daha doğru görünen bir şema yanlış denkleme bile
yakınsayabilir. Adım boyunca gürültü katsayısının ortalamasını alan Heun
yöntemi, Itô çözümü yerine Stratonovich çözümüne yakınsar
(Alıştırma :exref:`ex_mdl-sdes-ito-versus-stratonovich`).

<!--en:78628b03-->
Simülasyon ileri sürecin örneklerini üretir, çekirdek ise tek bir başlangıçtan
yasasını verir. Üretim bundan daha fazlasını ister. Veri tek bir nokta değildir:
gürültülü verinin $p_t$ marjinali çekirdeğin tüm başlangıçlar üzerinden
ortalamasıdır ve yalnızca örnekler aracılığıyla bildiğimiz gerçek veri için
kapalı bir formu yoktur. Oysa süreci geriye doğru çalıştırmak, tek bir başlangıç
için yazabildiğimiz nicelik olan $\log p_t$ gradyanını gerektirecektir ve
şimdiye dek elimizde $p_t$ yoğunluğunun uyduğu bir denklem bile yoktur.

<!--en:30ac03ff-->
## Özet

<!--en:3b0da499-->
Bir ileri sürecin başlangıç durumunu unutması gerekir; hiçbir deterministik akış bunu başaramayacağı için süreç gürültüyle sürülür. Küçük adımlar limitinde yok olmayan gürültünün büyüklüğü $\sqrt{\Delta t}$ mertebesindedir ve artışlarının kareleri toplamı geçen süreye, yani $(dW)^2 = dt$ bağıntısına eşittir. Bu nedenle $dW$ üzerinden alınan bir integral, integrandın hangi noktada değerlendirildiğine bağlıdır; Itô'nun sol uç nokta seçimi integrale sıfır ortalama ve $\mathbb{E}[(\int H\,dW)^2] = \int \mathbb{E}[H^2]\,ds$ izometrisini kazandırır. Aynı nedenden ötürü zincir kuralına $\tfrac12 g^2 \phi_{xx}\,dt$ düzeltme terimi eklenir. Bu araçlarla $dX = -\theta X\,dt + g\,dW$ Ornstein-Uhlenbeck süreci çözülür: $x_0$ başlangıç noktası verildiğinde süreç her anda $x_0 e^{-\theta t}$ ortalamalı ve $\tfrac{g^2}{2\theta}(1 - e^{-2\theta t})$ varyanslı bir Gauss dağılımına sahiptir; $g^2 = 2\theta$ seçildiğinde ise difüzyon modellerinin varyansı koruyan ileri sürecini verir. Kapalı formu olmayan denklemler, Euler adımına $\sqrt{\Delta t}$ büyüklüğünde bir darbe ekleyen Euler-Maruyama yöntemiyle simüle edilir; bu şema yolları toplamsal gürültüde $1$, çarpımsal gürültüde $\tfrac12$ mertebesinde izlerken dağılım yasalarını her iki durumda da $1$ mertebesinde yeniden üretir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:92f8c4cc-->
1. **Sonsuz toplam değişim.** Bir $x$ yolunun $0 = t_0 < t_1 < \cdots < t_n = t$ parçalanması boyunca toplam değişimi $V_n = \sum_i |x(t_{i+1}) - x(t_i)|$ ile tanımlanır. Keyfi $s_i \in [t_i, t_{i+1}]$ değerlendirme noktalarıyla kurulan $\sum_i H(s_i)\,\Delta x_i$ toplamlarının limiti olarak tanımlanan yol bazlı $\int H\,dx$ integralleri, parçalanma incelirken $V_n$ sınırlı kaldığı sürece her sürekli $H$ için mevcuttur.
    1. $x = W$ alın ve $\Delta t_i = t/n$ tekdüze parçalanmasını kullanın. $\xi \sim \mathcal{N}(0, 1)$ için $\mathbb{E}|\xi| = \sqrt{2/\pi}$ eşitliğinden yararlanarak $\mathbb{E}[V_n]$ ve $\textrm{Var}(V_n)$ büyüklüklerini hesaplayın ve $n \to \infty$ iken $V_n \to \infty$ yakınsamasının olasılıkta gerçekleştiği sonucuna varın.
    1. $x$ sürekli olsun ve her parçalanma için $V_n \le V$ sağlansın. Parçalanma incelirken $\max_i |\Delta x_i| \to 0$ olduğunu gösterin ve buradan $\sum_i (\Delta x_i)^2 \le \max_i |\Delta x_i| \cdot V \to 0$ sonucunu çıkarın: böyle bir yolun karesel değişimi sıfırdır. Bu durumda :eqref:`eq_mdl-sde-qv` neden Brown yollarının sınırsız toplam değişime sahip olduğunun ikinci bir ispatını verir?
    1. $x$ sınırlı toplam değişimli sürekli bir yol olsun. Hem $\sum_i x(t_i)\,\Delta x_i$ sol uç nokta toplamlarının hem de $\sum_i x(t_{i+1})\,\Delta x_i$ sağ uç nokta toplamlarının $\tfrac12\left(x(t)^2 - x(0)^2\right)$ değerine yakınsadığını gösterin. Bunu :numref:`sec_mdl-ito-integral` içindeki $x = W$ durumuna ait iki limitle karşılaştırın. Argümanınızın hangi adımı bir Brown yolu için geçersiz kalır?
   :exlabel:`ex_mdl-sdes-infinite-total-variation`

<!--en:009f2a64-->
1. [code] **Brown ölçeklemesi ve çıkış zamanları.**
    1. $c > 0$ için $\tilde{W}_t = W_{ct}/\sqrt{c}$ olsun. :numref:`sec_mdl-wiener-process` içindeki 1–4 özelliklerini doğrulayın ve $\tilde{W}$ sürecinin bir Brown hareketi olduğu sonucuna varın. Bu özellik $\pm\sqrt{\Delta t}$ yürüyüşünün hangi niteliğini tam hale getirir?
    1. $\tau_a$, $|W_t|$ büyüklüğünün bir $a > 0$ düzeyine ilk ulaştığı an olsun. (a) şıkkını kullanarak $\tau_a$ rastgele değişkeninin $a^2 \tau_1$ ile aynı dağılıma sahip olduğunu, dolayısıyla $\mathbb{E}[\tau_a] = a^2\, \mathbb{E}[\tau_1]$ sağlandığını gösterin.
    1. $\mathbb{E}[\tau_1] = 1$ eşitliğini kabul ederek (bu sonuç, :eqref:`eq_mdl-sde-wdw` bağıntısının ve bir durma zamanına kadar alınan Itô integralinin sıfır ortalamalı olmasının bir sonucu olan $\mathbb{E}[W_{\tau}^2] = \mathbb{E}[\tau]$ ilişkisinden çıkar), $\Delta t = 10^{-3}$ varyanslı Gauss adımlarıyla $4{,}000$ yürüyüş simüle edin ve $a = 0.5, 1, 2$ için $\mathbb{E}[\tau_a]$ değerini Monte Carlo standart hatalarıyla birlikte tahmin edin. Tahminler özellikle küçük $a$ değerlerinde $a^2$ seviyesinin biraz üzerinde çıkma eğilimindedir. Ayrık bir yürüyüşün bir düzeyi aşma biçiminden yola çıkarak bu yanlılığın işaretini açıklayın ve $a$ ile $\Delta t$ cinsinden nasıl ölçeklendiğini belirtin.
    1. Metindeki deneyde yolların yarıdan biraz fazlası tüm $500$ ızgara anında $\pm 2\sqrt{t}$ aralığının içinde kalır. (a) şıkkını kullanarak bu oranın aralık uzunluğuna değil, yalnızca ızgara anlarının sayısı olan $n$'ye bağlı olduğunu gösterin. Bu oranı $n = 50$, $500$ ve $5000$ için ölçün. $n$ her on katına çıktığında oran hangi çarpanla düşer ve bu durum $n \to \infty$ limiti hakkında ne söyler?
   :exlabel:`ex_mdl-sdes-brownian-scaling-exit-times`

<!--en:4753adec-->
1. **Geometrik Brown hareketi ve $-\nu^2/2$ düzeltmesi.** $X_0 > 0$ başlangıç koşuluyla $dX = \mu X\,dt + \nu X\,dW$ denklemini ve :eqref:`eq_mdl-sde-gbm` ile verilen çözümünü ele alın.
    1. $Z \sim \mathcal{N}(0, v)$ için $\mathbb{E}\big[e^{\lambda Z}\big] = e^{\lambda^2 v/2}$ eşitliğini kullanarak $\mathbb{E}[X_t] = X_0 e^{\mu t}$ ve $\mathbb{E}[X_t^2] = X_0^2 e^{(2\mu + \nu^2) t}$ olduğunu gösterin. $X_t$ dağılımının medyanını bulun.
    1. $\mu = 0.1$ ve $\nu = 0.6$ alın. $t \to \infty$ iken ortalamaya, medyana ve tipik bir yola ne olur? Bu ifadeler aynı anda nasıl doğru olabilir?
    1. Sabit bir $\mu > 0$ değerinde hangi $\nu$ değerleri için medyan büyümeyi durdurur? `euler_maruyama` ile $\Delta t = 10^{-2}$ adımında $t = 20$ anına kadar simüle edilen $100$ yol üzerinde (b) şıkkının parametreleri için bu koşulu sınayın: yolların ne kadarı $X_0$ değerinin altında sonlanır ve :eqref:`eq_mdl-sde-gbm` ile verilen tam çözüm hangi oranı öngörür?

   *Simo Särkkä ve Arno Solin,
   [Applied Stochastic Differential Equations](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf),
   Alıştırma 4.3 kaynağından uyarlanmıştır.*
   :exlabel:`ex_mdl-sdes-geometric-brownian-motion-correction`

<!--en:2d0da9b6-->
1. [code] **Güçlü mertebe ve Milstein düzeltmesi.** :numref:`sec_mdl-sde-strong-weak` içinde açıklandığı üzere Euler-Maruyama yöntemi $\tfrac12 g\,\partial_x g\left((\Delta W)^2 - \Delta t\right)$ Milstein terimini ihmal eder ve bu terim sıfırlanmadıkça güçlü mertebesi $\tfrac12$ olarak kalır.
    1. :eqref:`eq_mdl-sde-gbm` uyarınca $Y = \log X$ dönüşümü toplamsal gürültülü bir SDE sağlar. Güçlü mertebe deneyindeki `dW_f` artışları ve adım büyüklükleriyle bu SDE'ye `euler_maruyama` fonksiyonunu uygulayın, uç noktaların üstelini alın ve `gbm_exact` karşısındaki güçlü hatayı ölçün. Sonucu açıklayın.
    1. $g > 0$ olmak üzere $dX = f(X)\,dt + g(X)\,dW$ denklemi için $\psi' = 1/g$ koşulunu sağlayan $Y = \psi(X)$ değişkeninin birim toplamsal gürültüye sahip olduğunu Itô lemmasıyla gösterin ve sürüklenme terimini bulun.
    1. Milstein şeması :cite:`Milstein.1975` bu terimi Euler-Maruyama adımına ekler:

       $$\hat X_{n+1} = \hat X_n + f\,\Delta t + g\,\Delta W_n + \tfrac12\, g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right),$$

       burada $f$, $g$ ve $\partial_x g$ fonksiyonları $(\hat X_n, t_n)$ noktasında değerlendirilir. Bu şemayı güçlü mertebe deneyindeki geometrik Brown hareketi için gerçekleştirin ve aynı artışlar ile adım büyüklükleri üzerinde güçlü mertebe eğimini ölçün. $\Delta t = 2^{-8}$ değerinde güçlü hatayı hangi çarpanla azaltır?
   :exlabel:`ex_mdl-sdes-milstein-correction`

<!--en:2450ea4a-->
1. **Tam varyans korunumu.** Sıfır ortalamalı $X_0$ verisiyle $X_t$ sürecinin :eqref:`eq_mdl-sde-vp-marginal` bağıntısını izlediğini varsayın.
    1. Verinin birim varyanslı olduğunu kabul edin ve $\mathbb{E}[X_t^4] = 3 + \bar{\alpha}_t^2\left(\mathbb{E}[X_0^4] - 3\right)$ eşitliğini gösterin. Sonucu $X_0 = \pm 1$ Rademacher verisine özelleştirerek metindeki $3 - 2\bar{\alpha}_t^2$ öngörüsünü elde edin.
    1. $\mathbb{E}[X^4]/\textrm{Var}(X)^2 - 3$ fazlalık basıklığı her Gauss dağılımı için sıfırdır. $X_t$ için bu büyüklük $t$ cinsinden hangi hızla sönümlenir? Bu hızı, $\mathbb{E}[X_t \mid X_0]$ koşullu ortalamasının veriyi unutma hızıyla karşılaştırın.
    1. Bunun yerine verinin $s^2$ varyansına sahip olduğunu varsayın. $\textrm{Var}(X_t)$ değerini bulun. $s = 2$ ve $\theta = 1$ için $\textrm{Var}(X_T)$ değerinin referans $\mathcal{N}(0, 1)$ varyansına $1\%$ mesafeye yaklaşması için sürecin ne kadar süre çalışması gerekir?
   :exlabel:`ex_mdl-sdes-variance-preservation-exactly`

<!--en:84dcc604-->
1. [code] **Itô ve Stratonovich karşılaştırması.** ● $\int_0^t W\,dW$ integrali için sol ve sağ uç nokta toplamları her parçalanmada $W_t^2$ değerini verir (:numref:`sec_mdl-ito-integral`), dolayısıyla ortalamaları $\tfrac12 W_t^2$ olur. Bu tür toplamlar, alışılmış zincir kuralına uyan Stratonovich integralini :cite:`Stratonovich.1966` tanımlar.
    1. Gürültü terimi ikinci bir eğim gibi ele alınırsa :numref:`sec_mdl-euler-runge-kutta` içindeki Heun yöntemi SDE'lere taşınır. Öngörücü $\tilde{X} = \hat X_n + f(\hat X_n)\,\Delta t + g(\hat X_n)\,\Delta W_n$ Euler-Maruyama adımıdır, düzeltici ise her iki katsayının ortalamasını alır:

       $$\hat X_{n+1} = \hat X_n + \tfrac12\left[f(\hat X_n) + f(\tilde{X})\right]\Delta t + \tfrac12\left[g(\hat X_n) + g(\tilde{X})\right]\Delta W_n.$$

       Bu şemayı güçlü mertebe deneyindeki geometrik Brown hareketi için aynı `dW_f` artışları ve adım büyüklükleri üzerinde gerçekleştirin. Uç noktalarını :eqref:`eq_mdl-sde-gbm` ile verilen tam Itô çözümüyle ve $X_0 \exp(\mu T + \nu W_T)$ ifadesiyle karşılaştırın. Şema bu ikisinden hangisine yakınsar?
    1. Düzelticinin gürültü terimini $\tilde{X} - \hat X_n$ cinsinden birinci mertebeye kadar açın ve $(\Delta W_n)^2 \approx \Delta t$ bağıntısını kullanarak şemanın değiştirilmiş sürüklenmeli bir Itô SDE'si için Euler-Maruyama gibi davrandığını gösterin. Bu sürüklenme terimini bulun ve (a) şıkkındaki limiti açıkladığını doğrulayın.
    1. İki tanım neden :eqref:`eq_mdl-sde-template` biçimindeki her SDE için aynı çözümü verir?
   :exlabel:`ex_mdl-sdes-ito-versus-stratonovich`

<!--en:f02d88d6-->
1. **Doğrusal SDE'lerin tam geçişleri.** ● Sürekli $\theta$ ve $g$ fonksiyonlarıyla verilen $dX = -\theta(t) X\,dt + g(t)\,dW$ doğrusal SDE'sini ele alın ve $\Theta(t) = \int_0^t \theta(u)\,du$ olarak tanımlayın.
    1. $\phi(x, t) = e^{\Theta(t)} x$ fonksiyonuna Itô lemmasını uygulayın ve $X_s$ verildiğinde daha sonraki bir $t$ anındaki $X_t$ durumunun $e^{-(\Theta(t) - \Theta(s))} X_s$ ortalamalı ve $\int_s^t e^{-2(\Theta(t) - \Theta(u))}\, g(u)^2\, du$ varyanslı bir Gauss dağılımına sahip olduğunu gösterin.
    1. (a) şıkkını :eqref:`eq_mdl-sde-vp-sde` ile verilen VP-SDE'ye özelleştirin ve herhangi bir uzunluktaki geçişin birim varyanslı bir durumu yine birim varyanslı bir duruma eşlediğini gösterin. Tersine, (a) şıkkındaki doğrusal SDE için $\textrm{Var}(X_0) = 1$ olduğunda her $t \ge 0$ için $\textrm{Var}(X_t) = 1$ sağlandığını varsayın ve her $t$ anında $g(t)^2 = 2\,\theta(t)$ olduğunu gösterin.
    1. Sabit $\theta, g > 0$ değerleri ve düzgün bir $q$ fonksiyonuyla verilen $dX = \left(-\theta X + q(X)\right)dt + g\,dW$ yarı doğrusal SDE'sini ele alın. Üstel Euler-Maruyama adımı, $\Delta t$ uzunluğundaki bir adım boyunca $q$ fonksiyonunu $q(\hat X_n)$ değerinde sabit tutar ve kalan doğrusal SDE'yi (a) şıkkındaki yöntemle tam olarak çözer. Bu adımı yazın. $\Delta t$ cinsinden birinci mertebeye kadar :eqref:`eq_mdl-sde-em` ile verilen Euler-Maruyama adımıyla uyuştuğunu ve $q$ sabit olduğunda tam sonuç verdiğini gösterin. $q \equiv 0$ iken Euler-Maruyama ortalamayı yalnızca $\Delta t < 2/\theta$ için sönümler (:numref:`sec_mdl-stiffness-implicit`). Üstel adımın adım büyüklüğünü ne sınırlar?
    1. Tam adımların her adım büyüklüğünde zayıf hatası sıfırdır. VP-SDE'nin sürüklenme ve difüzyon terimlerinin hangi özelliği bu tam adımları mümkün kılar? Bir difüzyon modelinin üretici örnekleyicisi, zamanda geriye doğru sürüklenmesi $-\tfrac12\beta(t)\,x - \beta(t)\,\nabla \log p_t(x)$ olan bir SDE'yi simüle eder: bu ifade, VP sürüklenmesi ile Gauss olmayan veriler için $x$ değişkeninin doğrusal olmayan bir fonksiyonu olan ileri marjinalin *skoru* $\nabla \log p_t$ teriminin bir katının toplamıdır. Bu sürecin adımları neden tam yapılamaz? Difüzyon örnekleyicilerine yönelik üstel integratörler :cite:`Zhang.Chen.2023`, (c) şıkkındaki fikri bu örnekleyicinin deterministik karşılığına, yani sürüklenmesi yarı skor terimiyle aynı iki parçadan oluşan bir ODE'ye uygular (:numref:`sec_mdl-fokker-planck-probability-flow`). Böyle bir sürüklenmenin hangi parçasını adım tam olarak ele alır, hangi parçasını yaklaşıklıkla hesaplar?
   :exlabel:`ex_mdl-sdes-exact-vp-discretization`

<!--en:91a99091-->
1. [extended] **Çok düzeyli Monte Carlo.** ●● Euler-Maruyama yolları üzerinden ortalama alarak $\mathbb{E}[\varphi(X_T)]$ değerini tahmin etmenin iki hata kaynağı vardır: şemanın zayıf yanlılığı ve örnekleme gürültüsü. Çok düzeyli Monte Carlo :cite:`Giles.2008`, yolları farklı adım büyüklükleri arasında eşleştirerek maliyeti düşürür; bu yaklaşım :numref:`sec_mdl-sde-strong-weak` içinde anılan güçlü doğruluk kullanım alanlarından biridir. Alıştırma boyunca ortalama kare güçlü hata $\mathbb{E}\big[(\hat X_N - X_T)^2\big]^{1/2}$, söz konusu bölümdeki güçlü hatayla aynı mertebelere sahiptir.
    1. Yalın Monte Carlo, $MT/\Delta t$ adım maliyetiyle $M$ bağımsız yol üzerinden $\varphi(\hat X_N)$ ortalamasını alır. Zayıf yanlılığın $c_1\,\Delta t$ ve $\varphi(\hat X_N)$ varyansının $v$ olduğunu varsayın. En iyi $M$ ve $\Delta t$ seçimiyle ortalama karesel hatayı $\varepsilon^2$ altında tutmanın $\varepsilon^{-3}$ mertebesinde adım gerektirdiğini gösterin.
    1. $P_l$, $h_l = T\,2^{-l}$ adımlı Euler-Maruyama uç noktasının $\varphi$ altındaki görüntüsü olsun ve $\mathbb{E}[P_L] = \mathbb{E}[P_0] + \sum_{l=1}^{L}\mathbb{E}[P_l - P_{l-1}]$ açılımını yazın. Her terim, güçlü mertebe deneyinde olduğu gibi kaba yolun ardışık ince artış çiftlerinin toplamını kullandığı $M_l$ bağımsız çiftten tahmin edilir. Lipschitz sürekli $\varphi$ için $V_l = \textrm{Var}(P_l - P_{l-1})$ varyansını ortalama kare güçlü hatayla üstten sınırlayın. $\varphi(x) = x$ alın ve aynı deneydeki OU süreci ile geometrik Brown hareketi için kendi parametreleriyle $V_l$ büyüklüğünün $h_l$ ile nasıl ölçekleneceğini öngörün. `euler_maruyama` kullanarak $l = 1, \ldots, 8$ için $V_l$ değerlerini ölçün ve ince düzeylerde eğimleri oturtun.
    1. Bir Lagrange çarpanıyla $\sum_l V_l / M_l \le \varepsilon^2 / 2$ kısıtı altında $\sum_l M_l / h_l$ toplam maliyetini en küçükleyin. En ince düzey olan $L$'yi yanlılık $\varepsilon / \sqrt{2}$ altında kalacak biçimde seçin. $V_l \propto h_l^{r}$ varsayımıyla maliyetin $r = 2$ için $\varepsilon^{-2}$ mertebesinde, $r = 1$ için ise $\varepsilon^{-2} (\log \varepsilon)^2$ mertebesinde olduğunu gösterin.
    1. Güçlü mertebe deneyindeki geometrik Brown hareketinin $\mathbb{E}[X_T] = X_0 e^{\mu T}$ beklentisi için her iki tahmin ediciyi de (c) şıkkındaki $M_l$ değerleri ve ölçtüğünüz $V_l$ ile gerçekleştirin. $\varepsilon \in \{0.2, 0.1, 0.05, 0.02\}$ için her tahmin edicinin kullandığı toplam adım sayısını kaydedin ve birkaç tekrar üzerinden hatasını denetleyin. Maliyet ile $\varepsilon^2$ çarpımını $\varepsilon$ değerine karşı çizin. Euler-Maruyama yerine Alıştırma :exref:`ex_mdl-sdes-milstein-correction` içindeki (c) şıkkının Milstein şemasını kullanarak işlemi tekrarlayın. `euler_maruyama` her yolu tam olarak bellekte tuttuğu için büyük $M_l$ değerlerini yığınlar halinde simüle edin.
    1. (b) şıkkındaki ölçümü süreksiz $\varphi(x) = \mathbf{1}(x > X_0)$ fonksiyonu için tekrarlayın. $V_l$ neden daha yavaş sönümlenir ve bu yavaş sönümlenme maliyeti nasıl etkiler?
   :exlabel:`ex_mdl-sdes-multilevel-monte-carlo`

<!--en:620e008f-->
[Tartışmalar](https://d2l.discourse.group/t/36838)

<!--en:20d5f936-->
Stokastik Diferansiyel Denklemler, Brown Hareketi ve Itô Lemması<br>**Wiener süreci · karesel değişim (dW)² = dt · Itô integrali ve izometrisi · Itô lemması · Ornstein-Uhlenbeck**

<!--en:76824be1-->
::: {.slide title="Her Başlangıcı N(0, 1) Dağılımına Dönüştüren Yineleme"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:667aadf1-->
10 000 kopyayı $x_0 = 2$ noktasından başlatın ve $\xi_k \sim \mathcal{N}(0, 1)$ ($h = 0.01$, $t = kh$) ile $x_{k+1} = 0.99\,x_k + \sqrt{0.02}\,\xi_k$ yinelemesini çalıştırın. 400 adımda $x_0 = 2$ başlangıcının her izi $\mathcal{N}(0, 1)$ içinde kaybolur:

<!--en:bea83f3a-->
**Neden $h$ Yerine $\sqrt{h}$?** $h = 0.01$ adımı boyunca $0.99 = 1 - h$ deterministik sönümü $x$ değerini $O(h)$ kadar değiştirir, ancak $\sqrt{2h} = \sqrt{0.02} \approx 0.141$ gürültü itkisi $O(\sqrt{h})$ büyüklüğündedir. **Karesi** $O(h)$ mertebesindedir ve olağan zincir kuralını bozar.

<!--en:3372cbd5-->
::: {.slide title="Deterministik Akışlar Başlangıçlarını Neden Unutamaz?"}

<!--en:3933e91a-->
[İleri Gürültü Ekleme Süreçleri]{.kicker}

<!--en:c2f4136f-->
Üretici bir difüzyon modeli, **her** $p_0 = p_{\text{data}}$ veri dağılımını aynı izlenebilir $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$ önseline gönderen bir ileri sürece ihtiyaç duyar. Hiçbir tersinir $\Phi_T$ ODE akışı bunu yapamaz ($\Phi_T$ iki farklı $p \ne q$ yasasını aynı yasaya gönderseydi, $\Phi_T^{-1}$ uygulamak $p = q$ olmasını zorunlu kılardı):

<!--en:2fe0490c-->
- **Yalnızca sürüklenme ($\dot{x} = -x$):** $x_0 = \pm 2$ başlangıçlarını bir Gauss dağılımına değil, $0$ nokta kütlesine çökertir ($t=3$ anında $\pm 0.0996$).

<!--en:aca2d67e-->
- **Yalnızca gürültü ($dX = \sqrt{2}\,dW$):** Her başlangıcı $\mathcal{N}(x_0, 2t)$ olarak yayar (**varyansı patlatan**); $\sqrt{2t} \gg |x_0|$ olduğunda kullanışlıdır, ancak durağan bir limiti yoktur.

<!--en:75cd536e-->
- **Sürüklenme artı gürültü ($dX = -X\,dt + \sqrt{2}\,dW$):** Ortalama sönümü ile gürültü enjeksiyonu $\mathcal{N}(0, 1)$ durağan yasasında dengelenir ($t = 3$ itibarıyla $\mathcal{N}(\pm 0.0996, 0.9975)$).

<!--en:77479dd9-->
::: {.slide title="Rastgele Yürüyüşlerden √Δt Ölçekleme Yasasına"}

<!--en:3ba610f8-->
[Brown Hareketinin İnşası]{.kicker}

<!--en:0699e8e8-->
$\pm c(\Delta t)^a$ büyüklüğündeki $k = t/\Delta t$ bağımsız adım boyunca $t$ anındaki toplam varyans şöyle ölçeklenir:

<!--en:9ade3d15-->
- **Biricik kritik üs ($a = 1/2$):** $a > 1/2$ ise $\Delta t \to 0$ iken varyans yok olur; $a < 1/2$ ise $\infty$ düzeyine patlar. $W_t \sim \mathcal{N}(0, t)$ limitinde yalnızca $\pm\sqrt{\Delta t}$ adımları varlığını sürdürür.

<!--en:b95d8fc4-->
::: {.slide title="Wiener Süreci: Aksiyomlar, Kovaryans ve Pürüzlülük"}

<!--en:6c410b17-->
[Brown Hareketi]{.kicker}

<!--en:608ec6fc-->
Sürekli zaman limiti $W_t$ (**Brown hareketi** veya **Wiener süreci**) dört aksiyomla karakterize edilir: (1) $W_0 = 0$; (2) $s < t$ için **bağımsız artışlar** $W_t - W_s$; (3) **Gauss artışlar** $W_t - W_s \sim \mathcal{N}(0, t - s)$; ve (4) **sürekli örnek yollar**.

<!--en:67d9d233-->
- **Tam artış tarifi:** Herhangi bir $\Delta t$ aralığı boyunca,
  $$\Delta W = W_{t + \Delta t} - W_t = \sqrt{\Delta t}\,\xi, \quad \xi \sim \mathcal{N}(0, 1)$$

<!--en:df4454e4-->
- **İki zamanlı kovaryans:** $s \le t$ için $W_t = W_s + (W_t - W_s)$ yazmak $\operatorname{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = \min(s, t)$ sonucunu verir.

<!--en:9548ed42-->
- **Hiçbir yerde türevlenemeyen yollar:** Fark bölümü $\Delta t \to 0$ iken sınırsızca büyür:
  $$\left|\frac{\Delta W}{\Delta t}\right| = \frac{|\xi|}{\sqrt{\Delta t}} \;\xrightarrow{\Delta t \to 0}\; \infty$$

<!--en:1766f82f-->
::: {.slide title="Noktasal Marjinaller ve Yol Bazında Zarflar"}

<!--en:06508599-->
[Brown Yollarının Simülasyonu]{.kicker}

<!--en:547b7a4e-->
Herhangi bir tek sabit $t$ anında $W_t \sim \mathcal{N}(0, t)$, $95.4\%$ olasılıkla iki standart sapmalık $\pm 2\sqrt{t}$ zarfının içinde yer alır. Simüle edilen $20{,}000$ yolun hangi oranı $[0, 1]$ üzerindeki *tüm* ızgara zamanlarında $\pm 2\sqrt{t}$ içinde kalır?

<!--en:9d52a2d8-->
**Noktasal ve yol bazında yasalar:** Her ek gözlem anı tırtıklı yola sınırı aşmak için yeni bir şans verir (50 zaman boyunca $70\%$, 500 zaman boyunca $54\%$ ve sürekli zamanda $0\%$ içeride kalır; çünkü Brown yolları $t = 0$ yakınında $\pm 2\sqrt{t}$ sınırını sonsuz kez keser).

<!--en:44b26d4d-->
::: {.slide title="Brown Hareketinin Karesel Değişimi: (dW)² = dt"}

<!--en:8e75e3d7-->
[Itô Hesabının Temeli]{.kicker}

<!--en:84603f1c-->
$[0, t]$ aralığını $h_{\max} = \max_i \Delta t_i$ ağ boyutuyla $0 = t_0 < t_1 < \cdots < t_n = t$ olarak parçalayın. $|x'(t)| \le M$ koşulunu sağlayan düzgün bir yol için karesel artışların toplamı sıfıra gider ($\sum_i (\Delta x_i)^2 \le M^2 h_{\max} t \to 0$). Brown hareketi için ise bu rastgele toplam deterministik $t$ zamanına yakınsar:

<!--en:f3c12dd2-->
- **Ortalama geçen zamana eşittir:** $\Delta W_i \sim \mathcal{N}(0, \Delta t_i)$ olduğundan,
  $$\mathbb{E}[Q_n] = \sum_{i=0}^{n-1} \mathbb{E}\!\left[(\Delta W_i)^2\right] = \sum_{i=0}^{n-1} \Delta t_i = t$$

<!--en:b5d9b412-->
- **Varyans $O(h_{\max})$ hızıyla yok olur:** $\mathbb{E}[\xi^4] = 3$ kullanılarak $\operatorname{Var}((\Delta W_i)^2) = 2\Delta t_i^2$ bulunur; dolayısıyla bağımsızlıktan:
  $$\mathbb{E}\!\left[(Q_n - t)^2\right] = \operatorname{Var}(Q_n) = 2\sum_{i=0}^{n-1} \Delta t_i^2 \le 2h_{\max}t \to 0$$

<!--en:2a0e94bf-->
::: {.slide title="Tek Bir Yol Üzerinde Karesel Değişimin Ölçülmesi"}

<!--en:1b718c47-->
[Sayısal Doğrulama]{.kicker}

<!--en:a71a297d-->
$[0, 1]$ üzerindeki tek bir Brown gerçekleşmesini $n = 16$ değerinden $2^{18}$ aralığa uzanan alt ızgaralar boyunca incelemek, $\sqrt{2/n}$ standart sapmasıyla $\sum_{i=0}^{n-1} (\Delta W_i)^2 \to 1$ yakınsamasını doğrularken $\sum (\Delta \sin 2\pi t_i)^2 \approx 2\pi^2 / n \to 0$ olduğunu gösterir:

<!--en:e561605a-->
**Itô çarpım tablosu:** Stokastik diferansiyellerde karesel Brown artışları birinci mertebede varlığını sürdürürken daha yüksek mertebeli çarpımlar yok olur:
$$(dW)^2 = dt, \qquad dW\,dt = 0, \qquad (dt)^2 = 0$$

<!--en:b3073999-->
::: {.slide title="Stokastik İntegrallerde Riemann Toplamları Neden Uyuşmaz?"}

<!--en:c7e31ce8-->
[Değerlendirme Noktası İkilemi]{.kicker}

<!--en:e0b6d591-->
Düzgün bir eğri için sol uç nokta ve sağ uç nokta Riemann toplamları aynı integrale yakınsar. $\int_0^t W_s\,dW_s$ için ise aralarındaki fark karesel değişimdir:

<!--en:7ce63e77-->
- **İki farklı limit:** Sol ve sağ yaklaşımların toplamı teleskopik olarak sadeleştiğinden ($\sum_i (W_{t_{i+1}} + W_{t_i})\Delta W_i = \sum_i (W_{t_{i+1}}^2 - W_{t_i}^2) = W_t^2$), sol uç nokta toplamı $\frac{1}{2}(W_t^2 - t)$ değerine, sağ uç nokta toplamı ise $\frac{1}{2}(W_t^2 + t)$ değerine yakınsar.

<!--en:9e130fd3-->
::: {.slide title="Itô İntegrali ve Itô İzometrisi"}

<!--en:70094b5f-->
[Stokastik İntegrasyon]{.kicker}

<!--en:7be09125-->
**Itô integrali**, $H_s$ sürecini $t_i$ **sol uç noktasında** değerlendirir; böylece $H_i$, gelecekteki $\Delta W_i = W_{t_{i+1}} - W_{t_i}$ itkisinden bağımsız olur:

<!--en:d5d6278f-->
- **Martingal ve Itô izometrisi:** Sol uç nokta değerlendirmesi sıfır ortalamayı garanti eder ve toplamın karesi alındığında tüm $i < j$ çapraz terimlerini ortadan kaldırır.

<!--en:e7f2a5bb-->
::: {.slide title="Itô Stokastik Diferansiyel Denklemleri: Sürüklenme ve Gürültü"}

<!--en:28e7d8c8-->
[Bir SDE'nin Anatomisi]{.kicker}

<!--en:0f1f3be9-->
Bir **Itô stokastik diferansiyel denklemi (SDE)**, deterministik bir hız okunu rastgele bir Brown itkisiyle birleştirir:

<!--en:e380486b-->
- **$f(X, t)$ sürüklenmesi:** Kısa bir aralık boyunca koşullu ortalama hız, $\mathbb{E}[dX \mid X_t] = f(X_t, t)\,dt$.

<!--en:a8224196-->
- **$g(X, t)$ difüzyonu:** Yerel varyans enjeksiyon hızını belirleyen gürültü genliği, $\operatorname{Var}(dX \mid X_t) = g(X_t, t)^2\,dt$.

<!--en:980103ea-->
- **Toplamsal ve çarpımsal gürültü:**
  - **Toplamsal gürültü ($g = g(t)$):** Gürültü genliği yalnızca zamana bağlıdır (tüm standart difüzyon modellerinde kullanılır).
  - **Çarpımsal gürültü ($g = g(X, t)$):** Gürültü genliği durumla ölçeklenir (örneğin, geometrik Brown hareketi $g(X) = \nu X$).

<!--en:e6c2b101-->
::: {.slide title="Olağan Zincir Kuralının Başarısız Olma Nedeni: Jensen Farkı"}

<!--en:9f64ac72-->
[Itô Lemması İçin Geometrik Sezgi]{.kicker}

<!--en:35527ae0-->
Olağan zincir kuralı, $+t$ terimini kaçırarak $\int_0^t 2W_s\,dW_s = W_t^2 - t$ sonucuna entegre edilen $d(W_t^2) = 2W_t\,dW_t$ ifadesini öngörür. Bir yazı-tura yürüyüşünün tek bir adımı, herhangi bir eğrilikli $\phi(x)$ fonksiyonunun simetrik gürültüden neden deterministik bir sürüklenme yaşadığını gösterir:

<!--en:e15e7ce4-->
- **Dışbükey bir eğri üzerinde simetrik itki:** $x$ noktasından atılan bir $\pm\sqrt{\Delta t}$ adımı, her biri $\frac{1}{2}$ olasılıkla $x + \sqrt{\Delta t}$ veya $x - \sqrt{\Delta t}$ noktasına düşer.

<!--en:2a2e92a5-->
- **İkinci mertebeden Jensen farkı:** $\phi(x) = x^2$ ($\phi''(x) = 2$) için adımdan sonraki ortalama değer şöyledir:
  $$\frac{1}{2}\left[(x + \sqrt{\Delta t})^2 + (x - \sqrt{\Delta t})^2\right] = x^2 + \Delta t = \phi(x) + \frac{1}{2}\phi''(x)\,\Delta t$$

<!--en:52a12212-->
- **Sıfırlanmayan hız:** $(\Delta W)^2 \approx \Delta t$ olduğundan, birim zaman başına $+\frac{1}{2}\phi''(x)$ eğrilik kazancı $\Delta t \to 0$ limitinde varlığını sürdürür.

<!--en:9075a0b2-->
::: {.slide title="Teorem: Itô Lemması (Stokastik Zincir Kuralı)"}

<!--en:0fcbf466-->
[Temel Teorem]{.kicker}

<!--en:2bd74413-->
$\phi(X_t, t)$ fonksiyonunu $dX = f\,dt + g\,dW$ cinsinden ikinci mertebeye kadar açmak ve $(dX)^2 = g^2(dW)^2 = g^2\,dt$ kuralını uygulamak **Itô lemmasını** verir:

<!--en:d4e551db-->
- **Çok değişkenli izotropik form ($\mathbb{R}^d$):** $d\phi = (\partial_t\phi + \nabla\phi\cdot\mathbf{f} + \tfrac12 g(t)^2\Delta\phi)\,dt + g(t)\nabla\phi\cdot d\mathbf{W}_t$; burada $\tfrac12 g^2\Delta\phi$ Itô eğrilik düzeltmesidir.

<!--en:a3b5abee-->
::: {.slide title="Tek Bir Yol Boyunca Itô Düzeltmesinin Birikimini İzleme"}

<!--en:27b6be3c-->
[Itô Lemmasının Sayısal Doğrulanması]{.kicker}

<!--en:c5557f79-->
$\phi(x) = x^2$ ile $X_t = W_t$ ($f = 0, g = 1$) üzerinde Itô lemması $d(W_t^2) = 2W_t\,dW_t + dt$ verir; böylece her bir tekil yol boyunca deterministik olarak $W_t^2 - \int_0^t 2W_s\,dW_s = t$ sağlanır:

<!--en:27a5bbd1-->
Naif zincir kuralı eğrisi $\int_0^t 2W_s\,dW_s$, birikimli karesel değişim $\sum (\Delta W_i)^2 \approx t$ kadar $W_t^2$ eğrisinin altına sarkar; $+t$ eklemek yol bazında tam uyumu geri kazandırır.

<!--en:084a3349-->
::: {.slide title="Çözümlü Uygulama: Geometrik Brown Hareketi"}

<!--en:4c31277e-->
[Çarpımsal Gürültü ve İçbükey Sürüklenme Kayması]{.kicker}

<!--en:6d4cb371-->
$dX_t = \mu X_t\,dt + \nu X_t\,dW_t$ ($X_0 > 0$) SDE'si, $g(X) = \nu X$ gürültü genliği mevcut düzeyiyle orantılı olan pozitif bir niceliği modeller (**çarpımsal gürültü**):

<!--en:0f295729-->
- **Itô lemmasıyla log-dönüşümü:** Itô lemmasını $\phi'(x) = \frac{1}{x}$ ve $\phi''(x) = -\frac{1}{x^2}$ türevlerine sahip $\phi(x) = \log x$ fonksiyonuna uygulayın:
  $$d\log X_t = \frac{1}{X_t}\,dX_t + \frac{1}{2}\left(-\frac{1}{X_t^2}\right)(\nu^2 X_t^2)\,dt = \left(\mu - \frac{1}{2}\nu^2\right)dt + \nu\,dW_t$$

<!--en:e7f05325-->
- **Tam kapalı formlu çözüm:** $0$ ile $t$ arasında integral alıp üstel fonksiyon uygulamak şunu verir:
  $$X_t = X_0 \exp\!\left(\left(\mu - \frac{1}{2}\nu^2\right)t + \nu W_t\right)$$

<!--en:ebbb50ab-->
- **Ortalama ve medyan ayrışması:** $\log x$ kesin içbükey ($\phi'' < 0$) olduğundan, beklenti $\mathbb{E}[X_t] = X_0 e^{\mu t}$ sürüklenme hızıyla büyümeye devam etse bile simetrik gürültü medyan büyüme hızını $\mu - \frac{1}{2}\nu^2$ düzeyine yavaşlatır.

<!--en:06c17415-->
::: {.slide title="Ornstein-Uhlenbeck Süreci ve Ortalamaya Dönüş"}

<!--en:ef07149e-->
[Kanonik Difüzyon Süreci]{.kicker}

<!--en:2be01088-->
Doğrusal $\dot{x} = -\theta x$ ($\theta > 0$) sönüm denklemine sabit genlikli $g\,dW$ Brown gürültüsü eklemek **Ornstein-Uhlenbeck (OU) sürecini** üretir:

<!--en:6b36e8a2-->
- **İntegrasyon çarpanıyla tam çözüm:** Itô lemmasını $\phi(x, t) = e^{\theta t}x$ fonksiyonuna uygulayın. $\phi$ fonksiyonu $x$ değişkeninde doğrusal olduğundan ($\phi_{xx} = 0$), Itô düzeltmesi **sıfırdır**:
  $$d\!\left(e^{\theta t}X_t\right) = \theta e^{\theta t}X_t\,dt + e^{\theta t}(-\theta X_t\,dt + g\,dW_t) = g\,e^{\theta t}\,dW_t$$

<!--en:aa0aed6c-->
- **Zayıflayan bellekli integral:** $0$ ile $t$ arasında integral almak şunu verir:
  $$X_t = X_0\,e^{-\theta t} + g\int_0^t e^{-\theta(t-s)}\,dW_s$$

<!--en:7e194dd6-->
::: {.slide title="Kapalı Formlu OU Gauss Çekirdeği ve Durağan Yasa"}

<!--en:5d61fcfa-->
[Geçiş Çekirdeği]{.kicker}

<!--en:08ad679a-->
$e^{-\theta(t-s)}$ integrandı deterministik olduğundan, $\int_0^t e^{-\theta(t-s)}\,dW_s$ ortalaması $0$ ve varyansı doğrudan **Itô izometrisiyle** verilen bir Gauss rastgele değişkenidir:

<!--en:ff48566c-->
**Önerme (OU geçiş çekirdeği):** $X_0 = x_0$ verildiğinde herhangi bir $t > 0$ anındaki durum tam Gauss dağılımlıdır:
$$X_t \mid X_0 = x_0 \;\sim\; \mathcal{N}\!\left(\alpha_t x_0,\; \sigma_t^2\right), \qquad \alpha_t = e^{-\theta t}, \qquad \sigma_t^2 = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)$$

<!--en:fba642dd-->
- **Durağan dağılım ($t \to \infty$):** $1/\theta$ gevşeme süresinin birkaç katından sonra $x_0 e^{-\theta t} \to 0$ ortalaması sıfırlanır ve varyans $\sigma_\infty^2 = \frac{g^2}{2\theta}$ düzeyinde doyuma ulaşır; böylece her $x_0$ başlangıç durumundan $X_t \to \mathcal{N}\!\left(0, \frac{g^2}{2\theta}\right)$ elde edilir.

<!--en:1aa97064-->
::: {.slide title="Varyansı Koruyan Normalleştirme ve VP-SDE"}

<!--en:af937992-->
[DDPM'nin Temeli]{.kicker}

<!--en:1243e560-->
$g^2 = 2\theta$ seçmek durağan varyansı $\frac{g^2}{2\theta} = 1$ değerine sabitler ve gürültü varyansını $\sigma_t^2 = 1 - \alpha_t^2$ üzerinden doğrudan sinyal sönümüne bağlar. $\bar{\alpha}_t = \alpha_t^2 = e^{-2\theta t}$ (DDPM gösterimi) yazılırsa:

<!--en:e949f841-->
- **Varyansı koruyan (VP) olarak adlandırılma nedeni:** $X_0$ veri dağılımı $0$ ortalamaya ve $\operatorname{Var}(X_0) = 1$ birim varyansa sahipse **her** $t \ge 0$ anında:
  $$\operatorname{Var}(X_t) = \bar{\alpha}_t \operatorname{Var}(X_0) + (1 - \bar{\alpha}_t) = \bar{\alpha}_t + 1 - \bar{\alpha}_t = 1$$

<!--en:c61845c4-->
- **Biçimsel yeniden şekillenme:** Yüksek momentler yine de bir Gauss dağılımına evrilir: $X_0 \in \{\pm 1\}$ Rademacher verisi için dördüncü moment $\mathbb{E}[X_0^4] = 1$ değerinden $\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2 \to 3$ değerine düzgün biçimde tırmanır.

<!--en:34245be2-->
- **Zamana bağlı çizelge (VP-SDE):** $\beta(t) = 2\theta(t) = g(t)^2$ hızının zamanla artmasına izin vermek, marjinali $\bar{\alpha}_t = \exp\!\big(-\int_0^t \beta(s)\,ds\big)$ olan $dX = -\frac{1}{2}\beta(t)X\,dt + \sqrt{\beta(t)}\,dW$ denklemini verir.

<!--en:b3ec95de-->
::: {.slide title="SDE Simülasyonu: Euler-Maruyama ve Tam Geçişler"}

<!--en:4ea66207-->
[Sayısal SDE Şemaları]{.kicker}

<!--en:4e0b6dcb-->
**Euler-Maruyama**, her $\Delta t$ adımının başında $f$ ve $g$ katsayılarını dondurur ve $\sqrt{\Delta t}$ ölçekli bir Gauss itkisi enjekte eder:

<!--en:003b6f63-->
- **Tam OU ve Euler-Maruyama ($\theta = 1, g = \sqrt{2}, \Delta t = 0.01$):** Tam DDPM adımları $a = e^{-\theta\Delta t}$ ve $b = 1 - e^{-2\theta\Delta t}$ ($v_\infty = 1.000$) kullanırken, Euler-Maruyama yönteminin $1 - \theta\Delta t$ çarpanı durağan varyansı $v_\infty = 1.005$ düzeyine şişirir ($+0.5\%$ yanlılık).

<!--en:7b14f5c0-->
::: {.slide title="Paylaşımlı Gürültü ile Toplu Euler-Maruyama Gerçekleştirimi"}

<!--en:038c5778-->
[Temiz SDE Simülatörü]{.kicker}

<!--en:32f3aee1-->
`dW` Brown artışlarını açık bir argüman olarak geçirmek, yol bazında güçlü yakınsamayı ölçerken kaba ve ince zaman ızgaralarını **birebir aynı gürültü gerçekleşmesiyle** sürmemizi sağlar:

<!--en:c476c19a-->
- **Milstein yüksek mertebeli düzeltmesi ($p_{\text{strong}} = 1$):** Euler-Maruyama güncellemesine ihmal edilen adım içi difüzyon integrali $\frac{1}{2}g(\hat{X}_n)\,\partial_x g(\hat{X}_n)\big((\Delta W_n)^2 - \Delta t\big)$ terimini eklemek, çarpımsal gürültü için bile güçlü mertebe $1$ doğruluğunu geri kazandırır.

<!--en:76ffcbdc-->
::: {.slide title="Güçlü Yol Bazında Hata ve Zayıf Dağılımsal Hata"}

<!--en:8ad08df4-->
[İki Yakınsama Kavramı]{.kicker}

<!--en:9a076ce0-->
SDE çözümleri rastgele değişkenler olduğundan sayısal doğruluk, ya simüle edilen bir yolun belirli bir $W_t$ gerçekleşmesini ne kadar yakından izlediğiyle ya da $T$ anındaki histogramın gerçek marjinal yasayla ne kadar yakından eşleştiğiyle değerlendirilebilir:

<!--en:2d512ff9-->
- **Güçlü hata ($\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^p$):** Kaba ve ince çalıştırmaları **birebir aynı** $W_t$ Brown yoluyla eşleştirir. Çok düzeyli Monte Carlo için gereklidir.

<!--en:29ce00b0-->
- **Zayıf hata ($|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t^p$):** Bağımsız gürültü çekilişleri üzerinden $T$ anındaki beklentileri veya histogramları karşılaştırır. **Üretici difüzyon örnekleyicileri yalnızca zayıf yakınsama gerektirir.**

<!--en:3e9a4d21-->
::: {.slide title="Güçlü Mertebe: Toplamsal ve Çarpımsal Gürültü"}

<!--en:10d0da67-->
[Yol Bazında Yakınsama]{.kicker}

<!--en:022123aa-->
Euler-Maruyama neden toplamsal gürültülü OU sürecinde $p = 1$ güçlü mertebesine ulaşırken çarpımsal gürültülü geometrik Brown hareketinde ($g(X) = \nu X$) $p = 1/2$ güçlü mertebesine düşer?

<!--en:3ed729ed-->
- **İhmal edilen Milstein terimi:** $g(X)$ katsayısını dondurmak, $[t_n, t_{n+1}]$ üzerindeki Itô integrali aşağıda verilen $g(X_s) - g(X_{t_n}) \approx g\,\partial_x g\,(W_s - W_{t_n})$ adım içi değişimini kaçırır:
  $$g\,\partial_x g \int_{t_n}^{t_{n+1}} (W_s - W_{t_n})\,dW_s = \frac{1}{2}g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right)$$

<!--en:aadcfa03-->
- **Adım hatalarının rastgele yürüyüşü:** Her adım $O(\Delta t)$ büyüklüğünde sıfır ortalamalı bir hatayı dışarıda bırakır; $N = T/\Delta t$ bağımsız hatayı toplamak, $\partial_x g = 0$ olmadığı sürece $\sqrt{N}\,\Delta t = O(\Delta t^{1/2})$ verir (güçlü mertebenin $O(\Delta t)$ olduğu toplamsal gürültü durumu).

<!--en:fd805158-->
::: {.slide title="Tam Moment Yinelemeleriyle Zayıf Mertebe 1'in Ölçülmesi"}

<!--en:d1b9c9ed-->
[Dağılımsal Yakınsama]{.kicker}

<!--en:7c641fb2-->
İhmal edilen her stokastik terim **sıfır ortalamalı** olduğundan, Euler-Maruyama yönteminin tek adımlık dağılımsal yanlılığı $O(\Delta t^2)$ düzeyindedir ve $N = T/\Delta t$ adım boyunca birikerek hem toplamsal hem de çarpımsal gürültü için **zayıf mertebe $1$** ($O(\Delta t)$) verir:

<!--en:64908a6a-->
**Itô ve Stratonovich tuzağı:** Naif yüksek mertebeli ODE çözücüleri çarpımsal SDE'lere doğrudan yerleştirilemez: $g(X)$ üzerine Heun tahmin-düzeltme yöntemini uygulamak sol ve sağ uç noktaların ortalamasını alarak $X_0 e^{(\mu - \nu^2/2)T + \nu W_T}$ Itô çözümü yerine $X_0 e^{\mu T + \nu W_T}$ **Stratonovich** çözümüne yakınsar.

<!--en:1cc0de35-->
::: {.slide title="Kavram Kontrolü: Itô Hesabı ve Ornstein-Uhlenbeck"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:f5ee458d-->
Şu üç stokastik hesap problemini çözün:

<!--en:ecd2d85d-->
1. **Kübik fonksiyon üzerinde Itô lemması:** Standart $W_t$ Brown hareketi için $d(W_t^3)$ stokastik diferansiyelini hesaplayın ve $\mathbb{E}[W_t^3]$ ile $\mathbb{E}[W_t^2]$ değerlerini bulun.

<!--en:f106d5cc-->
2. **Durağan varyans:** $X_0 = 5$ noktasından başlatılan $dX_t = -3X_t\,dt + \sqrt{3}\,dW_t$ OU sürecini ele alın. $t \to \infty$ iken limit dağılımı nedir?

<!--en:8e2ca0aa-->
3. **Güçlü ve zayıf mertebe:** Çarpımsal gürültülü bir SDE üzerinde Euler-Maruyama yönteminde adım büyüklüğü $\Delta t \to \Delta t / 4$ olarak dörtte birine indirilirse, **güçlü hata** hangi çarpanla küçülür ve **zayıf hata** hangi çarpanla küçülür?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:5b4fbf91-->
1. $\phi(x) = x^3$ ile $\phi' = 3x^2$ ve $\phi'' = 6x$ olur; dolayısıyla $d(W_t^3) = 3W_t^2\,dW_t + \frac{1}{2}(1)^2(6W_t)\,dt = 3W_t^2\,dW_t + 3W_t\,dt$ bulunur. Simetriden $\mathbb{E}[W_t^3] = 0$ olurken, $d(W_t^2) = 2W_t\,dW_t + dt \implies \mathbb{E}[W_t^2] = t$ elde edilir.

<!--en:cce96e62-->
2. $\theta = 3$ ve $g^2 = 3$ olduğundan durağan dağılım $\mathcal{N}\!\left(0, \frac{g^2}{2\theta}\right) = \mathcal{N}\!\left(0, \frac{1}{2}\right)$ olur.

<!--en:22daccd1-->
3. Güçlü hata (güçlü mertebe $1/2$) $4^{1/2} = 2\times$ oranında küçülür; zayıf hata (zayıf mertebe $1$) $4^1 = 4\times$ oranında küçülür.

<!--en:f2569b54-->
::: {.slide title="Özet: Brown Hareketi, Itô Hesabı ve SDE'ler"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:6b834c03-->
| Kavram | Matematiksel Formül | Difüzyon ve Stokastik Modellemedeki Rolü |

<!--en:da492180-->
| **Brown artışı** | $\Delta W = W_{t+\Delta t} - W_t = \sqrt{\Delta t}\,\xi$, $\xi \sim \mathcal{N}(0, 1)$ | Sonlu ve sıfırdan farklı $\operatorname{Var}(W_t) = t$ varyansına sahip biricik ölçekleme |

<!--en:1fc2436a-->
| **Karesel değişim** | $L^2$ içinde $\sum_i (\Delta W_i)^2 \to t$ $\iff (dW)^2 = dt$ | İkinci mertebeden Taylor terimlerinin $dt$ mertebesinde korunmasına yol açar |

<!--en:6c90996a-->
| **Itô integrali ve izometrisi** | $\mathbb{E}\!\left[\int_0^t H_s\,dW_s\right] = 0$, $\mathbb{E}\!\left[\left(\int_0^t H_s\,dW_s\right)^2\right] = \int_0^t \mathbb{E}[H_s^2]\,ds$ | Sol uç nokta değerlendirmesi sıfır ortalamayı korur ve varyansları hesaplar |

<!--en:99352bae-->
| **Itô lemması** | $d\phi = (\phi_t + f\phi_x + \frac{1}{2}g^2\phi_{xx})\,dt + g\phi_x\,dW$ | Stokastik zincir kuralı; $\mathbb{R}^d$ içinde $\frac{1}{2}g^2\Delta\phi$ Laplasyenini üretir |

<!--en:29b4953e-->
| **OU / VP-SDE çekirdeği** | $X_t \mid X_0 \sim \mathcal{N}(\sqrt{\bar{\alpha}_t}X_0, (1-\bar{\alpha}_t)\mathbf{I})$ ($g^2 = 2\theta$) | Tek bir Gauss çekilişinde $\mathcal{N}(\mathbf{0}, \mathbf{I})$ dağılımına kapalı formlu ileri gürültü ekleme |

<!--en:7d43962e-->
| **Euler-Maruyama** | $\hat{X}_{n+1} = \hat{X}_n + f\Delta t + g\sqrt{\Delta t}\,\xi_n$ | Güçlü mertebe $1$ (toplamsal gürültü) veya $1/2$ (çarpımsal gürültü); zayıf mertebe $1$ |
