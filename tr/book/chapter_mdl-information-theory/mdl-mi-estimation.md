<!--en:b9c1626a-->
# Karşılıklı Bilgi Tahmini

<!--en:0ace983f-->
Şimdiye kadar hesapladığımız her karşılıklı bilgi kapalı formlu bir bileşik yoğunluktan geldi. Uygulamada veriler hiçbir zaman yanlarında hazır bir yoğunlukla gelmez. Bunun yerine bize konuşulan cümlelerle dökümleri ya da arama sorgularıyla onları yanıtlayan belgeler gibi bir çiftler topluluğu verilir ve yalnızca bu örneklemlerden yola çıkarak çiftin bir üyesinin diğeri hakkında ne kadar bilgi açığa çıkardığını nicelleştirmek isteriz. Temsil öğrenmesi bunu bir adım daha ileri taşır: modelleri bu paylaşılan bilgiyi büyütecek biçimde eğiterek bizzat tahminin kendisini bir eğitim amacına dönüştürür.

<!--en:a1a90e6b-->
Tanıdık bir karşıtsal kayıp bu güçlüğü somutlaştırır. SimCLR ve CLIP gibi sistemler bir fotoğrafın rastgele iki kırpımı ya da altyazısıyla eşleştirilmiş bir görüntü gibi aynı örneğin eşleştirilmiş *görünümleri* üzerinde eğitilir. Bir görünüm verildiğinde model, InfoNCE kaybı olarak bilinen bir çapraz entropi kaybını en küçükleyerek diyelim ki $128$ adaylık bir yığın içinden gerçek eşini bulmayı öğrenir. Makaleler sıklıkla bu kaybı $\ln 128 = 4.85$ değerinden çıkarır ve aradaki farkı iki görünüm arasındaki karşılıklı bilgi olarak raporlar. Oysa görünümler gerçekte ne kadar bilgi paylaşırsa paylaşsın bu fark $4.85$ nat değerini asla aşamaz: her seferinde doğru eşini seçen bir model yalnızca $128$ adayı birbirinden ayırt edebildiğini kanıtlamıştır. Bu tür büyüklükler üzerinde hem modelleri eğittiğimiz hem de bunları ölçüm olarak yorumladığımız için gerçek bir ölçümü bir alt sınırdan ayırt etmemiz ve bir sınırın gevşeklik payını öğrenilmiş modelin hatasından ayırmamız gerekir.

<!--en:6779c040-->
Örneklemlerden karşılıklı bilgiyi tahmin etmenin iki ana yolu vardır. Doğrudan yaklaşım ya histogram kutuları içinde ya da en yakın komşu bölgeleri içinde örnekleri sayar; düşük boyutlu değişkenler arasındaki küçük bilgi miktarları için iyi çalışır ama vektörlerde çöker. İkinci yaklaşım bilinmeyen yoğunlukların yerine, ortaya çıkan beklenti $I(X; Y)$ üzerinde bir alt sınır olacak biçimde kurgulanmış öğrenilmiş bir model koyar ve ardından bu sınırı en büyükler. Bu bölümün geri kalanı iki temel sonuç üzerine oturur: dağılımsal varsayımlar olmadan herhangi bir tahmin edicinin neyi garanti edebileceğine ilişkin temel sınır (:numref:`subsec_mdl-mi-distribution-free`) ve logaritmik tavanıyla birlikte InfoNCE kaybının arkasındaki değişimsel sınır (:numref:`sec_mdl-infonce`).

<!--en:c6e8ed9c-->
## Bilgisi Bilinen Çift

<!--en:4c163f0c-->
Bir tahmin ediciyi adil biçimde değerlendirmek için tam karşılıklı bilgisini halihazırda bildiğimiz bir kıyas testine ihtiyacımız vardır. Bu bölüm boyunca :numref:`subsec_mdl-mi-gaussian` içindeki $\rho$ korelasyonlu standart iki değişkenli Gauss çiftini kullanıyoruz; bu çift şu kadar bilgi paylaşır:

<!--en:e6dcafb0-->
nat: $\rho = 0.9$ değerinde $0.83$ nat ve $\rho = 0.99$ değerinde $1.96$ nat. Bu bölümdeki tüm logaritmalar doğal logaritmadır.

<!--en:77ddf4be-->
Türeteceğimiz değişimsel sınırlar, belirli bir $(x, y)$ çiftinin bileşik dağılım altında bağımsızlık durumuna kıyasla ne kadar daha olası olduğunu ölçen $\textrm{pmi}(x, y) = \log \frac{p(x, y)}{p(x)\,p(y)}$ *noktasal karşılıklı bilgisine* (:numref:`subsec_mdl-pmi`) dayanır. Standart Gauss çiftimiz için noktasal karşılıklı bilgi yalın bir karesel fonksiyondur:

<!--en:8d2cdde1-->
Bu tanımdan iki özdeşlik anında çıkar. Birincisi, bileşik dağılımdan çekilen çiftler üzerinde $\textrm{pmi}(x, y)$ ortalamasını almak $I(X; Y)$ değerini verir. İkincisi, $p(x)\,p(y)\,e^{\textrm{pmi}(x, y)} = p(x, y)$ integrali $1$ değerine eşit olduğundan $x$ ve $y$ değişkenlerinin *bağımsız* çekilişleri üzerinde $e^{\textrm{pmi}(x, y)}$ üstelinin ortalamasını almak $1$ verir. Her iki özdeşliği de örneklemler üzerinde doğrulayalım. İkinci özdeşlik için her $x$ değerini dizideki bir sonraki örneğin $y$ değeriyle eşleştirerek bağımlılığı kırıyoruz. Bunlara *uyuşmayan çiftler* adını veriyoruz; her biri $P_X \otimes P_Y$ çarpımından bağımsız bir çekiliştir ve bir sınır bağımsız çiftler gerektirdiği her seferde bu basit hileyi yeniden kullanacağız.

<!--en:c80783c2-->
Her iki örneklem ortalaması da kuramsal değerleriyle yaklaşık $0.01$ hata payı içinde eşleşir. Bu bölümdeki her değişimsel sınır bu iki özdeşlik üzerine kuruludur ve istatistiksel baş ağrılarımızın neredeyse tamamına yol açacak olan ikincisidir. $\rho = 0.9$ değerinde $e^{\textrm{pmi}}$ uslu davranır: bağımsız çiftler üzerindeki varyansı $e^{2I} - 1$ olup (Alıştırma :exref:`ex_mdl-mi-estimation-heavy-tails`) burada yalnızca $4.3$ düzeyindedir. Oysa $I = 6$ olduğunda bu varyans $160{,}000$ değerine patlar ve aynı $200{,}000$ örneklemli ortalamayı yaklaşık $0.9$ kadar belirsiz bırakır.

<!--en:aa1c96a6-->
## Parametrik Olmayan Tahmin

<!--en:111673c8-->
Veriden bir olasılık dağılımını tahmin etmenin en doğrudan yolu uzayın her bölgesine kaç örneğin düştüğünü saymaktır. Temel tasarım kararı bu bölgelerin nasıl tanımlanacağıdır. En yalın seçimle, sabit bir ızgarayla başlıyoruz.

<!--en:0ffd3d7a-->
### Histogramlar

<!--en:77f76b15-->
Histogram tahmin edicisi her değişkenin değer aralığını eşit genişlikte $b$ alt aralığa böler, $b \times b$ hücrenin her birine kaç örneğin düştüğünü sayar ve elde edilen deneysel frekansları ayrık karşılıklı bilgi formülünde yerine koyar. Yalınlığına karşın bu tahmin edici zıt yönlere iten iki rakip yanlılıktan muzdariptir.

<!--en:ef3cbfa1-->
İlk yanlılık tahmini *aşağı* çeker. Sürekli bir değeri kutu diziniyle değiştirmek $X$ üzerine deterministik bir fonksiyon uygular ve veri işleme eşitsizliği (:numref:`subsec_mdl-dpi`) gereği $X$ değişkeninin herhangi bir fonksiyonu $Y$ ile en fazla bizzat $X$ kadar bilgi paylaşır. Dolayısıyla kutulama bilgiyi yalnızca yok edebilir ve bağımlılık bir kutudan daha dar olduğunda kayıp çok ağırlaşır. Örneğin $\rho = 0.99$ değerinde $x$ verildiğinde $y$ değişkeninin koşullu standart sapması $\sqrt{1 - \rho^2} = 0.14$ olur. Yaklaşık $[-4.5, 4.5]$ aralığına yayılan bir örneklemi $10$ kutuya bölmek, koşullu yayılımdan altı kattan daha geniş olan $0.9$ genişliğinde hücreler üretir.

<!--en:f061c66c-->
İkinci yanlılık ise tahmini *yukarı* çeker. Yerine koyma tahmini, deneysel ortak tablo ile satır ve sütun marjinallerinin çarpımı arasındaki KL ıraksamasıdır. Bu nedenle her zaman negatif olmayandır ve yalnızca tablo tam olarak çarpanlarına ayrıldığında sıfıra eşit çıkar. $X$ ve $Y$ bütünüyle bağımsız olduğunda bile rastgele örnekleme dalgalanmaları tam çarpanlara ayrılmayı engeller; böylece gürültü bağımlılık kılığına bürünür. Her hücre ne kadar az örnek içerirse bu yukarı yönlü yanlılık o kadar kötüleşir.

<!--en:4f6eff78-->
Bu iki hatanın üstüne bir de histogramın sert bir tavanı vardır. Tahmini kutulanmış $X$ değişkeninin entropisini aşamaz ve $b$ kutu en fazla $\log b$ nat taşıyabilir: $X$ ile $Y$ birbirine ne kadar sıkı bağlı olursa olsun on kutu için yalnızca $2.30$ nat. Bu bölümdeki her tahmin edicide bu tavanın bir biçimiyle karşılaşacağız: hiçbir yöntem ayırt edebildiği durum sayısının logaritmasından daha fazla bilgi raporlayamaz.

<!--en:d168df66-->
Bu tahmin ediciyi `binned_mi` olarak gerçekleştirelim ve $b = 10$, $40$ ve $160$ kullanarak dört dağılımdan çekilen $200{,}000$ örnek üzerinde sınayalım: bağımsız bir çift, $\rho = 0.9$ ve $\rho = 0.99$ düzeyindeki Gauss çifti ve doğrusal korelasyonu sıfır olduğu halde $1.141$ nat paylaşan :numref:`sec_mdl-mi-nonlinear-correlation` içindeki $Y = X^2 + 0.3\,\epsilon$ parabolik çifti.

<!--en:f1c6851c-->
Her iki yanlılık da tabloda açıkça görülür. $b = 10$ ile her bağımlı çift düşük okunur: $\rho = 0.9$ için $0.83$ nat yerine kabaca $0.6$, $\rho = 0.99$ ve parabol için ise gerçek değerin yalnızca yaklaşık yarısı. $b = 160$ ile bağımsız çifte yüzde birkaç nat yazılır ve $\rho = 0.9$ çifti gerçek değerini aşar ki kaba kutulamanın tek başına asla yol açamayacağı bir durumdur bu. $\rho = 0.99$ ve $b = 160$ seçiminde tahmin gerçek değerin yaklaşık $0.01$ yakınına düşer, ancak bu yalnızca zıt yönlü hataların şans eseri birbirini götürmesiyle olur; hemen üstündeki satır aynı ızgaranın hedefi aştığını gösterir. Gerçek değer bilinmediğinde tablodaki hiçbir şey hangi sütuna güveneceğimizi söylemez.

<!--en:5b2eec4f-->
Üçüncü bir zayıflık koordinatlara duyarlılıktır. Değişkenlerden herhangi birine tersinir bir dönüşüm uygulamak karşılıklı bilgiyi değiştirmez (:numref:`sec_mdl-mi-nonlinear-correlation`), ancak sabit genişlikli bir ızgarayı çarpıtır. $\rho = 0.9$ düzeyindeki Gauss çiftinde $x$ yerine $x^3$ koyduğumuzu varsayalım. $200{,}000$ standart normal çekilişin en büyüğü $\pm 4.5$ civarındadır, dolayısıyla $x^3$ kabaca $\pm 90$ aralığına yayılır. Eşit genişlikli $40$ kutunun her biri yaklaşık $4.5$ genişliğinde olur ve örneklerin yaklaşık onda dokuzunu sıfır etrafındaki iki veya üç kutuya sıkıştırır. Temiz bir çözüm *sıra değerlerini*, yani her değerin sıralanmış örneklemdeki konumunu kutulamaktır. Kesin artan her dönüşüm sıraları korur ve her sıra kutusu kendiliğinden aynı sayıda örnek tutar.

<!--en:e15191d0-->
Gerçek karşılıklı bilgi $0.830$ nat olarak kaldığı halde $x$ değişkeninin küpünü almak doğrusal korelasyonu $0.90$ düzeyinden yaklaşık $0.7$ düzeyine düşürür ve ham histogram tahminini (tam değeri kutu aralığını belirleyen birkaç uç çekilişe bağlı olarak) $0.3$ ile $0.5$ nat arasına indirir. Sıra değerlerini kutulamak ise $x$ ve $x^3$ için basamağı basamağına aynı tahmini verir ve gerçek değerin $0.02$ nat komşuluğunda kalır.

<!--en:34cd3a71-->
Sıra değerleri koordinat sorununu çözer, ancak yüksek boyutta histogramları hiçbir şey kurtaramaz. Beş boyutlu bir vektör çifti on boyutlu bir ızgara gerektirir; her eksene yalnızca on kutu koymak $10^{10}$ hücre yaratır ve gerçekçi herhangi bir örneklem büyüklüğünde bunların neredeyse tamamı boş kalır. Vektörlerle başa çıkabilmek için tahmin edicinin çözünürlüğü bizzat verinin belirlemesine izin vermesi, örneklerin yoğun olduğu yerlerde küçük, seyrek olduğu yerlerde ise daha geniş bölgeler kullanması gerekir.

<!--en:c4a1534a-->
### KSG Tahmin Edicisi

<!--en:8408982f-->
KSG olarak bilinen :citet:`Kraskov.Stogbauer.Grassberger.2004` tahmin edicisi, sabit histogram hücrelerini her veri noktasının etrafındaki uyarlamalı en yakın komşu bölgeleriyle değiştirir. Düşük boyutlu değişken çiftleri için standart parametrik olmayan araçtır. (İlk okumada bu alt bölüm ve bir sonraki alt bölüm atlanabilir.)

<!--en:1c50fbb2-->
KSG uzaklıkları en büyük koordinat farkıyla (Chebyshev ya da $\ell_\infty$ uzaklığıyla) ölçer; böylece $r$ yarıçaplı bir yuvarlak iki boyutta bir kare, daha yüksek boyutlarda ise bir hiperküp olur. Her $i$ örneklem noktasının etrafında ortak $(x, y)$ uzayında onun $m$. en yakın komşusuna ulaşan en küçük kutuyu çizeriz ve bu kutunun yarı genişliğini $r_i$ ile gösteririz. Kuruluşu gereği bu kutu $n$ örneğin $m/n$ kadarlık kesrini içererek $(x_i, y_i)$ yakınındaki bileşik olasılık kütlesinin yerel bir tahminini verir.

<!--en:2b1e5db2-->
Ardından iki marjinal olasılığı bire bir aynı $r_i$ ölçeğinde ölçeriz. $|x - x_i| < r_i$ dikey şeridinin kesin olarak içine düşen diğer örneklerin sayısına $n_x^{(i)}$, $|y - y_i| < r_i$ yatay şeridinin kesin olarak içine düşenlerin sayısına ise $n_y^{(i)}$ diyelim. Ham sayımların olasılık yoğunluklarının yerini tutmasını sağlayan şey aynı $r_i$ yarı genişliğini paylaşmalarıdır: yoğunluklar kutu boyunca kabaca sabitse kutu yaklaşık $p(x_i, y_i)\,(2r_i)^2$ olasılık kütlesi tutarken iki şerit yaklaşık $p(x_i)\,2r_i$ ve $p(y_i)\,2r_i$ tutar. Kutu kesrini iki şerit kesrinin çarpımına böldüğümüzde $2r_i$ geometrik çarpanları sadeleşir. Logaritma almak yalnızca saymayla hesaplanan noktasal karşılıklı bilginin yerel bir tahminini üretir. :numref:`fig_mdl-ksg-box` tek bir noktadaki bu üç sayımı gösterir.

<!--en:f3bf2455-->
![$m = 3$ ile tek bir $i$ örneklem noktasındaki (yıldız) KSG sayımı. Yarı genişliği $r_i$ olan kutu ortak düzlemdeki üçüncü en yakın komşuya ulaşırken (sol kenarındaki halka; yatay şeritte yer alır ve yalnızca $n_y^{(i)}$ sayımına katılır), iki komşu kesin olarak içeride kalır. Aynı yarı genişlikteki dikey şerit diğer $n_x^{(i)}$ örneği, yatay şerit ise $n_y^{(i)}$ örneği tutar (mavi ve yeşil noktalar yalnızca tek bir şeritte yer alır). Tahmin edicinin her terimi sayımlardan hesaplanan bir noktasal karşılıklı bilgi olarak yaklaşık $\log\frac{m/n}{(n_x/n)(n_y/n)}$ değerindedir.](../img/mdl-it-ksg-box.svg)

<!--en:2c7c3f99-->
Bu yerel log-oranların tüm $n$ nokta üzerinden ortalamasını almak, tek bir sonlu örneklem düzeltmesiyle $I(X; Y)$ değerini tahmin eder. Küçük bir sayımın logaritmasını almak log-olasılığın yanlı bir tahminidir: $n - 1$ komşudan $m$. komşuya ulaşan kutu için beklenen log-olasılık kütlesi, $\psi = (\log \Gamma)'$ digama fonksiyonu olmak üzere $\log(m/n)$ yerine $\mathbb{E}[\log p] = \psi(m) - \psi(n)$ değeridir (türetimi atlıyoruz). Logaritmaları $\psi$ ile değiştirmek KSG tahmin edicisini verir:

<!--en:9cf5b418-->
Büyük $j$ için $\psi(j) \approx \log j$ olduğundan her toplanan terim yaklaşık $\log\frac{m\,n}{n_x^{(i)}\, n_y^{(i)}}$ olup kutu kesrinin şerit kesirleri çarpımına olan yerel log-oranıyla eşleşir. Şerit terimlerinin içindeki $+1$ onları kutuyla hizalar: $\psi(m)$ sınırı $m$. komşusundan geçen bir kutuya karşılık geldiğinden, kesin olarak içinde $n_x^{(i)}$ nokta barındıran bir şerit sanki sınırı $(n_x^{(i)} + 1)$. noktadan geçiyormuş gibi ele alınır. Her iki şerit sayımı da kesin eşitsizlik kullanır ve $i$ noktasının kendisini dışarıda bırakır; bu nedenle tam şerit sınırının üzerinde yatan bir komşu sayılmaz. Her $r_i$ yarıçapı yerel örneklem yoğunluğuna kendiliğinden uyum sağladığından ayarlanacak bir kutu genişliği ya da çekirdek bant genişliği yoktur.

<!--en:01189a36-->
`cdist` kullanarak $x$ ve $y$ koordinatlarındaki $n \times n$ boyutlu Chebyshev uzaklık matrislerinden ve ortak uzaklık için eleman bazlı maksimumlarını alarak tüm komşu sayılarını tek seferde hesaplayabiliriz.

<!--en:8cec3862-->
:eqref:`eq_mdl-ksg` içindeki her terim yalnızca komşu sayılarına bağlı olduğundan salt sayma işlemi KSG'nin raporlayabileceği değere sert bir tavan koyar.

<!--en:33689d70-->
**Önerme (KSG'nin örneklem büyüklüğü tavanı).** *Aynı noktadan ölçülen hiçbir iki ortak uzaklığın birbirine eşit olmadığı $n$ noktalı herhangi bir örneklem için,*

<!--en:fbaff4ae-->
*ve $Y = X$ olduğunda eşitlik sağlanır.*

<!--en:3d497165-->
**İspat.** Uzaklık çakışması olmadığında tam olarak $m - 1$ örnek $i$ noktasına onun $m$. komşusundan kesin olarak daha yakındır. Ortak Chebyshev uzaklığı iki koordinat uzaklığının büyüğü olduğundan bu $m - 1$ noktanın her biri hem $|x_j - x_i| < r_i$ hem de $|y_j - y_i| < r_i$ sağlar, yani her iki şeritte de yer alır: $n_x^{(i)} \geq m - 1$ ve $n_y^{(i)} \geq m - 1$ olur. $\psi$ kesin artan olduğundan her terim en fazla $\psi(m) + \psi(n) - 2\psi(m) = \psi(n) - \psi(m)$ değerini alır. $Y = X$ olduğunda ortak ve marjinal uzaklıklar çakışır; böylece her iki şerit de yalnızca kutunun kesin olarak içindeki $m - 1$ noktayı içerir ve her terim sınıra ulaşır. $\blacksquare$

<!--en:89f60418-->
$n = 2{,}000$ ve $m = 5$ için bu tavan $\log(n/m) = 5.99$ değerine yakın olan $\psi(2000) - \psi(5) = 6.09$ nattır. Gerçek karşılıklı bilginin sonsuz olduğu sürekli $X$ ile $Y = X$ durumunda bile KSG $6.1$ nat raporlar ve örneklem büyüklüğünü iki katına çıkarmak bu tavanı yalnızca yaklaşık $\log 2$ yükseltir. Burada kutuların yerini uyarlamalı komşulukların aldığı histogramın $\log b$ tavanını yeniden görüyoruz: komşu sayan bir tahmin edici en fazla örneklemin elverdiği ayrık komşuluk sayısının, yani kabaca $n/m$ oranının logaritmasını raporlayabilir.

<!--en:d60936b0-->
### Yüksek Boyutta KSG

<!--en:93054143-->
Ne yazık ki yüksek boyutlarda KSG geometrik bir nedenden ötürü örneklem büyüklüğü tavanının çok altında çöker. Her biri $\rho = 0.9$ olan Gauss çiftimizin $d$ bağımsız kopyasını ele alalım; böylece $X$ ve $Y$ birer $d$ boyutlu vektör olur. Log-yoğunluk oranı $d$ bağımsız terimin toplamına ayrıştığından karşılıklı bilgi bağımsız koordinatlar boyunca toplamsaldır ve gerçek değeri $d \times 0.83$ nat yapar.

<!--en:cbeebe65-->
KSG ortak ve marjinal yoğunlukların her komşu kutusu boyunca neredeyse sabit olmasına dayanır; boyut büyüdükçe çöken varsayım budur. $n = 2{,}000$ ve $m = 5$ ile her kutu örneklemin $m/n = 0.0025$ kadarlık kesrini yakalar. Noktalar $2d$ boyuta tekdüze yayılmış olsaydı böyle bir kutu her eksen boyunca veri genişliğinin $(m/n)^{1/(2d)}$ kesrini kaplardı: $d = 1$ için $0.05$ iken $d = 4$ için $0.47$ ve $d = 16$ için $0.83$ değerine sıçrar. Oysa bağımlılık $y = \rho x$ etrafındaki ince bir kuşakta yaşar: $x$ verildiğinde $y$ vektörünün her koordinatı $\sqrt{1 - \rho^2} = 0.44$ standart sapmaya, yani örneklemin (yaklaşık $-3.3$ ile $3.3$ arasındaki) toplam açıklığının kabaca $0.07$ kadarına sahiptir. Bu kuşaktan katbekat geniş bir kutu tıpkı aşırı kaba bir histogram kutusu gibi bağımlılığı bulandırır. Tavan değerine ulaşan $Y = X$ durumuyla birlikte hem tahmini hem de ortalama şerit sayımını kaydederek $d = 1, 2, 4, 8, 16$ için $2{,}000$ örnek üzerinde KSG çalıştıralım.

<!--en:ab61d4da-->
Bir ve iki boyutta KSG gerçek değerin yaklaşık $0.1$ nat yakınında kalır. $d = 4$ düzeyine gelindiğinde gerçek $3.3$ değerine karşılık kabaca $2.5$ nata düşerek neredeyse bir tam nat aşağıda kalır. Bundan sonra duraksar: gerçek karşılıklı bilgi $6.6$ değerinden $13.3$ değerine iki katına çıkarken KSG hem $d = 8$ hem de $d = 16$ için $3$ natın hemen altında değer raporlar. Burada onu durduran şeyin örneklem büyüklüğü tavanı olmadığına dikkat edin; çünkü $3$ nat, $Y = X$ için yazdırılan $6.1$ natlık tavanın yarısından bile küçüktür.

<!--en:f70f0c6d-->
Ortalama şerit sayımları tahminin neden duraksadığını açığa çıkarır. Her terim yaklaşık $\log\frac{m\,n}{n_x n_y}$ olduğundan tahmin ancak marjinal şeritler boşaldıkça tırmanabilir. Şeritler $d = 1$ için yaklaşık $70$ noktadan $d = 4$ için yaklaşık $31$ noktaya düşer ve ardından $26$ yakınında düzleşir. Kutuları $d = 16$ boyutunda da $d = 1$ boyutundaki kadar yerel tutmak için $m/n = 0.05^{32}$ olması, yani yaklaşık $10^{42}$ noktalık bir örneklem gerekirdi. Yerel komşulukları korumak için gereken örneklem büyüklüğü boyutla üstel olarak büyür.

<!--en:6409dd96-->
### Dağılımdan Bağımsız Tahminin Sınırları

<!--en:847d5a74-->
Belki daha zeki bir tahmin edici bu darboğazı aşabilirdi. Bu umudu sınamak için tam bir ölçümden daha zayıf bir şey, bir *alt sınır* isteyelim. Açıkçası $(X, Y)$ çiftinin *her dağılımı için* en az $0.95$ olasılıkla $B \leq I(X; Y)$ sağlayan $n$ örneklemli bir $B$ fonksiyonu arıyoruz. ($1/2$ üzerindeki herhangi bir güven düzeyi de aynı işi görür.) İki görünümün büyük miktarda bilgi paylaştığından emin olmak istediğimiz için temsil öğrenmesinin aradığı şey de alt sınırlardır.

<!--en:abefb29f-->
Mümkün olan en basit durum temel engeli şimdiden ortaya koyar. Ayrık bir $X$ değişkeni için $Y = X$ koyalım; böylece $I(X; Y) = H(X)$ olur. Tahmin edici ayrık sembolleri yerleşik bir metriği veya sıralaması olmayan keyfi etiketler olarak ele alıyorsa *hangi* sembollerin göründüğünden yararlanamaz. Denetleyebileceği tek şey tekrar örüntüsüdür: kaç farklı değerin bir kez, kaçının iki kez göründüğü vb. Bu özete örneklemin *tipi* denir ve $B$ fonksiyonunun yalnızca buna bağlı olduğunu varsayıyoruz. Asıl işi üçüncü adımın yaptığı dört kısa adım sınırı kurar:

<!--en:c712b58c-->
1. $X$, $M$ sembol üzerinde tekdüze dağılımlı olsun ve $n$ örnek çekilsin. Herhangi bir çekiliş çifti $1/M$ olasılıkla çakışır; dolayısıyla birleşim sınırı gereği $n(n-1)/2$ çiftten *en az birinin* çakışma olasılığı en fazla $n(n-1)/(2M)$ olur.

<!--en:874ebf9a-->
1. $0.95$ güvencesini entropisi $2 \log n$ olan $M = n^2$ sembol üzerindeki tekdüze dağılıma uygulayın: *bu* dağılımdan çekilen bir örneklem üzerinde en az $0.95$ olasılıkla $B \leq 2 \log n$ sağlanır.

<!--en:f6b84371-->
1. Birinci adım uyarınca $M = n^2$ sembolden çekilen $n$ büyüklüğündeki bir örneklem $\tfrac{1}{2}$ değerinden büyük olasılıkla birbirinden farklı $n$ değerden oluşur. Olasılıkları toplamı $1$ sayısını aşan iki olay kesişmek zorunda olduğundan üzerinde $B \leq 2 \log n$ sağlanan tüm elemanları farklı en az bir örneklem vardır.

<!--en:8dce8dad-->
1. Birbirinden farklı $n$ değerden oluşan her örneklem bire bir aynı tipe sahiptir; bu nedenle gerçekte hangi dağılım üretmiş olursa olsun $B$ fonksiyonu tüm elemanları farklı *her* örneklemde aynı değeri (en fazla $2 \log n$) döndürmek zorundadır.

<!--en:a4b70352-->
Şimdi bu sınırı entropisi $256 \ln 2 = 177$ nat olan $M = 2^{256}$ sembol üzerindeki tekdüze dağılımda sınayalım. $n = 10^6$ örnekle tüm çekilişler en az $1 - 4.3 \times 10^{-66}$ olasılıkla birbirinden farklıdır ve o örneklem üzerinde $B$ en fazla $2 \log 10^6 = 27.6$ nat belgeleyebilir. Bir milyon örnek $177$ natı garanti edemez; hatta $30$ natı bile garanti edemez. Alıştırma :exref:`ex_mdl-mutual-information-entropy-bounds-samples` sabiti keskinleştirir ve kaç örnek gerekeceğini sorar.

<!--en:a2269804-->
:citet:`McAllester.Stratos.2020` tahmin ediciyi yalnızca örneklem tipine bağlı kalmakla kısıtlamadan genel teoremi ispatlamıştır:

<!--en:ef794072-->
> **Teorem (McAllester-Stratos, gayriresmî ifade).** $n$ örneklemden sabit güvenle geçerli olan $I(X; Y)$ üzerindeki dağılımdan bağımsız her alt sınır
> $O(\log n)$ mertebesindedir.

<!--en:cf8b4c36-->
Bu engelin arkasında karşılıklı bilginin değişmezliği yatar. $X$ veya $Y$ değişkeninin herhangi bir tersinir yeniden etiketlemesi $I(X; Y)$ değerini değiştirmediğinden (:numref:`sec_mdl-mi-nonlinear-correlation`), koordinatlar hakkında hiçbir varsayım yapmayan bir tahmin edici olası her yeniden etiketleme altında tutarlı davranmak zorundadır ve geriye çalışabileceği tek şey olarak tekrar örüntüsü kalır. $O(\log n)$ duvarını aşmak için tahmin edicinin veri hakkında bir varsayımda bulunması gerekir. KSG koordinat uzaklıklarının anlamlı ve yoğunlukların düzgün olduğunu varsayarak sonlu örneklem güvencesi bulunmayan bir tahmin üretir. :numref:`sec_mdl-mi-variational-bounds` içindeki değişimsel sınırlar $\log n$ üzerinde sayılar raporlayabilir; :numref:`subsec_mdl-exact-critics` içinde bunu yaptıklarında onlara gerçekte ne kadar güvenebileceğimizi göreceğiz.

<!--en:94492634-->
### Sıkıştırma Evresi Tartışması

<!--en:b5fd2fab-->
Az önce gördüğümüz iki kısıt, yani koordinata bağımlı histogramlar ve logaritmik örneklem tavanı derin öğrenmedeki ünlü bir tartışmaya ışık tutar. :citet:`Shwartz-Ziv.Tishby.2017`, $12$ bitlik $4{,}096$ ikili örüntü üzerinde küçük bir sınıflandırıcı eğitti, eğitim boyunca her $Z$ gizli katmanının aktivasyonlarını kutuladı ve $X$ girdisi ile $Y$ etiketi için $I(X; Z)$ ile $I(Y; Z)$ tahminlerini çizdi. Her iki büyüklüğün birlikte yükseldiği kısa bir *uyum* evresinin ardından $I(Y; Z)$ yüksek kalırken $I(X; Z)$ değerinin düştüğü uzun bir *sıkıştırma* evresi gözlemlediler ve derin ağların neden genelleme yaptığını bu sıkıştırmanın açıkladığını öne sürdüler. Daha sonra :citet:`Saxe.Bansal.Dapello.ea.2018`, ReLU ağları da aynı derecede iyi genelleme yaptığı halde bu sıkıştırma evresinin $\tanh$ gibi doyuma ulaşan aktivasyonlarla ortaya çıktığını, ReLU aktivasyonlarıyla ise ortadan kaybolduğunu gösterdi.

<!--en:4c37c980-->
Histogram gerçekte neyi ölçüyordu? Deterministik bir ağda kutulanmış $Z_{\textrm{bin}}$ aktivasyonu $X$ girdisinin deterministik bir fonksiyonudur. Sonuç olarak $H(Z_{\textrm{bin}} \mid X) = 0$ olur ve kutulanmış tahmin yalnızca kutulanmış aktivasyonların entropisi olan $I(X; Z_{\textrm{bin}}) = H(Z_{\textrm{bin}})$ değerine sadeleşir. Bu büyüklük girdi sayısının logaritmasını, yani $\ln 4096 = 8.3$ natı asla aşamaz ve eğitim doyuma ulaşan $\tanh$ birimlerini $\pm 1$ yakınındaki iki dış kutuya sürdüğünde tam olarak yaşandığı üzere farklı girdiler aynı histogram hücresine çöktüğü her seferde düşer. Gerçek $I(X; Z)$ karşılıklı bilgisinin kendisi ise yerinden hiç oynamaz: farklı girdiler farklı aktivasyonlar ürettiği sürece sonlu bir girdi kümesi için $I(X; Z) = H(X)$, sürekli girdiler için ise $I(X; Z)$ sonsuzdur (:numref:`subsec_mdl-mi-gaussian`). Çizilen eğriler ağın gerçek karşılıklı bilgisini değil, aktivasyonların sabit kutular üzerinde nasıl kümelendiğini, yani tahmin edicinin bir özelliğini izler (Alıştırma :exref:`ex_mdl-mutual-information-compression-phase`).

<!--en:428685aa-->
## Değişimsel Alt Sınırlar

<!--en:a3930210-->
Sayma yöntemleri yüksek boyutlarda büyük karşılıklı bilgiyi ölçemediğinden değişimsel yöntemler hedefi değiştirir. $\log\frac{p(x, y)}{p(x)\,p(y)}$ içindeki bilinmeyen yoğunlukları doğrudan tahmin etmek yerine, yardımcı model ne kadar kusurlu olursa olsun beklenen puanı $I(X; Y)$ üzerinde garantili bir *alt sınır* olacak biçimde kurgulanmış yardımcı bir model tanımlarız. Bu beklentiyi en büyüklemek üzere modeli eğitmek $I(X; Y)$ değerini hiç aşmadan sınırı sıkılaştırır. Böylece tahmin problemi bir optimizasyon problemine dönüşür. Çıktısı birbirinden ayrı iki hata kaynağı taşır: optimal modelin gerisinde kalabilen yardımcı modelden gelen yaklaşıklık hatası ve anakütle beklentilerini sonlu yığın ortalamalarıyla değiştirmek zorunda kalmamızdan doğan örnekleme hatası.

<!--en:7f574edb-->
:citet:`Poole.Oord.Alemi.ea.2019` tarafından tek bir çerçevede birleştirilen dört değişimsel sınırı sırayla inceliyoruz. İlki normalleştirilmiş bir kod çözücü kullanır (Barber-Agakov). Sonraki ikisi normalleştirilmemiş bir puanlama fonksiyonu kullanarak Donsker-Varadhan (DV) sınırını ve Nguyen, Wainwright ve Jordan (NWJ) sınırını verir. Dördüncüsü olan InfoNCE kendi bölümünü hak edecek kadar önemlidir. Her ispat tek bir araca, bir KL ıraksamasının her zaman negatif olmadığını söyleyen Gibbs eşitsizliğine (:numref:`sec_mdl-information_theory`) dayanır.

<!--en:add03a2d-->
### Barber-Agakov Sınırı

<!--en:1f196e36-->
En yalın değişimsel sınır bilinmeyen $p(x \mid y)$ sonsalını hesaplanabilir bir $q(x \mid y)$ modeliyle değiştirir.

<!--en:b175d34a-->
**Önerme (Barber-Agakov sınırı).** *Herhangi bir $q(x \mid y)$ koşullu yoğunluğu için,*

<!--en:5e9dca84-->
*ve eşitlik ancak ve ancak $q(x \mid y) = p(x \mid y)$ olduğunda sağlanır. Sürekli $X$ için $H(X)$ yerini $h(X)$ diferansiyel entropisi alır.*

<!--en:70e5b252-->
**İspat.** $I(X; Y) = H(X) - H(X \mid Y)$ özdeşliğinden başlayarak :eqref:`eq_mdl-ba_bound` sağ tarafını çıkarıyoruz:

<!--en:4442bf1c-->
Eşitsizlik, her $y$ için uygulanan ve $P_Y$ üzerinden ortalaması alınan Gibbs eşitsizliğinden çıkar. Eşitlik ancak ve ancak her $y$ için KL ıraksaması sıfırlandığında, yani $q(x \mid y) = p(x \mid y)$ olduğunda sağlanır. $\blacksquare$

<!--en:19a47021-->
Barber-Agakov sınırı :cite:`Barber.Agakov.2003` bir kodlayıcı-kod çözücü çiftine bilgi teorisi açısından bir yorum kazandırır: bir $q(x \mid y)$ kod çözücüsü $Y$'den $X$ değişkenini düşük çapraz entropiyle yeniden yapılandırabiliyorsa $X$ ve $Y$ büyük miktarda bilgi paylaşıyor olmalıdır. Pratik kısıtı genellikle bilinmeyen $H(X)$ terimidir. Neyse ki $H(X)$ değeri $q$ modeline bağlı değildir; dolayısıyla sınırı $q$ üzerinde *en büyüklemek* onu bilmeyi hiç gerektirmez. $H(X) = -\mathbb{E}[\log p(x)]$ yazmak eşdeğer oran biçimi olan $I(X; Y) \geq \mathbb{E}\left[\log \left(q(x \mid y)/p(x)\right)\right]$ ifadesini verir ki bu da InfoNCE sınırını ispatlamanın kilit adımı olacaktır.

<!--en:97f2d977-->
Bu bölüm boyunca bir modelin kendi sınır değerini *belgelediğini* söylüyoruz. Bu belgelemenin anakütle beklentileri düzeyinde geçerli olduğunu unutmayın; sonlu bir yığın ortalaması belgelenen değeri yalnızca tahmin eder ve onun üstünde ya da altında dalgalanabilir.

<!--en:e4dd48ee-->
Standart bir sınıflandırıcı tanıdık bir özel durumdur. Karşılıklı bilginin simetrisi gereği $X$ ile $Y$ değişkenlerinin yerini değiştirebilir ve bir $q(y \mid x)$ sınıflandırıcısını etiketin kod çözücüsü olarak ele alabiliriz. Bu işlem :numref:`subsec_mdl-loss-certificate` içindeki kayıp belgesini geri kazandırır: dengeli $k$ sınıf ve ayrılmış küme çapraz entropisi $L$ için $I(X; Y) \geq \log k - L$ sağlanır. $L \geq 0$ olduğundan $10$ sınıflı bir sınıflandırıcı hiçbir zaman $\ln 10 = 2.30$ nattan fazlasını belgeleyemez. InfoNCE bire bir aynı biçimi alacaktır.

<!--en:d131eb52-->
Gauss çiftimiz uyuşmayan bir kod çözücünün ne kadar bilgi kaybedebileceğini gösterir. Bir tahmin ediciyi yalnızca karesel hatayla eğitmek birim varyanslı bir $q(x \mid y) = \mathcal{N}(x; a y, 1)$ Gauss kod çözücüsüne karşılık gelir. $h(X) = \tfrac{1}{2}\log(2\pi e)$ olduğundan Barber-Agakov sınırı $\tfrac{1}{2} - \tfrac{1}{2}\mathbb{E}[(X - aY)^2] = \tfrac{1}{2} - \tfrac{1}{2}(1 - 2a\rho + a^2)$ değerini alır ve $a = \rho$ noktasında $\rho^2/2$ değeriyle zirve yapar. $\rho = 0.9$ olduğunda bu kod çözücü gerçek $0.83$ natın yalnızca $0.41$ natını belgeler ve $\rho$ sayısı $1$ değerine ne kadar yaklaşırsa yaklaşsın hiçbir zaman $\tfrac{1}{2}$ nattan fazlasını belgeleyemez. Eksik kalan bilgi, kod çözücünün varyansını gerçek $1 - \rho^2$ koşullu varyansıyla eşleştirmek yerine $1$ değerinde sabitlemenin cezasıdır (Alıştırma :exref:`ex_mdl-mutual-information-ba-gaussian-decoder`).

<!--en:fb24f022-->
### Donsker-Varadhan Sınırı

<!--en:7abcc768-->
İkinci sınırımız Barber-Agakov sınırının her iki gereksinimini de ortadan kaldırır: ne $H(X)$ değerine ne de normalleştirilmiş bir $q$ yoğunluğuna ihtiyaç duyar. Karşılıklı bilgi bileşik dağılımdan marjinallerin çarpımına olan KL ıraksaması olduğundan (:numref:`sec_mdl-mutual-information`), KL ıraksaması üzerindeki her alt sınır $I(X; Y)$ değerini de anında sınırlar. Donsker-Varadhan sınırı bunu hiçbir normalleştirme kısıtı bulunmayan ve (:numref:`sec_mdl-f-gan-dual` içinde olduğu gibi) *eleştirmen* adı verilen keyfi bir $T$ puanlama fonksiyonuyla başarır.

<!--en:84d548f5-->
**Önerme (Donsker-Varadhan sınırı).** *$P$ ve $Q$ dağılımları ile $\mathbb{E}_P[T]$ beklentisi tanımlı ve $\mathbb{E}_Q[e^T] < \infty$ olan herhangi bir $T$ fonksiyonu için,*

<!--en:b82e0765-->
*ve eşitlik ancak ve ancak bir $c$ sabiti için $T = \log \frac{dP}{dQ} + c$ olduğunda sağlanır. $P \ll Q$ ve ıraksama sonlu olduğunda $T$ üzerindeki supremum $D_{\textrm{KL}}(P \| Q)$ değerine ulaşarak KL ıraksamasının Donsker-Varadhan gösterimini verir* :cite:`Donsker.Varadhan.1983`.

<!--en:d0bcebbb-->
**İspat.** $P$ dağılımı $Q$ dağılımına göre mutlak sürekli değilse sol taraf sonsuzdur ve eşitsizlik kendiliğinden sağlanır. Aksi durumda $Q$ dağılımını yeniden ağırlıklandırmak için eleştirmeni kullanalım: $Z = \mathbb{E}_Q[e^T]$ normalleştirme sabiti olmak üzere yoğunluğu $\tilde{q}(x) = q(x)\, e^{T(x)} / Z$ olan $\tilde{Q}$ *eğilmiş dağılımını* tanımlayalım. Bu durumda Gibbs eşitsizliği gereği,

<!--en:47a0418a-->
elde edilir. Eşitlik ancak ve ancak $P = \tilde{Q}$ olduğunda, yani $p/q = e^{T}/Z$ ya da eşdeğer olarak $T = \log(p/q) + \log Z$ olduğunda sağlanır. $\blacksquare$

<!--en:3b8f10b6-->
Sınırdaki gevşeklik payı doğrudan $D_{\textrm{KL}}(P \| \tilde{Q})$ değeridir; dolayısıyla bir eleştirmen tam olarak $Q$ dağılımını $e^T$ ile eğmek $P$ dağılımını yeniden ürettiğinde doğrudur. Ayrıca $T$ fonksiyonunu herhangi bir $c$ sabiti kadar kaydırmanın iki terim arasında sadeleştiğine dikkat edin. $P = P_{X,Y}$ ve $Q = P_X \otimes P_Y$ seçmek her $T(x, y)$ eleştirmeni için karşılıklı bilgi üzerinde bir alt sınır verir:

<!--en:b36b5b54-->
bunun optimal eleştirmeni keyfi bir toplamsal sabit farkına kadar $\textrm{pmi}(x, y)$ fonksiyonudur. Uygulamada ilk beklentiyi gözlenen çiftler üzerinde $T$ ortalaması alarak, ikincisini ise aynı mini yığındaki uyuşmayan çiftler üzerinde $e^T$ ortalaması alarak tahmin ederiz. $T$ fonksiyonunu bir sinir ağıyla parametrelendirmek *MINE* (karşılıklı bilgi sinirsel tahmini) yöntemini verir :cite:`Belghazi.Baratin.Rajeshwar.ea.2018`.

<!--en:76a55418-->
### NWJ Sınırı

<!--en:3434f65c-->
Donsker-Varadhan sınırı beklentide sıkı olsa da $\mathbb{E}_Q[e^T]$ dışındaki logaritma mini yığınlar üzerinde ince bir yanlılık yaratır. $\log$ içbükey olduğundan Jensen eşitsizliği bir yığın ortalamasının logaritmasının ortalama olarak gerçek beklentinin logaritmasından daha küçük olduğunu söyler. Daha küçük bir sayıyı çıkarmak $\overline{T} - \log \overline{e^T}$ yığın tahminini ortalama olarak *yukarı* iter ki bu bir alt sınır tahmin edicisi için istenmeyen bir özelliktir.

<!--en:0bf96af9-->
Tüm $z > 0$ için geçerli olan ve $z = e$ noktasında eşitlikle sağlanan temel $\log z \leq z/e$ teğet eşitsizliğini kullanarak logaritmayı eleyebiliriz. Bunu :eqref:`eq_mdl-dv_bound` içindeki $Z = \mathbb{E}_Q[e^T]$ büyüklüğüne uygulamak her $T$ eleştirmeni için şunu verir:

<!--en:29a65e98-->
Bu ifade *NWJ sınırıdır* :cite:`Nguyen.Wainwright.Jordan.2010`. Herhangi bir sabit $T$ eleştirmeni için NWJ hiçbir zaman DV sınırından büyük değildir ve onunla yalnızca $Z = e$ olduğunda eşleşir. $T^* = 1 + \textrm{pmi}$ noktasında sıkıdır: DV eleştirmene sabit eklemeye karşı değişmezken NWJ o sabiti $1$ değerine çiviler. $e^{-1}\, \mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ yazmak NWJ'nin yalnızca :numref:`sec_mdl-f-gan-dual` içinde $u \log u$ dışbükey eşleniğinden türetilen genel f-ıraksaması dual sınırının KL ıraksamasına özelleştirilmiş hali olan $D_{\textrm{KL}}(P \| Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T-1}]$ olduğunu gösterir. KL ıraksaması için Donsker-Varadhan bu genel sınırı kesin biçimde keskinleştirir.

<!--en:4199ee47-->
İkinci beklentiyi hiçbir logaritma sarmadığından :eqref:`eq_mdl-nwj_bound` ifadesini bir mini yığın üzerinde değerlendirmek alt sınırın *yansız* bir tahminini verir. Ne var ki yansız olmak güvenilir olmak anlamına gelmez. Optimal eleştirmende $e^{T^*-1} = e^{\textrm{pmi}}$ değeri $p(x,y)/(p(x)p(y))$ yoğunluk oranıdır. Bağımsız çiftler üzerindeki beklentisi $1$ sayısına eşittir, ancak $X$ ve $Y$ güçlü biçimde bağımlı olduğunda bu beklenti sıfıra yakın pek çok değerin arasına karışmış çok küçük bir devasa değerler kesrince belirlenir. Bu nadir sıçramaları tesadüfen kaçıran her yığın ikinci terimi ciddi ölçüde düşük tahmin eder ve dolayısıyla sınırı aşar. Bu davranışı :numref:`subsec_mdl-exact-critics` içinde nicelleştirecek ve ölçeceğiz.

<!--en:e42a6222-->
## InfoNCE

<!--en:3cf9d5d7-->
### Karşıtsal Kayıp

<!--en:99929156-->
DV ve NWJ sınırlarındaki $e^T$ üstel terimi normalleştirilmemiş olduğundan tek bir uç çift tüm yığına baskın çıkabilir. InfoNCE, yığın *içinde* normalleştirme yaparak adayları birbirleriyle yarışmaya zorlar ve bu kararsızlığı önler. Açıkçası, $x$ elemanına *çapa* diyerek $(x, y^+) \sim P_{X,Y}$ dağılımından bir *pozitif* çift ve $P_Y$ marjinalinden bağımsız olarak çekilen $y_2, \ldots, y_N$ biçiminde $N - 1$ adet *negatif* örnek çekeriz. Tüm $N$ adayı bir $T(x, y)$ eleştirmeniyle puanlar ve hangi adayın gerçek eş olduğunu tahmin etmek üzere puanları bir softmax fonksiyonundan geçiririz. Ortaya çıkan çapraz entropi *InfoNCE kaybı* :cite:`Oord.Li.Vinyals.2018` olarak adlandırılır:

<!--en:fedf1620-->
burada beklenti hem pozitif çift hem de $N - 1$ negatif örnek üzerinden alınır. Buna karşılık gelen karşılıklı bilgi tahmini bu kaybı $\log N$ değerinden çıkarır:

<!--en:7be06814-->
Bazı makaleler paydayı $\frac{1}{N}\sum_{j=1}^N e^{T(x, y_j)}$ ortalaması biçiminde yazar; bu durumda beklenen log-oran doğrudan $\hat{I}_{\textrm{NCE}}$ değerine eşit olur. Kavramsal olarak $\mathcal{L}_{\textrm{NCE}}$, sınıfları sabit etiketler yerine yığındaki diğer örnekler olan $N$ sınıflı bir çapraz entropiden ibarettir. Bu ifade; $x$ ve $y$ değişkenlerinin aynı örneğin iki görünümü veya iki kipi olduğu, yığındaki kalan örneklerin ise negatif olarak görev yaptığı CPC, SimCLR ve CLIP :cite:`Oord.Li.Vinyals.2018,Chen.Kornblith.Norouzi.ea.2020,radford2021learning` yöntemlerinin arkasındaki eğitim amacıdır.

<!--en:983c9e5c-->
![InfoNCE görevi. Sol: bir $x$ çapası, kendisiyle ortaklaşa çekilen pozitif eşi $y^+$ ve marjinalden bağımsız çekilen $N-1$ negatif karşısında eleştirmence puanlanır; ışınlar $T(x, y_j)$ puanlarını taşır. Sağ: $N$ puan üzerindeki bir softmax fonksiyonu pozitifi belirlemelidir. Elde edilen çapraz entropi, hiçbir zaman $\log N$ değerini aşamayan $I(X;Y) \geq \log N - \mathcal{L}_{\textrm{NCE}}$ sınırını belgeler.](../img/mdl-it-infonce-pos-neg.svg)

<!--en:24110e1d-->
:numref:`fig_mdl-infonce-pos-neg` bu düzeneği gösterir. Sıradan olmayan en küçük durum olan $N = 2$ için model tek bir negatifle karşılaşır ve kayıp ikili çapraz entropiye indirgenir: gerçek eşi tek bir çeldiriciden ayırt etmek. Kusursuz bir model bile bu durumda yalnızca iki seçenek arasından doğrusunu seçtiğini gösterebilir; dolayısıyla tahmin $\ln 2 = 0.69$ nat ile sınırlıdır.

<!--en:897a201e-->
### InfoNCE Sınırı

<!--en:42b91ade-->
Aşağıdaki önerme, InfoNCE kaybını en küçüklemenin karşılıklı bilgi üzerinde bir alt sınırı belgelediğini doğrular ve $\log N$ tavanının nereden kaynaklandığını gösterir :cite:`Poole.Oord.Alemi.ea.2019`.

<!--en:14fcad0d-->
**Önerme (InfoNCE sınırı).** *Ölçülebilir herhangi bir $T$ eleştirmeni ve herhangi bir $N \geq 1$ için,*

<!--en:9a253bce-->
*Üstelik sağ taraf en fazla $\log N$ değerini alır.*

<!--en:39f46a17-->
**İspat.** Adayları $y_1 = y^+, y_2, \ldots, y_N$ biçiminde etiketleyip tek bir rastgele $V = (Y_1, \ldots, Y_N)$ torbasında toplayalım; burada $Y_{2:N}$ negatifleri $(X, Y_1)$ çiftinden bağımsızdır. Stratejimiz $Y$ yerine $V$ torbasını koymak, $X$ verildiğinde torbalar üzerinde normalleştirilmiş bir koşullu dağılım kurmak ve Barber-Agakov sınırını uygulamaktır.

<!--en:c8aa1ae5-->
*Adım 1: bağımsız negatifler ek bilgi katmaz.* Karşılıklı bilgi için zincir kuralı (:numref:`sec_mdl-mutual-information`) uyarınca $I(X; Y_1, Y_{2:N}) = I(X; Y_1) + I(X; Y_{2:N} \mid Y_1)$ olur. $Y_{2:N}$, $(X, Y_1)$ çiftinden bağımsız olduğundan $Y_1$ verildiğinde de $X$'ten bağımsız kalır. Bu nedenle ikinci terim $0$ olur ve $I(X; V) = I(X; Y)$ elde edilir.

<!--en:74a797fb-->
*Adım 2: softmax oranı normalleştirilmiş bir model tanımlar.* Kilit hesaplama şöyledir. Yeniden ölçeklenmiş softmax puanını tanımlayalım:

<!--en:13f02a28-->
bu ifade $(0, N]$ aralığında değer alır. İlk konum dahil olmak üzere $P_Y$ dağılımından bağımsız $N$ çekilişten oluşan bir torbanın dağılımı $p(v)$ olsun. Tüm $N$ eleman bağımsız ve özdeş dağılımlı olduğundan yerlerinin değiştirilmesi $p(v)$ dağılımını değiştirmez. Sonuç olarak $e^{T(x, Y_i)} / \left(\frac{1}{N}\sum_j e^{T(x, Y_j)}\right)$ biçimindeki $N$ oranın tamamı $p(v)$ altında aynı beklentiye sahiptir ve her sabit $x$ için şu bağıntı sağlanır:

<!--en:39e308f0-->
Dolayısıyla $q(v \mid x) = p(v)\, \gamma(x, v)$ torbalar üzerinde geçerli bir koşullu olasılık dağılımıdır.

<!--en:0463ecd4-->
*Adım 3: torbaya Barber-Agakov sınırını uygulayalım.* $Y_1$ değişkeninin marjinali $P_Y$ olduğundan ve $Y_{2:N}$ değişkenlerinden bağımsız olduğundan $V$ torbasının marjinal dağılımı da $p(v)$ olur. :eqref:`eq_mdl-ba_bound` ile verilen ifadenin oran biçimini iki değişkenin rollerini değiştirerek ($I$'nın simetrisini kullanarak) $(X, V)$ çiftine uyguladığımızda şunu elde ederiz:

<!--en:e469f5b6-->
Son eşitlik, $\log \gamma$ ifadesinin $\log N$ artı pozitife atanan log-softmax olasılığına eşit olmasından kaynaklanır. Bunu Adım 1 ile birleştirmek sınırı ispatlar. Son olarak, pozitifin softmax olasılığı $1$ değerini aşamayacağından $\mathcal{L}_{\textrm{NCE}} \geq 0$ olur ve dolayısıyla sağ taraf en fazla $\log N$ değerini alır. $\blacksquare$

<!--en:51344a5a-->
Sezgisel olarak, sıfır hatayla bile olsa $N$ aday arasından gerçek eşi seçmek en fazla $\log N$ nat, yani $N$ seçenek arasındaki tek bir tercihin içerdiği bilgi kadar bilgi ortaya koyar. Nasıl ki $10$ sınıflı bir sınıflandırıcı hiçbir zaman $\ln 10$ nattan fazlasını belgeleyemezse, hiçbir eleştirmen de bu görevden daha fazla bilgi çıkaramaz. $N$'yi büyütmek tavanı yükseltir; bu durum CPC, SimCLR ve CLIP gibi karşıtsal yöntemlerde büyük yığınlar kullanılmasının gerekçelerinden biridir. Ancak tüm hikâye bundan ibaret değildir: bölümün sonunda göreceğimiz üzere bir temsili iyi kılan şey sınırın daha sıkı olması değildir. Kayıp, $c(x)$ yalnızca çapaya bağlı keyfi bir fonksiyon olmak üzere $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$ biçimindeki herhangi bir eleştirmenle en küçüklenir (Alıştırma :exref:`ex_mdl-mutual-information-optimal-critic`).

<!--en:094579b7-->
### Tam Eleştirmenle Tavan Davranışı

<!--en:8185c195-->
$T = \textrm{pmi}$ tam eleştirmeni kullanıldığında $\hat{I}_{\textrm{NCE}}$ tahmininin gerçek $I(X; Y)$ değerini $\log N$ düzeyine kadar bire bir izleyip ardından keskin bir köşeyle düzleşmesi doğal olarak beklenebilir. Oysa :eqref:`eq_mdl-infonce_est` içinde $T = \textrm{pmi}$ koymak daha yumuşak ve daha düşündürücü bir davranış ortaya çıkarır:

<!--en:c0c6758f-->
Tahmin, gerçek karşılıklı bilgiden önerme gereği negatif olmayan bir gevşeklik teriminin çıkarılmasına eşittir. Hızlı bir yaklaşık hesapla bu gevşekliğin büyüklüğünü kestirebiliriz. Logaritmanın içinde $N$ terimin ortalaması yer alır: $N - 1$ negatif $x$'ten bağımsız olduğundan her birinin ortalaması $1$'dir (bölümün başında doğruladığımız ikinci özdeşlik) ve ortalamaya kabaca $1$ katkıda bulunur; buna karşılık pozitif örnek $e^{\textrm{pmi}(x, y^+)}/N$, yani tipik bir çift için kabaca $e^I / N$ katkısı yapar. Rastgele ortalamayı bu tipik değerle değiştirdiğimizde şunu elde ederiz:

<!--en:f30197db-->
Sağ taraf $I$ ile $\log N$ değerlerinin düzgünleştirilmiş bir minimumudur. $e^I \ll N$ olduğunda $I$'yı yakından izler, $e^I \gg N$ olduğunda $\log N$ değerine yaklaşır ve geçiş bölgesinde her ikisinin de belirgin biçimde altına bükülür: tam $I = \log N$ noktasında $\log N - \log 2$ değerini vererek $0.69$ nat eksik kalır. İlk tahminimiz, pozitif örneğin ortalaması $1$ olan negatiflerle birlikte kendi paydasının içinde yer aldığını gözden kaçırmıştı; pozitif terim paydaya ancak $e^I$ değeri $N$'yi büyük ölçüde aştığında baskın çıkar.

<!--en:f3caa92d-->
Ağır kuyruklu bir ortalamayı beklenen değeriyle değiştirmek kaba bir sezgisel yaklaşıklık olduğundan :eqref:`eq_mdl-infonce-smooth-min` ile verilen ifadeyi deneysel olarak sınamalıyız. $N = 128$ ve $I = 4$ için $\ln 128 = 4.85$ tavanı hâlâ oldukça uzakta görünmesine karşın bu ifade $3.6$ nat öngörür. Aşağıda bir yığındaki tüm $N \times N$ çifti aynı anda puanlıyoruz: $i$. satır $x_i$ çapasını her $y_j$ ile eşleştirir; böylece köşegen elemanı pozitif, köşegen dışındaki $N - 1$ eleman ise negatifleri olur. Satırlar adayları paylaşsa da sınır geçerliliğini korur (Alıştırma :exref:`ex_mdl-mi-estimation-in-batch-negatives`). $N = 16$, $128$ ve $1024$ (tavanları $2.77$, $4.85$ ve $6.93$ nat) için $I(X; Y)$ değerlerini tarayalım ve deneysel tahminleri gerçek değerle karşılaştıralım.

<!--en:9c31c223-->
Eğrilerin hiçbirinde keskin bir köşe yoktur. Her biri köşegenden erken ayrılarak kendi tavanına doğru düzgün biçimde bükülür ve yazdırılan dokuz değerin tamamı :eqref:`eq_mdl-infonce-smooth-min` tahmininin $0.1$ nat yakınında kalır. $I = 1$ düzeyinde her yığın büyüklüğü gerçek değere yaklaşık $0.1$ nat kadar yaklaşır. $I = 4$ düzeyine gelindiğinde $128$ büyüklüğündeki bir yığın yalnızca $3.7$ nat raporlar ve $N = 1024$ bile hafifçe geride kalmaya başlar. $6.93$ olan kendi tavanının hemen üzerindeki $I = 7$ noktasında ise $N = 1024$ yalnızca $6.3$ değerini verir.

<!--en:98750ce8-->
Bunun nedenini iki kesin olgu açıklar. Birincisi, logaritmanın içindeki ortalama en azından pozitifin kendi terimi olan $e^{\textrm{pmi}(x, y^+)}/N$ kadardır; dolayısıyla gevşeklik en az $\mathbb{E}[\textrm{pmi}(x, y^+)] - \log N = I - \log N$ olur ve $\log N$ tavanını yeniden verir. İkincisi, gevşeklik yalnızca $N \to \infty$ limitinde ortadan kalkar (Alıştırma :exref:`ex_mdl-mutual-information-optimal-critic`). Kesin $\log N$ tavanı, sonlu yığın kaynaklı bu gevşekliğin yalnızca en kaba belirtisidir.

<!--en:0457c836-->
Bu düzgün sıkıştırma tahminin tersinin alınmasını da zorlaştırır. $N = 128$ iken $3.7$ okuması $4$ nata, $4.75$ civarındaki bir okuma ise $7$ nata karşılık gelir ve $4$ nattan sonsuza uzanan tüm gerçek değerleri ölçeğin en üstteki $1.2$ natlık dilimine sıkıştırır.

<!--en:057c7acd-->
Görüntü sınıflandırma bu sayıları somut bir çerçeveye oturtur. Bir görüntünün iki görünümünün her birinin, görüntünün sınıfını $1{,}000$ dengeli kategori arasından belirlediğini varsayalım. Etiket her iki görünümün de bir fonksiyonu olduğundan veri işleme eşitsizliği (:numref:`subsec_mdl-dpi`), iki görünümün en az etiketin entropisi olan $\ln 1000 = 6.91$ nat kadar bilgi paylaştığını söyler. $N = 128$ adaylı bir InfoNCE kaybı buna yakın hiçbir değeri belgeleyemez; hatta $N = 1024$ ile bile gerçek paylaşılan bilgi $7$ iken tahmin yalnızca $6.3$ okunur. İki görünümün ince ayrımlı sınıflandırma için yeterli bilgiyi koruyup korumadığı böyle bir sayıdan doğrudan okunamaz.

<!--en:e2d82e61-->
### Tam Eleştirmenlerin Karşılaştırılması

<!--en:537cb5ba-->
Artık DV, NWJ ve InfoNCE sınırlarını eşit koşullarda karşılaştırabiliriz: yığın büyüklüğü $N = 128$ olsun ve her birine tam optimal eleştirmen $T^* = 1 + \textrm{pmi}$ verilsin (sabit eklemek InfoNCE'yi değiştirmez). DV ve NWJ bağımsız çiftlerini yığındaki $N$ uyumsuz çiftten çeker; daha önce dikkat çektiğimiz ağır kuyruklu davranış ise tek bir satır kod çalıştırmadan ne olacağını öngörmemizi sağlar.

<!--en:dfa2561c-->
Tipik bir ortak çiftin noktasal karşılıklı bilgisi (pmi) $I$ değerine yakındır. $p(x)\,p(y) = p(x, y)\,e^{-\textrm{pmi}}$ olduğundan, $P_X \otimes P_Y$ çarpım dağılımı altında böyle bir çift yaklaşık $e^{-I}$ olasılıkla ortaya çıkar. Başka bir deyişle, yaklaşık her $e^I$ uyumsuz çiftten biri gerçek bir çift sanılacak kadar makul görünür. Bu *nadir çiftlerin* her biri $e^{\textrm{pmi}} \approx e^I$ gibi devasa bir ağırlık taşır ve hepsi birlikte $\mathbb{E}[e^{\textrm{pmi}}] = 1$ beklentisinin tamamını oluşturur. $N$ büyüklüğündeki bir yığın ortalama olarak yaklaşık $N e^{-I}$ adet böyle çift içerir: $I = 3$ için yaklaşık altı, $I = 4$ için iki ve $I = 6$ için yalnızca $0.3$.

<!--en:19a0e6c5-->
Bir yığın birkaç nadir çift içerdiği sürece $e^{\textrm{pmi}}$ örneklem ortalaması $1$ civarında kalır ve üç sınırın da birbiriyle uyuşması beklenir. Beklenen sayı $N e^{-I}$ değeri $1$'in altına düştüğünde ise çoğu yığın hiç nadir çift içermez. Böyle bir yığına *aç kalmış* yığın diyelim. Aç kalmış bir yığında $e^{\textrm{pmi}}$ ortalaması sıfıra yakındır: bu durumda NWJ, $T^*$ yığın ortalamasından neredeyse hiçbir şey çıkarmayarak yaklaşık $I + 1$ (bir nat fazla) raporlarken, DV çok küçük bir sayının logaritmasını çıkarır ve hedefi birçok nat aşar.

<!--en:94d14f76-->
NWJ yansız olduğundan aç kalmış bu yığınları dengeleyen bir mekanizma bulunmalıdır. Bu dengeleyici, tesadüfen $e^{\textrm{pmi}} \geq N$ koşulunu sağlayan uyumsuz bir çift içeren *isabetli* yığındır. Tek bir böyle çift $e^{\textrm{pmi}}$ yığın ortalamasına en az $1$ ekler ve NWJ değerini en az bir nat aşağı çekerek $I$ yakınına ya da bazen çok daha altına indirir. $I = 6$ düzeyinde nadir bir çift $e^{\textrm{pmi}} \approx e^6 = 403 > N$ değerine sahiptir; dolayısıyla böyle bir çift içeren her yığın isabetli yığındır. Yığın başına ortalama $0.3$ nadir çift düştüğünden yaklaşık her dört yığından biri isabetli olurken kalan yığınların büyük çoğunluğu aç kalır.

<!--en:2b5330df-->
InfoNCE tamamen farklı davranır. Yığın içinde normalleştirme yaptığından ikna edici bir negatif örnek softmax matrisinin en fazla bir satırını etkiler. Tam da :eqref:`eq_mdl-infonce-smooth-min` ifadesinin öngördüğü yerde, yani $I = 6$ için $4.6$ nat civarında kararlı kalması beklenir. $N e^{-I} \approx 1$ geçişinin $I \approx \ln N$ noktasında gerçekleştiğine dikkat edin. Yığın büyüklüğünün logaritması InfoNCE'yi sınırladığı kadar DV ve NWJ'yi de sınırlar; DV ve NWJ bu sınırı yalnızca görünür bir tavan yerine patlayan varyansın arkasına gizler.

<!--en:774b2ff0-->
Her $I$ düzeyinde $200$ yığın çekerek bu öngörüleri sınayalım. Ağır kuyruklu dağılımlar örneklem ortalamalarını ve standart sapmaları çarpıttığından her sınır için ortancayı ve çeyrekler açıklığını, ayrıca NWJ için örneklem ortalamasını raporluyoruz. Son iki sütun aç kalmış yığınların oranını (ortalama $e^{\textrm{pmi}} < 0.1$) ve isabetli yığınların oranını ($\max e^{\textrm{pmi}} \geq N$) izlerken çizim üç ortancayı karşılaştırır.

<!--en:02bcc338-->
$I = 3$ düzeyine kadar her üç ortanca da gerçek değerin yaklaşık $0.2$ nat yakınında kalır, neredeyse hiçbir yığın aç kalmaz ya da isabet almaz ve en dar yayılımı InfoNCE sergiler. Bu noktanın ötesinde aç kalmış yığınlar tam beklendiği gibi belirmeye başlar: $I = 4$ için en fazla onda bir, $I = 5$ için yaklaşık üçte bir ve $I = 6$ için yarıdan fazla.

<!--en:a3da71dd-->
$I = 6$ satırında NWJ ortancası yaklaşık $7 = I + 1$ düzeyine tırmanır ve üst çeyreği tam üzerine oturur; bu da tüm yığınların yarısının yaklaşık bir tam nat fazla tahmin yaptığı anlamına gelir. Yaklaşık dörtte birlik dilimi oluşturan isabetli yığınlar örneklem ortalamasını yeniden $6$'nın yaklaşık yarım nat yakınına çeker. DV çok daha kötü bir tablo çizer: ortancası gerçek değerin birkaç nat üzerinde oturur, üst çeyreği onlu değerlere ulaşır ve eğrisini çizimin üst sınırının dışına fırlatır. Buna karşılık InfoNCE, $0.1$'in altında çeyrekler açıklığıyla sarsılmaz biçimde $4.6$ nat okunur.

<!--en:bac98070-->
NWJ'nin yayılımını analitik olarak da hesaplayabiliriz. Uyumsuz çift terimi, varyansı $(e^{2I} - 1)/N$ olan bir $e^{\textrm{pmi}}$ yığın ortalamasıdır. $I = 6$ ve $N = 128$ için bu değer, $200$ çekilişte nadiren rastlanacak kadar seyrek ve uç isabetli yığınların sürüklediği $36$ natlık bir standart sapmaya karşılık gelir (Alıştırma :exref:`ex_mdl-mi-estimation-heavy-tails`).

<!--en:a1f9bc96-->
Bunların hiçbiri anakütle beklentileri için geçerli olan değişimsel eşitsizliklerle çelişmez. Aksine değişimsel sınırların :numref:`subsec_mdl-mi-distribution-free` içindeki dağılımdan bağımsız sınırla nasıl bağdaştığını gösterir. InfoNCE ($N$ en fazla örneklem büyüklüğü olmak üzere) $\log N$ değerini aşamaz; dolayısıyla yapısı gereği logaritmik sınıra uyar. DV ve NWJ daha büyük sayılar raporlamakta serbesttir, ancak bunu yaptıkları her durumda yığın tahminleri güvenilir birer alt sınır olmaktan çıkar.

<!--en:4105d2a8-->
### Eleştirmen Eğitimi

<!--en:30099ef7-->
Gerçek uygulamalarda doğru pmi fonksiyonunu bilmeyiz; bu nedenle eleştirmenin veriden öğrenilmesi gerekir. Karşıtsal bir kayıp gerçek karşılıklı bilgiden daha küçük bir değer raporladığında bu açığın kusurlu bir eleştirmenden mi yoksa sınırın kendi gevşekliğinden mi kaynaklandığını nasıl anlarız? Bu soruyu yanıtlamak üzere tam olarak CLIP ve SimCLR'nin kullandığı biçimde çift kodlayıcılı bir eleştirmen eğitelim: iki küçük ağ $g, h : \mathbb{R} \to \mathbb{R}^{16}$, $x$ ve $y$ girdilerini gömer ve eleştirmen bunların iç çarpımı olan $T(x, y) = g(x)^\top h(y)$ biçimini alır. Böylece bir yığın için tüm $N \times N$ puanı hesaplamak iki gömme matrisinin tek bir matris çarpımına indirgenir ve $N^2$ ağ değerlendirmesini $2N$ değerine düşürür. $\rho = 0.99$ düzeyinde (gerçek bilgi $1.96$ nat) biri eğitim, diğeri değerlendirme için ayrık iki adet $4{,}096$ çiftlik havuz üretiyoruz.

<!--en:b4a0664f-->
Her kodlayıcı, $64$ ReLU birimli iki gizli katmana ve Glorot tekdüze ilklemesine sahip çok katmanlı bir algılayıcıdır. Elde edilen $N \times N$ puan matrisi üzerinde InfoNCE kaybı, $i$. satırın hedef sınıfının köşegen üzerindeki pozitif çiftinin dizini olan $i$ olduğu standart çok sınıflı çapraz entropiden ibarettir.

<!--en:816d31e6-->
Eğitim havuzundan örneklenen $N = 128$ çiftlik mini yığınlar üzerinde $10^{-3}$ öğrenme oranıyla $1{,}000$ Adam adımı boyunca eğitim yapıyor, ardından eğitilmiş modeli tıpkı `exact_scores` gibi NumPy dizilerini kabul etmesi için `critic_np` olarak sarmalıyoruz.

<!--en:ed28a5ed-->
Eleştirmen hatasını sınır gevşekliğinden temiz biçimde ayırmak amacıyla hem öğrenilmiş eleştirmeni hem de tam eleştirmeni ayrılmış *aynı* yığınlar üzerinde değerlendiriyoruz. Aşağıda değerlendirme havuzunu $N \in \{2, 8, 32, 128\}$ büyüklüğünde ayrık yığınlara bölüyor ve bunlar üzerinde InfoNCE sınırının ortalamasını alıyoruz. Optimal $\textrm{pmi}(x, y) + c(x)$ eleştirmeni $N$'ye bağlı olmadığından $N = 128$ ile eğitilmiş bir eleştirmenin başka herhangi bir yığın büyüklüğünde değerlendirilebildiğine dikkat edin.

<!--en:d2097037-->
Her yığın büyüklüğünde öğrenilmiş eleştirmen tam eleştirmenle bir natın yüzde birkaçı hata payı içinde örtüşür. Dolayısıyla gerçek $1.96$ nat değerine kalan fark tamamen sınırın kendisine aittir ve $N$ büyüdükçe kademeli olarak kapanarak $N = 128$ düzeyinde her iki eleştirmende de yaklaşık $1.9$ nata ulaşır. $N = 8$ durumuna yakından bakın: $\ln 8 = 2.08$ tavanı zaten $1.96$ olan gerçek değerin üzerindedir; yani yaklaşık $0.55$ natlık eksiklik tavana çarpmaktan kaynaklanmaz. Bu fark, :eqref:`eq_mdl-infonce-smooth-min` ifadesinin yaklaşık $0.6$ nat olarak öngördüğü düzgün minimum gevşekliğidir. Elbette skaler bir Gauss çifti eleştirmene kolay bir görev sunar; yüksek boyutlarda eleştirmen yaklaşıklık hatası artık ihmal edilemez ve bilinen bir gerçek referans değer olmadan iki hata kaynağı birbirinden ayrıştırılamaz.

<!--en:83445408-->
SimCLR gibi karşıtsal sistemler eleştirmeni küçük bir değişiklikle kurar: $z_x$ ve $z_y$ gömmelerini birim uzunluğa normalleştirip kosinüs benzerliklerini bir $\tau$ *sıcaklığına* bölerek $T(x, y) = \textrm{sim}(z_x, z_y)/\tau$ tanımlar :cite:`Chen.Kornblith.Norouzi.ea.2020`. Sıcaklık, softmax fonksiyonunun adayları ne kadar keskin ayıracağını denetler ve beraberinde kendine özgü ikinci bir tavan getirir. Kosinüs benzerliği $[-1, 1]$ aralığında kaldığından hiçbir iki puan birbirinden $2/\tau$ değerinden fazla ayrışamaz; bu nedenle kosinüs tabanlı bir eleştirmen $N$ ne kadar büyük olursa olsun hiçbir zaman $2/\tau$ nat veya daha fazlasını belgeleyemez (Alıştırma :exref:`ex_mdl-mutual-information-temperature`): bu durum sınırı $\tau = 0.5$ için $4$ natın, $\tau = 0.1$ için ise $20$ natın altında tutar. Dolayısıyla büyük bir sıcaklık değeri, sınırı yığın büyüklüğünden çok daha önce daraltabilir.

<!--en:25dc3d95-->
Uygulamada hangi tahmin ediciyi seçmeliyiz? En fazla birkaç nat paylaşan tek veya iki boyutlu bir değişken çifti için en yakın komşu sayımı doğru araçtır: KSG bu rejimde gerçek değere yaklaşık $0.1$ nat kadar yaklaşmıştır. Yüksek boyutlu vektörlerde ise bu bölümdeki tahmin edicilerin hiçbiri büyük bir karşılıklı bilgiyi doğru ölçemez; dolayısıyla soru iki görünümün *ne kadar* bilgi paylaştığından *en az ne kadar* paylaştığına kayar. InfoNCE bu soruyu güvenilir biçimde yanıtlar: belleğin izin verdiği ölçüde çok negatifle eğitin ve $\log N - \mathcal{L}_{\textrm{NCE}}$ değerini kesinlikle bir alt sınır olarak yorumlayın. $\log N$ değerinin bir nat kadar yakınındaki bir okuma bize yalnızca görünümlerin en az bu kadar bilgi paylaştığını söylerken düşük bir okuma yalnızca zayıf bir eleştirmeni yansıtıyor olabilir. DV ve NWJ'ye gelince, kendilerine özgü ideal bir çalışma bölgeleri yoktur: yığın tahminlerinin güvenilir kaldığı $\log N$ değerinin birkaç nat altındaki bölgede InfoNCE neredeyse aynı doğrulukta ve çok daha kararlıdır; daha yukarıda ise tipik mini yığınları hedefi aşar.

<!--en:f5dd1714-->
Son olarak, daha sıkı bir alt sınır kendiliğinden daha iyi bir temsil üretmez. :citet:`Tschannen.Djolonga.Rubenstein.ea.2020`, hedef görev başarımının en büyüklenen karşılıklı bilgi sınırının sıkılığıyla zayıf bir korelasyon gösterdiğini ortaya koydu: daha gevşek sınırlar çoğu zaman daha güçlü temsiller verir ve kodlayıcı ile eleştirmene ilişkin mimari tercihler en az tahmin edilen bilgi miktarı kadar önem taşır. Böylece iki temel soru açık kalır: yüksek boyutlarda büyük karşılıklı bilgi güvenilir biçimde nasıl tahmin edilir ve gevşek değişimsel sınırları en büyüklemek neden yine de bu denli etkili temsiller üretir?

<!--en:30ac03ff-->
## Özet

<!--en:b126196d-->
Yalnızca sonlu örneklemlerden yola çıkarak karşılıklı bilgi, ancak değişkenler düşük boyutlu ve paylaşılan bilgi ılımlı olduğunda doğrudan ölçülebilir. Bu rejimin ötesinde her tahmin edici ayırt edebildiği sonuç sayısının logaritmasıyla sınırlanır: $b$ kutulu bir histogram için $\log b$, KSG en yakın komşu sayımları için kabaca $\log(n/m)$ (yüksek boyutlarda bu tavanın bile çok altında doyuma ulaşır) ve dağılımdan bağımsız herhangi bir alt sınır için $O(\log n)$. Değişimsel yöntemler, bir kod çözücü veya eleştirmenle parametrelenen bir alt sınırı en büyükleyerek yoğunluk tahmininin etrafından dolaşır. Karşıtsal öğrenmenin çapraz entropi amacı olan InfoNCE düşük varyanslı ve iyi huyludur; tam eleştirmenle kabaca $-\log(e^{-I} + 1/N)$ değerini verir ve $N$ aday için $\log N$ sınırını hiçbir zaman aşmaz. Donsker-Varadhan ve NWJ'nin kesin bir tavanı yoktur; ancak mini yığın tahminleri yalnızca $\log N$ değerinin birkaç nat altında güvenilir kalır. Gauss karşılaştırma ölçütümüzde öğrenilmiş çift kodlayıcılı bir eleştirmen, tam pmi eleştirmeniyle bir natın yüzde birkaçı fark içinde örtüşerek gözlenen açığın sınırın kendisine ait olduğunu doğruladı. Buna karşın bir bilgi sınırının sıkılığı, öğrenilen bir temsilin kalitesini tek başına öngörmez.

<!--en:2294243a-->
## Alıştırmalar

<!--en:11b8af35-->
1. **Üstelleri alınmış pmi değerinin ağır kuyrukları.** ● $(X, Y)$ korelasyonu $\rho$ olan Gauss çifti, $I = -\tfrac{1}{2}\log(1 - \rho^2)$ ve $Q = P_X \otimes P_Y$ olsun. $\rho$, $1$ değerine yakınken tipik bir bağımsız çiftin $e^{\textrm{pmi}}$ değeri $0$ civarında olsa da $Q$ altında her $\rho$ için $e^{\textrm{pmi}}$ ortalaması $1$'dir.
    1. $\mathbb{E}_Q[e^{2\,\textrm{pmi}}] = \int p^2/q = 1/(1 - \rho^2) = e^{2I}$ olduğunu ve böylece $Q$ altında $e^{\textrm{pmi}}$ varyansının $e^{2I} - 1$ olduğunu gösterin. *İpucu:* İntegrali alınan ifade, $\boldsymbol{\Sigma}$ çiftin kovaryansı ve $\det(2\boldsymbol{\Sigma}^{-1} - \mathbf{I}) = 1$ olmak üzere kesinlik matrisi $2\boldsymbol{\Sigma}^{-1} - \mathbf{I}$ olan bir Gauss yoğunluğuyla orantılıdır.
    1. Bir yığının rastgele bir permütasyonu ortalama olarak bir $y$ elemanını kendi $x$ eşiyle bırakır. Böyle bir sabit noktanın permütasyon uygulanmış çiftler üzerindeki $e^{\textrm{pmi}}$ yığın ortalamasına $e^{\textrm{pmi}}/N$ eklediğini ve bunun beklentisinin $e^{2I}/N$ ($N = 128$ ile $I = 2, 4, 6$ düzeylerinde $0.43$, $23$ ve $1270$) olduğunu gösterin. `np.roll` fonksiyonu bunu neden önler?
    1. $T^* = 1 + \textrm{pmi}$ NWJ eleştirmeni için uyumsuz çiftler bağımsız çekilişler olduğunda yığın tahmininin ortalamasının $I$ olduğunu ve uyumsuz çift teriminin varyansının $(e^{2I} - 1)/N$ ($N = 128$ ile $I = 2, 4, 6$ düzeylerinde $0.65$, $4.8$ ve $36$ nat standart sapma) olduğunu gösterin. Hücredeki kaydırılmış $(x_j, y_{j+1})$ çiftlerinin komşu terimler bir değişkeni paylaşsa bile $N \geq 3$ için aynı varyansı verdiğini gösterin. *İpucu:* Paylaşılan çift üzerinde koşullandırın.
   :exlabel:`ex_mdl-mi-estimation-heavy-tails`

<!--en:2fb71156-->
1. **Gauss kod çözücülü Barber-Agakov.** Bilgisi $-\tfrac{1}{2}\log(1 - \rho^2)$ olan $\rho$ korelasyonlu standart iki değişkenli Gauss çiftini ve $a \in \mathbb{R}$ ile $s^2 > 0$ parametreli $q(x \mid y) = \mathcal{N}(x; a y, s^2)$ kod çözücülerini ele alın. :eqref:`eq_mdl-ba_bound` sınırında $h(X) = \tfrac{1}{2}\log(2\pi e)$ diferansiyel entropisini kullanın.
    1. :eqref:`eq_mdl-ba_bound` ifadesinin sağ tarafını $a$ ve $s^2$ cinsinden hesaplayın. Her iki parametre üzerinden en büyükleyin ve maksimumun gerçek bilgiye eşit olduğunu gösterin.
    1. Metin $s^2 = 1$ değerini sabitler (yalnızca karesel hatayla eğitim yapmak buna karşılık gelir) ve en iyi sınırı $\rho^2/2$ olarak bulur. Önermenin ispatının gerektirdiği üzere bunun gerçek bilgiye olan farkının $D_{\textrm{KL}}\big(\mathcal{N}(0, 1 - \rho^2) \,\|\, \mathcal{N}(0, 1)\big)$ olduğunu gösterin. $\rho \to 1$ iken bu fark nasıl davranır?
    1. $\hat{x}(y)$, ortalama karesel hatası $D$ olan herhangi bir $X$ kestiricisi olsun. $\mathcal{N}(x; \hat{x}(y), D)$ kod çözücüsünü kullanarak $I(X; Y) \geq -\tfrac{1}{2}\log D$ olduğunu gösterin. $X \sim \mathcal{N}(0, v)$ olduğunda karşılık gelen sınır nedir? Bunu :numref:`subsec_mdl-rate-distortion` içindeki, herhangi bir $X$ betimlemesinin $D$ karesel hatasına ulaşmak için ihtiyaç duyduğu en az bilgi olan $D < v$ için $R(D) = \tfrac{1}{2}\log(v/D)$ Gauss hız-bozulma fonksiyonuyla karşılaştırın.
   :exlabel:`ex_mdl-mutual-information-ba-gaussian-decoder`

<!--en:5e54e335-->
1. **Kosinüs eleştirmeninin sıcaklığı.** SimCLR tarzı sistemler adayları $T(x, y) = s(x, y)/\tau$ ile puanlar; burada $s(x, y) = \textrm{sim}(z_x, z_y) \in [-1, 1]$ bir kosinüs benzerliği ve $\tau > 0$ sıcaklıktır. Tek bir $x$ çapası için $y_1 = y^+$ pozitif örnek olmak üzere $s_j = s(x, y_j)$ yazalım ve $\ell$, :eqref:`eq_mdl-infonce_def` beklentisinin içindeki kayıp olsun.
    1. $\mathcal{L}_{\textrm{NCE}} \geq \log\big(1 + (N-1)e^{-2/\tau}\big)$ olduğunu ve buradan her $N$ için $\hat{I}_{\textrm{NCE}} < 2/\tau$ çıktığını gösterin. $N = 4096$ ve $\tau \in \{1, 0.5, 0.1\}$ için $\log N - \log\big(1 + (N-1)e^{-2/\tau}\big)$ tavanını hesaplayın (yaklaşık $2.0$, $4.0$ ve $8.3$ nat bulmalısınız). Sınırı yığın büyüklüğü yerine sıcaklığın kısıtladığı durum ne zaman ortaya çıkar?
    1. $p_j$, $j$ adayının softmax olasılığı olmak üzere $j \geq 2$ olan her negatif için $\partial \ell / \partial s_j = p_j/\tau$ olduğunu gösterin. $\partial \ell / \partial s_1$ türevini $p_j$ terimleri cinsinden ifade edin.
    1. $\tau \to 0$ iken $\tau \ell \to \max\{0, \max_{j \geq 2} s_j - s_1\}$ olduğunu ve şu bağıntının sağlandığını gösterin:

       $$\ell = \log N - \frac{1}{\tau}\Big(s_1 - \frac{1}{N}\sum_{j=1}^N s_j\Big) + O(\tau^{-2}) \quad \textrm{as } \tau \to \infty.$$

       Her iki limitte gradyanı hangi negatifler sürükler :cite:`Wang.Liu.2021`?
   :exlabel:`ex_mdl-mutual-information-temperature`

<!--en:87a2d7d2-->
1. **Örneklemlerden entropi sınırları.** ● :numref:`subsec_mdl-mi-distribution-free`, :citet:`McAllester.Stratos.2020` teoremini sezgisel düzeyde ifade eder ve entropi için bir sürümünü ispatlar; bu problem söz konusu ispatı keskinleştirir ve uygular. Ayrık bir $p$ dağılımından bağımsız ve özdeş dağılımlı $n$ değerden oluşan bir $S$ örneklemi çekin. $S$'nin *tipi*, her $i \geq 1$ için $S$ içinde tam olarak $i$ kez görülen farklı değerlerin sayısını kaydeder; bunların hangi değerler olduğunu ise unutur. $B$, her ayrık dağılım için bir alt güven sınırı oluşturan ve tipe bağlı bir fonksiyon olsun: her $p$ için $P_{S \sim p^n}\big(B \leq H(p)\big) \geq 0.95$. $\mathcal{T}_0$, $n$ farklı değerden oluşan bir örneklemin tipi olsun.
    1. Metin bu garantiyi $n^2$ değer üzerindeki tekdüze dağılıma uygular. $M \geq n^2/1.9$ koşulunu sağlayan herhangi bir tam sayısının da aynı işi gördüğünü ve böylece $B(\mathcal{T}_0) \leq \log M$ olduğunu gösterin. Bu sonuç $2 \log n$ sınırını ne kadar iyileştirir?
    1. $p$, $M = 2^{256}$ değer üzerinde tekdüze olsun. $2 \log n$ değerinin $H(p)$ düzeyine ulaşması için $n$ ne kadar büyük olmalıdır? Bu durum kriptografik bir anahtarın entropisini örneklemlerden ölçmek hakkında ne söyler?
   :exlabel:`ex_mdl-mutual-information-entropy-bounds-samples`

<!--en:f351d130-->
1. **Optimal InfoNCE eleştirmeni.** ● Tek bir $x$ çapası ve $y_1 = y^+$ olmak üzere tek bir $v = (y_1, \ldots, y_N)$ torbası için $\ell(x, v) = -\log\big(e^{T(x, y_1)} / \sum_{j=1}^N e^{T(x, y_j)}\big)$ yazalım; böylece :eqref:`eq_mdl-infonce_def` içindeki $\mathcal{L}_{\textrm{NCE}}$ bunun beklentisi olur.
    1. Herhangi bir $c$ fonksiyonu için $T(x, y)$ yerine $T(x, y) + c(x)$ koymanın $\mathcal{L}_{\textrm{NCE}}$ değerini değiştirmediğini gösterin.
    1. Torbayı karıştırarak pozitif örneğin tekdüze rastgele bir $J$ konumuna, diğer $N - 1$ konumun ise negatiflere karşılık gelmesini sağlayın. Şu eşitliği gösterin:

       $$P(J = i \mid x, y_1, \ldots, y_N) = \frac{e^{\textrm{pmi}(x, y_i)}}{\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}}.$$

       Gibbs eşitsizliğini kullanarak her $T(x, y) = \textrm{pmi}(x, y) + c(x)$ eleştirmeninin $\mathcal{L}_{\textrm{NCE}}$ kaybını en küçüklediği sonucuna varın.
    1. Bu eleştirmen için şu bağıntıyı gösterin:

       $$\hat{I}_{\textrm{NCE}} = I(X;Y) - \mathbb{E}\left[\log \frac{1}{N}\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}\right].$$

       Büyük sayılar yasasını kullanarak $I(X;Y)$ sonlu olduğunda $N \to \infty$ iken düzeltme teriminin sıfıra yakınsadığını savunun. $\rho = 0.99$ ve $N = 8$ için düzeltmeyi Monte Carlo ile hesaplayın ve :numref:`subsec_mdl-infonce-learned-critic` içindeki tam eleştirmen değeri (yaklaşık $1.4$) ile gerçek değer ($1.96$) arasındaki farkla karşılaştırın.
    1. :eqref:`eq_mdl-infonce-smooth-min` yaklaşıklığı, ortalamada negatiflerin payını $1$ ile ve $\textrm{pmi}(x, y^+)$ değerini $I$ ile değiştirir. Jensen eşitsizliğini kullanarak ilk değiştirmenin tahmini düşürdüğünü, ikincisinin ise yükselttiğini gösterin. :numref:`subsec_mdl-infonce-ceiling` içindeki sonuçlarda bu iki etkiden hangisi baskın çıkar?
   :exlabel:`ex_mdl-mutual-information-optimal-critic`

<!--en:3a1672b5-->
1. **Yığın içi negatifler ve simetrik kayıp.** :numref:`subsec_mdl-infonce-learned-critic` içindeki kod hücreleri, bağımsız $N$ adet $(x_i, y_i)$ çiftinden oluşan bir yığındaki tüm $N \times N$ çifti puanlar ve $i$. satırın köşegen dışı elemanlarını $x_i$ çapasının negatifleri olarak kullanır.
    1. Her satırın InfoNCE önermesinin varsayımlarını sağladığını gösterin: $j \neq i$ olan $y_j$ adayları $P_Y$ dağılımından çekilmiş olup $(x_i, y_i)$ çiftinden bağımsızdır. Buradan ortalama satır kaybı $\mathcal{L}$ için beklenti anlamında $I(X; Y) \geq \log N - \mathcal{L}$ sınırının sağlandığı sonucuna varın.
    1. Satırlar adayları paylaştığından kayıpları birbirine bağımlıdır. Bu durum sınırın geçerliliğini, ortalama satır kaybının beklentisini veya varyansını etkiler mi?
    1. CLIP, satır bazlı ve sütun bazlı çapraz entropilerin ortalaması olan simetrik kaybı kullanır. Bunun da $I(X; Y)$ değerini aynı biçimde ve aynı $\log N$ tavanıyla sınırladığını gösterin.
    1. Uç uca eklenmiş çifte uygulanan bir ağ olan ortak $T(x, y)$ eleştirmeni bir yığının puanları için $N^2$ ağ değerlendirmesine ihtiyaç duyarken ayrılabilir $g(x)^\top h(y)$ eleştirmeni $2N$ değerlendirmeye ihtiyaç duyar. CLIP'in $N = 32{,}768$ büyüklüğündeki yığınları için her iki sayıyı da hesaplayın. Ayrılabilir bir eleştirmen çifte bağlı her fonksiyonu temsil edemez. Gauss çiftinin pmi fonksiyonunun üç boyutlu gömmelerle ayrılabilir olduğunu ve InfoNCE için iki boyutun yeterli olduğunu gösterin.
   :exlabel:`ex_mdl-mi-estimation-in-batch-negatives`

<!--en:708fe972-->
1. **Kaydırılmış PMI olarak negatif örnekleme.** ● word2vec'in eğitim yöntemi olan negatif örneklemeli skip-gram, bir merkez sözcük $w$ ile bir bağlam sözcüğü $o$'yu vektörlerinin iç çarpımı $s(w, o) = \mathbf{u}_o^\top \mathbf{v}_w$ ile puanlar. Bir derlemde birlikte geçen çiftleri, bağlam sözcüğü bir $P$ dağılımından çekilen $K$ gürültü sözcüğünden biri olan çiftlerden ayırt etmeyi öğrenir. Derlemdeki tüm (merkez, bağlam) çiftleri arasında çiftin sıklığı $p(w, o)$, marjinalleri ise $p(w)$ ve $p(o)$ olsun. Derlem üzerinden ortalaması alındığında kayıp şöyledir:

   $$\ell = -\sum_{w, o} p(w, o) \log \sigma\big(s(w, o)\big) - K \sum_{w} p(w) \sum_{o} P(o) \log \sigma\big(-s(w, o)\big),$$

   burada $\sigma(s) = 1/(1 + e^{-s})$ sigmoid fonksiyonudur. Gömmelerin her $s(w, o)$ puanının bağımsızca seçilmesine yetecek kadar boyuta sahip olduğunu varsayın.
    1. $\ell$ kaybının $s^*(w, o) = \log \frac{p(w, o)}{p(w)\, P(o)} - \log K$ noktasında en küçüklendiğini ve $P$, $p(o)$ tekli dağılımı olduğunda bunun $\textrm{pmi}(w, o) - \log K$ değerine eşit olduğunu gösterin :cite:`Levy.Goldberg.2014`.
    1. word2vec gürültü sözcüklerini sayılarının $0.75$ kuvvetiyle orantılı olasılıkla çeker. Bu durumda $s^*$ çözümünün $\textrm{pmi}(w, o) - \log K$ değerinden yalnızca $o$ sözcüğüne bağlı bir terim kadar farklılaştığını gösterin. Bu terim hangi bağlam sözcükleri için negatiftir? :numref:`sec_mdl-mutual-information` içindeki Alıştırma :exref:`ex_mdl-mutual-information-rare-pairs` kapsamında incelenen "sri lanka" gibi nadir sözcük çiftleri üzerinde nasıl etki gösterir?
    1. $s^*$ çözümünü Alıştırma :exref:`ex_mdl-mutual-information-optimal-critic`b'deki optimal InfoNCE eleştirmeniyle karşılaştırın. Negatif örneklemenin ikili sınıflandırması, InfoNCE'nin serbest bıraktığı toplamsal terimi neden sabitler?
   :exlabel:`ex_mdl-mutual-information-negative-sampling-pmi`

<!--en:472046d9-->
1. [extended] **Küçük ölçekte sıkıştırma evresi.** ●● :citet:`Shwartz-Ziv.Tishby.2017`, $12$ bitlik $4096$ ikili girdi örüntüsü üzerinde 12-10-7-5-4-3-2 genişlikli tam bağlı tanh ağlarını inceledi. Her $Z$ gizli katmanı için her birimin aktivasyonunu $[-1, 1]$ aralığının $30$ eşit alt aralığına kutuladılar ve kutulanmış değerlerden $I(X;Z)$ ile $I(Y;Z)$ niceliklerini hesapladılar. :numref:`subsec_mdl-compression-debate`, raporladıkları sıkıştırma evresine ilişkin tartışmayı anlatır.
    1. $X$, $4096$ örüntü üzerinde tekdüze ve $Z_{\textrm{bin}}$ deterministik bir ağın kutulanmış katmanı olsun. $I(X;Z)$ için kutulanmış tahminin $H(Z_{\textrm{bin}})$ değerine eşit olduğunu ve hiçbir zaman $\ln 4096 \approx 8.32$ natı aşmadığını gösterin. Eğitim sırasında bu değer ne zaman azalır?
    1. Rastgele bir $\mathbf{w} \in \mathbb{R}^{12}$ vektörü sabitleyin ve $\mathbf{w}^\top \mathbf{x}$ ifadesi $4096$ örüntü üzerindeki ortancasını aştığında $Y = 1$ olsun. İki çıktı birimi üzerinde bir softmax bulunan tanh ağını, örüntülerin rastgele seçilen $85\%$ oranındaki kısmı üzerinde çapraz entropi kaybıyla SGD kullanarak eğitin. Eğitim boyunca her gizli katmanın $\big(I(X;Z), I(Y;Z)\big)$ bilgi düzlemindeki yörüngesini çizin.
    1. Her birimi $0$ ile çalıştırma boyunca ulaştığı en büyük aktivasyon arasındaki $30$ eşit aralığa kutulayarak (b) şıkkını ReLU gizli birimleriyle tekrarlayın.
    1. Eğitim sırasında $|z| > 0.99$ olan tanh birimlerinin oranını kaydedin. (b) şıkkındaki kutulanmış $I(X;Z)$ azalışı bu oranı izliyor mu? Sıkıştırmaya ilişkin hangi sonuçlar (c) şıkkındaki aktivasyon değişikliğinden sonra da geçerliliğini korur :cite:`Saxe.Bansal.Dapello.ea.2018`?
   :exlabel:`ex_mdl-mutual-information-compression-phase`

<!--en:3b56af0e-->
[Tartışmalar](https://d2l.discourse.group/t/36866)

<!--en:b7ba163b-->
Örneklemlerden Karşılıklı Bilgi Tahmini<br>**histogramlar ve sıralar · KSG en yakın komşular · McAllester-Stratos tavanı · DV ve NWJ sınırları · InfoNCE**

<!--en:1e4be2f8-->
::: {.slide title="InfoNCE Neden En Fazla ln N Nat Raporlar?"}

<!--en:d7d72c48-->
[Motivasyon: Karşıtsal Öğrenme ve Ölçüm]{.kicker}

<!--en:9b42ab25-->
Özgözetimli karşıtsal öğrenmede (SimCLR, CLIP, CPC) bir ağ, $\mathcal{L}_{\textrm{NCE}} \ge 0$ olan $N$ sınıflı çapraz entropi kaybını kullanarak bir $x$ çapa görünümünü pozitif eşi $y^+$ ve $N - 1$ negatif çeldirici karşısında puanlar:

<!--en:60a85fc3-->
- **$\log N$ yığın büyüklüğü tavanı:** $N = 128$ adayla, iki görünüm $50\text{ nats}$ bilgi paylaşsa bile $\hat{I}_{\textrm{NCE}}$ hiçbir zaman $\ln 128 = 4.85\text{ nats}$ sınırını aşamaz: $128$ aday içinden $1$ eşi bulmak en fazla $\ln 128\text{ nats}$ kanıtlar.

<!--en:585bff34-->
- **Örneklem tabanlı karşılıklı bilgi için iki ayrı paradigma:**
  1. **Doğrudan parametrik olmayan sayma (Histogramlar ve KSG):** Kutular veya uyarlamalı komşu kutuları içindeki noktaları sayar; küçük $I$ için $1\text{--}2$ boyutta doğrudur ama yüksek boyutlarda çöker.
  2. **Değişimsel alt sınırlar (Barber-Agakov, DV, NWJ, InfoNCE):** $I(X; Y)$ üzerinde garantili bir anakütle alt sınırını en büyüklemek üzere yardımcı bir kod çözücü veya $T(x, y)$ eleştirmeni eğitir.

<!--en:978dc099-->
::: {.slide title="Kıyas Testi: Gauss Çifti ve Üstel-PMI Kuyrukları"}

<!--en:b5925f69-->
[Kesin Referans ve Ağır Kuyruklu Oranlar]{.kicker}

<!--en:4f724dbc-->
Tahmin edicileri tam bir referans değere karşı sınamak için $I(X; Y) = -\tfrac12\log(1 - \rho^2)$ olan ve noktasal karşılıklı bilgisi karesel çıkan $\rho$ korelasyonlu standart iki değişkenli $(X, Y)$ Gauss çiftini kullanıyoruz:

<!--en:2b0aa803-->
- **İki temel özdeşlik:** Ortak $(x, y) \sim P_{X,Y}$ çekilişleri altında $\mathbb{E}_{P_{X,Y}}[\textrm{pmi}(x, y)] = I(X; Y)$ sağlanır. Bağımsız $(x, y) \sim P_X \otimes P_Y$ çekilişleri altında ($y$ dizisini bir dizin kaydırarak oluşturulur) $\mathbb{E}_{P_X \otimes P_Y}[e^{\textrm{pmi}(x, y)}] = 1$ olur, ancak $\textrm{Var}_{P_X \otimes P_Y}(e^{\textrm{pmi}}) = e^{2I} - 1$ varyansı $I$ ile birlikte patlar.

<!--en:47280868-->
::: {.slide title="Yerine Koyma Histogramları: İki Rakip Yanlılık"}

<!--en:0671d19d-->
[Kaba Kutulama ve Sonlu Örneklem Gürültüsü]{.kicker}

<!--en:437422dc-->
Her ekseni eşit genişlikli $b$ kutuya bölüp $b \times b$ deneysel frekans tablosuna ayrık karşılıklı bilgi uygulamak birbirine zıt iki hatayı ve sert bir $\log b$ tavanını tetikler:

<!--en:f5e72409-->
- **Kaba kutularda aşağı yönlü veri işleme yanlılığı:** Veri işleme eşitsizliği gereği $I(X_{\textrm{bin}}; Y_{\textrm{bin}}) \le I(X; Y)$ olur. Kutu genişliği ($\approx 9/b$) koşullu yayılım olan $\sqrt{1 - \rho^2}$ değerini ($\rho = 0.99$ için $0.14$) aştığında kutulama ince bağımlılığı yok eder.

<!--en:615253a7-->
- **İnce kutularda yukarı yönlü sonlu örneklem yanlılığı:** Deneysel hücre frekansları bağımsızlık etrafında rastgele dalgalanır ve $D_{\textrm{KL}} \ge 0$ olduğundan örnekleme gürültüsü her zaman pozitif karşılıklı bilgi kılığına bürünür.

<!--en:5f65dd5e-->
::: {.slide title="Koordinat Duyarlılığı ve Sıra Tabanlı Kutulama"}

<!--en:4c1d16b8-->
[1B Uzayda Izgara Bozulmasının Giderilmesi]{.kicker}

<!--en:7b325718-->
Gerçek $I(X; Y)$ değeri herhangi bir bire bir örten $X \mapsto \phi(X)$ dönüşümüne karşı değişmez olsa da $X \mapsto X^3$ küp dönüşümü örneklem aralığını $\pm 90$ sınırına gerer ve noktaların $90\%$ kadarını eşit genişlikli 2–3 kutuya sıkıştırır. Sıralanmış **sıra değerlerini** kutulamak monoton dönüşümler altında tam değişmezliği geri kazandırır:

<!--en:99514537-->
**Histogramlar Neden $d = 2$ Boyutunda Durur:** Eksen başına $b = 10$ kutuyla iki $d$ boyutlu vektör için ortak ızgara $b^{2d} = 10^{2d}$ hücreye ($d = 5$ için $10^{10}$ hücreye) sahiptir ve hemen her hücreyi boş bırakır.

<!--en:c9b0ec59-->
::: {.slide title="KSG Uyarlamalı En Yakın Komşu Tahmin Edicisi"}

<!--en:aed88951-->
[Yerel Chebyshev Kutuları ve Şeritleri]{.kicker}

<!--en:3bb72e94-->
**Kraskov-Stögbauer-Grassberger (KSG)** tahmin edicisi sabit ızgaraları örneklem yoğunluğuna uyarlanmış yerel kutularla değiştirir:

<!--en:290afaf8-->
- **Ortak Chebyshev ($\ell_\infty$) kutusu:** $i$ noktası etrafında $\max(\|x - x_i\|_\infty, \|y - y_i\|_\infty)$ altında $m$. en yakın komşusuna olan $r_i$ uzaklığını bularak ortak kütlenin $\approx m/n$ kesrini çevreleyin.

<!--en:3f2ed7be-->
- **Bire bir aynı $r_i$ yarıçapında marjinal şeritler:** $\|x_j - x_i\|_\infty < r_i$ sağlayan $n_x^{(i)}$ noktalarını ve $\|y_j - y_i\|_\infty < r_i$ sağlayan $n_y^{(i)}$ noktalarını sayın. $(2r_i)$ kenar uzunlukları $\frac{m/n}{(n_x/n)(n_y/n)}$ oranında sadeleşir.

<!--en:e1539f2e-->
- **Digama yanlılık düzeltmesi ($\psi = \Gamma'/\Gamma$):**
  $$\hat{I}_{\textrm{KSG}} = \psi(m) + \psi(n) - \overline{\psi(n_x + 1) + \psi(n_y + 1)}$$

<!--en:ee13d3f0-->
::: {.slide title="KSG Gerçekleştirimi ve Örneklem Tavanının İspatı"}

<!--en:300be232-->
[Tam Digama Üst Sınırı]{.kicker}

<!--en:55b636e2-->
$r_i$ yarı genişlikli ortak $\ell_\infty$ kutusunun kesin olarak içindeki her nokta hem $\|x_j - x_i\|_\infty < r_i$ hem de $\|y_j - y_i\|_\infty < r_i$ sağladığından her iki marjinal şerit en az $m - 1$ nokta tutar ($n_x^{(i)}, n_y^{(i)} \ge m - 1$). $\psi$ artan olduğundan:

<!--en:fbdc1711-->
::: {.slide title="KSG Yüksek Boyutlarda Neden Çöker?"}

<!--en:faecdb0d-->
[Boyutluluk Laneti]{.kicker}

<!--en:c118d7e9-->
$\rho = 0.9$ Gauss çiftinin $d$ bağımsız kopyası üzerinde (gerçek $I = 0.830\,d\text{ nats}$), KSG ($n = 2{,}000, m = 5$) $d \le 2$ için doğrudur ama $d \ge 8$ için $6.09$ natlık örneklem tavanının çok altında, $3\text{ nats}$ düzeyinin altında duraksar:

<!--en:12cab317-->
- **Yerel sabitliğin geometrik çöküşü:** $2d$ boyutta örneklerin $m/n = 0.0025$ kesrini yakalamak her eksenin $(m/n)^{1/(2d)}$ kadarını ($d = 1$ için $5\%$, $d = 16$ için $83\%$) kaplayan bir kutu gerektirir ve $7\%$ genişliğindeki koşullu kuşağı bulandırır.

<!--en:356ffa82-->
::: {.slide title="McAllester-Stratos Dağılımdan Bağımsız Sınırı"}

<!--en:14a43fd0-->
[Dört Adımlı Çakışma İspatı]{.kicker}

<!--en:689079ad-->
- **Teorem (McAllester ve Stratos, 2020):** Tüm dağılımlar için $\Pr(B(S_n) \le I(X; Y)) \ge 0.95$ sağlayan dağılımdan bağımsız her $B(S_n)$ tahmin edicisi $\mathcal{O}(\log n)$ ($\approx 2\log n$) ile üstten sınırlıdır.

<!--en:79f1042f-->
- **Doğum günü çakışması ispatı:** Tekdüze $M = n^2$ sembol üzerinde ($H = 2\log n$) tüm $n$ çekiliş $> 1/2$ olasılıkla birbirinden farklıdır; bu da etikete duyarsız her sınırı çakışmasız *her* örneklemde $\le 2\log n$ çıktısı vermeye zorlar.

<!--en:5d05a658-->
::: {.slide title="Derin Ağ Sıkıştırma Tartışmasının Çözümlenmesi"}

<!--en:020fa673-->
[Kutulanmış Aktivasyonlar Gerçekte Neyi Ölçer?]{.kicker}

<!--en:937cfdc7-->
Deterministik bir ağda $Z_{\textrm{bin}} = f_{\textrm{bin}}(X)$ kutulanmış aktivasyonları $H(Z_{\textrm{bin}} \mid X) = 0$ sağlar, dolayısıyla:

<!--en:15f5eaac-->
- **Doygunluk ve gerçek karşılıklı bilgi:** Ağırlıklar büyüdükçe $\tanh(z)$ fonksiyonu $\pm 1$ yakınında doyuma ulaşarak girdileri iki uç histogram kutusuna çökertir ve $H(Z_{\textrm{bin}})$ değerini düşürür; buna karşılık ReLU doyuma ulaşmaz ve kutulanmamış gerçek $I(X; Z)$ asla düşmez.

<!--en:01a363c9-->
::: {.slide title="Değişimsel Alt Sınırlar: Optimizasyon Olarak Tahmin"}

<!--en:6c9fd280-->
[Poole vd. Birleşik Çerçevesi]{.kicker}

<!--en:71c5bb24-->
- **Barber-Agakov (BA):** $I(X; Y) \ge H(X) + \mathbb{E}[\log q(x \mid y)]$ sınırını belgelemek için normalleştirilmiş bir $q(x \mid y)$ kod çözücüsü kullanır.

<!--en:50c3fec2-->
- **Donsker-Varadhan (DV / MINE) ve NWJ:** Kısıtsız bir skaler $T(x, y)$ eleştirmeni kullanır ($T^* = \textrm{pmi} + c$), ancak $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I} - 1$ varyans patlamasından etkilenir.

<!--en:954b9516-->
- **InfoNCE (Karşıtsal):** $e^{T(x,y)}$ değerini yığın içi $N$ aday üzerinde normalleştirerek düşük varyans karşılığında düzgün bir $\log N$ tavanını kabul eder.

<!--en:bd6925d3-->
::: {.slide title="Barber-Agakov Değişimsel Kod Çözücü Sınırı"}

<!--en:b5b5ead6-->
[Yeniden Yapılandırma Bilgiyi Belgeler]{.kicker}

<!--en:1285afb2-->
$I(X; Y) = H(X) - H(X \mid Y) = H(X) + \mathbb{E}[\log p(x \mid y)]$ içindeki bilinmeyen gerçek $p(x \mid y)$ sonsalını hesaplanabilir herhangi bir $q(x \mid y)$ kod çözücüsüyle değiştirmek **Barber-Agakov sınırını** (2003) verir:

<!--en:87f96f56-->
- **Tam gevşeklik payı:** Sınırı $I(X; Y)$ değerinden çıkarmak, ancak ve ancak $q(x \mid y) = p(x \mid y)$ olduğunda sıfırlanan $\mathbb{E}_{y \sim P_Y}\big[D_{\textrm{KL}}(p(\cdot \mid y) \,\|\, q(\cdot \mid y))\big] \ge 0$ terimini bırakır.

<!--en:8f9bf1c3-->
- **Sabit varyanslı MSE kod çözücüsünün cezası:** Birim varyanslı Gauss çiftimiz üzerinde ($h(X) = \tfrac12\log(2\pi e)$) sabit varyanslı bir $q(x \mid y) = \mathcal{N}(x; ay, 1)$ Gauss kod çözücüsü $a^* = \rho$ noktasında $\tfrac12 - \tfrac12\mathbb{E}[(X - aY)^2] = \rho^2/2$ belgeler: $\rho = 0.9$ için $0.830\text{ nats}$ değerinin yalnızca $0.405$ kadarını yakalar ve $\rho \to 1$ iken bile $0.5\text{ nats}$ sınırını asla aşamaz.

<!--en:79749cb0-->
::: {.slide title="Donsker-Varadhan (DV) ve MINE Eleştirmen Sınırı"}

<!--en:d9005362-->
[H(X) Olmadan Üstel Eğme]{.kicker}

<!--en:081c4f12-->
Eğilmiş $\tilde{q}(x) = q(x)e^{T(x)} / Z$ ($Z = \mathbb{E}_Q[e^T]$) yoğunluğuyla DV açığı $D_{\textrm{KL}}(P \| \tilde{Q}) \ge 0$ değerine eşittir:

<!--en:6d44a99d-->
- **MINE özelleştirmesi:** $P = P_{X,Y}$ ve $Q = P_X \otimes P_Y$ koymak $T^*(x, y) = \textrm{pmi}(x, y) + c$ noktasında $I(X; Y)$ değerine ulaşır.

<!--en:a920a910-->
- **NWJ doğrusallaştırması:** $\log Z \le Z/e$ uygulamak $\mathbb{E}_P[T] - e^{-1}\mathbb{E}_Q[e^T]$ verir ($T^* = 1 + \textrm{pmi}$ için sıkıdır ve mini yığınlarda yansızdır).

<!--en:8019bfb7-->
::: {.slide title="NWJ Sınırı: Yansız Yığın Tahminleri"}

<!--en:c65e3e4e-->
[Logaritmanın Doğrusallaştırılması]{.kicker}

<!--en:32e320ee-->
Donsker-Varadhan sınırında $-\log \mathbb{E}_Q[e^T]$ içindeki dış logaritma, $\overline{T} - \log \overline{e^T}$ mini yığın tahminlerini **yukarı yönlü yanlı** yapar (Jensen eşitsizliği gereği $\mathbb{E}[\log \overline{e^T}] < \log \mathbb{E}[e^T]$). ($Z = e$ noktasında sıkı olan) $\log Z \le Z/e$ teğet eşitsizliğini uygulamak ikinci terimi doğrusallaştırarak **NWJ sınırını** (Nguyen, Wainwright ve Jordan, 2010) üretir:

<!--en:6cec4214-->
- **§{sec_mdl-divergences-distances} içindeki $f$-GAN dualitesiyle bağlantı:** $e^{-1}\mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ yazmak, NWJ sınırının $f(u) = u\log u$ ($f^*(t) = e^{t-1}$) için $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ Fenchel-Young eleştirmen sınırıyla bire bir aynı olduğunu gösterir.

<!--en:94f2410a-->
- **Sabitlenmiş toplamsal sabit:** DV'nin aksine $T$ fonksiyonunu kaydırmak $\log Z - Z/e$ farkını değiştirir; NWJ $I(X; Y)$ eşitliğine tek biçimde $T^*(x, y) = 1 + \textrm{pmi}(x, y)$ noktasında ($Z = \mathbb{E}_Q[e^{1+\textrm{pmi}}] = e$ iken) ulaşır.

<!--en:9098c598-->
- **Yansız ama ağır kuyruklu:** Beklentiyi hiçbir $\log$ sarmadığından NWJ'nin mini yığın ortalamaları tam yansızdır, ancak patlayıcı $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I} - 1$ varyansından muzdariptir.

<!--en:b9391a22-->
::: {.slide title="InfoNCE: Karşılıklı Bilgi Sınırı Olarak Karşıtsal Erişim"}

<!--en:1f2858b1-->
[Yığın İçi Softmax Sınıflandırması]{.kicker}

<!--en:d678f137-->
Normalleştirilmemiş bir $e^{T(x, y)}$ üstelinin ortalamasını almak yerine **InfoNCE** (van den Oord vd., 2018), $p(y \mid x)$ dağılımından çekilen bir pozitif eş $y_1 = y^+$ ve $P_Y$ dağılımından bağımsız ve özdeş dağılımlı çekilen $N - 1$ negatif $y_{2:N}$ olmak üzere $N$ adaylık bir torba *içinde* $e^{T}$ değerini normalleştirir:

<!--en:1a3b8aba-->
- **Karşıtsal çapraz entropi kaybı:**
  $$\mathcal{L}_{\textrm{NCE}} = -\mathbb{E}\!\left[\log\frac{e^{T(x, y^+)}}{e^{T(x, y^+)} + \sum_{j=2}^N e^{T(x, y_j)}}\right]$$

<!--en:794ad171-->
- **Karşılıklı bilgi alt sınırı:**
  $$\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}} \le I(X; Y)$$

<!--en:af61d567-->
- Öz-normalleştirmeli softmax her yığın terimini en fazla $\log N$ düzeyinde tutar ($\gamma$ oranı $(0, N]$ aralığındadır).

<!--en:db2612d9-->
::: {.slide title="InfoNCE Alt Sınırının Üç Adımlı İspatı"}

<!--en:a7e0578e-->
[N Adaylık Torba Üzerinde Barber-Agakov]{.kicker}

<!--en:9fc3e11d-->
$Y_1 = Y^+$ ve $Y_{2:N} \sim P_Y^{\otimes(N-1)}$ ile kurulan $V = (Y_1, \ldots, Y_N)$ torbası için:

<!--en:c209660c-->
- **Neden çalışır:** Bağımsız negatifler sıfır karşılıklı bilgi ekler ($I(X; V) = I(X; Y_1)$) ve $p(v) = \prod_j p_Y(y_j)$ çarpımının permütasyon simetrisi gereği $q(v \mid x) = p(v)\frac{N e^{T(x,y_1)}}{\sum_j e^{T(x,y_j)}}$ integrali $1$ değerini verir.

<!--en:f0e73911-->
::: {.slide title="InfoNCE Neden ln N Tavanının Altında Yumuşakça Bükülür?"}

<!--en:d921038d-->
[Tam Eleştirmen Gevşeklik Analizi]{.kicker}

<!--en:143db7f7-->
InfoNCE kaybı herhangi bir $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$ eleştirmeniyle en küçüklenir. $\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}}$ içinde $T = \textrm{pmi}$ koymak tam anakütle gevşeklik payını açığa çıkarır:

<!--en:2d9cb14c-->
- **Yumuşak-minimum yaklaşıklığı:** Payda ortalamasında $N - 1$ bağımsız negatifin her biri $\mathbb{E}[e^{\textrm{pmi}(x, y_j)}] = 1$ beklentisine sahipken tipik bir pozitif çift $\frac{1}{N}e^{\textrm{pmi}(x, y^+)} \approx \frac{e^I}{N}$ katkısı yapar:
  $$\hat{I}_{\textrm{NCE}} \approx I - \log\!\left(1 + \frac{e^I}{N}\right) = -\log\!\left(e^{-I} + \frac{1}{N}\right)$$

<!--en:fdc89362-->
- **InfoNCE neden erken bükülür:** Tam $I = \log N$ noktasında ($e^I/N = 1$ iken) pozitif örnek ile $N-1$ negatif örnek paydaya eşit katkı yapar ve geriye $\hat{I}_{\textrm{NCE}} \approx \log N - \ln 2$ bırakır (tavanın $0.69\text{ nats}$ altına düşer).

<!--en:aa01da40-->
::: {.slide title="Farklı N Değerlerinde Düzgün InfoNCE Tavanının Simülasyonu"}

<!--en:4e179240-->
[Yığın Büyüklükleri N = 16, 128, 1024]{.kicker}

<!--en:e3975872-->
$N \in \{16, 128, 1024\}$ için $T^* = \textrm{pmi}$ tam eleştirmeniyle gerçek $I(X; Y) \in [0.25, 7]$ aralığını taramak, her eğrinin $-\log(e^{-I} + 1/N)$ düzgün minimumunu $0.1\text{ nat}$ hata payı içinde izlediğini doğrular:

<!--en:a2e2ab40-->
::: {.slide title="DV ve NWJ Sınırlarında Aç Kalmış ve İsabetli Yığınlar"}

<!--en:2e4ca39f-->
[Normalleştirilmemiş Eleştirmenler ln N Üzerinde Neden Patlar?]{.kicker}

<!--en:183fb29f-->
- **$P_X \otimes P_Y$ altında nadir çift piyangosu:** Makul bir çift ($\textrm{pmi} \approx I$, ağırlık $e^I$) şans eseri $\sim e^{-I}$ olasılıkla ortaya çıkar; bu nedenle $N$ negatiflik bir yığın ortalama $N e^{-I}$ isabet görür.

<!--en:44682e3d-->
- **Aç kalmış ve isabetli yığınlar ($I > \log N \implies N e^{-I} < 1$):** Çoğu yığın *aç kalmıştır* ($\overline{e^{\textrm{pmi}}} \ll 1$) ve DV ile NWJ'nin $I$ değerini büyük ölçüde aşmasına yol açar; nadir *isabetli* yığınlar ise $\sqrt{(e^{2I}-1)/N}$ standart sapmasıyla patlar.

<!--en:ac57db4d-->
::: {.slide title="Tam Eleştirmenler Üzerinde DV, NWJ ve InfoNCE Karşılaştırması"}

<!--en:acdaadf7-->
[200 Yığınlık Çeyreklik Deneyi]{.kicker}

<!--en:fb8067ed-->
Tam eleştirmenlerle $N = 128$ büyüklüğünde $200$ yığını değerlendirmek, $I > 3$ olduğunda DV ve NWJ'nin kararsızlaştığını, InfoNCE'nin ise çeyrekler açıklığını $0.1\text{ nat}$ altında tuttuğunu gösterir:

<!--en:eef09ce0-->
::: {.slide title="Tam Eleştirmenler Üzerinde DV, NWJ ve InfoNCE Karşılaştırması (Devamı)"}

<!--en:acdaadf7-2-->
[200 Yığınlık Çeyreklik Deneyi]{.kicker}

<!--en:d4e3693a-->
Çizimin arkasındaki ortancalar ve çeyrekler açıklıkları; son iki sütun uyumsuz çiftlerinin ortalaması $e^{\textrm{pmi}} < 0.1$ olan yığınların payı ile $e^{\textrm{pmi}} \ge N$ sağlayan uyumsuz bir çift barındıran yığınların payını verir:

<!--en:1b9f5953-->
::: {.slide title="Çift Kodlayıcılı Karşıtsal Eleştirmen Eğitimi"}

<!--en:1fab1f24-->
[Ayrılabilir İç Çarpım Mimarisi]{.kicker}

<!--en:cdae6b2b-->
Uygulamada $\textrm{pmi}(x, y)$ bilinmez. SimCLR ve CLIP gibi sistemler $g, h : \mathcal{X} \to \mathbb{R}^d$ gömmeleriyle $T(x, y) = g(x)^\top h(y)$ biçiminde **ayrılabilir çift kodlayıcılı bir eleştirmen** eğitir ve tüm $N \times N$ yığın içi puanları tek bir matris çarpımıyla ($N^2$ yerine $2N$ kodlayıcı geçişiyle) hesaplar:

<!--en:2dee848c-->
::: {.slide title="Çift Kodlayıcılı Karşıtsal Eleştirmen Eğitimi (Devamı)"}

<!--en:1fab1f24-2-->
[Ayrılabilir İç Çarpım Mimarisi]{.kicker}

<!--en:aa1701de-->
::: {.slide title="Çift Kodlayıcılı Eleştirmenin InfoNCE ile Eğitilmesi"}

<!--en:1fab1f24-3-->
[Ayrılabilir İç Çarpım Mimarisi]{.kicker}

<!--en:7093700e-->
::: {.slide title="Eleştirmen Hatasını Sınır Gevşekliğinden Ayrıştırma"}

<!--en:2fd8f035-->
[Yığın Büyüklükleri Boyunca Öğrenilmiş ve Tam Eleştirmen]{.kicker}

<!--en:25e9cd56-->
Eğitilmiş çift kodlayıcılı eleştirmenimizi $\rho = 0.99$ ($I = 1.96\text{ nats}$) düzeyinde ayrılmış yığınlar üzerinde tam $\textrm{pmi}$ eleştirmeniyle birlikte değerlendirmek, ağ yaklaşıklık hatasını sınır gevşekliğinden ayırır:

<!--en:3be28ea1-->
- **Sınır gevşekliği ve sıcaklık tavanı:** Öğrenilmiş eleştirmen her $N$ değerinde tam eleştirmenle $0.02\text{ nats}$ içinde örtüşür; bu da $N = 8$ ($\ln 8 = 2.08 > 1.96$) için okunan $\approx 1.4\text{ nat}$ değerinin saf düzgün minimum gevşekliği olduğunu kanıtlar. Ayrıca $T(x, y) = \mathrm{sim}(z_x, z_y)/\tau \in [-1/\tau, 1/\tau]$ kosinüs benzerliğinde puan farkı en fazla $2/\tau$ olduğundan $\hat{I}_{\textrm{NCE}} < 2/\tau$ biçiminde ikinci bir tavan ortaya çıkar.

<!--en:70827540-->
::: {.slide title="Karşılıklı Bilgi Tahmini ve Öğrenme İçin Uygulama İlkeleri"}

<!--en:d0ed0cf6-->
[Ne Zaman Saymalı, Ne Zaman Sınırlamalı?]{.kicker}

<!--en:71d4d3a1-->
Araştırma ve mühendislikte bir karşılıklı bilgi tahmin edicisini nasıl seçmeli ve yorumlamalısınız?

<!--en:f3a9c78a-->
- **Düşük boyut ($d \le 2$) ve ılımlı bağımlılık ($I \lesssim 4\text{ nats}$):** $\sim 0.1\text{ nat}$ hata payı içinde doğrudan ve ayar gerektirmeyen parametrik olmayan ölçüm için **KSG en yakın komşularını** (veya 1B'de sıra histogramlarını) kullanın.

<!--en:cd60349d-->
- **Yüksek boyutlu temsiller ($d \gg 2$):** $\mathcal{O}(\log n)$ McAllester-Stratos engeli ve üstel kutu büyümesi nedeniyle doğrudan tahmin olanaksızdır. Geniş $N$ negatif havuzlarıyla **InfoNCE** kullanın ve $\log N - \mathcal{L}_{\textrm{NCE}}$ değerini kesinlikle belgelenmiş bir alt sınır olarak yorumlayın.

<!--en:254624b7-->
- **$I \gtrsim \log N - 2$ olduğunda normalleştirilmemiş üstel eleştirmenlerden (DV / NWJ) kaçının:** Mini yığınlarda $\log N$ üzerindeki değerleri raporlayabiliyormuş gibi görünmeleri, aç kalmış yığınlardan kaynaklanan yukarı yönlü yanlılığın ve $\mathcal{O}(e^I/\sqrt{N})$ standart sapmasının bir yan ürünüdür.

<!--en:e33d50bc-->
- **Daha yüksek karşılıklı bilgi her zaman daha iyi temsil demek değildir (Tschannen vd., 2020):** Hedef görev doğrusal sonda doğruluğu, kodlayıcının tümevarımsal yanlılıklarına ve eleştirmenin $\tau$ sıcaklığına güçlü biçimde bağlıdır ve çoğu zaman daha gevşek karşılıklı bilgi sınırları altında zirve yapar.

<!--en:1b461429-->
::: {.slide title="Kavram Kontrolü: KSG, Sıcaklık ve Sınır Gevşekliği"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:75b69e39-->
Karşılıklı bilgi tahmini ve karşıtsal sınırlara ilişkin kavrayışınızı sınayın:

<!--en:27ccffbc-->
1. **Deterministik kopyalar üzerinde KSG:** $Y = X \sim \mathcal{N}(0, 1)$ olan sürekli bir çiftin (gerçek $I(X; Y) = \infty$) $n = 2{,}000$ örneği üzerinde $m = 5$ komşuyla KSG çalıştırıyorsunuz. KSG hangi sayısal değeri döndürür ve neden?

<!--en:cbcd1e13-->
2. **Kosinüs sıcaklık tavanı:** Yığın büyüklüğü $N = 256$ ve $\mathrm{sim} \in [-1, 1]$ olmak üzere kosinüs eleştirmeni $T(x, y) = \mathrm{sim}(z_x, z_y)/\tau$ kullanan SimCLR'de, kısıtsız bir eleştirmene kıyasla $\tau = 0.5$ sıcaklığında ulaşılabilecek en büyük $\hat{I}_{\textrm{NCE}}$ değeri nedir?

<!--en:929db1fa-->
3. **Karşıtsal açığın tanısı:** Gerçek $I(X; Y) = 1.96\text{ nats}$ olan bir veri kümesinde $N = 8$ ($\ln 8 = 2.08\text{ nats}$) ile eğittiğiniz InfoNCE eleştirmeni $\hat{I}_{\textrm{NCE}} = 1.40\text{ nats}$ raporluyor. $\ln 8 > 1.96$ olmasına karşın neden $0.56\text{ nats}$ eksik kalır?

<!--en:bcce5d29-->
::: {.slide title="Kavram Kontrolü: KSG, Sıcaklık ve Sınır Gevşekliği (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:87a3618e-->
1. **KSG tavanı:** $Y = X$ olduğunda ortak Chebyshev uzaklığı marjinal uzaklığa eşit olur; bu nedenle her marjinal şerit yalnızca kutunun içindeki $m - 1 = 4$ noktayı barındırır ve $\psi(2000) - \psi(5) = 6.09\text{ nats} \approx \ln(400)$ değerini döndürür.

<!--en:b6c0abeb-->
2. **Sıcaklık ve yığın tavanı:** Kısıtsız bir eleştirmen $\ln 256 = 5.55\text{ nats}$ ile sınırlıdır. $\mathrm{sim} \in [-1, 1]$ ve $\tau = 0.5$ olduğunda puanlar en fazla $2/\tau = 4$ kadar farklılaşır; dolayısıyla $\mathcal{L}_{\textrm{NCE}} \ge \ln(1 + 255 e^{-4}) = 1.74$ ve $\hat{I}_{\textrm{NCE}} \le 5.55 - 1.74 = 3.81 < 2/\tau = 4\text{ nats}$ olur (sıcaklık yığın büyüklüğünden önce bağlayıcı hale gelir).

<!--en:0c20f6ff-->
3. **Düzgün minimum gevşekliği:** $T^* = \textrm{pmi}$ tam eleştirmeninde bile pozitif örnek, ortalaması $1$ olan $N-1$ negatifle birlikte kendi paydasının içinde yer alır ve $-\ln(e^{-1.96} + 1/8) = 1.33\text{ nats}$ verir; bu eksiklik eleştirmen başarısızlığı değil sınırın içsel gevşekliğidir.

<!--en:a6666aae-->
::: {.slide title="Özet: Karşılıklı Bilgi Tahmin Edicileri ve Sınırları"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:309ab664-->
| Tahmin Edici / Sınır | Matematiksel Formül | Tavan / Varyans Ölçeklenmesi | En İyi Rejim ve Başlıca Tuzak |

<!--en:5b7ce624-->
| **Histogram / Sıralar** | $b \times b$ ızgara üzerinde $\sum_{i,j} \hat{p}_{ij}\log\frac{\hat{p}_{ij}}{\hat{p}_i\hat{p}_j}$ | $\le \log b$; $\mathbb{R}^{2d}$ içinde $b^{2d}$ hücre | 1B sıra histogramları koordinat değişmezdir; $d > 2$ için başarısız olur |

<!--en:cb0a793c-->
| **KSG Komşuları** | $\psi(m) + \psi(n) - \overline{\psi(n_x+1) + \psi(n_y+1)}$ | $\le \psi(n) - \psi(m) \approx \log(n/m)$ | $d \le 2$ için altın standart; kutular $(m/n)^{1/(2d)}$ genişliğe yayılır ve yüksek $d$'de başarısız olur |

<!--en:57adffc5-->
| **McAllester-Stratos** | Dağılımdan bağımsız herhangi bir %95 alt sınır $B(S_n)$ | $B(S_n) \le \mathcal{O}(\log n)$ ($\approx 2\log n$) | Model varsayımları olmadan yüksek $I$ belgelemenin olanaksız olduğunu kanıtlar |

<!--en:b34f0b35-->
| **Barber-Agakov** | $H(X) + \mathbb{E}_{P_{X,Y}}[\log q(x \mid y)]$ | Gevşeklik $\mathbb{E}_y[D_{\textrm{KL}}(p(\cdot\mid y) \| q(\cdot\mid y))]$ | Sınıflandırıcılar için $I \ge \log k - L$ belgeler; $H(X)$ değerinin bilinmesini gerektirir |

<!--en:7ca6d38b-->
| **DV (MINE) ve NWJ** | $\mathbb{E}_P[T] - \log \mathbb{E}_Q[e^T]$; $\mathbb{E}_P[T] - e^{-1}\mathbb{E}_Q[e^T]$ | Tavan yoktur ama $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I}-1$ | $I \gtrsim \log N$ olduğunda aç kalmış mini yığınlar hedefi büyük ölçüde aşar |

<!--en:13837ea8-->
| **InfoNCE** | $\log N + \mathbb{E}\big[\log\frac{e^{T(x,y^+)}}{\sum_{j=1}^N e^{T(x,y_j)}}\big]$ | $\le \min(\log N, 2/\tau)$; $\approx -\log(e^{-I}+1/N)$ | SimCLR/CLIP'in düşük varyanslı temel aracı; $\log N$ düzeyinde düzgün biçimde doyuma ulaşır |
