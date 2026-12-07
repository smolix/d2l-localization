<!--en:59be8661-->
# Rastgele Değişkenler

<!--en:8312be12-->
:numref:`sec_prob` içinde olasılığı sayarak kurduk. Bir zarın altı yüzü vardır, bir etiket on sınıftan birine aittir ve bir olayın olasılığı sonuçlarının olasılıklarının toplamından ibarettir. Bir sinir ağının çalıştığı sayıların çoğu böyle değildir. Bir piksel yoğunluğu, ilklemede çekilen bir ağırlık veya bir difüzyon modelinin bir görüntüye eklediği Gauss gürültüsü bir aralıktaki herhangi bir değeri alabilir ve tek tek sıralanamayacak kadar çok değer vardır. Öyleyse bunlardan tek bir tanesinin olasılığı nedir?

<!--en:30c68742-->
Yuvarlak bir hedef tahtasına, tahtanın herhangi bir yerine eşit olasılıkla düşecek kadar özensizce atılan bir dart oku düşünün ve okun merkezden yarıçapın yarısı kadar uzakta durduğunu varsayın. Bunun ne kadar olası olduğu sorulduğunda uzaklığı yuvarlarız (örneğin $0.45$ ile $0.55$ yarıçap arasına); bu da yaklaşık onda bir gerçekleşir. Bir basamak daha fazla hassasiyet istemek olasılığı on kat küçültür, bir basamak daha istemek yeniden on kat küçültür. Sonsuz sayıda basamakla olasılık sıfırdır; oysa ok açıkça bir yere saplanmıştır.

<!--en:a104fe7b-->
Çıkış yolu, tek bir noktanın olasılığını sormayı bırakıp bunun yerine o noktanın yakınında olasılığın ne kadar hızlı biriktiğini sormaktır. Aralığı her on kat daralttığımızda olasılığı da on kat düşer; dolayısıyla olasılığın genişliğe oranı sabit kalır. Birim uzunluk başına düşen bu olasılık *yoğunluktur*. Onun sayesinde ayrık olasılığın tüm araçları, toplamların yerini integrallerin almasıyla sürekli değişen büyüklüklere taşınır.

<!--en:80bd6322-->
Aşağıda anlatılanların bir kısmı, artık sürekli değişkenlere genişletilmiş ve ispatlarla desteklenmiş olarak :numref:`sec_prob` içeriğini yeniden ziyaret eder: ortalama ve varyansı orada zaten motive etmiştik, bu yüzden doğrudan sürekli biçimlerine ve cebirine geçiyoruz. Bunların yanı sıra yoğunluğun kendisini, birikimli dağılım fonksiyonundan örnek çekmek için genel bir yöntemi, Markov ve Chebyshev kuyruk sınırlarını ve kuyrukları her iki sınırı da bozacak kadar ağır olan çan biçimli bir yoğunluğu tanıtıyoruz. Bu bölümden yalnızca iki sonuç çıkaracaksanız bunları yoğunluk ile birikimli dağılım fonksiyonu arasındaki :eqref:`eq_mdl-cdf_deriv` ilişkisi ve bu ana bölümdeki diğer tüm kuyruk sınırlarının kendisinden türediği :eqref:`eq_mdl-markov` Markov eşitsizliği yapın. Bölüm boyunca dart okunu izleyerek tek bir sayıya, yani merkezden uzaklığına odaklanıyor; iki koordinatını ve yoğunluk dönüşümlerini :numref:`sec_mdl-joint-distributions` içine bırakıyoruz.

<!--en:dda2e5ce-->
## Yoğunluklar

<!--en:57cc73a4-->
Yoğunluk fikrini üç adımda geliştiriyoruz: önce tek bir noktada, giderek daralan kutuların limiti olarak; sonra bir aralık üzerinde, bir eğrinin altındaki alan olarak; son olarak da bu alanı biriktiren ve bize rastgele örnek çekmenin pratik bir yolunu da veren fonksiyon aracılığıyla.

<!--en:6498ae3d-->
### Kutulardan Yoğunluğa

<!--en:103b29bd-->
"Birim uzunluk başına olasılık" kavramını kesinleştirmek için önce okun belirli bir uzaklık aralığına düşme olasılığına ihtiyacımız vardır. $R$, okun yarıçapı $1$ olan bir tahtanın merkezinden uzaklığı olsun. Ok yarıçapı $r$ olan diske her isabet ettiğinde merkeze $r$ uzaklığı içinde kalır. Tahtanın her parçası eşit olasılıklı olduğundan bu olasılık, söz konusu diskin tahta alanından aldığı paydan ibarettir:

<!--en:508cb5eb-->
Yarıçapın yarısı alanın yalnızca dörtte birini kapladığı için olasılığın da yalnızca dörtte birini barındırır. Dolayısıyla merkezi $0.5$ noktasında olan $\epsilon$ genişlikli bir kutunun olasılığı $(0.5+\epsilon/2)^2-(0.5-\epsilon/2)^2=\epsilon$ olur ve açılış örneğimizdeki sayıları üretir:

<!--en:9d99c0bd-->
| kutu | genişlik $\epsilon$ | olasılık | olasılık $/\ \epsilon$ |

<!--en:7a713eb4-->
Her on kat daraltma olasılığı ona böler ve oranı değiştirmeden bırakır. İşte adlandırmak istediğimiz büyüklük bu limit orandır. Bir $X$ rastgele değişkeninin $x$ noktasındaki *olasılık yoğunluğu*, $x$ yakınında birim uzunluk başına düşen olasılıktır:

<!--en:016cbcc1-->
bu limitin var olduğu her yerde tanım geçerlidir. Eşdeğer olarak kısa bir aralık için olasılık yaklaşık olarak aralığın uzunluğu çarpı yoğunluktur:

<!--en:f8774122-->
burada hata $\epsilon$ değerinden daha hızlı küçülür. Bu ifade yoğunluğu her seferinde tek bir noktada betimler ve şimdilik ihtiyacımız olan tek şey budur; aralıklar cinsinden biçimsel tanımı bir sonraki alt bölümde vereceğiz. $(0,1)$ içindeki herhangi bir $r$ uzaklığında bulunan dart okumuz için $[r,r+\epsilon)$ aralığının olasılığı $(r+\epsilon)^2-r^2=2r\epsilon+\epsilon^2$ değeridir. $\epsilon$ genişliğine bölmek $2r+\epsilon$ verir ve $\epsilon\to 0$ limiti şunu ortaya koyar:

<!--en:d89b4852-->
Yoğunluk, $r$ yarıçapındaki çemberin çevresini yansıtacak biçimde merkezden kenara doğru doğrusal olarak büyür: dış kısımlarda daha fazla tahta alanı vardır. $r=0.5$ noktasında yoğunluk $1$'e eşittir ve yukarıdaki tablodaki oranla örtüşür.

<!--en:728a9fed-->
Yoğunluğun bir olasılık olmadığına dikkat edin. $r=0.9$ noktasında dart okunun yoğunluğu $1.8$ değerindedir ve $[0,0.1]$ aralığında herhangi bir yere eşit olasılıkla düşen bir değişken, toplam $1$ olasılığı $0.1$ uzunluğa sıkıştırdığı için bu aralıkta $10$ yoğunluğuna sahiptir. Bir yoğunluk negatif olmayan herhangi bir değeri alabilir; ancak toplam uzunluğu $1/10$ değerinden küçük bir küme üzerinde $10$'u aşabilir, aksi hâlde bu kümenin olasılığı $1$'i aşardı. Yoğunluğu tıpkı hız gibi bir değişim oranı olarak düşünün. Bir otomobilin hızı mesafenin ne kadar çabuk biriktiğini söyler, otomobilin ne kadar yol katettiğini değil. Aynı şekilde $r=0.9$ noktasındaki $1.8$ yoğunluğu da $r$ değeri $0.9$'u geçerken olasılığın ne kadar hızlı biriktiğini söyler, $0.9$ noktasının kendisinde ne kadar olasılık oturduğunu değil.

<!--en:accf86e3-->
Tek bir noktanın uzunluğu sıfır olduğundan taşıdığı olasılık da sıfırdır. Her $\epsilon>0$ için $x$ noktası $[x,x+\epsilon)$ içinde yer alır; dolayısıyla $P(X=x)$ en çok yaklaşık $\epsilon\,p(x)$ kadardır ve $\epsilon$ sıfıra küçülürken yok olur. Böylece yoğunluğa sahip her rastgele değişken için,

<!--en:e2863b97-->
Bu sonuç açılış bilmecemizi çözer: dart oku diğer her tam uzaklıkta olduğu gibi $0.5$ uzaklığına da sıfır olasılıkla düşer, yine de bir yere düşmek zorundadır. Sürekli olasılıkta olasılığı sıfır olan bir olay olanaksız değildir.

<!--en:e96f051d-->
Pozitif olasılık taşıyan tek bir noktaya *atom* denir. Yoğunluğa sahip bir değişkenin hiç atomu yokken zar atışı gibi ayrık bir değişken tamamen atomlardan oluşur. Bazı değişkenler her ikisini birden taşır. Örneğin standart normal bir girdiyle beslenen bir ReLU biriminin çıktısı $\tfrac12$ olasılıkla $0$'a eşittir (bir atom) ve geriye kalan yarı olasılığını bir yoğunlukla $(0,\infty)$ üzerine yayar (Alıştırma :exref:`ex_mdl-random-variables-rectified-gaussian` ayrıntıları işler).

<!--en:7de9bcf5-->
Yukarıdaki tablo tam bir alan formülünden geldi, ancak bir benzetimin hiçbir formüle ihtiyacı yoktur. Dairesel tahtaya tekdüze dart atmak için bir bilgisayar bunları çevreleyen $[-1,1]^2$ karesine tekdüze olarak atabilir ve yalnızca dairenin içine düşenleri tutabilir; bu işlem tahtanın her parçasını eşit olasılıklı bırakır. Aşağıda üç kutumuzun her birine düşen okların oranını sayıyor ve kutu genişliğine bölüyoruz.

<!--en:e4425d73-->
Beklendiği gibi her on kat daraltma oranı on kat düşürürken bölümü $1=p(0.5)$ yakınına sabitler. Tam tablonun gizlediği şey ise çok dar bir kutunun uygulamada ne kadar gürültülü hâle geldiğidir. Dört milyon okun kabaca $3.1$ milyonu tahtaya isabet eder ve bunların yalnızca yaklaşık $3{,}000$ tanesi $0.001$ genişlikli kutuya düşer; bu nedenle son oran çalıştırmadan çalıştırmaya yüzde birkaç dalgalanır.

<!--en:3400f33b-->
### Alan Olarak Olasılık

<!--en:f94348e3-->
Şimdiye dek yoğunluğu çok küçük aralıkların olasılıklarından okuduk. Şimdi yönü tersine çevirelim: bir yoğunluk verildiğinde tam bir aralığın olasılığını nasıl buluruz? Gerçel doğruyu $\epsilon$ genişlikli $[\epsilon i,\epsilon(i+1))$ kutularına bölün. :eqref:`eq_mdl-pdf_def` uyarınca her kutunun olasılığı kabaca $\epsilon\,p(\epsilon i)$ kadardır ve kutular ayrık olduğundan olasılıkları toplanır. Genişlik çarpı yükseklikleri toplamak bir Riemann toplamı oluşturur ve $\epsilon$ sıfıra küçülürken eğrinin altındaki alana, yani integrale (:numref:`sec_mdl-integral_calculus`) yaklaşır. $X$ bir gerçel değer almak zorunda olduğundan tüm kutular birlikte bir olasılığına sahiptir:

<!--en:7b9ae1b7-->
Yalnızca $a$ ile $b$ arasındaki kutuları toplamak bir aralığın olasılığının onun üzerindeki yoğunluk eğrisinin altında kalan alandan ibaret olduğunu düşündürür. Tam anlamıyla bu argüman bir ispattan ziyade motivasyondur: kabaca $1/\epsilon$ kutu vardır ve her biri $\epsilon$ değerine göre küçük olan tekil hataları yalnızca $x$ boyunca tekdüze biçimde küçülürlerse ihmal edilebilir bir toplama ulaşır. İşi sağlam bir zemine oturtmak için bu alan formülünü biçimsel tanımımıza dönüştürüyoruz.

<!--en:24c47a5d-->
**Tanım.** $p\ge0$ olduğunda ve tüm $a<b$ değerleri için aşağıdaki eşitlik sağlandığında bir $X$ rastgele değişkeni $p$ *yoğunluğuna sahiptir*:

<!--en:90a800ba-->
$a\to-\infty$ ve $b\to\infty$ limitlerini almak herhangi bir yoğunluğun altındaki toplam alanın $1$ olduğunu doğrular. Nitekim negatif olmama ($p\ge 0$) ve birim toplam alan olmak üzere bu iki koşul, bir fonksiyonun geçerli bir yoğunluk sayılması için gereken tek şeydir. :numref:`fig_mdl-prob-pdf-area` bu tanımı iki tepe noktalı bir yoğunluk üzerinde gösterir. Dart okumuz da bu testi geçer: $0\le a<b\le 1$ için $\int_a^b 2r\,dr=b^2-a^2$ integrali alana dayalı $P(a<R\le b)$ olasılığını geri verir ve $2r$ fonksiyonunun gerçekten onun yoğunluğu olduğunu doğrular. Özel olarak yarıçapın dış yarısına düşme olasılığı $\int_{0.5}^1 2r\,dr=1-0.25=0.75$ değeridir: tahtanın tam dörtte üçü merkezden yarıçapın yarısından daha uzakta yer alır.

<!--en:de85b065-->
![Bir $p(x)$ olasılık yoğunluğu. Eğrinin altındaki toplam alan $1$'dir; $X$'in $a$ ile $b$ arasındaki aralığa düşme olasılığı, üzerindeki taralı dilimin alanı olan $\int_a^b p(x)\,dx$ değeridir. Yoğunluğun kendisi bir olasılık değildir ($1$'i aşabilir); yalnızca bir aralık üzerindeki integrali olasılıktır.](../img/mdl-prob-pdf-area.svg)

<!--en:b8e5444e-->
### Birikimli Dağılım Fonksiyonu

<!--en:079a7c09-->
Çoğu zaman değerleri gerçek olasılıklar olan ve hem ayrık hem de sürekli değişkenleri aynı biçimde ele alan bir fonksiyonla çalışmak kullanışlıdır. $X$'in *birikimli dağılım fonksiyonu* (cumulative distribution function, CDF), $X$'in $x$ değerine veya daha aşağısına düşme olasılığını verir. $X$ değişkeninin bir yoğunluğu olduğunda bu değer, yoğunluğun $x$ solunda kalan alanından ibarettir:

<!--en:d09f4650-->
Başka bir deyişle $F$ gerçel doğruyu soldan sağa tarayarak ilerledikçe olasılığı biriktirir. $x\to-\infty$ iken $0$'dan başlar ve $x\to\infty$ iken $1$'e yükselir. Negatif olmayan $p$ yoğunluğu yalnızca alan eklediğinden hiçbir zaman azalamaz ve $X$ bir yoğunluğa sahip olduğunda $F$ süreklidir. Dart okumuz için bu fonksiyonu en başta hesaplamıştık: $r<0$ için $F(r)=0$, $0\le r\le 1$ için $F(r)=r^2$ ve $r>1$ için $F(r)=1$. Başladığımız yer bu fonksiyondu ve $2r$ yoğunluğu doğrudan ondan çıktı.

<!--en:26458abf-->
Yoğunluğun aksine birikimli dağılım fonksiyonu her rastgele değişken için tanımlıdır. $0$ veya $1$ bildiren adil bir paranın birikimli dağılım fonksiyonu şöyledir:

<!--en:73d6689d-->
bu fonksiyon her atomun olasılığı kadar yukarı sıçrayan bir *merdivendir*. $F(x)=P(X\le x)$ tam $x$ noktasında oturan her atomu içerdiğinden fonksiyon her sıçramada üstteki değeri alır. Daha genel olarak her birikimli dağılım fonksiyonu *sağdan süreklidir*, yani $\lim_{y\downarrow x}F(y)=F(x)$ eşitliği geçerlidir. Karma bir değişken her iki davranışı birleştirir: daha önce değinilen ReLU çıktısının birikimli dağılım fonksiyonu $x<0$ için $0$'dır, $x=0$ noktasında $\tfrac12$ değerine sıçrar ve ardından düzgün biçimde $1$'e doğru tırmanır. Dolayısıyla tek bir fonksiyon ayrık, sürekli ve karma rastgele değişkenleri birleştirir; :numref:`fig_mdl-prob-cdf-types` her birinden birer örnek gösterir.

<!--en:76d489a4-->
![Üç birikimli dağılım fonksiyonu. (a) Dart okunun merkezden uzaklığı: $F(r)=r^2$ sürekli biçimde $0$'dan $1$'e yükselir. (b) $0$ veya $1$ bildiren adil bir para: her atomda $\tfrac12$ kadar sıçrayan ve orada üstteki değeri alan bir merdiven (içi dolu noktalar). (c) Standart bir Gauss değişkeninin ReLU çıktısı: $F$, $x<0$ için $0$'dır, $x=0$ noktasında $\tfrac12$ değerine sıçrar ve oradan itibaren $\Phi(x)$ Gauss birikimli dağılım fonksiyonunu izler.](../img/mdl-prob-cdf-types.svg)

<!--en:c2867aa6-->
Bir yoğunluk var olduğunda birikimli dağılım fonksiyonu ile yoğunluk aynı bilgiyi taşır: $p$'nin integralini almak $F$'yi üretir ve $F$'nin türevini almak $p$'yi geri kazandırır. Bu durum küçülen kutulara dayalı açılış limitimizi artık bir teorem olarak geri getirir.

<!--en:8c227fd5-->
**Önerme (yoğunluk birikimli dağılım fonksiyonunun türevidir).** *$X$, $x$ noktasında sürekli bir $p$ yoğunluğuna sahipse $F$ fonksiyonu $x$ noktasında türevlenebilirdir ve*

<!--en:3fa09c75-->
*Özel olarak birim uzunluk başına düşen $P(x\le X<x+\epsilon)/\epsilon$ olasılığı $\epsilon\downarrow0$ iken $p(x)$ değerine yakınsar.*

<!--en:33f7c6ac-->
**İspat.** :eqref:`eq_mdl-cdf_def` uyarınca $F$, $p$ yoğunluğunun o noktaya kadarki alan fonksiyonudur. Kalkülüsün temel teoremi, o noktaya kadarki alan fonksiyonunun türevinin, integrandın sürekli olduğu her noktada integranda eşit olduğunu söyler (:numref:`sec_mdl-integral_calculus`). İkinci ifade için tekil $x$ noktasının olasılığı her $\delta>0$ için en çok $\int_{x-\delta}^{x}p(t)\,dt$ kadardır ve bu integraller $\delta$ ile sıfıra gider. Dolayısıyla bir uç noktayı dahil etmek veya dışarıda bırakmak hiçbir şeyi değiştirmez; böylece $P(x\le X<x+\epsilon)=F(x+\epsilon)-F(x)$ olur ve oran yalnızca $F$'nin bir fark bölümüdür. $\blacksquare$

<!--en:e20d9020-->
Dart oku için $(0,1)$ üzerinde $F'(r)=2r$ olur ve kutulardan bulduğumuz yoğunluğu geri verir. :numref:`fig_mdl-prob-pdf-cdf` iki fonksiyonu yan yana koyar: soldaki $\int_a^b p$ taralı alanı sağdaki $F(b)-F(a)$ dikey yükselişine eşittir.

<!--en:d589375f-->
![Sol: $a$ ile $b$ arasındaki aralığın üzerindeki alanı taranmış bir $p$ yoğunluğu. Sağ: $0$'dan $1$'e artan bir eğri olan eşleşen $F(x)=\int_{-\infty}^x p$ birikimli dağılım fonksiyonu; $F(b)-F(a)$ yükselişi soldaki taralı alana eşittir. Yoğunluk birikimli dağılım fonksiyonunun eğimidir $\left(F'=p\right)$ ve birikimli dağılım fonksiyonu yoğunluğun altında biriken alandır.](../img/mdl-prob-pdf-cdf.svg)

<!--en:046ae7f7-->
### Kantiller ve Ters Dönüşüm Örneklemesi

<!--en:183dd68d-->
Bilgisayarlar $0$ ile $1$ arasında herhangi bir yere eşit olasılıkla düşen rastgele sayılara kolay erişim sağlar. Dart okunu veya başka herhangi bir sürekli dağılımı benzetimle üretmek için bu tekdüze çekilişleri hedef dağılımımızdan örneklere dönüştürmenin bir yoluna ihtiyacımız vardır.

<!--en:c6f80010-->
Yapı taşımız tüm yoğunlukların en yalınıdır. Bir $U$ rastgele değişkeninin yoğunluğu $[0,1]$ üzerinde $1$ ve diğer her yerde $0$ ise $[0,1]$ *üzerinde tekdüzedir*. Bu durumda $[0,1]$ aralığının her alt aralığı kendi uzunluğuna eşit olasılık taşır ve $0\le u\le 1$ için birikimli dağılım fonksiyonu yalnızca $F_U(u)=u$ olur.

<!--en:20552630-->
Birikimli dağılım fonksiyonu bir $x$ değerini bir $u$ olasılık düzeyine eşler. Bu eşlemeyi tersine çevirmek, yani olasılığın belirli bir $u$ kesrinin altında kaldığı değeri sormak *kantil fonksiyonunu* verir. $F$, $0<F<1$ koşulunun sağlandığı $I$ aralığında sürekli ve kesin artan olduğunda $I$ aralığını $(0,1)$ üzerine bire bir eşler ve tersi olan $F^{-1}:(0,1)\to I$ kantil fonksiyonudur. $u=0.25, 0.5, 0.75$ noktalarındaki değerleri *çeyrekliklerdir*; ortadaki $F^{-1}(0.5)$ çeyrekliğine *medyan* denir. Dart okumuz için $F(r)=r^2$ fonksiyonunun tersi $F^{-1}(u)=\sqrt{u}$ olur ve $0.5$, $0.707$ ile $0.866$ çeyrekliklerini verir. Tahtanın dörtte üçü $0.5$ ötesinde uzandığı için medyan okun yarıçapın yarısını epey geçerek $0.707$ noktasına düştüğüne dikkat edin.

<!--en:e3299ad4-->
Dikkat çekici biçimde kantil fonksiyonu aynı zamanda evrensel bir örnekleyicidir.

<!--en:5b0bf111-->
**Önerme (ters dönüşüm örneklemesi).** *$F$, $0<F<1$ olan $I$ aralığında kesin artan sürekli bir birikimli dağılım fonksiyonu ve $U$, $[0,1]$ üzerinde tekdüze olsun. Bu durumda $X=F^{-1}(U)$ değişkeninin birikimli dağılım fonksiyonu $F$ olur.*

<!--en:a501ce81-->
**İspat.** Bir olasılıkla $U$, $(0,1)$ içinde yer alır; dolayısıyla $X$ tanımlıdır ve $I$ içinde bulunur. $I$ içindeki her $x$ için $F$ fonksiyonu $I$ üzerinde artan olduğundan $F^{-1}(U)\le x$ ve $U\le F(x)$ olayları çakışır. $U$, $[0,1]$ üzerinde tekdüze olduğundan ikinci olayın olasılığı $[0,F(x)]$ aralığının uzunluğuna eşittir:

<!--en:a93a3515-->
$I$ aralığının solundaki $x$ değerleri için $F(x)=0$ olur ve her zaman $X>x$ sağlanır; $I$ aralığının sağındaki $x$ değerleri için ise $F(x)=1$ olur ve her zaman $X\le x$ sağlanır. $\blacksquare$

<!--en:2cea06af-->
Bu hipotezin tıpkı dart okunun birikimli dağılım fonksiyonunda olduğu gibi ($r<0$ için $F=0$ ve $r>1$ için $F=1$) $F$'nin bir aralığın dışında düz kalmasına izin verdiğine dikkat edin. $F^{-1}$ yerine $F^{-}(u)=\min\{x:F(x)\ge u\}$ *genelleştirilmiş tersini* koymak bu hipotezi tamamen ortadan kaldırır ve merdiven biçimli birikimli dağılım fonksiyonlarından da örnek çeker.

<!--en:4b30b511-->
Dart oku için ters dönüşüm örneklemesi $R=\sqrt{U}$ verir. $R=U$ kestirmesine başvurmak cazip gelebilir ve tek bir satır kod çalıştırmadan bunun neden başarısız olduğunu hemen görebiliriz: $R=U$ okların yarısını yalnızca dörtte birinin ait olduğu $r<0.5$ bölgesine yerleştirir. :numref:`fig_mdl-prob-inverse-transform` bu kurulumun geometrisini iki tümsekli yoğunluğumuz üzerinde gösterir. Yoğunluğun yüksek olduğu her yerde birikimli dağılım fonksiyonu dik biçimde yükselir; böylece dikey eksendeki eşit aralıklı düzeyler kümesi yatay eksende sıkı bir örnek kümesine sıkıştırılır.

<!--en:75343d2a-->
![Ters dönüşüm örneklemesi. Dikey eksendeki tekdüze $U$ düzeyleri (sol panel) $F$ birikimli dağılım fonksiyonundan yansıyarak yatay eksendeki $x=F^{-1}(U)$ değerlerine iner. $F$'nin dik olduğu, yani $p=F'$ yoğunluğunun büyük olduğu yerlerde tekdüze düzey yayılımı yoğun bir örnek kümesine sıkışır; böylece yansıtılan noktaların histogramı $p$ yoğunluğunu yeniden üretir.](../img/mdl-prob-inverse-transform.svg)

<!--en:cb474090-->
Artık dart okunun uzaklığını üretmek için birbirinden tamamen farklı iki yolumuz var: kareye ok atıp tahtaya düşenleri tutmak ya da doğrudan $\sqrt{U}$ hesaplamak. Aşağıdaki hücre naif $R=U$ kestirmesinin yanı sıra bu iki yöntemi karşılaştırır.

<!--en:5fc29ee2-->
Geçerli iki yöntem birbiriyle uyuşur. Her ikisi de uzaklıkların dörtte birini $0.5$ altına yerleştirir ve her ikisinin de ortalama uzaklığı bir sonraki alt bölümde türeteceğimiz $0.667$ sayısına yakındır. Naif $U$ kestirmesi ise tahtanın kenara yakın kısımlarında merkeze göre çok daha fazla alan bulunduğunu göz ardı ederek uzaklıkları $[0,1]$ boyunca eşit yaydığı için örneklerinin yarısını $0.5$ altına koyar.

<!--en:bab057e7-->
## Ortalama ve Varyans

<!--en:c06c4294-->
Bir yoğunluk dağılımın tamamını belirtir; yine de çoğu kez bilmemiz gerekenlerin büyük kısmını iki özet sayı söyler: dağılımın nerede merkezlendiği ve ne kadar geniş yayıldığı. :numref:`sec_prob` her ikisini ayrık değişkenler için tanıtmış ve kullanımlarını gerekçelendirmişti; burada bunları yoğunluklara genişletiyor ve dayandığımız cebirsel kuralları ispatlıyoruz.

<!--en:a7abf451-->
### Ortalama

<!--en:16abd423-->
Ortalama, her birini kendi olasılığıyla ağırlıklandırarak $X$'in değerlerinin ortalamasını alır. Yoğunluğa sahip bir değişken için gerçel doğruyu daha önceki gibi $\epsilon$ genişlikli kutulara dilimlemek, $\epsilon
i$ noktasındaki kutunun kendi $\epsilon
i$ değeri çarpı kabaca $\epsilon\,p(\epsilon i)$ olan olasılığı kadar katkı verdiğini ve ortaya çıkan toplamın bir integrale yakınsadığını gösterir. Dolayısıyla $X$'in *ortalaması* veya *beklentisi* şöyledir:

<!--en:0cacd263-->
Tıpkı ayrık durumda olduğu gibi ortalama bir denge noktası işlevi görür: boyunca $p$ kütle yoğunluğuna sahip ince bir çubuk $\mu_X$ noktasında dengede durur. Bu tanımın anlamlı olması için ayrık durumda $\sum_i|x_i|\,p_i<\infty$ ve yoğunluk durumunda $\int|x|\,p(x)\,dx<\infty$ koşulunu şart koşarız. Bu koşul bozulduğunda ortalama var olmaz ve birazdan bunun gerçekleştiği somut bir yoğunlukla karşılaşacağız. Aynı olasılık ağırlıklarını kullanmak herhangi bir $g(X)$ fonksiyonunun ortalamasını doğrudan almamızı sağlar:

<!--en:4a3aceff-->
yine $|g|$ toplamının veya integralinin sonlu olması koşuluyla bu geçerlidir. Bunun ne kadar kullanışlı olduğuna dikkat edin: önce dönüştürülmüş $g(X)$ değişkeninin dağılımını çıkarmak zorunda kalmadan $g$'nin değerlerini $X$'in olasılıklarıyla ağırlıklandırırız. Bu kural ünlü biçimde *bilinçsiz istatistikçi yasası* olarak adlandırılır; çünkü uygulanması o kadar doğaldır ki onun $\mathbb{E}[g(X)]$ tanımı değil bir teorem olduğu kolayca unutulur. $\mathbb{E}[g(X)]$ değerinin genel olarak $g(\mathbb{E}[X])$ değerinden farklı olduğunu unutmayın; $g$ dışbükey olduğunda ikisinden hangisinin daha büyük olduğunu Jensen eşitsizliği (:numref:`subsec_mdl-jensen`) söyler.

<!--en:9cc3fe99-->
Dart okumuz için,

<!--en:89da6252-->
Ortalama uzaklık $0.5$ değil $0.667$ değeridir; bunun nedeni yine tahtanın kenara yakın kısımlarında merkeze göre daha fazla alan bulunmasıdır. Ortalamanın $0.707$ medyanının biraz altında oturduğuna da dikkat edin: merkeze yakın düşen görece az sayıdaki ok, ortalamayı ortadaki değeri kaydırdığından daha fazla aşağı çeker.

<!--en:c55e32f7-->
Beklentinin en sık kullandığımız özelliği doğrusallıktır. :numref:`sec_prob` içinde ona dayanmıştık; burada ispatlıyoruz.

<!--en:1d547a72-->
**Önerme (beklentinin doğrusallığı).** *Ortalamaları var olan $X,Y$ rastgele değişkenleri ve $c,d$ sabitleri için,*

<!--en:5db89b9c-->
**İspat.** Her iki özdeşlik de ortalamayı tanımlayan toplamın (veya integralin) doğrusallığından çıkar. İlki için $\sum_i p_i=1$ kullanılarak $\mathbb{E}[cX+d]=\sum_i(cx_i+d)p_i = c\sum_i x_i p_i + d\sum_i p_i =
c\,\mathbb{E}[X]+d$ elde edilir. İkincisi için $p_{ij}$, :numref:`sec_prob` içinde olduğu gibi ikilinin bileşik dağılımı olan $(X,Y)=(x_i,y_j)$ olasılığı olsun. Toplamı ayırmak ve $\sum_j p_{ij}=P(X=x_i)$ ile $\sum_i p_{ij}=P(Y=y_j)$ marjinallerini tanımak şunu verir:

<!--en:fdc7f154-->
Yoğunluklar için bire bir aynı hesap, $p_{ij}$ tablosunun :numref:`sec_mdl-joint-distributions` içinde tanımlanan sürekli karşılığı olan bileşik yoğunluk üzerindeki integrallerle yürür. $\blacksquare$

<!--en:1c6c0f78-->
Kritik nokta şudur: ikinci özdeşlik hiçbir bağımsızlık gerektirmez; $X$ ile $Y$ birbirine ne kadar sıkı bağımlı olursa olsun bir toplamın ortalaması ortalamaların toplamına eşittir. Beklenen kaybı bir veri kümesi üzerindeki ortalama olarak her alışımızda bu gerçeğe dayanırız.

<!--en:8c574509-->
### Varyans ve Standart Sapma

<!--en:ef9bf0db-->
Ortalama bir dağılımın nerede oturduğunu söyler, ancak orada ne kadar sıkı kümelendiği hakkında hiçbir şey söylemez. :numref:`sec_prob` içinde olduğu gibi yayılımı, ortalamadan karesel uzaklığın ortalaması olan *varyans* ile ölçeriz:

<!--en:9ee94c83-->
bu büyüklük $\mathbb{E}[X^2]<\infty$ olduğu sürece tanımlıdır. Kareyi açmak ve $\mu_X$ değerini sabit sayarak :eqref:`eq_mdl-exp_linear` doğrusallığını uygulamak genellikle hesaplanması çok daha kolay bir biçim verir: karenin ortalaması eksi ortalamanın karesi,

<!--en:272c24ec-->
Yoğunluğa sahip bir değişken için ortalama ve varyans böylece şu iki integralle verilir:

<!--en:f1c89a4e-->
Dart oku için $\mathbb{E}[R^2]=\int_0^1 r^2\cdot 2r\,dr=\tfrac12$ olduğundan $\textrm{Var}(R)=\tfrac12-\tfrac49=\tfrac1{18}\approx 0.056$ bulunur. $[0,1]$ üzerindeki tekdüze $U$ değişkeni için ise $\mu_U=\int_0^1 u\,du=\tfrac12$ ve $\textrm{Var}(U)=\tfrac13-\tfrac14=\tfrac1{12}$ olur.

<!--en:3587c835-->
Birimleri yeniden ölçeklemek veya veriyi merkezlemek afin dönüşümlerdir. Bir $cX+d$ afin dönüşümü altında $d$ ötelemesi varyanstan düşerken $c$ ölçek çarpanı karesiyle dışarı çıkar. Gerçekten de doğrusallık $\mu_{cX+d}=c\mu_X+d$ verir; böylece ortalamadan sapma $(cX+d)-\mu_{cX+d}=c(X-\mu_X)$ olur ve karesini alıp beklentiyi hesaplamak şunu verir:

<!--en:c21c3ea8-->
İki özelliği daha akılda tutmakta yarar vardır. Birincisi, varyans hiçbir zaman negatif değildir ve ancak ve ancak $X$ bir olasılıkla sabitse sıfıra eşittir; çünkü negatif olmayan $(X-\mu_X)^2$ büyüklüğünün beklentisi yalnızca bu büyüklük bir olasılıkla sıfır olduğunda yok olabilir. İkincisi, bağımsız rastgele değişkenlerin varyansları toplanır (:numref:`sec_prob`); değişkenler etkileştiğinde bağımsızlığın yerini alan kovaryans terimiyle birlikte bunu :numref:`subsec_mdl-covariance` içinde ispatlayacağız.

<!--en:c8a2d823-->
Varyans sapmaların karesini aldığından karesel birimler taşır; örneğin dolar cinsinden ölçülen bir kazanç için dolar kare birimine sahiptir. Karekökünü almak özgün birimleri geri kazandırır ve *standart sapmayı* verir:

<!--en:b7e50e42-->
bu büyüklük afin dönüşümler altında $\sigma_{cX+d}=|c|\,\sigma_X$ biçiminde doğrusal ölçeklenir. Dart okumuz için tahtanın yarıçapı biriminde $\sigma_R=\sqrt{1/18}\approx 0.236$ bulunur.

<!--en:c4214046-->
## Kuyruklar

<!--en:a6c8665f-->
Standart sapma ortalama etrafındaki tipik dalgalanmalar için doğal bir ölçek belirler. Doğal bir sonraki soru, bildiğimiz tek şey ortalama ya da ortalama ile varyans olduğunda kuyrukların çok uzak kısımlarında ne kadar olasılık oturabileceğidir. İki klasik eşitsizlik bu soruyu tüm dağılımlar için aynı anda yanıtlar. Her iki sınır da oldukça kabadır; buna karşın basit üç noktalı bir dağılımın göstereceği üzere ek varsayımlar olmadan ulaşılabilecek en keskin sınırlardır. Ardından ne ortalaması ne de varyansı olan çan biçimli bir yoğunluğa dönerek bu iki varsayımın bizi neden koruduğunu göstereceğiz.

<!--en:659653f3-->
### Markov ve Chebyshev Eşitsizlikleri

<!--en:c8117ae8-->
İlk sınır yalnızca ortalamayı kullanır ve negatif olmayan her rastgele değişkene uygulanır. İspatı tek bir satır sürer; buna karşın bu ana bölümdeki neredeyse her kuyruk sınırı onu değişkenin iyi seçilmiş bir fonksiyonuna uygulamaktan doğar.

<!--en:e0cf3c31-->
**Önerme (Markov eşitsizliği).** *$X\ge 0$ değişkeninin ortalaması varsa ve $t>0$ ise,*

<!--en:c8e723be-->
**İspat.** $\mathbf{1}_{X\ge t}$, $X\ge t$ olduğunda $1$'e ve aksi hâlde $0$'a eşit olan gösterge değişkeni olsun. Bu durumda her sonuç için $X \ge t\,\mathbf{1}_{X\ge t}$ sağlanır: $X\ge t$ olduğunda sağ taraf $t\le X$, aksi hâlde ise $0\le X$ olur. Her iki tarafın beklentisini almak ve $\mathbb{E}[\mathbf{1}_{X\ge t}]=P(X\ge t)$ eşitliğini kullanmak $\mathbb{E}[X]\ge t\,P(X\ge t)$ verir. $\blacksquare$

<!--en:593c4649-->
Geometrik olarak $[0,\infty)$ üzerinde $t$ altında $0$ ve $t$ noktasından itibaren $t$ değerini alan basamak fonksiyonu $y=x$ doğrusunun altında kalır (:numref:`fig_mdl-prob-markov-step`); dolayısıyla ortalama değeri olan $t\,P(X\ge t)$ de $X$'in ortalama değerinin altında kalmalıdır. $t$ eşiğini ortalamanın on katına ayarlamak anında pratik bir kural verir: gelir, dosya boyutu ya da gradyan normu inceliyor olalım, negatif olmayan hiçbir anakütlenin onda birinden fazlası kendi ortalamasının on katını aşamaz.

<!--en:5aebaa75-->
![Markov eşitsizliğinin geometrisi. $x\ge0$ için $t\,\mathbf{1}\{x\geq t\}$ basamak fonksiyonu (turuncu eğri) $y=x$ doğrusunun (mavi doğru) altında uzanır; dolayısıyla ortalaması olan $t\,P(X\geq t)$, $\mathbb{E}[X]$ değerini aşamaz. Taralı boşluk sınırın feragat ettiği paydır.](../img/mdl-prob-markov-step.svg)

<!--en:a2875b30-->
Markov eşitsizliği yalnızca ortalamayı kullandığından zorunlu olarak kabadır. Onu ortalaması varyans olan $(X-\mu_X)^2$ karesel sapmasına uygulamak her iki kuyruğu aynı anda sınırlar. Bu sonuç Bienaymé ve Chebyshev'e aittir :cite:`Chebyshev.1867`.

<!--en:b340c2ab-->
**Önerme (Chebyshev eşitsizliği).** *Sonlu ve sıfırdan farklı varyansa sahip her $X$ ve her $\alpha>0$ için,*

<!--en:522deabc-->
**İspat.** $Z=(X-\mu_X)^2$ değişkeni negatif değildir ve ortalaması $\textrm{Var}(X)=\sigma_X^2$ değeridir; ayrıca $|X-\mu_X|\ge\alpha\sigma_X$ olayı $Z\ge\alpha^2\sigma_X^2$ olayıyla özdeştir. $\sigma_X>0$ olduğundan $t=\alpha^2\sigma_X^2$ eşiği pozitiftir; böylece :eqref:`eq_mdl-markov` Markov eşitsizliği $P(|X-\mu_X|\ge\alpha\sigma_X) \le \sigma_X^2/(\alpha^2\sigma_X^2) = 1/\alpha^2$ verir. $\blacksquare$

<!--en:a52c13e5-->
Özel olarak herhangi bir dağılımın en çok $1\%$ kadarı ortalamasından on veya daha fazla standart sapma uzakta yer alabilir. Aynı ispatı $\alpha\sigma_X$ yerine mutlak bir $\epsilon>0$ eşiğiyle yürütmek yalnızca sonlu varyans gerektiren ve $\sigma_X=0$ yozlaşmış durumunu da kapsayan eşdeğer bir biçim verir:

<!--en:d1130cdf-->
Dart okumuz için $\mu_R=0.667$ ve $\sigma_R=0.236$ değerleridir. Ortalamanın iki standart sapma altı $0.195$ olurken iki standart sapma üstü tamamen tahtanın dışına düşer; dolayısıyla $P(|R-\mu_R|\ge 2\sigma_R)=P(R\le 0.195)=0.195^2\approx 0.038$ bulunur ve bu değer $\tfrac14$ Chebyshev sınırından çok daha küçüktür.

<!--en:cf583159-->
$\tfrac14$ sınırının dart için ne kadar gevşek olduğu düşünülürse her dağılım için geçerli bir sınır keskinleştirilebilir mi? Ek varsayımlar olmadan hayır; yalnızca üç nokta üzerinde desteklenen bir dağılım bunu ispatlar. $0<q\le\tfrac12$ olmak üzere $X$ değişkeni $a-2$ ve $a+2$ değerlerinin her birini $q$ olasılıkla, $a$ değerini ise kalan $1-2q$ olasılıkla alsın. Buna *üç atomlu örnek* adını veriyoruz. Simetri gereği ortalaması $a$, varyansı ise $\textrm{Var}(X)=\mathbb{E}[(X-a)^2]=4q+4q=8q$ olur; dolayısıyla $\sigma_X=2\sqrt{2q}$ bulunur. $\alpha=2$ alalım. $q$ küçüldükçe $2\sigma_X=4\sqrt{2q}$ eşiği de onunla birlikte küçülürken dıştaki iki atom $a$ noktasından $2$ uzaklıkta sabit kalır. :numref:`fig_mdl-prob-chebyshev` ortaya çıkan üç rejimi gösterir. $q>\tfrac18$ olduğunda eşik $2$'yi aşar; dolayısıyla dıştaki atomların hiçbiri kuyruğa düşmez ve olasılık $0$ olur. $q=\tfrac18$ değerinde eşik tam $2$ noktasına oturarak $\sigma_X=1$ verir ve $a\pm 2$ noktalarını ortalamadan iki standart sapma uzağa yerleştirir; artık her iki dış atom da sayılır, toplam olasılıkları $2q=\tfrac14$ olur ve Chebyshev sınırı eşitlikle sağlanır. $q<\tfrac18$ olduğunda ise her iki dış atom hâlâ eşiğin ötesinde yer alır ve $2q$ birleşik kütleleri $\tfrac14$ altına düşer.

<!--en:91842d93-->
![Üç atomlu örnek üzerinde Chebyshev sınırı: $a-2$, $a$, $a+2$ noktalarında dikey çubuklar olarak çizilen $q$, $1-2q$, $q$ kütleleri ve $a-\alpha\sigma_X$ ile $a+\alpha\sigma_X$ arasında yatay bir parantezle işaretlenen $\alpha=2$ için $\alpha\sigma_X=4\sqrt{2q}$ eşik uzaklığı. Üç panel $q>1/8$, $q=1/8$ (sınıra eşitlikle ulaşılan durum) ve $q<1/8$ rejimlerini gösterir. Turuncu atomlar eşikte veya ötesinde yer alır ve $|X-a|\ge\alpha\sigma_X$ olayına dahil edilir.](../img/mdl-prob-chebyshev.svg)

<!--en:0d2d9b5d-->
Aynı kurulum her $\alpha\ge 1$ durumunu çözer. En çok $\tfrac12$ olan $q=1/(2\alpha^2)$ değerini seçmek $\sigma_X=2\sqrt{2q}=2/\alpha$ verir; böylece $\alpha\sigma_X=2$ eşiği tam olarak dış atomların üzerine oturur ve $P(|X-a|\ge\alpha\sigma_X)=2q=1/\alpha^2$ olur. Eşitliğin sağlanması $1/\alpha^2$ değerinden daha küçük hiçbir sabitin tüm dağılımlar için çalışamayacağını ispatlar. ($\alpha<1$ için sınır $1$'i aşar ve hiçbir bilgi vermez.)

<!--en:f94bedc0-->
Dolayısıyla Chebyshev eşitsizliği belirli bir varyansa sahip tüm dağılımlar üzerindeki en kötü durumu yakalar. Genellikle karşılaştığımız dağılımlar için ise oldukça gevşektir. :numref:`subsec_mdl-gaussian-clt` içinde ayrıntısıyla incelenen ve yoğunluğu $e^{-(x-\mu)^2/(2\sigma^2)}/(\sigma\sqrt{2\pi})$ olan $\mu$ ortalamalı, $\sigma$ standart sapmalı Gauss çan eğrisi, iki ve üç standart sapmanın ötesine Chebyshev sınırının izin verdiğinden çok daha az olasılık koyar:

<!--en:6e1398d3-->
| ortalamadan uzaklık | Chebyshev sınırı | Gauss |

<!--en:a6897de4-->
| $2\sigma$ veya daha fazla | $25\%$ | $4.6\%$ |

<!--en:7ab0f230-->
| $3\sigma$ veya daha fazla | $11\%$ | $0.27\%$ |

<!--en:b267edee-->
En kötü durum dağılımı tıpkı üç atomlu örneğimizin yaptığı gibi tüm kuyruk kütlesini tek bir uzaklıkta toplar. Tipik dağılımlar ise kuyruklarını yayar ve hızla inceltir.

<!--en:4f273728-->
### Ağır Kuyruklar

<!--en:697471b1-->
Chebyshev eşitsizliği sonlu bir varyans, ortalamanın kendisi ise $\int|x|\,p(x)\,dx<\infty$ koşulunu gerektirir. Şaşırtıcı biçimde düzgün ve zararsız görünümlü bir çan eğrisi için her iki koşul da bozulabilir. *Cauchy dağılımı* şu yoğunluğa sahiptir:

<!--en:77b55ecc-->
$\int_{-\infty}^\infty\frac{dx}{1+x^2}=[\arctan
x]_{-\infty}^{\infty}=\pi$ olduğundan bu geçerli bir yoğunluktur. Kuyrukları $e^{-x^2/2}$ gibi hızla düşen Gauss dağılımının aksine Cauchy kuyrukları yalnızca $1/(\pi x^2)$ gibi cebirsel olarak azalır. Önce ikinci moment bozulur. $[-L,L]$ üzerinde integral almak şunu verir:

<!--en:593d6236-->
bu ifade $L=10$, $100$ ve $1000$ değerlerinde sırasıyla $5.43$, $62.7$ ve $636$ sonuçlarını verir ve $x^2/(\pi(1+x^2))$ integrandı sıfırdan farklı $1/\pi$ sabitine yaklaştığı için sınırsız büyür. Dolayısıyla $\mathbb{E}[X^2]=\infty$ olur ve Cauchy dağılımının sonlu bir varyansı yoktur.

<!--en:8e29a61c-->
Ortalama daha incelikli bir biçimde bozulur. $x\,p(x)$ integrandı tek fonksiyon olduğundan simetri gereği ortalamayı $0$ ilan etmek cazip gelir ve gerçekten de her $L$ için $\int_{-L}^{L}x\,p(x)\,dx=0$ olur. Ne var ki beklenti tanımı mutlak yakınsama gerektirir ve

<!--en:87e97c99-->
ifadesi $L\to\infty$ iken sınırsız büyür. Sonuç olarak Cauchy ortalaması var olmaz. Mutlak yakınsama olmadığında integralin değeri limitlerin nasıl alındığına bağlı hâle gelir: örneğin bakışımsız $[-L,2L]$ aralığı üzerinde,

<!--en:b3a9ebff-->
Yakınsayacak bir ortalama olmadığında bağımsız Cauchy çekilişlerinin ortalamasını alırsak ne olur? Yine de $1000$ çekilişin ortalamasını almanın, $[-1,1]$ dışına $P(|X|>1)=1-\tfrac2\pi\arctan 1=\tfrac12$ olasılıkla düşen tek bir çekilişe göre $0$'a daha yakın düşeceği umulabilir. Aşağıdaki hücre $10^5$ standart Gauss çekilişinin yanı sıra $10^5$ Cauchy çekilişinin kümülatif ortalamasını çizer ve ardından (her biri $1000$ Cauchy çekilişi üzerinden alınan) $1000$ ayrı ortalamadan kaçının hâlâ $0$'dan $1$ birimden daha uzakta kaldığını sayar.

<!--en:b8b55e4d-->
Gauss kümülatif ortalaması düzgün biçimde $0$'a yerleşir. Cauchy kümülatif ortalaması ise hiçbir zaman yerleşmez: her biri tek bir aşırı çekilişin tetiklediği ani sıçramalarla savrulur ve bir mertebesinde bir sıçrama herhangi bir $n$ adımında vurabilir. Ortalama almak hiçbir iyileşme sağlamaz. $1000$ çekilişlik ortalamaların kabaca yarısı hâlâ $0$'dan $1$ birimden daha uzakta kalır ve tek bir çekilişin oranıyla bire bir örtüşür. Hatta ispatsız belirteceğimiz üzere $n$ bağımsız standart Cauchy değişkeninin ortalaması tek bir standart Cauchy değişkeniyle aynı dağılıma sahiptir.

<!--en:a8fb5974-->
Bir dağılımın kuyrukları $\lambda>0$ olan her $e^{-\lambda t}$ üstelinden daha yavaş azaldığında bu dağılıma *ağır kuyruklu* denir. $P(|X|>t)$ olasılığının $t^{-\alpha}$ gibi azaldığı kuvvet yasası kuyrukları en tipik örnektir: $k\ge\alpha$ olan her $\mathbb{E}[|X|^k]$ momentini sonsuz olmaya zorlarlar ve Cauchy dağılımı $\alpha=1$ durumuna karşılık gelir. Bununla birlikte ağır kuyruklar kendiliğinden sonsuz momentler anlamına gelmez; :numref:`subsec_mdl-change-of-variables` içinde türettiğimiz log-normal dağılım ağır kuyrukludur ama tüm momentleri sonludur. Ağır kuyruklar derin öğrenmede önemlidir; çünkü üzerlerinden alınan örneklem ortalamaları yavaş yakınsar veya hiç yakınsamaz. Örneğin mini yığın gradyan gürültüsünün ağır kuyruklu olduğu savunulmuştur :cite:`Simsekli.Sagun.Gurbuzbalaban.2019`; Alıştırma :exref:`ex_mdl-random-variables-heavy-tail-averages` bu hipotezi sınamanızı sağlar.

<!--en:ff82de90-->
Bu bölümdeki her şey her seferinde tek bir sayıyı ele aldı; oysa dart okumuz bir düzleme düşer ve iki koordinata sahiptir. Bu iki koordinatın ilişkisiz ama bağımsızlıktan çok uzak olduğu ortaya çıkar ve bunu anlamlandırmak :numref:`sec_mdl-joint-distributions` içinde ele alacağımız düzlem üzerindeki yoğunlukları gerektirir.

<!--en:30ac03ff-->
## Özet

<!--en:91e569fc-->
Sürekli bir rastgele değişken her tekil değere sıfır olasılık atar; bu nedenle dağılımını birim uzunluk başına olasılık olan yoğunluk aracılığıyla betimleriz. Yoğunluğun bir aralık üzerinde integralini almak o aralığın olasılığını verir, birikimli dağılım fonksiyonu bu alanı $F'=p$ bağıntısıyla soldan sağa biriktirir ve tersini almak tekdüze gürültüyü dağılımdan örneklere dönüştürür. Markov ve Chebyshev eşitsizlikleri herhangi bir dağılımın kuyruklarını yalnızca ortalamasını veya varyansını kullanarak sınırlar; Chebyshev sınırı en kötü durumda sıkı, tipik dağılımlar için ise gevşektir. Cauchy gibi ağır kuyruklu dağılımların ne ortalaması ne de varyansı vardır ve çekilişlerinin ortalamasını almak yayılımlarını azaltmak için hiçbir işe yaramaz. Her şeyden önemlisi Markov eşitsizliğini ileriye taşıyın: :numref:`sec_mdl-concentration-generalization` içindeki her kuyruk sınırı ondan türer.

<!--en:2294243a-->
## Alıştırmalar

<!--en:798da330-->
1. **Kuvvet yasası kuyruğu.** $X$ değişkeni $x \ge 1$ için $p(x) = 1/x^2$ ve aksi hâlde $p(x) = 0$ yoğunluğuna sahip olsun.
    1. $p$'nin bir yoğunluk olduğunu doğrulayın; $P(X > 2)$ olasılığını ve her gerçel $x$ için $F(x)$ birikimli dağılım fonksiyonunu hesaplayın.
    1. $u \in (0, 1)$ için $F^{-1}(u)$ kantil fonksiyonunu, medyanı ve diğer iki çeyrekliği bulun. Bu dağılım için :numref:`fig_mdl-prob-inverse-transform` içindeki $X = F^{-1}(U)$ ters dönüşüm örnekleyicisini yazın.
    1. $\mathbb{E}[X] = \infty$ olduğunu gösterin. Gradyan kırpmanın bir gradyan normuna yaptığı gibi $X$ değişkenini $c > 1$ düzeyinde kırpmak $\min(X, c)$ verir. $\mathbb{E}[\min(X, c)]$ beklentisini hesaplayın ve $c$ ile nasıl büyüdüğünü açıklayın.
    1. $p_C(x) = 1/\bigl(\pi(1+x^2)\bigr)$ Cauchy yoğunluğu için metinde aktarılan $\int_{-L}^{L} x\,p_C(x)\,dx$ ve $\int_{-L}^{2L} x\,p_C(x)\,dx$ değerlerini ve $L \to \infty$ iken limitlerini türetin. Bu iki limit Cauchy dağılımının ortalaması hakkında ne söyler? (a) şıkkındaki negatif olmayan $X$ değişkeninin ortalaması için neden böyle bir belirsizlik ortaya çıkamaz?
   :exlabel:`ex_mdl-random-variables-power-law-tail`

<!--en:fed4817c-->
1. **Düzeltilmiş Gauss.** $X \sim \mathcal{N}(0, 1)$ değişkeni $p_X(x) = \tfrac{1}{\sqrt{2\pi}}e^{-x^2/2}$ standart Gauss yoğunluğuna ve $\Phi(x) = \int_{-\infty}^x p_X(t)\,dt$ birikimli dağılım fonksiyonuna sahip olsun ve $Y = \max(0, X)$ tanımlansın. Bu değişken, ilkleme anındaki bir birimin yaygın bir modeli olan standart normal ön aktivasyonlu bir ReLU biriminin çıktısıdır.
    1. $F_Y$ birikimli dağılım fonksiyonunu $\Phi$ cinsinden ifade edin ve taslağını çizin. $Y$ nerede bir atoma sahiptir ve kütlesi nedir? $Y$ ayrık mıdır, yoğunluğa mı sahiptir, yoksa karma mıdır?
    1. $Y$'nin neden bir yoğunluğu olmadığını açıklayın. Kesin monoton ve sürekli türevlenebilir bir $Y = g(X)$ dönüşümü için :numref:`subsec_mdl-change-of-variables` içindeki değişken değiştirme kuralı $p_Y(y) = p_X(g^{-1}(y))\,|(g^{-1})'(y)|$ yoğunluğunu verir. Bu kuralın hangi hipotezi ReLU için bozulur?
    1. Sert-tanh aktivasyonunun $c = 1$ için yaptığı gibi bir $c > 0$ eşiğiyle $[-c, c]$ aralığına kırpmak $C = \min(\max(X, -c), c)$ değişkenini verir. $C$'nin birikimli dağılım fonksiyonunu yazın ve $C$ atomlarının birlikte olasılığın $10\%$ kadarını tuttuğu $c$ eşiğini bulun. Denklemin kapalı biçimli bir çözümü yoktur; $\Phi$ için tablolaştırılmış değerleri veya $\Phi(z) = \tfrac12\bigl(1 + \operatorname{erf}(z/\sqrt{2})\bigr)$ ile `math.erf` fonksiyonunu kullanın.
    1. $\mathbb{E}[Y^2] = \tfrac12$ ve $\mathbb{E}[Y] = 1/\sqrt{2\pi}$ olduğunu gösterin. İpucu: $X^2 = Y^2 + \min(0, X)^2$ yazın ve $X$'in simetrisini kullanın. :numref:`subsec_he_init` içindeki He ilklemesi ağırlık varyansını $2$ ile çarpar; bu çarpan söz konusu iki momentten hangisini telafi eder?
   :exlabel:`ex_mdl-random-variables-rectified-gaussian`

<!--en:b9f4c76a-->
1. [code] **Lojistik dağılım ve kalibrasyon.** Lojistik dağılımın birikimli dağılım fonksiyonu $F(x) = \operatorname{sigmoid}(x) = 1/(1 + e^{-x})$ biçimindedir.
    1. :eqref:`eq_mdl-cdf_deriv` ile yoğunluğunu ve kantil fonksiyonunu bulun. Çeyreklikleri nelerdir?
    1. $X$, sürekli ve kesin artan bir $F$ birikimli dağılım fonksiyonuna sahip olsun. $F(X)$ değişkeninin $[0, 1]$ üzerinde tekdüze olduğunu gösterin. Bu sonuç ters dönüşüm örneklemesinin karşıtıdır.
    1. Olasılıksal bir regresyon modeli her $i$ girdisi için $y_i$ hedefi adına doğru $\mu_i$ konumunda merkezlenen ama $s$ ölçekli bir lojistik dağılım, yani $\operatorname{sigmoid}\bigl((y - \mu_i)/s\bigr)$ birikimli dağılım fonksiyonunu tahmin ediyor. Gerçek $y_i - \mu_i$ hataları standart lojistik dağılımı izler. (a) şıkkındaki kantil fonksiyonuyla $10^4$ hata çekin, $s \in \{0.5, 1, 2\}$ için $u_i = \operatorname{sigmoid}\bigl((y_i - \mu_i)/s\bigr)$ değerlerini hesaplayın ve $u_i$ değerlerinin üç histogramını çizin. Hangi şekil fazla dar tahmin edilen dağılımları, hangisi fazla geniş dağılımları açığa çıkarır? Bu tür histogramlar olasılıksal öngörülerin kalibrasyonu için standart bir denetimdir :cite:`Gneiting.Balabdaoui.Raftery.2007`.
   :exlabel:`ex_mdl-random-variables-logistic-calibration`

<!--en:a640d4b3-->
1. **Tek yönlü Chebyshev.** ● :eqref:`eq_mdl-chebyshev` Chebyshev eşitsizliği her iki kuyruğu aynı anda sınırlar. Cantelli eşitsizliği ise tek bir kuyruğu sınırlar: ortalaması $\mu$ ve varyansı $\sigma^2$ olan $X$ ile her $t > 0$ için,

   $$P(X - \mu \ge t) \le \frac{\sigma^2}{\sigma^2 + t^2}.$$

    1. Her $u \ge 0$ için :eqref:`eq_mdl-markov` Markov eşitsizliğini $(X - \mu + u)^2$ değişkenine uygulayarak $P(X - \mu \ge t) \le (\sigma^2 + u^2)/(t + u)^2$ olduğunu gösterin. Cantelli eşitsizliğini ispatlamak üzere uygun $u$ değerini seçin.
    1. Sınırı $t = \alpha\sigma$ için yazın ve $\alpha = 1$ ile $\alpha = 2$ noktalarında :eqref:`eq_mdl-chebyshev` ile karşılaştırın.
    1. Verilen $\mu$, $\sigma$ ve $t$ için ortalaması $\mu$ ve varyansı $\sigma^2$ olup bu sınıra ulaşan iki nokta üzerindeki bir dağılımı bulun.
   :exlabel:`ex_mdl-random-variables-one-sided-chebyshev`

<!--en:31eae73b-->
1. [extended] **Ağır kuyrukların ortalamaları.** ●● :citet:`Simsekli.Sagun.Gurbuzbalaban.2019`, derin ağlarda SGD gradyan gürültüsünün ağır kuyruklu olduğunu ve Gauss yerine $\alpha < 2$ için varyansı sonsuz olan bir $\alpha$-kararlı dağılımla daha iyi betimlendiğini savunmuştur. Bu proje bir Monte Carlo ortalamasının bu rejimde nasıl davrandığını ölçer ve ardından öncülü küçük bir model üzerinde sınar. $\alpha > 0$ ile $x \ge 1$ üzerindeki $p(x) = \alpha x^{-\alpha-1}$ Pareto yoğunluğu, Alıştırma :exref:`ex_mdl-random-variables-power-law-tail` içindeki yoğunluğu $\alpha = 1$ özel durumu olarak içerir.
    1. Alıştırma :exref:`ex_mdl-random-variables-power-law-tail` (b) ve (c) şıklarını bu aileye genelleştirin: tam olarak $k < \alpha$ olduğunda $\mathbb{E}[X^k] < \infty$ sağlandığını gösterin, $\alpha > 1$ için $\mu$ ortalamasını hesaplayın ve bir ters dönüşüm örnekleyicisi yazın.
    1. Ortalamanın sonlu ama varyansın sonsuz olması için $1 < \alpha < 2$ olsun. $n t^{-\alpha}$ küçük olduğunda $n$ bağımsız çekilişin en büyüğünün $t$ değerini $n t^{-\alpha}$ değerine yakın bir olasılıkla aştığını gösterin ve en büyük çekilişin tipik olarak ulaştığı $t_n$ ölçeğini bulun. Örneklem ortalamasının $|\bar X_n - \mu|$ hatasının $n^{-1/2}$ yerine $n^{1/\alpha - 1}$ mertebesinde olduğunu sezgisel olarak savunun. Simsekli ve diğerlerinin başvurduğu genelleştirilmiş merkezi limit teoremi bu argümanı kesinleştirir.
    1. $\alpha \in \{1.5, 2.5, 3\}$ ve $n \in \{10, 10^2, \ldots, 10^5\}$ için $400$ yineleme üzerinden $|\bar X_n - \mu|$ medyanını tahmin edin ve medyan hatanın logaritmasının $\log n$ değerine karşı eğimini uydurun. $\alpha = 1.5$ noktasındaki eğimi (b) şıkkındaki $n^{1/\alpha - 1}$ hızıyla karşılaştırın. $\alpha = 2.5$ ve $\alpha = 3$ noktalarındaki eğimleri varyans sonlu olduğunda geçerli olan $n^{-1/2}$ hızıyla karşılaştırın.
    1. Her yinelemede $\hat\sigma_n$ örneklem standart sapması olmak üzere $\bar X_n \pm 1.96\,\hat\sigma_n/\sqrt{n}$ aralığını oluşturun; Gauss ortalamaları için bu aralık $\mu$ değerini yaklaşık $95\%$ olasılıkla kapsar. $\mu$ değerini ne sıklıkla kapsadığını kaydedin. Her çalıştırmada $\hat\sigma_n$ sonlu olduğu hâlde $\alpha = 1.5$ ve $n = 10^5$ durumundaki kapsama oranını açıklayın. Bu durum mini yığın gradyanları gibi ağır kuyruklu örneklemlerden hesaplanan hata çubukları için ne anlama gelir?
    1. Hill tahmin edicisi :cite:`Hill.1975`, kuyruk indeksini $m$ pozitif çekilişin $X_{(1)} \ge X_{(2)} \ge \cdots \ge X_{(m)}$ en büyük $k$ tanesinden şöyle tahmin eder:

       $$\hat\alpha_k = \Bigl(\frac1k \sum_{i=1}^k \log\frac{X_{(i)}}{X_{(k+1)}}\Bigr)^{-1}.$$

       Bunu $\alpha \in \{1.5, 3\}$ ve $k \in \{10^2, 10^3, 10^4\}$ için $10^5$ Pareto çekilişi üzerinde denetleyin. Ardından :numref:`sec_softmax_concise` içindeki softmax regresyonunu eğitin. Eğitilmiş parametrelerde $32$ ve $256$ yığın büyüklükleri için $1000$ mini yığın boyunca mini yığın gradyanı ile tam yığın gradyanı arasındaki farkın koordinatlarını toplayın. Her iki yığın büyüklüğü için bunların mutlak değerlerinin $\hat\alpha_k$ tahminini $k$'ye karşı çizin. Tahmin $2$'nin altında mıdır? Sonuç $k$ seçimine ne kadar bağlıdır?
   :exlabel:`ex_mdl-random-variables-heavy-tail-averages`

<!--en:6f6c53fb-->
[Tartışmalar](https://d2l.discourse.group/t/415)

<!--en:de036e57-->
[Tartışmalar](https://d2l.discourse.group/t/1094)

<!--en:ca58de08-->
[Tartışmalar](https://d2l.discourse.group/t/1095)

<!--en:ca58de08-2-->
[Tartışmalar](https://d2l.discourse.group/t/1095)

<!--en:386e2003-->
Rastgele Değişkenler: Yoğunluklar, Birikimli Dağılımlar, Momentler ve Kuyruk Sınırları<br>**olasılık yoğunluğu $p(x)$ · CDF $F'(x) = p(x)$ · ters dönüşüm örneklemesi · beklenti ve varyans · Markov ve Chebyshev · ağır kuyruklar**

<!--en:29590a0b-->
::: {.slide title="Bir Dart Oku 0.5 Uzaklığına Düşüyor: Olasılığı Neydi?"}

<!--en:d07bc3d4-->
[Süreklilik Paradoksu]{.kicker}

<!--en:20710cfc-->
- **Sürekli sonuçlar:** Birim diske tekdüze düşen bir dart okunun radyal uzaklığı $R \in [0, 1]$ aralığındadır ve disk alan payı $P(R \le r) = r^2$ ile verilir.

<!--en:6f4a8802-->
- **$r = 0.5$ etrafında küçülen kutular:** Kutu genişliği $\epsilon$, $0.1 \to 0.01 \to 0.001$ biçiminde küçülürken $P(R \in \text{bin})$ olasılığı aynı oranda küçülür, buna karşın $P/\epsilon = 1$ oranı sabit kalır.

<!--en:1a03e21c-->
- **Sıfır olasılık $\ne$ olanaksızlık:** Bir noktanın genişliği sıfır olduğundan her tekil nokta için $P(R = r) = 0$ geçerlidir; yine de olasılık sonlu bir yerel hızda birikir.

<!--en:618c581d-->
::: {.slide title="Olasılık Yoğunluğu Birim Uzunluk Başına Olasılıktır"}

<!--en:ca85bb87-->
[Yerel Birikim Hızı]{.kicker}

<!--en:72115f0b-->
- **Dart yoğunluğunu türetme:** $P(r \le R < r+\epsilon) = (r+\epsilon)^2 - r^2 = 2r\epsilon + \epsilon^2$ olasılığını $\epsilon$ genişliğine bölmek $[0, 1]$ üzerinde $p(r) = 2r$ yoğunluğunu verir.

<!--en:a76ecdd4-->
- **Geometrik anlam:** Dış kenara yakın yerlerde $2\pi r$ halka çevresi daha büyük olduğundan yoğunluk $r$ ile doğrusal büyür.

<!--en:e0b74497-->
- **Olasılık değil değişim hızı:** Bir yoğunluk $1$'i aşabilir; örneğin $p(0.9) = 1.8$ veya $[0, 0.1]$ üzerinde $p(x) = 10$ olabilir.

<!--en:aa1f2679-->
::: {.slide title="Yoğunluk Eğrisinin Altındaki Alan Olarak Olasılık"}

<!--en:43a05416-->
[Biçimsel İntegral Tanımı]{.kicker}

<!--en:5c37f10c-->
- $(a, b]$ aralığını $\epsilon$ genişlikli kutulara bölmek ve $\sum_i \epsilon\,p(\epsilon i)$ olasılıklarını toplamak belirli integrale yakınsayan bir Riemann toplamı oluşturur:
  $$P(X \in (a, b]) = \int_a^b p(x)\,dx$$

<!--en:e4382b80-->
- **Geçerli her yoğunluğu iki koşul tanımlar:**
  1. **Negatif olmama:** Tüm $x \in \mathbb{R}$ için $p(x) \ge 0$.
  2. **Birim toplam alan:** $\int_{-\infty}^{\infty} p(x)\,dx = 1$.

<!--en:ed85b3f9-->
- **Dart dış halkası:** $\int_{0.5}^1 2r\,dr = [r^2]_{0.5}^1 = 0.75$; yani tahtanın tam dörtte üçü yarıçapın yarısının ötesinde uzanır.

<!--en:41f4b958-->
::: {.slide title="Dart Tahtası Benzetimi: Kutulardan Oranlara"}

<!--en:7213e337-->
[Monte Carlo Doğrulaması]{.kicker}

<!--en:f6835ce7-->
Formül kullanmadan birim diske tekdüze dart atmak için çevreleyen $[-1, 1]^2$ karesinden tekdüze örnekler çeker, $x^2 + y^2 \le 1$ içindeki noktaları tutar ve $r = 0.5$ noktasındaki kutu frekanslarını $\epsilon$ genişliğine böleriz:

<!--en:edb95232-->
**Sonlu örneklem kutu gürültüsü:** $\epsilon$ genişliğini on kat daraltmak isabet sayısını da on kat düşürür ($3.14 \times 10^6$ okun yalnızca $\sim 3{,}100$ tanesi $\epsilon = 0.001$ kutusuna düşer); bu da deneysel oranın $p(0.5) = 1$ etrafında yüzde birkaç dalgalanmasına yol açar.

<!--en:fface902-->
::: {.slide title="Derin Öğrenmede Atomlar, Yoğunluklar ve Karma Değişkenler"}

<!--en:b62ed923-->
[Ayrık, Sürekli ve Karma Dağılımlar]{.kicker}

<!--en:fc154e13-->
- **Atomlar ve yoğunluklar:** $P(X = x) > 0$ koşulunu sağlayan bir $x$ noktası bir **atomdur** (ayrık sınıf etiketleri $Y \in \{1,\dots,K\}$); buna karşılık tamamen sürekli $W_{ij} \sim \mathcal{N}(0, \sigma^2)$ ağırlıklarının sıfır atomu vardır.

<!--en:0bf19e72-->
- **Karma dağılımlar (düzeltilmiş Gauss / ReLU):** $X \sim \mathcal{N}(0, 1)$ değişkenini $Y = \max(0, X)$ içinden geçirmek tüm negatif girdileri **$P(Y = 0) = 1/2$ atomu** üzerine çökertir.

<!--en:e6d57d82-->
- **Pozitif yarı doğru:** Geriye kalan $50\%$ olasılık, $\frac{1}{\sqrt{2\pi}}e^{-y^2/2}$ Gauss yoğunluğuyla $(0, \infty)$ üzerine sürekli olarak yayılır.

<!--en:e002d1e8-->
::: {.slide title="Birikimli Dağılım Fonksiyonu (CDF)"}

<!--en:11cf4499-->
[Ayrık, Sürekli ve Karma Değişkenleri Birleştirme]{.kicker}

<!--en:4f4fca8b-->
- **Evrensel kurallar:** Her CDF monoton azalmayandır, sağdan süreklidir ($\lim_{y \downarrow x} F(y) = F(x)$) ve $F(-\infty) = 0$ değerinden $F(+\infty) = 1$ değerine uzanır.

<!--en:c502767a-->
- **Görsel imza:** Sürekli yoğunluklar için düzgün eğriler ($F(r) = r^2$), ayrık atomlar için merdivenler ve karma ReLU çıktıları için sıçramalarla birleşen düzgün tırmanışlar görülür.

<!--en:9f22c2ab-->
::: {.slide title="Yoğunluk Birikimli Dağılım Fonksiyonunun Türevidir"}

<!--en:6233b93e-->
[Kalkülüsün Temel Teoremi]{.kicker}

<!--en:2f199925-->
- **Önerme:** $X$, $x$ noktasında sürekli bir $p$ yoğunluğuna sahipse $F$ fonksiyonu $x$ noktasında türevlenebilirdir ve
  $$F'(x) = p(x)$$

<!--en:8061002b-->
- **İspat fikri:** $F(x) = \int_{-\infty}^x p(t)\,dt$ o noktaya kadarki alan fonksiyonu olduğundan Kalkülüsün Temel Teoremi $F'(x) = p(x)$ verir. Tekil noktalar sıfır kütle taşıdığından,
  $$\frac{P(x \le X < x + \epsilon)}{\epsilon} = \frac{F(x + \epsilon) - F(x)}{\epsilon} \xrightarrow{\epsilon \downarrow 0} F'(x)$$

<!--en:32b91030-->
- **Alan-eğim ikiliği:** Soldaki $\int_a^b p(x)\,dx$ taralı alanı sağdaki $F(b) - F(a)$ dikey yükselişine eşittir.

<!--en:7aea7e7f-->
::: {.slide title="Kantiller, Çeyreklikler ve Ters Dönüşüm Örneklemesi"}

<!--en:c835ea75-->
[Tekdüze Gürültüyü Hedef Örneklere Dönüştürme]{.kicker}

<!--en:f4964554-->
- **$F^{-1}(u)$ kantil fonksiyonu:** $F$ bir $x$ değerini bir $u \in (0, 1)$ olasılık düzeyine eşlerken tersi $F^{-1}(u)$, dağılımın $u$ kesrinin altında kaldığı eşiği döndürür.
  - Dart ($F(r) = r^2 \implies F^{-1}(u) = \sqrt{u}$): çeyreklikler $0.50$, **medyan $\sqrt{0.5} \approx 0.707$** ve $0.866$ değerleridir.

<!--en:086537d9-->
- **Önerme (ters dönüşüm örneklemesi):** $U \sim \mathrm{Unif}(0, 1)$ ise $X = F^{-1}(U)$ değişkeninin birikimli dağılım fonksiyonu $F$ olur:
  $$P\bigl(F^{-1}(U) \le x\bigr) = P\bigl(U \le F(x)\bigr) = F(x)$$

<!--en:d886314f-->
- $p = F'$ büyük olduğunda $F$ dik biçimde yükselir ve tekdüze dikey düzeyleri yoğun yatay örneklere sıkıştırır.

<!--en:91607942-->
::: {.slide title="Disk Üzerinde Naif R = U Kestirmesi Neden Başarısız Olur?"}

<!--en:da5fba20-->
[Örnekleme Tuzağı ve Doğrulama]{.kicker}

<!--en:70c6bb89-->
$10^6$ adet $R = \sqrt{U}$ ters dönüşüm çekilişini iki boyutlu ret örneklemesiyle atılan dart okları ve naif $R = U$ kestirmesiyle karşılaştırma:

<!--en:d8ec70e6-->
**$R = U$ seçiminin geometrik çarpıtması:** $R = U$ atamak radyal uzaklıkları $[0, 1]$ üzerine tekdüze yayarak okların $25\%$ yerine $50\%$ kadarını $r < 0.5$ içine yerleştirir ve ortalama yarıçapı düşük tahmin eder ($0.667$ yerine $0.500$).

<!--en:a62f8cb1-->
::: {.slide title="Beklenti: Bir Dağılımın Kütle Merkezi"}

<!--en:b9dd6c54-->
[Birinci Moment ve Bilinçsiz İstatistikçi Yasası]{.kicker}

<!--en:015272e4-->
- **Dart ortalaması ve medyanı:** $\mathbb{E}[R] = \int_0^1 r(2r)\,dr = \frac{2}{3} \approx 0.667$ değeri, uzun sol kuyruk kütle merkezini içe doğru çektiği için $\sqrt{0.5} \approx 0.707$ medyanının biraz altında kalır.

<!--en:93729bed-->
- **Bilinçsiz istatistikçi yasası ve varlık koşulu:** $\int |g(x)|\,p(x)\,dx < \infty$ sağlandığı sürece herhangi bir $g(X)$ fonksiyonunun ortalaması, $p_{g(X)}$ türetilmeden doğrudan $p(x)$ ağırlıklarıyla alınır.

<!--en:ce7fc577-->
::: {.slide title="Beklentinin Doğrusallığı Bağımsızlık Gerektirmez"}

<!--en:f337c0f6-->
[Ortalamanın Cebiri]{.kicker}

<!--en:617a9e42-->
**Önerme (beklentinin doğrusallığı):** Ortalamaları sonlu olan herhangi iki $X, Y$ rastgele değişkeni ve $c, d \in \mathbb{R}$ sabitleri için,

<!--en:f89e5627-->
- **Toplamsallığın ispatı:** $x_i + y_j$ toplamını $p_{ij} = P(X=x_i, Y=y_j)$ bileşik dağılımıyla ağırlıklandırıp her toplamı ayrı ayrı marjinalleştirmek şunu verir:
  $$\sum_{i,j} (x_i + y_j)p_{ij} = \sum_i x_i \underbrace{\sum_j p_{ij}}_{p_X(x_i)} + \sum_j y_j \underbrace{\sum_i p_{ij}}_{p_Y(y_j)}$$

<!--en:c1415628-->
- **Derin öğrenmede önemi:**
  * $\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$ eşitliği **$X$ ve $Y$ güçlü biçimde bağımlı olduğunda bile** geçerlidir.
  * Korelasyonlu bir mini yığın veya belirteç dizisi üzerindeki beklenen ortalama kayıp her zaman tekil beklenen kayıpların ortalamasına eşittir.

<!--en:46148c86-->
::: {.slide title="Varyans ve Standart Sapma"}

<!--en:8269df49-->
[İkinci Merkezi Moment]{.kicker}

<!--en:700c48d8-->
- **Afin dönüşüm kuralı:** $d$ kadar ötelemek yayılımı değiştirmezken $c$ ile ölçeklemek varyansı karesiyle çarpar ($\mathrm{Var}(cX + d) = c^2\,\mathrm{Var}(X)$ ve $\sigma_{cX + d} = |c|\,\sigma_X$).

<!--en:c086bfda-->
- **Çözümlü kıyaslar:** Dart yarıçapı $R$ için $\mathbb{E}[R^2] = 1/2 \implies \mathrm{Var}(R) = 1/2 - 4/9 = 1/18$ ($\sigma_R \approx 0.236$); tekdüze $U(0, 1)$ için $\mathrm{Var}(U) = 1/3 - 1/4 = 1/12$ bulunur.

<!--en:644c7896-->
::: {.slide title="Markov Eşitsizliği: Yalnızca Ortalamadan Kuyruk Sınırları"}

<!--en:4fdee0af-->
[Tüm Yoğunlaşma Sınırlarının Atası]{.kicker}

<!--en:51a57a8b-->
- **Tek satırlık ispat:** Negatif olmayan her $X \ge 0$ sonucu için noktasal olarak $X \ge t\,\mathbf{1}_{X \ge t}$ sağlandığından beklenti almak $\mathbb{E}[X] \ge t\,P(X \ge t)$ verir.

<!--en:51b99297-->
- **Pratik kural ve soy ağacı:** Negatif olmayan herhangi bir anakütlenin en çok $10\%$ kadarı kendi ortalamasının $10\times$ katını aşabilir; Markov eşitsizliğini $(X-\mu)^2$ değişkenine uygulamak Chebyshev sınırını, $e^{\lambda X}$ değişkenine uygulamak ise Chernoff ve Hoeffding sınırlarını verir.

<!--en:3455cb52-->
::: {.slide title="Chebyshev Eşitsizliği ve Üç Atomlu Keskinliği"}

<!--en:8a5d2a6b-->
[İki Yönlü Varyans Sınırı]{.kicker}

<!--en:996deb64-->
- **Önerme (Chebyshev eşitsizliği):** Sonlu $\sigma_X^2 > 0$ varyansına sahip her $X$ ve her $\alpha > 0$ için,
  $$P\bigl(|X - \mu_X| \ge \alpha\sigma_X\bigr) \le \frac{1}{\alpha^2}$$

<!--en:425ccea2-->
- **İspat:** Markov eşitsizliğini negatif olmayan (ve ortalaması $\sigma_X^2$ olan) $Z = (X - \mu_X)^2$ değişkenine $t = \alpha^2\sigma_X^2$ eşiğinde uygulayın.

<!--en:9b9cf5a2-->
- **$1/\alpha^2$ neden iyileştirilemez:** $a - 2, a, a + 2$ noktalarında $q, 1-2q, q$ olasılıklı üç atomlu bir dağılım için $\sigma_X = 2\sqrt{2q}$ olur. $q = \frac{1}{2\alpha^2}$ seçmek dış atomları tam $\alpha\sigma_X = 2$ noktasına yerleştirerek $P(|X - a| \ge \alpha\sigma_X) = 2q = 1/\alpha^2$ tam eşitliğine ulaşır.

<!--en:e5bdbc43-->
::: {.slide title="En Kötü Durum ve Tipik Kuyruklar"}

<!--en:9428249a-->
[Chebyshev Sınırı ve Düzgün Dağılımlar]{.kicker}

<!--en:14c0f8d1-->
Chebyshev eşitsizliği tüm kuyruk kütlesini tam $\pm \alpha\sigma$ eşiğine yığan en kötü durum dağılımını kapsamak zorundadır. Düzgün dağılımlar çok daha hızlı incelir:

<!--en:bb5bbe6d-->
| Ortalamadan Uzaklık $|X - \mu|$ | Chebyshev Üst Sınırı ($1/\alpha^2$) | Dart Uzaklığı $R$ ($p(r)=2r$) | Gauss $\mathcal{N}(\mu, \sigma^2)$ |

<!--en:cf42b50a-->
| $\ge 3\sigma$ ($\alpha = 3$) | $11.1\%$ | $0.0\%$ ($[0,1]$ dışında) | $0.27\%$ |

<!--en:91d272de-->
**Dağılımdan bağımsız sınırların değeri:** $1/\alpha^2$ tek bir Gauss için gevşek olsa da onu bir $\bar{X}_n$ örneklem ortalamasına (varyansı $\sigma^2/n$ olan) uygulamak sonlu varyanslı *her* dağılım için Zayıf Büyük Sayılar Yasasını ispatlamaya yeter.

<!--en:de1f58d9-->
::: {.slide title="Ağır Kuyruklar ve Cauchy Dağılımı"}

<!--en:c273b1d7-->
[Momentler Var Olmadığında]{.kicker}

<!--en:221a93f8-->
- **Sonsuz ikinci moment ($\mathbb{E}[X^2] = \infty$):** Kuyruk $1/(\pi x^2)$ gibi cebirsel azaldığından $\int_{-L}^L x^2 p(x)\,dx = \frac{2}{\pi}(L - \arctan L) \to \infty$ olur.

<!--en:91dcc427-->
- **Tanımsız ortalama ($\mathbb{E}[|X|] = \infty$):** $\int_{-L}^L |x|\,p(x)\,dx = \frac{1}{\pi}\log(1+L^2) \to \infty$ olduğundan bakışımsız $[-L, 2L]$ sınırları $\int x\,p(x)\,dx \to \frac{\log 2}{\pi} \approx 0.221$ kaymasına yol açar.

<!--en:d1d0b38f-->
::: {.slide title="Ortalama Alma Başarısız Olduğunda: Gauss ve Cauchy Çekilişleri"}

<!--en:f53a25b4-->
[Büyük Sayılar Yasasının Bozulması]{.kicker}

<!--en:e545dc7a-->
- **Yıkıcı sıçramalar:** $n$ değeri $10^5$ düzeyine büyürken Gauss kümülatif ortalaması $1/\sqrt{n}$ hızında düzgün biçimde $0$'a yerleşir; buna karşılık Cauchy kümülatif ortalaması tek bir aşırı kuyruk çekilişi geldiği her seferde ani $O(1)$ sıçramalara uğrar.

<!--en:f8cf5308-->
- **Cauchy ortalamalarının ölçek değişmezliği:** Bağımsız $n$ standart Cauchy çekilişinin ortalaması tek bir Cauchy çekilişiyle *bire bir aynı dağılıma* sahiptir ($P(|\bar{X}_{1000}| > 1) = 0.50$, tıpkı $P(|X_1| > 1) = 0.50$ gibi).

<!--en:f6f22062-->
- **Derin öğrenmeye etkisi:** Mini yığın SGD gradyan gürültüsü ağır kuvvet yasası kuyrukları sergilediğinde ($\alpha < 2$ ile $P(|X| > t) \sim t^{-\alpha}$), naif ortalama alma başarısız olur ve gradyan kırpma gerekir.

<!--en:d3b10bd0-->
::: {.slide title="Kavram Kontrolü: Yoğunluklar, Kantiller ve Kuyruk Sınırları"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:294413a6-->
Bu bölümdeki üç temel hesap üzerinde sezginizi sınayın:

<!--en:f8ca750e-->
1. **Kuvvet yasası örnekleyicisi ve kırpma:** $x \ge 1$ için $p(x) = 1/x^2$ (aksi hâlde $0$) olsun. Bu dağılımın $F(x)$ birikimli dağılım fonksiyonu, $X = F^{-1}(U)$ ters dönüşüm örnekleyicisi ve $\mathbb{E}[X]$ beklentisi nedir?

<!--en:95f93e65-->
2. **Afin varyans ve Chebyshev:** $\mathrm{Var}(X) = 2$ ise $\mathrm{Var}(3X - 7)$ nedir? $\sigma_X > 0$ olan herhangi bir rastgele değişken için $|X - \mu_X| \ge 4\sigma_X$ olayının alabileceği en büyük olasılık nedir?

<!--en:1e52ac85-->
3. **He ilklemesi ve düzeltilmiş Gauss:** $X \sim \mathcal{N}(0, 1)$ ile $Y = \max(0, X)$ ReLU çıktısı için simetriyi ($X^2 = Y^2 + \min(0, X)^2$) kullanarak $\mathbb{E}[Y^2]$ değerini bulun. He ilklemesi ağırlık varyansını neden $2$ ile çarpar?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:caf5621d-->
1. $x \ge 1$ için $F(x) = \int_1^x t^{-2}\,dt = 1 - 1/x$ bulunur. $1 - 1/x = U$ denklemini çözmek **$X = 1/(1 - U)$** örnekleyicisini verir (medyan $= 2$). Ortalaması $\int_1^\infty x(1/x^2)\,dx = [\log x]_1^\infty = \boldsymbol{\infty}$ olur ($c$ düzeyinde kırpmak sonlu $1 + \log c$ ortalamasını verir).

<!--en:656b584f-->
2. $\mathrm{Var}(3X - 7) = 3^2 \mathrm{Var}(X) = \mathbf{18}$ olur (öteleme düşer, ölçek karesiyle gelir). Chebyshev eşitsizliği uyarınca $P(|X - \mu_X| \ge 4\sigma_X) \le 1/4^2 = \mathbf{1/16 = 6.25\%}$ bulunur.

<!--en:2f250402-->
3. $\mathbb{E}[X^2] = 1$ olduğundan ve $Y \cdot \min(0, X) = 0$ ile $Y^2$, $\min(0, X)^2$ ile aynı dağılıma sahip olduğundan $2\mathbb{E}[Y^2] = 1 \implies \boldsymbol{\mathbb{E}[Y^2] = 1/2}$ elde ederiz. He ilklemesi katmanlar boyunca birim aktivasyon ikinci momentini korumak için ağırlık varyansını $2$ ile çarpar.

<!--en:a0938641-->
::: {.slide title="Özet: Rastgele Değişkenler, Momentler ve Kuyruklar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:b4bb6742-->
| Kavram | Matematiksel Tanım / Kural | Dart Kıyası (Birim Diskte $R$) | Derin Öğrenmedeki Rolü |

<!--en:4714054b-->
| **Olasılık yoğunluğu $p(x)$** | $P(a < X \le b) = \int_a^b p(x)\,dx$, $p \ge 0$, $\int p = 1$ | $[0, 1]$ üzerinde $p(r) = 2r$ ($P(R = r) = 0$) | Sürekli temsiller, ağırlıklar ve gürültü |

<!--en:591d6529-->
| **CDF ve türev** | $F(x) = P(X \le x) = \int_{-\infty}^x p(t)\,dt$, $F'(x) = p(x)$ | $F(r) = r^2$, $P(R > 0.5) = 1 - 0.5^2 = 0.75$ | Sürekli, ayrık ve karma (ReLU) dağılımları birleştirir |

<!--en:a8bfa667-->
| **Ters dönüşüm örnekleyicisi** | $U \sim \mathrm{Unif}(0, 1)$ için $X = F^{-1}(U)$ CDF olarak $F$ verir | $R = \sqrt{U}$ (medyan $F^{-1}(0.5) \approx 0.707$) | Keyfi tek boyutlu dağılımlardan örnekleme ve kalibrasyon |

<!--en:511f91d9-->
| **Beklenti ve doğrusallık** | $\mathbb{E}[g(X)] = \int g(x)p(x)\,dx$; $\mathbb{E}[X+Y] = \mathbb{E}[X]+\mathbb{E}[Y]$ | $\mathbb{E}[R] = \int_0^1 2r^2\,dr = 2/3 \approx 0.667$ | Yansız deneysel risk ve SGD gradyanları |

<!--en:579e8d8c-->
| **Varyans ve afin ölçekleme** | $\mathrm{Var}(X) = \mathbb{E}[X^2] - \mu^2$; $\mathrm{Var}(cX+d) = c^2\mathrm{Var}(X)$ | $\mathbb{E}[R^2] = 1/2 \implies \mathrm{Var}(R) = 1/18$ | Aktivasyon ölçek denetimi ve katman normalleştirmesi |

<!--en:2a4eacc5-->
| **Markov ve Chebyshev sınırları** | $P(X \ge t) \le \mathbb{E}[X]/t$; $P(\|X-\mu\| \ge \alpha\sigma) \le 1/\alpha^2$ | Tam $2\sigma$ kuyruğu $3.8\% \le 25\%$ sınırı | Dağılımdan bağımsız kuyruk ve yakınsama güvenceleri |

<!--en:82b9d9ab-->
| **Ağır kuyruklar (Cauchy)** | Cebirsel azalma $p(x) \sim x^{-(\alpha+1)}$ ($\mathbb{E}[\|X\|^k] = \infty, k \ge \alpha$) | Cauchy ($\alpha=1$): ortalama/varyans yok, $\bar{X}_n \stackrel{d}{=} X_1$ | Ağır kuyruklu SGD gürültüsü altında gradyan kırpma |
