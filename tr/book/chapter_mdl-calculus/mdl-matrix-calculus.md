<!--en:f4c72ea5-->
# Matris Kalkülüsü

<!--en:73790c9f-->
Son iki bölümde kayıp fonksiyonunu skaler değişkenlerin bir fonksiyonu olarak ele aldık. :numref:`sec_mdl-multivariable_calculus` içinde gradyanını kısmi türevlerden oluşan bir sütun halinde bir araya getirdik, :numref:`sec_mdl-chain-rule-graphs` içinde ise düğüm başına tek bir sayı düşen bir çizge üzerinde geri geçiş yaparak bu sütunu hesapladık. Oysa bir sinir ağı skalerlerle yazılmaz: her katman bir vektörü bir vektöre eşler ve ağırlıkları bir matris oluşturur. Bir kaybın bir vektöre ya da matrise göre türevi nedir ve bunu tüm bir katman için tek seferde nasıl hesaplarız?

<!--en:a9950bb3-->
Elle çözülebilecek kadar küçük bir ağ neye ihtiyacımız olduğunu açıkça gösterir. İki girdisi, iki ReLU gizli birimi ve tek bir çıktısı olan şu ağı düşünelim:

<!--en:3d87584d-->
burada $\boldsymbol\varphi$ her elemana $\max(0,\cdot)$ uygular. $\mathbf x=(1,1)$ girdisinde ön aktivasyonlar $\mathbf W_1\mathbf x+\mathbf b=(3,-2)$ olur; dolayısıyla ikinci gizli birim kapalıdır, gizli vektör $(3,0)$ değerini alır ve çıktı $g=6$ çıkar. Bir eğitim adımı bu çıktı hakkında üç soru doğurur. Birincisi, girdi küçük bir $\boldsymbol\delta$ kadar hareket ederse çıktı, sütun gradyanının devriği olan iki sayılık bir satır uyarınca $2\delta_1+4\delta_2$ kadar değişir. İkincisi, ağırlık matrisi $\Delta\mathbf W_1$ kadar hareket ederse çıktı $2\,\Delta W_{11}+2\,\Delta W_{12}$ kadar değişir ve ikinci satır üzerinden hiç etkilenmez; demek ki bir matrise göre türev de bizzat bir matristir ve burada $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$ değerine eşittir. Üçüncüsü, $\mathbf x\mapsto\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ gizli katmanı bir vektörü bir vektöre eşler. Bunun türevini ne skaler bir eğim ne de bir gradyan vektörü betimleyebilir; üstelik çıktı $\mathbf W_1$ matrisine yalnızca bu katman üzerinden bağlıdır.

<!--en:9896c009-->
Bu tür türevlerde elle işlem yaparken hata yapmak şaşırtıcı derecede kolaydır. Kare bir ağırlık matrisinde bir devrik işaretini unutursanız boyutlar yine de uyuşur, hiçbir hata üretilmez ve eğitim sessizce raydan çıkar. Matris türevlerine ilişkin başvuru tabloları yüzlerce satıra uzansa da hazır formüllere bakmak bu tür dikkatsizliklere karşı pek koruma sağlamaz.

<!--en:1fb10f31-->
Bu bölüm üç soruyu da tek bir nesne ve tek bir ilkeyle yanıtlar. Vektör değerli bir dönüşümün türevi, o dönüşümün en iyi doğrusal yaklaşıklaması olarak tanımlanan bir matris, yani *Jacobi matrisidir*. Dönüşümleri bileştirmek kendi Jacobi matrislerini çarpar; böylece bir ağın türevi her katmandan birer tane gelen matrislerin çarpımına dönüşür. Bir katmanın ihtiyaç duyduğu her gradyan (doğrusal ve karesel formlar, en küçük kareler, matris çarpımları ve softmax) tek bir yöntemden çıkar: fonksiyonun birinci mertebeden değişimini yazın ve gradyanı bunun katsayısı olarak okuyun. Aynı yöntem hem :numref:`sec_backprop` içinde kullanılan her katmanın geri geçiş kuralını hem de :numref:`subsec_softmax_and_derivatives` içindeki $\mathbf p-\mathbf y$ sınıflandırıcı gradyanını üretir.

<!--en:da468fe6-->
Üç sonuç akılda tutulmaya değerdir: :eqref:`eq_mdl-jacobian-product` Jacobi matrisleri çarpımı, bir gradyanın her zaman kendi değişkeniyle aynı şekle sahip olduğu kuralı ve bir matris çarpımı için :eqref:`eq_mdl-matmul-vjp` geri geçiş kuralı. İlk okumada zincir kuralının ispatını atlayabilirsiniz ama diferansiyel yöntemini (:numref:`subsec_mdl-differential-method`) atlamayın; çünkü bundan sonra gelen her şey ona dayanır.

<!--en:857f9054-->
Bu bölüm boyunca aşağıdaki içe aktarmaları kullanıyoruz.

<!--en:85828374-->
## Jacobi Matrisi

<!--en:034d0cbc-->
### En İyi Doğrusal Yaklaşıklama

<!--en:e8b70472-->
$\mathbf x=(1,1)$ yakınında ağımızın gizli katmanı afindir; dolayısıyla doğrusal yaklaşıklaması orada tamdır ve incelenecek bir hata bırakmaz. Bu nedenle işe hem burada hem de bir sonraki bölümde ortak örnek olarak kullanacağımız eğrisel bir dönüşümle başlayalım ve tanım yerli yerine oturduğunda ağa geri dönelim:

<!--en:57c9a288-->
$\mathbf x_0$ noktasında dönüşüm $\mathbf f(\mathbf x_0)=(0.9794,\ 0.6250)$ değerini alır. İki çıktının her birinin iki kısmi türevi vardır: $\partial f_1/\partial x=1$, $\partial f_1/\partial y=\cos y=0.8776$, $\partial f_2/\partial x=x=0.5$ ve $\partial f_2/\partial y=1$. Bu dört sayıyı her çıktıya bir satır ve her girdiye bir sütun düşecek biçimde bir matrise yerleştiririz:

<!--en:fec0a449-->
$j$. sütun, $j$. girdi hareket ettiğinde her iki çıktının nasıl tepki verdiğini kaydeder. Küçük $\boldsymbol\delta$ adımları için $\mathbf f(\mathbf x_0+\boldsymbol\delta)\approx\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$ olması ve başka hiçbir matrisin $\mathbf f$ dönüşümüne bu kadar yakından yaklaşamaması anlamında bu matris, $\mathbf f$ dönüşümünün $\mathbf x_0$ noktasındaki türevidir.

<!--en:5b6eb18a-->
Tek değişkende türev, $f(x+\delta)\approx f(x)+f'(x)\,\delta$ biçimindeki en iyi doğru uyumunun eğimidir. Vektör değerli genelleme de aynı yerel yaklaşıklamaya dayanır. Aşağıdaki koşulu sağlayan bir $\mathbf J\in\mathbb R^{m\times n}$ matrisi varsa $\mathbf f:\mathbb R^n\to\mathbb R^m$ dönüşümü $\mathbf x$ noktasında *türevlenebilirdir* deriz:

<!--en:d2d1660b-->
yani $\boldsymbol\delta\to\mathbf 0$ iken $\mathbf f(\mathbf x)+\mathbf J\boldsymbol\delta$ doğrusal modelinin hatasının $\|\boldsymbol\delta\|$ normuna bölümü sıfıra yakınsar. Böyle bir matris var olduğunda tektir. Ona $\mathbf J_{\mathbf f}(\mathbf x)$ *Jacobi matrisi* adını veririz ve elemanları doğrudan kısmi türevlerden oluşur:

<!--en:03a5d172-->
Nedenini görmek için :eqref:`eq_mdl-jacobian-linearization` bağıntısında $\boldsymbol\delta=t\,\mathbf e_j$ pertürbasyonunu ($j$. koordinat ekseni boyunca küçük bir adım) yerine koyun ve $i$. bileşene bakın. İfadeyi $t$ değerine bölüp $t\to0$ limitine geçmek, başlangıçta hangi $\mathbf J$ matrisini almış olursak olalım $(i,j)$ konumunda $\partial f_i/\partial x_j$ kısmi türevini bırakır. Demek ki $\mathbf J$ matrisini tanımlayan şey doğrusal yaklaşıklama, elemanlarını sağlayan ise kısmi türevlerdir.

<!--en:5c101401-->
Kısmi türevlerin varlığı tek başına türevlenebilirliği garanti etmez. :numref:`subsec_mdl-gradient` içinden $f(0,0)=0$ ile verilen $f(x,y)=2xy/(x^2+y^2)$ fonksiyonunu hatırlayın: orijinde her iki kısmi türev de $0$ olduğu halde $x=y$ köşegeni boyunca her yerde $f$ değeri $1$'e eşittir. Tek aday Jacobi matrisi sıfır satır vektörüdür ve bunun köşegen üzerindeki yaklaşıklama hatası $\boldsymbol\delta$ ne kadar küçülürse küçülsün $1$ olarak kalır; dolayısıyla $f$ fonksiyonunun orijinde Jacobi matrisi yoktur. Bu tür davranışları dışlamak için kısmi türevlerin sürekliliği yeterlidir: her $\partial f_i/\partial x_j$ kısmi türevi $\mathbf x$ komşuluğunda mevcut ve $\mathbf x$ noktasında sürekliyse $\mathbf f$ dönüşümü $\mathbf x$ noktasında türevlenebilirdir :cite:`Rudin.1976`.

<!--en:d6346454-->
:numref:`fig_mdl-cal-jacobian-ellipse` bu tanımı geometrik olarak canlandırır: $\mathbf x_0$ yakınında dönüşüm kendi Jacobi matrisi gibi davranır. $\mathbf x_0$ etrafındaki $r$ yarıçaplı bir çember, yarı eksenleri $\mathbf J$ matrisinin tekil değerlerinin $r$ katı olan $\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$ ($\|\boldsymbol\delta\|=r$) elipsinin hemen hemen üzerine eşlenir (:numref:`sec_mdl-svd-low-rank` içinde gösterildiği gibi her matris birim çemberi bu yarı eksenlere sahip bir elipse eşler). Burada tekil değerler $1.706$ ve $0.329$ olduğundan $0.35$ yarıçaplı çember yarı eksenleri $0.60$ ve $0.12$ olan bir elipse dönüşür. Gerçek görüntü ile elips arasındaki en büyük fark $r=0.35$ için $0.061$ ve $r=0.175$ için $0.015$ olur: yarıçapı yarıya indirmek farkı dörtte birine düşürür.

<!--en:6e36b754-->
![Türevlenebilir bir dönüşüm yerel olarak kendi Jacobi matrisidir. $\mathbf x_0=(0.5,0.5)$ etrafında $0.35$ ve $0.175$ yarıçaplı iki çember (sol) ve $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ altındaki görüntüleri (sağ, mavi çizgi) ile $\mathbf f(\mathbf x_0)+\mathbf J(\mathbf x_0)\boldsymbol\delta$ elipsleri (turuncu kesikli çizgi). Her elipsin yarı eksenleri yarıçap ile $\mathbf J$ matrisinin $1.71$ ve $0.33$ tekil değerlerinin çarpımıdır. Yarıçapı yarıya indirmek görüntü ile elips arasındaki en büyük farkı $0.061$ düzeyinden $0.015$ düzeyine indirerek $o(\|\boldsymbol\delta\|)$ kalan terimini doğrular.](../img/mdl-cal-jacobian-ellipse.svg)

<!--en:52fa1559-->
Tanım, doğrusal model hatasının $\|\boldsymbol\delta\|$ normuna bölümünün sıfıra gittiğini garanti eder ama ne kadar hızlı gittiğini söylemez. Bir pertürbasyonu her adımda on kat küçültelim ve bu oranı inceleyelim.

<!--en:c916787b-->
Oran $0.09$ değerinden sırasıyla $0.009$, $0.0009$ ve $0.00009$ değerlerine düşer. Sıfıra yakınsaması tanımdaki $o(\|\boldsymbol\delta\|)$ kalanını doğrular. Ayrıca $\|\boldsymbol\delta\|$ normundaki her on katlık küçülmede oranın da on kat düştüğüne dikkat edin; bu durum hatanın kendisinin yüz kat düştüğü ve $O(\|\boldsymbol\delta\|^2)$ mertebesinde olduğu anlamına gelir. Tanım yalnızca ilk özelliği vaat eder; daha hızlı olan karesel sönümlenme ise $\mathbf f$ dönüşümünün sürekli ikinci türevlere sahip olmasından kaynaklanır.

<!--en:aaee95f0-->
### Gradyanlar, Hesse Matrisleri ve Türevin Şekli

<!--en:99eab6cd-->
:numref:`sec_mdl-multivariable_calculus` içindeki hem gradyan hem de Hesse matrisi Jacobi matrisinin özel durumlarıdır. Onlara bu gözle bakmak, elle yapılan her türetimde karşımıza çıkan bir şekil sorusunu kesin biçimde çözer: bir türevin satır mı yoksa sütun mu olduğu ve bir matrise göre türevin nasıl düzenlenmesi gerektiği.

<!--en:3c0fda6b-->
Skaler değerli bir $f:\mathbb R^n\to\mathbb R$ fonksiyonu ($m=1$) için Jacobi matrisi tek bir satırdır, yani $\partial f/\partial\mathbf x=[\partial f/\partial x_1,\ldots,\partial f/\partial x_n]$ biçimindedir ve :eqref:`eq_mdl-jacobian-linearization` bağıntısı $f(\mathbf x+\boldsymbol\delta)\approx f(\mathbf x)+(\partial f/\partial\mathbf x)\,\boldsymbol\delta$ birinci mertebeden açılımına dönüşür. :numref:`sec_mdl-multivariable_calculus` içinde gradyanı bir sütun vektörü olarak yazmıştık. Bu ikisi yalnızca birbirinin devriğidir:

<!--en:a2b3c086-->
kitap boyunca her birini kendi amacına uygun yerde kullanırız. Vektör değerli dönüşümlerin Jacobi matrisleri çıktı başına bir satır düşecek biçimde $m\times n$ boyutludur; böylece aşağıda kuracağımız zincir kuralı devrik almaya gerek kalmadan temiz biçimde bileşir. Skalerlerin gradyanları ise bir optimize edicinin doğrudan çıkarabilmesi için $\mathbf x$ şekliyle eşleşen $\nabla_{\mathbf x}f$ sütun vektörleridir. Girişteki ağımızda $\partial g/\partial\mathbf x=(2,\ 4)$ ifadesi $1\times2$ boyutlu bir Jacobi matrisi iken $\nabla_{\mathbf x}g=(2,4)^\top$ sütun gradyanıdır.

<!--en:09191df4-->
Bir $\mathbf W\in\mathbb R^{p\times q}$ matrisinin skaler fonksiyonu için bir uzlaşıma daha ihtiyacımız vardır. $\nabla_{\mathbf W}f$ gradyanını, $\mathbf W$ şekliyle eşleşecek biçimde elemanları $\partial f/\partial W_{ij}$ olan $p\times q$ matrisi olarak tanımlarız. Bu durumda birinci mertebeden açılım şöyle yazılır:

<!--en:6ed0c8ac-->
burada $\langle\cdot,\cdot\rangle$ iç çarpımı, tıpkı vektörlere düzleştirilmiş matrislerin olağan nokta çarpımı gibi aynı şekilli iki matrisi eleman eleman çarpar ve çarpımları toplar. Sözlü olarak, $f$ içindeki birinci mertebeden değişim tüm elemanlar üzerinden "duyarlılık çarpı oynama miktarı" toplamıdır. Giriş örneğimizde $\nabla_{\mathbf W_1}g$, $2\times2$ boyutlu $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$ matrisidir ve $\langle\nabla_{\mathbf W_1}g,\Delta\mathbf W_1\rangle=2\,\Delta W_{11}+2\,\Delta W_{12}$ daha önce bulduğumuz değişimi geri verir. Bu uzlaşım bölümdeki her formül için tek bir sağlamlık testi sunar: bir gradyan her zaman kendi değişkeninin şekline sahiptir. Türetilen bir gradyan bu şekle uymuyorsa bir devrik işareti eksik demektir.

<!--en:485f2187-->
Bir kez daha türev almak Hesse matrisini devreye sokar. $\nabla f:\mathbb R^n\to\mathbb R^n$ gradyan alanı kendi başına vektör değerli bir dönüşümdür ve Jacobi matrisi, elemanları $[\mathbf H_f]_{ij}=\partial^2 f/\partial x_i\partial x_j$ olan ikinci kısmi türevler matrisi, yani $\mathbf H_f$ Hesse matrisidir. Tam anlamıyla $[\mathbf J_{\nabla f}]_{ij}=\partial^2 f/\partial x_j\partial x_i$ iki türevi ters sırayla alır, ancak karışık kısmi türevler sürekli olduğu sürece ikisi çakışır ve $\mathbf H_f$ simetriktir (:numref:`sec_mdl-multivariable_calculus` içindeki Clairaut–Schwarz teoremi).

<!--en:c2908534-->
## Jacobi Matrisleri İçin Zincir Kuralı

<!--en:97899d81-->
Bir sinir ağı katmanların bileşimidir. Skalerlerden oluşan bir çizgede zincir kuralı bir girdiden bir çıktıya uzanan her yol üzerindeki türev çarpımlarını toplamıştı (:numref:`subsec_mdl-chain-rule-paths`). Katmanlar vektör değerli dönüşümler olduğunda yollar üzerinden alınan bu toplam bir matris çarpımına dönüşür.

<!--en:98da1538-->
### Matris Çarpımı Olarak Bileşim

<!--en:58801f19-->
**Önerme (zincir kuralı).** *$\mathbf f:\mathbb R^n\to\mathbb R^p$ dönüşümü $\mathbf x$ noktasında ve $\mathbf g:\mathbb R^p\to\mathbb R^m$ dönüşümü $\mathbf f(\mathbf x)$ noktasında türevlenebilirse $\mathbf g\circ\mathbf f$ bileşimi de $\mathbf x$ noktasında türevlenebilirdir ve*

<!--en:70d285b2-->
**İspat.** $\mathbf y=\mathbf f(\mathbf x)$, $\mathbf A=\mathbf
J_{\mathbf f}(\mathbf x)$ ve $\mathbf B=\mathbf J_{\mathbf g}(\mathbf y)$ yazalım. Temel düşünce, $\mathbf f$ için kurulan doğrusal modeli $\mathbf g$ için kurulan doğrusal modelin içinde yerine koymaktan ibarettir. :eqref:`eq_mdl-jacobian-linearization` uyarınca $\mathbf f(\mathbf x+\boldsymbol\delta)=\mathbf y+\mathbf A\boldsymbol\delta
+o(\|\boldsymbol\delta\|)$ olur. Bu yer değiştirmeye $\boldsymbol\eta=\mathbf A\boldsymbol\delta+o(\|\boldsymbol\delta\|)$ adını verip $\mathbf g$ içine koyduğumuzda şunu elde ederiz:

<!--en:f9e388d4-->
İkinci eşitlik iki olguya dayanır. Birincisi, $o(\|\boldsymbol\delta\|)$ mertebesindeki bir kalanı sabit $\mathbf B$ matrisiyle çarpmak onu yine $o(\|\boldsymbol\delta\|)$ bırakır. İkincisi, $\|\boldsymbol\eta\|\le\|\mathbf A\|\,\|\boldsymbol\delta\|+o(\|\boldsymbol\delta\|)$ büyüklüğü $\|\boldsymbol\delta\|$ normunun sabit bir katıyla sınırlı olduğundan, $\mathbf g$ içinden gelen $o(\|\boldsymbol\eta\|)$ kalanı da $o(\|\boldsymbol\delta\|)$ mertebesindedir; salt cebirsel olmayan tek adım budur. Dolayısıyla $\boldsymbol\delta$ katsayısı :eqref:`eq_mdl-jacobian-linearization` tanımını sağlayan bir matristir ve teklik gereği bileşimin Jacobi matrisidir: $\mathbf J_{\mathbf g\circ\mathbf f}=\mathbf B\mathbf A$. $\blacksquare$

<!--en:45fafdb2-->
Çarpımın tek bir elemanına bakmak skaler yollar üzerinden toplam formülünü geri verir: $[\mathbf B\mathbf A]_{ik}=\sum_j (\partial g_i/\partial y_j)(\partial f_j/\partial x_k)$ ifadesi, $x_k$ girdisinden $g_i$ çıktısına giden her yol boyunca türev çarpımlarını tüm $y_j$ ara değişkenleri üzerinden toplar.

<!--en:8b504874-->
### Ağın Jacobi Matrisi

<!--en:68938a3f-->
Girişteki ağımıza geri dönersek onu üç dönüşümün bileşimi olarak görebiliriz: $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$ afin dönüşümü, $\mathbf h=\boldsymbol\varphi(\mathbf a)$ ReLU aktivasyonu ve $g=\mathbf w_2^\top\mathbf h$ doğrusal çıktısı. İlk dönüşüm zaten afin olduğundan Jacobi matrisi $\mathbf W_1$ olur; ek girdi eğimi değiştirmeden yalnızca değeri kaydırır. ReLU her elemana bağımsız olarak etki eder, $a_i>0$ olan yerde $1$ ve $a_i<0$ olan yerde $0$ eğimine sahiptir; dolayısıyla Jacobi matrisi bu eğimlerin $\mathbf m$ *maskesinden* kurulan $\operatorname{diag}(\mathbf m)$ köşegen matrisidir. Son olarak çıktı dönüşümünün Jacobi matrisi $\mathbf w_2^\top$ satırıdır. $\mathbf a=(3,-2)$ ve $\mathbf m=(1,0)$ olan $\mathbf x=(1,1)$ noktasında zincir kuralı bu üç çarpanı çarpar:

<!--en:1ead6a0f-->
Maske $\mathbf w_2^\top$ satırının ikinci elemanını sıfırladığından $\mathbf W_1$ matrisinin ikinci satırı çıktıya hiç ulaşamaz: etkin olmayan bir birimin ağırlıkları türeve hiçbir katkı yapmaz (:numref:`fig_mdl-cal-relu-net-jacobian`). Elde edilen $(2,4)$ satırı girişteki $2\delta_1+4\delta_2$ değişimiyle bire bir eşleşir. Farklı bir girdide maske değişir ve onunla birlikte Jacobi matrisi de değişir. Sözgelimi $\mathbf x=(2,-3)$ noktasında ön aktivasyonlar $(-4,5)$ olur, maske $(0,1)$ durumuna döner ve $\mathbf J_g=(0,\ -1)\,\mathbf W_1=(-3,\ 1)$ bulunur. ReLU parçalı doğrusal olduğundan, maskeyi sabit tutacak kadar küçük her adım için her eksen boyunca alınan sonlu fark bu elemanları tam olarak yeniden üretir (:exref:`ex_mdl-matrix-calculus-relu-jacobian` alıştırması).

<!--en:e51639d5-->
![$\mathbf x=(1,1)$ noktasında 2-2-1 ReLU ağının Jacobi matrisi üç matrisin çarpımıdır. İkinci birimin ön aktivasyonu $-2$ olduğundan maske elemanı $0$ olur ve $\mathbf W_1$ matrisinin ikinci satırı çıktıya hiç ulaşmaz: $\mathbf J_g=\mathbf w_2^\top\operatorname{diag}(1,0)\,\mathbf W_1=(2,\ 4)$.](../img/mdl-cal-relu-net-jacobian.svg)

<!--en:20bd6e44-->
Her çok katmanlı algılayıcı aynı iki tür çarpandan kurulur. Bir $\mathbf x\mapsto\mathbf W\mathbf x$ yoğun katmanının Jacobi matrisi $\mathbf W$ matrisidir. Eleman bazında uygulanan bir $\boldsymbol\varphi(\mathbf x)=(\varphi(x_1),\ldots,\varphi(x_n))$ aktivasyonu farklı koordinatları birbirine bağlamadığından Jacobi matrisi köşegendir: $\mathbf J_{\boldsymbol\varphi}(\mathbf x)=\operatorname{diag}\bigl(\varphi'(x_1),\ldots,\varphi'(x_n)\bigr)$. Bu yazım $\varphi$ fonksiyonunun her $x_i$ noktasında türevlenebilir olduğunu varsayar; ReLU fonksiyonunun $0$ noktasında türevi yoktur ve çerçeveler burada uzlaşım gereği sabit bir değer atar (:numref:`sec_mdl-tangent-fails`). $K$ derinlikli bir ağ $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$ bileşimidir ve :eqref:`eq_mdl-jacobian-chain` kuralını ardışık uygulamak türevini tek bir çarpıma dönüştürür:

<!--en:407c25d6-->
burada her çarpan kendi katmanının girdisinde hesaplanır. Birbirini izleyen yoğun katmanlar ve aktivasyonlar için bu çarpım $\mathbf J=\operatorname{diag}(\boldsymbol\varphi_K')\,\mathbf W_K\cdots
\operatorname{diag}(\boldsymbol\varphi_1')\,\mathbf W_1$ biçimini alır: köşegen matrislerle aralanmış ağırlık matrisleri. Bir vektörü köşegen bir matrisle çarpmak yalnızca her elemanı ölçeklediğinden, her aktivasyon çarpanı $O(n^2)$ yerine $O(n)$ işleme mal olur.

<!--en:d9a0f71e-->
Şimdi bölümün ilerleyen kısımlarında yeniden kullanacağımız 2-2-1 ağını kodda tanımlayalım ve $\mathbf w_2^\top\operatorname{diag}(\mathbf m)\mathbf W_1$ çarpımını otomatik türev almanın döndürdüğü gradyanla karşılaştıralım.

<!--en:d7a68f3f-->
Her iki satır da beklendiği gibi $(2,4)$ yazdırır.

<!--en:2baa70c8-->
:eqref:`eq_mdl-jacobian-product` çarpımı aynı zamanda derin bir ağ boyunca türevin ne kadar büyüyebileceğini veya küçülebileceğini de söyler. Her çarpan aynı $\mathbf W$ matrisi olduğunda (aktivasyonları bir kenara bırakırsak her adımda tek bir ağırlık matrisi uygulayan yinelemeli bir ağda olduğu gibi) çarpım $\mathbf W^K$ biçimine sadeleşir. Köşegenleştirilebilir bir $\mathbf W=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$ matrisinde $\mathbf W^K=\mathbf V\boldsymbol\Lambda^K\mathbf V^{-1}$ olduğundan, büyük $K$ değerleri için normu en büyük mutlak değerli özdeğer $\lambda_{\max}$ olmak üzere $|\lambda_{\max}|^K$ gibi büyür veya küçülür: $0.9^{50}\approx0.005$ iken $1.1^{50}\approx117$ olur. Bu üstel ölçeklenme derin ve yinelemeli ağların kaybolan ve patlayan gradyan problemidir (:numref:`sec_numerical_stability`, :numref:`sec_bptt`). $|\lambda_{\max}|^K$ hızının yalnızca uzun erimli davranışı betimlediğini unutmayın. $\mathbf V$ içindeki özvektörler diklikten uzak olduğunda çarpım en sonunda sönümlenmeden önce pek çok adım boyunca büyüyebilir (:numref:`subsec_mdl-transient-growth`); birbirinden farklı çarpanların çarpımı ise özdeğerlerden ziyade tekil değerlerce yönetilir (:numref:`subsec_mdl-jacobian-products`).

<!--en:9b2e77ec-->
Bununla birlikte eğitim açısından :eqref:`eq_mdl-jacobian-product` bağıntısının önemli bir kısıtına dikkat edin: bu formül *girdiye* göre türevi verir. $\mathbf W_k$ ağırlık matrisleri bunun içinde değişken olarak değil sabit çarpanlar olarak yer alır; dolayısıyla bir ağırlık değiştiğinde çıktının nasıl değişeceğini henüz bize söylemez. Ağırlık gradyanlarını hesaplamak katman başına bir kural daha gerektirir; :numref:`subsec_mdl-layer-vjp` bu kuralı türetir ve aynı ağa uygular.

<!--en:79443745-->
### Çarpma Sırası

<!--en:a3fdaf4e-->
Matris çarpımı birleşme özelliğine sahip olduğundan :eqref:`eq_mdl-jacobian-product` çarpımını istediğimiz sırayla parantezleyebilir ve bire bir aynı matrisi elde edebiliriz. Gelgelelim farklı parantezlemelerin maliyetleri ağın genişliğiyle büyüyen bir çarpan kadar keskin biçimde ayrışır. Eğitimde skaler bir $\ell$ kaybının gradyanını istediğimizden zincir sol uçta bir satır vektörüyle, yani kaybın son katman çıktısı $\mathbf h_K$ vektörüne göre $1\times h$ boyutlu $\mathbf u^\top=\partial\ell/\partial\mathbf h_K$ Jacobi matrisiyle başlar. Soldan çarpmak her ara sonucu satır vektörü olarak tutar; böylece her adım bir matris–vektör çarpımı olur. Sağdan çarpmak ise satır vektörü en sonda devreye girene dek yol boyunca pahalı matris–matris çarpımları oluşturur. Ucuz olan sıra, her adımı bir matris–vektör çarpımı olarak tutan sıradır.

<!--en:4106138b-->
Hızlı bir işlem sayımı aradaki uçurumu somutlaştırır. $h=n=1000$ alarak ve $p\times q$ boyutlu bir matrisi $q\times r$ boyutlu bir matrisle çarpmanın $pqr$ çarpma gerektirdiğini hatırlayarak sırasıyla $1\times h$, $h\times h$, $h\times h$ ve $h\times n$ şekillerindeki $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ çarpımını inceleyelim. Soldan ilerlediğimizde toplam $h^2+h^2+hn=3\times10^6$ çarpma tutan üç matris–vektör çarpımı yaparız. Sağdan ilerlediğimizde ise önce $\mathbf J_2\mathbf J_1$ ve ardından $\mathbf J_3(\mathbf J_2\mathbf J_1)$ matrislerini kurmanın her biri $h^2n=10^9$ çarpma ister; $\mathbf u^\top$ ile yapılan son çarpım da $hn=10^6$ ekleyerek toplamı $2.001\times10^9$ değerine çıkarır. İki milyara karşı üç milyon, yaklaşık $670$, yani $2h/3$ katlık bir fark demektir (:numref:`fig_mdl-cal-jacobian-chain-order`).

<!--en:c504c6ba-->
![$h=n=1000$ için $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ çarpımında iki sıra. Soldan gidildiğinde her ara sonuç $1\times h$ boyutlu bir satır ve her adım bir matris–vektör çarpımıdır: $3\times10^6$ çarpma. Sağdan gidildiğinde ilk iki adım her biri $10^9$ çarpmalık matris–matris çarpımlarıdır. Maliyeti derinlik değil şekiller belirler.](../img/mdl-cal-jacobian-chain-order.svg)

<!--en:c4f1a8a7-->
Bu iki sıra ağ içindeki iki yöne karşılık gelir. Soldan çarpmak, katman başına tek bir matris–vektör çarpımı maliyetiyle çıktının duyarlılığını katmanlar boyunca geriye doğru yayar. Sağdan çarpmak ise zincirin sağ ucunda bir $\mathbf v$ sütun vektörü durduğunda ucuz olan sıradır: tek bir girdi yönünü ileriye taşır ve $\mathbf J\mathbf v$ çarpımını verir. Bu iki sırayı otomatikleştiren algoritmalara ters kip ve ileri kip otomatik türev alma denir (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:38e2c0b9-->
Yukarıdaki sayım eşit genişlikli katmanlar varsaydı. Çarpanlar değişken şekillere sahip olduğunda baştan sona tek yönlü sıraların hiçbiri en uygun olmayabilir. Düz bir zincirde en ucuz parantezleme dinamik programlamayla bulunabilir (:exref:`ex_mdl-matrix-calculus-chain-order` alıştırması); genel bir hesaplama çizgesinde ise bu problem NP-tamdır :cite:`Naumann.2008`.

<!--en:0029658b-->
## Vektörlere ve Matrislere Göre Türevler

<!--en:3de79ba0-->
Bir katmanı eğitmek skaler bir kaybın hem vektörlere hem de matrislere (girdisine, ağırlıklarına ve ek girdisine) göre gradyanını gerektirir. Bu bölümde ihtiyaç duyduğumuz her gradyanı, her sonucu kendiliğinden değişkeninin şeklinde döndüren tek bir yöntemle türeteceğiz.

<!--en:43032a0d-->
### Diferansiyel Yöntemi

<!--en:0fef6d9f-->
Değişkenin küçük bir pertürbasyonu için $d\mathbf x$, bunun sonucunda $f$ içinde oluşan değişimin $d\mathbf x$ cinsinden doğrusal olan kısmı için de $df$ yazalım; bu büyüklük :eqref:`eq_mdl-jacobian-linearization` içindeki $\mathbf J\boldsymbol\delta$ teriminde $\boldsymbol\delta$ yerine $d\mathbf x$ yazılmasından ibarettir. :eqref:`eq_mdl-jacobian-linearization` ve :eqref:`eq_mdl-matrix-gradient` uyarınca bu doğrusal kısım gradyanla alınan bir iç çarpımdır:

<!--en:039cd052-->
bu ifade hem vektör değişkenleri ($\langle\mathbf a,\mathbf b\rangle=\mathbf a^\top\mathbf b$) hem de matris değişkenleri için geçerlidir. :eqref:`eq_mdl-differential-rule` bağıntısını iki biçimde okuyabiliriz. Gradyan biliniyorsa $f$ fonksiyonunun küçük bir oynamaya nasıl tepki verdiğini söyler. $f$ biliniyorsa gradyan için doğrudan bir tarif sunar: olağan türev alma kurallarıyla $df$ diferansiyelini hesaplayın, ifadeyi $\langle\mathbf M,\,d\mathbf x\rangle$ biçimine düzenleyin ve $\nabla f=\mathbf M$ gradyanını okuyun. Bu okuma tek anlamlıdır; çünkü $d\mathbf x$ değişkeninin doğrusal bir fonksiyonu yalnızca tek bir $\mathbf M$ için $\langle\mathbf M,d\mathbf x\rangle$ biçiminde yazılabilir: $d\mathbf x$ yerine yalnızca $(i,j)$ konumunda $1$, diğer her yerde sıfır bulunan matrisi koymak $M_{ij}$ elemanını tek başına ayırır.

<!--en:d7cf8408-->
$df$ diferansiyelini hesaplamak için tanıdık dört kural yeterlidir. Birincisi, diferansiyel doğrusaldır. İkincisi, $d(\mathbf A\mathbf B)=d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$ çarpım kuralına uyar; çünkü $(\mathbf A+d\mathbf A)(\mathbf B+d\mathbf B)$ çarpımını açtığımızda sonuç $\mathbf A\mathbf B+d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$ toplamından yalnızca ikinci mertebeden $d\mathbf A\,d\mathbf B$ terimi kadar ayrılır. Üçüncüsü, devrik alma işlemiyle sıra değiştirir: $d(\mathbf A^\top)=(d\mathbf A)^\top$. Dördüncüsü, eleman eleman uygulanan skaler bir fonksiyon her elemanda skaler zincir kuralına uyar: $\odot$ eleman bazında çarpımı göstermek üzere $d\varphi(\mathbf X)=\varphi'(\mathbf X)\odot d\mathbf X$.

<!--en:4c3fabeb-->
$df$ ifadesini $\langle\mathbf M,d\mathbf x\rangle$ biçimine getirmek için tek bir araca daha ihtiyacımız vardır. *Kaydırma kuralı*, $d\mathbf x$ yanında duran bir çarpanı iç çarpımın karşı tarafına geçirir:

<!--en:61e38222-->
bu özdeşlik izin $\operatorname{tr}(\mathbf X\mathbf Y)=\operatorname{tr}(\mathbf Y\mathbf X)$ çevrimsel özelliğinden doğrudan çıkar: $\operatorname{tr}(\mathbf A^\top\mathbf B\mathbf C)=\operatorname{tr}\bigl((\mathbf B^\top\mathbf A)^\top\mathbf C\bigr)
=\operatorname{tr}(\mathbf C\mathbf A^\top\mathbf B)=\operatorname{tr}\bigl((\mathbf A\mathbf C^\top)^\top\mathbf B\bigr)$. Sözlü olarak, değişkenin solundaki bir çarpan karşı tarafa soldan devriği alınarak, sağındaki bir çarpan ise karşı tarafa sağdan devriği alınarak geçer. Eleman bazında bir çarpan ise her iki taraf da $\sum_{ij}A_{ij}B_{ij}C_{ij}$ toplamına eşit olduğundan olduğu gibi karşıya geçer: $\langle\mathbf A,\mathbf B\odot\mathbf C\rangle=\langle\mathbf A\odot\mathbf B,\mathbf C\rangle$.

<!--en:e93aad74-->
En yalın iki durum birer satır sürer. Doğrusal bir formda $d(\mathbf a^\top\mathbf x)=\mathbf a^\top d\mathbf x=\langle\mathbf a,d\mathbf x\rangle$ olduğundan $\nabla_{\mathbf x}\,\mathbf a^\top\mathbf x=\mathbf a$ bulunur. Karesel bir formda ise çarpım kuralı $\mathbf x$ değişkeninin her iki kopyasına da etki eder:

<!--en:5ebf0cf9-->
İkinci eşitlikte $1\times1$ boyutlu bir matrisin devriğini aldık: $d\mathbf x^\top\mathbf A\mathbf x$ bir skaler olduğundan kendi devriği olan $\mathbf x^\top\mathbf A^\top d\mathbf x$ ifadesine eşittir. Katsayıyı okumak $\nabla_{\mathbf x}\,\mathbf x^\top\mathbf A\mathbf x=(\mathbf A+\mathbf A^\top)\mathbf x$ sonucunu verir; bu da $\mathbf A$ simetrik olduğunda $2\mathbf A\mathbf x$ biçimine sadeleşir.

<!--en:259581d6-->
İndisleri açıkça yazmak ikinci bir yol sunar. Eleman eleman bakıldığında aynı türev $\partial\bigl(\sum_{ij}x_iA_{ij}x_j\bigr)/\partial x_k=\sum_jA_{kj}x_j+\sum_ix_iA_{ik}$ olup $(\mathbf A+\mathbf A^\top)\mathbf x$ vektörünün $k$. elemanını geri verir. İndisli türetimler daha uzundur ama devrikler konusunda hiçbir kuşkuya yer bırakmaz; :numref:`sec_backprop` matris çarpımı kuralını türetirken bu yoldan yararlanır.

<!--en:a9834374-->
Herhangi bir matris özdeşliği üzerinde hızlı bir sağlamlık kontrolü, her matrisi $1\times1$ seçmektir; bu durumda formül tanıdık skaler kurala indirgenmelidir. Karesel form gradyanımız $\frac{d}{dx}(ax^2)=2ax=(a+a)x$ olduğundan bu testi geçer. Bu *$1\times1$ kontrolü* yanlış bir katsayıyı ya da unutulmuş bir terimi güvenilir biçimde yakalar; ancak $1\times1$ matrisler değişmeli olduğu ve kendi devriklerine eşit olduğu için devriklere ve çarpan sırasına karşı kördür. Şekil kuralı çoğu devrik hatasını yakalasa da ne yazık ki çarpan kare olduğunda işe yaramaz; bölümün başında uyardığımız tuzak tam olarak budur. Kare çarpanlarda hatayı yalnızca sayısal bir kontrol yakalayabilir. $\mathbf A=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ ve $\mathbf x=(1,2)$ alalım. Bu durumda $\mathbf x^\top\mathbf A\mathbf x=x_1x_2$ olur ve gerçek gradyanı olan $(x_2,x_1)=(2,1)$ vektörü $(\mathbf A+\mathbf A^\top)\mathbf x$ formülüne eşittir. Skaler $2ax$ kuralının telkin ettiği $2\mathbf A\mathbf x=(4,0)$ saf tahmini ise $1\times1$ kontrolünü geçer, doğru şekle sahiptir ama yine de yanlıştır.

<!--en:67c6a4bd-->
Diferansiyel yöntemi matris değişkenlerini hiçbir ek çaba gerektirmeden ele alır. $\mathbf r=\mathbf W\mathbf x-\mathbf y$ kalıntılı $\ell=\|\mathbf W\mathbf x-\mathbf y\|^2$ en küçük kareler kaybında $\mathbf W$ matrisini değiştirmek $d\mathbf r=d\mathbf W\,\mathbf x$ verir ve kaydırma kuralı $\mathbf x$ vektörünü karşı tarafa geçirir: $d\ell=2\mathbf r^\top d\mathbf r=\langle 2\mathbf r,\ d\mathbf W\,\mathbf x\rangle
=\langle2\mathbf r\mathbf x^\top,\ d\mathbf W\rangle$. Dolayısıyla,

<!--en:714d5ea5-->
bu ifade kalıntı ile girdinin kertesi bir olan dış çarpımıdır ve kendiliğinden $\mathbf W$ şeklindedir. Bunun yerine $\mathbf x$ değiştiğinde $d\mathbf r=\mathbf W\,d\mathbf x$ ve $\nabla_{\mathbf x}\ell=2\mathbf W^\top\mathbf r$ olur. Her iki durumda da gradyan, kalıntının iki katı ile değişkeni çarpan çarpanın devriğinin çarpımına eşittir.

<!--en:8706aec4-->
### Katmanın Geri Geçiş Kuralları

<!--en:fa1d68a4-->
Bir ağın içinde yer alan $\mathbf Y=\mathbf F(\mathbf X)$ katmanı, skaler bir $\ell$ kaybıyla sonlanan uzun bir hesaplamanın tek bir adımıdır. Tam Jacobi matrisini oluşturmak söz konusu bile olamaz: $1000$ örnekli bir mini yığına uygulanan $1000\times1000$ boyutlu bir ağırlık matrisi $10^6$ ağırlıktan $10^6$ çıktı üretir; dolayısıyla çıktıların ağırlıklara göre Jacobi matrisinin $10^{12}$ elemanı olurdu. Neyse ki geri yayılım çok daha azıyla yetinir. Bir katmanın yapması gereken tek şey, kaybın kendi çıktısına göre gradyanını alıp kendi girdilerine ve ağırlıklarına göre gradyanlara dönüştürmektir. :numref:`subsec_mdl-backpropagation` gösterimini izleyerek $\mathbf Y$ eşlenik türevi için $\bar{\mathbf Y}=\nabla_{\mathbf Y}\ell$ yazarız; artık bu nesne $\mathbf Y$ ile aynı şekle sahip olan ve kaybın $\mathbf Y$ içindeki her elemana göre tam türevini tutan bir matristir.

<!--en:04dfef0b-->
**Önerme (bir katmanın geri geçiş kuralı).** *$\mathbf Y=\mathbf F(\mathbf X)$ dönüşümü $\mathbf X$ noktasında türevlenebilir ve $\ell$, $\mathbf Y$ değişkeninin türevlenebilir bir skaler fonksiyonu olsun. Bu durumda $\ell(\mathbf F(\mathbf X))$ bileşiminin $\bar{\mathbf X}$ eşlenik türevi aşağıdaki bağıntıyı sağlayan tek matristir:*

<!--en:601c1b10-->
*burada $d\mathbf Y$, $d\mathbf X$ değişiminin $\mathbf F$ içinde yarattığı birinci mertebeden değişimdir.*

<!--en:4c2f99ea-->
**İspat.** :eqref:`eq_mdl-jacobian-chain` zincir kuralı gereği (matrisleri düzleştirilmiş vektörler olarak gördüğümüzde), bileşimin doğrusal kısmı $\mathbf F$ dönüşümünün doğrusal kısmına uygulanan $\ell$ fonksiyonunun doğrusal kısmıdır: $d\ell=\langle\bar{\mathbf Y},d\mathbf Y\rangle$. $d\mathbf Y$ ifadesi $d\mathbf X$ cinsinden doğrusal olduğundan $d\ell$ de doğrusaldır; bu da tek bir $\mathbf M$ matrisi için $\langle\mathbf M,d\mathbf X\rangle$ biçiminde yazılabileceği anlamına gelir. :eqref:`eq_mdl-differential-rule` uyarınca $\mathbf M=\bar{\mathbf X}$ olur. $\blacksquare$

<!--en:cafb61c0-->
Uygulamada bu önermeyi kullanmak doğrudan kaydırma kuralını uygulamaya indirgenir. $d\mathbf y=\mathbf J\,d\mathbf x$ bağıntılı bir vektör katmanında bu kural $\langle\bar{\mathbf y},\mathbf J\,d\mathbf x\rangle=\langle\mathbf J^\top\bar{\mathbf y},d\mathbf x\rangle$ verir, yani $\bar{\mathbf x}=\mathbf J^\top\bar{\mathbf y}$ olur: bir katmanın geri geçiş kuralı kendi doğrusallaştırmasının devriğinden ibarettir. Doğrusal bir dönüşümün devriğine onun eşleniği (adjoint) de denir; eşlenik türev adlandırması buradan gelir. $\bar{\mathbf x}^\top=\bar{\mathbf y}^\top\mathbf J$ biçiminde yazıldığında bu işlem, :eqref:`eq_mdl-jacobian-product` içindeki soldan sağa sıranın tek bir adımıdır. Bir satır vektörü ile bir Jacobi matrisinin çarpımına *vektör–Jacobi çarpımı* denir. Önermemiz, Jacobi matrisini hiç kurmadan bunu matris değişkenleri için hesaplamamıza olanak tanır.

<!--en:0eaf380a-->
Derin öğrenmede en sık karşılaşılan türev hiç kuşkusuz matris çarpımının türevidir. Bir mini yığını mı yoksa tek bir vektörü mü işlediğimize bağlı olarak ağırlıklar verinin sağında ya da solunda durur; bu yüzden her iki düzeni birlikte türetelim. Her satırında bir örnek bulunan (ana metin boyunca standart uzlaşımımız olan) $\mathbf X\in\mathbb R^{n\times d}$ mini yığını, $\mathbf Y=\mathbf X\mathbf W$ çıktısını üretmek üzere $\mathbf W\in\mathbb R^{d\times q}$ ağırlık matrisiyle çarpılır. Çarpım kuralı $d\mathbf Y=d\mathbf X\,\mathbf W+\mathbf X\,d\mathbf W$ verir ve kaydırma kuralı iç çarpımı her değişken için bir terime ayırır: $\langle\bar{\mathbf Y},d\mathbf X\,\mathbf W\rangle+\langle\bar{\mathbf Y},\mathbf X\,d\mathbf W\rangle
=\langle\bar{\mathbf Y}\mathbf W^\top,d\mathbf X\rangle+\langle\mathbf X^\top\bar{\mathbf Y},d\mathbf W\rangle$. Her iki katsayıyı okuduğumuzda şu kuralları buluruz:

<!--en:7b52796b-->
Sütun vektörü olarak yazılan tek bir örnekte, yani $\mathbf y=\mathbf W\mathbf x$ düzeninde bire bir aynı hesap şunu verir:

<!--en:77b78cc0-->
bu sonuç :eqref:`eq_mdl-lstsq-grad` kalıbıyla örtüşür: ağırlık gradyanı çıktı eşlenik türevi ile girdinin dış çarpımıdır. İki düzen yalnızca birbirinin devriğidir. $\mathbf x_i^\top$ ve $\bar{\mathbf y}_i^\top$ sırasıyla $\mathbf X$ ve $\bar{\mathbf Y}$ matrislerinin satırlarıysa, mini yığın formülü olan $\mathbf X^\top\bar{\mathbf Y}=\sum_i\mathbf x_i\bar{\mathbf y}_i^\top$ örnek başına böyle bir dış çarpımı toplar.

<!--en:7309c379-->
Dolayısıyla doğrusal bir katmanın geri geçişi, her biri ileri çarpımla aynı boyutta olan iki matris çarpımından oluşur: ileri geçiş $ndq$ çarpmaya, geri geçiş ise $2ndq$ çarpmaya mal olur. Şekilleri kontrol etmek her iki devriği de doğrular: $\bar{\mathbf Y}\mathbf W^\top$ tıpkı $\mathbf X$ gibi $n\times d$, $\mathbf X^\top\bar{\mathbf Y}$ ise tıpkı $\mathbf W$ gibi $d\times q$ boyutludur. Daha karmaşık matris işlemlerinin (tersler, determinantlar ve ayrışımlar) geri geçiş kuralları da bire bir aynı yöntemle çıkarılır :cite:`Giles.2008b`.

<!--en:b65c8f43-->
Çok katmanlı bir algılayıcıyı iki katman daha tamamlar. Eleman bazında bir $\mathbf Y=\boldsymbol\varphi(\mathbf X)$ aktivasyonunda $d\mathbf Y=\varphi'(\mathbf X)\odot d\mathbf X$ olduğundan $\varphi'(\mathbf X)$ çarpanını iç çarpımın karşı tarafına geçirmek, daha önceki köşegen Jacobi matrisinin doğrudan maske olarak uygulanmış hali olan $\bar{\mathbf X}=\varphi'(\mathbf X)\odot\bar{\mathbf Y}$ kuralını verir. $\mathbf y=\mathbf z+\mathbf b$ ek girdi toplamasında $d\mathbf y=d\mathbf b$ olduğundan $\bar{\mathbf b}=\bar{\mathbf y}$ bulunur. Bir mini yığında ek girdi, bir başka matris çarpımından ibaret olan $\mathbf Z=\mathbf X\mathbf W+\mathbf 1\mathbf b^\top$ üzerinden satırlara yayılır ve tüm örnekler üzerindeki eşlenik türevleri toplayan $\bar{\mathbf b}=\bar{\mathbf Z}^\top\mathbf 1$ kuralını verir. Bu üç yerel kural, :numref:`sec_backprop` içinde çok katmanlı bir algılayıcının tam geri geçişini kuran yapı taşlarıdır.

<!--en:416a7444-->
Aynı kurallar girişteki ağırlık gradyanı matrisini türetmemizi de sağlar. :numref:`fig_mdl-cal-relu-net-jacobian` ağını $\mathbf x=(1,1)$ noktasında $\bar g=1$ tohumundan başlayarak katman katman geriye doğru çalıştırdığımızda:

<!--en:039dbbd0-->
1. $g=\mathbf w_2^\top\mathbf h$ çıktısı $\bar{\mathbf h}=\mathbf w_2=(2,-1)$ ve $\bar{\mathbf w}_2=\mathbf h=(3,0)$ verir.

<!--en:f0ee916a-->
2. ReLU katmanı $\bar{\mathbf a}=\mathbf m\odot\bar{\mathbf h}=(2,0)$, ek girdi ise $\bar{\mathbf b}=\bar{\mathbf a}=(2,0)$ verir.

<!--en:032d0326-->
3. $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$ afin dönüşümü $\bar{\mathbf W}_1=\bar{\mathbf a}\,\mathbf x^\top=\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$ ve $\bar{\mathbf x}=\mathbf W_1^\top\bar{\mathbf a}=(2,4)$ verir.

<!--en:f6f4346c-->
$\bar{\mathbf x}$ vektörünün daha önce bulduğumuz $(2,4)$ Jacobi satırının devriği olduğuna, $\bar{\mathbf W}_1$ matrisinin de girişte ağırlıkları oynatarak elde ettiğimiz matrisin aynısı olduğuna dikkat edin. Kodda `g` çıktısının $\mathbf W_1$, $\mathbf b$ ve $\mathbf w_2$ değişkenlerine göre türevini almak üç diziyi de doğrular.

<!--en:c07086a7-->
Sıfırların nereye düştüğüne dikkat çekmeye değer. Etkin olmayan gizli birim ardında üç sıfır bırakır: $\bar{\mathbf W}_1$ içinde sıfır bir satır, $\bar{\mathbf b}$ içinde bir sıfır ve ($w_{2,2}$ ağırlığının çarptığı çıktısı $h_2=0$ olduğu için) $\bar{\mathbf w}_2$ içinde bir sıfır. Bu girdi üzerinde atılan bir eğitim adımı söz konusu birimin dört parametresine de hiç dokunmaz.

<!--en:ab481cff-->
Kare bir çarpanda yanlış yere konmuş devrik işaretini yakalayan sayısal testi hâlâ borçluyuz. Başarısız olma ihtimali bulunmayan bir test hiçbir şeyi kanıtlamaz; bu yüzden testimizi hatayı açığa çıkaracak biçimde tasarlıyoruz: aşağıdaki her çarpan rastgele bir kare (dolayısıyla simetrik olmayan) matristir ve her doğru kuralı aynı şekle sahip makul görünümlü yanlış bir tahminin yanında yazdırıyoruz. Hem karesel formu hem de matris çarpımını sınıyoruz. Çarpım için rastgele bir $\bar{\mathbf Y}$ matrisiyle $\langle\bar{\mathbf Y},\mathbf X\mathbf W\rangle$ skalerinin türevini alıyoruz; geri geçiş kuralı önermemiz gereği bunun $\mathbf X$ ve $\mathbf W$ değişkenlerine göre gradyanları tam olarak $\bar{\mathbf X}$ ve $\bar{\mathbf W}$ matrisleridir.

<!--en:74ac018c-->
Türetilen kurallar `True`, yanlış tahminler ise `False` yazdırır. Burada testin tasarımı sonucundan bile daha önemlidir. Dikdörtgen çarpanlarla, sözgelimi $3\times4$ şekilli $\mathbf X$ ve $4\times2$ şekilli $\mathbf W$ ile çarpıma ait iki yanlış tahmin çalışmazdı bile: yanlış konmuş bir devrik daha hiçbir sayı karşılaştırılmadan şekil hatası fırlatırdı ki bu da şekil kuralının görevini yapması demektir. Benzer biçimde simetrik bir $\mathbf A$ matrisiyle $2\mathbf A\mathbf x$ yanlış tahmini gerçek gradyanla eşleşir ve testten sızardı. Tehlikeli durum kare ve simetrik olmayan çarpandır; sayısal bir kontrolün çekmesi gereken örnek de tam olarak budur.

<!--en:d0ceddc4-->
Matris çarpımı kuralı, :exref:`ex_mdl-matrix-calculus-matmul-rules` alıştırmasındaki $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ matris çarpanlarına ayırma kaybı gibi bir çarpımın her iki çarpanının da bilinmeyen olduğu kayıpları da aynı kolaylıkla ele alır. Her durumda geri geçiş kuralı, gelen eşlenik türevi ileri geçişte değişkeni çarpan terimlerin devrikleriyle çarpar. Her kuralın hangi ileri geçiş değerlerine ihtiyaç duyduğuna da dikkat edin: matris çarpımı için $\mathbf X$ ve $\mathbf W$, aktivasyon için $\varphi'(\mathbf X)$ ve ek girdi için hiçbir şey. Bir geri geçiş bu ara değerleri ileri geçişten saklamak zorundadır; :numref:`sec_mdl-matrix-calculus-autodiff` bu bellek maliyetini doğrudan ölçer.

<!--en:5acc5c1a-->
### Softmax ve Çapraz Entropi

<!--en:d092ce06-->
Bir sınıflandırıcının en sık hesapladığı türev, çapraz entropi kaybıyla bileştirilmiş softmax fonksiyonunun türevidir. Softmax, *logitler* olarak adlandırılan bir $\mathbf z$ puan vektörünü bir olasılık vektörüne dönüştürür: $S=\sum_k e^{z_k}$ denildiğinde $p_i=e^{z_i}/S$ olur. :numref:`sec_mdl-multivariable_calculus` içinde iki logit için log-sum-exp Hesse matrisini veren bölüm kuralı, istenen sayıda sınıf için softmax Jacobi matrisini verir. $i=j$ ise $\delta_{ij}=1$, aksi halde $0$ yazarsak,

<!--en:3d2707f7-->
Sözlü olarak, $i$. logiti artırmak $p_i$ olasılığını $p_i(1-p_i)$ hızıyla yükseltir ve diğer her $p_j$ olasılığını $p_ip_j$ hızıyla düşürür. Hızlı bir kontrol olarak olasılıkların toplamı bir olduğundan $\mathbf J\mathbf 1=\mathbf p-\mathbf p(\mathbf p^\top\mathbf 1)=\mathbf 0$ çıkar. Bu zaten zorunludur; çünkü her logite aynı sabiti eklemek $\mathbf p$ vektörünü değiştirmez ve sonuç olarak softmax Jacobi matrisi her zaman tekildir.

<!--en:9bcc8f9a-->
$\mathbf J_{\operatorname{softmax}}$ matrisinin aynı zamanda simetrik olduğuna dikkat edin; keyfi bir Jacobi matrisinin bu özelliğe sahip olması gerekmez. Bunun nedeni söz konusu matrisin gerçekte bir Hesse matrisi olmasıdır: $\partial\operatorname{LSE}/\partial z_i=e^{z_i}/S=p_i$ olduğundan softmax, bölümümüzün ortak örneği olan $\operatorname{LSE}(\mathbf z)=\log\sum_k e^{z_k}$ log-sum-exp fonksiyonunun gradyanıdır ve bir gradyanın Jacobi matrisi onun Hesse matrisidir. :eqref:`eq_mdl-softmax-jacobian` formülünün iki logitli ifadeye kattığı yenilik matrisin temiz bir istatistiksel okumasıdır. Bu matris, $\mathbf p$ olasılıklarıyla çekilen bir one-hot vektörün kovaryans matrisidir; dolayısıyla her $\mathbf z$ ve her $\mathbf v$ vektörü için $\mathbf v^\top\mathbf J\mathbf v=\sum_ip_iv_i^2-\bigl(\sum_ip_iv_i\bigr)^2$ karesel formu, $\mathbf p$ dağılımı altında $\mathbf v$ elemanlarının varyansıdır. Varyans hiçbir zaman negatif olamayacağından bu Hesse matrisi her yerde pozitif yarı tanımlıdır ve log-sum-exp fonksiyonunun dışbükey olduğunu ispatlar. Sabit bir $\mathbf v$ vektörünün varyansı sıfırdır; bu da $\mathbf 1$ sıfır uzayı vektörünü bir kez daha verir.

<!--en:a37d3975-->
Şimdi softmax fonksiyonunu bir $\mathbf y$ hedef dağılımına karşı $\ell=-\sum_i y_i\log p_i$ çapraz entropi kaybıyla bileştirelim. Zincir kuralı $\partial\ell/\partial\mathbf p=(-y_i/p_i)_i$ satırını :eqref:`eq_mdl-softmax-jacobian` ile çarpar ve cebirsel ifade çarpıcı biçimde sadeleşir:

<!--en:d8179c49-->
Logitlere göre gradyan, :numref:`subsec_softmax_and_derivatives` içinde $\hat{\mathbf y}-\mathbf y$ olarak yazılan "tahmin edilen olasılık eksi hedef" farkından ibarettir. Son adım yalnızca $\sum_iy_i=1$ özelliğini kullandığından bu sonuç yalnızca one-hot etiketler için değil, herhangi bir $\mathbf y$ olasılık vektörü için geçerlidir; böylece etiket yumuşatma ve damıtma hedefleri de bire bir aynı formüle uyar. Toplamı bire eşit olmayan bir hedefte ise gradyan $(\sum_iy_i)\,\mathbf p-\mathbf y$ biçimini alır. Örneğin $\mathbf z=(1,-0.5,2)$ noktasında $\mathbf p=(0.254,\ 0.057,\ 0.690)$ olur; hedef ikinci sınıf olduğunda gradyan $(0.254,\ -0.943,\ 0.690)$ çıkar.

<!--en:14f97036-->
Uygulamada kütüphaneler sayısal kararlılık amacıyla softmax ile çapraz entropiyi tek bir temel işlemde kaynaştırır (:numref:`subsec_softmax-implementation-revisited`, :numref:`subsec_mdl-stable-softmax`). Aşağıda otomatik türev almayla $\mathbf z$ noktasındaki softmax Jacobi matrisini hesaplıyor ve varyans argümanımızın biri sıfır olmak üzere negatif olmayacağını öngördüğü özdeğerlerini yazdırıyoruz. Ardından hem yukarıdaki one-hot hedef hem de elemanları toplamı bir olmayan $\mathbf y=(1,1,0)$ iki-sıcak (two-hot) hedef için kaynaştırılmış kaybın türevini alıyoruz.

<!--en:45ba0539-->
Özdeğerler $0$, $0.079$ ve $0.378$ çıkar: $\mathbf 1$ yönüne karşılık gelen bir sıfır ve iki pozitif değer. One-hot hedefte kaynaştırılmış kaybın gradyanı elle yaptığımız hesapla eşleşerek $\mathbf p-\mathbf y=(0.2537,-0.9434,0.6897)$ verir. İki-sıcak hedefte ise yanında yazdırılan $\mathbf p-\mathbf y$ yerine $2\mathbf p-\mathbf y$ olan $(-0.4926,-0.8868,1.3793)$ değerini döndürür. "Tahmin eksi hedef" kuralı tek başına kayıp fonksiyonunun değil, toplamı bire eşit olan hedeflerin bir özelliğidir.

<!--en:2673f521-->
Burada üç katmanlı basit bir zincir için $\mathbf J_K\cdots\mathbf J_1$ çarpımını elle yaptık. Uygulamada bir program dallanan ve birleşen keyfi hesaplama çizgilerini işlemeli, her geri geçiş kuralının ihtiyaç duyduğu ileri değerleri saklamalı ve ağın kaç parametresi olursa olsun ağı bir kez çalıştırmanın küçük bir sabit katını aşmayan bir maliyetle tüm gradyanları hesaplamalıdır. İşte bu program, :numref:`sec_mdl-matrix-calculus-autodiff` konusu olan otomatik türev almadır.

<!--en:30ac03ff-->
## Özet

<!--en:e9db935f-->
Bir $\mathbf f:\mathbb R^n\to\mathbb R^m$ dönüşümünün Jacobi matrisi, elemanları $[\mathbf J_{\mathbf f}]_{ij}=\partial f_i/\partial x_j$ olan ve en iyi doğrusal yaklaşıklamasını veren $m\times n$ boyutlu matristir; hem gradyan (sütun olarak yazılan tek bir satır) hem de Hesse matrisi (gradyanın Jacobi matrisi) bunun özel durumlarıdır. Bir ağın girdisine göre türevi katman Jacobi matrislerinin $\mathbf J_K\cdots\mathbf J_1$ çarpımıdır ve maliyeti çarpma sırası belirler: $1000$ genişlikli üç katmanda üç milyon çarpma karşısında iki milyar çarpma farkı ortaya çıkar. $df=\langle\nabla f,d\mathbf x\rangle$ diferansiyel kuralı, $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ ve $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$ matris çarpımı geri geçiş kuralları ile çapraz entropili softmax gradyanının $\mathbf p-\mathbf y$ biçimine sadeleşmesi de dahil olmak üzere bir katmanın ihtiyaç duyduğu her gradyanı otomatik olarak kendi değişkeninin şeklinde türetir. Şekil kuralı ve $1\times1$ kontrolü elle yapılan türetimlerdeki çoğu hatayı yakalarken, kare bir çarpanda yanlış konmuş bir devrik her ikisinden de kaçar ve simetrik olmayan bir matris üzerinde sayısal test gerektirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:ccf39f10-->
1. **Bir ReLU ağının Jacobi matrisi.** $\mathbf W_1\in\mathbb R^{h\times n}$, $\mathbf b\in\mathbb R^h$, $\mathbf W_2\in\mathbb R^{m\times h}$ ve eleman bazında ReLU aktivasyonu $\boldsymbol\varphi$ olmak üzere $\mathbf g(\mathbf x)=\mathbf W_2\,\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ tanımlansın. $\mathbf W_1\mathbf x+\mathbf b$ ön aktivasyonunun hiçbir elemanının sıfır olmadığını varsayın. :eqref:`eq_mdl-jacobian-chain` gereği $\mathbf J_{\mathbf g}(\mathbf x)=\mathbf W_2\mathbf M(\mathbf x)\mathbf W_1$ olur; burada köşegen $\mathbf M(\mathbf x)$ matrisi her etkin gizli birim için $1$, etkin olmayan her birim için $0$ elemanını taşır.
    1. Yeterince küçük her $\boldsymbol\delta$ için $\mathbf g(\mathbf x+\boldsymbol\delta)=\mathbf g(\mathbf x)+\mathbf J_{\mathbf g}(\mathbf x)\,\boldsymbol\delta$ eşitliğinin tam olarak sağlandığını, yani :eqref:`eq_mdl-jacobian-linearization` içindeki kalan terimin özdeş olarak sıfırlandığını gösterin. Bu bölümdeki 2-2-1 ağında $\mathbf x=(1,1)$ noktasında, $\|\boldsymbol\delta\|_\infty<r$ koşulunu sağlayan tüm $\boldsymbol\delta$ adımları için bu eşitliğin korunduğu en büyük $r$ değerini bulun. $n=m=2$ için $\mathbf g$ altında küçük bir çemberin görüntüsü :numref:`fig_mdl-cal-jacobian-ellipse` içindekinden nasıl ayrılır?
    1. $\mathbf x$ noktasında $k$ gizli birim etkin olsun. $\operatorname{rank}\mathbf J_{\mathbf g}(\mathbf x)\le k$ olduğunu gösterin. $n=m=2$ ve $k=1$ durumunda $\mathbf x$ etrafındaki küçük bir çemberin görüntüsü nedir?
    1. Bazı ön aktivasyonların sıfır olduğu girdiler kümesini betimleyin. $\mathbf x$ bu kümeyi geçtiğinde $\mathbf J_{\mathbf g}$ matrisine ne olur?
   :exlabel:`ex_mdl-matrix-calculus-relu-jacobian`

<!--en:2d87440b-->
1. [code] **En ucuz zincir sırası.** ● :eqref:`eq_mdl-jacobian-product` uyarınca $K$ dönüşümden oluşan bir zincirin Jacobi matrisi $\mathbf J_k\in\mathbb R^{d_k\times d_{k-1}}$ olmak üzere $\mathbf J_K\cdots\mathbf J_1$ çarpımıdır. $p\times q$ boyutlu bir matrisi $q\times r$ boyutlu bir matrisle çarpmak $pqr$ çarpma gerektirir.
    1. Sağdan çarpan ileri sıranın ve soldan çarpan ters sıranın maliyetlerini $d_0,\ldots,d_K$ fonksiyonları olarak yazın. Katmanları geniş ile dar arasında gidip gelen $(d_0,\ldots,d_4)=(1000,10,1000,10,1000)$ dönüşümü için her ikisini de hesaplayın ve bölümün $(1\times h)(h\times h)(h\times h)(h\times n)$ sayımıyla karşılaştırın.
    1. En ucuz parantezlemeyi bulan $\mathbf J_j\cdots\mathbf J_i$ alt zincirleri üzerinde bir dinamik programlama algoritması yazın ve (a) şıkkındaki boyutlar üzerinde çalıştırın. Algoritma hangi sırayı seçer ve bu sıra (a) şıkkındaki iki sıradan daha iyi olanına kıyasla ne kadar daha ucuzdur?
    1. Skaler çıktı ($d_K=1$) durumunda, $K$ değeri $2$ ile $6$ arasında ve $d_0,\ldots,d_{K-1}$ boyutlarının her biri $\{1,\ldots,10\}$ kümesinden tekdüze çekilecek biçimde birkaç bin rastgele boyut vektörü üzerinde en uygun sırayı ters sırayla karşılaştırın. Başka bir sıranın daha ucuz çıktığı boyut vektörlerini karakterize edin.
   :exlabel:`ex_mdl-matrix-calculus-chain-order`

<!--en:9ab95190-->
3. [code] **Bir matris çarpımının geri geçiş kuralları.**
    1. $\mathbf Y=\mathbf X\mathbf W$ için :eqref:`eq_mdl-matmul-vjp` kurallarını önce diferansiyel yöntemiyle, ardından devrikleri doğrulamak üzere bir kez de indislerle türetin.
    1. $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ ve rastgele bir $\bar{\mathbf Y}$ eşlenik türevi üzerinde `backward(head_grad)` vektör–Jacobi çarpımıyla her iki kuralı doğrulayın. İleri çarpımın ve iki geri geçiş çarpımının çarpma sayılarını sayın.
    1. $\mathbf R=\mathbf X-\mathbf U\mathbf V$ olmak üzere $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ çarpanlarına ayırma kaybı için $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ ve $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$ ifadelerini sayısal olarak doğrulayın. Ardından çarpanlardan biri sabitken diğerinin gradyanını sıfıra eşitleyen dönüşümlü en küçük kareler adımını yazın ve her adımın tek bir doğrusal sistem çözümü olduğunu gösterin.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:099dd688-->
3. [code] **Bir matris çarpımının geri geçiş kuralları.**
    1. $\mathbf Y=\mathbf X\mathbf W$ için :eqref:`eq_mdl-matmul-vjp` kurallarını önce diferansiyel yöntemiyle, ardından devrikleri doğrulamak üzere bir kez de indislerle türetin.
    1. $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ ve rastgele bir $\bar{\mathbf Y}$ eşlenik türevi üzerinde `torch.func.vjp` vektör–Jacobi çarpımıyla her iki kuralı doğrulayın. İleri çarpımın ve iki geri geçiş çarpımının çarpma sayılarını sayın.
    1. $\mathbf R=\mathbf X-\mathbf U\mathbf V$ olmak üzere $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ çarpanlarına ayırma kaybı için $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ ve $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$ ifadelerini sayısal olarak doğrulayın. Ardından çarpanlardan biri sabitken diğerinin gradyanını sıfıra eşitleyen dönüşümlü en küçük kareler adımını yazın ve her adımın tek bir doğrusal sistem çözümü olduğunu gösterin.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:c364a51f-->
3. [code] **Bir matris çarpımının geri geçiş kuralları.**
    1. $\mathbf Y=\mathbf X\mathbf W$ için :eqref:`eq_mdl-matmul-vjp` kurallarını önce diferansiyel yöntemiyle, ardından devrikleri doğrulamak üzere bir kez de indislerle türetin.
    1. $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ ve rastgele bir $\bar{\mathbf Y}$ eşlenik türevi üzerinde `tape.gradient(..., output_gradients=...)` vektör–Jacobi çarpımıyla her iki kuralı doğrulayın. İleri çarpımın ve iki geri geçiş çarpımının çarpma sayılarını sayın.
    1. $\mathbf R=\mathbf X-\mathbf U\mathbf V$ olmak üzere $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ çarpanlarına ayırma kaybı için $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ ve $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$ ifadelerini sayısal olarak doğrulayın. Ardından çarpanlardan biri sabitken diğerinin gradyanını sıfıra eşitleyen dönüşümlü en küçük kareler adımını yazın ve her adımın tek bir doğrusal sistem çözümü olduğunu gösterin.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:c0ec462d-->
3. [code] **Bir matris çarpımının geri geçiş kuralları.**
    1. $\mathbf Y=\mathbf X\mathbf W$ için :eqref:`eq_mdl-matmul-vjp` kurallarını önce diferansiyel yöntemiyle, ardından devrikleri doğrulamak üzere bir kez de indislerle türetin.
    1. $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ ve rastgele bir $\bar{\mathbf Y}$ eşlenik türevi üzerinde `jax.vjp` vektör–Jacobi çarpımıyla her iki kuralı doğrulayın. İleri çarpımın ve iki geri geçiş çarpımının çarpma sayılarını sayın.
    1. $\mathbf R=\mathbf X-\mathbf U\mathbf V$ olmak üzere $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ çarpanlarına ayırma kaybı için $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ ve $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$ ifadelerini sayısal olarak doğrulayın. Ardından çarpanlardan biri sabitken diğerinin gradyanını sıfıra eşitleyen dönüşümlü en küçük kareler adımını yazın ve her adımın tek bir doğrusal sistem çözümü olduğunu gösterin.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:871cc9b3-->
4. **Softmax vektör–Jacobi çarpımı.** Bir geri geçiş hiçbir zaman :eqref:`eq_mdl-softmax-jacobian` softmax Jacobi matrisini açıkça kurmaz. Olasılıkların $\mathbf u=\bar{\mathbf p}$ eşlenik türevini doğrudan logitlerin $\bar{\mathbf z}=\mathbf J_{\operatorname{softmax}}^\top\mathbf u$ eşlenik türevine eşler.
    1. $\odot$ eleman bazında çarpım olmak üzere $\mathbf J_{\operatorname{softmax}}^\top\mathbf u=\mathbf p\odot\bigl(\mathbf u-(\mathbf p^\top\mathbf u)\,\mathbf 1\bigr)$ olduğunu gösterin. $n$ sınıf için bu formülün işlem sayısını ve $\mathbf J_{\operatorname{softmax}}$ matrisini kurup $\mathbf u$ ile çarpmanın işlem sayısını bulun.
    1. Özdikkat, $n\times n$ boyutlu bir $\mathbf S$ puan matrisinin her satırına softmax uygular ve $\mathbf P$ ağırlıklarını üretir. $\mathbf P$ çıktısının $\mathbf S$ girdisine göre Jacobi matrisinin kaç elemanı vardır ve bunların en fazla kaçı sıfırdan farklı olabilir? float32 biçiminde $n=4096$ belirteç için tam Jacobi matrisinin, sıfırdan farklı elemanlarının ve satır satır uygulanan (a) şıkkındaki formülün döndürdüğü $\mathbf S$ eşlenik türevinin bellek gereksinimini karşılaştırın.

<!--en:cefb1804-->
1. [code] **LayerNorm Jacobi matrisi.** Katman normalleştirme :cite:`Ba.Kiros.Hinton.2016`, $\mu=\frac1n\sum_ix_i$ ve $\sigma^2=\frac1n\sum_i(x_i-\mu)^2>0$ olmak üzere (öğrenilen ölçek ve $\epsilon$ olmadan) $\mathbf x\in\mathbb R^n$ vektörünü $\hat{\mathbf x}=(\mathbf x-\mu\mathbf 1)/\sigma$ vektörüne eşler.
    1. Diferansiyel yöntemiyle $\mathbf J=\frac1\sigma\bigl(\mathbf I-\frac1n\mathbf 1\mathbf 1^\top-\frac1n\hat{\mathbf x}\hat{\mathbf x}^\top\bigr)$ olduğunu gösterin. *İpucu:* $d\mu=\frac1n\mathbf 1^\top d\mathbf x$ ve $d\sigma=\frac1n\hat{\mathbf x}^\top d\mathbf x$.
    1. $\mathbf 1$ ile $\hat{\mathbf x}$ vektörlerinin birbirine dik olduğunu ve $\|\hat{\mathbf x}\|^2=n$ sağlandığını gösterin. Buradan $\sigma\mathbf J$ matrisinin $\operatorname{span}\{\mathbf 1,\hat{\mathbf x}\}$ tümleyenine dik izdüşüm olduğu ve $n\ge2$ için $\operatorname{rank}\mathbf J=n-2$ bulunduğu sonucuna varın. Girdideki hangi iki değişimi LayerNorm göremez ve neden?
    1. Rastgele bir $\mathbf x\in\mathbb R^5$ için otomatik türev almayla hesaplanan Jacobi matrisine karşı (a) şıkkını ve iki sıfır uzayı vektörünü doğrulayın; ayrıca $\mathbf J$ matrisinin özdeğerlerini yazdırın.

<!--en:d89dd310-->
1. **Log-determinant gradyanı.** ● Bir normalleştirici akış :cite:`rezende2015variational`, rastgele bir $\mathbf X$ vektörünü tersinir katmanlardan geçirir. Tek bir $\mathbf Y=\mathbf g(\mathbf X)$ katmanında yoğunluklar için değişken değiştirme formülü gereği $\mathbf g(\mathbf x)$ noktasında $\mathbf Y$ log-yoğunluğu $\log p_{\mathbf X}(\mathbf x)-\log|\det\mathbf J_{\mathbf g}(\mathbf x)|$ değerindedir. Doğrusal bir $\mathbf x\mapsto\mathbf A\mathbf x$ katmanında düzeltme terimi $-\log|\det\mathbf A|$ olduğundan, en çok olabilirlik eğitimi $\log|\det\mathbf A|$ ifadesinin $\mathbf A$ matrisine göre türevini alır.
    1. $\det(\mathbf I+t\mathbf M)$ determinantını $t$ cinsinden birinci mertebeye kadar açın ve tersinir $\mathbf A$ için $\det(\mathbf A+d\mathbf A)=\det\mathbf A\,\det(\mathbf I+\mathbf A^{-1}d\mathbf A)$ bağıntısını kullanarak $d\det\mathbf A=\det\mathbf A\,\operatorname{tr}(\mathbf A^{-1}d\mathbf A)$ Jacobi formülünü türetin. :eqref:`eq_mdl-differential-rule` yardımıyla $\nabla_{\mathbf A}\log|\det\mathbf A|=\mathbf A^{-\top}$ sonucuna varın. $\det\mathbf A$ işaretinin neden bir önemi yoktur?
    1. Rastgele tersinir bir $3\times3$ matris üzerinde `np.linalg.slogdet` merkezi farklarıyla bu özdeşliği doğrulayın.
    1. $\mathbf A$ tekil bir matrise yaklaşırken gradyanın normu nasıl davranır? Bu durum ağırlık matrisi tekilliğe yakın olan bir akış katmanı için ne anlama gelir?

<!--en:7e8e86cf-->
1. **Spektral normun gradyanı.** ● Spektral normalleştirme :cite:`Miyato.Kataoka.Koyama.ea.2018`, bir ağın her $\mathbf W$ ağırlık matrisini kendi en büyük tekil değeri olan $\sigma_1(\mathbf W)$ değerine böler; dolayısıyla eğitim sırasında $\sigma_1$ türevi alınır.
    1. $\mathbf S$, basit bir $\lambda$ özdeğerine ve $\mathbf q$ birim özvektörüne sahip gerçel simetrik bir matris olsun; simetrik bir $\mathbf E$ matrisiyle $\mathbf S+t\mathbf E$ biçiminde oynatılsın. $(\mathbf S+t\mathbf E)\mathbf q=\lambda\mathbf q$ ve $\mathbf q^\top\mathbf q=1$ koşullarıyla tanımlanan $\lambda(t)$ ve $\mathbf q(t)$ büyüklüklerinin $t=0$ yakınında türevlenebilir olduğunu verili kabul edin ($\lambda$ basit özdeğer olduğundan örtük fonksiyon teoremi bunu garanti eder). Her iki denklemin $t=0$ noktasında türevini alarak $\lambda'(0)=\mathbf q^\top\mathbf E\,\mathbf q$ Hellmann–Feynman teoremini gösterin ve $\operatorname{tr}(\mathbf A^\top\mathbf B)$ iç çarpımı altında $\nabla_{\mathbf S}\lambda$ gradyanını yazın.
    1. $\sigma_1>0$ basit tekil değer iken, en büyük sol ve sağ tekil vektörler $\mathbf u_1$ ve $\mathbf v_1$ olmak üzere $\nabla_{\mathbf W}\sigma_1=\mathbf u_1\mathbf v_1^\top$ olduğunu göstermek için (a) şıkkını $\sigma_1(\mathbf W)^2=\lambda_{\max}(\mathbf W^\top\mathbf W)$ ifadesine uygulayın. $\sigma_1>0$ koşulu neden gereklidir? $\mathbf w=\mathbf 0$ yakınında $\mathbf W=\mathbf w\in\mathbb R^{n\times1}$ durumunu inceleyin. Formülü NumPy içinde rastgele bir $5\times3$ matris üzerinde merkezi farklarla doğrulayın.
    1. Her iki işarette küçük $t$ değerleri için $\sigma_1(\mathbf I+t\operatorname{diag}(1,-1))$ değerini hesaplayın. $\sigma_1$, $2\times2$ birim matriste türevlenebilir midir ve orada (a) şıkkının hangi varsayımı bozulur?

    *Alan Edelman ve Steven G. Johnson tarafından hazırlanan [Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf) kaynağından uyarlanmıştır, MIT 18.S096, IAP 2023, Problem 3.*

<!--en:37006531-->
[Tartışmalar](https://d2l.discourse.group/t/36857)

<!--en:e1f80a3e-->
Matris Kalkülüsü<br>**Jacobi matrisi · zincir kuralı ve çarpma sırası · diferansiyel yöntemi · katman geri geçiş kuralları (VJP) · softmax ve çapraz entropi**

<!--en:d0f87d05-->
::: {.slide title="Skaler Düğümlerden Vektör ve Matris Katmanlarına"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:96efe379-->
- **$\mathbf{x} = (1, 1)^\top$ noktasında 2-2-1 ReLU ağı:** $g(\mathbf{x}) = \mathbf{w}_2^\top\boldsymbol{\varphi}(\mathbf{W}_1\mathbf{x} + \mathbf{b})$ ifadesi $\mathbf{a} = (3, -2)^\top$, $\mathbf{h} = (3, 0)^\top$ ve $g = 6$ verir.

<!--en:64181478-->
- **Üç ayrı türev şekli:** Girdi Jacobi matrisi $\partial g/\partial\mathbf{x} \in \mathbb{R}^{1 \times 2}$, ağırlık gradyanı $\nabla_{\mathbf{W}_1}g \in \mathbb{R}^{2 \times 2}$ ve gizli katman Jacobi matrisi $\partial\mathbf{h}/\partial\mathbf{x} \in \mathbb{R}^{2 \times 2}$.

<!--en:48cd7aad-->
- **Devrik hatası tehlikesi:** Kare bir ağırlık matrisinde unutulan devrik işareti hiçbir şekil hatası üretmez; diferansiyel yöntemi bunu önler.

<!--en:13c16d9b-->
::: {.slide title="Jacobi Matrisi: Vektör Fonksiyonları İçin En İyi Doğrusal Dönüşüm"}

<!--en:d4577a42-->
[Tanım ve Elemanlar]{.kicker}

<!--en:ad547e4e-->
- **Birinci mertebeden vektör doğrusallaştırması:** $[\mathbf{J}_{\mathbf{f}}(\mathbf{x})]_{ij} = \frac{\partial f_i}{\partial x_j}(\mathbf{x}) \in \mathbb{R}^{m \times n}$ olmak üzere $\mathbf{f}(\mathbf{x} + \boldsymbol{\delta}) = \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}(\mathbf{x})\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$.

<!--en:132eb3c0-->
- **Satır ve sütun bakışları:** $i$. satır $\nabla f_i(\mathbf{x})^\top$; $j$. sütun ise $\partial\mathbf{f}/\partial x_j$ vektörüdür.

<!--en:d8265172-->
- **$(0.5, 0.5)^\top$ noktasında $(x+\sin y, y+x^2/2)^\top$ eğrisel dönüşümü:** $\mathbf{J}_{\mathbf{f}} = \left(\begin{smallmatrix}1 & \cos 0.5 \\ 0.5 & 1\end{smallmatrix}\right)$.

<!--en:4642dbb5-->
::: {.slide title="Jacobi Matrisinin Geometrisi: Çemberler Elipslere Eşlenir"}

<!--en:7dff711d-->
[Tekil Değer Bozulması]{.kicker}

<!--en:1b9d1321-->
- **Yerel afin bozulma:** $\mathbf{x}_0 = (0.5, 0.5)^\top$ yakınında $\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta})$, doğrusal $\mathbf{f}(\mathbf{x}_0) + \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}$ dönüşümü gibi davranır.

<!--en:d5894f06-->
- **Yarı eksenleri tekil değerler yönetir:** Her matris $r$ yarıçaplı bir çemberi yarı eksenleri $r\sigma_1$ ve $r\sigma_2$ olan bir elipse eşler; burada $\sigma_1 \approx 1.706$ ve $\sigma_2 \approx 0.329$, $\mathbf{J}(\mathbf{x}_0)$ matrisinin tekil değerleridir.

<!--en:fb9bbdf0-->
- **Farkın karesel yakınsaması:** $r = 0.35$ yarıçapında gerçek görüntü (mavi çizgi) Jacobi elipsinden (turuncu kesikli çizgi) en fazla $0.061$ sapar; yarıçapı $r = 0.175$ değerine yarılamak farkı dörtte birine, yani $0.015$ düzeyine indirir.

<!--en:03a44dab-->
::: {.slide title="Jacobi Kalan Teriminin Karesel Azalışının Doğrulanması"}

<!--en:7484a6ca-->
[Deneysel Kontrol]{.kicker}

<!--en:3f8fcdd9-->
$\boldsymbol{\delta}$ adımını her seferinde on kat küçültmek, $\|\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta}) - \mathbf{f}(\mathbf{x}_0) - \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}\| / \|\boldsymbol{\delta}\|$ bağıl doğrusal yaklaşıklama hatasının $\|\boldsymbol{\delta}\|$ ile doğrusal olarak sıfırlandığını doğrular:

<!--en:5c404f30-->
**Jacobi matrisi için yeter koşul:** Tıpkı §{sec_mdl-multivariable_calculus} içinde olduğu gibi kısmi türevlerin varlığı tek başına yeterli değildir ($\mathbf{0}$ noktasında $2xy/(x^2+y^2)$ fonksiyonunun Jacobi matrisi yoktur); tüm $\partial f_i / \partial x_j$ kısmi türevleri $\mathbf{x}$ yakınında **sürekliyse** $\mathbf{f}$ dönüşümü $\mathbf{x}$ noktasında türevlenebilirdir ve düzgün ($C^2$) dönüşümler $O(\|\boldsymbol{\delta}\|^2)$ hataya sahiptir.

<!--en:7ef510b6-->
::: {.slide title="Pay ve Payda Düzeni ile Şekil Kuralları"}

<!--en:f2a77ed4-->
[Şekil Uzlaşımları]{.kicker}

<!--en:3ec2624f-->
- **Jacobi matrisi $\mathbf{J}_{\mathbf{f}} \in \mathbb{R}^{m \times n}$ (pay düzeni):** Devrik almaya gerek kalmadan $\mathbf{J}_{\mathbf{g}}\mathbf{J}_{\mathbf{f}}$ üzerinden doğrudan bileşir.

<!--en:c94acb1a-->
- **Gradyan $\nabla_{\mathbf{X}} f$ (altın şekil değişmezi):** $df = \langle \nabla_{\mathbf{X}} f, d\mathbf{X}\rangle$ üzerinden her zaman $\mathbf{X}$ değişkeninin tam şekliyle ($\mathbb{R}^{n \times 1}$ sütunu veya $\mathbb{R}^{p \times q}$ matrisi) eşleşir.

<!--en:0f5e69ed-->
- **Hesse matrisi $\mathbf{H}_f = \mathbf{J}_{\nabla f} \in \mathbb{R}^{n \times n}$:** Gradyan dönüşümünün Jacobi matrisidir.

<!--en:9297b85f-->
::: {.slide title="Jacobi Matrisleri İçin Zincir Kuralı: Matris Çarpımı"}

<!--en:4bd86744-->
[Dönüşümlerin Bileşimi]{.kicker}

<!--en:992e4c41-->
- **Matris zincir kuralı:** $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^p$ ve $\mathbf{g} : \mathbb{R}^p \to \mathbb{R}^m$ türevlenebilirse $\mathbf{J}_{\mathbf{g} \circ \mathbf{f}}(\mathbf{x}) = \mathbf{J}_{\mathbf{g}}(\mathbf{f}(\mathbf{x}))\,\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ olur.

<!--en:7f494752-->
- **Üç satırlık ispat:** $\boldsymbol{\eta} = \mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|) \implies \mathbf{g}(\mathbf{y}+\boldsymbol{\eta}) = \mathbf{g}(\mathbf{y}) + \mathbf{B}\mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$.

<!--en:b168b3d1-->
- **Yol toplamı bağlantısı:** $[\mathbf{B}\mathbf{A}]_{ik} = \sum_{j=1}^p \frac{\partial g_i}{\partial y_j}\frac{\partial f_j}{\partial x_k}$.

<!--en:12f6e8d1-->
::: {.slide title="Çok Katmanlı Algılayıcının Jacobi Matrisi"}

<!--en:1ab75ad2-->
[Katman Çarpanları]{.kicker}

<!--en:f631a960-->
- **2-2-1 $\mathrm{ReLU}$ ağımızda bileştirilen üç katman:**
  1. Afin katman $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$, $\mathbf{J}_1 = \mathbf{W}_1$ Jacobi matrisine sahiptir.
  2. Eleman bazında $\mathrm{ReLU}$ katmanı $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$ koordinatları birbirinden ayırdığından Jacobi matrisi köşegendir: $m_i = \mathbf{1}(a_i > 0)$ gösterge maskesiyle $\mathbf{J}_2 = \operatorname{diag}(\mathbf{m})$.
  3. Çıktı katmanı $g = \mathbf{w}_2^\top \mathbf{h}$, $1 \times 2$ boyutlu $\mathbf{J}_3 = \mathbf{w}_2^\top$ satır Jacobi matrisine sahiptir.

<!--en:25c61bfd-->
- **$\mathbf{x} = (1, 1)^\top$ noktasında ($\mathbf{a} = (3, -2)^\top$, $\mathbf{m} = (1, 0)^\top$):** Çarpım $(2, 4)$ sonucunu verir:
  $$\mathbf{J}_g(\mathbf{x}) = \mathbf{w}_2^\top \operatorname{diag}(\mathbf{m})\,\mathbf{W}_1$$

<!--en:0fbfc3f8-->
::: {.slide title="Kodda 2-2-1 Ağı Jacobi Matrisinin Doğrulanması"}

<!--en:0b41a912-->
[Otomatik Türev Doğrulaması]{.kicker}

<!--en:05c5b73e-->
$K$ katmanlı bir $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$ ağı için zincir kuralını ardışık uygulamak, $\mathbf{W}_k$ ağırlık matrislerini $O(n)$ maliyetli $\operatorname{diag}(\boldsymbol{\varphi}_k')$ köşegen aktivasyon maskeleriyle aralayan $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$ çarpımını verir:

<!--en:f64209b0-->
::: {.slide title="Derin Jacobi Çarpımları: Kaybolan ve Patlayan Normlar"}

<!--en:5695923a-->
[Spektral Ölçeklenme]{.kicker}

<!--en:f992edef-->
- **Derinlikle üstel ölçeklenme ($\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$):** Tekrarlanan $\mathbf{W} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ için $\mathbf{W}^K = \mathbf{V}\boldsymbol{\Lambda}^K\mathbf{V}^{-1}$ büyüklüğü $|\lambda_{\max}|^K$ hızıyla ölçeklenir.

<!--en:439bb8d8-->
- **$K = 50$ derinliğinde:** $|\lambda_{\max}| = 0.9 \implies 0.9^{50} \approx 0.005$ (sönümlenen sinyal); $|\lambda_{\max}| = 1.1 \implies 1.1^{50} \approx 117$ (büyüyen sinyal).

<!--en:89772c56-->
- **Girdi ve ağırlık gradyanları:** $\mathbf{J}_K \cdots \mathbf{J}_1$ çarpımı $\partial g/\partial\mathbf{x}$ türevini verir; eğitim ise $\nabla_{\mathbf{W}_k}\ell$ gradyanlarına ihtiyaç duyar.

<!--en:72f7e9ca-->
::: {.slide title="Birleşme Özelliği ve 670× Maliyet Uçurumu"}

<!--en:a688e324-->
[Çarpma Sırası]{.kicker}

<!--en:db9d17e9-->
- **Aynı çarpım, farklı parantezlemeler:** Skaler bir $\ell$ kaybının türevini almak için $1 \times h$ boyutlu $\mathbf{u}^\top = \partial\ell/\partial\mathbf{h}_3$ satır vektörünü $\mathbf{J}_3\mathbf{J}_2\mathbf{J}_1$ çarpımıyla ($h = n = 1000$ alarak) çarparız.

<!--en:d649d55e-->
- **Soldan sağa (ters kip / VJP):** $(((\mathbf{u}^\top \mathbf{J}_3)\mathbf{J}_2)\mathbf{J}_1)$ her ara sonucu $1 \times h$ boyutlu bir satır vektörü olarak tutar: $h^2 + h^2 + hn = 3 \times 10^6$ çarpma tutan üç matris–vektör çarpımı.

<!--en:a6cb1ef8-->
- **Sağdan sola (matris–matris tuzağı):** Önce $\mathbf{J}_2\mathbf{J}_1$ ve $\mathbf{J}_3(\mathbf{J}_2\mathbf{J}_1)$ matrislerini oluşturmak $2h^2n + hn = 2.001 \times 10^9$ çarpmaya mal olur; bu da **$667\times$ ($2h/3$) yavaşlama** demektir.

<!--en:764cda10-->
::: {.slide title="Diferansiyel Yöntemi: Tabloların Yerini Alan Tek Kural"}

<!--en:13e64b06-->
[Birinci Mertebeden Diferansiyeller]{.kicker}

<!--en:324d75e8-->
- **1. adım: $df$ diferansiyelini açın:** Doğrusallığı, $d(\mathbf{A}\mathbf{B}) = (d\mathbf{A})\mathbf{B} + \mathbf{A}(d\mathbf{B})$ matris çarpım kuralını, $d(\mathbf{A}^\top) = (d\mathbf{A})^\top$ devrik kuralını ve $d\varphi(\mathbf{X}) = \varphi'(\mathbf{X})\odot d\mathbf{X}$ eleman bazında kuralı uygulayın.

<!--en:4a59db87-->
- **2. adım: standart iç çarpımla eşleştirin:** İfadeyi $df = \langle \mathbf{M}, d\mathbf{X}\rangle = \operatorname{tr}(\mathbf{M}^\top d\mathbf{X})$ biçimine getirin ve $\nabla_{\mathbf{X}} f = \mathbf{M}$ gradyanını doğrudan okuyun.

<!--en:47121926-->
::: {.slide title="dX Çarpanını Yalnız Bırakmak İçin İz Kaydırma Kuralı"}

<!--en:9b4b7f38-->
[Eşlenik Cebiri]{.kicker}

<!--en:4aef26e1-->
- **Çevrimsel iz özdeşliği ($\operatorname{tr}(\mathbf{U}\mathbf{V}) = \operatorname{tr}(\mathbf{V}\mathbf{U})$):**
  - Sol çarpan: $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$.
  - Sağ çarpan: $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$.
  - Hadamard maskesi: $\langle \mathbf{A}, \mathbf{B} \odot \mathbf{C}\rangle = \langle \mathbf{A} \odot \mathbf{B}, \mathbf{C}\rangle$.

<!--en:f450828a-->
::: {.slide title="Doğrusal, Karesel ve En Küçük Kareler Gradyanlarının Türetimi"}

<!--en:e0bca90d-->
[Çözümlü Türetimler]{.kicker}

<!--en:8808a9f1-->
- **1. Doğrusal form $\mathbf{a}^\top\mathbf{x}$:** $df = \langle \mathbf{a}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{a}^\top\mathbf{x}) = \mathbf{a}$.

<!--en:a20088bb-->
- **2. Karesel form $\mathbf{x}^\top\mathbf{A}\mathbf{x}$:** $df = \langle (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{x}^\top\mathbf{A}\mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ (yalnızca $\mathbf{A} = \mathbf{A}^\top$ ise $= 2\mathbf{A}\mathbf{x}$).

<!--en:7c4f3b2d-->
- **3. En küçük kareler $\|\mathbf{W}\mathbf{x} - \mathbf{y}\|_2^2$:** $d\ell = \langle 2\mathbf{r}\mathbf{x}^\top, d\mathbf{W}\rangle \implies \nabla_{\mathbf{W}}\ell = 2(\mathbf{W}\mathbf{x} - \mathbf{y})\mathbf{x}^\top$.

<!--en:15c5760f-->
::: {.slide title="Sağlamlık Kontrolleri: Şekil, 1×1 Skaler ve Simetrik Olmayan Test"}

<!--en:2bbfdc94-->
[Matris Gradyanlarında Hata Ayıklama]{.kicker}

<!--en:58ec089c-->
- **1. şekil kontrolü:** Dikdörtgen matrislerde ($p \neq q$) unutulan devrikleri yakalar ama kare matrisleri ($p = q$) kaçırır.

<!--en:4d887d7a-->
- **2. $1 \times 1$ skaler kontrolü:** Eksik $2$ çarpanlarını ve işaret hatalarını yakalar ama tüm devrikleri kaçırır.

<!--en:c7c6cd46-->
- **3. Simetrik olmayan sayısal test:** Rastgele simetrik olmayan kare bir matris üzerinde otomatik türevle karşılaştırmak *her* hatayı yakalar.

<!--en:4c25d777-->
::: {.slide title="Katmanın Genel Geri Geçiş Kuralı (VJP)"}

<!--en:03a307b1-->
[Katman Eşlenik Türevleri]{.kicker}

<!--en:9e452ada-->
- **$10^{12}$ elemanlı tensör Jacobi matrislerine gerek yoktur:** Bir $\mathbf{Y} = \mathbf{F}(\mathbf{X})$ katmanı yukarıdan gelen $\bar{\mathbf{Y}} = \nabla_{\mathbf{Y}}\ell$ eşlenik türevini doğrudan $\bar{\mathbf{X}} = \nabla_{\mathbf{X}}\ell$ gradyanına eşler.

<!--en:7e16b360-->
- **Eşlenik ikilik özdeşliği:** $\bar{\mathbf{X}}$, tüm $d\mathbf{X}$ diferansiyelleri için $\langle \bar{\mathbf{X}}, d\mathbf{X}\rangle = \langle \bar{\mathbf{Y}}, d\mathbf{Y}\rangle$ koşulunu sağlayan tek matristir.

<!--en:a3d8b867-->
- **Vektör VJP kuralı:** $d\mathbf{y} = \mathbf{J}\,d\mathbf{x}$ olduğunda $\bar{\mathbf{x}} = \mathbf{J}^\top\bar{\mathbf{y}}$ olur.

<!--en:61c352a7-->
::: {.slide title="Yığınlı Matris Çarpımı İçin Geri Geçiş Kuralları"}

<!--en:7d71c639-->
[Temel MLP İşlemleri]{.kicker}

<!--en:4748213d-->
- **Yığınlı matris çarpımı ($\mathbf{Y} = \mathbf{X}\mathbf{W}$):** $\langle \bar{\mathbf{Y}}, (d\mathbf{X})\mathbf{W} + \mathbf{X}(d\mathbf{W})\rangle$ iç çarpımı anında $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$ ve $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$ kurallarını verir.

<!--en:0cd524c4-->
- **Eleman bazında işlem ve ek girdi kuralları:** $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X}) \implies \bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$; $\mathbf{Z} = \mathbf{Y} + \mathbf{1}\mathbf{b}^\top \implies \bar{\mathbf{b}} = \bar{\mathbf{Z}}^\top\mathbf{1}$.

<!--en:4ed495b8-->
::: {.slide title="Kodda Kare Matris Devrik Hatalarını Yakalama"}

<!--en:1b718c47-->
[Sayısal Doğrulama]{.kicker}

<!--en:53ac6452-->
Rastgele **kare ve simetrik olmayan** $3 \times 3$ matrisler üzerinde $s = \langle \bar{\mathbf{Y}}, \mathbf{X}\mathbf{W}\rangle$ skaler yoklama fonksiyonunun türevini alıp aynı şekilli olası devrik hatalarıyla yan yana koyarak matris çarpımı geri geçiş kurallarını doğrudan sınayabiliriz:

<!--en:16ad2ee2-->
Türetilen her kural `True`, akla yatkın görünen her yanlış tahmin (`2 A x`, `Ybar W` ve `(X^T Ybar)^T`) ise `False` yazdırır. Özel geri geçiş kurallarını her zaman simetrik olmayan matrisler üzerinde sınayın.

<!--en:9df08b40-->
::: {.slide title="2-2-1 Ağının Tüm Ağırlık Gradyanlarını Elle İzleme"}

<!--en:94e42837-->
[Tam Katman Taraması]{.kicker}

<!--en:fab30781-->
$\mathbf{x} = (1, 1)^\top$ noktasında ($\mathbf{a} = (3, -2)^\top$, maske $\mathbf{m} = (1, 0)^\top$, $\mathbf{h} = (3, 0)^\top$ iken) $\bar{g} = 1$ tohumundan geriye doğru üç yerel VJP kuralımızı uygulamak 2-2-1 ağının tüm parametre gradyanlarını verir:

<!--en:e6d335c1-->
1. **Çıktı katmanı $g = \mathbf{w}_2^\top\mathbf{h}$:** $\bar{\mathbf{h}} = \bar{g}\mathbf{w}_2 = (2, -1)^\top$ ve $\bar{\mathbf{w}}_2 = \bar{g}\mathbf{h} = (3, 0)^\top$.

<!--en:aee07695-->
2. **$\mathrm{ReLU}$ ve ek girdi $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$, $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$:** $\bar{\mathbf{a}} = \mathbf{m} \odot \bar{\mathbf{h}} = (2, 0)^\top$ ve $\bar{\mathbf{b}} = \bar{\mathbf{a}} = (2, 0)^\top$.

<!--en:4bc45c8f-->
3. **İlk doğrusal katman:** $\bar{\mathbf{W}}_1 = \bar{\mathbf{a}}\mathbf{x}^\top$ $= \begin{pmatrix} 2 & 2 \\ 0 & 0 \end{pmatrix}$ ve $\bar{\mathbf{x}} = \mathbf{W}_1^\top\bar{\mathbf{a}} = (2, 4)^\top$.

<!--en:dfa56fb2-->
::: {.slide title="Softmax Jacobi Matrisi ve Log-Sum-Exp Dışbükeyliği"}

<!--en:c389af16-->
[Sınıflandırıcı Türevleri]{.kicker}

<!--en:235473c4-->
- **Softmax Jacobi matrisi:** $p_i = e^{z_i}/\sum_k e^{z_k}$ türevini almak, kaydırma değişmezliğinden gelen $\mathbf{1}$ sıfır uzayı vektörüyle birlikte $\mathbf{J}_{\operatorname{softmax}}(\mathbf{z}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ matrisini verir.

<!--en:d23277f6-->
- **LSE dışbükeyliğinin istatistiksel ispatı:** $\mathbf{p} = \nabla\operatorname{LSE}(\mathbf{z})$ olduğundan her yerde $\mathbf{v}^\top\mathbf{H}_{\operatorname{LSE}}\mathbf{v} = \operatorname{Var}_{I \sim \mathbf{p}}(v_I) \ge 0$ sağlanır.

<!--en:a74927d0-->
::: {.slide title="Softmax + Çapraz Entropi p − y Biçimine Sadeleşir"}

<!--en:09e7377e-->
[Logit Gradyanı]{.kicker}

<!--en:4d9220bf-->
- **$1/p_i$ çarpanının temiz sadeleşmesi:** $\frac{\partial\ell}{\partial p_i} = -\frac{y_i}{p_i}$ türevini $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ ile çarpmak paydadaki $p_i$ terimini sadeleştirir.

<!--en:6eaf1fbd-->
- **Logit gradyanı formülü:** $\nabla_{\mathbf{z}}\ell = \bigl(\sum_{i=1}^C y_i\bigr)\mathbf{p} - \mathbf{y}$ olup $\sum_{i=1}^C y_i = 1$ sağlandığında doğrudan $\mathbf{p} - \mathbf{y}$ farkına iner.

<!--en:80eb705c-->
::: {.slide title="Softmax Spektrumu ve İki-Sıcak Hedef Tuzağının Doğrulanması"}

<!--en:f989df99-->
[Kod Doğrulaması]{.kicker}

<!--en:513c7091-->
$\mathbf{z} = (1, -0.5, 2)^\top$ logitlerinde softmax Jacobi matrisi ($\mathbf{1}$ boyunca) bir sıfır özdeğere ve iki pozitif özdeğere sahipken, normalleştirilmemiş iki-sıcak $\mathbf{y} = (1, 1, 0)^\top$ hedefinin ($\sum_i y_i = 2$) gradyanı $\mathbf{p} - \mathbf{y}$ değil $2\mathbf{p} - \mathbf{y}$ olur:

<!--en:43215298-->
::: {.slide title="Kavram Kontrolü: Matris Kalkülüsü"}

<!--en:b6d9a92f-->
[Tekrar ve Uygulama]{.kicker}

<!--en:712482ed-->
Şu üç soruyu yanıtlamak için diferansiyel yöntemini, iz kaydırma kuralını ve Jacobi zincir kuralını kullanın:

<!--en:dbe7b769-->
1. **Matris çarpanlarına ayırma gradyanı:** $\mathbf{R} = \mathbf{U}\mathbf{V} - \mathbf{X} \in \mathbb{R}^{m \times n}$ kalıntısı, $\mathbf{U} \in \mathbb{R}^{m \times r}$ ve $\mathbf{V} \in \mathbb{R}^{r \times n}$ ile tanımlanan $\ell(\mathbf{U}, \mathbf{V}) = \tfrac{1}{2}\|\mathbf{U}\mathbf{V} - \mathbf{X}\|_F^2$ kaybında $d\ell = \langle \mathbf{R}, (d\mathbf{U})\mathbf{V} + \mathbf{U}(d\mathbf{V})\rangle$ bağıntısını kullanarak $\nabla_{\mathbf{U}}\ell$ ve $\nabla_{\mathbf{V}}\ell$ gradyanlarını bulun.

<!--en:1e08faa9-->
2. **Softmax VJP karmaşıklığı:** $C$ sınıf/belirteç üzerindeki özdikkatte $\mathbf{J}_{\operatorname{softmax}} \in \mathbb{R}^{C \times C}$ matrisini kurup $\mathbf{u}$ ile çarpmak $O(C^2)$ işlem alır. $\mathbf{J}$ matrisini kurmadan $\mathbf{J}_{\operatorname{softmax}}^\top\mathbf{u} = (\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ çarpımı ne kadar hızlı hesaplanabilir?

<!--en:043b5c49-->
3. **Ölü ReLU parametreleri:** 2-2-1 $\mathrm{ReLU}$ ağımızda $\mathbf{x} = (1, 1)^\top$ noktasında 2 numaralı gizli birimin ön aktivasyonu $a_2 = -2 < 0$ çıkmıştı. Bu örnekte 2 numaralı birimin hangi parametreleri sıfırdan farklı bir gradyan almıştır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:bef67de6-->
1. İz kaydırma kuralını uygulamak $d\ell = \langle \mathbf{R}\mathbf{V}^\top, d\mathbf{U}\rangle + \langle \mathbf{U}^\top\mathbf{R}, d\mathbf{V}\rangle$ verir; dolayısıyla $\nabla_{\mathbf{U}}\ell = \mathbf{R}\mathbf{V}^\top \in \mathbb{R}^{m \times r}$ ve $\nabla_{\mathbf{V}}\ell = \mathbf{U}^\top\mathbf{R} \in \mathbb{R}^{r \times n}$ olur (her ikisi de kendi değişkeninin şekliyle eşleşir).

<!--en:16ff99d8-->
2. İfadeyi $(\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ $= \mathbf{p} \odot \bigl(\mathbf{u} - (\mathbf{p}^\top\mathbf{u})\mathbf{1}\bigr)$ biçiminde yeniden yazmak yalnızca bir $\mathbf{p}^\top\mathbf{u}$ iç çarpımı, bir yayılımlı çıkarma ve bir eleman bazında çarpma gerektirir: $O(C^2)$ yerine **$O(C)$ zaman ve bellek**.

<!--en:208a945b-->
3. **Hiçbiri:** $\bar{\mathbf{W}}_1$ matrisinin 2. satırı $(0, 0)$ olur, ($m_2 = 0$ olduğu için) $\bar{b}_2 = 0$ çıkar ve $\bar{w}_{2,2} = h_2 = 0$ kalır. Bir $\mathrm{ReLU}$ birimi tüm eğitim kümesi boyunca negatif kalırsa gradyan inişi onun ağırlıklarını hiçbir zaman güncelleyemez ("ölü $\mathrm{ReLU}$").

<!--en:1f9deb9b-->
::: {.slide title="Özet: Matris Kalkülüsü ve Katman Geri Geçiş Kuralları"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:58d4cc85-->
| İşlem / kavram | İleri formül | Jacobi / geri geçiş VJP kuralı |

<!--en:0ba85676-->
| **Vektör dönüşümü doğrusallaştırması** | $\mathbf{y} = \mathbf{f}(\mathbf{x}) : \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{f}(\mathbf{x}+\boldsymbol{\delta}) \approx \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}\boldsymbol{\delta}$, $[\mathbf{J}_{\mathbf{f}}]_{ij} = \frac{\partial f_i}{\partial x_j}$ |

<!--en:f36a3421-->
| **Zincir kuralı ve VJP sırası** | $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$ | $\mathbf{u}^\top\mathbf{J} = ((\mathbf{u}^\top\mathbf{J}_K)\cdots)\mathbf{J}_1$ (sağdan sola $O(Kh^3)$ karşısında $O(Kh^2)$) |

<!--en:9008e8e7-->
| **Diferansiyel ve kaydırma kuralı** | $df = \langle \nabla_{\mathbf{X}}f, d\mathbf{X}\rangle = \operatorname{tr}((\nabla_{\mathbf{X}}f)^\top d\mathbf{X})$ | $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$ $= \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$ |

<!--en:3c8a69e8-->
| **Karesel form** | $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$ | $\nabla_{\mathbf{x}} f = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ (ancak ve ancak $\mathbf{A} = \mathbf{A}^\top$ ise $= 2\mathbf{A}\mathbf{x}$) |

<!--en:3b908d6a-->
| **Yığınlı doğrusal katman** | $\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{1}\mathbf{b}^\top$ | $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$, $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$, $\bar{\mathbf{b}} = \bar{\mathbf{Y}}^\top\mathbf{1}$ |

<!--en:a29b74ac-->
| **Eleman bazında aktivasyon** | $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X})$ | $\bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$ (köşegen maskeyle $O(n)$ işlem) |

<!--en:f93de165-->
| **Softmax ve çapraz entropi** | $\mathbf{p} = \operatorname{softmax}(\mathbf{z})$, $\ell = -\mathbf{y}^\top\log\mathbf{p}$ | $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$; $\nabla_{\mathbf{z}}\ell = \mathbf{p} - \mathbf{y}$ ($\sum_i y_i = 1$ olduğunda) |
