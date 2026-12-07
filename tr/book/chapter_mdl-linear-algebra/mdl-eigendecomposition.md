<!--en:57266ae0-->
# Özayrışımlar

<!--en:f32cc06a-->
:numref:`sec_mdl-linear-maps` içinde bir matris bir kez uygulandığında uzaya ne yaptığını sormuştuk. Makine öğrenmesindeki pek çok hesaplama ise aynı matrisi tekrar tekrar uygular. Özdeş katmanlara sahip derin bir doğrusal ağ 50 katmandan sonra $\mathbf A^{50}\mathbf x$ çarpımını hesaplar ve ikinci dereceden bir amaç fonksiyonu üzerinde gradyan inişi her adımda hatasını aynı sabit matrisle çarpar. Her durumda sinyalin büyüyüp büyümediğini, sönümlenip sönümlenmediğini ya da bir dengeye yerleşip yerleşmediğini ve bunun ne kadar hızlı gerçekleştiğini bilmek isteriz. Matris kuvvetlerini açıkça çarpmak bize sayıları verir, ancak onları açıklamaz.

<!--en:0639cfe4-->
İki web sayfası arasındaki rastgele bir yürüyüş bu sorunun en küçük sürümüdür. Sayfa 1 üzerindeki bir gezginin her biri $1/2$ olasılıkla sayfa 1'de kaldığını veya sayfa 2'ye tıkladığını; sayfa 2'de ise $3/4$ olasılıkla kaldığını ve $1/4$ olasılıkla sayfa 1'e döndüğünü varsayalım. $\mathbf p_k$, $k$ tıklamadan sonra her sayfada bulunma olasılıklarını tutsun. Her tıklama bu vektörü sabit bir matrisle çarpar:

<!--en:2c3b1c80-->
bu matrisin sütunları her sayfadan tıklama olasılıklarını kaydeder ve dolayısıyla toplamları bire eşittir. Sayfa 1'den $\mathbf p_0=(1,0)$ ile başlandığında ilk birkaç dağılım $(0.5,0.5)$, $(0.375,0.625)$, $(0.344,0.656)$ ve $(0.336,0.664)$ olur. Değişimler sanki yürüyüş sabit bir dağılıma yerleşiyormuşçasına her tıklamada küçülür. Gezgin 50 tıklamadan sonra nerededir ve dağılım ne kadar hızlı yakınsar? PageRank tüm web için bire bir aynı soruyu sorar.

<!--en:7d044185-->
İşin anahtarı, başlangıç vektörünü matrisin yalnızca bir sayıyla çarpma gibi davrandığı birkaç özel yönün, yani özvektörlerin koordinatlarında yeniden yazmaktır. Bu koordinatlarda her bileşen kendi başına bir $\lambda^k$ skaler kuvveti olarak evrilir.

<!--en:b70522ee-->
:numref:`sec_linear-algebra` içinde özvektörlerle bir matrisin yalnızca gerdiği yönler olarak zaten tanışmıştık: simetrik $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ matrisi $(1,1)$ vektörünü 3 kat, $(1,-1)$ vektörünü ise 1 kat gerer ve her simetrik matris için $\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$ bağıntısını yazmıştık. Burada simetri koşulunu kaldırıyoruz. Keyfi bir kare matrisin özdeğerlerini nasıl bulacağımızı öğrenecek, ne zaman tam bir özvektörler kümesinin var olduğunu ve var olmadığında yerini neyin aldığını görecek, ardından simetrinin neden çok daha fazlasını garanti ettiğini ispatlayacağız.

<!--en:7eca0eaa-->
En büyük ağırlığı üç sonuç taşır: $\mathbf A^k\mathbf x$ çarpımının :eqref:`eq_mdl-eig-power-expansion` özvektör açılımı, spektral teorem ve karelerin ağırlıklı toplamı olarak yazılan :eqref:`eq_mdl-quadform` ikinci dereceden biçimi. Acelesi olan bir okur :numref:`subsec_mdl-diagonalization` alt konusundan doğrudan :numref:`subsec_mdl-spectral-theorem` alt konusuna atlayabilir. Uygulamaya dönük iki soruyu :numref:`sec_mdl-spectra-in-practice` konusuna bırakıyoruz: bir matris büyük olduğunda özdeğerlerin yerini belirleyip hesaplamak ve özdeğerlerin bizi yanıltabildiği durumlar. Bu konu boyunca, gerçel bir matris karmaşık özdeğerlere sahip olduğunda bunları karmaşık olarak döndüren `eig` fonksiyonuna sahip NumPy ile hesaplama yapıyoruz.

<!--en:9e830aa9-->
## Özdeğerler ve Köşegenleştirme

<!--en:bbd9d45a-->
### Özvektörler ve Özdeğerler

<!--en:3fb5db39-->
Belirli girdi vektörleri $\mathbf P$ tarafından sanki matris tek bir sayıymış gibi yalnızca yeniden ölçeklenir. $\mathbf P$ matrisini $(1,2)$ vektörüne uygulamak $\mathbf P(1,2)=(\tfrac12+\tfrac12,\ \tfrac12+\tfrac32)=(1,2)$ sonucunu vererek vektörü hiç değiştirmezken, $\mathbf P$ matrisini $(1,-1)$ vektörüne uygulamak $(\tfrac12-\tfrac14,\ \tfrac12-\tfrac34)=\tfrac14(1,-1)$ verir. İlk yön boyunca $\mathbf P$ vektörü $1$ ile, ikinci yön boyunca ise $1/4$ ile çarpar.

<!--en:7547fdec-->
Genel olarak sıfırdan farklı bir $\mathbf v$ vektörü, aşağıdaki koşulu sağlıyorsa bir $\mathbf A$ kare matrisinin $\lambda$ *özdeğerine* karşılık gelen *özvektörü* olarak adlandırılır:

<!--en:8f490631-->
Geometrik terimlerle $\mathbf A$, bir özvektörü yalnızca $\lambda$ çarpanıyla gerer ve $\lambda<0$ olduğunda yönünü ters çevirir. Gezginin $\mathbf P$ matrisi için $(\lambda,\mathbf v)$ özçiftleri $(1,(1,2))$ ve $(\tfrac14,(1,-1))$ biçimindedir. Sıfır vektörü her $\lambda$ için :eqref:`eq_mdl-eigpair` bağıntısını aşikâr biçimde sağladığından onu özvektör tanımının dışında tutarız. Bununla birlikte sabit bir $\lambda$ için $\mathbf A\mathbf v=\lambda\mathbf v$ denkleminin tüm çözümleri $\mathbf 0$ vektörüyle birlikte $\lambda$ özdeğerinin *özuzayı* adı verilen doğrusal bir alt uzay oluşturur.

<!--en:1ad31c5d-->
Öte yandan $\lambda=0$ özdeğeri tamamen geçerlidir. Bu durum sıfırdan farklı bir $\mathbf v$ için $\mathbf A\mathbf v=\mathbf 0$ olduğu anlamına gelir; dolayısıyla bir kare matris ancak ve ancak $0$ onun özdeğerlerinden biriyse tekildir. Ayrıca gerçel bir matrisin gerçel özvektörlere sahip olması gerekmediğine de dikkat edin: $90^\circ$ açılı bir döndürme düzlemdeki sıfırdan farklı her yönü çevirir. Özdeğerlerinin karmaşık çıktığı bu durumu :numref:`subsec_mdl-complex-rotation` içinde ele alıyoruz.

<!--en:21f79e0e-->
Özvektörleri, tersinir bir $2\times2$ matris birim çembere etki ettiğinde oluşan elipsin eksenleriyle karıştırmak caziptir. :numref:`fig_mdl-la-eig-ellipse` bu iki kavramın neden birbirinden ayrı olduğunu gösterir. Simetrik $\mathbf S$ matrisi için özvektörler gerçekten elips eksenleri boyunca uzanır. Üst üçgensel $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$ matrisi için ise durum böyle değildir: özvektörleri $\lambda=1$ ile $(1,0)$ ve $\lambda=2$ ile $(1,1)$ iken elips eksenleri $58^\circ$ ve $-32^\circ$ açılarını gösterir (:numref:`sec_mdl-svd-low-rank` bunların nasıl hesaplanacağını anlatır). Elips eksenleri en büyük ve en küçük gerilme yönlerini işaretlerken özvektörler hiç döndürülmeyen yönleri işaretler. Simetrik matrislerde :numref:`subsec_mdl-spectral-theorem` içindeki spektral teoremin ispatladığı üzere bu iki yön kümesi her zaman çakışır; genel matrislerde ise çakışmaları gerekmez.

<!--en:a18eae54-->
![Birim çember (kesikli çizgi) ve görüntüsü (mavi eğri). Sol: simetrik $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ matrisi için birim özvektörler (yeşil) elips eksenleri boyunca uzanır ve görüntüleri (kırmızı) 3 ve 1 ile ölçeklenir ($\lambda=1$ için iki ok çakışır). Sağ: üst üçgensel $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$ matrisi için $(1,0)$ ve $(1,1)$ özvektörleri elips eksenleriyle (gri) hizalanmaz.](../img/mdl-la-eig-ellipse.svg)

<!--en:be5929af-->
### Karakteristik Polinom

<!--en:a3f12851-->
$\mathbf P$ matrisinin özvektörlerini gözlem yoluyla fark ettik; bu yaklaşım daha büyük matrislerde bizi fazla ileri götürmez. Herhangi bir kare matrisin özdeğerlerini sistematik olarak bulmak için $\lambda\mathbf v$ terimini :eqref:`eq_mdl-eigpair` bağıntısının sol tarafına taşıyıp $\mathbf v$ parantezine alalım:

<!--en:187a344a-->
Sıfırdan farklı bir $\mathbf v$ çözümü ancak ve ancak $\mathbf A-\lambda\mathbf I$ matrisinin sıfırdan farklı bir sıfır uzayı varsa, yani ancak ve ancak matris tekilse ve dolayısıyla $\det(\mathbf A-\lambda\mathbf I)=0$ ise var olur. Bu determinantı açmak $\lambda$ cinsinden $n$. dereceden bir polinom olan $p(\lambda)=\det(\mathbf A-\lambda\mathbf I)$ *karakteristik polinomunu* verir. Bunun kökleri tam olarak $\mathbf A$ matrisinin özdeğerleridir. Bir $\lambda$ kökü bulunduğunda :eqref:`eq_mdl-eigvalue_der` türdeş doğrusal sistemini çözmek onun özuzayını verir.

<!--en:7ae7175b-->
Bu reçeteyi gezginin matrisi üzerinde çalıştıralım:

<!--en:4c5c9a7c-->
Kökler $1$ ve $1/4$ olup daha önce fark ettiğimiz iki ölçekleme çarpanıyla örtüşür. Her kökte $\mathbf P-\lambda\mathbf I$ tekil olduğundan özvektörü bulmak için tek bir satır yeterlidir. $\lambda=1$ için $\mathbf P-\mathbf I$ matrisinin ilk satırı $-\tfrac12v_1+\tfrac14v_2=0$ verir; dolayısıyla $v_2=2v_1$ olur ve $\mathbf v=(1,2)$ seçebiliriz. $\lambda=\tfrac14$ için $\mathbf P-\tfrac14\mathbf I$ matrisinin ilk satırı $\tfrac14v_1+\tfrac14v_2=0$ vererek $\mathbf v=(1,-1)$ üretir. Her özvektörün yalnızca sıfırdan farklı bir skaler çarpana kadar belirlendiğini unutmayın: $\mathbf v$ bir özvektörse :eqref:`eq_mdl-eigpair` bağıntısının her iki tarafı da $c$ ile ölçeklendiğinden herhangi bir $c\neq0$ için $c\mathbf v$ de bir özvektördür.

<!--en:73bc5548-->
Uygulamada bu cebiri bir sayısal kütüphaneye bırakırız. NumPy kütüphanesindeki `eig` fonksiyonu özdeğerlerle birlikte sütunları karşılık gelen özvektörler olan bir matris döndürür; aşağıdaki son satır tüm çiftler için :eqref:`eq_mdl-eigpair` bağıntısını tek seferde denetler.

<!--en:df74775f-->
Sıralama, ölçek ve işaret tamamen kütüphanenin tercihine bağlıdır: burada `eig` özdeğerleri $1/4$ ve $1$ olarak döndürür, sütunlar ise $(1,-1)$ ve $(1,2)$ yönlerine paralel birim uzunluklu vektörlerdir.

<!--en:af6b5808-->
Sayısal kütüphaneler gerçekte karakteristik polinomu kurup çözmez. $n\ge5$ için polinom köklerini kök işaretleriyle veren genel bir kapalı biçimli formül yoktur ve ılımlı $n$ değerlerinde bile kökler polinom katsayılarındaki küçücük yuvarlama hatalarına karşı son derece duyarlıdır. Bunun yerine `eig`, özdeğerlerini değiştirmeden matrisi kademeli olarak üçgensel biçime süren bir dizi ortogonal baz dönüşümü uygular. Üçgensel bir matris özdeğerlerini doğrudan köşegeni üzerinde sergiler: $\lambda\mathbf I$ çıkarmak üçgenselliği korur ve üçgensel bir matrisin determinantı köşegen elemanlarının çarpımından ibarettir (:numref:`subsec_mdl-determinant-general`). Çarpanlarına ayrılamayacak kadar büyük matrislerde ise kuvvet yinelemesi (:numref:`subsec_mdl-power-iteration`) yalnızca matris-vektör çarpımlarını kullanarak baskın özdeğerleri çıkarır.

<!--en:29539ed5-->
### Köşegenleştirme

<!--en:194a2070-->
Artık $\mathbf P^{50}\mathbf p_0$ hakkındaki açılış sorumuzu yanıtlayabiliriz. $\mathbf P$ matrisinin iki özvektörünü bir $\mathbf V$ matrisinin sütunları olarak toplayalım ve özdeğerlerini $\boldsymbol\Lambda$ matrisinin köşegenine yerleştirelim:

<!--en:5af99181-->
Sütunlar halinde yan yana yazıldığında iki $\mathbf P\mathbf v_i=\lambda_i\mathbf v_i$ özvektör denklemi kısaca $\mathbf P\mathbf V=\mathbf V\boldsymbol\Lambda$ biçimini alır. $\det\mathbf V=-1-2=-3\neq0$ olduğundan $\mathbf V$ matrisi tersinirdir ve tersi $\mathbf V^{-1}=\tfrac13\left(\begin{smallmatrix}1&1\\2&-1\end{smallmatrix}\right)$ olur. Sağdan $\mathbf V^{-1}$ ile çarpmak şunu verir:

<!--en:c013e877-->
Bu çarpanlara ayırmayı sağdan sola doğru üç adım olarak okuyun: özvektör koordinatlarına geçin ($\mathbf V^{-1}$), her koordinatı kendi özdeğeriyle bağımsız olarak ölçekleyin ($\boldsymbol\Lambda$) ve özgün koordinatlara geri dönün ($\mathbf V$). $\mathbf V$ tersinir ve $\boldsymbol\Lambda$ köşegen olmak üzere $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$ biçiminde yazılabilen bir $\mathbf A$ kare matrisine *köşegenleştirilebilir* matris, çarpanlara ayırmanın kendisine ise matrisin *özayrışımı* denir. Böyle bir çarpanlara ayırma ancak ve ancak $\mathbf A$ matrisinin $\mathbf V$ sütunlarını dolduracak $n$ adet doğrusal bağımsız özvektörü varsa mevcuttur.

<!--en:9c027785-->
Köşegenleştirilebilir bir matrisin kuvvetlerini almak artık zahmetsiz hale gelir. $k$ adet $\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$ kopyasının çarpımında yan yana gelen her $\mathbf V^{-1}\mathbf V$ çifti birbirini götürür:

<!--en:f1a41cf9-->
Böylece köşegenleştirilebilir bir matrisin kuvvetleri skalerlerin kuvvetlerine indirgenir. $\mathbf A^k$ matrisini bir $\mathbf x$ vektörüne uygulayıp $\mathbf x$ vektörünün özbazdaki koordinatları için ($\mathbf x=\sum_i c_i\mathbf v_i$ olacak biçimde) $\mathbf c=\mathbf V^{-1}\mathbf x$ yazarsak şunu elde ederiz:

<!--en:062341cf-->
Her öz-koordinat $c_i\lambda_i^k$ geometrik dizisi olarak birbirinden bağımsız evrilir. Sayfa 1'den başlayan gezgin için $\mathbf c=\mathbf V^{-1}\mathbf p_0=\tfrac13(1,2)=(\tfrac13,\tfrac23)$ bulunur; bu da herhangi bir $k$ tıklama sayısından sonraki kapalı biçimli dağılımı verir:

<!--en:15192317-->
Bu sonuç açılış sorusunu eksiksiz biçimde çözer. $k$ büyüdükçe ikinci terim sıfırlanır ve dağılım $\boldsymbol\pi=(1/3,2/3)$ vektörüne yaklaşır: uzun vadede gezgin sayfa 2 üzerinde sayfa 1'de geçirdiğinin iki katı zaman geçirir. Kalan hata her elemanda $\tfrac23\,4^{-k}$ büyüklüğündedir ve her zaman $(1,-1)$ özvektörü boyunca uzanır. Her tıklama bu hatayı $4$ sayısına böler; dolayısıyla 10 tıklamadan sonra $6\times10^{-7}$ düzeyine, 50 tıklamadan sonra ise $10^{-30}$ altına düşer. Sağlama yapmak üzere $k=3$ koymak, başlangıçta hesapladığımız üçüncü yinelemeyle örtüşen $(\tfrac13+\tfrac1{96},\ \tfrac23-\tfrac1{96})=(0.34375,0.65625)$ sonucunu verir. :numref:`fig_mdl-la-markov-iterates` bunun geometrisini gösterir: her $\mathbf p_k$ vektörünün elemanları toplamı bir olduğundan yinelemeler $x+y=1$ doğrusu boyunca $\lambda=1$ özvektörünün doğruyu kestiği noktaya doğru kayar.

<!--en:2bf48901-->
![Gezginin $\mathbf p_k$ dağılımları $x+y=1$ doğrusu boyunca $\lambda=1$ özdeğerine ait $(1,2)$ özvektörünün doğruyla buluştuğu $\boldsymbol\pi=(1/3,2/3)$ noktasına doğru kayar. Hata, $\lambda=1/4$ özdeğerine ait $(1,-1)$ özvektörü boyunca yönelir ve her tıklamada 4 kat küçülür.](../img/mdl-la-markov-iterates.svg)

<!--en:85118567-->
Elli matris çarpımı ile iki terimli öz-açılımın aynı $\mathbf p_{50}$ vektörünü ürettiğini doğrulayalım ve ardışık hataların oranını denetleyelim.

<!--en:2c5b619d-->
İki hesaplama birbiriyle örtüşür ve ardışık her hata oranı $0.25$ çıkar. $1$ özdeğeri $\mathbf p_0$ vektörünün kalıcı olan kısmını, $1/4$ özdeğeri ise sönümlenen kısmını yönetir.

<!--en:27981af0-->
Aynı reçete köşegenleştirilebilir bir matrisin diğer fonksiyonlarına da uygulanır. Hiçbir özdeğer sıfır olmadığında $\mathbf A^{-1}=\mathbf V\boldsymbol\Lambda^{-1}\mathbf V^{-1}$ olur: köşegen üzerindeki her özdeğerin çarpmaya göre tersini almak yeterlidir. Benzer biçimde $\dot{\mathbf x}=\mathbf A\mathbf x$ doğrusal diferansiyel denklemini çözen $e^{\mathbf A t}=\mathbf V e^{\boldsymbol\Lambda t}\mathbf V^{-1}$ matris üsteli her özdeğerin üsteli alınarak kurulur; :numref:`sec_mdl-odes-solvers` bunu ayrıntılı olarak geliştirir.

<!--en:c69ce60d-->
**Benzerlik.** Özayrışım bize $\mathbf P$ ve $\boldsymbol\Lambda$ matrislerinin iki farklı bazda yazılmış bire bir aynı doğrusal dönüşümü temsil ettiğini söyler. Genel olarak tersinir bir $\mathbf B$ matrisi için $\mathbf A'=\mathbf B\mathbf A\mathbf B^{-1}$ bağıntısıyla ilişkili iki matrise *benzer* matrisler denir. Sıradaki önerme baz değiştirmenin bir matrisin özdeğerlerini değiştiremeyeceğini doğrular. İspat :numref:`sec_mdl-linear-maps` içindeki determinantın çarpımsallık özelliğine dayanır:

<!--en:cb744fdd-->
bu özellik özel olarak $\mathbf B\mathbf B^{-1}=\mathbf I$ eşitliğinden $\det(\mathbf B^{-1})=1/\det\mathbf B$ bağıntısını verir.

<!--en:1b5c7c3c-->
**Önerme (benzer matrisler aynı karakteristik polinomu paylaşır).** *Her $\mathbf A$ kare matrisi ve her tersinir $\mathbf B$ matrisi için,*

<!--en:8d49e44c-->
**İspat.** $\lambda\mathbf I=\mathbf B(\lambda\mathbf I)\mathbf B^{-1}$ biçiminde yeniden yazıp $\mathbf B$ ve $\mathbf B^{-1}$ çarpanlarını dışarı alalım: $\det(\mathbf B\mathbf A\mathbf B^{-1}-\lambda\mathbf I)
=\det\bigl(\mathbf B(\mathbf A-\lambda\mathbf I)\mathbf B^{-1}\bigr)
=\det\mathbf B\,\det(\mathbf A-\lambda\mathbf I)\,\det\mathbf B^{-1}
=\det(\mathbf A-\lambda\mathbf I)$. $\blacksquare$

<!--en:e4ad40da-->
Dolayısıyla benzer matrisler kök katlılıklarıyla birlikte aynı özdeğerlere sahiptir ve karakteristik polinomun belirlediği her nicelik bir *benzerlik değişmezidir*. En yararlı iki değişmez determinant ve izdir. Köşegenleştirilebilir herhangi bir matris için,

<!--en:a2aa7212-->
Böylece determinant özdeğerlerin çarpımına eşittir: $\mathbf V$ hangi hacim bozulmasını yaratırsa $\mathbf V^{-1}$ onu geri alır ve geriye yalnızca $\boldsymbol\Lambda$ matrisinin eksen ölçeklemesi kalır. İz için döngüsel özelliğini kullanırız (:numref:`subsec_mdl-einsum`):

<!--en:fd940d24-->
bu özellik çarpımları kare olan her $\mathbf X$ ve $\mathbf Y$ matrisi için geçerlidir. $\mathbf X=\mathbf V$ ve $\mathbf Y=\boldsymbol\Lambda\mathbf V^{-1}$ koymak şunu verir:

<!--en:743470f9-->
Böylece iz özdeğerlerin toplamına eşittir. Gezginin matrisi üzerinde her iki özdeşliği de bir bakışta doğrulayabiliriz: $\operatorname{tr}\mathbf P=\tfrac12+\tfrac34=\tfrac54=1+\tfrac14$ ve $\det\mathbf P=\tfrac38-\tfrac18=\tfrac14=1\cdot\tfrac14$. Herhangi bir $2\times2$ matriste bu iki sayı her iki özdeğeri de doğrudan $\lambda^2-(\operatorname{tr})\lambda+\det$ polinomunun kökleri olarak sabitler.

<!--en:7ffdcb0d-->
Üstelik özdeğerleri $\mathbb C$ üzerinde kök katlılıklarıyla birlikte saymamız koşuluyla her iki özdeşlik de köşegenleştirilebilir olsun ya da olmasın *her* kare matris için geçerlidir. (Doğru kabul ettiğimiz) *cebirin temel teoremi* gereği $n$. dereceden her polinom $\mathbb C$ üzerinde tamamen çarpanlarına ayrılır:

<!--en:d37bb527-->
$\lambda=0$ koymak hemen $\det\mathbf A=\prod_i\lambda_i$ eşitliğini verir. İz için her iki tarafta $\lambda^{n-1}$ teriminin katsayılarını karşılaştıralım. Sağ tarafta katsayı $(-1)^{n-1}\sum_i\lambda_i$ değerindedir. Sol tarafta ise yalnızca $\mathbf A-\lambda\mathbf I$ matrisinin köşegen elemanlarının çarpımı $n-1$ derecesine ulaşır ve $(-1)^{n-1}\sum_i a_{ii}$ verir. Buradan $\operatorname{tr}\mathbf A=\sum_i\lambda_i$ bulunur. Gerçel bir matrisin gerçel olmayan tüm özdeğerleri karmaşık eşlenik çiftler halinde geldiğinden hem toplam hem de çarpım gerçel kalır.

<!--en:a27d3c47-->
Son olarak köşegenleştirilebilir bir matrisin kertesi, katlılıklarıyla sayılan sıfır dışı özdeğerlerinin sayısına eşittir: tersinir $\mathbf V$ ve $\mathbf V^{-1}$ matrisleriyle çarpmak boyutları koruduğundan $\operatorname{rank}\mathbf A=\operatorname{rank}\boldsymbol\Lambda$ olur. Alıştırma :exref:`ex_mdl-eigendecomposition-rank-zero-eigenvalues` bir matris köşegenleştirilebilir olmadığında ne yaşandığını inceler.

<!--en:446c9fb2-->
### Cebirsel ve Geometrik Katlılık

<!--en:6bea9831-->
Gezginin matrisi birbirinden farklı iki özdeğere sahipti ve doğrusal bağımsız iki özvektör verdi. Bu bir rastlantı değildi: farklı özdeğerler her zaman bağımsız özvektörler üretir.

<!--en:eee4e989-->
**Önerme (farklı özdeğerler bağımsız özvektörler verir).** *Birbirinden farklı özdeğerlere ait özvektörler doğrusal bağımsızdır. Özel olarak $n$ farklı özdeğere sahip her $n\times n$ matris köşegenleştirilebilirdir.*

<!--en:9d7aed42-->
**İspat.** Çelişki elde etmek üzere birbirinden farklı $\lambda_1,\ldots,\lambda_m$ özdeğerlerine sahip bazı $\mathbf{v}_1,\ldots,\mathbf{v}_m$ özvektörlerinin doğrusal bağımlı olduğunu varsayalım. Sıradan olmayan tüm bağımlılık bağıntıları arasından sıfır dışı katsayı sayısı en az olan bir $\sum_{i=1}^{m} c_i\mathbf{v}_i = \mathbf 0$ bağıntısı seçelim ve gerekirse yeniden numaralandırarak $c_m\neq0$ olmasını sağlayalım. Tek başına $c_m\mathbf{v}_m=\mathbf 0$ eşitliği $\mathbf{v}_m=\mathbf 0$ olmasını zorlayacağından böyle bir bağıntıda en az iki sıfır dışı katsayı bulunmalıdır. Şimdi bağıntıya $\mathbf{A}$ matrisini uygulayalım ve özgün bağıntının $\lambda_m$ katını çıkaralım:

<!--en:19e8c82c-->
$\mathbf{v}_m$ terimi düşer ve geriye daha kısa bir bağıntı kalır. Üstelik bu bağıntı hâlâ sıradan değildir: özdeğerler birbirinden farklı olduğundan sıfırdan farklı diğer her $c_i$ ($i<m$) katsayısı $c_i(\lambda_i-\lambda_m)\neq0$ olarak varlığını sürdürür. Bu durum seçtiğimiz bağıntının en küçüklüğüyle çelişir. $\mathbf A$ matrisinin $n$ farklı özdeğeri olduğunda $n$ bağımsız özvektörü $\mathbb C^n$ uzayının (veya tüm özdeğerler gerçel olduğunda $\mathbb R^n$ uzayının) bir bazını oluşturur; dolayısıyla $\mathbf{V}$ tersinirdir. $\blacksquare$

<!--en:678684c9-->
Özdeğerler tekrarlandığında iki ayrı sayımı izlememiz gerekir. $\lambda$ değerinin karakteristik polinomun kökü olarak kaç kez göründüğü onun $a(\lambda)$ *cebirsel katlılığıdır*. Özuzayının boyutu, yani sağladığı doğrusal bağımsız özvektör sayısı ise onun $g(\lambda)$ *geometrik katlılığıdır*.

<!--en:d92953d6-->
**Önerme.** *Bir kare matrisin her $\lambda$ özdeğeri için $1\le g(\lambda)\le a(\lambda)$ sağlanır.*

<!--en:39d7ac7d-->
**İspat.** $\mathbf A-\lambda\mathbf I$ tekil olduğundan sıfır uzayı sıfırdan farklıdır; bu da $g\ge1$ verir. Üst sınır için özuzayın bir $\mathbf v_1,\ldots,\mathbf v_g$ bazını seçelim, bunu bir $\mathbb C^n$ bazına tamamlayalım ve bu baz vektörlerini $\mathbf B$ matrisinin sütunları olarak yerleştirelim. $\mathbf A\mathbf B$ çarpımının ilk $g$ sütunu doğrudan $\lambda\mathbf v_1,\ldots,\lambda\mathbf v_g$ olduğundan bu yeni bazda matris blok üst üçgensel bir biçim alır:

<!--en:e8b175ab-->
:eqref:`eq_mdl-similar-charpoly` uyarınca bu matris $\mathbf A$ ile aynı $p$ karakteristik polinomuna sahiptir. $\lambda$ artık sabit özdeğerimizi simgelediğinden polinom değişkenini $t$ olarak yazalım. $t\mathbf I$ çıkarmak $(\lambda-t)\mathbf I_g$ ve $\mathbf Y-t\mathbf I$ köşegen bloklarıyla blok üst üçgensel yapıyı korur. Blok üst üçgensel bir matrisin determinantı köşegen bloklarının determinantlarının çarpımına eşit olduğundan (:numref:`subsec_mdl-determinant-general`), $p(t)=(\lambda-t)^g\det(\mathbf Y-t\mathbf I)$ elde ederiz. Dolayısıyla $(\lambda-t)^g$ karakteristik polinomu böler ki bu da $a\ge g$ demektir. $\blacksquare$

<!--en:3832abe5-->
Bir özdeğer kök katlılığından daha fazla bağımsız özvektör hiçbir zaman sağlayamaz, ancak daha azını sağlayabilir. Şimdi her özuzay için bir baz seçelim ve seçilen tüm vektörleri bir havuzda toplayalım. Bunlar hep birlikte bağımsızdır: bir doğrusal birleşimleri sıfıra eşitse terimleri özdeğere göre gruplayın; her grup ya sıfırdır ya da bir özvektördür ve farklı özdeğerlere ilişkin önerme her grubu sıfırlanmaya zorlar. Bu nedenle bir matris en fazla $\sum_\lambda g(\lambda)$ adet doğrusal bağımsız özvektöre sahiptir. $\mathbb C$ üzerinde cebirsel katlılıkların toplamı $n$ değerine eşittir ve her $\lambda$ için $g(\lambda)\le a(\lambda)$ geçerlidir; bu da net bir ölçüt verir: *$\mathbf A$ matrisinin özvektörleri ancak ve ancak her karmaşık $\lambda$ özdeğeri için $g(\lambda)=a(\lambda)$ sağlandığında $\mathbb C^n$ uzayını gerer*.

<!--en:510fa46a-->
Gerçel bir matrisin *gerçel* özvektörlerden oluşan bir baza sahip olabilmesi için tüm özdeğerlerinin de gerçel olması gerekir. $90^\circ$ döndürme matrisi $\mathbf R_{90}=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ bu ek koşulun neden zorunlu olduğunu gösterir: $\pm i$ özdeğerlerinin her biri $g=a=1$ sağladığından tam bir karmaşık özbaza sahiptir, ancak tek bir gerçel özvektörü bile yoktur.

<!--en:8eec5fab-->
Özdeğerler tekrarlandığında köşegenleştirilebilirlik tamamen bozulabilir. En yalın karşı örnek :numref:`subsec_mdl-composition` içindeki *kesme* matrisidir:

<!--en:414e3129-->
Karakteristik polinomu $(1-\lambda)^2$ olduğundan $\lambda=1$ özdeğerinin cebirsel katlılığı $2$'dir. Ne var ki $(\mathbf{T}-\mathbf{I})\mathbf{v}=\mathbf 0$ denklemi $\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf v=\mathbf 0$ biçimini alarak $v_2=0$ koşulunu zorlar. Özuzay yalnızca $(1,0)$ vektörünün gerdiği doğrudur; dolayısıyla geometrik katlılık $1$ olur. Bir özbaz yoktur ve kesme matrisi köşegenleştirilebilir değildir. Herhangi bir özdeğeri için $g(\lambda)<a(\lambda)$ olan matrise *kusurlu* matris denir. :numref:`fig_mdl-la-defective-shear` bu eksikliği görünür kılar: kesme dönüşümü her yatay doğruyu yüksekliğiyle orantılı olarak yana kaydırır ve yönünü koruyan orijinden geçen tek doğru olarak yatay ekseni bırakır. (Buna karşılık tekrarlanan $\lambda$ özdeğerine sahip köşegenleştirilebilir bir $2\times2$ matris her yönü koruyan $\lambda\mathbf I$ olmak zorunda kalırdı.)

<!--en:abf8defe-->
![Düzleme etki eden kusurlu kesme matrisi. Her yatay doğru yüksekliğiyle orantılı bir miktarda sağa kayarak ızgarayı eğerken $x$ ekseni (yeşil) kendi üzerine gönderilir: $\lambda=1$ ile tek özyön $\mathbf{T}\mathbf{e}_1=\mathbf{e}_1$ yönüdür. Diğer baz vektörü yatay bir bileşen kazanarak $\mathbf{T}\mathbf{e}_2=(1,1)$ olur ve ikinci bir yön korunmaz: cebirsel katlılık 2 karşısında geometrik katlılık 1.](../img/mdl-la-defective-shear.svg)

<!--en:70272054-->
Kesme matrisini yinelemek kusurluluğun matris kuvvetlerinin davranışını nasıl değiştirdiğini gösterir: $\mathbf T^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ olduğundan tek özdeğer $1$ olduğu halde $\mathbf T^k\mathbf e_2=(k,1)$ sınırsızca büyür. Salt özvektör açılımı bu doğrusal $k$ çarpanını üretemez. Bir sonraki alt konu bu çarpanın nereden geldiğini açıklar.

<!--en:1d90e9b8-->
### Jordan Normal Biçimi

<!--en:9a1af67d-->
Geometrik katlılık eksik kaldığında bir özbaz bulunmaz. Onun yerini hangi yapı alır? Kitabın devamı açısından tek bir sonuç her şeyden önemlidir: kusurlu bir özdeğer $\lambda^k$ kuvvetini $k$ cinsinden bir polinomla çarpar. Karmaşık sayılar üzerinde her kare matris, aşağıdaki *Jordan bloklarından* kurulan blok köşegen bir matrise benzerdir:

<!--en:3066d4b8-->
bunlar köşegen boyunca tek bir $\lambda$ özdeğeri ve hemen üstündeki üst köşegende $1$ değerleri taşıyan $m\times m$ boyutlu bloklardır. Bu çarpanlara ayırma, ispatsız kullandığımız *Jordan normal biçimidir* :cite:`Horn.Johnson.2012`. :eqref:`eq_mdl-similar-charpoly` uyarınca özgün matrisle aynı özdeğerlere sahiptir.

<!--en:a1e2deb3-->
Her Jordan bloğu tam olarak bir özvektör, yani kendi ilk baz vektörünü sağlar. Bu nedenle $\lambda$ özdeğerinin geometrik katlılığı $\lambda$ taşıyan blokların sayısına, cebirsel katlılığı ise bu blokların boyutları toplamına eşittir. Özel olarak bir matris ancak ve ancak her Jordan bloğu $1\times1$ boyutundaysa köşegenleştirilebilirdir. :eqref:`eq_mdl-defective-shear` içindeki $\mathbf T$ kesme matrisi tek bir $\mathbf{J}_2(1)$ bloğudur.

<!--en:0f68a56c-->
Yinelenen uygulama altında bir Jordan bloğu salt ölçeklemeden fazlasını yapar. $\mathbf{N}$ köşegenin hemen üstünde $1$ değerleri ve diğer her yerde sıfır içeren matris olmak üzere $\mathbf{J}_m(\lambda)=\lambda\mathbf{I}+\mathbf{N}$ yazalım. Geometrik olarak $\mathbf N$ her baz vektörünü bir öncekine gönderen bir kaydırma gibi davranır; dolayısıyla $\mathbf N^m=\mathbf 0$ olur (bir kuvveti sıfırlanan her matrise *nilpotent* denir). $\mathbf{I}$ ve $\mathbf{N}$ değişmeli olduğundan kuvvetleri binom teoremiyle açabiliriz. $m=2$ için ilk iki terimin ötesindeki her terim $\mathbf{N}^2=\mathbf 0$ içerir ve geriye şu kalır:

<!--en:3222bd81-->
Uzun vadede büyüme ile sönümlenme arasındaki kararı yine özdeğer verir, ancak artık $k$ cinsinden ($m\times m$ blok için $m-1$ dereceli) bir polinomla çarpılır. Kesme matrisinde olduğu gibi $|\lambda|=1$ olduğunda yinelemeler doğrusal sürüklenir. $|\lambda|$ değeri $1$'in biraz altında olduğunda ise daha şaşırtıcı bir olay yaşanır: sağ üstteki $k\lambda^{k-1}$ elemanı başlangıçta büyür, $k\approx-1/\log|\lambda|$ yakınında zirve yapar ve ancak ondan sonra sıfıra doğru sönümlenir. $\lambda=0.99$ için bu zirve $k\approx100$ civarına düşer ve eleman orada $100\cdot0.99^{99}\approx37$ değerine ulaşır. Bu öngörüyü sayısal olarak doğrulayalım.

<!--en:3cd4939b-->
$\mathbf{J}$ matrisinin her özdeğeri $0.99$ olduğu halde kuvvetlerinin normu $k=100$ noktasında yaklaşık $37$ düzeyine tırmanır ve üstel $0.99^k$ çarpanı nihayet baskın çıkana dek $k=200$ noktasında hâlâ $27$ düzeyindedir. Özdeğerler tek başına bizi bu geçici büyüme konusunda uyarmaz; bu olguya :numref:`subsec_mdl-transient-growth` içinde yeniden döneceğiz.

<!--en:fc74a323-->
Jordan blokları gerçel bir matrisin gerçel bir özbazdan yoksun kalmasının bir yolunu temsil eder: matrisin yeterince çok özvektörü yoktur. İkinci yol ise doğası bakımından oldukça farklıdır: gerçel bir matris bir düzlemi *döndürdüğü* için o düzlemde hiçbir gerçel özvektöre sahip olmayabilir.

<!--en:d56e2042-->
### Karmaşık Özdeğerler

<!--en:61406e46-->
Bir $\theta$ açısıyla düzlemsel döndürmeyi (:numref:`subsec_mdl-orthogonal-matrices`) ele alalım:

<!--en:2218bb3a-->
$\theta$ sayısı $\pi$ değerinin bir tam katı olmadığı sürece $\mathbf{R}_\theta$ sıfırdan farklı her gerçel vektörü çevirir ve geriye hiçbir gerçel özvektör bırakmaz. $\lambda^2-2\cos\theta\,\lambda+1$ karakteristik polinomu $\lambda=\cos\theta\pm i\sin\theta=e^{\pm i\theta}$ karmaşık eşlenik köklerine sahiptir. Burada $|\lambda|=1$ modülü $\mathbf{R}_\theta$ dönüşümünün uzunlukları koruduğunu yansıtırken $\pm\theta$ argümanı döndürme açısını kaydeder.

<!--en:12b2c821-->
Şimdi elemanlarında belirgin hiçbir döndürme görünmeyen, bölümün yinelenen $2\times2$ matrisine bakalım:

<!--en:4c1e32b4-->
Karakteristik polinomu $\lambda^2-4\lambda+5$ olup kökleri $\theta=\arctan\tfrac12\approx26.6^\circ$ ile $\lambda=2\pm i=\sqrt5\,e^{\pm i\theta}$ değerleridir. $2+i$ için bir özvektör bulmak üzere $\mathbf A-(2+i)\mathbf I$ matrisinin ikinci satırını okuyalım; bu satır $-w_1+(1-i)w_2=0$ verir. $w_2=1$ seçmek şunu üretir:

<!--en:4709f305-->
Döndürme bunun neresinde gizleniyor? $\lambda=a+ib$ ve $b\neq0$ olmak üzere karmaşık bir $\mathbf{A}\mathbf{w}=\lambda\mathbf{w}$ özçiftine sahip herhangi bir gerçel $\mathbf{A}$ matrisi alalım ve özvektörü $\mathbf{w}=\mathbf{u}+i\mathbf{v}$ biçiminde gerçel ve sanal kısımlarına ayıralım. $\mathbf{A}(\mathbf{u}+i\mathbf{v})=(a+ib)(\mathbf{u}+i\mathbf{v})$ çarpımını açıp gerçel ve sanal kısımları eşitlemek şunu verir:

<!--en:28826672-->
Her iki görüntü de $\operatorname{span}\{\mathbf{u},\mathbf{v}\}$ içinde kalır; dolayısıyla bu alt uzay $\mathbf{A}$ altında değişmezdir. Üstelik bu alt uzay gerçek bir iki boyutlu düzlemdir. $\mathbf u$ ve $\mathbf v$ doğrusal bağımlı olsaydı gerdikleri uzay ($\mathbf w\neq\mathbf 0$ olduğundan sıfır olmayan) kendi içine gönderilen tek bir doğru olurdu ve $\mathbf A$ bu doğru üzerinde gerçel bir $\mu$ skaleriyle çarpma olarak etki ederdi. Bu durum $\mathbf A\mathbf w=\mu\mathbf w$ eşitliğini zorlayarak $\lambda=\mu$ değerini gerçel yapar ve $b\neq0$ ile çelişirdi. $\mathbf{v}$ ve $\mathbf{u}$ vektörlerini $\mathbf{B}=[\mathbf{v}\;\;\mathbf{u}]$ matrisinin sütunları olarak yerleştirmek iki özdeşliği $\mathbf{A}\mathbf{B}=\mathbf{B}\left(\begin{smallmatrix}a & -b\\ b & \phantom{-}a\end{smallmatrix}\right)$ biçimine ya da eşdeğer olarak şu ifadeye dönüştürür:

<!--en:d6afe2c1-->
Değişmez düzleminin $(\mathbf v,\mathbf u)$ bazında $\mathbf{A}$, bir $r\mathbf R_\theta$ döndürme-ölçekleme bloğu gibi davranır: $r$ modülüyle ölçekler ve $\theta$ argümanıyla döndürür. Türetim yalnızca $\mathbf A\mathbf w=\lambda\mathbf w$ bağıntısını kullandığından bu blok, $\mathbf w$ vektörünün nasıl ölçeklendiğinden ya da fazının nasıl döndürüldüğünden bağımsızdır. Bağlantı ters yönde de çalışır: $(x,y)\in\mathbb{R}^2$ çiftini $x+iy$ karmaşık sayısıyla özdeşleştirirsek blok $(x,y)$ noktasını $(ax-by,\,bx+ay)$ noktasına gönderir ki bu da $a+ib$ ile karmaşık çarpmadan ibarettir.

<!--en:292387ad-->
Yinelenen $\mathbf A$ matrisimiz için $\mathbf B=\left(\begin{smallmatrix}-1&1\\0&1\end{smallmatrix}\right)$ ve $\sqrt5$ ile ölçekleyip $26.6^\circ$ döndüren $\mathbf B^{-1}\mathbf A\mathbf B=\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$ elde ederiz. Her adımın bir vektörü $\sqrt5\approx2.24$ çarpanıyla uzatması beklenebilir. `eig` fonksiyonunun döndürdüğü özvektörden bloğu hesaplayalım ve $\mathbf A^k(1,0)$ yinelemelerinin gerçek uzunluklarını izleyelim.

<!--en:4d4942de-->
`eig` hangi özvektörü seçerse seçsin ortaya çıkan blok $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$ olur. Buna karşın vektör uzunlukları her adımda sabit bir $2.24$ çarpanıyla *büyümez*. $(1,0)\to(1,-1)\to(-1,-4)\to(-9,-11)\to(-31,-24)$ yörüngesi boyunca adım başına norm oranları kabaca $1.4$ ile $3.5$ arasında salınır. Bunun nedeni ölçeklemenin yalnızca ortonormal olmayan $(\mathbf v,\mathbf u)$ koordinatlarında birörnek olmasıdır. Standart koordinatlara dönüldüğünde yinelemeler gerilmiş elipsler boyunca dışa doğru sarmal çizer ve kabaca her $2\pi/\theta\approx13.6$ adımda bir tam turu tamamlar. Yalnızca uzun vadeli geometrik ortalama olan $\|\mathbf A^k\mathbf x\|^{1/k}$ değeri $\sqrt5$ düzeyine yerleşir ($k=20$ adımında $2.25$ değerine ulaşır). Hareketin standart koordinatlarda katı bir döndürme ve birörnek ölçekleme olması yalnızca matrisin :numref:`subsec_mdl-normal-matrices` içinde tanımlayacağımız *normal* özelliğini taşımasıyla mümkündür.

<!--en:43b636e4-->
Gerçel bir baz dönüşümü farkına kadar her gerçel kare matris, şimdiye dek açığa çıkardığımız üç temel davranışın tek başına ya da birleşimiyle kurulur: bir doğru boyunca germe, bir Jordan bloğu içinde kesme ve bir düzlemde ölçeklemeyle birlikte döndürme. Bu ayrışım *gerçel Jordan biçimi* olarak bilinir :cite:`Horn.Johnson.2012`.

<!--en:0c27975a-->
## Simetrik Matrisler ve Karesel Biçimler

<!--en:e72e701b-->
### Spektral Teorem

<!--en:17238fe8-->
Hangi matrisler gerçel ve ortonormal bir özbazı garanti eder? Simetri, az önce karşılaştığımız her iki engeli de ortadan kaldırır: hem karmaşık özdeğerleri hem de özvektör eksikliğini dışlar. :numref:`sec_linear-algebra` içindeki simetrik $\mathbf S$ matrisi ne olduğunu açıkça gösterir. Birim özvektörleri $(1,1)/\sqrt2$ ve $(1,-1)/\sqrt2$ birbirine diktir ve şu ayrışımı verir:

<!--en:f42cda1b-->
Özvektör matrisi $\mathbf V$ ortogonal ($\mathbf V^\top\mathbf V=\mathbf I$) olduğundan, tersi doğrudan devriğine eşittir. Spektral teorem, bunun *her* gerçel simetrik matris için geçerli olduğunu garanti eder. Bu bölümün merkezî teoremidir: pozitif tanımlılık, Rayleigh bölümü ve :numref:`sec_mdl-svd-low-rank` konusunun tamamı buna dayanır.

<!--en:87c242cf-->
**Teorem (spektral teorem).** *Her gerçel simetrik $\mathbf{A}$ matrisinin gerçel özdeğerleri ve gerçel özvektörlerden oluşan ortonormal bir bazı vardır. Eşdeğer olarak,*

<!--en:aa852b09-->
*burada $\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\ldots,\lambda_n)$ gerçeldir ve $\mathbf{V}$ ortogonaldir.*

<!--en:29312ef2-->
Bunu üç adımda ispatlarız: birincisi, her özdeğer gerçeldir; ikincisi, farklı özdeğerlere karşılık gelen özvektörler birbirine diktir; üçüncüsü, tam bir ortonormal özbaz her zaman mevcuttur. Karmaşık vektörler için $\langle\mathbf x,\mathbf y\rangle=\mathbf x^*\mathbf y$ Hermite iç çarpımını kullanırız; burada $\mathbf x^*$ eşlenik devriktir (gerçel vektörlerde sıradan iç çarpıma indirgenir). Dışarıdan ödünç aldığımız tek olgu, karakteristik polinomun en az bir karmaşık kökü olduğudur (cebirin temel teoremi); bu da $\mathbb{C}$ üzerinde en az bir özçiftin varlığını güvence altına alır. (i) ve (ii) kısımlarının her biri yalnızca ikişer satır sürer; asıl iş (iii) kısmındadır.

<!--en:2231843f-->
**İspat, kısım (i): özdeğerler gerçeldir.** Şimdilik karmaşık elemanlara izin vererek $\mathbf{v}\neq\mathbf 0$ olmak üzere $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ olduğunu varsayalım. $\mathbf{A}$ gerçel ve simetrik olduğundan $\mathbf A^*=\mathbf A^\top=\mathbf A$ sağlanır ve dolayısıyla

<!--en:55fb82c3-->
$\mathbf{v}^*\mathbf{v}=\|\mathbf v\|^2>0$ olduğundan, iki tarafı bu değere bölerek $\lambda=\bar\lambda$ elde ederiz: özdeğer gerçel olmalıdır. Özvektörü de gerçel seçilebilir; çünkü $(\mathbf A-\lambda\mathbf I)\mathbf v=\mathbf 0$ gerçel homojen sistemini çözer. $\blacksquare$

<!--en:7a35d955-->
**İspat, kısım (ii): farklı özdeğerlerin özvektörleri birbirine diktir.** $\lambda\neq\mu$ olmak üzere $\mathbf{A}\mathbf{u}=\lambda\mathbf{u}$ ve $\mathbf{A}\mathbf{v}=\mu\mathbf{v}$ olsun; kısım (i) uyarınca her iki özdeğer ve her iki özvektör de gerçeldir. İç çarpımın içinde $\mathbf{A}$ matrisini karşı tarafa taşımak için $\mathbf{A}=\mathbf{A}^\top$ eşitliğini kullanırsak,

<!--en:ef744ba9-->
Böylece $(\lambda-\mu)\langle\mathbf{u},\mathbf{v}\rangle=0$ olur. $\lambda\neq\mu$ olduğundan $\langle\mathbf{u},\mathbf{v}\rangle=0$ olmak zorundadır. $\blacksquare$

<!--en:4ca5174c-->
**İspat, kısım (iii): ortonormal özbaz.** $n$ üzerinden tümevarımla ilerleriz; $n=1$ için iddia doğrudan doğrudur. $n>1$ için kısım (i), $\|\mathbf{v}_1\|=1$ koşulunu sağlayan gerçel bir $(\lambda_1,\mathbf{v}_1)$ özçifti verir. $(n-1)$ boyutlu $U=\mathbf{v}_1^{\perp}$ dik tümleyenini ele alalım. Simetri, $\mathbf{A}$ matrisinin $U$ alt uzayını yine kendi içine gönderdiğini güvence altına alır: her $\mathbf{x}\in U$ için,

<!--en:d5425b69-->
$U$ alt uzayının ortonormal bir bazını seçelim ve vektörlerini $\mathbf Q\in\mathbb R^{n\times(n-1)}$ matrisinin sütunları olarak yerleştirelim. $\mathbf A\mathbf Q$ çarpımının her sütunu $U$ içinde yer aldığından, $\mathbf A$ dönüşümünün $U$ üzerindeki kısıtlamasını temsil eden $\mathbf C=\mathbf Q^\top\mathbf A\mathbf Q$ matrisiyle $\mathbf A\mathbf Q=\mathbf Q\mathbf C$ yazabiliriz. $\mathbf C$ matrisinin simetrik olduğuna ($\mathbf C^\top=\mathbf Q^\top\mathbf A^\top\mathbf Q=\mathbf C$) ve $(n-1)\times(n-1)$ boyutunda olduğuna dikkat edin. Tümevarım hipotezi gereğince, ortogonal bir $\mathbf V'$ matrisi için $\mathbf C=\mathbf V'\boldsymbol\Lambda'\mathbf V'^\top$ olur. Şimdi $\mathbf Q\mathbf V'$ matrisinin sütunlarına bakalım: $(\mathbf Q\mathbf V')^\top\mathbf Q\mathbf V'=\mathbf V'^\top\mathbf V'=\mathbf I$ olduğundan ortonormaldirler; $U$ içinde yer aldıkları için $\mathbf v_1$ vektörüne diktirler; ayrıca $\mathbf A\mathbf Q\mathbf V'=\mathbf Q\mathbf C\mathbf V'=\mathbf Q\mathbf V'\boldsymbol\Lambda'$ sağlandığından $\mathbf A$ matrisinin özvektörleridirler. Bunları $\mathbf v_1$ vektörünün yanına eklediğimizde $\mathbf A\mathbf V=\mathbf V\boldsymbol\Lambda$ eşitliğini sağlayan ortogonal $\mathbf V=[\mathbf v_1\;\mathbf Q\mathbf V']$ matrisini elde ederiz. $\blacksquare$

<!--en:6d6fb659-->
Geometrik olarak, :eqref:`eq_mdl-spectral` bağıntısı her simetrik doğrusal dönüşümü üç temiz adıma ayırır. İlk olarak $\mathbf V^\top$, ortonormal özvektörleri koordinat eksenleriyle hizalar; bu, olası bir yansımayla birleşmiş saf bir döndürmedir (yukarıdaki $\mathbf S$ için $\det\mathbf V=-1$). Ardından $\boldsymbol\Lambda$, her koordinat eksenini kendi özdeğeri oranında gerer. Son olarak $\mathbf V$, eksenleri eski yönlerine çevirir. Böylece :numref:`fig_mdl-la-eig-ellipse` içindeki sol panelin $\mathbf S$ için resimlediği özellik, artık her simetrik matris için ispatlanmış olur.

<!--en:ae3d4ae4-->
Dikdörtgen ya da kare olsun her $\mathbf A$ matrisi, simetrik bir $\mathbf A^\top\mathbf A$ matrisi üretir. Bunun $\mathbf x^\top\mathbf A^\top\mathbf A\mathbf x=\|\mathbf A\mathbf x\|^2$ karesel biçimi hiçbir zaman negatif olamaz; şimdi bu özelliği adlandıracak, sınayacak ve kullanacağız.

<!--en:8a59a4a6-->
### Pozitif Tanımlılık

<!--en:f45197f6-->
$\mathbf{x}^\top\mathbf{A}\mathbf{x}$ karesel biçimi hiç negatif değer alabilir mi? Tek başına bu soru, bir kayıp yüzeyinin kritik noktasının minimum olup olmadığını, bir matrisin geçerli bir kovaryans matrisi olup olmadığını ve bir en küçük kareler probleminin tek çözümü bulunup bulunmadığını belirler. Simetrik bir $\mathbf{A}$ matrisi için aşağıdaki eşitsizlik sağlanıyorsa bu matrise *pozitif yarı tanımlı* denir ve $\mathbf{A}\succeq0$ biçiminde yazılır:

<!--en:3cbccb37-->
Eşitsizlik sıfırdan farklı her $\mathbf{x}$ için kesin ise matrise *pozitif tanımlı* denir ve $\mathbf{A}\succ0$ yazılır. Örneğin $\mathbf x^\top\mathbf S\mathbf x=2x_1^2+2x_1x_2+2x_2^2=x_1^2+x_2^2+(x_1+x_2)^2$ ifadesi $\mathbf x\neq\mathbf 0$ olduğunda kesin pozitiftir, dolayısıyla $\mathbf S\succ0$ olur; buna karşılık $\left(\begin{smallmatrix}1&0\\0&-1\end{smallmatrix}\right)$ matrisi $\mathbf e_2$ için $-1$ verdiğinden ne pozitif tanımlı ne de pozitif yarı tanımlıdır. Yüksek boyutlarda elle tam kareye tamamlamak hızla kullanışsızlaşır, ancak özdeğerler her simetrik matris için bu soruyu net biçimde çözer.

<!--en:159f020a-->
**Önerme (özdeğerlerden tanımlılık).** *Simetrik $\mathbf{A}$ için,*

<!--en:0dbf8bc1-->
**İspat.** Spektral teoremi uygulayarak $\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ yazalım ve uzunlukları koruyan ortogonal bir baz değişimiyle $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ özvektör koordinatlarına geçelim. Bu durumda

<!--en:fa60b274-->
Özvektör koordinatlarında karesel biçim, ağırlıkları özdeğerler olan bir ağırlıklı kareler toplamından ibarettir. Her $\lambda_i\ge0$ ise bu toplam açıkça negatif değildir. Tersine, $\mathbf{x}=\mathbf{v}_j$ koyduğumuzda $\mathbf y=\mathbf e_j$ ve $\mathbf{v}_j^\top\mathbf{A}\mathbf{v}_j=\lambda_j$ elde edilir; bu da $\lambda_j\ge0$ olmasını zorunlu kılar. $\mathbf x\neq\mathbf 0$ iken $\mathbf y\neq\mathbf 0$ olduğundan, pozitif tanımlı durum da aynı argümanla kesin eşitsizlikler üzerinden elde edilir. $\blacksquare$

<!--en:a8965fb8-->
:eqref:`eq_mdl-quadform` bağıntısını $\mathbf x=\mathbf e_1$ ile $\mathbf S$ üzerinde doğrulayalım: özkoordinatlar $\mathbf y=\mathbf V^\top\mathbf e_1=(1/\sqrt2,1/\sqrt2)$ olur ve ağırlıklı toplam $3\cdot\tfrac12+1\cdot\tfrac12=2$ değerini vererek $\mathbf e_1^\top\mathbf S\mathbf e_1=s_{11}$ ile örtüşür. Derin öğrenmede pozitif tanımlılığın karşımıza çıktığı yerlerin büyük çoğunluğunu şu üç sonuç açıklar:

<!--en:bfdc9812-->
* **Pozitif tanımlılık tersinirliği gerektirir.** $\mathbf{A}\succ0$ ve $\mathbf{A}\mathbf{x}=\mathbf 0$ ise $\mathbf{x}^\top\mathbf{A}\mathbf{x}=0$ olur; bu da $\mathbf{x}=\mathbf 0$ sonucunu zorunlu kılar.

<!--en:68167778-->
* **Gram ve kovaryans matrisleri pozitif yarı tanımlıdır.** Herhangi bir $\mathbf{X}$ matrisi için $\mathbf{x}^\top\mathbf{X}^\top\mathbf{X}\mathbf{x}=\|\mathbf{X}\mathbf{x}\|^2\ge0$ olduğundan $\mathbf X^\top\mathbf X\succeq0$ sağlanır. Kesin pozitif tanımlı olması ancak ve ancak $\mathbf{X}$ matrisinin tam sütun *kertesine* (rank) sahip olmasıyla mümkündür (böylece $\mathbf{X}\mathbf{x}=\mathbf 0$ eşitliği $\mathbf{x}=\mathbf 0$ sonucunu verir). Merkezlenmiş verilerin örneklem kovaryansı, örneklem sayısına bölünmüş bir Gram matrisi olduğundan her zaman pozitif yarı tanımlıdır.

<!--en:0919117f-->
* **Pozitif tanımlı bir Hesse matrisi kesin yerel minimumu garanti eder.** $f$ fonksiyonunun iki kez sürekli türevlenebilir olduğunu, $\nabla f(\mathbf x^*)=\mathbf 0$ sağlandığını ve $\nabla^2 f(\mathbf x^*)$ Hesse matrisinin (ikinci kısmi türevlerden oluşan simetrik matrisin) pozitif tanımlı olduğunu varsayalım. Herhangi bir küçük $\boldsymbol\delta$ adımı için ikinci mertebe Taylor açılımı (:numref:`subsec_mdl-second-order-taylor`), $f(\mathbf x^*+\boldsymbol\delta)=f(\mathbf x^*)+\tfrac12\boldsymbol\delta^\top\nabla^2 f(\mathbf x^*)\boldsymbol\delta+o(\|\boldsymbol\delta\|^2)$ biçimindedir. :eqref:`eq_mdl-quadform` uyarınca karesel terim en az $\tfrac12\lambda_{\min}\|\boldsymbol\delta\|^2>0$ olduğundan $\mathbf x^*$ kesin bir yerel minimumdur. Bu koşulun gerekli değil yeterli olduğuna dikkat edin: $f(x)=x^4$ fonksiyonunun $0$ noktasındaki ikinci türevi $0$ olduğu hâlde orada kesin bir minimumu vardır.

<!--en:c565d01d-->
Pozitif tanımlılığın hızlı bir algoritmik testi de vardır; bu, *Cholesky ayrışımıdır*: $\mathbf{A}\succ0$ olması ancak ve ancak köşegen elemanları pozitif olan bir alt üçgensel $\mathbf{L}$ matrisi için $\mathbf{A}=\mathbf{L}\mathbf{L}^\top$ yazılabilmesiyle mümkündür. Bir yön açıktır: böyle bir $\mathbf{L}$ tersinirdir, dolayısıyla sıfırdan farklı her $\mathbf{x}$ için $\mathbf{x}^\top\mathbf{A}\mathbf{x}=\|\mathbf{L}^\top\mathbf{x}\|^2>0$ olur. Cholesky ayrışımını denemek, pozitif tanımlılığı sınamanın standart sayısal yoludur ve tüm özdeğerleri hesaplamaktan çok daha ucuzdur. Üstelik aynı $\mathbf{L}$ çarpanı, bağımsız standart Gauss örneklemleri $\mathbf z$ vektörünü kovaryansı $\mathbf L\mathbf L^\top=\mathbf A$ olan $\mathbf L\mathbf z$ örneklemlerine dönüştürür.

<!--en:11c70960-->
Geometrik olarak özdeğerlerin işaretleri, $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ yüzeyinin biçimini belirler (:numref:`fig_mdl-la-psd`): tüm özdeğerler pozitif olduğunda bir çanak, sıfır özdeğerli herhangi bir doğrultu boyunca düz uzanan bir oluk ve işaretler karışık olduğunda bir eyer yüzeyi oluşur.

<!--en:0c0093ad-->
![Üç köşegen matris için $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ karesel biçim yüzeyi, şeklini özdeğer işaretlerinden alır: tüm $\lambda_i>0$ olduğunda çanak (pozitif tanımlı), bir $\lambda_i=0$ olduğunda oluk (pozitif yarı tanımlı) ve karışık işaretlerde eyer (işareti belirsiz).](../img/mdl-la-psd.svg)

<!--en:25f08722-->
Gram matrislerine ilişkin kerte koşulunu doğrudan özdeğerlerinde görebiliriz. Aşağıda, $\mathbf X^\top\mathbf X$ çarpımının pozitif tanımlı olması gereken bağımsız sütunlu uzun bir $\mathbf{X}$ matrisini, ikinci sütunu birincisinin iki katı olan ve sıfır özdeğerli pozitif yarı tanımlı bir matris vermesi gereken başka bir matrisle karşılaştırıyoruz.

<!--en:c1ef47ea-->
Tam kerteli durumda her iki özdeğer de kesin pozitiftir. Doğrusal bağımlı durumda ise özdeğerlerden biri sıfıra düşer: karesel biçim, tam da $\mathbf X$ matrisinin sıfıra gönderdiği $(2,-1)$ doğrultusu boyunca sıfırlanır.

<!--en:9b214841-->
### Rayleigh Bölümü

<!--en:9880eb1d-->
:eqref:`eq_mdl-quadform` özdeşliği işaret sınamaktan fazlasını yapar: en büyük ve en küçük özdeğerleri optimizasyon problemlerinin çözümlerine dönüştürür. Simetrik bir $\mathbf{A}$ matrisi için *Rayleigh bölümünü* şöyle tanımlayalım:

<!--en:e0393cc2-->
Bu ifade birim uzunluk karesi başına karesel biçimi ölçer ve $\mathbf{x}$ bir özvektör olduğunda $R(\mathbf{x})$ doğrudan ilgili özdeğere eşit olur. Bu alt bölüm boyunca özdeğerleri büyüklüklerine göre değil, işaretli değerlerine göre $\lambda_1\ge\cdots\ge\lambda_n$ biçiminde sıralıyoruz.

<!--en:b3fc5281-->
**Önerme (Rayleigh).** *Özdeğerleri $\lambda_1\ge\cdots\ge\lambda_n$ olan simetrik $\mathbf{A}$ için,*

<!--en:5bc1af9b-->
*ve maksimum ile minimum değerlere karşılık gelen özvektörlerde ulaşılır.*

<!--en:0b420877-->
**İspat.** $\mathbf{x}$ vektörünü yeniden ölçeklemek $R(\mathbf{x})$ değerini değiştirmez; bu nedenle dikkatimizi birim vektörlerle sınırlayabiliriz. $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ dönüşümü normu korur ($\|\mathbf y\|=\|\mathbf x\|=1$) ve :eqref:`eq_mdl-quadform` ifadesini $R(\mathbf x)=\sum_i\lambda_i y_i^2$ şekline sokar. Bu, toplamı $1$ olan negatif olmayan $y_i^2$ ağırlıklarıyla özdeğerlerin ağırlıklı ortalamasıdır. Her ortalama kendi en küçük ve en büyük değerleri arasında yer aldığından $\lambda_n\le R(\mathbf x)\le\lambda_1$ olur. Tüm ağırlığı tek bir koordinata, yani $\mathbf x=\mathbf v_1$ veya $\mathbf x=\mathbf v_n$ seçimine vermek bu iki sınıra ulaşır. $\blacksquare$

<!--en:34f6061a-->
Çalıştığımız simetrik $\mathbf S$ matrisi için bu sonuç, $R(\mathbf x)$ değerinin $[1,3]$ aralığında değiştiğini, $45^\circ$ açısındaki özvektör boyunca zirve yaptığını ve $135^\circ$ açısındaki özvektör boyunca minimuma indiğini gösterir. Aradaki her doğrultu, $1$ ve $3$ özdeğerlerini özkoordinatlarının kareleriyle orantılı olarak harmanlar.

<!--en:9fcb735f-->
Alt uzaylar üzerinde maksimizasyon yapmak aradaki tüm özdeğerleri de geri kazandırır: *Courant–Fischer teoremi*, $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$ olduğunu, yani tüm $j$ boyutlu $U$ alt uzayları üzerinden garanti edilen en yüksek Rayleigh bölümünü verdiğini ifade eder (Alıştırma :exref:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy` (d) şıkkı ispat boyunca size yol gösterir).

<!--en:77548198-->
Uç özdeğerlerin iki uygulaması bu kitap boyunca tekrar tekrar karşımıza çıkar. Birincisi, herhangi bir $\mathbf A$ matrisi için $\mathbf A^\top\mathbf A$ çarpımının en büyük Rayleigh bölümü $\max_{\mathbf x\neq\mathbf 0}\|\mathbf A\mathbf x\|^2/\|\mathbf x\|^2$ değeridir; bu da $\mathbf A$ matrisinin bir vektörü esnetebileceği en büyük çarpanın karesidir. İkincisi, $\mathbf A\succ0$ olmak üzere dışbükey karesel $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf A\mathbf x$ fonksiyonu üzerinde güncellemesi $\mathbf x\leftarrow(\mathbf I-\eta\mathbf A)\mathbf x$ olan gradyan inişini ele alalım. :eqref:`eq_mdl-eig-power-expansion` uyarınca her özkoordinat her adımda $1-\eta\lambda_i$ ile çarpılır; dolayısıyla yinelemenin her başlangıç noktasından yakınsaması ancak ve ancak tüm $i$ değerleri için $|1-\eta\lambda_i|<1$, yani $0<\eta<2/\lambda_{\max}$ olmasıyla mümkündür. Böylece en büyük özdeğer adım büyüklüğüne üst sınır koyar (:numref:`sec_mdl-gradient-based-optimization` içindeki $L$ düzgünlük sabitidir) ve $\eta\le1/\lambda_{\max}$ adım büyüklükleri için en küçük özdeğer en yavaş daralma hızı olan $1-\eta\lambda_{\min}$ oranını belirler. Bunların $\lambda_{\max}/\lambda_{\min}$ oranı $\mathbf A$ matrisinin koşul sayısıdır; :numref:`subsec_mdl-condition-number` bunu keyfi matrislere genelleştirir.

<!--en:5f778ebe-->
### Örneklem Kovaryansı ve Marchenko–Pastur Yasası

<!--en:1a59b3bd-->
Yüksek boyutlu verilerde yapı ararken örneklem kovaryans matrisinin en büyük özdeğerlerini inceleriz. Ancak hangi özdeğerlerin gerçekten büyük olduğuna karar verebilmek için önce bir referans çizgisine ihtiyacımız vardır: veriler hiçbir yapı içermediğinde özdeğerler nasıl görünür? Ortalaması $0$ ve varyansı $1$ olan bağımsız koordinatlara sahip (dolayısıyla gerçek kovaryansı $\mathbf I$ olan) $d$ boyutlu saf gürültüden $n$ örnek çektiğimizi ve bunları $\mathbf X\in\mathbb R^{n\times d}$ matrisinin satırları olarak üst üste dizdiğimizi varsayalım. $\mathbf C=\tfrac1n\mathbf X^\top\mathbf X$ örneklem kovaryansının özdeğerleri $1$ civarında kümelenir mi? Herhangi bir $\mathbf w$ birim vektörü için $\mathbf w^\top\mathbf C\mathbf w$ Rayleigh bölümü, verilerin $\mathbf w$ üzerine izdüşümünün örneklem varyansıdır. Dolayısıyla $\mathbf C$ matrisinin uç özdeğerleri, değişkenliği en yüksek ve en düşük doğrultular boyunca ölçülen örneklem varyanslarıdır; yani temel bileşenler analizinin yapı olarak yorumladığı büyüklüklerin ta kendisidir (:numref:`subsec_mdl-pca`).

<!--en:7d4bb3e7-->
Şaşırtıcı biçimde özdeğerler $1$ civarında *kümelenmez*. $c=d/n\le1$ *en-boy oranını* sabit tutarak $d,n\to\infty$ limitini alalım. Bu durumda $\mathbf C$ matrisinin özdeğer histogramı, şu aralık üzerinde desteklenen deterministik bir yoğunluğa yakınsar:

<!--en:76069afe-->
Bu aralık *Marchenko–Pastur yığını* :cite:`Marchenko.Pastur.1967` olarak bilinir ve gürültünün sonlu bir dördüncü momenti olduğu sürece uç özdeğerler tam olarak bu aralığın sınırlarına yakınsar. $c>1$ olduğunda $\mathbf C$ matrisinin kertesi en fazla $n<d$ olur; dolayısıyla bu yığına ek olarak en az $d-n$ özdeğer özdeş olarak sıfırdır. Boyut başına dört örnek düştüğünde bile ($c=1/4$), saf gürültü özdeğerleri $[0.25,2.25]$ aralığının tamamına yayılır: en gürültülü rastgele doğrultu boyunca örneklem varyansı gerçek varyansın iki katından fazlayken, en sakin doğrultu boyunca yalnızca dörtte biridir. $n=4000$ ve $d=1000$ değerlerinde bu asimptotik limit şimdiden çarpıcı biçimde isabetlidir. Bunu test edelim.

<!--en:96dd23cd-->
Her çalıştırmada en küçük ve en büyük özdeğerler, öngörülen $0.25$ ve $2.25$ sınırlarının yüzde birkaç yakınında yer alır. Bu yığının içine düşen herhangi bir özdeğer saf gürültüden ayırt edilemez; yalnızca üst sınırın belirgin biçimde üzerine çıkan bir özdeğer gerçek bir yapının kanıtını sunar. Alıştırma :exref:`ex_mdl-eigendecomposition-spiked-covariance`, bir sinyalin özdeğerinin yığından kurtulabilmesi için ne kadar güçlü olması gerektiğini inceler.

<!--en:293d28b6-->
Bu bölüm boyunca iki şeyi hazır kabul ettik: bir matrisin özdeğerlerini fiilen hesaplayabildiğimizi ve bu özdeğerlerin matris kuvvetlerinin çok sayıda adımdan sonra olduğu kadar birkaç adımdan sonra da ne yaptığını bize söylediğini. Büyük matrisler ve simetriden uzak matrisler için bu iki varsayımın hiçbiri güvenli değildir. :numref:`sec_mdl-spectra-in-practice` her iki konuyu da ele alır.

<!--en:30ac03ff-->
## Özet

<!--en:fbf997b0-->
Özvektör koordinatlarında köşegenleştirilebilir bir matris bir skalerler listesi gibi davranır ($\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$); bu özellik Markov zincirlerindeki, derin doğrusal ağlardaki ve karesel fonksiyonlar üzerindeki gradyan inişindeki ardışık uygulamaları açıklar. $\mathbb C$ üzerinde tam bir özbazın varlığı, ancak ve ancak her özdeğerin geometrik katlılığının cebirsel katlılığına eşit olmasıyla mümkündür; aksi takdirde Jordan blokları $k$ cinsinden geçici büyümeye yol açabilen polinom çarpanları ekler, eşlenik karmaşık çiftler ise değişmez bir düzlemde döndürme ve ölçeklemeye karşılık gelir. Gerçel simetrik matrisler bu iki tuzaktan da muaftır: her zaman gerçel özdeğerlere ve ortonormal bir özbaza sahiptirler. Karesel biçimleri ağırlıklı kareler toplamına dönüşür; böylece özdeğer işaretleri pozitif tanımlılığı belirler ve uç özdeğerler Rayleigh bölümünün uç değerlerini verir. Son olarak, saf gürültülü bir örneklem kovaryansının özdeğerleri Marchenko–Pastur aralığına yayılır; yani yalnızca yığının üst sınırını aşan özdeğerler gerçek bir yapıya işaret eder.

<!--en:2294243a-->
## Alıştırmalar

<!--en:bd59a684-->
1. **İz, determinant ve tanımlılık.** :eqref:`eq_mdl-det-eig` ve :eqref:`eq_mdl-tr-eig` özdeşlikleri, $2\times2$ boyutlu bir matrisin her iki özdeğerini toplamları ve çarpımları aracılığıyla sabitler.
    1. Karakteristik polinomu kurmadan, yalnızca iz ve determinantını kullanarak $\left(\begin{smallmatrix}4&1\\1&4\end{smallmatrix}\right)$ matrisinin özdeğerlerini bulun. Ardından özvektörlerini bulun. İzi $5/4$ ve determinantı $1/4$ olan gezgin matrisi $\mathbf P$ için de aynı işlemleri yapın.
    1. Simetrik bir $2\times2$ matrisin pozitif tanımlı olmasının ancak ve ancak hem izinin hem de determinantının pozitif olmasıyla mümkün olduğunu gösterin. İz ve determinant üzerindeki hangi işaret koşulları pozitif yarı tanımlılığı karakterize eder?
    1. $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$, $\left(\begin{smallmatrix}1&2\\2&1\end{smallmatrix}\right)$ ve $\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$ matrislerinin her biri, karesel $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ fonksiyonunun $\mathbf{0}$ kritik noktasındaki Hesse matrisidir. Her bir $f$ için orijinin kesin minimum mu, kesin olmayan bir minimum mu, yoksa bir eyer noktası mı olduğuna karar vermek üzere (b) şıkkını kullanın. Eyer noktası için $f$ değerinin azaldığı bir doğrultu belirtin.
    1. $\left(\begin{smallmatrix}a&b\\b&c\end{smallmatrix}\right)$ matrisinin $\mathbf{L}$ Cholesky çarpanının köşegen elemanlarının $\sqrt a$ ve $\sqrt{(ac-b^2)/a}$ olduğunu gösterin. Pozitif köşegenli bir çarpanın var olma koşulları neden (b) şıkkındaki testle çakışır?
   :exlabel:`ex_mdl-eigendecomposition-trace-determinant`

<!--en:3db8ce94-->
1. **Kerte ve sıfır özdeğerler.** Bu bölüm, köşegenleştirilebilir bir matrisin kertesinin katlılıklarıyla birlikte sayılan sıfırdan farklı özdeğerlerinin sayısına eşit olduğunu gösterir.
    1. $\mathbf{N}=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ matrisinin kertesini ve özdeğerlerini bulun. Köşegenleştirilebilir matrislere ilişkin argümanın hangi adımı $\mathbf{N}$ için geçersiz kalır?
    1. $n\times n$ boyutlu bir $\mathbf{A}$ matrisinin $0$ özdeğerinin geometrik katlılığı $g_0$ olsun ($0$ bir özdeğer değilse $g_0=0$ alın). Her kare matris için $\operatorname{rank}\mathbf{A}=n-g_0$ olduğunu gösterin. Buradan kertenin, cebirsel katlılığıyla sayılan sıfırdan farklı özdeğer sayısından en az o kadar büyük olduğu ve eşitliğin ancak ve ancak $0$ özdeğeri kusurlu değilse sağlandığı sonucunu çıkarın.
    1. Bir matrisin *tekil değerleri*, pozitif yarı tanımlı $\mathbf A^\top\mathbf A$ matrisinin özdeğerlerinin karekökleri olan $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ değerleridir. $\mathbf{N}$ matrisinin ve :numref:`subsec_mdl-jordan` içindeki $\mathbf{J}_m(0)$ Jordan bloğunun tekil değerlerini bulun. Sıfırdan farklı tekil değerlerin sayısını kerteyle ve sıfırdan farklı özdeğerlerin sayısıyla karşılaştırın.
   :exlabel:`ex_mdl-eigendecomposition-rank-zero-eigenvalues`

<!--en:5aa1e4c1-->
1. **Merkezleme matrisi.** $\mathbf{1}\in\mathbb{R}^n$ tüm elemanları bir olan vektör ve $\mathbf{H}=\mathbf{I}-\tfrac1n\mathbf{1}\mathbf{1}^\top$ olsun.
    1. $\mathbf{x}^\top(n\mathbf{I}-\mathbf{1}\mathbf{1}^\top)\mathbf{x}$ ifadesini $x_i-x_j$ farklarının kareleri toplamı olarak yazarak $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ matrisinin pozitif yarı tanımlı olduğunu gösterin. Ardından $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ matrisinin tüm özdeğerlerini ve özvektörlerini bulun.
    1. $\mathbf{H}$ matrisinin simetrik olduğunu ve $\mathbf{H}^2=\mathbf{H}$ sağladığını gösterin; (a) şıkkından yararlanarak özdeğerlerini ve kertesini türetin.
    1. $\mathbf{X}\in\mathbb{R}^{n\times d}$ matrisinin satırları $n$ örnek olsun. Her satırdan örneklem ortalamasını çıkarmak $\mathbf{H}\mathbf{X}$ çarpımını verir; böylece örneklem kovaryansı $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{H}\mathbf{X}$ olur. $\mathbf{C}\succeq0$ ve $\operatorname{rank}\mathbf{C}\le n-1$ olduğunu gösterin. $256$ örnekten oluşan bir mini yığından hesaplanan $512$ boyutlu gömmelerin örneklem kovaryansının en az kaç sıfır özdeğeri vardır? Bu, :numref:`subsec_mdl-sample-covariance-mp` içindeki $c=d/n>1$ durumudur. Bu durum $\mathbf{C}$ üzerinde hangi işlemleri imkânsız kılar?

   *Gilbert Strang, [MIT 18.065 Problem Sets](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/cd4c57b7e61b8ca9fdd3511a30aca052_MIT18_065S18PSets.pdf), Ders 13 Problemleri, Problem 4 kaynağından uyarlanmıştır.*
   :exlabel:`ex_mdl-eigendecomposition-centering-matrix`

<!--en:be95b9c1-->
1. [code] **Hesaplanan özdeğerlerin doğruluğu.** ● `np.linalg.eigvals` arkasındaki algoritma geriye doğru kararlıdır: $\|\mathbf{E}\|_2$ büyüklüğü $\epsilon_{\textrm{mach}}\|\mathbf{A}\|_2$ mertebesinde olan bir $\mathbf{A}+\mathbf{E}$ matrisinin tam özdeğerlerini döndürür; burada çift hassasiyette $\epsilon_{\textrm{mach}}\approx2.2\times10^{-16}$ düzeyindedir :cite:`Golub.Van-Loan.1996`. Küçük bir sarsım, kusurlu bir özdeğeri $\varepsilon$ sayısının kesirli bir kuvveti kadar kaydırabilir.
    1. $\mathbf{e}_1,\ldots,\mathbf{e}_m$ standart baz vektörleri olsun. Jordan bloğunun sol alt köşesine $\varepsilon$ yerleştiren $\mathbf{J}_m(\lambda)+\varepsilon\,\mathbf{e}_m\mathbf{e}_1^\top$ matrisinin özdeğerlerinin, $\omega$ birliğin $m$. dereceden kökleri üzerinde değişmek üzere $\lambda+\varepsilon^{1/m}\omega$ olduğunu gösterin.
    1. $m=1,\ldots,4$ için bir Gauss matrisinin QR ayrışımından alınan ortogonal $\mathbf{Q}$ ile $\mathbf{Q}\mathbf{J}_m(2)\mathbf{Q}^\top$ matrisini oluşturun ve hesaplanan $\hat\lambda_i$ özdeğerleri için $20$ çekiliş üzerinden $\max_i|\hat\lambda_i-2|$ ortancasını kaydedin. Sonucu $\epsilon_{\textrm{mach}}^{1/m}$ ile karşılaştırın. Aynı deneyi simetrik $\mathbf{Q}(2\mathbf{I})\mathbf{Q}^\top$ matrisiyle tekrarlayın.
    1. $\mathbf{A}$ ve $\mathbf{E}$ simetrik olsun. :numref:`subsec_mdl-rayleigh` içindeki Rayleigh önermesini kullanarak $\lambda_{\max}(\mathbf{A}+\mathbf{E})\le\lambda_{\max}(\mathbf{A})+\|\mathbf{E}\|_2$ ve $\lambda_{\min}(\mathbf{A}+\mathbf{E})\ge\lambda_{\min}(\mathbf{A})-\|\mathbf{E}\|_2$ olduğunu gösterin. Bu sonuç (b) şıkkındaki simetrik durumu nasıl açıklar?
    1. $\lambda_1\ge\cdots\ge\lambda_n$ özdeğerli simetrik $\mathbf A$ için $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$ Courant–Fischer teoremini ispatlayın. Üst sınır için $U$ alt uzayını boyutu $n-j+1$ olan $\operatorname{span}(\mathbf v_j,\ldots,\mathbf v_n)$ ile kesiştirin (kesişim en az bir doğrudur); alt sınır için $U=\operatorname{span}(\mathbf v_1,\ldots,\mathbf v_j)$ alın. Buradan her $j$ için (c) şıkkını tüm özdeğerlere genişleten $|\lambda_j(\mathbf A+\mathbf E)-\lambda_j(\mathbf A)|\le\|\mathbf E\|_2$ Weyl eşitsizliğini türetin.
   :exlabel:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`

<!--en:cb98fd12-->
1. [code] **Yığının üzerindeki sivri uçlar.** ● :numref:`subsec_mdl-sample-covariance-mp`, Marchenko–Pastur yığınını saf gürültü özdeğerlerinin aralığı olarak ele alır. Verilerin tek bir gerçek doğrultu içerdiğini varsayalım: $n$ örneğin koordinatları varyansı $1+\beta$ olan ilk koordinat dışında varyansı $1$ olan bağımsız Gauss değişkenleridir. $c=d/n$ sabitken $n\to\infty$ durumunda :citet:`Baik.Silverstein.2006`, $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{X}$ matrisinin en büyük özdeğerinin şu değere yakınsadığını gösterir:

   $$
   \lambda_{\max}\to\begin{cases}(1+\sqrt c)^2, & \beta\le\sqrt c,\\
   (1+\beta)\left(1+c/\beta\right), & \beta>\sqrt c.\end{cases}
   $$

    1. $n=2000$ ve $d=500$ için $\beta\in\{0,0.3,0.5,0.7,1,2\}$ değerlerinde beş çekilişin ortalamasını alarak $\mathbf{C}$ matrisinin en büyük özdeğerini hesaplayın ve kuramsal öngörüyle karşılaştırın.
    1. $d=500$ ve $\beta=0.4$ değerlerini sabitleyin. En büyük özdeğerin yığından ayrıldığı eşik $n$ örneklem büyüklüğünü bulmak için formülü kullanın. Ardından örnek sayısını $n\in\{500,1000,2000,4000,8000\}$ değerleri boyunca artırın ve en büyük özdeğeri yığın sınırı, kuramsal öngörü ve aynı $n$ değerinde $\beta=0$ için elde edilen en büyük özdeğer ile karşılaştırın. $n=4000$ noktasında ayrışmayı görmek neden zordur?
    1. Bir uygulayıcı yalnızca özdeğerleri yığın sınırını aşan temel bileşenleri tutuyor. $c=1/4$ durumunda bir doğrultunun tutulabilmesi için varyansı ne kadar büyük olmalıdır? Varyansı diğerlerini $10\%$ oranında aşan bir doğrultuyu saptamak için boyut başına kaç örnek gerekir?
   :exlabel:`ex_mdl-eigendecomposition-spiked-covariance`

<!--en:74216e99-->
[Tartışmalar](https://d2l.discourse.group/t/411)

<!--en:91071da4-->
[Tartışmalar](https://d2l.discourse.group/t/1086)

<!--en:d25e7816-->
[Tartışmalar](https://d2l.discourse.group/t/1087)

<!--en:d25e7816-2-->
[Tartışmalar](https://d2l.discourse.group/t/1087)

<!--en:0ad021f7-->
Özayrışımlar<br>**özvektörler · köşegenleştirme ve matris kuvvetleri · kusurlu ve karmaşık spektrumlar · spektral teorem · ikinci dereceden biçimler**

<!--en:07e092c7-->
::: {.slide title="Yinelenen Matris Uygulaması: P⁵⁰ Nereye Ulaşır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:51515f10-->
- **Makine öğrenmesinde yinelenen doğrusal dönüşümler:** Derin doğrusal ağlar $\mathbf{W}^{50}\mathbf{x}$ uygular, ikinci dereceden bir amaç üzerinde gradyan inişi hataları $(\mathbf{I} - \eta\mathbf{H})^k$ ile günceller ve Markov zincirleri $\mathbf{p}_{k+1} = \mathbf{P}\mathbf{p}_k$ geçiş matrislerini yineler.

<!--en:b931c8b8-->
- **İki sayfalı rastgele gezgin:** Sayfa 1'den her biri $1/2$ olasılıkla sayfa 1 veya 2'ye tıklayın; sayfa 2'den $1/4$ olasılıkla 1'e dönün veya $3/4$ olasılıkla kalın:
  $$\mathbf{P} = \begin{bmatrix}1/2 & 1/4 \\ 1/2 & 3/4\end{bmatrix}$$

<!--en:a5bc4ceb-->
- **Hızlı yerleşme:** $\mathbf{p}_0 = (1, 0)$ noktasından başlayan yinelemeler $(0.5, 0.5)$ $\to$ $(0.375, 0.625)$ $\to$ $(0.344, 0.656)$ biçiminde ilerler. Özvektörler hem limiti hem de tam yakınsama hızını açıklar.

<!--en:d1b9821f-->
::: {.slide title="Özvektörler: Bir Matrisin Yalnızca Gerdiği Yönler"}

<!--en:55623f5d-->
[Temel Tanım]{.kicker}

<!--en:16d1c86a-->
- **Özçift denklemi ($\mathbf{v} \neq \mathbf{0}$):** $\mathbf{A}$ matrisi $\mathbf{v}$ üzerine salt skaler çarpma olarak etki ediyorsa sıfırdan farklı $\mathbf{v}$ vektörü, $\mathbf{A}$ matrisinin $\lambda$ *özdeğerli* bir *özvektörüdür*:
  $$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$$

<!--en:5700a82a-->
- **Gezgin matrisinin özçiftleri:** $\mathbf{P}(1, 2) = 1\cdot(1, 2)$ (durağan yön, $\lambda_1 = 1$) ve $\mathbf{P}(1, -1) = \tfrac{1}{4}(1, -1)$ (sönümlenen hata yönü, $\lambda_2 = 1/4$).

<!--en:66b1f7ef-->
- **Döndürülmeyen ve en çok gerilen eksenler:** Özvektörler *döndürülmeyen* yönleri işaretler; simetrik matrislerde dönüştürülmüş birim çemberin elips eksenleriyle hizalanırken genel matrislerde hizalanmaz.

<!--en:fc67d781-->
::: {.slide title="det(A − λI) = 0 ile Özdeğerlerin Bulunması"}

<!--en:a7d96a6e-->
[Karakteristik Polinom]{.kicker}

<!--en:9220199f-->
- **Tekillik koşulu:** $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ eşitliğini $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}$ olarak yeniden yazmak, sıfırdan farklı bir $\mathbf{v}$ özvektörünün ancak ve ancak $\mathbf{A} - \lambda\mathbf{I}$ tekil olduğunda var olduğunu gösterir:
  $$p(\lambda) = \det(\mathbf{A} - \lambda\mathbf{I}) = 0$$

<!--en:9ed3f91b-->
- **Çözümlü $2 \times 2$ gezgin matrisi:** $\det(\mathbf{P} - \lambda\mathbf{I}) = (\tfrac{1}{2}-\lambda)(\tfrac{3}{4}-\lambda) - \tfrac{1}{8} = \lambda^2 - \tfrac{5}{4}\lambda + \tfrac{1}{4} = (\lambda - 1)(\lambda - \tfrac{1}{4})$ olup $\lambda_1 = 1$ ve $\lambda_2 = 1/4$ köklerini verir.

<!--en:7a873051-->
- **Özuzayların çözümü:** $(\mathbf{P} - \mathbf{I})\mathbf{v} = \mathbf{0}$ içinde $\lambda_1 = 1$ koymak $-\tfrac{1}{2}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_1 = (1, 2)$ verirken $\lambda_2 = 1/4$ koymak $\tfrac{1}{4}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_2 = (1, -1)$ verir.

<!--en:5c8470bc-->
::: {.slide title="Kütüphaneler Uygulamada Özdeğerleri Nasıl Hesaplar?"}

<!--en:6b28b2b8-->
[Sayısal Özdeğer Çözücüleri]{.kicker}

<!--en:dc9d14ac-->
- **$p(\lambda) = 0$ denklemini hiçbir zaman doğrudan çözmeyin:** $n \ge 5$ için kök işaretli kapalı biçimli formül yoktur ve polinom kökleri katsayı yuvarlama hatalarına karşı yıkıcı derecede duyarlıdır.

<!--en:827cdce7-->
- **Yinelemeli ortogonal benzerlik (QR / Schur):** Çözücüler özdeğerleri korurken köşegen dışı elemanları sıfıra sürmek üzere $\mathbf{A}_{k+1} = \mathbf{Q}_k^\top\mathbf{A}_k\mathbf{Q}_k$ uygular.

<!--en:b023b24c-->
- **Üçgensel okuma:** Matris üst üçgensel hale geldiğinde $\det(\mathbf{U} - \lambda\mathbf{I}) = \prod_i (u_{ii} - \lambda)$ tüm özdeğerleri köşegen üzerinde sergiler.

<!--en:91f67ff8-->
::: {.slide title="Köşegenleştirme Matris Kuvvetlerini Skalerlere Dönüştürür"}

<!--en:68039e91-->
[Köşegenleştirme]{.kicker}

<!--en:75bae96a-->
- **Özbaz çarpanlara ayırması ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$):** $n$ bağımsız özvektörü $\mathbf{V}$ sütunlarına yerleştirmek $\mathbf{A}\mathbf{V} = \mathbf{V}\boldsymbol{\Lambda}$ eşitliğini verir.

<!--en:b4aabba2-->
- **Sadeleşen kuvvetler:** $\mathbf{A}^k = \mathbf{V}\boldsymbol{\Lambda}^k\mathbf{V}^{-1}$ çarpımında içteki $\mathbf{V}^{-1}\mathbf{V} = \mathbf{I}$ çiftleri sadeleşir; böylece ($\mathbf{c} = \mathbf{V}^{-1}\mathbf{x}$ olmak üzere) $\mathbf{A}^k\mathbf{x} = \sum_{i=1}^n c_i\lambda_i^k\mathbf{v}_i$ elde edilir.

<!--en:c67927b8-->
- **Gezgin kapalı biçimi:** Hata her tıklamada $4$ sayısına bölünürken $\mathbf{p}_k = \tfrac{1}{3}(1, 2) + \tfrac{2}{3}(\tfrac{1}{4})^k(1, -1) \to (1/3, 2/3)$ olur.

<!--en:dd43fd2c-->
::: {.slide title="Kapalı Biçimli Öz-Açılımın Doğrulanması"}

<!--en:5efedb90-->
[Kodda Köşegenleştirme]{.kicker}

<!--en:4b09123a-->
Elli matris çarpımı $\mathbf{P}^{50}\mathbf{p}_0$ ile skaler kuvvet formülü $\sum_i c_i \lambda_i^{50}\mathbf{v}_i$ makine hassasiyetine kadar örtüşür ve ardışık hatalar her adımda $4$ sayısına bölünür:

<!--en:e940118e-->
**Genel matris fonksiyonları:** Bire bir aynı özbaz reçetesi (tüm $\lambda_i \neq 0$ olduğunda) $\mathbf{A}^{-1} = \mathbf{V}\boldsymbol{\Lambda}^{-1}\mathbf{V}^{-1}$ matris terslerini ve sürekli zamanlı $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ diferansiyel denklemleri için $e^{\mathbf{A}t} = \mathbf{V}e^{\boldsymbol{\Lambda}t}\mathbf{V}^{-1}$ matris üstellerini tanımlar.

<!--en:e9430aeb-->
::: {.slide title="Benzerlik Değişmezleri: İz ve Determinant"}

<!--en:4aaadf4b-->
[Benzerlik ve Değişmezler]{.kicker}

<!--en:df7b6c5b-->
- **Bazdan bağımsızlık:** Benzer $\mathbf{A}' = \mathbf{B}\mathbf{A}\mathbf{B}^{-1}$ matrisleri bire bir aynı $\det(\mathbf{A} - \lambda\mathbf{I}) = \prod_{i=1}^n (\lambda_i - \lambda)$ karakteristik polinomunu paylaşır.

<!--en:a9366444-->
- **İz ve determinant özdeşlikleri:** $\operatorname{tr}\mathbf{A} = \sum_{i=1}^n \lambda_i$ ve $\det\mathbf{A} = \prod_{i=1}^n \lambda_i$ bağıntıları her kare matris için geçerlidir.

<!--en:4ec40e25-->
- **$2 \times 2$ kısayolu:** $p(\lambda) = \lambda^2 - (\operatorname{tr}\mathbf{A})\lambda + \det\mathbf{A} = 0$.

<!--en:57c0eb7c-->
::: {.slide title="Farklı Özdeğerler Bağımsızlığı Garanti Eder"}

<!--en:9852fda4-->
[Katlılık ve Köşegenleştirilebilirlik]{.kicker}

<!--en:7aac4cfe-->
- **Farklı özdeğerler $\implies$ bağımsız özvektörler:** $\mathbf{A} - \lambda_m\mathbf{I}$ uygulayarak kurulan en küçük bağımlılık ispatı, $n$ farklı özdeğerin $\mathbf{A}$ matrisini her zaman köşegenleştirdiğini gösterir.

<!--en:76573358-->
- **Katlılık sınırı ($1 \le g(\lambda) \le a(\lambda)$):** Geometrik katlılık $g(\lambda) = \dim\ker(\mathbf{A} - \lambda\mathbf{I})$ hiçbir zaman $a(\lambda)$ kök katlılığını aşmaz.

<!--en:989bd8ce-->
- **Köşegenleştirilebilirlik ölçütü:** $\mathbf{A}$ matrisi ancak ve ancak her $\lambda$ özdeğeri için $g(\lambda) = a(\lambda)$ sağlandığında $\mathbb{C}$ üzerinde köşegenleştirilebilirdir.

<!--en:6da75ed7-->
::: {.slide title="Kusurlu Matrisler: Kesme Matrisinin Özbazı Yoktur"}

<!--en:230650df-->
[Köşegenleştirme Ne Zaman Başarısız Olur?]{.kicker}

<!--en:4f08bac6-->
- **Tekrarlanan kök (iki kez $\lambda = 1$):** Yatay kesme matrisi $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ için $\det(\mathbf{T} - \lambda\mathbf{I}) = (1 - \lambda)^2 = 0$ olduğundan cebirsel katlılık $a(1) = 2$ olur.

<!--en:78bf7c71-->
- **Tek özyön ($g(1) = 1$):** $(\mathbf{T} - \mathbf{I})\mathbf{v} = \left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf{v} = \mathbf{0}$ denklemini çözmek $v_2 = 0$ zorlar ve geriye yalnızca $\operatorname{span}\{(1, 0)\}$ yatay eksenini bırakır.

<!--en:d8a2e493-->
- **Kuvvetler altında doğrusal sürüklenme:** $g(1) < a(1)$ olduğundan $\mathbf{T}$ *kusurludur*; $\lambda = 1$ olmasına karşın $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ kuvvetleri $k$ ile doğrusal büyür.

<!--en:227feb56-->
::: {.slide title="Jordan Blokları λᵏ Kuvvetini k Cinsinden Bir Polinomla Çarpar"}

<!--en:0f2d91f9-->
[Jordan Normal Biçimi]{.kicker}

<!--en:abd93422-->
- **Jordan bloğu ($\mathbf{J}_m(\lambda) = \lambda\mathbf{I} + \mathbf{N}$):** Nilpotent kaydırma $\mathbf{N}^m = \mathbf{0}$ özelliği $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$ verir.

<!--en:cd5fe572-->
- **Geçici güçlenme:** $\lambda = 0.99$ değerinde $k(0.99)^{k-1}$ ifadesi sönümlenmeden önce $k = 100$ adımında $37.0$ düzeyine tırmanır.

<!--en:123cc1fe-->
::: {.slide title="Jordan Blokları λᵏ Kuvvetini k Cinsinden Bir Polinomla Çarpar (Devamı)"}

<!--en:0f2d91f9-2-->
[Jordan Normal Biçimi]{.kicker}

<!--en:b8d52b9d-->
::: {.slide title="Karmaşık Özdeğerler Döndürme ve Ölçeklemeyi Kodlar"}

<!--en:7a8e3bc2-->
[Gerçel Matrislerde Karmaşık Spektrumlar]{.kicker}

<!--en:98e9804b-->
- **Gerçel değişmez düzlem:** $\mathbf{A}(\mathbf{u} + i\mathbf{v}) = (a + ib)(\mathbf{u} + i\mathbf{v})$ eşitliğini gerçel ve sanal kısımlara ayırmak $\mathbf{B} = [\mathbf{v}\;\;\mathbf{u}]$ bazında $\mathbf{B}^{-1}\mathbf{A}\mathbf{B} = r\mathbf{R}_\theta$ verir.

<!--en:7ad9bf2b-->
- **Modül ve açı:** $r = \sqrt{a^2 + b^2}$ çarpanıyla ölçekler ve $\theta = \arg(a + ib)$ açısıyla döndürür.

<!--en:c1f34002-->
- **Yinelenen $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ matrisi:** $\lambda = 2 \pm i = \sqrt{5}\,e^{\pm i\,26.6^\circ}$.

<!--en:1da9503e-->
::: {.slide title="Yinelenen A Matrisinin Eliptik Sarmalları"}

<!--en:241031c3-->
[Kodda Karmaşık Spektrumlar]{.kicker}

<!--en:001bb5f3-->
Karmaşık özvektörün gerçel ve sanal kısımlarını çıkarmak $\mathbf{A}$ matrisini tam $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$ bloğuna dönüştürürken standart koordinatlar birörnek olmayan adım başı norm oranları sergiler:

<!--en:a23ab865-->
::: {.slide title="Yinelenen A Matrisinin Eliptik Sarmalları (Devamı)"}

<!--en:241031c3-2-->
[Kodda Karmaşık Spektrumlar]{.kicker}

<!--en:23094045-->
**Adım başı oranlar neden $1.4$ ile $3.5$ arasında salınır:** Döndürme-ölçekleme yalnızca dik olmayan $(\mathbf{v}, \mathbf{u})$ bazında birörnektir; standart koordinatlarda yinelemeler, geometrik ortalama büyüme hızı $\sqrt{5} \approx 2.236$ değerine yerleşen eğik elipsler boyunca sarmal çizer.

<!--en:ae095b18-->
::: {.slide title="Gerçel Kare Matrislerin Üç Temel Davranışı"}

<!--en:52fed4ce-->
[Gerçel Jordan Biçimi Sentezi]{.kicker}

<!--en:a5f7d86b-->
- **1. Farklı gerçel özdeğerler:** Gerçel eksenler boyunca saf üstel $\lambda_i^k$ ölçeklemesi (gezgin $\mathbf{P}$, simetrik $\mathbf{S}$).

<!--en:8d9b3577-->
- **2. Kusurlu Jordan bloğu:** Polinom çarpı üstel $k\lambda^{k-1}$ sürüklenmesi veya geçici büyüme (kesme $\mathbf{T}$, $\mathbf{J}_2(0.99)$).

<!--en:366a9ee5-->
- **3. Karmaşık eşlenik çift:** Değişmez bir 2B düzlemde $r^k\mathbf{R}_{k\theta}$ döndürme-ölçeklemesi (yinelenen $\mathbf{A}$ matrisi).

<!--en:31c29a8e-->
::: {.slide title="Gerçel Simetrik Matrisler İçin Spektral Teorem"}

<!--en:c572779f-->
[Simetrik Matrisler]{.kicker}

<!--en:934f22cc-->
- **Spektral teorem ($\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$):** Gerçel $\boldsymbol{\Lambda}$ özdeğerleri ve ortonormal $\mathbf{V}^\top\mathbf{V} = \mathbf{I}$ özvektörleri.

<!--en:2831ea0a-->
- **Kısım (i) gerçel $\lambda$:** $\lambda\|\mathbf{v}\|^2 = \mathbf{v}^*\mathbf{A}\mathbf{v} = \bar{\lambda}\|\mathbf{v}\|^2 \implies \lambda \in \mathbb{R}$.

<!--en:c65b9c45-->
- **Kısım (ii) dik $\mathbf{v}_i$:** $\lambda \neq \mu$ için $(\lambda - \mu)\mathbf{u}^\top\mathbf{v} = 0 \implies \mathbf{u} \perp \mathbf{v}$.

<!--en:15632d1d-->
::: {.slide title="Spektral Teoremin Tümevarımlı İspatı ve Geometrisi"}

<!--en:c572779f-2-->
[Simetrik Matrisler]{.kicker}

<!--en:061efea5-->
- **İspat kısım (iii), dik tümleyen üzerinde tümevarım:** $\mathbf{A}$ matrisinin bir birim $\mathbf{v}_1$ özvektörü verildiğinde $\mathbf{x} \perp \mathbf{v}_1 \implies (\mathbf{A}\mathbf{x})^\top\mathbf{v}_1 = \mathbf{x}^\top(\mathbf{A}\mathbf{v}_1) = \lambda_1(\mathbf{x}^\top\mathbf{v}_1) = 0$ olduğundan simetri $(n-1)$ boyutlu $U = \mathbf{v}_1^\perp$ alt uzayını değişmez tutar.

<!--en:dc98e144-->
- **$U$ alt uzayına kısıtlama:** $U$ için ortonormal bir $\mathbf{Q} \in \mathbb{R}^{n \times (n-1)}$ bazı seçmek daha küçük ve $(n-1) \times (n-1)$ boyutlu simetrik bir $\mathbf{C} = \mathbf{Q}^\top\mathbf{A}\mathbf{Q}$ matrisi üretir; bunun ortonormal özbazı $\mathbf{V} = [\mathbf{v}_1\;\;\mathbf{Q}\mathbf{V}']$ matrisini tamamlar.

<!--en:3a880094-->
- **Döndür-ölçekle-döndür geometrisi:** $\mathbf{V}^{-1} = \mathbf{V}^\top$ olduğundan simetrik bir $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ matrisini uygulamak ortonormal öz-eksenleri standart eksenler üzerine döndürür ($\mathbf{V}^\top$), her ekseni $\lambda_i$ ile gerer ($\boldsymbol{\Lambda}$) ve geri döndürür ($\mathbf{V}$).

<!--en:de6b2b71-->
- **Çözümlü simetrik $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ matrisi:** Birim özvektörler $(1, 1)/\sqrt{2}$ ($\lambda_1 = 3$) ve $(1, -1)/\sqrt{2}$ ($\lambda_2 = 1$) birbirine diktir ve doğrudan çıktı elipsinin yarı eksenleriyle hizalanır.

<!--en:328c3b8e-->
::: {.slide title="İkinci Dereceden Biçimler ve Pozitif Tanımlılık"}

<!--en:12555027-->
[İkinci Dereceden Biçimler]{.kicker}

<!--en:38094e0a-->
- **Öz-koordinatlarda kareler toplamı:** $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ ve $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ koymak simetrik her ikinci dereceden biçimi birbirinden ayırır:
  $$\mathbf{x}^\top\mathbf{A}\mathbf{x} = \mathbf{y}^\top\boldsymbol{\Lambda}\mathbf{y} = \sum_{i=1}^n \lambda_i\,y_i^2 = \sum_{i=1}^n \lambda_i (\mathbf{v}_i^\top\mathbf{x})^2$$

<!--en:472b6319-->
- **Özdeğer işaretlerinden tanımlılık:**
  - *Pozitif tanımlı* ($\mathbf{A} \succ 0$, çanak biçimli): $\mathbf{x}^\top\mathbf{A}\mathbf{x} > 0$, her $\mathbf{x} \neq \mathbf{0} \iff$ tüm $\lambda_i > 0$.
  - *Pozitif yarı tanımlı* ($\mathbf{A} \succeq 0$, oluk biçimli): $\mathbf{x}^\top\mathbf{A}\mathbf{x} \ge 0$, her $\mathbf{x} \iff$ tüm $\lambda_i \ge 0$.
  - *Belirsiz* (eyer biçimli): karışık işaretli $\lambda_i$ özdeğerleri.

<!--en:bb2fce15-->
::: {.slide title="Gram Matrisleri, Hesse Matrisleri ve Cholesky Testi"}

<!--en:1e9896d3-->
[Makine Öğrenmesinde Pozitif Tanımlılık]{.kicker}

<!--en:1337be84-->
- **Derin öğrenmede pozitif tanımlı ve pozitif yarı tanımlı matrislerin ortaya çıktığı yerler:**
  - *Gram ve kovaryans matrisleri:* Herhangi bir $\mathbf{X}$ için $\mathbf{x}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{x} = \|\mathbf{X}\mathbf{x}\|^2 \ge 0$ olduğundan $\mathbf{X}^\top\mathbf{X} \succeq 0$ sağlanır ve $\mathbf{X}^\top\mathbf{X} \succ 0 \iff \mathbf{X}$ tam sütun kertelidir.
  - *Kesin yerel minimumlar:* $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ kritik noktasında pozitif tanımlı bir $\nabla^2 f(\mathbf{x}^\star) \succ 0$ Hesse matrisi, ikinci mertebe Taylor terimini alttan $\tfrac{1}{2}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$ ile sınırlar.
  - *Cholesky ayrışımı ($\mathbf{A} = \mathbf{L}\mathbf{L}^\top$):* Köşegeni pozitif olan alt üçgensel bir $\mathbf{L}$ Cholesky çarpanının varlığını sınamak, $\mathbf{A} \succ 0$ için en hızlı sayısal kontroldür ve ilişkili $\mathbf{L}\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{A})$ Gauss vektörleri üretir.

<!--en:ba99387b-->
::: {.slide title="Rayleigh Bölümü Karesel Esnemeyi Sınırlar"}

<!--en:d2aaf5d0-->
[Varyasyonel Karakterizasyon]{.kicker}

<!--en:89916bcc-->
- **Özdeğerlerin dışbükey ortalaması:** Birim $\mathbf{x}$ ($\mathbf{y} = \mathbf{V}^\top\mathbf{x}$) için $R(\mathbf{x}) = \frac{\mathbf{x}^\top\mathbf{A}\mathbf{x}}{\mathbf{x}^\top\mathbf{x}} = \sum_{i=1}^n \lambda_i y_i^2 \in [\lambda_{\min}, \lambda_{\max}]$.

<!--en:16caa032-->
- **Maksimum esneme:** $\mathbf{A}^\top\mathbf{A}$ üzerinde $\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|^2 = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) = \|\mathbf{A}\|_2^2$.

<!--en:5a86c1fe-->
- **Gradyan inişi sınırı:** $\tfrac{1}{2}\mathbf{x}^\top\mathbf{A}\mathbf{x}$ üzerinde $|1 - \eta\lambda_i| < 1$ koşulu $0 < \eta < 2/\lambda_{\max}$ gerektirir.

<!--en:8604b65e-->
::: {.slide title="Örneklem Kovaryansı Gürültüsü: Marchenko–Pastur Yasası"}

<!--en:05948379-->
[Yüksek Boyutlu İstatistik]{.kicker}

<!--en:23b0ae88-->
- **Marchenko–Pastur yığını:** $\mathbb{R}^d$ içindeki $n$ saf gürültü örneği için ($c = d/n$), $\mathbf{C} = \tfrac{1}{n}\mathbf{X}^\top\mathbf{X}$ matrisinin özdeğerleri $[(1 - \sqrt{c})^2, (1 + \sqrt{c})^2]$ aralığına yayılır ($c = 1/4$ için $[0.25, 2.25]$).

<!--en:96172acd-->
- **Sinyal algılama:** Yalnızca $(1 + \sqrt{c})^2$ sınırının üzerine taşan özdeğerler gerçek veri yapısını yansıtır.

<!--en:ccc614e8-->
::: {.slide title="Kavram Kontrolü: Özdeğerler, Kuvvetler ve Tanımlılık"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:097cb772-->
1. **İz ve determinanttan özdeğerler:** $2 \times 2$ boyutlu bir matris için $\operatorname{tr}\mathbf{A} = 8$ ve $\det\mathbf{A} = 15$ veriliyor. Özdeğerleri nelerdir?

<!--en:2ec0b02b-->
2. **Pozitif tanımlılığı sınamanın iki yolu:** $p(\lambda)$ köklerini hesaplamadan, $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ matrisinin kesin pozitif tanımlı olduğuna dair iki bağımsız ispat verin.

<!--en:0e8baef2-->
3. **$d > n$ iken kerte eksikliği:** Merkezlenmiş $n = 256$ gömmeden oluşan bir mini yığından $512 \times 512$ boyutlu bir $\mathbf{C}$ örneklem kovaryans matrisi hesaplarsanız, $\mathbf{C}$ matrisinin en az kaç sıfır özdeğeri olmalıdır?

<!--en:349c6fac-->
**Yanıtlar:**
**1.** $\lambda^2 - 8\lambda + 15 = (\lambda - 3)(\lambda - 5) = 0$ denkleminin köklerinden $\lambda_1 = 5$ ve $\lambda_2 = 3$ bulunur.
**2.** (i) $\operatorname{tr}\mathbf{S} = 4 > 0$ ve $\det\mathbf{S} = 3 > 0$ olduğundan her iki gerçel özdeğer de pozitiftir; (ii) tam kareye tamamlama her $\mathbf{x} \neq \mathbf{0}$ için $\mathbf{x}^\top\mathbf{S}\mathbf{x} = x_1^2 + x_2^2 + (x_1 + x_2)^2 > 0$ verir.
**3.** $256$ satırı merkezlemek kerteyi en fazla $n - 1 = 255$ değerinde bırakır; bu nedenle $\mathbf{C}$ en az $512 - 255 = 257$ sıfır özdeğere sahiptir ve düzenlileştirme olmadan tersi alınamaz.

<!--en:b878817b-->
::: {.slide title="Özet: Özayrışımlar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:4617f689-->
| Kavram | Matematiksel biçim | Temel özellik / derin öğrenmedeki rolü |

<!--en:b33c887e-->
| **Özçift ve polinom** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$, $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$ | $\lambda$ ile ölçeklenen değişmez doğrultular; $\operatorname{tr}\mathbf{A} = \sum_i \lambda_i$ ve $\det\mathbf{A} = \prod_i \lambda_i$ |

<!--en:bbd9fc94-->
| **Köşegenleştirme ve kuvvetler** | $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, $\mathbf{A}^k\mathbf{x} = \sum_i c_i \lambda_i^k \mathbf{v}_i$ | Ancak ve ancak her $\lambda$ için $g(\lambda) = a(\lambda)$ ise vardır; $k$ adımlı dinamiği skaler kuvvetlere ayrıştırır |

<!--en:69f87fcb-->
| **Kusurlu ve karmaşık durumlar** | $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$, $\lambda = r e^{\pm i\theta}$ | Eksik özvektörler $k\lambda^{k-1}$ geçici büyümesine yol açar; karmaşık çiftler 2B bir düzlemi döndürür ve ölçekler |

<!--en:ce6541e9-->
| **Spektral teorem** | $\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ | Her gerçel simetrik matrisin gerçel özdeğerleri ve ortonormal bir özbazı vardır ($\mathbf{V}^{-1} = \mathbf{V}^\top$) |

<!--en:4ce070cf-->
| **Karesel biçim ve Rayleigh** | $\mathbf{x}^\top\mathbf{A}\mathbf{x} = \sum_i \lambda_i y_i^2$, $R(\mathbf{x}) \in [\lambda_{\min}, \lambda_{\max}]$ | $\mathbf{A} \succ 0 \iff$ tüm $\lambda_i > 0$; gradyan inişi adım büyüklüğünü $\eta < 2/\lambda_{\max}$ ile sınırlar |

<!--en:f8d35536-->
| **Marchenko–Pastur yığını** | $\lambda(\tfrac{1}{n}\mathbf{X}^\top\mathbf{X}) \in [(1-\sqrt{c})^2, (1+\sqrt{c})^2]$ | Saf gürültü örneklem özdeğerleri $c = d/n$ ile yayılır; yalnızca $(1+\sqrt{c})^2$ üzerindeki sivri uçlar sinyaldir |
