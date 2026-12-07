<!--en:7def598f-->
# Tekil Değer Ayrışımı ve Düşük Kerteli Yaklaşıklama

<!--en:215fd002-->
:numref:`sec_mdl-eigendecompositions` kapsamında özayrışımın kare bir matrisi yalnızca gerdiği yönler cinsinden nasıl betimlediğini ve bir matrisin kuvvetlerini sayıların basit kuvvetlerine nasıl dönüştürdüğünü gördük. Ne var ki derin öğrenmedeki çoğu matris böyle değildir. Bir ağırlık matrisi bir genişlikteki girdileri başka bir genişlikteki çıktılara dönüştürür; bir veri matrisinde ise her örneğe bir satır ve her özniteliğe bir sütun karşılık gelir. İkisi de kendi çıktısına tekrar tekrar uygulanmaz ve ikisinin de kare olması gerekmez. Bir matris kare *olduğunda* bile özdeğerler bizi yarı yolda bırakabilir. $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ kesme matrisi *kusurludur* ve düzlemin iki yöne gereksinim duyduğu yerde yalnızca tek bir özvektör yönüne sahiptir; ayrıca :numref:`sec_mdl-spectra-in-practice` içinde iki özdeğeri de 1 değerinden küçük olduğu halde altıncı kuvveti bir vektörü on kat geren bir matrisle karşılaşmıştık. *Her* matris için var olan, germeyi doğrudan ölçen ve büyük bir matrise iyi bir yaklaşıklama yapmak için ne kadar az sayının yeterli olduğunu bize söyleyen bir çarpanlara ayırmaya gereksinimimiz vardır.

<!--en:20b036c5-->
Somut bir fotoğraf bu son gereksinimi takdir etmeyi kolaylaştırır. $400\times500$ piksellik gri tonlamalı bir kedi resmi yalnızca 200 000 sayıdan oluşan bir matristir. Her matris gibi o da her biri tek bir sütun ile tek bir satırın dış çarpımından oluşan kerte-bir parçaların toplamı olarak yazılabilir. Dikkat çekici biçimde, iyi seçilmiş yalnızca yirmi parça (18 020 sayı, yani özgün verinin %9 kadarı) fotoğrafı yalnızca %8 bağıl hatayla yeniden üretir (:numref:`fig_mdl-la-eckart-young`). Bunu hangi yirmi parça başarır ve başka herhangi bir yirmi parça daha iyisini yapabilir mi? Bire bir aynı soru derin öğrenmenin her yerinde ortaya çıkar: büyük bir modele ait bir ince ayar bağdaştırıcısının kaç parametreye gereksinim duyduğunu ve bir veri kümesindeki hangi yönlerin gerçekten saklamaya değer olduğunu bize söyler.

<!--en:ed208837-->
Temel fikir, tek bir bazın hem girdilere hem de çıktılara hizmet etmesini istemekten vazgeçmektir. Girdi uzayı için bir ortonormal baza ve çıktı uzayı için ayrı bir ortonormal baza izin verirsek, *her* matris negatif olmayan bağımsız $\sigma_1\ge\sigma_2\ge\cdots\ge0$ germelerinden oluşan bir listeye indirgenir. Bu tek listeden bir matrisin kertesini, en iyi düşük kerteli yaklaşıklamasını, temel bileşenler analizini, en küçük kareler çözümlerini ve doğrusal bir sistemin ölçüm hatasına ne kadar duyarlı olduğunu doğrudan okuyabiliriz. :numref:`sec_linear-algebra` kapsamında bir matrisin büyüklüğünü ölçmenin iki yolunun tanıtıldığını hatırlayın: $\|\mathbf{A}\|_F$ Frobenius normu (elemanların kareleri toplamının karekökü) ve $\|\mathbf{A}\|_2$ spektral normu ($\mathbf{A}$ matrisinin bir birim vektörü gerebileceği en büyük çarpan). Bu bölümde her ikisi de $\sigma_i$ tekil değerlerinin basit birer fonksiyonu haline gelir.

<!--en:e200037c-->
İzleyen kısımları iki ana sonuç temellendirir: herhangi bir matris için tekil değer ayrışımının varlığı ve ayrışımı budamanın her kertede en iyi yaklaşıklamayı verdiğini garanti eden Eckart-Young teoremi. Buradan sözde ters ve koşul sayısı yalnızca birkaç satırda çıkar. Son alt bölüm bu araçları modern derin öğrenmeye bağlar ve ilk okumada atlanabilir. Aşağıdaki tüm sayısal deneyler NumPy kullanır; aksi belirtilmedikçe bölüm boyunca $\mathbf{T}$ kesme matrisini ve $\mathbf{A}$ genel bir matrisi gösterir.

<!--en:606d4afb-->
## Tekil Değer Ayrışımı

<!--en:77b308ce-->
### Çarpanlara Ayırma ve Geometrisi

<!--en:cbeef8ae-->
:numref:`sec_linear-algebra` içinde simetrik $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ matrisinin birim çemberi yarı eksenleri $(1,1)$ ve $(-1,1)$ özvektörleri boyunca uzanan, yarı uzunlukları 3 ve 1 olan bir elipse dönüştürdüğünü görmüştük. Dikkat çekici biçimde, *simetrik olmayan* bir matris de birazdan ispatlayacağımız gibi birim çemberi bir elipse dönüştürür (ya da matris tekilse bir doğru parçasına yassılaştırır). Aradaki fark, bu elipsin eksenleri üzerine düşen birbirine dik girdi yönlerinin artık eksenlerin kendisi olmamasıdır. Bunun yerine biri girdi uzayı, diğeri çıktı uzayı için iki ortonormal çatı vardır ve tekil değer ayrışımı her ikisini de adlandırır.

<!--en:58ba3010-->
**Teorem (tekil değer ayrışımı).** *Gerçel her $m\times n$ boyutlu $\mathbf{A}$ matrisi,*

<!--en:065d86f6-->
*biçiminde yazılabilir; burada $\mathbf{U}\in\mathbb{R}^{m\times m}$ ve $\mathbf{V}\in\mathbb{R}^{n\times n}$ dik ($\mathbf{U}^\top\mathbf{U}=\mathbf{I}$, $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$) matrislerdir ve $\boldsymbol{\Sigma}\in\mathbb{R}^{m\times n}$ ana köşegeni üzerindeki negatif olmayan $\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_{\min(m,n)}\ge0$ elemanları dışında sıfırdır.* $\mathbf{V}$ matrisinin $\mathbf{v}_i$ sütunları *sağ tekil vektörler*, $\mathbf{U}$ matrisinin $\mathbf{u}_i$ sütunları *sol tekil vektörler* ve $\sigma_i$ köşegen elemanları *tekil değerlerdir*.

<!--en:5901abc9-->
Geometrik terimlerle, şekli ne olursa olsun *her* matris yalnızca bir dik dönüşüm, ardından bir köşegen germe ve ardından ikinci bir dik dönüşümden ibarettir. $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$ yazıp $i$. sütunu okumak etkiyi her seferinde bir yön için açık hale getirir:

<!--en:c94a78ec-->
Her $\mathbf{v}_i$ girdi yönü $\sigma_i$ çarpanıyla gerilerek karşılık gelen $\mathbf{u}_i$ çıktı yönüne gönderilir; $n>m$ olduğunda fazladan $\mathbf{v}_{m+1},\ldots,\mathbf{v}_n$ girdi yönleri sıfıra çökertilir. :eqref:`eq_mdl-svd` ifadesini sağdan sola okuduğumuzda $\mathbf{A}$ matrisini bir $\mathbf{x}$ vektörüne uygulamak üç aşamada açılır:

<!--en:63fa7c68-->
1. $\mathbf{V}^\top$, her $\mathbf{v}_i$ sağ tekil vektörü $\mathbf{e}_i$ koordinat ekseniyle hizalanacak biçimde girdiyi döndürür;

<!--en:5db33b8b-->
2. $\boldsymbol{\Sigma}$, $i$. ekseni $\sigma_i$ ile gerer ve $m\ne n$ olduğunda çıktı boyutuna uymak için ya sıfır koordinatlar ekler ya da fazlalık koordinatları atar;

<!--en:82aeabb5-->
3. $\mathbf{U}$, gerilmiş eksenleri $i$. eksen $\mathbf{u}_i$ yönünü gösterecek biçimde döndürür.

<!--en:5d3fac5f-->
Burada "döndürme", bir yansımayı da içerebilen dik bir dönüşüm için kullanışlı bir kısaltmadır.

<!--en:ab918194-->
:numref:`fig_mdl-la-svd-action`, $\mathbf{T}$ kesme matrisi için bu üç aşamayı gösterir. Tekil değerleri $\sigma_1=1.618$ ve $\sigma_2=0.618$ sayılarıdır; birinci sağ tekil vektör $\mathbf{v}_1$, $x$ ekseninin $58.3^\circ$ yukarısını gösterirken görüntü yönü $\mathbf{u}_1$, $31.7^\circ$ açıyı gösterir. Girdi ve çıktı çatıları farklı olduğundan $\mathbf{U}\ne\mathbf{V}$ olur. Bu tam sayıları :numref:`subsec_mdl-svd-via-ata` içinde türeteceğiz.

<!--en:a0bb0486-->
![Birim çember üzerinde etki eden $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ kesmesi, soldan sağa okunduğunda: $\mathbf{V}^\top$, $-58.3^\circ$ döndürür; $\boldsymbol{\Sigma}$, $x$ boyunca $\varphi=1.618$ ve $y$ boyunca $1/\varphi=0.618$ oranında gerer; $\mathbf{U}$ ise $31.7^\circ$ döndürür. $\{\mathbf{v}_i\}$ girdi çatısı ile $\{\mathbf{u}_i\}$ çıktı çatısı birbirinden farklıdır.](../img/mdl-la-svd-action.svg)

<!--en:23e082e8-->
$n$ boyutta aynı üç aşama birim küreyi yarı eksenleri $\sigma_i\mathbf{u}_i$ vektörleri olan bir elipsoide biçimlendirir. Girdi yönlerinden yalnızca $r<n$ tanesi pozitif tekil değerlere sahipse kalan $n-r$ yön sıfıra çöker ve görüntü, $\mathbf{u}_1,\ldots,\mathbf{u}_r$ germesinin içinde yatan düz bir $r$ boyutlu elipsoid olur.

<!--en:7671f562-->
**Tıkız ve ince biçimler.** $r$, pozitif tekil değerlerin sayısı olsun (:numref:`subsec_mdl-svd-subspaces` içinde $r$ sayısının tam olarak $\mathbf{A}$ matrisinin kertesi olduğunu doğrulayacağız). $\boldsymbol{\Sigma}$ matrisinin ilk $r$ sonrasındaki her satırı ve sütunu sıfırdır; dolayısıyla onlarla eşleşen tekil vektörler çarpıma hiçbir katkı yapmaz. Bu sıfır elemanları atmak, $\mathbf{U}_r\in\mathbb{R}^{m\times r}$ ve $\mathbf{V}_r\in\mathbb{R}^{n\times r}$ matrislerinin ilk $r$ tekil vektörü tuttuğu ve $\boldsymbol{\Sigma}_r=\operatorname{diag}(\sigma_1,\ldots,\sigma_r)$ olduğu $\mathbf{A}=\mathbf{U}_r\boldsymbol{\Sigma}_r\mathbf{V}_r^\top$ *tıkız SVD* biçimini verir. Tam ve tıkız biçimler arasında, sayısal kütüphanelerin istendiğinde döndürdüğü varsayılan indirgenmiş biçim olan *ince SVD* yer alır; bu biçim $\mathbf{U}$ ve $\mathbf{V}$ içinde $\min(m,n)$ sütunu korur ve $r<\min(m,n)$ olduğunda sıfır tekil değerleri de kaydetmeye devam eder. Kertesi 2 olan $3\times2$ boyutlu bir matris için tam çarpanların şekilleri $3\times3$, $3\times2$ ve $2\times2$ iken, ince çarpanların şekilleri $3\times2$, $2\times2$ ve $2\times2$ olur (matris tam sütun kertesine sahip olduğu için burada tıkız SVD ile örtüşür). Matris kare olmadığında tam ve ince biçimler, eksik kerteli olduğunda ise ince ve tıkız biçimler birbirinden ayrılır. :numref:`fig_mdl-la-svd-forms`, üçünün de farklı olduğu kerte 3 düzeyinde bir $6\times4$ matrisi çizer.

<!--en:3e459e71-->
![Kertesi $r$ olan $m\times n$ boyutlu bir matrisin SVD çarpanlarının $m=6$, $n=4$ ve $r=3$ için ölçekli çizilmiş şekilleri: (a) tam, (b) ince, (c) tıkız ve (d) $r$ adet kerte-bir terimin ikili toplamı. $\boldsymbol{\Sigma}$ köşegeni üzerindeki dolu kareler pozitif tekil değerler, kesikli kare ise sıfır tekil değerdir. $\mathbf{U}$ ve $\mathbf{V}^\top$ matrislerinin kesikli kısımları yalnızca $\boldsymbol{\Sigma}$ içindeki sıfırları çarptığından, daha küçük her biçim çarpımı değiştirmeden bunların bir kısmını atar.](../img/mdl-la-svd-forms.svg)

<!--en:d0680536-->
**İkili toplam.** Tıkız SVD çarpımını sütun-satır üzerinden açmak, $\mathbf{A}$ matrisini sıklıkla *diadlar* (ikililer) olarak adlandırılan kerte-bir matrislerin ağırlıklı bir toplamı olarak ifade eder:

<!--en:2ecf1d3f-->
Her $\mathbf{u}_i\mathbf{v}_i^\top$ terimi bir çıktı yönü ile bir girdi yönünün kendi tekil değeriyle ölçeklenmiş dış çarpımıdır ve terimler şimdiden en ağırdan en hafife doğru sıralanmıştır. Kesme matrisi için $\mathbf{T}=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top+\varphi^{-1}\,\mathbf{u}_2\mathbf{v}_2^\top$ yazılır ve matris ağırlığı $1.618$ olan bir parça ile ağırlığı $0.618$ olan ikinci bir parçaya ayrılır. Yalnızca en ağır parçaları korumak, :numref:`subsec_mdl-eckart-young` kapsamındaki düşük kerteli yaklaşıklamanın arkasındaki fikirdir.

<!--en:6c4b9b93-->
### Varlık

<!--en:4670fa6f-->
$\sigma_i$, $\mathbf{v}_i$ ve $\mathbf{u}_i$ nereden gelir ve çıktı yönleri neden ortonormal çıkmalıdır? :numref:`subsec_mdl-spectral-theorem` içindeki spektral teorem, her simetrik matrisin gerçel özdeğerlere sahip ortonormal bir özvektör bazına sahip olduğunu garanti eder. Bunu $\mathbf{A}$ sütunları arasındaki nokta çarpımlarından oluşan $n\times n$ boyutlu $\mathbf{A}^\top\mathbf{A}$ *Gram matrisine* uygulayabiliriz. Bu matris simetriktir ve her $\mathbf{x}$ vektörü için $\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=\|\mathbf{A}\mathbf{x}\|^2\ge0$ sağlandığından pozitif yarı tanımlıdır (:numref:`subsec_mdl-psd`).

<!--en:7a0e69fe-->
**:eqref:`eq_mdl-svd` ispatı (varlık).** Spektral teorem uyarınca $\mathbf{A}^\top\mathbf{A}$, $\lambda_1\ge\cdots\ge\lambda_n$ özdeğerleriyle ortonormal bir $\mathbf{v}_1,\ldots,\mathbf{v}_n$ özvektör bazına sahiptir. $\lambda_i=\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_i=\|\mathbf{A}\mathbf{v}_i\|^2$ olduğundan her özdeğer negatif değildir. Şöyle tanımlayalım:

<!--en:41a4e115-->
Böylece tekil değerler Gram matrisinin özdeğerlerinin karekökleridir ve $r$ pozitif olanları sayar. Her $i\le r$ için $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$ koyun. Kritik kontrol, ileri taşınan bu vektörlerin kendiliğinden ortonormal olmasıdır; bu da $\mathbf{v}_j$ vektörünün $\mathbf{A}^\top\mathbf{A}$ özvektörü olmasından ve $\mathbf{v}_i$ vektörlerinin ortonormalliğinden çıkar:

<!--en:0ec35a98-->
Girdi çatısının ortonormalliği bu nedenle $\mathbf{A}^\top\mathbf{A}$ üzerinden doğrudan çıktı çatısına geçer. Ardından boyutları kontrol ederiz. $r$ adet ortonormal $\mathbf{u}_1,\ldots,\mathbf{u}_r$ vektörü $\mathbb{R}^m$ içinde yer aldığından $r\le m$ olur ve toplamda $n$ özdeğer bulunduğundan $r\le n$ olur; dolayısıyla $r\le\min(m,n)$ ve her $i>r$ için $\lambda_i=0$ bulunur. $\mathbf{u}_1,\ldots,\mathbf{u}_r$ listesini $\mathbb{R}^m$ uzayının bir $\mathbf{u}_1,\ldots,\mathbf{u}_m$ ortonormal bazına tamamlayın (örneğin herhangi bir tamamlamaya Gram-Schmidt uygulayarak). $r<i\le n$ için $\|\mathbf{A}\mathbf{v}_i\|^2=\lambda_i=0$ olduğundan $\mathbf{A}\mathbf{v}_i=\mathbf{0}$ olur. $\mathbf{A}\mathbf{V}$ ile $\mathbf{U}\boldsymbol{\Sigma}$ çarpımlarını sütun sütun karşılaştırdığımızda, $\mathbf{U}\boldsymbol{\Sigma}$ çarpımının $i$. sütunu $i\le\min(m,n)$ için $\sigma_i\mathbf{u}_i$ ($i>r$ olduğunda sıfırlanır) ve $i>m$ için ($\boldsymbol{\Sigma}$ matrisinin köşegen elemanı bulunmadığı yerde) $\mathbf{0}$ olur. Her durumda $\mathbf{A}\mathbf{V}$ çarpımının $i$. sütunu $\mathbf{U}\boldsymbol{\Sigma}$ çarpımının $i$. sütunuyla eşleşir. Dolayısıyla $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$ elde edilir ve sağdan $\mathbf{V}^\top=\mathbf{V}^{-1}$ ile çarpmak $\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ sonucunu verir. $\blacksquare$

<!--en:9d92fdeb-->
Bu ispat aynı zamanda bir reçetedir: simetrik $\mathbf{A}^\top\mathbf{A}$ matrisini köşegenleştirin, tekil değerleri elde etmek için karekök alın ve sol tekil vektörleri elde etmek için özvektörleri $\mathbf{A}$ üzerinden dönüştürün.

<!--en:44f04639-->
Her adımı iş başında görmek için kesme matrisini elle çözelim. $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ için Gram matrisi $\mathbf{T}^\top\mathbf{T}=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$ olur. İzi 3 ve determinantı 1 olduğundan karakteristik polinomu $\lambda^2-3\lambda+1$ biçimindedir ve $(3\pm\sqrt5)/2$ özdeğerlerini verir. $\varphi^2=\varphi+1$ eşitliğini sağlayan $\varphi=(1+\sqrt5)/2$ altın oranını tanımladığımızda bu özdeğerler temizce $\varphi^2$ ve $\varphi^{-2}$ biçimine sadeleşir. Böylece tekil değerler $\sigma_1=\varphi\approx1.618$ ve $\sigma_2=1/\varphi\approx0.618$ olur, çarpımları da $1=|\det\mathbf{T}|$ değerini verir.

<!--en:d8f7618b-->
Şimdi tekil vektörleri bulalım. Birinci sağ tekil vektör $(x,y)$ için $(\mathbf{T}^\top\mathbf{T}-\varphi^2\mathbf{I})(x,y)=\mathbf{0}$ denkleminin ilk satırı $(1-\varphi^2)x+y=0$ okunur; $\varphi^2-1=\varphi$ kullanmak $y=\varphi x$ verir, dolayısıyla $\mathbf{v}_1\propto(1,\varphi)$ olur. $\mathbf{T}$ uygulamak $\mathbf{T}(1,\varphi)=(1+\varphi,\varphi)=\varphi\,(\varphi,1)$ üretir, yani $\mathbf{u}_1\propto(\varphi,1)$ bulunur. Her iki vektörün de uzunluğu $\sqrt{1+\varphi^2}=\sqrt{\varphi+2}$ olduğundan, $\arctan\varphi=58.3^\circ$ açısında $\mathbf{v}_1\approx(0.526,0.851)$ ve $31.7^\circ$ açısında $\mathbf{u}_1\approx(0.851,0.526)$ elde edilir. İkinci çift diklikten $\mathbf{v}_2=(-\varphi,1)/\sqrt{\varphi+2}$ ve $\mathbf{u}_2=(-1,\varphi)/\sqrt{\varphi+2}$ olarak çıkar; gerçekten de $(1-\varphi)\varphi=-1$ olduğundan $\mathbf{T}\mathbf{v}_2=(1-\varphi,1)/\sqrt{\varphi+2}=\varphi^{-1}\mathbf{u}_2$ sağlanır. Hem $\mathbf{V}$ hem de $\mathbf{U}$, $\mathbf{R}_\theta=\left(\begin{smallmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{smallmatrix}\right)$ biçiminde birer döndürmedir; dolayısıyla kesme matrisi şöyle çarpanlarına ayrılır:

<!--en:47393a35-->
Geometrik olarak kesme dönüşümü düzlemi $-58.3^\circ$ döndürür, $x$ ekseni boyunca $1.618$ ve $y$ ekseni boyunca $0.618$ çarpanıyla gerer ve yalnızca $31.7^\circ$ geri döndürür. İki açının toplamı $90^\circ$ eder; çünkü $\mathbf{u}_1$, koordinatlarının yeri değiştirilmiş $\mathbf{v}_1$ vektöründen ibarettir ve bu da $\mathbf{J}=\left(\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\right)$ yer değiştirme matrisi için $\mathbf{T}^\top=\mathbf{J}\mathbf{T}\mathbf{J}$ simetrisini yansıtır.

<!--en:36678fdf-->
NumPy'ın `np.linalg.svd` işlevi el hesabımızla uyuşuyor mu? Tekil vektörler yalnızca işarete kadar belirlendiğinden (:numref:`subsec_mdl-svd-uniqueness`), aşağıdaki hücre kesme matrisini `A` olarak saklar ve önce $\mathbf{u}_1$ birinci bölgede yer alacak ve $\mathbf{U}$ öz döndürme olacak biçimde işaretleri sabitler.

<!--en:1e2c6b65-->
Tam olarak eşleşir: kütüphane, :eqref:`eq_mdl-shear-svd` içindeki iki döndürmeyle birlikte $\varphi$ ve $1/\varphi$ değerlerini döndürür.

<!--en:88c7593a-->
Aynı inşa dikdörtgen bir matris için hiç değişmeden çalışır. Satırları $(3,1)$, $(1,3)$ ve $(0,2)$ olan $3\times2$ matrisi ele alın. Gram matrisi, özdeğerleri $12\pm\sqrt{40}$ olan $\left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$ matrisidir. Bir sonraki hücre ispatın üç adımını doğrudan yürütür ($\mathbf{A}^\top\mathbf{A}$ özvektörleri, karekökler ve $\mathbf{u}_i=\mathbf{A}\mathbf{v}_i/\sigma_i$) ve sonucu `np.linalg.svd` çıktısıyla karşılaştırır.

<!--en:7c62d6a9-->
Her iki yol da $\sigma_1=\sqrt{12+\sqrt{40}}\approx4.281$ ve $\sigma_2=\sqrt{12-\sqrt{40}}\approx2.382$ değerlerini verir. İspatın vaat ettiği gibi, ileri taşınan $\mathbf{u}_i$ vektörleri ortonormal çıkar ve hem $\mathbf{U}$ hem de $\mathbf{V}$ işarete kadar kütüphanenin çıktısıyla uyuşur.

<!--en:a244dc02-->
### Teklik ve En Büyük Germe

<!--en:a52a07e5-->
Bir matrisin SVD'si tek midir? Tekil *değerler* her zaman tektir; çünkü bunlar $\mathbf{A}$ matrisinin tamamen belirlediği $\mathbf{A}^\top\mathbf{A}$ özdeğerlerinin karekökleridir. Buna karşılık tekil *vektörler* üç tür serbestliğe sahiptir:

<!--en:ceb306e0-->
* Basit (tekrarsız) bir $\sigma_i>0$ için tek seçenek $(\mathbf{u}_i,\mathbf{v}_i)\to(-\mathbf{u}_i,-\mathbf{v}_i)$ ortak işaret değişimidir. İki vektör birlikte işaret değiştirmelidir; çünkü yalnızca bir tarafın işaretini değiştirmek $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ eşitliğini bozardı.

<!--en:9390dce3-->
* İndis kümesi $\mathcal{I}$ olan katlı bir $\sigma>0$ tekil değeri için, $\mathbf{U}_{\mathcal I}=\mathbf{A}\mathbf{V}_{\mathcal I}/\sigma$ bağıntısını korumak üzere $\mathbf{U}_{\mathcal I}$ de *aynı* $\mathbf{Q}$ ile döndürülmek koşuluyla, $\mathbf{V}_{\mathcal I}$ sütunları uygun boyutta herhangi bir dik $\mathbf{Q}$ matrisiyle döndürülerek $\mathbf{V}_{\mathcal I}\mathbf{Q}$ haline getirilebilir.

<!--en:e4ef4b12-->
* $\sigma=0$ için $\mathbf{v}_{r+1},\ldots,\mathbf{v}_n$ sıfır uzayı vektörleri ile $\mathbf{u}_{r+1},\ldots,\mathbf{u}_m$ sol sıfır uzayı vektörleri :eqref:`eq_mdl-svd-dyadic` ikili toplamında yer almadığından birbirinden tamamen bağımsız olarak döndürülebilir.

<!--en:c52651fe-->
Bu serbestlik, iki sayısal kütüphanenin ya da hatta iki farklı makinedeki aynı kütüphanenin tekil vektörler için neden zıt işaretler döndürebildiğini ve kod hücrelerimizin vektörleri yazdırmadan önce neden bir işaret uzlaşısı sabitlediğini açıklar.

<!--en:96cb4a17-->
$\mathbf{A}$ matrisini çarpanlarına ayırmanın ötesinde en büyük tekil değerin doğrudan bir geometrik anlamı vardır: $\mathbf{A}$ matrisinin herhangi bir birim vektörü gerebileceği en büyük çarpandır,

<!--en:544416cb-->
Bu sonuç, :numref:`subsec_mdl-rayleigh` içindeki Rayleigh önermesinden doğrudan çıkar: önermeye göre $\mathbf{x}$ birim vektörleri üzerinde simetrik bir $\mathbf{S}$ matrisinin $\mathbf{x}^\top\mathbf{S}\mathbf{x}$ karesel biçimi, en büyük özdeğerine eşit bir değerle en büyük özvektörü tarafından maksimize edilir. $\mathbf{S}=\mathbf{A}^\top\mathbf{A}$ aldığımızda $\|\mathbf{A}\mathbf{x}\|^2=\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$ ifadesinin $\lambda_1=\sigma_1^2$ değeriyle $\mathbf{x}=\mathbf{v}_1$ noktasında maksimize edildiğini görürüz. Dolayısıyla $\sigma_1$, tam olarak :numref:`sec_linear-algebra` kapsamındaki $\|\mathbf{A}\|_2$ spektral normudur: kesme matrisi için hiçbir birim vektör $\varphi=1.618$ çarpanından fazla gerilmez ve $\mathbf{v}_1$ bu germeye ulaşır. Geriye kalan tekil değerler, önceki sağ tekil vektörler dışarıda bırakıldığında aynı maksimizasyon problemini çözer; *söndürme* (deflasyon) adı verilen bu yordam $\sigma_k=\max\{\|\mathbf{A}\mathbf{x}\| : \|\mathbf{x}\|=1,\ \mathbf{x}\perp\mathbf{v}_1,\ldots,\mathbf{v}_{k-1}\}$ biçimindedir. Hatta :exref:`ex_mdl-svd-low-rank-norms-singular-values` alıştırmasının (a) şıkkı bu mantığı tersine çevirir ve spektral teoreme başvurmaksızın yalnızca en büyük germeden yola çıkarak tüm SVD'yi inşa eder.

<!--en:f6f86406-->
### Tekil Değerler ve Özdeğerler

<!--en:4d90fcfb-->
Tekil değerler özdeğerlerle nasıl ilişkilidir? :eqref:`eq_mdl-svd` ayrışımını iki Gram matrisinde yerine koyup $\mathbf{U}^\top\mathbf{U}=\mathbf{I}$ ve $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ eşitliklerini kullanmak şunu verir:

<!--en:d41030c0-->
Her iki ifade de simetrik özayrışımlardır: sağ tekil vektörler $\mathbf{A}^\top\mathbf{A}$ özvektörleridir, sol tekil vektörler $\mathbf{A}\mathbf{A}^\top$ özvektörleridir ve $\sigma_i^2$ kareleri bu iki Gram matrisinin paylaştığı sıfırdan farklı özdeğerlerdir. $\mathbf{A}$ simetrik pozitif yarı tanımlı olduğunda SVD'si ile özayrışımı $\mathbf{U}=\mathbf{V}$ olacak biçimde çakışır.

<!--en:e2f37a27-->
Ancak diğer tüm matrisler için bu iki ayrışım birbirinden farklıdır ve tekil değerlerin özdeğer büyüklüklerine eşit olduğunu varsaymak yaygın bir hatadır. Bölümün $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ örnek matrisini ele alın; özdeğerleri her ikisi de $\sqrt5\approx2.236$ modülüne sahip $2\pm i$ sayılarıdır (:numref:`sec_mdl-eigendecompositions`). Gram matrisi $\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ ise 15 izine ve 25 determinantına sahiptir; bu da $\sigma_{1,2}^2=(15\pm5\sqrt5)/2$ ve dolayısıyla $2.236$ değerinden oldukça uzak olan $\sigma_{1,2}=(5\pm\sqrt5)/2\approx3.618,\,1.382$ sonuçlarını üretir. Yine de temiz bir özdeşlik her kare matris için bu iki listeyi birbirine bağlar:

<!--en:ed9397d1-->
Birinci eşitlik dik matrislerin determinantı $\pm1$ olduğu için, ikinci eşitlik ise determinant tüm özdeğerlerin çarpımı olduğu için geçerlidir. Ortak $|\lambda|$ modülüne sahip eşlenik bir özdeğer çifti barındıran $2\times2$ boyutlu bir matris için bu özdeşlik $|\lambda|=\sqrt{\sigma_1\sigma_2}$ olmasını zorunlu kılar; burada gerçekten de $\sqrt{3.618\cdot1.382}=\sqrt5$ sağlanır. Özdeşlik ayrıca :numref:`sec_mdl-linear-maps` kapsamındaki determinantın hacim yorumunu geri kazandırır: döndürmeler alanı korur, dolayısıyla alandaki tüm değişimi $\boldsymbol{\Sigma}$ köşegen germesi açıklar ve örnek matrisimiz birim kareyi alanı $3.618\cdot1.382=5$ olan bir paralelkenara dönüştürür.

<!--en:94ab5a4e-->
**Uygulamada SVD hesabı.** Varlık ispatımız SVD'yi $\mathbf{A}^\top\mathbf{A}$ üzerinden inşa etse de sayısal kütüphaneler bu çarpımı asla oluşturmaz. $\mathbf{A}^\top\mathbf{A}$ çarpımını oluşturmak koşul sayısının karesini alır (:numref:`subsec_mdl-condition-number`); bu da kayan nokta aritmetiğinde küçük tekil değerleri tamamen silebilir. Bunun yerine kütüphaneler, matrisi iki köşegenli (bidiagonal) biçime indirgemek için dik dönüşümleri doğrudan $\mathbf{A}$ üzerine uygular (Golub-Kahan iki köşegenlileştirmesi) ve ardından bu iki köşegenli matrisi köşegenleştirir :cite:`Golub.Van-Loan.1996`.

<!--en:a148c0ea-->
### Dört Temel Alt Uzay

<!--en:739aeb42-->
$\mathbf{A}$ hangi girdileri sıfıra çökertir ve hangi çıktılara ulaşabilir? :numref:`sec_mdl-linear-maps` içinde bu kümeleri sıfır uzayı ve sütun uzayı olarak adlandırmış, kerteyi de doğrusal bağımsız sütunların sayısı olarak tanımlamıştık. $\mathbf{U}$ ve $\mathbf{V}$ tersinir olduğundan onlarla çarpmak tüm boyutları korur; dolayısıyla $\operatorname{rank}\mathbf{A}=\operatorname{rank}\boldsymbol{\Sigma}$ olur ki bu da sıfırdan farklı köşegen elemanlarının sayısından ibarettir:

<!--en:37dfcf75-->
Başka bir deyişle kerte, çökmeden sağ kalan yönleri sayar. Bir yuvarlama toleransıyla eşleştirildiğinde (aşağıda), tekil değerleri saymak kerteyi belirlemenin sayısal olarak en güvenilir yoludur. Gauss yok etme yönteminden daha maliyetlidir ama çok daha kararlıdır: kayan nokta yuvarlama hatası gibi bir $\mathbf{E}$ bozulması hiçbir tekil değeri $\|\mathbf{E}\|_2$ değerinden fazla kaydırmaz (:numref:`subsec_mdl-eckart-young` içindeki Weyl eşitsizliği). Bu nedenle büyük ve çok küçük tekil değerler arasındaki belirgin bir boşluğa güvenilebilir.

<!--en:8c328207-->
Daha da iyisi, tekil vektörleri $r$ indisinde bölmek, doğrudan :eqref:`eq_mdl-svd-dyadic` ikili toplamından $\mathbf{A}$ matrisinin dört temel alt uzayının tümü için açık ortonormal bazlar verir:

<!--en:b076611e-->
* $\mathbf{A}$ matrisinin **sütun uzayı** (görüntü kümesi) $\operatorname{span}\{\mathbf{u}_1,\ldots,\mathbf{u}_r\}$ alt uzayıdır; çünkü her $\mathbf{A}\mathbf{x}=\sum_{i\le r}\sigma_i(\mathbf{v}_i^\top\mathbf{x})\mathbf{u}_i$ çıktısı bu vektörlerin doğrusal bir birleşimidir ve her birine $\mathbf{u}_i=\mathbf{A}(\mathbf{v}_i/\sigma_i)$ aracılığıyla ulaşılır.

<!--en:0e5550ad-->
* $\mathbf{A}$ matrisinin **sıfır uzayı** $\operatorname{span}\{\mathbf{v}_{r+1},\ldots,\mathbf{v}_n\}$ alt uzayıdır; çünkü aynı formüle göre $\mathbf{A}\mathbf{x}=\mathbf{0}$ eşitliği ancak ve ancak her $i\le r$ için $\mathbf{v}_i^\top\mathbf{x}=0$ olduğunda ($\mathbf{u}_i$ vektörleri bağımsız ve $\sigma_i$ değerleri pozitiftir), yani $\mathbf{x}$ vektörü $\mathbf{v}_1,\ldots,\mathbf{v}_r$ vektörlerine dik olduğunda sağlanır.

<!--en:fa36ab35-->
* **Satır uzayı** ($\mathbf{A}^\top$ sütun uzayı) $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_r\}$ ve **sol sıfır uzayı** ($\mathbf{A}^\top$ sıfır uzayı) $\operatorname{span}\{\mathbf{u}_{r+1},\ldots,\mathbf{u}_m\}$ alt uzayıdır; bu sonuç yalnızca $\mathbf{u}_i$ ve $\mathbf{v}_i$ rollerini değiştiren $\mathbf{A}^\top=\mathbf{V}\boldsymbol{\Sigma}^\top\mathbf{U}^\top$ ayrışımına aynı iki savın uygulanmasıyla elde edilir.

<!--en:d299833e-->
Bu bize herhangi bir doğrusal dönüşümün olağanüstü temiz bir resmini verir. Girdi uzayı birbirine dik iki parçaya ayrılır: $r$ boyutlu satır uzayı ve $(n-r)$ boyutlu sıfır uzayı. Benzer biçimde çıktı uzayı da $r$ boyutlu sütun uzayı ve $(m-r)$ boyutlu sol sıfır uzayı olarak ikiye ayrılır. Satır uzayı üzerinde $\mathbf{A}$, her $\mathbf{v}_i$ vektörünü $\sigma_i\mathbf{u}_i$ vektörüne dönüştürerek sütun uzayı üzerine bire bir ve örten bir eşleme kurar; sıfır uzayındaki her şey ise sıfıra gönderilir.

<!--en:cfd22fc9-->
Bunu önemsiz olmayan en basit durumda görmek için :numref:`sec_mdl-linear-maps` kapsamındaki tekil $\mathbf{B}=\left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ matrisini ele alın. Gram matrisi olan $\left(\begin{smallmatrix}20&10\\10&5\end{smallmatrix}\right)$, 25 ve 0 özdeğerlerine sahiptir; dolayısıyla $\sigma_1=5$, $\sigma_2=0$ ve $r=1$ olur. Dört alt uzay şu vektörlerin gerdiği doğrulardır:

<!--en:32931c56-->
Burada sütun uzayı $\mathbf{u}_1$ boyunca uzanan $y=2x$ doğrusu, sol sıfır uzayı ise $\mathbf{u}_2$ boyunca uzanan dik doğrudur. Girdi düzleminde sıfır uzayı, satır uzayını geren $(2,1)$ satırına dik olan $(1,-2)$ yönündeki doğrudur. :numref:`fig_mdl-la-svd-subspaces` genel geometriyi gösterir; :numref:`subsec_mdl-pseudoinverse` içinde göreceğimiz gibi sözde ters yalnızca satır uzayından sütun uzayına giden bu bire bir eşlemeyi ters yönde çalıştırır.

<!--en:5f330662-->
![Dört temel alt uzay. $\mathbf{A}$, $\mathbf{v}_i\mapsto\sigma_i\mathbf{u}_i$ kuralıyla $\operatorname{span}\{\mathbf{v}_1,\dots,\mathbf{v}_r\}$ satır uzayını $\operatorname{span}\{\mathbf{u}_1,\dots,\mathbf{u}_r\}$ sütun uzayı üzerine bire bir dönüştürür ve sıfır uzayını sıfıra gönderir. $\mathbf{A}^{+}$ sözde tersi (kesikli çizgi) dönüşümü $\sigma_i\mathbf{u}_i\mapsto\mathbf{v}_i$ olarak geriye doğru çalıştırır ve sol sıfır uzayını sıfıra gönderir.](../img/mdl-la-svd-subspaces.svg)

<!--en:4cc5fccf-->
**Sayısal kerte.** Kayan nokta aritmetiğinde matematiksel olarak eksik kerteli olan bir matrisin tekil değerlerinin tam anlamıyla sıfır çıkmasına güvenilemez; yuvarlama hatası tipik olarak bunun yerine $\epsilon_{\text{mach}}\sigma_1$ mertebesinde çok küçük değerler bırakır. Bu nedenle uygulamada kerte bir eşikle kararlaştırılır. NumPy'ın `np.linalg.matrix_rank` işlevi, hem en büyük tekil değerle hem de matris boyutlarıyla doğal biçimde ölçeklenen bir tolerans olan $\sigma_1\max(m,n)\,\epsilon_{\text{mach}}$ üzerindeki tekil değerleri sayar. Kertesi 2 olan $4\times4$ boyutlu bir matrisin "sıfır" tekil değerlerinin gerçekte nasıl göründüğüne bakalım.

<!--en:f4dd954c-->
İki tekil değer bir mertebesindeyken kalan ikisi saf yuvarlama gürültüsüdür: toleransın çok altında, $10^{-15}$ veya daha küçüktür. Yuvarlama rastlantısal olarak bunlardan birini tam sıfırda bırakabilir ama ikisi için birden bunu nadiren yapar. Tam sıfırları saymak bu nedenle kerteyi yanlış bildirirdi; buna karşılık eşik kullanımı gerçek kerte olan 2 değerini geri kazandırır.

<!--en:0074b762-->
## Düşük Kerteli Yaklaşıklama

<!--en:a314113a-->
### En İyi Düşük Kerteli Yaklaşıklama

<!--en:d86b51f8-->
Artık bölümün başındaki kedi fotoğrafına geri dönebiliriz: hangi yirmi kerte-bir parçayı saklamalıyız? :eqref:`eq_mdl-svd-dyadic` ikili toplamı $\mathbf{A}$ matrisinin parçalarını şimdiden en ağırdan en hafife doğru sıralar; dolayısıyla doğal aday ilk $k$ terimi tutmaktır. Bu da *budanmış SVD* ifadesini verir:

<!--en:aa89522a-->
$\mathbf{A}_k$ matrisinin kertesi en fazla $k$ olur ve onu saklamak $mn$ yerine yalnızca $k$ tekil değer, $m$ uzunluğunda $k$ sütun ve $n$ uzunluğunda $k$ sütun olmak üzere toplam $k(m+n+1)$ sayı gerektirir. $k=20$ seçilen $400\times500$ fotoğrafımız için bu, 200 000 sayı içinden 18 020 sayıdır. İki soru hemen ortaya çıkar: yaklaşıklama hatası ne kadar büyüktür ve daha akıllıca seçilmiş kerte-$k$ bir matris daha da iyisini yapabilir mi?

<!--en:93f91be8-->
**Tekil değerler cinsinden matris normları.** Yaklaşıklama hatasını ölçmek için bir matris normuna gereksinim duyarız. :numref:`sec_linear-algebra` kapsamındaki $\|\mathbf{A}\|_F^2=\sum_{ij}a_{ij}^2$ Frobenius normu, $\mathbf{A}$ sütunlarının uzunluk karelerini, yani $\mathbf{A}^\top\mathbf{A}$ matrisinin köşegen elemanlarını toplar; dolayısıyla $\|\mathbf{A}\|_F^2=\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$ olur. SVD'yi yerine koyup $\mathbf{V}$ matrisini karşı tarafa taşımak için izin döngüsel özelliğini (:numref:`sec_mdl-linear-maps`) kullandığımızda şunu buluruz:

<!--en:66067072-->
Frobenius normu bu nedenle tekil değerlerin kareleri toplamının kareköküdür; bu da herhangi bir taraftan dik bir matrisle çarpmanın onu asla değiştirmediğini hemen söyler. Kesme matrisi için $1+1+0+1=3=\varphi^2+\varphi^{-2}$ sağlanır. Bu arada spektral norm, :eqref:`eq_mdl-sigma1-variational` uyarınca yalnızca en büyük tekil değerdir: $\|\mathbf{A}\|_2=\sigma_1$.

<!--en:c18b13f4-->
Her iki norm da tekil değerler cinsinden ifade edildiğine göre doğrusal cebirin merkezi yaklaşıklama teoremini ifade edebiliriz.

<!--en:93d32511-->
**Teorem (Eckart-Young-Mirsky).** *$i>r$ için $\sigma_i=0$ olsun. Her $k\ge0$ için kertesi en fazla $k$ olan bir matrisle ulaşılabilecek en küçük spektral norm hatası,*

<!--en:2208ecb1-->
*ve en küçük karesel Frobenius hatası $\min_{\operatorname{rank}\mathbf{B}\le k}\|\mathbf{A}-\mathbf{B}\|_F^2=\sum_{i>k}\sigma_i^2$ değeridir. Her iki minimuma da $\mathbf{B}=\mathbf{A}_k$ budanmış SVD'sinde ulaşılır.*

<!--en:d4bf4831-->
Kısacası, kerte-$k$ hiçbir matris her iki normda da budanmış SVD'yi geçemez: en iyi kerte-$k$ yaklaşıklaması, dışarıda bıraktığı ilk tekil değer kadar (spektral normda) ya da dışarıda bırakılan tüm tekil değerlerin birleşik enerjisi kadar (Frobenius normunda) hata yapar. Eckart ve Young Frobenius durumunu ispatladı :cite:`Eckart.Young.1936`; Mirsky ise daha sonra bunu her iki taraftan dik çarpmaya göre değişmez olan her norma genişletti :cite:`Mirsky.1960`. Önce spektral norm sınırını ispatlıyoruz; ardından Frobenius sınırı, aynı savdan doğrudan çıkan tek bir ek bileşenle, yani Weyl eşitsizliğiyle temiz biçimde elde edilir.

<!--en:fcfbd92f-->
Genel ispatı yazmadan önce $n=3$ ve $k=1$ durumunu gözünüzde canlandırın. Kertesi bir olan herhangi bir $\mathbf{B}$ matrisi tüm bir girdi düzlemini sıfıra çökertirken, $\mathbf{A}$ matrisinin en büyük iki sağ tekil vektörü başka bir düzlemi gerer. $\mathbb{R}^3$ uzayında başlangıç noktasından geçen iki düzlem en az bir doğru boyunca kesişmek zorundadır. Bu doğru boyunca $\mathbf{B}$ sıfır üretirken $\mathbf{A}$ her vektörü en az $\sigma_2$ kadar gerer; dolayısıyla $\mathbf{A}-\mathbf{B}$ farkı bir birim vektörü en az $\sigma_2$ kadar germek zorundadır (:numref:`fig_mdl-la-svd-dimension-count`). Aşağıdaki ispat bu boyut sayımını $n$ boyuta taşır.

<!--en:c04b9e2f-->
![$n=3$, $k=1$ için Eckart-Young arkasındaki boyut sayımı: $\ker\mathbf{B}$ düzlemi ile en büyük iki sağ tekil vektör tarafından gerilen düzlem bir doğru boyunca kesişmek zorundadır. Bu doğru üzerinde $\mathbf{B}$ sıfırlanırken $\mathbf{A}$ en az $\sigma_2$ kadar germeye devam eder.](../img/mdl-la-svd-dimension-count.svg)

<!--en:900e34e7-->
**İspat (spektral norm).** *Birincisi, budama $\sigma_{k+1}$ değerine ulaşır.* $\mathbf{A}-\mathbf{A}_k=\sum_{i>k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ artığı, en büyük tekil değeri $\sigma_{k+1}$ olmak üzere zaten tıkız SVD biçimindedir; dolayısıyla :eqref:`eq_mdl-sigma1-variational` uyarınca $\|\mathbf{A}-\mathbf{A}_k\|_2=\sigma_{k+1}$ olur. Benzer biçimde :eqref:`eq_mdl-frobenius-singular` ifadesi $\|\mathbf{A}-\mathbf{A}_k\|_F^2=\sum_{i>k}\sigma_i^2$ verir.

<!--en:7357527d-->
*İkincisi, kertesi en fazla $k$ olan hiçbir matris daha iyisini yapamaz.* $k\ge r$ ise hata sıfırdır ve ispatlanacak bir şey yoktur; bu nedenle $k<r$ olduğunu varsayın ve $\operatorname{rank}\mathbf{B}\le k$ olsun. Kerte-sıfırlık uyarınca (:numref:`sec_mdl-linear-maps`), $\mathcal{K}=\ker\mathbf{B}$ sıfır uzayının boyutu en az $n-k$ olur. Bu sırada en büyük $k+1$ sağ tekil vektörün germesi olan $\mathcal{V}=\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_{k+1}\}$ alt uzayının boyutu $k+1$ kadardır. Bu iki boyutun toplamı $n$ değerini aştığından alt uzaylar sıfırdan farklı ortak bir vektör paylaşmak zorundadır:

<!--en:adafd794-->
burada eşitlik iki alt uzay için boyut formülüdür ve eşitsizlik $\dim(\mathcal{K}+\mathcal{V})\le n$ özelliğini kullanır. (Boyut formülünü doğrulamak için $\mathcal{K}\cap\mathcal{V}$ bazını ayrı ayrı bir $\mathcal{K}$ bazına ve bir $\mathcal{V}$ bazına genişletin; birleştirilmiş vektörler doğrusal bağımsızdır, $\mathcal{K}+\mathcal{V}$ toplamını gerer ve sayıları $\dim\mathcal{K}+\dim\mathcal{V}-\dim(\mathcal{K}\cap\mathcal{V})$ olur.) Bir $\mathbf{x}\in\mathcal{K}\cap\mathcal{V}$ birim vektörü seçin ve $\sum_i c_i^2=1$ olmak üzere $\mathbf{x}=\sum_{i\le k+1}c_i\mathbf{v}_i$ biçiminde açın. Bu durumda $\mathbf{B}\mathbf{x}=\mathbf{0}$ olur ve $\mathbf{u}_i$ vektörlerinin ortonormalliğiyle birlikte $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ bağıntısını kullandığımızda,

<!--en:45c3494d-->
Dolayısıyla $\|\mathbf{A}-\mathbf{B}\|_2\ge\|(\mathbf{A}-\mathbf{B})\mathbf{x}\|=\|\mathbf{A}\mathbf{x}\|\ge\sigma_{k+1}$ elde edilir. $\blacksquare$

<!--en:f49f1112-->
Geometriyi tek bir cümlede tekrarlamaya değer: kerte-$k$ herhangi bir rakip $\mathbf{B}$ matrisi, en büyük $k+1$ sağ tekil vektörün germesi içindeki en az bir yönü yok etmek zorundadır ve $\mathbf{A}$ bu germedeki her yönü en az $\sigma_{k+1}$ kadar gerer. $k=1$ ile $\mathbf{T}$ kesme matrisi için $\mathbf{T}_1=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}\varphi&\varphi^2\\1&\varphi\end{smallmatrix}\right)\approx\left(\begin{smallmatrix}0.724&1.171\\0.447&0.724\end{smallmatrix}\right)$ budaması her iki normda da $1/\varphi=0.618$ kadar hata yapar (artığın kertesi birdir, dolayısıyla spektral ve Frobenius normları çakışır) ve kerte-bir hiçbir matris daha fazla yaklaşamaz.

<!--en:6c64e862-->
Teoremi Frobenius normu için tamamlamak üzere önce az önce ispatladığımız spektral norm sınırından genel bir bozulma eşitsizliği çıkarıyoruz.

<!--en:0f64085d-->
**Lemma (tekil değerler için Weyl eşitsizliği).** *Aynı şekle sahip herhangi iki $\mathbf{X},\mathbf{Y}$ matrisi ve $i+j-1\le\min(m,n)$ koşulunu sağlayan $i,j\ge1$ indisleri için,*

<!--en:f2c571f5-->
**İspat.** $\mathbf{X}_{i-1}$ ve $\mathbf{Y}_{j-1}$, :eqref:`eq_mdl-truncated-svd` kapsamındaki budanmış SVD'ler olsun ($\mathbf{X}_0=\mathbf{0}$ olmak üzere). Bunların $\mathbf{X}_{i-1}+\mathbf{Y}_{j-1}$ toplamının kertesi en fazla $i+j-2$ olur; dolayısıyla spektral norm alt sınırını $k=i+j-2$ ile $\mathbf{X}+\mathbf{Y}$ toplamına uygulamak $\sigma_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\|\mathbf{X}+\mathbf{Y}-\mathbf{X}_{i-1}-\mathbf{Y}_{j-1}\|_2$ eşitsizliğini verir. Üçgen eşitsizliği ve Eckart-Young teoreminin ulaşılabilirlik yarısı uyarınca sağ taraf en fazla $\|\mathbf{X}-\mathbf{X}_{i-1}\|_2+\|\mathbf{Y}-\mathbf{Y}_{j-1}\|_2=\sigma_i(\mathbf{X})+\sigma_j(\mathbf{Y})$ kadardır. $\blacksquare$

<!--en:b4337401-->
Sözlü olarak, $\mathbf{X}$ matrisine $\mathbf{Y}$ eklemek $(i+j-1)$. tekil değeri $\mathbf{X}$ matrisinin $i$. tekil değerinin üzerine en fazla $\sigma_j(\mathbf{Y})$ kadar çıkarabilir. $j=1$ koyup eşitsizliği her iki yönde uygulamak, bir matrisi $\mathbf{Y}$ kadar bozmanın hiçbir tekil değeri $\|\mathbf{Y}\|_2$ değerinden fazla hareket ettirmediğini gösterir :cite:`Horn.Johnson.2012`; :exref:`ex_mdl-svd-low-rank-weyl-perturbation` alıştırması ayrıntıları işler.

<!--en:d75344c7-->
**İspat (Frobenius normu).** Weyl lemmasını $\mathbf{X}=\mathbf{A}-\mathbf{B}$, $\mathbf{Y}=\mathbf{B}$ ve $j=k+1$ ile uygulayın. $\operatorname{rank}\mathbf{B}\le k$ olduğundan $\sigma_{k+1}(\mathbf{B})=0$ olur; bu da her $i\ge1$ için $\sigma_{k+i}(\mathbf{A})\le\sigma_i(\mathbf{A}-\mathbf{B})$ verir. Karelerini alıp $i$ üzerinden topladıktan sonra :eqref:`eq_mdl-frobenius-singular` bağıntısını uyguladığımızda,

<!--en:5abcff95-->
elde edilir ve $\mathbf{A}_k$ budaması bu sınıra ulaşır. $\blacksquare$

<!--en:1cadbd57-->
**Minimize edicinin tekliği.** İnce bir fark bu iki normu birbirinden ayırır. Spektral normda $k\ge1$ ve $\sigma_{k+1}>0$ olduğunda en iyi kerte-$k$ yaklaşıklaması asla tek değildir: $\mathbf{A}=\operatorname{diag}(3,2,1)$ ve $k=1$ için $|t|\le1$ koşulunu sağlayan her $\mathbf{B}=\operatorname{diag}(3+t,0,0)$ matrisi $\|\mathbf{A}-\mathbf{B}\|_2=\max(|t|,2,1)=2=\sigma_2$ verir. Buna karşılık Frobenius normunda $\sigma_k>\sigma_{k+1}$ veya $\sigma_{k+1}=0$ olduğu her durumda (ikinci durumda $\mathbf{A}_k=\mathbf{A}$ olur) $\mathbf{A}_k$ *tek* minimize edicidir :cite:`Golub.Van-Loan.1996`. Bu teklik, bir sonraki adımda karşılaşacağımız temel bileşenler analizinin Frobenius normunda formüle edilmesinin nedenlerinden biridir.

<!--en:c4480424-->
Şimdi teoremi $400\times500$ kedi fotoğrafımız üzerinde sınayalım. Eckart-Young her budamanın spektral hatasını $\sigma_{k+1}$ değerine sabitler, ancak gerçek bir görüntünün tekil değerlerinin ne kadar hızlı azaldığını ya da doğal bir kerte-$k$ rakibin ne kadar daha kötü başarım gösterdiğini bize söylemez. Aşağıdaki hücre `img/cat1.jpg` dosyasını yükler, kırmızı, yeşil ve mavi için standart parlaklık ağırlıklarını kullanarak gri tonlamaya dönüştürür ve `np.einsum` ile budamaları oluşturur (bu işlev girdilerini çarpar ve oktan sonra yer almayan her indis üzerinden toplam alır; `Vt` matrisinin $i$. satırı $\mathbf{v}_i^\top$
olduğundan `'i,mi,in->mn'` ikili toplamı hesaplar).

<!--en:ae5b5bb0-->
Spektral hata garanti edildiği gibi her kertede $\sigma_{k+1}$ ile eşleşir ve kerte 20, %8 bağıl hatayla sayıların yalnızca %9 kadarını saklar. :numref:`fig_mdl-la-eckart-young` içinde kedi, kerte 1 düzeyinde parlak bir bulanıklık, kerte 5 düzeyinde dört patili seçilebilir bir silüet ve kerte 20 düzeyinde kuşkuya yer bırakmayacak biçimde sırtüstü yatan bir kedi olarak görünür. Sol panel neden bu kadar az parçanın yettiğini ortaya koyar: ilk yüz indis boyunca tekil değerler kabaca $\sigma_i\propto i^{-1.1}$ biçiminde bir kuvvet yasasına göre azalır.

<!--en:af0703e5-->
![$400\times500$ bir fotoğraf üzerinde Eckart-Young. Sol: tekil değerler kabaca bir kuvvet yasasına göre düşer (log-log eksenler; taralı bant kerte-20 panelinde tutulan yirmi değeri işaretler). Sağ: bağıl Frobenius hataları ve özgün sayıların sakladıkları $k(m+n+1)/mn$ kesriyle birlikte $\mathbf{A}_k$ budamaları.](../img/mdl-la-eckart-young.svg)

<!--en:b59687a6-->
**Enerji oranı.** Frobenius hata formülü $k$ seçimi için uygulamalı bir kural verir. Kerte-$k$ budamanın koruduğu toplam karesel "enerji" $\sum_i\sigma_i^2$ kesri şöyledir:

<!--en:89a75956-->
yani bağıl Frobenius hatası, bir eksi enerji oranının kareköküdür. Enerjinin %95 kadarını korumak bu nedenle $\sqrt{0.05}\approx22\%$ bağıl hataya karşılık gelirken, %99 korumak hatayı %10 düzeyine indirir. Yine de bu oranı dikkatle okumak gerekir. Fotoğraf üzerinde yalnızca $\sigma_1^2$ tek başına enerjinin %89 kadarını açıklar; çünkü sabit bir görüntünün kertesi birdir (tüm satırlar özdeştir) ve fotoğrafın ortalama parlaklığı büyüktür, dolayısıyla ilk ikili terim çoğunlukla bu ortalamayı yakalar. Kerte 4 şimdiden enerjinin %95 kadarını korurken (%21 bağıl hatayla), ortalama piksel değerini çıkardığımızda %95 düzeyine ulaşmak 4 yerine kerte 8 gerektirir (:numref:`subsec_mdl-spectrum-control` içinde doğruladığımız gibi). Her zaman $\sigma_1$ değerine sıfırdan farklı bir ortalamanın baskın olup olmadığını kontrol edin ya da tıpkı temel bileşenler analizinin yaptığı gibi önce ortalamayı çıkarın.

<!--en:36b18338-->
Eckart-Young yaklaşımının saf bir kerte-20 şemasına göre ne kadar kazanç sağladığını görmek için hücrenin son satırları fotoğrafın en büyük norma sahip 20 gerçek sütununu seçer ve her sütunu bunların germesi üzerine izdüşürür (bir matrise kendi satır ve sütunlarının alt kümelerini kullanarak yaklaşan CUR ayrışımlarının arkasındaki fikir). Bağıl hatası 0.31 olup budanmış SVD'nin 0.08 hatasından neredeyse dört kat daha kötüdür.

<!--en:d2716bb4-->
**Gürültü giderme olarak budama.** Bir SVD'yi budamanın tek nedeni sıkıştırma değildir; gürültü giderme bir diğer nedendir. Gözlemlenen bir $m\times n$ matrisin ($m\le n$), düşük kerteli bir işaret ile rastgele gürültünün toplamından oluştuğunu varsayın: $\mathbf{A}=\mathbf{B}+\mathbf{N}$; burada $\mathbf{N}$ elemanları sıfır ortalama ve $\sigma_{\text{noise}}$ standart sapmasıyla bağımsızdır. :numref:`subsec_mdl-sample-covariance-mp` kapsamındaki Marchenko-Pastur yasası $\mathbf{N}\mathbf{N}^\top/n$ matrisine uygulandığında, büyük bir gürültü matrisinin tekil değerleri $[(\sqrt n-\sqrt m)\sigma_{\text{noise}},(\sqrt n+\sqrt m)\sigma_{\text{noise}}]$ aralığının içinde yoğunlaşır. Tekil değerleri üst kenarın belirgin biçimde üzerine çıkan işaret bileşenleri gürültü yığınından temizce ayrılırken, daha zayıf olanlar onun içinde kaybolur. Gürültü düzeyi bilinen kare matrisler için Gavish ve Donoho, asimptotik olarak en uygun katı eşiğin $2\sqrt n\,\sigma_{\text{noise}}$ gürültü sınırının biraz üzerinde oturan $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}\approx2.309\sqrt n\,\sigma_{\text{noise}}$ olduğunu ispatlamıştır :cite:`Gavish.Donoho.2014`. :exref:`ex_mdl-svd-low-rank-optimal-hard-threshold` alıştırması $4/\sqrt3$ sabitini türetir.

<!--en:d5af3c15-->
### Temel Bileşenler Analizi

<!--en:713127de-->
Örnekleri $n$ veri noktası ve $d$ öznitelikten oluşan $\mathbf{X}\in\mathbb{R}^{n\times d}$ matrisinin satırları olan bir veri kümesi verildiğini varsayalım. Çoğu zaman verideki değişimin büyük kısmı yalnızca birkaç yön boyunca uzanır. İki doğal soru ortaya çıkar: hangi birim yön verinin en büyük varyansını yakalar ve hangi $k$ boyutlu afin alt uzay noktalara en küçük karesel hatayla yaklaşır? Şaşırtıcı biçimde her iki sorunun da yanıtı bire bir aynıdır ve yalnızca merkezlenmiş verinin budanmış SVD'sidir.

<!--en:b9629589-->
**Merkezleme.** Önce dik izdüşüm operatörü $\mathbf{P}$ olan herhangi bir $k$ boyutlu alt uzayı sabitleyin ve hangi $\mathbf{c}$ kaydırmasının $\sum_i\|(\mathbf{I}-\mathbf{P})(\mathbf{x}_i-\mathbf{c})\|^2$ toplam karesel yeniden oluşturma hatasını minimize ettiğini sorun. Bu amaç fonksiyonu $\mathbf{c}$ değişkeninde dışbükey bir karesel biçimdir ve $-2(\mathbf{I}-\mathbf{P})\sum_i(\mathbf{x}_i-\mathbf{c})$ gradyanı $\mathbf{P}$ seçimi ne olursa olsun $\mathbf{c}=\bar{\mathbf{x}}$ örneklem ortalamasında sıfırlanır. En iyi afin alt uzay bu nedenle her zaman ortalamadan geçer; dolayısıyla işe veriyi *merkezleyerek* başlarız: $\tilde{\mathbf{X}}=\mathbf{X}-\mathbf{1}\bar{\mathbf{x}}^\top$. Deneysel kovaryansı simetrik pozitif yarı tanımlı $\mathbf{C}=\tfrac1n\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ matrisidir. (Yansız $\tfrac1{n-1}$ çarpanını kullanmak her özdeğeri özdeş biçimde yeniden ölçekler ve ne temel yönleri ne de açıkladıkları varyans kesrini değiştirir.)

<!--en:8c725c8f-->
**Önerme (Rayleigh üzerinden PCA).** *Tüm $\mathbf{w}$ birim vektörleri üzerinde $\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$ izdüşürülmüş varyansı, $\mathbf{C}$ matrisinin en büyük özvektörü, yani $\tilde{\mathbf{X}}$ matrisinin en büyük sağ tekil vektörü $\mathbf{v}_1$ tarafından $\sigma_1^2/n$ en büyük varyansıyla maksimize edilir.*

<!--en:bb618499-->
**İspat.** Merkezlenmiş bir noktayı $\mathbf{w}$ üzerine izdüşürmek $\tilde{\mathbf{x}}^\top\mathbf{w}$ skaler koordinatını verir; bunun deneysel varyansı $\tfrac1n\sum_i(\tilde{\mathbf{x}}_i^\top\mathbf{w})^2=\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$ olur. :numref:`subsec_mdl-rayleigh` kapsamındaki Rayleigh önermesi uyarınca bu karesel biçim $\lambda_1(\mathbf{C})$ değeriyle $\mathbf{C}$ matrisinin en büyük özvektörü tarafından maksimize edilir. :eqref:`eq_mdl-svd-gram` uyarınca $\mathbf{C}=\tfrac1n\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$ olduğundan, $\mathbf{C}$ özvektörleri $\tilde{\mathbf{X}}$ matrisinin $\mathbf{v}_i$ sağ tekil vektörleridir ve özdeğerleri $\sigma_i^2/n$ sayılarıdır. $\blacksquare$

<!--en:f94c8024-->
$\mathbf{v}_1$ vektörüne dik birim vektörler arasında varyans $\mathbf{v}_2$ tarafından maksimize edilir ve tümevarımla devam etmek, $i$. bileşeni $\sigma_i^2/n$ varyansını açıklayan en büyük $k$ *temel yönü* ($\mathbf{v}_1,\ldots,\mathbf{v}_k$) verir. Şimdi yeniden oluşturma hatasını kontrol edin. Merkezlenmiş her noktayı $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_k\}$ üzerine izdüşürmek, $\tilde{\mathbf{X}}$ matrisini sağdan $\mathbf{V}_k\mathbf{V}_k^\top$ ile çarpmaya karşılık gelir. $\mathbf{V}^\top\mathbf{V}_k$ birim matrisin ilk $k$ sütununu seçtiğinden,

<!--en:e55917e2-->
En büyük $k$ temel yön üzerine izdüşüm yapmak bu nedenle merkezlenmiş verinin kerte-$k$ budanmış SVD'sini almakla özdeştir. Frobenius normundaki Eckart-Young teoremi gereği başka hiçbir izdüşüm, hatta başka hiçbir kerte-$k$ matris merkezlenmiş noktaları daha küçük karesel hatayla yeniden oluşturamaz. Atılan $\sum_{i>k}\sigma_i^2/n$ varyansı ortalama karesel yeniden oluşturma hatasına eşittir ve açıklanan varyans oranı da $\tilde{\mathbf{X}}$ matrisinin :eqref:`eq_mdl-energy-ratio` enerji oranından ibarettir.

<!--en:ace4706c-->
:numref:`fig_mdl-la-pca`, $\pi/5=36^\circ$ döndürülmüş eksenler boyunca standart sapmaları 3 ve 0.8 olan 300 noktalık bir bulutu iki temel ekseniyle birlikte gösterir. Anakütlede birinci yön varyansın $9/9.64\approx93.4\%$ kısmını barındırır ve uzun eksenle hizalanır. Aşağıdaki hücre 300 noktalık sonlu bir örneklemin bu değerleri ne kadar doğru geri elde ettiğini kontrol eder.

<!--en:45926ed7-->
![$36^\circ$ döndürülmüş eksenler boyunca standart sapmaları 3 ve 0.8 olan, $(1,0.6)$ merkezli 300 noktalık bir bulut ve ortalamadan çizilen, her biri iki standart sapma ($2\sigma_i/\sqrt{n}$) uzunluğundaki temel eksenleri. Birinci eksen en büyük varyans yönünü gösterir.](../img/mdl-la-pca.svg)

<!--en:eb56a887-->
Rastgele çekilişler boyunca birinci temel yön varyansın kabaca %91 ile %95 arasını açıklar ve gerçek uzun eksenin birkaç derece yakınına düşer. Ancak veriyi merkezlemeyi unutursak, ortalamanın kayması noktaların yayılımını aştığı anda birinci tekil vektör bulutun ortalamasına doğru savrulur; artık bulutun *nasıl* değiştiğini değil *nerede* oturduğunu betimler. :exref:`ex_mdl-svd-low-rank-centering-pca` alıştırması bu etkiyi nicelleştirir.

<!--en:cb16e640-->
## SVD ile Doğrusal Sistemlerin Çözümü

<!--en:a8b1ed70-->
### Sözde Ters ve En Küçük Kareler

<!--en:4e9c3e4a-->
Bilinmeyenden fazla denkleme sahip bir $\mathbf{A}\mathbf{x}=\mathbf{b}$ doğrusal sisteminin genellikle tam çözümü yokken, bilinmeyenden az denkleme sahip bir sistemin sonsuz sayıda çözümü vardır. Her iki durumda da :numref:`sec_mdl-geometry-linear-algebraic-ops` içinde tanıtılan en küçük kareler çözümünü ararız (hedefi $\mathbf{y}$ yerine $\mathbf{b}$ olarak yazarak):

<!--en:95b8d1f1-->
ve birden fazla $\mathbf{x}$ aynı en küçük artığa ulaştığında bunlar arasından en küçük norma sahip olanı seçeriz.

<!--en:5f298f1e-->
Önce en basit eksik belirlenmiş örneği ele alın: iki bilinmeyenli tek bir denklem, $x_1+x_2=2$. Çözümleri tüm bir doğru oluşturur ve doğru üzerindeki her noktada artık sıfırdır. Doğru üzerindeki hangi noktayı seçmeliyiz? Burada $\mathbf{A}=(1\;\;1)$ olup sıfırdan farklı tek bir $\sigma_1=\sqrt2$ tekil değerine, $\mathbf{v}_1=(1,1)/\sqrt2$ sağ tekil vektörüne ve $u_1=1$ değerine sahiptir. Denklem $\mathbf{x}$ vektörünün $\mathbf{v}_1$ boyunca koordinatını $\sqrt2$ değerine sabitlerken, $\mathbf{v}_2=(1,-1)/\sqrt2$ sıfır uzayı yönündeki koordinat artığı hiç etkilemez. Bu serbest koordinatı sıfıra eşitlemek, başlangıç noktasından doğruya indirilen dikmenin ayağı olan ve normu $\sqrt2$ eden $(1,1)$ noktasını verir; diğer her $(1+t,1-t)$ çözümü kesin olarak daha büyük $2+2t^2$ norm karesine sahiptir (:numref:`fig_mdl-la-min-norm`).

<!--en:b8a0c51e-->
![Tek denklem ve iki bilinmeyenle en küçük kareler. Doğrunun her noktası $x_1+x_2=2$ denklemini çözer; sözde ters başlangıç noktasına en yakın olanı, yani dikmenin ayağını döndürür.](../img/mdl-la-min-norm.svg)

<!--en:1f796974-->
Genel kural yalnızca sıfırdan farklı her tekil değerin çarpmaya göre tersini alır ve dik çarpanların devriğini alır. $\mathbf{A}$ matrisinin *Moore-Penrose sözde tersi* şöyledir:

<!--en:63f78361-->
burada $\boldsymbol{\Sigma}^{+}$, $\boldsymbol{\Sigma}$ matrisinin devrik şekli olan $n\times m$ şekline sahiptir. Geometrik olarak $\mathbf{A}^{+}$, tersine çevrilebilen her germeyi tersine çevirir ve sol sıfır uzayını sıfıra gönderir. Kesme matrisi için $\mathbf{T}^{+}=\mathbf{T}^{-1}=\left(\begin{smallmatrix}1&-1\\0&1\end{smallmatrix}\right)$ olur; $\mathbf{A}=(1\;\;1)$ için $\mathbf{A}^{+}=\mathbf{v}_1\sigma_1^{-1}u_1=(\tfrac12,\tfrac12)^\top$ olduğundan $\mathbf{A}^{+}\cdot2=(1,1)$ bulunur.

<!--en:81e3b766-->
**Önerme (en küçük normlu en küçük kareler).** *$\|\mathbf{A}\mathbf{x}-\mathbf{b}\|$ farkını minimize eden tüm vektörler arasında en küçük norma sahip tek çözüm $\hat{\mathbf{x}}=\mathbf{A}^{+}\mathbf{b}$ vektörüdür.*

<!--en:e0de77af-->
**İspat.** $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ ve $\mathbf{c}=\mathbf{U}^\top\mathbf{b}$ koyarak tekil bazlara değişken değiştirin. $\mathbf{U}$ dik olduğundan Öklid normlarını korur; dolayısıyla

<!--en:0e7f86a1-->
Tekil bazlara döndürmek sistemi bağımsız skaler denklemlere ayırır. Birinci toplam $i\le r$ için $y_i=c_i/\sigma_i$ seçilerek terim terim minimize edilir. İkinci toplam, $\mathbf{b}$ vektörünün sütun uzayı dışında kalan ve hiçbir $\mathbf{x}$ seçiminin küçültemeyeceği bileşeni olan sabit bir sayıdır. Bu sırada $i>r$ için $y_i$ koordinatları artığa hiç girmez ve $\|\mathbf{x}\|=\|\mathbf{y}\|$ olduğundan bunları sıfıra eşitlemek en küçük normlu tek minimize ediciyi verir. Bu seçim $\mathbf{y}=\boldsymbol{\Sigma}^{+}\mathbf{c}$ olup geriye $\hat{\mathbf{x}}=\mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top\mathbf{b}=\mathbf{A}^{+}\mathbf{b}$ olarak çevrilir. $\blacksquare$

<!--en:35587565-->
Tekil bazlarda artığı minimize etmek ile normu minimize etmek tamamen ayrık koordinatları yönetir ($i\le r$ karşısında $i>r$); bu sayede iki hedefe aynı anda ulaşılır. $\mathbf{A}$ kare ve tersinir olduğunda her $\sigma_i$ pozitiftir ve $\mathbf{A}^{+}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top=\mathbf{A}^{-1}$ olur. Ne var ki aynı formül en küçük karelerin temel tehlikesini de açığa çıkarır: çok küçük bir $\sigma_i$ değerine bölmek, $\mathbf{b}$ içindeki $\mathbf{u}_i$ yönlü herhangi bir gürültüyü $1/\sigma_i$ ile çarpar.

<!--en:a18ef6a0-->
İki standart çözüm bu kararsız yönleri dizginler. *Ridge regresyonu* $\lambda>0$ için $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2+\lambda\|\mathbf{x}\|^2$ toplamını minimize ederek $\mathbf{x}_\lambda=(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b}$ çözümünü verir. *Budanmış sözde ters* $\mathbf{x}_k$ ise bunun yerine $\mathbf{A}^{+}\mathbf{b}$ toplamının yalnızca ilk $k$ tekil terimini tutar. SVD'yi yerine koyup $\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I}=\mathbf{V}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}+\lambda\mathbf{I})\mathbf{V}^\top$ eşitliğine dikkat ettiğimizde her iki çözüm de saydam bir süzgeç biçimi alır:

<!--en:3b731726-->
Her ikisi de düzenlileştirilmemiş $\mathbf{u}_i^\top\mathbf{b}/\sigma_i$ sözde ters terimlerinden başlar. Ridge regresyonu $i$. bileşeni, $\sigma_i^2\gg\lambda$ olduğunda 1 yakınında kalan ve $\sigma_i^2\ll\lambda$ olduğunda 0 değerine doğru küçülen düzgün $\sigma_i^2/(\sigma_i^2+\lambda)$ süzgeç çarpanıyla ölçekler; budama ise 1 veya 0 değerlerinden oluşan keskin bir basamak fonksiyonu uygular. $\lambda=1$ için $3$, $1$ ve $0.3$ tekil değerleri sırasıyla $0.9$, $0.5$ ve $0.083$ süzgeç çarpanlarını alır. Karesel kayıpla eğitilen doğrusal bir model için ağırlık sönümü (:numref:`sec_weight_decay`) tam olarak ridge regresyonudur ve bu süzgeç çarpanları onun hangi yönleri sönümlediğini açıkça gösterir.

<!--en:52285a07-->
**Normal denklemler.** En küçük karelere giden klasik ders kitabı yolu $\mathbf{A}^\top\mathbf{A}\mathbf{x}=\mathbf{A}^\top\mathbf{b}$ normal denklemlerini çözer. Herhangi bir $\mathbf{A}$ için bu denklemin çözümleri en küçük kareler minimize edicileridir ($\mathbf{A}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})=\mathbf{0}$ eşitliği artığın sütun uzayına dik olduğunu söylediğinden) ve $\mathbf{A}$ tam sütun kertesine sahip olduğu her durumda çözüm tektir. Ancak sayısal olarak $\mathbf{A}^\top\mathbf{A}$ oluşturmak kötü bir fikirdir; çünkü koşul sayısının karesini alır (:numref:`subsec_mdl-condition-number`). Modern kütüphaneler bu nedenle en küçük kareler problemlerini bunun yerine SVD veya bir QR çarpanlara ayırması üzerinden çözer.

<!--en:e3b138d3-->
Sözde tersi bir aşırı belirlenmiş ve bir eksik belirlenmiş sistem üzerinde sınayalım. Birincisi $t=1,2,3,4$ noktalarındaki dört $\mathbf{b}=(6,5,7,10)$ gözlemine bir $b\approx x_1+x_2 t$ doğrusu uydurur; ikincisi ise tek denklemimiz olan $x_1+x_2=2$ sistemidir.

<!--en:b54fea9d-->
Sözde ters ile `np.linalg.lstsq`, $\sqrt{4.2}\approx2.049$ artığıyla uydurulan $3.5+1.4t$ doğrusu üzerinde uyuşur; tek denklem içinse sözde ters dikmenin ayağı olan $(1,1)$ noktasını döndürür.

<!--en:57bea96c-->
### Koşul Sayısı

<!--en:c66e5bf6-->
Uygulamada doğrusal bir sistemin elemanları gürültülü ölçümlerden veya sonlu duyarlıklı yuvarlamadan gelir. Hesaplanmış bir çözüme güvenmeden önce verideki çok küçük bir değişikliğin yanıtı ne kadar değiştirebileceğini bilmemiz gerekir. Basit bir $2\times2$ sistem büyütmenin ne kadar çarpıcı olabileceğini ortaya koyar. $\mathbf{K}=\left(\begin{smallmatrix}1&1\\1&1.0001\end{smallmatrix}\right)$ ve $\mathbf{b}=(2,2.0001)$ ile $\mathbf{K}\mathbf{x}=\mathbf{b}$ sistemini ele alın. Tam çözümü $\mathbf{x}=(1,1)$ vektörüdür. Şimdi $b_2$ bileşenini yalnızca $10^{-4}$ kadar dürterek $2.0002$ yapın: çözüm bir anda $(0,2)$ noktasına sıçrar. Verideki $10^5$ içinde yaklaşık üç parçalık bir bozulma yanıtı baştan aşağı değiştirmiştir. $\mathbf{K}$ matrisinin yaklaşık $2.00005$ ve $5\times10^{-5}$ olan tekil değerleri bunun nedenini bize söyler.

<!--en:086baca6-->
Kertesi $r$ olan bir $\mathbf{A}$ matrisinin *koşul sayısı*, sıfırdan farklı en büyük tekil değerinin en küçük tekil değerine oranıdır:

<!--en:7179f882-->
Geometrik olarak $\kappa(\mathbf{A})$, $\mathbf{A}$ matrisinin farklı yönleri ne kadar dengesiz gerdiğini ölçer: $\mathbf{K}$ için bu değer yaklaşık $4\times10^4$ iken kesme matrisi için yalnızca $\varphi^2\approx2.618$ düzeyindedir. $\mathbf{A}$ simetrik pozitif tanımlı olduğunda tekil değerleri özdeğerleriyle çakışır; dolayısıyla $\kappa=\lambda_{\max}/\lambda_{\min}$ olur ve :numref:`subsec_mdl-rayleigh` kapsamındaki karesel çanakların koşul sayısını geri verir. Bir sonraki önerme $\kappa(\mathbf{A})$ değerinin doğrusal bir çözümdeki bağıl hatalar için tam en kötü durum büyütme çarpanı olduğunu gösterir.

<!--en:eccb035e-->
**Önerme (hata büyütmesi).** *$\mathbf{A}$ kare ve tersinir olsun, $\mathbf{b}\ne\mathbf{0}$ olmak üzere $\mathbf{A}\mathbf{x}=\mathbf{b}$ sağlansın ve bir $\delta\mathbf{b}$ bozulması çözümü $\mathbf{x}+\delta\mathbf{x}$ noktasına kaydırsın. Bu durumda,*

<!--en:1622e42d-->
*ve her $\mathbf{A}$ için eşitliğe ulaşan $\mathbf{b}$ ve $\delta\mathbf{b}$ vektörleri vardır.*

<!--en:798f848f-->
**İspat.** $\mathbf{A}\,\delta\mathbf{x}=\delta\mathbf{b}$ denkleminden $\delta\mathbf{x}=\mathbf{A}^{-1}\delta\mathbf{b}$ elde ederiz. $\mathbf{A}^{-1}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top$ tersinin en büyük tekil değeri $1/\sigma_n$ olduğundan :eqref:`eq_mdl-sigma1-variational` uyarınca $\|\delta\mathbf{x}\|\le\sigma_n^{-1}\|\delta\mathbf{b}\|$ olur. Benzer biçimde $\mathbf{b}=\mathbf{A}\mathbf{x}$ bağıntısı $\|\mathbf{b}\|\le\sigma_1\|\mathbf{x}\|$ verir. İki eşitsizliği birleştirmek şu sonucu üretir:

<!--en:37472fe0-->
$\mathbf{b}=\mathbf{u}_1$ (birim bir sağ taraf için $\mathbf{x}=\sigma_1^{-1}\mathbf{v}_1$ çözümünü olabildiğince kısa yaparak) ve $\delta\mathbf{b}=\varepsilon\mathbf{u}_n$ ($\varepsilon$ büyüklüğündeki bir bozulma için $\delta\mathbf{x}=\varepsilon\sigma_n^{-1}\mathbf{v}_n$ kaymasını olabildiğince büyük yaparak) seçildiğinde her iki sınırda da eşitlik aynı anda sağlanır. $\blacksquare$

<!--en:d0aa2913-->
Verideki bağıl hata bu nedenle en fazla $\kappa$ çarpanıyla büyütülür. $\kappa=10^4$ olduğunda $\mathbf{b}$ içindeki $10^{-8}$ düzeyinde bir bağıl hata $\mathbf{x}$ içinde $10^{-4}$ düzeyine büyüyerek dört doğruluk basamağına mal olabilir. $2\times2$ örneğimizde $\mathbf{b}$ içindeki bağıl değişim $10^{-4}/\|\mathbf{b}\|\approx3.5\times10^{-5}$ olduğundan sınır $\mathbf{x}$ içinde $1.41$ büyüklüğünde bir bağıl değişime izin verir ve gerçekleşen değişim $1.0$ olur. $(0,10^{-4})$ bozulması uzunluğunun $1/\sqrt2$ kadarını en çok büyütülen $\mathbf{u}_2\approx(1,-1)/\sqrt2$ yönü boyunca yerleştirirken, $\mathbf{b}$ neredeyse doğrudan $\mathbf{u}_1$ yönünü gösterir.

<!--en:e21deea8-->
İdeal uçta dik bir matrisin tüm tekil değerleri 1 değerine eşittir, yani $\kappa=1$ olur: döndürmeler ve yansımalar hatayı asla büyütmez. Dik $\mathbf{U}$ ve $\mathbf{V}$ çarpanlarıyla hesap yapmanın sayısal olarak güvenli olmasının ve dik olarak ilklenmiş bir ağırlık matrisinin her girdi vektörünün normunu korumasının nedeni budur. Zıt uçta ise Gram matrisini oluşturmak koşul sayısının karesini alır:

<!--en:37296b6e-->
çünkü :eqref:`eq_mdl-svd-gram` ifadesi, $\sigma_i^2$ tekil değerleriyle $\mathbf{A}^\top\mathbf{A}$ çarpımının SVD'sidir (herhangi bir kertedeki herhangi bir $\mathbf{A}$ matrisi için). Kesme matrisi için $\kappa$, $\varphi^2\approx2.62$ değerinden $\varphi^4\approx6.85$ değerine sıçrar. Aşağıdaki hücre $2\times2$ örneğimizi doğrular ve yukarıdaki doğru uydurma matrisi için $\kappa(\mathbf{A})$ ile $\kappa(\mathbf{A}^\top\mathbf{A})$ değerlerini karşılaştırır.

<!--en:7cd5297c-->
Çıktı el hesabımızı doğrular: $\kappa(\mathbf{K})\approx40{,}002$ olmak üzere çözüm $(1,1)$ noktasından $(0,2)$ noktasına sıçrar. Mütevazı $4\times2$ doğru uydurma matrisi için bile $\kappa=7.47$ olduğundan, normal denklemleri oluşturmak koşul sayısını şimdiden $\kappa^2=55.8$ değerine şişirirdi.

<!--en:482971da-->
**Koşullanma ve bir çanağın şekli.** Büyük bir koşul sayısı optimizasyonda de doğrudan uzamış eşyükselti kümeleri olarak kendini gösterir. Tam sütun kerteli bir $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$ en küçük kareler amaç fonksiyonu için Hesse matrisi $\mathbf{H}=\mathbf{A}^\top\mathbf{A}$ olup eşyükselti kümeleri $\mathbf{v}_i$ yönleri boyunca yarı eksenleri $1/\sigma_i$ ile orantılı elipsoidlerdir. Dolayısıyla eşyükselti eğrilerinin eksen oranı $\kappa(\mathbf{A})$ iken, Hesse matrisinin kendisi $\kappa(\mathbf{A})^2$ koşul sayısına sahiptir. Böyle dar bir vadide gradyan inişi dik duvarlar arasında zikzak çizer ve vadi tabanı boyunca yavaş ilerler (:numref:`fig_mdl-la-condition`); yakınsama hızı :numref:`sec_mdl-gradient-based-optimization` içinde türeteceğimiz üzere $\kappa(\mathbf{H})$ tarafından yönetilir.

<!--en:4ca3db05-->
![İyi koşullu bir karesel çanak ($\kappa(\mathbf{H})=1.3$, daireye yakın eşyükselti eğrileri, neredeyse düz bir yol) ile kötü koşullu bir çanak ($\kappa(\mathbf{H})=18$, dar vadi boyunca zikzaklı bir yörünge) üzerinde gradyan inişi. Panel başlıkları Hesse matrisinin $\kappa(\mathbf{H})$ koşul sayısını verir; eşyükselti eğrileri bunun kareköküyle, ikinci panelde yaklaşık $4.2$ çarpanıyla uzamıştır.](../img/mdl-la-condition.svg)

<!--en:9fe4db5b-->
## Derin Öğrenmede SVD

<!--en:cd0c9c2a-->
Modern büyük ölçekli model eğitiminde sıkça karşılaşılan üç soru doğrudan bir ağırlık matrisinin tekil değerlerine dayanır: ince ayar bağdaştırıcısının kaç parametreye ihtiyaç duyduğu, ağırlık uzayının her yönüne eşit davranan bir güncellemenin nasıl kurulacağı ve tek bir katmanın girdisini en fazla ne kadar esnetebileceği.

<!--en:ee942c44-->
### Düşük Kerteli Güncellemeler

<!--en:c3626c51-->
İnce ayar sırasında önceden eğitilmiş büyük bir modelin her parametresini güncellemek hem bellek hem de hesaplama açısından maliyetlidir. LoRA :cite:`Hu.Shen.Wallis.ea.2021`, önceden eğitilmiş her $\mathbf{W}\in\mathbb{R}^{m\times n}$ ağırlık matrisini dondurup yalnızca $\mathbf{B}\in\mathbb{R}^{m\times k}$ ve $\mathbf{A}\in\mathbb{R}^{k\times n}$ olmak üzere $k$ kerteli bir $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$ düzeltmesini öğrenerek bu maliyeti önler (burada $\mathbf{A}$, önceki alt bölümlerdeki genel matrisi değil, makalenin $k\times n$ boyutlu aşağı izdüşüm gösterimini izler). Bağdaştırıcı, $mn$ yerine $k(m+n)$ eğitilebilir parametre kullanır. $k=8$ seçilen $4096\times4096$ boyutlu bir katman için bu, parametre sayısını $16{,}777{,}216$ değerinden $8\cdot8192=65{,}536$ değerine, yani yalnızca %0.39 düzeyine indirir. :numref:`fig_mdl-la-lora` üzerinde gösterildiği gibi, dondurulmuş ağırlık ile düşük kerteli yan dal aynı girdi üzerinde paralel çalışır ve çıktıları toplanır.

<!--en:f61d605c-->
![Tek bir katman için LoRA mimarisi. Önceden eğitilmiş $\mathbf{W}$ ($m=n=4096$ için tüm $mn = 16.8$M parametre) dondurulmuş kalır; paralel bir yan dal girdiyi önce $\mathbf{A}$ ile $k=8$ boyuta sıkıştırır, ardından $\mathbf{B}$ ile yeniden genişletir; böylece yalnızca $k(m+n) \approx 65.5$K parametre (yaklaşık $0.39\%$) eğitilir. İki dal toplanır: $\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$. Eğitim sonrasında $\mathbf{B}\mathbf{A}$ çarpımı $\mathbf{W}$ içine birleştirilebilir; dolayısıyla devreye alma aşamasında ek maliyet doğmaz.](../img/mdl-la-lora.svg)

<!--en:dcbb3191-->
Eckart-Young teoremi bize burada ne söyler ve ne *söylemez*? Tam ince ayar $\sigma_1\ge\sigma_2\ge\cdots$ tekil değerlerine sahip bir güncelleme üretecek olsaydı, Eckart-Young hiçbir $k$ kerteli bağdaştırıcının bu özel güncellemeyi spektral normda $\sigma_{k+1}$ değerinden veya Frobenius normunda $(\sum_{i>k}\sigma_i^2)^{1/2}$ değerinden daha yakından yaklaşıklayamayacağını garanti ederdi. Buna karşılık gradyan inişinin gerçekte hangi bağdaştırıcıyı öğreneceğini *belirlemez*. LoRA, tam ince ayar güncellemesine en yakın $k$ kerteli yaklaşıklama olmasa bile, *herhangi bir* düşük kerteli güncelleme düşük kayba ulaştığı sürece başarılı olur. Birçok hedef görev için bu tür düşük kerteli çözümlerin var olması, LoRA'nın ardındaki deneysel keşiftir. Alıştırma :exref:`ex_mdl-svd-low-rank-weyl-perturbation`, $k$ kerteli bir bağdaştırıcının $\mathbf{W}$ matrisinin tekil değerlerini en fazla ne kadar sarsabileceğini sınırlar.

<!--en:5b3d41ca-->
### Dikleştirilmiş Güncellemeler

<!--en:035c65b5-->
Muon optimize edicisi :cite:`Jordan.Jin.Boza.ea.2024`, bir ağırlık matrisini ham momentum matrisi $\mathbf{M}$ yönünde değil, $\mathbf{M}$ matrisinin tekil vektörlerini koruyup sıfırdan farklı her tekil değerini 1 yapan matris olan $\mathbf{M}$ *kutupsal çarpanı* yönünde günceller. :numref:`sec_muon` optimize edicinin tamamını gerekçelendirip geliştirir; burada ise dayandığı iki doğrusal cebir aracını sunuyoruz: kutupsal çarpanın ne olduğu ve yalnızca matris çarpımları kullanılarak nasıl hesaplanacağı.

<!--en:72c06407-->
**Kutupsal ayrışım.** Kare bir $\mathbf{A}$ matrisi için SVD ifadesine $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ yerleştirildiğinde, matris ortogonal bir çarpan ile simetrik bir esnetmenin çarpımına ayrılır:

<!--en:2fea36e8-->
Burada $\mathbf{Q}=\mathbf{U}\mathbf{V}^\top$ (ortogonal matrislerin çarpımı olarak) ortogonaldir ve $\mathbf{P}=\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top$, özdeğerleri $\sigma_i$ olan simetrik pozitif yarı tanımlı bir matristir. Böylece her kare matris, önce simetrik bir esnetme ardından ortogonal bir dönüşüm olarak ayrışır; bu da bir karmaşık sayıyı kutupsal biçimde $z=e^{i\theta}|z|$ olarak yazmanın matris karşılığıdır. $\mathbf{Q}$ matrisinin saf bir döndürme olması gerekmediğine dikkat edin: $\mathbf{A}$ tersinir olduğunda $\det\mathbf{Q}=\operatorname{sign}\det\mathbf{A}$ olur; dolayısıyla $\det\mathbf{A}<0$ olduğunda $\mathbf{Q}$ bir yansıma içerir. $\mathbf{T}$ kesme dönüşümü için :eqref:`eq_mdl-shear-svd` ifadesi ($\tan26.6^\circ=\tfrac12$ olduğundan) $\mathbf{Q}=\mathbf{R}_{31.7^\circ}\mathbf{R}_{58.3^\circ}^\top=\mathbf{R}_{-26.6^\circ}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\-1&2\end{smallmatrix}\right)$ ve $\mathbf{P}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\1&3\end{smallmatrix}\right)$ sonuçlarını verir. Çarpım kontrol edildiğinde $\mathbf{Q}\mathbf{P}=\tfrac15\left(\begin{smallmatrix}5&5\\0&5\end{smallmatrix}\right)=\mathbf{T}$ ve $\mathbf{P}^2=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)=\mathbf{T}^\top\mathbf{T}$ olduğu doğrulanır.

<!--en:fadf1e59-->
İnce SVD ayrışımı $\mathbf{M}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ olan dikdörtgen bir $\mathbf{M}$ matrisi için de kutupsal çarpan yine $\mathbf{U}\mathbf{V}^\top$ biçimindedir: $\mathbf{M}$ matrisinin tekil vektörlerini paylaşır ve tüm tekil değerleri 1'e eşittir; bu nedenle ($m\ge n$ iken) sütunları veya ($m\le n$ iken) satırları ortonormaldir. $\mathbf{M}$ eksik kerteli olduğunda ($r<\min(m,n)$) kutupsal çarpan biricik değildir ve doğal kanonik seçim sıkı SVD'den gelen $\mathbf{U}_r\mathbf{V}_r^\top$ matrisidir. Alıştırma :exref:`ex_mdl-svd-low-rank-polar-procrustes`, kare bir matris için $\mathbf{U}\mathbf{V}^\top$ çarpımının aynı zamanda Frobenius normunda $\mathbf{A}$ matrisine en yakın ortogonal matris olduğunu gösterir.

<!--en:5b1191e1-->
**Bir matrisin tek polinomları.** Her eğitim adımında her ağırlık matrisinin tam SVD'sini hesaplamak kabul edilemeyecek kadar yavaş olurdu. Neyse ki yalnızca matris çarpımları kullanarak tekil vektörlere dokunmadan tekil değerleri dönüştürebiliriz.

<!--en:1356a816-->
**Önerme (tek polinomlar tekil değerler üzerinde etki eder).** *$\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ bir ince SVD ve $p(\sigma)=\sum_j c_j\sigma^{2j+1}$ bir tek polinom olsun. Bu durumda*

<!--en:7310fd38-->
**İspat.** $\mathbf{X}^\top\mathbf{X}=\mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^\top$ olduğundan kuvvet alındığında $(\mathbf{X}^\top\mathbf{X})^j=\mathbf{V}\boldsymbol{\Sigma}^{2j}\mathbf{V}^\top$ elde edilir; soldan $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ ile çarpıldığında ise $\mathbf{X}(\mathbf{X}^\top\mathbf{X})^j=\mathbf{U}\boldsymbol{\Sigma}^{2j+1}\mathbf{V}^\top$ bulunur. $j$ üzerinden toplama alınması ispatı tamamlar. $\blacksquare$

<!--en:9301d807-->
Dolayısıyla herhangi bir tek matris polinomu $\mathbf{U}$ ve $\mathbf{V}$ matrislerini değiştirmeden bırakırken skaler $p$ fonksiyonunu her bir tekil değere bağımsız olarak uygular. $\mathbf{U}\mathbf{V}^\top$ kutupsal çarpanına ulaşmak için, ardışık uygulandığında her pozitif tekil değeri 1'e götüren bir tek $p$ polinomuna ihtiyacımız vardır.

<!--en:daa8383c-->
**Newton-Schulz.** Klasik *Newton-Schulz yinelemesi* $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$, her tekil değere üçüncü dereceden $p(\sigma)=\tfrac12(3\sigma-\sigma^3)$ polinomunu uygular. Sabit noktaları $0$ ve $\pm1$ değerleridir. $(0,1]$ aralığında $p(\sigma)-\sigma=\tfrac12\sigma(1-\sigma^2)\ge0$ olduğundan ve $p$ fonksiyonu en büyük değerine $p(1)=1$ noktasında ulaştığından, $p$ her değeri 1'i hiç aşmadan yukarı iter. Üstelik $p$, tüm $(0,\sqrt3)$ aralığını $(0,1]$ içine gönderir; böylece 1'in bu *doğrudan çekim havzasındaki* her başlangıç değeri 1'e yakınsarken, daha büyük başlangıç değerleri düzensiz davranabilir (Alıştırma :exref:`ex_mdl-svd-low-rank-newton-schulz-basin`). $\|\mathbf{M}\|_F\ge\sigma_1(\mathbf{M})$ eşitsizliği sayesinde başlangıç matrisini $\mathbf{X}_0=\mathbf{M}/\|\mathbf{M}\|_F$ biçiminde ölçeklemek, her tekil değerin $(0,1]$ içinde başlamasını garanti eder. Sıfır olan her tekil değer sıfır kalır ($p(0)=0$ olduğundan); dolayısıyla eksik kerteli bir $\mathbf{M}$ temiz biçimde $\mathbf{U}_r\mathbf{V}_r^\top$ çarpımına yakınsar.

<!--en:9fbfab92-->
Bu işlem kaç yineleme sürer? 0 yakınında $p(\sigma)\approx\tfrac32\sigma$ olduğundan küçük bir $s$ tekil değeri her adımda $3/2$ çarpanıyla büyür ve bir mertebesine ulaşmak için yaklaşık $\log_{3/2}(1/s)$ adıma ihtiyaç duyar. 1 yakınında açılım yapıldığında $p(1-e)=1-\tfrac32e^2+\tfrac12e^3$ elde edilir: hata her adımda kabaca karesi alınarak küçülür ve yaklaşık dört ek adımda bir mertebesinden $10^{-6}$ düzeyine iner. İki evreyi birleştirmek, en küçük normalleştirilmiş tekil değer $s_{\min}=\sigma_{\min}(\mathbf{M})/\|\mathbf{M}\|_F$ tarafından belirlenen yaklaşık $\log_{3/2}(1/s_{\min})+4$ adımlık bir tahmin verir. Şimdi bu kaba tahmini momentumu temsil eden rastgele bir $6\times4$ matris üzerinde sınayalım.

<!--en:099bde0f-->
Gerçek adım sayısı tahminle tek bir yineleme fark içinde örtüşür ve yineleme sonucu tam SVD ile elde edilen kesin kutupsal çarpana $10^{-5}$ yakınlığa ulaşır. $s_{\min}$ rastgele çekilişler arasında değiştiği için adım sayısı da değişir; neredeyse eksik kerteli bir $\mathbf{M}$ daha uzun sürer. Uygulamada Muon, 1'e tam yakınsamadan hız lehine ödün veren ayarlanmış beşinci dereceden bir polinomu üçüncü dereceden polinomun yerine kullanır (:numref:`subsec_muon-newton-schulz`).

<!--en:e28da1fa-->
### Spektrumu Ölçme ve Denetleme

<!--en:09391158-->
Üçüncü sorumuz doğrusal bir katmanın girdisini en fazla ne kadar esnetebileceğini sorar ve en büyük tekil değer bu soruyu doğrudan yanıtlar. Daha genel olarak, tekil spektrumun tamamı bir matrisin gerçekten düşük kerteye yakın olup olmadığını söyler. Bu nedenle modern eğitim reçeteleri, tam bir SVD maliyeti ödemeden tekil değerleri sınırlar, inceler ve yaklaşıklar.

<!--en:87012e6f-->
**Spektral normalleştirme.** :eqref:`eq_mdl-sigma1-variational` uyarınca doğrusal bir $\mathbf{x}\mapsto\mathbf{W}\mathbf{x}$ katmanı $\|\mathbf{W}\mathbf{x}-\mathbf{W}\mathbf{x}'\|\le\sigma_1\|\mathbf{x}-\mathbf{x}'\|$ eşitsizliğini sağlar ve $\mathbf{x}-\mathbf{x}'$ farkı $\mathbf{v}_1$ ile hizalandığında eşitlik gerçekleşir. Bir dönüşümün girdi farklarını en fazla ne kadar büyütebileceğini sınırlayan en küçük sabite onun *Lipschitz sabiti* denir; dolayısıyla burada Lipschitz sabiti doğrudan $\sigma_1=\|\mathbf{W}\|_2$ değeridir. $\mathbf{W}$ matrisini $\sigma_1$ değerine bölmek katmanın esnetmesini 1 ile sınırlar; bu teknik GAN ayırt edicilerinin eğitimini kararlı hale getirir :cite:`Miyato.Kataoka.Koyama.ea.2018`. Tam bir SVD hesaplamak yerine $\sigma_1$, $\mathbf{W}^\top\mathbf{W}$ üzerinde kuvvet yinelemesiyle tahmin edilir (:numref:`subsec_mdl-power-iteration`). Uygulamada her yarım adımda normalleştirme yapılarak $\mathbf{u}\leftarrow\mathbf{W}\mathbf{v}$ ve $\mathbf{v}\leftarrow\mathbf{W}^\top\mathbf{u}$ adımları dönüşümlü uygulanır; ikisi birlikte $\mathbf{W}^\top\mathbf{W}$ ile tek bir çarpım gerçekleştirir ve $\|\mathbf{W}\mathbf{v}\|$ değeri $\sigma_1$ tahmini olarak kullanılır. Her tur $\mathbf{v}$ vektörünü $\mathbf{v}_1$ yönüne yaklaştırarak hatayı yaklaşık $(\sigma_2/\sigma_1)^2$ oranında küçültür. :citet:`Miyato.Kataoka.Koyama.ea.2018`, bir önceki adımın vektöründen sıcak başlangıç yapıldığında her eğitim adımında tek bir turun yeterli olduğunu deneysel olarak gösterdi. (Bir evrişim katmanı için çekirdeği iki boyutlu bir matrise yeniden şekillendirmek, evrişimin spektral normunun tam değerini olmasa da bir yaklaşıklamasını verir.)

<!--en:c7346e11-->
**Spektrumu ölçme.** Daha önceki %0.39'luk LoRA hesabımız kerte 8'in yeterli olduğunu varsaymıştı. Bir matrisin gerçekten düşük kerteye yakın olup olmadığı tamamen tekil değerlerinin ne kadar hızlı azaldığına bağlıdır; bu yüzden budama yapmadan önce ölçüm yapılmalıdır. Aşağıdaki hücre iki adet $400\times500$ matrisi karşılaştırır: hiçbir yapısı olmayan rastgele bir Gauss matrisi ile ortalama piksel değeri çıkarılmış kedi fotoğrafımız.

<!--en:894bccc4-->
Aradaki karşıtlık çarpıcıdır. Gauss matrisinin tekil değerleri, herhangi bir düşüş göstermeksizin :numref:`subsec_mdl-eckart-young` içindeki $[\sqrt n-\sqrt m,\sqrt n+\sqrt m]\approx[2.4,42.4]$ Marchenko-Pastur aralığına yayılır: enerjisinin %95'ini yakalamak 400 üzerinden yaklaşık 270 kerte gerektirir; bu durumda düşük kerteli bir bağdaştırıcı özgün matristen *daha fazla* parametre kullanacaktır. Ortalanmış fotoğraf ise enerjisinin %95'ine kerte 8'de ulaşır; bu da parametrelerin %4'ünden azına sahip bir bağdaştırıcıya karşılık gelir. İki matris de eğitilmiş bir sinir ağı ağırlığı olmadığından bu ikili yalnızca iki uç durumu örnekler; LoRA açısından belirleyici olan matris göreve özgü güncellemedir ve onun spektrumu varsayılmak yerine ölçülmelidir.

<!--en:7bff6add-->
**Rastgeleleştirilmiş SVD.** Bir matris doğrudan çarpanlarına ayrılamayacak kadar büyük olduğunda, *rastgeleleştirilmiş SVD* :cite:`Halko.Martinsson.Tropp.2011` yalnızca az sayıda $\mathbf{A}$ matris-vektör çarpımı kullanarak hassas bir $k$ kerteli yaklaşıklama hesaplar. Temel bileşeni bir *görüntü uzayı bulucudur* (range finder): $\mathbf{A}$ matrisini $k$'den biraz fazla sütuna sahip rastgele bir $\boldsymbol{\Omega}$ Gauss matrisiyle çarpın, $\mathbf{A}\boldsymbol{\Omega}$ sütunlarını ortonormalleştirerek $\mathbf{Q}$ matrisini elde edin ve çok daha küçük olan $\mathbf{Q}^\top\mathbf{A}$ matrisinin SVD'sini hesaplayın. Tekil değerler azaldığı sürece en büyük tekil yönler $\mathbf{A}$ sütunlarının her rastgele doğrusal birleşimine baskın çıkar; dolayısıyla $\mathbf{Q}$ bu yönleri yüksek olasılıkla yakalar. Alıştırma :exref:`ex_mdl-svd-low-rank-randomized-range-finder`, yavaş azalan spektrumlar için bir kuvvet yinelemesi iyileştirmesiyle birlikte bu algoritmayı gerçekleştirir; :numref:`sec_mdl-linear-algebra-further-reading` ise yöntemi rastgeleleştirilmiş özetleme (sketching) çerçevesindeki daha geniş bağlamına yerleştirir.

<!--en:023afb51-->
Son olarak SVD'nin üç sınırını aklınızda tutun. Birincisi, tam bir SVD $O(mn\min(m,n))$ işlem gerektirir (tek bir $4096\times4096$ ağırlık matrisi için yaklaşık $4096^3\approx7\times10^{10}$ işlem); Newton-Schulz ve rastgeleleştirilmiş görüntü uzayı bulucular gibi pratik algoritmaların yalnızca matris çarpımlarına dayanmasının nedeni budur. İkincisi, az önce Gauss matrisinin gösterdiği üzere düşük kerte verinin bir özelliğidir, bedavaya gelen bir garanti değildir. Üçüncüsü, SVD yalnızca *doğrusal* yapıyı yakalar: düzlemde bir çember üzerinde yatan noktalar, çember doğası gereği tek boyutlu olduğu halde kerte-2 bir veri matrisi oluşturur. Eğrisel fonksiyonları ve doğrusal olmayan yapıyı anlamak türevleri gerektirir; bir sonraki bölümde yönümüzü buraya çeviriyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:4eca3bac-->
Boyutu ne olursa olsun her gerçel $\mathbf{A}$ matrisi, aralarında $\sigma_1\ge\sigma_2\ge\cdots\ge0$ olmak üzere $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ şeklinde negatif olmayan basit esnetmeler listesi gibi davrandığı bir ortonormal girdi bazı $\{\mathbf{v}_i\}$ ile bir ortonormal çıktı bazı $\{\mathbf{u}_i\}$ kabul eder. Bu çarpanlara ayırma, $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ ile spektral teoremin $\mathbf{A}^\top\mathbf{A}$ Gram matrisine uygulanmasından elde edilir.

<!--en:4d7b1626-->
Tekil değerlerin bu tek sıralı listesinden beş temel büyüklük doğrudan çıkar: kerte (pozitif $\sigma_i$ sayısı), spektral norm ve Frobenius normu ($\|\mathbf{A}\|_2=\sigma_1$ ve $\|\mathbf{A}\|_F^2=\sum_i\sigma_i^2$), budanmış SVD $\mathbf{A}_k$ ile verilen en uygun $k$ kerteli yaklaşıklama (ortalanmış veri üzerinde temel bileşen analizine dönüşen Eckart-Young teoremi), en küçük normlu en küçük kareler çözümünü döndüren Moore-Penrose sözde tersi $\mathbf{A}^{+}$ ve bağıl hata büyütmesini sınırlayan $\kappa=\sigma_1/\sigma_r$ koşul sayısı. Derin öğrenmede aynı tekil spektrum, düşük kerteli ince ayar bağdaştırıcılarının boyutunu belirler, Muon tarafından kullanılan kutupsal çarpanı tanımlar ve spektral normalleştirmeyle denetlenen Lipschitz sabitini verir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:632be335-->
1. **Normlar ve en büyük esnetme.** Metinde :eqref:`eq_mdl-sigma1-variational` ifadesi spektral teoremden elde edildi. En büyük esnetme tek başına da SVD'yi kurabilir.
    1. $\sigma_1=\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|$ olsun; $\sigma_1>0$ varsayarak spektral teoremi kullanmadan bir SVD kurun. (i) Maksimuma bir birim $\mathbf{v}_1$ vektöründe ulaşıldığını gösterin ve $\mathbf{u}_1=\mathbf{A}\mathbf{v}_1/\sigma_1$ tanımlayın. (ii) $\mathbf{w}\perp\mathbf{v}_1$ koşulunu sağlayan bir birim vektör için $t\mapsto\|\mathbf{A}(\mathbf{v}_1+t\mathbf{w})\|^2/(1+t^2)$ fonksiyonu $t=0$ noktasında maksimuma ulaşır, dolayısıyla oradaki türevi sıfır olur. Buradan $\mathbf{u}_1^\top\mathbf{A}\mathbf{w}=0$ sonucunu çıkarın: $\mathbf{A}$, $\mathbf{v}_1^\perp$ alt uzayını $\mathbf{u}_1^\perp$ içine gönderir. (iii) $\mathbf{A}$ matrisinin $\mathbf{v}_1^\perp$ üzerindeki kısıtlaması üzerinde özyineleme yapın. Birim kürenin kompaktlığı ispata nerede girdi?
    1. $r = \operatorname{rank}\mathbf{A}$ olmak üzere $\|\mathbf{A}\|_2 \le \|\mathbf{A}\|_F \le \sqrt{r}\,\|\mathbf{A}\|_2$ eşitsizliğini gösterin. Her iki tarafta eşitliği hangi matrisler sağlar?
    1. $\|\mathbf{A}\|_F^2/\|\mathbf{A}\|_2^2$ oranına $\mathbf{A}$ matrisinin *kararlı kertesi* denir; (b) şıkkı uyarınca bu oran 1 ile $\operatorname{rank}\mathbf{A}$ arasında yer alır. Azalan $\sigma_i=e^{-i/12}$, $i=0,\ldots,255$ spektrumu (bir geometrik seri) için bu oranı kapalı biçimde hesaplayın ve bu spektrumun enerjisinin %95'ini tutmak için kerte 18 gerektiğini gösterin. Ardından :numref:`subsec_mdl-spectrum-control` içindeki $400\times500$ boyutlu Gauss matrisinin kararlı kertesini $\|\mathbf{G}\|_F^2\approx mn$ ve $\sigma_1\approx\sqrt m+\sqrt n$ ifadelerinden tahmin edin ve enerjisinin %95'ini tutan yaklaşık 270 kertesiyle karşılaştırın. Kararlı kerte neden kertenin çok altında kalabilir?
   :exlabel:`ex_mdl-svd-low-rank-norms-singular-values`

<!--en:acf48602-->
1. **Weyl sarsım sınırı.** Örneğin $k$ kerteli bir $\mathbf{B}\mathbf{A}$ LoRA güncellemesi (makaledeki gösterimle) gibi bir $\boldsymbol{\Delta}$ güncellemesi, $\mathbf{W}$ ağırlık matrisinin tekil değerlerini değiştirir. :numref:`subsec_mdl-eckart-young` içinde ispatlanan :eqref:`eq_mdl-weyl-singular` Weyl eşitsizliği bu değerlerin ne kadar kayabileceğini sınırlar.
    1. :eqref:`eq_mdl-weyl-singular` ifadesinde $j = 1$ koyun ve her $i$ için $|\sigma_i(\mathbf{W}+\boldsymbol{\Delta})-\sigma_i(\mathbf{W})|\le\sigma_1(\boldsymbol{\Delta})$ eşitsizliğini türetmek üzere eşitsizliği her iki yönde uygulayın.
    1. $\mathbf{W} = \operatorname{diag}(1, 2)$ ve $\boldsymbol{\Delta} = 0.1\,\mathbf{1}\mathbf{1}^\top$ alın. $\mathbf{W}+\boldsymbol{\Delta}$ toplamının tekil değerlerini hesaplayın ve her bir değişimi $\sigma_1(\boldsymbol{\Delta})$ ile karşılaştırın.
    1. Şimdi $\operatorname{rank}\boldsymbol{\Delta}\le k$ olsun. :numref:`subsec_mdl-eckart-young` içindeki Frobenius ispatı, kertesi en fazla $k$ olan bir matrise $j = k+1$ ile :eqref:`eq_mdl-weyl-singular` bağıntısını uygular. Aynı adımı $\boldsymbol{\Delta}$ üzerinde uygulayarak $\sigma_{i+k}(\mathbf{W})\le\sigma_i(\mathbf{W}+\boldsymbol{\Delta})$ ve $\sigma_{i+k}(\mathbf{W}+\boldsymbol{\Delta})\le\sigma_i(\mathbf{W})$ iç içe geçme eşitsizliklerini elde edin. Bunları kullanarak $\mathbf{W}+\boldsymbol{\Delta}$ ile $\mathbf{W}$ kertelerinin en fazla $k$ kadar farklı olabileceğini ve $\sigma_1(\boldsymbol{\Delta})$ ne kadar büyük olursa olsun $\mathbf{W}+\boldsymbol{\Delta}$ matrisinin en fazla $k$ tekil değerinin $\sigma_1(\mathbf{W})$ değerini aşabileceğini gösterin. (a) şıkkındaki sınır neden bu sonuçları vermez?
   :exlabel:`ex_mdl-svd-low-rank-weyl-perturbation`

<!--en:e054d0e4-->
1. [code] **PCA'da ortalama çıkarma ve Fashion-MNIST.** :numref:`subsec_mdl-pca` içindeki temel bileşen analizinde olduğu gibi, $\mathbf{X}\in\mathbb{R}^{n\times d}$ matrisinin satırları ortalama satırı $\bar{\mathbf{x}}$ ve kovaryansı $\mathbf{C}$ olan veri noktaları olsun.
    1. $\tfrac1n\mathbf{X}^\top\mathbf{X} = \mathbf{C}+\bar{\mathbf{x}}\bar{\mathbf{x}}^\top$ eşitliğini gösterin.
    1. :numref:`subsec_mdl-pca` içindekine benzer bir nokta bulutu ($\pi/5$ kadar döndürülmüş eksenler boyunca standart sapmaları 3 ve 0.8 olan 300 nokta) üretin ve $c\in\{0, 1, 3, 10, 30\}$ için her noktayı $c\,(1,-1)/\sqrt2$ kadar kaydırın. Her $c$ değeri için *ortalanmamış* verinin en büyük sağ tekil vektörünü, $(\cos\frac\pi5, \sin\frac\pi5)$ asal ekseniyle yaptığı açıyı ve $\sigma_1^2/\sum_i\sigma_i^2$ oranını hesaplayın.
    1. En büyük tekil vektörün asal eksenden ortalamaya doğru döndüğü kayma miktarını $\mathbf{C}$ matrisinin özdeğerlerinden tahmin etmek için (a) şıkkını kullanın.
    1. Büyük $c$ değerleri için $\sigma_1^2/\sum_i\sigma_i^2$ oranını yaklaşık hesaplamak üzere yeniden (a) şıkkını kullanın ve $c\to\infty$ iken limitini bulun. $c = 10$ değerinde bu oran ortalanmış açıklanan varyans oranına yakındır. Bu uyum veriyi mi yoksa seçilen kayma miktarını mı yansıtır?
    1. :numref:`sec_mdl-geometry-linear-algebraic-ops` içinde yapıldığı gibi `d2l.FashionMNIST` üzerinden tişört ve pantolon sınıflarına ait Fashion-MNIST test görüntülerini yükleyin, 784 uzunluğunda vektörlere düzleştirin, ortalayın ve ilk iki sağ tekil vektörü hesaplayın. İki sınıfı ilk iki temel bileşen düzleminde çizdirin. Bu iki yön varyansın ne kadarını tutar? $\mathbf{v}_1$ ile sınıf ortalamaları farkı $\bar{\mathbf{x}}_{\text{trouser}}-\bar{\mathbf{x}}_{\text{t-shirt}}$ arasındaki açıyı hesaplayın ve iki yönün neden birbirine yakın ama eşit olmadığını açıklayın. Son olarak bir tişört görüntüsünü ilk 5, 20 ve 50 bileşeninden yeniden oluşturun ve her birinin bağıl hatasını raporlayın.
   :exlabel:`ex_mdl-svd-low-rank-centering-pca`

<!--en:81a78a47-->
1. [code] **Düzenlileştirmesiz limit ve gradyan inişi.** Aşırı parametreli doğrusal bir modelde denklem sayısından fazla parametre bulunur; bu yüzden en küçük kareler probleminin sonsuz sayıda minimize edicisi vardır. (a) şıkkı her boyut ve kerte için geçerlidir; (b) ve (c) şıklarında $m < n$ olmak üzere $\mathbf{A}\in\mathbb{R}^{m\times n}$ kullanılır.
    1. Herhangi bir boyuta ve kerteye sahip $\mathbf{A}$ matrisi için $\lambda\to0^{+}$ iken $(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\to\mathbf{A}^{+}$ olduğunu göstermek üzere :eqref:`eq_mdl-ridge-filter` süzgeç biçimini kullanın. $m<n$ olduğunda $(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$ ifadesi neden tanımlı değildir?
    1. $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$ üzerinde $0 < \eta < 2/\sigma_1^2$ adım büyüklüğüyle çalışan gradyan inişi $\mathbf{x}_{t+1} = \mathbf{x}_t-\eta\,\mathbf{A}^\top(\mathbf{A}\mathbf{x}_t-\mathbf{b})$ güncellemesini yapar. $\mathbf{x}_t-\mathbf{x}_0$ farkının $\mathbf{A}$ matrisinin satır uzayında kaldığını ve $\mathbf{x}_t$ dizisinin $\mathbf{A}^{+}\mathbf{b}+(\mathbf{I}-\mathbf{A}^{+}\mathbf{A})\mathbf{x}_0$ noktasına yakınsadığını gösterin. $\mathbf{x}_0 = \mathbf{0}$ ilklemesi hangi çözümü seçer?
    1. $20\times50$ boyutlu bir Gauss $\mathbf{A}$ matrisi ve Gauss $\mathbf{b}$ vektörü üzerinde (a) ve (b) şıklarını doğrulayın: gradyan inişini $\mathbf{x}_0 = \mathbf{0}$ noktasından ve rastgele bir $\mathbf{x}_0$ noktasından çalıştırın; her iki limiti ve normlarını $\mathbf{A}^{+}\mathbf{b}$ ile karşılaştırın.
   :exlabel:`ex_mdl-svd-low-rank-ridgeless-gradient-descent`

<!--en:e3255a09-->
1. [code] **Newton-Schulz çekim havzası.** :numref:`subsec_mdl-orthogonalized-updates` içindeki $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$ Newton-Schulz yinelemesi $\mathbf{X} = \mathbf{M}/\|\mathbf{M}\|_F$ değerinden başlar.
    1. $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ bir ince SVD olsun. :eqref:`eq_mdl-odd-polynomial` bağıntısını kullanmadan doğrudan tek bir adımın her köşegen elemana uygulanan $p(\sigma) = \tfrac12(3\sigma-\sigma^3)$ ile $\mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$ ürettiğini gösterin.
    1. $(0,\sqrt3)$ aralığının 1'in doğrudan çekim havzası olduğunu gösterin: $p$ bu aralığı $(0, 1]$ içine gönderir ve her $\sigma_0\in(0,\sqrt3)$ için $p(p(\cdots p(\sigma_0)))$ iterasyonları 1'e yakınsar. $\sqrt3$ ötesindeki bazı başlangıç değerlerinin de 1'e ulaştığını ($2.15$ deneyin), bazılarının ise ulaşmadığını (2 deneyin) gösterin. $p(1-e)$ ifadesini $e$'nin kuvvetleri cinsinden açın. 1'e olan uzaklık küçüldükten sonra ne kadar hızlı daralır?
    1. $6\times4$ boyutlu bir Gauss $\mathbf{M}$ matrisi için yineleme $c = \|\mathbf{M}\|_F$ ve $c = \sigma_1(\mathbf{M})$ değerleriyle $\mathbf{M}/c$ noktasından başlatıldığında $\|\mathbf{X}-\mathbf{U}\mathbf{V}^\top\|_F < 10^{-6}$ koşuluna ulaşana kadar geçen adım sayılarını sayın. Her iki sayımı, ölçekleme sonrasındaki en küçük tekil değer $s_{\min}$ olmak üzere $\log_{3/2}(1/s_{\min})+4$ tahminiyle karşılaştırın. $\sigma_1(\mathbf{M})$ bir adım kazandırdığı halde Muon neden $\|\mathbf{M}\|_F$ değerine böler?
    1. İterasyonu $c = \sigma_1(\mathbf{M})/2$ ve $c = \sigma_1(\mathbf{M})/2.5$ seçerek $\mathbf{M}/c$ noktasından başlatın. Her bir durumda neye yakınsar? Her iki sonucu da (b) şıkkındaki $p$ polinomuyla açıklayın.
   :exlabel:`ex_mdl-svd-low-rank-newton-schulz-basin`

<!--en:62944835-->
1. [code] **Kutupsal çarpan ve Procrustes.** ● :eqref:`eq_mdl-polar` kutupsal ayrışımı kare bir matrisi $\mathbf{Q}$ ortogonal ve $\mathbf{P}$ simetrik pozitif yarı tanımlı olmak üzere $\mathbf{A} = \mathbf{Q}\mathbf{P}$ biçiminde yazar.
    1. $\mathbf{P} = (\mathbf{A}^\top\mathbf{A})^{1/2}$ çarpanının $\mathbf{A}$ tarafından biricik biçimde belirlendiğini ve $\mathbf{A}$ tersinir olduğunda $\mathbf{Q}$ çarpanının da $\mathbf{A}$ tarafından belirlendiğini gösterin. $\operatorname{diag}(1, 0)$ matrisi için iki farklı kutupsal ayrışım verin.
    1. $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$ matrisinin Frobenius normunda $\mathbf{A}$ matrisine en yakın ortogonal matris olduğunu gösterin. Problemi ortogonal $\mathbf{R}$ matrisleri üzerinde $\operatorname{tr}(\mathbf{R}^\top\mathbf{A})$ izini maksimize etmeye indirgeyin.
    1. Aralarında bir döndürme farkı bulunan iki gömme uzayı, eşleştirilmiş $\mathbf{X},\mathbf{Y}\in\mathbb{R}^{d\times N}$ noktalarından ortogonal $\mathbf{R}$ üzerinde $\|\mathbf{R}\mathbf{X}-\mathbf{Y}\|_F$ minimize edilerek hizalanabilir. Minimize edicinin $\mathbf{Y}\mathbf{X}^\top$ çarpımının kutupsal çarpanı olduğunu göstermek için (b) şıkkını kullanın. Bunu $d = 50$, $N = 1000$, rastgele bir ortogonal $\mathbf{R}$ (bir Gauss matrisinin QR ayrışımındaki $\mathbf{Q}$ çarpanı), Gauss $\mathbf{X}$ ve $s\in\{0, 0.1, 1, 3\}$ için bağımsız ve özdeş dağılımlı $\mathcal{N}(0, s^2)$ elemanlarına sahip $\mathbf{E}$ ile $\mathbf{Y} = \mathbf{R}\mathbf{X}+\mathbf{E}$ üzerinde sınayın. Bu tahmin ile kısıtsız en küçük kareler tahmini $\mathbf{Y}\mathbf{X}^{+}$ için $\|\hat{\mathbf{R}}-\mathbf{R}\|_F/\sqrt d$ değerlerini karşılaştırın.
   :exlabel:`ex_mdl-svd-low-rank-polar-procrustes`

<!--en:e4bbc2a2-->
1. [code] **Rastgeleleştirilmiş görüntü uzayı bulucu.** ● :numref:`subsec_mdl-spectrum-control` içindeki rastgeleleştirilmiş SVD, $\mathbf{A}$ matrisini bir Gauss $\boldsymbol\Omega\in\mathbb{R}^{n\times(k+p)}$ matrisiyle çarpar, $\mathbf{Y} = \mathbf{A}\boldsymbol\Omega$ matrisini ortonormalleştirerek $\mathbf{Q}$ elde eder ve $\mathbf{Q}^\top\mathbf{A}$ matrisinin SVD'sini kerte $k$ düzeyinde budar.
    1. Bu algoritmayı gerçekleştirin. Rastgele ortonormal $\mathbf{U}$ ve $\mathbf{V}$ matrisleriyle $\mathbf{A}\in\mathbb{R}^{1000\times500}$ matrisini bir kez hızlı azalan $\sigma_i = e^{-i/5}$ spektrumuyla, bir kez de yavaş azalan $\sigma_i = 1/i$ spektrumuyla $\mathbf{U}\operatorname{diag}(\sigma_1,\ldots,\sigma_{500})\mathbf{V}^\top$ biçiminde kurun. $k = 20$ ve $p\in\{0, 5, 10\}$ için $k$ kerteli sonucun spektral norm hatasını :eqref:`eq_mdl-eckart-young` içindeki minimum olan $\sigma_{k+1}$ değerine bölün ve 10 farklı $\boldsymbol\Omega$ çekilişi üzerinden ortalamasını alın. Fazladan örnekleme tek başına neden bir spektrum için yeterliyken diğeri için yeterli değildir?
    1. $q\in\{1, 2\}$ için $\mathbf{Y}$ yerine $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}\boldsymbol\Omega$ koyun. Oranlar her bir spektrum için nasıl değişir? $q$ parametresinin etkisini $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}$ matrisinin tekil değerleriyle açıklayın. Her bir türev $\mathbf{A}$ veya $\mathbf{A}^\top$ ile kaç çarpım gerektirir?
   :exlabel:`ex_mdl-svd-low-rank-randomized-range-finder`

<!--en:0cd07d81-->
1. [code] **Optimal sert eşikleme.** ●● :citet:`Gavish.Donoho.2014` tarafından verilen $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$ eşiği, tek bir sinyal bileşeninin davranışından kaynaklanır. $\mathbf{u},\mathbf{v}$ birim vektörler, $\theta > 0$ ve $\mathbf{N}$ bağımsız ve özdeş dağılımlı $\mathcal{N}(0, \sigma_{\text{noise}}^2)$ Gauss elemanlarına sahip bir matris olmak üzere $\mathbf{A} = \theta\,\mathbf{u}\mathbf{v}^\top+\mathbf{N}$ matrisi $n\times n$ boyutlu olsun. $x = \theta/(\sqrt n\,\sigma_{\text{noise}})$ yazalım ve çiftin işareti $\mathbf{u}^\top\hat{\mathbf{u}}\ge0$ olacak biçimde seçilmiş $\mathbf{A}$ matrisinin en büyük tekil üçlüsü $(\sigma_1, \hat{\mathbf{u}}, \hat{\mathbf{v}})$ olsun. $n\to\infty$ iken :citet:`Benaych-Georges.Nadakuditi.2012`, $x\le1$ olduğunda $\sigma_1$ değerinin $2\sqrt n\,\sigma_{\text{noise}}$ yığın sınırına yakınsadığını ve tekil vektörlerin $\mathbf{u}$ ile $\mathbf{v}$ vektörlerine dik hale geldiğini; $x > 1$ için ise şu limitlerin sağlandığını gösterir:

   $$\frac{\sigma_1}{\sqrt n\,\sigma_{\text{noise}}}\to x+\frac1x,\qquad
   (\mathbf{u}^\top\hat{\mathbf{u}})^2\to1-\frac1{x^2},\qquad
   (\mathbf{v}^\top\hat{\mathbf{v}})^2\to1-\frac1{x^2}.$$

   $x = 1$ noktasındaki bu geçiş, :numref:`sec_mdl-eigendecompositions` içindeki Alıştırma :exref:`ex_mdl-eigendecomposition-spiked-covariance` kapsamında incelenen $\beta = \sqrt c$ özdeğer geçişinin tekil değer karşılığıdır.

    1. $\theta\,\mathbf{u}\mathbf{v}^\top$ sinyali için iki tahmin, kerte-bir budaması $\sigma_1\hat{\mathbf{u}}\hat{\mathbf{v}}^\top$ ile sıfır matrisidir. Her birinin karesel Frobenius hatasını $\theta$, $\sigma_1$, $\mathbf{u}^\top\hat{\mathbf{u}}$ ve $\mathbf{v}^\top\hat{\mathbf{v}}$ cinsinden ifade edin.
    1. Limitleri kullanarak budamanın tam olarak $x > \sqrt3$ olduğunda daha küçük asimptotik hataya sahip olduğunu ve $x = \sqrt3$ noktasındaki tekil değerin $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$ olduğunu gösterin. Hangi sinyal şiddetleri gürültü sınırının üzerinde kaldığı halde yine de atılması gereken bir tekil değer üretir?
    1. $n = 500$ ve $\sigma_{\text{noise}} = 1/\sqrt n$ için $x\in\{0.5, 1.2, 1.5, \sqrt3, 2, 3\}$ değerlerinin her birinde 10 çekiliş yaparak (a) ve (b) şıklarını sınayın: $\sigma_1$, kosinüs kareleri ve her iki hatayı kendi limitleriyle karşılaştırın.
   :exlabel:`ex_mdl-svd-low-rank-optimal-hard-threshold`

<!--en:a4371b20-->
[Tartışmalar](https://d2l.discourse.group/t/36826)

<!--en:534fc39e-->
Tekil değer ayrışımı ve düşük kerteli yaklaşıklama<br>**iki ortonormal baz · dört alt uzay · Eckart-Young ve PCA · sözde ters ve koşullanma · LoRA ve Muon**

<!--en:6349d81d-->
::: {.slide title="Derin Öğrenme İçin Tek Bir Baz Neden Yeterli Değildir?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:c1455a7b-->
- **Dikdörtgen katmanlar ve veri tabloları:** $\mathbf{W} \in \mathbb{R}^{m \times n}$ ağırlık matrisleri ve $\mathbf{X} \in \mathbb{R}^{n \times d}$ veri tabloları kare değildir; dolayısıyla özdeğerler var değildir.

<!--en:6cda47d3-->
- **İki ortonormal baz ($\mathbf{V}$ ve $\mathbf{U}$):** Bir $\mathbf{V}$ girdi bazını bir $\mathbf{U}$ çıktı bazıyla eşleştirmek *her* matrisi negatif olmayan $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$ germelerine dönüştürür.

<!--en:e9c0303f-->
- **Düşük kerteli sıkıştırma:** $400 \times 500$ boyutlu bir kedi fotoğrafının $k = 20$ adet kerte-1 parçasını tutmak, $8\%$ bağıl hatayla $9\%$ depolama alanı kullanır.

<!--en:5b7ae00f-->
::: {.slide title="SVD: Döndür, Eksenler Boyunca Ger, Döndür"}

<!--en:c638361f-->
[Çarpanlara Ayırma]{.kicker}

<!--en:5c02b670-->
- **Teorem ($\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$):** Gerçel her $m \times n$ matris; dik $\mathbf{U} \in \mathbb{R}^{m \times m}$ (sol tekil vektörler $\mathbf{u}_i$), $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$ elemanlı köşegen $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$ ve dik $\mathbf{V} \in \mathbb{R}^{n \times n}$ (sağ tekil vektörler $\mathbf{v}_i$) çarpanlarına ayrılır.

<!--en:ef55f139-->
- **Yönsel etki ($\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$):** $\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top\mathbf{x}$ çarpımını sağdan sola okumak $\{\mathbf{v}_i\}$ girdi çatısını koordinat eksenleri üzerine döndürür ($\mathbf{V}^\top$), $i$. ekseni $\sigma_i$ ile gerer ($\boldsymbol{\Sigma}$) ve $\{\mathbf{u}_i\}$ çıktı çatısı üzerine döndürür ($\mathbf{U}$).

<!--en:2721299c-->
::: {.slide title="SVD'nin Tam, İnce, Tıkız ve İkili Biçimleri"}

<!--en:c5c8a7c2-->
[SVD Gösterimleri]{.kicker}

<!--en:0279e1f4-->
- **Tam ve ince SVD:** Tam SVD kare dik $\mathbf{U}_{m\times m}, \mathbf{V}_{n\times n}$ matrislerini korur; ince SVD ise $p = \min(m, n)$ sütunu korur (`full_matrices=False`).

<!--en:a8c3cac7-->
- **Tıkız SVD ($r = \operatorname{rank}\mathbf{A}$):** Yalnızca pozitif $\sigma_1 \ge \cdots \ge \sigma_r > 0$ germelerini korur.

<!--en:fb35f186-->
- **İkili toplam:** $\mathbf{A} = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ ifadesi kerte-1 dış çarpımları en ağırdan en hafife sıralar.

<!--en:33106fe2-->
::: {.slide title="Varlık İspatı: AᵀA Üzerinde Spektral Teorem"}

<!--en:04d85825-->
[SVD Neden Her Zaman Vardır]{.kicker}

<!--en:1fbc43da-->
- **1. Pozitif yarı tanımlı $\mathbf{A}^\top\mathbf{A}$ Gram matrisini köşegenleştirin:** Ortonormal $\mathbf{v}_1, \ldots, \mathbf{v}_n$ özvektörleri $\lambda_1 \ge \cdots \ge \lambda_n \ge 0$ özdeğerlerine sahiptir.

<!--en:0a5b5b14-->
- **2. İleri taşıyın ($\sigma_i = \sqrt{\lambda_i}$):** $i \le r$ için $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$ koyun; $i > r$ için $\|\mathbf{A}\mathbf{v}_i\|^2 = 0 \implies \mathbf{A}\mathbf{v}_i = \mathbf{0}$ olur.

<!--en:3ebde1a3-->
- **3. Kendiliğinden ortonormallik:** $\mathbf{u}_i^\top\mathbf{u}_j = \frac{\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_j}{\sigma_i\sigma_j} = \delta_{ij}$.

<!--en:ac5ce1c0-->
::: {.slide title="Çözümlü Örnek: Kusurlu T Kesmesinin SVD'si"}

<!--en:3edeee5b-->
[Elle ve Sayısal SVD]{.kicker}

<!--en:1d57f2ef-->
- **Altın oran germeleri:** $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ için $\mathbf{T}^\top\mathbf{T} = \left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$ matrisi $\operatorname{tr} = 3, \det = 1$ değerlerine ve $\varphi = (1+\sqrt{5})/2 \approx 1.618$ olmak üzere $\lambda = (3 \pm \sqrt{5})/2 = \varphi^2, \varphi^{-2}$ özdeğerlerine sahiptir; bu da $\sigma_1 = \varphi \approx 1.618$ ve $\sigma_2 = 1/\varphi \approx 0.618$ verir.

<!--en:ae7a0261-->
- **Girdi ve çıktı açıları:** $(\mathbf{T}^\top\mathbf{T} - \varphi^2\mathbf{I})\mathbf{v}_1 = \mathbf{0}$ denklemini çözmek $58.3^\circ$ açısında $\mathbf{v}_1 \propto (1, \varphi)$ ve $31.7^\circ$ açısında $\mathbf{u}_1 = \mathbf{T}\mathbf{v}_1/\varphi \propto (\varphi, 1)$ üretir; dolayısıyla $\mathbf{T} = \mathbf{R}_{31.7^\circ}\operatorname{diag}(\varphi, 1/\varphi)\mathbf{R}_{58.3^\circ}^\top$ elde edilir:

<!--en:23abfc76-->
::: {.slide title="Çözümlü Örnek: Kusurlu T Kesmesinin SVD'si (Devamı)"}

<!--en:3edeee5b-2-->
[Elle ve Sayısal SVD]{.kicker}

<!--en:5f55c37e-->
::: {.slide title="Kodda AᵀA Üzerinden Dikdörtgen Bir SVD İnşası"}

<!--en:3edeee5b-3-->
[Elle ve Sayısal SVD]{.kicker}

<!--en:d138db82-->
İspat reçetesini $3 \times 2$ boyutlu bir matris ($\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$, $\lambda = 12 \pm \sqrt{40}$) üzerinde uygulamak, $(\mathbf{u}_i, \mathbf{v}_i) \mapsto (-\mathbf{u}_i, -\mathbf{v}_i)$ ortak işaret değişimlerine kadar `np.linalg.svd` çıktısını yeniden üretir:

<!--en:43def4c0-->
**Kütüphaneler neden Golub-Kahan iki köşegenlileştirmesi kullanır:** $\mathbf{A}^\top\mathbf{A}$ varlığı ispatlasa da kayan nokta aritmetiğinde $\mathbf{A}^\top\mathbf{A}$ oluşturmak koşul sayısının karesini ($\kappa(\mathbf{A})^2$) alır ve küçük tekil değerleri siler. Üretim ortamındaki SVD çözücüleri dik dönüşümleri doğrudan $\mathbf{A}$ üzerine uygular.

<!--en:6786d638-->
::: {.slide title="En Büyük Germe, Normlar ve Özdeğer Bağlantıları"}

<!--en:1d0451bf-->
[Tekil Değerler ve Özdeğerler]{.kicker}

<!--en:895624a0-->
- **Tekil değerlerden normlar:** $\|\mathbf{A}\|_2 = \max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\| = \sigma_1$ ($\mathbf{v}_1$ yönünde ulaşılır) ve $\|\mathbf{A}\|_F^2 = \sum_{i=1}^r \sigma_i^2$.

<!--en:87b68b3b-->
- **Tekil değerler $\neq$ özdeğer modülleri:** $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ örnek matrisinde $|\lambda_{1,2}| = \sqrt{5} \approx 2.236$ iken $\sigma_1 \approx 3.618, \sigma_2 \approx 1.382$ olur.

<!--en:8800d6ef-->
- **Hacim özdeşliği:** $|\det\mathbf{A}| = \prod_i \sigma_i = \prod_i |\lambda_i| = 5$.

<!--en:e5633e34-->
::: {.slide title="SVD'den Dört Temel Alt Uzay"}

<!--en:8d124865-->
[Alt Uzay Geometrisi]{.kicker}

<!--en:e24b019b-->
- **Tam kerte ($r = \#\{\sigma_i > 0\}$):** Dik matrisler boyutu korur; dolayısıyla $\operatorname{rank}\mathbf{A} = \operatorname{rank}\boldsymbol{\Sigma} = r$ olur.

<!--en:65b49f33-->
- **Dört alt uzayın tümü için ortonormal bazlar:**
  - *Satır uzayı* $\operatorname{col}(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_r\} \subseteq \mathbb{R}^n$;
  - *Sıfır uzayı* $\ker(\mathbf{A}) = \operatorname{span}\{\mathbf{v}_{r+1}, \ldots, \mathbf{v}_n\} \subseteq \mathbb{R}^n$;
  - *Sütun uzayı* $\operatorname{col}(\mathbf{A}) = \operatorname{span}\{\mathbf{u}_1, \ldots, \mathbf{u}_r\} \subseteq \mathbb{R}^m$;
  - *Sol sıfır uzayı* $\ker(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{u}_{r+1}, \ldots, \mathbf{u}_m\} \subseteq \mathbb{R}^m$.

<!--en:bcdaf05a-->
- **Satır uzayı üzerinde bire bir eşleme:** $\mathbf{A}$, $\mathbf{v}_i \mapsto \sigma_i\mathbf{u}_i$ ($i \le r$) dönüşümünü bire bir yapar ve $\ker\mathbf{A}$ uzayını sıfıra ezer.

<!--en:ab12972a-->
::: {.slide title="Sayısal Kerte ve Kayan Nokta Eşiklemesi"}

<!--en:af221f3a-->
[Uygulamada Alt Uzay Geometrisi]{.kicker}

<!--en:32f43893-->
- **Tam sıfırlar güvenilir değildir:** Yuvarlama hatası tekil değerleri $\|\mathbf{E}\|_2 \sim \epsilon_{\text{mach}}\sigma_1$ düzeyine kadar bozar (Weyl eşitsizliği); dolayısıyla matematiksel bir sıfır genellikle $10^{-15}\sigma_1$ civarında çok küçük bir sayı olarak ve yalnızca bazen tam $0$ olarak çıkar.

<!--en:bafa107f-->
- **Standart kerte toleransı:** `np.linalg.matrix_rank` işlevi $\text{tol} = \sigma_1 \max(m, n)\,\epsilon_{\text{mach}}$ değerini aşan tekil değerleri sayar:

<!--en:0de1e335-->
::: {.slide title="Budanmış SVD ve Eckart-Young Teoremi"}

<!--en:b543f5a2-->
[En İyi Düşük Kerteli Yaklaşıklama]{.kicker}

<!--en:ffd7cb7c-->
- **Kerte-$k$ budanmış SVD:** $\mathbf{A}_k = \sum_{i=1}^k \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ toplamı $mn$ yerine $k(m + n + 1)$ sayı saklar.

<!--en:2abd922f-->
- **Eckart-Young-Mirsky teoremi:** $\mathbf{A}_k$, hem spektral ($\sigma_{k+1}$) hem de Frobenius ($\sqrt{\sum_{i>k}\sigma_i^2}$) normlarında $\operatorname{rank}\mathbf{B} \le k$ koşulunu sağlayan tüm matrisler üzerinde $\|\mathbf{A} - \mathbf{B}\|$ farkını minimize eder.

<!--en:ff4cebcb-->
- **Teklik:** $\sigma_k > \sigma_{k+1}$ olduğu her durumda Frobenius normunda tektir.

<!--en:08e958b3-->
::: {.slide title="Alt Uzay Kesişimiyle Eckart-Young İspatı"}

<!--en:446a2f57-->
[Eckart-Young İspatı]{.kicker}

<!--en:1c08f8b4-->
- **Boyut sayımı ($\dim\mathcal{K} + \dim\mathcal{V} > n$):** $\operatorname{rank}\mathbf{B} \le k$ olan her rakip $\mathbf{B}$ matrisinin en az $n - k$ boyutlu bir $\mathcal{K} = \ker\mathbf{B}$ sıfır uzayı vardır; buna karşılık $\mathcal{V} = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_{k+1}\}$ alt uzayının boyutu $k + 1$ kadardır.

<!--en:8aa8500f-->
- **Önemsiz olmayan kesişim:** $(n - k) + (k + 1) = n + 1 > n$ olduğundan, $\mathcal{K} \cap \mathcal{V}$ kesişimi $\mathbf{B}\mathbf{x} = \mathbf{0}$ koşulunu sağlayan bir $\mathbf{x} = \sum_{i=1}^{k+1} c_i\mathbf{v}_i$ ($\sum c_i^2 = 1$) birim vektörü içerir.

<!--en:af7cdcdc-->
- **Alt sınır:** Bu $\mathbf{x}$ üzerinde $\mathbf{A}$ yine en az $\sigma_{k+1}$ kadar germe yapar:
  $$\|\mathbf{A} - \mathbf{B}\|_2^2 \ge \|\mathbf{A}\mathbf{x}\|^2 = \sum_{i=1}^{k+1} c_i^2\sigma_i^2 \ge \sigma_{k+1}^2$$

<!--en:d2fe36ab-->
::: {.slide title="Weyl Eşitsizliği ve Frobenius Normu İspatı"}

<!--en:bbe6e269-->
[Bozulma ve Frobenius Sınırı]{.kicker}

<!--en:c675117a-->
- **Weyl lemması:** $\mathbf{X} + \mathbf{Y}$ toplamını kerte-$(i+j-2)$ olan $\mathbf{X}_{i-1} + \mathbf{Y}_{j-1}$ budamasıyla karşılaştırarak $\sigma_{i+j-1}(\mathbf{X} + \mathbf{Y}) \le \sigma_i(\mathbf{X}) + \sigma_j(\mathbf{Y})$ elde edilir.

<!--en:301f86d1-->
- **1-Lipschitz kararlılığı ($j = 1$):** $|\sigma_i(\mathbf{A} + \mathbf{E}) - \sigma_i(\mathbf{A})| \le \|\mathbf{E}\|_2$.

<!--en:b02dc226-->
- **Frobenius ispatı ($j = k + 1$):** $\sigma_i(\mathbf{A} - \mathbf{B}) \ge \sigma_{k+i}(\mathbf{A}) \implies \|\mathbf{A} - \mathbf{B}\|_F^2 \ge \sum_{i>k}\sigma_i^2$.

<!--en:8325b921-->
::: {.slide title="400×500 Bir Fotoğraf Üzerinde Eckart-Young"}

<!--en:f4d7a406-->
[Düşük Kerteli Sıkıştırma]{.kicker}

<!--en:0401e6b4-->
- **Kuvvet yasası sönümlemesi ($\sigma_i \propto i^{-1.1}$):** Doğal görüntülerin hızla azalan tekil değerleri olduğundan, $k = 20$ ikili terim parametrelerin yalnızca $9\%$ kadarını kullanarak Frobenius enerjisinin $99.4\%$ kısmını ($8\%$ bağıl hata) yakalar ve en büyük 20 görüntü sütunu üzerine yapılan izdüşümü ($31\%$ hata) yaklaşık $4\times$ farkla geride bırakır.

<!--en:ee83e44a-->
::: {.slide title="Enerji Oranı, Merkezleme ve SVD ile Gürültü Giderme"}

<!--en:ac2363f5-->
[k Kertesini Seçme]{.kicker}

<!--en:fc7bc863-->
- **Frobenius enerji oranı:** Kerte $k$ düzeyinde korunan toplam karesel enerji kesri bağıl Frobenius hatasını doğrudan belirler:
  $$\text{Energy}(k) = \frac{\sum_{i \le k} \sigma_i^2}{\sum_{i=1}^r \sigma_i^2} = 1 - \frac{\|\mathbf{A} - \mathbf{A}_k\|_F^2}{\|\mathbf{A}\|_F^2}$$

<!--en:6bc9b36e-->
- **Ortalama baskınlığı ve Gavish-Donoho gürültü gidermesi:** Merkezlenmemiş fotoğrafta $\sigma_1^2$ yalnızca ortalama parlaklıktan ötürü enerjinin $89\%$ kısmını tutar; toplamsal $\mathbf{A} = \mathbf{B} + \mathbf{N}$ ($\sigma_{\text{noise}}$) gürültüsü altında en uygun katı eşikleme $\tfrac{4}{\sqrt{3}}\sqrt{n}\,\sigma_{\text{noise}} \approx 2.309\sqrt{n}\,\sigma_{\text{noise}}$ altındaki tekil değerleri atar.

<!--en:e8285937-->
::: {.slide title="Enerji Oranı, Merkezleme ve SVD ile Gürültü Giderme (Devamı)"}

<!--en:ac2363f5-2-->
[k Kertesini Seçme]{.kicker}

<!--en:12883fff-->
::: {.slide title="Merkezlenmiş SVD Üzerinden Temel Bileşenler Analizi"}

<!--en:01a7963e-->
[Boyut İndirgeme]{.kicker}

<!--en:71672a77-->
- **Önce merkezleyin ($\tilde{\mathbf{X}} = \mathbf{X} - \mathbf{1}\bar{\mathbf{x}}^\top$):** En uygun $k$ boyutlu afin düzlem her zaman $\bar{\mathbf{x}}$ örneklem ortalamasından geçer ve kovaryansı $\mathbf{C} = \tfrac{1}{n}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} = \tfrac{1}{n}\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$ olur.

<!--en:870e8729-->
- **En büyük varyans = en küçük hata:** Rayleigh ve Eckart-Young uyarınca $\tilde{\mathbf{X}}$ matrisinin en büyük sağ tekil vektörleri $\mathbf{v}_1, \ldots, \mathbf{v}_k$ izdüşürülmüş varyansı ($\sigma_i^2/n$) maksimize ederken aynı anda yeniden oluşturma hatasını minimize eder:
  $$\tilde{\mathbf{X}}\mathbf{V}_k\mathbf{V}_k^\top = \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^\top = \tilde{\mathbf{X}}_k$$

<!--en:1ea42704-->
::: {.slide title="Kodda PCA Varyansı ve Yeniden Oluşturma Hatası"}

<!--en:653250e1-->
[Uygulamada PCA]{.kicker}

<!--en:e8327347-->
Anakütle standart sapmaları $3.0$ ve $0.8$ olacak biçimde $36^\circ$ döndürülmüş 300 noktalık bir bulut üzerinde merkezlenmiş verinin SVD'si temel ekseni geri elde eder ve ortalama karesel kerte-1 hatasını $\sigma_2^2/n$ ile eşleştirir:

<!--en:e463bb22-->
**Merkezlemeyi unutursanız ne olur?** `X.mean(0)` çıkarılmadığında $\mathbf{v}_1$, en büyük yayılım ekseni yerine başlangıç noktasından bulutun $\bar{\mathbf{x}}$ kütle merkezine doğru yönelir.

<!--en:aa02b9ce-->
::: {.slide title="Moore-Penrose Sözde Tersi A⁺"}

<!--en:c3ab6d89-->
[Doğrusal Sistemlerin Çözümü]{.kicker}

<!--en:6941a537-->
- **Sıfırdan farklı germelerin tersini alma:** Herhangi bir $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \in \mathbb{R}^{m \times n}$ için *Moore-Penrose sözde tersi* $\mathbf{A}^+ \in \mathbb{R}^{n \times m}$ şöyledir:
  $$\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$$
  burada $\sigma_i > 0$ için $\boldsymbol{\Sigma}^+_{ii} = 1/\sigma_i$, aksi durumda ise $0$ olur.

<!--en:584dadfc-->
- **En küçük normlu en küçük kareler ($\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$):** $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ ve $\mathbf{c} = \mathbf{U}^\top\mathbf{b}$ tekil koordinatlarında $\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 = \sum_{i \le r}(\sigma_i y_i - c_i)^2 + \sum_{i > r} c_i^2$ yazılır.

<!--en:5a3a695e-->
- **Ayrık roller:** $y_i = c_i/\sigma_i$ ($i \le r$) seçmek artığı minimize ederken, sıfır uzayı koordinatlarını $y_i = 0$ ($i > r$) seçmek $\|\mathbf{x}\| = \|\mathbf{y}\|$ normunu minimize eder.

<!--en:b89786e5-->
::: {.slide title="Spektral Bir Süzgeç Olarak Ridge Regresyonu"}

<!--en:e5951b8f-->
[Düzenlileştirilmiş En Küçük Kareler]{.kicker}

<!--en:88887837-->
- **Küçük tekil değerler neden tehlikelidir:** $\mathbf{A}^+\mathbf{b} = \sum_{i \le r} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\mathbf{v}_i$ toplamında çok küçük bir $\sigma_i$ değerine bölmek $\mathbf{u}_i$ boyunca ölçüm gürültüsünü $1/\sigma_i$ çarpanıyla büyütür.

<!--en:dce07e2d-->
- **Ridge regresyonu ve budanmış SVD süzgeç çarpanları:** $\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 + \lambda\|\mathbf{x}\|^2$ ridge regresyonu (ağırlık sönümü), $\sigma_i^2 \ll \lambda$ olan yönleri keskin biçimde kesip atmak yerine düzgün biçimde sönümler:
  $$\mathbf{x}_\lambda = (\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b} = \sum_{i=1}^r \underbrace{\frac{\sigma_i^2}{\sigma_i^2 + \lambda}}_{\text{ridge filter}} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i$$

<!--en:476fa6b8-->
::: {.slide title="Spektral Bir Süzgeç Olarak Ridge Regresyonu (Devamı)"}

<!--en:e5951b8f-2-->
[Düzenlileştirilmiş En Küçük Kareler]{.kicker}

<!--en:dd6280ee-->
::: {.slide title="Koşul Sayısı κ(A) = σ₁ / σᵣ"}

<!--en:7fee687a-->
[Duyarlılık ve Koşullanma]{.kicker}

<!--en:951dbff6-->
- **Uç germelerin oranı:** $\kappa(\mathbf{A}) = \sigma_1/\sigma_r \ge 1$ (dik $\mathbf{Q}$ için $\kappa = 1$; tekil matrisler için $\kappa = \infty$).

<!--en:8952f9ff-->
- **Bağıl hata büyütmesi:** $\mathbf{A}\mathbf{x} = \mathbf{b}$ sistemini $\delta\mathbf{b}$ kadar bozmak bağıl çözüm hatasını en fazla $\kappa(\mathbf{A})$ çarpanıyla büyütür: $\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa(\mathbf{A})\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$.

<!--en:334a9eb7-->
- **Gram karesi:** $\kappa(\mathbf{A}^\top\mathbf{A}) = (\sigma_1/\sigma_r)^2 = \kappa(\mathbf{A})^2$.

<!--en:532e26c1-->
::: {.slide title="Koşul Sayısı Büyütmesi ve Dar Vadiler"}

<!--en:8ac50f08-->
[Kodda ve Optimizasyonda Koşullanma]{.kicker}

<!--en:1a3f826c-->
- **Gradyan inişinde zikzak çizme:** $\tfrac{1}{2}\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2$ üzerinde eşyükselti kümelerinin eksen oranı $\kappa(\mathbf{A})$ iken $\mathbf{H} = \mathbf{A}^\top\mathbf{A}$ Hesse matrisinin koşul sayısı $\kappa(\mathbf{A})^2$ olur; bu da gradyan inişinin dik vadi duvarları arasında sekmesine yol açar.

<!--en:1a4f4500-->
::: {.slide title="LoRA: Önceden Eğitilmiş Ağırlıkların Düşük Kerteli Uyarlaması"}

<!--en:c282af95-->
[Modern Derin Öğrenmede SVD]{.kicker}

<!--en:66c5e62b-->
- **Paralel kerte-$k$ yan yolu:** LoRA önceden eğitilmiş bir $\mathbf{W} \in \mathbb{R}^{m \times n}$ ağırlığını dondurur ve kerte-$k$ bir $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$ güncellemesi öğrenir ($\mathbf{B} \in \mathbb{R}^{m \times k}$, $\mathbf{A} \in \mathbb{R}^{k \times n}$):
  $$\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$$

<!--en:d88c4699-->
- **$256\times$ parametre sıkıştırması:** $4096 \times 4096$ boyutlu bir Transformer katmanı ($16.8\text{M}$ ağırlık) için kerte $k = 8$ yalnızca $k(m+n) = 65{,}536$ parametreyi ($0.39\%$) eğitir ve sıfır çıkarım ek yüküyle $\mathbf{W}$ içine birleştirilir.

<!--en:e7632779-->
- **Eckart-Young ne söyler:** Herhangi bir tam $\Delta\mathbf{W}_{\text{full}}$ güncellemesine kerte-$k$ bir bağdaştırıcıyla $\sigma_{k+1}(\Delta\mathbf{W}_{\text{full}})$ hata payı içinde yaklaşılabilir; LoRA, *bir* düşük kerteli güncelleme düşük kayba ulaştığında çalışır ve bu Eckart-Young teoreminin bir sonucu değil deneysel bir bulgudur.

<!--en:bb7116ae-->
::: {.slide title="Kutupsal Ayrışım ve Muon'un Newton-Schulz Döngüsü"}

<!--en:3404bb3f-->
[Dikleştirilmiş Matris Güncellemeleri]{.kicker}

<!--en:848c8ee2-->
- **Kutupsal çarpan ($\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$):** En yakın dik matristir ($\sigma_i \to 1$) ve etkin tüm yönleri birim ölçekte güncellemek için Muon tarafından kullanılır.

<!--en:16ebe4d9-->
- **Matris çarpımlı Newton-Schulz döngüsü:** $\mathbf{M}/\|\mathbf{M}\|_F$ değerinden başlayarak $\mathbf{X}_{t+1} = \tfrac{1}{2}(3\mathbf{X}_t - \mathbf{X}_t\mathbf{X}_t^\top\mathbf{X}_t)$ yinelemesini çalıştırmak $p(\sigma) = \tfrac{1}{2}(3\sigma - \sigma^3) \to 1$ dönüşümünü uygular.

<!--en:01874494-->
::: {.slide title="Kutupsal Ayrışım ve Muon'un Newton-Schulz Döngüsü (Devamı)"}

<!--en:3404bb3f-2-->
[Dikleştirilmiş Matris Güncellemeleri]{.kicker}

<!--en:caa05cc5-->
::: {.slide title="Spektral Normalleştirme ve Azalmayı Ölçme"}

<!--en:12a018c4-->
[Spektrumları Denetleme ve İnceleme]{.kicker}

<!--en:4324e5b6-->
- **$\sigma_1 = \|\mathbf{W}\|_2$ ile Lipschitz denetimi:** $\|\mathbf{W}\mathbf{x} - \mathbf{W}\mathbf{x}'\| \le \sigma_1\|\mathbf{x} - \mathbf{x}'\|$ olduğundan, spektral normalleştirme her güncellemede dönüşümlü kuvvet iterasyonunun ($\mathbf{u} \leftarrow \mathbf{W}\mathbf{v}$, $\mathbf{v} \leftarrow \mathbf{W}^\top\mathbf{u}$) 1 adımıyla izlenen $\sigma_1$ tahminine $\mathbf{W}$ matrisini böler.

<!--en:0cf125e8-->
- **Düşük kerte varsayılmamalı, ölçülmelidir:** $400 \times 500$ boyutlu bir Gauss gürültü matrisi ile ortalanmış kedi fotoğrafımızın karşılaştırılması, düşük kerteli sıkıştırmanın neden spektral azalma gerektirdiğini gösterir:

<!--en:77589ef0-->
::: {.slide title="Kavram Kontrolü: SVD, Eckart–Young ve Koşullanma"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:f2fddd7e-->
1. **Tekil değerler ve özdeğerler:** Özdeğerleri $2 \pm i$ ($|\lambda| = \sqrt{5}$) olan $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ matrisinin tekil değerleri $\sqrt{5}$ değerine eşit midir? $\sigma_1, \sigma_2$ ile $\det\mathbf{A} = 5$ arasındaki ilişki nedir?

<!--en:e4ee50ac-->
2. **Kesme dönüşümünün koşul sayısı:** $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ kesme matrisinin tekil değerleri $\sigma_1 = \varphi$ ve $\sigma_2 = 1/\varphi$ ($\varphi \approx 1.618$) olarak veriliyor. $\kappa(\mathbf{T})$ ve $\kappa(\mathbf{T}^\top\mathbf{T})$ nedir?

<!--en:56eaab30-->
3. **Eksik belirlenmiş sözde ters:** Tek denklemli $x_1 + x_2 = 2$ sistemi için sözde ters hangi $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ çözümünü döndürür ve neden?

<!--en:51647851-->
**Yanıtlar:**
**1.** Hayır: $\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ matrisinin özdeğerleri $\sigma_{1,2}^2 = (15 \pm 5\sqrt{5})/2$ olup $\sigma_1 \approx 3.618$ ve $\sigma_2 \approx 1.382$ verir; çarpımları $\sigma_1\sigma_2 = 5 = |\det\mathbf{A}| = |\lambda_1\lambda_2|$ olur.
**2.** $\kappa(\mathbf{T}) = \sigma_1/\sigma_2 = \varphi / (1/\varphi) = \varphi^2 \approx 2.618$ olur ve Gram matrisini oluşturmak bunu karesine çıkararak $\kappa(\mathbf{T}^\top\mathbf{T}) = \varphi^4 \approx 6.854$ yapar.
**3.** $\hat{\mathbf{x}} = (1, 1)$; $x_1 + x_2 = 2$ doğrusu üzerinde başlangıç noktasına en yakın biricik noktadır ($(1, -1)$ sıfır uzayı vektörü yönündeki bileşeni sıfırdır).

<!--en:bdfd89ce-->
::: {.slide title="Özet: Tekil Değer Ayrışımı"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:90899ac6-->
| Kavram / araç | Matematiksel ifade | Temel özellik ve derin öğrenmedeki rolü |

<!--en:7e10e6bb-->
| **SVD ve diyadik toplam** | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ | Her $m \times n$ matris için vardır; $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ ile $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$ |

<!--en:a31b6905-->
| **Dört alt uzay ve normlar** | $r = \#\{\sigma_i > 0\}$, $\|\mathbf{A}\|_2 = \sigma_1$, $\|\mathbf{A}\|_F^2 = \sum \sigma_i^2$ | $\mathbf{v}_{1..r}$ satır uzayını, $\mathbf{v}_{r+1..n}$ sıfır uzayını, $\mathbf{u}_{1..r}$ sütun uzayını, $\mathbf{u}_{r+1..m}$ sol sıfır uzayını gerer |

<!--en:6dcfc3e0-->
| **Eckart–Young ve PCA** | $\|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}$, $\|\mathbf{A} - \mathbf{A}_k\|_F^2 = \sum_{i>k} \sigma_i^2$ | Budanmış SVD $\mathbf{A}_k$ en uygun $k$ kerteli yaklaşıklamadır; ortalanmış veride $\tilde{\mathbf{X}}_k$ PCA verir |

<!--en:46013541-->
| **Sözde ters ve ridge** | $\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$, süzgeç $\frac{\sigma_i^2}{\sigma_i^2 + \lambda}$ | $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ en küçük normlu en küçük kareler uyumudur; ridge küçük $\sigma_i$ gürültüsünü sönümler |

<!--en:507f86d3-->
| **Koşul sayısı $\kappa(\mathbf{A})$** | $\kappa(\mathbf{A}) = \sigma_1/\sigma_r$, $\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$ | Hata büyütmesini ve vadi uzamasını sınırlar; $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ |

<!--en:a15e9770-->
| **LoRA, Muon ve Lipschitz** | $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$, $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$, $\mathbf{W}/\sigma_1$ | LoRA bağdaştırıcıları sıkıştırır; Newton–Schulz Muon için $\mathbf{U}\mathbf{V}^\top$ çarpımını hesaplar; $\sigma_1$ katman esnetmesini sınırlar |
