<!--en:5deb788f-->
# Fokker-Planck Denklemi ve Olasılık Akışı

<!--en:723a8449-->
Önceki bölüm, bir parçacığı gürültüyle tekmelerken orijine doğru çeken $dX=-X\,dt+\sqrt2\,dW$ stokastik diferansiyel denklemi olan Ornstein-Uhlenbeck sürecini simüle etmişti. Her çalıştırma farklı yollar çizmişti ve hiçbir tekil yol önceden tahmin edilemez. Yine de bir çalıştırmadan diğerine tekrarlanan bir şey vardır. $x=2$ konumundan yüz bin parçacık başlatın ve $t=0.5$ anındaki histogramlarına bakın: her çalıştırmada standart sapması $0.80$ yakınında, merkezi $1.21$ yakınında olan aynı çan eğrisi çıkar. Yolların rastgeleliği ortalamada birbirini götürür ve bulutun yoğunluğu deterministik biçimde hareket eder. Onu hangi denklem hareket ettirir?

<!--en:1a69af30-->
Adriaan Fokker ve Max Planck bu denklemi kararlı bir kuvvet ve rastgele tekmeler hisseden parçacıklar için yazmış :cite:`Fokker.1914,Planck.1917`, Andrey Kolmogorov ise onun her difüzyonun yoğunluğunu yönettiğini göstermiştir :cite:`Kolmogorov.1931`. Denklemin iki terimi vardır: sürüklenme yoğunluğu beraberinde taşır, gürültü ise onu yumuşatır. Yumuşatma terimi aynı zamanda bir taşıma, yani olasılığı yoğunluğun yüksek olduğu yerden düşük olduğu yere doğru hareket ettiren bir akış olarak da yazılabilir. Yoğunluk düzeyinden bakıldığında gürültü deterministik bir hız gibi davranır.

<!--en:f2ff599e-->
Bu gerçek üretici modeller için büyük önem taşır. Bir difüzyon modeli, gürültü ekleme sürecini geriye doğru çalıştırarak veri üretir. Pek çok başlangıç aynı uç noktaya vardığından gürültülü bir yolun uç noktasını başlangıcına geri götüren bir harita yoktur. Ancak tüm bulutun yoğunluğunun nasıl değiştiğini biliriz ve yoğunluğu ters yönde değişen süreçler inşa edebiliriz. Bunlardan biri, gürültünün dışa doğru akışla değiştirilmesiyle elde edilen bir adi diferansiyel denklemdir; parçacıkları her anda stokastik süreçle aynı histograma sahiptir. Diğeri ise yine bir stokastik süreçtir ve gürültüyü veriye dönüştürür. Her ikisinde de sürüklenmeyi ve gürültü miktarını seçmek bize aittir. Tek bir büyüklük ise bizim seçimimize bağlı değildir: her noktada ve her zamanda log-yoğunluğun arttığı yön.

<!--en:3fe6f6c5-->
Her adımı Ornstein-Uhlenbeck süreci ve bu yönün kapalı forma sahip olduğu iki modlu bir "veri" yoğunluğu üzerinde doğruluyoruz. Gerçek veri için bu yön bilinmez ve açık bıraktığımız soru da budur. Türetmeler akıldan silinse bile üç bağıntı kalmalıdır: Fokker-Planck bağıntısı :eqref:`eq_mdl-dyn-fokker-planck`, onun yumuşatma terimini taşımaya dönüştüren :eqref:`eq_mdl-dyn-diffusion-as-transport` özdeşliği ve :eqref:`eq_mdl-dyn-reverse-family` ters süreçler ailesi. Diverjans teoremine aşina bir okur :numref:`sec_mdl-dyn-vector-calculus` konusunu atlayabilir; sondaki olabilirlik formülü ve yanlılık hesabı ise ikinci bir okumaya bırakılabilir.

<!--en:3d4de2cc-->
## Yollardan Yoğunluklara

<!--en:b8bb2d34-->
### Yollar ve Marjinaller

<!--en:6373d13a-->
Bu bölümdeki her SDE şu biçimdedir:

<!--en:43f40f67-->
Burada $\mathbf{f} : \mathbb{R}^d \times [0, T] \to \mathbb{R}^d$ bir sürüklenme, $g(t)$ skaler bir gürültü genliği, $\mathbf W$ bir $d$ boyutlu Brown hareketi ve $\mathbf{X}_0 \sim p_0$ rastgele bir başlangıçtır. Kısa bir adımda parçacık, $\mathbf f\,dt$ artı her koordinatta $g^2\,dt$ varyanslı bağımsız bir Gauss tekmesi kadar yer değiştirir.

<!--en:8acbd7ce-->
Brown hareketinin bir gerçekleşmesi, her çalıştırmada farklı olan bir $\mathbf{X}_t$ yolu üretir. Bu bölümün nesnesi ise $\mathbf{X}_t$ rastgele değişkeninin **zaman marjinali** adı verilen $p_t(\mathbf{x})$ yoğunluğudur. Bu yoğunluk rastgeleliğin her iki kaynağı, yani $\mathbf{X}_0$ çekilişi ve yol boyunca eklenen gürültü üzerinden ortalama alır ve bu ortalama alma işlemi onu deterministik kılar.

<!--en:3aac8262-->
Bölüm boyunca kullandığımız örnek süreç, :numref:`sec_mdl-ornstein-uhlenbeck` içindeki $dX = -\theta X\,dt + g\,dW$ biçimli Ornstein-Uhlenbeck (OU) sürecidir. Bir $X_0 = x_0$ noktasından başlatıldığında marjinali Gauss çekirdeğidir ve onu şöyle yazarız:

<!--en:6649c4d8-->
Baştan sona $\theta = 1$ ve $g = \sqrt{2}$ alıyoruz; böylece varyans $g^2/(2\theta)=1$ değerinde doyuma ulaşır ve durağan dağılım $\mathcal{N}(0, 1)$ olur. Sürüklenme bulutun merkezini hareket ettirir, gürültü ise onu genişletir; Fokker-Planck denklemi bu iki etkiyi de $p_t$ üzerinde operatörlere dönüştürecektir.

<!--en:24fd990a-->
### Simüle Edilmiş Marjinaller

<!--en:a2355ded-->
SDE bölümü böyle bir bulutun momentlerini çekirdekle karşılaştırmıştı. Burada histogramın tamamına bakıyoruz: $100{,}000$ parçacık $x_0 = 2$ konumundan başlar ve $\Delta t = 0.002$ büyüklüğünde Euler-Maruyama adımlarıyla (:numref:`sec_mdl-euler-maruyama`) ilerler; $t=0.1$, $0.5$ ve $2$ anlarında bulut tam Gauss yoğunluğuna karşı çizilir.

<!--en:41271ca0-->
Üç zaman noktasının her birinde histogram tam eğrisinin üzerine oturur. :eqref:`eq_mdl-dyn-ou-marginal` uyarınca eğrilerin ortalaması $2e^{-t}$ ve standart sapması $\sqrt{1-e^{-2t}}$ değerindedir; bunlar buluta uydurulmamış, doğrudan formülden çizilmiştir. $t = 2$ anında ortalama hâlâ $2e^{-2}\approx0.27$, yani durağan $\mathcal{N}(0, 1)$ dağılımından yaklaşık çeyrek standart sapma uzaktadır: başlangıcı unutmak zaman alır. Bu tek bir çalıştırmadır ancak eşleştiği üç eğri hiçbir rastgelelik içermez. İkinci bir çalıştırma her bir yolda farklılık gösterir ve yine aynı eğrilerle eşleşir. Şimdi onları hareket ettiren denklemi bulma zamanıdır.

<!--en:44670dc0-->
## Fokker-Planck Denklemi

<!--en:04849f06-->
Bir yolun zamana göre türevi alınamaz, ancak $\mathbf X_t$ değişkeninin düzgün bir fonksiyonunun tüm yollar üzerindeki ortalamasının türevi alınabilir. Ortalamalar hakkındaki bir önermeyi yoğunluk hakkında bir önermeye dönüştürmek, türevleri fonksiyondan yoğunluğun üzerine taşımayı gerektirir ve bunun için $\mathbb R^d$ içindeki alanlar hakkında üç gerçeğe ihtiyaç vardır.

<!--en:f6675c26-->
### Diverjans, Laplasyen ve Kısmi İntegrasyon

<!--en:da7698ce-->
Üçü de :numref:`sec_mdl-multivariable_calculus` içindeki gradyandan inşa edilir ve her birinin ileride yeniden ihtiyaç duyacağımız fiziksel bir anlamı vardır. Bir akışkanın hızı olarak gözümüzde canlandırdığımız $\mathbf{u} : \mathbb{R}^d \to \mathbb{R}^d$ düzgün bir vektör alanı ve $\psi : \mathbb{R}^d \to \mathbb{R}$ düzgün bir skaler alan olsun.

<!--en:c20c886b-->
**Diverjans.** Birim zamanda küçük bir kutudan ne kadar akışkan ayrıldığını bilmek istiyoruz. $\mathbf u$ alanının **diverjansı** şu skaler alandır:

<!--en:ff5cd6fa-->
Bu büyüklük, akışkanın $\mathbf{x}$ etrafındaki sonsuz küçük bir kutudan ayrılma net hızının kutunun hacmine bölümüdür: bir kaynakta pozitif, bir kuyuda negatiftir. İki düzlem alanı bu aralığı gösterir. Genleşen $\mathbf u=(x_1,x_2)$ alanı için $\nabla\cdot\mathbf u=1+1=2$ olur; dolayısıyla nerede durursa dursun $A$ alanlı her kutu $2A$ hızıyla akışkan kaybeder. $\mathbf u=(-x_2,x_1)$ dönme alanı için $\nabla\cdot\mathbf u=0+0=0$ olur: akışkan dolaşır ve hiçbir kutu akışkan kazanmaz ya da kaybetmez. Sıfır diverjans bu nedenle sıfır alan anlamına gelmez. :numref:`fig_mdl-dyn-divergence-boxes` her iki ifadeyi de tek bir kutu üzerinde doğrular.

<!--en:8596b229-->
![Net dışa akış olarak diverjans; $(0.6,0.4)$ merkezli $0.5$ kenar uzunluklu kutu üzerinde. Her yeşil ok bir kenarın orta noktasında alanın normal bileşenidir; dışa akış için kenardan dışarı, içe akış için kenarın üzerine doğru çizilmiştir. (a) $\mathbf u=(x_1,x_2)$ için akışkan sol ve alt kenarlardan girer, sağ ve üst kenarlardan çıkar; dışa akış içe akışı alanın $2\times$ katı kadar aşar. (b) $\mathbf u=(-x_2,x_1)$ dönmesi için sağ ve alt kenarlardan içe akış diğer iki kenardan dışa akışa eşittir.](../img/mdl-dyn-divergence-boxes.svg)

<!--en:9ab22b6a-->
Çok sayıda küçük kutunun dışa akışını toplamak her iç yüzeyi birbirine götürür ve geriye dış sınırdan geçen akıyı bırakır. Bu **diverjans teoremidir**: dışa dönük birim normali $\mathbf{n}$ olan sınırlı bir $\Omega$ bölgesi için,

<!--en:dc9fdda4-->
Bir bölgenin içindeki toplam diverjans, sınırından dışarı çıkan net akışa eşittir. Tek boyutta bu, analizin temel teoremidir: $\int_a^b u'(x)\,dx = u(b) - u(a)$. Teoremi ispatsız kullanıyoruz; çok değişkenli analiz üzerine yazılmış her ders kitabında ispatı bulunur.

<!--en:9d08c5cb-->
**Laplasyen.** Bir fonksiyonun çevresiyle nasıl karşılaştırıldığının bir ölçüsünü istiyoruz. **Laplasyen**, gradyanın diverjansıdır (bir fonksiyonun önünde $\Delta$, $\Delta t$ içindeki gibi bir artış değil bu operatördür):

<!--en:5ef247a9-->
Bu operatör bir noktadaki $\psi$ değerini nokta etrafındaki $r$ yarıçaplı küçük bir küre üzerindeki ortalamasıyla karşılaştırır: söz konusu ortalama, Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging` içinde ispatlandığı üzere $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$ değerindedir. Tek boyutta $\psi(x)=x^2$ için "küre" $x\pm r$ nokta çiftidir, ortalama $\frac12\big((x-r)^2+(x+r)^2\big)=x^2+r^2$ olur ve $\frac{r^2}{2}\psi''=r^2$ olduğundan formül kalansız sağlanır ($x=1$, $r=0.3$ için ortalama $1.09$ olur). Dolayısıyla $\Delta \psi > 0$ olması, $\psi$ değerinin komşuluk ortalamasının altında yattığı anlamına gelir. Sıfır Laplasyen sabit fonksiyon anlamına gelmez: $\psi=x_1^2-x_2^2$ fonksiyonu $\Delta \psi=2-2=0$ değerine sahiptir ve her çember üzerindeki ortalamasına eşittir.

<!--en:d5f8ad32-->
**Kısmi integrasyon.** Bu, :numref:`subsec_mdl-integration-by-parts` içindeki tek boyutlu kuralın $d$ boyutlu biçimidir ve bir türevi bir çarpandan diğerinin üzerine taşıyan araçtır. $\psi$ ve $\mathbf{u}$ düzgünse ve $\psi\,\mathbf u$ sonsuzda yeterince hızlı sönümleniyorsa (bu bölümde $\psi$ sınırlı bir kümenin dışında sıfır olduğu ya da her iki çarpan da Gauss kuyruklarına sahip olduğu için), şu eşitlik geçerlidir:

<!--en:46d98936-->
Türev $\mathbf u$ alanından $\psi$ fonksiyonunun üzerine geçer ve işaret ters döner.

<!--en:0929cfd6-->
**İspat.** Çarpım kuralı $\nabla \cdot (\psi \mathbf{u}) = \nabla \psi \cdot \mathbf{u} + \psi\, \nabla \cdot \mathbf{u}$ özdeşliğini verir. Her iki tarafın $R$ yarıçaplı bir yuvar üzerinde integralini alın ve $R \to \infty$ limitine geçin. Diverjans teoremi gereği sol taraf, $\psi\mathbf{u}$ çarpımının $R$ yarıçaplı küreden geçen akısıdır ve bu da sönümlenme varsayımı altında sıfıra yakınsar. $\blacksquare$

<!--en:9df5453d-->
Önce $\mathbf{u} = \nabla p$ seçimiyle, ardından roller değiştirilerek iki kez uygulandığında tüm bir Laplasyeni integral işaretinin karşı tarafına taşır ve iki işaret değişimi birbirini götürür: $\int \psi\, \Delta p = -\int\nabla \psi\cdot\nabla p = \int p\, \Delta \psi$.

<!--en:a6416302-->
### Itô Lemmasından PDE'ye

<!--en:5d25c5a3-->
Şimdi $p_t$ için denklemi türetiyoruz. Baştan sona $\mathbf f$ alanının $\mathbf x$ cinsinden sürekli türevlenebilir ve $t$ cinsinden sürekli olduğunu, $g$ fonksiyonunun sürekli olduğunu, $p_t$ yoğunluğunun düzgün ve pozitif olduğunu ve $t$ türevlerinin integral işareti altında alınabildiğini varsayıyoruz.

<!--en:00f83b33-->
Temel fikir buluta ortalamalar aracılığıyla bakmaktır. $\phi$ küçük bir kutu üzerinde $1$ değerine ve biraz daha büyük bir kutunun dışında $0$ değerine eşit düzgün bir tepecik fonksiyonuysa $\mathbb{E}[\phi(\mathbf{X}_t)]$ kabaca kutunun olasılığıdır. Bu tür her ortalamanın zamanla nasıl değiştiğini bilmek yoğunluğun nasıl değiştiğini belirler. Bu nedenle sınırlı bir kümenin dışında sıfır olan herhangi bir düzgün $\phi : \mathbb{R}^d \to \mathbb{R}$ **test fonksiyonu** alalım.

<!--en:f991ded3-->
Itô lemması (:numref:`sec_mdl-ito-lemma`), SDE yolları için zincir kuralıdır. $d\mathbf X=\mathbf f\,dt+\mathbf G\,d\mathbf W$ için sıradan zincir kuralına ikinci mertebeden $\tfrac12\sum_{ij}(\mathbf G\mathbf G^\top)_{ij}\,\partial_i\partial_j\phi$ terimini ekler; çünkü $(dW)^2$ karesel Brown artışı ihmal edilebilir olmak yerine $dt$ büyüklüğündedir. $\mathbf{G} = g(t)\, \mathbf I$ olduğunda bu terim $\phi$ fonksiyonunun Laplasyeninin $\tfrac12 g^2$ katıdır:

<!--en:5a8063f0-->
Fonksiyon bir sürüklenme kısmı (zincir kuralı artı Laplasyen düzeltmesi) ve bir gürültü kısmı kadar değişir. Şimdi beklenti alın. Her Brown artışı o artışın başlangıcındaki integranddan bağımsız olduğundan $g\nabla\phi$ ifadesinin Itô integrali sıfır ortalamaya sahiptir (:numref:`sec_mdl-ito-integral`). Gürültü kısmı düşer:

<!--en:c8811a6f-->
$\phi$ ortalaması, Itô lemmasının verdiği hızın ortalamasıyla değişir. Her iki taraf da marjinal yoğunluğa göre integrallerdir. $\mathbb{E}[\,\cdot\,] = \int (\cdot)\, p_t(\mathbf{x})\, d\mathbf{x}$ yazıp $d/dt$ türevini integralin altına taşıdığımızda,

<!--en:890b0a15-->
Sağdaki türevler hâlâ $\phi$ üzerine etki eder; :eqref:`eq_mdl-dyn-integration-by-parts` bağıntısıyla bunları $p_t$ üzerine taşırız. $\phi$ sınırlı bir kümenin dışında sıfır olduğundan hiçbir sınır terimi ortaya çıkmaz ve $p_t$ için hiçbir sönümlenme koşulu gerekmez. Sürüklenme terimi $\psi=\phi$ ve $\mathbf u=\mathbf fp_t$ ile tek bir taşıma gerektirir; difüzyon terimi ise iki taşıma gerektirir ve işaretleri birbirini götürür:

<!--en:e9bb5405-->
Her ikisini yerine koymak $\phi$ ile çarpılmış tek bir integral verir:

<!--en:bcd9e346-->
Bu eşitlik her $\phi$ test fonksiyonu için geçerlidir. Köşeli parantez içindeki ifade süreklidir ve her tepecik fonksiyonuna karşı integrali sıfır olan sürekli bir fonksiyon sıfırdır (pozitif olduğu yere yerleştirilen bir tepecik pozitif bir integral verirdi). Dolayısıyla köşeli parantez içi noktasal olarak sıfır olur ve $p_t$, *Kolmogorov ileri denklemi* olarak da adlandırılan **Fokker-Planck denklemini** çözer:

<!--en:438eb6f8-->
İlk terim sürüklenmenin, ikincisi ise gürültünün katkısıdır. Matris değerli bir $\mathbf G\,d\mathbf W$ gürültüsü için ikinci terim, $\mathbf a=\mathbf G\mathbf G^\top$ olmak üzere $\tfrac12\sum_{ij}\partial_i\partial_j(a_{ij}p_t)$ biçimini alır; Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise` nelerin değiştiğini türetir. :citet:`Risken.1996`, fizikte kullanılan bu denklemin pek çok türevini bir araya getirir.

<!--en:b359bd42-->
Bu türetim yalnızca tek bir yönü verir: SDE'nin marjinali denklemi çözer. İleride bunun tersine, yani $p_0$ başlangıcından yola çıkan bir çözümün marjinalin *ta kendisi* olduğuna ihtiyacımız olacak ve bunun için denklemin yalnızca tek bir çözüme sahip olması gerekir. Kullandığımız her sürüklenmenin sağladığı ılımlı koşullar altında bu geçerlidir: $g>0$ olması ve sürüklenmenin $t$ bakımından düzgün biçimde $\mathbf x$ cinsinden Lipschitz olması, yani $\mathbf x$ yönündeki eğiminin tüm $t$ değerleri için tek bir sabitle sınırlanması. Verilmiş bir başlangıç dağılımına sahip olasılık yoğunlukları arasında çözüm bu durumda tektir (:citet:`Bogachev.Krylov.Rockner.ea.2015` kesin ifadeleri verir). Bu tekliği ispatsız kullanıyoruz ve kullandığımız yerlerde bunu belirtiyoruz.

<!--en:98c1c432-->
### Isı Denklemi ve İki Terim

<!--en:4ee8c4fe-->
Sürüklenmeyi kapatın. Fokker-Planck denklemi bu durumda **ısı denklemine** dönüşür:

<!--en:d1b88882-->
Yoğunluk, komşuluk ortalamasının altında yattığı her yerde yükselir. Herhangi bir genel ifadeye geçmeden önce bunu tek bir noktada doğrulayalım. $g=1$, $d=1$ ve $0$ noktasından başlatılan Brown hareketinin dağılımı olan $p_t=\mathcal N(0,t)$ seçelim. $p=e^{-x^2/(2t)}/\sqrt{2\pi t}$ ile doğrudan türev almak $\partial_tp=p\,\big(\tfrac{x^2}{2t^2}-\tfrac1{2t}\big)$ ve $\partial_{xx}p=p\,\big(\tfrac{x^2}{t^2}-\tfrac1t\big)$ sonuçlarını verir. $x=0$, $t=1$ noktasında: $p=0.399$, $\partial_tp=-0.1995$ ve $\tfrac12\partial_{xx}p=-0.1995$ bulunur. Tepe noktası tam olarak Laplasyenin öngördüğü hızda çöker.

<!--en:b30f59aa-->
Daha genel olarak bir $\mathcal N(\mathbf m,v_t\mathbf I)$ Gauss dağılımı, varyansı sabit $g$ için $v_t=v_0+g^2t$ biçiminde veya $g$ zamanla değiştiğinde $v_t=v_0+\int_0^tg(\tau)^2\,d\tau$ biçiminde büyüdüğünde ısı denklemini çözer. Bu, Brown hareketinin $\textrm{Var}(W_t)=t$ yasasıdır. Tek başına gürültü, difüzyon modellerinin büyüyen bir $g(t)$ ile kullandığı :numref:`sec_mdl-why-randomness` içindeki *varyansı patlatan* ailedir.

<!--en:2959e017-->
Şimdi :eqref:`eq_mdl-dyn-fokker-planck` ifadesinin iki terimini okuyalım. İlk terim olan $-\nabla \cdot (\mathbf{f} p)$, *adveksiyondur*: sürüklenmenin küçük bir kutudan içeri taşıdığından daha fazla kütleyi dışarı taşıdığı her yerde yoğunluğu azaltır. İkinci terim olan $\tfrac12 g^2 \Delta p$ ise *difüzyondur*: komşuluk ortalamasının altında yattığı yerde yoğunluğu yükseltir, üzerinde yattığı yerde ise düşürür. Yoğunluk düzeyinden görülen Itô $(dW)^2 = dt$ düzeltmesidir.

<!--en:8212a5d8-->
### OU Denkleminin Gauss Çözümleri

<!--en:d37b718d-->
OU süreci için yanıtı kapalı formda biliyoruz; bu da denklemi bütün bir çözüm ailesi üzerinde sınamamıza olanak tanır. Tek boyutta $f(x) = -\theta x$ ile :eqref:`eq_mdl-dyn-fokker-planck` şu biçimi alır:

<!--en:9f2dd602-->
Kısmi diferansiyel bir denklemin bilinmeyeni bütün bir fonksiyondur ve nadiren elle bulunur. Burada şanslıyız. Bir Gauss dağılımı için denklemin biri ortalama, diğeri varyans için olmak üzere iki adi diferansiyel denkleme çöktüğü ortaya çıkar.

<!--en:cf23432a-->
**Önerme (OU denkleminin Gauss çözümleri).** *$p(x, t) = \mathcal{N}(x; m(t), v(t))$, türevlenebilir $m(t)$ ortalamasına ve $v(t) > 0$ varyansına sahip bir Gauss yoğunluğu olsun. Bu durumda $p$ yoğunluğunun OU Fokker-Planck denklemini çözmesi için gerek ve yeter koşul şudur:*

<!--en:4ad842c0-->
**İspat.** Bir Gauss dağılımı için $\partial_x p = -\frac{x - m}{v}\, p$ olur. Doğrudan türev alma işlemi PDE'nin her iki tarafını da $p$ çarpı $(x - m)$ cinsinden ikinci dereceden bir polinoma dönüştürür:

<!--en:5e319ad4-->
öte yandan sürüklenme teriminde $x = (x - m) + m$ yazıldığında,

<!--en:4996f511-->
$1, (x - m), (x - m)^2$ fonksiyonları doğrusal bağımsız olduğundan iki taraf ancak katsayılar eşleştiğinde tüm $x$ değerleri için uyuşur: doğrusal terimden $\dot{m} = -\theta m$ ve karesel terimden $\dot{v} = g^2 - 2\theta v$ elde edilir (sabit terim ikincisini tekrarlar). $\blacksquare$

<!--en:95cbf5a7-->
Ortalama sönümlenir ve varyans $g^2/(2\theta)$ değerine doğru gevşer. İki ODE'yi $m(0)=m_0$, $v(0)=v_0$ başlangıcından çözmek şu sonucu verir:

<!--en:751a0016-->
Noktasal bir başlangıç, yani $v_0=0$ için bu ifade her $t>0$ anında :eqref:`eq_mdl-dyn-ou-marginal` çekirdeğidir; dolayısıyla :numref:`sec_mdl-ornstein-uhlenbeck` kapsamındaki geçiş yoğunluğu Fokker-Planck denklemini çözer.

<!--en:2db35c03-->
$\dot m = \dot v = 0$ sabit noktası $m = 0$, $v = g^2/(2\theta)$ değerleridir: durağan Gauss dağılımı PDE'nin $\partial_t p = 0$ kararlı durumudur (Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density` bunu Gauss biçimi varsaymaksızın türetir). $\theta = 0$ koymak ısı denkleminin $\dot v = g^2$ bağıntısını geri verir.

<!--en:28a8b1f4-->
Bu şansın hem bir nedeni hem de bir sınırı vardır. Sürüklenme doğrusaldır; bu nedenle bir Gauss dağılımı Gauss olarak kalır ve ilk iki momenti kapalı bir sistem oluşturur. Aynı alıştırmadaki $f(x)=x-x^3$ çift kuyulu sürüklenmesi için $\mathbb{E}[X^2]$ denklemi $\mathbb{E}[X^4]$ terimini, $\mathbb{E}[X^4]$ denklemi $\mathbb{E}[X^6]$ terimini içerir ve zincir hiçbir zaman kapanmaz.

<!--en:2dfe2d3a-->
### Doğrusallık ve Karışımlar

<!--en:c6f01e8a-->
Gerçek veri de Gauss değildir; bu yüzden kapalı formda izleyebileceğimiz daha zengin yapılı bir yoğunluğa ihtiyacımız vardır. Doğrusal sürüklenmeyle bir Gauss karışımı böyle bir yoğunluktur. Bölüm boyunca kullanacağımız "veri" yoğunluğu şudur:

<!--en:c2cc3da6-->
yani standart sapması $0.5$ olan birbirinden iyi ayrılmış iki mod. $p_0$ dağılımından yapılan bir çekiliş bir $\mathcal N(\mu_k,v_k)$ bileşenini ve ardından ondan bir noktayı seçer. :eqref:`eq_mdl-dyn-ou-marginal` çekirdeği gereği $X_t$, $\alpha_tX_0$ artı bağımsız bir $\mathcal N(0,\sigma_t^2)$ değişkenidir. Bileşen verildiğinde dolayısıyla ortalaması $\alpha_t\mu_k$ ve varyansı $\alpha_t^2v_k+\sigma_t^2$ olan iki bağımsız Gauss değişkeninin toplamıdır; bileşen üzerinden ortalama almak ise evrilmiş bileşenlerin karışımı olan marjinali verir. $\theta=1$, $g=\sqrt2$ ile bu, her anda kapalı formda $\mathcal N\big(\pm2e^{-t},\,1-0.75\,e^{-2t}\big)$ karışımıdır.

<!--en:ee4190d7-->
Aynı gerçek $p$ cinsinden doğrusal olan Fokker-Planck denkleminden de okunabilir. Çözümlerin bir $w_1p^{(1)}_t+w_2p^{(2)}_t$ karışımı dolayısıyla yine bir çözümdür ve :eqref:`eq_mdl-dyn-fokker-planck` sonrasında belirtilen teklik gereği karma başlangıç için marjinal dağılımdır. OU altında her Gauss bileşeni kendi başına :eqref:`eq_mdl-dyn-moment-odes` moment ODE'lerini izler.

<!--en:884adef6-->
Buradan sonraki her deney bu marjinali kullanır; bu yüzden onu birikimli dağılım fonksiyonu (CDF) ve bir örnekleyiciyle birlikte tek bir kez tanımlıyoruz. Parametreler açık argümanlardır, böylece alıştırmalar bunları değiştirebilir.

<!--en:37e79d75-->
Kapalı form kodda hazır olduğuna göre onu doğrudan PDE'nin içine koyabiliriz. Her iki taraf da zaman içinde merkezi farkla hesaplanan $\partial_t$ ve `np.gradient` ile hesaplanan $x$ türevleriyle $t=0.25$, $1$ ve $3$ anlarında bir ızgara üzerinde değerlendirilir. Sonlu farklar tam bir çözüm için bile bir artık bıraktığından hücre, ikincisi iki kat ince olan iki ızgara kullanır: ikinci mertebeden bu şablonların kesme hatası dörtte birine düşmelidir.

<!--en:edc9233c-->
Artık her zaman noktasında $\partial_tp$ değerinin üç ila beş mertebe altındadır ($t=0.25$ anında $0.44$ karşısında $4\times10^{-6}$; $t=3$ anında yoğunluk neredeyse hiç hareket etmez ve $3\times10^{-3}$ karşısında $10^{-6}$ durur) ve daha ince ızgara üç zaman noktasında da bu artığı dörde böler. Geriye kalan kesme hatasıdır. Argümanın bu hesaba ihtiyacı yoktu; hücre daha sonraki tüm deneylerin dayandığı koddaki olası bir hataya karşı güvence sağlar.

<!--en:132c8017-->
## Skor Fonksiyonu

<!--en:5e1bb060-->
Fokker-Planck denkleminin yumuşatma teriminin aslında kılık değiştirmiş bir taşıma olduğu ortaya çıkacak ve bu taşımanın hızı tek bir alandan, $\log p_t$ fonksiyonunun gradyanından inşa edilecektir. $\nabla p=p\,\nabla\log p$ özdeşliği onu Laplasyenin içine yerleştirir (:numref:`sec_mdl-continuity-equation`). Oradan sonraki her yapı bu alana ihtiyaç duyduğundan, ana örnek olarak karışımı kullanarak önce bu alana bakıyoruz.

<!--en:1479a3a8-->
### Tanım ve Geometri

<!--en:f3caede8-->
Soru, bir $\mathbf x$ noktasından hangi yönün daha olası noktalara en hızlı biçimde götürdüğüdür. Bir $p_t$ yoğunluğunun **skoru** bu soruyu yanıtlar:

<!--en:3709530f-->
Skor, veri uzayı üzerinde log-yoğunlukta yokuş yukarı işaret eden bir vektör alanıdır. Gradyan bir modelin parametrelerine göre değil, $\mathbf{x}$ girdisine göre alınır; :numref:`sec_mdl-fisher-divergence` bu veri skorunu tanıtmış ve onu maksimum olabilirliğin parametre skoruyla karşılaştırmıştı.

<!--en:ca846ffe-->
$\mathbf s_t$ vektörünün uzunluğu, $\log p_t$ fonksiyonunun artış hızı olan $\|\nabla p_t\|/p_t$ değeridir. Bu nedenle yoğunluğun büyük olduğu yerde değil, küçük ama değişken olduğu yerde, yani kuyruklarda ve modlar arasındaki vadilerde büyüktür. Skor, $p_t$ yoğunluğunun kritik noktalarında sıfır olur: türevinin birbirinden ayırt ettiği modlar, minimumlar ve eyer noktaları.

<!--en:25857132-->
Önce bir Gauss dağılımını ele alalım. $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf I)$ için log-yoğunluk $-\|\mathbf{x} - \boldsymbol{\mu}\|^2 / (2v) + \textrm{const}$ olduğundan,

<!--en:e101fcf5-->
Bu, :numref:`sec_mdl-fisher-divergence` içindeki doğrusal yaydır: ortalamaya doğru çeker ve daha küçük varyans için daha serttir. $\mu=0$, $v=0.25$ ve $x=1$ için değeri $-4$, yani birim varyanstaki çekişin dört katıdır. Genel bir kovaryans için yay $-\boldsymbol\Sigma^{-1}(\mathbf{x} - \boldsymbol{\mu})$ biçimindedir. :numref:`fig_mdl-dyn-score-field` iki boyutta iki modlu bir yoğunluğun skor alanını gösterir.

<!--en:106c121a-->
![Yoğunluk eşyükselti eğrileri üzerine çizilmiş iki bileşenli bir Gauss karışımının $\mathbf{s}(\mathbf{x})=\nabla\log p(\mathbf{x})$ skoru. Oklar yokuş yukarı işaret eder ve kritik noktalarda sıfırlanır; turuncu noktalar iki modu işaretler ve aralarındaki simetri noktası farklı eğriliğe sahip bir diğer sıfırdır. Oklar $\|\nabla p\|/p$ gerçek uzunluğuna sahiptir ve sınırsız büyüdüğü uzak kuyruklarda $4$ değerinde sınırlandırılmıştır; modların ve eyer noktasının yakınında ise kısadır.](../img/mdl-dyn-score-field.svg)

<!--en:7e1f7b00-->
### Bir Gauss Karışımının Skoru

<!--en:1b9bcac3-->
Veri yoğunluğumuz bir karışım olduğundan onun skoruna hesaplayıp okuyabileceğimiz bir biçimde ihtiyacımız vardır. $w_k$ ağırlıklarına ve $N_k(x)=\mathcal{N}(x; \mu_k, v_k)$ bileşenlerine sahip $p(x) = \sum_k w_k\, N_k(x)$ için doğrudan $\log p$ türevini alın:

<!--en:21d566ba-->
Karışımın skoru, bileşen yaylarının ağırlıklı bir ortalamasıdır. $r_k(x)$ ağırlığı, :numref:`sec_mdl-fisher-divergence` içinde olduğu gibi $k$ bileşeninin *sorumluluğudur*, yani $x$ konumundaki bir noktanın ondan gelmiş olma sonsal olasılığıdır. Eşit ağırlıklara, $\pm\mu$ ortalamalarına ve ortak bir $v_0$ varyansına sahip iki bileşen için sorumluluklar $x$ değişkeninin bir lojistik fonksiyonuna indirgenir ve skor şu kapalı forma sahip olur:

<!--en:d031ed00-->
Her modun yakınında $\tanh \to \pm 1$ olur ve skor $-(x \mp \mu)/v_0$ yerel yayına dönüşür. Bölüm karışımı için ($\mu=2$ ve $v_0=0.25$) bu ifade $s_0(x)=8\tanh(8x)-4x$ olur. $x = 0$ noktasında skor sıfırlanır; bu üçüncü kritik noktadır ve sıfırdan şu eğimle büyür:

<!--en:3abfdc56-->
Pozitif eğim, $x=0$ noktasının yoğunluğun bir minimumu ve $\dot x=s_0(x)$ yokuş yukarı akışının bir iticisi olduğu anlamına gelir. Karışım tam olarak $\mu^2>v_0$ olduğunda iki moda sahiptir; $\mu^2\le v_0$ için modlar tek bir modda birleşir (Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`).

<!--en:636765c7-->
Kodda, sonraki deneyler her anda $p_t$ skoruna ihtiyaç duyduğu için sorumluluklarda sayısal olarak kararlı bir softmax ile :eqref:`eq_mdl-dyn-mixture-score` genel formülünü kullanıyoruz. Hiperbolik tanjant formu, sıfırlar ve $60$ eğimi gerçekleştirimin doğrulama kontrolleri olarak hizmet eder.

<!--en:79b9e352-->
Kontroller geçer: iki formül makine duyarlılığına kadar uyuşur, sıfırlar ve eğim tam hesapladığımız yerdedir. Grafiğin eklediği bilgi skorun nerede büyük olduğudur: yoğunluğun neredeyse sıfır olduğu ama logaritmasının her iki moda doğru dik biçimde tırmandığı modlar arasındaki vadide ve kuyruklarda.

<!--en:c59094b0-->
## Süreklilik Denklemi ve Olasılık Akışı ODE'si

<!--en:b301868d-->
Fokker-Planck denklemi rastgele hareket eden parçacıkları betimler. Deterministik olarak hareket eden parçacıkları hangi yasa yönetir? Gürültü bir hız olarak yazıldığında bu iki yasanın birbiriyle çakıştığı ortaya çıkar.

<!--en:5434c366-->
### Olasılığın Korunumu

<!--en:d5af3bd9-->
Bir an için gürültüyü unutun. Her parçacığın bir hız alanını, yani $\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$ denklemini izlediğini varsayın. Bunların $q_t$ yoğunluğu hangi PDE'ye uyar? Olasılık ne yaratılır ne de yok edilir; dolayısıyla sabit bir $\Omega$ bölgesinin içindeki kütle yalnızca sınırından akarak değişebilir. Parçacıklar küçük bir sınır parçasını yoğunluk çarpı hız oranında geçer. Bu akı yoğunluğuna **olasılık akımı** adını veririz ve $\mathbf j=q\,\mathbf u$ ile gösteririz: her noktada, oraya yerleştirilmiş bir yüzeyden birim alan başına olasılığın geçiş hızını verir. Bölgenin kütle dengesi şöyledir:

<!--en:1d6af6d8-->
Burada :eqref:`eq_mdl-dyn-divergence-theorem` diverjans teoremi sınır akısını bir hacim integraline dönüştürdü. İçerideki kütle, net dışa akışın eksisi hızında değişir. $\Omega$ keyfi olduğundan integrandlar noktasal olarak eşittir ve bu da **süreklilik denklemini** verir:

<!--en:13d525ca-->
Bir noktadaki yoğunluk, akımın orada ıraksadığı hızda azalır. Tek boyutta denge $\partial_t \int_a^b q\,dx = j(a) - j(b)$ biçiminde okunur: $a$ noktasından içeri akan eksi $b$ noktasından dışarı akan. :numref:`fig_mdl-dyn-fokker-planck-flux` bunu çizer.

<!--en:fd321551-->
![Akı dengesi olarak süreklilik denklemi. Burada hız sabit bir $f$ sürüklenmesidir ve yoğunluk $p$ ile yazılmıştır: sabit $f$ hızının taşıdığı $p(x)$ yoğunluğu (mavi eğri) $j(x)=f\,p(x)$ olasılık akımını verir. Tepeciğin sağ yamacındaki $a$ ile $b$ arasındaki pencerede içerideki kütle (turuncu bölge), net içe akış olan $j(a)-j(b)$ hızında büyür: yoğunluk $a$ noktasında daha yüksek olduğundan $a$ noktasından giren akım $b$ noktasından çıkandan daha fazladır.](../img/mdl-dyn-fokker-planck-flux.svg)

<!--en:1c5e2f77-->
Denge aynı zamanda tanım kümesinin uçlarında ne olduğunu da söyler. Tüm $\mathbb R^d$ üzerinde akımın sonsuzda sönümlendiğini varsayıyoruz. Fokker-Planck denklemi için bu, $\mathbf fp_t$ ve $\nabla p_t$ terimlerinin sönümlenmesi anlamına gelir; OU sürüklenmesi doğrusal büyüse bile Gauss kuyrukları bunu güvence altına alır. :eqref:`eq_mdl-dyn-continuity` ifadesinin $\mathbb{R}^d$ üzerinden integralini almak bu durumda $\frac{d}{dt}\int q_t = 0$ verir: toplam olasılık korunur. Sınırlı bir bölgede *yansıtıcı* bir sınır $\mathbf j\cdot\mathbf n=0$ koşulunu dayatır, böylece kütle orada da korunur; *yutucu* bir sınır ise $q=0$ koşulunu dayatır ve kütle bölgeden ayrılabilir.

<!--en:77fd497c-->
İki küçük durum tek boyutta denklemi iş başında gösterir. Bir öteleme, yani $u=c$ için denklem $\partial_tq+c\,\partial_xq=0$ olur ve çözümü $q_t(x)=q_0(x-ct)$ biçimindedir: profil şekil değiştirmeden kayar. Bir büzülme, yani $u=-x$ için her parçacık $x(t)=x(0)e^{-t}$ biçiminde hareket eder, bulut $e^{-t}$ çarpanıyla küçülür ve her aralığın kütlesi korunduğundan her yörünge boyunca taşınan yoğunluk $e^{t}$ çarpanıyla yükselir.

<!--en:3112051c-->
Bu büzülme örneği, hareket eden bir parçacığın gördüğü yoğunluk için genel bir kurala işaret eder. Diverjansı çarpım kuralıyla açtığımızda,

<!--en:858624cb-->
süreklilik denklemi $\partial_tq+\mathbf u\cdot\nabla q=-q\,\nabla\cdot\mathbf u$ biçimini alır. Sol taraf, zincir kuralı gereği $\dot{\mathbf x}=\mathbf u$ denkleminin bir $\mathbf x(t)$ yörüngesi boyunca $q$ yoğunluğunun değişim hızıdır. İfadeyi $q$ değerine böldüğümüzde,

<!--en:328ec41f-->
Bir yörünge boyunca log-yoğunluk yerel genleşme hızında düşer. Büzülme örneğinde $\nabla\cdot u=-1$ olur ve log-yoğunluk yukarıda hesaplandığı gibi $1$ hızıyla yükselir. $\dot{\mathbf x}=\mathbf u$ yörüngelerine süreklilik denkleminin **karakteristikleri** denir. Bu kural, :numref:`sec_mdl-continuous-normalizing-flows` içinde yörüngeler boyunca ispatlanan anlık değişken değiştirme kuralıdır.

<!--en:e3734599-->
### Taşıma Olarak Difüzyon

<!--en:c3ae7de3-->
Fokker-Planck bağıntısı :eqref:`eq_mdl-dyn-fokker-planck` henüz bir süreklilik denklemi değildir: $-\nabla \cdot (\mathbf{f} p)$ taşıma teriminin yanında bir Laplasyen içerir. Zincir kuralı bu Laplasyeni bir taşıma terimine dönüştürür. Bu tek satırlık bir hesaptır ve bölümün en önemli sonuçlarını doğuran hesabıdır. $p > 0$ olan her yerde,

<!--en:24bf620d-->
bu ifade geriye doğru yazılmış $\log p$ türevidir ve dolayısıyla

<!--en:432932dd-->
Difüzyon terimi bir akımın, yani yoğunluk çarpı $+\tfrac12 g^2\nabla\log p$ ifadesinin diverjansıdır. Süreklilik denkleminin sol tarafına taşındığında eksi işaretiyle, $-\tfrac12 g^2\nabla\log p$ biçiminde bir hız olarak görünür.

<!--en:4bc28830-->
**Önerme (Fokker-Planck bir süreklilik denklemidir).** *$p_t > 0$ olan her yerde :eqref:`eq_mdl-dyn-fokker-planck` Fokker-Planck bağıntısı şu ifadeye eşdeğerdir:*

<!--en:f59a5933-->
**İspat.** :eqref:`eq_mdl-dyn-diffusion-as-transport` özdeşliğini :eqref:`eq_mdl-dyn-fokker-planck` içinde yerine koyun ve iki diverjansı birleştirin:

<!--en:4e081798-->
Yoğunluklar düzeyinde SDE, olasılığı sanki her parçacık $\mathbf u_t$ hızını, yani sürüklenme artı log-yoğunluk gradyanından aşağı doğru bir itişi izliyormuş gibi hareket ettirir. Karşılık gelen akım şöyledir:

<!--en:a3744fe6-->
Isı denklemi bu hızın neye benzediğini gösterir. Tek boyutta $\mathbf f=0$ ve $v_t=v_0+g^2t$ ile $p_t=\mathcal N(0,v_t)$ alın. Skor $-x/v_t$ olduğundan,

<!--en:8dcf4565-->
Hız merkezden dışarı doğru işaret eder, merkeze olan uzaklıkla orantılıdır ve yoğunluk genişledikçe zayıflar. $\dot x=g^2x/(2v_t)$ ODE'si değişkenlerine ayrılır: $\frac{d}{dt}\log x=\frac{g^2}{2v_t}=\frac12\frac{d}{dt}\log v_t$ olduğundan,

<!--en:d862a973-->
Her parçacık aynı çarpanla gerilir ve $\sqrt{v_t/v_0}$ oranında gerilen bir Gauss dağılımı tam olarak Brown hareketinin ürettiği varyans olan $v_t$ varyansına sahip olur. $v_0=g=1$ ve $t=3$ için her parçacık merkeze olan uzaklığını iki katına çıkarır. $x=1$ noktasından başlatılan bir Brown parçacığı ise $1$ artı $\sqrt3\approx1.73$ standart sapmalı bir çekilişin toplamına iner. İki süreç her anda histogram üzerinde uyuşur ancak tekil parçacıkları farklı biçimde hareket ettirir (:numref:`fig_mdl-dyn-diffusion-outward-flow`).

<!--en:b52985ed-->
![$p_0=\mathcal N(0,1)$ başlangıcından bir akış olarak çözülen $\partial_tp=\frac12\partial_{xx}p$ ısı denklemi. (a) $t=0$ ve $t=3$ anlarındaki yoğunluk ve eksen üzerinde oklarla çizilmiş $u_0(x)=x/2$ hızı: dışa doğru ve uzaklıkla orantılı. $x=1$ konumundaki parçacık $t=3$ anına kadar $x=2$ konumuna taşınır ve taşıdığı yoğunluk yarıya düşer. (b) $x=1$ noktasından başlayan üç Brown yolu ve bunların $1\pm\sqrt t$ bir standart sapmalık zarfına karşı, düzgün ve asla kesişmeyen $x(0)\sqrt{1+t}$ akış yörüngeleri.](../img/mdl-dyn-diffusion-outward-flow.svg)

<!--en:3f0d4629-->
Bu yapının bir sınırı vardır. $v_0\to0$ iken küçük zamanlardaki hız $g^2x/(2g^2t)=x/(2t)$ olur ve bu ifade $t\to0$ iken sınırsızdır. Deterministik bir akış, bir nokta kütlesini bir Gauss dağılımına ancak başlangıçta patlayan bir alan aracılığıyla yayabilir; çünkü Lipschitz bir akış bir noktayı tek bir noktaya eşler.

<!--en:03838ec2-->
Sonraki hücre bu örneği çalıştırır. $\mathcal N(0,1)$ dağılımından çekilen $20{,}000$ noktalık tek bir örneklemden $t=3$ anında bir Brown bulutu (bağımsız bir $\mathcal N(0,3)$ artışı ekleyerek) ve Heun yöntemiyle (:numref:`sec_mdl-euler-runge-kutta`) $\dot x=x/(2(1+t))$ denklemini entegre ederek bir akış bulutu oluşturur. İki standart sapmayı ve akış bulutunun ikiyle çarpılmış başlangıç örnekleminden ne kadar uzak olduğunu yazdırır.

<!--en:2bae5f92-->
Her iki bulut da $0.01$ mertebesindeki örnekleme hatasına kadar $2.00$ standart sapmaya sahiptir ve akış haritası $10^{-5}$ altındaki bir Heun hatasına kadar $x\mapsto2x$ dönüşümüne eşittir. Rastgele tekmeler ve deterministik bir germe aynı histogramı üretmiştir.

<!--en:d7a1b7fe-->
### Olasılık Akışı ODE'si

<!--en:4cdcd580-->
Isı denklemi tek bir örnekti. Yukarıdaki önerme aynı yapının bizim biçimimizdeki her SDE için çalıştığını söyler: $\mathbf u_t$ hızını izlemek bir ODE verir,

<!--en:ab8dde3c-->
buna **olasılık akışı ODE'si** denir :cite:`song2021score`. Sonraki önerme, üretici modellerin bu bölümden aldığı iki sonuçtan ilkidir.

<!--en:bcbf2838-->
**Önerme (deterministik ikiz).** *$p_t$, Fokker-Planck denklemini çözmesi için düzgün ve pozitif olduğu varsayılan $\mathbf{X}_0 \sim p_0$ başlangıçlı $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ denkleminin marjinal yoğunluğu olsun. $\mathbf u_t$ alanının $t$ cinsinden sürekli, $\mathbf x$ cinsinden sürekli türevlenebilir ve $t$ zamanına bağlı olmayan bir sabitle $\mathbf x$ cinsinden Lipschitz olduğunu varsayalım. $\mathbf{x}(t)$, $\mathbf{x}(0) \sim p_0$ ile :eqref:`eq_mdl-dyn-pf-ode` sistemini çözsün. Bu durumda her $t$ için $\mathbf{x}(t) \sim p_t$ olur: ODE ve SDE tüm zaman marjinallerini paylaşır.*

<!--en:fa7688b1-->
**İspat.** :numref:`sec_mdl-ode-existence-uniqueness` içindeki varlık ve teklik teoremi gereği, $t$ zamanından bağımsız bir sabitle Lipschitz olan bir alan ileri ve geri yönde her noktadan geçen tam bir yörüngeye sahiptir; dolayısıyla $t$ zamanı haritası $\mathbb R^d$ üzerinde bire bir örten bir dönüşümdür. $q_t$, ODE durumunun yoğunluğu olsun. Burada döngüsel bir akıl yürütme yoktur: $\mathbf{u}_t$ alanı $q$ üzerinden değil $p$ üzerinden kurulmuştur; dolayısıyla bilinen bir hızdır ve $q_t$, $\partial_t q + \nabla \cdot (q \mathbf{u}_t)=0$ süreklilik denklemini sağlar. Bir önceki önerme gereği $p_t$ de aynı denklemi çözer ve her ikisi de $q_0 = p_0$ noktasından başlar. :eqref:`eq_mdl-dyn-log-density-rule` log-yoğunluk kuralının türetimi yalnızca bu PDE'yi kullandığından, her karakteristik boyunca $\log q_t$ ve $\log p_t$ eşit başlar ve aynı $-\nabla\cdot\mathbf u_t$ hızında değişir. Karakteristikler her noktaya ulaştığından her yerde $q_t = p_t$ olur. $\blacksquare$

<!--en:52f109a3-->
Lipschitz varsayımı OU sürüklenmesi ve pozitif bileşen varyanslarına sahip bir Gauss ya da Gauss karışımının $[0,T]$ içindeki $t$ değerleri için eğimi sınırlı olan skoru için sağlanır.

<!--en:1dc37f5b-->
Marjinaller uyuşur; yollar ise uyuşmaz. Bir SDE yolu tırtıklıdır ve diğer yollarla kesişir. Bir ODE yörüngesi ise düzgündür ve teklik özelliği gereği iki yörünge aynı anda aynı noktada asla buluşmaz (:numref:`fig_mdl-dyn-diffusion-outward-flow` içindeki (b) paneli).

<!--en:02bb7aee-->
ODE aynı zamanda bir olabilirlik de verir. $q_t=p_t$ ile :eqref:`eq_mdl-dyn-log-density-rule` log-yoğunluk kuralını bir yörünge boyunca $0$ anından $T$ anına entegre etmek şu sonucu verir:

<!--en:ad9a3717-->
Bir veri noktasının log-yoğunluğu, $T$ anındaki görüntüsünün neredeyse Gauss olan ve kolayca hesaplanan log-yoğunluğu artı yol boyunca biriken genleşmedir. Tam skor yerine öğrenilmiş bir skor konduğunda bu ifade, çözücü hatasına kadar o alanın tanımladığı *modelin* log-yoğunluğudur :cite:`song2021score`. Bir difüzyon modelinin olabilirliğinin raporlandığı iki sayıdan biridir; diğeri ise varyasyonel bir sınırdır (:numref:`sec_diffusion-design-space`).

<!--en:5c5184eb-->
### SDE ve ODE Marjinallerinin Karşılaştırılması

<!--en:b1e8732b-->
Isı akışı tek bir Gauss dağılımının gerilmesiydi. Karışım üzerinde önermenin yapacağı daha çok iş vardır: yoğunluk iki moddan tek moda geçerek şekil değiştirir ve tırtıklı süreç ile düzgün sürecin her anda onun üzerinde hâlâ uyuşması gerekir. Tek bir $p_0$ örnekleminden $20{,}000$ parçacıklı iki bulut başlatıyoruz: biri Euler-Maruyama adımlarıyla SDE'yi, diğeri ise Heun adımları ve tam skorla olasılık akışı ODE'sini izler. Ölçüt olarak her bulutun tam $p_t$ CDF'sine olan tek örneklemli Kolmogorov-Smirnov uzaklığını, yani ampirik CDF ile tam CDF arasındaki en büyük farkı hesaplıyoruz. $n$ büyüklüğündeki tam bir örneklem için bu uzaklık $1.36/\sqrt n$ değerini zamanın yalnızca $5\%$ kadarında aşar. Çıktıya bakmadan önce hangi bulutun uzaklığının bir anlık görüntüden diğerine daha çok değiştiğini tahmin edin.

<!--en:ea80f902-->
Çoğu çalıştırmada her iki bulut da üç zaman noktasında da yaklaşık $0.003$ ile $0.01$ arasındaki uzaklıklarla $0.0096$ bandının içinde kalır. Bandın hemen üzerindeki bir değer alarm nedeni değildir: bant bir $5\%$ eşiğidir ve tam bir örneklem yirmi seferde bir onu aşar. $t=0.25$ anında marjinal hâlâ iki modludur ve her iki histogram da iki modunu yeniden üretir; $t=1$ anına gelindiğinde ise tek moda düşmüştür (birleşme zamanı $0.78$ değerindedir, Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`).

<!--en:a737b9c2-->
Şimdi tahmine gelelim. ODE'nin uzaklığı üç zaman noktasında da yazdırılan her basamağına kadar aynıdır. $p_0$ dağılımını $p_t$ dağılımına taşıyan kesin artan bir harita, örneklemin ampirik CDF'sini de beraberinde taşır; dolayısıyla ODE bulutu başlangıç örnekleminin uzaklığını korur ve yalnızca çözücü hatası ekler. SDE bulutunu ise gürültü her adımda yeniden örnekler ve uzaklığı dalgalanır.

<!--en:3a916e91-->
## Zaman Tersinmesi

<!--en:72df63eb-->
İleri SDE veriyi gürültüye dönüştürür. Üretim ise sürecin gürültüden veriye doğru geriye oynatılmasını gerektirir. Bu kulağa imkânsız gelebilir: ısı denklemi keyfi bir son yoğunluktan geriye doğru çözülemez; çünkü yumuşatma hiçbir şeyin geri getiremeyeceği ayrıntıları yok eder. Biz denklemi geriye doğru çözmüyoruz. $p_t$ ileri ailesi verilmiştir ve yalnızca onu ters sırayla ziyaret eden bir süreç istiyoruz (:numref:`fig_mdl-dyn-forward-reverse`); bu sürecin sürüklenmesi yok edilen ayrıntıyı taşıyan $\nabla\log p_t$ terimini içerecektir. Geriye doğru entegre edilen olasılık akışı ODE'si böyle bir süreçtir. SDE için yanıt o kadar açık değildir: geri süreç yine bir difüzyondur ve sürüklenmesi ODE'nin skor düzeltmesinin iki katını taşır.

<!--en:5d32bcbb-->
![$\theta=1$, $g=\sqrt2$ parametreli OU altında $p_0=\frac12\mathcal N(-2,0.25)+\frac12\mathcal N(2,0.25)$ bölüm karışımının her anda kesin olan ileri marjinalleri. Bu bölümün ters süreçleri aynı marjinalleri sağdan sola çalıştırır. $t\approx0.78$ civarındaki düz tepe iki modun birleştiği yerdir.](../img/mdl-dyn-forward-reverse.svg)

<!--en:422b0f12-->
### Sonsuz Küçük Bir Adımda Bayes Kuralı

<!--en:ce5f1f52-->
Küçük bir adımı tersine çevirmek için bir parçacığın nereden geldiğini sormak üzere Bayes kuralını kullanırız. Kısa bir $\tau$ aralığı boyunca ileri adım Euler-Maruyama Gauss geçişidir (:numref:`sec_mdl-euler-maruyama`):

<!--en:d5d184dc-->
Şimdi $\mathbf{x}_{t+\tau} = \mathbf{y}$ uç noktası üzerinde koşullama yapın. Bayes kuralı, olası başlangıç noktalarını $t$ anındaki marjinalle yeniden ağırlıklandırılmış ileri çekirdek olarak verir:

<!--en:c7687878-->
Bir başlangıç noktası hem $\mathbf y$ noktasına ulaşabilmişse hem de en başta olasıysa yüksek olasılıklıdır. Logaritma alın ve $\log p_t(\mathbf{x})$ fonksiyonunu uç nokta etrafında açın: $\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y}) \cdot \nabla \log p_t(\mathbf{y})$. $\mathbf x-\mathbf y$ adımı $\sqrt{\tau}$ büyüklüğünde olduğundan ihmal edilen karesel terim $\tau$ mertebesindedir ve sonsal dağılımı yalnızca daha yüksek mertebede değiştirir. Aynı mertebede $\mathbf f$ alanını $\mathbf x$ yerine $\mathbf y$ noktasında değerlendirebiliriz; çünkü $\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)$ farkı $\sqrt\tau$ büyüklüğündedir ve $\tau$ ile çarpılır. Bir Gauss üssüne eklenen doğrusal bir terim varyansı değiştirmeden ortalamayı varyans çarpı eğim kadar kaydırır (tam kareye tamamlayın). Üs $-\|\mathbf{x} - (\mathbf{y} - \mathbf{f}(\mathbf y,t)\,\tau)\|^2 / (2 g^2 \tau)$, varyans $g^2\tau$ ve eğim $\nabla \log p_t(\mathbf{y})$ olduğundan,

<!--en:708e3d72-->
Geriye doğru bir adım, sürüklenmesi skorun tam $g^2$ katıyla düzeltilmiş ileri sürüklenme olan aynı $g^2\tau$ varyanslı bir Gauss tekmesidir. $p_t$ marjinali, ters çevrilmiş adımı veri yoğunluğunun bulunduğu yere doğru büken bir önsel dağılım işlevi görür.

<!--en:b2871f17-->
### Ters Zamanlı SDE

<!--en:87065731-->
Tek adımlık hesap sezgisel bir yaklaşımdır: birinci mertebeye kadar açılım yapar ve yaklaşık bir çekirdekten başlar. :citet:`Anderson.1982` bunun tüm süreç için doğru yanıtı verdiğini ispatlamıştır. Teoremini ispatsız ifade ediyoruz: $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ difüzyonunun zaman tersinmesi şu **ters zamanlı SDE'dir**:

<!--en:c01c2576-->
ve $t = T$ anından $t = 0$ anına doğru entegre edilir. Burada $\bar{\mathbf{W}}$ zamanda geriye doğru çalışan bir Brown hareketidir; bir simülasyonda bu, her geri adımda taze bir Gauss artışı anlamına gelir. $\mathbf{X}_T \sim p_T$ koşulundan başlatıldığında süreç her ara zamanda $p_t$ marjinaline sahiptir ve $t=0$ anında veri yoğunluğunu teslim eder. Teorem ters çevrilmiş süreci bir bütün olarak tanımlar; aşağıda yalnızca örneklemenin ihtiyaç duyduğu kısım olan marjinaller hakkındaki önermeyi ispatlıyoruz.

<!--en:c3b9e5aa-->
Adımlar halinde okunduğunda bu bağıntı bir önceki alt başlığın hesabıdır. $t+\tau$ anından $t$ anına inmek $dt=-\tau$ ile bir adımdır; dolayısıyla parçacık $-[\mathbf f-g^2\nabla\log p_t]\,\tau$ artı $g^2\tau$ varyanslı bir tekme kadar yer değiştirir ve bu da :eqref:`eq_mdl-dyn-reverse-step` Gauss geçişidir. İleri akan bir saatle hesap yapmak daha kolaydır. $\bar t=T-t$ **ters saatinde** aynı süreç, $-\mathbf f+g^2\,\nabla\log p_t$ sürüklenmesine ve $g$ gürültüsüne sahip sıradan bir SDE'dir: sürüklenme zamanın yönüyle işaret değiştirir, gürültü ise yönü umursamaz.

<!--en:8bee5a33-->
En küçük durum elle kontrol edilebilir. Durağan durumdaki OU sürecini alın: tüm $t$ değerleri için $p_t=\mathcal N(0,1)$, $\theta=1$, $g=\sqrt2$ ve skor $-x$ olsun. Olasılık akışı hızı $-x-\tfrac12\cdot2\cdot(-x)=0$ olur: ODE parçacıkları hareket etmez ve bulut $\mathcal N(0,1)$ olarak kalır. Ters saatte ters SDE'nin sürüklenmesi $-f+g^2s_t=x-2x=-x$ ve gürültüsü $\sqrt2$ olur; bu da aynı OU sürecidir. Durağan OU kendi tersinmesidir.

<!--en:7a1b6361-->
$g^2$ yerine $\tfrac12g^2$ konsaydı ters sürüklenme $x-x=0$ olurdu ve bulut yerinde kalmak yerine Brown hareketi gibi yayılırdı. Dolayısıyla ters SDE tam $g^2$ çarpanına, yani ODE düzeltmesinin iki katına ihtiyaç duyar. Bir örnekleyiciler ailesi bu çarpanı açıklar.

<!--en:23970973-->
**Önerme (tek bir aile, sabit marjinaller).** *Deterministik ikiz önermesinin varsayımları altında ve $\mathbf x$ cinsinden Lipschitz bir $\mathbf f$ ile $p_t$, ileri SDE'nin marjinal yoğunluğu olsun. Herhangi bir $\lambda \ge 0$ için $\lambda g$ gürültü genliğine ve şu sürüklenmeye sahip ters zamanlı SDE,*

<!--en:184f6410-->
*$p_T$ dağılımından başlatıldığında $p_t$ marjinallerine sahiptir. $\lambda = 1$ seçimi Anderson ters SDE'si (:eqref:`eq_mdl-dyn-reverse-sde`), $\lambda = 0$ seçimi ise olasılık akışı ODE'sidir (:eqref:`eq_mdl-dyn-pf-ode`).*

<!--en:c90b185e-->
Bir örnekleyici ne kadar çok gürültü eklerse skor düzeltmesi de o kadar büyük olur.

<!--en:67a709fd-->
**İspat.** $\bar t = T - t$ ters saatinde çalışın ve geriye oynatılan yoğunluk evrimi $q_{\bar t} = p_{T-\bar t}$ olsun; öyle ki $\mathbf f$ ve $g$, $T-\bar t$ ileri zamanında değerlendirilmek üzere $\partial_{\bar t} q = -\partial_t p = \nabla \cdot (\mathbf{f} q) - \tfrac12 g^2 \Delta q$ yazılsın. Ters saatteki bir $d\mathbf{Y} = \mathbf{b}'\,d\bar t + \lambda g\, d\mathbf{W}$ süreci kendi $\partial_{\bar t} q = -\nabla \cdot (q\, \mathbf{b}') + \tfrac{\lambda^2}{2} g^2 \Delta q$ Fokker-Planck denklemine sahiptir. İkisinin uyuşması için şu eşitlik gerekir:

<!--en:b2df838d-->
burada *her iki* Laplasyen de :eqref:`eq_mdl-dyn-diffusion-as-transport` ile taşıma formuna dönüştürülmüştür. Denklem $\mathbf{b}' = -\mathbf{f} + \tfrac{1+\lambda^2}{2} g^2 \nabla \log q$ için sağlanır. Ters saatteki bir $\mathbf b'$ sürüklenmesi ileri zamanda $-\mathbf b'$ sürüklenmesidir ve bu da :eqref:`eq_mdl-dyn-reverse-family` bağıntısını verir. Geriye eşit evrim denklemlerinden ve $q_0 = p_T$ eşit başlangıcından eşit marjinallere geçmek kalır ki tekliğe ihtiyaç duyan adım da budur. $\lambda = 0$ için bu, deterministik ikizin karakteristikler boyunca yapılan argümanıdır. $\lambda > 0$ için ise :eqref:`eq_mdl-dyn-fokker-planck` sonrasında belirtilen ve ispatlamadığımız tekliktir; $\mathbf f$ ve $\mathbf u_t$ Lipschitz olduğunda $\mathbf b'$ de Lipschitz olduğundan bu teklik geçerlidir. $\blacksquare$

<!--en:e2b67213-->
İspat aynı zamanda iki çarpanını da açıklar. $\lambda g$ gürültülü bir ters süreç kendi yoğunluğunu yumuşatır; dolayısıyla sürüklenmesinin iki yumuşatmayı birden geri alması gerekir. Bir $\tfrac12 g^2 \nabla \log p_t$ ileri yumuşatmayı götürür; hiç gürültü eklemeyen olasılık akışı ODE'sinin tüm düzeltmesi budur. Ek bir $\tfrac{\lambda^2}2 g^2 \nabla \log p_t$ terimi ise ters sürecin kendi gürültüsünün yol açtığı yumuşatmayı telafi eder. Anderson'ın $\lambda = 1$ seçimi her iki yarımı da içerir. Yine de marjinaller sürüklenmeyi tek başına belirlemez: aynı marjinallere sahip başka herhangi bir sürüklenme $\mathbf b'$ alanından $\nabla\cdot(q\mathbf w)=0$ koşulunu sağlayan bir $\mathbf w$ alanı kadar ayrılır ve Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-divergence-free` bu tür alanlar inşa eder.

<!--en:83b394fb-->
Bu serbestlik ne işe yarar? Gürültü bir örnekleyicinin unutmasını sağlar. Tam olarak $p_T$ olmayan bir başlangıçtan ya da önceki bir adımdan kaynaklanan durum dağılımındaki bir hatayı ODE $t=0$ anına kadar taşır: haritası bire bir örten bir dönüşümdür ve hiçbir şeyi kaybetmez. Bir SDE'nin gürültüsü ise hatanın bir kısmını yıkayıp temizler (Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch` her iki ifadeyi de kesinleştirir). Buna karşılık skor terimi daha büyüktür ve uzun gürültülü bir adım kendi hatasını ekler. Difüzyon modeli örnekleyicileri $\lambda$ parametresini bunu gözeterek seçer (:numref:`sec_diffusion-samplers`). Seçim ne olursa olsun örnekleyici aynı $\nabla\log p_t$ alanına ihtiyaç duyar; dolayısıyla tek bir skor tahmini tüm aileye hizmet eder.

<!--en:18047dc2-->
:numref:`fig_mdl-dyn-lambda-family`, bölüm karışımı üzerinde üç $\lambda$ değerini gösterir. Deterministik yollar $\bar t\approx2.2$ yakınında, yani marjinalin iki modlu olmaktan çıktığı $0.78$ ileri zamanı civarında iki moda doğru ayrılır.

<!--en:41ac9ef8-->
![$\mathbf{f} - \tfrac{1+\lambda^2}{2} g^2 \nabla \log p_t$ sürüklenmesi ve $\lambda g$ gürültüsüyle bölüm karışımının tam skorunu kullanarak $t=T$ anındaki aynı dört başlangıç noktasından çizilen ters zamanlı yörüngeler. Olasılık akışı ODE'si ($\lambda = 0$) deterministiktir; $\lambda = 0.5$ ve Anderson ters SDE'si ($\lambda = 1$) gürültü ve daha büyük bir skor düzeltmesi ekler. $t=0$ anında her biri $20{,}000$ parçacıktan oluşan üç histogram (sağ panelde) $p_0$ veri yoğunluğuyla uyuşur.](../img/mdl-dyn-lambda-family.svg)

<!--en:c519badb-->
### Ters Zamanlı Örnekleme

<!--en:94cdf334-->
Eğitilmiş bir ağ yerine tam skoru kullanarak veri üretelim. Yalnızca bu deney için veriyi dengesiz yapıyoruz. Modlar yerlerini ve genişliklerini korur ancak kütlenin beşte dördü sola gider: $p_0=0.8\,\mathcal N(-2,0.25)+0.2\,\mathcal N(2,0.25)$. Simetrik gürültüden başlayan bir örnekleyicinin bu durumda modlar kadar oranları da doğru tutturması gerekir ve bu, başarısız olabileceği bir sınavdır.

<!--en:1574b215-->
$T = 3$ anında $p_T$ yerine geçen $\mathcal{N}(0, 1)$ dağılımından $20{,}000$ nokta çekiyor ve ters saatte Euler-Maruyama adımlarıyla Anderson ters SDE'sini $t = 0$ anına kadar entegre ediyoruz. Hücre önce $p_T$ dağılımının $\mathcal N(0,1)$ dağılımından ne kadar uzak olduğunu ölçer, ardından örneklemi veriyle karşılaştırır: orijinin solundaki kütle, modların ortalamaları ve genişlikleri ile aynı büyüklükteki tam bir örnekleminkinin yanında $p_0$ dağılımına olan KS uzaklığı.

<!--en:37c994ca-->
Örnekleyici veriyi kurtarır. Modları $\pm2$ değerlerinin yaklaşık $0.02$ yakınına oturur, genişlikleri $0.5$ değerine yakındır ve parçacıkların beşte dördü yüzde bir hata payı içinde solda sonlanır. Bakılması gereken asıl sayı bu sonuncusudur. Parçacıkların yarısı orijinin sağında başlamıştı ve örnekleyicide skor dışında hiçbir şey ağırlıklardan söz etmez. Skor ağırlıkları nerede saklar? $t=0$ yakınında değil. Orada :eqref:`eq_mdl-dyn-mixture-score` içindeki sorumluluklar yoğunluğun ihmal edilebilir olmadığı her yerde $0$ ya da $1$ değerindedir ve ağırlıklar ne olursa olsun skor $-(x\pm2)/0.25$ biçimindeki iki yaydan biridir. Bu, skorun uzak modların ağırlıklarına karşı :numref:`sec_mdl-fisher-divergence` kapsamında bulunan körlüğüdür. $t=3$ anında da değil. Orada iki bileşen neredeyse aynı Gauss dağılımıdır ve bir parçacık nerede durursa dursun soldakinin sorumluluğu kendi ağırlığı olan $0.8$ değerine yakındır. Ne var ki iki yay da neredeyse çakışır: $\mp m_t$ bileşen ortalamaları ve $v_t$ varyansı için aralarındaki fark $2m_t/v_t$ kadardır ve bu değer $t=0$ anındaki $16$ karşısında $t=3$ anında yalnızca $0.2$ olur. Neredeyse eşit iki yayın $0.8$ ve $0.2$ ağırlıklarıyla ortalamasını almak sola doğru küçük ve sabit bir itiş verir ve hiçbir parçacığın modunu belirlemez.

<!--en:f53b09bb-->
Ağırlıklar bu ikisinin arasında, modlar birbirinden ayrılırken devreye girer. İki bileşen $x^*_t=v_t\ln(0.8/0.2)/(2m_t)$ noktasında eşit sorumluluğa sahiptir. Bu noktanın solundaki bir parçacık daha büyük olasılıkla sol bileşenden gelmiştir ve ters süreç altında daha büyük olasılıkla orada sonlanacaktır. $t=3$ anında bu eşik çizgisi $x^*\approx7$ noktasında, yani her parçacığın çok sağında yatar. $t=1$ anında $0.85$ konumuna kadar içeri gelmiştir; dolayısıyla $x=+0.5$ noktasındaki bir parçacığın solda sonlanma olasılığı hâlâ sağda sonlanma olasılığından daha yüksektir. $t=0$ anında ise vadinin içindeki $0.09$ noktasında oturur ve o zamana kadar vadi çoktan boşalmıştır. Yüksek gürültüde ağırlıklar her yerdedir ve hiçbir şeye karar vermez; düşük gürültüde karar vereceklerdir ama orada hiçbir parçacık kalmamıştır.

<!--en:612bbd4c-->
Başlangıç tam olarak doğru değildi ve bunun neredeyse hiç önemi olmadı. Eşit olmayan ağırlıklarla $p_T$ veriyi tamamen unutmamıştır: ortalaması $-1.2\,e^{-3}\approx-0.06$ düzeyindedir ve ilk satır $0.40$ tepe değerine karşılık $\mathcal N(0,1)$ ile arasında $0.0145$ değerine varan bir fark gösterir. Ters SDE'nin gürültüsü bu uyumsuzluğun büyük kısmını yıkayıp temizler: sol mod kütlesinin yaklaşık $0.002$ kadarına, yani yazdırılan oranın $0.003$ binom gürültüsünden bile daha azına mal olur. Hiçbir şeyi unutmayan olasılık akışı ODE'si ise bunun birkaç katını kaybederdi (Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`).

<!--en:39077580-->
Örnekleyici tam değildir ve KS satırı buna dair bir ipucundan fazlasını vermez. Her iki uzaklık da $0.0096$ bandı mertebesindedir. Örnekleyicininki genellikle daha büyük olandır ve tam bir örneklemin yirmi çalıştırmada bir bandın üzerine çıktığı yerde yaklaşık altı çalıştırmada bir bandın üzerine çıkar. Bu büyüklükteki tek bir çalıştırma böyle bir örnekleyiciyi tam örnekleyiciden ayırt edemez. Başlangıcın yanı sıra ikinci bir hata kaynağı da ayrıklaştırmadır. Euler-Maruyama zayıf birinci mertebedendir (:numref:`sec_mdl-euler-maruyama`); dolayısıyla çıktısı adımla orantılı bir yanlılık taşır. Yanlılık genişliklerin içinde oturur, ancak tek bir çalıştırma onu orada ölçemez: $M$ örneklemden tahmin edilen bir genişliğin Monte Carlo hatası genişliğin $\sqrt{2M}$ değerine bölümüdür; bu da $16{,}000$ örneklemli sol mod için yaklaşık $0.003$ ve $4{,}000$ örneklemli sağ mod için $0.006$ olur.

<!--en:e4f1abe9-->
Yanlılık örnekleme yapmadan yalıtılabilir. Yalnızca sağ mod olan $\mathcal N(2,0.25)$ Gauss verisi için marjinal, skoru $-(x-m_t)/v_t$ olan bir $\mathcal N(m_t,v_t)$ Gauss dağılımıdır; dolayısıyla her ters adım $x$ cinsinden afindir ve örnekleyici durumunun $m$ ortalaması ile $V$ varyansı tam bir yinelemeyi izler. Ters sürüklenmenin eğimi $\kappa_t=\theta-g^2/v_t$ olmak üzere bu yineleme $m\leftarrow m+\Delta t\,(\kappa_tm+g^2m_t/v_t)$ ve $V\leftarrow(1+\kappa_t\Delta t)^2V+g^2\Delta t$ biçimindedir. Tam $p_T$ dağılımından başlatıldığında yinelemenin ayrıklaştırma dışında hiçbir hatası yoktur. Hücre bunu $300$ ila $2{,}400$ adımlık düzgün ızgaralar üzerinde hesaplar ve ardından $1{,}500$ adımı iki biçimde harcar: düzgün olarak ve $1{,}000$ tanesi $t\le0.5$ bölgesinde olacak biçimde.

<!--en:b707ca9a-->
İlk dört ızgarada $0.5$ üzerindeki genişlik fazlalığı $0.0096$, $0.0047$, $0.0024$ ve $0.0012$ olur: birinci mertebeden bir yanlılığın yapması gerektiği gibi adım yarıya indiğinde yarıya iner. Örnekleme çalıştırmasının ızgarası olan $600$ adımda bu değer $0.005$ düzeyindedir. Yazdırılan genişliklerde beklenmesi gereken fazlalık yaklaşık budur ve Monte Carlo hatalarıyla aynı büyüklüktedir: tek bir örnekleme çalıştırması onu ayırt edemez, yineleme ise ayırt eder.

<!--en:77f9f8fc-->
Son iki satır adımların nereye gitmesi gerektiğini sorar. $1{,}500$ adımı düzgün harcamak $600$ adımlık yanlılığın onda altısını giderir. Yine toplamda $1{,}500$ adım olacak şekilde adımları yalnızca $t\le0.5$ üzerinde on kat inceltmek ise neredeyse onda dokuzunu giderir. On katlık bir inceltme inceltilen kısımdan gelen yanlılığı ona böldüğünden, $0.0047$ değerinden $0.0006$ değerine düşüş çıktı yanlılığının neredeyse tamamının ters çalıştırmanın son altıda biri olan $t\le0.5$ üzerindeki adımlardan geldiğini söyler.

<!--en:b0e28ba9-->
İki etken bir araya gelir. Ters sürüklenme orada en diktir; $t=T$ yakınındaki $-1$ karşısında $t=0$ anında $\theta-g^2/v_0=1-8=-7$ eğimine sahiptir, dolayısıyla her adım daha fazla hata yapar. Üstelik ters çalıştırmanın erken safhasında yapılan bir hatayı sonraki her adım yinelemenin $(1+\kappa_t\Delta t)^2<1$ çarpanı aracılığıyla daraltırken son adımlarda yapılan bir hata çıktıya olduğu gibi ulaşır. Daha dar veriler için $\theta-g^2/v_0$ eğimi sınırsız büyür ve adım bu durumda :numref:`sec_mdl-stiffness-implicit` içindeki kararlılık sınırıyla karşılaşır; burada o sınırdan uzağız. Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-step-placement` her iki etkiyi de ölçer ve en iyi yerleşimi arar.

<!--en:069819aa-->
Tüm bunlar kağıda dökebildiğimiz bir skora dayanıyordu. Veri iki bileşenli bir karışımdı ve geriye kalan tek hatalar Euler-Maruyama yanlılığı ile $p_T$ ve $\mathcal N(0,1)$ arasındaki küçük farktı. Gerçek veri böyle bir formül sunmaz ve Fokker-Planck denkleminden $p_t$ yoğunluğunu hesaplamak söz konusu bile değildir: eksen başına $100$ hücreli bir ızgaranın $100^d$ bilinmeyeni vardır ve $d$ pikselleri sayar. Skorun öğrenilmesi gerekir (:numref:`sec_mdl-score-matching-diffusion-flow`). Görüntüler için elimizde $p_0$ örneklerinden başka hiçbir şey yoktur.

<!--en:30ac03ff-->
## Özet

<!--en:a280bae1-->
Bir $d\mathbf X=\mathbf f\,dt+g\,d\mathbf W$ SDE'sinin yoğunluğu $\partial_tp=-\nabla\cdot(\mathbf fp)+\tfrac12g^2\Delta p$ Fokker-Planck denklemine uyar: sürüklenme yoğunluğu taşır, gürültü ise onu yumuşatır. $\nabla p=p\nabla\log p$ olduğundan yumuşatmanın kendisi de $-\tfrac12g^2\nabla\log p$ hızlı bir taşımadır; dolayısıyla aynı yoğunluğu bir adi diferansiyel denklem, yani $\dot{\mathbf x}=\mathbf f-\tfrac12g^2\nabla\log p_t$ olasılık akışı ODE'si hareket ettirir. Bu ODE her anda SDE'nin marjinallerine, asla kesişmeyen düzgün yörüngelere ve bir olabilirliğe sahiptir. $\lambda g$ gürültüsüne ve $\mathbf f-\tfrac{1+\lambda^2}2g^2\nabla\log p_t$ sürüklenmesine sahip bir süreçler ailesi aynı yoğunlukları ters sırayla ziyaret edebilir. Skor düzeltmesinin bir yarısı ileri yumuşatmayı geri alır, geri kalanı ise örnekleyicinin kendi gürültüsünü telafi eder; Anderson ters SDE'sinin ($\lambda=1$) ODE düzeltmesinin ($\lambda=0$) iki katını taşımasının nedeni budur. Fokker-Planck denklemi için teklik verildiğinde bunu marjinaller için ispatladık; tüm süreç için Anderson teoremine ise atıf yaptık. Tam skorla sürülen ters SDE, simetrik gürültüyü hem modları hem de oranlarıyla $0.8$ ve $0.2$ ağırlıklı bir karışıma dönüştürdü; oranlara modlar ayrılırken ara gürültü düzeyinde karar verilir. Tüm bu örnekleyicilerdeki tek bilinmeyen $\nabla\log p_t$ skorudur.

<!--en:2294243a-->
## Alıştırmalar

<!--en:4f5c5338-->
1. **Ortalama alma olarak Laplasyen.** Düzgün bir $\psi$ fonksiyonunun $\mathbf{x}$ merkezli $r$ yarıçaplı küre üzerinde ortalamasını almak, :numref:`sec_mdl-dyn-vector-calculus` içinde belirtildiği gibi $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$ sonucunu verir.
    1. $\mathbf{e}$, $\mathbb{R}^d$ uzayının birim küresi üzerinde düzgün dağılmış olsun. Simetri yardımıyla $\mathbb{E}[e_i] = 0$, $\mathbb{E}[e_i e_j] = \delta_{ij}/d$ ve $\mathbb{E}[e_i e_j e_k] = 0$ olduğunu gösterin. Ortalama alma formülünü ispatlamak için $\psi(\mathbf{x} + r\mathbf{e})$ fonksiyonunun Taylor açılımında bu momentleri kullanın. Neden hiçbir $r^3$ terimi ortaya çıkmaz?
    1. Tek boyutta küre $x \pm \delta$ nokta çiftidir. $\partial_t p = D\,\partial_{xx} p$ ısı denkleminin, $\partial_{xx} p$ yerine $(p_{i+1} - 2p_i + p_{i-1})/\delta^2$ merkezi farkı konmuş tek bir ileri Euler adımının her yeni $p_i$ değerini $p_{i-1}$, $p_i$ ve $p_{i+1}$ değerlerinin ağırlıkları toplamı bir olan ağırlıklı bir birleşimine eşitlediğini gösterin. Üç ağırlığın da negatif olmadığı en büyük $\Delta t$ adımını bulun. Bu durumda yineleme neden hiçbir zaman yeni bir maksimum yaratamaz?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`

<!--en:f1cd7307-->
1. **Zayıf formdan momentler.** :eqref:`eq_mdl-dyn-expectation-evolution` evrim yasası sınırlı bir kümenin dışında sıfır olan test fonksiyonları için türetilmişti. Bu bölümdeki yoğunlukların Gauss kuyruklarının haklı çıkardığı biçimde bunun polinom $\phi$ fonksiyonları için de geçerli olduğunu varsayın.
    1. Tek boyutlu OU süreci için $\phi(x) = x$ ve $\phi(x) = x^2$ koyun ve $X_t$ değişkeninin $m(t)$ ortalaması ile $v(t)$ varyansı için ODE'ler türetin. Bunların Gauss olsun ya da olmasın her $p_0$ başlangıç dağılımı için :eqref:`eq_mdl-dyn-moment-odes` moment ODE'leri olduğunu gösterin. $t$ anında iki modlu karışımın ortalamasını ve varyansını hesaplayarak bunu `mixture_params` üzerinde kontrol edin.
    1. Sabit bir $\mathbf A$ matrisiyle $\mathbb{R}^d$ içindeki $d\mathbf{X} = \mathbf A\mathbf{X}\,dt + g\,d\mathbf{W}$ doğrusal SDE'si için $\phi(\mathbf{x}) = x_i$ ve $\phi(\mathbf{x}) = x_i x_j$ seçerek ortalama ve kovaryansın $\dot{\mathbf{m}} = \mathbf A\mathbf{m}$ ve $\dot{\boldsymbol\Sigma} = \mathbf A\boldsymbol\Sigma + \boldsymbol\Sigma\mathbf A^\top + g^2 \mathbf I$ denklemlerini sağladığını gösterin. Durağan bir kovaryans hangi matris denklemini çözmelidir?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`

<!--en:aeb683b2-->
1. **Sıfır akımdan durağan yoğunluk.**
    1. OU Fokker-Planck denkleminde $\partial_t p = 0$ koyarak $0 = \theta\,\partial_x(x p) + \tfrac12 g^2 \partial_{xx} p$ yazın. $x$ üzerinden bir kez integral alın ve sonsuzdaki sönümlenmeden yararlanarak :eqref:`eq_mdl-dyn-probability-current` olasılık akımının eksisi olan integrasyon sabitinin sıfır olduğunu gösterin. Ortaya çıkan birinci mertebeden ODE'yi çözün ve Gauss biçimi varsaymaksızın $p_\infty = \mathcal{N}(0, g^2/(2\theta))$ olduğunu gösterin.
    1. Aynı argümanı sabit $g$ ile genel bir $f(x)$ sürüklenmesi için tekrarlayın ve $p_\infty$ yoğunluğunu $f = -U'$ koşulunu sağlayan bir $U$ potansiyeli cinsinden ifade edin. Tersine, bir $p \propto e^{-E(x)}$ yoğunluğu verildiğinde $p$ yoğunluğunu durağan kılan sürüklenmeyi bulun ve onu $p$ skoru aracılığıyla yazın.
    1. Sonucu $g = \sqrt{2}$ ile $f(x) = x - x^3$ çift kuyulu sürüklenmesine uygulayın ve $p_\infty$ modlarını bulun. $\theta > 0$ ile kararsız $f(x) = \theta x$ sürüklenmesi için ne ters gider?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-stationary-density`

<!--en:7e2ec036-->
1. **Mod birleşmesi.** :eqref:`eq_mdl-dyn-tanh-score` skoruna sahip simetrik iki bileşenli karışımı ele alın.
    1. :eqref:`eq_mdl-dyn-mixture-score` sorumluluk formülünden :eqref:`eq_mdl-dyn-tanh-score` ifadesini türetin.
    1. Skorun $\mu^2 > v_0$ olduğunda üç sıfıra, $\mu^2 \le v_0$ olduğunda ise yalnızca $x = 0$ sıfırına sahip olduğunu gösterin. Her sıfırı yoğunluğun bir yerel maksimumu ya da yerel minimumu olarak sınıflandırın. (İpucu: $0$ noktasındaki eğim $(\mu^2-v_0)/v_0^2$ değerindedir.)
    1. OU süreci altında karışım, $\pm\mu e^{-\theta t}$ bileşen ortalamaları ve `mixture_params` fonksiyonunun hesapladığı bileşen varyansıyla simetrik kalır. Bölümün $\mu = 2$, $v_0 = 0.25$, $\theta = 1$ ve $g = \sqrt{2}$ parametreleri için $p_t$ yoğunluğunun iki modlu olmaktan çıktığı $t^*$ zamanını bulun.
    1. $t^*$ anındaki değişim gürültüden başlayan ters zamanlı bir örnekleyici için ne anlama gelir? (:citet:`Biroli.Bonnaire.deBortoli.ea.2024` bu simetri kırılmasının yüksek boyutlu karşılığını inceler ve buna türleşme adını verir.)
   :exlabel:`ex_mdl-fokker-planck-probability-flow-mode-merging`

<!--en:710a6b8a-->
1. [code] **Duruma bağlı gürültü.** ● Matris gürültülü bir $d\mathbf X=\mathbf f\,dt+\mathbf G(\mathbf X,t)\,d\mathbf W$ SDE'si için $\mathbf a=\mathbf G\mathbf G^\top$ yazın. Itô düzeltmesi bu durumda $\tfrac12\sum_{ij}a_{ij}\,\partial_i\partial_j\phi$ olur ve $\int p\,a_{ij}\,\partial_i\partial_j\phi=\int\phi\,\partial_i\partial_j(a_{ij}p)$ biçiminde iki kısmi integrasyon, şu akımla $\partial_tp=-\nabla\cdot\mathbf j$ bağıntısını verir:

   $$
   j_i=f_i\,p-\tfrac12\sum_k\partial_k(a_{ik}\,p)
   $$

   ve ifadeyi $p$ yoğunluğuna bölmek olasılık akışı hızını verir:

   $$
   \mathbf u=\mathbf f-\tfrac12\,\mathbf a\,\nabla\log p-\tfrac12\,\nabla\cdot\mathbf a,
   \qquad(\nabla\cdot\mathbf a)_i=\sum_k\partial_ka_{ik}.
   $$

   Sabit bir matris skor teriminde yalnızca $g^2$ yerine $\mathbf a$ koyar; duruma bağlı bir $\mathbf a$ ise son terimi ekler. Şimdi periyodik sınırlı $[0, 1)$ çemberi üzerinde sürüklenmesiz ve düzgün pozitif $g$ fonksiyonlu $dX = g(X)\,dW$ denklemini ele alın.
    1. Yukarıdaki matris akımını ve genel hızı bu SDE'ye özelleştirin. Durağan bir yoğunluğun sabit akıma sahip olduğunu, periyodikliğin bu sabiti sıfır olmaya zorladığını gösterin ve $p_\infty$ yoğunluğunu bulun.
    1. :eqref:`eq_mdl-dyn-fokker-planck` içindeki sabit $g^2$ terimini $g(x)^2$ ile değiştirmek $\partial_t p = \tfrac12 g(x)^2\,\partial_{xx} p$ PDE'sini verir. Bu PDE hangi durağan yoğunluğu öngörür?
    1. Tekdüze dağılımdan başlatılan $50{,}000$ parçacığı $g(x) = 1 + \tfrac12 \sin(2\pi x)$ ve $\Delta t = 10^{-3}$ ile $t = 2$ anına kadar konumları mod $1$ altında sararak Euler-Maruyama yöntemiyle simüle edin. Histogramı her iki öngörüyle karşılaştırın. Parçacıklar nerede birikir ve neden?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise`

<!--en:1d1bfa73-->
1. [code] **Izgara üzerinde Fokker-Planck.** ● $[-6, 6]$ aralığını merkezleri $x_i$ olan $\delta = 12/N$ genişlikli $N$ hücreye bölün ve $p_i(t)$, $i$ hücresindeki yoğunluğa yaklaşsın. OU denkleminin korunumlu bir ayrıklaştırması her $x_{i+1/2}$ iç yüzeyine şu akımı atar:

   $$j_{i+1/2} = f(x_{i+1/2})\,\frac{p_i + p_{i+1}}{2} - \frac{g^2}{2}\,\frac{p_{i+1} - p_i}{\delta},$$

   iki dış yüzeyden geçen akımı sıfıra eşitler ve $\dot{p}_i = -(j_{i+1/2} - j_{i-1/2})/\delta$ sistemini evrimleştirir. Bu, doğrusal bir $\dot{\mathbf{p}} = \mathbf F\mathbf{p}$ sistemidir.
    1. :eqref:`eq_mdl-dyn-divergence-theorem` diverjans teoreminin ayrık karşılığı olarak her $\mathbf{p}$ için $\sum_i p_i\,\delta$ toplamının korunduğunu gösterin ve sıfır dış akımların :numref:`sec_mdl-continuity-equation` içindeki hangi sınır koşulunu dayattığını belirtin.
    1. $\theta = 1$, $g = \sqrt{2}$ ve $\delta = 0.05$ için $\mathbf F$ matrisini oluşturun. Hücre merkezleri üzerinde iki modlu `p_t(x, 0.0)` karışımından başlayın ve $\Delta t = 10^{-3}$ adımla ileri Euler ile ve $\Delta t = 10^{-2}$ adımla geri Euler ile (adım başına bir `np.linalg.solve`) $t = 0.5$ anına kadar entegre edin. Her iki sonucu `p_t(x, 0.5)` ile karşılaştırın.
    1. İleri Euler adımını $10^{-3}$ değerinden artırın ve yuvarlama hatasıyla tohumlanan kararsız bir modun büyümesine yetecek kadar uzun bir $t = 5$ çalıştırmasında kararlı kalan en büyük adımı bulun. Bu adımı :numref:`sec_mdl-stiffness-implicit` içindeki $\Delta t < 2/\nu$ sınırı aracılığıyla $\mathbf F$ matrisinin en negatif $-\nu$ özdeğeriyle ilişkilendirin. $\delta$ yarıya indirildiğinde sınır nasıl değişir? Bunu Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`b koşuluyla karşılaştırın.
    1. $d$ boyutta eksen başına $100$ hücreli bir ızgaranın $100^d$ bilinmeyeni vardır. Bu sayıyı $d = 2$ için ve $28 \times 28$ boyutlu bir görüntünün piksel sayısı olan $d = 784$ için hesaplayın. Bu sonuç difüzyon modellerinin Fokker-Planck denklemini nasıl kullandığına dair ne ima eder?

   *:citet:`Sarkka.Solin.2019`, Alıştırma 5.3 kaynağından uyarlanmıştır.*
   :exlabel:`ex_mdl-fokker-planck-probability-flow-grid`

<!--en:f4321fd8-->
1. **Diverjanssız hız alanları.** ● $\mathbf R$, sabit bir antisimetrik $d \times d$ matris olsun.
    1. Her düzgün pozitif $p$ yoğunluğu için $\nabla \cdot (p\,\mathbf R\nabla \log p) = 0$ olduğunu gösterin. Buradan her $\beta \in \mathbb{R}$ için, :eqref:`eq_mdl-dyn-pf-velocity` içindeki $\mathbf{u}_t$ ile kurulan $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) + \beta \mathbf R \nabla \log p_t(\mathbf{x})$ ODE'sinin olasılık akışı ODE'siyle aynı marjinallere sahip olduğu sonucuna varın.
    1. Durağan durumda iki boyutlu OU sürecini, yani tüm $t$ değerleri için $p_t = \mathcal{N}(\mathbf{0}, \frac{g^2}{2\theta} \mathbf I)$ dağılımını ve $\mathbf R = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ matrisini alın. Olasılık akışı hızının sıfır olduğunu gösterin ve değiştirilmiş ODE'nin yörüngelerini betimleyin.
    1. Şimdi dönmeyi doğrudan SDE'nin içine koyun: $\mathbb{R}^2$ içinde $d\mathbf{X} = (-\theta \mathbf I + \beta \mathbf R)\mathbf{X}\,dt + g\,d\mathbf{W}$. Her $\beta$ için $\frac{g^2}{2\theta} \mathbf I$ matrisinin durağan bir kovaryans olduğunu, dolayısıyla SDE'nin (b) şıkkındakiyle aynı durağan yoğunluğa sahip olduğunu göstermek için Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`b içindeki kovaryans denklemini kullanın. Bu SDE'nin :eqref:`eq_mdl-dyn-probability-current` akımı olan durağan akımını hesaplayın. Durağan bir akımı sıfır olmaya zorlayan Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density`a argümanı iki boyutta neden başarısız olur?
    1. $\mathbf{f} = -\nabla U$ olduğunu, dolayısıyla $\mathbf{u}_t$ alanının bir gradyan alanı olduğunu varsayın. :eqref:`eq_mdl-dyn-continuity` süreklilik bağıntısı $p_t$ yoğunluğunun çözdüğü tüm $\mathbf{w}$ hız alanları arasında $\mathbf{u}_t$ alanının en küçük $\mathbb{E}_{p_t}\|\mathbf{w}\|^2$ kinetik enerjisine sahip olduğunu gösterin. Benamou-Brenier formülasyonu :cite:`Benamou.Brenier.2000` aynı enerjiyi $p_t$ yolu üzerinden de minimize eder.
   :exlabel:`ex_mdl-fokker-planck-probability-flow-divergence-free`

<!--en:00cec83e-->
1. **Tam Gauss ters adımı.** ● $p_t = \mathcal{N}(m_t, v_t)$ bir Gauss OU marjinali olsun. Bir $\tau$ adımı boyunca tam ileri geçiş, :eqref:`eq_mdl-dyn-ou-marginal` çekirdeği gereği $\alpha_\tau = e^{-\theta\tau}$ ve $\sigma_\tau^2 = \frac{g^2}{2\theta}(1 - e^{-2\theta\tau})$ olmak üzere $X_{t+\tau} \mid X_t = x \sim \mathcal{N}(\alpha_\tau x, \sigma_\tau^2)$ biçimindedir.
    1. Gauss koşullamasını kullanarak şunu gösterin:

       $$X_t \mid X_{t+\tau} = y \;\sim\; \mathcal{N}\!\left(\frac{\sigma_\tau^2\, m_t + \alpha_\tau v_t\, y}{v_{t+\tau}},\; \frac{\sigma_\tau^2\, v_t}{v_{t+\tau}}\right).$$

       Burada $v_{t+\tau} = \alpha_\tau^2 v_t + \sigma_\tau^2$, $t + \tau$ anındaki marjinal varyanstır.
    1. Ortalama ve varyansı $\tau$ cinsinden birinci mertebeye kadar açın ve skorun önündeki tam $g^2$ çarpanı dahil olmak üzere :eqref:`eq_mdl-dyn-reverse-step` ters adımını geri elde edin.
   :exlabel:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`

<!--en:6e3a5872-->
1. [code] **Adımları yerleştirme.** ● `em_reverse_width` fonksiyonu herhangi bir zaman ızgarası için $\mathcal N(2, 0.25)$ verisi üzerinde ters Euler-Maruyama yönteminin tam çıktı genişliğini döndürür. Metin $1{,}500$ adımlık iki ızgarayı karşılaştırmıştı.
    1. $600$ adımlık düzgün ızgaradan başlayın ve $c \in \{0.1, 0.25, 0.5, 1, 2\}$ için adımları yalnızca $t \le c$ üzerinde on kat inceltin. Adım sayısını ve genişlik fazlalığını kaydedin. On katlık bir inceltme inceltilen kısımdan gelen yanlılığı ona böler. Bunu kullanarak $600$ adımlık yanlılığın $t \le c$ üzerindeki adımlardan gelen payını hesaplayın. $t \le 0.1$ üzerinde fazladan kaç adım metindeki $900$ fazladan düzgün adımın işini görür? Metin bu adımların baskın çıkması için iki neden sıralar. Her birini düzgün ızgara üzerinde ölçün: $t \in \{0.1, 0.5, 3\}$ noktalarından ayrılan tekil adım için, tam $v_t$ değerinden başladığında $V$ içinde işlediği hatayı ve sonraki adımların $t = 0$ öncesinde bu hatayı çarptığı katsayıyı hesaplayın.
    1. $N = 1{,}500$ adımlık bir bütçeyle $\rho \in \{1, 1.5, 2, 3, 4, 6\}$ için $t_i = T\,(i/N)^\rho$ ızgaralarını deneyin. Hangi $\rho$ en küçük fazlalığı verir? Büyük bir $\rho$ neden yeniden daha kötü sonuç verir?
    1. $\rho = 2$ karesel ızgarası üzerindeki yanlılık hâlâ $1/N$ cinsinden birinci mertebeden midir? $N = 750$, $1{,}500$ ve $3{,}000$ ile kontrol edin. Izgara neyi değiştirmiştir: mertebeyi mi yoksa sabiti mi?
    1. (b) şıkkını $t = 0$ anındaki ters sürüklenme eğiminin $1 - 2/0.01 = -199$ olduğu daha dar $v_0 = 0.01$ verisi için tekrarlayın ve her fazlalığı $0.1$ hedef genişliğiyle karşılaştırın. En iyi $\rho$ nasıl yer değiştirir? Bu durum bazı yönlerde varyansı küçük olan veriler için neye işaret eder? (:numref:`sec_diffusion-samplers`, görüntü örnekleyicilerinin adımlarını gürültü düzeyinde bir kuvvet yasası ızgarasıyla düşük gürültüye doğru sıklaştırır.)
   :exlabel:`ex_mdl-fokker-planck-probability-flow-step-placement`

<!--en:fffb6fde-->
1. [extended] **Önsel uyumsuzluğu, ODE ve SDE karşılaştırması.** ●● Örnekleyiciler tam $p_T$ yerine $q_T = \mathcal{N}(0, 1)$ referansından başlar. Bu proje, ters SDE ile ters olasılık akışı ODE'sinin bu uyumsuzluğu $t = 0$ anına nasıl taşıdığını karşılaştırır. Küçük $T$ değerleri için $p_T$ dağılımının $q_T$ dağılımından gözle görülür biçimde ayrılmasını sağlayan :numref:`sec_mdl-time-reversal` içindeki ters örnekleyicinin eşit olmayan $w=(0.8, 0.2)$ ağırlıklarını kullanın: `p_t`, `score_t`, `mixture_cdf` ve `sample_p0` fonksiyonlarına `**uneven` argümanını ve `pf_velocity` fonksiyonuna `score=lambda x, t: score_t(x, t, **uneven)` argümanını geçirin.
    1. Metindeki gibi Anderson ters SDE'sini ve Heun adımlarıyla ters zamanlı olasılık akışı ODE'sini her ikisi de $q_T$ başlangıcından olmak üzere $\Delta t = 0.005$ adımıyla $T \in \{0.25, 0.5, 1, 2, 3\}$ için çalıştırın. Hedefi $0.8$ olan $x < 0$ örneklerinin oranını kaydedin. $T = 3$ düzeyindeki SDE metindeki çalıştırmadır.
    1. Anderson teoremi tüm süreç için geçerlidir: $X_T = y$ noktasından başlatıldığında ters SDE, $X_0 \sim p(x_0 \mid x_T = y)$ üretir. Bunu kullanarak SDE'nin sol mod kütlesini $p_T$ dağılımının bir sorumluluğunun (:eqref:`eq_mdl-dyn-mixture-score`) $y \sim q_T$ üzerindeki beklentisi olarak tahmin edin. ODE için $x_T$ noktasından $x_0$ noktasına haritasının artan olduğu ve $p_T$ dağılımını $p_0$ dağılımına taşıdığı gerçeğini kullanın ve standart normal CDF ile $p_T$ ve $p_0$ CDF'lerinden sol mod kütlesini tahmin edin. Her iki tahmini sayısal integrasyonla hesaplayın ve ölçümlerle karşılaştırın.
    1. $q_0$ bir örnekleyici çıktısının dağılımı olsun. ODE çıktısının $D_{\textrm{KL}}(q_0 \| p_0) = D_{\textrm{KL}}(q_T \| p_T)$ eşitliğini, SDE çıktısının ise $D_{\textrm{KL}}(q_0 \| p_0) \le D_{\textrm{KL}}(q_T \| p_T)$ eşitsizliğini sağladığını ispatlamak için :numref:`sec_mdl-tv-pinsker` içindeki veri işleme eşitsizliğini kullanın.
    1. Her $T$ için $D_{\textrm{KL}}(q_T \| p_T)$ değerini ve SDE'nin $D_{\textrm{KL}}(q_0 \| p_0)$ değerini sayısal integrasyonla hesaplayın. $p(x_0 \mid x_T = y)$ sonsal dağılımı, bileşenleri Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`a sonucundan çıkan iki bileşenli bir Gauss karışımıdır; dolayısıyla $q_0$, $y$ üzerinden tek boyutlu bir integraldir. $T = 1$ anında SDE uyumsuzluğu hangi çarpanla küçültür?
    1. (a) şıkkındaki ölçümü $T = 1$ anında $\lambda \in \{0, 0.5, 1, 2\}$ ile :eqref:`eq_mdl-dyn-reverse-family` ailesinin örnekleyicileri için tekrarlayın. İleri ufuk $T$ kısa olmak zorunda olduğunda hangi örnekleyiciyi kullanırdınız? Sabit bir adım büyüklüğünde $\lambda$ değerinin ne kadar büyük olabileceğini ne sınırlar?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`

<!--en:2c61b585-->
[Tartışmalar](https://d2l.discourse.group/t/36839)

<!--en:1a871a8c-->
Fokker-Planck Denklemi, Ters SDE'ler ve Olasılık Akışı<br>**marjinal yoğunluk PDE'si · skor fonksiyonu · taşıma olarak difüzyon · olasılık akışı ODE'si · Anderson zaman tersinmesi**

<!--en:f650b20c-->
::: {.slide title="100 000 Rastgele Yol Bire Bir Aynı Histogramı Çizer"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:bbe0f240-->
$dX = -X\,dt + \sqrt{2}\,dW$ Ornstein-Uhlenbeck SDE'si altında her bir parçacık yolu öngörülemezdir. Buna karşın $x_0 = 2$ konumundan $100{,}000$ parçacık başlatmak her çalıştırmada bire bir aynı $\mathcal{N}(2e^{-t}, 1 - e^{-2t})$ çan eğrisi histogramını üretir:

<!--en:6d088baf-->
**Rastgele yollardan deterministik yoğunluklara:** Bir SDE bulutunun $p_t(\mathbf{x})$ marjinal yoğunluğunu hangi kısmi diferansiyel denklem hareket ettirir ve bu yoğunluk evrimini gürültüden veriye geriye doğru nasıl çalıştırabiliriz?

<!--en:574bcf43-->
::: {.slide title="Vektör Analizi: Diverjans, Laplasyen ve Kısmi İntegrasyon"}

<!--en:b6b1294c-->
[Matematiksel Ön Bilgiler]{.kicker}

<!--en:b9624fe0-->
Parçacık ortalamaları için Itô lemmasını $p_t(\mathbf{x})$ için bir PDE'ye dönüştürmek üç çok değişkenli operatöre dayanır:

<!--en:66198edd-->
- **Diverjans ($\nabla \cdot \mathbf{u} = \sum_{i=1}^d \partial_i u_i$):** Birim hacim başına net dışa akış ($\nabla\cdot(x_1, x_2) = 2$; saf dönme $\nabla\cdot(-x_2, x_1) = 0$). **Diverjans teoremi** gereği $\int_\Omega \nabla\cdot\mathbf{u}\,d\mathbf{x} = \oint_{\partial\Omega} \mathbf{u}\cdot\mathbf{n}\,dS$ olur.

<!--en:b59cbca8-->
- **Laplasyen ($\Delta \psi = \nabla \cdot \nabla \psi = \sum_{i=1}^d \partial_i^2 \psi$):** $\psi(\mathbf{x})$ değerinin yerel küre ortalamasının ne kadar altında kaldığını ölçer ($\bar{\psi}_r(\mathbf{x}) - \psi(\mathbf{x}) \approx \frac{r^2}{2d}\Delta\psi(\mathbf{x})$).

<!--en:56eb066a-->
- **Kısmi integrasyon:** Sonsuzda sönümlenen alanlar için $\nabla\cdot$ operatörünü taşımak işareti bir kez, $\Delta$ operatörünü taşımak ise iki kez ters çevirir:
  $$\int \psi\,(\nabla\cdot\mathbf{u})\,d\mathbf{x} = -\int \nabla\psi \cdot \mathbf{u}\,d\mathbf{x}, \quad \int \psi\,\Delta p\,d\mathbf{x} = \int p\,\Delta\psi\,d\mathbf{x}$$

<!--en:cf59c634-->
::: {.slide title="Fokker-Planck Türetimi, I: Beklenen Tepecik Evrimi"}

<!--en:fbb3dd92-->
[Zayıf Form Türetimi]{.kicker}

<!--en:42d389d2-->
Tırtıklı bir $\mathbf{X}_t$ SDE yolunun zamana göre türevi yoktur, ancak tıkız destekli herhangi bir düzgün $\phi: \mathbb{R}^d \to \mathbb{R}$ test fonksiyonunun ("tepecik") $\mathbb{E}[\phi(\mathbf{X}_t)]$ beklentisi zamana göre türevlenebilirdir:

<!--en:c541b8d2-->
1. **Çok değişkenli Itô lemmasını uygulayın:** $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$ boyunca $(dW)^2 = dt$ düzeltmesi $\frac{1}{2}g(t)^2\Delta\phi$ terimini ekler:
   $$d\phi(\mathbf{X}_t) = \left(\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right)dt + g(t)\,\nabla\phi(\mathbf{X}_t) \cdot d\mathbf{W}_t$$

<!--en:e5d90590-->
2. **Tüm yollar üzerinden beklenti alın:** Itô integralinin ortalaması sıfır olduğundan ($\mathbb{E}[\int g\nabla\phi \cdot d\mathbf{W}] = 0$) stokastik terim tamamen düşer:
   $$\frac{d}{dt}\mathbb{E}\!\left[\phi(\mathbf{X}_t)\right] = \mathbb{E}\!\left[\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right]$$

<!--en:0e60aa0e-->
::: {.slide title="Fokker-Planck Türetimi, II: Kısmi İntegrasyon"}

<!--en:4fd84fb0-->
[Yoğunluk PDE'si]{.kicker}

<!--en:ab315503-->
Türevleri kısmi integrasyonla $\phi(\mathbf{x})$ test tepeciğinden $p_t(\mathbf{x})$ yoğunluğunun üzerine taşımak **Fokker-Planck PDE'sini** verir:

<!--en:6e5180dc-->
- **Rekabet eden iki operatör:** Birinci mertebeden **adveksiyon** $-\nabla\cdot(\mathbf{f}p_t)$ kütleyi $\mathbf{f}$ sürüklenmesi boyunca taşırken, ikinci mertebeden **difüzyon** $\tfrac12 g^2\Delta p_t$ tepeleri vadilere doğru yumuşatır.

<!--en:6d56de9e-->
::: {.slide title="Adveksiyon, Difüzyon ve Isı Denklemi"}

<!--en:9a713599-->
[Fiziksel Yorum]{.kicker}

<!--en:66024b42-->
$\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ denkleminin sağ tarafındaki her bir operatör olasılık bulutunu tamamlayıcı bir biçimde yeniden şekillendirir:

<!--en:118e9e58-->
- **Adveksiyon ($-\nabla\cdot(\mathbf{f}p_t)$):** Birinci mertebeden deterministik sürüklenme taşımasıdır. $\mathbf{f}$ vektör alanının küçük bir kutunun içine dışarı çıkardığından daha fazla olasılık kütlesi taşıdığı her yerde yoğunluğu artırır.

<!--en:fa237b86-->
- **Difüzyon ($\frac{1}{2}g(t)^2\Delta p_t$):** Yoğunluk düzeyinden görülen Itô $(dW)^2 = dt$ düzeltmesi olan ikinci mertebeden Laplasyen yumuşatmasıdır. Tepeleri alçaltır ($\Delta p_t < 0$) ve vadileri doldurur ($\Delta p_t > 0$).

<!--en:bee3c388-->
- **Isı denklemi ($\mathbf{f} = \mathbf{0}$):** Sürüklenmeyi kapatmak geriye $\partial_t p_t = \frac{1}{2}g(t)^2\Delta p_t$ denklemini bırakır. Herhangi bir izotropik $\mathcal{N}(\mathbf{m}, v_t\mathbf{I})$ Gauss dağılımı doğrusal büyüyen $v_t = v_0 + \int_0^t g(\tau)^2\,d\tau$ varyansıyla bunu çözer ($x=0, t=1, g=1$ için hem $\partial_t p$ hem de $\frac{1}{2}\partial_{xx}p$, $-\frac{1}{2\sqrt{2\pi}} \approx -0.1995$ değerine eşittir).

<!--en:74e1d709-->
::: {.slide title="Ornstein-Uhlenbeck İçin Gauss Moment ODE'leri"}

<!--en:22211144-->
[Tam Moment Kapanışı]{.kicker}

<!--en:e4dbf22a-->
$p(x, t) = \mathcal{N}(x; m(t), v(t))$ Gauss çözüm önerisini $\partial_t p = \theta\partial_x(xp) + \tfrac12 g^2\partial_{xx}p$ biçimindeki 1B OU Fokker-Planck PDE'sinde yerine koymak PDE'yi iki skaler ODE'ye indirger:

<!--en:07c60fda-->
- **Durağan denge ($\dot{m} = \dot{v} = 0$):** $m_\infty = 0$ ve $v_\infty = \frac{g^2}{2\theta}$ değerlerinde içe doğru sürüklenme sıkıştırması dışa doğru Laplasyen difüzyonunu her yerde dengeler.

<!--en:bbeed52a-->
::: {.slide title="Fokker-Planck Doğrusallığı ve Karışım Marjinalleri"}

<!--en:2ce89724-->
[İki Modlu Kıyaslama]{.kicker}

<!--en:354e9947-->
Fokker-Planck PDE'si $p_t$ cinsinden doğrusal olduğundan, Gauss çözümlerinin herhangi bir $p_0(x) = \sum_k w_k \mathcal{N}(x; \mu_k, v_{0,k})$ dışbükey karışımı her bileşene moment ODE'leri bağımsız olarak uygulanarak evrilir:

<!--en:2aae11fc-->
Uzamsal ızgarayı $4{,}001$ noktadan $8{,}001$ noktaya iki katına çıkarmak, merkezi fark PDE artığını her $t$ anında $4.0\times$ oranında böler ve ikinci mertebe şablonun sıfıra yakınsadığını doğrular.

<!--en:7eb37a64-->
::: {.slide title="Skor Fonksiyonu: Log-Yoğunlukta Yokuş Yukarı İşaret Etme"}

<!--en:80f5b137-->
[Skor Alanı]{.kicker}

<!--en:fb066839-->
Bir $p_t(\mathbf{x})$ olasılık yoğunluğunun **skoru**, log-yoğunluğunun $\mathbf{x}$ durumuna göre gradyanıdır:

<!--en:33ece05f-->
- **Gauss skoru doğrusal bir yaydır:** $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf{I})$ için,
  $$\nabla_{\mathbf{x}}\log p(\mathbf{x}) = -\frac{\mathbf{x} - \boldsymbol{\mu}}{v}$$
  olup parçacıkları $1/v$ sertliğiyle $\boldsymbol{\mu}$ ortalamasına doğru çeker.

<!--en:7a48d211-->
- **Kritik noktalar ve kuyruklar:** $p_t$ dağılımının modlarında, yerel minimumlarında ve eyer noktalarında $\mathbf{s}_t(\mathbf{x}) = \mathbf{0}$ olurken, $\log p_t$ fonksiyonunun dik değiştiği düşük yoğunluklu vadilerde ve uzak kuyruklarda $\|\mathbf{s}_t(\mathbf{x})\|$ en büyüktür.

<!--en:1a6a452e-->
::: {.slide title="Bir Gauss Karışımının Kapalı Form Skoru"}

<!--en:8449628a-->
[Sorumluluk Ağırlıklı Yaylar]{.kicker}

<!--en:93d47b2a-->
$N_k(x) = \mathcal{N}(x; \mu_k, v_k)$ Gauss bileşenlerine sahip bir $p(x) = \sum_k w_k N_k(x)$ karışımı için $\log p(x)$ türevini almak, skoru tekil bileşen yaylarının sonsal ağırlıklı ortalaması olarak ifade eder:

<!--en:30f4e3e3-->
- **Simetrik iki modlu formül ($w_1 = w_2 = \frac{1}{2}$, $\mu_k = \pm\mu$, $v_k = v_0$):** Sorumluluklar lojistik sigmoide sadeleşir ve hiperbolik tanjant skorunu verir:
  $$s_0(x) = \frac{\mu\tanh(\mu x / v_0) - x}{v_0} = 8\tanh(8x) - 4x \qquad (\mu = 2, v_0 = 0.25)$$

<!--en:ab63569d-->
- **İki modluluk ölçütü:** $x = 0$ orijini $s_0'(0) = \frac{\mu^2 - v_0}{v_0^2} = 60 > 0$ eğimine sahiptir ($\mu^2 > v_0$ olduğu sürece $\approx \pm 2$ civarındaki iki modu ayıran bir yoğunluk minimumu; $\mu_t^2 \le v_t$ olduğunda ise modlar tek bir modda birleşir).

<!--en:9bb70960-->
::: {.slide title="Karışım Skorunu ve Vadi Geometrisini Doğrulama"}

<!--en:1b718c47-->
[Sayısal Doğrulama]{.kicker}

<!--en:fa3b70a1-->
Genel softmax sorumluluklu `score_t(x, 0)` skorunu analitik `tanh` formülüyle karşılaştırmak makine duyarlılığında uyumu doğrular ve merkez vadi boyunca oluşan dik geri çağırıcı kuvveti vurgular:

<!--en:5a12088d-->
::: {.slide title="Olasılığın Korunumu ve Süreklilik Denklemi"}

<!--en:2697c2dd-->
[Deterministik Taşıma]{.kicker}

<!--en:c8b69982-->
Parçacıklar bir $\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$ ODE hız alanı boyunca deterministik olarak hareket ettiğinde olasılık kütlesi korunur. Bir yüzeyi birim alan ve birim zamanda geçen akı, $\mathbf{j}(\mathbf{x}, t) = q_t(\mathbf{x})\mathbf{u}(\mathbf{x}, t)$ **olasılık akımıdır**:

<!--en:a1d92721-->
- **İntegral kütle dengesi:** Diverjans teoremi gereği herhangi bir $\Omega$ bölgesinin içindeki olasılığın değişim hızı, net sınır dışa akışının eksisine eşittir:
  $$\frac{d}{dt}\int_\Omega q_t\,d\mathbf{x} = -\oint_{\partial\Omega} \mathbf{j}\cdot\mathbf{n}\,dS = -\int_\Omega \nabla\cdot(q_t\mathbf{u})\,d\mathbf{x}$$

<!--en:cb5f3398-->
- **Süreklilik denklemi:** Noktasal korunum şu koşulu gerektirir:
  $$\partial_t q_t + \nabla \cdot (q_t\,\mathbf{u}) = 0$$

<!--en:f70beae0-->
- **Karakteristikler boyunca log-yoğunluk:** $\nabla\cdot(q_t\mathbf{u}) = \mathbf{u}\cdot\nabla q_t + q_t\nabla\cdot\mathbf{u}$ açılımı $\frac{d}{dt}\log q_t(\mathbf{x}(t)) = -\nabla\cdot\mathbf{u}(\mathbf{x}(t), t)$ Liouville iz kuralını geri verir.

<!--en:0b4439a1-->
::: {.slide title="Temel Özdeşlik: Difüzyonu Taşıma Olarak Yeniden Yazma"}

<!--en:299904ec-->
[SDE'ler ile ODE'ler Arasında Köprü Kurma]{.kicker}

<!--en:d0798315-->
$\nabla p_t = p_t\nabla\log p_t$ bağıntısını kullanmak, ikinci mertebeden $\tfrac12 g^2\Delta p_t$ Laplasyenini birinci mertebeden bir taşıma diverjansına dönüştürür:

<!--en:5fbb5b45-->
- **Olasılık akışı hızı $\mathbf{u}_t$:** Marjinal yoğunluk düzeyinde rastgele Brown tekmeleri, olasılığı yokuş aşağı iten $-\tfrac12 g^2\nabla\log p_t$ deterministik hızıyla bire bir aynı biçimde davranır.

<!--en:90d206d8-->
::: {.slide title="Çözümlü Örnek: Isı Denklemini Bir Akış Olarak Çözme"}

<!--en:a8607d2b-->
[Dışa Doğru Olasılık Akışı]{.kicker}

<!--en:07448e14-->
$p_0 = \mathcal{N}(0, v_0)$ başlangıcından yola çıkan saf Brown hareketini ($\mathbf{f} = \mathbf{0}, g = 1$) ele alın; böylece $v_t = v_0 + t$ ve $\nabla\log p_t(x) = -x/v_t$ skoruyla $p_t = \mathcal{N}(0, v_t)$ olur:

<!--en:2665687d-->
- **Dışa doğru akış hızı:**
  $$u_t(x) = -\frac{1}{2}g^2\nabla\log p_t(x) = \frac{x}{2v_t} = \frac{x}{2(v_0 + t)}$$

<!--en:00c4231c-->
- **Tam ODE yörüngeleri:** $\dot{x} = \frac{x}{2(v_0 + t)}$ denkleminde değişkenleri ayırmak düzgün ve kesişmeyen ışınlar verir:
  $$x(t) = x(0)\sqrt{\frac{v_0 + t}{v_0}}$$

<!--en:74eac005-->
- **Aynı histogram, farklı yollar:** $v_0 = 1$ ve $t = 3$ için ODE her parçacığı deterministik biçimde $\sqrt{4} = 2\times$ oranında gererek tırtıklı Brown yollarının $\mathcal{N}(0, 4)$ marjinaliyle eşleşir.

<!--en:6bdf1eea-->
::: {.slide title="Isı Akışını Simüle Etme: Brown Tekmeleri ve Heun ODE"}

<!--en:1b718c47-2-->
[Sayısal Doğrulama]{.kicker}

<!--en:4fcb6a25-->
$20{,}000$ adet $z \sim \mathcal{N}(0, 1)$ çekilişinden başlayarak bir $\mathcal{N}(0, 3)$ Brown artışı eklemek ve Heun yöntemiyle $\dot{x} = \frac{x}{2(1+t)}$ denklemini entegre etmek, $T = 3$ anında ikisi de bir $\mathcal{N}(0, 2^2)$ bulutu üretir:

<!--en:4ba932b1-->
::: {.slide title="Olasılık Akışı ODE'si: Bir SDE'nin Deterministik İkizi"}

<!--en:44f0b790-->
[Olasılık Akışı ODE'si]{.kicker}

<!--en:f9862ba6-->
Herhangi bir $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$ SDE'si için $\mathbf{u}_t$ hızlı bir ODE tanımlamak, her $t \in [0, T]$ anında bire bir aynı $p_t(\mathbf{x})$ marjinal yoğunluğunu paylaşan deterministik bir süreç verir:

<!--en:0a70aa1a-->
- **Marjinaller neden eşleşir:** $\mathbf{u}_t$ alanı $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ denklemini sağladığından $q_t$ ODE yoğunluğu ile $p_t$ SDE yoğunluğu $q_0 = p_0$ başlangıcından itibaren bire bir aynı süreklilik denklemini izler; dolayısıyla her karakteristik yörünge boyunca $\log q_t$ ve $\log p_t$ aynı $-\nabla\cdot\mathbf{u}_t$ hızında değişir.

<!--en:0cd4e6b1-->
- **Tam olabilirlik hesaplama:** Liouville iz kuralını $0$ anından $T$ anına entegre etmek herhangi bir skor tabanlı difüzyon modelini sürekli normalleştirici akışa dönüştürür:
  $$\log p_0(\mathbf{x}(0)) = \log p_T(\mathbf{x}(T)) + \int_0^T \nabla \cdot \mathbf{u}_t(\mathbf{x}(t))\,dt$$

<!--en:8bfbe9b3-->
::: {.slide title="Karışım Üzerinde SDE ve PF-ODE Marjinallerini Karşılaştırma"}

<!--en:e8c39627-->
[İki Modlu Evrim]{.kicker}

<!--en:119bdd86-->
İki modlu $p_0 = \frac{1}{2}\mathcal{N}(-2, 0.25) + \frac{1}{2}\mathcal{N}(2, 0.25)$ karışımımızdan $20{,}000$ parçacığı OU SDE'si üzerinde Euler-Maruyama ve olasılık akışı ODE'si üzerinde Heun yöntemiyle evrimleştirme:

<!--en:acb3b65f-->
::: {.slide title="Karışım Üzerinde SDE ve PF-ODE Marjinallerini Karşılaştırma (Devamı)"}

<!--en:e8c39627-2-->
[İki Modlu Evrim]{.kicker}

<!--en:9bac3446-->
`KS(ODE)` neden her $t$ anında aynıdır? 1B uzayda $\Phi_t$ ODE akış haritası kesin artandır ve gerçek $F_0$ CDF'sini $F_t$ fonksiyonuna eşler; dolayısıyla hiçbir stokastik yeniden örnekleme gürültüsü eklemeksizin başlangıç örnekleminin ampirik kantillerini taşır.

<!--en:9efce19b-->
::: {.slide title="Zaman Tersinmesi: İleri Marjinalleri Geriye Doğru Ziyaret Etme"}

<!--en:d10dc090-->
[Üretici Tersinme]{.kicker}

<!--en:438bd955-->
İleri SDE, $p_0$ verisini $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$ gürültüsüne yumuşatır ($t^* \approx 0.78$ anında iki modu birleştirir). Gürültüden veri üretmek için süreci sağdan sola ($t: T \to 0$) nasıl çalıştırabiliriz?

<!--en:61e7dca1-->
- **Geriye doğru ısı akışının burada mümkün olma nedeni:** Ham $\partial_t p = \frac{1}{2}g^2\Delta p$ ısı denklemini bilinmeyen bir profilden geriye doğru çözmek kötü kurulmuş bir problemdir. Burada ise $p_t$ ileri marjinalleri **halihazırda sabittir** ve bunların $\nabla\log p_t$ skoru yumuşatmayı geri alan tam yokuş yukarı geri çağırıcı kuvveti sağlar.

<!--en:611653a0-->
::: {.slide title="Tek Bir Geri Adım Üzerinde Sonsuz Küçük Bayes Kuralı"}

<!--en:307dbea5-->
[Ters Sürüklenmeyi Türetme]{.kicker}

<!--en:c3c4c136-->
Bayes kuralı gereği $p(\mathbf{x}_t = \mathbf{x} \mid \mathbf{x}_{t+\tau} = \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{x})\,p_t(\mathbf{x})$ olur. $\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y})\cdot\nabla\log p_t(\mathbf{y})$ açılımını yapıp Gauss üssünde tam kareye tamamlamak geri ortalamayı $+g^2\tau\nabla\log p_t(\mathbf{y})$ kadar kaydırır ve **Anderson ters zamanlı SDE'sini** ($t : T \to 0$) verir:

<!--en:3b6c243a-->
::: {.slide title="Anderson Ters Zamanlı SDE'si ve İki Çarpanı"}

<!--en:342b2927-->
[Ters Zamanlı Difüzyon]{.kicker}

<!--en:b7318c67-->
$\tau \to 0$ sürekli limitini almak, $t = T$ anından $t = 0$ anına geriye doğru entegre edilen **Anderson ters zamanlı SDE'sini** verir:

<!--en:375ab9e9-->
- **İleri akan ters saat ($\bar{t} = T - t \in [0, T]$):** $\bar{t}$ zamanında ileri adım atmak ($d\bar{t} = -dt > 0$), $g$ gürültü genliğini korurken deterministik sürüklenmenin işaretini ters çevirir:
  $$d\mathbf{Y}_{\bar{t}} = \Big[-\mathbf{f}(\mathbf{Y}_{\bar{t}}, T - \bar{t}) + g(T - \bar{t})^2\,\nabla\log p_{T-\bar{t}}(\mathbf{Y}_{\bar{t}})\Big]\,d\bar{t} + g(T - \bar{t})\,d\mathbf{W}_{\bar{t}}$$

<!--en:4f8a437d-->
- **Durağan OU üzerinde tutarlılık kontrolü ($p_t \equiv \mathcal{N}(0, 1)$, $f = -x$, $g = \sqrt{2}$, $s_t = -x$):**
  - **Olasılık akışı ODE'si:** $u_t(x) = f - \frac{1}{2}g^2 s_t = -x - 1(-x) = 0$ (parçacıklar hareketsiz durur).
  - **$\bar{t}$ zamanında ters SDE:** Sürüklenme $\sqrt{2}$ gürültüsüyle $-f + g^2 s_t = +x + 2(-x) = -x$ olur (durağan OU kendi zaman tersinmesidir). Yalnızca $\frac{1}{2}g^2$ kullanılsaydı ters sürüklenme $0$ olurdu ve bulut saf Brown hareketi gibi patlardı.

<!--en:20c708bf-->
::: {.slide title="Aynı Marjinalleri Paylaşan λ Ters Örnekleyici Ailesi"}

<!--en:d97b7a5b-->
[ODE ve SDE Örnekleyicilerini Birleştirme]{.kicker}

<!--en:751d3f38-->
Ters SDE neden olasılık akışı ODE'sindeki ($\frac{1}{2}g^2\nabla\log p_t$) skor düzeltmesinin **iki katını** ($g^2\nabla\log p_t$) taşır? Her ikisi de $\lambda g$ ($\lambda \ge 0$) gürültü genlikli tek parametreli bir ters süreçler ailesine aittir:

<!--en:ef5e0dcb-->
- **Ters ailenin sürüklenmesi ($t: T \to 0$):**
  $$\mathbf{b}_\lambda(\mathbf{x}, t) = \mathbf{f}(\mathbf{x}, t) - \frac{1 + \lambda^2}{2}g(t)^2\,\nabla\log p_t(\mathbf{x})$$

<!--en:486ec2b8-->
- **Neden iki yarıma ihtiyaç duyulur:** $\bar{t} = T - t$ ters saatinde ilk $+\frac{1}{2}g^2\nabla\log p_t$ terimi ileri Fokker-Planck yumuşatmasını geri alır ($\lambda = 0$, **olasılık akışı ODE'si**). $\lambda g\,d\mathbf{W}_{\bar{t}}$ ters gürültüsünü eklemek yeni bir $+\frac{\lambda^2}{2}g^2\Delta p_t$ Laplasyen yumuşatması doğurur ve bunu dengelemek için fazladan bir $+\frac{\lambda^2}{2}g^2\nabla\log p_t$ yokuş yukarı çekişi gerekir ($\lambda = 1$, **Anderson ters SDE'si**).

<!--en:ad0689b9-->
::: {.slide title="Simetrik Gürültüden Asimetrik Modlar Üretme"}

<!--en:4b09b2eb-->
[Ters Zamanlı Örnekleme]{.kicker}

<!--en:3d27183e-->
$T = 3$ anında $\mathcal{N}(0, 1)$ simetrik önsel gürültüsünden $20{,}000$ parçacık başlatma ve **dengesiz** $p_0 = 0.8\,\mathcal{N}(-2, 0.25) + 0.2\,\mathcal{N}(2, 0.25)$ karışımı üzerinde Anderson ters SDE'sini $t = 0$ anına kadar entegre etme:

<!--en:537810b7-->
::: {.slide title="Simetrik Gürültüden Asimetrik Modlar Üretme (Devamı)"}

<!--en:4b09b2eb-2-->
[Ters Zamanlı Örnekleme]{.kicker}

<!--en:300ee2e5-->
- **Skor %80 / %20 mod ağırlıklarını ne zaman paylaştırır?**
  - **$t = 0$ anında değil:** Her modda $r_k(x) \in \{0, 1\}$ olduğundan $s_0(x) \approx -(x \pm 2)/0.25$ ifadesi $(0.8, 0.2)$ karışım ağırlıklarına karşı kördür.
  - **$t = 3$ anında değil:** Her iki bileşen de $\mathcal{N}(0, 1)$ yakınında örtüştüğünden yayları neredeyse çakışır.
  - **Ara gürültü düzeyinde ($t \approx 1$):** Eşit sorumluluk eşiği $x_t^* = \frac{v_t}{2m_t}\ln\frac{0.8}{0.2}$, $+0.85$ üzerinden süpürerek geçer ve iki tepe birbirinden ayrılırken $x \in (0, 0.85)$ içindeki parçacıkları daha ağır olan sol moda yönlendirir.

<!--en:a76fd3fa-->
::: {.slide title="t = 0 Yakınında Ayrıklaştırma Yanlılığı ve Adım Yerleşimi"}

<!--en:183c9730-->
[Çözücü Adımlarının En Çok Önem Taşıdığı Yer]{.kicker}

<!--en:e061e2ab-->
Tek bir $\mathcal{N}(2, 0.25)$ Gauss modu ($\text{true width} = 0.5$) üzerinde ters Euler-Maruyama yönteminin tam varyans yinelemesini izlemek, Monte Carlo gürültüsü olmaksızın ayrıklaştırma yanlılığını yalıtır:

<!--en:c6a19b9b-->
- **Yanlılığın %97'si $t \le 0.5$ bölgesinden gelir:** Adımları yalnızca ters çalıştırmanın son altıda birinde ($t \in [0, 0.5]$) $10\times$ oranında inceltmek genişlik fazlalığını $0.0047$ değerinden $0.0006$ değerine indirir.

<!--en:c6ac5a24-->
- **Birleşen iki neden:** (1) Ters sürüklenme eğimi $\kappa_t = \theta - g^2/v_t$, $t = 0$ anında en diktir ($t = T$ yakınındaki $-1$ karşısında $1 - 2/0.25 = -7$) ve (2) büyük $t$ değerlerindeki erken hatalar izleyen her adımın $(1 + \kappa_t\Delta t)^2 < 1$ çarpanıyla büzülürken $t = 0$ yakınındaki hatalar zayıflamadan çıktıya ulaşır.

<!--en:18ffc04c-->
::: {.slide title="Kavram Kontrolü: Fokker-Planck, Skorlar ve Zaman Tersinmesi"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:46ed138e-->
Yoğunluk evrimi ve ters zamanlı süreçler konusundaki anlayışınızı sınayın:

<!--en:281303fa-->
1. **Dar bir Gauss dağılımının skoru:** $p(x) = \mathcal{N}(x; 3, 0.1^2)$ için $x = 3.2$ noktasında $s(x) = \nabla_x \log p(x)$ skoru kaçtır ve hangi yöne işaret eder?

<!--en:15889d86-->
2. **Özel ters gürültü ($\lambda = \sqrt{3}$):** $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ için ters zamanlı bir örnekleyici $\sqrt{3}\,g$ genlikli gürültü ekliyorsa tam $p_t$ marjinallerini korumak için hangi $\mathbf{b}(\mathbf{x}, t)$ sürüklenmesini kullanmalıdır?

<!--en:80c65ec3-->
3. **$t = T$ anında önsel uyumsuzluğu:** Anderson ters SDE'si ($\lambda = 1$), $T = 3$ anındaki $\mathcal{N}(0, 1)$ başlangıcından $0.8 / 0.2$ mod ağırlıklarını neden deterministik olasılık akışı ODE'sinden ($\lambda = 0$) daha doğru kurtarır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:75eb8786-->
1. $s(x) = -\frac{x - 3}{0.01} = -100(x - 3)$ olduğundan $s(3.2) = -20$ bulunur; güçlü biçimde sola ($\mu = 3$ moduna doğru geri) işaret eder.

<!--en:d7c5fb5b-->
2. $\mathbf{b}_\lambda = \mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$ formülünü $\lambda^2 = 3$ ile kullanmak $\mathbf{b}_{\sqrt{3}} = \mathbf{f} - 2g^2\nabla\log p_t$ sonucunu verir.

<!--en:867a3d20-->
3. Sonlu $T = 3$ anında $p_T$ hâlâ $-1.2e^{-3} \approx -0.06 \ne 0$ ortalamasına sahiptir. PF-ODE deterministik, bire bir örten bir dönüşüm olduğundan uyumsuz $\mathcal{N}(0, 1)$ başlangıcının tam CDF kantillerini $t = 0$ anına kadar olduğu gibi korur; ters SDE'nin gürültü eklemesi ise başlangıçtaki önsel uyumsuzluğu karıştırıp temizler.

<!--en:96152d03-->
::: {.slide title="Özet: Fokker-Planck, Olasılık Akışı ve Tersinme"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:50c29906-->
| Denklem / nesne | Matematiksel biçim | Üretici modellemedeki rolü |

<!--en:95222129-->
| **Fokker-Planck PDE'si** | $\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ | Bir SDE'nin $p_t(\mathbf{x})$ marjinal yoğunluğunun deterministik evrimi |

<!--en:f6c3a5c8-->
| **Skor fonksiyonu** | $\mathbf{s}_t(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_t(\mathbf{x}) = \frac{\nabla p_t(\mathbf{x})}{p_t(\mathbf{x})}$ | Log-yoğunlukta yokuş yukarı işaret eder; tersinme için gereken tek bilinmeyen |

<!--en:4f46bbc5-->
| **Taşıma olarak difüzyon** | $\frac{1}{2}g^2\Delta p_t = \nabla\cdot\big(p_t \cdot \frac{1}{2}g^2\nabla\log p_t\big)$ | Laplasyen yumuşatmasını $-\frac{1}{2}g^2\mathbf{s}_t$ süreklilik hızına dönüştürür |

<!--en:2ab80947-->
| **Olasılık akışı ODE'si** | $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2\nabla\log p_t(\mathbf{x})$ | Tüm $p_t$ SDE marjinallerini paylaşan deterministik ikiz; tam olabilirlik verir |

<!--en:4fc36745-->
| **Anderson ters SDE'si** | $d\mathbf{X} = \big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\nabla\log p_t(\mathbf{X})\big]\,dt + g(t)\,d\bar{\mathbf{W}}$ | $p_T$ gürültüsünden $p_0$ verisi üretir; tam $g^2$ ileri + ters gürültüyü geri alır |

<!--en:79a6903a-->
| **$\lambda$-örnekleyici ailesi** | $\mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$ sürüklenmesi, $\lambda g$ gürültüsü | Deterministik ODE ($\lambda=0$) ile ters SDE ($\lambda=1$) arasında aradeğerleme yapar |
