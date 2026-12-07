<!--en:e1e173bc-->
# Uygulamada Spektrumlar

<!--en:3780cc39-->
:numref:`sec_mdl-eigendecompositions` kapsamında matrislerimiz elle çarpanlarına ayrılabilecek kadar küçüktü ve özdeğerleri her vaadini yerine getirdi: sörfçünün hatası, tam da ikinci özdeğerin öngördüğü gibi her tıklamada $1/4$ oranında küçüldü. Ders kitabı örneklerinin dışında bu iki rahatlık da ortadan kalkar. Web bağlantı matrisinin milyarlarca satırı vardır; dolayısıyla kimse onun karakteristik polinomunu yazmaz ya da tam bir özayrışım hesaplamaz. Özdeğerler bilindiğinde bile göründüklerinden daha azını vaat eder. İki özdeğeri de $0.99$ olan bir Jordan bloğu sönümlenmeden önce norm olarak 37 değerine kadar büyüdü (:numref:`subsec_mdl-jordan`); üstelik yinelemeli bir ağ üzerinden geri yayılım, tek bir matrisi elli kez uygulamak yerine bir gradyanı elli *farklı* matrisle çarpar.

<!--en:195de91f-->
Bu bölüm sırasıyla bu iki problemi ele alır. Birincisi, çarpanlarına ayrılmayacak kadar büyük bir matrisin özdeğerleri hakkında ne öğrenebiliriz? Şaşırtıcı derecede çok şey: yalnızca elemanlar bile tüm özdeğerleri karmaşık düzlemdeki birkaç diskin içine hapseder ve büyük ölçekte ucuz kalan tek işlem olan tekrarlı matris-vektör çarpımı en büyük özdeğeri ve onun özvektörünü bulur. PageRank başlangıçta tam olarak böyle hesaplanmıştı. İkincisi, özdeğerler sonlu sayıda adım ya da değişen matrislerin çarpımı hakkında neleri söylemeden bırakır? Burada yanıt düşündürücüdür. Özdeğerler tek bir matrisin kuvvetlerinin uzun vadeli davranışını yönetir; diğer her şey için matris normlarına ve nihayetinde :numref:`sec_mdl-svd-low-rank` kapsamındaki tekil değerlere gereksinim duyarız.

<!--en:4ef0bfe2-->
Aşağıdaki her konu derin öğrenmede aynı ağırlığı taşımaz; bu nedenle nereye odaklanılacağını bilmek yararlıdır. Kitap boyunca üç fikir tekrar eder. Kuvvet yinelemesi (:numref:`subsec_mdl-power-iteration`), bir katmanın en büyük germesini tahmin eder ve spektral normalleştirmenin (:numref:`subsec_mdl-spectrum-control`) arkasındaki temel işgücüdür. Geçici büyüme ve Jacobi matrislerinin çarpımları (:numref:`subsec_mdl-transient-growth`, :numref:`subsec_mdl-jacobian-products`), :numref:`sec_bptt` kapsamındaki patlayan ve kaybolan gradyanların arkasındaki matematiği sağlar. :numref:`subsec_mdl-random-matrices` içindeki rastgele matrisler ise ilkleme sırasında :numref:`sec_numerical_stability` kapsamındaki ağırlık matrislerini modeller. Gershgorin teoremi ve PageRank derin öğrenmede daha seyrek karşılaşılan klasik zirve noktalarıdır; dolayısıyla acelesi olan bir okur ikisini de hızlıca geçebilir; sözde spektrumlar (:numref:`subsec_mdl-pseudospectra`) da benzer biçimde ilk okumada atlanabilecek uzmanlaşmış bir tanı aracıdır. Aşağıdaki tüm sayısal örnekler NumPy kullanır.

<!--en:cfbcdcaf-->
## Özdeğerlerin Yerini Belirleme ve Hesaplama

<!--en:97d3f7a4-->
### Gershgorin Diskleri

<!--en:58f1ed31-->
Bir matrisin özdeğerlerini hiç hesaplamadan kabaca nerede bulunduklarını söyleyebilir miyiz? Köşegen bir matris için özdeğerler yalnızca köşegen elemanlarıdır. Sezgimiz, köşegen dışı elemanlar küçükse özdeğerlerin bu köşegen elemanlarına yakın kalması gerektiğini söyler. Aşağıdaki teorem bu sezgiyi kesinleştirir ve ispatı yalnızca üç satır sürer.

<!--en:13b558b5-->
**Teorem (Gershgorin** :cite:`Gershgorin.1931`**).** *$\mathbf{A}=(a_{ij})$ herhangi bir $n\times n$ matris olsun ve her $i$ satırı için $r_i=\sum_{j\neq i}|a_{ij}|$ köşegen dışı elemanlarının mutlak değerlerinin toplamı olsun. $\mathcal{D}_i$, karmaşık düzlemde merkezi $a_{ii}$ ve yarıçapı $r_i$ olan kapalı diski göstersin. Bu durumda $\mathbf{A}$ matrisinin her özdeğeri $\bigcup_i\mathcal{D}_i$ birleşiminin içinde yer alır.*

<!--en:f0b641ba-->
**İspat.** $\mathbf{v}\neq\mathbf 0$ olmak üzere $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ olduğunu varsayın ve $\mathbf{v}$ vektörünün büyüklükçe en büyük elemanını aldığı bir $i$ indisi seçin ($v_i\neq0$ ve tüm $j$ değerleri için $|v_i|\ge|v_j|$). $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ bağıntısının $i$. satırını okumak şunu verir:

<!--en:49a45144-->
Her iki tarafı $v_i$ değerine bölüp mutlak değer aldığımızda her $j$ için $|v_j/v_i|\le 1$ olduğu gerçeğini kullanırız:

<!--en:b20da78d-->
bu da $\lambda\in\mathcal{D}_i$ olduğunu söyler. $\blacksquare$

<!--en:79e0d74d-->
İspatın bize gerçekte ne söylediğine dikkat edin: her özdeğer, özvektörünün en büyük olduğu satırın diskine düşer. Bu satırı önceden bilmediğimiz için teorem yalnızca her özdeğerin tüm $n$ diskin birleşiminde bir yerde bulunduğunu garanti eder. Bunu iş başında görmek için simetrik olmayan şu matrisi ele alalım:

<!--en:871f4793-->
Üç diskinin merkezleri $4$, $4$ ve $1$, yarıçapları ise $1$, $1.5$ ve $0.5$ değerindedir. Merkezi $4$ olan iki disk örtüşür (hatta biri diğerinin içinde oturur); buna karşılık merkezi $1$ olan disk, $|4-1|=3>1.5+0.5$ olduğundan onlardan tamamen ayrıdır. Gerçek özdeğerler $3.99\pm0.96i$ ve $1.03$ sayılarıdır: karmaşık eşlenik çift merkezi $4$ olan iki diskin içinde, gerçel özdeğer ise merkezi $1$ olan yalıtılmış diskin içinde oturur. :numref:`fig_mdl-la-gershgorin` diskleri özdeğerlerle birlikte gösterir.

<!--en:70ab8624-->
![Metindeki $3\times3$ matrisin Gershgorin diskleri (merkezleri köşegen elemanlarında, yarıçapları her satırdaki köşegen dışı elemanların mutlak değerlerinin toplamıyla verilen) ve özdeğerleri (çarpı işaretleri). Merkezi 4 olan örtüşen iki disk birlikte karmaşık çift olan iki özdeğeri, merkezi 1 olan ayrık disk ise üçüncüyü barındırır.](../img/mdl-la-gershgorin.svg)

<!--en:f5d358d4-->
Örtüşen çiftte iki özdeğerin ve yalıtılmış diskte bir özdeğerin bulunması biçimindeki bu ayrışma bir rastlantı değildir. *$m$ diskin birleşimi bağlantılıysa ve geriye kalan tüm disklerden ayrıksa, katlılıklarıyla sayılmak üzere tam olarak $m$ özdeğer içerir*. Bunun nedeni sürekliliktir: köşegen dışı elemanları sıfırdan gerçek değerlerine doğru ölçeklediğimizde özdeğerler köşegen elemanlarından başlar ve sürekli hareket eder; bu nedenle ayrılmış disk grupları arasındaki boşluğu asla atlayarak geçemezler :cite:`Horn.Johnson.2012`. Merkezleri, yarıçapları ve özdeğerleri sayısal olarak doğrulayalım.

<!--en:6df61825-->
Burada karmaşık çift $4$ noktasından $0.96$ uzaklıkta, yarıçapı $1$ olan iç diskin tam kenarının yakınında oturur; bu da Gershgorin sınırının neredeyse sıkı olabildiğini gösterir.

<!--en:89731b45-->
Dolaysız bir sonuç hiçbir hesaplama gerektirmez. $\mathbf{A}$ pozitif köşegen elemanlarıyla *kesin köşegen baskın* ise, yani her $i$ için $a_{ii}>r_i$ sağlanıyorsa, her disk kesin olarak açık sağ yarı düzlemde yer alır. Sıfır bir özdeğer olamaz; dolayısıyla $\mathbf{A}$ kendiliğinden tersinirdir. $\mathbf{A}$ aynı zamanda simetrikse özdeğerleri gerçel ve kesin pozitiftir; bu da onu pozitif tanımlı yapar.

<!--en:b5c7190c-->
### Kuvvet Yinelemesi

<!--en:12cb0c67-->
Gershgorin diskleri özdeğerlerin yerini yalnızca kabaca belirler. Milyar satırlı bir matrisin doğru bir özdeğerini istiyorsak ne yapmalıyız? Böyle bir matrisi çarpanlarına ayırmak söz konusu bile değildir, ancak matris seyrekse onu bir vektörle yine de ucuza çarpabiliriz. Bir $\mathbf{v}_0$ vektöründen başlayıp tekrar tekrar $\mathbf{A}$ ile çarparsak ne olur?

<!--en:0fec5fef-->
:numref:`subsec_mdl-diagonalization` kapsamındaki $\mathbf{A}^k\mathbf{x} = \sum_i c_i\lambda_i^k\mathbf{v}_i$ kuvvet açılımı yanıtı verir. $\mathbf{A}$ matrisinin özdeğerlerinin büyüklüğüne göre sıralanmış $\mathbf{v}_i$ özvektörleriyle köşegenleştirilebilir olduğunu ve en büyük özdeğerin *kesin baskın* olduğunu, yani $|\lambda_1|>|\lambda_2|\ge\cdots\ge|\lambda_n|$ koşulunu sağladığını varsayalım. ($\mathbf{A}$ gerçel olduğunda kesin baskınlık $\lambda_1$ değerinin de gerçel olmasını zorunlu kılar; çünkü karmaşık bir özdeğer modülünü karmaşık eşleniğiyle paylaşırdı.) $\mathbf{v}_0=\sum_i c_i\mathbf{v}_i$ açılımını yapıp $\lambda_1^k$ çarpanını dışarı almak şunu verir:

<!--en:5a0cda42-->
$i\ge 2$ için her $|\lambda_i/\lambda_1|$ oranı kesin olarak $1$ değerinden küçüktür; dolayısıyla $k$ büyüdükçe arkadan gelen her terim sıfırlanır. $c_1\neq 0$ olması koşuluyla parantez içi $c_1\mathbf{v}_1$ değerine yakınsar. Böylece $\mathbf{A}^k\mathbf{v}_0$ yönü $|\lambda_2/\lambda_1|^k$ gibi sönümlenen bir hatayla baskın $\mathbf{v}_1$ özvektörüne yaklaşırken, uzunluğu her adımda $|\lambda_1|$ değerine yaklaşan bir çarpanla ölçeklenir. Elemanların üstten veya alttan taşmasını önlemek için her çarpmadan sonra vektörü tekrar birim uzunluğa normalleştiririz; bu basit döngü *kuvvet yinelemesidir* :cite:`Golub.Van-Loan.1996`. $\mathbf{A}$ simetrik olduğunda özdeğerin kendisi için daha da iyisini yapabiliriz: mevcut yinelemenin Rayleigh bölümü $|\lambda_2/\lambda_1|^{2k}$ karesel hızıyla $\lambda_1$ değerine yakınsar. Simetrik bir matrisin özvektörleri birbirine dik olduğundan, $\delta$ büyüklüğündeki bir yön sapması Rayleigh bölümünü yalnızca $O(\delta^2)$ kadar kaydırır (:exref:`ex_mdl-eigendecomposition-power-iteration-rates` alıştırması).

<!--en:358f4c83-->
Her iki hızı da somut bir $2\times 2$ örnekte görebiliriz. :numref:`sec_linear-algebra` içinde $\mathbf{e}_1$ vektöründen başlayarak $\mathbf{S}=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ yinelemelerini hesaplamıştık: $(2,1)$, $(5,4)$, $(14,13)$ ve genel olarak $\bigl((3^k+1)/2,\,(3^k-1)/2\bigr)$. $\mathbf{v}_1=(1,1)/\sqrt2$ ve $\mathbf{v}_2=(1,-1)/\sqrt2$ birim özvektörleri cinsinden $\mathbf{e}_1=(\mathbf{v}_1+\mathbf{v}_2)/\sqrt2$ olduğundan,

<!--en:89e04bde-->
$|\lambda_2/\lambda_1|=1/3$ olduğundan yön hatası her adımda $3$ çarpanıyla düşer: $\mathbf{v}_1$ ile yapılan açının sinüsü $k=1,2,3$ için $0.316$, $0.110$ ve $0.037$ olur. Bu sırada Rayleigh bölümü hatası adım başına $9$ çarpanıyla düşer: $0.2$, $0.024$ ve $0.0027$. :numref:`fig_mdl-la-power-iter` her iki eğriyi logaritmik ölçekte çizer.

<!--en:d5557aff-->
![$\mathbf e_1$ vektöründen başlayarak $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ üzerinde kuvvet yinelemesi. Yön hatası adım başına 3 çarpanıyla düşerken, özdeğer tahmini dik özvektörlerden gelen karesel hız sayesinde adım başına 9 çarpanıyla iyileşir. Kesikli çizgiler $3^{-k}$ ve $2\cdot9^{-k}$ eğrilerini gösterir.](../img/mdl-la-power-iter.svg)

<!--en:60bc8016-->
Kuvvet yinelemesi ne zaman başarısız olabilir? :eqref:`eq_mdl-power-iter` içindeki iki varsayım önemlidir. Birincisi, başlangıç vektörünün $\mathbf{v}_1$ boyunca sıfırdan farklı bir bileşene sahip olması gerekir ($c_1\neq 0$); $\mathbf{v}_0$ vektörünü rastgele seçmek bunu bir olasılıkla garanti eder. İkincisi, en büyük özdeğer kesin baskın olmalıdır. En büyük modül bir karmaşık eşlenik çift tarafından paylaşılıyorsa, yinelemenin baskın bileşeni tek bir doğru üzerine yerleşmek yerine süresiz olarak döner. Ardışık normların oranı da tıpkı :numref:`subsec_mdl-complex-rotation` kapsamındaki örnek matriste olduğu gibi sonsuza dek salınır. Ancak bu durumda bile $\|\mathbf A^k\mathbf v_0\|^{1/k}$ geometrik ortalaması yine en büyük modüle yakınsar.

<!--en:57f7afb6-->
Elemanları kesin pozitif olan matrisler bu sorundan tamamen kaçınır: :numref:`subsec_mdl-pagerank` içinde göreceğimiz gibi, Perron-Frobenius teoremi gerçel, basit ve kesin baskın bir özdeğeri garanti eder. Bunu, rastgele bir vektörden başlayarak elemanları $[0,1]$ aralığından birörnek çekilmiş rastgele bir $5\times 5$ matris üzerinde 200 adım kuvvet yinelemesi çalıştırıp son norm oranını gerçek en büyük özdeğer modülüyle karşılaştırarak sınayalım.

<!--en:aa1feedf-->
Her çekilişte norm oranı yazdırılan tüm basamaklarda en büyük özdeğer modülüyle eşleşir. Bu hızlı yakınsamanın ne kadar tipik olduğunu görmek için bu tür 10 000 pozitif matris üzerinde $|\lambda_2/\lambda_1|$ aralık oranını hesaplayalım. Karşılaştırma amacıyla, pozitiflik garantisi olmayan standart Gauss elemanlı 10 000 matris de çekiyor ve baskın özdeğerlerinin ne sıklıkla bir karmaşık eşlenik çift oluşturduğunu ölçüyoruz.

<!--en:28a95d0e-->
Birörnek pozitif elemanlar için aralık oranı on çekilişin dokuzunda kabaca $0.14$ ile $0.37$ arasına düşer; dolayısıyla 200 yineleme yön hatasını kayan nokta duyarlığının çok altına indirir. Buna karşılık Gauss elemanlarında on çekilişin yaklaşık dördü karmaşık bir baskın çifte sahiptir ve bu matrislerde norm oranı asla sabitlenmez.

<!--en:cd04626c-->
### PageRank

<!--en:bdcc93ad-->
Negatif olmayan elemanlara sahip matrislerde çoğu zaman asıl ilgilendiğimiz nesne baskın özvektörün kendisidir ve kuvvet yinelemesi onu hesaplama yolumuzdur. Bu özvektörün ne zaman tek ve iyi huylu olduğunu belirtmek için, $a_{ij}>0$ olduğu her durumda bir $j\to i$ kenarı yerleştiren yönlü çizgede her düğüm diğer her düğüme ulaşabiliyorsa negatif olmayan bir matrise *indirgenemez* diyelim. *Perron-Frobenius teoremi* :cite:`Horn.Johnson.2012`, indirgenemez negatif olmayan her matrisin tüm özdeğerleri arasındaki en büyük modüle eşit gerçel ve pozitif bir özdeğere sahip olduğunu, bu özdeğerin basit olduğunu ve özvektörünün kesin pozitif elemanlarla seçilebileceğini garanti eder. Matrisin her elemanı kesin pozitifse bu özdeğer aynı zamanda kesin baskındır; yani diğer her özdeğer kesin olarak daha küçük bir modüle sahiptir.

<!--en:e70e0e8c-->
Google'ın özgün PageRank algoritması :cite:`Brin.Page.1998`, web sıralamasını tam olarak böyle bir özvektör problemine dönüştürür. $1\to2$, $2\to1$ ve $2\to3$ bağlantılarına sahip üç sayfalı minyatür bir web düşünün. Rastgele bir sörfçü birörnek rastgele seçilen bir giden bağlantıyı izler. $3$. sayfanın giden bağlantısı yoktur; bu nedenle sörfçünün $3$. sayfadan herhangi bir sayfaya eşit olasılıkla sıçramasına izin vererek bu çıkmaz sokağı onarırız. Onarılmış $\mathbf{P}$ geçiş matrisi sütun-stokastiktir ve $j$. sütunu $j$. sayfadan dışarı tıklama olasılıklarını tutar:

<!--en:97973814-->
Uzun vadede sörfçünün her sayfada geçirdiği zaman kesri, $\mathbf{P}\boldsymbol{\pi}=\boldsymbol{\pi}$ koşulunu sağlayan $\boldsymbol{\pi}$ durağan dağılımıdır. Bunu elle çözebiliriz: $1$. ve $3$. satırların ikisi de $\pi_1=\tfrac12\pi_2+\tfrac13\pi_3=\pi_3$ verir ve $\pi_1=\pi_3$ eşitliğini tekrar $1$. satırda yerine koymak $\pi_2=\tfrac43\pi_3$ verir. Elemanları toplamları $1$ olacak biçimde normalleştirmek $\boldsymbol{\pi}=(0.3,0.4,0.3)$ sonucunu üretir. $2$. sayfa birinci sırada yer alır; çünkü $1$. sayfa tüm tıklamalarını ona gönderirken $2$. sayfa tıklamalarını $1$. ve $3$. sayfalar arasında paylaştırır. $\mathbf{P}$ matrisinin özdeğerleri $1$, $-\tfrac23$ ve $0$ olduğundan, herhangi bir başlangıç dağılımından başlayan kuvvet yinelemesi adım başına $2/3$ hızıyla yakınsar.

<!--en:4dedcb62-->
Gerçekte *her* sütun-stokastik matris en büyük modüllü bir özdeğer olarak $1$ sayısına sahiptir. Birincisi, her sütunun toplamı $1$ olduğundan $\mathbf{1}^\top\mathbf{P}=\mathbf{1}^\top$ eşitliği geçerlidir; bu da $1$ sayısının $\mathbf{P}^\top$ matrisinin ve dolayısıyla $\mathbf{P}$ matrisinin bir özdeğeri olduğu anlamına gelir ($\det\mathbf{X}^\top=\det\mathbf{X}$ olduğundan bir matris ile devriği aynı karakteristik polinomu paylaşır). İkincisi, satırları $\mathbf{P}$ matrisinin sütunları olan $\mathbf{P}^\top$ matrisine Gershgorin teoremini uygulamak, her özdeğeri merkezi $p_{ii}\ge 0$ ve yarıçapı $1-p_{ii}$ olan bir diskin içine yerleştirir; böyle her disk birim diskin içinde oturur.

<!--en:5a014a71-->
Ancak gerçek web üç sayfalı örneğimizden daha karmaşıktır: bağlantı döngüleri ve bir sörfçünün içinden kaçamayacağı yalıtılmış sayfa cepleri içerir. Bu durumda onarılmış $\mathbf{P}$ matrisi indirgenemez olma özelliğini yitirebilir veya modülü $1$ olan birden fazla özdeğere sahip olabilir. Örneğin dört sayfalı basit bir döngünün özdeğerleri $\pm 1$ ve $\pm i$ sayılarıdır; dolayısıyla üzerindeki sönümsüz kuvvet yinelemesi asla sabitlenmez (:exref:`ex_mdl-eigendecomposition-pagerank-damping` alıştırması). PageRank, şu *sönümlü* matrisi yineleyerek her iki sorunu aynı anda çözer:

<!--en:59a39ac2-->
bu matris, $0.85$ olasılıkla rastgele bir bağlantıyı izleyen ve $0.15$ olasılıkla birörnek rastgele bir sayfaya ışınlanan bir sörfçüyü betimler. $\mathbf{G}$ matrisinin her elemanı kesin pozitif olduğundan Perron-Frobenius teoremi inşa gereği geçerlidir. Daha da iyisi, :citet:`Haveliwala.Kamvar.2003` $|\lambda_2(\mathbf{G})|\le\alpha$ olduğunu gösterir; böylece bağlantı çizgesi ne kadar dolanık olursa olsun kuvvet yinelemesinin hatası her adımda en az $0.85$ çarpanıyla küçülür. Bu tek sınır web ölçeğinde PageRank hesabını uygulanabilir kılmıştır: çizgede kaç milyar sayfa bulunduğundan bağımsız olarak elli tarama hatayı $3000$ çarpanından daha fazla azaltır ($0.85^{50}\approx 3\times 10^{-4}$).

<!--en:3df2dfa3-->
Web ölçeğinde $\mathbf{P}$ bağlantı başına tek bir eleman olacak biçimde seyrek olarak saklanır ve yoğun $\mathbf{G}$ matrisi hiçbir zaman açıkça oluşturulmaz. Herhangi bir $\mathbf{p}$ olasılık vektörü için ($\mathbf{1}^\top\mathbf{p}=1$ olmak üzere), yalnızca tek bir seyrek matris-vektör çarpımı ve sabit bir kaydırma kullanarak $\mathbf{G}\mathbf{p}=\alpha\mathbf{P}\mathbf{p}+(1-\alpha)\tfrac1n\mathbf{1}$ ifadesini hesaplayabiliriz. Giden bağlantısı olmayan sayfalara yönelik çıkmaz sokak onarımı da aynı biçimde ele alınan kerte-bir bir terimdir.

<!--en:e6957210-->
## Yineleme ve Kararlılık

<!--en:833db468-->
### Spektral Yarıçap

<!--en:bb43f978-->
Kuvvet yinelemesi tek bir sayıyı öne çıkardı: en büyük özdeğer modülü. Bu sayıya *spektral yarıçap* denir, $\rho(\mathbf{A})=\max_i|\lambda_i|$ ile gösterilir ve sabit tek bir matrisin kuvvetlerinin uzun vadeli büyüme hızını yönetir. Gelfand formülü bunu kesinleştirir: her kare $\mathbf{A}$ matrisi ve her matris normu için,

<!--en:039e84e6-->
Bu ifadenin daha kolay yarısı olan, her $k\ge 1$ için $\rho(\mathbf{A})\le\|\mathbf{A}^k\|^{1/k}$ eşitsizliği :exref:`ex_mdl-eigendecomposition-spectral-radius-norms` alıştırmasıdır.

<!--en:b72bdc5c-->
Gelfand formülünün bize *söylemediği* şey sabit ve sonlu herhangi bir $k$ adımında ne olduğudur; üstelik bu boşluğun önem taşıdığı iki matrisle şimdiden karşılaştık. $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ kesmesinin spektral yarıçapı $\rho(\mathbf{T})=1$ olmasına karşın $\mathbf{T}^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ kuvvetleri sınırsız büyür; dolayısıyla $\rho\le 1$ koşulu yinelemeleri sınırlı bile tutmaz. $\mathbf{J}_2(0.99)$ Jordan bloğu ise $\rho<1$ değerine sahiptir ve sonunda sıfıra sönümlenmek zorundadır, ancak kuvvetleri aşağı dönmeden önce norm olarak $37$ değerine tırmanır; dolayısıyla $\rho<1$ büyük geçici büyümeyi dışlamaz. Öyleyse özdeğerler ne zaman yalnızca uzak limiti değil de *her* adımı denetler?

<!--en:30ac121b-->
### Normal Matrisler

<!--en:709d24c4-->
Karşı örneklerimizin ikisi de, yani kesme matrisi ve Jordan bloğu, kusurludur: bir baz oluşturmaya yetecek kadar özvektörden yoksundur. Doğrudan zıt uca gidelim ve *ortonormal* bir özvektör bazına sahip matrisleri ele alalım. Böyle bir matris karşılıklı dik yönler boyunca bağımsız olarak etki eder; dolayısıyla özdeğerlerinin her adımda hikayenin tamamını anlatması gerekir.

<!--en:f288ab87-->
Gerçel bir matris kendi devriğiyle değişmeli olduğunda, yani $\mathbf{A}^\top\mathbf{A}=\mathbf{A}\mathbf{A}^\top$ sağlandığında *normal* olarak adlandırılır (karmaşık bir matris için devriği $\mathbf{A}^*$ eşlenik devriğiyle değiştirerek $\mathbf{A}^*\mathbf{A}=\mathbf{A}\mathbf{A}^*$ koşulunu ararız). Simetrik matrisler, dik matrisler ve :numref:`subsec_mdl-complex-rotation` kapsamındaki $r\mathbf{R}_\theta$ döndürme-ölçekleme bloklarının tümü normaldir. Buna karşılık $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ örnek matrisimiz normal değildir: $\mathbf{A}\mathbf{A}^\top=\left(\begin{smallmatrix}5&5\\5&10\end{smallmatrix}\right)$ iken $\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ olur. Değişmeli olmaması, yinelemelerinin çemberler yerine elipsler boyunca sarmal çizmesinin nedenidir.

<!--en:8c40641f-->
*Karmaşık spektral teorem* :cite:`Horn.Johnson.2012` bu sınıfı eksiksiz karakterize eder: bir matris ancak ve ancak $\mathbb{C}$ üzerinde ortonormal bir özbaza sahipse, yani $\mathbf{U}$ üniter ($\mathbf{U}^*\mathbf{U}=\mathbf{I}$) olmak üzere $\mathbf{A}=\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ biçiminde yazılabiliyorsa normaldir. İspat, :numref:`subsec_mdl-spectral-theorem` içindeki gerçel spektral teoremle aynı tümevarım savını izler.

<!--en:fc5aaf26-->
Tek bir adımdaki en kötü durum büyütmesini ölçmek için, $\mathbf{X}$ matrisinin *spektral normunu*, yani $\mathbf{X}$ matrisinin bir vektörü gerebileceği en büyük çarpanı $\|\mathbf{X}\|_2=\max_{\|\mathbf{x}\|=1}\|\mathbf{X}\mathbf{x}\|$ ile yazalım. Üniter bir baz değişimi Öklid uzunluklarını koruduğundan, normal bir matrisin her kuvveti şu eşitliği sağlar:

<!--en:da05fbcc-->
Normal bir matris için özdeğerler en kötü durum büyütmesini yalnızca asimptotik olarak değil, her bir $k$ adımında denetler.

<!--en:f7227730-->
$\mathbf{A}$ matrisi $\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ biçiminde köşegenleştirilebilir olduğunda ancak normal olmadığında ne olur? Artık $\mathbf{V}$ özvektör matrisi dik değildir ve spektral normun alt çarpımsallığı yalnızca şu üst sınırı verir:

<!--en:01376cd7-->
Öndeki $\kappa_2(\mathbf{V})$ çarpanı, özvektör matrisinin koşul sayısıdır (:numref:`subsec_mdl-condition-number`). Özvektörler birbirine dik olduğunda $1$ değerine eşittir ve iki özvektör neredeyse aynı yönü gösterdiğinde keyfi derecede büyür. İzin verdiği geçici büyümenin temiz bir geometrik nedeni vardır: sadeleşme. Özvektörler neredeyse paralel olduğunda sıradan bir birim vektör ancak birbirini neredeyse götüren devasa öz-bileşenlerin bir birleşimi olarak ifade edilebilir. $\mathbf{A}$ matrisini tekrar tekrar uyguladığımızda bu bileşenler farklı hızlarda sönümlenir, hassas sadeleşme bozulur ve ortak üstel sönümleme sonunda baskın gelmeden önce yineleme uzunlukça şişer.

<!--en:dd19c715-->
### Geçici Büyüme

<!--en:ae2ff35d-->
Bu geçici büyümeyi sergileyen en basit matris şu üst üçgensel $2\times 2$ matristir:

<!--en:ece013d5-->
Özdeğerleri köşegen elemanları olan $0.9$ ve $0.8$ sayılarıdır. İkisi de birim çemberin içinde güvenli biçimde yer alır ve birbirinden farklı oldukları için $\mathbf{M}$ köşegenleştirilebilirdir. Özvektörlerini elle hesaplayalım ve $\mathbf{e}_2=(0,1)$ birim vektörünü bu özvektörler cinsinden açalım. $\lambda=0.9$ için $\mathbf{M}-0.9\mathbf{I}$ matrisinin ikinci satırı $-0.1v_2=0$ okunur ve $\mathbf{v}_1=(1,0)$ verir. $\lambda=0.8$ için $\mathbf{M}-0.8\mathbf{I}$ matrisinin birinci satırı $0.1v_1+4v_2=0$ okunur ve $\mathbf{v}_2=(-40,1)$ verir. Bu iki yönün birbirine ne kadar yakın olduğuna dikkat edin: aralarındaki açı yalnızca $\arctan(1/40)\approx 1.4^\circ$ kadardır. $\mathbf{e}_2$ vektörünü bu neredeyse paralel bazda açmak $\mathbf{e}_2=40\mathbf{v}_1+\mathbf{v}_2$ verir ve özvektör kuvvet açılımını (:numref:`subsec_mdl-diagonalization`) uygulamak şunu üretir:

<!--en:8a4b4d40-->
$k=0$ anında uzunluğu $1$ olan bir vektör, uzunlukları yaklaşık $40$ olan iki öz-bileşenin farkı olarak oluşturulur. Her iki bileşen de her adımda sönümlenir; ancak $0.8^k$ terimi $0.9^k$ teriminden daha hızlı düştüğü için aralarındaki sadeleşme çözülür ve toplam başlangıçta büyür. Birinci koordinat olan $40(0.9^k-0.8^k)$, $k$ değişkenine göre türevinin sıfırlandığı yerde, yani $(9/8)^k=\ln 0.8/\ln 0.9$ olduğunda tepe yapar; bu da $k\approx 6.4$ civarında yaklaşık $10.8$ yüksekliğinde gerçekleşir. :numref:`fig_mdl-la-transient-cancel`, $k=0$ ve $k=6$ adımlarındaki iki bileşeni gösterir. Karşılaştırma için, birim özvektörlerle yazılan :eqref:`eq_mdl-nonnormal-power-bound` genel sınırı $\kappa_2(\mathbf{V})=80$ değerine sahiptir ve $\|\mathbf{M}^6\|_2\le 80\cdot 0.9^6\approx 42.5$ öngörür. Sınır geçerlidir, ancak $10.8$ olan gerçek tepeye kıyasla dört kat ihtiyatlıdır.

<!--en:6a84b1a9-->
![Sönümlenmeden önce $\mathbf M^k\mathbf e_2$ büyümesi. Sol: $k=0$ anında $\mathbf e_2$ birim vektörü, birbirini neredeyse götüren yaklaşık 40 uzunluğundaki iki öz-bileşenin farkıdır. Sağ: altı adım sonra iki bileşen $0.9^6$ ve $0.8^6$ oranında sönümlenerek sadeleşmeyi bozar ve on kattan daha uzun bir vektör üretir. Dikey eksen yaklaşık 30 kat gerilmiştir; ölçekli çizildiğinde $\mathbf v_1$ ve $\mathbf v_2$ birbirinden yalnızca $1.4^\circ$ ayrıdır.](../img/mdl-la-transient-cancel.svg)

<!--en:1e27a491-->
Bu hesabı sayısal olarak doğrulayalım ve $\mathbf{M}$ matrisini bire bir aynı özdeğerlere sahip olan ancak normal olan $\boldsymbol{\Lambda}=\operatorname{diag}(0.9,0.8)$ köşegen matrisiyle karşılaştıralım.

<!--en:aadf0122-->
Birim özvektörler cinsinden ifade edildiğinde $\mathbf{e}_2$, $40\mathbf{v}_1$ ve $\mathbf{v}_2$ uzunluklarıyla eşleşen yaklaşık $40$ büyüklüğünde iki katsayı taşır. $\|\mathbf{M}^k\|_2$ spektral normu $k=6$ adımında $10.8$ değerine tırmanırken, $\|\boldsymbol{\Lambda}^k\|_2$ başlangıç değeri olan $1$ düzeyini asla aşmaz. Her iki matris aynı özdeğerleri paylaşsa bile normal matris daha ilk adımdan itibaren daralırken, normal olmayan matris sönümlenmeden önce on kattan fazla büyür. :numref:`fig_mdl-la-transient-growth` sol paneli her iki yörüngeyi logaritmik ölçekte çizer; tepenin ardından her iki eğri de tam Gelfand formülünün garanti ettiği gibi aynı $\log 0.9$ eğimiyle aşağı iner.

<!--en:9b516838-->
![Sol: aynı 0.9 ve 0.8 özdeğerleri için $\|\mathbf M^k\|_2$ ve $\|\boldsymbol\Lambda^k\|_2$; her iki eğri $\log 0.9$ eğimiyle sönümlenmeden önce $\mathbf M$, $k=6$ adımında 10.8 değerine tırmanır. Sağ: $\varepsilon=0.05,0.1,0.2,0.4$ için $\varepsilon$-sözde spektrumlar; normal $\boldsymbol\Lambda$ matrisinin çevresinde bunlar yalnızca $\varepsilon$ yarıçaplı disklerken, $\mathbf M$ çevresinde birim çemberin çok ötesine taşar.](../img/mdl-la-transient-growth.svg)

<!--en:25473ad4-->
### Sözde Spektrumlar

<!--en:57f5db21-->
Bu alt bölüm yeni bir olgudan ziyade normal olmama durumuna yönelik bir tanı aracı ekler ve ilk okumada atlanabilir. Geçici büyümenin ötesinde, normal olmama durumunun ikinci bir belirtisi özdeğerlerin küçük bozulmalara karşı aşırı duyarlılığıdır. Bu duyarlılığı görünür kılmak için *$\varepsilon$-sözde spektrum*, spektral normu en fazla $\varepsilon$ olan bir $\mathbf{E}$ bozulması için $\mathbf{A}+\mathbf{E}$ matrisinin özdeğeri haline gelen her karmaşık sayıyı bir araya toplar. Elverişli biçimde aynı küme doğrudan $(z\mathbf{I}-\mathbf{A})^{-1}$ *rezolventi* üzerinden hesaplanabilir:

<!--en:dd534921-->
burada rezolvent normu $\mathbf{A}$ matrisinin kendi özdeğerlerinde sonsuz kabul edilir. Bu iki tanımın eşdeğerliğini ispatlamak :exref:`ex_mdl-eigendecomposition-pseudospectra-transient-growth` alıştırmasıdır. Normal bir matris için $z$ noktasındaki rezolvent normu yalnızca $z$ noktasından en yakın özdeğere olan uzaklığın çarpmaya göre tersidir; dolayısıyla $\Lambda_\varepsilon(\mathbf{A})$ özdeğerlerin çevresindeki $\varepsilon$ yarıçaplı disklerin birleşiminden ibarettir. $\mathbf{M}$ gibi normal olmayan bir matris içinse birim çember üzerindeki $z=1$ noktasında kontrol edebileceğimiz gibi rezolvent normu çok daha büyük olabilir.

<!--en:d13b722a-->
$\boldsymbol{\Lambda}$ için rezolvent normu, $1$ noktasından $0.9$ özdeğerine olan $0.1$ uzaklığının çarpmaya göre tersi olan $10$ değerindedir. $\mathbf{M}$ içinse bu değer $200.3$ düzeyine sıçrar: $1/200.3\approx 0.005$ büyüklüğündeki küçücük bir bozulma bile $\mathbf{M}$ matrisinin bir özdeğerini birim çemberin üzerine iterken, $\boldsymbol{\Lambda}$ bunun yirmi katı büyüklüğünde, $0.1$ düzeyinde bir bozulma gerektirir (:numref:`fig_mdl-la-transient-growth` sağ paneli). Kayan nokta yuvarlaması matris elemanlarına küçük bir bozulma gibi etki ettiğinden, güçlü biçimde normal olmayan bir matrisin sayısal olarak hesaplanan özdeğerleri şaşırtıcı ölçüde hatalı olabilir. :numref:`sec_mdl-linear-algebra-further-reading` bu konuyu Kreiss matris teoremiyle daha ileri taşır.

<!--en:430b18b7-->
### Jacobi Matrislerinin Çarpımları

<!--en:0f25ecc4-->
Şimdiye kadar bir vektörü hep *aynı* matrisle tekrar tekrar çarptık. Yinelemeli sinir ağları (:numref:`sec_bptt`) bu varsayımı bile bozar. Yinelemeli bir katman her adımda aynı $\mathbf{W}$ ağırlık matrisini kullanarak gizli durumunu $\mathbf{h}_t=\phi(\mathbf{W}\mathbf{h}_{t-1}+\cdots)$ biçiminde günceller; buna karşın zamana yayılı geri yayılım, gradyanı adım başına $\mathbf{D}_t=\partial\mathbf{h}_t/\partial\mathbf{h}_{t-1}$ Jacobi matrislerinin dizisiyle çarpar:

<!--en:374b355b-->
$\phi$ doğrusalsızlığı her zaman adımında farklı bir gizli durumda değerlendirildiği için $\mathbf{D}_1,\ldots,\mathbf{D}_T$ Jacobi matrisleri birbirinden farklı matrislerdir ve tek bir matrisin kuvvetlerine ilişkin kuram artık geçerli değildir.

<!--en:959ff8d5-->
Hatta tekil çarpanların spektral yarıçapları bize çarpımları hakkında hiçbir şey söylemez. Şu iki adet $2\times 2$ matrisi ele alalım:

<!--en:c04b4aa4-->
Hem $\mathbf{D}_1$ hem de $\mathbf{D}_2$, $\rho=0$ ile nilpotenttir; dolayısıyla her iki matrisin de her kuvveti ikinci adımda sıfırlanır. Buna karşın çarpımlarının spektral yarıçapı $\rho=4$ değerindedir: $\mathbf{D}_1$ ikinci koordinatı iki katına çıkararak birinciye kopyalar, $\mathbf{D}_2$ ise onu bir kez daha iki katına çıkararak doğrudan geri kopyalar.

<!--en:a8f2515a-->
Bu nedenle yinelenen doğrusal dönüşümleri incelerken üç ayrı büyüklüğü birbirine karıştırmamak yararlıdır. *Spektral yarıçap*, sabit tek bir matrisin kuvvetlerinin asimptotik büyüme hızını verir. *Spektral norm*, alt çarpımsallık $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2\le\prod_t\|\mathbf{D}_t\|_2$ eşitsizliğini verdiğinden (örneğimizde $4\le 2\cdot 2$), değişen matrislerin her sonlu çarpımını sınırlar. Son olarak *en büyük Lyapunov üssü*,

<!--en:f2ae87c8-->
değişen matrislerin uzun bir çarpımı boyunca adım başına ortalama logaritmik büyüme hızını ölçer. Çarpanlar bağımsız ve özdeş dağılımlı rastgele matrisler olduğunda bu limit hafif koşullar altında bir olasılıkla var olur :cite:`Furstenberg.Kesten.1960`.

<!--en:fbe5d67d-->
Bir gradyan $\mu>0$ olan bir Jacobi matrisleri dizisi üzerinden geriye doğru geçtiğinde üstel olarak büyür ve patlar; $\mu<0$ olduğunda ise üstel olarak küçülür ve kaybolur :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`. Derin öğrenmedeki standart çözümlerin özdeğerleri değil normları ve Jacobi matrislerini hedef aldığına dikkat edin. Dik ilkleme :cite:`Saxe.McClelland.Ganguli.2014`, doğrusal bir yinelemenin her adımda her vektörün Öklid uzunluğunu koruması için dik bir ağırlık matrisi seçer ki bu $\rho=1$ koşulundan çok daha güçlü bir garantidir. Gradyan kırpma, geri yayılımdan hemen sonra gradyanın normuna üst sınır koyar. LSTM ve GRU gibi kapılı mimariler ise Jacobi matrislerinin kendisini değiştirerek seçilmiş yönlerin $1$ değerine yakın çarpanlarla içinden geçtiği yollar oluşturur (:numref:`subsec_bptt-gradient-pathologies`).

<!--en:3f1f985e-->
### İlklemede Rastgele Matrisler

<!--en:8c5e8c7e-->
Yeni ilklenmiş bir sinir ağının rastgele ağırlık matrisleri için spektral yarıçap ve spektral norm ne kadar büyüktür? Gerçel *Ginibre topluluğu* :cite:`Ginibre.1965` olarak bilinen, bağımsız standart Gauss elemanlarına sahip $n\times n$ boyutlu bir $\mathbf{A}$ matrisini ele alalım. $n\to\infty$ iken $1/\sqrt{n}$ ile yeniden ölçeklenen özdeğerler karmaşık düzlemdeki birim diskin üzerine birörnek yayılır. Bu, :citet:`Tao.Vu.2010` tarafından ortalaması $0$ ve varyansı $1$ olan bağımsız ve özdeş dağılımlı elemanlar için genel durumda ispatlanan *dairesel yasadır*. Dairesel yasa bize hemen hemen tüm özdeğerlerin nerede yaşadığını söyler, ancak tek başına birkaç başıboş aykırı değeri dışlamaz. Ayrı bir teorem hiçbir aykırı değerin birim çemberden kaçmadığını, dolayısıyla bir olasılıkla $\rho(\mathbf{A})/\sqrt{n}\to 1$ sağlandığını ortaya koyar :cite:`Geman.1986`.

<!--en:7a366850-->
Spektral norm oldukça farklı davranır: $\|\mathbf{A}\|_2/\sqrt{n}\to 2$ :cite:`Yin.Bai.Krishnaiah.1988`. Bu, $c=1$ en-boy oranında Marchenko-Pastur yasasının (:numref:`subsec_mdl-sample-covariance-mp`) özel bir durumudur: $\tfrac1n\mathbf{A}^\top\mathbf{A}$ matrisinin en büyük özdeğeri $(1+\sqrt{c})^2=4$ üst sınırına yakınsar ve $\|\mathbf{A}\|_2^2$ bu özdeğerin $n$ katından ibarettir. $n=1000$ değerinde bile tek bir rastgele çekiliş her iki asimptotik limitin hemen yanı başında oturur.

<!--en:aac88fc8-->
Büyük $n$ değerlerinde spektral yarıçap $\sqrt{n}$ değerinin yüzde birkaç yakınına düşerken en büyük germe $2\sqrt{n}$ yakınına yerleşir: rastgele bir Gauss matrisi belirli vektörleri özdeğerlerinin bekleteceğinin iki katı kadar gerer. Standart ilkleme şemaları rastgele ağırlıkları bambaşka bir nedenle $\sqrt{\textrm{fan-in}}$ değerine böler. Varyansı $1/n$ olan elemanlarla her sabit $\mathbf{x}$ vektörü için $\mathbb{E}\|\mathbf{A}\mathbf{x}\|^2=\|\mathbf{x}\|^2$ elde ederiz; böylece uzunluk kareleri ortalamada korunur. Spektral yarıçapın $1$ yakınında olması yalnızca bir yan etkidir ve :numref:`subsec_mdl-jacobian-products` kapsamında gösterildiği gibi farklı matrislerin çarpımını denetlemez. Şaşırtıcı biçimde, her bir çarpan uzunluk karesini ortalamada korusa bile tam bu ölçeklemeye sahip bağımsız matrislerin uzun bir çarpımı tipik bir vektörü *küçültür* ve $\mu<0$ verir. Bunun nedeni logaritmanın içbükeyliğidir: bir $\mathbf{x}$ birim vektörü için $\log\|\mathbf{A}\mathbf{x}\|^2$ beklentisi, $\|\mathbf{A}\mathbf{x}\|^2$ beklentisinin logaritmasının ($\log 1 = 0$ değerinin) kesin olarak altında kalır ve derin bir çarpım boyunca toplanan büyüklükler bu logaritmalardır (:exref:`ex_mdl-eigendecomposition-lyapunov-random-products` alıştırması).

<!--en:167805fb-->
Hem normal olmayan $\mathbf{M}$ matrisi hem de rastgele Gauss matrisi aynı sonuca işaret eder: özdeğerler bir matrisin sonlu sayıda adımda vektörleri ne kadar gerdiği hakkında çok az şey söyler ve dikdörtgen matrisler için özdeğerler var bile değildir. Herhangi bir şekildeki herhangi bir matris için germeyi doğrudan ölçmek üzere bir sonraki adımda :numref:`sec_mdl-svd-low-rank` kapsamındaki tekil değerlere yöneliyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:3e86da7d-->
Bir matrisi çarpanlarına ayırmadan bile Gershgorin diskleri özdeğerlerin yerini doğrudan elemanlardan belirler ve PageRank'in arkasındaki mekanizma olan kuvvet yinelemesi baskın özçifti $|\lambda_2/\lambda_1|$ geometrik hızıyla çıkarır. $\rho(\mathbf{A})$ spektral yarıçapı yalnızca sabit tek bir matrisin kuvvetlerinin uzun vadeli hızını yönetir, fazlasını değil: normal olmayan bir matris sönümlenmeden önce çarpıcı biçimde büyüyebilir ve tekil çarpanların özdeğerleri değişen matrislerin çarpımı hakkında hiçbir şey ortaya koymaz. Değişen dönüşümlerin çarpımları için spektral norm sonlu adımları sınırlar, en büyük Lyapunov üssü ise ortalama uzun vadeli hızı verir. İlkleme sırasındaki rastgele bir $n\times n$ Gauss matrisi özdeğerler ile germe arasındaki farkı somutlaştırır: spektral yarıçapı $\sqrt{n}$ değerine yakınken spektral normu $2\sqrt{n}$ değerine yakındır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:360736b9-->
1. **Spektral yarıçap ve normlar.** Spektral yarıçap bir matrisin her kuvvetini alttan sınırlar; normal matrisler için üstten de sınırlar.
    1. Her kare $\mathbf{A}$ matrisi ve her $k\ge1$ için $\rho(\mathbf{A})\le\|\mathbf{A}^k\|_2^{1/k}$ olduğunu gösterin.
    1. :eqref:`eq_mdl-normal-power-norm` zinciri iki gerçeği ispatsız kullanır. Her üniter $\mathbf{U}$ ve her kare $\mathbf{X}$ için $\|\mathbf{U}\mathbf{X}\mathbf{U}^*\|_2=\|\mathbf{X}\|_2$ olduğunu ve bir köşegen matrisin spektral normunun köşegen elemanlarının en büyük modülüne eşit olduğunu gösterin.
    1. :eqref:`eq_mdl-normal-power-norm` ifadesinin tersinin geçerli olmadığını gösterin: normal olmayan ancak her $k\ge1$ için $\|\mathbf{A}^k\|_2=\rho(\mathbf{A})^k$ koşulunu sağlayan $3\times3$ boyutlu bir matris bulun.
    1. Verilen bir $t>0$ için spektral yarıçapı $1/2$ ve $\|\mathbf{A}\|_2>t$ olan köşegenleştirilebilir bir $2\times2$ matris oluşturun.
   :exlabel:`ex_mdl-eigendecomposition-spectral-radius-norms`

<!--en:97b33b61-->
1. [code] **Kuvvet yinelemesi yakınsama hızları.** $\mathbf{S}$, :numref:`fig_mdl-la-power-iter` içindeki matris olsun.
    1. :eqref:`eq_mdl-power-iter` uyarınca yineleme ile $\mathbf{v}_1$ arasındaki yön sapması $|\lambda_2/\lambda_1|=1/3$ hızıyla sönümlenir. Kaç yineleme bu sapmayı $100$ çarpanıyla azaltır?
    1. $\mathbf{A}$, $\lambda_1$ özdeğerine karşılık $\mathbf{v}_1$ birim özvektörüne sahip simetrik bir matris olsun ve $\mathbf{v}_1$ vektörüne dik bir $\mathbf{u}$ birim vektörü için $\mathbf{x}=\mathbf{v}_1+\delta\mathbf{u}$ tanımlansın. :numref:`subsec_mdl-rayleigh` kapsamındaki Rayleigh bölümünün, $\delta$ cinsinden doğrusal hiçbir terim içermeksizin $R(\mathbf{x})-\lambda_1=O(\delta^2)$ koşulunu sağladığını gösterin. Öyleyse kuvvet yinelemesi yinelemelerinin Rayleigh bölümü $\lambda_1$ değerine hangi hızla yaklaşır? Bu sav $\mathbf A$ matrisinin simetrik olmasını nerede kullanır?
    1. :numref:`fig_mdl-la-power-iter` deneyini, $\mathbf S$ ile aynı özvektörlere ve 1.1 ile 0.9 özdeğerlerine sahip $\left(\begin{smallmatrix}1&0.1\\0.1&1\end{smallmatrix}\right)$ matrisi için rastgele bir başlangıçtan tekrarlayın. 30 adım boyunca $\mathbf v_1$ ile yapılan açının sinüsünü ve Rayleigh bölümünün hatasını logaritmik ölçekte çizin. Her iki eğimi ve her bir hatanın 100 çarpanıyla küçülmesi için gereken adım sayısını öngörün ve bu matrisin neden $\mathbf S$ matrisinden çok daha yavaş yakınsadığını açıklayın.
   :exlabel:`ex_mdl-eigendecomposition-power-iteration-rates`

<!--en:0a32180b-->
1. [code] **Sözde spektrumlar ve geçici büyüme.** ● :numref:`subsec_mdl-transient-growth` kapsamında olduğu gibi $\mathbf{M}$, :eqref:`eq_mdl-nonnormal-example` içindeki normal olmayan matris ve $\boldsymbol\Lambda=\operatorname{diag}(0.9,0.8)$ aynı özdeğerlere sahip normal matris olsun.
    1. :eqref:`eq_mdl-pseudospectrum` içindeki iki kümenin eşitliğini ispatlayın. Önce $\sigma_{\min}(\mathbf X)=\min_{\|\mathbf x\|=1}\|\mathbf X\mathbf x\|$ olmak üzere $\|(z\mathbf I-\mathbf A)^{-1}\|_2=1/\sigma_{\min}(z\mathbf I-\mathbf A)$ olduğunu gösterin. Bir kapsama yönü için $\sigma=\sigma_{\min}(z\mathbf I-\mathbf A)$ ve $(z\mathbf{I}-\mathbf{A})\mathbf{v}=\sigma\mathbf{u}$ koşulunu sağlayan $\mathbf u$, $\mathbf v$ birim vektörlerini alın ve $z$ sayısının $\mathbf{A}+\sigma\mathbf{u}\mathbf{v}^*$ matrisinin bir özdeğeri olduğunu gösterin. Diğer yön için $\mathbf A+\mathbf E$ matrisinin bir $\mathbf x$ özvektörüne $(z\mathbf I-\mathbf A)\mathbf x=\mathbf E\mathbf x$ bağıntısını uygulayın. :numref:`subsec_mdl-pseudospectra` içinde yazdırılan rezolvent normlarını kullanarak ne kadar büyük bir bozulmanın $z=1$ sayısını bozulmuş bir $\mathbf{M}$ matrisinin özdeğeri yaptığını ve $\boldsymbol\Lambda$ için ne kadar büyüklük gerektiğini bulun.
    1. Tüm $k\ge0$ için $\|\mathbf{A}^k\|_2\le K_0$ olduğunu varsayın. $|z|>1$ için $\sum_{k\ge0}\mathbf{A}^k/z^{k+1}$ serisinin $(z\mathbf{I}-\mathbf{A})^{-1}$ matrisine yakınsadığını gösterin ve buradan şu sonuca varın:

       $$
       \sup_{k\ge0}\|\mathbf{A}^k\|_2\;\ge\;K(\mathbf{A})=\sup_{|z|>1}\,(|z|-1)\,\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2 .
       $$

       $K(\mathbf{A})$ büyüklüğüne Kreiss sabiti denir. Sınırı sözde spektrumlar cinsinden yeniden ifade edin: $\Lambda_\varepsilon(\mathbf{A})$ birim çemberin dışında $\delta$ uzaklığında bir nokta içeriyorsa $\mathbf{A}$ matrisinin bir kuvveti en az ne kadar büyük olmalıdır?
    1. $|z|>1$ koşulunu sağlayan $z$ noktalarından oluşan bir ızgara üzerinde $K(\mathbf{M})$ değerini sayısal olarak hesaplayın ve :numref:`subsec_mdl-transient-growth` içinde yazdırılan en büyük $\|\mathbf{M}^k\|_2$ değeriyle karşılaştırın. $K(\boldsymbol\Lambda)$ değerini elle bulun.
   :exlabel:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`

<!--en:3196912e-->
1. [code] **PageRank'te sönümleme.** ● $\mathbf{P}$ sütun-stokastik bir $n\times n$ matris ve $0<\alpha<1$ olmak üzere $\mathbf{G}=\alpha\mathbf{P}+(1-\alpha)\tfrac1n\mathbf{1}\mathbf{1}^\top$, :numref:`subsec_mdl-pagerank` kapsamındaki sönümlü matris olsun.
    1. $\mathbf{P}\mathbf{x}=\lambda\mathbf{x}$ olsun. $\lambda\neq1$ olduğunda $\mathbf{1}^\top\mathbf{x}=0$ olduğunu ve $\mathbf{1}^\top\mathbf{x}=0$ olduğunda $\mathbf{G}\mathbf{x}=\alpha\lambda\mathbf{x}$ sağlandığını gösterin.
    1. Bağlantılar kopuk ceplere ayrıldığında olduğu gibi $\mathbf{P}$ matrisinin $1$ özdeğeri katlı olabilir. Sütun-stokastik her $\mathbf P$ matrisinin 1 özdeğeri için negatif olmayan bir özvektöre (durağan bir dağılıma) sahip olduğunu kullanabilirsiniz. Bu özuzayın $\mathbf{1}^\top\mathbf{x}=0$ koşulunu sağlayan $\mathbf{x}$ vektörlerinin özuzaydan bir eksik boyutlu bir alt uzay oluşturduğunu gösterin. Köşegenleştirilebilir $\mathbf{P}$ için $\mathbf{G}$ özdeğerlerinin $1$ ve $\alpha\lambda_2(\mathbf{P}),\ldots,\alpha\lambda_n(\mathbf{P})$ olduğu, bunun da :citet:`Haveliwala.Kamvar.2003` çalışmasındaki $|\lambda_2(\mathbf{G})|\le\alpha$ sınırını verdiği sonucuna varın.
    1. Dört sayfa bir döngü içinde birbirine bağlanıyor: $1\to2\to3\to4\to1$. Bağlantı matrisleri $\mathbf{P}$ için özdeğerleri bulun. $1$. sayfadan başlatılan sönümsüz kuvvet yinelemesi neden asla yakınsamaz?
    1. $\alpha=0.85$ ve (c) şıkkındaki döngüyle $1$. sayfadan başlayarak $\mathbf{G}$ üzerinde kuvvet yinelemesini çalıştırın ve durağan dağılıma olan $\ell_1$ uzaklığı $10^{-8}$ altına düşene kadar geçen yineleme sayısını bulun. Sonucu (b) şıkkındaki $0.85^k\le10^{-8}$ öngörüsüyle karşılaştırın.
    1. :numref:`subsec_mdl-pagerank` içindeki üç sayfalı örnek üzerinde $\mathbf G$ özdeğerlerinin, 1 özdeğeri dışında $\mathbf P$ özdeğerlerinin $\alpha$ katı olduğunu ve durağan dağılımın $(0.3,0.4,0.3)$ noktasından yaklaşık $(0.303,0.394,0.303)$ noktasına kaydığını sayısal olarak kontrol edin. Sönümleme dağılımı neden birörnek dağılıma doğru yaklaştırır?
   :exlabel:`ex_mdl-eigendecomposition-pagerank-damping`

<!--en:693ae722-->
1. [code] **Rastgele çarpımların Lyapunov üsleri.** ●● Girdi-yelpazesi ilklemesindeki derin bir ağın Jacobi matrislerinin doğrusal bir modeli olarak $\mathbf{D}_1,\mathbf{D}_2,\ldots$ bağımsız $\mathcal{N}(0,1/n)$ elemanlarına sahip bağımsız $n\times n$ matrisler ve $\mathbf{x}_0$ bir birim vektör olsun. :numref:`subsec_mdl-random-matrices` uyarınca büyük $n$ için her çarpanın spektral yarıçapı $1$ değerine yakındır. :numref:`subsec_mdl-jacobian-products` çarpımın büyümesini, Furstenberg ve Kesten teoremi gereği bir olasılıkla var olan şu en büyük Lyapunov üssüyle özetler:

   $$
   \mu=\lim_{T\to\infty}\frac1T\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|,
   $$

   bu limit adım başına ortalama üstel hızı belirler.
    1. Her sabit $\mathbf{x}$ için $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2=\|\mathbf{x}\|^2$ olduğunu, dolayısıyla bu ölçeklemenin norm karelerini ortalamada koruduğunu gösterin.
    1. $\mathbf{x}_t=\mathbf{D}_t\cdots\mathbf{D}_1\mathbf{x}_0$ yinelemeleri için $\mathbf{u}_0=\mathbf{x}_0$ ve $\mathbf{u}_t=\mathbf{x}_t/\|\mathbf{x}_t\|$ olsun. $\mathbf{D}_1,\ldots,\mathbf{D}_{t-1}$ verildiğinde $n\|\mathbf{D}_t\mathbf{u}_{t-1}\|^2$ büyüklüğünün dağılımı nedir? Yanıtı kullanarak $\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ ifadesini bağımsız terimlerin bir toplamı olarak yazın. $\psi$ digamma fonksiyonu olmak üzere $\mathbb{E}\log\chi^2_n=\psi(n/2)+\log2$ bağıntısıyla :citet:`Cohen.Newman.1984` çalışmasındaki şu kapalı biçimi türetin:

       $$
       \mu=\tfrac12\bigl(\psi(n/2)+\log2-\log n\bigr).
       $$

    1. (a) şıkkı geçerli olmasına karşın her $n$ için $\mu<0$ olduğunu gösterin. $\gamma_{\textrm{E}}\approx0.5772$ Euler sabitiyle $\psi(1/2)=-\gamma_{\textrm{E}}-2\log2$ eşitliğini kullanarak $n=1$ için $\mu$ değerini kapalı biçimde hesaplayın. $\psi(x)=\log x-\tfrac1{2x}+O(x^{-2})$ açılımını kullanarak büyük $n$ için $\mu\approx-1/(2n)$ olduğunu gösterin.
    1. $n\in\{1,2,5,50\}$ için yeniden normalleştirmeyle $T=10^4$ adımı benzetimle çalıştırın ve ölçülen üssü (b) şıkkıyla, ayrıca tekil çarpanların spektral yarıçapının ve en büyük tekil değerinin logaritmalarıyla karşılaştırın. Bu ilklemede genişliği $50$ ve derinliği $100$ olan doğrusal bir ağda tipik bir girdi hangi çarpanla küçülür? Bu karşılaştırma :numref:`subsec_mdl-jacobian-products` içindeki üç büyüklük hakkında ne söyler?
   :exlabel:`ex_mdl-eigendecomposition-lyapunov-random-products`

<!--en:fb71d175-->
[Tartışmalar](https://d2l.discourse.group/t/36876)

<!--en:6a644630-->
Uygulamada spektrumlar<br>**Gershgorin diskleri · kuvvet yinelemesi ve PageRank · normal olmayan geçici büyüme · Jacobi çarpımları · rastgele matrisler**

<!--en:363792c5-->
::: {.slide title="Milyar Satırlı Matrisler ve Yanıltıcı Özdeğerler"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:02f75663-->
- **Ölçek $O(n^3)$ çarpanlara ayırmayı yasaklar:** Web veya LLM ölçeğinde yalnızca $\mathbf{A}\mathbf{v}$ matris-vektör çarpımları karşılanabilir maliyettedir.

<!--en:faea6a4b-->
- **Sonlu adımda geçici büyüme:** Tüm $|\lambda_i| < 1$ olduğunda bile normal olmayan $\|\mathbf{M}^k\|_2$ kuvvetleri sönümlenmeden önce on kat şişebilir.

<!--en:5518b10c-->
- **Değişen BPTT Jacobi matrisleri:** Yinelemeli geri yayılım, tekil özdeğerlerin hiçbir şey vaat etmediği $T$ farklı $\mathbf{D}_1^\top\cdots\mathbf{D}_T^\top$ matrisini çarpar.

<!--en:75657658-->
::: {.slide title="Gershgorin Diskleri Elemanlardan Özdeğerleri Sınırlar"}

<!--en:f76e120b-->
[Özdeğerlerin Yerini Belirleme]{.kicker}

<!--en:debe8bad-->
- **Satır toplamı diskleri:** $\mathbf{A}$ matrisinin her $i$ satırı için merkezi $a_{ii}$ ve yarıçapı $r_i = \sum_{j \neq i} |a_{ij}|$ olan $\mathcal{D}_i$ diskini tanımlayın.

<!--en:3b253ada-->
- **Üç satırlık ispat:** $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ ve $|v_i| = \max_j |v_j| > 0$ ise $i$. satır $(\lambda - a_{ii})v_i = \sum_{j \neq i} a_{ij}v_j$ verir; dolayısıyla:
  $$|\lambda - a_{ii}| \le \sum_{j \neq i} |a_{ij}|\,\frac{|v_j|}{|v_i|} \le r_i$$

<!--en:4068d52a-->
- **Bağlantılı bileşenler ve köşegen baskınlığı:** $m$ diskin ayrık bir birleşimi $m$ özdeğeri hapseder; tüm $i$ için $a_{ii} > r_i$ ise $0 \notin \bigcup_i \mathcal{D}_i$ olduğundan $\mathbf{A}$ tersinirdir (ve simetrik ise pozitif tanımlıdır).

<!--en:6b25c62d-->
::: {.slide title="3×3 Bir Matris Üzerinde Gershgorin Disklerini Doğrulama"}

<!--en:f76e120b-2-->
[Özdeğerlerin Yerini Belirleme]{.kicker}

<!--en:2d7278cd-->
$\mathbf{A} = \left(\begin{smallmatrix}4&1&0\\-1&4&0.5\\0.5&0&1\end{smallmatrix}\right)$ için $4$ çevresindeki örtüşen iki disk $3.99 \pm 0.96i$ karmaşık çiftini, $1$ çevresindeki yalıtılmış disk ise $1.03$ değerini hapseder:

<!--en:21d294f6-->
**Sıkılığa yakınlık:** Karmaşık özdeğerler $4$ merkezinden $0.96$ uzaklıkta oturur ve ilk diskin $1$ yarıçaplı sınırına neredeyse değer.

<!--en:94379014-->
::: {.slide title="Kuvvet Yinelemesi Baskın Özçifti Çıkarır"}

<!--en:69eb0e75-->
[Büyük Ölçekte Özdeğer Hesabı]{.kicker}

<!--en:6d55e295-->
- **Tekrarlı çarpma ve normalleştirme:** $|\lambda_1| > |\lambda_2| \ge \cdots \ge |\lambda_n|$ olduğunda ve $\mathbf{v}_0 = \sum_i c_i\mathbf{v}_i$ içinde $c_1 \neq 0$ bulunduğunda $\lambda_1^k$ çarpanını dışarı almak şunu verir:
  $$\mathbf{A}^k\mathbf{v}_0 = \lambda_1^k\Bigl(c_1\mathbf{v}_1 + \sum_{i \ge 2} c_i\Bigl(\frac{\lambda_i}{\lambda_1}\Bigr)^k \mathbf{v}_i\Bigr)$$

<!--en:905f40ba-->
- **Doğrusal yön hızı ($|\lambda_2/\lambda_1|^k$):** $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|$ normalleştirmesi, $\mathbf{v}_k$ vektörünü $|\lambda_2/\lambda_1|$ geometrik hızıyla $\mathbf{v}_1$ yönüne hizalar ($\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ üzerinde adım başına $1/3$).

<!--en:9d267347-->
- **Karesel Rayleigh hızı ($|\lambda_2/\lambda_1|^{2k}$):** Simetrik $\mathbf{A}$ için dik özvektörler, $\delta$ büyüklüğündeki bir açı hatasının $R(\mathbf{v}_k)$ değerini yalnızca $O(\delta^2)$ kadar kaydırmasını sağlar ($\mathbf{S}$ üzerinde adım başına $1/9$).

<!--en:d9168e09-->
::: {.slide title="Kodda Kuvvet Yinelemesi ve Başarısız Olduğu Durumlar"}

<!--en:9a5869a5-->
[Kuvvet Yinelemesi]{.kicker}

<!--en:0617b8d9-->
Pozitif bir $5 \times 5$ matris üzerinde 200 kuvvet yinelemesi adımı $|\lambda_1|$ değerini 10 ondalık basamağa kadar geri elde ederken, en üstte karmaşık eşlenik çifte sahip matrisler yön olarak asla sabitlenmez:

<!--en:2c28ae53-->
**Pozitif ve Gauss matrisleri:** Rastgele $10{,}000$ adet $5 \times 5$ çekiliş boyunca birörnek pozitif matrisler zamanın $100\%$ oranında gerçel kesin baskın bir özdeğere sahipken (aralık oranı $0.14$–$0.37$), standart Gauss matrisleri yaklaşık $\sim 40\%$ oranında karmaşık bir baskın çifte sahip olur ve norm oranının sonsuza dek salınmasına yol açar.

<!--en:27aac536-->
::: {.slide title="PageRank ve Perron-Frobenius Teoremi"}

<!--en:4c92166b-->
[Web Ölçeğinde Özvektörler]{.kicker}

<!--en:e579a3e5-->
- **Perron-Frobenius:** Kesin pozitif her matris, pozitif bir özvektöre karşılık gelen tek, gerçel ve kesin baskın bir $\lambda_1 = \rho(\mathbf{A})$ özdeğerine sahiptir.

<!--en:00a3ec43-->
- **Sönümlü Google matrisi ($\alpha = 0.85$):** Sütun-stokastik $\mathbf{P}$ matrisini birörnek ışınlanmayla $\mathbf{G} = \alpha\mathbf{P} + (1-\alpha)\tfrac{1}{n}\mathbf{1}\mathbf{1}^\top$ biçiminde karıştırmak çıkmaz sokakları ve döngüleri kırarak $|\lambda_2(\mathbf{G})| \le 0.85$ sınırını koyar.

<!--en:a0b7fd87-->
- **Seyrek tarama:** $\mathbf{G}\mathbf{p} = \alpha\mathbf{P}\mathbf{p} + \tfrac{1-\alpha}{n}\mathbf{1}$ çarpımını $O(\text{edges})$ sürede hesaplar.

<!--en:a9f1a7cf-->
::: {.slide title="Spektral Yarıçap Yalnızca Uzak Limiti Yönetir"}

<!--en:9248b6ab-->
[Yineleme ve Kararlılık]{.kicker}

<!--en:4888cdff-->
- **Gelfand formülü:** $\rho(\mathbf{A}) = \max_i |\lambda_i| = \lim_{k\to\infty} \|\mathbf{A}^k\|^{1/k}$ yalnızca $k \to \infty$ asimptotik hızını belirler.

<!--en:235ccd88-->
- **Sonlu $k$ değerinde $\rho \le 1$ neden yetmez:** $\mathbf{T}$ kesmesi $\rho = 1$ değerine sahiptir ancak $\|\mathbf{T}^k\|_2 \sim k \to \infty$ olur; $\mathbf{J}_2(0.99)$ ise $\rho = 0.99 < 1$ değerine sahip olmasına rağmen $k = 100$ adımında $37$ düzeyine tırmanır.

<!--en:614a4031-->
::: {.slide title="Normal Matrisler ve Normal Olmayan Büyütme"}

<!--en:77049e3b-->
[Normal ve Normal Olmayan Dönüşümler]{.kicker}

<!--en:1f9bb4bd-->
- **Normal ($\mathbf{A}^\top\mathbf{A} = \mathbf{A}\mathbf{A}^\top$):** Üniter özbaz $\mathbf{A} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$, her $k$ adımında $\|\mathbf{A}^k\|_2 = \rho(\mathbf{A})^k$ eşitliğini garanti eder.

<!--en:9f12ec49-->
- **Normal olmayan sınır:** Özvektörler dik olmadığında $\|\mathbf{A}^k\|_2 \le \kappa_2(\mathbf{V})\rho(\mathbf{A})^k$ eşitsizliği geçerlidir.

<!--en:35e37ed0-->
- **Çözülen sadeleşme:** Neredeyse paralel özvektörler ($\kappa_2(\mathbf{V}) \gg 1$), $k = 0$ anında birbirini götüren devasa bileşenlerin sonlu $k$ adımlarında ayrışmasına yol açar.

<!--en:6118cb1f-->
::: {.slide title="Neredeyse Paralel Özvektörlerden Kaynaklanan Geçici Büyüme"}

<!--en:dbba610a-->
[Normal Olmayan Dinamikler]{.kicker}

<!--en:ee57fef8-->
- **Birim diskin içinde ayrık özdeğerler:** $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ matrisinin $\lambda_1 = 0.9$ ve $\lambda_2 = 0.8$ özdeğerleri ile aralarında yalnızca $1.4^\circ$ açı bulunan $\mathbf{v}_1 = (1, 0)$ ve $\mathbf{v}_2 = (-40, 1)$ özvektörleri vardır.

<!--en:8e39f269-->
- **Çözülen sadeleşme:** $\mathbf{e}_2 = (0, 1) = 40\mathbf{v}_1 + \mathbf{v}_2$ yazmak şu ifadeyi verir:
  $$\mathbf{M}^k\mathbf{e}_2 = \begin{bmatrix}40(0.9^k - 0.8^k) \\ 0.8^k\end{bmatrix}$$

<!--en:47f4a7ef-->
- **$k = 6$ adımında on kat tepe:** $0.8^k$ terimi $0.9^k$ teriminden daha hızlı sönümlendiği için fark sönümlenmeden önce $\|\mathbf{M}^6\|_2 \approx 10.8$ değerinde tepe yapar.

<!--en:8a6d6298-->
::: {.slide title="Kodda Normal Olmayan M ile Normal Λ Karşılaştırması"}

<!--en:dbba610a-2-->
[Normal Olmayan Dinamikler]{.kicker}

<!--en:5172015d-->
$\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ ve $\boldsymbol{\Lambda} = \operatorname{diag}(0.9, 0.8)$ bire bir aynı özdeğerleri paylaşsa da $\boldsymbol{\Lambda}^k$ daha 1. adımdan itibaren monoton biçimde daralırken $\mathbf{M}^k$ on kat büyütme yapar:

<!--en:5b4b919d-->
::: {.slide title="Sözde Spektrumlar ve Özdeğer Duyarlılığı"}

<!--en:f3abd0d1-->
[Normal Olmama Tanıları]{.kicker}

<!--en:39d21b5e-->
- **$\varepsilon$-sözde spektrum $\Lambda_\varepsilon(\mathbf{A})$:** Bir $\|\mathbf{E}\|_2 \le \varepsilon$ bozulması için $\mathbf{A} + \mathbf{E}$ matrisinin özdeğeri olan, eşdeğer olarak rezolvent normunun şu koşulu sağladığı tüm $z \in \mathbb{C}$ sayılarının kümesi:
  $$\|(z\mathbf{I} - \mathbf{A})^{-1}\|_2 \ge \frac{1}{\varepsilon}$$

<!--en:cb394462-->
- **Normal diskler ve normal olmayan şişkinlik:** $z = 1$ noktasında $\|(\mathbf{I} - \boldsymbol{\Lambda})^{-1}\|_2 = 1/(1 - 0.9) = 10$ iken $\|(\mathbf{I} - \mathbf{M})^{-1}\|_2 = 200.3$ olur: $\varepsilon \approx 0.005$ büyüklüğündeki küçücük bir bozulma bile $\mathbf{M}$ matrisinin bir özdeğerini birim çember üzerine iter.

<!--en:0c305e28-->
::: {.slide title="Yinelemeli Ağlarda Değişen Jacobi Matrislerinin Çarpımları"}

<!--en:6e8ced2d-->
[Zamana Yayılı Geri Yayılım]{.kicker}

<!--en:c6bc1682-->
- **BPTT içinde değişen Jacobi matrisleri:** Geri yayılım, adım başına $T$ farklı matrisi çarpar: $\nabla_{\mathbf{h}_0}\mathcal{L} = \mathbf{D}_1^\top\mathbf{D}_2^\top\cdots\mathbf{D}_T^\top\nabla_{\mathbf{h}_T}\mathcal{L}$.

<!--en:51a52ce8-->
- **Sıfır spektral yarıçap yine de patlayabilir:** Nilpotent $\mathbf{D}_1 = \left(\begin{smallmatrix}0&2\\0&0\end{smallmatrix}\right)$ ve $\mathbf{D}_2 = \left(\begin{smallmatrix}0&0\\2&0\end{smallmatrix}\right)$ matrislerinin ikisi de $\rho = 0$ değerine sahiptir; ancak $\mathbf{D}_2\mathbf{D}_1 = \operatorname{diag}(0, 4)$ çarpımının spektral yarıçapı $\rho = 4$ olup $4^{T/2}$ hızıyla patlar.

<!--en:2a03068a-->
::: {.slide title="Yinelenen Doğrusal Dönüşümler İçin Üç Büyüklük"}

<!--en:b054dd38-->
[Kararlılık Hiyerarşisi]{.kicker}

<!--en:0dd4b945-->
- **Spektral yarıçap $\rho(\mathbf{A})$:** *Sabit tek bir* matrisin kuvvetlerinin $k \to \infty$ asimptotik büyüme hızı.

<!--en:f330e47e-->
- **Spektral norm $\|\mathbf{A}\|_2 = \sigma_1$:** En kötü durum 1 adımlık germe; $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2 \le \prod_t \|\mathbf{D}_t\|_2$ ile sonlu çarpımları sınırlar.

<!--en:362b268a-->
- **En büyük Lyapunov üssü $\mu$:** Değişen matrislerin uzun vadeli $\lim_{T\to\infty}\frac{1}{T}\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ üstel büyüme hızı.

<!--en:5fd65042-->
::: {.slide title="İlklemede Rastgele Ağırlık Matrisleri"}

<!--en:35911c1c-->
[Rastgele Matris Kuramı]{.kicker}

<!--en:40ce8d1d-->
- **Dairesel yasa ve $2\times$ germe:** $n \times n$ boyutlu bir Gauss matrisinde $\rho(\mathbf{A}) \approx \sqrt{n}$ iken en büyük germe $\|\mathbf{A}\|_2 \approx 2\sqrt{n}$ düzeyindedir.

<!--en:bcc5f510-->
- **Derin çarpım paradoksu ($\mu < 0$):** $\mathcal{N}(0, 1/n)$ girdi-yelpazesi ölçeklemesi $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2 = \|\mathbf{x}\|^2$ beklentisini korur, ancak $\log$ fonksiyonunun içbükeyliği derin çarpımların $\mu \approx -1/(2n)$ hızıyla küçülmesine neden olur.

<!--en:7f1e7b86-->
::: {.slide title="Derin Öğrenme Bir Sonraki Adımda Neden Tekil Değerlere Gereksinim Duyar?"}

<!--en:fc9c4e1c-->
[SVD'ye Köprü]{.kicker}

<!--en:5718d64b-->
- **Özdeğerlerin dolduramadığı dört boşluk:** Dikdörtgen katmanlar ($m \neq n$), kusurlu kesme dönüşümleri, normal olmayan geçici büyüme ve rastgele Gauss ağırlıklarındaki $2\times$ germe farkı.

<!--en:1a3806a6-->
- **SVD çözümü (§{sec_mdl-svd-low-rank}):** Ayrı ortonormal girdi ($\mathbf{V}$) ve çıktı ($\mathbf{U}$) bazları, *her* matrisi negatif olmayan $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$ germelerine ayrıştırır.

<!--en:c1b2f971-->
::: {.slide title="Kavram Kontrolü: Diskler, Kuvvet Yinelemesi ve Kararlılık"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:548ea2c8-->
1. **Gershgorin tersinirliği:** Determinantını hesaplamadan $\mathbf{A} = \left(\begin{smallmatrix}5&-1&1\\2&6&-1\\0&1&4\end{smallmatrix}\right)$ matrisinin tersinirliğinin neden garanti altında olduğunu bir bakışta açıklamak için Gershgorin disklerini kullanın.

<!--en:492f2992-->
2. **Kuvvet yinelemesi hızı:** Özdeğerleri $\lambda_1 = 3$ ve $\lambda_2 = 1$ olan simetrik $\mathbf{S}$ matrisi için $3 - R(\mathbf{v}_k)$ Rayleigh bölümü hatası her kuvvet yinelemesi adımında hangi çarpanla küçülür?

<!--en:a6dbd879-->
3. **Spektral yarıçap ve norm:** $\rho(\mathbf{A}) \le 1$ koşulu tüm $k \ge 1$ için $\|\mathbf{A}^k\|_2$ normunun sınırlı kalmasını garanti eder mi? $2 \times 2$ boyutlu bir karşı örnek verin.

<!--en:32f0878e-->
**Yanıtlar:**
**1.** Üç satır diskinin merkezleri $5, 6, 4$ ve yarıçapları $2, 3, 1$ değerindedir; her satırda $a_{ii} > r_i$ olduğundan tüm diskler kesin olarak $\operatorname{Re}(z) \ge 3 > 0$ bölgesinde yer alır; dolayısıyla $0$ bir özdeğer olamaz ve $\mathbf{A}$ tersinirdir.
**2.** Yön hatası adım başına $|\lambda_2/\lambda_1| = 1/3$ oranında küçülürken, Rayleigh bölümü hatası adım başına $(1/3)^2 = 1/9$ karesel hızıyla küçülür.
**3.** Hayır: kusurlu $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ kesmesi $\rho(\mathbf{T}) = 1$ değerine sahiptir, ancak $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ kuvvetleri için $\|\mathbf{T}^k\|_2 \sim k \to \infty$ olur.

<!--en:00ace665-->
::: {.slide title="Özet: Uygulamada Spektrumlar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:e125323f-->
- **Özdeğerlerin yerini belirleme ve çıkarma:** Gershgorin diskleri spektrumları $O(n^2)$ sürede sınırlar, kuvvet yinelemesi $|\lambda_2/\lambda_1|^k$ hızıyla yakınsar ve PageRank sönümlemesi $|\lambda_2(\mathbf{G})| \le 0.85$ üst sınırını koyar.

<!--en:abed2638-->
- **Özdeğerlerin ötesinde kararlılık:** Normal olmayan matrisler $\kappa_2(\mathbf{V})\rho(\mathbf{A})^k$ düzeyine kadar büyür, değişen BPTT Jacobi matrisleri spektral normlar ve kapılar gerektirir, Gauss matrisleri ise $2\sqrt{n}$ çarpanıyla germe yapar.
