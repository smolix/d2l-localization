<!--en:21ed8922-->
# Dikkatin Maliyeti

<!--en:16f930dc-->
Uzun bağlamlı dil modelleri tek bir geçişte on binlerce veya yüz binlerce belirteci işler. Yoğun özdikkat her konum çifti için bir puan hesapladığından hem aritmetik maliyeti hem de naif bellek ayak izi $n$ dizi uzunluğuyla karesel olarak büyür. $n = 8{,}192$ uzunluğunda tek bir baş $6.7 \times 10^7$ sorgu-anahtar çiftini değerlendirir (float32 biçiminde 256 MiB).

<!--en:c0082157-->
Birkaç yıl boyunca $O(n^2)$ belleğin kesin dikkatin kaçınılmaz bir bedeli olduğu yaygın biçimde varsayıldı. Ardından :citet:`Rabe.Staats.2021`, :citet:`Milakov.Gimelshein.2018` tarafından önerilen *çevrim içi softmax* algoritması üzerine inşa ederek kesin dikkatin hiçbir zaman $n \times n$ boyutlu puan matrisini bellekte açıkça oluşturmayı gerektirmediğini gösterdi; *FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` ise döşenmiş çevrim içi softmax yöntemini hem naif dikkatten daha hızlı çalışan hem de bellekte doğrusal ölçeklenen G/Ç duyarlı bir GPU çekirdeğine dönüştürdü.

<!--en:48391ea4-->
Bu bölüm yoğun dikkatin FLOP ve bellek maliyetini sayar, bunları bir GPU üzerinde ölçer, blok bazlı çevrim içi softmax yöntemini türetir ve parçalı bir gerçekleştirim ile kaynaştırılmış FlashAttention çekirdeklerini naif matris oluşturmayla karşılaştırır.

<!--en:7029e66f-->
## Karesel Zaman ve Bellek

<!--en:6450278a-->
### FLOP Sayımı

<!--en:dfc24cb3-->
$n$ belirteç üzerinde her biri $d_h = d/H$ genişliğinde $H$ başa sahip, toplam genişliği $d$ olan çok başlı bir özdikkat katmanı için çok başlı karmaşıklık sayımı (:numref:`sec_multihead-attention`) satır bazlı softmax işlemiyle birleştirildiğinde şu sonucu verir:

<!--en:9cb0e42f-->
Karesel $4n^2 d$ terimi ($H$ baş boyunca $\mathbf{Q}\mathbf{K}^\top$ için $2n^2 d_h$ ve $\mathbf{A}\mathbf{V}$ için $2n^2 d_h$), $n > 2d$ olur olmaz doğrusal $8nd^2$ izdüşüm terimini geride bırakır. GPT-2 small ($d = 768$, $n =
1{,}024$) için hâlâ izdüşümler baskındır; ancak $n = 131{,}072$ uzunluğunda $d = 4{,}096$ genişlikli bir modelde $n / (2d) = 16$ olur; yani puanlama ve karıştırma dikkat izdüşümlerinin $16\times$ katı kadar (ve :numref:`chap_transformers` içindeki ileri beslemeli ağ eklendiğinde blok kesişim noktası $n \approx 6d$ düzeyine kaydığından tüm Transformer bloğunun kabaca $5\times$ katı kadar) FLOP gerektirir.

<!--en:48a706c9-->
### Bellek Sayımı

<!--en:edae7f4e-->
Uzun bağlamlarda bellek çoğu zaman aritmetikten önce darboğaz haline gelir. Naif bir gerçekleştirim hem $n \times n$ puan matrisini hem de $n \times n$ softmax ağırlık matrisini bellekte açıkça oluşturur ve float32 biçiminde baş ve dizi başına $8n^2$ bayt tüketir (izdüşümler içinse bu değer $O(nd)$ mertebesindedir). $n = 8{,}192$ uzunluğunda $d_h = 64$ genişlikli tek bir baş için $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ birlikte yalnızca 6 MiB yer kaplarken iki adet $n \times n$ tamponu 512 MiB tüketir; $n =
131{,}072$ olduğunda ise tek bir float32 dikkat matrisi 64 GiB gerektirir. Eğitim sırasında $n = 8{,}192$ uzunluğunda GPT-2 small modelinin 12 katmanı ve 12 başının tamamında dikkat ağırlıklarını saklamak dizi başına $144 \times 256\textrm{ MiB} = 36\textrm{
GiB}$ ister.

<!--en:d44239df-->
`d2l.peak_memory` (:numref:`sec_use_gpu`) kullanarak tek bir float32 başı ($d_h = 64$) üzerindeki $8n^2$ baytlık geçici bellek ayak izini doğruluyoruz:

<!--en:2eb22e82-->
$n \in \{2048, 4096, 8192, 16384\}$ dizi uzunlukları boyunca `d2l.peak_memory(attention, Q, Q, Q)` çağrısını değerlendirmek, $n$ değerinin her iki katına çıkışında geçici bellek tahsisinin tam $8n^2$ baytla uyumlu biçimde dört katına çıktığını doğrular:

<!--en:5a6686fd-->
### Süre Ölçümü

<!--en:ade9406e-->
Aynı ileri geçişin süresini `d2l.Benchmark` (:numref:`sec_use_gpu`) ile ölçmek, $n$ değeri çekirdek başlatma gecikmesini amorti edecek büyüklüğe ulaştığında ($n \ge 8{,}192$) çalışma süresinin karesel büyüdüğünü doğrular:

<!--en:046ed865-->
## Matris Olmadan Kesin Dikkat

<!--en:58795325-->
### Blok Bazlı Çevrim İçi Softmax

<!--en:9e4ecd91-->
İlk bakışta softmax paydası $\sum_{j'} \exp(a_{j'})$ ve sayısal kararlılık için kullanılan satır en büyük değeri $\max_{j'} a_{j'}$ (:numref:`subsec_softmax-implementation-revisited`), herhangi bir değer ağırlıklandırılmadan önce $n$ puanın tamamını gerektiriyor gibi görünür. *Çevrim içi softmax* :cite:`Milakov.Gimelshein.2018`, anahtarları $c$ boyutlu bloklar halinde işleyip her sorgu için üç akan istatistik tutarak bu iki geçişli gereksinimi ortadan kaldırır: akan en büyük puan $m$, akan payda toplamı $s =
\sum_j e^{a_j - m}$ ve normalleştirilmemiş çıktı biriktiricisi $\mathbf{o} =
\sum_j e^{a_j - m} \mathbf{v}_j$.

<!--en:020f3bc1-->
Yeni bir $\{a_j\}$ puan bloğu ve $\{\mathbf{v}_j\}$ değer bloğu geldiğinde akan en büyük değeri $m' = \max(m, \max_j a_j)$ olarak güncellemek, daha önce biriktirilen $s$ toplamını ve $\mathbf{o}$ çıktısını $e^{m - m'}$ çarpanıyla yeniden ölçeklemeyi gerektirir:

<!--en:fad3f39b-->
Örneğin 1. bloğun puanları $(1, 3)$ ise $m = 3$ ve $s = e^{-2} +
e^0 \approx 1.135$ olur. 2. bloğun puanları $(5, 2)$ ise yeni en büyük değer $m' =
5$ olur; dolayısıyla 1. blok toplamı $e^{3 - 5} = e^{-2}$ ile yeniden ölçeklenir ve üzerine $e^{5 - 5} + e^{2 - 5}$ eklenerek $s' = e^{-4} + e^{-2} + e^0 + e^{-3}
\approx 1.203$ elde edilir; bu değer küresel en büyük değer olan $5$ önceden bilindiğinde hesaplanan standart softmax paydasıyla bire bir aynıdır. Son bloktan sonra $\mathbf{o} / s$, kayan nokta yuvarlama hatası sınırları içinde $\mathrm{softmax}(\mathbf{a})\mathbf{V}$ değerine eşit olurken herhangi bir anda bellekte yalnızca tek bir $n \times c$ puan şeridi tutar (:numref:`fig_online-softmax`, :cite:`Rabe.Staats.2021`).

<!--en:0bf51322-->
![Çevrim içi softmax puan matrisini her seferinde bir anahtar bloğu olarak işler. Puanlardan yalnızca geçerli $n \times c$ şeridi, tüm sorguların akan en büyük değerleri, toplamları ve çıktıları olan $\mathbf{m}, \mathbf{s}, \mathbf{O}$ ile birlikte bellekte tutulur; tam $n \times n$ matrisi hiçbir zaman saklanmaz.](../img/mdl-attention-online-softmax.svg)

<!--en:c31639d0-->
### Parçalı Bir Gerçekleştirim

<!--en:9d2dadf5-->
Tam matrisli `causal_attention` fonksiyonunu, :eqref:`eq_online-softmax` bağıntısını kullanarak `chunk_size=512` genişlikli anahtar-değer blokları üzerinde adım adım ilerleyen `chunked_attention` ile karşılaştırıyoruz (tüm bir blok nedensel olarak maskelendiğinde $-\infty - (-\infty) = \mathrm{NaN}$ oluşmasını önlemek için $m$ değerini `finfo(dtype).min` ile ilkliyor ve gelecekteki konumları aynı değerle maskeliyoruz; bkz. :exref:`ex_attention-at-scale-running-maximum`d alıştırması).

<!--en:06220664-->
`chunked_attention`, tepe belleği $O(n^2)$ mertebesinden $O(nc)$ mertebesine düşürürken float32 hassasiyetinde ($\sim
10^{-6}$) `causal_attention` ile eşleşir:

<!--en:2275195b-->
$n \in \{2048, 4096, 8192, 16384\}$ boyunca `d2l.peak_memory` ölçümlerini karşılaştırmak, `chunked_attention` fonksiyonunun `causal_attention` fonksiyonuna ait karesel $O(n^2)$ bellek eğrisini doğrusal $O(nc)$ ölçeklemeyle değiştirdiğini doğrular:

<!--en:764ff8bd-->
### Bellek Trafiği ve Kaynaştırılmış Çekirdekler

<!--en:d72194f6-->
Bir GPU'nun hesaplama birimleri matris aritmetiğini, yonga dışı cihaz belleğinin veri aktarabildiğinden büyüklük mertebeleriyle daha hızlı yürütür (örneğin bir RTX 4090 üzerinde float16 biçiminde $\sim 165$ TFLOP/s karşısında $\sim 1$ TB/s bellek bant genişliği; bkz. :numref:`chap_performance`). Veri merkezi kartları bu belleği yüksek bant genişlikli bellekten (HBM), RTX 4090 ise GDDR6X bellekten oluşturur. FlashAttention makalesini izleyerek her iki tür cihaz belleği için de HBM yazıyoruz. Naif dikkat *bellek bant genişliği sınırlıdır*: $n \times n$ puan matrisini HBM'ye yazar, softmax için geri okur, $n \times n$ ağırlıklarını HBM'ye yazar ve $\mathbf{V}$ ile çarpmak için yeniden okur; böylece düşük aritmetik yoğunlukla HBM üzerinden $4n^2$ kayan noktalı sayı taşır (:exref:`ex_attention-at-scale-arithmetic-intensity` ve :exref:`ex_attention-at-scale-tiled-traffic` alıştırmaları). `chunked_attention` gibi bir Python döngüsü her $n \times c$ şeridini HBM'ye okuyup yazan ayrı GPU çekirdekleri başlattığı için toplam HBM trafiğini azaltmadan yalnızca tepe bellek tahsisini düşürür.

<!--en:ed6b492c-->
*FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022`, her puan bloğu ve onun akan istatistikleri $(m, s, \mathbf{o})$ döngü boyunca HBM'ye hiç dokunmadan tamamen hızlı yonga içi SRAM bellekte kalacak şekilde hem sorguları hem de anahtarları döşemelere böler. Geri geçiş içinse $n \times n$ dikkat ağırlıklarını saklamak yerine ileri geçişte sorgu başına yalnızca skaler log-normalleştirici $\ell = m + \log s$ değerini saklar ($O(n)$ bellek) ve geri yayılım sırasında puan döşemelerini yonga içinde yeniden hesaplar.

<!--en:2713da21-->
Çerçevenin sağladığı kaynaştırılmış FlashAttention çekirdeğini float16 biçiminde $B = 2$ dizi, $H = 8$ baş, $d_h = 64$ ve $n = 8{,}192$ üzerinde `causal_attention` ile karşılaştırıyoruz. Maskesiz bir kaynaştırılmış çalıştırmayı da dahil etmek, $O(n^2)$ HBM trafiğinin elenmesinden gelen hızlanmayı üst üçgensel nedensel döşemeleri atlamanın sağladığı $\sim 1.5\times$ hızlanmadan ayırır:

<!--en:65dda751-->
Kaynaştırılmış çekirdek `F.scaled_dot_product_attention` fonksiyonudur.

<!--en:2eb60036-->
Kaynaştırılmış çekirdek, `implementation='cudnn'` parametreli `jax.nn.dot_product_attention` fonksiyonudur.

<!--en:68692f2e-->
Kaynaştırılmış çekirdek geçici belleği $\sim 4$ GiB ($16 \cdot 4n^2$ bayt) düzeyinden 16 MiB çıktının küçük bir katına indirir ve GPU'nun tepe matris iş çıkarma hızına yakın çalışarak birkaç kat daha hızlı tamamlanır. Bununla birlikte kaynaştırılmış çekirdeklerle bile kesin dikkat hâlâ $\Theta(n^2 d)$ aritmetik işlem yürütür; doğrusal zaman karmaşıklığına ulaşmak dikkat mekanizmasının kendisini değiştirmeyi gerektirir (:numref:`sec_windowed-linear-attention`).

<!--en:30ac03ff-->
## Özet

<!--en:4277568f-->
Yoğun özdikkat katman başına $8nd^2 + 4n^2d$ FLOP gerektirir; bu nedenle $n > 2d$ olduğunda karesel puanlama ve karıştırma işi doğrusal izdüşümleri geride bırakır. Daha da kötüsü, $n \times n$ puan ve ağırlık matrislerini açıkça oluşturmak float32 biçiminde baş başına $8n^2$ bayt ayırır ve modern GPU'larda naif dikkati bellek bant genişliği sınırlı hale getirir. Çevrim içi softmax, anahtarları bloklar halinde işleyerek ve $m$ her arttığında kısmi toplamları $e^{m - m'}$ ile yeniden ölçeklenen bir akan en büyük değer $m$, normalleştirici $s$ ve değer biriktiricisi $\mathbf{o}$ tutarak hiçbir yaklaşıklık yapmadan her iki $n \times n$ tamponunu da ortadan kaldırır. FlashAttention bu döşemeli yinelemeyi hızlı yonga içi SRAM içinde kaynaştırarak yonga dışı belleği $O(n)$ düzeyine indirir ve kesin dikkati ile $\Theta(n^2 d)$ aritmetik sayısını korurken duvar saati süresinde birkaç kat hızlanma sağlar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:bb716442-->
1. **Elle çevrim içi softmax.** Tek bir sorgu ikişer elemanlı iki blok halinde dört anahtarla karşılaşıyor. Puanları ilk blokta $(0, 2)$ ve ikinci blokta $(1, 3)$; değerler ise ilk blokta $1, 2$ ve ikinci blokta $3, 4$ sayılarıdır.
    1. $m = -\infty$, $s = 0$ ve $o = 0$ değerlerinden başlayarak :eqref:`eq_online-softmax` bağıntısını blok blok uygulayın. Her bloktan sonra $m$, $s$ ve $o$ değerlerini kaydedin ve çıktıyı bulmak için bölme işlemini yapın.
    1. Dört softmax ağırlığını doğrudan hesaplayın ve aynı çıktıyı verdiklerini doğrulayın.
    1. Son bloktan sonra $\ell = m + \log s$ değerini oluşturun ve dört ağırlığın her birini yalnızca kendi puanından $e^{a_j - \ell}$ olarak yeniden hesaplayın. Önceki şıktaki ağırlıklarla uyuştuklarını ve toplamlarının bire eşit olduğunu kontrol edin; ardından kaynaştırılmış bir çekirdeğin geri geçişinin $m$ ve $s$ yerine neden yalnızca $\ell$ saklayabildiğini açıklayın.

<!--en:c6f562c4-->
1. [code] **Akan en büyük değer.** Durumun $e^{a_j}$ değerlerinin yalın toplamlarını biriktirmesi için `chunked_attention` içinden akan en büyük değeri çıkarın. Ortaya çıkan fonksiyonu $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ ve $s$, $\mathbf{O}$ durumu float16 biçimindeyken $10$ kat büyütülmüş sorgular üzerinde çalıştırın.
    1. Çalıştırmadan önce float16 içinde $e^x$ değerinin sonlu kaldığı en büyük $x$ üssünü hesaplayın ve $64$ genişlikli sorgular ile anahtarlar bağımsız standart normal elemanlara sahip olduğunda ölçeklenmiş puanların hangi kesrinin bu sınırı aştığını tahmin edin.
    1. Değiştirilmiş fonksiyonu çalıştırın ve ilk sonsuz veya tanımsız değerin hangi işlemde ortaya çıktığını raporlayın.
    1. $m$ taşımanın her üssü neden sıfırla üstten sınırladığını açıklayın. En küçük pozitif float16 sayısından küçük olan bir $e^{a_j - m'}$ terimi sıfıra yuvarlanır. $n$ anahtarlı bir satır için bu tür terimlerin $s$ toplamına yapabileceği toplam katkıyı en büyük puana ait terime oranla üstten sınırlayın.
    1. `chunked_attention`, $m$ değerini veri tipinin en negatif sonlu sayısıyla ilkler ve puanları aynı değerle maskeler. $c$ anahtarlı bloklar için $n = 2c$ alın ve döngünün iki anahtar bloğunu ters sırayla ziyaret etmesini sağlayın; öyle ki ilk bloktaki bir sorgu için ilk ziyaret edilen bloğun tüm puanları maskelenmiş olsun. Bu sorgu için her iki yineleme boyunca $m$, $s$ ve $\mathbf{O}$ değerlerini izleyin ve son çıktının yine de kesin olduğunu gösterin.
   :exlabel:`ex_attention-at-scale-running-maximum`

<!--en:e5f155a7-->
1. **Kısmi durumları birleştirme.** $a_j$ puanlarına ve $\mathbf{v}_j$ değerlerine sahip bir sorguyu sabitleyin. Bir $B$ anahtar kümesi için :eqref:`eq_online-softmax` bağıntısının yalnızca $B$ içindeki anahtarlardan ürettiği $(m_B, s_B,
   \mathbf{o}_B)$ üçlüsüne $B$ kümesinin kısmi durumu diyelim; böylece $\mathbf{o}_B / s_B$, $B$ kümesiyle kısıtlanmış dikkat çıktısı olur.
    1. Ayrık $B$ ve $B'$ kümeleri için $B \cup B'$ birleşiminin kısmi durumunu iki kısmi durumdan türetin ve :eqref:`eq_online-softmax` bağıntısının $B'$ kümesinin tek bir blok olduğu özel durum olduğunu gösterin.
    1. Bu birleştirme işleminin birleşmeli ve değişmeli olduğunu gösterin. Buradan anahtar bloklarının herhangi bir sırayla ya da paralel işlenip $c$ anahtarlı bloklar için $\lceil \log_2 (n/c) \rceil$ derinlikli bir ağaçta birleştirilebileceği sonucunu çıkarın ve üretim sırasında tek bir sorgu uzun bir önbelleğe dikkat yönelttiğinde bunun neden önemli olduğunu açıklayın.
    1. $(m_B, s_B)$ çiftini tek bir $\ell_B = m_B +
       \log s_B$ sayısıyla ve üçlüyü de $\bar{\mathbf{o}}_B = \mathbf{o}_B / s_B$ olmak üzere $(\ell_B, \bar{\mathbf{o}}_B)$ çiftiyle değiştirin. Birleştirilmiş $\ell$ ve $\bar{\mathbf{o}}$ büyüklüklerini bu terimler cinsinden ifade edin ve $\bar{\mathbf{o}}$ vektörünün ağırlıkları yalnızca $\ell_B$ ile $\ell_{B'}$ değerlerine bağlı olan bir $\bar{\mathbf{o}}_B$ ve $\bar{\mathbf{o}}_{B'}$ dışbükey birleşimi olduğunu gösterin.

<!--en:98279925-->
1. **Dikkatin aritmetik yoğunluğu.** $d_h$ genişlikli $n$ sorgu ve anahtara ve $d_v$ genişlikli değerlere sahip tek bir başı ele alın. İki matris çarpımı olan $\mathbf{Q}\mathbf{K}^\top$ ile ağırlıkların $\mathbf{V}$ ile çarpımı sırasıyla $2n^2 d_h$ ve $2n^2 d_v$ kayan nokta işlemi gerektirir; softmax ise puan başına birkaç işlem harcar.
    1. Tümü tek duyarlıkta olmak üzere puan matrisinin belleğe bir kez yazılıp softmax adımında bir kez okunduğunu, onun çıktısının da bir kez yazılıp değer çarpımında bir kez okunduğunu varsayın. Bu dört geçişin ve ayrıca $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ okuması ile çıktı yazmasının taşıdığı toplam bayt sayısını hesaplayın.
    1. Softmax aritmetiğini ihmal ederek işlemlerin baytlara oranını kurun ve sabit $d_h$ ile $d_v$ altında $n \to \infty$ limitini alın. Limitin $(d_h + d_v)/8$ olduğunu gösterin ve softmax aritmetiğinin bunu nasıl değiştirdiğini belirtin.
    1. Girdiler ve puanlar 16 bit biçimindeyken limiti yeniden hesaplayın. :numref:`tab_gpu_specs` içinden bir H100 veya B200 kartının 16 bit iş çıkarma hızını ve bellek bant genişliğini alın, bayt başına işlem oranını hesaplayın ve $d_h = d_v = 64$ olan dikkatin bu kartta aritmetikle mi yoksa bellek trafiğiyle mi sınırlı olduğuna karar verin.
   :exlabel:`ex_attention-at-scale-arithmetic-intensity`

<!--en:54636535-->
1. **Döşemeli bir çizelgenin trafiği.** ● :exref:`ex_attention-at-scale-arithmetic-intensity`a alıştırması uyarınca naif katman, puan matrisi ve ağırlık matrisi birer kez yazılıp birer kez okunduğundan $n$'ye göre doğrusal terimlerin ötesinde ana belleğe ve ana bellekten $4n^2$ kayan noktalı sayı taşır. $n$'ye göre doğrusal olan tüm trafiği ihmal edin.
    1. `chunked_attention` fonksiyonunun her seferinde girdilerini ana bellekten okuyup çıktısını geri yazan tek bir işlem çalıştırdığını varsayın. $n$, $c$ ve $d_h$ fonksiyonları olarak puan şeritleri için taşınan kayan noktalı sayıları, $\mathbf{Q}$ ve $\mathbf{O}$ biriktiricisi için taşınan kayan noktalı sayıları ve başlatılan işlem sayısını bulun. Parçalama bu büyüklüklerden hangisini naif katmana kıyasla küçültür?
    1. Kaynaştırılmış bir çekirdek ise $4bd_h \leq M$ olacak şekilde $M$ kayan noktalı sayılık hızlı bellekte $b$ sorguluk bir döşemeyi, bunların çıktı biriktiricisini ve $b$ anahtar ile $b$ değerden oluşan birer döşemeyi tutar; bir döşemenin puanları ile akan $m$ ve $s$ değerleri de hızlı bellekte kalır. Her sorgu döşemesini bir kez yükler, tüm anahtar ve değer döşemelerini onun önünden akıtır ve her çıktı döşemesini bir kez yazar. Doğrusal terimlerin ötesindeki trafiğinin $2n^2 d_h / b$ kayan noktalı sayı olduğunu ve izin verilen en büyük döşemenin :citet:`Dao.Fu.Ermon.ea.2022` tarafından FlashAttention için kanıtlanan $\Theta(n^2 d_h^2 / M)$ sınırını verdiğini gösterin.
    1. $M = 2^{16}$ ile $d_h \in \{64, 128, 256\}$ için kaynaştırılmış trafiğin naif trafiğe oranını hesaplayın ve baş genişliğinin döşemenin getirisini nasıl sınırladığını açıklayın.
   :exlabel:`ex_attention-at-scale-tiled-traffic`

<!--en:57c95bb8-->
[Tartışmalar](https://d2l.discourse.group/t/36772)

<!--en:68620334-->
Büyük Ölçekte Dikkat: Bellek Bant Genişliği, Çevrim İçi Softmax ve FlashAttention<br>**karesel FLOP ve bellek ölçeklemesi · aritmetik yoğunluk · blok bazlı çevrim içi softmax · SRAM döşeme · FlashAttention**

<!--en:c754923b-->
::: {.slide title="Uzun Bağlamlı Dikkat Neden Bellek Duvarına Çarpar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:bcbffd69-->
- **Karesel geçici bellek ayak izi (FP32'de baş başına $8n^2$ bayt):** $n \times n$ puan ve softmax ağırlık matrislerini açıkça oluşturmak $n = 1{,}024$ için $8\text{ MiB}$, $n = 8{,}192$ için $512\text{ MiB}$ ve $n = 131{,}072$ için **baş başına $128\text{ GiB}$** tüketir.

<!--en:c300a3a8-->
- **Eğitim çarpanı:** $n = 8{,}192$ uzunluğunda GPT-2 small modelinin tüm $144$ başı boyunca ağırlıkları saklamak dizi başına $36\text{ GiB}$ gerektirir.

<!--en:f28faad3-->
- **Atılım:** Çevrim içi softmax (Milakov ve Gimelshein, 2018; Rabe ve Staats, 2021) ile **FlashAttention** (Dao vd., 2022) *kesin* dikkati **$O(n)$ bellekte** hesaplar.

<!--en:b965d9fe-->
::: {.slide title="FLOP Sayımı: Puanlar İzdüşümleri Ne Zaman Geçer?"}

<!--en:a6091560-->
[Aritmetik Ölçekleme]{.kicker}

<!--en:2c16ea03-->
- **Katman başına FLOP ayrışımı:**
  $$\textrm{FLOPs} = 8 n d^2 + 4 n^2 d + O(H n^2)$$

<!--en:117c16eb-->
- **Kesişim oranı:** Karesel puanlama ve karıştırma işini ($4n^2d$) doğrusal izdüşüm işine ($8nd^2$) bölmek $n / (2d)$ oranını verir.

<!--en:d13ad3d5-->
- **Kısa ve uzun bağlamlar:** $d = 768, n = 1{,}024$ iken izdüşümler baskındır ($n/2d = 0.67$); $d = 4{,}096, n = 131{,}072$ olduğunda ise dikkat puanlama ve karıştırma tüm izdüşümlerin toplamından **$16\times$** daha fazla FLOP harcar.

<!--en:09b52f6b-->
::: {.slide title="Bellek Sayımı: 8n² Baytlık Geçici Bellek Ayak İzi"}

<!--en:4c20aac5-->
[Bellek Tahsisi]{.kicker}

<!--en:743f1884-->
Naif dikkat `float32` biçiminde neden baş başına $8n^2$ bayt geçici bellek ayırır?

<!--en:ae373635-->
- **İki adet $n \times n$ matris oluşturma:** `scores = Q @ K.T / sqrt(d_h)` $4n^2$ bayt ayırır; ardından `softmax(scores)`, `V` ile çarpımdan önce ağırlıklar için ikinci bir $4n^2$ baytlık tampon ayırır.

<!--en:14e5ccac-->
- **Girdiler buna kıyasla çok küçüktür:** $n = 8{,}192, d_h = 64$ için $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ girdi tensörleri yalnızca $3 \times 8{,}192 \times 64 \times 4\text{ B} = 6\text{ MiB}$ yer tutarken iki adet $n \times n$ tamponu **$512\text{ MiB}$** tüketir ($85\times$ daha büyük).

<!--en:fc378388-->
::: {.slide title="GPU Üzerinde Karesel Bellek ve Çalışma Süresini Ölçme"}

<!--en:05c5a477-->
[Deneysel Karşılaştırmalar]{.kicker}

<!--en:25e85e8e-->
Tek bir `float32` başı ($d_h = 64$) üzerinde tepe geçici belleği (`d2l.peak_memory`) ve duvar saati yürütme süresini (`d2l.Benchmark`) ölçmek, tam $8n^2$ baytlık ayak izini ve $n \ge 8{,}192$ sonrasında $n$ her ikiye katlandığında sürenin $4\times$ sıçradığını doğrular:

<!--en:8f6533fb-->
::: {.slide title="Naif Softmax Neden İki Geçiş Gerektiriyor Gibi Görünür?"}

<!--en:04fd6f49-->
[İki Geçiş Darboğazı]{.kicker}

<!--en:28225dbf-->
- **Gereken iki küresel istatistik:** Standart kararlı softmax, herhangi bir $\mathbf{v}_j$ değerini ağırlıklandırmadan önce küresel satır en büyük değerini $m = \max_j a_j$ ve paydayı $s = \sum_j \exp(a_j - m)$ ister.

<!--en:6042461a-->
- **Neden $m$ tutmalıyız?** $m$ çıkarılmazsa $\exp(a_j)$ ifadesi `float16` içinde $a_j \approx 11.09$ üzerinde, `float32` içinde ise $a_j \approx 88.7$ üzerinde taşar.

<!--en:51bfce1e-->
- **Çevrim içi sezgi:** Anahtarları bloklar halinde işleyin ve yeni bir blok daha büyük bir $m' > m$ içerdiğinde akan toplamları *yeniden ölçekleyin*.

<!--en:61aea113-->
::: {.slide title="Blok Bazlı Çevrim İçi Softmax Türetimi"}

<!--en:3fefa837-->
[Çevrim İçi Softmax Yinelemesi]{.kicker}

<!--en:1080ebdb-->
- **Sorgu başına üç akan istatistik:** Akan en büyük değer $m$, normalleştirilmemiş toplam $s = \sum_j e^{a_j - m}$ ve normalleştirilmemiş çıktı $\mathbf{o} = \sum_j e^{a_j - m}\mathbf{v}_j$.

<!--en:fd64fed4-->
- **Blok güncelleme kuralı:**
  $$m' = \max\!\big(m, \max_j a_j\big), \quad s' = s\,e^{m - m'} + \sum_j e^{a_j - m'}$$
  $$\mathbf{o}' = \mathbf{o}\,e^{m - m'} + \sum_j e^{a_j - m'}\mathbf{v}_j$$

<!--en:3c47feb3-->
- **Kesin çıktı:** Tüm bloklardan sonra $\mathbf{o} / s = \mathrm{softmax}(\mathbf{a})\mathbf{V}$ elde edilir.

<!--en:93cef56d-->
::: {.slide title="Çözümlü Örnek: İki Blok Boyunca Çevrim İçi Softmax"}

<!--en:2d3436d4-->
[Adım Adım Sayısal İz]{.kicker}

<!--en:01f5d34b-->
- **1. blok ($1, 3$ puanları):** $m_1 = 3$ ve $s_1 = e^{-2} + e^0 \approx 1.1353$ değerlerini atar.

<!--en:e9ce6919-->
- **2. blok ($5, 2$ puanları):** En büyük değeri $m_2 = \max(3, 5) = 5$ olarak günceller, $s_1$ toplamını $e^{3-5} = e^{-2}$ ile yeniden ölçekler ve $e^0 + e^{-3}$ ekleyerek $s_2 \approx 1.2034$ değerine ulaşır.

<!--en:cc2c9131-->
- **Birleşmeli ve değişmeli:** 1. bloktan önce 2. bloğu işlemek $m = 5$ ($e^{m-m'} = 1$) tutar ve bire bir aynı $1.2034$ toplamını verir.

<!--en:2e6d6ac2-->
::: {.slide title="Şeritli Çevrim İçi Softmax Belleğini Görselleştirme"}

<!--en:3e8c1625-->
[Doğrusal Çalışma Belleği]{.kicker}

<!--en:484eb9dd-->
- **Her seferinde tek şerit:** $n \times n$ puan matrisini oluşturmak yerine geçerli $c$ anahtarlık blok için yalnızca bir adet $n \times c$ puan şeridi tutarız.

<!--en:928ee460-->
- **Akan sorgu durumu:** Şeridin yanında $\mathbf{m} \in \mathbb{R}^{n \times 1}$, $\mathbf{s} \in \mathbb{R}^{n \times 1}$ ve $\mathbf{O} \in \mathbb{R}^{n \times d_v}$ saklanır (toplam $O(n d_v)$ kayan noktalı sayı).

<!--en:3b03e140-->
- **Bellek azalması:** Tepe puan belleği $O(n^2)$ mertebesinden sabit $c$ blok boyutu için **$n$'ye göre doğrusal** olan $O(nc)$ mertebesine iner.

<!--en:aa244c06-->
![Çevrim içi softmax m, s ve O değerlerini güncellerken anahtar blokları boyunca n × c boyutlu bir şeridi tarar.](../img/mdl-attention-online-softmax.svg){.nostretch width=100%}

<!--en:4bd9c37f-->
::: {.slide title="Parçalı Nedensel Dikkati Gerçekleştirme"}

<!--en:a4fbb6b9-->
[Kod Gerçekleştirimi]{.kicker}

<!--en:4a8689ba-->
Başvuru `causal_attention` fonksiyonu tam $n \times n$ puan matrisini oluşturur; daha hızlı her çekirdeğin eşleşmesi gereken taban çizgisi budur:

<!--en:0fd25624-->
::: {.slide title="Parçalı Nedensel Dikkati Gerçekleştirme (Devamı)"}

<!--en:a4fbb6b9-2-->
[Kod Gerçekleştirimi]{.kicker}

<!--en:f976b9ab-->
$-\infty$ yerine `finfo(dtype).min` ile maskelemek, tamamen maskelenmiş blokları $-\infty - (-\infty) = \mathrm{NaN}$ hatasından korur:

<!--en:aead7d3a-->
::: {.slide title="Kesinliği ve Doğrusal Bellek Büyümesini Doğrulama"}

<!--en:478ce0c3-->
[Parçalı ve Tam Matris Karşılaştırması]{.kicker}

<!--en:261bbdbb-->
- **Makine hassasiyetinde kesinlik:** $n = 2{,}048, d_h = 64$ noktasında `chunked_attention`, `causal_attention` ile $\sim 10^{-7}$ (`float32` yuvarlaması) içinde eşleşir:

<!--en:78fb2402-->
- **Karesel $\to$ doğrusal bellek:** $n = 16{,}384$ uzunluğunda tam matrisli dikkat $2{,}048\text{--}2{,}308\text{ MiB}$ ($>2\text{ GiB}$) tüketirken `chunked_attention` ($c = 512$) $\approx 36\text{--}132\text{ MiB}$ kullanır ($>17\times$ daha az).

<!--en:dd7ffd54-->
::: {.slide title="Donanım Darboğazı: GPU HBM ve Yonga İçi SRAM"}

<!--en:8b98d8a8-->
[GPU Bellek Sıradüzeni]{.kicker}

<!--en:f8d7fed5-->
- **Tensör çekirdekleri ve HBM:** Bir GPU 16 bit matris aritmetiğinde $\sim 165$–$1{,}000\text{ TFLOP/s}$ yürütürken, yonga dışı cihaz belleği yalnızca $\sim 1.0\text{ TB/s}$ (GDDR6X, RTX 4090) ila $3.35\text{ TB/s}$ (HBM, H100) veri aktarır: RTX 4090 üzerinde aktarılan bayt başına $\sim 164$ FLOP düşer. Her iki bellek türü için de HBM yazıyoruz.

<!--en:c858d87b-->
- **Yonga içi SRAM (onlarca $\text{TB/s}$):** Yazmaçlar ve L1/paylaşımlı bellek cihaz belleğinden bir büyüklük mertebesi daha hızlıdır ama toplamda yalnızca $\sim 0.1\text{ GB}$ tutar.

<!--en:f69776af-->
- **Python parçalama döngüsü neden hâlâ yavaştır?** Ayrı çekirdekler başlatmak her $n \times c$ şeridini yavaş HBM'ye okuyup yazar.

<!--en:2cffb5e2-->
::: {.slide title="Naif Dikkatin Aritmetik Yoğunluğu"}

<!--en:7a3f7d8a-->
[Çatı Çizgisi Analizi]{.kicker}

<!--en:2ed823a4-->
- **$n^2$ kayan noktalı sayı üzerinde dört HBM geçişi:** Naif dikkat $\mathbf{S}$ matrisini HBM'ye yazar, softmax için $\mathbf{S}$ matrisini okur, $\mathbf{A}$ matrisini HBM'ye yazar ve $\mathbf{V}$ ile çarpmak için $\mathbf{A}$ matrisini okur.

<!--en:4b5e2b29-->
- **Düşük aritmetik yoğunluk:**
  $$\textrm{Intensity} \;\xrightarrow{n \to \infty}\; \frac{d_h + d_v}{4}\;\textrm{FLOPs/byte (fp16)}$$

<!--en:89f5080f-->
- **Bellek sınırlı rejim:** FP16 biçiminde $d_h = d_v = 64$ için yoğunluk yalnızca $32\text{ FLOPs/byte}$ düzeyindedir; bu da RTX 4090 kartının $\sim 164\text{ FLOPs/byte}$ sırt noktasının çok altındadır.

<!--en:35fa42c4-->
::: {.slide title="FlashAttention: Sorguları ve Anahtarları SRAM İçinde Döşeme"}

<!--en:fbf0f657-->
[G/Ç Duyarlı Çekirdek Kaynaştırma]{.kicker}

<!--en:fb37b88c-->
- **Sıfır HBM puan trafiği:** FlashAttention bir $\mathbf{Q}_i$ sorgu döşemesini ve $(m_i, s_i, \mathbf{O}_i)$ durumunu yonga içi SRAM'e yükler, $(\mathbf{K}_j, \mathbf{V}_j)$ döşemelerini HBM'den akıtır ve $\mathbf{O}_i / s_i$ çıktısını HBM'ye yalnızca bir kez yazar.

<!--en:60b5f14f-->
- **HBM trafik sınırı:** En büyük döşeme boyutu $b \propto M / d_h$ seçildiğinde karesel HBM trafiği $4n^2$ düzeyinden $\Theta(n^2 d_h^2 / M)$ kayan noktalı sayıya iner.

<!--en:38412659-->
- **$O(n)$ geri geçiş yeniden hesaplaması:** Yalnızca $\ell_i = m_i + \log s_i$ saklar (sorgu başına $1$ kayan noktalı sayı) ve geri yayılım sırasında $\alpha_{ij} = \exp(a_{ij} - \ell_i)$ ağırlıklarını yonga içinde yeniden hesaplar.

<!--en:e59d5454-->
::: {.slide title="Kaynaştırılmış FlashAttention ve Naif Dikkat Karşılaştırması" except="jax"}

<!--en:9e2a9d20-->
[Kod ve Duvar Saati Hızlanması]{.kicker}

<!--en:4bd9411a-->
`float16` biçiminde $B = 2$ dizi, $H = 8$ baş, $d_h = 64$ ve $n = 8{,}192$ üzerinde `causal_attention` fonksiyonunu çerçevenin kaynaştırılmış FlashAttention çekirdeğiyle karşılaştırıyoruz:

<!--en:28347c77-->
::: {.slide title="Kaynaştırılmış FlashAttention ve Naif Dikkat Karşılaştırması" only="jax"}

<!--en:9e2a9d20-2-->
[Kod ve Duvar Saati Hızlanması]{.kicker}

<!--en:5d907989-->
`causal_attention` fonksiyonunu çerçevenin kaynaştırılmış FlashAttention çekirdeğiyle karşılaştırıyoruz. Kaynaştırılmış cuDNN çekirdeği (yığın, uzunluk, başlar, genişlik) düzeni beklediğinden sarmalayıcı girişte ve çıkışta eksenleri değiştirir:

<!--en:d293a506-->
::: {.slide title="Kaynaştırılmış FlashAttention ve Naif Dikkat Karşılaştırması (Devamı)" only="jax"}

<!--en:9e2a9d20-3-->
[Kod ve Duvar Saati Hızlanması]{.kicker}

<!--en:3bba3560-->
Her üç yöntemin `float16` biçiminde $B = 2$ dizi, $H = 8$ baş, $d_h = 64$ ve $n = 8{,}192$ üzerindeki süre ölçümü:

<!--en:e2db3b81-->
::: {.slide title="Kaynaştırılmış Çekirdek Hızlanmasını ve Nedensel Atlamayı İnceleme"}

<!--en:68dd96c9-->
[Karşılaştırmanın Çözümlenmesi]{.kicker}

<!--en:19d334b2-->
`naive`, nedensel `fused` ve `fused, no mask` çalıştırmalarını karşılaştırmak iki ayrı hızlanma kaynağını birbirinden ayırır:

<!--en:6d83682e-->
- **1. HBM puan trafiğini ortadan kaldırmak (`naive` $\to$ `fused, no mask`):** Tepe geçici belleği $\sim 4{,}096\text{ MiB}$ ($16 \times 4n^2$ bayt) düzeyinden $16\text{ MiB}$ çıktı tensörünün küçük bir katına indirir ($> 80\times$ bellek azalması) ve Tensör Çekirdeği tepe hızına yakın çalışarak ($2.7 \times 10^{11}\text{ FLOPs}$) yürütmeyi birkaç kat hızlandırır.

<!--en:b50ce8b4-->
- **2. Nedensel döşeme atlama (`fused, no mask` $\to$ `fused`):** Nedensel maske köşegenin üstündeki tüm elemanları ($j > i$) sıfırladığından, döşemeli bir çekirdek üst üçgendeki boş döşemelerin tamamını hiç hesaplamadan atlar.

<!--en:7a45ae72-->
- **Nedensel atlama neden $2\times$ yerine $\sim 1.5\times$ hızlanma verir?** Köşegen üzerindeki döşemeler $j = i$ sınırını keser ve eleman bazında maskeleme uygulamak zorundadır; ayrıca değişken uzunluklu nedensel satırlar boyunca iş parçacığı bloğu zamanlaması küçük bir yük dengeleme ek yükü doğurur.

<!--en:25efbe7f-->
::: {.slide title="Kaynaştırılmış Çekirdeklerin Çözdükleri ve O(n²) Kalanlar"}

<!--en:ad5ae2a9-->
[Mimari Bakış Açısı]{.kicker}

<!--en:a3855349-->
- **FlashAttention neyi çözer?** $\Theta(n^2)$ boyutlu HBM puan ve ağırlık matrislerini ortadan kaldırarak tepe geçici belleği $\Theta(n d_h)$ düzeyine, HBM trafiğini ise $\Theta(n^2 d_h^2 / M)$ düzeyine indirir.

<!--en:7eb39658-->
- **Ne $\Theta(n^2)$ olarak kalır?** Toplam aritmetik FLOP sayısı hâlâ $\Theta(n^2 d)$ olarak ölçeklenir ve otoregresif KV önbelleği hâlâ $O(n d)$ olarak büyür; bu durum **kayan pencereleri** ve **doğrusal dikkati** motive eder (§{sec_windowed-linear-attention}).

<!--en:142a7c07-->
::: {.slide title="Kavram Kontrolü: Çevrim İçi Softmax ve Bellek Trafiği"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:e0943ca8-->
Şu üç sistemsel ve algoritmik soruyu yanıtlayın:

<!--en:b7e59a4f-->
1. **Log-Sum-Exp geri geçiş yeniden kurulumu:** Çevrim içi softmax son bloktan sonra $(m, s, \mathbf{o})$ ürettiğinde, geri geçiş $j$ anahtarının tam $\alpha_j$ softmax ağırlığını yalnızca $a_j$ puanından ve saklanan tek skaler $\ell = m + \log s$ değerinden nasıl geri elde eder?

<!--en:a32b4380-->
2. **Akan en büyük değer olmadan Float16 taşması:** `float16` içinde (en büyük sonlu değer $65{,}504 \approx e^{11.09}$), ölçeklenmiş bir puan $a_j = 12$ değerine ulaştığında akan en büyük değer $m$ çıkarılmadan ham $\sum_j e^{a_j}$ toplanırsa ne olur?

<!--en:c41e15d9-->
3. **Döşeme boyutu ve baş genişliği:** Yonga içi SRAM boyutu $M$ için FlashAttention HBM trafik sınırı $\Theta(n^2 d_h^2 / M)$ kullanıldığında, sabit toplam $d$ genişliğinde baş genişliğini $d_h = 64$ değerinden $d_h = 128$ değerine ikiye katlamak en büyük döşeme boyutu $b$ ile HBM trafiğini nasıl etkiler?

<!--en:7d30ecd2-->
::: {.slide title="Kavram Kontrolü: Çevrim İçi Softmax ve Bellek Trafiği (Yanıtlar)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:152111f6-->
1. **$\alpha_j = \exp(a_j - \ell)$** bağıntısıyla; çünkü $\exp(a_j - m - \log s) = \exp(a_j - m) / s = \alpha_j$ olur ve $(m, s)$ çifti ya da $n$ ağırlığın tamamı yerine sorgu başına yalnızca $1$ kayan noktalı sayı saklamak yeterlidir.

<!--en:ac9cb8c1-->
2. **Anında `inf` taşması**, ardından çıktı normalleştiricisinde `inf / inf = NaN` oluşur. $m$ taşımak $a_j - m' \le 0$ koşulunu garanti eder; böylece her üstel terim $(0, 1]$ aralığında kalır.

<!--en:d023f6f7-->
3. **Döşeme boyutu $b \le M / (4d_h)$ yarıya iner**; bu nedenle $\mathbf{K}, \mathbf{V}$ üzerinde iki kat fazla geçiş gerekir ve karesel HBM trafiği baş başına $4\times$ büyür; sabit toplam $d$ genişliğinde baş sayısı yarıya indiğinden toplam trafik iki katına çıkar.

<!--en:9ef04be0-->
::: {.slide title="Özet: Dikkatin Hesaplama Maliyeti"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:4f2a98da-->
- **$O(n^2)$ HBM duvarı:** Naif dikkat baş başına $8n^2$ bayt ayırır ($n = 128\text{K}$ için $128\text{ GiB}$) ve ağır biçimde HBM bant genişliği sınırlıdır.

<!--en:2d71fd16-->
- **Çevrim içi softmax yinelemesi:** $e^{m - m'}$ yeniden ölçeklemesiyle tek bir akış geçişinde akan $(m, s, \mathbf{o})$ durumunu günceller.

<!--en:c71d304e-->
- **FlashAttention döşemesi:** Üst üçgensel boş nedensel döşemeleri atlarken $\Theta(n)$ HBM belleğinde $\mathbf{Q}\mathbf{K}^\top$, softmax ve $\mathbf{P}\mathbf{V}$ işlemlerini yonga içi SRAM içinde kaynaştırır.
