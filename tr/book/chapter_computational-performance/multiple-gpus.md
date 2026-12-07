<!--en:59c23e2b-->
# İlk İlkelerden Çoklu GPU

<!--en:05736597-->
Derleme iş istasyonumuz dört GPU barındırsa da şimdiye kadarki her eğitim çalıştırması tek bir GPU kullandı. $k$ adet GPU'nun tamamını kullanmanın en yalın yolu *veri paralelliğidir*: Her GPU'ya modelin tam bir kopyasını ve her mini yığının $1/k$ kadarını verin, ortaya çıkan gradyanları bir *tüm-indirgeme* (allreduce) işlemiyle GPU'lar arasında toplayın ve her kartta aynı parametre güncellemesini uygulayın.

<!--en:a71dde4f-->
İş istasyonumuzda GPU'lar arası iletişim, ana bilgisayar DRAM belleği üzerinden aşamalandırılan PCIe 4.0 hattından geçer (:numref:`subsec_hw-interconnects`); bu da her bağlantıyı nominal 32 GB/s hızla, yani kartın kendi üzerindeki 1 TB/s belleğinden yaklaşık $30\times$ daha yavaş bir sınırla kısıtlar. İkinci bir GPU bir adımı ancak devraldığı hesaplama, eklediği gradyan alışverişinden (ve ana bilgisayar sevk ek yükünden) daha uzun sürüyorsa kısaltabilir. Bu bölümde veri paralelliğini elle kuruyor, toplu iletişim kütüphanelerinin kullandığı *halka tüm-indirgeme* algoritmasını türetiyor ve tek tek ölçülen sabitlerden çoklu GPU adım sürelerini öngören bir maliyet modeli oluşturuyoruz. Modelimizi, çok kısa adımları sabit ana bilgisayar ve iletişim ek yüklerini çarpıcı biçimde açığa çıkaran Fashion-MNIST üzerindeki LeNet üzerinde sınıyoruz.

<!--en:6f57d25f-->
PyTorch içinde ayrıca sabit şekilli çekirdeklerin kararlı durum hızlarında çalışması için tf32 matris çarpımlarını ve cuDNN evrişim otomatik ayarlamasını etkinleştiriyoruz:

<!--en:6bd38a5b-->
## Bölmenin Üç Yolu

<!--en:abd15161-->
Bir model ve mini yığını, aygıtlar arasında üç temel biçimde bölümlenebilir (:numref:`fig_splitting`):

<!--en:80373bdc-->
* **Veri paralelliği** modeli her aygıtta çoğaltır, mini yığını aygıtlar arasında böler ve adım başına bir kez gradyanları toplar. Tek bir GPU'ya sığan her model için çalışır; ancak her aygıt fp32 Adam eğitim durumunun $16N$ baytının tamamını yine kendi belleğinde tutar (:numref:`sec_memory_precision`).

<!--en:b0c529d2-->
* **Ardışık düzen paralelliği** katman dizilimini aygıtlar arasında böler; aşama sınırlarında aktivasyonları ileri, gradyanları ise geri aktarır (Alıştırma :exref:`ex_mg-pipeline`).

<!--en:81c691df-->
* **Tensör paralelliği** tekil ağırlık matrislerini aygıtlar arasında böler (2012 yılında AlexNet'in 3 GB kapasiteli iki GPU'ya bölünmesi gibi :cite:`Krizhevsky.Sutskever.Hinton.2012`) ve katman başına birkaç kez iletişim kurar (:numref:`sec_sharding` içinde Alıştırma :exref:`ex_mgp-tensor`).

<!--en:10cc3507-->
![Her aygıtın hücreleri kendi renginde gösterilmek üzere bir modeli iki aygıta bölmenin üç yolu: modeli çoğaltıp yığını bölmek (veri paralelliği), katman dizilimini bölmek (ardışık düzen paralelliği), her katmanın genişliğini bölmek (tensör paralelliği).](../img/mdl-perf-splitting.svg)

<!--en:5b69a774-->
## Elle Veri Paralelliği

<!--en:3dd20e5e-->
$k$ aygıt üzerindeki tek bir veri paralel adım dört aşamadan oluşur (:numref:`fig_data_parallel`): Mini yığını $k$ eşit parçaya bölün, her parçanın gradyanını kendi aygıtında hesaplayın, her aygıtın toplamı tutması için $k$ gradyanı bir tüm-indirgemeyle toplayın ve her aygıtta özdeş parametre güncellemesini uygulayın. Tüm kopyalar özdeş parametrelerden başlayıp özdeş güncellemeler uyguladığından ağırlıkları bir daha hiç kopyalamadan eşzamanlı kalırlar.

<!--en:e294a3f3-->
![İki GPU üzerinde tek bir veri paralel adım. Mini yığını bölün, her kopyada özdeş ileri ve geri geçişleri çalıştırın, bir tüm-indirgemeyle gradyanları toplayın ve ardından her yerde özdeş güncellemeyi uygulayın.](../img/mdl-perf-data-parallel.svg)

<!--en:be48cf4e-->
### Model ve Veri

<!--en:4cdae828-->
Aygıtlar arası her kopyalamanın açıkça görünmesi için LeNet modelini (:numref:`sec_lenet`, ReLU aktivasyonları ve He ilklemesiyle) açık bir parametre tensörleri listesinin fonksiyonu olarak yazıyoruz. Modelin 61 706 adet fp32 parametresi 247 KB, 60 000 Fashion-MNIST eğitim görüntüsü ise 188 MB yer kaplar; bu boyut, ana bilgisayardan veri yüklemenin süre ölçümlerimize hiç karışmaması için veri kümesinin bir kopyasını her GPU'da tutmaya yetecek kadar küçüktür.

<!--en:707c5cc7-->
En az iki GPU'nun kullanılabilir olduğunu doğruluyor, Fashion-MNIST eğitim ayrımını her iki aygıta (`train_data`) çoğaltıyor ve aşağıdaki tüm deneyler için paylaşımlı tek bir `base` parametre ilklemesi çekiyoruz:

<!--en:284f4fee-->
JAX içinde çoklu aygıt dizileri `NamedSharding` ve `PartitionSpec` aracılığıyla adlandırılmış bir aygıt *örgüsü* (mesh) üzerine yerleştirilir (`P('data')` öncü ekseni
`'data'` örgü ekseni boyunca parçalarken `P()` dizinin tamamını her aygıtta çoğaltır).

<!--en:24c16821-->
### Yayın ve Tüm-İndirgeme

<!--en:56eaa878-->
*Yayın* (broadcast) başlangıç parametrelerini her aygıta bir kez kopyalar; *tüm-indirgeme* ise her aygıttan birer tensörü toplar ve toplamı her aygıtta bırakır.

<!--en:e8dd4a50-->
Basit bir *yıldız* tüm-indirgeme yazıyoruz (aygıt 0 tüm tensörleri toplar, birbiriyle toplar ve sonucu geri kopyalar).

<!--en:ed1ea4a6-->
`jax.lax.psum` (işi NCCL'ye devreder) ile birlikte `jax.shard_map` kullanıyoruz.

<!--en:7b090196-->
Aygıt 0 üzerine `[1.0, 1.0]` ve aygıt 1 üzerine `[2.0, 2.0]` yerleştirip her iki aygıtın da eleman bazlı `[3.0, 3.0]` toplamını aldığını kontrol ederek `allreduce` fonksiyonunu sınayabiliriz:

<!--en:e6ff71be-->
### Veri Paralel Adım

<!--en:b61d3f92-->
$k$ adet eşit boyutlu parçayla parça başı ortalama kayıp gradyanlarının $k$ tanesinin ortalaması, tam mini yığın gradyanına eşittir (Alıştırma :exref:`ex_mg-normalization`). Her tüm-indirgeme çağrısı ileti boyutundan bağımsız sabit bir gecikme getirdiğinden LeNet'in 10 gradyan tensörünü tek bir düz vektörde birleştiriyor ve adım başına tek bir tüm-indirgeme yapıyoruz. Saf aygıt hesaplamasının süresini ölçebilmek için `communicate=False` geçirmek tüm-indirgemeyi atlar.

<!--en:6b9ff784-->
### Tek Adımlık Kontrol

<!--en:9bca71b5-->
Herhangi bir süre ölçümüne geçmeden önce iki GPU üzerindeki tek bir veri paralel adımın, aynı 256 örnek üzerinde tek bir GPU'daki tek bir adımla aynı parametre güncellemesini ürettiğini doğruluyoruz ($k$ değerine bölmeyi unutmak gibi hataları tf32 altındaki evrişim algoritması farklarının gizlememesi için katı fp32 aritmetiği kullanıyoruz).

<!--en:429026e7-->
Tek GPU ve iki GPU güncellemeleri fp32 yuvarlama hatası (~$10^{-7}$) sınırları içinde birbiriyle örtüşür.

<!--en:d5c96c4c-->
## Halka Tüm-İndirgeme

<!--en:af82eaaf-->
Yıldız tüm-indirgeme tüm trafiği aygıt 0 üzerinden yönlendirerek $S$ boyutlu bir gradyan için merkez aygıtı $(k-1)S$ bayt gönderip almaya zorlar. Eklediğimiz her aygıtla merkezin yükü büyürken diğer aygıtların her biri her iki yönde yalnızca $S$ bayt işler (:numref:`fig_star_vs_ring`, sol).

<!--en:46a1ceb4-->
![$k = 4$ için yıldız ve halka tüm-indirgeme trafiği. Yıldızın merkezi $(k-1)S$ bayt gönderip alır; halkada ise her aygıt her $k$ için $2S$ değerinden küçük olan $2(k-1)S/k$ bayt gönderip alır.](../img/mdl-perf-star-vs-ring.svg)

<!--en:8fc151ff-->
*Halka tüm-indirgeme* :cite:`Patarasuk.Yuan.2009,Sergeev.Del-Balso.2018` merkezi ortadan kaldırır. $k$ aygıtı mantıksal bir halka halinde dizer ve her aygıtın $S$ baytlık gradyanını $S/k$ baytlık $k$ parçaya bölüp her biri $k - 1$ adımdan oluşan iki evre çalıştırarak trafiği aralarında eşit dağıtır (:numref:`fig_ring_allreduce`):

<!--en:319ceb4a-->
1. **İndirge-dağıt (reduce-scatter):** $k - 1$ adımın her birinde her aygıt ardılına bir parça gönderir ve öncülünden aldığı parçayı kendi yerel kopyasına ekler. $k - 1$ adım sonunda her aygıt, birbirinden farklı tek bir parçanın eksiksiz toplamını tutar.

<!--en:2c314b1d-->
2. **Tüm-topla (all-gather):** Bir başka $k - 1$ adım boyunca tamamlanmış parçalar, her aygıt toplanmış $k$ parçanın tamamını tutana dek halka etrafında dolaşır.

<!--en:58410af4-->
Her aygıt evre başına $(k-1)S/k$ bayt, yani toplamda şu kadar veri gönderir:

<!--en:8d2c9861-->
Aygıt başına trafik $k = 2$ durumunda $S$ kadardır ve halkaya kaç aygıt katılırsa katılsın kesin olarak $2S$ değerinin altında kalır. Üstelik bu iki evre tek başına da yararlıdır: Parçalı eğitim (:numref:`sec_sharding`), toplanmış gradyanları bölümlemek için indirge-dağıt ve parçalanmış ağırlıkları bir araya getirmek için tüm-topla işlemlerini kullanır.

<!--en:9c031675-->
![Dört GPU üzerinde adım adım hesaplanan halka tüm-indirgeme. İndirge-dağıt, halka etrafında aygıt başına bir parça biriktirir; ardından tüm-topla tamamlanan parçaları dağıtır. Her hücre bir parçanın dört katkıdan kaçını tuttuğunu sayar, dolayısıyla 4 tutan bir parça tamamlanmıştır. Çerçeveli hücre bir GPU'nun o adımda aldığı parçadır ve son paneldeki halka hangi GPU'nun hangisine gönderim yaptığını gösterir.](../img/mdl-perf-ring-allreduce.svg)

<!--en:ddb14c22-->
Hem her aygıtta biriken parçaları hem de aygıt başına gönderilen toplam bayt sayısını (`sent`) izleyerek iki evreli halkayı NumPy içinde gerçekleştiriyoruz:

<!--en:77aaad12-->
$k \in \{2, 4, 8, 16\}$ aygıt boyunca 1024 kayan noktalı rastgele vektörler üzerinde `ring_allreduce` fonksiyonunu sınamak, her aygıtın $2(k-1)S/k$ bayt göndererek tam toplamı aldığını doğrular:

<!--en:4d58eb34-->
Aygıt başına bayt sayısı $2S$ ile sınırlı kalsa da bir halka her biri sekme başı başlatma gecikmesi ödeyen $2(k-1)$ ardışık sekme yürütür. Çok sayıda GPU üzerindeki küçük iletiler için toplu iletişim kütüphaneleri $\log_2 k$ derinlikli ağaç algoritmalarına geçer (Alıştırma :exref:`ex_mg-latency`).

<!--en:a0b49ef3-->
## İletişim Maliyeti ve Ölçekleme

<!--en:c1c8b928-->
### Tek Bir Adım İçin Maliyet Modeli

<!--en:6778fe69-->
Gecikme-bant genişliği modeline göre :cite:`Hockney.1994,Thakur.Rabenseifner.Gropp.2005` her tüm-indirgeme çağrısı sabit bir $\alpha$ başlatma gecikmesi artı her aygıtın gönderdiği bayt başına $\beta_{\textrm{link}}$ süresi (tüm-indirgeme *veri yolu bant genişliğinin* tersi) öder. Örtüşme olmaksızın $B$ küresel yığını ve $c$ tüm-indirgeme çağrısıyla $k$ aygıt üzerindeki bir adım şu kadar sürer:

<!--en:373725b9-->
Burada $k = 1$ için $c = 0$ olur. İkinci bir aygıt adımı yalnızca $t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) > c\alpha + S\,\beta_{\textrm{link}}$ olduğunda kısaltır.

<!--en:57c2f1e9-->
### Tüm-İndirgemenin Gecikmesi ve Bant Genişliği

<!--en:4955fec1-->
İki GPU üzerinde 1 kayan noktalı tüm-indirgemeyle $\alpha$ gecikmesini ve $2^{26}$ kayan noktalı (268 MB) tüm-indirgemeyle $\beta_{\textrm{link}}$ değerini ölçüyoruz:

<!--en:c49eb477-->
:eqref:`eq_dp_cost` ile verilen ifadenin gradyan kaynaştırma kazancını öngörüp öngörmediğini sınamak için LeNet'in 10 gradyan tensörünü (toplam $S = 247$ KB) ayrı ayrı ($c = 10$) ve tek bir düz vektörde birleştirilmiş olarak ($c = 1$) tüm-indirgemeden geçiriyoruz; iki ölçüm $9\alpha$ kadar farklı çıkmalıdır:

<!--en:5ebeb0fe-->
247 KB büyüklüğündeki bir gradyan için fazladan dokuz ileti zarfı ($9\alpha$), içlerindeki tüm baytlardan daha pahalıya mal olur; üretim düzeyindeki veri paralel kütüphanelerin iletişimden önce küçük gradyanları büyük kovalara doldurmasının nedeni budur (:numref:`sec_multi_gpu_concise`).

<!--en:7de54855-->
### Bir ve İki GPU Üzerinde LeNet

<!--en:1e23d648-->
LeNet modelini iki GPU üzerinde çalıştırmadan önce 256 örneklik bir mini yığın için tek GPU üzerindeki yerel iş yükünün profilini çıkaralım:

<!--en:e997b6f6-->
Adımın büyük bölümünde GPU boştur: 256 yığın boyutunda LeNet ek yük sınırlıdır; dolayısıyla adım süresi ana bilgisayar sevk süresi olan $h_{\textrm{step}}$ değerine eşittir. Sonuç olarak tek GPU üzerinde yığını 256'dan 128'e yarılamak adım süresini neredeyse hiç değiştirmezken iki GPU'yu tek bir ana bilgisayar iş parçacığından sürmek yaklaşık $2 h_{\textrm{step}}$ sürer (:numref:`fig_one_launcher`):

<!--en:c32b8cd2-->
$t_{\textrm{dev}}(B/k)$ aygıt hesaplama süresinin yanına tek ana bilgisayar sevk tabanı olan $k\,h_{\textrm{step}}$ terimini eklemek, :eqref:`eq_dp_cost` ifadesini şu biçime inceltir:

<!--en:3d2e3ee2-->
![Önce GPU 0, ardından GPU 1 işini sevk eden tek bir ana bilgisayar olarak çizilmiş, iki GPU üzerindeki ana bilgisayar sınırlı bir adım. Ana bilgisayar diğerine hizmet verirken her GPU boşta bekler; bu yüzden çekirdekleri kısa süren bir adım yaklaşık $2h_{\textrm{step}}$ ana bilgisayar süresi artı gradyan alışverişi kadar zaman alır.](../img/mdl-perf-one-launcher.svg)

<!--en:52a3b2b4-->
Her iki tahmini de uçtan uca sınamak için `orders` içindeki önceden üretilmiş her örnek permütasyonu başına bir dönem çalıştıran ve (ilk dönem hariç) ortalama adım süresi ile doğrulama doğruluğunu döndüren bir `train` eğitim döngüsü yazıyoruz:

<!--en:baaf108c-->
Şimdi `train` fonksiyonunu 256 küresel yığın boyutunda $k \in \{1, 2\}$ GPU üzerinde beş dönem çalıştırıyor ve ölçülen iki GPU'lu adım süresi `t_step[2]` değerini hem saf :eqref:`eq_dp_cost` tahminiyle hem de tek başlatıcılı :eqref:`eq_dp_one-launcher` modeliyle karşılaştırıyoruz:

<!--en:81bfecd0-->
Her iki çalıştırma da aynı test doğruluğuna ulaşır ve :eqref:`eq_dp_one-launcher` iki GPU'lu yavaşlamayı isabetle öngörür: 256 yığın boyutunda LeNet'in gradyan alışverişi çok küçüktür (~0.1 ms) ve asıl darboğaz iki GPU'yu tek bir ana bilgisayar başlatıcısından beslemektir.

<!--en:a925d5e9-->
### Güçlü ve Zayıf Ölçekleme ile Daha Büyük Mini Yığınlar

<!--en:3271f9db-->
Çoklu GPU kıyaslamaları iki uzlaşımdan birini izler: *Güçlü ölçekleme*, $k$ büyürken $B$ küresel yığınını sabit tutar (aynı adımı daha hızlı bitirmeyi hedefler); *zayıf ölçekleme* ise küresel yığın $kb$ olarak büyüyecek biçimde GPU başına $b$ yığınını sabit tutar (örnek/s cinsinden $k\times$ iş hacmi hedefler, ancak daha büyük küresel yığınlar optimizasyon dinamiklerini değiştirir, :numref:`sec_batch_size`). Güçlü ölçekleme *Amdahl yasasının* :cite:`Amdahl.1967` rejimidir: Adımın paralelleşmeyen kısmı (burada ana bilgisayar başlatıcısı ve gradyan alışverişi), kaç GPU eklersek ekleyelim hızlanmayı sınırlar. Zayıf ölçekleme ise *Gustafson yasasının* :cite:`Gustafson.1988` rejimidir: İş yükü işlemci sayısıyla birlikte büyüdüğünde seri kısım ona kıyasla küçülür ve iş hacmi artmaya devam edebilir.

<!--en:d63a11c9-->
:eqref:`eq_dp_one-launcher` uyarınca ikinci bir GPU, zayıf ölçekleme iş hacmini ($2\,t(1)/t(2) > 1$) şu koşulda iyileştirir:

<!--en:8b28db30-->
$t_{\textrm{dev}}(b) \le h_{\textrm{step}}$ olduğunda ikinci bir GPU hiçbir zaman yardımcı olmaz; $t_{\textrm{dev}}(b)$ değeri $2h_{\textrm{step}}$ ve alışveriş süresini aştığında ise hızlanma 2 değerine yaklaşır. Bunu GPU başına $b \in \{256, 4096, 32768\}$ örnek boyunca sınıyoruz:

<!--en:2a68a27e-->
$b = 256$ düzeyinde ikinci GPU hiçbir hızlanma sağlamaz; $b = 32{,}768$ düzeyinde ise aygıt işi $2h_{\textrm{step}}$ ve 247 KB gradyan alışverişini katbekat aşarak iş hacmini öngörüldüğü gibi neredeyse iki katına çıkarır.

<!--en:30ac03ff-->
## Özet

<!--en:2259d3b8-->
Veri paralelliği modeli $k$ aygıtta çoğaltır, aygıt başına mini yığının $1/k$ kadarı üzerinde gradyan hesaplar ve güncellemeden önce gradyanları bir tüm-indirgemeyle toplar. Halka tüm-indirgeme toplamı bir indirge-dağıt ve ardından gelen bir tüm-topla evresine ayırarak $2(k-1)$ sekme boyunca aygıt başına $2(k-1)S/k < 2S$ bayt gönderir. :eqref:`eq_dp_one-launcher` ile verilen adım maliyet modelimiz aygıt hesaplama süresini, tek ana bilgisayar sevk yükü $k\,h_{\textrm{step}}$ değerini, çağrı başı gecikme $c\alpha$ terimini ve bant genişliği maliyeti $2(k-1)S\beta_{\textrm{link}}/k$ ifadesini birleştirerek küçük gradyan tensörlerini uç uca eklemenin neden $9\alpha$ tasarruf sağladığını ve ikinci bir GPU'nun eğitimi neden ancak GPU başı hesaplama süresi hem ana bilgisayar sevkini hem de iletişimi aştığında hızlandırdığını açıklar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:3664279c-->
1. **Veri paralelliği ve ardışık düzen paralelliği karşılaştırması.** $B$ yığın boyutuyla iki GPU üzerinde fp32 biçiminde eğitilen, $d$ genişliğinde ek girdisiz $L$ doğrusal katmandan oluşan bir dizilimi ele alın. Veri paralelliği tüm ağırlık gradyanlarını tüm-indirgemeden geçirir; iki aşamalı ardışık düzen paralelliği (:numref:`fig_splitting`) ise her GPU'ya $L/2$ katman yerleştirir ve kesim noktasından ileriye $B \times d$ aktivasyon, geriye ise gradyan gönderir.
    1. Her şemada adım başına aktarılan baytları sayın, $L = 32, d = 4096, B = 256$ için ikisini de hesaplayın ve veri paralelliğinin daha az bayt taşıması için $(B, L, d)$ üzerindeki koşulu bulun.
    1. Yığın $m$ adet ardışık düzen mikro yığınına bölündüğünde :cite:`Huang.Cheng.Bapna.ea.2019`, iki aşamalı bir ardışık düzende her GPU'nun kabarcık (boşta kalma) oranını türetin ve $m = 1$ ile $m = 8$ için hesaplayın.
   :exlabel:`ex_mg-pipeline`

<!--en:7d330d70-->
2. **Gradyan normalleştirme.** $B$ örneklik bir yığının $k$ parçası üzerinde iki veri paralel gradyan reçetesini karşılaştırın: Reçete A her aygıtta örnek başı kayıpları toplar, aygıtlar arasında gradyanları toplar ve $B$ değerine böler; Reçete B ise her aygıtta örnek başı kayıpların ortalamasını alır ve $k$ aygıt gradyanının ortalamasını alır.
    1. Tüm parçalar $B/k$ örnek tuttuğunda her iki reçetenin de tam yığın ortalama gradyanını bire bir verdiğini gösterin.
    1. Belirteçler üzerinden ortalama kayıp alan bir dil modelinde iki parçanın 3000 ve 1000 belirteç tuttuğunu varsayın. Reçete B'nin her parçadaki bir belirtece atadığı bağıl ağırlığı bulun ve Reçete B'yi eşit olmayan belirteç sayıları için de tam sonuç verecek biçimde değiştirin.
   :exlabel:`ex_mg-normalization`

<!--en:4a712844-->
3. **Güçlü ölçekleme hızlanması.** Parça hesaplama süresini $t_{\textrm{compute}}(s) = t_0 + s\,t_1$ olarak modelleyin ve $\alpha$ terimini ihmal edin; böylece sabit $B$ küresel yığınında :eqref:`eq_dp_cost` uyarınca şu ifadeyi elde ederiz:
   $$t_{\textrm{step}}(k) = t_0 + \frac{B\,t_1}{k} + \frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}.$$
    1. Güçlü ölçekleme hızlanması $R(k) = t_{\textrm{step}}(1) /
       t_{\textrm{step}}(k) > 1$ eşitsizliğinin tek bir $k > 1$ için sağlanmasının ancak ve ancak tüm $k > 1$ değerleri için sağlanmasıyla mümkün olduğunu gösterin ve $\lim_{k \to \infty} R(k)$ limitini bulun.
    1. $N = 11.2$ milyon fp32 parametresi, $t_0 = 2$ ms, $t_1 = 0.2$ ms/örnek ve $B = 256$ için 20 GB/s ve 5 GB/s veri yolu bant genişliklerinde $R(2)$, $R(4)$ ve $\lim_{k \to \infty} R(k)$ değerlerini hesaplayın ve herhangi bir hızlanma elde etmek için gereken en düşük veri yolu bant genişliğini bulun.
    1. Gradyanlar bf16 biçiminde iletildiğinde ($S$ yarıya indiğinde) 5 GB/s hızında $R(4)$ ve $\lim_{k \to \infty} R(k)$ değerlerini yeniden hesaplayın.

<!--en:af35d421-->
4. [code] **Elle halka tüm-indirgeme.** ●
    1. Her biri $S$ bayt tutan $k$ aygıt için yıldız ve halka tüm-indirgemede taşınan toplam baytları ve en yoğun aygıtın gönderip aldığı baytları karşılaştırın. $k$ adet çift yönlü bağlantının tamamı eşzamanlı çalıştığında ve tüm aktarımlar tek bir ortak veri yolunu sırayla paylaştığında sürelerinin oranını tahmin edin.
    1. `chunk` ve açık `.to()` kopyalarını kullanarak PyTorch içinde `ring_allreduce(data)` fonksiyonunu gerçekleştirin, $k \in \{2, 3, 4\}$ için `allreduce` ile doğrulayın ve $k = 2$ ile $k = 4$ durumlarında aygıt başına 64 milyon kayan noktalı sayı üzerinde her ikisini de kıyaslayın.

<!--en:62688d4b-->
4. [code] **Elle halka tüm-indirgeme.** ●
    1. Her biri $S$ bayt tutan $k$ aygıt için yıldız ve halka tüm-indirgemede taşınan toplam baytları ve en yoğun aygıtın gönderip aldığı baytları karşılaştırın. $k$ adet çift yönlü bağlantının tamamı eşzamanlı çalıştığında ve tüm aktarımlar tek bir ortak veri yolunu sırayla paylaştığında sürelerinin oranını tahmin edin.
    1. `jax.lax.ppermute` ve `jax.lax.axis_index` kullanarak `jax.shard_map` içinde `ring_allreduce` fonksiyonunu gerçekleştirin, $k \in \{2, 4\}$ için `jax.lax.psum` ile doğrulayın ve aygıt başına 64 milyon kayan noktalı sayı üzerinde kıyaslayın.

<!--en:635629a4-->
5. **Tüm-indirgemede gecikme.** ● $n$ baytlık tek bir sekme $\alpha_{\textrm{hop}} + n\,\beta_{\textrm{link}}$ sürüyorsa $2(k-1)$ adımlık halka tüm-indirgeme
   $$t_{\textrm{ring}} = 2(k-1)\left(\alpha_{\textrm{hop}} + \frac{S}{k}\,\beta_{\textrm{link}}\right),$$
   sürerken ikili ağaç tüm-indirgeme ($S$ baytlık $2\log_2 k$ adımda yukarı toplama ve aşağı yayın) şu kadar sürer:
   $$t_{\textrm{tree}} = 2\log_2 k \left(\alpha_{\textrm{hop}} + S\,\beta_{\textrm{link}}\right).$$
    1. Her algoritmanın gecikme ve bant genişliği terimlerinin $k$ ile nasıl ölçeklendiğini karşılaştırın. $k = 8$, $\alpha_{\textrm{hop}} = 10$ µs ve 20 GB/s veri yolu bant genişliği için altında ağacın daha hızlı olduğu kesişim ileti boyutu $S$ değerini bulun.
    1. $k = 2$ durumunda yarı performans ileti boyutu $S_{1/2}$ değerini (sabit gecikmenin aktarım süresine eşit olduğu boyut) $\alpha$ ve $\beta_{\textrm{link}}$ cinsinden ifade edin, :numref:`subsec_mg-accounting` içindeki ölçümlerinizden hesaplayın ve :numref:`sec_multi_gpu_concise` içindeki gradyan kovası boyutlarıyla karşılaştırın.
   :exlabel:`ex_mg-latency`

<!--en:50e76aef-->
[Tartışmalar](https://d2l.discourse.group/t/36791)

<!--en:8fa21526-->
Sıfırdan dağıtık toplu iletişimler ve veri paralelliği<br>**paralellik sınıflandırması · yayın ve tüm-indirgeme · halka tüm-indirgeme · adım maliyet modeli · güçlü ve zayıf ölçekleme**

<!--en:6036df64-->
::: {.slide title="İkinci GPU Bir Adımı Gerçekte Ne Zaman Kısaltır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:0130dcac-->
- **Hesaplama kazancı:** $B$ örneklik bir mini yığını $k$ GPU arasında bölmek, her GPU'nun yerel ileri ve geri iş yükünü $B/k$ örneğe indirir.

<!--en:a88ab654-->
- **İletişim ve başlatma vergisi:** $k$ adet GPU'nun tamamı $S$ baytlık gradyanlarını PCIe üzerinden toplamalıdır (kart üstü $1\text{ TB/s}$ DRAM karşısında $\le 32\text{ GB/s}$) ve tek iş parçacıklı bir ana bilgisayar döngüsü $k \cdot h_{\textrm{step}}$ öder.

<!--en:6b7ec50b-->
- **Başabaş kuralı:** İkinci bir GPU bir adımı **ancak ve ancak** tasarruf edilen hesaplama süresi, GPU'lar arası aktarım artı eklenen sevk yükünü aşıyorsa hızlandırır.

<!--en:f97bd025-->
::: {.slide title="Eğitimi Aygıtlar Arasında Bölmenin Üç Yolu"}

<!--en:35e676d9-->
[Paralellik Sınıflandırması]{.kicker}

<!--en:0c46952d-->
- **Veri paralelliği (DP):** Tam modeli (`fp32` Adam için $16N$ bayt) her GPU'da çoğaltır, mini yığını yığın ekseni boyunca parçalar ve adım başına bir kez **tüm-indirgeme** ile gradyan alışverişi yapar.

<!--en:1733e9c3-->
- **Ardışık düzen ve tensör paralelliği (PP / TP):** Model tek bir karta sığmayacak kadar büyük olduğunda modelin derinliğini (katman aşamaları) veya genişliğini (tekil ağırlık matrisleri) GPU'lar arasında bölümler ve katman sınırlarında aktivasyonları iletir.

<!--en:b2f1f30a-->
::: {.slide title="Veri Paralel Bir Eğitim Adımının Anatomisi"}

<!--en:58145270-->
[Veri Paralelliği]{.kicker}

<!--en:a3376b57-->
- **Adım başına dört aşama:** (1) $B$ örneklik mini yığını $B/k$ örneklik $k$ ayrık parçaya bölün; (2) her GPU üzerinde ileri ve geri geçişleri bağımsız çalıştırın; (3) $k$ yerel gradyanı bir **tüm-indirgeme** ile toplayın; (4) her GPU üzerinde özdeş optimize edici adımını uygulayın.

<!--en:e0992976-->
- **Eşadım ağırlık değişmezi:** Tüm kopyalar yayınlanan aynı parametrelerden başlayıp özdeş gradyan güncellemeleri uyguladığından ağırlıkları yeniden yayınlamaya gerek kalmadan sonsuza dek özdeş kalır.

<!--en:5c85d900-->
::: {.slide title="Yayın ve Tüm-İndirgeme İlkel İşlemleri"}

<!--en:c1bde34a-->
[Toplu İletişim İlkelleri]{.kicker}

<!--en:e8e87cfb-->
Veri paralelliği, $k$ aygıt genelinde iki toplu iletişim işlemine dayanır:

<!--en:a48921b1-->
- **`broadcast(params, devices)`:** Başlangıç model parametrelerini eğitimin başında aygıt $0$ üzerinden $k$ aygıtın tamamına bir kez kopyalar.

<!--en:7fd2e9d9-->
- **`allreduce(grads)`:** Her $j \in \{0, \ldots, k-1\}$ aygıtından bir $x_j$ tensörünü toplar ve $\sum_{j=0}^{k-1} x_j$ tam toplamını **her** aygıtta bırakır.

<!--en:c7b24d55-->
::: {.slide title="k Eşit Parça Üzerinde Tam Gradyan Ortalaması"}

<!--en:8a5e0542-->
[Matematiksel Değişmez]{.kicker}

<!--en:250ec16c-->
- **$k$ değerine bölmek zorunludur:** Her aygıt $B/k$ örnek üzerinden yerel bir $\mathbf{g}_j$ ortalama kayıp gradyanı hesapladığından ve `allreduce` bunların **toplamını** aldığından $k$ değerine bölmek tam küresel gradyanı geri verir.

<!--en:fcab0862-->
- **Unutulursa sessiz hata:** $1/k$ çarpanını unutmak öğrenme oranını sessizce $k$ ile çarpar ($k\eta$) ve çökmeden yakınsamayı bozar.

<!--en:0f836653-->
::: {.slide title="Tek Adımlık Gradyan Kontrolü: 1 GPU ve 2 GPU"}

<!--en:2796e9c9-->
[Doğrulama Disiplini]{.kicker}

<!--en:44de2b4d-->
Herhangi bir çoklu GPU döngüsünün süresini ölçmeden önce bire bir aynı başlangıç ağırlıklarından $B = 256$ Fashion-MNIST görüntüsü üzerinde $1$ GPU ve $2$ GPU ile (`tf32` yuvarlaması olmadan katı `float32` biçiminde) tek bir SGD adımı çalıştırıyoruz:

<!--en:449a1999-->
Tek GPU ve iki GPU parametre güncellemeleri `float32` kayan nokta yuvarlaması sınırında ($\sim 10^{-2}$ güncelleme büyüklüğüne karşı $\sim 10^{-7}$) uyuşarak parça dilimleme, kayıp ölçekleme, tüm-indirgeme ve $1/k$ bölme işlemlerimizin tam olduğunu kanıtlar.

<!--en:4265deab-->
::: {.slide title="Yıldız Tüm-İndirgeme Neden Merkez Aygıtta Darboğaz Yaratır?"}

<!--en:03d92745-->
[Yıldız ve Halka Topolojisi]{.kicker}

<!--en:26ed6763-->
- **Yıldız tüm-indirgeme (merkezde $O(kS)$):** Aygıt $0$, $S$ boyutlu $(k-1)$ gradyan tensörünü toplar, birbiriyle toplar ve $(k-1)$ kopyayı geri dağıtır ($S=4\text{ GB}$ ve $k=4$ için $12\text{ GB}$ gönderim/alım).

<!--en:c1434770-->
- **Halka tüm-indirgeme (GPU başına $< 2S$):** $k$ adet GPU'nun tamamı $S/k$ parçalarını mantıksal bir halka etrafında $2(k-1)$ adımda dolaştırır ve her biri $\frac{2(k-1)}{k}S$ bayt gönderir ($k=4$ için $6\text{ GB}$).

<!--en:c48463af-->
- **Bant genişliği en uygunluğu:** GPU başına halka trafiği $k \to \infty$ iken bile $2S$ sınırının altında kalır.

<!--en:c07dd61c-->
::: {.slide title="Halka Tüm-İndirgeme: İndirge-Dağıt ve Ardından Tüm-Topla"}

<!--en:fd58ed5e-->
[Halka Tüm-İndirgeme]{.kicker}

<!--en:f45c6ee7-->
- **$S/k$ boyutlu parçalar üzerinde $k - 1$ adımlık iki evre:**
  1. **İndirge-dağıt ($k-1$ sekme):** Her GPU halka komşusuna bir $S/k$ parçası gönderir ve gelen parçayı yerel arabelleğine ekler; $k-1$ sekme sonunda her GPU **kendine özgü tek bir $1/k$ parçanın tam toplamını** tutar.
  2. **Tüm-topla ($k-1$ sekme):** Tamamlanan $S/k$ parçaları her GPU toplanmış $k$ parçanın tümünü tutana dek toplama yapılmaksızın halka etrafında dolaşır.

<!--en:4b347960-->
::: {.slide title="Halka Trafiğinin (< 2S) ve Ardışık Sekme Sayısının Doğrulanması"}

<!--en:e400b837-->
[Halka Benzetimi]{.kicker}

<!--en:c44b87b5-->
$2(k-1)$ halka adımının her biri GPU başına $S/k$ baytlık bir parça iletir; böylece GPU başına gönderilen toplam bayt $\frac{2(k-1)}{k} S < 2S$ olur:

<!--en:25a8f556-->
- **Bant genişliği ve gecikme ödünleşimi:** Halka tüm-indirgeme büyük tensörler için bant genişliği açısından en uygundur ($k$ büyürken $S$, $k$ sayısından bağımsızdır); ancak her biri $\alpha_{\textrm{hop}}$ başlatma gecikmesi ödeyen $2(k-1)$ ardışık sekme yürütür. Çok sayıda GPU üzerindeki küçük iletilerde NCCL $2\log_2 k$ sekmeli ağaçlara geçer.

<!--en:327b9a1f-->
::: {.slide title="Paralel Bir Adım İçin Gecikme-Bant Genişliği Maliyet Modeli"}

<!--en:d5c9f8ce-->
[Adım Maliyet Modeli]{.kicker}

<!--en:0399a6cd-->
Hockney'nin gecikme-bant genişliği modelini kullandığımızda her tüm-indirgeme çağrısı sabit bir $\alpha$ başlatma gecikmesi artı aygıt başına gönderilen bayt başına $\beta_{\textrm{link}}$ aktarım süresi (tüm-indirgeme *veri yolu bant genişliğinin* tersi) öder:

<!--en:d6c28674-->
- **$t_{\textrm{compute}}(B/k)$:** $B/k$ örneklik bir parça üzerindeki yerel ileri geçiş, geri geçiş ve optimize edici süresi.

<!--en:76af33da-->
- **$c\,\alpha$:** Adım başına $c$ ayrı tüm-indirgeme çağrısı boyunca ödenen sabit başlatma ek yükü ($k = 1$ olduğunda $c = 0$).

<!--en:50128092-->
- **$\frac{2(k-1)}{k} S \beta_{\textrm{link}}$:** GPU başına toplam $S$ gradyan baytı için bayt aktarım süresi.

<!--en:0cca0108-->
- **$k = 2$ ne zaman $k = 1$ durumunu geçer:** İkinci bir GPU adımı yalnızca $t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) > c\alpha + S\beta_{\textrm{link}}$ koşulu sağlanıyorsa kısaltır.

<!--en:e786ebde-->
::: {.slide title="Toplu İletişim Gecikmesi α ve Bant Genişliği β_link Ölçümü"}

<!--en:37794ebb-->
[Bağlantı Kalibrasyonu]{.kicker}

<!--en:e844cf9e-->
İki RTX 4090 arasında 1 kayan noktalı ($4\text{ B}$) tüm-indirgemeyle $\alpha$ gecikmesini ve $2^{26}$ kayan noktalı ($268\text{ MB}$) tüm-indirgemeyle $\beta_{\textrm{link}}$ değerini kalibre ediyoruz:

<!--en:df4de7d7-->
- **Veri yolu bant genişliği neden $32\text{ GB/s}$ sınırının çok altındadır:** Tüketici sınıfı RTX 4090 kartlarında NVLink ve PCIe eşler arası erişim bulunmadığından GPU'lar arası her bayt PCIe üzerinden ana bilgisayar DRAM belleğine girer ve tekrar PCIe üzerinden hedef GPU'ya çıkar.

<!--en:52d411b4-->
::: {.slide title="Küçük Gradyan Tensörleri Neden Birleştirilmelidir?"}

<!--en:c132dbe1-->
[Zarflar ve Baytlar]{.kicker}

<!--en:b7f6d050-->
LeNet, toplamda $61{,}706$ adet `float32` parametresi ($S = 247\text{ KB}$) tutan $10$ parametre tensörüne (5 ağırlık, 5 ek girdi) sahiptir. Bunları tek tek ($c = 10$) veya tek bir düz vektörde birleştirerek ($c = 1$) tüm-indirgemeden geçirmek bire bir aynı $247\text{ KB}$ veriyi taşır:

<!--en:541113b8-->
**Bedel zarflardadır ($9\alpha$):** $247\text{ KB}$ boyutundaki bir gradyan için $S\beta_{\textrm{link}} \lesssim 100\,\mu\text{s}$ olduğundan fazladan $9$ tüm-indirgeme başlatmak, başlatma gecikmesinde tüm gradyan baytlarını aktarmaktan daha fazla zaman harcar. İletişimden önce küçük gradyanları daima kaynaştırın veya kovalayın.

<!--en:17ac7de7-->
::: {.slide title="LeNet Profili: Ek Yük Sınırlı Tek GPU Adımı"}

<!--en:fa4587d3-->
[Yerel Adım Profili]{.kicker}

<!--en:f803ccc6-->
LeNet modelinin $B = 256$ küresel yığın boyutunda iki GPU üzerindeki süresini ölçmeden önce tek GPU üzerindeki yerel hesaplamasının (`communicate=False`) profilini çıkarıyoruz:

<!--en:b8ff765a-->
- **Ana bilgisayar sevki baskındır:** GPU adımın yalnızca küçük bir kesrinde meşguldür; $B = 256$ düzeyinde LeNet **ek yük sınırlı** olduğundan tek GPU adım süresini GPU aritmetiği değil ana bilgisayar başlatma süresi $h_{\textrm{step}}$ belirler.

<!--en:803b901b-->
::: {.slide title="Tek Başlatıcı Darboğazı: İkiye Katlanan Ana Bilgisayar İşi"}

<!--en:b30a8bf2-->
[Ana Bilgisayar Sevk Tavanı]{.kicker}

<!--en:c3e0796f-->
- **Ek yük sınırlı bir yığını yarıya indirmek hiçbir şey kazandırmaz:** $1$ GPU üzerinde $b = 128$, $b = 256$ ile neredeyse bire bir aynı $h_{\textrm{step}}$ süresini alır.

<!--en:1405e196-->
- **$k$ adet GPU'yu süren tek ana bilgisayar iş parçacığı:** Tek bir Python döngüsü çekirdekleri önce GPU 0, ardından GPU 1 aygıtına sevk ettiğinde ana bilgisayar başlatma süresi $k \cdot h_{\textrm{step}}$ olarak ölçeklenir.

<!--en:c67dc654-->
::: {.slide title="İki GPU'lu LeNet Yavaşlamasını Tahmin Etme ve Ölçme"}

<!--en:a1c34195-->
[Yavaşlamanın Muhasebesi]{.kicker}

<!--en:f281d737-->
$t_{\textrm{compute}}(B/k)$ yerine $\max(k\,h_{\textrm{step}},\, t_{\textrm{dev}}(B/k))$ koymak hem tek iş parçacıklı ana bilgisayar sevkini hem de aygıt yürütmesini hesaba katar:

<!--en:0fbb5176-->
$B = 256$ küresel yığınında iki GPU, tek bir GPU'dan **neredeyse $2\times$ daha yavaş** çalışır; bunun nedeni $247\text{ KB}$ gradyan alışverişi ($\sim 0.1\text{ ms}$) değil, tek ana bilgisayar başlatıcısının iki karta iş göndermek için $2h_{\textrm{step}}$ harcamasıdır.

<!--en:35e03507-->
::: {.slide title="Güçlü Ölçekleme ve Zayıf Ölçekleme Uzlaşımları"}

<!--en:c8157c1f-->
[Ölçekleme Yasaları]{.kicker}

<!--en:941bd99a-->
- **Güçlü ölçekleme (sabit $B$ küresel yığını, $b = B/k$):** Tam gradyan istatistiklerini korur ve tek adım duvar süresini $k\times$ kısaltmayı hedefler; ancak $k$ büyüdükçe iletişime kıyasla GPU başı hesaplamayı küçültür.

<!--en:4b5af0f2-->
- **Zayıf ölçekleme (sabit $b$ GPU başı yığın, $B = kb$):** Kritik yığın boyutu $b_{\textrm{noise}}$ sınırına tabi olmak üzere $k\times$ iş hacmine ($\text{examples/s}$) ulaşmak için GPU başı hesaplamayı sabit tutar.

<!--en:4d0e9f05-->
::: {.slide title="Daha Büyük Mini Yığınlarla Ölçekleme Eşiğini Aşma"}

<!--en:215ac1d4-->
[Ek Yükleri Amorti Etme]{.kicker}

<!--en:389de016-->
GPU başına $b$ yığın boyutunu $256 \to 4{,}096 \to 32{,}768$ biçiminde artırmak, aygıt yürütme süresi $t_{\textrm{dev}}(b)$ değerini hem $2h_{\textrm{step}}$ hem de $\alpha + S\beta_{\textrm{link}}$ gradyan alışverişinin ötesine taşır:

<!--en:7d12281b-->
- **Üç belirgin rejim:** $b = 256$ için $t_{\textrm{dev}} \ll h_{\textrm{step}}$ (kazanç yok); $b = 4{,}096$ için $t_{\textrm{dev}}$, $h_{\textrm{step}}$ değerini geçmeye başlar; $b = 32{,}768$ için aygıt hesaplaması hem ana bilgisayar sevkine hem de $247\text{ KB}$ tüm-indirgemeye egemen olarak iki GPU üzerinde **$\sim 2\times$ ($1.97\text{--}1.98\times$) zayıf ölçekleme hızlanması** sağlar.

<!--en:692ecd07-->
::: {.slide title="Kavram Kontrolü: Tüm-İndirgeme Trafiği ve Çoklu GPU Hızlanması"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:e8e390cf-->
İki somut ölçekleme sorusunu yanıtlamak için çoklu GPU maliyet modelimizi kullanın:

<!--en:694faba1-->
1. 1 milyar parametreli bir GPT ($N = 10^9$, `float32` gradyanlar $S = 4\text{ GB}$), $k = 8$ GPU üzerinde eğitiliyor. **Yıldız tüm-indirgeme** ve **halka tüm-indirgeme** altında en yoğun GPU adım başına kaç bayt gönderir?

<!--en:3dda73ed-->
2. 1 milyar parametreli GPT'nin bir adımının `bfloat16` biçiminde GPU başına ulaşılan $35\text{ TFLOP/s}$ hızda küresel olarak $32{,}768$ belirteç ($6N\text{ FLOPs/token}$) işlediğini varsayın. İletişim örtüşmesi olmaksızın GPU'lar arası veri yolu bant genişliği (a) $10\text{ GB/s}$ ve (b) $2.5\text{ GB/s}$ olduğunda $k = 2$ GPU'nun $1$ GPU'ya göre güçlü ölçekleme hızlanması nedir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:d54608a4-->
1. **Yıldız merkezi $(k-1)S = 7 \times 4 = \mathbf{28\text{ GB}}$ gönderir** (ve $28\text{ GB}$ alır). **Halka ise GPU başına $\frac{2(k-1)}{k}S = \frac{14}{8} \times 4 = \mathbf{7\text{ GB}}$ gönderir** ($4\times$ daha az tepe aygıt trafiği ve kesin olarak $< 2S = 8\text{ GB}$).

<!--en:c882b4d1-->
2. **1 GPU hesaplama süresi:** $\frac{6 \times 10^9 \times 32{,}768}{3.5 \times 10^{13}} \approx \mathbf{5.6\text{ s}}$. **2 GPU hesaplama süresi:** $2.8\text{ s}$ artı $S\beta_{\textrm{link}}$ ($k=2$ durumu $\frac{2(1)}{2}S = 4\text{ GB}$ gönderir):
   - **(a) $10\text{ GB/s}$ hızında:** $t_{\textrm{comm}} = 0.4\text{ s} \implies t_{\textrm{step}}(2) = 3.2\text{ s} \implies \textrm{Speedup} = 5.6 / 3.2 = \mathbf{1.75\times}$.
   - **(b) $2.5\text{ GB/s}$ hızında:** $t_{\textrm{comm}} = 1.6\text{ s} \implies t_{\textrm{step}}(2) = 4.4\text{ s} \implies \textrm{Speedup} = 5.6 / 4.4 = \mathbf{1.27\times}$.

<!--en:4e361800-->
::: {.slide title="Özet: Toplu İletişimler, Halka Tüm-İndirgeme ve Maliyet Modelleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:81b0acd6-->
| Kavram / mekanizma | Matematiksel biçim / kural | Değer / davranış | Çoklu GPU eğitimindeki rolü |

<!--en:64aa1861-->
| **Veri paralelliği** | $\mathbf{g} = \frac{1}{k}\sum_{j=1}^k \mathbf{g}_j$ | $k$ GPU'da $16N$ durumu çoğaltır | $B$ yığınını $B/k$ boyutlu $k$ parçaya böler; adımda bir kez gradyan toplar |

<!--en:ecbfabea-->
| **Tek adımlık kontrol** | $\|\Delta \boldsymbol{\theta}_{k=2} - \Delta \boldsymbol{\theta}_{k=1}\|_\infty$ | Gerçek `fp32` içinde $\le 10^{-7}$ | Unutulan $1/k$ bölmesini veya parça dilimleme hatalarını yakalar |

<!--en:7db98ac0-->
| **Halka tüm-indirgeme** | İndirge-dağıt + tüm-topla | $\frac{2(k-1)}{k}S < 2S$ bayt/GPU | Trafiği $2(k-1)$ sekmede $k$ GPU arasında eşit dağıtır |

<!--en:8814ff88-->
| **Adım maliyet modeli** | $\max(kh_{\textrm{step}}, t_{\textrm{dev}}) + c\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$ | $\beta_{\textrm{link}} = 1 / \textrm{bus BW}$ | GPU eklemenin adımı ne zaman hızlandırıp yavaşlatacağını öngörür |

<!--en:c4cdbb08-->
| **Gradyan kaynaştırma** | $c$ tensörü birleştir $\to 1$ arabellek | $(c - 1)\alpha$ gecikme tasarrufu | Küçük gradyanlar için tensör başı başlatma ek yükünü kaldırır |

<!--en:934a4b19-->
| **Güçlü ve zayıf ölçekleme** | Sabit $B$ ve sabit $b = B/k$ | Hızlanma $t(1)/t(k)$ ve $k t(1)/t(k)$ | Daha hızlı tekil adımları daha yüksek toplam iş hacminden ayırır |
