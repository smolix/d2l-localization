<!--en:158dbceb-->
# Örnekleyiciler, Ters Çevirme ve Düzenleme

<!--en:acaeef46-->
Bir difüzyon örnekleyicisinin her adımı skor veya hız ağını bir kez değerlendirir; dolayısıyla bir görüntü üretmenin hesaplama maliyeti adım sayısıyla doğrusal olarak büyür. :numref:`sec_diffusion-images` içinde olasılık akışı ODE'sinin 50 Euler adımı, yirmide bir maliyetle 1000 adımlı atasal zincirin Fréchet uzaklığına (FD) yaklaşmıştı. :numref:`sec_diffusion-gaussian-paths` içindeki eğitim regresyonu çok adımlı bileşik dağılımlara değil yalnızca tekil $t$ zaman noktalarındaki $\mathbf{x}_t$ marjinal dağılımlarına dayandığından, eğitilmiş tek bir ağ stokastik ve deterministik ters süreçlerden oluşan sürekli bir aileyi destekler (:cite:`Song.Meng.Ermon.2020`).

<!--en:78243f30-->
Bu bölümde *gürültü giderici difüzyon örtük modeli* (DDIM) ailesini türetiyor, deterministik üyesinin ($\eta = 0$) $(\bar{\mathbf{x}}, \bar\sigma)$ koordinatlarında olasılık akışı ODE'si üzerindeki Euler yöntemiyle çakıştığını gösteriyor ve birinci mertebe (Euler/DDIM), ikinci mertebe (Heun) ve çok adımlı (Adams-Bashforth / DPM-Solver++) çözücüleri adım bütçeleri ve zaman ızgaraları boyunca karşılaştırıyoruz. Son olarak deterministik ODE'nin tersinirliğini görüntüden gürültüye ters çevirme, gizil aradeğerleme, kısmi gürültülendirmeli düzenleme ve sıfır örnekli iç boyama için kullanıyoruz.

<!--en:ca9307f2-->
## Deterministik ve Stokastik Örnekleyiciler

<!--en:1b424c95-->
:numref:`sec_diffusion-integration` içindeki iki örnekleyici, yani atasal zincir ve Euler yöntemi, biri her adımda taze gürültü eklerken diğeri hiç eklemese de ağı aynı biçimde okur. Bir Gauss yolunun $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ noktasında ağ, temiz nokta için bir $\hat{\mathbf{x}}_0$ tahmini ve gürültü için bir $\hat{\boldsymbol\epsilon}$ tahmini verir ve bunların her biri diğerini belirler:

<!--en:c68879b7-->
Ağ neyi tahmin etmek üzere eğitilmiş olursa olsun, :numref:`sec_diffusion-integration` içindeki `d2l.make_pred` onu herhangi bir gürültü düzeyinde bu ikiliyi döndüren bir `pred(x, alpha, sigma)` fonksiyonuna dönüştürür ve bu bölümün örnekleyicileri bundan başka hiçbir şey okumaz.

<!--en:215a7914-->
### DDIM Ailesi ve Euler Yöntemi

<!--en:e9438683-->
Bir $t$ zamanı ve daha erken bir $s < t$ zamanı alın. $t$ anından $s$ anına giden bir örnekleyici adımı, $\mathbf{x}_t$ gibi dağılmış bir noktayı $\mathbf{x}_s$ gibi dağılmış bir noktaya dönüştürmelidir; regresyon bundan başka hiçbir kısıt koymaz. $\mathbf{x}_t
= \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ yazın, $0$ ile $\sigma_s$ arasında bir $\tilde\sigma$ gürültü ölçeği seçin ve şu tanımı yapın:

<!--en:7072320c-->
burada $\boldsymbol\xi$, $\boldsymbol\epsilon$ gürültüsünden bağımsızdır. İki gürültü varyansının toplamı $\sigma_s^2$ değerine eşittir; bu nedenle $\mathbf{x}_0$ verildiğinde $\mathbf{x}_s$ noktası her $\tilde\sigma$ için doğru dağılıma sahiptir ve $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t \mathbf{x}_0) /
\sigma_t$ olduğundan her $\tilde\sigma$ seçimi $\mathbf{x}_t$ noktasından $\mathbf{x}_s$ noktasına giden bir adım tanımlar. Örnekleyici $\mathbf{x}_0$ ve $\boldsymbol\epsilon$ yerine ağın tahminlerini koyar:

<!--en:2b3153c0-->
Bu adım tahmin edilen temiz noktayı tahmin edilen gürültüyle birlikte $s$ düzeyine taşır ve o gürültünün bir kısmını taze gürültüyle değiştirir. :citet:`Song.Meng.Ermon.2020` taze kısmı bir $\eta \geq 0$ şiddetiyle ölçer:

<!--en:ffb608c3-->
Burada $\mathrm{SNR} =
\alpha^2 / \sigma^2$ olmak üzere $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s < 1$ değerindedir. $\eta = 1$ noktasında $\tilde\sigma^2$, :numref:`sec_diffusion-gaussian-paths` gürültülendirme zinciri altında $\mathbf{x}_t$ ve $\mathbf{x}_0$ verildiğinde $\mathbf{x}_s$ değişkeninin varyansıdır (Alıştırma :exref:`ex_samplers-forward-step`). Adım bu durumda gerçek değerlerin yerine tahminleri koyarak o zincirin sonsal dağılımından örnekleme yapar. $\eta = 0$ değerinde ise içeri hiç taze gürültü girmez ve adım deterministiktir. Örneklerini yoğunluklardan oluşan bir zincir yerine gürültüden tanımlı bir gönderimle belirlediği için örtük olarak adlandırılan *gürültü giderici difüzyon örtük modeli* (DDIM) budur.

<!--en:0b73c700-->
`ddim_sample`, bir döngünün düzeyler arasında örnek üzerinde işlem yapabilmesi için `t_end` noktasında (varsayılan olarak veride) duracak biçimde herhangi bir `pred(x, alpha, sigma) -> (x0, eps)` tahmin edicisiyle `path.grid` ızgarası üzerinde DDIM ailesini çalıştırır.

<!--en:461df87b-->
Uzun bir deterministik adım ne kadar hata yapar? Varyans koruyan yol üzerinde bizzat kendisi standart Gauss dağılımlı olan veriyi ele alın. Bu durumda $\mathbf{x}_t$ her zaman anında standart Gauss dağılımlıdır; dolayısıyla tam bir örnekleyici hiçbir noktayı yerinden oynatmamalıdır. Tam tahminler $\hat{\mathbf{x}}_0 = \alpha_t
\mathbf{x}_t$ ve $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x}_t$ biçimindedir ve $t = 1$ anından $t = 0$ anına atılan tek bir deterministik adım $\hat{\mathbf{x}}_0
= \alpha_1 \mathbf{x}_1$ döndürür: $\alpha_1 \approx 0.0066$ olduğundan tüm bulut kendi ortalamasına çöker. Adım boyunca gürültü tahmini sabit tutulur, oysa tam yörünge boyunca değişir.

<!--en:27c57093-->
$\eta = 0$ değerinde adım $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 +
\sigma_s \hat{\boldsymbol\epsilon}$ biçimindedir; bu da :numref:`sec_diffusion-integration` içinde `ode_sample` fonksiyonunun attığı adımdır. Orada türetilen $\bar{\mathbf{x}} =
\mathbf{x} / \alpha_t$ ve $\bar\sigma_t = \sigma_t / \alpha_t$ koordinatlarında adım şöyle yazılır:

<!--en:bc0b235f-->
yani $d\bar{\mathbf{x}} / d\bar\sigma =
\hat{\boldsymbol\epsilon}$ olasılık akışı ODE'sinin tek bir Euler adımıdır ve yukarıdaki $\kappa$ oranı da yalnızca $\bar\sigma_s / \bar\sigma_t$ kesridir. Öyleyse her Gauss yolu üzerinde DDIM, Euler yöntemidir ve $\eta = 0$ seçildiğinde aynı düzeyler üzerindeki `ddim_sample` ile `ode_sample` iki farklı koordinat sisteminde aynı fonksiyonu hesaplar. :numref:`sec_mdl-ddim-guidance` bu eşdeğerliği iki uç durumla birlikte ispatlar: tek bir veri noktası her uzunluktaki adımla hatasız tümleştirilir, çünkü o zaman $\hat{\boldsymbol\epsilon}$ her yörünge boyunca sabittir; Gauss verisi ise her adımda büzülür (:numref:`fig_mdl-dyn-ddim-strides`).

<!--en:548b0480-->
### Taze Gürültü ve Uzun Adımlar

<!--en:840ca763-->
Tek bir ağ her $\eta$ değerine hizmet ediyorsa hangi şiddeti kullanmalıyız? $f = \tilde\sigma^2 / \sigma_s^2$ tanımıyla :eqref:`eq_diffusion-ddim-step` adımı şöyle okunur:

<!--en:7cb0f626-->
Ailenin her üyesi temiz tahmini $s$ düzeyine aynı biçimde yerleştirir; eşlik eden gürültü varyansının $f$ kadarı tazedir. İnce bir ızgarada $\eta = 1$ değerinde bile $f$ küçüktür; on adımlık bir ızgarada ise $\eta = 1$ örnekleyicisi her adımda gürültünün büyük kısmını yenisiyle değiştirir.

<!--en:b0ca4de4-->
Taze gürültü lehine güçlü bir argüman vardır. :numref:`sec_diffusion-integration` içindeki atasal adım birinci mertebeden mevcut $p_t$ dağılımını yerinde bırakıp sapan noktaları ona geri çeken bir Langevin adımı ile olasılık akışı ODE'sinin bir Euler adımına ayrışır; gürültü enjekte edip marjinalleri koruyan her ters süreç aynı biçimde ayrışır (:numref:`sec_mdl-time-reversal`). Bu nedenle stokastik bir örnekleyici durumunu sürekli modelin dağılımına doğru geri çeker ve bir adımda yapılan hata bir sonraki adımda kısmen unutulabilir. Deterministik bir örnekleyici ise yapılan her hatayı sonuna kadar taşır.

<!--en:fa20a712-->
Aleyhine de aynı güçte bir argüman vardır. Langevin çekişi kısa adımlar için geçerli bir önermedir. Uzun bir adım boyunca tam ters geçiş Gauss dağılımından çok uzaktır (:numref:`sec_diffusion-integration` içindeki Alıştırma :exref:`ex_gaussian-paths-gaussian-reversal`) ve uzun bir stokastik adım kendine ait yeni bir hata ekler. Küçük bütçelerde deterministik örnekleyici kazanmalıdır; adımlar kısaldığında stokastik olanın onu geçip geçmediğini :numref:`subsec_diffusion-samplers-quality` içinde görüntüler üzerinde ölçeceğiz. :numref:`fig_diffusion-two-samplers` karışım üzerinde ailenin her iki ucunu da gösterir.

<!--en:3536d68d-->
![Tam tahmin ediciyle üç modlu karışım üzerinde DDIM ailesinin iki ucu; varyans koruyan yol üzerinde $t = 1$ anındaki üç başlangıç noktasından (çemberler) $t = 0$ anına (çarpılar) 200 adım, eğitim verisi gri renkte. (a) $\eta = 0$ değerinde her başlangıç düzgün bir eğri izleyerek bir moda girer. (b) $\eta = 1$ değerinde yollar tırtıklıdır ve burada üç yoldan ikisi (a) panelindekinden farklı bir modda son bulur; her yolun gürültünün baskın olduğu ilk yarısı soluk çizilmiştir. Her ikisi de $t = 0$ anında aynı dağılımı üretir.](../img/mdl-diffusion-two-samplers.svg)

<!--en:bff31552-->
İki stokastik örnekleyiciyi birbirinden ayrı tutmak gerekir. Atasal zincir ileri adımın $\sigma_t^2 - (\alpha_t / \alpha_s)^2
\sigma_s^2$ varyansını eklerken, $\eta = 1$ seçeneği $\sigma_s^2 / \sigma_t^2$ çarpanı kadar daha küçük olan sonsal varyansı ekler. İkisi de aynı ortalamaya gider. Dolayısıyla atasal zincir bu ailenin bir üyesi değildir: koruduğu gürültü ile eklediği gürültünün varyansları toplamı $\sigma_s^2$ değerini aşar. Peki hangi varyans doğrudur? Genel durumda hiçbiri. Veri tek bir nokta olduğunda $\mathbf{x}_t$ durumu $\mathbf{x}_0$ hakkında hiçbir kuşku bırakmadığından sonsal varyans tamdır; varyans koruyan yol üzerindeki standart Gauss verisi içinse ileri adım varyansı tamdır. Koordinat başına varyansı birin altında olan, yani gürültüden daha dar verilerde en iyi Gauss varyansı bu ikisinin arasında yer alır; daha geniş verilerde ise ileri adım varyansını bile aşabilir (Alıştırma :exref:`ex_samplers-optimal-variance`). Bin adımlı bir ızgarada bu çarpan her iki varyansın da çok küçüldüğü son birkaç adım dışında bire yakındır, bu yüzden seçim neredeyse hiç fark yaratmaz; elli adımda ise fark yaratır.

<!--en:4539a4a9-->
## Daha Az Adım

<!--en:4970bfe2-->
Birinci mertebe bir yöntem adım büyüklüğüyle orantılı bir hata yapar; dolayısıyla adım atlamak doğruluğu öngörülebilir bir biçimde düşürür. Bu kaybı önce tam olarak hesaplayabildiğimiz yerde ölçüyor, ardından daha iyi yöntemlerin ve daha iyi yerleştirilmiş adımların bunun ne kadarını geri kazandığını soruyoruz. Baştan bir uyarı: görüntüler üzerinde bulacağımız sayılar küçük tek bir modele aittir ve bir sonraki modele doğrudan taşınmaz. Onları bulan yordam ise taşınır.

<!--en:e0621817-->
### Ortak Örnek Üzerinde Adım Atlama

<!--en:724835e1-->
Sonsal ortalamasını ve onunla birlikte tam $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ çiftini her düzeyde hesaplayabildiğimiz :numref:`sec_diffusion-denoising` içindeki üç modlu `mix` karışımına dönüyoruz; `pred_exact` bu ikiliyi örnekleyicilerin arayüzüne sarar. 20 000 başlangıç noktası ve aynı sayıda veri noktası çekiyor, ardından verinin *yayılımını*, yani bir noktanın en yakın mod merkezine olan ortalama karesel uzaklığını (:numref:`sec_diffusion-denoising`) yazdırıyoruz. Her mod koordinat başına $0.25$ varyansa sahip olduğundan yayılım $0.5$ değerinin hemen altındadır.

<!--en:5d8e08cc-->
Tam tahmin ediciyle, aynı başlangıçtan çıkan on adımlı bir örnek ile bin adımlı bir örnek arasındaki her fark büyük adımların hatasıdır ve birinci mertebe bir yöntemde adım sayısı her iki katına çıktığında bu hata yarıya inmelidir. Varyans koruyan ızgara üzerinde 5 ile 1000 arasında adımla DDIM çalıştırıyor, bin adımlı örneklere olan ortalama uzaklığı ve yayılımı yazdırıyoruz; $\eta = 0$ yayılımının yanında aynı başlangıçlardan çıkan $\eta = 1$ ve atasal zincir yayılımları durur.

<!--en:11c8d4a0-->
Uzaklık, öngörüldüğü gibi adım sayısı her iki katına çıktığında yarıya iner: modların yaklaşık beş birim ayrı durduğu bir ölçekte beş adımda yaklaşık 0.4, on adımda 0.2 ve elli adımda 0.04. Hatanın bir de yönü vardır. On adımda deterministik örneklerin yayılımı verinin 0.47 ile 0.48 arasındaki değerine karşılık yaklaşık 0.38 olur ve sol paneldeki bulutlar arkalarındaki veriden gözle görülür biçimde daha sıkıdır. Uzun bir adım gürültü tahminini adım başındaki değerinde sabit tutar; bu da Gauss verisinde her zaman gereğinden fazla gürültü siler (Alıştırma :exref:`ex_samplers-gaussian-data`); gürültü modları birbirinden ayıracak kadar küçüldüğünde ise karışımın her modu koordinat başına $0.25$ varyanslı Gauss verisi gibi davranır.

<!--en:01a4c406-->
Stokastik örnekleyiciler her iki yönde de hedefi ıskalar. On adımda $\eta = 1$ modları daha da büzerek yaklaşık 0.32 yayılıma indirirken, atasal zincir onları verinin de ötesine, yaklaşık 0.52 değerine yayar. Gürültü ekleyen $\eta = 1$ seçeneğinin hiç gürültü eklemeyen $\eta = 0$ seçeneğinden daha sıkı bitmesi ilk bakışta şaşırtıcıdır. Ailenin her üyesi aynı $\sigma_s^2$ bütçesini korunan gürültü ile taze gürültü arasında böler. Gauss verisi için temiz tahmin ve gürültü tahmini $\mathbf{x}_t$ durumunun pozitif katlarıdır; dolayısıyla korunan gürültü temiz tahminle aynı doğrultuda hizalanır ve bir çapraz terim üzerinden yayılımına eklenir. Taze gürültü ise ikisinden de bağımsızdır ve kendi varyansından başka hiçbir şey eklemez. Bu nedenle kaba bir ızgarada $\eta = 1$ seçeneğinin yaptığı gibi bütçeyi korunan gürültüden taze gürültüye kaydırmak örneği daraltır (bunu Alıştırma :exref:`ex_samplers-gaussian-data` ispatlar). Atasal zincir $\eta = 1$ kadar gürültü korur ama bütçenin ötesinde taze gürültü ekler; bu fazlalık gürültüden daha dar bir moda değil gürültü kadar geniş bir veriye uyar. İnce ızgaralarda üç örnekleyici de verinin yayılımına ulaşır. Her iki yönde de hata yapabilen bir istatistik büyüklüğüyle örnekleyicileri sıralayamaz; bu yüzden görüntüler üzerinde her iki yöndeki hatayı da cezalandıran bir puan kullanırız.

<!--en:0d6b50b6-->
### İkinci Mertebe ve Adım Izgarası

<!--en:cf3519d3-->
Euler yöntemi bir adım boyunca eğimi sabit tutar; bu yüzden tüm çalıştırma üzerindeki hatası yalnızca adım büyüklüğüyle orantılı olarak düşer. Heun yöntemi (:numref:`sec_mdl-euler-runge-kutta`) Euler adımını bir deneme adımı olarak atar, deneme noktasında eğimi yeniden değerlendirir ve iki eğimin ortalamasıyla ilerler:

<!--en:aba03f99-->
Adım başına iki değerlendirme karşılığında hatası adım büyüklüğünün karesiyle düşer. Standart Gauss verisi için gürültü tahmini $\hat{\boldsymbol\epsilon} = \bar\sigma \bar{\mathbf{x}} / (1 +
\bar\sigma^2)$ olur ve tam akış $\bar{\mathbf{x}}$ konumunu $\sqrt{(1 + \bar\sigma_s^2) / (1 + \bar\sigma_t^2)}$ ile çarpar. $\bar\sigma_t =
1$ düzeyinden $\bar\sigma_s = 0.5$ düzeyine tam çarpan $0.791$ iken Euler adımı $0.75$, Heun adımı ise $0.80$ verir: hatalar $0.041$ ve $0.009$, yani iki kat değerlendirme karşılığında yaklaşık dörtte bir hatadır. İki uç adımda ikinci bir eğim alınamaz. $\bar\sigma = 0$ düzeyinde tahmin edilecek gürültü kalmamıştır; $\bar\sigma = \infty$ düzeyinden atılan bir adım ise sonsuz uzunluktadır ve yalnızca $\hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$ biçiminde yazılabilir. Bu nedenle $\bar\sigma = 0$ düzeyine inen son adım ve $\bar\sigma = \infty$ düzeyinden başlayan ilk adım birer Euler adımıdır; `heun_sample`, $n$ adım üzerinde $2n - 1$ değerlendirme, doğrusal yol üzerindeki saf gürültüden başlandığında ise $2n - 2$ değerlendirme harcar.

<!--en:c31e1113-->
İkinci değerlendirmenin işe yarayıp yaramayacağı adımların nereye konduğuna bağlıdır. Tam alana sahip tek boyutlu bir karışım üzerinde eşit aralıklı ızgaradaki Heun yöntemi yaklaşık kırk değerlendirmenin altında Euler yöntemine yenilirken, veriye doğru sıklaştırılmış bir ızgarada her bütçede kazanır; aynı sıklaştırma ise Euler yönteminin hatasını iki kattan fazla artırır (:numref:`sec_mdl-sampling-learned-dynamics`). :citet:`Karras.Aittala.Aila.ea.2022` daha önceki örnekleyicilerin birlikte yaptığı iki seçimi, yani yöntemin mertebesi ile adımların yerleşimini birbirinden ayırmış ve $\bar\sigma^{1/\rho}$ büyüklüğünü eşit aralıklarla dizerek adımları veriye doğru sıklaştırmıştır:

<!--en:7a98d71a-->
ardından $[-1, 1]$ aralığındaki görüntüler için $\bar\sigma_{\max} = 80$, $\bar\sigma_{\min} = 0.002$ ve $\rho = 7$ ile $\bar\sigma = 0$ düzeyine son bir adım atılır. `make_pred` her düzeyi ağın kendi zamanına çevirdiği için ızgara eğitim yolundan bağımsız bir örnekleyici seçimidir. `edm_grid` bu düzeyleri döndürür ve `heun_sample` herhangi bir düzey listesi boyunca Heun adımları atar. Üç seçimin onar adımlı ızgarasını yazdırıyoruz: varyans koruyan yolda zamanda eşit aralıklı, doğrusal yolda zamanda eşit aralıklı ve Karras ve arkadaşlarının *Elucidating the Design Space of Diffusion-Based Generative Models* makalesinden ötürü EDM ızgarası adını verdiğimiz ızgara.

<!--en:7c7180ce-->
Zamanda eşit aralıklı olan ızgaralar $\bar\sigma$ cinsinden birbirine hiç benzemez. Varyans koruyan ızgara on adımının dördünü $152$ ile $6.1$ arasında harcar ve veriye $0.34$ düzeyinden iner. Doğrusal ızgara $9$ üzerindeki her yeri sonsuzdan atılan tek bir adımla geçer ve yedi adımı $4$ ile $0.11$ arasında harcar. EDM ızgarası $80$ düzeyinden başlar, yine dört adımını $4$ üzerinde harcar ve son üç düzeyini $0.12$ altına sıkıştırır. Bir modele hangi dağılımın uyacağı düzeylere bakılarak okunamaz; aşağıda bunu görüntüler üzerinde ölçüyoruz.

<!--en:298b0b39-->
### Üstel Tümleştiriciler ve Çok Adımlı Çözücüler

<!--en:536b5947-->
Heun yöntemi ikinci mertebeye ulaşmak için adım başına ikinci bir değerlendirmeye ihtiyaç duyar. Daha ucuz bir yol kullandığımız koordinatlardan başlar ve aslında baştan beri bu yolda yürüdüğümüz ortaya çıkar. $\mathbf{x}$ koordinatlarında olasılık akışı ODE'sinin $\mathbf{x}$ cinsinden doğrusal olan ve ağa hiçbir borcu bulunmayan bir kısmı vardır: örneğin varyans koruyan yol üzerinde sürüklenme, $\beta(t)$ gürültü çizelgesinin hızı olmak üzere skor ne olursa olsun $\mathbf{x}$ durumunu $\tfrac12\beta(t)$ hızında küçültür. Bu doğrusal kısmın tam çözümü üstel bir sönüm, burada $\alpha_t$ çarpanıdır ve $\alpha_t$ ile bölmek onu ortadan kaldırır. Geriye kalan $d\bar{\mathbf{x}} /
d\bar\sigma = \hat{\boldsymbol\epsilon}$ denklemi yalnızca ağı içerir. Doğrusal kısmı tam olarak tümleştirip yalnızca ağın terimini yaklaşık hesaplamak *üstel tümleştirici* fikridir (:cite:`Zhang.Chen.2023,Lu.Zhou.Bao.ea.2022`). Adım boyunca $\hat{\boldsymbol\epsilon}$ tahminini sabit tutan DDIM bunun birinci mertebe üyesidir; dolayısıyla DDIM'yi Euler yöntemi gibi gösteren koordinat dönüşümü zaten bu çözücülerin ana fikriydi. Yüksek mertebeli üyeler yalnızca $\hat{\boldsymbol\epsilon}$ değerinin adım boyunca nasıl değişmesine izin verdikleri bakımından ayrılır. DPM-Solver (:cite:`Lu.Zhou.Bao.ea.2022`) onu $\log \bar\sigma$ cinsinden adımın orta noktasında ikinci kez değerlendirir (Alıştırma :exref:`ex_samplers-dpm-solver`).

<!--en:779a3e66-->
İkinci değerlendirmeden kaçınılabilir. Bir önceki adım az önce ayrıldığımız düzeyde $\hat{\boldsymbol\epsilon}$ değerini zaten hesaplamıştır ve *çok adımlı* bir yöntem bunu yeniden kullanır: son iki tahminden mevcut adımın ortasına doğru $\hat{\boldsymbol\epsilon}$ değerini doğrusal olarak dışdeğerler. Mevcut adım için $\Delta = \bar\sigma_s - \bar\sigma_t$, önceki adım için $\Delta'$ ve başlangıçlarındaki tahminler için $\hat{\boldsymbol\epsilon}_t$ ile $\hat{\boldsymbol\epsilon}'$ yazıldığında ikinci mertebe Adams-Bashforth adımı şöyledir:

<!--en:cbc435ea-->
Gürültü tahmini bir adımdan diğerine değişmediğinde bu doğrudan DDIM olur; aksi halde düzeltme adım başına tek bir değerlendirmeyle değişimi izler. İlk adımın önceki tahmini yoktur ve bir Euler adımıdır; $\Delta'$ değerinin sonsuz olduğu $\bar\sigma = \infty$ başlangıcından hemen sonraki adım da öyledir. DPM-Solver++(2M) (:cite:`Lu.Zhou.Bao.ea.2025`) aynı fikri temiz görüntü tahminine uygular ve $\log \bar\sigma$ cinsinden dışdeğerleme yapar; on ile yirmi beş değerlendirme arasında kendisi ve türevleri olağan tercihtir. `multistep_sample` herhangi bir düzey listesi boyunca yukarıdaki adımı atar.

<!--en:e2465226-->
### Görüntülerde Değerlendirme Sayısına Karşı Kalite

<!--en:f5619541-->
Görüntülerde alan veriden öğrenilir. :numref:`sec_diffusion-images` içindeki sınıfa koşullu U-Net modelini (yaklaşık 1.2 milyon parametre) tek bir GPU üzerinde birkaç dakika süren on bin güncelleme boyunca doğrusal yolun hızı üzerinde eğitiyoruz. Etiketlerinin onda biri boş etiketle değiştirilir ve örneklemeyi ağırlıklarının hareketli ortalamasından yaparız. Bölümün geri kalanına bu tek ağ hizmet eder. Yönlendirmesız örnekleyiciler (aşağıda $\gamma = 1$) her sınıfı eşit sıklıkta ister ($i$ mod 10 sınıfı için $i$ örneği), kılavuzlamalı olanlar ($\gamma > 1$) boş etiketi de değerlendirir, ters çevirme ve düzenleme ise her görüntüye kendi etiketini verir.

<!--en:604989db-->
1000 örneği `d2l.FeatureCNN` özniteliklerinde (:numref:`sec_diffusion-images`) 1000 test görüntüsüne olan Fréchet uzaklığı (FD) ile puanlıyoruz. Bu boyutta iki gerçek görüntü kümesi bile birbirine karşı 1'in biraz altında puan alır ve puan bir görüntü çekilişinden diğerine 0.15 ile 0.2 arasında oynar (:numref:`subsec_diffusion-fd-reference`). Bu nedenle her ölçüm tüm örnekleyicilerin paylaştığı 1000 gürültü görüntüsünden oluşan üç çekiliş üzerinde eşleştirilmiş olarak tekrarlanır ve ortalama artı-eksi yarı aralık biçiminde bildirilir; taban değeri ise test görüntülerini diğer üç gerçek kümeyle karşılaştırır. Yarı aralıkların içinde kalan bir fark gerçek bir fark değildir. `fd_runs` bir sonraki alt bölümde kullanacağımız bir $\gamma$ kılavuzlama ölçeği de alır; $\gamma = 1$ yalın koşullu alandır.

<!--en:2e1878d0-->
Taban yaklaşık 0.9 düzeyindedir. İlk tablo yukarıda açık bırakılan soruyu zamanda eşit adımlarla varyans koruyan yol üzerinde yanıtlar; böylece $\eta = 0$ ile DDIM yukarıda yazdırılan ilk ızgara üzerindeki Euler yöntemidir. Gürültü, deterministik bir örnekleyicinin sonuna kadar taşıdığı hataları düzeltiyorsa adımlar kısaldıkça $\eta = 1$ ve atasal zincir $\eta = 0$ düzeyine yaklaşmalı ve bin adımdan önce onu geçmelidir.

<!--en:fe584eee-->
Ona yaklaşırlar ama hiçbir zaman geçemezler. İki yüz adıma kadar her bütçede $\eta = 0$, yarı aralıkların çok dışında kalacak biçimde $\eta = 1$ seçeneğinden üçte bir ile neredeyse yarı yarıya daha düşük puan alır; bin adımda üçü birbirine yaklaşık 0.2 mesafe içinde, yaklaşık 1.3 ile 1.5 arasında biter. Bu modelde taze gürültü hiçbir zaman yardımcı olmamıştır: hiçbir bütçede stokastik bir örnekleyici $\eta = 0$ seçeneğini yarı aralıkların ötesinde geçememiş, bin adımda atasal zincir onunla yalnızca berabere kalmıştır. Yüz adıma kadar en çok atasal zincir kaybeder; elli adımda yaklaşık 8 ile 11 arasında puan alarak on adımlı DDIM'den (5'in biraz üzeri) bile kötü kalır. İleri adım varyansı gürültü kadar geniş veriye uygundur; oysa gürültü küçüldüğünde bir giysi neredeyse tamamen belirlenmiştir ve fazla varyans beneklenme olarak görünmelidir; bir sonraki alt bölümün sonundaki görüntü satırları bunu açıkça gösterir. DDIM'nin kendisi yüz adımdan sonra yaklaşık onda bir kadar değişir ve elli adımda yirmide bir değerlendirmeyle bin adımlı zincirin yaklaşık üçte biri yakınına gelir; :citet:`Song.Meng.Ermon.2020` çalışmasının temel sonucu da budur.

<!--en:2c9aa0fb-->
Taze gürültü hakkındaki bu hüküm bu modele aittir ve büyük modellere taşınmamalıdır. $64 \times 64$ piksellik ImageNet üzerinde :citet:`Karras.Aittala.Aila.ea.2022` her Heun adımından önce eklenen küçük ve ayarlanmış miktarda gürültünün deterministik örnekleyicilerini iyileştirdiğini bulmuştur; :citet:`song2021score` tahmin edici-düzeltici örnekleyicileri çözücü adımlarının arasına aynı etkiyle Langevin adımları yerleştirir ve Restart örneklemesi (:cite:`Xu.Deng.Cheng.ea.2023`) en büyük kazancı geniş bütçelerde sağlar. Mekanizma yukarıda anlatılan Langevin çekişidir. Zor veriler üzerinde kurulu büyük bir model sonradan eklenen gürültünün hâlâ düzeltebileceği hatalar yapar ve yeterince adım verildiğinde düzeltme gürültünün eklediği varyansa ağır basar.

<!--en:687bfc98-->
İkinci tablo adım sayısını değil ağ değerlendirmelerini sayar; çünkü bir örneğin asıl maliyeti budur. Üç ızgara üzerinde yaklaşık 10 ile 100 değerlendirme arasında Euler yöntemini, Heun yöntemini ve çok adımlı örnekleyiciyi çalıştırır: doğrusal ızgara, $\rho = 7$ ile Karras ve arkadaşlarının EDM ızgarası ve düzeyleri veri ucundan yüksek gürültüye doğru kaydıran $\rho = 3$ ile aynı ızgara. Heun yöntemi yaklaşık yarı sayıda adım atar ve sonlu bir düzeyden başlayan EDM ızgaralarında bütçeden bir eksik değerlendirme harcar.

<!--en:91c99e59-->
İki tablo nerede buluşur? Grafik, ilk tablonun örnekleyicileri ile doğrusal ızgaradaki üç çözücüyü tek bir ağ değerlendirmesi ekseni üzerine yerleştirir.

<!--en:a1410a17-->
Modelin asimptotik FD platosuna (sonlu örneklem tabanının yaklaşık $0.3$ üzerinde, $\approx 1.1$–$1.3$) ilk olarak ikinci mertebe yöntemler ulaşır: doğrusal ızgara üzerindeki Heun yöntemi 20 fonksiyon değerlendirmesinde $\approx 1.2$–$1.3$ düzeyine inerken, ikinci mertebe çok adımlı çözücü buna 50 değerlendirmede ulaşır, Euler yöntemi ise 50 ile 100 arasında değerlendirme gerektirir.

<!--en:29e9efbe-->
Adım yerleşimi en az çözücü mertebesi kadar önemlidir. 10 değerlendirmede Euler yöntemi doğrusal ızgarada $\approx 3.2$, VP ızgarasında $\approx 5$ ve EDM ($\rho = 7$) ızgarasında $\approx 6.5$ puan alırken, Heun yöntemi EDM üzerindeki $12$–$15$ değerine karşılık doğrusal ızgarada $\approx 1.6$ puan alır. $\rho$ parametresini $3$ değerine düşürmek (adımları veri ucundan yüksek gürültüye kaydırır) 10 ve 20 değerlendirme başarımını daha da bozar. $\bar\sigma \approx 4$ üzerinde ($\approx 0.7$ olan piksel standart sapmasının birkaç katı) gürültülü görüntü neredeyse saf Gauss gürültüsüdür ve yörüngeler neredeyse düzdür; doğrusal ızgara $\bar\sigma > 4$ bölgesini iki adımda ($\infty \to 9 \to 4$) geçerken, 10 adımlı EDM ızgarası orada dört adım harcar ve giysi yapısının oluştuğu ara rejime çok az adım bırakır.

<!--en:c41b2359-->
### Tümleştirme Hatası, Kılavuzlama ve Örnekleyici Seçimi

<!--en:55bf586a-->
Şimdiye dek örnekleyicileri yalnızca FD yargıladı ve FD bir örnekler kümesini puanlar. Her bir örneğin, alanın aynı gürültü görüntüsünden tam tümleştirilmesiyle ulaşılacak noktadan ne kadar uzağa düştüğünü söylemez. Bir çözücünün FD'nin fark ettiğinin ötesinde ne kaybettiğini görmek için her gürültü görüntüsünü referans olarak Heun yönteminin 200 değerlendirmesiyle tümleştiriyor ve her çözücünün ona olan piksel başına karekök ortalama kare uzaklığını ölçüyoruz.

<!--en:b4bcbdb1-->
Kılavuzlama tümleştirilen alanı değiştirdiğinden bunu iki alan için yapıyoruz. Sınıflandırıcısız kılavuzlama (:numref:`subsec_diffusion-images-guided`) etiketsiz tahminden etiketli tahmine doğru $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing +
\gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ biçiminde dışdeğerleme yapar; dolayısıyla $\gamma = 1$ koşullu alandır ve her kılavuzlamalı değerlendirme iki ağ geçişine mal olur. Her iki parçasının da ötesine dışdeğerleme yapan bir alan yörünge boyunca daha hızlı değişmelidir; bu nedenle $\gamma = 2$ ölçeğinde her çözücünün alanı izlemek için daha fazla değerlendirmeye ihtiyaç duymasını bekleriz.

<!--en:6d2cdeba-->
İki ölçüt birbiriyle uyuşmaz ve bu uyuşmazlık FD hakkında önemli bir ders verir. Yönlendirmesız on değerlendirmede Heun örnekleri referanstan Euler örneklerine göre daha uzağa düşer (yaklaşık 0.1 karşısında 0.12 ile 0.13 uzaklık); buna karşın FD değerleri Euler'inkinin yarısıdır (yaklaşık 3.2 karşısında yaklaşık 1.6). FD her bir örneğin tekil hatasını değil örneklerin dağılımını puanlar: bir çözücü verilen bir gürültü görüntüsü için yanlış giysiyi çizip yine de gerçekçi bir küme üretebilir.

<!--en:d80aa3e6-->
Kılavuzlama beklendiği gibi alanı izlemeyi zorlaştırır. Kılavuzlama gerçekçiliği sınıf uyumuyla takas ettiği için $\gamma = 2$ ölçeğinde bizzat referansın kendisi yaklaşık 2.1 ile 2.3 arasında puan alır. Yirmi değerlendirmede her çözücü hâlâ referansın 0.4 ile 1 üzerindedir; elli değerlendirmeye gelindiğinde çok adımlı örnekleyici referansın aralığına veya sınırına ulaşırken Heun yöntemi onun 0.15 ile 0.2, Euler yöntemi ise yaklaşık 0.3 üzerinde kalır. Uzaklıklar beklentiyi yalnızca kısmen doğrular. Yirmi değerlendirmede Heun yönteminin referansa uzaklığı kılavuzlamasız duruma göre üçte bir ile yarı yarıya daha büyüktür; ancak Euler ve çok adımlı örnekleyicinin uzaklıkları altıda bir veya daha az oynamıştır ve on ile yirmi değerlendirmede üçü arasında referansa en yakın olan çok adımlı örnekleyicidir. Kılavuzlama altında demek ki yüz ağ geçişine karşılık gelen elli değerlendirmeye kadar platoya yalnızca çok adımlı örnekleyici ulaşır; Heun ve Euler yöntemleri daha fazlasına ihtiyaç duyar ve tablo kaç tane gerektiğini söylemez.

<!--en:4d59de78-->
Tümleştirme hatası gözle de görülebilir. Aşağıda aynı sekiz gürültü görüntüsü ve etiketten dört örnekleyicinin her biriyle üretilmiş sekiz görüntü yer alır: 50 adımlı atasal zincir, 10 ve 50 adımlı DDIM ve doğrusal ızgara üzerinde 20 değerlendirmeli Heun yöntemi.

<!--en:b293731e-->
Deterministik örnekleyiciler gürültüden görüntülere giden tek bir gönderime yaklaştığından üç deterministik satır sütun sütun eşleşir; on adım, elli adım ile Heun yönteminin üzerinde uzlaştığı baskı ve kenar gibi ayrıntıları düzleştirip siler. Atasal satır ise benekli arka planlar ve dokularla kumlu görünür. İlk tablodaki fazla varyansın gözle görünür hale gelmiş biçimi budur.

<!--en:5bfc1105-->
Öyleyse daha önce ölçmediğimiz bir model için örnekleyiciyi nasıl seçmeliyiz? Bir gürültü görüntüleri kümesi ve bir kalite ölçütü sabitleyin, modelin kendi eğitim yolunun ızgarası üzerinde deterministik bir çözücüyle başlayın ve puan çalıştırmalar arası aralığından fazla oynamayı bırakana dek değerlendirme sayısını iki katına çıkarın. Geriye kalan modelin kendi hatasıdır; bir örnekleyicinin yapabileceği en iyi şey kendi hatasını eklemeyi bırakmaktır. Bu model üzerinde yordam grafikteki eğrilerin düzleştiği yerde, Heun yöntemi için yaklaşık yirmi değerlendirmede durur ve taze gürültü hiçbir zaman yardımcı olmaz. Kılavuzlama altında ise daha geç, adım başına tek değerlendirme ve en küçük tümleştirme hatasıyla orada daha iyi bir varsayılan olan çok adımlı örnekleyicinin yaklaşık elli değerlendirmesinde durur. Bir makaleden alınan ızgara, eğitim ızgarasının yerini almadan önce aynı testi geçmelidir. On değerlendirmede hiçbir çözücü platoya ulaşmamıştır ve platoya bir ya da iki adımda ulaşmak farklı türde bir model gerektirir (:numref:`sec_diffusion-few-step`).

<!--en:93fd633d-->
## Ters Çevirme ve Düzenleme

<!--en:c51fb937-->
Deterministik bir örnekleyici bir diferansiyel denklemi tümleştirir ve bir diferansiyel denklem her iki yönde de çalıştırılabilir. Onu ters yönde çalıştırmak her görüntüye bir gürültü görüntüsü, yani örnekleyicinin görüntüyü kendisinden yeniden ürettiği *kodunu* verir. Kodlar görüntüler arasında aradeğerlemeye olanak tanır. Aynı örnekleyici kısmen gürültülendirilmiş bir görüntüden başlatıldığında ya da her adımda kısıtlandığında hiç yeniden eğitim gerektirmeden görüntü düzenler ve iç boyama yapar.

<!--en:5a1fee50-->
### Gizil Kod

<!--en:676102e7-->
`ddim_invert` deterministik örnekleyiciyi yukarı doğru, $t = 0$ anındaki bir görüntüden gürültüye doğru çalıştırır. Her adım bir $t$ düzeyinden bir sonraki $t' > t$ düzeyine şu Euler adımıyla çıkar:

<!--en:79434d1b-->
burada gürültü tahmini kodlayıcının elindeki tek nokta olan alt uçta okunur. Tahmin edicinin tanımsız olduğu $\bar\sigma = 0$ noktasındaki ilk adım bunun yerine görüntüyü bir sonraki düzeyin gürültü düzeyiyle okur.

<!--en:0c6b723d-->
Kod çözücü üst uçta okunan $\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_{t'}, \bar\sigma_{t'})$ ile tekrar aşağı iner. İki tahmin bir adım boyunca $\hat{\boldsymbol\epsilon}$ değerinin değişimi kadar farklılaşır; bu nedenle tam bir alanda bile gidiş-dönüş tam değildir ve hatası her birinci mertebe hata gibi adım büyüklüğüyle küçülmelidir. Gidiş-dönüş tek bir alanı her iki yönde çalıştırdığından hatası, alan doğru olsun ya da olmasın o alan üzerindeki adımların hatasıdır. Öğrenilmiş alanın hâlâ yapabileceği şey kendi yörüngeleri boyunca tam bir alandan daha hızlı değişmektir; o zaman gidiş-dönüşü tam alandakinden daha yavaş yakınsar. Her biri kendi etiketine sahip 100 test görüntüsünü doğrusal yol üzerinde 10 ile 200 arasında adımla kodlayıp çözüyor ve 20 000 karışım noktasını tam alanla aynı gidiş-dönüşten geçiriyoruz.

<!--en:871a1a0f-->
Her iki gidiş-dönüş de yaklaşık sonuç verir ve her iki hata da düzenli biçimde düşer: on adımdan yüz adıma çıkarken karekök ortalama kare hatası her ikisinde de birinci mertebe hatanın on katlık düşüşünün oldukça gerisinde kalarak yaklaşık altı kat küçülür ve elli adımdan itibaren görüntülerin hatası en az karışımınki kadar hızlı düşer. Dolayısıyla öğrenilmiş alan yörüngeleri boyunca tam bir alandan daha pürüzlü değildir ve geriye kalan adımların hatasıdır. Elli adımda bu hata $-1$ ile $1$ ölçeğinde piksel başına 0.05 ile 0.06 arasındadır ve üçüncü satır asıllara yakındır; on adımda ise yaklaşık 0.19 olur ve ikinci satır son gömleğin kareli deseni gibi ayrıntıları kaybeder.

<!--en:38a37ed3-->
Elde edilen kodlar ise daha az tatmin edicidir. Standart sapmaları on adımda yaklaşık 0.7 düzeyindedir ve iki yüz adımda bile 0.9 değerinin altında kalır; yani görüntüsünü yeniden üreten bir kod örnekleyicinin başlamak üzere kurulduğu gürültüden daha dardır. Bu nedenle bir kod standart Gauss gürültüsünün tipik bir çekilişi değildir ve kodlar arasında aradeğerleme yaparken ya da yakınlarından yeni kodlar çekerken dikkatli olmamız gerekir.

<!--en:65e47e36-->
Gerçek fotoğrafları kodları üzerinden düzenleyen yöntemler ikinci ve ayrı bir güçlükle daha karşılaşır. Ters çevirme bir alanın yörüngesini izlerken kılavuzlamalı bir örnekleyici farklı bir alanı tümleştirir; dolayısıyla koddan başlatılan kılavuzlamalı örnekleme o yörüngeden ayrılır ve artık görüntüyü geri vermez. Boş metin ters çevirmesi (:cite:`Mokady.Hertz.Aberman.ea.2023`), kılavuzlamalı örnekleyici görüntüyü kodundan yeniden üretene dek her adımda boş etiket gömmesini optimize ederek bunu onarır.

<!--en:7c9f7278-->
Örnekleyici kodunun sürekli bir fonksiyonu olduğundan, kodları arasında aradeğerleme yaparak iki görüntü arasında geçiş yapabiliriz. Düz doğru bunun için kötü bir yoldur. Aralarında $\omega$ açısı bulunan eşit $r$ normlu iki kodun tam ortasında norm $r \cos(\omega/2)$ olur; bağımsız gürültü görüntülerinde olduğu gibi kodlar birbirine neredeyse dik olduğunda bu değer yaklaşık $\sqrt{2}$ çarpanı kadar küçülür ve kod çözücü bu kadar kısa bir koddan hiç başlatılmamıştır. Küresel aradeğerleme bunun yerine iki kodu birleştiren büyük çember boyunca ilerler:

<!--en:52a5422e-->
ve uç noktaların normunu korur. Test görüntüleri arasındaki iki bilek botunun 50 adımlı kodları arasında sekiz noktanın kodunu çözüyoruz; tüm satırın tek bir sınıfa ait olması kod çözücünün tek bir etiket kullanmasına olanak tanır.

<!--en:875825fc-->
Şekil bir bottan diğerine kademeli olarak değişir ama ortadaki kareler üçüncü bir bottan çok iki botun üst üste binmiş haline benzer. Küresel aradeğerleme kodları doğru normda tutar; ancak kod çözücünün iki bot arasındaki kodları üçüncü bir bota eşlemesini zorlayan hiçbir şey yoktur.

<!--en:e3c292ab-->
### Kısmi Gürültülendirme Yoluyla Düzenleme

<!--en:9490ddbf-->
Ters çevirme bir görüntüyü bire bir yeniden üreten gürültüyü bulur. Düzenleme içinse bunun tam tersini, yani girdinin ayrıntılarını unutup yerleşimini koruyan bir başlangıç noktası isteriz. Bu nedenle :citet:`Meng.He.Song.ea.2022` bir taslak ya da kaba bir kolaj gibi kaba bir $\mathbf{y}$ girdisini doğrudan taze gürültüyle $\mathbf{x}_{t_0} = \alpha_{t_0}
\mathbf{y} + \sigma_{t_0} \boldsymbol\epsilon$ olacak biçimde bir $t_0$ ara zamanına gürültülendirir ve örnekleyiciyi $t_0$ anından veriye geri çalıştırır. Gürültü girdinin gerçek görüntülerde bulunmayan ayrıntılarını gizler, örnekleyici bunların yerine gerçek görüntülerde bulunan ayrıntıları koyar ve kaba yerleşim ayakta kalır. $t_0$ zamanı girdiye sadakat ile gerçekçilik arasındaki dengeyi belirler. Bu denge ne kadar iyi olabilir?

<!--en:86d978e1-->
Kaba girdilerimiz hiçbir gerçek giysinin benzemediği bulanık silüetler olan on sınıf ortalaması görüntüsüdür; her biri yüz kez $t_0 \in \{0.3,
0.5, 0.7, 1\}$ düzeylerine gürültülendirilir ve kendi sınıf etiketi altında 25 DDIM adımıyla geriye tümleştirilir. Girdiye olan piksel başına karesel uzaklığı (sadakat) ve 1000 çıktının FD değerini (gerçekçilik) yazdırıyoruz; $t_0 = 0$ satırı girdileri tutar.

<!--en:c3e8b8ef-->
Girdiler 85 ile 87 arasında bir FD puanı alır; $t_0$ büyüdükçe girdiye olan uzaklık artar ve FD düşer. $t_0 = 0.3$ değerinde çıktılar ortalama görüntülerden daha keskindir ama lekelidir ve yaklaşık 30 olan FD değerleri on adımlı atasal zincirin düzeyindedir, deterministik örnekleyicilerin tümünden çok uzaktır. $0.5$ değerinde tuhaf dokulu giysilere benzerler (11 ile 12 arası). FD ancak $0.7$ değerinde yaklaşık 4 düzeyine inerek on adımlı deterministik örnekleyicilere yaklaşır; o zamana dek girdiden geriye yalnızca dış hatlar ve duruş kalmıştır. $t_0 = 1$ anında girdi tamamen kaybolmuştur: her çıktı 2'nin altında FD ile kendi sınıfının taze bir örneğidir ve iki satır aynı gürültü görüntülerinden başladığı için $0.7$ ve $1$ satırları çoğu kez birbirine benzer. Sınıf ortalaması kadar kaba bir girdide gerçekçilik ancak girdiden pek az şey bırakan bir $t_0$ düzeyinde gelir.

<!--en:d8ef96b5-->
### İç Boyama

<!--en:6eeabbd8-->
Bir görüntünün bir kısmını, sözgelimi üst yarısını bildiğimizi ve modelin geri kalanı doldurmasını istediğimizi varsayalım. Bilinen piksellerde bir olan maskeyi $\mathbf{m}$, bu piksellerin değerlerini ise $\mathbf{y}$ ile gösterin. Her düzeyde $\mathbf{x}_s$ görüntüsünün bilinen piksellerinin nasıl görünmesi gerektiğini biliriz: $\alpha_s
\mathbf{y}$ artı $\sigma_s$ ölçeğinde gürültü. Yerine koymalı iç boyama (:cite:`song2021score,Lugmayr.Danelljan.Romero.ea.2022`) bu yüzden her örnekleyici adımını olağan biçimde atar ve ardından bilinen piksellerin üzerine yeni düzeyde $\mathbf{y}$ görüntüsünün taze gürültülü bir kopyasını yazar:

<!--en:cfa8c511-->
Yerine koyma bir yaklaşıklamadır. Her adım sanki bilinen pikseller serbestmiş gibi tüm pikselleri taşır, ardından bilinenlerin üzerine adımın onları nereye götürdüğünden habersiz bir gürültü yazar. Bilinmeyen pikseller bilinenlerden ancak ağın gürültülü görüntüye bir sonraki bakışında haberdar olur; dolayısıyla örnekleyici onları bilinen pikseller verildiğindeki tam koşullu dağılımlarından çekmez. `inpaint`, üzerine yazma adımına yer açmak için örnekleyiciyi her seferinde tek bir adım çalıştırır.

<!--en:15bf8d07-->
Sekiz test görüntüsünün üst yarısını tutuyor ve her görüntünün kendi etiketi altında farklı gürültülerden üçer tamamlama istiyoruz. Satırlar bilinen yarıları, üç tamamlamayı ve asıl görüntüleri gösterir.

<!--en:a08b45c5-->
Tamamlamaların çoğu bilinen yarıyı kendi sınıfından inandırıcı bir giysiye sürdürür ve tek bir görüntünün üç tamamlaması birbirinden farklıdır. Yaklaşıklamanın izi birleşim çizgisinde kendini belli eder: özellikle gömleklerde en belirgin olmak üzere birkaç tamamlamada alt yarı üst yarıdan farklı bir doku veya ton alır (Alıştırma :exref:`ex_samplers-repaint` bunu ölçer ve onarır).

<!--en:89226247-->
Bu bölümdeki her örnekleyici eğitilmiş aynı alanı tümleştirdi ve yalnızca bunu nasıl yaptıklarıyla ayrıldı. Alanın kendisine ise şimdiye dek güvendik: seçtiğimiz bir hedef üzerindeki ağırlıksız bir karesel hatadan gelmişti. Bir sonraki bölüm bu kaybın neden doğru kayıp olduğunu ve hedef, yol ile ağırlıklandırma seçimlerinin neyi değiştirdiğini sorar.

<!--en:30ac03ff-->
## Özet

<!--en:6469307d-->
Eğitim yalnızca her $t$ anındaki $\mathbf{x}_t$ marjinal dağılımına dayandığından, eğitilmiş tek bir ağ $\eta \ge 0$ stokastiklik şiddetiyle parametrelenen tüm DDIM örnekleyici ailesini destekler. $\eta = 0$ değerinde DDIM deterministiktir ve yeniden ölçeklenmiş $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha_t, \sigma_t/\alpha_t)$ koordinatlarında $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ olasılık akışı ODE'si üzerindeki Euler yöntemiyle çakışır. Fashion-MNIST modelimiz üzerinde deterministik ODE çözücüleri küçük ve orta bütçelerde stokastik örnekleyicileri ($\eta = 1$ ve atasal zincir) tutarlı biçimde geride bırakır: doğrusal ızgaradaki ikinci mertebe Heun yöntemi modelin FD platosuna yaklaşık 20 değerlendirmede ulaşırken, ikinci mertebe Adams-Bashforth çok adımlı çözücüsü adım başına tek bir değerlendirmeyle 50 değerlendirmede kılavuzlamalı platoya ulaşır. Deterministik ODE'yi geriye çalıştırmak (`ddim_invert`) herhangi bir görüntüyü gizil bir gürültü koduna eşleyerek yeniden eğitim olmaksızın küresel gizil aradeğerlemeyi, kısmi gürültülendirmeli görüntü düzenlemelerini ve yerine koymalı iç boyamayı destekler.

<!--en:2294243a-->
## Alıştırmalar

<!--en:9856a47d-->
1. **İleri adım ve Markov üyesi.** ● $\mathbf{x}_0$ verildiğinde aynı $\boldsymbol\epsilon$ ile $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t
       \boldsymbol\epsilon$ ve :eqref:`eq_diffusion-ddim-family` bağıntısından $\mathbf{x}_s$ çekin.
    1. Ortak Gauss dağılımını koşullayarak $\mathbf{x}_s$ ve $\mathbf{x}_0$ verildiğinde $\mathbf{x}_t$ değişkeninin ortalamasını ve kovaryansını hesaplayın.
    1. $\tilde\sigma$ değeri $\eta = 1$ noktasındaki değerini almadıkça ortalamanın $\mathbf{x}_0$ noktasına bağlı kaldığını, bu değeri aldığında ise koşullu dağılımın :numref:`sec_diffusion-gaussian-paths` gürültülendirme zincirinin $\mathbf{x}_t = (\alpha_t / \alpha_s) \mathbf{x}_s +
       \sqrt{\sigma_t^2 - (\alpha_t / \alpha_s)^2 \sigma_s^2}\,
       \boldsymbol\nu$ ileri adımına dönüştüğünü gösterin; buradan ileri süreci Markov olan tek aile üyesinin bu zincir olduğu sonucuna varın.
    1. Her adımda $\tilde\sigma = 0$ seçildiğinde ileri sürecin tüm zamanların tek bir $\boldsymbol\epsilon$ paylaştığı $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t
       \boldsymbol\epsilon$ süreci olduğunu gösterin. Regresyon neden bu ileri süreçleri birbirinden ayırt edemez?
   :exlabel:`ex_samplers-forward-step`

<!--en:3dd5c07c-->
1. **Gauss verisi.** Verinin $\mathcal{N}(0, v)$ dağılımıyla tek boyutlu olduğunu varsayalım.
    1. $(\bar x, \bar\sigma)$ koordinatlarında tam gürültü tahmininin $\hat\epsilon = \bar\sigma \bar x / (v + \bar\sigma^2)$ olduğunu, $\bar\sigma$ düzeyinden $\bar\sigma'$ düzeyine atılan tek bir deterministik adımın $\bar x$ değerini $(v + \bar\sigma \bar\sigma') / (v +
       \bar\sigma^2)$ ile çarptığını, tam akışın ise $\sqrt{(v +
       \bar\sigma'^2) / (v + \bar\sigma^2)}$ ile çarptığını gösterin.
    1. Adım çarpanının tam çarpanı hiçbir zaman aşmadığını ve eşitliğin yalnızca $\bar\sigma' = \bar\sigma$ durumunda sağlandığını gösterin. Bu sonuç herhangi bir ızgarada Gauss verisinden alınan deterministik örneklerin varyansı hakkında ne ima eder?
    1. Şimdi tam tahminlerle $0 \leq \eta \leq 1$ aralığındaki herhangi bir :eqref:`eq_diffusion-ddim-step` aile üyesini ele alın. $x_t \sim \mathcal{N}(0, \alpha_t^2 v +
       \sigma_t^2)$ dağılımından atılan tek bir adım sonrasında $x_s$ varyansını $c = \sqrt{\sigma_s^2 -
       \tilde\sigma^2}$ cinsinden yazın; Cauchy-Schwarz eşitsizliğiyle bu varyansın tam $\alpha_s^2 v + \sigma_s^2$ değerinin altında kaldığını ve $\eta$ büyüdükçe düştüğünü gösterin. Bu sonuç bu bölümde yazdırılan yayılımlardan hangisini açıklar?
    1. `mix` karışımındaki bir modun tek koordinat varyansı olan $v = 0.25$ değerini alın. 200, 50, 20, 10 ve 5 adımlı varyans koruyan ızgaralar üzerinde $x_1
       \sim \mathcal{N}(0, 1)$ başlangıcından elde edilen deterministik örneklerin $s$ standart sapmasını hesaplayın. Koordinat başına bu standart sapmaya sahip iki boyutlu bir bulutun yayılımı olan $2s^2$ değerini verinin $0.5$ değeriyle ve bu bölümde yazdırılan yayılımlarla karşılaştırın. Tek bir Gauss modu karışımın büzülmesini bire bir mi, fazlasıyla mı, yoksa eksiğiyle mi öngörür?
   :exlabel:`ex_samplers-gaussian-data`

<!--en:934801a8-->
1. [extended] **Log-SNR uzayında ikinci mertebe bir örnekleyici.** ●● DPM-Solver-2 (:cite:`Lu.Zhou.Bao.ea.2022`), ikincisi $\log \bar\sigma$ cinsinden $\bar\sigma_m = \sqrt{\bar\sigma \bar\sigma'}$ orta noktasında olmak üzere iki değerlendirmeyle $\bar\sigma$ düzeyinden $\bar\sigma'$ düzeyine adım atar: $\bar{\mathbf{x}}_m = \bar{\mathbf{x}} + (\bar\sigma_m - \bar\sigma)\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ ve $\bar{\mathbf{x}}' = \bar{\mathbf{x}} + (\bar\sigma' - \bar\sigma)\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_m, \bar\sigma_m)$.
    1. $h = \log(\bar\sigma / \bar\sigma')$ olsun. Adım boyunca $\bar{\mathbf{x}}$ konumundaki tam değişimi yörünge boyunca $\hat{\boldsymbol\epsilon}$ integrali olarak yazın ve güncellemenin yerel hatasının $O(\bar\sigma h^3)$, Euler adımının yerel hatasının ise $O(\bar\sigma h^2)$ olduğunu gösterin. $\hat{\boldsymbol\epsilon}$ tahmininin yörünge boyunca $\log \bar\sigma$ değişkeninin düzgün bir fonksiyonu ve $\mathbf{x} =
       \bar{\mathbf{x}} / \sqrt{1 + \bar\sigma^2}$ cinsinden Lipschitz sürekli olduğunu, dolayısıyla büyük $\bar\sigma$ değerlerinde $\bar{\mathbf{x}}$ cinsinden $1/\bar\sigma$ mertebesinde bir Lipschitz sabitine sahip bulunduğunu varsayın.
    1. $\alpha = 1 / \sqrt{1 + \bar\sigma^2}$ ve $\sigma = \bar\sigma
       \alpha$ bağıntılarını kullanarak güncellemeyi `pred(x, alpha, sigma)` arayüzüyle gerçekleştirin ve $\bar\sigma = 0$ düzeyine inen son adımı Euler yöntemiyle atın. Yaklaşık 11, 21 ve 51 değerlendirmede `pred_exact` ile karışım üzerinde 1000 adımlı referansa olan uzaklıkla ve görüntüler üzerinde FD ile `ode_sample`, `heun_sample` ve `multistep_sample` çözücüleriyle karşılaştırın.
    1. Deneyi 80 ile 0.002 arasında $\log \bar\sigma$ cinsinden eşit aralıklı düzeylerle tekrarlayın. Her bütçede hangi yöntem ve ızgara birleşimi en iyisidir?
   :exlabel:`ex_samplers-dpm-solver`

<!--en:512c2a12-->
1. **En iyi ters varyans.** ● $t$ anından $s$ anına giden stokastik bir adım $\alpha_s \hat{\mathbf{x}}_0 + \sigma_s \kappa
   \hat{\boldsymbol\epsilon}$ sonsal ortalamasına gider ve koordinat başına $v$ varyanslı Gauss gürültüsü ekler. :citet:`ho2020denoising` ileri adım varyansını ve sonsal varyansı denemişti; :citet:`Bao.Li.Zhu.ea.2022` ise herhangi bir veri dağılımı için en iyi $v$ değerini bulmuştur. Tahminlerin tam olduğunu varsayın ve $d$ boyutta $t$ anındaki tam gürültü tahmininin koordinat başına hatasını $\bar e_t =
   \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 / d$ ile gösterin.
    1. :numref:`sec_diffusion-integration` içindeki Alıştırma :exref:`ex_gaussian-paths-gaussian-reversal` (a) şıkkı, gerçek $q(\mathbf{x}_s \mid \mathbf{x}_t)$ ters geçişinin kovaryansının, $c$ sayısı $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ ortalamasındaki $\mathbf{x}_0$ katsayısı olmak üzere $\tau^2
       \mathbf{I} + c^2 \textrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)$ biçiminde bulunduğunu gösterir. Söz konusu ortalamayı $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t
       \mathbf{x}_0)/\sigma_t$ ile $\alpha_s \mathbf{x}_0 + \sigma_s \kappa \boldsymbol\epsilon$ olarak yazın; buradan sonsal varyans olan $\tau^2 = \tilde\sigma^2$ ve $c = k = \alpha_s - \sigma_s \kappa\,
       \alpha_t / \sigma_t$ olduğu sonucuna varın. Gerçek ters geçişin ortalaması nedir?
    1. $q(\mathbf{x}_s \mid \mathbf{x}_t)$ dağılımından Gauss adımına olan beklenen KL ıraksamasını en küçükleyen $v$ değerinin $v^\star = \tilde\sigma^2 + k^2 \bar\sigma_t^2 \bar e_t$ olduğunu ve $\bar e_t = 1 - \sigma_t^2\, \mathbb{E}\|\nabla \log
       p_t(\mathbf{x}_t)\|^2 / d$ bulunduğunu, böylece $v^\star$ değerinin yalnızca skordan çıktığını gösterin.
    1. Veri tek bir nokta olduğunda $v^\star$ değerinin sonsal varyansa, varyans koruyan yol üzerinde standart Gauss verisi olduğunda ise ileri adım varyansına eşit olduğunu gösterin.
    1. (İsteğe bağlı, kod.) 50 adımlı varyans koruyan ızgara üzerinde `pred_exact` ile karışım için $\bar e_t$ değerini tahmin edin ve üç varyansla çalıştırılan stokastik adımın 20 000 örneğinin yayılımını karşılaştırın.
   :exlabel:`ex_samplers-optimal-variance`

<!--en:cbf31aa2-->
1. [code] **Uyumlaştırmalı iç boyama.** ● `inpaint` tamamlamaları sınır boyunca bilinen yarıyla uyuşmazlık gösterebilir.
    1. Birleşim izini ölçün: gerçek test görüntülerindeki aynı büyüklüğe kıyasla tamamlamaların 13 ve 14. satırları arasındaki ortalama mutlak farkı hesaplayın.
    1. RePaint (:cite:`Lugmayr.Danelljan.Romero.ea.2022`) iki yarının bilgi alışverişi yapmasına izin verir: $t$ düzeyinden $s$ düzeyine inen her adımdan sonra sonucu ileri adımla yeniden $t$ düzeyine gürültülendirir ve adımı düzey başına $r$ kez tekrarlar. Bunu 50 düzeyde $r \in \{1, 5, 10\}$ için gerçekleştirin ve birleşim izini yeniden ölçün. Her tekrarın maliyeti nedir?
    1. Her $r$ değeri için tek bir test görüntüsünün beş tamamlamasını çizin. Tamamlamalar ne kadar çeşitlidir?
   :exlabel:`ex_samplers-repaint`

<!--en:ec7506f3-->
1. [code] **Başka bir sınıfa doğru düzenleme.** Bu bölümün sınıfa koşullu modelini kullanın ve `c` görüntü başına bir etiket tutmak üzere `d2l.make_pred(d2l.cfg(ema, c, gamma), lin, 'velocity')` ile kılavuzlama yapın.
    1. Pantolon sınıfından 100 test görüntüsünü $t_0 \in \{0.3, 0.5, 0.7, 0.9\}$ düzeylerine gürültülendirin ve $\gamma = 1$ ile $\gamma = 2$ ölçeklerinde elbise etiketine doğru 25 DDIM adımıyla geriye tümleştirin. Düzenleme hücresinde olduğu gibi `cnn` ağının elbise olarak sınıflandırdığı çıktı oranını ve girdiye olan piksel başına karesel uzaklığı bildirin.
    1. $t^* \in \{0.3, 0.5, 0.7, 0.9\}$ için saf gürültüden başlayarak $t = 1$ anından $t^*$ anına kadar pantolon etiketi ve $\gamma = 1$ ile, ardından $t = 0$ anına kadar elbise etiketi ve (a) şıkkındaki iki ölçekle örnekleme yapın (`ddim_sample` fonksiyonu `t_start` ve `t_end` argümanlarını alır). Elbise olarak sınıflandırılan oranı $t^*$ değişkenine karşı, (a) şıkkındaki $t_0$ eğrisinin yanına çizin ve her ikisini karışım üzerindeki bağlanma zamanıyla (:numref:`sec_diffusion-integration` içindeki Alıştırma :exref:`ex_gaussian-paths-commitment-time`) karşılaştırın.
    1. Tam bir ağla aynı $\gamma$ ve $t_0 = t^*$ değerlerindeki iki deneyin aynı dağılıma sahip çıktılar ürettiğini gösterin. Eğriler arasında hangi farklar kalır ve bunlar nereden kaynaklanır?

    *(a) şıkkı Berkeley CS180/280A, [Proje 5A](https://cal-cs180.github.io/fa25/hw/proj5/parta.html) (Güz 2025), Bölüm 1.7.3 kaynağından uyarlanmıştır.*
   :exlabel:`ex_samplers-class-edit`

<!--en:98daaf49-->
[Tartışmalar](https://d2l.discourse.group/t/36890)

<!--en:98ceeff4-->
Hızlı Difüzyon Örnekleyicileri, Ters Çevirme ve Düzenleme<br>**DDIM ailesi (η) · Heun ve çok adımlı ODE çözücüleri · adım ızgarası yerleşimi · ODE ters çevirme ve slerp · kısmi gürültülendirmeli düzenleme · iç boyama**

<!--en:83d68880-->
::: {.slide title="Eğitilmiş Tek Bir Ağ Neden Pek Çok Örnekleyiciyi Destekler?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:ee74887b-->
- **Eğitim yalnızca tek zamanlı $p_t(\mathbf{x}_t)$ marjinallerine dayanır:** Regresyon kaybı $s < t$ olan iki gürültü düzeyi arasındaki $q(\mathbf{x}_s, \mathbf{x}_t \mid \mathbf{x}_0)$ ortak geçişine hiçbir zaman bağlı değildir.

<!--en:4a488913-->
- **Markov olmayan ters aileler (Song, Meng ve Ermon, 2020):** $\mathcal{N}(\alpha_s\mathbf{x}_0, \sigma_s^2\mathbf{I})$ marjinalini koruyan her $t \to s$ geçişi, eğitilmiş $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ tahmin edicisiyle tutarlıdır.

<!--en:bd3829ad-->
- **Hızlı örnekleme için üç kaldıraç:** $\eta$ stokastikliği, yüksek mertebeli ODE çözücüleri (Heun / çok adımlı) ve adım ızgarası yerleşimi ($\bar\sigma_i$).

<!--en:927163f2-->
::: {.slide title="DDIM Ailesi: Gürültü Bütçesinin Bölünmesi"}

<!--en:b72e0277-->
[Marjinal Koruyan Ters Adımlar]{.kicker}

<!--en:b973674d-->
- **Tüm $\tilde\sigma \in [0, \sigma_s]$ için marjinal korunumu:** $\mathbf{x}_0$ üzerine koşullandığında birbirine dik tutulan gürültü ve taze gürültü terimlerinin varyansları $(\sigma_s^2 - \tilde\sigma^2) + \tilde\sigma^2 = \sigma_s^2$ toplamını verir.

<!--en:d9e6501c-->
- **DDIM stokastiklik parametresi $\eta \ge 0$:** $\kappa = \bar\sigma_s/\bar\sigma_t < 1$ oranını kullanarak $\tilde\sigma$ değerini ileri-sonsal standart sapmaya göre ölçekler.

<!--en:e231c8f4-->
::: {.slide title="DDIM (η = 0, 1) ile Atasal Zincirin Karşılaştırılması"}

<!--en:7b41db4e-->
[Deterministik ODE ve Stokastik Zincirler]{.kicker}

<!--en:0891a3fa-->
$\eta = 0$ veya $\eta = 1$ seçmek ya da Ho ve arkadaşlarının atasal varyansını kullanmak, bire bir aynı $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ ağ tahminlerinden üç ayrı ters süreç tanımlar:

<!--en:23630098-->
- **$\eta = 0$ (Deterministik DDIM = Euler ODE):** $\tilde\sigma = 0$ olur; böylece $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ ya da $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}$ elde edilir; bu ifade $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ denkleminin tam bir Euler adımıdır.

<!--en:90054787-->
- **$\eta = 1$ (Sonsal varyanslı DDIM):** $\tilde\sigma^2 = \sigma_s^2(1 - \kappa^2)$, $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ dağılımının tam koşullu varyansıdır (veri tek bir nokta olduğunda tamdır).

<!--en:e45ea57b-->
- **Atasal zincir:** Daha büyük olan $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$ ileri adım varyansını kullanır (VP üzerinde $\mathcal{N}(\mathbf{0}, \mathbf{I})$ verisi için tamdır).

<!--en:06b4d705-->
::: {.slide title="2B Karışım Üzerinde Birinci Mertebe Adım Hatası" layout="tight"}

<!--en:b3f03045-->
[Adım Bütçeleri Boyunca Tam Tahmin Edici]{.kicker}

<!--en:3d5ba352-->
Tam karışım tahmin edicisi `pred_exact` ile $20{,}000$ başlangıçtan $N \in \{5, 10, 20, 50, 200, 1000\}$ adım boyunca DDIM ($\eta = 0, 1$) ve atasal zincir çalıştırmak saf ayrıklaştırma hatasını yalıtır:

<!--en:a7467eb7-->
- **$O(1/N)$ birinci mertebe yakınsaması:** $\eta = 0$ örneklerinin 1000 adımlı yörüngeye olan ortalama $L_2$ uzaklığı $N$ her iki katına çıktığında yarıya iner ($5$ adımda $0.40$ $\to$ $10$ adımda $0.21$ $\to$ $50$ adımda $0.04$).

<!--en:e13a16b0-->
- **Kaba adımlarda sistematik mod büzülmesi:** $N = 10$ adımda deterministik DDIM ($\eta = 0$), bir adım boyunca $\hat{\boldsymbol\epsilon}$ değerini sabit tutmak fazla gürültü sildiği için mod içi yayılımı **$0.38$** düzeyine büzüştürür (gerçek veride $0.48$).

<!--en:a93e9303-->
::: {.slide title="2B Karışım Üzerinde Birinci Mertebe Adım Hatası (Devamı)" layout="tight"}

<!--en:b3f03045-2-->
[Adım Bütçeleri Boyunca Tam Tahmin Edici]{.kicker}

<!--en:f0d504a6-->
- **$\eta = 1$ neden daha da fazla büzülür ($0.32$)?** İlintili tutulan $\hat{\boldsymbol\epsilon}$ gürültüsünü dik taze $\boldsymbol\xi$ gürültüsüyle değiştirmek $\hat{\mathbf{x}}_0$ ile olan pozitif çapraz terimi yok eder; buna karşılık atasal zincir yayılımı **$0.52$** düzeyine şişirir.

<!--en:03f24b62-->
::: {.slide title="İkinci Mertebe Tümleştirme: Heun Tahmin Edici-Düzeltici Yöntemi"}

<!--en:b7783c2c-->
[Ayrıklaştırma Hatasını O(h) Düzeyinden O(h²) Düzeyine İndirme]{.kicker}

<!--en:540d9aaa-->
- **Yamuk kuralıyla eğim ortalaması:** $\bar{\mathbf{x}}'$ noktasına bir Euler deneme adımı atar, başlangıç ve bitiş eğimlerinin ortalamasını alır (adım başına $2$ NFE) ve yerel hatayı $O(\Delta^2)$ mertebesinden $O(\Delta^3)$ mertebesine indirir.

<!--en:c81a22c5-->
- **$\mathcal{N}(\mathbf{0}, \mathbf{I})$ üzerinde nicel kontrol ($\bar\sigma: 1 \to 0.5$):** Tam çarpan $0.7906$ iken Euler $0.7500$ ($-0.0406$ hata), Heun ise $0.8000$ ($4.3\times$ daha küçük $+0.0094$ hata) verir.

<!--en:df160eb3-->
::: {.slide title="Üstel Tümleştiriciler ve Çok Adımlı Çözücüler"}

<!--en:9d90d635-->
[Adım Başına Tek Değerlendirmeyle İkinci Mertebe Doğruluk]{.kicker}

<!--en:f3b32664-->
- **Üstel tümleştirici koordinatları ($\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$):** Doğrusal sürüklenmeyi analitik olarak tümleştirir ve geriye yalnızca sinir ağının sürdüğü $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ denklemini bırakır.

<!--en:fa9977c7-->
- **2. mertebe Adams-Bashforth (`multistep_sample` / DPM-Solver++):** **Adım başına 1 NFE** maliyetle orta noktaya doğrusal dışdeğerleme yapmak için bir önceki $\Delta'$ adımından önbelleğe alınan $\hat{\boldsymbol\epsilon}'$ eğimini yeniden kullanır.

<!--en:7d1a2af9-->
::: {.slide title="Adım Izgarası Yerleşimi: Doğrusal, VP ve EDM Izgaraları"}

<!--en:e636bdeb-->
[Çözücü Değerlendirmelerini Nerede Harcamalıdır?]{.kicker}

<!--en:d014ea05-->
Karras ve arkadaşları (2022), $\{\bar\sigma_0, \ldots, \bar\sigma_N\}$ **örnekleme adım ızgarasını** eğitim çizelgesinden ayırarak $\bar\sigma^{1/\rho}$ cinsinden eşit aralıklı polinom **EDM ızgarasını** ($\bar\sigma_{\max} = 80, \bar\sigma_{\min} = 0.002, \rho = 7$) önermiştir:

<!--en:221b167d-->
- **$\bar\sigma = \sigma/\alpha$ bütçe dağılımı karşıtlığı:** 10 adımlık bir bütçede VP ve EDM ızgaraları çok yüksek gürültüde ($\bar\sigma > 4$; görüntülerin neredeyse saf Gauss gürültüsü ve yörüngelerin düz olduğu bölge) $4$ adım harcarken, doğrusal ızgara $\infty \to 9 \to 4$ sıçraması yapar ve **$10$ adımının $7$ tanesini yapının oluştuğu kritik $\bar\sigma \in [0.11, 4.0]$ kuşağına** yerleştirir.

<!--en:479480f9-->
::: {.slide title="Giysiler Üzerinde Deterministik ve Stokastik Örnekleyiciler"}

<!--en:f61326be-->
[Adım Sayıları Boyunca Ampirik Kıyaslama]{.kicker}

<!--en:3a9c6776-->
Eğitilmiş sınıfa koşullu Fashion-MNIST U-Net modeli üzerinde eşleştirilmiş üç gürültü çekilişi boyunca 1000 örneklik FD değerlendirilir (ortalama $\pm$ yarı aralık; gerçek-gerçek tabanı $0.15$–$0.2$ yarı aralıkla yaklaşık $0.9$ düzeyindedir):

<!--en:de1648c2-->
- **Deterministik DDIM ($\eta = 0$) $\le 200$ adımlık her bütçede üstündür:** $10$–$200$ adım boyunca $\eta = 1$ seçeneğinden üçte bir ile neredeyse yarı yarıya daha düşük FD alır ve $50$ adımda ($\approx 1.7$–$1.8$) şimdiden $1{,}000$ adımlık platoya ($\approx 1.3$) yaklaşır.

<!--en:9ec3b90f-->
- **Atasal zincir $\le 100$ adımda neden başarısız olur?** $\sigma_t^2(1 - \kappa^2)$ ileri adım varyansı kaba ızgaralarda görüntülere çok fazla gürültü enjekte eder, $50$ adımda $\mathrm{FD} \approx 8$–$11$ puanı alır (yaklaşık $5.4$ olan 10 adımlı DDIM'den bile kötü) ve $\eta = 0$ ile ancak $1{,}000$ adımda eşitlenir.

<!--en:b62e53aa-->
::: {.slide title="Eşit Değerlendirme Sayısında Çözücü Mertebesi ve Adım Izgarası"}

<!--en:46fccc65-->
[Euler, Heun ve Çok Adımlı Çözücülerin Kıyaslanması]{.kicker}

<!--en:6c65ad2f-->
Euler, Heun (adım başına $2$ NFE) ve 2. mertebe Adams-Bashforth çok adımlı çözücüsünü (adım başına $1$ NFE) üç ızgara boyunca eşit **ağ fonksiyon değerlendirmesinde (NFE)** karşılaştırmak, ızgara yerleşimi ile çözücü mertebesinin güçlü biçimde etkileştiğini gösterir:

<!--en:287de2eb-->
::: {.slide title="Ağ Fonksiyon Değerlendirmelerine Karşı FD Yakınsaması"}

<!--en:fbaeacd5-->
[Modelin Asimptotik Platosuna Ulaşma]{.kicker}

<!--en:cd0329d5-->
FD değerini log-log eksenlerde toplam ağ değerlendirmesine karşı çizmek, her çözücünün modelin asimptotik kalite tavanını ($\mathrm{FD} \approx 1.15$–$1.30$) ne kadar hızlı doyurduğunu gösterir:

<!--en:0e455f05-->
- **2. mertebe Heun ile 20 değerlendirme yeterlidir:** Doğrusal ızgarada Heun yalnızca $20$ değerlendirmede ($11$ adım) $\mathrm{FD} \approx 1.2$–$1.3$ düzeyine ulaşarak **$1/50\text{th}$ hesaplama maliyetiyle** $1{,}000$ atasal adıma yetişir.

<!--en:0f6bc60d-->
- **Çok adımlı için 50, Euler için 50 ile 100 değerlendirme:** Çok adımlı çözücü doğrusal ızgarada $50$ değerlendirmede $\approx 1.2$–$1.3$ düzeyine ulaşırken Euler orada hâlâ $\approx 1.4$–$1.5$ düzeyindedir.

<!--en:c9a3263b-->
- **EDM ızgaraları burada $10$–$20$ NFE bütçesinde neden geride kalır?** Adımların $40\%$ kadarını $\bar\sigma > 4$ bölgesinde harcamak $28 \times 28$ giysilerin şekillendiği orta rejimi adımsız bırakır.

<!--en:b6849935-->
::: {.slide title="Kılavuzlama Altında (γ = 1, 2) Yörünge Hatası ve FD"}

<!--en:a684a361-->
[Çözücülerin 200-NFE Referansına Karşı Karşılaştırılması]{.kicker}

<!--en:d5c4a253-->
Daha düşük FD her zaman görüntü başına daha küçük ODE tümleştirme hatası anlamına mı gelir? $\gamma = 1$ (kılavuzlamasız koşullu) ve $\gamma = 2$ (CFG) ölçeklerinde FD ile birlikte 200-NFE Heun referansına olan piksel başına RMS uzaklığı ölçülür:

<!--en:f9e1a285-->
- **Dağılımsal FD ile noktasal yörünge doğruluğu:** $10$ NFE ($\gamma = 1$) bütçesinde Heun, Euler'den *daha büyük* noktasal RMS hatasına sahiptir (yaklaşık $0.1$ karşısında $0.12$–$0.13$) ama **yarı yarıya düşük FD** alır (yaklaşık $3.2$ karşısında yaklaşık $1.6$): Euler görüntüleri ortalamaya doğru bulanıklaştırırken Heun tam yörüngeyi hafifçe aşan keskin giysiler çizer.

<!--en:66920238-->
- **Kılavuzlama altında ($\gamma = 2$) çok adımlı çözücü kazanır:** $(1-\gamma)\mathbf{u}_\varnothing + \gamma\mathbf{u}_c$ dışdeğerlemesi ODE'yi sertleştirir; 2. mertebe çok adımlı çözücü hem en düşük RMS yörünge hatasını elde eder hem de $50$ değerlendirmede $\gamma = 2$ FD platosuna ulaşır.

<!--en:fead584f-->
::: {.slide title="Paylaşılan Gürültüden Örnekleyici Kusurlarının Görselleştirilmesi"}

<!--en:36b77850-->
[Deterministik Yakınsama ve Atasal Beneklenme]{.kicker}

<!--en:6b03ffdb-->
Bire bir aynı $\mathbf{z}$ başlangıç gürültüsü ve sınıf etiketlerinden dört örnekleyici boyunca sekiz giysi üretmek, nicel tabloyu bir bakışta görünür kılar:

<!--en:4c0fab78-->
- **Satır 1 (Atasal, 50 adım):** Fazla ileri adım varyansı arka planlar ve kumaşlar üzerinde gözle görülür tuz-biber beneklenmesi bırakır.

<!--en:07fdb450-->
- **Satır 2 (DDIM, 10 adım):** İnce baskıları ve yaka kenarlarını düzleştirip siler.

<!--en:83d39a60-->
- **Satır 3 ve 4 (DDIM 50 ile Heun 20 NFE):** Duruş, gölgeleme ve keskin ayrıntılarda sütun sütun eşleşerek her ikisinin de aynı deterministik ODE gönderimine yakınsadığını doğrular.

<!--en:56d0473d-->
::: {.slide title="Örnekleyici Seçimi İçin Pratik Protokol"}

<!--en:ddfced43-->
[Yeni Bir Model İçin Örnekleme Nasıl Ayarlanır?]{.kicker}

<!--en:1e410eda-->
En iyi adım sayısı görüntü çözünürlüğüne, eğitim çizelgesine ve $\gamma$ kılavuzlama ölçeğine bağlı olduğundan, yeni bir modeli devreye alırken eşleştirilmiş ikiye katlama protokolünü kullanın:

<!--en:88b1ce0e-->
1. **Eşleştirilmiş gürültü tohumlarını ve kalibre edilmiş bir ölçütü sabitleyin:** Sabit bir $\mathbf{Z}$ doğrulama gürültü tensörü ($n \ge 1{,}000$) çekin ve FD değerini aynı $n$ boyutundaki gerçek-gerçek referans tabanına karşı ölçün.

<!--en:c9793c4d-->
2. **Modelin doğal eğitim ızgarasında deterministik başlayın:** Eğitim yolunun ızgarası üzerinde ($\gamma = 1$ için) 2. mertebe Heun ya da ($\gamma > 1$ kılavuzlamalı üretim için) 2. mertebe çok adımlı / DPM-Solver++(2M) kullanın.

<!--en:d0b27102-->
3. **FD değişimi çalıştırmalar arası yayılımın altına inene dek NFE sayısını ikiye katlayın:** Değerlendirmeleri ikiye katlamak ($10 \to 20 \to 50 \to 100$) FD değerini çoklu tohum aralığından daha az oynattığında çözücü ayrıklaştırma hatası ihmal edilebilir düzeydedir; gerçek tabana kalan fark model kapasitesi veya eğitim hatasıdır.

<!--en:3b9842a6-->
::: {.slide title="Deterministik ODE Ters Çevirmesi: Görüntüden Gizil Koda"}

<!--en:95218bad-->
[Olasılık Akışı ODE'sini İleri Yönde Çalıştırma]{.kicker}

<!--en:2b3bfc29-->
Olasılık akışı ODE'si deterministik ve tersinir olduğundan, Euler adımlarını $t = 0$ anından $1$ anına doğru yukarı çalıştırmak (`ddim_invert`) herhangi bir gerçek $\mathbf{x}_0$ görüntüsünü $\mathbf{z} = \mathbf{x}_1$ gizil gürültü koduna kodlar:

<!--en:35d96e43-->
::: {.slide title="Gidiş-Dönüş Ters Çevirme Hatası ve Kod Normunun Çözümlenmesi"}

<!--en:27f9d156-->
[Ters Çevrilmiş Kodlar Neden N(0, I) Dağılımından Daha Dardır?]{.kicker}

<!--en:b6a4250b-->
- **Yerel eğim uyuşmazlığı:** İleri Euler ($t \to t'$) $\hat{\boldsymbol\epsilon}$ değerini alt uç olan $t$ noktasında, ters Euler ($t' \to t$) ise $\hat{\boldsymbol\epsilon}$ değerini üst uç olan $t'$ noktasında değerlendirir.

<!--en:b4cb1a1f-->
- **Alan pürüzlülüğü değil ayrıklaştırma hatası:** Adım sayısı $10 \to 50 \to 200$ olarak arttıkça gidiş-dönüş MSE değeri hem U-Net modelimizde hem de tam 2B kâhinde $100\times$ üzerinde düşer ($\approx 0.035 \to \approx 0.003 \to 0.0002$).

<!--en:54f5ad84-->
- **Kod normu büzülmesi (`std` $\approx 0.7$–$0.85 < 1$):** İleri Euler eğri yollar üzerinde varyansı eksik büyütür.

<!--en:05f31c43-->
::: {.slide title="Gizil Uzayda Küresel Aradeğerleme (Slerp)"}

<!--en:919a23ac-->
[İki Gerçek Görüntü Arasında Gezinme]{.kicker}

<!--en:c3acfe97-->
Ters çevrilmiş iki $\mathbf{z}_0, \mathbf{z}_1 \in \mathbb{R}^{784}$ gürültü kodu arasında neden doğrusal aradeğerleme ($(1 - u)\mathbf{z}_0 + u\mathbf{z}_1$) yapamayız?

<!--en:50f414de-->
- **Yüksek boyutta norm çökmesi tehlikesi:** $d = 784$ boyutta iki bağımsız Gauss vektörü $r \approx \sqrt{d}$ normuyla birbirine neredeyse diktir ($\omega \approx \pi/2$). Doğrusal orta noktaları $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$, $r / \sqrt{2} \approx 0.71\,r$ normuna düşerek gürültü gidericinin eğitildiği $\mathcal{N}(\mathbf{0}, \mathbf{I})$ kabuğunun tamamen dışına çıkar.

<!--en:583f37ca-->
- **Küresel doğrusal aradeğerleme (Slerp):** $\cos\omega = \frac{\mathbf{z}_0^\top \mathbf{z}_1}{\|\mathbf{z}_0\|\|\mathbf{z}_1\|}$ açısıyla $\mathbf{z}_0$ ve $\mathbf{z}_1$ noktalarını birleştiren sabit $r$ yarıçaplı büyük çember boyunca döner:
  $$\mathbf{z}_u = \frac{\sin\big((1 - u)\omega\big)\,\mathbf{z}_0 + \sin(u\omega)\,\mathbf{z}_1}{\sin\omega}, \qquad u \in [0, 1]$$

<!--en:a65a007d-->
::: {.slide title="Kısmi Gürültülendirme ile Düzenleme (SDEdit)" layout="tight"}

<!--en:817483fd-->
[Girdi Sadakatini Örnek Gerçekçiliğiyle Takas Etme]{.kicker}

<!--en:b5bc8d8d-->
Kaba bir kullanıcı taslağı ya da bulanık bir birleşim olan $\mathbf{y}$ (burada bulanık 10 sınıf ortalaması silüeti, $\mathrm{FD} \approx 87$) verildiğinde **SDEdit** (Meng vd., 2022), $\mathbf{y}$ girdisini bir $t_0 \in (0, 1]$ ara zamanına kadar bozar ve $t_0$ anından $0$ anına geriye tümleştirir:

<!--en:cc6d139e-->
- **Küçük $t_0 = 0.3$ (yüksek sadakat, düşük gerçekçilik):** Girdiye olan piksel MSE uzaklığını küçük tutar ($\approx 0.02$), ancak gürültü doğal olmayan bulanıklığı silemeyecek kadar zayıftır ($\mathrm{FD} \approx 30$).

<!--en:e0d7ade2-->
- **En uygun bölge $t_0 = 0.7$:** Gürültü yüksek frekanslı bulanıklığı silerken $\alpha_{0.7} = 0.3$ kaba duruş ve silüeti koruyarak keskin dokular sentezler ($\mathrm{FD} \approx 4$).

<!--en:6a14dc9b-->
- **Tam gürültü $t_0 = 1.0$:** $\mathbf{y}$ girdisini tamamen unutur ($\mathrm{FD}$ $2$ altında).

<!--en:cf2dca5a-->
::: {.slide title="Kısmi Gürültülendirme ile Düzenleme (SDEdit) (Devamı)"}

<!--en:817483fd-2-->
[Girdi Sadakatini Örnek Gerçekçiliğiyle Takas Etme]{.kicker}

<!--en:7e58945b-->
$t_0$ büyüdükçe $\mathbf{y}$ girdisine olan uzaklık yükselirken FD düşer:

<!--en:53c32f85-->
::: {.slide title="Sıfır Örnekli Yerine Koymalı İç Boyama"}

<!--en:96b81cd3-->
[Kısmi Piksel Gözlemlerine Koşullama]{.kicker}

<!--en:0a69ec22-->
İkili bir $\mathbf{m} \in \{0, 1\}^{28 \times 28}$ maskesi üzerindeki bilinen $\mathbf{y}$ pikselleri (burada görüntünün üst yarısı) verildiğinde **yerine koymalı iç boyama** (Song vd., 2021), standart DDIM adımları çalıştırır ve her $s$ düzeyinde maskeli bölgenin üzerine $\mathbf{y}$ görüntüsünün taze gürültülendirilmiş bir kopyasını yazar:

<!--en:45c76bff-->
- **Yeniden eğitim gerekmez:** Farklı başlangıç gürültüsü çekilişlerinden birbirinden farklı alt yarı tamamlamaları doğar.

<!--en:42d2eda1-->
- **Sınır birleşim izi kısıtı:** Maskesiz adım ve üzerine yazma ayrı gerçekleştiğinden 14. satır birleşim çizgisinde doku uyumsuzlukları belirebilir (RePaint yönteminin ileri-geri yeniden örnekleme adımlarıyla giderilir; Lugmayr vd., 2022).

<!--en:567c26bf-->
::: {.slide title="Kavram Kontrolü: DDIM, Heun ve Slerp Geometrisi"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:6b539ce5-->
Hızlı difüzyon çözücüleri ve deterministik ters çevirme anlayışınızı sınayın:

<!--en:8ef7ae23-->
1. **$\eta = 1$ değerinde gürültü yenileme oranı:** 10 adımlı bir VP ızgarasında ilk adım $\bar\sigma_t = 152$ düzeyinden $\bar\sigma_s = 59$ düzeyine iner. $\mathrm{SNR} = 1/\bar\sigma^2$ olduğuna göre, $\eta = 1$ seçildiğinde $s$ düzeyindeki gürültü varyansının ne kadarı ($f = 1 - \mathrm{SNR}_t/\mathrm{SNR}_s$) taze $\boldsymbol\xi$ gürültüsüyle değiştirilir?

<!--en:5ccbe724-->
2. **Atasal örnekleme 50 adımda neden beneklenir?** İkisi de $1{,}000$ adımda başa baş geldiği halde, 50 adımlı DDIM ($\eta = 0$) net görüntüler ($\mathrm{FD} \approx 1.7$–$1.8$) üretirken 50 adımlı atasal zincir neden kumlu görüntüler ($\mathrm{FD} \approx 8$–$11$) üretir?

<!--en:7b1b1db8-->
3. **DDIM gidiş-dönüş ters çevirmesi ne zaman tamdır?** Tam bir hız kâhini altında `ddim_sample(ddim_invert(x0))` hangi veri dağılımı için yalnızca $1$ adımda tamdır ve iki $\mathbf{z}_0, \mathbf{z}_1$ kodu arasında doğrusal aradeğerleme neden başarısız olur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:bf7b2738-->
1. $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s = (\bar\sigma_s / \bar\sigma_t)^2 = (59 / 152)^2 \approx 0.151$ olduğundan gürültü varyansının $f = 1 - \kappa^2 \approx \mathbf{84.9\%}$ kadarı taze gürültüyle değiştirilir.

<!--en:e459bb30-->
2. Atasal zincir $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$ ileri adım varyansını enjekte eder. Düşük gürültüdeki 50 adımlı bir ızgarada $\sigma_t^2/\sigma_s^2 \gg 1$ olduğundan giysi neredeyse belirlenmişken aşırı gürültü enjekte edilir; $1{,}000$ adımda ise $\sigma_t^2/\sigma_s^2 \approx 1$ olur.

<!--en:b916dd2e-->
3. Ters çevirme, yörüngeler boyunca $\hat{\boldsymbol\epsilon}$ sabit olduğunda (tek bir veri noktası) 1 adımda tamdır. $r$ normlu iki dik kod için $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ doğrusal orta noktası normca $r/\sqrt{2} \approx 0.71r$ değerine büzülerek birim Gauss kabuğunun dışına düşer.

<!--en:077f6107-->
::: {.slide title="Özet: Hızlı Örnekleyiciler, Ters Çevirme ve Düzenleme"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:2749fff8-->
| Yöntem / araç | $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha, \sigma/\alpha)$ güncelleme kuralı | Mertebe ve adım maliyeti | Temel ampirik sonuç ve rolü |

<!--en:3b9db009-->
| **DDIM ($\eta = 0$)** | $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}_t$ | 1. mertebe ($O(h)$), 1 NFE | Akış ODE'si üzerinde tam Euler; platoya ulaşmak için $50$–$100$ NFE ister |

<!--en:b2f79ceb-->
| **Stokastik DDIM ($\eta > 0$)** | $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\hat{\boldsymbol\epsilon} + \tilde\sigma\boldsymbol\xi$ | 1. mertebe SDE, 1 NFE | $\eta = 1$ sonsal varyansı kullanır; $\le 200$ adımda $\eta = 0$ gerisindedir |

<!--en:dd654f99-->
| **Heun yöntemi** | Euler başlangıç ve deneme eğimlerinin ortalaması | 2. mertebe ($O(h^2)$), 2 NFE | Doğrusal ızgarada asimptotik FD platosuna **$20$ NFE** ile ulaşır |

<!--en:ab614edd-->
| **Çok adımlı (AB2 / DPM++)** | $\bar{\mathbf{x}}_t + \Delta\big(\hat{\boldsymbol\epsilon}_t + \frac{\Delta}{2\Delta'}(\hat{\boldsymbol\epsilon}_t - \hat{\boldsymbol\epsilon}')\big)$ | 2. mertebe ($O(h^2)$), 1 NFE | Önceki eğimi yeniden kullanır; CFG ($\gamma = 2$) altında en iyi çözücüdür |

<!--en:8689de0c-->
| **DDIM ters çevirme ve Slerp** | İleri Euler $t: 0 \to 1$; büyük çember yayı | $O(h)$ gidiş-dönüş hatası | $\|\mathbf{z}\|$ normunu koruyarak gerçek görüntüleri $\mathbf{z}$ kodlarına kodlar |

<!--en:4258547b-->
| **SDEdit ve iç boyama** | $t_0 \in (0, 1)$ başlangıcı veya $\mathbf{m}$ maskesi üzerine yazma | Sıfır örnekli (yeniden eğitim yok) | $t_0$ sadakat ile gerçekçiliği dengeler; maske yazımı eksik bölgeleri doldurur |
