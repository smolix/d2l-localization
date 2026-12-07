<!--en:0962c676-->
# Tümleştirme Yoluyla Örnekleme

<!--en:86042f8f-->
Bir Gauss yolu boyunca eğitilmiş bir ağ her $t \in [0, 1]$ gürültü düzeyinde $\mathbf{u}_t(\mathbf{x})$ marjinal hızını (ya da eşdeğer olarak $\nabla \log p_t(\mathbf{x})$ skorunu) tahmin eder. Peki bu deterministik vektör alanını $t = 1$ anındaki $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ dağılımından $t = 0$ anına doğru geriye tümleştirmek, neden sabit düzeyli Langevin zincirlerinin kaçırdığı tam $0.5, 0.3, 0.2$ mod ağırlıklarıyla $p_0$ dağılımına uyan örnekler üretir?

<!--en:a7f344f8-->
Bu güvence olasılık taşınımının *süreklilik denkleminden* gelir. Her bir $p_t(\mathbf{x} \mid \mathbf{x}_0)$ koşullu Gauss bulutu kendi koşullu hızı altında kütle korunumunu sağladığından, $p(\mathbf{x}_0)$ üzerinden ortalama almak $p_t$ marjinal yoğunluğunun $\mathbf{u}_t(\mathbf{x})$ sonsal ortalama hızı tarafından taşındığını gösterir. :citet:`song2021score` deterministik örneklemeyi bu *olasılık akışı ODE'si* üzerinden formüle ederken, :citet:`ho2020denoising` stokastik bir ters Markov zinciri üzerinden örnekleme yapmıştır; birazdan göstereceğimiz üzere DDPM'nin her atasal adımı birinci mertebeden olasılık akışı ODE'sinin bir Euler adımı artı mevcut gürültü düzeyindeki bir Langevin adımına ayrışır. Bu bölümde her iki örnekleyiciyi de türetiyor, ODE'yi yoldan bağımsız $(\bar{\mathbf{x}}, \bar\sigma)$ koordinatlarında ifade ediyor ve eğitilmiş ağları üç modlu karışım üzerinde tam kâhinle karşılaştırıyoruz.

<!--en:ee3537de-->
Her bölüm kendi başına çalışan bir not defteri olduğundan, aşağıdaki hücre :numref:`sec_diffusion-gaussian-paths` içinden ihtiyacımız olan öğeleri yeniden kurar: üç modlu karışım ve onun iki yolu olan varyans koruyan (VP) yol ile doğrusal yol. Hücre ayrıca önceki bölümde olduğu gibi kodun `oracle` adını verdiği, herhangi bir noktada ve gürültü düzeyinde karışımın tam $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ sonsal ortalamalarını tanımlar. Ardından bu bölümün her örnekleyicisi için birer tane olmak üzere iki ağı yeniden eğitir: akış için doğrusal yol üzerinde bir hız modeli ve DDPM zinciri için VP yolu üzerinde bir gürültü modeli. Eğitim tarifi adım sayısının yarıya indirilmesi dışında önceki bölümle aynıdır ve yirmi bin adım yeterlidir. Bunu göstermek amacıyla hücre, önceki bölümün hız için yaklaşık $4.9$ ve gürültü için $0.54$ olan tabanlarıyla karşılaştırılmak üzere son bin adımın ortalama eğitim kaybını yazdırır. İki eğitim birlikte tek bir GPU üzerinde yaklaşık bir dakika sürer.

<!--en:3322648f-->
Her iki kayıp da kendi tabanındadır: her iki ağın da regresyondan öğreneceği pek bir şey kalmamıştır. Asıl önemli olan yerde, yani örneklerde kâhine ne kadar yaklaştıkları bu bölümün son kısmının konusudur.

<!--en:f4c9350a-->
## Olasılık Kütlesinin Taşınımı

<!--en:c111e835-->
Bir hız alanının bir yoğunluğa ne yaptığıyla başlayalım. $p_t$ dağılımına sahip bir nokta bulutu alın ve her noktanın kısa bir süre boyunca kendi konumundaki $\mathbf{u}_t(\mathbf{x})$ hızıyla hareket etmesine izin verin. Hiçbir nokta yaratılmaz veya yok edilmez; bu yüzden $\mathbf{x}$ konumundaki yoğunluk yalnızca içeri akan kütle eksi dışarı akan kütle kadar değişebilir. Birim zamanda küçük bir pencereden geçen kütle, yoğunluk çarpı hız olan $p_t \mathbf{u}_t$ büyüklüğüdür. Bu akışın $\mathbf{x}$ etrafındaki küçük bir kutudan birim hacim başına net olarak dışarı taşıdığı miktar, onun $\nabla \cdot (p_t \mathbf{u}_t) = \sum_i \partial (p_t u_{t,i}) / \partial x_i$ ıraksamasıdır ve oradaki yoğunluk tam bu hızda düşer. Akışkanlar mekaniğinin *süreklilik denklemi* budur:

<!--en:43d1a915-->
Bir yoğunluk ve bir hız alanı bu denklemi sağladığında, alanı izleyen noktalar ileri ya da geri her zaman anında yolun yoğunluğunu korur. Peki :numref:`sec_diffusion-gaussian-paths` içindeki marjinal hız, $p_t$ ile birlikte bu denklemi sağlar mı?

<!--en:6d8a6d00-->
Önce tek bir temiz $\mathbf{x}_0$ noktası ele alın. Gürültülü sürümleri $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ Gauss bulutunu oluşturur ve buluttaki her nokta, onu $\mathbf{x}$ konumuna yerleştiren gürültü $\boldsymbol\epsilon = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$ olmak üzere $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ koşullu hızıyla hareket eder. $\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)$ adını vereceğimiz bu alan söz konusu tek bulutu doğru biçimde taşır: $\boldsymbol\epsilon$ gürültüsünü koruyan bir nokta her zaman anında buluttan bir çekiliş olan $\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ konumunda durur; dolayısıyla bulut ve kendi hız alanı süreklilik denklemini sağlar. $p_t$ marjinal yoğunluğu bulutların veri üzerinden ortalamasıdır ve denklem yoğunluk cinsinden doğrusaldır; bu yüzden bulutların denklemlerinin ortalamasını almak sağ tarafta ortalaması alınmış kütle akışıyla $p_t$ için bir denklem verir. Bayes kuralı uyarınca $p(\mathbf{x}_0)\, p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})\, p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ olduğundan bu akış şu şekildedir:

<!--en:bc73525b-->
Ortadaki sonsal ortalama, marjinal hızın bizzat tanımıdır. Dolayısıyla tüm bulutların birlikte $\mathbf{x}$ üzerinden taşıdığı kütle oradaki yoğunluk çarpı marjinal hızdır ve $p_t$ ile $\mathbf{u}_t$ süreklilik denklemini sağlar. İzleyen bölümlerdeki örnekleyiciler bu sonuca dayanır. :numref:`sec_mdl-flow-matching-transport` bunu gerektirdiği koşullarla birlikte ispatlar.

<!--en:3115aed0-->
Okur, ortalaması alınmış hızların ortalaması alınmış yörüngeler üretmeyeceği itirazında bulunabilir ve bu itiraz haklıdır. Koşullu yollar (doğrusal yol üzerinde düz doğrular) her zaman anında her noktadan geçer ve her yerde birbirini keser; oysa tek bir alanın iki yörüngesi aynı anda asla buluşmaz, çünkü bir noktanın verilen bir anda yalnızca tek bir hızı vardır. $\mathbf{u}_t$ alanını izleyen bir örnek hiçbir koşullu yolu izlemez. :numref:`fig_diffusion-crossing-paths` tek boyutta iki Gauss karışımı için her iki eğri türünü de çizer: turuncuyla çizilen gürültü sağ moddaki bir temiz noktaya aittir ama yörüngesi sol modda son bulur. Yukarıdaki argüman tekil yörüngeler hakkında hiçbir şey söylemez; alanın her zaman anında *yoğunluğu* yeniden ürettiğini söyler ve bir örnekleyicinin ihtiyaç duyduğu tek şey yoğunluktur.

<!--en:90fccf45-->
![Tek boyutta iki Gauss karışımı için doğrusal yol üzerindeki koşullu yollar ve yörüngeler. Zaman $t = 0$ anındaki veriden (alt) $t = 1$ anındaki gürültüye (üst) doğru akar ve gölgeleme $p_t$ yoğunluğunu gösterir. (a) Temiz bir $\mathbf{x}_0$ noktası (çarpı) ile bir $\boldsymbol\epsilon$ gürültüsünden (içi dolu nokta) oluşan dokuz çiftin koşullu yolları düz doğrulardır ve birbirini keser. (b) Aynı dokuz gürültüden başlayan $\mathbf{u}_t$ marjinal alanının yörüngeleri asla kesişmez. Turuncu gürültü kendi koşullu yolu boyunca sağ modda, yörüngesi boyunca ise sol modda son bulur.](../img/mdl-diffusion-crossing-paths.svg)

<!--en:d2dd39ce-->
Bu sonuç sorumuzu yanıtlar. Tam olarak çözüldüğünde akış mod ağırlıklarını yanlış bulamaz, çünkü her anda kütleyi korur: gürültünün yarısı ağırlığı bir bölü iki olan modda son bulmak zorundadır. Langevin zincirleri veri dağılımına bir kez ulaşsalardı onu yerinde tutarlardı ama onları vadilerin üzerinden oraya taşıyan hiçbir mekanizma yoktu. Tavlanmış basamak dizisi, gürültünün vadileri doldurduğu kaba düzeylerinde vadileri aştı ama kaç düzeye ve kaç adıma ihtiyaç duyduğunu tahmin etmek bize kalmıştı. Akış ise bildiği bir yoğunluktan, standart Gauss dağılımından başlar ve onu güvenceli biçimde veriye taşır. Yine de iki şey ters gidebilir: adımlarımız çözümü yalnızca yaklaşık hesaplar ve ağımız hız alanını yalnızca yaklaşık öğrenir. Bölümün geri kalanı her ikisini de ölçer.

<!--en:86fa4127-->
Öyleyse örnekleyici $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ dağılımından bir $\mathbf{x}$ çeker ve aşağıdaki adi diferansiyel denklemi çözer:

<!--en:62728969-->
Her zaman anında bu denklemin çözümü $p_t$ dağılımından bir çekiliş, $t = 0$ anında ise veriden bir çekiliştir. :citet:`song2021score` buna *olasılık akışı ODE'si* adını vermiştir (:numref:`sec_mdl-probability-flow-ode`). Başlangıçtan sonra rastgele hiçbir şey olmaz: bir örneğin tüm rastgeleliği başlangıç noktasında yatar.

<!--en:8090c07d-->
## Olasılık Akışı ODE'si Üzerinde Euler Yöntemi

<!--en:5d08d962-->
Bir ODE sayısal olarak pek çok küçük düz adımla çözülür. *Euler yöntemi* (:numref:`sec_mdl-euler-runge-kutta`) $1$ ile $0$ arasındaki zamanı $K$ eşit adıma böler ve her adımda noktayı hızın tersi yönünde, $t = 1, 1 - 1/K, \ldots, 1/K$ anlarında $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/K$ kuralıyla taşır. Akış kaç adıma ihtiyaç duyar? Genel veri dağılımları üzerinde akıl yürütmek zordur; bu yüzden :citet:`Nakkiran.Bradley.Zhou.ea.2025` gibi yanıtı apaçık kılan bir veriden başlayıp adım adım ilerleyeceğiz.

<!--en:95c35aa1-->
### Tek Bir Noktadan Veri Ortalamasına

<!--en:4e3536d0-->
Verinin tek bir $\mathbf{x}_0$ noktası olduğunu varsayalım. Doğrusal yol üzerinde ($\alpha_t = 1 - t$, $\sigma_t = t$), $t$ anındaki bir $\mathbf{x}$ noktası $\boldsymbol\epsilon = (\mathbf{x} - (1 - t)\mathbf{x}_0)/t$ gürültüsünü taşır ve $\boldsymbol\epsilon - \mathbf{x}_0 = (\mathbf{x} - \mathbf{x}_0)/t$ hızıyla hareket eder. Her yörünge sabit hızla doğrudan $\mathbf{x}_0$ içine inen düz bir doğrudur ve bir birim uzunluğundaki tek bir Euler adımı, yani $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbf{x}_0$, tam sonucu verir. İki veri noktası olduğunda hız alanı bu tür iki düz alanın sonsal ağırlıklı ortalamasıdır ve yörüngeler sonsal olasılığın bir noktadan diğerine geçtiği bölgede bükülür (:numref:`subsec_mdl-fm-two-point`).

<!--en:9efebc2a-->
Her dağılım nokta kütlelerinin bir karışımıdır ve yörüngeleri sonsal dağılımın kararsız kaldığı her yerde bükülür. $t = 1$ anında sonsal dağılım tümüyle kararsızdır. Saf gürültüden ibaret bir nokta hangi temiz noktadan geldiği hakkında hiçbir bilgi taşımaz; dolayısıyla sonsal dağılım önsel dağılıma eşittir ve

<!--en:bfa66923-->
Bu nedenle bir birim uzunluğundaki tek bir Euler adımı her başlangıç noktasını verinin ortalamasına gönderir. Karışımımız için hiçbir kod çalıştırmadan sonucu öngörebiliriz: $0.5\,(-2.5, -1.5) + 0.3\,(2.5, -1.5) + 0.2\,(0, 2.5) = (-0.5, -0.7)$; yani modların arasında, en yakın moda dört standart sapmadan daha uzakta bir nokta. Daha fazla adımın ne yaptığını görmek için doğrusal yol üzerinde karışımın tam alanı olan `mix.velocity` üzerinde, orijin ve ondan $1.5$ uzaklıktaki dört nokta olmak üzere beş sabit başlangıçtan bir, on ve yüz adımlı Euler yöntemini çalıştırıyoruz.

<!--en:29bfa2e1-->
Tek adımlı sütun tam öngördüğümüz gibidir: beş başlangıcın tamamı hiçbir verinin bulunmadığı $(-0.50, -0.70)$ noktasına iner. On adım şimdiden her başlangıcı bir modun içine, yüz adımın bittiği yerin yaklaşık $0.2$ yakınına ve her zaman veri ortalamasına daha yakın olan iç tarafa yerleştirir; kaba adımlar tek adım hatasının küçük bir kısmını korur. Şimdi her başlangıcın *hangi* moda ulaştığına bakın. Orijin, altındaki başlangıç ve solundaki başlangıç en yüksek ağırlıklı modda, sağdaki başlangıç sağ modda, üstteki ise üst modda son bulur. Kütle korunumu iş başındadır: standart Gauss dağılımının yarısı ağırlığı bir bölü iki olan modda son bulmak zorunda olduğundan, o mod burada Gauss merkezini de içerecek biçimde en geniş başlangıç bölgesini toplar. Üstelik bitiş noktaları mod merkezlerine de yığılmaz. Orijin, bir modun merkezinden yaklaşık bir mod standart sapması kadar uzakta olan $(-1.98, -1.30)$ noktasında son bulur. Akış gürültüden veriye bir gönderimdir ve her başlangıcın kendine ait bir örneği vardır.

<!--en:b4103b81-->
### Her Yol İçin Ortak Koordinatlar

<!--en:8f2bb8b1-->
$t$ zamanındaki Euler adımları yola bağlıdır. VP yolu üzerinde gürültü düzeyi $t = 0.5$ anında hâlâ $\sigma_t = 0.96$ iken $t = 0.1$ anına gelindiğinde $0.32$ değerine düşer (:numref:`sec_diffusion-gaussian-paths`): sürenin ilk yarısı neredeyse hiç gürültü temizlemezken, gürültünün üçte ikisi sonraki beşte ikilik sürede gider. $t$ cinsinden atılan bir adım başlangıcında bulduğu hızla ilerler ve böyle bir eğri üzerinde uzun bir adım hedefi fena halde ıskalar (Alıştırma :exref:`ex_integration-coordinates`). Bu yüzden kütüphanenin örnekleyicisi adımlarını her Gauss yolunun aynı göründüğü koordinatlarda atar. Yolu $\alpha_t$ değerine bölün:

<!--en:d911a327-->
Bu koordinatlarda veri kendi ölçeğini korur ve yalnızca gürültü, veride $\bar\sigma = 0$ değerinden saf gürültüde $\bar\sigma = \infty$ değerine doğru büyür. Her yol :numref:`sec_diffusion-gaussian-paths` içindeki, tavlanmış basamak dizisinin aşağı doğru yürüdüğü varyans patlatan (VE) yola dönüşür ve $\bar\sigma$ onun gürültü düzeyi olur. :citet:`Karras.Aittala.Aila.ea.2022` tüm yolları bu biçimde örnekler. Burada üst çizgi DDPM'nin $\bar\alpha_t = \alpha_t^2$ gösterimindeki kareyi değil, $\alpha_t$ ile bölmeyi ifade eder (:numref:`tab_diffusion-notation`). Tek bir koşullu yol boyunca $\bar{\mathbf{x}}$, $\bar\sigma$ cinsinden $\boldsymbol\epsilon$ eğimli düz bir doğru üzerinde hareket eder. Marjinal alan bu eğimlerin sonsal ortalaması, yani gürültü tahminidir:

<!--en:c97c14fa-->
İlk denklemin sonsal ortalamasını almak $\bar{\mathbf{x}}_t = \hat{\mathbf{x}}_0 + \bar\sigma_t \hat{\boldsymbol\epsilon}$ bağıntısını verir; dolayısıyla $\bar\sigma_t$ düzeyinden $\bar\sigma_s$ düzeyine inen bir Euler adımı $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon} = \hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$ olur ve $\alpha_s$ ile çarpıldığında şu biçimi alır:

<!--en:15fd5d90-->
Böylece bir adım temiz noktayı ve gürültüyü tahmin eder, ardından ikisini bir sonraki düzeye yerleştirir. :numref:`sec_diffusion-samplers` bu güncellemeyle DDIM adı altında yeniden karşılaşacaktır. Doğrusal yol üzerinde bu adım bizzat $t$ cinsinden Euler adımıdır; $\mathbf{x}_t = (1 - t)\hat{\mathbf{x}}_0 + t\hat{\boldsymbol\epsilon}$ ifadesini $\mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$ içinde yerine koymak bunu hemen gösterir. Diğer yollarda ise farklı bir yöntemdir ve tek bir noktadan oluşan veri için yukarıdaki VP adımında $t$ cinsinden Euler adımının çok uzağa düştüğü yerde her adım uzunluğunda tam sonuç verir (Alıştırma :exref:`ex_integration-coordinates`).

<!--en:df5a835b-->
`ode_sample`, `sigma_bars` fonksiyonunun yolun $t$ ızgarasından hesapladığı bir $\bar\sigma$ düzeyleri listesi boyunca bu adımları atar. Saf gürültüde $\bar\sigma$ sonsuz ve $\bar{\mathbf{x}}$ tanımsızdır; ancak adım yalnızca tahmin edicinin doğrudan gürültünün kendisinden hesapladığı $\hat{\mathbf{x}}_0$ ve $\hat{\boldsymbol\epsilon}$ değerlerine ihtiyaç duyar, bu nedenle ilk adım doğrudan $\mathbf{x}$ üzerinden başlar.

<!--en:e100c2ed-->
Bir örnekleyici herhangi bir $(\alpha, \sigma)$ çiftinde $\hat{\mathbf{x}}_0$ ve $\hat{\boldsymbol\epsilon}$ tahminlerine ihtiyaç duyar; `make_pred` fonksiyonu eğitilmiş herhangi bir türdeki ağı böyle bir tahmin ediciye dönüştürür. Bu bölümde her ağ kendi yolu üzerinde çalışır ve `make_pred` yalnızca ağın tahminini bu ikiliye çevirir. İlerleyen bölümler bir ağı başka bir yolun ızgarası üzerinde çalıştırır; o zaman `make_pred` önce ağın kendi yolu üzerinde aynı log-SNR değerine sahip zamanı (`time_at` içinde ikiye bölmeyle) bulur ve noktayı o yola yeniden ölçekler. Gürültü modelinin tek bir kör noktası vardır. Saf gürültüde, yani $\alpha = 0$ olduğunda $\hat{\mathbf{x}}_0 = (\mathbf{x} - \sigma\hat{\boldsymbol\epsilon})/\alpha$ temiz noktası tanımsızdır, bu yüzden bir gürültü modeli doğrusal yol üzerinde örnekleyici başlatamaz; VP yolunda ise $\alpha$ pozitif kalır, $t = 1$ anında yaklaşık $0.007$ olur ve biz de onu orada kullanırız.

<!--en:fcd347d3-->
### Öğrenilmiş Alan

<!--en:7d579c3a-->
Eğitilmiş hız ağı tam alan gibi davranıp bir adım sonra veri ortalamasına ve on adım sonra modların içine iner mi? Onu $2{,}000$ standart Gauss başlangıcından `ode_sample` fonksiyonunun bir, on ve yüz adımıyla çalıştırıyoruz. İki satır daha eklemek sayıları okunaklı kılar: bizzat verinin kendisinden yapılan ve grafikteki gri noktaları oluşturan $2{,}000$ çekiliş ile aynı başlangıçlardan aynı on adımı atan kâhin. Son olarak hücre, kâhinle çalışan `ode_sample` ile `mix.velocity` kullanan yalın Euler döngüsünü karşılaştırır. Doğrusal yol üzerinde ikisi özdeş adımlar attığından yuvarlama hatasına kadar uyuşmalıdırlar.

<!--en:19ba1928-->
Tek bir adım her başlangıç noktasını $\approx (-0.5, -0.7)$ veri ortalamasına çökertir ($t = 1$ anındaki yüzde birkaçlık küçük bir ağ yaklaşıklama hatasına kadar). On Euler adımı üç modu $0.5, 0.3, 0.2$ civarında ağırlıklarla ayırır; ancak $\approx 3\%$ oranında sapan nokta bırakır (gerçek verideki $1.1\%$–$1.5\%$ oranına karşılık) ve mod içi yayılımı hafifçe daraltır ($0.48$–$0.49$ yerine $0.45$). Tam `oracle` ile 10 Euler adımı çalıştırmak ($0.003$ fark içinde) aynı mod ağırlıklarını ve $0.46$ yayılımını verir. Tam alan da modları neredeyse ağ kadar daralttığına göre daralma çözücüden kaynaklanır. Sapan noktaların ise iki kaynağı vardır: kâhin veriden fazla ama ağdan az olmak üzere $2\%$–$3\%$ sapan nokta bırakır, dolayısıyla hem çözücü hem de ağ katkıda bulunur. 100 Euler adımında öğrenilmiş ağ gerçek verinin sapan nokta oranını ($\approx 1.3\%$), yayılımını ve mod ağırlıklarını Monte Carlo hatası içinde yakalar; tam kâhin üzerindeki `ode_sample` ise açık Euler döngüsüyle tek duyarlıklı kayan nokta hassasiyetine ($10^{-4}$) kadar örtüşür.

<!--en:0dd21ccd-->
## Atasal Zincir ve Ters SDE

<!--en:134342a1-->
DDPM farklı biçimde örnekler. :numref:`fig_diffusion-forward-reverse` içindeki ters zinciri her seferinde gürültülü bir adım atarak $t = 1$ anından $t = 0$ anına doğru çalıştırır. Gürültülü adımlardan oluşan bir zincir neden işe yarasın ve akışla nasıl bir ilişkisi vardır?

<!--en:1292cc6b-->
### Atasal Adım

<!--en:6cde4c64-->
Küçük bir ileri adımın tersi neredeyse Gauss dağılımlıdır (:cite:`sohl2015deep`), temiz nokta verildiğinde ise tam olarak Gauss dağılımlıdır. $s < t$ için Bayes kuralı $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ yoğunluğunu $\mathbf{x}_s$ cinsinden iki Gauss yoğunluğunun, yani $q(\mathbf{x}_t \mid \mathbf{x}_s)$ ileri adımı ile $q(\mathbf{x}_s \mid \mathbf{x}_0)$ gürültülendirmesinin çarpımıyla orantılı kılar; bu nedenle söz konusu dağılım ortalaması $\mathbf{x}_t$ ve $\mathbf{x}_0$ cinsinden doğrusal olan bir Gauss dağılımıdır. Ho ve arkadaşlarının adımı bu ortalamada $\mathbf{x}_0$ yerine $\hat{\mathbf{x}}_0$ koyar ve $s$ anından $t$ anına giden ileri adımın eklediği $\beta = 1 - \alpha_t^2/\alpha_s^2$ varyansıyla taze gürültü ekler. Her $\mathbf{x}_s$, grafiksel bir modelin atasal örneklemesinde olduğu gibi kendi ebeveyni $\mathbf{x}_t$ verilerek çekildiği için bu adıma *atasal* denir. VP yolu üzerinde $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ ve $\nabla \log p_t = -\hat{\boldsymbol\epsilon}/\sigma_t$ skoru ortalamada yerine konup sadeleştirildiğinde adım şöyle yazılır:

<!--en:24bff9d3-->
Bu yeni bir örnekleyici midir, yoksa gürültü eklenmiş eski örnekleyici midir? $1/\sqrt{1 - \beta} \approx 1 + \beta/2$ açılımını yapmak ve $\sqrt\beta\, \mathbf{z}$ gürültüsüyle birlikte $\beta$ cinsinden birinci mertebe terimleri tutmak öğreticidir. Adım bu durumda iki parçaya ayrılır:

<!--en:5444b49e-->
Köşeli parantez içindeki ifade, $p_t$ yoğunluğu üzerinde $h = \beta$ adım büyüklüğüne sahip :numref:`sec_diffusion-denoising` içindeki $\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2} \nabla \log p + \sqrt{h}\, \boldsymbol\xi$ Langevin adımıdır: $p_t$ yoğunluğunu yerinde bırakır ve sapan noktaları ona doğru geri çeker. İkinci terim ise olasılık akışı ODE'sinin $t$ anından $s$ anına geri giden bir Euler adımıdır. VP yolu üzerinde marjinal hız $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$ biçimindedir: bu, $\dot\alpha_t/\alpha_t = -\beta(t)/2$ ve $\alpha_t^2 + \sigma_t^2 = 1$ ile :numref:`sec_diffusion-gaussian-paths` içindeki skor-hız özdeşliğidir. Burada $\beta(t) = 0.1 + 19.9\, t$, VP çizelgesinin hızıdır ve kısa bir adım $\beta \approx \beta(t)\, (t - s)$ değerine sahiptir. Dolayısıyla $t$ anından $s$ anına geri giden Euler adımı noktayı $-(t - s)\, \mathbf{u}_t = \tfrac12 \beta(t)\, (t - s)\, (\mathbf{x}_t + \nabla \log p_t) \approx \tfrac{\beta}{2} (\mathbf{x}_t + \nabla \log p_t)$ kadar taşır; bu da tam olarak ikinci terimdir. Bir atasal adım, mevcut gürültü düzeyinde bir akış adımı artı bir Langevin düzeltmesidir. Zincir ODE'nin yaptığını yapar ve Langevin yarısı noktaları $p_t$ yoğunluğuna geri çekerek daha önceki bir hatanın bir kısmını geri alabilir; uygulamada bunu yapıp yapmadığı, :numref:`fig_diffusion-two-samplers` çiziminin aynı başlangıç noktalarından deterministik ve gürültülü yörüngeleri birlikte gösterdiği :numref:`sec_diffusion-samplers` içinde ölçülür.

<!--en:12dbc865-->
### Ters SDE

<!--en:46c430fc-->
Sürekli zamanda tersine çevirme tam hale gelir. Bu bölümdeki hiçbir kod bu limite ihtiyaç duymaz ama makaleler örnekleyicilerini bu gösterimle yazdığından tek bir gösterim parçasına değinmeye değer. Bir $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ *stokastik diferansiyel denklemi* (SDE), $\Delta t \to 0$ iken aşağıdaki adımların limitinin kısa yazılımıdır:

<!--en:65baf2b6-->
yani deterministik bir $\mathbf{f}$ *sürüklenmesi* artı varyansı zaman adımıyla orantılı büyüyen Gauss gürültüsü. $\sqrt{1 - \beta_k} \approx 1 - \beta_k/2$ ve $\beta_k \approx \beta(t)\, \Delta t$ olduğundan, DDPM'nin ileri zinciri $\Delta t = 1/T$, $\mathbf{f} = -\tfrac12 \beta(t)\, \mathbf{x}$ ve $g^2 = \beta(t)$ ile tam böyle bir adımdır. :citet:`Anderson.1982`, böyle bir sürecin $\Delta t \to 0$ limitinde $t = 1$ anından $t = 0$ anına doğru $\mathbf{x} \leftarrow \mathbf{x} - [\mathbf{f} - g^2 \nabla \log p_t(\mathbf{x})]\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$ adımlarıyla tersine çevrildiğini göstermiştir: bu limitte söz konusu adımlar ileri süreçle aynı $p_t$ marjinallerine sahiptir. Makaleler bu ters süreci zamanın geriye doğru aktığı bir SDE olarak yazar:

<!--en:82da04d9-->
burada $d\bar{\mathbf{W}}$ her geri adımın taze gürültüsünü temsil eder. İkisi neden aynı marjinalleri paylaşır? Geri adımları birbirinden $\tfrac12 g^2 \nabla \log p_t\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$ kadar ayrılır; bu ise $p_t$ üzerinde $h = g^2 \Delta t$ büyüklüğünde bir Langevin adımıdır ve bir Langevin adımı $p_t$ yoğunluğunu yerinde bırakır: atasal adım ayrışımının sürekli zamandaki karşılığı budur. VP yolu için sağdaki ODE, o yolun :eqref:`eq_diffusion-flow-ode` olasılık akışı ODE'si olan $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$ denklemidir. Ters adımlar $\mathbf{x} + \tfrac12 \beta(t) \Delta t\, \mathbf{x} + \beta(t) \Delta t\, \nabla \log p_t + \sqrt{\beta(t) \Delta t}\, \mathbf{z}$ biçimini alır; bu da $\beta = \beta(t)\, \Delta t$ ile açılmış atasal adımdır: atasal zincir birinci mertebeden ters SDE'nin en yalın ayrıklaştırması, yani Euler-Maruyama yöntemidir (:numref:`sec_mdl-euler-maruyama`). Hiç gürültü eklemeyen ODE ile SDE arasında aynı marjinallere sahip koca bir örnekleyici ailesi uzanır: bir örnekleyici ne kadar çok gürültü enjekte ederse, sürüklenmesindeki fazladan yayılımı geri çeken skor terimi o kadar güçlü olur (:numref:`sec_mdl-time-reversal`, :numref:`fig_mdl-dyn-lambda-family`).

<!--en:7cf3032f-->
`ancestral_sample`, herhangi bir yol üzerinde ve herhangi bir `pred(x, alpha, sigma) -> (x0, eps)` tahmin edicisiyle birinci mertebe yaklaşıklamasını değil tam adımı atar. $\mathbf{x}_t$ ve $\hat{\mathbf{x}}_0$ verildiğinde $\mathbf{x}_s$ ortalamasına gider ve $s$ anından $t$ anına giden ileri adımın VP yolunda $\beta$ olan $\sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ varyansıyla gürültü ekler.

<!--en:77c5d3dd-->
Gürültü modeliyle, akışla aynı $2{,}000$ başlangıçtan iki yüz zincir adımı çalıştırıyoruz. Ho ve arkadaşları görüntüler için bin adım kullanmıştı; düzlemde iki yüz adım fazlasıyla yeterlidir.

<!--en:a12f50ed-->
Zincir üç modu $2{,}000$ noktanın örnekleme hatası içinde doğru ağırlıklarla geri kazanır ve sapan noktaları yüz adımlı akışta olduğu gibi yaklaşık yüzde bir veya altında kalır.

<!--en:05668a05-->
## Her İki Örnekleyiciden Örnekler

<!--en:33d87545-->
Şimdiye dek her örnekleyici $2{,}000$ nokta üzerinde birer kez çalıştı; bu sayı ağın hatasını çekiliş şansından ayırmak için çok azdır. Şimdi ağı özdeş koşullar altında kâhinle karşılaştırıyoruz: $20{,}000$ başlangıç, gürültü modelinin iki yüz atasal adımı ve hız modelinin yüz Euler adımı; her biri aynı başlangıçlardan ve zincir için aynı enjekte edilen gürültüyle ağ yerine `oracle` kullanılarak tekrarlanıyor. Bir ağ satırı ile onun kâhin satırı arasındaki her fark böylece yalnızca ağın eseri olur. Bu örneklem boyutunda bir mod ağırlığı yaklaşık $0.0035$ standart hata taşır. Hücre ayrıca ağ ile kâhinin farklı modlara gönderdiği başlangıçları da sayar.

<!--en:294cc471-->
Her iki örnekleyicide de eğitilmiş ağ ve tam kâhin 20 000 başlangıç noktasının yalnızca $0.2\%$ ile $0.5\%$ arasındaki bir kısmını farklı modlara gönderir ve bir ağ çalıştırmasının her mod ağırlığı kendi eşleştirilmiş kâhin çalıştırmasına $0.004$ mesafe içinde ($\approx 0.0035$ binom standart hatası mertebesinde) kalır. Her iki örnekleyici de gerçek verinin yayılımını ($0.01$ içinde) ve sapan nokta oranını ($3s$ ötesindeki Gauss kuyruğu olan $\approx 1.1\%$) yakalar.

<!--en:04b63e24-->
Karışım üzerinde 100–200 adımda deterministik ODE ve stokastik atasal zincir neredeyse özdeş dağılımsal doğruluğa ulaşır. Farklılaştıkları yer yapısal özellikleridir: olasılık akışı ODE'si $\mathbf{x}_1$ gürültüsü ile $\mathbf{x}_0$ verisi arasında deterministik ve tersinir bir eşleme tanımlayarak gizil aradeğerlemeye ve tam olabilirlik hesabına olanak tanır; buna karşılık atasal zincir yörünge boyunca ayrıklaştırma veya skor hatalarını sönümleyebilen Langevin gürültüsü enjekte eder (:numref:`sec_diffusion-samplers`). :numref:`tab_diffusion_models`, bu bölümdeki başlıca üretici modellerin bir yolu, bir hedefi ve bir örnekleyiciyi nasıl bir araya getirdiğini özetler.

<!--en:7f7788bc-->
:Bu bölümün modelleri: ağı eğiten hedef ve yol ile veriyi üreten örnekleyici.

<!--en:49e62904-->
| model | hedef ve yol | örnekleyici | yer |

<!--en:ba306d9b-->
| gürültü giderici skor modeli | tek bir düzeyde $-\boldsymbol\epsilon/\sigma$ skoru | Langevin dinamiği | :numref:`sec_diffusion-denoising` |

<!--en:10c9ea6d-->
| gürültüye koşullu skor ağı | VE yolu üzerindeki basamakların her düzeyinde $\tilde\sigma^2$ ağırlıklı skor | tavlanmış Langevin dinamiği | :numref:`sec_diffusion-gaussian-paths` |

<!--en:722fa829-->
| DDPM | VP yolu üzerinde $\boldsymbol\epsilon$ | atasal zincir veya olasılık akışı ODE'si | :numref:`sec_diffusion-gaussian-paths`, bu bölüm |

<!--en:b4f11a93-->
| akış eşleştirme, düzeltilmiş akış | doğrusal yol üzerinde $\boldsymbol\epsilon - \mathbf{x}_0$ | olasılık akışı ODE'si üzerinde Euler adımları | :numref:`sec_diffusion-gaussian-paths`, bu bölüm |

<!--en:23f12ad9-->
| $\mathbf{v}$-tahmini | kosinüs yolu üzerinde $\mathbf{v}$ | her ikisi de | :numref:`sec_diffusion-gaussian-paths`, :numref:`sec_diffusion-design-space` |

<!--en:7a36f1cc-->
| EDM | VE yolu üzerinde gürültü düzeyine göre yeniden ölçeklenmiş temiz nokta | olasılık akışı ODE'sinin ikinci mertebe çözücüsü | :numref:`sec_diffusion-samplers`, :numref:`sec_diffusion-design-space` |

<!--en:c622172e-->
:numref:`sec_diffusion-images` içinde iki boyuttan, hiçbir tam kâhinin bulunmadığı ve her fonksiyon değerlendirmesinin evrişimli bir U-Net üzerinden ileri geçiş gerektirdiği $28 \times 28$ görüntülere geçiyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:5d8ea303-->
$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \mid \mathbf{x}_t = \mathbf{x}]$ marjinal hızı, $p_t$ marjinal yoğunluğuyla birlikte $\partial_t p_t + \nabla \cdot (p_t \mathbf{u}_t) = 0$ süreklilik denklemini sağlar; bu sayede $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ olasılık akışı ODE'sini $t = 1$ anından $t = 0$ anına tümleştirmek mod ağırlıklarını koruyarak $\mathcal{N}(\mathbf{0}, \mathbf{I})$ dağılımını $p_0$ üzerine taşır. $t = 1$ anından $t = 0$ anına atılan tek bir Euler adımı her başlangıç noktasını $\mathbb{E}[\mathbf{x}_0]$ veri ortalamasına çökertse de, yeniden ölçeklenmiş $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ ve $\bar\sigma = \sigma_t/\alpha_t$ koordinatlarında çalışmak her Gauss yolunu Euler adımı $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$ olan ortak $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ ODE'sine dönüştürür. $\beta$ adım varyansı cinsinden birinci mertebede DDPM'nin stokastik atasal adımı bu olasılık akışı Euler adımı artı $p_t$ üzerindeki bir Langevin adımına ayrışır ve Anderson'ın ters zamanlı SDE'sinin Euler-Maruyama ayrıklaştırmasına karşılık gelir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:0c014eac-->
1. **İki koordinat sisteminde tek bir adım.**
    1. Doğrusal yol üzerinde $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$ adımının $t$ cinsinden $\mathbf{x}_t - (t - s)\, \mathbf{u}_t(\mathbf{x}_t)$ Euler adımına eşit olduğunu gösterin.
    1. Herhangi bir Gauss yolu üzerinde verinin tek bir $\mathbf{x}_0 = \mathbf{0}$ noktası olduğunu varsayalım. $\hat{\boldsymbol\epsilon} = \mathbf{x}/\sigma_t$ olduğunu, $\mathbf{x}_t$ noktasından geçen tam yörüngenin $\mathbf{x}_s = (\sigma_s/\sigma_t)\, \mathbf{x}_t$ biçiminde bulunduğunu ve ilk şıktaki adımın her $s < t$ için bu yörüngeyi tam olarak izlediğini gösterin.
    1. VP yolu üzerinde bu verinin marjinal hızı, $d\sigma_t^2/dt = \beta(t)\, \alpha_t^2$ ve $\beta(t) = 0.1 + 19.9\, t$ olmak üzere $\mathbf{u}_t(\mathbf{x}) = (\dot\sigma_t/\sigma_t)\, \mathbf{x}$ biçimindedir. $\alpha_t \approx 0.28$ ve $\sigma_t \approx 0.96$ olan $t = 0.5$ anından $\sigma_s \approx 0.32$ olan $s = 0.1$ anına tek bir adım atın. $t$ cinsinden Euler adımı $\mathbf{x}$ konumunu hangi çarpanla çarpar ve gerçekte hangi çarpanla çarpmalıdır? Bu sonuç az adımlı bir örnekleyicinin çalışması gereken koordinatlar hakkında ne düşündürür?
   :exlabel:`ex_integration-coordinates`

<!--en:ef6c7b02-->
1. **Gauss verisi için birinci mertebede atasal adım.** ● Verinin $\mathcal{N}(\mathbf{0}, v_0 \mathbf{I})$ dağılımlı olduğunu, dolayısıyla VP yolu üzerinde $v_t = \alpha_t^2 v_0 + \sigma_t^2$ olmak üzere $p_t = \mathcal{N}(\mathbf{0}, v_t \mathbf{I})$ bulunduğunu varsayalım.
    1. Tam skor ve $\beta = 1 - \alpha_t^2/\alpha_s^2$ ile $t$ anından $s$ anına atılan tek bir :eqref:`eq_diffusion-ancestral-score` atasal adımının, $\delta = \beta^2 (1/v_t - 1)/(1 - \beta)$ olmak üzere $p_t$ dağılımını $\mathcal{N}\big(\mathbf{0}, (v_s + \delta)\mathbf{I}\big)$ dağılımına eşlediğini gösterin.
    1. Adım hangi veri dağılımı için tamdır? Karışımın tek bir bileşeni olan $v_0 = 0.25$ gibi standart Gauss dağılımından daha dar veriler için varyans çok büyük mü yoksa çok küçük mü çıkar?
    1. Izgara her biri yaklaşık yarı $\beta$ değerine sahip iki kat fazla adıma inceltildiğinde zincir boyunca biriken hata nasıl değişir?
   :exlabel:`ex_gaussian-paths-ancestral-first-order`

<!--en:62048611-->
1. **Adım büyüklüğü ve Gauss tersine çevirmesi.** ● Atasal zincir küçük adımlar için haklı çıkarılan Gauss geçişleri kullanır. Bu problem adımın ne kadar küçük olması gerektiğini ölçer. $s$ anından $t > s$ anına giden ileri adımın varyansını $\sigma_{t|s}^2 = \sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ ile gösterin.
    1. Tam ters geçişin $q(\mathbf{x}_s \mid \mathbf{x}_t) = \mathbb{E}_{\mathbf{x}_0 \mid \mathbf{x}_t}\big[q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)\big]$ karışımı olduğunu ve kovaryansının $\tau^2 \mathbf{I} + c^2\, \textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$ biçiminde bulunduğunu gösterin; burada $\tau^2 = \sigma_{t|s}^2 \sigma_s^2/\sigma_t^2$, $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ dağılımının varyansı, $c = \alpha_s \sigma_{t|s}^2/\sigma_t^2$ ise onun ortalamasındaki $\mathbf{x}_0$ katsayısıdır.
    1. Tek boyutta verinin eşit olasılıkla $\pm 1$ olduğunu ve $x_t = 0$ alındığını varsayalım. Ters geçişin $\mathcal{N}(\pm c, \tau^2)$ dağılımlarının eşit karışımı olduğunu, bu karışımın tam olarak $\zeta^2 = c^2/\tau^2$ birden büyük olduğunda iki modlu hale geldiğini ve $\zeta^2 = \alpha_s^2 \sigma_{t|s}^2 / (\sigma_t^2 \sigma_s^2)$ olduğunu gösterin. $t - s$ adımı inceltildikçe $\zeta$ nasıl küçülür?
    1. VP yolu üzerinde $t = 0.5$ anından $s = 0.495$, $0.45$ ve $0.3$ anlarına giden adımlar için ve $t = 0.3$ anından $s = 0$ anına giden tek bir adım için $\zeta$ değerini hesaplayın. Hangi ters geçişler iki modludur? Son durumda en iyi ortalamaya sahip bir Gauss geçişi $x_t = 0$ noktasında ne üretir, gerçekte ne üretmelidir?
   :exlabel:`ex_gaussian-paths-gaussian-reversal`

<!--en:b637d11e-->
1. [code] **Bağlanma zamanı.** ● Bir örnek yolun neresinde kendi moduna karar verir? :citet:`Biroli.Bonnaire.deBortoli.ea.2024` bunu klonlama yoluyla ölçer: $p_t$ dağılımından bir noktada başlayın, bağımsız gürültülerle ters zincirin iki kopyasını çalıştırın ve aynı modda bitip bitmediklerini kaydedin.
    1. $2{,}000$ temiz nokta çekin, bunları $t = 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1$ için VP yolu üzerinde $\mathbf{x}_t$ düzeyine gürültülendirin ve her birinden yaklaşık $200\, t$ adımla `ancestral_sample(pred_eps, x_t, vp, steps, t_start=t)` fonksiyonunun iki kopyasını çalıştırın. Bitiş noktaları en yakın ortalama bakımından aynı moda düşen çiftlerin $\varphi(t)$ oranını çizin. $t \to 1$ iken $\varphi$ hangi değere yaklaşır ve neden?
    1. Verinin kovaryans matrisinin en büyük özdeğeri $\Lambda$ olsun. Biroli ve arkadaşları türleşme zamanını, en üst temel doğrultu boyunca sinyalin gürültüye baskın gelmeyi bıraktığı $\alpha_t^2 \Lambda = 1$ koşuluyla tanımlar. Bunu karışım için hesaplayın; elde ettiğiniz eğriyle ve kaba düzeyleri mod ağırlıklarını belirleyen :numref:`sec_diffusion-gaussian-paths` tavlama basamaklarıyla karşılaştırın. :numref:`sec_mdl-flow-matching-transport` içindeki Alıştırma :exref:`ex_mdl-flow-matching-transport-late-decisions` ile :numref:`sec_mdl-fokker-planck-probability-flow` içindeki Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` aynı soruyu tek boyutta iki mod için çözer.
   :exlabel:`ex_gaussian-paths-commitment-time`

<!--en:f35e681c-->
1. **Aynı oran, aynı akış.** ● İki Gauss yolunun katsayıları düzgün pozitif bir $c_t$ fonksiyonu için $\alpha^B_t = c_t\, \alpha^A_t$ ve $\sigma^B_t = c_t\, \sigma^A_t$ bağıntısını sağlasın; böylece her zaman anında aynı log-SNR değerine sahip olsunlar.
    1. $p^B_t(\mathbf{y}) = c_t^{-d}\, p^A_t(\mathbf{y}/c_t)$ olduğunu gösterin. :numref:`sec_diffusion-gaussian-paths` içindeki $\mathbf{u}_t(\mathbf{x}) = (\dot\alpha_t/\alpha_t)\, \mathbf{x} - \big(\sigma_t \dot\sigma_t - \sigma_t^2 \dot\alpha_t/\alpha_t\big) \nabla \log p_t(\mathbf{x})$ skor-hız özdeşliğini kullanarak $\mathbf{u}^B_t(\mathbf{y}) = (\dot c_t / c_t)\, \mathbf{y} + c_t\, \mathbf{u}^A_t(\mathbf{y}/c_t)$ olduğunu gösterin. Buradan olasılık akışı ODE'sinin yörüngelerinin $\mathbf{y}_t = c_t\, \mathbf{x}_t$ bağıntısıyla ilişkili olduğu sonucuna varın.
    1. $\tau(t)$ artan bir fonksiyon olsun. $p_{\tau(t)}$ yolunun $\mathbf{u}$ ile aynı yörüngelere sahip $\dot\tau(t)\, \mathbf{u}_{\tau(t)}$ alanıyla üretildiğini gösterin.
    1. $(\cos\frac{\pi\tau}{2}, \sin\frac{\pi\tau}{2})$ kosinüs yolunun $\tau(t)$ anında doğrusal yolun $t$ anındaki log-SNR değerine sahip olmasını sağlayan $\tau(t)$ zaman dönüşümünü bulun ve $c_t = 1/\sqrt{(1 - t)^2 + t^2}$ olduğunu gösterin. Yeniden ölçekleme yolun neresinde en büyüktür?
    1. Kosinüs yolunun olasılık akışı ODE'si $\mathcal{N}(\mathbf{0}, \mathbf{I})$ dağılımlı veriye ne yapar ve neden? Doğrusal yolun olasılık akışı ODE'si aynı veriye ne yapar?
   :exlabel:`ex_gaussian-paths-same-ratio-same-flow`

<!--en:709ed053-->
[Tartışmalar](https://d2l.discourse.group/t/36889)

<!--en:b17891ec-->
Ters Zamanlı Tümleştirme: ODE'ler ve Atasal Zincirler<br>**süreklilik denklemi · olasılık akışı ODE'si · Euler adımları ve veri ortalaması · yoldan bağımsız koordinatlar · atasal zincir ve ters SDE**

<!--en:acdd0d69-->
::: {.slide title="Hız Alanını İzleme Mod Ağırlıklarını Neden Geri Kazandırır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:28a851ed-->
- **Sabit düzeyli Langevin başarısızlığı:** Yerel $\nabla\log p(\mathbf{x})$ skorları bir kez ulaşıldığında $p$ yoğunluğunu durağan tutar ama modları ayıran $10\text{--}12$ nat derinliğindeki vadiler boyunca sıfır küresel akı sunar.

<!--en:e9eb191e-->
- **Bilinen bir önselden sürekli taşınım:** Ters zamanlı tümleştirme, bilinen $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ önselini $p_t$ boyunca sürekli olarak $p_0$ dağılımına taşır.

<!--en:d51d7799-->
- **Olasılık kütlesinin korunumu:** Hiçbir yörünge yaratılmadığından veya yok edilmediğinden, $k$ moduna inen Gauss başlangıçlarının oranı tam olarak $\pi_k$ değerine eşittir.

<!--en:98b92a54-->
::: {.slide title="Eğitilmiş İki Tahmin Edicimiz ve Tam Kâhin"}

<!--en:5e7332f1-->
[Deneysel Kurulum]{.kicker}

<!--en:29220287-->
Ayrıklaştırma hatasını sinir ağı yaklaşıklama hatasından ayırmak için, eğitilmiş iki `TimeMLP(256, 3)` modeli tam karışım kâhini `oracle` ile kıyaslanır:

<!--en:78aeab7a-->
- **Doğrusal yol hız ağı (`ema_v`):** $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ boyunca $\boldsymbol\epsilon - \mathbf{x}_0$ hedefi üzerinde eğitilir; kuramsal hız tabanına ($\approx 4.91$) ulaşır.

<!--en:e7103092-->
- **VP yolu gürültü ağı (`ema_eps`):** Varyans koruyan çizelge boyunca $\boldsymbol\epsilon$ hedefi üzerinde eğitilir; kuramsal gürültü tabanına ($\approx 0.54$) ulaşır.

<!--en:578bde99-->
- **Tam sonsal kâhin (`oracle`):** Herhangi bir $(\mathbf{x}, \alpha_t, \sigma_t)$ noktasında kapalı biçimli $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ karışım sonsal ortalamalarını hesaplar.

<!--en:81bee7cd-->
::: {.slide title="Kütle Korunumu ve Süreklilik Denklemi"}

<!--en:5ebecffe-->
[Olasılık Taşınımı]{.kicker}

<!--en:18c20a3a-->
- **Kütle akısı vektörü $\mathbf{J}_t = p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})$:** Birim zamanda birim yüzeyden geçen olasılık kütlesini ölçer; negatif ıraksaması yoğunluk artış hızıdır.

<!--en:8cd80059-->
- **Tam marjinal taşınım teoremi:** $(p_t, \mathbf{u}_t)$ süreklilik denklemini sağlıyorsa, $\mathbf{x}_1 \sim p_1$ dağılımından başlayıp $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ ile evrilen parçacıklar her $t \in [0, 1]$ için tam $\mathbf{x}_t \sim p_t$ marjinal yoğunluğuna sahiptir.

<!--en:5a7e8b25-->
::: {.slide title="İspat: Marjinal Hız Süreklilik Denklemini Sağlar"}

<!--en:bd547dcc-->
[Koşullu Bulutlardan Marjinal Yoğunluğa]{.kicker}

<!--en:5476d0df-->
- **Adım 1: Koşullu korunum:** Sabit her $\mathbf{x}_0$ için $p_t(\mathbf{x} \mid \mathbf{x}_0)$ Gauss bulutu $\partial_t p_t(\mathbf{x} \mid \mathbf{x}_0) = -\nabla \cdot \big(p_t(\mathbf{x} \mid \mathbf{x}_0)\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)\big)$ denklemini sağlar.

<!--en:12a5ca55-->
- **Adım 2: Bayes kuralıyla ortalama alma:** $p(\mathbf{x}_0)p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ bağıntısı $p_t(\mathbf{x})$ çarpanını beklentinin dışına çıkarır ve doğrusallık sayesinde $\partial_t p_t = -\nabla \cdot (p_t\mathbf{u}_t)$ elde edilir.

<!--en:c0ff42dd-->
::: {.slide title="ODE Yörüngeleri Neden Koşullu Doğruları İzlemez ve Kesişmez?"}

<!--en:239731d1-->
[Olasılık Akışı ODE'sinin Geometrisi]{.kicker}

<!--en:d7717dce-->
- **Koşullu doğrular her yerde kesişir:** Farklı modlardan gelen düz $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ kirişleri $\mathbb{R}^d \times (0, 1)$ boyunca birbirini keser.

<!--en:9da3e09a-->
- **Marjinal ODE yörüngeleri asla kesişmez:** $\mathbf{u}_t(\mathbf{x})$ her $(\mathbf{x}, t)$ noktasına tek bir hız vektörü atadığından, Picard-Lindelöf teklik teoremi yörüngeleri kesişimlerin etrafından bükerek düzgün bir $\mathcal{N}(\mathbf{0}, \mathbf{I}) \leftrightarrow p_0$ bire bir örten eşlemesine dönüştürür.

<!--en:fc540905-->
::: {.slide title="Euler Yöntemi ve Tek Adımda Ortalamaya Çökme"}

<!--en:f8432f18-->
[Olasılık Akışı ODE'sinin Ayrıklaştırılması]{.kicker}

<!--en:183fe896-->
- **Euler ayrıklaştırması:** $K$ adım boyunca $\mathbf{x}_{t_{k-1}} = \mathbf{x}_{t_k} - \frac{1}{K}\mathbf{u}_{t_k}(\mathbf{x}_{t_k})$.

<!--en:c60ce480-->
- **Genel veride $K = 1$ neden çöker?** $t = 1$ anında $\mathbf{x}_1 = \boldsymbol\epsilon$ değişkeni $\mathbf{x}_0$ verisinden bağımsızdır; dolayısıyla sonsal ortalama küresel veri ortalaması $\mathbb{E}[\mathbf{x}_0]$ olur ve tek bir Euler sıçraması **her başlangıç noktasını** $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$ noktasına gönderir.

<!--en:ab9a783f-->
::: {.slide title="1, 10 ve 100 Euler Adımı Altında Beş Başlangıcın İzlenmesi"}

<!--en:c3906c83-->
[Tam Hız Alanı Yörüngeleri]{.kicker}

<!--en:fc7bd0f5-->
Tam karışım alanı `mix.velocity` fonksiyonunu $(0, 0)$ orijini ve $(\pm 1.5, 0), (0, \pm 1.5)$ olmak üzere beş sabit başlangıç noktasından tümleştirmek, çok adımlı eğriliğin önseli nasıl böldüğünü gösterir:

<!--en:5ffa2c6d-->
- **1 adım:** Beş başlangıcın tamamı modlar arasındaki boş vadide yer alan $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$ noktasına özdeş biçimde çöker.

<!--en:cc9c734c-->
- **10 adım ile 100 adım:** 10 adıma gelindiğinde her yörünge bir moda bağlanmıştır (100 adımlık bitiş noktasının $\approx 0.2$ yakınında, küresel ortalamaya doğru hafifçe yanlı).

<!--en:8f664d33-->
- **Kütle koruyan çekim havzaları:** Beş başlangıçtan üçü (başlangıç noktası dahil) en ağır moda ($(-2.5, -1.5)$ noktasındaki $\pi_1 = 0.5$) akarken, $(1.5, 0)$ noktasından başlayan mod 2'ye ve $(0, 1.5)$ noktasından başlayan mod 3'e akar.

<!--en:d7075b8c-->
::: {.slide title="Yoldan Bağımsız Koordinatlar: α_t ile Yeniden Ölçekleme"}

<!--en:8278fb79-->
[Çizelgeler Arasında ODE Tümleştirmesinin Birleştirilmesi]{.kicker}

<!--en:ba7a3e65-->
- **Evrensel VE koordinatları (Karras vd., 2022):** $\bar\sigma_t = \sigma_t/\alpha_t = e^{-\lambda_t/2}$ gürültü oranıyla $\mathbf{x}_t$ durumunu $\alpha_t$ değerine bölmek doğrusal sürüklenmeyi soğurur; böylece her yol $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ denklemine uyar.

<!--en:23682afb-->
- **Yoldan bağımsız Euler güncellemesi ($\eta = 0$ için DDIM):** $\bar\sigma_t$ düzeyinden $\bar\sigma_s$ düzeyine adım atıp $\alpha_s$ ile çarpmak $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ güncellemesini verir.

<!--en:beb70719-->
::: {.slide title="Yoldan Bağımsız ODE Örneklemesinin Gerçekleştirimi"}

<!--en:9e22d402-->
[Evrensel Tahmin Edici ve Euler Döngüsü]{.kicker}

<!--en:f9e034f5-->
Eşleştirilmiş log-SNR düzeyinde herhangi bir ağ çıktısını $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ çiftine eşleyen `make_pred` ile `ode_sample` fonksiyonunu eşleştirmek, her çözücünün eğitilmiş herhangi bir modeli istediği çizelgede tümleştirmesini sağlar:

<!--en:e33a1273-->
- **Saf gürültüyü ele almak ($\alpha_1 = 0, \bar\sigma_1 = \infty$):** Doğrusal yolda $t = 1$ anında $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ sonsuzdur; ancak $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ güncellemesi yalnızca $(\mathbf{x}_1, \alpha_1 = 0, \sigma_1 = 1)$ noktasında hesaplanan $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ çiftine ihtiyaç duyar.

<!--en:9ba36eb3-->
- **Gürültü modelleri neden $\alpha_1 > 0$ ister?** `'eps'` hedefi $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$ bağıntısını kullandığından $\alpha_1 = 0$ noktasında başlayamaz; VP yolunda ise $\alpha_1 \approx 0.007 > 0$ olur.

<!--en:0f6ba40c-->
- **Doğrusal yol üzerinde eşdeğerlik:** $\alpha_s = 1 - s$ ve $\sigma_s = s$ yerine konduğunda $\mathbf{x}_s = (1 - s)\hat{\mathbf{x}}_0 + s\hat{\boldsymbol\epsilon} = \mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$ elde edilir ve bu ifade $t$ cinsinden açık Euler adımıyla özdeştir.

<!--en:434a9f80-->
- **1 noktalı veride tamlık:** VP yolu üzerinde $t$ cinsinden Euler adımının aksine, $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ tek noktalı veriyi her adım büyüklüğünde sıfır ayrıklaştırma hatasıyla tümleştirir.

<!--en:0cf4e516-->
::: {.slide title="Öğrenilmiş Hız Alanının 1, 10 ve 100 Adımda Örneklenmesi"}

<!--en:4c78025d-->
[Ampirik ODE Yakınsaması]{.kicker}

<!--en:2ca2669f-->
Eğitilmiş doğrusal hız ağımız `ema_v` üzerinde $2{,}000$ Gauss başlangıcından `ode_sample` çalıştırmak, $K$ arttıkça ayrıklaştırma hatasının nasıl yok olduğunu gösterir:

<!--en:31673eb0-->
::: {.slide title="Ayrıklaştırma Hatasının Ağ Hatasından Ayrılması"}

<!--en:a90dec1f-->
[10 Adımlı ve 100 Adımlı Çalıştırmaların Çözümlenmesi]{.kicker}

<!--en:07c50e5b-->
- **10 Euler adımı (eğitilmiş MLP ile tam kâhin):** Her ikisi de mod içi yayılımı daraltır (verideki $0.48\text{--}0.49$ karşısında $0.45$ ve $0.46$); dolayısıyla daralma ağ hatası değil çözücü ayrıklaştırmasıdır. Sapan noktalar verideki $1.1\text{--}1.5\%$ düzeyinden $\approx 3\%$ (ağ) ve $2\text{--}3\%$ (kâhin) düzeyine çıkar.

<!--en:47e7cf2d-->
- **100 Euler adımı:** Verinin mod ağırlıklarını örnekleme hatası içinde, yayılımını ($0.48$) ve sapan nokta oranını ($\approx 1.3\%$) yakalar.

<!--en:9d392751-->
::: {.slide title="DDPM Atasal Örneklemesi: Birinci Mertebe Ayrışımı"}

<!--en:29f6544b-->
[Stokastik Ters Markov Zinciri]{.kicker}

<!--en:bd265ff0-->
- **Birinci mertebe açılımı ($1/\sqrt{1-\beta} \approx 1 + \beta/2$):** DDPM ters adımının sürüklenmesini bölmek eşzamanlı iki güncellemeyi açığa çıkarır.

<!--en:32226540-->
- **Yapısal içgörü:** Her atasal adım, **olasılık akışı ODE'sinin 1 Euler adımı** ($p_t \to p_s$ taşınımı) artı **1 Langevin MCMC adımıdır** (sapan sürüklenme hatalarını sönümler).

<!--en:72ff9031-->
::: {.slide title="Sürekli Zaman: Ters SDE ve Olasılık Akışı ODE'si"}

<!--en:858e602e-->
[Anderson Zaman Tersinirliği Teoremi (1982)]{.kicker}

<!--en:a36fd7ae-->
- **Ters zamanlı SDE (tümüyle stokastik):** DDPM atasal zinciriyle ayrıklaştırılır; taze $g(t)\,d\bar{\mathbf{W}}$ Brown gürültüsü yörüngeleri sürekli karıştırır ve skor hatalarını sönümler.

<!--en:70b7777f-->
- **Olasılık akışı ODE'si (tümüyle deterministik):** $g\,d\bar{\mathbf{W}}$ terimini atar ve skor terimini yarıya indirerek ($g^2 \to \frac{1}{2}g^2$) bire bir aynı $p_t(\mathbf{x})$ marjinallerini paylaşan tersinir bir $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ eşlemesi tanımlar.

<!--en:98e69a0e-->
::: {.slide title="Eşleştirilmiş Kıyaslama: 20 000 Başlangıç ve Tam Kâhin"}

<!--en:f8a88645-->
[Atasal Zincir ve Olasılık Akışı ODE'si]{.kicker}

<!--en:d2bf15aa-->
Paylaşılan $20{,}000$ adet $\mathbf{x}_1$ Gauss başlangıcından, özdeş başlangıç noktaları ve enjekte edilen gürültüyü kullanan tam `oracle` çalıştırmalarıyla eşleştirilmiş olarak $200$ atasal adım (VP üzerinde `ema_eps`) ve $100$ Euler ODE adımı (doğrusal yol üzerinde `ema_v`) çalıştırılır:

<!--en:bf6d6c11-->
::: {.slide title="Karışım Üzerinde ODE ve Atasal Örnekleyicilerin Karşılaştırılması"}

<!--en:5c0bad45-->
[20 000 Örnekli Deneyin Yorumlanması]{.kicker}

<!--en:fbc777c4-->
$N = 20{,}000$ örnekle bir mod ağırlığının binom standart hatası $\sqrt{w(1-w)/N} \approx 0.0035$ olur ve dağılımsal doğruluğun keskin biçimde sınanmasına olanak tanır:

<!--en:61dff380-->
- **Tam kâhinle %1 altı mod uyuşmazlığı:** $20{,}000$ başlangıç noktasının $99.5\%$ ile $99.8\%$ arasındaki kısmında eğitilmiş sinir ağı ve tam analitik sonsal ortalama, yörüngeyi **bire bir aynı moda** gönderir.

<!--en:bfbca854-->
- **Örnekleme gürültüsü içinde mod ağırlıkları:** Hem 200 adımlı atasal zincir hem de 100 adımlı Euler ODE'si kâhinin mod ağırlıklarını $\le 0.004$ ($\approx 1\,\mathrm{SE}$) içinde, mod içi yayılımını $0.01$ içinde ve sapan nokta oranını ($\approx 1.1\%$) yakalar.

<!--en:37500ae2-->
- **Deterministik gönderim ve stokastik düzeltme:** ODE her $\mathbf{x}_1$ başlangıcını deterministik olarak tek bir $\mathbf{x}_0$ noktasına eşler (§{sec_diffusion-samplers} içinde ters çevirme ve gizil aradeğerlemeyi mümkün kılar), atasal zincir ise her adımda Langevin gürültüsü enjekte eder.

<!--en:aef88098-->
::: {.slide title="Sentez: §{num:chap_diffusion} Kapsamındaki Üretici Modeller"}

<!--en:52fa418b-->
[Yol, Hedef ve Örnekleyicinin Birleştirilmesi]{.kicker}

<!--en:0d4afdef-->
Literatürdeki her difüzyon ve akış eşleştirme modeli üç modüler seçimle belirlenir: bir ileri yol, bir regresyon hedefi ve bir ters tümleştirici:

<!--en:ffcd8459-->
| Model ailesi | İleri yol | Eğitim hedefi | Ters örnekleyici | İlgili bölüm |

<!--en:aad6e6bc-->
| **Tek düzeyli DSM** | Sabit bulanıklaştırma $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$ | Skor $-\boldsymbol\epsilon/\sigma$ | Sabit $\sigma$ Langevin MCMC | §{sec_diffusion-denoising} |

<!--en:93922094-->
| **NCSN** (Song ve Ermon, 2019) | Geometrik VE basamakları $\tilde\sigma_i$ | Skor $-\boldsymbol\epsilon/\tilde\sigma_i$ ($\tilde\sigma_i^2$ ağırlıklı) | Tavlanmış Langevin basamakları | §{sec_diffusion-gaussian-paths} |

<!--en:b77bb6a7-->
| **DDPM** (Ho vd., 2020) | Doğrusal-$\beta$ VP ($\alpha_t^2 + \sigma_t^2 = 1$) | Gürültü $\boldsymbol\epsilon$ | Atasal zincir | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-integration} |

<!--en:8c841b56-->
| **Akış eşleştirme / düzeltilmiş akış** | Doğrusal $(1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | Hız $\boldsymbol\epsilon - \mathbf{x}_0$ | Akış ODE'si üzerinde Euler / Heun | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-samplers} |

<!--en:e0f5b193-->
| **$\mathbf{v}$-tahmini** (Salimans ve Ho) | Kosinüs VP ($\cos\frac{\pi t}{2}, \sin\frac{\pi t}{2}$) | Açısal hız $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | ODE veya atasal örnekleyici | §{sec_diffusion-gaussian-paths}, §{sec_diffusion-design-space} |

<!--en:9174e2c5-->
| **EDM** (Karras vd., 2022) | VE koordinatları $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon$ | Önkoşullu temiz nokta $\hat{\mathbf{x}}_0$ | $\bar\sigma^{1/\rho}$ ızgarasında 2. mertebe Heun | §{sec_diffusion-samplers}–§{num:sec_diffusion-design-space} |

<!--en:c2d81b72-->
::: {.slide title="Kavram Kontrolü: Taşınım, Euler Adımları ve SDE Ayrışımı"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:99f18c36-->
Ters zamanlı tümleştirme ve örnekleyici mekaniği anlayışınızı sınayın:

<!--en:763156f3-->
1. **Saf gürültüden tek Euler adımı:** Ortalamaları $(-2.5, -1.5)$, $(2.5, -1.5)$, $(0, 2.5)$ ve ağırlıkları $(0.5, 0.3, 0.2)$ olan üç modlu karışımımızda tek bir $\mathbf{x}_0 = \mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1)$ Euler adımı herhangi bir $\mathbf{x}_1$ başlangıç noktasını nereye gönderir?

<!--en:277552ed-->
2. **Saf gürültü yakınında hata büyümesi:** Doğrusal yol üzerinde $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - t\hat{\boldsymbol\epsilon})/(1 - t)$ bağıntısı geçerlidir. Bir $\hat{\boldsymbol\epsilon}$ gürültü tahmin edicisinin $t = 0.95$ anında $\boldsymbol\delta$ hatası varsa $\mathbf{u}_t = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$ hızında oluşan hata ne kadar büyüktür?

<!--en:e37075dc-->
3. **Ters SDE ve akış ODE'si neden marjinalleri paylaşır?** Ters SDE ile olasılık akışı ODE'sinin geri adımları hangi terim kadar farklılaşır ve bu terim $p_t$ yoğunluğunu neden değiştirmeden bırakır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:a0401291-->
1. $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$ olduğundan her $\mathbf{x}_1$ başlangıç noktası küresel veri ortalaması olan $\mathbb{E}[\mathbf{x}_0] = 0.5(-2.5, -1.5) + 0.3(2.5, -1.5) + 0.2(0, 2.5) = \mathbf{(-0.50, -0.70)}$ noktasına çöker.

<!--en:1cd57152-->
2. $\mathbf{u}_t = (\hat{\boldsymbol\epsilon} - \mathbf{x}_t)/(1 - t)$ olduğundan $\hat{\boldsymbol\epsilon}$ tahminindeki bir $\boldsymbol\delta$ hatası $1/(1 - t) = 1/0.05 = \mathbf{20\times}$ büyütülür ($\mathbf{20\,\boldsymbol\delta}$) ve $t = 1$ ($\alpha_1 = 0$) noktasında ıraksar.

<!--en:e3350239-->
3. Geri adımları birbirinden $\frac{1}{2}g(t)^2\nabla \log p_t(\mathbf{x})\,\Delta t + g(t)\sqrt{\Delta t}\,\mathbf{z}$ kadar ayrılır; bu ifade durağan dağılımı $p_t$ olan $h = g(t)^2\Delta t$ adım büyüklüğünde sonsuz küçük bir **Langevin adımıdır**.

<!--en:4ef7ab1b-->
::: {.slide title="Özet: Ters Zamanlı Tümleştirme Mekaniği"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:90706fd0-->
| Kavram / örnekleyici | Matematiksel denklem | Yapısal güvence | Pratik davranış |

<!--en:1768ccc8-->
| **Süreklilik denklemi** | $\partial_t p_t = -\nabla \cdot (p_t \mathbf{u}_t)$ | Toplam olasılık kütlesini korur | $\mathbf{u}_t = \mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t]$ hızının tam mod ağırlıklarını kurtarmasını sağlar |

<!--en:b5b44c7a-->
| **Olasılık akışı ODE'si** | $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ ($t: 1 \to 0$) | Düzgün deterministik $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ eşlemesi | Yeniden üretilebilir örnekler, gizil kodlar, tam olabilirlikler |

<!--en:c9604a8b-->
| **1 adımlı Euler çökmesi** | $\mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1) = \mathbb{E}[\mathbf{x}_0]$ | $t = 1$ teğeti önsel ortalamaya yönelir | Tüm başlangıçları $\mathbb{E}[\mathbf{x}_0]$ noktasına çökertir; eğri yollar $\ge 10$ adım ister |

<!--en:2733e331-->
| **Yeniden ölçekli VE koordinatları** | $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t, \;\bar\sigma = \sigma_t/\alpha_t$ | Her yolda $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ | Euler adımı $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ ($\eta = 0$ için DDIM) |

<!--en:e223fbf7-->
| **DDPM atasal adımı** | $\frac{\mathbf{x}_t + \beta\nabla \log p_t}{\sqrt{1-\beta}} + \sqrt{\beta}\mathbf{z}$ | $= \text{Flow ODE Euler step} + \text{Langevin step}$ | Anderson ters SDE'sini ayrıklaştırır; sürüklenme hatalarını sönümler |
