<!--en:7ea9f141-->
# Genelleme

<!--en:b5997d01-->
Geçmiş sınav soruları üzerinde çalışarak istatistik final sınavına hazırlanan Ellie ve Irene adlı iki üniversite öğrencisini düşünün. Ellie geçmişteki her soruyu ve tam sayısal yanıtını sözcüğü sözcüğüne ezberler; bu deneme sınavlarında puanlandığında %100 alır. Irene ise altta yatan kavramları ve formülleri anlamaya çalışır; ara sıra yaptığı aritmetik hataları yüzünden deneme sorularında %92 alır, ancak yepyeni sorular içeren gerçek final sınavı geldiğinde Irene %90 alırken Ellie bocalar.

<!--en:9313bc46-->
Makine öğrenmesi modelleri de aynı yol ayrımıyla karşı karşıyadır. Nihai amacımız hiçbir zaman yalnızca elimizdeki sonlu *eğitim kümesi* üzerinde yüksek puan almak değildir; daha geniş anakütleden çekilen görülmemiş örnekler üzerinde doğru tahminler yapmaktır ve bu özelliğe *genelleme* denir. Daha önceki yapay doğrusal regresyonumuzda 1000 örneğe 3 parametre uydurmuştuk; dolayısıyla ezberleme olanaksızdı ve eğitim kaybı doğrulama kaybını yakından izliyordu. Ne var ki bir model sınıfı tekil veri noktalarının etrafından bükülecek kadar zenginleştiğinde eğitim hatasını sıfıra indirmek yeni veriler üzerindeki tahminleri *daha kötü* hale getirebilir. Bu bölümde eğitim hatası ile genelleme hatası arasındaki ayrımı biçimselleştiriyor, polinom eğri uydurma üzerinden *eksik öğrenme* ve *aşırı öğrenmeyi* gösteriyor, *yanlılık-varyans ayrışımını* açımlıyor ve ilkeli model seçimi için *doğrulama kümeleri* ile *$K$ katlı çapraz doğrulamayı* tanıtıyoruz.

<!--en:cd72bf41-->
## Eğitim Hatası ve Genelleme Hatası

<!--en:2c48fcfa-->
Gözetimli öğrenmede hem eğitim örneklerimizin hem de dağıtımda karşılaşacağımız gelecekteki test örneklerinin altta yatan aynı $P(\mathbf{x}, y)$ olasılık dağılımından bağımsız olarak çekildiğini varsayarız; buna *bağımsız ve özdeş dağılımlı* (i.i.d.) varsayımı denir.

<!--en:1c5db665-->
$P$ dağılımından bağımsız ve özdeş dağılımlı olarak çekilmiş $n$ örnekten oluşan sonlu bir $\mathcal{D} = \{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$ eğitim veri kümesi verildiğinde, bir $f$ tahmincisinin $l$ kaybı altındaki *eğitim hatası* (veya *görgül riski*), $\mathcal{D}$ üzerindeki örneklem ortalamasıdır:

<!--en:4bb91793-->
Buna karşılık *genelleme hatası* (veya *gerçek risk* / *anakütle riski*), $P$ dağılımından çekilen taze bir $(\mathbf{x}, y)$ örneği üzerindeki beklenen kayıptır:

<!--en:c430f55b-->
Gerçek riski $R[f]$ en aza indiren bir $f$ fonksiyonu bulmak isteriz ama $P$ dağılımına hiçbir zaman doğrudan erişimimiz yoktur: yalnızca sonlu $\mathcal{D}$ örneklemini gözlemleriz, bu nedenle eğitim algoritmamız bunun yerine $R_{\textrm{emp}}[f]$ büyüklüğünü en aza indirir (*görgül risk en küçüklemesi*).

<!--en:fc0cd05c-->
$R_{\textrm{emp}}[\hat{f}]$ neden $R[\hat{f}]$ değerini bu denli ağır biçimde olduğundan düşük tahmin edebilir? $\mathcal{D}$ kümesine bakmadan önce *sabit* bir $f$ fonksiyonu seçseydik büyük sayılar yasası uyarınca $R_{\textrm{emp}}[f]$, $1/\sqrt{n}$ mertebesinde dalgalanmalarla $R[f]$ değerinin yansız bir tahmini olurdu. Ancak eğitilmiş $\hat{f}$ modelimiz $\mathcal{D}$ kümesinden bağımsız olarak sabitlenmiş *değildir*: $\mathcal{D}$ üzerindeki hatayı en aza indirmek amacıyla koca bir $\mathcal{F}$ model sınıfından özel olarak seçilmiştir. $\mathcal{F}$ sınıfı $\mathcal{D}$ içindeki rastlantısal gürültü tuhaflıklarına tutunacak kadar esnek olduğunda eğitim hatası $R_{\textrm{emp}}[\hat{f}]$, gerçek riske $R[\hat{f}]$ kıyasla aşağı yönlü iyimser bir yanlılık kazanır (:exref:`ex_generalization-optimism` alıştırması). $R[\hat{f}]$ büyüklüğünü dürüstçe ölçmek için $\hat{f}$ modelini, parametrelerinin uydurulmasında hiçbir rol oynamamış bağımsız bir ayrılmış *test kümesi* (veya *doğrulama kümesi*) $\mathcal{D}'$ üzerinde değerlendirmeliyiz.

<!--en:4a3f835e-->
## Eksik Öğrenme ve Aşırı Öğrenme

<!--en:a1bcfabb-->
Eğitim hatasını doğrulama hatasıyla karşılaştırmak birbirine zıt iki başarısızlık kipini tanılar:

<!--en:cd9d45aa-->
- **Eksik öğrenme (yüksek yanlılık):** Model verideki gerçek altta yatan eğilimi yakalayamayacak kadar katıdır; bu yüzden *hem* eğitim hatası *hem de* doğrulama hatası yüksek ve birbirine yakın kalır.

<!--en:634b0b44-->
- **Aşırı öğrenme (yüksek varyans):** Model veri kümesi büyüklüğüne kıyasla o kadar esnektir ki sinyalin yanı sıra eğitim örneklerindeki rastgele gürültüye de uyum sağlar; eğitim hatası çok küçülürken doğrulama hatası çok daha yükseğe tırmanır ve geniş bir *genelleme farkı* $R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$ açar.

<!--en:086d9497-->
### Polinom Eğri Uydurma

<!--en:b34799c2-->
Doğrusal regresyondan hiç ayrılmadan eksik öğrenmenin, dengeli uyumun ve yıkıcı aşırı öğrenmenin nasıl ortaya çıktığını izleyebiliriz. Skaler bir $x$ girdisinin $[-1, 1]$ aralığından birörnek çekildiğini ve gerçek etiketin pürüzsüz bir eğri artı Gauss gürültüsüyle üretildiğini varsayalım:

<!--en:91d838d4-->
burada $\sigma = 0.1$ alınmıştır. $(\hat{y} - y)^2$ karesel hatası için indirgenemez anakütle gürültü tabanının $\sigma^2 = 0.01$ olduğuna dikkat edin: öngörülemez $\epsilon$ gürültüsü yüzünden gerçek $f^*(x)$ fonksiyonu bile $0.01$ düzeyinde beklenen karesel hataya uğrar.

<!--en:c2c23688-->
Doğrusal regresyon kullanarak eğrisel bir fonksiyon uydurmak için skaler $x$ girdisini tekterimli *polinom özniteliklerden* oluşan bir $(1, x, x^2, \ldots, x^k)^\top \in \mathbb{R}^{k+1}$ vektörüne eşleriz. $k$. dereceden bir polinom

<!--en:c5d98834-->
$x$ cinsinden doğrusal değildir ama **$\mathbf{w} = (w_0, \ldots, w_k)^\top$ ağırlıkları cinsinden doğrusaldır**. Böylece elemanları $X_{ij} = (x^{(i)})^j$ olan $\mathbf{X} \in \mathbb{R}^{n \times (k+1)}$ Vandermonde tasarım matrisini kurup `lstsq` çağırarak (tıpkı :numref:`subsec_linear-regression-analytic-solution` içinde yaptığımız gibi) $n$ eğitim noktasına herhangi bir $k$. dereceden polinom uydurabiliriz. $n = 20$ eğitim noktası ve (test hatasını doğru tahmin etmeye yetecek kadar) $1{,}000$ test noktası üretelim ve ardından üç dereceyi karşılaştıralım: $k = 1$ (bir doğru), $k = 3$ (üçüncü dereceden bir kübik eğri) ve $k = 19$ ($20$ nokta için $20$ parametreli 19. dereceden bir polinom):

<!--en:9b3ff767-->
Aşağıda `features(x, d)` fonksiyonu $[1, x, \ldots, x^d]$ tasarım matrisini kurar, `fit_degree` tam en küçük kareler ağırlıklarını bulur ve `mse` (gürültü tabanının tam $\sigma^2 = 0.01$ değerine oturması için $\frac{1}{2}$ çarpanını dışarıda bırakarak) yalın ortalama karesel hatayı hesaplar:

<!--en:9695510b-->
$1$, $3$ ve $19$. dereceden uyumları $20$ gürültülü eğitim noktasına ve gerçek kübik eğriye karşı çizdirelim:

<!--en:1d9b90b0-->
Bu üç panel gözetimli öğrenmenin iki klasik başarısızlık kipinin tüm öyküsünü anlatır:

<!--en:d83a0a22-->
- **Derece $k = 1$ (eksik öğrenme):** Düz bir doğru S biçimli kübik eğriyi izleyecek biçimde bükülemez; hem eğitim hem de test noktalarını kaçırır.

<!--en:9091c11c-->
- **Derece $k = 3$ (iyi eşleşmiş):** Kübik bir polinom tam olarak $f^*$ fonksiyonunun esnekliğine sahiptir; uyumu gerçek eğriden neredeyse ayırt edilemez.

<!--en:7c44acf5-->
- **Derece $k = 19$ (aşırı öğrenme):** $k + 1 = 20$ parametre ve birbirinden farklı $n = 20$ eğitim noktasıyla polinom her bir eğitim noktasından tam geçecek kadar serbestlik derecesine sahiptir (:exref:`ex_generalization-exact-polynomial` alıştırması). Ancak veri noktaları arasında eğri çılgınca salınır ve test hatasını büyüklük mertebeleri boyunca fırlatır.

<!--en:7dafdefa-->
Polinom aşırı öğrendiğinde öğrenilmiş $w_j$ ağırlıklarının kendisine ne olur? Üç derecenin her biri için eğitim hatasını, test hatasını ve en büyük ağırlık mutlak değerini $\max_j |\hat{w}_j|$ yazdıralım:

<!--en:b0f77b78-->
Kesin sayılar her rastgele çekilişte biraz değişse de karşıtlık çarpıcıdır. Derece $1$ her iki ayrımda da büyük hatalara uğrar ($\sigma^2 = 0.01$ gürültü tabanının kabaca $200\times$ katı olan $2$ civarında bir test MSE değeri). Derece $3$ hem eğitim hem de test hatalarını doğrudan $\sigma^2 = 0.01$ tabanına indirir ve en büyük ağırlığı gerçek başkatsayı olan $5.6$ yakınında durur. Derece $19$ ise eğitim hatasını gürültü tabanının çok altına, özünde sıfıra indirirken test hatası pek çok büyüklük mertebesi patlar. Mekanizmayı görmek için ağırlıklarına bakın: derece $19$, $20$ eğitim girdisinde hassas biçimde birbirini götürüp diğer her yerde patlayan devasa pozitif ve negatif katsayılara dayanır.

<!--en:50796478-->
$1$ ile $19$ arasındaki tüm dereceleri taramak logaritmik ölçekte geçişin tamamını ortaya serer:

<!--en:331518a3-->
$k$ arttıkça eğitim hatası monoton biçimde azalır (çünkü $x^{k+1}$ eklemek en küçük karelere açık fonksiyon altuzayını yalnızca genişletir) ve $k = 19$ noktasında $\sigma^2$ tabanının çok altına dalar. Test hatası ise buna karşılık klasik bir **U biçimli eğri** çizer: eksik öğrenme ortadan kalktıkça $k = 3$ (veya komşu bir derece) noktasındaki en küçük değerine dik biçimde düşer, ardından eklenen $x$ kuvvetleri 20 eğitim noktamızdaki rastgele gürültüye uyum sağladıkça büyüklük mertebeleri boyunca tırmanır. $[-1, 1]$ aralığında $x^{17}$ ile $x^{19}$ neredeyse özdeş göründüğünden, yüksek dereceli uyum 20 gürültülü noktadan iplik gibi geçmek için birinin devasa pozitif katlarını diğerinin devasa negatif katlarıyla sadeleştirir; bu kararsızlığı :numref:`sec_weight_decay` içinde doğrudan ağırlık sönümüyle iyileştiriyoruz.

<!--en:78261cde-->
### Yanlılık ve Varyans

<!--en:ab554fd4-->
Model karmaşıklığı neden U biçimli bir genelleme eğrisi üretir? Rastgele bir $\mathcal{D}$ veri kümesi üzerinde eğitilmiş $\hat{f}_{\mathcal{D}}$ modelinin, $y = f^*(x) + \epsilon$ ($\mathbb{E}[\epsilon] = 0$, $\mathrm{Var}(\epsilon) = \sigma^2$ ve $\epsilon$ değişkeni $\mathcal{D}$ kümesinden bağımsız) olan bir $x$ test noktasındaki beklenen karesel hatasını ayrıştıralım. $n$ büyüklüğündeki olası tüm eğitim kümeleri üzerindeki ortalama tahminciyi $\bar{f}(x) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)]$ ile yazalım. $\mathbb{E}_{\mathcal{D}, \epsilon}[(\hat{f}_{\mathcal{D}}(x) - y)^2]$ içinde $f^*(x)$ ve $\bar{f}(x)$ terimlerini ekleyip çıkarmak ve çapraz terimlerin sıfırlandığına dikkat etmek ünlü *yanlılık-varyans ayrışımını* verir:

<!--en:35f2b920-->
Her modelin beklenen test hatası negatif olmayan üç parçanın toplamıdır:

<!--en:79ddc690-->
1. **Karesel yanlılık $(\bar{f}(x) - f^*(x))^2$:** *Ortalama* uydurulmuş modelin (sonsuz sayıda eğitim veri kümesi üzerinden ortalaması alınsa bile) gerçek $f^*(x)$ fonksiyonundan ne kadar uzakta durduğudur. Katı modeller (kübik bir eğri üzerindeki $k = 1$ doğrusu gibi) yüksek yanlılığa sahiptir.

<!--en:2280d8c0-->
2. **Varyans $\mathbb{E}_{\mathcal{D}}[(\hat{f}_{\mathcal{D}}(x) - \bar{f}(x))^2]$:** Uydurulmuş modelin rastgele bir $\mathcal{D}$ eğitim örnekleminden bir sonrakine ne kadar duyarlı dalgalandığıdır. Aşırı esnek modeller ($k = 12$) her yeni 20 noktalık çekilişte çılgınca savrularak büyük varyanstan muzdarip olur.

<!--en:0310920f-->
3. **İndirgenemez gürültü $\sigma^2$:** $y$ etiketinin bizzat $f^*(x)$ etrafındaki varyansıdır; hiçbir tahminci bunun altına inemez.

<!--en:37273f6a-->
Polinom deneyimizde üç terimi de doğrudan ölçebiliriz. $20$ eğitim girdisini sabit tutup yalnızca etiket gürültülerini yeniden çekelim. En küçük kareler ağırlıkları $\mathbf{y}$ vektörüne doğrusal bağlı olduğundan ve gürültünün ortalaması sıfır olduğundan, ortalama uyum $\bar{f}$ doğrudan gürültüsüz $f^*(x^{(i)})$ etiketlerine yapılan uyumdur ve karesel yanlılığı tam olarak verir; eğitim gürültüsünün $200$ bağımsız çekilişi boyunca yeniden uydurma yapmak ise her test noktasındaki varyansı tahmin eder:

<!--en:763db1e2-->
Eğrilerin test hatasının U biçimini ne kadar berrak açıkladığına bakın: karesel yanlılık $1$ ve $2$. derecelerde büyüktür, ardından kübik eğriyi içerecek kadar zengin ilk aile olan $3$. derecede sıfıra çöker. Varyans ise eklenen her dereceyle tırmanır; $\sigma^2(k+1)/n$ civarından (örnek başına parametre sayısıyla ölçeklenmiş gürültü varyansı; bkz. :exref:`ex_generalization-optimism` alıştırması) başlayıp sonunda gürültü tabanının büyüklük mertebeleri üzerine çıkar. Eksik öğrenme *yanlılığın* baskın olduğu hatadır; aşırı öğrenme ise *varyansın* baskın olduğu hatadır. :numref:`fig_capacity_vs_error` ile gösterilen idealleştirilmiş ödünleşim klasik istatistik ve makine öğrenmesi boyunca yinelenir: eğitim hatası karmaşıklıkla düzenli biçimde düşerken test hatası orta bir denge noktasında en küçük değerine ulaşır ($\sigma^2$ altına hiçbir zaman inmez).

<!--en:4dd70eaf-->
![Model karmaşıklığına karşı eğitim ve test hatası. En iyi karmaşıklığın solunda model eksik öğrenir ve her iki hata da yüksektir; sağında ise aşırı öğrenir, eğitim hatası gürültü düzeyinin altına düşer ve genelleme farkı açılır.](../img/mdl-gen-capacity-error.svg)

<!--en:c3e400e7-->
### Model Karmaşıklığı

<!--en:affdfaae-->
:numref:`fig_capacity_vs_error` içinde şematik olarak özetlendiği üzere model karmaşıklığını (kapasitesini) artırmak yanlılığı azaltırken varyansı artırır. En iyi genelleme başarımı, karesel yanlılık ile varyans toplamının en küçük değerine ulaştığı denge noktasında yer alır. Klasik parametrik modellerde karmaşıklık parametre sayısı $p$ ve ağırlıkların büyüklüğü $\|\mathbf{w}\|$ ile yönetilir; derin öğrenmede ise (:numref:`sec_generalization_deep`) düzenlileştirmenin, mimari tasarımın ve veri kümesi ölçeğinin bu eğriyi nasıl yeniden biçimlendirdiğini göreceğiz.

<!--en:26c55598-->
### Veri Kümesi Büyüklüğü

<!--en:496a1fa8-->
Model karmaşıklığını kısıtlamanın yanı sıra varyansı ezmenin en doğrudan yolu *daha fazla eğitim verisi* toplamaktır. Sabit bir $k$ polinom derecesi için $n = 20$ yerine $n = 1{,}000$ noktaya uyum sağlamak rastgele gürültünün ortalamasını alarak yüksek dereceli katsayıları bile temiz biçimde sabitleştirir (tahmin varyansı $(k + 1)\sigma^2 / n$ hızıyla sönümlenir). Taze bir eğitim kümesini $n = 20$ örnekten $n = 1{,}000$ örneğe büyütürken $1$, $3$ ve $19$. derecelerin nasıl tepki verdiğini izleyelim:

<!--en:1c35303b-->
Karşıtlığa bakın. Veri kümesini büyütmek aşırı öğrenen 19. dereceden polinomu çarpıcı biçimde kurtarır: test hatası $n = 100$ olduğunda büyüklük mertebeleri boyunca düşer ve $n = 1{,}000$ olduğunda gerçek kübik eğriyle eşleşir. Bu sırada eksik öğrenen doğru yerinden neredeyse hiç kıpırdamaz (test hatası $2$ civarında takılı kalır): daha fazla veri toplamak *varyansı* küçültür ama *yanlılığı* hiçbir zaman iyileştiremez. Bir model tek başına hiçbir zaman "fazla karmaşık" değildir; yalnızca *onu kısıtlayacak mevcut sinyal ve veriye kıyasla* fazla karmaşıktır. Bu ölçekleme ilkesi, devasa sayısal veri kümeleri yaygınlaştığında derin öğrenmenin yükselişe geçmesinin başlıca nedenlerinden biridir; bununla birlikte derin ağlar :numref:`sec_generalization_deep` içinde klasik eğriye önemli yeni boyutlar katacaktır.

<!--en:74c55b18-->
## Model Seçimi

<!--en:c9b2f4f2-->
### Doğrulama Kümeleri

<!--en:1cc150eb-->
Yapay deneyimizde $f^*(x)$ fonksiyonunu biliyorduk ve istediğimiz kadar, yani 1000 test noktası ürettik. Gerçek bir problemde polinom derecesi $k$, öğrenme oranı $\eta$ ya da ağırlık sönümü şiddeti $\lambda$ gibi hiperparametreleri nasıl seçmeliyiz?

<!--en:07709ba8-->
Hiperparametreleri hiçbir zaman eğitim hatasını en aza indirerek seçemeyiz; çünkü eğitim hatası her zaman en karmaşık ve ezberlemeye en yatkın modeli ($k = 19$) kayırır. Hiperparametreleri nihai *test kümesine* tekrar tekrar danışarak da ayarlamamalıyız; aksi halde test kümesi gürültüsü tasarım tercihlerimize sızar (:numref:`chap_classification_generalization`). Bunun yerine elimizdeki veriyi ayrık üç ayrıma böleriz:

<!--en:f7043caa-->
1. **Eğitim kümesi:** Her aday hiperparametre ayarı için $(\mathbf{w}, b)$ model parametrelerini uydurmakta kullanılır.

<!--en:5236b1b2-->
2. **Doğrulama kümesi:** Aday hiperparametre ayarlarını karşılaştırmak ve kazananı seçmek (*model seçimi*) için kullanılır.

<!--en:e184c8d0-->
3. **Test kümesi:** Kilit altında tutulur ve seçilen modelin genelleme hatasına ilişkin yansız bir tahmin raporlamak üzere en sonda *yalnızca bir kez* değerlendirilir.

<!--en:aeef62b2-->
### Çapraz Doğrulama

<!--en:37bff4b9-->
Veri kümesi küçük olduğunda (örneğin $n = 20$ ya da $n = 100$ klinik kayıt), sabit bir %20 doğrulama kümesi ayırmak hem eğitim yapmak hem de güvenilir biçimde doğrulamak için çok az örnek bırakır. *$K$ katlı çapraz doğrulama* (:numref:`fig_kfold_cv`) her örneğe çifte görev yükler. Veri kümesini rastgele olarak eşit büyüklükte ayrık $K$ altkümeye (kata) $\mathcal{D}_1, \ldots, \mathcal{D}_K$ böleriz (genellikle $K = 5$ veya $K = 10$). $i \in \{1, \ldots, K\}$ turunda modeli $\mathcal{D} \setminus \mathcal{D}_i$ biçimindeki $K - 1$ kat üzerinde sıfırdan eğitir ve doğrulama kaybını ayrılan $\mathcal{D}_i$ katı üzerinde değerlendiririz. Ayrılan $K$ kaybın ortalamasını almak $K$ katlı çapraz doğrulama puanını verir; kazanan hiperparametre seçildikten sonra modeli tüm $n$ örnek üzerinde yeniden eğitiriz. (*Biri dışarıda çapraz doğrulama* adı verilen $K = n$ uç durumunda her kat tek bir veri noktasıdır; doğrusal en küçük kareler için dikkate değer bir cebirsel özdeşlik, modeli $n$ kez yeniden eğitmeden *tek* bir uydurmadan tüm $n$ biri dışarıda artığını hesaplar; bkz. :exref:`ex_generalization-leave-one-out-shortcut` alıştırması.)

<!--en:c6002132-->
![$K$ katlı çapraz doğrulamada ($K = 5$ gösterilmiştir) veri kümesi $K$ kata bölünür; her tur turuncuyla gösterilen bir katı doğrulama için ayırır ve kalan $K - 1$ kat üzerinde eğitim yapar.](../img/mdl-mlp-kfold.svg)

<!--en:61f923f5-->
Gerçek veri kümeleri çoğu zaman sıralı geldiğinden ve yalnızca dört noktalık katlarda tek bir bölme gürültülü olduğundan katlar *rastgele* bir permütasyondan gelmelidir. Bu nedenle aşağıdaki `kfold_splits` fonksiyonu $K = 5$ kata ayrılan on bağımsız rastgele bölümleme çeker (*tekrarlı* çapraz doğrulama) ve `cv_error` bir polinom uyumunun doğrulama hatasının tüm bu katlar üzerinden ortalamasını alır:

<!--en:81726eba-->
Adil bir karşılaştırma için her dereceyi aynı katlar üzerinde değerlendirerek yalnızca $20$ eğitim örneğiyle polinom derecesini seçelim ve bu seçimin (çapraz doğrulamanın hiç görmediği) gerçek test kümesi en iyisiyle ne kadar yakından eşleştiğini kontrol edelim:

<!--en:74e4b441-->
5 katlı çapraz doğrulama eğrisini 19 derecenin tamamı boyunca test hatası eğrisinin hemen yanına çizdirelim:

<!--en:77649078-->
Test kümesine tek bir kez bile bakmadan, tekrarlı 5 katlı çapraz doğrulama test hatası çanağının tabanını güvenilir biçimde bulur ve genellikle derece $3$'ü ya da ara sıra test hatası neredeyse ayırt edilemez komşu bir dereceyi seçer. En küçük değerin yakınında iki eğri küçük bir çarpan payı içinde birbirini izler; çapraz doğrulama $1{,}000$ yerine $20$ nokta üzerinden ortalama aldığı için doğal olarak biraz daha gürültülüdür. Yüksek derecelerde her iki eğri de büyüklük mertebeleri boyunca yukarı fırlar. Çapraz doğrulamanın test hatasından bile daha erken yükselmesi için bir neden vardır: her kat $20$ yerine yalnızca $16$ nokta üzerinde eğitilir, dolayısıyla derece $15$ bile $16$ eğitim noktasının tamamından tam geçer ve $[-1, 1]$ sınırlarına yakın herhangi bir doğrulama noktası yüksek dereceli polinomların patladığı uydurulmuş aralığın dışına düşer. Bununla birlikte tek bir $20$ noktalık çekilişte iki eğriden herhangi biri önce yükselebilir.

<!--en:6198c14f-->
$K$ değerini nasıl seçmeliyiz? Her kat veri kümesinin yalnızca $(K - 1) / K$ kesri üzerinde eğitildiğinden, uydurulan modeli tüm $n$ örnek üzerinde eğitilmiş bir modelden biraz daha kötüdür ve bu durum $K$ katlı çapraz doğrulamaya hafif kötümser bir yanlılık verir (:exref:`ex_generalization-fold-cross-validation` alıştırması bunu tam olarak hesaplar). $K = n$ seçmek (*biri dışarıda* çapraz doğrulama) bu yanlılığı neredeyse ortadan kaldırır. Ne var ki genel bir öğrenici için aday başına $n$ ayrı uydurma gerektirir. Tek bir örneği çıkarmanın tüm modeli değiştirebildiği karar ağacı gibi kararsız bir öğrenicide ise neredeyse özdeş $n$ eğitim kümesi tahmini daha kaba bir bölmeden daha gürültülü hale getirebilir. Her uydurma pahalı olduğunda genellikle $K = 5$ veya $K = 10$ varsayılanının kullanılmasının nedeni budur :cite:`Kohavi.1995`. En küçük kareler ne pahalıdır ne de kararsızdır: tek bir uydurma tüm $n$ biri dışarıda artığını verir ve uyum veriyle pürüzsüz biçimde değişir.

<!--en:8ae8eea5-->
Kübik modelimiz için yanlılığı ve gürültüyü ölçelim. 20 noktalık 500 taze eğitim kümesinin her birinde kübik modeli tüm 20 noktaya uyduruyor ve test hatasını yalnızca bu 20 noktayı kullanan üç tahminle birlikte kaydediyoruz: biri dışarıda ($K = 20$, kat başına bir nokta), tek bir rastgele bölmede 5 katlı ve on bölme üzerinden tekrarlanan 5 katlı doğrulama:

<!--en:cab2d4c8-->
Ortalamada biri dışarıda tahmini test hatasının yaklaşık onda biri pay içinde yakınına düşer. Her iki 5 katlı tahmin de 19 yerine 16 nokta üzerinde eğitim yapmanın kötümser yanlılığını yansıtarak biri dışarıda tahmininin üzerinde yer alır. Üç çapraz doğrulama tahmini arasında 500 çekiliş genelinde en küçük standart sapmaya da biri dışarıda tahmini sahiptir; yani daha gürültülü bir tahmin olduğu yönündeki yaygın kanı burada geçerli değildir. 5 katlı bölmeyi on kez tekrarlamak yayılımını daraltır ama biri dışarıda düzeyine indiremez: yayılımın büyük kısmı 20 noktanın nasıl bölündüğünden değil, hangi 20 noktanın çekildiği şansından kaynaklanır. Öyleyse en küçük kareler için biri dışarıda doğrulama üçü arasında hem ucuz hem de en doğru olanıdır; tek bir uydurmanın dakikalar veya saatler sürdüğü sonraki bölümlerdeki ağlarda ise kaba bir bölme pratik tercih olmayı sürdürür.

<!--en:0e4d0f3f-->
Ayrık bir polinom derecesi seçmek burada işe yaradı çünkü özniteliklerimiz $1, x, x^2, \ldots, x^k$ gibi doğal bir sıradüzen içinde geliyordu. Peki bir veri kümesi yüzlerce sırasız öznitelikle geldiğinde ve sütunları tek tek düşürmenin bariz bir yolu olmadığında ne yapmalıyız? :numref:`sec_weight_decay` içinde ayrık öznitelik seçiminin yerine ağırlık normu üzerinde sürekli bir ceza koyuyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:3be107a9-->
Gözetimli öğrenme görülmemiş verilerde düşük anakütle riski $R[f] = \mathbb{E}[l(f(\mathbf{x}), y)]$ hedeflerken sonlu bir eğitim örneklemi üzerinde görgül riski $R_{\textrm{emp}}[f]$ en aza indirir. Optimizasyon $\hat{f}$ modelini özel olarak eğitim kümesine uyacak biçimde seçtiğinden, model sınıfı etiket gürültüsünü soğuracak kadar esnek olduğunda $R_{\textrm{emp}}[\hat{f}]$ aşağı yönlü iyimser yanlıdır. Beklenen karesel test hatası karesel yanlılık, tahmin varyansı ve indirgenemez $\sigma^2$ gürültüsüne ayrışır: katı modeller yüksek yanlılıkla eksik öğrenir, küçük örneklemlerdeki aşırı esnek modeller yüksek varyansla aşırı öğrenir ve daha fazla eğitim verisi toplamak yanlılığı azaltmaksızın varyansı $1/n$ hızıyla küçültür. Eğitim hatası her zaman ezberlemeyi kayırdığından ve tekrarlı sorgular nihai test kümesini kirlettiğinden, hiperparametreler ayrılmış bir doğrulama ayrımı üzerinde veya $K$ katlı çapraz doğrulamayla seçilmelidir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:f38db785-->
1. **IID varsayımı çöktüğünde.** Bağımlı gözlemlerin bir veri kümesini IID olarak ele almayı sakıncalı kıldığı üç örnek verin. Her biri için rastgele bir eğitim/doğrulama ayrımının genelleme hatasını olduğundan yüksek mi yoksa düşük mü tahmin ettiğini belirtin ve bu sorunu önleyen bir ayrım betimleyin.

<!--en:84574531-->
1. **Tam polinom regresyonu.** $n$ eğitim girdisi $x^{(1)}, \ldots, x^{(n)}$ birbirinden farklı olduğunda $n-1$ dereceli bir polinomun $n$ etikete tam olarak uyduğunu gösterin ve farklılık koşulunun nerede kullanıldığını açıklayın. İki girdi çakıştığında ama etiketleri farklı olduğunda en küçük kareler ne döndürür?
   :exlabel:`ex_generalization-exact-polynomial`

<!--en:81da4550-->
1. [code] **Derece 19 için daha iyi bir taban.** $[-1, 1]$ üzerinde yüksek kuvvetler $x^{17}$ ve $x^{19}$ her yerde 0.05 değerinden daha az farklılaşır; dolayısıyla `features(x, 19)` sütunları neredeyse paraleldir. Chebyshev polinomları $T_0, \ldots, T_{19}$ aynı fonksiyon uzayını gerer ama aralık boyunca $-1$ ile $1$ arasında kalır.
    1. Önce tahmin edin: Chebyshev tabanında 20 eğitim noktasına 19. dereceden polinom uydurursak eğitim hatası, test hatası ve en büyük ağırlık arasından hangileri ne kadar değişir?
    1. Tahmininizi birkaç çalıştırma boyunca kontrol edin: hem eğitim hem de test girdileri için `features(x, 19)` yerine `np.polynomial.chebyshev.chebvander(x, 19)` koyun ve iki tasarım matrisinin koşul sayılarını (`np.linalg.cond`), eğitim ve test hatalarını ve en büyük ağırlıkları karşılaştırın.
    1. Tam aritmetikte iki uyumun neden aynı polinom olduğunu, float64 aritmetiğinde ise sayılarınızdan hangilerinin neden farklılaştığını açıklayın. Daha iyi taban 20 nokta üzerinde derece 19'u kurtarır mı? Yanıtınız bir karmaşıklık ölçüsü olarak ağırlıkların büyüklüğü hakkında ne söyler?
   :exlabel:`ex_generalization-chebyshev-basis`

<!--en:dd082c3f-->
1. **Eğitim hatasının iyimserliği.** ● Tam sütun kerteli sabit bir $n \times p$ tasarım matrisi $\mathbf{X}$ ve gürültü terimleri sıfır ortalamalı, $\sigma^2$ varyanslı ve birbirinden bağımsız olan $\mathbf{y} = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}$ etiketleriyle en küçük kareler yöntemini ele alın. Uydurulan tahminler $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$ olmak üzere $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$ biçimindedir.
    1. Beklenen eğitim hatasının $\mathbb{E}[\|\mathbf{y} - \hat{\mathbf{y}}\|^2]/n = \sigma^2 (n - p)/n$ olduğunu gösterin. İpucu: $\mathbf{y} - \hat{\mathbf{y}} = (\mathbf{I} - \mathbf{H})\boldsymbol{\epsilon}$ ve $\mathbf{I} - \mathbf{H}$ matrisinin izi $n - p$ değerine eşittir.
    1. Aynı girdilerde taze $\mathbf{y}' = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}'$ etiketleri çekin. $\hat{\mathbf{y}}$ tahmininin bunlar üzerindeki beklenen hatasının $\sigma^2 (n + p)/n$ olduğunu, dolayısıyla eğitim hatasının bunu $2\sigma^2 p/n$ kadar eksik tahmin ettiğini gösterin. $\sigma^2 p/n$ büyüklüğünün $n$ girdi üzerinden ortalaması alınmış tahmin varyansı olduğunu gösterin.
    1. Her iki ifadeyi :numref:`subsec_polynomial-curve-fitting` içindeki kübik uyum için ($n = 20$, $p = 4$, $\sigma = 0.1$) değerlendirin ve deneyin birkaç çalıştırması boyunca 3. derecenin eğitim ve test hatalarıyla karşılaştırın. Farkları açıklayın: tek bir çalıştırmanın eğitim hatası kendi beklentisi etrafında ne kadar yayılır ve eğitim girdilerinde geçerli olan ikinci şıktaki formül neden test girdilerine bire bir uygulanamaz?
   :exlabel:`ex_generalization-optimism`

<!--en:ba8184ec-->
1. **$K$ katlı çapraz doğrulama.**
    1. $m$ örnek üzerinde eğitilmiş bir modelin $c > 0$ ile $R(m) = R_\infty + c/m$ beklenen genelleme hatasına sahip olduğunu varsayın. Her katın modeli $(K-1)n/K$ örnek üzerinde eğitilir. $K$ katlı tahminin tüm $n$ örnek üzerinde eğitilmiş modelin hatası olan $R(n)$ değerine göre yanlılığını hesaplayın. Yanlılığı $R(n) - R_\infty$ farkının bir kesri olarak ifade edin ve bu kesri $K = 2$, $5$, $10$ ve $n$ için hesaplayın.
    1. Çapraz doğrulamayla bir hiperparametre seçildikten sonra son model tüm $n$ örnek üzerinde yeniden eğitilir. En iyi değeri eğitim kümesi büyüklüğüne bağlı olan bir hiperparametrenin bu adımı neden güçleştirdiğini açıklayın ve bir örnek verin.
   :exlabel:`ex_generalization-fold-cross-validation`

<!--en:47c9e25c-->
1. **Biri dışarıda kısayolu.** ● Biri dışarıda çapraz doğrulama genel bir öğrenici için $n$ model uydurması gerektirir. Satırları $\mathbf{x}^{(i)\top}$ olan $\mathbf{X}$ tasarım matrisiyle en küçük kareler yöntemini ele alın. $\mathbf{A} = \mathbf{X}^\top\mathbf{X}$ olsun ve $\mathbf{X}$ matrisinden herhangi bir tek satır çıkarıldığında tersinir kaldığını varsayın. Tüm $n$ örnek üzerindeki uyumun $\mathbf{x}^{(i)}$ noktasındaki tahmini $\hat{y}^{(i)}$, $i$. örneği dışarıda bırakan uyumun $\mathbf{x}^{(i)}$ noktasındaki tahmini $\hat{y}^{(-i)}$ ve $h_i = \mathbf{x}^{(i)\top}\mathbf{A}^{-1}\mathbf{x}^{(i)}$ olsun. Sherman-Morrison özdeşliğini (:numref:`sec_mdl-linear-maps`)

   $$(\mathbf{A} - \mathbf{u}\mathbf{u}^\top)^{-1} = \mathbf{A}^{-1} + \frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{u}^\top\mathbf{A}^{-1}}{1 - \mathbf{u}^\top\mathbf{A}^{-1}\mathbf{u}}$$

   $\mathbf{u} = \mathbf{x}^{(i)}$ seçimiyle kullanarak şu bağıntıyı gösterin:

   $$y^{(i)} - \hat{y}^{(-i)} = \frac{y^{(i)} - \hat{y}^{(i)}}{1 - h_i}.$$

   Buna göre en küçük kareler için biri dışarıda çapraz doğrulamanın tek bir uydurmaya kıyasla maliyetinin ne olduğunu belirtin.
   :exlabel:`ex_generalization-leave-one-out-shortcut`

<!--en:28d26529-->
[Tartışmalar](https://d2l.discourse.group/t/96)

<!--en:23a46fe2-->
[Tartışmalar](https://d2l.discourse.group/t/97)

<!--en:95269eaa-->
[Tartışmalar](https://d2l.discourse.group/t/234)

<!--en:05accb8d-->
[Tartışmalar](https://d2l.discourse.group/t/17978)

<!--en:f767027c-->
Genelleme, yanlılık–varyans ve model seçimi<br>
**görgül ve anakütle riski · eksik öğrenme ve aşırı öğrenme · yanlılık–varyans ayrışımı · çapraz doğrulama**

<!--en:a80eaca0-->
::: {.slide title="Örnekleri Ezberleme ve Anakütle Örüntülerini Öğrenme"}

<!--en:a3151f50-->
[Gözetimli Öğrenmenin Temel Problemi]{.kicker}

<!--en:c5ee794c-->
Kübik bir eğriden gelen 20 gürültülü noktaya 20 polinom ağırlığı uydurmak eğitim kaybını sıfıra indirirken yeni girdilerde yıkıcı biçimde başarısız olur:

<!--en:56b52286-->
- **Derece 1 (solda, eksik öğrenme):** Bükülemeyecek kadar katıdır; hem noktaları hem de gerçek eğriyi kaçırır.

<!--en:6e1b0671-->
- **Derece 3 (ortada, dengeli):** Kübik aileyle eşleşir ve kesikli çizgili gerçek eğriyi izler.

<!--en:e4f6d8c4-->
- **Derece 19 (sağda, aşırı öğrenme):** $20$ parametre tüm $20$ gürültülü noktadan geçer ve aralarında çılgınca salınır.

<!--en:08a2e3c6-->
::: {.slide title="Görgül Risk (Eğitim Hatası) ve Anakütle Riski"}

<!--en:0db3be39-->
[İstatistiksel Temeller]{.kicker}

<!--en:ecd5e67a-->
- **Görgül risk ($R_{\textrm{emp}}[f]$):** $\mathcal{D}$ içindeki $n$ eğitim örneği üzerindeki ortalama kayıptır; eğitim sırasında en aza indirilir.

<!--en:0a0d1324-->
- **Anakütle riski ($R[f]$):** $P(\mathbf{x}, y)$ dağılımından çekilen görülmemiş örnekler üzerindeki beklenen kayıptır; dağıtım doğruluğunu belirler.

<!--en:0bef1c71-->
- **Genelleme farkı ($R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$):** $\hat{f}$ modelinin yeni verilerde $\mathcal{D}$ kümesine göre ne kadar daha kötü başarım gösterdiğini ölçer.

<!--en:2873800f-->
::: {.slide title="Eğitim Hatası Neden Aşağı Yönlü İyimser Yanlıdır?"}

<!--en:8b8cb0a6-->
[Görgül Risk En Küçüklemesinin İyimserliği]{.kicker}

<!--en:06a07257-->
- **Optimizasyonun seçim yanlılığı:** $\hat{f}$ kaybı *$\mathcal{D}$ üzerinde* en aza indirecek biçimde seçildiğinden, uydurulan her parametre eğitim gürültüsünün $\sigma^2/n$ kadarını soğurur.

<!--en:b05015f8-->
- **$p = n = 20$ noktasında tam aradeğerleme:** Saf gürültüye uyum sağlarken bile beklenen eğitim MSE değeri sıfırlanır ($\sigma^2(1 - 20/20) = 0$).

<!--en:55125c69-->
::: {.slide title="Polinom Regresyonu: Tekterimliler Üzerinde Doğrusal Uyum"}

<!--en:fc98be7a-->
[Denetimli Kapasite Kıyaslaması]{.kicker}

<!--en:96923815-->
- **$\mathbf{w}$ ağırlıkları cinsinden doğrusal:** $x \in [-1, 1]$ girdisini $[1, x, x^2, \ldots, x^d]$ vektörüne eşlemek, $f^*(x) = 5 + 1.2x - 3.4x^2 + 5.6x^3$ ($\sigma = 0.1$) eğrisinden gelen $n = 20$ nokta üzerinde $d$. dereceden polinom uydurmayı $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ doğrusal en küçük kareler problemine dönüştürür.

<!--en:af1359d9-->
::: {.slide title="Derece 1, 3 ve 19: Hatalar ve Ağırlık Patlaması"}

<!--en:d089375c-->
[Nicel Tanılama]{.kicker}

<!--en:8606e48a-->
- **Derece 19'da ağırlıklar neden patlar?** $[-1, 1]$ üzerinde yüksek kuvvetler $x^{17}$ ve $x^{19}$ neredeyse eşdoğrusal olduğundan, en küçük kareler 20 noktadan geçmek için işaret değiştiren devasa katsayıları ($|\hat{w}_j| > 10^6$) birbirine sadeleştirir.

<!--en:557b6dcf-->
::: {.slide title="Derece 1'den 19'a U Biçimli Test Hatası Eğrisi"}

<!--en:9cdfe102-->
[Eğitim ve Genelleme Yörüngesi]{.kicker}

<!--en:4ea7dcf9-->
Polinom derecesi $d$'yi $1$ ile $19$ arasında taramak, eğitim hatasının monoton düşüşü ile test hatasının U biçimli yörüngesini karşı karşıya getirir:

<!--en:3fa20c0f-->
- **Monoton eğitim hatası:** $d+1$ derecesi ($w_{d+1} = 0$ konularak) $d$ derecesini kesin olarak kapsadığından, tekterimli eklemek en küçük kareler eğitim hatasını *hiçbir zaman* artıramaz.

<!--en:d07b767c-->
- **Test hatası denge noktası ($d = 3$):** Test MSE değeri $d = 1$ noktasından $d = 3$ noktasına iki büyüklük mertebesi düşer, ardından fazladan parametreler gürültüye uyum sağladıkça durmaksızın tırmanır.

<!--en:c839f5b2-->
- **Tanı kuralı:** Yüksek eğitim hatası **eksik öğrenmeye**, geniş bir genelleme farkıyla eşleşen düşük eğitim hatası ise **aşırı öğrenmeye** işaret eder.

<!--en:4a8bec10-->
::: {.slide title="Beklenen Test Hatasının Yanlılık–Varyans Ayrışımı"}

<!--en:e0f68c0c-->
[Kuramsal Ayrışım]{.kicker}

<!--en:d4eefabf-->
- **Karesel yanlılık:** Sonsuz veriyle bile model ailesinin sistematik yaklaşıklama hatasıdır ($d = 1, 2$ gibi katı modellerde baskındır).

<!--en:1ba9fa50-->
- **Varyans ve $\sigma^2$ gürültüsü:** İndirgenemez $\sigma^2$ tabanının üzerinde $\hat{f}_{\mathcal{D}}$ modelinin rastgele eğitim örneklemi gürültüsüne duyarlılığıdır ($d \gg 3$ esnek modellerde baskındır).

<!--en:0a3b1f63-->
::: {.slide title="Polinom Dereceleri Boyunca Görgül Yanlılık² ve Varyans"}

<!--en:e27703c7-->
[Ayrışımı Ölçme]{.kicker}

<!--en:6990fe85-->
Sabit girdilerde 20 noktalık eğitim gürültüsünü $200$ kez yeniden çekerek her derecede gürültüsüz ortalama uyumdan $\textrm{bias}^2$ ve 200 uyum arasındaki yayılımdan $\textrm{variance}$ değerini hesaplıyoruz:

<!--en:33ffb342-->
- **Karesel yanlılık $d = 3$ noktasında çöker:** Doğruların ve parabollerin bir kübiği yakalayamadığı $d = 1, 2$ derecelerinde çok büyüktür; ardından her $d \geq 3$ ailesi $f^*(x)$ fonksiyonunu içerdiğinden tüm $d \geq 3$ için sıfıra düşer.

<!--en:d9dd2c86-->
- **Varyans monoton tırmanır:** Düşük derecelerde $\approx \sigma^2 (d + 1) / n$ hızıyla ölçeklenir, ardından $d = 19$ yakınında Vandermonde matrisi neredeyse tekil hale geldikçe patlar.

<!--en:e9f91d15-->
- **En iyi ödünleşim:** $\textrm{bias}^2 + \textrm{variance} + \sigma^2$ toplamı en küçük değerine $d = 3$ noktasında ulaşır.

<!--en:6d170059-->
::: {.slide title="Model Karmaşıklığı ve Klasik Kapasite Eğrisi"}

<!--en:7c95bcd5-->
[Yanlılık–Varyans Ödünleşimi]{.kicker}

<!--en:c22b41aa-->
Klasik parametrik model aileleri genelinde kapasiteyi artırmak hatayı yanlılıktan varyansa kaydırır:

<!--en:4c00590a-->
- **En iyinin solu, eksik öğrenme:** Model kapasitesi fazla düşüktür; yüksek yanlılık hem eğitim riskini hem de anakütle riskini yüksek tutar.

<!--en:7f907292-->
- **En iyinin sağı, aşırı öğrenme:** Kapasite $n$ örnekteki bilgiyi aşar; eğitim hatası $\sigma^2$ gürültü tabanının altına inerken varyans test riskini yukarı sürer.

<!--en:624a6044-->
- **Sürekli kapasite olarak ağırlık normu:** Derece 19'da bile küçük $\|\mathbf{w}\|_2$ katsayılı fonksiyonlar çılgınca salınamaz; bu da bir sonraki bölümdeki ağırlık sönümünü motive eder.

<!--en:4096a239-->
::: {.slide title="Veri Kümesi Ölçeği: Daha Fazla Veri Varyansı İyileştirir, Yanlılığı Asla"}

<!--en:9c5b6a25-->
[Örneklem Karmaşıklığı]{.kicker}

<!--en:12a23c24-->
- **Varyans $O(p / n)$ hızıyla azalır:** $n$ değerini $20$ noktasından $1{,}000$ noktasına büyütmek 19. derece test MSE değerini doğrudan $\sigma^2 = 0.01$ tabanına indirirken, eksik öğrenen 1. derece doğrusu $2$ yakınında takılı kalır.

<!--en:eb53ea68-->
::: {.slide title="İlkeli Model Seçimi: Üçlü Veri Ayrımı"}

<!--en:87009fb6-->
[Test Kümesi Sızıntısını Önleme]{.kicker}

<!--en:debdfbc8-->
- **Hiçbir zaman eğitim hatasına göre seçmeyin:** Eğitim hatası her zaman en karmaşık ve ezberlemeye en yatkın modeli ($d = 19$) kayırır.

<!--en:12ce1a69-->
- **Hiçbir zaman test kümesi üzerinde ayar yapmayın:** Test kümesini tekrar tekrar sorgulamak hiperparametreleri test kümesi gürültüsüne uydurur.

<!--en:0b6b670c-->
- **Üçlü bölümleme:** $(\mathbf{w}, b)$ parametrelerini **eğitim ayrımı** üzerinde uydurun, $(d, \eta, \lambda)$ hiperparametrelerini **doğrulama ayrımı** üzerinde seçin ve kazananı **test ayrımı** üzerinde **yalnızca bir kez** değerlendirin.

<!--en:ff85cd75-->
::: {.slide title="Veri Kıt Olduğunda K Katlı Çapraz Doğrulama"}

<!--en:2d8e0a6f-->
[Örneklem Verimli Doğrulama]{.kicker}

<!--en:ac7601b1-->
Toplam veri kıt olduğunda ($n = 20$), ayrı bir doğrulama ayrımı kesip çıkarmak değerli eğitim örneklerini boşa harcar. **$K$ katlı çapraz doğrulama** $n$ örneği $K$ eşit kata böler:

<!--en:30ab67d3-->
- **Ayrılan katı döndürün:** $k \in \{1, \ldots, K\}$ turunda modeli $K - 1$ kat ($\frac{K-1}{K}n$ örnek) üzerinde sıfırdan eğitin ve ayrılan $k$ katında doğrulayın; $K$ doğrulama puanının ortalamasını alın.

<!--en:2512e619-->
- **Kazananı yeniden uydurun:** En iyi $d^*$ hiperparametresi seçildikten sonra son modeli tüm $n$ örnek üzerinde yeniden eğitin.

<!--en:c6067596-->
- **$K$ seçimi ($5$ veya $10$ ile $K = n$ karşılaştırması):** Küçük $K$ her katta daha az örnekle eğitim yapar ve hafif kötümser yanlılık taşır; biri dışarıda doğrulama ($K = n$) neredeyse yansızdır ama genel bir öğrenici için $n$ uydurma gerektirir (en küçük kareler için tek uydurma yeterlidir).

<!--en:f204b35d-->
::: {.slide title="5 Katlı Çapraz Doğrulamayla Derece Seçimi"}

<!--en:9cdd0844-->
[Kodda Çapraz Doğrulama]{.kicker}

<!--en:9844a1b9-->
Yalnızca $n = 20$ eğitim örneğini kullanarak ($K = 5$, yani her kat $16$ noktada eğitilir ve $4$ noktada doğrulanır), 5 katlı çapraz doğrulama test kümesini hiç görmeden test hatası eğrisinin dibini bulur:

<!--en:8eebeba5-->
- **Doğru model seçimi:** Çapraz doğrulama tutarlı biçimde derece $3$'ü ya da test MSE değeri en iyinin çok küçük bir kesri içinde kalan komşu bir dereceyi seçer.

<!--en:044aed6b-->
- **Çapraz doğrulama yüksek derecelerde neden daha erken yükselebilir?** Her kat $20$ yerine $16$ noktada eğitildiğinden derece $15$ bile katı tam ara değerler ve ayrılan sınır noktalarında patlar.

<!--en:9c510e18-->
::: {.slide title="Kavram Kontrolü: Risk Farkları, Örneklem Büyüklüğü ve Maliyet"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:68409f50-->
Genelleme ve model seçimi ilkelerini şu üç probleme uygulayın:

<!--en:4cf64398-->
1. **Bir farkın istatistiksel anlamlılığı:** Bir model eğitim kaybında $0.020$, örnek başına kaybın standart sapması $\sigma_l = 0.04$ olan $n' = 400$ ayrılmış örnek üzerinde ise doğrulama kaybında $0.030$ elde ediyor. Bu $0.010$ fark doğrulama kümesinin rastgele bir dalgalanması olabilir mi?

<!--en:4ae045cc-->
2. **Ne zaman daha fazla veri toplanmalı?** Model A'nın eğitim hatası $1.9$ ve doğrulama hatası $2.0$; Model B'nin eğitim hatası $10^{-14}$ ve doğrulama hatası $10^4$ düzeyindedir. Hangi model için $10\times$ daha fazla eğitim örneği toplamak doğrulama başarımını iyileştirir?

<!--en:a221614a-->
3. **Biri dışarıda kısayolu:** $n = 20$ nokta üzerinde $19$ polinom derecesi boyunca yalın biri dışarıda çapraz doğrulama $19 \times 20 = 380$ uydurma gerektirir. $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$ olmak üzere $y^{(i)} - \hat{y}^{(-i)} = (y^{(i)} - \hat{y}^{(i)}) / (1 - H_{ii})$ özdeşliğiyle kaç uydurma yeterlidir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:c66f09e5-->
1. Standart hata $\sigma_l / \sqrt{n'} = 0.04 / 20 = 0.002$ olduğundan $0.010$ büyüklüğündeki fark $5$ standart hataya karşılık gelir: bu gerçek bir farktır.

<!--en:a866d94e-->
2. **Model B** (aşırı öğrenme, yüksek varyans; daha fazla veri varyansı ezer). Model A eksik öğrenir ve yüksek yanlılığa sahiptir: daha fazla veri onu $2.0$ yakınında bırakır, dolayısıyla daha zengin bir model sınıfına ihtiyaç duyar.

<!--en:cef60fdd-->
3. Yalnızca **$19$ uydurma** (derece başına bir): tek bir uydurmanın artıkları ile $H_{ii}$ köşegeni $O(n)$ aritmetik işlemle tam biri dışarıda artıklarını verir.

<!--en:ba43a2dd-->
::: {.slide title="Özet ve Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:e2056880-->
| Kavram / olgu | Matematiksel ifade | Ölçekleme / davranış | Uygulamalı eylem / çözüm |

<!--en:5bb08370-->
| **Görgül ve gerçek risk** | $R_{\textrm{emp}}[f] = \frac{1}{n}\sum_i l_i$ ve $R[f] = \mathbb{E}[l]$ | $\mathbb{E}[R_{\textrm{emp}}] = \sigma^2(1 - p/n) < \mathbb{E}[R]$ | Modelleri hiçbir zaman eğitim hatasına göre değerlendirmeyin veya seçmeyin |

<!--en:918aa186-->
| **Eksik öğrenme, yüksek yanlılık** | $\textrm{bias}^2(x) = (\bar{f}(x) - f^*(x))^2 \gg \sigma^2$ | Hem eğitim hem doğrulama hatası yüksektir ($d=1$) | Model kapasitesini artırın / öznitelik ekleyin; daha fazla veri işe yaramaz |

<!--en:ccb0de51-->
| **Aşırı öğrenme, yüksek varyans** | $\operatorname{Var}(\hat{f}_{\mathcal{D}}(x)) \approx \sigma^2 p / n \gg \sigma^2$ | Eğitim hatası $\to 0$, doğrulama hatası patlar ($d=19$) | Eğitim verisi ekleyin ($n \uparrow$), $p$ sayısını azaltın veya ağırlık sönümü uygulayın (§{sec_weight_decay}) |

<!--en:d7bdba68-->
| **Yanlılık–varyans özdeşliği** | $\mathbb{E}[(y - \hat{f}(x))^2] = \textrm{bias}^2 + \operatorname{Var} + \sigma^2$ | U biçimli test riski ara bir $d^*$ değerinde en aza iner | Yaklaşıklama kapasitesini örneklem büyüklüğü $n$ ile dengeleyin |

<!--en:4ad79e5a-->
| **Doğrulama ve $K$ katlı ÇD** | Ayrılan $K$ adet $\mathcal{D}_k$ katı üzerindeki ortalama kayıp | Kat başına $\frac{K-1}{K}n$ noktada eğitim ($K=5$ veya $10$) | Tüm hiperparametreleri doğrulama/ÇD üzerinde ayarlayın; test kümesine yalnızca bir kez dokunun |
