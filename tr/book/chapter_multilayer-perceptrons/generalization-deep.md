<!--en:641953e1-->
# Derin Öğrenmede Genelleme

<!--en:d6e3203f-->
:numref:`sec_generalization_basics` içinde $20$ parametreli 19. dereceden bir polinom $20$ gürültülü veri noktasını enterpole etti ve test verisinde patladı. Bu klasik sezgiye göre :numref:`sec_mlp-implementation` içindeki Fashion-MNIST MLP modelimizin, $60{,}000$ eğitim görüntüsü için $203{,}530$ parametreyle (görüntü başına $3.4$ parametre), özellikle de her bir eğitim görüntüsünü enterpole edene dek eğitildiğinde şiddetli biçimde aşırı öğrenme yapması gerekirdi. Oysa daha önce görülmemiş görüntülerde $\sim 87\%$ doğruluğa ulaştı. Üstelik aşağıda göreceğimiz üzere aynı mimariye yalnızca $1{,}000$ eğitim görüntüsü verildiğinde ve $100\%$ eğitim doğruluğuna sürüldüğünde bile daha önce görülmemiş görüntülerin yaklaşık $80\%$ kadarını doğru sınıflandırır.

<!--en:9eb3bf99-->
Aşırı parametreli ağların neden genelleme yaptığını anlamak modern makine öğrenmesinin en temel açık problemlerinden biridir. Bu bölümde yapbozun dört ana parçasını ortaya çıkarmak için kontrollü deneyleri çözülebilir modeller üzerindeki kesin sonuçlarla birleştiriyoruz:

<!--en:252d352b-->
1. **Rastgele etiket ezberlemesi:** Standart MLP'ler tamamen rastgele etiketlerde kolayca $100\%$ eğitim doğruluğuna ulaşır :cite:`zhang2021understanding` ve bu durum klasik dağılımdan bağımsız kapasite sınırlarının (VC boyutu gibi) gerçek etiketlerdeki genellemeyi açıklayamayacağını ispatlar.

<!--en:2960a683-->
2. **Çift iniş:** Model genişliğini $h = n$ enterpolasyon eşiğinin ötesine taramak, $h = n$ noktasında (öznitelik matrisinin neredeyse tekil olduğu yerde) test hatasında bir sıçrama ve ardından fazladan parametreler sayesinde daha küçük normlu enterpolatörler mümkün oldukça *ikinci bir iniş* ortaya çıkarır :cite:`Belkin.Hsu.Ma.ea.2019`.

<!--en:749683d0-->
3. **Gradyan inişinin örtük yanlılığı:** Sonsuz sayıdaki sıfır kayıplı çözüm arasından gradyan inişi, karesel kayıp altında minimum normlu enterpolatörü ve lojistik kayıp altında maksimum marjlı ayırıcıyı kendiliğinden seçer :cite:`Soudry.Hoffer.Nacson.ea.2018`.

<!--en:847ab152-->
4. **Önce temiz veri öğrenme ve erken durdurma:** Gürültülü veri kümelerinde gradyan inişi bozulmuş etiketleri ezberlemeden çok önce temiz ve yapılandırılmış örüntülere uyum sağlar :cite:`Arpit.Jastrzebski.Ballas.ea.2017`; bu da *erken durdurmayı* güçlü bir düzenlileştirici haline getirir.

<!--en:0083e8bb-->
## Ezberleme ve Kapasite

<!--en:3ed959a8-->
### Rastgele Etiketler

<!--en:ff98899d-->
:citet:`zhang2021understanding` çalışmasını izleyerek ham ezberleme kapasitesini sınamak için $2{,}000$ Fashion-MNIST eğitim görüntüsü ($1{,}000$ eğitim, $1{,}000$ doğrulama) ile $2{,}000$ test görüntüsü çekiyor, He ilklemesiyle ilklenmiş 256 birimli bir `MLP` ile birlikte `ArrayData` ve `Tracker` yardımcılarını tanımlıyor ve modeli bir kez gerçek etiketler (`fraction=0`), bir kez de tamamen rastgele etiketler (`fraction=1`) üzerinde 200 dönem eğitiyoruz:

<!--en:6639dbaf-->
İki hafif yardımcı önümüzdeki deneyleri sadeleştirir: `ArrayData` NumPy dizilerini karıştırılmış mini yığınlara sarar, `Tracker` ise adlandırılmış veri kümelerinden oluşan keyfi bir sözlük üzerinde dönem dönem doğruluğu kaydetmek için `Trainer` sınıfından türetilir.

<!--en:bee31f7e-->
Modelimiz, eğitimin 1. dönemden itibaren hemen ivmelenmesi için `std=0.01` yerine He ilklemesiyle (:numref:`subsec_he_init`) yükseltilmiş olan :numref:`sec_mlp-implementation` içindeki aynı 256 birimli ReLU MLP'dir (sıfır ek girdili ve önceden düzleştirilmiş girdili).

<!--en:48189174-->
Şimdi her eğitim etiketini `fraction` olasılıkla $\{0, \ldots, 9\}$ içinden düzgün dağılımlı rastgele bir sınıfla değiştirmek için `corrupt(y, fraction, rng)` fonksiyonunu tanımlıyor, `fraction = 0` (gerçek etiketler) ve `fraction = 1` (salt rastgele etiketler) değerlerinde `MLP(num_hiddens=256, lr=0.1)` modelini $200$ dönem boyunca eğitiyor ve hem eğitim hem de test doğruluğu yörüngelerini çiziyoruz:

<!--en:03e58df0-->
İki çalıştırmanın neyi ispatladığına bakalım:

<!--en:18ad0d53-->
- **Gerçek etiketlerde** eğitim doğruluğu 60–90 dönem içinde $100\%$ değerine ulaşırken test doğruluğu (yalnızca $1{,}000$ eğitim görüntüsünde bile) $80\%$ üzerinde düzlüğe yerleşir.

<!--en:fd3c32cc-->
- **Tamamen rastgele etiketlerde** birebir aynı mimari ve optimize edici yine $100\%$ eğitim doğruluğuna ulaşırken (biraz daha uzun sürerek, $\sim 120$–$150$ dönem), test doğruluğu $10\%$ rastgele şans düzeyinde kalır.

<!--en:43366802-->
### Kapasite Sınırlarının Limitleri ve Tümevarımsal Yanlılık

<!--en:a90b446d-->
MLP modelimiz gerçek anakütle hatasının $\epsilon(f) = 0.90$ olduğu rastgele etiketlerde sıfır eğitim hatasına ($\epsilon_{\mathcal{S}}(f) = 0$) ulaştığı için, yalnızca $\mathcal{F}$ hipotez sınıfına bağlı olan $\epsilon(f) \leq \epsilon_{\mathcal{S}}(f) + B(\mathcal{F}, n, \delta)$ biçimindeki dağılımdan bağımsız *herhangi* bir sınır $B(\mathcal{F}, n, \delta) \geq 0.90$ koşulunu sağlamak zorundadır; bu da onu gerçek etiketlerde de içi boş kılar (:exref:`ex_generalization-deep-complexity` numaralı alıştırma).

<!--en:f8ea95b9-->
*Bedava öğle yemeği yok teoremi* :cite:`Wolpert.1996` uyarınca hiçbir öğrenici tüm dağılımlar üzerinde genelleme yapamaz; genelleme, öğrenicinin *tümevarımsal yanlılığının* (sonsuz sayıdaki seçenek arasından hangi enterpolasyon fonksiyonunu tercih ettiğinin) gerçek verinin yapısıyla eşleşip eşleşmediğine bağlıdır; tıpkı bir 1-en yakın komşu sınıflandırıcısının eğitim verisinin $100\%$ kadarını enterpole ettiği halde yakın girdiler aynı etiketleri paylaştığı sürece iyi genelleme yapması gibi :cite:`Cover.Hart.1967`.

<!--en:60598fcf-->
## Çift İniş

<!--en:2b6cd1b4-->
### Enterpolasyon Eşiği ve Koşullanma

<!--en:c79c8e74-->
Model genişliği $h$'yi örneklem büyüklüğü $n$'nin hemen ötesine artırdığımızda ne olur? Çözülebilir bir *rastgele öznitelikler* modelini :cite:`Rahimi.Recht.2007` sınayalım: ortalanmış $n = 1{,}000$ eğitim görüntümüz üzerinde $10{,}000$ rastgele ReLU özniteliği `H` ve `H_test` matrislerini önceden hesaplamak için He ilklemesiyle ilklenmiş $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 10000}$ birinci katmanını donduruyor, etiketleri one-hot `Y` matrisi olarak kodluyor ve `error(H, W2, y)` fonksiyonunu tanımlıyoruz:

<!--en:63bf0de5-->
Şimdi en küçük tekil değer `s_min[h]` ile Frobenius normu `norm[h]` değerlerini kaydederken, ilk `h` öznitelik sütunu `H[:, :h]` üzerinde minimum normlu en küçük kareler (`np.linalg.lstsq`) ile $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$ çıktı ağırlıklarını uydurarak gizli genişlik `h` değerini $50$'den $10{,}000$ değerine kadar 15 değer boyunca tarıyoruz:

<!--en:d3163073-->
Bu, ünlü *çift iniş* eğrisidir :cite:`Belkin.Hsu.Ma.ea.2019`:

<!--en:693834c8-->
1. **Klasik U eğrisi ($h < n$):** Test hatası $h = 50$ değerindeki $\sim 30\%$ düzeyinden $h = 200$ civarında $\sim 23\%$ düzeyine düşer, ardından tam $h = n = 1{,}000$ *enterpolasyon eşiğinde* $\sim 90\%$ düzeyine fırlar.

<!--en:702d0898-->
2. **İkinci iniş ($h > n$):** $h$ değeri $n = 1{,}000$ eşiğinin ötesine geçip $10{,}000$ düzeyine büyüdükçe her model eğitim kümesini enterpole eder; buna rağmen test hatası yeniden $\sim 20\%$ düzeyine inerek en iyi eksik parametreli modeli geride bırakır.

<!--en:806231fe-->
Test hatası neden $h = n$ noktasında bu kadar sert sıçrar ve $h \gg n$ için iyileşir? $\mathbf{H}_{:, :h}$ matrisinin en küçük tekil değeri $s_{\min}$ ile $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ Frobenius normunu inceleyelim:

<!--en:f2d17f43-->
$h = n = 1{,}000$ noktasında $\mathbf{H}$, en küçük tekil değeri $s_{\min}$ çok küçük olan $1000 \times 1000$ boyutlu bir kare matristir; bu nedenle biricik tam ters $\mathbf{H}^{-1}\mathbf{Y}$ etiket gürültüsünü $s_{\min}$ değerine böler ve $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ normunu yüzlere veya daha yukarısına patlatır. $h \gg n$ için fazladan sütunlar $(h - n)$ boyutlu bir tam enterpolatörler alt uzayı açar; böylece *minimum normlu* çözüm kötü koşullu yönlerden kaçınarak $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ normunu $\sim 2$ düzeyine kadar küçültebilir. Nitekim $h = 1{,}000$ sabit tutulduğunda eğitim kümesini $n = 500$ değerinden $n = 1{,}000$ değerine iki katına çıkarmak düzenlileştirilmemiş uyumu doğrudan $h = n$ uçurumunun üzerine oturtur ve test hatasını $\sim 30\%$ düzeyinden $85\text{--}90\%$ düzeyine *yükseltir*:

<!--en:4cab65f5-->
## Gradyan İnişinin Örtük Yanlılığı

<!--en:407a21a4-->
Yukarıdaki ikinci iniş, `lstsq` çözücüsünün sonsuz sayıdaki sıfır kayıplı çözüm arasından *minimum normlu* enterpolatörü seçmesine dayanıyordu. Dikkat çekici bir biçimde gradyan inişi birebir aynı tercihi kendi içinde barındırır: açık hiçbir ceza terimi olmadan bile işleyen bir *örtük yanlılık* (veya *örtük düzenlileştirme*).

<!--en:e6918419-->
### Karesel Kayıp Altında Minimum Normlu Enterpolasyon

<!--en:f0ff2f79-->
Aşırı parametreli bir doğrusal $\mathbf{H}\mathbf{w} = \mathbf{y}$ sistemi ($h > n$, tam satır kerteli) için biricik minimum normlu enterpolatör $\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$ biçimindedir.

<!--en:6f79f12a-->
**Önerme.** $\mathbf{w}_0 = \mathbf{0}$ noktasında ilklenen $L(\mathbf{w}) = \frac{1}{2}\|\mathbf{H}\mathbf{w} - \mathbf{y}\|_2^2$ üzerindeki gradyan inişi (yakınsayan bir adım büyüklüğüyle) minimum normlu $\mathbf{w}^\star$ enterpolatörüne yakınsar.

<!--en:62e29c84-->
**İspat.** Her $\nabla L(\mathbf{w}) = \mathbf{H}^\top(\mathbf{H}\mathbf{w} - \mathbf{y})$ gradyanı $\mathbf{H}$ matrisinin satır uzayında yatar. $\mathbf{w}_0 = \mathbf{0}$ noktasından başlandığında her $\mathbf{w}_t$ yinelemesi ve dolayısıyla $\mathbf{w}_{\infty} = \mathbf{H}^\top\mathbf{a}$ limiti $\mathbf{H}$ matrisinin satır uzayında kalır (:numref:`fig_mdl-mlp-min-norm`). $\mathbf{H}\mathbf{w}_{\infty} = \mathbf{H}\mathbf{H}^\top\mathbf{a} = \mathbf{y}$ olduğundan $\mathbf{a} = (\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$ ve $\mathbf{w}_{\infty} = \mathbf{w}^\star$ elde edilir. Başka herhangi bir $\mathbf{w}^\star + \mathbf{v}$ enterpolatörü için $\mathbf{H}\mathbf{v} = \mathbf{0}$ olur (yani $\mathbf{v} \perp \mathbf{w}^\star$) ve normu kesin olarak daha büyüktür: $\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$. $\blacksquare$

<!--en:3127daa2-->
![Eksik belirlenmiş doğrusal bir $\mathbf{h}^\top\mathbf{w} = y$ denklemi üzerinde gradyan inişi çözüm hiperdüzlemine kesinlikle dik hareket eder; dolayısıyla $\mathbf{0}$ noktasından başlamak (mavi çizgi) minimum normlu $\mathbf{w}^\star$ çözümüne inerken $\mathbf{w}_0 \neq \mathbf{0}$ noktasından başlamak (turuncu çizgi) $\mathbf{w}_0$ vektörünün sıfır uzayı bileşenini korur.](../img/mdl-mlp-min-norm.svg)

<!--en:b74f1d51-->
$\mathbf{w}_0 = \mathbf{0}$ başlangıcını rastgele bir ilklemeyle karşılaştırarak bu önermeyi $100$ bilinmeyenli $20$ denklem üzerinde sayısal olarak doğrulayalım:

<!--en:f71ad080-->
### Lojistik Kayıp Altında Maksimum Marjlı Sınıflandırma

<!--en:13a028a2-->
Doğrusal ayrılabilir ikili sınıflandırma verisinde ($y_i \in \{-1, +1\}$) lojistik (çapraz entropi) $\sum_i \log(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i))$ kaybı altında $t \to \infty$ iken $\|\mathbf{w}_t\|_2 \to \infty$ olur ve :citet:`Soudry.Hoffer.Nacson.ea.2018`, en küçük marjlı destek vektörleri $\log(1 + e^{-m})$ fonksiyonunun üstel azalan kuyruğuna baskın çıktığı için $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ *yönünün* ($1/\log t$ hızında) katı marjlı SVM *maksimum marjlı ayırıcısına* (:numref:`fig_mdl-mlp-max-margin`) yakınsadığını ispatladı (katman yeniden ölçeklemesinin çok katmanlı ReLU ağlarında parametre normlu marjları nasıl karmaşıklaştırdığı için bkz. :exref:`ex_generalization-deep-implicit-bias` numaralı alıştırma).

<!--en:15bbbbb2-->
![Doğrusal ayrılabilir lojistik regresyon üzerinde gradyan inişi, eğitim doğruluğu $100\%$ değerine ulaştıktan çok sonra bile devam eden logaritmik bir hızla (sağ) $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ yönünü maksimum marjlı hiperdüzleme doğru döndürür (sol).](../img/mdl-mlp-max-margin.svg)

<!--en:99fdd486-->
## Erken Durdurma

<!--en:fcf4a76f-->
Bir MLP kapasitesi bozulmuş etiketleri ezberlemeye yettiğinde bile gradyan inişi *önce temiz ve yapılandırılmış örüntüleri* öğrenir, *etiket gürültüsünü ise çok daha sonra* ezberler :cite:`Arpit.Jastrzebski.Ballas.ea.2017`. $1{,}000$ görüntülük eğitim kümemizdeki etiketlerin $20\%$ kadarını bozalım ve 200 dönem boyunca doğruluğu temiz eğitim örneklerinde, yanlış etiketlenmiş eğitim örneklerinde (bozulmuş etiketlerine göre puanlanarak) ve $1{,}000$ temiz doğrulama görüntüsünde ayrı ayrı izleyelim:

<!--en:e81d015c-->
Dönem 20'ye gelindiğinde MLP bozulmuş etiketlerin $20\%$ altındaki bir kısmını ezberlerken temiz eğitim görüntülerinin $80\%$ üzerindeki bir kısmını doğru bilir ve doğrulama doğruluğu, geç dönemlerdeki gürültü ezberlemesi onu aşağı çekmeden önce bu erken pencerede zirveye ulaşır. Doğrulama başarımı belirli bir *sabır* penceresi (:exref:`ex_generalization-deep-patience` numaralı alıştırma) boyunca iyileşmediğinde eğitimi durdurup en iyi doğrulama kontrol noktasını geri yükleyen *erken durdurma*, hesaplama tasarrufu sağlarken birkaç yüzdelik puanlık test doğruluğunu geri kazanır (ve doğrusal en küçük karelerde $\ell_2$ ağırlık sönümüne benzer biçimde davranır; bkz. :exref:`ex_generalization-deep-early-stopping-ridge` numaralı alıştırma):

<!--en:bb6d2653-->
Erken durdurmanın ünlü bir istisnası, küçük algoritmik görevlerde (modüler toplama gibi) ağırlık sönümüyle eğitilen ağların eğitim tablosunu hızla ezberlediği, buna karşılık doğrulama doğruluğunun $100\times$ daha uzun süre şans düzeyine yakın kalıp ardından aniden $100\%$ değerine sıçradığı *sonradan kavrama* (grokking) olgusudur :cite:`Power.Burda.Edwards.ea.2022` (:numref:`fig_grokking`, :exref:`ex_generalization-deep-grokking` numaralı alıştırma).

<!--en:e316326b-->
![Sonradan kavrama (:citet:`Power.Burda.Edwards.ea.2022`): modüler aritmetikte eğitim doğruluğu $\sim 10^3$ adım içinde doygunluğa ulaşırken doğrulama doğruluğu genellemeye ancak $\sim 10^5$ adımdan sonra sıçrar.](../img/mdl-mlp-grokking.svg)

<!--en:30ac03ff-->
## Özet

<!--en:65b03958-->
Aşırı parametreli sinir ağları yapılandırılmış verilerde iyi genelleme yaparken tamamen rastgele etiketleri de ezberleyebilir; bu durum dağılımdan bağımsız kapasite sınırlarını içi boş kılar ve açıklama yükünü tümevarımsal yanlılığa yükler. Rastgele öznitelikli en küçük karelerde test hatası, çok küçük en küçük tekil değer $s_{\min}(\mathbf{H})$ ifadesinin $\|\mathbf{W}^{(2)}\|$ normunu şişirdiği $h = n$ enterpolasyon eşiğinde sıçrar ve minimum normlu enterpolasyon ağırlıkları yedekli özniteliklere yaydıkça $h \gg n$ için ikinci kez düşer. Dikkat çekici biçimde sıfırdan başlayan gradyan inişi karesel kayıp altında bu minimum normlu enterpolatörü kendiliğinden bulur ve lojistik kayıp altında yön olarak maksimum marjlı ayırıcıya yakınsar. Gradyan inişi ayrıca bozulmuş etiketleri ezberlemeden önce tutarlı örüntülere uyum sağladığından bir doğrulama kümesi üzerinde erken durdurma basit ve etkili bir düzenlileştirici işlevi görür.

<!--en:2294243a-->
## Alıştırmalar

<!--en:6e0d4f0a-->
1. **Karmaşıklık ölçütlerinin sınırları.** Her veri dağılımı için geçerli olan bir genelleme sınırını ele alın: $n$ eğitim örneğinin çekilişi üzerinden en az $1 - \delta$ olasılıkla bir $\mathcal{F}$ sınıfındaki her $f$ sınıflandırıcısı şu eşitsizliği sağlar:

    $$\epsilon(f) \leq \epsilon_\mathcal{S}(f) + B(\mathcal{F}, n, \delta).$$

    Burada $\epsilon(f)$ anakütle hatası, $\epsilon_\mathcal{S}(f)$ eğitim hatasıdır ve $B$ terimi tıpkı VC sınırındaki $c\sqrt{(v + \log(1/\delta))/n}$ terimi gibi yalnızca $\mathcal{F}$, $n$ ve $\delta$ büyüklüklerine bağlıdır. Metin, 1000 görüntü için böyle bir sınıra karşı rastgele etiket argümanını yürüttü.
    1. :citet:`zhang2021understanding` çalışmasının görüntü sınıflandırıcıları için gözlemlediği üzere, etiketleri düzgün rastgele çekildiğinde eğitimin 60 000 Fashion-MNIST eğitim görüntüsünün tamamında da sıfır eğitim hatasına sahip bir $\mathcal{F}$ üyesi bulduğunu varsayın. Buradan $B(\mathcal{F}, 60{,}000, \delta)$ üzerinde hangi alt sınır çıkar ve sınır bu durumda gerçek etiketler üzerinde eğitilen ağ için neyi garanti eder?
    1. Sonraki pek çok sınır, ikinci terimin örneğin ağırlıklarının normu veya eğitim örnekleri üzerindeki marjları aracılığıyla eğitimin döndürdüğü sınıflandırıcıya bağlı olmasına izin verir. Argümanın hangi adımı artık işlemez? Sınırın gerçek etiketlerde anlamlı bir şey söyleyebilmesi için böyle bir büyüklüğün rastgele etiket çalıştırmasında ne yapması gerekir?
   :exlabel:`ex_generalization-deep-complexity`

<!--en:6c2fa552-->
1. [code] **Sabır tabanlı durdurma.** `FashionMNIST` doğrulama verisi olarak Fashion-MNIST test kümesini kullanır; bu nedenle bunun yerine 10 000 eğitim görüntüsünü doğrulama kümesi olarak ayırın. :numref:`sec_mlp-implementation` içinde olduğu gibi 256 birimli tek gizli katmana sahip bir MLP'yi aşırı öğrenmeye yetecek büyüklükte sabit sayıda dönem boyunca kalan görüntüler üzerinde eğitin ve her dönemden sonra doğrulama kaybı ile test doğruluğunu kaydedin. $\theta$ toleransına ve $k$ sabrına sahip bir sabır kuralı, doğrulama kaybı ardışık $k$ dönem boyunca kendi en iyi değerini $\theta$ değerinden fazla iyileştiremediğinde durur. Ardından o ana kadarki en düşük doğrulama kaybına sahip dönemin parametrelerini korur.
    1. $\theta$ değerini sabitleyin ve $k \in \{1, 5, 20\}$ için kuralı kaydedilen eğrilere uygulayın. Her $k$ için durma dönemini, korunan dönemi ve her ikisindeki test doğruluğunu raporlayın.
    1. Korunan dönemdeki test doğruluğu $k$ parametresine nasıl bağlıdır? Bu bağımlılığı doğrulama kaybının dönemden döneme dalgalanmasıyla ilişkilendirin.

    *Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap3.html),
    Bölüm 3'ten uyarlanmıştır.*
   :exlabel:`ex_generalization-deep-patience`

<!--en:31c4eb74-->
1. [code] **Eşikte ağırlık sönümü.** Çift iniş deneyindeki minimum normlu uyumu, orada olduğu gibi $n$ örnek üzerinden karesel hatanın ortalamasını alan :numref:`sec_weight_decay` içindeki $\mathbf{W}^{(2)} = (\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda
   \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top\mathbf{Y}$ ridge çözümüyle değiştirin.
    1. $\lambda \in \{10^{-5},
       10^{-3}, 10^{-1}\}$ için test hatasını genişliğe karşı çizin. $h = n$ noktasındaki tepeye ne olur?
    1. $h > n$ için $\lambda \to 0$ iken ridge çözümünün minimum normlu çözüme yaklaştığını gösterin. İpucu: $(\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda
       \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top =
       \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top + n\lambda \mathbf{I})^{-1}$ biçiminde yazın.
    1. Her genişlik için 1000 doğrulama görüntüsü üzerinde $\lambda$ değerini seçin. Ayarlanmış modelin eğrisi yine iki kez iniş yapar mı?

<!--en:2d7b934c-->
1. **Erken durdurma ve ağırlık sönümü.** ● Ağırlık sönümünün ağırlıkları sınırladığı yerde erken durdurma eğitim dönemi sayısını sınırlar. Doğrusal en küçük kareler bunu kesinleştirir. $\mathbf{X}^\top\mathbf{X}/n$ matrisinin özdeğerleri $\mu_i > 0$ olsun, $\mathbf{w}^*$ vektörü $L(\mathbf{w}) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ kaybını en aza indirsin ve $\eta < 1/\max_i \mu_i$ öğrenme oranıyla $\mathbf{w}_0 = \mathbf{0}$ noktasından başlayarak $L$ üzerinde gradyan inişi çalıştırın.
    1. $t$ adım sonra $\mathbf{w}_t$ vektörünün $i$. özvektör boyunca koordinatının $\mathbf{w}^*$ koordinatının $1 - (1 - \eta\mu_i)^t$ katına eşit olduğunu gösterin.
    1. $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|^2$ ifadesinin en küçükleyeni aynı koordinatı $\mu_i/(\mu_i + \lambda)$ ile ölçekler (:numref:`subsec_wd-shrinkage`). $\eta$ ve $t$'nin bir fonksiyonu olarak hangi $\lambda$ için bu iki çarpan hem $\eta\mu_i t \ll 1$ yönlerinde hem de $\eta\mu_i t \gg 1$ yönlerinde yaklaşık olarak uyuşur?

    *Ian Goodfellow, Yoshua Bengio ve Aaron Courville,
    [Deep Learning](https://www.deeplearningbook.org/contents/regularization.html),
    Bölüm 7.8'den uyarlanmıştır.*
   :exlabel:`ex_generalization-deep-early-stopping-ridge`

<!--en:f73ebc79-->
1. **Lojistik kaybın örtük yanlılığı.** ● Doğrusal ayrılabilir veriler için lojistik kayıp üzerindeki gradyan inişi yön olarak maksimum marjlı ayırıcıya yakınsar :cite:`Soudry.Hoffer.Nacson.ea.2018`. Etiketleri $y_i \in \{-1, +1\}$ alın.
    1. Doğrusal bir $f(\mathbf{x}) = \mathbf{w}^\top\mathbf{x}$ tahmincisi için ayrılabilir veride $\sum_i \log\left(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i)\right)$ kaybının her $\mathbf{w}$ için pozitif olduğunu ama infimumunun sıfır olduğunu gösterin. Gradyan inişi kaybı sıfıra sürdüğünde $\|\mathbf{w}_t\|$ normunun sınırsız büyüdüğü, dolayısıyla yalnızca $\mathbf{w}_t/\|\mathbf{w}_t\|$ yönünün yakınsayabileceği sonucuna varın.
    1. İki katmanlı bir $f(\mathbf{x}) = \sum_j v_j \max(0, \mathbf{w}_j^\top\mathbf{x})$ ReLU ağı için $c_j > 0$ olmak üzere $(\mathbf{w}_j, v_j)$ ikilisini $(c_j\mathbf{w}_j, v_j/c_j)$ ile değiştirmenin $f$ fonksiyonunu değiştirmediğini gösterin. Bu yeniden ölçeklemeler üzerinden $\sum_j (\|\mathbf{w}_j\|^2 + v_j^2)$ toplamının en küçük değerini bulun. Doğrusal tahmincide $\|\mathbf{w}\|$ ile ölçülen marjın aksine ağın parametre normuyla ölçülen bir marjın neden yalnızca $f$ fonksiyonunun bir özelliği olmadığını açıklayın.
   :exlabel:`ex_generalization-deep-implicit-bias`

<!--en:17eab2c6-->
1. [extended] **Sonradan kavrama.** ●● :citet:`Power.Burda.Edwards.ea.2022` düzeneğini yeniden üretin: tüm çiftlerin rastgele %50'sini eğitim için kullanarak, ağırlık sönümüyle ve $10^5$ veya daha fazla adım boyunca $(a, b)$ çiftinden $c = (a + b) \bmod 97$ değerini tahmin etmek üzere küçük bir ağ eğitin (onlar iki katmanlı bir Transformer kullanır ama one-hot çiftler üzerinde geniş bir MLP de çalışır). Eğitim ve doğrulama doğruluğunu adım sayısının logaritmasına karşı çizin ve :numref:`fig_grokking` ile karşılaştırın. Genellemeden önceki gecikme, eğitim oranı ve ağırlık sönümü gücüyle nasıl değişir?
   :exlabel:`ex_generalization-deep-grokking`

<!--en:d3ba6d68-->
[Tartışmalar](https://d2l.discourse.group/t/7473)

<!--en:9329a875-->
Derin Öğrenmede Genelleme<br>**rastgele etiket ezberlemesi · çift iniş · minimum normlu ve maksimum marjlı örtük yanlılık · erken durdurma ve sonradan kavrama**

<!--en:55236420-->
::: {.slide title="Derin Öğrenmede Aşırı Parametrelendirme Paradoksu"}

<!--en:553a1a5a-->
[Klasik Sezgi ile Modern Sezgi]{.kicker}

<!--en:ee76a4d4-->
- **Klasik eşik ($p / n = 1.0$):** $n = 20$ gürültülü noktayı enterpole eden 19. dereceden bir polinom ($p = 20$) çılgınca salınır (gerçek kübik fonksiyon için $0.01$ olan test ortalama karesel hatasına karşılık $\geq 10^5$).

<!--en:a290b741-->
- **Aşırı parametreli MLP'ler ($p \gg n$):** 256 birimli MLP modelimiz ($p = 203{,}530$), $100\%$ eğitim doğruluğunda $n = 60{,}000$ görüntüde ($p/n = 3.4$) $\sim 87\%$ test doğruluğuna ve $n = 1{,}000$ görüntüde ($p/n = 203.5$) $\approx 80\%$ test doğruluğuna ulaşır.

<!--en:4194577f-->
- **Bilmece:** $p/n = 203.5$ oranının neden genelleme yaptığını çözmek; kapasiteyi, $h = n$ noktasındaki koşullanmayı ve SGD'nin örtük yanlılığını sınamayı gerektirir.

<!--en:15f29f2f-->
::: {.slide title="Deney 1: Rastgele Etiketleri ve Gerçek Etiketleri Ezberleme"}

<!--en:7c5e26a4-->
[Ezberleme ve Kapasite]{.kicker}

<!--en:38a596cb-->
Zhang vd. (2017) çalışmasını izleyerek He ilklemesiyle ilklenmiş 256 birimli MLP modeli ($203{,}530$ parametre) $n = 1{,}000$ Fashion-MNIST görüntüsü üzerinde bir kez gerçek etiketlerle, bir kez de düzgün dağılımlı rastgele etiketlerle $200$ dönem boyunca eğitilir:

<!--en:45396116-->
- **Gerçek etiketler (`fraction = 0`):** 60–90 dönem içinde $100\%$ eğitim doğruluğuna ulaşırken test doğruluğu $80\%$ üzerinde düzlüğe yerleşir.

<!--en:d944e4ea-->
- **Rastgele etiketler (`fraction = 1`):** Birebir aynı ağ ve SGD öğrenme oranı yine **$100\%$ eğitim doğruluğuna** ulaşırken ($\sim 120$–$150$ dönemde), test doğruluğu $10\%$ rastgele şans düzeyinde kalır.

<!--en:3bc6fc35-->
::: {.slide title="Dağılımdan Bağımsız Kapasite Sınırları Neden İçi Boştur?"}

<!--en:d950441c-->
[Ezberleme ve Kapasite · Kuram]{.kicker}

<!--en:551d9ac6-->
- **Saf parametre sayımı başarısız olur:** $n = 60{,}000$ üzerinde VC boyutunu $v \approx p = 203{,}530$ olarak yaklaşıklamak $\sqrt{p/n} \approx 1.84 > 1$ verir.

<!--en:ca0aa3db-->
- **Rastgele etiketler etikete kör *her* sınıf sınırını bozar:** $B(\mathcal{F}, n, \delta)$ yalnızca $\mathcal{F}$ fonksiyon sınıfına ve $n$ örneklem büyüklüğüne bağlı olduğundan, rastgele etiketlerde ($\epsilon(f) = 0.90$) $\epsilon_{\mathcal{S}}(f) = 0$ elde etmek gerçek etiketlerde de $B(\mathcal{F}, n, \delta) \ge 0.90$ olmasını zorunlu kılar.

<!--en:0c3fa671-->
::: {.slide title="Bedava Öğle Yemeği Yok Teoremi ve Tümevarımsal Yanlılığın Rolü"}

<!--en:b7e2d2c7-->
[Tümevarımsal Yanlılık]{.kicker}

<!--en:16b4b38c-->
- **Bedava öğle yemeği yok (Wolpert, 1996):** Görülmemiş girdilerin olası tüm etiketlemeleri üzerinden düzgün ortalama alındığında her öğrenme algoritmasının beklenen test hatası birebir aynıdır.

<!--en:3fc66d3e-->
- **Enterpolasyon $\neq$ aşırı öğrenme:** 1-en yakın komşu $100\%$ eğitim doğruluğuna ulaşır ama yerel Voronoi düzgünlüğü sayesinde asimptotik test hatası $\le 2\epsilon^\star$ düzeyindedir.

<!--en:0c91e187-->
- **Derin öğrenmenin tümevarımsal yanlılığı:** Aşırı parametreli MLP'ler + SGD, gürültüden önce tutarlı sinyale uyum sağlayan minimum normlu / maksimum marjlı enterpolatörleri seçer.

<!--en:7d6c645e-->
::: {.slide title="Klasik Yanlılık-Varyans U Eğrisi Karşısında Aşırı Parametrelendirme"}

<!--en:3103dfad-->
[Klasik Rejimden Modern Rejime]{.kicker}

<!--en:5b849fbd-->
Klasik eksik parametreli rejimde ($h < n$) kapasiteyi artırmak eğitim hatasını düşürürken test hatası bir U eğrisi çizer:

<!--en:05bb43c4-->
- **Eksik öğrenme (U'nun solu):** Gerçek sinyali yakalamak için çok az öznitelik vardır.

<!--en:0424cf8d-->
- **$h = n$ sınırına yaklaşırken aşırı öğrenme (U'nun sağı):** $n$ gürültülü noktanın tamamını enterpole etmeye ancak yetecek sayıda parametre bulunması eğitim örnekleri arasında sert salınımlara zorlar.

<!--en:3a5469f7-->
- **Grafiğin ötesindeki soru:** $h$ genişliği $n$ sınırını *aşıp* büyüdüğünde ($h \gg n$), yani sonsuz sayıda sıfır hatalı enterpolatör varken içlerinden **minimum normlu** olanı seçtiğimizde ne olur?

<!--en:dee8e5b3-->
::: {.slide title="Rastgele Öznitelikli En Küçük Karelerde Çift İniş"}

<!--en:b009b6bf-->
[Çift İniş · Deney]{.kicker}

<!--en:c567aad3-->
$n = 1{,}000$ görüntü üzerinde He ilklemesiyle ilklenmiş rastgele bir $\mathbf{H} = \mathrm{ReLU}((\mathbf{X} - \bar{\mathbf{x}})\mathbf{W}^{(1)}) \in \mathbb{R}^{n \times h}$ ReLU katmanı dondurulur ve $h \in [50, 10{,}000]$ genişlikleri boyunca minimum normlu en küçük kareler (`np.linalg.lstsq`) ile $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$ matrisi uydurulur:

<!--en:ca5a9411-->
- **Klasik U eğrisi ($h < 1{,}000$):** Test hatası $h = 200$ noktasında $\sim 23\%$ düzeyine düşer, ardından tam $h = n = 1{,}000$ **enterpolasyon eşiğinde** $\sim 90\%$ düzeyine fırlar.

<!--en:2bd65166-->
- **İkinci iniş ($h > 1{,}000$):** $h = n$ ötesinde eğitim hatası $0$'da kalırken test hatası $h = 10{,}000$ noktasında $\sim 20\%$ düzeyine inerek en iyi $h < n$ modelini geçer.

<!--en:b8facbfc-->
::: {.slide title="Test Hatası h = n Noktasında Neden Sıçrar? Tekil Koşullanma"}

<!--en:80d3b2cd-->
[Çift İniş · Koşullanma]{.kicker}

<!--en:0f3bdc78-->
En küçük tekil değer $s_{\min}(\mathbf{H})$ ile $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ ağırlık normunu incelemek hem $h = n$ noktasındaki sıçramayı hem de $h \gg n$ bölgesindeki iyileşmeyi açıklar:

<!--en:bb639f5f-->
- **$h = n = 1{,}000$ noktasında:** $\mathbf{H}$, tek ve biricik tam tersi $\mathbf{W}^{(2)} = \mathbf{H}^{-1}\mathbf{Y}$ olan $1000 \times 1000$ boyutlu bir kare matristir. Rastgele özniteliklerde neredeyse doğrudaş yönler bulunduğundan ($s_{\min} \sim 10^{-4}\text{--}10^{-2}$), $\mathbf{H}$ matrisinin tersini almak etiket gürültüsünü $s_{\min}$ değerine böler ve $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ normunu patlatır.

<!--en:9aeadd02-->
- **$h = 10{,}000 \gg n$ noktasında:** Fazladan öznitelikler $9{,}000$ boyutlu bir tam enterpolatörler alt uzayı sağlar; böylece minimum normlu uyum ağırlıkları iyi koşullu yönlere yayar ($\|\mathbf{W}^{(2)}\|_{\textrm{F}} \approx 2.2\text{--}2.4$).

<!--en:29673f34-->
::: {.slide title="Daha Fazla Eğitim Verisi Eklemek Test Doğruluğuna Ne Zaman Zarar Verir?"}

<!--en:7b7a8540-->
[Çift İniş · Örneklem Bazında]{.kicker}

<!--en:3d8e85c3-->
Kötü koşullu uçurum $h = n$ köşegeni boyunca oturduğundan, *sabit* bir $h = 1{,}000$ model genişliğinde $n$ örneklem büyüklüğünü artırmak aşırı parametreli bir modeli enterpolasyon eşiğinin üzerine itebilir:

<!--en:c6b4cb7e-->
Genişlik $h = 1{,}000$ değerinde sabitken $n = 500$ görüntü üzerinde eğitim aşırı parametreli rejimde güvenle otururken ($h = 2n$, test hatası $\sim 28\text{--}30\%$), veri kümesini iki katına çıkarıp $n = 1{,}000$ yapmak doğrudan $h = n$ noktasına iner ve test hatasını $85\text{--}89\%$ düzeyine kötüleştirir. Düzenlileştirme ($\ell_2$ ridge cezası) $1/s_{\min}$ çarpanını sönümler ve bu sıçramayı ortadan kaldırır.

<!--en:dc0cbaec-->
::: {.slide title="Örtük Yanlılık 1: En Küçük Karelerde Minimum Normlu Uyum"}

<!--en:66eaebe6-->
[Örtük Yanlılık · Karesel Kayıp]{.kicker}

<!--en:aa3f1bc5-->
`lstsq` çözücüsünün minimum norm tercihi $h \gg n$ için neden genelleme yaptı? Çünkü **$\mathbf{w}_0 = \mathbf{0}$ noktasından başlayan gradyan inişi, açık hiçbir düzenlileştirici olmadan minimum normlu enterpolatörü kendiliğinden bulur**:

<!--en:6b37eda1-->
- **Satır uzayı değişmezliği:** Her gradyan adımı $\mathbf{H}$ satırlarının doğrusal bir birleşimidir. $\mathbf{w}_0 = \mathbf{0}$ noktasından başlandığında her $\mathbf{w}_t = \mathbf{H}^\top\mathbf{a}_t$ yinelemesi $\mathrm{null}(\mathbf{H})$ sıfır uzayına ortogonal kalır.

<!--en:f32160e9-->
- **Pisagor en uygunluğu:** Yakınsamada ($\mathbf{H}\mathbf{w}^\star = \mathbf{y}$), $\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$ olur. Başka herhangi bir $\mathbf{w}^\star + \mathbf{v}$ enterpolatörünün ($\mathbf{H}\mathbf{v} = \mathbf{0}$) normu $\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$ olup kesin olarak daha büyüktür.

<!--en:fd37da4b-->
::: {.slide title="Minimum Normlu Örtük Yanlılığın Sayısal Doğrulaması"}

<!--en:8b4ea807-->
[Örtük Yanlılık · Doğrulama]{.kicker}

<!--en:159f438f-->
Eksik belirlenmiş $20 \times 100$ boyutlu bir sistem üzerinde $2{,}000$ adım düzenlileştirilmemiş gradyan inişi çalıştırmak $\mathbf{w}_0$ ilklemesinin rolünü doğrular:

<!--en:bc89d438-->
- **$\mathbf{w}_0 = \mathbf{0}$ ilklemesiyle:** Kesin minimum normlu $\mathbf{w}^\star$ çözümüne yakınsar (`distance to w* = 0.0`, norm $1$'in altında).

<!--en:e8a032cd-->
- **Rastgele $\mathbf{w}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ ilklemesiyle:** Veriyi yine enterpole eder (`residual` yuvarlama hatası düzeyinde), ancak başlangıçtaki $\mathbf{v}_0 \in \mathrm{null}(\mathbf{H})$ sıfır uzayı bileşenini koruyarak $10\times$ üzerinde daha büyük bir ağırlık normuyla biter.

<!--en:cf945634-->
::: {.slide title="Örtük Yanlılık 2: Sınıflandırmada Maksimum Marj Yönü"}

<!--en:71c999ed-->
[Örtük Yanlılık · Sınıflandırma]{.kicker}

<!--en:5c3129a8-->
Lojistik (çapraz entropi) $\sum_i \log(1 + e^{-y_i \mathbf{w}^\top\mathbf{x}_i})$ kaybı altında doğrusal ayrılabilir sınıflandırmada ($y_i \in \{-1, +1\}$) gradyan inişinin örtük yanlılığı nedir?

<!--en:04fe0a0e-->
- **Norm ıraksar, yön yakınsar:** Tüm sonlu marjlar için $\log(1 + e^{-m}) > 0$ olduğundan $\|\mathbf{w}_t\|_2 \to \infty$ olurken $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ yönü katı marjlı SVM **maksimum marjlı ayırıcısına** doğru döner (Soudry vd., 2018).

<!--en:29a93567-->
- **$100\%$ eğitim doğruluğundan sonra marjlar neden iyileşmeyi sürdürür:** En küçük marjlı sınır örnekleri $\propto e^{-y_i\mathbf{w}^\top\mathbf{x}_i}$ gradyanına baskın çıkarak eğitim hatası $0$ olduktan çok sonra bile test hatasını aşağı çeker.

<!--en:9db6eafb-->
::: {.slide title="Zamansal Yanlılık: SGD Gürültüden Önce Temiz Yapıya Uyum Sağlar"}

<!--en:a79ae95a-->
[Erken Durdurma · Dinamikler]{.kicker}

<!--en:8444ac05-->
Gürültülü veri kümelerinde gradyan inişi çarpıcı bir zamansal sıralama sergiler (Arpit vd., 2017). $1{,}000$ Fashion-MNIST etiketinin $20\%$ kadarı bozularak ($\sim 18\%$ yanlış), temiz eğitim örnekleri, yanlış etiketlenmiş eğitim örnekleri ve temiz doğrulama görüntüleri üzerindeki doğruluk izlenir:

<!--en:8d9a2fe5-->
- **1–20. dönemler (önce temiz veri penceresi):** Temiz görüntüler boyunca tutarlı gradyanlar temiz eğitim doğruluğunu $80\%$ üzerine çıkarırken yanlış etiketlerin $20\%$ altındaki bir kısmı ezberlenir; doğrulama doğruluğu burada zirve yapar.

<!--en:77032a5d-->
- **20–200. dönemler (ezberleme aşaması):** Temiz artıklar küçüldükçe SGD birbiriyle çelişen yanlış etiketlere $\sim 100\%$ düzeyinde uyum sağlayarak doğrulama doğruluğunu birkaç puan aşağı çeker.

<!--en:f4790bfe-->
::: {.slide title="Erken Durdurma ve İstisnası: Sonradan Kavrama"}

<!--en:33b8ba30-->
[Erken Durdurma ile Sonradan Kavrama]{.kicker}

<!--en:aecaebc9-->
Eğitimi en iyi doğrulama kontrol noktasında durdurmak geç dönemlerdeki gürültü ezberlemesini önler; ancak ağırlık sönümlü algoritmik görevler bunun tam tersi bir olgu sergileyebilir (*sonradan kavrama*, Power vd., 2022):

<!--en:12d0dddf-->
- **Örtük ridge olarak erken durdurma:** Doğrusal en küçük karelerde $\eta$ oranlı $t$ adımdan sonra durmak, $\lambda \approx 1/(\eta t)$ parametreli $\ell_2$ ağırlık sönümü gibi davranır.

<!--en:682d8142-->
- **Sonradan kavrama istisnası (sağ):** Ağırlık sönümlü $(a + b) \bmod 97$ modüler toplamada eğitim doğruluğu $10^3$ adıma kadar $100\%$ değerine ulaşırken doğrulama doğruluğu $10^5$ adımda $100\%$ değerine sıçrayana dek şans düzeyinde kalır.

<!--en:54ad670e-->
::: {.slide title="Kavram Kontrolü: Kapasite, Koşullanma ve Örtük Yanlılık"}

<!--en:ffcb46a8-->
[Kavram Kontrolü]{.kicker}

<!--en:aad3af10-->
Modern genelleme olgularına ilişkin anlayışınızı sınayın:

<!--en:7244ade2-->
1. **Bozulmuş etiket aritmetiği:** $10$ sınıf üzerindeki $1{,}000$ etiketin $20\%$ kadarı düzgün rastgele yeniden çekildiğinde ve ağ 200. dönemde bozulmuş eğitim kümesinin $100\%$ kadarını ezberlediğinde, bozulmamış *gerçek* eğitim etiketlerine göre ölçülen doğruluğu nedir?

<!--en:5316a23b-->
2. **Sıfırdan farklı başlangıçtan gradyan inişi:** Tek doğrusal $w_1 + 2w_2 = 4$ denklemi ($\mathbf{h} = (1, 2)^\top$) için $\mathbf{w}_0 = (0, 0)$ ile $\mathbf{w}_0 = (1, 1)$ noktalarında ilklendiğinde gradyan inişi nereye yakınsar?

<!--en:0a9321f8-->
3. **Çift iniş tepesini ortadan kaldırma:** Bir $\lambda\mathbf{I}$ $\ell_2$ ridge cezası eklemek neden $h = n$ enterpolasyon eşiğindeki test hatası sıçramasını ortadan kaldırır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:343e5323-->
1. **$82\%$ gerçek etiket doğruluğu:** Yeniden çekilen bir etiket $1/10$ olasılıkla gerçek sınıfla tesadüfen eşleşir; dolayısıyla eğitim etiketlerinin $0.20 \times (9/10) = 18\%$ kadarı gerçekten yanlıştır ve ezberlenir.

<!--en:955deb99-->
2. **$w_1 + 2w_2 = 4$ üzerine izdüşüm:** $(0, 0)$ noktasından minimum normlu $\mathbf{w}^\star = \frac{4}{5}(1, 2) = (0.8, 1.6)$ noktasına iner ($1.79$ norm). $(1, 1)$ noktasından $\mathbf{h}$ boyunca adım atarak $(1, 1) + \frac{4 - 3}{5}(1, 2) = (1.2, 1.4)$ noktasına ulaşır ($1.84$ norm).

<!--en:6ef97a64-->
3. **$s_{\min}$ sönümlemesi:** Ridge, $1/s_i$ tekil değer tersini $s_i / (s_i^2 + n\lambda)$ ile değiştirerek $h = n$ noktasındaki çok küçük $s_{\min} \approx 0$ tekil değerlerinin büyütülmesini sınırlar.

<!--en:30c7ea67-->
::: {.slide title="Özet: Derin Öğrenmede Genelleme"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:a9db3c5f-->
- **Kapasite ve çift iniş:** Rastgele etiket ezberlemesi etikete kör VC sınırlarını içi boş kılar; test hatası $h = n$ ($s_{\min}(\mathbf{H}) \approx 0$) noktasında sıçrar ve $h \gg n$ için düşer.

<!--en:b350eb56-->
- **Uzamsal örtük yanlılık:** $\mathbf{w}_0 = \mathbf{0}$ noktasından başlayan gradyan inişi karesel kayıp altında minimum $\ell_2$ normlu enterpolatörü bulur ve lojistik kayıp altında maksimum marjlı SVM ayırıcısına doğru döner.

<!--en:bfa7a552-->
- **Zamansal örtük yanlılık:** SGD gürültüyü ezberlemeden önce $\sim 20$ dönemde tutarlı temiz etiketlere uyum sağlar ve erken durdurmanın $\lambda \approx 1/(\eta t)$ ridge düzenlileştirmesi gibi davranmasını sağlar.
