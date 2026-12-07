<!--en:cadd2e6d-->
# Yığın Boyutu

<!--en:2bacf06e-->
Uygulamada mini yığın boyutu $b$, çoğu zaman hızlandırıcı belleğini dolduracak biçimde seçilir ve bir daha değiştirilmez. Oysa eğitimi birden fazla GPU üzerine ölçeklediğimiz ya da duvar saati eğitim süresini toplam hesaplama FLOP maliyetiyle dengelediğimiz anda temel bir soruyla karşılaşırız: mini yığın boyutu $b$ değerini iki katına çıkarırsak (adım başına paralel hesaplamayı ikiye katlarsak) çalıştırma hedef kaybımıza yarı yarıya daha az adımda ulaşır mı?

<!--en:169b74b1-->
:numref:`sec_sgd` içinde $b$ örnekten oluşan bir mini yığının gradyan örnekleme varyansını $\operatorname{tr}(\boldsymbol{\Sigma})/b$ değerine düşürdüğünü görmüştük. Bu durum iki ayrı rejime işaret eder:

<!--en:62d29a2a-->
1. **Küçük yığın (gürültü baskın) rejimi:** Örnekleme gürültüsü gerçek gradyandan büyük olduğunda $b$ değerini ikiye katlamak gürültü varyansını yarıya indirir; bu da işlenen toplam örnek sayısını $E(b) = b\,S(b)$ sabit tutarken gerekli adım sayısını $S(b)$ yarıya indiren daha büyük bir öğrenme oranına olanak tanır (*kusursuz doğrusal ölçekleme*).

<!--en:1c4d282c-->
2. **Büyük yığın (eğrilik baskın) rejimi:** $b$, mini yığın gradyanının gerçek tam yığın gradyanına yakından yaklaşıklık sağlayacağı kadar büyüdüğünde $b$ değerini daha da artırmak $S(b)$ üzerinde azalan kazanımlar sağlarken veri ve hesaplama maliyetini $E(b)$ doğrusal olarak katlar.

<!--en:754e990d-->
:citet:`McCandlish.Kaplan.Amodei.ea.2018`, bu iki rejim arasındaki geçişin $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ **gradyan gürültü ölçeği** ile öngörülen **kritik yığın boyutu** $b_{\text{crit}}$ noktasında gerçekleştiğini gösterdi. Bu bölümde $b_{\text{noise}}$ için iki yığınlı bir tahmin edici kuracak, adım-veri ödünleşim sınırını ve SGD ($\eta \propto b$) ile Adam ($\eta \propto \sqrt{b}$) için öğrenme oranı ölçekleme kurallarını türetecek, ardından her iki öngörüyü `TinyLM` ve `FashionCNN` üzerinde sınayacağız.

<!--en:0bfe3da5-->
## Gradyan Gürültü Ölçeği

<!--en:dd283bf6-->
### Sinyal, Gürültü ve İki Yığınlı Tahmin Edici

<!--en:a7bb4e29-->
$\nabla f(\mathbf{x})$ tam veri kümesi gradyanını, $\hat{\mathbf{g}}_b$ ise örnek başına gradyan kovaryansı $\boldsymbol{\Sigma}$ olan $b$ bağımsız örnek üzerinden ortalaması alınmış bir mini yığın gradyanını göstersin. $\mathbb{E}[\hat{\mathbf{g}}_b] = \nabla f$ ve $\mathbb{E}[\|\hat{\mathbf{g}}_b - \nabla f\|^2] = \operatorname{tr}(\boldsymbol{\Sigma})/b$ olduğundan mini yığın gradyanının beklenen norm karesi, $\|\nabla f\|^2$ sinyal gücü ile $\operatorname{tr}(\boldsymbol{\Sigma})/b$ gürültü gücünün toplamına ayrışır:

<!--en:d8fc180b-->
Sinyal gücü ile gürültü gücü **basit gradyan gürültü ölçeğinde** birbirine eşittir :cite:`McCandlish.Kaplan.Amodei.ea.2018`:

<!--en:c165652c-->
Veri kümesi üzerinde tam bir geçiş yapmadan hem $\operatorname{tr}\boldsymbol{\Sigma}$ hem de $\|\nabla f\|^2$ büyüklüğünü, $b_{\text{s}} < b_{\text{l}}$ olan iki yığın boyutunda ortalama gradyan norm karesini $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$ ölçüp :eqref:`eq_sqnorm-bias` ile verilen ikiye ikilik doğrusal sistemi çözerek tahmin edebiliriz:

<!--en:829be3bc-->
Önce WikiText-103 ve Fashion-MNIST veri kümelerini hızlandırıcıya yüklüyor, ardından `sample_fashion(b)` ve `sample_lm(b)` rastgele mini yığın örnekleyicilerini tanımlıyoruz:

<!--en:395800a5-->
Bu örnekleyicileri kullanarak `ce_loss` çapraz entropi yardımcısını, tüm parametreler genelindeki `grad_sq_norm` gradyan norm karesini ve iki yığınlı `noise_scale` tahmin edicisini `d2l` içine kaydediyoruz:

<!--en:4249b65b-->
Şimdi `TinyLM` üzerinde ($b_{\text{s}} = 8, b_{\text{l}} = 256$) ilkleme anında ve $500$ Adam adımından ($\eta = 3 \times 10^{-3}$) sonra `noise_scale` fonksiyonunu değerlendiriyoruz:

<!--en:1fd356fa-->
Görüntüler üzerinde çalışan bir evrişimli ağın gürültü ölçeği de aynı biçimde büyür mü? Ölçümü `FashionCNN` üzerinde varsayılan $b_{\text{s}} = 16$ ve $b_{\text{l}} = 2{,}048$ görüntüyle hem ilkleme anında hem de $200$ Adam adımından ($\eta = 0.004$, aşağıdaki taramanın $b = 256$ değerinde kullandığı oran) sonra yineliyoruz:

<!--en:9c4ab989-->
İlkleme anında `TinyLM` üzerinde her pencere aynı kaba tekli bayt ayarlamasını talep eder; bu yüzden $\|\nabla f\|^2$ sinyali büyüktür ve $b_{\text{noise}} \approx 2$ dizi düzeyindedir. Sık görülen bayt istatistikleri öğrenildiğinde ($500$. adıma gelindiğinde) $\|\nabla f\|^2$ düşerken diziler arası $\operatorname{tr}\boldsymbol{\Sigma}$ varyansı varlığını sürdürür; bu da $b_{\text{noise}}$ ölçeğinin on kattan fazla büyüyerek $\sim 50\text{--}150$ dizi düzeyine çıkmasına yol açar.

<!--en:47ce57dd-->
`FashionCNN` farklı davranır. On sınıfı dengeli olduğundan eğitilmemiş bir ağ her görüntünün uzlaştığı ortak bir ayarlama bulamaz ve gürültü ölçeği daha ilk adımdan itibaren $100$ görüntü mertebesindedir. $200$ adım boyunca tahmin, çalıştırmaya bağlı olarak her iki yönde de iki kattan az değişir ve $100$ görüntü mertebesinde kalır.

<!--en:5183c8d4-->
## Yığın Boyutu, Adım Verimliliği ve Öğrenme Oranı Ölçeklemesi

<!--en:33ca62ec-->
### En Uygun Adım Büyüklüğü ve Verimlilik Sınırı

<!--en:c4201e54-->
$L$-düzgün iniş sınırı olan $f(\mathbf{x} - \eta\hat{\mathbf{g}}_b) - f(\mathbf{x}) \le -\eta\nabla f^\top \hat{\mathbf{g}}_b + \frac{L}{2}\eta^2\|\hat{\mathbf{g}}_b\|^2$ ifadesinin beklentisini alıp :eqref:`eq_sqnorm-bias` bağıntısını yerine koyduğumuzda şunu elde ederiz:

<!--en:9dfd9547-->
Sağ tarafı $\eta$ üzerinden en aza indirmek en uygun adım büyüklüğü $\eta_{\text{opt}}(b)$ ile tek adımda güvenceli azalma miktarını verir:

<!--en:2485581c-->
*(Skaler $L\mathbf{I}$ düzgünlük sınırını yerel $\mathbf{H}$ Hesse matrisiyle değiştirmek, $\operatorname{tr}(\mathbf{H}\boldsymbol{\Sigma}) / (\nabla f^\top\mathbf{H}\nabla f)$ eğrilik ağırlıklı gürültü ölçeğiyle :cite:`McCandlish.Kaplan.Amodei.ea.2018` bire bir aynı ifadeleri verir; :eqref:`eq_noise-scale` içindeki $b_{\text{noise}}$ bunun Hesse matrisinden bağımsız bir vekili işlevini görür.)*

<!--en:b16a653f-->
$b$ yığın boyutundaki her adım, tam bir tam yığın adımının sağladığı ilerlemenin $(1 + b_{\text{noise}}/b)^{-1}$ kesri kadar ilerleme kaydettiğinden, $S_{\min}$ tam yığın adımı gerektiren bir hedef kayba ulaşmak $S(b)$ adım ve toplam $E(b) = b\,S(b)$ eğitim örneği alır:

<!--en:9f953a45-->
burada $E_{\min} = b_{\text{noise}} S_{\min}$, $b \ll b_{\text{noise}}$ küçük yığın limitinde ulaşılan en düşük veri bütçesidir. $b_{\text{crit}} = b_{\text{noise}}$ **kritik yığın boyutunda** hem adım sayısı hem de örnek sayısı kuramsal minimumlarının iki katına eşittir ($S = 2S_{\min}, E = 2E_{\min}$) ve $((E/E_{\min} - 1)(S/S_{\min} - 1) = 1$) Pareto sınırının dirsek noktasını belirler.

<!--en:f2fe8d67-->
### Doğrusal ve Karekök Öğrenme Oranı Ölçeklemesi

<!--en:dcf4be1b-->
Gürültü baskın rejimde ($b_0, b \ll b_{\text{noise}}$) yığın boyutunu $b_0$ değerinden $b$ değerine çıkarırken $\eta$ öğrenme oranı nasıl ölçeklenmelidir?

<!--en:2d22cced-->
* **SGD ve momentum (doğrusal ölçekleme):** :eqref:`eq_best-step` uyarınca $b \ll b_{\text{noise}}$ iken $\eta_{\text{opt}}(b) \approx \frac{b}{L b_{\text{noise}}} \propto b$ olur. Eşdeğer olarak $b_0$ yığın boyutunda $\eta_0$ büyüklüğündeki $k$ adım, durağan gürültü tabanını ($\propto \eta / b$) korurken $k b_0$ yığın boyutunda $k\eta_0$ büyüklüğündeki tek bir adımla eşleşir :cite:`Goyal.Dollar.Girshick.ea.2017,Smith.Kindermans.Ying.ea.2018`.

<!--en:720c7ef6-->
* **Adam ve AdamW (karekök ölçeklemesi):** Bir koordinat gradyanının $\bar{g}$ ortalamasına ve $\sigma / \sqrt{b}$ standart sapmasına sahip olduğu gürültü baskın rejimde Adam, gradyanı $\sqrt{\hat{v}_t} \approx \sigma / \sqrt{b}$ RMS ölçeğiyle normalleştirerek tek adımda $-\eta(\sqrt{b}/\sigma)\bar{g}$ sürüklenmesi ve $-\eta z$ adım gürültüsü ($z \sim \mathcal{N}(0, 1)$) üretir. $\sigma/\sqrt{b}$ paydası halihazırda bir $\sqrt{b/b_0}$ çarpanı sağladığından $k = b/b_0$ küçük adımın toplam sürüklenmesini ve birikimli varyansını tek bir büyük adımda yakalamak $\eta$ oranını $\sqrt{b/b_0}$ ile ölçeklemeyi gerektirir :cite:`Malladi.Lyu.Panigrahi.ea.2022`:

<!--en:8470d842-->
$b$ değeri $b_{\text{crit}}$ eşiğini aştığında gradyan gürültüsü artık paydaya baskın çıkmaz ve en uygun öğrenme oranı $b$ ile büyümeyi sürdürmek yerine deterministik eğrilik limitinde doyuma ulaşır :cite:`Shallue.Lee.Antognini.ea.2019`.

<!--en:62c64e47-->
## Deneysel Doğrulama: Hedefe Ulaşma Adımları ve Ölçekleme Kuralları

<!--en:9e42aae0-->
Sabit bir doğrulama kaybı hedefine ulaşmak için gereken $S(b)$ adım sayısını ölçmek amacıyla önce doğrulama tensörleri üzerinde $4{,}096$ örneklik parçalar halinde `ce_loss` hesaplayan `eval_loss` fonksiyonunu tanımlıyoruz:

<!--en:85cfdc94-->
`train_to_target` durdurma düzeneği `d2l.train_steps` içinde her `eval_every` adımda bir `eval_loss` değerini denetler ve `target` hedefine ulaşılan adım sayısını (veya `max_steps` tükenirse `inf` değerini) döndürür:

<!--en:e0019e25-->
Önce ortak bir ilklemeden başlayarak Adam öğrenme oranını $\eta = 0.003\sqrt{b / 64}$ kuralıyla ölçekleyip $b \in \{4, 16, 64, 256\}$ dizileri boyunca `TinyLM` üzerinde (hedef doğrulama kaybı $1.9$ nat/bayt) `train_to_target` fonksiyonunu çalıştırıyoruz:

<!--en:6937fccb-->
Hedefe ulaşma adımı taramasını $b = 512$ düzeyine dek $\eta = 0.004\sqrt{\min(b, 512)/256}$ ölçeklemesiyle $b \in \{8, 32, 128, 512, 2048\}$ görüntüleri boyunca `FashionCNN` üzerinde (hedef kayıp $0.35$) yineliyoruz:

<!--en:ab6caecc-->
$S(b) = S_{\min}(1 + b_{\text{crit}}/b)$ ifadesi $1/b$ cinsinden doğrusal olduğundan `fit_steps`, ağırlıklı en küçük kareler yöntemiyle her iki model için asimptotik $S_{\min}$ adım tabanını ve deneysel $b_{\text{crit}}$ kritik yığın boyutunu çıkarır:

<!--en:e9818edb-->
Her çalıştırmanın $E(b) = b\,S(b)$ örnek sayısını $E_{\min} = b_{\text{crit}} S_{\min}$ ile, adım sayısını ise $S_{\min}$ ile normalleştirmek her iki modeli :eqref:`eq_steps-examples` ile verilen evrensel Pareto sınırının üzerine çizer:

<!--en:f7017527-->
Her iki mimari de $(E/E_{\min} - 1)(S/S_{\min} - 1) = 1$ evrensel eğrisinin yakınına düşer ($E = E_{\min}$ değerine yakın bir nokta eğrinin dik duvarı üzerinde yer aldığından ölçülen adım sayısındaki küçük bir hata noktayı yukarı veya aşağı çok kaydırır); uydurulan kritik yığın boyutları `TinyLM` için $b_{\text{crit}} \sim 100$ dizi ve `FashionCNN` için $b_{\text{crit}} \sim 200\text{--}400$ görüntüdür. `TinyLM` için bu uyum, yukarıda $100$ dizinin biraz altında ölçülen iki yığınlı $b_{\text{noise}}$ tahminiyle örtüşür. `FashionCNN` için ise yaklaşık $100$ görüntülük tahminin iki ila dört katıdır. Basit gürültü ölçeği eğriliği göz ardı ettiğinden $b_{\text{crit}}$ değerinin tam sayısını değil büyüklük mertebesini verir.

<!--en:dbd79c7e-->
Son olarak $12{,}800$ görüntülük ($1/5$ dönem) sabit bir veri bütçesinde `FashionCNN` üzerinde doğrusal ($\eta \propto b$) ve karekök ($\eta \propto \sqrt{b}$) öğrenme oranı ölçekleme kurallarını (:eqref:`eq_lr-rules`) doğrudan doğruluyoruz. `final_loss_at` yardımcısı `b` yığın boyutunda `num_examples // b` adım boyunca `d2l.lr_sweep` çalıştırır ve her çalıştırmanın son çeyreği üzerinden ortalaması alınmış bitiş kayıplarını döndürür:

<!--en:898e4ff2-->
Momentumlu SGD ($\beta = 0.9$) altında `sgd_lrs` boyunca yığın boyutunu $b = 8$ değerinden $b = 64$ değerine $8\times$ artırmak, en uygun öğrenme oranını sağa doğru $4\text{--}8\times$ kaydırır ($b = 64$ değerinde son kayıp $\eta = 0.05$ ile $0.1$ arasında neredeyse düzdür):

<!--en:cf749ca5-->
Buna karşılık Adam altında `adam_lrs` boyunca yığın boyutunu $b = 2$ değerinden $b = 128$ değerine $64\times$ artırmak, en uygun öğrenme oranını yalnızca $4\text{--}8\times$ ($2\times$ çarpanlı $2$ ila $3$ ızgara adımı) kaydırır ve $64\times$ yerine $\sqrt{64} = 8\times$ öngörüsüyle eşleşir:

<!--en:439f8d23-->
### Yığın Boyutu Seçimi İçin Uygulamalı Yordam

<!--en:de13f5a4-->
1. **Önce donanım aritmetiğini doyurun:** Adım başına yürütme süresi $b$ ile doğrusal ölçeklenmeye başlayana dek $b$ değerini en az o düzeye kadar artırın (:numref:`sec_sgd`).

<!--en:23ea1577-->
2. **Isınma sonrasında $b_{\text{noise}}$ değerini tahmin edin:** `noise_scale` ölçümünü ilk kayıp düşüşünden sonra (örneğin eğitimin birkaç yüz adım ilerisinde) yapın; çünkü `TinyLM` örneğinde olduğu gibi $b_{\text{noise}}$ ilkleme anında çok küçük başlayıp eğitim sırasında $1\text{--}2$ büyüklük mertebesi büyüyebilir (bu durum GPT-3 :cite:`brown2020language` gibi büyük ön eğitim çalıştırmalarında yığın boyutu ısınma rampalarını motive eder).

<!--en:e9f0228a-->
3. **$b$ değerini $b_{\text{crit}} \approx b_{\text{noise}}$ ölçeğine göre konumlandırın:** Darboğaz hesaplama veya veri olduğunda $b \lesssim 0.3\,b_{\text{crit}}$ seçin; paralel hızlandırıcılar genelinde duvar saati süresi darboğaz olduğunda $b \approx b_{\text{crit}}$ ($S = 2S_{\min}$ ve $E = 2E_{\min}$ olan nokta) seçin ve $b \gg b_{\text{crit}}$ bölgesinden kaçının.

<!--en:01eccfbd-->
4. **$\eta$ oranını :eqref:`eq_lr-rules` uyarınca ölçekleyin:** Doğrusal ısınmayla (:numref:`subsec_scheduler-warmup`) eşleştirerek $b_{\text{crit}}$ noktasına kadar SGD/Momentum için $\eta \propto b$ ve AdamW için $\eta \propto \sqrt{b}$ ölçeklemesi uygulayın.

<!--en:30ac03ff-->
## Özet

<!--en:3bc7148b-->
$b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ **gradyan gürültü ölçeği**, örnekleme gürültüsü gücünün sinyal gücüne eşit olduğu yığın boyutunu işaret eder ve tam veri kümesi geçişlerine gerek kalmadan $b_{\text{s}} < b_{\text{l}}$ olan iki yığın boyutundaki gradyan norm karelerinden çevrim içi olarak tahmin edilebilir (:eqref:`eq_sqnorm-bias`). Ayarlanmış öğrenme oranları altında bir hedef kayba ulaşmak için gereken $S(b)$ adım sayısı ile $E(b) = b\,S(b)$ örnek sayısı, $b_{\text{crit}} \approx b_{\text{noise}}$ dirseği çevresinde $S(b)/S_{\min} = 1 + b_{\text{crit}}/b$ ve $E(b)/E_{\min} = 1 + b/b_{\text{crit}}$ hiperbolik ödünleşimini izleyerek veri açısından verimli küçük yığın rejimini ($b \ll b_{\text{crit}}$) adım sayısının doyuma ulaştığı büyük yığın rejiminden ($b \gg b_{\text{crit}}$) ayırır. $b_{\text{crit}}$ altında en uygun öğrenme oranı SGD ve momentum için doğrusal ($\eta \propto b$), Adam ve AdamW için karekök ($\eta \propto \sqrt{b}$) kuralıyla ölçeklenir ve $b$ değeri $b_{\text{crit}}$ eşiğini geçtiğinde düzleşir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:788c2e66-->
1. **Değişmeyen öğrenme oranında daha büyük yığın boyutu.** :eqref:`eq_noisy-step` ve :eqref:`eq_best-step` bağıntılarını kullanarak $\eta$ oranı $\eta_0 = \eta_{\text{opt}}(b_0)$ değerinde sabit tutulurken yığın boyutu $b > b_0$ düzeyine çıkarıldığında tek adımda güvenceli azalmanın $2 - (1 + b_{\text{noise}}/b)/(1 + b_{\text{noise}}/b_0) < 2$ çarpanıyla iyileştiğini ve $b \to \infty$ iken bile hiçbir zaman iki katını aşmadığını gösterin.
   :exlabel:`ex_batch-size-fixed-rate`

<!--en:6bb1aa02-->
1. **Zaman açısından en uygun ve hesaplama açısından en uygun yığın boyutu.** $b$ yığın boyutundaki bir adım $t(b) = t_0(1 + b/b_{\text{sat}})$ duvar saati süresi alıyorsa toplam duvar saati süresini $T(b) = t(b)S(b)$ en aza indiren $b^\star$ yığın boyutunu türetmek için :eqref:`eq_steps-examples` bağıntısını kullanın ve $E(b^\star)/E_{\min}$ ek veri yükünü hesaplayın.
   :exlabel:`ex_batch-size-time-optimal-compute-optimal`

<!--en:6b6b083c-->
1. [code] **Eğitim boyunca sinyal ve gürültünün evrimi.** `noise_scale` fonksiyonunu $\operatorname{tr}\boldsymbol{\Sigma}$, $\|\nabla f\|^2$ ve bunların oranı olan $b_{\text{noise}}$ değerlerini ayrı ayrı döndürecek biçimde değiştirin; `TinyLM` üzerinde $0, 25, 50, 100, 200, 500, 1000, 2000, 3000$. adımlarda üç büyüklüğü de izleyin ve $b_{\text{noise}}$ içindeki $100\times$ artışın $\operatorname{tr}\boldsymbol{\Sigma}$ artışından ziyade $\|\nabla f\|^2$ sinyalindeki düşüşten kaynaklandığını doğrulayın.
   :exlabel:`ex_batch-size-noise-scale-over-training`

<!--en:718b1d9a-->
1. [code] **Kritik yığın boyutunun ötesine ölçekleme.** :numref:`subsec_batch-size-steps` içindeki `TinyLM` hedefe ulaşma adımı taramasını $\eta \propto \sqrt{b}$ karekök kuralı ile $\eta$ oranını $b = 256$ değerinde sabitleme seçeneklerini karşılaştıracak biçimde $b = 1{,}024$ düzeyine genişletin ve $b_{\text{crit}}$ üzerinde $\eta$ oranını ölçeklemeyi sürdürmenin yakınsamayı neden bozduğunu açıklayın.
   :exlabel:`ex_batch-size-past-elbow`

<!--en:27eaf5d4-->
[Tartışmalar](https://d2l.discourse.group/t/36765)

<!--en:d8dc56bb-->
Yığın boyutu, gradyan gürültü ölçeği ve kritik yığın boyutu<br>**sinyal ve gürültü gücü · iki yığınlı tahmin edici · adım-örnek Pareto sınırı · kritik yığın boyutu · doğrusal ve √b öğrenme oranı kuralları**

<!--en:b719757b-->
::: {.slide title="Yığın Boyutunu İkiye Katlama Ne Zaman Adım Sayısını Yarıya İndirir?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:ad38c601-->
- **Küçük yığın ($b: 4 \to 16$, $4\times$):** Gürültü baskındır; ortalama almak $\operatorname{tr}(\boldsymbol{\Sigma})/b$ örnekleme varyansını keserek neredeyse sabit veri maliyetinde ($\approx 1.1\text{--}1.3\times E(4)$) **$\approx 3\times$ daha az adım** sağlar.

<!--en:43fbae7a-->
- **Büyük yığın ($b: 64 \to 256$, $4\times$):** Eğrilik baskındır; mini yığın gradyanları zaten $\nabla f$ ile eşleştiğinden veri ve FLOP maliyetini ikiye katlarken yalnızca **$\approx 2\times$ daha az adım** sağlar.

<!--en:96eb71f5-->
- **Dirsek noktası ($b_{\text{crit}} \approx b_{\text{noise}}$):** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ gradyan gürültü ölçeğiyle belirlenir (McCandlish vd., 2018).

<!--en:263794ad-->
::: {.slide title="Sinyal Gücü, Gürültü Gücü ve Gradyan Gürültü Ölçeği"}

<!--en:797916de-->
[Bir Mini Yığının Sinyal-Gürültü Oranı]{.kicker}

<!--en:4195f4ab-->
- **Beklenen norm karesi ayrışımı:**
  $$\mathbb{E}\big[\|\hat{\mathbf{g}}_b\|^2\big] = \underbrace{\|\nabla f\|^2}_{\text{Signal power}} + \underbrace{\frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}}_{\text{Noise power}}$$

<!--en:fe05393a-->
- **Basit gradyan gürültü ölçeği:** Gürültü gücünün sinyal gücüne eşit olduğu yığın boyutu:
  $$b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$$

<!--en:743d8572-->
- $b \ll b_{\text{noise}}$ için $\hat{\mathbf{g}}_b$ çoğunlukla örnekleme gürültüsüdür; $b \gg b_{\text{noise}}$ için $\hat{\mathbf{g}}_b \approx \nabla f$ olur.

<!--en:07aa677e-->
::: {.slide title="Tam Geçiş Gerektirmeyen İki Yığınlı b_noise Tahmin Edicisi"}

<!--en:027e1295-->
[Çevrim İçi Gürültü Ölçeği Tahmini]{.kicker}

<!--en:19b86129-->
- $\|\nabla f\|^2$ büyüklüğünü doğrudan hesaplamak veri kümesi üzerinde tam bir geçiş gerektirirdi.

<!--en:754f274c-->
- Bunun yerine $b_{\text{s}} < b_{\text{l}}$ olan iki mini yığın boyutunda $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$ ortalama gradyan norm karesini ölçün ve $N_b = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$ biçimindeki $2 \times 2$ doğrusal sistemi çözün:
  $$\operatorname{tr}\boldsymbol{\Sigma} \approx \frac{N_{b_{\text{s}}} - N_{b_{\text{l}}}}{1/b_{\text{s}} - 1/b_{\text{l}}}$$

<!--en:add7615f-->
- Buradan sinyal normu $\|\nabla f\|^2 \approx \frac{b_{\text{l}} N_{b_{\text{l}}} - b_{\text{s}} N_{b_{\text{s}}}}{b_{\text{l}} - b_{\text{s}}}$ olur. Örneğin $N_{16} = 0.50$ ve $N_{2048} = 0.103$ ise $\operatorname{tr}\boldsymbol{\Sigma} \approx 6.4$, $\|\nabla f\|^2 \approx 0.10$ ve $b_{\text{noise}} \approx 64$ bulunur.

<!--en:713ef73f-->
::: {.slide title="TinyLM Üzerinde Eğitim Boyunca b_noise Nasıl Büyür?"}

<!--en:1494161b-->
[Gürültü Ölçeğinin Dinamik Evrimi]{.kicker}

<!--en:cb84686c-->
- `TinyLM` üzerinde ($b_{\text{s}} = 8, b_{\text{l}} = 256$ dizi) $500$ Adam adımından ($\eta = 3 \times 10^{-3}$) önce ve sonra `noise_scale` ölçümü:
  - **İlkleme anında (0. adım):** $b_{\text{noise}} \approx 2$ dizi. Eğitilmemiş her pencere aynı küresel bayt sıklığı kaymasını talep ettiğinden tutarlı $\|\nabla f\|^2$ sinyali çok büyüktür.
  - **500 adım sonra:** $\|\nabla f\|^2$ düşerken diziler arası uyuşmazlık $\operatorname{tr}\boldsymbol{\Sigma}$ sürdüğünden $b_{\text{noise}}$ ölçeği **$>30\times$ büyüyerek $\sim 50\text{--}150$ diziye** çıkar.

<!--en:aa9de17e-->
::: {.slide title="Gürültü Altında En Uygun Adım Büyüklüğü ve Tek Adım İlerlemesi"}

<!--en:8d7a0212-->
[Gürültülü İniş Sınırı]{.kicker}

<!--en:0088a06a-->
- **Gürültülü $L$-düzgün iniş sınırı:**
  $$\mathbb{E}[f(\mathbf{x} - \eta\hat{\mathbf{g}}_b)] - f(\mathbf{x}) \le -\eta\|\nabla f\|^2 + \frac{L}{2}\eta^2\|\nabla f\|^2\Big(1 + \frac{b_{\text{noise}}}{b}\Big)$$

<!--en:622e330d-->
- **En uygun adım büyüklüğü ve tek adım düşüşü:**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)}, \quad \Delta f_{\text{opt}}(b) = \frac{\|\nabla f\|^2}{2L\,(1 + b_{\text{noise}}/b)}$$

<!--en:f02ba678-->
- $b = b_{\text{noise}}$ noktasında hem $\eta_{\text{opt}}$ hem de $\Delta f_{\text{opt}}$, tam yığın ($b \to \infty$) değerlerinin **tam yarısına** eşittir.

<!--en:f3a41488-->
::: {.slide title="Adım–Veri Pareto Sınırı ve Kritik Yığın Boyutu"}

<!--en:7bcf4b44-->
[Evrensel Ödünleşim Yasası]{.kicker}

<!--en:b548adb0-->
- **Adım sayısı $S(b)$ ve örnek sayısı $E(b) = b\,S(b)$ ($E_{\min} = b_{\text{crit}}S_{\min}$):**
  $$\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}, \qquad \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$$

<!--en:b8c8314d-->
- **Küçük yığın ($b = 0.1\,b_{\text{crit}}$):** $11\,S_{\min}$ adım, yalnızca $1.10\,E_{\min}$ veri.

<!--en:4d16c020-->
- **Kritik dirsek ($b = b_{\text{crit}}$):** Dengeli **$2\,S_{\min}$ adım ve $2\,E_{\min}$ veri**.

<!--en:13532b42-->
- **Aşırı büyük yığın ($b = 10\,b_{\text{crit}}$):** $b_{\text{crit}}$ noktasına kıyasla $5.5\times$ veri faturası ($11\,E_{\min}$) karşılığında $<50\%$ adım tasarrufu sağlar.

<!--en:cfd6e915-->
::: {.slide title="SGD Neden b_crit Altında Doğrusal Öğrenme Oranı Ölçeklemesi (η ∝ b) Kullanır?"}

<!--en:7a9e2359-->
[Normalleştirilmemiş Optimize Ediciler İçin Doğrusal Ölçekleme Kuralı]{.kicker}

<!--en:59405d5a-->
- **Küçük yığın limiti ($b \ll b_{\text{noise}}$):**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)} \approx \frac{b}{L\,b_{\text{noise}}} \implies \eta(b) = \frac{b}{b_0}\eta_0$$

<!--en:31a689fa-->
- **Yörünge ve gürültü tabanı eşdeğerliği (Goyal vd., 2017):** $(\eta_0, b_0)$ ayarındaki $k = b/b_0$ küçük adım, $\eta/b$ oranını (ve $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ aşırı kaybını) sabit tutarken $(k\eta_0, kb_0)$ ayarındaki tek bir adıma eşittir.

<!--en:f36d7d5d-->
- **$b_{\text{crit}}$ sonrasında doyum:** $b \gg b_{\text{crit}}$ için $\eta_{\text{opt}} \to 1/L$ olur; $b_{\text{crit}}$ ötesinde doğrusal ölçekleme $\eta < 2/L$ kararlılık koşulunu ihlal eder.

<!--en:75643f1f-->
::: {.slide title="Adam Neden b_crit Altında Karekök Ölçeklemesi (η ∝ √b) Kullanır?"}

<!--en:03b6e839-->
[Uyarlamalı Optimize Ediciler İçin Karekök Ölçekleme Kuralı]{.kicker}

<!--en:d2a0edf1-->
**Adam / AdamW** gürültü baskın rejimde doğrusal ölçekleme yerine neden $\eta(b) = \sqrt{b/b_0}\,\eta_0$ **karekök ölçeklemesine** ihtiyaç duyar (Malladi vd., 2022)?

<!--en:253ba539-->
- Mini yığın gradyanı $\frac{\sigma}{\sqrt{b}} \gg |\bar{g}|$ koşuluyla $\bar{g}$ gerçek ortalamasına ve $z\,\frac{\sigma}{\sqrt{b}}$ örnekleme gürültüsüne ($z \sim \mathcal{N}(0, 1)$) sahip bir koordinatı ele alalım.

<!--en:d16b6c14-->
- **Adam'ın paydası zaten $\sqrt{b}$ ile ölçeklenir:** $\sqrt{\hat{v}_t} \approx \sqrt{\bar{g}^2 + \sigma^2/b} \approx \frac{\sigma}{\sqrt{b}}$ olduğundan $\sqrt{\hat{v}_t}$ değerine bölmek sinyal sürüklenmesini kendiliğinden $\sqrt{b}$ çarpanıyla büyütür:
  $$\Delta x_t \approx -\eta\,\frac{\bar{g} + z\,\sigma/\sqrt{b}}{\sigma/\sqrt{b}} = \underbrace{-\eta\,\frac{\sqrt{b}}{\sigma}\,\bar{g}}_{\text{Deterministic drift}} \;-\; \underbrace{\eta\,z}_{\text{Unit-variance step noise}}$$

<!--en:d180120e-->
- **$k = b/b_0$ küçük adımı $1$ büyük adımda yakalamak:** $(\eta_0, b_0)$ ayarındaki $k$ küçük adım boyunca birikimli sürüklenme $k \cdot \eta_0\frac{\sqrt{b_0}}{\sigma}\bar{g}$ ve birikimli gürültü varyansı $k\,\eta_0^2$ olur. $b = k b_0$ yığın boyutundaki tek bir adım şu koşulda **hem** birikimli sürüklenmeyi **hem de** birikimli varyansı yakalar:
  $$\eta(b) = \sqrt{k}\,\eta_0 = \sqrt{\frac{b}{b_0}}\;\eta_0$$

<!--en:5ffde008-->
::: {.slide title="TinyLM Üzerinde Hedefe Ulaşma Adımlarının Deneysel Ölçeklemesi"}

<!--en:ea2b44d4-->
[Dil Modeli Taraması]{.kicker}

<!--en:5814ab3c-->
- `TinyLM` modelinin Adam ($\eta = 0.003\sqrt{b/64}$) ile $b \in \{4, 16, 64, 256\}$ dizileri boyunca $1.9$ nat doğrulama kaybına kadar eğitilmesi:
  - **$b = 4 \to 16$ ($4\times$):** Adım sayısı kesikli kusursuz ölçekleme doğrusunu ($S \propto 1/b$) yakından izleyerek yaklaşık **$3\times$** düşer ($\approx 4{,}000 \to 1{,}200$).
  - **$b = 64 \to 256$ ($4\times$):** $b$ değeri $b_{\text{crit}} \sim 100$ eşiğini geçerken adım sayısı yalnızca yaklaşık **$2\times$** düşer ($\approx 430 \to 215$) ve işlenen toplam dizi sayısı iki katına çıkar ($\approx 27{,}000 \to 55{,}000$).

<!--en:0946aceb-->
::: {.slide title="FashionCNN Üzerinde Hedefe Ulaşma Adımlarının Deneysel Ölçeklemesi"}

<!--en:e864ea36-->
[Görüntü Sınıflandırıcı Taraması]{.kicker}

<!--en:2a3e27f0-->
- `FashionCNN` modelinin Adam ile $b \in \{8, 32, 128, 512, 2048\}$ görüntüleri boyunca $0.35$ kayıp düzeyine kadar eğitilmesi:
  - **$b = 8 \to 32 \to 128$:** Yavaşça yükselen toplam örnek maliyetiyle ($\sim 19{,}000\text{--}32{,}000$ görüntü) doğrusala yakın adım azalmaları ($2{,}300\text{--}3{,}000$ adımdan yaklaşık $700$ ve ardından yaklaşık $240$ adıma).
  - **$b = 512 \to 2{,}048$ ($4\times$):** Veri faturasını neredeyse üçe katlayarak $163{,}840$ görüntüye çıkarırken adımların yalnızca yaklaşık üçte birinden tasarruf sağlar ($\approx 120 \to 80$).

<!--en:252d2a8d-->
::: {.slide title="1/b Cinsinden En Küçük Karelerle S_min ve b_crit Uydurma"}

<!--en:cafa72dc-->
[Kritik Yığın Boyutunu Çıkarma]{.kicker}

<!--en:353e1abf-->
- $S(b) = S_{\min}\!\left(1 + \frac{b_{\text{crit}}}{b}\right) = S_{\min} + (S_{\min}b_{\text{crit}})\frac{1}{b}$ bağıntısı $1/b$ cinsinden doğrusal olduğundan ağırlıklı doğrusal regresyon her iki asimptotu da doğrudan adım sayılarından çıkarır:
  - **Kesim noktası:** En düşük tam yığın adım tabanı $S_{\min}$.
  - **Eğim / kesim noktası:** Deneysel kritik yığın boyutu $b_{\text{crit}}$.

<!--en:af54f005-->
- Uydurulan değerler (`TinyLM` üzerinde $b_{\text{crit}} \sim 80\text{--}110$ dizi ve `FashionCNN` üzerinde $b_{\text{crit}} \sim 200\text{--}350$ görüntü), iki yığınlı $b_{\text{noise}}$ gradyan gürültü tahmin edicimizin büyüklük mertebesiyle eşleşir.

<!--en:8f8f847c-->
::: {.slide title="Evrensel Normalleştirilmiş Pareto Eğrisi Üzerine Çöküş"}

<!--en:0bdf4442-->
[Adım ve Örnek Sınırı]{.kicker}

<!--en:6714c7de-->
- $E_{\min} = b_{\text{crit}}S_{\min}$ olmak üzere $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}$ ile $\frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ arasında $b / b_{\text{crit}}$ oranını yok etmek mimariden bağımsız bir hiperbol verir:
  $$\left(\frac{E}{E_{\min}} - 1\right)\left(\frac{S}{S_{\min}} - 1\right) = 1$$

<!--en:242f807a-->
- `TinyLM` ve `FashionCNN` sonuçlarını uydurulan $(S_{\min}, E_{\min})$ değerleriyle yeniden ölçeklemek her iki modeli bu tek eğri üzerine çökertir:
  - **Sol üst kol ($b \ll b_{\text{crit}}$):** Veri açısından verimli ($E \approx E_{\min}$), çok sayıda ardışık adım.
  - **Dirsek ($b = b_{\text{crit}}$):** $(2E_{\min}, 2S_{\min})$.
  - **Sağ alt kol ($b \gg b_{\text{crit}}$):** Veri maliyeti patlarken adım sayısı doyuma ulaşır ($S \approx S_{\min}$).

<!--en:2f9104b8-->
::: {.slide title="SGD İçin Doğrusal Ölçekleme Kuralının (η ∝ b) Doğrulanması"}

<!--en:e4d53194-->
[FashionCNN Üzerinde Momentumlu SGD]{.kicker}

<!--en:dd7a785c-->
- $E = 12{,}800$ görüntülük ($1/5$ dönem) sabit bir veri bütçesinde momentumlu SGD'yi ($\beta = 0.9$) $b = 8$ ($1{,}600$ adım) ve $b = 64$ ($200$ adım) değerlerinde $2$ çarpanlı bir öğrenme oranı ızgarası üzerinde tarıyoruz:
  - Yığın boyutunu **$8\times$ ($8 \to 64$)** artırmak, U biçimli kayıp eğrisini ve en uygun öğrenme oranını sağa doğru **$4\text{--}8\times$** kaydırır ($0.0125 \to 0.05\text{--}0.10$).
  - Yığın boyutu $b = 64$ düzeyine geçerken $\eta$ oranını ölçeklemeden $0.0125$ değerinde bırakmak $200$ adımlık çalıştırmayı ciddi biçimde yetersiz bütçeli bırakır.

<!--en:4739626c-->
::: {.slide title="Adam İçin Karekök Kuralının (η ∝ √b) Doğrulanması"}

<!--en:83198386-->
[64× Yığın Artışı Boyunca FashionCNN Üzerinde Adam]{.kicker}

<!--en:362b9bed-->
- Aynı $12{,}800$ görüntülük bütçede Adam altında $13$ noktalı ve $2$ çarpanlı bir ızgara boyunca yığın boyutunu **$64\times$ ($b = 2 \to 128$)** artırıyoruz:
  - **Ölçekleme yok ($1\times$):** $b = 128$ değerinde $\eta$ oranı $4\text{--}8\times$ fazla küçük kalır ve kabaca $0.1$ nat kaybeder.
  - **Karekök kuralı ($\sqrt{64} = 8\times = 2^3$, $+3$ ızgara adımı):** Deneysel optimuma ($\eta = 0.0064$) veya bir ızgara adımı komşuluğuna yerleşir.
  - **Doğrusal kural ($64\times = 2^6$, $+6$ ızgara adımı):** Kararsız sağ duvara aşım yapar: kayıp üç seçenek arasında en kötüsüdür ve bu oranda ya da bir ızgara adımı üzerinde kayıp $\log 10 \approx 2.3$ düzeyinde kalarak ağın hiçbir şey öğrenmemesine yol açar.

<!--en:c8d6d134-->
::: {.slide title="Dinamik Yığın Boyutu Rampaları ve Uygulamalı Seçim Tarifi"}

<!--en:f3151170-->
[Mühendislik Kılavuzu]{.kicker}

<!--en:edf89931-->
- **Eğitim boyunca $b$ neden kademeli artırılır?** $b_{\text{noise}}$ değeri 0. adımdan eğitimin ortasına dek $10\text{--}100\times$ büyüyebildiğinden öncü büyük ölçekli çalıştırmalar $b$ değerini dinamik olarak artırır (örneğin Llama 3: $4\text{M} \to 16\text{M}$ belirteç).

<!--en:0ab6a809-->
- **Dört adımlı seçim protokolü:**
  1. GPU tensör çekirdekleri doyuma ulaşacak biçimde $b \ge b_{\text{sat}}$ seçin.
  2. $300\text{--}500$. adımlarda ısınma sonrası $b_{\text{noise}}$ değerini ölçün.
  3. Hesaplama sınırlıysa $b \lesssim 0.3\,b_{\text{crit}}$, duvar saati sınırlıysa $b \approx b_{\text{crit}}$ seçin.
  4. Doğrusal ısınmayla birlikte $\eta \propto b$ (SGD) veya $\eta \propto \sqrt{b}$ (AdamW) ölçeklemesi yapın.

<!--en:7427cffb-->
::: {.slide title="Kavram Kontrolü: İki Yığınlı Tahmin Edici ve Ölçekleme Kuralları"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:c6382487-->
Her yığın boyutu senaryosu için nicel öngörüyü hesaplayın:

<!--en:644e8189-->
1. **İki yığınlı tahmin edici:** $500$. adımda $b_{\text{s}} = 10$ ve $b_{\text{l}} = 100$ değerlerinde ortalama gradyan norm karelerini ölçmek $N_{10} = 1.0$ ve $N_{100} = 0.19$ sonuçlarını veriyor. $\operatorname{tr}\boldsymbol{\Sigma}$, $\|\nabla f\|^2$ ve $b_{\text{noise}}$ nedir?

<!--en:ce4492b4-->
2. **$b_{\text{crit}}$ yakınında GPU eklemek:** `TinyLM`, $b_{\text{crit}} = 100$ olan bir noktada $b = 64$ ve $\eta = 3 \times 10^{-3}$ ile AdamW kullanılarak eğitiliyor. İki GPU üzerinde yığın boyutunu $b = 128$ değerine ikiye katlarsanız karekök kuralı hangi öğrenme oranını önerir, $S(b)$ adım sayısı hangi çarpanla düşer ve $E(b)$ toplam verisi hangi çarpanla artar?

<!--en:3e4d835d-->
3. **Büyük $b$ değerinde ısınma neden zorunludur:** Eğitimin ortasında $b_{\text{crit}} = 256$ ise $\sqrt{256/16} = 4\times$ büyütülmüş öğrenme oranını neden ısınma olmadan $t = 1$ adımında doğrudan uygulayamayız?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:1fcd5d43-->
1. $\operatorname{tr}\boldsymbol{\Sigma} = \frac{1.0 - 0.19}{1/10 - 1/100} = \frac{0.81}{0.09} =$ **$9.0$**; $\|\nabla f\|^2 = 0.19 - \frac{9.0}{100} =$ **$0.10$** ve **$b_{\text{noise}} = \frac{9.0}{0.10} = 90$**.

<!--en:1f81038b-->
2. Karekök ölçeklemesi **$\eta = \sqrt{2} \times 3 \times 10^{-3} \approx 4.24 \times 10^{-3}$** değerini verir. Adım sayısı $\frac{1 + 100/64}{1 + 100/128} = \frac{2.5625}{1.78125} \approx$ **$1.44\times$** düşer (2 GPU üzerinde duvar saati süresinin $69\%$ kadarını alır); işlenen toplam veri ise $\frac{1 + 128/100}{1 + 64/100} = \frac{2.28}{1.64} \approx$ **$1.39\times$ ($+39\%$ veri)** artar.

<!--en:b41602a6-->
3. $t = 0$ adımında $b_{\text{noise}}(0) \approx 2 \ll 256$ olduğundan $b = 256$ başlangıçta eğrilik baskın rejimin ($b \gg b_{\text{noise}}(0)$) çok içindedir ve $4\times$ büyütülmüş bir öğrenme oranı başlangıç kararlılık tavanını aşar.

<!--en:c660a564-->
::: {.slide title="Özet: Gradyan Gürültü Ölçeği ve Kritik Yığın Boyutu"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:70ad3065-->
| Büyüklük / yasa | Matematiksel formül | Rejim / ölçekleme davranışı | Uygulamadaki karşılığı |

<!--en:0802a335-->
| **Mini yığın norm karesi** | $\mathbb{E}\|\hat{\mathbf{g}}_b\|^2 = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$ | Sinyal gücü $+\; 1/b$ gürültü gücü | $b_{\text{s}} < b_{\text{l}}$ olan iki yığın boyutundan $\operatorname{tr}\boldsymbol{\Sigma}$ ve $\|\nabla f\|^2$ tahminine olanak tanır |

<!--en:69e5acbb-->
| **Gradyan gürültü ölçeği** | $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$ | $\|\nabla f\|^2$ düştükçe eğitim sırasında $10\text{--}100\times$ büyüyebilir | Kritik yığın boyutu $b_{\text{crit}}$ için Hesse matrisinden bağımsız öngörücü |

<!--en:0110c915-->
| **Adım–veri Pareto eğrisi** | $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b},\; \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ | Evrensel $(E/E_{\min}-1)(S/S_{\min}-1) = 1$ hiperbolü | $b = b_{\text{crit}}$ noktasında $S = 2S_{\min}$ ve $E = 2E_{\min}$; $b_{\text{crit}}$ üzerinde azalan getiri |

<!--en:ed60f0a8-->
| **SGD öğrenme oranı ölçeklemesi** | $\eta(b) = \frac{b}{b_0}\,\eta_0$ ($b \ll b_{\text{crit}}$) | $b_{\text{crit}}$ noktasına dek doğrusal büyür, sonra $1/L$ düzeyinde doyar | Sabit $\eta/b$ gürültü tabanında $k$ küçük adımı $1$ büyük adımla eşleştirir |

<!--en:9dab49bd-->
| **AdamW öğrenme oranı ölçeklemesi** | $\eta(b) = \sqrt{\frac{b}{b_0}}\,\eta_0$ ($b \ll b_{\text{crit}}$) | $\sqrt{\hat{v}_t} \approx \sigma/\sqrt{b}$ paydası $\sqrt{b}$ sağladığından karekök büyüme | Küçük başlangıç $b_{\text{noise}}(0)$ değerini yönetmek için doğrusal ısınmayla (veya yığın rampasıyla) eşleştirin |
