<!--en:7cc9ced7-->
# Sınıflandırıcıların Ölçülmesi

<!--en:121a3d5c-->
Fashion-MNIST softmax regresyon modelimiz doğrulama görüntülerinin yaklaşık $83\%$ kadarını doğru sınıflandırır. Daha yüksek doğruluk her zaman daha iyi bir sınıflandırıcı anlamına mı gelir? Yalnızca her sınıf eşit derecede önemli olduğunda ve her hata türü birebir aynı maliyeti taşıdığında öyledir. Gerçek uygulamalarda üç günlük koşul bu bakışımı bozar:

<!--en:7a43f517-->
1. **Sınıf dengesizliği:** İlgilenilen pozitif sınıf nadir olduğunda (örneğin hastaların $1\%$ kadarında bir hastalık bulunduğunda veya işlemlerin $0.1\%$ kadarı dolandırıcılık olduğunda), her zaman çoğunluk sınıfını tahmin eden işe yaramaz bir sınıflandırıcı sıfır pozitif yakalarken $99\%$ veya $99.9\%$ doğruluk elde eder.

<!--en:d8351fee-->
2. **Bakışımsız hata maliyetleri:** Yaşamı tehdit eden bir hastalığı gözden kaçırmak (yanlış negatif), bir izleme testi istemekten (yanlış pozitif) katbekat daha maliyetlidir.

<!--en:a8597bfb-->
3. **Olasılık odaklı kararlar:** Sonraki aşamadaki karar kuralları doğrudan sayısal tahmin olasılıkları $\hat{\mathbf{y}}$ üzerinden hareket eder ve bunlar yalnızca sınıflandırıcı *kalibre edilmiş* ise güvenilirdir.

<!--en:14a27c94-->
Bu bölümde üçü için de metrikleri ve tanı araçlarını geliştiriyoruz: *kesinlik* ve *duyarlılık*, *maliyete duyarlı karar eşikleri*, *güvenilirlik diyagramları* ile *beklenen kalibrasyon hatası* (ECE) ve eğitim sonrası *sıcaklık ölçeklendirme*.

<!--en:a1da9ee3-->
## Doğruluğun Sınırları

<!--en:417aa5c5-->
### Sınıf Dengesizliği

<!--en:2bd57e26-->
Yaygınlığı $1\%$ olan bir hastalık için $100{,}000$ kişiyi taradığımızı varsayalım ($1{,}000$ hasta ve $99{,}000$ sağlıklı). Her test sonucunu göz ardı edip her zaman *sağlıklı* tahmininde bulunan önemsiz bir kural, tek bir hastayı bile saptamadan $99\%$ doğruluğa ulaşır. Şimdi bunu sağlıklı kişilerin $5\%$ kadarını yanlışlıkla işaretlerken hastaların $90\%$ kadarını saptayan gerçek bir tarama testiyle karşılaştırın:

<!--en:a1277acc-->
| | hasta | sağlıklı |

<!--en:604bf2a8-->
| **hasta tahmin edilen** | $900$ (TP) | $4{,}950$ (FP) |

<!--en:1ec73e35-->
| **sağlıklı tahmin edilen** | $100$ (FN) | $94{,}050$ (TN) |

<!--en:5177f649-->
Bu $2 \times 2$ ikili karışıklık matrisinde dört hücre; *doğru pozitifler* ($\textrm{TP} = 900$), *yanlış pozitifler* ($\textrm{FP} = 4{,}950$), *yanlış negatifler* ($\textrm{FN} = 100$) ve *doğru negatiflerdir* ($\textrm{TN} = 94{,}050$). Köşegeni toplamak $94{,}950 / 100{,}000 = 95\%$ doğruluk verir; dolayısıyla ham doğruluk, işe yaramaz "her zaman sağlıklı" kuralını ($99\%$) hayat kurtaran bir testin ($95\%$) önüne koyar.

<!--en:e532ec36-->
Özellikle pozitif sınıf üzerindeki başarımı değerlendirmek için iki oranı eşleştiririz: yakalanan gerçek pozitiflerin oranı olan *duyarlılık* (*doğru pozitif oranı* olarak da anılır) ve pozitif işaretlemelerin gerçekten pozitif olan kısmını ölçen *kesinlik* (*pozitif öngörü değeri*):

<!--en:7295cc2f-->
İlk sütunu yukarıdan aşağıya okumak $\textrm{recall} = 900 / 1{,}000 = 0.90$ değerini verir ("her zaman sağlıklı" kuralındaki $0$ değerine karşılık). İlk satırı soldan sağa okumak ise $\textrm{precision} = 900 / 5{,}850 \approx 0.15$ sonucunu verir: işaretlenen kişilerin yalnızca $15\%$ kadarı gerçekten hastadır; çünkü devasa sağlıklı çoğunluktan gelen $5\%$ yanlış alarm ($4{,}950$), $900$ doğru pozitiften sayıca fazladır (:numref:`subsec_probability_hiv_app` içindeki Bayes teoremi etkisi). İki aşamalı klinik taramada $15\%$ kesinlikle birlikte $90\%$ duyarlılık idealdir: ucuz ilk test neredeyse her hastayı yakalar ve kesin tanı koyucu izleme testine yalnızca işaretlenen $5{,}850$ hastayı gönderir.

<!--en:6e6fd21c-->
Testimizin içsel duyarlılığını ($0.90$) ve yanlış alarm oranını ($0.05$) sabit tutarken hastalık yaygınlığını $\{0.1\%, 1\%, 10\%, 50\%\}$ boyunca tarayalım:

<!--en:d197867b-->
Neyin değişip neyin sabit kaldığına dikkat edin: duyarlılık ve yanlış alarm oranı *yalnızca sınıflandırıcının* özellikleriyken, kesinlik büyük ölçüde *anakütle yaygınlığına* bağlıdır.

<!--en:95def482-->
### Bakışımsız Maliyetler

<!--en:ba3b1ab3-->
Hasta bir kişiyi gözden kaçırmanın maliyetinin $\kappa_{\textrm{FN}} = 100$, yanlış alarm maliyetinin ise $\kappa_{\textrm{FP}} = 1$ olduğunu (ve doğru kararların $0$ maliyet taşıdığını) varsayalım. Bu cezalarla ağırlıklandırıldığında "her zaman sağlıklı" kuralı kişi başına $100 \times 1{,}000 / 100{,}000 = 1.00$ beklenen maliyet doğururken, tarama testimiz kişi başına $(100 \times 100 + 1 \times 4{,}950) / 100{,}000 \approx 0.15$, yani yaklaşık yedi kat daha düşük maliyet çıkarır.

<!--en:fb21cc52-->
Daha genel olarak bir sınıflandırıcı bir birey için $p = P(\textrm{sick} \mid \mathbf{x})$ olasılığını tahmin ediyorsa, *sağlıklı* tahmini yapmanın beklenen maliyeti $p\,\kappa_{\textrm{FN}}$, *hasta* tahmini yapmanın beklenen maliyeti ise $(1 - p)\,\kappa_{\textrm{FP}}$ olur. *Hasta* tahmini yapmak şu koşul sağlandığı her durumda beklenen maliyeti en aza indirir:

<!--en:4be2540d-->
Eşit maliyetler ($\kappa_{\textrm{FN}} = \kappa_{\textrm{FP}}$) tanıdık $1/2$ eşiğini (argmax sınıflandırmasını) geri kazanır. Ancak $\kappa_{\textrm{FN}} = 100$ ve $\kappa_{\textrm{FP}} = 1$ olduğunda en uygun eşik $1/101 \approx 0.01$ değerine düşer: tahmin edilen $2\%$ düzeyindeki bir risk bile hastayı işaretlemeyi haklı kılar. Eşiği düşürmek kesinlik pahasına duyarlılığı yükseltir (maliyetler belirtilmediğinde uygulayıcılar bu ödünleşimi çoğunlukla kesinlik ve duyarlılığın harmonik ortalaması olan *F1 puanı* $= 2\,\textrm{precision}\cdot\textrm{recall}/(\textrm{precision} + \textrm{recall})$ ile özetler ya da ROC ve kesinlik–duyarlılık eğrileri aracılığıyla tüm eşikleri tarar; bkz. Alıştırma :exref:`ex_classification-roc-curves` ve :exref:`ex_classification-auc-ranking-probability`).

<!--en:fc7e81a1-->
## Kalibrasyon

<!--en:0901b61b-->
### Güvenilirlik Diyagramları

<!--en:9a6aa76c-->
:eqref:`eq_cost-threshold` gibi maliyete duyarlı karar kuralları doğrudan $p$ büyüklüğünün sayısal değeri üzerinden hareket eder; yani sınıflandırıcının *kalibre edilmiş* olmasına dayanır: sınıflandırıcının $\hat{p} \approx 0.80$ güven tahmin ettiği tüm örnekler arasında yaklaşık $80\%$ kadarı gerçekten doğru olmalıdır.

<!--en:7637c572-->
$q$ sınıflı bir problemde en olası sınıf kalibrasyonunu denetlemek için her doğrulama tahmininin *güvenini* $\hat{p}^{(i)} = \max_j \hat{y}^{(i)}_j$ ve doğruluk göstergesini $c^{(i)} = \mathbf{1}(\operatorname{argmax}_j \hat{y}^{(i)}_j = y^{(i)})$ kaydeder, örnekleri $[0, 0.1), [0.1, 0.2), \ldots, [0.9, 1.0]$ güven dilimlerine böler ve her dilimin ortalama güveni $\bar{p}_b$ ile ampirik doğruluğu $a_b$ değerini karşılaştırırız. $a_b$ değerini $\bar{p}_b$ değerine karşı çizmek bir *güvenilirlik diyagramı* verir (kusursuz kalibre edilmiş bir model $a_b = \bar{p}_b$ köşegeni boyunca uzanır) ve bunların örneklem ağırlıklı ortalama farkı *beklenen kalibrasyon hatasını* (ECE) tanımlar:

<!--en:f2496eb4-->
Özlü `SoftmaxRegression` modelimizi Fashion-MNIST üzerinde eğitelim, doğrulama logitleri `O` ile etiketleri `y` çıktısını toplayalım ve dilim başına güvenilirlik istatistiklerini, ECE değerini ve güvenilirlik diyagramını hesaplayalım:

<!--en:360c46ef-->
Her tahminin güvenini hesaplamak için NumPy içinde logitlere sayısal olarak kaydırılmış softmax (:numref:`sec_softmax_scratch`) uyguluyor ve satır başına en yüksek olasılığı alıyoruz.

<!--en:0fa013f2-->
Ardından `reliability(conf, correct, num_bins=10)`, `np.bincount` aracılığıyla doğrulama tahminlerini eşit genişlikli on güven dilimine gruplayarak dilim başına örnek sayılarını `n`, ortalama güvenleri `mean_conf`, ampirik doğrulukları `acc` ve örneklem ağırlıklı `ece` değerini döndürür:

<!--en:8dd1aa37-->
Küçük örneklemli gürültülü oranların eğriyi bozmaması için en az $100$ tahmin içeren iyi dolu dilimlere süzme yaparak (`used = n >= 100`), ideal $y = x$ köşegeniyle birlikte `acc[used]` değerlerini `mean_conf[used]` değerlerine karşı çiziyoruz:

<!--en:568a4892-->
İyi dolu tüm dilimler boyunca ($n_b \geq 100$) ampirik doğruluk, sekiz yüzde puanı içinde ortalama güveni izler ve köşegenin biraz *üzerinde* yer alır ($0.03$ altında bir ECE için ortalama güven $\sim 81\%$ iken doğruluk $\sim 83\%$). Sıklıkla aşırı özgüvenli hale gelen aşırı parametreli derin ağların aksine, Fashion-MNIST üzerindeki sığ softmax regresyonu halihazırda iyi kalibre edilmiştir (hafifçe düşük güvenli).

<!--en:3b6a1d9b-->
### Sıcaklık Ölçekleme

<!--en:5d23e99b-->
Bir güvenilirlik diyagramı kalibrasyon bozukluğu ortaya koyduğunda *sıcaklık ölçekleme* :cite:`Guo.Pleiss.Sun.Weinberger.2017`, eğitim sonrasında tek parametreli bir düzeltme sunar: eğitilmiş ağırlıkları sabit tutun, logitleri skaler bir $T > 0$ sıcaklığına bölün (:numref:`sec_softmax`) ve ayrılmış bir doğrulama bölmesi üzerinde çapraz entropiyi en aza indirecek biçimde $T$ değerini uydurun. $T > 0$ değerine bölmek logit sıralamasını koruduğundan sıcaklık ölçekleme tek bir sınıf tahminini veya doğruluğu bile asla değiştirmez; yalnızca güveni yeniden ölçekler ($T > 1$ aşırı güveni sönümler; $T < 1$ düşük güveni keskinleştirir). Fashion-MNIST doğrulama kümemizin ilk yarısında $T$ değerini uyduralım ve ikinci yarısında ECE değerini denetleyelim:

<!--en:1fafa900-->
Hafifçe düşük güvenli güvenilirlik eğrimizle tutarlı biçimde, uydurulan sıcaklık $1$ değerinin hemen altında yer alır ($T \approx 0.9$) ve zaten çok küçük olan ECE değerini özünde değiştirmeden bırakır.

<!--en:30ac03ff-->
## Özet

<!--en:ac2f57c3-->
Ham doğruluk yalnızca sınıflar dengeli olduğunda ve tüm hatalar aynı maliyeti taşıdığında yeterli bir başarım ölçütüdür. Pozitif örnekler nadir olduğunda genel doğruluğa doğru negatifler baskın çıkar; bu yüzden pozitif algılamayı *duyarlılık* ($\textrm{TP}/(\textrm{TP}+\textrm{FN})$, sınıflandırıcının içsel bir özelliği) ve *kesinlik* ($\textrm{TP}/(\textrm{TP}+\textrm{FP})$, Bayes teoremi aracılığıyla anakütle yaygınlığıyla ölçeklenir) olarak ikiye ayırırız. Yanlış negatifler ve yanlış pozitifler eşit olmayan $\kappa_{\textrm{FN}}$ ve $\kappa_{\textrm{FP}}$ maliyetleri taşıdığında beklenen maliyet, tahmin edilen olasılıkların kalibre edilmiş olmasına dayanan bir kural olarak $p > \kappa_{\textrm{FP}}/(\kappa_{\textrm{FP}} + \kappa_{\textrm{FN}})$ sağlandığı her durumda pozitif tahmini yapılarak en aza indirilir. Güvenilirlik diyagramları ve beklenen kalibrasyon hatası bu uyumu denetler; ayrılmış veri üzerinde eğitim sonrası tek bir $T > 0$ sıcaklığı uydurmak ise doğruluğu değiştirmeden güveni yeniden ölçeklendirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:54de36c7-->
1. **En uygun kararlar ve reddetme.** Çok sınıflı bir problemde gerçek sınıf $j$ iken sınıf $i$ tahmini yapmanın maliyeti $\kappa_{ij}$ olsun ve $x$ girdisi verildiğinde sınıf $j$ olasılığı $p(j \mid x)$ ile gösterilsin.
    1. Sınıf $i$ tahmini yapmanın beklenen maliyetini maliyetler ve $p(j \mid x)$ cinsinden yazın ve en uygun $i$ seçimini yapan kuralı ifade edin. İki sınıf için bunun :eqref:`eq_cost-threshold` koşuluna indirgendiğini denetleyin.
    1. Doğru tahminin maliyeti $0$, yanlış tahminin maliyeti $\lambda_s$ olsun ve sınıflandırıcının tahmin yürütmek yerine sabit bir $\lambda_r < \lambda_s$ maliyetiyle *çekimser kalmasına* izin verin. Üzerinde tahmin yürütmenin çekimser kalmayı yendiği en olası sınıf olasılığı eşiğini türetin.
    1. Tıbbi tanıda bir uzmana başvurmak yanlış tanıya kıyasla ucuzdur; örneğin $\lambda_r/\lambda_s = 0.05$ olsun. Eşiği hesaplayın ve sınıflandırıcının $0.9$ güven düzeyindeki bir tahminle ne yapması gerektiğini belirtin. Ardından $p(y \mid x)$ dağılımının tamamını raporlamanın hekime hem tahmin yürütmekten hem de çekimser kalmaktan daha iyi hizmet ettiği bir durumu betimleyin.

    *Kevin Murphy, [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html), Alıştırma 5.1'den uyarlanmıştır.*

<!--en:172e14ac-->
1. **Sınıf ağırlıklı kayıp.** :numref:`subsec_beyond-accuracy` içindeki tarama örneğinde hasta bir kişiyi kaçırmak yanlış alarmdan çok daha maliyetlidir. Her bir $j$ sınıfına $w_j > 0$ ağırlığı verin ve $f$ modelini sınıf ağırlıklı ortalama kayıp üzerinde eğitin:

   $$\frac{1}{n} \sum_{i=1}^n w_{y^{(i)}}\, l\big(f(\mathbf{x}^{(i)}), y^{(i)}\big),$$

   burada $l$ çapraz entropi kaybı ve $y^{(i)}$ ise $i$ örneğinin sınıfıdır; böylece $j$ sınıfındaki her örnek $w_j$ kez sayılır.
    1. Eğitim örneklerinin $p(y)$ sınıf önsel olasılığı ve $p(\mathbf{x} \mid y)$ sınıf koşullu yoğunluklarıyla çekildiğini varsayın. Beklenen sınıf ağırlıklı kaybın, aynı sınıf koşullu yoğunluklara ve $w_y\, p(y)$ ile orantılı sınıf önsel olasılığına sahip dağılım altındaki beklenen ağırlıksız kayıpla orantılı olduğunu gösterin. Kayıp yerine eğitim verisinde aynı etkiyi yaratan değişikliği adlandırın.
    1. Sınıf olasılıkları $p(j \mid \mathbf{x})$ olan bir $\mathbf{x}$ girdisini sabitleyin ve modelin herhangi bir $\hat{\mathbf{y}}$ dağılımını çıktı olarak verebildiğini varsayın. Beklenen ağırlıklı kayıp
       $$-\sum_j w_j\, p(j \mid \mathbf{x}) \log \hat{y}_j$$
       ifadesinin $\hat{y}_j \propto w_j\, p(j \mid \mathbf{x})$ ile en aza indirildiğini gösterin.
    1. Sağlıklı ve hasta olmak üzere iki sınıf için bu $\hat{\mathbf{y}}$ çıktısının $\arg\max$ değerinin hasta olduğu $p(\textrm{sick} \mid \mathbf{x})$ eşiğini bulun ve eşik :eqref:`eq_cost-threshold` değerine eşit olacak biçimde ağırlıkları seçin. $w_\textrm{sick} > w_\textrm{healthy}$ seçmenin neden duyarlılığı yükselttiğini ve yanlış pozitif sayısına ne yaptığını açıklayın.

<!--en:eacb1094-->
1. **Kalibrasyon ve kullanışlılık.** On sınıflı bir problemde her sınıfta eşit sayıda örnek bulunuyor.
    1. Bir sınıflandırıcı girdisini göz ardı ederek her sınıf için $0.1$ olasılığını çıktı olarak veriyor ve eşitlikleri rastgele bozuyor. Kalibre edilmiş olduğunu gösterin ve doğruluğunu hesaplayın.
    1. Başka bir sınıflandırıcı örneklerin %95'inde haklıdır ve her zaman $1$ güven bildirir. Güvenilirlik diyagramını çizin ve beklenen kalibrasyon hatasını hesaplayın.
    1. Kalibrasyon ile doğruluğun neden farklı şeyleri ölçtüğünü ve bir karar :eqref:`eq_cost-threshold` eşiğini kullandığında neden birinin diğerinin yerini alamayacağını açıklayın.

<!--en:c44b4167-->
1. [code] **ROC eğrileri.** Pozitif sınıf için $s \in (0, 1)$ puanı üreten ikili bir sınıflandırıcı yalnızca $\frac{1}{2}$ noktasında değil herhangi bir $\tau \in [0, 1]$ noktasında eşiklenebilir: $s > \tau$ olduğunda pozitif tahmin edin. *Alıcı işletim karakteristiği* (ROC) eğrisi, $\tau$ değeri $1$ düzeyinden $0$ düzeyine doğru taranırken doğru pozitif oranını (duyarlılığı) yanlış pozitif oranı $\textrm{FP}/(\textrm{FP}+\textrm{TN})$ değerine karşı çizer. $\sigma(z) = 1/(1 + \exp(-z))$ sigmoid olmak üzere pozitifler için $z \sim \mathcal{N}(\mu, 1)$ ve negatifler için $z \sim \mathcal{N}(0, 1)$ dağılımından gelen $s = \sigma(z)$ puanlarıyla $1000$ pozitif ve $1000$ negatif örnek benzetimi yapın.
    1. $\mu \in \{0, 1, 2\}$ için ROC eğrisini hesaplayıp çizin ve $\tau = 1$ ile $\tau = 0$ uç noktalarının grafikteki hangi noktaları verdiğini belirtin.
    1. Puanları etiketlerden bağımsız olan bir sınıflandırıcının beklenti olarak köşegeni çizdiğini gösterin.
    1. $\mu = 2$ için $\tau$ taranırken duyarlılığa karşı kesinliği gösteren *kesinlik-duyarlılık eğrisini*, bir kez eşit sayıda pozitif ve negatif örnekle, bir kez de pozitifler örneklerin %1'ini oluşturacak biçimde (1000 negatifi koruyup 10 pozitif çekin ya da yeniden ağırlıklandırın) çizin. Yaygınlık değiştiğinde kesinlik-duyarlılık eğrisi düşerken ROC eğrisinin neden değişmediğini ve ikisinden hangisinin bu bölümdeki tarama testini daha iyi betimlediğini açıklayın.
   :exlabel:`ex_classification-roc-curves`

<!--en:12f1181f-->
1. [code] **Sıralama olasılığı olarak AUC.** ● Bu problem :exref:`ex_classification-roc-curves` problemindeki ROC eğrilerini ve benzetim puanlarını kullanır.
    1. Hiçbir iki puan berabere kalmadığında ROC eğrisinin altında kalan alanın, rastgele seçilen pozitif bir örneğin rastgele seçilen negatif bir örnekten daha yüksek puan alma olasılığına eşit olduğunu gösterin; bu özellik onu sıralama kalitesinin eşiksiz bir özeti yapar.
    1. Benzetim puanları için bu olasılığı kapalı biçimde hesaplayın ve eğrilerin her birinin altındaki yamuk alanıyla karşılaştırın.
    1. ROC eğrisini ve AUC ölçütünü, $a$ pozitif sınıf ve puan iki logitin farkının sigmoidi olan $s = \sigma(o_a - o_b)$ olmak üzere iki sınıf $a$ ve $b$ doğrulama görüntüleri üzerinde eğitilmiş softmax regresyonuna uygulayın: spor ayakkabı ile sandalet ve gömlek ile tişört. İki AUC değerinin sıralamasını aynı çiftler için :numref:`sec_softmax_scratch` içindeki $\mathbf{C}$ karışıklık matrisinin elemanlarıyla karşılaştırın ve iki tanı ölçütünün neden aynı sonucu vermek zorunda olmadığını açıklayın.
   :exlabel:`ex_classification-auc-ranking-probability`

<!--en:a409f106-->
1. [code] **Sıcaklık ölçekleme.** Metin, doğrulama görüntülerinin ilk yarısı üzerinde $T$ değerini uydurur.
    1. Ölçekleme öncesinde ve sonrasında ikinci yarının güvenilirlik diyagramlarını çizin ve doğruluğun değişmediğini gösterin.
    1. Bunun yerine $T$ değerini eğitim görüntüleri üzerinde uydurun ve metindeki $T$ değeriyle karşılaştırın. Uydurma işleminin neden modelin üzerinde eğitilmediği verileri kullanması gerektiğini açıklayın.
    1. Ölçeklendirilmemiş modelin beklenen kalibrasyon hatasını 5, 10 ve 20 dilimle hesaplayın. Elde edilen sayı dilimlemeye ne ölçüde bağlıdır?

<!--en:9e600c28-->
[Tartışmalar](https://d2l.discourse.group/t/6808)

<!--en:a3a9a641-->
[Tartışmalar](https://d2l.discourse.group/t/6809)

<!--en:b6d8a399-->
[Tartışmalar](https://d2l.discourse.group/t/6810)

<!--en:9edc49e3-->
[Tartışmalar](https://d2l.discourse.group/t/17981)

<!--en:e439b3a5-->
Sınıflandırıcıların Ölçülmesi: Kesinlik, Duyarlılık, Maliyetler ve Kalibrasyon<br>**sınıf dengesizliği · duyarlılık ve kesinlik · Bayes yaygınlık etkisi · maliyete duyarlı eşikler · güvenilirlik diyagramları · ECE · sıcaklık ölçeklendirme**

<!--en:c21a7ab4-->
::: {.slide title="Daha Yüksek Doğruluk Ne Zaman Daha Kötü Sınıflandırıcı Demektir?"}

<!--en:62a3c34a-->
[Ham Doğruluğun Sınırları]{.kicker}

<!--en:2dc8e637-->
Fashion-MNIST sınıflandırıcımız her hatanın aynı maliyeti taşıdığı dengeli $10$ sınıf üzerinde $\sim 83\%$ doğruluğa ulaştı. Üç koşul bu bakışımı bozar:

<!--en:7f2be955-->
- **Şiddetli sınıf dengesizliği:** $1\%$ hastalık yaygınlığı altında her zaman *sağlıklı* tahmini yapmak **sıfır** pozitif olgu saptarken $99\%$ doğruluk puanı alır.

<!--en:b5c7af0a-->
- **Bakışımsız hata maliyetleri:** Bir hastalığı kaçırmak ($\mathrm{FN}$), doğrulayıcı bir test istemekten ($\mathrm{FP}$) çok daha maliyetlidir.

<!--en:f5adff1c-->
- **Olasılık odaklı kararlar:** Eşik kuralları doğrudan $\hat{p} = P(y \mid \mathbf{x})$ üzerinden hareket eder ve tahmin edilen güven değerlerinin ampirik doğrulukla eşleşmesini gerektirir.

<!--en:66b01190-->
::: {.slide title="Sınıf Dengesizliği Altında İkili Karışıklık Matrisi"}

<!--en:4b57af78-->
[%1 Hastalık Yaygınlığı Karşılaştırma Ölçütü]{.kicker}

<!--en:38dd4b89-->
$1\%$ yaygınlıkta $100{,}000$ kişiyi ($1{,}000$ hasta, $99{,}000$ sağlıklı), hastaların $90\%$ kadarını saptayan ($\mathrm{TP}=900, \mathrm{FN}=100$) ve sağlıklı kişilerin $5\%$ kadarını yanlışlıkla işaretleyen ($\mathrm{FP}=4{,}950, \mathrm{TN}=94{,}050$) bir testle tarama:

<!--en:90f3dd51-->
- **Doğruluk paradoksu:** Köşegeni toplamak $(900 + 94{,}050) / 100{,}000 = 94.95\%$ doğruluk verir; dolayısıyla ham doğruluk, işe yaramaz *"her zaman sağlıklı"* kuralını ($99.0\%$) hastaların $90\%$ kadarını yakalayan testin önüne koyar.

<!--en:2a0dba2f-->
- **Doğruluk neden başarısız olur:** Doğru negatifler ($\mathrm{TN} = 94{,}050$) paydayı boğarken $1{,}000$ hasta en fazla $1\%$ katkıda bulunur.

<!--en:8780283e-->
::: {.slide title="Pozitif Algılamayı Yalıtma: Duyarlılık ve Kesinlik"}

<!--en:c641e01c-->
[Sütun ve Satır Oranları]{.kicker}

<!--en:5c68dd5e-->
$\mathrm{TN}$ sayısının gölgesinde kalmadan pozitif algılamayı değerlendirmek için birbirini tamamlayan iki oran eşleştirilir:

<!--en:7da917ce-->
- **Duyarlılık ($900/1{,}000 = 0.90$):** Gerçekten hasta olanların yakalanma oranı (*"her zaman sağlıklı"* için $0.00$ karşısında).

<!--en:67d72881-->
- **Kesinlik ($900/5{,}850 \approx 0.154$):** Pozitif işaretlemelerin gerçekten hasta olan kısmı; toplumun yalnızca $5.85\%$ kadarını doğrulayıcı teste gönderir.

<!--en:af5f1a62-->
::: {.slide title="Kesinlik Anakütle Yaygınlığıyla Nasıl Ölçeklenir?"}

<!--en:333579bb-->
[Sınıflandırıcı Değerlendirmesinde Bayes Teoremi]{.kicker}

<!--en:7f7cf0ff-->
İçsel duyarlılığı ($0.90$) ve yanlış alarm oranını ($\mathrm{FPR} = 0.05$) sabit tutarken hastalık yaygınlığı $\pi = P(\text{sick})$ değerini tarama:

<!--en:59c56994-->
::: {.slide title="Kesinlik Bayes Kuralı Üzerinden Yaygınlığa Bağlıdır"}

<!--en:333579bb-2-->
[Sınıflandırıcı Değerlendirmesinde Bayes Teoremi]{.kicker}

<!--en:0450a6a6-->
- **İçsel ve yaygınlığa bağımlı büyüklükler:** Duyarlılık ve $\mathrm{FPR}$ *yalnızca sınıflandırıcıya* aitken, kesinlik
  $$P(\text{sick} \mid \text{flagged}) = \frac{\text{recall}\cdot\pi}{\text{recall}\cdot\pi + \mathrm{FPR}\cdot(1-\pi)}$$
  Bayes kuralı aracılığıyla anakütle yaygınlığı $\pi$ ile ölçeklenir.

<!--en:85831bb4-->
::: {.slide title="Bakışımsız Hata Maliyetleri ve Beklenen Risk"}

<!--en:cb88d5b6-->
[Maliyete Duyarlı Değerlendirme]{.kicker}

<!--en:3a866b7c-->
Yanlış negatifler ve yanlış pozitifler eşit olmayan $\kappa_{\mathrm{FN}}$ ve $\kappa_{\mathrm{FP}}$ cezaları taşıdığında sınıflandırıcıları **kişi başına beklenen maliyet** ile değerlendiririz:

<!--en:35b887c3-->
- **Sayısal karşılaştırma ($\kappa_{\mathrm{FN}} = 100,\; \kappa_{\mathrm{FP}} = 1$):**
  - *"Her zaman sağlıklı"* ($\mathrm{FN} = 1{,}000,\; \mathrm{FP} = 0$): kişi başına $1.00$ maliyet çıkarır.
  - *Tarama testi* ($\mathrm{FN} = 100,\; \mathrm{FP} = 4{,}950$): $4$ puan daha düşük doğruluğa rağmen kişi başına $0.1495$ maliyetle **$6.7\times$ daha düşük maliyet** sağlar.

<!--en:8e1b91e4-->
::: {.slide title="Bayes Anlamında En Uygun Karar Eşiğinin Türetilmesi"}

<!--en:076d49bb-->
[Olasılıklardan En Uygun Eylemlere]{.kicker}

<!--en:bbbca929-->
Kalibre edilmiş bir $p = P(\text{sick} \mid \mathbf{x})$ olasılığı verildiğinde, beklenti olarak *sağlıklı* tahmini $p\,\kappa_{\mathrm{FN}}$ maliyet doğururken *hasta* tahmini $(1 - p)\,\kappa_{\mathrm{FP}}$ maliyet doğurur:

<!--en:ea54bb2a-->
- **Eşit maliyetler ($\kappa_{\mathrm{FN}} = \kappa_{\mathrm{FP}}$):** Standart $\tau^* = 1/2$ ($\operatorname{argmax}$) kuralını geri kazanır.

<!--en:49482fe1-->
- **100:1 maliyet oranı:** Eşiği $\tau^* = 1/101 \approx 0.01$ değerine düşürür; böylece tahmin edilen $2\%$ risk bile işaretlemeyi gerektirir.

<!--en:43f709e7-->
::: {.slide title="Eşik Ödünleşimleri: Kesinlik, Duyarlılık, F1 ve ROC"}

<!--en:c13417d3-->
[Karar Eşiğini Tarama]{.kicker}

<!--en:e9f2b293-->
Karar eşiği $\tau \in [0, 1]$ değerini değiştirmek, duyarlılığı doğrudan kesinlik ve yanlış alarmlarla ödünleştirir:

<!--en:591bc0a4-->
- **$\tau$ değerini düşürme ($\tau \downarrow$):** **Kesinliği azaltırken** ($\mathrm{FP} \uparrow$) monoton olarak **duyarlılığı artırır** ($\mathrm{TP} \uparrow$).

<!--en:73bcfe64-->
- **F1 puanı:** Kesinlik veya duyarlılıktan herhangi biri küçük olduğunda küçük değer alan $\mathrm{F1} = \frac{2\,\mathrm{precision}\cdot\mathrm{recall}}{\mathrm{precision} + \mathrm{recall}}$ harmonik ortalaması.

<!--en:1f622393-->
- **Eşiksiz eğriler:** **ROC** ($\mathrm{TPR}$ ile $\mathrm{FPR}$ karşılaştırması, yaygınlığa değişmez $\mathrm{AUC}$) ve **Kesinlik–Duyarlılık** ($1\%$ dengesizlik altında çok daha bilgilendiricidir).

<!--en:2c5195d4-->
::: {.slide title="Bir Sınıflandırıcının Kalibre Olması Ne Anlama Gelir?"}

<!--en:6537ad3b-->
[Güvenilir Olasılık Tahminleri]{.kicker}

<!--en:a4dd37e4-->
$q$ sınıflı bir sınıflandırıcı için her tahminin **güvenini** ve **doğruluğunu** tanımlayın:

<!--en:a9c4539b-->
- **En olası sınıf kalibrasyonu:** Modelin $\hat{p} \approx \alpha$ güven bildirdiği örnekler arasında ampirik doğruluk $P(c = 1 \mid \hat{p} = \alpha) = \alpha$ koşulunu sağlar.

<!--en:35cce9da-->
- **Doğruluğa diklik:** Dengeli $10$ sınıf üzerinde düzgün $(0.1, \ldots, 0.1)$ tahmin etmek kusursuz biçimde kalibredir ($0.10$ güvende $10\%$ doğruluk) ancak hiçbir bilgi taşımaz.

<!--en:727e01a7-->
::: {.slide title="Güvenilirlik Dilimleri ve Beklenen Kalibrasyon Hatası (ECE)"}

<!--en:75da51a1-->
[Kalibrasyon Bozukluğunu Nicelleştirme]{.kicker}

<!--en:562bb15b-->
$[0, 1]$ aralığını $B = 10$ adet $I_b = [\frac{b-1}{B}, \frac{b}{B})$ güven dilimine bölün ve her dilimin ortalama güveni $\bar{p}_b$ ile ampirik doğruluğu $a_b$ değerini karşılaştırın:

<!--en:5d769cde-->
- **Boş alt dilimler:** Güvercin yuvası ilkesi uyarınca $\max_j \hat{y}_j \ge 1/10$ olduğundan $[0, 0.1)$ diliminde her zaman $n_1 = 0$ olur.

<!--en:7c3b4d31-->
::: {.slide title="Güvenilirlik Dilimlerinin ve ECE Değerinin Hesaplanması"}

<!--en:75da51a1-2-->
[Kalibrasyon Bozukluğunu Nicelleştirme]{.kicker}

<!--en:ab55c32d-->
::: {.slide title="Softmax Regresyonunun Kalibrasyonunu Denetleme"}

<!--en:9383ef3c-->
[Fashion-MNIST Üzerinde Dilim Başına Güvenilirlik Tablosu]{.kicker}

<!--en:59705f61-->
$10{,}000$ Fashion-MNIST doğrulama tahmini boyunca `reliability(conf, correct)` hesaplaması:

<!--en:2eea5ac8-->
::: {.slide title="Dilim Başına Güvenilirlik Tablosunu Okuma"}

<!--en:9383ef3c-2-->
[Fashion-MNIST Üzerinde Dilim Başına Güvenilirlik Tablosu]{.kicker}

<!--en:b33beed6-->
- **Dilim sayılarını yorumlama:** $[0.4, 0.5)$ ile $[0.9, 1.0]$ arasındaki dilimler boyunca (tahminlerin yaklaşık $97\%$ kadarı) ampirik doğruluk, yaklaşık $6$ yüzde puanı içinde ortalama güvenle eşleşerek genel $\mathrm{ECE} < 0.03$ sonucunu verir.

<!--en:13df292b-->
::: {.slide title="Güvenilirlik Diyagramını Görselleştirme"}

<!--en:3ba326c5-->
[Aşırı Güven ve Düşük Güven]{.kicker}

<!--en:3dfc2f94-->
- **Güvenilirlik diyagramı:** $n_b \ge 100$ olan tüm dilimler için $a_b$ değerini $\bar{p}_b$ değerine karşı çizer.

<!--en:6b4db8e0-->
- **Köşegen referansı ($a_b = \bar{p}_b$):** Kusursuz kalibre edilmiş bir sınıflandırıcı noktalı köşegen üzerinde yer alır.

<!--en:2a0712af-->
- **Köşegenin üstü ve altı:** Köşegenin *üstündeki* noktalar **düşük güvenli** bir modeli ($a_b > \bar{p}_b$), *altındaki* noktalar ise **aşırı güvenli** bir modeli ($a_b < \bar{p}_b$) gösterir.

<!--en:817f3cb1-->
- **Sığ ve derin ağlar:** Doğrusal modelimiz köşegenin biraz üzerinde oturur (güven $\approx 81\%$ iken doğruluk $\approx 83\%$); derin ağlar ise tipik olarak köşegenin epey altına sarkar ($T > 1$ gerekir).

<!--en:ed540d09-->
::: {.slide title="Sıcaklık Ölçekleme ile Eğitim Sonrası Yeniden Kalibrasyon"}

<!--en:e1319a8c-->
[Tek Parametreli Dışbükey Kalibrasyon Düzeltmesi]{.kicker}

<!--en:7caab417-->
**Sıcaklık ölçeklendirme** (Guo vd., 2017) eğitilmiş ağırlıkları dondurur ve $\mathrm{softmax}(\mathbf{o} / T)$ doğrulama NLL değerini en aza indirmek için ayrılmış bir doğrulama bölmesi üzerinde tek bir $T > 0$ skaleri uydurur.

<!--en:98a62738-->
- **Neden ayrılmış veri ve sıfır doğruluk kaybı:** Doğrulama verisi üzerinde $T$ uydurmak genelleme marjlarını yansıtır ve $T > 0$ logit sıralamasını koruduğundan her sınıf tahmini ve genel doğruluk **%100 değişmeden** kalır.

<!--en:8c3d38a9-->
::: {.slide title="Ayrılmış Veri Üzerinde Sıcaklığın Uydurulması"}

<!--en:e1319a8c-2-->
[Tek Parametreli Dışbükey Kalibrasyon Düzeltmesi]{.kicker}

<!--en:65f6cbbe-->
::: {.slide title="Kavram Kontrolü: Tarama Kesinliği, Reddetme Seçeneği ve ECE"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:fa8481cd-->
Şu üç tanılama ve karar alma problemini çözün:

<!--en:d6457292-->
1. **Daha temiz tarama testi:** $1\%$ yaygınlıklı hastalık örneğimizde ($1{,}000$ hasta, $99{,}000$ sağlıklı), iyileştirilmiş bir testin $90\%$ duyarlılığı ($\mathrm{TP} = 900$) korurken sağlıklı kişilerdeki yanlış alarmları $5\%$ düzeyinden $1\%$ düzeyine indirdiğini varsayın. Yeni doğruluğu ve kesinliği nedir ve doğruluğu *"her zaman sağlıklı"* ($99.0\%$) kuralını geçer mi?

<!--en:6d0eab8e-->
2. **Çekimser kalma / uzmana yönlendirme (Alıştırma 1):** Doğru bir tanının $0$, yanlış bir tanının $\lambda_s = 100$ ve belirsiz bir olguyu insan uzmana yönlendirmenin $\lambda_r = 5$ maliyet taşıdığını varsayın. Otomatik sınıflandırıcı hangi en olası sınıf güveni $\hat{p}$ değerinin üzerinde çekimser kalmak yerine tanı koymalıdır?

<!--en:917f4e5b-->
3. **Sıcaklık kayması:** Hafifçe düşük güvenli Fashion-MNIST modelimizin tüm logitlerini $T = 2$ değerine bölersek doğrulama doğruluğuna ve ECE değerine ne olur?

<!--en:3ce78fc4-->
**Yanıtlar:** **(1)** $\mathrm{FP} = 0.01 \times 99{,}000 = 990$ ve $\mathrm{TN} = 98{,}010$ olur; bu da kesinlik $15.4\%$ değerinden $900 / (900 + 990) \approx 47.6\%$ düzeyine sıçrarken $(900 + 98{,}010)/100{,}000 = 98.91\%$ doğruluk verir (hâlâ $99.0\%$ altındadır). **(2)** Tahmin yürütmenin beklenen hata maliyeti $(1 - \hat{p})\lambda_s$ olur; $(1 - \hat{p})\lambda_s < \lambda_r$ $\iff$ $\hat{p} > 1 - \lambda_r/\lambda_s = 1 - 5/100 = 0.95$ olduğunda tahmin yürütmek çekimser kalmayı yener. **(3)** Doğruluk değişmez (logitlerin sırası korunur); buna karşılık $T = 2$ güven değerlerini $0.10$ yönüne doğru daha da aşağı iterek düşük güveni kötüleştirir ve ECE değerini artırır.

<!--en:7ea8b25c-->
::: {.slide title="Özet: Metrikler, Kararlar ve Kalibrasyon"}

<!--en:27de615d-->
[Temel Çıkarımlar]{.kicker}

<!--en:ff2d443b-->
| Tanı ölçütü / araç | Matematiksel tanım | Çözdüğü sorun |

<!--en:542b9593-->
| **Duyarlılık (TPR)** | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FN}) = P(\hat{y}=1 \mid y=1)$ | Yakalanan gerçek pozitiflerin oranı; sınıf yaygınlığına değişmezdir |

<!--en:049239ba-->
| **Kesinlik (PPV)** | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FP}) = P(y=1 \mid \hat{y}=1)$ | Pozitif işaretlemelerin gerçek olan oranı; Bayes kuralıyla yaygınlığa göre ölçeklenir |

<!--en:50b503c3-->
| **Bayes maliyet eşiği** | Yalnızca $p > \frac{\kappa_{\mathrm{FP}}}{\kappa_{\mathrm{FP}} + \kappa_{\mathrm{FN}}}$ ise pozitif tahmin et | Beklenen bakışımsız maliyeti en aza indirir ($\kappa_{\mathrm{FN}}=100, \kappa_{\mathrm{FP}}=1$ $\implies$ $\tau^* = 1/101$) |

<!--en:4a4c17d5-->
| **Güvenilirlik diyagramı ve ECE** | $\mathrm{ECE} = \sum_{b=1}^B \frac{n_b}{n}\big|a_b - \bar{p}_b\big|$ | Tahmin edilen güven $\bar{p}_b$ ile ampirik dilim doğruluğu $a_b$ uyumunu denetler |

<!--en:5abb9706-->
| **Sıcaklık ölçekleme** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o}/T),\; T^* = \operatorname{argmin}_T \mathrm{NLL}_{\mathrm{val}}(T)$ | Ayrılmış veri üzerinde 1B dışbükey eğitim sonrası yeniden kalibrasyon; doğruluğu asla değiştirmez |
