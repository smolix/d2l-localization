<!--en:5710f2e9-->
# Çizelgeler

<!--en:4abce262-->
Önceki bölümler boyunca $\eta$ öğrenme oranını eğitim süresince sabit tuttuk ve sabit bir adım büyüklüğünün neden en uygun seçim olmadığını iki kez gözlemledik. Mini yığın SGD altında (:numref:`sec_sgd`) sabit bir öğrenme oranı yinelemeyi $O(\eta\sigma^2 / \lambda)$ varyanslı durağan bir gürültü küresi içine hapseder: $\eta$ değerini yarıya indirmek gürültü tabanını yarıya indirir ama oraya ulaşmak için gereken geçiş adımlarını iki katına çıkarır. AdamW (:numref:`sec_adam`) ve Muon (:numref:`sec_muon`) gibi normalleştirilmiş optimize ediciler altında ise gradyan sıfıra yaklaşırken bile güncelleme büyüklüğü $O(\eta)$ mertebesinde kalır ve $\eta$ azaltılana dek yinelemenin bir minimuma yerleşmesini engeller.

<!--en:d8330be0-->
Modern eğitim tarifleri bu ödünleşimi $t = 0, \ldots, T-1$ adımları boyunca değişen bir $\eta_t$ **öğrenme oranı çizelgesiyle** çözer. Günümüzdeki hemen her çizelge iki aşamayı birleştirir: sıfırdan bir $\eta_0$ tepe öğrenme oranına çıkan başlangıç **ısınma** rampası ve ardından sıfıra doğru inen bir **azalma** aşaması. Bu bölümde önce gürültülü karesel vadi üzerinde öğrenme oranı azalmasını iki büyüklük cinsinden inceliyoruz: **birikimli öğrenme oranı bütçesi** $B_T = \sum_{t=0}^{T-1}\eta_t$ ve **bitiş öğrenme oranı** $\eta_T$. Ardından `TinyLM` üzerinde sabit, kosinüs ve ısınma–sabit–azalma (WSD) çizelgelerini karşılaştıracak, doğrusal ısınmanın yüksek tepe öğrenme oranlarında erken adım kararsızlığını neden önlediğini gösterecek ve sabit oranlı bir platodan kısa azalma aşamaları dallandırmanın birden fazla eğitim ufkunda rekabetçi kayıt noktaları ürettiğini ortaya koyacağız.

<!--en:3164e2fa-->
## Gürültülü Vadide Öğrenme Oranı Azalması

<!--en:a753909b-->
Zamanla değişen $\eta_t$ adım büyüklükleri altında $\lambda > 0$ eğriliğine ve $\sigma^2$ varyanslı sıfır ortalamalı $\xi_t$ gradyan gürültüsüne sahip karesel vadinin tek bir koordinatını ele alalım:

<!--en:189ec525-->
$t$ adım boyunca deterministik ortalama $\prod_{s < t}(1 - \eta_s\lambda) \approx e^{-\lambda B_t}$ çarpanıyla büzülür; burada

<!--en:479420d8-->
büyüklüğü **birikimli öğrenme oranı bütçesidir** ($t$. adıma kadar öğrenme oranı eğrisinin altında kalan alan). $\eta_t$ oranı $1/(\eta_t\lambda)$ yerel gevşeme penceresi boyunca yavaş değiştiği sürece varyans $\eta_t\sigma^2 / (2\lambda)$ anlık gürültü küresini izler ve ortalama kare hatası ayrışımını verir:

<!--en:43f5eb09-->
:eqref:`eq_scheduler-bias-noise` ile verilen ifade, $T$ adımlık sonlu ufuklu herhangi bir çizelge üzerindeki iki gereksinimi öne çıkarır:

<!--en:486172f7-->
1. **Yeterli birikimli $B_T$ bütçesi:** Toplam $B_T = \sum_{t=0}^{T-1}\eta_t$ bütçesi, en yatay yön boyunca $e^{-2\lambda_{\min} B_T} x_0^2$ başlangıç yanlılığının sönümlenip yok olmasını sağlayacak kadar büyük olmalıdır.

<!--en:37db9dbb-->
2. **Yeterli kalan bütçeyle küçük $\eta_T$ bitiş öğrenme oranı:** $\eta_T$ bitiş oranı sıfıra doğru yeterince yavaş azalmalıdır ki ara $s$ adımlarında eklenen gürültü kalan $R_s = \sum_{u=s}^{T-1}\eta_u \gtrsim 1/\lambda_{\min}$ bütçesiyle büzülebilsin.

<!--en:239590c3-->
Üç klasik parametrik çizelge ailesi parçalı sabit (basamaklı) azalma, üstel azalma ve polinomsal azalmadır:

<!--en:e01b7652-->
burada $\gamma \in (0, 1)$ azalma çarpanı, $\tau > 0$ zaman ölçeği ve $\alpha > 0$ üs değeridir. $T = 3{,}000$ adım boyunca $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ vadisi üzerinde $1{,}000$ bağımsız SGD çalıştırmasını simüle etmek, birikimli $B_T$ bütçesi ile $\eta_T$ bitiş oranının yakınsamayı nasıl yönettiğini ve aşırı hızlı üstel azalmanın gürültüyü neden dondurduğunu gösterir:

<!--en:4f317f74-->
Sabit oran ($\eta = 0.1$) kendi durağan gürültü küresinde ($0.25 + 0.016 \approx 0.27$) düzleşir. $\alpha = 1/2$ ($\eta_T \approx 0.036$) ve $\alpha = 1$ ($\eta_T \approx 0.0033$) üslü polinomsal azalma, :eqref:`eq_scheduler-bias-noise` tahminini sırasıyla $0.09\text{--}0.10$ ve $0.011\text{--}0.012$ düzeylerine kadar izler. Buna karşılık üstel azalma ($\gamma = 0.98$), $10^{-27}$ düzeyinde bir bitiş oranına ulaşmasına rağmen $0.12\text{--}0.13$ ortalama kare hatasında donup kalır: $s$. adımdan sonraki kalan bütçesi yalnızca $R_s \approx \eta_s / (1-\gamma) = 50\eta_s$ olduğundan, $\eta_s \lesssim 0.1$ ($R_s \lambda_1 \lesssim 1$) olduktan sonra eklenen gürültü bir daha hiç büzülemez ve geriye $(1-\gamma)\sigma^2 / (4\lambda_1^2) = 0.125$ büyüklüğünde donmuş bir varyans bırakır (Alıştırma :exref:`ex_scheduler-frozen-noise`).

<!--en:e3170ea4-->
## Bir Dil Modelinde Azalma Profilleri

<!--en:6259c3db-->
Sabit bir $T$ adım bütçesinde modern derin öğrenmeye iki azalma profili egemendir:

<!--en:45f3cabb-->
* **Kosinüs azalması** :cite:`Loshchilov.Hutter.2016`, $t = 0$ anındaki $\eta_0$ tepe oranından $t = T$ anındaki $\eta_T$ bitiş oranına yarım kosinüs dalgası boyunca iner:
  $$
  \eta_t = \eta_T + \frac{\eta_0 - \eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right).
  $$
  :eqlabel:`eq_scheduler-cosine`
  $\eta_T = 0$ olduğunda kosinüs azalması $B_T = \frac{1}{2}\eta_0 T$ birikimli bütçesine sahiptir (sabit $\eta_0$ oranının bütçesinin yarısı).

<!--en:0c893ccf-->
* **Sabit–sonra–azalma (geç doğrusal azalma)**, $\eta_0$ tepe oranını $t_{\text{decay}}$ adımına (burada $0.8\,T = 1{,}600$) kadar sabit tutar ve ardından eğitimin son $20\%$ dilimi boyunca doğrusal olarak $0$ değerine iner; böylece $\eta_T = 0$ değerinde biterken sabit oran bütçesinin $90\%$ kadarını ($B_T = 0.9\,\eta_0 T$) korur.

<!--en:5d67e08d-->
`TinyLM` üzerinde AdamW ($\lambda = 0$) ile sabit, kosinüs ve sabit–sonra–azalma çizelgelerini ($\eta_0 = 3 \times 10^{-3}, T = 2{,}000$) karşılaştırmak için önce `WikiText103` veri kümesini yüklüyor, ardından `tiny_lm(seed)` model kurucusunu ve `adamw(model, schedule)` çizelgeli optimize edici sarmalayıcısını tanımlıyoruz:

<!--en:a5249acd-->
Sonrasında `warmup` doğrusal rampa sarmalayıcısıyla birlikte `constant`, `cosine` ve `stable_decay` (`decay_start=1600` adımına dek $\eta_0$ değerini koruyup $T = 2{,}000$ noktasında doğrusal olarak sıfıra inen) çizelge fonksiyonlarını tanımlıyoruz:

<!--en:ad966520-->
Şimdi iki tohum üzerinden üç azalma profilinin her biri altında `TinyLM` modelini eğitiyor; birikimli $B_T$ bütçesiyle birlikte $1{,}500$. adımdaki (geç azalma başlamadan önce) ve $2{,}000$. adımdaki doğrulama kaybını kaydediyoruz:

<!--en:1cc804ed-->
$1{,}500$. adımda kosinüs azalması öndedir; çünkü öğrenme oranı şimdiden tepenin $15\%$ düzeyine düşerek yüksek frekanslı salınımı sönümler. Ancak $1{,}600$. ile $2{,}000$. adımlar arasında `stable_decay` çizelgesi $\eta_t \to 0$ doğrusal azaltımını uyguladığında kaybı keskin biçimde $\sim 0.10$ nat düşer; sabit çizelgenin $0.05\text{--}0.06$ nat altında ve birikimli yol bütçesinin yalnızca yarısına ($5.4$ karşısında $B_T = 3.0$) kullanan kosinüs azalmasının $\sim 0.05$ nat önünde tamamlanır. Öğrenme oranı azalması tamamlanmadan önce kayıt noktalarını karşılaştırmanın gerçek eğitim sonu sıralamasını tersine çevirebilir :cite:`Wen.Hall.Ma.ea.2025`.

<!--en:efe37dc7-->
## Öğrenme Oranı Isınması

<!--en:856a410f-->
Azalma aşaması eğitimin sonunda yinelemeyi durulturken **öğrenme oranı ısınması**, $\eta_t$ oranını $W$ adım boyunca (tipik olarak $T$ bütçesinin $1\%\text{--}5\%$ kadarı) $0$ değerinden $\eta_0$ değerine doğrusal olarak yükselterek açılış adımlarını kararlı kılar.

<!--en:97a923be-->
Isınmaya neden ihtiyaç duyulur? İlk olarak Adam altında (:numref:`sec_adam`) $1$. adım, henüz $\mathbf{m}_t$ momentum ortalaması ve $\mathbf{v}_t$ ikinci moment ortalaması çoklu yığın istatistiklerini biriktirmeden tek bir mini yığına dayanarak her koordinatı $\pm\eta_0$ kadar hareket ettirir. Başlangıç doğrusal ağırlık matrislerinin $\text{RMS}(\mathbf{W}_0) \approx 0.045$ değerine sahip olduğu `TinyLM` üzerinde $\eta_0 = 0.03$ ile yapılan soğuk bir başlangıç daha $1$. adımda her ağırlığı başlangıç büyüklüğünün $\sim 67\%$ kadarı değiştirerek ilklemeyi bozar ve çalıştırmanın $2.8$ nat dolayında takılı kalmasına yol açar. İkinci olarak :numref:`subsec_gd-edge-of-stability` içinde gösterildiği üzere $\eta_t$ oranını kademeli yükseltmek keskinlik tavanını aşamalı olarak indirir (gradyan inişi için $2/\eta_t$, Adam'da önkoşullanmış keskinlik üzerinde yaklaşık $38/\eta_t$) ve ağı tepe öğrenme oranına dayanabilecek düz bir bölgeye yönlendirir :cite:`Goyal.Dollar.Girshick.ea.2017,Kalra.Barkeshli.2024`.

<!--en:5d7ef394-->
$20$ adımlık doğrusal bir rampa (`warmup(peak, 20)`, $2{,}000$ adımlık çalıştırmanın yalnızca $1\%$ kadarı) eklemek başlangıçtaki göreli ağırlık değişimini yaklaşık $10\%$ ile sınırlar ve $\eta_0 = 0.03$ düzeyinde eğitimi kurtararak son doğrulama kaybını yaklaşık tam bir nat düşürür. Adım adım ağırlık değişimini ölçmek için `linear_weights` fonksiyonu `TinyLM` içindeki gömme dışı iki boyutlu ağırlık matrislerini çıkarır:

<!--en:e5bf3f66-->
$1, 5, 20,$ ve $100$. adımlarda $\|\Delta\mathbf{W}\|_{\text{RMS}} / \|\mathbf{W}\|_{\text{RMS}}$ oranını hesaplamak üzere `relative_change` fonksiyonunu kullanarak $2{,}000$ adım boyunca $\eta_0 = 0.03$ değerindeki soğuk başlangıcı $20$ adımlık doğrusal ısınmayla karşılaştırıyoruz:

<!--en:8b0d4a42-->
## Isınma–Sabit–Azalma (WSD) ve Kayıt Noktası Dallanması

<!--en:d22546de-->
:eqref:`eq_scheduler-cosine` kosinüs azalması daha $1$. adımdan önce toplam $T$ adım ufkunu sabitlemeyi gerektirir: ara kayıt noktaları hâlâ yüksek öğrenme oranlarındadır ve eğitimi $T$ ötesine uzatmak çizelgeyi yeniden başlatmayı veya eklemeyi zorunlu kılar. Kısa bir ısınmayı sabit bir tepe oran platosu ve kısa bir son azalmayla birleştirmek **ısınma–sabit–azalma** (WSD) çizelgesini verir :cite:`Hu.Tu.Han.ea.2024,Hagele.Bakouch.Kosson.ea.2024`.

<!--en:44746d67-->
Geometrik olarak :citet:`Wen.Li.Wang.ea.2024`, WSD yörüngesini bir **nehir vadisi** yüzeyiyle (:numref:`fig_opt_river_valley`) modeller: yüksek oranlı plato sırasında yineleme dik enine duvarlar arasında salınırken yatay boyuna nehir yatağı boyunca hızla aşağı ilerler; kısa son azalma ise (büyük $\lambda_{\text{steep}}$ eğriliğine sahip olduklarından yalnızca küçük bir $R \gtrsim 1/\lambda_{\text{steep}}$ kalan bütçesine ihtiyaç duyan) enine salınımları sönümler ve yinelemeyi doğrudan vadi tabanına indirir.

<!--en:a21ee9d1-->
![Isınma–sabit–azalma (WSD) çizelgesinin nehir vadisi geometrisi: yüksek sabit plato dik enine duvarlar arasında salınırken akış aşağı hızla ilerler, kısa bir azalma dalı ise hızla vadi tabanına yerleşir.](../img/mdl-opt-river-valley.svg)

<!--en:95837b38-->
### Platodan Dallanma

<!--en:925a34f3-->
Plato aşaması hedef $T$ ufkuna bağlı olmadığından tek bir kesintisiz plato çalıştırmasını sürdürüp herhangi bir kayıt noktasından kısa bir doğrusal soğuma ($250$ adım) **dallandırabiliriz**. Önce `branch(model, optimizer, schedule)` fonksiyonu bir soğuma `schedule` çizelgesi altında devam etmek üzere hem model ağırlıklarını hem de AdamW'nin $(\mathbf{m}_t, \mathbf{v}_t)$ moment tamponlarını kopyalar:

<!--en:f004487e-->
Şimdi `TinyLM` üzerinde $2{,}000$ adımlık sabit oranlı bir plato çalıştırıyor, $500, 1{,}000,$ ve $1{,}500$. adımlarda $250$ adımlık doğrusal azalma dalları çatallandırıyor ve $1{,}000 \to 1{,}250$. adım dalını sıfırdan planlanmış özel bir $1{,}250$ adımlık çalıştırmayla karşılaştırıyoruz:

<!--en:ae937b7c-->
Dallandırılan her soğuma doğrulama kaybını devam eden platonun keskin biçimde altına indirir ($1{,}250$. ve $1{,}750$. adımlarda $0.05\text{--}0.06$ nat); ayrıca $1{,}000 \to 1{,}250$. adım dalı sıfırdan planlanmış özel $1{,}250$ adımlık çalıştırmayla bire bir eşleşerek üç ayrı eğitim ufkunda tamamlanmış modelleri $3{,}750$ adım yerine toplam $2{,}250$ adımda üretir.

<!--en:30ac03ff-->
## Özet

<!--en:96185357-->
Bir $\eta_t$ öğrenme oranı çizelgesine, yinelemenin yatay yönler boyunca ne kadar yol alacağını belirleyen **birikimli öğrenme oranı bütçesi** $B_T = \sum_{t=0}^{T-1}\eta_t$ ile kalan $R_s \gtrsim 1/\lambda$ bütçesi önceki gürültüyü sönümleyecek kadar yavaş azaldığı sürece son gürültü tabanını belirleyen **bitiş öğrenme oranı** $\eta_T$ yön verir. `TinyLM` üzerinde eğitimin sonunda öğrenme oranını sıfıra indirmek sabit oranlı AdamW yönteminin $O(\eta)$ adım titreşimini ortadan kaldırır ve doğrulama kaybını $0.05\text{--}0.06$ nat düşürür. Adımların ilk $1\%\text{--}5\%$ dilimi boyunca uygulanan **doğrusal ısınma**, $(\mathbf{m}_t, \mathbf{v}_t)$ kararlı hale gelmeden önceki aşırı büyük başlangıç Adam sıçramalarını önler ve yörüngeyi keskinlik tavanının altına yönlendirir. Son olarak **ısınma–sabit–azalma** (WSD) ısınmadan sonra $\eta_0$ değerini sabit tutar ve yalnızca son $10\%\text{--}20\%$ adım diliminde azalma uygulayarak yol bütçesinin kabaca $90\%$ kadarını korur ve herhangi bir ara kayıt noktasından kısa soğuma dalları çatallandırılmasına olanak tanır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:e4d528b8-->
1. [code] **Üstel azalma altında donmuş gürültü.** Kalan bütçesi $R_s \approx \eta_s/(1-\gamma)$ olan $\eta_s = \eta_0\gamma^s$ çizelgesi altında $2\lambda\eta_0 \gg 1-\gamma$ iken $\lambda$ eğriliği boyunca asimptotik donmuş varyansın $(1-\gamma)\sigma^2 / (4\lambda^2)$ olduğunu göstermek üzere $\sum_{s} \eta_s^2 \sigma^2 e^{-2\lambda R_s}$ toplamını integralle yaklaşıklayın. Bu öngörüyü $\gamma \in \{0.98, 0.99, 0.995\}$ için `sgd_valley` ile doğrulayın.
   :exlabel:`ex_scheduler-frozen-noise`

<!--en:b48ecab0-->
1. [code] **Parçalı sabit basamaklı azalma.** `sgd_valley` üzerinde $3{,}000$ adım boyunca $3$ aşamalı parçalı sabit bir çizelge tasarlamak için :eqref:`eq_scheduler-bias-noise` bağıntısını kullanın ve son ortalama kare uzaklığını $\alpha = 1$ polinomsal azalmayla (yaklaşık $0.01$) karşılaştırın.
   :exlabel:`ex_scheduler-step-decay`

<!--en:e52cc944-->
1. [code] **Özdeş birikimli $B_T$ bütçesine ve $\eta_T$ bitiş oranına sahip çizelgeler.** ● `sgd_valley` ($\eta_0 = 0.4, T = 3{,}000$) üzerinde tam ufuklu doğrusal azalma $\eta_t = \eta_0(1 - t/T)$ ile $\eta_T = 0$ seçilmiş kosinüs azalmasını (:eqref:`eq_scheduler-cosine`; her ikisi de $B_T = \eta_0 T / 2$ ve $\eta_T = 0$ değerlerine sahiptir) karşılaştırın; $t \approx T$ yakınındaki kalan $R_t$ bütçelerini kıyaslayarak kosinüs azalmasının neden daha düşük bir bitiş uzaklığında tamamlandığını açıklayın.
   :exlabel:`ex_scheduler-same-two-numbers`

<!--en:f989084b-->
1. [code] **Isınma süresi ve katlanılabilir en yüksek tepe oranı.** ● `TinyLM` üzerinde $\eta_0 = 0.03$ değerinde doğrusal ısınma uzunluğunu $W \in \{2, 5, 10, 20, 50\}$ adım arasında değiştirin, en küçük kararlı ısınma süresini Adam'ın $1/(1-\beta_1) = 10$ birinci moment penceresiyle karşılaştırın ve $20$ adımlık bir ısınmanın eğitilebilir en yüksek $\eta_0$ tepe öğrenme oranını ne kadar artırdığını bulun.
   :exlabel:`ex_scheduler-warmup-length`

<!--en:f1e21689-->
[Tartışmalar](https://d2l.discourse.group/t/1080)

<!--en:88321651-->
[Tartışmalar](https://d2l.discourse.group/t/1081)

<!--en:f7595d76-->
Öğrenme oranı çizelgeleri: ısınma, kosinüs azalması ve WSD<br>**birikimli bütçe B_T ve bitiş oranı η_T · donmuş gürültü · doğrusal ısınma · kosinüs azalması · ısınma–sabit–azalma ve dallanma**

<!--en:af70dffc-->
::: {.slide title="Öğrenme Oranı Neden Erken Yükselmeli ve Geç Düşmelidir?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:5b00265b-->
- **Açılış tehlikesi ($t = 1..W$):** Soğuk başlangıçlı AdamW altında 1. adım, $(\mathbf{m}_t, \mathbf{v}_t)$ dolmadan ve düz bir çanağa ($\lambda_{\max} \le 2/\eta_0$) girmeden önce gürültülü tek bir mini yığından her koordinatı $\pm\eta_0$ kadar hareket ettirir.

<!--en:2ee9820c-->
- **Bitiş tehlikesi ($t \to T$):** Sabit $\eta_0$, SGD algoritmasını $\frac{\eta\sigma^2}{2\lambda b}$ gürültü küresine hapseder ve AdamW/Muon yöntemlerini $O(\eta_0)$ büyüklüğünde adımlar atmayı sürdürmeye zorlar.

<!--en:3738bb95-->
- **Çizelge çözümü:** $0 \to \eta_0$ doğrusal rampa uygulayın, yüksek bir $B_T$ yol platosunu koruyun ve sonunda $\eta_T \to 0$ azaltımı yapın.

<!--en:315c4ec0-->
::: {.slide title="Bir η_t Çizelgesi Altında Yanlılık–Varyans Ayrışımı"}

<!--en:61faab46-->
[Gürültülü Vadide Analitik Model]{.kicker}

<!--en:2c7a5d93-->
- **Zamanla değişen gürültülü karesel özyineleme:**
  $$\mathbb{E}\big[x_t^2\big] \approx \underbrace{e^{-2\lambda B_t}\,x_0^2}_{\text{Travel term}} + \underbrace{\frac{\eta_t\,\sigma^2}{2\lambda}}_{\text{Noise ball}}, \quad B_t = \sum_{s=0}^{t-1} \eta_s$$

<!--en:929499f2-->
- **Birikimli bütçe $B_T = \sum_{t<T} \eta_t$:** Öğrenme oranı eğrisinin altındaki alan başlangıç yanlılığını $e^{-2\lambda B_T}$ hızında üstel olarak siler.

<!--en:a39bd6bc-->
- **Bitiş oranı $\eta_T$:** $\eta_t$ yeterince yavaş azaldığı ($R_s \gtrsim 1/\lambda_{\min}$) sürece $\frac{\eta_T\sigma^2}{2\lambda}$ son gürültü tabanını belirler.

<!--en:254fb9ec-->
::: {.slide title="Klasik Parametrik Azalma Aileleri ve Bütçeleri"}

<!--en:55a6f810-->
[Vadide Dört Çizelge]{.kicker}

<!--en:569ed923-->
- $T = 3{,}000$ gürültülü vadi adımı boyunca ($\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$) dört çizelgenin karşılaştırılması:
  - **Sabit ($\eta_t = 0.1$):** Çok büyük bütçe ($B = 300$), durağan gürültü küresinde ($\approx 0.27\text{--}0.29$) takılı kalır.
  - **Polinomsal $\alpha = 1/2$ ve $\alpha = 1$:** Bütçeler $200.2$ ve $48.2$; anlık gürültü küresini temiz biçimde $\approx 0.09\text{--}0.10$ ve $\approx 0.011\text{--}0.012$ düzeylerine kadar izler.
  - **Üstel ($0.4 \times 0.98^t$):** Sonlu $B_\infty = 20$ bütçesi $x_0$ etkisini siler ama $\eta_T \approx 10^{-27}$ olmasına karşın **$0.125$ varyansında donar**.

<!--en:473862e5-->
::: {.slide title="1000 Vadi Çalıştırması: Üstel Azalma Neden Donar?"}

<!--en:63718f6d-->
[Deneysel Doğrulama]{.kicker}

<!--en:3cf3bcee-->
- $T = 3{,}000$ adım boyunca $1{,}000$ bağımsız gürültülü vadi yörüngesinin ortalaması:
  - **Sabit ($\eta = 0.1$):** Kendi durağan gürültü küresinde ($\approx 0.27\text{--}0.29$) düzleşir.
  - **Polinomsal $\alpha = 1/2$ ve $\alpha = 1$:** Anlık gürültü küresini sırasıyla $0.09\text{--}0.10$ ve $0.011\text{--}0.012$ düzeylerine kadar temiz biçimde izler.
  - **Üstel ($\gamma = 0.98$):** $\eta_T \approx 10^{-27}$ düzeyine ulaşmasına karşın yineleme $250$. adımdan itibaren **$0.12\text{--}0.13$ ortalama kare uzaklığında donar**.

<!--en:1a7e2b85-->
::: {.slide title="Gürültüyü Yalnızca Gelecekte Kalan Bütçe (R_s) Temizler"}

<!--en:6ddd2ffc-->
[Donmuş Gürültü Mekanizması]{.kicker}

<!--en:6ac2ad2e-->
- **$s$. adımdan sonra kalan bütçe ($R_s = \sum_{u > s} \eta_u$):**
  $$\mathbb{E}\big[x_T^2\big] \approx e^{-2\lambda B_T}x_0^2 + \sigma^2 \sum_{s=0}^{T-1} \eta_s^2\,e^{-2\lambda R_s}$$

<!--en:4438107c-->
- **Geometrik kuyruk açlığı:** $\eta_s = \eta_0\gamma^s$ altında $R_s \approx \frac{\eta_s}{1-\gamma}$ olur. $\eta_s < \frac{1-\gamma}{2\lambda_1} = 0.05$ olduğu anda $2\lambda_1 R_s < 1$ durumuna düşülür ve sonraki tüm büzülme durur.

<!--en:bf3910cf-->
- **Tam donmuş varyans:** $\mathbb{E}[x_\infty^2]_{\text{exp}} \approx \frac{(1-\gamma)\sigma^2}{4\lambda^2} = 0.125$.

<!--en:9fd7eee3-->
::: {.slide title="Modern Sonlu Ufuklu Çizelge Biçimleri"}

<!--en:7461345e-->
[Sabit, Kosinüs ve Geç Azalma]{.kicker}

<!--en:8fa51742-->
$\eta_0 = 3 \times 10^{-3}$ tepe öğrenme oranıyla $T = 2{,}000$ adımlık sabit bir bütçede üç sonlu ufuklu profili karşılaştırıyoruz:

<!--en:08ea7d1d-->
- **1. Sabit ($\eta_t = \eta_0$):** Dikdörtgen alan $B_T = \eta_0 T = 6.0$, bitiş oranı $\eta_T = 3 \times 10^{-3}$.

<!--en:2892d3d6-->
- **2. Kosinüs azalması (Loshchilov ve Hutter, 2016):**
  $$\eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi t}{T}\right)$$
  **Yarı bütçeli** ($B_T = 0.5\,\eta_0 T = 3.0$) ve $\eta_T = 0$ bitişli simetrik yarım dalga.

<!--en:64c730b8-->
- **3. Sabit–sonra–azalma (geç doğrusal azalma):** $t_{\text{decay}} = 0.8\,T = 1{,}600$ adımına dek $\eta_0$ değerini korur, ardından doğrusal olarak $0$ değerine iner (**$90\%$ bütçe $B_T = 5.4$**, $\eta_T = 0$).

<!--en:80ba28d4-->
::: {.slide title="TinyLM Üzerinde Azalma Biçimlerinin Değerlendirilmesi"}

<!--en:d23f395d-->
[1500. Adım ve 2000. Adım]{.kicker}

<!--en:ae322feb-->
- İki tohum boyunca AdamW ($\lambda = 0$) ile `TinyLM` eğitimi ve $1{,}500$. ile $2{,}000$. adımlarda doğrulama kaybının değerlendirilmesi:
  - **Adım $1{,}500$ noktasında (geç azalma başlamadan önce):** $\eta_{1500}$ şimdiden $\eta_0$ değerinin $15\%$ düzeyine düşüp adım gürültüsünü sönümlediği için kosinüs azalması öndedir ($1.61$ karşısında $1.58\text{--}1.59$).
  - **Adım $2{,}000$ noktasında (geç azalma tamamlandıktan sonra):** $1{,}600$. ile $2{,}000$. adımlar arasında `stable_decay` keskin biçimde **$\sim 0.10$ nat** düşerek **$1.51$ nat** değerine iner; sabit çalıştırmayı $0.05\text{--}0.06$ nat, kosinüs azalmasını ise $\sim 0.05$ nat geride bırakır.

<!--en:a16c1b99-->
::: {.slide title="Geç Azalma Neden Kazanır ve Çalıştırma Ortası Karşılaştırmaları Neden Yanıltır?"}

<!--en:d6f81460-->
[Bütçe ve Gürültü Tabanı]{.kicker}

<!--en:d56e7c9d-->
- **Hesaplama sınırlı çalıştırmalarda geç azalma neden kosinüsü geçer:** Adımların $80\%$ kadarında $\eta_0$ değerini korumak, $\eta_T = 0$ ile biterken **yol bütçesinin $90\%$ kadarını** korur (kosinüsün $3.0$ değerine karşılık $B_T = 5.4$; $1.56$ karşısında $1.51$ nat).

<!--en:774d3b15-->
- **Soğuma tamamlanmadan çizelgeleri çalıştırma ortasında sıralamayın:** $1{,}500$. adımda soğutulmamış plato ağırlıkları, $400$ adımlık doğrusal soğuma $\eta_t \to 0$ düşüşünü yapar yapmaz kaybolacak olan $O(\eta_0)$ adım titreşimini taşır (Wen vd., 2025).

<!--en:e9c3974e-->
::: {.slide title="Yüksek Tepe Oranları Soğuk Başlangıçta Neden Çöker? Adam'ın İlk Adımı"}

<!--en:926a4d22-->
[Öğrenme Oranı Isınmasının Mekanizması]{.kicker}

<!--en:8887e1df-->
- **Ortalamasız 1. adım işaret sıçraması:** $t = 1$ anında Adam tek bir yığından her ağırlığı $\pm\eta_0$ kadar hareket ettirir. `TinyLM` ($\text{RMS}(\mathbf{W}_0) \approx 0.045$) üzerinde soğuk $\eta_0 = 0.03$ seçimi 1. adımda **başlangıç ağırlık büyüklüğünün $67\%$ kadarı** sıçrar.

<!--en:3952423e-->
- **20 adımlık doğrusal rampa ($\eta_t = \eta_0\min(1, \frac{t+1}{W})$):** $\eta_0/20 = 0.0015$ ($3.3\%$ adım) değerinden başlar; $2/\eta_t$ sınırının altına yönelirken $\mathbf{m}_t, \mathbf{v}_t$ tamponlarının $\tau_1 = 10$ adım boyunca dolmasına izin verir.

<!--en:179a0eb8-->
::: {.slide title="20 Adımlık Isınma η₀ = 0.03 Değerinde Eğitimi Kurtarır"}

<!--en:12b6631c-->
[Soğuk Başlangıç ve Doğrusal Rampa]{.kicker}

<!--en:9690755e-->
- Özdeş başlangıç ağırlıklarından $\eta_0 = 0.03$ değerinde soğuk başlangıç ile $20$ adımlık doğrusal ısınmanın ($2{,}000$ adımın $1\%$ kadarı) karşılaştırılması:
  - **Soğuk başlangıç:** Göreli ağırlık değişimi $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$ 1. adımda **$0.67$ ($67\%$)** olur; ağ $2.8\text{--}2.9$ nat dolayında takılı kalır.
  - **20 adımlık doğrusal rampa:** Göreli ağırlık değişimini 1. adımda **$0.03$** ve 5–20. adımlarda $\le 0.10$ ile sınırlayarak son doğrulama kaybını **tam bir nattan fazla** düşürür ($\approx 1.77$ nat).

<!--en:fa30c425-->
::: {.slide title="Isınma Uzunluğu ve Tepe Oran Ayarı İçin Uygulamalı Kurallar"}

<!--en:0a2dcd86-->
[Açılış Rampasını Yapılandırma]{.kicker}

<!--en:a5089bb1-->
Isınma saldırgan bir $\eta_0 = 0.03$ tepe öğrenme oranını soğuk başlangıç çöküşünden kurtarır; ancak ısınmalı $\eta_0 = 0.03$ çalıştırmasının ($\approx 1.77$ nat) yine de $\eta_0 = 0.003$ çalıştırmasından ($1.56$ nat) daha yüksek kayıpla bittiğine dikkat edin:

<!--en:b9362f4f-->
| Tasarım parametresi | Pratik mühendislik kuralı | Nicel gerekçe |

<!--en:1cd838aa-->
| **$W$ ısınma süresi** | **Toplam $T$ adımının $1\%\text{--}5\%$ kadarı** (ve her zaman $W \ge \frac{2}{1-\beta_1} = 20$ adım) | Adam'ın birinci moment tamponu $\mathbf{m}_t$ ($\tau_1 = 10$) ile erken ikinci moment ölçeği $\mathbf{v}_t$ için çoklu yığın istatistiklerini biriktirme süresi tanır |

<!--en:d5740d9c-->
| **Isınmayla vazgeçilen bütçe** | $\Delta B = \frac{W}{2}\,\eta_0$ (**$B_T$ bütçesinin $<0.5\%\text{--}2.5\%$ kadarı**) | $W = 20, T = 2{,}000, \eta_0 = 0.03$ için üçgen eksiği $B_T = 60$ içinde $9.5\eta_0 = 0.285$ ($0.48\%$) kadardır |

<!--en:25736e5f-->
| **$\eta_0$ tepe öğrenme oranı** | **Isınma etkinken** $\eta_0$ değerini $2\text{--}3\times$ çarpanlarıyla tarayın | En uygun $\eta_0^\star$ değerinin, ısınmanın kararlı kılabildiği en yüksek oranın $3\text{--}10\times$ altında yer almasını bekleyin |

<!--en:543e5d39-->
::: {.slide title="Kosinüs Azalması ve Isınma–Sabit–Azalma (WSD)"}

<!--en:703321c6-->
[Sabit Ufuk ve İstendiği Anda Durdurma]{.kicker}

<!--en:9ea1a362-->
- **Kosinüs azalması 0. adımda $T$ ufkunu sabitlemeyi gerektirir:** Tepe yol bütçesinin $50\%$ kadarını harcar ($B_T = 0.5\eta_0 T$) ve öğrenme oranını yeniden ısıtmadan uzatılamaz.

<!--en:2b870512-->
- **Isınma–sabit–azalma (WSD, Hu vd., 2024):**
  - Sabit $\eta_0$ platosunu korur (**ufuktan bağımsız**, $85\text{--}90\%$ yol bütçesi).
  - Tek bir çalıştırmadan birden fazla belirteç bütçesinde tamamlanmış modeller üretmek üzere **herhangi bir** plato kayıt noktasından $10\text{--}20\%$ uzunluğunda kısa bir soğuma dalı çatallandırır.

<!--en:4a12d68c-->
::: {.slide title="Isınma–Sabit–Azalma Çizelgesinin Nehir Vadisi Geometrisi"}

<!--en:6c8fe828-->
[Yüzey Yorumu]{.kicker}

<!--en:81b7439a-->
- Wen vd. (2024), WSD verimliliğini bir **nehir vadisi kayıp yüzeyi** üzerinden açıklar:
  - **Yüksek oranlı plato ($\eta_t = \eta_0$):** Yineleme yatay boyuna nehir yatağı ($\lambda_{\text{flat}} \ll \lambda_{\text{steep}}$) boyunca akış yönünde hızla ilerlerken dik enine vadi duvarları ($\lambda_{\text{steep}}$) arasında hızla salınır.
  - **Kısa soğuma dalı ($\eta_t \to 0$):** Enine salınımlar yüksek eğrilikli yönler ($\lambda_{\text{steep}} \gg 1$) boyunca yer aldığından sönümlenip vadi tabanına inmek için yalnızca küçük bir $R \gtrsim 1/\lambda_{\text{steep}}$ kalan bütçesine ($T$ süresinin $10\text{--}20\%$ kadarına) ihtiyaç duyar.

<!--en:d707a0b9-->
::: {.slide title="Kayıt Noktası Dallanması: Adam Durumunu Kopyalama"}

<!--en:d1bca0b8-->
[Optimize Edici Momentlerini Koruma]{.kicker}

<!--en:3a6abe98-->
$s$. adımdaki bir plato kayıt noktasından kısa bir soğuma dallandırırken **hem model parametrelerini hem de $(\mathbf{m}_s, \mathbf{v}_s, s)$ optimize edici durumunu** kopyalamamız gerekir:

<!--en:855e2efc-->
**Yaygın kayıt noktası hatası:** Bir soğuma dalını yeni ilklenmiş bir `AdamW` ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$) ile başlatmak, plato ağırlıklarını bozan ortalamasız 1. adım $\pm\eta_s$ işaret sıçramalarını tetikler.

<!--en:a48e070c-->
::: {.slide title="Tek Bir Plato Çalıştırmasından Çok Ufuklu Modeller"}

<!--en:1291916d-->
[İstendiği Anda Soğuma Doğrulaması]{.kicker}

<!--en:848cff4a-->
- `TinyLM` üzerinde tek bir $2{,}000$ adımlık sabit oran platosu ($\eta_0 = 3 \times 10^{-3}$) çalıştırıyor ve $500, 1{,}000,$ ile $1{,}500$. adımlarda $250$ adımlık doğrusal soğumalar dallandırıyoruz:
  - Her $250$ adımlık soğuma, doğrulama kaybını devam eden platonun keskin biçimde altına indirir ($1{,}250$. ve $1{,}750$. adımlarda $0.05\text{--}0.06$ nat).
  - Adım $1{,}000 \to 1{,}250$ dalı ($1.58\text{--}1.60$ nat), 0. adımdan planlanmış özel bir $1{,}250$ adımlık çalıştırmayla $<0.01$ nat hata payı içinde eşleşir ve $3{,}750$ adım yerine $2{,}250$ adımda $3$ tamamlanmış model sunar.

<!--en:49a2aadc-->
::: {.slide title="Kavram Kontrolü: Donmuş Gürültü, Isınma ve WSD Dallanması"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:e11b553d-->
Her çizelgeleme tasarım sorusunu nicel olarak çözün:

<!--en:7dabf4dd-->
1. **Üstel azalma altında donmuş gürültü:** Eğriliği $\lambda = 0.2$ ve gürültü varyansı $\sigma^2 = 1$ olan tek boyutlu karesel bir fonksiyonda $\gamma = 0.98$ seçilmiş $\eta_t = 0.4 \times \gamma^t$ üstel azalması $\frac{(1-\gamma)\sigma^2}{4\lambda^2} = 0.125$ varyansında donmuştu. Azalmayı $\gamma = 0.995$ düzeyine yavaşlatırsak donmuş varyansa ne olur?

<!--en:cc099a97-->
2. **Hızlı bir karesel fonksiyonda kosinüs ve geç azalma:** `TinyLM` üzerinde ($2{,}000$ adım) geç doğrusal azalma kosinüs azalmasını geçmişti; çünkü `TinyLM` ek yol bütçesine ($3.0$ karşısında $B_T = 5.4$) ihtiyaç duyuyordu. Kendi gürültü küresine zaten $20$ adımda ulaşan gürültülü tek boyutlu bir karesel fonksiyonda hangi çizelge daha düşük hatayla biter?

<!--en:94c739e9-->
3. **WSD dallanmasının hesaplama tasarrufu:** Her biri $300$ adımlık doğrusal soğumayla biten $T_1 = 1{,}000$, $T_2 = 2{,}000$ ve $T_3 = 3{,}000$ adım ufuklarında değerlendirilmiş, soğutulmuş kayıt noktaları istiyorsunuz. Üç ayrı kosinüs çalıştırması ile üç dallı tek bir WSD platosu toplam kaç eğitim adımı gerektirir?

<!--en:a6be1d16-->
::: {.slide title="Kavram Kontrolü: Donmuş Gürültü, Isınma ve WSD Dallanması (Yanıtlar)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:e10b28bf-->
1. $\gamma = 0.995$ değerinde $1 - \gamma = 0.005$ olur ($0.02$ değerinden $4\times$ daha küçük); dolayısıyla asimptotik donmuş varyans **$4\times$ düşerek $\frac{0.005}{4 \times 0.04} = 0.03125$** değerine iner.

<!--en:ffb88dd0-->
2. **Kosinüs azalması.** Başlangıç yanlılığı $e^{-2\lambda B_t}x_0^2$ yok olduktan sonra ($20$ adımın ardından) yalnızca son aşamadaki gürültü sönümlemesi önem taşır ve kosinüs azalması çalıştırmanın sonuna doğru küçük öğrenme oranlarında çok daha fazla adım geçirir.

<!--en:c4cfe229-->
3. Üç ayrı kosinüs çalıştırması $1{,}000 + 2{,}000 + 3{,}000 =$ **$6{,}000$ adım** tutar; $2{,}700$. adıma dek uzanan tek bir WSD platosu artı $700, 1{,}700, 2{,}700$. adımlardaki üç adet $300$ adımlık soğuma dalı ise $2{,}700 + 3 \times 300 =$ **$3{,}600$ adım ($40\%$ hesaplama tasarrufu)** tutar.

<!--en:e8a96859-->
::: {.slide title="Özet: Öğrenme Oranı Çizelgeleri, Isınma ve WSD"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:074a75b9-->
| Çizelge kavramı | Matematiksel biçim / değişmez | Bütçe ve bitiş davranışı | Uygulama ilkesi |

<!--en:7201e3a0-->
| **Yanlılık–gürültü ayrışımı** | $\mathbb{E}[x_t^2] \approx e^{-2\lambda B_t}x_0^2 + \frac{\eta_t\sigma^2}{2\lambda}$ | $B_t = \sum_{s<t}\eta_s$ bütçesi başlangıcı siler; $\eta_T$ tabanı belirler | Hem büyük $B_T$ hem de yavaş azalma ($R_s \gtrsim 1/\lambda$) gerektirir |

<!--en:6d793563-->
| **Üstel azalma tehlikesi** | $\eta_t = \eta_0\gamma^t,\quad R_s \approx \frac{\eta_s}{1-\gamma}$ | $\eta_s \lesssim \frac{1-\gamma}{2\lambda}$ olduğunda gürültüyü $\frac{(1-\gamma)\sigma^2}{4\lambda^2}$ düzeyinde dondurur | Tabansız veya polinomsal kuyruksuz hızlı geometrik azalmadan kaçının |

<!--en:6c3f84c5-->
| **Doğrusal ısınma** | $\eta_t = \eta_0\min\!\left(1, \frac{t+1}{W}\right)$ | AdamW altında 1. adımdaki $67\%$ ağırlık sıçramasını önler | Adımların $W \sim 1\%\text{--}5\%$ dilimi boyunca artırın (her zaman $\ge \frac{2}{1-\beta_1} = 20$) |

<!--en:03f95063-->
| **Kosinüs azalması** | $\eta_t = \eta_T + \frac{\eta_0-\eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right)$ | Bütçe $B_T = 0.5\,\eta_0 T$ ($\eta_T = 0$ için) | $T$ ufkunun önceden bilindiği sabit ufuklu çalıştırmalar için standart |

<!--en:5d43ef22-->
| **Isınma–sabit–azalma (WSD)** | Sabit $\eta_0$ platosu, ardından doğrusal/kosinüs soğuma | Bütçe $B_T \approx 0.9\,\eta_0 T$; istendiği anda dallanmayı destekler | $10\text{--}20\%$ soğuma dalları çatallandırın (ağırlıklar + $\mathbf{m}, \mathbf{v}$ kopyalanarak) |
