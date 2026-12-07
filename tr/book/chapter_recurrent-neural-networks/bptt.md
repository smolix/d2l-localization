<!--en:7c88427c-->
# Zamanda Geri Yayılım

<!--en:b330af27-->
:numref:`sec_rnn-scratch` içindeki RNN dil modeliyle yaptığımız deneyler bize iki çarpıcı deneysel bulgu bırakmıştı: gradyan kırpma olmadan çoğu eğitim çalıştırması kararsızlaştı; kırpmayla eğitim güvenilir biçimde yakınsadı, ancak öğrenilen ağ 32 belirteçlik bağlam penceresinin yalnızca son birkaç belirtecini kullandı. Her iki olgu da bire bir aynı matematiksel kökü paylaşır. Bir yinelemeli ağ her zaman adımında aynı ağırlık matrisini uyguladığından, bir dizi boyunca geriye doğru yayılan herhangi bir gradyan her adımda bir durum Jacobi matrisiyle çarpılır. Çok sayıda adım boyunca bu çarpanlar tıpkı bileşik faiz gibi birikerek gradyanın geometrik olarak büyümesine veya küçülmesine yol açar.

<!--en:fd67a699-->
Skaler bir $h_t = w_\textrm{h} h_{t-1} + x_t$ yinelemesi bile bunun nedenini gösterir: açılım $h_t = \sum_{s \leq t} w_\textrm{h}^{t-s} x_s$ verir; dolayısıyla $\partial h_t / \partial h_{t-k} = w_\textrm{h}^k$ olur. Kırk adım boyunca $w_\textrm{h} = 0.9$ değeri bir gradyanı $0.9^{40} \approx 0.015$ düzeyine küçültürken, $w_\textrm{h} = 1.1$ değeri onu $1.1^{40} \approx 45$ düzeyine şişirir. Patlayan gradyanlar optimizasyonu anında kararsızlaştırarak güncellemeleri kırpmaya zorlar; kaybolan gradyanlar ise daha sessiz ama daha sinsidir ve model uzun menzilli bağımlılıkları öğrenemez hale gelene dek uzak belirteçlerden gelen hata sinyallerini zayıflatır.

<!--en:0e1ad48c-->
Bir RNN içinde gradyan hesaplamak yeni bir türev alma algoritması gerektirmez: özyinelemeyi zaman boyunca paylaşılan ağırlıklara sahip derin bir ileri beslemeli ağa açar ve standart geri yayılımı (:numref:`sec_backprop`) uygularız; bu yöntem *zamanda geri yayılım* (BPTT) olarak bilinir :cite:`Werbos.1990`. Aşağıda geriye doğru özyinelemeyi doğrudan matris biçiminde türetiyor, :numref:`sec_rnn-scratch` içinde eğittiğimiz RNN modelinin içinde gradyanların gerçekte ne kadar uzağa gittiğini ölçüyor ve budanmış zamanda geri yayılımı inceliyoruz.

<!--en:599549e0-->
## Kaybolan ve Patlayan Gradyanlar

<!--en:aad65e67-->
Paylaşılan yinelemeli parametrelere ve $L = \frac{1}{T}\sum_{t=1}^T l(\mathbf{y}_t,
\mathbf{o}_t)$ ortalama dizi kaybına sahip, $T$ adım boyunca açılmış bir RNN düşünelim. Geri yayılım, bir ağırlık matrisinin göründüğü her zaman adımından gelen yerel gradyan katkılarını toplayarak ağırlık paylaşımını ele alır. Geri geçişin yapısını şeffaf biçimde görmek için :numref:`sec_rnn` içindeki RNN modelini alalım ve ek girdilerle $\tanh$ doğrusal olmayan dönüşümünü geçici olarak dışarıda bırakalım (hemen ardından $\tanh$ aktivasyonunu geri yükleyeceğiz). Adım girdileri $\mathbf{X}_t \in \mathbb{R}^{b\times d}$ olan $b$ dizilik bir mini yığın için doğrusal RNN şunları hesaplar:

<!--en:c8d44cc2-->
burada $\mathbf{W}_\textrm{xh}\in\mathbb{R}^{d\times h}$, $\mathbf{W}_\textrm{hh}\in\mathbb{R}^{h\times h}$ ve $\mathbf{W}_\textrm{hq}\in\mathbb{R}^{h\times q}$ boyutlarındadır. :numref:`fig_rnn_bptt`, ileri geçişi gri ve geri geçişi kırmızıyla göstererek bu ağın açılmış üç zaman adımını betimler.

<!--en:cc9edc8c-->
![Üç zaman adımı boyunca açılmış doğrusal bir RNN'de gri renkli ileri geçiş ve kırmızı renkli geri geçiş. Sonuncusu hariç her gizli duruma ulaşan gradyan iki kırmızı okun toplamıdır: biri $\mathbf{W}_\textrm{hq}^\top$ üzerinden kendi çıktısından, diğeri ise $\mathbf{W}_\textrm{hh}^\top$ üzerinden bir sonraki durumdan gelir.](../img/mdl-rnn-bptt.svg)

<!--en:483c38e1-->
$\mathbf{G}_t = \partial L/\partial \mathbf{H}_t$, toplam kaybın $\mathbf{H}_t$ durumuna göre gradyanını göstersin. $\mathbf{H}_t$ hem anlık $\mathbf{O}_t$ çıktısını hem de bir sonraki $\mathbf{H}_{t+1}$ gizli durumunu beslediğinden ve sağdan bir çarpma üzerinden geri yayılım devrik ağırlık matrisiyle çarptığından (:numref:`sec_backprop`), $\mathbf{G}_t$ şu geriye doğru özyinelemeye uyar:

<!--en:73cf4fb4-->
bu ifade :numref:`fig_rnn_bptt` içinde her gizli duruma gelen iki kırmızı oka karşılık gelir. :eqref:`eq_bptt_partial_L_ht_recur` bağıntısını $\mathbf{G}_T$ adımından $\mathbf{G}_t$ adımına kadar geriye doğru açmak şu sonucu verir:

<!--en:8dd8a3d1-->
Böylece gelecekteki bir $j$ adımındaki kayıp, $k = j - t$ adım önceki duruma $\mathbf{W}_\textrm{hh}^\top$ matrisinin $k^\textrm{th}$ kuvveti üzerinden geri iletilir (genel bir doğrusal olmayan $\mathbf{H}_t = g(\mathbf{H}_{t-1}, \mathbf{X}_t, \mathbf{W}_\textrm{hh})$ geçişi için bu matris kuvvetinin yerini aradaki $j - t$ durum Jacobi matrisinin çarpımı olan $\prod_{i=t+1}^j \partial \mathbf{H}_i / \partial \mathbf{H}_{i-1}$ alır). Tek bir geriye doğru süpürmeyle $\mathbf{G}_1, \ldots, \mathbf{G}_T$ hesaplandığında parametre gradyanları adım başına bir dış çarpımı toplar:

<!--en:d041f7cf-->
:numref:`subsec_lin-alg-eigenvalues` ve :numref:`sec_numerical_stability` içinde gördüğümüz üzere, bir matrisin $k^\textrm{th}$ kuvvetini almak her özvektörü $\lambda^k$ ile ölçekler. $\rho$, $\mathbf{W}_\textrm{hh}$ matrisinin *spektral yarıçapını* (en büyük $|\lambda|$ değerini) gösterdiğinde $(\mathbf{W}_\textrm{hh}^\top)^k$ normu asimptotik olarak $\rho^k$ biçiminde ölçeklenir: $\rho < 1$ olduğunda uzak adımlardan gelen katkılar üstel olarak kaybolur; $\rho > 1$ olduğunda ise üstel olarak patlar. $\tanh$ aktivasyonunu yeniden eklemek, her adımın geriye doğru gradyanını $\mathbf{W}_\textrm{hh}^\top$ ile çarpmadan önce eleman bazında kendi yerel türevi olan $1 - \mathbf{H}_t^2 \in (0, 1]$ ile çarpar. $1 - h^2 \leq 1$ olduğundan $\tanh$ hiçbir zaman bir gradyanı büyütmez ve gizli birimler $\pm 1$ yakınında doyuma ulaştığında kaybolmaya doğru güçlü biçimde çeker; buna karşılık $\mathbf{W}_\textrm{hh}$ büyükse ve aktivasyonlar sıfır yakınında kalırsa patlamaya yine de izin verir.

<!--en:7c396b80-->
:numref:`sec_rnn-scratch` içinde eğittiğimiz dil modelinin içinde gerçekte neler olduğunu ölçelim. Önce 32 belirteçlik pencerelerle `TimeMachine` veri kümesini yüklüyoruz.

<!--en:5361699a-->
Ardından $d = 512$ gömme boyutu, $h = 128$ gizli boyutu ve seyreltme (dropout) ile sıfırdan yinelemeli dil modeli `RNNLMScratch` sınıfından bir örnek oluşturuyoruz.

<!--en:d30b4af5-->
`model` nesnesini `lr=4` öğrenme oranı ve `gradient_clip_val=1` küresel gradyan kırpmasıyla 10 dönem boyunca eğitiyoruz.

<!--en:a1dd3f4d-->
Daha uzun bir ufuk boyunca gradyan akışını sınamak için, kendilerini izleyen `targets` belirteçleriyle birlikte $L = 64$ uzunluğunda (eğitim penceresinin iki katı) 256 rastgele `seqs` doğrulama kesiti örnekliyoruz.

<!--en:5ad30106-->
Şimdi adım başına tüm 64 gizli durumu `H` içinde, son adım çıktılarını `logits` içinde ve `W_hh` ile `W_hq` ağırlık matrislerini toplamak üzere `seqs` boyunca `model.rnn` katmanını ileri doğru çalıştırıyoruz.

<!--en:a90e6313-->
Son adım kayıp gradyanı olan $\partial L_L / \partial
\mathbf{O}_L = \textrm{softmax}(\mathbf{O}_L) - \mathbf{Y}_L$ değerinden başlayarak $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 -
\mathbf{H}_t^2))\mathbf{W}_\textrm{hh}^\top$ aracılığıyla zamanda geriye doğru adım adım ilerliyor ve $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ bağıl gradyan normunun geometrik ortalamasını $k$ gecikmesinin bir fonksiyonu olarak çiziyoruz.

<!--en:ba77ea2b-->
Eğitilmiş $\mathbf{W}_\textrm{hh}$ matrisinin spektral yarıçapı salt doğrusal bir yinelemede patlayacak olan $1.8$ yakınında olsa da gerçek gradyan hızla kaybolur: yaklaşık sekiz adım içinde başlangıç normunun %1'inin altına düşer ve 32 belirteç boyunca milyarda birkaç düzeyine küçülür. Her geri adım gradyan normunun yarısından biraz fazlasını korur (gecikme 8 noktasında yazdırılan değer $0.008^{1/8} \approx 0.55$ verir); bu da spektral yarıçapı ortalama $\tanh$ türeviyle çarpan $1.8 \times 0.27 \approx 0.5$ kaba tahminine yakındır. Söz konusu sönümleme, :numref:`sec_rnn-scratch` içinde konum başına doğrulama kaybının bağlamın iki veya üç belirtecinden sonra düzleştiği bulgumuzla tutarlıdır; ancak nedenin kaybolan gradyanlar olduğunu kanıtlamaz. Gecikme 2 ve 4 noktalarında gradyan hâlâ büyüklüğünün yaklaşık üçte birini ve onda birini korur; SGD bu düzeydeki bir zayıflama üzerinden olağan biçimde öğrenebilir ve üstelik :numref:`sec_rnn-scratch` içindeki Kneser–Ney sayımları hiç gradyan kullanmadan aynı bağlam uzunluğunda doyuma ulaşır. Sönümlemenin kesin olarak dışladığı şey, veri ne barındırırsa barındırsın çok daha gerideki belirteçlerden öğrenmektir.

<!--en:60d339e6-->
### Patlayan ve Kaybolan Gradyanlar İçin Çözümler

<!--en:0742aa08-->
Patlayan ve kaybolan gradyanlar temelden farklı çözümler gerektirir. Patlayan bir gradyan tek bir aşırı büyük güncellemeyle parametreleri bozma tehdidi yarattığından küresel gradyan kırpma (:numref:`sec_rnn`) basit bir güvence sağlar; ancak tüm :eqref:`eq_bptt_partial_L_ht` gradyan toplamını bir skalerle çarpmak uzak ve yakın gecikmelerin *bağıl* ağırlığını hiçbir zaman değiştirmez. Dolayısıyla kaybolan gradyanların üstesinden gelmek, durum Jacobi matrislerinin bellek yönleri boyunca bire yakın kalması için yinelemenin kendisini değiştirmeyi gerektirir: bu ya öğrenilmiş kapılarla denetlenen toplamsal bir bellek yolu oluşturan *geçitli* yinelemeli hücreler (LSTM'ler ve GRU'lar gibi) aracılığıyla ya da durumdaki doğrusal olmayan dönüşümü kaldırıp özdeğerleri birim çember yakınında kısıtlayan *yapılandırılmış doğrusal yinelemeler* ve durum uzayı modelleri aracılığıyla yapılır. Her iki aile de :numref:`chap_modern_rnn` içinde geliştirilir.

<!--en:412f1bb0-->
## Budanmış Zamanda Geri Yayılım

<!--en:7d0508f3-->
:eqref:`eq_bptt_partial_L_ht_recur` bağıntısını $T$ belirteçlik tüm bir derlem boyunca hesaplamak, tüm $T$ ileri gizli durumu bellekte tutmayı ve tek bir parametre güncellemesi için tüm $T$ adımı dolaşmayı gerektirir. *Budanmış zamanda geri yayılım*, uzun akışları $T_0$ uzunluğunda sabit uzunluklu kesitlere dilimleyerek ve her kesit sınırında geri yayılımı durdurarak güncelleme başına hem belleği hem de hesaplamayı sınırlar (:numref:`fig_truncated_bptt`).

<!--en:172987d3-->
![Bir belirteç dizisi üzerinde tam ve budanmış zamanda geri yayılım. Her ikisi de gri renkle gösterilen aynı ileri geçişi çalıştırır. Tam geri yayılım kırmızı renkle gösterilen gradyanı tüm dizi boyunca geriye gönderir. Budama işlemi diziyi dört belirteçlik kesitlere böler ve her sınırda durumu ayırır: durumun değeri bir sonraki kesite geçer ama sınır üzerinden geriye hiçbir gradyan akmaz.](../img/mdl-rnn-truncated-bptt.svg)

<!--en:e641541f-->
Her pencere ister $\mathbf{H}_0 = \mathbf{0}$ sıfırlaması yapsın (:numref:`sec_rnn-scratch` içinde olduğu gibi) ister önceki kesitin son durumunu hesaplama çizgesinden *ayırarak* ileri taşısın (:numref:`fig_truncated_bptt` içinde olduğu gibi), hiçbir gradyan bir kesit sınırını aşamaz ve en fazla $T_0$ adımlık kesin bir öğrenme ufku dayatır :cite:`Jaeger.2002`. Ancak yalın bir RNN'de kaybolan gradyanlar geriye doğru sinyali 32 belirteçlik penceremizin çok içinde, yaklaşık sekiz adımdan sonra zaten boğar; dolayısıyla yalnızca pencereyi uzatmak modelin etkin belleğini genişletemez.

<!--en:30ac03ff-->
## Özet

<!--en:2a0b99a0-->
Zamanda geri yayılım, açılmış bir RNN üzerine sıradan geri yayılımı uygulayarak kayıp duyarlılıklarını :eqref:`eq_bptt_partial_L_ht_recur` aracılığıyla geriye doğru yayar ve zaman adımları boyunca parametre gradyanlarını toplar (:eqref:`eq_bptt_param_grads`). $k$ adım geriye giden bir gradyan $k$ adet durum Jacobi matrisini çarptığından ve bu çarpım doğrusal bir RNN'de $(\mathbf{W}_\textrm{hh}^\top)^k \sim \rho^k$ kuvvetine indirgendiğinden, $\rho > 1$ olduğunda gradyanlar patlar ve $\rho < 1$ olduğunda kaybolur. $\tanh$ eklemek her adımı $1 - \mathbf{H}_t^2 \in (0, 1]$ ile çarparak eğitilmiş RNN modelimizde $\rho \approx 1.8$ olmasına karşın gradyanların yaklaşık sekiz adım içinde %1'in altına düşmesine neden olur. Gradyan kırpma patlayan sıçramaları dizginler, budanmış BPTT güncelleme başına bellek ve hesaplamayı sınırlar ve uzun ufuklar boyunca gradyanları korumak için mimari yenilikler (:numref:`chap_modern_rnn`) gerekir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:2e4e3622-->
1. **Elle geri geçiş.** `RNNScratch` (:numref:`sec_rnn-scratch`) modelinin bir adımı
   $$\mathbf{H}_t = \tanh(\mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}} + \mathbf{b}_\textrm{h}).$$
   ifadesini hesaplar. $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$, daha sonraki adımlardan ve $t$ adımındaki çıktıdan gelen gradyan olsun.
    1. Bu adımın $\partial L / \partial \mathbf{W}_{\textrm{xh}}$, $\partial L / \partial \mathbf{W}_{\textrm{hh}}$, $\partial L / \partial \mathbf{b}_\textrm{h}$ ve $\partial L / \partial \mathbf{H}_{t-1}$ büyüklüklerine katkılarını $\mathbf{G}_t$, $\mathbf{X}_t$, $\mathbf{H}_t$, $\mathbf{H}_{t-1}$ ve $\mathbf{W}_{\textrm{hh}}$ cinsinden fonksiyonlar olarak türetin.
    1. $t-1$ adımındaki çıktı katkısını $\partial L / \partial \mathbf{H}_{t-1}$ katkısına eklemek $\mathbf{G}_{t-1}$ için bir özyineleme verir. $\tanh$ ve ek girdi kaldırıldığında bunun :eqref:`eq_bptt_partial_L_ht_recur` bağıntısına indirgendiğini gösterin ve $\tanh$ dönüşümünün her adımda eklediği çarpanı adlandırın. Ayrıca bir pencerenin $T$ adımı boyunca parametre gradyanlarının nasıl biriktiğini açıklayın ve :eqref:`eq_bptt_param_grads` ile karşılaştırın.

    *CMU 11-785, [Ödev 3 Kısım 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf) kaynağından uyarlanmıştır.*
   :exlabel:`ex_bptt-backward-pass-hand`

<!--en:d6b83c5d-->
1. **Kuvvet yinelemesi ve hizalanma.** $\mathbf{M} \in \mathbb{R}^{h \times h}$, $|\lambda_i| \geq |\lambda_{i+1}|$ olacak biçimde sıralanmış $i = 1, \ldots, h$ için $\lambda_i$ özdeğerleri ve $\mathbf{v}_i$ özvektörleri olan simetrik bir matris olsun.
    1. $\mathbf{M}^k$ matrisinin özvektörlerinin aynı ve özdeğerlerinin $\lambda_i^k$ olduğunu gösterin.
    1. Elemanları bağımsız standart normal dağılımlı olan rastgele bir $\mathbf{x} \in \mathbb{R}^h$ vektörü için $k$ büyüdükçe $\mathbf{M}^k \mathbf{x}$ vektörünün $\mathbf{v}_1$ ile hizalandığını gösterin. Bunun özdeğerler üzerinde gerektirdiği koşulu ve hizalanmanın hangi anlamda geçerli olduğunu belirtin.
    1. Bu sonuç, bir RNN'nin :eqref:`eq_bptt_partial_L_ht` gradyanı için normundaki değişimin ötesinde ne anlama gelir?

<!--en:1eb79e18-->
1. [code] **Kodda geri geçiş.** ● :numref:`sec_rnn-scratch` içinde olduğu gibi `d2l.TimeMachine` üzerinde `d2l.RNNLMScratch` modelini eğitin. Problem :exref:`ex_bptt-backward-pass-hand` içindeki tek adım gradyanlarını ve özyinelemeyi kullanarak, kaybın logitlere göre gradyanından (:numref:`subsec_softmax_and_derivatives`) başlayıp yalnızca tensör işlemleriyle modelin `RNNScratch` hücresinin tam bir pencere üzerindeki geri geçişini gerçekleştirin. Bunu bir eğitim mini yığını üzerinde çalıştırın ve `W_xh`, `W_hh` ile `b_h` için bulduğunuz gradyanları otomatik türev almanın hesapladığı gradyanlarla karşılaştırın.

    *CMU 11-785, [Ödev 3 Kısım 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf) kaynağından uyarlanmıştır.*

<!--en:657be6de-->
1. [code] **Doğrusal olmayan Jacobi matrisleri.** ● Rastgele simetrik bir $100 \times 100$ matris çekin, onu $\rho \in \{0.9, 1.0, 1.1\}$ spektral yarıçapına yeniden ölçekleyin ve $k^\textrm{th}$ kuvvetinin normu olan $\|\mathbf{J}^k\|$ değerini logaritmik eksende $k$ karşısında çizin: özdeğerlerin öngördüğü gibi üç doğru elde edilir. Ardından simetrik doğrusal durumdan çıkın.
    1. Simetrik matrisi her yarıçapa yeniden ölçeklenmiş genel, simetrik olmayan bir $\mathbf{W}_\textrm{hh}$ ile değiştirin ve $\|\mathbf{J}^k\|$ değerini $k$ karşısında çizin. $\rho = 0.9$ değerinde en büyük $\|\mathbf{J}^k\|$ değerini ve bunun gerçekleştiği gecikmeyi raporlayın. $\|\mathbf{J}^k\| / \rho^k$ oranının neden biri aşabildiğini ve $k$ büyüdükçe neden sınırlı kaldığını açıklayın (rastgele bir matris bir olasılıkla köşegenleştirilebilirdir).
    1. Simetrik $\mathbf{W}_\textrm{hh}$ matrisine geri dönün ve elemanları $\mathcal{N}(0, s^2)$ dağılımından bağımsız olarak çekilen $\mathbf{X}_t$ girdileriyle tek bir dizi ($\mathbf{H}_t \in \mathbb{R}^{1 \times h}$) için
       $$\mathbf{H}_t = \tanh(\mathbf{H}_{t-1}\mathbf{W}_\textrm{hh} + \mathbf{X}_t), \qquad \mathbf{H}_0 = \mathbf{0},$$
       $\tanh$ RNN modelini çalıştırın. $s = 0.1$ ve $s = 1$ için yörünge boyunca $\partial \mathbf{H}_j / \partial \mathbf{H}_{j-1}$ Jacobi matrislerinin çarpımının normunu çizin. Doğrusal olmama özelliği ve girdi ölçeği normun büyümesini nasıl değiştirir ve neden?
    1. $\mathbf{W}_\textrm{hh}$ matrisinin en büyük tekil değerinin birin altında olmasının çarpımın küçülmesi için neden yeterli olduğunu, buna karşılık en büyük tekil değerin birin üzerinde olmasının çarpımın büyümesi için neden gerekli ama yeterli olmadığını açıklayın :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`. Bu argümanı $\rho = 0.9$ ve $\rho = 1.1$ değerlerindeki $\tanh$ eğrilerinizle ilişkilendirin.

<!--en:28c06f49-->
1. [code] **Pencere uzunluğu ve bellek ufku.** ● :numref:`subsec_bptt_analysis` modelinde son kaybın gradyanı, 32 belirteçlik eğitim penceresinin çok içinde, yaklaşık sekiz adım içinde büyüklüğünün %1'inin altına düşer.
    1. Hiçbir kod çalıştırmadan önce: model `num_steps=128` ile yeniden eğitilirse bu ufkun kayması beklenir mi? Yanıtınızı :eqref:`eq_bptt_partial_L_ht` içindeki durum Jacobi matrislerinin çarpımına dayanarak savunun.
    1. `num_steps` değerini 128 olarak ayarlayıp yeniden eğitin, 256 doğrulama belirtecinden oluşan kesitler üzerinde gecikmeye karşı gradyanı ölçün ve sonucu öngörünüzle karşılaştırın.
    1. Yeniden eğitilen model için :numref:`sec_rnn-scratch` içindeki konuma göre kayıp ölçümünü tekrarlayın. Kayıp artık bağlamın üçüncü belirtecinin ötesinde iyileşmeye devam ediyor mu?

<!--en:a44b5276-->
[Tartışmalar](https://d2l.discourse.group/t/334)

<!--en:e035fd62-->
Zamanda Geri Yayılım<br>**açılmış hesaplama çizgeleri · Jacobi çarpımları · matris kuvvetleri ve spektral yarıçap · kaybolan ve patlayan gradyanlar · budanmış BPTT**

<!--en:15559302-->
::: {.slide title="Tek Matematiksel Kökten Gelen İki Deneysel Gizem"}

<!--en:cb967ea7-->
[Motivasyon ve Skaler Sezgi]{.kicker}

<!--en:4523d2e4-->
- **Zaman boyunca bileşik çarpma:** 1B doğrusal bir $h_t = w_{\textrm{h}} h_{t-1} + x_t$ yinelemesinde $k$ gecikmesi boyunca duyarlılık geometrik olarak $w_{\textrm{h}}^k$ biçiminde ölçeklenir.

<!--en:9e2d85dd-->
- **40 adımlık bıçak sırtı:** $w_{\textrm{h}} = 0.9$ değerinde 40 adım geriye giden bir gradyan $0.9^{40} \approx 0.015$ düzeyine küçülür (**kaybolma**); $w_{\textrm{h}} = 1.1$ değerinde ise $1.1^{40} \approx 45.3$ düzeyine şişer (**patlama**).

<!--en:3e74c16d-->
- **Zamanda geri yayılım (BPTT):** Yinelemeyi $T$ adım boyunca açıp ters kip otomatik türev uygulamak her iki olguyu matris biçiminde açıklar.

<!--en:4ea3f0f1-->
::: {.slide title="Yinelemeyi Paylaşılan Ağırlıklı Çizgeye Açma"}

<!--en:51621992-->
[Hesaplama Çizgesi Yapısı]{.kicker}

<!--en:8c779f72-->
- **Derinlik boyunca ağırlık bağlama:** $T$ adım boyunca açılım, her $t \in \{1, \ldots, T\}$ adımında $w_{\textrm{h}}$ ağırlığının paylaşıldığı $T$ derinlikli bir ağ verir.

<!--en:2ef4b4e3-->
- **Ağırlık paylaşımı altında tam türev:** Çok değişkenli zincir kuralına göre $w_{\textrm{h}}$, tüm $T$ adım boyunca yerel gradyan yollarının **toplamını** biriktirir.

<!--en:cf96696c-->
- **Özyinelemeli duyarlılık:** $w_{\textrm{h}}$ değerini değiştirmek $h_t = g(h_{t-1}, x_t, w_{\textrm{h}})$ durumunu hem $t$ adımında doğrudan hem de $h_{t-1}$ üzerinden dolaylı olarak değiştirir.

<!--en:a2ad175a-->
::: {.slide title="Zaman Boyunca Zincir Kuralı: İleri Duyarlılık Özyinelemesi"}

<!--en:fb14519d-->
[Jacobi Çarpımı Açılımı]{.kicker}

<!--en:786394d0-->
- **Birinci dereceden duyarlılık özyinelemesi:** Zincir kuralını uygulamak, anlık etki $u_t = \partial g_t / \partial w_{\textrm{h}}$ ve adım Jacobi değeri $c_t = \partial g_t / \partial h_{t-1}$ olmak üzere $\frac{\partial h_t}{\partial w_{\textrm{h}}} = u_t + c_t \frac{\partial h_{t-1}}{\partial w_{\textrm{h}}}$ bağıntısını verir.

<!--en:a795fbbb-->
- **Ters kip BPTT neden kazanır:** Her $(i, t)$ çifti için $\prod_{j=i+1}^t c_j$ çarpımını ayrı ayrı hesaplamak $O(T^2)$ Jacobi çarpımına mal olurdu; ters kip otomatik türev toplamı tek bir $O(T)$ süpürmede geriye doğru çarpanlarına ayırır.

<!--en:feea68f2-->
::: {.slide title="Açılmış Doğrusal Bir RNN İçinde İleri ve Geri Akışlar"}

<!--en:59e69589-->
[Matris BPTT Kurulumu]{.kicker}

<!--en:1732734a-->
Geriye doğru süpürmenin tam matris yapısını görmek için $\mathbf{X}_t \in \mathbb{R}^{b \times d}$ girdileri, $\mathbf{H}_t \in \mathbb{R}^{b \times h}$ durumları ve $\mathbf{O}_t \in \mathbb{R}^{b \times q}$ çıktılarına sahip mini yığınlı doğrusal bir RNN ($\phi = \textrm{id}$, sıfır ek girdi) düşünelim:

<!--en:cad8d85e-->
- **İleri denklemler (gri yönlü oklar):**
  $$\mathbf{H}_t = \mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$$
  $$\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}}$$

<!--en:c94ed2a5-->
- **Gizli durum başına iki giden dal:** Açılmış çizgede her $\mathbf{H}_t$ durumu ($t < T$ için) kendisinden sonraki iki düğümü besler: ($\mathbf{W}_{\textrm{hq}}$ üzerinden) anlık $\mathbf{O}_t$ çıktısını ve ($\mathbf{W}_{\textrm{hh}}$ üzerinden) bir sonraki $\mathbf{H}_{t+1}$ durumunu.

<!--en:27d22530-->
- **Geri akış (kırmızı oklar):** Ters kip türev almaya göre $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ eşleniği, $\mathbf{H}_t$ düğümüne gelen iki kırmızı okun toplamıdır.

<!--en:1765444d-->
::: {.slide title="Gizli Durum Gradyanları İçin Geriye Doğru Özyineleme"}

<!--en:a925d76d-->
[Ters Kip Dinamik Programlama]{.kicker}

<!--en:d60d608c-->
- **$\mathbf{H}_t$ düğümüne gelen iki yol:** $\mathbf{H}_t$ hem $\mathbf{O}_t$ hem de $\mathbf{H}_{t+1}$ düğümlerini beslediğinden, $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t \in \mathbb{R}^{b \times h}$ eşleniği yerel çıktı duyarlılığı ile geriye yayılan gelecek eşleniğini toplar ($\mathbf{G}_{T+1} = \mathbf{0}$ olmak üzere).

<!--en:bb10d0ce-->
- **Tek $O(T)$ geriye doğru süpürme:** $t = T$ adımından $1$ adımına inen her adım $\mathbf{W}_{\textrm{hh}}^\top$ ile yalnızca bir adet $(b \times h) \times (h \times h)$ GEMM gerektirir.

<!--en:3cc52e3f-->
::: {.slide title="G_t Açılımı: Zaman Gecikmeleri Boyunca Matris Kuvvetleri"}

<!--en:1c69ce36-->
[Açık Matris Kuvveti Açılımı]{.kicker}

<!--en:ba8f388f-->
- **$k$ gecikmeli işlemci:** $j$ adımındaki bir kayıp sinyali $\mathbf{H}_t$ durumuna ulaşmak için $k^\textrm{th}$ matris kuvveti olan $(\mathbf{W}_{\textrm{hh}}^\top)^k$ ($k = j - t$) üzerinden geçer.

<!--en:e8de1fc6-->
- **Dış çarpım birikimi:** $\mathbf{G}_{1:T}$ hesaplandığında ağırlık gradyanları adım başına bir dış çarpımı toplar.

<!--en:1ca26e94-->
::: {.slide title="Matris Kuvveti Büyümesini Spektral Yarıçap Yönetir"}

<!--en:6de34a91-->
[Özdeğer ve Tekil Değer Analizi]{.kicker}

<!--en:4c93226c-->
- **Asimptotik üstel ölçeklenme ($\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho^k$):** $\rho = \max_i |\lambda_i(\mathbf{W}_{\textrm{hh}})|$ değeri **spektral yarıçapı** gösterdiğinde $\mathbf{W}_{\textrm{hh}}^\top$ matrisinin $k^\textrm{th}$ kuvvetini almak her özvektörü $\lambda_i^k$ ile ölçekler:
  - **Kaybolma ($\rho < 1$):** $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \to 0$ üstel olarak küçülür.
  - **Patlama ($\rho > 1$):** Başat özuzay $\rho^k \to \infty$ olarak büyür.
  - **Kritik sınır ($\rho = 1$):** Uzun ufuklar boyunca normu yalnızca $|\lambda_i| = 1$ korur.

<!--en:d26f64dd-->
- **Geçici normal olmayan büyüme:** $\mathbf{W}_{\textrm{hh}}$ bakışımsızsa ve $\sigma_{\max}(\mathbf{W}_{\textrm{hh}}) > 1 > \rho$ koşulu varsa, $\rho^k$ sönümlenmeden önce küçük gecikmelerde normlar geçici bir tümsek yapabilir.

<!--en:446273d8-->
::: {.slide title="tanh Doğrusal Olmayan Dönüşümü Doğrusal BPTT ile Nasıl Ayrışır"}

<!--en:ebd463cf-->
[Doğrusal Olmayan Durum Jacobi Matrisleri]{.kicker}

<!--en:249fccea-->
- **Kesin yerel daralma:** $H_{t,i} \in (-1, 1)$ olduğundan $\tanh'(z) = 1 - \mathbf{H}_t^2$ türevinin her elemanı $(0, 1]$ aralığında yer alır ve bir gradyanı asla büyütmez.

<!--en:e6891d48-->
- **Doyum kaybolmayı hızlandırır:** Bir gizli birim $\pm 1$ yakınında doyuma ulaştığında $1 - H_{t,i}^2 \approx 0$ geriye doğru gradyan akışını boğar.

<!--en:ec353276-->
- **Etkin adım çarpanı:** $\rho(\mathbf{W}_{\textrm{hh}}) > 1$ olduğunda bile adım başına net $\overline{(1 - H^2)} \cdot \rho(\mathbf{W}_{\textrm{hh}})$ çarpanı $1$ değerinin çok altına düşebilir.

<!--en:200ac4fa-->
::: {.slide title="Gradyan Ufku Deneyinin Kurulumu (L = 64)"}

<!--en:ff4f0b47-->
[Eğitilmiş RNN Üzerinde Deneysel Sınama]{.kicker}

<!--en:250e4d3a-->
§{sec_rnn} içinde eğittiğimiz dil modelinin ($d = 512, h = 128$, seyreltme $0.5$, $\theta = 1$ eşiğinde kırpılmış) içinde gradyanların gerçekte ne kadar uzağa gittiğini ölçmek için eğitilmiş ağı $L = 64$ belirteç uzunluğundaki 256 doğrulama kesiti üzerinde ileri doğru çalıştırıyoruz:

<!--en:627e7c1f-->
- **$k$ gecikmeli duyarlılığı yalıtma:** Son $t = L$ konumundaki çapraz entropi kaybını alıyor ve aradaki çıktı kayıplarını eklemeden $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ bağıntısıyla $\mathbf{G}_t$ gradyanını 64 adım geriye yayıyoruz.

<!--en:7ca5c6b8-->
::: {.slide title="Eğitilmiş RNN İçinde Ölçülen Gradyan Sönümlemesi"}

<!--en:84c7aa8a-->
[Deneysel Sınama Sonuçları]{.kicker}

<!--en:2f5122d5-->
Geometrik ortalama bağıl gradyan normu $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ değerini $k \in \{0, \ldots, 63\}$ gecikmesine karşı çizmek §{sec_rnn} içindeki kısa ufku açıklar:

<!--en:ae347504-->
- **Büyük ağırlıklar, hızlı kaybolma:** $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$ olmasına karşın $\tanh$ doyumu ortalama türevi $\overline{1 - H^2} \approx 0.27$ düzeyine indirir.

<!--en:9551ad91-->
- **Adım başına $\approx 0.55\times$:** Gradyanlar adım başına neredeyse yarıya iner ($1.80 \times 0.27 \approx 0.49$), **$k = 8$ gecikmesine gelindiğinde $1\%$ altına** ve gecikme 32'de $\sim 10^{-9}$ düzeyine düşer.

<!--en:8d6f10ae-->
- **Kısa etkin bellek:** 2–4 gecikmeleri sinyalin $10\text{--}35\%$ kadarını korur (Kneser–Ney de burada doyuma ulaşır); gecikme 8'in ötesinde $\mathbf{W}_{\textrm{hh}}$ matrisine neredeyse hiç gradyan ulaşmaz.

<!--en:7e351ec2-->
::: {.slide title="Gradyan Kırpma Neden Kaybolmayı Değil de Patlamayı Çözer"}

<!--en:0b812df0-->
[İki Gradyan Sorununun Bakışımsızlığı]{.kicker}

<!--en:e9eb2e91-->
- **Kırpmanın çözdüğü (Patlayan sıçramalar):** Doyuma ulaşmamış bir yörünge $\|\mathbf{g}\| \gg \theta$ yarattığında $\theta/\|\mathbf{g}\|$ ile yeniden ölçekleme adım büyüklüğünü $\eta\theta$ ile sınırlar ve parametrelerin ıraksamasını önler.

<!--en:3b61fa10-->
- **Kırpmanın çözemediği:** Tüm $\mathbf{g}$ gradyan toplamını tek bir skalerle çarpmak gecikme-$0$ ve gecikme-$20$ terimlerini eşit ölçekler; böylece kısa menzilli ve uzun menzilli sinyaller arasındaki $1 : 10^{-6}$ oranını değiştirmeden bırakır.

<!--en:3bf611a7-->
::: {.slide title="Mimari Çözümler: Kapılar ve Doğrusal Yinelemeler"}

<!--en:2e595180-->
[Durum Uzayı Modelleri Bölümüne Ön Bakış]{.kicker}

<!--en:5bd64a85-->
Kaybolan gradyanların üstesinden gelmek, adımdan adıma $\mathbf{J}_t = \partial \mathbf{H}_t / \partial \mathbf{H}_{t-1}$ Jacobi matrisinin özdeğerlerinin bellek yönleri boyunca $1$ yakınında kalması için yinelemeli $g$ durum geçişini yeniden tasarlamayı gerektirir:

<!--en:d4306b64-->
| Mimari aile | Temel durum geçiş mekanizması | Durum Jacobi matrisleri neden bire yakın kalır ($\mathbf{J}_t \approx \mathbf{I}$) |

<!--en:4308db6a-->
| **Yalın $\tanh$ RNN (§{sec_rnn})** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | Birimler doyuma ulaştığında $\mathbf{J}_t = \textrm{diag}(1 - \mathbf{H}_t^2)\mathbf{W}_{\textrm{hh}}^\top$ adım başına $\sim 0.5\times$ daralır |

<!--en:2e2b0097-->
| **Geçitli RNN'ler (LSTM, GRU, Geçitli Yinelemeli Ağlar bölümü)** | Öğrenilmiş $\mathbf{F}_t \in (0, 1)^h$ sigmoid kapılarıyla toplamsal hücre durumu $\mathbf{C}_t = \mathbf{F}_t \odot \mathbf{C}_{t-1} + \mathbf{I}_t \odot \tilde{\mathbf{C}}_t$ | Unutma kapısı $\mathbf{F}_t \approx \mathbf{1}$ olduğunda $\partial \mathbf{C}_t / \partial \mathbf{C}_{t-1} = \textrm{diag}(\mathbf{F}_t) \approx \mathbf{I}$ zayıflamayan bir gradyan otoyolu oluşturur |

<!--en:566c7afb-->
| **Yapılandırılmış durum uzayı modelleri (SSM'ler / doğrusal RNN'ler, Doğrusal Yinelemeler ve Durum Uzayı Modelleri bölümleri)** | Doğrusal olmayan okuma katmanlarıyla doğrusal durum yinelemesi $\mathbf{h}_t = \mathbf{A}\mathbf{h}_{t-1} + \mathbf{B}\mathbf{x}_t$ | Yinelemeli $\tanh$ doyumunu tamamen kaldırır ve $\mathbf{A}$ özdeğerlerini birim disk yakınında kısıtlar ($|\lambda_i| \le 1$) |

<!--en:6830b809-->
::: {.slide title="Tam Dizi BPTT Yönteminin Bellek ve Hesaplama Maliyeti"}

<!--en:1076c29f-->
[Uzun Akışlarda Sistem Darboğazı]{.kicker}

<!--en:e83275d1-->
- **Aktivasyon belleği $T$ ile doğrusal büyür ($O(Tbh)$):** $t$ adımında geri geçişi hesaplamak hem $\mathbf{H}_t$ ($1 - \mathbf{H}_t^2$ için) hem de $\mathbf{H}_{t-1}$ ($\mathbf{H}_{t-1}^\top \mathbf{G}_t$ için) durumlarını gerektirir. Ters kip otomatik türev, geriye doğru süpürme bitene kadar tüm $T$ durumu VRAM içinde tutmak zorundadır.

<!--en:29396e09-->
- **Güncelleme gecikmesi $O(T)$ olarak ölçeklenir:** *The Time Machine* ($T = 65{,}741$ belirteç) boyunca tam BPTT çalıştırmak **tek bir ağırlık güncellemesi** için $65{,}741$ ileri ve $65{,}741$ geri adım gerektirirdi.

<!--en:4801353c-->
::: {.slide title="Budanmış BPTT: Kesitler Arasında Durumu Ayırma"}

<!--en:60f8f826-->
[Güncelleme Başına Bellek ve Hesaplamayı Sınırlama]{.kicker}

<!--en:957d7954-->
**Budanmış zamanda geri yayılım (TBPTT)** uzun bir diziyi $T_0$ uzunluğunda sabit kesitlere (örneğin $T_0 = 32$ belirteç) dilimler ve her kesit sınırında geri geçişi durdurur:

<!--en:d7729d4b-->
- **İleri durum aktarılır, geri gradyan durur:** Bitişik kesitler boyunca akış yapılırken son $\mathbf{H}_{T_0}$ durumu otomatik türev çizgesinden **ayrıldıktan** (gradyanı durdurulduktan) sonra bir sonraki kesitin başlangıç durumu olarak aktarılır.

<!--en:81dfcba7-->
- **$O(T_0 bh)$ bellek ve sık güncellemeler:** Otomatik türev her kesitin hesaplama çizgesini güncellemesinden hemen sonra serbest bırakarak belleği $T_0$ durumla sınırlar.

<!--en:dda28e5c-->
::: {.slide title="Kesme Ufuklarının İstatistiksel Ödünleşimleri"}

<!--en:2f19acaa-->
[Kesmenin Feda Ettikleri]{.kicker}

<!--en:3e5ef95a-->
Geri yayılımı $T_0$ uzunluğundaki pencerelerde budamak, sınırlı bellek ve paralel mini yığın karıştırması karşılığında uzun menzilli gradyan katkı atamasından ödün verir:

<!--en:c7e246ec-->
- **$T_0$ adımlık kesin katkı atama ufku:** $T_0 = 32$ uzunluğundaki bir kesitin içinde $j \in \{1, \ldots, 32\}$ konumundaki kayıp o kesit içinde $j - 1$ adım geriye yayılır (en fazla $31$ adım, ortalama $15.5$ adım) ve **ayrılmış sınırın ötesine geçip önceki kesite asla gradyan göndermez**.

<!--en:8fb22010-->
- **Sıfır durumlu pencereler ve ayrılmış akış:** §{sec_rnn} içinde `d2l.TimeMachine`, mini yığınlar SGD açısından bağımsız ve özdeş dağılımlı olsun diye $\mathbf{H}_0 = \mathbf{0}$ başlangıçlı karıştırılmış 32 belirteçlik pencereler örneklemişti; durumlu akış çıkarım bağlamı için kesitler arasında $\mathbf{H}_{T_0}$ taşır ama $T_0$ sınırında gradyanları yine engeller.

<!--en:9a9cb213-->
- **Önce hangi ufuk bağlayıcı olur?** Yalın $\tanh$ RNN modelimizde gradyanlar $k = 8 \ll T_0 = 32$ gecikmesine gelindiğinde zaten $1\%$ altına düşer; dolayısıyla etkin darboğaz 32 belirteçlik pencere değil hücrenin Jacobi sönümlemesidir.

<!--en:ed072157-->
::: {.slide title="Kavram Kontrolü: BPTT Jacobi Matrisleri, Kırpma ve Ayırma"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:de28a550-->
Matris kuvvetleri, çizgeden ayırma ve gradyan ufukları konusundaki anlayışınızı sınayın:

<!--en:83dedc98-->
1. **32 belirteçlik pencere boyunca duyarlılık:** $T_0 = 32$ belirteçlik bir pencere üzerindeki doğrusal bir RNN'de $t = 32$ konumundaki son kaybı başlangıçtaki $\mathbf{H}_1$ durumundan kaç adım Jacobi matrisi ayırır ve $\rho(\mathbf{W}_{\textrm{hh}}) = 0.9$ ile $\rho(\mathbf{W}_{\textrm{hh}}) = 1.1$ olduğunda bu duyarlılık hangi çarpanla ölçeklenir?

<!--en:6e08b242-->
2. **Eksik ayırma hatası:** Bir GPU üzerinde ardışık 1000 adet 32 belirteçlik kesit boyunca `state` durumunu $s$ kesitinden $s+1$ kesitine taşıyarak bir RNN eğittiğinizi, ancak her kesitin sonunda `state` durumunu çizgeden ayırmayı (gradyanını durdurmayı) unuttuğunuzu varsayın. $s = 1, 2, 3, \ldots$ kesitlerinde GPU belleğine ve geri geçiş süresine ne olur?

<!--en:41775312-->
3. **Yalın bir RNN üzerinde pencereyi genişletmek:** §{sec_rnn} içindeki yalın $\tanh$ RNN modelimizi `num_steps = 32` yerine `num_steps = 128` ile yeniden eğitirseniz konuma göre doğrulama kaybı eğrisi 3. belirtecin ötesinde iyileşmeye devam eder mi? Neden eder veya neden etmez?

<!--en:c48c9bf0-->
::: {.slide title="Kavram Kontrolü: BPTT Jacobi Matrisleri, Kırpma ve Ayırma (Yanıtlar)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:85faa7e0-->
1. **$31$ Jacobi matrisi:** $\rho = 0.9$ için $0.9^{31} \approx 0.038$ ($96\%$ kayıp); $\rho = 1.1$ için $1.1^{31} \approx 19.2$. $\rho$ değerini $1.0$ etrafında $\pm 10\%$ kaydırmak 32 adımlık gradyan normunu **$500\times$** değiştirir.

<!--en:c0b51654-->
2. **Sınırsız çizge büyümesi (OOM):** Çizgeden ayırma yapılmazsa $s$ kesiti önceki tüm $1, \ldots, s-1$ kesitlerinin hesaplama çizgelerine bağlı kalır. Geri geçiş süresi ve GPU belleği, geri geçiş bellek yetersizliğine düşene kadar her adımda $O(s \cdot T_0)$ olarak doğrusal büyür.

<!--en:8593d284-->
3. **Hayır:** Adım başına ölçülen $\approx 0.55$ sönümlemesi pencere uzunluğundan bağımsız olarak 8 adım içinde gradyanları $1\%$ altına indirdiğinden, $T_0$ penceresini $32 \to 128$ aralığına uzatmak kullanılabilir hiçbir uzun menzilli gradyan sinyali eklemez.

<!--en:e91860ab-->
::: {.slide title="Özet: Zamanda Geri Yayılım (BPTT)"}

<!--en:408fcbdb-->
[Temel Çıkarımlar]{.kicker}

<!--en:45722085-->
| Kavram / mekanizma | Matematiksel ifade | Ölçeklenme / asimptotikler | Uygulamadaki sonucu |

<!--en:7a492e95-->
| **Doğrusal geriye doğru özyineleme** | $\mathbf{G}_t = \nabla_{\mathbf{O}_t} L\,\mathbf{W}_{\textrm{hq}}^\top + \mathbf{G}_{t+1}\mathbf{W}_{\textrm{hh}}^\top$ | $O(T)$ geriye doğru süpürme (adım başına $1$ GEMM) | Açılmış çizge üzerinde tam ters kip otomatik türev |

<!--en:411a1b53-->
| **Açılmış $k$ gecikmeli açılım** | $\mathbf{G}_t = \sum_{j=t}^T \nabla_{\mathbf{O}_j} L\,\mathbf{W}_{\textrm{hq}}^\top (\mathbf{W}_{\textrm{hh}}^\top)^{j-t}$ | $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho(\mathbf{W}_{\textrm{hh}})^k$ | $\rho < 1 \implies$ kaybolma; $\rho > 1 \implies$ patlama |

<!--en:629e20c2-->
| **Doğrusal olmayan $\tanh$ BPTT** | $\mathbf{G}_{t-1} = \nabla_{\mathbf{O}_{t-1}} L\,\mathbf{W}_{\textrm{hq}}^\top + (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ | Adım başına ölçülen sönümleme $\approx 0.55$ (kaba tahmin $\overline{(1 - H^2)}\,\rho \approx 0.49$) | $\rho \approx 1.8$ olmasına karşın gradyan normu $\sim 8$ adımda $1\%$ altına düşer |

<!--en:d8f2b09c-->
| **Paylaşılan parametre gradyanları** | $\nabla_{\mathbf{W}_{\textrm{hh}}} L = \sum_{t=1}^T \mathbf{H}_{t-1}^\top \mathbf{G}_t$, $\nabla_{\mathbf{W}_{\textrm{xh}}} L = \sum_{t=1}^T \mathbf{X}_t^\top \mathbf{G}_t$ | $T$ dış çarpımın toplamı; $\mathbf{H}_{1:T}$ saklamayı gerektirir | Gradyanlar kaybolduğunda küçük gecikmeli terimler ($j - t \le 3$) baskındır |

<!--en:a5323c02-->
| **Küresel gradyan kırpma** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | Tüm $\mathbf{g}$ toplamı üzerinde tekdüze skaler çarpan | Patlayan güncelleme sıçramalarını giderir; yakın–uzak gecikme oranını değiştiremez |

<!--en:4adf1b16-->
| **Budanmış BPTT (`detach`)** | $T_0$ uzunluğundaki kesit sınırları boyunca gradyanı durdurur | Belleği güncelleme başına $O(T_0 bh)$ ile sınırlar | Sınırlanmış $k < T_0$ katkı atama ufku; uzun akışlar için zorunludur |
